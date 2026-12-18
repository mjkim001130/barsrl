"""Hand adapters: the runner talks to a hand ONLY through this interface, in the simulator's joint names and units.

    joint_names            sim joint names this hand covers (deploy_spec: pull_grip / support_grip obs joints)
    read_joints()  -> {sim joint name: rad}
    set_targets(d)        {sim joint name: rad}   position targets (only the joints given)
    read_tactile_raw() -> {channel key: scalar | 3-vector}   in the SENSOR's units; tactile.TactileMap converts
    close()

DummyHand is a first-order follower with no tactile (for the mock tests and dry runs).
XHandHand: RS485 protocol from the RobotEra manual (no vendor SDK needed). InspireHand: Modbus RTU (RH56 registers).
Baud rates and device ids were found by read-only probes on our rig (2026-11-14); see the constants below. The serial
port of each hand comes from rig.json (hands.<role>.port; best a /dev/serial/by-id/... path, since /dev/ttyUSB<n>
numbers change with the plug-in order), see port_for() / make().
"""
import time

import numpy as np


class Hand:
    joint_names: list

    def read_joints(self):
        raise NotImplementedError

    def set_targets(self, targets):
        raise NotImplementedError

    def read_tactile_raw(self):
        return {}

    def close(self):
        pass


class DummyHand(Hand):
    """joints follow the targets with time constant tau; no tactile (or fixed fake channels)."""

    def __init__(self, joint_names, start=None, tau=0.08, fake_tactile=None):
        self.joint_names = list(joint_names)
        self.q = {n: float((start or {}).get(n, 0.0)) for n in self.joint_names}
        self.tgt = dict(self.q)
        self.tau, self.t = tau, time.perf_counter()
        self.fake = fake_tactile or {}

    def _advance(self):
        now = time.perf_counter()
        a = 1.0 - np.exp(-(now - self.t) / self.tau)
        self.t = now
        for n in self.joint_names:
            self.q[n] += a * (self.tgt[n] - self.q[n])

    def read_joints(self):
        self._advance()
        return dict(self.q)

    def set_targets(self, targets):
        self._advance()
        for n, v in targets.items():
            if n in self.tgt:
                self.tgt[n] = float(v)

    def read_tactile_raw(self):
        return dict(self.fake)


# ======================================================================================================== XHand1
# RS485 protocol from the RobotEra "X-HAND product manual 1.0" (4.1-4.3): 3 Mbps 8N1, frame
#   55 AA | src | dst | cmd | len(u16 LE) | data | CRC16 (XModem, poly 0x1021, init 0, LE) over header..data
# host id 0xFE, communication board = hand id | 0x80. Real-time cmd 0x02 (one exchange ~12 ms): 12 x 24 B knuckle
# commands -> reply 12 x 24 B knuckle states + 5 x 384 B fingertip sensors. Probed on our rig: the hand behind an
# FTDI USB-RS485-WE adapter answers the version query (0x13).
XH_PORT = "/dev/ttyUSB1"   # fallback only: set hands.pull.port in rig.json
XH_HOST, XH_BAUD = 0xFE, 3_000_000
# knuckle id -> sim joint (manual 4.1.3; matched by range: id0 0..105 deg = thumb_bend, id1 -40..100 = thumb_rota1)
XH_JOINTS = ["left_hand_thumb_bend_joint", "left_hand_thumb_rota_joint1", "left_hand_thumb_rota_joint2",
             "left_hand_index_bend_joint", "left_hand_index_joint1", "left_hand_index_joint2",
             "left_hand_mid_joint1", "left_hand_mid_joint2", "left_hand_ring_joint1", "left_hand_ring_joint2",
             "left_hand_pinky_joint1", "left_hand_pinky_joint2"]
# sim USD joint limits [rad] (xhand_left.usd), used to clamp every target
XH_LIMITS = {"left_hand_thumb_bend_joint": (0.0, 1.832), "left_hand_thumb_rota_joint1": (-0.698, 1.745),
             "left_hand_thumb_rota_joint2": (0.0, 1.745), "left_hand_index_bend_joint": (-0.174, 0.174),
             **{f"left_hand_{f}_joint{i}": (0.0, 1.919) for f in ("index", "mid", "ring", "pinky") for i in (1, 2)}}
XH_TIPS = ["thumb", "index", "mid", "ring", "pinky"]   # sensor ids 0x11..0x15


def _low_latency(ser):
    """FTDI latency timer 16 ms -> 1 ms (ASYNC_LOW_LATENCY; no root needed). 38 -> ~80 Hz on the XHand."""
    try:
        ser.set_low_latency_mode(True)
    except Exception:  # noqa: BLE001
        pass


def crc16_xmodem(b):
    c = 0
    for x in b:
        c ^= x << 8
        for _ in range(8):
            c = ((c << 1) ^ 0x1021) & 0xFFFF if c & 0x8000 else (c << 1) & 0xFFFF
    return c


def xh_frame(dst, cmd, data=b""):
    import struct
    f = bytes([0x55, 0xAA, XH_HOST, dst, cmd]) + struct.pack("<H", len(data)) + data
    return f + struct.pack("<H", crc16_xmodem(f))


class XHandHand(Hand):
    """XHand1 (left, pull hand) over RS485, real-time command 0x02 in a background thread (~80 Hz).

    Gains: kp / ki / kd / tor_max / mode go out with every command. The manual gives no defaults; the values here
    (kp 100, ki 0, kd 0, tor_max 300, mode 3 = position) are a starting point -- check them on the hand in free
    space (python -m bars.real.hand_check xhand) before a grasp.
    Joints: the reply's positions are rad in the URDF convention, so they go straight to the sim joints.
    Tactile channels: {"thumb": [fx, fy, fz], ...} = the fingertip's resultant force in raw sensor counts (int8 x/y,
    uint8 z); the 4 link2 pads have NO sensor on the XHand1 (5 fingertip sensors only, manual 4.1.3) -> mode none.
    """

    def __init__(self, joint_names, start=None, port=XH_PORT, hand_id=0, kp=100, ki=0, kd=0, tor_max=300, mode=3,
                 max_vel=1.0):
        import threading

        import serial
        self.joint_names = list(joint_names)
        missing = set(self.joint_names) - set(XH_JOINTS)
        if missing:
            raise ValueError(f"XHand: unknown sim joints {sorted(missing)}")
        self.dst = 0x80 | hand_id
        self.gains = (int(kp), int(ki), int(kd), int(tor_max), int(mode))
        self.ser = serial.Serial(port, XH_BAUD, timeout=0.05)
        _low_latency(self.ser)
        self.ser.reset_input_buffer()
        self._check_version()
        st = start or {}
        self.tgt = {n: self._clamp(n, float(st.get(n, 0.0))) for n in XH_JOINTS}
        self.q, self.tor, self.tips, self.tips_array = None, None, {}, {}
        self.n_ok = self.n_bad = 0
        self.lock, self.stop = threading.Lock(), threading.Event()
        # Speed limit: the command sent is a ramp that follows self.tgt at <= max_vel [rad/s] per joint (a target
        # jump alone makes the fingers snap at full speed). The ramp starts at the measured joint angles: one
        # exchange with tor_max 0 reads them without driving the joints.
        self.max_vel, self.ramp, self._t_ramp = float(max_vel), None, None
        tmax_run = self.gains[3]
        self.gains = self.gains[:3] + (0,) + self.gains[4:]
        r = self._xfer(0x02, self._cmd_data())
        if r is not None and self._parse(r):
            self.ramp = dict(self.q)
        self.gains = self.gains[:3] + (tmax_run,) + self.gains[4:]
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()
        t0 = time.time()
        while self.q is None:
            if time.time() - t0 > 1.0:
                self.close()
                raise RuntimeError(f"XHand: no real-time reply on {port} (ok {self.n_ok}, bad {self.n_bad})")
            time.sleep(0.01)

    @staticmethod
    def _clamp(n, v):
        lo, hi = XH_LIMITS[n]
        return min(max(v, lo), hi)

    def _xfer(self, cmd, data=b"", nreply=None, timeout=0.05):
        self.ser.write(xh_frame(self.dst, cmd, data))
        head = self.ser.read(7)
        if len(head) < 7 or head[0] != 0x55 or head[1] != 0xAA or head[4] != cmd:
            self.ser.reset_input_buffer()
            return None
        n = int.from_bytes(head[5:7], "little")
        body = self.ser.read(n + 2)
        if len(body) < n + 2 or crc16_xmodem(head + body[:n]) != int.from_bytes(body[n:], "little"):
            self.ser.reset_input_buffer()
            return None
        return body[:n]

    def _check_version(self):
        r = self._xfer(0x13)
        if r is None or len(r) < 8:
            raise RuntimeError("XHand: no answer to the version query (0x13): wrong port, power or hand id")
        v = lambda w: f"{w >> 24}.{(w >> 16) & 0xFF}.{w & 0xFFFF}"  # noqa: E731
        self.version = dict(sw=v(int.from_bytes(r[0:4], "little")), hw=v(int.from_bytes(r[4:8], "little")))

    def _cmd_data(self):
        import struct
        kp, ki, kd, tmax, mode = self.gains
        with self.lock:
            tgt = dict(self.tgt)
            now = time.perf_counter()
            if self.ramp is not None and self.gains[3] > 0:
                step = self.max_vel * min(now - self._t_ramp, 0.05) if self._t_ramp else 0.0
                for n in XH_JOINTS:
                    e = tgt[n] - self.ramp[n]
                    self.ramp[n] += max(-step, min(step, e))
                tgt = dict(self.ramp)
            self._t_ramp = now
        # 24 B per knuckle: id u16, kp/ki/kd i16, position f32, tor_max u16, mode u16, res0..3 u16
        return b"".join(struct.pack("<Hhhhf6H", i, kp, ki, kd, tgt[n], tmax, mode, 0, 0, 0, 0)
                        for i, n in enumerate(XH_JOINTS))

    def _parse(self, d):
        import struct
        if len(d) < 24 * 12 + 384 * 5:
            return False
        q, tor = {}, {}
        for i, n in enumerate(XH_JOINTS):
            _id, pos, t = struct.unpack_from("<Hfh", d, 24 * i)  # current comes signed (manual says uint16)
            q[n], tor[n] = float(pos), int(t)
        tips, arr = {}, {}
        for k, name in enumerate(XH_TIPS):
            o = 24 * 12 + 384 * k
            fx, fy, fz = struct.unpack_from("<bbB", d, o)
            tips[name] = [float(fx), float(fy), float(fz)]
            arr[name] = np.frombuffer(d, np.uint8, 360, o + 3).reshape(120, 3)
        with self.lock:
            self.q, self.tor, self.tips, self.tips_array = q, tor, tips, arr
        return True

    def _loop(self):
        while not self.stop.is_set():
            t0 = time.perf_counter()
            try:
                r = self._xfer(0x02, self._cmd_data())
            except Exception:  # noqa: BLE001  (serial error: keep counting, the runner sees stale joints)
                r = None
            if r is not None and self._parse(r):
                self.n_ok += 1
            else:
                self.n_bad += 1
            time.sleep(max(0.0, 0.012 - (time.perf_counter() - t0)))

    def read_joints(self):
        with self.lock:
            return {n: self.q[n] for n in self.joint_names}

    def set_max_vel(self, v):
        self.max_vel = float(v)

    def settled(self, tol=0.03):
        """ramp has reached the targets (the fingers may still be held off them by contact)"""
        with self.lock:
            return self.ramp is None or all(abs(self.tgt[n] - self.ramp[n]) < tol for n in XH_JOINTS)

    def set_targets(self, targets):
        with self.lock:
            for n, v in targets.items():
                if n in self.tgt:
                    self.tgt[n] = self._clamp(n, float(v))

    def read_tactile_raw(self):
        """{"index": [fx, fy, fz], "index_z": fz, ...} raw counts. Use the "<tip>_z" scalar with mode "normal"
        (the sensor's z = the pad normal); the 3-vector needs the sensor->pad rotation for mode "vector3"."""
        with self.lock:
            out = {k: list(v) for k, v in self.tips.items()}
        out.update({f"{k}_z": v[2] for k, v in list(out.items())})
        return out

    def stats(self):
        return dict(ok=self.n_ok, bad=self.n_bad, version=self.version, torque=dict(self.tor or {}))

    def close(self):
        if hasattr(self, "stop"):
            self.stop.set()
            if self.th.is_alive():
                self.th.join(0.5)
        if getattr(self, "ser", None):
            self.ser.close()


# ====================================================================================================== Inspire
# RH56 (FTP) over RS485, Modbus RTU. Probed on our rig: an FTDI FT232R adapter, 921600 bps, id 1 answers a read of
# ANGLE_ACT (reg 1546, 6 words). Actuators (register order): little, ring, middle, index, thumb bend, thumb rotation;
# 0 = closed, 1000 = open. RH56 register map: ANGLE_SET 1486, FORCE_SET 1498, SPEED_SET 1522, ANGLE_ACT 1546.
IN_PORT = "/dev/ttyUSB0"   # fallback only: set hands.support.port in rig.json
IN_BAUD, IN_ID = 921600, 1
IN_ANGLE_SET, IN_FORCE_SET, IN_SPEED_SET, IN_ANGLE_ACT = 1486, 1498, 1522, 1546
# actuator -> (driving sim joint, its range [rad] from inspire_hand_right_ftp.usd, coupled sim joints)
# The coupled (distal) joints follow the driver 1:1 here: the USD has no mimic ratio for them. The policy never
# moves this hand and the sim keeps it open (all 0), so only the open pose has to read right (1000 -> 0 rad).
IN_ACT = [("right_little_1_joint", 1.4381, ["right_little_2_joint"]),
          ("right_ring_1_joint", 1.4381, ["right_ring_2_joint"]),
          ("right_middle_1_joint", 1.4381, ["right_middle_2_joint"]),
          ("right_index_1_joint", 1.4381, ["right_index_2_joint"]),
          ("right_thumb_2_joint", 0.5864, ["right_thumb_3_joint", "right_thumb_4_joint"]),
          ("right_thumb_1_joint", 1.1641, [])]


def crc16_modbus(b):
    c = 0xFFFF
    for x in b:
        c ^= x
        for _ in range(8):
            c = (c >> 1) ^ 0xA001 if c & 1 else c >> 1
    return c


class InspireHand(Hand):
    """Inspire RH56 FTP (right, support hand). Joints only (the policy's support tactile is 0 in the sim: mode none)."""

    def __init__(self, joint_names, start=None, port=IN_PORT, dev_id=IN_ID, speed=None, force=None):
        import threading

        import serial
        self.joint_names = list(joint_names)
        # the reply comes a few ms after the request; a garbled reply is one byte short, so stop on a 2 ms byte gap
        self.ser = serial.Serial(port, IN_BAUD, timeout=0.05, inter_byte_timeout=0.002)
        _low_latency(self.ser)
        self.id, self.lock = dev_id, threading.Lock()
        self.retries, self.n_ok, self.n_bad = 5, 0, 0
        if self._read(IN_ANGLE_ACT, 6) is None:
            raise RuntimeError(f"Inspire: no Modbus answer on {port} (id {dev_id}, {IN_BAUD})")
        if speed is not None:  # default: keep what the hand has (found 100 / 100 on 2026-11-14)
            self._write(IN_SPEED_SET, [int(speed)] * 6)
        if force is not None:
            self._write(IN_FORCE_SET, [int(force)] * 6)
        self.last, self.th = None, None
        self.start_poll()

    def _rtu(self, pdu, nreply):
        import struct
        f = bytes([self.id]) + pdu
        f += struct.pack("<H", crc16_modbus(f))
        # On our rig about 1 reply in 3 comes back with its first bytes garbled (bus turnaround of the FT232R
        # adapter at 921600): retry on a bad CRC. A Modbus read or a repeated ANGLE_SET write is idempotent.
        for _ in range(self.retries):
            with self.lock:
                self.ser.reset_input_buffer()
                self.ser.write(f)
                r = self.ser.read(nreply)
            if len(r) == nreply and crc16_modbus(r[:-2]) == int.from_bytes(r[-2:], "little") and not r[1] & 0x80:
                self.n_ok += 1
                return r
            self.n_bad += 1
            time.sleep(0.002)
        return None

    def _read(self, reg, n):
        import struct
        r = self._rtu(struct.pack(">BHH", 3, reg, n), 5 + 2 * n)
        return None if r is None else list(struct.unpack(">" + "H" * n, r[3:3 + 2 * n]))

    def _write(self, reg, vals):
        import struct
        vals = [int(min(max(v, 0), 1000)) for v in vals]
        pdu = struct.pack(">BHHB", 16, reg, len(vals), 2 * len(vals)) + struct.pack(">" + "H" * len(vals), *vals)
        return self._rtu(pdu, 8) is not None

    def read_raw(self):
        return self._read(IN_ANGLE_ACT, 6)

    # Background poller: a reply takes 15 ms typically but up to ~150 ms with retries, so the 30 Hz loop never waits
    # on this hand; it reads the latest angles (age in self.age()). Targets are written by the same thread.
    def start_poll(self):
        import threading
        self.pending, self.stop_ev = None, threading.Event()
        self.t_last = None
        self.th = threading.Thread(target=self._poll, daemon=True)
        self.th.start()
        t0 = time.time()
        while self.last is None and time.time() - t0 < 1.0:
            time.sleep(0.01)
        if self.last is None:
            raise RuntimeError("Inspire: no angle read within 1 s")

    def _poll(self):
        while not self.stop_ev.is_set():
            out, self.pending = self.pending, None
            if out is not None:
                self._write(IN_ANGLE_SET, out)
            a = self.read_raw()
            if a is not None:
                self.last, self.t_last = a, time.time()
            time.sleep(0.005)

    def age(self):
        return None if self.t_last is None else time.time() - self.t_last

    def read_joints(self):
        a = self.last if getattr(self, "th", None) else (self.read_raw() or self.last)
        if a is None:
            raise RuntimeError("Inspire: angle read failed")
        self.last = a
        q = {}
        for v, (drv, rng, coupled) in zip(a, IN_ACT):
            ang = (1000 - v) / 1000.0 * rng
            q[drv] = ang
            for c in coupled:
                q[c] = ang
        return {n: q.get(n, 0.0) for n in self.joint_names}

    def set_targets(self, targets):
        cur = self.last or [1000] * 6
        out = [1000 - targets[drv] / rng * 1000.0 if drv in targets else v for v, (drv, rng, _) in zip(cur, IN_ACT)]
        if getattr(self, "th", None):
            self.pending = out
        else:
            self._write(IN_ANGLE_SET, out)

    def close(self):
        if getattr(self, "th", None):
            self.stop_ev.set()
            self.th.join(1.0)
        self.ser.close()


def port_for(rig, role, override=None):
    """serial port of the hand of `role` ("pull" = XHand, "support" = Inspire): override (command line) >
    rig.json hands.<role>.port > the module default (XH_PORT / IN_PORT)"""
    if override:
        return override
    port = ((rig or {}).get("hands", {}).get(role) or {}).get("port")
    return port or (XH_PORT if role == "pull" else IN_PORT)


def make(kind, side, joint_names, start=None, hand_speed=1.0, port=None):
    """kind "dummy" | "real"; side "pull" (XHand) | "support" (Inspire); port None = the module default"""
    if kind == "dummy":
        return DummyHand(joint_names, start)
    if kind == "real":
        if side == "pull":
            return XHandHand(joint_names, start, port=port or XH_PORT, max_vel=hand_speed)
        return InspireHand(joint_names, start, port=port or IN_PORT)
    raise ValueError(kind)
