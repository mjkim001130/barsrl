"""UDP clients: one per arm server (bars_arm_server or mock_arm), and one for the object-state tracker."""
import json
import socket
import threading
import time

import numpy as np

from . import protocol as P


class ArmClient:
    """Talks to one bars_arm_server. Keeps the newest state, the receive rate, and an optional recording."""

    def __init__(self, name, host="127.0.0.1", cmd_port=50111, state_port=50110):
        self.name = name
        self.addr = (host, cmd_port)
        self.tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.rx.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.rx.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 22)
        self.rx.bind(("0.0.0.0", state_port))
        self.rx.settimeout(0.2)
        self.state = None
        self.last_rx = 0.0
        self.rate = 0.0
        self._count, self._t0 = 0, time.time()
        self._rec = None
        self._lock = threading.Lock()
        self.seq = 0
        self.alive = True
        threading.Thread(target=self._loop, daemon=True).start()

    # ---------------------------------------------------------------- receive
    def _loop(self):
        while self.alive:
            try:
                buf = self.rx.recv(4096)
            except socket.timeout:
                continue
            except OSError:
                break
            s = P.parse_state(buf)
            if s is None:
                continue
            now = time.time()
            with self._lock:
                self.state = s
                self.last_rx = now
                if self._rec is not None:
                    self._rec.append(np.concatenate([[now], s]))
            self._count += 1
            if now - self._t0 >= 1.0:
                self.rate = self._count / (now - self._t0)
                self._count, self._t0 = 0, now

    @property
    def connected(self):
        return self.state is not None and time.time() - self.last_rx < 0.5

    def start_record(self):
        with self._lock:
            self._rec = []

    def stop_record(self):
        """(n, 1 + STATE_N): column 0 = receive wall time, then the state packet."""
        with self._lock:
            rec, self._rec = self._rec, None
        return np.array(rec) if rec else np.zeros((0, 1 + P.STATE_N))

    # ---------------------------------------------------------------- send
    def _send(self, ctype, payload=()):
        self.seq += 1
        self.tx.sendto(P.cmd_packet(ctype, self.seq, payload), self.addr)

    def configure(self, payload):
        self._send(P.CMD_CONFIG, payload)

    def hold(self):
        self._send(P.CMD_HOLD)

    def move(self, q_goal, max_vel=0.15):
        self._send(P.CMD_MOVE, list(q_goal) + [max_vel])

    def osc_start(self, q_null=None):
        self._send(P.CMD_OSC_START, [0.0] + [0.0] * 7 if q_null is None else [1.0] + list(q_null))

    def osc(self, delta, wrench, R_task=None):
        Rt = np.zeros(9) if R_task is None else np.asarray(R_task, float).ravel()  # zeros = the ee frame
        self._send(P.CMD_OSC, np.concatenate([delta, wrench, Rt]))

    def recover(self):
        self._send(P.CMD_RECOVER)

    def quit_server(self):
        self._send(P.CMD_QUIT)

    def close(self):
        self.alive = False
        self.rx.close()


class TrackerClient:
    """Receives object_state_tracker.py JSON (--udp host:port), sends 'reset' to its --reset-port."""

    def __init__(self, port=50120, reset_addr=("127.0.0.1", 50121)):
        self.rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.rx.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.rx.bind(("0.0.0.0", port))
        self.rx.settimeout(0.2)
        self.reset_addr = reset_addr
        self.state, self.last_rx, self.rate = None, 0.0, 0.0
        self._count, self._t0 = 0, time.time()
        self._rec = None
        self._lock = threading.Lock()
        self.alive = True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self.alive:
            try:
                buf = self.rx.recv(65536)
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                d = json.loads(buf.decode())
            except ValueError:
                continue
            now = time.time()
            with self._lock:
                self.state, self.last_rx = d, now
                if self._rec is not None:
                    self._rec.append((now, d))
            self._count += 1
            if now - self._t0 >= 1.0:
                self.rate = self._count / (now - self._t0)
                self._count, self._t0 = 0, now

    @property
    def connected(self):
        return self.state is not None and time.time() - self.last_rx < 0.5

    def reset(self):
        self.rx.sendto(b"reset", self.reset_addr)

    def start_record(self):
        with self._lock:
            self._rec = []

    def stop_record(self):
        with self._lock:
            rec, self._rec = self._rec, None
        return rec or []

    def close(self):
        self.alive = False
        self.rx.close()
