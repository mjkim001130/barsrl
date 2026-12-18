"""Fake arm server: speaks the bars_arm_server UDP protocol so the runner and the tests can be tried without robots.

The dynamics are crude (constant diagonal inertia, no gravity, Franka DH kinematics), it is NOT a simulator of the
real arm: it only exercises the code paths. The controller is the same law (osc_ref = cpp/osc.hpp).
Optional fake environment (mock-only command CMD_MOCK_ENV = 99, sent by test_deploy): a hanging weight, a stiff
spring anchored where the hand was (= touching an object), sensor noise.

    python -m bars.real.testing.mock_arm --name fr3 --cmd-port 50111 --state-port 50110 --q0 "0 -0.3 0 -2.2 0 2.0 0.8"
"""
import argparse
import socket
import threading
import time

import numpy as np

from .. import franka_kin as K
from .. import protocol as P
from . import osc_ref

CMD_MOCK_ENV = 99  # mock only: payload [weight_kg, contact_on, unused, contact_k, noise_nm]

HOLD_K = np.array([600, 600, 600, 600, 250, 150, 50.0])
HOLD_D = np.array([50, 50, 50, 50, 30, 25, 15.0])
INERTIA = np.array([2.5, 2.5, 1.5, 1.5, 0.6, 0.6, 0.3])


def flange_jacobian(q):
    frames, F = K.joint_frames(q)
    pf = F[:3, 3]
    J = np.zeros((6, 7))
    for i, Ti in enumerate(frames):
        z, p = Ti[:3, 2], Ti[:3, 3]
        J[:3, i] = np.cross(z, pf - p)
        J[3:, i] = z
    return F, J


class Mock:
    def __init__(self, a):
        self.a = a
        self.q = np.array([float(x) for x in a.q0.split()])
        self.dq = np.zeros(7)
        self.mode, self.flags, self.t, self.seq, self.cmd_seq = 1, 0, 0.0, 0, 0
        self.q_hold = self.q.copy()
        self.cfg = None
        self.F_T_ee = np.eye(4)
        self.P = dict(osc_ref.DEFAULT)
        self.tgt = None
        self.q_null = self.q.copy()
        self.last_osc = 0.0
        self.osc_new = None
        self.move = None
        self.anchor = None
        self.env = dict(weight=0.0, floor_on=0.0, floor_z=0.0, floor_k=3000.0, noise=0.15)
        self.lock = threading.Lock()
        self.tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.rx.bind(("0.0.0.0", a.cmd_port))
        self.rx.settimeout(0.1)
        self.dest = (a.state_host, a.state_port)
        self.limits = dict(f_stop=80.0, v_stop=0.5, watchdog=0.2, tau=np.array([87, 87, 87, 87, 12, 12, 12.0]), fb_sign=1.0)
        threading.Thread(target=self.recv_loop, daemon=True).start()

    def recv_loop(self):
        while True:
            try:
                buf = self.rx.recv(4096)
            except socket.timeout:
                continue
            d = np.frombuffer(buf, dtype="<f8")
            if d.size != P.CMD_N or d[0] != P.CMD_MAGIC:
                continue
            with self.lock:
                self.handle(int(d[1]), d)

    def handle(self, ct, d):
        p = d[3:]
        self.cmd_seq = d[2]
        if ct == P.CMD_CONFIG:
            self.F_T_ee = p[P.CFG_F_T_EE:P.CFG_F_T_EE + 16].reshape(4, 4, order="F")
            self.P = dict(kp=p[P.CFG_KP:P.CFG_KP + 6].copy(), zeta=p[P.CFG_ZETA], force_sel=p[P.CFG_FORCE_SEL:P.CFG_FORCE_SEL + 6].copy(),
                          force_gain=p[P.CFG_FORCE_GAIN], null_kp=p[P.CFG_NULL_KP], null_zeta=p[P.CFG_NULL_ZETA],
                          joint_damping=p[P.CFG_JOINT_DAMPING], feedback=int(p[P.CFG_FEEDBACK] > 0.5))
            self.limits.update(f_stop=p[P.CFG_F_STOP], v_stop=p[P.CFG_V_STOP], watchdog=p[P.CFG_WATCHDOG],
                               tau=np.abs(p[P.CFG_TAU_LIMIT:P.CFG_TAU_LIMIT + 7]), fb_sign=-1.0 if p[P.CFG_FB_SIGN] < 0 else 1.0)
            self.flags |= P.FLAG_CONFIGURED
        elif ct == P.CMD_HOLD:
            self.mode, self.q_hold = 1, self.q.copy()
            self.flags &= ~(P.FLAG_SAFETY_FORCE | P.FLAG_SAFETY_SPEED | P.FLAG_SAFETY_BOX | P.FLAG_WATCHDOG)
        elif ct == P.CMD_MOVE:
            goal = p[:7].copy()
            vmax = float(np.clip(p[7], 0.02, 0.5))
            T = max(2.0, 1.875 * np.abs(goal - self.q).max() / vmax)
            self.move = dict(start=self.q.copy(), goal=goal, T=T, t=0.0)
            self.mode = 2
            self.flags &= ~P.FLAG_MOVE_DONE
        elif ct == P.CMD_OSC_START and self.flags & P.FLAG_CONFIGURED:
            self.q_null = p[1:8].copy() if p[0] > 0.5 else self.q.copy()
            self.tgt, self.mode, self.last_osc = None, 3, self.t
            self.flags &= ~(P.FLAG_SAFETY_FORCE | P.FLAG_SAFETY_SPEED | P.FLAG_SAFETY_BOX | P.FLAG_WATCHDOG)
        elif ct == P.CMD_OSC:
            self.osc_new = p[:21].copy()
        elif ct == P.CMD_RECOVER:
            self.flags &= ~P.FLAG_REFLEX
        elif ct == CMD_MOCK_ENV:
            self.env.update(weight=p[0], floor_on=p[1], floor_z=p[2], floor_k=p[3], noise=p[4])

    def env_force(self, p_ee):
        f = np.array([0, 0, -9.81 * self.env["weight"]])
        if self.env["floor_on"] > 0.5:  # "touching something": a stiff 3-D spring anchored where the hand was
            if self.anchor is None:
                self.anchor = p_ee.copy()
            f += self.env["floor_k"] * (self.anchor - p_ee)
        else:
            self.anchor = None
        return f

    def run(self):
        dt = 0.001
        next_t = time.perf_counter()
        while True:
            with self.lock:
                self.tick(dt)
            next_t += dt
            sl = next_t - time.perf_counter()
            if sl > 0:
                time.sleep(sl)
            else:
                next_t = time.perf_counter()

    def tick(self, dt):
        self.t += dt
        q, dq = self.q, self.dq
        O_T_F, J_F = flange_jacobian(q)
        O_T_ee = O_T_F @ self.F_T_ee
        r = O_T_ee[:3, 3] - O_T_F[:3, 3]
        J = J_F.copy()
        J[:3] -= osc_ref.skew(r) @ J_F[3:]
        p, R = O_T_ee[:3, 3], O_T_ee[:3, :3]
        v = J @ dq
        M = np.diag(INERTIA)
        f_env = self.env_force(p)
        tau_env = J.T @ np.concatenate([f_env, np.zeros(3)])
        tau_ext = tau_env + self.env["noise"] * np.random.randn(7)  # "estimate" = truth + noise
        w_b = np.linalg.pinv(J_F.T) @ tau_ext
        w_f = np.concatenate([O_T_F[:3, :3].T @ w_b[:3], O_T_F[:3, :3].T @ w_b[3:]])
        if self.mode in (2, 3):
            if np.linalg.norm(w_b[:3]) > self.limits["f_stop"]:
                self.mode, self.q_hold = 1, q.copy(); self.flags |= P.FLAG_SAFETY_FORCE
            elif np.linalg.norm(v[:3]) > self.limits["v_stop"]:
                self.mode, self.q_hold = 1, q.copy(); self.flags |= P.FLAG_SAFETY_SPEED
        if self.mode == 3 and self.t - self.last_osc > self.limits["watchdog"]:
            self.mode, self.q_hold = 1, q.copy(); self.flags |= P.FLAG_WATCHDOG
        e6, fc = np.zeros(6), np.zeros(6)
        if self.mode == 3:
            if self.osc_new is not None:
                c, self.osc_new = self.osc_new, None
                self.last_osc = self.t
                Rt = c[12:21].reshape(3, 3)
                if np.linalg.norm(Rt) < 1e-9:
                    Rt = R
                self.tgt = osc_ref.set_command(p, R, Rt, c[:6], c[6:12], self.q_null)
            if self.tgt is not None:
                tau, e6, fc = osc_ref.compute(self.P, self.tgt, J, M, q, dq, p, R, self.limits["fb_sign"] * w_b[:3])
            else:
                tau = HOLD_K * (self.q_hold - q) - HOLD_D * dq
        elif self.mode == 2:
            m = self.move
            m["t"] += dt
            s = min(m["t"] / m["T"], 1.0)
            h = s ** 3 * (10 - 15 * s + 6 * s * s)
            hd = (30 * s * s - 60 * s ** 3 + 30 * s ** 4) / m["T"]
            tau = HOLD_K * (m["start"] + h * (m["goal"] - m["start"]) - q) + HOLD_D * (hd * (m["goal"] - m["start"]) - dq)
            if s >= 1.0:
                self.mode, self.q_hold = 1, m["goal"].copy()
                self.flags |= P.FLAG_MOVE_DONE
        else:
            tau = HOLD_K * (self.q_hold - q) - HOLD_D * dq
        tau = np.clip(tau, -self.limits["tau"], self.limits["tau"])
        qdd = (tau + tau_env) / INERTIA
        self.dq = dq + qdd * dt
        self.q = q + self.dq * dt
        s = np.zeros(P.STATE_N)
        s[P.MAGIC], s[P.SEQ], s[P.T], s[P.MODE], s[P.FLAGS] = P.STATE_MAGIC, self.seq, self.t, self.mode, self.flags
        s[P.SUCCESS_RATE], s[P.CMD_SEQ], s[P.ROBOT_MODE] = 1.0, self.cmd_seq, 2
        s[P.Q:P.Q + 7], s[P.DQ:P.DQ + 7], s[P.TAU_J:P.TAU_J + 7], s[P.TAU_EXT:P.TAU_EXT + 7] = q, dq, tau, tau_ext
        s[P.O_T_F:P.O_T_F + 16] = O_T_F.ravel(order="F")
        s[P.O_T_EE:P.O_T_EE + 16] = O_T_ee.ravel(order="F")
        s[P.F_EXT_F:P.F_EXT_F + 6] = w_f
        s[P.O_F_EXT:P.O_F_EXT + 6] = w_b
        s[P.K_F_EXT:P.K_F_EXT + 6] = w_f
        s[P.TAU_CMD:P.TAU_CMD + 7], s[P.V_EE:P.V_EE + 6], s[P.POSE_ERR:P.POSE_ERR + 6], s[P.F_CMD:P.F_CMD + 6] = tau, v, e6, fc
        self.seq += 1
        self.tx.sendto(s.astype("<f8").tobytes(), self.dest)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="mock")
    ap.add_argument("--cmd-port", type=int, default=50111)
    ap.add_argument("--state-host", default="127.0.0.1")
    ap.add_argument("--state-port", type=int, default=50110)
    ap.add_argument("--q0", default="0 -0.3 0 -2.2 0 2.0 0.8")
    a = ap.parse_args()
    print(f"[mock {a.name}] FAKE arm (not a simulator): commands udp:{a.cmd_port}, state -> {a.state_host}:{a.state_port}", flush=True)
    Mock(a).run()


if __name__ == "__main__":
    main()
