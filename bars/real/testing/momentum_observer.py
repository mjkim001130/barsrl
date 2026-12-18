"""Sensorless external-torque estimate: generalized momentum observer.

    De Luca, Mattone, "Sensorless robot collision detection and hybrid force/motion control", ICRA 2005.
    Haddadin, De Luca, Albu-Schaeffer, "Robot collisions: a survey on detection, isolation, and identification", T-RO 2017.

Robot dynamics:  M(q) ddq + C(q, dq) dq + g(q) = tau + tau_ext,   tau_ext = J^T F_ext.
With the generalized momentum p = M dq:   dp/dt = tau + C^T dq - g + tau_ext,   C^T dq = Mdot dq - C dq.
Residual:   r(t) = K [ p(t) - p(0) - int_0^t (tau + Mdot dq - C dq - g + r) ds ]   =>   dr/dt = K (tau_ext - r),
i.e. r is tau_ext through a first-order low-pass with cut-off K / (2 pi) Hz. No acceleration, no inverse of M.

tau  = joint torque acting on the links (Franka: the joint torque sensors tau_J; simulator: the applied torque)
c    = C dq (libfranka model.coriolis; PhysX coriolis-and-centrifugal compensation forces)
g    = gravity torque (libfranka model.gravity, includes the configured hand; 0 in the simulator: gravity is off)
Mdot = backward difference of M between two calls.
The same class (same discretisation) is used in cpp/momentum_observer.hpp and in the simulator (torch).
This numpy version is the reference that check_observer.py compares the C++ one against.
"""
import numpy as np


class MomentumObserver:
    def __init__(self, n, cutoff_hz):
        self.n, self.K = n, 2.0 * np.pi * cutoff_hz
        self.ready = False

    def reset(self):
        self.ready = False

    def update(self, M, dq, tau, c, g, dt):
        """One step; returns r (estimate of tau_ext). M may be the rows of the mass matrix for the observed joints
        (n x m) with dq the full velocity (m); tau, c, g are for the observed joints (n)."""
        p = M @ dq
        if not self.ready:
            self.M_prev, self.p0 = M.copy(), p.copy()
            self.I_beta, self.I_r, self.r = np.zeros(self.n), np.zeros(self.n), np.zeros(self.n)
            self.ready = True
            return self.r
        Mdot_dq = (M - self.M_prev) @ dq / dt
        self.M_prev = M.copy()
        self.I_beta += (tau + Mdot_dq - c - g) * dt
        # implicit in r (stable for any K dt):  r = K (p - p0 - I_beta - I_r - r dt)
        self.r = self.K * (p - self.p0 - self.I_beta - self.I_r) / (1.0 + self.K * dt)
        self.I_r += self.r * dt
        return self.r


def wrench_from_torque(J, r, damping=0.02):
    """Least-squares wrench with J^T F = r (J: 6 x n, at the point and in the frame the wrench is wanted).
    Damped so that it stays bounded near a singular arm posture."""
    return np.linalg.solve(J @ J.T + damping ** 2 * np.eye(6), J @ r)
