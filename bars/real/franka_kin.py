"""Franka (Panda/FER and FR3 share the same kinematics) forward kinematics from the official DH table.

Craig (modified) DH, from the Franka docs "Robot and interface specifications":
    T_i = RotX(alpha_{i-1}) TransX(a_{i-1}) RotZ(q_i) TransZ(d_i),  flange = TransZ(0.107) after joint 7.
"""
import numpy as np

A = [0.0, 0.0, 0.0, 0.0825, -0.0825, 0.0, 0.088, 0.0]
D = [0.333, 0.0, 0.316, 0.0, 0.384, 0.0, 0.0, 0.107]
ALPHA = [0.0, -np.pi / 2, np.pi / 2, np.pi / 2, -np.pi / 2, np.pi / 2, np.pi / 2, 0.0]
G = 9.81

# limits from franka_description (fer = Panda, fr3); POSES must lie inside BOTH with a margin
LIMITS = {
    "fr3": np.array([[-2.9007, 2.9007], [-1.8361, 1.8361], [-2.9007, 2.9007], [-3.0770, -0.1169],
                     [-2.8763, 2.8763], [0.4398, 4.6216], [-3.0508, 3.0508]]),
    "panda": np.array([[-2.8973, 2.8973], [-1.7628, 1.7628], [-2.8973, 2.8973], [-3.0718, -0.0698],
                       [-2.8973, 2.8973], [-0.0175, 3.7525], [-2.8973, 2.8973]]),
}
COMMON_LIMITS = np.stack([np.maximum(LIMITS["fr3"][:, 0], LIMITS["panda"][:, 0]),
                          np.minimum(LIMITS["fr3"][:, 1], LIMITS["panda"][:, 1])], axis=1)


def _dh(a, d, alpha, theta):
    ca, sa, ct, st = np.cos(alpha), np.sin(alpha), np.cos(theta), np.sin(theta)
    return np.array([[ct, -st, 0, a],
                     [st * ca, ct * ca, -sa, -d * sa],
                     [st * sa, ct * sa, ca, d * ca],
                     [0, 0, 0, 1.0]])


def joint_frames(q):
    """Returns (list of 7 joint frames 4x4 in base coords, flange 4x4). Joint i rotates about z of frame i."""
    T = np.eye(4)
    frames = []
    for i in range(7):
        T = T @ _dh(A[i], D[i], ALPHA[i], q[i])
        frames.append(T.copy())
    flange = T @ _dh(A[7], D[7], ALPHA[7], 0.0)
    return frames, flange


def flange_pose(q):
    return joint_frames(q)[1]


def load_regressor(q):
    """7x4 matrix Y(q) with  tau_load = Y(q) @ [m, m*cx, m*cy, m*cz]  (c in the flange frame).

    tau_load is the extra joint torque the robot must apply to hold a point mass m at the flange-frame point c
    against gravity -z: tau = dV/dq with V = m*g*z_c(q)   (same convention as franka::Model::gravity).
    For joint i (axis z_i through p_i): tau_i = m*g * ((p_c - p_i) . (e_z x z_i)).
    """
    frames, F = joint_frames(q)
    R, pf = F[:3, :3], F[:3, 3]
    ez = np.array([0.0, 0.0, 1.0])
    Y = np.zeros((7, 4))
    for i, Ti in enumerate(frames):
        w = np.cross(ez, Ti[:3, 2])
        Y[i, 0] = G * (pf - Ti[:3, 3]) @ w
        Y[i, 1:] = G * (R.T @ w)
    return Y
