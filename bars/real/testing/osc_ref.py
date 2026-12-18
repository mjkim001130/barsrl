"""numpy copy of cpp/osc.hpp (the real-robot OSC). Used by the mock arm (mock_arm.py) and by check_osc.py.
Keep the three in step: cpp/osc.hpp, this file, Isaac Lab's OperationalSpaceController (the reference)."""
import numpy as np


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0.0]])


def axis_angle_to_R(w):
    a = np.linalg.norm(w)
    if a <= 1e-6:
        return np.eye(3)
    k = skew(w / a)
    return np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * k @ k


def R_to_quat(R):
    """(w, x, y, z)"""
    t = np.trace(R)
    if t > 0:
        s = 0.5 / np.sqrt(t + 1.0)
        return np.array([0.25 / s, (R[2, 1] - R[1, 2]) * s, (R[0, 2] - R[2, 0]) * s, (R[1, 0] - R[0, 1]) * s])
    i = int(np.argmax(np.diag(R)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = 2.0 * np.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k])
    q = np.zeros(4)
    q[0] = (R[k, j] - R[j, k]) / s
    q[1 + i] = 0.25 * s
    q[1 + j] = (R[j, i] + R[i, j]) / s
    q[1 + k] = (R[k, i] + R[i, k]) / s
    return q


def rot_error(R_cur, R_des):
    q = R_to_quat(R_des @ R_cur.T)
    if q[0] < 0:
        q = -q
    v = q[1:]
    half = np.arctan2(np.linalg.norm(v), q[0])
    ang = 2 * half
    s = np.sin(half) / ang if abs(ang) > 1e-6 else 0.5 - ang * ang / 48
    return v / s


DEFAULT = dict(kp=np.array([300, 300, 300, 80, 80, 80.0]), zeta=1.0, force_sel=np.array([0, 1, 0, 0, 0, 0.0]),
               force_gain=0.1, null_kp=10.0, null_zeta=1.0, joint_damping=5.0, feedback=0)


def set_command(p_cur, R_cur, R_task, delta, wrench_task, q_null):
    Rd = axis_angle_to_R(np.asarray(delta[3:]))
    return dict(p_des=p_cur + R_task @ delta[:3], R_des=R_task @ Rd @ R_task.T @ R_cur,
                w_des=np.concatenate([R_task @ wrench_task[:3], R_task @ wrench_task[3:]]), R_task=R_task, q_null=np.asarray(q_null))


def compute(P, t, J, M, q, dq, p, R, f_meas_b=np.zeros(3)):
    Rt = t["R_task"]
    fs = np.asarray(P["force_sel"], float)
    sm = 1 - fs
    def blk(d3a, d3b):
        X = np.zeros((6, 6))
        X[:3, :3] = Rt @ np.diag(d3a) @ Rt.T
        X[3:, 3:] = Rt @ np.diag(d3b) @ Rt.T
        return X
    kp = np.asarray(P["kp"], float) * sm
    kd = 2 * np.sqrt(kp) * P["zeta"]
    Sm, Sf = blk(sm[:3], sm[3:]), blk(fs[:3], fs[3:])
    Kp, Kd, Kf = blk(kp[:3], kp[3:]), blk(kd[:3], kd[3:]), blk(fs[:3] * P["force_gain"], fs[3:] * P["force_gain"])
    e = np.concatenate([t["p_des"] - p, rot_error(R, t["R_des"])])
    acc = Kp @ e - Kd @ (J @ dq)
    Mi = np.linalg.inv(M)
    L = np.zeros((6, 6))
    L[:3, :3] = np.linalg.inv(J[:3] @ Mi @ J[:3].T)
    L[3:, 3:] = np.linalg.inv(J[3:] @ Mi @ J[3:].T)
    tau = J.T @ Sm @ (L @ acc)
    meas = t["w_des"].copy()
    meas[:3] = f_meas_b if P["feedback"] else 0.0
    tau += J.T @ Sf @ (t["w_des"] + Kf @ (t["w_des"] - meas))
    N = np.eye(7) - J.T @ np.linalg.pinv(J).T
    tau += N @ M @ (P["null_kp"] * (t["q_null"] - q) - 2 * np.sqrt(P["null_kp"]) * P["null_zeta"] * dq)
    tau -= P["joint_damping"] * dq
    return tau, e, Sf @ (t["w_des"] + Kf @ (t["w_des"] - meas))
