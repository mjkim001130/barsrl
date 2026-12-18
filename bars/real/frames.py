"""Frame helpers shared by the runner and its tests.

Frames
  root  : the sim bench frame (between the two bases on the mount tops, z up, the robots face -x)
  base  : each arm's own Franka base frame ("O" in libfranka)
  task  : pull arm = the door (or drawer) frame, support arm = its palm (= its ee)
"""
import math

import numpy as np


def wrench_flange_to(T_F_x, w_f):
    """Wrench at the flange (force, moment about the flange origin; flange frame) -> frame x (force, moment about
    x's origin; x frame). T_F_x = pose of x in the flange frame."""
    R, r = T_F_x[:3, :3], T_F_x[:3, 3]
    f, m = w_f[:3], w_f[3:]
    return np.concatenate([R.T @ f, R.T @ (m - np.cross(r, f))])


def door_R_root(door_frame, opening):
    """Door/drawer frame orientation in the root frame for a tracker opening value (> 0 when open).
    door_frame (rig.json appliances.<name>.door_frame): R_closed_root (3x3), axis_root (hinge axis, root frame),
    joint ('revolute'|'prismatic'), open_sign (raw joint = open_sign * opening)."""
    R0 = np.array(door_frame["R_closed_root"], float)
    if door_frame.get("joint", "revolute") != "revolute":
        return R0
    a = np.array(door_frame["axis_root"], float)
    a /= np.linalg.norm(a)
    th = door_frame.get("open_sign", -1) * opening
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    Rz = np.eye(3) + math.sin(th) * k + (1 - math.cos(th)) * k @ k
    return Rz @ R0
