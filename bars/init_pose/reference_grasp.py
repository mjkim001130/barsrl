"""Task-hand reference grasps and the candidate family (paper App. D.1.2, handle frame + step 1).

Handle frame: the minimum-volume bounding box of the handle mesh, z along the bar, x pointing away from the
body (``appliance_model.bar_frame``). The handle is classified by the box dimensions
(``appliance_model.classify_handle``) and there is one reference grasp T_ref per handle class: the pose of the
task hand's control link IN THE HANDLE FRAME, plus the finger angles of the hook. Because the grasp belongs to
the handle and not to the appliance, any appliance carrying the same bar gets its task-hand goal without
teaching.

Reference grasps are read off taught contact poses (``read_taught_grasp``, one per appliance) and merged per
handle class only if they agree (``combine``): off the axis along the bar within 20 mm and 10 deg; sliding along
the bar is the same grasp taken higher or lower, so that axis may differ and is averaged.

Step 1 (``family``): T_cand = T_handle . Rot_z(theta) . Trans(lambda z + v n_perp) . T_ref with
|theta| <= 40 deg, lambda in [-20, 40] mm and v in [0, 10] mm (n_perp = the unit vector from the bar out to the
hand, perpendicular to the bar). Pure numpy; ``read_taught_grasp`` needs a running Isaac Lab env.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .geometry import pose_matrix, rz, trans


# -- the handle frame in the simulation ----------------------------------------------------------------------
def handle_frame_world(obj, part_body: str, offset, rot_wxyz) -> np.ndarray:
    """4x4 world pose of the handle frame, from the articulation's part body pose (env 0) and the bar frame
    (pos, quat wxyz) in the part's frame (``appliance_model.load(...)["handle_frame"]``)."""
    i = obj.body_names.index(part_body)
    T = pose_matrix(obj.data.body_pos_w[0, i].cpu().numpy(), obj.data.body_quat_w[0, i].cpu().numpy())
    return T @ pose_matrix(offset, rot_wxyz)


# -- reading and merging reference grasps ------------------------------------------------------------------------
def read_taught_grasp(env, scenario, name: str, appliance: dict) -> dict:
    """The pose the env's reset puts the task hand in, expressed in the handle frame (one appliance).

    ``env`` is the unwrapped Isaac Lab env, already reset; ``appliance`` is ``appliance_model.load(...)``."""
    TA = scenario.robot["task_arm"]
    robot = env.scene["robot"]
    ids, jn = robot.find_joints(TA["joints"], preserve_order=True)
    q = robot.data.joint_pos[0, ids].cpu().numpy()
    hand_ids, hand_names = robot.find_joints(TA["hand_links"], preserve_order=True)
    qh = robot.data.joint_pos[0, hand_ids].cpu().numpy()
    b = robot.body_names.index(TA["ee_link"])
    T_w_hand = pose_matrix(robot.data.body_pos_w[0, b].cpu().numpy(), robot.data.body_quat_w[0, b].cpu().numpy())
    off, rot = appliance["handle_frame"]
    T_w_handle = handle_frame_world(env.scene["object"], scenario.object(name)["part_prim"], off, rot)
    T_h_hand = np.linalg.inv(T_w_handle) @ T_w_hand
    pos = T_h_hand[:3, 3]
    rpy = Rotation.from_matrix(T_h_hand[:3, :3]).as_euler("xyz", degrees=True)
    deg = {n: round(float(np.degrees(v)), 1) for n, v in zip(jn, q)}
    print(f"[{name}] arm joints at reset (deg): {deg}")
    print(f"[{name}] handle type {appliance['handle_type']!r}; {TA['ee_link']} in its frame: pos {np.round(1e3 * pos, 1)} mm, "
          f"rpy {np.round(rpy, 1)} deg")
    return dict(object=name, task=scenario.object(name)["task"], ee_link=TA["ee_link"], handle_type=appliance["handle_type"],
                handle_dims=appliance["handle_dims"], hand_in_handle=T_h_hand.tolist(),
                arm_joints={n: float(v) for n, v in zip(jn, q)}, hand_joints={n: float(v) for n, v in zip(hand_names, qh)})


class GraspDisagreement(ValueError):
    """The taught grasps of one handle class are not one grasp; nothing is merged."""


def _geodesic_deg(A, B) -> float:
    # Euler angles are useless here: the grasp sits at pitch ~90 deg, where roll and yaw trade off freely
    return float(np.degrees(np.linalg.norm(Rotation.from_matrix(A @ B.T).as_rotvec())))


def combine(rows: dict, pos_tol: float = 0.02, rot_tol: float = 10.0) -> dict:
    """Merge the per-appliance grasps of ONE handle class ({object: part dict}) into its reference grasp."""
    T = np.array([np.asarray(r["hand_in_handle"], float) for r in rows.values()])
    P, R = T[:, :3, 3], T[:, :3, :3]
    R_mean = Rotation.from_matrix(R).mean().as_matrix()
    print("  the task hand in the handle frame, per appliance:")
    for n, t in zip(rows, T):
        print(f"    {n:10s} pos {np.round(1e3 * t[:3, 3], 1)} mm   {_geodesic_deg(t[:3, :3], R_mean):5.1f} deg from the mean rotation")
    dp = 1e3 * (P.max(0) - P.min(0))
    dr = max(_geodesic_deg(m, R_mean) for m in R)
    # one axis of the handle frame runs ALONG the bar; sliding along it is the same grasp taken higher or
    # lower, so the widest axis may vary (reported as a range) and the other two must agree
    slide = int(np.argmax(dp))
    perp = [i for i in range(3) if i != slide]
    print(f"  spread across {len(rows)} appliance(s): position {np.round(dp, 1)} mm per axis, rotation {dr:.1f} deg; the widest "
          f"axis ({'xyz'[slide]}, {dp[slide]:.1f} mm) is taken as the slide along the bar")
    if not ((dp[perp] < 1e3 * pos_tol).all() and dr < rot_tol):
        raise GraspDisagreement(
            f"off the sliding axis the grasps differ by {np.round(dp[perp], 1)} mm and {dr:.1f} deg (tolerance "
            f"{1e3 * pos_tol:.0f} mm / {rot_tol:.0f} deg); averaging them would invent a pose nobody taught")
    T_mean = np.eye(4)
    T_mean[:3, :3] = R_mean
    T_mean[:3, 3] = P.mean(0)
    res_p = [1e3 * float(np.linalg.norm((t[:3, 3] - T_mean[:3, 3])[perp])) for t in T]
    res_r = [_geodesic_deg(t[:3, :3], R_mean) for t in T]
    print(f"  one grasp: off the sliding axis every appliance is within {max(res_p):.1f} mm and {max(res_r):.1f} deg of it")
    q = Rotation.from_matrix(R_mean).as_quat()
    first = next(iter(rows.values()))
    return dict(ee_link=first["ee_link"], hand_in_handle=T_mean.tolist(), hand_in_handle_pos=T_mean[:3, 3].tolist(),
                hand_in_handle_quat_wxyz=[q[3], q[0], q[1], q[2]], hand_joints=first["hand_joints"], measured_on=list(rows),
                max_residual_mm=max(res_p), max_residual_deg=max(res_r), slide_axis="xyz"[slide],
                slide_range_mm=float(dp[slide]), per_object={k: v["hand_in_handle"] for k, v in rows.items()})


def combine_dir(parts_dir, pos_tol: float = 0.02, rot_tol: float = 10.0) -> tuple[dict, list]:
    """Merge every ``<parts_dir>/*.json`` (one per appliance) by handle class. Returns (grasps, failures)."""
    files = sorted(Path(parts_dir).glob("*.json"))
    if not files:
        raise FileNotFoundError(f"no per-appliance grasp files in {parts_dir}")
    by_type = {}
    for f in files:
        d = json.load(open(f))
        by_type.setdefault(d.get("handle_type", "unknown"), {})[d["object"]] = d
    out, bad = {}, []
    for htype, rows in sorted(by_type.items()):
        print(f"\n================ handle {htype!r} ================")
        try:
            out[htype] = combine(rows, pos_tol, rot_tol)
        except GraspDisagreement as e:
            print(f"  NOT stored: {e}")
            bad.append((htype, str(e)))
    return out, bad


def load_grasp(path, handle_type: str) -> dict:
    grasps = json.load(open(path))
    if handle_type not in grasps:
        raise KeyError(f"no reference grasp for a {handle_type!r} handle in {Path(path).name} (have {list(grasps)}); "
                       f"record one on any appliance carrying that bar (scripts/init_pose/2_reference_grasp.py)")
    return grasps[handle_type]


# -- step 1: the candidate family ------------------------------------------------------------------------------------
def radial_unit(T_h_hand: np.ndarray) -> np.ndarray:
    """n_perp: unit vector from the bar out to the hand, perpendicular to the bar (handle frame)."""
    v = np.asarray(T_h_hand, float)[:3, 3].copy()
    v[2] = 0.0  # z of the handle frame runs along the bar
    return v / max(np.linalg.norm(v), 1e-9)


def with_backoff(T_h_hand: np.ndarray, backoff_m: float) -> np.ndarray:
    """The grasp moved ``backoff_m`` away from the bar along n_perp."""
    T = np.asarray(T_h_hand, float).copy()
    if backoff_m:
        T[:3, 3] += backoff_m * radial_unit(T)
    return T


def frange(spec) -> np.ndarray:
    """(start, stop, step) -> inclusive range; a step <= 0 gives just ``start``."""
    a, b, s = (float(v) for v in spec)
    return np.arange(a, b + 1e-9, s) if s > 0 else np.array([a])


def family(T_ref: np.ndarray, rot_deg, slide_m, backoff_m) -> list[dict]:
    """Step 1 candidates in the handle frame: Rot_z(theta) Trans(lambda z + v n_perp) T_ref, as dicts with
    rot_deg (theta), slide_m (lambda), backoff_m (v) and T_h (4x4, handle frame). Order: v, theta, lambda."""
    n_perp = radial_unit(T_ref)
    out = []
    for v in frange(backoff_m):
        for th in frange(rot_deg):
            for lam in frange(slide_m):
                T0 = np.asarray(T_ref, float).copy()
                T0[:3, 3] += v * n_perp
                out.append(dict(rot_deg=float(th), slide_m=float(lam), backoff_m=float(v), T_h=trans([0.0, 0.0, lam]) @ rz(th) @ T0))
    return out
