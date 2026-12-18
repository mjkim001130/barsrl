"""Planner record -> start-pose file, and comparison of two planner records (paper App. D.1, output).

The training env reads ``configs/start_poses/<object>.json``:

    {"object": ..., "placement": {"front_gap", "center_y"}, "joint_pos": {joint: rad}, "notes": [...],
     "report": {...}}     # "report" is optional and ignored by the env

The planner (``planner.py``) keeps a fuller record (the format of ``configs/init_pose/results/support_pose_*.json``);
``to_start_pose`` turns one into the env's schema. Pure python:

    python -m bars.init_pose.start_pose convert configs/init_pose/results/support_pose_microwave.json --out /tmp/mw.json
    python -m bars.init_pose.start_pose compare logs/init_pose/microwave_record.json configs/init_pose/results/support_pose_microwave.json
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from .. import layout as L

ARM_ORDER = [f"left_joint{i}" for i in range(1, 8)] + [f"right_joint{i}" for i in range(1, 8)]


def _r(v, nd=5):
    return round(float(v), nd)


def report(record: dict) -> dict:
    """The numbers worth keeping next to a start pose: torque ratios, sigma_min, clearances, press, grasp."""
    t = record.get("torque") or {}
    left, right = t.get("left") or {}, t.get("right") or {}
    g = record.get("grasp") or {"theta_deg": left.get("rot_deg"), "lambda_m": left.get("slide_m"), "v_m": left.get("backoff_m")}
    return dict(
        support_press_N=_r(record["press_N"], 2),
        region_optimum_N=_r(record["region_optimum_N"], 2),
        pull_cap_N=t.get("pull_n"), press_cap_N=t.get("press_n"),
        grasp=dict(theta_deg=g.get("theta_deg"), lambda_mm=None if g.get("lambda_m") is None else _r(1e3 * g["lambda_m"], 1),
                   v_mm=None if g.get("v_m") is None else _r(1e3 * g["v_m"], 1), all_rules_met=left.get("all_filters")),
        task_arm=dict(torque_ratio_real=left.get("real_ratio"), torque_ratio_sim=left.get("sim_ratio"),
                      sigma_min=left.get("sigma_min"), limit_margin_deg=left.get("limit_margin_deg"),
                      arm_clearance_mm=left.get("arm_clear_mm"), hand_clearance_mm=left.get("clearance_mm"),
                      hand_clearance_to=left.get("clearance_worst"), bar_penetration_mm=left.get("bar_pen_mm")),
        support_arm=dict(torque_ratio_sim_max=right.get("sim_ratio_max"), torque_ratio_real_max=right.get("real_ratio_max"),
                         sigma_min=right.get("sigma_min"), limit_margin_deg=right.get("limit_margin_deg"),
                         arm_clearance_mm=right.get("arm_clearance_mm"), hand_clearance_mm=right.get("clearance_mm"),
                         hand_clearance_to=right.get("clearance_by")),
        clearance_to_task_arm_mm=_r(1e3 * record["arm_clearance_m"], 1),
        support_pose_object_frame=dict(palm=[_r(v, 4) for v in record["object_frame"]["palm"]],
                                       finger_yaw_deg=record["object_frame"]["finger_yaw_deg"]),
    )


def to_start_pose(record: dict, placement: dict | None = None, notes: list[str] | None = None,
                  with_report: bool = True) -> dict:
    """A planner record in the schema of ``configs/start_poses/<object>.json``."""
    name = record["appliance"]
    joints = {**record["task_arm_joints"], **record["support_arm_joints"]}
    joint_pos = {k: _r(joints[k]) for k in ARM_ORDER}
    joint_pos.update({k: _r(v) for k, v in record["task_hand_joints"].items()})
    if notes is None:
        t = (record.get("torque") or {}).get("left") or {}
        notes = [f"Rules of Appendix D.1 (bars.init_pose.planner), grasp: rotation {t.get('rot_deg', 0.0):+.0f} deg, "
                 f"slide {1e3 * t.get('slide_m', 0.0):+.0f} mm, stand-off {1e3 * t.get('backoff_m', 0.0):.0f} mm.",
                 f"Support press at this pose: {record['press_N']:.1f} N."]
    out = dict(object=name, placement=dict(placement or record.get("placement") or L.placement(name)),
               joint_pos=joint_pos, notes=list(notes))
    if with_report:
        out["report"] = report(record)
    return out


def compare(a: dict, b: dict, joint_tol_deg: float = 1.0, press_tol_N: float = 0.05) -> list[str]:
    """Differences between two planner records that matter for the start pose ([] if they agree)."""
    out = []
    if abs(a["press_N"] - b["press_N"]) > press_tol_N:
        out.append(f"press force {a['press_N']:.2f} vs {b['press_N']:.2f} N")
    pa, pb = np.asarray(a["object_frame"]["palm"]), np.asarray(b["object_frame"]["palm"])
    if np.abs(pa - pb).max() > 1e-4 or abs(a["object_frame"]["finger_yaw_deg"] - b["object_frame"]["finger_yaw_deg"]) > 1e-6:
        out.append(f"support pose {np.round(pa, 4).tolist()} @ {a['object_frame']['finger_yaw_deg']} deg vs "
                   f"{np.round(pb, 4).tolist()} @ {b['object_frame']['finger_yaw_deg']} deg")
    ta, tb = (a.get("torque") or {}).get("left") or {}, (b.get("torque") or {}).get("left") or {}
    ga = (ta.get("rot_deg"), round(1e3 * ta.get("slide_m", 0.0)), round(1e3 * ta.get("backoff_m", 0.0)))
    gb = (tb.get("rot_deg"), round(1e3 * tb.get("slide_m", 0.0)), round(1e3 * tb.get("backoff_m", 0.0)))
    if ga != gb:
        out.append(f"grasp (theta deg, lambda mm, v mm) {ga} vs {gb}")
    for key in ("support_arm_joints", "task_arm_joints"):
        ja, jb = a[key], b[key]
        d = {k: float(np.degrees(abs(ja[k] - jb[k]))) for k in ja}
        worst = max(d, key=d.get)
        if d[worst] > joint_tol_deg:
            out.append(f"{key}: up to {d[worst]:.2f} deg apart ({worst})")
    for key in ("n_region", "n_reachable", "n_clear_of_task_arm"):
        if a.get(key) != b.get(key):
            out.append(f"{key} {a.get(key)} vs {b.get(key)}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert", help="planner record -> start-pose file")
    c.add_argument("record")
    c.add_argument("--out", required=True)
    c.add_argument("--no-report", action="store_true")
    k = sub.add_parser("compare", help="compare two planner records")
    k.add_argument("a")
    k.add_argument("b")
    k.add_argument("--joint-tol-deg", type=float, default=1.0)
    a = ap.parse_args()
    if a.cmd == "convert":
        out = to_start_pose(json.load(open(a.record)), with_report=not a.no_report)
        with open(a.out, "w") as f:
            json.dump(out, f, indent=2)
        print(f"wrote {a.out}")
    else:
        diffs = compare(json.load(open(a.a)), json.load(open(a.b)), a.joint_tol_deg)
        print("\n".join(diffs) if diffs else "the two records agree (press, support pose, grasp, joints, counts)")
        raise SystemExit(1 if diffs else 0)


if __name__ == "__main__":
    main()
