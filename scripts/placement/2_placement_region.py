"""Step 2 of the placement region (paper App. D.1.3): decide whether an initial pose exists for an appliance on
the bench, construct placements in closed form (eq. 13-15), and write a start table of placements inside the
placement region W for the ``Bars-*-Placement-v0`` tasks. CPU only (pinocchio), a few minutes per appliance.

    python scripts/placement/2_placement_region.py --object microwave
    python scripts/placement/2_placement_region.py --object airfryer --rows 1024 --half-widths 0.10,0.10,20

Needs ``configs/placement/<object>_frames.json`` (step 1). Writes
    configs/start_tables/<object>.npz         the start table (placements x and both arms' configurations)
    configs/start_tables/<object>_report.json the existence test (H1)-(H3) and statistics of the table

The report follows the summary of App. D.1.3:
    (H1) F_t and F_s are nonempty at the two hand heights
    (H2) eq. 13 has a solution (eq. 15 constructs one)
    (H3) at one of the constructed placements the first joints are within range, d > d_min, and (iii) holds
"""

import argparse
import json
import math
import time

import numpy as np

from bars.init_pose.placement_region import (
    D_MIN, SIGMA0, PlacementProblem, closed_form_placements, reachable_set, sample_region,
)
from bars.layout import contact_pose
from bars.paths import REPO_ROOT


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--object", required=True, choices=["microwave", "airfryer", "fridge"])
    ap.add_argument("--rows", type=int, default=512, help="placements in the start table")
    ap.add_argument("--half-widths", default="0.08,0.08,15", help="sampling box around the nominal placement: dx m, dy m, dyaw deg")
    ap.add_argument("--h3-tests", type=int, default=50, help="constructed placements tested for (H3)")
    ap.add_argument("--joint-margin-deg", type=float, default=0.0, help="extra margin to the joint ranges (eq. 10 has none)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="default: configs/start_tables/<object>.npz")
    args = ap.parse_args()

    P = PlacementProblem(args.object, joint_margin=math.radians(args.joint_margin_deg))
    frames = P.frames

    # 0) the pinocchio arms must reproduce the simulation at the shipped start pose
    for role, side in (("task", "left"), ("support", "right")):
        err = np.linalg.norm(P.arms[role].fk(P.hands[role].q_nominal)[:3, 3] - np.asarray(frames["hands"][role]["T_root"])[:3, 3])
        assert err < 1e-3, f"{role}: FK differs from the simulation by {1000 * err:.2f} mm"
    nominal = P.evaluate(P.x_nominal)
    print(f"[{args.object}] nominal placement x = ({P.x_nominal[0]:.3f}, {P.x_nominal[1]:.3f}, {math.degrees(P.x_nominal[2]):.1f} deg)"
          f" valid: {nominal.ok} {nominal.reasons or ''}")
    print("    " + ", ".join(f"{k} {v:.3f}" for k, v in nominal.margins.items()))

    # 1) reachable sets F_t, F_s (Proposition 1)
    t0 = time.time()
    sets = {role: reachable_set(P, role) for role in ("task", "support")}
    h1 = all(s.ok.any() for s in sets.values())
    print(f"(H1) F_t {int(sets['task'].ok.sum())} cells, F_s {int(sets['support'].ok.sum())} cells "
          f"(1 cm x 2 deg grid around the start pose, {time.time() - t0:.1f} s): {'holds' if h1 else 'FAILS'}")

    # 2) eq. 13-15
    constructed = closed_form_placements(P, sets) if h1 else []
    h2 = len(constructed) > 0
    print(f"(H2) eq. 15 constructs {len(constructed)} placements: {'holds' if h2 else 'FAILS'}")

    # 3) (H3) on a sample of the constructed placements
    rng = np.random.default_rng(args.seed)
    picks = rng.choice(len(constructed), min(args.h3_tests, len(constructed)), replace=False) if h2 else []
    h3_ok = [constructed[i] for i in picks if P.evaluate(constructed[i]["x"]).ok]
    h3 = len(h3_ok) > 0
    print(f"(H3) {len(h3_ok)}/{len(picks)} constructed placements pass the first-joint ranges, d > d_min and (iii): "
          f"{'holds -> W has positive area' if h3 else 'FAILS'}")

    # 4) start table: placements of W around the nominal one
    hw = [float(v) for v in args.half_widths.split(",")]
    hw[2] = math.radians(hw[2])
    t0 = time.time()
    rows, tried = sample_region(P, args.rows, tuple(hw), seed=args.seed)
    rows = [P.evaluate(P.x_nominal)] + rows[: args.rows - 1] if nominal.ok else rows  # row 0 = the shipped placement
    print(f"start table: {len(rows)} placements of W from {tried} draws in +-({hw[0]:.2f} m, {hw[1]:.2f} m, "
          f"{math.degrees(hw[2]):.0f} deg) ({time.time() - t0:.1f} s)")
    if not rows:
        raise SystemExit("no valid placement in the sampling box")

    out = args.out or str(REPO_ROOT / "configs" / "start_tables" / f"{args.object}.npz")
    (REPO_ROOT / "configs" / "start_tables").mkdir(parents=True, exist_ok=True)
    x = np.array([r.x for r in rows])
    margins = {k: np.array([r.margins.get(k, np.nan) for r in rows]) for k in rows[0].margins}
    hand = {k: v for k, v in contact_pose(args.object).items() if not k.startswith(("left_joint", "right_joint"))}
    np.savez_compressed(
        out,
        object=args.object,
        x=x,
        q_left=np.array([r.q["task"] for r in rows]),
        q_right=np.array([r.q["support"] for r in rows]),
        x_nominal=np.array(P.x_nominal),
        half_widths=np.array(hw),
        hand_joint_names=np.array(list(hand)),
        hand_joint_pos=np.array(list(hand.values())),
        **{f"margin_{k}": v for k, v in margins.items()},
    )
    report = {
        "object": args.object,
        "parameters": {"d_min_m": D_MIN, "sigma0": SIGMA0, "eta_task": P.arms["task"].eta, "eta_support": P.arms["support"].eta,
                       "F_pull_max_N": P.f_pull, "F_press_max_N": P.f_press, "joint_margin_deg": args.joint_margin_deg},
        "nominal": {"x": list(P.x_nominal), "valid": nominal.ok, "reasons": nominal.reasons, "margins": nominal.margins},
        "H1": {"holds": h1, "F_t_cells": int(sets["task"].ok.sum()), "F_s_cells": int(sets["support"].ok.sum())},
        "H2": {"holds": h2, "constructed": len(constructed)},
        "H3": {"holds": h3, "tested": len(picks), "passed": len(h3_ok), "example": h3_ok[0]["x"] if h3 else None},
        "table": {"rows": len(rows), "draws": tried, "half_widths": hw,
                  "x_range": [x.min(0).tolist(), x.max(0).tolist()],
                  "margins_min": {k: float(np.nanmin(v)) for k, v in margins.items()}},
    }
    with open(out.replace(".npz", "_report.json"), "w") as f:
        json.dump(report, f, indent=1)
    print(f"wrote {out} and {out.replace('.npz', '_report.json')}")


if __name__ == "__main__":
    main()
