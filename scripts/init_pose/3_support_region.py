"""Step 3 of the initial-pose pipeline: the support region (paper App. D.1.1, steps 1 and 2).

    python scripts/init_pose/3_support_region.py                          # all three appliances
    python scripts/init_pose/3_support_region.py --object microwave --figure-dir logs/init_pose/figures
    # the heat map at the pose the planner chose (step 3 overlaid):
    python scripts/init_pose/3_support_region.py --object microwave --figure-dir logs/init_pose/figures \\
        --chosen configs/init_pose/results/support_pose_microwave.json

For every appliance: every support-hand pose (x, y, yaw on a 5 mm x 5 deg grid of the top surface) that passes
the contact rules of step 1, with the press force of eq. 11 (step 2). Output (default
``logs/init_pose/support_region.json``, about 1 MB for the three) is the input of 4_plan.py.

The appliance stands at the placement of configs/start_poses/<object>.json unless --front-gap / --center-y are
given (one appliance only); the placement is stored with the region and the planner spawns the appliance there.
CPU only (``pxr`` + trimesh, no Kit app); about 5 s per appliance, 15 s for the three.
"""

import argparse
import json
import time
from pathlib import Path

from bars.init_pose import scenario
from bars.init_pose.params import ARM_SIDE_SLACK, PAD_MARGIN, YAW_STEP_DEG

OBJECTS = ["microwave", "airfryer", "fridge"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--object", choices=OBJECTS, action="append", help="repeatable; default: all three")
    ap.add_argument("--scenario", default=str(scenario.DEFAULT_SCENARIO))
    ap.add_argument("--out", default=str(scenario.WORK_DIR / "support_region.json"))
    ap.add_argument("--front-gap", type=float, default=None, help="m, table edge -> appliance front (one --object)")
    ap.add_argument("--center-y", type=float, default=None, help="m, table centre line -> appliance centre (one --object)")
    ap.add_argument("--pad-margin", type=float, default=PAD_MARGIN, help="m, flat border around the pads (d_min)")
    ap.add_argument("--psi-step", type=float, default=YAW_STEP_DEG, help="deg, yaw grid")
    ap.add_argument("--arm-side-slack", type=float, default=ARM_SIDE_SLACK,
                    help="m the casing + thumb may cross the centre line toward the task arm")
    ap.add_argument("--figure-dir", default=None, help="write support_region_<object>.png heat maps here")
    ap.add_argument("--chosen", default=None, help="planner record (or a directory of support_pose_<object>.json): "
                                                   "draw the pose the planner chose instead of the region optimum")
    a = ap.parse_args()
    names = a.object or OBJECTS
    placements = {}
    if a.front_gap is not None or a.center_y is not None:
        if len(names) != 1:
            ap.error("--front-gap / --center-y need exactly one --object")
        from bars import layout

        p = dict(layout.placement(names[0]))
        p.update({k: v for k, v in (("front_gap", a.front_gap), ("center_y", a.center_y)) if v is not None})
        placements[names[0]] = p

    from bars.init_pose.support_region import run

    S = scenario.load(a.scenario)
    print(f"[scenario] {S}")
    t0 = time.time()
    out, keep, (draw, heights, fingers) = run(S, names, placements=placements, arm_side_slack=a.arm_side_slack,
                                              pad_margin=a.pad_margin, psi_step_deg=a.psi_step)
    print(f"steps 1-2 took {time.time() - t0:.0f} s")
    path = Path(a.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():  # keep the other appliances of an earlier run
        old = json.load(open(path))
        old.update(out)
        out = old
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {path}")

    if a.figure_dir:
        from bars.init_pose.figures import chosen_best, region_figure

        Path(a.figure_dir).mkdir(parents=True, exist_ok=True)
        for name, (d, best, ctx) in keep.items():
            record = None
            if a.chosen:
                q = Path(a.chosen)
                q = q / f"support_pose_{name}.json" if q.is_dir() else q
                if q.exists():
                    record = json.load(open(q))
                    if record.get("appliance", name) != name:
                        record = None
                    else:
                        best = chosen_best(record, best, ctx)
            fig = Path(a.figure_dir) / f"support_region_{name}.png"
            region_figure(name, d, best, ctx, draw, heights, fig, S.robot["support_hand"], fingers, robot=record)
            print(f"wrote {fig}")


if __name__ == "__main__":
    main()
