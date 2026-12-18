"""Step 4 of the initial-pose pipeline: both arms (paper App. D.1.1 step 3 and D.1.2), writes the start pose.

    python scripts/init_pose/4_plan.py --object microwave --headless
    # reproduce the released run (arms reset to the configurations the env had then, used as IK retract):
    python scripts/init_pose/4_plan.py --object microwave --headless \\
        --ik-reference configs/init_pose/results/r5_ik_reference.json

Inputs: logs/init_pose/support_region.json (3_support_region.py), configs/init_pose/hand_model.json,
configs/init_pose/handle_grasps.json, configs/init_pose/scenario_franka.yaml.
Outputs (default logs/init_pose/):
    <object>_start_pose.json       the start pose in the schema of configs/start_poses/<object>.json (+ "report")
    support_pose_<object>.json     the full planner record (as configs/init_pose/results/)
    family_<object>.json           every task-hand candidate with its verdict (input of 5_check_candidates.py)

Defaults are the values of the released runs: theta -40..40 deg step 10, lambda -20..40 mm step 10, v 0..10 mm
step 5, 256 IK seeds / 32 returned for the task arm, up to 1200 support poses. Needs Isaac Lab + cuRobo + a GPU;
about 1.5-3 minutes per appliance on one GPU. The start-pose file is not
copied into configs/start_poses; do that by hand after 5_check_candidates.py / 6_refine_grasp.py.
"""

import argparse
import sys

from isaaclab.app import AppLauncher

from bars.init_pose.planner import add_args

parser = add_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.object is None:
    parser.error("--object is required")
simulation_app = AppLauncher(args).app

import os  # noqa: E402
import traceback  # noqa: E402

from bars.init_pose.planner import plan  # noqa: E402

if __name__ == "__main__":
    code = 0
    try:
        plan(args, simulation_app)
    except SystemExit as e:
        print(e)
        code = 0 if e.code in (0, None) else 1
    except BaseException:
        traceback.print_exc()
        code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)  # closing the Kit app can hang after cuRobo; exit hard
