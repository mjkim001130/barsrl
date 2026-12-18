"""Step 6 of the initial-pose pipeline: the stand-off adjustment of the task hand (after the rules).

    # the released microwave pose: the rule output, hand moved onto the bar, thumb left open
    python scripts/init_pose/6_refine_grasp.py --object microwave --headless \\
        --start-pose logs/init_pose/microwave_start_pose.json \\
        --cand "mw:2.7,-45.0,31.1:0.1053,0.05" --out logs/init_pose/microwave_start_pose_refined.json
    # measure where the configured pose holds the hand (no change):
    python scripts/init_pose/6_refine_grasp.py --object airfryer --headless --cand "now:keep:0.5235,0.8725"

Each --cand is "name:x,y,z:thumb1,thumb2[:joint1[:joint2]]": the task hand's control link (left_hand_ee_link)
in the env's handle frame (the grip-bar centre on the moving link, axes of the moving link) in mm, or "keep";
the two thumb joints; optionally joint1 / joint2 of all four fingers. The arm is solved by damped least
squares from the configured pose, keeping its hand orientation (or --quat), then the env's warm-up and a
scripted full pull (no policy) run. --out writes the LAST candidate as a start-pose file (placement and notes
of --start-pose kept, one note added). Needs Isaac Lab + a GPU; well under a minute per candidate.
"""

import argparse
import sys

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--object", default=None, choices=["microwave", "airfryer", "fridge"], help="required")
p.add_argument("--start-pose", default=None, help="start-pose file to start from (default: the configured one)")
p.add_argument("--cand", nargs="+", default=None, help="required, see above")
p.add_argument("--quat", type=float, nargs=4, default=None, help="hand orientation in the handle frame (wxyz)")
p.add_argument("--cmd", type=float, default=-1.0, help="force command of the scripted pull")
p.add_argument("--steps", type=int, default=90, help="control steps of the scripted pull")
p.add_argument("--out", default=None, help="start-pose file of the last candidate")
p.add_argument("--note", default=None, help="note added to the start-pose file")
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
if args.object is None or not args.cand:
    p.error("--object and --cand are required")
simulation_app = AppLauncher(args).app

import json  # noqa: E402
import os  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402

if __name__ == "__main__":
    code = 0
    try:
        import gymnasium as gym

        from bars import layout
        from bars.init_pose import grasp_refine
        from bars.init_pose.sim_env import TASKS, env_cfg

        sp = json.load(open(args.start_pose)) if args.start_pose else dict(layout.start_pose(args.object))
        cfg = env_cfg(args.object, device=args.device or "cuda:0", placement=sp["placement"], joint_pos=sp["joint_pos"])
        cfg.init_stage = 0
        env = gym.make(TASKS[args.object], cfg=cfg).unwrapped
        pose, rows = grasp_refine.run(env, args.cand, args.quat, args.cmd, args.steps)
        if args.out and pose:
            last = grasp_refine.parse_candidate(args.cand[-1])
            note = args.note or (f"Task hand then moved to {[round(1e3 * v, 1) for v in last['xyz']]} mm in the handle frame "
                                 f"(scripts/init_pose/6_refine_grasp.py)" if last["xyz"] else "Checked with 6_refine_grasp.py.")
            out = dict(object=args.object, placement=sp["placement"], joint_pos={k: float(v) for k, v in pose.items()},
                       notes=[*sp.get("notes", []), note])
            if "report" in sp:
                out["report"] = dict(sp["report"], refine=rows[-1])
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            with open(args.out, "w") as f:
                json.dump(out, f, indent=2)
            print(f"wrote {args.out}")
    except SystemExit as e:
        print(e)
        code = 0 if e.code in (0, None) else 1
    except BaseException:
        traceback.print_exc()
        code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
