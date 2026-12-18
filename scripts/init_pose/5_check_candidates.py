"""Step 5 of the initial-pose pipeline: the closing test of the task-hand candidates (paper App. D.1.2, step 2).

    python scripts/init_pose/5_check_candidates.py --object microwave --headless \\
        --family logs/init_pose/family_microwave.json --start-pose logs/init_pose/microwave_start_pose.json

One env per candidate of the family file whose verdict is "ok" (all other rules passed; --all-with-q: every
candidate with an IK solution). Each env is reset to --start-pose (default: configs/start_poses/<object>.json)
with the candidate's task-arm configuration, runs the grip-closing warm-up, then pulls with the full force
command while the latch is held shut. Pass: all four distal joints >= 1.2 rad after the warm-up and all four
fingers on the bar for the whole pull. --distal-min 0 gives the test of the released runs (contacts only).
Writes logs/init_pose/check_<object>.json. Needs Isaac Lab + a GPU; about 1 minute.
"""

import argparse
import sys

from isaaclab.app import AppLauncher

from bars.init_pose.params import DISTAL_FLEX_MIN, PULL_STEPS

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--object", default=None, choices=["microwave", "airfryer", "fridge"], help="required")
p.add_argument("--family", default=None, help="family file of 4_plan.py (default logs/init_pose/family_<object>.json)")
p.add_argument("--start-pose", default=None, help="start-pose file the envs reset to (default: the configured one)")
p.add_argument("--steps", type=int, default=PULL_STEPS, help="control steps of the pull")
p.add_argument("--cmd", type=float, default=-1.0, help="force command of the pull (-1 = full pull)")
p.add_argument("--distal-min", type=float, default=DISTAL_FLEX_MIN, help="rad, every distal joint after the warm-up")
p.add_argument("--free", action="store_true", help="latch free as in stage 0: rank by how far the part opens")
p.add_argument("--all-with-q", action="store_true", help="test every candidate with an IK solution, not only 'ok'")
p.add_argument("--out", default=None, help="default logs/init_pose/check_<object>.json")
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
if args.object is None:
    p.error("--object is required")
simulation_app = AppLauncher(args).app

import json  # noqa: E402
import os  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402

if __name__ == "__main__":
    code = 0
    try:
        import gymnasium as gym

        from bars.init_pose import candidate_check
        from bars.init_pose.scenario import WORK_DIR
        from bars.init_pose.sim_env import TASKS, env_cfg

        fam = json.load(open(args.family or WORK_DIR / f"family_{args.object}.json"))
        cands = candidate_check.select(fam, args.all_with_q)
        if not cands:
            raise SystemExit("no candidate to test")
        sp = json.load(open(args.start_pose)) if args.start_pose else None
        cfg = env_cfg(args.object, num_envs=len(cands), device=args.device or "cuda:0",
                      placement=sp and sp["placement"], joint_pos=sp and sp["joint_pos"])
        cfg.init_stage = 0
        env = gym.make(TASKS[args.object], cfg=cfg).unwrapped
        env.reset()
        res = candidate_check.run(env, cands, args.steps, args.cmd, args.free, args.distal_min)
        out = Path(args.out or WORK_DIR / f"check_{args.object}.json")
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w") as f:
            json.dump(res, f, indent=1)
        print(f"wrote {out}: {sum(r['passed'] for r in res)} / {len(res)} candidates pass")
    except SystemExit as e:
        print(e)
        code = 0 if e.code in (0, None) else 1
    except BaseException:
        traceback.print_exc()
        code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
