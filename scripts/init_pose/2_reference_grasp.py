"""Step 2 of the initial-pose pipeline: the task hand's reference grasps (paper App. D.1.2).

    # (a) read the grasp the env's reset pose holds, in the handle frame (Isaac Lab + GPU, ~1 min each;
    #     one appliance per process: Isaac does not survive several env creations in one run)
    python scripts/init_pose/2_reference_grasp.py read --object microwave --headless
    python scripts/init_pose/2_reference_grasp.py read --object fridge --headless
    python scripts/init_pose/2_reference_grasp.py read --object airfryer --headless
    # (b) merge them per handle class (CPU, seconds) -> logs/init_pose/handle_grasps.json
    python scripts/init_pose/2_reference_grasp.py combine

``read`` writes ``logs/init_pose/grasp_parts/<object>.json``. ``combine`` merges the files of one handle
class only if they are one grasp (within 20 mm / 10 deg off the axis along the bar) and writes nothing for a
class that disagrees.

NOTE. The shipped ``configs/init_pose/handle_grasps.json`` was read off hand-taught contact poses (same task
hand, same printed bars, earlier bench). The released env resets to the FINAL start poses
(configs/start_poses), so ``read`` today returns those poses' grasp (about 15 mm closer to the bar), not the
shipped reference; keep the shipped file to reproduce the released results.
"""

import argparse
import sys

from bars.init_pose import scenario

WORK = scenario.WORK_DIR / "grasp_parts"


def combine(argv):
    import json

    from bars.init_pose.reference_grasp import combine_dir

    ap = argparse.ArgumentParser(prog="2_reference_grasp.py combine")
    ap.add_argument("--parts", default=str(WORK), help="directory `read` wrote to")
    ap.add_argument("--out", default=str(scenario.WORK_DIR / "handle_grasps.json"))
    ap.add_argument("--pos-tol", type=float, default=0.02, help="agreement in position off the bar axis [m]")
    ap.add_argument("--rot-tol", type=float, default=10.0, help="agreement in rotation [deg]")
    a = ap.parse_args(argv)
    out, bad = combine_dir(a.parts, a.pos_tol, a.rot_tol)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"\n  wrote {a.out} with {len(out)} handle type(s): {list(out)}")
    if bad:
        raise SystemExit(1)


def read(argv):
    from isaaclab.app import AppLauncher

    ap = argparse.ArgumentParser(prog="2_reference_grasp.py read")
    ap.add_argument("--object", default=None, choices=["microwave", "airfryer", "fridge"], help="required")
    ap.add_argument("--scenario", default=str(scenario.DEFAULT_SCENARIO))
    ap.add_argument("--out", default=None, help="default: logs/init_pose/grasp_parts/<object>.json")
    AppLauncher.add_app_launcher_args(ap)
    a = ap.parse_args(argv)
    if a.object is None:
        ap.error("--object is required")
    app = AppLauncher(a).app  # noqa: F841  (keeps the Kit app alive)

    import json
    import os
    import traceback
    from pathlib import Path

    import gymnasium as gym

    from bars.init_pose import appliance_model
    from bars.init_pose.reference_grasp import read_taught_grasp
    from bars.init_pose.sim_env import TASKS, env_cfg

    code = 0
    try:
        S = scenario.load(a.scenario)
        env = gym.make(TASKS[a.object], cfg=env_cfg(a.object, device=a.device or "cuda:0")).unwrapped
        env.reset()
        part = read_taught_grasp(env, S, a.object, appliance_model.load(S, a.object))
        out = Path(a.out or WORK / f"{a.object}.json")
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w") as f:
            json.dump(part, f, indent=1)
        print(f"  wrote {out}")
    except BaseException:
        traceback.print_exc()
        code = 1
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)  # closing the Kit app can hang after an env; exit hard


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("read", "combine"):
        print(__doc__)
        raise SystemExit("usage: 2_reference_grasp.py {read,combine} ...")
    (read if sys.argv[1] == "read" else combine)(sys.argv[2:])
