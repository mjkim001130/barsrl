"""Step 3 of the placement region: check a start table in the simulation, where the arm and hand collision
geometry is exact. Every env resets from a random row of ``configs/start_tables/<object>.npz``, runs the
warm-up (the task hand closes on the bar, the arms hold), and the script reports per row whether

    held      the task hand's fingers are on the bar at the end of the warm-up (the shaping gate of training)
    calm      no termination fired during the warm-up (hand overload, appliance moved, robot blew up)

and compares with the plain task (shipped start pose only). Rows that fail can be dropped with --prune.

    python scripts/placement/3_check_in_sim.py --headless --object microwave
    python scripts/placement/3_check_in_sim.py --headless --object microwave --prune   # rewrites the table
"""

import argparse
import json
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--object", required=True, choices=["microwave", "airfryer", "fridge"])
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--rounds", type=int, default=4, help="resets per env (rows are drawn at random)")
parser.add_argument("--prune", action="store_true", help="drop rows that ever failed and rewrite the table")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

import bars.sim  # noqa: E402,F401  registers the tasks
from bars.paths import REPO_ROOT  # noqa: E402
from bars.sim.env import WARMUP_STEPS  # noqa: E402
from bars.sim.env_cfg import CONTACT_FORCE_THRESHOLD  # noqa: E402
from bars.sim.mdp.rewards import contacts_held  # noqa: E402
from bars.sim.placement import load_start_table, start_rows  # noqa: E402
from bars.robot_spec import FINGER_SENSORS  # noqa: E402

TASK = {"microwave": "Bars-Microwave-Placement-v0", "airfryer": "Bars-Airfryer-Placement-v0", "fridge": "Bars-Fridge-Placement-v0"}


def main():
    table_path = str(REPO_ROOT / "configs" / "start_tables" / f"{args.object}.npz")
    table = load_start_table(table_path)
    n_rows = len(table["x"])
    cfg = parse_env_cfg(TASK[args.object], device="cuda:0", num_envs=args.num_envs)
    cfg.init_stage = 5  # free appliance, as in the final training stage
    env = gym.make(TASK[args.object], cfg=cfg)
    u = env.unwrapped
    tries = np.zeros(n_rows, dtype=int)
    fails = np.zeros(n_rows, dtype=int)
    zero = torch.zeros(u.num_envs, u.action_manager.total_action_dim, device=u.device)
    with torch.inference_mode():
        for _ in range(args.rounds):
            u.reset()
            calm = torch.ones(u.num_envs, dtype=torch.bool, device=u.device)
            for _ in range(WARMUP_STEPS + 1):
                _, _, terminated, truncated, _ = u.step(zero)
                calm &= ~(terminated | truncated)
            held = contacts_held(u, CONTACT_FORCE_THRESHOLD, FINGER_SENSORS)
            rows = start_rows(u).cpu().numpy()
            ok = (held & calm).cpu().numpy()
            np.add.at(tries, rows, 1)
            np.add.at(fails, rows, (~ok).astype(int))
            print(f"round: held {held.float().mean():.3f}, calm {calm.float().mean():.3f}", flush=True)
    seen = tries > 0
    print(f"[{args.object}] rows seen {seen.sum()}/{n_rows}; rows that ever failed {(fails[seen] > 0).sum()}; "
          f"row 0 (shipped pose) failed {fails[0]}/{tries[0]}", flush=True)
    if args.prune:
        keep = ~(fails > 0)
        keep[0] = True
        data = dict(np.load(table_path))
        n = len(data["x"])
        for k, v in data.items():
            if v.ndim >= 1 and len(v) == n and k not in ("x_nominal", "half_widths", "hand_joint_names", "hand_joint_pos"):
                data[k] = v[keep]
        np.savez_compressed(table_path, **data)
        print(f"pruned the table to {keep.sum()} rows: {table_path}", flush=True)
        report_path = table_path.replace(".npz", "_report.json")
        if os.path.exists(report_path):
            with open(report_path) as f:
                report = json.load(f)
            report["sim_check"] = {"rounds": args.rounds, "num_envs": args.num_envs, "rows_before": int(n),
                                   "rows_seen": int(seen.sum()), "rows_failed": int((fails[seen] > 0).sum()),
                                   "rows_after": int(keep.sum())}
            with open(report_path, "w") as f:
                json.dump(report, f, indent=1)


try:
    main()
    print("CHECK_DONE", flush=True)
except Exception:
    import traceback

    traceback.print_exc()
    print("CHECK_FAILED", flush=True)
os._exit(0)  # skip app.close(), which can hang after a headless run
