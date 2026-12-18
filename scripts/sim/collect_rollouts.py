"""Roll out a trained expert and save its episodes, one .npz per episode, for distillation into another policy.

    # successful episodes of the released microwave expert, appliance placement drawn from the placement region
    python scripts/sim/collect_rollouts.py --headless --task Bars-Microwave-Placement-v0 \
        --policy policies/microwave/policy.pt --episodes 1000 --out data/rollouts/microwave

Each episode file holds, per control step t (30 Hz, from the first step after reset, warm-up included):
    obs_policy      [T, 217]  the expert's observation (layout in meta.json: names, offsets, dims)
    obs_privileged  [T, 14]   the critic's privileged inputs (true friction, latch threshold, margins, ...)
    actions         [T, 25]   the expert's action (deterministic mean)
    rewards         [T]
    joint_pos       [T, J]    every robot joint (arms and both hands; names in meta.json)
    joint_vel       [T, J]
    object_pose     [T, 7]    appliance root in the env frame (x y z qw qx qy qz)
    opening         [T]       door angle (rad) / drawer travel (m) of the moving part
The first ``warmup_steps`` (meta.json) rows are the scripted warm-up: the env replaced the recorded actions by
the grip-closing command, so a student should be trained on the rows after it (or on the scripted command).
Plus scalars: success, length, start_row (row of the start table, -1 for the fixed-placement tasks) and the
placement x = (p_x, p_y, yaw). Camera images are not recorded here: add a camera to the scene config and
store its output next to these arrays (docs/extending.md).
"""

import argparse
import json
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", default="Bars-Microwave-Placement-v0")
parser.add_argument("--policy", default=None, help="exported TorchScript policy.pt")
parser.add_argument("--checkpoint", default=None, help="rsl_rl model_*.pt (instead of --policy)")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--episodes", type=int, default=100, help="episodes to save")
parser.add_argument("--keep-failures", action="store_true", help="save failed episodes too (default: successes only)")
parser.add_argument("--stage", type=int, default=5, help="curriculum stage (5 = final: free appliance, full randomization)")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--out", required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import importlib.metadata  # noqa: E402

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import bars.sim  # noqa: E402,F401  registers the tasks
from bars.sim.agent_cfg import PPORunnerCfg  # noqa: E402
from bars.sim.env import WARMUP_STEPS  # noqa: E402

FIELDS = ("obs_policy", "obs_privileged", "actions", "rewards", "joint_pos", "joint_vel", "object_pose", "opening")


def main():
    assert args.policy or args.checkpoint, "give --policy or --checkpoint"
    os.makedirs(args.out, exist_ok=True)
    cfg = parse_env_cfg(args.task, device="cuda:0", num_envs=args.num_envs)
    cfg.init_stage = args.stage
    cfg.seed = args.seed
    agent_cfg = handle_deprecated_rsl_rl_cfg(PPORunnerCfg(), importlib.metadata.version("rsl-rl-lib"))
    env = RslRlVecEnvWrapper(gym.make(args.task, cfg=cfg), clip_actions=agent_cfg.clip_actions)
    u = env.unwrapped
    if args.policy:
        jit = torch.jit.load(args.policy, map_location="cuda:0").eval()
        policy = lambda obs: jit(obs["policy"])  # noqa: E731
    else:
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device="cuda:0")
        runner.load(args.checkpoint)
        policy = runner.get_inference_policy(device="cuda:0")

    robot, obj = u.scene["robot"], u.scene["object"]
    hinge_id = obj.find_joints(u.cfg.events.reset_progress.params["asset_cfg"].joint_names)[0][0]
    om = u.observation_manager
    meta = {
        "task": args.task, "policy": args.policy or args.checkpoint, "stage": args.stage, "step_dt": u.step_dt,
        "warmup_steps": WARMUP_STEPS,
        "joint_names": list(robot.joint_names),
        "obs_policy": [dict(name=n, dim=int(np.prod(d))) for n, d in zip(om.active_terms["policy"], om.group_obs_term_dim["policy"])],
        "obs_privileged": [dict(name=n, dim=int(np.prod(d))) for n, d in zip(om.active_terms["privileged"], om.group_obs_term_dim["privileged"])],
        "actions": [dict(name=n, dim=int(d)) for n, d in zip(u.action_manager.active_terms, u.action_manager.action_term_dim)],
    }
    off = 0
    for t in meta["obs_policy"]:
        t["offset"], off = off, off + t["dim"]
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)

    table = None
    if "table" in (u.cfg.events.reset_object.params or {}):
        from bars.sim.placement import load_start_table, start_rows

        table = load_start_table(u.cfg.events.reset_object.params["table"])

    buffers = [{k: [] for k in FIELDS} for _ in range(u.num_envs)]
    saved = seen = 0
    obs = env.get_observations()
    with torch.inference_mode():
        while saved < args.episodes:
            act = policy(obs)
            # state before the step, so row t pairs the observation with the action taken from it
            record = {
                "obs_policy": obs["policy"], "obs_privileged": obs["privileged"], "actions": act,
                "joint_pos": robot.data.joint_pos, "joint_vel": robot.data.joint_vel,
                "object_pose": torch.cat([obj.data.root_pos_w - u.scene.env_origins, obj.data.root_quat_w], dim=-1),
                "opening": torch.nan_to_num(obj.data.joint_pos[:, hinge_id]),
            }
            rows = start_rows(u).cpu().numpy() if table is not None else None
            obs, rew, dones, _ = env.step(act)
            record["rewards"] = rew
            cpu = {k: v.detach().cpu().numpy() for k, v in record.items()}
            for i in range(u.num_envs):
                for k in FIELDS:
                    buffers[i][k].append(cpu[k][i])
            done_ids = dones.nonzero(as_tuple=True)[0].tolist()
            if not done_ids:
                continue
            success = u.termination_manager.get_term("success").cpu().numpy()
            for i in done_ids:
                seen += 1
                ep = {k: np.asarray(v) for k, v in buffers[i].items()}
                buffers[i] = {k: [] for k in FIELDS}
                if not (success[i] or args.keep_failures) or saved >= args.episodes:
                    continue
                row = int(rows[i]) if rows is not None else -1
                x = table["x"][row] if table is not None else np.full(3, np.nan)
                np.savez_compressed(os.path.join(args.out, f"episode_{saved:06d}.npz"), **ep, success=bool(success[i]),
                                    length=len(ep["actions"]), start_row=row, placement=x)
                saved += 1
            print(f"saved {saved}/{args.episodes} (finished {seen})", flush=True)
    print(f"wrote {saved} episodes to {args.out} ({seen} episodes finished meanwhile)", flush=True)


if __name__ == "__main__":
    try:
        main()
        print("COLLECT_DONE", flush=True)
    except Exception:
        import traceback

        traceback.print_exc()
        print("COLLECT_FAILED", flush=True)
    os._exit(0)  # skip app.close(), which can hang after a headless run
