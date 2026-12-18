"""Evaluate a trained BARS policy: success rate over N finished episodes, at a fixed curriculum stage.

    # policy trained on the plain task, evaluated with and without appliance placement error
    python scripts/sim/eval.py --task Bars-Microwave-v0           --checkpoint logs/.../model_1500.pt --headless
    python scripts/sim/eval.py --task Bars-Microwave-PoseNoise-v0 --checkpoint logs/.../model_1500.pt --headless

    # a released / exported policy (TorchScript, observation normaliser inside)
    python scripts/sim/eval.py --task Bars-Microwave-v0 --policy policies/microwave/policy.pt --headless

The task id only changes the environment, so any checkpoint of the same appliance runs on either.
"""

import argparse
import functools
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", default="Bars-Microwave-v0")
parser.add_argument("--checkpoint", default=None, help="model_*.pt; omit for a random-weights smoke test")
parser.add_argument("--policy", default=None, help="exported TorchScript policy.pt (instead of --checkpoint)")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--episodes", type=int, default=500, help="finished episodes to count")
parser.add_argument("--stage", type=int, default=5, help="curriculum stage to evaluate at (5 = final)")
parser.add_argument("--seed", type=int, default=0)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app
print = functools.partial(print, flush=True)  # noqa: A001

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
import importlib.metadata  # noqa: E402

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import bars.sim  # noqa: E402, F401  registers the tasks
from bars.sim.agent_cfg import PPORunnerCfg  # noqa: E402


def main():
    env_cfg = parse_env_cfg(args.task, device="cuda:0", num_envs=args.num_envs)
    env_cfg.init_stage = args.stage
    env_cfg.seed = args.seed
    agent_cfg = handle_deprecated_rsl_rl_cfg(PPORunnerCfg(), importlib.metadata.version("rsl-rl-lib"))
    env = RslRlVecEnvWrapper(gym.make(args.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
    u = env.unwrapped
    if args.policy:
        jit = torch.jit.load(args.policy, map_location="cuda:0").eval()
        policy = lambda obs: jit(obs["policy"])  # noqa: E731  the actor sees the "policy" group only
    else:
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device="cuda:0")
        if args.checkpoint:
            runner.load(args.checkpoint)
        policy = runner.get_inference_policy(device="cuda:0")

    obs = env.get_observations()
    done_n = succ_n = timeout_n = 0
    other = {}
    with torch.inference_mode():
        while done_n < args.episodes:
            obs, _, dones, _ = env.step(policy(obs))
            d = dones.bool()
            if not d.any():
                continue
            tm = u.termination_manager
            succ = tm.get_term("success") & d
            tout = tm.get_term("time_out") & d
            done_n += int(d.sum())
            succ_n += int(succ.sum())
            timeout_n += int(tout.sum())
            for name in tm.active_terms:
                if name not in ("success", "time_out"):
                    other[name] = other.get(name, 0) + int((tm.get_term(name) & d).sum())
    print(f"[eval] {args.task} stage {args.stage} policy {args.policy or args.checkpoint}")
    print(f"[eval] episodes {done_n}: success {succ_n / done_n:.3f}, time-out {timeout_n / done_n:.3f}, "
          + ", ".join(f"{k} {v / done_n:.3f}" for k, v in other.items()))
    print("EVAL_DONE")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        print("EVAL_FAILED")
    os._exit(0)  # skip app.close(), which can hang after a headless run
