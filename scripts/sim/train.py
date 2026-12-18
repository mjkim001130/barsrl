"""Train BARS with rsl_rl PPO.

    python scripts/sim/train.py --task Bars-Microwave-v0 --headless --num_envs 2048 --seed 4 --run_name microwave_seed4

Logs and checkpoints go to logs/rsl_rl/bars/<date>_<run_name>/ (TensorBoard by default; --logger wandb for W&B).

Anything after the flags is a hydra override, e.g. ``env.init_stage=5`` or ``agent.max_iterations=3000``.
"""

import argparse
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", default="Bars-Microwave-v0", help="Bars-{Microwave,Airfryer,Fridge}-v0 and variants (bars/sim/__init__.py)")
parser.add_argument("--num_envs", type=int, default=None)
parser.add_argument("--seed", type=int, default=None)
parser.add_argument("--max_iterations", type=int, default=None)
parser.add_argument("--run_name", default=None, help="suffix of the log directory")
parser.add_argument("--logger", default=None, choices=["wandb", "tensorboard"])
parser.add_argument("--checkpoint", default=None, help="model_*.pt to resume the weights from")
AppLauncher.add_app_launcher_args(parser)
args, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
simulation_app = AppLauncher(args).app

import importlib.metadata  # noqa: E402
import os  # noqa: E402
from datetime import datetime  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from isaaclab.utils.io import dump_yaml  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402

import bars.sim  # noqa: E402, F401  registers the tasks

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


if os.environ.get("WANDB_RESUME"):
    # continuing an earlier wandb run (WANDB_RUN_ID=<id> WANDB_RESUME=must with --checkpoint): the run's stored
    # config differs in max_iterations / run_name, which wandb refuses to overwrite unless told to
    from wandb.sdk.wandb_config import Config as _WandbConfig

    _update = _WandbConfig.update
    _WandbConfig.update = lambda self, d, allow_val_change=None: _update(self, d, allow_val_change=True)


@hydra_task_config(args.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, agent_cfg):
    if args.num_envs is not None:
        env_cfg.scene.num_envs = args.num_envs
    if args.seed is not None:
        agent_cfg.seed = args.seed
    if args.max_iterations is not None:
        agent_cfg.max_iterations = args.max_iterations
    if args.run_name is not None:
        agent_cfg.run_name = args.run_name
    if args.logger is not None:
        agent_cfg.logger = args.logger
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, importlib.metadata.version("rsl-rl-lib"))
    env_cfg.seed = agent_cfg.seed
    if args.device is not None:
        env_cfg.sim.device = agent_cfg.device = args.device

    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + (f"_{agent_cfg.run_name}" if agent_cfg.run_name else "")
    log_dir = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name, stamp))
    env_cfg.log_dir = log_dir
    print(f"[INFO] Logging to {log_dir}")

    env = RslRlVecEnvWrapper(gym.make(args.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    if args.checkpoint:
        runner.load(args.checkpoint)
    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)
    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
