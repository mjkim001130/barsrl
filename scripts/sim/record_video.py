"""Record policy episodes one by one (1 env) and name each video by how it ended.
    python scripts/sim/record_video.py --task Bars-Microwave-v0 --checkpoint .../model_1500.pt --stage 5 --episodes 6 \
        --out logs/videos/microwave --headless --enable_cameras
"""
import argparse, functools, os
from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("--task", default="Bars-Microwave-v0")
p.add_argument("--checkpoint", required=True)
p.add_argument("--stage", type=int, default=1)
p.add_argument("--episodes", type=int, default=6)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", required=True)
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
app = AppLauncher(args).app
print = functools.partial(print, flush=True)  # noqa: A001

import gymnasium as gym, torch, numpy as np, imageio, importlib.metadata  # noqa: E402,E401
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402
import bars.sim  # noqa: E402,F401  registers the tasks
from bars.sim.agent_cfg import PPORunnerCfg  # noqa: E402
from bars.sim.mdp import rewards as R  # noqa: E402
from bars.sim.mdp.events import door_goal  # noqa: E402
from bars.sim.mdp.observations import door_angle  # noqa: E402


def main():
    cfg = parse_env_cfg(args.task, device="cuda:0", num_envs=1)
    cfg.init_stage = args.stage
    cfg.seed = args.seed
    cfg.curriculum.stages.params["window"] = 10**9  # never promote while recording
    cfg.viewer.resolution = (800, 540)
    env = RslRlVecEnvWrapper(gym.make(args.task, cfg=cfg, render_mode="rgb_array"), clip_actions=1.0)
    u = env.unwrapped
    acfg = handle_deprecated_rsl_rl_cfg(PPORunnerCfg(), importlib.metadata.version("rsl-rl-lib"))
    runner = OnPolicyRunner(env, acfg.to_dict(), log_dir=None, device="cuda:0")
    runner.load(args.checkpoint)
    pol = runner.get_inference_policy(device="cuda:0")
    robot = u.scene["robot"]
    sp = u.termination_manager.get_term_cfg("success").params
    hinge = sp["asset_cfg"]
    ee = robot.find_bodies(u.action_manager.get_term("pull_dx").cfg.body_name)[0][0]
    os.makedirs(args.out, exist_ok=True)
    obs = env.get_observations()
    frames = {"above": [], "plusy": []}
    trace = []
    n = 0
    L = None
    with torch.inference_mode():
        while n < args.episodes:
            if L is None:
                L = robot.data.body_pos_w[0, ee].cpu().numpy()
            views = {"above": L + np.array([0.03, 0.0, 0.55]), "plusy": L + np.array([-0.05, 0.50, 0.15])}
            for k, eye in views.items():
                u.viewport_camera_controller.update_view_location(eye=tuple(eye.tolist()), lookat=tuple(L.tolist()))
                u.sim.render()
                img = u.render()
                if img is not None:
                    frames[k].append(img.copy())
            g = float(door_goal(u)[0]); a = float(door_angle(u, hinge)[0])
            trace.append((a / g if g else 0.0, bool(R.contacts(u, sp["threshold"], sp["thumb_sensor"], sp["finger_sensors"])[0])))
            obs, _, dones, _ = env.step(pol(obs))
            if bool(dones[0]):
                tm = u.termination_manager
                why = [k for k in tm.active_terms if bool(tm.get_term(k)[0])]
                tag = why[0] if why else "unknown"
                best = max(t[0] for t in trace); held = sum(t[1] for t in trace) / len(trace)
                name = f"ep{n:02d}_{tag}_open{int(round(100 * best))}pct_grip{int(round(100 * held))}pct"
                for k, fr in frames.items():
                    imageio.mimsave(os.path.join(args.out, f"{name}_{k}.mp4"), fr, fps=30)
                print("EPISODE", n, tag, f"best opening {best:.2f} of goal, final {trace[-1][0]:.2f}, grip held {held:.2f}, steps {len(trace)}")
                frames = {"above": [], "plusy": []}; trace = []; n += 1; L = None
    print("VIDPOL_DONE")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback; traceback.print_exc(); print("VIDPOL_FAILED")  # noqa: E702
    os._exit(0)
