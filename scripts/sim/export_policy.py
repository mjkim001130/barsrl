"""Export a trained BARS policy for the real rig: TorchScript actor (obs normaliser inside) + deploy_spec.json.

    python scripts/sim/export_policy.py --headless \
        --task Bars-Microwave-v0 --checkpoint logs/rsl_rl/bars/<run>/model_1500.pt --out policies/my_microwave

Everything the real runner (bars.real.runner) needs is READ FROM THE ENVIRONMENT, not copied
by hand: observation terms in order with their dims, clips and joint lists, default joint positions (joint_pos_rel
subtracts them), the frames of the end-effector / wrist bodies on the flange and of the arm bases in the robot root,
action layout and scales, grip open/closed targets, warmup length, door sign, and (by running the policy for a few
episodes) how much of each arm's hand contact lands on its OSC end-effector body -> force-feedback mode per arm.
A reference observation / action pair is saved too, to check the exported policy on the real side.
"""
import argparse
import functools
import json
import os

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("--task", default="Bars-Microwave-v0")
p.add_argument("--checkpoint", required=True)
p.add_argument("--out", required=True)
p.add_argument("--episodes", type=int, default=4, help="episodes to run for the contact / reference statistics")
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
app = AppLauncher(args).app
print = functools.partial(print, flush=True)  # noqa: A001

import importlib.metadata  # noqa: E402

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab.utils.math import quat_apply_inverse, subtract_frame_transforms  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import bars.sim  # noqa: E402,F401  registers the tasks
from bars.sim import env as bars_env  # noqa: E402
from bars.sim import env_cfg as E  # noqa: E402
from bars.sim.agent_cfg import PPORunnerCfg  # noqa: E402


def T_of(pos, quat):
    """4x4 from pos (3) + quat wxyz (4) numpy"""
    w, x, y, z = quat
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = pos
    return T


def main():
    os.makedirs(args.out, exist_ok=True)
    cfg = parse_env_cfg(args.task, device="cuda:0", num_envs=1)
    cfg.init_stage = 5
    agent_cfg = handle_deprecated_rsl_rl_cfg(PPORunnerCfg(), importlib.metadata.version("rsl-rl-lib"))
    env = RslRlVecEnvWrapper(gym.make(args.task, cfg=cfg), clip_actions=agent_cfg.clip_actions)
    u = env.unwrapped
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device="cuda:0")
    runner.load(args.checkpoint)
    runner.export_policy_to_jit(args.out, filename="policy.pt")
    policy = runner.get_inference_policy(device="cuda:0")
    robot = u.scene["robot"]
    om, am = u.observation_manager, u.action_manager

    # ---------------------------------------------------------------- observation layout
    obs_terms, off = [], 0
    for name, dims, tcfg in zip(om.active_terms["policy"], om.group_obs_term_dim["policy"], om._group_obs_term_cfgs["policy"]):
        d = int(np.prod(dims))
        t = dict(name=name, offset=off, dim=d, clip=list(tcfg.clip) if tcfg.clip is not None else None)
        prm = tcfg.params or {}
        if "asset_cfg" in prm and prm["asset_cfg"].name == "robot" and prm["asset_cfg"].joint_ids is not None:
            ids = prm["asset_cfg"].joint_ids
            ids = list(range(robot.num_joints)) if isinstance(ids, slice) else list(ids)
            t["joints"] = [robot.joint_names[i] for i in ids]
            fname = getattr(tcfg.func, "__name__", "")
            # joint_pos_rel subtracts the default position, joint_vel_rel the default velocity (0)
            t["default"] = (robot.data.default_joint_vel if "vel" in fname else robot.data.default_joint_pos)[0, ids].cpu().tolist()
            t["func"] = fname
        if name == "ee_pose":
            t["bodies"] = prm["body_names"]
        if name.endswith("wrist_ft"):
            t["wrist_body"] = prm["wrist_body"]
            t["sensor"] = prm["sensor_cfg"].name
        if name.endswith("tactile"):
            t["sensors"] = list(prm["sensor_names"])
            t["sensor_bodies"] = {s: list(u.scene.sensors[s].body_names) for s in prm["sensor_names"]}
        if name == "door_progress":
            t["open_sign"] = float(prm["open_sign"])
        obs_terms.append(t)
        off += d
    print(f"policy obs {off}-D: " + ", ".join(f"{t['name']}({t['dim']})" for t in obs_terms))

    # ---------------------------------------------------------------- frames (robot root, flanges)
    def body_T(name):
        k = robot.body_names.index(name)
        pos, quat = subtract_frame_transforms(robot.data.root_link_pos_w[:1], robot.data.root_link_quat_w[:1],
                                              robot.data.body_pos_w[:1, k], robot.data.body_quat_w[:1, k])
        return T_of(pos[0].cpu().numpy(), quat[0].cpu().numpy())

    frames = {}
    for side in ("left", "right"):
        T0, T8 = body_T(f"{side}_link0"), body_T(f"{side}_link8")
        frames[side] = dict(T_root_link0=T0.tolist())
        for t in obs_terms:
            for b in t.get("bodies", []) + ([t["wrist_body"]] if "wrist_body" in t else []):
                if b.startswith(side):
                    frames[side][f"F_T_{b}"] = (np.linalg.inv(T8) @ body_T(b)).tolist()

    # ---------------------------------------------------------------- actions
    actions, off = [], 0
    for name, d in zip(am.active_terms, am.action_term_dim):
        term = am.get_term(name)
        a = dict(name=name, offset=off, dim=int(d))
        c = term.cfg
        if hasattr(c, "controller_cfg"):
            cc = c.controller_cfg
            a.update(body=c.body_name, task_frame=c.task_frame_rel_path, position_scale=c.position_scale,
                     orientation_scale=c.orientation_scale, wrench_scale=c.wrench_scale,
                     force_axes=list(cc.contact_wrench_control_axes_task), kp=list(cc.motion_stiffness_task),
                     contact_wrench_stiffness=list(cc.contact_wrench_stiffness_task or []),
                     joints=[robot.joint_names[i] for i in term._joint_ids])
        else:  # grip
            a.update(joints=[robot.joint_names[i] for i in term._joint_ids],
                     open=term._open[0].cpu().tolist(), closed=term._closed[0].cpu().tolist(),
                     distal=[robot.joint_names[term._joint_ids[i]] for i in term._distal])
        actions.append(a)
        off += int(d)

    # ---------------------------------------------------------------- run the policy: contacts, references, statistics
    ee = {a["name"]: a["body"] for a in actions if "body" in a}
    ee_ft = {"pull_dx": "left_ft_contact", "support_dx": "right_hand_object_s"}
    ee_sum = {k: 0.0 for k in ee}; hand_sum = {k: 0.0 for k in ee}
    obj = u.scene["object"]
    hinge = u.termination_manager.get_term_cfg("success").params["asset_cfg"]
    door_jid = hinge.joint_ids[0] if not isinstance(hinge.joint_ids, slice) else 0
    pull_term_cfg = am.get_term("pull_dx").cfg
    task_body = pull_term_cfg.task_frame_rel_path.split("/")[-1]
    task_bid = obj.body_names.index(task_body)
    tact = {t["name"]: t for t in obs_terms if t["name"].endswith("tactile")}
    tact_samples = {k: [] for k in tact}

    def rel_R(pos_w, quat_w):
        p_, q_ = subtract_frame_transforms(robot.data.root_link_pos_w[:1], robot.data.root_link_quat_w[:1], pos_w[:1], quat_w[:1])
        return T_of(p_[0].cpu().numpy(), q_[0].cpu().numpy())

    def rotvec(R):
        c = np.clip((np.trace(R) - 1) / 2, -1, 1); th = np.arccos(c)
        if th < 1e-9:
            return np.zeros(3)
        w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(th))
        return w * th

    refs, start, frames_q = [], None, []
    ref_steps = [bars_env.WARMUP_STEPS + k for k in (1, 5, 30, 60, 120, 200)]
    obs = env.get_observations()
    episodes, steps, T0_task = 0, 0, None
    with torch.inference_mode():
        while episodes < args.episodes and steps < 400 * args.episodes:
            act = policy(obs)
            o = obs["policy"][0] if hasattr(obs, "keys") else obs[0]
            k_ep = int(u.episode_length_buf[0])
            if k_ep == 0 and start is None:
                start = {n: float(v) for n, v in zip(robot.joint_names, robot.data.joint_pos[0].cpu().tolist())}
            if episodes == 0 and k_ep in ref_steps:
                refs.append(dict(step=k_ep, obs=o.cpu().tolist(), action=act[0].cpu().tolist()))
            # door / drawer frame in the robot root vs the raw joint position
            Tt = rel_R(obj.data.body_pos_w[:, task_bid], obj.data.body_quat_w[:, task_bid])
            To = rel_R(obj.data.root_pos_w, obj.data.root_quat_w)
            if k_ep == 0:
                T0_task = (Tt, To)
            frames_q.append((float(obj.data.joint_pos[0, door_jid]), Tt, To, T0_task))
            if k_ep >= bars_env.WARMUP_STEPS:
                for name, t in tact.items():
                    tact_samples[name].append(o[t["offset"]:t["offset"] + t["dim"]].view(-1, 4).cpu().numpy())
            obs, _, dones, _ = env.step(act)
            steps += 1
            for k, body in ee.items():
                act_term = am.get_term(k)
                if act_term._contact_sensor is not None:
                    ee_sum[k] += float(act_term._contact_sensor.data.net_forces_w[0, 0].norm())
                s = u.scene.sensors[ee_ft[k]]
                hand_sum[k] += float(s.data.net_forces_w[0].sum(0).norm())
            episodes += int(dones[0])
    feedback = {k: (ee_sum[k] / hand_sum[k] if hand_sum[k] > 1e-6 else 0.0) for k in ee}
    print("share of the hand contact force seen by the OSC ee body (sim force feedback):", {k: round(v, 3) for k, v in feedback.items()})

    # task frame: R_root_task(q_raw) = Rot(axis_root, q_raw) @ R_closed_root  (revolute), constant (prismatic)
    axes, R_closed = [], frames_q[0][3][0][:3, :3]
    max_rot = 0.0
    for q_raw, Tt, To, (Tt0, To0) in frames_q:
        Rrel = Tt[:3, :3] @ Tt0[:3, :3].T
        Robj = To[:3, :3] @ To0[:3, :3].T                       # the appliance's own rotation (tracker dtheta_o)
        Rd = Robj.T @ Rrel                                       # rotation from the joint only
        max_rot = max(max_rot, float(np.linalg.norm(rotvec(Rd))))
        if abs(q_raw) > 0.08:
            axes.append(rotvec(Rd) / q_raw)
    revolute = max_rot > 0.05
    axis = np.mean(axes, 0) if (revolute and axes) else np.zeros(3)
    if revolute and axes:
        axis /= np.linalg.norm(axis)
    task_frame = dict(body=task_body, joint="revolute" if revolute else "prismatic", R_closed_root=R_closed.tolist(),
                      axis_root=axis.tolist(), n_fit=len(axes), max_joint_rotation_rad=max_rot,
                      note="R_root_task = Rz(dtheta_o) @ Rot(axis_root, q_raw) @ R_closed_root, q_raw = door_open_sign * progress")
    print("task frame:", task_frame)

    # tactile: what each pad sees in the sim (pad frame), for the real calibration and the sanity checks
    tactile = {}
    for name, t in tact.items():
        X = np.stack(tact_samples[name]) if tact_samples[name] else np.zeros((0, t["dim"] // 4, 4))
        bodies = [b for s in t["sensors"] for b in t["sensor_bodies"][s]]
        pads = []
        for i, b in enumerate(bodies):
            f, m = X[:, i, :3], X[:, i, 3]
            on = m > 1.0
            d = f[on].sum(0) if on.any() else np.zeros(3)
            pads.append(dict(body=b, contact_share=float(on.mean()) if len(on) else 0.0,
                             normal_axis=(d / np.linalg.norm(d)).tolist() if np.linalg.norm(d) > 0 else [0.0, 0.0, 0.0],
                             p50_N=float(np.percentile(m[on], 50)) if on.any() else 0.0,
                             p95_N=float(np.percentile(m[on], 95)) if on.any() else 0.0,
                             max_N=float(m.max()) if len(m) else 0.0))
        tactile[name] = pads
        print(name, " ".join(f"{p['body'].split('_', 2)[-1]}:{100 * p['contact_share']:.0f}%/{p['p95_N']:.1f}N" for p in tactile[name]))

    sc = u.cfg.events.sample_door_goal.params
    succ = u.termination_manager.get_term_cfg("success").params
    support = am.get_term("support_dx")
    sax = list(support.cfg.controller_cfg.contact_wrench_control_axes_task)
    spec = dict(
        task=args.task, checkpoint=os.path.relpath(args.checkpoint), policy_file="policy.pt",
        step_dt=u.step_dt, decimation=u.cfg.decimation, episode_length_s=u.cfg.episode_length_s,
        max_episode_steps=int(u.max_episode_length),
        warmup_steps=bars_env.WARMUP_STEPS, warmup_stage_steps=bars_env.WARMUP_STAGE_STEPS,
        clip_actions=agent_cfg.clip_actions, obs_dim=sum(t["dim"] for t in obs_terms), action_dim=sum(a["dim"] for a in actions),
        obs=obs_terms, actions=actions, frames=frames, door_open_sign=E.DOOR_OPEN_SIGN,
        press_floor=dict(index=int(u._press_index), value=float(u._press_floor),
                         newton=float(u._press_floor * support.cfg.wrench_scale), axis=sax.index(max(sax))) if u._press_index is not None else None,
        goal=dict(range=list(sc["angle_range"]), tolerance=float(succ["tolerance"]), vel_tolerance=float(succ["vel_tolerance"]),
                  drift_tolerance_m=float(succ["pos_tolerance"]), unit="rad" if task_frame["joint"] == "revolute" else "m"),
        start_joint_pos=start, task_frame=task_frame, tactile=tactile,
        ee_contact_share=feedback, reference=refs[1] if len(refs) > 1 else (refs[0] if refs else None), references=refs,
        notes="obs in raw physical units (no noise on the real side); quaternions wxyz, sign as in sim (see reference)")
    json.dump(spec, open(os.path.join(args.out, "deploy_spec.json"), "w"), indent=1)
    print(f"wrote {args.out}/policy.pt and deploy_spec.json ({spec['obs_dim']} obs -> {spec['action_dim']} actions)")


try:
    main()
    print("EXPORT_DONE")
except Exception:
    import traceback
    traceback.print_exc()
    print("EXPORT_FAILED")
os._exit(0)  # skip app.close(), which can hang after a headless run
