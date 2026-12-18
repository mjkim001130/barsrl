"""Observation terms. ``policy`` = what the real rig measures; ``privileged`` = critic-only simulator state."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.utils.math import quat_apply_inverse, quat_error_magnitude, subtract_frame_transforms

from . import margins
from .events import DOOR_ANGLE_LIMIT, DRIFT_LIMIT, door_goal, door_latch_threshold, door_resistance, object_reset_pose

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def door_angle(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """The door joint position, guarded against a diverged articulation. Shape ``(num_envs,)``."""
    angle = env.scene[asset_cfg.name].data.joint_pos[:, asset_cfg.joint_ids[0]]
    return torch.nan_to_num(angle).clamp(-DOOR_ANGLE_LIMIT, DOOR_ANGLE_LIMIT)


def door_goal_angle(env: ManagerBasedRLEnv) -> torch.Tensor:
    return door_goal(env).unsqueeze(-1)


def door_goal_error(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    return (door_goal(env) - door_angle(env, asset_cfg)).unsqueeze(-1)


def door_progress(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, open_sign: float) -> torch.Tensor:
    return (open_sign * door_angle(env, asset_cfg)).unsqueeze(-1)


def object_displacement_b(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Appliance drift since the episode start: ``[displacement(3), rotation(1), velocity(3)]`` in the robot frame."""
    asset: Articulation = env.scene[asset_cfg.name]
    robot: Articulation = env.scene[robot_cfg.name]
    start = object_reset_pose(env, asset_cfg)
    root_quat = robot.data.root_link_quat_w
    displacement_b = quat_apply_inverse(root_quat, asset.data.root_pos_w - start[:, 0:3])
    rotation = quat_error_magnitude(asset.data.root_quat_w, start[:, 3:7]).unsqueeze(-1)
    velocity_b = quat_apply_inverse(root_quat, asset.data.root_lin_vel_w)
    obs = torch.cat((displacement_b, rotation, velocity_b), dim=-1)
    return torch.nan_to_num(obs).clamp(-DRIFT_LIMIT, DRIFT_LIMIT)


def ee_pose_b(env: ManagerBasedRLEnv, body_names: list[str], robot_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Each named body's pose in the robot root frame (forward kinematics). Shape ``(num_envs, 7 n)``."""
    robot: Articulation = env.scene[robot_cfg.name]
    body_ids = [robot.body_names.index(name) for name in body_names]
    n = len(body_ids)
    root_pos = robot.data.root_link_pos_w.unsqueeze(1).expand(-1, n, -1).reshape(-1, 3)
    root_quat = robot.data.root_link_quat_w.unsqueeze(1).expand(-1, n, -1).reshape(-1, 4)
    pos_b, quat_b = subtract_frame_transforms(
        root_pos, root_quat, robot.data.body_pos_w[:, body_ids].reshape(-1, 3), robot.data.body_quat_w[:, body_ids].reshape(-1, 4)
    )
    return torch.cat((pos_b, quat_b), dim=-1).view(env.num_envs, -1)


def wrist_wrench_b(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, wrist_body: str, robot_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Six-axis F/T at the wrist, in the wrist frame: contact on every body distal of the mount,
    summed and moved to the wrist (PhysX joint reaction wrenches are not populated)."""
    sensor = env.scene.sensors[sensor_cfg.name]
    forces_w = sensor.data.net_forces_w_history.mean(dim=1)
    robot: Articulation = env.scene[robot_cfg.name]
    wrist_id = robot.body_names.index(wrist_body)
    wrist_pos_w = robot.data.body_pos_w[:, wrist_id].unsqueeze(1)
    wrist_quat_w = robot.data.body_quat_w[:, wrist_id]
    positions_w = robot.data.body_pos_w[:, [robot.body_names.index(name) for name in sensor.body_names]]
    force_w = forces_w.sum(dim=1)
    torque_w = torch.cross(positions_w - wrist_pos_w, forces_w, dim=-1).sum(dim=1)
    return torch.cat((quat_apply_inverse(wrist_quat_w, force_w), quat_apply_inverse(wrist_quat_w, torque_w)), dim=-1)


class RealWristWrench(ManagerTermBase):
    """Wrist F/T as the REAL rig reports it: the ideal contact wrench (``wrist_wrench_b``) plus the errors of a
    joint-torque estimate (bars.real / cpp: momentum observer on tau_J, gravity of the hand removed with the Desk load).

    Per episode (= one policy run on the real robot, which is zeroed at its start):
      * load-model error: the hand's mass is off by dm ~ U(+-dm_max) and its CoM by dc ~ U(+-dc_max)^3 (wrist frame).
        Its gravity wrench changes with the hand's orientation; it is TARED at the first step of the episode
        (the real rig zeroes there), so only the change with orientation is seen.
      * slow drift: a random walk (torque-sensor drift / cable), clipped.
    Every step: first-order low-pass at ``cutoff_hz`` (the observer's filter, ~32 ms) and white noise.
    ``error_scale`` (0..1) is set by the curriculum like the observation noise: 0 returns the ideal wrench unchanged.
    Defaults are from measurements on the real Panda (real rig at rest: 0.7-6 N / 0.1-1 Nm over poses with
    a wrong Desk load, 2-3 N between zeroings at one pose, noise 0.15-0.2 N / 0.03 Nm); revisit after tool_id.
    """

    def __init__(self, cfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        n, d = env.num_envs, env.device
        self.dm = torch.zeros(n, device=d)
        self.dc = torch.zeros(n, 3, device=d)
        self.tare = torch.zeros(n, 6, device=d)
        self.drift = torch.zeros(n, 6, device=d)
        self.filt = torch.zeros(n, 6, device=d)
        self.fresh = torch.ones(n, dtype=torch.bool, device=d)
        self.reset()

    def reset(self, env_ids=None):
        ids = torch.arange(self.dm.numel(), device=self.dm.device) if env_ids is None else torch.as_tensor(env_ids, device=self.dm.device)
        p = self.cfg.params
        k = ids.numel()
        self.dm[ids] = (torch.rand(k, device=self.dm.device) * 2 - 1) * p.get("dm_max", 0.3)
        self.dc[ids] = (torch.rand(k, 3, device=self.dm.device) * 2 - 1) * p.get("dc_max", 0.02)
        self.drift[ids] = 0.0
        self.fresh[ids] = True

    def __call__(self, env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, wrist_body: str,
                 robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"), error_scale: float = 0.0,
                 load_mass_kg: float = 1.2, load_com_m: tuple = (0.0, 0.0, 0.08), dm_max: float = 0.3, dc_max: float = 0.02,
                 drift_rate: tuple = (0.5, 0.05), drift_max: tuple = (2.0, 0.2), cutoff_hz: float = 5.0,
                 noise_std: tuple = (0.2, 0.03)) -> torch.Tensor:
        ideal = wrist_wrench_b(env, sensor_cfg, wrist_body, robot_cfg)
        if error_scale <= 0.0:
            self.fresh[:] = True
            return ideal
        robot: Articulation = env.scene[robot_cfg.name]
        q_w = robot.data.body_quat_w[:, robot.body_names.index(wrist_body)]
        g = quat_apply_inverse(q_w, torch.tensor([0.0, 0.0, -9.81], device=ideal.device).expand(env.num_envs, 3))
        f_err = self.dm.unsqueeze(-1) * g
        r0 = torch.tensor(load_com_m, device=ideal.device).expand_as(g)
        m_err = torch.cross(r0, f_err, dim=-1) + load_mass_kg * torch.cross(self.dc, g, dim=-1)
        err = torch.cat((f_err, m_err), dim=-1)
        # the real rig is zeroed at the start of a policy run: tare the load-model error there
        self.tare[self.fresh] = err[self.fresh]
        dt = env.step_dt
        rate = torch.tensor([drift_rate[0]] * 3 + [drift_rate[1]] * 3, device=ideal.device)
        lim = torch.tensor([drift_max[0]] * 3 + [drift_max[1]] * 3, device=ideal.device)
        self.drift = torch.maximum(torch.minimum(self.drift + rate * dt ** 0.5 * torch.randn_like(self.drift), lim), -lim)
        y = ideal + error_scale * (err - self.tare + self.drift)
        alpha = dt / (dt + 1.0 / (2.0 * torch.pi * cutoff_hz))
        self.filt[self.fresh] = y[self.fresh]
        self.filt = self.filt + alpha * (y - self.filt)
        self.fresh[:] = False
        std = torch.tensor([noise_std[0]] * 3 + [noise_std[1]] * 3, device=ideal.device)
        return self.filt + error_scale * std * torch.randn_like(self.filt)


def tactile_force_b(env: ManagerBasedRLEnv, sensor_names: list[str], robot_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Per-pad contact force in each pad's own frame, plus its magnitude. ``(num_envs, 4 * pads)``."""
    robot: Articulation = env.scene[robot_cfg.name]
    out = []
    for name in sensor_names:
        sensor = env.scene.sensors[name]
        force_w = margins.contact_forces_w(env, name)
        body_ids = [robot.body_names.index(body) for body in sensor.body_names]
        force_b = quat_apply_inverse(robot.data.body_quat_w[:, body_ids], force_w)
        out.append(torch.cat((force_b, torch.linalg.vector_norm(force_b, dim=-1, keepdim=True)), dim=-1))
    return torch.cat(out, dim=1).view(env.num_envs, -1)


# -- privileged (critic only) ------------------------------------------------------------------------


def contact_margins(env: ManagerBasedRLEnv, margin_params: dict) -> torch.Tensor:
    return margins.contact_margins(env, **margin_params)


def true_friction(env: ManagerBasedRLEnv, keys: list[str], defaults: list[float]) -> torch.Tensor:
    return torch.stack([margins.friction(env, key, default) for key, default in zip(keys, defaults)], dim=-1)


def true_resistance(env: ManagerBasedRLEnv) -> torch.Tensor:
    return door_resistance(env)


def true_latch_threshold(env: ManagerBasedRLEnv) -> torch.Tensor:
    return door_latch_threshold(env).unsqueeze(-1)


def ground_contact_force(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    return env.scene.sensors[sensor_cfg.name].data.force_matrix_w.sum(dim=(1, 2))
