"""Termination terms: success, and the safety valves that end physically broken episodes."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_error_magnitude

from . import margins, rewards
from .events import DOOR_ANGLE_LIMIT

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def door_at_goal(
    env: ManagerBasedRLEnv,
    tolerance: float,
    vel_tolerance: float,
    asset_cfg: SceneEntityCfg,
    pos_tolerance: float,
    rot_tolerance: float,
    threshold: float,
    thumb_sensor: str,
    finger_sensors: list[str],
    margin_params: dict,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Success, as `rewards.door_goal_reached` defines it."""
    return rewards.door_goal_reached(
        env, tolerance, vel_tolerance, asset_cfg, pos_tolerance, rot_tolerance,
        threshold, thumb_sensor, finger_sensors, margin_params, object_cfg,
    ).bool()


def out_of_bound(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    in_bound_range: dict[str, tuple[float, float]] = {},
    max_angle: float = math.pi,
) -> torch.Tensor:
    """The appliance left its env-local box, twisted past ``max_angle`` from spawn, or went non-finite."""
    obj: RigidObject | Articulation = env.scene[asset_cfg.name]
    ranges = torch.tensor([in_bound_range.get(k, (0.0, 0.0)) for k in ("x", "y", "z")], device=env.device)
    pos = obj.data.root_pos_w - env.scene.env_origins
    outside = ((pos < ranges[:, 0]) | (pos > ranges[:, 1])).any(dim=1)
    twisted = quat_error_magnitude(obj.data.root_quat_w, obj.data.default_root_state[:, 3:7]) > max_angle
    diverged = ~torch.isfinite(obj.data.root_pos_w).all(dim=1) | ~torch.isfinite(obj.data.root_quat_w).all(dim=1)
    return outside | twisted | diverged


def excessive_contact_force(env: ManagerBasedRLEnv, sensor_name: str, threshold: float) -> torch.Tensor:
    """The pulling hand carries more than any real contact (a buried hand), in N."""
    force = margins.contact_forces_w(env, sensor_name).sum(dim=1)
    return torch.linalg.vector_norm(force, dim=-1) > threshold


def abnormal_robot_state(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"), max_joint_vel: float = 50.0) -> torch.Tensor:
    """Any joint (arms and fingers) past ``max_joint_vel`` rad/s, or a non-finite state."""
    robot: Articulation = env.scene[asset_cfg.name]
    joint_vel = robot.data.joint_vel.abs()
    nonfinite = ~torch.isfinite(robot.data.joint_pos).all(dim=1) | ~torch.isfinite(joint_vel).all(dim=1)
    return (joint_vel > max_joint_vel).any(dim=1) | nonfinite


def door_diverged(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, max_angle: float = DOOR_ANGLE_LIMIT, max_vel: float = 100.0) -> torch.Tensor:
    """The door joint is non-finite or past anything the task can reach."""
    asset: Articulation = env.scene[asset_cfg.name]
    angle = asset.data.joint_pos[:, asset_cfg.joint_ids[0]]
    vel = asset.data.joint_vel[:, asset_cfg.joint_ids[0]]
    return ~(torch.isfinite(angle) & torch.isfinite(vel)) | (angle.abs() > max_angle) | (vel.abs() > max_vel)
