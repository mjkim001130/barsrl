"""Feasibility margins at the three contacts, and the base's friction-cone utilisation.

    m1 = mu_tip  * N_grip    - F_t     pulling hand on the handle   (realised friction)
    m2 = mu_palm * N_support - F_t     supporting hand on the body  (realised friction)
    m3 = eta * mu_ground * N_ground - demand   appliance on the worktop (< 0 on a slip)

N and F_t are per-pair magnitudes summed afterwards. PhysX caps realised friction at mu N, so the
base uses the DEMAND instead: the horizontal force the robot puts on the appliance (normal +
friction, read on the appliance side). ``eta`` is ``cfg.slip_eta``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

_CONTACT_EPS_N = 1e-2  # normal force below which a pair counts as absent
_FRICTION_ATTR = "_bars_friction"
_MARGIN_CACHE_ATTR = "_bars_margin_cache"


def friction(env: ManagerBasedRLEnv, key: str, default: float) -> torch.Tensor:
    """This env's friction coefficient for ``key`` (written by `events.randomize_friction`)."""
    cache = getattr(env, _FRICTION_ATTR, None)
    if cache is None:
        cache = {}
        setattr(env, _FRICTION_ATTR, cache)
    if key not in cache:
        cache[key] = torch.full((env.num_envs,), default, device=env.device)
    return cache[key]


def _axis(env: ManagerBasedRLEnv, axis: tuple[float, float, float]) -> torch.Tensor:
    return torch.tensor([tuple(axis)], device=env.device).expand(env.num_envs, 3)


def contact_forces_w(env: ManagerBasedRLEnv, sensor_name: str) -> torch.Tensor:
    """Normal force per sensor body (filtered if the sensor has a filter). ``(num_envs, bodies, 3)``."""
    data = env.scene.sensors[sensor_name].data
    return data.net_forces_w if data.force_matrix_w is None else data.force_matrix_w.sum(dim=2)


def friction_forces_w(env: ManagerBasedRLEnv, sensor_name: str) -> torch.Tensor:
    """Friction force per sensor body, summed over the filtered bodies. ``(num_envs, bodies, 3)``."""
    data = env.scene.sensors[sensor_name].data
    if data.friction_forces_w is None:
        raise ValueError(f"contact sensor {sensor_name!r} needs a filter and track_friction_forces=True")
    return torch.nan_to_num(data.friction_forces_w).sum(dim=2)


def contact_pairs(env: ManagerBasedRLEnv, sensor_name: str) -> tuple[torch.Tensor, torch.Tensor]:
    """``(N, F_t)`` magnitudes per (body, filter) pair. Shapes ``(num_envs, pairs)``."""
    data = env.scene.sensors[sensor_name].data
    if data.force_matrix_w is None or data.friction_forces_w is None:
        raise ValueError(f"contact sensor {sensor_name!r} must be filtered and track friction")
    normal = torch.linalg.vector_norm(data.force_matrix_w, dim=-1).flatten(1)
    tangent = torch.linalg.vector_norm(torch.nan_to_num(data.friction_forces_w), dim=-1).flatten(1)
    return normal, tangent


def grasp_pairs(env: ManagerBasedRLEnv, tip_sensors: list[str], **_) -> tuple[torch.Tensor, torch.Tensor]:
    """m1's pairs: every pulling-hand contact on the door."""
    pairs = [contact_pairs(env, s) for s in tip_sensors]
    return torch.cat([n for n, _ in pairs], dim=1), torch.cat([t for _, t in pairs], dim=1)


def support_pairs(env: ManagerBasedRLEnv, hand_friction_sensor: str, **_) -> tuple[torch.Tensor, torch.Tensor]:
    """m2's pairs, read from the cabinet's sensor filtered to the supporting hand's bodies."""
    return contact_pairs(env, hand_friction_sensor)


def _summed(pairs: tuple[torch.Tensor, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    return pairs[0].sum(dim=1), pairs[1].sum(dim=1)


def support_load(env: ManagerBasedRLEnv, hand_friction_sensor: str, **_) -> tuple[torch.Tensor, torch.Tensor]:
    """m2's ``(N, F_t)`` totals; N is also r_brace's press gate."""
    return _summed(support_pairs(env, hand_friction_sensor))


def ground_load(env: ManagerBasedRLEnv, ground_sensor: str, **_) -> tuple[torch.Tensor, torch.Tensor]:
    """The cabinet-worktop contact's ``(N, F_t)`` totals."""
    return _summed(contact_pairs(env, ground_sensor))


def total_contact_force_w(env: ManagerBasedRLEnv, sensor_name: str) -> torch.Tensor:
    """Normal + friction on the sensor's bodies from its filtered bodies. ``(num_envs, 3)``."""
    return contact_forces_w(env, sensor_name).sum(dim=1) + friction_forces_w(env, sensor_name).sum(dim=1)


def base_demand(env: ManagerBasedRLEnv, ground_sensor: str, demand_sensors: list[str], **_) -> torch.Tensor:
    """m3's load: horizontal (world xy) force the robot puts on the appliance. 0 when off the table."""
    normal, _ = ground_load(env, ground_sensor)
    robot_force = sum(total_contact_force_w(env, s) for s in demand_sensors)
    demand = torch.linalg.vector_norm(robot_force[:, :2], dim=-1)
    return torch.nan_to_num(torch.where(normal > _CONTACT_EPS_N, demand, torch.zeros_like(demand)))


def handle_radial_distance(
    env: ManagerBasedRLEnv,
    tip_bodies: list[str],
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    handle_frame_cfg: SceneEntityCfg = SceneEntityCfg("handle_frame"),
) -> torch.Tensor:
    """Distance from the handle bar's axis (handle frame z) to the NEAREST pulling fingertip."""
    robot: Articulation = env.scene[robot_cfg.name]
    frame = env.scene[handle_frame_cfg.name]
    bar_axis_w = quat_apply(frame.data.target_quat_w[:, 0], _axis(env, (0.0, 0.0, 1.0))).unsqueeze(1)
    body_ids = [robot.body_names.index(name) for name in tip_bodies]
    offset = robot.data.body_pos_w[:, body_ids] - frame.data.target_pos_w[:, 0].unsqueeze(1)
    radial = offset - (offset * bar_axis_w).sum(dim=-1, keepdim=True) * bar_axis_w
    return torch.linalg.vector_norm(radial, dim=-1).min(dim=1).values


def _pair_margins(
    env: ManagerBasedRLEnv,
    tip_sensors: list[str],
    hand_friction_sensor: str,
    ground_sensor: str,
    demand_sensors: list[str],
    mu_defaults: tuple[float, float, float],
    **_,
) -> list[torch.Tensor]:
    """``mu N - load`` per pair for (grasp, support, base), zero where not in contact. Memoised per step."""
    cache = getattr(env, _MARGIN_CACHE_ATTR, None)
    if cache is not None and cache[0] == env.common_step_counter:
        return cache[1]
    out = []
    ground_normal, _ = ground_load(env, ground_sensor)
    base = (ground_normal.unsqueeze(1), base_demand(env, ground_sensor, demand_sensors).unsqueeze(1))
    for (normal, tangent), key, default in zip(
        (grasp_pairs(env, tip_sensors), support_pairs(env, hand_friction_sensor), base),
        ("fingertip", "palm", "ground"),
        mu_defaults,
    ):
        mu = friction(env, key, default).unsqueeze(1)
        if key == "ground":
            mu = mu * env.cfg.slip_eta
        margin = mu * normal - tangent
        out.append(torch.nan_to_num(torch.where(normal > _CONTACT_EPS_N, margin, torch.zeros_like(margin))))
    setattr(env, _MARGIN_CACHE_ATTR, (env.common_step_counter, out))
    return out


def contact_margins(env: ManagerBasedRLEnv, **margin_params) -> torch.Tensor:
    """``(m1, m2, m3)`` in newtons. Shape ``(num_envs, 3)``."""
    return torch.stack([m.sum(dim=1) for m in _pair_margins(env, **margin_params)], dim=-1)


def base_utilisation(
    env: ManagerBasedRLEnv, ground_sensor: str, demand_sensors: list[str], mu_defaults: tuple[float, float, float], **_
) -> torch.Tensor:
    """``u3 = demand / (eta mu_ground N_ground)``: share of the base's friction cone in use (> 1 slips)."""
    normal, _ = ground_load(env, ground_sensor)
    mu = friction(env, "ground", mu_defaults[2]) * env.cfg.slip_eta
    u = base_demand(env, ground_sensor, demand_sensors) / (mu * normal).clamp(min=1e-6)
    return torch.nan_to_num(torch.where(normal > _CONTACT_EPS_N, u, torch.zeros_like(u)))
