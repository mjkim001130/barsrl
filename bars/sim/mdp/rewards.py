"""Reward terms.

    r = 2 r_progress + 0.02 r_pull + 0.02 r_settle + 0.02 w_brace r_brace + 10 success
        - 0.003 t - 0.02 c_body - 0.01 c_action - w_safety (0.04 c_margin + 0.04 c_overgrip + 0.04 c_offaxis)

Every cost is clipped to its own full scale, and |w| * ceiling * 300 steps <= 12 (what the task
itself pays), so neither farming a shaping term nor giving up can beat doing the task. The shaping
terms are gated on the grasp; ``w_brace``/``w_safety`` are scaled by the curriculum stage.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply

from . import margins
from .events import door_goal, door_progress_span, door_progress_state, f_slip, free_base_state, object_drift, peak_object_drift
from .observations import door_angle

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

GATE_RETENTION_M = 0.040  # shaping gate: nearest fingertip within this of the bar axis
GATE_DEBOUNCE_STEPS = 3.0  # bridges PhysX's one-frame contact reporting holes (100 ms)


def _bounded(cost: torch.Tensor, ceiling: float = 1.0) -> torch.Tensor:
    return torch.nan_to_num(cost).clamp(max=ceiling)


def _finger_force(env: ManagerBasedRLEnv, name: str) -> torch.Tensor:
    return torch.linalg.vector_norm(env.scene.sensors[name].data.force_matrix_w.view(env.num_envs, 3), dim=-1)


# -- grasp tests -----------------------------------------------------------------------------------


def contacts(env: ManagerBasedRLEnv, threshold: float, thumb_sensor: str, finger_sensors: list[str]) -> torch.Tensor:
    """SUCCESS grasp test: thumb and a finger on the bar; with no thumb sensor, all four fingers."""
    if not thumb_sensor:
        return all_fingers_held(env, threshold, finger_sensors)
    others = torch.stack([_finger_force(env, name) for name in finger_sensors], dim=-1).max(dim=-1).values
    return (_finger_force(env, thumb_sensor) > threshold) & (others > threshold)


def all_fingers_held(env: ManagerBasedRLEnv, threshold: float, finger_sensors: list[str]) -> torch.Tensor:
    """Hook grasp: each of the four fingers (tip or pad) loaded, debounced. Memoised per control step."""
    state = getattr(env, "_all_fingers", None)
    if state is None or state["step"] != env.common_step_counter:
        groups: dict[str, list[str]] = {}
        for name in finger_sensors:
            groups.setdefault(re.search(r"(index|mid|ring|pinky)", name).group(1), []).append(name)
        assert len(groups) == 4, f"expected four fingers, got {sorted(groups)}"
        loaded = torch.stack(
            [torch.stack([_finger_force(env, n) for n in names], dim=-1).max(dim=-1).values > threshold for names in groups.values()],
            dim=-1,
        )
        hold = state["hold"] if state is not None else torch.zeros_like(loaded, dtype=torch.float)
        hold = torch.where((env.episode_length_buf <= 1).unsqueeze(-1), torch.zeros_like(hold), hold)
        hold = torch.where(loaded, torch.full_like(hold, GATE_DEBOUNCE_STEPS), (hold - 1.0).clamp(min=0.0))
        env._all_fingers = {"step": env.common_step_counter, "hold": hold, "held": (hold > 0.0).all(dim=-1)}
    return env._all_fingers["held"]


def contacts_held(env: ManagerBasedRLEnv, threshold: float, finger_sensors: list[str]) -> torch.Tensor:
    """SHAPING gate: debounced finger contact AND the fingertips still at the bar. Memoised per step."""
    state = getattr(env, "_shaping_gate", None)
    if state is None or state["step"] != env.common_step_counter:
        finger = torch.stack([_finger_force(env, n) for n in finger_sensors], dim=-1).max(dim=-1).values > threshold
        hold = state["hold"] if state is not None else torch.zeros(env.num_envs, device=env.device)
        hold = torch.where(env.episode_length_buf <= 1, torch.zeros_like(hold), hold)
        hold = torch.where(finger, torch.full_like(hold, GATE_DEBOUNCE_STEPS), (hold - 1.0).clamp(min=0.0))
        near = margins.handle_radial_distance(env, env._tip_bodies) <= GATE_RETENTION_M
        env._shaping_gate = {"step": env.common_step_counter, "hold": hold, "gate": (hold > 0.0) & near}
    return env._shaping_gate["gate"]


def _margin_mask(env: ManagerBasedRLEnv, per_margin: torch.Tensor) -> torch.Tensor:
    """m3 neutralised on WELDED episodes (the weld, not the footing, holds the appliance there)."""
    free = free_base_state(env)
    neutral = torch.ones_like(per_margin[:, 2]) if per_margin.dtype == torch.bool else torch.zeros_like(per_margin[:, 2])
    return torch.stack((per_margin[:, 0], per_margin[:, 1], torch.where(free, per_margin[:, 2], neutral)), dim=-1)


# -- success ---------------------------------------------------------------------------------------


def door_goal_reached(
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
    """Success = at goal AND stopped AND appliance in place (peak drift) and upright AND holding AND
    every margin >= 0. The reward bonus, the termination and the curriculum all use this."""
    asset: Articulation = env.scene[asset_cfg.name]
    _, rotation = object_drift(env, object_cfg)
    ok = (door_goal(env) - door_angle(env, asset_cfg)).abs() < tolerance
    ok &= asset.data.joint_vel[:, asset_cfg.joint_ids[0]].abs() < vel_tolerance
    ok &= peak_object_drift(env) < pos_tolerance
    ok &= rotation < rot_tolerance
    ok &= contacts(env, threshold, thumb_sensor, finger_sensors)
    ok &= _margin_mask(env, margins.contact_margins(env, **margin_params) >= 0.0).all(dim=-1)
    return ok.float()


# -- learning signal -------------------------------------------------------------------------------


def door_progress_reward(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, threshold: float, finger_sensors: list[str]) -> torch.Tensor:
    """Fraction of this episode's opening covered this step (telescopes to 1 per episode), grasp-gated."""
    prev = door_progress_state(env, asset_cfg)
    angle = door_angle(env, asset_cfg)
    goal = door_goal(env)
    progress = ((goal - prev).abs() - (goal - angle).abs()) / door_progress_span(env)
    prev[:] = angle
    held = contacts_held(env, threshold, finger_sensors).float()
    return torch.nan_to_num(progress).clamp(-1.0, 1.0) * held


def pull_along_arc(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, door_cfg: SceneEntityCfg, pull_axis_b) -> torch.Tensor:
    """Pulling wrist force projected on the handle's travel direction, in N (opening > 0)."""
    force_w = env.scene.sensors[sensor_cfg.name].data.net_forces_w_history.mean(dim=1).sum(dim=1)
    door: Articulation = env.scene[door_cfg.name]
    axis_b = torch.tensor([tuple(pull_axis_b)], device=env.device).expand(env.num_envs, 3)
    axis_w = quat_apply(door.data.body_link_quat_w[:, door_cfg.body_ids[0]], axis_b)
    return (force_w * axis_w).sum(dim=-1)


def pull_direction_reward(
    env: ManagerBasedRLEnv,
    force_scale: float,
    open_sign: float,
    asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    door_cfg: SceneEntityCfg,
    pull_axis_b: tuple[float, float, float],
    threshold: float,
    finger_sensors: list[str],
) -> torch.Tensor:
    """r_pull = tanh(F_along+ / (force_scale F_slip)) while short of the goal, grasp-gated."""
    along = pull_along_arc(env, sensor_cfg, door_cfg, pull_axis_b)
    short = (open_sign * (door_goal(env) - door_angle(env, asset_cfg))) > 0.0
    held = contacts_held(env, threshold, finger_sensors)
    return torch.nan_to_num(torch.tanh(along.clamp(min=0.0) / (force_scale * f_slip(env)))) * (short & held).float()


def settle_reward(
    env: ManagerBasedRLEnv, std: float, vel_std: float, asset_cfg: SceneEntityCfg, threshold: float, finger_sensors: list[str]
) -> torch.Tensor:
    """r_settle = near-goal Gaussian x slow Gaussian, grasp-gated."""
    asset: Articulation = env.scene[asset_cfg.name]
    error = (door_goal(env) - door_angle(env, asset_cfg)).abs()
    vel = asset.data.joint_vel[:, asset_cfg.joint_ids[0]].abs()
    near_slow = torch.exp(-((error / std) ** 2)) * torch.exp(-((vel / vel_std) ** 2))
    return torch.nan_to_num(near_slow) * contacts_held(env, threshold, finger_sensors).float()


def brace_reward(
    env: ManagerBasedRLEnv,
    displacement_std: float,
    pull_force_min: float,
    support_force_min: float,
    open_sign: float,
    door_vel_min: float,
    threshold: float,
    finger_sensors: list[str],
    margin_params: dict,
    sensor_cfg: SceneEntityCfg,
    door_cfg: SceneEntityCfg,
    hinge_cfg: SceneEntityCfg,
    pull_axis_b: tuple[float, float, float],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """r_brace = 1[pulling] 1[bracing] exp(-(d_b / sigma)^2): the appliance held still WHILE the other
    arm works on it. pulling = grasp AND (pull > pull_force_min * F_slip OR door opening);
    bracing = support normal force > support_force_min."""
    displacement, _ = object_drift(env, asset_cfg)
    hinge: Articulation = env.scene[hinge_cfg.name]
    opening = open_sign * hinge.data.joint_vel[:, hinge_cfg.joint_ids[0]] > door_vel_min
    pulling = contacts_held(env, threshold, finger_sensors) & (
        (pull_along_arc(env, sensor_cfg, door_cfg, pull_axis_b) > pull_force_min * f_slip(env)) | opening
    )
    normal, _ = margins.support_load(env, **margin_params)
    still = torch.exp(-((displacement / displacement_std) ** 2))
    return torch.nan_to_num(still) * (pulling & (normal > support_force_min)).float()


# -- costs -----------------------------------------------------------------------------------------


def action_cost(env: ManagerBasedRLEnv) -> torch.Tensor:
    """c_action: mean squared action rate, clipped at one full-range reversal (4)."""
    action, previous = env.action_manager.action, env.action_manager.prev_action
    return _bounded(torch.nan_to_num(torch.square(action - previous).mean(dim=-1)), ceiling=4.0)


def body_cost(env: ManagerBasedRLEnv, pos_scale: float, rot_scale: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("object")) -> torch.Tensor:
    """c_body: appliance drift, translation and rotation each over its own scale (ceiling 2)."""
    translation, rotation = object_drift(env, asset_cfg)
    return _bounded(translation / pos_scale + rotation / rot_scale, ceiling=2.0)


_U3_HISTORY_ATTR = "_bars_u3_history"


def _smoothed_u3(env: ManagerBasedRLEnv, window: int, margin_params: dict) -> torch.Tensor:
    """Base utilisation averaged over this episode's last ``window`` steps."""
    state = getattr(env, _U3_HISTORY_ATTR, None)
    if state is None or state[1].shape[1] != window:
        state = [-1, torch.zeros(env.num_envs, window, device=env.device)]
        setattr(env, _U3_HISTORY_ATTR, state)
    stamp, hist = state
    if stamp != env.common_step_counter:
        u = margins.base_utilisation(env, **margin_params)
        fresh = env.episode_length_buf <= 1
        hist[fresh] = u[fresh].unsqueeze(1)
        hist[:, env.common_step_counter % window] = u
        state[0] = env.common_step_counter
    return hist.mean(dim=1)


def margin_cost(env: ManagerBasedRLEnv, kappa: float, margin_params: dict, window: int = 1) -> torch.Tensor:
    """c_margin = clip((u3 - kappa) / (1 - kappa), 0, 1) on free-base episodes (the BASE's cone only)."""
    u = _smoothed_u3(env, window, margin_params) if window > 1 else margins.base_utilisation(env, **margin_params)
    cost = ((u - kappa) / (1.0 - kappa)).clamp(0.0, 1.0)
    return torch.where(free_base_state(env), cost, torch.zeros_like(cost))


def overgrip_cost(env: ManagerBasedRLEnv, force_max: float, safety_margin: float, margin_params: dict) -> torch.Tensor:
    """c_overgrip = ReLU(m1 / mu_tip - safety_margin) / force_max: grip beyond what the load needs."""
    mu = margins.friction(env, "fingertip", margin_params["mu_defaults"][0])
    excess = margins.contact_margins(env, **margin_params)[:, 0] / mu.clamp(min=1e-6)
    return _bounded(torch.relu(excess - safety_margin) / force_max)


def offaxis_cost(env: ManagerBasedRLEnv, force_scale: float, sensor_cfg: SceneEntityCfg, door_cfg: SceneEntityCfg, pull_axis_b) -> torch.Tensor:
    """c_offaxis: pulling-wrist force perpendicular to the handle's travel, over ``force_scale``."""
    force_w = env.scene.sensors[sensor_cfg.name].data.net_forces_w_history.mean(dim=1).sum(dim=1)
    door: Articulation = env.scene[door_cfg.name]
    axis_b = torch.tensor([tuple(pull_axis_b)], device=env.device).expand(env.num_envs, 3)
    axis_w = quat_apply(door.data.body_link_quat_w[:, door_cfg.body_ids[0]], axis_b)
    along = (force_w * axis_w).sum(dim=-1, keepdim=True)
    return _bounded(torch.linalg.vector_norm(force_w - along * axis_w, dim=-1) / force_scale)
