"""Event terms: goal, latch, weld, resistance, friction, and the per-episode state they keep on the env."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
from pxr import Gf, UsdPhysics

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor
from isaaclab.utils.math import quat_apply, quat_error_magnitude, subtract_frame_transforms

from .margins import friction

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

EnvIds = Sequence[int] | torch.Tensor | slice | None

_LATCH_STATE_ATTR = "_bars_latch_enabled"
_LATCH_DWELL_ATTR = "_bars_latch_dwell"
_LATCH_THRESHOLD_ATTR = "_bars_latch_threshold"
_GOAL_ATTR = "_bars_goal"
_START_POSE_ATTR = "_bars_start_pose"
_PEAK_DRIFT_ATTR = "_bars_peak_drift"
_RESISTANCE_ATTR = "_bars_resistance"
_PROGRESS_SPAN_ATTR = "_bars_progress_span"
_PROGRESS_ATTR = "_bars_progress_prev"
_FREE_BASE_ATTR = "_bars_free_base"
_OBJECT_MASS_ATTR = "_bars_object_total_mass"

RESISTANCE_GATE_RAD = 1e-3  # no resistance on a shut door (it would push it through its stop)
DYNAMIC_FRICTION_RATIO = 0.85  # mu_dynamic / mu_static on every randomized material
DRIFT_LIMIT = 10.0  # m; a drift past this is divergence, not motion
DOOR_ANGLE_LIMIT = math.pi


def _state(env: ManagerBasedRLEnv, attr: str, make) -> torch.Tensor:
    """Per-env tensor stored on the env, created on first use."""
    value = getattr(env, attr, None)
    if value is None:
        value = make()
        setattr(env, attr, value)
    return value


def _resolve_env_ids(env: ManagerBasedRLEnv, env_ids: EnvIds) -> torch.Tensor:
    if env_ids is None or isinstance(env_ids, slice):
        return torch.arange(env.num_envs, device=env.device)
    if isinstance(env_ids, torch.Tensor):
        return env_ids.to(device=env.device, dtype=torch.long)
    return torch.tensor(env_ids, device=env.device, dtype=torch.long)


# -- goal ------------------------------------------------------------------------------------------


def door_goal(env: ManagerBasedRLEnv) -> torch.Tensor:
    """This episode's target joint position (rad for a hinge, m for a drawer)."""
    return _state(env, _GOAL_ATTR, lambda: torch.zeros(env.num_envs, device=env.device))


def sample_door_goal(env: ManagerBasedRLEnv, env_ids: EnvIds, angle_range: tuple[float, float], open_sign: float):
    """Goal magnitude ~ U(angle_range), signed toward opening."""
    ids = _resolve_env_ids(env, env_ids)
    low, high = angle_range
    door_goal(env)[ids] = open_sign * (low + (high - low) * torch.rand(ids.numel(), device=env.device))


# -- hinge drag ------------------------------------------------------------------------------------


def door_resistance(env: ManagerBasedRLEnv) -> torch.Tensor:
    """``(peak_torque, peak_angle, sharpness, residual_torque)`` per env. Shape ``(num_envs, 4)``."""
    return _state(env, _RESISTANCE_ATTR, lambda: torch.zeros(env.num_envs, 4, device=env.device))


def randomize_door_resistance(
    env: ManagerBasedRLEnv,
    env_ids: EnvIds,
    peak_torque_range: tuple[float, float],
    peak_angle_range: tuple[float, float],
    sharpness_range: tuple[float, float],
    residual_torque_range: tuple[float, float],
):
    ids = _resolve_env_ids(env, env_ids)
    ranges = torch.tensor([peak_torque_range, peak_angle_range, sharpness_range, residual_torque_range], device=env.device)
    low, high = ranges[:, 0], ranges[:, 1]
    door_resistance(env)[ids] = low + (high - low) * torch.rand(ids.numel(), 4, device=env.device)


def resistance_magnitude(opening: torch.Tensor, params: torch.Tensor) -> torch.Tensor:
    """``|tau|(a) = residual + (peak - residual) exp(-((a - peak_angle) / sharpness)^2)``, gated off at a = 0."""
    peak, peak_angle, sharpness, residual = params.unbind(dim=-1)
    bump = torch.exp(-(((opening - peak_angle) / sharpness.clamp(min=1e-4)) ** 2))
    gate = (opening / RESISTANCE_GATE_RAD).clamp(0.0, 1.0)
    return (residual + (peak - residual) * bump) * gate


def apply_door_resistance(env: ManagerBasedRLEnv, env_ids: EnvIds, asset_cfg: SceneEntityCfg, open_sign: float):
    """Interval term (every control step): drag as a joint effort target against opening."""
    asset: Articulation = env.scene[asset_cfg.name]
    joint_id = asset_cfg.joint_ids[0]
    opening = open_sign * asset.data.joint_pos[:, joint_id]
    torque = -open_sign * resistance_magnitude(opening, door_resistance(env))
    asset.set_joint_effort_target(torque.unsqueeze(-1), joint_ids=[joint_id])


# -- reset and randomization -----------------------------------------------------------------------


def clear_legacy_joint_friction(env: ManagerBasedRLEnv, env_ids: EnvIds, asset_cfg: SceneEntityCfg):
    """Zero PhysX's legacy joint friction coefficient on ``asset_cfg``'s joints.

    The URDF importer wrote the Franka URDF's ``<dynamics friction="0.2">`` (0.2 Nm) into this coefficient, which
    PhysX multiplies by the joint's load: the arm then eats ~40 N of a 44 N pull. Isaac Sim 5's actuator
    ``friction`` only writes the newer friction-effort properties and leaves this one in place.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    view = asset.root_physx_view
    coeff = view.get_dof_friction_coefficients()
    coeff[:, asset_cfg.joint_ids] = 0.0
    view.set_dof_friction_coefficients(coeff, indices=torch.arange(env.num_envs))


def set_hand_masses(env: ManagerBasedRLEnv, env_ids: EnvIds, asset_cfg: SceneEntityCfg, hands: dict):
    """Scale each hand's bodies so the hand weighs what the real one does (CoM unchanged, inertia scaled with it).

    ``hands`` = {side_prefix: kg}, e.g. {"left": 1.127, "right": 0.869}: every body named ``<side>_*`` that is not an
    arm link (``<side>_link*``) or the adapter (``<side>_adapter``) is the hand. Idempotent (the stage re-runs startup
    events): the original masses are kept on the env and the scale is always applied to them.
    """
    import re

    asset: Articulation = env.scene[asset_cfg.name]
    view = asset.root_physx_view
    key = "_bars_hand_mass0"
    if not hasattr(env, key):
        setattr(env, key, (view.get_masses().clone(), view.get_inertias().clone()))
    m0, i0 = getattr(env, key)
    masses, inertias = m0.clone(), i0.clone()
    for side, kg in hands.items():
        ids = [i for i, n in enumerate(asset.body_names)
               if n.startswith(f"{side}_") and not re.match(rf"{side}_link\d", n) and n != f"{side}_adapter"]
        s = float(kg) / float(m0[0, ids].sum())
        masses[:, ids] = m0[:, ids] * s
        inertias[:, ids] = i0[:, ids] * s
    idx = torch.arange(env.num_envs)
    view.set_masses(masses, idx)
    view.set_inertias(inertias, idx)


def reset_to_contact_pose(env: ManagerBasedRLEnv, env_ids: EnvIds, asset_cfg: SceneEntityCfg, joint_pos: dict[str, float]):
    """Teleport both arms to the taught contact pose; unnamed joints (fingers) return to spawn."""
    asset: Articulation = env.scene[asset_cfg.name]
    ids = _resolve_env_ids(env, env_ids)
    targets = asset.data.default_joint_pos[ids].clone()
    for expr, value in joint_pos.items():
        joint_ids, _ = asset.find_joints(expr, preserve_order=False)
        targets[:, joint_ids] = value
    targets = targets.clamp(asset.data.soft_joint_pos_limits[ids, :, 0], asset.data.soft_joint_pos_limits[ids, :, 1])
    asset.write_joint_state_to_sim(targets, torch.zeros_like(targets), env_ids=ids)
    asset.set_joint_position_target(targets, env_ids=ids)


def randomize_friction(
    env: ManagerBasedRLEnv,
    env_ids: EnvIds,
    asset_cfg: SceneEntityCfg,
    key: str,
    static_range: tuple[float, float],
    dynamic_ratio: float = DYNAMIC_FRICTION_RATIO,
):
    """Draw mu for ``asset_cfg``'s bodies, apply it, and cache it for the critic and the margins."""
    asset: Articulation | RigidObject = env.scene[asset_cfg.name]
    ids = _resolve_env_ids(env, env_ids)
    low, high = static_range
    mu = low + (high - low) * torch.rand(ids.numel(), device=env.device)
    materials = asset.root_physx_view.get_material_properties()  # (envs, shapes, 3), CPU
    mu_cpu = mu.cpu()
    for start, end in _body_shape_ranges(asset, asset_cfg):
        materials[ids.cpu(), start:end, 0] = mu_cpu[:, None]
        materials[ids.cpu(), start:end, 1] = mu_cpu[:, None] * dynamic_ratio
    asset.root_physx_view.set_material_properties(materials, ids.cpu())
    friction(env, key, low)[ids] = mu


def _body_shape_ranges(asset, asset_cfg: SceneEntityCfg) -> list[tuple[int, int]]:
    """Material buffers are indexed by collision SHAPE; a body may own several."""
    if not isinstance(asset, Articulation) or asset_cfg.body_ids == slice(None):
        return [(0, asset.root_physx_view.max_shapes)]
    counts = [
        asset._physics_sim_view.create_rigid_body_view(path).max_shapes for path in asset.root_physx_view.link_paths[0]
    ]
    return [(sum(counts[:body_id]), sum(counts[: body_id + 1])) for body_id in asset_cfg.body_ids]


def door_progress_span(env: ManagerBasedRLEnv) -> torch.Tensor:
    """How far the door has to travel this episode (normalises r_progress)."""
    span = getattr(env, _PROGRESS_SPAN_ATTR, None)
    return torch.ones(env.num_envs, device=env.device) if span is None else span


def cache_progress(env: ManagerBasedRLEnv, env_ids: EnvIds, asset_cfg: SceneEntityCfg, min_span: float = 0.05):
    """Sync the progress reward's previous position, and store this episode's span (after the goal)."""
    asset: Articulation = env.scene[asset_cfg.name]
    ids = _resolve_env_ids(env, env_ids)
    prev = _state(env, _PROGRESS_ATTR, lambda: asset.data.joint_pos[:, asset_cfg.joint_ids[0]].clone())
    prev[ids] = asset.data.joint_pos[ids, asset_cfg.joint_ids[0]]
    span = _state(env, _PROGRESS_SPAN_ATTR, lambda: torch.ones_like(prev))
    span[ids] = (door_goal(env)[ids] - prev[ids]).abs().clamp(min=min_span)


def door_progress_state(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """The joint position as of the previous step."""
    if getattr(env, _PROGRESS_ATTR, None) is None:
        cache_progress(env, None, asset_cfg)
    return getattr(env, _PROGRESS_ATTR)


# -- appliance drift -------------------------------------------------------------------------------


def object_reset_pose(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """The appliance root pose at the start of this episode (re-taken after the warmup)."""
    if getattr(env, _START_POSE_ATTR, None) is None:
        capture_object_root(env, None, asset_cfg)
    return getattr(env, _START_POSE_ATTR)


def peak_object_drift(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Largest translation drift seen this episode (the success test reads the peak)."""
    return _state(env, _PEAK_DRIFT_ATTR, lambda: torch.zeros(env.num_envs, device=env.device))


def object_drift(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> tuple[torch.Tensor, torch.Tensor]:
    """``(metres, radians)`` the appliance moved since the episode start, guarded; updates the peak."""
    asset: RigidObject | Articulation = env.scene[asset_cfg.name]
    start = object_reset_pose(env, asset_cfg)
    translation = torch.linalg.vector_norm(asset.data.root_pos_w - start[:, 0:3], dim=-1)
    rotation = quat_error_magnitude(asset.data.root_quat_w, start[:, 3:7])
    translation = torch.nan_to_num(translation, nan=DRIFT_LIMIT, posinf=DRIFT_LIMIT).clamp(0.0, DRIFT_LIMIT)
    peak = peak_object_drift(env)
    peak[:] = torch.maximum(peak, translation)
    return translation, torch.nan_to_num(rotation, nan=math.pi, posinf=math.pi).clamp(0.0, math.pi)


def capture_object_root(env: ManagerBasedRLEnv, env_ids: EnvIds, asset_cfg: SceneEntityCfg):
    """Record the appliance pose as this episode's drift reference and zero the peak."""
    asset: Articulation = env.scene[asset_cfg.name]
    ids = _resolve_env_ids(env, env_ids)
    pose = _state(env, _START_POSE_ATTR, lambda: asset.data.root_pose_w.clone())
    pose[ids] = asset.data.root_pose_w[ids]
    peak_object_drift(env)[ids] = 0.0


# -- latch: the door's USD fixed joint, released by a sustained pull past F_res = rho * F_slip -----


def door_latch_threshold(env: ManagerBasedRLEnv) -> torch.Tensor:
    """This episode's release force F_res per env, in N."""
    return _state(env, _LATCH_THRESHOLD_ATTR, lambda: torch.zeros(env.num_envs, device=env.device))


def _latch_dwell_state(env: ManagerBasedRLEnv) -> torch.Tensor:
    return _state(env, _LATCH_DWELL_ATTR, lambda: torch.zeros(env.num_envs, device=env.device))


def _latch_enabled_state(env: ManagerBasedRLEnv) -> torch.Tensor:
    return _state(env, _LATCH_STATE_ATTR, lambda: torch.ones(env.num_envs, device=env.device, dtype=torch.bool))


def _set_joint_enabled(env_ids: torch.Tensor, path: str, enabled: bool):
    stage = sim_utils.get_current_stage()
    for env_id in env_ids.tolist():
        joint = UsdPhysics.Joint.Get(stage, path.format(env_id=env_id))
        if not joint:
            raise RuntimeError(f"joint not found: {path.format(env_id=env_id)}")
        joint.GetJointEnabledAttr().Set(enabled)


def door_opening_pull(
    env: ManagerBasedRLEnv, env_ids: torch.Tensor, sensor_cfg: SceneEntityCfg, door_cfg: SceneEntityCfg, pull_axis_b
) -> torch.Tensor:
    """Door contact force (100 ms history mean) projected on the handle's travel direction, in N."""
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    force_w = sensor.data.net_forces_w_history[env_ids].mean(dim=1).sum(dim=1)
    door: Articulation = env.scene[door_cfg.name]
    axis_b = torch.tensor([tuple(pull_axis_b)], device=env.device).expand(env_ids.numel(), 3)
    axis_w = quat_apply(door.data.body_link_quat_w[env_ids, door_cfg.body_ids[0]], axis_b)
    return (force_w * axis_w).sum(dim=-1)


def release_door_latch_on_force(
    env: ManagerBasedRLEnv,
    env_ids: EnvIds,
    latch_path: str,
    sensor_cfg: SceneEntityCfg,
    door_cfg: SceneEntityCfg,
    pull_axis_b: tuple[float, float, float],
    dwell_s: float,
    dt: float,
):
    """Interval term: disable the latch joint once the pull has stayed above F_res for ``dwell_s``."""
    ids = _resolve_env_ids(env, env_ids)
    enabled, dwell = _latch_enabled_state(env), _latch_dwell_state(env)
    pull = door_opening_pull(env, ids, sensor_cfg, door_cfg, pull_axis_b)
    over = pull > door_latch_threshold(env)[ids]
    dwell[ids] = torch.where(over, dwell[ids] + dt, torch.zeros_like(pull))
    release = ids[over & (dwell[ids] >= dwell_s) & enabled[ids]]
    if release.numel():
        _set_joint_enabled(release, latch_path, False)
        enabled[release] = False


def hold_door_latch(env: ManagerBasedRLEnv, env_ids: EnvIds):
    """Keep the latch shut on ``env_ids`` this step (used during the grip-closing warmup)."""
    _latch_dwell_state(env)[_resolve_env_ids(env, env_ids)] = 0.0


def object_total_mass(env: ManagerBasedRLEnv, refresh: bool = False) -> torch.Tensor:
    """Appliance total mass per env (cached host read; refresh after a startup re-sample)."""
    mass = getattr(env, _OBJECT_MASS_ATTR, None)
    if mass is None or refresh:
        mass = env.scene["object"].root_physx_view.get_masses().sum(dim=1).to(env.device)
        setattr(env, _OBJECT_MASS_ATTR, mass)
    return mass


def f_slip(env: ManagerBasedRLEnv) -> torch.Tensor:
    """F_slip = slip_eta * mu_b * m * g: the handle pull the unsupported appliance resists."""
    return env.cfg.slip_eta * friction(env, "ground", 0.0) * object_total_mass(env) * 9.81


def reset_door_latch(env: ManagerBasedRLEnv, env_ids: EnvIds, latch_path: str, rho_range: tuple[float, float] = (0.0, 0.0)):
    """Re-arm the latch and draw rho ~ U(rho_range); F_res = rho * F_slip. Run after the door is shut."""
    ids = _resolve_env_ids(env, env_ids)
    _set_joint_enabled(ids, latch_path, True)
    _latch_enabled_state(env)[ids] = True
    _latch_dwell_state(env)[ids] = 0.0
    low, high = rho_range
    rho = low + (high - low) * torch.rand(ids.numel(), device=env.device)
    door_latch_threshold(env)[ids] = rho * f_slip(env)[ids]


# -- weld: a switchable table-to-appliance joint (stage 0 and the free/welded mix) -----------------


def free_base_state(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Which envs run a FREE-base episode this time. Bool ``(num_envs,)``."""
    return _state(env, _FREE_BASE_ATTR, lambda: torch.zeros(env.num_envs, dtype=torch.bool, device=env.device))


def _build_object_weld(env: ManagerBasedRLEnv, joint_path: str, root_body: str):
    """One fixed joint per env, table -> appliance root, at their current relative pose."""
    stage = sim_utils.get_current_stage()
    table, obj = env.scene["table"], env.scene["object"]
    pos, quat = subtract_frame_transforms(table.data.root_pos_w, table.data.root_quat_w, obj.data.root_pos_w, obj.data.root_quat_w)
    for env_id in range(env.num_envs):
        joint = UsdPhysics.FixedJoint.Define(stage, joint_path.format(env_id=env_id))
        joint.GetBody0Rel().SetTargets([f"/World/envs/env_{env_id}/table"])
        joint.GetBody1Rel().SetTargets([f"/World/envs/env_{env_id}/object/{root_body}"])
        joint.GetLocalPos0Attr().Set(Gf.Vec3f(*pos[env_id].tolist()))
        joint.GetLocalRot0Attr().Set(Gf.Quatf(*quat[env_id].tolist()))
        joint.GetLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        joint.GetLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        # keep the table-appliance contact alive while welded (it did not come back reliably otherwise)
        joint.CreateCollisionEnabledAttr().Set(True)


def reset_object_weld(env: ManagerBasedRLEnv, env_ids: EnvIds, joint_path: str, root_body: str, free_fraction: float):
    """Per episode: free base with probability ``free_fraction``, welded otherwise. Only changed joints are written."""
    stage = sim_utils.get_current_stage()
    if not stage.GetPrimAtPath(joint_path.format(env_id=0)).IsValid():
        _build_object_weld(env, joint_path, root_body)
    ids = _resolve_env_ids(env, env_ids)
    free = free_base_state(env)
    drawn = torch.rand(ids.numel(), device=env.device) < free_fraction
    changed = ids[drawn != free[ids]]
    free[ids] = drawn
    for env_id in changed.tolist():
        UsdPhysics.Joint.Get(stage, joint_path.format(env_id=env_id)).GetJointEnabledAttr().Set(not free[env_id].item())
