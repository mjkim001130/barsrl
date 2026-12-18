"""Randomized appliance placement at reset, from a start table of the placement region (paper App. D.1.3).

A start table (``configs/start_tables/<object>.npz``, written by ``scripts/placement/2_placement_region.py``)
holds N placements ``x = (p_x, p_y, yaw)`` of the appliance inside the placement region W, each with the arm
configurations that put both hands at the same grasp and support pose relative to the appliance as the
shipped start pose. At every reset each env draws one row: the appliance is put there and both arms start in
that row's configuration (the task hand's fingers start as in the shipped start pose and close in the
warm-up, as usual).

Used by the ``Bars-*-Placement-v0`` tasks: the same task, objective and curriculum, with the appliance
placement varied. This is the starting point for training per-object experts that are reached by a motion
planner (the planner only has to bring the hands to the grasp and support poses of the drawn row).
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import torch

from isaaclab.assets import Articulation
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_error_magnitude

from ..paths import REPO_ROOT

_ROW_ATTR = "_bars_start_row"
ARM_JOINT_NAMES = {"left": [f"left_joint{k}" for k in range(1, 8)], "right": [f"right_joint{k}" for k in range(1, 8)]}


@lru_cache(maxsize=None)
def load_start_table(path: str) -> dict:
    full = path if path.startswith("/") else str(REPO_ROOT / path)
    try:
        d = np.load(full, allow_pickle=False)
    except FileNotFoundError:
        raise FileNotFoundError(f"no start table at {full}: run scripts/placement/2_placement_region.py first") from None
    table = {k: d[k] for k in d.files}
    assert table["x"].shape[1] == 3 and table["q_left"].shape[1] == 7 and table["q_right"].shape[1] == 7
    return table


def _rows(env, env_ids: torch.Tensor) -> torch.Tensor:
    rows = getattr(env, _ROW_ATTR, None)
    if rows is None:
        rows = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        setattr(env, _ROW_ATTR, rows)
    return rows


def start_rows(env) -> torch.Tensor:
    """Row of the start table each env started from in this episode."""
    return _rows(env, None)


def reset_object_from_table(env, env_ids, table: str, asset_cfg: SceneEntityCfg = SceneEntityCfg("object")):
    """Draw a start-table row per reset env and put the appliance at that row's placement (height and tilt
    unchanged)."""
    asset: Articulation = env.scene[asset_cfg.name]
    ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids
    t = load_start_table(table)
    n = len(t["x"])
    rows = _rows(env, ids)
    rows[ids] = torch.randint(0, n, (len(ids),), device=env.device)
    x = torch.as_tensor(t["x"], dtype=torch.float32, device=env.device)[rows[ids]]
    state = asset.data.default_root_state[ids].clone()
    state[:, 0] = x[:, 0]
    state[:, 1] = x[:, 1]
    state[:, :3] += env.scene.env_origins[ids]
    half = 0.5 * x[:, 2]
    state[:, 3] = torch.cos(half)
    state[:, 4:6] = 0.0
    state[:, 6] = torch.sin(half)
    state[:, 7:] = 0.0
    asset.write_root_pose_to_sim(state[:, :7], env_ids=ids)
    asset.write_root_velocity_to_sim(state[:, 7:], env_ids=ids)


def reset_robot_from_table(env, env_ids, table: str, joint_pos: dict[str, float],
                           asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """Both arms from the env's start-table row; every other joint from ``joint_pos`` (the shipped start pose:
    the task hand's fingers) or its spawn value. Runs after ``reset_object_from_table``."""
    asset: Articulation = env.scene[asset_cfg.name]
    ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids
    t = load_start_table(table)
    rows = _rows(env, ids)[ids]
    targets = asset.data.default_joint_pos[ids].clone()
    for expr, value in joint_pos.items():
        joint_ids, _ = asset.find_joints(expr, preserve_order=False)
        targets[:, joint_ids] = value
    for side in ("left", "right"):
        joint_ids, _ = asset.find_joints(ARM_JOINT_NAMES[side], preserve_order=True)
        q = torch.as_tensor(t[f"q_{side}"], dtype=torch.float32, device=env.device)[rows]
        targets[:, joint_ids] = q
    targets = targets.clamp(asset.data.soft_joint_pos_limits[ids, :, 0], asset.data.soft_joint_pos_limits[ids, :, 1])
    asset.write_joint_state_to_sim(targets, torch.zeros_like(targets), env_ids=ids)
    asset.set_joint_position_target(targets, env_ids=ids)


def out_of_bound_from_reset(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("object"),
                            half_range: dict[str, tuple[float, float]] = {}, max_angle: float = math.pi) -> torch.Tensor:
    """``mdp.out_of_bound`` measured from this episode's start pose of the appliance instead of the spawn."""
    from .mdp.events import object_reset_pose

    obj: Articulation = env.scene[asset_cfg.name]
    start = object_reset_pose(env, asset_cfg)
    ranges = torch.tensor([half_range.get(k, (0.0, 0.0)) for k in ("x", "y", "z")], device=env.device)
    delta = obj.data.root_pos_w - start[:, :3]
    outside = ((delta < ranges[:, 0]) | (delta > ranges[:, 1])).any(dim=1)
    twisted = quat_error_magnitude(obj.data.root_quat_w, start[:, 3:7]) > max_angle
    diverged = ~torch.isfinite(obj.data.root_pos_w).all(dim=1) | ~torch.isfinite(obj.data.root_quat_w).all(dim=1)
    return outside | twisted | diverged


def use_start_table(cfg, table: str, half_range: dict[str, tuple[float, float]]) -> None:
    """Switch a BARS task config to resets from a start table."""
    from .env_cfg import OBJECT_WELD_PATH, rebase_object_weld

    contact_pose = cfg.events.reset_contact_pose.params["joint_pos"]
    hand_only = {k: v for k, v in contact_pose.items() if not k.startswith(("left_joint", "right_joint"))}
    cfg.events.reset_object.func = reset_object_from_table
    cfg.events.reset_object.params = {"table": table, "asset_cfg": SceneEntityCfg("object")}
    cfg.events.reset_contact_pose.func = reset_robot_from_table
    cfg.events.reset_contact_pose.params = {"table": table, "joint_pos": hand_only, "asset_cfg": SceneEntityCfg("robot")}
    # appended, so it runs after the appliance is placed and the weld exists (welded curriculum stages)
    cfg.events.rebase_object_weld = EventTerm(func=rebase_object_weld, mode="reset", params={"joint_path": OBJECT_WELD_PATH})
    term = cfg.terminations.object_moved
    term.func = out_of_bound_from_reset
    term.params = {"asset_cfg": SceneEntityCfg("object"), "half_range": half_range, "max_angle": term.params["max_angle"]}
