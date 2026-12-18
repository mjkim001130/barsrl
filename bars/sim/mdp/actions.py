"""Grip action, and the arm OSC with a posture (null-space) term for the 7-DoF Franka arms."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation
from isaaclab.envs.mdp.actions.actions_cfg import OperationalSpaceControllerActionCfg
from isaaclab.envs.mdp.actions.task_space_actions import OperationalSpaceControllerAction
from isaaclab.managers.action_manager import ActionTerm, ActionTermCfg
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


class GripAction(ActionTerm):
    """One scalar -> finger position targets. ``-1`` = spawn (open), ``>= 0`` = closed limit, so a
    neutral command holds the grasp. ``distal_open`` (set by the env's warmup) keeps the distal joints
    open while the knuckles close first."""

    cfg: GripActionCfg
    _asset: Articulation

    def __init__(self, cfg: GripActionCfg, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        self._joint_ids, names = self._asset.find_joints(cfg.joint_names)
        self._raw = torch.zeros(self.num_envs, 1, device=self.device)
        self._open = self._asset.data.default_joint_pos[:, self._joint_ids].clone()
        limits = self._asset.data.soft_joint_pos_limits[:, self._joint_ids]
        far = (limits - self._open.unsqueeze(-1)).abs().argmax(dim=-1, keepdim=True)
        self._closed = limits.gather(-1, far).squeeze(-1)  # whichever limit is further from spawn
        self._targets = self._open.clone()
        self.distal_open = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._distal = [i for i, n in enumerate(names) if n.endswith("joint2")]

    @property
    def action_dim(self) -> int:
        return 1

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._targets

    def process_actions(self, actions: torch.Tensor) -> None:
        self._raw[:] = actions
        fraction = 1.0 + self._raw.clamp(-1.0, 0.0)
        desired = self._open + (self._closed - self._open) * fraction
        if self._distal:
            hold = self.distal_open.unsqueeze(-1)
            desired[:, self._distal] = torch.where(hold, self._open[:, self._distal], desired[:, self._distal])
        self._targets[:] = desired

    def apply_actions(self) -> None:
        self._asset.set_joint_position_target(self._targets, joint_ids=self._joint_ids)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        self._raw[env_ids] = 0.0
        self.distal_open[env_ids if env_ids is not None else slice(None)] = False


@configclass
class GripActionCfg(ActionTermCfg):
    class_type: type[ActionTerm] = GripAction
    joint_names: list[str] = MISSING


class PostureOSCAction(OperationalSpaceControllerAction):
    """Isaac Lab's OSC plus a null-space pull toward the arm posture this episode started in.

    A 7-joint arm can swing its elbow without moving the hand, and the task-space law alone leaves that
    motion free, so the elbow drifts. The null-space term (``nullspace_control="position"``) pulls the
    joints toward ``q_null`` = the joint positions at the episode's first step (the appliance's contact
    pose), projected so it cannot move the hand:

        tau_null = (I - J^T (J^+)^T) M (Kp_null (q_null - q) - Kd_null qd),   Kd_null = 2 zeta sqrt(Kp_null)

    J = 6x7 hand Jacobian, J^+ = Moore-Penrose pseudo-inverse (partial inertial decoupling is on, so the
    controller uses this projector, not the dynamically consistent one), M = 7x7 joint mass matrix.
    The projector only depends on the null space of J, so the frame J is expressed in does not matter.
    """

    def __init__(self, cfg: PostureOSCActionCfg, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        # "default" resolves to the spawn pose; replaced per env on each episode's first step
        self._nullspace_joint_pos_target = self._asset.data.joint_pos[:, self._joint_ids].clone()

    def process_actions(self, actions: torch.Tensor):
        fresh = self._env.episode_length_buf == 0
        if fresh.any():
            q = self._asset.data.joint_pos[:, self._joint_ids]
            self._nullspace_joint_pos_target[fresh] = q[fresh]
        super().process_actions(actions)


@configclass
class PostureOSCActionCfg(OperationalSpaceControllerActionCfg):
    class_type: type[ActionTerm] = PostureOSCAction
    nullspace_joint_pos_target: str = "default"  # required by the parent when nullspace_control="position"
