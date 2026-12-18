"""`ManagerBasedRLEnv` plus the three things the managers cannot express: the press floor, the
grip-closing warmup at the start of every episode, and observation sanitising."""

from __future__ import annotations

import torch

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import SceneEntityCfg

from . import mdp

# First steps of every episode: arms frozen, grip closing (knuckles first, distal joints from
# WARMUP_STAGE_STEPS), latch held shut, pulling arm pinned to the reset pose. The reset puts the hand
# just clear of the bar; the fingers close onto it here. The drift reference is re-taken at the end.
WARMUP_STEPS = 25
WARMUP_STAGE_STEPS = 10
OBS_BOUND = 100.0  # observations are raw physical units; this only bounds a diverged env


class BarsEnv(ManagerBasedRLEnv):
    def __init__(self, cfg, **kwargs):
        super().__init__(cfg, **kwargs)
        am = self.action_manager
        start = lambda name: sum(am.action_term_dim[: am.active_terms.index(name)])  # noqa: E731
        self._tip_bodies = cfg.observations.privileged.margins.params["margin_params"]["tip_bodies"]  # for mdp.contacts_held
        self._grip_index = start("g_pull")
        self._grip_term = am.get_term("g_pull")
        # the palm-normal force command: floored at r_brace's "press" force, since a contact can only push
        self._press_index = None  # single-arm baseline (`bars.single_arm`): no support arm, no press floor
        if "support_dx" in am.active_terms:
            support = am.get_term("support_dx")
            axes = list(support.cfg.controller_cfg.contact_wrench_control_axes_task)
            self._press_index = start("support_dx") + 6 + axes.index(max(axes))
            self._press_floor = self.reward_manager.get_term_cfg("brace").params["support_force_min"] / support.cfg.wrench_scale
        self._pull_arm_ids = list(am.get_term("pull_dx")._joint_ids)
        self._arm_hold_q = self.scene["robot"].data.joint_pos[:, self._pull_arm_ids].clone()

    def step(self, action: torch.Tensor):
        action = action.clone()
        if self._press_index is not None:
            action[:, self._press_index].clamp_(min=self._press_floor)
        settling = self.episode_length_buf < WARMUP_STEPS
        if settling.any():
            closing = torch.zeros_like(action)
            closing[:, self._grip_index] = 1.0
            action = torch.where(settling.unsqueeze(-1), closing, action)
            mdp.hold_door_latch(self, settling.nonzero(as_tuple=True)[0])
        self._grip_term.distal_open[:] = self.episode_length_buf < WARMUP_STAGE_STEPS
        self._hold_pull_arm(settling)
        obs, reward, terminated, truncated, extras = super().step(action)
        settled = self.episode_length_buf == WARMUP_STEPS
        if settled.any():
            mdp.capture_object_root(self, settled.nonzero(as_tuple=True)[0], SceneEntityCfg("object"))
        return self._sanitise(obs), reward, terminated, truncated, extras

    def reset(self, *args, **kwargs):
        obs, extras = super().reset(*args, **kwargs)
        return self._sanitise(obs), extras

    def _hold_pull_arm(self, hold: torch.Tensor):
        """Write the pulling arm back to its reset pose (captured on the episode's first step)."""
        robot = self.scene["robot"]
        fresh = self.episode_length_buf == 0
        if fresh.any():
            ids = fresh.nonzero(as_tuple=True)[0]
            self._arm_hold_q[ids] = robot.data.joint_pos[ids][:, self._pull_arm_ids]
        if hold.any():
            ids = hold.nonzero(as_tuple=True)[0]
            q = self._arm_hold_q[ids]
            robot.write_joint_state_to_sim(q, torch.zeros_like(q), joint_ids=self._pull_arm_ids, env_ids=ids)

    @staticmethod
    def _sanitise(obs):
        """NaN -> 0 and clip, in place: one diverged env must not abort rsl_rl (it is terminated anyway)."""
        for values in obs.values():
            torch.nan_to_num(values, nan=0.0, posinf=OBS_BOUND, neginf=-OBS_BOUND, out=values)
            values.clamp_(-OBS_BOUND, OBS_BOUND)
        return obs
