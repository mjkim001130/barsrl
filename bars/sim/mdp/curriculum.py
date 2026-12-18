"""Stage curriculum: discrete stages, promoted on the success rate of free-base episodes.

A stage is applied wholesale (no interpolation): weld/free mix, rho range, drag, mass and friction
ranges, observation noise, and the stage scales on the brace reward and the safety costs.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase

from .events import free_base_state, object_total_mass

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

SAFETY_TERMS = ("margin", "overgrip", "offaxis")
NOISE_BANDS = {"pull_wrist_ft": 1.0, "pull_tactile": 0.2, "support_wrist_ft": 1.0, "support_tactile": 0.5}


class StageScheduler(ManagerTermBase):
    """Promote when ``promote_at`` of the last ``window`` (0 = ``num_envs``) finished free-base
    episodes that STARTED under the current stage ended in the ``success`` termination. No demotion."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.stage = int(env.cfg.init_stage)
        self.hits, self.episodes, self.rate = 0, 0, 0.0
        self._fresh = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)  # reset since the stage changed?
        events, rewards = env.event_manager, env.reward_manager
        # nominal values a stage scales, read once from the cfg
        self._mu0 = {n: tuple(events.get_term_cfg(n).params["static_range"]) for n in ("fingertip_friction", "palm_friction", "ground_friction")}
        self._w0 = {n: rewards.get_term_cfg(n).weight for n in SAFETY_TERMS}
        self._brace0 = rewards.get_term_cfg("brace").weight
        self._pull_cap = float(env.action_manager.get_term("pull_dx").cfg.wrench_scale)
        self._apply(env, cfg.params["stages"][self.stage], resample=False)  # startup events have not run yet

    @staticmethod
    def _field(stage, name):
        """Stages are configclasses, or dicts after hydra's round trip."""
        return stage[name] if isinstance(stage, dict) else getattr(stage, name)

    @staticmethod
    def _door_mass(env) -> float:
        """Appliance mass NOT on the body the mass event writes (door, dials, basket)."""
        masses = env.scene["object"].root_physx_view.get_masses()[0]
        body_ids = env.event_manager.get_term_cfg("object_mass").params["asset_cfg"].body_ids
        return float(masses.sum() - masses[body_ids].sum())

    def _apply(self, env, stage, resample: bool = True):
        f = lambda name: self._field(stage, name)  # noqa: E731
        events = env.event_manager
        events.get_term_cfg("reset_object_weld").params["free_fraction"] = f("free_fraction")
        for name, weight in self._w0.items():
            env.reward_manager.get_term_cfg(name).weight = f("safety_weights") * weight
        env.reward_manager.get_term_cfg("brace").weight = f("brace_weight") * self._brace0
        rho_range = tuple(f("rho_range"))
        events.get_term_cfg("reset_door_latch").params["rho_range"] = rho_range
        resistance = f("resistance")
        events.get_term_cfg("sample_resistance").params.update(
            peak_torque_range=self._field(resistance, "peak_torque"),
            peak_angle_range=self._field(resistance, "peak_angle"),
            sharpness_range=self._field(resistance, "sharpness"),
            residual_torque_range=self._field(resistance, "residual_torque"),
        )
        # mass and friction are per-env STARTUP draws; re-running the startup pass makes them per stage
        mass_range = f("object_mass")
        events.get_term_cfg("object_mass").params["mass_distribution_params"] = mass_range
        low, high = f("friction_scale")
        for name, (mu_low, mu_high) in self._mu0.items():
            events.get_term_cfg(name).params["static_range"] = (mu_low * low, mu_high * high)
        mu_b = f("mu_b_range")
        if mu_b is not None:
            # absolute worktop band, top clipped so rho_hi on the heaviest body stays under the pull cap
            mu_lo, mu_hi = mu_b
            total_hi = mass_range[1] + self._door_mass(env)
            mu_hi = min(mu_hi, self._pull_cap / (rho_range[1] * env.cfg.slip_eta * total_hi * 9.81))
            events.get_term_cfg("ground_friction").params["static_range"] = (mu_lo, max(mu_lo, mu_hi))
        if resample:
            events.apply(mode="startup")
            object_total_mass(env, refresh=True)
            self._fresh.zero_()
        # corruption is always on; a stage only sets the band (0 = no noise)
        policy = env.observation_manager.cfg.policy
        for name, band in NOISE_BANDS.items():
            term = getattr(policy, name)
            if term is not None and term.noise is not None:  # None: term dropped (single-arm baseline)
                term.noise.n_min, term.noise.n_max = -band * f("observation_noise"), band * f("observation_noise")
            if term is not None and "error_scale" in term.params:  # real-rig F/T error model (mdp.RealWristWrench)
                term.params["error_scale"] = float(f("observation_noise"))

    def __call__(self, env: ManagerBasedRLEnv, env_ids: Sequence[int], stages: Sequence, window: int = 0):
        """Called on reset with the envs that just ended; returns the stage (logged as Curriculum/stages)."""
        stage = stages[self.stage]
        keep = self._fresh[env_ids].clone()  # only episodes that began under this stage
        self._fresh[env_ids] = True
        if self._field(stage, "free_fraction") > 0.0:
            keep &= free_base_state(env)[env_ids]  # only the free-base half the stage is teaching
        success = env.termination_manager.get_term("success")[env_ids][keep]
        self.hits += int(success.sum().item())
        self.episodes += success.numel()
        if self.episodes >= (window or env.num_envs):
            self.rate = self.hits / self.episodes
            if self.rate >= self._field(stage, "promote_at") and self.stage + 1 < len(stages):
                self.stage += 1
                self._apply(env, stages[self.stage])
                print(f"[curriculum] stage {self.stage} -- {self.rate:.0%} of the last {self.episodes} episodes")
            self.hits, self.episodes = 0, 0
        return float(self.stage)
