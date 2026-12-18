"""The Isaac Lab environment the planner and the in-simulation checks run in (paper App. D.1, simulation side).

``env_cfg(name, ...)`` returns the task's env config (``bars.sim``) for one appliance, optionally with the
appliance moved to another placement ``{"front_gap", "center_y"}`` (the air fryer's riser moves with it) and
with another reset pose of the arms and the task hand (``joint_pos``, the ``joint_pos`` block of a start-pose
file). Needs Isaac Lab; call it after ``AppLauncher`` has started the app.
"""

from __future__ import annotations

from .. import layout as L
from .appliance_model import spawn_position

TASKS = {"microwave": "Bars-Microwave-v0", "airfryer": "Bars-Airfryer-v0", "fridge": "Bars-Fridge-v0"}


def env_cfg(name: str, num_envs: int = 1, device: str = "cuda:0", placement: dict | None = None,
            joint_pos: dict | None = None):
    import bars.sim  # noqa: F401  registers the tasks
    from isaaclab_tasks.utils import parse_env_cfg

    cfg = parse_env_cfg(TASKS[name], device=device, num_envs=num_envs)
    if placement is not None:
        old = tuple(cfg.scene.object.init_state.pos)
        new = spawn_position(name, placement)
        delta = [n - o for n, o in zip(new, old)]
        if max(abs(v) for v in delta) > 1e-6:
            cfg.scene.object.init_state.pos = new
            if hasattr(cfg.scene, "riser"):  # the air fryer's riser stands under it
                p = cfg.scene.riser.init_state.pos
                cfg.scene.riser.init_state.pos = (p[0] + delta[0], p[1] + delta[1], p[2])
            box = cfg.terminations.object_moved.params["in_bound_range"]  # re-centred on the spawn
            for i, axis in enumerate(("x", "y", "z")):
                if axis in box:
                    lo, hi = box[axis]
                    box[axis] = (lo + delta[i], hi + delta[i])
            print(f"[env  ] {name} placed at {placement} (spawn {new}, moved by {[round(v, 4) for v in delta]} m)")
    if joint_pos is not None:
        cfg.events.reset_contact_pose.params["joint_pos"] = {k: float(v) for k, v in joint_pos.items()}
    return cfg


def current_placement(name: str) -> dict:
    """The placement the env uses by default (``configs/start_poses/<name>.json``)."""
    return dict(L.placement(name))
