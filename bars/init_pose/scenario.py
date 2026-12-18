"""The scenario of the initial-pose rules: robot + environment + appliances (paper App. D.1, "Inputs").

D.1 lists the inputs of the rules: the robot model (kinematics, joint ranges, torque limits, link masses, hand
geometry), the appliance model (top surface, handle mesh, articulation, mass, base friction) and the force
limits F_pull^max and F_s^{n,max}. The kinematics, masses and meshes are read from the USD files; this file
names those files and adds what a USD does not carry (which prims are the body / moving part / joint, the
mass and friction used by eq. 11, the force limits, the handle catalogue, the robot's frames and margins).

    from bars.init_pose import scenario
    S = scenario.load()                     # configs/init_pose/scenario_franka.yaml
    S.object("airfryer")["mass_kg"]         # 4.4
    S.asset(S.robot["usd"])                 # absolute path of the robot USD

Asset paths in the file are relative to ``asset_root`` (itself relative to the scenario file), which defaults
to the repository's ``assets/`` directory. Where an appliance stands is NOT in the scenario: it is the
``placement`` of ``configs/start_poses/<object>.json`` (``bars.layout``) unless a placement is passed in.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from ..paths import ASSETS_DIR, REPO_ROOT

CONFIG_DIR = REPO_ROOT / "configs" / "init_pose"
DEFAULT_SCENARIO = CONFIG_DIR / "scenario_franka.yaml"
DEFAULT_HAND_MODEL = CONFIG_DIR / "hand_model.json"
DEFAULT_GRASPS = CONFIG_DIR / "handle_grasps.json"
RESULTS_DIR = CONFIG_DIR / "results"
WORK_DIR = REPO_ROOT / "logs" / "init_pose"  # default output directory of scripts/init_pose/3_* .. 6_*

REQUIRED = {
    "robot": ["usd", "stage_root", "base_link", "support_hand", "support_arm", "task_arm"],
    "environment": ["gravity", "env_root", "obstacles", "surface", "spawn_yaw_deg"],
    "objects": [],
}
OBJECT_FIELDS = ["usd", "body_prim", "part_prim", "joint_prim", "mass_kg", "scale", "mu_with_surface",
                 "release_N", "press_cap_N", "task"]


class Scenario:
    def __init__(self, path=DEFAULT_SCENARIO):
        import yaml

        self.path = Path(path).resolve()
        d = yaml.safe_load(self.path.read_text())
        missing = [b for b in REQUIRED if b not in d]
        if missing:
            raise ValueError(f"{self.path.name}: missing block(s) {missing}; a scenario needs the robot, the "
                             f"environment and the objects")
        for block, keys in REQUIRED.items():
            gap = [k for k in keys if k not in d[block]]
            if gap:
                raise ValueError(f"{self.path.name}: {block} is missing {gap}")
        if not d["objects"]:
            raise ValueError(f"{self.path.name}: no objects")
        for n, o in d["objects"].items():
            gap = [k for k in OBJECT_FIELDS if k not in o]
            if gap:
                raise ValueError(f"{self.path.name}: object {n!r} is missing {gap}")
        self.name = d.get("name", self.path.stem)
        root = d.get("asset_root")
        self.root = (self.path.parent / root).resolve() if root else ASSETS_DIR
        self.robot, self.env, self.objects = d["robot"], d["environment"], d["objects"]
        # the handles the robot knows how to take: one reference grasp per entry (handle_grasps.json); an
        # appliance whose bar matches none of them is rejected rather than grasped with the wrong grasp
        self.handles = d.get("handles", {})

    def asset(self, rel) -> str:
        """Absolute path of an asset given relative to ``asset_root``."""
        p = self.root / rel
        if not p.exists():
            raise FileNotFoundError(f"{self.path.name}: {p} does not exist")
        return str(p)

    def object(self, name: str) -> dict:
        if name not in self.objects:
            raise KeyError(f"{self.path.name}: no object {name!r}; have {list(self.objects)}")
        return self.objects[name]

    def force_limits(self, name: str) -> tuple[float, float]:
        """(F_pull^max, F_s^{n,max}) in N: the pull cap is 1.15 x the release force, the press cap is the
        support arm's action scale of the training task."""
        from .params import PULL_CAP_FACTOR

        o = self.object(name)
        return PULL_CAP_FACTOR * float(o["release_N"]), float(o["press_cap_N"])

    @lru_cache(maxsize=None)
    def _robot_links(self) -> dict:
        from .geometry import open_stage, prims_by_name, world_matrix
        from pxr import Usd, UsdGeom

        stage = open_stage(self.asset(self.robot["usd"]))
        xc = UsdGeom.XformCache(Usd.TimeCode.Default())
        return {n: world_matrix(xc, p)[:3, 3] for n, p in prims_by_name(stage).items()}

    def shoulder_world(self):
        """Where the support arm's coarse reach bound is measured from, read out of the robot USD."""
        link = self.robot["support_arm"].get("shoulder_link")
        return None if not link else np.array(self._robot_links()[link])

    def arm_bases_world(self) -> tuple[np.ndarray, np.ndarray]:
        """(support, task) arm base positions, read out of the robot USD."""
        links = self._robot_links()
        out = []
        for side in ("support_arm", "task_arm"):
            link = self.robot[side]["base_link"]
            if link not in links:
                raise KeyError(f"{self.robot['usd']}: no link {link!r} for {side}")
            out.append(np.array(links[link]))
        return tuple(out)

    def __hash__(self):  # lru_cache on a method needs a hashable self
        return hash(self.path)

    def __repr__(self):
        return (f"<Scenario {self.name}: objects {list(self.objects)}, robot {Path(self.robot['usd']).name}, "
                f"surface {self.env['surface']!r}>")


def load(path=DEFAULT_SCENARIO) -> Scenario:
    return Scenario(path)
