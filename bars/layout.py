"""The bench: table, robot mounts, where each appliance stands, and both arms' start poses.

Pure python (no Isaac), so the same numbers are used by the simulation, the initial-pose tools and the
real robot.

Frame: the robot root is on the top surface of the two mounts, midway between the two arm bases. +x
points away from the table, so the table and the appliances are at -x. The left arm (FR3, task arm)
stands at y = -0.4, the right arm (Panda, support arm) at y = +0.4. The appliances are spawned turned
90 deg about +z, so their door faces the robots (+x).

Start poses live in ``configs/start_poses/<object>.json`` (produced with the initial-pose rules, see
``docs/initial_pose.md``). Each file holds the placement of the appliance and the absolute joint angles of
both arms and of the task hand at the start of an episode.
"""

from __future__ import annotations

import json
from functools import lru_cache

from .paths import START_POSES_DIR

# -- bench (measured) -----------------------------------------------------------------------------
MOUNT_TOP_M = 0.70
TABLE_TOP_M = 0.81
TABLE_TOP_Z = TABLE_TOP_M - MOUNT_TOP_M     # 0.11 above the robot root
TABLE_FRONT_X = -0.60                       # base line -> table front edge
TABLE_SIZE = (0.75, 1.20)                   # depth (x), width (y)
TABLE_THICK = 0.04                          # simulation slab only
TABLE_CENTER = (TABLE_FRONT_X - TABLE_SIZE[0] / 2.0, 0.0, TABLE_TOP_Z - TABLE_THICK / 2.0)
BASE_SPACING = 0.80
MOUNT_SIZE = (0.68, 0.67, MOUNT_TOP_M)      # x, y, height; each base sits in the middle of its mount

# -- appliances on the table ----------------------------------------------------------------------
# An appliance is placed by two numbers that can be taped out on the real table (start pose files):
#   front_gap  table front edge -> the appliance's front face (door side), m, along x
#   center_y   table centre line -> the appliance's centre, m, + toward the right (Panda) arm
# FRONT_OFFSET is how far the front face sits from the appliance's USD origin toward the robot
# (USD bounding box, spawn yaw 90 deg), so spawn x = TABLE_FRONT_X - front_gap - FRONT_OFFSET.
FRONT_OFFSET = {"microwave": 0.419, "fridge": 0.284, "airfryer": 0.241}
AF_RISER_H = 0.08           # the air fryer stands on an 80 mm riser (0.38 x 0.23 m)
AF_ORIGIN_Z = 0.156357      # air fryer USD origin above its feet

OBJECTS = ("microwave", "airfryer", "fridge")


@lru_cache(maxsize=None)
def start_pose(name: str, variant: str = "") -> dict:
    """The start pose file of one appliance, ``configs/start_poses/<name>[_<variant>].json``:
    ``{"object", "placement": {...}, "joint_pos": {...}, "notes": [...]}``."""
    stem = f"{name}_{variant}" if variant else name
    with open(START_POSES_DIR / f"{stem}.json") as f:
        data = json.load(f)
    assert data["object"] == name, f"{stem}.json describes {data['object']}"
    return data


def placement(name: str, variant: str = "") -> dict:
    return start_pose(name, variant)["placement"]


def contact_pose(name: str, variant: str = "") -> dict[str, float]:
    """Absolute joint angles (rad) of both arms and the task hand at the start of an episode."""
    return dict(start_pose(name, variant)["joint_pos"])


def spawn(name: str) -> tuple[float, float, float]:
    """USD origin of the appliance in the robot root frame."""
    p = placement(name)
    x = TABLE_FRONT_X - p["front_gap"] - FRONT_OFFSET[name]
    y = p["center_y"]  # USD origins sit at the bounding-box centre across the width (< 1 mm)
    z = TABLE_TOP_Z + (AF_RISER_H + AF_ORIGIN_Z if name == "airfryer" else 0.0)
    return (round(x, 4), round(y, 4), round(z, 6))


# -- optional: appliance placement error (off by default; the paper's setting has none) ------------
# Used only by the *-PoseNoise-v0 task variants: the robots go to the start pose first, then a person
# sets the appliance in, so it lands within about this much of the planned spot.
OBJECT_POSE_NOISE = {"x": (-0.01, 0.01), "y": (-0.01, 0.01), "yaw": (-0.0523599, 0.0523599)}  # +-1 cm, +-3 deg


if __name__ == "__main__":
    for n in OBJECTS:
        print(f"{n:10s} spawn {spawn(n)}  placement {placement(n)}")
