"""Step 1 of the placement region (paper App. D.1.3): read, once per appliance, the frames the closed-form
construction needs from the simulation at the shipped start pose, and write them to
``configs/placement/<object>_frames.json``.

    python scripts/placement/1_extract_frames.py --headless                    # all three appliances
    python scripts/placement/1_extract_frames.py --headless --objects microwave

Written (all in the robot root frame, poses as 4x4 lists, quaternions never used):
    object        appliance root body at its nominal placement
    hands         task-hand control frame (left_hand_ee_link) and support palm (right_base_link)
    arms          link0 (base) and link8 (flange) of each arm, and the arm joint angles
    moving_part   the door / drawer body, its joint (type, axis and anchor in the root frame), and the goal range
Everything after this step is pure python (pinocchio), see ``2_reachable_sets.py``.
"""

import argparse
import json
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--objects", default="microwave,airfryer,fridge")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from pxr import UsdGeom, UsdPhysics  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
import bars.sim  # noqa: E402,F401  registers the tasks
from bars import objects as A  # noqa: E402
from bars.paths import REPO_ROOT  # noqa: E402
from bars.robot_spec import PULL_EE_BODY, SUPPORT_PALM_BODY  # noqa: E402
from bars.sim.env_cfg import DOOR_OPEN_SIGN, DOOR_PULL_AXIS_B  # noqa: E402

TASKS = {"microwave": "Bars-Microwave-v0", "airfryer": "Bars-Airfryer-v0", "fridge": "Bars-Fridge-v0"}
MOVING = {"microwave": (A.MW_BODY, A.MW_DOOR, A.MW_JOINT, A.DOOR_GOAL_RANGE),
          "airfryer": (A.AF_BODY, A.AF_DRAWER, A.AF_JOINT, A.AF_GOAL_RANGE),
          "fridge": (A.FR_BODY, A.FR_DOOR, A.FR_JOINT, A.DOOR_GOAL_RANGE)}


def quat_to_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def T(pos, quat):
    M = np.eye(4)
    M[:3, :3] = quat_to_R(np.asarray(quat, dtype=float))
    M[:3, 3] = pos
    return M


def gf_to_T(xf):
    """pxr Gf.Matrix4d (row-vector convention) -> 4x4 column-vector numpy."""
    return np.array(xf, dtype=float).T


def extract(name: str) -> dict:
    cfg = parse_env_cfg(TASKS[name], device="cuda:0", num_envs=1)
    cfg.init_stage = 0
    env = gym.make(TASKS[name], cfg=cfg)
    env.reset()
    u = env.unwrapped
    robot, obj = u.scene["robot"], u.scene["object"]
    root = T(robot.data.root_pos_w[0].cpu().numpy(), robot.data.root_quat_w[0].cpu().numpy())
    inv_root = np.linalg.inv(root)

    def body(asset, body_name):
        i = asset.body_names.index(body_name)
        return inv_root @ T(asset.data.body_pos_w[0, i].cpu().numpy(), asset.data.body_quat_w[0, i].cpu().numpy())

    body_root, moving, joint_name, goal_range = MOVING[name]
    out = {
        "object": name,
        "task": TASKS[name],
        "object_root": body(obj, body_root).tolist(),
        "hands": {"task": {"body": PULL_EE_BODY, "T_root": body(robot, PULL_EE_BODY).tolist()},
                  "support": {"body": SUPPORT_PALM_BODY, "T_root": body(robot, SUPPORT_PALM_BODY).tolist()}},
        "arms": {},
    }
    for side in ("left", "right"):
        ids = [robot.joint_names.index(f"{side}_joint{k}") for k in range(1, 8)]
        out["arms"][side] = {
            "T_root_link0": body(robot, f"{side}_link0").tolist(),
            "T_root_link8": body(robot, f"{side}_link8").tolist(),
            "q": robot.data.joint_pos[0, ids].cpu().numpy().tolist(),
        }

    # the moving part's joint, from the USD: anchor and axis in the root frame at the closed state
    stage = sim_utils.get_current_stage()
    jprim = None
    for prim in stage.Traverse():
        if prim.GetPath().pathString.startswith("/World/envs/env_0/object") and prim.GetName() == joint_name:
            jprim = prim
            break
    assert jprim is not None, joint_name
    kind = "revolute" if jprim.IsA(UsdPhysics.RevoluteJoint) else "prismatic"
    j = UsdPhysics.RevoluteJoint(jprim) if kind == "revolute" else UsdPhysics.PrismaticJoint(jprim)
    body1 = stage.GetPrimAtPath(j.GetBody1Rel().GetTargets()[0])
    xf_world_body1 = gf_to_T(UsdGeom.Xformable(body1).ComputeLocalToWorldTransform(0))
    lp1 = np.array(j.GetLocalPos1Attr().Get(), dtype=float)
    lr1 = j.GetLocalRot1Attr().Get()
    R_body1_joint = quat_to_R([lr1.GetReal(), *lr1.GetImaginary()])
    # remove the USD scale from the world transform before mapping the anchor
    scale = np.linalg.norm(xf_world_body1[:3, :3], axis=0)
    W = xf_world_body1.copy()
    W[:3, :3] = W[:3, :3] / scale
    anchor_w = xf_world_body1 @ np.r_[lp1, 1.0]
    axis_letter = j.GetAxisAttr().Get()
    axis_local = {"X": [1, 0, 0], "Y": [0, 1, 0], "Z": [0, 0, 1]}[axis_letter]
    axis_w = W[:3, :3] @ R_body1_joint @ np.array(axis_local, dtype=float)
    anchor = (inv_root @ anchor_w)[:3]
    axis = inv_root[:3, :3] @ axis_w
    T_root_moving = body(obj, moving)
    # axis-aligned box of the whole appliance in its root frame (coarse clearance check of the arms)
    obj_prim = stage.GetPrimAtPath("/World/envs/env_0/object")
    root_prim = next(p for p in stage.Traverse() if p.GetPath().pathString.startswith("/World/envs/env_0/object/")
                     and p.GetName() == body_root)
    cache = UsdGeom.BBoxCache(0, [UsdGeom.Tokens.default_, UsdGeom.Tokens.render], useExtentsHint=False)
    box_w = cache.ComputeWorldBound(obj_prim).ComputeAlignedRange()
    T_world_rootbody = gf_to_T(UsdGeom.Xformable(root_prim).ComputeLocalToWorldTransform(0))
    T_world_rootbody[:3, :3] /= np.linalg.norm(T_world_rootbody[:3, :3], axis=0)
    corners = np.array([[x, y, z, 1.0] for x in (box_w.GetMin()[0], box_w.GetMax()[0])
                        for y in (box_w.GetMin()[1], box_w.GetMax()[1]) for z in (box_w.GetMin()[2], box_w.GetMax()[2])])
    local = (np.linalg.inv(T_world_rootbody) @ corners.T).T[:, :3]
    out["object_box"] = {"frame": "object_root", "min": local.min(0).tolist(), "max": local.max(0).tolist()}
    out["support_surface"] = {"riser": [0.38, 0.23, A.AF_RISER_H]} if name == "airfryer" else {}
    out["moving_part"] = {
        "body": moving, "joint": joint_name, "type": kind,
        "axis_root": (axis / np.linalg.norm(axis)).tolist(), "anchor_root": anchor.tolist(),
        "T_root_closed": T_root_moving.tolist(),
        "open_sign": DOOR_OPEN_SIGN,
        "pull_axis_in_moving": list(DOOR_PULL_AXIS_B),
        "goal_range": list(goal_range), "goal_unit": "rad" if kind == "revolute" else "m",
    }
    env.close()
    return out


def main():
    os.makedirs(REPO_ROOT / "configs" / "placement", exist_ok=True)
    for name in args.objects.split(","):
        data = extract(name)
        path = REPO_ROOT / "configs" / "placement" / f"{name}_frames.json"
        with open(path, "w") as f:
            json.dump(data, f, indent=1)
        print(f"wrote {path}", flush=True)


try:
    with torch.inference_mode():
        main()
    print("EXTRACT_DONE", flush=True)
except Exception:
    import traceback

    traceback.print_exc()
    print("EXTRACT_FAILED", flush=True)
os._exit(0)  # skip app.close(), which can hang after a headless run
