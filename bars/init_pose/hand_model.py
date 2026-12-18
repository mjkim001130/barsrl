"""Support-hand geometry in the tool frame (paper App. D.1.1, "hand geometry" input of step 1).

The support hand (Inspire RH56 FTP) presses with its four fingertip pads. The environment pins every hand
joint at 0, so the hand is the USD's zero pose. The rules need, in a TOOL frame

    fingertip-pad plane at z = 0, palm-pad centre at the origin, fingers along +x, pressing along -z,

(1) per-link convex hulls of the collision meshes (what PhysX collides with),
(2) on the 5 mm grid: the cells under the four fingertip pads ("press" cells, they must lie on the top surface)
    and the cells where anything hangs below the pad plane ("low" cells: thumb, palm casing, they must hang
    over free air), with how deep each low cell hangs,
(3) for the planner: the pose of the USD palm link in the tool frame, the lift of the pads above the plane,
    and a sphere cover of every link (written to ``configs/init_pose/hand_model.json``).

``pxr`` is imported inside ``hand_parts`` only.
"""

from __future__ import annotations

import numpy as np
import trimesh

from ..robot_spec import SUPPORT_CONTACT_BODY_LIST, SUPPORT_PALM_BODY
from .geometry import cover_spheres, open_stage, prim_mesh, world_matrix
from .params import GRID_RES, LOW_TOL, PLANE_TOL

HAND_ROOT = "/Rhand"                 # root prim of the stand-alone hand USD
PALM_LINK = SUPPORT_PALM_BODY        # right_base_link
CONTACT_LINKS = tuple(SUPPORT_CONTACT_BODY_LIST)  # links that can touch the appliance
FINGERS = ("index", "middle", "ring", "little")
# USD palm-link frame -> tool frame. In right_base_link: +z = fingers, +y = outward palm normal (the press
# direction, bars.robot_spec.SUPPORT_PRESS_AXIS), +x = finger spread. Tool: x = link z, y = -link x, z = -link y.
R_HAND = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])


def hand_parts(hand_usd: str, return_frames: bool = False):
    """Per-link convex hulls of the hand's collision meshes in the tool frame.

    With ``return_frames`` also returns (USD stage -> tool, 4x4) and (palm link in the tool frame, 4x4)."""
    from pxr import Usd, UsdGeom

    stage = open_stage(hand_usd)
    xc = UsdGeom.XformCache(Usd.TimeCode.Default())
    n2p = {p.GetName(): p for p in stage.Traverse()}
    Th = np.eye(4)
    Th[:3, :3] = R_HAND
    base = Th @ np.linalg.inv(world_matrix(xc, n2p[PALM_LINK]))

    per = {}
    root = stage.GetPseudoRoot().GetPath()
    for p in Usd.PrimRange(stage.GetPrimAtPath(HAND_ROOT), Usd.TraverseInstanceProxies()):
        q, link = p, None
        while q and q.GetPath() != root:
            if q.GetName() in CONTACT_LINKS:
                link = q.GetName()
                break
            q = q.GetParent()
        if link is None or "/collisions/" not in str(p.GetPath()):
            continue
        m = prim_mesh(p, xc)
        if m is None or not len(m.vertices):
            continue
        m.apply_transform(base)
        per.setdefault(link, []).append(trimesh.convex.convex_hull(m))  # PhysX collides with convex hulls
    per = {k: trimesh.util.concatenate(v) for k, v in per.items()}

    pads = trimesh.util.concatenate([m for n, m in per.items() if "force_sensor" in n and "thumb" not in n])
    z_plane = float(pads.bounds[0][2])
    pad_c = per["right_palm_force_sensor"].bounds.mean(0)[:2]
    shift = np.eye(4)
    shift[:3, 3] = [-pad_c[0], -pad_c[1], -z_plane]
    for m in per.values():
        m.apply_transform(shift)
    if return_frames:
        return per, shift @ base, shift @ Th
    return per


def cell_groups(per: dict, fingers=FINGERS, res: float = GRID_RES):
    """(press cells, low cells, drawing groups, heights, low depth) of the hand on the grid.

    press  (N, 2) the four fingertip pads' cells within PLANE_TOL of the pad plane
    low    (M, 2) every cell where some part of the hand is more than LOW_TOL below the pad plane
    draw   mesh groups for the figure (finger pads, thumb, palm pad, casing, finger links)
    heights {group: (z_min, z_max)} plus "_dip": how far the press-plane parts dip below the pads (the lift)
    depth  {(i, j): z} how far each low cell hangs below the pad plane (the deepest point of that cell)
    """

    def cells(mesh):
        lo, hi = mesh.bounds
        xs = np.arange(lo[0], hi[0] + res, res)
        ys = np.arange(lo[1], hi[1] + res, res)
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        org = np.stack([X.ravel(), Y.ravel(), np.full(X.size, lo[2] - 0.05)], 1)
        loc, ray, _ = mesh.ray.intersects_location(org, np.tile([0.0, 0.0, 1.0], (X.size, 1)), multiple_hits=False)
        out = np.full(X.size, np.nan)
        out[ray] = loc[:, 2]
        return np.stack([X.ravel(), Y.ravel()], 1), out

    finger_pads = trimesh.util.concatenate(
        [m for n, m in per.items() if "force_sensor" in n and "thumb" not in n and "palm" not in n])
    xy, z = cells(finger_pads)
    press = xy[np.isfinite(z) & (z <= PLANE_TOL)]

    whole = trimesh.util.concatenate(list(per.values()))
    xy, z = cells(whole)
    sel = np.isfinite(z) & (z < -LOW_TOL)
    low, low_z = xy[sel], z[sel]

    draw = dict(
        finger_pads=finger_pads,
        thumb=trimesh.util.concatenate([m for n, m in per.items() if "thumb" in n]),
        palm_pad=per["right_palm_force_sensor"],
        casing=per[PALM_LINK],
        fingers=trimesh.util.concatenate([m for n, m in per.items() if any(f in n for f in fingers) and "force_sensor" not in n]),
    )
    heights = {k: (float(v.bounds[0][2]), float(v.bounds[1][2])) for k, v in draw.items()}
    # anything in the press plane that still dips below the pads (the finger links do, by ~0.7 mm)
    dip = max(0.0, -min(v.bounds[0][2] for k, v in draw.items() if k in ("finger_pads", "fingers", "palm_pad")))
    heights["_dip"] = (dip, dip)
    # how far each low cell hangs below the pad plane, deepest point wins: a drawer whose top is below the
    # overhang cannot touch it however far it pulls out
    lc = np.unique(np.round(low / res).astype(int), axis=0)
    depth = {tuple(c): 0.0 for c in lc}
    for (x, y), zl in zip(low, low_z):
        k = (int(round(x / res)), int(round(y / res)))
        depth[k] = min(depth[k], float(zl))
    return np.unique(np.round(press / res).astype(int), axis=0) * res, lc * res, draw, heights, depth


def build_hand_model(hand_usd: str, fingers=FINGERS) -> dict:
    """The content of ``hand_model.json``.

    T_palm_in_tool  4x4 pose of the USD palm link (right_base_link) in the tool frame. The planner turns a
                    support pose (x, y, z, finger yaw) into a goal for that link with
                    T_base_palm = T_base_obj . trans(x, y, z) . Rz(yaw) . T_palm_in_tool
    lift_mm         how far the press-plane parts dip below the pads (the hand starts this much higher)
    spheres         {link: [{center, radius}]} covering every hand collision hull, tool frame
    pads_in_tool    the fingertip pads' and the palm pad's extent (the planner re-checks the frame on the robot)
    """
    per, _, T_palm_in_tool = hand_parts(hand_usd, return_frames=True)
    _, _, draw, heights, _ = cell_groups(per, fingers)  # (the old dump_hand.py unpacked 4 of the 5 values)
    spheres = {k: cover_spheres(trimesh.convex.convex_hull(m), max_n=6, n_surface=600, pitch_div=3.0) for k, m in per.items()}
    return dict(
        T_palm_in_tool=T_palm_in_tool.tolist(),
        palm_link=PALM_LINK,
        lift_mm=heights["_dip"][0] * 1000,
        spheres=spheres,
        n_spheres=sum(map(len, spheres.values())),
        pads_in_tool=dict(finger_pad_bounds=np.asarray(draw["finger_pads"].bounds).tolist(),
                          palm_pad_bounds=np.asarray(draw["palm_pad"].bounds).tolist()),
    )
