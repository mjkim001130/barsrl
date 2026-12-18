"""Task-hand contact tests of a grasp candidate (paper App. D.1.2, step 2, the geometric part).

A candidate (a pose of the task hand's control link, from ``reference_grasp.family``) keeps its contact if

  * the fingers reach the handle: at least 60 % as many hand collision spheres lie within 5 mm of the bar's
    box as for the reference grasp, none more than 3 mm deeper into the box than the reference, and nothing of
    the hand away from the bar goes more than 3 mm deeper into the door panel than the reference ("contact");
  * no collider of the hand penetrates the handle: the convex collision hulls (what PhysX collides with) are at
    most 2 mm inside the handle's REAL mesh -- a box would fill the gap between the bar and its posts that the
    fingers go through ("penetration");
  * the hand clears the table and the riser by 10 mm, and is at most 2 mm inside the appliance body outside
    the handle's contact zone ("clearance").

The remaining part of step 2 -- the fingers wrap the bar when closed in simulation -- is ``candidate_check``.
All arrays are in the robot base frame unless named otherwise. Pure numpy / trimesh / scipy.
"""

from __future__ import annotations

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from .geometry import box_dist
from .params import BAR_PEN_SLACK, DOOR_PEN_SLACK, HAND_TABLE_CLEARANCE, PENETRATION_M, TOUCH_DIST, TOUCH_FRACTION


class GraspContact:
    """Contact model of the task hand against the handle and the scene.

    hand_spheres  (N, 4) collision spheres of the hand + adapter in the control link's frame (xyz, r)
    sphere_links  (N,) link name of each sphere
    hull_pts      (M, 3) vertices of every hand link's collision hull in the control link's frame
    hull_links    (M,) link name of each hull vertex
    handle_mesh   trimesh of the handle (base frame)
    handle_dims   the handle box dimensions, ascending (appliance_model: handle_dims)
    T_b_handle    4x4 handle frame in the base frame
    boxes         {"table": (centre, half extents), "riser": ...} in the base frame
    body, part    trimesh of the appliance body / moving part (object frame); T_b_obj places them
    """

    def __init__(self, hand_spheres, sphere_links, hull_pts, hull_links, handle_mesh, handle_dims, T_b_handle, boxes,
                 body, part, T_b_obj):
        self.sp = np.asarray(hand_spheres, float)
        self.sp_link = np.asarray(sphere_links)
        self.hull_pts = np.asarray(hull_pts, float)
        self.hull_link = np.asarray(hull_links)
        self.hmesh = handle_mesh
        d = np.asarray(handle_dims, float)  # ascending: thin, stand-off, length
        self.half = np.array([d[1], d[0], d[2]]) / 2.0  # handle frame: x stand-off, y thin, z along the bar
        self.T_b_handle = np.asarray(T_b_handle, float)
        self.T_handle_b = np.linalg.inv(self.T_b_handle)
        self.boxes = boxes
        self.T_b_obj = np.asarray(T_b_obj, float)
        self.T_obj_b = np.linalg.inv(self.T_b_obj)
        self.body_tree = cKDTree(trimesh.sample.sample_surface_even(body, 20000, seed=0)[0])
        self.part_tree = cKDTree(trimesh.sample.sample_surface_even(part, 20000, seed=0)[0])

    # -- the three measurements ------------------------------------------------------------------------------
    def bar_check(self, T_b_hand):
        """(per-sphere distance to the bar box, > 0 outside; spheres in the base frame (N, 4))."""
        Pb = (T_b_hand[:3, :3] @ self.sp[:, :3].T).T + T_b_hand[:3, 3]
        Ph = (self.T_handle_b @ np.c_[Pb, np.ones(len(Pb))].T).T[:, :3]
        return box_dist(Ph, 0.0, self.half) - self.sp[:, 3], np.c_[Pb, self.sp[:, 3]]

    def hull_penetration(self, T_b_hand) -> np.ndarray:
        """Depth of each hull vertex inside the handle's own triangles (> 0 inside). Signed by the closest
        triangle's outward normal, so open meshes work and the gap between a bar and its posts stays open."""
        Pb = (T_b_hand[:3, :3] @ self.hull_pts.T).T + T_b_hand[:3, 3]
        out = np.full(len(Pb), -1.0)  # far outside unless near the handle
        lo, hi = self.hmesh.bounds[0] - 0.005, self.hmesh.bounds[1] + 0.005
        near = np.all((Pb >= lo) & (Pb <= hi), axis=1)
        if not near.any():
            return out
        if self.hmesh.is_watertight:
            out[near] = trimesh.proximity.signed_distance(self.hmesh, Pb[near])
            return out
        cp, dist, tri = trimesh.proximity.closest_point(self.hmesh, Pb)
        sgn = np.sign(np.einsum("ij,ij->i", Pb - cp, self.hmesh.face_normals[tri]))
        return -sgn * dist

    def scene_clearance(self, Pb):
        """({"table", "riser", "body"}: per-sphere clearance, spheres in the object frame)."""
        c = {nm: box_dist(Pb[:, :3], bc, bh) - Pb[:, 3] for nm, (bc, bh) in self.boxes.items()}
        Po = (self.T_obj_b @ np.c_[Pb[:, :3], np.ones(len(Pb))].T).T[:, :3]
        # unsigned surface distance (deep penetration is caught by the IK's own collision check)
        c["body"] = self.body_tree.query(Po)[0] - Pb[:, 3]
        return c, Po

    def measure(self, cand: dict) -> dict:
        """Fill the measurements of one candidate (``cand["T_b"]``: the hand pose in the base frame)."""
        d, Pb = self.bar_check(cand["T_b"])
        cand["n_touch"], cand["bar_pen_mm"] = int((d < TOUCH_DIST).sum()), float(1e3 * d.min())
        cl, Po = self.scene_clearance(Pb)
        # the handle's contact zone (fingers on the bar, palm on the door next to it) is meant to touch the
        # appliance; clearance to the BODY counts only outside it
        cl["body"] = np.where(d > 0.025, cl["body"], np.inf)
        far = d > 0.010  # not the bar contact
        sdp = -self.part_tree.query(Po[far])[0] if far.any() else np.zeros(0)
        cand["door_pen_mm"] = float(1e3 * (sdp + Pb[far, 3]).max()) if far.any() else -1e3
        cand["clear_mm"] = {k: float(1e3 * v.min()) for k, v in cl.items()}
        cand["clear_min_mm"] = float(min(cand["clear_mm"].values()))
        cand["clear_worst"] = min(cand["clear_mm"], key=cand["clear_mm"].get)
        cl_all = np.min(np.stack(list(cl.values())), 0)
        cand["clear_link"] = str(self.sp_link[int(cl_all.argmin())])
        cand["clear_link_by"] = {k: str(self.sp_link[int(v.argmin())]) for k, v in cl.items()}
        dep = self.hull_penetration(cand["T_b"])
        cand["bar_pen_hull_mm"] = float(1e3 * max(dep.max(), 0.0))
        cand["bar_pen_link"] = str(self.hull_link[int(dep.argmax())])
        return cand

    def reference(self, T_b_ref) -> tuple[int, float, float]:
        """(touching spheres, deepest sphere into the bar box [m], deepest hull vertex into the handle [m]) of
        the reference grasp."""
        d0, _ = self.bar_check(T_b_ref)
        return int((d0 < TOUCH_DIST).sum()), float(d0.min()), float(self.hull_penetration(T_b_ref).max())


def contact_verdicts(cands: list[dict], ref_touch: int, ref_pen_m: float, door_ref_mm: float,
                     hand_table_clearance: float = HAND_TABLE_CLEARANCE, penetration: float = PENETRATION_M) -> None:
    """Set contact_ok / clear_ok / pen_ok on every measured candidate (in place)."""
    for c in cands:
        c["contact_ok"] = (c["n_touch"] >= TOUCH_FRACTION * ref_touch and c["bar_pen_mm"] >= 1e3 * (ref_pen_m - BAR_PEN_SLACK)
                           and c["door_pen_mm"] <= max(door_ref_mm, 0.0) + 1e3 * DOOR_PEN_SLACK)
        tab = min(v for k, v in c["clear_mm"].items() if k in ("table", "riser"))
        body_ok = c["clear_mm"].get("body", 1e9) >= -1e3 * penetration
        c["clear_ok"] = tab >= 1e3 * hand_table_clearance and body_ok
        c["pen_ok"] = c["bar_pen_hull_mm"] <= 1e3 * penetration
