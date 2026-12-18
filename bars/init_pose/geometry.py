"""Small geometry helpers shared by the initial-pose modules (no paper equation of its own).

Homogeneous transforms, quaternion conversions, the appliance spawn transform, USD prim -> trimesh, and the
greedy sphere cover used for the collision spheres of the hands and the arm links. ``pxr`` is imported only
inside the functions that read USD, so this module imports without Isaac Sim.
"""

from __future__ import annotations

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation


# -- transforms ---------------------------------------------------------------------------------------------
def trans(v) -> np.ndarray:
    t = np.eye(4)
    t[:3, 3] = v
    return t


def rz(deg: float) -> np.ndarray:
    """4x4 rotation about +z by ``deg`` degrees."""
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    t = np.eye(4)
    t[:2, :2] = [[c, -s], [s, c]]
    return t


def mat_to_wxyz(R: np.ndarray) -> np.ndarray:
    q = Rotation.from_matrix(R).as_quat()  # xyzw
    return np.array([q[3], q[0], q[1], q[2]])


def pose_matrix(pos, quat_wxyz) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(np.roll(np.asarray(quat_wxyz, float), -1)).as_matrix()
    T[:3, 3] = np.asarray(pos, float)
    return T


def rot2(a: np.ndarray, psi: float) -> np.ndarray:
    """Rows of ``a`` (N, 2) turned by ``psi`` (rad) about +z."""
    c, s = np.cos(psi), np.sin(psi)
    return a @ np.array([[c, s], [-s, c]])


def world_to_object(p_world, spawn, yaw_deg) -> np.ndarray:
    """Inverse of the env spawn transform: p_obj = Rz(-yaw) (p_world - spawn)."""
    c, s = np.cos(np.radians(-yaw_deg)), np.sin(np.radians(-yaw_deg))
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return R @ (np.asarray(p_world, float) - np.asarray(spawn, float))


def object_to_world(p_obj, spawn, yaw_deg) -> np.ndarray:
    c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return R @ np.asarray(p_obj, float) + np.asarray(spawn, float)


def box_dist(p, c, h) -> np.ndarray:
    """Distance from points ``p`` to an axis-aligned box (centre ``c``, half extents ``h``); 0 inside."""
    return np.linalg.norm(np.maximum(np.abs(p - c) - h, 0.0), axis=-1)


# -- USD ------------------------------------------------------------------------------------------------------
def open_stage(path):
    from pxr import Usd

    return Usd.Stage.Open(str(path), load=Usd.Stage.LoadAll)


def world_matrix(xform_cache, prim) -> np.ndarray:
    """4x4 local-to-world of a prim (column-vector convention)."""
    return np.array(xform_cache.GetLocalToWorldTransform(prim), dtype=float).T


def prims_by_name(stage) -> dict:
    from pxr import Usd

    return {p.GetName(): p for p in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies())}


def prim_mesh(prim, xform_cache):
    """Trimesh of one geometry prim in stage coordinates, or None (Mesh, Cube, Sphere, Cylinder, Capsule)."""
    from pxr import UsdGeom

    t = prim.GetTypeName()
    M = world_matrix(xform_cache, prim)
    if t == "Mesh":
        g = UsdGeom.Mesh(prim)
        pts = g.GetPointsAttr().Get()
        if pts is None:
            return None
        pts = np.asarray(pts, float)
        counts = np.asarray(g.GetFaceVertexCountsAttr().Get(), int)
        idx = np.asarray(g.GetFaceVertexIndicesAttr().Get(), int)
        faces, o = [], 0
        for c in counts:
            for k in range(1, c - 1):  # fan-triangulate
                faces.append([idx[o], idx[o + k], idx[o + k + 1]])
            o += c
        m = trimesh.Trimesh(pts, np.asarray(faces, int), process=False)
    elif t == "Cube":
        s = UsdGeom.Cube(prim).GetSizeAttr().Get() or 2.0
        m = trimesh.creation.box(extents=(s, s, s))
    elif t == "Sphere":
        m = trimesh.creation.icosphere(radius=UsdGeom.Sphere(prim).GetRadiusAttr().Get() or 1.0)
    elif t == "Cylinder":
        c = UsdGeom.Cylinder(prim)
        m = trimesh.creation.cylinder(radius=c.GetRadiusAttr().Get() or 1.0, height=c.GetHeightAttr().Get() or 2.0)
    elif t == "Capsule":
        c = UsdGeom.Capsule(prim)
        m = trimesh.creation.capsule(radius=c.GetRadiusAttr().Get() or 1.0, height=c.GetHeightAttr().Get() or 2.0)
    else:
        return None
    m.apply_transform(M)
    return m


# -- sphere covers ----------------------------------------------------------------------------------------------
def cover_spheres(hull: trimesh.Trimesh, tol: float = 0.004, max_n: int = 32, n_surface: int = 2000,
                  pitch_div: float = 4.0) -> list[dict]:
    """Greedy set cover of a convex hull's surface by interior spheres.

    Candidates sit on an interior grid (pitch = smallest extent / ``pitch_div``) with radius = depth; they are
    taken largest-gain first until 99 % of the surface samples lie within ``tol`` of a sphere. Radii are grown
    by ``tol``, so the spheres overshoot the hull by at most that. The arm links use the defaults; the support
    hand of ``hand_model.json`` uses ``max_n=6, n_surface=600, pitch_div=3``.
    """
    surface = np.concatenate([hull.vertices, trimesh.sample.sample_surface_even(hull, n_surface, seed=0)[0]])
    pitch = max(hull.extents.min() / pitch_div, 0.003)
    axes = [np.arange(lo + pitch / 2, hi, pitch) for lo, hi in zip(*hull.bounds)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    depth = trimesh.proximity.signed_distance(hull, grid)  # > 0 inside
    centres, radii = grid[depth > 0], depth[depth > 0]
    if not len(centres):  # thinner than the grid: one sphere at the centroid
        centres, radii = hull.bounds.mean(0)[None], np.array([float(hull.extents.min()) / 2])
    reach = np.linalg.norm(surface[:, None] - centres[None], axis=-1) <= (radii + tol)[None]
    covered, chosen = np.zeros(len(surface), bool), []
    while covered.mean() < 0.99 and len(chosen) < max_n:
        best = int((reach & ~covered[:, None]).sum(0).argmax())
        chosen.append(best)
        covered |= reach[:, best]
    return [{"center": centres[i].tolist(), "radius": float(radii[i] + tol)} for i in chosen]
