"""The appliance's top surface on a grid, and the base quantities of eq. 11 (paper App. D.1.1).

    object_height_map   top surface seen from above: height, |n_z| (slope) and owner (body / moving part / air)
    footprint           base footprint polygon, its centroid and r_c, the mean base-contact radius of eq. 11
    shift, disc_offsets grid shifts used to test a hand footprint at every cell at once

Frames and units: the appliance (object) frame, metres, z up.
"""

from __future__ import annotations

import numpy as np
import trimesh
from matplotlib.path import Path as MplPath
from scipy.spatial import ConvexHull

G = 9.81


def object_height_map(body: trimesh.Trimesh, part: trimesh.Trimesh, res: float, pad: float = 0.12) -> dict:
    """Top surface seen from above: height Z, |normal_z| NZ, owner (0 body, 1 moving part, -1 empty)."""
    both = trimesh.util.concatenate([body, part])
    n_body = len(body.faces)
    lo, hi = both.bounds
    X, Y = np.meshgrid(np.arange(lo[0] - pad, hi[0] + pad, res), np.arange(lo[1] - pad, hi[1] + pad, res), indexing="ij")
    origins = np.stack([X.ravel(), Y.ravel(), np.full(X.size, hi[2] + 0.1)], 1)
    loc, ray, tri = both.ray.intersects_location(origins, np.tile([0.0, 0.0, -1.0], (X.size, 1)), multiple_hits=False)
    Z = np.full(X.size, np.nan)
    NZ = np.zeros(X.size)
    owner = np.full(X.size, -1)
    Z[ray] = loc[:, 2]
    NZ[ray] = np.abs(both.face_normals[tri][:, 2])
    owner[ray] = (tri >= n_body).astype(int)
    s = X.shape
    return dict(X=X, Y=Y, Z=Z.reshape(s), NZ=NZ.reshape(s), owner=owner.reshape(s))


def footprint(body: trimesh.Trimesh):
    """(base polygon, its centroid, r_c, z of the base): r_c is the mean distance of the base footprint from its
    centroid under uniform base pressure, the radius of the friction limit surface in eq. 11."""
    v = body.vertices
    pts = v[v[:, 2] <= v[:, 2].min() + 0.005][:, :2]
    if len(pts) < 3:
        pts = v[:, :2]
    poly = pts[ConvexHull(pts).vertices]
    lo, hi = poly.min(0), poly.max(0)
    g = np.stack(np.meshgrid(np.linspace(lo[0], hi[0], 150), np.linspace(lo[1], hi[1], 150)), -1).reshape(-1, 2)
    inside = g[MplPath(poly).contains_points(g)]
    cen = inside.mean(0)
    r_c = float(np.linalg.norm(inside - cen, axis=1).mean())
    return poly, cen, r_c, float(v[:, 2].min())


def shift(a: np.ndarray, di: int, dj: int, fill) -> np.ndarray:
    """``out[i, j] = a[i + di, j + dj]`` (``fill`` outside the grid)."""
    out = np.full_like(a, fill)
    H, W = a.shape
    i0, i1 = max(0, -di), min(H, H - di)
    j0, j1 = max(0, -dj), min(W, W - dj)
    out[i0:i1, j0:j1] = a[i0 + di:i1 + di, j0 + dj:j1 + dj]
    return out


def disc_offsets(radius: float, res: float) -> list[tuple[int, int]]:
    """Grid offsets within ``radius`` of the origin."""
    r = int(np.ceil(radius / res))
    return [(i, j) for i in range(-r, r + 1) for j in range(-r, r + 1) if (i * i + j * j) * res * res <= radius ** 2]
