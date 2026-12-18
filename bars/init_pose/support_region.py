"""Support-hand rule, steps 1 and 2 (paper App. D.1.1): where on the top surface the support hand may press, and
how hard it has to press there.

Exhaustive search over (x, y, yaw) of the hand on a 5 mm x 5 deg grid of the top surface.

Step 1, contact. A pose passes if
  * the four fingertip pads plus a d_min border lie on top surface of the BODY, slope < 15 deg, all heights
    within 5 mm, and at least d_min (in plan) from the moving part's top face;
  * the thumb and the palm casing (everything that hangs below the pad plane) are over free air, grown by the
    overhang margin, and clear of the volume swept by the moving part wherever that volume rises up to them;
  * the casing and thumb stay on the support arm's side of the appliance's centre line (the arms do not cross);
  * every pad cell is at least 100 mm (3-D) from the handle, the task hand's place;
  * the pads are within a coarse reach bound of the support arm's shoulder (a prefilter; IK decides).

Step 2, ranking (eq. 11). The task hand pulls with rho_max times the appliance's own slip resistance. With
f = F_n / (m g) the press as a fraction of the weight, the appliance neither slides nor twists if

    ( max(0, rho mu - mu_p f) / (mu (1 + f)) )^2 * (1 + (e / r_c)^2) <= 1,   e(c, f) = (s_g + f s_c) / (1 + f),

where mu is the base friction, mu_p the palm friction (it carries mu_p f of the pull directly), s_g and s_c
the sideways offsets of the centre of mass and of the press point c from the pull line, and r_c the mean
base-contact radius. f* is the smallest f on [0, 6] (steps of 0.002) that satisfies it; the press force is
f* m g. Step 3 (selection with the arm) is in ``planner.py``.

Every pose that passes step 1 is a row of the output (``candidates.rows``: x, y, z of the top face, yaw,
press force, distance from the press centroid to the handle), in the appliance frame.
"""

from __future__ import annotations

import numpy as np
from matplotlib.path import Path as MplPath
from scipy.spatial import ConvexHull

from . import surface_grid as sg
from .appliance_model import opening
from .geometry import object_to_world, rot2
from .params import (ARM_SIDE_SLACK, FLAT_TOL, GRID_RES, HANDLE_CLEARANCE, MAX_TILT_DEG, MU_PALM, OVERHANG_MARGIN,
                     PAD_MARGIN, PART_MARGIN, PRESS_RATIO_MAX, PRESS_RATIO_STEP, RHO_DESIGN, SWEEP_STEPS, TIE_PRESS_RATIO,
                     YAW_STEP_DEG)

RES = GRID_RES


def offs(cells: np.ndarray, psi: float) -> list[tuple[int, int]]:
    """Grid offsets of hand cells turned by ``psi``."""
    return sorted({(int(round(x / RES)), int(round(y / RES))) for x, y in rot2(cells, psi)})


def offs_depth(cells: np.ndarray, depth: dict, psi: float):
    """``offs`` with, per turned cell, how far the hand hangs below the pad plane there."""
    out = {}
    for (x0, y0), (x, y) in zip(cells, rot2(cells, psi)):
        k = (int(round(x / RES)), int(round(y / RES)))
        zl = depth.get((int(round(x0 / RES)), int(round(y0 / RES))), 0.0)
        out[k] = min(out.get(k, 0.0), zl)
    return sorted(out.items())


def required_press_ratio(s_c, s_g: float, r_c: float, mu: float, mu_palm: float = MU_PALM, rho: float = RHO_DESIGN):
    """Eq. 11: smallest f = F_n / (m g) per press point (np.inf if none on [0, 6])."""
    s_c = np.atleast_1d(np.asarray(s_c, float))
    f = np.arange(0.0, PRESS_RATIO_MAX + 1e-9, PRESS_RATIO_STEP)
    N = 1.0 + f
    e = (s_g + f[None, :] * s_c[:, None]) / N[None, :]
    demand = np.maximum(0.0, rho * mu - mu_palm * f)
    ok = (demand[None, :] / (mu * N)[None, :]) ** 2 * (1.0 + (e / r_c) ** 2) <= 1.0
    return np.where(ok.any(1), f[ok.argmax(1)], np.inf)


def search(d: dict, press: np.ndarray, low: np.ndarray, low_depth: dict | None = None, mu_palm: float = MU_PALM,
           rho: float = RHO_DESIGN, pad_margin: float = PAD_MARGIN, part_margin: float = PART_MARGIN,
           task_clearance: float = HANDLE_CLEARANCE, flat_tol: float = FLAT_TOL, max_tilt_deg: float = MAX_TILT_DEG,
           psi_step_deg: float = YAW_STEP_DEG, side_clearance: float = OVERHANG_MARGIN,
           arm_side_slack: float = ARM_SIDE_SLACK):
    """Steps 1 and 2 for one appliance ``d`` (from ``appliance_model.load``) and the hand cells of
    ``hand_model.cell_groups``. Returns (best pose of the region or None, context dict for the figure/output)."""
    body, part, mu = d["body"], d["part"], d["mu"]
    om = sg.object_height_map(body, part, RES, pad=0.35)
    X, Y, Z, NZ, owner = om["X"], om["Y"], om["Z"], om["NZ"], om["owner"]
    handle = np.asarray(d["handle"], float)
    poly, _, r_c, _ = sg.footprint(body)
    com = body.center_mass if body.is_watertight else body.vertices.mean(0)

    travel, dirn, at = opening(d)
    dp = np.array([-dirn[1], dirn[0]])  # sideways, perpendicular to the pull line
    s_g = float((com[:2] - handle[:2]) @ dp)
    print(f"   opens by {'%+.0f deg' % travel if d['jtype'] == 'revolute' else '%+.3f m' % travel}"
          f"; the handle sets off along ({dirn[0]:+.2f}, {dirn[1]:+.2f})")

    # coarse reach bound around the support arm's shoulder (prefilter only)
    sh, reach = d.get("support_shoulder"), d.get("support_reach")
    near_part = np.zeros(X.shape, bool)
    for di, dj in sg.disc_offsets(part_margin, RES):
        near_part |= sg.shift(owner == 1, di, dj, False)
    top_ok = (owner == 0) & (NZ >= np.cos(np.deg2rad(max_tilt_deg))) & ~near_part
    if sh is not None and reach:
        sh = np.asarray(sh, float)
        with np.errstate(invalid="ignore"):
            top_ok &= ((X - sh[0]) ** 2 + (Y - sh[1]) ** 2 + (Z - sh[2]) ** 2) <= reach ** 2
        print(f"   reach bound ({reach:.2f} m from the shoulder): {int(top_ok.sum())} top-face cells left")
    Zs = np.where(top_ok, Z, np.nan)

    # Where the moving part sweeps once it opens, and how high it reaches there: the part is actually MOVED
    # through its range and the plan-view hulls are unioned (no per-joint formula, which would assume an axis).
    swing = np.zeros(X.shape, bool)
    swing_top = np.full(X.shape, -np.inf)
    Vp = np.asarray(part.vertices, float)
    for u_ in np.linspace(0.0, 1.0, SWEEP_STEPS):
        W = at(travel * u_, Vp)
        hull = W[ConvexHull(W[:, :2]).vertices][:, :2] if len(W) > 2 else W[:, :2]
        inside = MplPath(hull).contains_points(np.stack([X.ravel(), Y.ravel()], 1)).reshape(X.shape)
        swing |= inside
        np.maximum.at(swing_top, np.nonzero(inside), W[:, 2].max())
    swing_top[~swing] = -np.inf
    print(f"   swept {'door' if d['jtype'] == 'revolute' else 'drawer'}: {int(swing.sum())} cells, "
          f"reaching up to z = {swing_top[swing].max():+.3f}" if swing.any() else "   nothing sweeps")

    free_air = owner == -1
    free = free_air & ~swing  # plan-view version, for the figure only
    low_depth = low_depth or {}

    # The support arm (right) and the task arm (left) approach from opposite sides. What could collide with the
    # task arm is the end the forearm attaches to (casing + thumb), so the centre-line rule applies to the low
    # cells; the fingertips may reach across (how far is reported).
    sb = np.asarray(d["support_arm_base"], float)
    pb = np.asarray(d["pull_arm_base"], float)
    u_side = sb - pb
    u_side = u_side / max(np.linalg.norm(u_side), 1e-9)
    centre = poly.mean(0)
    side_ok = ((np.stack([X, Y], -1) - centre) @ u_side) >= -arm_side_slack

    def need(s_c):
        return required_press_ratio(s_c, s_g, r_c, mu, mu_palm, rho)

    # what the press would be anywhere on the top face, ignoring every other rule (drawn faintly in the figure)
    field = np.full(X.shape, np.nan)
    on_top = np.isfinite(Zs)
    if on_top.any():
        ii0, jj0 = np.nonzero(on_top)
        field[ii0, jj0] = need((np.stack([X[ii0, jj0], Y[ii0, jj0]], 1) - handle[:2]) @ dp)

    rows, fmap = [], np.full(X.shape, np.inf)
    pmap = np.full(X.shape, np.inf)  # same, indexed by the press point
    for psi in np.deg2rad(np.arange(0.0, 360.0, psi_step_deg)):
        p_off, l_off = offs(press, psi), offs(low, psi)
        l_off_d = offs_depth(low, low_depth, psi)
        if not p_off:
            continue
        # pads + border on flat top surface (heights within flat_tol of a reference pad cell)
        a0 = p_off[len(p_off) // 2]
        Zref = sg.shift(Zs, a0[0], a0[1], np.nan)
        valid = np.isfinite(Zref)
        for di, dj in sorted({(i + a, j + b) for (i, j) in p_off for (a, b) in sg.disc_offsets(pad_margin, RES)}):
            valid &= np.abs(sg.shift(Zs, di, dj, np.nan) - Zref) <= flat_tol
            if not valid.any():
                break
        if not valid.any():
            continue
        # the overhang over free air; the swept volume counts only where it reaches up to the overhang
        grown = {}
        for (i, j), zl in l_off_d:
            for (a, b) in sg.disc_offsets(side_clearance, RES):
                k = (i + a, j + b)
                grown[k] = min(grown.get(k, 0.0), zl)
        for (di, dj), zl in sorted(grown.items()):
            valid &= sg.shift(free_air, di, dj, False)
            with np.errstate(invalid="ignore"):
                reaches = sg.shift(swing_top, di, dj, -np.inf) > Zref + zl
            valid &= ~reaches
            if not valid.any():
                break
        if not valid.any():
            continue
        for di, dj in l_off:  # the arm-side end stays on the support arm's side
            valid &= sg.shift(side_ok, di, dj, False)
            if not valid.any():
                break
        if not valid.any():
            continue
        # every pad cell >= task_clearance from the handle; press point = centroid of the pad cells
        cx = np.zeros_like(X)
        cy = np.zeros_like(X)
        for di, dj in p_off:
            px, py = X + di * RES, Y + dj * RES
            valid &= np.sqrt((px - handle[0]) ** 2 + (py - handle[1]) ** 2 + (Zref - handle[2]) ** 2) >= task_clearance
            cx += px
            cy += py
        if not valid.any():
            continue
        ii, jj = np.nonzero(valid)
        C = np.stack([cx[ii, jj], cy[ii, jj]], 1) / len(p_off)
        f = need((C - handle[:2]) @ dp)
        fmap[ii, jj] = np.minimum(fmap[ii, jj], f)
        ci = np.clip(np.round((C[:, 0] - X[0, 0]) / RES).astype(int), 0, X.shape[0] - 1)
        cj = np.clip(np.round((C[:, 1] - Y[0, 0]) / RES).astype(int), 0, X.shape[1] - 1)
        np.minimum.at(pmap, (ci, cj), f)
        rows.append(np.column_stack([f, np.linalg.norm(C - handle[:2], axis=1), np.full(len(ii), psi),
                                     X[ii, jj], Y[ii, jj], Zref[ii, jj], C]))
    ctx = dict(om=om, poly=poly, dirn=dirn, fmap=fmap, pmap=pmap, field=field, free=free, swing=swing,
               swing_top=swing_top, r_c=r_c, com=com, handle=handle, z_top=None, u_side=u_side, centre=centre)
    if not rows:
        return None, ctx
    A = np.vstack(rows)
    A = A[np.isfinite(A[:, 0])]
    if not len(A):
        return None, ctx
    ctx["candidates"] = A  # [f, |C - handle|, psi, x, y, z_surf, Cx, Cy] for EVERY pose that passes step 1
    A = A[A[:, 0] <= A[:, 0].min() + TIE_PRESS_RATIO]
    A = A[A[:, 1] <= A[:, 1].min() + RES]
    r = A[0]
    ctx["z_top"] = float(r[5])
    tip = rot2(press, float(r[2])) + np.array([float(r[3]), float(r[4])])
    cross = float(max(0.0, -((tip - centre) @ u_side).min()))
    ctx["fingertip_cross_m"] = cross
    return dict(palm_origin=[float(r[3]), float(r[4])], z_surface=float(r[5]), fingertip_cross_centreline_mm=cross * 1000,
                finger_yaw_deg=float(np.degrees(r[2])), press_point=[float(r[6]), float(r[7])],
                required_press_ratio=float(r[0]), n_poses=int(np.isfinite(fmap).sum())), ctx


def region_entry(d: dict, best: dict, ctx: dict, heights: dict) -> dict:
    """The JSON entry of one appliance (input of the planner): the region optimum, the opening motion, the
    region for figures, and every pose that passed step 1 (``candidates``)."""
    N = best["required_press_ratio"] * d["mass"] * sg.G
    dip = heights["_dip"][0]
    w = object_to_world([*best["palm_origin"], best["z_surface"] + dip], d["spawn"], d["spawn_yaw_deg"])
    X, Y = ctx["om"]["X"], ctx["om"]["Y"]
    A = ctx["candidates"]
    return dict(
        feasible=True, task=d["task"], newton=N, per_finger_N=N / 4, per_pad_N=N / 12, n_poses=best["n_poses"],
        fingertip_cross_centreline_mm=best.get("fingertip_cross_centreline_mm", 0.0),
        object_frame=dict(palm_origin=best["palm_origin"], z_surface=best["z_surface"],
                          z_palm_origin=best["z_surface"] + dip, lift_mm=dip * 1000, finger_yaw_deg=best["finger_yaw_deg"]),
        world=dict(palm=w.tolist(), finger_yaw_deg=(best["finger_yaw_deg"] + d["spawn_yaw_deg"]) % 360),
        placement=dict(d["placement"]),
        spawn=dict(pos=list(d["spawn"]), yaw_deg=d["spawn_yaw_deg"]),
        # the opening motion, so a later stage can follow the handle without re-reading the USD
        joint=dict(type=d["jtype"], axis=list(d["axis"]), hinge=list(d["hinge"]), limits=list(d["limits"]),
                   handle=list(d["handle"]), handle_bar_centre=d["handle_bar_centre"], handle_bar_axis=d["handle_bar_axis"]),
        region=dict(press_xy=np.stack([X[np.isfinite(ctx["pmap"])], Y[np.isfinite(ctx["pmap"])]], 1).tolist(),
                    press_N=(ctx["pmap"][np.isfinite(ctx["pmap"])] * d["mass"] * sg.G).tolist(),
                    palm_xy=np.stack([X[np.isfinite(ctx["fmap"])], Y[np.isfinite(ctx["fmap"])]], 1).tolist()),
        # every pose that passed step 1, for the planner (step 3). Columns: palm x, palm y, z of the top face,
        # finger yaw [deg], press force [N] (step 2), distance from the press centroid to the handle [m]
        candidates=dict(columns=["x", "y", "z_surface", "yaw_deg", "press_N", "handle_dist"],
                        rows=np.column_stack([A[:, 3], A[:, 4], A[:, 5], np.degrees(A[:, 2]), A[:, 0] * d["mass"] * sg.G,
                                              A[:, 1]]).round(6).tolist()),
    )


def run(scenario, names, hand_usd: str | None = None, placements: dict | None = None, arm_side_slack: float = ARM_SIDE_SLACK,
        pad_margin: float = PAD_MARGIN, psi_step_deg: float = YAW_STEP_DEG):
    """Steps 1-2 for several appliances. Returns ({name: entry}, {name: (d, best, ctx)}, (draw, heights))."""
    from . import appliance_model
    from .hand_model import cell_groups, hand_parts

    H = scenario.robot["support_hand"]
    fingers = tuple(H["fingers"])
    per = hand_parts(hand_usd or scenario.asset(H["usd"]))
    press, low, draw, heights, low_depth = cell_groups(per, fingers)
    print(f"press cells (4 fingertip pads): {len(press)}   low cells (below the plane): {len(low)}")
    for k, (lo, hi) in heights.items():
        print(f"   {k:14s} z {lo * 1000:+7.1f} .. {hi * 1000:+7.1f} mm")
    out, keep = {}, {}
    for name in names:
        d = appliance_model.load(scenario, name, (placements or {}).get(name))
        best, ctx = search(d, press, low, low_depth, mu_palm=H["mu_palm"], pad_margin=pad_margin,
                           psi_step_deg=psi_step_deg, arm_side_slack=arm_side_slack)
        if best is None:
            print(f"{name:10s} no feasible placement")
            out[name] = dict(feasible=False, task=d["task"], placement=dict(d["placement"]))
            continue
        out[name] = region_entry(d, best, ctx, heights)
        keep[name] = (d, best, ctx)
        e = out[name]
        w = e["world"]["palm"]
        print(f"{name:10s} {e['newton']:5.1f} N  ({e['per_finger_N']:4.1f} N/finger, {e['per_pad_N']:4.1f} N/pad)  "
              f"yaw {best['finger_yaw_deg']:3.0f}deg  {best['n_poses']:4d} poses  {len(e['candidates']['rows'])} candidates  "
              f"world ({w[0]:+.3f}, {w[1]:+.3f}, {w[2]:+.3f})  "
              f"tips cross centreline {best.get('fingertip_cross_centreline_mm', 0.0):.0f} mm")
    return out, keep, (draw, heights, fingers)
