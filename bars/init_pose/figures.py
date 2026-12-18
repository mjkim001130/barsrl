"""Heat map of the support region (paper App. D.1.1, steps 1-2; optionally with the step-3 choice overlaid).

Left: top view of the appliance, coloured by the press force of eq. 11 wherever step 1 allows the fingertip
pads to press, with the hand footprint drawn at the chosen pose. Right: side view of the hand (which part
touches, which hangs below the pad plane). With a planner record, the cells the arm cannot realize (eq. 10)
are hatched and the poses it can are marked. matplotlib only (Agg backend).
"""

from __future__ import annotations

import numpy as np

from .geometry import rot2
from .params import GRID_RES, RHO_DESIGN
from .surface_grid import G

RES = GRID_RES


def region_figure(name, d, best, ctx, draw, heights, path, hand, fingers, robot=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    om = ctx["om"]
    X, Y, owner = om["X"], om["Y"], om["owner"]
    mass = d["mass"]
    psi = np.radians(best["finger_yaw_deg"])
    o = np.asarray(best["palm_origin"], float)

    fig = plt.figure(figsize=(15.5, 7.2))
    ax = fig.add_subplot(1, 2, 1)
    ax.pcolormesh(X, Y, np.where(owner == 0, 0.18, np.nan), cmap="Greys", vmin=0, vmax=1, shading="auto")
    ax.pcolormesh(X, Y, np.where(owner == 1, 0.45, np.nan), cmap="Greys", vmin=0, vmax=1, shading="auto")
    # the swept volume, in two shades: the part blocks the hand only where it rises ABOVE the press surface
    zs = float(best["z_surface"])
    blocks = ctx["swing"] & (ctx["swing_top"] > zs)
    passes = ctx["swing"] & ~blocks
    ax.pcolormesh(X, Y, np.where(blocks, 1.0, np.nan), cmap="Reds", vmin=0, vmax=2.4, shading="auto", alpha=0.55, zorder=1.2)
    ax.pcolormesh(X, Y, np.where(passes, 1.0, np.nan), cmap="Blues", vmin=0, vmax=4.0, shading="auto", alpha=0.45, zorder=1.1)
    allowed = np.isfinite(ctx["pmap"])
    # colour scale over the ALLOWED cells only, so the cheaper end of the region is visible
    av = (ctx["pmap"] * mass * G)[allowed]
    lo = float(np.nanmin(av)) if av.size else 0.0
    hi = float(np.nanmax(av)) if av.size else 1.0
    if hi - lo < 1e-6:
        hi = lo + 1.0
    m = np.where(allowed, ctx["pmap"] * mass * G, np.nan)
    im = ax.pcolormesh(X, Y, m, cmap="viridis_r", shading="auto", vmin=lo, vmax=hi, zorder=1.5)
    ax.contour(X, Y, allowed.astype(float), levels=[0.5], colors="k", linewidths=1.4, zorder=5)
    robot_handles = []
    if robot is not None and ctx.get("candidates") is not None:
        # step 3: cells none of whose poses the arm can take are hatched
        A = ctx["candidates"]
        okp = np.asarray([[p_["x"], p_["y"], p_["yaw_deg"]] for p_ in robot.get("reachable_poses", [])], float)
        passed = np.zeros(len(A), bool)
        if len(okp):
            dd = ((A[:, None, 3] - okp[None, :, 0]) ** 2 + (A[:, None, 4] - okp[None, :, 1]) ** 2) < (0.5 * RES) ** 2
            dd &= np.abs(((np.degrees(A[:, None, 2]) - okp[None, :, 2] + 180) % 360) - 180) < 2.5
            passed = dd.any(1)
        from scipy.spatial import cKDTree

        tree = cKDTree(np.c_[X.ravel(), Y.ravel()])
        cell_ok = np.zeros(X.size, bool)
        if passed.any():
            cell_ok[tree.query(A[passed, 6:8])[1]] = True
        cell_ok = cell_ok.reshape(X.shape)
        rej = allowed & ~cell_ok
        ax.contourf(X, Y, rej.astype(float), levels=[0.5, 1.5], colors="none", hatches=["////"], zorder=4.5)
        if passed.any():
            ax.scatter(A[passed, 6], A[passed, 7], s=22, marker="s", facecolors="none", edgecolors="#e74c3c",
                       linewidths=1.2, zorder=5.5)
        robot_handles = [Patch(facecolor="none", hatch="////", edgecolor="k",
                               label="rejected by eq. 10 (IK / joint limit / sigma / torque / clearance)"),
                         Line2D([0], [0], color="#e74c3c", marker="s", mfc="none", ls="", ms=7,
                                label="press points the support arm can take (all rules)")]
    cb = fig.colorbar(im, ax=ax, shrink=0.70, pad=0.02)
    cb.set_label(f"press force needed here [N]\n(allowed region spans {lo:.1f} - {hi:.1f} N)", fontsize=9)
    cb.ax.tick_params(labelsize=8)
    cc, uu = ctx["centre"], ctx["u_side"]
    nn = np.array([-uu[1], uu[0]])
    ax.plot([cc[0] - 0.6 * nn[0], cc[0] + 0.6 * nn[0]], [cc[1] - 0.6 * nn[1], cc[1] + 0.6 * nn[1]], ls=":", color="#8e44ad",
            lw=1.6, zorder=2)
    ax.annotate("task arm side\n(keep out)", cc - 0.17 * uu, color="#8e44ad", fontsize=8, ha="center", va="center")

    order = [("casing", "#d94f00", "palm casing  (hangs BELOW the pads - must be off the edge)"),
             ("thumb", "#b00000", "thumb  (hangs BELOW the pads - must be off the edge)"),
             ("fingers", "#7fb3d5", "finger links  (in the press plane)"),
             ("palm_pad", "#f4d03f", "palm tactile pad  (ABOVE the pad plane - does not touch)"),
             ("finger_pads", "#1e8449", "FINGERTIP PADS  <- these press on the surface")]
    foot = []
    for key, col, _ in order:
        v = draw[key].vertices[:, :2]
        q = np.unique(np.round(v / RES).astype(int), axis=0) * RES  # the plan footprint on the search grid
        pts = rot2(q, psi) + o
        foot.append(pts)
        ax.scatter(pts[:, 0], pts[:, 1], s=14, marker="s", c=col, alpha=0.75, lw=0, zorder=3)
    ax.plot(*np.vstack([ctx["poly"], ctx["poly"][:1]]).T, "k--", lw=1.2, zorder=4)
    ax.plot(*best["press_point"], "*", color="w", mec="k", ms=18, zorder=6)
    ax.plot(ctx["handle"][0], ctx["handle"][1], "s", color="#2e86c1", ms=10, zorder=6)
    dd = ctx["dirn"]
    ax.arrow(ctx["handle"][0], ctx["handle"][1], 0.09 * dd[0], 0.09 * dd[1], head_width=0.018, color="#2e86c1", zorder=6)
    seen = allowed | ctx["swing"] | (owner >= 0)
    fp = np.vstack(foot)
    xs = np.r_[X[seen], fp[:, 0], ctx["handle"][0]]
    ys = np.r_[Y[seen], fp[:, 1], ctx["handle"][1]]
    cx, cy = 0.5 * (xs.min() + xs.max()), 0.5 * (ys.min() + ys.max())
    h = 0.5 * max(xs.max() - xs.min(), ys.max() - ys.min()) + 0.06
    ax.set_xlim(cx - h, cx + h)
    ax.set_ylim(cy - h, cy + h)
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(f"{name}: where the fingertips may press (top view)\n"
                 "colour = press force needed there; only the cells step 1 allows are coloured", fontsize=10)
    ax.legend(handles=[Patch(facecolor=c, alpha=0.55, label=lab) for _, c, lab in order]
              + [Patch(facecolor="#e6553d", alpha=0.55, label="door/drawer sweeps ABOVE the press surface - keep out"),
                 Patch(facecolor="#5a9bd5", alpha=0.45, label="door/drawer sweeps BELOW it - the hand may sit over this"),
                 Patch(facecolor="0.9", label="appliance top face (grey = body, darker = the moving part)"),
                 Line2D([0], [0], color="k", lw=1.4, label="boundary of the allowed region"),
                 Line2D([0], [0], color="k", lw=1.2, ls="--", label="appliance footprint"),
                 Line2D([0], [0], color="#2e86c1", marker="s", ls="", ms=7, label="handle, with the direction it is pulled")]
              + robot_handles, loc="upper center", bbox_to_anchor=(0.5, -0.11), fontsize=8, frameon=False)

    # side view: heights, so it is obvious what touches
    ax2 = fig.add_subplot(1, 2, 2)
    ax2.axhline(0, color="k", lw=2)
    ax2.fill_between([-0.33, 0.0], -0.1, 0, color="0.85")
    ax2.text(-0.16, -0.035, "appliance top face", ha="center", fontsize=9)
    ax2.text(0.09, -0.035, "free air\n(off the edge)", ha="center", fontsize=9, color="#a04000")
    ax2.axvline(0.0, color="#a04000", lw=2, ls="--")
    ax2.text(0.002, 0.075, "EDGE", color="#a04000", fontsize=9, rotation=90, va="top")
    for k, (key, col, lab) in enumerate(order):
        v = draw[key].vertices
        ax2.scatter(-v[:, 0], v[:, 2], s=2, c=col, alpha=0.6)
        ax2.annotate(lab.split("  (")[0], (float(np.median(-v[:, 0])), float(v[:, 2].min())), textcoords="offset points",
                     xytext=(0, -16 - 11 * (k % 3)), ha="center", fontsize=8, color=col, weight="bold",
                     arrowprops=dict(arrowstyle="-", color=col, lw=0.7))
    ax2.set_xlabel("distance measured back from the fingertips  [m]")
    ax2.set_ylabel("height above the pressing plane  [m]")
    ax2.set_title("side view: only the fingertip pads reach the surface\n"
                  "(thumb and casing hang below it, so they must be past the edge)")
    ax2.grid(alpha=0.3)
    ax2.set_ylim(-0.07, 0.09)

    f = best["required_press_ratio"]
    txt = (f"{name} | rho = {RHO_DESIGN}, mu = {d['mu']}, mass = {mass:.2f} kg\n"
           f"press force needed: {f:.2f} mg = {f * mass * G:.1f} N  ->  {f * mass * G / len(fingers):.1f} N per finger "
           f"(passive limit {hand['finger_passive_limit_N']:.0f} N), {f * mass * G / hand['n_pads']:.1f} N per tactile pad "
           f"(range {hand['pad_range_N'][0]:.0f}-{hand['pad_range_N'][1]:.0f} N)\n"
           f"palm origin ({o[0]:+.3f}, {o[1]:+.3f}) m, fingers at yaw {best['finger_yaw_deg']:.0f} deg, "
           f"{best['n_poses']} feasible poses")
    if robot is not None and robot.get("torque"):
        tl, tr = robot["torque"].get("left") or {}, robot["torque"].get("right") or {}
        txt += (f"\nROBOT  task arm REAL {100 * max(tl.get('real_ratio', [np.nan])):.0f}% (<=85) | "
                f"support SIM {100 * tr.get('sim_ratio_max', np.nan):.0f}% (<=90), real {100 * tr.get('real_ratio_max', np.nan):.0f}% | "
                f"\n       limit {tl.get('limit_margin_deg', np.nan):.0f}/{tr.get('limit_margin_deg', np.nan):.0f} deg | "
                f"sigma {tl.get('sigma_min') or np.nan:.3f}/{tr.get('sigma_min', np.nan):.3f} | "
                f"arm clear {tl.get('arm_clear_mm') or np.nan:.0f}/{tr.get('arm_clearance_mm', np.nan):.0f} mm | "
                f"grasp rot {tl.get('rot_deg', 0):+.0f} deg slide {1e3 * tl.get('slide_m', 0):+.0f} mm"
                + ("" if tl.get("all_filters", True) else "  [task hand: NOT all rules met]"))
    fig.text(0.01, 0.985, txt, fontsize=10, family="monospace", va="top")
    fig.tight_layout(rect=(0, 0.1, 1, 0.87))
    fig.savefig(path, dpi=140)
    plt.close(fig)


def chosen_best(record: dict, best: dict, ctx: dict) -> dict:
    """The region's ``best`` replaced by the pose a planner record chose (the figure then shows the pose the
    robot uses, not the region optimum). The marker is the fingertip centroid, looked up among the candidates."""
    c = record["object_frame"]
    A = ctx.get("candidates")
    pp, fsel = c["palm"][:2], None
    if A is not None:
        k = np.argmin((A[:, 3] - c["palm"][0]) ** 2 + (A[:, 4] - c["palm"][1]) ** 2
                      + 0.01 * (np.degrees(A[:, 2]) - c["finger_yaw_deg"]) ** 2)
        pp, fsel = [float(A[k, 6]), float(A[k, 7])], float(A[k, 0])
    return dict(best, palm_origin=c["palm"][:2], z_surface=c["z_surface"], finger_yaw_deg=c["finger_yaw_deg"],
                press_point=pp, required_press_ratio=fsel or best["required_press_ratio"])
