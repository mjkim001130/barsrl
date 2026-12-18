"""Fit hand+adapter mass, centre of mass (flange frame) and joint-torque offsets from a tool_id_log CSV.

    tau_J - g_arm(q) = Y(q) @ [m, m*cx, m*cy, m*cz] + b          (stacked over all static poses)

tau_J  : measured joint torques, averaged while holding still
g_arm  : libfranka model gravity with the load forced to ZERO (logged by tool_id_log), so the Desk end-effector
         setting does not matter for the fit
Y(q)   : franka_kin.load_regressor (DH kinematics; checked against the logged libfranka flange pose)
b      : one constant offset per joint torque sensor

usage:  python -m bars.real.tool_id.fit_load log_fr3.csv --robot fr3 --scale-kg 1.12 [--free-mass] [--no-offsets] [-o load_fr3.json]

With --scale-kg the final mass is the scale weight (more accurate); the torque-fitted mass is a cross-check.
"""
import argparse
import csv
import json

import numpy as np

from ..franka_kin import flange_pose, load_regressor

HAND_R, HAND_L = 0.045, 0.18  # only for a rough inertia guess (cylinder); static data cannot identify inertia


def read_log(path):
    rows = list(csv.DictReader(open(path)))
    get = lambda r, k, n: np.array([float(r[f"{k}{i}"]) for i in range(n)])  # noqa: E731
    return dict(
        q=np.array([get(r, "q", 7) for r in rows]),
        tau=np.array([get(r, "tau_J", 7) for r in rows]),
        g0=np.array([get(r, "g0_", 7) for r in rows]),
        tau_std=np.array([get(r, "tau_J_std", 7) for r in rows]),
        flange=np.array([get(r, "O_T_F", 16).reshape(4, 4, order="F") for r in rows]),  # libfranka is column-major
    )


def fit(q, tau, g0, offsets=True, mass=None):
    """mass=None: identify m too. mass=<kg>: m fixed (e.g. to the scale weight), only m*c and offsets fitted."""
    Y = np.vstack([load_regressor(qi) for qi in q])
    y = (tau - g0).reshape(-1)
    if mass is not None:
        y = y - Y[:, 0] * mass
        Y = Y[:, 1:]
    A = np.hstack([Y, np.tile(np.eye(7), (len(q), 1))]) if offsets else Y
    scale = np.abs(A).max(0)
    scale[scale == 0] = 1.0
    sol, *_ = np.linalg.lstsq(A / scale, y, rcond=None)
    theta = sol / scale
    resid = (y - A @ theta).reshape(len(q), 7)
    if mass is not None:
        theta = np.concatenate([[mass], theta])
    m = theta[0]
    return dict(mass=m, com=theta[1:4] / m, offsets=theta[4:] if offsets else np.zeros(7),
                resid=resid, cond=float(np.linalg.cond(A / scale)))


def report(log, offsets=True, scale_kg=None, robot="?", use_scale_mass=True):
    """If a scale weight is given, the FINAL answer uses it as the mass (a scale is more accurate than the
    joint-torque fit) and fits only the CoM; the free-mass fit is still printed as a cross-check."""
    free = fit(log["q"], log["tau"], log["g0"], offsets)
    out = fit(log["q"], log["tau"], log["g0"], offsets, mass=scale_kg) if (scale_kg and use_scale_mass) else free
    n = len(log["q"])
    # kinematics cross-check: our DH flange vs the libfranka flange pose that was logged
    fk_err = max(np.linalg.norm(flange_pose(q)[:3, 3] - F[:3, 3]) for q, F in zip(log["q"], log["flange"]))
    # leave-one-pose-out: how much does the answer move?
    fixed = scale_kg if (scale_kg and use_scale_mass) else None
    loo = [fit(np.delete(log["q"], i, 0), np.delete(log["tau"], i, 0), np.delete(log["g0"], i, 0), offsets, fixed)
           for i in range(n)] if n > 5 else []
    m, c = out["mass"], out["com"]
    pose_rms = np.sqrt((out["resid"] ** 2).mean(1))
    print(f"robot {robot}: {n} poses, condition number {out['cond']:.1f}, DH-vs-libfranka flange error {fk_err*1e3:.2f} mm")
    mf = free["mass"]
    print(f"  mass from torques {mf:.3f} kg" + (f"   (scale {scale_kg:.3f} kg, diff {mf-scale_kg:+.3f} kg = {100*(mf-scale_kg)/scale_kg:+.1f} %)" if scale_kg else ""))
    if fixed:
        print(f"  -> using the scale weight {m:.3f} kg as the mass; CoM fitted with it")
        if abs(mf - scale_kg) > max(0.06, 0.08 * scale_kg):
            print("  WARNING torque mass and scale disagree a lot: cable hanging on the hand? wrong Desk/arm model? retake")
    print(f"  CoM in flange frame  x {c[0]*1e3:+.1f}  y {c[1]*1e3:+.1f}  z {c[2]*1e3:+.1f} mm")
    if loo:
        lm = np.array([o["mass"] for o in loo]); lc = np.array([o["com"] for o in loo])
        print(f"  leave-one-out spread: mass +-{(lm.max()-lm.min())/2*1e3:.0f} g, CoM +-{np.abs(lc - c).max()*1e3:.1f} mm")
    res_loo = float(np.abs(lc - c).max()) if loo else None
    print("  joint offsets [Nm]", np.round(out["offsets"], 3))
    print("  residual RMS per pose [Nm]", np.round(pose_rms, 3))
    bad = np.where(pose_rms > 3 * np.median(pose_rms))[0]
    if len(bad):
        print("  WARNING poses with large residual (touching something? cable pulling?):", bad.tolist())
    if m <= 0:
        print("  WARNING negative mass: sign or column order of the log is wrong")
    if fk_err > 2e-3:
        print("  WARNING DH and libfranka flange disagree: check the q columns / column-major O_T_F")
    Ixx = m * (3 * HAND_R**2 + HAND_L**2) / 12
    Izz = m * HAND_R**2 / 2
    inertia = [Ixx, 0, 0, 0, Ixx, 0, 0, 0, Izz]
    res = dict(
        robot=robot, n_poses=n, mass_kg=round(m, 4), mass_source="scale" if fixed else "joint torques",
        mass_from_torques_kg=round(mf, 4), com_leave_one_out_mm=round(res_loo * 1e3, 1) if loo else None, com_flange_m=[round(v, 5) for v in c],
        com_flange_mm=[round(v * 1e3, 1) for v in c], scale_kg=scale_kg,
        joint_offsets_Nm=[round(v, 4) for v in out["offsets"]], residual_rms_per_pose_Nm=[round(v, 4) for v in pose_rms],
        condition_number=round(out["cond"], 1), dh_vs_libfranka_flange_mm=round(fk_err * 1e3, 2),
        inertia_rough_kgm2=[round(v, 6) for v in inertia],
        inertia_note="NOT identified (static poses). Cylinder guess r=4.5 cm, l=18 cm about the CoM; fine for slow motion.",
        setLoad=f"robot.setLoad({m:.4f}, {{{{{c[0]:.5f}, {c[1]:.5f}, {c[2]:.5f}}}}}, "
                f"{{{{{', '.join(f'{v:.6f}' for v in inertia)}}}}});",
        desk="Settings > End-Effector: mass_kg, centre of mass = com_flange_m (flange -> CoM, metres), inertia_rough_kgm2",
    )
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", help="CSV written by cpp tool_id_log")
    ap.add_argument("--robot", default="?", help="fr3 or panda (label only; kinematics are identical)")
    ap.add_argument("--scale-kg", type=float, default=None, help="hand+adapter weight from a kitchen scale")
    ap.add_argument("--no-offsets", action="store_true")
    ap.add_argument("--free-mass", action="store_true", help="use the torque-fitted mass even if --scale-kg is given")
    ap.add_argument("-o", "--out", default=None)
    a = ap.parse_args()
    res = report(read_log(a.log), offsets=not a.no_offsets, scale_kg=a.scale_kg, robot=a.robot,
                 use_scale_mass=not a.free_mass)
    out = a.out or a.log.rsplit(".", 1)[0] + "_load.json"
    json.dump(res, open(out, "w"), indent=2)
    print("wrote", out)
    print(res["setLoad"])


if __name__ == "__main__":
    main()
