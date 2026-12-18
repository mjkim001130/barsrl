"""Self-test of fit_load.py without a robot.

Synthetic tool_id_log CSVs are made from a KNOWN load by an independent route (gravity torque = dV/dq of the
load's potential energy, by finite differences of the DH forward kinematics), plus torque-sensor offsets,
sensor noise and a pose-dependent arm-model error (assumed: offsets +-0.5 Nm, noise 0.03 Nm after averaging,
arm-model error 0.15 Nm per joint per pose -- a guess, the real value shows up as the fit residual).
  1) noise-free data must come back exactly (sign/frame check of the regressor)
  2) Monte Carlo accuracy under the assumed errors is printed; PASS if 95 % of CoM errors < 10 mm

    python -m bars.real.tool_id.selftest [<scratch folder for the synthetic CSVs, default: a temporary folder>]
"""
import csv
import os
import sys
import tempfile

import numpy as np

from ..franka_kin import G, flange_pose
from .fit_load import fit, read_log, report

POSES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "poses.txt")

HDR = ([f"q{i}" for i in range(7)] + [f"tau_J{i}" for i in range(7)] + [f"tau_J_std{i}" for i in range(7)]
       + [f"g0_{i}" for i in range(7)] + [f"O_T_F{i}" for i in range(16)])


def tau_load_fd(q, m, c, h=1e-6):
    def V(qq):
        F = flange_pose(qq)
        return m * G * (F[:3, :3] @ c + F[:3, 3])[2]
    return np.array([(V(q + h * e) - V(q - h * e)) / (2 * h) for e in np.eye(7)])


def make_log(path, m, c, seed, offset_nm=0.5, noise_nm=0.03, model_err_nm=0.15):
    rng = np.random.default_rng(seed)
    poses = np.loadtxt(POSES)
    offsets = rng.uniform(-offset_nm, offset_nm, 7)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(HDR)
        for q in poses:
            g0 = rng.uniform(-20, 20, 7)  # arm gravity: any value, it is subtracted again
            tau = g0 + tau_load_fd(q, m, np.array(c)) + offsets + rng.normal(0, noise_nm, 7) + rng.normal(0, model_err_nm, 7)
            w.writerow(list(q) + list(tau) + [noise_nm] * 7 + list(g0) + list(flange_pose(q).reshape(-1, order="F")))
    return offsets


def monte_carlo(m, c, runs, tmp):
    """accuracy to expect on the robot, under the assumed noise (see make_log defaults)"""
    p = f"{tmp}/mc.csv"
    em, ec_free, ec_fixed = [], [], []
    for s in range(runs):
        make_log(p, m, c, seed=1000 + s)
        L = read_log(p)
        a = fit(L["q"], L["tau"], L["g0"])
        b = fit(L["q"], L["tau"], L["g0"], mass=m + np.random.default_rng(s).normal(0, 0.005))  # scale +-5 g
        em.append(abs(a["mass"] - m))
        ec_free.append(np.abs(a["com"] - c).max())
        ec_fixed.append(np.abs(b["com"] - c).max())
    p95 = lambda v: np.percentile(v, 95) * 1e3  # noqa: E731
    print(f"  Monte Carlo {runs} runs, 95 % of runs within: mass {p95(em):.0f} g | CoM free-mass {p95(ec_free):.1f} mm,"
          f" CoM with scale mass {p95(ec_fixed):.1f} mm")
    return p95(ec_fixed)


def main():
    if len(sys.argv) > 1:
        run(sys.argv[1])
    else:
        with tempfile.TemporaryDirectory() as tmp:
            run(tmp)


def run(tmp):
    # 1) exactness: noise-free data must be recovered to numerical precision (checks the regressor's sign/frames
    #    against an independent finite-difference gravity torque)
    p = f"{tmp}/exact.csv"
    make_log(p, 0.8, (0.0, -0.055, 0.04), seed=0, noise_nm=0.0, model_err_nm=0.0)
    L = read_log(p)
    e = fit(L["q"], L["tau"], L["g0"])
    exact = abs(e["mass"] - 0.8) < 1e-6 and np.abs(e["com"] - (0.0, -0.055, 0.04)).max() < 1e-6
    print("exactness (noise-free) :", "PASS" if exact else "FAIL", e["mass"], e["com"])
    ok = exact
    cases = {  # rough guesses of the two real tools
        "fr3+XHand(adapter coaxial)": (1.15, (0.004, -0.003, 0.090)),
        "panda+Inspire(bracket, off-axis)": (0.80, (0.0, -0.055, 0.040)),
    }
    for k, (name, (m, c)) in enumerate(cases.items()):
        path = f"{tmp}/selftest_{k}.csv"
        make_log(path, m, c, seed=k)
        print(f"\n=== {name}: true mass {m} kg, CoM {np.array(c)*1e3} mm  (one example run, scale weight = truth)")
        res = report(read_log(path), scale_kg=m, robot=name)
        print(f"  -> error of this run: CoM {np.max(np.abs(np.array(res['com_flange_m']) - c))*1e3:.1f} mm")
        ok &= monte_carlo(m, np.array(c), 200, tmp) < 10.0
    print("\nSELFTEST", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
