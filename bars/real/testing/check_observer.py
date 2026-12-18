"""Checks of the momentum observer.
(1) physics: a two-link arm (analytic M, C, g) simulated with a known external torque; r must follow a first-order
    low-pass of it, at the real rate (1 kHz) and at the simulator rate (120 Hz).
(2) the C++ class gives the same numbers as the Python class (needs the mom_test binary from cpp/, built with
    cmake -S cpp -B cpp/build_test -DONLY_TEST=ON && cmake --build cpp/build_test).
    python -m bars.real.testing.check_observer [--mom-test cpp/build_test/mom_test]
"""
import argparse
import os
import subprocess
import sys

import numpy as np

from .. import REPO_ROOT
from .momentum_observer import MomentumObserver, wrench_from_torque


def two_link(q, dq, m1=3.0, m2=2.0, l1=0.4, l2=0.35, grav=9.81):
    c2, s2 = np.cos(q[1]), np.sin(q[1])
    a, b, d = (m1 / 3 + m2) * l1 ** 2 + m2 * l2 ** 2 / 3, m2 * l1 * l2 / 2, m2 * l2 ** 2 / 3
    M = np.array([[a + 2 * b * c2, d + b * c2], [d + b * c2, d]])
    h = b * s2
    C = np.array([[-h * dq[1], -h * (dq[0] + dq[1])], [h * dq[0], 0.0]])
    g = grav * np.array([(m1 / 2 + m2) * l1 * np.cos(q[0]) + m2 * l2 / 2 * np.cos(q[0] + q[1]), m2 * l2 / 2 * np.cos(q[0] + q[1])])
    return M, C, g


def physics(rate, cutoff=5.0, T=3.0, sub=20):
    """PD-held arm, external torque: step at 0.5 s, sine after 1.5 s. Plant integrated `sub` times finer than the observer."""
    dt, h = 1.0 / rate, 1.0 / rate / sub
    q, dq = np.array([0.3, 0.8]), np.zeros(2)
    qd = q.copy()
    ob = MomentumObserver(2, cutoff)
    K = 2 * np.pi * cutoff
    ref, err, peak = np.zeros(2), 0.0, 0.0
    ext = lambda t: np.array([4.0, -2.0]) * (t > 0.5) + np.array([1.5, 1.0]) * np.sin(2 * np.pi * 1.0 * t) * (t > 1.5)  # noqa: E731
    for k in range(int(T * rate)):
        t = k * dt
        M, C, g = two_link(q, dq)
        tau = 60.0 * (qd + 0.3 * np.sin(2 * t) - q) - 6.0 * dq + g       # moving target: velocity-dependent terms matter
        r = ob.update(M, dq, tau, C @ dq, g, dt)
        if k > 0 and not (0.5 <= t <= 0.5 + 4 * dt):   # skip the samples right at the step: one-sample lag is inherent
            err, peak = max(err, np.abs(r - ref).max()), max(peak, np.abs(ref).max())
        for _ in range(sub):                                             # zero-order hold on tau, as in both systems
            Mi, Ci, gi = two_link(q, dq)
            te = ext(t)
            ddq = np.linalg.solve(Mi, tau + te - Ci @ dq - gi)
            dq = dq + ddq * h
            q = q + dq * h
            ref = ref + K * h * (te - ref)                               # the ideal first-order low-pass of tau_ext
            t += h
    return err, peak


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mom-test", default=str(REPO_ROOT / "cpp" / "build_test" / "mom_test"),
                    help="path to the mom_test binary (the C++ comparison is skipped if it does not exist)")
    a = ap.parse_args()
    ok = True
    for rate in (1000, 120):
        err, peak = physics(rate)
        good = err < 0.05 * peak
        ok &= good
        print(f"[{'PASS' if good else 'FAIL'}] two-link arm at {rate} Hz: largest difference from the ideal low-pass of tau_ext (outside 4 samples at the step) "
              f"{err:.3f} Nm (signal up to {peak:.2f} Nm)")
    J = np.random.default_rng(0).normal(size=(6, 7))
    F = np.array([10.0, -5.0, 30.0, 1.0, 2.0, -1.0])
    e = np.abs(wrench_from_torque(J, J.T @ F, damping=1e-6) - F).max()
    ok &= e < 1e-6
    print(f"[{'PASS' if e < 1e-6 else 'FAIL'}] wrench from joint torque (7 joints, known wrench): error {e:.1e}")
    exe = a.mom_test
    if os.path.exists(exe):
        rng = np.random.default_rng(1)
        ob, rows, ref = MomentumObserver(7, 5.0), [], []
        A0, A1 = rng.normal(size=(7, 7)), rng.normal(size=(7, 7))
        for k in range(400):
            A = A0 + 0.3 * np.sin(0.01 * k) * A1
            M = A @ A.T + 2 * np.eye(7)
            dq, tau, c, g = (rng.normal(size=7) for _ in range(4))
            dt = 0.001 if k % 7 else 0.002          # libfranka sometimes reports 2 ms
            ref.append(ob.update(M, dq, tau, c, g, dt).copy())
            rows.append(" ".join(f"{v:.17g}" for v in [dt, *M.ravel(), *dq, *tau, *c, *g]))
        out = subprocess.run([exe, "5.0"], input="\n".join(rows) + "\n", capture_output=True, text=True).stdout
        got = np.array([[float(v) for v in ln.split()] for ln in out.strip().splitlines()])
        e = np.abs(got - np.array(ref)).max()
        ok &= e < 1e-8
        print(f"[{'PASS' if e < 1e-8 else 'FAIL'}] C++ observer vs Python observer, 400 steps: largest difference {e:.1e}")
    else:
        print(f"[SKIP] C++ comparison: no {exe}; build it first (cmake -S cpp -B cpp/build_test -DONLY_TEST=ON && "
              "cmake --build cpp/build_test) or pass --mom-test")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
