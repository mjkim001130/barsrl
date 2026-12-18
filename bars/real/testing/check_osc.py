"""Does the real-robot OSC give the same joint torques as the sim's?

Random cases (Jacobian, mass matrix, poses, task frame, commands) go through
  1. Isaac Lab's own OperationalSpaceController with the BARS settings (the reference; + the actuator damping),
  2. cpp/osc.hpp (via the osc_test binary),
  3. osc_ref.py (numpy, used by the mock robot).
Needs the Isaac Lab python env only for (1) and runs on the CPU (no simulator is started). Without Isaac Lab,
(1) is skipped and only C++ vs numpy is compared.

    python -m bars.real.testing.check_osc --osc-test cpp/build_test/osc_test [--isaaclab-src <IsaacLab>/source/isaaclab/isaaclab]
"""
import argparse
import os
import subprocess
import sys

import numpy as np

from . import osc_ref


def rand_rot(rng):
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def make_case(rng, feedback):
    J = rng.normal(size=(6, 7))
    A = rng.normal(size=(7, 7))
    M = A @ A.T + 0.5 * np.eye(7)
    c = dict(J=J, M=M, q=rng.normal(size=7), dq=0.3 * rng.normal(size=7), p=rng.normal(size=3) * 0.3,
             R=rand_rot(rng), R_task=rand_rot(rng), q_null=rng.normal(size=7), f_meas=rng.normal(size=3) * 10)
    c["p_cmd"] = c["p"] + 0.005 * rng.normal(size=3)
    c["R_cmd"] = osc_ref.axis_angle_to_R(0.02 * rng.normal(size=3)) @ c["R"]
    c["delta"] = np.concatenate([0.01 * rng.uniform(-1, 1, 3), 0.03 * rng.uniform(-1, 1, 3)])
    axis = rng.integers(0, 3)
    sel = np.zeros(6)
    sel[axis] = 1.0
    c["force_sel"] = sel
    c["wrench"] = np.concatenate([rng.uniform(-40, 40, 3), rng.uniform(-2, 2, 3)])
    c["P"] = dict(osc_ref.DEFAULT, force_sel=sel, kp=np.array([rng.choice([300.0, 500.0])] * 3 + [80.0] * 3), feedback=feedback)
    return c


def _import_isaac_osc(root):
    """Load Isaac Lab's OSC modules without running isaaclab/__init__ (which needs the simulator)."""
    import importlib
    import os
    import types
    for name, sub in (("isaaclab", ""), ("isaaclab.utils", "utils"), ("isaaclab.controllers", "controllers")):
        if name not in sys.modules:
            m = types.ModuleType(name)
            m.__path__ = [os.path.join(root, sub)]
            sys.modules[name] = m
    cc = importlib.import_module("isaaclab.utils.configclass")
    sys.modules["isaaclab.utils"].configclass = cc.configclass
    osc_mod = importlib.import_module("isaaclab.controllers.operational_space")
    cfg_mod = importlib.import_module("isaaclab.controllers.operational_space_cfg")
    return osc_mod.OperationalSpaceController, cfg_mod.OperationalSpaceControllerCfg


def default_isaaclab_src():
    """the isaaclab python package folder inside an Isaac Lab checkout ($ISAACLAB_PATH), or None"""
    root = os.environ.get("ISAACLAB_PATH")
    return os.path.join(root, "source", "isaaclab", "isaaclab") if root else None


def isaac_tau(cases, isaaclab_src=None):
    import torch
    try:
        from isaaclab.controllers.operational_space import OperationalSpaceController
        from isaaclab.controllers.operational_space_cfg import OperationalSpaceControllerCfg
    except ImportError:
        if not isaaclab_src or not os.path.isdir(isaaclab_src):
            raise ImportError("isaaclab is not importable and no Isaac Lab source folder was given "
                              "(--isaaclab-src or $ISAACLAB_PATH)")
        OperationalSpaceController, OperationalSpaceControllerCfg = _import_isaac_osc(isaaclab_src)

    out = []
    for c in cases:
        P = c["P"]
        fs = tuple(int(v) for v in P["force_sel"])
        cfg = OperationalSpaceControllerCfg(
            target_types=["pose_rel", "wrench_abs"], motion_control_axes_task=tuple(1 - v for v in fs),
            contact_wrench_control_axes_task=fs, contact_wrench_stiffness_task=[P["force_gain"] * a for a in fs],
            impedance_mode="fixed", inertial_dynamics_decoupling=True, partial_inertial_dynamics_decoupling=True,
            gravity_compensation=False, motion_stiffness_task=tuple(P["kp"]), motion_damping_ratio_task=P["zeta"],
            nullspace_control="position", nullspace_stiffness=P["null_kp"], nullspace_damping_ratio=P["null_zeta"])
        osc = OperationalSpaceController(cfg, num_envs=1, device="cpu")
        T = lambda a: torch.tensor(np.asarray(a), dtype=torch.float64).unsqueeze(0)  # noqa: E731
        osc._task_space_target_task = osc._task_space_target_task.double()
        for name in ("_motion_p_gains_task", "_motion_d_gains_task", "_motion_p_gains_b", "_motion_d_gains_b",
                     "_contact_wrench_p_gains_task", "_contact_wrench_p_gains_b", "_selection_matrix_motion_task",
                     "_selection_matrix_force_task", "_selection_matrix_motion_b", "_selection_matrix_force_b",
                     "_os_mass_matrix_b", "_ee_contact_wrench_b", "_nullspace_p_gain", "_nullspace_d_gain"):
            setattr(osc, name, getattr(osc, name).double())
        pose_cmd = torch.cat([T(c["p_cmd"]), T(osc_ref.R_to_quat(c["R_cmd"]))], -1)
        task = torch.cat([T(np.zeros(3) + 0.123), T(osc_ref.R_to_quat(c["R_task"]))], -1)
        osc.set_command(torch.cat([T(c["delta"]), T(c["wrench"])], -1), current_ee_pose_b=pose_cmd, current_task_frame_pose_b=task)
        pose = torch.cat([T(c["p"]), T(osc_ref.R_to_quat(c["R"]))], -1)
        f = c["f_meas"] if P["feedback"] else np.zeros(3)
        tau = osc.compute(jacobian_b=T(c["J"]), current_ee_pose_b=pose, current_ee_vel_b=T(c["J"] @ c["dq"]),
                          current_ee_force_b=T(f), mass_matrix=T(c["M"]), current_joint_pos=T(c["q"]),
                          current_joint_vel=T(c["dq"]), nullspace_joint_pos_target=T(c["q_null"]))
        out.append(tau[0].numpy() - P["joint_damping"] * c["dq"])  # + the sim actuator damping
    return np.array(out)


def ref_tau(cases):
    out = []
    for c in cases:
        t = osc_ref.set_command(c["p_cmd"], c["R_cmd"], c["R_task"], c["delta"], c["wrench"], c["q_null"])
        out.append(osc_ref.compute(c["P"], t, c["J"], c["M"], c["q"], c["dq"], c["p"], c["R"], c["f_meas"])[0])
    return np.array(out)


def cpp_tau(cases, exe):
    lines = []
    for c in cases:
        P = c["P"]
        vals = [c["J"].ravel(), c["M"].ravel(), c["q"], c["dq"], c["p"], c["R"].ravel(), c["p_cmd"], c["R_cmd"].ravel(),
                c["R_task"].ravel(), c["delta"], c["wrench"], c["q_null"], c["f_meas"], P["kp"], [P["zeta"]],
                P["force_sel"], [P["force_gain"]], [P["null_kp"]], [P["null_zeta"]], [P["joint_damping"]], [P["feedback"]]]
        lines.append(" ".join(f"{x:.17g}" for x in np.concatenate([np.ravel(v) for v in vals])))
    r = subprocess.run([exe], input="\n".join(lines) + "\n", capture_output=True, text=True, check=True)
    return np.array([[float(x) for x in ln.split()] for ln in r.stdout.strip().splitlines()])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--osc-test", default=None, help="path to the osc_test binary (skip the C++ check if omitted)")
    ap.add_argument("--isaaclab-src", default=default_isaaclab_src(),
                    help="<IsaacLab>/source/isaaclab/isaaclab, used when isaaclab itself is not importable "
                         "(default: from $ISAACLAB_PATH)")
    ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    cases = [make_case(rng, feedback=i % 2) for i in range(a.n)]
    ref = ref_tau(cases)
    scale = np.abs(ref).max(axis=1, keepdims=True) + 1e-9
    try:
        isa = isaac_tau(cases, a.isaaclab_src)
        d = np.abs(isa - ref) / scale
        print(f"numpy vs Isaac Lab : worst relative difference {d.max():.2e} over {a.n} cases")
    except ImportError as e:
        print("Isaac Lab not importable here, skipped:", e)
        isa = None
    if a.osc_test:
        cp = cpp_tau(cases, a.osc_test)
        d = np.abs(cp - ref) / scale
        print(f"C++     vs numpy   : worst relative difference {d.max():.2e}")
        if isa is not None:
            print(f"C++     vs Isaac   : worst relative difference {(np.abs(cp - isa) / scale).max():.2e}")
    ok = True
    if isa is not None and (np.abs(isa - ref) / scale).max() > 1e-6:
        ok = False
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
