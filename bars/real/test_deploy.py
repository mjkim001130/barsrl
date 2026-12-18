"""Offline checks of the deploy code against the exported training env (no robot needed).

    python -m bars.real.test_deploy --spec policies/microwave [--rig configs/real/rig.json] [--e2e]

 1. policy.pt reproduces the sim's actions on the saved reference observations
 2. ObsBuilder rebuilds the sim's observation from "real" inputs made from the same state (Franka DH forward
    kinematics on the reference joint angles): joint, ee-pose (frames + quaternion sign), grip, goal, action slots
 3. the door task frame: spec (fitted in the sim) vs rig.json door_frame
 4. tactile: template + a synthetic calibration (fit and map)
 5. --e2e: two mock_arm servers + fake_tracker + the runner, one full episode with dummy hands
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

from . import DEFAULT_RIG, REPO_ROOT
from . import franka_kin as K
from . import protocol as P
from . import tactile as T
from .frames import door_R_root
from .obs import ObsBuilder
from .runner import Policy, arm_q, frame_check

OK = []


def check(name, cond, detail=""):
    OK.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}  {detail}", flush=True)


def fake_state(q, dq):
    s = np.zeros(P.STATE_N)
    s[P.MAGIC], s[P.MODE] = P.STATE_MAGIC, P.MODE_HOLD
    s[P.Q:P.Q + 7], s[P.DQ:P.DQ + 7] = q, dq
    s[P.O_T_F:P.O_T_F + 16] = K.flange_pose(q).ravel(order="F")
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", required=True, help="deploy package folder with policy.pt + deploy_spec.json")
    ap.add_argument("--rig", default=str(DEFAULT_RIG))
    ap.add_argument("--e2e", action="store_true", help="also run one full episode against two mock arms + a fake tracker")
    a = ap.parse_args()
    spec = json.load(open(os.path.join(a.spec, "deploy_spec.json")))
    rig = json.load(open(a.rig))
    terms = {t["name"]: t for t in spec["obs"]}
    sl = lambda o, n: np.asarray(o)[terms[n]["offset"]:terms[n]["offset"] + terms[n]["dim"]]  # noqa: E731

    # 1 ---------------------------------------------------------------- policy
    pol = Policy(os.path.join(a.spec, "policy.pt"))
    errs = [np.abs(pol(np.array(r["obs"])) - np.array(r["action"])).max() for r in spec["references"]]
    check("policy.pt == sim actions on the reference observations", max(errs) < 1e-4, f"max |da| {max(errs):.2e} over {len(errs)} refs")

    # 2 ---------------------------------------------------------------- observation rebuild
    for ref in spec["references"]:
        o_sim = np.array(ref["obs"])
        q14 = sl(o_sim, "joint_pos") + np.array(terms["joint_pos"]["default"])
        dq14 = sl(o_sim, "joint_vel") + np.array(terms["joint_vel"]["default"])
        qa = {r: np.zeros(7) for r in ("pull", "support")}
        dqa = {r: np.zeros(7) for r in ("pull", "support")}
        for n, v, w in zip(terms["joint_pos"]["joints"], q14, dq14):
            side, j = n.split("_joint")
            r = "pull" if side == "left" else "support"
            qa[r][int(j) - 1], dqa[r][int(j) - 1] = v, w
        states = {r: fake_state(qa[r], dqa[r]) for r in qa}
        hq = {r: {n: v + d for n, v, d in zip(terms[f"{r}_grip"]["joints"], sl(o_sim, f"{r}_grip"), terms[f"{r}_grip"]["default"])}
              for r in ("pull", "support")}
        goal = float(spec["door_open_sign"] * sl(o_sim, "door_goal")[0])
        drift = sl(o_sim, "object_drift")
        trk = dict(q=float(sl(o_sim, "door_progress")[0]), dp_o=drift[:3].tolist(), dtheta_o=float(drift[3]), v_o=drift[4:].tolist())
        tm = {k: T.TactileMap({"pads": []}, terms[k]) for k in ("pull_tactile", "support_tactile")}
        ob = ObsBuilder(spec, tm)
        o_real, _ = ob.build(states, hq, {}, trk, goal, sl(o_sim, "actions"))
        for n in ("joint_pos", "joint_vel", "ee_pose", "pull_grip", "support_grip", "door_progress", "door_goal",
                  "door_goal_error", "object_drift", "actions"):
            e = np.abs(sl(o_real, n) - sl(o_sim, n)).max()
            tol = 2e-3 if n == "ee_pose" else 1e-4
            check(f"step {ref['step']}: obs '{n}' rebuilt from real-style inputs", e < tol, f"max err {e:.2e}")

    # 3 ---------------------------------------------------------------- task frame
    tf = spec["task_frame"]
    df = rig["appliances"].get(rig.get("appliance", ""), {}).get("door_frame")
    ob = ObsBuilder(spec, {})
    if df is not None and tf["joint"] == df.get("joint", "revolute"):
        e = max(np.abs(ob.R_task_root(x) - door_R_root(df, x)).max() for x in (0.0, 0.3, 0.8, 1.2))
        check("door task frame: sim fit == rig.json door_frame (0..1.2 opening)", e < 1e-3, f"max |dR| {e:.1e}  axis {np.round(tf['axis_root'], 4).tolist()}")
    else:
        print("[info] no comparable rig door_frame for this appliance")
    for line in frame_check(spec, rig):
        print("[info] frame:", line)
    print("[info] training start pose:", {r: np.round(arm_q(spec, r), 4).tolist() for r in ("pull", "support")})

    # 4 ---------------------------------------------------------------- tactile
    with tempfile.TemporaryDirectory() as d:
        tpl = T.template(spec, "pull_tactile", "xhand")
        b = tpl["pads"][1]["body"]
        tpl["pads"][1].update(source="index", mode="vector3", R_sensor_pad=np.eye(3).tolist())
        b2 = tpl["pads"][5]["body"]
        tpl["pads"][5].update(source="idx_l2", mode="normal")
        cp = os.path.join(d, "c.json"); json.dump(tpl, open(cp, "w"))
        rng = np.random.default_rng(0)
        with open(os.path.join(d, "r.csv"), "w", newline="") as f:
            w = csv.writer(f); w.writerow(["pad", "source", "load_N", "sample", "raw"])
            for F in (0.0, 0.49, 0.98, 1.96, 4.9):
                for k in range(50):     # synthetic sensors: 3-axis 120 counts/N + offset; scalar 37 counts/N + 210
                    w.writerow([b, "index", F, k, json.dumps((np.array([5, -3, 40]) + 120 * F * np.array([0, 0, 1]) + rng.normal(0, 2, 3)).tolist())])
                    w.writerow([b2, "idx_l2", F, k, json.dumps([210 + 37 * F + rng.normal(0, 1)])])
        from . import calibrate_tactile as C
        C.cmd_fit(argparse.Namespace(calib=cp, csv=os.path.join(d, "r.csv")))
        m = T.TactileMap.load(cp, spec, "pull_tactile")
        v = m({"index": [5, -3, 40 + 120 * 3.0], "idx_l2": [210 + 37 * 3.0]}).reshape(-1, 4)
        check("tactile fit + map: 3 N on a vector3 pad", abs(v[1, 3] - 3.0) < 0.1, f"{v[1, 3]:.2f} N")
        check("tactile fit + map: 3 N on a normal pad (along the sim normal)", abs(v[5, 3] - 3.0) < 0.1 and
              np.allclose(v[5, :3] / max(v[5, 3], 1e-9), tpl["pads"][5]["axis"], atol=1e-6), f"{v[5, 3]:.2f} N")
        check("tactile: pads without a sensor read 0", np.all(v[[0, 2, 3, 4, 6, 7, 8]] == 0))

    # 5 ---------------------------------------------------------------- end-to-end with mocks
    if a.e2e:
        py = sys.executable
        here = str(REPO_ROOT)   # the subprocesses import bars from here even without an installed package
        # mock arms + fake tracker on the real ports + 1000: never collide with (or command) real servers / the tracker
        OFF = 1000
        rig_t = json.loads(json.dumps(rig))
        for r in ("pull", "support"):
            rig_t["arms"][r]["cmd_port"] += OFF
            rig_t["arms"][r]["state_port"] += OFF
        tr_t = rig_t.setdefault("tracker", {})
        tr_t["port"] = tr_t.get("port", 50120) + OFF
        tr_t["reset_port"] = tr_t.get("reset_port", 50121) + OFF
        # the mock's contact spring has no damping and rings: wider stop limits for the mock run only
        rig_t["safety"].update(f_stop_N=400.0, v_stop_mps=3.0)
        procs = []
        try:
            for r in ("pull", "support"):
                q0 = " ".join(f"{x:.5f}" for x in arm_q(spec, r))
                procs.append(subprocess.Popen([py, "-m", "bars.real.testing.mock_arm", "--name", r, "--cmd-port", str(rig_t["arms"][r]["cmd_port"]),
                                               "--state-port", str(rig_t["arms"][r]["state_port"]), "--q0", q0], cwd=here,
                                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
            g = float(np.mean(spec["goal"]["range"]))
            procs.append(subprocess.Popen([py, "-m", "bars.real.testing.fake_tracker", "--goal", str(g), "--rate", "0.5",
                                           "--port", str(tr_t["port"]), "--reset-port", str(tr_t["reset_port"])], cwd=here,
                                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
            time.sleep(1.5)
            # mock "contact": a stiff spring anchored where each hand is (the real hands touch the handle / cabinet),
            # switched on once the runner has configured the ee frames and tared (the anchor is the ee point)
            import socket
            sk = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            goal_arg = np.degrees(g) if spec["goal"]["unit"] == "rad" else 1000 * g
            with tempfile.TemporaryDirectory() as d:
                rig_path = os.path.join(d, "rig_mock.json"); json.dump(rig_t, open(rig_path, "w"))
                rp = subprocess.Popen([py, "-u", "-m", "bars.real.runner", "--spec", os.path.abspath(a.spec), "--goal", f"{goal_arg:.2f}",
                                       "--mock", "--rig", rig_path,
                                       "--hands", "dummy", "--out", d], cwd=here, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                out = []
                for line in rp.stdout:
                    out.append(line)
                    if "F/T tared" in line:
                        for r in ("pull", "support"):
                            sk.sendto(P.cmd_packet(99, 1, [0.0, 1.0, 0.0, 3000.0, 0.15]), ("127.0.0.1", rig_t["arms"][r]["cmd_port"]))
                rp.wait(timeout=120)
                print("".join(x for x in out if not x.startswith("  "))[-3000:])
                runs = [os.path.join(d, x) for x in os.listdir(d) if os.path.isdir(os.path.join(d, x))]
                summ = json.load(open(os.path.join(runs[0], "summary.json"))) if runs else {}
                z = np.load(os.path.join(runs[0], "log.npz")) if runs else None
            check("e2e mock episode ran to success", summ.get("reason") == "success", str(summ))
            if z is not None:
                st = z["state_pull"]
                modes = st[:, P.MODE]
                nw = spec["warmup_steps"]
                check("e2e: HOLD during the warmup, OSC after", len(modes) > nw + 5 and np.all(modes[:nw] == P.MODE_HOLD) and np.all(modes[nw + 2:] == P.MODE_OSC),
                      f"modes {sorted(set(modes.astype(int).tolist()))}")
                check("e2e: warmup action = grip only", np.allclose(z["act"][:nw, spec['actions'][1]['offset']], 1.0)
                      and np.allclose(np.delete(z["act"][:nw], spec['actions'][1]['offset'], axis=1), 0.0))
                pf = spec["press_floor"]
                check("e2e: press floor applied after the warmup", np.all(z["act"][nw:, pf["index"]] >= pf["value"] - 1e-9))
                ov = z["overrun"]
                check("e2e: loop timing (max overrun < 15 ms)", ov.max() < 0.015,
                      f"{1000 * ov.max():.1f} ms at step {int(np.argmax(np.where(np.arange(len(z['overrun'])) == nw, 0, z['overrun'])))}; re-zero step {1000 * z['overrun'][nw]:.0f} ms")
        finally:
            for p in procs:
                p.terminate()
    print(f"\n{sum(OK)}/{len(OK)} checks passed")
    sys.exit(0 if all(OK) else 1)


if __name__ == "__main__":
    main()
