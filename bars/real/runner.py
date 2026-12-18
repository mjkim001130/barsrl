"""Run a trained BARS policy on the real Franka rig, with the sim-matched controller (bars_arm_server OSC).

    python -m bars.real.runner --spec <deploy dir> --goal 45 \
        [--rig configs/real/rig.json] [--hands dummy|real] [--pull-tactile calib.json] [--support-tactile calib.json] \
        [--dry-run] [--mock] [--move-to-start] [--yes]

One run = one sim episode:
  0. checks: servers + tracker alive, arms at the spec start pose (or --move-to-start), frames rig vs spec
  1. configure both servers from the spec (F_T_ee = the sim OSC body, gains, force axis, force gain, feedback 0)
  2. both arms HOLD, the pull hand at its start shape; wrist F/T TARED (0.5 s mean) -- the sim tares here too
  3. warmup (spec warmup_steps, 25 = 0.83 s): arms held, grip command +1 (distal joints open for the first 10 steps),
     the policy is evaluated but its action ignored, like env.step
  4. tracker re-zeroed (latch shut, hand closed), wait for ready; OSC started with q_null = the start pose
  5. policy at 30 Hz until success / time limit (spec max_episode_steps) / a safety stop; then both arms HOLD
Every step is logged to <--out>/<time>/log.npz (obs, raw + applied actions, states, tracker, timing) + summary.json.
--dry-run: everything except OSC commands (arms stay in HOLD; the policy's commands are only logged).
"""
import argparse
import json
import os
import signal
import sys
import time

import numpy as np

from . import DEFAULT_RIG
from . import hands as H
from . import protocol as P
from .clients import ArmClient, TrackerClient
from .obs import ObsBuilder
from .tactile import TactileMap

ROLES = ("pull", "support")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class Policy:
    def __init__(self, path):
        import torch
        self.torch = torch
        torch.set_num_threads(1)
        self.m = torch.jit.load(path, map_location="cpu").eval()
        self.dim = None

    def warmup(self, dim):
        """the first TorchScript calls compile (~0.1 s): do them before the 30 Hz loop"""
        for _ in range(5):
            self(np.zeros(dim))

    def __call__(self, obs):
        with self.torch.inference_mode():
            return self.m(self.torch.as_tensor(obs, dtype=self.torch.float32)[None])[0].numpy().astype(float)


def config_payload(spec, rig, role, feedback):
    a = next(x for x in spec["actions"] if x["name"] == f"{role}_dx")
    side = "left" if role == "pull" else "right"
    F_T_ee = np.array(spec["frames"][side][f"F_T_{a['body']}"], float)
    ro = rig["arms"][role]["osc"]
    sf = rig["safety"]
    sel = (np.abs(np.asarray(a["force_axes"], float)) > 0.5).astype(float)
    gain = max(a.get("contact_wrench_stiffness") or [0.0])
    est = rig.get("ft_estimator", {})
    return P.config_payload(F_T_ee, a["kp"], ro.get("zeta", 1.0), sel, gain, ro.get("null_kp", 10.0), ro.get("null_zeta", 1.0),
                            ro.get("joint_damping", 5.0), rig["arms"][role]["tau_limit"], sf["f_stop_N"], sf["v_stop_mps"],
                            feedback, sf["watchdog_s"], fb_sign=1.0, est_mode=int(est.get("mode", 1)), obs_hz=float(est.get("cutoff_hz", 5.0)))


def processed(raw12, a):
    raw = np.clip(np.asarray(raw12, float), -1, 1)
    d = np.concatenate([raw[:3] * a["position_scale"], raw[3:6] * a["orientation_scale"]])
    return d, raw[6:12] * a["wrench_scale"]


def grip_targets(g, act, distal_open):
    frac = 1.0 + float(np.clip(g, -1.0, 0.0))
    op, cl = np.array(act["open"]), np.array(act["closed"])
    tgt = op + (cl - op) * frac
    out = dict(zip(act["joints"], tgt))
    if distal_open:
        for n in act["distal"]:
            out[n] = op[act["joints"].index(n)]
    return out


def arm_q(spec, role):
    side = "left" if role == "pull" else "right"
    return np.array([spec["start_joint_pos"][f"{side}_joint{i}"] for i in range(1, 8)])


def frame_check(spec, rig):
    """rig.json vs the training env: report differences (the spec wins)"""
    lines = []
    for role in ROLES:
        side = "left" if role == "pull" else "right"
        a = next(x for x in spec["actions"] if x["name"] == f"{role}_dx")
        Ts = np.array(spec["frames"][side][f"F_T_{a['body']}"])
        Tr = rig["arms"][role].get("F_T_ee")
        if Tr is not None:
            Tr = np.array(Tr)
            ang = np.degrees(np.arccos(np.clip((np.trace(Ts[:3, :3].T @ Tr[:3, :3]) - 1) / 2, -1, 1)))
            dp = 1000 * np.linalg.norm(Ts[:3, 3] - Tr[:3, 3])
            if ang > 1 or dp > 2:
                lines.append(f"[{role}] rig.json F_T_ee differs from the training env by {ang:.0f} deg / {dp:.0f} mm "
                             f"-> the hand must be mounted as in training (spec is used)")
        Tb = np.array(rig["arms"][role]["T_root_base"])
        Ts0 = np.array(spec["frames"][side]["T_root_link0"])
        if np.abs(Tb - Ts0).max() > 0.01:
            lines.append(f"[{role}] rig.json T_root_base differs from the training env's arm base (spec is used)")
        app = rig["appliances"].get(rig.get("appliance", ""), {})
        sq = app.get("start_q", {}).get(role)
        if sq is not None and np.abs(np.array(sq) - arm_q(spec, role)).max() > 0.02:
            lines.append(f"[{role}] rig.json start_q differs from the training start pose by "
                         f"{np.round(np.array(sq) - arm_q(spec, role), 3).tolist()} rad (spec is used)")
    return lines


class StillArm:
    """--no-support: stands in for the support arm without a robot. It reports the training start pose, at rest,
    with zero wrist wrench, forever (what the policy sees of an arm that holds still); commands are acknowledged and
    ignored. Same interface as bars.real.clients.ArmClient as far as the runner uses it."""

    def __init__(self, q):
        from .franka_kin import flange_pose
        self.seq, self.rate, self.connected = 0, 0.0, True
        s = np.zeros(P.STATE_N)
        s[P.MAGIC], s[P.MODE], s[P.FLAGS], s[P.SUCCESS_RATE], s[P.ROBOT_MODE] = P.STATE_MAGIC, P.MODE_HOLD, P.FLAG_CONFIGURED, 1.0, 2
        s[P.Q:P.Q + 7] = q
        s[P.O_T_F:P.O_T_F + 16] = np.asarray(flange_pose(np.asarray(q, float))).reshape(-1, order="F")
        self.state = s

    def _ack(self, *_a, **_k):
        self.seq += 1
        self.state[P.CMD_SEQ] = self.seq

    configure = hold = osc_start = osc = recover = move = _ack

    def close(self):
        pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", required=True, help="deploy package folder with policy.pt + deploy_spec.json (e.g. policies/microwave, "
                    "or the --out of scripts/sim/export_policy.py)")
    ap.add_argument("--rig", default=str(DEFAULT_RIG), help="rig config (ports, gains, safety, hand ports)")
    ap.add_argument("--goal", type=float, required=True, help="opening goal: deg (door) or mm (drawer)")
    ap.add_argument("--hands", default="dummy", choices=["dummy", "real"])
    ap.add_argument("--pull-tactile", default=None, help="tactile calibration JSON for the pull hand (default: all pads 0)")
    ap.add_argument("--support-tactile", default=None, help="tactile calibration JSON for the support hand (default: all pads 0)")
    ap.add_argument("--dry-run", action="store_true", help="no OSC commands: arms hold, actions only logged")
    ap.add_argument("--mock", action="store_true", help="servers / tracker on localhost (mock_arm + fake_tracker)")
    ap.add_argument("--move-to-start", action="store_true", help="joint-move both arms to the training start pose first")
    ap.add_argument("--yes", action="store_true", help="do not ask before moving")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--no-support", action="store_true",
                    help="run without the support (right) arm and hand at all (no Panda server needed)")
    ap.add_argument("--hold-support", action="store_true",
                    help="keep the support (right) arm in HOLD: only the pull arm follows the policy")
    ap.add_argument("--hand-speed", type=float, default=1.5,
                    help="XHand finger speed limit [rad/s] (the grip is waited for before the policy starts)")
    ap.add_argument("--end-hand", default="hook", choices=["hook", "keep"],
                    help="pull hand at the end: back to the start hook (default; next run starts from it) or keep the grip")
    ap.add_argument("--stale-frames", type=int, default=5)
    ap.add_argument("--out", default="runs_deploy", help="log folder; each run writes <out>/<YYYYmmdd_HHMMSS>/")
    a = ap.parse_args()

    spec = json.load(open(os.path.join(a.spec, "deploy_spec.json")))
    rig = json.load(open(a.rig))
    policy = Policy(os.path.join(a.spec, spec.get("policy_file", "policy.pt")))
    policy.warmup(spec["obs_dim"])
    acts = {x["name"]: x for x in spec["actions"]}
    unit = spec["goal"]["unit"]
    goal = np.radians(a.goal) if unit == "rad" else a.goal / 1000.0
    lo, hi = spec["goal"]["range"]
    if not lo - 1e-6 <= goal <= hi + 1e-6:
        sys.exit(f"goal {a.goal} outside the trained range "
                 f"{(np.degrees([lo, hi]) if unit == 'rad' else np.array([lo, hi]) * 1000).round(1).tolist()}")
    dt, n_warm, n_stage = spec["step_dt"], spec["warmup_steps"], spec["warmup_stage_steps"]
    n_max = a.max_steps or spec["max_episode_steps"]
    share = spec.get("ee_contact_share", {})
    feedback = 0                                   # sim: OSC ee body sees no contact -> F_cmd = 1.1 F (open loop)
    if max(share.values() or [0]) > 0.05:
        log(f"WARNING: sim ee contact share {share}: the sim's force loop is partly closed; feedback 0 is an approximation")

    for line in frame_check(spec, rig):
        log("FRAME:", line)

    # ---------------------------------------------------------------- devices
    host = lambda r: "127.0.0.1" if a.mock else (rig["arms"][r].get("ip") or "127.0.0.1")  # noqa: E731
    arms = {r: ArmClient(r, host(r), rig["arms"][r]["cmd_port"], rig["arms"][r]["state_port"])
            for r in ROLES if not (a.no_support and r == "support")}
    if a.no_support:
        arms["support"] = StillArm(arm_q(spec, "support"))
    tr = rig.get("tracker", {})
    tracker = TrackerClient(tr.get("port", 50120), (tr.get("reset_host", "127.0.0.1"), tr.get("reset_port", 50121)))
    hand_terms = {r: next(t for t in spec["obs"] if t["name"] == f"{r}_grip") for r in ROLES}
    start = spec["start_joint_pos"]
    hands = {r: H.make("dummy" if (a.no_support and r == "support") else a.hands, r, hand_terms[r]["joints"], start,
                       a.hand_speed, port=H.port_for(rig, r)) for r in ROLES}
    tmaps = {"pull_tactile": TactileMap.load(a.pull_tactile, spec, "pull_tactile"),
             "support_tactile": TactileMap.load(a.support_tactile, spec, "support_tactile")}
    for k, m in tmaps.items():
        log(f"tactile mapping {k}:")
        for line in m.report():
            print(line)
    ob = ObsBuilder(spec, tmaps)

    stop = {"flag": False}
    signal.signal(signal.SIGINT, lambda *_: stop.update(flag=True))

    def hold_all():
        for r in ROLES:
            arms[r].hold()

    def wait(cond, timeout, what):
        t0 = time.time()
        while not cond():
            if time.time() - t0 > timeout or stop["flag"]:
                hold_all()
                sys.exit(f"timeout / stopped while waiting for {what}")
            time.sleep(0.02)

    wait(lambda: all(arms[r].connected for r in ROLES), 5.0, "both arm servers")
    wait(lambda: tracker.connected, 5.0, "the object tracker")
    log("servers and tracker alive:", {r: f"{arms[r].rate:.0f} Hz" for r in ROLES}, f"tracker {tracker.rate:.0f} Hz")

    # a server in error (reflex / user stop) runs no control loop: it takes no command at all, and its old flags
    # (e.g. MOVE_DONE) stay set. Try one recovery, else stop with what to do.
    for r in ROLES:
        if int(arms[r].state[P.MODE]) == P.MODE_ERROR:
            log(f"[{r}] server in error (robot mode {int(arms[r].state[P.ROBOT_MODE])}): trying recovery")
            arms[r].recover()
            t_e = time.time()
            while time.time() - t_e < 4.0 and int(arms[r].state[P.MODE]) == P.MODE_ERROR:
                time.sleep(0.05)
            if int(arms[r].state[P.MODE]) == P.MODE_ERROR:
                hold_all()
                sys.exit(f"[{r}] still in error: release the stop button (user stop) / clear the error in Desk, then run again")

    # ---------------------------------------------------------------- start pose
    for r in ROLES:
        err = np.abs(arms[r].state[P.Q:P.Q + 7] - arm_q(spec, r)).max()
        if err > 0.03:
            if not a.move_to_start:
                hold_all()
                sys.exit(f"[{r}] {err:.3f} rad from the training start pose; run with --move-to-start")
            if not a.yes and input(f"[{r}] move {err:.2f} rad to the start pose at {rig['safety']['move_max_vel']} rad/s? [y/N] ").lower() != "y":
                sys.exit("not moved")
            arms[r].move(arm_q(spec, r), rig["safety"]["move_max_vel"])
            time.sleep(0.2)
            wait(lambda r=r: int(arms[r].state[P.MODE]) == P.MODE_MOVE, 2.0, f"{r} move start")   # not a stale MOVE_DONE
            wait(lambda r=r: int(arms[r].state[P.FLAGS]) & P.FLAG_MOVE_DONE, 60.0, f"{r} move")
            err = np.abs(arms[r].state[P.Q:P.Q + 7] - arm_q(spec, r)).max()
            if err > 0.03:
                hold_all()
                sys.exit(f"[{r}] move ended {err:.3f} rad from the start pose")
    # The server keeps ONE pending command and takes it at 1 kHz: a second command sent within ~1 ms overwrites the
    # first (2026-11-14: CONFIG then HOLD back to back -> the Panda never got its config and refused OSC). So send each
    # command until its effect is visible in the state, and never two in a row.
    def send_until(r, send, ok, what, tries=20):
        for _ in range(tries):
            send()
            t_s = time.time()
            while time.time() - t_s < 0.05:
                if ok():
                    return
                time.sleep(0.005)
        hold_all()
        sys.exit(f"[{r}] {what} not acknowledged by the server")

    for r in ROLES:
        send_until(r, lambda r=r: arms[r].configure(config_payload(spec, rig, r, feedback)),
                   lambda r=r: int(arms[r].state[P.CMD_SEQ]) == arms[r].seq   # THIS config taken (the flag may be
                   and int(arms[r].state[P.FLAGS]) & P.FLAG_CONFIGURED, "CONFIG")   # left over from an earlier run)
        send_until(r, lambda r=r: arms[r].hold(), lambda r=r: int(arms[r].state[P.MODE]) == P.MODE_HOLD, "HOLD")
    for r in ROLES:
        hands[r].set_targets({n: start.get(n, 0.0) for n in hand_terms[r]["joints"]})
    time.sleep(1.0)
    wait(lambda: all(int(arms[r].state[P.MODE]) == P.MODE_HOLD for r in ROLES), 2.0, "HOLD mode")

    # ---------------------------------------------------------------- tare (sim: first step after reset, hand open)
    samples = {r: [] for r in ROLES}
    for _ in range(15):
        for r in ROLES:
            samples[r].append(ob.wrist_raw({x: arms[x].state for x in ROLES}, r))
        time.sleep(dt)
    ob.set_tare(samples)
    log("F/T tared:", {r: np.round(ob.tare[r], 2).tolist() for r in ROLES})

    # ---------------------------------------------------------------- episode
    out_dir = os.path.join(a.out, time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(out_dir, exist_ok=True)
    L = {k: [] for k in ("t", "obs", "act_raw", "act", "state_pull", "state_support", "tracker_q", "tracker_dp", "overrun")}
    last = np.zeros(spec["action_dim"])
    pf = spec.get("press_floor")
    g_idx = acts["g_pull"]["offset"]
    q_null = {r: arms[r].state[P.Q:P.Q + 7].copy() for r in ROLES}
    # --hold-support: the support arm stays in HOLD (its policy actions are computed and logged but not sent);
    # its observations still come from the real arm. Only the pull arm runs the OSC.
    active = ("pull",) if (a.hold_support or a.no_support) else ROLES
    if a.no_support:
        log("--no-support: no right arm / hand; the policy sees it standing still at the start pose, zero wrench")
    if a.hold_support:
        log("--hold-support: the support (right) arm stays in HOLD; only the pull (left) arm follows the policy")
    stale, at_goal, reason, q_prev = 0, 0, "time limit", 0.0
    trk = {"q": 0.0, "dp_o": [0, 0, 0], "dtheta_o": 0.0, "v_o": [0, 0, 0]}   # sim: zero during the warmup
    t0 = time.perf_counter()
    for k in range(n_max):
        if stop["flag"]:
            reason = "Ctrl+C"
            break
        states = {r: arms[r].state for r in ROLES}
        bad = [r for r in ROLES if int(states[r][P.MODE]) not in
               ((P.MODE_HOLD,) if k <= n_warm or a.dry_run or r not in active else (P.MODE_OSC,))]
        if bad:
            reason = f"{bad[0]}: server mode {P.MODE_NAMES.get(int(states[bad[0]][P.MODE]))}, flags {int(states[bad[0]][P.FLAGS])}"
            break
        if k > n_warm:
            s = tracker.state if tracker.connected else None
            if s is None or not (s.get("ready") and s.get("body_ok", True) and s.get("part_ok", True)):
                stale += 1
                if stale > a.stale_frames:
                    reason = "tracker stale"
                    break
            else:
                stale, trk = 0, s
        hq = {r: hands[r].read_joints() for r in ROLES}
        traw = {r: hands[r].read_tactile_raw() for r in ROLES}
        o, parts = ob.build(states, hq, {"pull": traw["pull"], "support": traw["support"]}, trk, goal, last)
        raw = np.clip(policy(o), -spec["clip_actions"], spec["clip_actions"])
        act = raw.copy()
        if pf is not None:
            act[pf["index"]] = max(act[pf["index"]], pf["value"])
        if k < n_warm:                                            # env.step warmup override
            act = np.zeros_like(act)
            act[g_idx] = 1.0
        hands["pull"].set_targets(grip_targets(act[g_idx], acts["g_pull"], k < n_stage))
        if k == n_warm:                                           # warmup over: zero the tracker, start the OSC
            t_w = time.perf_counter()
            # the real fingers are speed-limited (--hand-speed) and may still be closing: the sim's grip is done by the
            # end of the warmup, so hold the arms until the grip has settled (ramp done + joints still), max 4 s
            hp = hands["pull"]
            if hasattr(hp, "settled"):
                t_g, prev = time.time(), None
                while time.time() - t_g < 4.0:
                    qn = np.array(list(hp.read_joints().values()))
                    if hp.settled() and prev is not None and np.abs(qn - prev).max() < 0.005:
                        break
                    prev = qn
                    time.sleep(0.1)
                log(f"grip settled after {time.time() - t_g:.1f} s extra (hand speed {a.hand_speed} rad/s)")
            tracker.reset()
            # the tracker drops "ready" while it re-zeroes (--zero-frames, 15 = 0.5 s); the last frame from before the
            # reset still says ready, so first see it drop (or 0.3 s pass), then wait for it to come back
            t_r = time.time()
            while time.time() - t_r < 0.3 and tracker.state.get("ready"):
                time.sleep(0.005)
            wait(lambda: tracker.connected and tracker.state.get("ready") and tracker.state.get("body_ok", True)
                 and tracker.state.get("part_ok", True), 3.0, "tracker ready after reset")
            t0 += time.perf_counter() - t_w          # re-base the 30 Hz clock: no burst of catch-up steps after the pause
            trk = tracker.state
            if not a.dry_run:
                for r in active:
                    send_until(r, lambda r=r: arms[r].osc_start(q_null[r]),
                               lambda r=r: int(arms[r].state[P.MODE]) == P.MODE_OSC, "OSC start")
        if k >= n_warm and not a.dry_run:
            prog, dth = float(trk.get("q", 0.0)), float(trk.get("dtheta_o", 0.0))
            for r in active:
                x = acts[f"{r}_dx"]
                d, w = processed(act[x["offset"]:x["offset"] + 12], x)
                arms[r].osc(d, w, ob.R_task_base(r, prog, dth))
        last = act
        # success: at the goal and stopped (sim door_at_goal, without the grasp / margin parts)
        q_now = float(trk.get("q", 0.0))
        # door speed: the tracker's filtered rate when it sends one (alpha-beta qd). The raw frame difference carries
        # the tag jitter (~1 deg/frame = 0.5 rad/s, 5x the 0.1 rad/s tolerance): on 2026-11-14 the door sat at 45 deg
        # for 2 s and never counted as stopped
        vel = float(trk["qd"]) if "qd" in trk else (q_now - q_prev) / dt
        q_prev = q_now
        if k > n_warm and abs(q_now - goal) < spec["goal"]["tolerance"] and abs(vel) < spec["goal"]["vel_tolerance"]:
            at_goal += 1
            if at_goal >= 5:
                reason = "success"
                break
        else:
            at_goal = 0
        if np.linalg.norm(trk.get("dp_o", [0, 0, 0])) > 0.2 or abs(float(trk.get("dtheta_o", 0.0))) > np.radians(25):
            reason = "appliance moved out of bounds"
            break
        L["t"].append(time.perf_counter() - t0); L["obs"].append(o); L["act_raw"].append(raw); L["act"].append(act)
        L["state_pull"].append(states["pull"]); L["state_support"].append(states["support"])
        L["tracker_q"].append(q_now); L["tracker_dp"].append(np.asarray(trk.get("dp_o", [0, 0, 0]), float))
        nxt = t0 + (k + 1) * dt
        L["overrun"].append(max(0.0, time.perf_counter() - nxt))
        time.sleep(max(0.0, nxt - time.perf_counter()))
        if k % 30 == 0:
            log(f"step {k:3d}  q {q_now:+.3f}  goal {goal:.3f}  pull F {np.round(parts['pull_wrist_ft'][:3], 1)}  "
                f"support F {np.round(parts['support_wrist_ft'][:3], 1)}  press cmd {act[pf['index']] * acts['support_dx']['wrench_scale'] if pf else 0:.1f} N")
    hold_all()
    log(f"episode end: {reason} after {len(L['t'])} steps; both arms HOLD")
    if a.end_hand == "hook":
        # leave the pull hand in the training start shape (the hook, not the full grip), so the next run starts from
        # it: otherwise the next run's first command (the start shape) visibly loosens a closed grip before the tare
        hands["pull"].set_targets({n: start.get(n, 0.0) for n in hand_terms["pull"]["joints"]})
        time.sleep(1.0)
        log("pull hand back to the start hook (--end-hand keep to leave it closed)")
    np.savez(os.path.join(out_dir, "log.npz"), **{k: np.array(v) for k, v in L.items()}, reason=reason, goal=goal,
             tare_pull=ob.tare["pull"], tare_support=ob.tare["support"])
    json.dump(dict(spec=os.path.abspath(a.spec), goal=a.goal, unit=unit, reason=reason, steps=len(L["t"]), dry_run=a.dry_run,
                   max_overrun_ms=1000 * max(L["overrun"] or [0])), open(os.path.join(out_dir, "summary.json"), "w"), indent=1)
    log("log:", out_dir)
    return reason


if __name__ == "__main__":
    main()
