"""Put the rig in the training start state, WITHOUT running the policy.

    python -m bars.real.go_start --spec <deploy dir> [--rig configs/real/rig.json] [--pull-only] [--yes]

1. both arm servers: recover if in error (user stop / reflex)
2. each arm, one at a time, joint-moves to the training start pose at rig safety.move_max_vel (asks first)
3. Inspire fully open (the sim's support hand), XHand to the start hook (proximal 99 deg, distal open)
4. holds the hands there until Enter (place / check the appliance), then exits. The arms stay in HOLD.
Then run the policy with bars.real.runner (without --move-to-start).
"""
import argparse
import json
import os
import sys
import time

import numpy as np

from . import DEFAULT_RIG
from . import hands as H
from . import protocol as P
from .clients import ArmClient


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", required=True, help="deploy package folder with deploy_spec.json (e.g. policies/microwave)")
    ap.add_argument("--rig", default=str(DEFAULT_RIG), help="rig config (ports, safety, hand ports)")
    ap.add_argument("--yes", action="store_true", help="do not ask before each arm move")
    ap.add_argument("--hand-speed", type=float, default=1.0)
    ap.add_argument("--no-hands", action="store_true")
    ap.add_argument("--pull-only", action="store_true", help="left arm + XHand only (no Panda server / Inspire needed)")
    a = ap.parse_args()
    spec = json.load(open(os.path.join(a.spec, "deploy_spec.json")))
    rig = json.load(open(a.rig))
    start = spec["start_joint_pos"]
    roles = ("pull",) if a.pull_only else ("pull", "support")
    arms = {r: ArmClient(r, "127.0.0.1", rig["arms"][r]["cmd_port"], rig["arms"][r]["state_port"]) for r in roles}
    t0 = time.time()
    while not all(c.connected for c in arms.values()):
        if time.time() - t0 > 5:
            sys.exit("arm server(s) not running (start bars_arm_server" + (" for the FR3)" if a.pull_only else " for both arms)"))
        time.sleep(0.05)

    for r, c in arms.items():
        if int(c.state[P.MODE]) == P.MODE_ERROR:
            print(f"[{r}] server in error: recovering")
            c.recover()
            t1 = time.time()
            while time.time() - t1 < 4 and int(c.state[P.MODE]) == P.MODE_ERROR:
                time.sleep(0.05)
            if int(c.state[P.MODE]) == P.MODE_ERROR:
                sys.exit(f"[{r}] still in error: release the stop button / open the brakes in Desk, then run again")

    vmax = rig["safety"]["move_max_vel"]
    for r, side in (("support", "right"), ("pull", "left")):
        if r not in arms:
            continue
        c = arms[r]
        goal = np.array([start[f"{side}_joint{i}"] for i in range(1, 8)])
        err = np.abs(c.state[P.Q:P.Q + 7] - goal).max()
        if err <= 0.01:
            print(f"[{r}] already at the start pose ({err:.3f} rad)")
            continue
        if not a.yes and input(f"[{r}] move {err:.2f} rad to the start pose at {vmax} rad/s? [y/N] ").strip().lower() != "y":
            sys.exit("not moved")
        c.move(goal, vmax)
        t1 = time.time()
        while int(c.state[P.MODE]) != P.MODE_MOVE:
            if time.time() - t1 > 2:
                c.hold()
                sys.exit(f"[{r}] the server did not start the move (mode {int(c.state[P.MODE])})")
            time.sleep(0.01)
        while not int(c.state[P.FLAGS]) & P.FLAG_MOVE_DONE:
            f = int(c.state[P.FLAGS])
            if int(c.state[P.MODE]) == P.MODE_ERROR or f & (P.FLAG_SAFETY_FORCE | P.FLAG_SAFETY_SPEED | P.FLAG_REFLEX):
                c.hold()
                sys.exit(f"[{r}] move stopped: mode {int(c.state[P.MODE])}, flags {f}")
            time.sleep(0.02)
        c.hold()
        time.sleep(0.3)
        print(f"[{r}] at the start pose, error {np.abs(c.state[P.Q:P.Q + 7] - goal).max():.3f} rad")

    if a.no_hands:
        return
    pj = next(t for t in spec["obs"] if t["name"] == "pull_grip")["joints"]
    sj = next(t for t in spec["obs"] if t["name"] == "support_grip")["joints"]
    insp = None if a.pull_only else H.InspireHand(sj, port=H.port_for(rig, "support"))
    if insp:
        insp.set_targets({n: 0.0 for n in sj})
    xh = H.XHandHand(pj, start={n: float(start.get(n, 0.0)) for n in H.XH_JOINTS}, port=H.port_for(rig, "pull"),
                     max_vel=a.hand_speed)
    t1 = time.time()
    while not xh.settled() and time.time() - t1 < 5:
        time.sleep(0.05)
    print("hands: Inspire open, XHand at the start hook. Place / check the appliance (latch shut).")
    try:
        input("Enter to finish (hands are released when this exits; the runner re-commands the same hook) ")
    except KeyboardInterrupt:
        pass
    xh.close()
    if insp:
        insp.close()
    print("done: run the policy now (bars.real.runner, without --move-to-start)")


if __name__ == "__main__":
    main()
