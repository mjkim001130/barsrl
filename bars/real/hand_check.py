"""Hand check with a person watching (hands in free space, nothing in the fingers).

    python -m bars.real.hand_check inspire --spec <deploy dir>          # read only: angles 0..1000 -> sim joints [rad]
    python -m bars.real.hand_check inspire --spec <deploy dir> --open   # command fully open (= the sim's support hand, all 0)
    python -m bars.real.hand_check xhand --spec <deploy dir> --pose open   --tor-max 100   # MOVES the XHand to all joints 0
    python -m bars.real.hand_check xhand --spec <deploy dir> --pose start  --tor-max 100   # MOVES it to the training start shape (hook)
    python -m bars.real.hand_check xhand --spec <deploy dir> --pose closed --tor-max 100   # MOVES it to the policy's full grip (g = +1)

The serial port comes from rig.json (hands.pull.port = XHand, hands.support.port = Inspire), or --port.

XHand: the real-time command (0x02) always carries a target, so there is no read-only mode: the first frame already
drives the joints to --pose. Start with a low --tor-max and watch. Printed: joint angle [deg] per sim joint, the
knuckle current, the 5 fingertip resultant forces (raw counts), frame ok/bad counts.
"""
import argparse
import json
import os
import time

import numpy as np

from . import DEFAULT_RIG
from . import hands as H


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("hand", choices=["xhand", "inspire"])
    ap.add_argument("--spec", required=True, help="deploy package folder (or its deploy_spec.json), e.g. policies/microwave")
    ap.add_argument("--rig", default=str(DEFAULT_RIG), help="rig config: the hand serial ports")
    ap.add_argument("--port", default=None, help="serial port of this hand (overrides rig.json)")
    ap.add_argument("--pose", default="start", choices=["open", "start", "closed"])
    ap.add_argument("--open", action="store_true", help="inspire: command fully open")
    ap.add_argument("--tor-max", type=int, default=100)
    ap.add_argument("--kp", type=int, default=100)
    ap.add_argument("--seconds", type=float, default=4.0)
    ap.add_argument("--speed", type=float, default=1.0, help="finger speed limit [rad/s]")
    a = ap.parse_args()
    spec_path = os.path.join(a.spec, "deploy_spec.json") if os.path.isdir(a.spec) else a.spec
    spec = json.load(open(spec_path))
    start = spec["start_joint_pos"]
    rig = json.load(open(a.rig)) if os.path.exists(a.rig) else {}

    if a.hand == "inspire":
        joints = next(t for t in spec["obs"] if t["name"] == "support_grip")["joints"]
        h = H.InspireHand(joints, port=H.port_for(rig, "support", a.port))
        print("raw ANGLE_ACT (0 closed .. 1000 open):", h.last)
        if a.open:
            h.set_targets({n: 0.0 for n in joints})
        t0 = time.time()
        while time.time() - t0 < a.seconds:
            q = h.read_joints()
            print("\r" + "  ".join(f"{n.replace('right_', '').replace('_joint', '')}:{np.degrees(v):5.1f}" for n, v in q.items()
                                   if n.endswith("_1_joint") or n == "right_thumb_2_joint") + f"  raw {h.last}", end="", flush=True)
            time.sleep(0.1)
        print(f"\nframes ok {h.n_ok} bad {h.n_bad}")
        h.close()
        return

    joints = next(t for t in spec["obs"] if t["name"] == "pull_grip")["joints"]
    g = next(x for x in spec["actions"] if x["name"] == "g_pull")
    if a.pose == "open":
        tgt = {n: 0.0 for n in H.XH_JOINTS}
    elif a.pose == "start":
        tgt = {n: float(start.get(n, 0.0)) for n in H.XH_JOINTS}
    else:
        tgt = {n: float(start.get(n, 0.0)) for n in H.XH_JOINTS}
        tgt.update(dict(zip(g["joints"], g["closed"])))
    print(f"XHand -> pose '{a.pose}' with kp {a.kp}, tor_max {a.tor_max}:")
    print("  " + "  ".join(f"{n.replace('left_hand_', '').replace('_joint', '')}:{np.degrees(v):.0f}" for n, v in tgt.items()))
    input("hand in free space, nothing near the fingers? Enter to start (Ctrl+C to abort) ")
    h = H.XHandHand(joints, start=tgt, port=H.port_for(rig, "pull", a.port), kp=a.kp, tor_max=a.tor_max, max_vel=a.speed)
    print("version", h.version)
    t0 = time.time()
    try:
        while time.time() - t0 < a.seconds:
            q, st, tip = h.read_joints(), h.stats(), h.read_tactile_raw()
            err = max(abs(np.degrees(q[n] - tgt[n])) for n in joints)
            print("\r" + "  ".join(f"{n.replace('left_hand_', '').replace('_joint', '')[:9]}:{np.degrees(v):5.1f}" for n, v in q.items())
                  + f" | max err {err:4.1f} deg | tips {[[int(x) for x in tip[k]] for k in H.XH_TIPS]} | ok {st['ok']} bad {st['bad']}",
                  end="", flush=True)
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    print("\ncurrent per knuckle:", h.stats()["torque"])
    h.close()


if __name__ == "__main__":
    main()
