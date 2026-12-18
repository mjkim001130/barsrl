"""Tactile unit matching: real sensor units -> the sim's pad force [N] (tactile.TactileMap calibration file).

    # 1. a starting file from the exported policy (all pads, the sim's contact normal per pad)
    python -m bars.real.calibrate_tactile template --spec <deploy dir> --term pull_tactile --hand xhand --out tactile_xhand.json
    #    -> edit: per pad "source" (the hand adapter's channel key) and "mode" (vector3 / normal / none)
    # 2. record known loads on one pad at a time (weights in grams, put on the pad along its normal, hand still)
    python -m bars.real.calibrate_tactile record --spec <deploy dir> --calib tactile_xhand.json --side pull \
        --pad left_hand_index_rota_tip --grams 0,50,100,200,500 --csv tactile_xhand_rec.csv
    # 3. fit gain / offset per pad (linear, least squares), written back into the calibration file
    python -m bars.real.calibrate_tactile fit --calib tactile_xhand.json --csv tactile_xhand_rec.csv
    # 4. live check: converted pad forces next to what the sim sees on that pad (p95 during the policy's rollouts)
    python -m bars.real.calibrate_tactile check --spec <deploy dir> --calib tactile_xhand.json --side pull
record / check open the real hand on the serial port from rig.json (hands.<side>.port), or --port.

Model per pad: normal  f = axis * max(0, gain * (sum(raw) - offset))
               vector3 f = R_sensor_pad @ (gain * (raw3 - offset3))   (gain fitted on |raw3 - offset3|)
Without a sensor for a pad (mode none) the pad reads 0. The sim's support pads never touch in the rollouts
(contact share 0 %), so the support hand's file can stay all "none": that is exactly what the policy was trained on.
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np

from . import DEFAULT_RIG
from . import hands as H
from . import tactile as T

G = 9.81


def hand_for(spec, side, kind, a=None):
    term = next(t for t in spec["obs"] if t["name"] == f"{side}_grip")
    rig_path = getattr(a, "rig", None)
    rig = json.load(open(rig_path)) if rig_path and os.path.exists(rig_path) else {}
    return H.make(kind, side, term["joints"], spec.get("start_joint_pos"), port=H.port_for(rig, side, getattr(a, "port", None)))


def cmd_template(a):
    spec = json.load(open(os.path.join(a.spec, "deploy_spec.json")))
    out = T.template(spec, a.term, a.hand)
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"wrote {a.out}: {len(out['pads'])} pads; fill 'source' + 'mode' per pad")
    for p in out["pads"]:
        s = p["_sim"]
        print(f"  {p['body']:<36} sim contact {100 * (s['contact_share'] or 0):3.0f} %  p95 {s['p95_N'] or 0:5.1f} N  normal {np.round(p['axis'], 2).tolist()}")


def cmd_record(a):
    spec = json.load(open(os.path.join(a.spec, "deploy_spec.json")))
    calib = json.load(open(a.calib))
    pad = next(p for p in calib["pads"] if p["body"] == a.pad)
    src = pad.get("source")
    if src is None:
        sys.exit(f"{a.pad}: set its 'source' channel in {a.calib} first")
    hand = hand_for(spec, a.side, a.hands, a)
    new = not os.path.exists(a.csv)
    with open(a.csv, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["pad", "source", "load_N", "sample", "raw"])
        for g in [float(x) for x in a.grams.split(",")]:
            input(f"[{a.pad}] put {g:.0f} g on the pad (along its normal), hands off, then Enter ")
            time.sleep(0.5)
            n = 0
            t0 = time.time()
            while time.time() - t0 < a.seconds:
                raw = hand.read_tactile_raw().get(src)
                if raw is not None:
                    w.writerow([a.pad, src, g / 1000.0 * G, n, json.dumps(np.asarray(raw, float).ravel().tolist())])
                    n += 1
                time.sleep(0.01)
            print(f"   {n} samples")
    print(f"appended to {a.csv}")


def cmd_fit(a):
    calib = json.load(open(a.calib))
    rows = list(csv.DictReader(open(a.csv)))
    for p in calib["pads"]:
        rs = [r for r in rows if r["pad"] == p["body"]]
        if not rs:
            continue
        F = np.array([float(r["load_N"]) for r in rs])
        R = np.array([json.loads(r["raw"]) for r in rs])
        if len(np.unique(F)) < 2:
            print(f"{p['body']}: need at least two loads")
            continue
        if p.get("mode") == "vector3" or R.shape[1] == 3:
            off3 = R[F == F.min()].mean(0)
            x = np.linalg.norm(R - off3, axis=1)
            gain = float(np.dot(x, F - F.min()) / max(np.dot(x, x), 1e-12))
            pred = F.min() + gain * x
            p.update(mode="vector3", offset3=off3.tolist(), gain=gain)
        else:
            x = R.sum(1)
            A = np.vstack([x, np.ones_like(x)]).T
            k, c = np.linalg.lstsq(A, F, rcond=None)[0]
            pred = k * x + c
            p.update(mode="normal", gain=float(k), offset=float(-c / k) if abs(k) > 1e-12 else 0.0)
        r2 = 1 - np.sum((F - pred) ** 2) / max(np.sum((F - F.mean()) ** 2), 1e-12)
        rms = float(np.sqrt(np.mean((F - pred) ** 2)))
        p["fit"] = dict(r2=float(r2), rms_N=rms, loads_N=sorted(set(F.round(3).tolist())), n=len(F), date=time.strftime("%F"))
        print(f"{p['body']:<36} {p['mode']:<8} gain {p['gain']:.4g}  R^2 {r2:.3f}  rms {rms:.2f} N")
    json.dump(calib, open(a.calib, "w"), indent=1)
    print(f"updated {a.calib}")


def cmd_check(a):
    spec = json.load(open(os.path.join(a.spec, "deploy_spec.json")))
    term = f"{a.side}_tactile"
    m = T.TactileMap.load(a.calib, spec, term)
    hand = hand_for(spec, a.side, a.hands, a)
    sim = {p["body"]: p for p in spec.get("tactile", {}).get(term, [])}
    print("\n".join(m.report()))
    try:
        while True:
            v = m(hand.read_tactile_raw()).reshape(-1, 4)
            line = "  ".join(f"{b.split('_', 2)[-1][:10]}:{v[i, 3]:5.1f}/{sim.get(b, {}).get('p95_N', 0):4.1f}" for i, b in enumerate(m.bodies))
            print("\r|f| N (real/sim p95) " + line, end="", flush=True)
            time.sleep(0.1)
    except KeyboardInterrupt:
        print()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("template"); s.add_argument("--spec", required=True); s.add_argument("--term", required=True)
    s.add_argument("--hand", required=True); s.add_argument("--out", required=True)
    s = sub.add_parser("record"); s.add_argument("--spec", required=True); s.add_argument("--calib", required=True)
    s.add_argument("--side", required=True, choices=["pull", "support"]); s.add_argument("--pad", required=True)
    s.add_argument("--grams", default="0,50,100,200,500"); s.add_argument("--seconds", type=float, default=2.0)
    s.add_argument("--csv", required=True); s.add_argument("--hands", default="real", choices=["dummy", "real"])
    s.add_argument("--rig", default=str(DEFAULT_RIG)); s.add_argument("--port", default=None, help="hand serial port (overrides rig.json)")
    s = sub.add_parser("fit"); s.add_argument("--calib", required=True); s.add_argument("--csv", required=True)
    s = sub.add_parser("check"); s.add_argument("--spec", required=True); s.add_argument("--calib", required=True)
    s.add_argument("--side", required=True, choices=["pull", "support"]); s.add_argument("--hands", default="real", choices=["dummy", "real"])
    s.add_argument("--rig", default=str(DEFAULT_RIG)); s.add_argument("--port", default=None, help="hand serial port (overrides rig.json)")
    a = ap.parse_args()
    dict(template=cmd_template, record=cmd_record, fit=cmd_fit, check=cmd_check)[a.cmd](a)


if __name__ == "__main__":
    main()
