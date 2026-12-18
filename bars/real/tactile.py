"""Real tactile readings -> the simulator's tactile observation (per pad: force in the pad body's frame [N] + |force|).

Sim (bars/sim/mdp/observations.py tactile_force_b): for every pad body, the contact force on that body, in the body's
own frame, then its norm: 4 numbers per pad, clipped (pull +-20, support +-200). No contact -> exactly 0.

Real sensors give something else (XHand: per-fingertip resultant force in the sensor's frame / taxel arrays;
Inspire FTP: per-region pressure sums in sensor counts). The mapping per pad lives in a calibration JSON:

    {"hand": "xhand", "obs_term": "pull_tactile",
     "pads": [{"body": "left_hand_thumb_rota_tip", "source": "<channel key from the hand adapter>",
               "mode": "vector3" | "normal" | "none",
               "gain": 1.0,              # N per raw unit (scalar), or "M": 3x3 for vector3
               "offset": 0.0,            # raw at no load (normal) / "offset3": [3] (vector3)
               "R_sensor_pad": 3x3,      # vector3 only: sensor axes -> pad body axes (identity if they agree)
               "axis": [3],              # normal only: the pad's contact normal in the pad frame (sim statistics)
               "deadband_N": 0.3}]}      # |f| below this -> 0 (the sim reads exactly 0 without contact)

mode "none" = no real sensor for that sim pad (e.g. XHand link2 pads): it reads 0 and is reported at start-up.
`template(spec, term)` builds a starting file from the exported deploy_spec.json (axis = the sim's mean force
direction on that pad during the policy's own rollouts).
"""
import json

import numpy as np


class TactileMap:
    def __init__(self, calib, spec_term, sim_pads=None):
        self.term = spec_term
        self.bodies = [b for s in spec_term["sensors"] for b in spec_term["sensor_bodies"][s]]
        by_body = {p["body"]: p for p in calib.get("pads", [])}
        self.pads = [by_body.get(b, dict(body=b, mode="none", source=None)) for b in self.bodies]
        self.clip = spec_term.get("clip")
        self.sim_pads = {p["body"]: p for p in (sim_pads or [])}

    @classmethod
    def load(cls, path, spec, term_name):
        term = next(t for t in spec["obs"] if t["name"] == term_name)
        calib = json.load(open(path)) if path else {"pads": []}
        return cls(calib, term, spec.get("tactile", {}).get(term_name))

    def report(self):
        """lines describing the mapping, for the start-up log"""
        out = []
        for p in self.pads:
            sim = self.sim_pads.get(p["body"], {})
            share = 100 * sim.get("contact_share", 0.0)
            tag = p.get("mode", "none")
            warn = "  <-- sim uses this pad, real reads 0" if tag == "none" and share > 5 else ""
            out.append(f"  {p['body']:<36} {tag:<8} src={p.get('source')}  (sim contact {share:.0f} %, p95 {sim.get('p95_N', 0):.1f} N){warn}")
        return out

    def pad_force(self, p, raw):
        mode = p.get("mode", "none")
        src = p.get("source")
        if mode == "none" or src is None or src not in raw:
            return np.zeros(3)
        if mode == "vector3":
            r = np.asarray(raw[src], float).reshape(3) - np.asarray(p.get("offset3", [0, 0, 0]), float)
            M = np.asarray(p["M"], float) if "M" in p else float(p.get("gain", 1.0)) * np.eye(3)
            f = np.asarray(p.get("R_sensor_pad", np.eye(3)), float) @ (M @ r)
        elif mode == "normal":
            mag = float(p.get("gain", 1.0)) * (float(np.sum(raw[src])) - float(p.get("offset", 0.0)))
            f = max(mag, 0.0) * np.asarray(p["axis"], float)
        else:
            raise ValueError(f"unknown tactile mode {mode!r} for {p['body']}")
        if np.linalg.norm(f) < float(p.get("deadband_N", 0.3)):
            return np.zeros(3)
        return f

    def __call__(self, raw):
        """raw: dict channel -> value (scalar or 3-vector) from the hand adapter -> obs vector (4 * pads)"""
        out = np.zeros((len(self.pads), 4))
        for i, p in enumerate(self.pads):
            f = self.pad_force(p, raw)
            out[i, :3], out[i, 3] = f, np.linalg.norm(f)
        out = out.ravel()
        if self.clip is not None:
            out = np.clip(out, self.clip[0], self.clip[1])
        return out


def template(spec, term_name, hand):
    """starting calibration file: every pad listed with the sim's contact normal; sources left for the user."""
    term = next(t for t in spec["obs"] if t["name"] == term_name)
    sim = {p["body"]: p for p in spec.get("tactile", {}).get(term_name, [])}
    pads = []
    for b in [b for s in term["sensors"] for b in term["sensor_bodies"][s]]:
        sp = sim.get(b, {})
        axis = sp.get("normal_axis", [0.0, 0.0, 0.0])
        pads.append(dict(body=b, source=None, mode="none", gain=1.0, offset=0.0, axis=axis, deadband_N=0.3,
                         _sim=dict(contact_share=sp.get("contact_share"), p50_N=sp.get("p50_N"), p95_N=sp.get("p95_N"))))
    return dict(hand=hand, obs_term=term_name,
                _how="fill 'source' with the hand adapter's channel key and set 'mode'; fit gain/offset with calibrate_tactile.py",
                pads=pads)
