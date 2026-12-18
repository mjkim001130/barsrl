"""Step 1 of the initial-pose pipeline: the support-hand model (paper App. D.1.1, "hand geometry").

    python scripts/init_pose/1_hand_model.py                       # -> configs/init_pose/hand_model.json

Reads the stand-alone support-hand USD (the hand at the zero pose the env pins it in) and writes, in the tool
frame (pad plane z = 0, palm-pad centre at the origin, fingers +x, pressing -z): the pose of the palm link,
the pad lift and a sphere cover of every collision hull. Used by 4_plan.py. CPU only (needs ``pxr``, no Kit
app; see docs/initial_pose.md), a few seconds.
"""

import argparse
import json

import numpy as np

from bars.init_pose import scenario
from bars.init_pose.hand_model import build_hand_model


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", default=str(scenario.DEFAULT_SCENARIO))
    ap.add_argument("--out", default=str(scenario.DEFAULT_HAND_MODEL))
    a = ap.parse_args()
    S = scenario.load(a.scenario)
    H = S.robot["support_hand"]
    out = build_hand_model(S.asset(H["usd"]), tuple(H["fingers"]))
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    T = np.asarray(out["T_palm_in_tool"])
    b = np.asarray(out["pads_in_tool"]["finger_pad_bounds"])
    print(f"wrote {a.out}: {len(out['spheres'])} links, {out['n_spheres']} spheres, pad lift {out['lift_mm']:.2f} mm")
    print(f"  palm link at {np.round(T[:3, 3] * 1000, 2)} mm in the tool frame; fingertip pads span z "
          f"{np.round(b[:, 2] * 1000, 2)} mm")


if __name__ == "__main__":
    main()
