"""Pick 20 static poses for load identification and write poses.txt (one pose per line, 7 joint angles in rad).

Every pose must be safe on BOTH robots and on the real bench (robot frame: x toward the table):
  * inside the common FR3/Panda joint limits with a 0.15 rad margin
  * flange inside a compact box above the own mount: 0.25<=x<=0.55, |y|<=0.25, 0.45<=z<=0.80
    (table front edge at x=0.60, table top +0.11 m, other robot 0.8 m away in y)
  * a hand (capsule 0.04-0.25 m along the flange z axis, radius 0.08 m) stays >=0.10 m above the mount top and
    >=0.03 m away from the upper-arm/forearm capsules (radius 0.06 m)
Among sampled candidates, a greedy pick spreads the direction of gravity seen from the flange (that is what
makes m and the 3 CoM components identifiable) while keeping the full regressor well conditioned.

    python -m bars.real.tool_id.make_poses [--out poses.txt]
(the shipped bars/real/tool_id/poses.txt was made with the defaults; only re-run it to change the pose set)
"""
import argparse

import numpy as np

from ..franka_kin import COMMON_LIMITS, joint_frames, load_regressor

HOME = np.array([0.0, -0.3, 0.0, -2.2, 0.0, 1.9, 0.785])
BOX = dict(x=(0.25, 0.55), y=(-0.25, 0.25), z=(0.45, 0.80))
SAMPLE = np.array([[-0.3, 0.3], [-0.6, 0.4], [-0.4, 0.4], [-2.6, -1.6], [-2.2, 2.2], [0.6, 3.3], [-0.9, 2.4]])  # q7 within +-1.6 rad of home (0.785): hand cables
HAND_LEN, HAND_R, LINK_R = 0.25, 0.08, 0.06


def _seg_dist(p1, q1, p2, q2):
    """min distance between segments p1q1 and p2q2 (sampled, good enough here)"""
    s = np.linspace(0, 1, 21)[:, None]
    a = p1 + s * (q1 - p1)
    b = p2 + s * (q2 - p2)
    return np.min(np.linalg.norm(a[:, None] - b[None], axis=-1))


def check(q):
    lo, hi = COMMON_LIMITS[:, 0] + 0.15, COMMON_LIMITS[:, 1] - 0.15
    if np.any(q < lo) or np.any(q > hi):
        return "joint limit"
    frames, F = joint_frames(q)
    p = F[:3, 3]
    for k, (a, b) in zip("xyz", BOX.values()):
        if not a <= p["xyz".index(k)] <= b:
            return f"flange {k}={p['xyz'.index(k)]:.2f}"
    start, tip = p + F[:3, 2] * 0.04, p + F[:3, 2] * HAND_LEN
    if min(p[2], tip[2]) - HAND_R < 0.10:
        return "hand too low"
    o = [T[:3, 3] for T in frames]
    # upper arm: shoulder -> elbow; forearm: elbow -> 75 % of the way to the wrist centre (the wrist itself is
    # next to the flange by construction)
    for a, b in ((o[1], o[3]), (o[3], o[3] + 0.75 * (o[4] - o[3]))):
        if _seg_dist(start, tip, a, b) < HAND_R + LINK_R + 0.03:
            return "hand near arm"
    return None


def path_ok(qa, qb, n=25):
    """joint-space straight line (what tool_id_log moves along); the flange box is relaxed a little in between"""
    for s in np.linspace(0, 1, n):
        q = qa + s * (qb - qa)
        r = check(q)
        if r is not None and not r.startswith("flange"):
            return False
        p = joint_frames(q)[1][:3, 3]
        if not (0.15 <= p[0] <= 0.58 and abs(p[1]) <= 0.30 and p[2] >= 0.40):
            return False
    return True


def with_safe_path(order):
    """go back through HOME whenever the direct move between two poses is not safe"""
    out = [order[0]]
    for q in order[1:] + [order[0]]:
        if not path_ok(out[-1], q):
            if not (path_ok(out[-1], HOME) and path_ok(HOME, q)):
                raise RuntimeError("no safe path via HOME either")
            out.append(HOME.copy())
        out.append(q)
    return out[:-1]  # the program returns to the first line (HOME) by itself


def full_regressor(qs):
    return np.vstack([np.hstack([load_regressor(q), np.eye(7)]) for q in qs])


def gravity_dir_in_flange(q):
    R = joint_frames(q)[1][:3, :3]
    return R.T @ np.array([0, 0, -1.0])


def main(n=20, seed=0, n_cand=40000, out="poses.txt"):
    rng = np.random.default_rng(seed)
    cand = [HOME] + [rng.uniform(SAMPLE[:, 0], SAMPLE[:, 1]) for _ in range(n_cand)]
    cand = [q for q in cand if check(q) is None]
    print(f"{len(cand)} safe candidates")
    chosen = [cand[0]]
    while len(chosen) < n:
        dirs = np.array([gravity_dir_in_flange(q) for q in chosen])
        best, best_score = None, -1
        for q in cand[1:400 * n]:
            g = gravity_dir_in_flange(q)
            spread = np.min(np.linalg.norm(dirs - g, axis=1))       # new gravity direction
            sv = np.linalg.svd(full_regressor(chosen + [q]), compute_uv=False)
            score = spread + 0.002 * sv[-1]
            if score > best_score:
                best, best_score = q, score
        chosen.append(best)
    # order to keep moves short (nearest neighbour from HOME)
    order, rest = [chosen[0]], chosen[1:]
    while rest:
        i = int(np.argmin([np.max(np.abs(r - order[-1])) for r in rest]))
        order.append(rest.pop(i))
    order = with_safe_path(order)
    Yfull = full_regressor(order)
    print("condition number (m, m*c, 7 offsets):", round(float(np.linalg.cond(Yfull / np.abs(Yfull).max(0))), 1))
    with open(out, "w") as f:
        f.write("# 7 joint angles [rad] per line; first = home. generated by make_poses.py, checked for FR3 and Panda\n")
        for q in order:
            f.write(" ".join(f"{v:+.4f}" for v in q) + "\n")
    for i, q in enumerate(order):
        p = joint_frames(q)[1][:3, 3]
        print(i, np.round(q, 2), "flange", np.round(p, 2), "gravity in flange", np.round(gravity_dir_in_flange(q), 2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="poses.txt", help="where to write the pose list")
    main(out=ap.parse_args().out)
