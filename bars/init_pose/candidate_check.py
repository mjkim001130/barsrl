"""Task-hand rule, step 2, last test (paper App. D.1.2): the fingers wrap the bar when closed in simulation.

Every grasp candidate of a family file (``planner.py --family-out``) that passed the other rules gets one
environment, reset to the start pose with that candidate's task-arm configuration. The env's own grip-closing
warm-up runs (``bars.sim.env``: arms held, latch held shut, grip closing, distal joints from step 10), then the
task arm pulls with the full force command for ``steps`` control steps while the latch stays shut. A candidate
passes if

  * after the warm-up all four distal finger joints are flexed by at least 1.2 rad, and
  * all four fingers touch the bar at the end of the warm-up and stay on it for the whole pull
    (the env's success grasp test, ``bars.sim.mdp.contacts``, on >= 99.9 % of the pull steps).

Needs a running Isaac Lab app (``scripts/init_pose/5_check_candidates.py``).
"""

from __future__ import annotations

from .params import DISTAL_FLEX_MIN, HELD_FRACTION, PULL_STEPS, WARMUP_STEPS

DISTAL_JOINTS = [f"left_hand_{f}_joint2" for f in ("index", "mid", "ring", "pinky")]


def select(family: dict, all_with_q: bool = False) -> list[dict]:
    """The candidates to test: verdict "ok" (every other rule passed), or every one with a configuration."""
    return [c for c in family["candidates"] if c["verdict"] == "ok" or (all_with_q and "q" in c)]


def run(env, cands: list[dict], steps: int = PULL_STEPS, cmd: float = -1.0, free: bool = False,
        distal_min: float = DISTAL_FLEX_MIN) -> list[dict]:
    """Test ``cands`` in ``env`` (unwrapped, one env per candidate, already reset). Returns one row per candidate."""
    import torch

    from bars.sim.mdp import events as E
    from bars.sim.mdp import margins as M
    from bars.sim.mdp import rewards as R
    from bars.sim.mdp.observations import door_angle

    n = len(cands)
    robot = env.scene["robot"]
    am = env.action_manager
    pull = am.get_term("pull_dx")
    ids = list(pull._joint_ids)
    print("pull joints", [robot.joint_names[i] for i in ids])
    q = torch.tensor([c["q"] for c in cands], device=env.device)
    robot.write_joint_state_to_sim(q, torch.zeros_like(q), joint_ids=ids)
    env._arm_hold_q[:] = q
    distal = [robot.joint_names.index(j) for j in DISTAL_JOINTS]

    def start(term):
        return sum(am.action_term_dim[: am.active_terms.index(term)])

    axes = list(pull.cfg.controller_cfg.contact_wrench_control_axes_task)
    fi = start("pull_dx") + 6 + axes.index(max(axes))  # the pull's force command
    gi = start("g_pull")
    sp = env.termination_manager.get_term_cfg("success").params
    a = torch.zeros(n, am.total_action_dim, device=env.device)
    a[:, gi] = 1.0
    held = torch.zeros(n, device=env.device)
    dmax = torch.zeros(n, device=env.device)
    with torch.inference_mode():
        for t in range(WARMUP_STEPS + steps):
            if t >= WARMUP_STEPS:
                a[:, fi] = cmd
            if not free:
                E.door_latch_threshold(env)[:] = 1e9
            env.step(a)
            if t == WARMUP_STEPS - 1:
                start_ok = R.contacts(env, sp["threshold"], sp["thumb_sensor"], sp["finger_sensors"]).clone()
                d0 = M.handle_radial_distance(env, env._tip_bodies).clone()
                flex = robot.data.joint_pos[:, distal].clone()
            if t >= WARMUP_STEPS:
                held += R.contacts(env, sp["threshold"], sp["thumb_sensor"], sp["finger_sensors"]).float()
                dmax = torch.maximum(dmax, M.handle_radial_distance(env, env._tip_bodies))
    held /= steps
    opened = door_angle(env, sp["asset_cfg"]).abs()
    res = []
    for i, c in enumerate(cands):
        r = dict(rot_deg=c["rot_deg"], slide_m=c["slide_m"], backoff_m=c["backoff_m"], verdict=c["verdict"],
                 real_max=c.get("real_max"), start_4f=bool(start_ok[i]), held_frac=float(held[i]),
                 distal_rad=[round(float(v), 3) for v in flex[i]], tip0_mm=1e3 * float(d0[i]), tipmax_mm=1e3 * float(dmax[i]),
                 opened=float(opened[i]))
        r["wraps"] = min(r["distal_rad"]) >= distal_min
        r["holds"] = r["start_4f"] and r["held_frac"] >= HELD_FRACTION
        r["passed"] = r["wraps"] and r["holds"]
        res.append(r)
    if free:
        res.sort(key=lambda r: -r["opened"])
    else:
        res.sort(key=lambda r: (not r["passed"], r["verdict"] != "ok", r["real_max"] or 9))
    for r in res:
        print("CAND rot {rot_deg:+5.0f} slide {s:+4.0f} back {b:3.0f} {verdict:20s} real {rm:.2f} distal min {dm:.2f} "
              "start4f {start_4f} held {held_frac:.2f} tip0 {tip0_mm:5.1f} tipmax {tipmax_mm:5.1f} opened {opened:.3f} "
              "PASS {passed}".format(s=1e3 * r["slide_m"], b=1e3 * r["backoff_m"], rm=r["real_max"] or float("nan"),
                                     dm=min(r["distal_rad"]), **r))
    return res
