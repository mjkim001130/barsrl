"""Stand-off adjustment of the task hand after the rules (how the shipped start poses were finished; paper
App. D.1.2 gives the rule, this is the later fine-tuning documented in ``docs/initial_pose.md``).

At the rule's stand-off the distal finger joints of the released microwave pose could not close during the
env's grip-closing warm-up and the hand slid off the bar. The shipped poses therefore moved the task hand
closer to the bar (about 15 mm) and checked, with the env's own warm-up and a scripted full pull (no policy),
that the grasp closes and holds. This module does that for given hand positions:

    for each candidate "name:x,y,z:thumb1,thumb2[:joint1[:joint2]]"
        x, y, z   left_hand_ee_link in the env's handle frame (``handle_frame`` sensor: the grip-bar centre on
                  the moving link, axes of the moving link), mm; "keep" keeps the configured arm pose
        thumb1/2  left_hand_thumb_rota_joint1/2; joint1/2 optionally set all four fingers' joint1/joint2
        -> damped-least-squares IK of the task arm (kinematics only) from the configured pose, keeping the
           configured hand orientation (or ``quat``), reset into it, run the warm-up and the pull, report:
           IK error, the hand in the handle frame at reset and after the warm-up, mean distal angle after the
           warm-up, fraction of steps with all four fingers on the bar, first step the grasp is lost, opening after
           30 steps and at the end.

Needs a running Isaac Lab app (``scripts/init_pose/6_refine_grasp.py``).
"""

from __future__ import annotations

from .params import WARMUP_STEPS


def parse_candidate(spec: str) -> dict:
    f = spec.split(":")
    out = dict(name=f[0], xyz=None if f[1] == "keep" else [float(v) / 1000.0 for v in f[1].split(",")],
               thumb=[float(v) for v in f[2].split(",")])
    if len(f) > 3:
        out["joint1"] = float(f[3])
    if len(f) > 4:
        out["joint2"] = float(f[4])
    return out


def run(env, cands: list[str], quat=None, cmd: float = -1.0, steps: int = 90) -> tuple[dict | None, list[dict]]:
    """Try each candidate in ``env`` (unwrapped, one env). Returns (the last candidate's joint_pos, rows)."""
    import numpy as np
    import torch
    from isaaclab.utils.math import combine_frame_transforms, compute_pose_error, subtract_frame_transforms

    from bars.sim.mdp import margins as M
    from bars.sim.mdp import rewards as R
    from bars.sim.mdp.observations import door_angle

    env.reset()
    rb = env.scene["robot"]
    am = env.action_manager

    def start(term):
        return sum(am.action_term_dim[: am.active_terms.index(term)])

    pull = am.get_term("pull_dx")
    axes = list(pull.cfg.controller_cfg.contact_wrench_control_axes_task)
    fi = start("pull_dx") + 6 + axes.index(max(axes))
    gi = start("g_pull")
    sp = env.termination_manager.get_term_cfg("success").params
    hinge = sp["asset_cfg"]
    jid = list(pull._joint_ids)
    bi = rb.body_names.index(pull.cfg.body_name)
    hf = env.scene["handle_frame"]
    term = env.event_manager.get_term_cfg("reset_contact_pose")
    base = dict(term.params["joint_pos"])
    hand = [j for j, n in enumerate(rb.joint_names) if n.startswith("left_hand")]
    distal = [j for j in hand if rb.joint_names[j].endswith("joint2") and "thumb" not in rb.joint_names[j]]
    lo, hi = rb.data.soft_joint_pos_limits[0, :, 0], rb.data.soft_joint_pos_limits[0, :, 1]

    def refresh():
        env.sim.forward()
        env.scene.update(0.0)

    def rel():
        return subtract_frame_transforms(hf.data.target_pos_w[:, 0], hf.data.target_quat_w[:, 0],
                                         rb.data.body_pos_w[:, bi], rb.data.body_quat_w[:, bi])

    def solve(rel_p, rel_q):
        """Damped least squares on the task arm, kinematics only, from the configured pose."""
        tp, tq = combine_frame_transforms(hf.data.target_pos_w[:, 0], hf.data.target_quat_w[:, 0], rel_p, rel_q)
        for _ in range(400):
            refresh()
            dp, dr = compute_pose_error(rb.data.body_pos_w[:, bi], rb.data.body_quat_w[:, bi], tp, tq, rot_error_type="axis_angle")
            err = torch.cat((dp, dr), -1)[0]
            if err[:3].norm() < 5e-5 and err[3:].norm() < 5e-4:
                break
            J = rb.root_physx_view.get_jacobians()[0, bi - 1, :, jid]
            dq = J.T @ torch.linalg.solve(J @ J.T + 0.05 ** 2 * torch.eye(6, device=J.device), err)
            q = rb.data.joint_pos.clone()
            q[0, jid] += dq.clamp(-0.1, 0.1)
            q[0] = torch.max(torch.min(q[0], hi), lo)
            rb.write_joint_state_to_sim(q, torch.zeros_like(q))
        refresh()
        return float(err[:3].norm()) * 1000, rb.data.joint_pos[0, jid].clone()

    pose, rows_out = None, []
    print("CAND name | ik_mm | ee@reset mm (handle frame) | ee@25 mm | distal@25 | 4 fingers | first lost | open@30 | "
          "open end | tip mm end")
    with torch.inference_mode():
        for spec in cands:
            c = parse_candidate(spec)
            pose = dict(base)
            pose["left_hand_thumb_rota_joint1"], pose["left_hand_thumb_rota_joint2"] = c["thumb"]
            for key in ("joint1", "joint2"):
                if key in c:
                    for k in ("index", "mid", "ring", "pinky"):
                        pose[f"left_hand_{k}_{key}"] = c[key]
            ik = 0.0
            if c["xyz"] is not None:
                term.params["joint_pos"] = base
                env.reset()
                refresh()
                rp, rq = rel()
                if quat is not None:
                    rq = torch.tensor([list(quat)], device=env.device)
                rp = torch.tensor([c["xyz"]], device=env.device)
                ik, q = solve(rp, rq)
                for j, v in zip(jid, q.tolist()):
                    pose[rb.joint_names[j]] = round(v, 5)
            term.params["joint_pos"] = pose
            env.reset()
            refresh()
            r0 = np.round(rel()[0][0].cpu().numpy() * 1000, 1).tolist()
            a = torch.zeros(1, am.total_action_dim, device=env.device)
            a[:, gi] = 1.0
            rows = []
            for t in range(WARMUP_STEPS + steps):
                if t >= WARMUP_STEPS:
                    a[:, fi] = cmd
                env.step(a)
                if t == WARMUP_STEPS - 1:
                    j2 = float(rb.data.joint_pos[0, distal].mean())
                    r25 = np.round(rel()[0][0].cpu().numpy() * 1000, 1).tolist()
                if t >= WARMUP_STEPS - 1:
                    allf = float(R.contacts(env, sp["threshold"], sp["thumb_sensor"], sp["finger_sensors"]).float().mean())
                    rows.append((t - WARMUP_STEPS + 1, float(door_angle(env, hinge)[0].abs()), allf,
                                 float(M.handle_radial_distance(env, env._tip_bodies).mean()) * 1000))
            lost = next((r[0] for r in rows[1:] if r[2] < 0.5), None)
            row = dict(name=c["name"], ik_mm=ik, ee_at_reset_mm=r0, ee_after_warmup_mm=r25, distal_after_warmup=j2,
                       fingers_on=sum(r[2] for r in rows) / len(rows), first_lost=lost,
                       open_at_30=rows[min(30, len(rows) - 1)][1], open_end=rows[-1][1], tip_mm_end=rows[-1][3])
            rows_out.append(row)
            print(f"CAND {c['name']} | {ik:.2f} | {r0} | {r25} | {j2:.2f} | {row['fingers_on']:.2f} | {lost} | "
                  f"{row['open_at_30']:.3f} | {row['open_end']:.3f} | {row['tip_mm_end']:.0f}")
    return pose, rows_out
