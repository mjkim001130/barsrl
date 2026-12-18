"""Placement region of the appliance: paper App. D.1.3 (existence of an initial pose), in closed form.

Setting. Both arm bases stand upright, a distance ``b`` apart. The appliance stands on the table, so its
placement is ``x = (p_x, p_y, yaw)``. One support pose and one grasp (the shipped start pose,
``configs/start_poses/<object>.json``) fix the two hand poses in the appliance frame. For a hand, ``r`` is the
horizontal distance of its reference point from the first-joint axis of its arm and ``phi`` its yaw measured
from the radial direction. Whatever ``x`` is, the appliance fixes the height and tilt of both hands, the
horizontal distance ``d_h`` between them and their yaws ``alpha_t, alpha_s`` from the line joining them.

Proposition 1. Whether a hand pose has a configuration satisfying the intrinsic conditions of eq. 10
(everything but the first-joint range and the clearance) depends only on ``(r, phi)``: two such poses differ
by a rotation about the first-joint axis, i.e. by the first joint alone.
-> ``ReachableSet``: F_a on an (r, phi) grid, one configuration per cell, computed once per arm.

Theorem 1 (eq. 13). A placement where both arms satisfy the intrinsic conditions exists iff there are
``(r_t, omega_t + alpha_t) in F_t`` and ``(r_s, omega_s + alpha_s) in F_s`` with
``| d_h + r_t e^{-i omega_t} - r_s e^{-i omega_s} | = b``.
-> ``closed_form_placements``: eq. 15 solves for ``omega_s`` given ``(r_t, omega_t)`` and ``r_s``; the placement
follows from ``theta_a = gamma - omega_a``, and the joint configurations are the stored ones with the first
joint shifted (no IK is solved again).

Placement region W. A placement is valid if (i) and (ii) some configuration realizes each hand pose
(eq. 10, now with the first-joint range and the clearance) and (iii) the handle stays reachable while the
appliance opens (for every opening up to the largest goal, some grasp rotation |theta| <= 40 deg about the
bar and a configuration within the joint ranges with sigma_min(J) > 0 and gravity torque below eta tau_max).
-> ``PlacementProblem.evaluate``. ``sample_region`` draws placements of W around the nominal one; that
table is what the ``*-Placement-v0`` tasks reset from (``bars/sim/placement.py``).

Approximations, all documented in docs/initial_pose.md:
  * clearance ``d(q) > d_min`` uses spheres along the arm links against the appliance's bounding box, the
    table and the other arm (the planner of D.1.1/D.1.2 uses the real collision geometry; here the start
    poses are re-checked in simulation at reset);
  * the bar axis of condition (iii) is the moving link's z axis (vertical bars of the microwave and fridge);
  * the loads of eq. 10 are fixed in the hand frame: F_pull^max along the opening direction for the task
    hand; F_s^{n,max} along the palm normal plus mu_p F_s^{n,max} against the pull for the support hand.
"""

from __future__ import annotations

import json
import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .. import layout as L
from .. import objects as A
from ..paths import REPO_ROOT
from ..robot_spec import SUPPORT_PRESS_AXIS
from .arm_kinematics import LINK_RADIUS, ArmModel, bench_arms

# -- parameters of the paper (App. D.1) ----------------------------------------------------------------
D_MIN = 0.020            # m, clearance
SIGMA0 = 0.05            # smallest singular value of the 6x7 hand Jacobian (m, rad units)
MU_PALM = A.MU_PALM      # mu_p, support hand on the appliance body
THETA_MAX = math.radians(40.0)  # grasp rotation about the bar allowed while opening (condition iii)
OPENING_STATES = 9       # openings checked between closed and the largest goal (condition iii)


def Rz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rot_axis(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = axis / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * K @ K


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def force_limits(name: str) -> tuple[float, float]:
    """(F_pull^max, F_s^{n,max}) of the training task, i.e. the wrench scales of the two OSC action terms."""
    release = {"microwave": A.MW_RELEASE_N, "airfryer": A.AF_RELEASE_N, "fridge": A.FR_RELEASE_N}[name]
    press = {"microwave": A.MW_SUPPORT_PRESS_N,
             "airfryer": max(A.MW_SUPPORT_PRESS_N, A.brace_press_n(A.AF_RELEASE_N, A.AF_SELF_RESISTANCE_N)),
             "fridge": max(A.MW_SUPPORT_PRESS_N, A.brace_press_n(A.FR_RELEASE_N, A.FR_SELF_RESISTANCE_N, A.FR_MU_GROUND))}[name]
    return A.PULL_CAP_FACTOR * release, press


HANDLE_OFFSET = {"microwave": A.MW_HANDLE_OFFSET, "airfryer": A.AF_HANDLE_OFFSET, "fridge": A.FR_HANDLE_OFFSET}


@dataclass
class Hand:
    """One hand at the start pose, expressed in the appliance frame."""

    role: str                     # "task" or "support"
    arm: ArmModel
    T_obj_hand: np.ndarray        # 4x4, hand control frame in the appliance root frame
    wrench_hand: np.ndarray       # 6, load of eq. 10 in the hand frame (force N, moment Nm)
    q_nominal: np.ndarray         # 7, the shipped start pose
    axis_h: np.ndarray = field(init=False)  # hand-frame axis whose horizontal projection defines the yaw

    def __post_init__(self):
        R = self.T_obj_hand[:3, :3]
        horizontal = np.linalg.norm(R[:2, :], axis=0)  # horizontal length of each hand axis (yaw-invariant)
        self.axis_h = np.eye(3)[int(np.argmax(horizontal))]


@dataclass
class PlacementResult:
    ok: bool
    x: tuple[float, float, float]
    q: dict[str, np.ndarray]
    reasons: list[str]
    margins: dict[str, float]


class PlacementProblem:
    """Everything D.1.3 needs about one appliance on the bench, from ``configs/placement/<object>_frames.json``
    (``scripts/placement/1_extract_frames.py``) and the constants of ``bars.objects`` / ``bars.layout``."""

    def __init__(self, name: str, frames: dict | None = None, joint_margin: float = 0.0):
        self.name = name
        if frames is None:
            with open(REPO_ROOT / "configs" / "placement" / f"{name}_frames.json") as f:
                frames = json.load(f)
        self.frames = frames
        self.joint_margin = joint_margin
        self.arms = bench_arms(frames)
        T_root_obj = np.asarray(frames["object_root"])
        self.z_obj = float(T_root_obj[2, 3])
        self.x_nominal = self.planar(T_root_obj)
        # the appliance stands upright: its root frame is the robot root frame turned about z
        assert np.allclose(Rz(self.x_nominal[2]), T_root_obj[:3, :3], atol=1e-4), "appliance is not upright"
        T_obj_root = np.linalg.inv(T_root_obj)
        f_pull, f_press = force_limits(name)
        self.f_pull, self.f_press = f_pull, f_press

        mp = frames["moving_part"]
        self.moving_type = mp["type"]
        self.open_sign = float(mp["open_sign"])
        self.goal_max = float(max(mp["goal_range"]))
        self.axis_obj = T_obj_root[:3, :3] @ np.asarray(mp["axis_root"])
        self.anchor_obj = (T_obj_root @ np.r_[mp["anchor_root"], 1.0])[:3]
        T_obj_moving = T_obj_root @ np.asarray(mp["T_root_closed"])
        self.handle_obj = (T_obj_moving @ np.r_[HANDLE_OFFSET[name], 1.0])[:3]
        self.bar_axis_obj = T_obj_moving[:3, 2]
        pull_obj = T_obj_moving[:3, :3] @ np.asarray(mp["pull_axis_in_moving"], dtype=float)

        self.hands: dict[str, Hand] = {}
        for role, side in (("task", "left"), ("support", "right")):
            T_obj_hand = T_obj_root @ np.asarray(frames["hands"][role]["T_root"])
            R_oh = T_obj_hand[:3, :3]
            if role == "task":
                force_obj = f_pull * pull_obj
            else:
                n_out = R_oh @ np.asarray(SUPPORT_PRESS_AXIS, dtype=float)  # palm pushes along its outward normal
                force_obj = f_press * n_out - MU_PALM * f_press * pull_obj
            wrench_hand = np.r_[R_oh.T @ force_obj, np.zeros(3)]
            self.hands[role] = Hand(role, self.arms[role], T_obj_hand, wrench_hand, np.asarray(frames["arms"][side]["q"]))

        box = frames["object_box"]
        self.box_min, self.box_max = np.asarray(box["min"]), np.asarray(box["max"])
        self.riser = frames.get("support_surface", {}).get("riser")
        bases = {role: self.arms[role].T_root_link0 for role in self.arms}
        self.base_xy = {role: bases[role][:2, 3].copy() for role in bases}
        self.base_yaw = {role: math.atan2(bases[role][1, 0], bases[role][0, 0]) for role in bases}
        d = self.base_xy["support"] - self.base_xy["task"]
        self.b = float(np.linalg.norm(d))
        self.beta0 = math.atan2(d[1], d[0])
        self._check_opening_direction()

    # -- frames ------------------------------------------------------------------------------------------
    @staticmethod
    def _yaw(R: np.ndarray, axis: np.ndarray) -> float:
        v = R @ axis
        return math.atan2(v[1], v[0])

    def planar(self, T_root_obj: np.ndarray) -> tuple[float, float, float]:
        return (float(T_root_obj[0, 3]), float(T_root_obj[1, 3]), self._yaw(T_root_obj[:3, :3], np.array([1.0, 0.0, 0.0])))

    def T_root_obj(self, x) -> np.ndarray:
        T = np.eye(4)
        T[:3, :3] = Rz(x[2])
        T[:3, 3] = (x[0], x[1], self.z_obj)
        return T

    def hand_root(self, role: str, x) -> np.ndarray:
        return self.T_root_obj(x) @ self.hands[role].T_obj_hand

    def hand_coords(self, role: str, T_root_hand: np.ndarray) -> tuple[float, float, float]:
        """(r, phi, theta) of a hand pose: distance from the first-joint axis, yaw from the radial direction,
        and azimuth about the first joint (in that arm's link0 frame)."""
        hand = self.hands[role]
        rel = T_root_hand[:2, 3] - self.base_xy[role]
        theta_root = math.atan2(rel[1], rel[0])
        psi = self._yaw(T_root_hand[:3, :3], hand.axis_h)
        return float(np.linalg.norm(rel)), float(wrap(psi - theta_root)), float(wrap(theta_root - self.base_yaw[role]))

    def canonical_target(self, role: str, r: float, phi: float) -> np.ndarray:
        """The hand pose with coordinates (r, phi) at azimuth 0, in the arm's link0 frame (height and tilt as
        at the start pose)."""
        hand = self.hands[role]
        arm = self.arms[role]
        T_l0_nom = np.linalg.inv(arm.T_root_link0) @ self.hand_root(role, self.x_nominal)
        R_nom = T_l0_nom[:3, :3]
        psi_nom = self._yaw(R_nom, hand.axis_h)
        R_tilt = Rz(-psi_nom) @ R_nom
        T = np.eye(4)
        T[:3, :3] = Rz(phi) @ R_tilt
        T[:3, 3] = (r, 0.0, T_l0_nom[2, 3])
        return T

    def wrench_link0(self, role: str, T_l0_hand: np.ndarray) -> np.ndarray:
        R = T_l0_hand[:3, :3]
        w = self.hands[role].wrench_hand
        return np.r_[R @ w[:3], R @ w[3:]]

    # -- eq. 10, intrinsic part ---------------------------------------------------------------------------
    def intrinsic_ok(self, role: str, q: np.ndarray, T_l0_hand: np.ndarray) -> tuple[bool, dict]:
        arm = self.arms[role]
        sig = arm.sigma_min(q)
        tau = arm.torque_ratio(q, self.wrench_link0(role, T_l0_hand))
        limits = arm.within_limits(q, skip_first=True, margin=self.joint_margin)
        return bool(limits and sig > SIGMA0 and tau < arm.eta), {"sigma_min": sig, "torque_ratio": tau}

    # -- condition (iii): the handle stays reachable while the appliance opens -----------------------------
    def _check_opening_direction(self):
        x = self.x_nominal
        h0 = self.handle_obj
        h1 = (self.opening_motion(0.2 * self.goal_max) @ np.r_[h0, 1.0])[:3]
        moved = self.T_root_obj(x)[:3, :3] @ (h1 - h0)
        if moved[0] <= 0.0:  # the robots stand at +x: opening must bring the handle toward them
            raise ValueError(f"{self.name}: opening moves the handle away from the robots, check the joint sign")

    def opening_motion(self, opening: float) -> np.ndarray:
        """4x4 rigid motion of the moving part (appliance frame) for an opening of ``opening`` (rad or m)."""
        q = self.open_sign * opening
        M = np.eye(4)
        if self.moving_type == "revolute":
            R = rot_axis(self.axis_obj, q)
            M[:3, :3] = R
            M[:3, 3] = self.anchor_obj - R @ self.anchor_obj
        else:
            M[:3, 3] = q * self.axis_obj / np.linalg.norm(self.axis_obj)
        return M

    def handle_reachable(self, x, q_task: np.ndarray) -> tuple[bool, float]:
        """Condition (iii). Returns (ok, largest grasp rotation used)."""
        arm = self.arms["task"]
        T_obj_hand = self.hands["task"].T_obj_hand
        q = q_task.copy()
        used = 0.0
        thetas = [0.0] + [s * k * math.radians(10.0) for k in range(1, 5) for s in (1, -1)]
        for opening in np.linspace(0.0, self.goal_max, OPENING_STATES)[1:]:
            M = self.opening_motion(opening)
            h = (M @ np.r_[self.handle_obj, 1.0])[:3]
            bar = M[:3, :3] @ self.bar_axis_obj
            found = False
            for th in thetas:
                if abs(th) > THETA_MAX + 1e-9:
                    continue
                G = np.eye(4)
                G[:3, :3] = rot_axis(bar, th)
                G[:3, 3] = h - G[:3, :3] @ h
                T_root = self.T_root_obj(x) @ M @ G @ T_obj_hand
                T_l0 = np.linalg.inv(arm.T_root_link0) @ T_root
                q_new, ok = arm.ik_link0(T_l0, q)
                if not ok or not arm.within_limits(q_new, margin=self.joint_margin):
                    continue
                if arm.sigma_min(q_new) <= 1e-3 or arm.torque_ratio(q_new, None) >= arm.eta:
                    continue
                q, found, used = q_new, True, max(used, abs(th))
                break
            if not found:
                return False, used
        return True, used

    # -- clearance (coarse) ---------------------------------------------------------------------------------
    def clearance(self, x, q: dict[str, np.ndarray]) -> tuple[float, str]:
        """Smallest clearance (m) between the arm links (spheres of LINK_RADIUS) and the table, the appliance's
        bounding box, and the other arm; the hands' intended contacts are excluded."""
        T_obj_root = np.linalg.inv(self.T_root_obj(x))
        worst, what = np.inf, ""
        pts = {}
        for role in ("task", "support"):
            p = self.arms[role].link_points_root(q[role])
            pts[role] = p
            # skip the base (it stands on its mount) and the hand, which touches the appliance; on the task arm also
            # the wrist (joint 6 -> flange), which wraps the handle next to the intended contact (checked in sim)
            links = p[3:-7] if role == "task" else p[3:-4]
            # table top (only over the table)
            over = links[:, 0] < L.TABLE_FRONT_X + LINK_RADIUS
            if over.any():
                d = float((links[over, 2] - L.TABLE_TOP_Z).min() - LINK_RADIUS)
                if d < worst:
                    worst, what = d, f"{role} arm - table"
            # appliance bounding box
            local = (T_obj_root[:3, :3] @ links.T).T + T_obj_root[:3, 3]
            gap = np.maximum(self.box_min - local, 0.0) + np.maximum(local - self.box_max, 0.0)
            d = float(np.linalg.norm(gap, axis=1).min() - LINK_RADIUS)
            if d < worst:
                worst, what = d, f"{role} arm - appliance"
        diff = pts["task"][:, None, :] - pts["support"][None, :, :]
        d = float(np.linalg.norm(diff, axis=2).min() - 2 * LINK_RADIUS)
        if d < worst:
            worst, what = d, "arm - arm"
        return worst, what

    # -- one placement ------------------------------------------------------------------------------------
    def solve_hand(self, role: str, x, seed: np.ndarray) -> tuple[bool, np.ndarray, dict]:
        """Configuration of one hand at placement ``x`` (Proposition 1: IK at azimuth 0, then shift joint 1)."""
        T_root = self.hand_root(role, x)
        r, phi, theta = self.hand_coords(role, T_root)
        target = self.canonical_target(role, r, phi)
        q, ok = self.arms[role].ik_link0(target, seed, free_first=True)
        if not ok:
            return False, q, {"reason": "ik"}
        good, info = self.intrinsic_ok(role, q, target)
        info.update(r=r, phi=phi, theta=theta)
        q = q.copy()
        q[0] += theta
        if not good:
            info["reason"] = "intrinsic"
            return False, q, info
        return True, q, info

    def evaluate(self, x, seeds: dict[str, np.ndarray] | None = None, check_handle: bool = True) -> PlacementResult:
        reasons, margins, q = [], {}, {}
        for role in ("task", "support"):
            seed = self._canonical_seed(role) if seeds is None else seeds[role]
            ok, q[role], info = self.solve_hand(role, x, seed)
            margins.update({f"{role}_{k}": v for k, v in info.items() if isinstance(v, float)})
            if not ok:
                reasons.append(f"{role}: {info.get('reason')}")
                continue
            arm = self.arms[role]
            if not arm.within_limits(q[role], margin=self.joint_margin):
                reasons.append(f"{role}: joint 1 out of range")
        if not reasons:
            d, what = self.clearance(x, q)
            margins["clearance"] = d
            if d <= D_MIN:
                reasons.append(f"clearance {1000 * d:.0f} mm ({what})")
        if not reasons and check_handle:
            ok, used = self.handle_reachable(x, q["task"])
            margins["grasp_rotation_deg"] = math.degrees(used)
            if not ok:
                reasons.append("handle leaves the task arm's workspace while opening")
        return PlacementResult(not reasons, tuple(float(v) for v in x), q, reasons, margins)

    def _canonical_seed(self, role: str) -> np.ndarray:
        """The shipped start configuration, rotated back to azimuth 0."""
        hand = self.hands[role]
        _, _, theta = self.hand_coords(role, self.hand_root(role, self.x_nominal))
        q = hand.q_nominal.copy()
        q[0] -= theta
        return q

    # -- Theorem 1 quantities ----------------------------------------------------------------------------
    def pair_geometry(self) -> dict:
        """d_h, alpha_t, alpha_s and the object-frame direction of the line task hand -> support hand."""
        Pt = self.hands["task"].T_obj_hand
        Ps = self.hands["support"].T_obj_hand
        d = Ps[:2, 3] - Pt[:2, 3]
        gamma_o = math.atan2(d[1], d[0])
        alpha = {role: float(wrap(self._yaw(self.hands[role].T_obj_hand[:3, :3], self.hands[role].axis_h) - gamma_o))
                 for role in ("task", "support")}
        return {"d_h": float(np.linalg.norm(d)), "alpha_t": alpha["task"], "alpha_s": alpha["support"], "gamma_o": gamma_o,
                "p_t_obj": Pt[:2, 3].copy()}


@dataclass
class ReachableSet:
    """F_a of one arm on an (r, phi) grid: feasibility and one canonical configuration (azimuth 0) per cell."""

    role: str
    r: np.ndarray
    phi: np.ndarray
    ok: np.ndarray       # bool [len(r), len(phi)]
    q: np.ndarray        # [len(r), len(phi), 7], NaN where not ok

    def cell(self, r: float, phi: float) -> tuple[int, int] | None:
        i = int(round((r - self.r[0]) / (self.r[1] - self.r[0])))
        j = int(round((wrap(phi - self.phi[0])) / (self.phi[1] - self.phi[0])))
        if 0 <= i < len(self.r) and 0 <= j < len(self.phi):
            return i, j
        return None

    def contains(self, r: float, phi: float) -> bool:
        c = self.cell(r, phi)
        return c is not None and bool(self.ok[c])

    def save(self, path):
        np.savez_compressed(path, role=self.role, r=self.r, phi=self.phi, ok=self.ok, q=self.q)

    @classmethod
    def load(cls, path) -> "ReachableSet":
        d = np.load(path)
        return cls(str(d["role"]), d["r"], d["phi"], d["ok"], d["q"])


def reachable_set(problem: PlacementProblem, role: str, dr: float = 0.01, dphi: float = math.radians(2.0),
                  r_span: float = 0.25, phi_span: float = math.radians(60.0)) -> ReachableSet:
    """F_a around the start pose: flood fill over the (r, phi) grid from the start pose's cell, each cell solved
    by IK seeded from a solved neighbour (keeps one elbow branch), and tested with the intrinsic conditions."""
    r0, phi0, _ = problem.hand_coords(role, problem.hand_root(role, problem.x_nominal))
    r = r0 + np.arange(-round(r_span / dr), round(r_span / dr) + 1) * dr
    phi = phi0 + np.arange(-round(phi_span / dphi), round(phi_span / dphi) + 1) * dphi
    ok = np.zeros((len(r), len(phi)), dtype=bool)
    tried = np.zeros_like(ok)
    q = np.full((len(r), len(phi), 7), np.nan)
    i0, j0 = len(r) // 2, len(phi) // 2
    arm = problem.arms[role]
    seed0 = problem._canonical_seed(role)
    queue = deque([(i0, j0, seed0)])
    tried[i0, j0] = True
    while queue:
        i, j, seed = queue.popleft()
        target = problem.canonical_target(role, r[i], phi[j])
        qi, conv = arm.ik_link0(target, seed, free_first=True)
        if not conv:
            continue
        good, _ = problem.intrinsic_ok(role, qi, target)
        if not good:
            continue
        ok[i, j], q[i, j] = True, qi
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            a, b = i + di, j + dj
            if 0 <= a < len(r) and 0 <= b < len(phi) and not tried[a, b]:
                tried[a, b] = True
                queue.append((a, b, qi))
    return ReachableSet(role, r, wrap(phi), ok, q)


def closed_form_placements(problem: PlacementProblem, sets: dict[str, ReachableSet], stride: int = 3) -> list[dict]:
    """Eq. 13-15: for every ``stride``-th cell (r_t, phi_t) of F_t and every radius r_s of F_s, solve eq. 15
    for omega_s (both signs), keep the solutions with (r_s, omega_s + alpha_s) in F_s, and return the
    placements they define (before the first-joint ranges, the clearance and condition (iii))."""
    g = problem.pair_geometry()
    d_h, a_t, a_s = g["d_h"], g["alpha_t"], g["alpha_s"]
    Ft, Fs = sets["task"], sets["support"]
    rs_values = Fs.r[Fs.ok.any(axis=1)]
    out = []
    for i in range(0, len(Ft.r), stride):
        for j in range(0, len(Ft.phi), stride):
            if not Ft.ok[i, j]:
                continue
            r_t, phi_t = Ft.r[i], Ft.phi[j]
            w_t = phi_t - a_t
            w = d_h + r_t * np.exp(-1j * w_t)
            if abs(w) < 1e-9:
                continue
            for r_s in rs_values:
                c = (abs(w) ** 2 + r_s ** 2 - problem.b ** 2) / (2 * abs(w) * r_s)
                if abs(c) > 1.0:
                    continue
                for sign in (1.0, -1.0):
                    w_s = -np.angle(w) + sign * math.acos(c)
                    phi_s = float(wrap(w_s + a_s))
                    if not Fs.contains(r_s, phi_s):
                        continue
                    gamma = problem.beta0 - np.angle(w - r_s * np.exp(-1j * w_s))
                    theta_t = gamma - w_t  # azimuth of the task hand (root frame) about its base
                    P_t = problem.base_xy["task"] + r_t * np.array([math.cos(theta_t), math.sin(theta_t)])
                    yaw = float(wrap(gamma - g["gamma_o"]))  # turns the object-frame line t->s onto gamma
                    p = P_t - Rz(yaw)[:2, :2] @ g["p_t_obj"]
                    out.append({"x": (float(p[0]), float(p[1]), yaw), "r_t": float(r_t), "phi_t": float(phi_t),
                                "r_s": float(r_s), "phi_s": phi_s})
    return out


def sample_region(problem: PlacementProblem, n: int, half_widths=(0.08, 0.08, math.radians(15.0)), seed: int = 0,
                  max_tries: int | None = None, check_handle: bool = True):
    """Draw placements uniformly in a box around the nominal one and keep those in W. Returns (accepted
    results, number tried). Configurations of neighbouring placements are seeded from the nominal one."""
    rng = np.random.default_rng(seed)
    hw = np.asarray(half_widths, dtype=float)
    accepted, tried = [], 0
    max_tries = max_tries or 20 * n
    while len(accepted) < n and tried < max_tries:
        tried += 1
        x = np.asarray(problem.x_nominal) + rng.uniform(-hw, hw)
        res = problem.evaluate(tuple(x), check_handle=check_handle)
        if res.ok:
            accepted.append(res)
    return accepted, tried
