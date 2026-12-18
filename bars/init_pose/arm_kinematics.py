"""Kinematics and statics of one Franka arm of the bench, with pinocchio (CPU, no Isaac).

Used by the placement region (paper App. D.1.3) for the arm-feasibility test of eq. 10:

    q_min < q < q_max,   FK(q) = T,   sigma_min(J(q)) > sigma0,   |J(q)^T F + g(q)|_i < eta tau_i^max

Frames: pinocchio works in the arm's ``link0`` frame; ``T_root_link0`` places it in the robot root frame of
``bars.layout``. The control frame of the hand (the OSC body of the simulation) is fixed on the flange
(``link8``) by ``F_T_hand``. The hand and its adapter are added to the last link as a rigid load, with the
mass and centre of mass entered in the robot's Desk (the same numbers the real arms use).

The FK of these URDFs matches the simulation to < 0.01 mm at the shipped start poses
(``scripts/placement/2_reachable_sets.py`` re-checks it every run).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..paths import ROBOT_DIR

GRAVITY = 9.81


@dataclass
class HandLoad:
    """Hand + adapter as one rigid body on the flange: mass (kg), centre of mass and inertia diagonal in the
    flange frame (m, kg m^2)."""

    mass: float
    com: tuple[float, float, float]
    inertia_diag: tuple[float, float, float]


# Desk end-effector loads of the two arms (scale weight, CoM from the meshes); docs/real_robot.md
TASK_HAND_LOAD = HandLoad(1.297, (0.0075, -0.0158, 0.1012), (0.00793, 0.00550, 0.00291))      # FR3: XHand1 + adapter
SUPPORT_HAND_LOAD = HandLoad(1.149, (-0.0036, -0.0092, 0.0899), (0.00617, 0.00615, 0.00182))  # Panda: Inspire + bracket


@dataclass
class ArmModel:
    """One arm: URDF kinematics + hand load + the two frames that place it on the bench."""

    urdf: str                      # file name in assets/robots/urdf
    flange: str                    # flange frame name in the URDF (link8)
    T_root_link0: np.ndarray       # 4x4, arm base in the robot root frame
    F_T_hand: np.ndarray           # 4x4, hand control frame on the flange
    load: HandLoad
    eta: float                     # torque margin of eq. 10 (0.85 task arm, 0.9 support arm)
    model: object = field(init=False, repr=False)
    data: object = field(init=False, repr=False)

    def __post_init__(self):
        import pinocchio as pin

        self._pin = pin
        self.T_root_link0 = np.asarray(self.T_root_link0, dtype=float)
        self.F_T_hand = np.asarray(self.F_T_hand, dtype=float)
        model = pin.buildModelFromUrdf(str(ROBOT_DIR / "urdf" / self.urdf))
        flange_id = model.getFrameId(self.flange)
        flange = model.frames[flange_id]
        # the hand load, rigidly on the last joint, placed at the flange
        com_in_joint = flange.placement.act(np.asarray(self.load.com, dtype=float))
        R = flange.placement.rotation
        inertia = pin.Inertia(self.load.mass, com_in_joint, R @ np.diag(self.load.inertia_diag) @ R.T)
        model.appendBodyToJoint(flange.parent, inertia, pin.SE3.Identity())
        # the hand control frame as a pinocchio frame, so the Jacobian is taken there
        F_T_hand = pin.SE3(self.F_T_hand[:3, :3], self.F_T_hand[:3, 3])
        self.hand_frame = model.addFrame(
            pin.Frame("hand", flange.parent, flange_id, flange.placement * F_T_hand, pin.FrameType.OP_FRAME)
        )
        model.gravity.linear = np.array([0.0, 0.0, -GRAVITY])  # link0 z is vertical on the bench
        self.model, self.data = model, model.createData()
        self.lower = model.lowerPositionLimit.copy()
        self.upper = model.upperPositionLimit.copy()
        self.tau_max = model.effortLimit.copy()

    # -- kinematics (link0 frame) ------------------------------------------------------------------
    def fk_link0(self, q: np.ndarray) -> np.ndarray:
        pin = self._pin
        pin.framesForwardKinematics(self.model, self.data, q)
        return self.data.oMf[self.hand_frame].homogeneous.copy()

    def fk(self, q: np.ndarray) -> np.ndarray:
        """Hand control frame in the robot root frame."""
        return self.T_root_link0 @ self.fk_link0(q)

    def jacobian_link0(self, q: np.ndarray) -> np.ndarray:
        """6x7 geometric Jacobian at the hand control frame, axes of link0 (linear m/s, angular rad/s)."""
        pin = self._pin
        pin.computeJointJacobians(self.model, self.data, q)
        pin.framesForwardKinematics(self.model, self.data, q)
        return pin.getFrameJacobian(self.model, self.data, self.hand_frame, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED).copy()

    def sigma_min(self, q: np.ndarray) -> float:
        return float(np.linalg.svd(self.jacobian_link0(q), compute_uv=False)[-1])

    def gravity(self, q: np.ndarray) -> np.ndarray:
        """Joint torque that holds the arm and the hand load against gravity."""
        return self._pin.computeGeneralizedGravity(self.model, self.data, q).copy()

    def static_torque(self, q: np.ndarray, wrench_link0: np.ndarray | None) -> np.ndarray:
        """tau = J^T F + g(q): the torque that holds the pose while the hand exerts ``wrench_link0`` (force N,
        moment Nm about the hand point, link0 axes) on its surroundings."""
        tau = self.gravity(q)
        if wrench_link0 is not None:
            tau = tau + self.jacobian_link0(q).T @ wrench_link0
        return tau

    def torque_ratio(self, q: np.ndarray, wrench_link0: np.ndarray | None) -> float:
        """max_i |tau_i| / tau_i^max over the loaded case and the unloaded case (eq. 10 needs both < eta)."""
        loaded = np.abs(self.static_torque(q, wrench_link0)) / self.tau_max
        unloaded = np.abs(self.gravity(q)) / self.tau_max
        return float(max(loaded.max(), unloaded.max()))

    def within_limits(self, q: np.ndarray, skip_first: bool = False, margin: float = 0.0) -> bool:
        lo, hi = self.lower + margin, self.upper - margin
        if skip_first:
            return bool(np.all(q[1:] > lo[1:]) and np.all(q[1:] < hi[1:]))
        return bool(np.all(q > lo) and np.all(q < hi))

    # -- inverse kinematics (link0 frame) ----------------------------------------------------------
    def ik_link0(self, T_target: np.ndarray, q_seed: np.ndarray, iters: int = 300, tol_pos: float = 1e-5,
                 tol_rot: float = 1e-4, damping: float = 1e-4, posture_gain: float = 0.05,
                 free_first: bool = False) -> tuple[np.ndarray, bool]:
        """Damped least squares on the 6-D pose error with a small pull toward ``q_seed`` in the null space
        (keeps the redundant elbow on the seed's branch). Joint limits are enforced by clamping; with
        ``free_first`` the first joint is not clamped (its range is checked later, after the shift of
        Proposition 1)."""
        pin = self._pin
        target = pin.SE3(T_target[:3, :3], T_target[:3, 3])
        q = q_seed.copy()
        lo, hi = self.lower.copy(), self.upper.copy()
        if free_first:
            lo[0], hi[0] = -10.0, 10.0
        for _ in range(iters):
            pin.framesForwardKinematics(self.model, self.data, q)
            current = self.data.oMf[self.hand_frame]
            err_local = pin.log6(current.actInv(target)).vector  # in the hand frame
            R = current.rotation
            err = np.r_[R @ err_local[:3], R @ err_local[3:]]    # link0 axes
            if np.linalg.norm(err[:3]) < tol_pos and np.linalg.norm(err[3:]) < tol_rot:
                return q, True
            J = self.jacobian_link0(q)
            JJt = J @ J.T + damping * np.eye(6)
            J_pinv = J.T @ np.linalg.solve(JJt, np.eye(6))
            null = np.eye(7) - J_pinv @ J
            dq = J_pinv @ err + null @ (posture_gain * (q_seed - q))
            q = np.clip(q + dq, lo, hi)
        pin.framesForwardKinematics(self.model, self.data, q)
        current = self.data.oMf[self.hand_frame]
        err = pin.log6(current.actInv(target)).vector
        return q, bool(np.linalg.norm(err[:3]) < 10 * tol_pos and np.linalg.norm(err[3:]) < 10 * tol_rot)

    # -- crude clearance model (spheres along the links) --------------------------------------------
    def link_points_root(self, q: np.ndarray, per_segment: int = 3) -> np.ndarray:
        """Points along the arm (joint origins and points between them), robot root frame. With a radius of
        ``LINK_RADIUS`` they bound the Franka links; used only as a coarse clearance check."""
        pin = self._pin
        pin.forwardKinematics(self.model, self.data, q)
        origins = [self.data.oMi[j].translation for j in range(1, self.model.njoints)]
        pin.framesForwardKinematics(self.model, self.data, q)
        origins.append(self.data.oMf[self.hand_frame].translation)
        pts = []
        for a, b in zip(origins[:-1], origins[1:]):
            for s in np.linspace(0.0, 1.0, per_segment, endpoint=False):
                pts.append(a + s * (b - a))
        pts.append(origins[-1])
        pts = np.asarray(pts)
        return (self.T_root_link0[:3, :3] @ pts.T).T + self.T_root_link0[:3, 3]


LINK_RADIUS = 0.075  # m, bounds the Franka link cross-sections (link 4 elbow is the widest, ~0.07)


def bench_arms(frames: dict) -> dict[str, ArmModel]:
    """The two arms of the bench from an ``configs/placement/<object>_frames.json`` dictionary."""
    hands = frames["hands"]
    arms = {}
    for side, role, urdf, flange, load, eta in (
        ("left", "task", "fr3_arm.urdf", "fr3_link8", TASK_HAND_LOAD, 0.85),
        ("right", "support", "fer_arm.urdf", "fer_link8", SUPPORT_HAND_LOAD, 0.90),
    ):
        a = frames["arms"][side]
        T_root_l8 = np.asarray(a["T_root_link8"])
        F_T_hand = np.linalg.inv(T_root_l8) @ np.asarray(hands[role]["T_root"])
        arms[role] = ArmModel(urdf=urdf, flange=flange, T_root_link0=np.asarray(a["T_root_link0"]), F_T_hand=F_T_hand,
                              load=load, eta=eta)
    return arms
