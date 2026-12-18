"""BARS task: bimanual opening of a free-standing appliance, starting from contact.

The task hand (left, FR3 + XHand) already holds the handle and the support hand (right, Panda + Inspire)
rests on the appliance. The policy has to bring the door (drawer) to a sampled goal without the fingers
slipping, the palm skidding, or the appliance being dragged across the table. The latch releases at
F_res = rho * F_slip, where F_slip is what the unsupported appliance resists on its own; rho > 1 needs
the support arm.

`BarsEnvCfg` is the microwave; `FridgeEnvCfg` / `AirfryerEnvCfg` re-point it at the other appliances.
The `*PoseNoiseEnvCfg` variants add an appliance placement error at reset (off in the paper's setting).
"""

import math

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.controllers.operational_space_cfg import OperationalSpaceControllerCfg
from isaaclab.envs import ManagerBasedRLEnvCfg, ViewerCfg
from isaaclab.envs.mdp.actions.actions_cfg import OperationalSpaceControllerActionCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, FrameTransformerCfg, OffsetCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

from .. import layout as L
from .. import objects as A
from ..paths import OBJECTS_DIR
from . import mdp
from .robot import (
    ARM_JOINTS, FINGER_SENSORS, PULL_ARM_JOINTS, PULL_EE_BODY, PULL_FT_BODIES, PULL_GRIP_JOINTS,
    PULL_HAND_JOINTS, PULL_THUMB_GRIP_JOINTS, PULL_WRIST_BODY, FRANKA_BIMANUAL_CFG, ROBOT_CONTACT_BODY_LIST,
    SUPPORT_ARM_JOINTS, SUPPORT_CONTACT_BODIES, SUPPORT_CONTACT_BODY_LIST, SUPPORT_HAND_JOINTS, SUPPORT_PALM_BODY,
    SUPPORT_PRESS_AXIS, SUPPORT_TACTILE_PADS, THUMB_SENSOR, TIP_LINKS, TIP_SENSORS,
)

SIM_DT, DECIMATION = 1 / 120, 4  # 30 Hz control
STEP_DT = SIM_DT * DECIMATION
DOOR_OPEN_SIGN = -1.0  # opening drives the joint negative (all three appliances)
DOOR_PULL_AXIS_B = (0.0, -1.0, 0.0)  # handle travel direction in the moving link's frame (all three)
LATCH_DWELL_S = 0.15  # the pull must stay above F_res this long (a grip transient does not)
OBJECT_WELD_PATH = "/World/envs/env_{env_id}/object_weld"
CONTACT_FORCE_THRESHOLD = 1.0  # N that counts as a finger on the bar
FRIDGE_THUMB_GRASP = False  # fridge: thumb closes with the grip and counts in the success test
SUCCESS_POS_TOL = 0.03  # m of peak appliance drift a success may have
BODY_POS_SCALE = 0.05  # m, c_body normalisation
BODY_ROT_SCALE = math.radians(5.0)
MARGIN_KAPPA = 0.7  # c_margin starts charging at 70 % of the base's friction cone
MARGIN_WINDOW = 6  # steps u3 is averaged over (50 ms)
GRIP_FORCE_MAX = 50.0
GRIP_SAFETY_MARGIN = 5.0
PULL_FORCE_SCALE = 1.4  # x F_slip that saturates r_pull
BRACE_PULL_FORCE_MIN = 0.4  # x F_slip: r_brace's "the other arm is pulling" gate
BRACE_SUPPORT_FORCE_MIN = 5.0  # N: a press, not a graze (also the press floor in `BarsEnv.step`)
MU_DEFAULTS = (A.MU_FINGERTIP, A.MU_PALM, A.MW_MU_GROUND)

MARGIN_PARAMS = {
    "tip_sensors": TIP_SENSORS,
    "tip_bodies": TIP_LINKS,
    "hand_friction_sensor": "object_hand_contact",
    "demand_sensors": ["door_robot_contact", "object_robot_contact"],
    "ground_sensor": "object_table_contact",
    "mu_defaults": MU_DEFAULTS,
}


def _hinge() -> SceneEntityCfg:
    return SceneEntityCfg("object", joint_names=[A.MW_JOINT])


def _door() -> SceneEntityCfg:
    return SceneEntityCfg("object", body_names=[A.MW_DOOR])


def _grasp() -> dict:
    """The shaping gate's grasp test (`mdp.contacts_held`)."""
    return {"threshold": CONTACT_FORCE_THRESHOLD, "finger_sensors": FINGER_SENSORS}


def _success_params() -> dict:
    """One definition of success, shared by the reward bonus, the termination and the curriculum.
    ``thumb_sensor=""`` is the four-finger hook test."""
    return {
        "tolerance": A.DOOR_GOAL_TOL,
        "vel_tolerance": A.DOOR_GOAL_VEL_TOL,
        "asset_cfg": _hinge(),
        "object_cfg": SceneEntityCfg("object"),
        "pos_tolerance": SUCCESS_POS_TOL,
        "rot_tolerance": BODY_ROT_SCALE,
        "thumb_sensor": "",
        "margin_params": MARGIN_PARAMS,
        **_grasp(),
    }


##
# Curriculum: uniform rho
##


@configclass
class ResistanceCfg:
    """Hinge drag sampling ranges, see `mdp.resistance_magnitude`."""

    peak_torque: tuple[float, float] = (0.0, 0.0)
    peak_angle: tuple[float, float] = (0.05, 0.05)
    sharpness: tuple[float, float] = (0.10, 0.10)
    residual_torque: tuple[float, float] = (0.0, 0.0)


@configclass
class StageCfg:
    """One curriculum stage, applied wholesale by `mdp.StageScheduler`."""

    free_fraction: float = 1.0  # P(free base) per episode; the rest are welded to the table
    promote_at: float = 0.8  # success rate over free-base episodes that promotes
    rho_range: tuple[float, float] = (0.0, 0.0)  # rho = F_res / F_slip, per episode ((0, 0) = free hinge)
    resistance: ResistanceCfg = ResistanceCfg()
    mu_b_range: tuple[float, float] | None = None  # absolute worktop mu per env (else friction_scale x nominal)
    object_mass: tuple[float, float] = (A.MW_MASS, A.MW_MASS)  # cabinet body mass per env
    friction_scale: tuple[float, float] = (1.0, 1.0)  # scale on every nominal mu, per env
    observation_noise: float = 0.0  # scales the force/tactile noise bands
    safety_weights: float = 1.0  # scales c_margin, c_overgrip, c_offaxis
    brace_weight: float = 1.0  # scales r_brace


def _drag(low: float, high: float) -> ResistanceCfg:
    """Constant drag in Nm (N for a drawer): sharpness far wider than the swing makes exp(...) ~ 1."""
    return ResistanceCfg(peak_torque=(low, high), peak_angle=(0.0, 0.0), sharpness=(10.0, 10.0), residual_torque=(0.0, 0.0))


def uniform_stages(mass: float, drag_scale: float = 1.0) -> tuple[StageCfg, ...]:
    """The uniform rho curriculum (6 stages).

    0     welded appliance, free hinge, nothing randomized (reward/margin sign check)
    1-4   welded -> free ramp, mixed per episode, rho < 1 (one arm's worth of load)
    5     final: free base, rho ~ U(0.4, 2.0), full drag and sensor noise
    """
    randomized = {"friction_scale": A.MU_SCALE, "mu_b_range": A.MU_B_RANGE, "object_mass": (0.85 * mass, 1.15 * mass)}
    return (
        StageCfg(free_fraction=0.0, promote_at=0.7, safety_weights=0.0, brace_weight=0.0, object_mass=(mass, mass)),
        *(
            StageCfg(
                free_fraction=fraction,
                promote_at=bar,
                rho_range=(0.1, 0.5),
                resistance=_drag(0.05 * drag_scale, 0.20 * drag_scale),
                safety_weights=0.5,
                **randomized,
            )
            for fraction, bar in ((0.25, 0.30), (0.50, 0.50), (0.75, 0.70), (1.00, 0.80))
        ),
        StageCfg(
            promote_at=0.8,
            rho_range=(0.40, 2.00),
            resistance=_drag(0.20 * drag_scale, 1.50 * drag_scale),
            observation_noise=1.0,
            **randomized,
        ),
    )


@configclass
class CurriculumCfg:
    stages = CurrTerm(func=mdp.StageScheduler, params={"stages": uniform_stages(A.MW_MASS), "window": 0})


##
# Scene
##


def _appliance(usd: tuple[str, ...], joint: str, pos, scale=(1.0, 1.0, 1.0), effort=200.0, damping=2.0) -> ArticulationCfg:
    """A free-standing appliance: root NOT fixed (stage 0 welds it with a switchable joint instead)."""
    return ArticulationCfg(
        prim_path="/World/envs/env_.*/object",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(OBJECTS_DIR.joinpath(*usd)),
            scale=scale,
            activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                max_linear_velocity=5.0, max_angular_velocity=10.0, max_depenetration_velocity=1.0
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(fix_root_link=False),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=pos, rot=(math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4)), joint_pos={".*": 0.0}
        ),
        # a free joint with a little damping; the latch is the fixed joint, not a drive
        actuators={"door": ImplicitActuatorCfg(joint_names_expr=[joint], effort_limit_sim=effort, stiffness=0.0, damping=damping)},
    )


def _door_contact(moving: str) -> ContactSensorCfg:
    """The latch's pull sensor: unfiltered, 12-step (100 ms) history as a low-pass."""
    return ContactSensorCfg(prim_path="{ENV_REGEX_NS}/object/" + moving, update_period=0.0, history_length=12)


def _ground_contact(root: str, ground: str = "table", **kwargs) -> ContactSensorCfg:
    """m3's cabinet-worktop contact, with friction."""
    return ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/object/" + root,
        filter_prim_paths_expr=["{ENV_REGEX_NS}/" + ground],
        update_period=0.0,
        history_length=1,
        track_friction_forces=True,
        **kwargs,
    )


def _handle_frame(root: str, moving: str, offset) -> FrameTransformerCfg:
    """Grip-bar centre on the moving link; its z is the bar axis."""
    return FrameTransformerCfg(
        prim_path="{ENV_REGEX_NS}/object/" + root,
        target_frames=[
            FrameTransformerCfg.FrameCfg(prim_path="{ENV_REGEX_NS}/object/" + moving, name="handle", offset=OffsetCfg(pos=offset))
        ],
    )


@configclass
class SceneCfg(InteractiveSceneCfg):
    robot: ArticulationCfg = FRANKA_BIMANUAL_CFG
    object: ArticulationCfg = _appliance(A.MW_USD, A.MW_JOINT, A.MW_SPAWN)
    door_contact = _door_contact(A.MW_DOOR)
    # the left wrist F/T: contact on every body distal of the mount
    left_ft_contact = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/robot/" + PULL_FT_BODIES, update_period=0.0, history_length=12)
    table: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/table",
        spawn=sim_utils.CuboidCfg(
            size=(*L.TABLE_SIZE, L.TABLE_THICK),  # measured bench (bars.layout)
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            # "min" so the worktop's mu is the one that applies to whatever slides on it
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.3, dynamic_friction=0.25, friction_combine_mode="min"),
            activate_contact_sensors=True,  # m3's filtered contact needs reporting on both sides
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=L.TABLE_CENTER, rot=(1.0, 0.0, 0.0, 0.0)),
    )
    handle_frame = _handle_frame(A.MW_BODY, A.MW_DOOR, A.MW_HANDLE_OFFSET)
    # the two robot mounts (static, collide with the arms) and the floor; local shapes, no Nucleus assets
    mount_left = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/mount_left",
        spawn=sim_utils.CuboidCfg(size=L.MOUNT_SIZE, collision_props=sim_utils.CollisionPropertiesCfg()),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, -L.BASE_SPACING / 2.0, -L.MOUNT_TOP_M / 2.0 - 0.001)),
    )
    mount_right = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/mount_right",
        spawn=sim_utils.CuboidCfg(size=L.MOUNT_SIZE, collision_props=sim_utils.CollisionPropertiesCfg()),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, L.BASE_SPACING / 2.0, -L.MOUNT_TOP_M / 2.0 - 0.001)),
    )
    plane = AssetBaseCfg(
        prim_path="/World/floor",
        spawn=sim_utils.CuboidCfg(size=(200.0, 200.0, 0.02), collision_props=sim_utils.CollisionPropertiesCfg()),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -L.MOUNT_TOP_M - 0.01)),
        collision_group=-1,
    )
    sky_light = AssetBaseCfg(prim_path="/World/skyLight", spawn=sim_utils.DomeLightCfg(intensity=750.0))
    object_table_contact = _ground_contact(A.MW_BODY)

    def __post_init__(self):
        # Hand sensors, built from the appliance entries above so a subclass that swaps the
        # appliance gets them re-pointed for free. Filter lists must name one prim each.
        door, body = self.door_contact.prim_path, self.object_table_contact.prim_path
        for link, name in zip(TIP_LINKS, TIP_SENSORS):  # grasp test + m1: each pulling link vs the door
            setattr(self, name, ContactSensorCfg(
                prim_path="{ENV_REGEX_NS}/robot/" + link,
                filter_prim_paths_expr=[door],
                track_friction_forces=True,
                max_contact_data_count_per_prim=64,
            ))

        def robot_pairs(prim: str, bodies: list[str]) -> ContactSensorCfg:
            return ContactSensorCfg(
                prim_path=prim,
                filter_prim_paths_expr=["{ENV_REGEX_NS}/robot/" + b for b in bodies],
                update_period=0.0,
                history_length=1,
                track_friction_forces=True,
                # 64 overflowed (CUDA index assert) on the Franka rig's air fryer start pose; buffer size only
                max_contact_data_count_per_prim=256,
            )

        self.object_hand_contact = robot_pairs(body, SUPPORT_CONTACT_BODY_LIST)  # m2, read from the cabinet side
        self.door_robot_contact = robot_pairs(door, ROBOT_CONTACT_BODY_LIST)  # m3 demand: everything the robot
        self.object_robot_contact = robot_pairs(body, ROBOT_CONTACT_BODY_LIST)  # puts on door + cabinet
        self.right_pads_object_s = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/robot/" + SUPPORT_TACTILE_PADS, history_length=0)
        # the right wrist F/T, m2's normal and r_brace's press gate
        self.right_hand_object_s = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/robot/" + SUPPORT_CONTACT_BODIES, history_length=12)


##
# MDP
##


@configclass
class ObservationsCfg:
    """Asymmetric actor-critic: the actor gets ``policy`` (217-D), the critic ``policy + privileged`` (231-D)."""

    @configclass
    class PolicyCfg(ObsGroup):
        """What the real rig measures."""

        joint_pos = ObsTerm(func=mdp.joint_pos_rel, params={"asset_cfg": SceneEntityCfg("robot", joint_names=ARM_JOINTS)})
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, params={"asset_cfg": SceneEntityCfg("robot", joint_names=ARM_JOINTS)})
        ee_pose = ObsTerm(func=mdp.ee_pose_b, params={"body_names": [PULL_EE_BODY, SUPPORT_PALM_BODY]})
        pull_grip = ObsTerm(func=mdp.joint_pos_rel, params={"asset_cfg": SceneEntityCfg("robot", joint_names=PULL_HAND_JOINTS)})
        # noise bands start at 0; the stage sets them (`mdp.curriculum.NOISE_BANDS`)
        # wrist F/T as the real rig estimates it (load-model error + drift + 5 Hz lag + noise, zeroed at the episode
        # start); `error_scale` is set by the stage together with the noise band (0 = the ideal contact wrench)
        pull_wrist_ft = ObsTerm(
            func=mdp.RealWristWrench,
            params={"sensor_cfg": SceneEntityCfg("left_ft_contact"), "wrist_body": PULL_WRIST_BODY, "error_scale": 0.0,
                    # XHand 1.127 + adapter 0.170 kg (weighed); CoM from the meshes, in left_hand_link
                    "load_mass_kg": 1.297, "load_com_m": (-0.0158, 0.0076, -0.0762)},
            noise=Unoise(n_min=0.0, n_max=0.0),
            clip=(-200.0, 200.0),
        )
        pull_tactile = ObsTerm(
            func=mdp.tactile_force_b, params={"sensor_names": TIP_SENSORS}, noise=Unoise(n_min=0.0, n_max=0.0), clip=(-20.0, 20.0)
        )
        support_grip = ObsTerm(func=mdp.joint_pos_rel, params={"asset_cfg": SceneEntityCfg("robot", joint_names=SUPPORT_HAND_JOINTS)})
        support_wrist_ft = ObsTerm(
            func=mdp.RealWristWrench,
            params={"sensor_cfg": SceneEntityCfg("right_hand_object_s"), "wrist_body": SUPPORT_PALM_BODY, "error_scale": 0.0,
                    # Inspire FTP 0.869 + bracket 0.280 kg (weighed); CoM from the meshes, in right_base_link
                    "load_mass_kg": 1.149, "load_com_m": (-0.0036, -0.0092, 0.0779)},
            noise=Unoise(n_min=0.0, n_max=0.0),
            clip=(-200.0, 200.0),
        )
        support_tactile = ObsTerm(
            func=mdp.tactile_force_b,
            params={"sensor_names": ["right_pads_object_s"]},
            noise=Unoise(n_min=0.0, n_max=0.0),
            clip=(-200.0, 200.0),
        )
        door_progress = ObsTerm(func=mdp.door_progress, params={"asset_cfg": _hinge(), "open_sign": DOOR_OPEN_SIGN})
        door_goal = ObsTerm(func=mdp.door_goal_angle)
        door_goal_error = ObsTerm(func=mdp.door_goal_error, params={"asset_cfg": _hinge()})
        object_drift = ObsTerm(func=mdp.object_displacement_b, params={"asset_cfg": SceneEntityCfg("object")})
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True  # must stay on, or the stage noise bands are dropped
            self.concatenate_terms = True
            self.history_length = 0

    @configclass
    class PrivilegedCfg(ObsGroup):
        """Critic only: simulator state the actor cannot measure."""

        margins = ObsTerm(func=mdp.contact_margins, params={"margin_params": MARGIN_PARAMS})
        friction = ObsTerm(func=mdp.true_friction, params={"keys": ["fingertip", "palm", "ground"], "defaults": list(MU_DEFAULTS)})
        resistance = ObsTerm(func=mdp.true_resistance)
        latch = ObsTerm(func=mdp.true_latch_threshold)
        ground_force = ObsTerm(func=mdp.ground_contact_force, params={"sensor_cfg": SceneEntityCfg("object_table_contact")})

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True
            self.history_length = 0

    policy: PolicyCfg = PolicyCfg()
    privileged: PrivilegedCfg = PrivilegedCfg()


# Franka arms have 7 joints: a null-space posture term keeps the elbow at the episode's start posture
# (`mdp.PostureOSCAction`; the real controller must use the same law and gains).
NULLSPACE_KP = 10.0  # [1/s^2], joint-acceleration gain (torque = projected M @ acc)
NULLSPACE_ZETA = 1.0  # Kd = 2 * zeta * sqrt(Kp)


def _osc(joints, body, task_frame, force_axis, kp, position_scale, orientation_scale, wrench_scale):
    """Hybrid OSC: force control on the one axis ``force_axis`` points along, pose_rel on the other five,
    plus a null-space pull toward the start posture."""
    force = tuple(int(abs(v) > 0.5) for v in force_axis) + (0, 0, 0)
    return mdp.PostureOSCActionCfg(
        asset_name="robot",
        joint_names=joints,
        body_name=body,
        task_frame_rel_path=task_frame,
        controller_cfg=OperationalSpaceControllerCfg(
            target_types=["pose_rel", "wrench_abs"],
            motion_control_axes_task=tuple(1 - v for v in force),
            contact_wrench_control_axes_task=force,
            contact_wrench_stiffness_task=[0.1 * a for a in force],  # closed loop on the force axis
            impedance_mode="fixed",
            inertial_dynamics_decoupling=True,
            partial_inertial_dynamics_decoupling=True,  # the full inverse diverges on the closed chain
            gravity_compensation=False,  # robot spawns with gravity off
            motion_stiffness_task=(kp, kp, kp, 80.0, 80.0, 80.0),
            motion_damping_ratio_task=1.0,
            nullspace_control="position",
            nullspace_stiffness=NULLSPACE_KP,
            nullspace_damping_ratio=NULLSPACE_ZETA,
        ),
        position_scale=position_scale,
        orientation_scale=orientation_scale,
        wrench_scale=wrench_scale,
    )


@configclass
class ActionsCfg:
    """25-D at 30 Hz: [0:12] pull arm (dpose 6 + wrench 6), [12] grip, [13:25] support arm (dpose 6 + wrench 6)."""

    # task frame = the DOOR, so the force axis follows the handle's arc
    pull_dx = _osc(PULL_ARM_JOINTS, PULL_EE_BODY, f"object/{A.MW_DOOR}", DOOR_PULL_AXIS_B, 300.0, 0.01, 0.03,
                   A.PULL_CAP_FACTOR * A.MW_RELEASE_N)
    g_pull = mdp.GripActionCfg(asset_name="robot", joint_names=PULL_GRIP_JOINTS)
    # task frame = the palm, so the force axis is the palm normal
    support_dx = _osc(SUPPORT_ARM_JOINTS, SUPPORT_PALM_BODY, f"robot/{SUPPORT_PALM_BODY}", SUPPORT_PRESS_AXIS, 500.0, 0.005, 0.015,
                      A.MW_SUPPORT_PRESS_N)


@configclass
class RewardsCfg:
    """See `mdp.rewards`. margin/overgrip/offaxis and brace weights are scaled by the stage."""

    progress = RewTerm(func=mdp.door_progress_reward, weight=2.0, params={"asset_cfg": _hinge(), **_grasp()})
    pull_direction = RewTerm(
        func=mdp.pull_direction_reward,
        weight=0.02,
        params={
            "force_scale": PULL_FORCE_SCALE,
            "open_sign": DOOR_OPEN_SIGN,
            "asset_cfg": _hinge(),
            "sensor_cfg": SceneEntityCfg("left_ft_contact"),
            "door_cfg": _door(),
            "pull_axis_b": DOOR_PULL_AXIS_B,
            **_grasp(),
        },
    )
    settle = RewTerm(
        func=mdp.settle_reward,
        weight=0.02,
        params={"std": 2.0 * A.DOOR_GOAL_TOL, "vel_std": 4.0 * A.DOOR_GOAL_VEL_TOL, "asset_cfg": _hinge(), **_grasp()},
    )
    time = RewTerm(func=mdp.is_alive, weight=-0.003)
    body = RewTerm(
        func=mdp.body_cost,
        weight=-0.02,
        params={"pos_scale": BODY_POS_SCALE, "rot_scale": BODY_ROT_SCALE, "asset_cfg": SceneEntityCfg("object")},
    )
    margin = RewTerm(
        func=mdp.margin_cost, weight=-0.04, params={"kappa": MARGIN_KAPPA, "window": MARGIN_WINDOW, "margin_params": MARGIN_PARAMS}
    )
    overgrip = RewTerm(
        func=mdp.overgrip_cost,
        weight=-0.04,
        params={"force_max": GRIP_FORCE_MAX, "safety_margin": GRIP_SAFETY_MARGIN, "margin_params": MARGIN_PARAMS},
    )
    offaxis = RewTerm(
        func=mdp.offaxis_cost,
        weight=-0.04,
        params={
            "force_scale": A.MW_OFFAXIS_N,
            "sensor_cfg": SceneEntityCfg("left_ft_contact"),
            "door_cfg": _door(),
            "pull_axis_b": DOOR_PULL_AXIS_B,
        },
    )
    action_rate = RewTerm(func=mdp.action_cost, weight=-0.01)
    brace = RewTerm(
        func=mdp.brace_reward,
        weight=0.02,
        params={
            "displacement_std": SUCCESS_POS_TOL,
            "pull_force_min": BRACE_PULL_FORCE_MIN,
            "support_force_min": BRACE_SUPPORT_FORCE_MIN,
            "open_sign": DOOR_OPEN_SIGN,
            "door_vel_min": A.DOOR_GOAL_VEL_TOL,
            "sensor_cfg": SceneEntityCfg("left_ft_contact"),
            "door_cfg": _door(),
            "hinge_cfg": _hinge(),
            "pull_axis_b": DOOR_PULL_AXIS_B,
            "asset_cfg": SceneEntityCfg("object"),
            "margin_params": MARGIN_PARAMS,
            **_grasp(),
        },
    )
    success = RewTerm(func=mdp.door_goal_reached, weight=10.0, params=_success_params())


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    success = DoneTerm(func=mdp.door_at_goal, params=_success_params())
    hand_overloaded = DoneTerm(func=mdp.excessive_contact_force, params={"sensor_name": "left_ft_contact", "threshold": 2000.0})
    # half-widths; re-centred on the spawn in `BarsEnvCfg.__post_init__`
    object_moved = DoneTerm(
        func=mdp.out_of_bound,
        params={
            "in_bound_range": {"x": (-0.20, 0.20), "y": (-0.20, 0.20), "z": (-0.05, 0.20)},
            "max_angle": math.radians(25.0),
            "asset_cfg": SceneEntityCfg("object"),
        },
    )
    robot_blew_up = DoneTerm(func=mdp.abnormal_robot_state)
    door_diverged = DoneTerm(func=mdp.door_diverged, params={"asset_cfg": _hinge()})


@configclass
class EventCfg:
    # startup: per-env draws (host-side physics buffers); the stage re-runs them on promotion
    # real hands as weighed (the USD hands are 2.10 / 1.88 kg); adapters already carry 0.170 / 0.280 kg
    hand_masses = EventTerm(
        func=mdp.set_hand_masses, mode="startup",
        params={"asset_cfg": SceneEntityCfg("robot"), "hands": {"left": 1.127, "right": 0.869}},
    )
    arm_joint_friction = EventTerm(
        func=mdp.clear_legacy_joint_friction, mode="startup", params={"asset_cfg": SceneEntityCfg("robot", joint_names=ARM_JOINTS)}
    )
    object_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("object", body_names=[A.MW_BODY]),
            "mass_distribution_params": (A.MW_MASS, A.MW_MASS),
            "operation": "abs",
            "recompute_inertia": True,
        },
    )
    ground_friction = EventTerm(
        func=mdp.randomize_friction,
        mode="startup",
        params={"asset_cfg": SceneEntityCfg("table"), "key": "ground", "static_range": (A.MW_MU_GROUND, A.MW_MU_GROUND)},
    )
    fingertip_friction = EventTerm(
        func=mdp.randomize_friction,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=TIP_LINKS),
            "key": "fingertip",
            "static_range": (A.MU_FINGERTIP, A.MU_FINGERTIP),
        },
    )
    palm_friction = EventTerm(
        func=mdp.randomize_friction,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=[SUPPORT_CONTACT_BODIES]),
            "key": "palm",
            "static_range": (A.MU_PALM, A.MU_PALM),
        },
    )

    # reset, in this order: appliance back and shut, weld/latch re-armed on the shut door, then the task
    reset_object = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={"pose_range": {}, "velocity_range": {}, "asset_cfg": SceneEntityCfg("object")},
    )
    reset_object_joints = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={"position_range": (0.0, 0.0), "velocity_range": (0.0, 0.0), "asset_cfg": SceneEntityCfg("object")},
    )
    reset_object_weld = EventTerm(
        func=mdp.reset_object_weld,
        mode="reset",
        params={"joint_path": OBJECT_WELD_PATH, "root_body": A.MW_BODY, "free_fraction": 0.0},
    )
    reset_door_latch = EventTerm(func=mdp.reset_door_latch, mode="reset", params={"latch_path": A.MW_LATCH, "rho_range": (0.0, 0.0)})
    reset_contact_pose = EventTerm(
        func=mdp.reset_to_contact_pose, mode="reset", params={"asset_cfg": SceneEntityCfg("robot"), "joint_pos": A.MW_CONTACT_POSE}
    )
    sample_door_goal = EventTerm(
        func=mdp.sample_door_goal, mode="reset", params={"angle_range": A.DOOR_GOAL_RANGE, "open_sign": DOOR_OPEN_SIGN}
    )
    sample_resistance = EventTerm(
        func=mdp.randomize_door_resistance,
        mode="reset",
        params={  # written by the stage
            "peak_torque_range": (0.0, 0.0),
            "peak_angle_range": (0.05, 0.05),
            "sharpness_range": (0.1, 0.1),
            "residual_torque_range": (0.0, 0.0),
        },
    )
    reset_progress = EventTerm(func=mdp.cache_progress, mode="reset", params={"asset_cfg": _hinge()})
    capture_object_root = EventTerm(func=mdp.capture_object_root, mode="reset", params={"asset_cfg": SceneEntityCfg("object")})

    # per control step
    release_door_latch = EventTerm(
        func=mdp.release_door_latch_on_force,
        mode="interval",
        interval_range_s=(STEP_DT, STEP_DT),
        is_global_time=True,
        params={
            "latch_path": A.MW_LATCH,
            "sensor_cfg": SceneEntityCfg("door_contact"),
            "door_cfg": _door(),
            "pull_axis_b": DOOR_PULL_AXIS_B,
            "dwell_s": LATCH_DWELL_S,
            "dt": STEP_DT,
        },
    )
    resistance_torque = EventTerm(
        func=mdp.apply_door_resistance,
        mode="interval",
        interval_range_s=(STEP_DT, STEP_DT),
        is_global_time=True,
        params={"asset_cfg": _hinge(), "open_sign": DOOR_OPEN_SIGN},
    )


##
# Environments
##


@configclass
class BarsEnvCfg(ManagerBasedRLEnvCfg):
    """The microwave."""

    viewer: ViewerCfg = ViewerCfg(eye=(2.4, 2.4, 1.7), lookat=(0.0, 0.0, 0.55), origin_type="env")
    scene: SceneCfg = SceneCfg(num_envs=4096, env_spacing=4.0, replicate_physics=False)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    init_stage: int = 0  # the curriculum stage a run starts on
    slip_eta: float = A.MW_SLIP_ETA  # F_slip = slip_eta * mu_b * m * g

    def __post_init__(self):
        self.decimation = DECIMATION
        self.sim.dt = SIM_DT
        self.sim.render_interval = DECIMATION
        self.episode_length_s = 10.0
        self.is_finite_horizon = True
        self.sim.physx.bounce_threshold_velocity = 0.01
        # PhysX GPU buffers for two dexterous hands per env (defaults overflow in narrowphase)
        self.sim.physx.gpu_max_rigid_patch_count = 2**22
        self.sim.physx.gpu_collision_stack_size = 2**28
        self.sim.physx.gpu_heap_capacity = 2**28
        self.sim.physx.gpu_temp_buffer_capacity = 2**26
        # out-of-bound box around the spawn
        spawn = self.scene.object.init_state.pos
        box = self.terminations.object_moved.params["in_bound_range"]
        self.terminations.object_moved.params["in_bound_range"] = {
            axis: (spawn[i] + low, spawn[i] + high) for i, (axis, (low, high)) in enumerate(box.items())
        }


def _retarget(cfg: BarsEnvCfg, *, joint: str, moving: str, root: str, latch: str, contact_pose: dict) -> None:
    """Point every term that names the microwave's joint / door / cabinet at another appliance."""
    moved = 0
    for group in (cfg.observations.policy, cfg.observations.privileged, cfg.rewards, cfg.terminations, cfg.events):
        for term in vars(group).values():
            for value in (getattr(term, "params", None) or {}).values():
                if not isinstance(value, SceneEntityCfg):
                    continue
                if value.joint_names == [A.MW_JOINT]:
                    # single-joint articulation: pin the id too, or resolve() turns it into slice(None)
                    value.joint_names, value.joint_ids = [joint], [0]
                    moved += 1
                if value.body_names == [A.MW_DOOR]:
                    value.body_names = [moving]
                    moved += 1
                elif value.body_names == [A.MW_BODY]:
                    value.body_names = [root]
                    moved += 1
    assert moved, "nothing named the microwave -- the base cfg has changed"
    cfg.actions.pull_dx.task_frame_rel_path = f"object/{moving}"
    cfg.events.reset_object_weld.params["root_body"] = root
    for term in (cfg.events.reset_door_latch, cfg.events.release_door_latch):
        term.params["latch_path"] = latch
    cfg.events.reset_contact_pose.params["joint_pos"] = contact_pose


@configclass
class FridgeSceneCfg(SceneCfg):
    object: ArticulationCfg = _appliance(A.FR_USD, A.FR_JOINT, A.FR_SPAWN)
    door_contact = _door_contact(A.FR_DOOR)
    handle_frame = _handle_frame(A.FR_BODY, A.FR_DOOR, A.FR_HANDLE_OFFSET)
    object_table_contact = _ground_contact(A.FR_BODY, max_contact_data_count_per_prim=64)


@configclass
class FridgeEnvCfg(BarsEnvCfg):
    """The mini bar fridge: same kinematics as the microwave, heavier, measured 45 N gasket."""

    scene: FridgeSceneCfg = FridgeSceneCfg(num_envs=4096, env_spacing=4.0, replicate_physics=False)
    slip_eta: float = A.FR_SLIP_ETA

    def __post_init__(self):
        super().__post_init__()
        _retarget(self, joint=A.FR_JOINT, moving=A.FR_DOOR, root=A.FR_BODY, latch=A.FR_LATCH, contact_pose=A.FR_CONTACT_POSE)
        self.curriculum.stages.params["stages"] = uniform_stages(A.FR_MASS, A.FR_DRAG_SCALE)
        self.events.object_mass.params["mass_distribution_params"] = (A.FR_MASS, A.FR_MASS)
        self.events.ground_friction.params["static_range"] = (A.FR_MU_GROUND, A.FR_MU_GROUND)
        self.rewards.offaxis.params["force_scale"] = A.FR_RELEASE_N
        self.actions.pull_dx.wrench_scale = A.PULL_CAP_FACTOR * A.FR_RELEASE_N
        self.actions.support_dx.wrench_scale = max(
            A.MW_SUPPORT_PRESS_N, A.brace_press_n(A.FR_RELEASE_N, A.FR_SELF_RESISTANCE_N, A.FR_MU_GROUND)
        )
        # Four-finger hook as on the microwave, thumb left open. The thumb-opposed grasp (thumb in the
        # grip, thumb contact in the success test) jams the thumb against the bar when the grip command moves:
        # under noisy actions 15 of 256 envs ended `hand_overloaded` vs 3 without it,
        # and stage 0 took 250 iterations. Set True to get the thumb-opposed grasp back.
        if FRIDGE_THUMB_GRASP:
            self.actions.g_pull.joint_names = [*PULL_GRIP_JOINTS, *PULL_THUMB_GRIP_JOINTS]
            for term in (self.rewards.success, self.terminations.success):
                term.params["thumb_sensor"] = THUMB_SENSOR


@configclass
class AirfryerSceneCfg(SceneCfg):
    object: ArticulationCfg = _appliance(A.AF_USD, A.AF_JOINT, A.AF_SPAWN, scale=A.AF_SCALE, effort=250.0, damping=13.0)
    door_contact = _door_contact(A.AF_DRAWER)
    handle_frame = _handle_frame(A.AF_BODY, A.AF_DRAWER, A.AF_HANDLE_OFFSET)
    object_table_contact = _ground_contact(A.AF_BODY, ground="riser", max_contact_data_count_per_prim=64)
    riser: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/riser",
        spawn=sim_utils.CuboidCfg(
            size=(0.38, 0.23, A.AF_RISER_H),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.3, dynamic_friction=0.25, friction_combine_mode="min"),
            activate_contact_sensors=True,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(A.AF_SPAWN[0] - 0.002, A.AF_SPAWN[1], L.TABLE_TOP_Z + A.AF_RISER_H / 2.0)),
    )


@configclass
class AirfryerEventCfg(EventCfg):
    basket_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("object", body_names=[A.AF_DRAWER]),
            "mass_distribution_params": (A.AF_BASKET_MASS, A.AF_BASKET_MASS),
            "operation": "abs",
            "recompute_inertia": True,
        },
    )


@configclass
class AirfryerEnvCfg(BarsEnvCfg):
    """The air fryer: a prismatic drawer (goal and tolerances in metres) on an 80 mm riser."""

    scene: AirfryerSceneCfg = AirfryerSceneCfg(num_envs=4096, env_spacing=4.0, replicate_physics=False)
    events: AirfryerEventCfg = AirfryerEventCfg()
    slip_eta: float = A.AF_SLIP_ETA

    def __post_init__(self):
        self.terminations.object_moved.params["in_bound_range"]["x"] = A.AF_OUT_OF_BOUND_X  # before re-centring
        super().__post_init__()
        _retarget(self, joint=A.AF_JOINT, moving=A.AF_DRAWER, root=A.AF_BODY, latch=A.AF_LATCH, contact_pose=A.AF_CONTACT_POSE)
        self.curriculum.stages.params["stages"] = uniform_stages(A.AF_MASS, A.AF_DRAG_SCALE)
        self.events.object_mass.params["mass_distribution_params"] = (A.AF_MASS, A.AF_MASS)
        self.events.ground_friction.params["asset_cfg"] = SceneEntityCfg("riser")  # the riser is the ground
        self.events.reset_progress.params["min_span"] = A.AF_PROGRESS_SPAN_MIN
        self.events.sample_door_goal.params["angle_range"] = A.AF_GOAL_RANGE
        for term in (self.rewards.success, self.terminations.success):
            term.params["tolerance"] = A.AF_GOAL_TOL
            term.params["vel_tolerance"] = A.AF_GOAL_VEL_TOL
        self.rewards.settle.params["std"] = 2.0 * A.AF_GOAL_TOL
        self.rewards.settle.params["vel_std"] = 4.0 * A.AF_GOAL_VEL_TOL
        self.rewards.brace.params["door_vel_min"] = A.AF_GOAL_VEL_TOL
        self.rewards.offaxis.params["force_scale"] = A.AF_RELEASE_N
        self.terminations.door_diverged.params["max_angle"] = 1.0
        self.terminations.door_diverged.params["max_vel"] = 10.0
        self.actions.pull_dx.wrench_scale = A.PULL_CAP_FACTOR * A.AF_RELEASE_N
        self.actions.support_dx.wrench_scale = max(A.MW_SUPPORT_PRESS_N, A.brace_press_n(A.AF_RELEASE_N, A.AF_SELF_RESISTANCE_N))


##
# Opt-in: appliance placement error at reset (Franka bench). Same task otherwise; use these ids to train
# with it, or to evaluate a policy trained on the plain task under it (scripts/eval.py --task ...).
##


def rebase_object_weld(env, env_ids, joint_path: str):
    """Re-anchor each reset env's table->appliance weld at the appliance's NEW start pose. The weld is
    built once at the first reset, so without this a perturbed appliance is pulled back to the first
    pose in welded episodes. Written for every reset env; whether the weld is enabled is untouched."""
    import torch
    from pxr import Gf, UsdPhysics

    from isaaclab.utils.math import subtract_frame_transforms

    stage = sim_utils.get_current_stage()
    if not stage.GetPrimAtPath(joint_path.format(env_id=0)).IsValid():
        return
    ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids
    table, obj = env.scene["table"], env.scene["object"]
    pos, quat = subtract_frame_transforms(
        table.data.root_pos_w[ids], table.data.root_quat_w[ids], obj.data.root_pos_w[ids], obj.data.root_quat_w[ids]
    )
    for k, env_id in enumerate(ids.tolist()):
        joint = UsdPhysics.Joint.Get(stage, joint_path.format(env_id=env_id))
        joint.GetLocalPos0Attr().Set(Gf.Vec3f(*pos[k].tolist()))
        joint.GetLocalRot0Attr().Set(Gf.Quatf(*quat[k].tolist()))


def _pose_noise(cfg) -> None:
    cfg.events.reset_object.params["pose_range"] = dict(L.OBJECT_POSE_NOISE)
    # appended, so it runs after reset_object (new pose) and reset_object_weld (weld built)
    cfg.events.rebase_object_weld = EventTerm(func=rebase_object_weld, mode="reset", params={"joint_path": OBJECT_WELD_PATH})


@configclass
class BarsPoseNoiseEnvCfg(BarsEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _pose_noise(self)


@configclass
class FridgePoseNoiseEnvCfg(FridgeEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _pose_noise(self)


@configclass
class AirfryerPoseNoiseEnvCfg(AirfryerEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _pose_noise(self)


@configclass
class AirfryerRealRigEnvCfg(AirfryerEnvCfg):
    """The air fryer with the real rig's force limits: the pull cap from the latch release measured on the real
    drawer (1.15 x 31.1 N instead of 1.15 x 51.2 N), the support press capped at F_s^{n,max} = 40 N (instead of
    70 N), and the start pose solved again for these limits. The released air-fryer policy was trained on it."""

    def __post_init__(self):
        super().__post_init__()
        self.events.reset_contact_pose.params["joint_pos"] = L.contact_pose("airfryer", "realrig")
        self.actions.pull_dx.wrench_scale = A.PULL_CAP_FACTOR * A.AF_REAL_RELEASE_N
        self.actions.support_dx.wrench_scale = A.MW_SUPPORT_PRESS_N


##
# Appliance placement drawn from the placement region of App. D.1.3 (bars/sim/placement.py). The start table is
# written by scripts/placement/2_placement_region.py; same task otherwise.
##


def _placement(cfg, name: str) -> None:
    from .placement import use_start_table

    spawn = cfg.scene.object.init_state.pos
    box = cfg.terminations.object_moved.params["in_bound_range"]  # already centred on the spawn
    half = {axis: (box[axis][0] - spawn[i], box[axis][1] - spawn[i]) for i, axis in enumerate(("x", "y", "z"))}
    use_start_table(cfg, f"configs/start_tables/{name}.npz", half)


@configclass
class BarsPlacementEnvCfg(BarsEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _placement(self, "microwave")


@configclass
class AirfryerPlacementEnvCfg(AirfryerEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _placement(self, "airfryer")


@configclass
class FridgePlacementEnvCfg(FridgeEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _placement(self, "fridge")
