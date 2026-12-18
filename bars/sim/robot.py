"""Isaac Lab articulation config of the bimanual Franka rig (names and limits: ``bars.robot_spec``).

The arms are torque-driven by the operational-space controller, so their PD stiffness is zero and gravity
is off (the controller runs without gravity compensation in simulation); the hands keep position drives.
"""

import math

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

from ..paths import ROBOT_USD
from ..robot_spec import *  # noqa: F401,F403  (re-exported for the task config)
from ..robot_spec import (
    FER_VELOCITY, FR3_VELOCITY, FRANKA_EFFORT, PULL_ARM_JOINTS, READY, SUPPORT_ARM_JOINTS, XHAND_FINGERTIP_N,
    XHAND_TIP_LEVER,
)

FRANKA_BIMANUAL_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/robot",
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(ROBOT_USD),
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=True,
            retain_accelerations=True,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=10.0,
            max_angular_velocity=859.4,  # deg/s (= 15 rad/s); caps divergence every substep
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=1,
            sleep_threshold=0.005,
            stabilization_threshold=0.0005,
        ),
        joint_drive_props=sim_utils.JointDrivePropertiesCfg(drive_type="force"),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.0),
        rot=(1.0, 0.0, 0.0, 0.0),
        joint_pos={
            **{f"(left|right)_{k}": v for k, v in READY.items()},
            "left_hand_.*": 0.0,
            "right_(index|middle|ring|little|thumb)_.*": 0.0,
        },
    ),
    actuators={
        # OSC writes joint torques: no position gain, a little damping
        "fr3": ImplicitActuatorCfg(
            joint_names_expr=PULL_ARM_JOINTS,
            effort_limit_sim={k.replace("(left|right)", "left"): v for k, v in FRANKA_EFFORT.items()},
            velocity_limit_sim=FR3_VELOCITY, stiffness=0.0, damping=5.0,
        ),
        "panda": ImplicitActuatorCfg(
            joint_names_expr=SUPPORT_ARM_JOINTS,
            effort_limit_sim={k.replace("(left|right)", "right"): v for k, v in FRANKA_EFFORT.items()},
            velocity_limit_sim=FER_VELOCITY, stiffness=0.0, damping=5.0,
        ),
        "left_hand": ImplicitActuatorCfg(
            joint_names_expr=["left_hand_.*"],
            effort_limit_sim={k: XHAND_FINGERTIP_N * v for k, v in XHAND_TIP_LEVER.items()},
            velocity_limit_sim=math.radians(200.0),
            stiffness=8.0,
            damping=0.4,
        ),
        "right_hand": ImplicitActuatorCfg(
            joint_names_expr=["right_(index|middle|ring|little)_.*"],
            effort_limit_sim=0.5, velocity_limit_sim=math.radians(200.0), stiffness=3.0, damping=0.1,
        ),
        "thumb": ImplicitActuatorCfg(
            joint_names_expr=["right_thumb_.*"],
            effort_limit_sim=0.5, velocity_limit_sim=math.radians(130.0), stiffness=3.0, damping=0.1,
        ),
    },
    soft_joint_pos_limit_factor=1.0,
)
