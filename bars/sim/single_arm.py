"""Single-arm baseline (paper Sec 5.1): "the same objective and curriculum but without the support arm".

The support arm (Panda + Inspire) stays in the rig USD but is parked at ``SUPPORT_PARK_POSE`` (folded,
turned outward away from the table and the pull arm) and held by a stiff joint drive; it gets no action.
Everything that reads the support hand then sees no contact:
    brace reward      press gate (support normal > 5 N) never true      -> 0
    m2 margin         no support pairs                                   -> 0 (passes the success test's m >= 0)
    m3 demand         support bodies in the demand sensors add nothing   -> pull arm's force only
    press floor       no support action term                             -> skipped (env.py)
    palm friction     event still draws mu on the parked palm            -> unused
Actor drops every support-side term; critic drops m2 and the palm mu.
"""

import re

from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from . import mdp
from .env_cfg import MU_DEFAULTS, AirfryerEnvCfg, BarsEnvCfg
from .robot import FRANKA_EFFORT, PULL_ARM_JOINTS, PULL_EE_BODY

# Panda (right, base at y = +0.4 facing the table): joint1 turns the arm outward (+y world), elbow folded up.
SUPPORT_PARK_POSE = {
    "right_joint1": -1.5, "right_joint2": -0.8, "right_joint3": 0.0, "right_joint4": -2.6,
    "right_joint5": 0.0, "right_joint6": 1.9, "right_joint7": 0.8,
}


def contact_margins_m1_m3(env, margin_params: dict):
    """Critic margins without the support contact: (m1, m3)."""
    return mdp.margins.contact_margins(env, **margin_params)[:, [0, 2]]


def _single_arm(cfg: BarsEnvCfg) -> None:
    # actions: pull arm (6 + 6) + grip = 13-D
    cfg.actions.support_dx = None
    # reset: the appliance's contact pose with the right-arm entries replaced by the parking pose
    term = cfg.events.reset_contact_pose
    right = [f"right_joint{i}" for i in range(1, 8)]
    pose = {k: v for k, v in term.params["joint_pos"].items() if not any(re.fullmatch(k, j) for j in right)}
    term.params["joint_pos"] = {**pose, **SUPPORT_PARK_POSE}
    # stiff position hold for the parked arm (the reset writes the position targets)
    robot = cfg.scene.robot
    actuators = dict(robot.actuators)
    actuators["panda"] = ImplicitActuatorCfg(
        joint_names_expr=["right_joint[1-7]"],
        effort_limit_sim={k.replace("(left|right)", "right"): v for k, v in FRANKA_EFFORT.items()},
        stiffness=400.0, damping=40.0,
    )
    cfg.scene.robot = robot.replace(actuators=actuators)
    # actor: no support-side terms
    p = cfg.observations.policy
    p.joint_pos.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=PULL_ARM_JOINTS)
    p.joint_vel.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=PULL_ARM_JOINTS)
    p.ee_pose.params["body_names"] = [PULL_EE_BODY]
    p.support_grip = None
    p.support_wrist_ft = None
    p.support_tactile = None
    # critic: no m2, no palm mu
    c = cfg.observations.privileged
    c.margins.func = contact_margins_m1_m3
    c.friction.params["keys"] = ["fingertip", "ground"]
    c.friction.params["defaults"] = [MU_DEFAULTS[0], MU_DEFAULTS[2]]


@configclass
class SingleArmMicrowaveEnvCfg(BarsEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _single_arm(self)


@configclass
class SingleArmAirfryerEnvCfg(AirfryerEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _single_arm(self)
