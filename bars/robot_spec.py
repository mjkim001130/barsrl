"""Names and limits of the bimanual Franka rig, shared by the simulation, the initial-pose rules and the
real robot. Pure python (no Isaac).

    left  (task arm, pulls the handle):     FR3   + printed adapter + XHand1 (left)
    right (support arm, presses the body):  Panda + printed bracket + Inspire RH56 FTP (right)

Both arms and both hands are one articulation (``assets/robots/franka_bimanual/franka_bimanual.usda``,
built by ``tools/build_rig/build_bimanual.py``). Arm joints are ``left_joint1..7`` and ``right_joint1..7``.
"""

# -- task arm (LEFT): FR3 + XHand1 ---------------------------------------------------------------
PULL_ARM_JOINTS = ["left_joint[1-7]"]
PULL_EE_BODY = "left_hand_ee_link"  # OSC control frame of the task hand
PULL_WRIST_BODY = "left_hand_link"  # wrist F/T frame
PULL_GRIP_JOINTS = ["left_hand_(index|mid|ring|pinky)_joint[12]"]  # four fingers; the thumb is frozen by the pose
PULL_THUMB_GRIP_JOINTS = ["left_hand_thumb_rota_joint[12]"]  # the fridge's optional thumb-opposed grasp
PULL_HAND_JOINTS = ["left_hand_.*"]
LEFT_THUMB_TIP = "left_hand_thumb_rota_tip"
LEFT_FINGER_TIPS = ["left_hand_index_rota_tip", "left_hand_mid_tip", "left_hand_ring_tip", "left_hand_pinky_tip"]
# middle phalanges: where a hook grasp actually bears on the bar
LEFT_FINGER_PADS = ["left_hand_index_rota_link2", "left_hand_mid_link2", "left_hand_ring_link2", "left_hand_pinky_link2"]
TIP_LINKS = [LEFT_THUMB_TIP, *LEFT_FINGER_TIPS, *LEFT_FINGER_PADS]  # the 9 tactile links of the task hand
PULL_FT_BODIES = "left_hand_.*"  # everything distal of the left wrist F/T

# -- support arm (RIGHT): Panda + Inspire FTP ------------------------------------------------------
SUPPORT_ARM_JOINTS = ["right_joint[1-7]"]
SUPPORT_PALM_BODY = "right_base_link"  # OSC control frame of the support hand
SUPPORT_PRESS_AXIS = (0.0, 1.0, 0.0)  # outward palm normal in that link's frame
SUPPORT_HAND_JOINTS = ["right_(index|middle|ring|little|thumb)_.*"]
SUPPORT_TACTILE_PADS = r"right_.*_force_sensor(_[0-9])?"  # the 17 Inspire tactile pads
SUPPORT_CONTACT_BODIES = r"right_(base_link|wrist_yaw_link|(thumb|index|middle|ring|little)_[0-9]|.*_force_sensor(_[0-9])?)"

ARM_JOINTS = ["(left|right)_joint[1-7]"]

# Contact-sensor filter lists must name ONE prim each, so the regexes above are spelled out here.
SUPPORT_CONTACT_BODY_LIST = [
    "right_base_link", "right_wrist_yaw_link", "right_palm_force_sensor",
    *(f"right_{f}_{i}" for f in ("index", "middle", "ring", "little") for i in (1, 2)),
    *(f"right_{f}_force_sensor_{i}" for f in ("index", "middle", "ring", "little") for i in (1, 2, 3)),
    *(f"right_thumb_{i}" for i in (1, 2, 3, 4)),
    *(f"right_thumb_force_sensor_{i}" for i in (1, 2, 3, 4)),
]
PULL_CONTACT_BODY_LIST = [
    "left_hand_link", "left_hand_back_link", "left_hand_ee_link",
    *(f"left_hand_{f}_bend_link" for f in ("index", "thumb")),
    *(f"left_hand_{f}_rota_link{i}" for f in ("index", "thumb") for i in (1, 2)),
    *(f"left_hand_{f}_rotaback_link{i}" for f in ("index", "thumb") for i in (1, 2)),
    *(f"left_hand_{f}_rota_tip" for f in ("index", "thumb")),
    *(f"left_hand_{f}_link{i}" for f in ("mid", "ring", "pinky") for i in (1, 2)),
    *(f"left_hand_{f}back_link{i}" for f in ("mid", "ring", "pinky") for i in (1, 2)),
    *(f"left_hand_{f}_tip" for f in ("mid", "ring", "pinky")),
]
ROBOT_CONTACT_BODY_LIST = [
    *PULL_CONTACT_BODY_LIST, "left_adapter", *(f"left_link{i}" for i in range(0, 9)),
    *SUPPORT_CONTACT_BODY_LIST, "right_adapter", *(f"right_link{i}" for i in range(0, 9)),
]


def tip_sensor(link: str) -> str:
    """Name of the door-filtered contact sensor on one task-hand link."""
    return f"{link}_door_s"


TIP_SENSORS = [tip_sensor(link) for link in TIP_LINKS]
THUMB_SENSOR = tip_sensor(LEFT_THUMB_TIP)
FINGER_SENSORS = [tip_sensor(link) for link in (*LEFT_FINGER_TIPS, *LEFT_FINGER_PADS)]

# -- limits ----------------------------------------------------------------------------------------
# Franka datasheet / franka_description joint_limits.yaml
FRANKA_EFFORT = {"(left|right)_joint[1-4]": 87.0, "(left|right)_joint[5-7]": 12.0}
FR3_VELOCITY = {"left_joint[1-4]": 2.62, "left_joint5": 5.26, "left_joint6": 4.18, "left_joint7": 5.26}
FER_VELOCITY = {"right_joint[1-4]": 2.175, "right_joint[5-7]": 2.61}

# XHand finger torque, derived from a 9.47 N fingertip force over each joint's lever to the tip.
XHAND_FINGERTIP_N = 9.47
XHAND_TIP_LEVER = {
    ".*_(index|mid|ring|pinky)_joint1": 0.0980,
    ".*_(index|mid|ring|pinky)_joint2": 0.0422,
    ".*_index_bend_joint": 0.0980,
    ".*_thumb_bend_joint": 0.1351,
    ".*_thumb_rota_joint1": 0.1053,
    ".*_thumb_rota_joint2": 0.0500,
}

# A neutral "ready" pose (elbow up, flange down). Used only as the spawn pose and as the offset of the
# relative joint observations; every episode resets to the appliance's start pose.
READY = {"joint1": 0.0, "joint2": -0.6, "joint3": 0.0, "joint4": -2.2, "joint5": 0.0, "joint6": 1.8, "joint7": 0.0}
