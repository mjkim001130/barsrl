"""Per-appliance constants: USD files, link and joint names, masses, footing, release force, goal ranges.

The task config (``bars/sim/env_cfg.py``) is written against the microwave; the air fryer and fridge
subclasses there re-point it at these values. Pure python, so the numbers can be read without Isaac.
Where an appliance stands and the start pose of the arms come from ``bars.layout``.
"""

import math

from . import layout as _L

G = 9.81

# Shared by every appliance.
MU_PALM = 0.5
MU_FINGERTIP = 0.5
MU_SCALE = (0.8, 1.2)  # per-env scale on the nominal mu, stages >= 1
MU_B_RANGE = (0.15, 0.6)  # absolute worktop mu_b, stages >= 1 (top clipped by the pull cap)
PULL_CAP_FACTOR = 1.15  # task arm's wrench cap = 1.15 x the release force

# ---------------------------------------------------------------------------------------------
# Microwave: NAVIEN MWR-1001MT, side-hinged door.
# ---------------------------------------------------------------------------------------------
MW_USD = ("microwave", "navien_mwr1001mt", "navien_mwr1001mt.usda")
MW_BODY = "E_body_3"  # cabinet = articulation root
MW_DOOR = "E_door_11"
MW_JOINT = "RevoluteJoint_microwave_3_left"
MW_LATCH = "/World/envs/env_{env_id}/object/E_door_11/FixedJoint_latch"
MW_HANDLE_OFFSET = (0.340, -0.057, 0.139)  # grip-bar centre in the door frame
MW_LEVER_M = 0.340  # hinge -> grip bar
MW_MASS = 8.17  # cabinet body; door + dials add 0.340 kg
MW_TOTAL_MASS = MW_MASS + 0.340
MW_MU_GROUND = 0.3
MW_SLIP_ETA = 0.88  # footing PhysX delivers, as a fraction of mu m g (ramp probe)
MW_RELEASE_N = 38.0  # provisional training value, not a measurement (docs/training.md: real-rig values)
MW_SELF_RESISTANCE_N = MW_SLIP_ETA * MW_MU_GROUND * MW_TOTAL_MASS * G
MW_OFFAXIS_N = 30.0
MW_SUPPORT_PRESS_N = 40.0  # support arm's press cap F_s^{n,max}
DOOR_GOAL_RANGE = (math.radians(25.0), math.radians(80.0))
DOOR_GOAL_TOL = math.radians(5.0)
DOOR_GOAL_VEL_TOL = 0.1

# ---------------------------------------------------------------------------------------------
# Fridge: Midea MDRD86FGO01 mini bar, same printed handle and hinge kinematics as the microwave.
# ---------------------------------------------------------------------------------------------
FR_USD = ("fridge", "minibar", "model_fridge_minibar_handle.usda")
FR_BODY = "E_EKET_Cabinet_with_door_brown_walnut_effect_35x35x35cm_2"
FR_DOOR = "E_door_3"
FR_JOINT = "RevoluteJoint_middle"
FR_LATCH = f"/World/envs/env_{{env_id}}/object/{FR_DOOR}/FixedJoint_latch"
FR_HANDLE_OFFSET = (0.370048, -0.057185, -0.030001)
FR_LEVER_M = FR_HANDLE_OFFSET[0]
FR_MASS = 11.5  # cabinet; the 2.5 kg door is authored in the USD
FR_TOTAL_MASS = FR_MASS + 2.5
FR_MU_GROUND = 0.25
FR_SLIP_ETA = 0.74
FR_RELEASE_N = 45.0  # measured gasket release
FR_SELF_RESISTANCE_N = FR_SLIP_ETA * FR_MU_GROUND * FR_TOTAL_MASS * G
# hinge drag (Nm) rescaled so drag / release at the handle matches the microwave's
FR_DRAG_SCALE = (FR_RELEASE_N / MW_RELEASE_N) * FR_LEVER_M / MW_LEVER_M

# ---------------------------------------------------------------------------------------------
# Air fryer: prismatic drawer (units are metres, not radians), on an 80 mm riser.
# ---------------------------------------------------------------------------------------------
AF_USD = ("airfryer", "bakingchamber", "model_bakingchamber_handle.usda")
AF_BODY = "bakingChamber_E_body_1"
AF_DRAWER = "bakingChamber_E_basket_4"
AF_JOINT = "PrismaticJoint_bakingChamber"
AF_LATCH = f"/World/envs/env_{{env_id}}/object/{AF_DRAWER}/FixedJoint_latch"
AF_SCALE = (0.859143, 1.327475, 0.999039)
AF_HANDLE_OFFSET = (-0.007598, -0.061977, -0.008951)
AF_RISER_H = _L.AF_RISER_H
AF_MASS = 3.6
AF_BASKET_MASS = 0.8
AF_TOTAL_MASS = AF_MASS + AF_BASKET_MASS
AF_MU_GROUND = MW_MU_GROUND
AF_SLIP_ETA = 1.0
AF_RELEASE_N = 51.2  # measured (docs/training.md: real-rig values)
AF_REAL_RELEASE_N = 31.1  # latch release of the real rig's drawer: force cap of the RealRig task variant
AF_SELF_RESISTANCE_N = AF_SLIP_ETA * AF_MU_GROUND * AF_TOTAL_MASS * G
AF_DRAG_SCALE = (AF_RELEASE_N / MW_RELEASE_N) / MW_LEVER_M  # Nm on the microwave's lever -> N on the drawer
AF_STROKE = 0.2326
AF_GOAL_RANGE = (0.28 * AF_STROKE, 0.89 * AF_STROKE)
AF_GOAL_TOL = 0.056 * AF_STROKE
AF_GOAL_VEL_TOL = (DOOR_GOAL_VEL_TOL / DOOR_GOAL_TOL) * AF_GOAL_TOL
AF_PROGRESS_SPAN_MIN = 0.043 * AF_STROKE
AF_OUT_OF_BOUND_X = (-0.10, 0.10)

# ---------------------------------------------------------------------------------------------
# Placement on the bench and start poses (configs/start_poses/<object>.json via bars.layout)
# ---------------------------------------------------------------------------------------------
MW_SPAWN = _L.spawn("microwave")
FR_SPAWN = _L.spawn("fridge")
AF_SPAWN = _L.spawn("airfryer")
MW_CONTACT_POSE = _L.contact_pose("microwave")
FR_CONTACT_POSE = _L.contact_pose("fridge")
AF_CONTACT_POSE = _L.contact_pose("airfryer")


def brace_press_n(release_n: float, self_resistance_n: float, mu_ground: float = MW_MU_GROUND) -> float:
    """Palm press (N, rounded up to 10) that holds the full release at the lowest friction draw:
    ``mu_ground M g + (mu_ground + mu_palm) N >= release`` with every mu scaled by ``MU_SCALE[0]``."""
    s = MU_SCALE[0]
    press = (release_n - s * self_resistance_n) / (s * (mu_ground + MU_PALM))
    return max(0.0, math.ceil(press / 10.0) * 10.0)


if __name__ == "__main__":
    assert brace_press_n(MW_RELEASE_N, MW_SELF_RESISTANCE_N) == MW_SUPPORT_PRESS_N
    print("fridge press", max(MW_SUPPORT_PRESS_N, brace_press_n(FR_RELEASE_N, FR_SELF_RESISTANCE_N, FR_MU_GROUND)))
    print("airfryer press", max(MW_SUPPORT_PRESS_N, brace_press_n(AF_RELEASE_N, AF_SELF_RESISTANCE_N)))
