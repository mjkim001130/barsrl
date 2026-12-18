"""Every number of the initial-pose rules (paper App. D.1), named after the paper's symbol where it has one.

D.1.1 (support hand), D.1.2 (task hand) and eq. 10 (arm feasibility) read their defaults from here, so the
table in ``docs/initial_pose.md`` can point at one place. The values are the ones the released start poses
were computed with; where the code differs from the paper's text the comment says so (and the doc lists it
under "Mismatches").
"""

import math

# -- shared -------------------------------------------------------------------------------------------
D_MIN = 0.020                  # m, d_min: clearance of the arm links (eq. 10) and of the pads from edges
SIGMA0 = 0.05                  # sigma_0: smallest singular value of the 6xN Jacobian (m and rad mixed)
ETA_TASK = 0.85                # eta, task arm: |J^T F_pull + g(q)|_i < eta tau_i^max (pull cap + gravity)
ETA_SUPPORT = 0.90             # eta, support arm: |J^T F_s|_i < eta tau_i^max (press + palm friction, gravity off)
MU_PALM = 0.5                  # mu_p: support hand on the appliance top
LIMIT_MARGIN_DEG = 10.0        # every joint at least this far from its (soft) limit; "q within limits"
PENETRATION_M = 0.002          # a hand collider may sit at most this deep in anything it is not meant to touch
FRANKA_TORQUE_LIMITS = (87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0)  # tau^max, N m (bars.robot_spec.FRANKA_EFFORT)
# Franka "ready" posture (libfranka examples). Among the configurations that pass every rule, the one closest
# to it is taken, so the arms never use a wrap-around branch when an ordinary one exists.
FRANKA_READY = (0.0, -math.pi / 4, 0.0, -3 * math.pi / 4, 0.0, math.pi / 2, math.pi / 4)
TORQUE_TIE = 0.05              # torque ratios within 5 percentage points count as a tie (broken by the posture)

# -- D.1.1 support hand, steps 1-2 (support_region.py) ---------------------------------------------------
GRID_RES = 0.005               # m, the (x, y) grid
YAW_STEP_DEG = 5.0             # deg, the yaw grid
MAX_TILT_DEG = 15.0            # top-surface slope under the pads
FLAT_TOL = 0.005               # m, pad heights (pads + border) within this of each other
PAD_MARGIN = D_MIN             # m, border around the pads that must also be flat top surface
PART_MARGIN = D_MIN            # m, pads at least this far (in plan) from the moving part's top face
# m, thumb + palm casing: free air and clear of the swept volume within this (the paper states d_min = 20 mm
# for the swept volume; the released runs used 12 mm)
OVERHANG_MARGIN = 0.012
HANDLE_CLEARANCE = 0.10        # m, every pad cell at least this far (3-D) from the handle
PLANE_TOL = 0.004              # m, a hand cell within this of the pad plane is "in the press plane"
LOW_TOL = 0.004                # m, a hand cell more than this below the pad plane hangs below it
RHO_DESIGN = 2.0               # rho_max used in eq. 11 (fixed for every appliance; see the doc's mismatches)
PRESS_RATIO_MAX = 6.0          # f = F_n / (m g) is searched on [0, 6] ...
PRESS_RATIO_STEP = 0.002       # ... in these steps
TIE_PRESS_RATIO = 0.01         # region optimum: press ratios within this of the minimum tie ...
SWEEP_STEPS = 17               # ... ; the moving part is swept through its range in this many steps
ARM_SIDE_SLACK = 0.0           # m, the casing + thumb may not cross the centre line toward the task arm

# -- D.1.1 step 3 / support arm (planner.py) ---------------------------------------------------------------
SUPPORT_IK_POS_TOL = 0.0005    # m: the pads are lifted only ~1.7 mm, so the IK must be tight ...
SUPPORT_IK_ROT_TOL = 0.005     # rad: ... 0.3 deg over the 80 mm pad span is 0.4 mm at the edge
SUPPORT_IK_SEEDS = 32
SUPPORT_RETURN_SEEDS = 16      # IK solutions kept per candidate (the most natural valid one is used)
MAX_SUPPORT_CANDIDATES = 1200  # lowest-force support poses sent to IK
CORRIDOR_CLEARANCE = D_MIN     # m, support arm + hand from the task arm at its initial pose

# -- D.1.2 task hand (reference_grasp.py, grasp.py, planner.py) -------------------------------------------
FAMILY_ROT_DEG = (-40.0, 40.0, 10.0)    # theta: start, stop, step about the bar axis (|theta| <= 40 deg)
FAMILY_SLIDE_M = (-0.02, 0.04, 0.01)    # lambda: along the bar, [-20, 40] mm
FAMILY_BACKOFF_M = (0.0, 0.01, 0.005)   # v: away from the bar, [0, 10] mm (paper: [-10, 10] mm)
TOUCH_DIST = 0.005             # m, a hand sphere within this of the bar box "touches" it
TOUCH_FRACTION = 0.6           # a candidate keeps >= 60 % of the reference grasp's touching spheres ...
BAR_PEN_SLACK = 0.003          # ... goes at most 3 mm deeper into the bar box than the reference ...
DOOR_PEN_SLACK = 0.003         # ... and at most 3 mm deeper into the door panel
HAND_TABLE_CLEARANCE = 0.010   # m, hand + adapter to table / riser (the paper's d_min is 20 mm)
TASK_IK_POS_TOL = 0.002
TASK_IK_ROT_TOL = 0.03
TASK_IK_SEEDS = 256
TASK_RETURN_SEEDS = 32
PULL_CAP_FACTOR = 1.15         # F_pull^max = 1.15 x release force (bars.objects.PULL_CAP_FACTOR)

# -- D.1.2 step 2, closing in simulation (candidate_check.py) ---------------------------------------------
DISTAL_FLEX_MIN = 1.2          # rad, all four distal finger joints after the grip-closing warm-up
WARMUP_STEPS = 25              # = bars.sim.env.WARMUP_STEPS
PULL_STEPS = 45                # control steps of the full pull with the latch held shut
HELD_FRACTION = 0.999          # all four fingers on the bar for (essentially) the whole pull
