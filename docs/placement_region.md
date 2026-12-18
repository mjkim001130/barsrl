# Placement region (paper Appendix D.1.3) and placement-randomized tasks

The rules of D.1.1 and D.1.2 ([initial_pose.md](initial_pose.md)) give one start pose for one placement of the
appliance. D.1.3 answers where else the appliance may stand: it decides in closed form whether a placement
exists at which both arms can take the same support pose and grasp, constructs such placements, and shows that
the valid placements form a region W of positive area. This repository uses W in two ways:

- **existence test** of the paper for each appliance on the Franka bench, `configs/start_tables/<object>_report.json`;
- **start tables**: placements drawn from W, each with the arm configurations that put both hands at the same
  grasp and support pose relative to the appliance. The `Bars-*-Placement-v0` tasks reset from them, which is
  how per-object experts are trained to start from wherever a motion planner brings the hands
  ([extending.md](extending.md)).

Code: `bars/init_pose/placement_region.py`, `bars/init_pose/arm_kinematics.py`, `bars/sim/placement.py`,
scripts `scripts/placement/1_extract_frames.py`, `2_placement_region.py`, `3_check_in_sim.py`.

## What is computed

Notation of the paper. For a hand, `r` is the horizontal distance of its reference point (the OSC control frame)
from the first-joint axis of its arm, `phi` its yaw measured from the radial direction, `theta` its azimuth
about the first joint. The appliance stands upright on the table, so a placement is `x = (p_x, p_y, yaw)` and
it fixes the height and tilt of both hands, their horizontal distance `d_h`, and their yaws `alpha_t, alpha_s`
from the line joining them. The arm bases are `b = 0.80 m` apart.

| paper | code |
|---|---|
| eq. 10, intrinsic conditions (joint ranges except joint 1, sigma_min(J) > sigma0, torque below eta tau^max for the load and for no load) | `PlacementProblem.intrinsic_ok`; `ArmModel.sigma_min`, `ArmModel.torque_ratio` |
| loads of eq. 10 | task hand: F_pull^max along the opening direction of the handle; support hand: F_s^{n,max} along the palm normal plus mu_p F_s^{n,max} against the pull (`PlacementProblem.__init__`); F values are the action wrench scales of the task (`force_limits`) |
| Proposition 1: feasibility depends on (r, phi) only | `ReachableSet` / `reachable_set`: F_a on a 1 cm x 2 deg grid around the start pose, one configuration per cell at azimuth 0; any azimuth is reached by shifting joint 1 (`PlacementProblem.solve_hand`) |
| Theorem 1, eq. 13 | `closed_form_placements` |
| closed-form construction, eq. 15 | `closed_form_placements` (both signs of the arccos), then `theta_a = gamma - omega_a` and the appliance pose that puts the two hand points there |
| (i), (ii): some q realizes each hand pose, first-joint range, clearance d > d_min | `PlacementProblem.evaluate` |
| (iii): the handle stays reachable while opening (some grasp rotation of at most 40 deg about the bar, joint ranges, sigma_min > 0, gravity torque below eta tau^max) | `PlacementProblem.handle_reachable`, 8 openings from closed to the largest goal |
| summary (H1)-(H3) | `scripts/placement/2_placement_region.py`, written to the report |

Parameters: d_min = 20 mm, sigma0 = 0.05, eta = 0.85 (task arm) and 0.9 (support arm), mu_p = 0.5, as in the
paper. The hand loads (hand + adapter, 1.297 kg on the FR3 and 1.149 kg on the Panda) are part of the gravity
torque, with the masses and centres of mass entered in the robots' Desk.

The arms are modelled with pinocchio from `assets/robots/urdf/{fr3,fer}_arm.urdf`, placed on the bench and
completed with the hand control frames read from the simulation. The model reproduces the simulation: forward
kinematics at the shipped start poses agrees to < 0.01 mm, and at the nominal placement the computed
configurations equal the shipped start poses exactly.

## Running it

```bash
# 1. frames from the simulation (Isaac Lab; one process per appliance, ~1 min each) -> configs/placement/
python scripts/placement/1_extract_frames.py --headless --objects microwave
# 2. existence test + start table (CPU, pinocchio, < 1 min) -> configs/start_tables/<object>.npz and _report.json
python scripts/placement/2_placement_region.py --object microwave [--rows 512] [--half-widths 0.08,0.08,15]
# 3. check the table in the simulation (exact collision geometry) and drop rows that fail (Isaac Lab, ~3 min)
python scripts/placement/3_check_in_sim.py --headless --object microwave --rounds 10 --prune
```

The repository ships the outputs of all three steps for the microwave, the air fryer and the fridge.

## Results on the Franka bench (shipped)

| | microwave | air fryer | fridge |
|---|---|---|---|
| nominal placement valid | yes | yes | yes |
| (H1) cells of F_t / F_s | 1613 / 1503 | 1430 / 1919 | 1229 / 1560 |
| (H2) placements constructed by eq. 15 | 4948 | 5317 | 3759 |
| (H3) constructed placements that pass, of 50 tested | 21 | 25 | 13 |
| start table: valid draws in +-8 cm, +-8 cm, +-15 deg around the nominal placement | 512 of 1580 | 512 of 737 | 512 of 1937 |
| rows kept after the simulation check (warm-up grasp held, no termination, 10 rounds) | 512 | 388 | 448 |

So an initial pose exists for every appliance and W has positive area, as the paper states for its RB5 setting.

In the simulation, with the appliance placed anywhere in the microwave table, the task hand closed on the bar
in the warm-up in 100 % of 2560 resets. The microwave policy trained at the single nominal placement
(`policies/microwave`) succeeds in 0.97 of episodes at the nominal placement but in **0.58** over the start
table (`Bars-Microwave-Placement-v0`, stage 5): experts that start from varied placements have to be trained on
them.

## The `Bars-*-Placement-v0` tasks

Same task, objective, curriculum and randomization as `Bars-<Object>-v0`. At every reset each env draws a row of
`configs/start_tables/<object>.npz`:

- the appliance root is put at that row's `(p_x, p_y, yaw)` (height unchanged);
- both arms start in that row's configuration; the task hand's fingers start as in the shipped start pose and
  close in the warm-up;
- the table-appliance weld of the welded curriculum stages is re-anchored at the new pose;
- the out-of-bound termination is measured from the episode's start pose instead of the spawn.

`bars.sim.placement.start_rows(env)` returns the row each env started from (the rollout collector stores it).

```bash
python scripts/sim/train.py --task Bars-Microwave-Placement-v0 --headless --num_envs 2048 --seed 4 --run_name mw_placement
```

## Start table format

`configs/start_tables/<object>.npz`:

| key | shape | meaning |
|---|---|---|
| `x` | N x 3 | appliance root `(p_x, p_y, yaw)` in the robot root frame (m, m, rad); row 0 is the shipped placement |
| `q_left`, `q_right` | N x 7 | FR3 and Panda joint angles (rad) that put the hands at the start grasp / support pose |
| `hand_joint_names`, `hand_joint_pos` | 12 | the task hand's start fingers (as in `configs/start_poses/<object>.json`) |
| `x_nominal`, `half_widths` | 3 | the nominal placement and the sampling box |
| `margin_*` | N | per row: sigma_min, torque ratio, r, phi, theta of each hand, clearance, largest grasp rotation used in (iii) |

## Approximations

- **Clearance.** `d(q) > d_min` is tested with spheres of 75 mm radius along the arm links against the table top,
  the appliance's axis-aligned bounding box and the other arm. On the task arm the wrist (joint 6 to the flange)
  is left out: it wraps the handle right next to the intended contact, where a bounding box cannot tell
  contact from clearance. Step 3 re-checks every row in the simulation with the exact geometry; that check, not
  the sphere model, is what the shipped tables passed.
- **Bar axis in (iii).** The grasp may rotate about the moving link's z axis, which is the bar axis for the
  vertical bars of the microwave and the fridge. The air fryer's drawer only translates, so its grasp needs no
  rotation (all shipped rows used 0 deg).
- **Grid.** F_a is computed on a 1 cm x 2 deg grid within +-25 cm and +-60 deg of the start pose, by a flood fill
  from the start pose's cell (one elbow branch of the redundant arm). Membership of an exact (r, phi) is decided by
  its nearest cell, and the configuration is then solved exactly by IK seeded from that cell.
- **Joint ranges** are strict, without margin, as in eq. 10 (`--joint-margin-deg` adds one).
