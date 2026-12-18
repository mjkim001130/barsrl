# Initial pose (paper Appendix D.1)

The initial pose of an episode is not learned. Rules compute it once per appliance, and training and the
real robot both start from it. This page explains what the rules decide, how to run them, what each step
needs, how the code maps to the paper, and where the code and the paper differ.

Code: `bars/init_pose/` (package `bars.init_pose`), entry scripts `scripts/init_pose/1_*.py` ... `6_*.py`,
inputs and released results in `configs/init_pose/`.

## What the rules decide

| hand | arm | the rule decides |
|---|---|---|
| support hand (right, Inspire RH56 FTP) | Panda | where on the appliance's top surface the four fingertip pads press (x, y, yaw) and how hard (D.1.1) |
| task hand (left, XHand) | FR3 | how the hand hooks the handle bar: a rotation theta about the bar, a slide lambda along it, a stand-off v (D.1.2) |
| both | both | a joint configuration that realizes each hand pose (eq. 10) |

D.1.3 (where the appliance may stand so that such a pose exists, in closed form) is a separate module,
`bars/init_pose/placement_region.py` (with the pinocchio arm model `bars/init_pose/arm_kinematics.py`),
described in [placement_region.md](placement_region.md).

## Inputs and outputs

Inputs (paper D.1, "Inputs"):

| input | where |
|---|---|
| robot model: kinematics, joint ranges, link masses, collision geometry | `assets/robots/franka_bimanual/franka_bimanual.usda`, read off the live Isaac stage by the planner |
| torque limits tau^max | `bars/init_pose/params.py: FRANKA_TORQUE_LIMITS` (87 / 87 / 87 / 87 / 12 / 12 / 12 N m) |
| support-hand geometry | `configs/init_pose/hand_model.json` (step 1) and the hand USD |
| task-hand reference grasps, one per handle class | `configs/init_pose/handle_grasps.json` (step 2) |
| appliance model: top surface, handle mesh, articulation | the appliance USD (`assets/objects/...`) |
| mass, base friction, release force, press cap | `configs/init_pose/scenario_franka.yaml` (mirrors `bars/objects.py`) |
| F_pull^max = 1.15 x release force, F_s^{n,max} = press cap | `Scenario.force_limits` |
| where the appliance stands | `placement` of `configs/start_poses/<object>.json`, or `--front-gap / --center-y` of step 3 |

Outputs of the planner (step 4), in `logs/init_pose/` by default:

- `<object>_start_pose.json`: the schema of `configs/start_poses/<object>.json`
  (`object`, `placement`, `joint_pos` of 7 + 7 arm joints and 12 task-hand joints, `notes`) plus a `report`
  (torque ratios, sigma_min, clearances, press force, the chosen grasp theta / lambda / v). The env ignores
  `report`. Nothing is copied into `configs/start_poses/`; that stays a deliberate manual step.
- `support_pose_<object>.json`: the full planner record (the format of `configs/init_pose/results/`).
- `family_<object>.json`: every task-hand candidate with its measurements and verdict.

## Pipeline

Install the package with the `init_pose` extra (`pip install -e .[init_pose]`: scipy, trimesh, rtree, pyyaml,
matplotlib) in the Isaac Lab environment. Steps 2a, 4, 5 and 6 need Isaac Sim 5.1 + Isaac Lab and a GPU;
step 4 also needs cuRobo (the version of the released runs was not recorded; the planner uses `IKSolver` /
`IKSolverConfig`, `RobotConfig.from_dict`, `CudaRobotModel` and `UsdHelper.get_obstacles_from_stage`). Steps 1, 2b and 3 are CPU only but need `pxr` (USD). The isaacsim pip package ships
USD, which can be used without starting the Kit app:

```bash
# CPU steps: in a subshell, so the USD paths do not leak into the shells that start Isaac Sim
(source scripts/init_pose/usd_env.sh && python scripts/init_pose/1_hand_model.py)
(source scripts/init_pose/usd_env.sh && python scripts/init_pose/3_support_region.py)
```

Any other USD build works as well (for example `pip install usd-core` in a CPU-only environment).

| step | command | what it does | needs | time |
|---|---|---|---|---|
| 1 | `python scripts/init_pose/1_hand_model.py` | support-hand model in the tool frame -> `configs/init_pose/hand_model.json` | CPU + pxr | seconds |
| 2a | `python scripts/init_pose/2_reference_grasp.py read --object <obj> --headless` (one process per appliance) | the task hand of the env's reset pose, in the handle frame -> `logs/init_pose/grasp_parts/<obj>.json` | Isaac Lab + GPU | ~1 min each |
| 2b | `python scripts/init_pose/2_reference_grasp.py combine` | merge per handle class (only if they agree) -> `logs/init_pose/handle_grasps.json` | CPU | < 1 s |
| 3 | `python scripts/init_pose/3_support_region.py [--object <obj>] [--figure-dir DIR]` | D.1.1 steps 1-2 for every support pose -> `logs/init_pose/support_region.json` (~0.6 MB) | CPU + pxr | ~5 s per appliance |
| 4 | `python scripts/init_pose/4_plan.py --object <obj> --headless` | D.1.2 and D.1.1 step 3 with eq. 10 for both arms -> start pose, record, family | Isaac Lab + cuRobo + GPU | 1.5-3 min per appliance |
| 5 | `python scripts/init_pose/5_check_candidates.py --object <obj> --headless --start-pose logs/init_pose/<obj>_start_pose.json` | D.1.2 step 2 in simulation: fingers close and hold under a pull -> `logs/init_pose/check_<obj>.json` | Isaac Lab + GPU | ~1 min |
| 6 | `python scripts/init_pose/6_refine_grasp.py --object <obj> --headless --start-pose ... --cand ...` | the later stand-off adjustment of the task hand (see below) | Isaac Lab + GPU | < 1 min per candidate |
| - | `python -m bars.init_pose.start_pose {convert,compare} ...` | record -> start-pose file; compare two records | CPU | - |

Every script has `--help` (it does not start Isaac). The shipped `hand_model.json` and `handle_grasps.json`
are inputs of step 4, so steps 3 and 4 alone reproduce a start pose. Step 3 regenerates the region the
released runs used bit for bit (checked for all three appliances), so it is not shipped as a cache.

About step 2a: the shipped `handle_grasps.json` was read off hand-taught contact poses (same task hand, same
printed bars, an earlier bench). The released env resets to the final start poses, so step 2a today reads
those poses' grasp (the hand about 15 mm closer to the bar than the reference). Keep the shipped file to
reproduce the released results.

### Placement

Step 3 stores the placement with the region; step 4 spawns the appliance there (the air fryer's riser moves
with it) and stops if the region was computed for another placement. A placement from D.1.3:

```bash
(source scripts/init_pose/usd_env.sh && python scripts/init_pose/3_support_region.py --object microwave --front-gap 0.05 --center-y 0.02)
python scripts/init_pose/4_plan.py --object microwave --headless
```

### Figures

`3_support_region.py --figure-dir DIR` draws the support region as a heat map of the press force (eq. 11);
with `--chosen configs/init_pose/results/support_pose_<obj>.json` (or a planner record) the pose the planner
chose is drawn and the region cells the arm cannot realize are hatched.

## Paper -> code

| paper | code |
|---|---|
| D.1 eq. 10, FK(q) = T | cuRobo IK in `planner.py: plan` (task arm: 256 seeds, 32 returned, 2 mm / 0.03 rad; support arm: 32 seeds, 16 returned, 0.5 mm / 0.005 rad) |
| eq. 10, q within limits | `arm_rules.py: limit_margin` >= `params.LIMIT_MARGIN_DEG` (10 deg to every soft limit) |
| eq. 10, sigma_min(J) > sigma_0 | `arm_rules.py: sigma_min` (6-D Jacobian of the hand link, finite differences on cuRobo FK), `params.SIGMA0` = 0.05 |
| eq. 10, \|J^T F + g(q)\|_i < eta tau_i^max | `arm_rules.py: TorqueModel` (point Jacobian, gravity torque, masses from PhysX); `params.ETA_TASK` = 0.85 (pull cap along the opening direction + gravity), `params.ETA_SUPPORT` = 0.9 (press cap + mu_p friction in both directions, gravity off) |
| eq. 10, d(q) > d_min | `arm_rules.py: Scene.sphere_clearance` (table, riser, body, closed part, opening sweep), `arm_rules.py: min_gap` (support arm + hand vs the task arm), `params.D_MIN` = 20 mm |
| D.1.1 grid 5 mm x 5 deg | `support_region.py: search`, `params.GRID_RES`, `params.YAW_STEP_DEG` |
| D.1.1 step 1: pads + d_min border on the top surface | `support_region.py: search` (`params.PAD_MARGIN` = 20 mm, `PART_MARGIN` = 20 mm from the moving part) |
| D.1.1 step 1: slope < 15 deg, pad heights within 5 mm | `params.MAX_TILT_DEG`, `params.FLAT_TOL`; `surface_grid.py: object_height_map` |
| D.1.1 step 1: thumb and palm over free space | `hand_model.py: cell_groups` (cells below the pad plane), `support_region.py: search` |
| D.1.1 step 1: clear of the volume swept by the moving part | `support_region.py: search` (part moved through its range in 17 steps, height-aware), `appliance_model.py: opening` |
| D.1.1 step 1: >= 100 mm from the handle | `params.HANDLE_CLEARANCE` |
| D.1.1 step 2, eq. 11 | `support_region.py: required_press_ratio`; r_c from `surface_grid.py: footprint`; rho_max = `params.RHO_DESIGN`, mu_p = `params.MU_PALM` = 0.5 |
| D.1.1 step 3: sort by f*, ties by distance to the handle | `planner.py: plan` (`np.lexsort` on press force, handle distance) |
| D.1.1 step 3: first pose some q_sup realizes (eq. 10, d includes the task arm at its initial pose) | `planner.py: plan`, support-hand section |
| F_s^{n,max} = 40 N | scenario `press_cap_N` (see mismatches) |
| D.1.2 handle frame: min-volume box, z along the bar, x away from the body | `appliance_model.py: bar_frame` |
| D.1.2 handle classified by box dimensions, one reference grasp per class | `appliance_model.py: classify_handle`, `reference_grasp.py: read_taught_grasp, combine` |
| D.1.2 step 1: T_handle Rot_z(theta) Trans(lambda z + v n_perp) T_ref | `reference_grasp.py: family` (`params.FAMILY_ROT_DEG`, `FAMILY_SLIDE_M`, `FAMILY_BACKOFF_M`) |
| D.1.2 step 2: fingers reach the handle without penetrating, hand clears the table | `grasp.py: GraspContact.measure, contact_verdicts` |
| D.1.2 step 2: fingers wrap the bar when closed in simulation | `candidate_check.py: run` (`params.DISTAL_FLEX_MIN` = 1.2 rad, `HELD_FRACTION`) |
| D.1.2 step 3: realized by some q_task (eq. 10), largest torque margin | `planner.py: plan`, task-hand section |
| D.1.2 step 3: handle stays reachable while opening | the task hand's path is added to the opening sweep the support arm must clear (`Scene.add_riding`); the reachability of the handle while opening is condition (iii) of D.1.3 (`placement_region.py`) |
| D.1.3 | `placement_region.py` |

## Mismatches between the paper's text and the code that produced the released poses

The numbers were not changed; they are listed here.

1. **Press cap.** The paper states F_s^{n,max} = 40 N. The scenario uses each task's support-arm action
   scale: 40 N microwave, 50 N fridge, 70 N air fryer (`max(40, brace_press_n(...))` in `bars/sim/env_cfg.py`).
2. **rho_max in eq. 11.** The paper defines rho_max = F_pull^max / F_slip. The code uses rho = 2 for every
   appliance, with mu = the base friction of the scenario (no slip-efficiency factor). With the numbers of
   `bars/objects.py`, F_pull^max / F_slip is 1.98 (microwave), 2.04 (fridge) and 4.55 (air fryer).
3. **Stand-off v.** The paper gives v in [-10, 10] mm; the released runs used v in {0, 5, 10} mm (never
   negative), on top of a fixed 1 mm safety back-off of the reference grasp (`safety_backoff_mm`).
4. **Family defaults.** The old script's defaults were theta step 5 deg, lambda +-20 mm, v = 0; the released
   runs passed theta -40..40 step 10 deg, lambda -20..40 step 10 mm, v 0..10 step 5 mm (189 candidates).
   The new defaults are the released values.
5. **Hand-to-table clearance.** The task hand (D.1.2 step 2) must clear the table and riser by 10 mm, not
   d_min = 20 mm (`params.HAND_TABLE_CLEARANCE`).
6. **Overhang margin.** The thumb and palm casing must be over free air and clear of the swept volume within
   12 mm, not d_min (`params.OVERHANG_MARGIN`).
7. **Support hand vs table / body.** The non-pressing parts of the support hand (thumb, casing, palm) plus
   the arm must clear table, riser and body by d_min only if some pose can; otherwise it is reported, not
   enforced. In all three released runs no reachable pose could (sphere cover, best 2.1 / 2.6 / 4.6 mm for
   microwave / air fryer / fridge), so it was reported only (chosen poses: 2.1, 1.6, 3.1 mm to the body).
   The arm links themselves keep d_min from the scene, including the opening sweep.
8. **Torque test.** Eq. 10 is stated for F and F = 0. The code tests the task arm with the pull cap plus
   gravity (eta = 0.85) and the support arm with the press cap plus palm friction, gravity off as in training
   (eta = 0.9); the support arm's torque with gravity is reported only. F = 0 is not tested separately.
9. **Ties.** Among configurations within 5 percentage points of the best torque margin, the one closest to
   the Franka ready posture is taken (task hand: also among candidates). The paper only names the torque margin.
10. **"Take the next" (D.1.2).** If the task hand's choice leaves the support hand no pose, the planner stops
    with an error instead of trying the next grasp; rerun with a smaller family. The released runs never hit
    this. If no task-hand candidate passes every rule, the planner falls back to the lowest-torque reachable
    one and marks `all_rules_met: false` (not the case in the released runs).
11. **Closing in simulation.** The released runs tested the "ok" candidates with contacts only (four fingers
    on the bar after the warm-up and for 99.9 % of a 45-step full pull). The paper's distal-flex criterion
    (>= 1.2 rad) was read off the warm-up of the refinement step. `5_check_candidates.py` checks both;
    `--distal-min 0` gives the released test.
12. **Extra prefilters in D.1.1 step 1.** A coarse reach bound (pads within 1.105 m of the support arm's
    shoulder) and an arm-side rule (casing and thumb on the support arm's side of the appliance's centre line)
    are applied; neither is in the paper. The 100 mm handle clearance is measured from the handle's grip point.

## How the shipped start poses were obtained

`configs/start_poses/<object>.json` = the planner output of the released runs (`configs/init_pose/results/`),
then a stand-off adjustment of the task hand (step 6):

- **Support arm**: exactly the rule output (`support_arm_joints` of `results/support_pose_<obj>.json`, rounded
  to 1e-5 rad), for all three appliances.
- **Task arm and hand**: the rule's grasp (theta, lambda, v) and configuration, then the hand moved onto the bar.
  At the rule's stand-off the distal finger joints could not close during the env's grip-closing warm-up and
  the hand slid off the bar (microwave: within about 12 steps of the pull). With step 6, the hand was moved about 15 mm
  closer and the closing and holding were checked with a scripted pull:
  - microwave: rule grasp theta = 0 deg, lambda = +10 mm, v = 10 mm; hand then at (2.7, -45.0, 31.1) mm in the env's
    handle frame (the rule had it at (3.2, -61.8, 26.2) mm); thumb open (0.1053 / 0.05 rad);
  - air fryer: the notes name a later run (theta +20 deg, lambda 0 mm, stand-off 15 mm) whose record is not in the
    release; the released record (`results/support_pose_airfryer.json`) chose theta +20 deg, lambda -10 mm, v 10 mm.
    The support arm is identical in both. The hand was then moved 15 mm closer and the four proximal finger
    joints opened from 1.727 to 1.62 rad so they do not start inside the handle;
  - fridge: rule grasp theta +20 deg, lambda -10 mm, v 10 mm; the task hand was then given the orientation of the
    hand-taught grasp and moved 11 mm closer (the thumb reaches the bar). The fridge pose is for simulation only
    (its top is too high for the support hand on the real bench).

`results/r5_ik_reference.json` holds the arm angles the env was reset to while the released runs were made;
cuRobo uses them as the IK retract configuration, so `--ik-reference` reproduces those runs' IK.

## Reproducing the released microwave result (GPU)

```bash
(source scripts/init_pose/usd_env.sh && python scripts/init_pose/3_support_region.py --object microwave)
python scripts/init_pose/4_plan.py --object microwave --headless \
    --ik-reference configs/init_pose/results/r5_ik_reference.json
python -m bars.init_pose.start_pose compare logs/init_pose/support_pose_microwave.json \
    configs/init_pose/results/support_pose_microwave.json        # exit 0 = press, pose, grasp, joints (1 deg), counts agree
# the shipped task-arm pose from it:
python scripts/init_pose/6_refine_grasp.py --object microwave --headless \
    --start-pose logs/init_pose/microwave_start_pose.json \
    --cand "mw:2.7,-45.0,31.1:0.1053,0.05" --out logs/init_pose/microwave_start_pose_refined.json
```

Expected (released run): 962 support poses after steps 1-2, region optimum 36.2 N; 189 task-hand candidates,
2 "ok", chosen theta 0 deg / lambda +10 mm / v 10 mm with 84.3 % real torque (joint 6); 25 support poses
reachable, 17 clear of the task arm; chosen press 36.2 N at palm (0.245, -0.259) m, yaw 180 deg, support arm
85.3 % (simulation) of the worst joint limit. The robot asset and cuRobo version can shift IK solutions
slightly; the comparison tolerates 1 deg per joint.

What we got when re-running this release with cuRobo 0.7.8 (built for CUDA 12.8, RTX 5090 Laptop GPU):

- **Support hand (D.1.1): reproduced.** 962 region poses, 25 reachable, 17 clear of the task arm; press 36.2 N at
  the same palm pose; the seven Panda joints equal `configs/start_poses/microwave.json` to 1e-5 rad.
- **Task hand (D.1.2): every candidate's geometry reproduced** (contact, penetration, clearances of all 189
  candidates agree to < 0.01 mm), **but not the choice.** The released grasp (0 deg, +10 mm, 10 mm) was accepted
  with a real torque ratio of 84.3 %, just under the 85 % margin. cuRobo 0.7.8 returns an elbow configuration
  0.9 deg farther from the joint limits for it, which scores 85.1 %, so no candidate passes every rule and the
  planner falls back to the best available one (10 deg, -20 mm, 10 mm), which then fails the hand-table
  clearance. A choice this close to a margin depends on the IK solution of a redundant arm; use the shipped
  start pose (which also includes the later stand-off refinement) rather than a re-run to reproduce the paper.
- **Closing test (step 5) on the two "ok" candidates of the released family:** both fail (distal joints reach
  only 0.18 and 0.61 rad in the warm-up, fingers on the bar for 9 % and 47 % of the pull). This is why the
  shipped pose moved the hand closer to the bar.
- **Refinement (step 6) of the shipped pose** (`--cand "mw:2.7,-45.0,31.1:0.1053,0.05"`): distal joints at 1.55 rad
  after the warm-up, the door 0.84 rad open after 1 s of the scripted pull, as recorded when the pose was chosen.

## Limitations

- Bar handles only: the handle frame and the classification assume a straight bar, and a handle class needs
  a reference grasp recorded once on some appliance carrying it.
- Hinged doors and drawers only (revolute or prismatic joint with a horizontal handle motion).
- The support hand presses straight down on an upward-facing top surface with its four fingertip pads; its
  joints are fixed at zero.
- Torques are static, at the initial pose only; what happens while opening is left to the policy (and to
  condition (iii) of D.1.3).
- Clearances use sphere covers (up to 4 mm larger than the collision hulls) and surface samples.
- The planner needs the Isaac Lab task of the appliance (it reads masses, joint limits and collision geometry
  from the live simulation); a new appliance needs a task config first.
- The stand-off adjustment of step 6 is a manual step with recorded inputs (microwave) rather than a rule.
