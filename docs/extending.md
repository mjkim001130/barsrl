# Extending BARS-RL: motion planning, per-object experts, distillation

BARS-RL starts every episode with the hands already on the appliance, at one placement per appliance, and
observes the appliance through a marker tracker. The natural extension removes these assumptions:

```
 home pose --(1) motion planner--> grasp / support pose --(2) close the hand--> (3) per-object RL expert
                                                                                        |
                                    (5) one policy from point clouds, proprioception,   | (4) many successful
                                        wrist F/T and touch  <------- distillation -----+     rollouts
```

This page lists what the repository already provides for each stage and where new code goes. Stages (1) and (5)
are not implemented here.

## (1) Motion planner to the start pose

What the planner needs, and where it is:

| need | where |
|---|---|
| goal joint configurations of both arms for a given appliance placement | a row of `configs/start_tables/<object>.npz`: `x` (placement), `q_left`, `q_right`; any other placement: `PlacementProblem(name).evaluate(x)` ([placement_region.md](placement_region.md)) |
| goal hand poses (task-hand grasp, support palm) in the appliance frame | `PlacementProblem(name).hands[role].T_obj_hand`; world pose for a placement: `.hand_root(role, x)` |
| arm kinematics and limits | `assets/robots/urdf/{fr3,fer}_arm.urdf` (meshes from `franka_description`), bases from `configs/placement/<object>_frames.json` (`arms.*.T_root_link0`), the hand frames on the flanges (`bars.init_pose.arm_kinematics.bench_arms`) |
| hand + adapter geometry | `assets/robots/franka_bimanual/` (USD), `assets/robots/adapters/` (meshes) |
| scene obstacles | table and mounts: `bars/layout.py`; appliance: its USD in `assets/objects/` (bounding box in the frames file) |
| a feasible approach | the D.1 rules ensure the end configuration satisfies eq. 10 and the clearance; the path to it is the planner's job |
| cuRobo | built and tested as in [installation.md](installation.md); the initial-pose planner (`bars/init_pose/arm_rules.py`) already builds cuRobo arm models of this rig from the live Isaac stage, a starting point for a trajectory planner |

The task hand should arrive with its fingers in the start shape (`hand_joint_names` / `hand_joint_pos` of the start
table, the same as in `configs/start_poses/<object>.json`): the grasp keeps a stand-off from the bar so the fingers
can close onto it. The support hand arrives flat, its fingertip pads a few millimetres above the top surface.

## (2) Closing the hand

Already part of every episode: the first 25 control steps (`bars/sim/env.py`, `WARMUP_STEPS`) close the task
hand's knuckles, then its distal joints from step 10, while the arms hold their configuration and the latch stays
shut. A planner-driven episode can keep this warm-up unchanged once the arms are at the goal configuration. On
the real robot the same warm-up is run by `bars.real.runner`.

## (3) Per-object experts with varied placement

`Bars-<Object>-Placement-v0` resets the appliance anywhere in the shipped start table (placements of W within
+-8 cm, +-8 cm, +-15 deg of the nominal one) with matching arm configurations. A policy trained at one placement
does not transfer (microwave: 0.97 -> 0.58), so train one expert per appliance on these tasks:

```bash
python scripts/sim/train.py --task Bars-Microwave-Placement-v0 --headless --num_envs 2048 --seed 4 \
    --max_iterations 1500 --run_name microwave_placement
```

Wider placements: regenerate the table with a larger box (`2_placement_region.py --half-widths 0.15,0.15,30`),
check it in simulation (`3_check_in_sim.py --prune`). The observation already contains everything placement-
dependent in the robot root frame (end-effector poses), and the appliance drift is measured from the episode's
own start pose.

## (4) Rollouts for distillation

```bash
python scripts/sim/collect_rollouts.py --headless --task Bars-Microwave-Placement-v0 \
    --checkpoint logs/rsl_rl/bars/<expert run>/model_1500.pt --episodes 5000 --out data/rollouts/microwave
```

One `.npz` per successful episode: the expert's 217-D observation and 14 privileged inputs, its actions, every
joint of the robot, the appliance pose and opening, the start-table row and placement; `meta.json` holds the
observation layout. The first 25 rows are the warm-up.

## (5) Distillation into a vision policy

What changes from the expert's inputs to the student's:

| expert input (`obs_policy` slice, see `meta.json`) | student |
|---|---|
| `joint_pos`, `joint_vel`, `pull_grip`, `support_grip`, `ee_pose` | same (proprioception) |
| `pull_wrist_ft`, `support_wrist_ft` | same (joint-torque estimate on the real arms) |
| `pull_tactile`, `support_tactile` | same, or the subset the real hands measure (the XHand's fingertips; `docs/real_robot.md` section 9) |
| `door_progress`, `object_drift` (from the AprilTag tracker on the real robot) | to be inferred from point clouds |
| `door_goal`, `door_goal_error` | goal given as a command |

To record point clouds, add a camera to the scene config (`SceneCfg` in `bars/sim/env_cfg.py`, e.g. an Isaac
Lab `TiledCameraCfg` with `data_types=["distance_to_image_plane", "semantic_segmentation"]` placed like the real
overhead camera), run with `--enable_cameras`, and store its output in `collect_rollouts.py` next to the other
arrays (the camera pose is constant per env, so store it once in `meta.json`). On the real robot the camera is the
RealSense that the tracker already uses (`bars/real/tracker/`).
