# Training in simulation

The tasks are Isaac Lab manager-based RL environments (`bars/sim/`), trained with PPO from rsl-rl. Install
first: [installation.md](installation.md).

## Tasks

| id | what |
|---|---|
| `Bars-Microwave-v0` | side-hinged door of a microwave (the real microwave policy was trained on it) |
| `Bars-Airfryer-v0` | prismatic drawer of an air fryer on an 80 mm riser |
| `Bars-Fridge-v0` | side-hinged door of a mini fridge (simulation only: the support hand cannot reach its top on the real bench) |
| `Bars-Airfryer-RealRig-v0` | the air fryer with the real rig's force limits (the real air-fryer policy was trained on it, see below) |
| `Bars-<Object>-Placement-v0` | appliance placement drawn from the placement region of App. D.1.3 ([placement_region.md](placement_region.md)) |
| `Bars-<Object>-PoseNoise-v0` | +-1 cm, +-3 deg placement error at reset with the arms at the shipped start pose |
| `Bars-{Microwave,Airfryer}-SingleArm-v0` | single-arm baseline: same objective and curriculum, support arm parked |

The bench (table, mounts, robot spacing) is `bars/layout.py`; each appliance's placement and the start pose of
both arms are `configs/start_poses/<object>.json`; the per-appliance constants are `bars/objects.py`; the robot
is `bars/robot_spec.py` + `bars/sim/robot.py`.

## The method in one table

| | |
|---|---|
| episode | 10 s at 30 Hz (sim 120 Hz, decimation 4). The task hand starts on the handle and the support hand on the appliance (start pose of App. D.1). The first 25 steps are a scripted warm-up: the task hand's fingers close on the bar (distal joints from step 10) while the arms hold and the latch stays shut; the policy acts from step 25. |
| actor observation (217) | arm joint positions and velocities (14 + 14, relative to the ready pose), both control-frame poses in the robot root frame (2 x 7), task-hand joints (12), task wrist F/T (6), task-hand tactile (9 links x 4), support-hand joints (12), support wrist F/T (6), support tactile (17 pads x 4), door opening, goal, goal error (1 + 1 + 1), appliance drift since reset (7), last action (25). Raw physical units; the wrist F/T is modelled as the real robots estimate it (joint-torque observer with load-model error, drift, lag and noise). |
| critic observation (231) | the actor's plus 14 privileged: contact margins (3), true friction coefficients (3), door resistance (4), latch threshold (1), base contact force (3) |
| action (25) | per arm a hybrid operational-space command: 6-D relative pose and one force axis (task arm: the handle's travel direction in the door frame; support arm: the palm normal), plus one grip command for the task hand. Layout `[0:12]` task arm, `[12]` grip, `[13:25]` support arm. Wrench scales: task arm 1.15 x release force, support arm the press cap. The support press is floored at 5 N. |
| controller | operational-space control with inertial decoupling and a null-space posture term (7-DoF arms), gravity off (the real arms compensate gravity themselves); the real arm server implements the same law (`cpp/osc.hpp`) |
| reward | `2 progress + 0.02 pull + 0.02 settle + 0.02 w_b brace + 10 success - 0.003 time - 0.02 body - 0.01 action - w_s (0.04 margin + 0.04 overgrip + 0.04 off-axis)` (`RewardsCfg`, `bars/sim/mdp/rewards.py`) |
| success | at the goal and stopped, peak appliance drift < 30 mm, appliance upright, fingers holding, contact margins >= 0 |
| latch | the door is held by a fixed joint that releases once the pull along the opening direction exceeds F_res = rho F_slip for 0.15 s, with F_slip = eta mu_b m g |
| curriculum (6 stages, `uniform_stages`) | 0: appliance welded to the table, free hinge, nothing randomized. 1-4: welded -> free (free share 0.25 / 0.5 / 0.75 / 1), rho ~ U(0.1, 0.5). 5: free appliance, rho ~ U(0.4, 2.0), full hinge drag and sensor noise. Promotion on the free-base success rate. |
| randomization | appliance mass x U(0.85, 1.15), every friction coefficient x U(0.8, 1.2), table friction mu_b ~ U(0.15, 0.6), hinge drag, latch threshold (rho), observation noise (stage 5) |
| PPO | actor and critic MLP 512-256-128 (ELU), observation normalization, 32 steps per env per iteration, 5 epochs x 4 mini-batches, lr 1e-3 adaptive (KL 0.01), gamma 0.99, lambda 0.95, entropy 0.005, initial std 0.5 (`bars/sim/agent_cfg.py`) |

## Train

```bash
python scripts/sim/train.py --task Bars-Microwave-v0 --headless --num_envs 2048 --seed 4 \
    --max_iterations 1500 --run_name microwave_seed4
```

- Logs and checkpoints (`model_<it>.pt` every 250 iterations) go to `logs/rsl_rl/bars/<date>_<run_name>/`, with the
  full resolved configs in `params/env.yaml` and `params/agent.yaml`. TensorBoard by default; `--logger wandb`
  for Weights & Biases.
- `--checkpoint <model.pt>` resumes the weights; add the hydra override `env.init_stage=<k>` to also resume at a
  curriculum stage. Any other hydra override works, e.g. `env.rewards.brace.weight=0.0`.
- The released microwave policy: 1500 iterations, 2048 envs, seed 4, about 6.5 h on one 24 GB laptop GPU; it
  reached stage 5 with a training success rate of 0.86 (stochastic actions).

## Evaluate, record, export

```bash
# success rate over N finished episodes at a curriculum stage (deterministic actions)
python scripts/sim/eval.py --headless --task Bars-Microwave-v0 --checkpoint logs/rsl_rl/bars/<run>/model_1500.pt
python scripts/sim/eval.py --headless --task Bars-Microwave-v0 --policy policies/microwave/policy.pt

# videos, one episode per file, named by how the episode ended
python scripts/sim/record_video.py --headless --enable_cameras --task Bars-Microwave-v0 \
    --checkpoint logs/rsl_rl/bars/<run>/model_1500.pt --stage 5 --episodes 6 --out logs/videos/microwave

# deploy package for the real robot: TorchScript actor (normalizer inside) + deploy_spec.json
python scripts/sim/export_policy.py --headless --task Bars-Microwave-v0 \
    --checkpoint logs/rsl_rl/bars/<run>/model_1500.pt --out policies/my_microwave

# expert rollouts for distillation (docs/extending.md)
python scripts/sim/collect_rollouts.py --headless --task Bars-Microwave-Placement-v0 \
    --policy policies/microwave/policy.pt --episodes 1000 --out data/rollouts/microwave
```

`deploy_spec.json` holds everything the real side needs, read from the environment rather than copied by hand:
the observation layout with clips, joint lists and default positions, the frames of the control bodies on the
flanges and of the arm bases, the action layout and gains, the door task frame fitted in simulation, the start
pose, the press floor, goal range and tolerances, per-pad tactile statistics, and reference observation /
action pairs that `bars.real.test_deploy` replays.

## Released policies

| | `policies/microwave` | `policies/airfryer` |
|---|---|---|
| ran on the real robot | yes, the successful microwave runs | yes, the successful air-fryer runs |
| task to evaluate it in | `Bars-Microwave-v0` | `Bars-Airfryer-RealRig-v0` |
| success in that task (stage 5, 512 episodes) | 0.97 | 0.85 |
| trained with this code | yes: the dumped task config equals the training run's `params/env.yaml` except for `log_dir` | from the same code with the settings of `Bars-Airfryer-RealRig-v0` (reconstructed, see below) |

**Real-rig values.** The air-fryer policy that ran on the real robot was trained on another machine with three
settings changed for the real rig, all visible in its `deploy_spec.json` / `setup.json`:

| setting | `Bars-Airfryer-v0` | the real-rig policy (`Bars-Airfryer-RealRig-v0`) |
|---|---|---|
| task-arm wrench cap | 1.15 x 51.2 N = 58.9 N | 1.15 x 31.1 N = 35.8 N (latch release measured on the real drawer) |
| support-arm press cap | 70 N | 40 N (F_s^{n,max} of the paper) |
| start pose | `configs/start_poses/airfryer.json` | `configs/start_poses/airfryer_realrig.json` (solved again for these limits) |

`Bars-Airfryer-RealRig-v0` restores those three; in it the released policy succeeds in 0.85 of episodes, while
in `Bars-Airfryer-v0` (other start pose and caps) it fails. Changing the release-force constants themselves
(which also rescale the hinge drag and the off-axis cost) did not change this (0.84), so the three settings
above are the ones that matter. The training config of that run was not preserved, so other unlisted
differences cannot be ruled out. The microwave policy needs none of this: its training config is identical to
`Bars-Microwave-v0`.

## Known warnings

`Unresolved reference prim path ... fr3_physics.usd@</visuals/fr3_link8>` (and `fer_link8`): the flange link has an
empty visual from the URDF import. Harmless.
