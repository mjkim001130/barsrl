# BARS-RL

**Accepted to ICLR 2027** | [Project Page](https://mjkim001130.github.io/barsrl/) | [Paper (PDF)](https://mjkim001130.github.io/data/bars-rl.pdf)

Code for **BARS-RL: Bimanual Articulated-Object Manipulation under Resistance with Stabilization**: a task hand pulls the handle of a door or
drawer while a support hand presses on the appliance so that it does not slide. This repository holds the
Franka version that ran on real robots:

- **left / task arm:** Franka Research 3 + XHand1, pulls the handle
- **right / support arm:** Franka Panda + Inspire RH56 FTP, presses on the appliance

| part | what | docs |
|---|---|---|
| `bars/sim` | Isaac Lab tasks (microwave, air fryer, mini fridge), PPO training, evaluation, export to the robot | [training.md](docs/training.md) |
| `bars/init_pose` | the initial-pose rules of App. D.1: support hand, task-hand grasp, arm feasibility, and the placement region in closed form | [initial_pose.md](docs/initial_pose.md), [placement_region.md](docs/placement_region.md) |
| `bars/real`, `cpp/` | running an exported policy on the two arms: 1 kHz arm servers (libfranka), policy runner, hand drivers, AprilTag tracker, calibration | [real_robot.md](docs/real_robot.md) |
| `policies/` | the two policies that ran on the real robot (microwave, air fryer) | [training.md](docs/training.md#released-policies) |
| | motion planner, per-object experts with varied placement, rollouts for distillation | [extending.md](docs/extending.md) |

Installation for each part: [docs/installation.md](docs/installation.md).

## Quick start

```bash
# simulation (Isaac Sim 5.1 + Isaac Lab 2.3 installed, docs/installation.md)
pip install -e ".[sim]"
python scripts/sim/eval.py --headless --task Bars-Microwave-v0 --policy policies/microwave/policy.pt   # ~0.97 success
python scripts/sim/train.py --headless --task Bars-Microwave-v0 --num_envs 2048 --seed 4 --run_name microwave

# placement region of App. D.1.3 and the placement-randomized task
python scripts/placement/2_placement_region.py --object microwave
python scripts/sim/train.py --headless --task Bars-Microwave-Placement-v0 --num_envs 2048 --run_name mw_placement

# real robot side, without a robot: the full runner against mock arms and a fake tracker
pip install -e ".[real]"
python -m bars.real.test_deploy --spec policies/microwave --e2e
```

## Assets

The Franka arm models are converted from Franka's `franka_description`. The hand models (XHand1, Inspire RH56
FTP), the adapters and the appliance models are included for research use; check their original licenses before
redistributing them.

## Citation

If you find this code useful for your research, please cite our ICLR 2027 paper:

```bibtex
@inproceedings{kim2027barsrl,
  title     = {BARS-RL: Bimanual Articulated-Object Manipulation under Resistance with Stabilization},
  author    = {Kim, Minjae and Lee, Junhyeok and Prada, John and Jeong, Junhan and Park, Chanmi and Lee, Yongseok},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```
