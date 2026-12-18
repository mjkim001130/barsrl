# Installation

BARS-RL has three parts with different requirements. Install only what you need.

| Part | What it does | Needs |
|---|---|---|
| `bars.sim` | train, evaluate and export policies in simulation | Linux, NVIDIA GPU (16 GB+), Isaac Sim 5.1 + Isaac Lab 2.3 |
| `bars.init_pose` | the initial-pose rules of App. D.1 (start poses, placement region) | the D.1.1/D.1.2 planner: Isaac Lab + cuRobo (GPU); the D.1.3 placement region: CPU only (pinocchio) |
| `bars.real` | run an exported policy on the two real Franka arms | Ubuntu PC with two wired NICs, libfranka per arm, the hands, a RealSense camera; no GPU |

Everything was developed and tested on Ubuntu 24.04 with an RTX 5090 Laptop GPU (24 GB), NVIDIA driver 580,
Python 3.11, Isaac Sim 5.1.0, Isaac Lab 2.3.2, rsl-rl-lib 5.0.1 and torch 2.7.0+cu128.

---

## 1. Simulation (`bars.sim`)

### 1.1 Driver

Isaac Sim 5.1 needs a recent NVIDIA driver. We use **driver 580** (`nvidia-smi` shows `580.xx`). Newer driver
branches crashed Isaac Sim 5.1 on our machine at startup; if you see a crash in the renderer on start, check the
driver first.

### 1.2 Python environment with Isaac Sim and Isaac Lab

```bash
conda create -n bars python=3.11 -y
conda activate bars
pip install --upgrade pip

# Isaac Sim 5.1 (pip build; brings torch 2.7.0+cu128)
pip install "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com

# Isaac Lab 2.3 from source
git clone https://github.com/isaac-sim/IsaacLab.git
cd IsaacLab
git checkout v2.3.2
./isaaclab.sh --install none      # isaaclab, isaaclab_assets, isaaclab_rl, isaaclab_tasks, ... (no extra RL libs)
cd ..
```

Accept the Omniverse EULA the first time Isaac Sim starts (`OMNI_KIT_ACCEPT_EULA=YES` skips the prompt).
See the [Isaac Lab installation guide](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/pip_installation.html)
if a step fails; nothing in this repository depends on a particular install method.

### 1.3 This repository

```bash
git clone <this repository> bars-rl
cd bars-rl
pip install -e ".[sim]"           # bars + rsl-rl-lib 5.0.1, tensorboard, imageio
pip install -e ".[sim,wandb]"     # optional: log to Weights & Biases (train.py --logger wandb)
```

Install it **editable** (`-e`): the configs find the USD assets next to the source tree (`bars/paths.py`).
`rsl-rl-lib` is pinned to 5.0.1, the version the released policies and configs were made with.

### 1.4 Check

```bash
# the released microwave policy in its task: expect a success rate of about 0.97 (about 3 min)
python scripts/sim/eval.py --headless --task Bars-Microwave-v0 --policy policies/microwave/policy.pt \
    --num_envs 128 --episodes 512
```

The log shows warnings like `Unresolved reference prim path ... fr3_physics.usd@</visuals/fr3_link8>`: the URDF
importer left an empty visual on the flange link. They are harmless.

### 1.5 Memory and speed

Training uses 2048 parallel envs by default in our runs (`--num_envs 2048`); it peaks at about 20 GB of GPU
memory and takes about 6.5 hours for 1500 iterations on the laptop GPU above. Run one Isaac process at a time on a
GPU: two processes with this many envs do not fit in 24 GB.

---

## 2. Initial-pose rules (`bars.init_pose`)

```bash
pip install -e ".[init_pose]"     # scipy, trimesh, rtree, pyyaml, matplotlib
```

- **D.1.3 placement region** (`scripts/placement/2_placement_region.py`) is pure python and also needs
  pinocchio: `conda install -c conda-forge pinocchio` (or `pip install pin`). We used pinocchio 2.7.
  Step 1 (`1_extract_frames.py`) and step 3 (`3_check_in_sim.py`) run in Isaac Lab (section 1).
- **D.1.1 / D.1.2 planner** (`scripts/init_pose/`) runs inside Isaac Lab and solves the arm IK with
  [cuRobo](https://curobo.org) **0.7.x** (the planner uses its 0.7 API; we verified 0.7.8). cuRobo compiles CUDA
  kernels against the installed torch, so it needs a CUDA toolkit matching torch (12.8 for Isaac Sim 5.1). What
  worked for us without touching the main environment: a CUDA toolkit in its own conda prefix and a venv on
  top of the Isaac environment:

  ```bash
  conda create -y -p ~/cuda128 -c nvidia/label/cuda-12.8.1 cuda-nvcc cuda-cudart-dev cuda-cccl cuda-libraries-dev
  ln -sfn ~/cuda128/targets/x86_64-linux/lib ~/cuda128/lib64
  python -m venv --system-site-packages ~/venvs/bars-curobo        # with the Isaac env's python
  git clone https://github.com/NVlabs/curobo.git && git -C curobo checkout v0.7.8
  export CUDA_HOME=~/cuda128 PATH=~/cuda128/bin:$PATH CPATH=~/cuda128/targets/x86_64-linux/include \
         TORCH_CUDA_ARCH_LIST="12.0"                                 # your GPU's compute capability
  ~/venvs/bars-curobo/bin/pip install --no-deps "setuptools_scm==8.1.0" yourdfpy lxml
  ~/venvs/bars-curobo/bin/pip install --no-build-isolation --no-deps -e curobo   # ~10 min
  ```

  Then run the planner with `~/venvs/bars-curobo/bin/python` (and the same `CUDA_HOME`). `--no-deps` keeps pip
  from replacing the numpy and torch of Isaac Sim. Details and expected results: [initial_pose.md](initial_pose.md).
- The URDFs in `assets/robots/urdf/` reference their meshes as `package://franka_description/...`. The kinematics
  (all that pinocchio needs here) is in the URDF itself. A tool that also loads the meshes (a motion planner,
  a viewer) needs [franka_description](https://github.com/frankaemika/franka_description) on its package path.

---

## 3. Real robot (`bars.real`)

The full setup (hardware, real-time kernel, network, libfranka per arm, hands, camera, calibration) is in
[real_robot.md](real_robot.md). The short version:

```bash
# system packages
sudo apt install build-essential cmake libeigen3-dev libpoco-dev librealsense2-utils
# libfranka: one build per arm (Panda: 0.9.x, FR3: the version matching its system image, e.g. 0.18.x)
# Python (any env with torch; no Isaac needed)
pip install -e ".[real]"
# C++ arm server and tools
cmake -S cpp -B cpp/build_panda -DFranka_DIR=<libfranka 0.9 build> && cmake --build cpp/build_panda
cmake -S cpp -B cpp/build_fr3   -DFranka_DIR=<libfranka 0.18 build> && cmake --build cpp/build_fr3
# robot-free end-to-end test of a policy package
python -m bars.real.test_deploy --spec policies/microwave --e2e
```

Use `opencv-python` (with GUI) for the tracker's preview windows, not `opencv-python-headless`; do not install both.
