# Running BARS-RL on the real bimanual Franka rig

This guide takes a released policy (`policies/<task>/policy.pt` + `deploy_spec.json`; your own training runs are
exported to the same format with `scripts/sim/export_policy.py`) to the real robots: what
hardware is needed, how to set up the PC, build the C++ arm servers, bring up the hands and the camera tracker, and
run an episode. Everything here was used for the real-robot runs on 2026-11-14/15 (microwave and air fryer
successes). Placeholders in angle brackets (`<FR3_IP>`, `<PANDA_IP>`, `<NIC>`) are values of your own setup.

Contents

1. [Overview](#1-overview)
2. [Hardware](#2-hardware)
3. [PC and OS setup](#3-pc-and-os-setup)
4. [Building libfranka and the C++ programs](#4-building-libfranka-and-the-c-programs)
5. [Python environment](#5-python-environment)
6. [Offline checks (no robot)](#6-offline-checks-no-robot)
7. [Hands: bring-up](#7-hands-bring-up)
8. [End-effector load (Desk) and tool identification](#8-end-effector-load-desk-and-tool-identification)
9. [Tactile calibration](#9-tactile-calibration)
10. [Object-state tracker (RealSense + AprilTag)](#10-object-state-tracker-realsense--apriltag)
11. [Placing the appliance](#11-placing-the-appliance)
12. [Running an episode](#12-running-an-episode)
13. [Logs](#13-logs)
14. [Safety limits](#14-safety-limits)
15. [Troubleshooting](#15-troubleshooting)
16. [Observation and action conventions](#16-observation-and-action-conventions)
17. [File map](#17-file-map)

---

## 1. Overview

- **Left / pull / task arm**: Franka Research 3 (FR3) with an XHand1 (left hand) on an adapter. It hooks the handle
  and pulls the door or drawer.
- **Right / support arm**: Franka Panda (FER) with an Inspire RH56 FTP (right hand) on a bracket. It presses on the
  appliance housing so the appliance does not slide.

The policy runs at 30 Hz; each arm runs a 1 kHz torque loop in its own C++ process. All processes run on one PC
and talk over UDP on `127.0.0.1`:

```
   FR3 + XHand1 (pull)          Panda + Inspire (support)            RealSense D456 (USB 3)
          |  FCI, 1 kHz, Ethernet        |  FCI, 1 kHz, Ethernet              |
          v                              v                                    v
 +-----------------------+    +-----------------------+    +-------------------------------------+
 | bars_arm_server       |    | bars_arm_server       |    | python -m bars.real.tracker.        |
 |   --name fr3          |    |   --name panda        |    |        object_state_tracker run     |
 |   (libfranka 0.18.x)  |    |   (libfranka 0.9.x)   |    | tags: 0 = body, 1 = door/drawer,    |
 | hold / move / OSC     |    | hold / move / OSC     |    |       2 = worktop (world frame)     |
 +-----------------------+    +-----------------------+    +-------------------------------------+
   ^ commands  | state 1 kHz    ^ commands  | state 1 kHz     | state JSON, 30 Hz  ^ "reset"
   | udp:50111 v udp:50110      | udp:50113 v udp:50112       v udp:50120          | udp:50121
 +------------------------------------------------------------------------------------------------+
 | python -m bars.real.runner --spec policies/<task> --goal <deg|mm> --hands real                 |
 |   every 33 ms: arm states + hand joints + tracker -> 217-D observation -> policy.pt (CPU)      |
 |                -> 25-D action -> OSC command per arm + finger targets                          |
 +------------------------------------------------------------------------------------------------+
          | RS485, 3 Mbps (pyserial)                     | Modbus RTU, 921600 bps (pyserial)
          v                                              v
     XHand1 (USB-RS485 adapter)                   Inspire RH56 FTP (USB-RS485 adapter)
```

Ports are set in `configs/real/rig.json` (`arms.*.cmd_port / state_port`, `tracker.port / reset_port`) and must
match the command lines of the servers and the tracker.

What runs where:

| process | code | rate |
|---|---|---|
| arm server (one per arm) | `cpp/bars_arm_server.cpp`, `cpp/osc.hpp`, `cpp/momentum_observer.hpp` | 1 kHz |
| tracker | `bars/real/tracker/object_state_tracker.py` | camera rate, 30 Hz |
| runner | `bars/real/runner.py` (+ `obs.py`, `hands.py`, `tactile.py`, `clients.py`) | 30 Hz |
| hand drivers | `bars/real/hands.py` (background threads inside the runner) | XHand ~80 Hz, Inspire polled continuously |

## 2. Hardware

| item | what we used | notes |
|---|---|---|
| pull arm | Franka Research 3, system version 5.9.2 | FCI enabled in Desk |
| support arm | Franka Panda (FER), system version 4.2.2 | FCI enabled in Desk |
| pull hand | XHand1, left hand, firmware 1.4.4 | RS485 via an FTDI USB-RS485 adapter (3 Mbps) |
| support hand | Inspire RH56 FTP (with tactile), right hand | RS485 / Modbus RTU via an FTDI FT232R USB-RS485 adapter (921600 bps) |
| hand adapters | XHand adapter, Inspire bracket | meshes in `assets/robots/adapters/` (`xhand_franka01j_m.stl`, `inspire_bracket_mm.stl`) |
| camera | Intel RealSense D456 (firmware 5.17.3.10) | USB 3 port; any D4xx should work |
| tags | AprilTag tag36h11, 40 mm black square | `configs/real/apriltags_print.pdf` |
| PC | Ubuntu laptop, generic (non-RT) kernel | no GPU needed: the policy runs on the CPU |
| network | one wired Ethernet port per robot (USB Ethernet adapters are fine) | no Wi-Fi in the FCI path |
| bench | table top 0.81 m, robot mounts 0.70 m high, bases 0.80 m apart, base line 0.60 m from the table's front edge | as in the training scene (`rig.json` `layout`) |
| air fryer riser | 8 cm block under the air fryer | the policy was trained with it |
| emergency stops | one per robot, held by a person at all times | |

**Hand mounting must match training (roll 0 about the flange).** `configs/real/rig.json` still carries the frames of
an earlier mounting rolled by 180 deg; the runner always uses the frames from `deploy_spec.json` and only prints a
`FRAME:` line about the difference (section 15). Check by eye at the start pose that each hand points the same way
as in the simulator.

## 3. PC and OS setup

**Network.** Give each robot its own NIC with a static address on that robot's subnet (robot `<FR3_IP>` ->
PC address in the same /24, likewise for `<PANDA_IP>`). In each robot's Desk
(`https://<ROBOT_IP>`): release the stop, open the brakes, activate FCI.

**Real-time kernel (optional).** libfranka expects a torque command every 1 ms.
- With a PREEMPT_RT kernel, start the servers without `--no-rt` (libfranka then enforces real-time scheduling; the
  user needs real-time priority, for example a `realtime` group with `rtprio 99` and `memlock unlimited` in
  `/etc/security/limits.conf`).
- Without one (our case: a generic Ubuntu kernel), start the servers with `--no-rt`. Late commands are then
  possible; libfranka stops the robot with a `communication_constraints_violation` reflex when too many are missed.
  Watch the control command success rate (state field `SUCCESS_RATE`, libfranka `control_command_success_rate`):
  if it stays below about 0.95, you need the RT kernel. The tuning below was enough on our laptop.

**Every session** (each in its own terminal where it has to stay open):

```bash
sudo ethtool --set-eee <NIC> eee off              # each robot NIC: Energy-Efficient Ethernet adds latency
sudo cpupower frequency-set -g performance        # CPU governor (package linux-tools-common / linux-tools-$(uname -r))
# keep the CPU out of deep idle states while the file is held open (Ctrl+C releases it)
sudo python3 -c "import os,time,struct; f=os.open('/dev/cpu_dma_latency',os.O_WRONLY); os.write(f,struct.pack('i',0)); print('cpu_dma_latency=0 (Ctrl+C to release)'); time.sleep(10**9)"
```

Keep a laptop on its charger with power saving off.

**Serial ports.** Add yourself to `dialout` once (`sudo usermod -aG dialout $USER`, then log in again). Find the
hands' stable port names with `ls -l /dev/serial/by-id/` and write them into `configs/real/rig.json`
(`hands.pull.port` = XHand, `hands.support.port` = Inspire). `/dev/ttyUSB<n>` numbers depend on the plug-in order.

**Pre-flight check** (moves nothing; reads joints with `joint_reader`, never while a server is connected):

```bash
bash scripts/real/preflight.sh --fr3-ip <FR3_IP> --panda-ip <PANDA_IP> --spec policies/microwave
```

It checks: network reply and FCI of both robots, the RealSense, the tracker packages, hand serial port permissions
and the ports in `rig.json`, and the policy files. The robot IPs can also come from `$FR3_IP` / `$PANDA_IP` or from
`arms.<role>.robot_ip` in `rig.json`.

## 4. Building libfranka and the C++ programs

Each robot needs the libfranka version that matches its system version (Franka's compatibility table). Build each
libfranka in its own folder and do not install either system-wide; the C++ programs are then built once per arm.

| arm | system version | libfranka we used | build dependencies |
|---|---|---|---|
| Panda | 4.2.2 | 0.9.2 | `build-essential cmake libeigen3-dev libpoco-dev` |
| FR3 | 5.9.2 | 0.18.2 | as above plus pinocchio and fmt (we installed pinocchio into a conda environment and passed it with `CMAKE_PREFIX_PATH`) |

```bash
sudo apt install build-essential cmake libeigen3-dev libpoco-dev
git clone --recursive --branch 0.9.2 https://github.com/frankaemika/libfranka libfranka-0.9.2
cmake -S libfranka-0.9.2 -B libfranka-0.9.2/build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS=OFF
cmake --build libfranka-0.9.2/build -j
# FR3: the same with the version for your system (0.18.2 for 5.9.2), with pinocchio etc. on CMAKE_PREFIX_PATH
```

The C++ programs (`cpp/`, one CMake project):

| target | what it does | needs |
|---|---|---|
| `bars_arm_server` | the arm server (section 12) | libfranka, Eigen |
| `joint_reader` | read-only joint streamer, used by `preflight.sh` | libfranka |
| `tool_id_log` | static-pose torque logger for the load identification (section 8) | libfranka |
| `osc_test`, `mom_test` | stdin/stdout wrappers of `osc.hpp` / `momentum_observer.hpp` for the Python checks | Eigen |

```bash
cmake -S cpp -B cpp/build_panda -DFranka_DIR=<libfranka-0.9.2>/build && cmake --build cpp/build_panda -j
cmake -S cpp -B cpp/build_fr3   -DFranka_DIR=<libfranka-0.18.2>/build [-DCMAKE_PREFIX_PATH=<pinocchio prefix>] \
    && cmake --build cpp/build_fr3 -j
cmake -S cpp -B cpp/build_test  -DONLY_TEST=ON && cmake --build cpp/build_test -j     # Eigen only, no robot
```

Options: `ONLY_TEST` (only the two test helpers), `BUILD_ARM_SERVER`, `BUILD_TOOLS` (joint_reader, tool_id_log),
`BUILD_TEST_HELPERS` (all ON by default). The server uses only libfranka API present in both 0.9.x and 0.18.x and
calls `robot.control(..., limit_rate=true)` explicitly (libfranka >= 0.15 defaults to false; without the rate
limiter the FR3 stopped with `controller_torque_discontinuity`).

## 5. Python environment

`pip install -e ".[real]"` from the repository root. The runner needs Python >= 3.10 with `numpy`, `torch`
(CPU is enough; the policy is TorchScript), `pyserial`; the tracker adds `scipy`, `opencv-python`,
`pyrealsense2`, `pupil-apriltags`; `make_apriltags` uses `matplotlib` and `cv2.aruco` (OpenCV >= 4.7).

The tracker's `--show` window and `tag_check` need an OpenCV build with GUI support (`opencv-python`). The
headless build (`opencv-python-headless`) runs everything else; do not install both in one environment. We ran the
tracker from a separate environment with GUI OpenCV. System tools used by the scripts: `librealsense2-utils`
(`rs-enumerate-devices`, `realsense-viewer`), `ethtool`, `cpupower`.

## 6. Offline checks (no robot)

```bash
python -m bars.real.test_deploy --spec policies/microwave --e2e     # 40/40 checks
python -m bars.real.test_deploy --spec policies/airfryer --e2e      # 19/19 checks
python -m bars.real.testing.check_observer                           # momentum observer (+ C++ if cpp/build_test exists)
python -m bars.real.testing.check_osc --osc-test cpp/build_test/osc_test [--isaaclab-src <IsaacLab>/source/isaaclab/isaaclab]
python -m bars.real.tool_id.selftest
```

`test_deploy` checks that (1) `policy.pt` reproduces the sim's actions on the reference observations in the spec,
(2) `ObsBuilder` rebuilds the sim observation from real-style inputs (Franka DH kinematics on the reference joint
angles, quaternion sign included), (3) the door task frame of the spec matches `rig.json`, (4) the tactile
calibration fit and map, and with `--e2e` (5) one full episode against two mock arms
(`bars.real.testing.mock_arm`) and a fake tracker (`bars.real.testing.fake_tracker`) with dummy hands: HOLD during
the warmup, OSC after, warmup action = grip only, press floor, 30 Hz loop timing, success. The mock arm is not a
simulator (constant inertia, no gravity, an undamped contact spring), so the e2e run widens the force / speed stops;
it checks code paths, not force magnitudes. It uses ports 51110-51121 and never talks to the real servers.

`check_osc` compares the real controller with Isaac Lab's `OperationalSpaceController` on 200 random cases (worst
relative difference 1.8e-7) and with the C++ `osc.hpp` (4e-12). Without Isaac Lab it compares C++ and numpy only.

## 7. Hands: bring-up

Both drivers are in `bars/real/hands.py` (pyserial only, no vendor SDK). The runner talks to a hand only in sim joint
names and radians.

- **XHand1** (pull): RS485 protocol from the RobotEra manual, 3 Mbps, hand id 0, real-time command 0x02 in a
  background thread (~80 Hz with the FTDI latency timer at 1 ms). Gains sent with every frame: kp 100, ki 0, kd 0,
  tor_max 300, position mode. Targets are clamped to the sim joint limits and followed by a speed-limited ramp
  (`--hand-speed`, runner default 1.5 rad/s). The 5 fingertip sensors report a resultant force in raw counts; the
  4 link2 pads used by the sim have no sensor on the XHand1.
- **Inspire RH56 FTP** (support): Modbus RTU, 921600 bps, id 1; 6 actuators, 0 = closed, 1000 = open, mapped
  linearly to the sim joint ranges (coupled joints follow 1:1). About 1 reply in 3 came back garbled on our adapter;
  the driver retries on a bad CRC. The policy never moves this hand (the sim keeps it open). Its tactile sensors are
  not read.

With a person watching and the hands in free space:

```bash
python -m bars.real.hand_check inspire --spec policies/microwave            # read only
python -m bars.real.hand_check inspire --spec policies/microwave --open     # fully open (the sim's support hand)
python -m bars.real.hand_check xhand --spec policies/microwave --pose open   --tor-max 100   # MOVES: all joints 0
python -m bars.real.hand_check xhand --spec policies/microwave --pose start  --tor-max 100   # MOVES: start hook
python -m bars.real.hand_check xhand --spec policies/microwave --pose closed --tor-max 100   # MOVES: full grip
```

The XHand real-time command always carries a target, so there is no read-only mode: start with a low `--tor-max`.
`--port` overrides the port from `rig.json`. Only one program may hold a hand port at a time.

## 8. End-effector load (Desk) and tool identification

The arm servers estimate the wrist wrench from the joint torque sensors with libfranka's model gravity, which
includes the end-effector load configured in Desk (Settings > End effector). Enter the hand + adapter there; the
server does not call `setLoad`, so enter it in Desk only. Values we used (flange frame):

| arm | mass | centre of mass (m) | inertia diagonal about the CoM (kg m^2) |
|---|---|---|---|
| FR3, XHand + adapter | 1.297 kg | (0.0075, -0.0158, 0.1012) | 0.00793 / 0.00550 / 0.00291 |
| Panda, Inspire + bracket | 1.149 kg | (-0.0036, -0.0092, 0.0899) | 0.00617 / 0.00615 / 0.00182 |

Masses are scale readings (XHand 1.127 kg + adapter 0.170 kg; Inspire 0.869 kg + bracket 0.280 kg; the Inspire and
bracket weighed together read 1.152 kg). Centre of mass and inertia come from the hand and adapter meshes at a uniform
density per part (fingers at rest). The largest off-diagonal inertia terms are about -0.0013 (FR3, yz) and -0.0009
(Panda, yz) kg m^2. The same values are used by the simulator's wrist F/T model.

**Tool identification** (`bars.real.tool_id`, optional check of the CoM, one arm at a time). `tool_id_log` moves the
arm slowly through 20 static poses (`bars/real/tool_id/poses.txt`, safe for both FR3 and Panda on this bench),
holds each 2.5 s and logs the averaged joint torques and the libfranka arm gravity with the load forced to zero (so
the Desk setting does not matter for the fit). `fit_load` then fits the CoM (with the scale mass) and per-joint
torque-sensor offsets.

Safety: one person holds the emergency stop; the default speed is 0.25 rad/s on the largest joint (capped at
0.5 rad/s), use `--max-vel 0.15` the first time and watch every pose (the poses keep the flange 0.25-0.55 m in front
of the base, |y| <= 0.25 m, 0.45-0.80 m high, the hand >= 10 cm above the mount and clear of the arm; the wrist turns
at most +-1.6 rad from home, so leave cable slack). Nobody touches the robot, hand or cables while it logs.

```bash
# fingers in the shape used in the experiment; Desk set to the scale mass (CoM can be rough)
./cpp/build_fr3/tool_id_log   <FR3_IP>   bars/real/tool_id/poses.txt log_fr3.csv   --max-vel 0.15 [--no-rt]
./cpp/build_panda/tool_id_log <PANDA_IP> bars/real/tool_id/poses.txt log_panda.csv --max-vel 0.15 [--no-rt]
python -m bars.real.tool_id.fit_load log_fr3.csv   --robot fr3   --scale-kg 1.297
python -m bars.real.tool_id.fit_load log_panda.csv --robot panda --scale-kg 1.149
```

Read the output: `mass from torques` within about +-80 g of the scale (else a cable pulls or supports the hand);
`leave-one-out spread` of a few mm; `WARNING poses with large residual` = something touched in that pose. The result
(`log_fr3_load.json`) has the Desk values; inertia is only a cylinder guess (static poses cannot identify it). After
entering the values, run `tool_id_log` again: the logged `O_F_ext` should stay within about 1-2 N / 0.2 N m in every
pose. In the synthetic self-test, 95 % of the CoM estimates are within 7 mm (XHand-like) / 10 mm (Inspire-like); a
1 cm CoM error on a 1 kg hand shifts the estimated moment by about 0.1 N m.

## 9. Tactile calibration

The sim's tactile observation is, per pad body, the contact force in the pad frame (fx, fy, fz) [N] plus its norm;
exactly 0 without contact; clipped at +-20 N (pull) / +-200 N (support). `bars/real/tactile.py` maps the real
sensors per pad, using a calibration JSON:

- `vector3`: the sensor gives a 3-axis resultant: `f = R_sensor_pad @ gain * (raw - offset3)`
- `normal`: the sensor gives one pressure / count: `f = axis * max(0, gain * (sum(raw) - offset))`, with the axis = the
  sim's mean force direction on that pad
- `none`: no sensor: the pad reads 0.

**As run on 2026-11-14/15, every pad was `none`**: `configs/real/tactile_xhand.json` has the 5 fingertip pads wired
to their channels (`<tip>_z`) but in mode `none`, so the real `pull_tactile` observation was all zeros. The sim's
policy leans most on the 4 link2 pads (contact 82-90 % of the time, p95 at the 20 N clip), which the XHand1 cannot
sense; the fingertips are touched 8-18 % of the time. The support tactile is all zeros in the sim rollouts (contact
share 0 %), so leaving the support hand uncalibrated matches training exactly.

To calibrate fingertips anyway:

```bash
python -m bars.real.calibrate_tactile template --spec policies/microwave --term pull_tactile --hand xhand --out my_tactile.json
#   per pad: set "source" (XHand channel: thumb_z, index_z, mid_z, ring_z, pinky_z, or the 3-vectors thumb, ...) and "mode"
python -m bars.real.calibrate_tactile record --spec policies/microwave --calib my_tactile.json --side pull \
    --pad left_hand_index_rota_tip --grams 0,50,100,200,500 --csv my_tactile_rec.csv     # repeat per pad
python -m bars.real.calibrate_tactile fit --calib my_tactile.json --csv my_tactile_rec.csv    # prints R^2, rms
python -m bars.real.calibrate_tactile check --spec policies/microwave --calib my_tactile.json --side pull
```

and pass `--pull-tactile my_tactile.json` to the runner.

## 10. Object-state tracker (RealSense + AprilTag)

The tracker gives the policy the appliance state (paper Eq. 10): `q` (opening: rad for a door, m for a drawer,
> 0 when open), `dp_o` (body translation since the episode start), `dtheta_o` (body yaw since the start), `v_o`
(body velocity), plus `qd`, `ready`, `body_ok`, `part_ok`. Two tags are needed: the door angle is the door tag's
rotation **relative to** the body tag, so pushing the whole appliance does not change it.

**Print and attach.** Print `configs/real/apriltags_print.pdf` at 100 % (no "fit to page"; the ruler must measure
100 mm) on matte paper, no lamination. It has ids 0 and 1 at 40 and 60 mm. A worktop tag (id 2) is made with
`python -m bars.real.tracker.make_apriltags --ids 0 1 2 --mm 40 --out tags.pdf`. `--tag-size` is the black square's
edge in metres (0.04). Mount tags flat and rigid (we used foam board taped on); keep the white margin.

- id 0 on the appliance body where no hand reaches (e.g. top, rear);
- id 1 on the moving part, away from the handle (the hand covers it): microwave door near the hinge on the outer
  face, air fryer basket front near the side;
- size vs distance: black square [mm] ~ 88 x camera distance [m] for 7 px per cell (40 mm -> about 0.45 m); a tag
  should be >= 40 px wide and tilted < 70 deg from the camera axis;
- camera: microwave (vertical hinge) from above; air fryer from the side, so the drawer moves across the image, not
  toward the lens. If a hand hides a tag, shift the camera sideways rather than rotating it. Keep both tags in view
  closed and fully open. Do not move the camera or the tags after calibration.

**Check the print and the camera** (reads both normal and mirrored tags and 8 tag families):

```bash
python -m bars.real.tracker.tag_check --tag-size 0.04
```

The shipped PDF reads as normal tags. Our own sheet was an older, mirrored print, which is why our commands carry
`--mirrored-tags`; use that flag only if `tag_check` reports `[MIRRORED]`.

**Calibrate the joint** (once per appliance and tag placement; about 15 s): keep the part latched shut for the first
2 s, then open it slowly all the way and close it again.

```bash
python -m bars.real.tracker.object_state_tracker calib --joint revolute  --tag-size 0.04 --calib microwave_calib.json --show
python -m bars.real.tracker.object_state_tracker calib --joint prismatic --tag-size 0.04 --calib airfryer_calib.json --show
```

Both a revolute and a prismatic model are fitted and stored (switch live with `r` / `p`). The door must reach
`q_max >= 1.4` rad; a calibration over less than 45 deg / 50 mm is flagged as thin and gives a wrong axis.
`configs/real/{microwave,airfryer}_tracker_calib.json` are the files from our rig, as examples only.

**World frame: report in the robot root frame.** The policy's `object_drift` and the runner's door frame expect
`dp_o`, `v_o`, `dtheta_o` in the sim's robot root frame: origin between the two bases on the mount tops, **+x from
the table toward the robots, +y toward the Panda, +z up**. Give the tracker that frame in one of two ways:

1. a worktop tag id 2 plus its orientation in the root frame: `--table-id 2 --T-base-table <json>`. An AprilTag's
   own z axis points *into* the tag, so a tag lying face up has z pointing down and cannot match the root axes by
   itself. Lay tag 2 flat, face up, with the top of the printed tag pointing toward the robots; then
   `configs/real/T_base_table_example.json` (tag x = root +y, tag y = root +x, tag z = root -z) is its orientation
   (only the orientation matters; the translation is unused). We derived this from the detector's frame convention
   on the rendered sheet; confirm it with the sign checks below.
2. the camera pose from a hand-eye calibration: `--T-base-cam <json with "T_base_cam": 4x4>`.

Without either, the tracker warns and reports in the **camera** frame. Our 2026-11-14/15 runs were made that way
(`--table-id` and `--T-base-cam` were not given), so `dp_o` / `v_o` reached the policy in camera axes and
`dtheta_o` was a rotation about the camera's z axis. The appliance barely moved in those runs; set the world frame
for new runs.

Sign checks before the first run (tracker running, part latched, `i` to re-zero): push the appliance toward the
robots -> `dp_o[0] > 0`; toward the Panda -> `dp_o[1] > 0`; turn it counter-clockwise seen from above ->
`dtheta_o > 0`; open the door 30 / 60 deg -> `q` about 0.52 / 1.05 rad (drawer 50 / 100 mm -> 0.05 / 0.10 m).

**Run** (one tracker per appliance; Ctrl+C the old one when switching):

```bash
mkdir -p runs_tracker
python -m bars.real.tracker.object_state_tracker run --joint revolute --tag-size 0.04 \
    --calib microwave_calib.json --table-id 2 --T-base-table configs/real/T_base_table_example.json \
    --udp 127.0.0.1:50120 --reset-port 50121 --log runs_tracker/tracker_mw_$(date +%H%M%S).csv --show
# air fryer: --joint prismatic --calib airfryer_calib.json
```

Keys: `i` re-zero (new episode), `r` / `p` revolute / prismatic, `q` quit. The runner sends `reset` itself right
before the policy starts (after the grip has closed, latch shut), waits for `ready`, and the tracker averages
`--zero-frames` (15) frames to define `q = 0`, `dp_o = 0`, `dtheta_o = 0` there, exactly where the sim takes its
drift reference. A `[zero] ... WARNING` means the closed pose differs from the calibration by > 3 deg / 3 mm (not
latched, or a tag moved). `--exposure <value>` fixes the exposure if tags drop out while moving.

Differences from the sim to keep in mind: `q` is an alpha-beta filter (alpha 0.5, beta 0.1; coasts on the rate for up
to 0.25 s without the door tag), `v_o` an EMA (0.3) of the frame difference: about 1 and 2-3 frames of lag; the sim's
values are exact. `dp_o` and `v_o` are those of the body tag, not of the appliance origin (a rotation adds a lever
arm: 3 deg at 180 mm is about 9 mm). The tracker publishes the signed yaw `dtheta_o`; the sim observation is the
unsigned total rotation angle, so the runner uses `|dtheta_o|` (or `drot_o` if a tracker sends it).

## 11. Placing the appliance

Positions are in the robot root frame (section 10). The bases stand at y = -0.4 m (FR3) and y = +0.4 m (Panda), the
table's front edge is at x = -0.60 m, the table top 0.11 m above the mount tops (0.81 m above the floor).

| appliance | placement (as trained) |
|---|---|
| microwave | directly on the table; front face 2 cm behind the table's front edge and parallel to it; centred between the arms (y = 0) |
| air fryer | on an 8 cm riser; front face 2 cm behind the table's front edge; centre 10 cm toward the Panda (y = +0.10); appliance origin at (-0.861, 0.10, 0.346) m (`policies/airfryer/setup.json`) |

Match the height with the appliance (the riser), not by changing the robot pose. At the start pose the XHand's
fingers must sit at handle height (air fryer: on the upper part of the vertical bar, just below the horizontal part),
and the Inspire palm must touch the appliance housing or be within a few mm of it: right after the warmup the policy
presses along the palm normal with at least 5 N (usually up to 40 N); pressing into air accelerates the arm into the
speed stop. Latch the door / drawer shut before every episode.

## 12. Running an episode

**Order: servers -> tracker -> go_start -> runner --dry-run -> runner.** Keep the emergency stops in hand.

```bash
# 1. arm servers, one terminal each (ports as in rig.json; drop --no-rt on an RT kernel)
./cpp/build_fr3/bars_arm_server   <FR3_IP>   --name fr3   --cmd-port 50111 --state-port 50110 --no-rt
./cpp/build_panda/bars_arm_server <PANDA_IP> --name panda --cmd-port 50113 --state-port 50112 --no-rt
#    keep the hands free of contact while a server starts: the momentum observer starts from that instant
# 2. tracker for this appliance (section 10)
# 3. start state: both arms joint-move to the training start pose (asks before each move, 0.15 rad/s), Inspire
#    open, XHand to the start hook; place / check the appliance, latch it, press Enter
python -m bars.real.go_start --spec policies/microwave
# 4. dry run: everything except OSC commands (arms stay in HOLD, the policy's actions are only logged)
python -m bars.real.runner --spec policies/microwave --goal 45 --hands real --pull-tactile configs/real/tactile_xhand.json --dry-run
# 5. the real run
python -m bars.real.runner --spec policies/microwave --goal 45 --hands real --pull-tactile configs/real/tactile_xhand.json
```

Air fryer: `--spec policies/airfryer --goal 130`. `--goal` is in degrees for a door and millimetres for a drawer, and
must lie in the trained range (microwave 25-80 deg, tolerance +-5 deg; air fryer 65-207 mm, tolerance +-13 mm).

Variants: `--no-support` runs without the Panda and the Inspire (the policy sees a support arm standing still at
the start pose with zero wrench; use `go_start --pull-only`); `--hold-support` keeps the Panda in HOLD while the
FR3 follows the policy; `--move-to-start` lets the runner do the joint move itself (otherwise it refuses to start
more than 0.03 rad from the start pose); `--end-hand keep` leaves the grip closed at the end (default: back to the
start hook). `--hands dummy` replaces both hands by a first-order model.

What one run does (= one sim episode):
1. checks that both servers and the tracker stream; a server in error gets one `recover`;
2. checks the start pose; prints `FRAME:` lines where `rig.json` differs from the spec (the spec is used);
3. sends CONFIG to each server (ee frame = the sim's OSC body from the spec, kp and force axis from the spec,
   force gain 0.1, feedback 0, damping ratio / null-space / joint damping / torque limits / safety from `rig.json`,
   momentum observer 5 Hz), then HOLD; each command is resent until the server's state shows it was taken (the
   server keeps one pending command per 1 ms tick);
4. puts the XHand in the start hook, waits 1 s, then tares both wrist F/T readings (mean over 0.5 s), as the sim
   tares on its first step;
5. warmup, 25 steps (0.83 s): arms in HOLD, grip command +1 (distal joints held open for the first 10 steps); the
   policy is evaluated but its action replaced, as in `env.step`;
6. after the warmup: waits for the speed-limited grip to settle (max 4 s), re-zeroes the tracker and waits for
   `ready`, starts OSC with the null-space target = the arm pose at the episode start;
7. policy at 30 Hz until success (within the goal tolerance and slower than the velocity tolerance for 5 steps),
   the time limit (300 steps = 10 s), a server leaving OSC (safety stop), the tracker stale for > 5 frames, the
   appliance moving > 0.2 m or > 25 deg, or Ctrl+C. Then both arms HOLD and the XHand returns to the start hook.

The success test checks position and speed only; the sim's "hand still grasping" and margin terms cannot be
measured on the real rig.

## 13. Logs

Each run writes `runs_deploy/<YYYYmmdd_HHMMSS>/` (folder set by `--out`, relative to the working directory):

- `summary.json`: spec path, goal, unit, `reason` (success / time limit / safety-stop text / tracker stale / ...),
  steps, dry_run, max loop overrun [ms];
- `log.npz`, one row per policy step: `t`, `obs` (217), `act_raw` (policy output), `act` (applied, after the
  warmup override and press floor), `state_pull` / `state_support` (the 111-value server state packets, layout in
  `bars/real/protocol.py`), `tracker_q`, `tracker_dp`, `overrun`; plus `reason`, `goal`, `tare_pull`, `tare_support`.

The tracker writes its own CSV with `--log` (q, dp, dtheta, v, ready / ok flags, tag visibility and decode margins).

## 14. Safety limits

Server-side (C++, every 1 ms; active in MOVE and OSC), from `rig.json` `safety` and `arms.*.tau_limit`:

| limit | value | flag |
|---|---|---|
| external force at the flange, `f_stop_N` | 80 N | 2 (force), arm drops to HOLD |
| end-effector speed, `v_stop_mps` | 0.6 m/s | 4 (speed), HOLD |
| command timeout in OSC, `watchdog_s` | 0.2 s without an OSC command | 16 (watchdog), HOLD |
| joint-move speed, `move_max_vel` | 0.15 rad/s on the largest joint (server clamps to 0.02-0.5) | |
| torque limits | 80, 80, 80, 80, 10, 10, 10 N m (server caps at 87 / 12) | |
| libfranka reflex / error | collision thresholds raised so that pressing ~40 N and pulling ~45 N do not trip them | 64 (reflex), mode ERROR |

libfranka's torque rate limiter is on for both arms. HOLD and joint moves use joint impedance
(K = 600, 600, 600, 600, 250, 150, 50; D = 50, 50, 50, 50, 30, 25, 15). A server in ERROR keeps streaming its state
and takes only `recover` (libfranka `automaticErrorRecovery`); if the user stop is still pressed it stays in error.
Runner-side: tracker stale > 5 frames, appliance moved > 0.2 m / 25 deg, any server mode change -> both arms HOLD.
The e2e test raises the force / speed stops to 400 N / 3 m/s for the mock arm only.

## 15. Troubleshooting

| symptom | cause / what to do |
|---|---|
| summary reason `pull: server mode error (needs recovery), flags 97` | 97 = 64 (reflex) + 32 (an old move-done) + 1 (configured): the robot stopped with a libfranka error (reflex, user stop, communication). The runner tries one recovery; otherwise release the stop / clear the error in Desk and run again. Frequent `communication_constraints_violation`: section 3 (EEE, governor, RT kernel) |
| reason `...flags 2` / `4` / `16` | force (80 N), speed or watchdog stop. Speed stops right after the warmup usually mean the support palm was not on the housing (it presses into air) |
| `arm server(s) not running` / `timeout ... both arm servers` | start the servers; for one-arm runs use `go_start --pull-only` and `runner --no-support` |
| server prints `TCP connection got interrupted` / `UDP receive: Timeout` | the robot dropped FCI: in Desk release the stop, open the brakes, toggle FCI, restart the server. Never run `joint_reader` / `preflight.sh` FCI probes against a robot whose server is running |
| `still in error` after recover | user stop still pressed, or brakes closed (robot mode "Other"): fix in Desk |
| `[pull] CONFIG not acknowledged by the server` | server not running on that port, or in error |
| `tracker stale` | the body or door tag was not seen for > 5 frames (`--stale-frames`): hand covering a tag, camera too far / too oblique, motion blur (`--exposure`). Check the tracker window |
| `timeout ... tracker ready after reset` | a tag is not visible while re-zeroing |
| tracker q jumps while the door is closed | the tag pose flipped (small, frontal tags are ambiguous): tilt the camera 20-30 deg to the tag, make sure nothing covers it |
| tracker `cv2.imshow ... not implemented` | headless OpenCV: use an environment with `opencv-python` |
| `FRAME: [pull] rig.json F_T_ee differs ... by 180 deg` | expected with the shipped `rig.json` (frames of the earlier roll-180 mounting); the spec is used. Make sure the hand is mounted as in training |
| `FRAME: ... start_q differs` | `rig.json` `appliances.<appliance>.start_q` is informational (microwave entry with the old j7; `rig.json` `appliance` is fixed to microwave, so air fryer runs print it too); the spec start pose is used |
| `FRAME: ... T_root_base differs` | your `rig.json` base poses disagree with training: check the bench |
| `WARNING: sim ee contact share {...}` (air fryer) | in the air fryer sim the support palm (the OSC body) is in contact almost all the time, so the sim's force loop is partly closed; the real side runs it open loop (feedback 0) |
| `[r] ... rad from the training start pose; run with --move-to-start` | run `go_start` first, or add `--move-to-start` |
| hand: `Multiple access on port` / `no answer to the version query` | another program (hand_check, go_start) holds the port; wrong port in `rig.json`; hand power |
| `goal ... outside the trained range` | `--goal` in degrees (door) / millimetres (drawer), inside the range in the spec |

## 16. Observation and action conventions

All shapes, orders, defaults and clips come from `deploy_spec.json`; `rig.json` never changes the observation.

**Observation (217-D)**, built by `bars/real/obs.py` (`ObsBuilder.build`), in this order:

| slice | term | real source |
|---|---|---|
| 0:14 | `joint_pos` | arm joints minus the spec default, interleaved (left_joint1, right_joint1, left_joint2, ...) |
| 14:28 | `joint_vel` | arm joint velocities minus the default (0) |
| 28:42 | `ee_pose` | per body (`left_hand_ee_link`, `right_base_link`): `T_root_link0 @ O_T_F @ F_T_body` from the spec frames and the server's flange pose; position + quaternion (w, x, y, z), sign kept continuous starting from the reference observation's hemisphere |
| 42:54 | `pull_grip` | XHand joint angles minus the default |
| 54:60 | `pull_wrist_ft` | server wrench at the flange, moved to the sim wrist body (`wrench_flange_to`), minus the tare; clip +-200 |
| 60:96 | `pull_tactile` | 9 pads x (f, |f|) via `TactileMap` (zeros as run); clip +-20 |
| 96:108 | `support_grip` | Inspire joint angles minus the default |
| 108:114 | `support_wrist_ft` | as for the pull arm, at `right_base_link` |
| 114:182 | `support_tactile` | 17 pads x 4, zeros (not read); clip +-200 |
| 182 | `door_progress` | tracker `q` (> 0 open; rad or m) |
| 183 | `door_goal` | `door_open_sign * |goal|` = -|goal| (the sim's raw joint sign) |
| 184 | `door_goal_error` | `door_open_sign * (|goal| - q)` = q - |goal| |
| 185:192 | `object_drift` | `dp_o` (3), `|dtheta_o|` (1), `v_o` (3) |
| 192:217 | `actions` | the last applied action |

Then NaN -> 0 and a clip to +-100, as the env's sanitiser. During the warmup the tracker slots are 0, as in the sim.
No noise is added on the real side.

**Action (25-D)**, clipped to +-1: `pull_dx` (0:12), `g_pull` (12), `support_dx` (13:25). Each `*_dx` is
`[dp (3), drot (3), wrench (6)]` in that arm's task frame, scaled by `position_scale` / `orientation_scale` /
`wrench_scale` from the spec (pull: 0.01 m, 0.03 rad, the pull cap: 43.7 N microwave, 35.8 N air fryer; support:
0.005 m, 0.015 rad, 40 N). The task frame of the pull arm is the door / drawer frame
`R_root_task = Rz(dtheta_o) @ Rot(axis_root, door_open_sign * q) @ R_closed_root` (spec `task_frame`, sent to the
server in the arm's base frame every step); the support arm's task frame is its palm (= its ee). Both force axes are
the task-frame y axis. The press floor (spec `press_floor`) keeps the support force command >= 0.125 x 40 = 5 N after
the warmup. `g_pull` maps to the 8 finger joints: `frac = 1 + clip(g, -1, 0)`, target = open + frac x (closed - open)
(any g >= 0 is the full grip); the thumb keeps its start shape.

**OSC law** (`cpp/osc.hpp`, identical to Isaac Lab's `OperationalSpaceController` as the sim configures it; numpy copy
in `bars/real/testing/osc_ref.py`): targets `pose_rel` + `wrench_abs`; on every new 30 Hz command the target pose is
`p_des = p + R_task dp`, `R_des = R_task Rot(drot) R_task^T R`, held between commands; every 1 ms

```
tau = J^T S_m Lambda (Kp e - Kd v)                    motion axes; Lambda with translation / rotation blocks
                                                      inverted separately (partial inertial decoupling)
    + J^T S_f (F + 0.1 (F - F_meas))                  force axis; F_meas = 0 (feedback 0) -> 1.1 F open loop
    + (I - J^T J^+T) M (10 (q_null - q) - 2 sqrt(10) dq)   null-space posture (Moore-Penrose projector)
    - 5 dq                                            the sim's joint damping (5 N m s / rad)
```

with `Kd = 2 sqrt(Kp)` (damping ratio 1), `Kp` from the spec (pull 300 N/m and 80 N m/rad, support 500 and 80), no
gravity / Coriolis term (the Franka compensates gravity itself with the Desk load; the sim has gravity off). The sim
uses feedback 0 too when its OSC body has no contact (`ee_contact_share` in the spec: 0 for the microwave; for the
air fryer support palm about 100 %, so there the real side is an approximation). The task-frame selection matrices
are rotated into the base frame; the root and base frames differ by a constant transform and all targets are
relative, so the torques equal the sim's.

**Wrist wrench: momentum observer** (`cpp/momentum_observer.hpp`, numpy reference
`bars/real/testing/momentum_observer.py`; `rig.json` `ft_estimator.mode = 1`, cut-off 5 Hz). From the joint torque
sensors `tau_J`, the model mass matrix `M`, Coriolis `c` and gravity `g` (incl. the Desk load):

```
r = K [ M dq - p0 - integral (tau_J + Mdot dq - c - g + r) dt ],  K = 2 pi 5 Hz   =>   dr/dt = K (tau_ext - r)
```

i.e. `tau_ext` through a first-order low-pass, without accelerations. The wrench at the flange solves `J_F^T F = r`
(damped least squares, damping 0.02) and is streamed in the flange frame (`F_EXT_F`). The sim uses the same law and
discretisation. The observer restarts from zero at every control start of the server (start-up, after a recovery),
so keep the hands free of contact then; the runner's tare removes the remaining offset. `mode = 0` uses libfranka's
`tau_ext_hat_filtered` instead.

## 17. File map

| path | content |
|---|---|
| `bars/real/runner.py` | one episode of a policy on the rig |
| `bars/real/go_start.py` | start state without the policy |
| `bars/real/obs.py`, `tactile.py`, `frames.py` | observation builder, tactile mapping, frame helpers |
| `bars/real/hands.py` | XHand1 / Inspire drivers, dummy hand |
| `bars/real/protocol.py`, `clients.py` | UDP packet layout (mirror of `cpp/protocol.hpp`), arm / tracker clients |
| `bars/real/franka_kin.py` | Franka DH kinematics (FR3 = Panda) |
| `bars/real/hand_check.py`, `calibrate_tactile.py` | hand bring-up, tactile calibration |
| `bars/real/test_deploy.py` | offline checks |
| `bars/real/testing/` | `mock_arm`, `fake_tracker`, `osc_ref`, `momentum_observer`, `check_osc`, `check_observer` |
| `bars/real/tracker/` | `object_state_tracker`, `tag_check`, `make_apriltags` |
| `bars/real/tool_id/` | `fit_load`, `make_poses`, `selftest`, `poses.txt` |
| `cpp/` | `bars_arm_server`, `joint_reader`, `tool_id_log`, `osc_test`, `mom_test` (one CMake project) |
| `configs/real/rig.json` | ports, gains, safety, tracker ports, hand ports, robot IPs for preflight |
| `configs/real/tactile_xhand.json` | XHand tactile calibration as run (all pads `none`) |
| `configs/real/*_tracker_calib.json` | tracker calibrations from our rig (examples) |
| `configs/real/T_base_table_example.json` | worktop tag orientation in the robot root frame (section 10) |
| `configs/real/apriltags_print.pdf` | printable tags, ids 0 / 1, 40 and 60 mm |
| `scripts/real/preflight.sh` | pre-run check that moves nothing |
