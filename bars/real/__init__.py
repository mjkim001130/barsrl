"""Running an exported BARS policy on the real bimanual Franka rig (no Isaac Sim needed).

Left / pull arm: Franka FR3 + XHand1. Right / support arm: Franka Panda + Inspire RH56 FTP.
One C++ UDP server per arm (cpp/bars_arm_server.cpp) runs the 1 kHz torque loop; the Python side builds the
policy observation exactly as in sim and sends OSC + finger commands at 30 Hz. See docs/real_robot.md.

    bars.real.runner             run one episode of a policy (the deploy package: policy.pt + deploy_spec.json)
    bars.real.go_start           move both arms / hands to the training start state, without the policy
    bars.real.test_deploy        offline checks of the whole runner against the exported spec (mock arms)
    bars.real.hand_check         hand bring-up with a person watching
    bars.real.calibrate_tactile  real tactile units -> the sim's pad forces
    bars.real.tracker.*          RealSense + AprilTag object-state tracker
    bars.real.tool_id.*          hand + adapter mass / centre of mass identification
    bars.real.testing.*          mock arm, fake tracker, reference OSC / momentum observer and their checks
"""
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs" / "real"
DEFAULT_RIG = CONFIG_DIR / "rig.json"
