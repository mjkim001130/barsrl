// UDP packet layout shared with bars/real/protocol.py. All fields are little-endian float64.
// Change both files together.
#pragma once
#include <cstddef>

namespace bars {

constexpr double kStateMagic = 20261113.0;
constexpr double kCmdMagic = 20261114.0;

// ---- state, server -> client, every control tick (1 kHz) ------------------------------------------------
// index of each field in the double array
namespace S {
constexpr int MAGIC = 0, SEQ = 1, T = 2, MODE = 3, FLAGS = 4, SUCCESS_RATE = 5, CMD_SEQ = 6, ROBOT_MODE = 7;
constexpr int Q = 8;                 // 7
constexpr int DQ = 15;               // 7
constexpr int TAU_J = 22;            // 7  measured link-side torque
constexpr int TAU_EXT = 29;          // 7  tau_ext_hat_filtered (Franka's external torque estimate)
constexpr int O_T_F = 36;            // 16 flange pose, column-major (libfranka convention)
constexpr int O_T_EE = 52;           // 16 our ee (= flange * F_T_ee), column-major
constexpr int F_EXT_F = 68;          // 6  our external wrench at the flange, flange frame: (J_F^T)^+ tau_ext
constexpr int O_F_EXT = 74;          // 6  libfranka O_F_ext_hat_K (base frame, at the Desk stiffness frame)
constexpr int K_F_EXT = 80;          // 6  libfranka K_F_ext_hat_K
constexpr int TAU_CMD = 86;          // 7  torque we sent (before libfranka rate limiting)
constexpr int V_EE = 93;             // 6  ee twist, base frame
constexpr int POSE_ERR = 99;         // 6  OSC pose error (base frame), 0 outside OSC
constexpr int F_CMD = 105;           // 6  OSC force-axis command (base frame), 0 outside OSC
constexpr int N = 111;
}  // namespace S

// mode values
enum Mode : int { MODE_IDLE = 0, MODE_HOLD = 1, MODE_MOVE = 2, MODE_OSC = 3, MODE_ERROR = 9 };

// flags (bit field)
enum Flag : int {
  FLAG_CONFIGURED = 1,
  FLAG_SAFETY_FORCE = 2,     // force limit tripped -> hold
  FLAG_SAFETY_SPEED = 4,     // ee speed limit tripped -> hold
  FLAG_SAFETY_BOX = 8,       // ee left the box -> hold
  FLAG_WATCHDOG = 16,        // OSC commands stopped -> hold
  FLAG_MOVE_DONE = 32,
  FLAG_REFLEX = 64,          // libfranka control exception, needs RECOVER
};

// ---- commands, client -> server -------------------------------------------------------------------------
// [MAGIC, TYPE, SEQ, payload...], fixed size
namespace C {
constexpr int MAGIC = 0, TYPE = 1, SEQ = 2, P = 3;  // payload starts at 3
constexpr int N = 80;
}  // namespace C

enum CmdType : int {
  CMD_CONFIG = 1,     // payload: see config layout below
  CMD_HOLD = 2,       // hold the current joint position (joint impedance)
  CMD_MOVE = 3,       // payload: q_goal[7], max_vel (rad/s, on the largest joint)
  CMD_OSC_START = 4,  // payload: use_given[1], q_null[7]  (q_null = current q when use_given == 0)
  CMD_OSC = 5,        // payload: delta[6] (task frame, scaled), wrench[6] (task frame, scaled), R_task[9] row-major (base frame; all zeros = the ee frame at receipt)
  CMD_RECOVER = 6,    // automaticErrorRecovery after a reflex
  CMD_QUIT = 7,
};

// CONFIG payload offsets (relative to C::P)
namespace CFG {
constexpr int F_T_EE = 0;          // 16 column-major
constexpr int KP = 16;             // 6
constexpr int ZETA = 22;           // 1
constexpr int FORCE_SEL = 23;      // 6
constexpr int FORCE_GAIN = 29;     // 1
constexpr int NULL_KP = 30, NULL_ZETA = 31, JOINT_DAMPING = 32;
constexpr int TAU_LIMIT = 33;      // 7
constexpr int F_STOP = 40;         // N, |F_ext| at the flange above this -> hold
constexpr int V_STOP = 41;         // m/s, ee speed above this -> hold
constexpr int FEEDBACK = 42;       // 0 zero, 1 estimated
constexpr int WATCHDOG = 43;       // s without CMD_OSC -> hold
constexpr int BOX_MIN = 44;        // 3, base frame, ee must stay inside (all zeros = no box)
constexpr int BOX_MAX = 47;        // 3
constexpr int FB_SIGN = 50;        // +1 / -1: multiplies the force estimate used for feedback
constexpr int EST_MODE = 51;       // external torque estimate: 0 = libfranka tau_ext_hat_filtered, 1 = momentum observer
constexpr int OBS_HZ = 52;         // momentum observer cut-off [Hz]
constexpr int N = 53;
}  // namespace CFG

}  // namespace bars
