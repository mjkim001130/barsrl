"""UDP packet layout between the Python side and cpp/bars_arm_server, mirror of cpp/protocol.hpp.
Change both together. All fields are little-endian float64."""
import numpy as np

STATE_MAGIC = 20261113.0
CMD_MAGIC = 20261114.0

# state indices
MAGIC, SEQ, T, MODE, FLAGS, SUCCESS_RATE, CMD_SEQ, ROBOT_MODE = range(8)
Q, DQ, TAU_J, TAU_EXT = 8, 15, 22, 29
O_T_F, O_T_EE = 36, 52
F_EXT_F, O_F_EXT, K_F_EXT = 68, 74, 80
TAU_CMD, V_EE, POSE_ERR, F_CMD = 86, 93, 99, 105
STATE_N = 111

MODE_IDLE, MODE_HOLD, MODE_MOVE, MODE_OSC, MODE_ERROR = 0, 1, 2, 3, 9
MODE_NAMES = {0: "idle", 1: "hold", 2: "joint move", 3: "force/position control (OSC)", 9: "error (needs recovery)"}
FLAG_CONFIGURED, FLAG_SAFETY_FORCE, FLAG_SAFETY_SPEED, FLAG_SAFETY_BOX, FLAG_WATCHDOG, FLAG_MOVE_DONE, FLAG_REFLEX = 1, 2, 4, 8, 16, 32, 64
FLAG_TEXT = {FLAG_SAFETY_FORCE: "stopped: force limit exceeded", FLAG_SAFETY_SPEED: "stopped: speed limit exceeded",
             FLAG_SAFETY_BOX: "stopped: left the workspace box", FLAG_WATCHDOG: "stopped: commands stopped arriving",
             FLAG_REFLEX: "robot reflex stop (needs recovery)"}

# commands
CMD_N = 80
CMD_CONFIG, CMD_HOLD, CMD_MOVE, CMD_OSC_START, CMD_OSC, CMD_RECOVER, CMD_QUIT = range(1, 8)
# CONFIG payload offsets
CFG_F_T_EE, CFG_KP, CFG_ZETA, CFG_FORCE_SEL, CFG_FORCE_GAIN = 0, 16, 22, 23, 29
CFG_NULL_KP, CFG_NULL_ZETA, CFG_JOINT_DAMPING, CFG_TAU_LIMIT = 30, 31, 32, 33
CFG_F_STOP, CFG_V_STOP, CFG_FEEDBACK, CFG_WATCHDOG, CFG_BOX_MIN, CFG_BOX_MAX, CFG_FB_SIGN = 40, 41, 42, 43, 44, 47, 50
CFG_EST_MODE, CFG_OBS_HZ = 51, 52


def cmd_packet(ctype, seq, payload=()):
    a = np.zeros(CMD_N)
    a[0], a[1], a[2] = CMD_MAGIC, ctype, seq
    p = np.ravel(np.asarray(payload, dtype=float))
    a[3:3 + p.size] = p
    return a.astype("<f8").tobytes()


def config_payload(F_T_ee, kp, zeta, force_sel, force_gain, null_kp, null_zeta, joint_damping, tau_limit,
                   f_stop, v_stop, feedback, watchdog, box_min=(0, 0, 0), box_max=(0, 0, 0), fb_sign=1.0, est_mode=0, obs_hz=5.0):
    p = np.zeros(53)
    p[CFG_F_T_EE:CFG_F_T_EE + 16] = np.asarray(F_T_ee, float).ravel(order="F")  # column-major
    p[CFG_KP:CFG_KP + 6] = kp
    p[CFG_ZETA] = zeta
    p[CFG_FORCE_SEL:CFG_FORCE_SEL + 6] = force_sel
    p[CFG_FORCE_GAIN] = force_gain
    p[CFG_NULL_KP], p[CFG_NULL_ZETA], p[CFG_JOINT_DAMPING] = null_kp, null_zeta, joint_damping
    p[CFG_TAU_LIMIT:CFG_TAU_LIMIT + 7] = tau_limit
    p[CFG_F_STOP], p[CFG_V_STOP], p[CFG_FEEDBACK], p[CFG_WATCHDOG] = f_stop, v_stop, feedback, watchdog
    p[CFG_BOX_MIN:CFG_BOX_MIN + 3], p[CFG_BOX_MAX:CFG_BOX_MAX + 3] = box_min, box_max
    p[CFG_FB_SIGN] = fb_sign
    p[CFG_EST_MODE], p[CFG_OBS_HZ] = est_mode, obs_hz
    return p


def parse_state(buf):
    if len(buf) != STATE_N * 8:
        return None
    s = np.frombuffer(buf, dtype="<f8")
    if s[MAGIC] != STATE_MAGIC:
        return None
    return s


def mat(s, off):
    return s[off:off + 16].reshape(4, 4, order="F")
