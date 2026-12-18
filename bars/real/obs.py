"""Real measurements -> the policy's observation vector, exactly as the simulator builds it (deploy_spec.json).

Inputs per policy step (30 Hz):
  arm state packets (bars_arm_server, both arms), hand joint angles + tactile (hands.py / tactile.py),
  tracker JSON (tracker/object_state_tracker.py), the episode goal, the last applied action.
Frames, joint lists, defaults, clips all come from deploy_spec.json (exported from the training env), never from
rig.json: rig.json was built for another hand mounting (roll 180) and is only used for network, gains, safety.
"""
import numpy as np

from . import protocol as P
from .frames import wrench_flange_to


def quat_wxyz(R):
    """rotation matrix -> unit quaternion (w, x, y, z), w >= 0 (the sign is fixed later against the reference)"""
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    q /= np.linalg.norm(q)
    return q if q[0] >= 0 else -q


def rot_axis(axis, th):
    a = np.asarray(axis, float)
    n = np.linalg.norm(a)
    if n < 1e-9 or abs(th) < 1e-12:
        return np.eye(3)
    a = a / n
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(th) * k + (1 - np.cos(th)) * k @ k


def side_of(name):
    return "left" if name.startswith("left") else "right"


class ObsBuilder:
    ROLE_SIDE = {"pull": "left", "support": "right"}

    def __init__(self, spec, tactile_maps, fb_sign=None):
        self.spec = spec
        self.terms = {t["name"]: t for t in spec["obs"]}
        self.dim = spec["obs_dim"]
        self.frames = {s: {k: np.array(v, float) for k, v in f.items()} for s, f in spec["frames"].items()}
        self.tactile = tactile_maps                      # obs term name -> TactileMap
        self.fb_sign = fb_sign or {"pull": 1.0, "support": 1.0}
        self.tare = {"pull": np.zeros(6), "support": np.zeros(6)}
        self.open_sign = float(spec["door_open_sign"])
        ref = np.array(spec["reference"]["obs"]) if spec.get("reference") else None
        t = self.terms["ee_pose"]
        self.q_prev = [ref[t["offset"] + 7 * i + 3:t["offset"] + 7 * i + 7] if ref is not None else None for i in range(len(t["bodies"]))]
        tf = spec.get("task_frame")
        self.task_frame = tf

    # ------------------------------------------------------------------ pieces
    def role_of_side(self, side):
        return "pull" if side == "left" else "support"

    def T_root_body(self, states, body):
        side = side_of(body)
        s = states[self.role_of_side(side)]
        return self.frames[side]["T_root_link0"] @ P.mat(s, P.O_T_F) @ self.frames[side][f"F_T_{body}"]

    def wrist_raw(self, states, role):
        term = self.terms[f"{role}_wrist_ft"]
        side = self.ROLE_SIDE[role]
        Tw = self.frames[side][f"F_T_{term['wrist_body']}"]
        s = states[role]
        return wrench_flange_to(Tw, s[P.F_EXT_F:P.F_EXT_F + 6]) * self.fb_sign[role]

    def set_tare(self, samples):
        """samples: role -> (n, 6) raw wrist wrenches at rest before the grip closes (sim tares there too)"""
        for role, w in samples.items():
            self.tare[role] = np.mean(np.asarray(w, float), axis=0)

    def wrist(self, states, role):
        return self.wrist_raw(states, role) - self.tare[role]

    def joints(self, states, term):
        """joint_pos_rel / joint_vel_rel over the arm joints in the spec's (interleaved) order"""
        idx = P.DQ if "vel" in term.get("func", term["name"]) else P.Q
        out = []
        for n, d in zip(term["joints"], term["default"]):
            side, j = n.split("_joint")
            s = states[self.role_of_side(side)]
            out.append(s[idx + int(j) - 1] - d)
        return np.array(out)

    def R_task_root(self, progress, dtheta=0.0):
        """pull task frame (the door / drawer link) in the robot root"""
        tf = self.task_frame
        R0 = np.array(tf["R_closed_root"], float)
        q_raw = self.open_sign * progress
        R = rot_axis(tf["axis_root"], q_raw) @ R0 if tf["joint"] == "revolute" else R0
        return rot_axis([0, 0, 1], dtheta) @ R

    def R_task_base(self, role, progress, dtheta=0.0):
        """the R_task the arm server wants (task axes in the arm's link0 frame); None = the ee frame"""
        a = next(a for a in self.spec["actions"] if a["name"] == f"{role}_dx")
        if not a["task_frame"].startswith("object/"):
            return None
        side = self.ROLE_SIDE[role]
        return self.frames[side]["T_root_link0"][:3, :3].T @ self.R_task_root(progress, dtheta)

    # ------------------------------------------------------------------ the vector
    def build(self, states, hand_q, tactile_raw, tracker, goal_abs, last_action):
        """states: role -> state packet; hand_q: role -> {joint: rad}; tactile_raw: role -> {channel: value};
        tracker: dict (object_state_tracker JSON); goal_abs: |goal| (rad / m); last_action (25)"""
        o = np.zeros(self.dim)
        parts = {}
        for name, t in self.terms.items():
            if name in ("joint_pos", "joint_vel"):
                v = self.joints(states, t)
            elif name == "ee_pose":
                v = []
                for i, b in enumerate(t["bodies"]):
                    T = self.T_root_body(states, b)
                    q = quat_wxyz(T[:3, :3])
                    if self.q_prev[i] is not None and np.dot(q, self.q_prev[i]) < 0:
                        q = -q                                  # keep the sim's hemisphere, continuously
                    self.q_prev[i] = q
                    v += list(T[:3, 3]) + list(q)
                v = np.array(v)
            elif name in ("pull_grip", "support_grip"):
                role = name.split("_")[0]
                v = np.array([hand_q[role].get(n, d) - d for n, d in zip(t["joints"], t["default"])])
            elif name.endswith("wrist_ft"):
                v = self.wrist(states, name.split("_")[0])
            elif name.endswith("tactile"):
                v = self.tactile[name](tactile_raw.get(name.split("_")[0], {}))
            elif name == "door_progress":
                v = np.array([float(tracker.get("q", 0.0))])
            elif name == "door_goal":
                v = np.array([self.open_sign * goal_abs])
            elif name == "door_goal_error":
                v = np.array([self.open_sign * (goal_abs - float(tracker.get("q", 0.0)))])
            elif name == "object_drift":
                rot = tracker.get("drot_o")
                rot = abs(float(tracker.get("dtheta_o", 0.0))) if rot is None else float(rot)
                v = np.concatenate([np.asarray(tracker.get("dp_o", [0, 0, 0]), float), [rot],
                                    np.asarray(tracker.get("v_o", [0, 0, 0]), float)])
            elif name == "actions":
                v = np.asarray(last_action, float)
            else:
                raise KeyError(f"observation term {name!r} has no real-side source")
            if t.get("clip") is not None:
                v = np.clip(v, t["clip"][0], t["clip"][1])
            assert v.size == t["dim"], (name, v.size, t["dim"])
            o[t["offset"]:t["offset"] + t["dim"]] = v
            parts[name] = v
        o = np.clip(np.nan_to_num(o, nan=0.0, posinf=100.0, neginf=-100.0), -100.0, 100.0)  # env._sanitise
        return o, parts
