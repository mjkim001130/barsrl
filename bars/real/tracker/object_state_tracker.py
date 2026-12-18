"""
RealSense D456 + AprilTag object state tracker (BARS-RL real-robot experiments)

Estimates the object observation used by the policy (paper Eq. 10):
    q_t        : articulation state of the moving part (rad for revolute, m for prismatic)
    dp_o (3)   : translation of the object body since reset, in the world/robot-base frame [m]
    dtheta_o   : rotation (yaw about world z) of the object body since reset [rad]
    v_o (3)    : translational velocity of the object body [m/s]

Setup
    - One AprilTag (tag36h11) on the object body, one on the moving part (door / basket).
    - World frame: the policy wants dp_o / v_o / dtheta_o in the ROBOT ROOT frame. Either lay one tag flat on the
      table with its axes along the robot-root axes (--table-id 2; --T-base-table for a known offset), or give the
      camera pose in the robot root frame (--T-base-cam), e.g. from hand-eye calibration. Without either, the
      tracker reports in the CAMERA frame (a warning is printed).

Modes
    calib : keep the part CLOSED for ~2 s, then open it slowly by hand to the max and close it.
            Fits the joint axis in the body frame and saves the closed reference to --calib.
    run   : tracks and outputs the state at camera rate (30 Hz). Optional UDP (JSON) and CSV log.
            At the start of every episode (start-up, 'r' key, or 'reset' sent to --reset-port),
            the part must be LATCHED and the body still: the tracker averages --zero-frames frames
            and sets q = 0 and dp_o = dtheta_o = 0 there. The output has ready=False until then.
            The joint axis comes from the calib file; only the closed reference is re-measured,
            so a slightly shifted tag does not bias q. A warning is printed if the new closed
            reference differs from the calib file by > 3 deg / 3 mm.

Install
    pip install pyrealsense2 pupil-apriltags opencv-python scipy numpy
    (--show needs an OpenCV build with GUI support, i.e. opencv-python, not opencv-python-headless)

    python -m bars.real.tracker.object_state_tracker calib --joint revolute --tag-size 0.04 --calib microwave.json --show
    python -m bars.real.tracker.object_state_tracker run --joint revolute --tag-size 0.04 --calib microwave.json \
        --table-id 2 --udp 127.0.0.1:50120 --reset-port 50121 --log tracker.csv --show

Written for D4xx-series cameras; used with a D456 in the real-robot runs (2026-11-14/15). Verify the signs against
the sim once per setup (docs/real_robot.md).
"""
import argparse
import csv
import json
import socket
import time

import cv2
import numpy as np
import pyrealsense2 as rs
from pupil_apriltags import Detector
from scipy.spatial.transform import Rotation as Rot


# ----------------------------------------------------------------------------- utils
def to_T(Rm, t):
    T = np.eye(4)
    T[:3, :3] = Rm
    T[:3, 3] = np.asarray(t).reshape(3)
    return T


def inv_T(T):
    Ti = np.eye(4)
    Ti[:3, :3] = T[:3, :3].T
    Ti[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return Ti


def mean_pose(Ts):
    """Average a list of 4x4 poses (rotation mean via quaternions)."""
    Rs = Rot.from_matrix(np.stack([T[:3, :3] for T in Ts]))
    p = np.mean([T[:3, 3] for T in Ts], axis=0)
    return to_T(Rs.mean().as_matrix(), p)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


# ----------------------------------------------------------------------------- camera
class D456:
    def __init__(self, width=1280, height=720, fps=30, exposure=None):
        self.pipe = rs.pipeline()
        cfg = rs.config()
        cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        prof = self.pipe.start(cfg)

        sensor = prof.get_device().first_color_sensor()
        for opt, val in [(rs.option.global_time_enabled, 1)]:
            try:
                sensor.set_option(opt, val)
            except Exception:
                pass
        if exposure is not None:  # fixed exposure reduces motion blur / tag dropouts
            sensor.set_option(rs.option.enable_auto_exposure, 0)
            sensor.set_option(rs.option.exposure, float(exposure))

        intr = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.K = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]])
        self.dist = np.array(intr.coeffs[:5], dtype=np.float64)
        # pupil_apriltags assumes an undistorted pinhole image -> precompute undistortion maps
        self.map1, self.map2 = cv2.initUndistortRectifyMap(
            self.K, self.dist, None, self.K, (width, height), cv2.CV_16SC2)
        self.cam_params = (intr.fx, intr.fy, intr.ppx, intr.ppy)

    def read(self):
        frames = self.pipe.wait_for_frames()
        c = frames.get_color_frame()
        img = cv2.remap(np.asanyarray(c.get_data()), self.map1, self.map2, cv2.INTER_LINEAR)
        return img, c.get_timestamp() * 1e-3  # seconds

    def stop(self):
        self.pipe.stop()


# ----------------------------------------------------------------------------- tags
class TagPoser:
    """Finds tags and their pose.

    `mirrored` is for tags that were printed upside down -- reflected about a horizontal axis
    in their own plane. A mirrored tag is not a tag: the code does not exist in the family and
    no detector will ever read it, however crisp the print and however good the light. It can
    still be used, because a reflection of a flat pattern is the same thing as that pattern seen
    from behind: flip the picture and the tag is correct again. What then has to be undone is
    the flip itself, in both frames it touched -- the camera's, and the tag's own -- or every
    pose comes back mirrored and the appliance appears to move the wrong way.
    """

    def __init__(self, cam_params, family, tag_size, min_margin=30.0, mirrored=False):
        self.det = Detector(families=family, nthreads=4, quad_decimate=1.0, refine_edges=1)
        self.cam_params = cam_params
        self.tag_size = tag_size
        self.min_margin = min_margin
        self.mirrored = bool(mirrored)
        self._M = np.diag([1.0, -1.0, 1.0])      # camera y, flipped with the picture
        self._N = np.diag([1.0, -1.0, 1.0])      # the tag's own y, flipped with the pattern

    def detect(self, img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        params = self.cam_params
        if self.mirrored:
            h = gray.shape[0]
            gray = np.ascontiguousarray(gray[::-1])
            fx, fy, cx, cy = self.cam_params
            params = (fx, fy, cx, (h - 1) - cy)
        out = {}
        for d in self.det.detect(gray, estimate_tag_pose=True,
                                 camera_params=params, tag_size=self.tag_size):
            if d.decision_margin < self.min_margin:
                continue
            if np.linalg.det(d.pose_R) < 0.5:
                # degenerate / reflected pose from an ambiguous small tag: drop the frame
                # (it crashed joint_value with "Non-positive determinant", 2026-11-14)
                continue
            T = to_T(d.pose_R, d.pose_t)                               # T_cam_tag
            if self.mirrored:
                # Undo the flip: the pose came back in a left-handed camera frame, about a
                # left-handed tag frame. One reflection on each side makes a rotation again.
                T = np.block([[self._M @ T[:3, :3] @ self._N, (self._M @ T[:3, 3])[:, None]],
                              [np.zeros((1, 3)), np.ones((1, 1))]])
                h = img.shape[0]
                d.corners = np.stack([d.corners[:, 0], (h - 1) - d.corners[:, 1]], 1)
                d.center = np.array([d.center[0], (h - 1) - d.center[1]])
            out[d.tag_id] = (T, d)
        return out


# ----------------------------------------------------------------------------- joint model
def joint_value(T_body_part, calib):
    """Articulation state from the part pose expressed in the body frame."""
    a = np.asarray(calib["axis"])
    if calib["joint"] == "revolute":
        R_closed = Rot.from_quat(calib["R_closed_quat"]).as_matrix()
        dR = T_body_part[:3, :3] @ R_closed.T          # rotation about the hinge (body frame)
        return float(Rot.from_matrix(dR).as_rotvec() @ a)
    p_closed = np.asarray(calib["p_closed"])
    return float((T_body_part[:3, 3] - p_closed) @ a)


def fit_both(samples, n_closed):
    """Fit a revolute AND a prismatic model to the same calibration samples.

    Which of the two an appliance has is the one thing about it that cannot be read off the
    tags: a door and a drawer look the same to a camera until somebody says which. It is typed
    in, and typing it wrong costs a whole calibration. So both are fitted here and both are
    carried in the file, which turns the choice into something that can be corrected at the
    keyboard while the rig is running. Whichever model does not apply simply fails to fit, and
    the reason is kept, so the operator is told why rather than left with a key that does
    nothing.
    """
    out, why = {}, {}
    for j in ("revolute", "prismatic"):
        try:
            out[j] = fit_joint(samples, j, n_closed)
        except RuntimeError as e:
            why[j] = str(e)
    if not out:
        raise RuntimeError("; ".join(f"{k}: {v}" for k, v in why.items()))
    return out, why


def fit_joint(samples, joint, n_closed):
    """samples: list of T_body_part. First n_closed samples = closed state."""
    T_closed = mean_pose(samples[:n_closed])
    R_c, p_c = T_closed[:3, :3], T_closed[:3, 3]
    if joint == "revolute":
        rv = np.array([Rot.from_matrix(T[:3, :3] @ R_c.T).as_rotvec() for T in samples])
        rv = rv[np.linalg.norm(rv, axis=1) > np.deg2rad(5)]
        if len(rv) < 10:
            raise RuntimeError("Not enough open samples. Open the door wider.")
        axis = (rv / np.linalg.norm(rv, axis=1, keepdims=True)).mean(0)
    else:
        d = np.array([T[:3, 3] - p_c for T in samples])
        d = d[np.linalg.norm(d, axis=1) > 0.005]
        if len(d) < 10:
            raise RuntimeError("Not enough open samples. Pull the basket further.")
        axis = np.linalg.svd(d, full_matrices=False)[2][0]  # line through the closed position
        if (d @ axis).mean() < 0:
            axis = -axis
    axis = axis / np.linalg.norm(axis)
    calib = {"joint": joint, "axis": axis.tolist(),
             "R_closed_quat": Rot.from_matrix(R_c).as_quat().tolist(), "p_closed": p_c.tolist()}
    qs = [joint_value(T, calib) for T in samples]
    calib["q_max_observed"] = float(np.max(qs))
    return calib


# ----------------------------------------------------------------------------- world frame
def world_from_cam(args, cam, poser, n=30):
    """Returns T_w_cam. Priority: --T-base-cam file > table tag > camera frame."""
    if args.T_base_cam:
        return np.array(json.load(open(args.T_base_cam))["T_base_cam"])
    if args.table_id is None:
        print("[warn] No world frame given: using the camera frame. dtheta/z will not be gravity-aligned.")
        return np.eye(4)
    Ts = []
    while len(Ts) < n:
        img, _ = cam.read()
        tags = poser.detect(img)
        if args.table_id in tags:
            Ts.append(tags[args.table_id][0])
    T_cam_table = mean_pose(Ts)
    T_w_table = np.array(json.load(open(args.T_base_table))["T_base_table"]) if args.T_base_table else np.eye(4)
    print("[info] World frame from table tag.")
    return T_w_table @ inv_T(T_cam_table)


# ----------------------------------------------------------------------------- tracker
class ObjectStateTracker:
    """
    Episode-start zeroing: every episode starts with the part LATCHED (fully closed) and the
    body at rest. On reset, the tracker averages `zero_frames` frames and uses them as
    q = 0 (closed reference) and dp_o = 0, dtheta_o = 0 (body reference). The joint axis
    from the calibration file is kept; only the closed reference is re-measured.
    If the new closed reference differs from the calibration file by more than
    `zero_warn_q`, a warning is printed (part not fully latched, or tag moved).
    """

    def __init__(self, T_w_cam, calib, alpha_q=0.5, alpha_v=0.3, max_stale=5,
                 max_jump_q=np.deg2rad(15), max_jump_p=0.03, zero_frames=15,
                 zero_timeout_frames=90, beta_q=0.1, predict_s=0.25):
        self.T_w_cam = T_w_cam
        self.calib0 = dict(calib)          # reference from the calibration file (kept)
        self.calib = dict(calib)           # working copy, closed reference re-measured per episode
        self.alpha_q, self.alpha_v, self.max_stale = alpha_q, alpha_v, max_stale
        # q is an alpha-beta filter (position + rate): a measurement corrects the prediction by alpha_q (position)
        # and beta_q (rate); a frame without the part tag (blur, occlusion) uses the prediction for up to predict_s,
        # so a fast-opening door does not freeze at its last value (2026-11-14: q held 9 frames while it opened)
        self.beta_q, self.predict_s = beta_q, predict_s
        rev = calib["joint"] == "revolute"
        self.max_jump_q = max_jump_q if rev else 0.03
        self.zero_warn_q = np.deg2rad(3) if rev else 0.003
        self.max_jump_p = max_jump_p
        self.zero_frames, self.zero_timeout_frames = zero_frames, zero_timeout_frames
        self.reset_state()

    def set_calib(self, calib):
        """Swap the joint model and start a fresh episode.

        A swap always re-zeros: q = 0 is defined against the model, so the old zero means
        nothing once the model changes."""
        self.calib0 = dict(calib)
        self.calib = dict(calib)
        rev = calib["joint"] == "revolute"
        self.max_jump_q = np.deg2rad(15) if rev else 0.03
        self.zero_warn_q = np.deg2rad(3) if rev else 0.003
        self.reset_state()

    def reset_state(self):
        """Call at the start of every episode, with the part latched and the body at rest."""
        self.ready = False
        self.zero_body, self.zero_part, self.zero_tries = [], [], 0
        self.T_w_body0 = None
        self.q = 0.0
        self.qd = 0.0
        self.t_q = None
        self.p_prev = None
        self.t_prev = None
        self.v = np.zeros(3)
        self.dp = np.zeros(3)
        self.dth = 0.0
        self.stale_body = self.stale_part = 0
        self.zero_info = None

    def _zeroing(self, tags, body_id, part_id):
        self.zero_tries += 1
        if body_id in tags and part_id in tags:
            T_w_body = self.T_w_cam @ tags[body_id][0]
            self.zero_body.append(T_w_body)
            self.zero_part.append(inv_T(T_w_body) @ (self.T_w_cam @ tags[part_id][0]))
        if len(self.zero_body) >= self.zero_frames:
            self.T_w_body0 = mean_pose(self.zero_body)
            T_closed = mean_pose(self.zero_part)
            offset = joint_value(T_closed, self.calib0)   # closed pose seen with the file reference
            self.calib["R_closed_quat"] = Rot.from_matrix(T_closed[:3, :3]).as_quat().tolist()
            self.calib["p_closed"] = T_closed[:3, 3].tolist()
            self.p_prev = self.T_w_body0[:3, 3]
            self.ready = True
            self.zero_info = {"offset_vs_calib": offset, "frames": len(self.zero_body)}
            unit = "deg" if self.calib["joint"] == "revolute" else "mm"
            val = np.degrees(offset) if unit == "deg" else offset * 1e3
            msg = f"[zero] q=0 re-measured over {len(self.zero_body)} frames, offset vs calib = {val:+.2f} {unit}"
            if abs(offset) > self.zero_warn_q:
                msg += "  <-- WARNING: part may not be fully latched, or a tag moved. Check before running."
            print(msg)
        elif self.zero_tries >= self.zero_timeout_frames:
            print("[zero] WARNING: tags not visible during zeroing. Retrying.")
            self.zero_body, self.zero_part, self.zero_tries = [], [], 0

    def _state(self, t):
        return {
            "t": t,
            "q": self.q,
            "qd": self.qd,
            "dp_o": self.dp.tolist(),
            "dtheta_o": self.dth,
            "v_o": self.v.tolist(),
            # False while re-zeroing at episode start: do not start the policy yet
            "ready": self.ready,
            # policy runner should treat the state as unreliable when these are False
            "body_ok": self.ready and self.stale_body <= self.max_stale,
            "part_ok": self.ready and self.stale_part <= self.max_stale,
        }

    def update(self, tags, t, body_id, part_id):
        if not self.ready:
            self._zeroing(tags, body_id, part_id)
            if self.ready:
                self.t_prev = t
            return self._state(t)

        out_valid_body = out_valid_part = False
        T_w_body = None
        if body_id in tags:
            T_w_body = self.T_w_cam @ tags[body_id][0]
            p = T_w_body[:3, 3]
            dp = p - self.T_w_body0[:3, 3]
            if np.linalg.norm(dp - self.dp) < self.max_jump_p or self.stale_body > self.max_stale:
                self.dp = dp
                dR = T_w_body[:3, :3] @ self.T_w_body0[:3, :3].T
                self.dth = wrap(float(Rot.from_matrix(dR).as_rotvec()[2]))
                if self.p_prev is not None and t > self.t_prev:
                    v_raw = (p - self.p_prev) / (t - self.t_prev)
                    self.v = self.alpha_v * v_raw + (1 - self.alpha_v) * self.v
                self.p_prev, self.t_prev = p, t
                self.stale_body = 0
                out_valid_body = True
        if not out_valid_body:
            self.stale_body += 1

        dt = (t - self.t_q) if self.t_q is not None else 0.0
        dt = min(max(dt, 0.0), 0.1)
        since = self.stale_part * (1.0 / 30.0)
        q_pred = self.q + (self.qd * dt if since <= self.predict_s else 0.0)
        if T_w_body is not None and part_id in tags:
            T_body_part = inv_T(T_w_body) @ (self.T_w_cam @ tags[part_id][0])
            q_raw = joint_value(T_body_part, self.calib)
            if abs(q_raw - q_pred) < self.max_jump_q or self.stale_part > self.max_stale:
                r = q_raw - q_pred
                self.q = q_pred + self.alpha_q * r
                if dt > 1e-4 and self.stale_part <= self.max_stale:
                    self.qd += self.beta_q * r / dt
                elif self.stale_part > self.max_stale:
                    self.qd = 0.0            # re-acquired after a long gap: restart the rate
                self.stale_part = 0
                out_valid_part = True
        if not out_valid_part:
            self.stale_part += 1
            self.q = q_pred                  # coast on the rate (part_ok stays True up to max_stale frames)
            if since > self.predict_s:
                self.qd = 0.0
        self.t_q = t

        return self._state(t)


# ----------------------------------------------------------------------------- main
def draw(img, tags, state=None, joint=None, body_id=0, part_id=1, calib=None):
    """What the window shows while the rig runs.

    On the bench there is nothing to check the tracker against -- that is what the simulator was
    for -- so the window's job is different: it has to show the things that go wrong. Which of
    the two tags is in sight this instant, how big each lands and how far off square, the joint
    value in degrees or millimetres rather than radians, and whether the calibration it is all
    resting on was any good.

    Everything readable sits in one panel in the top-left and one line along the bottom, so
    nothing is written over anything else.
    """
    F = cv2.FONT_HERSHEY_SIMPLEX
    H, W = img.shape[:2]
    rev = (calib or {}).get("joint", "revolute") == "revolute"

    for _, (T_ct, d) in tags.items():
        c = d.corners.astype(int)
        cv2.polylines(img, [c.reshape(-1, 1, 2)], True, (0, 255, 0), 2)
        side = float(np.linalg.norm(d.corners[1] - d.corners[0]))
        nrm = T_ct[:3, 2]
        ray = T_ct[:3, 3] / max(np.linalg.norm(T_ct[:3, 3]), 1e-9)
        off = float(np.degrees(np.arccos(np.clip(abs(ray @ nrm), -1, 1))))
        label = f"{d.tag_id}: {side:.0f}px {off:.0f}deg {T_ct[2, 3]:.2f}m"
        # under the tag, not over it, and never off the edge
        (tw, th), _ = cv2.getTextSize(label, F, 0.5, 1)
        ox = int(np.clip(d.center[0] - tw / 2, 4, W - tw - 4))
        oy = int(np.clip(c[:, 1].max() + th + 6, th + 4, H - 4))
        cv2.putText(img, label, (ox, oy), F, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, label, (ox, oy), F, 0.5, (0, 255, 0), 1, cv2.LINE_AA)

    lines = []
    for tid, what in ((body_id, "body"), (part_id, "part")):
        got = tid in tags
        lines.append((f"tag {tid} ({what}): {'SEEN' if got else 'MISSING'}",
                      (0, 255, 0) if got else (0, 0, 255)))
    if state:
        if not state["ready"]:
            lines.append(("ZEROING - hold the part shut and the body still", (0, 200, 255)))
        else:
            q = state["q"]
            lines.append(((f"q = {np.degrees(q):+.1f} deg" if rev else f"q = {1e3 * q:+.1f} mm"),
                          (255, 255, 0)))
            lines.append((f"body moved {1e3 * np.linalg.norm(state['dp_o']):.0f} mm, "
                          f"turned {np.degrees(state['dtheta_o']):+.1f} deg", (255, 255, 0)))
    if calib is not None:
        qm = calib.get("q_max_observed", 0.0)
        if (abs(qm) < np.deg2rad(45)) if rev else (abs(qm) < 0.05):
            lines.append(("CALIBRATION IS THIN - only "
                          + (f"{np.degrees(qm):.0f} deg" if rev else f"{1e3 * qm:.0f} mm")
                          + " of travel. Run calib again, open it FULLY.", (0, 0, 255)))

    pad, lh = 10, 26
    wmax = max((cv2.getTextSize(t, F, 0.65, 2)[0][0] for t, _ in lines), default=0)
    panel = img[0:pad * 2 + lh * len(lines), 0:min(W, wmax + 2 * pad)]
    cv2.addWeighted(panel, 0.35, np.zeros_like(panel), 0.0, 0.0, panel)
    for i, (t, col) in enumerate(lines):
        cv2.putText(img, t, (pad, pad + lh * (i + 1) - 7), F, 0.65, col, 2, cv2.LINE_AA)

    if joint:
        bar = f"joint: {joint}    [i] initialise   [r] revolute   [p] prismatic   [q] quit"
        (tw, th), _ = cv2.getTextSize(bar, F, 0.6, 2)
        strip = img[H - th - 16:H, 0:min(W, tw + 20)]
        cv2.addWeighted(strip, 0.35, np.zeros_like(strip), 0.0, 0.0, strip)
        cv2.putText(img, bar, (10, H - 10), F, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
    cv2.imshow("object_state_tracker", img)
    return cv2.waitKey(1) & 0xFF


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["calib", "run"])
    ap.add_argument("--joint", choices=["revolute", "prismatic"], required=True)
    ap.add_argument("--body-id", type=int, default=0)
    ap.add_argument("--part-id", type=int, default=1)
    ap.add_argument("--table-id", type=int, default=None)
    ap.add_argument("--tag-family", default="tag36h11")
    ap.add_argument("--mirrored-tags", action="store_true",
                    help="the printed tags are upside down (mirrored). Read them anyway.")
    ap.add_argument("--tag-size", type=float, required=True, help="black square edge length [m]")
    ap.add_argument("--calib", default="joint_calib.json")
    ap.add_argument("--T-base-cam", default=None, help='json {"T_base_cam": 4x4}')
    ap.add_argument("--T-base-table", default=None, help='json {"T_base_table": 4x4}')
    ap.add_argument("--exposure", type=float, default=None)
    ap.add_argument("--calib-seconds", type=float, default=15.0)
    ap.add_argument("--udp", default=None, help="host:port to send JSON state")
    ap.add_argument("--reset-port", type=int, default=None,
                    help="UDP port to listen for 'reset' from the policy runner (episode start)")
    ap.add_argument("--zero-frames", type=int, default=15,
                    help="frames averaged at each episode start to define q=0 and dp_o=0")
    ap.add_argument("--log", default=None, help="CSV log path")
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()

    cam = D456(exposure=args.exposure)
    poser = TagPoser(cam.cam_params, args.tag_family, args.tag_size,
                     mirrored=args.mirrored_tags)
    if args.mirrored_tags:
        print("[cam] reading MIRRORED tags: the picture is flipped to decode them and the "
              "poses are flipped back")

    try:
        if args.mode == "calib":
            print("[calib] Keep the part CLOSED for 2 s, then open fully and close slowly.")
            samples, t0, n_closed = [], time.time(), None
            while time.time() - t0 < args.calib_seconds:
                img, _ = cam.read()
                tags = poser.detect(img)
                if args.body_id in tags and args.part_id in tags:
                    samples.append(inv_T(tags[args.body_id][0]) @ tags[args.part_id][0])
                if n_closed is None and time.time() - t0 > 2.0:
                    n_closed = len(samples)
                    print(f"[calib] closed reference: {n_closed} samples. Now open the part.")
                if args.show and draw(img, tags) == ord("q"):
                    break
            fits, why = fit_both(samples, max(n_closed or 0, 5))
            if args.joint not in fits:
                raise RuntimeError(f"--joint {args.joint} does not fit these samples: "
                                   f"{why[args.joint]}")
            calib = dict(fits[args.joint])
            calib["fits"] = fits                   # both models, so a run can switch live
            json.dump(calib, open(args.calib, "w"), indent=2)
            for j, f in fits.items():
                mark = "   <-- selected" if j == args.joint else ""
                print(f"[calib] {j:10s} axis={np.round(f['axis'], 3)} "
                      f"q_max={f['q_max_observed']:.3f}{mark}")
            for j, r in why.items():
                print(f"[calib] {j:10s} did not fit ({r}) -- that key will be refused at run time")
            print(f"[calib] saved {args.calib}")
            qm = calib["q_max_observed"]
            thin = abs(qm) < (np.deg2rad(45) if args.joint == "revolute" else 0.05)
            if thin:
                print(f"[calib] WARNING: the part was only opened "
                      + (f"{np.degrees(qm):.0f} deg" if args.joint == "revolute"
                         else f"{1e3 * qm:.0f} mm")
                      + ". An axis fitted to that little travel points almost anywhere, and the "
                        "joint value is that axis's share of the motion -- so the part can then "
                        "be swung about and the reading barely stir. Run calib again and open "
                        "it ALL THE WAY.")
            return

        calib = json.load(open(args.calib))
        fits = calib.get("fits") or {calib["joint"]: calib}
        if args.joint in fits:
            calib = fits[args.joint]
        elif args.joint != calib["joint"]:
            raise RuntimeError(f"--joint {args.joint} is not in {args.calib}, which holds "
                               f"{sorted(fits)}. Re-run calib.")
        T_w_cam = world_from_cam(args, cam, poser)
        tracker = ObjectStateTracker(T_w_cam, calib, zero_frames=args.zero_frames)

        sock, addr = None, None
        if args.udp:
            host, port = args.udp.split(":")
            sock, addr = socket.socket(socket.AF_INET, socket.SOCK_DGRAM), (host, int(port))
        rsock = None
        if args.reset_port:
            rsock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            rsock.bind(("0.0.0.0", args.reset_port))
            rsock.setblocking(False)
        writer = None
        if args.log:
            f = open(args.log, "w", newline="")
            writer = csv.writer(f)
            writer.writerow(["t", "q", "dpx", "dpy", "dpz", "dtheta", "vx", "vy", "vz",
                             "ready", "body_ok", "part_ok", "qd", "body_seen", "part_seen",
                             "body_margin", "part_margin", "n_tags"])

        def pick(joint, how):
            """Change the joint model without stopping the rig."""
            if joint not in fits:
                print(f"[run] {joint} is not in {args.calib} (it holds {sorted(fits)}); "
                      f"re-run calib on this appliance to get it")
                return
            if joint == tracker.calib["joint"]:
                print(f"[run] already {joint}")
                return
            tracker.set_calib(fits[joint])
            print(f"[run] joint -> {joint} ({how}). Re-zeroing: keep the part latched and still.")

        print(f"[run] joint = {tracker.calib['joint']}; {args.calib} holds {sorted(fits)}. "
              f"Zeroing now.\n"
              f"[run]   i = initialise (new episode)    r = revolute    p = prismatic    q = quit\n"
              f"[run]   the policy runner can also send reset / revolute / prismatic to "
              f"--reset-port")
        while True:
            if rsock:
                try:
                    msg, _ = rsock.recvfrom(64)
                    cmd = msg.strip().lower()
                    if cmd == b"reset":
                        tracker.reset_state()
                        print("[run] initialised (udp)")
                    elif cmd in (b"revolute", b"prismatic"):
                        pick(cmd.decode(), "udp")
                except BlockingIOError:
                    pass
            img, t = cam.read()
            tags = poser.detect(img)
            s = tracker.update(tags, t, args.body_id, args.part_id)
            if sock:
                sock.sendto(json.dumps(s).encode(), addr)
            if writer:
                mg = lambda i: round(float(tags[i][1].decision_margin), 1) if i in tags else ""  # noqa: E731
                writer.writerow([s["t"], s["q"], *s["dp_o"], s["dtheta_o"], *s["v_o"],
                                 s["ready"], s["body_ok"], s["part_ok"], s.get("qd", ""),
                                 int(args.body_id in tags), int(args.part_id in tags),
                                 mg(args.body_id), mg(args.part_id), len(tags)])
            if args.show:
                key = draw(img, tags, s, tracker.calib["joint"],
                           args.body_id, args.part_id, tracker.calib)
                if key == ord("q"):
                    break
                if key == ord("i"):
                    tracker.reset_state()
                    print("[run] initialised")
                elif key == ord("r"):
                    pick("revolute", "key r")
                elif key == ord("p"):
                    pick("prismatic", "key p")
    finally:
        cam.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
