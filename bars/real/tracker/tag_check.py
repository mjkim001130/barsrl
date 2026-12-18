"""Point the D456 at the tags and see, live, whether they can be read -- and if not, why.

The calibration step only ever says "0 samples": true, but useless. This says how many tags are
in the picture, how big each one lands on the sensor, and how confident the decode was, so the
camera can be moved until the numbers are right rather than guessed at.

    python -m bars.real.tracker.tag_check                 # 40 mm tags, tag36h11
    python -m bars.real.tracker.tag_check --tag-size 0.06
    s = save the current frame   q = quit

Needs an OpenCV build with GUI support (opencv-python) for the live window.
"""
import argparse
import os
import time

import cv2
import numpy as np

# tag_check borrows the tracker's camera and detector, so that what it reports is what the tracker will see,
# not an approximation
from . import object_state_tracker as T

FAMILIES = ("tag36h11", "tag25h9", "tag16h5", "tagStandard41h12", "tagStandard52h13",
            "tagCircle21h7", "tagCircle49h12", "tagCustom48h12")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag-size", type=float, default=0.04, help="black square edge [m]")
    ap.add_argument("--family", default="tag36h11")
    ap.add_argument("--margin", type=float, default=5.0,
                    help="show detections this weak too; the tracker itself demands 30")
    ap.add_argument("--exposure", type=float, default=None)
    ap.add_argument("--out", default="tag_check", help="folder for saved frames")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    cam = T.D456(exposure=args.exposure)
    # Both ways round, every frame. A tag printed upside down is invisible to the detector and
    # looks perfectly fine to a person, so "nothing found" has to be able to tell the two apart
    # without anyone having to suspect it first.
    poser = T.TagPoser(cam.cam_params, args.family, args.tag_size, min_margin=args.margin)
    poser_m = T.TagPoser(cam.cam_params, args.family, args.tag_size, min_margin=args.margin,
                         mirrored=True)
    fx, fy, cx, cy = cam.cam_params
    print(f"[cam] {args.family}, tag {1e3 * args.tag_size:.0f} mm, fx={fx:.0f}")
    print("[cam] s = save a frame, q = quit\n")

    # Every family at once. "Nothing found" does not say whether the tag is unreadable or simply
    # not the family being asked for, and the two want opposite fixes -- move the camera, or print
    # a different sheet. Asking all of them answers it in one look.
    from pupil_apriltags import Detector as _Det
    others = {}
    for _f in FAMILIES:
        if _f == args.family:
            continue
        try:
            others[_f] = _Det(families=_f, nthreads=2, quad_decimate=1.0, refine_edges=1)
        except Exception:                                                     # noqa: BLE001
            pass

    shot, last = 0, 0.0
    try:
        while True:
            img, _ = cam.read()
            tags = poser.detect(img)
            mirrored = False
            if not tags:
                tags = poser_m.detect(img)
                mirrored = bool(tags)
            for tid, (T_cam_tag, det) in tags.items():
                c = det.corners.astype(int)
                side = float(np.linalg.norm(det.corners[1] - det.corners[0]))
                z = float(T_cam_tag[2, 3])
                ok = det.decision_margin >= 30.0
                col = (0, 255, 0) if ok else (0, 165, 255)
                cv2.polylines(img, [c.reshape(-1, 1, 2)], True, col, 3)
                cv2.putText(img, f"{tid}: {side:.0f}px  {side / 8:.1f}px/cell  {z:.2f}m"
                                 f"  margin {det.decision_margin:.0f}",
                            tuple(c[0] + np.array([0, -10])), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, col, 2)
            msg = (f"{len(tags)} tag(s): " + ", ".join(str(t) for t in sorted(tags))
                   + ("   [MIRRORED -- run with --mirrored-tags]" if mirrored else "")
                   if tags else "NOTHING FOUND")
            cv2.putText(img, msg, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                        (0, 255, 0) if len(tags) >= 2 else (0, 0, 255), 2)
            cv2.putText(img, "green = the tracker would accept it;  orange = too weak, it would not",
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 1)
            cv2.imshow("tag_check", img)

            now = time.time()
            if now - last > 1.0:
                last = now
                if tags:
                    if mirrored:
                        print("  these tags are printed UPSIDE DOWN. They read fine once the "
                              "picture is flipped, so add  --mirrored-tags  to calib and run.",
                              flush=True)
                    print("  " + " | ".join(
                        f"tag {t}: {np.linalg.norm(d.corners[1] - d.corners[0]):.0f} px, "
                        f"{np.linalg.norm(d.corners[1] - d.corners[0]) / 8:.1f} px/cell, "
                        f"{P[2, 3]:.2f} m, margin {d.decision_margin:.0f}"
                        f"{'' if d.decision_margin >= 30 else '  <-- TOO WEAK'}"
                        for t, (P, d) in sorted(tags.items())), flush=True)
                else:
                    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
                    hits = []
                    for fname, det in others.items():
                        for d in det.detect(gray):
                            if d.decision_margin > 25:
                                hits.append(f"{fname} id {d.tag_id} (margin {d.decision_margin:.0f})")
                    note = ("  it IS a tag, but of another kind: " + ", ".join(sorted(set(hits)))
                            + f"  -> re-run with --family {hits[0].split()[0]}" if hits else
                            "  no tag of ANY kind in the picture")
                    print(f"  nothing found. sharpness {sharp:.0f} "
                          f"({'blurred -- move back a little' if sharp < 60 else 'focus is fine'})"
                          f"\n{note}", flush=True)
                raw = os.path.join(args.out, "live_raw.png")
                cv2.imwrite(raw, img)

            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
            if k == ord("s"):
                p = os.path.join(args.out, f"frame_{shot:02d}.png")
                cv2.imwrite(p, img)
                print(f"  saved {p}", flush=True)
                shot += 1
    finally:
        cam.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
