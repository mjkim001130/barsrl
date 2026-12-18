"""Printable AprilTag sheet for the object-state tracker.

    python -m bars.real.tracker.make_apriltags --mm 40 60 --out apriltags_print.pdf

The tracker reads tag36h11. Two tags are needed per appliance: id 0 goes on the BODY (the part
that is supposed to stay still) and id 1 on the DOOR or DRAWER. A third, id 2, is only needed if
the world frame is to be taken from a tag lying on the worktop instead of from hand-eye
calibration.

The size written beside each tag is the BLACK SQUARE's edge -- the number the tracker wants in
``--tag-size``, in metres. The white margin around it is not part of that measurement; it is
there because the detector finds a tag by the step from white to the black border, and a tag
butted straight against a dark appliance has no such step.

Everything is drawn as vector rectangles, so the sheet prints as sharp as the printer can manage.
Print at 100 % / actual size -- NOT "fit to page", which silently rescales and makes every
distance the tracker reports wrong by that factor. The ruler at the bottom is there to check.
"""
import argparse

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

MM = 1.0 / 25.4  # mm to inches


def bits(tag_id):
    """The 8x8 black/white grid of a tag36h11 marker, border included."""
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    img = cv2.aruco.generateImageMarker(d, int(tag_id), 8 * 10)
    return img.reshape(8, 10, 8, 10).mean(axis=(1, 3)) < 128     # True = black


def draw(ax, tag_id, mm, x, y):
    """One tag with its white quiet zone, in millimetres on the page."""
    cell = mm / 8.0
    ax.add_patch(Rectangle((x - cell, y - cell), mm + 2 * cell, mm + 2 * cell,
                           fc="white", ec="0.75", lw=0.3))
    B = bits(tag_id)
    for r in range(8):
        for c in range(8):
            if B[r, c]:
                # Row r goes r cells DOWN the page: the axis is inverted so that y grows
                # downward, like the page and like the image the bits came from. Writing
                # (7 - r) here, as one would on an upward axis, flipped every tag top to
                # bottom -- and a mirrored AprilTag is not a tag at all. It looks perfectly
                # convincing, prints beautifully, and no detector on earth will read it.
                ax.add_patch(Rectangle((x + c * cell, y + r * cell), cell * 1.003,
                                       cell * 1.003, fc="black", ec="none"))
    ax.text(x + mm / 2, y - cell - 4.5, f"id {tag_id}   {mm:.0f} mm   "
            f"({'BODY' if tag_id == 0 else 'DOOR / DRAWER' if tag_id == 1 else 'WORKTOP'})",
            ha="center", va="top", fontsize=7.5)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mm", type=float, nargs="+", default=[40.0, 60.0],
                    help="black-square sizes to print, one row each")
    ap.add_argument("--ids", type=int, nargs="+", default=[0, 1],
                    help="0 = body, 1 = door/drawer, 2 = worktop")
    ap.add_argument("--out", default="apriltags_print.pdf")
    a = ap.parse_args()

    W, H = 210.0, 297.0                                   # A4 in mm
    fig = plt.figure(figsize=(W * MM, H * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.invert_yaxis()
    ax.axis("off")

    ax.text(W / 2, 14, "AprilTag  tag36h11  -  object state tracking",
            ha="center", fontsize=11, weight="bold")
    ax.text(W / 2, 21, "Print at 100 % / actual size.  Do NOT use 'fit to page'.",
            ha="center", fontsize=8)

    y = 34.0
    for mm in a.mm:
        x = 20.0
        for tid in a.ids:
            draw(ax, tid, mm, x, y)
            x += mm + mm / 4 + 22
        y += mm + mm / 4 + 20

    # a ruler, so the print can be checked with any tape measure before anything is stuck down
    y0 = H - 32
    ax.plot([20, 120], [y0, y0], color="black", lw=1.2)
    for k in range(11):
        ax.plot([20 + 10 * k] * 2, [y0 - 2.5, y0 + 2.5], color="black", lw=0.9)
    ax.text(70, y0 + 9, "this line must measure exactly 100 mm", ha="center", fontsize=8)
    ax.text(W / 2, H - 14,
            "id 0 -> appliance BODY (stays still).   id 1 -> the DOOR or DRAWER that moves.\n"
            "Give the tracker the BLACK SQUARE size in metres, e.g.  --tag-size 0.040",
            ha="center", va="center", fontsize=7.5)

    fig.savefig(a.out)
    print(f"wrote {a.out}: tag36h11 ids {a.ids} at {', '.join(f'{m:.0f} mm' for m in a.mm)}")


if __name__ == "__main__":
    main()
