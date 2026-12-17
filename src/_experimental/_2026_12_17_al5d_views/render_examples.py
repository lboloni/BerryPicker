"""Example images of the best simulator views for dev2 and dev3 (score_views.py).

For each camera and each of the TOP views of best_<cam>.csv, a title line with the transform and
one row per example frame: the original pose-matched sim frame with the crop window drawn | the
sim frame transformed (zoomed, rotated, cropped) to the real framing | the real target frame.
Writes <img>/<cam>_<rank>_<view>.jpg.
"""
import csv
import math
import pathlib
import sys

import cv2
import numpy as np

TOP = 5
EXAMPLES = [0, 27, 54]       # frame pairs shown (of the 80), the same for every view


def to_real(img, cx, cy, side, roll, interp=cv2.INTER_LINEAR):
    """The sim image (256 px) seen through the crop window: output pixel p -> sim q."""
    k, a = side / 256, math.radians(roll)
    A = k * np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])
    t = np.array([cx, cy]) - A @ np.array([128, 128])
    return cv2.warpAffine(img, np.hstack([A, t[:, None]]), (256, 256), flags=interp | cv2.WARP_INVERSE_MAP)


def window(cx, cy, side, roll):
    k, a = side / 256, math.radians(roll)
    A = k * np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])
    corners = np.array([[0, 0], [256, 0], [256, 256], [0, 256]]) - 128
    return (corners @ A.T + [cx, cy]).astype(np.int32)


def main(out, img):
    out, img = pathlib.Path(out), pathlib.Path(img)
    img.mkdir(parents=True, exist_ok=True)
    z = np.load(out / "masks.npz")
    views = list(z["views"])
    for cam in ["dev2", "dev3"]:
        rows = list(csv.DictReader(open(out / f"best_{cam}.csv")))[:TOP]
        for rank, r in enumerate(rows, 1):
            vi = views.index(r["view"])
            cx, cy, side, roll = float(r["crop_cx"]), float(r["crop_cy"]), float(r["crop_side"]), float(r["roll"])
            lines = []
            for k in EXAMPLES:
                real = z[f"rgb_{cam}"][k]
                sim = z["sim_rgb"][k, vi].copy()
                warped = to_real(sim, cx, cy, side, roll)
                sm = to_real(z["sim_mask"][k, vi] * 255, cx, cy, side, roll, cv2.INTER_NEAREST) > 127
                cv2.polylines(sim, [window(cx, cy, side, roll)], True, (255, 0, 0), 2)
                lines.append(np.hstack([sim, np.full((256, 4, 3), 255, np.uint8), warped,
                                        np.full((256, 4, 3), 255, np.uint8), real]))
            title = np.full((56, lines[0].shape[1], 3), 255, np.uint8)
            text = [f"{r['view']} -> {cam}: zoom {float(r['zoom']):.2f}x, roll {roll:.0f} deg, "
                    f"crop centre ({cx:.0f}, {cy:.0f}) side {side:.0f} px",
                    "original sim (crop window)          transformed sim                  real target"]
            for j, t in enumerate(text):
                cv2.putText(title, t, (6, 22 + 26 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
            sheet = cv2.cvtColor(np.vstack([title] + lines), cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(img / f"{cam}_{rank}_{r['view']}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
