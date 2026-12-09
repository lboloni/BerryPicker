"""PLAN-ExtendedSegmentedImage step 9: the images of RESULTS-ExtendedSegmentedImage.md: per robot,
6 frames where the robot reaches the frame border: the segmented frame (before), the blank
canvas, the extended image (after), the marking mask, and the fitted silhouette drawn on the
original frame (to judge the fit).

usage: python figures.py <config>...   writes robot_segmentation/extension/figures/"""
import pathlib
import sys

import cv2
import numpy as np
import yaml

from extend import PAD, SIZE, Extender, blank, fixed_masks
from robots import labels
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "consistency"))
from common import WORK, episodes, load_frames, white  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parent / "figures"
FRAME_COLOR = (90, 90, 230)


def touches_border(mask, width=2):
    return mask[:width].any() or mask[-width:].any() or mask[:, :width].any() or mask[:, -width:].any()


def picks(config, n=6, seed=0, demos=None):
    """n frames (one per episode where possible) whose mask reaches the frame border;
    demos: the episodes to pick from (default: all)"""
    demos = episodes(config) if demos is None else demos
    rng = np.random.default_rng(seed)
    out = []
    for e in demos:
        m = fixed_masks(config, e)
        idx = [i for i in range(0, len(m), 3) if touches_border(m[i])]
        if idx:
            out.append((e, int(rng.choice(idx))))
        if len(out) == n:
            break
    for e in demos:                     # too few frames reach the border: fill up with others
        if len(out) >= n:
            break
        if e not in [x[0] for x in out]:
            out.append((e, int(rng.integers(0, len(fixed_masks(config, e))))))
    return out


def label(img, text):
    img = img.copy()
    cv2.putText(img, text, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return img


def frame_box(img):
    img = img.copy()
    cv2.rectangle(img, (PAD - 1, PAD - 1), (PAD + SIZE, PAD + SIZE), FRAME_COLOR, 1)
    return img


def overlay(frame, sil):
    img = frame.copy()
    contours, _ = cv2.findContours(sil.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(img, contours, -1, (255, 0, 255), 1)
    return img


def grid(config):
    ext = Extender(config) if (WORK / "extension" / config / "camera.yaml").exists() else None
    cols = []
    for e, i in picks(config):
        f, m = load_frames(config, e)[i], fixed_masks(config, e)[i]
        canvas0, _ = blank(f, m)
        col = [label(cv2.resize(white(f[None], m[None])[0], (2 * SIZE, 2 * SIZE), interpolation=cv2.INTER_NEAREST),
                     f"segmented {e[-8:]} #{i}"),
               label(frame_box(canvas0), "blank canvas")]
        if ext:
            lab = labels(config, e)[i]
            canvas, synth = ext.extend(f, m, lab)
            marked = np.full_like(canvas, 255)
            marked[synth] = (230, 120, 0)
            marked[PAD:PAD + SIZE, PAD:PAD + SIZE][m] = (120, 120, 120)
            col += [label(frame_box(canvas), "extended"), label(frame_box(marked), "filled in (orange)"),
                    label(cv2.resize(overlay(f, ext.silhouette(lab)), (2 * SIZE, 2 * SIZE),
                                     interpolation=cv2.INTER_NEAREST), "fitted model on the frame")]
        cols.append(np.vstack(col))
    return np.hstack([np.pad(c, ((0, 0), (3, 3), (0, 0)), constant_values=255) for c in cols])


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for c in sys.argv[1:]:
        img = cv2.resize(grid(c), None, fx=0.35, fy=0.35, interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(OUT / f"{c}_extended.jpg"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
        print("figure", c)
