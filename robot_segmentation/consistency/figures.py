"""PLAN-ConsistentSegmentation step 9: the before/after images of RESULTS-ConsistentSegmentation.md.
usage: python figures.py <config>...   writes robot_segmentation/consistency/figures/"""
import sys

import cv2
import numpy as np

from common import CONFIGS, HERE, WORK, episodes, load_frames, load_masks

OUT = HERE / "figures"
RED, GREEN = np.array([230, 30, 30]), np.array([30, 170, 30])


def tinted(frame, before, after):
    """the fixed mask on white, with what the fix removed in red and added in green"""
    img = np.full_like(frame, 255)
    img[after] = frame[after]
    removed, added = before & ~after, after & ~before
    img[removed] = (0.35 * frame[removed] + 0.65 * RED).astype(np.uint8)
    img[added] = (0.35 * frame[added] + 0.65 * GREEN).astype(np.uint8)
    return img


def on_white(frame, mask):
    img = np.full_like(frame, 255)
    img[mask] = frame[mask]
    return img


def label(img, text):
    img = img.copy()
    cv2.putText(img, text, (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1, cv2.LINE_AA)
    return img


def fixed(config, e, kind, version):
    return np.unpackbits(np.load(WORK / version / config / f"{e}_{kind}.npz")["masks"], axis=-1).astype(bool)


def samples(config, n=6, seed=0):
    """the frames of the contact sheet: one per episode, a random frame"""
    rng = np.random.default_rng(seed)
    eps = episodes(config)
    out = []
    for i in range(n):
        e = eps[i % len(eps)]
        f = load_frames(config, e)
        out.append((e, int(rng.integers(0, len(f)))))
    return out


def grid(config, version="fixed"):
    kinds = ["offline", "realtime"] if CONFIGS[config][2] else ["offline"]
    cols = []
    for e, i in samples(config):
        f = load_frames(config, e)[i]
        col = [label(f, f"{e[-8:]} #{i}")]
        for kind in kinds:
            b = load_masks(config, e, kind)[i]
            v = "retrained" if kind == "realtime" and (WORK / "retrained" / config).exists() else version
            a = fixed(config, e, kind, v)[i]
            col += [label(on_white(f, b), f"night {kind}"), label(tinted(f, b, a), f"fixed {kind}")]
        cols.append(np.vstack(col))
    return np.hstack([np.pad(c, ((0, 0), (2, 2), (0, 0)), constant_values=255) for c in cols])


def strip(config, version="fixed", n=12, step=2):
    """consecutive frames of one episode, night vs fixed offline: the flicker over time"""
    e = episodes(config)[1]
    f = load_frames(config, e)
    b, a = load_masks(config, e, "offline"), fixed(config, e, "offline", version)
    start = max(0, len(f) // 2 - n * step // 2)
    idx = range(start, min(len(f), start + n * step), step)
    top = np.hstack([label(on_white(f[i], b[i]), f"night #{i}") for i in idx])
    bottom = np.hstack([label(tinted(f[i], b[i], a[i]), f"fixed #{i}") for i in idx])
    return np.vstack([top, bottom])


def save(img, name, scale=0.6):
    OUT.mkdir(exist_ok=True)
    img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(OUT / name), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == "__main__":
    for c in sys.argv[1:]:
        save(grid(c), f"{c}_before_after.jpg")
        save(strip(c), f"{c}_strip.jpg", 0.5)
        print("figures", c)
