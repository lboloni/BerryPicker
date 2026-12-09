"""PLAN-ConsistentSegmentation step 8: flicker and area jump (DESIGN-ConsistentSegmentation.md),
before (the night) and after (fixed), offline and real time, on the first 10 episodes.
usage: python measure.py <config>...   appends to WORK/measures.yaml"""
import sys

import numpy as np
import yaml

from common import CONFIGS, WORK, episodes, load_frames, load_masks

STD, N = 6.0, 10


def flicker(frames, masks):
    static = frames.astype(np.float32).mean(-1).std(0) < STD
    p = masks.mean(0)
    touched = static & (p > 0.02)
    if touched.sum() < 50:
        return 0.0, 0.0          # no static pixel is in the mask: nothing can flicker
    area = (masks & static).sum((1, 2)).astype(float)
    return float(((p > 0.1) & (p < 0.9))[touched].mean()), float(np.median(np.abs(np.diff(area))) / max(area.mean(), 1))


def unexplained_flips(frames, masks, still=3.0):
    """the mask pixels that switch label between consecutive frames where the image did not
    change (|gray difference| < still), per mask pixel: independent of the static map"""
    g = frames.astype(np.float32).mean(-1)
    unchanged = np.abs(np.diff(g, axis=0)) < still
    flips = (masks[1:] != masks[:-1]) & unchanged
    return float(flips.sum() / max(masks.sum(), 1))


def fixed(config, e, kind, version="fixed"):
    return np.unpackbits(np.load(WORK / version / config / f"{e}_{kind}.npz")["masks"], axis=-1).astype(bool)


def iou(a, b):
    return float((a & b).sum() / max((a | b).sum(), 1))


def measure(config, version="fixed"):
    res = {}
    kinds = ["offline", "realtime"] if CONFIGS[config][2] else ["offline"]
    for kind in kinds:
        rows = {"before": [], "after": [], "iou": [], "flips_before": [], "flips_after": []}
        for e in episodes(config)[:N]:
            f = load_frames(config, e)
            b = load_masks(config, e, kind)[:len(f)]
            a = fixed(config, e, kind, version)[:len(f)]
            for k, m in (("before", b), ("after", a)):
                v = flicker(f, m)
                if v:
                    rows[k].append(v)
            rows["iou"].append(iou(a, b))
            rows["flips_before"].append(unexplained_flips(f, b))
            rows["flips_after"].append(unexplained_flips(f, a))
        res[kind] = {k: ([float(np.mean([x[0] for x in rows[k]])), float(np.mean([x[1] for x in rows[k]])), len(rows[k])]
                         if k in ("before", "after") else float(np.mean(rows[k]))) for k in rows}
    return res


if __name__ == "__main__":
    path = WORK / "measures.yaml"
    allm = yaml.safe_load(open(path)) if path.exists() else {}
    version = "fixed"
    for c in sys.argv[1:]:
        if c.startswith("--version="):
            version = c.split("=")[1]
            continue
        allm[f"{c} {version}"] = measure(c, version)
        print(c, version, allm[f"{c} {version}"], flush=True)
    yaml.safe_dump(allm, open(path, "w"))
