"""PLAN-ExtendedSegmentedImage step 3: fit the camera (and, for the robots with their own
calibration, a per-joint offset) so that the rendered silhouette at the labelled joint angles
matches the fixed masks: a random search, then Nelder-Mead from the best starts.

usage: python fit_camera.py <config> [n_random]   writes WORK/extension/<config>/camera.yaml"""
import sys
import time

import numpy as np
import yaml
from scipy.optimize import minimize

from robots import Robot, labels
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "consistency"))
from common import WORK, episodes, split  # noqa: E402

ASPECTS = [1.0, 4 / 3, 16 / 9]


def fixed_masks(config, episode):
    return np.unpackbits(np.load(WORK / "fixed" / config / f"{episode}_offline.npz")["masks"], axis=-1).astype(bool)


def frames_for(config, eps, n, seed):
    """n (label, mask) pairs from the episodes, spread over them"""
    import cv2
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n):
        e = eps[k % len(eps)]
        lab, m = labels(config, e), fixed_masks(config, e)
        i = int(rng.integers(0, min(len(lab), len(m))))
        out.append((lab[i], m[i]))
    return out


class Fit:
    def __init__(self, config, data, size, mapping=None):
        self.robot, self.data, self.size = Robot(config, mapping), data, size
        self.targets = [np.asarray(__import__("cv2").resize(m.astype(np.uint8), (size, size),
                                                            interpolation=0)).astype(bool) for _, m in data]
        self.nj = len(self.robot.jids)
        self.cal = self.robot.r["calibrate"]
        # offset_limit_deg (optional): the fitted offsets are clipped to it, with a penalty on
        # their size, so that they cannot absorb a wrong mapping; without it, free (as before)
        self.lim = np.radians(self.robot.r["offset_limit_deg"]) if "offset_limit_deg" in self.robot.r else None

    def iou(self, p, aspect, per_frame=False):
        self.robot.set_camera(p)
        off = np.array(p[8:8 + self.nj]) if self.cal else None
        if off is not None and self.lim is not None:
            off = np.clip(off, -self.lim, self.lim)
        ious = []
        for (lab, _), t in zip(self.data, self.targets):
            self.robot.set_pose(self.robot.angles(lab, off))
            s = self.robot.silhouette(self.size, aspect)
            ious.append((s & t).sum() / max((s | t).sum(), 1))
        if per_frame:
            return ious
        pen = 0.05 * np.mean((off / self.lim) ** 2) if off is not None and self.lim is not None else 0
        return float(np.mean(ious)) - pen


def sample(rng, center, scale, nj, cal, lim=None):
    p = [*(center + rng.normal(0, 0.15 * scale, 3)), rng.uniform(0, 360), rng.uniform(-20, 80),
         rng.uniform(1.0, 5.0) * scale, rng.uniform(-30, 30), rng.uniform(25, 85)]
    if cal:
        p += list(rng.uniform(-np.pi / 2, np.pi / 2, nj) if lim is None else rng.uniform(-lim, lim, nj))
    return np.array(p)


def fit(config, n_random=2000, seed=0, mapping=None, name="camera.yaml"):
    t0 = time.time()
    s = split(config)
    train = (s["train"] + s["val"]) if s else episodes(config)[: len(episodes(config)) * 2 // 3]
    test = s["test"] if s else episodes(config)[len(episodes(config)) * 2 // 3:]
    coarse = Fit(config, frames_for(config, train, 8, seed), 64, mapping)
    qs = [coarse.robot.angles(lab) for lab, _ in coarse.data]
    center, scale = coarse.robot.center(qs)
    scale = max(scale, 0.3)
    rng = np.random.default_rng(seed)
    cands = []
    for k in range(n_random):
        aspects = [coarse.robot.r["aspect"]] if "aspect" in coarse.robot.r else ASPECTS   # recorded, else fitted
        p, a = sample(rng, center, scale, coarse.nj, coarse.cal, coarse.lim), aspects[k % len(aspects)]
        cands.append((coarse.iou(p, a), k, p, a))
    cands.sort(key=lambda c: -c[0])
    print(config, f"random search: best {cands[0][0]:.3f} ({time.time() - t0:.0f} s)", flush=True)
    fine = Fit(config, frames_for(config, train, 16, seed + 1), 96, mapping)
    best = None
    for score, _, p, a in cands[:4]:
        res = minimize(lambda x: -fine.iou(x, a), p, method="Nelder-Mead",
                       options={"maxfev": 600, "xatol": 1e-3, "fatol": 1e-4, "adaptive": True})
        if best is None or -res.fun > best[0]:
            best = (-res.fun, res.x, a)
        print(config, f"  start {score:.3f} -> {-res.fun:.3f}", flush=True)
    held = Fit(config, frames_for(config, test, 32, seed + 2), 128, mapping)
    held_iou = held.iou(best[1], best[2])
    out = WORK / "extension" / config
    out.mkdir(parents=True, exist_ok=True)
    offsets = best[1][8:] if fine.lim is None else np.clip(best[1][8:], -fine.lim, fine.lim)
    result = {"camera": [float(x) for x in best[1][:8]], "offsets": [float(x) for x in offsets],
              "aspect": float(best[2]), "train_iou": float(best[0]), "heldout_iou": float(held_iou),
              "seconds": round(time.time() - t0)}
    yaml.safe_dump(result, open(out / name, "w"))
    print(config, result, flush=True)
    return result


if __name__ == "__main__":
    fit(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 2000)
