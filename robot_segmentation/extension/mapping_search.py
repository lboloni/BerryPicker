"""Find the joint mapping (label -> model joint) of a robot by testing discrete hypotheses: the
sign of each joint, a fixed zero offset of the Koch's wrist roll, which arm of the ALOHA the
camera shows. Each hypothesis gets the same short camera fit without joint offsets; the
silhouette IoU ranks them. See MAPPING-Fixes.md.

usage: python mapping_search.py <config> [n_random] [processes]   writes WORK/extension/<config>/mapping_search.yaml"""
import itertools
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import yaml
from scipy.optimize import minimize

import fit_camera as fc
from robots import ROBOTS
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "consistency"))
from common import WORK, episodes, split  # noqa: E402

ALOHA_JOINTS = ["waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate"]


def hypotheses(config):
    """the mappings to test, as dicts of ROBOTS entries; the first is the v1 mapping"""
    out = []
    if config == "koch-laptop":   # signs of pan, lift, elbow, wrist flex, wrist roll; wrist roll zero 0 or 180
        for s in itertools.product([1, -1], repeat=5):
            for roll0 in [0, 180]:
                out.append(dict(signs=[*s, 1], zero_deg=[0, 0, 0, 0, roll0, 0]))
    elif config == "aloha-high":  # which arm; signs of waist .. wrist angle (wrist rotate barely shows)
        for side in ["left", "right"]:
            for s in itertools.product([1, -1], repeat=5):
                out.append(dict(joints={f"{side}_{j}": j for j in ALOHA_JOINTS}, signs=[*s, 1]))
    return [{**h, "calibrate": False} for h in out]


def score(args):
    """the short camera fit of one hypothesis: train IoU, held-out IoU"""
    config, k, mapping, n_random = args
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(k % 2)   # GPUs 0 and 1 only
    s = split(config)
    train = (s["train"] + s["val"]) if s else episodes(config)[: len(episodes(config)) * 2 // 3]
    test = s["test"] if s else episodes(config)[len(episodes(config)) * 2 // 3:]
    coarse = fc.Fit(config, fc.frames_for(config, train, 8, 0), 64, mapping)
    center, scale = coarse.robot.center([coarse.robot.angles(lab) for lab, _ in coarse.data])
    scale = max(scale, 0.3)
    rng = np.random.default_rng(0)
    cands = []
    for i in range(n_random):
        aspects = [coarse.robot.r["aspect"]] if "aspect" in coarse.robot.r else fc.ASPECTS
        p, a = fc.sample(rng, center, scale, coarse.nj, False), aspects[i % len(aspects)]
        cands.append((coarse.iou(p, a), p, a))
    cands.sort(key=lambda c: -c[0])
    fine = fc.Fit(config, fc.frames_for(config, train, 16, 1), 64, mapping)
    best = None
    for _, p, a in cands[:3]:
        res = minimize(lambda x: -fine.iou(x, a), p, method="Nelder-Mead",
                       options={"maxfev": 300, "xatol": 1e-3, "fatol": 1e-4, "adaptive": True})
        if best is None or -res.fun > best[0]:
            best = (-res.fun, res.x, a)
    held = fc.Fit(config, fc.frames_for(config, test, 32, 2), 96, mapping).iou(best[1], best[2])
    return k, float(best[0]), float(held)


def search(config, n_random=800, processes=32):
    t0 = time.time()
    hs = hypotheses(config)
    with Pool(processes) as pool:
        res = pool.map(score, [(config, k, h, n_random) for k, h in enumerate(hs)], chunksize=1)
    rows = sorted(({"train_iou": tr, "heldout_iou": he, "mapping": {k: v for k, v in hs[i].items() if k != "calibrate"},
                    "v1": i == 0} for i, tr, he in res),
                  key=lambda r: -r["heldout_iou"])
    out = WORK / "extension" / config / "mapping_search.yaml"
    yaml.safe_dump({"seconds": round(time.time() - t0), "n_random": n_random, "results": rows}, open(out, "w"),
                   sort_keys=False)
    for r in rows[:8]:
        print(config, f"train {r['train_iou']:.3f} held-out {r['heldout_iou']:.3f}", r["mapping"].get("signs"),
              r["mapping"].get("zero_deg", ""), list(r["mapping"].get("joints", {}))[:1], "(v1)" if r["v1"] else "")
    v1 = next(r for r in rows if r["v1"])
    print(config, f"v1 mapping: train {v1['train_iou']:.3f} held-out {v1['heldout_iou']:.3f}, rank "
          f"{rows.index(v1) + 1} of {len(rows)} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    search(sys.argv[1], *(int(x) for x in sys.argv[2:]))
