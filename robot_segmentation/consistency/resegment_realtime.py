"""PLAN-ConsistentSegmentation step 6 (end): the real-time masks of the retrained student plus the
real-time post-processing (exclusions, components, the fixed or causal static map), and the time
per frame of the whole pipeline. Writes WORK/retrained/<config>/<episode>_{realtime,offline}.npz
(offline: a link to the fixed offline masks, for the measures).
usage: python resegment_realtime.py <config>"""
import json
import os
import sys
import time

import numpy as np

from common import BERRYPICKER_SRC, WORK, episodes, load_frames, save_masks
from fix_segmentation import RULES, fix, fix_causal

sys.path.insert(0, str(BERRYPICKER_SRC / "_experimental"))
from _2026_11_robot_segmentation.models import load_segmenter  # noqa: E402

config = sys.argv[1]
cam = __import__("common").CONFIGS[config][1]
seg = load_segmenter(str(WORK / "students" / config / "models" / f"yolo26_semantic_sam3_{cam}" / "best"))
out = WORK / "retrained" / config
out.mkdir(parents=True, exist_ok=True)
smap = None
if not RULES[config]["static_per_episode"]:
    z = np.load(WORK / "fixed" / config / "realtime_static_map.npz")
    smap = (z["static"], z["label"], z["background"])
times = []
for e in episodes(config):
    frames = load_frames(config, e)
    t0 = time.time()
    masks = np.stack([np.asarray(seg.segment(f)) > 0 for f in frames])
    fixed = fix(config, frames, masks, None, *smap) if smap else fix_causal(config, frames, masks)
    times.append((time.time() - t0) / len(frames))
    save_masks(out / f"{e}_realtime.npz", fixed)
    link = out / f"{e}_offline.npz"
    if not link.exists():
        os.symlink(WORK / "fixed" / config / f"{e}_offline.npz", link)
summary = {"ms_per_frame": round(1000 * float(np.median(times)), 1)}
(out / "timing.json").write_text(json.dumps(summary) + "\n")
print(config, summary, flush=True)
