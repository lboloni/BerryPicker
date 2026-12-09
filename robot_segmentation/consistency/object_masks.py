"""PLAN-ConsistentSegmentation step 4: the masks of the objects that are never the robot
(rules.yaml: objects), by SAM 3.1 with a text prompt, for every frame of every episode.
usage: python object_masks.py <config> <shard> <shards>   (one process per GPU)"""
import sys

import numpy as np
import yaml

from common import BERRYPICKER_SRC, CONFIGS, HERE, MODELS, WORK, episodes, load_frames, save_masks

sys.path.insert(0, str(BERRYPICKER_SRC / "_experimental"))
from _2026_11_robot_segmentation.teachers import SAM3DirectSegmenter  # noqa: E402

config, shard, shards = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
prompts = yaml.safe_load(open(HERE / "rules.yaml"))[config]["objects"]
out = WORK / "objects" / config
out.mkdir(parents=True, exist_ok=True)
segmenters = [SAM3DirectSegmenter(str(MODELS / "sam3.1_multiplex.pt"), prompt=p, conf=0.25, imgsz=644)
              for p in prompts]
for episode in episodes(config)[shard::shards]:
    if (out / f"{episode}.npz").exists():
        continue
    frames = load_frames(config, episode)
    masks = np.zeros(frames.shape[:3], bool)
    for s in segmenters:
        masks |= np.stack([np.asarray(s.segment(f)) > 0 for f in frames])
    save_masks(out / f"{episode}.npz", masks)
    print(config, episode, f"object share {masks.mean():.4f}", flush=True)
