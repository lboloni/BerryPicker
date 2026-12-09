"""PLAN-ConsistentSegmentation steps 1-5: make the masks of the night consistent
(rules.yaml). Offline: per episode. Real time: per frame, with a static map fixed in
advance (per camera from the sp_training episodes, or from the first 30 frames of the
episode where the camera or scene changes per episode).

usage: python fix_segmentation.py <config>...   writes WORK/fixed/<config>/<episode>_{offline,realtime}.npz
"""
import sys

import cv2
import numpy as np
import yaml

from common import CONFIGS, HERE, MODELS, WORK, episodes, load_frames, load_masks, save_masks, split

STATIC_STD = 6.0      # gray levels: below this temporal std a pixel is static
CORE = 0.8            # a pixel in the mask in > 80 % of the frames of the episode is the core of the robot
RULES = yaml.safe_load(open(HERE / "rules.yaml"))


def exclusion(config, shape):
    r, (h, w) = RULES[config], shape
    ex = np.zeros((h, w), np.uint8)
    for poly in r.get("exclude", []):
        cv2.fillPoly(ex, [np.round(np.array(poly) * [w, h]).astype(np.int32)], 1)
    if r.get("exclude_pcb"):
        pcb = np.load(MODELS / "al5d_dev2/models/sam3_direct_dev2/pcb_mask.npz")["pcb_mask"]
        ex |= cv2.resize((pcb > 0).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    return ex.astype(bool)


BASE = 0.7            # the dataset-wide base: in the mask in > 70 % of all the frames
MIN_AREA = 0.005      # components smaller than 0.5 % of the image are stray blobs


def static_std(config):
    return RULES[config].get("static_std", STATIC_STD)


def static_pixels(frames, config=None):
    return frames.astype(np.float32).mean(-1).std(0) < (static_std(config) if config else STATIC_STD)


def static_label(config, masks, static):
    """the one label of each static pixel: its majority in the masks, or never the robot"""
    if not RULES[config]["static_include"]:
        return np.zeros(static.shape, bool)
    return masks.mean(0) > 0.5


BG_MATCH = 12.0       # gray levels: a static pixel is only forced where the frame still shows the background


def apply_static(masks, static, label, frames=None, background=None):
    """the static pixels get their one label; with a background (the real time), only where the
    frame still looks like it, so that an arm entering a usually static region is kept"""
    out = masks.copy()
    if background is None:
        out[:, static] = label[static]
        return out
    gray = frames.astype(np.float32).mean(-1)
    for t in range(len(out)):
        now = static & (np.abs(gray[t] - background) < BG_MATCH)
        out[t][now] = label[now]
    return out


def keep_components(config, mask, core):
    """the connected components that are the robot (rules: keep)"""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return mask
    rule = RULES[config].get("keep", "large")
    h, w = mask.shape
    keep = np.zeros(n, bool)
    if rule == "edge_left":
        keep[np.unique(lab[:, :2])] = True
    elif rule == "edge_top":
        keep[np.unique(lab[:2, :])] = True
    else:   # large: every component of at least MIN_AREA, the largest, and those on the core
        keep[stats[:, cv2.CC_STAT_AREA] >= MIN_AREA * h * w] = True
        keep[1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])] = True
        keep[np.unique(lab[core & mask])] = True
    keep[0] = False
    if not keep[1:].any():            # nothing reaches the edge: keep the largest
        keep[1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])] = True
    return keep[lab]


def fix(config, frames, masks, objects=None, static=None, label=None, background=None):
    """the fixed masks of one episode; static/label/background given: the real-time map, else per episode"""
    m = masks & ~exclusion(config, masks.shape[1:])
    if objects is not None:
        m &= ~np.stack([cv2.dilate(o.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0 for o in objects])
    if static is None:
        static = static_pixels(frames, config)
        label = static_label(config, m, static)
    m = apply_static(m, static, label, frames, background)
    # the core: from the episode offline; in real time the fixed label (no look at later frames)
    core = (m.mean(0) > CORE) if background is None else label
    m = np.stack([keep_components(config, x, core) for x in m])
    return apply_static(m, static, label, frames, background)


def fix_causal(config, frames, masks, warmup=30):
    """the real-time fix where the camera or scene changes per episode: the static map of
    frame t from the frames up to t (the first warmup frames use frames 0..warmup-1)"""
    gray = frames.astype(np.float32).mean(-1)
    s1, s2 = np.cumsum(gray, 0), np.cumsum(gray ** 2, 0)
    m = masks & ~exclusion(config, masks.shape[1:])
    seen = np.cumsum(m, 0)
    out = []
    for t in range(len(m)):
        k = max(t, warmup - 1)
        n = k + 1
        std = np.sqrt(np.maximum(s2[k] / n - (s1[k] / n) ** 2, 0))
        static = (std < static_std(config)) & (np.abs(gray[t] - s1[k] / n) < BG_MATCH)
        label = (seen[k] / n > 0.5) if RULES[config]["static_include"] else np.zeros(static.shape, bool)
        x = m[t].copy()
        x[static] = label[static]
        x = keep_components(config, x, seen[k] / n > CORE)
        x[static] = label[static]
        out.append(x)
    return np.stack(out)


def realtime_map(config, offline_fixed_by_episode, frames_by_episode):
    """the fixed static map of the real-time pipeline, from the sp_training episodes"""
    static = np.mean([static_pixels(f, config) for f in frames_by_episode], 0) > 0.5
    label = np.mean([m.mean(0) for m in offline_fixed_by_episode], 0) > 0.5
    if not RULES[config]["static_include"]:
        label[:] = False
    background = np.mean([f.astype(np.float32).mean(-1).mean(0) for f in frames_by_episode], 0)
    return static, label, background


def run(config):
    out = WORK / "fixed" / config
    out.mkdir(parents=True, exist_ok=True)
    target = CONFIGS[config][2]
    eps = episodes(config)
    objects_dir = WORK / "objects" / config
    fixed_offline = {}
    for e in eps:
        frames = load_frames(config, e)
        masks = load_masks(config, e, "offline")[:len(frames)]
        objects = None
        if RULES[config]["objects"]:
            objects = np.unpackbits(np.load(objects_dir / f"{e}.npz")["masks"], axis=-1).astype(bool)[:len(frames)]
        fixed_offline[e] = fix(config, frames, masks, objects)
        save_masks(out / f"{e}_offline.npz", fixed_offline[e])
    if RULES[config]["static_include"] and not RULES[config]["static_per_episode"]:
        # the second pass: the base over all episodes (in the mask in > 70 % of all frames),
        # added wherever the frame shows it as in the median image of its episode
        base = np.mean([m.mean(0) for m in fixed_offline.values()], 0) > BASE
        np.savez_compressed(out / "base_map.npz", base=base)
        for e in eps:
            frames = load_frames(config, e)
            gray = frames.astype(np.float32).mean(-1)
            visible = np.abs(gray - np.median(gray, 0)) < BG_MATCH
            fixed_offline[e] = fixed_offline[e] | (base & visible)
            save_masks(out / f"{e}_offline.npz", fixed_offline[e])
    print(config, "offline fixed", len(eps), "episodes", flush=True)
    if not target:
        return
    s = split(config)
    train = (s["train"] + s["val"]) if s else eps[: len(eps) // 2]
    if not RULES[config]["static_per_episode"]:
        static, label, background = realtime_map(config, [fixed_offline[e] for e in train],
                                                 [load_frames(config, e) for e in train])
        np.savez_compressed(out / "realtime_static_map.npz", static=static, label=label, background=background)
    for e in eps:
        frames = load_frames(config, e)
        masks = load_masks(config, e, "realtime")[:len(frames)]
        if RULES[config]["static_per_episode"]:
            save_masks(out / f"{e}_realtime.npz", fix_causal(config, frames, masks))
        else:
            save_masks(out / f"{e}_realtime.npz", fix(config, frames, masks, None, static, label, background))
    print(config, "real time fixed (night student)", flush=True)


if __name__ == "__main__":
    for c in sys.argv[1:]:
        run(c)
