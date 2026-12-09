"""PLAN-SegmentedDatasets step S5 (PLAN-Norris-2026-12-09, W8): the automatic checks of the
derived packs (DESIGN-Datasets.md, "The checks before a dataset is used"), per configuration
and technique, each with its value and pass, mark or fail:
- the demonstrations and frames, against the original pack: fail if they differ;
- the share of the frame the mask covers: fail unless in [2 %, 60 %] in at least 98 % of the frames;
- the flicker of the mask (consistency/measure.py, on the first 10 episodes): mark above 0.10;
- white on white, the share of the masked pixels with all three channels above 240: mark at 10 %;
- extended: the share of frames with a filled-in margin and the mean filled-in area (reported);
- background: the mean absolute difference between the painted region and the same region of the
  original: fail unless at least 10 gray levels in at least 90 % of the frames.
Writes <out>/RESULTS-Datasets.md and <out>/checks.yaml (configuration -> technique -> status).

usage: python check_datasets.py <out_dir> [<config>...] [--episodes N]   (N: the first N only, as built)"""
import pathlib
import sys

import cv2
import numpy as np
import yaml

import build_datasets as bd

sys.path.insert(0, str(bd.HERE.parent / "consistency"))
from measure import flicker  # noqa: E402

FLICKER_EPISODES = 10


def video(path):
    cap, out = cv2.VideoCapture(str(path)), []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        out.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    return np.array(out)


def unpack(path, width):
    return np.unpackbits(np.load(path)["masks"], axis=-1).astype(bool)[..., :width]


def share_ok(shares):
    """the fraction of frames whose mask covers between 2 % and 60 % of the frame; shares:
    the share of each frame (masks.mean((1, 2)))"""
    return float(((shares >= 0.02) & (shares <= 0.60)).mean())


def white_share(frames, masks):
    """the share of the masked pixels with all three channels above 240"""
    return float((frames[masks] > 240).all(-1).mean()) if masks.any() else 0.0


def painted_ok(original, painted, masks):
    """the fraction of frames where the painted region (the dilated mask) differs from the
    original by at least 10 gray levels in the mean"""
    dilated = np.stack([cv2.dilate(m.astype(np.uint8), bd.DILATE) for m in masks]).astype(bool)
    diff = np.abs(original.astype(float) - painted.astype(float)).mean(-1)
    means = [diff[i][dilated[i]].mean() for i in range(len(masks)) if dilated[i].any()]
    return float((np.array(means) >= 10).mean()) if means else 0.0


def status(checks):
    """fail if any check fails, mark if any marks, else pass"""
    states = [state for _, _, state in checks]
    return "fail" if "fail" in states else "mark" if "mark" in states else "pass"


def check(config, count=None):
    """the checks of the four packs of a configuration: technique -> [(check, value, state)];
    count: only the first count episodes (those a smoke build wrote)"""
    pack, camera, _ = bd.CONFIGS[config]
    demos = bd.episodes(config)[:count]
    original_dir = bd.DEMOPACKS / pack
    rows = {technique: [] for technique in bd.TECHNIQUES}
    counts = {technique: [0, 0] for technique in bd.TECHNIQUES}
    shares, whites, flickers, painted, filled, area = [], [], [], [], [], []
    for k, demo in enumerate(demos):
        steps = bd.maxsteps(original_dir / demo)
        frames = bd.load_frames(config, demo)[:steps]
        masks = unpack(bd.DEMOPACKS / f"{pack}-segmented" / demo / f"masks_{camera}.npz", frames.shape[2])[:steps]
        shares.append(masks.mean((1, 2)))
        whites.append(white_share(frames, masks))
        if k < FLICKER_EPISODES:
            value = flicker(frames, masks)
            if value:
                flickers.append(value[0])
        for technique in bd.TECHNIQUES:
            path = bd.DEMOPACKS / f"{pack}-{technique}" / demo / f"video_{camera}.mp4"
            if path.exists() and bd.video_frames(path) == steps:
                counts[technique][0] += 1
                counts[technique][1] += steps
        background = bd.DEMOPACKS / f"{pack}-background" / demo / f"video_{camera}.mp4"
        if background.exists():
            painted.append(painted_ok(frames, video(background)[:steps], masks))
        synth_path = bd.DEMOPACKS / f"{pack}-extended" / demo / f"synth_{camera}.npz"
        if synth_path.exists():
            synth = unpack(synth_path, 2 * bd.PAD + bd.SIZE)
            filled.append(synth.any((1, 2)).mean())
            area.append(synth.mean((1, 2)).mean())
    expected = sum(bd.maxsteps(original_dir / demo) for demo in demos)
    share = share_ok(np.concatenate(shares))
    white = float(np.mean(whites))
    flick = float(np.mean(flickers)) if flickers else 0.0
    for technique in bd.TECHNIQUES:
        found = counts[technique]
        rows[technique] = [
            ("demonstrations and frames", f"{found[0]}/{len(demos)}, {found[1]}/{expected}",
             "pass" if found == [len(demos), expected] else "fail"),
            ("frames with a mask share in [2 %, 60 %]", round(share, 4), "pass" if share >= 0.98 else "fail"),
            ("flicker", round(flick, 3), "mark" if flick > 0.10 else "pass"),
            ("white on white", round(white, 4), "mark" if white >= 0.10 else "pass")]
    if filled:
        rows["extended"] += [("frames with a filled-in margin", round(float(np.mean(filled)), 4), "pass"),
                             ("mean filled-in area", round(float(np.mean(area)), 4), "pass")]
    value = float(np.mean(painted)) if painted else 0.0
    rows["background"].append(("frames with the robot painted out (>= 10 gray levels)", round(value, 4),
                               "pass" if value >= 0.90 else "fail"))
    return rows


def report(results):
    """RESULTS-Datasets.md and checks.yaml from {config: {technique: rows}}"""
    lines = ["# RESULTS-Datasets: the automatic checks of the derived packs", "",
             "Written by `robot_segmentation/datasets/check_datasets.py` (PLAN-SegmentedDatasets.md, step S5).", ""]
    checks = {}
    for config, techniques in results.items():
        checks[config] = {}
        lines += [f"## {config}", "", "| Technique | Check | Value | State |", "|---|---|---|---|"]
        for technique, rows in techniques.items():
            checks[config][technique] = status(rows)
            lines += [f"| {technique} | {name} | {value} | {state} |" for name, value, state in rows]
            lines.append(f"| **{technique}** | **status** | | **{checks[config][technique]}** |")
        lines.append("")
    return "\n".join(lines), checks


if __name__ == "__main__":
    args = sys.argv[1:]
    count = None
    if "--episodes" in args:
        i = args.index("--episodes")
        count = int(args[i + 1])
        args = args[:i] + args[i + 2:]
    out = pathlib.Path(args[0])
    out.mkdir(parents=True, exist_ok=True)
    configs = args[1:] or list(bd.CONFIGS)
    text, checks = report({config: check(config, count) for config in configs})
    (out / "RESULTS-Datasets.md").write_text(text)
    yaml.safe_dump(checks, open(out / "checks.yaml", "w"), sort_keys=False)
    print(yaml.safe_dump(checks, sort_keys=False))
