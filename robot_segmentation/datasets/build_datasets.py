"""PLAN-SegmentedDatasets step S1 (PLAN-Norris-2026-12-09, W8): the derived datasets of
DESIGN-Datasets.md, as new BerryPicker packs <pack>-<technique> next to the original pack:
- segmented (D1): the original pixels where the fixed offline mask is true, white elsewhere,
  at the original resolution;
- extended (D2): the segmented frame resized to 256 x 256 (area) in the middle of a white
  512 x 512 canvas, the margin rendered from the frame's joint labels where the configuration
  has a fitted camera (extension/extend.py), marked in synth_<camera>.npz; otherwise white;
- exthidden (D2h): the same canvas with the whole margin white;
- background (D3): the original frame, with the mask dilated by 5 pixels replaced by the
  median background of the demonstration (transfer_data.median_background).

Each pack has the demonstrations, the yaml files (byte-identical copies) and the camera name
of the original; only the configuration's camera is written. The frames are written as the
jpg files Demonstration expects, then turned into video by Demonstration's own conversion.
Resumable: a demonstration whose video has the right number of frames is skipped.

usage: python build_datasets.py <config> <technique>... [--episodes N]   (N: the first N only)"""
import json
import os
import pathlib
import shutil
import subprocess
import sys

import cv2
import numpy as np
import torch
import yaml

os.environ.setdefault("MUJOCO_GL", "egl")
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "consistency"))
sys.path.insert(0, str(HERE.parent / "extension"))
from common import BERRYPICKER_SRC, CONFIGS, DEMOPACKS, WORK, episodes, load_frames, save_masks, white  # noqa: E402
from extend import PAD, SIZE, blank  # noqa: E402
sys.path.insert(0, str(BERRYPICKER_SRC))
from demonstration.demonstration import Demonstration  # noqa: E402
from visual_proprioception.transfer.transfer_data import median_background  # noqa: E402

TECHNIQUES = ["segmented", "extended", "exthidden", "background"]
YAMLS = ["_action.yaml", "_annotation.yaml", "_metadata.yaml"]
DILATE = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))   # 5 pixels


# -- the frames ------------------------------------------------------------------------

def small(segmented):
    """the segmented frame resized to SIZE x SIZE (area interpolation)"""
    return cv2.resize(segmented, (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def exthidden(segmented):
    """D2h: the resized segmented frames in the middle of white canvases"""
    full = np.ones((SIZE, SIZE), bool)
    return np.stack([blank(small(f), full)[0] for f in segmented])


def extended(segmented, labels, extender):
    """D2: the canvases with the margin rendered from the labels, and the marks of the
    filled-in pixels; without an extender (no fitted camera), the white margin"""
    if extender is None:
        canvases = exthidden(segmented)
        return canvases, np.zeros(canvases.shape[:3], bool)
    full = np.ones((SIZE, SIZE), bool)
    out = [extender.extend(small(f), full, label) for f, label in zip(segmented, labels)]
    return np.stack([c for c, _ in out]), np.stack([s for _, s in out])


def background(frames, masks):
    """D3: the dilated mask replaced by the median background of the demonstration"""
    median = median_background(torch.from_numpy(frames).permute(0, 3, 1, 2)).permute(1, 2, 0).numpy()
    dilated = np.stack([cv2.dilate(m.astype(np.uint8), DILATE) for m in masks]).astype(bool)
    return np.where(dilated[..., None], median[None], frames)


def compute(technique, frames, masks, labels=None, extender=None):
    """the frames of a technique, and the synth marks (extended only, else None)"""
    if technique == "background":
        return background(frames, masks), None
    segmented = white(frames, masks)
    if technique == "segmented":
        return segmented, None
    if technique == "exthidden":
        return exthidden(segmented), None
    return extended(segmented, labels, extender)


# -- the packs -------------------------------------------------------------------------

class PackExp:
    """what Demonstration needs of a demonstration exp/run: the directory and the cameras
    (as _2026_12_07_lerobot_import/to_video.py)"""

    def __init__(self, pack_dir):
        self.pack_dir = pathlib.Path(pack_dir)
        self.values = {"cameras": yaml.safe_load(open(self.pack_dir / f"{self.pack_dir.name}.yaml"))["cameras"]}

    def data_dir(self):
        return self.pack_dir

    def __getitem__(self, key):
        return self.values[key]


def commit():
    return subprocess.run(["git", "-C", str(HERE), "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True).stdout.strip()


def write_pack_yaml(src, dst, technique, camera, size):
    """the original <pack>.yaml with the new name, only the camera of the configuration
    (with the size of the new frames, the fps of the original) and a comment header"""
    meta = yaml.safe_load(open(src / f"{src.name}.yaml"))
    meta["name"] = dst.name
    cameras = meta["cameras"]                  # a pack may give one entry "all" (as Demonstration reads it)
    meta["cameras"] = {camera: dict(cameras.get(camera, cameras.get("all")), width=size[1], height=size[0])}
    head = (f"# The {technique} frames (DESIGN-Datasets.md) of the pack {src.name}, camera {camera},\n"
            f"# written by robot_segmentation/datasets/build_datasets.py at BerryPicker {commit()}.\n")
    (dst / f"{dst.name}.yaml").write_text(head + yaml.safe_dump(meta, sort_keys=False))


def video_frames(path):
    cap = cv2.VideoCapture(str(path))
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return count


def maxsteps(demo_dir):
    return yaml.safe_load(open(demo_dir / "_metadata.yaml"))["maxsteps"]


def finished(dst, demo, camera):
    path = dst / demo / f"video_{camera}.mp4"
    return path.exists() and video_frames(path) == maxsteps(dst / demo)


def video_metadata(demo_dir):
    """the copied _metadata.yaml of an original stored as images (panda, g1) would make Demonstration
    read jpg files that are not there: the derived demonstration is stored as video"""
    path = demo_dir / "_metadata.yaml"
    meta = yaml.safe_load(open(path))
    if meta.get("stored_as_images") or not meta.get("stored_as_video"):
        meta.update(stored_as_images=False, stored_as_video=True)
        path.write_text(yaml.safe_dump(meta, sort_keys=False))


def write_demo(src, dst, demo, camera, images, masks, synth=None):
    """copies the yaml files, writes the frames as jpg files, turns them into the video
    with Demonstration's own conversion, and saves the masks (and synth)"""
    (dst / demo).mkdir(parents=True, exist_ok=True)
    for name in YAMLS:
        shutil.copy2(src / demo / name, dst / demo / name)
    (dst / demo / f"video_{camera}.mp4").unlink(missing_ok=True)
    for i, image in enumerate(images):
        cv2.imwrite(str(dst / demo / f"{i:05d}_{camera}.jpg"), cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 100])
    Demonstration(PackExp(dst), demo)._move_to_video_per_camera(camera, delete_img_files=True)
    video_metadata(dst / demo)
    save_masks(dst / demo / f"masks_{camera}.npz", masks)
    if synth is not None:
        save_masks(dst / demo / f"synth_{camera}.npz", synth)


def build_pack(src, dst, camera, technique, demos, load, extender=None):
    """the pack dst of a technique from the pack src; load(demo) gives the frames, the
    masks and the labels of a demonstration. Returns the summary of BUILD.json."""
    dst.mkdir(parents=True, exist_ok=True)
    frames_total, filled = 0, []
    for demo in demos:
        if finished(dst, demo, camera):
            frames_total += maxsteps(dst / demo)
            continue
        n = maxsteps(src / demo)
        frames, masks, labels = load(demo)
        frames, masks = frames[:n], masks[:n]
        if len(frames) != n or len(masks) != n:
            raise ValueError(f"{src.name} {demo}: {len(frames)} frames, {len(masks)} masks, {n} steps")
        images, synth = compute(technique, frames, masks, labels, extender)
        if not (dst / f"{dst.name}.yaml").exists():
            write_pack_yaml(src, dst, technique, camera, images.shape[1:3])
        write_demo(src, dst, demo, camera, images, masks, synth)
        frames_total += n
        if synth is not None:
            filled.append(synth.any((1, 2)))
    return {"frames": frames_total, "demonstrations": len(demos),
            "filled_margin": float(np.concatenate(filled).mean()) if filled else None}


def build(config, technique, count=None):
    from extend import Extender, fixed_masks
    from robots import labels
    pack, camera, _ = CONFIGS[config]
    src, dst = DEMOPACKS / pack, DEMOPACKS / f"{pack}-{technique}"
    camera_file = WORK / "extension" / config / "camera.yaml"
    use_labels = technique == "extended" and camera_file.exists()
    extender = Extender(config) if use_labels else None
    demos = episodes(config)[:count]

    def load(demo):
        return load_frames(config, demo), fixed_masks(config, demo), labels(config, demo) if use_labels else None
    info = build_pack(src, dst, camera, technique, demos, load, extender)
    info.update({"config": config, "technique": technique, "commit": commit(),
                 "masks": str(WORK / "fixed" / config), "camera_file": str(camera_file) if use_labels else None})
    (dst / "BUILD.json").write_text(json.dumps(info, indent=1))
    print(config, technique, info, flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    count = None
    if "--episodes" in args:
        i = args.index("--episodes")
        count = int(args[i + 1])
        args = args[:i] + args[i + 2:]
    for technique in args[1:]:
        build(args[0], technique, count)
