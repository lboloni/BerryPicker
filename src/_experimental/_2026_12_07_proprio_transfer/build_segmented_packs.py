"""Build the segmented packs of PLAN-Norris.md, B5.

For every pack with a configuration in segmentation_choice.yaml, writes
``<demopacks_path>/ProprioTransfer/<pack>-seg`` with:
- the same demonstrations, with their _action.yaml and _annotation.yaml;
- per configuration, the white-background video ``video_<camera>_offline.mp4``
  from the offline segmenter, and, for a target, ``video_<camera>_realtime.mp4``
  from the real-time segmenter. In a datasets run they are the cameras
  ``<camera>_offline`` and ``<camera>_realtime`` of the pack ``<pack>-seg``;
- the masks, ``masks_<camera>_<kind>.npz``;
- the pack yaml with a ``segmentation`` entry.

    python build_segmented_packs.py [configuration ...]

Configurations of the same pack must be built in the same call.
"""

import pathlib
import shutil
import sys

import cv2
import numpy as np
import yaml

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1]))

from contact_sheet import demopacks_path, load_actions  # noqa: E402
from segmentation_study import _settings, config, sam3_checkpoint, student_dir, white_background  # noqa: E402

CHOICE = yaml.safe_load(open(HERE / "segmentation_choice.yaml"))
EMPTY = 0.002  # a mask with less foreground than this is empty (as mask_quality)


def own_student_dir(name):
    """The YOLO26 student trained on SAM 3.1 labels of one configuration (B4)"""
    camera = config(name)[2]
    root = pathlib.Path(_settings()["segmentation_models_path"]).expanduser()
    return root / name / "models" / f"yolo26_semantic_sam3_{camera}" / "best"


def make_segmenter(spec, name):
    from _2026_11_robot_segmentation.models import load_segmenter
    from _2026_11_robot_segmentation.teachers import SAM3DirectSegmenter
    if spec == "sam3":
        return SAM3DirectSegmenter(sam3_checkpoint(), prompt=config(name)[4], conf=0.25, imgsz=644)
    if spec == "yolo_al5d":
        return load_segmenter(student_dir("yolo"))
    if spec == "yolo_own":
        return load_segmenter(own_student_dir(name))
    raise ValueError(f"unknown segmenter {spec}")


def segment_frames(segmenter, frames, fill_empty):
    """The masks of the frames of one demonstration; with fill_empty, an empty
    mask is replaced by the last non-empty one"""
    if hasattr(segmenter, "reset_state"):
        segmenter.reset_state()
    masks, last = [], None
    for frame in frames:
        mask = (np.asarray(segmenter.segment(frame)) > 0).astype(np.uint8)
        if fill_empty and mask.mean() < EMPTY and last is not None:
            mask = last
        elif mask.mean() >= EMPTY:
            last = mask
        masks.append(mask)
    return np.stack(masks)


def demo_frames(demo, camera, count):
    """All the frames of one camera of a demonstration (jpg or video), RGB"""
    jpg = demo / f"00000_{camera}.jpg"
    if jpg.exists():
        return [cv2.cvtColor(cv2.imread(str(demo / f"{i:05d}_{camera}.jpg")), cv2.COLOR_BGR2RGB)
                for i in range(count)]
    cap, frames = cv2.VideoCapture(str(demo / f"video_{camera}.mp4")), []
    for _ in range(count):
        ok, frame = cap.read()
        if not ok:
            raise IOError(f"{demo}/video_{camera}.mp4 ends at frame {len(frames)}")
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames


def write_video(path, frames, fps):
    height, width = frames[0].shape[:2]
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not out.isOpened():
        raise RuntimeError(f"could not open the video writer for {path}")
    for frame in frames:
        out.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    out.release()


def build_pack(pack, names, root=None, max_demos=None, out_root=None, log=print):
    """The segmented pack of one pack, for its configurations ``names``; written
    next to it, or into out_root (for a smoke test)"""
    root = root or demopacks_path() / "ProprioTransfer"
    source, target = root / pack, pathlib.Path(out_root or root) / f"{pack}-seg"
    description = yaml.safe_load(open(source / f"{pack}.yaml"))
    cameras = description["cameras"]
    params = {name: cameras.get(config(name)[2], cameras.get("all")) for name in names}
    kinds = {name: ["offline"] + (["realtime"] if name in CHOICE["targets"] else []) for name in names}
    segmenters = {(name, kind): make_segmenter(CHOICE["configs"][name][kind], name)
                  for name in names for kind in kinds[name]}
    demos = sorted(d for d in source.iterdir() if d.is_dir())[:max_demos]
    for demo in demos:
        out = target / demo.name
        out.mkdir(parents=True, exist_ok=True)
        for file in ["_action.yaml", "_annotation.yaml"]:
            shutil.copy2(demo / file, out / file)
        count = len(load_actions(demo))
        new_cameras = []
        for name in names:
            camera = config(name)[2]
            frames = demo_frames(demo, camera, count)
            for kind in kinds[name]:
                spec = CHOICE["configs"][name][kind]
                masks = segment_frames(segmenters[(name, kind)], frames, fill_empty=spec == "sam3")
                write_video(out / f"video_{camera}_{kind}.mp4",
                            list(white_background(np.stack(frames), masks)), params[name]["fps"])
                np.savez_compressed(out / f"masks_{camera}_{kind}.npz", masks=np.packbits(masks, axis=-1),
                                    shape=np.asarray(masks.shape))
                new_cameras.append(f"{camera}_{kind}")
                log(f"{pack}-seg/{demo.name} {camera}_{kind}: {count} frames, "
                    f"foreground {masks.mean():.3f}, empty {(masks.reshape(count, -1).mean(1) < EMPTY).mean():.3f}")
        with open(out / "_metadata.yaml", "w") as f:
            yaml.safe_dump({"cameras": new_cameras, "maxsteps": count, "stored_as_images": False,
                            "stored_as_video": True}, f, sort_keys=False)
    description.update({
        "name": f"{pack}-seg",
        "cameras": {f"{config(name)[2]}_{kind}": params[name] for name in names for kind in kinds[name]},
        "segmentation": {name: {"camera": config(name)[2], "source_pack": pack,
                                **{kind: CHOICE["configs"][name][kind] for kind in kinds[name]}}
                         for name in names}})
    with open(target / f"{pack}-seg.yaml", "w") as f:
        f.write("# The segmented frames of the pack " + pack + " (white background), written by\n"
                "# src/_experimental/_2026_12_07_proprio_transfer/build_segmented_packs.py (PLAN-Norris.md, B5).\n")
        yaml.safe_dump(description, f, sort_keys=False)
    return target


def by_pack(names):
    packs = {}
    for name in names:
        packs.setdefault(config(name)[1], []).append(name)
    return packs


if __name__ == "__main__":
    for pack, names in by_pack(sys.argv[1:] or list(CHOICE["configs"])).items():
        print(build_pack(pack, names, log=lambda m: print(m, flush=True)), flush=True)
