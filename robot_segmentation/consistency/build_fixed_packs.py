"""PLAN-ConsistentSegmentation step 7: the packs <pack>-segfix, laid out as the night's <pack>-seg
(same demonstrations, yaml files and cameras <camera>_offline / <camera>_realtime), with the
fixed offline masks and, for the targets, the real-time masks of the retrained student (or, for
the AL5D, the night's student) with the real-time post-processing.
usage: python build_fixed_packs.py <config>..."""
import shutil
import sys

import cv2
import numpy as np
import yaml

from common import CONFIGS, DEMOPACKS, WORK, episodes, load_frames, white


def masks(path):
    return np.unpackbits(np.load(path)["masks"], axis=-1).astype(bool)


def write_video(path, frames, fps=10):
    h, w = frames.shape[1:3]
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        out.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    out.release()


def build(config):
    pack, cam, target = CONFIGS[config]
    src, dst = DEMOPACKS / f"{pack}-seg", DEMOPACKS / f"{pack}-segfix"
    dst.mkdir(exist_ok=True)
    meta = yaml.safe_load(open(src / f"{pack}-seg.yaml"))
    meta["name"] = f"{pack}-segfix"
    head = (f"# The consistently segmented frames of the pack {pack} (white background), written by\n"
            f"# robot_segmentation/consistency/build_fixed_packs.py (PLAN-ConsistentSegmentation.md).\n")
    (dst / f"{pack}-segfix.yaml").write_text(head + yaml.safe_dump(meta, sort_keys=False))
    rt_dir = WORK / ("retrained" if (WORK / "retrained" / config).exists() else "fixed") / config
    for e in episodes(config):
        (dst / e).mkdir(exist_ok=True)
        for f in ("_action.yaml", "_annotation.yaml", "_metadata.yaml"):
            shutil.copy2(src / e / f, dst / e / f)
        frames = load_frames(config, e)
        kinds = {"offline": WORK / "fixed" / config / f"{e}_offline.npz"}
        if target:
            kinds["realtime"] = rt_dir / f"{e}_realtime.npz"
        for kind, path in kinds.items():
            m = masks(path)[:len(frames)]
            shutil.copy2(path, dst / e / f"masks_{cam}_{kind}.npz")
            write_video(dst / e / f"video_{cam}_{kind}.mp4", white(frames[:len(m)], m))
    print(config, "->", dst.name, "(real time from", rt_dir.parent.name + ")" if target else "", flush=True)


if __name__ == "__main__":
    for c in sys.argv[1:]:
        build(c)
