"""Shared helpers of the consistency and extension plans: the configurations of the
night run, their packs, and loading the frames and masks of one episode."""
import json
import pathlib

import cv2
import numpy as np
import yaml


def setting(key):
    """A path of this machine's BerryPicker settings (~/.config/BerryPicker/mainsettings.yaml)."""
    main = yaml.safe_load(open(pathlib.Path.home() / ".config/BerryPicker/mainsettings.yaml"))
    settings = yaml.safe_load(open(pathlib.Path(main["configpath"]).expanduser()))
    return pathlib.Path(settings[key]).expanduser()


DEMOPACKS = setting("demopacks_path") / "ProprioTransfer"
FLOWS = setting("flows_path")
MODELS = setting("segmentation_models_path")
WORK = FLOWS / "robot_segmentation_work"   # large intermediate files (not in git)
HERE = pathlib.Path(__file__).resolve().parent
BERRYPICKER_SRC = HERE.parents[1] / "src"

# configuration: pack, camera, target (has a real-time segmentation)
CONFIGS = {
    "al5d-real": ("random-both-cameras-video", "dev2", True),
    "al5d-oct-sim": ("al5d-simandreal-random-video", "dev039", False),
    "so101-side": ("so101-svla-pickplace", "side", True),
    "koch-laptop": ("koch-pickplace-lego", "laptop", True),
    "aloha-high": ("aloha-static-coffee-left", "high", False),
    "panda": ("panda-dream-freeform-shuffled", "dev000", True),
    "g1": ("g1-left-arm-freeform", "dev000", False),
    "ur5": ("ur5-berkeley-autolab", "image", True),
}


def episodes(config):
    pack, _, _ = CONFIGS[config]
    return sorted(d.name for d in (DEMOPACKS / f"{pack}-seg").iterdir() if d.is_dir())


def load_frames(config, episode):
    """The original RGB frames of an episode, (T, H, W, 3) uint8."""
    pack, cam, _ = CONFIGS[config]
    d = DEMOPACKS / pack / episode
    video = d / f"video_{cam}.mp4"
    if video.exists():
        cap, out = cv2.VideoCapture(str(video)), []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            out.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        return np.array(out)
    files = sorted(d.glob(f"*_{cam}.jpg"))
    return np.array([cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB) for f in files])


def load_masks(config, episode, kind, pack_suffix="-seg"):
    """The masks of an episode, (T, H, W) bool; kind: offline or realtime."""
    pack, cam, _ = CONFIGS[config]
    f = DEMOPACKS / f"{pack}{pack_suffix}" / episode / f"masks_{cam}_{kind}.npz"
    return np.unpackbits(np.load(f)["masks"], axis=-1).astype(bool)


def save_masks(path, masks):
    np.savez_compressed(path, masks=np.packbits(masks.astype(bool), axis=-1), shape=np.array(masks.shape))


def split(config):
    """train/val/test episodes: the night's split.json of the student, else by the pack groups"""
    s = MODELS / ("al5d_dev2" if config == "al5d-real" else config) / "split.json"
    return json.loads(s.read_text()) if s.exists() else None


def white(frames, masks):
    out = np.full_like(frames, 255)
    out[masks] = frames[masks]
    return out
