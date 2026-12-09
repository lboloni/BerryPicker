"""PLAN-ExtendedSegmentedImage steps 1, 4-6: the extended segmented image. The segmented frame
(the fixed offline mask, on white) in the middle of a canvas twice its size; outside the frame
the robot rendered by its model at the frame's joint angles through the fitted camera, with
the field of view doubled, in flat colors baked per geom from the dataset; the marking mask of
the filled-in pixels. Without a fitted camera: the blank canvas (the baseline).

usage: python extend.py <config> [n_bake]   writes WORK/extension/<config>/colors.npz"""
import sys

import numpy as np
import yaml

from robots import ROBOTS, Robot, labels
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "consistency"))
from common import WORK, episodes, load_frames, split  # noqa: E402

SIZE, PAD = 256, 128            # the frame and the margin on each side (50 %): the canvas is 512


def fixed_masks(config, episode):
    return np.unpackbits(np.load(WORK / "fixed" / config / f"{episode}_offline.npz")["masks"], axis=-1).astype(bool)


def blank(frame, mask):
    """the baseline: the segmented frame in the middle of a white canvas; nothing filled in"""
    canvas = np.full((SIZE + 2 * PAD, SIZE + 2 * PAD, 3), 255, np.uint8)
    canvas[PAD:PAD + SIZE, PAD:PAD + SIZE][mask] = frame[mask]
    return canvas, np.zeros(canvas.shape[:2], bool)


class Extender:
    def __init__(self, config):
        self.config = config
        cam = yaml.safe_load(open(WORK / "extension" / config / "camera.yaml"))
        self.robot = Robot(config)
        self.p = np.array(cam["camera"])
        self.offsets = np.array(cam["offsets"]) if cam["offsets"] else None
        self.aspect = cam["aspect"]
        self.robot.set_camera(self.p)
        colors = WORK / "extension" / config / "colors.npz"
        if colors.exists():
            self.set_colors(np.load(colors)["rgba"])

    def pose(self, label):
        self.robot.set_pose(self.robot.angles(label, self.offsets))

    def bake(self, n=60, seed=0):
        """K5, flat: the mean original color of each geom, over the pixels of the training frames
        where the rendered geom and the fixed mask agree"""
        s = split(self.config)
        eps = (s["train"] + s["val"]) if s else episodes(self.config)[: len(episodes(self.config)) * 2 // 3]
        rng = np.random.default_rng(seed)
        sums, counts = np.zeros((self.robot.m.ngeom, 3)), np.zeros(self.robot.m.ngeom)
        for k in range(n):
            e = eps[k % len(eps)]
            lab, frames, masks = labels(self.config, e), load_frames(self.config, e), fixed_masks(self.config, e)
            i = int(rng.integers(0, min(len(lab), len(frames), len(masks))))
            self.pose(lab[i])
            _, ids = self.robot.colors(SIZE, self.aspect)
            ok = (ids >= 0) & masks[i]
            np.add.at(sums, ids[ok], frames[i][ok])
            np.add.at(counts, ids[ok], 1)
        rgba = self.robot.m.geom_rgba.copy()
        seen = counts > 20
        rgba[seen, :3] = sums[seen] / counts[seen, None] / 255
        # the geoms never seen in the frame: the mean color of the seen ones
        unseen = np.setdiff1d(self.robot.geoms, np.nonzero(seen)[0])
        if seen.any():
            rgba[unseen, :3] = (sums[seen].sum(0) / counts[seen].sum()) / 255
        np.savez_compressed(WORK / "extension" / self.config / "colors.npz", rgba=rgba)
        self.set_colors(rgba)
        return int(seen.sum()), len(self.robot.geoms)

    def set_colors(self, rgba):
        self.robot.m.geom_rgba[:] = rgba
        self.robot.m.mat_rgba[:] = 1          # the geom colors, not the materials' (they multiply)
        self.robot.m.geom_matid[:] = -1

    def extend(self, frame, mask, label):
        """the extended image (512 x 512 x 3) and its marking mask (True: filled in)"""
        canvas, synth = blank(frame, mask)
        self.pose(label)
        rgb, ids = self.robot.colors(SIZE + 2 * PAD, self.aspect, wide=True)
        robot = ids >= 0
        outside = np.ones(canvas.shape[:2], bool)
        outside[PAD:PAD + SIZE, PAD:PAD + SIZE] = False
        fill = robot & outside
        canvas[fill] = rgb[fill]
        synth[fill] = True
        return canvas, synth

    def silhouette(self, label, wide=False):
        self.pose(label)
        return self.robot.silhouette(SIZE + 2 * PAD if wide else SIZE, self.aspect, wide=wide)


if __name__ == "__main__":
    config = sys.argv[1]
    ext = Extender(config)
    print(config, "baked geoms (seen, total):", ext.bake(int(sys.argv[2]) if len(sys.argv) > 2 else 60))


def write_episodes(config, n=2):
    """PLAN step 6, the output: for n test episodes, the extended video (512 x 512) and the
    marking mask synth_<camera>.npz (True: filled in); the blank canvas where there is no camera"""
    import cv2
    from common import CONFIGS, save_masks
    cam = CONFIGS[config][1]
    s = split(config)
    test = s["test"] if s else episodes(config)[len(episodes(config)) * 2 // 3:]
    ext = Extender(config) if (WORK / "extension" / config / "camera.yaml").exists() else None
    for e in test[:n]:
        out = WORK / "extension" / config / e
        out.mkdir(parents=True, exist_ok=True)
        frames, masks = load_frames(config, e), fixed_masks(config, e)
        lab = labels(config, e) if ext else None
        video = cv2.VideoWriter(str(out / f"video_{cam}_extended.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10,
                                (SIZE + 2 * PAD, SIZE + 2 * PAD))
        synths = []
        for i in range(min(len(frames), len(masks))):
            img, synth = ext.extend(frames[i], masks[i], lab[i]) if ext else blank(frames[i], masks[i])
            video.write(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            synths.append(synth)
        video.release()
        save_masks(out / f"synth_{cam}.npz", np.stack(synths))
        print(config, e, "extended" if ext else "blank canvas", len(synths), "frames", flush=True)
