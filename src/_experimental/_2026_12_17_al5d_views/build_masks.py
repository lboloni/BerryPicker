"""Robot masks for comparing the AL5D simulator views with the real cameras.

Real (random-both-cameras-video, March 2025): N_PER_DEMO frames of each of the 10
demonstrations; dev2 from the offline masks of the -seg pack, dev3 with SAM 3.1
("robot arm"), as the segmentation pilot's teacher did. Sim (al5d-simandreal-random-video,
October 2025): for each real frame the sim frame with the nearest rc-position-target, in all
112 simulator views dev000..dev111 (nearest in the weighted targets MATCH); the mask is the difference to the median colour of
each image row (the simulator background is flat grey per row).

Writes <out>/masks.npz.
"""
import pathlib
import sys

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from _2026_11_robot_segmentation.teachers import SAM3DirectSegmenter  # noqa: E402

PACKS = pathlib.Path("/mnt/vm_external_10TB/robi/berry_things/BerriPicker_Demopacks/ProprioTransfer")
SAM3 = "/mnt/vm_external_10TB/robi/berry_things/BerryPicker-Flows/segmentation_models/sam3.1_multiplex.pt"
KEYS = ["distance", "height", "heading", "wrist_angle", "wrist_rotation", "gripper"]
N_PER_DEMO = 8
# the match uses the targets that shape the silhouette; heading counts double (std units)
MATCH = {"distance": 1.0, "height": 1.0, "heading": 2.0, "wrist_angle": 1.0}
SIM_VIEWS = [f"dev{i:03d}" for i in range(112)]


def demos(pack):
    return sorted(d for d in (PACKS / pack).iterdir() if d.is_dir())


def targets(demo):
    a = yaml.load(open(demo / "_action.yaml"), Loader=yaml.UnsafeLoader)
    return np.array([[x["rc-position-target"][k] for k in KEYS] for x in a])


def frames(video, indices):
    cap, out = cv2.VideoCapture(str(video)), []
    for i in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = cap.read()
        out.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    return out


def sim_mask(rgb):
    diff = np.abs(rgb.astype(np.int16) - np.median(rgb, axis=1, keepdims=True)).sum(2)
    m = (diff > 24).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 20]
    return np.isin(lab, keep).astype(np.uint8)


def main(out):
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    real, real_t = [], []
    for d in demos("random-both-cameras-video"):
        t = targets(d)
        real += [(d, int(i)) for i in rng.choice(len(t), N_PER_DEMO, replace=False)]
        real_t += [t[i] for _, i in real[-N_PER_DEMO:]]
    real_t = np.array(real_t)
    sim = [(d, targets(d)) for d in demos("al5d-simandreal-random-video")]
    sim_all = np.vstack([t for _, t in sim])
    w = np.array([MATCH.get(k, 0.0) for k in KEYS]) / sim_all.std(0)
    index = [(d, i) for d, t in sim for i in range(len(t))]
    dist = [np.sqrt((((sim_all - q) * w) ** 2).sum(1)) for q in real_t]
    nearest = [index[int(np.argmin(x))] for x in dist]
    pose_dist = [float(x.min()) for x in dist]

    rgb2, rgb3, m2 = [], [], []
    for d, i in real:
        rgb2 += frames(d / "video_dev2.mp4", [i])
        rgb3 += frames(d / "video_dev3.mp4", [i])
        z = np.load(PACKS / "random-both-cameras-video-seg" / d.name / "masks_dev2_offline.npz")
        m2.append(np.unpackbits(z["masks"][i], axis=-1)[:, :256])
    seg = SAM3DirectSegmenter(SAM3, prompt="robot arm", camera_id="dev3")
    m3 = [seg.segment(f).astype(np.uint8) for f in rgb3]

    sim_rgb = np.zeros((len(real), len(SIM_VIEWS), 256, 256, 3), np.uint8)
    for k, (d, i) in enumerate(nearest):
        for v, cam in enumerate(SIM_VIEWS):
            sim_rgb[k, v] = frames(d / f"video_{cam}.mp4", [i])[0]
    sim_m = np.array([[sim_mask(sim_rgb[k, v]) for v in range(len(SIM_VIEWS))] for k in range(len(real))])
    np.savez_compressed(out / "masks.npz", real=np.array([f"{d.name}:{i}" for d, i in real]),
                        sim=np.array([f"{d.name}:{i}" for d, i in nearest]), pose_dist=pose_dist,
                        rgb_dev2=np.array(rgb2), rgb_dev3=np.array(rgb3), mask_dev2=np.array(m2),
                        mask_dev3=np.array(m3), sim_rgb=sim_rgb, sim_mask=sim_m, views=SIM_VIEWS)
    print("frames", len(real), "pose distance (std units) median", np.median(pose_dist), "max", max(pose_dist))
    print("mask area dev2", np.mean(m2), "dev3", np.mean(m3), "sim", sim_m.mean())


if __name__ == "__main__":
    main(sys.argv[1])
