"""crop_box.py (PLAN-Norris-2026-12-18-CropSim, task A, step 1): the crop box of ur5-cropped.

The arm is segmented with SAM 3.1 and the prompt "robot arm" (as for the segmented pack of ur5, segmentation_study)
on 50 frames of ur5 and of ur5-asu, equally spaced over all their demonstrations. The box of a frame is the bounding
box of its mask; the arm's box of a configuration is the median of the boxes, in [0, 1] coordinates of the frame.
The crop of ur5-asu is the square of side L = (size of the arm in ur5-asu) / (size of the arm in ur5), the size being
the larger side of the box, placed so that the arm's centre falls where it is in ur5; then moved inside the frame.

Writes <out>/crop_box.yaml and <out>/crop_contact_sheet.png (8 frames of ur5, ur5-asu and ur5-asu cropped).

usage: python crop_box.py <out>"""
import pathlib
import sys

import cv2
import numpy as np
import yaml

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent / "_2026_12_07_proprio_transfer"))
from segmentation_study import sam3_checkpoint  # noqa: E402

CONFIGS = HERE.parents[2] / "data/expruns/transfer_datasets/proprio_transfer_norris.yaml"
DEMOPACKS = pathlib.Path("/mnt/vm_external_10TB/robi/berry_things/BerriPicker_Demopacks")
N, MIN_SIDE = 50, 96 / 224          # the plan: stop when the box is smaller than 96 of the 224 source pixels


def frames(config, n):
    """n frames equally spaced over all the demonstrations of a configuration, RGB 256 x 256"""
    c = yaml.safe_load(open(CONFIGS))["configs"][config]
    demos = sorted(d for d in (DEMOPACKS / c["pack"]).iterdir() if d.is_dir() and not d.name.startswith("_"))
    videos = [d / f"video_{c['camera']}.mp4" for d in demos]
    counts = [int(cv2.VideoCapture(str(v)).get(cv2.CAP_PROP_FRAME_COUNT)) for v in videos]
    starts = np.cumsum([0] + counts)
    out = []
    for g in np.linspace(0, starts[-1] - 1, n).astype(int):
        i = int(np.searchsorted(starts, g, side="right") - 1)
        cap = cv2.VideoCapture(str(videos[i]))
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(g - starts[i]))
        ok, bgr = cap.read()
        assert ok, (config, videos[i], g)
        out.append(cv2.cvtColor(cv2.resize(bgr, (256, 256), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
    return out


def boxes(segmenter, images):
    out = []
    for im in images:
        ys, xs = np.nonzero(np.asarray(segmenter.segment(im)) > 0)
        if len(xs):
            out.append([xs.min() / 256, ys.min() / 256, (xs.max() + 1) / 256, (ys.max() + 1) / 256])
    return np.array(out)


def crop(im, box):
    x0, y0, side = box
    h, w = im.shape[:2]
    part = im[int(round(y0 * h)):int(round((y0 + side) * h)), int(round(x0 * w)):int(round((x0 + side) * w))]
    return cv2.resize(part, (256, 256), interpolation=cv2.INTER_CUBIC)


def main(out):
    from _2026_11_robot_segmentation.teachers import SAM3DirectSegmenter
    out.mkdir(parents=True, exist_ok=True)
    seg = SAM3DirectSegmenter(sam3_checkpoint(), prompt="robot arm", conf=0.25, imgsz=644)
    ims = {c: frames(c, N) for c in ["ur5", "ur5-asu"]}
    med = {}
    for c, images in ims.items():
        b = boxes(seg, images)
        med[c] = np.median(b, axis=0)
        print(c, len(b), "masks; median box", np.round(med[c], 3), flush=True)
    size = {c: max(m[2] - m[0], m[3] - m[1]) for c, m in med.items()}
    centre = {c: np.array([(m[0] + m[2]) / 2, (m[1] + m[3]) / 2]) for c, m in med.items()}
    side = min(1.0, size["ur5-asu"] / size["ur5"])
    x0, y0 = centre["ur5-asu"] - centre["ur5"] * side
    moved = not (0 <= x0 <= 1 - side and 0 <= y0 <= 1 - side)
    x0, y0 = float(np.clip(x0, 0, 1 - side)), float(np.clip(y0, 0, 1 - side))
    record = {"box": {"x0": round(x0, 4), "y0": round(y0, 4), "side": round(float(side), 4)},
              "units": "fractions of the source frame (ASU: 224 x 224)",
              "source_pixels": round(float(side) * 224, 1), "moved_inside_frame": bool(moved),
              "median_arm_box": {c: [round(float(v), 4) for v in m] for c, m in med.items()},
              "frames_measured": N, "segmenter": "SAM 3.1, prompt 'robot arm', conf 0.25",
              "too_small": bool(side < MIN_SIDE)}
    yaml.safe_dump(record, open(out / "crop_box.yaml", "w"), sort_keys=False)
    pick = np.linspace(0, N - 1, 8).astype(int)
    rows = [np.concatenate([ims["ur5"][i] for i in pick], 1), np.concatenate([ims["ur5-asu"][i] for i in pick], 1),
            np.concatenate([crop(ims["ur5-asu"][i], (x0, y0, side)) for i in pick], 1)]
    sheet = np.concatenate(rows, 0)
    for k, label in enumerate(["UR5 (Berkeley)", "UR5 (ASU)", "UR5 cropped"]):
        cv2.putText(sheet, label, (6, 256 * k + 22), cv2.FONT_HERSHEY_SIMPLEX, .7, (255, 255, 255), 2)
    cv2.imwrite(str(out / "crop_contact_sheet.png"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    print(record, flush=True)


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]))
