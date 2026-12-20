"""techniques.py (PLAN-Norris-2026-12-18-Weekend, section 4.3): the packs of E5, a technique applied to the frames of
a target, toward a source: <target>-t-<technique>-for-<source>. The labels, demonstrations and split are the
target's (transform_pack.write_pack).

- reframe: the frame is cropped (or, when the robot is larger in the target, padded with the median border colour)
  and resized so that the robot's median box in the target matches its median box in the source, centre and size
  (the larger side; a square window). The boxes: the bounding boxes of 50 frames equally spaced over all the
  demonstrations, from the masks of the segmented pack where it exists, else from SAM 3.1 ("robot arm", as
  crop_box.py of Norris 03b), on the CPU; their median. Cached in <out>/techniques/boxes.yaml;
- hist: one look-up table per channel, from the pooled histogram of the target's training frames to the pooled
  histogram of the source's training frames (the same table for every frame, so the differences between the
  target's frames are kept);
- meanstd: per channel, the pooled mean and standard deviation of the target's training frames mapped to the
  source's;
- grey: greyscale, three equal channels; clahe: CLAHE on the lightness (clip 2.0, 8 x 8 tiles);
- sharp: the variance of the Laplacian of the grey training frames (their mean) of both; when the target is the
  sharper, a Gaussian blur of the target with the sigma that brings it to the source's; when the source is the
  sharper, the target is left as it is (only the target is changed at test time; recorded in the pack);
- seg: the target's segmented pack (the robot on white);
- combo: seg (where it applies), then reframe, then hist.
"Training frames": every 5th frame of the demonstrations of the training groups (the first 80 % by sorted name).

usage: python techniques.py <target> <technique> <source>"""
import pathlib
import sys

import cv2
import numpy as np
import yaml

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "_2026_12_07_proprio_transfer"))
import transform_pack as tp  # noqa: E402

OUT = pathlib.Path.home() / "WORK/our_papers/paper-RAS2027-ProprioTransfer/results/runs/norris-04/techniques"
# section 4.3, the 12 pairs (source, target), and the kind each was selected with in Norris 03
PAIRS = [("al5d-sim2-close", "al5d-real", "vgg19"), ("franka-toto", "panda", "ft-vgg19"),
         ("ur5-asu", "ur5", "ft-vit"), ("ur5", "ur5-asu", "vit"), ("xarm7-ucsd", "panda", "vgg19"),
         ("cobotta-lsmo", "panda", "vgg19"), ("franka-taco", "so101-side", "vit"), ("so101-side", "al5d-real", "vgg19"),
         ("cobotta-lsmo", "al5d-real", "vgg19"), ("al5d-real", "ur5-asu", "vit"),
         ("al5d-sim2-close", "so101-side", "vgg19"), ("ur5-asu", "so101-side", "vit")]
# section 4.3, pairs 13 and 14 (tier B2), with the kind the store chose for them on the selection split in A6
PAIRS_B2 = [("panda-twinbg", "panda", "vgg19"), ("so101-side-twinbg", "so101-side", "vit")]
SEG_PAIRS = [1, 8]                     # the pairs where seg applies (both configurations have segmented packs)
N_BOX = 50


def name(target, technique, source):
    return f"{target}-t-{technique}-for-{source}"


def videos(cfg, training=False):
    c = tp.config(cfg)
    pack = tp.PACKS / pathlib.Path(c["pack"]).name
    demos = sorted(d for d in pack.iterdir() if d.is_dir())
    if training:
        demos = demos[:int(len(demos) * 0.8)]
    return [d / f"video_{c['camera']}.mp4" for d in demos]


def read(video, step=1):
    cap, out, k = cv2.VideoCapture(str(video)), [], 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            return out
        if k % step == 0:
            out.append(cv2.resize(bgr, (tp.SIZE, tp.SIZE), interpolation=cv2.INTER_AREA) if bgr.shape[:2] != (tp.SIZE, tp.SIZE) else bgr)
        k += 1


def training_frames(cfg):
    return np.stack([f for v in videos(cfg, training=True) for f in read(v, 5)])


def spaced(cfg, n=N_BOX):
    """(demo index, frame index, frame) for n frames equally spaced over all the demonstrations"""
    vs = videos(cfg)
    counts = [int(cv2.VideoCapture(str(v)).get(cv2.CAP_PROP_FRAME_COUNT)) for v in vs]
    starts = np.cumsum([0] + counts)
    out = []
    for g in np.linspace(0, starts[-1] - 1, n).astype(int):
        i = int(np.searchsorted(starts, g, side="right") - 1)
        cap = cv2.VideoCapture(str(vs[i]))
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(g - starts[i]))
        ok, bgr = cap.read()
        out.append((i, int(g - starts[i]), cv2.resize(bgr, (tp.SIZE, tp.SIZE), interpolation=cv2.INTER_AREA)))
    return out


def box_of(mask):
    ys, xs = np.nonzero(mask)
    return None if not len(xs) else [xs.min() / tp.SIZE, ys.min() / tp.SIZE, (xs.max() + 1) / tp.SIZE, (ys.max() + 1) / tp.SIZE]


def segmented_pack(cfg):
    p = tp.PACKS / (pathlib.Path(tp.config(cfg)["pack"]).name + "-segmented")
    return p if p.exists() else None


def median_box(cfg):
    cache = OUT / "boxes.yaml"
    boxes = yaml.safe_load(open(cache)) if cache.exists() else {}
    if cfg in boxes:
        return boxes[cfg]["box"]
    seg, frames, found = segmented_pack(cfg), spaced(cfg), []
    if seg is not None:
        demos = sorted(d for d in seg.iterdir() if d.is_dir())
        camera = tp.config(cfg)["camera"]
        for i, k, _ in frames:
            found.append(box_of(tp.masks_of(demos[i], camera)[k]))
        how = f"masks of {seg.name}"
    else:
        from _2026_11_robot_segmentation.teachers import SAM3DirectSegmenter
        from segmentation_study import sam3_checkpoint
        s = SAM3DirectSegmenter(sam3_checkpoint(), prompt="robot arm", conf=0.25, imgsz=644, device="cpu")
        for _, _, bgr in frames:
            found.append(box_of(np.asarray(s.segment(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))) > 0))
        how = "SAM 3.1, prompt 'robot arm', conf 0.25, on the CPU"
    found = [b for b in found if b is not None]
    box = [round(float(v), 4) for v in np.median(np.array(found), axis=0)]
    boxes[cfg] = {"box": box, "frames_with_a_robot": len(found), "of": len(frames), "how": how}
    OUT.mkdir(parents=True, exist_ok=True)
    yaml.safe_dump(boxes, open(cache, "w"), sort_keys=False)
    return box


def reframe_matrix(box_target, box_source):
    """the affine map of the target frame that puts the target's robot box onto the source's, centre and size"""
    st = max(box_target[2] - box_target[0], box_target[3] - box_target[1])
    ss = max(box_source[2] - box_source[0], box_source[3] - box_source[1])
    a = ss / st
    ct = np.array([(box_target[0] + box_target[2]) / 2, (box_target[1] + box_target[3]) / 2]) * tp.SIZE
    cs = np.array([(box_source[0] + box_source[2]) / 2, (box_source[1] + box_source[3]) / 2]) * tp.SIZE
    return np.float32([[a, 0, cs[0] - a * ct[0]], [0, a, cs[1] - a * ct[1]]])


def lut(target_frames, source_frames):
    """per channel, the table that maps the pooled histogram of the target onto the source's"""
    tables = []
    for ch in range(3):
        ht = np.bincount(target_frames[..., ch].ravel(), minlength=256).cumsum().astype(float)
        hs = np.bincount(source_frames[..., ch].ravel(), minlength=256).cumsum().astype(float)
        tables.append(np.interp(ht / ht[-1], hs / hs[-1], np.arange(256)).round().clip(0, 255).astype(np.uint8))
    return np.stack(tables, axis=1)


def apply_lut(img, table):
    return np.stack([table[img[..., ch], ch] for ch in range(3)], axis=-1)


def meanstd_map(target_frames, source_frames):
    t, s = target_frames.reshape(-1, 3).astype(float), source_frames.reshape(-1, 3).astype(float)
    return t.mean(0), t.std(0), s.mean(0), s.std(0)


def grey(img):
    return cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)


def clahe(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def sharpness(frames):
    """the mean variance of the Laplacian of the grey frames"""
    return float(np.mean([cv2.Laplacian(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var() for f in frames]))


def blur_sigma(frames, goal, sigmas=np.arange(0.25, 8.01, 0.25)):
    """the smallest sigma of the Gaussian blur that brings the sharpness of the frames down to the goal (0 if they
    are not sharper)"""
    if sharpness(frames) <= goal:
        return 0.0
    for s in sigmas:
        if sharpness([cv2.GaussianBlur(f, (0, 0), s) for f in frames]) <= goal:
            return float(s)
    return float(sigmas[-1])


def make(target, technique, source):
    info = {"technique": {"code": technique, "toward": source}}
    steps = ["seg", "reframe", "hist"] if technique == "combo" else [technique]
    seg = segmented_pack(target)
    if "seg" in steps and seg is None:
        steps.remove("seg")
    info["technique"]["steps"] = steps
    ops = []
    if "reframe" in steps:
        bt, bs = median_box(target), median_box(source)
        m = reframe_matrix(bt, bs)
        info["technique"]["reframe"] = {"box_target": bt, "box_source": bs, "matrix": m.tolist()}
        ops.append(lambda img, k, d: tp.warp(img, m))
    if "hist" in steps:
        table = lut(training_frames(target), training_frames(source))
        info["technique"]["hist"] = "per-channel table, pooled training frames (every 5th)"
        ops.append(lambda img, k, d: apply_lut(img, table))
    if "meanstd" in steps:
        mt, st, ms, ss = meanstd_map(training_frames(target), training_frames(source))
        info["technique"]["meanstd"] = {"target": [mt.tolist(), st.tolist()], "source": [ms.tolist(), ss.tolist()]}
        ops.append(lambda img, k, d: np.clip((img - mt) / st * ss + ms, 0, 255).astype(np.uint8))
    if "grey" in steps:
        ops.append(lambda img, k, d: grey(img))
    if "sharp" in steps:
        ft, fs = training_frames(target), training_frames(source)
        sigma = blur_sigma(ft[::10], sharpness(fs[::10]))
        info["technique"]["sharp"] = {"target": sharpness(ft[::10]), "source": sharpness(fs[::10]), "sigma": sigma}
        if sigma > 0:
            ops.append(lambda img, k, d: cv2.GaussianBlur(img, (0, 0), sigma))
    if "clahe" in steps:
        ops.append(lambda img, k, d: clahe(img))
    camera = tp.config(target)["camera"]

    def frame_fn(demo_dir, index):
        segframes = read(seg / demo_dir.name / f"video_{camera}.mp4") if "seg" in steps else None

        def fn(img, k):
            if segframes is not None:
                img = segframes[k]
            for op in ops:
                img = op(img, k, demo_dir)
            return img
        return fn
    comment = (f"# E5 of PLAN-Norris-2026-12-18-Weekend (section 4.3): {target} with the technique {technique}, toward\n"
               f"# {source}. Labels, demonstrations and split are the target's; made by techniques.py.\n")
    return tp.write_pack(target, name(target, technique, source), frame_fn, info, comment)


def a4_packs():
    """section 6.1, A4: pairs 1-12 x reframe, hist, grey, combo, and seg for pairs 1 and 8; pairs 1-4 first (6.5)"""
    out = []
    for i, (s, t, kind) in enumerate(PAIRS, 1):
        for tech in ["reframe", "hist", "grey", "combo"] + (["seg"] if i in SEG_PAIRS else []):
            out.append((s, t, tech, kind))
    return out


def b2_packs():
    """section 6.2, B2: pairs 1-12 x meanstd, clahe, sharp; pairs 13-14 x the 7 techniques (seg does not apply)"""
    out = [(s, t, tech, kind) for s, t, kind in PAIRS for tech in ["meanstd", "clahe", "sharp"]]
    out += [(s, t, tech, kind) for s, t, kind in PAIRS_B2
            for tech in ["reframe", "hist", "meanstd", "grey", "clahe", "sharp", "combo"]]
    return out


if __name__ == "__main__":
    print(make(sys.argv[1], sys.argv[2], sys.argv[3]))
