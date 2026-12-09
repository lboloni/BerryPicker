"""Does the AL5D robot segmentation work on the other robots of the paper?

The segmentation code is in ``_experimental/_2026_11_robot_segmentation`` (the
pilot on the AL5D dev2/dev3 cameras, results in
``BerryPicker-Flows/RobotSegmentation_pilot``). This module applies its
segmenters, unchanged, to every configuration of the ProprioTransfer packs:

- ``median_bg``: the median-background model (``MedianBackgroundModel``, threshold
  0.12, dilation 1), fitted on the ``sp_training`` frames of the configuration.
  It needs a fixed camera and a static background; it has no notion of "robot".
- ``unet_al5d``, ``yolo_al5d``: the single-frame students trained in the pilot
  on SAM 3.1 labels of the AL5D dev2 camera (``unet_sam3_dev2``,
  ``yolo26_pre_sam3_dev2``), applied as they are to the other robots.
- ``sam3``: SAM 3.1 (``sam3.1_multiplex.pt``, Ultralytics) prompted with text,
  the zero-shot teacher of the pilot. The prompt depends on the robot
  (``PROMPTS``).

There are no hand-drawn masks for any of these packs, so the quality is
estimated indirectly (``mask_quality``): the foreground fraction and its spread,
the rate of empty masks, and the agreement (IoU) with SAM 3.1 as a pseudo
reference. The usefulness for visual proprioception is estimated by
``usefulness``: frozen ImageNet VGG-19 features (pooled 4x4, as the R1
reference of the paper) of the original and of the segmented frames (white
background), a ridge regressor trained on ``sp_training`` and ``vp_training`` and tested on
``vp_testing``, with the normalized RMSE of the labels (``LABELS``).

Everything is cached per configuration in ``<flows_path>/ProprioTransfer_Segmentation``.
"""

import json
import pathlib
import sys
import time

import cv2
import numpy as np
import yaml

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1]))

from contact_sheet import demopacks_path, load_actions  # noqa: E402
from ranges import split_of  # noqa: E402

# Where the AL5D students and the SAM 3.1 checkpoint are. On Norris they are given
# in the settings (segmentation_models_path, sam3_checkpoint; PLAN-Norris.md, B0
# and B4a); without these keys, the paths of the pilot on szenes are used.
PILOT = pathlib.Path("/Users/lboloni/Documents/Develop/Data/BerryPicker-Flows/RobotSegmentation_pilot")
SAM3_SZENES = pathlib.Path(
    "/Users/lboloni/Documents/Develop/Data/BerryPicker-data-external/sam3/sam3.1_multiplex.pt")


def _settings():
    main = yaml.safe_load(open(pathlib.Path.home() / ".config/BerryPicker/mainsettings.yaml"))
    return yaml.safe_load(open(pathlib.Path(main["configpath"]).expanduser()))


def student_dir(arch):
    """The trained AL5D student of the given architecture ("unet" or "yolo")."""
    settings = _settings()
    if "segmentation_models_path" in settings:
        models = pathlib.Path(settings["segmentation_models_path"]).expanduser() / "al5d_dev2" / "models"
    else:
        models = PILOT / "models"
    names = {"unet": ["unet_sam3_dev2"], "yolo": ["yolo26_semantic_sam3_dev2", "yolo26_pre_sam3_dev2"]}[arch]
    for name in names:
        if (models / name / "best").exists():
            return models / name / "best"
    raise FileNotFoundError(f"no {arch} student in {models} (retrain it: PLAN-Norris.md, B4a)")


def sam3_checkpoint():
    settings = _settings()
    return pathlib.Path(settings.get("sam3_checkpoint", SAM3_SZENES)).expanduser()

# (configuration, pack, camera, label key, prompt for SAM 3.1)
CONFIGS = [
    ("al5d-real", "random-both-cameras-video", "dev2", "rc-position-target", "robot arm"),
    ("al5d-oct-sim", "al5d-simandreal-random-video", "dev039", "rc-position-target", "robot arm"),
    ("al5d-oct-real", "al5d-simandreal-random-video", "devR039", "rc-position-target", "robot arm"),
    ("panda", "panda-dream-freeform-shuffled", "dev000", "joint-position", "robot arm"),
    ("g1", "g1-left-arm-freeform", "dev000", "joint-position", "robot arm"),
    ("hand", "inspire-hand-freeform-6dof", "dev000", "joint-position", "robot hand"),
    ("so101-side", "so101-svla-pickplace", "side", "joint-position", "robot arm"),
    ("so101-up", "so101-svla-pickplace", "up", "joint-position", "robot arm"),
    # the robots imported on Norris (PLAN-Norris.md, B1); the ALOHA labels are the 14 joints of both arms
    ("koch-laptop", "koch-pickplace-lego", "laptop", "joint-position", "robot arm"),
    ("koch-phone", "koch-pickplace-lego", "phone", "joint-position", "robot arm"),
    ("aloha-high", "aloha-static-coffee-left", "high", "joint-position", "robot arm"),
    ("ur5", "ur5-berkeley-autolab", "image", "joint-position", "robot arm"),
]
CONFIG_NAMES = [c[0] for c in CONFIGS]
METHODS = ["median_bg", "unet_al5d", "yolo_al5d", "sam3"]
SEGMENTED = ["original"] + METHODS

# the number of frames of each group used in the study (evenly spaced)
FRAMES = {"sp_training": 300, "vp_training": 300, "vp_testing": 150}


def results_root():
    from exp_run_config import Config
    Config.PROJECTNAME = "BerryPicker"
    root = pathlib.Path(Config()["flows_path"]).expanduser() / "ProprioTransfer_Segmentation"
    root.mkdir(parents=True, exist_ok=True)
    return root


def config(name):
    return next(c for c in CONFIGS if c[0] == name)


# ---------------------------------------------------------------------------
# Frames and labels
# ---------------------------------------------------------------------------

def demo_frames(demo_dir, camera, indices):
    """The RGB frames of a demonstration at the given indices (jpg or video)."""
    indices = sorted(indices)
    jpg = pathlib.Path(demo_dir, f"{indices[0]:05d}_{camera}.jpg")
    if jpg.exists():
        return [cv2.cvtColor(cv2.imread(str(pathlib.Path(demo_dir, f"{i:05d}_{camera}.jpg"))),
                             cv2.COLOR_BGR2RGB) for i in indices]
    cap = cv2.VideoCapture(str(pathlib.Path(demo_dir, f"video_{camera}.mp4")))
    wanted, frames, index = set(indices), [], 0
    while len(frames) < len(indices):
        ok, frame = cap.read()
        if not ok:
            raise IOError(f"{demo_dir}/video_{camera}.mp4 ends at frame {index}")
        if index in wanted:
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        index += 1
    cap.release()
    return frames


def label_vector(action, key):
    values = action[key]
    return [float(values[k]) for k in sorted(values, key=str)]


def load_config(name, root=None):
    """Frames, labels, groups and demonstration ids of a configuration,
    FRAMES[group] frames per group, evenly spaced over the group."""
    _, pack, camera, key, _ = config(name)
    root = root or demopacks_path() / "ProprioTransfer"
    demos = sorted(d for d in (root / pack).iterdir() if d.is_dir())
    by_group = {}
    for i, demo in enumerate(demos):
        group = split_of(i, len(demos))
        actions = load_actions(demo)
        by_group.setdefault(group, []).extend((demo, t, actions[t]) for t in range(len(actions)))
    images, labels, groups, demo_ids = [], [], [], []
    for group, count in FRAMES.items():
        rows = by_group[group]
        pick = np.unique(np.linspace(0, len(rows) - 1, min(count, len(rows))).round().astype(int))
        chosen = [rows[p] for p in pick]
        for demo in dict.fromkeys(r[0] for r in chosen):
            these = [r for r in chosen if r[0] == demo]
            images.extend(demo_frames(demo, camera, [r[1] for r in these]))
            labels.extend(label_vector(r[2], key) for r in sorted(these, key=lambda r: r[1]))
            groups.extend([group] * len(these))
            demo_ids.extend([demo.name] * len(these))
    return {"images": np.stack(images), "labels": np.asarray(labels, dtype=np.float32),
            "groups": np.asarray(groups), "demos": np.asarray(demo_ids),
            "label_names": sorted(load_actions(demos[0])[0][key], key=str)}


# ---------------------------------------------------------------------------
# Segmentation
# ---------------------------------------------------------------------------

def segmenters(name, data):
    """The segmenters of the study for one configuration: name -> segment(frame)"""
    from _2026_11_robot_segmentation.baselines import MedianBackgroundModel
    from _2026_11_robot_segmentation.models import load_segmenter
    from _2026_11_robot_segmentation.teachers import SAM3DirectSegmenter
    train = data["images"][data["groups"] == "sp_training"]
    median = MedianBackgroundModel.fit_from_frames(train, threshold=0.12, dilate=1, camera_id=name)
    return {
        "median_bg": median,
        "unet_al5d": load_segmenter(student_dir("unet")),
        "yolo_al5d": load_segmenter(student_dir("yolo")),
        "sam3": SAM3DirectSegmenter(sam3_checkpoint(), prompt=config(name)[4], conf=0.25, imgsz=644),
    }, median


def segment_config(name, methods=METHODS, force=False, log=print):
    """Segments the frames of a configuration with every method; cached."""
    path = results_root() / f"{name}.npz"
    cached = dict(np.load(path, allow_pickle=True)) if path.exists() and not force else {}
    if cached and all(f"mask_{m}" in cached for m in methods):
        return cached
    data = load_config(name)
    data.update({k: v for k, v in cached.items() if k.startswith("mask_")})
    segs, median = segmenters(name, data)
    data["median_background"] = median.background_rgb
    timing = {}
    for method in methods:
        if f"mask_{method}" in data and not force:
            continue
        start = time.time()
        if hasattr(segs[method], "reset_state"):
            segs[method].reset_state()
        data[f"mask_{method}"] = np.stack([segs[method].segment(f) for f in data["images"]]).astype(np.uint8)
        timing[method] = (time.time() - start) / len(data["images"])
        log(f"{name} {method}: {timing[method] * 1000:.0f} ms/frame")
    data["label_names"] = np.asarray(data["label_names"])
    np.savez_compressed(path, **data)
    (results_root() / f"{name}_timing.json").write_text(json.dumps(timing, indent=1))
    return data


def white_background(images, masks):
    return np.where(masks[..., None] > 0, images, 255).astype(np.uint8)


def overlay(image, mask, color=(255, 0, 0), alpha=0.45):
    out = image.astype(np.float32)
    out[mask > 0] = (1 - alpha) * out[mask > 0] + alpha * np.asarray(color, np.float32)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = out.astype(np.uint8).copy()
    cv2.drawContours(out, contours, -1, color, 1)
    return out


# ---------------------------------------------------------------------------
# Quality and usefulness
# ---------------------------------------------------------------------------

def iou(a, b):
    a, b = a > 0, b > 0
    union = np.logical_or(a, b).sum(axis=(1, 2))
    inter = np.logical_and(a, b).sum(axis=(1, 2))
    return np.where(union > 0, inter / np.maximum(union, 1), 1.0)


def mask_quality(data, reference="sam3"):
    """Per method: foreground fraction (mean, std over frames), empty-mask rate,
    near-full-mask rate (over 60% of the image), and IoU with the reference."""
    rows = []
    for method in METHODS:
        masks = data[f"mask_{method}"]
        fg = masks.reshape(len(masks), -1).mean(1)
        row = {"method": method, "fg_mean": fg.mean(), "fg_std": fg.std(),
               "empty": (fg < 0.002).mean(), "full": (fg > 0.6).mean()}
        if method != reference:
            row[f"iou_{reference}"] = iou(masks, data[f"mask_{reference}"]).mean()
        rows.append(row)
    return rows


_VGG = None


def vgg_features(images, batch=32):
    """Frozen ImageNet VGG-19 conv features pooled to 4x4 (the R1 reference)"""
    import torch
    import torchvision
    global _VGG
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    if _VGG is None:
        _VGG = torchvision.models.vgg19(weights="DEFAULT").features.eval().to(device)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    out = []
    with torch.no_grad():
        for i in range(0, len(images), batch):
            x = torch.from_numpy(images[i:i + batch]).permute(0, 3, 1, 2).float() / 255.0
            x = torch.nn.functional.interpolate(x, size=(256, 256), mode="bilinear", align_corners=False)
            x = ((x - mean) / std).to(device)
            f = torch.nn.functional.adaptive_avg_pool2d(_VGG(x), 4)
            out.append(f.flatten(1).cpu().numpy())
    return np.concatenate(out)


def ridge_rmse(z_train, y_train, z_test, y_test, folds, lambdas=(1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7)):
    """Normalized test RMSE per label of a ridge regressor on standardized
    features. Lambda is chosen by cross-validation over the training
    demonstrations (``folds``: the demonstration of each training frame; each
    demonstration is held out once). Labels are normalized by the training range.
    Returns the RMSE per label, the lambda and the RMSE of the mean baseline."""
    lo, hi = y_train.min(0), y_train.max(0)
    span = np.maximum(hi - lo, 1e-6)
    y_train, y_test = (y_train - lo) / span, (y_test - lo) / span

    def fit_predict(z_a, y_a, z_b, lam):
        mu, sd = z_a.mean(0), z_a.std(0) + 1e-6
        z_a, z_b = (z_a - mu) / sd, (z_b - mu) / sd
        # the dual form: there are fewer frames than features
        k = z_a @ z_a.T
        alpha = np.linalg.solve(k + lam * np.eye(len(k)), y_a - y_a.mean(0))
        return z_b @ (z_a.T @ alpha) + y_a.mean(0)

    def cv_error(lam):
        errors = []
        for demo in np.unique(folds):
            held = folds == demo
            pred = fit_predict(z_train[~held], y_train[~held], z_train[held], lam)
            errors.append(((pred - y_train[held]) ** 2).mean())
        return np.mean(errors)

    best = min(lambdas, key=cv_error)
    pred = fit_predict(z_train, y_train, z_test, best)
    return (np.sqrt(((pred - y_test) ** 2).mean(0)), best,
            np.sqrt(((y_train.mean(0) - y_test) ** 2).mean(0)))


def usefulness(data):
    """Normalized test RMSE (mean over the labels) of the ridge on VGG-19
    features, for the original frames and for each segmentation, and the mean
    baseline. Labels that do not move in training are left out.

    The three variants of rule 2 of PLAN-Norris.md: "original" (trained and
    tested on the original frames), "<method>" (segmented -> segmented) and
    "<method>->original" (trained on the segmented frames, tested on the
    original ones). Original -> segmented is not measured."""
    # no encoder is trained here, so the regressor may use sp_training as well
    train = np.isin(data["groups"], ["sp_training", "vp_training"])
    test = data["groups"] == "vp_testing"
    y = data["labels"]
    moving = (y[train].max(0) - y[train].min(0)) > 1e-3
    rows = {}
    for variant in SEGMENTED:
        images = data["images"] if variant == "original" else white_background(
            data["images"], data[f"mask_{variant}"])
        z_train, z_test = vgg_features(images[train]), vgg_features(images[test])
        rmse, lam, base = ridge_rmse(z_train, y[train][:, moving], z_test, y[test][:, moving],
                                     data["demos"][train])
        rows[variant] = {"rmse": rmse.mean(), "lambda": lam, "per_label": rmse}
        if variant != "original":
            z_test = vgg_features(data["images"][test])
            rmse, lam, _ = ridge_rmse(z_train, y[train][:, moving], z_test, y[test][:, moving],
                                      data["demos"][train])
            rows[f"{variant}->original"] = {"rmse": rmse.mean(), "lambda": lam, "per_label": rmse}
    rows["mean baseline"] = {"rmse": base.mean(), "lambda": None, "per_label": base}
    return rows


if __name__ == "__main__":
    names = sys.argv[1:] or CONFIG_NAMES
    for name in names:
        segment_config(name, log=lambda m: print(m, flush=True))


def cross_usefulness(source, target):
    """Train on the training frames of one configuration and test on the
    vp_testing frames of another configuration of the same pack, with the same
    labels (the simulator view dev039 and the physical view devR039 of the
    October AL5D pack record the same motion). The normalized RMSE, mean over
    the labels, for each segmentation applied to both."""
    train = np.isin(source["groups"], ["sp_training", "vp_training"])
    test = target["groups"] == "vp_testing"
    y_train, y_test = source["labels"][train], target["labels"][test]
    moving = (y_train.max(0) - y_train.min(0)) > 1e-3
    rows = {}
    for variant in SEGMENTED:
        def frames(data, rows_):
            images = data["images"][rows_]
            if variant == "original":
                return images
            return white_background(images, data[f"mask_{variant}"][rows_])
        rmse, lam, base = ridge_rmse(vgg_features(frames(source, train)), y_train[:, moving],
                                     vgg_features(frames(target, test)), y_test[:, moving],
                                     source["demos"][train])
        rows[variant] = {"rmse": rmse.mean(), "lambda": lam, "per_label": rmse}
    rows["mean baseline"] = {"rmse": base.mean(), "lambda": None, "per_label": base}
    return rows


METHOD_LABELS = {"original": "original", "median_bg": "median\nbackground",
                 "unet_al5d": "U-Net\n(AL5D)", "yolo_al5d": "YOLO26\n(AL5D)", "sam3": "SAM 3.1"}
METHOD_COLORS = {"median_bg": (255, 140, 0), "unet_al5d": (220, 20, 60), "yolo_al5d": (148, 0, 211),
                 "sam3": (0, 160, 255)}


def segmentation_sheet(name, data, n=6, seed=0, white=False):
    """The contact sheet of one configuration: n test frames (columns); the
    original and, for every method, the mask as an overlay (or, with white,
    the segmented frame on a white background). The foreground fraction and
    the IoU with SAM 3.1 are written under each frame."""
    import matplotlib.pyplot as plt
    test = np.flatnonzero(data["groups"] == "vp_testing")
    rng = np.random.default_rng(seed)
    pick = np.sort(rng.choice(test, size=min(n, len(test)), replace=False))
    rows = SEGMENTED
    fig, axes = plt.subplots(len(rows), len(pick), figsize=(1.7 * len(pick) + 0.9, 1.75 * len(rows)),
                             squeeze=False)
    for r, method in enumerate(rows):
        for c, i in enumerate(pick):
            ax = axes[r][c]
            image = data["images"][i]
            if method != "original":
                mask = data[f"mask_{method}"][i]
                image = (white_background(image[None], mask[None])[0] if white
                         else overlay(image, mask, METHOD_COLORS[method]))
                note = f"fg {mask.mean():.2f}"
                if method != "sam3":
                    note += f"  IoU {iou(mask[None], data['mask_sam3'][i][None])[0]:.2f}"
                ax.set_xlabel(note, fontsize=7)
            elif r == 0:
                ax.set_title(f"{data['demos'][i][-8:]}", fontsize=7)
            ax.imshow(image)
            ax.set_xticks([])
            ax.set_yticks([])
        axes[r][0].set_ylabel(METHOD_LABELS[method], rotation=0, ha="right", va="center", fontsize=9)
    fig.suptitle(f"{name}: {config(name)[1]}, camera {config(name)[2]} (vp_testing frames)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return fig
