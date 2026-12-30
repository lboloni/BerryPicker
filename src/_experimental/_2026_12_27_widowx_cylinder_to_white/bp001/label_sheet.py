"""The contact sheet of the labels of the pair set (plan §6, "The checks of the labels"): examples of the
three classes in all six sets, the number of images in each class, the ratio of the mask to the whole
area of the visible images, the masks in images recorded as put away, and the projection into F of the
recorded position against the middle of the mask."""

import json
import textwrap

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from label_pairs import SIDE_D, SIDE_E, camera_a, crop_maps, wrist_camera
from make_views import CROP_B, CROP_C, SIZE, crop, resize

SETS = "ABCDEF"
CLASSES = ["visible", "partly visible", "not visible"]
SMALL = 6


def situations(out):
    """One dict for each image of the recording, with its labels."""
    result = []
    for path in sorted(out.glob("*/pair_*/labels.json")):
        pair = json.loads((path.parent / "pair.json").read_text())
        for number, (situation, labels) in enumerate(zip(pair["situations"], json.loads(path.read_text())["situations"])):
            result.append({"directory": path.parent, "number": number, "situation": situation, "labels": labels})
    return result


def image_and_mask(row, letter, d=None):
    """The image of the set (RGB) and the mask cut in the same way."""
    directory, number = row["directory"], row["number"]
    read = lambda name: cv2.imread(str(directory / f"{number:02d}_{name}.png"))
    if letter == "F":
        return resize(read("wrist"))[..., ::-1], resize(cv2.imread(str(directory / f"{number:02d}_wrist_mask.png"), 0)) >= 128
    mask = cv2.imread(str(directory / f"{number:02d}_high_mask.png"), 0)
    if letter == "A":
        return resize(read("wide"))[..., ::-1], resize(mask) >= 128
    center, side = {"B": CROP_B, "C": CROP_C, "E": (row["labels"]["fingers_A"], SIDE_E),
                    "D": (d["center"] if d else None, SIDE_D)}[letter]
    return crop(read("high"), center, side)[..., ::-1], crop(mask, center, side) >= 128


def all_labels(rows):
    """(row, letter, label, d or None) for every image of every set; D once for each cut."""
    for row in rows:
        for letter in SETS:
            if letter == "D":
                for d in row["labels"]["D"]:
                    yield row, letter, d, d
            else:
                yield row, letter, row["labels"]["sets"][letter], None


def caption(fig, text, y):
    fig.text(0.01, y, "\n".join(textwrap.fill(line, 170) for line in text.split("\n")), fontsize=SMALL, va="bottom")


def examples(fig, labels):
    fig.suptitle("Examples of the three classes in the six sets: the first image of each class in the order of the "
                 "recording, with the outline of the mask", fontsize=8, x=0.01, ha="left")
    axes = fig.subplots(3, 6, gridspec_kw={"left": 0.08, "right": 0.99, "top": 0.88, "bottom": 0.06, "wspace": 0.05, "hspace": 0.25})
    for c, letter in enumerate(SETS):
        axes[0, c].set_title(letter, fontsize=7)
        for r, kind in enumerate(CLASSES):
            ax = axes[r, c]
            ax.set_xticks([]), ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(kind, fontsize=SMALL)
            found = next((x for x in labels if x[1] == letter and x[2]["class"] == kind), None)
            if found is None:
                ax.text(0.5, 0.5, "none", ha="center", va="center", fontsize=SMALL, transform=ax.transAxes)
                continue
            row, _, l, d = found
            image, mask = image_and_mask(row, letter, d)
            ax.imshow(image)
            if mask.any():
                ax.contour(mask, levels=[0.5], colors="cyan", linewidths=0.6)
            ratio = "" if l["whole"] is None else f", {l['pixels'] / l['whole']:.2f}"
            ax.set_xlabel(f"{row['directory'].parent.name[-8:]} {row['number']}{ratio}", fontsize=SMALL - 1, labelpad=1)


def counts(fig, labels, seconds):
    fig.suptitle("The number of images in each class, and the ratio of the mask to the whole area of the visible "
                 "images", fontsize=8, x=0.01, ha="left")
    ax = fig.add_axes([0.01, 0.12, 0.34, 0.7]); ax.axis("off")
    cells = [[letter] + [str(sum(1 for x in labels if x[1] == letter and x[2]["class"] == kind)) for kind in CLASSES]
             + [str(sum(1 for x in labels if x[1] == letter))] for letter in SETS]
    table = ax.table(cellText=cells, colLabels=["set", *CLASSES, "images"], loc="center", cellLoc="center")
    table.auto_set_font_size(False), table.set_fontsize(SMALL)
    axes = fig.subplots(1, 6, gridspec_kw={"left": 0.39, "right": 0.99, "top": 0.78, "bottom": 0.22, "wspace": 0.3})
    for ax, letter in zip(axes, SETS):
        ratios = [x[2]["pixels"] / x[2]["whole"] for x in labels if x[1] == letter and x[2]["class"] == "visible"]
        ax.hist(ratios, bins=np.linspace(0.5, 1.3, 33), color="0.4")
        ax.set_title(f"{letter}, median {np.median(ratios):.2f}" if ratios else letter, fontsize=SMALL)
        ax.tick_params(labelsize=SMALL - 1)
        ax.set_xlabel("mask / whole area", fontsize=SMALL - 1)
    caption(fig, "D has one image for each cut: the images without the cylinder in the image of high resolution are cut at "
                 "the middle of the mask of each other image with the same robot. "
                 + ("" if seconds is None else f"SAM 3: {seconds:.2f} s for a situation (two images)."), 0.0)


def put_away(fig, rows):
    away = [row for row in rows if row["situation"]["place_index"] is None]
    seen = [row for row in away if row["labels"]["sam"]["high"]["pixels"] > 0]
    fig.suptitle(f"Images recorded as put away: {len(away)}, of which {len(seen)} with a mask in the image of high "
                 "resolution; the first 8 of them, set A", fontsize=8, x=0.01, ha="left")
    axes = fig.subplots(1, 8, gridspec_kw={"left": 0.01, "right": 0.99, "top": 0.82, "bottom": 0.12, "wspace": 0.05})
    for ax, row in zip(axes, seen[:8] + [None] * 8):
        ax.set_xticks([]), ax.set_yticks([])
        if row is None:
            ax.axis("off")
            continue
        image, mask = image_and_mask(row, "A")
        ax.imshow(image)
        ax.contour(mask, levels=[0.5], colors="cyan", linewidths=0.6)
        ax.set_xlabel(f"{row['directory'].parent.name[-8:]} {row['number']}, {row['labels']['sets']['A']['class']}",
                      fontsize=SMALL - 1, labelpad=1)


def wrist(fig, rows):
    distances = []
    for row in rows:
        l, s = row["labels"]["sets"]["F"], row["situation"]
        if l["class"] == "visible" and s["place_index"] is not None:
            projected = wrist_camera(s["gripper"], s["gripper_orientation"]).project(s["cylinder"])[0] * SIZE / 512
            distances.append(np.linalg.norm(projected - l["position"]))
    fig.suptitle("F: the recorded position of the cylinder projected into the wrist camera, against the middle of the "
                 "mask, visible images", fontsize=8, x=0.01, ha="left")
    ax = fig.add_axes([0.06, 0.25, 0.4, 0.55])
    ax.hist(distances, bins=np.linspace(0, 40, 41), color="0.4")
    ax.set_xlabel("distance, pixels of the 256x256 image", fontsize=SMALL)
    ax.set_ylabel("images", fontsize=SMALL)
    ax.tick_params(labelsize=SMALL - 1)
    if distances:
        caption(fig, f"{len(distances)} images; median {np.median(distances):.1f} pixels, 90 % below "
                     f"{np.quantile(distances, 0.9):.1f}, largest {max(distances):.1f}. The recorded position does not "
                     "always belong to the image (plan §6).", 0.05)


def make_sheet(out, sheet, seconds):
    rows = situations(out)
    labels = list(all_labels(rows))
    plt.rcParams.update({"font.size": 7, "pdf.fonttype": 42})
    figure = plt.figure(figsize=(8.3, 11))
    parts = figure.subfigures(4, 1, height_ratios=[4.2, 2.2, 1.6, 1.8])
    examples(parts[0], labels)
    counts(parts[1], labels, seconds)
    put_away(parts[2], rows)
    wrist(parts[3], rows)
    sheet.parent.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        figure.savefig(f"{sheet}.{extension}", dpi=250)
    plt.close(figure)
    print(f"Contact sheet {sheet}: {len(rows)} situations")
