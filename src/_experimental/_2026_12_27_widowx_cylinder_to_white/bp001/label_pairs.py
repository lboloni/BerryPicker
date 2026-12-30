"""The labels of every image of the recorded pair set, from the images themselves (plan §6, "The labels").

SAM 3 finds the cylinder in the image of the camera of high resolution (for A to E) and of the wrist
camera (for F). Its mask, cut like the image of each set, gives the class of the cylinder (visible,
partly visible, not visible) and its position in the image. The fingers are projected from the true
pose of the gripper link. For each pair of poses: labels.json next to pair.json, and the masks
NN_high_mask.png and NN_wrist_mask.png. A pair which has its labels is skipped. In the normal venv:

    python label_pairs.py --out <directory of collect_pairs.py record> --sheet <path without extension>
"""

import argparse
import json
import pathlib
import sys
import time

import cv2
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "views")]

from make_views import CROP_B, CROP_C, FINGERS, SCALE, SIDE_D, SIDE_E, SIZE, SIZE_A, crop, project, resize
from pairs import same_robot

PROMPT = "red object"
THRESHOLD = 0.5  # of the score and of the mask
HALF = 0.5  # visible: the mask covers at least half of the whole cylinder
RADIUS, HEIGHT, CENTER_Z = 0.014, 0.0254, 0.0127
# the wrist camera in the frame of the gripper link (run_gazebo_views.py)
WRIST_OFFSET, WRIST_ROTATION, WRIST_FOV = np.array([0, 0, 0.075]), Rotation.from_euler("xyz", [0, 0.65, 0]), 1.4
FIXED = {"A": None, "B": CROP_B, "C": CROP_C}


class Camera:
    """A pinhole camera which looks along its x axis, as in Gazebo."""

    def __init__(self, position, rotation, fov, size):
        self.position, self.rotation, self.size = np.asarray(position), rotation, size
        self.focal = 0.5 / np.tan(fov / 2)

    def project(self, points):
        forward, left, up = self.rotation.inv().apply(np.atleast_2d(points) - self.position).T
        return self.size * (0.5 - self.focal * np.stack([left, up], axis=1) / forward[:, None])

    def at_height(self, pixel, height):
        """Where the ray through the pixel meets the height."""
        direction = self.rotation.apply([1, *((0.5 - np.asarray(pixel) / self.size) / self.focal)])
        return self.position + (height - self.position[2]) / direction[2] * direction


def camera_a():
    """The camera of A, which the camera of high resolution shares (cameras_views.sdf)."""
    from xml.etree import ElementTree
    model = ElementTree.parse(HERE.parent / "views" / "cameras_views.sdf").find("model")
    pose = np.array(model.find("pose").text.split(), dtype=float)
    return Camera(pose[:3], Rotation.from_euler("xyz", pose[3:]), float(model.find(".//horizontal_fov").text), SIZE_A)


def wrist_camera(gripper, orientation):
    rotation = Rotation.from_quat(orientation)
    return Camera(np.asarray(gripper) + rotation.apply(WRIST_OFFSET), rotation * WRIST_ROTATION, WRIST_FOV, 512)


def whole_area(camera, to_set, from_set, middle):
    """Pixels of the set which the whole cylinder would cover, standing where the ray through the
    middle of the mask meets the height of the middle of the cylinder."""
    center = camera.at_height(from_set(middle), CENTER_Z)
    angles = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    ring = np.stack([RADIUS * np.cos(angles), RADIUS * np.sin(angles), np.zeros_like(angles)], axis=1)
    outline = np.concatenate([center + ring + [0, 0, HEIGHT / 2], center + ring - [0, 0, HEIGHT / 2]])
    return float(ConvexHull(to_set(camera.project(outline))).volume)


def middle_of(mask):
    """(column, row) of the middle of a mask, or None."""
    rows, columns = np.nonzero(mask)
    return [float(columns.mean()), float(rows.mean())] if len(rows) else None


def label(mask, camera, to_set, from_set, fingers=None):
    """The labels of one image of a set. mask: 256x256 bool; fingers: their pixel in the set."""
    pixels, middle = int(mask.sum()), middle_of(mask)
    whole = whole_area(camera, to_set, from_set, np.array(middle)) if pixels else None
    kind = "not visible" if pixels == 0 else "visible" if pixels >= HALF * whole else "partly visible"
    result = {"class": kind, "pixels": pixels, "whole": whole, "position": middle}
    if fingers is not None:
        result |= {"fingers_visible": bool(0 <= fingers[0] < SIZE and 0 <= fingers[1] < SIZE),
                   "fingers": [float(v) for v in fingers]}
    return result


def crop_maps(center, side):
    """Pixels of A (512) to pixels of the set and back, for a crop of the camera of high resolution."""
    corner = np.round((np.asarray(center) - side / 2) * SCALE) / SCALE  # as crop() of make_views
    return lambda p: (p - corner) * SIZE / side, lambda p: p * side / SIZE + corner


def set_labels(high_mask, wrist_mask, situation, a, d_centers):
    """The labels of the sets A, B, C, E, F, and of D cut at each of the d_centers (pixels of A)."""
    fingers_a = project(np.array([np.asarray(situation["gripper"])
                                  + Rotation.from_quat(situation["gripper_orientation"]).apply(FINGERS)]))[0]
    cut = lambda center, side: crop(high_mask, center, side) >= 128
    sets = {"A": label(resize(high_mask) >= 128, a, lambda p: p * SIZE / SIZE_A, lambda p: p * SIZE_A / SIZE,
                       fingers_a * SIZE / SIZE_A)}
    for letter, (center, side) in (("B", CROP_B), ("C", CROP_C), ("E", (fingers_a, SIDE_E))):
        to_set, from_set = crop_maps(center, side)
        sets[letter] = label(cut(center, side), a, to_set, from_set, to_set(fingers_a))
    wrist = wrist_camera(situation["gripper"], situation["gripper_orientation"])
    sets["F"] = label(resize(wrist_mask) >= 128, wrist, lambda p: p * SIZE / 512, lambda p: p * 512 / SIZE)
    d = []
    for center, of in d_centers:
        to_set, from_set = crop_maps(center, SIDE_D)
        d.append({"center": [float(v) for v in center], "of": of,
                  **label(cut(center, SIDE_D), a, to_set, from_set, to_set(fingers_a))})
    return sets, d, fingers_a


class Segmenter:
    def __init__(self):
        import torch
        from transformers import Sam3Model, Sam3Processor
        self.torch = torch
        self.processor = Sam3Processor.from_pretrained("facebook/sam3")
        self.model = Sam3Model.from_pretrained("facebook/sam3").to("cuda").eval()

    def mask(self, image):
        """The union of the masks found, uint8 0 or 255, and the highest score (0 if none)."""
        from PIL import Image
        with self.torch.no_grad():
            inputs = self.processor(images=Image.fromarray(image[:, :, ::-1].copy()), text=PROMPT,
                                    return_tensors="pt").to("cuda")
            found = self.processor.post_process_instance_segmentation(
                self.model(**inputs), threshold=THRESHOLD, mask_threshold=THRESHOLD,
                target_sizes=inputs.get("original_sizes").tolist())[0]
        mask = np.zeros(image.shape[:2], np.uint8)
        if len(found["scores"]):
            mask[found["masks"].any(0).cpu().numpy()] = 255
        return mask, float(found["scores"].max()) if len(found["scores"]) else 0.0


def label_pair(directory, segmenter, a):
    """labels.json of one pair of poses. Returns the seconds of SAM 3 for each situation."""
    pair = json.loads((directory / "pair.json").read_text())
    situations = pair["situations"]
    masks, sam, seconds = [], [], []
    for number in range(len(situations)):
        started = time.monotonic()
        found = {}
        for camera in ("high", "wrist"):
            mask, score = segmenter.mask(cv2.imread(str(directory / f"{number:02d}_{camera}.png")))
            assert cv2.imwrite(str(directory / f"{number:02d}_{camera}_mask.png"), mask)
            found[camera] = mask, {"score": score, "pixels": int((mask > 0).sum()), "middle": middle_of(mask > 0)}
        seconds.append(time.monotonic() - started)
        masks.append((found["high"][0], found["wrist"][0]))
        sam.append({camera: value[1] for camera, value in found.items()})
    labels = []
    for number, situation in enumerate(situations):
        middle = sam[number]["high"]["middle"]
        if middle is not None:
            d_centers = [(np.array(middle) / SCALE, None)]
        else:
            # D without the cylinder: cut at the middle of the mask of each other image with the same robot
            d_centers = [(np.array(sam[k]["high"]["middle"]) / SCALE, k) for k, other in enumerate(situations)
                         if k != number and sam[k]["high"]["middle"] is not None
                         and same_robot(situation["joints"], other["joints"])]
        sets, d, fingers_a = set_labels(*masks[number], situation, a, d_centers)
        labels.append({"sam": sam[number], "fingers_A": [float(v) for v in fingers_a], "sets": sets, "D": d})
    (directory / "labels.json").write_text(json.dumps({"prompt": PROMPT, "threshold": THRESHOLD, "half": HALF,
                                                       "situations": labels}))  # last: complete
    return seconds


def label_all(out):
    """Every pair without labels.json. Returns the seconds of SAM 3 for each situation."""
    directories = [p.parent for p in sorted(out.glob("*/pair_*/pair.json")) if not (p.parent / "labels.json").exists()]
    if not directories:
        return []
    segmenter, a, seconds = Segmenter(), camera_a(), []
    for directory in directories:
        seconds += label_pair(directory, segmenter, a)
        print(f"{directory.parent.name} {directory.name}: {np.mean(seconds):.2f} s for a situation", flush=True)
    return seconds


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--sheet", type=pathlib.Path, required=True)
    args = parser.parse_args()
    seconds = label_all(args.out)
    if seconds:
        print(f"SAM 3: {np.mean(seconds):.2f} s for a situation, {len(seconds)} situations")
    import label_sheet
    label_sheet.make_sheet(args.out, args.sheet, np.mean(seconds) if seconds else None)


if __name__ == "__main__":
    main()
