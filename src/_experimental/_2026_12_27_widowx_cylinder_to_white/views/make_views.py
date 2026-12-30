"""Make the image sets A to F from the recordings of capture_views.py, and their contact sheet.

A  the fixed camera, as in the demonstrations
B  a fixed crop with the movement range of the robot
C  a fixed crop with the white area and all the positions of the cylinder
D  a moving crop centered on the cylinder
E  a moving crop centered on the gripper
F  the camera on the wrist

B to E are cut from the camera of high resolution, which has the view of A. The images are
256x256, one of each set for each step of the task: <directory>/sets/<set>/<seed>_<step>.png

    python make_views.py --recordings <directory> --sheet <path without extension>
"""

import argparse
import json
import pathlib
import random
from xml.etree import ElementTree

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation

from capture_views import PERIOD, image_times, step_times

SIZE = 256
SIZE_A = 512  # of the fixed camera
SEED = 73017
SCALE = 4  # pixels of the high resolution camera for one pixel of A
# center (column, row) and side in the pixels of A, from the 20 scripted demonstrations: the robot
# is in columns 199 to 379, rows 169 to 353; the area and the centers of the cylinder are in
# columns 279 to 398, rows 267 to 351
CROP_B = (289, 261), 224
CROP_C = (337, 308), 132
SIDE_D = 64
SIDE_E = 80
FINGERS = [0.066, 0, 0]  # the center of the end effector in the frame of the gripper link
TITLES = {"A": "wide", "B": "robot range", "C": "white area", "D": "cylinder", "E": "gripper",
          "F": "wrist camera"}


def project(points):
    """[n, (column, row)] in the pixels of A."""
    model = ElementTree.parse(pathlib.Path(__file__).with_name("cameras_views.sdf")).find("model")
    pose = np.array(model.find("pose").text.split(), dtype=float)
    focal = 0.5 / np.tan(float(model.find(".//horizontal_fov").text) / 2)
    forward, left, up = Rotation.from_euler("xyz", pose[3:]).inv().apply(points - pose[:3]).T
    return SIZE_A * (0.5 - focal * np.stack([left, up], axis=1) / forward[:, None])


def pose_at(poses, time):
    """The position and the orientation published nearest to the time."""
    poses = np.array(poses)
    nearest = poses[np.abs(poses[:, 0] - time).argmin()]
    assert abs(nearest[0] - time) < 0.03
    return nearest[1:4], Rotation.from_quat(nearest[4:])


def resize(image):
    return cv2.resize(image, (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def crop(image, center, side):
    column, row = np.round((np.array(center) - side / 2) * SCALE).astype(int)
    side *= SCALE
    assert min(column, row) >= 0 and max(column, row) + side <= len(image)
    return resize(image[row:row + side, column:column + side])


def image_at(images, time):
    """The image of a camera which belongs to the step, and its own time."""
    nearest = min(images, key=lambda t: abs(t - time))
    assert abs(nearest - time) <= PERIOD / 2
    return cv2.imread(str(images[nearest])), nearest


def cut_views(wide, high, wrist, cylinder, gripper, orientation):
    """The images of all the sets, and the pixels of the cylinder and of the fingers in A.
    cylinder, gripper: true positions; orientation: of the gripper link."""
    cylinder, fingers = project(np.array([cylinder, gripper + orientation.apply(FINGERS)]))
    views = {"A": resize(wide), "B": crop(high, *CROP_B), "C": crop(high, *CROP_C),
             "D": crop(high, cylinder, SIDE_D), "E": crop(high, fingers, SIDE_E),
             "F": resize(wrist)}
    return views, cylinder, fingers


def recorded_views(directory, demo):
    """The result of cut_views for every step of a recorded demonstration."""
    poses = json.loads((directory / "poses.json").read_text())
    wide, high, wrist = (image_times(directory, name) for name in ("wide", "high", "wrist"))
    for time in step_times(demo):
        image, image_time = image_at(high, time)
        yield cut_views(image_at(wide, time)[0], image, image_at(wrist, time)[0],
                        pose_at(poses["cylinder"], image_time)[0], *pose_at(poses["gripper"], image_time))


def recordings_and_demos(recordings):
    """The pairs (directory of the images, directory of the demonstration)."""
    demos = sorted(recordings.glob("demonstrations/demonstration/*/2*"))
    return list(zip(sorted(recordings.glob("seed_*")), demos, strict=True))


def make_sets(recordings):
    """Write the images of all the steps, return the names and the pixels of the cylinder."""
    names, cylinders = [], []
    for letter in TITLES:
        (recordings / "sets" / letter).mkdir(parents=True, exist_ok=True)
    for directory, demo in recordings_and_demos(recordings):
        for step, (views, cylinder, _) in enumerate(recorded_views(directory, demo)):
            names.append(f"{directory.name}_{step:05d}")
            for letter, view in views.items():
                cv2.imwrite(str(recordings / "sets" / letter / f"{names[-1]}.png"), view)
            cylinders.append(cylinder)
    return names, np.array(cylinders)


def make_sheet(recordings, names, sheet, columns=10):
    """Rows: the sets. Columns: the same random moments for all the sets."""
    chosen = sorted(random.Random(SEED).sample(names, columns))
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42})
    fig, axes = plt.subplots(len(TITLES), columns, figsize=(columns, len(TITLES) + 0.2))
    for row, (letter, title) in zip(axes, TITLES.items()):
        for ax, name in zip(row, chosen):
            ax.imshow(cv2.imread(str(recordings / "sets" / letter / f"{name}.png"))[..., ::-1])
            ax.set(xticks=[], yticks=[])
            ax.spines[:].set_visible(False)
        row[0].set_ylabel(f"{letter}: {title}")
    for ax, number in zip(axes[0], range(1, columns + 1)):
        ax.set_title(str(number), fontsize=8, pad=2)
    fig.subplots_adjust(0.03, 0.005, 0.995, 0.97, 0.04, 0.04)
    for extension in ("pdf", "png"):
        fig.savefig(f"{sheet}.{extension}", dpi=400)
    return chosen


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recordings", type=pathlib.Path, required=True)
    parser.add_argument("--sheet", type=pathlib.Path, required=True)
    args = parser.parse_args()
    names, cylinders = make_sets(args.recordings)
    print(f"{len(names)} steps; the cylinder in the pixels of A: columns "
          f"{cylinders[:, 0].min():.0f} to {cylinders[:, 0].max():.0f}, rows "
          f"{cylinders[:, 1].min():.0f} to {cylinders[:, 1].max():.0f}")
    print("in the sheet:", *make_sheet(args.recordings, names, args.sheet))


if __name__ == "__main__":
    main()
