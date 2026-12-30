"""Read the pair set: one row for each image, and which rows belong together."""

import itertools

import numpy as np
import pandas as pd

GROUPS = ["training", "validation", "testing"]
CHANGES = ["nothing", "cylinder removed", "cylinder moved", "robot moved"]
JOINTS = ["waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate", "gripper"]
# the same robot (Lotzi, 2026-12-30): the 6 angles together within 0.01 rad, the gripper (left finger) within 5 mm
ANGLES_TOLERANCE = 0.01
GRIPPER_TOLERANCE = 0.005
# the same position of the cylinder: the middles of the masks in the image of high resolution within 0.5 pixel
POSITION_TOLERANCE = 0.5


def same_robot(a, b):
    """a, b: the 6 angles and the gripper."""
    a, b = np.asarray(a), np.asarray(b)
    return np.abs(a[:6] - b[:6]).sum() <= ANGLES_TOLERANCE and abs(a[6] - b[6]) <= GRIPPER_TOLERANCE


def image_rows(demo, group, camera):
    """The rows of one demonstration of the pair set, for one image set.

    The images without the cylinder have the place None. In viewD they are cut at each of the
    places, so there is one row for each place, with the number of that place."""
    rows = []
    copies = {}
    for step in range(demo.metadata["maxsteps"]):
        a = demo.annotations[step]
        joints = demo.actions[step]["joint-position"]
        pose = (demo.demo, a["pair_index"], a["pose_index"])
        row = {"demo": demo.demo, "group": group, "pair": f"{demo.demo}_{a['pair_index']}",
               "pose": a["pose_index"], "present": a["cylinder"] is not None, "copy": 0,
               **{f"joint_{name}": joints[name] for name in JOINTS},
               **{f"gripper_{axis}": value for axis, value in zip("xyz", a["gripper"])}}
        path = demo.get_image_path(step, camera)
        if row["present"]:
            x, y, _ = a["cylinder"]
            rows.append({**row, "place": a["place_index"], "x": x, "y": y, "path": str(path)})
            continue
        row["copy"] = copies[pose] = copies.get(pose, -1) + 1
        for place in range(len(a["place"])) if camera == "viewD" else [-1]:
            name = f"viewD{place + 1}" if camera == "viewD" else camera
            rows.append({**row, "place": place, "x": np.nan, "y": np.nan,
                         "path": str(demo.get_image_path(step, name))})
    return rows


def load_pair_set(entries, camera):
    """entries: group -> [demonstration run, demonstration, camera]."""
    from demonstration.demonstration import Demonstration
    from exp_run_config import Config

    rows = []
    for group in GROUPS:
        for run, name, _ in entries[group]:
            demo = Demonstration(Config().get_experiment("demonstration", run), name)
            rows += image_rows(demo, group, camera)
    return pd.DataFrame(rows)


def load_demonstrations(entries, camera):
    """All the steps of the demonstrations: a table with one row for each, and the images
    [n, 3, 256, 256], uint8. entries: as for the pair set."""
    import torch
    from torchvision.transforms import ToTensor
    from demonstration.demonstration import Demonstration
    from exp_run_config import Config

    rows, images = [], []
    for group in GROUPS:
        for run, name, _ in entries[group]:
            demo = Demonstration(Config().get_experiment("demonstration", run), name)
            for step in range(demo.metadata["maxsteps"]):
                sensor_readings, _ = demo.get_image(step, camera=camera, transform=ToTensor())
                images.append((sensor_readings[0] * 255).round().byte().cpu())
                joints, cylinder = demo.actions[step]["joint-position"], demo.annotations[step]["cylinder"]
                position = demo.actions[step]["widowx-position"]
                rows.append({"demo": demo.demo, "group": group, "step": step, "held": cylinder["held"],
                             **{f"joint_{joint}": joints[joint] for joint in JOINTS},
                             **{f"end_effector_{axis}": position[axis] for axis in "xyz"},
                             **{f"cylinder_{axis}": cylinder["pose"][axis] for axis in "xyz"}})
    return pd.DataFrame(rows), torch.stack(images)


def example_rows(table, seed, count=8):
    """Row numbers of random testing images, for the sheets."""
    testing = np.flatnonzero(table.group == "testing")
    return np.sort(np.random.default_rng(seed).choice(testing, count, replace=False))


def change_pairs(table):
    """change -> [n, 2] row numbers of images which differ in this one thing."""
    table = table.reset_index(drop=True)
    result = {change: [] for change in CHANGES}
    for _, rows in table.groupby(["pair", "pose"], sort=True):
        present = rows[rows.present].sort_values("place")
        empty = {(row.place, row.copy): row.Index for row in rows[~rows.present].itertuples()}
        for place in sorted({place for place, _ in empty}):
            result["nothing"].append((empty[place, 0], empty[place, 1]))
        for row in present.itertuples():
            # viewD has an image without the cylinder for each place, the others one for all
            result["cylinder removed"].append((empty.get((row.place, 0), empty.get((-1, 0))), row.Index))
        result["cylinder moved"] += itertools.combinations(present.index, 2)
    for _, rows in table[table.present].groupby(["pair", "place"], sort=True):
        first, second = rows.sort_values("pose").index
        result["robot moved"].append((first, second))
    return {change: np.array(pairs) for change, pairs in result.items()}
