"""Read the pair set: one row for each image, with its labels (label_pairs.py), and the pairs of
images which differ in one thing. Everything comes from the labels and the true joints, nothing from
pose_index, pair_index or place_index, nor from the recorded position of the cylinder."""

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
SCALE = 4  # pixels of the image of high resolution for one pixel of A (make_views.py)


def same_robot(a, b):
    """a, b: the 6 angles and the gripper."""
    a, b = np.asarray(a), np.asarray(b)
    return np.abs(a[:6] - b[:6]).sum() <= ANGLES_TOLERANCE and abs(a[6] - b[6]) <= GRIPPER_TOLERANCE


def _row(demo, group, step, camera, label):
    a = demo.annotations[step]
    joints = demo.actions[step]["joint-position"]
    middle = a["sam"]["high"]["middle"]
    fingers = label.get("fingers")
    return {"demo": demo.demo, "group": group, "pair": f"{demo.demo}_{a['pair_index']}", "pose": a["pose_index"],
            "step": step, "video": str(demo.get_video_path(camera)), "class": label["class"],
            "visible": label["class"] == "visible",
            "col": np.nan if label["position"] is None else label["position"][0],
            "row": np.nan if label["position"] is None else label["position"][1],
            "fingers_visible": label.get("fingers_visible", False),
            "fingers_col": np.nan if fingers is None else fingers[0], "fingers_row": np.nan if fingers is None else fingers[1],
            "high_col": np.nan if middle is None else middle[0], "high_row": np.nan if middle is None else middle[1],
            "of": -1, "crop_col": np.nan, "crop_row": np.nan,
            **{f"joint_{name}": joints[name] for name in JOINTS}}


def image_rows(demo, group, camera):
    """The rows of one demonstration of the pair set, for one image set. In viewD an image without
    the cylinder in the image of high resolution has one row for each of its cuts (viewD1, ...)."""
    rows = []
    for step in range(demo.metadata["maxsteps"]):
        a = demo.annotations[step]
        if camera != "viewD":
            rows.append(_row(demo, group, step, camera, a["labels"][camera[-1]]))
            continue
        for d, name in ([(a["viewD"], "viewD")] if a["viewD"] else []) + [(c, c["camera"]) for c in a["viewD_cuts"]]:
            rows.append({**_row(demo, group, step, name, d), "of": d["of"] if d["of"] is not None else -1,
                         "crop_col": d["center"][0], "crop_row": d["center"][1]})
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


def kind(a, b, joints_a, joints_b):
    """The change between two rows (named tuples) of the same pair of poses, or None."""
    if (a.of >= 0 or b.of >= 0) and np.hypot(a.crop_col - b.crop_col, a.crop_row - b.crop_row) > POSITION_TOLERANCE / SCALE:
        return None  # a cut of D pairs only with an image cut at the same place
    if same_robot(joints_a, joints_b):
        robot = "same"
    elif a.pose != b.pose:
        robot = "moved"
    else:
        return None  # the same pose, but the robot not the same
    near = np.hypot(a.high_col - b.high_col, a.high_row - b.high_row) <= POSITION_TOLERANCE
    same_cylinder = (not a.visible and not b.visible) or (a.visible and b.visible and near)
    if robot == "moved":
        return "robot moved" if same_cylinder else None
    if same_cylinder:
        return "nothing"
    return "cylinder moved" if a.visible and b.visible else "cylinder removed"


def change_pairs(table):
    """change -> [n, 2] row numbers of images which differ in this one thing. Partly visible images are
    left out. In "cylinder removed" the image without the cylinder is first; in "robot moved" the first pose."""
    table = table.reset_index(drop=True)
    joints = table[[f"joint_{name}" for name in JOINTS]].to_numpy(float)
    result = {change: [] for change in CHANGES}
    for _, rows in table[table["class"] != "partly visible"].groupby("pair", sort=True):
        for a, b in itertools.combinations(rows.itertuples(), 2):
            change = kind(a, b, joints[a.Index], joints[b.Index])
            if change is None:
                continue
            first, second = a, b
            if (change == "cylinder removed" and a.visible) or (change == "robot moved" and a.pose > b.pose):
                first, second = b, a
            result[change].append((first.Index, second.Index))
    return {change: np.array(pairs, dtype=int).reshape(-1, 2) for change, pairs in result.items()}
