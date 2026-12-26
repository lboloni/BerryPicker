"""Make the demopacks widowx-random-real and widowx-random-gazebo from the two datasets.

The demonstrations are copied, with one change: the images of a step are older than the
joints measured in the same step (about 0.1 s), so the action of a step in the pack is the
measured position interpolated to the time when its images were taken. The state as it was
measured remains in the annotation. The recordings are not changed.

    python pack_widowx_random.py real
    python pack_widowx_random.py gazebo
"""

import argparse
import pathlib
import shutil
import sys

sys.path.append(str(pathlib.Path(__file__).resolve().parents[2]))

import numpy as np
import yaml

from exp_run_config import Config
Config.PROJECTNAME = "BerryPicker"

DESCRIPTION = {
    "real": "Random movement of the WidowX 250s, the real arm on glassy (2026-12-26), "
            "front and side camera. The front camera cuts off part of the gripper in about 15 % of the steps.",
    "gazebo": "Random movement of the WidowX 250s in Gazebo (2026-12-26), with the seeds of "
              "widowx-random-real and two virtual cameras placed like its real ones.",
}

# The arm of Gazebo and its images follow the recorded joints with this delay (s), besides
# the recorded age of the images. Measured from the outline of the arm in the images.
GAZEBO_DELAY = 0.06


def image_time(annotation):
    """When the images of the step were taken, on the clock of the robot state: the mean of
    the two cameras, which differ by a few hundredths of a second."""
    if "cameras" in annotation:
        return np.mean(list(annotation["cameras"]["capture_time"].values()))
    ages = [view["age"] for view in annotation["gazebo_cameras"]["views"].values()]
    return annotation["widowx"]["timestamp"] - np.mean(ages) - GAZEBO_DELAY


def actions_at_image_times(actions, annotations):
    """The actions interpolated to the image times. Before the first step the arm stands still."""
    measured = [annotation["widowx"]["timestamp"] for annotation in annotations]
    taken = [image_time(annotation) for annotation in annotations]
    columns = {
        key: {field: np.interp(taken, measured, [action[key][field] for action in actions])
              for field in actions[0][key]}
        for key in actions[0]
    }
    return [{key: {field: float(values[i]) for field, values in fields.items()}
             for key, fields in columns.items()} for i in range(len(actions))]


def make_pack(kind):
    exp = Config().get_experiment("demonstration", f"_experimental_widowx_random_{kind}")
    name = f"widowx-random-{kind}"
    target = pathlib.Path(Config()["demopacks_path"], name).expanduser()
    target.mkdir()
    ranges, seeds, steps = {}, [], 0
    for source in sorted(path for path in exp.data_dir().iterdir() if path.is_dir()):
        shutil.copytree(source, target / source.name)
        with open(source / "_action.yaml") as f:
            actions = yaml.load(f, Loader=yaml.CSafeLoader)
        with open(source / "_annotation.yaml") as f:
            annotations = yaml.load(f, Loader=yaml.CSafeLoader)
        actions = actions_at_image_times(actions, annotations)
        with open(target / source.name / "_action.yaml", "w") as f:
            yaml.dump(actions, f, Dumper=yaml.CSafeDumper)
        seeds.append(annotations[0]["automove"]["random_seed"])
        steps += len(actions)
        for joint in actions[0]["joint-position"]:
            values = [action["joint-position"][joint] for action in actions]
            low, high = ranges.get(joint, (values[0], values[0]))
            ranges[joint] = (min(low, *values), max(high, *values))
    with open(target / f"{name}.yaml", "w") as f:
        f.write(f"# {DESCRIPTION[kind]}\n")
        yaml.dump({"name": name, "robot_exp": "robot_widowx_joints", "robot_run": "wx250s_4dof",
                   "cameras": exp["cameras"]}, f, sort_keys=False)
    with open(target / "dataset_info.yaml", "w") as f:
        yaml.dump({joint: {"min": low, "max": high} for joint, (low, high) in ranges.items()}, f)
    with open(target / "README.md", "w") as f:
        f.write(f"""# {name}

{DESCRIPTION[kind]}

{len(seeds)} demonstrations, {steps} steps at 10 Hz, 512x512 video. Seeds, in the order of the demonstrations: {', '.join(map(str, seeds))}.

- Action `joint-position`: the measured joints (rad) and `gripper` (finger position, m). Ranges: `dataset_info.yaml`. Robot for the training: `robot_widowx_joints/wx250s_4dof` of BerryPicker. The gripper opens and closes; `forearm_roll` and `wrist_rotate` hardly move.
- Action `widowx-position`: the measured pose of the gripper (m, rad).
- Both are interpolated to the time when the images of the step were taken. The state at the time of the step, the command and the times are in `_annotation.yaml`.

Made by `src/_experimental/_2026_11_widowx_random_movement/pack_widowx_random.py` of BerryPicker.
""")
    shutil.make_archive(str(target), "zip", target.parent, target.name)
    print(f"{target}: {len(seeds)} demonstrations, {steps} steps")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("kind", choices=sorted(DESCRIPTION))
    make_pack(parser.parse_args().kind)
