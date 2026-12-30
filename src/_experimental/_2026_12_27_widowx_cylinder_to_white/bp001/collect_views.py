"""Make the demopack with the six image sets from the 20 recorded demonstrations.

The demonstrations are recorded in the simulator by views/capture_views.py --episodes 20. Here
every step gets the images viewA to viewF, and the actions are interpolated to the times of the
images. No ROS needed:

    python collect_views.py --recordings <directory of capture_views.py>
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
SRC = HERE.parents[2]
sys.path[:0] = [str(SRC), str(SRC / "demonstration"), str(HERE.parent / "views"),
                str(HERE.parents[1] / "_2026_11_widowx_random_movement")]

import cv2
import yaml

from exp_run_config import Config
Config.PROJECTNAME = "BerryPicker"
from demonstration.demonstration import Demonstration
from make_views import SIZE, TITLES, recorded_views, recordings_and_demos
from pack_widowx_random import actions_at_image_times

PACK = "widowx-cylinder-white-area-views"
RUN = "widowx_cylinder_on_white_area_gazebo_views"
CAMERAS = [f"view{letter}" for letter in TITLES]


def write_pack_yaml(name, text):
    """The new directory of a demopack with its exp/run; the cameras are the image sets."""
    target = pathlib.Path(Config()["demopacks_path"], name).expanduser()
    target.mkdir()
    size = {"fps": 10, "width": SIZE, "height": SIZE}
    with open(target / f"{name}.yaml", "w") as f:
        f.write(f"# {text}\n")
        yaml.dump({"name": name, "cameras": {camera: dict(size) for camera in CAMERAS}}, f,
                  sort_keys=False)
    return target


def add_demonstration(directory, demo, target):
    """The demonstration with the six image sets as videos, in the pack."""
    exp = Config().get_experiment("demonstration", RUN)
    source = Demonstration(exp, demo.name)  # metadata, actions and annotations of the recording
    source.metadata.update(yaml.safe_load((demo / "_metadata.yaml").read_text()))
    source.actions = yaml.load((demo / "_action.yaml").read_text(), yaml.CSafeLoader)
    source.annotations = yaml.load((demo / "_annotation.yaml").read_text(), yaml.CSafeLoader)
    source.actions = actions_at_image_times(source.actions, source.annotations)
    source.demo_dir = target / demo.name
    source.demo_dir.mkdir()
    for step, (views, cylinder, fingers) in enumerate(recorded_views(directory, demo)):
        for letter, view in views.items():
            path = source.get_image_path(step, f"view{letter}")
            assert cv2.imwrite(str(path), view, [cv2.IMWRITE_JPEG_QUALITY, 100])
        # in the pixels of the 512x512 image of A
        source.annotations[step]["crop_centers"] = {
            "viewD": [float(value) for value in cylinder], "viewE": [float(value) for value in fingers]}
    source.metadata["cameras"] = CAMERAS
    source.move_to_video(delete_img_files=True)
    return demo.name, source.metadata["seed"], source.metadata["maxsteps"]


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recordings", type=pathlib.Path, required=True)
    args = parser.parse_args()
    demos = recordings_and_demos(args.recordings)
    assert len(demos) == 20
    text = ("Scripted demonstrations of the WidowX 250s in Gazebo: put the red cylinder on the white "
            "area, in the six image sets A to F of the report BP-001")
    target = write_pack_yaml(PACK, text)
    with ProcessPoolExecutor(10) as pool:
        rows = list(pool.map(add_demonstration, *zip(*demos), [target] * len(demos)))
    lines = "\n".join(f"| {name} | {seed} | {steps} |" for name, seed, steps in rows)
    (target / "README.md").write_text(
        f"# {PACK}\n\n{text}. One step for each image of the camera, 10 per second.\n\n"
        "Cameras: viewA wide, viewB robot range, viewC white area, viewD centered on the cylinder, "
        "viewE centered on the gripper, viewF on the wrist. The annotation crop_centers has the "
        "centers of viewD and viewE, in the pixels of the 512x512 image of A. The actions are "
        "interpolated to the times of the images. gripper is the finger position (m).\n\n"
        f"| Demonstration | Seed | Steps |\n|---|---|---|\n{lines}\n")
    print(f"{len(rows)} demonstrations, {sum(row[2] for row in rows)} steps in {target}")


if __name__ == "__main__":
    main()
