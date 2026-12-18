"""render_twin.py (PLAN-Norris-2026-12-18-Weekend, section 4.5): E3, the twins of panda, so101-side, koch-laptop and
aloha-high: the real joint labels of every frame replayed in the Menagerie model with the camera fitted to the
dataset (robot_segmentation/extension: robots.Robot, <robot_segmentation_work>/extension/<config>/camera.yaml, its
aspect and per-joint offsets), the same frames, demonstrations and split as the real pack (transform_pack.write_pack).

- <config>-twin: the robot on plain white;
- <config>-twinbg: the robot on the median background of its demonstration (every 10th frame of the demonstration
  in the `-background` pack, where the robot is painted out).

The fit is poor for koch-laptop (held-out IoU 0.37) and aloha-high (0.43): their twins are made anyway and the
registry notes it.

usage: python render_twin.py <config> <twin|twinbg> [--gpu N]"""
import os
import pathlib
import sys

if "--gpu" in sys.argv:
    os.environ["MUJOCO_EGL_DEVICE_ID"] = sys.argv[sys.argv.index("--gpu") + 1]
os.environ.setdefault("MUJOCO_GL", "egl")
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2] / "robot_segmentation" / "extension"))
import transform_pack as tp  # noqa: E402
from robots import Robot  # noqa: E402

FITS = pathlib.Path("/mnt/vm_external_10TB/robi/berry_things/BerryPicker-Flows/robot_segmentation_work/extension")
TWINS = ["panda", "so101-side", "koch-laptop", "aloha-high"]
VARIANTS = ["twin", "twinbg"]
WHITE = 255


def fitted(config):
    cam = yaml.safe_load(open(FITS / config / "camera.yaml"))
    robot = Robot(config)
    robot.set_camera(cam["camera"])
    offsets = np.array(cam["offsets"]) if cam.get("offsets") else None
    return robot, cam, offsets


def demo_background(config, demo):
    """the median of every 10th frame of the demonstration in the -background pack (BGR)"""
    c = tp.config(config)
    video = tp.PACKS / (pathlib.Path(c["pack"]).name + "-background") / demo / f"video_{c['camera']}.mp4"
    cap, frames, k = cv2.VideoCapture(str(video)), [], 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        if k % 10 == 0:
            frames.append(cv2.resize(bgr, (tp.SIZE, tp.SIZE), interpolation=cv2.INTER_AREA))
        k += 1
    return np.median(np.stack(frames), axis=0).astype(np.uint8)


def twin_frame(robot, cam, offsets, label, background):
    """the model at the label through the fitted camera, on the background (BGR, SIZE x SIZE)"""
    robot.set_pose(robot.angles(label, offsets))
    rgb, ids = robot.colors(tp.SIZE, cam["aspect"])
    out = background.copy()
    out[ids >= 0] = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)[ids >= 0]
    return out


def make(config, variant):
    robot, cam, offsets = fitted(config)

    def frame_fn(demo_dir, index):
        acts = yaml.load(open(demo_dir / "_action.yaml"), Loader=yaml.UnsafeLoader)
        labels = [a["joint-position"] for a in acts]
        bg = (np.full((tp.SIZE, tp.SIZE, 3), WHITE, np.uint8) if variant == "twin"
              else demo_background(config, demo_dir.name))
        return lambda bgr, k: twin_frame(robot, cam, offsets, labels[min(k, len(labels) - 1)], bg)

    info = {"twin": {"variant": variant, "model": robot.r["xml"], "camera_fit": str(FITS / config / "camera.yaml"),
                     "heldout_iou": round(float(cam["heldout_iou"]), 3), "aspect": cam["aspect"],
                     "background": "white" if variant == "twin" else "median of every 10th frame of the demonstration "
                                                                     "in the -background pack"}}
    comment = (f"# E3 of PLAN-Norris-2026-12-18-Weekend (section 4.5): the twin of {config} ({variant}).\n"
               "# Labels, demonstrations and split are the parent's; the frames are the Menagerie model at the labels,\n"
               "# rendered by BerryPicker src/_experimental/_2026_12_18_norris_04/render_twin.py.\n")
    return tp.write_pack(config, f"{config}-{variant}", frame_fn, info, comment)


if __name__ == "__main__":
    print(make(sys.argv[1], sys.argv[2]))
