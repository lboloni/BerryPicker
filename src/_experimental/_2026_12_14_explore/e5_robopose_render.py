"""Step E5, the RoboPose check, part 2 (RoboPose environment).

Loads the URDF written by e5_export_frames.py through RoboPose's own robot loading
(robopose.datasets.urdf_dataset.OneUrdfDataset, given to BulletSceneRenderer through
robopose.datasets.datasets_cfg.make_urdf_dataset, which knows only its own robots and is
extended here by one entry per new label), renders it with RoboPose's renderer
(robopose.rendering.bullet_scene_renderer.BulletSceneRenderer, the scene renderer of
its evaluation) in the labelled pose with the fitted camera, and computes the IoU of the
rendered mask (pixels of a body, mask_int >= 0) with the frame's fixed offline mask, both at
128 x 128 (the rendering at the frames' original aspect, resized as the packs were).
Usage: CUDA_VISIBLE_DEVICES=<gpu> python e5_robopose_render.py <runs/robopose_e5> [--cpu]
Prints one line per configuration and writes iou_robopose.npy and one PNG per frame.
"""
import pathlib
import sys

import cv2
import numpy as np

import robopose.datasets.datasets_cfg as dcfg
from robopose.datasets.urdf_dataset import OneUrdfDataset

root = pathlib.Path(sys.argv[1])
gpu = "--cpu" not in sys.argv
_orig = dcfg.make_urdf_dataset


def make_urdf_dataset(ds_name):
    if (root / ds_name / "robot.urdf").exists():
        return OneUrdfDataset((root / ds_name / "robot.urdf").as_posix(), label=ds_name)
    return _orig(ds_name)


dcfg.make_urdf_dataset = make_urdf_dataset
import robopose.rendering.bullet_scene_renderer as bsr  # noqa: E402
bsr.make_urdf_dataset = make_urdf_dataset

for config in ["so101-side", "g1"]:
    f = np.load(root / config / "frames.npz")
    renderer = bsr.BulletSceneRenderer(urdf_ds=config, background_color=(0, 0, 0), gpu_renderer=gpu)
    size, h, w = int(f["size"]), int(f["h"]), int(f["w"])
    ious = []
    for i in range(len(f["q"])):
        joints = {n: float(v) for n, v in zip(f["joint_names"], f["q"][i])}
        obs = renderer.render_scene([dict(name=config, TWO=f["TWO"][i], joints=joints)],
                                    [dict(K=f["K"], TWC=f["TWC"][i], resolution=(w, h))])[0]
        sil = cv2.resize((obs["mask_int"] >= 0).astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST).astype(bool)
        t = f["mask"][i]
        ious.append((sil & t).sum() / max((sil | t).sum(), 1))
        cv2.imwrite(str(root / config / f"frame{i}.png"),
                    np.concatenate([sil * 255, t * 255, (sil ^ t) * 255], 1).astype(np.uint8))
    np.save(root / config / "iou_robopose.npy", np.array(ious))
    print(config, "renderer", "gpu" if gpu else "cpu", "IoU RoboPose", np.round(ious, 3),
          "IoU MuJoCo", np.round(f["iou_mujoco"], 3))
    renderer.disconnect()
