"""The demopack sim2ucftransform: the AL5D simulator views made to look like the real cameras.

From al5d-simandreal-random-video (October 2025, 10 demonstrations), sim view dev082 becomes
camera dev2 and sim view dev084 camera dev3, the cameras of the real March 2025 pack
random-both-cameras-video. Each frame goes through the cheap transform of cheap_transform.py,
variant "B real background, hist", fitted once per camera on the 5 fit frame pairs (FIT) exactly
as evaluated in similar_al5d.md: zoom, roll and crop; the real median background pasted through
the sim mask; the colour lookup table on the robot; the unsharp mask; Gaussian noise (seeded per
demonstration and camera). The actions and annotations are copied unchanged.

Writes <packs>/sim2ucftransform/<demo>/{video_dev2.mp4, video_dev3.mp4, _action.yaml,
_annotation.yaml, _metadata.yaml}, sim2ucftransform.yaml and transform_<cam>.npz (the fitted
parameters).
"""
import csv
import pathlib
import shutil
import sys

import cv2
import numpy as np
import yaml

from build_masks import sim_mask
from cheap_transform import FIT, Cheap

PACKS = pathlib.Path("/mnt/vm_external_10TB/robi/berry_things/BerriPicker_Demopacks/ProprioTransfer")
SOURCE = PACKS / "al5d-simandreal-random-video"
CAMERAS = {"dev2": "dev082", "dev3": "dev084"}       # real camera: the sim view made to look like it
NAME = "sim2ucftransform"


def main(work):
    here = pathlib.Path(__file__).parent
    z = np.load(pathlib.Path(work) / "masks.npz")
    views = list(z["views"])
    sim_rgb, sim_m = z["sim_rgb"][FIT], z["sim_mask"][FIT]
    out = PACKS / NAME
    out.mkdir()
    transforms = {}
    for cam, view in CAMERAS.items():
        r = next(r for r in csv.DictReader(open(here / f"best_{cam}.csv")) if r["view"] == view)
        T = (float(r["crop_cx"]), float(r["crop_cy"]), float(r["crop_side"]), float(r["roll"]))
        vi = views.index(view)
        real, rmask = z[f"rgb_{cam}"][FIT], z[f"mask_{cam}"][FIT] > 0
        t = Cheap(T, True, "hist").fit(real, rmask, sim_rgb[:, vi], sim_m[:, vi])
        transforms[cam] = t
        np.savez_compressed(out / f"transform_{cam}.npz", source_view=view, crop_cx_cy_side_roll=np.array(T),
                            lut_rgb=t.table, background_rgb=t.bg.astype(np.uint8), sharpness=np.array(t.sharp, object),
                            noise_std=t.noise, fit_frames=np.array([str(s) for s in z["real"][FIT]]))
        print(cam, "<-", view, "zoom", r["zoom"], "roll", r["roll"], "sharpness", t.sharp, "noise", round(t.noise, 2))
    demos = sorted(d for d in SOURCE.iterdir() if d.is_dir())
    for di, d in enumerate(demos):
        o = out / d.name
        o.mkdir()
        for f in ("_action.yaml", "_annotation.yaml"):
            shutil.copy(d / f, o / f)
        n = None
        for ci, (cam, view) in enumerate(CAMERAS.items()):
            rng = np.random.default_rng(1000 * di + ci)
            cap = cv2.VideoCapture(str(d / f"video_{view}.mp4"))
            w = cv2.VideoWriter(str(o / f"video_{cam}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (256, 256))
            k = 0
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                w.write(cv2.cvtColor(transforms[cam](img, sim_mask(img), rng), cv2.COLOR_RGB2BGR))
                k += 1
            w.release()
            assert n in (None, k), (d.name, n, k)
            n = k
        yaml.safe_dump({"cameras": list(CAMERAS), "maxsteps": n, "stored_as_images": False, "stored_as_video": True},
                       open(o / "_metadata.yaml", "w"), sort_keys=False)
        print(d.name, n, "frames", flush=True)
    pack = {"name": NAME,
            "cameras": {c: {"fps": 10, "width": 256, "height": 256} for c in CAMERAS},
            "robot_exp": "robot_al5d", "robot_run": "position_controller_00"}
    with open(out / f"{NAME}.yaml", "w") as f:
        f.write("# The AL5D simulator views of al5d-simandreal-random-video (October 2025) made to look like the real\n"
                "# cameras of random-both-cameras-video (March 2025): sim dev082 -> dev2, sim dev084 -> dev3, by the\n"
                "# cheap transform of BerryPicker src/_experimental/_2026_12_17_al5d_views/ (similar_al5d.md,\n"
                "# make_sim2ucf_pack.py); fitted parameters in transform_<cam>.npz. Actions copied unchanged.\n")
        yaml.safe_dump(pack, f, sort_keys=False)


if __name__ == "__main__":
    main(sys.argv[1])
