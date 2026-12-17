"""The demopack sim2ucftransform: the AL5D simulator views framed like the real cameras.

From al5d-simandreal-random-video (October 2025, 10 demonstrations), sim view dev082 becomes
camera dev2 and sim view dev084 camera dev3, the cameras of the real March 2025 pack
random-both-cameras-video. Each frame gets only the geometric transform of best_<cam>.csv:
zoom, roll and crop (to_real of render_examples.py, bilinear). No segmentation, mask, colour,
sharpness or noise. The actions and annotations are copied unchanged.

Writes <packs>/sim2ucftransform/<demo>/{video_dev2.mp4, video_dev3.mp4, _action.yaml,
_annotation.yaml, _metadata.yaml} and sim2ucftransform.yaml, which records the transforms.
"""
import csv
import pathlib
import shutil

import cv2
import yaml

from render_examples import to_real

PACKS = pathlib.Path("/mnt/vm_external_10TB/robi/berry_things/BerriPicker_Demopacks/ProprioTransfer")
SOURCE = PACKS / "al5d-simandreal-random-video"
CAMERAS = {"dev2": "dev082", "dev3": "dev084"}       # real camera: the sim view framed like it
NAME = "sim2ucftransform"


def main():
    here = pathlib.Path(__file__).parent
    transforms = {}
    for cam, view in CAMERAS.items():
        r = next(r for r in csv.DictReader(open(here / f"best_{cam}.csv")) if r["view"] == view)
        transforms[cam] = {"source_view": view, "zoom": float(r["zoom"]), "roll_deg": float(r["roll"]),
                           "crop_centre_x": float(r["crop_cx"]), "crop_centre_y": float(r["crop_cy"]),
                           "crop_side": float(r["crop_side"])}
    out = PACKS / NAME
    out.mkdir()
    for d in sorted(d for d in SOURCE.iterdir() if d.is_dir()):
        o = out / d.name
        o.mkdir()
        for f in ("_action.yaml", "_annotation.yaml"):
            shutil.copy(d / f, o / f)
        n = None
        for cam, t in transforms.items():
            T = (t["crop_centre_x"], t["crop_centre_y"], t["crop_side"], t["roll_deg"])
            cap = cv2.VideoCapture(str(d / f"video_{t['source_view']}.mp4"))
            w = cv2.VideoWriter(str(o / f"video_{cam}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (256, 256))
            k = 0
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                w.write(to_real(bgr, *T))
                k += 1
            w.release()
            assert n in (None, k), (d.name, n, k)
            n = k
        yaml.safe_dump({"cameras": list(CAMERAS), "maxsteps": n, "stored_as_images": False, "stored_as_video": True},
                       open(o / "_metadata.yaml", "w"), sort_keys=False)
        print(d.name, n, "frames", flush=True)
    pack = {"name": NAME,
            "cameras": {c: {"fps": 10, "width": 256, "height": 256} for c in CAMERAS},
            "robot_exp": "robot_al5d", "robot_run": "position_controller_00",
            "transforms": transforms}
    with open(out / f"{NAME}.yaml", "w") as f:
        f.write("# The AL5D simulator views of al5d-simandreal-random-video (October 2025) framed like the real\n"
                "# cameras of random-both-cameras-video (March 2025): sim dev082 -> dev2, sim dev084 -> dev3.\n"
                "# Only zoom, roll and crop (the window of crop_side px around the crop centre, in sim pixels,\n"
                "# rotated by roll_deg, scaled to 256 x 256); no mask, colour, sharpness or noise. Made by\n"
                "# BerryPicker src/_experimental/_2026_12_17_al5d_views/make_sim2ucf_pack.py (similar_al5d.md).\n"
                "# Actions copied unchanged.\n")
        yaml.safe_dump(pack, f, sort_keys=False)


if __name__ == "__main__":
    main()
