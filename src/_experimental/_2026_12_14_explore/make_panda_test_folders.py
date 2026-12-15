"""Step E1-E3.5: the paper's 900 Panda test frames as two DREAM-format folders.

Reads <out>/panda_test_frames.csv (E0.7) and writes, under <ext>/data/dream/real/:
  panda-3cam_realsense-ours_dream/  the DREAM originals of the test frames (symbolic links)
  panda-3cam_realsense-ours_pack/   the pack's 256x256 JPEGs resized back to 640x480
                                    (cv2.INTER_LINEAR, JPEG quality 100) under the DREAM name
Both get the DREAM .json of each frame and _camera_settings.json, so that each method's
own DREAM loader reads them like panda-3cam_realsense. The folder names keep "/real/",
"panda" and "realsense", which RoboPEPP's loader tests in the path
(datasets/dream_ssl.py:235, datasets/image_proc.py:550).
Also writes labels.csv in each folder: the pack labels (_action.yaml joint-position, rad)
of each frame, and checks them against the DREAM .json (sim_state.joints).
"""
import csv
import json
import os
import sys

import cv2
import yaml

EXT = "/mnt/vm_external_10TB/robi/berry_things/ProprioTransfer-Explore"
PACK = "/mnt/vm_external_5TB_2/robi/iros/BerryPicker-Demopacks/ProprioTransfer/panda-dream-freeform-shuffled"
OUT = "/home/robert/WORK/our_papers/paper-RAS2027-ProprioTransfer/results/explore_2026_12_14"
SRC = f"{EXT}/data/dream/real/panda-3cam_realsense"
JOINTS = [f"panda_joint{i}" for i in range(1, 8)]

rows = list(csv.DictReader(open(f"{OUT}/panda_test_frames.csv")))
actions = {}
for demo in sorted({r["demonstration"] for r in rows}):
    actions[demo] = yaml.safe_load(open(f"{PACK}/{demo}/_action.yaml"))

max_diff = 0.0
for variant in ["dream", "pack"]:
    dst = f"{EXT}/data/dream/real/panda-3cam_realsense-ours_{variant}"
    os.makedirs(dst, exist_ok=True)
    os.symlink(f"{SRC}/_camera_settings.json", f"{dst}/_camera_settings.json") if not os.path.exists(f"{dst}/_camera_settings.json") else None
    with open(f"{dst}/labels.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dream_frame", "demonstration", "frame"] + JOINTS)
        for r in rows:
            n = int(r["dream_frame"])
            name = f"{n:06d}"
            label = actions[r["demonstration"]][int(r["frame"])]["joint-position"]
            dream = {j["name"]: j["position"] for j in json.load(open(f"{SRC}/{name}.json"))["sim_state"]["joints"]}
            max_diff = max(max_diff, max(abs(label[j] - dream[j]) for j in JOINTS))
            w.writerow([n, r["demonstration"], r["frame"]] + [label[j] for j in JOINTS])
            if not os.path.exists(f"{dst}/{name}.json"):
                os.symlink(f"{SRC}/{name}.json", f"{dst}/{name}.json")
            if os.path.exists(f"{dst}/{name}.rgb.jpg"):
                continue
            if variant == "dream":
                os.symlink(f"{SRC}/{name}.rgb.jpg", f"{dst}/{name}.rgb.jpg")
            else:
                img = cv2.imread(f"{PACK}/{r['demonstration']}/{int(r['frame']):05d}_dev000.jpg")
                assert img.shape[:2] == (256, 256), img.shape
                img = cv2.resize(img, (640, 480), interpolation=cv2.INTER_LINEAR)
                cv2.imwrite(f"{dst}/{name}.rgb.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 100])
    print(variant, len(rows), "frames ->", dst)
print("max |pack label - DREAM json| over all frames and joints (rad):", max_diff)
