"""PLAN-ConsistentSegmentation step 6: the fixed offline masks as a teacher in the CLI's layout
(teachers/sam3/<camera>/<episode>/manifest.json, training_labels/frame_NNNNNN.png), every 2nd
frame of the train and val episodes of the night's split.json; then the YOLO26 student is
trained by the CLI exactly as in the night (robot_segmentation/<robot>/train_student_*.sh).
usage: python retrain_students.py <config>   (writes the teacher; prints the train command)"""
import json
import sys

from common import BERRYPICKER_SRC, CONFIGS, DEMOPACKS, MODELS, WORK, split

sys.path.insert(0, str(BERRYPICKER_SRC / "_experimental"))
from _2026_11_robot_segmentation.data import save_label_png  # noqa: E402
import numpy as np  # noqa: E402

config = sys.argv[1]
pack, cam, _ = CONFIGS[config]
s = split(config)
root = WORK / "students" / config
for e in s["train"] + s["val"]:
    m = np.unpackbits(np.load(WORK / "fixed" / config / f"{e}_offline.npz")["masks"], axis=-1).astype(bool)
    d = root / "teachers" / "sam3" / cam / e
    (d / "training_labels").mkdir(parents=True, exist_ok=True)
    records = []
    for i in range(0, len(m), 2):
        save_label_png(d / "training_labels" / f"frame_{i:06d}.png", m[i].astype(np.uint8))
        records.append({"frame_idx": i, "retained": True, "is_pause": False, "fg_pixels": int(m[i].sum())})
    (d / "manifest.json").write_text(json.dumps({"teacher": "sam3_fixed", "camera": cam, "episode": e,
                                                  "frames": records}, indent=1) + "\n")
(root / "split.json").write_text(json.dumps(dict(s, pack_path=str(DEMOPACKS / pack)), indent=2) + "\n")
print(f"PYTHONPATH=src python -m _experimental._2026_11_robot_segmentation.cli train "
      f"--pack-path {DEMOPACKS / pack} --result-dir {root} --teacher sam3 --teacher-root {root / 'teachers'} "
      f"--arch yolo26_semantic --weights {MODELS / 'yolo26n-seg.pt'} --camera {cam} --split {root / 'split.json'}")
