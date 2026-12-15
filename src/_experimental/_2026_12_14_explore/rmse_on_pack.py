"""Steps E1-E3.5: per-joint RMSE (degrees) of a method's per-frame joint angles
against the labels of the paper's Panda test frames, appended to panda_comparison.csv.

Usage: python rmse_on_pack.py <method> <frames: pack|dream> <predictions.csv> <labels.csv> [note]
predictions.csv: dream_frame and panda_jointN columns in radians (written by
<method>_on_pack.py); labels.csv: written by make_panda_test_folders.py (pack labels, rad).
Joints the method does not predict get no row; the note says so. Existing rows of the
same method, variant and frames are replaced.
"""
import csv
import sys

import numpy as np

OUT = "/home/robert/WORK/our_papers/paper-RAS2027-ProprioTransfer/results/explore_2026_12_14/panda_comparison.csv"
method, frames, pred_csv, labels_csv = sys.argv[1:5]
note = sys.argv[5] if len(sys.argv) > 5 else ""
JOINTS = [f"panda_joint{i}" for i in range(1, 8)]
labels = {int(r["dream_frame"]): r for r in csv.DictReader(open(labels_csv))}
preds = {int(r["dream_frame"]): r for r in csv.DictReader(open(pred_csv))}
assert set(preds) == set(labels), (len(preds), len(labels), len(set(preds) ^ set(labels)))
order = sorted(labels)
new_rows = []
for j in JOINTS:
    if j not in next(iter(preds.values())):
        continue
    err = np.array([float(preds[n][j]) - float(labels[n][j]) for n in order])
    new_rows.append({"method": method, "variant": "pretrained", "joint": j,
                     "rmse_deg": float(np.degrees(np.sqrt(np.mean(err ** 2)))),
                     "n_frames": len(order), "frames": frames, "note": note})
rows = [r for r in csv.DictReader(open(OUT))
        if not (r["method"] == method and r["variant"] == "pretrained" and r["frames"] == frames)]
with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["method", "variant", "joint", "rmse_deg", "n_frames", "frames", "note"])
    w.writeheader(); w.writerows(rows + new_rows)
for r in new_rows:
    print(f"{r['joint']}: {r['rmse_deg']:.2f}")
print("mean over these joints:", round(float(np.mean([r["rmse_deg"] for r in new_rows])), 2))
