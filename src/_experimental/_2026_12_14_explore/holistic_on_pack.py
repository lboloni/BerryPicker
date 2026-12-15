"""Step E2.5: Holistic's pretrained panda_realsense model on the paper's test frames.

Runs Holistic's own evaluation scripts/test.py (repos/holistic, commit 77cd316a)
unchanged on a DREAM-format folder, with two additions made from outside:
- the HRNet ImageNet init is skipped, as in holistic_test.py (the checkpoint
  replaces every weight, scripts/test.py:66);
- lib.utils.metrics.compute_metrics_batch is wrapped to record, for every batch,
  the predicted and the ground-truth joint angles it is given (pred_joint, gt_joint;
  scripts/test.py:157-170). The batches come in the order of the dataset, which is
  the sorted list of *.jpg (lib/dataset/dream.py:29-46, image_id = index), so the
  rows are matched to the sorted frame names.
Usage (cwd = repos/holistic):
  python holistic_on_pack.py <out.csv> -e <exp_path> -d <dataset under data/dream/real>
Writes dream_frame, panda_joint1..7 (rad, the order of JOINT_NAMES['panda'],
lib/dataset/const.py:74) and gt_panda_joint1..7. test.py's own printout (joint
error, ADD AUC, runtimes) goes to stdout.
"""
import csv
import glob
import os
import runpy
import sys

import numpy as np

sys.path.insert(0, os.getcwd())
sys.path.insert(1, os.path.join(os.getcwd(), "lib"))  # lib/utils/metrics.py imports utils.*
from lib.models.backbones import HRnet  # noqa: E402
import lib.utils.metrics as metrics  # noqa: E402

_orig_init = HRnet.PoseHighResolutionNet.init_weights
HRnet.PoseHighResolutionNet.init_weights = lambda self, pretrained='': _orig_init(self, pretrained='')

recorded = []
_orig_cmb = metrics.compute_metrics_batch


def _recording_cmb(robot, gt_keypoints3d, gt_keypoints2d, K_original, gt_joint, **kw):
    recorded.append((kw["pred_joint"].detach().cpu().numpy().copy(), gt_joint.detach().cpu().numpy().copy()))
    return _orig_cmb(robot, gt_keypoints3d, gt_keypoints2d, K_original, gt_joint, **kw)


metrics.compute_metrics_batch = _recording_cmb
out_csv = sys.argv[1]
dataset = sys.argv[sys.argv.index("-d") + 1]
sys.argv = ["scripts/test.py"] + sys.argv[2:]
runpy.run_path("scripts/test.py", run_name="__main__")

pred = np.concatenate([p for p, _ in recorded])
gt = np.concatenate([g for _, g in recorded])
frames = sorted(glob.glob(f"data/dream/real/{dataset}/*.jpg"))
assert len(frames) == len(pred), (len(frames), len(pred))
J = [f"panda_joint{j}" for j in range(1, 8)]
with open(out_csv, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["dream_frame"] + J + ["gt_" + j for j in J])
    for fr, p, g in zip(frames, pred, gt):
        w.writerow([int(os.path.basename(fr)[:6])] + p[:7].tolist() + g[:7].tolist())
print("holistic_on_pack: frames", len(frames), "pred shape", pred.shape,
      "mean L1 per joint (deg)", np.degrees(np.abs(pred[:, :7] - gt[:, :7]).mean(0)).round(2).tolist())
