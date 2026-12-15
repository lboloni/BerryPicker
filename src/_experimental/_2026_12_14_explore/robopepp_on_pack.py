"""Step E3.5: RoboPEPP's pretrained Panda model on the paper's test frames.

Uses RoboPEPP's own code (repos/robopepp, commit c4a43d96): the dataset DREAM_SSL
(datasets/dream_ssl.py) with pre_computed_bbox, the transforms, the mask collator
and make_robotposenet built exactly as test.py:89-155 with configs/panda.yaml, and
the forward pass of test.py:197 (model(x, K, metadata, None, None)); the joint
angles are pred_joints*joint_std + joint_mean (test.py:213). The PnP and ADD part
of test.py is not needed for the joint angles and is not run.

Usage (cwd = repos/robopepp):
  python robopepp_on_pack.py <config.yaml> <test_seq, e.g. real/panda-3cam_realsense-ours_pack> <out.csv>
Writes one row per frame: dream_frame, img_path, panda_joint1..6 (rad; RoboPEPP
predicts joints 1-6 only, test.py:200), and the GT joints 1..6 read by the loader,
and prints the mean time per frame (model forward, CUDA-synchronised, after 2
warm-up batches) and the wall time.
"""
import csv
import os
import sys
import time

import numpy as np
import torch
import yaml

sys.path.insert(0, os.getcwd())
from datasets.collator import MaskCollator  # noqa: E402
from datasets.dream_ssl import DREAM as DREAM_SSL  # noqa: E402
from datasets.transforms import make_transforms  # noqa: E402
from models.model import make_robotposenet  # noqa: E402

cfg_path, test_seq, out_csv = sys.argv[1:4]
args = yaml.load(open(cfg_path), Loader=yaml.FullLoader)
d, m = args["data"], args["model"]
device = "cuda"
crop_size = d["crop_size"]
batch_size = int(d["batch_size"] * 2)  # test.py:48
mask_collator = MaskCollator(input_size=crop_size, patch_size=m["patch_size"], pred_mask_scale=(0.0, 0.1),
                             enc_mask_scale=(0.85, 1.0), aspect_ratio=(0.75, 1.0), nenc=1, npred=1,
                             allow_overlap=False, min_keep=-1)
val_transform = make_transforms(crop_size=crop_size, crop_scale=d["crop_scale"], gaussian_blur=False,
                                horizontal_flip=False, color_distortion=False, color_jitter=False)
ds = DREAM_SSL(root=d["root_path"], image_folder=d["image_folder"], transform=val_transform, train=False,
               index_targets=False, crop_size=crop_size, test_seq=test_seq, pre_computed_bbox=d["pre_computed_bbox"])
loader = torch.utils.data.DataLoader(ds, batch_size=batch_size, collate_fn=mask_collator, pin_memory=True,
                                     num_workers=8, persistent_workers=False)
joint_mean = torch.Tensor([-5.21536266e-02, 2.67705064e-01, 6.04037923e-03, -2.00518761e+00,
                           1.49018339e-02, 1.98561130e+00]).to(device)
joint_std = torch.Tensor([1.02490399e+00, 6.45399420e-01, 5.11071070e-01, 5.08277903e-01,
                          7.68895279e-01, 5.10862160e-01]).to(device)
model = make_robotposenet(m["backbone"], input_shape=(int(m["image_shape"]),) * 2, patch_size=m["patch_size"],
                          r_path=m["jepa_path"], pred_emb_dim=m["pred_emb_dim"], pred_depth=m["pred_depth"],
                          joint_mean=joint_mean, joint_std=joint_std, urdf_file=m["urdf_file"]).to(device)
ckpt = torch.load("checkpoints/" + d["checkpoint_name"], map_location="cpu")
if "module_state_dict" in ckpt:
    ckpt = ckpt["module_state_dict"]
model.load_state_dict({k.replace("module.", ""): v for k, v in ckpt.items()})
model.eval()

rows, times, n_timed = [], [], 0
t_wall = time.time()
with torch.inference_mode():
    for i, ((x, gt_joints, gt_keypoints, metadata), _, _) in enumerate(loader):
        x = x.to(device, non_blocking=True)
        K = metadata["K"].to(device, non_blocking=True)
        torch.cuda.synchronize(); t0 = time.time()
        pred_joints, _, _, _, _ = model(x, K, metadata, None, None)
        torch.cuda.synchronize(); dt = time.time() - t0
        if i >= 2:
            times.append(dt); n_timed += x.shape[0]
        pj = (pred_joints * joint_std + joint_mean).cpu().numpy()
        gj = gt_joints[:, :6].numpy()
        for k in range(x.shape[0]):
            p = metadata["img_path"][k]
            rows.append([int(os.path.basename(p)[:6]), p] + pj[k].tolist() + gj[k].tolist())
wall = time.time() - t_wall
rows.sort()
J = [f"panda_joint{j}" for j in range(1, 7)]
with open(out_csv, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["dream_frame", "img_path"] + J + ["gt_" + j for j in J])
    w.writerows(rows)
print(f"frames {len(rows)}; batch {batch_size}; model forward per frame {1000 * sum(times) / max(n_timed, 1):.2f} ms "
      f"over {n_timed} frames; wall {wall:.1f} s ({1000 * wall / len(rows):.2f} ms/frame incl. loading)")
print("mean L1 joints 1-6 (deg):", np.degrees(np.mean(np.abs(np.array([r[2:8] for r in rows]) - np.array([r[8:14] for r in rows])), axis=0)).round(2).tolist())
