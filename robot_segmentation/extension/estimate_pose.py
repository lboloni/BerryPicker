"""PLAN-ExtendedSegmentedImage step 7 (K3, rule 3 of the design): on test frames the labels may
not be used, so the joint angles are estimated from the visible mask: Nelder-Mead on the IoU
inside the frame, with the camera fixed, started from the previous frame's estimate (the first
frame: the mean training pose), with a penalty on the change from the previous frame and the
joint limits. Measured: the IoU of the margin (the filled-in robot outside the frame) from the
estimate against the margin from the labels.

usage: python estimate_pose.py <config> [n_frames] [step]   writes WORK/extension/<config>/k3.yaml"""
import sys

import cv2
import numpy as np
import yaml
from scipy.optimize import minimize

from extend import PAD, SIZE, Extender, fixed_masks
from robots import labels
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "consistency"))
from common import WORK, episodes, split  # noqa: E402

FIT = 96          # the resolution of the fit
SMOOTH = 0.05     # IoU per radian of change from the previous frame


def outside(mask):
    m = mask.copy()
    m[PAD:PAD + SIZE, PAD:PAD + SIZE] = False
    return m


def iou(a, b):
    return float((a & b).sum() / max((a | b).sum(), 1))


def run(config, n=12, step=4):
    ext = Extender(config)
    r = ext.robot
    s = split(config)
    test = s["test"] if s else episodes(config)[len(episodes(config)) * 2 // 3:]
    train = (s["train"] + s["val"]) if s else episodes(config)[: len(episodes(config)) * 2 // 3]
    mean_q = np.mean([r.angles(lab, ext.offsets) for e in train[:5] for lab in labels(config, e)[::10]], 0)
    # the test episode with the most frames reaching the frame border, from its first such frame
    def border(m):
        return m[:, :2].any((1, 2)) | m[:, -2:].any((1, 2)) | m[:, :, :2].any((1, 2)) | m[:, :, -2:].any((1, 2))
    e = max(test, key=lambda x: border(fixed_masks(config, x)).sum())
    lab, masks = labels(config, e), fixed_masks(config, e)
    b = np.nonzero(border(masks))[0]
    start = max(0, int(b[0]) - step) if len(b) else 0
    q_prev, rows = mean_q, []
    for i in range(start, min(start + n * step, len(lab), len(masks)), step):
        target = cv2.resize(masks[i].astype(np.uint8), (FIT, FIT), interpolation=0).astype(bool)

        def loss(q):
            q = np.clip(q, r.lo, r.hi)
            r.set_pose(q)
            return -iou(r.silhouette(FIT, ext.aspect), target) + SMOOTH * np.abs(q - q_prev).sum()

        res = minimize(loss, q_prev, method="Nelder-Mead", options={"maxfev": 400, "xatol": 1e-3, "fatol": 1e-4})
        q_est = np.clip(res.x, r.lo, r.hi)
        q_true = r.angles(lab[i], ext.offsets)
        r.set_pose(q_est)
        est_in, est_wide = r.silhouette(SIZE, ext.aspect), r.silhouette(SIZE + 2 * PAD, ext.aspect, wide=True)
        r.set_pose(q_true)
        true_in, true_wide = r.silhouette(SIZE, ext.aspect), r.silhouette(SIZE + 2 * PAD, ext.aspect, wide=True)
        mo_e, mo_t = outside(est_wide), outside(true_wide)
        rows.append({"frame": i, "iou_inside_estimate": iou(est_in, masks[i]), "iou_inside_labels": iou(true_in, masks[i]),
                     "margin_pixels_labels": int(mo_t.sum()),
                     "margin_iou": iou(mo_e, mo_t) if (mo_e | mo_t).any() else None,
                     "joint_error_deg": float(np.degrees(np.abs(q_est - q_true)).mean())})
        q_prev = q_est
        print(config, rows[-1], flush=True)
    margins = [x["margin_iou"] for x in rows if x["margin_iou"] is not None and x["margin_pixels_labels"] > 100]
    summary = {"episode": e, "frames": rows,
               "mean_margin_iou": float(np.mean(margins)) if margins else None,
               "frames_with_margin": len(margins),
               "mean_joint_error_deg": float(np.mean([x["joint_error_deg"] for x in rows]))}
    yaml.safe_dump(summary, open(WORK / "extension" / config / "k3.yaml", "w"))
    print(config, {k: v for k, v in summary.items() if k != "frames"})


if __name__ == "__main__":
    run(sys.argv[1], *(int(x) for x in sys.argv[2:]))
