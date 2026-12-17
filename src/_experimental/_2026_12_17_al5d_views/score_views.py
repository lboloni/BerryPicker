"""Which AL5D simulator view looks like the real cameras dev2 and dev3, and with which zoom and crop.

Reads <out>/masks.npz (build_masks.py). For each real camera and each of the 112 simulator
views, one similarity transform (zoom s, roll r, shift) shared by all frames maps the sim
image onto the real image; it is chosen to maximise the mean IoU of the robot masks over
the pose-matched frame pairs, among the placements that keep at least MIN_IN_FRAME of the sim
robot inside the real frame. Stage 1 searches s and r on a grid and every shift (FFT
correlation, at RES px); stage 2 refines s and r for the TOP best views of each camera.

Writes <out>/views_<cam>.csv (all views, stage 1) and <out>/best_<cam>.csv (stage 2).
"""
import csv
import math
import pathlib
import sys

import numpy as np
import torch
import torch.nn.functional as F

RES = 64                    # the real frame, resized, in the search
L = 704                     # the canvas of the warped sim mask; the real frame slides over it
SCALES = np.geomspace(0.8, 9.0, 18)
ROLLS = range(0, 360, 30)   # the real cameras may be rolled any way against the sim views
TOP = 10
MIN_IN_FRAME = 0.6          # a fit must show at least this fraction of the sim robot (mean over frames);
                            # without it the search zooms onto the sim base alone (seen for dev2)
dev = "cuda"


def warp(sim, s, roll):
    """sim (N,1,256,256) masks -> (N,1,L,L): zoom s (sim frame width 256 -> RES*s), roll in
    degrees, sim centre at the canvas centre."""
    n = sim.shape[0]
    a = math.radians(roll)
    # grid_sample maps output coords (canvas, [-1,1]) to input coords (sim, [-1,1])
    k = L / (RES * s)
    theta = torch.tensor([[math.cos(a) * k, math.sin(a) * k, 0], [-math.sin(a) * k, math.cos(a) * k, 0]],
                         dtype=torch.float32, device=dev).expand(n, 2, 3)
    grid = F.affine_grid(theta, (n, 1, L, L), align_corners=False)
    return F.grid_sample(sim, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


def iou_map(W, R, R_f, area_R):
    """Mean IoU over frames for every placement (u, v) of the RES x RES real frame on the canvas."""
    O = torch.fft.irfft2(torch.fft.rfft2(W) * R_f, s=(L, L))           # O[u,v] = sum_x W[u+x] R[x]
    ones = torch.zeros(1, 1, L, L, device=dev)
    ones[..., :RES, :RES] = 1
    A = torch.fft.irfft2(torch.fft.rfft2(W) * torch.conj(torch.fft.rfft2(ones)), s=(L, L))
    iou = O / (area_R + A - O).clamp(min=1e-3)
    in_frame = A / W.sum((2, 3), keepdim=True).clamp(min=1e-3)
    n = L - RES + 1
    iou, in_frame = iou[..., :n, :n].mean(0)[0], in_frame[..., :n, :n].mean(0)[0]
    return torch.where(in_frame >= MIN_IN_FRAME, iou, torch.full_like(iou, -1.0))


def best(W, R, R_f, area_R):
    m = iou_map(W, R, R_f, area_R)
    i = int(torch.argmax(m))
    return float(m.flatten()[i]), divmod(i, m.shape[1])


def crop_box(s, roll, u, v):
    """The real frame as a window in the sim image (256 px coords): centre, side, roll."""
    # canvas centre (L/2) = sim centre (128); canvas px = (sim px - 128) * RES*s/256 rotated
    cx_c, cy_c = v + RES / 2 - L / 2, u + RES / 2 - L / 2                # real centre rel. to canvas centre
    a = math.radians(roll)
    k = 256 / (RES * s)
    x = k * (math.cos(a) * cx_c + math.sin(a) * cy_c) + 128
    y = k * (-math.sin(a) * cx_c + math.cos(a) * cy_c) + 128
    return x, y, 256 / s


def main(out):
    out = pathlib.Path(out)
    z = np.load(out / "masks.npz")
    views = list(z["views"])
    sim = torch.tensor(z["sim_mask"], dtype=torch.float32, device=dev)       # (N, V, 256, 256)
    for cam in ["dev2", "dev3"]:
        R = F.interpolate(torch.tensor(z[f"mask_{cam}"], dtype=torch.float32, device=dev)[:, None],
                          (RES, RES), mode="area")
        R = (R > 0.5).float()
        area_R = R.sum((2, 3), keepdim=True)
        Rp = torch.zeros(R.shape[0], 1, L, L, device=dev)
        Rp[..., :RES, :RES] = R
        R_f = torch.conj(torch.fft.rfft2(Rp))
        rows = []
        for vi, view in enumerate(views):
            S = sim[:, vi : vi + 1]
            res = [(best(warp(S, s, r), R, R_f, area_R), s, r) for s in SCALES for r in ROLLS]
            (iou, (u, v)), s, r = max(res, key=lambda q: q[0][0])
            rows.append([view, iou, s, r, u, v])
        rows.sort(key=lambda r: -r[1])
        with open(out / f"views_{cam}.csv", "w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["view", "iou", "zoom", "roll", "u", "v"])
            w.writerows([[r[0], f"{r[1]:.4f}", f"{r[2]:.3f}", r[3], r[4], r[5]] for r in rows])
        refined = []
        for view, _, s0, r0, _, _ in rows[:TOP]:
            S = sim[:, views.index(view) : views.index(view) + 1]
            res = [(best(warp(S, s, r), R, R_f, area_R), s, r)
                   for s in s0 * np.geomspace(0.85, 1.15, 9) for r in range(r0 - 15, r0 + 16, 5)]
            (iou, (u, v)), s, r = max(res, key=lambda q: q[0][0])
            x, y, side = crop_box(s, r, u, v)
            refined.append([view, iou, s, r % 360, u, v, x, y, side])
        refined.sort(key=lambda r: -r[1])
        with open(out / f"best_{cam}.csv", "w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["view", "iou", "zoom", "roll", "u", "v", "crop_cx", "crop_cy", "crop_side"])
            w.writerows([[r[0], f"{r[1]:.4f}", f"{r[2]:.3f}", r[3], r[4], r[5],
                          f"{r[6]:.1f}", f"{r[7]:.1f}", f"{r[8]:.1f}"] for r in refined])
        print(cam, "stage 1 top 10:", [(r[0], round(r[1], 3), round(r[2], 2)) for r in rows[:10]])
        print(cam, "stage 2:", [(r[0], round(r[1], 3), round(r[2], 2), r[3]) for r in refined])


if __name__ == "__main__":
    main(sys.argv[1])
