"""A cheap appearance transform from the AL5D simulator views to the real cameras dev2 and dev3.

Fitted once per camera on FIT = 5 frame pairs (one from each of 5 demonstrations), applied
unchanged to every other image. Per image it costs a warpAffine, a lookup table, one blur
and some noise (milliseconds).

  A (mask-free)        geometric (zoom, roll, crop of best_<cam>.csv)
                       -> a per-channel 3 x 256 lookup table fitted on the whole fit images: either
                          the full histogram match ('hist': brightness, contrast, gamma, colour cast)
                          or a straight line through the percentiles ('line': gain and offset)
                          -> Gaussian blur or unsharp mask, strength matched to the real sharpness
                             -> Gaussian noise of the real frames' level
  B (real background)  as A, but the sim background is replaced by one real background image
                       (the median of the 5 fit frames where they are not robot) through the sim
                       mask, and the lookup table is fitted on the robot pixels only.

Scores on the 75 other frames: KID (ResNet-50 features, x1000) against the 75 real frames, the
floor being two halves of the real frames. Writes cheap_<cam>.csv, cheap_params.json and
img/cheap_<cam>_<view>.jpg; prints the fit and apply times.
"""
import csv
import json
import pathlib
import sys
import time

import cv2
import numpy as np
import torch
import torchvision

from render_examples import to_real

TOP = 3
FIT = [0, 16, 32, 48, 64]
SHOW = [8, 40, 72]
SHARP = [("none", 0.0)] + [("blur", s) for s in (0.4, 0.6, 0.8, 1.0, 1.3, 1.6, 2.0)] + \
        [("sharpen", a) for a in (0.25, 0.5, 1.0, 1.5, 2.0, 3.0)]


dev = "cuda"
_model = []


def features(images):
    if not _model:
        m = torchvision.models.resnet50(weights="IMAGENET1K_V2").to(dev).eval()
        m.fc = torch.nn.Identity()
        _model.append(m)
    x = torch.tensor(np.clip(np.array(images), 0, 255), dtype=torch.float32, device=dev).permute(0, 3, 1, 2) / 255
    x = torch.nn.functional.interpolate(x, (224, 224), mode="bilinear", align_corners=False)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev)[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=dev)[:, None, None]
    with torch.no_grad():
        return _model[0]((x - mean) / std).double().cpu().numpy()


def kid(a, b):
    """Unbiased MMD^2 with the cubic polynomial kernel (Binkowski et al. 2018), x1000."""
    d = a.shape[1]
    k = lambda x, y: (x @ y.T / d + 1) ** 3
    kaa, kbb, kab = k(a, a), k(b, b), k(a, b)
    n, m = len(a), len(b)
    return 1000 * ((kaa.sum() - np.trace(kaa)) / (n * (n - 1)) + (kbb.sum() - np.trace(kbb)) / (m * (m - 1))
                   - 2 * kab.mean())


def sharpness(images, masks):
    """Variance of the Laplacian in a band around the robot, mean over the frames."""
    out = []
    for i, m in zip(images, masks):
        band = cv2.dilate(m.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        g = cv2.cvtColor(np.clip(i, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
        out.append(cv2.Laplacian(g, cv2.CV_32F)[band].var())
    return float(np.mean(out))


def median_background(real, masks):
    keep = np.array([cv2.dilate(m.astype(np.uint8), np.ones((9, 9), np.uint8)) == 0 for m in masks])
    bg = np.nanmedian(np.where(keep[..., None], real, np.nan), axis=0)
    holes = np.isnan(bg[..., 0]).astype(np.uint8)
    return cv2.inpaint(np.nan_to_num(bg).astype(np.uint8), holes, 5, cv2.INPAINT_TELEA).astype(np.float32), keep


def lut(src, dst, mode):
    """3 x 256 table mapping src (N,3 uint8 pixels) onto dst, per channel.
    'hist': full histogram matching (brightness, contrast, gamma, colour cast; posterizes flat areas);
    'line': the straight line (gain, offset) through the 5th..95th percentiles (smooth)."""
    t = np.zeros((3, 256), np.uint8)
    for c in range(3):
        if mode == "hist":
            hs = np.bincount(src[:, c], minlength=256).cumsum() / len(src)
            hd = np.bincount(dst[:, c], minlength=256).cumsum() / len(dst)
            t[c] = np.clip(np.searchsorted(hd, hs), 0, 255)
        else:
            q = np.arange(5, 96, 5)
            gain, offset = np.polyfit(np.percentile(src[:, c], q), np.percentile(dst[:, c], q), 1)
            t[c] = np.clip(gain * np.arange(256) + offset, 0, 255)
    return t


def apply_lut(img, t):
    return np.stack([t[c][img[..., c]] for c in range(3)], -1)


def sharpen(img, op, p):
    f = img.astype(np.float32)
    if op == "blur":
        f = cv2.GaussianBlur(f, (0, 0), p)
    elif op == "sharpen":
        f = f + p * (f - cv2.GaussianBlur(f, (0, 0), 1.0))
    return f


class Cheap:
    def __init__(self, T, background, mode):
        self.T, self.background, self.mode = T, background, mode

    def fit(self, real, rmask, sim_raw, sim_mask_raw):
        sim = np.array([to_real(i, *self.T) for i in sim_raw])
        sm = np.array([to_real(m * 255, *self.T, cv2.INTER_NEAREST) > 127 for m in sim_mask_raw])
        bg, keep = median_background(real.astype(np.float32), rmask)
        resid = (real.astype(np.float32) - bg)[keep]
        self.noise = float(1.4826 * np.median(np.abs(resid - np.median(resid, 0)), 0).mean())
        if self.background:
            self.bg = bg
            self.table = lut(np.concatenate([i[m] for i, m in zip(sim, sm)]),
                             np.concatenate([i[m] for i, m in zip(real, rmask)]), self.mode)
        else:
            self.table = lut(sim.reshape(-1, 3), real.reshape(-1, 3), self.mode)
        target = sharpness(real, rmask)
        base = [self._colour(i, m) for i, m in zip(sim, sm)]
        self.sharp = min(SHARP, key=lambda c: abs(np.log(
            sharpness([self._finish(b, m, c) for b, m in zip(base, sm)], sm) / target)))
        return self

    def _colour(self, img, m):
        out = apply_lut(img, self.table).astype(np.float32)
        if self.background:
            a = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 0.7)[..., None]
            out = a * out + (1 - a) * self.bg
        return out

    def _finish(self, img, m, sharp):
        return sharpen(np.clip(img, 0, 255).astype(np.uint8), *sharp)

    def __call__(self, sim_raw, sim_mask_raw, rng):
        img = to_real(sim_raw, *self.T)
        m = to_real(sim_mask_raw * 255, *self.T, cv2.INTER_NEAREST) > 127 if self.background else None
        out = self._finish(self._colour(img, m), m, self.sharp)
        return np.clip(out + rng.normal(0, self.noise, out.shape), 0, 255).astype(np.uint8)

    def params(self):
        return {"noise_std": round(self.noise, 2), "sharpness": list(self.sharp),
                "lut_rgb_at_0_64_128_192_255": self.table[:, [0, 64, 128, 192, 255]].tolist()}


def main(out):
    out = pathlib.Path(out)
    here = pathlib.Path(__file__).parent
    z = dict(np.load(out / "masks.npz"))     # loaded once: each access to the npz decompresses again
    views = list(z["views"])
    n = len(z["rgb_dev2"])
    held = [k for k in range(n) if k not in FIT]
    allp = {}
    for cam in ["dev2", "dev3"]:
        real = z[f"rgb_{cam}"]
        rmask = z[f"mask_{cam}"] > 0
        f_real = features(real[held].astype(np.float32))
        rows = [["real (one half against the other)", "", f"{kid(f_real[::2], f_real[1::2]):.2f}", "", ""]]
        for r in list(csv.DictReader(open(here / f"best_{cam}.csv")))[:TOP]:
            vi = views.index(r["view"])
            T = (float(r["crop_cx"]), float(r["crop_cy"]), float(r["crop_side"]), float(r["roll"]))
            geo = np.array([to_real(z["sim_rgb"][k, vi], *T) for k in held])
            rows.append([r["view"], "geometric only", f"{kid(features(geo.astype(np.float32)), f_real):.2f}", "", ""])
            shown = {"geometric": geo}
            for name, background, mode in (("A mask-free, hist", False, "hist"), ("A mask-free, line", False, "line"),
                                           ("B real background, hist", True, "hist"),
                                           ("B real background, line", True, "line")):
                t0 = time.perf_counter()
                t = Cheap(T, background, mode).fit(real[FIT], rmask[FIT], z["sim_rgb"][FIT, vi], z["sim_mask"][FIT, vi])
                fit_s = time.perf_counter() - t0
                rng = np.random.default_rng(0)
                t0 = time.perf_counter()
                imgs = np.array([t(z["sim_rgb"][k, vi], z["sim_mask"][k, vi], rng) for k in held])
                ms = 1000 * (time.perf_counter() - t0) / len(held)
                rows.append([r["view"], name, f"{kid(features(imgs.astype(np.float32)), f_real):.2f}",
                             f"{fit_s:.2f}", f"{ms:.2f}"])
                allp[f"{cam} {r['view']} {name}"] = t.params()
                shown[name] = imgs
            show = [held.index(k) for k in SHOW]
            cols = list(shown) + ["real"]
            sheet = np.vstack([np.hstack([real[k] if c == "real" else shown[c][j] for c in cols])
                               for j, k in zip(show, SHOW)])
            title = np.full((30, sheet.shape[1], 3), 255, np.uint8)
            for j, c in enumerate(cols):
                cv2.putText(title, c, (6 + 256 * j, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
            cv2.imwrite(str(here / "img" / f"cheap_{cam}_{r['view']}.jpg"),
                        cv2.cvtColor(np.vstack([title, sheet]).astype(np.uint8), cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 85])
            print(cam, [x for x in rows if x[0] == r["view"]], flush=True)
        with open(here / f"cheap_{cam}.csv", "w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["view", "transform", "KID x1000 (75 held-out)", "fit (s, 5 frames)", "apply (ms per image)"])
            w.writerows(rows)
    json.dump(allp, open(here / "cheap_params.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
