"""Step E0.7 and E0.8 of PLAN-Norris-2026-12-14 (paper repo, design/).

E0.7: the paper's Panda test frames -> <out>/panda_frames.md and <out>/panda_test_frames.csv
      (one row per test frame: demonstration, frame, the DREAM frame index).
E0.8: the direct-flow reference on panda, L1, test split, mlp, all labelled frames (k_all),
      per joint, mean over the seeds -> <out>/panda_comparison.csv
      (own encoder from own_encoder.yaml, the better R1, the mean predictor).

The DREAM frame of a test frame: the shuffled pack deals 100-frame blocks of panda-dream-freeform;
block b is frames [100*(b%5) + 5, 100*(b%5) + 94] of the source demonstration b//5 (_blocks.yaml),
and frame i of source demonstration k is DREAM panda-3cam_realsense frame 730 + 500*k + i
(DESIGN-Import-Competitors.md in src/visual_proprioception/).
"""
import csv, pathlib
import yaml
import pandas as pd
from PIL import Image

PACK = pathlib.Path("/mnt/vm_external_5TB_2/robi/iros/BerryPicker-Demopacks/ProprioTransfer/panda-dream-freeform-shuffled")
PAPER = pathlib.Path("/home/robert/WORK/our_papers/paper-RAS2027-ProprioTransfer")
OUT = PAPER / "results/explore_2026_12_14"
JOINTS = [f"panda_joint{i}" for i in range(1, 8)]


def test_demos(pack):
    demos = sorted(p.name for p in pack.iterdir() if p.is_dir())
    n = len(demos)
    return demos, demos[int(round(0.8 * n)):]      # vp_testing: the last 20 % (DESIGN-Methods.md)


def frames_of(pack, demo):
    blocks = yaml.safe_load(open(pack / demo / "_blocks.yaml"))
    rows, i = [], 0
    for b in blocks["blocks"]:
        k = b["block"] // 5
        for f in range(b["frames"][0], b["frames"][1] + 1):
            rows.append(dict(demonstration=demo, frame=i, block=b["block"], source_demo_index=k,
                             source_demonstration=b["demonstration"], source_frame=f,
                             dream_frame=730 + 500 * k + f))
            i += 1
    return rows


def e07():
    demos, test = test_demos(PACK)
    rows = []
    for d in test:
        rows += frames_of(PACK, d)
    jpgs = {d: sorted((PACK / d).glob("*_dev000.jpg")) for d in test}
    sizes = {Image.open(jpgs[d][0]).size for d in test}
    meta = yaml.safe_load(open(PACK / "panda-dream-freeform-shuffled.yaml"))
    pd.DataFrame(rows).to_csv(OUT / "panda_test_frames.csv", index=False)
    n_frames = {d: len(jpgs[d]) for d in test}
    assert all(n_frames[d] == sum(r["demonstration"] == d for r in rows) for d in test), n_frames
    lines = [
        "# The paper's Panda test frames (step E0.7)",
        "",
        "Written by `<bp>/src/_experimental/_2026_12_14_explore/e0_panda_reference.py`.",
        "",
        f"- Pack: `{PACK}`, camera `dev000`.",
        f"- Demonstrations in the pack: {len(demos)} ({demos[0]} … {demos[-1]}); `vp_testing` is the last 20 % of the sorted demonstrations (DESIGN-Methods.md): {', '.join(test)}.",
        f"- Test frames: {len(rows)} ({', '.join(f'{d}: {n_frames[d]}' for d in test)}); one row per frame, with its DREAM frame index, in `panda_test_frames.csv`.",
        f"- Resolution of the pack frames: {', '.join(f'{w}x{h}' for w, h in sizes)} (JPEG). Source: the pack's `panda-dream-freeform-shuffled.yaml` says `{meta['cameras']['dev000']['width']}x{meta['cameras']['dev000']['height']}`.",
        "- Resized from the DREAM originals: yes. The DREAM RealSense frames are 640x480; the pack's frames are the full frames resized to 256x256 (aspect ratio distorted, no crop). Source: `<bp>/src/visual_proprioception/DESIGN-Import-Competitors.md`, section \"The robots and their data\".",
        "- The DREAM sequence: `panda-3cam_realsense`. Sources: the comment at the top of the pack's `panda-dream-freeform-shuffled.yaml`; DESIGN-Import-Competitors.md (\"Robi's Panda pack (`panda-dream-freeform`) is the DREAM real RealSense sequence\").",
        "- Which frames: the shuffled pack deals 100-frame blocks of `panda-dream-freeform` (5 frames dropped at each end; `shuffle_info.yaml`, `_blocks.yaml` per demonstration, `src/demonstration/shuffle_blocks_demopack.py`). Block b is frames 5–94 of the b%5-th hundred of source demonstration b//5; frame i of source demonstration k is DREAM frame 730 + 500·k + i (DESIGN-Import-Competitors.md, checked there against the joint angles of all 5000 frames).",
        f"- DREAM frames of the test split: {min(r['dream_frame'] for r in rows)}–{max(r['dream_frame'] for r in rows)}, {len(set(r['dream_frame'] for r in rows))} distinct.",
        "- Intrinsics of `panda-3cam_realsense` (640x480): fx ≈ 615.5, fy ≈ 615.2, cx ≈ 328.3, cy ≈ 251.8 (DESIGN-Import-Competitors.md; to be confirmed from the sequence's `_camera_settings.json` when it is downloaded in E1.4). Scaled to the pack's 256x256: fx·256/640, fy·256/480, cx·256/640, cy·256/480 = "
        f"{615.5*256/640:.1f}, {615.2*256/480:.1f}, {328.3*256/640:.1f}, {251.8*256/480:.1f} (non-square pixels).",
        "- Labels: the 7 joints `panda_joint1`…`panda_joint7` of the robot run `robot_franka/panda`, in radians, in that order (the `dimension` column of `all_results.csv`). `rmse_physical` is the RMSE in the physical unit of the joint, converted to degrees (`unit` = `deg` in `all_results.csv`); see E0.8.",
    ]
    (OUT / "panda_frames.md").write_text("\n".join(lines) + "\n")
    return len(rows)


def e08(n_frames):
    d = pd.read_csv(PAPER / "results/norris_02/all_results.csv", low_memory=False)
    p = d[(d.configuration == "panda") & (d.dataset == "orig") & (d.level == "L1") & (d.split == "test") & (d.k_all == True)]
    own = yaml.safe_load(open(PAPER / "results/norris_02/own_encoder.yaml"))["panda"]["L1"]
    mlp = p[p.regressor == "mlp"]
    per = mlp.groupby(["method", "dimension"]).rmse_physical.mean().unstack()
    r1 = {m: per.loc[m].mean() for m in ["R1-vgg19", "R1-vit"]}
    better = min(r1, key=r1.get)
    out = []
    def add(method, variant, series, note):
        for j in JOINTS:
            out.append(dict(method=method, variant=variant, joint=j, rmse_deg=float(series[j]), n_frames=n_frames, frames="pack", note=note))
    add("direct-flow", f"own ({own})", per.loc[own], "own_encoder.yaml; mlp; L1; k_all; mean over the seeds")
    add("direct-flow", f"better R1 ({better})", per.loc[better], f"mlp; L1; k_all; mean over the seeds; mean over joints R1-vgg19 {r1['R1-vgg19']:.2f}, R1-vit {r1['R1-vit']:.2f}")
    mean = p[(p.regressor == "mean") & (p.method == "mean")].groupby("dimension").rmse_physical.mean()
    add("direct-flow", "mean predictor", mean, f"method and regressor mean (the training mean); k_all; mean over the seeds")
    seeds = mlp[mlp.method == own].seed.nunique()
    with open(OUT / "panda_comparison.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["method", "variant", "joint", "rmse_deg", "n_frames", "frames", "note"])
        w.writeheader(); w.writerows(out)
    print(f"own {own}, better R1 {better}, seeds {seeds}, rows {len(out)}")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    n = e07()
    e08(n)
