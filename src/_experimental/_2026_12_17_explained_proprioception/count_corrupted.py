"""
count_corrupted.py

Step 0 of DESIGN-ExplainedProprioception.md: the frames with displaced blocks of the image. A
damaged frame is transient: it differs from both of its neighbours, while the neighbours resemble
each other. score = min(d(f, previous), d(f, next)) / (d(previous, next) + EPS), d the mean absolute
difference of the pixels (0..1). Writes per group a CSV of the scores and a contact sheet of the
highest ones, to be checked by eye.

Usage: python count_corrupted.py <vlm_proprioception exp/run yaml of a flow workspace, with
training_data and testing_data> <output dir> [frame_step]. The demonstrations are those of that
workspace (the flow folder whose expruns hold the yaml).
"""
import pathlib
import sys

import numpy as np
import pandas as pd
import yaml
from PIL import Image, ImageDraw

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from exp_run_config import Config
Config.PROJECTNAME = "BerryPicker"
from visual_proprioception.transfer.transfer_data import load_frames

EPS = 0.005
SHEET = 40


def scores(images, demo_index):
    x = images.float().numpy() / 255
    d = lambda a, b: np.abs(x[a] - x[b]).mean(axis=(1, 2, 3))
    score = np.full(len(x), np.nan)
    inner = np.arange(1, len(x) - 1)
    inner = inner[(demo_index[inner - 1] == demo_index[inner]) & (demo_index[inner + 1] == demo_index[inner])]
    score[inner] = np.minimum(d(inner, inner - 1), d(inner, inner + 1)) / (d(inner - 1, inner + 1) + EPS)
    return score


def sheet(images, rows, labels, path):
    size = images.shape[-1]
    canvas = Image.new("RGB", (8 * size, ((len(rows) + 7) // 8) * size), "white")
    for i, (row, label) in enumerate(zip(rows, labels)):
        tile = Image.fromarray(images[row].permute(1, 2, 0).numpy())
        ImageDraw.Draw(tile).text((3, 3), label, fill=(255, 0, 0))
        canvas.paste(tile, ((i % 8) * size, (i // 8) * size))
    canvas.save(path)


if __name__ == "__main__":
    stage = yaml.safe_load(open(sys.argv[1]))
    workspace = pathlib.Path(sys.argv[1]).resolve().parents[2]
    Config().set_exprun_path(workspace / "expruns")
    Config().set_results_path(workspace / "results")
    out = pathlib.Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    step = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    for name, items in [("training", stage["training_data"]), ("testing", stage["testing_data"])]:
        frames = load_frames(items, [256, 256], None, step)
        demo_index = frames["demo_index"].numpy()
        score = scores(frames["images"], demo_index)
        table = pd.DataFrame({"row": np.arange(len(score)), "demo": [items[i][1] for i in demo_index],
                              "frame": frames["frame_index"].numpy() * step, "score": score})
        table.to_csv(out / f"scores_{name}.csv", index=False)
        top = table.sort_values("score", ascending=False).head(SHEET)
        sheet(frames["images"], top.row.tolist(), [f"{r.demo[-5:]} f{r.frame} {r.score:.1f}" for r in top.itertuples()],
              out / f"top_{name}.png")
        print(name, len(table), "frames; score quantiles 50/90/99:",
              np.nanpercentile(score, [50, 90, 99]).round(2).tolist(), "; above 2, 3, 5:",
              [int((score > t).sum()) for t in [2, 3, 5]])
