"""
plot_fields.py

The normalized RMSE of every field, one panel per field (2 x 3), as grouped bars: the VLM conditions
of a flow on its own frames, then, after a gap, estimators of a reference flow (the trained
regressors) on its frames. A dashed gray line over each group is the median predictor of that
group's frames (answering null everywhere), so each group is read against its own frames.

Usage: python plot_fields.py <vlm_compare dir> <reference vlm_compare dir> <output png>
  [--here G-P1 G-P2-short ...] [--ref vgg19 vit] [--title ...] [--here-frames ...] [--ref-frames ...] [--same-frames]
"""
import argparse
import pathlib
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

FIELDS = ["height", "distance", "heading", "wrist_angle", "wrist_rotation", "gripper"]
# the categorical slots of the reference palette (dataviz skill), in fixed order
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
# a fixed slot per estimator, so that a color means the same estimator in every figure; others
# take the free slots in order
SLOTS = {"G-P1": 0, "G-P2-short": 1, "G-P2-H": 2, "vgg19": 3, "vit": 4, "Q35-P2-short": 5, "Q35-P2-H": 6, "R1-vgg19": 7, "G-P2-H2": 5, "G-P2-H3": 6}
TEXT, SECONDARY, GRID = "#191919", "#666666", "#e5e5e5"
NAMES = {"G-P1": "Gemma, P1", "G-P2-short": "Gemma, P2 short", "G-P2-H": "Gemma, P2 + H", "G-P2-H2": "Gemma, P2 + H2", "G-P2-H3": "Gemma, P2 + H3",
         "Q35-P2-short": "Qwen3.5, P2 short", "Q35-P2-H": "Qwen3.5, P2 + H",
         "vgg19": "VGG-19, trained", "vit": "ViT, trained", "R1-vgg19": "R1-VGG-19", "R1-vit": "R1-ViT"}


def field_errors(compare_dir, estimators):
    """{estimator: {field: RMSE}} averaged over the seeds, and the median predictor per field"""
    results = pd.read_csv(compare_dir / "all_results.csv")
    errors = results[results.estimator.isin(estimators)].groupby(["estimator", "joint"]).rmse.mean().unstack()
    if "median" in set(results.estimator):
        median = results[results.estimator == "median"].groupby("joint").rmse.mean()
    else:   # a flow without regressor stages: the fallback value of its median P2 stages
        median = pd.read_csv(compare_dir / "uncertainty.csv").groupby("joint").rmse_fallback.mean()
    return errors.reindex(estimators), median


def plot(here, here_median, ref, ref_median, path, title, here_frames, ref_frames, tick_labels, same_frames=False):
    groups = [(here, here_median), (ref, ref_median)]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.2), sharey=True)
    width, gap = 0.8, 0.8
    names = list(here.index) + list(ref.index)
    free = iter(i for i in range(len(COLORS)) if i not in [SLOTS[n] for n in names if n in SLOTS])
    color = {name: COLORS[SLOTS[name] if name in SLOTS else next(free)] for name in names}
    top = max(here.max().max(), ref.max().max(), here_median.max(), ref_median.max()) * 1.18
    for ax, field in zip(axes.flat, FIELDS):
        x = 0.0
        for errors, median in groups:
            start = x
            for name, value in errors[field].items():
                ax.bar(x, value, width, color=color[name], edgecolor="white", linewidth=1.5, zorder=2)
                ax.text(x, value + top * 0.012, f"{value:.2f}", ha="center", va="bottom", fontsize=7.5, color=TEXT, zorder=4,
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6})
                x += width
            ax.plot([start - width / 2, x - width / 2], [median[field]] * 2, color=SECONDARY, linestyle="--",
                    linewidth=1.2, zorder=3)
            x += gap
        ax.set_title(field.replace("_", " "), fontsize=11, color=TEXT, loc="left")
        ax.set_xticks([(len(here) - 1) * width / 2, len(here) * width + gap + (len(ref) - 1) * width / 2])
        ax.set_xticklabels(tick_labels, fontsize=8.5, color=SECONDARY)
        ax.set_ylim(0, top)
        ax.tick_params(axis="y", labelsize=8, colors=SECONDARY, length=0)
        ax.tick_params(axis="x", length=0)
        ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
        for side in ["top", "right", "left"]:
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(SECONDARY)
    for ax in axes[:, 0]:
        ax.set_ylabel("normalized RMSE", fontsize=9, color=SECONDARY)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in color.values()]
    handles.append(plt.Line2D([0], [0], color=SECONDARY, linestyle="--", linewidth=1.2))
    labels = [NAMES.get(n, n) for n in color] + ["median of those frames (every field null)"]
    fig.legend(handles, labels, loc="upper left", ncol=4, fontsize=9, frameon=False, bbox_to_anchor=(0.005, 0.965))
    fig.suptitle(title, fontsize=12.5, color=TEXT, x=0.01, ha="left", y=0.995)
    frames = ("Both groups are scored on the same frames." if same_frames else
              "They are scored on different frames:\ncompare each bar with the dashed median over its own group.")
    caption = (f"Lower is better; 1 is the whole range of a field. Left group: {here_frames}; right group: "
               f"{ref_frames}. {frames}")
    fig.text(0.01, 0.005, "\n".join(textwrap.fill(line, 175) for line in caption.split("\n")),
             fontsize=8.5, color=SECONDARY)
    fig.tight_layout(rect=(0, 0.05, 1, 0.925))
    fig.savefig(path, dpi=160)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("compare_dir", type=pathlib.Path)
    parser.add_argument("reference_dir", type=pathlib.Path)
    parser.add_argument("output", type=pathlib.Path)
    parser.add_argument("--here", nargs="+", default=["G-P1", "G-P2-short", "G-P2-H"])
    parser.add_argument("--ref", nargs="+", default=["vgg19", "vit"])
    parser.add_argument("--title", default="Normalized RMSE per field: VLMs and trained regressors on the AL5D")
    parser.add_argument("--here-frames", default="VLMs, 100 validation frames, seed 0")
    parser.add_argument("--ref-frames", default="trained regressors, 481 test frames, 3 seeds")
    parser.add_argument("--same-frames", action="store_true")
    parser.add_argument("--here-label", default="VLMs (validation)")
    parser.add_argument("--ref-label", default="trained (test)")
    a = parser.parse_args()
    here, here_median = field_errors(a.compare_dir, a.here)
    ref, ref_median = field_errors(a.reference_dir, a.ref)
    plot(here, here_median, ref, ref_median, a.output, a.title, a.here_frames, a.ref_frames, [a.here_label, a.ref_label], a.same_frames)
