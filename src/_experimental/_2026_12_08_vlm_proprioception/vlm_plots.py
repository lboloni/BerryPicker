"""
vlm_plots.py

The figures of the VLM proprioception comparison, in the style of the ICRA 2026
paper (Fig. "Mean squared error of the visual proprioception regression"):

- plot_field_errors: one panel per field, one bar per estimator (normalized RMSE);
- plot_tracking: one panel per field, the estimates of one or two estimators
  against the ground truth (black line), over the test frames.

Usage: python vlm_plots.py <flow results dir> <output dir>
"""
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42

FIELDS = ["height", "distance", "heading", "wrist_angle", "wrist_rotation", "gripper"]

# (label in the figure, estimator in all_results.csv, k: None means all frames)
ESTIMATORS = [
    ("mean of the training set", "mean", None),
    ("median of the training set", "median", None),
    ("R1-vgg19 (training set)", "R1-vgg19", None),
    ("R1-vit (training set)", "R1-vit", None),
    ("own vgg19 (training set)", "vgg19", None),
    ("Qwen3-VL-8B, 5 examples", "vlm-local-qwen3-vl-8b-q8", 5),
    ("Gemma 4 31B (no thinking), 5 examples", "vlm-local-gemma-4-31b-q8-nothink", 5),
]

# the label of a VLM stage in the tracking plots, by the start of its run name
VLM_LABELS = {"vlm_qwen3vl8b": "Qwen3-VL-8B", "vlm_gemma4-31b": "Gemma 4 31B (no thinking)"}


def field_errors(all_results):
    """{label: {field: rmse}} for the ESTIMATORS, averaged over the seeds, and the
    footnote. A VLM evaluated on fewer test frames than the most of any VLM stage
    (a short run) gets an asterisk, and the footnote says on how many frames."""
    errors, notes = {}, []
    frames = all_results["frames"] if "frames" in all_results else pd.Series(dtype=float)
    full = frames.max() if frames.notna().any() else None
    for label, estimator, k in ESTIMATORS:
        rows = all_results[all_results.estimator == estimator]
        rows = rows[rows.k_all] if k is None else rows[(rows.k == k) & ~rows.k_all]
        if len(rows):
            n = rows["frames"].max() if "frames" in rows else None
            if full is not None and pd.notna(n) and n < full:
                label += "*"
                notes.append(f"* {label[:-1]}: {int(n)} of the {int(full)} test frames only")
            errors[label] = rows.groupby("joint").rmse.mean().to_dict()
    return errors, notes


def plot_field_errors(errors, path, ymax=0.6, notes=()):
    fig, axes = plt.subplots(3, 2, figsize=(4.2, 6.2))
    colors = plt.get_cmap("tab10").colors
    for ax, field in zip(axes.flat, FIELDS):
        for i, (label, values) in enumerate(errors.items()):
            ax.bar(i, values[field], color=colors[i % 10], label=label,
                   hatch="//" if label.endswith("*") else None, edgecolor="white" if label.endswith("*") else None)
        ax.set_title(field)
        ax.set_ylim(0, ymax)
        ax.set_xticks([])
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=7.5,
               bbox_to_anchor=(0.5, 0.03 * len(notes)))
    for j, note in enumerate(notes):
        fig.text(0.5, 0.005 + 0.025 * (len(notes) - 1 - j), note, ha="center", fontsize=7)
    fig.tight_layout(rect=(0, 0.13 + 0.03 * len(notes), 1, 1))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_tracking(predictions, label, path):
    """predictions: the predictions.csv of a VLM stage (normalized values, with sigma)"""
    fig, axes = plt.subplots(3, 2, figsize=(4.2, 6.2))
    x = np.arange(len(predictions))
    for ax, field in zip(axes.flat, FIELDS):
        value, sigma = predictions[field].to_numpy(), predictions[f"{field}_sigma"].to_numpy()
        ax.fill_between(x, value - sigma, value + sigma, color="tab:pink", alpha=0.25, linewidth=0)
        ax.plot(x, value, color="tab:pink", linewidth=1, label=label)
        ax.plot(x, predictions[f"{field}_true"], color="black", linewidth=2, label="ground truth")
        ax.set_title(field)
        ax.set_ylim(-0.1, 1.1)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main(results_dir, out_dir):
    results_dir, out_dir = pathlib.Path(results_dir), pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_results = pd.read_csv(next(results_dir.glob("vlm_compare/*/all_results.csv")))
    errors, notes = field_errors(all_results)
    for suffix in ["pdf", "png"]:
        plot_field_errors(errors, out_dir / f"vlm_field_errors.{suffix}", notes=notes)
    pd.DataFrame(errors).loc[FIELDS].to_csv(out_dir / "vlm_field_errors.csv")
    for run in sorted(results_dir.glob("vlm_proprioception/vlm_*")):
        label = next((value for key, value in VLM_LABELS.items() if run.name.startswith(key)), None)
        if label is None or not (run / "predictions.csv").exists():
            continue
        predictions = pd.read_csv(run / "predictions.csv")
        for suffix in ["pdf", "png"]:
            plot_tracking(predictions, f"{label}, {len(predictions)} test frames (band: ±sigma)",
                          out_dir / f"vlm_tracking_{run.name}.{suffix}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
