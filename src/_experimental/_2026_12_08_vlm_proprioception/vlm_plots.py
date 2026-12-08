"""
vlm_plots.py

The figures of the VLM proprioception comparison, in the style of the ICRA 2026
paper (Fig. "Mean squared error of the visual proprioception regression"):

- plot_field_errors: one panel per field, one bar per estimator (normalized RMSE);
- plot_tracking: one panel per field, the estimates of a VLM against the ground
  truth (black line), over the test frames.

The fields and the estimators come from the data (all_results.csv of vlm_compare),
so the figures work for every target. A VLM evaluated on fewer test frames than
the others of its target gets an asterisk and a footnote.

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

# the estimators in the order of the figures and tables, with their labels; the regressor
# estimators are those trained on the whole training set (k_all), the VLMs those with N examples
LABELS = {
    "mean": "mean of the training set",
    "median": "median of the training set",
    "R1-vgg19": "R1-vgg19",
    "R1-vit": "R1-vit",
    "vgg19": "proprioception-tuned VGG-19",
    "vit": "proprioception-tuned ViT",
    "vlm-local-qwen3-vl-8b-q8": "Qwen3-VL-8B",
    "vlm-local-gemma-4-31b-q8-nothink": "Gemma 4 31B (no thinking)",
}
REGRESSORS = ["mean", "median", "R1-vgg19", "R1-vit", "vgg19", "vit"]


def is_vlm(estimator):
    """Every estimator that is not a regressor is a VLM: vlm-<backend>-<model>, or a condition ID"""
    return estimator not in REGRESSORS


def label(estimator, n_examples=None):
    text = LABELS.get(estimator, estimator)
    if is_vlm(estimator) and n_examples:
        text += f", {int(n_examples)} examples"
    return text


def fields_of(all_results, target):
    """The fields of a target, in the order of the results"""
    return list(dict.fromkeys(all_results[all_results.target == target].joint))


def field_errors(all_results, target):
    """{label: {field: rmse}} of one target, averaged over the seeds, the footnotes,
    and {label: number of test frames} of the VLMs"""
    rows = all_results[all_results.target == target]
    errors, notes, frames = {}, [], {}
    estimators = [e for e in REGRESSORS if e in set(rows.estimator)]
    estimators += [e for e in dict.fromkeys(rows.estimator) if is_vlm(e) and "fake" not in e]
    vlm_frames = rows.loc[rows.estimator.map(is_vlm), "frames"] if "frames" in rows else None
    full = vlm_frames.max() if vlm_frames is not None and vlm_frames.notna().any() else None
    for estimator in estimators:
        selected = rows[rows.estimator == estimator]
        if not is_vlm(estimator):
            selected = selected[selected.k_all]
            name = label(estimator)
        else:
            name = label(estimator, selected.k.max())
            n = selected["frames"].max()
            frames[name] = n
            if full is not None and pd.notna(n) and n < full:
                name += "*"
                notes.append(f"* {name[:-1]}: {int(n)} of the {int(full)} test frames only")
        if len(selected):
            errors[name] = selected.groupby("joint").rmse.mean().to_dict()
    return errors, notes, frames


def plot_field_errors(errors, fields, path, ymax=0.6, notes=()):
    rows = (len(fields) + 1) // 2
    fig, axes = plt.subplots(rows, 2, figsize=(4.2, 2.07 * rows))
    colors = plt.get_cmap("tab10" if len(errors) <= 10 else "tab20").colors
    axes = np.atleast_1d(axes).flat
    for ax, field in zip(axes, fields):
        for i, (name, values) in enumerate(errors.items()):
            short = name.endswith("*")
            ax.bar(i, values.get(field, np.nan), color=colors[i % len(colors)], label=name,
                   hatch="//" if short else None, edgecolor="white" if short else None)
        ax.set_title(field)
        ax.set_ylim(0, ymax)
        ax.set_xticks([])
    for ax in list(axes)[len(fields):]:
        ax.axis("off")
    handles, names = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=2, fontsize=7.5,
               bbox_to_anchor=(0.5, 0.03 * len(notes)))
    for j, note in enumerate(notes):
        fig.text(0.5, 0.005 + 0.025 * (len(notes) - 1 - j), note, ha="center", fontsize=7)
    legend_rows = (len(errors) + 1) // 2
    fig.tight_layout(rect=(0, 0.035 * legend_rows + 0.03 * len(notes), 1, 1))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_tracking(predictions, fields, name, path):
    """predictions: the predictions.csv of a VLM stage (normalized values, with sigma)"""
    rows = (len(fields) + 1) // 2
    fig, axes = plt.subplots(rows, 2, figsize=(4.2, 2.07 * rows))
    axes = np.atleast_1d(axes).flat
    x = np.arange(len(predictions))
    for ax, field in zip(axes, fields):
        value, sigma = predictions[field].to_numpy(), predictions[f"{field}_sigma"].to_numpy()
        ax.fill_between(x, value - sigma, value + sigma, color="tab:pink", alpha=0.25, linewidth=0)
        ax.plot(x, value, color="tab:pink", linewidth=1, label=name)
        ax.plot(x, predictions[f"{field}_true"], color="black", linewidth=2, label="ground truth")
        ax.set_title(field)
        ax.set_ylim(-0.1, 1.1)
    for ax in list(axes)[len(fields):]:
        ax.axis("off")
    handles, names = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=2, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def vlm_runs(results_dir, target, first_seed_only=False):
    """[(run dir, estimator, n_examples)] of the VLM stages of a target that have predictions;
    with first_seed_only, only the stage of the lowest seed of every estimator"""
    runs = []
    for run in sorted(pathlib.Path(results_dir, "vlm_proprioception").glob("vlm_*")):
        if not (run / "predictions.csv").exists() or not (run / "results.csv").exists():
            continue
        results = pd.read_csv(run / "results.csv")
        results = results[results.regressor.str.startswith("vlm-") & (results.target == target)]
        if len(results) and "fake" not in results.regressor.iloc[0]:
            estimator = results.estimator.iloc[0] if "estimator" in results else results.regressor.iloc[0]
            runs.append((run, estimator, results.k.iloc[0], results.seed.iloc[0]))
    if first_seed_only:
        first = {}
        for entry in runs:
            if entry[1] not in first or entry[3] < first[entry[1]][3]:
                first[entry[1]] = entry
        runs = [entry for entry in runs if first[entry[1]] is entry]
    return [entry[:3] for entry in runs]


def draw_target(all_results, results_dir, target, out_dir, suffix=""):
    """The figures of one target: vlm_field_errors<suffix>.png/.pdf and one
    vlm_tracking_<run>.png/.pdf per VLM stage. Returns the file names and the errors."""
    fields = fields_of(all_results, target)
    errors, notes, frames = field_errors(all_results, target)
    files = {"field_errors": f"vlm_field_errors{suffix}.png", "tracking": []}
    for kind in ["pdf", "png"]:
        plot_field_errors(errors, fields, out_dir / f"vlm_field_errors{suffix}.{kind}", notes=notes)
    pd.DataFrame(errors).reindex(fields).to_csv(out_dir / f"vlm_field_errors{suffix}.csv")
    for run, estimator, n in vlm_runs(results_dir, target, first_seed_only=True):
        predictions = pd.read_csv(run / "predictions.csv")
        name = f"{label(estimator)}, {len(predictions)} test frames (band: ±sigma)"
        for kind in ["pdf", "png"]:
            plot_tracking(predictions, fields, name, out_dir / f"vlm_tracking_{run.name}.{kind}")
        files["tracking"].append((label(estimator, n), f"vlm_tracking_{run.name}.png", run))
    return files, errors, notes, frames


def main(results_dir, out_dir):
    results_dir, out_dir = pathlib.Path(results_dir), pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_results = pd.read_csv(next(results_dir.glob("vlm_compare/*/all_results.csv")))
    targets = list(dict.fromkeys(all_results.target))
    for target in targets:
        draw_target(all_results, results_dir, target, out_dir, "" if len(targets) == 1 else f"_{target}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
