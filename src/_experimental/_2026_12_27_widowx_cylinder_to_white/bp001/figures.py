"""All the graphs of the report, in one style; each is saved as PDF and as PNG.

results: (image set, encoder) -> what the stages have written for it (load_results). An encoder
has the same color and marker in all graphs, and the order is that of ENCODERS, not of the
results.
"""

import json
import pathlib

import matplotlib
matplotlib.use("Agg")
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from changes import THRESHOLDS
from pairs import CHANGES, JOINTS

INK, SECONDARY, GRID = "#191919", "#666666", "#e7e7e7"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
# a color for each kind of encoder, a marker for each encoder; the references are gray
ENCODERS = {
    "vgg19_randproj": (BLUE, "o"), "resnet50_randproj": (BLUE, "s"), "vit_randproj": (BLUE, "^"),
    "vgg19_ptun": (ORANGE, "o"), "resnet50_ptun": (ORANGE, "s"), "vit_ptun": (ORANGE, "^"),
    "vae": (AQUA, "o"), "vae_gan": (AQUA, "s"), "vq_vae": (AQUA, "^"),
    "act_resnet18": (YELLOW, "o"), "resnet18_randproj": (YELLOW, "s"),
    "joints": ("#666666", "D"), "pixels_randproj": ("#999999", "v"), "vgg19_untrained": ("#b8b8b8", "P")}
SETS = {"A": "wide", "B": "robot range", "C": "white area", "D": "cylinder", "E": "gripper", "F": "wrist camera"}
CHANGE_STYLES = dict(zip(CHANGES, [("#b8b8b8", ":"), (INK, "-"), (INK, "--"), ("#8a8a8a", "-.")]))
WIDTH = 7.2

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "axes.edgecolor": SECONDARY, "xtick.color": SECONDARY, "ytick.color": SECONDARY,
    "axes.labelcolor": INK, "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID,
    "grid.linewidth": 0.5, "axes.axisbelow": True, "lines.linewidth": 1.2, "legend.frameon": False})


def save_figure(figure, path):
    """path: without the extension."""
    figure.savefig(f"{path}.pdf", bbox_inches="tight")
    figure.savefig(f"{path}.png", dpi=300, bbox_inches="tight")
    plt.close(figure)


def load_results(results_path, runs):
    """runs: (image set, encoder) -> the directory of the run of bp001_encoder."""
    results = {}
    for key, run in runs.items():
        directory = pathlib.Path(results_path, run)
        results[key] = {path.stem: pd.read_csv(path) for path in directory.glob("*.csv")}
        for path in directory.glob("*.npy"):
            results[key][path.stem] = np.load(path)
    return results


def sets_of(results, fact=None):
    """The image sets with results; with fact, only those in which it has a probe."""
    return [s for s in SETS if any(key[0] == s and (fact is None or (r["metrics"].fact == fact).any())
                                   for key, r in results.items())]


def encoders_of(results, image_set, table="metrics"):
    return [e for e in ENCODERS if table in results.get((image_set, e), {})]


def metric(results, image_set, encoder, fact, name, probe="MLP", control="none", table="metrics"):
    """The value of all the testing images."""
    t = results[image_set, encoder][table]
    row = t[(t.fact == fact) & (t.metric == name) & (t.probe == probe) & (t.control == control)]
    return row.value.iloc[0] if len(row) else np.nan


def _encoder_axis(ax, encoders):
    ax.set_xticks(range(len(encoders)), encoders, rotation=30, ha="right", rotation_mode="anchor")
    ax.tick_params(axis="x", length=0)


def _probe_legend(figure):
    figure.legend(handles=[Patch(facecolor=SECONDARY, label="linear probe"),
                           Patch(facecolor="white", edgecolor=SECONDARY, hatch="////", label="MLP probe"),
                           Line2D([], [], color=INK, marker="_", linestyle="none", label="shuffled control")],
                  loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)


def _probe_bars(ax, results, image_set, fact, name, control=True):
    """Two bars for each encoder, linear and MLP, with the shuffled control."""
    encoders = encoders_of(results, image_set)
    for k, encoder in enumerate(encoders):
        color = ENCODERS[encoder][0]
        for x, probe in ((k - 0.19, "linear"), (k + 0.19, "MLP")):
            value = metric(results, image_set, encoder, fact, name, probe)
            style = {"facecolor": color} if probe == "linear" else {
                "facecolor": "white", "edgecolor": color, "hatch": "////", "linewidth": 0.8}
            ax.bar(x, value, 0.34, **style)
            if control:
                ax.plot(x, metric(results, image_set, encoder, fact, name, probe, "shuffled"),
                        "_", color=INK, markersize=9, markeredgewidth=1.2)
    _encoder_axis(ax, encoders)


def _rows(results, columns, height, width=WIDTH, label_height=12, fact=None, **options):
    """One row of panels for each image set, with its name at the left; with fact, only the sets in
    which it has a probe."""
    sets = sets_of(results, fact)
    figure, axes = plt.subplots(len(sets), columns, figsize=(width, height * len(sets)), squeeze=False,
                                layout="constrained", **options)
    for row, image_set in zip(axes, sets):
        row[0].annotate(f"{image_set}: {SETS[image_set]}", (0, 1), xytext=(0, label_height), textcoords="offset points",
                        xycoords="axes fraction", fontweight="bold")
    return figure, list(zip(sets, axes))


def by_image_set(results):
    panels = [("visible", "accuracy", "cylinder visible? balanced accuracy"),
              ("position", "error_px", "cylinder position, median error (pixels)"),
              ("fingers_position", "error_px", "fingers position, median error (pixels)")]
    sets = sets_of(results)
    encoders = [e for e in ENCODERS if any((s, e) in results for s in sets)]
    figure, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.1), layout="constrained")
    for ax, (fact, name, label) in zip(axes, panels):
        for k, encoder in enumerate(encoders):
            color, marker = ENCODERS[encoder]
            points = [(x + (k - len(encoders) / 2) * 0.05, metric(results, s, encoder, fact, name))
                      for x, s in enumerate(sets) if (s, encoder) in results]
            points = [p for p in points if not np.isnan(p[1])]
            ax.plot([p[0] for p in points], [p[1] for p in points], color=color, marker=marker, markersize=5,
                    label=encoder)
        ax.set_xticks(range(len(sets)), sets)
        ax.set_xlim(-0.4, len(sets) - 0.6)
        ax.set_xlabel("image set")
        ax.set_title(label)
        ax.set_ylim(bottom=min(0, ax.get_ylim()[0]))
    figure.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 1.0),
                  ncol=min(len(encoders), 7))
    return figure


def presence(results):
    figure, rows = _rows(results, 1, 1.9, width=3.6, fact="visible")
    for image_set, (ax,) in rows:
        _probe_bars(ax, results, image_set, "visible", "accuracy")
        ax.axhline(0.5, color=INK, linewidth=0.8, linestyle="--")
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("balanced accuracy")
    _probe_legend(figure)
    return figure


def position_error(results):
    figure, rows = _rows(results, 1, 1.9, width=3.6, fact="position")
    for image_set, (ax,) in rows:
        _probe_bars(ax, results, image_set, "position", "error_px")
        average = metric(results, image_set, encoders_of(results, image_set)[0], "position", "error_px", "average")
        ax.axhline(average, color=INK, linewidth=0.8, linestyle="--")
        ax.set_ylabel("median error (pixels)")
    _probe_legend(figure)
    return figure


def _position_predictions(results, image_set, encoder, probe):
    p = results[image_set, encoder]["predictions"]
    return p[(p.fact == "position") & (p.probe == probe) & (p.control == "none")].copy()


def position_scatter(results, image_set):
    encoders = encoders_of(results, image_set)
    figure, axes = plt.subplots(2, len(encoders), figsize=(min(WIDTH, 2.0 * len(encoders) + 0.4), 3.8),
                                squeeze=False, layout="constrained", sharex="row", sharey="row")
    for column, encoder in zip(axes.T, encoders):
        color, _ = ENCODERS[encoder]
        for ax, axis in zip(column, ("col", "row")):
            for probe, face, size in (("MLP", "white", 4), ("linear", color, 2)):
                p = _position_predictions(results, image_set, encoder, probe)
                ax.plot(p[f"true_{axis}"], p[f"predicted_{axis}"], "o", markersize=size,
                        markerfacecolor=face, markeredgecolor=color, markeredgewidth=0.8, label=f"{probe} probe")
            ax.plot([0, 256], [0, 256], color=INK, linewidth=0.7)
            ax.set_xlabel(f"true {'column' if axis == 'col' else 'row'} (pixels)")
        column[0].set_title(encoder)
    axes[0, 0].set_ylabel("predicted column (pixels)")
    axes[1, 0].set_ylabel("predicted row (pixels)")
    figure.legend(handles=[Line2D([], [], marker="o", linestyle="none", color=SECONDARY, markersize=4, label="linear probe"),
                           Line2D([], [], marker="o", linestyle="none", color=SECONDARY, markerfacecolor="white",
                                  markersize=4, label="MLP probe")],
                  loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    return figure


def position_map(results, image_set, background=None):
    """The error of each testing image at the true position of the cylinder in the image; background: an
    image of the set, drawn pale."""
    encoders = encoders_of(results, image_set)
    figure, axes = plt.subplots(2, len(encoders), figsize=(min(WIDTH, 1.6 * len(encoders) + 1), 3.6),
                                squeeze=False, layout="constrained", sharex=True, sharey=True)
    colormap = matplotlib.colors.LinearSegmentedColormap.from_list("error", ["#cce3fd", "#6aabf1", "#1b64be", "#0e2a55"])
    errors = {(probe, e): _position_predictions(results, image_set, e, probe) for probe in ("linear", "MLP") for e in encoders}
    for p in errors.values():
        p.insert(0, "error", np.hypot(p.predicted_col - p.true_col, p.predicted_row - p.true_row))
    top = np.percentile(np.concatenate([p.error for p in errors.values()]), 95)
    for row, probe in zip(axes, ("linear", "MLP")):
        for ax, encoder in zip(row, encoders):
            p = errors[probe, encoder]
            if background is not None:
                ax.imshow(background, alpha=0.35, extent=(0, 256, 256, 0))
            points = ax.scatter(p.true_col, p.true_row, c=p.error, cmap=colormap, vmin=0, vmax=top, s=16,
                                edgecolors=SECONDARY, linewidths=0.4)
            ax.set(xlim=(0, 256), ylim=(256, 0), aspect="equal")
            ax.grid(False)
            ax.set_title(encoder if probe == "linear" else "")
        row[0].set_ylabel(f"{probe} probe\nrow (pixels)")
    for ax in axes[1]:
        ax.set_xlabel("column (pixels)")
    figure.colorbar(points, ax=axes, label="error (pixels)", shrink=0.5, extend="max")
    return figure


def robot_pose(results):
    figure, rows = _rows(results, 2, 1.9, gridspec_kw={"width_ratios": [3.2, 1]})
    for image_set, (left, middle) in rows:
        encoders = encoders_of(results, image_set)
        for ax, names in ((left, [f"error_rad_{j}" for j in JOINTS[:-1]]), (middle, ["error_mm_gripper_opening"])):
            for x, name in enumerate(names):
                average = metric(results, image_set, encoders[0], "joints", name, "average")
                ax.plot([x - 0.4, x + 0.4], [average] * 2, color=INK, linewidth=0.8, linestyle="--")
                for k, encoder in enumerate(encoders):
                    color, marker = ENCODERS[encoder]
                    for shift, probe, face in ((-0.05, "linear", color), (0.05, "MLP", "white")):
                        position = x + (k - (len(encoders) - 1) / 2) * 0.7 / len(encoders) + shift
                        value = metric(results, image_set, encoder, "joints", name, probe)
                        ax.plot(position, value, marker, color=color, markerfacecolor=face, markersize=4)
        left.set_xticks(range(6), [j.replace("_", "\n") for j in JOINTS[:-1]])
        left.set_ylabel("mean error (rad)")
        middle.set_xticks([0], ["gripper\nopening"])
        middle.set_ylabel("mean error (mm)")
    _encoder_legend(figure, [e for e in ENCODERS if any((s, e) in results for s in sets_of(results))])
    return figure


def fingers(results):
    """Left: are the fingers in the image, where they are not always (D). Right: their position, where it changes (A to D)."""
    sets = sets_of(results, "fingers_visible") + sets_of(results, "fingers_position")
    sets = [s for s in SETS if s in sets]
    figure, axes = plt.subplots(len(sets), 2, figsize=(WIDTH, 1.9 * len(sets)), squeeze=False, layout="constrained")
    for (left, right), image_set in zip(axes, sets):
        left.annotate(f"{image_set}: {SETS[image_set]}", (0, 1), xytext=(0, 12), textcoords="offset points",
                      xycoords="axes fraction", fontweight="bold")
        for ax, fact, name, label in ((left, "fingers_visible", "accuracy", "fingers in the image?\nbalanced accuracy"),
                                      (right, "fingers_position", "error_px", "fingers position,\nmedian error (pixels)")):
            if image_set not in sets_of(results, fact):
                ax.set_axis_off()
                ax.text(0.5, 0.5, "–", ha="center", va="center", transform=ax.transAxes)
                continue
            _probe_bars(ax, results, image_set, fact, name)
            line = 0.5 if fact == "fingers_visible" else metric(results, image_set, encoders_of(results, image_set)[0],
                                                                fact, name, "average")
            ax.axhline(line, color=INK, linewidth=0.8, linestyle="--")
            ax.set_ylabel(label)
    _probe_legend(figure)
    return figure


def _encoder_legend(figure, encoders):
    handles = [Line2D([], [], color=ENCODERS[e][0], marker=ENCODERS[e][1], markersize=4, linestyle="none", label=e)
               for e in encoders]
    handles += [Line2D([], [], color=SECONDARY, marker="o", markersize=4, linestyle="none", label="linear probe"),
                Line2D([], [], color=SECONDARY, marker="o", markersize=4, markerfacecolor="white", linestyle="none",
                       label="MLP probe")]
    figure.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=min(len(handles), 7))


def _box(ax, values, x, width, color, hollow=False):
    ax.boxplot([values], positions=[x], widths=[width], whis=(5, 95), showfliers=False, patch_artist=True,
               manage_ticks=False, boxprops={"facecolor": "white" if hollow else color, "edgecolor": color, "linewidth": 0.8},
               medianprops={"color": INK, "linewidth": 1.2}, whiskerprops={"color": SECONDARY, "linewidth": 0.8},
               capprops={"color": SECONDARY, "linewidth": 0.8})


def change_size(results):
    figure, rows = _rows(results, 1, 2.0)
    for image_set, (ax,) in rows:
        encoders = encoders_of(results, image_set, "changes")
        for k, encoder in enumerate(encoders):
            t = results[image_set, encoder]["changes"]
            for x, change in enumerate(CHANGES):
                _box(ax, t[t.change == change]["size"].clip(lower=1e-4),
                     x + (k - (len(encoders) - 1) / 2) * 0.8 / len(encoders), 0.6 / len(encoders), ENCODERS[encoder][0])
        ax.set_yscale("log")
        ax.set_xticks(range(len(CHANGES)), CHANGES)
        ax.set_ylabel("size of the change")
    encoders = [e for e in ENCODERS if any((s, e) in results for s in sets_of(results))]
    figure.legend(handles=[Patch(facecolor=ENCODERS[e][0], label=e) for e in encoders], loc="lower center",
                  bbox_to_anchor=(0.5, 1.0), ncol=min(len(encoders), 7))
    return figure


def changed_values(results):
    columns = max(len(encoders_of(results, s, "changes")) for s in sets_of(results))
    figure, rows = _rows(results, columns, 1.9)
    for image_set, axes in rows:
        encoders = encoders_of(results, image_set, "changes")
        for ax, encoder in zip(axes, encoders):
            for change, curve in zip(CHANGES, results[image_set, encoder]["curves"]):
                color, style = CHANGE_STYLES[change]
                ax.plot(THRESHOLDS, curve, color=color, linestyle=style, label=change)
            ax.set_xscale("log")
            ax.set_title(encoder, loc="right")
            ax.set_xlabel("threshold (spread of the value)")
        for ax in axes[len(encoders):]:
            ax.set_axis_off()
        axes[0].set_ylabel("changed values")
    figure.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4)
    return figure


def image_grid(rows, labels, titles=None, size=0.8):
    """rows: lists of images [H, W, 3] or None; labels: at the left of the rows."""
    columns = max(len(row) for row in rows)
    figure, axes = plt.subplots(len(rows), columns, figsize=(size * columns + 1, size * len(rows)), squeeze=False,
                                gridspec_kw={"wspace": 0.04, "hspace": 0.04})
    for row, images, label in zip(axes, rows, labels):
        for k, ax in enumerate(row):
            ax.set(xticks=[], yticks=[])
            ax.grid(False)
            ax.spines[:].set_visible(False)
            if k < len(images) and images[k] is not None:
                ax.imshow(images[k], interpolation="nearest")
        row[0].set_ylabel(label, rotation=0, ha="right", va="center")
    for ax, title in zip(axes[0], titles or []):
        ax.set_title(title, fontsize=7, pad=2)
    return figure


def occlusion(images, maps):
    """images: [H, W, 3]; maps: the size of the change of the latent, over the image."""
    figure, axes = plt.subplots(2, len(images), figsize=(1.1 * len(images) + 0.8, 2.3), squeeze=False,
                                layout="constrained")
    top = max(m.max() for m in maps)
    for column, image, change in zip(axes.T, images, maps):
        column[0].imshow(image)
        # the centers of the gray squares go from 16 to 240 pixels
        shown = column[1].imshow(change, cmap="Blues", vmin=0, vmax=top, extent=(8, 248, 248, 8))
        column[1].set(xlim=(0, 256), ylim=(256, 0))
        for ax in column:
            ax.set(xticks=[], yticks=[])
            ax.grid(False)
            ax.spines[:].set_visible(False)
    axes[0, 0].set_ylabel("image")
    axes[1, 0].set_ylabel("map")
    figure.colorbar(shown, ax=axes[1].tolist(), label="size of\nthe change")
    return figure
