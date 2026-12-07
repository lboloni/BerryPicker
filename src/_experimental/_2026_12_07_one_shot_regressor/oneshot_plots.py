"""
oneshot_plots.py

The per-field graphs of Compare_OneShot.ipynb (PLAN-OneShotRegressor.md,
step 6). Each plot function writes <name>.png, <name>.pdf and <name>.csv (the
data of the figure, the table view) into out, and returns the figure.

Most graphs show a field on the scale from the constant predictor const-mid
(gain 0) to the ridge on all the labeled frames ref-ridge-kall (gain 1); a
field where that ridge is not better than the constant by margin is "not
learnable" and is greyed out.
"""
import pathlib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from visual_proprioception.transfer.transfer_models import RidgeRegressor

matplotlib.rcParams["pdf.fonttype"] = 42

INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
TRACK_COLORS = {"A": "#257de0", "B": "#f47230", "ref": "#8c8c8c"}
# categorical slots in their fixed order; at most 3 where all pairs are on screen (scatter, lines)
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
DIVERGING = LinearSegmentedColormap.from_list("blue_red", ["#ec4647", "#efefef", "#257de0"])
DIVERGING.set_bad("#d9d9d9")


def style(ax):
    ax.grid(axis="both", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=7)


def save(fig, out, name, table):
    out = pathlib.Path(out)
    for suffix in ["png", "pdf"]:
        fig.savefig(out / f"{name}.{suffix}", bbox_inches="tight", dpi=150)
    table.to_csv(out / f"{name}.csv", index=False)
    return fig


def fields_of(results):
    return list(dict.fromkeys(results["joint"]))


def is_written(method, agent):
    """A regressor written by an agent (not a baseline, a reference or a separation row)"""
    return agent not in ("none", "ref") and "+" not in method


# ---------------------------------------------------------------------------
# the gain table
# ---------------------------------------------------------------------------

def gain_table(results, margin):
    """Per sp_run, track, method and field: the RMSE (mean over images and
    sessions), the constant (const-mid) and the ceiling (ref-ridge-kall), the
    gain (const - rmse) / (const - ceiling) and whether the field is learnable"""
    results = results.assign(agent=results["agent"].fillna("ref"))
    table = results.groupby(["sp_run", "track", "method", "agent", "joint", "unit"], as_index=False)[
        ["rmse", "rmse_physical"]].mean()
    ends = results[results["method"].isin(["const-mid", "ref-ridge-kall"])].pivot_table(
        index=["sp_run", "joint"], columns="method", values="rmse").reset_index()
    ends = ends.rename(columns={"const-mid": "const", "ref-ridge-kall": "ceiling"})
    table = table.merge(ends, on=["sp_run", "joint"])
    table["learnable"] = table["const"] - table["ceiling"] > margin
    table["gain"] = ((table["const"] - table["rmse"]) / (table["const"] - table["ceiling"])).where(table["learnable"])
    order = fields_of(results)
    return table.sort_values("joint", key=lambda joints: joints.map(order.index), kind="stable")


def method_order(table):
    """The methods sorted by track, then by the mean RMSE over the fields"""
    means = table.groupby(["track", "method"])["rmse"].mean().reset_index()
    means["t"] = means["track"].map({"A": 0, "B": 1, "ref": 2})
    return list(means.sort_values(["t", "rmse"])["method"])


# ---------------------------------------------------------------------------
# 1. the error per field
# ---------------------------------------------------------------------------

def plot_field_bars(table, out, name):
    fields = fields_of(table)
    methods = method_order(table)
    fig, axes = plt.subplots(1, len(fields), figsize=(3 * len(fields), 0.22 * len(methods) + 1.2), sharey=True)
    for ax, field in zip(axes, fields):
        t = table[table["joint"] == field].set_index("method").reindex(methods)
        y = np.arange(len(methods))
        ax.barh(y, t["rmse_physical"], color=[TRACK_COLORS[k] for k in t["track"]], height=0.75, edgecolor="white", linewidth=1)
        span = t["rmse_physical"] / t["rmse"]
        for column, ls in [("const", "--"), ("ceiling", ":")]:
            ax.axvline((t[column] * span).mean(), color=INK, linestyle=ls, linewidth=1)
        ax.set_yticks(y, methods)
        ax.invert_yaxis()
        ax.set_title(f"{field} ({t['unit'].iloc[0]})" + ("" if t["learnable"].iloc[0] else "\nnot learnable"),
                     fontsize=8, color=INK)
        ax.set_xlabel("RMSE", fontsize=7, color=INK2)
        style(ax)
    handles = [matplotlib.patches.Patch(color=c, label="reference" if k == "ref" else f"track {k}") for k, c in TRACK_COLORS.items()]
    handles += [matplotlib.lines.Line2D([], [], color=INK, linestyle="--", label="const-mid"),
                matplotlib.lines.Line2D([], [], color=INK, linestyle=":", label="ridge, all frames")]
    fig.legend(handles=handles, loc="upper center", ncol=5, fontsize=7, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout()
    return save(fig, out, name, table)


# ---------------------------------------------------------------------------
# 2. methods x fields, the fraction of the reachable gain
# ---------------------------------------------------------------------------

def heatmap(ax, matrix, rows, cols, norm, fmt="{:.2f}"):
    image = ax.imshow(np.ma.masked_invalid(matrix), cmap=DIVERGING, norm=norm, aspect="auto")
    ax.set_xticks(range(len(cols)), cols, rotation=30, ha="right")
    ax.set_yticks(range(len(rows)), rows)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            v = matrix[i, j]
            ax.text(j, i, "n/l" if np.isnan(v) else fmt.format(v), ha="center", va="center", fontsize=6, color=INK)
    ax.tick_params(labelsize=7, colors=INK2, length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    return image


def plot_gain_heatmap(table, out, name):
    fields = fields_of(table)
    methods = method_order(table)
    matrix = table.pivot_table(index="method", columns="joint", values="gain", dropna=False).reindex(index=methods, columns=fields)
    fig, ax = plt.subplots(figsize=(1.0 * len(fields) + 2.5, 0.25 * len(methods) + 1.2))
    image = heatmap(ax, matrix.to_numpy(dtype=float), methods, fields, TwoSlopeNorm(vcenter=0, vmin=-1, vmax=1))
    fig.colorbar(image, ax=ax, shrink=0.6).set_label("gain: 0 = const-mid, 1 = ridge on all frames", fontsize=7)
    ax.set_title("Fraction of the reachable gain per field (n/l: not learnable)", fontsize=8, color=INK)
    fig.tight_layout()
    return save(fig, out, name, matrix.reset_index())


# ---------------------------------------------------------------------------
# 3. the K-shot curves per field, with the written regressors
# ---------------------------------------------------------------------------

def plot_kshot_fields(results, table, out, name):
    fields = fields_of(results)
    ref = results[(results["track"] == "ref") & (results["regressor"] == "ridge")]
    ref = ref.groupby(["joint", "k"], as_index=False)["rmse"].mean()
    written = table[[is_written(m, a) for m, a in zip(table["method"], table["agent"])]]
    fig, axes = plt.subplots(2, -(-len(fields) // 2), figsize=(4.6 * -(-len(fields) // 2), 6.4), squeeze=False)
    rows = [ref.assign(kind="ridge")]
    for ax, field in zip(axes.flat, fields):
        curve = ref[ref["joint"] == field].sort_values("k")
        ax.plot(curve["k"], curve["rmse"], color=INK, marker="o", markersize=4, linewidth=2, label="ridge, K frames")
        t = table[table["joint"] == field]
        ax.axhline(t["const"].iloc[0], color=INK2, linestyle="--", linewidth=1, label="const-mid")
        lines = written[written["joint"] == field].sort_values("rmse")
        for _, w in lines.iterrows():
            ax.axhline(w["rmse"], color=TRACK_COLORS[w["track"]], linewidth=1, alpha=0.8)
        # one label per group of lines closer than 3% of the axis range
        low, high = ax.get_ylim()
        groups = []
        for _, w in lines.iterrows():
            if groups and w["rmse"] - groups[-1][0] < 0.03 * (high - low):
                groups[-1][1].append(w["method"])
            else:
                groups.append((w["rmse"], [w["method"]]))
        for value, methods in groups:
            ax.annotate(", ".join(methods), (1.0, value), xycoords=("axes fraction", "data"), fontsize=5,
                        color=INK2, va="center", xytext=(2, 0), textcoords="offset points")
        ax.set_xscale("log")
        ax.set_title(field, fontsize=8, color=INK)
        ax.set_xlabel("labeled frames K", fontsize=7, color=INK2)
        ax.set_ylabel("RMSE (normalized)", fontsize=7, color=INK2)
        style(ax)
    for ax in list(axes.flat)[len(fields):]:
        ax.axis("off")
    handles = [matplotlib.lines.Line2D([], [], color=INK, marker="o", label="ridge on K frames"),
               matplotlib.lines.Line2D([], [], color=INK2, linestyle="--", label="const-mid")]
    handles += [matplotlib.lines.Line2D([], [], color=TRACK_COLORS[k], label=f"written, track {k}") for k in "AB"]
    fig.legend(handles=handles, loc="upper center", ncol=4, fontsize=7, frameon=False, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout()
    rows.append(written.assign(kind="written")[["joint", "method", "rmse", "kind"]])
    return save(fig, out, name, pd.concat(rows, ignore_index=True))


# ---------------------------------------------------------------------------
# 4. the spread over the image seeds
# ---------------------------------------------------------------------------

def plot_seed_strip(results, table, out, name):
    fields = fields_of(results)
    methods = [m for m in method_order(table) if not m.startswith("ref-")]
    data = results[results["method"].isin(methods)].groupby(["method", "track", "image_seed", "joint"], as_index=False)["rmse"].mean()
    fig, axes = plt.subplots(1, len(fields), figsize=(2.6 * len(fields), 0.22 * len(methods) + 1.2), sharey=True)
    for ax, field in zip(axes, fields):
        d = data[data["joint"] == field]
        for i, method in enumerate(methods):
            m = d[d["method"] == method]
            if m.empty:
                continue
            color = TRACK_COLORS[m["track"].iloc[0]]
            ax.scatter(m["rmse"], np.full(len(m), i), s=14, color=color, edgecolor="white", linewidth=0.8, zorder=3)
            ax.plot([m["rmse"].mean()] * 2, [i - 0.35, i + 0.35], color=INK, linewidth=1.5, zorder=4)
        ax.axvline(table[table["joint"] == field]["const"].iloc[0], color=INK2, linestyle="--", linewidth=1)
        ax.set_yticks(range(len(methods)), methods)
        ax.invert_yaxis()
        ax.set_title(field, fontsize=8, color=INK)
        ax.set_xlabel("RMSE (normalized)", fontsize=7, color=INK2)
        style(ax)
    handles = [matplotlib.lines.Line2D([], [], color=TRACK_COLORS[k], marker="o", linestyle="", label=f"one image, track {k}") for k in "AB"]
    handles += [matplotlib.lines.Line2D([], [], color=INK, label="mean over images"),
                matplotlib.lines.Line2D([], [], color=INK2, linestyle="--", label="const-mid")]
    fig.legend(handles=handles, loc="upper center", ncol=4, fontsize=7, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout()
    return save(fig, out, name, data)


# ---------------------------------------------------------------------------
# 5. track A against track B on the same image
# ---------------------------------------------------------------------------

def plot_track_pairs(results, out, name):
    fields = fields_of(results)
    data = results[[is_written(m, a) for m, a in zip(results["method"], results["agent"].fillna("ref"))]]
    data = data.groupby(["agent", "condition", "image_seed", "joint"], as_index=False)["rmse"].mean()
    pairs = [(agent, n) for agent in sorted(data["agent"].unique()) for n in "0123"
             if {f"A{n}", f"B{n}"} <= set(data[data["agent"] == agent]["condition"])]
    if not pairs:
        print("no A/B pairs")
        return None
    fig, axes = plt.subplots(1, len(fields), figsize=(0.9 * len(pairs) * len(fields) + 2, 3.2), sharey=False)
    for ax, field in zip(axes, fields):
        for p, (agent, n) in enumerate(pairs):
            d = data[(data["agent"] == agent) & (data["joint"] == field)].pivot_table(
                index="image_seed", columns="condition", values="rmse")
            for _, row in d.iterrows():
                ax.plot([2 * p, 2 * p + 1], [row[f"A{n}"], row[f"B{n}"]], color=INK2, linewidth=0.8)
            ax.scatter([2 * p] * len(d), d[f"A{n}"], color=TRACK_COLORS["A"], s=14, zorder=3)
            ax.scatter([2 * p + 1] * len(d), d[f"B{n}"], color=TRACK_COLORS["B"], s=14, zorder=3)
        ax.set_xticks(range(2 * len(pairs)), [f"{a}\n{t}{n}" for a, n in pairs for t in "AB"], fontsize=5)
        ax.set_title(field, fontsize=8, color=INK)
        ax.set_ylabel("RMSE (normalized)", fontsize=7, color=INK2)
        style(ax)
    handles = [matplotlib.lines.Line2D([], [], color=TRACK_COLORS[k], marker="o", linestyle="", label=f"track {k}") for k in "AB"]
    handles.append(matplotlib.lines.Line2D([], [], color=INK2, label="same image"))
    fig.legend(handles=handles, loc="upper center", ncol=3, fontsize=7, frameon=False, bbox_to_anchor=(0.5, 1.05))
    fig.tight_layout()
    return save(fig, out, name, data)


# ---------------------------------------------------------------------------
# 6. separating the LLM from the tools, per field
# ---------------------------------------------------------------------------

def plot_separation(table, out, name):
    """For each written LLM method: its gain per field next to its replay, its
    permuted W, the scripted agent from its pose, and the scripted agent in the
    same condition"""
    fields = fields_of(table)
    bases = sorted({m for m, a in zip(table["method"], table["agent"]) if is_written(m, a) and a != "scripted"})
    if not bases:
        print("no LLM sessions: nothing to separate")
        return None
    fig, axes = plt.subplots(len(bases), 1, figsize=(1.4 * len(fields) + 2, 2.6 * len(bases)), squeeze=False)
    rows = []
    for ax, base in zip(axes[:, 0], bases):
        condition = base.split("-")[-1] if not base.endswith("-nocompute") else base.split("-")[-2]
        variants = [base, base + "+replay", base + "+permuted", base + "+scripted-llmpose", f"scripted-{condition}"]
        labels = ["LLM", "replay of its labels", "columns permuted", "scripted, LLM pose", "scripted"]
        variants = [(v, l) for v, l in zip(variants, labels) if v in set(table["method"])]
        width = 0.8 / len(variants)
        for i, (variant, label) in enumerate(variants):
            t = table[table["method"] == variant].set_index("joint").reindex(fields)
            x = np.arange(len(fields)) + (i - (len(variants) - 1) / 2) * width
            ax.bar(x, t["gain"].fillna(0), width=width * 0.9, color=SERIES[i], label=label)
            rows.append(t.reset_index().assign(base=base, variant=label))
        ax.axhline(0, color=INK, linewidth=0.8)
        ax.axhline(1, color=INK2, linestyle=":", linewidth=0.8)
        learnable = table[table["method"] == base].set_index("joint").reindex(fields)["learnable"]
        ax.set_xticks(range(len(fields)), [f if l else f"{f}\n(n/l)" for f, l in zip(fields, learnable)], fontsize=7)
        ax.set_ylabel("gain", fontsize=7, color=INK2)
        ax.set_title(base, fontsize=8, color=INK)
        ax.legend(fontsize=6, frameon=False, ncol=len(variants), loc="upper center", bbox_to_anchor=(0.5, -0.18))
        style(ax)
    fig.tight_layout()
    return save(fig, out, name, pd.concat(rows, ignore_index=True))


# ---------------------------------------------------------------------------
# 7. perception per field
# ---------------------------------------------------------------------------

def plot_perception(perception, out, name):
    fields = list(dict.fromkeys(perception["joint"]))
    agents = list(dict.fromkeys(perception["agent"]))[:3]
    fig, axes = plt.subplots(1, len(fields), figsize=(2.6 * len(fields), 2.8))
    for ax, field in zip(axes, fields):
        d = perception[perception["joint"] == field]
        low, high = d[["estimate", "true"]].min().min(), d[["estimate", "true"]].max().max()
        ax.plot([low, high], [low, high], color=INK2, linewidth=0.8, linestyle="--")
        for i, agent in enumerate(agents):
            a = d[d["agent"] == agent]
            ax.scatter(a["true"], a["estimate"], s=16, color=SERIES[i], edgecolor="white", linewidth=0.8, label=agent, zorder=3)
        ax.set_title(field, fontsize=8, color=INK)
        ax.set_xlabel("true", fontsize=7, color=INK2)
        ax.set_ylabel("estimate", fontsize=7, color=INK2)
        style(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(agents), fontsize=7, frameon=False, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    return save(fig, out, name, perception)


# ---------------------------------------------------------------------------
# 8-11: from the saved weights
# ---------------------------------------------------------------------------

def predict(w, z):
    return RidgeRegressor(torch.as_tensor(w, dtype=torch.float32))(z)


def plot_pred_scatter(weights, test, methods, fields, out, name, points, seed=0):
    rows = torch.randperm(test["y"].shape[0], generator=torch.Generator().manual_seed(seed))[:points]
    fig, axes = plt.subplots(len(methods), len(fields), figsize=(2.2 * len(fields), 2.2 * len(methods)), squeeze=False)
    table = []
    for r, method in enumerate(methods):
        prediction = predict(weights[method], test["z"][rows])
        for c, field in enumerate(fields):
            ax = axes[r, c]
            ax.plot([0, 1], [0, 1], color=INK2, linewidth=0.8, linestyle="--")
            ax.scatter(test["y"][rows, c], prediction[:, c], s=4, color=SERIES[r], alpha=0.5, linewidth=0)
            ax.set_xlim(-0.05, 1.05)
            ax.set_ylim(-0.25, 1.25)
            if r == 0:
                ax.set_title(field, fontsize=8, color=INK)
            if c == 0:
                ax.set_ylabel(f"{method}\npredicted", fontsize=7, color=INK2)
            if r == len(methods) - 1:
                ax.set_xlabel("true (normalized)", fontsize=7, color=INK2)
            style(ax)
            table.append(pd.DataFrame({"method": method, "joint": field, "true": test["y"][rows, c].numpy(),
                                       "predicted": prediction[:, c].numpy()}))
    fig.tight_layout()
    return save(fig, out, name, pd.concat(table, ignore_index=True))


def plot_trajectory(weights, test, methods, fields, demo, out, name):
    rows = test["demo_index"] == test["demo_index"].unique()[demo]
    t = np.arange(int(rows.sum()))
    fig, axes = plt.subplots(len(fields), 1, figsize=(9, 1.5 * len(fields)), sharex=True)
    table = {"frame": t}
    for c, (ax, field) in enumerate(zip(axes, fields)):
        ax.plot(t, test["y"][rows, c], color=INK, linewidth=2, label="true")
        table[f"{field}_true"] = test["y"][rows, c].numpy()
        for i, method in enumerate(methods):
            prediction = predict(weights[method], test["z"][rows])[:, c]
            ax.plot(t, prediction, color=SERIES[i], linewidth=1.2, label=method)
            table[f"{field}_{method}"] = prediction.numpy()
        ax.set_ylabel(field, fontsize=7, color=INK2)
        style(ax)
    axes[-1].set_xlabel("frame of the test demonstration", fontsize=7, color=INK2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(methods) + 1, fontsize=7, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout()
    return save(fig, out, name, pd.DataFrame(table))


def direction_scale(records, tests, fields):
    """Per record (one saved W) and field: the correlation of the prediction
    with the truth (scale-free) and the calibration slope cov(pred, y) / var(y).
    A constant prediction has no correlation (NaN)."""
    rows = []
    for rec in records:
        test = tests[rec["test_latents"]]
        prediction = predict(rec["W"], test["z"])
        for c, field in enumerate(fields):
            p, y = prediction[:, c] - prediction[:, c].mean(), test["y"][:, c] - test["y"][:, c].mean()
            corr = float((p * y).sum() / (p.norm() * y.norm())) if p.norm() > 1e-9 else np.nan
            rows.append({**{k: rec[k] for k in ("sp_run", "method", "image_seed", "session")}, "joint": field,
                         "corr": corr, "slope": float((p * y).sum() / (y * y).sum()) if p.norm() > 1e-9 else np.nan})
    return pd.DataFrame(rows)


def plot_direction_scale(table, out, name):
    fields = list(dict.fromkeys(table["joint"]))
    mean = table.groupby(["method", "joint"])[["corr", "slope"]].mean()
    methods = list(mean["corr"].groupby("method").mean().sort_values(ascending=False).index)
    fig, axes = plt.subplots(1, 2, figsize=(2 * (1.0 * len(fields) + 2.5), 0.25 * len(methods) + 1.4))
    for ax, column, norm, label in [(axes[0], "corr", TwoSlopeNorm(vcenter=0, vmin=-1, vmax=1), "correlation with the truth"),
                                    (axes[1], "slope", TwoSlopeNorm(vcenter=1, vmin=0, vmax=2), "calibration slope (1 = right scale; n/l: constant)")]:
        matrix = mean[column].unstack().reindex(index=methods, columns=fields).to_numpy(dtype=float)
        image = heatmap(ax, matrix, methods, fields, norm)
        fig.colorbar(image, ax=ax, shrink=0.6)
        ax.set_title(label if column == "slope" else label + " (n/l: constant)", fontsize=8, color=INK)
    fig.tight_layout()
    return save(fig, out, name, mean.reset_index())


def weight_cosine(records, ceilings, fields):
    """Per record and field: the cosine between the slopes of the written column
    and those of the ridge on all frames (NaN for a column without slopes)"""
    rows = []
    for rec in records:
        w, ref = torch.as_tensor(rec["W"])[:-1], ceilings[rec["sp_run"]][:-1]
        for c, field in enumerate(fields):
            norm = w[:, c].norm() * ref[:, c].norm()
            rows.append({**{k: rec[k] for k in ("sp_run", "method", "image_seed", "session")}, "joint": field,
                         "cosine": float(w[:, c] @ ref[:, c] / norm) if norm > 1e-12 else np.nan})
    return pd.DataFrame(rows)


def plot_weight_cosine(table, out, name):
    fields = list(dict.fromkeys(table["joint"]))
    mean = table.groupby(["method", "joint"])["cosine"].mean().unstack()
    methods = list(mean.mean(axis=1).sort_values(ascending=False).index)
    matrix = mean.reindex(index=methods, columns=fields)
    fig, ax = plt.subplots(figsize=(1.0 * len(fields) + 2.5, 0.25 * len(methods) + 1.2))
    image = heatmap(ax, matrix.to_numpy(dtype=float), methods, fields, TwoSlopeNorm(vcenter=0, vmin=-1, vmax=1))
    fig.colorbar(image, ax=ax, shrink=0.6).set_label("cosine with the ridge on all frames", fontsize=7)
    ax.set_title("Direction of the written slopes per field (n/l: no slopes)", fontsize=8, color=INK)
    fig.tight_layout()
    return save(fig, out, name, matrix.reset_index())
