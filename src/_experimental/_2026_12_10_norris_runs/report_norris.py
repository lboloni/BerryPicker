"""report_norris.py (PLAN-Norris-2026-12-09, W9, phase 14): calls the other analysis scripts for
what has run in a workspace, writes the tables of section 8 and <out>/SUMMARY.md.

The tables (CSV and Markdown):
- methods.csv: per configuration, level and method, the error (mlp, mean over the seeds) at
  K = 20, 100, all, the ratio to the better R1 at K = all, and the mark estimable;
- regressors.csv: mlp, ridge and knn at K = 20;
- learning_curves.png: the error over K per configuration (L1), one line per method;
- calibration.csv/.yaml, own_encoder.yaml, GATES.yaml when their stages ran;
- transfers.csv: per pair and variant, the ratio to the better R1 and the mark "beats" of bootstrap.py;
- per_dimension.csv, per_role.csv, effective_rank.csv, cka.csv, decodability.csv, distances.csv.
The answers of SUMMARY.md are written from the gate and mark columns only.

usage: python report_norris.py <workspace> <out> [<log.jsonl>]"""
import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

import analyze_latents  # noqa: E402
import bootstrap  # noqa: E402
import calibrate  # noqa: E402
import choose_own  # noqa: E402
import collect  # noqa: E402
import distance  # noqa: E402
import gates  # noqa: E402
import per_dimension  # noqa: E402


def mlp_errors(table, split="test"):
    """the error of each (configuration, level, method, K) with mlp (constants: their own), mean over the seeds"""
    t = table[(table["split"] == split) & ((table["regressor"] == "mlp") | table["method"].isin(["mean", "median"]))]
    e = t.groupby(["configuration", "level", "method", "k_all", "k", "seed"])["rmse"].mean()
    e = e.groupby(["configuration", "level", "method", "k_all", "k"]).agg(["mean", "count"]).reset_index()
    e["K"] = [("all" if a else int(k)) for a, k in zip(e["k_all"], e["k"])]
    return e.rename(columns={"mean": "error", "count": "seeds"})


def methods_table(table, estimable):
    e = mlp_errors(table)
    e = e[e["K"].isin([20, 100, "all"])]
    wide = e.pivot_table(index=["configuration", "level", "method"], columns="K", values="error").reset_index()
    wide.columns = [f"K={c}" if c in (20, 100, "all") else c for c in wide.columns]
    if "K=all" in wide:
        r1 = wide[wide["method"].isin(bootstrap.R1)].groupby(["configuration", "level"])["K=all"].min()
        wide["ratio_r1"] = wide["K=all"] / wide.set_index(["configuration", "level"]).index.map(r1).values
    if len(estimable):
        mark = estimable[estimable["k_all"]].set_index(["configuration", "level"])["estimable"]
        wide["estimable"] = wide.set_index(["configuration", "level"]).index.map(mark).values
    return wide


def regressors_table(table):
    t = table[(table["split"] == "test") & ~table["k_all"] & (table["k"] == 20)
              & table["regressor"].isin(["mlp", "ridge", "knn"])]
    e = t.groupby(["configuration", "level", "method", "regressor", "seed"])["rmse"].mean() \
        .groupby(["configuration", "level", "method", "regressor"]).mean()
    return e.unstack("regressor").reset_index()


def learning_curves(table, path):
    e = mlp_errors(table)
    e = e[e["level"] == "L1"]
    configs = sorted(e["configuration"].unique())
    if not configs:
        return
    fig, axes = plt.subplots(1, len(configs), figsize=(4 * len(configs), 3.5), squeeze=False)
    for ax, config in zip(axes[0], configs):
        rows = e[e["configuration"] == config]
        top = rows[rows["k_all"]]["k"].max()
        for method, curve in rows.groupby("method"):
            x = [top * 2 if a else k for a, k in zip(curve["k_all"], curve["k"])]
            order = sorted(range(len(x)), key=x.__getitem__)
            ax.plot([x[i] for i in order], [curve["error"].iloc[i] for i in order], marker=".", label=method)
        ax.set_xscale("log")
        ax.set_title(config, fontsize=9)
        ax.set_xlabel("K (rightmost: all)")
    axes[0][0].set_ylabel("normalized RMSE")
    axes[0][-1].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def transfers_table(workspace, table):
    pairs = table[(table["pair"] != "") & (table["split"] == "test")]
    comparisons = pairs[["method", "configuration", "level"]].drop_duplicates().rename(columns={"method": "method_a"})
    if not len(comparisons):
        return pd.DataFrame()
    result = bootstrap.bootstrap_table(workspace, table, comparisons)
    if not len(result):
        return result
    names = pairs[["method", "configuration", "level", "pair", "variant"]].drop_duplicates()
    return result.merge(names.rename(columns={"method": "method_a"}), on=["method_a", "configuration", "level"])


def markdown(frame, digits=4):
    if not len(frame):
        return "(none)\n"
    frame = frame.round(digits) if hasattr(frame, "round") else frame
    columns = [str(c) for c in frame.columns]
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def answers(found):
    """the answers of phase 14, from the gate and mark columns"""
    out = []
    g = found.get("gates", {})
    if "G1" in g:
        out.append(f"1. A calibrated own encoder beats the better R1 (ratio <= 0.95) on "
                   f"{g['G1']['configurations_holding']} of 5 real arms: G1 {g['G1']['outcome']} (GATES.yaml).")
    if "G2" in g:
        out.append(f"2. C1 worse than the own encoder on {g['G2']['c1_worse']} of 5 arms; C2 succeeds in "
                   f"{g['G2']['c2_succeeding']} of 6 directions: G2 {g['G2']['outcome']} (GATES.yaml).")
    transfers = found.get("transfers")
    if transfers is not None and len(transfers):
        between = transfers[transfers["method_a"].str.startswith("transfer-") & (transfers["k"] == "all")]
        if len(between):
            out.append(f"3. Transfers between robots that beat the better R1 at K = all: "
                       f"{int(between['beats'].sum())} of {len(between)} (transfers.csv).")
        combined = transfers[transfers["method_a"].str.startswith(("concat-", "warm-")) & (transfers["k"] == "all")]
        if len(combined):
            out.append(f"4. Concatenated or warm-started encoders that beat the better R1 at K = all: "
                       f"{int(combined['beats'].sum())} of {len(combined)} (transfers.csv).")
        variants = transfers[(transfers["variant"] != "") & (transfers["variant"] != "orig->orig") & (transfers["k"] == "all")]
        if len(variants):
            out.append(f"6. Transfers on derived datasets that beat the better R1 at K = all: "
                       f"{int(variants['beats'].sum())} of {len(variants)} (transfers.csv).")
        vae = transfers[transfers["method_a"].str.startswith("vae-") & (transfers["k"] == "all")]
        if len(vae):
            out.append(f"7. VAE transfers that beat the better R1 at K = all: {int(vae['beats'].sum())} of "
                       f"{len(vae)} (transfers.csv).")
    ranks = found.get("effective_rank")
    if ranks is not None and len(ranks):
        means = ranks.groupby("method")["effective_rank"].mean().round(1)
        out.append("5. The mean effective rank of the test latents per method: "
                   + ", ".join(f"{m} {v}" for m, v in means.items()) + " (effective_rank.csv).")
    dist = found.get("distances")
    if dist is not None and len(dist):
        out.append("8. Distance maps drawn: " + ", ".join(f"{r.distance} ({r.points} points, stress {r.stress:.3f})"
                                                       for r in dist.itertuples()) + " (distances.csv).")
    return out


def log_summary(path):
    """what ran, failed, was skipped: the counts of the events of the driver's log"""
    if path is None or not pathlib.Path(path).exists():
        return []
    events = [json.loads(line) for line in open(path) if line.strip()]
    counts = pd.Series([e.get("event") for e in events]).value_counts()
    return [f"- {event}: {count}" for event, count in counts.items()]


def report(workspace, out, log=None, which_distance=()):
    """which_distance: the distances to compute here (a, b, c); by default none, and the answer 8
    is read from <out>/distance/distances.csv of the distance units"""
    out.mkdir(parents=True, exist_ok=True)
    table = collect.collect(workspace)
    table.to_csv(out / "all_results.csv", index=False)
    incomplete = collect.incomplete(table)
    incomplete.to_csv(out / "incomplete.csv", index=False)
    found = {}
    estimable = bootstrap.estimable_table(table)
    estimable.to_csv(out / "estimable.csv", index=False)
    methods = methods_table(table, estimable)
    methods.to_csv(out / "methods.csv", index=False)
    regressors = regressors_table(table)
    regressors.to_csv(out / "regressors.csv", index=False)
    learning_curves(table, out / "learning_curves.png")
    sections = {"The methods (mlp, mean over the seeds)": methods,
                "The regressors at K = 20": regressors}
    if table["method"].str.startswith("cal-").any():
        grid = calibrate.ratios(table)
        grid.to_csv(out / "calibration.csv", index=False)
        recipes = calibrate.choose(grid)
        yaml.safe_dump(recipes, open(out / "calibration.yaml", "w"), sort_keys=False)
        sections["The calibration (selection split, ratio to the better R1)"] = pd.DataFrame(
            [{"kind": k, **v} for k, v in recipes.items()])
    selection = table[(table["split"] == "selection") & table["method"].isin(choose_own.OWN)]
    if len(selection):
        yaml.safe_dump(choose_own.choose(table), open(out / "own_encoder.yaml", "w"))
    own_path = out / "own_encoder.yaml"
    found["gates"] = {}
    if own_path.exists():
        found["gates"]["G1"] = gates.g1(table, yaml.safe_load(open(own_path)))
    if table["method"].str.startswith("half-").any():
        found["gates"]["G2"] = gates.g2(table, gates.bootstrap_beats(workspace, table))
    if found["gates"]:
        yaml.safe_dump(found["gates"], open(out / "GATES.yaml", "w"), sort_keys=False)
    found["transfers"] = transfers_table(workspace, table)
    found["transfers"].to_csv(out / "transfers.csv", index=False)
    if len(found["transfers"]):
        sections["The transfers (ratio to the better R1, bootstrap interval)"] = found["transfers"][
            ["pair", "variant", "method_a", "level", "k", "ratio", "low", "high", "beats", "seeds"]]
    roles = yaml.safe_load(open(per_dimension.ROLES)) if per_dimension.ROLES.exists() else {}
    dims = per_dimension.per_dimension(table, roles)
    dims.to_csv(out / "per_dimension.csv", index=False)
    per_dimension.per_role(dims).to_csv(out / "per_role.csv", index=False)
    found["effective_rank"], pairs = analyze_latents.analyze(workspace, table)
    found["effective_rank"].to_csv(out / "effective_rank.csv", index=False)
    pairs.to_csv(out / "cka.csv", index=False)
    analyze_latents.decodability(table).to_csv(out / "decodability.csv", index=False)
    rows = distance.run_a(workspace, table, out, sorted(table["configuration"].unique())) if "a" in which_distance else []
    if {"b", "c"} & set(which_distance):
        rows += distance.run_transfer(table, out, distance.EIGHT, which_distance)
    found["distances"] = pd.DataFrame(rows)
    if rows:
        found["distances"].to_csv(out / "distances.csv", index=False)
    elif (out / "distance" / "distances.csv").exists():
        found["distances"] = pd.read_csv(out / "distance" / "distances.csv")

    lines = ["# SUMMARY of the Norris run", "", f"Workspace: `{workspace}`. Written by `report_norris.py`.", "",
             "## What ran", "", f"- regressor stages: {table['run'].nunique()}",
             f"- incomplete cells (fewer than 3 seeds): {len(incomplete)} (incomplete.csv)"]
    lines += log_summary(log)
    lines += ["", "## The gates", ""]
    lines += [f"- {gate}: **{value['outcome']}**" for gate, value in found["gates"].items()] or ["(not yet)"]
    lines += ["", "## The answers", ""] + (answers(found) or ["(none yet)"]) + [""]
    for title, frame in sections.items():
        lines += [f"## {title}", "", markdown(frame)]
    (out / "SUMMARY.md").write_text("\n".join(lines))
    return found


if __name__ == "__main__":
    report(pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else None)
    print("SUMMARY.md ->", sys.argv[2])
