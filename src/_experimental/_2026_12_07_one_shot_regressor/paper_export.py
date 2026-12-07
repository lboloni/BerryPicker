"""Exports the results of the one-shot regressor flow as LaTeX fragments for the paper
(paper-TBD-DirectWeightProgrammingPropriotransfer, src/generated/oneshot/).

Input: the all_results.csv of the comparison stage (Compare_OneShot.ipynb), one row per
(method, image seed, session, field), with the columns of PLAN-OneShotRegressor.md, step 6:
target, method, regressor, k, k_all, joint, rmse, rmse_physical, unit, sp_run, track, image_seed,
session, encoder, condition, agent, tool_budget, tool_calls, tokens_in, tokens_out, wall_s, failure.
The K-shot references are the rows of track "ref" (ref-<regressor>-k<K>, ref-<regressor>-kall).
If the perception.csv of the comparison stage is next to it, the pose errors are exported too.

Method names (PLAN, step 6): const-mid, rf-mapped, random-W (track A); const-label, ridge-k1,
rf-mapped-anchored (track B); <agent>-<condition>[-nocompute][+replay|+permuted|+scripted-llmpose]
for the sessions, where <agent> is "scripted" or the model id of the LLM.

Output, in --out:
    numbers.tex       \\osrdef{<key>}{<value>} for every number the paper may quote (keys below)
    table-main.tex    mean RMSE over the fields, mean and std over the image seeds and sessions
    table-joints.tex  RMSE per field in physical units
    table-perception.tex  the error of the pose estimates (if perception.csv exists)
    fig-kshot.pdf     (and fig-kshot.csv) ridge-K curves with the one-shot regressors as lines
    MANIFEST.json     where the numbers came from (file, sha256, BerryPicker commit, date)

Keys of numbers.tex (<enc> is EG for the generic encoder, EF for the Franka encoder):
    <enc>/<method>/{mean,std,n}       mean RMSE over the fields (normalized), its std, the draws
    <enc>/<method>/equivk             the K at which ridge-K reaches the same RMSE
    <enc>/<method>/<field>            RMSE of one field, physical units
    <enc>/<method>/{toolcalls,tokensin,tokensout,walls,failures}  session cost (agents only)
    <enc>/kall                        the number of labelled frames of ref-ridge-kall
    pose/<method>/<field>             mean absolute error of the pose estimate, physical units
    images, sessions, rows            the size of the study

No BerryPicker imports: runs with pandas and matplotlib only.
    python3 paper_export.py --results <all_results.csv> --out <paper>/src/generated/oneshot
"""
import argparse
import datetime
import hashlib
import json
import pathlib
import re
import subprocess

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42  # no Type 3 fonts
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# the encoders of the flow (oneshot_flow.ENCODERS), their keys and labels in the paper
ENCODERS = {"randproj-vit_b_16": ("EG", "$E_G$"), "single-vgg19": ("EF", "$E_F$")}
FIELDS = {"height": "height", "distance": "distance", "heading": "heading",
          "wrist_angle": "wrist angle", "wrist_rotation": "wrist rot.", "gripper": "gripper"}
UNITS = {"al5d": "u", "deg": "$^\\circ$", "%": "\\%"}
BASELINES = {"A": ["const-mid", "random-W", "rf-mapped"], "B": ["const-label", "ridge-k1", "rf-mapped-anchored"]}
BASELINE_LABELS = {"const-mid": "middle of the ranges", "random-W": "random $W$", "rf-mapped": "$R_F$ mapped by hand",
                   "const-label": "the label of the image", "ridge-k1": "ridge on the image",
                   "rf-mapped-anchored": "$R_F$ mapped by hand, anchored"}
SUFFIX_LABELS = {"+replay": "replay of its labels", "+permuted": "columns permuted",
                 "+scripted-llmpose": "scripted, with its pose"}
SUFFIX_ORDER = ["", "+replay", "+scripted-llmpose", "+permuted"]
SESSION = re.compile(r"^(?P<agent>.+)-(?P<condition>[AB]\d)(?P<nocompute>-nocompute)?(?P<suffix>\+[\w-]+)?$")


def parse(method):
    """{"kind": ref|baseline|session, ...} for a method name"""
    if method.startswith("ref-"):
        regressor, k = method[4:].rsplit("-k", 1)
        return {"kind": "ref", "regressor": regressor, "k": k}
    m = SESSION.match(method)
    if m and method not in BASELINE_LABELS:
        return {"kind": "session", **m.groupdict()}
    return {"kind": "baseline"}


def agent_label(agent):
    """scripted, or a short name of the LLM (claude-opus-5-5 -> Opus 5.5)"""
    if agent == "scripted":
        return "scripted"
    m = re.match(r"claude-(\w+)-(\d+)-(\d+)", agent)
    return f"{m.group(1).capitalize()} {m.group(2)}.{m.group(3)}" if m else agent


def label(method):
    info = parse(method)
    if info["kind"] == "ref":
        k = "all" if info["k"] == "all" else info["k"]
        return f"{info['regressor']}, K={k}"
    if info["kind"] == "baseline":
        return BASELINE_LABELS.get(method, method)
    text = f"{agent_label(info['agent'])}, {info['condition']}"
    if info["nocompute"]:
        text += ", no compute"
    if info["suffix"]:
        text += f" ({SUFFIX_LABELS.get(info['suffix'], info['suffix'])})"
    return text


def encoder_keys(results):
    """sp_run -> encoder key (EG, EF); the ref rows have no encoder column, so map by sp_run"""
    known = results.dropna(subset=["encoder"]).groupby("sp_run")["encoder"].first()
    return {sp: ENCODERS.get(enc, (enc, enc))[0] for sp, enc in known.items()}


def summarize(results):
    """Mean RMSE over the fields per draw (image seed, session), then mean, std and count over the draws"""
    per_draw = results.groupby(["enc", "track", "method", "image_seed", "session"])["rmse"].mean()
    return per_draw.groupby(level=["enc", "track", "method"]).agg(["mean", "std", "count"]).reset_index()


def ridge_curve(summary, results, enc):
    """The ridge-K reference of one encoder: k (number of frames), mean, std; kall at its frame count"""
    ref = summary[(summary["enc"] == enc) & summary["method"].str.startswith("ref-ridge-k")].copy()
    if ref.empty:
        return ref
    kall = results[(results["enc"] == enc) & (results["method"] == "ref-ridge-kall")]["k"]
    ref["k"] = [float(kall.iloc[0]) if m.endswith("-kall") and len(kall) else float(m.rsplit("-k", 1)[1])
                for m in ref["method"]]
    return ref.sort_values("k")


def equivalent_k(curve, rmse):
    """The number of labelled frames at which the ridge-K curve reaches rmse (log-linear
    interpolation between the measured K). None if the curve never gets that low; 0 if the
    regressor is better than ridge on the fewest frames"""
    ks, values = curve["k"].to_numpy(float), curve["mean"].to_numpy()
    if len(ks) == 0 or rmse < values.min():
        return None
    if rmse > values[0]:
        return 0.0
    i = int(np.argmax(values <= rmse))
    if i == 0:
        return float(ks[0])
    t = (values[i - 1] - rmse) / (values[i - 1] - values[i])
    return float(np.exp(np.log(ks[i - 1]) + t * (np.log(ks[i]) - np.log(ks[i - 1]))))


def fmt(value, digits=3):
    return "--" if value is None or pd.isna(value) else f"{value:.{digits}f}"


def ordered_methods(methods, track):
    """The baselines of a track, then the sessions: by agent (scripted first), condition, variant"""
    present = set(methods)
    baselines = [m for m in BASELINES.get(track, []) if m in present]
    sessions = sorted((m for m in present if parse(m)["kind"] == "session"),
                      key=lambda m: (parse(m)["agent"] != "scripted", parse(m)["agent"], parse(m)["condition"],
                                     bool(parse(m)["nocompute"]), SUFFIX_ORDER.index(parse(m)["suffix"] or "")))
    return baselines + sessions


def write_numbers(summary, results, perception, out):
    lines = ["% Generated by paper_export.py (BerryPicker); do not edit. See MANIFEST.json."]
    add = lambda key, value: lines.append(f"\\osrdef{{{key}}}{{{value}}}")
    curves = {enc: ridge_curve(summary, results, enc) for enc in summary["enc"].unique()}
    for row in summary.itertuples():
        key = f"{row.enc}/{row.method}"
        add(f"{key}/mean", fmt(row.mean))
        add(f"{key}/std", fmt(row.std))
        add(f"{key}/n", row.count)
        if row.track != "ref" and not curves[row.enc].empty:
            k = equivalent_k(curves[row.enc], row.mean)
            add(f"{key}/equivk", "more than all" if k is None else "less than 1" if k == 0 else fmt(k, 1))
    fields = results.groupby(["enc", "method", "joint"])["rmse_physical"].mean()
    for (enc, method, joint), value in fields.items():
        add(f"{enc}/{method}/{joint}", fmt(value, 2))
    sessions = results[results["agent"].notna() & ~results["agent"].isin(["none", "ref"])]
    draws = sessions.drop_duplicates(["enc", "method", "image_seed", "session"])
    for (enc, method), group in draws.groupby(["enc", "method"]):
        add(f"{enc}/{method}/toolcalls", fmt(group["tool_calls"].mean(), 1))
        add(f"{enc}/{method}/tokensin", fmt(group["tokens_in"].mean(), 0))
        add(f"{enc}/{method}/tokensout", fmt(group["tokens_out"].mean(), 0))
        add(f"{enc}/{method}/walls", fmt(group["wall_s"].mean(), 0))
        add(f"{enc}/{method}/failures", int(group["failure"].notna().sum()))
    for enc, curve in curves.items():
        kall = results[(results["enc"] == enc) & (results["method"] == "ref-ridge-kall")]["k"]
        if len(kall):
            add(f"{enc}/kall", int(kall.iloc[0]))
    if perception is not None:
        for method, row in perception.iterrows():
            for joint, value in row.items():
                add(f"pose/{method}/{joint}", fmt(value, 2))
    tracked = results[results["track"] != "ref"]
    add("images", tracked["image_seed"].nunique())
    add("sessions", int(tracked[tracked["agent"].notna() & ~tracked["agent"].isin(["none", "scripted", "ref"])]["session"].nunique()))
    add("rows", len(results))
    (out / "numbers.tex").write_text("\n".join(lines) + "\n")


def write_main_table(summary, out):
    """Rows: the K-shot references, then track A and track B; one column per encoder"""
    encs = [e for e, _ in ENCODERS.values() if e in set(summary["enc"])]
    labels = {e: l for e, l in ENCODERS.values()}

    def cell(enc, method):
        rows = summary[(summary["enc"] == enc) & (summary["method"] == method)]
        if rows.empty:
            return "--"
        row = rows.iloc[0]
        return fmt(row["mean"]) + ("" if pd.isna(row["std"]) else f" $\\pm$ {fmt(row['std'])}")

    lines = ["% Generated by paper_export.py (BerryPicker); do not edit.",
             "\\begin{tabular}{l" + "c" * len(encs) + "}", "\\toprule",
             "Method & " + " & ".join(labels[e] for e in encs) + " \\\\"]
    refs = summary[summary["track"] == "ref"]["method"].unique()
    ridge = sorted((m for m in refs if m.startswith("ref-ridge-k")),
                   key=lambda m: float("inf") if m.endswith("kall") else float(m.rsplit("-k", 1)[1]))
    blocks = [("Labelled frames of the AL5D", (["ref-mean-kall"] if "ref-mean-kall" in refs else []) + ridge)]
    for track, title in [("A", "Track A: one unlabelled image"), ("B", "Track B: one labelled image")]:
        methods = summary[summary["track"] == track]["method"].unique()
        blocks.append((title, ordered_methods(methods, track)))
    for title, methods in blocks:
        if not methods:
            continue
        lines += ["\\midrule", f"\\multicolumn{{{len(encs) + 1}}}{{l}}{{\\emph{{{title}}}}} \\\\"]
        for m in methods:
            name = "mean of all labels" if m == "ref-mean-kall" else label(m)
            lines.append(f"{name} & " + " & ".join(cell(e, m) for e in encs) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (out / "table-main.tex").write_text("\n".join(lines) + "\n")


def joint_methods(methods):
    """The rows of the per-field table: the references, the constants and the sessions with tools"""
    keep = [m for m in ["ref-ridge-kall", "ref-ridge-k10", "const-mid", "const-label", "ridge-k1"] if m in methods]
    keep += [m for m in ordered_methods(methods, "A") + ordered_methods(methods, "B")
             if parse(m)["kind"] == "session" and parse(m)["condition"][1] in "23"
             and not parse(m)["suffix"] and not parse(m)["nocompute"]]
    return list(dict.fromkeys(keep))


def write_joint_table(results, out):
    joints = [j for j in FIELDS if j in set(results["joint"])]
    units = dict(zip(results["joint"], results["unit"]))
    table = results.groupby(["enc", "method", "joint"])["rmse_physical"].mean()
    lines = ["% Generated by paper_export.py (BerryPicker); do not edit.",
             "\\begin{tabular}{ll" + "c" * len(joints) + "}", "\\toprule",
             "Enc. & Method & " + " & ".join(f"{FIELDS[j]} ({UNITS.get(units[j], units[j])})" for j in joints) + " \\\\",
             "\\midrule"]
    for enc_name, (enc, enc_label) in ENCODERS.items():
        if enc not in set(results["enc"]):
            continue
        for m in joint_methods(set(results[results["enc"] == enc]["method"])):
            lines.append(f"{enc_label} & {label(m)} & " + " & ".join(fmt(table.get((enc, m, j)), 2) for j in joints) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (out / "table-joints.tex").write_text("\n".join(lines) + "\n")


def write_perception_table(perception, units, out):
    joints = [j for j in FIELDS if j in perception.columns]
    lines = ["% Generated by paper_export.py (BerryPicker); do not edit.",
             "\\begin{tabular}{l" + "c" * len(joints) + "}", "\\toprule",
             "Pose estimate by & " + " & ".join(f"{FIELDS[j]} ({UNITS.get(units.get(j), units.get(j))})" for j in joints) + " \\\\",
             "\\midrule"]
    for method, row in perception.iterrows():
        lines.append(f"{label(method)} & " + " & ".join(fmt(row[j], 2) for j in joints) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (out / "table-perception.tex").write_text("\n".join(lines) + "\n")


def write_figure(summary, results, out):
    encs = [(e, l) for e, l in ENCODERS.values() if e in set(summary["enc"])]
    fig, axes = plt.subplots(1, len(encs), figsize=(3.5 * len(encs), 2.6), sharey=True, squeeze=False)
    rows = []
    for ax, (enc, enc_label) in zip(axes[0], encs):
        curve = ridge_curve(summary, results, enc)
        if not curve.empty:
            ax.errorbar(curve["k"], curve["mean"], yerr=curve["std"].fillna(0), marker="o", color="black", label="ridge-K")
            rows += [{"encoder": enc, "method": r.method, "k": r.k, "mean": r.mean, "std": r.std} for r in curve.itertuples()]
        lines = summary[(summary["enc"] == enc) & summary["method"].isin(
            ["const-mid", "const-label"] + [m for m in summary["method"] if parse(m)["kind"] == "session"
                                            and not parse(m)["suffix"] and not parse(m)["nocompute"]])]
        for r in lines.itertuples():
            style = ":" if r.method.startswith("const") else "--" if parse(r.method).get("agent") == "scripted" else "-"
            ax.axhline(r.mean, linestyle=style, linewidth=1, label=label(r.method),
                       color=None if not r.method.startswith("const") else "gray")
            rows.append({"encoder": enc, "method": r.method, "k": np.nan, "mean": r.mean, "std": r.std})
        ax.set_xscale("log")
        ax.set_xlabel("labelled frames K")
        ax.set_title(enc_label)
    axes[0][0].set_ylabel("RMSE (normalized)")
    axes[0][-1].legend(fontsize=5, loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "fig-kshot.pdf")
    pd.DataFrame(rows).to_csv(out / "fig-kshot.csv", index=False)


def berrypicker_commit():
    here = pathlib.Path(__file__).parent
    run = lambda *a: subprocess.run(["git", "-C", str(here), *a], capture_output=True, text=True).stdout.strip()
    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain", "--", "."))}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", required=True, help="all_results.csv of the comparison stage")
    parser.add_argument("--out", required=True, help="the paper's src/generated/oneshot")
    parser.add_argument("--target", default="al5d")
    args = parser.parse_args()

    source = pathlib.Path(args.results).resolve()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results = pd.read_csv(source)
    results = results[results["target"] == args.target].copy()
    results["enc"] = results["sp_run"].map(encoder_keys(results))
    summary = summarize(results)
    perception_file = source.parent / "perception.csv"
    perception = None
    if perception_file.exists():  # the mean absolute pose error per method and field
        perception = pd.read_csv(perception_file)
        if "error" in perception.columns:  # the raw rows (method, image_seed, session, joint, estimate, true, error)
            perception = perception.assign(abs_error=perception["error"].abs()).pivot_table(
                index="method", columns="joint", values="abs_error")
        else:  # the older pivot of mean absolute errors
            perception = perception.set_index("method")
        perception = perception[[j for j in FIELDS if j in perception.columns]]

    write_numbers(summary, results, perception, out)
    write_main_table(summary, out)
    write_joint_table(results, out)
    if perception is not None:
        write_perception_table(perception, dict(zip(results["joint"], results["unit"])), out)
    write_figure(summary, results, out)
    sources = {"results": {"path": str(source), "sha256": hashlib.sha256(source.read_bytes()).hexdigest()}}
    if perception is not None:
        sources["perception"] = {"path": str(perception_file),
                                 "sha256": hashlib.sha256(perception_file.read_bytes()).hexdigest()}
    manifest = {"sources": sources, "rows": len(results), "target": args.target,
                "encoders": sorted(results["enc"].dropna().unique()), "methods": sorted(results["method"].unique()),
                "image_seeds": sorted(int(s) for s in results.loc[results["track"] != "ref", "image_seed"].unique()),
                "berrypicker": berrypicker_commit(), "generated": datetime.datetime.now().isoformat(timespec="seconds")}
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {out}: {len(summary)} (encoder, method) cells from {len(results)} rows")


if __name__ == "__main__":
    main()
