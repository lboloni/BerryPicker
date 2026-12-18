"""
vlm_report.py

The summary of a VLM proprioception comparison run: SUMMARY.md with the figures
embedded as PNG (relative links), and SUMMARY.pdf, the same document with the
pictures, made with markdown-pdf (pip only: PyMuPDF and markdown-it-py; no LaTeX).

For every target (paper repository, design/historic/DESIGN-VLM-Evaluation.md):
- the estimators: the mean normalized RMSE over the fields, its spread over the
  seeds, the ratios to the mean of the training set and to the better R1, and the
  copy rate and the stand-in scores of the VLMs;
- the paired ratios of the conditions, with the SUCCESS mark (ratios.csv of the comparison);
- the per-field error figure and table of all the estimators (normalized RMSE;
  the best of a field in bold), and the per-field correlation of the VLMs;
- the uncertainty of the VLMs;
- the VLM stages: test frames, failures, seconds and tokens per frame, the copy rate,
  the distinct answers and sigma vectors (averaged over the seeds of each estimator);
- the tracking figure of every VLM (its lowest seed).
Then the ranking of the estimators over all the targets.

Usage: python vlm_report.py <flow results dir> <output dir> [title]
"""
import json
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from _experimental._2026_12_08_vlm_proprioception.vlm_plots import REGRESSORS, draw_target, fields_of, label, vlm_runs

# normalized units: for the runs before copy_check.json, an answer within this of an example in
# every field copies it
COPY_TOLERANCE = 0.01


def table(frame, digits=3, bold_min=True):
    """A pandas frame as a markdown table; the lowest value of each row in bold"""
    columns = list(frame.columns)
    lines = ["| | " + " | ".join(columns) + " |", "|---" * (len(columns) + 1) + "|"]
    for index, row in frame.iterrows():
        # a column marked * (evaluated on fewer test frames) is not a candidate for the best
        best = row[[c for c in columns if not str(c).endswith("*")]].min() if bold_min else None
        cells = []
        for column, value in zip(columns, row):
            if pd.isna(value):
                cells.append("–")
            elif bold_min and value == best and not str(column).endswith("*"):
                cells.append(f"**{value:.{digits}f}**")
            else:
                cells.append(f"{value:.{digits}f}")
        lines.append(f"| {index} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def copied_fraction(run, fields):
    """The fraction of the answers that are the pose of one of the examples (None if unknown)"""
    if not (run / "examples.csv").exists():
        return None
    examples = pd.read_csv(run / "examples.csv")[fields].to_numpy()
    predictions = pd.read_csv(run / "predictions.csv")[fields].to_numpy()
    distance = np.abs(predictions[:, None, :] - examples[None, :, :]).max(axis=2)
    return float((distance.min(axis=1) < COPY_TOLERANCE).mean())


def vlm_statistics(run, fields):
    """The numbers of one VLM stage (NaN where unknown)"""
    predictions = pd.read_csv(run / "predictions.csv")
    failures = pd.read_csv(run / "failures.csv") if (run / "failures.csv").exists() else pd.DataFrame()
    calls = [json.loads(line) for line in open(run / "calls.jsonl")] if (run / "calls.jsonl").exists() else []
    outputs = [c["usage"].get("output_tokens") for c in calls if c.get("usage")]
    inputs = [c["usage"].get("input_tokens") for c in calls if c.get("usage")]
    statistics = {"test frames": len(predictions) + len(failures), "failures": len(failures),
                  "s per frame (median)": predictions.seconds.median() if len(predictions) else np.nan,
                  "input tokens per frame": np.median(inputs) if inputs else np.nan,
                  "output tokens per frame": np.median(outputs) if outputs else np.nan,
                  "copy rate": np.nan, "distinct answers": np.nan, "distinct sigma vectors": np.nan}
    if (run / "copy_check.json").exists():
        copies = json.loads((run / "copy_check.json").read_text())
        statistics.update({"copy rate": copies["copy_rate"], "distinct answers": copies["distinct_answers"],
                           "distinct sigma vectors": copies["sigma_spread"]})
    elif copied_fraction(run, fields) is not None:
        statistics["copy rate"] = copied_fraction(run, fields)
    if (run / "selection.json").exists():
        stand_in = json.loads((run / "selection.json").read_text())["stand_in"]
        statistics.update({f"stand-in {key}": stand_in[key] for key in ["copy", "interp", "oracle"]})
    return statistics


def estimator_table(compare_dir, target, statistics):
    """The mean normalized RMSE over the fields per estimator (mean and spread over the seeds),
    its ratios to the mean of the training set and to the better R1, and the copy rate and
    stand-in scores of the VLMs (statistics: {estimator: averaged vlm_statistics})"""
    summary = pd.read_csv(compare_dir / "summary.csv")
    summary = summary[(summary.target == target) & (summary.k_all | ~summary.estimator.isin(REGRESSORS))]
    summary = summary.drop_duplicates("estimator", keep="last").set_index("estimator")
    better_r1 = summary.loc[[e for e in ["R1-vgg19", "R1-vit"] if e in summary.index], "mean"].min()
    rows = {}
    for estimator, row in summary.iterrows():
        entry = {"mean RMSE": row["mean"], "std over seeds": row["std"], "seeds": row["count"],
                 "/ mean": row["mean"] / summary.loc["mean", "mean"] if "mean" in summary.index else np.nan,
                 "/ better R1": row["mean"] / better_r1}
        for key in ["copy rate", "stand-in copy", "stand-in interp", "stand-in oracle"]:
            entry[key] = statistics.get(estimator, {}).get(key, np.nan)
        rows[label(estimator) if estimator in REGRESSORS else estimator] = entry
    return pd.DataFrame(rows).T.sort_values("mean RMSE")


def write_report(results_dir, out_dir, title):
    results_dir, out_dir = pathlib.Path(results_dir), pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_results = pd.read_csv(next(results_dir.glob("vlm_compare/*/all_results.csv")))
    targets = list(dict.fromkeys(all_results.target))
    compare_dir = next(results_dir.glob("vlm_compare/*/all_results.csv")).parent
    lines = [f"# {title}", "",
             f"Generated by `vlm_report.py` from `{results_dir}`.", "",
             "**Error:** normalized RMSE (1 is the whole range of a field), on the test set of each target. "
             "The regressor estimators (mean, median, R1, the proprioception-tuned encoders) are trained on "
             "the whole training set. The VLMs are not trained: they get N labelled training images in their "
             "context. The best value of each field is in bold.", ""]
    averages = {}
    for target in targets:
        files, errors, notes, frames = draw_target(all_results, results_dir, target, out_dir, f"_{target}")
        fields = fields_of(all_results, target)
        frame = pd.DataFrame(errors).reindex(fields)
        frame.loc["**average**"] = frame.mean()
        averages[target] = frame.loc["**average**"]
        # the statistics of the VLM stages, averaged over the seeds of each estimator
        statistics = {}
        for run, estimator, _ in vlm_runs(results_dir, target):
            statistics.setdefault(estimator, []).append(vlm_statistics(run, fields))
        statistics = {estimator: pd.DataFrame(runs).mean().to_dict() for estimator, runs in statistics.items()}
        lines += [f"## {target}", "",
                  "**The estimators:** the normalized RMSE averaged over the fields; its mean and standard "
                  "deviation over the seeds; its ratio to the mean of the training set and to the better R1; "
                  "for the VLMs, the fraction of answers that copy an example in every field, and the stand-in "
                  "scores of their examples (the copy, interp and oracle estimators, which need no VLM).", "",
                  _plain_table(estimator_table(compare_dir, target, statistics).round(3)), ""]
        ratios = pd.read_csv(compare_dir / "ratios.csv") if (compare_dir / "ratios.csv").exists() else pd.DataFrame()
        ratios = ratios[ratios.target == target] if len(ratios) else ratios
        if len(ratios):
            ratios = ratios.assign(success=ratios.success.map({True: "SUCCESS", False: "–"}),
                                   ratio=ratios.ratio.round(3))
            lines += ["**The paired ratios:** the error of the first condition over that of the second, in the "
                      "mean over the seeds and per seed; SUCCESS when it is below 1 in the mean and in every seed.", "",
                      _plain_table(ratios.set_index("question")[["numerator", "denominator", "seeds", "ratio",
                                                                "per_seed", "success"]]), ""]
        lines += [f"![Normalized RMSE per field, {target}]({files['field_errors']})", "",
                  table(frame), ""]
        lines += ["\\" + note for note in notes] + ([""] if notes else [])
        uncertainty = pd.read_csv(compare_dir / "uncertainty.csv") if (compare_dir / "uncertainty.csv").exists() else pd.DataFrame()
        if len(uncertainty):
            uncertainty = uncertainty[uncertainty.target == target]
            uncertainty["estimator"] = uncertainty["estimator"] if "estimator" in uncertainty else uncertainty["regressor"]
            lines += ["**The correlation of the VLM estimates with the truth,** per field (mean over the seeds); "
                      "a field with a correlation close to 0 is not estimated, whatever its RMSE.", "",
                      table(uncertainty.pivot_table(index="joint", columns="estimator", values="correlation")
                            .reindex(fields), bold_min=False), "",
                      "**The uncertainty of the VLMs,** averaged over the fields and the seeds: the fraction of "
                      "frames with the truth within 1 and 2 sigma (calibrated: 0.68 and 0.95), the Spearman "
                      "correlation of |error| and sigma, and the Gaussian NLL against that of the mean predictor.", "",
                      _plain_table(uncertainty.groupby("estimator")[["coverage_1sigma", "coverage_2sigma",
                                                                    "error_sigma_spearman", "nll", "nll_mean_predictor"]]
                                   .mean().round(3)), ""]
            if "fallback_rate" in uncertainty and (uncertainty.fallback_rate > 0).any():
                read = uncertainty[uncertainty.groupby("estimator").fallback_rate.transform("max") > 0]
                lines += ["**Reading and falling back,** per field (mean over the seeds), for the VLMs that may "
                          "decline a field: the fraction of frames where the fallback value was used; on the "
                          "answered frames only, the error, the correlation and the error that the fallback "
                          "value would have had there; the mean reward, by how much the answers beat the "
                          "fallback value (0 where it was used).", "",
                          _plain_table(read.assign(field=read.estimator + ", " + read.joint)
                                       .groupby("field", sort=False)[["fallback_rate", "rmse_answered",
                                                                      "rmse_fallback_on_answered",
                                                                      "correlation_answered"]
                                                                     + ["mean_reward"] * ("mean_reward" in read)].mean().round(3)), ""]
        lines += explained_sections(compare_dir, target)
        if statistics:
            lines += ["**The VLM stages** (averaged over the seeds of each estimator):", "",
                      _plain_table(pd.DataFrame(statistics).round(3)), ""]
            for name, png, _ in files["tracking"]:
                lines += [f"![{name}: estimates against the ground truth, {target}]({png})", ""]
    if len(targets) > 1:
        ranking = pd.DataFrame(averages)
        ranking["mean over the targets"] = ranking.mean(axis=1)
        ranking = ranking.sort_values("mean over the targets")
        lines += ["## Ranking over the targets", "",
                  "The average over the fields of each target, and its mean over the targets.", "",
                  _plain_table(ranking.round(3)), ""]
    markdown = "\n".join(lines)
    (out_dir / "SUMMARY.md").write_text(markdown)
    write_pdf(markdown, out_dir, out_dir / "SUMMARY.pdf")
    return out_dir / "SUMMARY.md"


def explained_sections(compare_dir, target):
    """The measures of the explained proprioception (_2026_12_17_explained_proprioception/analysis.py)
    that the comparison wrote for this target; nothing for a file that is missing or empty"""
    def rows(name):
        path = compare_dir / f"{name}.csv"
        if not path.exists() or path.stat().st_size <= 1:
            return pd.DataFrame()
        frame = pd.read_csv(path)
        return frame[frame.target == target].drop(columns="target")
    interval = lambda f: f.assign(interval=[f"[{low:.3f}, {high:.3f}]" for low, high in zip(f["low"], f["high"])]).drop(columns=["low", "high"])
    lines = []
    step2 = rows("step2")
    if len(step2):
        lines += ["**The rule of step 2:** a P2 condition passes if it reads a field that the P1 condition "
                  "does not read (a field counts as read below).", "", _plain_table(step2.set_index("estimator")), ""]
    verdicts = rows("reading_verdict")
    if len(verdicts):
        verdicts = interval(verdicts.round(3))
        lines += ["**Which fields are read:** a field counts as read if, on the answered frames, its correlation "
                  "is above 0.3 and the 95% interval of its RMSE minus that of the fallback value is below 0, and it "
                  "is answered in at least half of the frames (the seeds pooled).", "",
                  _plain_table(verdicts.assign(read=verdicts.read.map({True: "READ", False: "–"}))
                               .set_index(verdicts.estimator + ", " + verdicts.field)
                               .drop(columns=["estimator", "field", "frames"])), ""]
    pairs = rows("field_pairs")
    if len(pairs):
        lines += ["**The paired intervals per field:** the RMSE of the first condition minus that of the second on "
                  "the frames both runs read (fallbacks included), with its 95% paired bootstrap interval (the seeds pooled); better or "
                  "worse only if the interval excludes 0.", "",
                  _plain_table(interval(pairs.round(3)).set_index(pairs.numerator + " / " + pairs.denominator + ", " + pairs.field)
                               .drop(columns=["numerator", "denominator", "question", "field"])), ""]
    abstention = rows("abstention")
    if len(abstention):
        lines += ["**The abstention check:** on the frames P2 declined, the error P1 made there and that of the "
                  "fallback value (good abstention declines where P1 was worse); on the frames P2 answered, P2 against P1.", "",
                  _plain_table(interval(abstention.round(3)).set_index(abstention.p2 + " / " + abstention.p1 + ", " + abstention.field)
                               .drop(columns=["p2", "p1", "field"])), ""]
    repeats = rows("repeatability")
    if len(repeats):
        lines += ["**Repeatability:** two runs with the same settings. A difference between conditions no larger "
                  "than this means nothing.", "",
                  _plain_table(interval(repeats.round(3)).set_index(repeats["first"] + " / " + repeats["second"] + ", " + repeats.field)
                               .drop(columns=["first", "second", "field"])), ""]
    return lines


def _plain_table(frame):
    columns = list(frame.columns)
    lines = ["| | " + " | ".join(str(c) for c in columns) + " |", "|---" * (len(columns) + 1) + "|"]
    for index, row in frame.iterrows():
        lines.append(f"| {index} | " + " | ".join("–" if pd.isna(v) else str(v) for v in row) + " |")
    return "\n".join(lines)


def write_pdf(markdown, root, path):
    """The markdown as a PDF with its pictures (paths relative to root)"""
    from markdown_pdf import MarkdownPdf, Section
    pdf = MarkdownPdf(toc_level=2)
    pdf.add_section(Section(markdown, root=str(root)),
                    user_css="table, th, td {border: 1px solid #999; border-collapse: collapse; "
                             "padding: 2px; font-size: 9px;} img {width: 60%;}")
    pdf.meta["title"] = markdown.splitlines()[0].lstrip("# ")
    pdf.save(str(path))


if __name__ == "__main__":
    write_report(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "VLM proprioception comparison")
