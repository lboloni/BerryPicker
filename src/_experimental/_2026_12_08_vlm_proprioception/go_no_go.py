"""The go/no-go rule for PLAN-VLMTransfer-Norris.md, decided by the user on
2026-12-08 (results/vlm_norris_02/DECISIONS.md in the paper repository).

The transfer runs only if at least one VLM condition of the comparison
(1) beats the mean of the training set in the mean over the 3 seeds and in
every seed, (2) has a correlation above 0.3 on at least 3 of the 6 fields
(mean over the seeds), and (3) copies in fewer than half of its answers
(mean over the seeds).

usage: python go_no_go.py <flow>/results [out.md]
"""
import json
import sys
from pathlib import Path

import pandas as pd

CORRELATION, MIN_FIELDS, MAX_COPY, SEEDS = 0.3, 3, 0.5, 3


def evaluate(results_dir):
    """One row per VLM condition with the three criteria, and the per-seed
    error of the mean of the training set."""
    results_dir = Path(results_dir)
    base = pd.concat([pd.read_csv(f) for f in (results_dir / "visual_proprioception_transfer").glob("selfvp_*/results.csv")])
    base = base[base["regressor"] == "mean"]
    train_mean = base.groupby(["method", "seed"])["rmse"].mean().groupby("seed").first()
    rows = []
    stages = {}   # condition -> finished stages
    for s in sorted((results_dir / "vlm_proprioception").glob("vlm_*")):
        if (s / "results.csv").exists():
            stages.setdefault(pd.read_csv(s / "results.csv")["method"].iloc[0], []).append(s)
    for condition, runs in stages.items():
        rmse = {int(pd.read_csv(s / "results.csv")["seed"].iloc[0]): pd.read_csv(s / "results.csv")["rmse"].mean() for s in runs}
        correlation = pd.concat([pd.read_csv(s / "uncertainty.csv") for s in runs]).groupby("joint")["correlation"].mean()
        copy = sum(json.loads((s / "copy_check.json").read_text())["copy_rate"] for s in runs) / len(runs)
        mean_rmse = sum(rmse.values()) / len(rmse)
        beats = (len(rmse) == SEEDS and mean_rmse < train_mean[list(rmse)].mean()
                 and all(v < train_mean[seed] for seed, v in rmse.items()))
        fields = int((correlation > CORRELATION).sum())
        rows.append({"condition": condition, "seeds": len(rmse),
                     **{f"s{seed}": round(v, 3) for seed, v in sorted(rmse.items())},
                     "mean": round(mean_rmse, 3), "train mean": round(train_mean[list(rmse)].mean(), 3),
                     "(1) beats mean": beats,
                     "fields corr>0.3": f"{fields} ({', '.join(correlation[correlation > CORRELATION].index)})",
                     "(2)": fields >= MIN_FIELDS, "copy rate": round(copy, 2), "(3)": copy < MAX_COPY})
    table = pd.DataFrame(rows)
    table["passes"] = table["(1) beats mean"] & table["(2)"] & table["(3)"]
    return table


def main():
    table = evaluate(sys.argv[1])
    passing = list(table.loc[table["passes"], "condition"])
    verdict = (f"**GO:** {', '.join(passing)} pass all three criteria." if passing
               else "**NO-GO:** no VLM condition passes all three criteria; the transfer plan is not run.")
    text = "\n".join(["## Go/no-go for the transfer plan", "",
                      "Rule (user, 2026-12-08): (1) mean normalized RMSE below that of the training-set mean, in the "
                      "mean over 3 seeds and in every seed; (2) correlation above 0.3 on at least 3 of 6 fields "
                      "(mean over the seeds); (3) copy rate below 0.5. A condition with fewer than 3 seeds cannot "
                      "pass (1).", "", table.to_markdown(index=False), "", verdict, ""])
    print(text)
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(text)


if __name__ == "__main__":
    main()
