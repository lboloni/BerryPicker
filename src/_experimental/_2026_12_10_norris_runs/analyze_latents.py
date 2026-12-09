"""analyze_latents.py (PLAN-Norris-2026-12-09, W9): the analyses of the latents of
DESIGN-Methods.md, from the cached latents of the regressor stages (no GPU):
- A2, the effective rank of the test latents: exp(-sum p_i ln p_i), p_i the eigenvalues of
  their covariance divided by their sum;
- A3, the decodability of each dimension: 1 - (e_ridge / e_mean)^2 at K = all;
- A4, the linear CKA of two stages on the same target and seed (the same test frames):
  ||Y^T X||_F^2 / (||X^T X||_F ||Y^T Y||_F), with centered columns.
A2 and A4 need only z (the night's caches have no demo_index).

Writes <out>/effective_rank.csv, <out>/decodability.csv, <out>/cka.csv.

usage: python analyze_latents.py <workspace> <out>"""
import pathlib
import sys

import numpy as np
import pandas as pd
import torch

import collect


def effective_rank(z):
    z = np.asarray(z, float)
    eigen = np.clip(np.linalg.eigvalsh(np.cov(z, rowvar=False)), 0, None)
    p = eigen[eigen > 0] / eigen.sum()
    return float(np.exp(-(p * np.log(p)).sum()))


def cka(x, y):
    x = np.asarray(x, float) - np.mean(x, 0)
    y = np.asarray(y, float) - np.mean(y, 0)
    return float(np.linalg.norm(y.T @ x) ** 2 / (np.linalg.norm(x.T @ x) * np.linalg.norm(y.T @ y)))


def decodability(table):
    """1 - (e_ridge / e_mean)^2 per stage and dimension, K = all, vp_testing"""
    e = table[(table["split"] == "test") & table["k_all"]]
    target = ["configuration", "level", "seed", "dimension"]
    ridge = e[e["regressor"] == "ridge"][target + ["method", "run", "rmse"]]
    mean = e[e["regressor"] == "mean"].groupby(target)["rmse"].first().rename("e_mean").reset_index()
    out = ridge.merge(mean, on=target)
    out["decodability"] = 1 - (out["rmse"] / out["e_mean"]) ** 2
    return out[target + ["method", "run", "decodability"]]


def latents(workspace, run, split="testing_data"):
    return torch.load(pathlib.Path(workspace, "results", collect.FAMILY, run, f"latents_{split}.pt"),
                      weights_only=True)["z"].numpy()


def stages(workspace, table):
    """the test stages that have cached latents: (configuration, level, seed, method, run)"""
    rows = table[(table["split"] == "test") & ~table["method"].isin(["mean", "median"])]
    rows = rows[["configuration", "level", "seed", "method", "run"]].drop_duplicates()
    found = [pathlib.Path(workspace, "results", collect.FAMILY, r, "latents_testing_data.pt").exists()
             for r in rows["run"]]
    return rows[found]


def analyze(workspace, table):
    found = stages(workspace, table)
    z = {run: latents(workspace, run) for run in found["run"]}
    ranks = found.assign(effective_rank=[effective_rank(z[r]) for r in found["run"]],
                         width=[z[r].shape[1] for r in found["run"]])
    pairs = []
    for _, group in found.groupby(["configuration", "level", "seed"]):
        group = group.to_dict("records")
        for i, a in enumerate(group):
            for b in group[i + 1:]:
                if len(z[a["run"]]) == len(z[b["run"]]):
                    pairs.append({"configuration": a["configuration"], "level": a["level"], "seed": a["seed"],
                                  "method_a": a["method"], "method_b": b["method"],
                                  "cka": cka(z[a["run"]], z[b["run"]])})
    return ranks, pd.DataFrame(pairs)


if __name__ == "__main__":
    workspace, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    table = collect.collect(workspace)
    ranks, pairs = analyze(workspace, table)
    ranks.to_csv(out / "effective_rank.csv", index=False)
    pairs.to_csv(out / "cka.csv", index=False)
    decodability(table).to_csv(out / "decodability.csv", index=False)
    print("effective_rank.csv, cka.csv, decodability.csv ->", out)
