"""bootstrap.py (PLAN-Norris-2026-12-09, W9): the ratio of two methods on one target with its
paired block bootstrap interval, the mark "A beats B", and the mark "estimable"
(DESIGN-Methods.md, "The error and its uncertainty", "When a result counts").

- The test frames of each demonstration are cut into blocks of 50 consecutive frames; 1,000
  resamples of the blocks with replacement (seed 0), the same for both methods; in each, the
  normalized RMSE (the mean over the dimensions of the RMSE of each dimension) of each seed,
  averaged over the seeds, and the ratio A / B. The interval: the 2.5th to 97.5th percentile.
- A beats B: the ratio below 1 in the mean over the seeds, in every seed, and the upper end of
  the interval below 1.
- A target is estimable at K: the better R1 at most 0.8 times the better constant predictor.

usage: python bootstrap.py <workspace> <out> [<comparisons.csv>]
  comparisons.csv: method_a, method_b, configuration, level (default: every method against the
  better R1, at K = 20, 100 and all); writes <out>/bootstrap.csv and <out>/estimable.csv"""
import pathlib
import sys

import numpy as np
import pandas as pd
import torch

import collect

BLOCK, RESAMPLES, SEED = 50, 1000, 0
R1 = ["R1-vgg19", "R1-vit"]


def key(k, k_all, regressor):
    """the key of predictions.pt: "<k>|<regressor>", k the number of frames or all"""
    return f'{"all" if k_all else int(k)}|{regressor}'


def predictions(workspace, run):
    return torch.load(pathlib.Path(workspace, "results", collect.FAMILY, run, "predictions.pt"), weights_only=True)


def block_ids(demo_index, frame_index, size=BLOCK):
    """the block of every test frame: consecutive frames of one demonstration, size at most"""
    pairs = np.stack([np.asarray(demo_index), np.asarray(frame_index) // size], axis=1)
    return np.unique(pairs, axis=0, return_inverse=True)[1].reshape(-1)


def squared_errors(prediction, y, blocks, count, dims=None):
    """the sum of the squared errors of each block and dimension: (blocks, dims)"""
    errors = (np.asarray(prediction, float) - np.asarray(y, float)) ** 2
    if dims is not None:
        errors = errors[:, dims]
    out = np.zeros((count, errors.shape[1]))
    np.add.at(out, blocks, errors)
    return out


def compare(a, b, dims=None, resamples=RESAMPLES, seed=SEED, size=BLOCK):
    """a, b: lists over the seeds of (y, prediction, demo_index, frame_index), the same test
    frames in the same order for both methods. Returns the ratio of the means over the seeds,
    the ratio of each seed, the bootstrap interval and the mark "beats"."""
    blocks = block_ids(a[0][2], a[0][3], size)
    count = blocks.max() + 1
    frames = np.bincount(blocks, minlength=count).astype(float)
    sse = {name: np.stack([squared_errors(p, y, blocks, count, dims) for y, p, _, _ in runs])
           for name, runs in (("a", a), ("b", b))}

    def error(weights, sums):
        """the mean over the seeds of the normalized RMSE, for each row of weights over blocks"""
        totals = np.einsum("rb,sbd->rsd", weights, sums) / (weights @ frames)[:, None, None]
        return np.sqrt(totals).mean(2)

    ones = np.ones((1, count))
    per_seed = error(ones, sse["a"])[0] / error(ones, sse["b"])[0]
    ratio = error(ones, sse["a"])[0].mean() / error(ones, sse["b"])[0].mean()
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, count, (resamples, count))
    weights = np.stack([np.bincount(row, minlength=count) for row in draws]).astype(float)
    ratios = error(weights, sse["a"]).mean(1) / error(weights, sse["b"]).mean(1)
    low, high = np.percentile(ratios, [2.5, 97.5])
    return {"ratio": float(ratio), "seed_ratios": per_seed.tolist(), "low": float(low), "high": float(high),
            "beats": bool(ratio < 1 and (per_seed < 1).all() and high < 1)}


def estimable(e_generic, e_mean, e_median):
    """the better generic encoder beats the better constant predictor by at least 20 %"""
    return bool(e_generic <= 0.8 * min(e_mean, e_median))


def runs(table, method, configuration, level, split="test"):
    """seed -> the run of a method on a target; for mean and median, the runs of any stage of
    the target (their predictions hold the constant predictors)"""
    rows = table[(table["configuration"] == configuration) & (table["level"] == level) & (table["split"] == split)]
    if method in ("mean", "median"):
        rows = rows[rows["regressor"] == method]
    else:
        rows = rows[rows["method"] == method]
    return rows.drop_duplicates("seed").set_index("seed")["run"].to_dict()


def method_predictions(workspace, table, method, configuration, level, k, k_all, regressor="mlp",
                       split="test", seeds=None):
    """the (y, prediction, demo_index, frame_index) of each seed of a method on a target"""
    found = runs(table, method, configuration, level, split)
    regressor = method if method in ("mean", "median") else regressor
    out = {}
    for seed in sorted(found if seeds is None else seeds):
        p = predictions(workspace, found[seed])
        out[seed] = (p["y"], p["pred"][key(k, k_all, regressor)], p["demo_index"], p["frame_index"])
    return out


def compare_methods(workspace, table, method_a, method_b, configuration, level, k, k_all,
                    regressor_a="mlp", regressor_b="mlp", split="test", dims=None):
    """compare() on the seeds the two methods share"""
    a = method_predictions(workspace, table, method_a, configuration, level, k, k_all, regressor_a, split)
    b = method_predictions(workspace, table, method_b, configuration, level, k, k_all, regressor_b, split)
    seeds = sorted(set(a) & set(b))
    result = compare([a[s] for s in seeds], [b[s] for s in seeds], dims)
    return dict(result, seeds=len(seeds))


def better(table, methods, configuration, level, k, k_all, split="test"):
    """the method of methods with the lowest error (the mean over the seeds), and its error"""
    e = collect.errors(table, configuration=configuration, level=level, k_all=k_all, split=split)
    if not k_all:
        e = e[e["k"] == k]
    e = e[e["method"].isin(methods) & ((e["regressor"] == "mlp") | e["method"].isin(["mean", "median"]))]
    means = e.groupby("method")["rmse"].mean()
    return (means.idxmin(), float(means.min())) if len(means) else (None, None)


def estimable_table(table, split="test"):
    """per target and K: the better R1, the better constant predictor, and the mark estimable"""
    rows = []
    cells = table[(table["split"] == split)][["configuration", "level", "k", "k_all"]].drop_duplicates()
    for c in cells.itertuples():
        r1, e_r1 = better(table, R1, c.configuration, c.level, c.k, c.k_all, split)
        _, e_mean = better(table, ["mean"], c.configuration, c.level, c.k, c.k_all, split)
        _, e_median = better(table, ["median"], c.configuration, c.level, c.k, c.k_all, split)
        if r1 is None or e_mean is None:
            continue
        rows.append({"configuration": c.configuration, "level": c.level, "k": c.k, "k_all": c.k_all,
                     "r1": r1, "e_r1": e_r1, "e_mean": e_mean, "e_median": e_median,
                     "estimable": estimable(e_r1, e_mean, e_median)})
    return pd.DataFrame(rows)


def default_comparisons(table):
    """every method of every target against the better R1 at K = 20, 100 and all"""
    test = table[(table["split"] == "test") & (table["regressor"] == "mlp") & ~table["method"].isin(R1)]
    return test[["method", "configuration", "level"]].drop_duplicates().rename(columns={"method": "method_a"})


def bootstrap_table(workspace, table, comparisons):
    rows = []
    for c in comparisons.itertuples():
        for k, k_all in [(20, False), (100, False), (None, True)]:
            r1 = getattr(c, "method_b", None) or better(table, R1, c.configuration, c.level, k, k_all)[0]
            if r1 is None:
                continue
            try:
                result = compare_methods(workspace, table, c.method_a, r1, c.configuration, c.level, k, k_all)
            except (KeyError, FileNotFoundError):   # no predictions.pt (a stage before W1), or not this K
                continue
            rows.append({"method_a": c.method_a, "method_b": r1, "configuration": c.configuration,
                         "level": c.level, "k": "all" if k_all else k, **result})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    workspace, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    table = collect.collect(workspace)
    comparisons = pd.read_csv(sys.argv[3]) if len(sys.argv) > 3 else default_comparisons(table)
    bootstrap_table(workspace, table, comparisons).to_csv(out / "bootstrap.csv", index=False)
    estimable_table(table).to_csv(out / "estimable.csv", index=False)
    print("bootstrap.csv, estimable.csv ->", out)
