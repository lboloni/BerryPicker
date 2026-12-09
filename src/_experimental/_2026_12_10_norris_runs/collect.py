"""collect.py (PLAN-Norris-2026-12-09, W9): one table of every regressor stage of a workspace.

Writes <out>/all_results.csv, one row per (stage, regressor, K, dimension): configuration,
dataset, level, method, class, pair, variant, seed, k, k_all, regressor, dimension, rmse,
rmse_physical, unit, split (test: vp_testing; selection: the _sel stages), run, sp_run. The
constant predictors are rows of their own (method mean, median), once per target, seed and K.
Writes <out>/incomplete.csv: the cells with fewer than 3 seeds.

usage: python collect.py <workspace> <out>"""
import pathlib
import sys

import pandas as pd
import yaml

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))                       # src
sys.path.insert(0, str(HERE.parent / "_2026_12_07_proprio_transfer"))
from selfvp_flow import VARIANTS, base_config, suffix_of  # noqa: E402

FAMILY = "visual_proprioception_transfer"
SEEDS = 3
CELL = ["configuration", "level", "method", "regressor", "k_all", "k", "split"]
VARIANT_NAMES = {**{suffixes: name for name, suffixes in VARIANTS.items()},
                 ("-seg", ""): "seg->orig", ("-seg", "-segrt"): "seg->seg"}


def method_class(method):
    """the class of a method (DESIGN-Transfers.md): G generic, F tuned reduction, FT fully
    fine-tuned, S self-supervised (VAE), G+F concatenated, - constant"""
    if method in ("mean", "median"):
        return "-"
    if method.startswith(("R1-", "G-", "concat-R1+R1b")):
        return "G"
    if method.startswith("concat-R1+"):
        return "G+F"
    if "vae-" in method:
        return "S"
    if "ft-" in method:
        return "FT"
    return "F"


def source_of(method):
    return method.split("-from-")[1] if "-from-" in method else None


def stage_rows(workspace, run):
    """the rows of one regressor stage"""
    results = pd.read_csv(pathlib.Path(workspace, "results", FAMILY, run, "results.csv"))
    exp = yaml.safe_load(open(pathlib.Path(workspace, "results", FAMILY, run, "exprun.yaml")))
    config, level = exp["target"].rsplit("_", 1)
    method = exp["method"]
    source = source_of(method)
    out = pd.DataFrame({
        "configuration": config, "dataset": suffix_of(config).lstrip("-") or "orig", "level": level,
        "method": [r if r in ("mean", "median") else method for r in results["regressor"]],
        "seed": results["seed"], "k": results["k"], "k_all": results["k_all"],
        "regressor": results["regressor"], "dimension": results["joint"], "rmse": results["rmse"],
        "rmse_physical": results["rmse_physical"], "unit": results["unit"],
        "split": "selection" if run.endswith("_sel") else "test", "run": run, "sp_run": results["sp_run"]})
    out["class"] = out["method"].map(method_class)
    out["robot_run"] = exp["robot_run"]
    constant = out["method"].isin(["mean", "median"])
    out["pair"] = "" if source is None else f"{base_config(source)} -> {base_config(config)}"
    out["variant"] = "" if source is None else VARIANT_NAMES.get((suffix_of(source), suffix_of(config)), "")
    out.loc[constant, ["pair", "variant"]] = ""
    return out


def collect(workspace):
    """the table of every finished regressor stage of the workspace"""
    stages = sorted(p.parent.name for p in pathlib.Path(workspace, "results", FAMILY).glob("*/results.csv"))
    table = pd.concat([stage_rows(workspace, run) for run in stages], ignore_index=True)
    constant = table["method"].isin(["mean", "median"])
    keys = ["configuration", "level", "method", "seed", "k", "k_all", "dimension", "split"]
    return pd.concat([table[~constant], table[constant].drop_duplicates(keys)], ignore_index=True)


def incomplete(table):
    """the cells with fewer than SEEDS seeds"""
    seeds = table.groupby(CELL)["seed"].nunique().reset_index(name="seeds")
    return seeds[seeds["seeds"] < SEEDS]


def errors(table, **where):
    """the normalized error of each (configuration, level, method, regressor, k_all, k, split,
    seed): the mean RMSE over the dimensions; where: column == value filters"""
    for column, value in where.items():
        table = table[table[column] == value]
    return table.groupby(CELL + ["seed"])["rmse"].mean().reset_index()


if __name__ == "__main__":
    workspace, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    table = collect(workspace)
    table.to_csv(out / "all_results.csv", index=False)
    incomplete(table).to_csv(out / "incomplete.csv", index=False)
    print(len(table), "rows;", len(incomplete(table)), "incomplete cells ->", out)
