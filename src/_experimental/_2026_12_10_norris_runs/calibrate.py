"""calibrate.py (PLAN-Norris-2026-12-09, W9, phase 5): the recipes of the own encoder
(DESIGN-Methods.md, "The calibration"). From the selection stages of the calibration grid
(estimators cal-<kind>-<recipe>): for every recipe and configuration of CAL6, the error of mlp
at K = all as a ratio to the better R1 on the same split; per backbone, the frozen recipe and
the ft recipe with the lowest mean ratio over CAL6. A tie goes to the fewer epochs, then to the
higher learning rate.

Writes <out>/calibration.csv (every recipe and configuration) and <out>/calibration.yaml (the
recipes parameter of the flow: vgg19, vit, ft-vgg19, ft-vit -> epochs, learning_rate, freeze).

usage: python calibrate.py <workspace> <out>"""
import pathlib
import re
import sys

import pandas as pd
import yaml

import collect

CAL6 = ["al5d-real", "so101-side", "koch-laptop", "panda", "aloha-high", "g1"]
RECIPE = re.compile(r"_e(\d+)_lr([0-9.]+)_fz([01])")


def recipe_of(sp_run):
    epochs, lr, freeze = RECIPE.search(sp_run).groups()
    return int(epochs), float(lr), freeze == "1"


def ratios(table, configs=CAL6):
    """the ratio of every recipe of the grid to the better R1, per configuration (selection, K = all, mlp)"""
    e = table[(table["split"] == "selection") & table["k_all"] & (table["regressor"] == "mlp")
              & table["configuration"].isin(configs)]
    e = e.groupby(["configuration", "level", "method", "sp_run"])["rmse"].mean().reset_index()
    r1 = e[e["method"].isin(["R1-vgg19", "R1-vit"])].groupby(["configuration", "level"])["rmse"].min()
    grid = e[e["method"].str.startswith("cal-")].copy()
    grid["backbone"] = grid["method"].str.extract(r"^cal-(?:ft-)?(vgg19|vit)-")[0]
    grid[["epochs", "learning_rate", "freeze"]] = pd.DataFrame(
        grid["sp_run"].map(recipe_of).tolist(), index=grid.index)
    grid["ratio"] = grid["rmse"] / grid.set_index(["configuration", "level"]).index.map(r1).values
    return grid


def choose(grid):
    """per backbone, the frozen and the ft recipe with the lowest mean ratio"""
    means = grid.groupby(["backbone", "freeze", "epochs", "learning_rate"])["ratio"].mean().reset_index()
    out = {}
    for (backbone, freeze), rows in means.groupby(["backbone", "freeze"]):
        best = rows.sort_values(["ratio", "epochs", "learning_rate"], ascending=[True, True, False]).iloc[0]
        out[backbone if freeze else f"ft-{backbone}"] = {
            "epochs": int(best["epochs"]), "learning_rate": float(best["learning_rate"]), "freeze": bool(freeze),
            "mean_ratio": round(float(best["ratio"]), 4)}
    return out


if __name__ == "__main__":
    workspace, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    grid = ratios(collect.collect(workspace))
    grid.to_csv(out / "calibration.csv", index=False)
    chosen = choose(grid)
    yaml.safe_dump(chosen, open(out / "calibration.yaml", "w"), sort_keys=False)
    print(yaml.safe_dump(chosen, sort_keys=False))
