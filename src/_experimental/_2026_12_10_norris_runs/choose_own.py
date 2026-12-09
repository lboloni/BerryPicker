"""choose_own.py (PLAN-Norris-2026-12-09, W9, phase 6): the own encoder of every target
(DESIGN-Methods.md): the best of its four own encoders vgg19, vit, ft-vgg19, ft-vit on the
selection split (K = all, mlp, the mean over the seeds).

Writes <out>/own_encoder.yaml: configuration -> level -> kind.

usage: python choose_own.py <workspace> <out>"""
import pathlib
import sys

import yaml

import collect

OWN = ["vgg19", "vit", "ft-vgg19", "ft-vit"]


def choose(table):
    e = table[(table["split"] == "selection") & table["k_all"] & (table["regressor"] == "mlp")
              & table["method"].isin(OWN)]
    means = e.groupby(["configuration", "level", "method", "seed"])["rmse"].mean() \
        .groupby(["configuration", "level", "method"]).mean().reset_index()
    out = {}
    for (config, level), rows in means.groupby(["configuration", "level"]):
        out.setdefault(config, {})[level] = rows.loc[rows["rmse"].idxmin(), "method"]
    return out


if __name__ == "__main__":
    workspace, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    chosen = choose(collect.collect(workspace))
    yaml.safe_dump(chosen, open(out / "own_encoder.yaml", "w"))
    print(yaml.safe_dump(chosen))
