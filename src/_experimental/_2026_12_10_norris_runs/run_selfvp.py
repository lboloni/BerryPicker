"""run_selfvp.py (PLAN-Norris-2026-12-09, W10): one flow unit of the driver. Does what the cells
of Flow_SelfVisualProprioception.ipynb do, with every parameter of SelfVPFlow taken from a yaml
file, so that the units can use the parameters of W2-W9.

- recipes_file: a calibration.yaml (calibrate.py); its recipes become the parameter recipes;
  read when the unit runs, not when units.yaml is written;
- --gpus 0,1: the GPUs the driver found free (the night's gpu_runner and phased); none: 1 worker;
- --check: only build the flow and print the stages that have not finished, one per line as
  "pending: <stage>" (the driver's test of the unit's expected files, and the size of the unit
  of W11); runs nothing. The prefix separates them from the lines that Config prints;
- the comparison stages (Compare_SelfVP, Compare_Transfers) are not run: a unit's comparison
  sees only its own stages (a transfer unit has no R1 of its target, and the notebook fails),
  every unit would overwrite the one comparison of the workspace, and the analyses read the
  results of the stages through collect.py (phase 2, smoke test).

usage: python run_selfvp.py <params.yaml> [--gpus 0,1,2] [--check]"""
import argparse
import pathlib
import sys

import yaml

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent / "_2026_12_07_proprio_transfer"))

from exp_run_config import Config  # noqa: E402
Config.PROJECTNAME = "BerryPicker"
from flow import run_flow, setup_flow  # noqa: E402
from selfvp_flow import FAMILIES, SelfVPFlow, gpu_runner  # noqa: E402

PENDING = "pending: "
DEFAULTS = {"levels": None, "encoders": [], "seeds": [0, 1, 2], "sp_max_demos": None, "r1": [], "transfers": [],
            "b4": [], "seg_self": [], "creation_style": "exist-ok", "pending_only": True}


def params_of(path):
    p = dict(DEFAULTS, **yaml.safe_load(open(path)))
    if p.get("recipes_file"):
        recipes = yaml.safe_load(open(p["recipes_file"]))
        p["recipes"] = {kind: {key: recipe[key] for key in ("epochs", "learning_rate", "freeze") if key in recipe}
                        for kind, recipe in recipes.items()}
    return p


def builder_of(p):
    setup_flow(p["flow_name"], FAMILIES)
    builder = SelfVPFlow(p)
    builder.import_packs()
    builder.build()
    return builder


def pending(builder):
    """the stages of the unit that have not finished (the comparisons excluded)"""
    return [e["name"] for e in builder.pending(builder.all_entries) if not e["name"].startswith("Compare")]


def main(path, gpus, check):
    p = params_of(path)
    if check:
        for name in pending(builder_of(dict(p, pending_only=False))):
            print(f"{PENDING}{name}")
        return
    expruns_path, results_path, notebooks_path = setup_flow(p["flow_name"], FAMILIES)
    builder = SelfVPFlow(p)
    builder.import_packs()
    expruns, _ = builder.build()
    if gpus:
        expruns = builder.phased()
    expruns = [e for e in expruns if not e["name"].startswith("Compare")]
    print(f"{len(builder.all_entries)} stages, {len(expruns)} to run, GPUs {gpus}", flush=True)
    runner = {"workers": len(gpus), "notebook_runner": gpu_runner(gpus)} if gpus else {"workers": 1}
    run_flow(expruns, expruns_path, results_path, notebooks_path, on_failure="continue", **runner)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("params")
    parser.add_argument("--gpus", default="")
    parser.add_argument("--check", action="store_true")
    a = parser.parse_args()
    main(a.params, [int(g) for g in a.gpus.split(",") if g], a.check)
