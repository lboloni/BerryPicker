"""copy_encoders.py (PLAN-Norris-2026-12-17, item 1.6): copies the own encoders that Norris_03 needs as
sources from Norris_02 into Norris_03, so that they are not trained again (deviation 1 of the progress file).

Norris_02 is only read. A run is copied with its whole results directory; in the copy's exprun.yaml the
paths of Norris_02 become those of Norris_03. A run that already exists in Norris_03 is left alone.
The run names follow selfvp_flow.encoder: pt_<backbone>_128_<config>_<level>_<recipe>_s<seed>, with the
recipes of results/norris_02/calibration.yaml.

usage: python copy_encoders.py [--dry-run]"""
import pathlib
import shutil
import sys

import yaml

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))                       # src
sys.path.insert(0, str(HERE.parent / "_2026_12_07_proprio_transfer"))
from selfvp_flow import recipe_name  # noqa: E402

FLOWS = pathlib.Path("/mnt/vm_external_10TB/robi/berry_things/BerryPicker-Flows")
OLD, NEW = FLOWS / "Norris_02", FLOWS / "Norris_03"
CALIBRATION = pathlib.Path.home() / "WORK/our_papers/paper-RAS2027-ProprioTransfer/results/norris_02/calibration.yaml"
FAMILY = {"vgg19": "sensorprocessing_propriotuned_cnn", "vit": "sensorprocessing_propriotuned_Vit"}
# (configuration, kinds): the sources of T1 and C3 (section 5 of the plan); panda also for C5 with T-FT1
NEEDED = [("al5d-real", ["vgg19", "vit", "ft-vgg19", "ft-vit"]), ("so101-side", ["vgg19", "vit"]),
          ("panda", ["vgg19", "vit", "ft-vgg19", "ft-vit"]), ("koch-laptop", ["vgg19", "vit"])]
SEEDS = [0, 1, 2]


def runs():
    recipes = yaml.safe_load(open(CALIBRATION))
    for config, kinds in NEEDED:
        for kind in kinds:
            backbone = kind.removeprefix("ft-")
            name = recipe_name(recipes[kind])
            for seed in SEEDS:
                yield FAMILY[backbone], f"pt_{backbone}_128_{config}_L1_{name}_s{seed}"


def copy(family, run, dry_run=False):
    source, target = OLD / "results" / family / run, NEW / "results" / family / run
    assert (source / "exprun.yaml").exists(), source
    assert "time_done" in yaml.safe_load(open(source / "exprun.yaml")), source
    if target.exists():
        return "exists"
    if dry_run:
        return "would copy"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, target.with_name(target.name + ".partial"))
    exprun = target.with_name(target.name + ".partial") / "exprun.yaml"
    exprun.write_text(exprun.read_text().replace(str(OLD) + "/", str(NEW) + "/"))
    target.with_name(target.name + ".partial").rename(target)
    return "copied"


if __name__ == "__main__":
    dry = "--dry-run" in sys.argv
    for family, run in runs():
        print(copy(family, run, dry), family, run, flush=True)
