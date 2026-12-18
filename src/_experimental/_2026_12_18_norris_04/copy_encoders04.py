"""copy_encoders04.py (PLAN-Norris-2026-12-18-Weekend, section 4.1): copies into Norris_04 the encoders and the R1
results that the run reuses, so that they are not trained again: copy_encoders.py of Norris 03 with the list of 4.1.

- the own encoders (vgg19, vit, seeds 0-2) and the R1 results of the configurations of 4.1;
- for tier AC: the fine-tuned encoders (ft-vgg19, ft-vit) of the CropSim partners, and every finished run of
  ur5-cropped (the unit b-own-ur5-cropped of Norris 03b: encoders, R1 and own results).
Only runs with a time_done are copied (a run cut off by the pause of Norris 03b is trained again). The source
workspaces are only read; in the copy's exprun.yaml the old workspace path becomes Norris_04's. A run that exists in
Norris_04 is left alone.

usage: python copy_encoders04.py [--dry-run]"""
import pathlib
import re
import shutil
import sys

import yaml

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))                       # src
sys.path.insert(0, str(HERE.parent / "_2026_12_07_proprio_transfer"))
from selfvp_flow import recipe_name  # noqa: E402

FLOWS = pathlib.Path("/mnt/vm_external_10TB/robi/berry_things/BerryPicker-Flows")
TARGET = FLOWS / "Norris_04"
CALIBRATION = pathlib.Path.home() / "WORK/our_papers/paper-RAS2027-ProprioTransfer/results/runs/norris-02/calibration.yaml"
FAMILY = {"vgg19": "sensorprocessing_propriotuned_cnn", "vit": "sensorprocessing_propriotuned_Vit"}
RESULTS = "visual_proprioception_transfer"
OWN, FT = ["vgg19", "vit"], ["vgg19", "vit", "ft-vgg19", "ft-vit"]
# (workspace, configuration, kinds): section 4.1; ft kinds where tier AC needs them
NEEDED = [("Norris_02", c, FT if c == "panda" else OWN) for c in
          ["al5d-real", "panda", "so101-side", "koch-laptop", "aloha-high", "so101-up", "koch-phone", "aloha-low"]]
NEEDED += [("Norris_03", c, FT if c in ("ur5", "ur5-asu", "franka-toto", "franka-taco") else OWN) for c in
           ["ur5", "ur5-asu", "franka-toto", "franka-taco", "xarm7-ucsd", "cobotta-lsmo", "al5d-sim2-close"]]
ALL_RUNS = [("Norris_03", "ur5-cropped")]                      # every finished run of these
SEEDS = [0, 1, 2]


def finished(path):
    exprun = path / "exprun.yaml"
    return exprun.exists() and "time_done" in yaml.safe_load(open(exprun))


def runs(flows=FLOWS):
    """(source run directory, family) of everything to copy"""
    recipes = yaml.safe_load(open(CALIBRATION))
    for ws, config, kinds in NEEDED:
        res = flows / ws / "results"
        for kind in kinds:
            backbone = kind.removeprefix("ft-")
            for seed in SEEDS:
                yield res / FAMILY[backbone] / f"pt_{backbone}_128_{config}_L1_{recipe_name(recipes[kind])}_s{seed}"
        for r1 in ("r1-vgg19", "r1-vit"):
            for seed in SEEDS:
                for suffix in ("", "_sel"):
                    yield res / RESULTS / f"selfvp_{r1}_{config}_L1_s{seed}{suffix}"
    for ws, config in ALL_RUNS:
        res = flows / ws / "results"
        pattern = re.compile(rf"^(pt_(vgg19|vit)_128_{re.escape(config)}_L1_.*|selfvp_[^_]+_{re.escape(config)}_L1_.*)$")
        for family in list(FAMILY.values()) + [RESULTS]:
            for path in sorted((res / family).glob(f"*{config}*")):
                if pattern.match(path.name) and finished(path):
                    yield path


def copy(source, target_root=TARGET, dry_run=False):
    ws = source.parents[2]
    target = target_root / source.relative_to(ws)
    if not finished(source):
        return "missing"
    if target.exists():
        return "exists"
    if dry_run:
        return "would copy"
    partial = target.with_name(target.name + ".partial")
    partial.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, partial)
    exprun = partial / "exprun.yaml"
    exprun.write_text(exprun.read_text().replace(str(ws) + "/", str(target_root) + "/"))
    partial.rename(target)
    return "copied"


if __name__ == "__main__":
    dry = "--dry-run" in sys.argv
    states = {}
    for source in runs():
        state = copy(source, dry_run=dry)
        states[state] = states.get(state, 0) + 1
        print(state, source, flush=True)
    print(states)
    sys.exit(1 if states.get("missing") else 0)
