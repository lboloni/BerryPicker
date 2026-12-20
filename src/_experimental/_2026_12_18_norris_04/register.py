"""register.py (PLAN-Norris-2026-12-18-Weekend, sections 2.1, 4 and 9.2): a new pack enters the run.

1. the automatic checks of section 4: for a derived pack, the yaml files of every demonstration equal the parent's
   (so the labels are the parent's at the same frame indices) and the frame counts equal the parent's; for every
   pack, no black or constant frame (a frame is black when its mean is below 3, constant when its standard
   deviation is below 2). The result is a row of <out>/datasets/pack_checks.csv;
2. the configuration in proprio_transfer_norris.yaml (the parent's levels, the pack, the camera) - only if it passed;
3. a row of store/configs.csv (the next free id, run norris-04), with label_check pass or fail;
4. the configuration in store/curation.yaml as undecided.
Nothing is registered twice: a name already in configs.csv is left alone.

usage: python register.py <name> <parent> <experiment> [factor strength]"""
import csv
import fcntl
import filecmp
import functools
import pathlib
import sys

import cv2
import numpy as np
import yaml

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from transform_pack import DATASETS_YAML, PACKS  # noqa: E402

PAPER = pathlib.Path.home() / "WORK/our_papers/paper-RAS2027-ProprioTransfer"
STORE = PAPER / "results" / "store"
OUT = PAPER / "results" / "runs" / "norris-04"
RUN = "norris-04"


def frames_of(video):
    cap, n, bad = cv2.VideoCapture(str(video)), 0, 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            return n, bad
        n += 1
        bad += int(bgr.mean() < 3 or bgr.std() < 2)


def check(pack, camera, parent_pack=None):
    """(passes, frames, reason)"""
    total, reasons = 0, []
    for d in sorted(x for x in pack.iterdir() if x.is_dir()):
        n, bad = frames_of(d / f"video_{camera}.mp4")
        total += n
        if bad:
            reasons.append(f"{d.name}: {bad} black or constant frames")
        if parent_pack is not None:
            p = parent_pack / d.name
            for f in p.glob("_*.yaml"):
                if f.name != "_metadata.yaml" and not filecmp.cmp(f, d / f.name, shallow=False):
                    reasons.append(f"{d.name}/{f.name} differs from the parent")
            if frames_of(p / f"video_{camera}.mp4")[0] != n:
                reasons.append(f"{d.name}: frame count differs from the parent")
    return not reasons, total, "; ".join(reasons[:5])


LOCK = PAPER / "build" / "norris_04" / "register.lock"


def locked(fn):
    """registrations from processes that run at the same time took the same next id (store check, B1 checkpoint,
    2026-12-20): read, number and append under one exclusive file lock"""
    @functools.wraps(fn)
    def wrap(*args, **kwargs):
        LOCK.parent.mkdir(parents=True, exist_ok=True)
        with open(LOCK, "a") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                return fn(*args, **kwargs)
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)
    return wrap


def next_id(rows):
    return f"C{max(int(r['id'][1:]) for r in rows) + 1:03d}"


@locked
def register(name, parent, experiment, factor="", strength="", sim_real=None, provenance=None, notes="",
             pack_name=None, compare_parent=True):
    path = STORE / "configs.csv"
    rows = list(csv.DictReader(open(path)))
    if any(r["name"] == name for r in rows):
        return next(r["id"] for r in rows if r["name"] == name)
    datasets = yaml.safe_load(open(DATASETS_YAML))["configs"]
    pc = datasets[parent]
    pack_name = pack_name or name
    pack, camera = PACKS / pack_name, pc["camera"]
    passes, frames, reason = check(pack, camera, PACKS / pathlib.Path(pc["pack"]).name if compare_parent else None)
    (OUT / "datasets").mkdir(parents=True, exist_ok=True)
    checks = OUT / "datasets" / "pack_checks.csv"
    new_file = not checks.exists()
    with open(checks, "a", newline="") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["configuration", "pack", "frames", "passes", "reason"])
        w.writerow([name, pack_name, frames, passes, reason])
    if passes:
        with open(DATASETS_YAML, "a") as f:
            f.write(f"  # PLAN-Norris-2026-12-18-Weekend, {experiment}: {parent} {notes or f'with {factor} {strength}'}\n"
                    f"  {name}:\n    pack: ProprioTransfer/{pack_name}\n    camera: {camera}\n    levels:\n")
            for level, run in pc["levels"].items():
                f.write(f"      {level}: [{run[0]}, {run[1]}]\n")
    p = next(r for r in rows if r["name"] == parent)
    row = dict(p, id=next_id(rows), name=name, run=RUN, experiment=experiment, parent=parent,
               sim_real=sim_real or p["sim_real"], factor=factor, strength=strength, pack=pack_name, frames=frames,
               label_check="pass" if passes else "fail",
               provenance=provenance or f"parent {parent} ({p['provenance']}); {factor} {strength}, "
                                        f"ProprioTransfer/{pack_name}/{pack_name}.yaml",
               workspace="Norris_04", notes=notes if passes else f"not used: {reason}")
    with open(path, "a", newline="") as f:
        csv.DictWriter(f, fieldnames=list(rows[0].keys())).writerow(row)
    with open(STORE / "curation.yaml") as f:
        text = f.read()
    entry = f'  {row["id"]}: {{name: {name}, decision: undecided, reason: ""}}\n'
    text = text.replace("\npairs:", "\n" + entry.rstrip("\n") + "\npairs:", 1) if "\npairs:" in text else text + entry
    (STORE / "curation.yaml").write_text(text)
    return row["id"]


if __name__ == "__main__":
    print(register(*sys.argv[1:]))


@locked
def register_new(name, experiment, pack_name, camera, levels, fields, notes=""):
    """a pack without a parent (a render or an import): the checks without the parent's, the datasets yaml entry with
    the given levels ({level: [exp, run]}), and the registry row from fields (robot, kinematics, lab, sim_real,
    source_resolution, provenance)"""
    path = STORE / "configs.csv"
    rows = list(csv.DictReader(open(path)))
    if any(r["name"] == name for r in rows):
        return next(r["id"] for r in rows if r["name"] == name)
    passes, frames, reason = check(PACKS / pack_name, camera)
    (OUT / "datasets").mkdir(parents=True, exist_ok=True)
    checks = OUT / "datasets" / "pack_checks.csv"
    new_file = not checks.exists()
    with open(checks, "a", newline="") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["configuration", "pack", "frames", "passes", "reason"])
        w.writerow([name, pack_name, frames, passes, reason])
    if passes:
        with open(DATASETS_YAML, "a") as f:
            f.write(f"  # PLAN-Norris-2026-12-18-Weekend, {experiment}: {notes}\n"
                    f"  {name}:\n    pack: ProprioTransfer/{pack_name}\n    camera: {camera}\n    levels:\n")
            for level, run in levels.items():
                f.write(f"      {level}: [{run[0]}, {run[1]}]\n")
    row = {k: "" for k in rows[0]}
    row.update(fields, id=next_id(rows), name=name, run=RUN, experiment=experiment, camera=camera, pack=pack_name,
               frames=frames, label_check="pass" if passes else "fail", workspace="Norris_04",
               notes=notes if passes else f"not used: {reason}")
    with open(path, "a", newline="") as f:
        csv.DictWriter(f, fieldnames=list(rows[0].keys())).writerow(row)
    text = (STORE / "curation.yaml").read_text()
    entry = f'  {row["id"]}: {{name: {name}, decision: undecided, reason: ""}}'
    (STORE / "curation.yaml").write_text(text.replace("\npairs:", "\n" + entry + "\npairs:", 1))
    return row["id"]
