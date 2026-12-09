"""timing_norris.py (PLAN-Norris-2026-12-09, phase 2, the timing; section 3.2 and W11): the estimate of
every phase from the measured time of one stage of each kind.

- the measured times: <timing workspace>/results/<family>/<run>/exprun.yaml (time_started,
  time_done) of the timing flow (so101-side, L1, seed 0, the real settings, encoders and VAEs at
  10 epochs); an encoder or a VAE is a time per epoch, scaled linearly to its epochs;
- the stages of every unit: the units of norris_driver.Units, each flow built in place with a
  synthetic split (as test_driver.TestUnits does), its stages sorted into the kinds of KINDS;
- the dataset builds of phase 4: the minutes per frame of the smoke's builds, times the frames of
  EIGHT; the other script units keep the hand-written hours of estimates.yaml;
- rule 3.2: GPU-hours of a phase = the sum over its stages; wall hours = GPU-hours / free GPUs.

Writes estimates.yaml (source: measured in phase 2) and prints the table.

usage: python timing_norris.py <timing workspace> <phase-4 minutes per frame> [--free N] [--write]
  (the minutes per frame of the smoke's builds, all four techniques of one frame together)"""
import argparse
import datetime
import json
import pathlib
import re
import sys
import tempfile

import yaml

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent / "_2026_12_07_proprio_transfer"))
import norris_driver as nd  # noqa: E402

TIMING_EPOCHS = 10
# the frames of each configuration (phase 0, step 8)
FRAMES = {"al5d-real": 4521, "al5d-oct-sim": 5088, "al5d-oct-real": 5088, "panda": 4500, "g1": 5000, "hand": 5000,
          "so101-side": 3058, "so101-up": 3058, "koch-laptop": 5807, "koch-phone": 5807, "aloha-high": 5289,
          "aloha-low": 5289, "ur5": 4865}


def stage_minutes(workspace):
    """{(family, run): minutes} of every finished stage of a workspace"""
    out = {}
    for path in pathlib.Path(workspace, "results").glob("*/*/exprun.yaml"):
        e = yaml.safe_load(open(path))
        if e.get("time_done") and e.get("time_started"):
            t = [datetime.datetime.fromisoformat(str(e[k])) for k in ("time_started", "time_done")]
            out[path.parent.parent.name, path.parent.name] = (t[1] - t[0]).total_seconds() / 60
    return out


def kind_of(entry):
    """(kind, epochs) of a flow entry; epochs only for an encoder or a VAE"""
    family, run, name = entry["experiment"], entry["run"], entry["name"]
    if name.startswith("Compare"):
        return "compare", None
    if family == "sensorprocessing_conv_vae_neo":
        return "vae-neo", None
    if family == "sensorprocessing_vae_gan":
        return "vae-gan", None
    if family in ("sensorprocessing_propriotuned_cnn", "sensorprocessing_propriotuned_Vit"):
        backbone = "vgg19" if family.endswith("cnn") else "vit"
        epochs = int(re.search(r"_e(\d+)_", run).group(1)) if re.search(r"_e(\d+)_", run) else None
        return ("ft-" if "_fz0_" in run else "") + backbone, epochs
    if run.endswith("_sel"):
        return "sel", None
    if "_G-" in run:
        return "vp-generic", None
    return "vp", None


def per_kind(measured):
    """minutes of a stage of each kind; per epoch for the encoders and the VAEs"""
    kinds = {}
    for (family, run), minutes in measured.items():
        kind, _ = kind_of({"experiment": family, "run": run, "name": ""})
        kinds.setdefault(kind, []).append(minutes)
    out = {k: sum(v) / len(v) for k, v in kinds.items()}
    for k in ("vgg19", "vit", "ft-vgg19", "ft-vit", "vae-neo", "vae-gan"):
        if k in out:
            out[k] /= TIMING_EPOCHS
    return out


def unit_entries(units):
    """{unit: [entries]} of the flow units, built in place with a synthetic split of 10 demonstrations"""
    from demonstration.demopack import group_chooser_sp_vp_standard
    from exp_run_config import Config
    from flow import setup_flow
    from selfvp_flow import FAMILIES, SelfVPFlow
    saved = Config().get_exprun_path(), Config().get_results_path()
    sources, selection = group_chooser_sp_vp_standard([f"d{i}" for i in range(1, 11)])
    out = {}
    with tempfile.TemporaryDirectory() as flows:
        try:
            setup_flow("timing_units", FAMILIES, flows_path=flows)
            for u in [u for u in units if u["kind"] == "flow"]:
                p = yaml.safe_load(open(u["command"][2]))
                p.pop("recipes_file", None)
                builder = SelfVPFlow(dict(p, flow_name="timing_units", stl10_dir=p.get("stl10_dir") and flows,
                                          creation_style="exist-ok", levels=p.get("levels"),
                                          encoders=p.get("encoders", []), r1=p.get("r1", []),
                                          transfers=p.get("transfers", []), sp_max_demos=None))
                builder.selections = {c["pack"]: dict(selection, _sources=sources) for c in builder.configs.values()}
                builder.build()
                out[u["name"]] = builder.all_entries
        finally:
            Config().set_exprun_path(saved[0])
            Config().set_results_path(pathlib.Path(saved[1]).expanduser())
    return out


def estimate(units, entries, kinds, epochs_vae, phase4_hours, planned, free):
    """{phase: {gpu_hours, wall_hours}} and {phase: {kind: stages}}"""
    gpu, counts, seen = {}, {}, set()
    for u in units:
        phase = u["phase"]
        if u["kind"] != "flow":
            continue
        for e in entries[u["name"]]:
            kind, epochs = kind_of(e)
            if kind == "compare" or (e["experiment"], e["run"]) in seen:
                continue                       # a stage of an earlier unit is not run again (pending_only)
            seen.add((e["experiment"], e["run"]))
            counts.setdefault(phase, {}).setdefault(kind, 0)
            counts[phase][kind] += 1
            if kind in ("vae-neo", "vae-gan"):
                minutes = kinds[kind] * epochs_vae
            elif epochs is not None:
                minutes = kinds[kind] * epochs
            else:
                minutes = kinds[kind]
            gpu[phase] = gpu.get(phase, 0) + minutes / 60
    out = {}
    for phase in planned:
        if phase in gpu:
            out[phase] = {"gpu_hours": round(gpu[phase], 1), "wall_hours": round(gpu[phase] / free, 1)}
        elif phase == 4:
            out[phase] = {"gpu_hours": round(phase4_hours, 1), "wall_hours": round(phase4_hours, 1)}
        else:
            out[phase] = dict(planned[phase])
    return out, counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("workspace")
    parser.add_argument("phase4_minutes_per_frame", type=float)
    parser.add_argument("--free", type=int, default=4)
    parser.add_argument("--write", action="store_true")
    a = parser.parse_args()
    kinds = per_kind(stage_minutes(a.workspace))
    print("minutes per stage (per epoch for encoders and VAEs):", json.dumps({k: round(v, 3) for k, v in kinds.items()}))
    with tempfile.TemporaryDirectory() as tmp:
        units = nd.Units(pathlib.Path(tmp, "work"), pathlib.Path(tmp, "out"), nd.SETTINGS).make()
        entries = unit_entries(units)
    planned = {k: v for k, v in yaml.safe_load(open(nd.ESTIMATES)).items() if k != "source"}
    phase4 = a.phase4_minutes_per_frame * sum(FRAMES[c] for c in nd.EIGHT) / 60   # the four techniques together
    result, counts = estimate(units, entries, kinds, nd.SETTINGS["epochs_vae"], phase4, planned, a.free)
    print("| Phase | Tier | Stages by kind | GPU-hours | Wall hours |")
    print("|---|---|---|---|---|")
    tiers = {u["phase"]: u["tier"] for u in units}
    for phase, v in result.items():
        print(f"| {phase} | {tiers.get(phase, '-')} | {counts.get(phase, '')} | {v['gpu_hours']} | {v['wall_hours']} |")
    tier1 = sum(v["wall_hours"] for p, v in result.items() if p in (2, 3, 4, 5, 6, 7, 8))
    print(f"tier 1 wall hours (phases 3-8): {tier1:.1f}")
    if a.write:
        out = {"source": "measured in phase 2"}
        out.update(result)
        text = ("# W11: the estimate of each phase from the timing of phase 2 (timing_norris.py), "
                f"{a.free} free GPUs\n" + yaml.safe_dump(out, sort_keys=False))
        nd.ESTIMATES.write_text(text)
        print("->", nd.ESTIMATES)
