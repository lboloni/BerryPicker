"""checkpoint04.py (PLAN-Norris-2026-12-18-Weekend, section 7.1): the checkpoint at the end of a tier, or a partial one.
Built on checkpoint.py of Norris 03. Each step runs on its own; a step that fails is written into SUMMARY.md with
the end of its output, and the next step still runs (a checkpoint reports what it can):

1. collect.py Norris_04 -> <out>/all_results.csv, incomplete.csv; then store.py build-measurements norris-04;
2. the headlines of the tier: the measured pairs of the tier, each kind against the better R1 of the target
   (K = all, mlp, test; cells with 3 seeds), the R1 from Norris 02, 03 and 04 together;
3. the analyses of section 7.1, steps 3-5, as their scripts are written (ANALYSES; a missing one is listed as
   "not yet");
4. SUMMARY.md: "TIER <name> COMPLETE <time>" (or PARTIAL) and the headlines;
5. a line in store/CHANGELOG.md, then store.py check (a failure is a deviation in the summary).
The driver commits and pushes <out>, the store and the progress file after the unit.

usage: python checkpoint04.py <tier name | partial>"""
import datetime
import os
import pathlib
import subprocess
import sys

import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
PREV = HERE.parent / "_2026_12_10_norris_runs"
sys.path.insert(0, str(HERE))
PYTHON = sys.executable
PAPER = pathlib.Path.home() / "WORK/our_papers/paper-RAS2027-ProprioTransfer"
OUT, STORE = PAPER / "results" / "runs" / "norris-04", PAPER / "results" / "store"
FLOWS = pathlib.Path("/mnt/vm_external_10TB/robi/berry_things/BerryPicker-Flows")
STORE_PY = PAPER / "analysis" / "store.py"
KINDS = ["vgg19", "vit", "ft-vgg19", "ft-vit"]
ANALYSES = [("pair table and intervals (7.1, steps 2-3)", "pair_table.py", []),
            ("contact sheet (9.1)", "contact_sheet.py", []),
            ("MANIFEST (7.2)", "manifest.py", [])]   # (name, script in HERE, arguments), as written


def run(name, command):
    p = subprocess.run([str(c) for c in command], capture_output=True, text=True, cwd=PAPER)
    return name, p.returncode, (p.stdout + p.stderr).strip().splitlines()[-8:]


def tier_pairs(tier):
    """the directed pairs that the units of a tier measured, from driver04 (no driver state is read)"""
    import driver04 as d4
    if tier == "AC":
        return [p for c in d4.CROPSIM for p in d4.cropsim_pairs(c)]
    if tier == "A1":
        return d4.q1_pairs() + d4.q2_pairs()
    return []


def cells(frames):
    t = pd.concat(frames, ignore_index=True)
    t = t[(t.regressor == "mlp") & (t.split == "test") & (t.k_all.astype(str) == "True")]
    per_seed = t.groupby(["configuration", "level", "method", "seed"]).rmse.mean().reset_index()
    c = per_seed.groupby(["configuration", "level", "method"]).rmse.agg(["mean", "count"]).reset_index()
    return c[c["count"] == 3]


def frames():
    sys.path.insert(0, str(PAPER / "analysis"))
    import store
    out = [store.measurements(r) for r in ("norris-02", "norris-03")]
    if (OUT / "all_results.csv").exists():
        out.append(pd.read_csv(OUT / "all_results.csv", low_memory=False))
    return out


def headlines(tier):
    pairs = tier_pairs(tier)
    if not pairs:
        return []
    c = cells(frames())
    c = c[c.level == "L1"]
    lines = [f"**The pairs of tier {tier}** (the error at K = all, mlp, test, 3 seeds; the ratio to the better R1 "
             "of the target, below 1 better than the generic encoder; the kind is not selected here):", "",
             "| Source → target | " + " | ".join(KINDS) + " |", "|---|" + "---|" * len(KINDS)]
    for s, t in pairs:
        ct = c[c.configuration == t].set_index("method")["mean"]
        r1 = min(ct.get("R1-vgg19", float("nan")), ct.get("R1-vit", float("nan")))
        row = []
        for k in KINDS:
            m = [v for name, v in ct.items() if name in (f"control-{k}-from-{s}", f"transfer-{k}-from-{s}")]
            row.append(f"{m[0] / r1:.3f}" if m else "–")
        lines.append(f"| `{s}` → `{t}` | " + " | ".join(row) + " |")
    return lines


def main(which):
    OUT.mkdir(parents=True, exist_ok=True)
    steps = [run("collect", [PYTHON, PREV / "collect.py", FLOWS / "Norris_04", OUT])]
    steps.append(run("store measurements", [PYTHON, STORE_PY, "build-measurements", "norris-04"]))
    try:
        heads = headlines(which)
    except Exception as error:              # a report says what failed, and goes on
        heads = [f"(the headlines failed: {error!r})"]
    if which == "AC":                       # 4.9: the staged paper outputs with the CropSim rows, into <out>/paper
        os.environ["NORRIS_RES3"] = "norris-03,norris-04"
        steps.append(run("paper outputs", [PYTHON, HERE.parent / "_2026_12_17_norris_03" / "paper_outputs.py",
                                           OUT / "paper"]))
    if which == "A4":                       # 4.3: the choice of A10 and B8, before A10 starts
        steps.append(run("select_a10", [PYTHON, HERE / "select_a10.py"]))
    for name, script, args in ANALYSES:
        steps.append(run(name, [PYTHON, HERE / script, *args]) if (HERE / script).exists()
                     else (name, None, ["not yet"]))
    steps.append(run("maps (8)", [PYTHON, PAPER / "analysis" / "map_all.py", OUT]))
    stamp = datetime.datetime.now().isoformat(timespec="minutes")
    title = "PARTIAL CHECKPOINT" if which == "partial" else f"TIER {which} COMPLETE"
    with open(STORE / "CHANGELOG.md", "a") as f:
        f.write(f"- {stamp}, norris-04, checkpoint {which}: `measurements/norris-04.csv.gz` rebuilt from the run's "
                "`all_results.csv`.\n")
    steps.append(run("store check", [PYTHON, STORE_PY, "check"]))
    text = [f"## {title} {stamp}", ""] + heads + ["", "Steps:", ""]
    for name, code, tail in steps:
        state = "done" if code == 0 else "not yet" if code is None else f"FAILED ({code})"
        text.append(f"- {name}: {state}" + ("" if code in (0, None) else ": " + " / ".join(tail)[-600:]))
    summary = OUT / "SUMMARY.md"
    old = summary.read_text() if summary.exists() else \
        "# SUMMARY of the run Norris 04 (PLAN-Norris-2026-12-18-Weekend)\n\nThe answers of section 11 follow the checkpoints.\n"
    summary.write_text(old.rstrip("\n") + "\n\n" + "\n".join(text) + "\n")
    print("\n".join(text))


if __name__ == "__main__":
    main(sys.argv[1])
