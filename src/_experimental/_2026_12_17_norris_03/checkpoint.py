"""checkpoint.py (PLAN-Norris-2026-12-17, section 7): the checkpoint at the end of a tier, or a partial one.

The steps, each run on its own; a step that fails is written into SUMMARY.md with the end of its output,
and the next step still runs (a checkpoint reports what it can):
1. collect.py Norris_03 -> <out>/all_results.csv, incomplete.csv;
2. the headlines of the tier, from results/norris_02 and results/norris_03 together (cells with 3 seeds);
3. the paper's analysis into <out>/paper/ (paper_outputs.py, once item 1.9 exists);
4. the distance D-A of every configuration with R1 latents (distance.py), into <out>/distance/;
5. SUMMARY.md: "TIER <n> COMPLETE <time>" (or PARTIAL) and the headlines.
The driver commits and pushes <out> after the unit.

usage: python checkpoint.py <tier | partial>"""
import datetime
import pathlib
import subprocess
import sys

import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
PREV = HERE.parent / "_2026_12_10_norris_runs"
PYTHON = sys.executable
PAPER = pathlib.Path.home() / "WORK/our_papers/paper-RAS2027-ProprioTransfer"
OUT, OLD = PAPER / "results" / "norris_03", PAPER / "results" / "norris_02"
FLOWS = pathlib.Path("/mnt/vm_external_10TB/robi/berry_things/BerryPicker-Flows")
SIMS = ["al5d-oct-sim", "al5d-sim2-close", "al5d-sim2-wide"]


def run(name, command):
    p = subprocess.run([str(c) for c in command], capture_output=True, text=True)
    return name, p.returncode, (p.stdout + p.stderr).strip().splitlines()[-8:]


def table():
    frames = [pd.read_csv(path, low_memory=False) for path in (OLD / "all_results.csv", OUT / "all_results.csv")
              if path.exists()]
    t = pd.concat(frames, ignore_index=True)
    t = t[(t.regressor == "mlp") & (t.split == "test") & (t.k_all.astype(str) == "True")]
    # the error of a stage: the mean over the dimensions; of a cell: the mean over 3 seeds
    per_seed = t.groupby(["configuration", "level", "method", "seed"]).rmse.mean().reset_index()
    cells = per_seed.groupby(["configuration", "level", "method"]).rmse.agg(["mean", "count"]).reset_index()
    return cells[cells["count"] == 3]


def ratio_rows(cells, target, methods):
    """each method on the target against the better R1 of the target, K = all, mlp"""
    c = cells[(cells.configuration == target) & (cells.level == "L1")].set_index("method")["mean"]
    r1 = min(c.get("R1-vgg19", float("nan")), c.get("R1-vit", float("nan")))
    return [f"| {target} | `{m}` | {c[m]:.4f} | {c[m] / r1:.3f} |" for m in methods if m in c]


def headlines():
    cells = table()
    lines = ["**The simulations against the real AL5D** (C3; the error at K = all, mlp, and its ratio to the "
             "better R1 of the target; below 1 is better than the generic encoder):", "",
             "| Target | Method | RMSE | Ratio to R1 |", "|---|---|---|---|"]
    lines += ratio_rows(cells, "al5d-real", [f"control-{k}-from-{s}" for s in SIMS
                                             for k in ("vgg19", "vit", "ft-vgg19", "ft-vit")])
    lines += ["", "**The simulations as sources for the SO-101** (T-F1, T-FT1, T-S):", "",
              "| Target | Method | RMSE | Ratio to R1 |", "|---|---|---|---|"]
    lines += ratio_rows(cells, "so101-side", [f"transfer-{k}-from-{s}" for s in SIMS
                                              for k in ("vgg19", "vit", "ft-vgg19", "ft-vit")]
                        + [f"{k}-from-{s}" for s in SIMS for k in ("vae-gan", "vae-neo")])
    for target in ("koch-laptop", "panda"):
        lines += ratio_rows(cells, target, [f"{k}-from-{s}" for s in SIMS for k in ("vae-gan", "vae-neo")])
    news = sorted(set(cells.configuration) - set(pd.read_csv(OLD / "all_results.csv", usecols=["configuration"],
                                                             low_memory=False).configuration))
    lines += ["", f"**Configurations of Norris_03 with complete cells:** {', '.join(news) or 'none'}."]
    return lines


def main(which):
    OUT.mkdir(parents=True, exist_ok=True)
    steps = [run("collect", [PYTHON, PREV / "collect.py", FLOWS / "Norris_03", OUT])]
    try:
        heads = headlines()
    except Exception as error:              # a report says what failed, and goes on
        heads = [f"(the headlines failed: {error!r})"]
    if (HERE / "paper_outputs.py").exists():
        steps.append(run("paper outputs", [PYTHON, HERE / "paper_outputs.py", OUT / "paper"]))
    steps.append(run("distance D-A", [PYTHON, HERE / "distance03.py", OUT / "distance"])
                 if (HERE / "distance03.py").exists() else ("distance D-A", None, ["not yet (item 1.9)"]))
    word = "PARTIAL" if which == "partial" else "COMPLETE"
    title = f"TIER {which} {word}" if which != "partial" else "PARTIAL CHECKPOINT"
    text = [f"## {title} {datetime.datetime.now().isoformat(timespec='minutes')}", ""] + heads + ["", "Steps:", ""]
    for name, code, tail in steps:
        state = "done" if code == 0 else "skipped" if code is None else f"FAILED ({code})"
        text.append(f"- {name}: {state}" + ("" if code in (0, None) else ": " + " / ".join(tail)[-600:]))
    summary = OUT / "SUMMARY.md"
    old = summary.read_text() if summary.exists() else "# SUMMARY of the run Norris_03 (PLAN-Norris-2026-12-17)\n\n"
    summary.write_text(old.rstrip("\n") + "\n\n" + "\n".join(text) + "\n")
    print("\n".join(text))


if __name__ == "__main__":
    main(sys.argv[1])
