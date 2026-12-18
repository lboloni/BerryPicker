"""checkpoint03b.py (PLAN-Norris-2026-12-18-CropSim, sections 7-8): the checkpoint at the end of a tier.

1. collect.py Norris_03 -> results/norris_03b/all_results.csv (the workspace holds Norris 03 and the new units);
2. the headlines: every same-robot pair of the plan (section 6), and the real-to-real pairs of Norris 03 as the
   reference, at K = all, mlp, as the ratio to the better R1 of the target (cells with 3 seeds);
3. the paper's analysis into results/norris_03b/paper/ (paper_outputs.py of Norris 03, with NORRIS_RES3=norris_03b);
4. SUMMARY.md: "TIER <n> COMPLETE <time>" and the headlines.

usage: python checkpoint03b.py <tier | partial>"""
import datetime
import os
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
N03 = HERE.parent / "_2026_12_17_norris_03"
sys.path.insert(0, str(N03))
import checkpoint as cp03  # noqa: E402

PYTHON = sys.executable
OUT = cp03.PAPER / "results" / "norris_03b"
KINDS = ("vgg19", "vit", "ft-vgg19", "ft-vit")
GROUPS = {"UR5": (["ur5-cropped", "ur5-sim"], ["ur5", "ur5-asu", "ur5-cropped", "ur5-sim"]),
          "Franka": (["franka-sim"], ["panda", "franka-toto", "franka-taco", "franka-sim"])}
REFERENCE = [("ur5", "ur5-asu"), ("ur5-asu", "ur5"), ("panda", "franka-toto"), ("franka-toto", "panda"),
             ("panda", "franka-taco"), ("franka-taco", "panda"), ("franka-toto", "franka-taco"),
             ("franka-taco", "franka-toto")]


def role(s, t):
    return "control" if s.split("-")[0] == t.split("-")[0] else "transfer"


def headlines():
    cp03.OUT = OUT
    cells = cp03.table()
    lines = ["**Same-robot pairs** (the error at K = all, mlp, and its ratio to the better R1 of the target; below 1 "
             "is better than the generic encoder; the rows marked *reference* are the real-to-real pairs of "
             "Norris 03):", "", "| Target | Method | RMSE | Ratio to R1 |", "|---|---|---|---|"]
    for news, robot in GROUPS.values():
        pairs = [(s, t) for n in news for x in robot if x != n for s, t in ((n, x), (x, n))]
        pairs = list(dict.fromkeys(pairs))
        for t in robot:
            ms = [f"{role(s, t)}-{k}-from-{s}" for s, tt in pairs if tt == t for k in KINDS]
            lines += cp03.ratio_rows(cells, t, ms)
    lines += ["", "*Reference (Norris 03):*", ""]
    for s, t in REFERENCE:
        lines += cp03.ratio_rows(cells, t, [f"{role(s, t)}-{k}-from-{s}" for k in KINDS])
    return lines


def main(which):
    OUT.mkdir(parents=True, exist_ok=True)
    steps = [cp03.run("collect", [PYTHON, cp03.PREV / "collect.py", cp03.FLOWS / "Norris_03", OUT])]
    try:
        heads = headlines()
    except Exception as error:              # a report says what failed, and goes on
        heads = [f"(the headlines failed: {error!r})"]
    os.environ["NORRIS_RES3"] = "norris_03b"
    steps.append(cp03.run("paper outputs", [PYTHON, N03 / "paper_outputs.py", OUT / "paper"]))
    title = f"TIER {which} COMPLETE" if which != "partial" else "PARTIAL CHECKPOINT"
    text = [f"## {title} {datetime.datetime.now().isoformat(timespec='minutes')}", ""] + heads + ["", "Steps:", ""]
    for name, code, tail in steps:
        text.append(f"- {name}: " + ("done" if code == 0 else f"FAILED ({code}): " + " / ".join(tail)[-600:]))
    summary = OUT / "SUMMARY.md"
    old = summary.read_text() if summary.exists() else \
        "# SUMMARY of the run Norris_03b (PLAN-Norris-2026-12-18-CropSim)\n\n"
    summary.write_text(old.rstrip("\n") + "\n\n" + "\n".join(text) + "\n")
    print("\n".join(text))


if __name__ == "__main__":
    main(sys.argv[1])
