"""Step E6: panda_comparison.csv -> panda_comparison.md.

One row per method, variant and frames: the mean RMSE over the joints the row has (degrees),
the RMSE of each joint, the number of frames, frames (pack or dream) and the note. The
direct-flow rows (own, better R1, mean predictor) come first. Below the table, one line per
method with its `reproduced` value from methods/<method>/NOTES.md. No interpretation.
"""
import csv
import pathlib
import re

OUT = pathlib.Path("/home/robert/WORK/our_papers/paper-RAS2027-ProprioTransfer/results/explore_2026_12_14")
JOINTS = [f"panda_joint{i}" for i in range(1, 8)]

rows = list(csv.DictReader(open(OUT / "panda_comparison.csv")))
groups = {}
for r in rows:
    groups.setdefault((r["method"], r["variant"], r["frames"]), []).append(r)
DF = ["own (vgg19)", "better R1 (R1-vgg19)", "mean predictor"]   # the plan's order of the direct-flow rows
order = sorted(groups, key=lambda k: (k[0] != "direct-flow", k[0], DF.index(k[1]) if k[1] in DF else 0, k[2] != "pack"))
lines = ["# The Panda comparison (step E6)", "",
         "Written by `<bp>/src/_experimental/_2026_12_14_explore/compare_panda.py` from `panda_comparison.csv`. "
         "RMSE in degrees on the paper's 900 Panda test frames (`panda_frames.md`); "
         "the mean is over the joints of the row.", "",
         "| method | variant | frames | mean | " + " | ".join(f"j{i}" for i in range(1, 8)) + " | n frames | note |",
         "|---|---|---|---|" + "---|" * 7 + "---|---|"]
for k in order:
    g = {r["joint"]: r for r in groups[k]}
    vals = [float(g[j]["rmse_deg"]) for j in JOINTS if j in g]
    cells = [f"{float(g[j]['rmse_deg']):.2f}" if j in g else "–" for j in JOINTS]
    n = {r["n_frames"] for r in groups[k]}
    note = groups[k][0]["note"].replace("|", "/")
    lines.append(f"| {k[0]} | {k[1]} | {k[2]} | {sum(vals) / len(vals):.2f} | " + " | ".join(cells) +
                 f" | {'/'.join(sorted(n))} | {note} |")
lines += ["", "Reproduction of each method's published result (`methods/<method>/NOTES.md`, section 3):", ""]
for m in ["robopose", "holistic", "robopepp"]:
    text = (OUT / "methods" / m / "NOTES.md").read_text()
    rep = re.search(r"\*\*reproduced: ([^*]+)\*\*(.*)", text)
    lines.append(f"- {m}: reproduced: {rep.group(1).strip()}{rep.group(2).rstrip()}")
(OUT / "panda_comparison.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
