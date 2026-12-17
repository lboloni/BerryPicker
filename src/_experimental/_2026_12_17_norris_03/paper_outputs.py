"""paper_outputs.py (PLAN-Norris-2026-12-17, section 7 step 3): the paper's tables and figures from Norris_02 and
Norris_03 together, into a staging folder, never into the paper's src/.

Runs the analysis scripts of the paper repository with NORRIS_STAGE=<folder> (see analysis/evaluation.py), in the
order of results/norris_02/six_arms/README.md, without those that concern only the segmented images
(h3_segmentation.py, transfer_map_segmented.py) and the check of the paper's revision (check_revision.py).
A script that fails is reported with the end of its output; the next one still runs. Writes <folder>/README.md
with the files and the state of each script.

usage: python paper_outputs.py <folder>"""
import datetime
import os
import pathlib
import subprocess
import sys

PAPER = pathlib.Path.home() / "WORK/our_papers/paper-RAS2027-ProprioTransfer"
SCRIPTS = ["transfer_distance.py", "h1_ordering.py", "kinematic_similarity.py", "fig_robot_datasets.py"]


def main(folder):
    folder.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, NORRIS_STAGE=str(folder), MPLBACKEND="Agg")
    states = []
    for script in SCRIPTS:
        p = subprocess.run([sys.executable, str(PAPER / "analysis" / script)], cwd=PAPER, env=env,
                           capture_output=True, text=True)
        tail = (p.stdout + p.stderr).strip().splitlines()[-6:]
        states.append((script, p.returncode, tail))
        print(script, p.returncode, flush=True)
    files = sorted(str(f.relative_to(folder)) for f in folder.rglob("*") if f.is_file() and f.name != "README.md")
    lines = ["# The paper's tables and figures with Norris 03 (staging)", "",
             f"Written by `paper_outputs.py` (PLAN-Norris-2026-12-17, section 7) at "
             f"{datetime.datetime.now().isoformat(timespec='minutes')}. Nothing here is in the paper yet: the "
             "authors decide how the paper changes. `tables/` and `img/` mirror `src/tables/` and `src/img/`.", "",
             "## The scripts", ""]
    for script, code, tail in states:
        lines.append(f"- `analysis/{script}`: " + ("done" if code == 0 else "FAILED: " + " / ".join(tail)[-500:]))
    lines += ["", "## The files", ""] + [f"- `{f}`" for f in files]
    (folder / "README.md").write_text("\n".join(lines) + "\n")
    sys.exit(0 if all(code == 0 for _, code, _ in states) else 1)


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]))
