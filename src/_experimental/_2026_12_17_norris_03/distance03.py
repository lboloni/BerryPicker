"""distance03.py (PLAN-Norris-2026-12-17, section 7 step 4): the image distance D-A of distance.py over the
configurations of Norris_02 and Norris_03 together.

The R1 latents of each configuration come from the workspace that has them, Norris_02 first (a configuration
in both, such as ur5, is read once: R1 is not trained, its latents do not depend on the workspace or the
level). Only configurations on the original frames (no -segmented, -extended, ... suffix), as the maps of
Norris_02. The maps, heat maps, dendrograms and DA_<method>.csv are those of distance.run_a.

usage: python distance03.py <out>"""
import pathlib
import sys

import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
PREV = HERE.parent / "_2026_12_10_norris_runs"
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(PREV))
sys.path.insert(0, str(HERE.parent / "_2026_12_07_proprio_transfer"))
import bootstrap  # noqa: E402
import distance  # noqa: E402
from selfvp_flow import suffix_of  # noqa: E402

FLOWS = pathlib.Path("/mnt/vm_external_10TB/robi/berry_things/BerryPicker-Flows")
WORKSPACES = [FLOWS / "Norris_02", FLOWS / "Norris_03"]


PAPER = pathlib.Path.home() / "WORK/our_papers/paper-RAS2027-ProprioTransfer"
TABLES = [PAPER / "results/norris_02/all_results.csv", PAPER / "results/norris_03/all_results.csv"]


def latents(method):
    """the tables are the collected ones (Norris_02 committed, Norris_03 from step 1 of the checkpoint):
    collecting Norris_02 again over the sshfs mount takes long"""
    out = {}
    for workspace, path in zip(WORKSPACES, TABLES):
        if not path.exists():
            continue
        table = pd.read_csv(path, low_memory=False)
        configs = sorted(c for c in table["configuration"].unique() if not suffix_of(c) and c not in out)
        z, _ = distance.r1_latents(workspace, table, method, configs)
        out.update({c: v for c, v in z.items() if len(v) == 3})
    return out


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for method in bootstrap.R1:
        z = latents(method)
        d = distance.image_distance(z)
        d.to_csv(out / f"DA_{method}.csv")
        distance.plot_tree_and_heat(d, f"D-A {method}", out / f"DA_{method}")
        rows.append({"distance": f"D-A {method}", "points": len(d), "configurations": " ".join(d.index),
                     "stress": distance.plot_map(d, f"D-A {method}", out / f"DA_{method}_map.png")})
    pd.DataFrame(rows).to_csv(out / "distances.csv", index=False)
    print(pd.DataFrame(rows))


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]))
