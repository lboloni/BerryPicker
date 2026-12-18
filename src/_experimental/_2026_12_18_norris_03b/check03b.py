"""check03b.py (PLAN-Norris-2026-12-18-CropSim, tasks A-C): the label check of Norris 03 (check_fk.py) for
ur5-cropped, franka-sim and ur5-sim, written to results/norris_03b/datasets/fk_check.csv.

usage: python check03b.py <configuration> ..."""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "_2026_12_17_norris_03"))
import check_fk  # noqa: E402

check_fk.OUT = check_fk.OUT.parents[1] / "norris_03b" / "datasets"
check_fk.CHECKS.update({
    "ur5-cropped": ("universal_robots_ur5e/ur5e.xml", "wrist_3_link", "oxe-asu-table-top-cropped", "joint-position",
                    None, 6),
    "franka-sim": ("franka_emika_panda/panda.xml", "hand", "calvin-debug", "joint-position", ("ee-pose", ["x", "y", "z"]), 3),
    "ur5-sim": ("universal_robots_ur5e/ur5e.xml", "wrist_3_link", "rmb-mujoco-ur5e", "joint-position",
                ("ee-pose", ["x", "y", "z"]), 6),
})

if __name__ == "__main__":
    check_fk.OUT.mkdir(parents=True, exist_ok=True)
    rows = [check_fk.check(c)[0] for c in sys.argv[1:]]
    check_fk.write(rows)
    for r in rows:
        print(r)
