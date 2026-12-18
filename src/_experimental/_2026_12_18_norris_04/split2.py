"""split2.py (PLAN-Norris-2026-12-18-Weekend, section 4.7): the second split of E0.

The flow splits a pack by the sorted names of its demonstrations (group_chooser_sp_vp_standard: sp_training the
first 40 %, vp_training the next 40 %, vp_testing the last 20 %). The second split is therefore a pack of links,
<pack>-split2: one link per demonstration of the parent pack, named split2_<position> so that the sorted order
gives the new groups. No frame is copied or changed.

The rule of 4.7: every demonstration moves to the next group (sp_training -> vp_training -> vp_testing ->
sp_training) where the group sizes allow it. vp_training (40 %) does not fit into vp_testing (20 %), so:
- the old sp_training becomes the new vp_training (all of it);
- the new vp_testing is drawn from the old vp_training with seed 1;
- the new sp_training is the old vp_testing and the rest of the old vp_training.
The groups keep their sizes, and the new test demonstrations are all different from the old ones. The mapping goes
into the pack yaml.

usage: python split2.py <config>"""
import os
import pathlib
import sys

import numpy as np
import yaml

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from transform_pack import PACKS, config  # noqa: E402

CONFIGS = ["al5d-real", "panda", "so101-side", "ur5-asu", "ur5", "franka-toto", "franka-taco", "al5d-sim2-close"]


def new_order(names):
    names = sorted(names)
    n = len(names)
    sep1, sep2 = int(n * 0.4), int(n * 0.8)
    old_sp, old_vp, old_test = names[:sep1], names[sep1:sep2], names[sep2:]
    rng = np.random.default_rng(1)
    test = sorted(rng.choice(old_vp, size=len(old_test), replace=False).tolist())
    sp = old_test + [d for d in old_vp if d not in test]
    return sp + old_sp + test


def make(cfg, packs=PACKS):
    source = packs / pathlib.Path(config(cfg)["pack"]).name
    name = source.name + "-split2"
    out = packs / name
    if out.exists():
        return out
    partial = packs / (name + ".partial")
    partial.mkdir()
    order = new_order([d.name for d in source.iterdir() if d.is_dir()])
    mapping = {}
    for i, demo in enumerate(order):
        link = f"split2_{i:05d}"
        os.symlink(source / demo, partial / link, target_is_directory=True)
        mapping[link] = demo
    src_yaml = yaml.safe_load(open(source / f"{source.name}.yaml"))
    pack = {"name": name, "robot_exp": src_yaml.get("robot_exp"), "robot_run": src_yaml.get("robot_run"),
            "cameras": src_yaml.get("cameras"), "parent": {"configuration": cfg, "pack": source.name},
            "split2": {"rule": "PLAN-Norris-2026-12-18-Weekend 4.7; split2.py", "seed": 1, "links": mapping}}
    with open(partial / f"{name}.yaml", "w") as f:
        f.write(f"# E0 of PLAN-Norris-2026-12-18-Weekend (section 4.7): the second split of {cfg}; links to the\n"
                f"# demonstrations of {source.name}, ordered for the new groups. Made by split2.py.\n")
        yaml.safe_dump(pack, f, sort_keys=False)
    partial.rename(out)
    return out


if __name__ == "__main__":
    print(make(sys.argv[1]))
