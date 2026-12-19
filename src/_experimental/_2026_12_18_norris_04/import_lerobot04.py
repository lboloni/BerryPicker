"""import_lerobot04.py (PLAN-Norris-2026-12-18-Weekend, section 4.5): E3, `aloha-sim`, the simulated ALOHA of LeRobot
(lerobot/aloha_sim_insertion_human, MIT licence), camera `top`, imported as `aloha-high` was
(_2026_12_07_lerobot_import/to_demopack.py): every episode at 10 fps (every 5th frame), keeping only the frames where
some of the 14 joints moved >= 0.005 rad since the last kept frame, 256 x 256. The labels are the 7 joints of the
left arm, as `aloha-high` (the level run aloha_sim_L1 with the fields of aloha_left_L1, its limits from this pack).
Downloaded to ~/lerobot_import04, written there, then copied to the demopacks (through .partial).

so101-c<n> (section 4.8, step 4): the SO-101 community dataset chosen as so101-c<n> by so101_select.py
(<out>/candidates/so101_choice.yaml), imported as so101-side was: 10 fps, frames at rest dropped (some joint moved
>= 0.5 units since the last kept frame), 256 x 256, the six joints in LeRobot's normalized units as so101_L1 (the
level run so101_c<n>_L1, its limits from this pack). Every episode, at most MAX_EPISODES (evenly spaced), the number of
so101-side's episodes. The camera is the one so101_select.py chose, named by the last part of its key.

usage: python import_lerobot04.py aloha-sim | so101-c<n>"""
import pathlib
import shutil
import sys

import numpy as np

import yaml

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "_2026_12_07_lerobot_import"))
import pack_io  # noqa: E402

ri = pack_io.ri
LOCAL = pathlib.Path.home() / "lerobot_import04"          # the pack is built here (many small files)
DOWNLOADS = pathlib.Path("/mnt/vm_external_10TB/robi/berry_things/ProprioTransfer-Explore/data/lerobot")   # the download: the 10 TB disk (the home disk has 26 GB free)
SETS = {"aloha-sim": dict(repo="lerobot/aloha_sim_insertion_human", camera=("observation.images.top", "top"),
                          pack="aloha-sim-insertion-left", run="aloha_sim", like="aloha_left_L1", min_change=0.005)}
CHOICE = pathlib.Path.home() / "WORK/our_papers/paper-RAS2027-ProprioTransfer/results/runs/norris-04/candidates/so101_choice.yaml"
MAX_EPISODES = 50


def so101_set(config):
    """the SETS entry of so101-c<n> from the choice of so101_select.py"""
    c = yaml.safe_load(open(CHOICE))["chosen"][config]
    return dict(repo=c["repo"], camera=(c["camera"], c["camera"].split(".")[-1]), pack=config,
                run=config.replace("-", "_"), like="so101_L1", min_change=0.5, units="lerobot",
                header=f"# The SO-101 community dataset {c['repo']} (Hugging Face), chosen as {config} by so101_select.py\n"
                       f"# (D-A to so101-side {c['combined']:.3f}, section 4.8 of PLAN-Norris-2026-12-18-Weekend), imported by\n"
                       "# src/_experimental/_2026_12_18_norris_04/import_lerobot04.py with to_demopack.py. Joints in LeRobot's\n"
                       "# normalized units as stated by the screening (names *.pos); the zero points are the owner's calibration.\n",
                what="the six joints of an SO-101 of the community, in LeRobot's normalized units")


def spaced(n, cap=MAX_EPISODES):
    """every episode index if n <= cap, else cap evenly spaced ones"""
    return list(range(n)) if n <= cap else sorted({int(round(x)) for x in np.linspace(0, n - 1, cap)})


def make(config):
    from lerobot_dataset import LeRobotDataset, download
    from make_level_runs import level_run
    from to_demopack import convert
    from to_video import pack_to_video
    s = SETS[config] if config in SETS else so101_set(config)
    root = download(s["repo"], DOWNLOADS / s["repo"].split("/")[1], cameras=[s["camera"][0]])
    ds = LeRobotDataset(root)
    out = LOCAL / s["pack"]
    if out.exists():   # an earlier partial pack: kept as <pack>_bad_<n> (RULES-Norris: never delete)
        n = 1
        while out.with_name(f"{out.name}_bad_{n}").exists():
            n += 1
        out.rename(out.with_name(f"{out.name}_bad_{n}"))
    like = yaml.safe_load(open(ri.EXPRUNS / "robot_levels" / f"{s['like']}.yaml"))
    ids = sorted(ds.episodes["episode_index"].unique())   # some datasets list an episode in more than one row
    episodes = [ids[i] for i in spaced(len(ids))] if config not in SETS else list(range(len(ds.episodes)))
    units = s.get("units", "rad")
    summary = convert(ds, out, episodes, {s["camera"][0]: s["camera"][1]}, fps=10, size=pack_io.SIZE,
                      robot_exp="robot_levels", robot_run=f"{s['run']}_L1", units=units, min_change=s["min_change"])
    header = s.get("header") or (
        f"# The simulated ALOHA of LeRobot ({s['repo']}, MIT licence), {config}: E3 of PLAN-Norris-2026-12-18-Weekend\n"
        "# (section 4.5), imported by src/_experimental/_2026_12_18_norris_04/import_lerobot04.py with to_demopack.py.\n"
        "# Joints in radians, both arms; the labels are the 7 of the left arm, as aloha-high.\n")
    text = (out / f"{s['pack']}.yaml").read_text()
    (out / f"{s['pack']}.yaml").write_text(header + text)
    pack_to_video(out)
    r, comment = level_run(out, "joint-position", like["JOINTS"], units,
                           s.get("what", "the joints of the left arm of the simulated ALOHA (ViperX 300), in radians"),
                           s["pack"], "L1")
    comment.append("Generated by src/_experimental/_2026_12_18_norris_04/import_lerobot04.py with make_level_runs.level_run.")
    with open(ri.EXPRUNS / "robot_levels" / f"{s['run']}_L1.yaml", "w") as f:
        f.write("".join(f"# {line}\n" for line in comment))
        yaml.safe_dump(r, f, sort_keys=False)
    pack = ri.DEMOPACKS / s["pack"]
    copying = pack.with_name(pack.name + ".partial")
    if copying.exists():
        n = 1
        while pack.with_name(f"{pack.name}_bad_{n}").exists():
            n += 1
        copying.rename(pack.with_name(f"{pack.name}_bad_{n}"))
    shutil.copytree(out, copying)
    copying.rename(pack)
    return {"configuration": config, "pack": s["pack"], "summary": str(summary)[:200]}


def so101_fields(entry, info):
    """the registry row of a chosen SO-101 candidate: entry from so101_choice.yaml, info its info.json"""
    shape = info["features"][entry["camera"]]["shape"]
    return {"robot": "SO-101", "kinematics": "YPPPR", "lab": entry["repo"].split("/")[0], "sim_real": "real",
            "source_resolution": f"{shape[1]}x{shape[0]}",
            "provenance": f"Hugging Face {entry['repo']}, {entry['camera']} (import_lerobot04.py); joint zero points "
                          f"of the owner's calibration; D-A to so101-side {entry['combined']:.3f}"}


def register_so101(config):
    """register the imported pack so101-c<n> (A11, section 4.8)"""
    import json
    import register
    entry = yaml.safe_load(open(CHOICE))["chosen"][config]
    info = json.load(open(CHOICE.parents[4] / "build" / "norris_04" / "so101_info" /
                          f"{entry['repo'].replace('/', '__')}.json"))
    return register.register_new(config, "A11", config, entry["camera"].split(".")[-1],
                                 {"L1": ["robot_levels", f"{config.replace('-', '_')}_L1"]},
                                 so101_fields(entry, info), notes=f"imported, {config} ({entry['repo']})")


if __name__ == "__main__":
    if sys.argv[1] == "register":
        print(register_so101(sys.argv[2]))
        sys.exit()
    print(make(sys.argv[1]))
