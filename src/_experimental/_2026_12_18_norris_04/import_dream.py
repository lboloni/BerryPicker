"""import_dream.py (PLAN-Norris-2026-12-18-Weekend, sections 4.5 and 4.6): the DREAM Panda sets (NVlabs/DREAM,
data/DOWNLOAD.sh; downloaded to ProprioTransfer-Explore/data/dream) as packs.

- E3, `panda-synth-photo` (panda_synth_test_photo, the non-DR test set) and `panda-synth-dr` (panda_synth_test_dr):
  independent random poses, so every k-th frame (k = the number of frames // TARGET) in their order, cut into
  pseudo-demonstrations of 100 frames.
- E4, `panda-azure`, `panda-kinect`, `panda-orb` (panda-3cam_azure, panda-3cam_kinect360, panda-orb): sequences, cut
  as the `panda` pack was (src/demonstration/shuffle_blocks_demopack.py): blocks of 100 frames, 5 dropped at each end,
  every k-th block kept, k = round(frames / 5,000) (1, but 6 for panda-orb),
  dealt to 10 demonstrations by a shuffle with seed 0 (the block numbers per demonstration in the pack yaml).

The labels are the 7 joint angles of sim_state.joints (rad), j1..j7 as `franka-sim`; the frames are squashed to
256 x 256 as for `panda`.

usage: python import_dream.py <config>"""
import json
import pathlib
import sys

import cv2
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pack_io  # noqa: E402

si = pack_io.si
DREAM = pathlib.Path("/mnt/vm_external_10TB/robi/berry_things/ProprioTransfer-Explore/data/dream")
SETS = {"panda-synth-photo": ("synthetic/panda_synth_test_photo", "synthetic", "photo-realistic"),
        "panda-synth-dr": ("synthetic/panda_synth_test_dr", "synthetic", "domain-randomized"),
        "panda-azure": ("real/panda-3cam_azure", "real", "Azure Kinect"),
        "panda-kinect": ("real/panda-3cam_kinect360", "real", "Kinect 360"),
        "panda-orb": ("real/panda-orb", "real", "RealSense, ORB-SLAM camera poses")}
TARGET, PER_DEMO, BLOCK, GAP, DEMOS = 5000, 100, 100, 5, 10
JOINTS = [f"panda_joint{i}" for i in range(1, 8)]


def joints(json_path):
    j = {d["name"].split("/")[-1]: d["position"] for d in json.load(open(json_path))["sim_state"]["joints"]}
    return [j[n] for n in JOINTS]


def frame_files(folder):
    """the frame numbers with both an image and a json, in order (panda-orb: in its sub-sequences, in order); each
    folder is listed once (a check per file is slow on the network disk)"""
    import os
    out = []
    for root, dirs, names in os.walk(folder):
        dirs.sort()
        names = set(names)
        for n in sorted(names):
            if n.endswith(".json") and not n.startswith("_") and n.replace(".json", ".rgb.jpg") in names:
                out.append((pathlib.Path(root) / n, pathlib.Path(root) / n.replace(".json", ".rgb.jpg")))
    return out


def synthetic_demos(files):
    k = max(1, len(files) // TARGET)
    kept = files[::k][:TARGET]
    return [kept[i:i + PER_DEMO] for i in range(0, len(kept), PER_DEMO)], {"every_kth": k}


def sequence_demos(files, seed=0):
    blocks = [files[i + GAP:i + BLOCK - GAP] for i in range(0, len(files) - BLOCK + 1, BLOCK)]
    every = max(1, round(len(blocks) * (BLOCK - 2 * GAP) / TARGET))   # about TARGET frames (panda-orb: every 6th)
    blocks = blocks[::every]
    order = np.random.default_rng(seed).permutation(len(blocks))
    assignment = {d: sorted(int(b) for b in order[d::DEMOS]) for d in range(DEMOS)}
    return [sum((blocks[b] for b in assignment[d]), []) for d in range(DEMOS)], \
        {"block": BLOCK, "gap": GAP, "every_kth_block": every, "seed": seed, "assignment": assignment}


def make(config):
    folder, kind, camera = SETS[config]
    files = frame_files(DREAM / folder)
    demos, how = (synthetic_demos if kind == "synthetic" else sequence_demos)(files)
    pack_name = f"dream-{config.removeprefix('panda-')}"
    partial = si.local(pack_name)
    total = 0
    for n, demo in enumerate(demos):
        frames = [si.resize(cv2.cvtColor(cv2.imread(str(im)), cv2.COLOR_BGR2RGB)) for _, im in demo]
        qs = np.array([joints(js) for js, _ in demo])
        steps = [int(js.name.split(".")[0]) for js, _ in demo]
        total += si.write_demo(partial / f"episode_{n:03d}", frames, qs, None, None, steps,
                               {"source_files": [str(js.relative_to(DREAM / folder)) for js, _ in demo[:1]]})
        print(config, n, len(frames), flush=True)
    run = config.replace("-", "_")
    pack_io.finish(pack_name, run, partial,
                   {"dataset": f"DREAM {folder}", "camera": camera, "kind": kind, "frames_in_source": len(files),
                    "selection": how, "joints": JOINTS,
                    "licence": "NVIDIA Source Code License-NC (NVlabs/DREAM): non-commercial research use"},
                   total, 7, "the 7 joint angles of the DREAM Franka Panda (rad)",
                   f"# The Franka Panda of DREAM ({folder}), {config}: PLAN-Norris-2026-12-18-Weekend, "
                   f"{'E3 (4.5)' if kind == 'synthetic' else 'E4 (4.6)'}.\n",
                   "src/_experimental/_2026_12_18_norris_04/import_dream.py")
    return {"configuration": config, "pack": pack_name, "frames": total, "demos": len(demos)}


if __name__ == "__main__":
    print(make(sys.argv[1]))
