"""rlds_import.py (PLAN-Norris-2026-12-17, items 1.1-1.3, 1.5 and 1.10; X1.1-X1.3, X1.5 of PLAN-ImportingOXE.md):
imports the six OXE configurations from the RLDS originals in the public bucket gs://gresearch/robotics, with
the TFRecord reader of the paper (analysis/openx/oxe_io.py), without TensorFlow.

All six are read from RLDS, also the four that PLAN-ImportingOXE.md reads from their LeRobot copies (deviation
4 of the progress file): the survey inferred and checked the labels on the RLDS records, and one reader is
simpler than two.

For a dataset (SOURCES):
1. the episodes (X1.1): the train split in the order of the dataset; the first shard gives the mean number
   of frames an episode keeps; every n-th episode is taken, n such that the pack has about 5,000 frames
   (all episodes if the dataset has fewer); the list goes to episodes/<configuration>.yaml;
2. the shards of the chosen episodes (from shardLengths in dataset_info.json) are read whole into memory,
   one at a time, and parsed; nothing of them is stored;
3. each chosen episode becomes one demonstration episode_<index>: every k-th step (k = round(rate / 10),
   at least 1), then the frames at rest dropped (some joint moved by at least MIN_CHANGE radians since the
   last kept frame); the camera image resized to 256x256; the joints under joint-position (j1..jn, rad),
   the end-effector values under ee-pose where the dataset has them;
4. the pack is built on the local disk (LOCAL: the 10 TB disk is an sshfs mount, slow for many small
   files), stored as video (to_video.pack_to_video), with its yaml and a source block, then copied to the
   demopacks;
5. the level runs robot_levels/<run>_L1.yaml (and _L3.yaml with an end-effector slice), with
   make_level_runs.level_run.

usage: python rlds_import.py <configuration>"""
import datetime
import io
import json
import pathlib
import shutil
import sys

import cv2
import numpy as np
import requests
import yaml
from PIL import Image

HERE = pathlib.Path(__file__).resolve().parent
PAPER = pathlib.Path.home() / "WORK/our_papers/paper-RAS2027-ProprioTransfer"
sys.path.insert(0, str(PAPER / "analysis" / "openx"))
sys.path.insert(0, str(HERE.parent / "_2026_12_07_lerobot_import"))
sys.path.insert(0, str(HERE.parent / "_2026_12_07_proprio_transfer"))
import oxe_io  # noqa: E402

FLOWS = pathlib.Path("/mnt/vm_external_10TB/robi/berry_things/BerryPicker-Flows")
LOCAL = pathlib.Path.home() / "oxe_import"
DEMOPACKS = pathlib.Path("/mnt/vm_external_10TB/robi/berry_things/BerriPicker_Demopacks/ProprioTransfer")
EXPRUNS = HERE.parents[2] / "data" / "expruns"
N_FRAMES, SIZE, FPS, MIN_CHANGE = 5000, 256, 10, 0.01

# configuration: dataset, version, camera key, rate (Hz, registry of the survey), joints (key, start, end),
# end-effector (key, start, end, names, units) or None, robot, pack name, level run name
SOURCES = {
    "ur5-asu": dict(dataset="asu_table_top_converted_externally_to_rlds", camera="image", hz=12.5,
                    joints=("state", 0, 6), ee=None, robot="UR5", pack="oxe-asu-table-top", run="ur5_asu"),
    "franka-toto": dict(dataset="toto", camera="image", hz=30, joints=("state", 0, 7), ee=None,
                        robot="Franka Panda", pack="oxe-toto", run="franka_toto"),
    "xarm7-ucsd": dict(dataset="ucsd_kitchen_dataset_converted_externally_to_rlds", camera="image", hz=2,
                       joints=("state", 0, 7), ee=None, robot="xArm 7", pack="oxe-ucsd-kitchen", run="xarm7_ucsd"),
    "cobotta-lsmo": dict(dataset="tokyo_u_lsmo_converted_externally_to_rlds", camera="image", hz=10,
                         joints=("state", 6, 12), ee=("state", 0, 6, ["x", "y", "z", "rx", "ry", "rz"],
                                                      ["m"] * 3 + ["rad"] * 3),
                         robot="Denso Cobotta", pack="oxe-tokyo-u-lsmo", run="cobotta_lsmo"),
    "iiwa-stanford": dict(dataset="stanford_kuka_multimodal_dataset_converted_externally_to_rlds", camera="image",
                          hz=20, joints=("joint_pos", 0, 7),
                          ee=(("ee_position", "ee_orientation"), 0, 7, ["x", "y", "z", "q0", "q1", "q2", "q3"],
                              ["m"] * 3 + [""] * 4),
                          robot="Kuka iiwa", pack="oxe-stanford-kuka", run="iiwa_stanford"),
    "franka-taco": dict(dataset="taco_play", camera="rgb_static", hz=15, joints=("robot_obs", 7, 14),
                        ee=("robot_obs", 0, 6, ["x", "y", "z", "rx", "ry", "rz"], ["m"] * 3 + ["rad"] * 3),
                        robot="Franka Panda", pack="oxe-taco-play", run="franka_taco"),
}
VERSION = "0.1.0"


def url(dataset, name):
    return f"{oxe_io.BUCKET}/{dataset}/{VERSION}/{name}"


def info(dataset):
    return oxe_io.get_json(url(dataset, "dataset_info.json"))


def shard_index(d, split="train"):
    """[(shard name, first global episode, number of episodes)] of a split"""
    names, s = oxe_io.shard_names(d, split)
    out, first = [], 0
    for name, n in zip(names, s["shardLengths"]):
        out.append((name, first, int(n)))
        first += int(n)
    return out


_last = {}


def download(dataset, name):
    """the bytes of a whole shard (the last one is kept, for the first shard read twice)"""
    if _last.get("name") != (dataset, name):
        r = requests.get(url(dataset, name), timeout=900)
        r.raise_for_status()
        _last.update(name=(dataset, name), data=r.content)
    return _last["data"]


def episodes_of(buf):
    """the parsed episodes of a whole shard, in order"""
    out = []
    for start, length, complete in oxe_io.records(buf):
        assert complete, "a whole shard has only complete records"
        example, _, _ = oxe_io.parse_example(buf, start)
        out.append(example)
    return out


def values(example, key, n_steps):
    """a float tensor of the steps, [n_steps, dim]; key may be a tuple of keys, concatenated"""
    keys = key if isinstance(key, tuple) else (key,)
    parts = [np.asarray(example[f"steps/observation/{k}"][1], dtype=np.float64).reshape(n_steps, -1) for k in keys]
    return np.concatenate(parts, axis=1)


def kept_steps(joints, step):
    """every step-th step, then the frames at rest dropped (MIN_CHANGE, as min_change of to_demopack)"""
    index = list(range(0, len(joints), step))
    kept = [index[0]]
    for i in index[1:]:
        if np.abs(joints[i] - joints[kept[-1]]).max() >= MIN_CHANGE:
            kept.append(i)
    return kept


def episode_arrays(example, src):
    images = example[f"steps/observation/{src['camera']}"][1]
    n = len(images)
    key, a, b = src["joints"]
    joints = values(example, key, n)[:, a:b]
    ee = None
    if src["ee"]:
        ekey, ea, eb, _, _ = src["ee"]
        ee = values(example, ekey, n)[:, ea:eb]
    return images, joints, ee


def step_of(src):
    return max(1, round(src["hz"] / FPS))


def choose(config, src, index):
    """X1.1: every n-th episode of the train split, for about N_FRAMES frames"""
    first = episodes_of(download(src["dataset"], index[0][0]))
    kept = [len(kept_steps(episode_arrays(e, src)[1], step_of(src))) for e in first]
    total = sum(n for _, _, n in index)
    mean = float(np.mean(kept))
    every = max(1, round(total * mean / N_FRAMES))
    chosen = list(range(0, total, every))
    record = {"configuration": config, "dataset": src["dataset"], "version": VERSION, "split": "train",
              "episodes_in_split": total, "mean_frames_per_episode": round(mean, 1), "every": every,
              "episodes": chosen, "chosen": datetime.date.today().isoformat()}
    path = HERE / "episodes" / f"{config}.yaml"
    path.parent.mkdir(exist_ok=True)
    yaml.safe_dump(record, open(path, "w"), sort_keys=False)
    return chosen


def write_demo(demo, images, joints, ee, src, kept, episode):
    demo.mkdir()
    names = [f"j{i + 1}" for i in range(joints.shape[1])]
    actions = []
    for out, i in enumerate(kept):
        entry = {"joint-position": {n: float(v) for n, v in zip(names, joints[i])}}
        if ee is not None:
            entry["ee-pose"] = {n: float(v) for n, v in zip(src["ee"][3], ee[i])}
        entry["rlds-step"] = int(i)
        actions.append(entry)
        rgb = np.asarray(Image.open(io.BytesIO(images[i])).convert("RGB"))
        small = cv2.resize(rgb, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(demo / f"{out:05d}_image.jpg"), cv2.cvtColor(small, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 95])
    yaml.safe_dump(actions, open(demo / "_action.yaml", "w"), sort_keys=False)
    yaml.safe_dump([{"comment": "", "labels": [], "reward": 0.0}] * len(actions), open(demo / "_annotation.yaml", "w"))
    yaml.safe_dump({"cameras": ["image"], "maxsteps": len(actions), "stored_as_images": True,
                    "stored_as_video": False, "rlds_episode": int(episode)}, open(demo / "_metadata.yaml", "w"),
                   sort_keys=False)
    return len(actions)


def import_pack(config):
    from to_video import pack_to_video
    src = SOURCES[config]
    d = info(src["dataset"])
    index = shard_index(d)
    chosen = choose(config, src, index)
    pack = DEMOPACKS / src["pack"]
    partial = LOCAL / src["pack"]
    if partial.exists():
        shutil.rmtree(partial)
    partial.mkdir(parents=True)
    frames = 0
    wanted = set(chosen)
    for name, first, n in index:
        mine = [e for e in range(first, first + n) if e in wanted]
        if not mine:
            continue
        for offset, example in enumerate(episodes_of(download(src["dataset"], name))):
            episode = first + offset
            if episode not in wanted:
                continue
            images, joints, ee = episode_arrays(example, src)
            kept = kept_steps(joints, step_of(src))
            frames += write_demo(partial / f"episode_{episode:05d}", images, joints, ee, src, kept, episode)
        print(f"{config}: {name}: {frames} frames so far", flush=True)
    description = {"name": src["pack"], "robot_exp": "robot_levels", "robot_run": f"{src['run']}_L1",
                   "cameras": {"image": {"fps": src["hz"] / step_of(src), "width": SIZE, "height": SIZE}},
                   "source": {"oxe_dataset": src["dataset"], "version": VERSION, "split": "train",
                              "bucket": f"gs://gresearch/robotics/{src['dataset']}/{VERSION}",
                              "robot": src["robot"], "camera_key": src["camera"],
                              "joints": f"steps/observation/{src['joints'][0]}[{src['joints'][1]}:{src['joints'][2]}]",
                              "joint_units": "rad",
                              "ee": None if not src["ee"] else
                              f"steps/observation/{src['ee'][0]}[{src['ee'][1]}:{src['ee'][2]}] as {src['ee'][3]}",
                              "rate_hz": src["hz"], "every_kth_step": step_of(src), "min_change_rad": MIN_CHANGE,
                              "episodes": chosen, "frames": frames, "imported": datetime.date.today().isoformat(),
                              "made_by": "src/_experimental/_2026_12_17_norris_03/rlds_import.py"}}
    with open(partial / f"{src['pack']}.yaml", "w") as f:
        f.write(f"# {src['robot']} of the OXE dataset {src['dataset']} {VERSION} (RLDS), imported for "
                f"PLAN-Norris-2026-12-17.\n")
        yaml.safe_dump(description, f, sort_keys=False)
    pack_to_video(partial)
    level_runs(config, src, partial)
    copying = pack.with_name(pack.name + ".partial")
    if copying.exists():
        shutil.rmtree(copying)
    shutil.copytree(partial, copying)
    if pack.exists():
        shutil.rmtree(pack)
    copying.rename(pack)
    shutil.rmtree(partial)
    return {"configuration": config, "pack": src["pack"], "demos": len(chosen), "frames": frames}


def level_runs(config, src, pack):
    """X1.5: the level runs of the pack (L1 the joints; L3 the end effector where the dataset has it)"""
    from make_level_runs import level_run
    n = src["joints"][2] - src["joints"][1]
    runs = [(f"{src['run']}_L1", "L1", "joint-position", [f"j{i + 1}" for i in range(n)], "rad",
             f"the joint angles of the {src['robot']} (rad), RLDS {src['joints'][0]}")]
    if src["ee"]:
        runs.append((f"{src['run']}_L3", "L3", "ee-pose", src["ee"][3], dict(zip(src["ee"][3], src["ee"][4])),
                     f"the recorded end-effector pose of the {src['robot']}"))
    for name, level, key, fields, units, description in runs:
        run, comment = level_run(pack, key, fields, units, description, src["pack"], level)
        comment[-1 if not comment[-1].startswith("Left out") else -2] = \
            "Generated by src/_experimental/_2026_12_17_norris_03/rlds_import.py with make_level_runs.level_run."
        with open(EXPRUNS / "robot_levels" / f"{name}.yaml", "w") as f:
            f.write("".join(f"# {line}\n" for line in comment))
            yaml.safe_dump(run, f, sort_keys=False)


if __name__ == "__main__":
    print(json.dumps(import_pack(sys.argv[1])))
