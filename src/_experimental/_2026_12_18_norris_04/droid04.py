"""droid04.py (PLAN-Norris-2026-12-18-Weekend, section 4.8, DROID): droid_100 from the OXE bucket
(gs://gresearch/robotics/droid_100/1.0.0, read with the TFRecord reader of the paper, as rlds_import.py of Norris 03).

  download   the 31 shards to LOCAL (2.2 GB; kept)
  labs       the episodes grouped by lab (the folder after r2d2-data-full/ in episode_metadata/file_path):
             <out>/candidates/droid_labs.csv
  fit        the records carry no camera extrinsics, so each exterior view of each lab with at least MIN_EPISODES
             episodes is fitted to the Panda model with extension/fit_camera.py (its Fit and search, the masks from
             SAM 3.1 "robot arm" on the CPU, the aspect 16:9 of the recorded frames); the angle between the two
             viewing directions of a lab: <out>/candidates/droid_cameras.csv
  choose     the 3 labs whose angles are nearest to the 20th, 50th and 80th percentiles: droid_choice.yaml
  import <lab> <ext1|ext2>   the pack droid-<lab>-<ext>: every episode of the lab, every 2nd step (15 Hz to 7.5
             Hz, k = round(15 / 10) as rlds_import), frames at rest dropped (MIN_CHANGE), 180 x 320 squashed to
             256 x 256; labels j1..j7 (joint_position, rad), as franka-sim

usage: python droid04.py <download | labs | fit | choose | import <lab> <ext>>"""
import pathlib
import re
import sys

import numpy as np
import pandas as pd
import requests
import yaml

HERE = pathlib.Path(__file__).resolve().parent
PAPER = pathlib.Path.home() / "WORK/our_papers/paper-RAS2027-ProprioTransfer"
sys.path.insert(0, str(PAPER / "analysis" / "openx"))
sys.path.insert(0, str(HERE.parent / "_2026_12_17_norris_03"))
import oxe_io  # noqa: E402

LOCAL = pathlib.Path("/mnt/vm_external_10TB/robi/berry_things/ProprioTransfer-Explore/data/droid_100")   # the 10 TB disk: the home disk has 26 GB free
URL = "https://storage.googleapis.com/gresearch/robotics/droid_100/1.0.0"
OUT = PAPER / "results" / "runs" / "norris-04" / "candidates"
MIN_EPISODES, STEP, MIN_CHANGE = 10, 2, None
CAMERAS = {"ext1": "exterior_image_1_left", "ext2": "exterior_image_2_left"}


def shards():
    info = requests.get(f"{URL}/dataset_info.json", timeout=60).json()
    n = len(info["splits"][0]["shardLengths"])
    return [f"r2d2_faceblur-train.tfrecord-{i:05d}-of-{n:05d}" for i in range(n)]


def download():
    LOCAL.mkdir(exist_ok=True)
    for name in shards():
        path = LOCAL / name
        if path.exists():
            continue
        r = requests.get(f"{URL}/{name}", timeout=1800)
        r.raise_for_status()
        part = path.with_suffix(".partial")
        part.write_bytes(r.content)
        part.rename(path)
        print("downloaded", name, len(r.content), flush=True)


def episodes(only=None):
    """(shard, index in shard, example) of every episode, in order; only: a set of global indices"""
    k = 0
    for name in shards():
        buf = (LOCAL / name).read_bytes()
        for start, _, complete in oxe_io.records(buf):
            if only is None or k in only:
                example, _, _ = oxe_io.parse_example(buf, start)
                yield k, example
            k += 1


def text(v):
    v = v[1] if isinstance(v, tuple) else v
    v = v[0] if isinstance(v, (list, np.ndarray)) and len(v) else v
    return v.decode() if isinstance(v, bytes) else str(v)


def lab_of(file_path):
    m = re.search(r"r2d2-data(?:-full)?/([^/]+)/", file_path)
    return m.group(1) if m else "unknown"


def labs():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for k, ex in episodes():
        path = text(ex["episode_metadata/file_path"])
        rows.append(dict(episode=k, lab=lab_of(path), steps=len(ex["steps/observation/joint_position"][1]) // 7,
                         file_path=path))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "droid_labs.csv", index=False)
    print(t.groupby("lab").agg(episodes=("episode", "count"), steps=("steps", "sum")).sort_values("episodes",
                                                                                                    ascending=False))
    return t


if __name__ == "__main__":
    {"download": download, "labs": labs}[sys.argv[1]](*sys.argv[2:])
