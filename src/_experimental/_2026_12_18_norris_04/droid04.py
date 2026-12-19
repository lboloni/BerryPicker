"""droid04.py (PLAN-Norris-2026-12-18-Weekend, section 4.8, DROID): droid_100 from the OXE bucket
(gs://gresearch/robotics/droid_100/1.0.0, read with the TFRecord reader of the paper, as rlds_import.py of Norris 03).

  download   the 31 shards to LOCAL (2.2 GB; kept)
  labs       the episodes grouped by lab (the folder after r2d2-data-full/ in episode_metadata/file_path):
             <out>/candidates/droid_labs.csv
  fit        the records carry no camera extrinsics, so the two exterior views of every episode of the labs with
             at least MIN_EPISODES episodes are fitted to the Panda model with extension/fit_camera.py (its Fit,
             its random search and Nelder-Mead; the masks from SAM 3.1 "robot arm" on the CPU; the aspect 16:9 of
             the recorded frames). Per episode, not per lab: the DROID exterior cameras are moved from scene to
             scene. FIT_FRAMES frames spread over the episode, every 3rd held out. The angle of an episode is the
             angle between the viewing directions of its two fitted cameras; the angle of a lab is the median over
             its episodes (robust to a failed fit). <out>/candidates/droid_cameras.csv (one row per episode and
             view) and droid_angles.csv (per episode). A process per episode, WORKERS at a time, rendering on EGL.
  choose     the 3 labs whose angles are nearest to the 20th, 50th and 80th percentiles (each once); with fewer
             than 3 labs of at least MIN_EPISODES episodes, those labs; the lab nearest to the median angle is the
             one of pass A (A11): droid_choice.yaml
  import <lab> <ext1|ext2>   the pack droid-<lab>-<ext> (lab in lower case): every episode of the lab, every 2nd
             step (15 Hz to 7.5 Hz, k = round(15 / 10) as rlds_import), frames at rest dropped (rlds_import.MIN_CHANGE,
             0.01 rad), 180 x 320 squashed to 256 x 256 (rlds_import.write_demo); labels j1..j7 (joint_position,
             rad), as franka-toto; the end with pack_io.finish (yaml, video, level run droid_<lab>_<ext>_L1, copy)

usage: python droid04.py <download | labs | index | fit | fit-one <episode> --gpu N | choose | import <lab> <ext>>"""
import os
import pathlib
import re
import subprocess
import sys

if "--gpu" in sys.argv:
    os.environ["MUJOCO_EGL_DEVICE_ID"] = sys.argv[sys.argv.index("--gpu") + 1]
    del sys.argv[sys.argv.index("--gpu"):sys.argv.index("--gpu") + 2]
os.environ.setdefault("MUJOCO_GL", "egl")
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "8")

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
MIN_EPISODES, HZ = 10, 15
CAMERAS = {"ext1": "exterior_image_1_left", "ext2": "exterior_image_2_left"}
FITS = LOCAL / "fits"
FIT_FRAMES, ASPECT, N_RANDOM, WORKERS = 12, 16 / 9, 2000, 3
PERCENTILES = [20, 50, 80]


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


def index():
    """LOCAL/index.csv: the shard and the byte offset of every episode, so that one episode is read from its shard"""
    rows, k = [], 0
    for name in shards():
        buf = (LOCAL / name).read_bytes()
        for start, _, _ in oxe_io.records(buf):
            rows.append(dict(episode=k, shard=name, start=start))
            k += 1
    pd.DataFrame(rows).to_csv(LOCAL / "index.csv", index=False)
    print(f"index: {k} episodes")


def episode(k):
    row = pd.read_csv(LOCAL / "index.csv").set_index("episode").loc[k]
    example, _, _ = oxe_io.parse_example((LOCAL / row["shard"]).read_bytes(), int(row["start"]))
    return example


def spread(n, count=FIT_FRAMES):
    """count step indices spread evenly over n steps"""
    return sorted({int(round(x)) for x in np.linspace(0, n - 1, count)})


def held_out(indices):
    """(train, held): every 3rd of the indices held out"""
    return [i for j, i in enumerate(indices) if j % 3 != 2], [i for j, i in enumerate(indices) if j % 3 == 2]


def view_direction(camera):
    """the unit vector from the look-at point to the camera (Robot.set_camera: azimuth, elevation in degrees)"""
    a, e = np.radians(camera[3]), np.radians(camera[4])
    return np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])


def angle(camera_1, camera_2):
    """the angle in degrees between the viewing directions of two fitted cameras"""
    c = float(np.clip(view_direction(camera_1) @ view_direction(camera_2), -1, 1))
    return float(np.degrees(np.arccos(c)))


def fit_view(fc, data_train, data_held, seed=0):
    """the search of fit_camera.fit on given (label, mask) pairs: random search at 64 px, Nelder-Mead from the 4 best
    at 96 px, the IoU of the held-out frames at 128 px; the aspect fixed"""
    from scipy.optimize import minimize
    coarse = fc.Fit("panda", data_train, 64)
    center, scale = coarse.robot.center([coarse.robot.angles(lab) for lab, _ in data_train])
    scale = max(scale, 0.3)
    rng = np.random.default_rng(seed)
    cands = sorted(((coarse.iou(p, ASPECT), k, p) for k in range(N_RANDOM)
                    for p in [fc.sample(rng, center, scale, coarse.nj, coarse.cal, coarse.lim)]),
                   key=lambda c: -c[0])
    fine = fc.Fit("panda", data_train, 96)
    best = None
    for _, _, p in cands[:4]:
        res = minimize(lambda x: -fine.iou(x, ASPECT), p, method="Nelder-Mead",
                       options={"maxfev": 600, "xatol": 1e-3, "fatol": 1e-4, "adaptive": True})
        if best is None or -res.fun > best[0]:
            best = (-res.fun, res.x)
    held = fc.Fit("panda", data_held, 128)
    return {"camera": [float(x) for x in best[1][:8]], "train_iou": float(best[0]),
            "heldout_iou": float(held.iou(best[1], ASPECT))}


def fit_one(k):
    """the two exterior views of episode k: FITS/<k>.yaml"""
    import io
    import time
    from PIL import Image
    sys.path.insert(0, str(HERE.parents[2] / "robot_segmentation" / "extension"))
    sys.path.insert(0, str(HERE.parents[1]))
    sys.path.insert(0, str(HERE.parent))
    sys.path.insert(0, str(HERE.parent / "_2026_12_07_proprio_transfer"))
    import fit_camera as fc
    from _2026_11_robot_segmentation.teachers import SAM3DirectSegmenter
    from segmentation_study import sam3_checkpoint
    k = int(k)
    out = FITS / f"{k}.yaml"
    if out.exists():
        print(k, "done before")
        return
    t0 = time.time()
    ex = episode(k)
    joints = np.asarray(ex["steps/observation/joint_position"][1], float).reshape(-1, 7)
    sam = SAM3DirectSegmenter(sam3_checkpoint(), prompt="robot arm", conf=0.25, imgsz=644, device="cpu")
    result = {"episode": k, "lab": lab_of(text(ex["episode_metadata/file_path"])), "steps": len(joints)}
    for view, key in CAMERAS.items():
        images = ex[f"steps/observation/{key}"][1]
        pairs = {}
        for i in spread(len(joints)):
            rgb = np.asarray(Image.open(io.BytesIO(images[i])).convert("RGB"))
            mask = np.asarray(sam.segment(rgb)) > 0
            if mask.any():
                pairs[i] = ({f"panda_joint{j + 1}": joints[i, j] for j in range(7)}, mask)
        train, held = held_out(sorted(pairs))
        result[view] = {"frames_with_a_robot": len(pairs), "of": len(spread(len(joints)))}
        if len(train) >= 4 and held:
            result[view].update(fit_view(fc, [pairs[i] for i in train], [pairs[i] for i in held]))
    if "camera" in result["ext1"] and "camera" in result["ext2"]:
        result["angle"] = angle(result["ext1"]["camera"], result["ext2"]["camera"])
    result["seconds"] = round(time.time() - t0)
    FITS.mkdir(exist_ok=True)
    yaml.safe_dump(result, open(out, "w"), sort_keys=False)
    print(k, result.get("angle"), result["seconds"], "s", flush=True)


def free_gpus():
    """the GPUs by the memory in use, least first (EGL needs a few hundred MiB)"""
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return [i for _, i in sorted((int(m), i) for i, m in (line.split(", ") for line in out.strip().splitlines()))]


def fit():
    """fit-one for every episode of the labs with at least MIN_EPISODES episodes, WORKERS processes at a time;
    then droid_cameras.csv and droid_angles.csv"""
    from concurrent.futures import ThreadPoolExecutor
    t = pd.read_csv(OUT / "droid_labs.csv")
    counts = t.groupby("lab")["episode"].count()
    eps = t[t["lab"].isin(counts[counts >= MIN_EPISODES].index)]["episode"].tolist()
    gpus = free_gpus()

    def one(job):
        n, k = job
        p = subprocess.run([sys.executable, __file__, "fit-one", str(k), "--gpu", gpus[n % WORKERS]],
                           capture_output=True, text=True)
        if p.returncode:
            print(k, "FAILED", p.stderr[-1500:], flush=True)
        else:
            print(p.stdout.strip().splitlines()[-1], flush=True)

    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(one, enumerate(eps)))
    tables()


def tables():
    rows, angles = [], []
    for path in sorted(FITS.glob("*.yaml"), key=lambda p: int(p.stem)):
        r = yaml.safe_load(open(path))
        for view in CAMERAS:
            rows.append(dict(episode=r["episode"], lab=r["lab"], view=view, **{k: v for k, v in r[view].items()
                                                                                if k != "camera"},
                             camera=" ".join(f"{x:.4f}" for x in r[view].get("camera", []))))
        angles.append(dict(episode=r["episode"], lab=r["lab"], angle=r.get("angle")))
    pd.DataFrame(rows).to_csv(OUT / "droid_cameras.csv", index=False)
    pd.DataFrame(angles).to_csv(OUT / "droid_angles.csv", index=False)


def choose_labs(lab_angles, percentiles=PERCENTILES):
    """lab_angles: Series lab -> angle. The labs nearest to the percentiles (each once; all of them if there are
    no more labs than percentiles), and the lab nearest to the median (pass A)"""
    median = (lab_angles - lab_angles.median()).abs().idxmin()
    if len(lab_angles) <= len(percentiles):
        return sorted(lab_angles.index, key=lambda n: lab_angles[n]), median
    chosen, left = [], lab_angles.copy()
    for q in percentiles:
        name = (left - np.percentile(lab_angles.values, q)).abs().idxmin()
        chosen.append(name)
        left = left.drop(name)
    return sorted(chosen, key=lambda n: lab_angles[n]), median


def choose():
    a = pd.read_csv(OUT / "droid_angles.csv").dropna(subset=["angle"])
    t = pd.read_csv(OUT / "droid_labs.csv")
    counts = t.groupby("lab")["episode"].count()
    lab_angles = a.groupby("lab")["angle"].median()
    lab_angles = lab_angles[[lab for lab in lab_angles.index if counts[lab] >= MIN_EPISODES]]
    chosen, median = choose_labs(lab_angles)
    choice = {"labs_with_enough_episodes": {lab: int(counts[lab]) for lab in lab_angles.index},
              "lab_angles": {lab: round(float(v), 2) for lab, v in lab_angles.items()},
              "episodes_fitted": {lab: int((a["lab"] == lab).sum()) for lab in lab_angles.index},
              "chosen": chosen, "pass_a": median,
              "packs": [f"droid-{lab.lower()}-{view}" for lab in chosen for view in CAMERAS]}
    if len(counts[counts >= MIN_EPISODES]) < 3:
        choice["note"] = f"fewer than 3 labs with at least {MIN_EPISODES} episodes: all of them are taken"
    yaml.safe_dump(choice, open(OUT / "droid_choice.yaml", "w"), sort_keys=False)
    print(yaml.safe_dump(choice, sort_keys=False))


def import_lab(lab, ext):
    import pack_io
    ri = pack_io.ri
    t = pd.read_csv(OUT / "droid_labs.csv")
    eps = t[t["lab"] == lab]["episode"].tolist()
    name, run = f"droid-{lab.lower()}-{ext}", f"droid_{lab.lower()}_{ext}"
    src = dict(camera=CAMERAS[ext], joints=("joint_position", 0, 7), ee=None, hz=HZ)
    partial = pathlib.Path.home() / "oxe_import" / name
    if partial.exists():
        n_bad = 1
        while partial.with_name(f"{name}_bad_{n_bad}").exists():
            n_bad += 1
        partial.rename(partial.with_name(f"{name}_bad_{n_bad}"))
    partial.mkdir(parents=True)
    frames = 0
    for k in eps:
        images, joints, _ = ri.episode_arrays(episode(k), src)
        frames += ri.write_demo(partial / f"episode_{k:05d}", images, joints, None, src,
                                ri.kept_steps(joints, ri.step_of(src)), k)
    source = {"oxe_dataset": "droid_100", "version": "1.0.0", "bucket": "gs://gresearch/robotics/droid_100/1.0.0",
              "lab": lab, "camera_key": CAMERAS[ext], "joints": "steps/observation/joint_position[0:7]",
              "joint_units": "rad", "rate_hz": HZ, "every_kth_step": ri.step_of(src), "min_change_rad": ri.MIN_CHANGE,
              "episodes": eps}
    header = (f"# The Franka Panda of DROID (droid_100 of the OXE bucket), lab {lab}, exterior camera {ext}: section 4.8 of\n"
              "# PLAN-Norris-2026-12-18-Weekend, imported by src/_experimental/_2026_12_18_norris_04/droid04.py.\n")
    pack_io.finish(name, run, partial, source, frames, 7, f"the joint angles of the Franka Panda of DROID, lab {lab} (rad)",
                   header, "src/_experimental/_2026_12_18_norris_04/droid04.py", fps=HZ / ri.step_of(src))
    print({"configuration": name, "pack": name, "frames": frames, "demos": len(eps)})
    return name, run, frames


def droid_fields(lab, ext):
    """the registry row of the pack of lab and exterior camera ext; source resolution as read from droid_100 (320x180)"""
    return {"robot": "Franka Panda", "kinematics": "YPRPRPR", "lab": f"DROID {lab}", "sim_real": "real",
            "source_resolution": "320x180",
            "provenance": f"droid_100 (OXE bucket), lab {lab}, {CAMERAS[ext]} (droid04.py); "
                          f"pack yaml ProprioTransfer/droid-{lab.lower()}-{ext}"}


def register_lab(lab, ext):
    """register the imported pack of lab and ext (A11, section 4.8)"""
    import register
    name = f"droid-{lab.lower()}-{ext}"
    return register.register_new(name, "A11", name, "image", {"L1": ["robot_levels", f"droid_{lab.lower()}_{ext}_L1"]},
                                 droid_fields(lab, ext), notes=f"imported, DROID {lab} {ext}")


if __name__ == "__main__":
    if sys.argv[1] in ("import", "register"):
        {"import": import_lab, "register": register_lab}[sys.argv[1]](*sys.argv[2:4])
        sys.exit()
    {"download": download, "labs": labs, "index": index, "fit": fit, "fit-one": fit_one, "choose": choose,
     "tables": tables}[sys.argv[1]](*sys.argv[2:])
