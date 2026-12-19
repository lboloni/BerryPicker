"""so101_select.py (PLAN-Norris-2026-12-18-Weekend, section 4.8, SO-101 steps 2-3): the candidate sheet and the
choice of five SO-101 community datasets by their image distance D-A to so101-side.

Steps (each reads the previous one's files, so a step can run again alone):
- frames: for every candidate that passed the screening (<out>/candidates/so101.csv), stream the video files of its
  camera from the Hub, from the first (file-000 of chunk-000) on, as far as needed and keep (a) 3 frames of the first episode (its first, middle and last frame) for the
  sheet and (b) 200 frames for D-A: every 3rd frame from the start of the file (10 fps at the 30 fps of the
  datasets, the rate of the imported packs), across the episode boundaries. Only the bytes of these frames are read
  (HTTP range requests: the PyAV of the venv has no https). Each frame is treated as the import treats it:
  resized to 256 x 256 (INTER_AREA, the aspect ratio not kept) and stored as JPEG of quality 95 (to_demopack.py).
- sheet: <out>/candidates/so101.pdf, the 3 frames of each candidate, 8 candidates per page.
- latents: the R1 latents of the 200 frames (R1-vgg19 and R1-vit, seeds 0-2: the SPs rp_vgg19_pool4_128_s<seed>
  and rp_vit_b_16_128_s<seed> of the Norris_04 workspace), on the CPU (section 4.8: "done on the CPU"). The
  backbone runs once for the three seeds (only the projection depends on the seed), checked against encode_frames.
- choose: D-A (distance.image_distance: the Frechet distance of the Gaussians of the latents, the mean over the
  seeds) from each candidate to so101-side (its R1 latents of the training split, Norris_02), for each method. The
  distance used for the choice is the mean over the two methods of D-A divided by its median over the candidates
  (the two methods have different scales). The candidates nearest to the 10th, 30th, 50th, 70th and 90th
  percentiles of that distance are chosen (each once), ordered by distance: so101-c1 ... so101-c5. Writes
  <out>/candidates/so101_distance.csv and so101_choice.yaml.

The camera of a candidate is its first video key (in the order of meta/info.json) that is not a wrist camera.

usage: python so101_select.py frames|sheet|latents|choose [--limit N]"""
import argparse
import io
import json
import os
import pathlib
import sys

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(name, "8")

import numpy as np
import pandas as pd
import yaml

HERE = pathlib.Path(__file__).resolve().parent
SRC = HERE.parents[1]
PAPER = pathlib.Path.home() / "WORK/our_papers/paper-RAS2027-ProprioTransfer"
OUT = PAPER / "results" / "runs" / "norris-04" / "candidates"
INFO = PAPER / "build" / "norris_04" / "so101_info"
DATA = pathlib.Path("/mnt/vm_external_10TB/robi/berry_things/ProprioTransfer-Explore/data/so101_candidates")
FLOWS = pathlib.Path("/mnt/vm_external_10TB/robi/berry_things/BerryPicker-Flows")
OWN = FLOWS / "Norris_02" / "results" / "visual_proprioception_transfer"   # the R1 runs of so101-side
# not a fixed third-person view: wrist cameras, and (after the A11 sheet, deviation 31) the cameras on the arm or
# the head ("ego", "follower_arm", "head", not "overhead") and depth images
WRIST = __import__("re").compile(r"wrist|gripper|hand|depth|(?<![a-z])(ego|arm|head)(?![a-z])", __import__("re").I)
SIZE, QUALITY, STEP, N_FRAMES = 256, 95, 3, 200
REJECTED = OUT / "so101_rejected.yaml"   # the chosen candidates that the sheet shows with a moving camera, and why
STILL_MIN = 0.1   # the ego cameras of the first choice: 0-0.02; fixed cameras mostly 0.4-0.8 (deviation 32)
PERCENTILES = [10, 30, 50, 70, 90]
METHODS = {"R1-vgg19": ("sensorprocessing_random_projection_cnn", "rp_vgg19_pool4_128_s{seed}"),
           "R1-vit": ("sensorprocessing_transfer_randproj_vit", "rp_vit_b_16_128_s{seed}")}
SEEDS = [0, 1, 2]


# ---- pure helpers (tested in test_norris04.py)

def camera_of(info):
    """the first video key of info.json that is not a wrist camera, or None"""
    for key, feature in info["features"].items():
        if feature.get("dtype") == "video" and not WRIST.search(key):
            return key
    return None


def sheet_indices(length):
    """the first, middle and last frame of an episode of length frames"""
    return sorted({0, (length - 1) // 2, length - 1})


def frame_indices(n=N_FRAMES, step=STEP):
    """the indices, from the start of the video file, of the frames for D-A"""
    return list(range(0, n * step, step))


def as_imported(rgb):
    """a frame as the import stores it: 256 x 256, INTER_AREA, JPEG of quality 95; returns the JPEG bytes"""
    import cv2
    small = cv2.resize(rgb, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    ok, data = cv2.imencode(".jpg", cv2.cvtColor(small, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, QUALITY])
    assert ok
    return data.tobytes()


def still_fraction(frames, threshold=0.25):
    """frames: (n, h, w) grey images -> the fraction of pixels that stay still once each frame is normalized (mean 0,
    std 1, so that a change of exposure does not count); about 0 for a camera that moves"""
    x = frames.astype(float)
    x = (x - x.mean((1, 2), keepdims=True)) / (x.std((1, 2), keepdims=True) + 1e-6)
    return float((x.std(0) < threshold).mean())


def still_of(repo):
    """still_fraction of every 4th D-A frame of repo at 64x64"""
    import cv2
    return still_fraction(np.stack([cv2.resize(cv2.imread(str(folder(repo) / f"da_{i:03d}.jpg"), 0), (64, 64))
                                    for i in range(0, N_FRAMES, 4)]))


def combined(distances):
    """distances: DataFrame (candidates x methods) -> the mean over the methods of each column over its median"""
    return (distances / distances.median()).mean(axis=1)


def choose(distance, percentiles=PERCENTILES):
    """the candidates nearest to the percentiles of distance (a Series), each once, ordered by distance"""
    chosen, left = [], distance.copy()
    for q in percentiles:
        target = np.percentile(distance.values, q)
        name = (left - target).abs().idxmin()
        chosen.append(name)
        left = left.drop(name)
    return sorted(chosen, key=lambda n: distance[n])


def folder(repo):
    return DATA / repo.replace("/", "__")


# ---- the Hub

class RangeFile(io.RawIOBase):
    """a read-only seekable file over HTTP range requests, read in blocks of 1 MiB"""

    def __init__(self, url, block=1 << 20):
        import requests
        self.session = requests.Session()
        r = self.session.head(url, allow_redirects=True, timeout=60)
        r.raise_for_status()
        self.url, self.size, self.pos, self.block, self.cache = r.url, int(r.headers["content-length"]), 0, block, {}

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def _block(self, i):
        if i not in self.cache:
            a, b = i * self.block, min(self.size, (i + 1) * self.block) - 1
            r = self.session.get(self.url, headers={"Range": f"bytes={a}-{b}"}, timeout=60)
            r.raise_for_status()
            self.cache[i] = r.content
            if len(self.cache) > 64:
                self.cache.pop(next(iter(self.cache)))
        return self.cache[i]

    def readinto(self, buf):
        if self.pos >= self.size:
            return 0
        i, off = divmod(self.pos, self.block)
        data = self._block(i)[off:off + len(buf)]
        buf[:len(data)] = data
        self.pos += len(data)
        return len(data)


def first_episode(repo, camera):
    """(length, from_timestamp of the camera) of episode 0, from meta/episodes/chunk-000/file-000.parquet"""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(repo, "meta/episodes/chunk-000/file-000.parquet", repo_type="dataset",
                           cache_dir=str(DATA / "_hub"))
    table = pq.read_table(path).to_pandas()
    row = table[table["episode_index"] == 0].iloc[0]
    return int(row["length"]), float(row.get(f"videos/{camera}/from_timestamp", 0.0))


def candidate_frames(repo):
    """writes <DATA>/<repo>/sheet_<i>.jpg (3) and da_<i>.jpg (200) and info.yaml; skips a done candidate"""
    import av
    from huggingface_hub import hf_hub_url
    out = folder(repo)
    if (out / "info.yaml").exists():
        return
    info = json.load(open(INFO / f"{repo.replace('/', '__')}.json"))
    camera = camera_of(info)
    length, start = first_episode(repo, camera)
    fps = info["fps"]
    path = info["video_path"].format(video_key=camera, chunk_index=0, file_index=0)
    first = int(round(start * fps))
    sheet = {first + i for i in sheet_indices(length)}
    wanted = {first + i for i in frame_indices()}
    last = max(sheet | wanted)
    tmp = out.with_name(out.name + ".partial")
    tmp.mkdir(parents=True, exist_ok=True)
    counts = {"sheet": 0, "da": 0}
    i, file_index = 0, 0
    while i <= last:   # the frames of the camera, file after file (some datasets keep an episode or two per file)
        try:
            url = RangeFile(hf_hub_url(repo, info["video_path"].format(video_key=camera, chunk_index=0,
                                                                       file_index=file_index), repo_type="dataset"))
        except __import__("requests").HTTPError:
            break   # no further file in chunk 0
        with av.open(url) as container:
            stream = container.streams.video[0]
            for frame in container.decode(stream):
                if i in sheet or i in wanted:
                    data = as_imported(frame.to_ndarray(format="rgb24"))
                    if i in sheet:
                        (tmp / f"sheet_{counts['sheet']}.jpg").write_bytes(data)
                        counts["sheet"] += 1
                    if i in wanted:
                        (tmp / f"da_{counts['da']:03d}.jpg").write_bytes(data)
                        counts["da"] += 1
                i += 1
                if i > last:
                    break
        file_index += 1
    yaml.safe_dump({"repo": repo, "camera": camera, "video": path, "fps": fps, "first_episode_length": length,
                    "first_frame": first, "files_read": file_index, "frames": counts}, open(tmp / "info.yaml", "w"))
    tmp.rename(out)


def passing():
    table = pd.read_csv(OUT / "so101.csv")
    return sorted(table.loc[table["result"] == "pass", "repo"])


def step_frames(limit=None):
    log = DATA / "frames_failures.csv"
    failures = []
    repos = passing()[:limit]
    for n, repo in enumerate(repos):
        try:
            candidate_frames(repo)
        except Exception as error:  # a candidate whose video cannot be read is recorded, not retried here
            failures.append({"repo": repo, "error": repr(error)[:300]})
        if n % 25 == 0:
            print(f"{n}/{len(repos)} {repo}", flush=True)
    pd.DataFrame(failures, columns=["repo", "error"]).to_csv(log, index=False)
    print(f"frames: {len(repos) - len(failures)} done, {len(failures)} failed ({log})")


def ready():
    """the candidates whose frames are complete (3 sheet frames, 200 D-A frames)"""
    out = []
    for repo in passing():
        path = folder(repo) / "info.yaml"
        if path.exists():
            info = yaml.safe_load(open(path))
            if info["frames"]["da"] == N_FRAMES:
                out.append((repo, info))
    return out


def step_sheet():
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["pdf.fonttype"] = 42
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from PIL import Image
    rows = ready()
    per_page = 8
    with PdfPages(OUT / "so101.pdf") as pdf:
        for page in range(0, len(rows), per_page):
            fig, axes = plt.subplots(per_page, 4, figsize=(8.27, 11.69),
                                     gridspec_kw={"width_ratios": [1.6, 1, 1, 1]})
            fig.suptitle(f"Norris 04: the SO-101 candidates (section 4.8), page {page // per_page + 1}", fontsize=8)
            for r, ax_row in enumerate(axes):
                for ax in ax_row:
                    ax.axis("off")
                if page + r >= len(rows):
                    continue
                repo, info = rows[page + r]
                ax_row[0].text(0, 0.5, f"{repo}\ncamera {info['camera'].split('.')[-1]}\n"
                               f"episode 0: {info['first_episode_length']} frames",
                               fontsize=6, family="monospace", va="center")
                for c in range(min(3, info["frames"]["sheet"])):
                    ax_row[c + 1].imshow(Image.open(folder(repo) / f"sheet_{c}.jpg"))
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)
    print(f"sheet: {len(rows)} candidates, {OUT / 'so101.pdf'}")


def workspace_config():
    """Config pointed at the Norris_04 expruns (read only) and a results folder of this step; device cpu"""
    sys.path.insert(0, str(SRC))
    from exp_run_config import Config
    Config.PROJECTNAME = "BerryPicker"
    config = Config()
    config.set_exprun_path(FLOWS / "Norris_04" / "expruns")
    (DATA / "_results").mkdir(exist_ok=True)
    config.set_results_path(DATA / "_results")
    config.runtime["device"] = "cpu"
    return config


def features(enc, x):
    """the encoder's latents without its projection: encode with the projection set to the identity (the
    backbones of R1 are pretrained, the same for every seed; only the projection depends on the seed)"""
    import torch
    projection = enc.projection
    enc.projection = torch.eye(projection.shape[1])
    try:
        return enc.encode(x)
    finally:
        enc.projection = projection


def step_latents():
    """the latents of the three seeds from one pass of the backbone: z_s = features @ projection_s^T; checked
    against encode_frames on the first 8 frames of the first candidate"""
    import torch
    import torch.nn.functional as F
    from PIL import Image
    config = workspace_config()
    from sensorprocessing.sp_helper import get_transform_to_sp
    from visual_proprioception.transfer.transfer_data import to_float
    from visual_proprioception.transfer.transfer_sp import create_transfer_sp, encode_frames
    torch.set_num_threads(8)
    rows = ready()
    for method, (family, run) in METHODS.items():
        spexps = [config.get_experiment(family, run.format(seed=seed)) for seed in SEEDS]
        assert all(e.get("backbone_weights", "x") not in (None, "NONE") and e.get("pretrained_backbone", True)
                   for e in spexps)
        sps = [create_transfer_sp(e) for e in spexps]
        transform = get_transform_to_sp(spexps[0])
        checked = False
        for n, (repo, _) in enumerate(rows):
            paths = [folder(repo) / f"latents_{method}_s{seed}.pt" for seed in SEEDS]
            if all(p.exists() for p in paths) and checked:
                continue
            images = torch.stack([(transform(Image.open(folder(repo) / f"da_{i:03d}.jpg").convert("RGB")) * 255)
                                  .round().to(torch.uint8) for i in range(N_FRAMES)])
            with torch.no_grad():
                f = torch.cat([features(sps[0].enc, to_float(images[i:i + 32])) for i in range(0, N_FRAMES, 32)])
                zs = [F.linear(f, sp.enc.projection) for sp in sps]
            if not checked:
                for sp, z in zip(sps, zs):
                    assert torch.allclose(z[:8], encode_frames(sp, images[:8], None, 8), atol=1e-4, rtol=1e-4)
                checked = True
            for p, z in zip(paths, zs):
                torch.save(z, p)
            if n % 50 == 0:
                print(f"{method}: {n}/{len(rows)}", flush=True)


def own_latents(method):
    import torch
    kind = method.removeprefix("R1-")
    return [torch.load(OWN / f"selfvp_r1-{kind}_so101-side_L1_s{seed}" / "latents_training_data.pt",
                       weights_only=True)["z"].numpy() for seed in SEEDS]


def step_choose():
    import torch
    sys.path.insert(0, str(SRC))
    sys.path.insert(0, str(HERE.parent / "_2026_12_10_norris_runs"))
    sys.path.insert(0, str(HERE.parent / "_2026_12_07_proprio_transfer"))
    import distance
    rows = ready()
    table = {}
    for method in METHODS:
        own = [distance.gaussian(z) for z in own_latents(method)]
        for repo, _ in rows:
            paths = [folder(repo) / f"latents_{method}_s{seed}.pt" for seed in SEEDS]
            if not all(p.exists() for p in paths):
                continue
            fits = [distance.gaussian(torch.load(p, weights_only=True).numpy()) for p in paths]
            table.setdefault(repo, {})[method] = float(np.mean([distance.frechet(a, b) for a, b in zip(fits, own)]))
    d = pd.DataFrame.from_dict(table, orient="index").dropna()
    d["still"] = [still_of(repo) for repo in d.index]
    moving = d[d["still"] < STILL_MIN]   # not a fixed camera (the screen rule of 4.8, deviation 32): not a candidate
    rejected = yaml.safe_load(open(REJECTED)) if REJECTED.exists() else {}   # {repo: reason}, from the sheet (deviation 32)
    d = d[(d["still"] >= STILL_MIN) & ~d.index.isin(list(rejected))].copy()
    moving.to_csv(OUT / "so101_moving.csv", index_label="repo")
    d["combined"] = combined(d[list(METHODS)])
    chosen = choose(d["combined"])
    d["chosen"] = ""
    for i, repo in enumerate(chosen, 1):
        d.loc[repo, "chosen"] = f"so101-c{i}"
    d.sort_values("combined").to_csv(OUT / "so101_distance.csv", index_label="repo")
    choice = {"candidates": len(d), "moving_cameras_left_out": len(moving), "rejected_on_the_sheet": rejected, "still_min": STILL_MIN, "percentiles": PERCENTILES,
              "targets": {q: float(np.percentile(d["combined"], q)) for q in PERCENTILES},
              "chosen": {f"so101-c{i}": {"repo": repo, "camera": dict(rows)[repo]["camera"],
                                          **{k: float(v) for k, v in d.loc[repo, list(METHODS) + ["combined"]].items()}}
                         for i, repo in enumerate(chosen, 1)}}
    yaml.safe_dump(choice, open(OUT / "so101_choice.yaml", "w"), sort_keys=False)
    print(yaml.safe_dump(choice, sort_keys=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["frames", "sheet", "latents", "choose"])
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    {"frames": lambda: step_frames(args.limit), "sheet": step_sheet, "latents": step_latents,
     "choose": step_choose}[args.step]()
