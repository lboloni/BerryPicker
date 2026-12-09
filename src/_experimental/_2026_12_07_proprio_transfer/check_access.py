"""Check, at the start of the night on Norris, that everything PLAN-Norris.md
needs can be reached: the code, the data on disk, the Python packages, the
GPU, and the internet locations (GitHub, Hugging Face, PyTorch, Ultralytics,
PyPI). Writes a table of the checks, with the remedy of each failure, to
standard output and to check_access.json in the given directory.

    python check_access.py --out <flows_path>/ProprioTransfer_norris_00

With PLAN-Norris-2026-12-09.md (phase 0, step 8), it also checks the inputs of
that plan: the packs of the 13 configurations, the fixed masks, the fitted
cameras, the MuJoCo models, the ImageNet weights and the night's workspace.

Exit status 0 if every blocking check passed, 1 otherwise. Non-blocking
failures (marked "warn") have a fallback in the plan.
"""

import argparse
import importlib
import json
import pathlib
import shutil
import subprocess
import sys
import urllib.request

REPOS = {
    "BerryPicker": "https://github.com/lboloni/BerryPicker",
    "ExpRunFlow": "https://github.com/lboloni/ExpRunFlow.git",
    "paper-RAS2027-ProprioTransfer": "https://github.com/lboloni/paper-RAS2027-ProprioTransfer.git",
}
DATASETS = ["lerobot/koch_pick_place_5_lego", "lerobot/aloha_static_coffee",
            "lerobot/berkeley_autolab_ur5", "lerobot/svla_so101_pickplace"]
SAM3_REPO, SAM3_FILE = "facebook/sam3.1", "sam3.1_multiplex.pt"
PACK_ZIP = pathlib.Path("/mnt/vm_external_5TB_2/robi/iros/BerryPicker-Flows_latent_study/"
                        "ProprioTransfer-demopacks-2026-12-07.zip")
PACKAGES = ["torch", "torchvision", "ultralytics", "av", "huggingface_hub", "papermill",
            "nbformat", "pyarrow", "cv2", "pandas", "yaml", "matplotlib"]
MIN_FREE_GB = 100
# PLAN-Norris-2026-12-09.md, section 2.2
ALL13 = ["al5d-real", "al5d-oct-sim", "al5d-oct-real", "panda", "g1", "hand", "so101-side", "so101-up",
         "koch-laptop", "koch-phone", "aloha-high", "aloha-low", "ur5"]
REAL5 = ["al5d-real", "so101-side", "koch-laptop", "panda", "aloha-high"]
EIGHT = ["al5d-real", "al5d-oct-sim", "so101-side", "koch-laptop", "aloha-high", "panda", "g1", "ur5"]
FITTED = ["panda", "g1", "so101-side", "aloha-high", "koch-laptop"]
WEIGHTS = ["VGG19", "ViT_B_16", "ViT_L_16", "ResNet50"]
BERRYPICKER = pathlib.Path(__file__).resolve().parents[3]

results = []


def check(name, blocking, remedy):
    """Decorator: run a check, record ok / FAIL / warn with its detail."""
    def wrap(function):
        try:
            detail = function()
            status = "ok"
        except Exception as error:  # every failure is recorded, none stops the checks
            detail = f"{type(error).__name__}: {error}"
            status = "FAIL" if blocking else "warn"
        results.append({"check": name, "status": status, "blocking": blocking,
                        "detail": str(detail)[:300], "remedy": remedy if status != "ok" else ""})
        return function
    return wrap


def setting(key):
    """A path of this machine's BerryPicker settings (~/.config/BerryPicker/mainsettings.yaml)."""
    import yaml
    main = yaml.safe_load(open(pathlib.Path.home() / ".config/BerryPicker/mainsettings.yaml"))
    return pathlib.Path(yaml.safe_load(open(pathlib.Path(main["configpath"]).expanduser()))[key]).expanduser()


def head(url, timeout=20):
    request = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.status


def run_all(repo_dirs):
    for name, url in REPOS.items():
        @check(f"GitHub: read {name}", True, "check the network and the GitHub credentials on Norris")
        def _(url=url):
            out = subprocess.run(["git", "ls-remote", url, "main"], capture_output=True, text=True, timeout=60)
            if out.returncode != 0:
                raise RuntimeError(out.stderr.strip())
            return out.stdout.split()[0][:10]

    for name, path in repo_dirs.items():
        @check(f"GitHub: push to {name} (dry run)", False,
               "fixes and the report are committed locally; push them from szenes in the morning")
        def _(path=path):
            out = subprocess.run(["git", "-C", str(path), "push", "--dry-run"], capture_output=True,
                                 text=True, timeout=60)
            if out.returncode != 0:
                raise RuntimeError(out.stderr.strip())
            return "push allowed"

    for package in PACKAGES:
        @check(f"Python package {package}", True,
               "install it into the BerryPicker environment (pip install; cv2 is opencv-python, yaml is pyyaml)")
        def _(package=package):
            module = importlib.import_module(package)
            return getattr(module, "__version__", "installed")

    @check("GPU (CUDA)", True, "the night needs a GPU; check nvidia-smi and the torch build")
    def _():
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("torch.cuda.is_available() is False")
        return f"{torch.cuda.device_count()} x {torch.cuda.get_device_name(0)}"

    @check("The pack zip on Norris", True, "copy it from szenes (~/Downloads/ProprioTransfer-demopacks-2026-12-07.zip)")
    def _():
        if not PACK_ZIP.exists():
            raise FileNotFoundError(PACK_ZIP)
        return f"{PACK_ZIP.stat().st_size / 1e9:.2f} GB"

    @check(f"Free disk (at least {MIN_FREE_GB} GB)", True, "free space, or point flows_path to another disk")
    def _():
        free = shutil.disk_usage(setting("flows_path")).free / 1e9
        if free < MIN_FREE_GB:
            raise RuntimeError(f"{free:.0f} GB free")
        return f"{free:.0f} GB free"

    @check("Hugging Face API", True, "check the network; huggingface.co must be reachable")
    def _():
        return head("https://huggingface.co/api/datasets/lerobot/svla_so101_pickplace")

    for repo in DATASETS:
        @check(f"Dataset {repo}: meta/info.json", True,
               "the dataset must be reachable; see 'The new robot types' in PLAN-Norris.md")
        def _(repo=repo):
            from huggingface_hub import hf_hub_download
            path = hf_hub_download(repo, "meta/info.json", repo_type="dataset")
            info = json.loads(pathlib.Path(path).read_text())
            if not str(info.get("codebase_version", "")).startswith("v3"):
                raise RuntimeError(f"codebase_version {info.get('codebase_version')}")
            return f"{info['codebase_version']}, {info['total_episodes']} episodes, {info['fps']} fps"

    @check("Hugging Face token (whoami)", False,
           "log in with `huggingface-cli login` (a token of an account that accepted the SAM 3.1 license)")
    def _():
        from huggingface_hub import HfApi
        return HfApi().whoami()["name"]

    @check(f"Gated model {SAM3_REPO} (license accepted)", False,
           "accept the license at https://huggingface.co/facebook/sam3.1 with the account of the token; "
           "until then, segment with the median background and the motion teacher (PLAN-Norris.md, B4a)")
    def _():
        from huggingface_hub import hf_hub_download
        return hf_hub_download(SAM3_REPO, "config.json")

    @check("PyTorch weights (download.pytorch.org)", True, "check the network; torchvision downloads VGG-19 and ViT-B/16")
    def _():
        import torchvision
        urls = [torchvision.models.VGG19_Weights.DEFAULT.url, torchvision.models.ViT_B_16_Weights.DEFAULT.url]
        return ", ".join(f"{url.rsplit('/', 1)[1]}: {head(url)}" for url in urls)

    @check("Ultralytics assets (YOLO26 weights)", False,
           "train the real-time students from scratch (yolo26n-seg.yaml) instead of from the pretrained weights")
    def _():
        from ultralytics.utils.downloads import attempt_download_asset
        return attempt_download_asset("yolo26n-seg.pt")

    @check("PyPI", False, "packages cannot be installed; use what the environment has")
    def _():
        return head("https://pypi.org/simple/ultralytics/")


def run_inputs():
    """The inputs of PLAN-Norris-2026-12-09.md (phase 0, step 8), one line each."""
    import yaml
    flows, demopacks = setting("flows_path"), setting("demopacks_path")
    configs = yaml.safe_load(open(BERRYPICKER / "data/expruns/transfer_datasets/proprio_transfer_norris.yaml"))["configs"]

    def demos(name):
        pack = demopacks / configs[name]["pack"]
        return sorted(d for d in pack.iterdir() if (d / "_metadata.yaml").exists())

    for name in ALL13:
        @check(f"Pack of {name}", name in REAL5,
               "the configuration is removed from every later phase (a REAL5 configuration: STOP)")
        def _(name=name):
            camera = configs[name]["camera"]
            metas = [yaml.safe_load(open(d / "_metadata.yaml")) for d in demos(name)]
            if not metas or any(camera not in m["cameras"] for m in metas):
                raise RuntimeError(f"no demonstrations, or camera {camera} missing")
            return f"{configs[name]['pack']} / {camera}: {len(metas)} demonstrations, " \
                   f"{sum(m['maxsteps'] for m in metas)} frames"

    for name in EIGHT:
        @check(f"Fixed offline masks of {name}", False,
               "rerun fix_segmentation.py for the configuration, or remove it from the derived datasets")
        def _(name=name):
            fixed = flows / "robot_segmentation_work/fixed" / name
            missing = [d.name for d in demos(name) if not (fixed / f"{d.name}_offline.npz").exists()]
            if missing:
                raise FileNotFoundError(f"{len(missing)} episodes without masks: {missing[:3]}")
            return f"{len(demos(name))} episodes"

    for name in FITTED:
        @check(f"Fitted camera of {name}", False, "the extended dataset of the configuration keeps a white margin")
        def _(name=name):
            path = flows / "robot_segmentation_work/extension" / name / "camera.yaml"
            if not path.exists():
                raise FileNotFoundError(path)
            return str(path)

    @check("MuJoCo Menagerie models", False, "clone mujoco_menagerie into ~/WORK/robot_models")
    def _():
        import mujoco
        sys.path[:0] = [str(BERRYPICKER / "robot_segmentation/consistency"),
                        str(BERRYPICKER / "robot_segmentation/extension")]
        from robots import MENAGERIE, ROBOTS
        for robot in ROBOTS.values():
            mujoco.MjModel.from_xml_path(str(MENAGERIE / robot["xml"]))
        return f"{len(ROBOTS)} models load from {MENAGERIE}"

    for weights in WEIGHTS:
        @check(f"ImageNet weights {weights}", True, "check the network; torchvision downloads the weights")
        def _(weights=weights):
            import torchvision
            state = torchvision.models.get_weight(f"{weights}_Weights.DEFAULT").get_state_dict(progress=False)
            return f"{sum(v.numel() for v in state.values()) / 1e6:.0f} M parameters"

    @check("The night's workspace ProprioTransfer_norris_01", False, "phase 3 is skipped")
    def _():
        night = flows / "ProprioTransfer_norris_01"
        return f"{night}: {sum(1 for _ in night.rglob('latents_testing_data.pt'))} latents_testing_data.pt"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", default=".", help="directory for check_access.json")
    parser.add_argument("--repos", default=str(pathlib.Path.home() / "WORK"),
                        help="the directory with the clones of the three repositories")
    args = parser.parse_args()
    root = pathlib.Path(args.repos)
    repo_dirs = {name: root / name for name in REPOS if (root / name).exists()}
    run_all(repo_dirs)
    run_inputs()
    width = max(len(r["check"]) for r in results)
    for r in results:
        print(f"{r['status']:4}  {r['check']:{width}}  {r['detail']}")
        if r["remedy"]:
            print(f"      remedy: {r['remedy']}")
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "check_access.json").write_text(json.dumps(results, indent=1))
    blocking = [r for r in results if r["status"] == "FAIL"]
    print(f"\n{len(results)} checks, {len(blocking)} blocking failures, "
          f"{sum(r['status'] == 'warn' for r in results)} warnings")
    sys.exit(1 if blocking else 0)


if __name__ == "__main__":
    main()
