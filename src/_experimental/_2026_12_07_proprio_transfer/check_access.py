"""Check, at the start of the night on Norris, that everything PLAN-Norris.md
needs can be reached: the code, the data on disk, the Python packages, the
GPU, and the internet locations (GitHub, Hugging Face, PyTorch, Ultralytics,
PyPI). Writes a table of the checks, with the remedy of each failure, to
standard output and to check_access.json in the given directory.

    python check_access.py --out <flows_path>/ProprioTransfer_norris_00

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
        import yaml
        main = yaml.safe_load(open(pathlib.Path.home() / ".config/BerryPicker/mainsettings.yaml"))
        flows = yaml.safe_load(open(pathlib.Path(main["configpath"]).expanduser()))["flows_path"]
        free = shutil.disk_usage(pathlib.Path(flows).expanduser()).free / 1e9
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


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", default=".", help="directory for check_access.json")
    parser.add_argument("--repos", default=str(pathlib.Path.home() / "WORK"),
                        help="the directory with the clones of the three repositories")
    args = parser.parse_args()
    root = pathlib.Path(args.repos)
    repo_dirs = {name: root / name for name in REPOS if (root / name).exists()}
    run_all(repo_dirs)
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
