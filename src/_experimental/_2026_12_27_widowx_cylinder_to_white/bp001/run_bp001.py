"""Start, watch and stop the flow of BP-001 in the background, and put its results into the report.

    python run_bp001.py estimate --smoke                the stages and their expected time
    python run_bp001.py start --smoke                   start, or continue after an interruption
    python run_bp001.py status --smoke
    python run_bp001.py stop --smoke
    python run_bp001.py estimates --smoke               write the measured times into estimates.yaml
    python run_bp001.py report --smoke --to <directory of the report>

Without --smoke: the full run. --image-sets A D and --encoders vgg19_ptun joints choose a part.
"""

import argparse
import json
import pathlib
import subprocess
import sys
import time

import psutil
import yaml

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[2])]

from exp_run_config import Config
Config.PROJECTNAME = "BerryPicker"
import bp001_flow
from flow import format_duration
import report


def process_of(workspace, name="flow"):
    """The process of the flow in this workspace, or of the program which pushes, or None."""
    path = workspace / f"{name}.pid"
    if not path.exists() or not psutil.pid_exists(int(path.read_text())):
        return None
    process = psutil.Process(int(path.read_text()))
    # the number can belong to another program by now
    if process.status() == psutil.STATUS_ZOMBIE or str(workspace) not in " ".join(process.cmdline()):
        return None
    return process


def estimate(settings):
    estimates = yaml.safe_load(bp001_flow.ESTIMATES.read_text())
    total = 0
    for name, *_ in bp001_flow.list_stages(settings["image_sets"], settings["encoders"]):
        seconds = bp001_flow.estimate_of(estimates, name)
        total += seconds
        print(f"{name:32} {format_duration(seconds)}")
    print(f"{'Together':32} {format_duration(total)}")


def start(workspace, settings, smoke):
    if process_of(workspace):
        raise RuntimeError(f"The flow is already running in {workspace}")
    workspace.mkdir(parents=True, exist_ok=True)
    (workspace / "parameters.yaml").write_text(yaml.dump({**settings, "smoke": smoke}))
    command = [sys.executable, "-m", "papermill", str(HERE / "Flow_BP001.ipynb"), str(workspace / "Flow_BP001.ipynb"),
               "-f", str(workspace / "parameters.yaml"), "-k", "berrypicker", "--cwd", str(HERE)]
    with open(workspace / "flow.log", "a") as log:
        process = subprocess.Popen(command, stdout=log, stderr=log, stdin=subprocess.DEVNULL, start_new_session=True)
    (workspace / "flow.pid").write_text(str(process.pid))
    if process_of(workspace, "publish") is None:
        with open(workspace / "publish.log", "a") as log:
            process = subprocess.Popen([sys.executable, str(HERE / "publish.py"), str(workspace)], stdout=log,
                                       stderr=log, stdin=subprocess.DEVNULL, start_new_session=True)
        (workspace / "publish.pid").write_text(str(process.pid))
    print(f"Started in {workspace}")


def status(workspace):
    print((workspace / "progress.md").read_text())
    p = json.loads((workspace / "progress.json").read_text())
    if process_of(workspace):
        print(f"The flow is running (updated {format_duration(time.time() - p['updated'])} ago).")
    elif p["done"] == len(p["stages"]):
        print("The flow is finished.")
    else:
        print("The flow is not running. start continues it.")


def stop(workspace):
    process = process_of(workspace)
    if process is None:
        raise RuntimeError(f"No flow is running in {workspace}")
    processes = [process, *process.children(recursive=True)]  # with the kernels
    for p in processes:
        p.terminate()
    _, alive = psutil.wait_procs(processes, timeout=10)
    for p in alive:
        p.kill()
    print(f"Stopped, {len(processes)} processes")


def write_estimates(workspace):
    """The measured seconds of the finished stages, and the longest for a new image set."""
    p = json.loads((workspace / "progress.json").read_text())
    text = bp001_flow.ESTIMATES.read_text()
    comments = "".join(line + "\n" for line in text.splitlines() if line.startswith("#"))
    estimates = yaml.safe_load(text)
    measured = {s["name"]: round(s["seconds"]) for s in p["stages"] if s["state"] == "done"}
    for name in measured:
        short = name.rsplit(" ", 1)[0]
        if name.split(" ")[-1] in list("ABCDEF"):
            estimates[short] = max(v for n, v in measured.items() if n.rsplit(" ", 1)[0] == short)
    bp001_flow.ESTIMATES.write_text(comments + yaml.dump(estimates | measured))


def fill_report(workspace, directory):
    """From the last finished Compare."""
    p = json.loads((workspace / "progress.json").read_text())
    finished = [s["name"].split(" ")[1] for s in p["stages"] if s["name"].startswith("Compare") and s["state"] == "done"]
    files = [f for f in (workspace / "results" / "bp001_compare").glob("*/results.yaml") if f.parent.name.endswith(finished[-1])]
    results_file = max(files, key=lambda f: len(f.parent.name))
    print("Filled in:", ", ".join(report.write_report(results_file, directory)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["estimate", "start", "status", "stop", "estimates", "report"])
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--image-sets", nargs="+")
    parser.add_argument("--encoders", nargs="+")
    parser.add_argument("--to", type=pathlib.Path)
    args = parser.parse_args()
    settings = dict(bp001_flow.SMOKE if args.smoke else bp001_flow.FULL)
    settings["image_sets"] = args.image_sets or settings["image_sets"]
    settings["encoders"] = args.encoders or settings["encoders"]
    workspace = pathlib.Path(Config()["flows_path"]).expanduser() / settings["flow_name"]
    if args.command == "estimate":
        estimate(settings)
    elif args.command == "start":
        start(workspace, settings, args.smoke)
    elif args.command == "status":
        status(workspace)
    elif args.command == "stop":
        stop(workspace)
    elif args.command == "estimates":
        write_estimates(workspace)
    else:
        fill_report(workspace, args.to)


if __name__ == "__main__":
    main()
