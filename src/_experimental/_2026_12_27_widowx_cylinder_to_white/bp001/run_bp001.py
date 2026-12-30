"""Start, watch and stop the flow of BP-001 in the background, and put its results into the report.

    python run_bp001.py estimate --smoke                the stages and their expected time
    python run_bp001.py start --smoke                   start, or continue after an interruption
    python run_bp001.py status --smoke
    python run_bp001.py stop --smoke
    python run_bp001.py estimates --smoke               write the measured times into estimates.yaml
    python run_bp001.py report --smoke --to <directory of the report>

Without --smoke: the full run. --image-sets A D and --encoders vgg19_ptun joints choose a part.

The whole run after "start", the steps 10 to 15 of PLAN-BP-001 §11, in the background, in the workspace
BP001_run, with the table of the steps in its steps.md:

    python run_bp001.py all --recording <directory of collect_pairs.py> --ros <script>
    python run_bp001.py status --all
    python run_bp001.py stop --all

The script --ros runs its arguments in the ROS environment of the simulator, for example in the humble
container; it is machine-local, so it is not here. all continues after an interruption: finished steps
are skipped.
"""

import argparse
import json
import pathlib
import re
import signal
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
import publish
import report

RUN = "BP001_run"
SMOKE_PACK, FULL_PACK = bp001_flow.SMOKE["pairs_pack"], bp001_flow.FULL["pairs_pack"]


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


def in_background(directory, name, command):
    """A process of its own session, with its output in <name>.log and its number in <name>.pid."""
    with open(directory / f"{name}.log", "a") as log:
        process = subprocess.Popen(command, stdout=log, stderr=log, stdin=subprocess.DEVNULL, start_new_session=True)
    (directory / f"{name}.pid").write_text(str(process.pid))
    return process


def start_flow(workspace, settings, smoke):
    workspace.mkdir(parents=True, exist_ok=True)
    (workspace / "parameters.yaml").write_text(yaml.dump({**settings, "smoke": smoke}))
    return in_background(workspace, "flow", [
        sys.executable, "-m", "papermill", str(HERE / "Flow_BP001.ipynb"), str(workspace / "Flow_BP001.ipynb"),
        "-f", str(workspace / "parameters.yaml"), "-k", "berrypicker", "--cwd", str(HERE)])


def start_publish(directory):
    if process_of(directory, "publish") is None:
        in_background(directory, "publish", [sys.executable, str(HERE / "publish.py"), str(directory)])


def start(workspace, settings, smoke):
    if process_of(workspace):
        raise RuntimeError(f"The flow is already running in {workspace}")
    start_flow(workspace, settings, smoke)
    start_publish(workspace)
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


def stop(workspace, name="flow"):
    process = process_of(workspace, name)
    if process is None:
        raise RuntimeError(f"No {name} is running in {workspace}")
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


# --- the whole run after "start": the steps 10 to 15 of PLAN-BP-001 §11 ---

def now():
    return time.strftime("%Y-%m-%d %H:%M")


def table_text(text):
    """For a cell of a Markdown table."""
    return " ".join(str(text).split()).replace("|", "/")


class Steps:
    """steps.md of the run: the table of the steps, as in progress.md of the report."""
    CELLS = ["step", "what", "state", "started", "finished", "time", "estimate"]

    def __init__(self, path):
        self.path = path

    def row(self, number):
        line, = [line for line in self.path.read_text().split("\n") if line.startswith(f"| {number} | ")]
        return [cell.strip() for cell in line.strip().strip("|").split("|")]

    def set(self, number, **cells):
        lines = self.path.read_text().split("\n")
        for k, line in enumerate(lines):
            if line.startswith(f"| {number} | "):
                row = self.row(number)
                for name, value in cells.items():
                    row[self.CELLS.index(name)] = table_text(value)
                lines[k] = "| " + " | ".join(row) + " |"
        lines = [re.sub(r"^Updated [0-9-]+( [0-9:]+)?\.", f"Updated {now()}.", line) for line in lines]
        part = self.path.with_name(self.path.name + ".part")
        part.write_text("\n".join(lines))
        part.replace(self.path)  # publish.py never reads half a file


def run_step(steps, number, work):
    """work() makes the step and returns the results of its checks, as text. A step which is done is skipped;
    a check which fails raises an exception, which stops the run."""
    if steps.row(number)[2] == "done":
        return
    started = time.time()
    steps.set(number, state="running", started=now(), finished="", time="")
    try:
        checks = work()
    except BaseException as error:
        steps.set(number, state="failed", time=f"{type(error).__name__}: {error}"[:500])
        raise
    steps.set(number, state="done", finished=now(), time=f"{format_duration(time.time() - started)}; {checks}")


def call(run_dir, command):
    """Runs a program to its end, with its output in run.log. Returns the output."""
    lines = []
    with open(run_dir / "run.log", "a") as log, subprocess.Popen(
            [str(part) for part in command], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as process:
        for line in process.stdout:
            log.write(line)
            log.flush()
            lines.append(line)
    if process.returncode:
        raise subprocess.CalledProcessError(process.returncode, command)
    return "".join(lines)


def check_labels(recording):
    """Every image of every set has its labels. Returns the number of situations."""
    count = 0
    for path in sorted(recording.glob("*/pair_*/pair.json")):
        situations = json.loads(path.read_text())["situations"]
        labels = json.loads((path.parent / "labels.json").read_text())["situations"]
        if len(labels) != len(situations) or any(sorted(label["sets"]) != list("ABCEF") for label in labels):
            raise RuntimeError(f"Labels missing in {path.parent}")
        count += len(situations)
    return count


def labels(run_dir, recording, sheet):
    output = call(run_dir, [sys.executable, HERE / "label_pairs.py", "--out", recording, "--sheet", run_dir / "design" / sheet])
    sam = [line for line in output.splitlines() if line.startswith("SAM 3:")]
    return (f"labels of all {check_labels(recording)} situations; " + (sam[-1] if sam else "SAM 3 not run, the labels existed")
            + f"; contact sheet design/{sheet}")


def check_pack(recording, pack):
    """The number of images of D is what the labels give."""
    from_labels = sum(len(label["D"]) for path in recording.glob("*/pair_*/labels.json")
                      for label in json.loads(path.read_text())["situations"])
    in_pack = sum((a["viewD"] is not None) + len(a["viewD_cuts"]) for demo in pack.iterdir() if demo.is_dir()
                  for a in yaml.load((demo / "_annotation.yaml").read_text(), Loader=yaml.CSafeLoader))
    if in_pack != from_labels:
        raise RuntimeError(f"{in_pack} images of D in {pack}, {from_labels} from the labels")
    return in_pack


def demopack(run_dir, recording, name):
    pack = pathlib.Path(Config()["demopacks_path"]).expanduser() / name
    old = pack.with_name(f"{name}-drawn-places")
    if name == SMOKE_PACK and pack.exists() and not old.exists():
        pack.rename(old)  # the smoke pack made from the drawn places, before the labels
    output = call(run_dir, [sys.executable, HERE / "collect_pairs.py", "pack", "--out", recording, "--name", name])
    return f"{output.strip().splitlines()[-1]}; {check_pack(recording, pack)} images of D, as the labels give"


def flow(run_dir, settings, smoke):
    workspace = pathlib.Path(Config()["flows_path"]).expanduser() / settings["flow_name"]
    (run_dir / "workspace").write_text(str(workspace))
    if start_flow(workspace, settings, smoke).wait():
        raise RuntimeError(f"The flow failed, see {workspace / 'flow.log'}")
    p = json.loads((workspace / "progress.json").read_text())
    return f"{p['done']} of {len(p['stages'])} stages, {format_duration(p['used'])}; workspace {workspace}"


def gazebo_processes():
    """run_gazebo_views.py itself, not the programs which started it."""
    return [p for p in psutil.process_iter(["cmdline"])
            if len(p.info["cmdline"] or []) > 1 and p.info["cmdline"][0].endswith("python")
            and p.info["cmdline"][1].endswith("run_gazebo_views.py")]


def stop_gazebo():
    """As after Ctrl-C: run_gazebo.py then stops the simulation."""
    processes = gazebo_processes()
    for p in processes:
        p.send_signal(signal.SIGINT)
    psutil.wait_procs(processes, timeout=60)


def record(run_dir, recording, ros, pairs=5):
    gazebo = in_background(run_dir, "gazebo", [ros, "python", HERE.parent / "views" / "run_gazebo_views.py", "--no-gazebo-gui"])
    try:
        deadline = time.time() + 600
        while "Gazebo camera ready" not in (run_dir / "gazebo.log").read_text():
            if gazebo.poll() is not None or time.time() > deadline:
                raise RuntimeError(f"Gazebo did not start, see {run_dir / 'gazebo.log'}")
            time.sleep(5)
        call(run_dir, [ros, "python", HERE / "collect_pairs.py", "record", "--out", recording, "--pairs", pairs])
    finally:
        stop_gazebo()
    count = sum(len(json.loads(path.read_text())["situations"]) for path in recording.glob("*/pair_*/pair.json"))
    expected = 20 * pairs * 20
    if count != expected:
        raise RuntimeError(f"{count} situations recorded, not {expected}")
    return f"{count} situations"


def run_all(run_dir, recording, ros):
    """The steps 10 to 15, one after the other."""
    steps = Steps(run_dir / "steps.md")
    run_step(steps, 10, lambda: labels(run_dir, recording, "contact_sheet_labels_smoke"))
    run_step(steps, 11, lambda: demopack(run_dir, recording, SMOKE_PACK))

    def smoke():
        result = flow(run_dir, bp001_flow.SMOKE, True)
        write_estimates(pathlib.Path(Config()["flows_path"]).expanduser() / bp001_flow.SMOKE["flow_name"])
        return result + "; measured times written into estimates.yaml"
    run_step(steps, 12, smoke)
    run_step(steps, 13, lambda: record(run_dir, recording, ros))
    run_step(steps, 14, lambda: labels(run_dir, recording, "contact_sheet_labels_full") + "; "
             + demopack(run_dir, recording, FULL_PACK))
    run_step(steps, 15, lambda: flow(run_dir, bp001_flow.FULL, False))


def start_all(run_dir, recording, ros):
    """In the background, with publish.py; the table of the steps comes from progress.md of the report."""
    if process_of(run_dir, "run"):
        raise RuntimeError(f"The run is already running in {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    if not (run_dir / "steps.md").exists():
        lotzi_projects = pathlib.Path(Config()["configpath"]).expanduser().parent
        root = publish.git(lotzi_projects, "rev-parse", "--show-toplevel")
        text = pathlib.Path(root, publish.REPORT, "progress.md").read_text()
        (run_dir / "steps.md").write_text(text.replace('waiting for "start"', "waiting"))
    in_background(run_dir, "run", [sys.executable, __file__, "run-all", "--run-dir", run_dir,
                                   "--recording", recording.resolve(), "--ros", ros.resolve()])
    start_publish(run_dir)
    print(f"Started in {run_dir}")


def status_all(run_dir):
    print(publish.progress_text(run_dir))
    print("The run is running." if process_of(run_dir, "run") else "The run is not running. all continues it.")


def stop_all(run_dir):
    workspace = publish.workspace_of(run_dir)
    stop(run_dir, "run")
    if process_of(workspace):
        stop(workspace)
    stop_gazebo()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["estimate", "start", "status", "stop", "estimates", "report", "all", "run-all"])
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--all", action="store_true", help="status and stop of the whole run")
    parser.add_argument("--recording", type=pathlib.Path)
    parser.add_argument("--ros", type=pathlib.Path)
    parser.add_argument("--run-dir", type=pathlib.Path)
    parser.add_argument("--image-sets", nargs="+")
    parser.add_argument("--encoders", nargs="+")
    parser.add_argument("--to", type=pathlib.Path)
    args = parser.parse_args()
    settings = dict(bp001_flow.SMOKE if args.smoke else bp001_flow.FULL)
    settings["image_sets"] = args.image_sets or settings["image_sets"]
    settings["encoders"] = args.encoders or settings["encoders"]
    workspace = pathlib.Path(Config()["flows_path"]).expanduser() / settings["flow_name"]
    run_dir = args.run_dir or pathlib.Path(Config()["flows_path"]).expanduser() / RUN
    if args.command == "all":
        start_all(run_dir, args.recording, args.ros)
    elif args.command == "run-all":
        run_all(run_dir, args.recording, args.ros)
    elif args.command == "status" and args.all:
        status_all(run_dir)
    elif args.command == "stop" and args.all:
        stop_all(run_dir)
    elif args.command == "estimate":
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
