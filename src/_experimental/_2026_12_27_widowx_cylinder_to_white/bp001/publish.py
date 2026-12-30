"""Commit and push the progress and the results of the flow to Lotzi-Projects while it runs.

    python publish.py <workspace of the flow>      started by run_bp001.py start
    python publish.py <workspace of the run>       started by run_bp001.py all

Every 10 minutes the progress report, if it has changed; whenever a stage Compare has finished,
also the figures and the report. For the whole run, progress.md has the table of its steps and
below it the stages of the flow which runs, and the contact sheets of its design/ are copied. It works in its own clone of Lotzi-Projects, in the workspace, so
that it never touches the files which somebody is editing. If the push fails because there are newer
commits, it starts again from them and writes its results into them. It never stops the flow.
"""

import json
import pathlib
import shutil
import subprocess
import sys
import time

PERIOD = 600
REPORT = "Projects/2-Continuous/CODE-BerryPicker/reports/BP-001-latent-encoding"


def git(directory, *arguments):
    return subprocess.run(["git", "-C", str(directory), *arguments], check=True, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT).stdout.strip()


def origin_of_lotzi_projects():
    """From the settings file, which is in Lotzi-Projects."""
    from exp_run_config import Config
    return git(pathlib.Path(Config()["configpath"]).expanduser().parent, "remote", "get-url", "origin")


def workspace_of(directory):
    """The workspace of the flow: for the whole run the one which runs, or ran last."""
    path = directory / "workspace"
    if (directory / "steps.md").exists():
        return pathlib.Path(path.read_text()) if path.exists() else None
    return directory


def progress_text(directory):
    """progress.md of the report."""
    workspace = workspace_of(directory)
    flow = workspace / "progress.md" if workspace else None
    if not (directory / "steps.md").exists():
        return flow.read_text()
    text = (directory / "steps.md").read_text()
    if flow and flow.exists():
        text = text.rstrip("\n") + "\n\n## The stages of the flow\n\n" + flow.read_text().replace("# ", "### ", 1)
    return text


def finished_compares(workspace):
    if workspace is None or not (workspace / "progress.json").exists():
        return []
    stages = json.loads((workspace / "progress.json").read_text())["stages"]
    return [s["name"] for s in stages if s["name"].startswith("Compare") and s["state"] == "done"]


def message(directory):
    workspace = workspace_of(directory)
    if (directory / "steps.md").exists():
        running = [line.split("|")[1].strip() for line in (directory / "steps.md").read_text().split("\n")
                   if line.startswith("| ") and line.split("|")[3].strip() in ("running", "failed")]
        text = f"BP-001 run, step {', '.join(running) or 'none'} running"
    else:
        text = "BP-001"
    if workspace and (workspace / "progress.json").exists():
        p = json.loads((workspace / "progress.json").read_text())
        text += f": {p['workspace']}, {p['done']} of {len(p['stages'])} stages done"
    return text


def publish(directory, origin, fill_report):
    """Write the progress and the results into the newest main of GitHub, commit and push."""
    clone = directory / "Lotzi-Projects"
    if not clone.exists():
        git(directory, "clone", "--branch", "main", origin, str(clone))
    for attempt in range(5):
        # the newest commits of everybody; what could not be pushed is written again
        git(clone, "fetch", "origin", "main")
        git(clone, "reset", "--hard", "origin/main")
        report = clone / REPORT
        (report / "progress.md").write_text(progress_text(directory))
        if (directory / "design").exists():
            shutil.copytree(directory / "design", report / "design", dirs_exist_ok=True)
        if finished_compares(workspace_of(directory)):
            fill_report(workspace_of(directory), report)
        git(clone, "add", "--", REPORT)
        if not git(clone, "diff", "--cached", "--name-only"):
            return False
        git(clone, "commit", "-m", message(directory))
        try:
            git(clone, "push", "origin", "main")
            return True
        except subprocess.CalledProcessError as error:
            print("Push failed, starting again from the newest commits:", error.stdout, flush=True)
    raise ConnectionError("The push failed 5 times")


def watch(directory, origin, fill_report, is_running):
    """Until the flow, or the whole run, has ended and its last state is pushed."""
    published, last = None, 0
    while True:
        running = is_running()
        workspace = workspace_of(directory)
        if (directory / "steps.md").exists() or (workspace / "progress.json").exists():
            compares = finished_compares(workspace)
            new = compares != published and compares
            if new or time.time() - last >= PERIOD or not running:
                last = time.time()
                try:
                    if publish(directory, origin, fill_report):
                        print(time.strftime("%H:%M:%S"), "pushed", flush=True)
                    published = compares
                    if not running and not is_running():
                        return
                except (subprocess.CalledProcessError, ConnectionError) as error:
                    # for example no network: again after the next period
                    print(time.strftime("%H:%M:%S"), error, getattr(error, "stdout", ""), flush=True)
                    time.sleep(PERIOD)
        elif not running:
            return
        time.sleep(10)


def is_running(directory):
    import run_bp001
    if (directory / "steps.md").exists():
        return run_bp001.process_of(directory, "run") is not None
    return run_bp001.process_of(directory) is not None


if __name__ == "__main__":
    import run_bp001
    directory = pathlib.Path(sys.argv[1])
    watch(directory, origin_of_lotzi_projects(), run_bp001.fill_report, lambda: is_running(directory))
