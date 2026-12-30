"""Commit and push the progress and the results of the flow to Lotzi-Projects while it runs.

    python publish.py <workspace of the flow>      started by run_bp001.py start

Every 10 minutes the progress report, if it has changed; whenever a stage Compare has finished,
also the figures and the report. It works in its own clone of Lotzi-Projects, in the workspace, so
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


def finished_compares(workspace):
    stages = json.loads((workspace / "progress.json").read_text())["stages"]
    return [s["name"] for s in stages if s["name"].startswith("Compare") and s["state"] == "done"]


def publish(workspace, origin, fill_report):
    """Write the progress and the results into the newest main of GitHub, commit and push."""
    clone = workspace / "Lotzi-Projects"
    if not clone.exists():
        git(workspace, "clone", "--branch", "main", origin, str(clone))
    for attempt in range(5):
        # the newest commits of everybody; what could not be pushed is written again
        git(clone, "fetch", "origin", "main")
        git(clone, "reset", "--hard", "origin/main")
        directory = clone / REPORT
        shutil.copy2(workspace / "progress.md", directory)
        if finished_compares(workspace):
            fill_report(workspace, directory)
        git(clone, "add", "--", REPORT)
        if not git(clone, "diff", "--cached", "--name-only"):
            return False
        p = json.loads((workspace / "progress.json").read_text())
        git(clone, "commit", "-m", f"BP-001: {p['workspace']}, {p['done']} of {len(p['stages'])} stages done")
        try:
            git(clone, "push", "origin", "main")
            return True
        except subprocess.CalledProcessError as error:
            print("Push failed, starting again from the newest commits:", error.stdout, flush=True)
    raise ConnectionError("The push failed 5 times")


def watch(workspace, origin, fill_report, is_running):
    """Until the flow has ended and its last state is pushed."""
    published, last = None, 0
    while True:
        running = is_running()
        if (workspace / "progress.json").exists():
            compares = finished_compares(workspace)
            new = compares != published and compares
            if new or time.time() - last >= PERIOD or not running:
                last = time.time()
                try:
                    if publish(workspace, origin, fill_report):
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


if __name__ == "__main__":
    import run_bp001
    workspace = pathlib.Path(sys.argv[1])
    watch(workspace, origin_of_lotzi_projects(), run_bp001.fill_report, lambda: run_bp001.process_of(workspace) is not None)
