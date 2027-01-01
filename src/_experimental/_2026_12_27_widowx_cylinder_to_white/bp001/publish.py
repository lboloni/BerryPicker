"""Commit and push the progress and the results of the flow to Lotzi-Projects while it runs.

    python publish.py <workspace of the flow>      started by run_bp001.py start
    python publish.py <workspace of the run>       started by run_bp001.py all
    python publish.py --here <workspace>           started by run_bp001.py start --vq

Every 10 minutes the progress report, if it has changed; whenever a stage Compare has finished,
also the figures and the report. For the whole run, progress.md has the table of its steps and
below it the stages of the flow which runs, and the contact sheets of its design/ are copied. It works in its own clone of Lotzi-Projects, in the workspace, so
that it never touches the files which somebody is editing. If the push fails because there are newer
commits, it starts again from them and writes its results into them. It never stops the flow.

With --here, for the run of the VQ-VAE (PLAN-BP-001-vq-vae-collapse §8): the progress into
progress-vq-vae.md and the results into the appendix, in the current checkout of Lotzi-Projects, without
a clone. Only these files are committed; if the push is refused, the commits of GitHub are taken with a
rebase, and if the rebase has a conflict it is undone and the error is written into the progress file.
"""

import json
import pathlib
import re
import shutil
import subprocess
import sys
import time

import yaml

PERIOD = 600
REPORT = "Projects/2-Continuous/CODE-BerryPicker/reports/BP-001-latent-encoding"
REPORT_FILE = "BP-001-latent-encoding.md"
PROGRESS_HERE, APPENDIX, APPENDIX_FIGURES = "progress-vq-vae.md", "BP-001-appendix-vq-vae.md", "appendix-vq-vae-figures"
HEADER_HERE = ("# BP-001: the VQ-VAE without collapse, progress\n\nThe steps of [PLAN-BP-001-vq-vae-collapse.md]"
               "(design/PLAN-BP-001-vq-vae-collapse.md) §9. Steps 1 to 4 are written by the agent, 5 to 7 by the run.")


def git(directory, *arguments):
    return subprocess.run(["git", "-C", str(directory), *arguments], check=True, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT).stdout.strip()


def lotzi_projects():
    """The checkout of the settings file, which is in Lotzi-Projects."""
    from exp_run_config import Config
    return pathlib.Path(git(pathlib.Path(Config()["configpath"]).expanduser().parent, "rev-parse", "--show-toplevel"))


def origin_of_lotzi_projects():
    return git(lotzi_projects(), "remote", "get-url", "origin")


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


def last_compare(workspace):
    """results.yaml of the last finished stage Compare."""
    finished = finished_compares(workspace)[-1].split(" ")[1]
    files = [f for f in (workspace / "results" / "bp001_compare").glob("*/results.yaml") if f.parent.name.endswith(finished)]
    return max(files, key=lambda f: len(f.parent.name))


def message(directory, name="BP-001 run"):
    workspace = workspace_of(directory)
    if (directory / "steps.md").exists():
        running = [line.split("|")[1].strip() for line in (directory / "steps.md").read_text().split("\n")
                   if line.startswith("| ") and line.split("|")[3].strip() in ("running", "failed")]
        text = f"{name}, step {', '.join(running) or 'none'} running"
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
            fill_report(workspace_of(directory), report / REPORT_FILE)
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


def clock_of(text):
    """The seconds of a time of steps.md, 2027-01-01 16:24."""
    return time.mktime(time.strptime(text, "%Y-%m-%d %H:%M"))


def state_line(directory):
    """Running, finished or failed; the time used since the start of step 5, the time left and the end."""
    from flow import format_duration
    rows = {cells[0]: cells for cells in ([cell.strip() for cell in line.strip().strip("|").split("|")]
                                          for line in (directory / "steps.md").read_text().split("\n")
                                          if re.match(r"\| \d+ \|", line))}
    workspace = workspace_of(directory)
    p = json.loads((workspace / "progress.json").read_text()) if workspace and (workspace / "progress.json").exists() else None
    if any(row[2] == "failed" for row in rows.values()) or (p and p["error"]):
        state = "failed"
    else:
        state = "finished" if rows["7"][2] == "done" else "running"
    now = time.time()
    line = f"**{state}**, updated {time.strftime('%Y-%m-%d %H:%M', time.localtime(now))}"
    if rows["5"][3]:
        end = clock_of(rows["7"][4]) if rows["7"][2] == "done" else now
        line += f"; time used {format_duration(end - clock_of(rows['5'][3]))}"
    if p and state == "running":
        line += (f"; time left about {format_duration(p['left'])}, finished about "
                 f"{time.strftime('%H:%M', time.localtime(now + p['left']))}")
    return line + "."


def progress_here(directory, error=None):
    """progress-vq-vae.md: the state in one line, the steps, the results so far, the stages of the flow, and
    the error of the last push."""
    workspace = workspace_of(directory)
    parts = [HEADER_HERE, state_line(directory), "## The steps\n\n" + (directory / "steps.md").read_text().strip()]
    compares = finished_compares(workspace)
    if compares:
        codebook = yaml.safe_load(last_compare(workspace).read_text())["results"]["codebook"]["table"]
        parts.append(f"## The results so far\n\nImage sets {', '.join(c.split(' ')[1] for c in compares)}, in "
                     f"[the appendix]({APPENDIX}). The use of the codebook:\n\n{codebook.strip()}")
    else:
        parts.append(f"## The results so far\n\nNone yet; they go into [the appendix]({APPENDIX}).")
    if workspace and (workspace / "progress.md").exists():
        parts.append("## The stages of the flow\n\n" + (workspace / "progress.md").read_text().replace("# ", "### ", 1).strip())
    if error:
        parts.append(f"## The error of the last push\n\n```text\n{error}\n```")
    return "\n\n".join(parts) + "\n"


def write_text(path, text):
    part = path.with_name(path.name + ".part")
    part.write_text(text)
    part.replace(path)  # nobody reads half a file


def publish_here(directory, fill_report, root):
    """Write the progress and the appendix into the checkout root, commit only them and push."""
    report = root / REPORT
    write_text(report / PROGRESS_HERE, progress_here(directory))
    if finished_compares(workspace_of(directory)):
        fill_report(workspace_of(directory), report / APPENDIX, APPENDIX_FIGURES)
    paths = [f"{REPORT}/{name}" for name in (PROGRESS_HERE, APPENDIX, APPENDIX_FIGURES) if (report / name).exists()]
    git(root, "add", "--", *paths)
    if not git(root, "diff", "--cached", "--name-only", "--", *paths):
        return False
    try:
        git(root, "commit", "-m", message(directory, "BP-001 VQ-VAE run"), "--", *paths)
        try:
            git(root, "push", "origin", "main")
        except subprocess.CalledProcessError:
            try:
                git(root, "pull", "--rebase", "--autostash", "origin", "main")
            except subprocess.CalledProcessError:
                if (root / ".git" / "rebase-merge").exists() or (root / ".git" / "rebase-apply").exists():
                    git(root, "rebase", "--abort")
                raise
            git(root, "push", "origin", "main")
    except subprocess.CalledProcessError as error:
        write_text(report / PROGRESS_HERE, progress_here(directory, f"{time.strftime('%H:%M')} {error}\n{error.stdout}"))
        raise
    return True


def watch(directory, push, is_running):
    """Until the flow, or the whole run, has ended and its last state is pushed. push() writes, commits and
    pushes; it returns whether it pushed."""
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
                    if push():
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
    if sys.argv[1] == "--here":
        directory, root = pathlib.Path(sys.argv[2]), lotzi_projects()
        push = lambda: publish_here(directory, run_bp001.fill_report, root)
    else:
        directory, origin = pathlib.Path(sys.argv[1]), origin_of_lotzi_projects()
        push = lambda: publish(directory, origin, run_bp001.fill_report)
    watch(directory, push, lambda: is_running(directory))
