"""Tests of the flow of BP-001: the stages, the progress report and the runner. No GPU is needed.

    python -m pytest test_bp001_flow.py
"""

import json
import pathlib
import subprocess
import sys

import pytest
import torch
import yaml

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[2])]

from exp_run_config import Config
Config.PROJECTNAME = "BerryPicker"
import bp001_flow
from flow import setup_flow
import publish
import run_bp001


class Clock:
    now = 1000.0

    def __call__(self):
        return self.now


@pytest.fixture
def progress(tmp_path):
    return bp001_flow.Progress(tmp_path, ["Encode a A", "Probe a A", "Probe a D"],
                               {"Encode": 100, "Probe": 10, "Probe a D": 40}, Clock())


def test_stages_of_the_smoke_test():
    names = [stage[0] for stage in bp001_flow.list_stages(["A", "D"], bp001_flow.SMOKE["encoders"])]
    assert names[:2] == ["Train vgg19_ptun A", "Encode vgg19_ptun A"]
    assert names.count("Probe joints") == 1 and names[-1] == "Compare D"
    assert names.index("Compare A") < names.index("Train vgg19_ptun D")
    assert len(names) == len(set(names)) == 25


def test_stages_of_the_full_run():
    names = [stage[0] for stage in bp001_flow.list_stages(list("ABCDEF"), bp001_flow.FULL["encoders"])]
    trained = {name.split(" ")[1] for name in names if name.startswith("Train")}
    assert trained == {"vgg19_ptun", "resnet50_ptun", "vit_ptun", "vae", "vae_gan", "vq_vae"}
    # 10 encoders of images with 5 stages, pixels_randproj with 4, Compare; joints once; the trainings
    assert len(names) == len(set(names)) == 6 * (10 * 5 + 4 + 1 + 6) + 3
    assert "Inside pixels_randproj A" not in names and "Decode joints" not in names


def test_runs_of_the_full_run(tmp_path):
    """The exp/runs which the flow writes: the trainings in the camera of the set, with the seed."""
    config = Config()
    old = config.get_exprun_path(), config.get_results_path()
    settings = bp001_flow.FULL | {"image_sets": ["A", "D"]}
    split = {"training": ["training_00000"], "validation": ["validation_00000"], "testing": ["testing_00000"]}
    try:
        expruns, _, _ = setup_flow("test", bp001_flow.families(settings["encoders"]), flows_path=tmp_path)
        entries = bp001_flow.write_flow(expruns, settings, split, split, None, "Full run")
        run = lambda family, name: yaml.safe_load((expruns / family / f"{name}.yaml").read_text())
        vae = run("sensorprocessing_conv_vae_neo", "sp_vae_neo_256_256px_viewD")
        assert vae["training_data"] == [[bp001_flow.VIEWS_PACK, "training_00000", "viewD"]]
        assert vae["random_seed"] == 73017 and vae["latent_size"] == 256
        assert run("sensorprocessing_random_projection_cnn", "bp001_vgg19_untrained")["backbone_weights"] == "NONE"
        assert run("sensorprocessing_propriotuned_Vit", "vit_base_256_viewA")["output_size"] == 7
        assert run("sensorprocessing_transfer_randproj_vit", "bp001_vit_randproj")["latent_size"] == 256
        vgg = run("bp001_encoder", "vgg19_ptun_viewD")
        assert vgg["sp_run"] == "vgg19_256_viewD" and vgg["pair_set"]["testing"] == [[settings["pairs_pack"], "testing_00000", "viewD"]]
        names = [entry["name"] for entry in entries]
        assert len(names) == len(set(names)) == len(bp001_flow.list_stages(["A", "D"], settings["encoders"]))
    finally:
        config.set_exprun_path(old[0])
        config.set_results_path(pathlib.Path(old[1]).expanduser())


def test_steps_of_the_run(tmp_path):
    path = tmp_path / "steps.md"
    path.write_text("Updated 2026-12-30 16:31.\n\n| Step | What | State | Started | Finished | Time | Estimate |\n"
                    "|---|---|---|---|---|---|---|\n| 10 | labels | waiting | | | | about 3 min |\n"
                    "| 11 | pack | waiting | | | | – |\n")
    steps = run_bp001.Steps(path)
    run_bp001.run_step(steps, 10, lambda: "400 situations | all")
    assert steps.row(10)[2] == "done" and steps.row(10)[5].endswith("400 situations / all")
    assert steps.row(10)[6] == "about 3 min" and not path.read_text().startswith("Updated 2026-12-30 16:31.")
    run_bp001.run_step(steps, 10, lambda: 1 / 0)  # done: skipped
    with pytest.raises(ZeroDivisionError):
        run_bp001.run_step(steps, 11, lambda: 1 / 0)
    assert steps.row(11)[2] == "failed" and "ZeroDivisionError" in steps.row(11)[5]
    assert "| 10 | labels | done |" in publish.progress_text(tmp_path)


def test_time_left_and_a_slower_machine(progress):
    assert progress.summary()["left"] == 150
    progress.set("Encode a A", "running")
    progress.clock.now += 30
    assert progress.summary()["left"] == 120
    progress.set("Encode a A", "done", 200)  # twice the estimate
    summary = progress.summary()
    assert summary["left"] == 100 and summary["used"] == 200


def test_longer_than_expected(progress, tmp_path):
    progress.set("Encode a A", "running")
    progress.clock.now += 150
    progress.write()
    assert "longer than expected" in (tmp_path / "progress.md").read_text()
    assert progress.summary()["left"] == 50


def test_failure(progress, tmp_path, monkeypatch):
    def broken(*args):
        raise ValueError("no such image")
    monkeypatch.setattr(bp001_flow, "run_notebook", broken)
    with pytest.raises(ValueError):
        progress.runner({"name": "Encode a A"}, None, None, None)
    assert "no such image" in (tmp_path / "progress.md").read_text()
    assert json.loads((tmp_path / "progress.json").read_text())["stages"][0]["state"] == "failed"


def test_finished_stages(tmp_path):
    entry = {"notebook": "x/Probe.ipynb", "experiment": "e", "run": "r"}
    assert bp001_flow.finished_time(entry, tmp_path) is None
    path = tmp_path / "Probe_e_r.ipynb"
    for papermill, expected in (({"end_time": None, "exception": None, "duration": None}, None),
                                ({"end_time": "t", "exception": True, "duration": 3.0}, None),
                                ({"end_time": "t", "exception": None, "duration": 3.0}, 3.0)):
        path.write_text(json.dumps({"metadata": {"papermill": papermill}}))
        assert bp001_flow.finished_time(entry, tmp_path) == expected


def test_different_split_is_refused():
    split = {"training": ["training_00000"], "validation": [], "testing": ["testing_00000"],
             "_sources": {"training_00000": "a", "testing_00000": "b"}}
    bp001_flow.check_split(split, split)
    with pytest.raises(ValueError):
        bp001_flow.check_split(split, split | {"_sources": {"training_00000": "b", "testing_00000": "a"}})
    leaking = split | {"_sources": {"training_00000": "a", "testing_00000": "a"}}
    with pytest.raises(ValueError):
        bp001_flow.check_split(leaking, leaking)


def test_second_start_is_refused_and_stop(tmp_path):
    # a program which has the workspace in its command, as the flow has
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", str(tmp_path)])
    (tmp_path / "flow.pid").write_text(str(child.pid))
    with pytest.raises(RuntimeError):
        run_bp001.start(tmp_path, bp001_flow.SMOKE)
    run_bp001.stop(tmp_path)
    child.wait()
    assert run_bp001.process_of(tmp_path) is None
    with pytest.raises(RuntimeError):
        run_bp001.stop(tmp_path)


def test_publish_reconciles_with_newer_commits(tmp_path):
    def git(directory, *arguments):
        subprocess.run(["git", "-C", str(directory), *arguments], check=True, capture_output=True)
    origin, other, workspace = tmp_path / "origin.git", tmp_path / "other", tmp_path / "workspace"
    workspace.mkdir()
    git(tmp_path, "init", "--bare", "-b", "main", str(origin))
    git(tmp_path, "clone", str(origin), str(other))
    git(other, "checkout", "-b", "main")
    (other / publish.REPORT).mkdir(parents=True)
    (other / publish.REPORT / "report.md").write_text("by hand\n")
    git(other, "add", "."), git(other, "commit", "-m", "first"), git(other, "push", "origin", "main")
    progress = bp001_flow.Progress(workspace, ["Encode a A", "Compare A"], {"Encode": 1, "Compare": 1})
    progress.write()
    calls = []
    fill = lambda workspace, report_file: calls.append((report_file.parent / "results.md").write_text("results\n"))
    assert publish.publish(workspace, str(origin), fill) and not calls
    assert not publish.publish(workspace, str(origin), fill)  # nothing has changed
    # somebody else pushes while the clone of the flow is behind
    git(other, "pull", "origin", "main")
    (other / publish.REPORT / "report.md").write_text("changed by hand\n")
    git(other, "commit", "-am", "second"), git(other, "push", "origin", "main")
    progress.set("Compare A", "done", 1)
    assert publish.publish(workspace, str(origin), fill) and calls
    git(other, "pull", "origin", "main")
    assert (other / publish.REPORT / "report.md").read_text() == "changed by hand\n"
    assert (other / publish.REPORT / "results.md").exists() and (other / publish.REPORT / "progress.md").exists()


def test_stages_of_the_vq_vae_run():
    names = [stage[0] for stage in bp001_flow.list_stages(bp001_flow.VQ["image_sets"], bp001_flow.VQ["encoders"])]
    assert len(names) == len(set(names)) == 6 * (3 * 6 + 1)
    assert names[:7] == ["Train vq_vae A", "Encode vq_vae A", "Probe vq_vae A", "Change vq_vae A", "Decode vq_vae A",
                         "Inside vq_vae A", "Train vq_vae_ema A"]
    estimates = yaml.safe_load(bp001_flow.ESTIMATES.read_text())
    assert bp001_flow.estimate_of(estimates, "Train vq_vae_cosine D") == estimates["Train vq_vae D"]


def test_runs_of_the_vq_vae_run(tmp_path):
    config = Config()
    old = config.get_exprun_path(), config.get_results_path()
    split = {"training": ["training_00000"], "validation": ["validation_00000"], "testing": ["testing_00000"]}
    try:
        expruns, _, _ = setup_flow("test", bp001_flow.families(bp001_flow.VQ["encoders"]), flows_path=tmp_path)
        bp001_flow.write_flow(expruns, bp001_flow.VQ | {"image_sets": ["A"]}, split, split, None, "VQ-VAE run")
        runs = {name: yaml.safe_load((expruns / "sensorprocessing_vq_vae" / f"sp_vq_vae{name}_128_256px_viewA.yaml").read_text())
                for name in ("", "_ema", "_cosine")}
        assert runs[""]["training_data"] == runs["_ema"]["training_data"] == [[bp001_flow.VIEWS_PACK, "training_00000", "viewA"]]
        assert runs["_ema"]["codebook_update"] == "ema" and runs["_cosine"]["code_distance"] == "cosine"
        assert all(runs[name]["codebook_init"] == "kmeans" and runs[name]["dead_code_reset"] for name in ("_ema", "_cosine"))
        assert "codebook_init" not in runs[""]
        assert yaml.safe_load((expruns / "bp001_compare" / "compare_A.yaml").read_text())["flow_part"] == "VQ-VAE run"
    finally:
        config.set_exprun_path(old[0])
        config.set_results_path(pathlib.Path(old[1]).expanduser())


def test_copy_of_the_baseline(tmp_path, monkeypatch):
    """The stages of vq_vae count as finished in the new workspace, those of the variants not."""
    monkeypatch.setitem(bp001_flow.VQ, "image_sets", ["A", "D"])
    baseline, workspace = tmp_path / bp001_flow.FULL["flow_name"], tmp_path / bp001_flow.VQ["flow_name"]
    (baseline / "expruns" / "sensorprocessing_vq_vae").mkdir(parents=True)
    (baseline / "expruns" / "sensorprocessing_vq_vae" / "_defaults_sensorprocessing_vq_vae.yaml").write_text("num_codes_per_image: 2\n")
    (baseline / "executed-notebooks").mkdir()
    finished = json.dumps({"metadata": {"papermill": {"end_time": "t", "exception": None, "duration": 5.0}}})
    for s in "AD":
        (baseline / "results" / "sensorprocessing_vq_vae" / f"sp_vq_vae_128_256px_view{s}").mkdir(parents=True)
        (baseline / "results" / "sensorprocessing_vq_vae" / f"sp_vq_vae_128_256px_view{s}" / "vq_vae.pth").write_text("model")
        results = baseline / "results" / "bp001_encoder" / f"vq_vae_view{s}"
        results.mkdir(parents=True)
        for file in ("latents", "latents_demonstrations"):
            torch.save({"latents": torch.tensor([[1.0, 2.0, 1.0, 2.0], [1.0, 2.0, 3.0, 4.0]])}, results / f"{file}.pt")
        (baseline / "executed-notebooks" / f"Train_VQVAE_sensorprocessing_vq_vae_sp_vq_vae_128_256px_view{s}.ipynb").write_text(finished)
        for stage in bp001_flow.STAGES:
            (baseline / "executed-notebooks" / f"{stage}_bp001_encoder_vq_vae_view{s}.ipynb").write_text(finished)
    config = Config()
    old = config.get_exprun_path(), config.get_results_path()
    try:
        assert run_bp001.copy_baseline(workspace).startswith("12 stages of vq_vae")
        expruns, _, notebooks = setup_flow(workspace.name, bp001_flow.families(bp001_flow.VQ["encoders"]), flows_path=tmp_path)
        split = {"training": ["training_00000"], "validation": ["validation_00000"], "testing": ["testing_00000"]}
        entries = bp001_flow.write_flow(expruns, bp001_flow.VQ, split, split, None, "VQ-VAE run")
        done = {entry["name"] for entry in entries if bp001_flow.finished_time(entry, notebooks) is not None}
        assert done == {name for name, _, encoder, _ in bp001_flow.list_stages(["A", "D"], bp001_flow.VQ["encoders"])
                        if encoder == "vq_vae"}
        codebook = (workspace / "results" / "bp001_encoder" / "vq_vae_viewD" / "codebook.csv").read_text()
        assert "pair set,2,2,\"1, 2\",1.75476" in codebook  # perplexity of 3 and 1 of 4: 1.75476...
        assert (workspace / "results" / "sensorprocessing_vq_vae" / "sp_vq_vae_128_256px_viewA" / "vq_vae.pth").exists()
    finally:
        config.set_exprun_path(old[0])
        config.set_results_path(pathlib.Path(old[1]).expanduser())


def checkout(tmp_path):
    """A bare origin, the checkout of the run, and a second clone for somebody else."""
    def git(directory, *arguments):
        subprocess.run(["git", "-C", str(directory), *arguments], check=True, capture_output=True)
    origin, root, other = tmp_path / "origin.git", tmp_path / "root", tmp_path / "other"
    git(tmp_path, "init", "--bare", "-b", "main", str(origin))
    git(tmp_path, "clone", str(origin), str(root))
    git(root, "checkout", "-b", "main")
    (root / publish.REPORT).mkdir(parents=True)
    (root / publish.REPORT / "report.md").write_text("by hand\n")
    (root / publish.REPORT / publish.APPENDIX).write_text("appendix\n")
    git(root, "add", "."), git(root, "commit", "-m", "first"), git(root, "push", "origin", "main")
    git(tmp_path, "clone", str(origin), str(other))
    return git, root, other


def vq_workspace(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "steps.md").write_text(
        "Updated 2027-01-01 16:00.\n\n| Step | What | State | Started | Finished | Time | Estimate |\n|---|---|---|---|---|---|---|\n"
        + "".join(f"| {n} | step {n} | waiting | | | | – |\n" for n in range(1, 8)))
    return workspace


def test_the_writer_commits_only_its_files(tmp_path):
    git, root, other = checkout(tmp_path)
    workspace = vq_workspace(tmp_path)
    (root / publish.REPORT / "report.md").write_text("being edited\n")
    (root / "staged.md").write_text("staged\n")
    git(root, "add", "staged.md")
    fill = lambda *args: pytest.fail("no Compare has finished")
    assert publish.publish_here(workspace, fill, root)
    changed = subprocess.run(["git", "-C", str(root), "show", "--name-only", "--format=", "HEAD"], capture_output=True, text=True).stdout.split()
    assert changed == [f"{publish.REPORT}/{publish.PROGRESS_HERE}"]
    status = subprocess.run(["git", "-C", str(root), "status", "--porcelain"], capture_output=True, text=True).stdout
    assert f" M {publish.REPORT}/report.md" in status and "A  staged.md" in status
    assert "**running**" in (root / publish.REPORT / publish.PROGRESS_HERE).read_text()
    assert not list((root / publish.REPORT).glob("*.part"))
    # somebody else pushes: the run takes the newer commits with a rebase and keeps the edits which are not committed
    git(other, "pull", "origin", "main")
    (other / "elsewhere.md").write_text("other\n")
    git(other, "add", "."), git(other, "commit", "-m", "other"), git(other, "push", "origin", "main")
    run_bp001.Steps(workspace / "steps.md").set(5, state="running", started="2027-01-01 16:01")
    assert publish.publish_here(workspace, fill, root)
    git(other, "pull", "origin", "main")
    assert "| 5 | step 5 | running |" in (other / publish.REPORT / publish.PROGRESS_HERE).read_text()
    assert (root / "elsewhere.md").exists() and (root / publish.REPORT / "report.md").read_text() == "being edited\n"


def test_the_writer_undoes_a_conflict(tmp_path):
    git, root, other = checkout(tmp_path)
    workspace = vq_workspace(tmp_path)
    (other / publish.REPORT / publish.PROGRESS_HERE).write_text("by somebody else\n")
    git(other, "add", "."), git(other, "commit", "-m", "other"), git(other, "push", "origin", "main")
    with pytest.raises(subprocess.CalledProcessError):
        publish.publish_here(workspace, lambda *args: None, root)
    assert not (root / ".git" / "rebase-merge").exists() and not (root / ".git" / "rebase-apply").exists()
    assert "## The error of the last push" in (root / publish.REPORT / publish.PROGRESS_HERE).read_text()


def test_state_line_of_the_vq_vae_run(tmp_path):
    workspace = vq_workspace(tmp_path)
    steps = run_bp001.Steps(workspace / "steps.md")
    assert publish.state_line(workspace).startswith("**running**")
    steps.set(5, state="done", started="2027-01-01 16:00")
    steps.set(7, state="done", finished="2027-01-01 18:30")
    assert publish.state_line(workspace).endswith("time used 2 h 30 min.") and "**finished**" in publish.state_line(workspace)
    steps.set(6, state="failed")
    assert publish.state_line(workspace).startswith("**failed**")
