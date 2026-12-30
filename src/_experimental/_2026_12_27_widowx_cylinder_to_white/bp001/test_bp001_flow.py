"""Tests of the flow of BP-001: the stages, the progress report and the runner. No GPU is needed.

    python -m pytest test_bp001_flow.py
"""

import json
import pathlib
import subprocess
import sys

import pytest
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
    assert trained == {"vgg19_ptun", "resnet50_ptun", "vit_ptun", "vae", "vae_gan", "vq_vae", "act_resnet18"}
    # 12 encoders of images with 5 stages, pixels_randproj with 4, Compare; joints once; the trainings
    assert len(names) == len(set(names)) == 6 * (12 * 5 + 4 + 1 + 7) + 3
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
        act = run("robot_controller_training", "trec_act_widowx_viewA")
        assert act["validation_data"] == [[bp001_flow.VIEWS_PACK, "validation_00000", "viewA"]] and act["random_seed"] == 73017
        assert run("bp001_encoder", "act_resnet18_viewA")["act_run"] == "trec_act_widowx_viewA"
        assert run("bp001_encoder", "resnet18_randproj_viewA")["act_run"] is None
        assert run("sensorprocessing_random_projection_cnn", "bp001_vgg19_untrained")["backbone_weights"] == "NONE"
        assert run("sensorprocessing_propriotuned_Vit", "vit_base_256_viewA")["output_size"] == 7
        assert run("sensorprocessing_transfer_randproj_vit", "bp001_vit_randproj")["latent_size"] == 256
        vgg = run("bp001_encoder", "vgg19_ptun_viewD")
        assert vgg["sp_run"] == "vgg19_256_viewD" and vgg["pair_set"]["testing"] == [[settings["pairs_pack"], "testing_00000", "viewD"]]
        names = [entry["name"] for entry in entries]
        assert len(names) == len(set(names)) == len(bp001_flow.list_stages(["A", "D"], settings["encoders"]))
        train, = [entry for entry in entries if entry["name"] == "Train act_resnet18 D"]
        assert train["notebook"].endswith("Train_RCCO.ipynb") and train["run"] == "trec_act_widowx_viewD"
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
        run_bp001.start(tmp_path, bp001_flow.SMOKE, True)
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
    fill = lambda workspace, directory: calls.append((directory / "results.md").write_text("results\n"))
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
