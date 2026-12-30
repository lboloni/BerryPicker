"""Tests of the measurements of BP-001, mostly on invented latents with known answers.

    python -m pytest test_bp001.py
"""

import pathlib
import shutil
import sys

import numpy as np
import pytest
import torch

HERE = pathlib.Path(__file__).resolve().parent
SRC = HERE.parents[2]
sys.path[:0] = [str(HERE), str(SRC), str(HERE.parent / "views")]

from exp_run_config import Config
Config.PROJECTNAME = "BerryPicker"
import changes
import decoder
from invented import invented_latents, invented_table
import pairs
import probes
import report

REPORT = SRC.parents[1] / "Lotzi-Projects/Projects/2-Continuous/CODE-BerryPicker/reports/BP-001-latent-encoding"


@pytest.fixture(scope="module")
def table():
    return invented_table(pairs=5)


@pytest.fixture(scope="module")
def measured(table):
    """latent -> function(fact, metric, probe, control) -> value"""
    result = {}
    for name, z in invented_latents(table).items():
        t = probes.metric_table(probes.run_probes(z, table, [64, 64], 100, 1), table)
        t = t.set_index(["fact", "metric", "probe", "control"])
        result[name] = lambda fact, metric, probe, control="none", t=t: t.loc[(fact, metric, probe, control), "value"]
    return result


@pytest.mark.parametrize("probe", probes.PROBES)
@pytest.mark.parametrize("name", ["both", "mixed"])
def test_latent_with_everything(measured, name, probe):
    m = measured[name]
    assert m("presence", "accuracy", probe) > 0.99
    assert m("place", "error_mm", probe) < 8
    assert m("joints", "error_rad_elbow", probe) < 0.25


def test_mixing_changes_only_the_number_of_changed_values(table, measured):
    assert measured["both"]("place", "error_mm", "linear") == pytest.approx(
        measured["mixed"]("place", "error_mm", "linear"), abs=0.5)
    z = invented_latents(table)
    middle = np.searchsorted(changes.THRESHOLDS, 0.1)
    row = pairs.CHANGES.index("cylinder removed")
    few, many = (changes.run_changes(z[name], table)[1][row][middle] for name in ("both", "mixed"))
    assert few <= 3 and many > 40


@pytest.mark.parametrize("probe", probes.PROBES)
@pytest.mark.parametrize("name", ["joints", "random"])
def test_latent_without_the_cylinder(measured, name, probe):
    m = measured[name]
    assert abs(m("presence", "accuracy", probe) - 0.5) < 0.12
    assert m("place", "error_mm", probe) > 0.8 * m("place", "error_mm", "average")


def test_joints_and_random(measured):
    assert measured["joints"]("joints", "error_rad_elbow", "linear") < 0.01
    assert measured["random"]("joints", "error_rad_elbow", "linear") > 0.6


def test_shuffled_control(measured):
    assert abs(measured["both"]("presence", "accuracy", "linear", "shuffled") - 0.5) < 0.12
    assert measured["both"]("place", "error_mm", "linear", "shuffled") > 50


def test_product_is_found_only_by_the_mlp(measured):
    m = measured["product"]
    assert m("place", "error_mm", "linear") > 0.8 * m("place", "error_mm", "average")
    assert m("place", "error_mm", "MLP") < 0.5 * m("place", "error_mm", "linear")


def test_size_of_the_change(table):
    lines, _ = changes.run_changes(invented_latents(table)["both"], table)
    size = lines.groupby("change")["size"].median()
    assert size["nothing"] < 0.01 < size["cylinder moved"]


def test_images_of_a_pair(table):
    t = table.reset_index(drop=True)
    joints = [f"joint_{n}" for n in pairs.JOINTS]
    for change, rows in pairs.change_pairs(t).items():
        a, b = t.loc[rows[:, 0]].reset_index(), t.loc[rows[:, 1]].reset_index()
        same_joints = np.isclose(a[joints], b[joints]).all(1)
        same_place = np.isclose(a[["x", "y"]], b[["x", "y"]]).all(1)
        assert same_joints.all() == (change != "robot moved")
        if change == "robot moved":
            assert same_place.all() and not same_joints.any()
        if change == "cylinder moved":
            assert not same_place.any()
        assert (a.present != b.present).all() == (change == "cylinder removed")


def test_error_of_the_decoded_image():
    target = torch.zeros((2, 3, 256, 256))
    decoded = target.clone()
    decoded[1] = 0.1
    assert decoder.psnr(decoded, target) == pytest.approx([100, 20])


def test_moving_crops_are_centered():
    from make_views import SCALE, crop, project
    from scipy.spatial.transform import Rotation  # noqa: F401
    for point in ([0.3, -0.1, 0.0127], [0.25, 0.1, 0.1]):
        column, row = project(np.array([point]))[0]
        image = np.zeros((2048, 2048, 3), np.uint8)
        image[round(row * SCALE), round(column * SCALE)] = 255
        found = np.argwhere(crop(image, (column, row), 64)[..., 0])
        assert np.abs(found.mean(0) - 128).max() <= 1


def test_all_places_are_inside_C():
    from make_views import CROP_C, project
    corners = np.array([[x, y, 0.0127] for (x0, x1), (y0, y1) in probes.REGIONS for x in (x0, x1) for y in (y0, y1)])
    center, side = CROP_C
    assert np.abs(project(corners) - center).max() < side / 2 - 5


def test_report(tmp_path):
    shutil.copytree(REPORT, tmp_path / "report")
    results = tmp_path / "compare"
    results.mkdir()
    for extension in ("pdf", "png"):
        (results / f"presence.{extension}").write_text("graph")
    entry = {"files": ["presence"], "caption": "Presence.", "source": "Smoke test"}
    (results / "results.yaml").write_text(report.yaml.dump({
        "results": {"presence": entry, "main_table": {"table": "| a |\n|---|\n| 1 |", "caption": "All.", "source": "x"}},
        "state": {"Smoke test": "done"}}))
    path = tmp_path / "report" / "BP-001-latent-encoding.md"
    before = path.read_text()
    report.write_report(results / "results.yaml", tmp_path / "report")
    after = path.read_text()
    assert "![Figure 4](figures/presence.png)" in after and "| Smoke test: VGG19" in after
    assert (tmp_path / "report/figures/presence.pdf").exists()
    strip = lambda text: report.re.sub(r"(<!-- result: (?:presence|main_table|state) -->).*?(<!-- end -->)", r"\1\2", text, flags=report.re.DOTALL)
    assert strip(before) == strip(after)
    assert after.count("Waiting for the experiments") == before.count("Waiting for the experiments") - 2
    report.write_report(results / "results.yaml", tmp_path / "report")
    assert path.read_text() == after
