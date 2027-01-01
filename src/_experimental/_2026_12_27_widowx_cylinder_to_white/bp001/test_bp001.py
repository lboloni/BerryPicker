"""Tests of the measurements of BP-001, mostly on invented latents with known answers.

    python -m pytest test_bp001.py
"""

import pathlib
import shutil
import subprocess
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
        t = probes.metric_table(probes.run_probes(z, table, [64, 64], 100, 1, "A"), table)
        t = t.set_index(["fact", "metric", "probe", "control"])
        result[name] = lambda fact, metric, probe, control="none", t=t: t.loc[(fact, metric, probe, control), "value"]
    return result


@pytest.mark.parametrize("probe", probes.PROBES)
@pytest.mark.parametrize("name", ["both", "mixed"])
def test_latent_with_everything(measured, name, probe):
    m = measured[name]
    assert m("visible", "accuracy", probe) > 0.99
    assert m("position", "error_px", probe) < 6
    assert m("joints", "error_rad_elbow", probe) < 0.25


def test_mixing_changes_only_the_number_of_changed_values(table, measured):
    assert measured["both"]("position", "error_px", "linear") == pytest.approx(
        measured["mixed"]("position", "error_px", "linear"), abs=0.5)
    z = invented_latents(table)
    middle = np.searchsorted(changes.THRESHOLDS, 0.1)
    row = pairs.CHANGES.index("cylinder removed")
    few, many = (changes.run_changes(z[name], table)[1][row][middle] for name in ("both", "mixed"))
    assert few <= 3 and many > 40


@pytest.mark.parametrize("probe", probes.PROBES)
@pytest.mark.parametrize("name", ["joints", "random"])
def test_latent_without_the_cylinder(measured, name, probe):
    m = measured[name]
    assert abs(m("visible", "accuracy", probe) - 0.5) < 0.12
    assert m("position", "error_px", probe) > 0.8 * m("position", "error_px", "average")


def test_joints_and_random(measured):
    assert measured["joints"]("joints", "error_rad_elbow", "linear") < 0.01
    assert measured["joints"]("fingers_position", "error_px", "linear") < 1
    assert measured["random"]("joints", "error_rad_elbow", "linear") > 0.6


def test_shuffled_control(measured):
    # the latent has one value which separates the classes, so the shuffled probe swings with the seed: 0.35 to 0.62
    assert abs(measured["both"]("visible", "accuracy", "linear", "shuffled") - 0.5) < 0.2
    assert measured["both"]("position", "error_px", "linear", "shuffled") > 30


def test_product_is_found_only_by_the_mlp(measured):
    m = measured["product"]
    assert m("position", "error_px", "linear") > 0.8 * m("position", "error_px", "average")
    assert m("position", "error_px", "MLP") < 0.5 * m("position", "error_px", "linear")


def test_no_probe_where_the_label_does_not_change(table):
    z = invented_latents(table)["both"]
    facts = {s: set(probes.run_probes(z, table, [8, 8], 2, 1, s).fact) for s in "DEF"}
    assert facts["D"] == {"visible", "fingers_visible", "fingers_position", "joints"}
    assert facts["E"] == {"visible", "position", "joints"}
    assert facts["F"] == {"visible", "position", "joints"}


def test_size_of_the_change(table):
    lines, _ = changes.run_changes(invented_latents(table)["both"], table)
    size = lines.groupby("change")["size"].median()
    assert size["nothing"] < 0.01 < size["cylinder moved"]


def test_images_of_a_pair(table):
    t = table.reset_index(drop=True)
    joints = t[[f"joint_{n}" for n in pairs.JOINTS]].to_numpy()
    found = pairs.change_pairs(t)
    assert all(len(rows) for rows in found.values())
    for change, rows in found.items():
        a, b = t.loc[rows[:, 0]].reset_index(), t.loc[rows[:, 1]].reset_index()
        assert not (a["class"] == "partly visible").any() and not (b["class"] == "partly visible").any()
        same = np.array([pairs.same_robot(joints[i], joints[j]) for i, j in rows])
        near = np.hypot(a.high_col - b.high_col, a.high_row - b.high_row) <= pairs.POSITION_TOLERANCE
        assert same.all() == (change != "robot moved") and (change != "robot moved" or not same.any())
        if change in ("nothing", "robot moved"):
            assert ((a.visible & b.visible & near) | (~a.visible & ~b.visible)).all()
        if change == "cylinder moved":
            assert (a.visible & b.visible & ~near).all()
        if change == "cylinder removed":
            assert (~a.visible & b.visible).all()


def test_a_cut_of_D_pairs_only_at_its_own_place(table):
    t = table.reset_index(drop=True).copy()
    first = t[(t.pair == t.pair.iloc[0]) & (t.pose == 0)]
    empty, cylinder = first.index[0], first.index[2]
    t.loc[first.index, ["crop_col", "crop_row"]] = t.loc[first.index, ["high_col", "high_row"]].to_numpy() / pairs.SCALE
    t.loc[empty, ["of", "crop_col", "crop_row"]] = [cylinder, *(t.loc[cylinder, ["high_col", "high_row"]] / pairs.SCALE)]
    removed = pairs.change_pairs(t)["cylinder removed"]
    assert [empty, cylinder] in removed.tolist()
    assert not any(a == empty and b != cylinder for a, b in removed.tolist())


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
    from collect_pairs import REGIONS
    from make_views import CROP_C, project
    corners = np.array([[x, y, 0.0127] for r in REGIONS for x in r["x"] for y in r["y"]])
    center, side = CROP_C
    assert np.abs(project(corners) - center).max() < side / 2 - 5


def _drawn(points):
    """A filled mask of 2048x2048 of the convex hull of pixels of A (512)."""
    import cv2
    from scipy.spatial import ConvexHull
    hull = points[ConvexHull(points).vertices] * 4
    mask = np.zeros((2048, 2048), np.uint8)
    cv2.fillPoly(mask, [np.round(hull).astype(np.int32)], 255)
    return mask


def _cylinder(center):
    angles = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    ring = np.stack([0.014 * np.cos(angles), 0.014 * np.sin(angles), np.zeros(72)], 1)
    return np.concatenate([center + ring + [0, 0, 0.0127], center + ring - [0, 0, 0.0127]])


@pytest.fixture
def situation():
    from scipy.spatial.transform import Rotation
    # the gripper above the table, looking down and forward
    return {"gripper": [0.15, 0.0, 0.25], "gripper_orientation": Rotation.from_euler("xyz", [0, 0.9, 0]).as_quat().tolist(),
            "joints": [0] * 7, "cylinder": [0.0, 0.0, 0.0127]}


def test_three_classes(situation):
    import label_pairs
    a = label_pairs.camera_a()
    center = np.array([0.30, 0.10, 0.0127])
    whole = _drawn(a.project(_cylinder(center)))
    rows, cols = np.nonzero(whole)
    half, third = whole.copy(), whole.copy()
    half[:, int(np.median(cols)):] = 0
    third[:, int(np.quantile(cols, 1 / 3)):] = 0
    wrist = label_pairs.wrist_camera(situation["gripper"], situation["gripper_orientation"])
    wrist_mask = np.zeros((512, 512), np.uint8)
    import cv2
    from scipy.spatial import ConvexHull
    points = wrist.project(_cylinder(np.array([0.33, 0.0, 0.0127])))
    cv2.fillPoly(wrist_mask, [np.round(points[ConvexHull(points).vertices]).astype(np.int32)], 255)
    for mask, expected, ratio in ((whole, "visible", 1), (half, None, 0.5), (third, "partly visible", 1 / 3),
                                  (np.zeros_like(whole), "not visible", None)):
        sets, d, _ = label_pairs.set_labels(mask, wrist_mask, situation, a, [(a.project(center)[0], None)])
        for label in [sets[letter] for letter in "ABC"] + d:
            if expected:
                assert label["class"] == expected
            if ratio:
                assert label["pixels"] / label["whole"] == pytest.approx(ratio, abs=0.12)
    assert sets["F"]["class"] == "visible" and sets["F"]["pixels"] / sets["F"]["whole"] == pytest.approx(1, abs=0.12)


def test_labels_follow_the_mask_not_the_recorded_position(situation):
    import label_pairs
    a = label_pairs.camera_a()
    mask = _drawn(a.project(_cylinder(np.array([0.30, 0.10, 0.0127]))))
    elsewhere = {**situation, "cylinder": [0.25, -0.1, 0.0127]}
    sets, _, _ = label_pairs.set_labels(mask, np.zeros((512, 512), np.uint8), elsewhere, a, [])
    rows, cols = np.nonzero(mask)
    # pixel k of the 256x256 image covers the pixels 8k to 8k + 7 of the image of high resolution
    assert np.allclose(sets["A"]["position"], [(cols.mean() + 0.5) / 8 - 0.5, (rows.mean() + 0.5) / 8 - 0.5], atol=0.3)


def test_wrist_camera_axis(situation):
    import label_pairs
    camera = label_pairs.wrist_camera(situation["gripper"], situation["gripper_orientation"])
    point = camera.position + camera.rotation.apply([0.3, 0, 0])
    assert np.allclose(camera.project(point)[0], [256, 256])


def test_every_graph_as_pdf_and_png(tmp_path):
    subprocess.run([sys.executable, str(HERE / "invented_graphs.py"), str(tmp_path)], check=True, capture_output=True)
    names = {p.stem for p in tmp_path.glob("*.pdf")}
    assert names == {p.stem for p in tmp_path.glob("*.png")}
    assert {"presence", "position_error", "position_scatter", "position_map", "robot_pose", "fingers",
            "change_size", "changed_values", "by_image_set"} <= names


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
    report.write_report(results / "results.yaml", path)
    after = path.read_text()
    assert "![Figure 4](figures/presence.png)" in after and "| Smoke test: VGG19" in after
    assert (tmp_path / "report/figures/presence.pdf").exists()
    strip = lambda text: report.re.sub(r"(<!-- result: (?:presence|main_table|state) -->).*?(<!-- end -->)", r"\1\2", text, flags=report.re.DOTALL)
    assert strip(before) == strip(after)
    assert after.count("Waiting for the experiments") == before.count("Waiting for the experiments") - 2
    report.write_report(results / "results.yaml", path)
    assert path.read_text() == after


def test_appendix(tmp_path):
    """The appendix of the VQ-VAE is filled as the report, with its own figures."""
    shutil.copytree(REPORT, tmp_path / "report")
    results = tmp_path / "compare"
    results.mkdir()
    for extension in ("pdf", "png"):
        (results / f"presence.{extension}").write_text("graph")
    table = {"table": "| a |\n|---|\n| 1 |", "caption": "All.", "source": "x"}
    (results / "results.yaml").write_text(report.yaml.dump({
        "results": {"presence": {"files": ["presence"], "caption": "Presence.", "source": "VQ-VAE run"},
                    "main_table": table, "codebook": table},
        "state": {"VQ-VAE run": "running, finished: A"}}))
    path = tmp_path / "report" / "BP-001-appendix-vq-vae.md"
    before = path.read_text()
    report.write_report(results / "results.yaml", path, "appendix-vq-vae-figures")
    after = path.read_text()
    assert "![Figure A2](appendix-vq-vae-figures/presence.png)" in after and "*Table A1: All. x.*" in after
    assert "| VQ-VAE run: `vq_vae` copied from the full run" in after and "| running, finished: A |" in after
    assert (tmp_path / "report/appendix-vq-vae-figures/presence.pdf").exists()
    assert after.count("Waiting for the experiments") == before.count("Waiting for the experiments") - 3
    assert (tmp_path / "report" / "BP-001-latent-encoding.md").read_text() == (REPORT / "BP-001-latent-encoding.md").read_text()


def test_codebook_use():
    from codebook import codebook_use
    a, b, c = [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]
    latents = torch.tensor([a + b, a + a, c + b, a + b])  # 2 places of 2 values
    use = codebook_use(latents, 2)
    assert use["images"] == 4 and use["codes used"] == 3 and use["codes used at each place"] == "2, 2"
    assert use["different latents"] == 3
    p = np.array([4, 3, 1]) / 8  # a, b, c over the 8 places
    assert np.isclose(use["perplexity"], np.exp(-(p * np.log(p)).sum()))
    assert codebook_use(torch.tensor([a + a] * 5), 2)["perplexity"] == 1.0
