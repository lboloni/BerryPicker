"""Tests of the code of Norris 04 (RULES-Norris rule 9). usage: python -m pytest test_norris04.py"""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import copy_encoders04 as ce  # noqa: E402
import driver04 as d4  # noqa: E402


def test_pairs_of_section_5():
    assert len(d4.q1_pairs()) == 10 and all(t == "al5d-sim2-close" for _, t in d4.q1_pairs())
    assert len(d4.q2_pairs()) == 22 and ("so101-up", "so101-side") not in d4.q2_pairs()
    assert sum(len(d4.cropsim_pairs(c)) for c in d4.CROPSIM) == 16


def test_units(tmp_path):
    units = d4.Units04(tmp_path, tmp_path / "out", d4.d3.SETTINGS).make()
    names = [u["name"] for u in units]
    assert names[0] == "A0-copy-encoders" and "AC-own-ur5-cropped" not in names
    assert {"AC-checkpoint", "A1-checkpoint"} <= set(names)
    assert names.index("AC-checkpoint") < names.index("A1-q1-into-al5d-sim2-close")
    assert all(len(u["needs"]) == len(set(u["needs"])) for u in units)


def test_remake_keeps_the_old_units(tmp_path, monkeypatch):
    import yaml
    (tmp_path / "units.yaml").write_text(yaml.safe_dump([{"name": "old"}]))
    assert d4.remake_units(tmp_path) is not None
    assert (tmp_path / "units.yaml.1").exists()


def test_copy(tmp_path):
    src = tmp_path / "W" / "results" / "fam" / "run_a"
    src.mkdir(parents=True)
    (src / "exprun.yaml").write_text(f"path: {tmp_path / 'W'}/x\ntime_done: 1\n")
    target = tmp_path / "T"
    assert ce.copy(src, target) == "copied"
    assert str(target) in (target / "results" / "fam" / "run_a" / "exprun.yaml").read_text()
    assert ce.copy(src, target) == "exists"
    unfinished = tmp_path / "W" / "results" / "fam" / "run_b"
    unfinished.mkdir()
    (unfinished / "exprun.yaml").write_text("path: x\n")
    assert ce.copy(unfinished, target) == "missing"


def test_a2_order():
    names = d4.a2_packs()
    assert len(names) == 63 and names[0] == "so101-side-x-zoom-2" and names[8] == "panda-x-zoom-2"
    assert "ur5-asu-x-background-2" not in names


def test_transforms_keep_size():
    import numpy as np
    import transform_pack as tp
    img = (np.random.default_rng(0).random((256, 256, 3)) * 255).astype(np.uint8)
    for f in ("zoom", "shift", "roll", "tilt", "colour", "resolution"):
        for v in tp.STRENGTHS[f]:
            out = tp.frame_function(f, v)(img, 0)
            assert out.shape == img.shape and out.dtype == np.uint8
    side, boxes = tp.occlusion_boxes(0.40, 3)
    assert len(boxes) == 2 and abs(2 * side * side / 256 ** 2 - 0.40) < 0.01
    assert tp.occlusion_boxes(0.25, 3) == tp.occlusion_boxes(0.25, 3)
    assert len(tp.all_packs()) == 93
