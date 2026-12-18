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
