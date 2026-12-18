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
    assert all(len(tp.occlusion_boxes(p, s)[1]) == 2 for p in (0.1, 0.25, 0.4) for s in range(60))
    assert len(tp.all_packs()) == 93


def test_split2_order():
    import split2
    names = [f"d{i:02d}" for i in range(10)]
    order = split2.new_order(names)
    assert sorted(order) == names and order[4:8] == names[:4]
    assert not set(order[8:]) & set(names[8:]) and set(order[8:]) <= set(names[4:8])
    assert len(d4.E0_PAIRS) == 18 and all(c in d4.E0_CONFIGS for p in d4.E0_PAIRS for c in p)


def test_techniques():
    import numpy as np
    import techniques as te
    assert len(te.a4_packs()) == 50 and te.a4_packs()[0][2] == "reframe"
    m = te.reframe_matrix([0.25, 0.25, 0.75, 0.75], [0.0, 0.0, 0.25, 0.25])
    assert np.allclose(m @ [64, 64, 1], [0, 0]) and np.allclose(m @ [192, 192, 1], [64, 64])
    rng = np.random.default_rng(0)
    a = rng.integers(0, 128, (4, 8, 8, 3)).astype(np.uint8)
    b = rng.integers(128, 256, (4, 8, 8, 3)).astype(np.uint8)
    assert te.apply_lut(a[0], te.lut(a, b)).min() >= 120


def test_lineup_walk():
    import render_lineup as rl
    w = rl.walk(6, 0, 200)
    assert w.shape == (200, 6) and abs(w).max() <= 1 and (rl.walk(6, 0, 200) == w).all()
    import numpy as np
    pos, xy, h = rl.camera_pose(1.0)
    assert np.isclose(np.degrees(np.arcsin((pos[2] - 0.5) / np.linalg.norm(pos - [0, 0, 0.5]))), rl.ELEVATION)


def test_twin_frame():
    import numpy as np
    import render_twin as rt

    class Fake:
        def set_pose(self, q): self.q = q
        def angles(self, label, offsets): return label
        def colors(self, size, aspect):
            ids = -np.ones((size, size), int)
            ids[:10, :10] = 3
            return np.zeros((size, size, 3), np.uint8), ids
    out = rt.twin_frame(Fake(), {"aspect": 1.0}, None, [0], np.full((256, 256, 3), 255, np.uint8))
    assert (out[:10, :10] == 0).all() and (out[20:] == 255).all()


def test_dream_selection():
    import import_dream as idr
    files = [(i, i) for i in range(12000)]
    demos, how = idr.synthetic_demos(files)
    assert how["every_kth"] == 2 and sum(map(len, demos)) == 5000 and all(len(d) == 100 for d in demos)
    demos, how = idr.sequence_demos([(i, i) for i in range(5944)])
    assert len(demos) == 10 and sum(map(len, demos)) == 59 * 90
    assert sorted(b for v in how["assignment"].values() for b in v) == list(range(59))
    demos, how = idr.sequence_demos([(i, i) for i in range(32315)])
    assert how["every_kth_block"] == 6 and 4500 < sum(map(len, demos)) < 5000


def test_family_tiers():
    import driver04 as d
    assert len(d.family_pairs(d.A8_NEW, {c: d.PANDA_FAMILY for c in d.A8_NEW})) == 24
    pairs = d.family_pairs(list(d.A6_REAL), d.A6_REAL)
    assert len(pairs) == 8 and ("aloha-sim", "aloha-high") in pairs
    assert len(d.hub_edges("panda-azure", pairs)) == 8 and len(d.hub_edges("panda-twinbg", pairs)) == 6


def test_select_a10():
    import pandas as pd
    import select_a10 as sa
    import techniques
    s, t, kind = techniques.PAIRS[0]
    row = dict(split="selection", regressor="mlp")
    old = pd.DataFrame([dict(row, configuration=t, method=f"control-{kind}-from-{s}", rmse=0.20)])
    new = pd.DataFrame([dict(row, configuration=techniques.name(t, "hist", s), method=f"control-{kind}-from-{s}", rmse=0.15),
                        dict(row, configuration=techniques.name(t, "grey", s), method=f"control-{kind}-from-{s}", rmse=0.18),
                        dict(row, configuration=techniques.name(t, "grey", s), method=f"control-{kind}-from-{s}", rmse=0.10,
                             split="test")])
    c = sa.choose(old, new)[1]
    assert c["best"] == "hist" and c["second"] == "grey" and abs(c["gains"]["hist"] - 0.05) < 1e-9


def test_a10_packs():
    import make_a10
    choice = {1: {"source": "al5d-sim2-close", "target": "al5d-real", "kind": "vgg19",
                  "gains": {"seg": 0.05, "hist": 0.02, "grey": -0.01}},
              2: {"source": "franka-toto", "target": "panda", "kind": "ft-vgg19", "gains": {}}}
    a10 = make_a10.source_packs("A10", choice)
    assert a10 == [(1, "al5d-sim2-close", "al5d-real", "hist", "vgg19", "al5d-sim2-close-t-hist-for-al5d-real")]
    assert make_a10.source_packs("B8", choice)[0][3] == "grey"


def test_pair_table_helpers():
    import pandas as pd
    import pair_table as pt
    t = pd.DataFrame({"configuration": ["panda", "panda", "panda-x-zoom-2"],
                      "method": ["R1-vgg19", "transfer-vgg19-from-al5d-real", "control-ft-vit-from-panda"]})
    assert pt.measured(t) == [("al5d-real", "panda"), ("panda", "panda-x-zoom-2")]
    reg = {"panda": "base", "panda-x-zoom-2": "E1", "al5d-real": "base"}
    assert pt.experiment("panda", "panda-x-zoom-2", reg) == "E1" and pt.experiment("panda-x-zoom-2", "panda", reg) == "E1"


def test_map_all_placement():
    import sys
    import numpy as np
    import pandas as pd
    sys.path.insert(0, str(__import__("pathlib").Path.home() / "WORK/our_papers/paper-RAS2027-ProprioTransfer/analysis"))
    import map_all as m
    anchors = [np.array(v, float) for v in ([0, 0], [1, 0], [0, 1], [1, 1])]
    z = np.array([0.3, 0.4])
    x, s = m.place_one([(q, float(np.hypot(*(q - z)))) for q in anchors], 0.0)
    assert np.allclose(x, z, atol=1e-3) and s < 1e-3
    prev = pd.DataFrame({"x": [0, 1, 0, 1.], "y": [0, 0, 1, 1.]}, index=list("abcd"))
    x2 = m.procrustes(prev.values @ np.array([[0, -1], [1, 0.]]) * 2 + 5, list("abcd"), prev)
    assert np.allclose(x2, prev.values, atol=1e-9)
    assert m.components(np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]])) == [[0, 1], [2]]


def test_manifest_size():
    import manifest
    assert manifest.size(__import__("pathlib").Path("/nonexistent/x")) == "absent"
    assert manifest.size(__import__("pathlib").Path(__file__)).endswith(("K", "M"))


def test_so101_judge():
    import so101_screen as s
    feats = {"observation.state": {"names": [j + ".pos" for j in s.JOINTS]},
             "observation.images.front": {"dtype": "video"}}
    info = {"robot_type": "so101_follower", "codebase_version": "v3.0", "total_episodes": 30, "features": feats}
    assert s.judge("a/b", [], "mit", info) == ("pass", False)
    assert s.judge("a/b_sim", [], "mit", info)[0] == "a simulation"
    assert s.judge("a/b", [], "", info)[0].startswith("licence")
    wrist = dict(info, features={**{k: v for k, v in feats.items() if k != "observation.images.front"},
                                 "observation.images.wrist": {"dtype": "video"}})
    assert s.judge("a/b", [], "mit", wrist)[0].startswith("no third-person")
    assert s.judge("a/b", [], "mit", dict(info, total_episodes=5))[0] == "5 episodes"
