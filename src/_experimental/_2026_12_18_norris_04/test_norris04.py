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


def test_so101_select_helpers():
    import numpy as np
    import pandas as pd
    import so101_select as ss
    info = {"features": {"observation.state": {"dtype": "float32"}, "observation.images.wrist": {"dtype": "video"},
                         "observation.images.top": {"dtype": "video"}, "observation.images.side": {"dtype": "video"}}}
    assert ss.camera_of(info) == "observation.images.top"
    video = lambda *keys: {"features": {f"observation.images.{k}": {"dtype": "video"} for k in keys}}
    assert ss.camera_of(video("ego", "external_D455")) == "observation.images.external_D455"
    assert ss.camera_of(video("follower_arm", "head", "front_depth", "overhead")) == "observation.images.overhead"
    assert ss.camera_of(video("camera1")) == "observation.images.camera1" and ss.camera_of(video("ego")) is None
    rng = np.random.default_rng(0)
    scene = rng.uniform(0, 255, (64, 64))
    fixed = np.stack([scene * (0.5 + 0.1 * i) for i in range(10)])   # the same scene, the exposure changing
    fixed[:, :16] = rng.uniform(0, 255, (10, 16, 64))                  # an arm moving in a quarter
    assert 0.4 < ss.still_fraction(fixed) <= 0.8                        # the moving quarter shifts the normalization
    moving = np.stack([np.roll(scene, 5 * i, axis=1) for i in range(10)])
    assert ss.still_fraction(moving) < 0.05
    assert ss.camera_of({"features": {"observation.images.wrist": {"dtype": "video"}}}) is None
    assert ss.sheet_indices(101) == [0, 50, 100] and ss.sheet_indices(1) == [0]
    assert ss.frame_indices(4, 3) == [0, 3, 6, 9] and len(ss.frame_indices()) == 200
    jpg = ss.as_imported(np.zeros((480, 640, 3), np.uint8))
    import cv2
    assert cv2.imdecode(np.frombuffer(jpg, np.uint8), 1).shape == (256, 256, 3)
    d = pd.DataFrame({"a": [1.0, 2.0, 4.0], "b": [10.0, 20.0, 40.0]}, index=list("xyz"))
    assert np.allclose(ss.combined(d).values, [0.5, 1.0, 2.0])
    s = pd.Series(np.arange(11, dtype=float), index=[f"c{i}" for i in range(11)])
    assert ss.choose(s) == ["c1", "c3", "c5", "c7", "c9"]
    assert len(set(ss.choose(pd.Series([0.0, 0.0, 0.0, 0.0, 1.0], index=list("abcde"))))) == 5


def test_so101_features_without_projection():
    import torch
    import torch.nn.functional as F
    import so101_select as ss

    class Enc(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("projection", torch.randn(3, 5))

        def encode(self, x):
            return F.linear(x * 2, self.projection)

    enc, x = Enc(), torch.randn(4, 5)
    f = ss.features(enc, x)
    assert torch.allclose(f, x * 2) and enc.projection.shape == (3, 5)
    assert torch.allclose(F.linear(f, enc.projection), enc.encode(x))


def test_droid_fit_helpers():
    import numpy as np
    import pandas as pd
    import droid04 as dr
    assert dr.spread(100, 3) == [0, 50, 99] and dr.spread(5, 12) == [0, 1, 2, 3, 4]
    assert dr.held_out([0, 1, 2, 3, 4, 5]) == ([0, 1, 3, 4], [2, 5])
    cam = [0, 0, 0, 30, 20, 1, 0, 45]
    assert abs(np.linalg.norm(dr.view_direction(cam)) - 1) < 1e-9
    assert abs(dr.angle(cam, cam)) < 1e-6
    assert abs(dr.angle([0, 0, 0, 0, 0, 1, 0, 45], [0, 0, 0, 90, 0, 1, 0, 45]) - 90) < 1e-6
    three = pd.Series({"A": 50.0, "B": 10.0, "C": 30.0})
    assert dr.choose_labs(three) == (["B", "C", "A"], "C")
    many = pd.Series({f"L{i}": float(i) for i in range(11)})
    chosen, median = dr.choose_labs(many)
    assert chosen == ["L2", "L5", "L8"] and median == "L5"
    f = dr.droid_fields("TRI", "ext2")
    assert f["kinematics"] == "YPRPRPR" and f["lab"] == "DROID TRI"
    assert "exterior_image_2_left" in f["provenance"] and "droid-tri-ext2" in f["provenance"]


def test_import_lerobot04_spaced():
    import import_lerobot04 as il
    assert il.spaced(20) == list(range(20))
    s = il.spaced(200)
    assert len(s) == 50 and s[0] == 0 and s[-1] == 199
    entry = {"repo": "owner/set", "camera": "observation.images.top", "combined": 0.97}
    f = il.so101_fields(entry, {"features": {"observation.images.top": {"shape": [480, 640, 3]}}})
    assert f["source_resolution"] == "640x480" and f["lab"] == "owner" and f["kinematics"] == "YPPPR"
    assert "owner/set" in f["provenance"] and "calibration" in f["provenance"]


def test_a11_pairs():
    r = d4.a11_related(["droid-tri-ext1", "droid-tri-ext2"])
    seen = []
    for c in r:
        seen += [p for p in d4.family_pairs([c], r) if p not in seen]
    assert len(seen) == 18 + 6
    hubs = []
    for c in r:
        hubs += [p for p in d4.hub_edges(c, seen + hubs)]
    assert len(hubs) == 3 * 6 + 2 * 6
    assert len(seen) + len(hubs) == 54


def test_write_pack_metadata_says_video(tmp_path, monkeypatch):
    import cv2
    import numpy as np
    import yaml
    import transform_pack as tp
    src = tmp_path / "parent-pack"
    demo = src / "d0"
    demo.mkdir(parents=True)
    yaml.safe_dump({"name": "parent-pack", "cameras": {"cam": {}}}, open(src / "parent-pack.yaml", "w"))
    yaml.safe_dump({"cameras": ["cam"], "maxsteps": 2, "stored_as_images": True, "stored_as_video": False},
                   open(demo / "_metadata.yaml", "w"))
    w = cv2.VideoWriter(str(demo / "video_cam.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (tp.SIZE, tp.SIZE))
    for _ in range(2):
        w.write(np.zeros((tp.SIZE, tp.SIZE, 3), np.uint8))
    w.release()
    monkeypatch.setattr(tp, "config", lambda name: {"pack": "x/parent-pack", "camera": "cam"})
    out = tp.write_pack("parent", "child", lambda d, i: (lambda bgr, k: bgr), {}, "# test\n", packs=tmp_path)
    meta = yaml.safe_load(open(out / "d0" / "_metadata.yaml"))
    assert meta["stored_as_video"] and not meta["stored_as_images"]


def test_pass_b_packs_and_pairs():
    assert len(d4.b1_packs()) == 30 and len(d4.b7_packs()) == 15
    assert not set(d4.b1_packs()) & set(d4.a2_packs())
    twins = d4.twin_pairs()
    assert len(twins) == 24 and ("panda-twin", "so101-side-twin") in twins and ("panda-twin", "panda-twinbg") not in twins
    droid = [f"droid-{lab}-{e}" for lab in ("autolab", "tri", "iprl") for e in ("ext1", "ext2")]
    related = d4.b9_related(droid, "tri")
    assert sorted(related) == ["droid-autolab-ext1", "droid-autolab-ext2", "droid-iprl-ext1", "droid-iprl-ext2",
                               "so101-c2", "so101-c4"]
    assert len(related["so101-c2"]) == 6 and "so101-c2" not in related["so101-c2"]
    assert related["droid-iprl-ext1"] == ["panda", "droid-autolab-ext1", "droid-autolab-ext2", "droid-tri-ext1",
                                          "droid-tri-ext2", "droid-iprl-ext2"]


def test_b2_packs_and_sharp():
    import cv2
    import numpy as np
    import techniques as te
    packs = te.b2_packs()
    assert len(packs) == 50 and not {p[2] for p in packs} & {"seg"}
    assert ("panda-twinbg", "panda", "combo", "vgg19") in packs
    rng = np.random.default_rng(0)
    sharp = rng.integers(0, 256, (3, 64, 64, 3)).astype(np.uint8)
    soft = np.stack([cv2.GaussianBlur(f, (0, 0), 2.0) for f in sharp])
    assert te.sharpness(sharp) > te.sharpness(soft)
    s = te.blur_sigma(sharp, te.sharpness(soft))
    assert 1.0 <= s <= 2.5
    assert te.blur_sigma(soft, te.sharpness(sharp)) == 0.0


def test_lineup_variants():
    import os
    os.environ.setdefault("MUJOCO_GL", "egl")
    import mujoco
    import render_lineup as rl
    assert len(rl.VARIANTS) == 8
    spec = lambda a: mujoco.MjSpec.from_file(str(rl.MENAGERIE / rl.ARMS[a]))  # noqa: E731
    assert rl.materials_by_use(spec("ur5e"))[0] != "black"
    s = spec("panda")
    rl.lock("joint3")(s)
    assert len(rl.arm_joints(s.compile())) == 6
    for f, longer in ((0.8, False), (1.25, True)):
        s0, s1 = spec("panda"), spec("panda")
        rl.links(f)(s1)
        m0, m1 = s0.compile(), s1.compile()
        j = rl.arm_joints(m0)
        lo, hi = rl.limits(m0, j)
        assert (rl.reach(m1, j, lo, hi, n=200) > rl.reach(m0, j, lo, hi, n=200)) == longer
    s = spec("iiwa")
    rl.all_grey(s)
    assert all(list(g.rgba) == rl.ARM_GREY for g in s.geoms if g.contype == 0)


def test_import_oxe04_source():
    import import_oxe04 as io4
    src = io4.SOURCES["xarm7-utokyo"]
    assert src["joints"] == ("joint_state", 0, 7) and src["camera"] == "image"
    assert io4.rlds_import.step_of(src) == 1
    assert io4.FIELDS["xarm7-utokyo"]["kinematics"] == "YPRPRPR"


def test_b3_partners():
    import render_lineup as rl
    assert sorted(d4.VARIANTS) == sorted(rl.VARIANTS)
    assert d4.variant_partners("panda-lineup-grey") == ["panda-lineup", "fr3-lineup", "ur5e-lineup"]
    assert d4.variant_partners("iiwa-lineup-grey") == ["iiwa-lineup", "gen3-lineup", "sawyer-lineup"]
    assert sum(2 * len(d4.variant_partners(v)) for v in d4.VARIANTS) == 48


def _take_id(path, lock):
    import time
    import register as rg
    rg.LOCK = lock

    @rg.locked
    def take():
        n = len(path.read_text().split())
        time.sleep(0.2)
        with open(path, "a") as f:
            f.write(f"C{n:03d}\n")
    take()


def test_register_lock_gives_distinct_ids(tmp_path):
    import multiprocessing
    path = tmp_path / "ids.txt"
    path.write_text("")
    procs = [multiprocessing.Process(target=_take_id, args=(path, tmp_path / "x.lock")) for _ in range(4)]
    [p.start() for p in procs]
    [p.join() for p in procs]
    ids = path.read_text().split()
    assert len(ids) == 4 and len(set(ids)) == 4


def test_b8_pairs_13_14():
    import pandas as pd
    import make_a10
    import select_a10
    import techniques
    s, t, kind = techniques.PAIRS_B2[0]
    rows = [dict(configuration=t, split="selection", regressor="mlp", method=f"transfer-{kind}-from-{s}", rmse=0.10)]
    for tech, e in [("hist", 0.08), ("grey", 0.09), ("combo", 0.12)]:
        rows.append(dict(configuration=techniques.name(t, tech, s), split="selection", regressor="mlp",
                         method=f"transfer-{kind}-from-{s}", rmse=e))
    c = select_a10.choose_b2(pd.DataFrame(rows))
    assert list(c) == [13, 14] and c[13]["best"] == "hist" and c[13]["second"] == "grey" and c[14]["best"] is None
    a10 = {1: {"source": "a", "target": "b", "kind": "vgg19", "gains": {"hist": 0.1, "grey": 0.2}}}
    packs = make_a10.source_packs("B8", a10, c)
    assert [(p[0], p[3]) for p in packs] == [(1, "hist"), (13, "hist"), (13, "grey")]
    assert packs[1][5] == techniques.name(s, "hist", t)
    assert [p[0] for p in make_a10.source_packs("A10", a10, c)] == [1]


def test_export_predictions():
    import pandas as pd
    import torch
    import export_predictions as ep
    assert ep.run_names("control-vgg19-from-a", "b")[2] == "selfvp_control_vgg19_a_to_b_L1_s2"
    assert ep.run_names("R1-vit", "b")[0] == "selfvp_r1-vit_b_L1_s0"
    p = pd.DataFrame(dict(method=["control-vgg19-from-a", "transfer-vit-from-c"], target=["b", "b"],
                          generic=["R1-vit", "R1-vit"]))
    assert ep.needed(p) == {"b": {"control-vgg19-from-a", "transfer-vit-from-c", "R1-vit"}}
    d = {"y": torch.zeros(4, 2), "demo_index": torch.tensor([0, 0, 1, 1]), "frame_index": torch.tensor([0, 1, 0, 1]),
         "pred": {f"{k}|mlp": torch.ones(4, 2) for k in ep.KS}}
    rows = ep.frame_rows(d, "r", "m", 1)
    assert len(rows) == 8 and list(rows.joint[:2]) == [0, 1] and rows.pred_all.eq(1).all() and rows.seed.eq(1).all()
