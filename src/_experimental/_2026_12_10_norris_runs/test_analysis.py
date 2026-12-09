"""Tests of the analysis scripts of PLAN-Norris-2026-12-09 (W9), on synthetic tables and
workspaces; report_norris also on the smoke workspace, if it is there.

Run from the BerryPicker root:
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 <venv>/bin/python -m pytest src/_experimental/_2026_12_10_norris_runs
"""
import pathlib
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch
import yaml

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import analyze_latents  # noqa: E402
import bootstrap  # noqa: E402
import calibrate  # noqa: E402
import choose_own  # noqa: E402
import collect  # noqa: E402
import distance  # noqa: E402
import gates  # noqa: E402
import per_dimension  # noqa: E402

SMOKE = pathlib.Path("/mnt/vm_external_10TB/robi/berry_things/BerryPicker-Flows/Norris_02_presmoke")
DIMS = ["a", "b"]


def rows(config, method, errors, level="L1", split="test", regressor="mlp", k_all=True, k=59, sp_run="",
         run=None, robot_run="r"):
    """table rows: errors[seed] is the RMSE of every dimension; at K = all, k is the number of
    training frames, as in results.csv"""
    return [{"configuration": config, "level": level, "method": method, "seed": seed, "k": k, "k_all": k_all,
             "regressor": regressor, "dimension": d, "rmse": e, "split": split, "sp_run": sp_run,
             "run": run or f"{method}_{config}_s{seed}", "pair": "", "variant": "", "robot_run": robot_run}
            for seed, e in enumerate(errors) for d in DIMS]


def table(*parts):
    return pd.DataFrame([r for part in parts for r in part])


def write_stage(workspace, run, target, method, seeds_err, n=200, demos=4, rng=None):
    """a regressor stage with results.csv, exprun.yaml and predictions.pt; the prediction error
    of every frame is seeds_err (one stage per seed: here seed 0 only)"""
    rng = rng or np.random.default_rng(0)
    directory = pathlib.Path(workspace, "results", collect.FAMILY, run)
    directory.mkdir(parents=True)
    config, level = target.rsplit("_", 1)
    seed = int(run.rsplit("_s", 1)[1])
    pd.DataFrame([{"target": target, "method": method, "regressor": r, "seed": seed, "k": 59, "k_all": True,
                   "joint": d, "rmse": seeds_err, "rmse_physical": seeds_err, "unit": "u", "sp_run": "x"}
                  for r in ("mlp", "mean", "median") for d in DIMS]).to_csv(directory / "results.csv", index=False)
    yaml.safe_dump({"target": target, "method": method, "robot_run": "r"}, open(directory / "exprun.yaml", "w"))
    y = torch.tensor(rng.random((n, 2)), dtype=torch.float32)
    noise = torch.tensor(rng.normal(0, seeds_err, (n, 2)), dtype=torch.float32)
    torch.save({"y": y, "demo_index": torch.arange(n) // (n // demos), "frame_index": torch.arange(n) % (n // demos),
                "pred": {"all|mlp": y + noise, "all|mean": y * 0 + 0.5, "all|median": y * 0 + 0.5}}, directory / "predictions.pt")


class TestCollect(unittest.TestCase):
    def test_missing_seed_is_incomplete(self):
        with tempfile.TemporaryDirectory() as w:
            for seed in range(3):
                write_stage(w, f"selfvp_r1-vgg19_so101-side_L1_s{seed}", "so101-side_L1", "R1-vgg19", 0.1)
            for seed in range(2):
                write_stage(w, f"selfvp_vgg19_so101-side_L1_s{seed}", "so101-side_L1", "vgg19", 0.1)
            t = collect.collect(w)
            missing = collect.incomplete(t)
            self.assertEqual(set(missing["method"]), {"vgg19"})
            self.assertEqual(set(t["class"]), {"G", "F", "-"})
            self.assertEqual(len(t[t["method"] == "mean"]), 3 * len(DIMS))   # once per seed, not per stage


class TestBootstrap(unittest.TestCase):
    def runs(self, err, seeds=3, n=300):
        rng = np.random.default_rng(1)
        y = rng.random((n, 2))
        demo, frame = np.arange(n) // 100, np.arange(n) % 100
        return [(y, y + rng.normal(0, err, y.shape), demo, frame) for _ in range(seeds)]

    def test_identical_and_half(self):
        a = self.runs(0.1)
        same = bootstrap.compare(a, a)
        self.assertAlmostEqual(same["ratio"], 1.0)
        self.assertTrue(same["low"] <= 1 <= same["high"])
        self.assertFalse(same["beats"])
        half = [(y, y + (p - y) / 2, d, f) for y, p, d, f in a]
        better = bootstrap.compare(half, a)
        self.assertAlmostEqual(better["ratio"], 0.5)
        self.assertLess(better["high"], 1)
        self.assertTrue(better["beats"])

    def test_blocks(self):
        blocks = bootstrap.block_ids([0] * 120 + [1] * 30, list(range(120)) + list(range(30)))
        self.assertEqual(len(set(blocks)), 4)                      # 50 + 50 + 20, and 30

    def test_estimable(self):
        self.assertTrue(bootstrap.estimable(0.08, 0.1, 0.2))
        self.assertFalse(bootstrap.estimable(0.09, 0.1, 0.2))

    def test_on_a_workspace(self):
        with tempfile.TemporaryDirectory() as w:
            write_stage(w, "selfvp_r1-vgg19_so101-side_L1_s0", "so101-side_L1", "R1-vgg19", 0.2)
            write_stage(w, "selfvp_vgg19_so101-side_L1_s0", "so101-side_L1", "vgg19", 0.1)
            t = collect.collect(w)
            result = bootstrap.compare_methods(w, t, "vgg19", "R1-vgg19", "so101-side", "L1", None, True)
            self.assertTrue(result["beats"])
            self.assertEqual(result["seeds"], 1)
            mark = bootstrap.estimable_table(t)
            self.assertEqual(list(mark["r1"]), ["R1-vgg19"])


class TestCalibrate(unittest.TestCase):
    def test_known_best_and_tie(self):
        parts = []
        for config in calibrate.CAL6[:2]:
            parts.append(rows(config, "R1-vgg19", [0.2], split="selection"))
            for method, sp_run, err in [("cal-vgg19-a", "pt_vgg19_128_x_L1_e10_lr0.001_fz1_s0", 0.18),
                                        ("cal-vgg19-b", "pt_vgg19_128_x_L1_e30_lr0.001_fz1_s0", 0.18),
                                        ("cal-vgg19-c", "pt_vgg19_128_x_L1_e100_lr0.001_fz1_s0", 0.30),
                                        ("cal-ft-vgg19-a", "pt_vgg19_128_x_L1_e30_lr0.0001_fz0_s0", 0.22),
                                        ("cal-ft-vgg19-b", "pt_vgg19_128_x_L1_e30_lr0.00001_fz0_s0", 0.16)]:
                parts.append(rows(config, method, [err], split="selection", sp_run=sp_run))
        chosen = calibrate.choose(calibrate.ratios(table(*parts)))
        self.assertEqual((chosen["vgg19"]["epochs"], chosen["vgg19"]["learning_rate"]), (10, 0.001))  # the tie
        self.assertEqual(chosen["ft-vgg19"]["learning_rate"], 0.00001)
        self.assertFalse(chosen["ft-vgg19"]["freeze"])
        self.assertAlmostEqual(chosen["ft-vgg19"]["mean_ratio"], 0.8)


class TestChooseOwn(unittest.TestCase):
    def test_best_of_four(self):
        t = table(rows("panda", "vgg19", [0.2, 0.2], split="selection"),
                  rows("panda", "ft-vit", [0.1, 0.25], split="selection"),
                  rows("panda", "vit", [0.3, 0.3], split="selection"),
                  rows("panda", "R1-vit", [0.01], split="selection"),
                  rows("panda", "vgg19", [0.9], split="test"))
        self.assertEqual(choose_own.choose(t), {"panda": {"L1": "ft-vit"}})


class TestGates(unittest.TestCase):
    def arms(self, own_err, half_err=None):
        parts = []
        for config, err in zip(gates.REAL5, own_err):
            parts += [rows(config, "R1-vgg19", [0.2] * 3), rows(config, "vgg19", [err] * 3)]
            if half_err is not None:
                parts.append(rows(config, "half-vgg19", [half_err] * 3))
        return table(*parts)

    def test_g1(self):
        own = {c: {"L1": "vgg19"} for c in gates.REAL5}
        self.assertEqual(gates.g1(self.arms([0.18, 0.18, 0.18, 0.3, 0.3]), own)["outcome"], "holds")
        failing = gates.g1(self.arms([0.18, 0.18, 0.195, 0.3, 0.3]), own)
        self.assertEqual(failing["outcome"], "fails")
        self.assertEqual(failing["configurations_holding"], 2)

    def test_g2(self):
        never = lambda s, t, k: False  # noqa: E731
        twice = lambda s, t, k: s in ("so101-side", "koch-laptop") and k == "vgg19"  # noqa: E731
        self.assertEqual(gates.g2(self.arms([0.18] * 5, half_err=0.25), twice)["outcome"], "broken")
        self.assertEqual(gates.g2(self.arms([0.18] * 5, half_err=0.19), twice)["outcome"], "view-ok")
        self.assertEqual(gates.g2(self.arms([0.18] * 5, half_err=0.19), never)["outcome"], "view-fails")


class TestPerDimension(unittest.TestCase):
    def test_roles_and_ratio(self):
        self.assertEqual([per_dimension.role(f) for f in ["shoulder_pan", "panda_joint1", "left_wrist_rotate",
                                                          "gripper", "0"]],
                         ["base", "base", "wrist", "gripper", "other"])
        t = table(rows("so101-side", "R1-vit", [0.2]), rows("so101-side", "vgg19", [0.1]))
        dims = per_dimension.per_dimension(t, {"r": {"a": "base", "b": "wrist"}})
        own = dims[dims["method"] == "vgg19"].set_index("dimension")
        self.assertAlmostEqual(own.loc["a", "ratio"], 0.5)
        self.assertEqual(own.loc["b", "role"], "wrist")
        self.assertEqual(len(per_dimension.per_role(dims)), 4)

    def test_roles_file_covers_the_level_runs(self):
        roles = yaml.safe_load(open(per_dimension.ROLES))
        self.assertEqual(roles["so101_L1"]["shoulder_pan"], "base")
        self.assertIn("ur5_L3", roles)


class TestLatents(unittest.TestCase):
    def test_effective_rank(self):
        rng = np.random.default_rng(0)
        self.assertGreater(analyze_latents.effective_rank(rng.normal(size=(20000, 16))), 15.5)
        line = np.outer(rng.normal(size=5000), rng.normal(size=16)) + 1e-6 * rng.normal(size=(5000, 16))
        self.assertLess(analyze_latents.effective_rank(line), 1.01)

    def test_cka(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(300, 16))
        rotation, _ = np.linalg.qr(rng.normal(size=(16, 16)))
        self.assertAlmostEqual(analyze_latents.cka(x, x), 1.0)
        self.assertAlmostEqual(analyze_latents.cka(x, x @ rotation), 1.0)
        self.assertLess(analyze_latents.cka(x, rng.normal(size=(300, 16))), 0.2)

    def test_decodability(self):
        t = table(rows("g1", "vit", [0.1], regressor="ridge"), rows("g1", "vit", [0.2], regressor="mean"))
        self.assertTrue(np.allclose(analyze_latents.decodability(t)["decodability"], 0.75))


class TestDistance(unittest.TestCase):
    def test_image_distance_of_a_set_with_itself(self):
        z = np.random.default_rng(0).normal(size=(500, 8))
        d = distance.image_distance({"a": [z], "b": [z], "c": [z + 1]})
        self.assertAlmostEqual(d.loc["a", "b"], 0.0, places=5)
        self.assertAlmostEqual(d.loc["a", "c"], np.sqrt(8), places=4)

    def test_direct_distance_is_a_metric(self):
        names = list("abcdefgh")
        values = np.random.default_rng(3).normal(0.1, 0.3, (8, 8))
        np.fill_diagonal(values, 0)
        delta = pd.DataFrame(values, names, names)
        result = distance.direct_distance(delta, eps=0.02)
        self.assertTrue(distance.is_metric(result["d"].values))
        self.assertTrue((result["changed"].values >= -1e-12).all())

    def test_closure_keeps_a_metric(self):
        points = np.random.default_rng(1).normal(size=(8, 2))
        metric = np.linalg.norm(points[:, None] - points[None], axis=-1)
        self.assertTrue(np.allclose(distance.closure(metric), metric))

    def test_profile_and_mantel(self):
        names = list("abcd")
        g = pd.DataFrame(np.random.default_rng(2).normal(size=(4, 4)), names, names)
        profile = distance.profile_distance(g)
        self.assertTrue(np.allclose(profile["B"].values, profile["B"].values.T))
        self.assertTrue(np.allclose(np.diag(profile["src"].values), 0))
        rho, p = distance.mantel(profile["B"], profile["B"], permutations=200)
        self.assertAlmostEqual(rho, 1.0)
        self.assertLess(p, 0.2)

    def test_mds(self):
        points = np.random.default_rng(1).normal(size=(8, 2))
        metric = np.linalg.norm(points[:, None] - points[None], axis=-1)
        coordinates, stress = distance.mds(metric)
        self.assertLess(stress, 0.01)
        aligned = distance.clouds(coordinates, [coordinates @ np.array([[0, 1], [-1, 0]])])[0]
        self.assertTrue(np.allclose(aligned, coordinates, atol=1e-6))


@unittest.skipUnless(SMOKE.exists(), "the smoke workspace is not on this machine")
class TestReport(unittest.TestCase):
    def test_on_the_smoke_workspace(self):
        import report_norris
        with tempfile.TemporaryDirectory() as out:
            report_norris.report(SMOKE, pathlib.Path(out))
            summary = pathlib.Path(out, "SUMMARY.md").read_text()
            self.assertIn("## The methods", summary)
            self.assertTrue(pathlib.Path(out, "methods.csv").exists())


if __name__ == "__main__":
    unittest.main()
