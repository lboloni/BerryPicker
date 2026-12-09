"""Tests of Step 1 of PLAN-SelfVisualProprioception.md: LevelVector, physical_errors
with UNITS, annotate_levels and the generated robot_levels runs."""

import copy
import pathlib
import sys
import unittest

import numpy as np
import yaml

HERE = pathlib.Path(__file__).resolve().parent
SRC = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(SRC))

from al5d_ee_pose import ee_pose  # noqa: E402
from annotate_levels import L1_KEY, L3_KEY, annotate_actions, l3_values  # noqa: E402
from make_level_runs import LEVEL_RUNS, collect  # noqa: E402
from robot.level_vector import LevelVector  # noqa: E402
from robot.position_factory import POSITION_CLASSES  # noqa: E402
from visual_proprioception.transfer.transfer_data import physical_errors  # noqa: E402

EXPRUNS = SRC.parent / "data" / "expruns"


def level_exp(name):
    """A robot_levels run with its defaults, as a plain dict"""
    family = EXPRUNS / "robot_levels"
    exp = yaml.safe_load(open(family / "_defaults_robot_levels.yaml"))
    exp.update(yaml.safe_load(open(family / f"{name}.yaml")))
    return exp


class TestLevelVector(unittest.TestCase):

    def setUp(self):
        self.exp = {"robot_name": "level_vector", "enforce_limits": True, "JOINTS": ["x", "yaw"],
                    "POS_MIN": {"x": -10.0, "yaw": -90.0}, "POS_MAX": {"x": 30.0, "yaw": 90.0},
                    "POS_DEFAULT": {"x": 10.0, "yaw": 0.0}, "UNITS": {"x": "cm", "yaw": "deg"}}

    def test_registered(self):
        self.assertIs(POSITION_CLASSES["level_vector"], LevelVector)

    def test_round_trip(self):
        position = LevelVector(self.exp, {"x": 0.0, "yaw": 45.0})
        normalized = position.to_normalized_vector(self.exp)
        np.testing.assert_allclose(normalized, [0.25, 0.75])
        back = LevelVector.from_normalized_vector(self.exp, normalized)
        self.assertAlmostEqual(back["x"], 0.0, places=5)
        self.assertAlmostEqual(back["yaw"], 45.0, places=4)

    def test_physical_errors_use_units(self):
        errors = physical_errors(self.exp, [0.1, 0.5])
        self.assertAlmostEqual(errors[0][0], 4.0)
        self.assertEqual(errors[0][1], "cm")
        self.assertAlmostEqual(errors[1][0], 90.0)
        self.assertEqual(errors[1][1], "deg")


class TestAnnotateLevels(unittest.TestCase):

    POSITION = {"height": 5.0, "distance": 8.0, "heading": 10.0, "wrist_angle": -20.0,
                "wrist_rotation": 75.0, "gripper": 50.0}

    def test_l3_equals_ee_pose(self):
        actions = annotate_actions([{"rc-position-target": dict(self.POSITION)}])
        e = ee_pose(self.POSITION)
        self.assertAlmostEqual(actions[0][L3_KEY]["x"], e["x"] * 100)
        self.assertAlmostEqual(actions[0][L3_KEY]["z"], e["z"] * 100)
        self.assertAlmostEqual(actions[0][L3_KEY]["yaw"], 10.0)
        self.assertIn(L1_KEY, actions[0])

    def test_recorded_keys_unchanged_and_idempotent(self):
        action = {"rc-position-target": dict(self.POSITION), "rc-angle-target": {"0": 1.0}}
        once = annotate_actions([copy.deepcopy(action)])
        twice = annotate_actions(copy.deepcopy(once))
        self.assertEqual(once, twice)
        self.assertEqual(once[0]["rc-position-target"], self.POSITION)
        self.assertNotIn(L1_KEY, once[0])  # the recorded angles are kept, not recomputed
        self.assertEqual(once[0][L3_KEY], l3_values(self.POSITION))


class TestLevelRunsCoverData(unittest.TestCase):
    """Every generated run normalizes the data of its pack into [0, 1]."""

    def test_runs_cover_their_packs(self):
        from contact_sheet import demopacks_path
        root = demopacks_path() / "ProprioTransfer"
        if not root.exists():
            self.skipTest(f"no packs at {root}")
        for name, pack, _level, key, fields, _units, _description in LEVEL_RUNS:
            with self.subTest(run=name):
                exp = level_exp(name)
                self.assertEqual(exp["action_key"], key)
                data = collect(root / pack, key, exp["JOINTS"])
                lo = np.array([exp["POS_MIN"][f] for f in exp["JOINTS"]])
                hi = np.array([exp["POS_MAX"][f] for f in exp["JOINTS"]])
                normalized = (data - lo) / (hi - lo)
                self.assertGreaterEqual(normalized.min(), 0.0)
                self.assertLessEqual(normalized.max(), 1.0)


class TestSelfVPFlowPartA(unittest.TestCase):
    """The R1 and transfer stages and pending_only of SelfVPFlow (PLAN-Norris.md, A1),
    generated into a temporary flow workspace. The packs are not imported: the
    groups are set directly."""

    def setUp(self):
        import tempfile
        from exp_run_config import Config
        from flow import setup_flow
        from selfvp_flow import FAMILIES
        self.saved = Config().get_exprun_path(), Config().get_results_path()
        self.tmp = tempfile.TemporaryDirectory()
        setup_flow("selfvp_test", FAMILIES, flows_path=self.tmp.name)

    def tearDown(self):
        from exp_run_config import Config
        Config().set_exprun_path(self.saved[0])
        Config().set_results_path(pathlib.Path(self.saved[1]).expanduser())
        self.tmp.cleanup()

    def builder(self, **params):
        from selfvp_flow import SelfVPFlow
        p = {"flow_name": "selfvp_test", "datasets_run": "proprio_transfer_szenes",
             "configs": ["al5d-real", "so101-side", "al5d-oct-sim"], "levels": ["L1"], "encoders": ["vgg19"],
             "seeds": [0], "k_shots": [100, None], "frame_step": 2, "epochs_sp": 1, "sp_max_demos": None,
             "regressor_steps": 10, "creation_style": "exist-ok", "r1": ["vgg19"],
             "transfers": [["so101-side", "al5d-real", "L1"], ["al5d-real", "so101-side", "L1"]]}
        p.update(params)
        builder = SelfVPFlow(p)
        groups = {g: [f"{g}_{i}" for i in range(2)] for g in
                  ["sp_training", "sp_validation", "vp_training", "vp_testing"]}
        builder.selections = {c["pack"]: groups for c in builder.configs.values()}
        return builder

    def test_stages(self):
        builder = self.builder()
        entries, compare_run = builder.build()
        runs = [e["run"] for e in entries]
        self.assertEqual(len(runs), len(set(runs)))  # every encoder trained once
        self.assertEqual(sum(r.startswith("pt_vgg19") for r in runs), 3)
        self.assertIn("selfvp_r1-vgg19_al5d-real_L1_s0", runs)
        transfer = "selfvp_transfer_vgg19_so101-side_to_al5d-real_L1_s0"
        self.assertLess(runs.index("pt_vgg19_128_so101-side_L1_e1_lr0.001_fz1_s0"), runs.index(transfer))
        self.assertEqual(builder.cells[transfer],
                         {"config": "al5d-real", "level": "L1", "encoder": "transfer-vgg19-from-so101-side",
                          "seed": 0})
        from exp_run_config import Config
        exp = Config().get_experiment("visual_proprioception_transfer", transfer, create_data_dir=False)
        self.assertEqual(exp["sp_run"], "pt_vgg19_128_so101-side_L1_e1_lr0.001_fz1_s0")
        self.assertEqual(exp["robot_run"], "al5d_real_L1")  # the target's labels
        self.assertEqual(exp["testing_data"][0], ["random-both-cameras-video", "vp_testing_0", "dev2"])
        r1 = Config().get_experiment("visual_proprioception_transfer", "selfvp_r1-vgg19_so101-side_L1_s0",
                                     create_data_dir=False)
        self.assertEqual((r1["sp_experiment"], r1["sp_run"]),
                         ("sensorprocessing_random_projection_cnn", "rp_vgg19_pool4_128_s0"))
        self.assertEqual(runs[-2], compare_run)
        self.assertEqual(entries[-1]["experiment"], "selfvp_transfer_compare")

    def test_phased(self):
        builder = self.builder()
        entries, compare_run = builder.build()
        phased = builder.phased()
        self.assertEqual(sorted(e["run"] for e in phased), sorted(e["run"] for e in entries))
        phases = [e.get("phase") for e in phased]
        self.assertEqual(phases, sorted(phases[:-2], key=["sp", "vp"].index) + [None, None])
        self.assertEqual(phases.count("sp"), 3)
        self.assertEqual(phased[-2]["run"], compare_run)

    def norris(self, **params):
        values = {"datasets_run": "proprio_transfer_norris", "r1": [], "transfers": [],
                  "configs": ["koch-laptop", "koch-laptop-seg", "so101-side", "so101-side-seg", "so101-side-segrt"]}
        return self.builder(**dict(values, **params))

    def test_rule_2(self):
        allowed = [["koch-laptop", "so101-side", "L1"], ["koch-laptop-seg", "so101-side", "L1"],
                   ["koch-laptop-seg", "so101-side-segrt", "L1"]]
        entries, _ = self.norris(transfers=allowed).build()
        runs = [e["run"] for e in entries]
        self.assertIn("selfvp_transfer_vgg19_koch-laptop-seg_to_so101-side-segrt_L1_s0", runs)
        for refused in [["koch-laptop", "so101-side-segrt", "L1"],  # cluttered source, segmented target
                        ["koch-laptop-seg", "so101-side-seg", "L1"]]:  # offline segmentation as a target
            with self.subTest(transfer=refused), self.assertRaises(ValueError):
                self.norris(transfers=[refused]).build()

    def test_seg_self_and_b4(self):
        builder = self.norris(seg_self=[["so101-side-seg", "so101-side", "L1"],
                                        ["so101-side-seg", "so101-side-segrt", "L1"]], b4=["so101-side"])
        entries, _ = builder.build()
        runs = [e["run"] for e in entries]
        self.assertIn("selfvp_self_vgg19_so101-side-seg_to_so101-side_L1_s0", runs)
        self.assertEqual(builder.cells["selfvp_b4-vgg19_so101-side_L1_s0"]["encoder"], "B4-vgg19")
        from exp_run_config import Config
        b4 = Config().get_experiment("sensorprocessing_propriotuned_cnn", "pt_vgg19_128_so101-side_L1_e1_lr0.001_fz1_k100_s0",
                                     create_data_dir=False)
        self.assertEqual(b4["training_frames"], 100)
        self.assertEqual(b4["training_data"],
                         Config().get_experiment("sensorprocessing_propriotuned_cnn", "pt_vgg19_128_so101-side_L1_e1_lr0.001_fz1_s0",
                                                 create_data_dir=False)["training_data"])
        with self.assertRaises(ValueError):  # seg_self stays on its camera
            self.norris(configs=["so101-side-seg", "koch-laptop"],
                        seg_self=[["so101-side-seg", "koch-laptop", "L1"]]).build()

    def test_recipe_in_the_run_name(self):
        """W2 of PLAN-Norris-2026-12-09: two recipes give two runs"""
        from exp_run_config import Config
        builder = self.builder()
        frozen = builder.encoder("vgg19", "so101-side", "L1", 0, {"epochs": 30, "learning_rate": 0.0003})
        tuned = builder.encoder("vit", "so101-side", "L1", 0, {"epochs": 30, "learning_rate": 0.00001,
                                                               "freeze": False})
        self.assertEqual(frozen[1], "pt_vgg19_128_so101-side_L1_e30_lr0.0003_fz1_s0")
        self.assertEqual(tuned[1], "pt_vit_128_so101-side_L1_e30_lr0.00001_fz0_s0")
        self.assertNotEqual(builder.encoder("vgg19", "so101-side", "L1", 0)[1], frozen[1])
        exp = Config().get_experiment(*tuned, create_data_dir=False)
        self.assertEqual((exp["epochs"], exp["learning_rate"], exp["freeze_feature_extractor"]),
                         (30, 0.00001, False))

    def test_selection_stages(self):
        """W3 of PLAN-Norris-2026-12-09: on a pack of 10 demonstrations, the _sel
        stage trains on demonstrations 7-8 and tests on 5-6"""
        from exp_run_config import Config
        from demonstration.demopack import group_chooser_sp_vp_standard
        builder = self.builder(selection=True, transfers=[], configs=["so101-side"])
        sources, selection = group_chooser_sp_vp_standard([f"d{i}" for i in range(1, 11)])
        builder.selections = {c["pack"]: dict(selection, _sources=sources) for c in builder.configs.values()}
        entries, _ = builder.build()
        self.assertEqual(builder.sel_runs, [run + "_sel" for run in builder.vp_runs])
        self.assertTrue(set(builder.sel_runs).isdisjoint(builder.cells))   # not compared
        self.assertIn("VP_selfvp_r1-vgg19_so101-side_L1_s0_sel", [e["name"] for e in entries])
        exp = Config().get_experiment("visual_proprioception_transfer", "selfvp_vgg19_so101-side_L1_s0_sel",
                                      create_data_dir=False)
        training = [sources[demo] for _, demo, _ in exp["training_data"]]
        testing = [sources[demo] for _, demo, _ in exp["testing_data"]]
        self.assertEqual((training, testing), (["d7", "d8"], ["d5", "d6"]))
        self.assertEqual((exp["k_shots"], exp["regressors"]), ([None], ["mlp"]))

    def test_generic_variants(self):
        """W4 of PLAN-Norris-2026-12-09: each variant encodes 2 images to its
        latent width; the random-weight variants give the same latent twice"""
        import torch
        from exp_run_config import Config
        from selfvp_flow import GENERIC
        from sensorprocessing.sp_random_projection_cnn import RandomProjectionCNNSensorProcessing
        from visual_proprioception.transfer.transfer_models import ViTRandomProjection
        builder = self.builder(generic=["so101-side"], transfers=[], configs=["so101-side"])
        builder.build()
        self.assertEqual(len(GENERIC), 12)
        device = Config().runtime["device"]

        def encoder(family, run):
            exp = Config().get_experiment(family, run, create_data_dir=False)
            if family == "sensorprocessing_random_projection_cnn":
                return exp, RandomProjectionCNNSensorProcessing.encoder_classes[exp["model"]](exp)
            return exp, ViTRandomProjection(exp)
        images = torch.rand(2, 3, 256, 256, generator=torch.Generator().manual_seed(0)).to(device)
        for variant, (kind, _) in GENERIC.items():
            with self.subTest(variant=variant):
                run = f"selfvp_{variant}_so101-side_L1_s0"
                self.assertEqual(builder.cells[run]["encoder"], variant)
                vp = Config().get_experiment("visual_proprioception_transfer", run, create_data_dir=False)
                exp, model = encoder(vp["sp_experiment"], vp["sp_run"])
                x = torch.nn.functional.interpolate(images, size=tuple(exp["image_size"]))
                with torch.no_grad():
                    z = model.encode(x)
                    self.assertEqual(tuple(z.shape), (2, exp["latent_size"]))
                    if variant.endswith("-rand"):
                        torch.testing.assert_close(encoder(vp["sp_experiment"], vp["sp_run"])[1].encode(x), z)

    def test_vae_stages(self):
        """W6 of PLAN-Norris-2026-12-09: two levels of one configuration share one VAE run"""
        from exp_run_config import Config
        builder = self.builder(vae=["al5d-real"], levels=None, transfers=[], configs=["al5d-real"],
                               epochs_vae=1)
        entries, _ = builder.build()
        runs = [e["run"] for e in entries]
        self.assertEqual([r for r in runs if r.startswith("vae-")],
                         ["vae-neo_128_al5d-real_s0", "vae-gan_128_al5d-real_s0"])
        levels = builder.levels("al5d-real")
        self.assertGreater(len(levels), 1)
        for kind, family in [("vae-neo", "sensorprocessing_conv_vae_neo"), ("vae-gan", "sensorprocessing_vae_gan")]:
            for level in levels:
                vp = Config().get_experiment("visual_proprioception_transfer", f"selfvp_{kind}_al5d-real_{level}_s0",
                                             create_data_dir=False)
                self.assertEqual((vp["sp_experiment"], vp["sp_run"]), (family, f"{kind}_128_al5d-real_s0"))
            exp = Config().get_experiment(family, f"{kind}_128_al5d-real_s0", create_data_dir=False)
            self.assertEqual((exp["image_size"], exp["latent_size"], exp["epochs"]), ([128, 128], 128, 1))
            self.assertEqual(exp["training_data"][0], ["random-both-cameras-video", "sp_training_0", "dev2"])
        gan = Config().get_experiment("sensorprocessing_vae_gan", "vae-gan_128_al5d-real_s0", create_data_dir=False)
        self.assertEqual(gan["pixel_weight"], 300)

    def test_vae_trains_on_a_directory_of_png_files(self):
        """W6: a VAE trains for 1 epoch on a directory of 8 PNG files"""
        import tempfile
        import numpy as np
        from PIL import Image
        from exp_run_config import Config
        from sensorprocessing import conv_vae_neo, vae_gan_training
        with tempfile.TemporaryDirectory() as directory:
            images = pathlib.Path(directory, "images")
            images.mkdir()
            rng = np.random.default_rng(0)
            for i in range(8):
                Image.fromarray(rng.integers(0, 256, (40, 40, 3), dtype=np.uint8)).save(images / f"{i:05d}.png")
            for family, train in [("sensorprocessing_conv_vae_neo", conv_vae_neo.train),
                                  ("sensorprocessing_vae_gan", vae_gan_training.train)]:
                with self.subTest(family=family):
                    exp = yaml.safe_load(open(pathlib.Path(Config().get_exprun_path(), family,
                                                           f"_defaults_{family}.yaml")))
                    data_dir = pathlib.Path(directory, family)
                    data_dir.mkdir()
                    exp.update({"image_size": [32, 32], "latent_size": 8, "batch_size": 4, "epochs": 1,
                                "training_images_dir": str(images), "validation_images_dir": str(images),
                                "data_dir": str(data_dir)})
                    training, validation = conv_vae_neo.make_dataloaders(exp)
                    self.assertEqual((len(training.dataset), len(validation.dataset)), (8, 8))
                    self.assertEqual(tuple(training.dataset[0].shape), (3, 32, 32))
                    train(exp, epochs=1)
                    self.assertTrue(any(data_dir.rglob("*.pt*")))

    def test_same_robot_refused(self):
        with self.assertRaises(ValueError):
            self.builder(transfers=[["al5d-oct-sim", "al5d-real", "L1"]]).build()

    def test_pending_only(self):
        from exp_run_config import Config
        done = "pt_vgg19_128_so101-side_L1_e1_lr0.001_fz1_s0"
        path = pathlib.Path(Config().get_results_path(), "sensorprocessing_propriotuned_cnn", done)
        path.mkdir(parents=True)
        yaml.dump({Config.TIME_DONE: "now"}, open(path / "exprun.yaml", "w"))
        # a started stage without time_done is still pending
        started = pathlib.Path(Config().get_results_path(), "visual_proprioception_transfer",
                               "selfvp_r1-vgg19_al5d-real_L1_s0")
        started.mkdir(parents=True)
        yaml.dump({"run": "started"}, open(started / "exprun.yaml", "w"))
        builder = self.builder(pending_only=True)
        entries, compare_run = builder.build()
        runs = [e["run"] for e in entries]
        self.assertNotIn(done, runs)
        self.assertIn("selfvp_r1-vgg19_al5d-real_L1_s0", runs)
        self.assertEqual(runs[-2], compare_run)  # the comparisons always rerun
        self.assertEqual(len(builder.all_entries), len(entries) + 1)


if __name__ == "__main__":
    unittest.main()
