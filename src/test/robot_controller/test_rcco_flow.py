"""Tests for the exp/run generators of the RCCO behavior cloning flows."""

import pathlib
import shutil
import sys
import tempfile
import unittest
import unittest.mock


SOURCE_ROOT = pathlib.Path(__file__).parents[2]
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from exp_run_config import Config
Config.PROJECTNAME = "BerryPicker"
from robot.position_factory import robot_output_size
from robot_controller.chain_training_model import ChainTrainingModel
from robot_controller.graph_robot_controller import load_controller_spec
from robot_controller.rcco_flow import (
    CONTROLLER_TYPES, ENCODER_FAMILIES, SP_TYPES, copy_encoders, flow_families,
    generate_compare, generate_compare_encoders, generate_controller_stages,
    generate_encoder_stages, generate_recipe_stages, generate_sp_stage,
    recipe_families)
from robot_controller.visualize_rcco import RCCOVisualizer, describe_components


SP_NOTEBOOKS = {
    "resnet50": "sensorprocessing/Train_ProprioTuned_CNN.ipynb",
    "vgg19": "sensorprocessing/Train_ProprioTuned_CNN.ipynb",
    "vae": "sensorprocessing/Train_Conv_VAE_Neo.ipynb",
    "vae_gan": "sensorprocessing/Train_VAE_GAN.ipynb",
}

RECIPE = "trec_vgg19_randproj_mlp_widowx"
LSTM_RECIPES = [f"trec_{encoder}_lstm_widowx"
                for encoder in ["vgg19_randproj", "vae_neo", "vae_gan"]]


class TestRCCOFlowGenerators(unittest.TestCase):
    """Generates into a temporary exprun directory with the real families."""

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        root = pathlib.Path(self.temporary.name)
        self.old_exprun_path = Config().get_exprun_path()
        self.old_results_path = Config().get_results_path()
        # read from the checked-in recipe, before the workspace is set, as in the flow
        self.recipe_families = {
            family for run in [RECIPE, *LSTM_RECIPES]
            for family in recipe_families(run)}
        for name in ["expruns", "results"]:
            (root / name).mkdir()
        Config().set_exprun_path(root / "expruns")
        Config().set_results_path(root / "results")
        for family in flow_families(list(SP_TYPES)):
            Config().copy_experiment(family)
        self.data = {
            group: [["pack", f"{group}_00000", "dev2"]]
            for group in ["sp_training", "sp_validation", "bc_training",
                          "bc_validation", "bc_testing"]}

    def tearDown(self):
        Config().set_exprun_path(self.old_exprun_path)
        Config().values["experiment_data"] = self.old_results_path
        self.temporary.cleanup()

    def test_sp_stage_for_every_sp_type(self):
        for sp_type in SP_TYPES:
            entry = generate_sp_stage(sp_type, self.data, 3, "exist-ok")
            self.assertEqual(entry["notebook"], SP_NOTEBOOKS[sp_type], sp_type)
            sp = SP_TYPES[sp_type]
            exp_sp = Config().get_experiment(
                sp["experiment"], f"_flow_sp_{sp_type}", create_data_dir=False)
            self.assertEqual(exp_sp["epochs"], 3)
            self.assertEqual(exp_sp["training_data"], self.data["sp_training"])

    def test_controller_stages_for_every_controller_type(self):
        for sp_type in ["vgg19", "vae"]:
            generate_sp_stage(sp_type, self.data, 3, "exist-ok")
            for controller_type, controller in CONTROLLER_TYPES.items():
                key = f"{sp_type}_{controller_type}"
                entries = generate_controller_stages(
                    sp_type, controller_type, self.data, 2, 1, "exist-ok")
                self.assertEqual(
                    [entry["notebook"] for entry in entries],
                    ["robot_controller/Train_RCCO.ipynb",
                     "robot_controller/Verify_RCCO.ipynb"], key)

                exp_trec = Config().get_experiment(
                    "robot_controller_training", f"_flow_trec_{key}",
                    create_data_dir=False)
                self.assertEqual(
                    [stage["epochs"] for stage in exp_trec["stages"]], [2, 1])
                self.assertEqual(
                    exp_trec["validation_data"], self.data["bc_validation"])

                # the generated graph validates, and trains as a chain
                exp_roco = Config().get_experiment(
                    "robot_controller", f"_flow_roco_{key}",
                    create_data_dir=False)
                spec = load_controller_spec(exp_roco, None)
                self.assertEqual(spec["components"]["encoder"]["type"],
                                 SP_TYPES[sp_type]["rcco_type"])
                model = ChainTrainingModel(spec)
                self.assertEqual(model.head_type, controller["head"]["rcco-type"])
                self.assertEqual(
                    model.context_mode,
                    None if controller["lstm"] is None
                    else controller["lstm"]["context_mode"])
                self.assertEqual(
                    set(exp_trec["initial_states"]), set(model.component_labels))

                exp_verify = Config().get_experiment(
                    "robot_controller_verify", f"_flow_verify_{key}",
                    create_data_dir=False)
                self.assertEqual(exp_verify["trec_run"], f"_flow_trec_{key}")
                self.assertEqual(exp_verify["testing_data"], self.data["bc_testing"])

    def test_recipe_stages_of_the_random_projection_mlp(self):
        run = RECIPE
        for family in self.recipe_families:
            Config().copy_experiment(family)
        data = {group: [["pack", f"{group}_00000", "cam"]]
                for group in ["training", "validation", "testing"]}
        entries = generate_recipe_stages(run, data, 3, "exist-ok")
        self.assertEqual(
            [entry["notebook"] for entry in entries],
            [f"robot_controller/{name}.ipynb"
             for name in ["Visualize_roco", "Train_RCCO", "Verify_RCCO"]])
        exp_trec = Config().get_experiment(
            "robot_controller_training", f"_flow_{run}", create_data_dir=False)
        self.assertEqual(exp_trec["stages"][0]["epochs"], 3)
        self.assertEqual(exp_trec["training_data"], data["training"])
        exp_roco = Config().get_experiment(
            "robot_controller", exp_trec["controller"]["run"], create_data_dir=False)
        spec = load_controller_spec(exp_roco)
        exp_robot = Config().get_experiment(
            exp_trec["robot"]["exp"], exp_trec["robot"]["run"], create_data_dir=False)
        self.assertEqual(
            spec["components"]["mlp"]["outputs"]["a"], robot_output_size(exp_robot))
        graph = RCCOVisualizer(
            spec, component_annotations=describe_components(spec)).build().source
        self.assertIn("random projection", graph)
        self.assertIn("256 → 128 → 64 → 7", graph)

    def test_recipe_stages_of_the_lstm_controllers(self):
        for family in self.recipe_families:
            Config().copy_experiment(family)
        data = {group: [["pack", f"{group}_00000", "cam"]]
                for group in ["training", "validation", "testing"]}
        for run in LSTM_RECIPES:
            entries = generate_recipe_stages(run, data, None, "exist-ok")
            self.assertEqual(entries[1]["run"], f"_flow_{run}")
            self.assertEqual(entries[2]["run"], f"_flow_verify_{run}")
            exp_trec = Config().get_experiment(
                "robot_controller_training", entries[1]["run"], create_data_dir=False)
            self.assertEqual(exp_trec["stages"][0]["epochs"], 2000)
            spec = load_controller_spec(Config().get_experiment(
                "robot_controller", exp_trec["controller"]["run"],
                create_data_dir=False))
            model = ChainTrainingModel(spec)
            self.assertEqual(model.context_mode, "stateful")
            self.assertEqual(model.output_size, 7)
            self.assertEqual(
                set(exp_trec["initial_states"]), set(model.component_labels))
            graph = RCCOVisualizer(
                spec, component_annotations=describe_components(spec)).build().source
            self.assertIn("plain, 2 layers, 256 → 128, stateful", graph)
            self.assertIn("128 → 7, sigmoid", graph)

    def test_copy_encoders(self):
        for family in self.recipe_families:
            Config().copy_experiment(family)
        data = {group: [["pack", f"{group}_00000", "cam"]]
                for group in ["training", "validation", "testing"]}
        experiment, run = "sensorprocessing_conv_vae_neo", "sp_vae_neo_256_256px"
        generate_encoder_stages("vae", data, 3, "exist-ok")
        model = pathlib.Path("results", experiment, run, "conv_vae_neo.pth")
        flows = pathlib.Path(self.temporary.name, "flows")
        shutil.copytree(Config().get_exprun_path(), flows / "encoders" / "expruns")
        (flows / "encoders" / model).parent.mkdir(parents=True)
        (flows / "encoders" / model).write_text("trained")
        with unittest.mock.patch.dict(Config().values, {"flows_path": str(flows)}):
            copy_encoders("encoders", "trec_vae_neo_lstm_widowx", data)
            self.assertEqual(
                pathlib.Path(self.temporary.name, model).read_text(), "trained")
            with self.assertRaisesRegex(ValueError, "other demonstrations"):
                copy_encoders("encoders", "trec_vae_neo_lstm_widowx",
                              {**data, "training": data["testing"]})

    def test_encoder_stages(self):
        for family in ENCODER_FAMILIES:
            Config().copy_experiment(family)
        data = {group: [["pack", f"{group}_00000", "cam"]]
                for group in ["training", "validation", "testing"]}
        for sp_type in ["vae", "vae_gan"]:
            entries = generate_encoder_stages(sp_type, data, 3, "discard-old")
            self.assertEqual(
                [entry["notebook"] for entry in entries],
                [SP_NOTEBOOKS[sp_type], "sensorprocessing/ContactSheet_VAE.ipynb"])
            # the contact sheet stage must not delete the trained encoder
            self.assertEqual(entries[1]["creation_style"], "exist-ok")
            exp = Config().get_experiment(
                entries[0]["experiment"], entries[0]["run"], create_data_dir=False)
            self.assertEqual(exp["epochs"], 3)
            self.assertEqual(exp["testing_data"], data["testing"])
        entry = generate_compare_encoders(data, "exist-ok")
        self.assertEqual(entry["notebook"], "sensorprocessing/Compare_Encoders.ipynb")
        exp = Config().get_experiment(entry["experiment"], entry["run"], create_data_dir=False)
        self.assertEqual(exp["training_data"], data["training"])
        # the encoder components find the runs that the flow trains
        for rcco_run in exp["encoders"].values():
            exp_rcco = Config().get_experiment(
                "robot_controller", rcco_run, create_data_dir=False)
            Config().get_experiment(
                exp_rcco["sp_experiment"], exp_rcco["sp_run"], create_data_dir=False)

    def test_compare_lists_the_verify_runs(self):
        entry = generate_compare(
            [("vgg19", "mlp"), ("vae", "lstm_mlp")], "comparison", "exist-ok")
        self.assertEqual(entry["notebook"], "robot_controller/Compare_RCCO.ipynb")
        exp = Config().get_experiment(
            "robot_controller_compare", "_flow_compare", create_data_dir=False)
        self.assertEqual(
            exp["verify_runs"], ["_flow_verify_vgg19_mlp", "_flow_verify_vae_lstm_mlp"])
        self.assertEqual(exp["labels"], ["vgg19 + mlp", "vae + lstm_mlp"])


if __name__ == "__main__":
    unittest.main()
