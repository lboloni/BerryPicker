"""
selfvp_flow.py

The generator of the self visual proprioception flow
(Flow_SelfVisualProprioception.ipynb; PLAN-SelfVisualProprioception.md). For
every configuration (a pack and a camera), every representation level and every
seed, SelfVPFlow writes into the flow workspace:
- a proprioception-tuned VGG-19 (sensorprocessing_propriotuned_cnn) and a
  proprioception-tuned ViT (sensorprocessing_propriotuned_Vit), trained on the
  sp_training demonstrations of the configuration, with the labels of the level;
- one regressor stage (visual_proprioception_transfer) per encoder, which fits
  the MLP on vp_training and tests on vp_testing; every stage also writes the
  mean and median baselines;
- one selfvp_compare run over all the regressor stages.

The configurations come from a run of transfer_datasets, e.g.
transfer_datasets/proprio_transfer_szenes.yaml.
"""
import sys
sys.path.append("../..")

from exp_run_config import Config
Config.PROJECTNAME = "BerryPicker"

import pathlib
import yaml

from flow import flow_entry
from demonstration.demopack import import_demopack, group_chooser_sp_vp_standard
from robot.position_factory import robot_output_size
from visual_proprioception.transfer.transfer_flow import FAMILIES as TRANSFER_FAMILIES

# the families the flow copies into its workspace
FAMILIES = TRANSFER_FAMILIES + [
    "robot_levels", "sensorprocessing_propriotuned_cnn", "sensorprocessing_propriotuned_Vit",
    "selfvp_compare"]

ENCODERS = ["vgg19", "vit"]

# the settings of vgg19_128.yaml
VGG19 = {"class": "VGG19ProprioTunedSensorProcessing", "model": "VGG19ProprioTunedRegression",
         "image_size": [256, 256], "latent_size": 128, "freeze_feature_extractor": True,
         "loss": "MSELoss", "learning_rate": 0.001, "batch_size": 32}

# the settings of vit_base_128.yaml
VIT = {"class": "Vit", "vit_model": "vit_b_16", "vit_weights": "DEFAULT", "vit_output_dim": 768,
       "projection_hidden_dim": 512, "latent_size": 128, "image_size": [224, 224], "loss": "MSE",
       "freeze_feature_extractor": True, "learning_rate": 0.0001, "batch_size": 8,
       "weight_decay": 0.01, "use_6d_token": False, "model_type": "VisionTransformer6D",
       "proprio_step_1": 64, "proprio_step_2": 64, "regressor_hidden_size_1": 64,
       "regressor_hidden_size_2": 64, "encoding_size": 128, "resume": None}


class SelfVPFlow:
    """Generates the exp/runs and the flow entries of the self visual proprioception flow.

    params (the parameters of the flow notebook):
        flow_name, datasets_run, configs, levels (None: all the levels of a
        configuration), encoders, seeds, k_shots, frame_step, epochs_sp,
        sp_max_demos (None: all the sp_training demonstrations), regressor_steps,
        creation_style
    """

    def __init__(self, params):
        self.p = params
        datasets = Config().get_experiment("transfer_datasets", params["datasets_run"], create_data_dir=False)
        self.configs = {name: datasets["configs"][name] for name in params["configs"]}
        self.entries = []
        self.vp_runs = []
        self.cells = {}

    # -- packs ---------------------------------------------------------------

    def import_packs(self):
        """Imports every pack once and records its groups"""
        selections = {}
        for config in self.configs.values():
            if config["pack"] not in selections:
                path = pathlib.Path(Config()["demopacks_path"], config["pack"]).expanduser()
                selections[config["pack"]] = import_demopack(path, group_chooser_sp_vp_standard)
        self.selections = selections

    def items(self, name, group, max_demos=None):
        """The [demonstration run, demonstration, camera] items of a group. The
        demonstration run is the stem of the pack path (import_demopack)."""
        config = self.configs[name]
        demos = self.selections[config["pack"]][group]
        if max_demos is not None:
            demos = demos[:max_demos]
        stem = pathlib.Path(config["pack"]).name
        return [[stem, demo, config["camera"]] for demo in demos]

    def levels(self, name):
        levels = self.configs[name]["levels"]
        wanted = self.p["levels"]
        return [level for level in levels if wanted is None or level in wanted]

    # -- writing -------------------------------------------------------------

    def write(self, family, run, values):
        path = pathlib.Path(Config().get_exprun_path(), family, run + ".yaml")
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            yaml.dump(values, f)

    # -- the stages ----------------------------------------------------------

    def encoder(self, kind, name, level, seed):
        """A proprioception-tuned encoder of one (configuration, level, seed)"""
        robot_exp, robot_run = self.configs[name]["levels"][level]
        output_size = robot_output_size(Config().get_experiment(robot_exp, robot_run, create_data_dir=False))
        values = dict(VGG19 if kind == "vgg19" else VIT)
        values.update({
            "name": f"{kind}-128", "robot_exp": robot_exp, "robot_run": robot_run,
            "output_size": output_size, "epochs": self.p["epochs_sp"], "seed": seed,
            "training_data": self.items(name, "sp_training", self.p["sp_max_demos"]),
            "validation_data": self.items(name, "sp_validation", self.p["sp_max_demos"])})
        if kind == "vgg19":
            family, run = "sensorprocessing_propriotuned_cnn", f"pt_vgg19_128_{name}_{level}_s{seed}"
        else:
            family, run = "sensorprocessing_propriotuned_Vit", f"pt_vit_128_{name}_{level}_s{seed}"
        self.write(family, run, values)
        self.entries.append(flow_entry(f"Train_{run}", family, run, 0, self.p["creation_style"]))
        return family, run

    def vp(self, kind, sp, name, level, seed):
        """The regressor stage of an encoder; it also computes mean and median"""
        sp_family, sp_run = sp
        robot_exp, robot_run = self.configs[name]["levels"][level]
        run = f"selfvp_{kind}_{name}_{level}_s{seed}"
        self.write("visual_proprioception_transfer", run, {
            "method": kind, "target": f"{name}_{level}", "seed": seed,
            "sp_experiment": sp_family, "sp_run": sp_run,
            "robot_exp": robot_exp, "robot_run": robot_run,
            "training_data": self.items(name, "vp_training"),
            "testing_data": self.items(name, "vp_testing"),
            "frame_step": self.p["frame_step"], "k_shots": self.p["k_shots"],
            "regressors": ["mlp"], "regressor_steps": self.p["regressor_steps"]})
        self.entries.append(flow_entry(f"VP_{run}", "visual_proprioception_transfer", run, 0,
                                       self.p["creation_style"]))
        self.vp_runs.append(run)
        self.cells[run] = {"config": name, "level": level, "encoder": kind, "seed": seed}

    def compare(self):
        run = f"compare_{self.p['flow_name']}"
        self.write("selfvp_compare", run, {"tocompare": self.vp_runs, "cells": self.cells})
        self.entries.append(flow_entry(f"Compare_{run}", "selfvp_compare", run, 0, self.p["creation_style"]))
        return run

    def build(self):
        """All the entries, in order: each encoder before its regressor stage,
        the comparison last"""
        for seed in self.p["seeds"]:
            for name in self.configs:
                for level in self.levels(name):
                    for kind in self.p["encoders"]:
                        self.vp(kind, self.encoder(kind, name, level, seed), name, level, seed)
        return self.entries, self.compare()
