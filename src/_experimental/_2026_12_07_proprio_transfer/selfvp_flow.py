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

Optionally (PLAN-Norris.md, Part A):
- r1: the generic encoders R1 (random projection of VGG-19 or ViT features)
  as regressor stages on every (configuration, level, seed);
- transfers: [source, target, level] triples; the regressor stage on the
  target uses the source's own encoder. Source and target must be different
  robots (the robot is the configuration name up to the first "-");
- pending_only: the queue keeps only the stages whose results have no
  time_done, and the comparison; all_entries keeps the full queue.
- b4: configurations that also get B4, the own encoder trained on 100 of
  their sp_training frames (estimator B4-<encoder>);
- seg_self: [segmented source, target, level] on the same camera: the
  segmented encoder tested on the original or real-time segmented frames.

Segmented frames are configurations of their own: <configuration>-seg (the
offline segmentation, for sources) and <configuration>-segrt (the real-time
one, for targets), on the packs of build_segmented_packs.py. Rule 2 of
PLAN-Norris.md is checked in transfer().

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
    "selfvp_compare", "selfvp_transfer_compare",
    "sensorprocessing_conv_vae_neo", "sensorprocessing_vae_gan"]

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


# the variants of the generic encoders (DESIGN-Methods.md, "G: the family of
# generic encoders"): the R1 of the kind, with these changes
GENERIC = {
    "G-resnet50": ("vgg19", {"model": "ResNet50RandomProjection", "feature_pool_size": [2, 2]}),
    "G-vit-l": ("vit", {"vit_model": "vit_l_16"}),
    "G-vgg19-z32": ("vgg19", {"latent_size": 32}),
    "G-vgg19-z512": ("vgg19", {"latent_size": 512}),
    "G-vit-z32": ("vit", {"latent_size": 32}),
    "G-vit-z512": ("vit", {"latent_size": 512}),
    "G-vit-full": ("vit", {"latent_size": 768}),
    "G-vgg19-p1": ("vgg19", {"feature_pool_size": [1, 1]}),
    "G-vgg19-p2": ("vgg19", {"feature_pool_size": [2, 2]}),
    "G-vgg19-p7": ("vgg19", {"feature_pool_size": [7, 7]}),
    "G-vgg19-rand": ("vgg19", {"backbone_weights": None}),
    "G-vit-rand": ("vit", {"pretrained_backbone": False}),
}


# the VAEs of PLAN-Norris-2026-12-09, section 2.3: the family of each kind, and
# the settings of its runs (vae-neo: those of the run sp_vae_neo_128_128px)
VAE_FAMILY = {"vae-neo": "sensorprocessing_conv_vae_neo", "vae-gan": "sensorprocessing_vae_gan"}
VAE_GAN = {"image_size": [128, 128], "pixel_weight": 300, "epochs": 300, "latent_size": 128}


def recipe_name(recipe):
    """The recipe of an encoder run in its name: e<epochs>_lr<learning rate>_fz<1 or 0>"""
    lr = f'{recipe["learning_rate"]:.10f}'.rstrip("0").rstrip(".")
    return f'e{recipe["epochs"]}_lr{lr}_fz{int(recipe["freeze"])}'


def base_config(name):
    """The configuration without its segmentation suffix (-seg: offline, -segrt: real time)"""
    for suffix in ("-segrt", "-seg"):
        if name.endswith(suffix):
            return name[:-len(suffix)]
    return name


def gpu_runner(gpus):
    """A notebook_runner of run_flow that runs each stage on a free GPU, with
    the kernel berrypicker-gpu<i> (the BerryPicker kernel with
    CUDA_VISIBLE_DEVICES=<i>); use it with workers=len(gpus)."""
    import queue
    from exprunflow.flow import run_notebook
    free = queue.Queue()
    for gpu in gpus:
        free.put(gpu)

    def runner(entry, *args, **kwargs):
        gpu = free.get()
        try:
            return run_notebook(entry, *args, kernel_name=f"berrypicker-gpu{gpu}", **kwargs)
        finally:
            free.put(gpu)
    return runner


class SelfVPFlow:
    """Generates the exp/runs and the flow entries of the self visual proprioception flow.

    params (the parameters of the flow notebook):
        flow_name, datasets_run, configs, levels (None: all the levels of a
        configuration), encoders, seeds, k_shots, frame_step, epochs_sp,
        sp_max_demos (None: all the sp_training demonstrations), regressor_steps,
        creation_style; optional: r1 (default []), transfers (default []),
        pending_only (default False), b4 (default []), seg_self (default []),
        generic (default []: the configurations that get the GENERIC variants),
        vae (default []: the configurations that get a VAE Neo and a VAE-GAN,
        with a regressor stage per level), epochs_vae (default None: the
        epochs of the settings),
        selection (default False: with it, every regressor stage gets a
        selection stage <run>_sel, listed in sel_runs, not compared)
    """

    def __init__(self, params):
        self.p = params
        datasets = Config().get_experiment("transfer_datasets", params["datasets_run"], create_data_dir=False)
        self.configs = {name: datasets["configs"][name] for name in params["configs"]}
        self.entries = []
        self.vp_runs = []
        self.sel_runs = []
        self.cells = {}
        self.trained = set()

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

    def recipe(self, kind, recipe=None):
        """The recipe of an encoder: epochs, learning_rate, freeze (False: fully
        fine-tuned). The default: epochs_sp, the learning rate of the kind, frozen."""
        default = {"epochs": self.p["epochs_sp"],
                   "learning_rate": (VGG19 if kind == "vgg19" else VIT)["learning_rate"], "freeze": True}
        return dict(default, **(recipe or {}))

    def encoder(self, kind, name, level, seed, recipe=None):
        """A proprioception-tuned encoder of one (configuration, level, seed),
        with its recipe (self.recipe) in the run name"""
        robot_exp, robot_run = self.configs[name]["levels"][level]
        output_size = robot_output_size(Config().get_experiment(robot_exp, robot_run, create_data_dir=False))
        recipe = self.recipe(kind, recipe)
        values = dict(VGG19 if kind == "vgg19" else VIT)
        values.update({
            "name": f"{kind}-128", "robot_exp": robot_exp, "robot_run": robot_run,
            "output_size": output_size, "epochs": recipe["epochs"], "seed": seed,
            "learning_rate": recipe["learning_rate"], "freeze_feature_extractor": recipe["freeze"],
            "training_data": self.items(name, "sp_training", self.p["sp_max_demos"]),
            "validation_data": self.items(name, "sp_validation", self.p["sp_max_demos"])})
        if kind == "vgg19":
            family, run = "sensorprocessing_propriotuned_cnn", f"pt_vgg19_128_{name}_{level}_{recipe_name(recipe)}_s{seed}"
        else:
            family, run = "sensorprocessing_propriotuned_Vit", f"pt_vit_128_{name}_{level}_{recipe_name(recipe)}_s{seed}"
        if run not in self.trained:
            self.write(family, run, values)
            self.entries.append(flow_entry(f"Train_{run}", family, run, 0, self.p["creation_style"]))
            self.trained.add(run)
        return family, run

    def randproj(self, kind, seed, variant=None):
        """The generic encoder R1 (as TransferFlow.randproj_cnn / randproj_vit), or
        one of its GENERIC variants (run gen_<variant>_s<seed>); not trained"""
        if kind == "vgg19":
            family, run = "sensorprocessing_random_projection_cnn", f"rp_vgg19_pool4_128_s{seed}"
            values = {"model": "VGG19RandomProjection", "latent_size": 128,
                      "feature_pool_size": [4, 4], "projection_seed": 41983 + seed}
        else:
            family, run = "sensorprocessing_transfer_randproj_vit", f"rp_vit_b_16_128_s{seed}"
            values = {"latent_size": 128, "projection_seed": 52817 + seed}
        if variant is not None:
            run = f"gen_{variant}_s{seed}"
            values.update(GENERIC[variant][1])
        self.write(family, run, values)
        return family, run

    def vae(self, kind, name, seed):
        """A VAE (kind vae-neo or vae-gan) of one (configuration, seed), trained on
        sp_training and validated on sp_validation. Its run name has no level:
        every level of the configuration uses the same VAE."""
        family = VAE_FAMILY[kind]
        if kind == "vae-neo":
            path = pathlib.Path(Config().get_exprun_path(), family, "sp_vae_neo_128_128px.yaml")
            values = yaml.safe_load(open(path))
        else:
            values = dict(VAE_GAN)
        values.update({"random_seed": 73017 + seed,
                       "training_data": self.items(name, "sp_training", self.p["sp_max_demos"]),
                       "validation_data": self.items(name, "sp_validation", self.p["sp_max_demos"])})
        if self.p.get("epochs_vae"):
            values["epochs"] = self.p["epochs_vae"]
        run = f"{kind}_128_{name}_s{seed}"
        if run not in self.trained:
            self.write(family, run, values)
            self.entries.append(flow_entry(f"Train_{run}", family, run, 0, self.p["creation_style"]))
            self.trained.add(run)
        return family, run

    def generic(self, name, level, seed):
        """The regressor stages of the GENERIC variants on a configuration"""
        for variant, (kind, _) in GENERIC.items():
            self.vp(kind, self.randproj(kind, seed, variant), name, level, seed, estimator=variant,
                    run=f"selfvp_{variant}_{name}_{level}_s{seed}")

    def transfer(self, kind, source, target, level, seed, same_robot=False):
        """The regressor stage on the target with the own encoder of the source.
        Rule 1: source and target are different robots, unless same_robot (a
        segmented encoder tested on its own camera: seg_self). Rule 2: a
        segmented target (-segrt, real-time) needs a segmented source (-seg,
        offline); offline-segmented frames are never a target."""
        if same_robot != (source.split("-")[0] == target.split("-")[0]):
            raise ValueError(f"{source} -> {target}: a transfer must be between different robots")
        if same_robot and base_config(source) != base_config(target):
            raise ValueError(f"{source} -> {target}: seg_self must stay on the same camera")
        if target.endswith("-seg") or source.endswith("-segrt"):
            raise ValueError(f"{source} -> {target}: sources are segmented offline, targets in real time")
        if target.endswith("-segrt") and not source.endswith("-seg"):
            raise ValueError(f"{source} -> {target}: rule 2, never a cluttered source with a segmented target")
        prefix = "self" if same_robot else "transfer"
        self.vp(kind, self.encoder(kind, source, level, seed), target, level, seed,
                estimator=f"{prefix}-{kind}-from-{source}",
                run=f"selfvp_{prefix}_{kind}_{source}_to_{target}_{level}_s{seed}")

    def b4(self, kind, name, level, seed):
        """B4: the own encoder of the configuration trained on 100 of its sp_training frames"""
        family, run = self.encoder(kind, name, level, seed)
        values = yaml.safe_load(open(pathlib.Path(Config().get_exprun_path(), family, run + ".yaml")))
        run = run[:-len(f"_s{seed}")] + f"_k100_s{seed}"
        if run not in self.trained:
            self.write(family, run, dict(values, training_frames=100))
            self.entries.append(flow_entry(f"Train_{run}", family, run, 0, self.p["creation_style"]))
            self.trained.add(run)
        self.vp(kind, (family, run), name, level, seed, estimator=f"B4-{kind}",
                run=f"selfvp_b4-{kind}_{name}_{level}_s{seed}")

    def vp(self, kind, sp, name, level, seed, estimator=None, run=None):
        """The regressor stage of an encoder on a configuration; it also computes
        mean and median. estimator: the name in the comparison (default: kind)."""
        sp_family, sp_run = sp
        robot_exp, robot_run = self.configs[name]["levels"][level]
        run = run or f"selfvp_{kind}_{name}_{level}_s{seed}"
        estimator = estimator or kind
        self.write("visual_proprioception_transfer", run, {
            "method": estimator, "target": f"{name}_{level}", "seed": seed,
            "sp_experiment": sp_family, "sp_run": sp_run,
            "robot_exp": robot_exp, "robot_run": robot_run,
            "training_data": self.items(name, "vp_training"),
            "testing_data": self.items(name, "vp_testing"),
            "frame_step": self.p["frame_step"], "k_shots": self.p["k_shots"],
            "regressors": ["mlp"], "regressor_steps": self.p["regressor_steps"]})
        self.entries.append(flow_entry(f"VP_{run}", "visual_proprioception_transfer", run, 0,
                                       self.p["creation_style"]))
        self.vp_runs.append(run)
        self.cells[run] = {"config": name, "level": level, "encoder": estimator, "seed": seed}
        if self.p.get("selection", False):
            self.selection_stage(run)

    def selection_stage(self, run):
        """The selection stage <run>_sel of a regressor stage (W3 of
        PLAN-Norris-2026-12-09): trained on the vp_training demonstrations that
        are not in sp_validation, tested on sp_validation, K = all, mlp. Every
        choice between settings reads these stages, never vp_testing."""
        path = pathlib.Path(Config().get_exprun_path(), "visual_proprioception_transfer", run + ".yaml")
        values = yaml.safe_load(open(path))
        name = self.cells[run]["config"]
        # a demonstration is copied into each of its groups under another name
        sources = self.selections[self.configs[name]["pack"]]["_sources"]
        validation = self.items(name, "sp_validation")
        held_out = {sources[demo] for _, demo, _ in validation}
        training = [item for item in self.items(name, "vp_training") if sources[item[1]] not in held_out]
        sel = run + "_sel"
        self.write("visual_proprioception_transfer", sel, dict(
            values, training_data=training, testing_data=validation, k_shots=[None], regressors=["mlp"]))
        self.entries.append(flow_entry(f"VP_{sel}", "visual_proprioception_transfer", sel, 0,
                                       self.p["creation_style"]))
        self.sel_runs.append(sel)

    def compare(self):
        """The comparison of all the regressor stages; with transfers, then the
        comparison of the transfers with R1 and their success marks"""
        run = f"compare_{self.p['flow_name']}"
        self.write("selfvp_compare", run, {"tocompare": self.vp_runs, "cells": self.cells})
        self.entries.append(flow_entry(f"Compare_{run}", "selfvp_compare", run, 0, self.p["creation_style"]))
        if self.p.get("transfers"):
            transfers = f"transfers_{self.p['flow_name']}"
            self.write("selfvp_transfer_compare", transfers, {"compare_run": run})
            self.entries.append(flow_entry(f"CompareTransfers_{transfers}", "selfvp_transfer_compare", transfers, 0,
                                           self.p["creation_style"]))
        return run

    def pending(self, entries):
        """The entries whose results directory has no time_done in its exprun.yaml
        (the test of get_flow_report)"""
        results = pathlib.Path(Config().get_results_path())
        def done(entry):
            path = results / entry["experiment"] / entry["run"] / "exprun.yaml"
            return path.exists() and Config.TIME_DONE in (yaml.safe_load(open(path)) or {})
        return [entry for entry in entries if not done(entry)]

    def phased(self):
        """The queue in two parallel phases, the encoders ("sp"), then the
        regressor stages ("vp"); the comparisons alone, last"""
        stages = [e for e in self.entries if not e["name"].startswith("Compare")]
        sp = [dict(e, phase="sp") for e in stages if e["name"].startswith("Train_")]
        vp = [dict(e, phase="vp") for e in stages if not e["name"].startswith("Train_")]
        self.entries = sp + vp + [e for e in self.entries if e["name"].startswith("Compare")]
        return self.entries

    def build(self):
        """All the entries, in order: each encoder before its regressor stage,
        the R1 and transfer stages of a seed after its own encoders, the
        comparison last. With pending_only, the finished stages are dropped
        (the comparison always reruns); all_entries keeps them."""
        for seed in self.p["seeds"]:
            for name in self.configs:
                for level in self.levels(name):
                    for kind in self.p["encoders"]:
                        self.vp(kind, self.encoder(kind, name, level, seed), name, level, seed)
                    for kind in self.p.get("r1", []):
                        self.vp(kind, self.randproj(kind, seed), name, level, seed, estimator=f"R1-{kind}",
                                run=f"selfvp_r1-{kind}_{name}_{level}_s{seed}")
                    if name in self.p.get("vae", []):
                        for kind in VAE_FAMILY:
                            self.vp(kind, self.vae(kind, name, seed), name, level, seed)
                    if name in self.p.get("generic", []):
                        self.generic(name, level, seed)
                    if name in self.p.get("b4", []):
                        for kind in self.p["encoders"]:
                            self.b4(kind, name, level, seed)
            for source, target, level in self.p.get("transfers", []):
                for kind in self.p["encoders"]:
                    self.transfer(kind, source, target, level, seed)
            for source, target, level in self.p.get("seg_self", []):
                for kind in self.p["encoders"]:
                    self.transfer(kind, source, target, level, seed, same_robot=True)
        stages = len(self.entries)
        compare_run = self.compare()
        self.all_entries = list(self.entries)
        if self.p.get("pending_only", False):
            self.entries = self.pending(self.entries[:stages]) + self.entries[stages:]
        return self.entries, compare_run
