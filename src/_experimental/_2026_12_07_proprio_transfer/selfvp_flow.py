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

The work items of PLAN-Norris-2026-12-09 add: the recipe in the encoder names
(W2), the selection stages (W3), the generic variants (W4), the VAEs (W6), and
(W7) the encoder kinds ft-vgg19, ft-vit, vae-neo, vae-gan, the dataset
variants of a transfer (VARIANTS: <config>-segmented, -exthidden, -extended),
the controls C1 (half), C2 and C3 (controls), C4 (nonrobot_vae), the
concatenated latents T-C (concat) and the warm start T-W (warm).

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


# the dataset variants of a transfer (DESIGN-Transfers.md, rule 2): the
# suffixes of the source and the target configurations
VARIANTS = {"orig->orig": ("", ""), "seg->orig": ("-segmented", ""), "seg->seg": ("-segmented", "-segmented"),
            "exth->exth": ("-exthidden", "-exthidden"), "ext->ext": ("-extended", "-extended")}
# the suffixes of the derived configurations, and the (source, target) pairs of
# suffixes a transfer may have: the variants, and the -seg/-segrt of the night
SUFFIXES = ["-segmented", "-exthidden", "-extended", "-background", "-segrt", "-seg"]
ALLOWED = set(VARIANTS.values()) | {("-seg", ""), ("-seg", "-segrt")}


def main_level(name):
    """the main level of a configuration (PLAN-Norris-2026-12-09, 2.2): L3 for the UR5, else L1"""
    return "L3" if base_config(name) == "ur5" else "L1"


def recipe_name(recipe):
    """The recipe of an encoder run in its name: e<epochs>_lr<learning rate>_fz<1 or 0>"""
    lr = f'{recipe["learning_rate"]:.10f}'.rstrip("0").rstrip(".")
    return f'e{recipe["epochs"]}_lr{lr}_fz{int(recipe["freeze"])}'


def suffix_of(name):
    """The dataset suffix of a configuration (one of SUFFIXES), or "" for the original frames"""
    return next((suffix for suffix in SUFFIXES if name.endswith(suffix)), "")


def base_config(name):
    """The configuration on the original frames (without its dataset suffix)"""
    return name[:len(name) - len(suffix_of(name))]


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
        epochs of the settings), epochs_vae_max (default {}: the most epochs
        of a VAE of each kind, rule 9.1 of PLAN-Norris-2026-12-09),
        selection (default False: with it, every regressor stage gets a
        selection stage <run>_sel, listed in sel_runs, not compared),
        recipes (default {}: the recipe of each kind vgg19, vit, ft-vgg19,
        ft-vit; an ft kind is not frozen), transfer_kinds (default: encoders),
        transfers may have a fourth element, the variant (VARIANTS),
        half (C1: configurations), controls (C2, C3: [source, target, level]),
        concat (T-C: backbones), warm (T-W: backbones), nonrobot_vae (C4:
        targets) with stl10_dir (None: no STL-10 VAE) and bg_sources
        (configurations whose -background packs are pooled), calibration
        (phase 5: {kind: [recipe, ...]}, one stage per recipe on every
        configuration, estimator cal-<kind>-<recipe name>)

    Every configuration of the datasets run can be used; the loops over
    configurations go over configs. A pack is imported when it is first used.
    """

    def __init__(self, params):
        self.p = params
        datasets = Config().get_experiment("transfer_datasets", params["datasets_run"], create_data_dir=False)
        self.configs = datasets["configs"]
        self.entries = []
        self.vp_runs = []
        self.sel_runs = []
        self.cells = {}
        self.trained = set()

    # -- packs ---------------------------------------------------------------

    def import_packs(self):
        """Imports the packs of configs and records their groups; the packs of
        the other configurations are imported when first used (selection)"""
        self.selections = {}
        for name in self.p["configs"]:
            self.selection(name)

    def selection(self, name):
        """The groups of the pack of a configuration; imports the pack once"""
        pack = self.configs[name]["pack"]
        if pack not in self.selections:
            path = pathlib.Path(Config()["demopacks_path"], pack).expanduser()
            self.selections[pack] = import_demopack(path, group_chooser_sp_vp_standard)
        return self.selections[pack]

    def items(self, name, group, max_demos=None):
        """The [demonstration run, demonstration, camera] items of a group. The
        demonstration run is the stem of the pack path (import_demopack)."""
        config = self.configs[name]
        demos = self.selection(name)[group]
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

    def encoder(self, kind, name, level, seed, recipe=None, max_demos=None, tag=""):
        """A proprioception-tuned encoder of one (configuration, level, seed),
        with its recipe (self.recipe) in the run name. max_demos (default
        sp_max_demos) limits the sp_training demonstrations; tag is added to
        the run name before the seed."""
        max_demos = max_demos or self.p["sp_max_demos"]
        robot_exp, robot_run = self.configs[name]["levels"][level]
        output_size = robot_output_size(Config().get_experiment(robot_exp, robot_run, create_data_dir=False))
        recipe = self.recipe(kind, recipe)
        values = dict(VGG19 if kind == "vgg19" else VIT)
        values.update({
            "name": f"{kind}-128", "robot_exp": robot_exp, "robot_run": robot_run,
            "output_size": output_size, "epochs": recipe["epochs"], "seed": seed,
            "learning_rate": recipe["learning_rate"], "freeze_feature_extractor": recipe["freeze"],
            "training_data": self.items(name, "sp_training", max_demos),
            "validation_data": self.items(name, "sp_validation", self.p["sp_max_demos"])})
        if kind == "vgg19":
            family, run = "sensorprocessing_propriotuned_cnn", f"pt_vgg19_128_{name}_{level}_{recipe_name(recipe)}{tag}_s{seed}"
        else:
            family, run = "sensorprocessing_propriotuned_Vit", f"pt_vit_128_{name}_{level}_{recipe_name(recipe)}{tag}_s{seed}"
        if run not in self.trained:
            self.write(family, run, values)
            self.entries.append(flow_entry(f"Train_{run}", family, run, 0, self.p["creation_style"]))
            self.trained.add(run)
        return family, run

    def own(self, kind, name, level, seed, max_demos=None, tag=""):
        """The own encoder of a kind on a configuration: vgg19, vit (frozen
        recipe), ft-vgg19, ft-vit (fully fine-tuned), vae-neo, vae-gan; the
        recipe comes from the flow parameter recipes"""
        if kind in VAE_FAMILY:
            return self.vae(kind, name, seed)
        recipe = dict(self.p.get("recipes", {}).get(kind) or {})
        if kind.startswith("ft-"):
            recipe.setdefault("freeze", False)
        return self.encoder(kind.removeprefix("ft-"), name, level, seed, recipe, max_demos, tag)

    def randproj(self, kind, seed, variant=None):
        """The generic encoder R1 (as TransferFlow.randproj_cnn / randproj_vit), or
        one of its GENERIC variants (run gen_<variant>_s<seed>), or R1b (the R1
        with the projection seed + 1000); not trained"""
        if kind == "vgg19":
            family, run = "sensorprocessing_random_projection_cnn", f"rp_vgg19_pool4_128_s{seed}"
            values = {"model": "VGG19RandomProjection", "latent_size": 128,
                      "feature_pool_size": [4, 4], "projection_seed": 41983 + seed}
        else:
            family, run = "sensorprocessing_transfer_randproj_vit", f"rp_vit_b_16_128_s{seed}"
            values = {"latent_size": 128, "projection_seed": 52817 + seed}
        if variant == "R1b":
            run = run.replace(f"_s{seed}", f"_r1b_s{seed}")
            values["projection_seed"] += 1000
        elif variant is not None:
            run = f"gen_{variant}_s{seed}"
            values.update(GENERIC[variant][1])
        self.write(family, run, values)
        return family, run

    def vae_settings(self, kind, seed):
        """The settings of a VAE run of a kind (section 2.3), with epochs_vae"""
        if kind == "vae-neo":
            path = pathlib.Path(Config().get_exprun_path(), VAE_FAMILY[kind], "sp_vae_neo_128_128px.yaml")
            values = yaml.safe_load(open(path))
        else:
            values = dict(VAE_GAN)
        values["random_seed"] = 73017 + seed
        if self.p.get("epochs_vae"):
            values["epochs"] = self.p["epochs_vae"]
        cap = (self.p.get("epochs_vae_max") or {}).get(kind)
        if cap:
            values["epochs"] = min(values["epochs"], cap)
        return values

    def train_vae(self, kind, run, values):
        """Writes the VAE run and its training stage, once"""
        family = VAE_FAMILY[kind]
        if run not in self.trained:
            self.write(family, run, values)
            self.entries.append(flow_entry(f"Train_{run}", family, run, 0, self.p["creation_style"]))
            self.trained.add(run)
        return family, run

    def vae(self, kind, name, seed):
        """A VAE (kind vae-neo or vae-gan) of one (configuration, seed), trained on
        sp_training and validated on sp_validation. Its run name has no level:
        every level of the configuration uses the same VAE."""
        return self.train_vae(kind, f"{kind}_128_{name}_s{seed}", dict(
            self.vae_settings(kind, seed),
            training_data=self.items(name, "sp_training", self.p["sp_max_demos"]),
            validation_data=self.items(name, "sp_validation", self.p["sp_max_demos"])))

    def generic(self, name, level, seed):
        """The regressor stages of the GENERIC variants on a configuration"""
        for variant, (kind, _) in GENERIC.items():
            self.vp(kind, self.randproj(kind, seed, variant), name, level, seed, estimator=variant,
                    run=f"selfvp_{variant}_{name}_{level}_s{seed}")

    def transfer(self, kind, source, target, level, seed, role="transfer"):
        """The regressor stage on the target with the own encoder of the source.
        Rule 1: a transfer is between different robots; a control (C2, C3) is
        on the same robot with another camera or domain; seg_self ("self") is
        a segmented encoder on its own camera. Rule 2: the (source, target)
        dataset suffixes are one of ALLOWED: never an original source with a
        segmented or extended target."""
        same_robot = source.split("-")[0] == target.split("-")[0]
        if same_robot != (role != "transfer"):
            raise ValueError(f"{source} -> {target}: a transfer is between different robots, a control on one")
        if (role == "self") != (base_config(source) == base_config(target)):
            raise ValueError(f"{source} -> {target}: only seg_self stays on the same camera")
        if (suffix_of(source), suffix_of(target)) not in ALLOWED:
            raise ValueError(f"{source} -> {target}: rule 2, the target is never prepared offline")
        estimator = f"{kind}-from-{source}" if kind in VAE_FAMILY else f"{role}-{kind}-from-{source}"
        source_level = level if level in self.configs[source]["levels"] else main_level(source)
        self.vp(kind, self.own(kind, source, source_level, seed), target, level, seed, estimator=estimator,
                run=f"selfvp_{role}_{kind}_{source}_to_{target}_{level}_s{seed}")

    def calibration(self, kind, recipe, name, level, seed):
        """Phase 5: the regressor stage of an own encoder (vgg19, vit, ft-vgg19, ft-vit)
        with one recipe of the calibration grid"""
        recipe = dict(recipe)
        if kind.startswith("ft-"):
            recipe.setdefault("freeze", False)
        backbone = kind.removeprefix("ft-")
        estimator = f"cal-{kind}-{recipe_name(self.recipe(backbone, recipe))}"
        self.vp(backbone, self.encoder(backbone, name, level, seed, recipe), name, level, seed,
                estimator=estimator, run=f"selfvp_{estimator}_{name}_{level}_s{seed}")

    def half(self, kind, name, level, seed):
        """C1: the own encoder trained on the first half of the sp_training
        demonstrations, on the same configuration"""
        count = len(self.items(name, "sp_training", self.p["sp_max_demos"]))
        sp = self.own(kind, name, level, seed, max_demos=(count + 1) // 2, tag="_half")
        self.vp(kind, sp, name, level, seed, estimator=f"half-{kind}",
                run=f"selfvp_half-{kind}_{name}_{level}_s{seed}")

    def concat(self, backbone, source, target, level, seed):
        """T-C: the R1 of the backbone with the latent of the source's encoder"""
        self.vp(backbone, self.randproj(backbone, seed), target, level, seed,
                estimator=f"concat-R1+transfer-{backbone}-from-{source}",
                run=f"selfvp_concat-R1+transfer-{backbone}_{source}_to_{target}_{level}_s{seed}",
                extra_sp=[list(self.own(backbone, source, level, seed))])

    def concat_references(self, backbone, target, level, seed):
        """The references of T-C on a target: the R1 with a second R1 (R1b), and
        the R1 with the target's own frozen-recipe encoder"""
        for name, extra in [("R1b", self.randproj(backbone, seed, "R1b")),
                            ("own", self.own(backbone, target, level, seed))]:
            run = f"selfvp_concat-R1+{name}-{backbone}_{target}_{level}_s{seed}"
            if run not in self.cells:
                self.vp(backbone, self.randproj(backbone, seed), target, level, seed,
                        estimator=f"concat-R1+{name}-{backbone}", run=run, extra_sp=[list(extra)])

    def warm(self, backbone, source, target, level, seed):
        """T-W: B4 of the target, with its encoder started from the source's
        frozen-recipe encoder of the backbone (init_from). It trains in the
        phase sp2, after the source encoder (phased)."""
        source_sp = self.own(backbone, source, level, seed)
        family, run, values = self.b4_encoder(backbone, target, level, seed)
        run = run[:-len(f"_s{seed}")] + f"_from-{source}_s{seed}"
        if run not in self.trained:
            self.write(family, run, dict(values, init_from=list(source_sp)))
            self.entries.append(flow_entry(f"TrainWarm_{run}", family, run, 0, self.p["creation_style"]))
            self.trained.add(run)
        self.vp(backbone, (family, run), target, level, seed, estimator=f"warm-{backbone}-from-{source}",
                run=f"selfvp_warm-{backbone}-from-{source}_{target}_{level}_s{seed}")

    def nonrobot_vae(self, kind, data, seed):
        """C4: a VAE that never saw a robot, trained on the STL-10 set (data
        "stl": stl10_dir/training, stl10_dir/validation) or on the pooled
        -background packs of bg_sources (data "bg"), every second frame"""
        if data == "stl":
            stl = pathlib.Path(self.p["stl10_dir"])
            source = {"training_images_dir": str(stl / "training"), "validation_images_dir": str(stl / "validation")}
        else:
            names = [f"{name}-background" for name in self.p["bg_sources"]]
            source = {"training_data": [item for name in names for item in self.items(name, "sp_training")],
                      "validation_data": [item for name in names for item in self.items(name, "sp_validation")],
                      "frame_stride": 2}
        return self.train_vae(kind, f"{kind}_128_{data}_s{seed}", dict(self.vae_settings(kind, seed), **source))

    def b4_encoder(self, kind, name, level, seed):
        """The encoder run of B4: the own frozen-recipe encoder of the
        configuration, trained on 100 of its sp_training frames"""
        family, run = self.own(kind, name, level, seed)
        values = yaml.safe_load(open(pathlib.Path(Config().get_exprun_path(), family, run + ".yaml")))
        return family, run[:-len(f"_s{seed}")] + f"_k100_s{seed}", dict(values, training_frames=100)

    def b4(self, kind, name, level, seed):
        """B4: the own encoder of the configuration trained on 100 of its sp_training frames"""
        family, run, values = self.b4_encoder(kind, name, level, seed)
        if run not in self.trained:
            self.write(family, run, values)
            self.entries.append(flow_entry(f"Train_{run}", family, run, 0, self.p["creation_style"]))
            self.trained.add(run)
        self.vp(kind, (family, run), name, level, seed, estimator=f"B4-{kind}",
                run=f"selfvp_b4-{kind}_{name}_{level}_s{seed}")

    def vp(self, kind, sp, name, level, seed, estimator=None, run=None, extra_sp=None):
        """The regressor stage of an encoder on a configuration; it also computes
        mean and median. estimator: the name in the comparison (default: kind);
        extra_sp: [sp_experiment, sp_run] pairs whose latents are concatenated."""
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
            "regressors": self.p.get("regressors", ["mlp", "ridge", "knn"]), "regressor_steps": self.p["regressor_steps"],
            "extra_sp": extra_sp or []})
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
        """The queue in parallel phases: the encoders ("sp"), the encoders
        started from another encoder ("sp2", T-W), then the regressor stages
        ("vp"); the comparisons alone, last"""
        stages = [e for e in self.entries if not e["name"].startswith("Compare")]
        sp = [dict(e, phase="sp") for e in stages if e["name"].startswith("Train_")]
        sp2 = [dict(e, phase="sp2") for e in stages if e["name"].startswith("TrainWarm_")]
        vp = [dict(e, phase="vp") for e in stages if not e["name"].startswith("Train")]
        self.entries = sp + sp2 + vp + [e for e in self.entries if e["name"].startswith("Compare")]
        return self.entries

    def build(self):
        """All the entries, in order: each encoder before its regressor stage,
        the R1 and transfer stages of a seed after its own encoders, the
        comparison last. With pending_only, the finished stages are dropped
        (the comparison always reruns); all_entries keeps them."""
        kinds = self.p.get("transfer_kinds", self.p["encoders"])
        for seed in self.p["seeds"]:
            for name in self.p["configs"]:
                for level in self.levels(name):
                    for kind in self.p["encoders"]:
                        self.vp(kind, self.own(kind, name, level, seed), name, level, seed)
                    for kind in self.p.get("r1", []):
                        self.vp(kind, self.randproj(kind, seed), name, level, seed, estimator=f"R1-{kind}",
                                run=f"selfvp_r1-{kind}_{name}_{level}_s{seed}")
                    for kind, recipes in self.p.get("calibration", {}).items():
                        for recipe in recipes:
                            self.calibration(kind, recipe, name, level, seed)
                    if name in self.p.get("vae", []):
                        for kind in VAE_FAMILY:
                            self.vp(kind, self.vae(kind, name, seed), name, level, seed)
                    if name in self.p.get("generic", []):
                        self.generic(name, level, seed)
                    if name in self.p.get("b4", []):
                        for kind in [kind for kind in self.p["encoders"] if kind in ENCODERS]:
                            self.b4(kind, name, level, seed)
            for name in self.p.get("half", []):
                for level in self.levels(name):
                    for kind in kinds:
                        self.half(kind, name, level, seed)
            for transfer in self.p.get("transfers", []):
                source, target, level = transfer[:3]
                variant = transfer[3] if len(transfer) > 3 else "orig->orig"
                source_suffix, target_suffix = VARIANTS[variant]
                for kind in kinds:
                    self.transfer(kind, source + source_suffix, target + target_suffix, level, seed)
                if variant == "orig->orig":
                    for backbone in self.p.get("concat", []):
                        self.concat(backbone, source, target, level, seed)
                        self.concat_references(backbone, target, level, seed)
                    for backbone in self.p.get("warm", []):
                        self.warm(backbone, source, target, level, seed)
            for source, target, level in self.p.get("controls", []):
                for kind in kinds:
                    self.transfer(kind, source, target, level, seed, role="control")
            for source, target, level in self.p.get("seg_self", []):
                for kind in self.p["encoders"]:
                    self.transfer(kind, source, target, level, seed, role="self")
            for target in self.p.get("nonrobot_vae", []):
                for level in self.levels(target):
                    for kind in VAE_FAMILY:
                        for data in (["stl"] if self.p.get("stl10_dir") else []) + ["bg"]:
                            self.vp(kind, self.nonrobot_vae(kind, data, seed), target, level, seed,
                                    estimator=f"{kind}-{data}", run=f"selfvp_{kind}-{data}_{target}_{level}_s{seed}")
        stages = len(self.entries)
        compare_run = self.compare()
        self.all_entries = list(self.entries)
        if self.p.get("pending_only", False):
            self.entries = self.pending(self.entries[:stages]) + self.entries[stages:]
        return self.entries, compare_run
