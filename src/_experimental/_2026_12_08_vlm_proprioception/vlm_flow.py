"""
vlm_flow.py

The generator of the VLM proprioception flow (Flow_VLMProprioception.ipynb;
DESIGN-VLMProprioception.md). For every configuration, level and seed it
writes into the flow workspace:
- the baseline stage: the regressor stages (visual_proprioception_transfer)
  of the own encoders (encoders) and of the training-free R1 encoders (r1),
  at k_shots (normally [None]: the whole training set); each also writes the
  mean and median predictors;
- one vlm_proprioception stage per VLM backend (vlm) and number of examples
  (n_examples) in the context, on the same test frames (the same frame_step);
  or, with vlm_conditions, one stage per condition and seed of the condition,
  after all the baselines (paper repository, design/historic/PLAN-VLMComparison-Norris.md);
- one vlm_compare run over all of them.

The robot description of a configuration and level is prompts/robots/<configuration>_<level>.md.
"""
import sys
sys.path.append("../..")

from exp_run_config import Config
Config.PROJECTNAME = "BerryPicker"

from flow import flow_entry
from _experimental._2026_12_07_proprio_transfer.selfvp_flow import FAMILIES as SELFVP_FAMILIES, SelfVPFlow

FAMILIES = SELFVP_FAMILIES + ["vlm_proprioception", "vlm_experience", "vlm_compare"]


class VLMFlow(SelfVPFlow):
    """params: those of SelfVPFlow (encoders: the own encoders, may be empty), and
    r1 (a list of "vgg19", "vit"), vlm (a list of backend specs: name plus the
    backend fields of a vlm_proprioception run), n_examples (a list of N) and
    max_test_frames (None: all the test frames). vlm_conditions (None: every VLM of vlm with
    the defaults of the stage, P0 and random examples, for every seed): a list of
    {id, vlm (a name of vlm), prompt_version, example_selection, seeds}, and optionally
    description (the robot description of P2, a path from src/_experimental where {target} stands
    for <configuration>_<level>), fallback (median or middle), visual_check, learn (true: a
    vlm_experience stage first, whose corrections the condition uses) and recalibrated_by (the ID
    of a condition with learn: adds the recalibrated control of this one); vlm_learning: the fields
    of the vlm_experience stages that differ from their defaults; vlm_test_group: the frames the
    VLMs are asked, vp_testing or, to develop a prompt, vp_validation; vlm_pairs: the
    [numerator, denominator, question] condition IDs of the paired ratios of the comparison;
    vlm_repeats: [condition, condition] IDs with the same settings, for the repeatability"""

    def __init__(self, params):
        super().__init__(params)
        self.vlm_runs = []
        self.recalibrated = []

    def randproj(self, kind, seed):
        """The R1 encoder of TransferFlow.randproj_cnn / randproj_vit; training-free, no stage"""
        if kind == "vgg19":
            family, run = "sensorprocessing_random_projection_cnn", f"rp_vgg19_pool4_128_s{seed}"
            values = {"model": "VGG19RandomProjection", "latent_size": 128,
                      "feature_pool_size": [4, 4], "projection_seed": 41983 + seed}
        else:
            family, run = "sensorprocessing_transfer_randproj_vit", f"rp_vit_b_16_128_s{seed}"
            values = {"latent_size": 128, "projection_seed": 52817 + seed}
        self.write(family, run, values)
        return family, run

    def vlm(self, spec, name, level, n, seed, condition=None):
        """One VLM stage: backend spec, N examples, on the vp groups of the configuration;
        with a condition, its prompt version and example selection, named by its ID"""
        robot_exp, robot_run = self.configs[name]["levels"][level]
        run = f"vlm_{condition['id'] if condition else spec['name']}_T{n}_{name}_{level}_s{seed}"
        values = {key: value for key, value in spec.items() if key != "name"}
        if condition:
            values.update({"condition": condition["id"], "prompt_version": condition["prompt_version"],
                           "example_selection": condition["example_selection"]})
            if "description" in condition:
                values["description"] = condition["description"].format(target=f"{name}_{level}")
            for key in ["fallback", "visual_check"]:
                if key in condition:
                    values[key] = condition[key]
        values.update({
            "method": condition["id"] if condition else f"T{n}", "target": f"{name}_{level}", "seed": seed,
            "robot_exp": robot_exp, "robot_run": robot_run, "prompt": f"{name}_{level}.md",
            "training_data": self.items(name, "vp_training"),
            "testing_data": self.items(name, self.p["vlm_test_group"]),
            "frame_step": self.p["frame_step"], "n_examples": n,
            "max_test_frames": self.p["max_test_frames"]})
        if condition and condition.get("learn"):
            values["corrections"] = self.learn(condition["id"], n, name, level, seed, values)
        if condition and "recalibrated_by" in condition:
            self.recalibrated.append([run, self.learning_run(condition["recalibrated_by"], n, name, level, seed)])
        self.write("vlm_proprioception", run, values)
        self.entries.append(flow_entry(f"VLM_{run}", "vlm_proprioception", run, 0, self.p["creation_style"]))
        self.vlm_runs.append(run)

    def learning_run(self, condition_id, n, name, level, seed):
        return f"learn_{condition_id}_T{n}_{name}_{level}_s{seed}"

    def learn(self, condition_id, n, name, level, seed, values):
        """The learning stage of a condition: the settings of its reading stage, on vp_training"""
        run = self.learning_run(condition_id, n, name, level, seed)
        skip = ["condition", "method", "testing_data", "max_test_frames"]
        self.write("vlm_experience", run, {**{key: value for key, value in values.items() if key not in skip},
                                           **self.p["vlm_learning"]})
        self.entries.append(flow_entry(f"Learn_{run}", "vlm_experience", run, 0, self.p["creation_style"]))
        return run

    def compare(self):
        run = f"compare_{self.p['flow_name']}"
        tocompare = ([["visual_proprioception_transfer", r] for r in self.vp_runs]
                     + [["vlm_proprioception", r] for r in self.vlm_runs])
        self.write("vlm_compare", run, {"tocompare": tocompare, "pairs": self.p["vlm_pairs"],
                                        "repeats": self.p["vlm_repeats"],
                                        "recalibrated": self.recalibrated})
        self.entries.append(flow_entry(f"Compare_{run}", "vlm_compare", run, 0, self.p["creation_style"]))
        return run

    def build(self):
        """The baselines and the VLM stages of every cell, the comparison last"""
        for seed in self.p["seeds"]:
            for name in self.p["configs"]:
                for level in self.levels(name):
                    for kind in self.p["encoders"]:
                        self.vp(kind, self.encoder(kind, name, level, seed), name, level, seed)
                    for kind in self.p["r1"]:
                        self.vp(f"R1-{kind}", self.randproj(kind, seed), name, level, seed)
                    if self.p["vlm_conditions"] is None:
                        for spec in self.p["vlm"]:
                            for n in self.p["n_examples"]:
                                self.vlm(spec, name, level, n, seed)
        specs = {spec["name"]: spec for spec in self.p["vlm"]}
        for condition in self.p["vlm_conditions"] or []:
            for seed in condition["seeds"]:
                for name in self.p["configs"]:
                    for level in self.levels(name):
                        for n in self.p["n_examples"]:
                            self.vlm(specs[condition["vlm"]], name, level, n, seed, condition)
        return self.entries, self.compare()
