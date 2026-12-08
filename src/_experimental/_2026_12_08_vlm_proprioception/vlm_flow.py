"""
vlm_flow.py

The generator of the VLM proprioception flow (Flow_VLMProprioception.ipynb;
DESIGN-VLMProprioception.md). For every configuration, level and seed it
writes into the flow workspace:
- the baseline stage: the regressor stages (visual_proprioception_transfer)
  of the own encoders (encoders) and of the training-free R1 encoders (r1),
  at k_shots; each also writes the mean and median predictors;
- one vlm_proprioception stage per VLM backend (vlm) and number of examples
  (n_examples), on the same frames (the same frame_step) and, at K = N, the
  same training rows (kshot_rows with the same seed);
- one vlm_compare run over all of them.

The prompt of a configuration and level is prompts/<configuration>_<level>.md.
"""
import sys
sys.path.append("../..")

from exp_run_config import Config
Config.PROJECTNAME = "BerryPicker"

from flow import flow_entry
from _experimental._2026_12_07_proprio_transfer.selfvp_flow import FAMILIES as SELFVP_FAMILIES, SelfVPFlow

FAMILIES = SELFVP_FAMILIES + ["vlm_proprioception", "vlm_compare"]


class VLMFlow(SelfVPFlow):
    """params: those of SelfVPFlow (encoders: the own encoders, may be empty), and
    r1 (a list of "vgg19", "vit"), vlm (a list of backend specs: name plus the
    backend fields of a vlm_proprioception run), n_examples (a list of N) and
    max_test_frames (None: all the test frames)"""

    def __init__(self, params):
        super().__init__(params)
        self.vlm_runs = []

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

    def vlm(self, spec, name, level, n, seed):
        """One VLM stage: backend spec, N examples, on the vp groups of the configuration"""
        robot_exp, robot_run = self.configs[name]["levels"][level]
        run = f"vlm_{spec['name']}_T{n}_{name}_{level}_s{seed}"
        values = {key: value for key, value in spec.items() if key != "name"}
        values.update({
            "method": f"T{n}", "target": f"{name}_{level}", "seed": seed,
            "robot_exp": robot_exp, "robot_run": robot_run, "prompt": f"{name}_{level}.md",
            "training_data": self.items(name, "vp_training"),
            "testing_data": self.items(name, "vp_testing"),
            "frame_step": self.p["frame_step"], "n_examples": n,
            "max_test_frames": self.p["max_test_frames"]})
        self.write("vlm_proprioception", run, values)
        self.entries.append(flow_entry(f"VLM_{run}", "vlm_proprioception", run, 0, self.p["creation_style"]))
        self.vlm_runs.append(run)

    def compare(self):
        run = f"compare_{self.p['flow_name']}"
        tocompare = ([["visual_proprioception_transfer", r] for r in self.vp_runs]
                     + [["vlm_proprioception", r] for r in self.vlm_runs])
        self.write("vlm_compare", run, {"tocompare": tocompare})
        self.entries.append(flow_entry(f"Compare_{run}", "vlm_compare", run, 0, self.p["creation_style"]))
        return run

    def build(self):
        """The baselines and the VLM stages of every cell, the comparison last"""
        for seed in self.p["seeds"]:
            for name in self.configs:
                for level in self.levels(name):
                    for kind in self.p["encoders"]:
                        self.vp(kind, self.encoder(kind, name, level, seed), name, level, seed)
                    for kind in self.p["r1"]:
                        self.vp(f"R1-{kind}", self.randproj(kind, seed), name, level, seed)
                    for spec in self.p["vlm"]:
                        for n in self.p["n_examples"]:
                            self.vlm(spec, name, level, n, seed)
        return self.entries, self.compare()
