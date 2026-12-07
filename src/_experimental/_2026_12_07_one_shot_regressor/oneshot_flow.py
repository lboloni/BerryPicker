"""
oneshot_flow.py

The generator of the one-shot regressor flow (Flow_OneShotRegressor.ipynb,
PLAN-OneShotRegressor.md). OneShotFlow extends TransferFlow, whose pack import,
encoder runs and regressor stages (the K-shot ridge references) it reuses, and
adds the stages of this experiment:

1. oneshot_latents: the latents of a group of a pack under an encoder;
2. oneshot_task: the drawn single image, the source regressor R_F, the mask;
3. oneshot_baselines: the baselines without an agent;
4. oneshot_session: one session of an agent (scripted or LLM) in a condition,
   with the separation analyses of the session;
5. oneshot_compare: the comparison of everything.
"""
import sys
sys.path.append("../..")

from exp_run_config import Config
Config.PROJECTNAME = "BerryPicker"

from flow import flow_entry
from visual_proprioception.transfer.transfer_flow import FAMILIES as TRANSFER_FAMILIES, TransferFlow

FAMILIES = TRANSFER_FAMILIES + ["oneshot_latents", "oneshot_task", "oneshot_baselines",
                                "oneshot_session", "oneshot_compare"]

# the encoders: how the flow creates them and how the writer is told about them
ENCODERS = {
    "randproj-vit_b_16": "E is the ImageNet-pretrained ViT-B/16 image model (its 768-dimensional CLS token, "
                         "L2-normalized), followed by a fixed random projection with entries +1 or -1, scaled by "
                         "1/sqrt({latent_size}), to {latent_size} dimensions. It was never trained on any robot. "
                         "Input: a 224 x 224 RGB image.",
    "single-vgg19": "E is the ImageNet-pretrained VGG19 image model (its frozen convolutional features), followed "
                    "by a two-layer projection to {latent_size} dimensions that was trained, together with a "
                    "regression head, to predict the joint positions of the Franka Panda from images of it. "
                    "Input: a 256 x 256 RGB image.",
}


class OneShotFlow(TransferFlow):
    """params: those of TransferFlow that its generators use (flow_name,
    datasets_run, latent_size, frame_step, epochs_sp, k_shots, regressors,
    regressor_steps, eval_group, creation_style), and
        target, source, encoders (keys of ENCODERS), seed, image_seeds, mask,
        sam_checkpoint, ridge_lambda, source_frame_step, conditions, agents
        ([{"agent": "scripted"} or {"agent": "llm", "model", "effort"}]),
        sessions, tool_budgets, compute_off
    """

    def __init__(self, params):
        super().__init__({**params, "packs": [params["target"], params["source"]]})
        self.latent_runs = set()
        self.compared = []

    def encoder(self, name):
        if name == "randproj-vit_b_16":
            return self.randproj_vit(self.p["seed"])
        if name == "single-vgg19":
            return self.transfer_encoder("vgg19", [self.p["source"]], self.p["seed"])
        raise ValueError(f"Unknown encoder {name}")

    def latents(self, sp, pack, group, frame_step):
        """The latents of a group of a pack; one run, shared by all the stages"""
        run = f"ol_{sp[1]}_{pack}_{group}_fs{frame_step}"
        if run not in self.latent_runs:
            robot = self.packs[pack]
            self.write("oneshot_latents", run, {
                "sp_experiment": sp[0], "sp_run": sp[1],
                "robot_exp": robot["robot_exp"], "robot_run": robot["robot_run"],
                "data": self.items(pack, group), "frame_step": frame_step,
                "keep_images": pack == self.p["target"] and group == "vp_training"})
            self.entries.append(flow_entry(f"Latents_{run}", "oneshot_latents", run, 0, self.p["creation_style"]))
            self.latent_runs.add(run)
        return run

    def task(self, name, sp, image_seed):
        target, source = self.p["target"], self.p["source"]
        run = f"ot_{name}_{target}-from-{source}_img{image_seed}"
        self.write("oneshot_task", run, {
            "encoder": name, "sp_experiment": sp[0], "sp_run": sp[1],
            "encoder_description": ENCODERS[name].format(latent_size=self.p["latent_size"]),
            "target": target, "source": source,
            "target_robot_exp": self.packs[target]["robot_exp"], "target_robot_run": self.packs[target]["robot_run"],
            "source_robot_exp": self.packs[source]["robot_exp"], "source_robot_run": self.packs[source]["robot_run"],
            "target_latents": self.latents(sp, target, "vp_training", 1),
            "test_latents": self.latents(sp, target, self.p["eval_group"], 1),
            "source_latents": self.latents(sp, source, "vp_training", self.p["source_frame_step"]),
            "image_seed": image_seed, "mask": self.p["mask"], "sam_checkpoint": self.p["sam_checkpoint"],
            "ridge_lambda": self.p["ridge_lambda"]})
        self.entries.append(flow_entry(f"Task_{run}", "oneshot_task", run, 0, self.p["creation_style"]))
        return run

    def baselines(self, task):
        run = f"ob_{task}"
        self.write("oneshot_baselines", run, {"task_run": task})
        self.entries.append(flow_entry(f"Baselines_{run}", "oneshot_baselines", run, 0, self.p["creation_style"]))
        self.compared.append(["oneshot_baselines", run])

    def session(self, task, condition, agent, budget, compute, index):
        label = agent["agent"] if agent["agent"] == "scripted" else agent["model"]
        run = f"os_{task}_{condition}_{label}_b{budget}{'' if compute else '-nocompute'}_s{index}"
        self.write("oneshot_session", run, {
            "task_run": task, "condition": condition, "tool_budget": budget, "compute": compute,
            "session_index": index, **agent})
        self.entries.append(flow_entry(f"Session_{run}", "oneshot_session", run, 0, self.p["creation_style"]))
        self.compared.append(["oneshot_session", run])

    def compare(self):
        run = f"compare_{self.p['flow_name']}"
        self.write("oneshot_compare", run, {"tocompare": self.compared})
        self.entries.append(flow_entry(f"Compare_{run}", "oneshot_compare", run, 0, self.p["creation_style"]))
        return run

    def build(self):
        """All the entries, in order: encoders, latents and tasks, baselines and
        the K-shot references, the sessions, the comparison"""
        for name in self.p["encoders"]:
            sp = self.encoder(name)
            self.vp(f"{name}-ref", sp, self.p["target"], self.p["seed"])
            self.compared.append(["visual_proprioception_transfer", self.vp_runs[-1]])
            for image_seed in self.p["image_seeds"]:
                task = self.task(name, sp, image_seed)
                self.baselines(task)
                for condition in self.p["conditions"]:
                    if condition[1] == "3" and not self.p["mask"]:
                        continue  # A3 and B3 need the mask
                    for agent in self.p["agents"]:
                        budgets = self.p["tool_budgets"] if condition[1] in "23" else [0]
                        for budget in budgets:
                            sessions = 1 if agent["agent"] == "scripted" else self.p["sessions"]
                            for index in range(sessions):
                                self.session(task, condition, agent, budget, True, index)
                                if self.p["compute_off"] and agent["agent"] == "llm" and condition[1] in "23":
                                    self.session(task, condition, agent, budget, False, index)
        return self.entries, self.compare()
