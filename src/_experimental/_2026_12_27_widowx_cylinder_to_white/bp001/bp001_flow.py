"""The flow of BP-001: its stages, its exp/runs, and the progress report."""

import json
import pathlib
import platform
import shutil
import time

import yaml

from flow import executed_notebook_path, flow_entry, format_duration, run_notebook

HERE = pathlib.Path(__file__).resolve().parent
TEMPLATES = HERE / "expruns"
ESTIMATES = HERE / "estimates.yaml"
FAMILIES = ["bp001_encoder", "bp001_compare"]
STAGES = ["Encode", "Probe", "Change", "Decode", "Inside"]
VIEWS_PACK = "widowx-cylinder-white-area-views"
# in the order of PLAN-BP-001 §3
ALL_ENCODERS = ["vgg19_ptun", "resnet50_ptun", "vit_ptun", "vae", "vae_gan", "vq_vae", "vgg19_randproj",
                "resnet50_randproj", "vgg19_untrained", "vit_randproj", "act_resnet18", "resnet18_randproj",
                "pixels_randproj", "joints"]
SMOKE = {"flow_name": "BP001_smoke", "image_sets": ["A", "D"], "encoders": ["vgg19_ptun", "joints", "pixels_randproj"],
         "pairs_pack": "widowx-cylinder-white-area-pairs-smoke"}
FULL = {"flow_name": "BP001_red_cylinder", "image_sets": list("ABCDEF"), "encoders": ALL_ENCODERS,
        "pairs_pack": "widowx-cylinder-white-area-pairs"}
GROUPS = ("training", "validation", "testing")


def template(encoder):
    return yaml.safe_load((TEMPLATES / "bp001_encoder" / f"{encoder}.yaml").read_text())


def run_name(encoder, image_set):
    return "joints" if encoder == "joints" else f"{encoder}_view{image_set}"


def is_trained(values):
    return values.get("trained", False) or values.get("act_recipe") is not None


def families(encoders):
    """The exp/run families which setup_flow copies into the workspace."""
    from robot_controller.rcco_flow import recipe_families
    result = {"robot_widowx_joints"}
    for encoder in encoders:
        values = template(encoder)
        if "sp_experiment" in values:
            result.add(values["sp_experiment"])
        if values.get("act_recipe") is not None:
            result.update(recipe_families(values["act_recipe"]))
    return sorted(result)


def list_stages(image_sets, encoders):
    """All the stages in their order: (name, stage, encoder, image set)."""
    result = []
    for image_set in image_sets:
        for encoder in encoders:
            if encoder == "joints" and image_set != image_sets[0]:
                continue
            values = template(encoder)
            first = ["Train"] if is_trained(values) else []
            for stage in first + values["stages"]:
                name = f"{stage} {encoder}" + ("" if encoder == "joints" else f" {image_set}")
                result.append((name, stage, encoder, image_set))
        result.append((f"Compare {image_set}", "Compare", None, image_set))
    return result


def check_split(views, pairs):
    """Both packs must be split in the same way, and no testing demonstration used for training."""
    if views["_sources"] != pairs["_sources"]:
        raise ValueError("The demonstrations and the pair set are not split in the same way")
    sources = {group: {views["_sources"][name] for name in views[group]} for group in ("training", "validation", "testing")}
    if sources["testing"] & (sources["training"] | sources["validation"]):
        raise ValueError("A testing demonstration is in the training data")


def write_run(expruns_path, experiment, run, values):
    with open(pathlib.Path(expruns_path, experiment, f"{run}.yaml"), "w") as f:
        yaml.dump(values, f, sort_keys=False)


def read_run(expruns_path, experiment, run):
    return yaml.safe_load(pathlib.Path(expruns_path, experiment, f"{run}.yaml").read_text())


def write_flow(expruns_path, settings, views, pairs, epochs, name):
    """The exp/runs and the entries of the flow. views, pairs: the split of the two demopacks;
    name: "Smoke test" or "Full run"."""
    for family in FAMILIES:
        shutil.copytree(TEMPLATES / family, pathlib.Path(expruns_path, family), dirs_exist_ok=True)
    image_sets, encoders = settings["image_sets"], settings["encoders"]
    seed = yaml.safe_load((TEMPLATES / "bp001_encoder" / "_defaults_bp001_encoder.yaml").read_text())["random_seed"]
    entries = []
    for title, stage, encoder, image_set in list_stages(image_sets, encoders):
        camera = f"view{image_set}"
        if stage == "Compare":
            finished = image_sets[:image_sets.index(image_set) + 1]
            run = "compare_" + "".join(finished)
            write_run(expruns_path, "bp001_compare", run, {
                "flow_part": name, "image_sets": finished, "last": finished == image_sets, "encoders": encoders,
                "runs": [[s, e, run_name(e, s)] for s in finished for e in encoders],
                "views_pack": VIEWS_PACK, "pairs_pack": settings["pairs_pack"]})
            entries.append(flow_entry(title, "bp001_compare", run, 0, "exist-ok"))
            continue
        values = template(encoder)
        # the data of the trainings: the training and validation part of the demonstrations, in this camera
        data = {f"{group}_data": [[VIEWS_PACK, demo, camera] for demo in views[group]]
                for group in ("training", "validation")}
        trained = {"random_seed": seed} | ({} if epochs is None else {"epochs": epochs})
        if "sp_template" in values:
            family, template_run = values["sp_experiment"], values["sp_template"]
            values["sp_run"] = f"{template_run}_{camera}" if values["trained"] else f"bp001_{encoder}"
            if stage == "Train" or not values["trained"]:
                base = read_run(expruns_path, family, template_run) | values["sp_values"]
                write_run(expruns_path, family, values["sp_run"], base | (data | trained if values["trained"] else {}))
            if stage == "Train":
                entries.append(flow_entry(title, family, values["sp_run"], 0, "exist-ok"))
                continue
        if "act_recipe" in values:
            values["act_run"] = None if values["act_recipe"] is None else f"{values['act_recipe']}_{camera}"
            if stage == "Train":
                recipe = read_run(expruns_path, "robot_controller_training", values["act_recipe"]) | data
                recipe["random_seed"] = seed
                if epochs is not None:
                    recipe["stages"][0]["epochs"] = epochs
                write_run(expruns_path, "robot_controller_training", values["act_run"], recipe)
                entries.append(flow_entry(title, "robot_controller_training", values["act_run"], 0, "exist-ok"))
                continue
        values["camera"] = camera
        for field, pack, split in (("demonstrations", VIEWS_PACK, views), ("pair_set", settings["pairs_pack"], pairs)):
            values[field] = {group: [[pack, demo, camera] for demo in split[group]] for group in GROUPS}
        write_run(expruns_path, "bp001_encoder", run_name(encoder, image_set), values)
        entries.append(flow_entry(title, "bp001_encoder", run_name(encoder, image_set), STAGES.index(stage), "exist-ok"))
    return entries


def finished_time(entry, notebooks_path):
    """The seconds of a stage which has run to its end; otherwise None."""
    path = executed_notebook_path(entry, notebooks_path)
    if not path.exists():
        return None
    papermill = json.loads(path.read_text())["metadata"].get("papermill", {})
    if papermill.get("end_time") is None or papermill.get("exception"):
        return None
    return papermill["duration"]


def estimate_of(estimates, name):
    """The seconds of the most special name: with the image set, without it, only the stage."""
    words = name.split(" ")
    while " ".join(words) not in estimates:
        words.pop()
    return estimates[" ".join(words)]


class Progress:
    """progress.md for people and progress.json for programs, in the workspace."""

    def __init__(self, workspace, names, estimates, clock=time.time):
        self.workspace, self.clock = pathlib.Path(workspace), clock
        self.started = clock()
        self.stages = [{"name": name, "state": "waiting", "seconds": None, "estimate": estimate_of(estimates, name)}
                       for name in names]
        self.error = None

    def set(self, name, state, seconds=None, error=None):
        stage, = [s for s in self.stages if s["name"] == name]
        stage.update(state=state, seconds=seconds)
        if state == "running":
            stage["since"] = self.clock()
        self.error = error
        self.write()

    def summary(self):
        now = self.clock()
        done = [s for s in self.stages if s["state"] == "done"]
        used = sum(s["seconds"] for s in done)
        # the measured time of the finished stages corrects the estimates of the others
        factor = used / sum(s["estimate"] for s in done) if done else 1.0
        left = sum(s["estimate"] * factor for s in self.stages if s["state"] in ("waiting", "failed"))
        current = None
        for s in self.stages:
            if s["state"] == "running":
                elapsed = now - s["since"]
                used += elapsed
                left += max(s["estimate"] * factor - elapsed, 0)
                current = {"name": s["name"], "elapsed": elapsed, "expected": s["estimate"] * factor,
                           "longer_than_expected": elapsed > s["estimate"] * factor}
        return {"workspace": self.workspace.name, "machine": platform.node(), "updated": now, "started": self.started,
                "done": len(done), "stages": self.stages, "used": used, "left": left, "factor": factor,
                "current": current, "error": self.error}

    def write(self):
        summary = self.summary()
        for name, text in (("progress.json", json.dumps(summary, indent=1)), ("progress.md", progress_text(summary))):
            part = self.workspace / f"{name}.part"
            part.write_text(text)
            part.replace(self.workspace / name)  # a reader never sees half a file

    def runner(self, entry, expruns_path, results_path, notebooks_path):
        """The notebook_runner of run_flow."""
        self.set(entry["name"], "running")
        started = self.clock()
        try:
            run_notebook(entry, expruns_path, results_path, notebooks_path)
        except BaseException as error:
            self.set(entry["name"], "failed", self.clock() - started, f"{type(error).__name__}: {error}"[-1500:])
            raise
        self.set(entry["name"], "done", self.clock() - started)


def progress_text(p):
    clock = lambda t: time.strftime("%H:%M:%S", time.localtime(t))
    lines = [f"# {p['workspace']} on {p['machine']}", "",
             f"Updated {clock(p['updated'])}, running since {clock(p['started'])}.", "",
             f"{p['done']} of {len(p['stages'])} stages done. Time used {format_duration(p['used'])}."]
    if p["done"] < len(p["stages"]):
        lines[-1] += (f" Time left about {format_duration(p['left'])}, finished about "
                      f"{clock(p['updated'] + p['left'])}.")
    if p["current"]:
        now = p["current"]
        lines += ["", f"Now: {now['name']}, for {format_duration(now['elapsed'])} of about "
                      f"{format_duration(now['expected'])}" + (", longer than expected." if now["longer_than_expected"] else ".")]
    if p["error"]:
        lines += ["", "**Failed.**", "", "```text", p["error"], "```"]
    lines += ["", "| Stage | State | Time | Estimate |", "|---|---|---|---|"]
    for s in p["stages"]:
        seconds = "" if s["seconds"] is None else format_duration(s["seconds"])
        lines.append(f"| {s['name']} | {s['state']} | {seconds} | {format_duration(s['estimate'])} |")
    return "\n".join(lines) + "\n"
