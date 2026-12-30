"""The stage Compare: all the tables and graphs of the report, from the results of the image sets
which are finished, and results.yaml, from which they are put into the report."""

import datetime
import pathlib

import cv2
import numpy as np
import torch
import yaml

from exp_run_config import Config
import figures
from pairs import example_rows

FACTS = [("presence", "accuracy", "cylinder there? balanced accuracy", 2),
         ("place", "error_mm", "place, median error (mm)", 1),
         ("gripper", "error_mm", "gripper, median error (mm)", 1)]
JOINT_FACTS = [("joints", f"error_rad_{j}", f"{j} (rad)", 3) for j in figures.JOINTS[:-1]] + [
    ("joints", "error_mm_gripper_opening", "gripper opening (mm)", 2)]
CHANGE_COLUMNS = [(change, "size", f"{change}, size", 2) for change in figures.CHANGES] + [
    (change, "relative_size", f"{change}, relative to robot moved", 3) for change in figures.CHANGES[:-1]]
DECODE_COLUMNS = [("psnr", "whole image, PSNR (dB)", 1)]


def _cell(row, digits):
    if len(row) == 0 or np.isnan(row.value.iloc[0]):
        return "–"
    return f"{row.value.iloc[0]:.{digits}f}"


def _markdown(header, lines):
    return "\n".join("| " + " | ".join(line) + " |" for line in [header, ["---"] * len(header), *lines])


def probe_table(results, image_set, facts):
    """One line for each encoder and probe."""
    lines = []
    for encoder in figures.encoders_of(results, image_set):
        t = results[image_set, encoder]["metrics"]
        t = t[t.control == "none"]
        for probe in ("linear", "MLP"):
            lines.append([f"`{encoder}`", probe] + [
                _cell(t[(t.fact == fact) & (t.metric == name) & (t.probe == probe)], digits) for fact, name, _, digits in facts])
    return _markdown(["Encoder", "Probe", *(fact[2] for fact in facts)], lines)


def change_table(results, image_set):
    lines = []
    for encoder in figures.encoders_of(results, image_set, "change_metrics"):
        t = results[image_set, encoder]["change_metrics"]
        lines.append([f"`{encoder}`"] + [_cell(t[(t.change == change) & (t.metric == name)], digits)
                                         for change, name, _, digits in CHANGE_COLUMNS])
    return _markdown(["Encoder", *(column[2] for column in CHANGE_COLUMNS)], lines)


def decode_table(results, image_set):
    lines = []
    for encoder in figures.encoders_of(results, image_set, "decode_metrics"):
        t = results[image_set, encoder]["decode_metrics"]
        lines.append([f"`{encoder}`"] + [_cell(t[t.metric == name], digits) for name, _, digits in DECODE_COLUMNS])
    return _markdown(["Encoder", *(column[1] for column in DECODE_COLUMNS)], lines)


def main_table(results):
    return "\n\n".join(
        f"**Image set {s}: {figures.SETS[s]}**\n\nProbes for the cylinder and for the position of the gripper:\n\n"
        f"{probe_table(results, s, FACTS)}\n\nProbes for the joints, mean error:\n\n{probe_table(results, s, JOINT_FACTS)}\n\n"
        f"Median change of the latent:\n\n{change_table(results, s)}\n\n"
        f"Decoded images, medians:\n\n{decode_table(results, s)}" for s in figures.sets_of(results))


def _image(path):
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


def example_pairs(tables):
    """The two poses of one testing pair, without the cylinder and with it at 5 places."""
    rows, labels = [], []
    for image_set, table in tables.items():
        testing = table[table.group == "testing"]
        for number, (_, t) in enumerate(testing[testing.pair == testing.pair.iloc[0]].groupby("pose"), 1):
            present = t[t.present].sort_values("place")
            rows.append([_image(path) for path in [t[~t.present].path.iloc[0], *present.path.iloc[[0, 1, 2, 4, 5]]]])
            labels.append(f"{image_set}, pose {number}")
    return figures.image_grid(rows, labels, ["without", "place 1", "place 2", "place 3", "place 5", "place 6"], size=1.0)


def decoded_images(results, table, image_set, seed):
    """Original and decoded testing images."""
    chosen = example_rows(table, seed)
    testing = np.flatnonzero(table.group == "testing")
    encoders = figures.encoders_of(results, image_set, "decoded")
    rows = [[_image(table.path.iloc[k]) for k in chosen]]
    rows += [[results[image_set, e]["decoded"][np.searchsorted(testing, k)].transpose(1, 2, 0) for k in chosen] for e in encoders]
    return figures.image_grid(rows, ["original", *encoders], size=0.8)


def compare(exp):
    out = exp.data_dir()
    results = figures.load_results(Config().get_results_path() / "bp001_encoder",
                                   {(s, e): run for s, e, run in exp["runs"]})
    sets = exp["image_sets"]
    encoder = [e for e in exp["encoders"] if e != "joints"][0]
    tables = {s: torch.load(pathlib.Path(Config().get_results_path(), "bp001_encoder", run, "latents.pt"),
                            weights_only=False)["images"].reset_index(drop=True)
              for s, e, run in exp["runs"] if e == encoder}
    testing = {s: t[t.group == "testing"] for s, t in tables.items()}
    counts = ", ".join(f"{s}: {len(t)}" for s, t in testing.items())
    demos = testing[sets[0]].demo.nunique()
    today = datetime.date.today().isoformat()
    missing = [s for s in figures.SETS if s not in sets]
    source = (f"{exp['flow_part']}, {today}; testing images {counts}, from {demos} demonstrations"
              + (f"; not run yet: image sets {', '.join(missing)}" if missing else "")
              + ("; the encoders which are not shown" if len(exp["encoders"]) < len(figures.ENCODERS) else ""))
    entries = {}

    def add(name, caption, *files):
        for file, figure in files:
            figures.save_figure(figure, out / file)
        entries[name] = {"files": [file for file, _ in files], "caption": caption, "source": source}

    table = main_table(results)
    (out / "main_table.md").write_text(table)
    entries["main_table"] = {"table": table, "source": source, "caption": (
        "All metrics. –: no value. Of `joints` there are no decoded images.")}
    add("example_pairs", "Example images of the pair set, from one testing demonstration. In a row the robot is the "
        "same, in a column the place of the cylinder. For D the image without the cylinder is cut at place 1.",
        ("example_pairs", example_pairs(tables)))
    add("by_image_set", "The metrics of the MLP probe against the image set.", ("by_image_set", figures.by_image_set(results)))
    add("presence", "Balanced accuracy of the probes for the presence of the cylinder.", ("presence", figures.presence(results)))
    add("position_error", "Median position error of the probes for the place of the cylinder.", ("position_error", figures.position_error(results)))
    add("position_scatter", f"True against predicted place of the cylinder, image sets {', '.join(sets)}.",
        *((f"position_scatter_{s}", figures.position_scatter(results, s)) for s in sets))
    add("position_map", f"Position error over the table, image sets {', '.join(sets)}. The square is the white area.",
        *((f"position_map_{s}", figures.position_map(results, s)) for s in sets))
    add("robot_pose", "Errors of the probes for the joints and for the position of the gripper.", ("robot_pose", figures.robot_pose(results)))
    add("change_size", "Size of the change of the latent for each change of the image. Box: the middle half of the "
        "pairs of images, line: median, whiskers: 5 % and 95 %. Changes below 0.0001 are drawn at 0.0001.",
        ("change_size", figures.change_size(results)))
    add("changed_values", "Mean number of latent values which change by more than the threshold.", ("changed_values", figures.changed_values(results)))
    add("decoded_images", f"Original and decoded images of the testing part, drawn at random, image sets {', '.join(sets)}.",
        *((f"decoded_images_{s}", decoded_images(results, tables[s], s, exp["random_seed"])) for s in sets))
    maps = [(s, e, r) for (s, e), r in results.items() if "occlusion" in r]
    if maps:
        add("occlusion", f"Occlusion maps, image sets {', '.join(sets)}: testing images drawn at random, and the size of "
            "the change of the latent when a gray square of 32x32 pixels covers the place.",
            *((f"occlusion_{e}_{s}", figures.occlusion([_image(tables[s].path.iloc[k]) for k in r["occlusion_rows"]], r["occlusion"]))
              for s, e, r in maps))
    state = f"done, {today}" if exp["last"] else f"running, finished: {', '.join(sets)}"
    result = {"results": entries, "state": {exp["flow_part"]: state}}
    (out / "results.yaml").write_text(yaml.dump(result, sort_keys=False, allow_unicode=True, width=1000))
    return result
