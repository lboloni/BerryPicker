"""The stage Compare: all the tables and graphs of the report, from the results of the image sets
which are finished, and results.yaml, from which they are put into the report."""

import datetime
import pathlib

import numpy as np
import torch
import yaml

import bp001_flow
from encoders import load_images
from exp_run_config import Config
import figures
from pairs import POSITION_TOLERANCE, example_rows

FACTS = [("visible", "accuracy", "cylinder visible? balanced accuracy", 2),
         ("position", "error_px", "cylinder position, median error (pixels)", 1),
         ("fingers_visible", "accuracy", "fingers in the image? balanced accuracy", 2),
         ("fingers_position", "error_px", "fingers position, median error (pixels)", 1)]
CLASSES = ["visible", "partly visible", "not visible"]
JOINT_FACTS = [("joints", f"error_rad_{j}", f"{j} (rad)", 3) for j in figures.JOINTS[:-1]] + [
    ("joints", "error_mm_gripper_opening", "gripper opening (mm)", 2)]
CHANGE_COLUMNS = [(change, "size", f"{change}, size", 2) for change in figures.CHANGES] + [
    (change, "relative_size", f"{change}, relative to robot moved", 3) for change in figures.CHANGES[:-1]]
DECODE_COLUMNS = [("psnr", "whole image, PSNR (dB)", 1), ("psnr_own", "own decoder, whole image, PSNR (dB)", 1)]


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


def codebook_table(results):
    """The use of the codebook (codebook.py), for the encoders which have it."""
    lines = [[s, f"`{e}`", *(str(v) if not isinstance(v, float) else f"{v:.1f}" for v in row)]
             for s in figures.sets_of(results) for e in figures.encoders_of(results, s, "codebook")
             for row in results[s, e]["codebook"].itertuples(index=False)]
    return _markdown(["Image set", "Encoder", *results[next(k for k, r in results.items() if "codebook" in r)]["codebook"].columns], lines)


def main_table(results):
    return "\n\n".join(
        f"**Image set {s}: {figures.SETS[s]}**\n\nProbes for the cylinder and for the fingers:\n\n"
        f"{probe_table(results, s, FACTS)}\n\nProbes for the joints, mean error:\n\n{probe_table(results, s, JOINT_FACTS)}\n\n"
        f"Median change of the latent:\n\n{change_table(results, s)}\n\n"
        f"Decoded images, medians:\n\n{decode_table(results, s)}" for s in figures.sets_of(results))


def _images(rows):
    """[H, W, 3] RGB of the rows of a pair set."""
    return [image.permute(1, 2, 0).numpy() for image in load_images(rows)]


def label_counts(tables):
    """The number of images in each class of the cylinder, for each image set."""
    lines = [[s] + [str((t["class"] == c).sum()) for c in CLASSES] + [str(len(t))] for s, t in tables.items()]
    return _markdown(["Image set", *CLASSES, "images"], lines)


def example_pairs(tables):
    """The two poses of the first testing pair: the cylinder not visible, and visible at five different
    positions, the first five in the order of the recording."""
    rows, labels = [], []
    for image_set, table in tables.items():
        testing = table[table.group == "testing"]
        for number, (_, t) in enumerate(testing[testing.pair == testing.pair.iloc[0]].groupby("pose"), 1):
            chosen = [t[~t.visible & (t["class"] == "not visible")].index[0]]
            for k, row in t[t.visible].sort_values("step").iterrows():
                if all(np.hypot(row.high_col - t.high_col[j], row.high_row - t.high_row[j]) > POSITION_TOLERANCE
                       for j in chosen[1:]) and len(chosen) < 6:
                    chosen.append(k)
            rows.append(_images(table.loc[chosen]))
            labels.append(f"{image_set}, pose {number}")
    return figures.image_grid(rows, labels, ["not visible"] + [f"position {k}" for k in range(1, 6)], size=1.0)


def decoded_images(results, table, image_set, seed):
    """Original and decoded testing images."""
    chosen = example_rows(table, seed)
    testing = np.flatnonzero(table.group == "testing")
    shown = [(e, "decoded", e) for e in figures.encoders_of(results, image_set, "decoded")]
    shown += [(e, "decoded_own", f"{e}, own decoder") for e in figures.encoders_of(results, image_set, "decoded_own")]
    rows = [_images(table.iloc[chosen])]
    rows += [[results[image_set, e][name][np.searchsorted(testing, k)].transpose(1, 2, 0) for k in chosen]
             for e, name, _ in shown]
    return figures.image_grid(rows, ["original", *(label for _, _, label in shown)], size=0.8)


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
              + ("; the encoders which are not shown" if exp["flow_part"] != "VQ-VAE run"
                 and len(exp["encoders"]) < len(bp001_flow.ALL_ENCODERS) else ""))
    entries = {}

    def add(name, caption, *files):
        for file, figure in files:
            figures.save_figure(figure, out / file)
        entries[name] = {"files": [file for file, _ in files], "caption": caption, "source": source}

    table = main_table(results)
    (out / "main_table.md").write_text(table)
    entries["main_table"] = {"table": table, "source": source, "caption": (
        "All metrics. –: no value: no probe where the label does not change within the set (the fingers in A, B, C "
        "and E, their position in E, the position of the cylinder in D), no fingers in F, no decoded images of `joints`.")}
    if any("codebook" in r for r in results.values()):
        entries["codebook"] = {"table": codebook_table(results), "source": source, "caption": (
            "The use of the codebook: the codes used, in all and at each of the places of the latent, the perplexity "
            "of their use (the number of codes when they are used equally, 1 when one is used), and the number of "
            "different latents, in the pair set and in the demonstrations.")}
    counts = label_counts(tables)
    entries["label_counts"] = {"table": counts, "source": source, "caption": (
        "The number of images in each class of the cylinder, for each image set, all demonstrations. D has one image "
        "for each cut of an image without the cylinder.")}
    add("example_pairs", "Example images of the pair set, from the first testing pair of poses: in a row the same pose, "
        "the cylinder not visible and visible at five different positions in the image, the first five in the order of "
        "the recording. In D the image without the cylinder is its first cut.", ("example_pairs", example_pairs(tables)))
    add("by_image_set", "The metrics of the MLP probe against the image set; a set without the probe has no point.",
        ("by_image_set", figures.by_image_set(results)))
    add("presence", "Balanced accuracy of the probes for \"cylinder visible\", without the partly visible images.",
        ("presence", figures.presence(results)))
    with_position = figures.sets_of(results, "position")
    add("position_error", "Median error of the probes for the position of the cylinder in the image, pixels of 256x256, "
        "visible images; not in D, which is cut around the cylinder.", ("position_error", figures.position_error(results)))
    add("position_scatter", f"True against predicted position of the cylinder in the image, image sets {', '.join(with_position)}.",
        *((f"position_scatter_{s}", figures.position_scatter(results, s)) for s in with_position))
    backgrounds = {s: _images(tables[s][(tables[s].group == "testing") & (tables[s]["class"] == "not visible")].iloc[:1])[0]
                   for s in with_position}
    add("position_map", f"Error of the probes for the position of the cylinder at its true position in the image, image "
        f"sets {', '.join(with_position)}; behind it, pale, an image of the set without the cylinder.",
        *((f"position_map_{s}", figures.position_map(results, s, backgrounds[s])) for s in with_position))
    add("robot_pose", "Mean errors of the probes for the joints; in D only images in which the fingers are in the image.",
        ("robot_pose", figures.robot_pose(results)))
    add("fingers", "Probes for the fingers: in the image or not (D), and their position in the image, pixels of 256x256 "
        "(A to D). –: no probe, the label does not change within the set.", ("fingers", figures.fingers(results)))
    add("change_size", "Size of the change of the latent for each change of the image. Box: the middle half of the "
        "pairs of images, line: median, whiskers: 5 % and 95 %. Changes below 0.0001 are drawn at 0.0001.",
        ("change_size", figures.change_size(results)))
    add("changed_values", "Mean number of latent values which change by more than the threshold.", ("changed_values", figures.changed_values(results)))
    add("decoded_images", f"Original and decoded images of the testing part, drawn at random, image sets {', '.join(sets)}. "
        "A row with \"own decoder\": the decoder of the autoencoder itself, from the same latent.",
        *((f"decoded_images_{s}", decoded_images(results, tables[s], s, exp["random_seed"])) for s in sets))
    maps = [(s, e, r) for (s, e), r in results.items() if "occlusion" in r]
    if maps:
        add("occlusion", f"Occlusion maps, image sets {', '.join(sets)}: testing images drawn at random, and the size of "
            "the change of the latent when a gray square of 32x32 pixels covers the place.",
            *((f"occlusion_{e}_{s}", figures.occlusion(_images(tables[s].iloc[r["occlusion_rows"]]), r["occlusion"]))
              for s, e, r in maps))
    state = f"done, {today}" if exp["last"] else f"running, finished: {', '.join(sets)}"
    situations = sum(1 for _ in tables[sets[0]].groupby(["demo", "step"])) if sets[0] != "D" else None
    labels = ("Labels of the pair set for the smoke test" if exp["flow_part"] == "Smoke test"
              else "Labels of the pair set, 2000 situations")
    pair_set = "Pair set for the smoke test" if exp["flow_part"] == "Smoke test" else "Pair set, 2000 situations"
    result = {"results": entries, "state": {exp["flow_part"]: state}}
    if exp["flow_part"] in ("Smoke test", "Full run"):
        result["state"] |= {labels: f"done, {today}", pair_set: f"done, {today}"
                            + ("" if situations is None else f": {situations} situations")}
    (out / "results.yaml").write_text(yaml.dump(result, sort_keys=False, allow_unicode=True, width=1000))
    return result
