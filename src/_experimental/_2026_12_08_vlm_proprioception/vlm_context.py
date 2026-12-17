"""
vlm_context.py

The context of the VLM proprioception (DESIGN-VLMProprioception.md): the pose
values in physical units, the system text, the labelled examples, and the
parsing of the answers.
"""
import io
import json
import pathlib

import numpy as np
from PIL import Image

from robot.position_factory import position_fields

PROMPTS = pathlib.Path(__file__).parent / "prompts"
EXPERIMENTAL = pathlib.Path(__file__).parents[1]

# the texts of the user message after the examples, per prompt version (DESIGN-VLM-Prompt.md)
QUERY_TEXTS = {
    "P0": ("The image to estimate:",
           "Give the pose of the robot in this image, as the JSON object described in the instructions."),
    "P1": ("The new image, to estimate:",
           "Write the line for each field, then the JSON object, as described in the instructions."),
    "P2": ("The new image, to estimate:",
           "Write the PARTS, the FIELDS and the JSON object, as described in the instructions."),
}


class ParseFailure(Exception):
    pass


def to_physical(exp_robot, y):
    """A normalized position vector as {field: value} in the units of the robot"""
    return {field: float(exp_robot["POS_MIN"][field]
                         + float(v) * (exp_robot["POS_MAX"][field] - exp_robot["POS_MIN"][field]))
            for field, v in zip(position_fields(exp_robot), y)}


def to_normalized(exp_robot, values):
    """{field: value} in physical units as a normalized vector (a list)"""
    return [(values[field] - exp_robot["POS_MIN"][field])
            / (exp_robot["POS_MAX"][field] - exp_robot["POS_MIN"][field])
            for field in position_fields(exp_robot)]


def spans(exp_robot):
    """POS_MAX - POS_MIN of every field, in order: the unit of the normalized values"""
    return np.array([exp_robot["POS_MAX"][field] - exp_robot["POS_MIN"][field]
                     for field in position_fields(exp_robot)])


def png_bytes(image):
    """uint8 image [3, H, W] (torch) as PNG bytes"""
    buffer = io.BytesIO()
    Image.fromarray(image.permute(1, 2, 0).numpy()).save(buffer, format="PNG")
    return buffer.getvalue()


def pose_text(values):
    return json.dumps({field: round(value, 2) for field, value in values.items()})


def field_lines(exp, exp_robot, example_values):
    """The lines of the fields with unit and range. P0: the range of the examples (with no
    examples, the limits of the robot exp/run); P1 and P2: the limits of the robot (POS_MIN/POS_MAX)."""
    lines = []
    for field in position_fields(exp_robot):
        unit = exp_robot["UNITS"][field]
        if exp["prompt_version"] in ["P1", "P2"]:
            low, high = exp_robot["POS_MIN"][field], exp_robot["POS_MAX"][field]
            lines.append(f"- {field} ({unit}): its range on this robot is {low:.2f} to {high:.2f}; "
                         "the examples cover only part of it")
        elif example_values:
            low = min(values[field] for values in example_values)
            high = max(values[field] for values in example_values)
            lines.append(f"- {field} ({unit}): seen in the examples from {low:.2f} to {high:.2f}")
        else:
            low, high = exp_robot["POS_MIN"][field], exp_robot["POS_MAX"][field]
            lines.append(f"- {field} ({unit}): its range is {low:.2f} to {high:.2f}")
    return "\n".join(lines)


def system_text(exp, exp_robot, example_values):
    """The system message: the task text of the prompt version (prompts/task_<version>.md)
    with the robot description, the fields and the answer format. The description is
    exp["description"], a path from src/_experimental, or prompts/robots/<prompt> if it is null"""
    description = EXPERIMENTAL / exp["description"] if exp.get("description") else PROMPTS / "robots" / exp["prompt"]
    fields = position_fields(exp_robot)
    example = json.dumps({field: {"value": "...", "sigma": "..."} for field in fields})
    text = (PROMPTS / f"task_{exp['prompt_version']}.md").read_text().strip()
    for key, value in [("{robot}", description.read_text().strip()),
                       ("{fields}", field_lines(exp, exp_robot, example_values)),
                       ("{n}", str(len(example_values))), ("{keys}", ", ".join(fields)),
                       ("{example}", example)]:
        text = text.replace(key, value)
    return text


def corrections_text(corrections):
    """The corrections that the VLM learned from its errors (a list of {id, field, text}), for the
    end of the system message (_2026_12_17_explained_proprioception/DESIGN-LearningFromExperience.md)"""
    lines = ["", "", "CORRECTIONS FROM EXPERIENCE",
             "These rules were learned from earlier errors on this robot. Where a rule applies, follow it",
             "rather than the description above."]
    lines += [f"{c['id']} ({c['field']}). {c['text']}" for c in corrections]
    lines += ["After the FIELDS, write one line: corrections used: <the numbers of the rules that applied, or none>"]
    return "\n".join(lines)


def build_context(exp, exp_robot, images, targets, corrections=()):
    """The fixed context of a run: the system text, the N examples and the texts of the query
    (images uint8 [N, 3, H, W], targets the normalized positions [N, k]); corrections: see
    corrections_text"""
    example_values = [to_physical(exp_robot, y.tolist()) for y in targets]
    query_text, final_text = QUERY_TEXTS[exp["prompt_version"]]
    system = system_text(exp, exp_robot, example_values) + (corrections_text(corrections) if corrections else "")
    return {"system": system,
            "examples": [(png_bytes(image), pose_text(values)) for image, values in zip(images, example_values)],
            "example_values": example_values,
            "fields": position_fields(exp_robot),
            "allow_null": exp["prompt_version"] == "P2",
            "query_text": query_text, "final_text": final_text}


def user_parts(context, png, final_text=None):
    """The user message of a query as a list of ("text", str) and ("image", PNG bytes): the
    examples, the new image and final_text (default: that of the prompt version)"""
    parts = []
    for i, (example_png, pose) in enumerate(context["examples"]):
        parts += [("text", f"Example {i + 1}:"), ("image", example_png), ("text", f"pose: {pose}")]
    return parts + [("text", context["query_text"]), ("image", png), ("text", final_text or context["final_text"])]


def context_markdown(context, example_rows, server_commands=()):
    """context.md of a stage (DESIGN-VLM-Prompt.md, "Saving the prompt"): the system message,
    the user message with placeholders for the images, and the llama-server command lines"""
    lines = ["# The context of this stage", "", "## System message", "", "```", context["system"], "```", "",
             "## User message", "", "```"]
    for i, ((_, pose), row) in enumerate(zip(context["examples"], example_rows)):
        lines += [f"Example {i + 1}:", f"[image: training frame {row}]", f"pose: {pose}"]
    lines += [context["query_text"], "[query image]", context["final_text"], "```", ""]
    if server_commands:
        lines += ["## llama-server", ""] + [f"```\n{' '.join(command)}\n```\n" for command in server_commands]
    return "\n".join(lines)


def last_json(text, keys):
    """The last JSON object of text that has every key, or None"""
    decoder = json.JSONDecoder()
    found = None
    for start in [i for i, c in enumerate(text) if c == "{"]:
        try:
            obj, _ = decoder.raw_decode(text[start:])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and all(key in obj for key in keys):
            found = obj
    return found


def parse_answer(text, fields, allow_null=False):
    """The last JSON object of text that has every field: ({field: value}, {field: sigma}).
    A field given as a bare number gets sigma nan. With allow_null (P2), a field that is null is
    not readable: its value and sigma are None. Raises ParseFailure."""
    found = last_json(text, fields)
    if found is None:
        raise ParseFailure(f"no JSON object with the fields {fields}")
    values, sigmas = {}, {}
    for field in fields:
        entry = found[field]
        value = entry.get("value", "missing") if isinstance(entry, dict) else entry
        if allow_null and value in (None, "null"):
            values[field], sigmas[field] = None, None
            continue
        try:
            if isinstance(entry, dict):
                values[field], sigmas[field] = float(entry["value"]), float(entry["sigma"])
            else:
                values[field], sigmas[field] = float(entry), float("nan")
        except (KeyError, TypeError, ValueError) as error:
            raise ParseFailure(f"field {field}: {entry!r}") from error
    return values, sigmas


def fallback_estimate(exp, training_targets):
    """The normalized values and sigmas of the fields that the VLM cannot read (exp["fallback"]):
    - median: the median and the standard deviation of the training set (reads its labels);
    - middle: the middle of the range of the robot, and the standard deviation of a uniform
      distribution over it (reads no label)."""
    if exp["fallback"] == "median":
        return np.median(training_targets, axis=0), training_targets.std(axis=0)
    if exp["fallback"] == "middle":
        k = training_targets.shape[1]
        return np.full(k, 0.5), np.full(k, 1 / np.sqrt(12))
    raise Exception(f"Unknown fallback {exp['fallback']}")


def normalized_answer(exp_robot, values, sigmas, fallback):
    """An answer of parse_answer in normalized units, with the (values, sigmas) of fallback in the
    fields that are None: (prediction, sigma, fell_back), a list each, in the order of the fields"""
    fields = position_fields(exp_robot)
    fell_back = [values[field] is None for field in fields]
    filled = to_normalized(exp_robot, {field: 0.0 if values[field] is None else values[field] for field in fields})
    prediction = [float(fallback[0][j]) if fell_back[j] else filled[j] for j in range(len(fields))]
    sigma = [float(fallback[1][j]) if fell_back[j] else sigmas[field] / span
             for j, (field, span) in enumerate(zip(fields, spans(exp_robot)))]
    return prediction, sigma, fell_back
