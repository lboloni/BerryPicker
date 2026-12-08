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

ANSWER_FORMAT = """\
Answer with one JSON object, after any reasoning, with exactly these keys: {keys}.
For every key give the value and its uncertainty, both in the unit of the field:
{example}
"sigma" is the standard deviation of the error you expect on this image: the true value
should be within plus or minus sigma about two times in three. If a field cannot be seen
in the image, give its typical value and a sigma close to its whole range."""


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


def system_text(exp, exp_robot, example_values):
    """The prompt of the robot, the fields with their units and ranges, and the answer format.
    The ranges are those of the examples; with no examples, the limits of the robot exp/run."""
    fields = position_fields(exp_robot)
    lines = [(PROMPTS / exp["prompt"]).read_text().strip(), "", "The fields of the pose:"]
    for field in fields:
        if example_values:
            low = min(values[field] for values in example_values)
            high = max(values[field] for values in example_values)
            seen = "seen in the examples from"
        else:
            low, high = exp_robot["POS_MIN"][field], exp_robot["POS_MAX"][field]
            seen = "its range is"
        lines.append(f"- {field} ({exp_robot['UNITS'][field]}): {seen} {low:.2f} to {high:.2f}")
    example = json.dumps({field: {"value": "...", "sigma": "..."} for field in fields})
    lines += ["", ANSWER_FORMAT.format(keys=", ".join(fields), example=example)]
    return "\n".join(lines)


def build_context(exp, exp_robot, images, targets):
    """The fixed context of a run: the system text and the N examples
    (images uint8 [N, 3, H, W], targets the normalized positions [N, k])"""
    example_values = [to_physical(exp_robot, y.tolist()) for y in targets]
    return {"system": system_text(exp, exp_robot, example_values),
            "examples": [(png_bytes(image), pose_text(values)) for image, values in zip(images, example_values)],
            "example_values": example_values,
            "fields": position_fields(exp_robot)}


def parse_answer(text, fields):
    """The last JSON object of text that has every field: ({field: value}, {field: sigma}).
    A field given as a bare number gets sigma nan. Raises ParseFailure."""
    decoder = json.JSONDecoder()
    found = None
    for start in [i for i, c in enumerate(text) if c == "{"]:
        try:
            obj, _ = decoder.raw_decode(text[start:])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and all(field in obj for field in fields):
            found = obj
    if found is None:
        raise ParseFailure(f"no JSON object with the fields {fields}")
    values, sigmas = {}, {}
    for field in fields:
        entry = found[field]
        try:
            if isinstance(entry, dict):
                values[field], sigmas[field] = float(entry["value"]), float(entry["sigma"])
            else:
                values[field], sigmas[field] = float(entry), float("nan")
        except (KeyError, TypeError, ValueError) as error:
            raise ParseFailure(f"field {field}: {entry!r}") from error
    return values, sigmas
