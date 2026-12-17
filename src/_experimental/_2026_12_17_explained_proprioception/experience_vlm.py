"""
experience_vlm.py

Learning from experience (DESIGN-LearningFromExperience.md), the VLM calls: reading a frame, with
or without the visual check of the marks, the post-mortem of one error, and the proposal of the
changes of the corrections. A backend needs ask (a plain reading) and chat (everything else).
"""
import json
import pathlib

from _experimental._2026_12_08_vlm_proprioception.vlm_backends import estimate
from _experimental._2026_12_08_vlm_proprioception.vlm_context import last_json, user_parts
from _experimental._2026_12_17_explained_proprioception.experience import (
    cut_out, draw_marks, hand_marks, nearest_robot, on_robot, parse_parts)

PROMPTS = pathlib.Path(__file__).parent / "prompts"
CAUSES = ["wrong part", "wrong measurement", "cue misread", "invented evidence",
          "should have been null", "should not have been null"]
# the words that the blind check takes as the same part
SAME_PART = [["gripper", "finger"], ["wrist", "disc"]]
PARTS_ONLY = "Write only step 1, the PARTS, for the new image. Stop after the PARTS."


def prompt(name, **values):
    """prompts/<name>.md with every {key} filled in"""
    text = (PROMPTS / f"{name}.md").read_text().strip()
    for key, value in values.items():
        text = text.replace("{" + key + "}", str(value))
    return text


def ask_json(backend, system, parts, keys):
    """One question answered with a JSON object that has the keys: (object, text), asked once more
    if it does not parse; the object is None after two failures"""
    for _ in range(2):
        text = backend.chat(system, [("user", parts)])
        answer = last_json(text, keys)
        if answer is not None:
            break
    return answer, text


def read_frame(backend, context, png, mask=None):
    """Reads one frame: the texts of the answers, the last with the FIELDS and the JSON object, and
    the rejected marks. With the robot mask of the frame, the marks of the hand are checked first."""
    if mask is None:
        return estimate(backend, context, png)[2], []
    turns = [("user", user_parts(context, png, PARTS_ONLY))]
    first = backend.chat(context["system"], turns)
    marks = hand_marks(parse_parts(first))
    rejected = [(name, at) for name, at in marks if not on_robot(mask, at)]
    remaining = [mark for mark in marks if mark not in rejected]
    rejected += blind_check(backend, png, remaining)
    accepted = [(name, at) for name, part in parse_parts(first).items() for at in part["at"] if (name, at) not in rejected]
    second = [("text", "The new image again, enlarged, with a red circle at the positions you gave that passed a check:"),
              ("image", draw_marks(png, accepted))]
    if marks and mask.any():
        # the marks may be off the robot: the hand is looked for at the robot pixels nearest to them
        near = [nearest_robot(mask, at)[0] for _, at in marks]
        center = [sum(p[k] for p in near) / len(near) for k in (0, 1)]
        second += [("text", "The region around the hand, enlarged, without marks:"), ("image", cut_out(png, center, 400, 768))]
    failed = "\n".join(f"- {name} at ({at[0]}, {at[1]})" for name, at in rejected) or "- none"
    second.append(("text", prompt("second_reading", rejected=failed)))
    text = backend.chat(context["system"], turns + [("assistant", [("text", first)]), ("user", second)])
    return [first, text], [[name, at] for name, at in rejected]


def blind_check(backend, png, marks):
    """The marks, of (name, position), where the VLM does not see the claimed part when it is
    shown only the place, without the claim"""
    if not marks:
        return []
    parts = []
    for i, (_, at) in enumerate(marks, 1):
        parts += [("text", f"Image {i}:"), ("image", cut_out(png, at, 160, 256))]
    keys = [str(i) for i in range(1, len(marks) + 1)]
    parts.append(("text", "Write the JSON object with the keys " + ", ".join(keys) + "."))
    answer, _ = ask_json(backend, prompt("blind_check"), parts, keys)
    if answer is None:      # no check is no reason to reject
        return []

    def same(name, seen):
        return any(any(w in name for w in words) and any(w in str(seen).lower() for w in words) for words in SAME_PART)

    return [mark for key, mark in zip(keys, marks) if not same(mark[0], answer[key])]


def post_mortem(backend, context, record, field, unit, png, pictures):
    """Why the answer of one field was wrong: {cause, noticed, lesson}, or None. pictures: the two
    comparison frames, a list of (value, PNG bytes), the one with the true value last."""
    entry = record["fields"][field]
    marks = [(name, at) for name, part in record["parts"].items() for at in part["at"]]
    answered = "null (you said that you cannot read it)" if entry["value"] is None else f"{entry['value']:.1f} {unit}"
    parts = [("text", "The image, with a red circle at every position you gave:"), ("image", draw_marks(png, marks)),
             ("text", "Your answer was:\n" + "\n\n".join(record["texts"]))]
    for value, picture in pictures:
        parts += [("text", f"For comparison, an image of the same robot where the true {field} is {value:.1f} {unit}:"),
                  ("image", picture)]
    parts.append(("text", prompt("post_mortem", field=field, answered=answered, truth=f"{entry['truth']:.1f} {unit}",
                                 causes="; ".join(CAUSES))))
    answer, _ = ask_json(backend, context["system"], parts, ["cause", "noticed", "lesson"])
    return answer


def propose(backend, context, diagnoses, pattern, corrections, max_corrections):
    """The changes of the corrections that the VLM proposes, from the post-mortems ({field, answered,
    truth, cause, noticed, lesson}) and the error pattern; [] if it gives none"""
    listed = "\n".join(f"{c['id']} ({c['field']}). {c['text']}" for c in corrections) or "(none yet)"
    errors = "\n".join(f"- {json.dumps(d)}" for d in diagnoses) or "(none)"
    text = prompt("propose", errors=errors, pattern=pattern, corrections=listed, max=max_corrections,
                  fields=", ".join(context["fields"]))
    answer, _ = ask_json(backend, context["system"], [("text", text)], ["changes"])
    changes = answer["changes"] if answer else []
    return [change for change in changes if isinstance(change, dict)] if isinstance(changes, list) else []
