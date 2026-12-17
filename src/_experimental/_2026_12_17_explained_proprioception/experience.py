"""
experience.py

Learning from experience (DESIGN-LearningFromExperience.md), the parts that need no VLM: the
reward, the parsing of the PARTS and the FIELDS of a P2 answer, the marks of the parts against the
robot mask, the drawings, the choice of the cases of the post-mortem, the rules for the changes of
the corrections, the gate, and the straight line of the recalibrated control.

Image positions are (x, y) from 0 to 1000, as in prompt P2. The VLM calls are in experience_vlm.py.
"""
import io
import re

import numpy as np
from PIL import Image, ImageDraw

from _experimental._2026_12_08_vlm_proprioception.vlm_context import ParseFailure, normalized_answer, parse_answer, spans
from visual_proprioception.transfer.transfer_data import foreground_mask, median_background

# the parts whose marks are checked against the robot mask: words in the names of the parts. The
# base and the shoulder hardly move, so they belong to the background
HAND = ["wrist", "disc", "gripper", "finger"]
MASK_THRESHOLD, MASK_DILATE = 0.15, 2
SETTLED = 0.01          # normalized: the command of a field did not change since the previous frame
MAX_WORDS = 80          # of one correction


# -- the reward ------------------------------------------------------------------

def rewards(prediction, truth, fallback, fell_back):
    """Per field, by how much the answer beats the fallback value (normalized); 0 for null"""
    return [0.0 if null else abs(f - t) - abs(p - t)
            for p, t, f, null in zip(prediction, truth, fallback, fell_back)]


def error_pattern(records, exp_robot, fields):
    """The errors of every field over the records, as text for the proposal: how often it was
    read, and the mean signed error, also in the low, middle and high third of the range"""
    lines = []
    for j, (field, span) in enumerate(zip(fields, spans(exp_robot))):
        unit = exp_robot["UNITS"][field]
        read = [r["fields"][field] for r in records if r["fields"][field]["value"] is not None]
        line = f"- {field}: read in {len(read)} of {len(records)} images"
        if read:
            error = np.array([(f["value"] - f["truth"]) for f in read])
            third = np.array([min(int(3 * (f["truth"] - exp_robot["POS_MIN"][field]) / span), 2) for f in read])
            line += (f"; mean error {error.mean():+.1f} {unit}, mean size of the error {np.abs(error).mean():.1f}"
                     f"; better than the typical value in {sum(f['reward'] > 0 for f in read)} of {len(read)}")
            for k, name in enumerate(["low", "middle", "high"]):
                if (third == k).any():
                    line += f"; when the true value is {name}: {error[third == k].mean():+.1f} ({(third == k).sum()} images)"
        lines.append(line)
    return "\n".join(lines)


# -- the answer ------------------------------------------------------------------

# the start of a line of PARTS or FIELDS: list marks, and the placeholder that some models copy
LINE = r"^[\s\-*]*(?:<\w+>\s*:\s*)?"


def parse_parts(text):
    """The PARTS of an answer: {part: {"seen": ..., "at": [[x, y], ...]}}"""
    text = re.split(r"^\W*(?:2\.)?\W*FIELDS", text, flags=re.MULTILINE)[0]
    parts = {}
    for name, seen, rest in re.findall(LINE + r"([A-Za-z][\w ]*?)\**\s*:\W*(not visible|partly visible|visible)(.*)$",
                                       text, flags=re.MULTILINE | re.IGNORECASE):
        at = [] if seen.lower() == "not visible" else [[int(x), int(y)] for x, y in re.findall(r"\((\d+)\s*,\s*(\d+)\)", rest.split("recognized")[0])]
        parts[name.lower()] = {"seen": seen.lower(), "at": at}
    return parts


def parse_field_lines(text, fields):
    """What the FIELDS lines say: {field: {"needs": ..., "evidence": ...}}, empty where not found"""
    lines = {}
    for field in fields:
        found = re.findall(LINE + rf"{field}\**\s*:(.*)$", text, flags=re.MULTILINE)
        line = found[-1] if found else ""
        needs, evidence = re.search(r"needs\s+(.*?)(?:;|$)", line), re.search(r"evidence:\s*(.*?)(?:; readable|; compared|$)", line)
        lines[field] = {"needs": needs.group(1) if needs else "", "evidence": evidence.group(1) if evidence else ""}
    return lines


def corrections_used(text):
    """The ids of the corrections that the answer says it used"""
    return sorted(set(re.findall(r"C\d+\.\d+", " ".join(re.findall(r"corrections used:(.*)", text, flags=re.IGNORECASE)))))


# -- the marks -------------------------------------------------------------------

def robot_masks(training_images, images):
    """What differs from the median of the training images: uint8 [N, H, W]. It holds the moving
    parts of the robot and its shadow"""
    background = median_background(training_images, step=max(1, len(training_images) // 200))
    return foreground_mask(images, background, MASK_THRESHOLD, MASK_DILATE)[:, 0].numpy()


def nearest_robot(mask, at):
    """The robot pixel nearest to a position, as a position, and its distance"""
    ys, xs = np.nonzero(mask)
    px, py = (xs + 0.5) * 1000 / mask.shape[1], (ys + 0.5) * 1000 / mask.shape[0]
    distance = np.hypot(px - at[0], py - at[1])
    i = int(np.argmin(distance))
    return [float(px[i]), float(py[i])], float(distance[i])


def on_robot(mask, at):
    """Whether a position is on the robot mask (False outside the image)"""
    x, y = int(at[0] * mask.shape[1] / 1000), int(at[1] * mask.shape[0] / 1000)
    return x < mask.shape[1] and y < mask.shape[0] and bool(mask[y, x])


def hand_marks(parts):
    """[name, position] of every mark of the hand"""
    return [(name, at) for name, part in parts.items() if any(word in name for word in HAND) for at in part["at"]]


def supported(needs, parts, mask, tolerance):
    """Whether every part of the hand that a field needs has a mark within tolerance of the robot.
    An answer that rests on an invented part is not supported, even if its value is lucky"""
    for word in HAND:
        if word in needs.lower():
            marks = [at for name, at in hand_marks(parts) if word in name]
            if not marks or min(nearest_robot(mask, at)[1] for at in marks) > tolerance:
                return False
    return True


def make_record(exp_robot, fields, texts, truth, fallback, mask, tolerance):
    """The log entry of one frame read: truth and fallback (values, sigmas) are normalized. An
    answer that does not parse counts as null in every field."""
    try:
        values, sigmas = parse_answer(texts[-1], fields, allow_null=True)
    except ParseFailure:
        values, sigmas = {field: None for field in fields}, {field: None for field in fields}
    prediction, _, fell_back = normalized_answer(exp_robot, values, sigmas, fallback)
    reward = rewards(prediction, truth, fallback[0], fell_back)
    parts = {}
    for text in texts:      # the second reading of the visual check corrects the first
        parts.update(parse_parts(text))
    lines = parse_field_lines(texts[-1], fields)
    entry = {}
    for j, (field, span) in enumerate(zip(fields, spans(exp_robot))):
        counts = reward[j] <= 0 or supported(lines[field]["needs"], parts, mask, tolerance)
        entry[field] = {**lines[field], "value": values[field],
                        "truth": float(exp_robot["POS_MIN"][field] + truth[j] * span),
                        "prediction": prediction[j], "truth_normalized": float(truth[j]),
                        "fallback_error": float(abs(fallback[0][j] - truth[j])),
                        "reward": float(reward[j]), "counted": float(reward[j]) if counts else 0.0}
    return {"texts": texts, "parts": parts, "fields": entry, "corrections_used": corrections_used(texts[-1])}


# -- the pictures ----------------------------------------------------------------

def to_image(png):
    return Image.open(io.BytesIO(png)).convert("RGB")


def to_png(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def draw_marks(png, marks, size=768):
    """The image enlarged to size, with a red circle and the name at every (name, position)"""
    image = to_image(png).resize((size, size), Image.BICUBIC)
    draw = ImageDraw.Draw(image)
    for name, (x, y) in marks:
        px, py = x * size / 1000, y * size / 1000
        draw.ellipse([px - 5, py - 5, px + 5, py + 5], outline=(255, 0, 0), width=2)
        draw.text((px + 8, py - 6), name, fill=(255, 0, 0))
    return to_png(image)


def cut_out(png, at, width, size):
    """The square of the given width (of 1000) around a position, moved into the image if it
    sticks out, enlarged to size"""
    image = to_image(png)
    w, h = image.size
    side = width * w / 1000
    left = min(max(at[0] * w / 1000 - side / 2, 0), w - side)
    top = min(max(at[1] * h / 1000 - side / 2, 0), h - side)
    return to_png(image.resize((size, size), Image.BICUBIC, box=(left, top, left + side, top + side)))


# -- the choice of the frames ----------------------------------------------------

def split_rows(demo_index, gate_demo, examples, seed, rounds, learn_frames, gate_frames):
    """The learning rows of every round (a list of lists, no row twice) and the gate rows, evenly
    spaced over the demonstration gate_demo. The examples of the prompt are in neither."""
    rows = np.arange(len(demo_index))
    free = ~np.isin(rows, examples)
    gate = rows[free & (demo_index == gate_demo)]
    gate = gate[np.unique(np.linspace(0, len(gate) - 1, gate_frames).round().astype(int))]
    learn = np.random.default_rng(seed).permutation(rows[free & (demo_index != gate_demo)])
    return [learn[r * learn_frames:(r + 1) * learn_frames].tolist() for r in range(rounds)], gate.tolist()


def settled(targets, demo_index):
    """Per frame and field, whether the command was the same in the previous frame: bool [N, k]"""
    same = np.zeros(targets.shape, dtype=bool)
    same[1:] = (np.abs(np.diff(targets, axis=0)) < SETTLED) & (np.diff(demo_index) == 0)[:, None]
    return same


def choose_cases(records, is_settled, fields, rng, n_worst, n_random, n_null):
    """The (record index, field) cases of the post-mortem, at most one per frame: the lowest
    rewards, random others among the negative ones, and the nulls with the largest error of the
    fallback value. Cases with a settled command are taken first."""
    def candidates(condition, key):
        cases = [(not is_settled[r["frame"], j], key(r["fields"][field]), i, field)
                 for i, r in enumerate(records) for j, field in enumerate(fields) if condition(r["fields"][field])]
        return [(i, field) for _, _, i, field in sorted(cases)]

    negative = candidates(lambda f: f["reward"] < 0, lambda f: f["reward"])
    null = candidates(lambda f: f["value"] is None, lambda f: -f["fallback_error"])
    chosen = []

    def take(cases, n):
        for i, field in cases:
            if n > 0 and i not in [c[0] for c in chosen]:
                chosen.append((i, field))
                n -= 1

    take(negative, n_worst)
    take([negative[k] for k in rng.permutation(len(negative))], n_random)
    take(null, n_null)
    return chosen


def comparison_row(targets, rows, j, value, like):
    """The row, of rows, whose field j is closest to value and whose other fields resemble the
    pose `like` (all normalized)"""
    others = [k for k in range(targets.shape[1]) if k != j]
    score = 5 * np.abs(targets[rows, j] - value) + np.abs(targets[rows][:, others] - np.asarray(like)[others]).mean(axis=1)
    return int(np.asarray(rows)[np.argmin(score)])


# -- the corrections -------------------------------------------------------------

def check_changes(changes, corrections, fields, round_index, max_corrections):
    """The proposed changes ({action, field, id, text}) that obey the rules, at most one per field,
    and the others with the reason. An added correction gets the id C<round>.<field number>."""
    by_id = {c["id"]: c for c in corrections}
    valid, dropped, n = [], [], len(corrections)
    for change in changes:
        action, field, text = change.get("action"), change.get("field"), str(change.get("text") or "").strip()
        if action not in ["add", "change", "delete"] or field not in fields:
            reason = "unknown action or field"
        elif field in [c["field"] for c in valid]:
            reason = "a second change of the same field"
        elif action != "add" and by_id.get(change.get("id"), {}).get("field") != field:
            reason = "no such correction of this field"
        elif action != "delete" and not 0 < len(text.split()) <= MAX_WORDS:
            reason = "empty or too long"
        elif action == "add" and n >= max_corrections:
            reason = "too many corrections"
        else:
            n += {"add": 1, "change": 0, "delete": -1}[action]
            id = f"C{round_index}.{fields.index(field) + 1}" if action == "add" else change["id"]
            valid.append({"action": action, "field": field, "id": id, "text": text})
            continue
        dropped.append({**change, "reason": reason})
    return valid, dropped


def apply_changes(corrections, changes):
    """The corrections after the changes; the argument is not changed"""
    result = [dict(c) for c in corrections]
    for change in changes:
        if change["action"] == "add":
            result.append({key: change[key] for key in ["id", "field", "text"]})
        elif change["action"] == "delete":
            result = [c for c in result if c["id"] != change["id"]]
        else:
            result = [{**c, "text": change["text"]} if c["id"] == change["id"] else c for c in result]
    return result


def gate(before, after):
    """Whether the rewards of the same frames rose by more than the standard error of the paired
    differences"""
    difference = np.asarray(after) - np.asarray(before)
    error = float(difference.std(ddof=1) / np.sqrt(len(difference)))
    mean = float(difference.mean())
    return {"rise": mean, "standard_error": error, "kept": bool(mean > error)}


def recalibration(records, fields, min_frames=10):
    """The straight line truth = slope * prediction + intercept of every field (normalized), over
    the answers that are not null; the identity if there are too few, or all are equal"""
    lines = {}
    for field in fields:
        read = [r["fields"][field] for r in records if r["fields"][field]["value"] is not None]
        x, y = np.array([f["prediction"] for f in read]), np.array([f["truth_normalized"] for f in read])
        slope, intercept = np.polyfit(x, y, 1) if len(read) >= min_frames and x.std() > 1e-6 else (1.0, 0.0)
        lines[field] = {"slope": float(slope), "intercept": float(intercept), "frames": len(read)}
    return lines
