"""
wsp_harness.py

One weight-space programming session (PLAN-OneShotRegressor.md, step 4).

A Session holds what the writer is given about the target robot, the tools it
may call and their budget, and the log. An agent plays the session by calling
the tools: LLMAgent through the Claude Messages API, ScriptedAgent
(scripted_agent.py) directly. Both use the same tools, so the comparison of
step 6 is tool for tool.

The tools: estimate_pose, encode, label_edits, predict, compute, submit.
encode, predict and compute count against the budget.
"""
import base64
import json
import pathlib
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch

from robot.position_factory import position_fields

from _experimental._2026_12_07_one_shot_regressor.oneshot_data import (
    EDIT_OPS, apply_edit, png_bytes, to_normalized, to_physical)

PROMPTS = pathlib.Path(__file__).parent / "prompts"

# what the writer gets in each condition (PLAN, "Conditions")
CONDITIONS = {
    "A0": {"track": "A", "image": False, "tools": False, "mask": False},
    "A1": {"track": "A", "image": True, "tools": False, "mask": False},
    "A2": {"track": "A", "image": True, "tools": True, "mask": False},
    "A3": {"track": "A", "image": True, "tools": True, "mask": True},
    "B1": {"track": "B", "image": True, "tools": False, "mask": False},
    "B2": {"track": "B", "image": True, "tools": True, "mask": False},
    "B3": {"track": "B", "image": True, "tools": True, "mask": True},
}

MAX_EDITS_PER_CALL = 8


class ToolError(Exception):
    """An error returned to the writer as an is_error tool result"""


class Session:
    """One session.

    p: condition, tool_budget, compute (False: the compute tool is removed, step 6.6)
    ctx: exp_robot (the target), source_fields, w_f [d+1, ks], source_stats
         (mean, std of the source latents), drawn (draw_image), mask (uint8 [H, W]
         or None), encode (uint8 images [N, 3, H, W] -> latents [N, d])
    """

    def __init__(self, p, ctx):
        self.p, self.ctx = p, ctx
        self.cond = CONDITIONS[p["condition"]]
        self.exp_robot = ctx["exp_robot"]
        self.fields = position_fields(self.exp_robot)
        self.z0 = ctx["drawn"]["z0"]
        self.y0 = ctx["drawn"]["y0"]
        self.d = self.z0.shape[0]
        self.budget_used = 0
        self.edits = {}       # id -> {"edit", "z"}
        self.labels = {}      # id -> normalized label (the writer's)
        self.pose = None      # the writer's estimate of the image's pose (normalized)
        self.store = {}       # arrays saved by compute
        self.w = None
        self.notes = None
        self.log = []

    # -- what the writer may use -----------------------------------------------

    def tool_names(self):
        names = ["estimate_pose", "submit"]
        if self.cond["tools"]:
            names += ["encode", "label_edits", "predict"]
            if self.p.get("compute", True):
                names.append("compute")
        return names

    def allowed_ops(self):
        return [op for op, needs_mask in EDIT_OPS.items() if self.cond["mask"] or not needs_mask]

    def call(self, name, args):
        """Runs a tool: returns (text, images), raises ToolError. Logged."""
        if name not in self.tool_names():
            raise ToolError(f"Unknown tool {name}")
        if name != "estimate_pose" and self.pose is None:
            raise ToolError("Call estimate_pose first.")
        if name in ("encode", "predict", "compute"):
            if self.budget_used >= self.p["tool_budget"]:
                raise ToolError(f"The budget of {self.p['tool_budget']} tool calls is spent. Call submit.")
            self.budget_used += 1
        text, images = getattr(self, name)(**args)
        self.log.append({"tool": name, "input": args, "output": text, "budget_used": self.budget_used})
        return text, images

    # -- the tools -------------------------------------------------------------

    def estimate_pose(self, values, notes=""):
        if self.pose is not None:
            raise ToolError("estimate_pose was already called.")
        self.pose = to_normalized(self.exp_robot, self.check_pose(values))
        self.pose_notes = notes
        if self.cond["track"] == "B":
            label = {f: round(v, 3) for f, v in to_physical(self.exp_robot, self.y0).items()}
            return ("Recorded. The true pose of the image (its label) is: " + json.dumps(label)
                    + ". Normalized: " + json.dumps([round(float(v), 4) for v in self.y0])
                    + ". The bias row of your W will be set so that W reproduces this label on z0."), []
        return "Recorded.", []

    def encode(self, edits):
        if not 1 <= len(edits) <= MAX_EDITS_PER_CALL:
            raise ToolError(f"Give 1 to {MAX_EDITS_PER_CALL} edits.")
        images = []
        for edit in edits:
            if edit.get("op") not in self.allowed_ops():
                raise ToolError(f"Unknown or unavailable edit {edit}; available: {self.allowed_ops()}")
            images.append(apply_edit(self.ctx["drawn"]["image"], self.ctx["mask"], edit))
        z = self.ctx["encode"](torch.stack(images))
        lines, out_images = [], []
        for edit, image, zi in zip(edits, images, z):
            key = f"e{len(self.edits) + 1}"
            self.edits[key] = {"edit": edit, "z": zi}
            lines.append(f"{key} {json.dumps(edit)}: z = {fmt(zi)}")
            out_images.append((key, image))
        return "\n".join(lines), out_images

    def label_edits(self, labels):
        for key, values in labels.items():
            if key not in self.edits:
                raise ToolError(f"Unknown edit id {key}")
            self.labels[key] = to_normalized(self.exp_robot, self.check_pose(values))
        return f"Recorded {len(labels)} labels; {len(self.labels)} edits labeled in total.", []

    def predict(self, edit_ids, W=None, W_ref=None):
        w = self.resolve_w(W, W_ref)
        lines = []
        for key in ["z0"] + list(edit_ids):
            if key != "z0" and key not in self.edits:
                raise ToolError(f"Unknown edit id {key}")
            z = self.z0 if key == "z0" else self.edits[key]["z"]
            y = torch.cat([z, torch.ones(1)]) @ w
            physical = {f: round(v, 3) for f, v in to_physical(self.exp_robot, y).items()}
            lines.append(f"{key}: {json.dumps(physical)}")
        return "\n".join(lines), []

    def compute(self, code):
        with tempfile.TemporaryDirectory() as tmp:
            inputs = pathlib.Path(tmp, "inputs.npz")
            np.savez(inputs, **self.arrays())
            script = pathlib.Path(tmp, "run.py")
            script.write_text(COMPUTE_PREAMBLE + code)
            try:
                result = subprocess.run([sys.executable, "-I", str(script)], cwd=tmp, capture_output=True,
                                        text=True, timeout=60)
            except subprocess.TimeoutExpired:
                raise ToolError("compute: timed out after 60 s")
            saved = pathlib.Path(tmp, "saved.npz")
            names = []
            if saved.exists():
                with np.load(saved) as data:
                    for name in data.files:
                        self.store[name] = data[name]
                        names.append(f"{name} {data[name].shape}")
        out = (result.stdout + ("\nSTDERR:\n" + result.stderr if result.returncode else ""))[-6000:]
        return out + (f"\nSaved: {', '.join(names)}" if names else ""), []

    def submit(self, W=None, W_ref=None, notes=""):
        w = self.resolve_w(W, W_ref)
        if self.cond["track"] == "B":
            w[-1] = self.y0 - self.z0 @ w[:-1]
        self.w = w
        self.notes = notes
        return "Submitted.", []

    # -- helpers ---------------------------------------------------------------

    def check_pose(self, values):
        if sorted(values) != sorted(self.fields):
            raise ToolError(f"Give exactly the fields {self.fields}")
        return {f: float(values[f]) for f in self.fields}

    def resolve_w(self, W, W_ref):
        if (W is None) == (W_ref is None):
            raise ToolError("Give exactly one of W and W_ref.")
        if W_ref is not None:
            if W_ref not in self.store:
                raise ToolError(f"No array {W_ref} saved by compute.")
            W = self.store[W_ref]
        w = torch.tensor(np.asarray(W, dtype=np.float64), dtype=torch.float32)
        shape = (self.d + 1, len(self.fields))
        if tuple(w.shape) != shape:
            raise ToolError(f"W must have shape {shape}, it has {tuple(w.shape)}.")
        if not torch.isfinite(w).all():
            raise ToolError("W has values that are not finite.")
        return w

    def arrays(self):
        """The arrays of the session, as the compute tool sees them"""
        keys = list(self.edits)
        labeled = [k for k in keys if k in self.labels]
        arrays = {"z0": self.z0.numpy(), "W_F": self.ctx["w_f"].numpy(),
                  "pose": self.pose.numpy(),
                  "edit_ids": np.array(keys, dtype=str),
                  "Z": np.stack([self.edits[k]["z"].numpy() for k in keys]) if keys else np.zeros((0, self.d)),
                  "labeled_ids": np.array(labeled, dtype=str),
                  "Z_labeled": np.stack([self.edits[k]["z"].numpy() for k in labeled]) if labeled else np.zeros((0, self.d)),
                  "Y_labeled": np.stack([self.labels[k].numpy() for k in labeled]) if labeled else np.zeros((0, len(self.fields)))}
        if self.cond["track"] == "B":
            arrays["y0"] = self.y0.numpy()
        for name, value in self.store.items():
            arrays["saved_" + name] = value
        return arrays

    def record(self):
        """The session as a JSON-able dict, for the log file and the replay"""
        return {"params": self.p, "drawn": {k: self.ctx["drawn"][k] for k in ("seed", "row", "demo_index")},
                "y0": self.y0.tolist(), "pose": None if self.pose is None else self.pose.tolist(),
                "pose_notes": getattr(self, "pose_notes", None),
                "edits": {k: {"edit": v["edit"], "z": v["z"].tolist()} for k, v in self.edits.items()},
                "labels": {k: v.tolist() for k, v in self.labels.items()},
                "W": None if self.w is None else self.w.tolist(), "notes": self.notes,
                "budget_used": self.budget_used, "tool_log": self.log}


COMPUTE_PREAMBLE = '''import numpy as np
_inputs = np.load("inputs.npz")
globals().update({k: _inputs[k] for k in _inputs.files})
_saved = {}
def save(name, array):
    """Keeps an array for later tools (W_ref of predict and submit)"""
    _saved[name] = np.asarray(array, dtype=np.float64)
    np.savez("saved.npz", **_saved)
'''


def fmt(z, digits=4):
    return "[" + ", ".join(f"{float(v):.{digits}g}" for v in z) + "]"


# ---------------------------------------------------------------------------
# the prompt
# ---------------------------------------------------------------------------

def table(w, row_names, col_names):
    lines = ["| " + " | ".join(["row"] + col_names) + " |", "|" + "---|" * (len(col_names) + 1)]
    for name, row in zip(row_names, w):
        lines.append("| " + " | ".join([name] + [f"{float(v):.4g}" for v in row]) + " |")
    return "\n".join(lines)


def build_prompt(session):
    """The system prompt and the first user message (a list of content blocks)"""
    ctx, cond, exp_robot = session.ctx, session.cond, session.exp_robot
    d = session.d
    fields = session.fields
    ranges = "\n".join(f"- `{f}`: {exp_robot['POS_MIN'][f]} to {exp_robot['POS_MAX'][f]}" for f in fields)
    parts = {
        "latent_size": d, "rows": d + 1, "k": len(fields), "fields": ", ".join(f"`{f}`" for f in fields),
        "ranges": ranges, "tool_budget": session.p["tool_budget"],
        "edit_ops": ", ".join(session.allowed_ops()),
        "source_fields": ", ".join(f"`{f}`" for f in ctx["source_fields"]),
        "r_f_table": table(ctx["w_f"], [f"z{i}" for i in range(d)] + ["bias"], ctx["source_fields"]),
        "stats_table": table(torch.stack(ctx["source_stats"], dim=1), [f"z{i}" for i in range(d)], ["mean", "std"]),
        "encoder": ctx["encoder_description"], "source_rmse": ctx["source_rmse"],
    }
    system = (PROMPTS / "task.md").read_text().format(**parts)
    tools_text = (PROMPTS / "tools.md").read_text().format(**parts) if cond["tools"] else (PROMPTS / "no_tools.md").read_text()
    if cond["tools"] and not session.p.get("compute", True):
        tools_text += "\nThe `compute` tool is not available in this session: write the numbers of W yourself.\n"
    text = "\n\n".join([(PROMPTS / "robot.md").read_text().format(**parts),
                        (PROMPTS / "encoder.md").read_text().format(**parts), tools_text])
    content = [{"type": "text", "text": text}]
    if cond["image"]:
        content.append({"type": "text", "text": "The single image of the robot (what the encoder sees):"})
        content.append(image_block(ctx["drawn"]["image"]))
        if cond["mask"]:
            masked = ctx["drawn"]["image"] * torch.from_numpy(ctx["mask"])[None]
            content.append({"type": "text", "text": "The robot region found by a zero-shot segmenter (the rest blacked out):"})
            content.append(image_block(masked))
        content.append({"type": "text", "text": f"Its latent z0 = {fmt(session.z0)}"})
    track = "B" if cond["track"] == "B" else "A"
    content.append({"type": "text", "text": (PROMPTS / f"start_{track}.md").read_text()})
    return system, content


def image_block(image):
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                        "data": base64.standard_b64encode(png_bytes(image)).decode()}}


# ---------------------------------------------------------------------------
# the tool schemas
# ---------------------------------------------------------------------------

def tool_schemas(session):
    pose = {"type": "object", "description": "One value per field, in physical units",
            "properties": {f: {"type": "number"} for f in session.fields},
            "required": session.fields}
    matrix = {"type": "array", "items": {"type": "array", "items": {"type": "number"}},
              "description": f"{session.d + 1} rows of {len(session.fields)} numbers; the last row is the bias"}
    schemas = {
        "estimate_pose": {"description": "Your estimate of the pose of the robot in the single image. Call it first, once.",
                          "input_schema": {"type": "object", "properties": {"values": pose, "notes": {"type": "string"}},
                                           "required": ["values"]}},
        "encode": {"description": f"The latents of edited versions of the single image (1 to {MAX_EDITS_PER_CALL} edits). "
                                  "Returns an id, the latent and the edited image for each edit. Counts against the budget.",
                   "input_schema": {"type": "object", "properties": {"edits": {"type": "array", "items": {"type": "object"}}},
                                    "required": ["edits"]}},
        "label_edits": {"description": "Declare the pose you assign to edited images, by edit id. Does not count against the budget.",
                        "input_schema": {"type": "object", "properties": {"labels": {"type": "object", "additionalProperties": pose}},
                                         "required": ["labels"]}},
        "predict": {"description": "What a candidate W predicts (in physical units) for z0 and the given edits. Counts against the budget.",
                    "input_schema": {"type": "object", "properties": {"edit_ids": {"type": "array", "items": {"type": "string"}},
                                                                      "W": matrix, "W_ref": {"type": "string"}},
                                     "required": ["edit_ids"]}},
        "compute": {"description": "Runs Python code with numpy on the arrays of the session; returns what it prints. Counts against the budget.",
                    "input_schema": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}},
        "submit": {"description": "Submit the final W. Ends the session.",
                   "input_schema": {"type": "object", "properties": {"W": matrix, "W_ref": {"type": "string"}, "notes": {"type": "string"}}}},
    }
    return [{"name": name, **schemas[name]} for name in session.tool_names()]


# ---------------------------------------------------------------------------
# the LLM agent
# ---------------------------------------------------------------------------

class LLMAgent:
    """Plays a session through the Messages API (manual loop: the harness keeps
    the budget, reveals the label in track B and logs every turn)."""

    def __init__(self, model, effort="high", max_turns=60, max_tokens=64000):
        import anthropic
        self.client = anthropic.Anthropic()
        self.model, self.effort, self.max_turns, self.max_tokens = model, effort, max_turns, max_tokens
        self.usage = {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}

    def run(self, session):
        system, content = build_prompt(session)
        tools = tool_schemas(session)
        messages = [{"role": "user", "content": content}]
        self.transcript = []
        reminded = False
        start = time.time()
        for _ in range(self.max_turns):
            with self.client.messages.stream(
                    model=self.model, max_tokens=self.max_tokens, system=system, tools=tools, messages=messages,
                    thinking={"type": "adaptive"}, output_config={"effort": self.effort},
                    cache_control={"type": "ephemeral"}) as stream:
                response = stream.get_final_message()
            for key in self.usage:
                self.usage[key] += getattr(response.usage, key) or 0
            self.transcript.append(response.model_dump(mode="json"))
            messages.append({"role": "assistant", "content": response.content})
            if response.stop_reason in ("refusal", "max_tokens"):
                return self.finish(session, start, f"stop_reason {response.stop_reason}")
            calls = [b for b in response.content if b.type == "tool_use"]
            if not calls:
                if reminded:
                    return self.finish(session, start, "ended without submit")
                reminded = True
                messages.append({"role": "user", "content": "Call submit with your W to end the session."})
                continue
            results = []
            for block in calls:
                try:
                    text, images = session.call(block.name, block.input)
                    result = [{"type": "text", "text": text}]
                    for key, image in images:
                        result += [{"type": "text", "text": f"{key}:"}, image_block(image)]
                    results.append({"type": "tool_result", "tool_use_id": block.id, "content": result})
                except ToolError as error:
                    session.log.append({"tool": block.name, "input": block.input, "error": str(error)})
                    results.append({"type": "tool_result", "tool_use_id": block.id, "content": str(error), "is_error": True})
            messages.append({"role": "user", "content": results})
            if session.w is not None:
                return self.finish(session, start, None)
        return self.finish(session, start, "turn limit")

    def finish(self, session, start, failure):
        session.failure = failure
        session.wall_s = time.time() - start
        session.usage = dict(self.usage)
        session.transcript = self.transcript
        return session


def save_session(session, path):
    record = session.record()
    record["failure"] = getattr(session, "failure", None)
    record["wall_s"] = getattr(session, "wall_s", None)
    record["usage"] = getattr(session, "usage", None)
    record["transcript"] = getattr(session, "transcript", None)
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=1, default=str))
    return path
