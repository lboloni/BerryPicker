"""
scripted_agent.py

The non-LLM agent of PLAN-OneShotRegressor.md, step 6.1. It plays a session
through the same tools as the LLM:

- pose estimate: the middle of the ranges in track A (it has no perception),
  or a given pose (the LLM's estimate, step 6.5); in track B it then uses the
  revealed label;
- edits: a fixed grid, robot-region edits when the mask is available;
- pseudo-labels: the fixed kinematic rules of label_rule, relative to the pose;
- fit: fit_folded on the latents of z0 and the edits.

The rules are guesses about the camera and are fixed in advance: they must not
be tuned on the results (PLAN, "Remaining questions").
"""
import torch

from _experimental._2026_12_07_one_shot_regressor.oneshot_data import (
    constant_w, fit_folded, to_normalized, to_physical)
from _experimental._2026_12_07_one_shot_regressor.wsp_harness import MAX_EDITS_PER_CALL


def edit_grid(size, robot):
    """The fixed edit grid, in pixels of an image of size (h, w). The pivot of
    rotations and scalings is the bottom center, where the base of the arm is
    assumed to be."""
    h, w = size
    cx, cy = w / 2, h * 0.9
    suffix = "_robot" if robot else ""
    edits = [{"op": "shift" + suffix, "dx": dx, "dy": 0} for dx in (-0.1 * w, -0.05 * w, 0.05 * w, 0.1 * w)]
    edits += [{"op": "shift" + suffix, "dx": 0, "dy": dy} for dy in (-0.1 * h, -0.05 * h, 0.05 * h, 0.1 * h)]
    edits += [{"op": "scale" + suffix, "s": s, "cx": cx, "cy": cy} for s in (0.85, 0.92, 1.08, 1.15)]
    edits += [{"op": "rotate" + suffix, "deg": deg, "cx": cx, "cy": cy} for deg in (-10, -5, 5, 10)]
    edits += [{"op": "mirror"}, {"op": "crop_above", "row": 0.15 * h}]
    if robot:
        edits.append({"op": "darken_background", "f": 0.5})
    return edits


def label_rule(edit, pose, size, exp_robot):
    """The pose (physical) that the fixed rules assign to an edited image, from
    the pose of the unedited one:
    - a horizontal shift by the whole image width turns the heading by 180 deg;
    - an upward shift by half the image height raises the height by its whole range;
    - scaling by 1 + x moves the distance by 2x times its range (closer looks larger);
    - a counter-clockwise rotation by deg about the base raises the height by deg/90 of its range;
    - mirroring negates the heading;
    - crop_above and darken_background leave the pose unchanged."""
    h, w = size
    span = {f: exp_robot["POS_MAX"][f] - exp_robot["POS_MIN"][f] for f in pose}
    out = dict(pose)
    op = edit["op"].replace("_robot", "")
    if op == "shift":
        out["heading"] += edit["dx"] / w * 180
        out["height"] -= edit["dy"] / (h / 2) * span["height"]
    elif op == "scale":
        out["distance"] -= 2 * (edit["s"] - 1) * span["distance"]
    elif op == "rotate":
        out["height"] += edit["deg"] / 90 * span["height"]
    elif op == "mirror":
        out["heading"] = -out["heading"]
    return {f: min(max(v, exp_robot["POS_MIN"][f]), exp_robot["POS_MAX"][f]) for f, v in out.items()}


class ScriptedAgent:

    def __init__(self, ridge_lambda, pose=None):
        """pose: the normalized pose estimate to start from (None: the middle)"""
        self.ridge_lambda = ridge_lambda
        self.pose = pose

    def run(self, session):
        exp_robot = session.exp_robot
        pose = self.pose if self.pose is not None else torch.full((len(session.fields),), 0.5)
        session.call("estimate_pose", {"values": to_physical(exp_robot, pose)})
        if session.cond["track"] == "B":
            pose = session.y0
        if not session.cond["tools"]:
            session.call("submit", {"W": constant_w(session.d, pose).tolist()})
            return session
        size = tuple(session.ctx["drawn"]["image"].shape[1:])
        edits = edit_grid(size, session.cond["mask"])
        calls = min(session.p["tool_budget"], -(-len(edits) // MAX_EDITS_PER_CALL))
        edits = edits[:calls * MAX_EDITS_PER_CALL]
        for i in range(0, len(edits), MAX_EDITS_PER_CALL):
            session.call("encode", {"edits": edits[i:i + MAX_EDITS_PER_CALL]})
        physical = to_physical(exp_robot, pose)
        session.call("label_edits", {"labels": {key: label_rule(v["edit"], physical, size, exp_robot)
                                                for key, v in session.edits.items()}})
        session.call("submit", {"W": replay_w(session.z0, pose, session.edits, session.labels, self.ridge_lambda).tolist()})
        return session


def replay_w(z0, pose, edits, labels, ridge_lambda):
    """The W of fit_folded on z0 with pose and the labeled edits (step 6.3: the
    same fit applied to an LLM session's own edits and labels). Without
    labeled edits: the constant pose."""
    keys = [k for k in edits if k in labels]
    if not keys:
        return constant_w(z0.shape[0], pose)
    z = torch.stack([z0] + [torch.as_tensor(edits[k]["z"]) for k in keys])
    y = torch.stack([pose] + [torch.as_tensor(labels[k]) for k in keys])
    return fit_folded(z, y, ridge_lambda)
