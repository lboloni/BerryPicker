"""
oneshot_data.py

The helpers of the stage notebooks of the one-shot regressor flow
(PLAN-OneShotRegressor.md): the outputs of the latents and task stages, the
drawn single image, the source regressor R_F, the hand-mapped R_F, the
zero-shot mask of a single image, the edit menu and the evaluation of a
written W.

All weights W are on raw latents: [z, 1] @ W gives the normalized position.
"""
import sys
sys.path.append("../..")

from exp_run_config import Config
Config.PROJECTNAME = "BerryPicker"

import math
import pathlib
import cv2
import numpy as np
import torch

from robot.position_factory import position_fields
from visual_proprioception.transfer.transfer_data import kshot_rows, physical_errors
from visual_proprioception.transfer.transfer_models import RidgeRegressor, ridge_fit


# ---------------------------------------------------------------------------
# the outputs of the latents and task stages
# ---------------------------------------------------------------------------

def load_latents(run):
    """{"z", "y", "images", "demo_index"} written by an oneshot_latents run"""
    exp = Config().get_experiment("oneshot_latents", run)
    return torch.load(pathlib.Path(exp["data_dir"], "latents.pt"), weights_only=True)


def load_task(run):
    """The task written by an oneshot_task run (see Prepare_OneShotTask.ipynb)"""
    exp = Config().get_experiment("oneshot_task", run)
    return torch.load(pathlib.Path(exp["data_dir"], "task.pt"), weights_only=False)


def draw_image(train, seed):
    """The single image drawn from the target's training frames: a dict with
    seed, row, image (uint8 [3, H, W]), z0 [d], y0 [k], demo_index"""
    row = int(kshot_rows(train["z"].shape[0], 1, seed)[0])
    return {"seed": seed, "row": row, "image": train["images"][row], "z0": train["z"][row],
            "y0": train["y"][row], "demo_index": int(train["demo_index"][row])}


def fit_folded(z, y, ridge_lambda):
    """A ridge of y on standardized z, with centered targets, folded back to
    raw latents: W [d+1, k] with [z, 1] @ W the prediction. The std is floored
    at a tenth of its mean, so that dimensions that barely vary over a few
    edited images are not blown up."""
    mean = z.mean(0)
    std = z.std(0, unbiased=False)
    std = std.clamp_min(0.1 * std.mean())
    y_mean = y.mean(0)
    w = ridge_fit((z - mean) / std, y - y_mean, math.log(ridge_lambda))
    slopes = w[:-1] / std[:, None]
    bias = w[-1] + y_mean - mean @ slopes
    return torch.cat([slopes, bias[None]], dim=0)


def constant_w(d, y):
    """The W that predicts y everywhere"""
    w = torch.zeros(d + 1, y.shape[0])
    w[-1] = y
    return w


def rf_mapped(w_f, source_fields, target_fields, mapping):
    """R_F mapped by hand: each target field is a signed sum of normalized
    source joints (sign -1 means 1 - joint); a field with no source joints
    predicts 0.5. mapping: {target field: [[source joint, sign], ...]}"""
    d = w_f.shape[0] - 1
    w = torch.zeros(d + 1, len(target_fields))
    for i, field in enumerate(target_fields):
        if not mapping[field]:
            w[-1, i] = 0.5
        for joint, sign in mapping[field]:
            w[:, i] += sign * w_f[:, source_fields.index(joint)]
            if sign < 0:
                w[-1, i] += 1
    return w


# ---------------------------------------------------------------------------
# positions: normalized <-> physical
# ---------------------------------------------------------------------------

def to_physical(exp_robot, y):
    """Normalized vector -> {field: physical value}"""
    return {f: exp_robot["POS_MIN"][f] + float(v) * (exp_robot["POS_MAX"][f] - exp_robot["POS_MIN"][f])
            for f, v in zip(position_fields(exp_robot), y)}


def to_normalized(exp_robot, values):
    """{field: physical value} -> normalized vector (float32 tensor)"""
    return torch.tensor([(values[f] - exp_robot["POS_MIN"][f]) / (exp_robot["POS_MAX"][f] - exp_robot["POS_MIN"][f])
                         for f in position_fields(exp_robot)], dtype=torch.float32)


# ---------------------------------------------------------------------------
# the zero-shot mask of a single image
# ---------------------------------------------------------------------------

def single_image_mask(image, checkpoint, prompt):
    """The zero-shot SAM 3.1 mask of one uint8 image [3, H, W]: uint8 [H, W]
    (1 = robot). SAM has never seen the target robot."""
    from _experimental._2026_11_robot_segmentation.teachers import SAM3DirectSegmenter
    segmenter = SAM3DirectSegmenter(checkpoint, prompt=prompt)
    rgb = np.ascontiguousarray(image.permute(1, 2, 0).numpy())
    return (segmenter.segment_prompt(rgb, prompt) > 0).astype(np.uint8)


# ---------------------------------------------------------------------------
# the edit menu
# ---------------------------------------------------------------------------

# the edits; those marked True need the robot mask
EDIT_OPS = {"none": False, "mirror": False, "crop_above": False,
            "shift": False, "rotate": False, "scale": False,
            "shift_robot": True, "rotate_robot": True, "scale_robot": True, "darken_background": True}


def affine(edit, size):
    """The 2x3 affine matrix of a shift, rotate or scale edit"""
    h, w = size
    op = edit["op"].replace("_robot", "")
    if op == "shift":
        return np.float32([[1, 0, edit["dx"]], [0, 1, edit["dy"]]])
    cx, cy = edit.get("cx", w / 2), edit.get("cy", h / 2)
    if op == "rotate":
        return cv2.getRotationMatrix2D((cx, cy), edit["deg"], 1.0)
    return cv2.getRotationMatrix2D((cx, cy), 0, edit["s"])


def apply_edit(image, mask, edit):
    """An edited copy of a uint8 image [3, H, W]. edit is a dict with op (one
    of EDIT_OPS) and its parameters, in pixels and degrees:
      shift / shift_robot: dx, dy; rotate / rotate_robot: deg, cx, cy (counter-clockwise);
      scale / scale_robot: s, cx, cy; crop_above: row; darken_background: f in [0, 1].
    The *_robot edits move the masked robot region over the inpainted background;
    the others move the whole image (borders replicated)."""
    op = edit["op"]
    rgb = np.ascontiguousarray(image.permute(1, 2, 0).numpy())
    h, w = rgb.shape[:2]
    if op == "none":
        out = rgb
    elif op == "mirror":
        out = rgb[:, ::-1]
    elif op == "crop_above":
        out = rgb.copy()
        out[:int(edit["row"])] = background(rgb, mask)[:int(edit["row"])] if mask is not None else 127
    elif op == "darken_background":
        m = mask[..., None].astype(np.float32)
        out = (rgb * m + rgb * (1 - m) * (1 - edit["f"])).round().astype(np.uint8)
    elif op in ("shift", "rotate", "scale"):
        out = cv2.warpAffine(rgb, affine(edit, (h, w)), (w, h), borderMode=cv2.BORDER_REPLICATE)
    else:
        matrix = affine(edit, (h, w))
        robot = cv2.warpAffine(rgb, matrix, (w, h))
        moved = cv2.warpAffine(mask, matrix, (w, h), flags=cv2.INTER_NEAREST)[..., None]
        out = np.where(moved > 0, robot, background(rgb, mask))
    return torch.from_numpy(np.ascontiguousarray(out)).permute(2, 0, 1).contiguous()


def background(rgb, mask):
    """The image with the robot region inpainted (the only background a single image has)"""
    dilated = cv2.dilate(mask, np.ones((5, 5), np.uint8))
    return cv2.inpaint(rgb, dilated, 5, cv2.INPAINT_TELEA)


def png_bytes(image):
    """uint8 [3, H, W] -> PNG bytes"""
    rgb = image.permute(1, 2, 0).numpy()
    ok, data = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    assert ok
    return data.tobytes()


# ---------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------

def rmse_of(w, test):
    """The per-field RMSE (normalized) of W on the test latents"""
    prediction = RidgeRegressor(torch.as_tensor(w, dtype=torch.float32))(test["z"])
    return ((prediction - test["y"]) ** 2).mean(0).sqrt().tolist()


def result_rows(rmse, exp_robot, row):
    """The results.csv rows of per-field RMSEs: the columns of the regressor
    stage, plus those in row"""
    return [{**row, "regressor": "linear", "joint": field, "rmse": value, "rmse_physical": physical, "unit": unit}
            for field, value, (physical, unit) in zip(position_fields(exp_robot), rmse, physical_errors(exp_robot, rmse))]


def evaluate(w, test, exp_robot, row):
    return result_rows(rmse_of(w, test), exp_robot, row)
