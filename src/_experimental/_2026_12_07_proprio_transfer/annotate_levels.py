"""Add the computed representation levels of the AL5D to the packs of the paper.

The AL5D packs record L2 (rc-position-target), and the March 2025 pack also L0
(rc-pulse-target) and L1 (rc-angle-target). This module adds, to every frame of
``_action.yaml``, the levels that are computed:
- ``al5d-l3-ee-pose``: the end-effector pose of ``al5d_ee_pose.ee_pose``,
  x, y, z in cm, roll, pitch, yaw in degrees, gripper on [0, 1];
- ``al5d-l1-geometric``: the joint angles of the geometric IK
  (``al5d_ee_pose.joint_angles``: base, shoulder, elbow, wrist, in degrees),
  only for packs that do not record ``rc-angle-target``.

The recorded keys are not changed, and running it again recomputes the same
values. See PLAN-SelfVisualProprioception.md, Step 1.
"""

import pathlib

import numpy as np
import yaml

from al5d_ee_pose import ee_pose, joint_angles

L3_KEY = "al5d-l3-ee-pose"
L1_KEY = "al5d-l1-geometric"
L3_UNITS = {"x": "cm", "y": "cm", "z": "cm", "roll": "deg", "pitch": "deg", "yaw": "deg",
            "gripper": ""}
L1_FIELDS = ("base", "shoulder", "elbow", "wrist")


def _plain(value):
    """numpy scalars (some recorders wrote them) to Python numbers"""
    if isinstance(value, dict):
        return {(str(k) if not isinstance(k, str) else k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def l3_values(position):
    e = ee_pose(position)
    return {"x": e["x"] * 100, "y": e["y"] * 100, "z": e["z"] * 100,
            "roll": float(np.degrees(e["roll"])), "pitch": float(np.degrees(e["pitch"])),
            "yaw": float(np.degrees(e["yaw"])), "gripper": e["gripper"]}


def l1_values(position):
    a = joint_angles(position)
    return {k: float(a[k]) for k in L1_FIELDS}


def annotate_actions(actions):
    """The actions of one demonstration with the computed levels added."""
    out = []
    for action in actions:
        action = _plain(action)
        position = action["rc-position-target"]
        action[L3_KEY] = l3_values(position)
        if "rc-angle-target" not in action:
            action[L1_KEY] = l1_values(position)
        out.append(action)
    return out


def annotate_pack(pack_dir):
    """Annotate every demonstration of an AL5D pack; returns the number of frames."""
    frames = 0
    for demo in sorted(d for d in pathlib.Path(pack_dir).iterdir() if d.is_dir()):
        path = demo / "_action.yaml"
        actions = yaml.load(open(path), Loader=yaml.UnsafeLoader)
        actions = annotate_actions(actions)
        with open(path, "w") as f:
            yaml.safe_dump(actions, f, sort_keys=False)
        frames += len(actions)
    return frames


if __name__ == "__main__":
    from contact_sheet import demopacks_path
    root = demopacks_path() / "ProprioTransfer"
    for pack in ("random-both-cameras-video", "al5d-simandreal-random-video"):
        print(pack, annotate_pack(root / pack), "frames")
