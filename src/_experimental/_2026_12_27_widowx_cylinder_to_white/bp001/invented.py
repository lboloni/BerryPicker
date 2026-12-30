"""Invented latents for which the right values of the metrics are known, for the tests."""

import numpy as np
import pandas as pd

from pairs import JOINTS


def invented_table(demos=20, pairs=1, seed=0):
    """A pair set as pairs.load_pair_set returns it for a set other than D: for each pair of poses two
    images without the cylinder and eight with it, at the same positions for both poses; the last image of
    the second pose partly visible. The joints of the images of a pose differ by much less than the
    tolerance of the same robot; the fingers are where the first two joints put them."""
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(demos):
        group = "training" if d < 0.6 * demos else "validation" if d < 0.8 * demos else "testing"
        for p in range(pairs):
            positions = rng.uniform(20, 236, size=(8, 2))
            for pose in range(2):
                pose_joints = rng.normal(size=7)
                for k in range(10):
                    joints = pose_joints + rng.normal(scale=1e-4, size=7)
                    kind = "not visible" if k < 2 else "partly visible" if (pose, k) == (1, 9) else "visible"
                    col, row = positions[k - 2] if k >= 2 else (np.nan, np.nan)
                    fingers = 128 + 60 * joints[:2]
                    rows.append({
                        "demo": f"{group}_{d:05d}", "group": group, "pair": f"{d}_{p}", "pose": pose,
                        "step": 20 * p + 10 * pose + k, "video": "", "class": kind, "visible": kind == "visible",
                        "col": col, "row": row, "fingers_visible": bool(((fingers >= 0) & (fingers < 256)).all()),
                        "fingers_col": fingers[0], "fingers_row": fingers[1], "high_col": 8 * col, "high_row": 8 * row,
                        "of": -1, "crop_col": np.nan, "crop_row": np.nan,
                        **{f"joint_{n}": v for n, v in zip(JOINTS, joints)}})
    return pd.DataFrame(rows)


def features(table):
    """[n, 3]: is it visible, column and row scaled to about -1 to 1, 0 without the cylinder; [n, 7]: the joints."""
    col = ((table.col - 128) / 108).fillna(0)
    row = ((table.row - 128) / 108).fillna(0)
    return (np.stack([table.visible * 1.0, col, row], 1),
            table[[f"joint_{n}" for n in JOINTS]].to_numpy())


def invented_latents(table, seed=0):
    """name -> [n, size]"""
    rng = np.random.default_rng(seed)
    cylinder, joints = features(table)
    noise = rng.normal(size=(len(table), 32))
    both = np.concatenate([cylinder, joints], 1) + 0.001 * noise[:, :10]
    return {"both": both, "joints": joints + 0.001 * noise[:, :7], "random": noise,
            "mixed": both @ rng.normal(size=(10, 64)),
            "product": np.concatenate([cylinder[:, 1:] * np.sign(joints[:, :1]), np.sign(joints[:, :1])], 1)}
