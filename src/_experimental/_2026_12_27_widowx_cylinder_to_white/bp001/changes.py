"""How much and in how many values a latent changes when one thing in the
image changes. Every value of the latent is divided by its spread over the training part."""

import numpy as np

from pairs import CHANGES, change_pairs

THRESHOLDS = np.logspace(-3, 1.5, 91)


def scaled(z, table):
    z = np.asarray(z, dtype=np.float64)
    spread = z[(table.group == "training").to_numpy()].std(0)
    return z / np.where(spread > 1e-8, spread, 1.0)


def run_changes(z, table):
    """The changes in the testing part: a table with one line for each pair of images, and
    the curves [change, threshold] of the mean number of changed values."""
    import pandas as pd

    table = table.reset_index(drop=True)
    z = scaled(z, table)
    testing = np.flatnonzero(table.group == "testing")
    lines, curves = [], []
    for change, pairs in change_pairs(table).items():
        pairs = pairs[np.isin(pairs[:, 0], testing)]
        difference = z[pairs[:, 1]] - z[pairs[:, 0]]
        a, b = table.loc[pairs[:, 0]].reset_index(), table.loc[pairs[:, 1]].reset_index()
        cylinder = np.hypot(a.x - b.x, a.y - b.y)
        gripper = np.linalg.norm(a[["gripper_x", "gripper_y", "gripper_z"]].to_numpy()
                                 - b[["gripper_x", "gripper_y", "gripper_z"]].to_numpy(), axis=1)
        lines.append(pd.DataFrame({
            "change": change, "demo": a.demo, "size": np.linalg.norm(difference, axis=1),
            "cylinder_moved_mm": 1000 * cylinder, "gripper_moved_mm": 1000 * gripper}))
        curves.append([(np.abs(difference) > threshold).sum(1).mean() for threshold in THRESHOLDS])
    lines = pd.concat(lines, ignore_index=True)
    lines["relative_size"] = lines["size"] / lines[lines.change == "robot moved"]["size"].median()
    return lines, np.array(curves)


def change_metrics(lines):
    """One line for each metric: the medians over the testing part."""
    import pandas as pd
    return pd.DataFrame([{"change": change, "metric": name, "value": group[name].median(), "pairs": len(group)}
                         for change, group in lines.groupby("change", sort=False) for name in ("size", "relative_size")])
