"""Invented latents for which the right values of the metrics are known, for the tests."""

import numpy as np
import pandas as pd

from pairs import JOINTS
from probes import REGIONS


def invented_table(demos=20, pairs=1, seed=0):
    """A pair set as pairs.load_pair_set returns it, with random poses and places."""
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(demos):
        group = "training" if d < 0.6 * demos else "validation" if d < 0.8 * demos else "testing"
        for p in range(pairs):
            places = [rng.uniform(*np.transpose(REGIONS[k // 4])) for k in range(8)]
            for pose in range(2):
                joints = rng.normal(size=7)
                row = {"demo": f"{group}_{d:05d}", "group": group, "pair": f"{d}_{p}", "pose": pose,
                       **{f"joint_{n}": v for n, v in zip(JOINTS, joints)},
                       **{f"gripper_{a}": joints[k] for k, a in enumerate("xyz")}, "path": ""}
                rows += [{**row, "present": False, "copy": c, "place": -1, "x": np.nan, "y": np.nan} for c in range(2)]
                rows += [{**row, "present": True, "copy": 0, "place": k, "x": x, "y": y}
                         for k, (x, y) in enumerate(places)]
    return pd.DataFrame(rows)


def features(table):
    """[n, 3]: is it there, x and y scaled to about -1 to 1, 0 without the cylinder; [n, 7]: the joints."""
    x = ((table.x - 0.3) / 0.09).fillna(0)
    y = ((table.y - 0.035) / 0.18).fillna(0)
    return (np.stack([table.present * 1.0, x, y], 1),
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
