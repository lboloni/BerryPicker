"""The ranges covered by the datasets of the ProprioTransfer paper, and the
constant baselines (mean and median of the training data).

For each robot and each representation level (L0 motor commands, L1 joint
angles, L2 robot-specific IK parameters, L3 end-effector pose), every position
component is described by its range in the data. A component that does not
move is flagged "static", and one that moves in a very small range is
flagged "narrow".

The constant baselines predict, for every test frame, the mean (or the
median) of each component over the training frames. Their test error is the
level that a visual proprioception model has to beat.

The split is BerryPicker's standard split (``group_chooser_sp_vp_standard``)
over the sorted demonstrations: the regressor trains on ``vp_training``
(40-80%) and is tested on ``vp_testing`` (80-100%). The encoder data
(``sp_training``, 0-40%) is reported as well.

Reads the packs directly, like ``contact_sheet.py``; does not import BerryPicker.
"""

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt

from al5d_ee_pose import ee_vector, joint_angles, FIELDS as AL5D_FIELDS
from contact_sheet import ROBOTS, demopacks_path, load_actions  # noqa: F401

matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42

LEVEL_NAMES = {
    "L0": "L0 motor commands",
    "L1": "L1 joint angles",
    "L2": "L2 IK parameters",
    "L3": "L3 end-effector pose",
}

# Units of the components, as shown, and the span below which a component
# counts as static. A component is narrow if its span is below NARROW_FACTOR
# times this tolerance. The span is the 1st to 99th percentile over all frames.
TOLERANCE = {"us": 5.0, "deg": 0.5, "in": 0.05, "cm": 0.2, "": 0.01, "lerobot": 0.5, "rad": 0.01, "m": 0.002}
NARROW_FACTOR = 10.0

SPLIT_GROUPS = ("sp_training", "vp_training", "vp_testing")


def split_of(index, count):
    """The group of the demonstration at position ``index`` of ``count``
    sorted demonstrations, in the standard split. The validation groups are
    parts of the training groups, so they are not separate here."""
    if index < int(count * 0.4):
        return "sp_training"
    if index < int(count * 0.8):
        return "vp_training"
    return "vp_testing"


# ---------------------------------------------------------------------------
# Loading the components at each level
# ---------------------------------------------------------------------------

def _al5d_rows(action):
    pos = action["rc-position-target"]
    rows = {}
    if "rc-pulse-target" in action:
        rows["L0"] = {f"servo{k}": (float(v), "us", "recorded")
                      for k, v in action["rc-pulse-target"].items()}
    if "rc-angle-target" in action:
        rows["L1"] = {f"servo{k}": (float(v), "deg", "recorded")
                      for k, v in action["rc-angle-target"].items()}
    else:
        a = joint_angles(pos)
        rows["L1"] = {k: (float(a[k]), "deg", "computed")
                      for k in ("base", "shoulder", "elbow", "wrist")}
    units = {"height": "in", "distance": "in", "heading": "deg", "wrist_angle": "deg",
             "wrist_rotation": "deg", "gripper": ""}
    rows["L2"] = {k: (float(pos[k]), units[k], "recorded") for k in AL5D_FIELDS}
    return rows


def _joint_rows(action, joint_units="rad"):
    """Joint positions in radians (converted to degrees), or in degrees or
    LeRobot's normalized units (arm joints [-100, 100], gripper [0, 100]), kept as is."""
    joints = action["joint-position"]
    if joint_units in ("lerobot", "deg"):
        return {"L1": {k: (float(v), joint_units, "recorded") for k, v in joints.items()}}
    return {"L1": {k: (float(np.degrees(v)), "deg", "recorded") for k, v in joints.items()}}


def load_components(robot, root=None):
    """All position components of one robot's pack, in long form.

    Returns a DataFrame with the columns demo, group, frame, level, component,
    value, unit, source. Angles are in degrees; the L3 position is in cm."""
    root = root or demopacks_path() / "ProprioTransfer"
    pack_dir = root / robot["pack"]
    demos = sorted(d for d in pack_dir.iterdir() if d.is_dir())
    records = []
    for i, demo in enumerate(demos):
        group = split_of(i, len(demos))
        actions = load_actions(demo)
        for frame, action in enumerate(actions):
            if robot["kind"] == "al5d":
                rows = _al5d_rows(action)
            elif robot["kind"] == "pose":  # a recorded end-effector pose (the UR5)
                rows = {"L3": {k: (float(v), robot["pose_units"][k], "recorded")
                               for k, v in action["joint-position"].items()}}
            else:
                rows = _joint_rows(action, robot.get("joint_units", "rad"))
            for level, comps in rows.items():
                for comp, (value, unit, source) in comps.items():
                    records.append((demo.name, group, frame, level, comp, value, unit, source))
        if robot["kind"] == "al5d":
            fields = np.array([[a["rc-position-target"][f] for f in AL5D_FIELDS]
                               for a in actions], dtype=float)
            ee = ee_vector(fields)
            for frame, row in enumerate(ee):
                values = {"x": (row[0] * 100, "cm"), "y": (row[1] * 100, "cm"),
                          "z": (row[2] * 100, "cm"), "roll": (np.degrees(row[3]), "deg"),
                          "pitch": (np.degrees(row[4]), "deg"),
                          "yaw": (np.degrees(row[5]), "deg"), "gripper": (row[6], "")}
                for comp, (value, unit) in values.items():
                    records.append((demo.name, group, frame, "L3", comp, float(value), unit,
                                    "computed"))
    return pd.DataFrame(records, columns=["demo", "group", "frame", "level", "component",
                                          "value", "unit", "source"])


# ---------------------------------------------------------------------------
# Ranges and the constant baselines
# ---------------------------------------------------------------------------

def constant_baseline(train, statistic="mean"):
    """The constant prediction of each component: the mean or median of the
    training values. ``train`` is a Series of values."""
    if statistic == "mean":
        return float(train.mean())
    if statistic == "median":
        return float(train.median())
    raise ValueError(f"unknown statistic {statistic}")


def rmse(values, prediction):
    return float(np.sqrt(np.mean((np.asarray(values) - prediction) ** 2)))


def range_table(df, train_group="vp_training", test_group="vp_testing", n_train=None, seed=0):
    """One row per (level, component): the range over all frames, the flags,
    and the constant baselines fitted on ``train_group`` and tested on
    ``test_group``.

    ``n_train``: if given, the baselines are fitted on that many randomly
    chosen training frames (for example 100, the limited-data setting).

    Columns:
    - min, max, p01, p99, std: over all frames;
    - span: p99 - p01; flag: static, narrow or moving;
    - train_min, train_max, test_outside: the fraction of test frames outside
      the training range;
    - mean, median: the constant predictions;
    - rmse_mean, rmse_median: their RMSE on the test frames, in the unit of the
      component; nrmse_*: the same divided by the training range.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for (level, comp), g in df.groupby(["level", "component"], sort=False):
        unit = g["unit"].iloc[0]
        values = g["value"]
        train = g[g["group"] == train_group]["value"]
        if n_train is not None and n_train < len(train):
            train = train.iloc[rng.choice(len(train), n_train, replace=False)]
        test = g[g["group"] == test_group]["value"]
        p01, p99 = np.percentile(values, [1, 99])
        span = p99 - p01
        tol = TOLERANCE[unit]
        flag = "static" if span < tol else "narrow" if span < NARROW_FACTOR * tol else "moving"
        mean, median = constant_baseline(train, "mean"), constant_baseline(train, "median")
        train_range = train.max() - train.min()
        r_mean, r_median = rmse(test, mean), rmse(test, median)
        rows.append({
            "level": level, "component": comp, "unit": unit, "source": g["source"].iloc[0],
            "min": values.min(), "max": values.max(), "p01": p01, "p99": p99,
            "std": values.std(), "span": span, "flag": flag,
            "train_min": train.min(), "train_max": train.max(),
            "test_outside": float(((test < train.min()) | (test > train.max())).mean()),
            "mean": mean, "median": median,
            "rmse_mean": r_mean, "rmse_median": r_median,
            "nrmse_mean": r_mean / train_range if train_range > 0 else np.nan,
            "nrmse_median": r_median / train_range if train_range > 0 else np.nan,
        })
    return pd.DataFrame(rows)


def level_summary(table):
    """Per level: the number of components by flag and the mean normalized
    RMSE of the two baselines over the moving and narrow components."""
    out = []
    for level, g in table.groupby("level", sort=False):
        moving = g[g["flag"] != "static"]
        out.append({"level": level, "components": len(g),
                    "static": int((g["flag"] == "static").sum()),
                    "narrow": int((g["flag"] == "narrow").sum()),
                    "nrmse_mean": moving["nrmse_mean"].mean(),
                    "nrmse_median": moving["nrmse_median"].mean()})
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------
# The figure
# ---------------------------------------------------------------------------

GROUP_COLORS = {"sp_training": "#9db4c0", "vp_training": "#3b6e8f", "vp_testing": "#d1883a"}
FLAG_BACKGROUND = {"static": "#e6e6e6", "narrow": "#fbf0d0", "moving": "white"}


def ranges_figure(df, table, title):
    """One row per level, one panel per component. Each panel shows the
    distribution of the component in each group of the split (violins), the
    training mean (solid) and median (dashed), and the test RMSE of both."""
    levels = [lv for lv in LEVEL_NAMES if lv in set(table["level"])]
    ncols = max(len(table[table["level"] == lv]) for lv in levels)
    fig, axes = plt.subplots(len(levels), ncols, figsize=(1.9 * ncols + 1.2, 2.6 * len(levels)),
                             squeeze=False)
    for r, level in enumerate(levels):
        t = table[table["level"] == level].reset_index(drop=True)
        for c in range(ncols):
            ax = axes[r, c]
            if c >= len(t):
                ax.axis("off")
                continue
            row = t.iloc[c]
            g = df[(df["level"] == level) & (df["component"] == row["component"])]
            data = [g[g["group"] == grp]["value"].to_numpy() for grp in SPLIT_GROUPS]
            positions = range(len(SPLIT_GROUPS))
            for p, d in zip(positions, data):
                color = GROUP_COLORS[SPLIT_GROUPS[p]]
                if len(d) > 1 and np.ptp(d) > 1e-9:
                    parts = ax.violinplot([d], positions=[p], showextrema=True, widths=0.8)
                    parts["bodies"][0].set_facecolor(color)
                    parts["bodies"][0].set_alpha(0.8)
                    for key in ("cbars", "cmins", "cmaxes"):
                        parts[key].set_color(color)
                elif len(d):
                    ax.plot([p], [d[0]], "_", color=color, ms=20, mew=3)
            ax.axhline(row["mean"], color="black", lw=1.2, label="train mean")
            ax.axhline(row["median"], color="crimson", lw=1.2, ls="--", label="train median")
            ax.set_facecolor(FLAG_BACKGROUND[row["flag"]])
            ax.set_xticks(list(positions), ["enc", "reg", "test"], fontsize=7)
            ax.tick_params(axis="y", labelsize=7)
            unit = f" [{row['unit']}]" if row["unit"] else ""
            name = row["component"].replace("left_", "").replace("panda_", "") \
                .replace("_joint", "").replace("L_", "")
            flag = "" if row["flag"] == "moving" else f" ({row['flag']})"
            ax.set_title(f"{name}{unit}{flag}", fontsize=8)
            ax.set_xlabel(f"RMSE mean {row['rmse_mean']:.3g}, median {row['rmse_median']:.3g}\n"
                          f"test outside train: {row['test_outside']:.0%}",
                          fontsize=6.5, family="monospace")
            if c == 0:
                source = "" if row["source"] == "recorded" else "\n(computed)"
                ax.set_ylabel(LEVEL_NAMES[level].replace(" ", "\n", 1) + source,
                              rotation=0, ha="right", va="center", fontsize=9, weight="bold")
    axes[0, 0].legend(loc="upper right", fontsize=6, framealpha=0.8)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return fig
