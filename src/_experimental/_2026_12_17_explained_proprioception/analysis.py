"""
analysis.py

The measures of DESIGN-ExplainedProprioception.md that need no VLM call. They work on the
answers per frame of the vlm_proprioception stages (predictions.csv, calls.jsonl), and the
comparison stage (Compare_VLM.ipynb) calls them:
- positions_geometry, positions_estimates: heading and distance computed by the code from the
  marks of the parts that P2 writes, not read by the VLM ("Risks", MeasureBench). Two versions:
  "geometric" uses only the numbers of the description H; "fit" fits a straight line on the
  labels of the other demonstrations of the same frames, so it reads test labels and is only an
  upper bound of what the marks hold;
- with_fallbacks_of: P1's answers with the fallbacks of a P2 condition applied ("Separating
  reading from falling back");
- abstention: on the frames P2 declined, the error P1 made there; on the frames P2 answered, P2
  against P1;
- bootstrap_rmse_difference: the paired bootstrap over frames (stratified by seed) of a
  difference of RMSE, for the confidence intervals of every comparison;
- reading_verdict, step2_decision: whether a field counts as read, and the rule for going on
  after step 2 (a field read that P1 does not read);
- repeatability: two runs with the same settings, to know how large a difference means nothing.

A "frame table" has one row per frame read, with the columns seed, frame, demo_index, and for
every field <field> (the estimate), <field>_true and <field>_fallback (whether the fallback value
was used), all normalized. Image positions are (x, y) from 0 to 1000, as in prompt P2.
"""
import math

import numpy as np
import pandas as pd

from _experimental._2026_12_17_explained_proprioception.experience import parse_parts

# a field counts as read (DESIGN-ExplainedProprioception.md, "Separating reading from falling back")
READ_CORRELATION = 0.3
MAX_FALLBACK_RATE = 0.5
BOOTSTRAP = 2000
CONFIDENCE = 0.95

# from the description H (descriptions/al5d-real_L2_H.md, "distance"): the length from the base to
# the wrist in the image, and the distance in inches that H gives for it
H_DISTANCE = ([110, 150, 175, 240, 340, 390, 430], [3, 4, 5, 6, 7, 8, 9])
# the parts whose direction from the base gives the heading, best first. All the arm beyond the
# shoulder is in the vertical plane of the heading, but the elbow is high above the table, and the
# tilt of the camera moves it down in the image, so it is not used
HEADING_PARTS = ["wrist", "gripper", "fingers", "forearm"]


# -- the frame tables ------------------------------------------------------------

def frame_table(predictions, fields, seed):
    """predictions.csv of a vlm_proprioception stage as a frame table"""
    table = predictions.assign(seed=seed)
    return table[["seed", "frame", "demo_index"] + [f"{field}{suffix}" for field in fields
                                                     for suffix in ["", "_true", "_fallback"]]]


def errors(table, fields):
    """[frames, fields]: estimate - truth"""
    return np.stack([table[field].to_numpy() - table[f"{field}_true"].to_numpy() for field in fields], axis=1)


def field_rmse(table, fields):
    return {field: float(np.sqrt(np.mean(e ** 2))) for field, e in zip(fields, errors(table, fields).T)}


def paired(a, b):
    """The frames that two frame tables share (same seed and frame), in the same order"""
    keys = a[["seed", "frame"]].merge(b[["seed", "frame"]])
    index = pd.MultiIndex.from_frame(keys)
    return (a.set_index(["seed", "frame"]).loc[index].reset_index(),
            b.set_index(["seed", "frame"]).loc[index].reset_index())


# -- the confidence intervals ----------------------------------------------------

def bootstrap_rmse_difference(error_a, error_b, groups=None, n=BOOTSTRAP, seed=0):
    """The paired bootstrap of RMSE(a) - RMSE(b) over the frames, resampled within each group
    (the seeds). error_a, error_b: [frames] or [frames, fields] on the same frames; with several
    fields, the RMSE is averaged over them. Returns the difference, its confidence interval, the
    ratio RMSE(a) / RMSE(b) and the number of frames."""
    a, b = np.asarray(error_a, float), np.asarray(error_b, float)
    a, b = (a[:, None], b[:, None]) if a.ndim == 1 else (a, b)
    def rmse(sq):
        return np.sqrt(sq.mean(axis=-2)).mean(axis=-1)
    retval = {"frames": len(a), "rmse_a": float("nan"), "rmse_b": float("nan"), "difference": float("nan"),
              "low": float("nan"), "high": float("nan"), "ratio": float("nan")}
    if len(a) == 0:
        return retval
    groups = np.zeros(len(a), int) if groups is None else np.asarray(groups)
    rng = np.random.default_rng(seed)
    samples = np.concatenate([np.flatnonzero(groups == g)[rng.integers(0, (groups == g).sum(), (n, (groups == g).sum()))]
                              for g in np.unique(groups)], axis=1)
    difference = rmse(a[samples] ** 2) - rmse(b[samples] ** 2)
    tail = (1 - CONFIDENCE) / 2 * 100
    retval.update({"rmse_a": float(rmse(a ** 2)), "rmse_b": float(rmse(b ** 2)),
                   "difference": float(rmse(a ** 2) - rmse(b ** 2)),
                   "low": float(np.percentile(difference, tail)), "high": float(np.percentile(difference, 100 - tail))})
    retval["ratio"] = retval["rmse_a"] / retval["rmse_b"] if retval["rmse_b"] > 0 else float("nan")
    return retval


def verdict(interval):
    """better, worse, or same: whether the interval of RMSE(a) - RMSE(b) excludes 0"""
    if not interval["frames"] or math.isnan(interval["high"]):
        return "–"
    return "better" if interval["high"] < 0 else "worse" if interval["low"] > 0 else "same"


def pair_intervals(a, b, fields, seed=0):
    """Per field and for the average over the fields: the paired interval of RMSE(a) - RMSE(b) on
    the frames both tables share"""
    a, b = paired(a, b)
    ea, eb, groups = errors(a, fields), errors(b, fields), a["seed"].to_numpy()
    rows = []
    for j, field in enumerate(fields + ["average"]):
        columns = slice(None) if field == "average" else slice(j, j + 1)
        interval = bootstrap_rmse_difference(ea[:, columns], eb[:, columns], groups, seed=seed)
        rows.append({"field": field, **interval, "verdict": verdict(interval)})
    return rows


# -- reading and falling back -----------------------------------------------------

def reading_verdict(table, fields, fallback, seed=0):
    """Per field, over all the seeds of one estimator: the fallback rate; on the answered frames,
    the correlation, the RMSE and that of the fallback value, with the interval of their
    difference; read: the correlation is above READ_CORRELATION, the interval is below 0, and the
    field is answered in at least 1 - MAX_FALLBACK_RATE of the frames. fallback: the normalized
    fallback value of every field"""
    rows = []
    for j, field in enumerate(fields):
        answered = ~table[f"{field}_fallback"].to_numpy()
        value, truth = table[field].to_numpy()[answered], table[f"{field}_true"].to_numpy()[answered]
        interval = bootstrap_rmse_difference(value - truth, fallback[j] - truth, table["seed"].to_numpy()[answered], seed=seed)
        correlation = float(pd.Series(value).corr(pd.Series(truth))) if answered.sum() > 2 else float("nan")
        fallback_rate = float(1 - answered.mean())
        rows.append({"field": field, "frames": len(table), "fallback_rate": fallback_rate,
                     "correlation_answered": correlation, "rmse_answered": interval["rmse_a"],
                     "rmse_fallback_on_answered": interval["rmse_b"], "difference": interval["difference"],
                     "low": interval["low"], "high": interval["high"],
                     "read": bool(fallback_rate <= MAX_FALLBACK_RATE and correlation > READ_CORRELATION
                                  and interval["high"] < 0)})
    return rows


def step2_decision(verdicts):
    """The rule for going on after step 2 (DESIGN-ExplainedProprioception.md, "Steps"): a P2
    condition passes if it reads at least one field that the P1 condition of the same target does
    not read. verdicts: the rows of reading_verdict with target, estimator and prompt_version"""
    verdicts = pd.DataFrame(verdicts)
    rows = []
    for target, group in verdicts.groupby("target"):
        read = group[group.read].groupby("estimator").field.apply(set).to_dict()
        versions = group.groupby("estimator").prompt_version.first()
        for p1 in versions[versions == "P1"].index:
            for estimator in versions[versions != "P1"].index:
                new = sorted(read.get(estimator, set()) - read.get(p1, set()))
                rows.append({"target": target, "estimator": estimator, "against": p1,
                             "read": " ".join(sorted(read.get(estimator, set()))) or "–",
                             "read_by_p1": " ".join(sorted(read.get(p1, set()))) or "–",
                             "new_fields": " ".join(new) or "–", "passes": bool(new)})
    return rows


def with_fallbacks_of(p1, p2, fields):
    """P1's answers, with the value of P2 in every field and frame where P2 fell back (there the
    value of P2 is its fallback value). If this is as good as P2, P2 gained only by abstaining"""
    p1, p2 = paired(p1, p2)
    table = p1.copy()
    for field in fields:
        fell_back = p2[f"{field}_fallback"].to_numpy()
        table[field] = np.where(fell_back, p2[field], p1[field])
        table[f"{field}_fallback"] = fell_back
    return table


def abstention(p1, p2, fields, fallback, seed=0):
    """Per field: on the frames P2 declined, the RMSE of P1 and of the fallback value there, and how
    often P1 was worse than the fallback (good abstention declines where P1 was worse); on the
    frames P2 answered, P2 against P1 with the paired interval"""
    p1, p2 = paired(p1, p2)
    groups = p1["seed"].to_numpy()
    rows = []
    for j, field in enumerate(fields):
        declined = p2[f"{field}_fallback"].to_numpy()
        truth = p1[f"{field}_true"].to_numpy()
        e1, e2, ef = p1[field].to_numpy() - truth, p2[field].to_numpy() - truth, fallback[j] - truth
        answered = ~declined
        interval = bootstrap_rmse_difference(e2[answered], e1[answered], groups[answered], seed=seed)
        rmse = lambda e: float(np.sqrt(np.mean(e ** 2))) if len(e) else float("nan")
        rows.append({"field": field, "frames": len(truth), "declined": int(declined.sum()),
                     "rmse_p1_on_declined": rmse(e1[declined]), "rmse_fallback_on_declined": rmse(ef[declined]),
                     "p1_worse_on_declined": float(np.mean(np.abs(e1[declined]) > np.abs(ef[declined]))) if declined.any() else float("nan"),
                     "answered": int(answered.sum()), "rmse_p2_on_answered": interval["rmse_a"],
                     "rmse_p1_on_answered": interval["rmse_b"], "difference": interval["difference"],
                     "low": interval["low"], "high": interval["high"], "verdict": verdict(interval)})
    return rows


def repeatability(a, b, fields, seed=0):
    """Two runs with the same settings: per field, how often exactly one of them is null, the mean
    absolute difference of the values where both answered, and the interval of the difference of
    their RMSE. A difference between two conditions of this size means nothing"""
    a, b = paired(a, b)
    groups = a["seed"].to_numpy()
    rows = []
    for field in fields:
        null_a, null_b = a[f"{field}_fallback"].to_numpy(), b[f"{field}_fallback"].to_numpy()
        both = ~null_a & ~null_b
        truth = a[f"{field}_true"].to_numpy()
        interval = bootstrap_rmse_difference(a[field].to_numpy() - truth, b[field].to_numpy() - truth, groups, seed=seed)
        rows.append({"field": field, "frames": len(a), "null_disagreement": float(np.mean(null_a != null_b)),
                     "both_answered": int(both.sum()),
                     "mean_abs_difference": float(np.mean(np.abs(a[field].to_numpy()[both] - b[field].to_numpy()[both]))) if both.any() else float("nan"),
                     "rmse_a": interval["rmse_a"], "rmse_b": interval["rmse_b"],
                     "difference": interval["difference"], "low": interval["low"], "high": interval["high"]})
    return rows


# -- the estimate from the positions of the parts -----------------------------------

def mark(parts, name):
    """The mean of the marks of the part called exactly name, or None"""
    part = parts.get(name)
    if not part or not part["at"]:
        return None
    return np.mean(np.array(part["at"], float), axis=0)


def frame_parts(texts):
    """The PARTS of the answers of one frame; a later answer (the second reading of the visual
    check) corrects an earlier one"""
    parts = {}
    for text in texts:
        parts.update(parse_parts(text))
    return parts


def positions_geometry(calls):
    """From the PARTS of every frame (calls: {frame: texts}): the direction from the base to the
    first marked part of HEADING_PARTS (degrees; 0 to the left, positive toward the top of the
    image, as heading in H) and the length from the base to the wrist (0..1000 units). The base
    never moves, so its position is the median of its marks over all the frames, which needs no
    label. NaN where the parts are not marked"""
    parts = {frame: frame_parts(texts) for frame, texts in calls.items()}
    bases = [m for m in (mark(p, "base") for p in parts.values()) if m is not None]
    base = np.median(np.array(bases), axis=0) if bases else None
    rows = []
    for frame, p in parts.items():
        row = {"frame": frame, "angle": float("nan"), "angle_part": None, "length": float("nan")}
        if base is not None:
            for name in HEADING_PARTS:
                at = mark(p, name)
                if at is not None and np.hypot(*(at - base)) > 0:
                    row["angle"] = math.degrees(math.atan2(-(at[1] - base[1]), -(at[0] - base[0])))
                    row["angle_part"] = name
                    break
            wrist = mark(p, "wrist")
            if wrist is not None:
                row["length"] = float(np.hypot(*(wrist - base)))
        rows.append(row)
    geometry = pd.DataFrame(rows, columns=["frame", "angle", "angle_part", "length"])
    geometry.attrs["base"] = None if base is None else base.tolist()
    return geometry


def normalize(exp_robot, field, value):
    low, high = exp_robot["POS_MIN"][field], exp_robot["POS_MAX"][field]
    return np.clip((np.asarray(value, float) - low) / (high - low), 0, 1)


def leave_group_out_line(x, y, groups):
    """For every row, the straight line y = a x + b fitted on the rows of the other groups (NaN
    where x is NaN, or where the other groups have fewer than 3 rows with x)"""
    estimate = np.full(len(x), np.nan)
    for g in np.unique(groups):
        train = (groups != g) & ~np.isnan(x)
        test = (groups == g) & ~np.isnan(x)
        if train.sum() >= 3 and np.std(x[train]) > 1e-9 and test.any():
            slope, intercept = np.polyfit(x[train], y[train], 1)
            estimate[test] = slope * x[test] + intercept
    return estimate


def fit_groups(table):
    """The groups of the leave-group-out fit: the demonstrations, or 5 blocks of frames in order if
    there is only one demonstration (per seed: a frame is never fitted on its own seed's copy)"""
    if table["demo_index"].nunique() > 1:
        return table["demo_index"].to_numpy()
    order = table["frame"].rank(method="dense").to_numpy()
    return np.minimum((order - 1) * 5 // max(order.max(), 1), 4).astype(int)


def positions_estimates(table, geometry, exp_robot, mode):
    """The frame table with heading and distance computed from the marks (geometry: a frame table's
    seed and frame, and the columns of positions_geometry). mode: "geometric" (the numbers of H)
    or "fit" (a straight line on the labels of the other demonstrations). Where the marks are
    missing, the answer of the VLM is kept (its fallback included). <field>_from_marks says which"""
    table = table.merge(geometry[["seed", "frame", "angle", "length"]], on=["seed", "frame"], how="left")
    if mode == "geometric":
        heading = normalize(exp_robot, "heading", table["angle"])
        distance = normalize(exp_robot, "distance", np.interp(table["length"], *H_DISTANCE))
        heading[np.isnan(table["angle"])] = np.nan
        distance[np.isnan(table["length"])] = np.nan
    elif mode == "fit":
        groups = fit_groups(table)
        heading = np.full(len(table), np.nan)
        distance = np.full(len(table), np.nan)
        for s in table["seed"].unique():
            rows = (table["seed"] == s).to_numpy()
            heading[rows] = leave_group_out_line(table["angle"].to_numpy()[rows], table["heading_true"].to_numpy()[rows], groups[rows])
            distance[rows] = leave_group_out_line(table["length"].to_numpy()[rows], table["distance_true"].to_numpy()[rows], groups[rows])
    else:
        raise Exception(f"Unknown mode {mode}")
    for field, value in [("heading", heading), ("distance", distance)]:
        computed = ~np.isnan(value)
        table[field] = np.where(computed, value, table[field])
        table[f"{field}_fallback"] = np.where(computed, False, table[f"{field}_fallback"])
        table[f"{field}_from_marks"] = computed
    return table.drop(columns=["angle", "length"])


def results_rows(template, table, estimator):
    """results.csv of a stage (template) with the RMSE of a derived estimator (a frame table)"""
    rows = template.copy()
    rmse = field_rmse(table, list(rows["joint"]))
    for i, field in rows["joint"].items():
        if rows.loc[i, "rmse"] > 0:
            rows.loc[i, "rmse_physical"] *= rmse[field] / rows.loc[i, "rmse"]
        rows.loc[i, "rmse"] = rmse[field]
    rows["estimator"] = estimator
    rows["frames"] = len(table)
    return rows
