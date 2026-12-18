"""The measures of the explained proprioception that need no VLM call (analysis.py)"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from _experimental._2026_12_17_explained_proprioception import analysis as an

FIELDS = ["heading", "distance"]
ROBOT = {"POS_MIN": {"heading": -90.0, "distance": 3.0}, "POS_MAX": {"heading": 90.0, "distance": 10.0}}


def table(values, truth, fell_back=None, seed=0, demos=None):
    """A frame table from [frames, fields] arrays"""
    values, truth = np.asarray(values, float), np.asarray(truth, float)
    fell_back = np.zeros_like(values, bool) if fell_back is None else np.asarray(fell_back, bool)
    frame = pd.DataFrame({"seed": seed, "frame": np.arange(len(values)),
                          "demo_index": np.zeros(len(values), int) if demos is None else demos})
    for j, field in enumerate(FIELDS):
        frame[field], frame[f"{field}_true"], frame[f"{field}_fallback"] = values[:, j], truth[:, j], fell_back[:, j]
    return frame


def answer(wrist=None, base=(710, 500), forearm=None):
    """The PARTS of a P2 answer"""
    lines = ["1. PARTS", f"base: visible; at {base}; recognized by the black disc"]
    lines.append(f"forearm: visible; at {forearm}; recognized by the silver tube" if forearm else "forearm: not visible")
    lines.append(f"wrist: visible; at {wrist}; recognized by the marker" if wrist else "wrist: not visible")
    return "\n".join(lines + ["", "2. FIELDS", "heading: needs forearm; estimate 0"])


RNG = np.random.default_rng(0)
TRUTH = RNG.uniform(0, 1, (200, 2))


def test_bootstrap_of_equal_and_better_errors():
    error = RNG.normal(0, 0.1, (200, 2))
    same = an.bootstrap_rmse_difference(error, error)
    assert same["difference"] == 0 and same["low"] == 0 and same["high"] == 0
    better = an.bootstrap_rmse_difference(error * 0.5, error, groups=np.repeat([0, 1], 100))
    assert better["high"] < 0 and better["ratio"] == pytest.approx(0.5)
    assert an.verdict(better) == "better" and an.verdict(an.bootstrap_rmse_difference(error, error * 0.5)) == "worse"
    assert an.bootstrap_rmse_difference(np.zeros(0), np.zeros(0))["frames"] == 0


def test_reading_verdict():
    noisy = TRUTH + RNG.normal(0, 0.02, TRUTH.shape)
    fell_back = np.zeros_like(TRUTH, bool)
    fell_back[:, 1] = True                                        # distance: always null
    rows = {r["field"]: r for r in an.reading_verdict(table(np.where(fell_back, 0.5, noisy), TRUTH, fell_back), FIELDS, [0.5, 0.5])}
    assert rows["heading"]["read"] and rows["heading"]["fallback_rate"] == 0
    assert not rows["distance"]["read"] and rows["distance"]["fallback_rate"] == 1
    guess = np.full_like(TRUTH, 0.5) + RNG.normal(0, 0.3, TRUTH.shape)   # a number not read from the image
    assert not any(r["read"] for r in an.reading_verdict(table(guess, TRUTH), FIELDS, [0.5, 0.5]))


def test_step2_needs_a_field_that_p1_does_not_read():
    verdicts = [{"target": "t", "estimator": e, "prompt_version": v, "field": f, "read": r}
                for e, v, f, r in [("G-P1", "P1", "heading", True), ("G-P1", "P1", "distance", False),
                                   ("G-P2-H", "P2", "heading", True), ("G-P2-H", "P2", "distance", True),
                                   ("G-P2-short", "P2", "heading", True), ("G-P2-short", "P2", "distance", False)]]
    rows = {r["estimator"]: r for r in an.step2_decision(verdicts)}
    assert rows["G-P2-H"]["passes"] and rows["G-P2-H"]["new_fields"] == "distance"
    assert not rows["G-P2-short"]["passes"]      # heading alone, as P1 reads it, is not enough


def test_fallbacks_of_p2_applied_to_p1():
    p1 = table(TRUTH + 0.1, TRUTH)
    fell_back = np.zeros_like(TRUTH, bool)
    fell_back[:50, 0] = True
    p2 = table(np.where(fell_back, 0.5, TRUTH), TRUTH, fell_back)
    mixed = an.with_fallbacks_of(p1, p2, FIELDS)
    assert (mixed["heading"][:50] == 0.5).all() and np.allclose(mixed["heading"][50:], TRUTH[50:, 0] + 0.1)
    assert mixed["heading_fallback"][:50].all() and not mixed["distance_fallback"].any()
    rows = {r["field"]: r for r in an.abstention(p1, p2, FIELDS, [0.5, 0.5])}
    assert rows["heading"]["declined"] == 50 and rows["heading"]["rmse_p1_on_declined"] == pytest.approx(0.1)
    assert rows["heading"]["verdict"] == "better"      # where P2 answers it is exact, P1 is 0.1 off
    assert rows["distance"]["declined"] == 0


def test_paired_uses_the_shared_frames():
    a, b = table(TRUTH, TRUTH), table(TRUTH[:150], TRUTH[:150])
    a2, b2 = an.paired(a, b.iloc[::-1])
    assert len(a2) == 150 and (a2["frame"].to_numpy() == b2["frame"].to_numpy()).all()


def test_repeatability():
    fell_back = np.zeros_like(TRUTH, bool)
    fell_back[:20, 0] = True
    a, b = table(TRUTH, TRUTH), table(np.where(fell_back, 0.5, TRUTH + 0.01), TRUTH, fell_back)
    rows = {r["field"]: r for r in an.repeatability(a, b, FIELDS)}
    assert rows["heading"]["null_disagreement"] == pytest.approx(0.1)
    assert rows["distance"]["mean_abs_difference"] == pytest.approx(0.01)
    assert an.repeatability(a, a, FIELDS)[0]["difference"] == 0


def test_positions_geometry():
    calls = {0: [answer(wrist=(470, 500))],                       # to the left, 240 from the base
             1: [answer(wrist=(710, 300), base=(712, 502))],      # straight up
             2: [answer(forearm=(610, 600))],                     # no wrist: heading from the forearm
             3: [answer()]}
    geometry = an.positions_geometry(calls).set_index("frame")
    assert geometry.attrs["base"] == [710, 500]                   # the median of the base marks
    assert geometry.loc[0, "angle"] == pytest.approx(0) and geometry.loc[0, "length"] == pytest.approx(240)
    assert geometry.loc[1, "angle"] == pytest.approx(90)
    assert geometry.loc[2, "angle"] == pytest.approx(-45) and geometry.loc[2, "angle_part"] == "forearm"
    assert np.isnan(geometry.loc[2, "length"]) and np.isnan(geometry.loc[3, "angle"])
    # the second reading of the visual check corrects the first
    assert an.positions_geometry({0: [answer(wrist=(100, 100)), answer(wrist=(470, 500))]}).loc[0, "length"] == pytest.approx(240)


def test_positions_estimates_geometric():
    calls = {0: [answer(wrist=(470, 500))], 1: [answer()]}
    geometry = an.positions_geometry(calls).assign(seed=0)
    vlm = table([[0.9, 0.9], [0.3, 0.4]], [[0.5, 3 / 7], [0.3, 0.4]], [[False, True], [False, True]])
    result = an.positions_estimates(vlm, geometry, ROBOT, "geometric")
    assert result.loc[0, "heading"] == pytest.approx(0.5)                  # 0 degrees
    assert result.loc[0, "distance"] == pytest.approx((6 - 3) / 7)         # H: 240 is about 6 inches
    assert not result.loc[0, "distance_fallback"] and result.loc[0, "distance_from_marks"]
    assert result.loc[1, "heading"] == 0.3 and result.loc[1, "distance_fallback"]   # no marks: the VLM's answer


def test_positions_estimates_fit_uses_other_demonstrations():
    n = 40
    angle = np.linspace(-80, 80, n)
    calls = {i: [answer(wrist=(round(710 - 200 * np.cos(np.radians(a))), round(500 - 200 * np.sin(np.radians(a)))))]
             for i, a in enumerate(angle)}
    geometry = an.positions_geometry(calls).assign(seed=0)
    truth = np.stack([0.2 + 0.004 * angle, np.full(n, 0.5)], axis=1)
    vlm = table(np.full((n, 2), 0.5), truth, demos=np.arange(n) % 4)
    result = an.positions_estimates(vlm, geometry, ROBOT, "fit")
    assert np.allclose(result["heading"], truth[:, 0], atol=0.01)
    assert an.fit_groups(table(np.zeros((10, 2)), np.zeros((10, 2)))).tolist() == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]


def test_results_rows():
    template = pd.DataFrame({"joint": FIELDS, "rmse": [0.2, 0.1], "rmse_physical": [36.0, 0.7],
                             "estimator": "G-P2-H", "frames": 9})
    rows = an.results_rows(template, table(TRUTH + 0.1, TRUTH), "G-P2-H+positions")
    assert rows.rmse.tolist() == pytest.approx([0.1, 0.1]) and rows.rmse_physical.tolist() == pytest.approx([18.0, 0.7])
    assert (rows.estimator == "G-P2-H+positions").all() and (rows.frames == 200).all()
