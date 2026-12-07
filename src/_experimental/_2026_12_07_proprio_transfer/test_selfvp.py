"""Tests of Step 1 of PLAN-SelfVisualProprioception.md: LevelVector, physical_errors
with UNITS, annotate_levels and the generated robot_levels runs."""

import copy
import pathlib
import sys
import unittest

import numpy as np
import yaml

HERE = pathlib.Path(__file__).resolve().parent
SRC = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(SRC))

from al5d_ee_pose import ee_pose  # noqa: E402
from annotate_levels import L1_KEY, L3_KEY, annotate_actions, l3_values  # noqa: E402
from make_level_runs import LEVEL_RUNS, collect  # noqa: E402
from robot.level_vector import LevelVector  # noqa: E402
from robot.position_factory import POSITION_CLASSES  # noqa: E402
from visual_proprioception.transfer.transfer_data import physical_errors  # noqa: E402

EXPRUNS = SRC.parent / "data" / "expruns"


def level_exp(name):
    """A robot_levels run with its defaults, as a plain dict"""
    family = EXPRUNS / "robot_levels"
    exp = yaml.safe_load(open(family / "_defaults_robot_levels.yaml"))
    exp.update(yaml.safe_load(open(family / f"{name}.yaml")))
    return exp


class TestLevelVector(unittest.TestCase):

    def setUp(self):
        self.exp = {"robot_name": "level_vector", "enforce_limits": True, "JOINTS": ["x", "yaw"],
                    "POS_MIN": {"x": -10.0, "yaw": -90.0}, "POS_MAX": {"x": 30.0, "yaw": 90.0},
                    "POS_DEFAULT": {"x": 10.0, "yaw": 0.0}, "UNITS": {"x": "cm", "yaw": "deg"}}

    def test_registered(self):
        self.assertIs(POSITION_CLASSES["level_vector"], LevelVector)

    def test_round_trip(self):
        position = LevelVector(self.exp, {"x": 0.0, "yaw": 45.0})
        normalized = position.to_normalized_vector(self.exp)
        np.testing.assert_allclose(normalized, [0.25, 0.75])
        back = LevelVector.from_normalized_vector(self.exp, normalized)
        self.assertAlmostEqual(back["x"], 0.0, places=5)
        self.assertAlmostEqual(back["yaw"], 45.0, places=4)

    def test_physical_errors_use_units(self):
        errors = physical_errors(self.exp, [0.1, 0.5])
        self.assertAlmostEqual(errors[0][0], 4.0)
        self.assertEqual(errors[0][1], "cm")
        self.assertAlmostEqual(errors[1][0], 90.0)
        self.assertEqual(errors[1][1], "deg")


class TestAnnotateLevels(unittest.TestCase):

    POSITION = {"height": 5.0, "distance": 8.0, "heading": 10.0, "wrist_angle": -20.0,
                "wrist_rotation": 75.0, "gripper": 50.0}

    def test_l3_equals_ee_pose(self):
        actions = annotate_actions([{"rc-position-target": dict(self.POSITION)}])
        e = ee_pose(self.POSITION)
        self.assertAlmostEqual(actions[0][L3_KEY]["x"], e["x"] * 100)
        self.assertAlmostEqual(actions[0][L3_KEY]["z"], e["z"] * 100)
        self.assertAlmostEqual(actions[0][L3_KEY]["yaw"], 10.0)
        self.assertIn(L1_KEY, actions[0])

    def test_recorded_keys_unchanged_and_idempotent(self):
        action = {"rc-position-target": dict(self.POSITION), "rc-angle-target": {"0": 1.0}}
        once = annotate_actions([copy.deepcopy(action)])
        twice = annotate_actions(copy.deepcopy(once))
        self.assertEqual(once, twice)
        self.assertEqual(once[0]["rc-position-target"], self.POSITION)
        self.assertNotIn(L1_KEY, once[0])  # the recorded angles are kept, not recomputed
        self.assertEqual(once[0][L3_KEY], l3_values(self.POSITION))


class TestLevelRunsCoverData(unittest.TestCase):
    """Every generated run normalizes the data of its pack into [0, 1]."""

    def test_runs_cover_their_packs(self):
        from contact_sheet import demopacks_path
        root = demopacks_path() / "ProprioTransfer"
        if not root.exists():
            self.skipTest(f"no packs at {root}")
        for name, pack, _level, key, fields, _units, _description in LEVEL_RUNS:
            with self.subTest(run=name):
                exp = level_exp(name)
                self.assertEqual(exp["action_key"], key)
                data = collect(root / pack, key, exp["JOINTS"])
                lo = np.array([exp["POS_MIN"][f] for f in exp["JOINTS"]])
                hi = np.array([exp["POS_MAX"][f] for f in exp["JOINTS"]])
                normalized = (data - lo) / (hi - lo)
                self.assertGreaterEqual(normalized.min(), 0.0)
                self.assertLessEqual(normalized.max(), 1.0)


if __name__ == "__main__":
    unittest.main()
