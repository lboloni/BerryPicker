"""Tests of the AL5D end-effector conversion.

Run from the BerryPicker root:
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 <venv>/bin/python -m pytest src/_experimental/_2026_12_07_proprio_transfer
"""

import itertools
import pathlib
import sys
import unittest
from math import pi

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from al5d_ee_pose import (  # noqa: E402
    DEFAULT_GEOMETRY, EE_FIELDS, FIELDS, INCH, AL5DGeometry, ee_bounds, ee_pose,
    ee_pose_by_fk, ee_vector, joint_angles)

# POS_DEFAULT, POS_MIN and POS_MAX of data/expruns/robot_al5d/position_controller_00.yaml
POS_DEFAULT = {"height": 5.0, "distance": 5.0, "heading": 0.0,
               "wrist_angle": -45.0, "wrist_rotation": 75.0, "gripper": 100}
POS_MIN = {"height": 1.0, "distance": 3.0, "heading": -90.0,
           "wrist_angle": -90.0, "wrist_rotation": 45.0, "gripper": 0}
POS_MAX = {"height": 5.0, "distance": 10.0, "heading": 90.0,
           "wrist_angle": 0.0, "wrist_rotation": 105.0, "gripper": 100}


def grid(steps=5):
    axes = [np.linspace(POS_MIN[f], POS_MAX[f], steps) for f in FIELDS]
    for row in itertools.product(*axes):
        yield dict(zip(FIELDS, row))


class TestClosedForm(unittest.TestCase):

    def test_default_position(self):
        g = DEFAULT_GEOMETRY
        p = ee_pose(POS_DEFAULT)
        r = 5 * INCH + g.tool_length_m * np.cos(np.radians(-45))
        self.assertAlmostEqual(p["x"], r)
        self.assertAlmostEqual(p["y"], 0.0)
        self.assertAlmostEqual(p["z"], g.shoulder_height_m + 5 * INCH
                               - g.tool_length_m * np.sin(np.radians(45)))
        self.assertAlmostEqual(p["pitch"], pi / 4)
        self.assertAlmostEqual(p["roll"], 0.0)
        self.assertAlmostEqual(p["yaw"], 0.0)
        self.assertAlmostEqual(p["gripper"], 1.0)

    def test_heading_rotates_about_z(self):
        p0 = ee_pose(POS_DEFAULT)
        p90 = ee_pose({**POS_DEFAULT, "heading": 90.0})
        self.assertAlmostEqual(p90["x"], 0.0)
        self.assertAlmostEqual(p90["y"], p0["x"])
        self.assertAlmostEqual(p90["z"], p0["z"])
        self.assertAlmostEqual(p90["yaw"], pi / 2)
        flipped = ee_pose({**POS_DEFAULT, "heading": 90.0},
                          AL5DGeometry(heading_sign=-1.0))
        self.assertAlmostEqual(flipped["y"], -p0["x"])

    def test_gripper_down(self):
        p = ee_pose({**POS_DEFAULT, "wrist_angle": -90.0})
        self.assertAlmostEqual(p["x"], 5 * INCH)
        self.assertAlmostEqual(p["pitch"], pi / 2)

    def test_accepts_object_with_values(self):
        class Pos:
            values = POS_DEFAULT
        self.assertEqual(ee_pose(Pos()), ee_pose(POS_DEFAULT))

    def test_missing_field(self):
        with self.assertRaises(KeyError):
            ee_pose({"height": 5.0})


class TestVector(unittest.TestCase):

    def test_vector_matches_dict(self):
        rows = list(grid(3))
        arr = np.array([[r[f] for f in FIELDS] for r in rows])
        out = ee_vector(arr)
        self.assertEqual(out.shape, (len(rows), len(EE_FIELDS)))
        for row, vec in zip(rows, out):
            expected = ee_pose(row)
            np.testing.assert_allclose(vec, [expected[f] for f in EE_FIELDS], atol=1e-12)

    def test_single_row(self):
        vec = ee_vector([POS_DEFAULT[f] for f in FIELDS])
        self.assertEqual(vec.shape, (len(EE_FIELDS),))

    def test_bad_shape(self):
        with self.assertRaises(ValueError):
            ee_vector(np.zeros((4, 5)))


class TestForwardKinematics(unittest.TestCase):

    def test_ik_reproduces_wrist_position(self):
        # the geometric IK must place the wrist at (distance, height)
        for pos in grid(4):
            a = joint_angles(pos)
            s = np.radians(a["shoulder"])
            f = s + np.radians(a["elbow"]) - np.pi
            r = 5.75 * np.cos(s) + 7.375 * np.cos(f)
            z = 5.75 * np.sin(s) + 7.375 * np.sin(f)
            self.assertAlmostEqual(r, pos["distance"], places=9)
            self.assertAlmostEqual(z, pos["height"], places=9)

    def test_closed_form_equals_fk(self):
        geometries = [DEFAULT_GEOMETRY,
                      AL5DGeometry(tool_length_m=0.1, shoulder_height_m=0.05,
                                   roll_zero_deg=90.0, heading_sign=-1.0)]
        for g in geometries:
            for pos in grid(4):
                a, b = ee_pose(pos, g), ee_pose_by_fk(pos, g)
                for f in EE_FIELDS:
                    self.assertAlmostEqual(a[f], b[f], places=6, msg=(f, pos))


class TestBounds(unittest.TestCase):

    def test_bounds_contain_grid(self):
        low, high = ee_bounds(POS_MIN, POS_MAX, steps=5)
        for pos in grid(3):
            p = ee_pose(pos)
            for f in EE_FIELDS:
                self.assertLessEqual(low[f] - 1e-12, p[f])
                self.assertLessEqual(p[f], high[f] + 1e-12)
        # the workspace is about half a metre across
        self.assertLess(high["x"] - low["x"], 0.6)
        self.assertGreater(high["y"] - low["y"], 0.3)


if __name__ == "__main__":
    unittest.main()
