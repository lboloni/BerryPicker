"""Tests of the importer's frame selection."""

import pathlib
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from to_demopack import _short, keep_moving  # noqa: E402


class TestKeepMoving(unittest.TestCase):

    def test_drops_frames_at_rest(self):
        states = np.array([[0, 0], [0.1, 0], [0.2, 0], [1.0, 0], [1.1, 0], [1.1, 2.0]])
        self.assertEqual(keep_moving(states, 0.5), [0, 3, 5])

    def test_keeps_first_and_all_when_moving(self):
        states = np.arange(10, dtype=float)[:, None]
        self.assertEqual(keep_moving(states, 0.5), list(range(10)))
        self.assertEqual(keep_moving(np.zeros((5, 3)), 0.5), [0])

    def test_short_names(self):
        self.assertEqual(_short("shoulder_pan.pos"), "shoulder_pan")
        self.assertEqual(_short("gripper"), "gripper")


if __name__ == "__main__":
    unittest.main()


class TestNames(unittest.TestCase):
    """The joint names as a list (SO-101) or as a dict with one list (Koch, UR5)."""

    def make(self, names):
        from lerobot_dataset import LeRobotDataset
        dataset = LeRobotDataset.__new__(LeRobotDataset)
        dataset.info = {"features": {"observation.state": {"names": names}}}
        return dataset

    def test_list(self):
        self.assertEqual(self.make(["a.pos", "b.pos"]).names(), ["a.pos", "b.pos"])

    def test_dict_with_one_list(self):
        self.assertEqual(self.make({"motors": ["motor_0", "motor_1"]}).names(), ["motor_0", "motor_1"])

    def test_dict_with_two_lists_fails(self):
        with self.assertRaises(ValueError):
            self.make({"a": ["x"], "b": ["y"]}).names()
