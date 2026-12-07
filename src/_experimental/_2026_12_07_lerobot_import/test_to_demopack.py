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
