import pathlib
import sys
import unittest
from unittest.mock import patch

import cv2
import numpy as np

sys.path.append(str(pathlib.Path(__file__).parents[2]))

from camera.camera_modes import open_camera, square

MODE = {"format": "MJPG", "width": 1280, "height": 720, "fps": 30}


class FakeCapture:
    """A camera which offers only 15 images per second"""

    def __init__(self, *args):
        self.values = {}
        self.released = False

    def isOpened(self):
        return True

    def set(self, name, value):
        self.values[name] = 15 if name == cv2.CAP_PROP_FPS else value

    def get(self, name):
        return self.values[name]

    def release(self):
        self.released = True


class TestCameraModes(unittest.TestCase):
    def test_square_is_the_middle_and_is_not_squeezed(self):
        image = np.zeros((720, 1280, 3), np.uint8)
        cv2.circle(image, (640, 360), 180, (255, 255, 255), -1)
        image[:, :280] = image[:, 1000:] = 255  # outside of the middle square
        result = square(image, (512, 512))
        self.assertEqual(result.shape, (512, 512, 3))
        rows, columns = np.nonzero(result[:, :, 0] > 127)
        self.assertAlmostEqual(np.ptp(rows), 256, delta=2)
        self.assertAlmostEqual(np.ptp(columns), 256, delta=2)
        self.assertAlmostEqual(columns.mean(), 255.5, delta=1)

    def test_a_camera_which_does_something_else_is_an_error(self):
        with patch("camera.camera_modes.cv2.VideoCapture", FakeCapture):
            with self.assertRaisesRegex(RuntimeError, "'fps': 15"):
                open_camera("camera", MODE)
            open_camera("camera", {**MODE, "fps": 15})


if __name__ == "__main__":
    unittest.main()
