import pathlib
import sys
import unittest
from types import SimpleNamespace

sys.path.append(str(pathlib.Path(__file__).resolve().parents[2] / "demonstration"))
sys.path.append(str(pathlib.Path(__file__).resolve().parents[2]))

from gazebo_object_participant import is_held

FINGERS = ["left_finger", "right_finger"]


def contact(first, second, *normal):
    x, y, z = normal
    return SimpleNamespace(collision1_name=first, collision2_name=second,
                           contact_normals=[SimpleNamespace(x=x, y=y, z=z)])


class TestIsHeld(unittest.TestCase):
    def test_held_between_the_fingers_in_any_order_of_the_names(self):
        self.assertTrue(is_held([contact("cylinder", "left_finger", 0, 1, 0),
                                 contact("cylinder", "right_finger", 0, -1, 0)], FINGERS))
        self.assertTrue(is_held([contact("cylinder", "left_finger", 0, 1, 0),
                                 contact("right_finger", "cylinder", 0, 1, 0)], FINGERS))

    def test_not_held(self):
        self.assertFalse(is_held([], FINGERS))
        self.assertFalse(is_held([contact("cylinder", "ground", 0, 0, 1),
                                  contact("cylinder", "left_finger", 0, 1, 0)], FINGERS))
        # both fingers press on the top
        self.assertFalse(is_held([contact("cylinder", "left_finger", 0, 0, 1),
                                  contact("cylinder", "right_finger", 0, 0, 1)], FINGERS))


if __name__ == "__main__":
    unittest.main()
