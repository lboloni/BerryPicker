import pathlib
import sys
import unittest

sys.path.append(str(pathlib.Path(__file__).resolve().parents[2]))

from _experimental._2026_12_27_widowx_cylinder_to_white.pick_place_controller import WidowXPickPlaceController
from robot.widowx import WidowXCommand, WidowXPose

EXP = {
    "area": {"x": [0.21, 0.39], "y": [0.04, 0.22]}, "on_table_height": 0.02,
    "place": {"x": [0.30, 0.30], "y": [0.12, 0.12]}, "pitch": 1.5, "travel_height": 0.12,
    "grasp_height": 0.022, "place_height": 0.024, "reached_distance": 0.002,
    "gripper_time": 0.3, "gripper_pressure": 0.5, "max_attempts": 2,
    "velocity": {"x": 0.1, "y": 0.1, "z": 0.08, "roll": 0.5, "pitch": 0.5, "yaw": 0.5},
}
ROBOT = {
    "robot_name": "widowx", "controller_type": "position_controller",
    "POSE_DEFAULT": {"x": 0.3, "y": 0.0, "z": 0.2, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
    "POSE_MIN": {"x": -1.0, "y": -1.0, "z": -1.0, "roll": -3.2, "pitch": -3.2, "yaw": -3.2},
    "POSE_MAX": {"x": 1.0, "y": 1.0, "z": 1.0, "roll": 3.2, "pitch": 3.2, "yaw": 3.2},
}


class FakeWorld:
    """An arm that is at once where it is sent, and an object that follows the gripper."""

    POSE, COMMAND = WidowXPose, WidowXCommand

    def __init__(self):
        self.exp, self.target = ROBOT, WidowXPose(ROBOT)
        self.object, self.held, self.phases = {"x": 0.3, "y": -0.1, "z": 0.0127}, False, []

    def get_target(self):
        return self.target

    def can_reach(self, pose, check_speed=False):
        return True

    def run(self, controller, lose_in=None):
        for _ in range(1000):
            command = controller.next_command(self.object, self.held, 0.1)
            if not self.phases or self.phases[-1] != controller.phase:
                self.phases.append(controller.phase)
            if command is None:
                return
            self.target = command.pose
            if command.gripper_action == "grasp":
                self.held = abs(self.target["y"] - self.object["y"]) < 0.01
            if command.gripper_action == "release" or controller.phase == lose_in:
                self.held = False
                self.object = dict(self.object, z=0.0127)
            if self.held:
                self.object = {"x": self.target["x"], "y": self.target["y"], "z": self.target["z"] - 0.0093}
        raise AssertionError("it did not end")


class TestWidowXPickPlaceController(unittest.TestCase):
    def test_puts_the_object_on_the_place(self):
        world = FakeWorld()
        controller = WidowXPickPlaceController(EXP, world)
        world.run(controller)
        self.assertEqual(world.phases, ["over", "down", "grasp", "lift", "carry", "lower", "release", "away"])
        self.assertAlmostEqual(world.object["x"], 0.30, delta=0.003)
        self.assertAlmostEqual(world.object["y"], 0.12, delta=0.003)

    def test_raises_when_the_object_is_always_lost(self):
        world = FakeWorld()
        with self.assertRaisesRegex(RuntimeError, "after 2 attempts"):
            world.run(WidowXPickPlaceController(EXP, world), lose_in="lift")


if __name__ == "__main__":
    unittest.main()
