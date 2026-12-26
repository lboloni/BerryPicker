import contextlib
import io
import pathlib
import sys
import unittest

sys.path.extend([
    str(pathlib.Path(__file__).parents[2]),
    str(pathlib.Path(__file__).parents[2] / "demonstration"),
    str(pathlib.Path(__file__).parent / "widowx"),
])

from demonstration_participant import DemonstrationContext, WidowXParticipant
from remote_control.feedback import Feedback
from robot.safe_area import SafeAreaController, create_safe_area
from robot.widowx import SimulatedPositionController, WidowXCommand, WidowXPose
from widowx_test_support import robot_exp

AREA = {"type": "box", "x": [0.2, 0.4], "y": [-0.17, 0.17], "z": [0.1, 0.34],
        "measured_margin": 0.04}


class RecordingFeedback:
    def __init__(self):
        self.calls = []

    def signal(self, reason):
        self.calls.append(reason)

    def clear(self):
        self.calls.append("clear")


def pose(**fields):
    return WidowXPose(robot_exp(), {**robot_exp()["POSE_DEFAULT"], **fields})


class TestSafeArea(unittest.TestCase):
    def make_controller(self):
        controller = SafeAreaController(
            SimulatedPositionController(robot_exp()), create_safe_area(AREA))
        controller.feedback = RecordingFeedback()
        controller.start_robot()
        return controller

    def test_can_reach_is_false_on_every_side_without_a_signal(self):
        controller = self.make_controller()
        self.assertTrue(controller.can_reach(pose(x=0.4, y=-0.17, z=0.1)))
        self.assertIsNone(controller.reject_reason)
        for fields in ({"x": 0.19}, {"x": 0.41}, {"y": -0.18}, {"y": 0.18}, {"z": 0.09}, {"z": 0.35}):
            self.assertFalse(controller.can_reach(pose(**fields)))
            self.assertIn(next(iter(fields)), controller.reject_reason)
        self.assertEqual(controller.feedback.calls, [])

    def test_refused_move_holds_the_position_applies_the_gripper_and_signals(self):
        controller = self.make_controller()
        controller.move(pose(x=0.35))
        controller.move(WidowXCommand(pose(z=0.0), "grasp", 0.5), blocking=False)
        self.assertEqual(controller.get_position()["x"], 0.35)
        self.assertEqual(controller.get_position()["z"], 0.2)
        self.assertEqual(controller.get_state()["gripper_action"], "grasp")
        controller.move(pose(x=0.34))
        self.assertEqual(controller.feedback.calls, ["OUTSIDE SAFE AREA: z 0.000", "clear"])
        self.assertEqual(controller.get_position()["x"], 0.34)

    def test_measured_position_far_outside_ends_the_collection(self):
        controller = self.make_controller()
        for z, allowed in ((0.07, True), (0.05, False)):
            controller.controller.get_position = lambda: pose(z=z)
            if allowed:
                controller.move(pose(x=0.35))
            else:
                with self.assertRaisesRegex(RuntimeError, "Measured position .* z 0.050"):
                    controller.move(pose(x=0.36))
        self.assertEqual(controller.get_target()["x"], 0.35)

    def test_unchecked_moves_and_a_default_pose_outside_are_refused(self):
        controller = self.make_controller()
        with self.assertRaises(NotImplementedError):
            controller.move_joint_positions([0.0] * 6)
        with self.assertRaises(NotImplementedError):
            controller.move_cartesian(x=0.1)
        with self.assertRaisesRegex(ValueError, "default pose"):
            SafeAreaController(SimulatedPositionController(robot_exp()),
                               create_safe_area({**AREA, "z": [0.3, 0.4]}))

    def test_participant_records_the_executed_pose(self):
        exp = robot_exp()
        exp["safe_area"] = AREA
        participant = WidowXParticipant("widowx", {"command": "target"}, exp, simulated=True)
        context = DemonstrationContext()
        participant.start(context)
        context.commands["target"] = WidowXCommand(pose(x=0.6))
        participant.update(context, 0.1)
        self.assertEqual(participant.sample(context).telemetry["command"]["pose"]["x"], 0.3)
        participant.stop(context)

    def test_feedback_rumbles_on_every_signal_and_prints_once(self):
        rumbles = []
        joystick = type("Joystick", (), {"rumble": lambda self, milliseconds: rumbles.append(1)})()
        feedback = Feedback(["rumble", "beep", "print"], joystick)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            feedback.clear()
            feedback.signal("EDGE")
            feedback.signal("EDGE")
            feedback.clear()
        self.assertEqual(len(rumbles), 2)
        self.assertEqual(out.getvalue(), "\aEDGE\nOK\n")
        with self.assertRaisesRegex(ValueError, "smoke"):
            Feedback(["smoke"])


if __name__ == "__main__":
    unittest.main()
