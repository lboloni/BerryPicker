"""The safety checks of the runner of trained controllers, with a fake robot."""

from pathlib import Path
import sys
import tempfile
import time
import types
import unittest
from unittest.mock import patch

import numpy as np

SRC = Path(__file__).parents[2]
sys.path[:0] = [str(SRC)]
sys.path.append(str(SRC / "demonstration"))

from demonstration_participant import DemonstrationParticipant, DemonstrationSample
from demonstration_recorder import DemonstrationRecorder
from robot.safe_area import SafeAreaController, SafeBox
from robot.widowx import SimulatedPositionController
from robot_controller.rcco_runner import RCCOLeaderParticipant, RCCORunner, create_runner
from robot_controller.run_panel import RunPanel

JOINTS = ["x", "y", "z", "gripper"]
EXP_ROBOT = {
    "robot_name": "widowx", "JOINTS": JOINTS, "enforce_limits": True,
    "POS_DEFAULT": dict.fromkeys(JOINTS, 0.0),
    "POS_MIN": dict.fromkeys(JOINTS, -1.0), "POS_MAX": dict.fromkeys(JOINTS, 1.0),
}
EXP = {
    "camera": "cam", "first_move": 0.01, "max_image_age": 0.5, "max_deviation": 0.03, "max_steps": 200,
    "move_time": 0.05, "gripper_time": 0.003, "gripper_close_below": 0.022, "gripper_open_above": 0.030,
    "limits": {
        "simulated": {"step": 0.015, "step_angle": 0.1, "move": 0.1, "move_angle": 0.52, "speed": 1.0},
        "real": {"step": 0.01, "step_angle": 0.07, "move": 0.03, "move_angle": 0.17, "speed": 0.5}},
}
LIMITS = dict.fromkeys(("x", "y", "z", "roll", "pitch", "yaw"))


class Demonstration:
    def __init__(self):
        self.actions, self.annotations, self.metadata = [], [], {"maxsteps": 0}

    def save_metadata(self):
        pass


class Camera(DemonstrationParticipant):
    def __init__(self):
        super().__init__("camera", {}, {})
        self.age = 0.0

    def update(self, context, dt):
        pass

    def sample(self, context):
        return DemonstrationSample(images={"cam": np.zeros((4, 4, 3), np.uint8)},
                                   telemetry={"capture_time": {"cam": time.monotonic() - self.age}})


class Robot(DemonstrationParticipant):
    """Its joints are x, y, z of the gripper. It hangs sag below the command."""

    def __init__(self, simulated, safe_area=True, sag=0.0):
        super().__init__("robot", {}, {
            "simulated": simulated, "robot_name": "widowx", "moving_time": 0.001,
            "controller_type": "position_controller",
            "POSE_DEFAULT": {"x": 0.3, "y": 0.0, "z": 0.2, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
            "POSE_MIN": dict.fromkeys(LIMITS, -4.0), "POSE_MAX": dict.fromkeys(LIMITS, 4.0)})
        self.controller = SimulatedPositionController(self.exp)
        if safe_area:
            self.controller = SafeAreaController(self.controller, SafeBox({
                "x": [0.2, 0.4], "y": [-0.2, 0.2], "z": [0.02, 0.34], "measured_margin": 0.04}))
        self.command_name, self.sag, self.blocked = "target", sag, None
        self.events = []

    def start(self, context):
        self.events.append("start")
        self.controller.start_robot()

    def update(self, context, dt):
        self.controller.move(context.commands["target"])

    def sample(self, context):
        return DemonstrationSample(action={"position": self.controller.get_target().as_dict()})

    def stop(self, context):
        self.events.append("park")


class Adapter:
    def __init__(self, robot):
        self.robot, self.controller = robot, robot.controller

    def measured(self):
        x, y, z = self.commanded() if self.robot.blocked is None else self.robot.blocked
        return np.array([x, y, z - self.robot.sag, 0.026])

    def commanded(self):
        target = self.controller.get_target()
        return np.array([target[field] for field in "xyz"])

    def matrix(self, joints):
        result = np.eye(4)
        result[:3, 3] = joints
        return result

    def pose(self, joints):
        return self.controller.POSE(self.robot.exp, {
            **dict(zip("xyz", map(float, joints))), "roll": 0.0, "pitch": 0.0, "yaw": 0.0})

    def problem(self, pose):
        return None if self.controller.can_reach(pose) else self.controller.reject_reason or "unreachable"

    def command(self, pose, gripper_action="hold"):
        return self.controller.COMMAND(pose, gripper_action)

    def hold(self, gripper_action="hold"):
        return self.command(self.controller.get_target(), gripper_action)

    def gripper_action(self):
        return self.controller.gripper_action


class TestRCCORunner(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = directory.name
        write = patch("demonstration_recorder.cv2.imwrite", return_value=True)
        write.start()
        self.addCleanup(write.stop)

    def runner(self, wish, simulated=False, started=True, **robot_args):
        """wish: the change of the position [x, y, z] which the controller wants, or a function
        of the measured position which returns the prediction."""
        self.robot, self.camera = Robot(simulated, **robot_args), Camera()
        self.demonstration = Demonstration()
        leader = RCCOLeaderParticipant(self.robot, self.camera, "cam")
        recorder = DemonstrationRecorder(
            self.demonstration, [self.camera, leader, self.robot], self.directory, tick_interval=0.001)
        controller = types.SimpleNamespace(reset_context=lambda: None)
        runner = RCCORunner(EXP, controller, EXP_ROBOT, recorder, leader, self.robot, self.camera,
                            Adapter(self.robot))

        def predict(image):
            measured = runner.adapter.measured()
            wanted = wish(measured) if callable(wish) else measured + np.array([*wish, 0.0])
            return (np.array(wanted) + 1) / 2
        runner.predict = predict
        if started:
            runner.start("widowx")
        return runner

    def z(self):
        return self.robot.controller.get_target()["z"]

    def test_a_far_prediction_becomes_small_steps_and_the_move_ends_at_the_distance(self):
        runner = self.runner([0.0, 0.0, -0.1])
        self.assertEqual(runner.move(0.025), "Done")
        self.assertAlmostEqual(self.z(), 0.175, places=4)
        targets = [0.2] + [action["position"]["z"] for action in self.demonstration.actions]
        self.assertLessEqual(max(-np.diff(targets)), 0.0101)

    def test_a_longer_move_than_the_limit_is_refused(self):
        with self.assertRaises(ValueError):
            self.runner([0.0, 0.0, -0.1]).move(0.05)

    def test_stops_at_the_safe_area(self):
        runner = self.runner([0.0, 0.0, -0.1])
        results = [runner.move(0.03) for _ in range(10)]
        self.assertIn("OUTSIDE SAFE AREA", results[-1])
        self.assertGreaterEqual(self.z(), 0.02)
        self.assertNotIn("park", self.robot.events)

    def test_bad_predictions_do_not_move_the_arm(self):
        for value, text in ((np.nan, "not a number"), (1.5, "joint limits")):
            runner = self.runner(lambda measured: [value, 0.0, 0.0, 0.026])
            self.assertIn(text, runner.move(0.01))
            self.assertEqual(runner.steps, 0)

    def test_an_old_image_does_not_move_the_arm(self):
        runner = self.runner([0.0, 0.0, -0.1])
        self.camera.age = 1.0
        self.assertIn("old", runner.move(0.01))
        self.assertEqual(runner.steps, 0)

    def test_an_arm_that_does_not_follow_ends_the_move(self):
        runner = self.runner([0.0, 0.0, -0.1])
        self.robot.blocked = [0.3, 0.0, 0.2]
        results = [runner.move(0.03) for _ in range(3)]
        self.assertIn("touch", results[-1])
        self.assertGreater(self.z(), 0.15)

    def test_a_sagging_arm_does_not_sink(self):
        runner = self.runner([0.0, 0.0, 0.0], sag=0.009)
        self.assertIn("stay", runner.move(0.03))
        self.assertGreater(runner.steps, 5)
        self.assertAlmostEqual(self.z(), 0.2, places=6)

    def test_measured_outside_the_safe_area_parks(self):
        runner = self.runner([0.0, 0.0, -0.01])
        with patch.object(self.robot.controller.controller, "get_position",
                          return_value={"x": 0.3, "y": 0.0, "z": -0.05}):
            with self.assertRaisesRegex(RuntimeError, "Measured position"):
                runner.move(0.01)
        self.assertIn("park", self.robot.events)

    def test_the_gripper_waits_for_the_user(self):
        runner = self.runner(lambda measured: [*measured[:2], measured[2] - 0.01,
                                               0.026 if measured[2] > 0.185 else 0.01])
        self.assertEqual(runner.move(0.03), "The controller asks for the gripper: grasp")
        self.assertEqual(runner.adapter.gripper_action(), "hold")
        # the user has seen it and moves on
        self.assertEqual(runner.move(0.01), "Done")
        height = self.z()
        runner.gripper("grasp")
        self.assertEqual(runner.adapter.gripper_action(), "grasp")
        self.assertEqual(self.z(), height)
        self.assertIsNone(runner.look().gripper)

    def test_stop_ends_the_run_in_the_simulator(self):
        runner = self.runner([0.0, 0.0, 0.0], simulated=True)
        old_tick = runner.recorder.tick

        def tick():
            old_tick()
            if runner.steps == 5:
                runner.stop_event.set()
        runner.recorder.tick = tick
        self.assertEqual(runner.run(), "Stopped")
        self.assertEqual(runner.steps, 5)
        self.assertNotIn("park", self.robot.events)

    def test_a_real_robot_does_not_run_freely(self):
        with self.assertRaisesRegex(RuntimeError, "only step by step"):
            self.runner([0.0, 0.0, 0.0]).run()

    def test_a_real_robot_needs_a_safe_area_and_a_confirmation(self):
        for args, name, text in (({"safe_area": False}, "widowx", "safe area"), ({}, "", "Not confirmed")):
            runner = self.runner([0.0, 0.0, 0.0], started=False, **args)
            with self.assertRaisesRegex(RuntimeError, text):
                runner.start(name)
            self.assertEqual(self.robot.events, [])

    def test_without_an_image_the_robot_does_not_start(self):
        runner = self.runner([0.0, 0.0, 0.0], started=False)
        with patch.object(self.camera, "sample", return_value=DemonstrationSample()):
            with self.assertRaisesRegex(RuntimeError, "No image"):
                runner.start("widowx")
        self.assertEqual(self.robot.events, [])

    def test_a_real_robot_is_slower(self):
        for simulated, factor in ((True, 1), (False, 2)):
            robot, camera = Robot(simulated), Camera()
            exp = {**EXP, "robot_participant": "robot", "camera_participant": "camera"}
            with patch("robot_controller.rcco_runner.load_trained_controller", return_value=(None, EXP_ROBOT)), \
                    patch("robot_controller.rcco_runner.create_participants", return_value=[robot, camera]), \
                    patch("robot_controller.rcco_runner.create_adapter"):
                runner = create_runner(exp, {"tick_interval": 0.1}, None, Demonstration(), self.directory)
            self.assertAlmostEqual(runner.recorder.tick_interval, 0.1 * factor)
            self.assertAlmostEqual(robot.spec["moving_time"], 0.001 * factor)
            self.assertEqual([p.name for p in runner.recorder.participants], ["camera", "rcco", "robot"])

    def press(self, panel, button):
        button.click()
        panel.thread.join()

    def test_the_panel_moves_only_when_pressed_and_parks(self):
        runner = self.runner([0.0, 0.0, -0.1])
        panel = RunPanel(runner)
        self.assertEqual(runner.steps, 0)
        self.assertEqual(panel.run.layout.display, "none")
        self.assertEqual(panel.distance.max, 30)
        self.press(panel, panel.move)
        self.assertAlmostEqual(self.z(), 0.19, places=4)
        self.press(panel, panel.park)
        self.assertEqual(self.robot.events, ["start", "park"])
        self.assertTrue(all(button.disabled for button in panel.buttons))

    def test_the_panel_disables_what_is_not_allowed(self):
        runner = self.runner(lambda measured: [*measured[:3], 0.01])
        panel = RunPanel(runner)
        self.assertEqual(panel.gripper.description, "Close the gripper")
        self.press(panel, panel.gripper)
        self.assertEqual(runner.adapter.gripper_action(), "grasp")
        self.assertTrue(panel.gripper.disabled)
        self.camera.age = 1.0
        self.press(panel, panel.again)
        self.assertTrue(panel.move.disabled)
        self.assertFalse(panel.park.disabled)

    def test_stop_is_seen_during_a_move(self):
        runner = self.runner([0.0, 0.0, 0.0], simulated=True)
        panel = RunPanel(runner)
        panel.run.click()
        while runner.steps < 3:
            time.sleep(0.001)
        panel.stop.click()
        panel.thread.join(timeout=5)
        self.assertFalse(panel.thread.is_alive())
        self.assertIn("Stopped", panel.message.value)


if __name__ == "__main__":
    unittest.main()
