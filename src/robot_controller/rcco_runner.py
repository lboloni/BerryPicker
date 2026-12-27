"""Drive a robot with a trained controller, in small moves; see DESIGN-RunRCCO.md."""

from dataclasses import dataclass
from functools import partial
import math
import pathlib
import threading
import time

import cv2
import numpy as np
import torch

from exp_run_config import Config
from demonstration_participant import (
    DemonstrationParticipant, DemonstrationSample, create_participants)
from demonstration_recorder import DemonstrationRecorder
from robot.position_factory import create_position, position_fields
from robot.safe_area import SafeAreaController
from robot_controller.robot_adapters import create_adapter
from robot_controller.roco_factory import create_controller


@dataclass
class Look:
    """What the controller sees and wants, and whether the robot may do it."""

    image: np.ndarray  # RGB
    problem: str = None  # why the next step is not allowed
    measured: np.ndarray = None
    wanted: np.ndarray = None
    joints: np.ndarray = None  # the command of the next step
    pose: object = None  # of the next step
    distance: float = 0.0  # of the next step
    angle: float = 0.0
    gripper: str = None  # grasp or release, if the controller wants to change it


class RCCOLeaderParticipant(DemonstrationParticipant):
    """Gives the commands of the runner to the robot, and records what the controller wanted.
    It starts after the camera and before the robot: without an image the robot does not start."""

    def __init__(self, robot, camera, camera_view):
        super().__init__("rcco", {}, None)
        self.command_name = robot.command_name
        self.camera, self.camera_view = camera, camera_view
        self.command = None
        self.telemetry = {}

    def start(self, context):
        self.camera.update(context, 0.0)
        if self.camera_view not in self.camera.sample(context).images:
            raise RuntimeError(f"No image from {self.camera_view}")

    def update(self, context, dt):
        context.commands[self.command_name] = self.command

    def sample(self, context):
        return DemonstrationSample(telemetry=dict(self.telemetry))


def motion(first, second):
    """The distance and the angle between two poses, given as 4x4 matrices."""
    cosine = (np.trace(first[:3, :3].T @ second[:3, :3]) - 1) / 2
    return (float(np.linalg.norm(first[:3, 3] - second[:3, 3])),
            math.acos(max(-1.0, min(1.0, cosine))))


def robot_limits(exp, robot):
    return exp["limits"]["simulated" if robot.exp["simulated"] else "real"]


def image_age(telemetry, view):
    if "views" in telemetry:  # ROS cameras
        return telemetry["views"][view]["age"]
    return time.monotonic() - telemetry["capture_time"][view]


class RCCORunner:
    """look() asks the controller and checks the answer; move() repeats it and drives.

    The arm moves only inside move, run and gripper. When they return, it stands still, with
    the motors on. An exception while driving parks the arm."""

    def __init__(self, exp, controller, exp_robot, recorder, leader, robot, camera, adapter):
        self.exp = exp
        self.controller = controller
        self.exp_robot = exp_robot
        self.recorder = recorder
        self.leader = leader
        self.robot, self.camera = robot, camera
        self.adapter = adapter
        self.simulated = robot.exp["simulated"]
        self.limits = robot_limits(exp, robot)
        self.stop_event = threading.Event()
        self.looks = 0
        self.finished = False

    @property
    def steps(self):
        return self.recorder.counter

    def start(self, confirmation=None):
        """A real robot starts only with a safe area, and with its name as the confirmation."""
        if not self.simulated:
            if not isinstance(self.robot.controller, SafeAreaController):
                raise RuntimeError("A real robot needs a safe area")
            if confirmation != self.robot.exp["robot_name"]:
                raise RuntimeError("Not confirmed, the robot was not started")
        self.controller.reset_context()
        try:
            self.recorder.start()
        except BaseException:
            self.stop()
            raise

    def stop(self):
        """Park the robot and end the recording."""
        self.finished = True
        self.recorder.stop()

    def predict(self, image):
        """The normalized position which the controller wants next, None while it has none."""
        preprocess = self.controller.components[self.exp["sp_component"]].preprocess_capture
        self.controller.receive_input(self.exp["input_label"], preprocess(image), self.looks)
        self.looks += 1
        self.controller.propagate()
        output = self.controller.read_output(self.exp["output_label"])
        return None if output is None else torch.as_tensor(output).detach().cpu().reshape(-1).numpy()

    def look(self, max_distance=math.inf, max_angle=math.inf):
        """The next step, not longer than the limits, and whether it is allowed."""
        context = self.recorder.context
        self.camera.update(context, 0.0)
        sample = self.camera.sample(context)
        view = self.exp["camera"]
        look = Look(cv2.cvtColor(sample.images[view], cv2.COLOR_BGR2RGB))
        look.measured = self.adapter.measured()
        age = image_age(sample.telemetry, view)
        if age > self.exp["max_image_age"]:
            look.problem = f"The image is {age:.1f} s old"
            return look
        output = self.predict(look.image)
        if output is None:
            look.problem = "The controller has no prediction yet"
            return look
        if not np.isfinite(output).all():
            look.problem = "The prediction is not a number"
            return look
        position = create_position(self.exp_robot).from_normalized_vector(self.exp_robot, output)
        look.wanted = np.array([position[field] for field in position_fields(self.exp_robot)])
        if not position.limit(self.exp_robot, position):
            look.problem = "The prediction is outside the joint limits"
            return look
        look.gripper = self._gripper_request(look.wanted[-1])
        self._plan_step(look, min(max_distance, self.limits["step"]),
                        min(max_angle, self.limits["step_angle"]))
        return look

    def _gripper_request(self, opening):
        """Between the two limits the gripper stays as it is."""
        last = self.adapter.gripper_action()
        if opening < self.exp["gripper_close_below"] and last != "grasp":
            return "grasp"
        if opening > self.exp["gripper_open_above"] and last != "release":
            return "release"
        return None

    def _plan_step(self, look, max_distance, max_angle):
        """The next command: the last command + the change which the controller wants.

        The controller predicts measured positions, and the measured arm hangs below its
        command. With the prediction itself as the command, it would sink at every step."""
        commanded = self.adapter.commanded()
        start = self.adapter.matrix(commanded)
        deviation, _ = motion(start, self.adapter.matrix(look.measured[:-1]))
        change = (look.wanted - look.measured)[:-1]
        scale = 1.0
        while True:
            look.distance, look.angle = motion(start, self.adapter.matrix(commanded + scale * change))
            over = max(look.distance / max_distance, look.angle / max_angle)
            if over <= 1.0001:
                break
            scale /= over
        look.joints = commanded + scale * change
        look.pose = self.adapter.pose(look.joints)
        look.problem = self.adapter.problem(look.pose)
        if deviation > self.exp["max_deviation"]:
            look.problem = f"The arm is {1000 * deviation:.0f} mm away from its command. Does it touch something?"

    def move(self, distance):
        """Drive until the arm has travelled the distance; returns why the move ended."""
        if distance > self.limits["move"]:
            raise ValueError(f"A move of {distance} m, the limit is {self.limits['move']} m")
        return self._drive(f"move {distance:.3f}", distance,
                           self.limits["move_angle"] * distance / self.limits["move"], self.exp["move_time"])

    def run(self):
        """Simulator only: drive until stop_event, with the gripper; returns why it ended."""
        if not self.simulated:
            raise RuntimeError("A real robot moves only step by step")
        return self._drive("run", math.inf, math.inf, math.inf, gripper=True)

    def _drive(self, event, distance, angle, duration, gripper=False):
        self.stop_event.clear()
        deadline = time.monotonic() + duration
        ignored = None  # the user has seen this request of the gripper and moves on
        first = True
        while True:
            if self.stop_event.is_set():
                return "Stopped"
            if self.steps >= self.exp["max_steps"]:
                return f"The run has reached {self.steps} steps"
            if distance < 1e-4 or angle < 1e-3:
                return "Done"
            if time.monotonic() > deadline:
                return "The time is over: the controller wants to stay here"
            look = self.look(distance, angle)
            if look.problem:
                return look.problem
            if first:
                ignored, first = look.gripper, False
            if look.gripper and gripper:
                self.gripper(look.gripper)
                continue
            if look.gripper and look.gripper != ignored:
                return f"The controller asks for the gripper: {look.gripper}"
            self._tick(self.adapter.command(look.pose), event, look)
            distance -= look.distance
            angle -= look.angle

    def gripper(self, action):
        """Close (grasp) or open (release) the gripper; the arm stays where it is."""
        for i in range(math.ceil(self.exp["gripper_time"] / self.recorder.tick_interval)):
            self._tick(self.adapter.hold(action if i == 0 else "hold"), action)

    def _tick(self, command, event, look=None):
        self.leader.command = command
        self.leader.telemetry = {"event": event, "wanted": None if look is None else look.wanted.tolist()}
        try:
            self.recorder.tick()
        except BaseException:
            self.stop()
            raise


def load_trained_controller(exp):
    """The controller and the robot exp/run of the training recipe, from the workspace of the flow."""
    config = Config()
    expruns_path, results_path = config.get_exprun_path(), config.get_results_path()
    flow_path = pathlib.Path(config["flows_path"], exp["flow"]).expanduser()
    config.set_exprun_path(flow_path / "expruns")
    config.set_results_path(flow_path / "results")
    try:
        load = partial(config.get_experiment, create_data_dir=False)
        exp_trec = load("robot_controller_training", exp["trec_run"])
        exp_roco = load(exp_trec["controller"]["exp"], exp_trec["controller"]["run"])
        exp_robot = load(exp_trec["robot"]["exp"], exp_trec["robot"]["run"])
        controller = create_controller(
            exp_roco, bundle_path=exp_trec.data_dir() / exp_trec["model_file"], experiment_loader=load)
    finally:
        config.set_exprun_path(expruns_path)
        config.set_results_path(pathlib.Path(results_path).expanduser())
    return controller, exp_robot


def create_runner(exp, collection_exp, machine_exp, demonstration, demo_dir):
    """The runner of a robot_controller_run exp/run; every run is recorded as a demonstration."""
    controller, exp_robot = load_trained_controller(exp)
    participants = {participant.name: participant
                    for participant in create_participants(collection_exp, machine_exp)}
    robot = participants.pop(exp["robot_participant"])
    camera = participants.pop(exp["camera_participant"])
    camera.exp["visualize"] = False  # the panel shows the image
    if robot.exp["robot_name"] != exp_robot["robot_name"]:
        raise ValueError(f"The controller was trained for {exp_robot['robot_name']}, not {robot.exp['robot_name']}")
    # a slower robot gets the same steps in a longer time
    speed = robot_limits(exp, robot)["speed"]
    robot.spec["moving_time"] = robot.exp["moving_time"] / speed
    leader = RCCOLeaderParticipant(robot, camera, exp["camera"])
    recorder = DemonstrationRecorder(
        demonstration, [camera, leader, robot, *participants.values()], demo_dir,
        collection_exp["tick_interval"] / speed)
    return RCCORunner(
        exp, controller, exp_robot, recorder, leader, robot, camera, create_adapter(robot, exp_robot))
