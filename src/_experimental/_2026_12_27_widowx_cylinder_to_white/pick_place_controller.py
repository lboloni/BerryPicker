"""Pick up an object and put it on an area, from the true state of the object.

Meant for Gazebo, which knows the pose of the object and whether the gripper holds it
(demonstration/gazebo_object_participant.py).
"""

from copy import copy
import math
import random

from robot.widowx.move import move_pose_towards


class WidowXPickPlaceController:
    """One phase after the other: over, down, grasp, lift, carry, lower, release, away.

    The goal of a phase is calculated at every step from the current pose of the object. If
    the object is lost, or does not end on the area, it goes up and starts again,
    max_attempts times in all."""

    def __init__(self, exp, robot_controller):
        self.exp = exp
        self.robot_controller = robot_controller
        self.place = {field: random.uniform(*exp["place"][field]) for field in ("x", "y")}
        self.phase = "over"
        self.attempt = 1
        self.waited = 0.0
        self.pos_target = None

    def on_area(self, pose):
        return (all(low <= pose[field] <= high for field, (low, high) in self.exp["area"].items())
                and pose["z"] < self.exp["on_table_height"])

    def _goal(self, pose):
        """Where the gripper goes in this phase."""
        exp, target = self.exp, self.robot_controller.get_target()
        if self.phase in ("over", "down"):
            x, y = pose["x"], pose["y"]
        elif self.phase in ("carry", "lower"):
            # the object may be off the center of the gripper
            x = self.place["x"] + target["x"] - pose["x"]
            y = self.place["y"] + target["y"] - pose["y"]
        else:
            x, y = target["x"], target["y"]
        z = {"over": exp["travel_height"], "down": exp["grasp_height"], "lift": exp["travel_height"],
             "carry": exp["travel_height"], "lower": exp["place_height"],
             "up": exp["travel_height"], "away": exp["travel_height"]}.get(self.phase, target["z"])
        return self.robot_controller.POSE(self.robot_controller.exp, {
            "x": x, "y": y, "z": z, "roll": 0.0, "pitch": exp["pitch"], "yaw": math.atan2(y, x)})

    def _enter(self, phase):
        self.phase, self.waited = phase, 0.0

    def _retry(self):
        self.attempt += 1
        if self.attempt > self.exp["max_attempts"]:
            raise RuntimeError(f"The object is not on the area after {self.attempt - 1} attempts")
        self._enter("up")

    def _reached(self, target, goal):
        distance = math.dist([target[f] for f in "xyz"], [goal[f] for f in "xyz"])
        return distance <= self.exp["reached_distance"] and abs(target["pitch"] - goal["pitch"]) < 0.02

    def next_command(self, pose, held, dt):
        """The next command for this pose and held of the object, None when it is done."""
        command, target = self.robot_controller.COMMAND, self.robot_controller.get_target()
        pressure = self.exp["gripper_pressure"]
        if self.phase in ("lift", "carry", "lower") and not held:
            self._retry()
        # the gripper: sent once, at the start of the phase
        action = {"over": "release", "up": "release", "grasp": "grasp", "release": "release"}.get(self.phase)
        if action and self.waited == 0.0:
            self.waited = dt
            return command(target, action, pressure)
        self.waited += dt

        if self.phase == "grasp":
            if self.waited >= self.exp["gripper_time"]:
                self._enter("lift") if held else self._retry()
            return command(target)
        if self.phase == "release":
            if self.waited >= self.exp["gripper_time"]:
                self._enter("away")
            return command(target)

        goal = self._goal(pose)
        if self._reached(target, goal):
            if self.phase != "away":
                self._enter({"up": "over", "over": "down", "down": "grasp", "lift": "carry", "carry": "lower",
                             "lower": "release"}[self.phase])
            elif self.on_area(pose) and not held:
                return None
            else:
                self._retry()
            return command(target)
        # near the limits of the arm only a smaller step is slow enough for the joints
        for scale in (1.0, 0.5, 0.25):
            step = move_pose_towards(self.robot_controller.exp, target, goal, {
                field: speed * dt * scale for field, speed in self.exp["velocity"].items()})
            # the gripper points away from the base: forearm_roll and wrist_rotate stay at 0,
            # otherwise they have to flip in front of the base (DESIGN-WIDOWX.md, section 9)
            step["yaw"] = math.atan2(step["y"], step["x"])
            if self.robot_controller.can_reach(step, check_speed=True):
                self.pos_target = copy(step)
                return command(step)
        raise RuntimeError(f"Unreachable in the phase {self.phase}:\n{step}")

    def get_state(self):
        return {"phase": self.phase, "attempt": self.attempt, "place": dict(self.place)}
