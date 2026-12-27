"""High-level controller delegating WidowX operations to Interbotix."""

from copy import copy
from math import isfinite
import logging
from time import monotonic, perf_counter, sleep

from .position import WidowXCommand, WidowXPose
from .runtime import get_default_runtime


logger = logging.getLogger(__name__)


class PositionController:
    """Control and observe a WidowX through ``InterbotixManipulatorXS``."""

    POSE = WidowXPose
    COMMAND = WidowXCommand

    def __init__(self, exp, runtime=None, bot=None):
        self.exp = exp
        self.runtime = runtime or get_default_runtime()
        self.started = False
        self.target = WidowXPose(exp)
        self.gripper_action = "hold"
        # the joints where the arm rested at a ready start; the sleep pose goes there
        self.rest_joints = None
        if bot is None:
            self.bot = self.runtime.create_manipulator(
                self,
                robot_model=exp.get("robot_model", "wx250s"),
                robot_name=exp.get("interbotix_robot_name"),
                group_name=exp.get("group_name", "arm"),
                gripper_name=exp.get("gripper_name", "gripper"),
                moving_time=exp.get("moving_time", 2.0),
                accel_time=exp.get("accel_time", 0.3),
                gripper_pressure=exp.get("gripper_pressure", 0.5),
            )
        else:
            self.bot = bot
            self.runtime.register_manipulator(
                self, bot, exp.get("interbotix_robot_name", exp.get("robot_model", "wx250s"))
            )

    def start_robot(self):
        self.runtime.acquire(self)
        self.started = True
        try:
            self.start_temperatures = self._read_temperatures()
            self._check_temperatures("start", self.start_temperatures, self.exp["temperature_max_start"])
            self._set_position_gain()
            startup_pose = self.exp.get("startup_pose", "hold")
            if startup_pose == "hold":
                self.bot.arm.capture_joint_positions()
            elif startup_pose == "ready":
                # with the torque off, the arm rests on its cradle below the sleep joints
                if not self._at_joints(self.bot.arm.group_info.joint_sleep_positions,
                                       self.exp["sleep_tolerance"]):
                    raise RuntimeError("WidowX must start from the sleep pose; park it first")
                # the cradle is beyond the joint limits of the shoulder and the elbow
                info = self.bot.arm.group_info
                self.rest_joints = [
                    min(max(joint, low), high) for joint, low, high in zip(
                        self.bot.arm.get_joint_positions(),
                        info.joint_lower_limits, info.joint_upper_limits)
                ]
                # at torque on the motors go back to their last goal: slowly, not in 0.1 s
                self.bot.arm.set_trajectory_time(
                    moving_time=self.exp["transition_time"],
                    accel_time=self.exp["transition_time"] / 4,
                )
                self._set_pwm(self.exp["pwm_max"])
                self.bot.core.robot_torque_enable("group", "all", True)
                self.bot.arm.capture_joint_positions()
                self._transition(self.exp["READY_JOINTS"])
            elif startup_pose == "home":
                self.go_home()
            elif startup_pose == "sleep":
                self.go_sleep()
            elif startup_pose == "default":
                self.move(WidowXCommand(WidowXPose(self.exp)))
            else:
                raise ValueError(f"Unsupported WidowX startup_pose: {startup_pose}")
            self.target = self.get_position()
        except Exception:
            self.started = False
            self.runtime.release(self)
            raise

    def _require_started(self):
        if not self.started:
            raise RuntimeError("WidowX robot is not started")

    def get_position(self):
        self._require_started()
        return self._pose_from_matrix(self.bot.arm.get_ee_pose())

    def _pose_from_matrix(self, matrix):
        roll, pitch, yaw = self.runtime.rotation_matrix_to_euler_angles(matrix[:3, :3])
        return WidowXPose(self.exp, {
            "x": float(matrix[0, 3]),
            "y": float(matrix[1, 3]),
            "z": float(matrix[2, 3]),
            "roll": float(roll),
            "pitch": float(pitch),
            "yaw": float(yaw),
        })

    def get_joint_target(self):
        """The joints of the last command."""
        return [float(value) for value in self.bot.arm.get_joint_commands()]

    def forward_kinematics(self, joints):
        """The pose of the end effector at these joints, as a 4x4 matrix."""
        import modern_robotics

        return modern_robotics.FKinSpace(self.bot.arm.robot_des.M, self.bot.arm.robot_des.Slist, joints)

    def pose_at(self, joints):
        """The pose of the end effector at these joints."""
        return self._pose_from_matrix(self.forward_kinematics(joints))

    def get_target(self):
        return copy(self.target)

    def get_state(self):
        pose = self.get_position()
        state = {
            "timestamp": monotonic(),
            "pose": pose.as_dict(),
            "joint_positions": [float(value) for value in self.bot.arm.get_joint_positions()],
            "gripper_action": self.gripper_action,
        }
        if hasattr(self.bot, "gripper"):
            state["gripper_position"] = float(self.bot.gripper.get_finger_position())
        return state

    @staticmethod
    def _pose_kwargs(pose):
        return {field: pose[field] for field in WidowXPose.FIELDS}

    def can_reach(self, pose, check_speed=False):
        """IK check against the joint position limits only, from the current joints,
        or from READY_JOINTS before the start (the arm will move from there).
        Interbotix would also reject solutions that cannot be reached within one
        moving_time; that check is left to move, so it is switched off here, unless
        check_speed is set: then the pose must be reachable in the next step, with a 10 %
        margin, because move solves the IK again from newer measured joints."""
        if not isinstance(pose, WidowXPose):
            raise TypeError("WidowX reachability requires a WidowXPose")
        pose.validate(self.exp)
        joints = self.bot.arm.get_joint_positions() if self.started else self.exp["READY_JOINTS"]
        moving_time = self.bot.arm.moving_time
        self.bot.arm.moving_time = 0.9 * moving_time if check_speed else float("inf")
        started = perf_counter()
        try:
            solution, reachable = self.bot.arm.set_ee_pose_components(
                **self._pose_kwargs(pose), custom_guess=joints, execute=False,
            )
        finally:
            self.bot.arm.moving_time = moving_time
        logger.info(
            "IK check: duration=%.4fs reachable=%s target=%s measured_joints=%s solution=%s",
            perf_counter() - started, reachable, pose.as_dict(), joints, solution,
        )
        return bool(reachable)

    def move(self, command, moving_time=None, blocking=True):
        self._require_started()
        if isinstance(command, WidowXPose):
            command = WidowXCommand(command)
        if not isinstance(command, WidowXCommand):
            raise TypeError("WidowX move requires a WidowXCommand or WidowXPose")
        command.pose.validate(self.exp)
        if command.gripper_action != "hold" and not hasattr(self.bot, "gripper"):
            raise RuntimeError("WidowX controller has no configured gripper")
        _, reachable = self.bot.arm.set_ee_pose_components(
            **self._pose_kwargs(command.pose),
            custom_guess=self.bot.arm.get_joint_positions(),
            moving_time=moving_time,
            blocking=blocking,
        )
        if not reachable:
            raise ValueError(
                f"Interbotix could not reach WidowX target:\n{command.pose}"
            )
        self._apply_gripper(command)
        self.target = copy(command.pose)

    def _apply_gripper(self, command):
        if command.gripper_action == "hold":
            return
        if not hasattr(self.bot, "gripper"):
            raise RuntimeError("WidowX controller has no configured gripper")
        if command.gripper_pressure is not None:
            self.bot.gripper.set_pressure(command.gripper_pressure)
        delay = self.exp.get("gripper_delay", 1.0)
        if command.gripper_action == "grasp":
            self.bot.gripper.grasp(delay=delay)
        else:
            self.bot.gripper.release(delay=delay)
        self.gripper_action = command.gripper_action

    def command_gripper(self, effort, duration):
        self._require_started()
        if not hasattr(self.bot, "gripper"):
            raise RuntimeError("WidowX controller has no configured gripper")
        effort, duration = float(effort), float(duration)
        if not isfinite(effort) or not isfinite(duration) or duration < 0:
            raise ValueError("WidowX gripper effort must be finite and duration nonnegative")
        self.bot.gripper.gripper_controller(effort, duration)

    def move_joint_positions(self, joints, moving_time=None, blocking=True):
        self._require_started()
        if not self.bot.arm.set_joint_positions(
            joints, moving_time=moving_time, blocking=blocking
        ):
            raise ValueError("Interbotix rejected WidowX joint positions")
        self.target = self._pose_from_matrix(self.bot.arm.get_ee_pose_command())

    def move_cartesian(self, **kwargs):
        self._require_started()
        if not self.bot.arm.set_ee_cartesian_trajectory(**kwargs):
            raise ValueError("Interbotix could not execute WidowX Cartesian trajectory")
        self.target = self._pose_from_matrix(self.bot.arm.get_ee_pose_command())

    def _transition(self, joints):
        """Joint-space move with transition_time, then wait until the joints settle.
        The trajectory time is set before the move, since Interbotix checks the joint
        speeds with it; afterwards it goes back to the streaming moving_time."""
        self.bot.arm.set_trajectory_time(
            moving_time=self.exp["transition_time"],
            accel_time=self.exp["transition_time"] / 4,
        )
        if not self.bot.arm.set_joint_positions(joints, blocking=True):
            raise ValueError(f"Interbotix rejected the WidowX transition to {joints}")
        deadline = monotonic() + self.exp["settle_timeout"]
        while not self._at_joints(joints):
            if monotonic() > deadline:
                raise RuntimeError(
                    f"WidowX did not settle at {joints}: {self.bot.arm.get_joint_positions()}"
                )
            sleep(0.05)
        self.bot.arm.set_trajectory_time(
            moving_time=self.exp["moving_time"], accel_time=self.exp["accel_time"]
        )
        self.target = self._pose_from_matrix(self.bot.arm.get_ee_pose_command())

    def _at_joints(self, joints, tolerance=None):
        tolerance = self.exp["settle_tolerance"] if tolerance is None else tolerance
        return max(
            abs(measured - goal)
            for measured, goal in zip(self.bot.arm.get_joint_positions(), joints)
        ) <= tolerance

    def go_home(self):
        self._require_started()
        self._transition([0.0] * len(self.exp["READY_JOINTS"]))

    def go_sleep(self):
        """Through the ready pose to the sleep pose: where the arm rested at the start,
        or the nominal sleep joints."""
        self._require_started()
        self._transition(self.exp["READY_JOINTS"])
        self._transition(self.rest_joints or self.bot.arm.group_info.joint_sleep_positions)

    def _read_temperatures(self):
        """In Celsius, by motor. Motor by motor, since a group read leaves out the shadow motors."""
        return {
            name: self.bot.core.robot_get_motor_registers("single", name, "Present_Temperature")[0]
            for name in self.exp["temperature_motors"]
        }

    def _check_temperatures(self, moment, temperatures, limit):
        """Print the temperatures, with the change since the start, and raise if a motor is
        hotter than the limit. A motor which reaches its own limit switches its torque off,
        and the arm falls; these limits are lower, to stop between two demonstrations."""
        text = ", ".join(f"{name} {value} ({value - self.start_temperatures[name]:+d})"
                         for name, value in temperatures.items())
        print(f"WidowX motor temperatures at the {moment}, C (since the start): {text}")
        hot = [name for name, value in temperatures.items() if value > limit]
        if hot:
            raise RuntimeError(f"WidowX motors {hot} are hotter than {limit} C at the {moment}: "
                               f"{text}. Let the arm cool down, parked, with the torque off")

    def _set_position_gain(self):
        """Raise the proportional gain of the motors, so that the arm sags less.

        The position controller inside each motor is proportional only: from the factory
        P = 800, I = 0, D = 0. Its output is P * (goal - measured position), so at the goal
        it gives no torque at all, and the arm sinks until the error is large enough to
        carry its weight: about 1.5 degrees per Nm for a joint with two motors, 1 to 3 cm
        at the gripper. More power does not help, Goal_PWM is already at its maximum.

        - P = 1500: the error goes with 1/P, so about half of the sag remains. It is the
          value which the demos of Interbotix set for the same joints. Much more could make
          the arm vibrate or overload the motors.
        - I stays 0. It would remove the rest of the sag, but it can overshoot, and when the
          arm is blocked it keeps pushing harder.
        - Only the waist, the shoulder and the elbow, which carry the arm (the waist has no
          weight to carry, but friction). The wrist motors have little load.
        - Motor by motor, with the shadow motors: the shoulder and the elbow have two motors
          each, and a group write does not reach the second one. With different gains the
          two would share the load unevenly.
        - At every start: the motors forget the gain when they lose power, and when the
          driver sets their operating mode.
        """
        for name in self.exp["position_p_gain_motors"]:
            self.bot.core.robot_set_motor_registers(
                "single", name, "Position_P_Gain", self.exp["position_p_gain"])

    def _set_pwm(self, value):
        """Goal_PWM limits the motor output also in position mode. Written motor by
        motor, since a group write does not reach the shadow motors."""
        for name in self.exp["pwm_ramp_motors"]:
            self.bot.core.robot_set_motor_registers("single", name, "Goal_PWM", int(value))

    def _torque_off_softly(self):
        """Lower Goal_PWM from pwm_ramp_start to 0 over torque_off_ramp_time, so that
        the arm settles under gravity, then torque off, then Goal_PWM back to the
        maximum. Holding the arm needs only a few percent of pwm_max."""
        ramp = self.exp["torque_off_ramp_time"] > 0
        if ramp:
            steps = 20
            for step in range(steps + 1):
                self._set_pwm(self.exp["pwm_ramp_start"] * (1 - step / steps))
                sleep(self.exp["torque_off_ramp_time"] / steps)
        self.bot.core.robot_torque_enable("group", "all", False)
        if ramp:
            self._set_pwm(self.exp["pwm_max"])

    def stop_robot(self):
        self._require_started()
        try:
            shutdown_pose = self.exp.get("shutdown_pose", "sleep")
            if shutdown_pose == "home":
                self.go_home()
            elif shutdown_pose == "sleep":
                self.go_sleep()
                self._torque_off_softly()
            elif shutdown_pose != "hold":
                raise ValueError(f"Unsupported WidowX shutdown_pose: {shutdown_pose}")
            # last, so that a hot arm is parked before the error
            self._check_temperatures("stop", self._read_temperatures(), self.exp["temperature_max_stop"])
        finally:
            self.started = False
            self.runtime.release(self)
