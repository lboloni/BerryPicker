"""Keep the end effector of a robot inside a safe area; see robot/widowx/DESIGN-WIDOWX.md."""


class SafeBox:
    """A box in the frame of the robot base, in meters: [low, high] for x, y and z."""

    def __init__(self, exp_area):
        self.limits = {field: exp_area[field] for field in ("x", "y", "z")}
        self.measured_margin = exp_area["measured_margin"]

    def violation(self, pose, margin=0.0):
        """None if the pose is allowed, otherwise the reason as a text."""
        outside = [
            f"{field} {pose[field]:.3f}" for field, (low, high) in self.limits.items()
            if not low - margin <= pose[field] <= high + margin
        ]
        return "OUTSIDE SAFE AREA: " + " ".join(outside) if outside else None


def create_safe_area(exp_area):
    return {"box": SafeBox}[exp_area["type"]](exp_area)


class SafeAreaController:
    """A robot controller that passes on only the commands inside the safe area.

    A command outside keeps the last safe position and is signaled through feedback,
    which is attached by the control tool. The start and the stop run inside the wrapped
    controller and are not checked: the sleep pose is outside the area.
    """

    def __init__(self, controller, area):
        self.controller = controller
        self.area = area
        self.feedback = None
        self.reject_reason = None
        self.refused = False
        violation = area.violation(controller.POSE(controller.exp))
        if violation:
            raise ValueError(f"The default pose of the robot is not allowed: {violation}")

    def __getattr__(self, name):
        return getattr(self.controller, name)

    def can_reach(self, pose, check_speed=False):
        """A question, so there is no signal; reject_reason is set if the area is the cause."""
        self.reject_reason = self.area.violation(pose)
        if self.reject_reason:
            return False
        return self.controller.can_reach(pose, check_speed=check_speed)

    def move(self, command, **kwargs):
        # the arm is not where it was sent (sag, collision): end the collection
        measured = self.area.violation(self.get_position(), self.area.measured_margin)
        if measured:
            raise RuntimeError(f"Measured position {measured}")
        if isinstance(command, self.POSE):
            command = self.COMMAND(command)
        violation = self.area.violation(command.pose)
        if violation:
            command = self.COMMAND(
                self.get_target(), command.gripper_action, command.gripper_pressure
            )
            if self.feedback:
                self.feedback.signal(violation)
        elif self.refused and self.feedback:
            self.feedback.clear()
        self.refused = violation is not None
        self.controller.move(command, **kwargs)

    def move_joint_positions(self, *args, **kwargs):
        raise NotImplementedError("Joint moves are not checked against the safe area")

    def move_cartesian(self, *args, **kwargs):
        raise NotImplementedError("Cartesian trajectories are not checked against the safe area")
