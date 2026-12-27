"""What differs between the robots when a trained controller drives them (rcco_runner.py)."""

import numpy as np

from robot.position_factory import position_fields


class WidowXAdapter:
    """The WidowX 250s: the controller predicts the joints and the gripper opening; the arm
    is commanded with poses of the gripper, because the safe area checks poses."""

    def __init__(self, participant, exp_robot):
        fields = [*participant.JOINTS, "gripper"]
        if position_fields(exp_robot) != fields:
            raise ValueError(f"The controller predicts {position_fields(exp_robot)}, the robot needs {fields}")
        self.controller = participant.controller

    def measured(self):
        """The measured joints and gripper, in the order of the prediction."""
        state = self.controller.get_state()
        return np.array([*state["joint_positions"], state["gripper_position"]])

    def commanded(self):
        """The joints of the last command."""
        return np.array(self.controller.get_joint_target())

    def matrix(self, joints):
        """The pose of the gripper at these joints, as a 4x4 matrix."""
        return self.controller.forward_kinematics(joints)

    def pose(self, joints):
        return self.controller.pose_at(joints)

    def problem(self, pose):
        """None if the arm may and can go to the pose in the next step, otherwise the reason."""
        if self.controller.can_reach(pose, check_speed=True):
            return None
        return getattr(self.controller, "reject_reason", None) or "The arm cannot reach the next step"

    def command(self, pose, gripper_action="hold"):
        return self.controller.COMMAND(pose, gripper_action)

    def hold(self, gripper_action="hold"):
        """Stay at the last target."""
        return self.command(self.controller.get_target(), gripper_action)

    def gripper_action(self):
        """The last action of the gripper: grasp, release, or hold if there was none."""
        return self.controller.gripper_action


ADAPTERS = {"widowx": WidowXAdapter}


def create_adapter(participant, exp_robot):
    return ADAPTERS[exp_robot["robot_name"]](participant, exp_robot)
