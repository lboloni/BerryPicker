"""Joint-space positions of the WidowX 250s."""

from robot.joint_position import JointPosition


class WidowXJointPosition(JointPosition):
    """A position of the WidowX 250s, as the joints of a robot_widowx_joints exp/run."""

    ROBOT_NAME = "widowx"
