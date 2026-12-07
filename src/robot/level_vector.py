"""A position given as a vector of named components, for one representation
level of a robot (see the ProprioTransfer plan
src/_experimental/_2026_12_07_proprio_transfer/PLAN-SelfVisualProprioception.md).

A level (the servo pulses, the joint angles, the IK parameters or the
end-effector pose of a robot) is described entirely by its exp/run (family
robot_levels): action_key names the recorded key, JOINTS the components in
order, POS_MIN/POS_MAX the normalization, and UNITS the physical unit of each
component.
"""

from robot.joint_position import JointPosition


class LevelVector(JointPosition):
    """A representation level of a robot, as the components of a robot_levels exp/run."""

    ROBOT_NAME = "level_vector"
