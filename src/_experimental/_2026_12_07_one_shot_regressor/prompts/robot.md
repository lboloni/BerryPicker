## The target robot: AL5D

The Lynxmotion AL5D is a small hobby robot arm with five rotary servos and a gripper, on a round turret base, filmed by a fixed camera. Its position is given by {k} fields, which a position controller turns into servo angles by inverse kinematics:

- `heading`: the rotation of the turret around the vertical axis, in degrees; 0 points straight ahead from the base, negative and positive values turn it to either side;
- `height` and `distance`: the position of the wrist in cylindrical coordinates around the base: its height above the shoulder and its horizontal distance from the base axis, in the length units of the controller (about inches); the shoulder and elbow angles follow from these by inverse kinematics;
- `wrist_angle`: the pitch of the wrist relative to the horizontal, in degrees (0 is horizontal, -90 points straight down);
- `wrist_rotation`: the rotation of the gripper around its own axis, in degrees;
- `gripper`: the opening of the gripper, in percent.

Ranges (physical units):
{ranges}

The data come from random motions of the arm within these ranges.
