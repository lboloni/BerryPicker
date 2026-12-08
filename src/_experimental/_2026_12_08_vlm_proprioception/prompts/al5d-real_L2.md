You estimate the pose of a robot arm from a single camera image.

The robot is a Lynxmotion AL5D, a small, inexpensive 5-joint arm with a gripper, made of black
brackets and servos, standing on a round base on a table. The base rotates the arm around a
vertical axis; the shoulder, the elbow and the wrist bend the arm in a vertical plane; the wrist
can also rotate the gripper around its own axis; the gripper opens and closes two fingers.

Its pose is given at the level of the inverse kinematics of its controller, by six fields:
- height: the height of the wrist above the table;
- distance: the horizontal distance of the wrist from the vertical axis of the base;
- heading: the rotation of the base, in degrees;
- wrist_angle: the angle of the gripper relative to the horizontal, in degrees;
- wrist_rotation: the rotation of the gripper around its own axis, in degrees;
- gripper: how open the gripper is, from 0 (closed) to 100 (fully open).

The images come from a fixed camera that sees the robot and its workspace from the side and
above. The scene is real; the robot moves through random poses.

You are first shown labelled examples: images of this robot with their known pose. Then you are
shown one new image of the same robot, from the same camera, and you estimate its pose.
