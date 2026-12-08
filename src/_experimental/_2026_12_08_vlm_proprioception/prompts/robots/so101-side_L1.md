The robot is a SO-101, a small, inexpensive 6-joint arm with a gripper, made of black 3D-printed
parts and servos, mounted at the edge of a table. The base rotates the arm around a vertical axis;
the shoulder, the elbow and the wrist bend the arm in a vertical plane; the wrist can also rotate
the gripper around its own axis; the gripper opens and closes one moving jaw against a fixed one.

Its pose is given by the positions of its six joints, in the normalized units of the LeRobot
software: each arm joint from -100 to 100 over its calibrated range, the gripper from 0 to 100.
- shoulder_pan: the rotation of the base around its vertical axis;
- shoulder_lift: the bend at the shoulder, which raises and lowers the upper arm;
- elbow_flex: the bend at the elbow, between the upper arm and the forearm;
- wrist_flex: the bend at the wrist, between the forearm and the gripper;
- wrist_roll: the rotation of the gripper around its own axis;
- gripper: the opening of the gripper.

The images come from a fixed camera that sees the robot from the side, low and close; the top of
the arm can be outside the image. The scene is real; the robot picks up small objects on the
table and places them, in recorded demonstrations.
