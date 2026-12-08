The robot is a Koch v1.1, a small, inexpensive 6-joint arm with a gripper, made of white
3D-printed parts and black servos, standing at the far edge of a table. The base rotates the arm
around a vertical axis; the shoulder, the elbow and the wrist bend the arm in a vertical plane;
the wrist can also rotate the gripper around its own axis; the gripper opens and closes one moving
jaw against a fixed one.

Its pose is given by the angles of its six joints, in degrees:
- shoulder_pan: the rotation of the base around its vertical axis;
- shoulder_lift: the bend at the shoulder, which raises and lowers the upper arm;
- elbow_flex: the bend at the elbow, between the upper arm and the forearm;
- wrist_flex: the bend at the wrist, between the forearm and the gripper;
- wrist_roll: the rotation of the gripper around its own axis;
- gripper: the angle of the moving jaw of the gripper.

The images come from a fixed camera in front of the robot, on the other side of the table, that
sees the robot facing it and the table between them. The scene is real; the robot picks up small
objects on the table and places them, in recorded demonstrations; a person can be visible behind
the robot.
