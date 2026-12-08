The robot is a Franka Emika Panda, an industrial-research arm about one meter tall, with seven
joints and a two-finger hand, white with black joint covers, standing on a base on the floor.
The first joint rotates the whole arm around the vertical axis of the base; the others bend or
rotate the arm, so that the same hand position can be reached with different arm shapes.

Its pose is given by the angles of its seven joints, in radians (the hand is not part of the pose):
- panda_joint1: the rotation of the whole arm around the vertical axis of the base;
- panda_joint2: the bend at the shoulder, which tilts the upper arm forward and back;
- panda_joint3: the rotation of the upper arm around its own axis;
- panda_joint4: the bend at the elbow, between the upper arm and the forearm;
- panda_joint5: the rotation of the forearm around its own axis;
- panda_joint6: the bend at the wrist, between the forearm and the hand;
- panda_joint7: the rotation of the hand around its own axis.

The images come from a fixed camera that sees the whole robot from the side, in a kitchen. The
scene is real; the robot moves through freely chosen poses.
