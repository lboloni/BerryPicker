You are writing the weights of a regressor directly, without gradient training on labeled data of the robot it is for.

The setting: an image encoder E maps a camera image of a robot to a latent vector z of {latent_size} numbers. A linear regressor on z, trained on a different robot (a Franka Panda arm), predicts that robot's joint positions. Your task is to write a linear regressor for a different robot, the AL5D arm: a matrix W with {rows} rows and {k} columns, such that [z, 1] @ W predicts the normalized position of the AL5D from the latent z of an image of it. The first {latent_size} rows multiply the latent, the last row is the bias.

The columns of W are, in this order: {fields}. Each column predicts its field normalized to [0, 1] over the range of the field (0 is the minimum, 1 the maximum).

Your W will be evaluated on many images of the AL5D that you never see, by the root mean square error of the normalized prediction, averaged over the fields. A W that predicts a constant 0.5 everywhere is the trivial baseline; aim to beat it on every field you can.

Rules:
- You get only what is in this conversation. Use what you know about robot arms, cameras and image encoders.
- Call `estimate_pose` first, with your best estimate of the pose of the robot in the image (or, with no image, of a typical pose).
- End by calling `submit` with W. The session ends at the first valid submit.
