# Plan: the extended segmented image

**Implements:** `DESIGN-ExtendedSegmentedImage.md`. The approach is K, from the kinematics and the robot model, with the blank canvas as the baseline.
**Code:** `robot_segmentation/extension/`.
**Results:** `RESULTS-ExtendedSegmentedImage.md`, with before/after images, in this directory.
**Where it runs:** Norris; MuJoCo 4.0 renders offscreen (EGL), about 2 ms per 128 × 128 frame.

## The decisions

- **The canvas:** 50 % added on each side; 256 × 256 becomes 512 × 512, with the original frame in the middle (pixels 128–383 on each axis).
- **The input:** the fixed offline masks of `PLAN-ConsistentSegmentation.md` when they exist, otherwise the night's masks. The robot on white.
- **The marking mask:** every extended image comes with `synth_<camera>.npz`, 1 where a pixel was filled in. Nothing inside the original frame is ever changed.
- **The robot models:** MuJoCo Menagerie, cloned to `~/WORK/robot_models/mujoco_menagerie`. It is not in git; it is a public repository.

  | Configuration | Model | Notes |
  |---|---|---|
  | panda | `franka_emika_panda/panda.xml` | |
  | so101-side | `robotstudio_so101/so101.xml` | |
  | koch-laptop | `low_cost_robot_arm/low_cost_robot_arm.xml` | the Koch arm |
  | aloha-high | `trossen_vx300s/vx300s.xml` | the left arm only |
  | ur5 | `universal_robots_ur5e/ur5e.xml` | a UR5e, the same kinematic layout and nearly the same link lengths as the UR5; the difference is a known approximation |
  | g1 | `unitree_g1/g1.xml` | only the bodies of the left arm are rendered |
  | al5d-real, al5d-oct-sim | none in Menagerie | blank canvas only. The overhead AL5D camera rarely cuts the robot (see the contact sheets), so this costs little. |

## The steps

1. **The blank canvas (the baseline)** for all 8 configurations: the segmented frame in the middle of a white 512 × 512 canvas. The marking mask is empty.
2. **The joint mapping** (`extension/robots.py`): from the labels of each pack to the model's joint angles.
   - **Panda, ALOHA (left joints), G1 (left arm):** radians, by name.
   - **Koch:** degrees, converted to radians.
   - **SO-101:** LeRobot's normalized units, mapped linearly onto the model's joint range: arm joints from [−100, 100], the gripper from [0, 100].
   - **UR5:** the labels are the end-effector pose (x, y, z, quaternion). The joints come from damped least-squares inverse kinematics on the model, started from the previous frame's solution so that the branch stays continuous.
   - **Per-joint offsets and signs:** the calibration of the real robots differs from the model, so for SO-101, Koch and ALOHA an offset per joint is fitted together with the camera (step 3). This is limited to ±30°, with a penalty on its size.
3. **The camera fit (K2)**, per configuration, on 40 frames of the `sp_training` episodes. The fixed masks are the targets, downscaled to 128 × 128.
   - **The parameters:** the camera position in spherical coordinates around a look-at point, the look-at point (3), the roll, the vertical field of view, and the joint offsets of step 2.
   - **The objective:** the mean IoU between the rendered silhouette of the robot and the mask.
   - **The search:**
     1. a random search over 4000 cameras looking at the robot from every side (distance 0.5–3 m, field of view 30–90°);
     2. the best 10, refined by Nelder–Mead, with the offsets added for the second half;
     3. the best overall, checked on 40 other frames: the held-out IoU.
   - **The UR5:** the camera is fitted per episode if step 0 of the consistency plan shows that it moves; otherwise once.
4. **The wide rendering (K4).** The fitted camera, with the field of view widened so that the original frame is the middle half: `fovy_wide = 2·atan(2·tan(fovy/2))`. Rendered at 512 × 512: the silhouette and the colors.
5. **The appearance (a simple K5):** a flat color per geom, baked from the dataset.
   1. Render the geom IDs at 256 × 256 on the `sp_training` frames.
   2. For each geom, average the original pixels that fall on it inside the mask.
   3. Set that color in the model (`geom_rgba`) before the wide rendering.

   This is the cheap version of the texture baking of the design. Full textures are out of scope.
6. **The composite.** The extended image:
   - **inside the original frame:** the segmented frame, unchanged;
   - **outside it:** the rendered robot pixels, with the 2-pixel seam at the frame border blended;
   - **elsewhere:** white.

   The marking mask is the rendered robot outside the frame.
7. **The test frames, without labels (K3; rule 3 of the design).** For the frames of the `vp_testing` episodes:
   1. Start from the previous frame's estimate, or from the mean pose of the training frames for the first frame.
   2. Fit the joint angles to the visible mask, with the camera fixed. The objective is the IoU inside the frame, with the joint limits and a penalty on the change from the previous frame.
   3. Render the wide silhouette from that estimate.

   Measured: the IoU of the margin estimated this way against the margin rendered from the true labels. It is done on 2 test episodes per robot, as an illustration of the rule. Making the test pipeline complete is the next step.
8. **The measures:**
   - per configuration: the training and held-out IoU of the camera fit;
   - the share of frames in which the robot reaches the frame border, so the extension adds something;
   - the mean area added in the margin;
   - for K3: the margin IoU between estimated and labelled poses.
9. **The results document:** `RESULTS-ExtendedSegmentedImage.md`:
   - the fit table;
   - for each robot, one image of 6 frames: the segmented frame (before), the blank 512 canvas, the extended image, and the marking mask; frames are chosen where the robot reaches the border, so the filling is visible;
   - the overlay of the fitted silhouette on the original frame, so the reader can judge the fit;
   - for K3, one row with the margin from the estimate next to the one from the labels.

## What is not done here

- **R** (retrieval), **M** (the second camera), **G** (generative outpainting) and **L** (the learned completion) of the design.
- **Full textures** (only flat colors per geom).
- **The AL5D:** it has no model in Menagerie. A model built from `al5d_ee_pose.py` is possible later.
- **No flows are rerun** with the extended images.

## Acceptance

The plan is done when, for each configuration with a model:
- the held-out IoU of the camera fit is at least 0.6, or the failure is shown and explained in the results;
- the extended images show the cut-off links where the original frame cuts them;
- the marking mask is written with every image;
- the K3 illustration is done for at least one robot.
