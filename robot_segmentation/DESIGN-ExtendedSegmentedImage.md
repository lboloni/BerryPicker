# Design: the extended segmented image

**Status:** a proposal. Nothing here is implemented.

**The goal.** Take a segmented frame of the night run: the robot on a white background, 256 × 256. Place it in the middle of a canvas that is 50 % larger in every direction, so 50 % of the width is added on the left and on the right, and 50 % of the height at the top and at the bottom. The canvas is 512 × 512, twice the size on each axis. Then fill in the parts of the robot that the original frame cut off at its edges.

The result shows the whole robot, as if the camera had a wider field of view. Two examples: the SO-101 whose upper arm leaves the top of the frame, and the UR5 and ALOHA arms that enter from an edge with their bases outside.

If "50 % larger" is meant as 1.5 × in total (25 % on each side, 384 × 384), only the margin parameter changes. Nothing else in this design depends on it.

**Why.** Different robots and cameras cut off different parts of the arm. A visual proprioception encoder (and a transfer between robots) then has to learn from partial views that differ from dataset to dataset. A complete robot on a common canvas removes that difference. It is also the format needed to compare robots by their full silhouette.

## The rules for every technique

1. **The original pixels are kept exactly.** The middle 256 × 256 of the extended image is the segmented frame of the night, unchanged. Only the margin, and nothing inside the original frame, is synthesized.
2. **Every synthesized pixel is marked.** A second mask records which pixels were filled in, so that an experiment can use the extended image, the original one, or the extended image with the filled-in pixels hidden.
3. **No ground truth at test time.** The labels (the joint angles) may not be used to fill in a target frame: the target's labels are what the encoder must predict. If the rendering used the true joint angles, the margin would contain the answer, and the encoder could read the angles off the rendered links. Two uses are allowed:
   - **Training (source) frames** may use their labels.
   - **Test (target) frames** must use joint angles *estimated from the visible part of the image* (technique K3), or an image-only method (technique G).

   An experiment that uses the true angles at test time is only an upper bound, and must be reported as one.
4. **Consistency carries over.** What counts as the robot follows `DESIGN-ConsistentSegmentation.md`. A base that is in the frame keeps its consensus shape. A base outside the frame is drawn the same way in every frame.

## What the dataset can and cannot give

With a fixed camera, the region outside the frame is never observed by that camera, in any frame. Searching the same camera's other frames cannot fill the margin. The information has to come from one of three places:
- **The robot model:** the kinematics, the link geometry and the meshes.
- **Other cameras of the same robot**, which see the parts that leave this frame:
  - SO-101: `up`
  - Koch: `phone`
  - ALOHA: `low` and the wrist cameras of the original dataset
  - AL5D: `dev3`
- **Other frames in which the same link is inside the frame,** in another pose. A link that leaves the top of the frame in one pose is fully visible in another. Its appearance can be copied from there, and its position comes from the kinematics.

The techniques below combine these.

## The techniques

### K. From the kinematics and the robot model (the main approach)

- **K1. The model of each robot:** URDF or MJCF with meshes.

  | Robot | Model |
  |---|---|
  | AL5D | The simulation model of October 2025 (and `al5d_ee_pose.py` for the kinematics) |
  | SO-101 | TheRobotStudio MJCF (`src/robot/so101/DESIGN-LeRobot-SO101.md`) |
  | Koch v1.1 | The open Koch URDF |
  | ViperX 300 | The Interbotix URDF |
  | Panda | `franka_description` |
  | G1 | The Unitree MJCF/URDF |
  | UR5 | `ur_description` |

- **K2. The camera.** The pose and the focal length of each camera, per episode if the camera moves:
  - **Fitting:** render the model's silhouette at the joint angles of many training frames, and choose the camera that best matches the consolidated masks (maximum IoU). Use differentiable silhouette rendering (PyTorch3D or nvdiffrast), started from a rough PnP on a few clicked keypoints.
  - **Panda:** DREAM gives the intrinsics and the keypoint projections, so the fit is nearly free.
  - **The two simulators** (AL5D October and G1) know their camera exactly.
- **K3. The joint angles:**
  - **Training frames:** the labels.
  - **Test frames:** estimated from the visible part. Fit the model's silhouette to the visible mask, inside the frame, starting from the previous frame's estimate (the frames of an episode are continuous). The links outside the frame have only weak constraints, so the fit also uses:
    - **the joint limits;**
    - **the continuity of the chain:** a link that crosses the frame edge enters at a known point and direction. The next joint lies on that line, one link length away.
    - **the fixed base:** with a fixed camera, the base is at the same place in every frame, outside the frame or not. Its position is fitted once, from all the training frames.
  - **UR5:** the labels are the end-effector pose, not joint angles. Get the joints by the analytic inverse kinematics of the UR5, choosing among its 8 solutions the one closest to the previous frame. If the raw RLDS episodes hold the joint states, import those instead.
- **K4. The silhouette on the extended canvas.** Render with the same camera pose and focal length, on a sensor twice as large: the principal point moves by 128 pixels on each axis. This gives the full silhouette, including the cut-off links.
- **K5. The appearance of the filled-in links.** The rendered meshes are not photo-real. Take the texture from the dataset itself:
  - Project the original pixels of many training frames onto the mesh of each link, at their poses, and average them. This bakes a texture per link from every frame where that link was visible.
  - Render the extended frame with that texture.
  - A link that was never visible in this camera gets its texture from another camera of the robot, if it has one, or else a flat color from the visible links.

### R. Retrieval from other frames of the dataset

For a serial arm, the image of link *k* depends only on joints 1 to *k* and the camera. The steps:
1. For a frame where link *k* leaves the frame, search the dataset for frames whose joints 1 to *k* are close enough to put that link elsewhere in the image, fully inside the frame.
2. Take the link's pixels from there.
3. Warp them to the position the kinematics (K2, K3) predicts on the extended canvas.
4. Blend the seam at the frame edge.

This copies real appearance (lighting, cables, wear) instead of a baked texture. It is a cheaper alternative to K5 for robots without a good mesh. Its quality depends on how well the dataset covers the joint space, which the contact sheets and ranges (B2) show.

### M. Other cameras of the same robot

When another camera of the robot sees the parts that leave this frame:
- **SO-101:** `up` for `side`.
- **Koch:** `phone` for `laptop`.
- **ALOHA:** `low` for `high`.
- **AL5D:** `dev3` for `dev2`.

Use the other camera's segmented frame at the same time step: lift it to 3D on the model (K2 for both cameras) and reproject it into the extended canvas. This is the only source of *observed* pixels for the margin. It is limited to the robots with two cameras.

### G. Generative outpainting, conditioned on the kinematics

An image-generation (diffusion) model fills in the margin:
- **The conditions:** the rendered silhouette and depth of K4, which give the shape, and the original 256 × 256 crop, which is kept.
- **The appearance:** a light per-robot fine-tuning (a LoRA) on that robot's own segmented frames.
- **The background:** white, which makes the task easier than general outpainting.

Use it when K5 and R leave artifacts. It is the most realistic option and the hardest to keep consistent across frames. Use a fixed seed and the previous frame's output as a starting point, and check the consistency measure of `DESIGN-ConsistentSegmentation.md` on the margins.

An image-only variant, without K4's conditions, needs no joint angles. It is allowed on test frames without K3, but the arm it invents need not match the real one.

### L. A learned completion network

A network (for example a U-Net) learns to complete a truncated robot image. It is trained by self-supervision on the dataset itself:
1. Take segmented frames in which the robot is fully inside the frame, or the wide renders of the simulators.
2. Cut them artificially, so that the robot is truncated the way a narrower camera would see it.
3. Train the network to restore the full image.

Feed it the K4 silhouette of the estimated pose (not the labels; rule 3). At test time it runs in real time, like the segmentation students, so it could be part of the real-time pipeline of the targets.

## Robot by robot

| Robot | What the frame cuts off | Model, camera | Other camera | Proposed |
|---|---|---|---|---|
| AL5D real (dev2) | rarely anything: overhead camera, base in view; the gripper at the edge in some poses | October simulation model; camera fitted (K2) | dev3 | K, with M for the gripper |
| AL5D October sim (dev039) | nothing: the robot is small in the frame | simulator, camera known | devR039 (real) | Re-render with a wider camera: exact. Also the **test bed** for every other technique: crop the wide renders, complete them, compare. |
| SO-101 (side) | the upper arm and the gripper at the top edge in the raised poses | TheRobotStudio MJCF; camera fitted | up | K + M; R for the texture |
| Koch v1.1 (laptop) | the upper links at the top edge | Koch URDF; camera fitted | phone | K + M |
| ViperX 300, ALOHA (high) | the bases and shoulders of both arms, outside the left and right edges | Interbotix URDF; camera fitted; the base fixed and fitted once (K3) | low, wrist cameras | K, M for the shoulders; render the left arm only (the consistency rule) |
| Panda (dev000) | the hand at the frame edge in some poses; the pedestal at the bottom | `franka_description`; DREAM camera | none | K (the easiest real robot: known camera) |
| G1 left arm (dev000) | the shoulder, at the torso | simulator, camera known | none | Re-render the arm with a wider camera: exact, as for the AL5D simulation |
| UR5 (image) | the base and the shoulder, outside the top edge | `ur_description`; camera fitted per episode; joints by inverse kinematics (K3) | none | K with K3, G for the appearance of the shoulder |

## How to check it

1. **Simulators first.** On the AL5D October simulation and the G1, render the wide image (the truth) and cut it to the original frame. Complete the cut frame with K, R, G and L, and compare: the IoU of the silhouette in the margin, and the pixel error of the appearance.
2. **Real robots with two cameras.** Use the other camera's view of the cut-off links (M) as a partial check of K: the reprojected observed pixels against the rendered ones.
3. **Consistency.** Run the flicker measure of `DESIGN-ConsistentSegmentation.md` on the extended frames, margins included. A base outside the frame must be drawn the same way in every frame.
4. **Downstream.** Rerun the self visual proprioception and the transfers of the night (`Flow_SelfVisualProprioception.ipynb`) with the extended frames as a new variant: `-ext` configurations, in the way `-seg` and `-segrt` were added. Run them in two versions:
   - with the margins as filled in;
   - with the margins blank, so that only the larger canvas changes.

   Separate the effect of the larger canvas from the effect of the filled-in links. Report any run that used the true joint angles on the targets as an upper bound (rule 3).

## The order of work

1. **The canvas and the marking mask, with blank margins.** A cheap baseline that already shows the effect of the position change.
2. **The two simulators,** re-rendered wide. These are the ground truth for the rest.
3. **The camera fit (K2)** for the Panda (known camera), then the SO-101, Koch, ALOHA and UR5.
4. **K4 and K5:** the silhouette and the baked texture. Then M for the robots with a second camera.
5. **K3 on the test frames,** checked first on the simulators, so that the targets never see their labels.
6. **R, G and L** as improvements of the appearance, measured on the simulators.
