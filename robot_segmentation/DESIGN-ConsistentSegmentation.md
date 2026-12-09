# Design: consistent robot segmentation

**Status:** a proposal. Nothing here is implemented. It reviews the segmentations of the night run on Norris (2026-12-08, `README.md` and the robot folders) against one principle, then proposes how to meet it for each robot.

**The principle.** The segmentation must be consistent. A part of the scene is either always in the mask or never in it: if one frame includes the robot's base, every frame must. The same holds for mounts, cables, a second arm, held objects and furniture. Each robot gets one rule for what "the robot" is, and every frame follows it.

**Why it matters.** An encoder trained on segmented frames sees every change in the mask. If the base or the coffee machine comes and goes from frame to frame, the encoder sees changes that have nothing to do with the joint angles. This is a likely cause of the poor results of segmentation on some robots in the segmentation study (B4): with segmentation, the error went up on the SO-101 (0.24 vs 0.20 original) and the G1 (0.125 vs 0.066).

## How consistency was measured

The sheets show 6 frames per robot. A number over many frames backs them up, measured on the masks of the night (`masks_<camera>_<kind>.npz` of the segmented packs, the first 10 demonstrations of each):
- **Static pixels:** pixels where the original video barely changes over the demonstration (temporal std of the gray value < 6 out of 255). These are the base, the mounts and the scenery. The moving arm is excluded by definition.
- **Flicker:** among the static pixels the mask includes in at least 2 % of the frames, the share included in between 10 % and 90 % of the frames. A consistent segmentation scores 0: each static pixel is in almost every frame or almost none.
- **Area jump:** the median change, from one frame to the next, of the static area in the mask, relative to its mean. 0 is consistent.

| Configuration | Segmenter | Flicker | Area jump | Verdict |
|---|---|---|---|---|
| al5d-real | YOLO26 of the AL5D (offline = real time) | 0.00 | 0.000 | consistent (measured on 2 demos only, see below) |
| al5d-oct-sim | YOLO26 of the AL5D | 0.03 | 0.005 | consistent |
| so101-side | SAM 3.1, offline | **0.78** | 0.068 | inconsistent |
| so101-side | own YOLO26, real time | 0.29 | 0.023 | partly |
| koch-laptop | SAM 3.1, offline | **0.60** | 0.034 | inconsistent |
| koch-laptop | own YOLO26, real time | 0.11 | 0.008 | mostly consistent |
| aloha-high | SAM 3.1, offline | **0.52** | **0.174** | inconsistent, the worst |
| panda | SAM 3.1, offline | 0.12 | 0.004 | mostly consistent |
| panda | own YOLO26, real time | 0.12 | 0.004 | mostly consistent |
| g1 | SAM 3.1, offline | 0.38 | 0.035 | inconsistent |
| ur5 | SAM 3.1, offline | 0.31 | 0.018 | inconsistent |
| ur5 | own YOLO26, real time | 0.27 | 0.017 | inconsistent |

Two patterns stand out:
- **SAM 3.1 is the least consistent.** The pipeline runs it on each frame independently, with one prompt ("robot arm"). Each frame is a new decision about what counts as the robot.
- **The students are more consistent than their teacher.** On the Koch, flicker drops from 0.60 (SAM 3.1) to 0.11 (its student). A network trained on many frames learns the average decision. Consistency can therefore be fixed in the labels and carried into the real-time segmenter by training.

**Limits of the measure.** The threshold and the 10 demonstrations are a first choice. On the real AL5D the camera noise leaves few static pixels, so only 2 demonstrations could be measured; the sheet shows the base included in every frame. The measure only sees static parts. A moving part that is dropped in some frames, such as a fingertip, needs the per-part checks of the techniques below.

## The review, robot by robot

Each robot gets the problems the sheets and the numbers show, the rule it should follow, and the techniques to enforce that rule. The general techniques (T1–T7) are described after the robots.

### AL5D (real, March 2025; camera dev2): consistent

- **What the sheet shows.** The base and the circuit board next to it, with its blue LED, are in every frame. The arm is complete. Offline and real time are the same YOLO26 student, so the two variants are identical.
- **Problem.** The masks are consistent, but they include the circuit board. That is consistent clutter, not robot. It carries no information about the pose, but the encoder still sees it.
- **Rule:** the base, the links and the gripper; not the circuit board or the cables to it.
- **Techniques:**
  - Remove the board with a fixed exclusion mask (T2). The camera is fixed, and the AL5D pipeline already has a `pcb_mask.npz` for the board (`segmentation_models/al5d_dev2/models/sam3_direct_dev2/`).
  - Keep the consensus base (T1) as a guarantee.

### AL5D (simulation, October 2025; camera dev039): consistent

- **What the sheet shows.** The base and the arm are in every frame, on the uniform gray background of the simulator.
- **Problem.** None worth fixing, but a learned segmenter is a detour in a simulator.
- **Rule:** the whole robot, base included.
- **Technique:** take the mask from the simulator's segmentation buffer (T5, exact). It is free and exactly consistent, and it is a ground truth for testing the other techniques.

### SO-101 (camera side): inconsistent (flicker 0.78 offline, 0.29 real time)

- **What the sheet shows:**
  - In episode 5, frame 2, SAM 3.1 drops the whole base and lower arm and keeps only the upper arm and gripper. The real-time student keeps the base in that frame.
  - In episode 4, frame 16, SAM 3.1 drops the white finger of the gripper. The student keeps it.
  - The red Lego brick is in the mask whenever it is in the gripper (episodes 1 and 2), and out of it otherwise.
- **Rule:** the base, the links and the gripper with both fingers; never the brick, held or not.
- **Techniques:**
  - **T1 (consensus base).** The camera is fixed within each episode, so the base occupies the same pixels in every frame. Fix it once per episode and OR it into every frame. This removes the base dropout.
  - **T3 (video propagation).** Run SAM 3.1 as a tracker over each episode, from one prompted frame, rather than per frame. The tracker's memory keeps the gripper fingers from frame to frame.
  - **T4 (negative prompts).** Prompt "red lego brick" and subtract its mask.
  - **T6.** Retrain the student on the consolidated labels.

### Koch v1.1 (camera laptop): inconsistent (flicker 0.60 offline, 0.11 real time)

- **What the sheet shows:**
  - A second arm at the right edge of the frame is in some frames and not in others. This is the leader arm or another follower.
  - In episode 8 a reddish object at the left edge is in the mask.
  - Both segmenters keep the yellow Lego brick when the gripper holds it.
  - The base of the robot is behind its own links and comes and goes with the pose.
- **Rule:** the follower arm only: its base, links and gripper. Not the second arm, the bricks or the objects at the edges.
- **Techniques:**
  - **T2 (exclusion region).** The camera is fixed, so the second arm lives in a fixed band at the right edge.
  - **T4 (instance selection).** Keep only the connected component that touches the follower's base seed point.
  - **Negative prompt.** "lego brick", subtracted (T4).
  - **T1.** For the visible base.
  - **T6.** Retrain the student. It is already more consistent than its teacher, and will improve further with clean labels.

### ViperX 300 of the static ALOHA (camera high): inconsistent, the worst (flicker 0.52, area jump 0.17)

- **What the sheet shows:**
  - The coffee machine is in the mask in episodes 0, 8 and 10, and not in 2, 4 and 6.
  - Both arms are in the mask, although only the left arm is regressed (the labels hold both arms, but the night used the left one).
  - The bases of both arms are outside the frame, so each arm enters from an edge.
- **Rule:** the left arm only, from the frame edge where it enters to the gripper. Not the coffee machine, the right arm or the cup. If both arms are kept, keep both in every frame, but the left one alone matches the labels.
- **Techniques:**
  - **T2 (static scene subtraction).** The coffee machine is static scenery, so drop it with a fixed exclusion mask.
  - **T3 with two tracked instances.** Prompt each arm once and follow it through the episode, then keep the left one. Its identity comes from the side of the frame it enters from.
  - **T6.** The night trained no student for the ALOHA. It was a source only. If it ever becomes a target, train the student on the consolidated labels.

### Franka Panda (DREAM; camera dev000): mostly consistent (flicker 0.12)

- **What the sheet shows:**
  - The pedestal, the links and the hand are in every frame.
  - In episode 4 the fingers break into fragments in the SAM 3.1 mask. The student keeps them whole.
- **Rule:** the whole robot, pedestal included, both fingers.
- **Techniques:**
  - **T5 (kinematic rendering).** The DREAM data comes with the camera intrinsics and the image positions of the robot's keypoints. With the joint angles and the Franka model (`franka_description`), the mask can be rendered: exact and consistent.
  - Short of that, T1 for the pedestal and T3 for the fingers.

### Unitree G1, left arm (camera dev000): inconsistent (flicker 0.38)

- **What the sheet shows.** The torso and head are in the mask in one frame (2025_10_24__20_17_15) and absent in the other five. The arm itself is complete.
- **Rule:** the left arm, from the shoulder to the hand. Never the torso or the head.
- **Techniques:**
  - **T5 (simulator mask).** The images are rendered by a simulator. Rendering the left-arm links only gives an exact mask.
  - **T2.** With the images alone: a fixed exclusion mask for the torso, which stays in place relative to the camera.

### UR5 (berkeley_autolab_ur5; camera image): inconsistent (flicker 0.31 offline, 0.27 real time)

- **What the sheet shows:**
  - The upright at the right edge is in the mask in episodes 20 and 60. It is partly in it in episode 0 of the real-time mask, and absent elsewhere.
  - **Correction (found during the implementation, `RESULTS-ConsistentSegmentation.md`):** this upright is not a metal pole. It is the UR5's own upper-arm link (it carries the UR logo, and its pixels change from frame to frame). The blue disc is a joint cap. The first version of this review called it a pole to exclude; that was wrong. Dropping it is the error, not including it.
  - The arm enters from the top edge. Its base is outside the frame.
  - The student copies its teacher's inconsistency (0.27): the labels must be fixed first.
- **Rule:** the whole arm, the upright link included, from the edge to the gripper. Never the table or the objects.
- **Techniques:**
  - **T1 per episode, with the static parts included.** The camera of this dataset may shift between episodes, so the static consensus is computed per episode; the static link is put in every frame.
  - **T4:** keep every large component, not only the largest, so that the link is not dropped when the mask splits.
  - **T3** for the gripper.
  - **T6.**

## The techniques

**T1. The consensus of the static parts.** For each fixed camera (each episode, if the camera moves between episodes):
1. Find the static pixels, where the original video barely changes.
2. Give each static pixel one label for all frames: the majority vote of the per-frame masks.
3. Overwrite the per-frame masks on the static pixels with that label.

The static part of the mask is then the same in every frame, by construction. The moving parts keep their per-frame decision. This needs no model and works for every robot. The base is decided once.

**T2. Fixed inclusion and exclusion regions.** Draw, once per camera:
- a polygon of what is never the robot: the second arm's band, the coffee machine, the circuit board, the torso;
- optionally, the base, which is always the robot.

Apply them to every frame. Each is a single drawing per camera. The AL5D already has one (`pcb_mask.npz`).

**T3. Video propagation instead of per-frame segmentation.** Prompt SAM 3.1 once per episode, then track. Run its video mode or SAM 2's memory, with points on the base and the gripper and a box around the arm. The tracker carries its decision from frame to frame and keeps thin parts such as fingers. Restart it at episode boundaries.

**T4. Instance selection and negative prompts:**
- Keep only the connected component(s) that touch a seed point on the robot's base, or that reach the frame edge where the arm enters.
- Segment the known distractors with their own prompts and subtract them: "lego brick", "coffee machine", "metal pole", "robot arm" at the second arm's position.

**T5. Masks from the robot model.** When the joint angles, a model of the robot and the camera are known, render the mask. It is exact and consistent by construction:
- **AL5D (simulation), G1:** take the simulator's segmentation buffer.
- **Panda:** DREAM's camera.
- **SO-101, Koch, ViperX 300, UR5:** the public models: the TheRobotStudio MJCF, the Koch URDF, the Interbotix URDF and `ur_description`. The camera pose is fitted to the SAM 3.1 masks over many frames; see `DESIGN-ExtendedSegmentedImage.md`, which needs the same fit.

The rendered mask can be the label itself, or the prompt (box and points) of SAM 3.1, to keep the real edges.

**T6. Retrain the students on the consolidated labels.** The real-time segmenter learns the rule from the labels. The Koch shows that a student already averages away part of the flicker. With labels that follow the rule, it learns the rule.

**T7. The consistency check as an acceptance test.** Compute the flicker and the area jump of every new segmentation, and require them to be low. Suggested limits: flicker below 0.05 and area jump below 0.01, to be set after a first run of T1–T6. Report them with the IoU. Add a per-part check for thin moving parts, such as the gripper fingers.

## The order of work

1. **T1 and T2 for every robot.** They are cheap and remove most of the flicker: the base, the second arm, the coffee machine, the circuit board, the UR5's upper-arm link (to be included), the torso. Recompute the flicker (T7).
2. **T4** for the held objects: the Lego of the SO-101 and the Koch.
3. **T6:** retrain the real-time students; rebuild the segmented packs (`build_segmented_packs.py`).
4. **T3 and T5** where step 1 leaves thin parts flickering. Start with T5 for the two simulators (AL5D October, G1) and the Panda, where the camera is known.
5. Rerun the segmentation study (B4) and the segmented variants of the transfers. Compare to the night run.
