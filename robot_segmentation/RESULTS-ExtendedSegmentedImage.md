# Results: the extended segmented image

**Plan:** `PLAN-ExtendedSegmentedImage.md` (approach K: the robot's kinematics and model, with the blank canvas as the baseline). **Design:** `DESIGN-ExtendedSegmentedImage.md`.
**Code:** `extension/`. **Run:** Norris, 2026-12-08, MuJoCo 4.0 offscreen (EGL), GPUs 0–1.

## In short

- **The extended image works where the model fits the camera.** The Panda (held-out IoU 0.88) and the G1 (0.71) fit well. The SO-101 (0.54) is rough but usable, and its upper arm is filled in above the frame. The ALOHA (0.43) and the Koch (0.37) were refitted after the joint-mapping fixes of `extension/MAPPING-Fixes.md` (v1: 0.35 and 0.27). The Koch's model now follows the arm; both are still below 0.6.
- **Where the robot rarely leaves the frame, little is filled in.** Panda 4 % of the frames, G1 0 %. On the UR5 (100 %), the AL5D (92 %), the ALOHA (100 %) and the SO-101 (78 %), the extension adds the most.
- **The UR5 and the AL5D have only the blank canvas.** The AL5D has no model in Menagerie. The UR5e model is in place, but its camera fit needs the joints from inverse kinematics (the dataset gives the gripper pose only), and that step was not built.
- **The no-labels path (K3, rule 3)** was shown on the SO-101 and the Panda. It works as a proof that the pipeline runs without labels. It is not yet accurate: margin IoU 0.26 against the margin rendered from the true labels on the SO-101.
- **Nothing inside the original frame is changed.** Every extended image has its marking mask (`synth_<camera>.npz`, True where a pixel was filled in).

The acceptance of the plan: the held-out IoU of at least 0.6 is met by the Panda and the G1. The SO-101, ALOHA and Koch fail, with the causes below (the Koch and ALOHA after their fixes). The marking mask is written with every image, and K3 is done for two robots.

## The camera fit

The robot model rendered with the fitted camera against the fixed offline masks, at 96 × 96: 2000 random cameras, the best 4 refined by Nelder–Mead, the best checked on other frames (held-out).

| Configuration | Model (MuJoCo Menagerie) | Train IoU | Held-out IoU | Joint offsets fitted | Frames reaching the border |
|---|---|---|---|---|---|
| panda | `franka_emika_panda` | 0.88 | **0.88** | no | 0.04 |
| g1 | `unitree_g1` (left arm) | 0.73 | **0.71** | no | 0.00 |
| so101-side | `robotstudio_so101` | 0.64 | 0.54 | yes | 0.78 |
| aloha-high | `trossen_vx300s` | 0.43 (v1 0.35) | 0.43 (v1 0.35) | no | 1.00 |
| koch-laptop | `low_cost_robot_arm` | 0.58 (v1 0.34) | 0.37 (v1 0.27) | no (v1 yes) | 0.37 |
| ur5 | (`universal_robots_ur5e`, not fitted) | – | – | – | 1.00 |
| al5d-real | none | – | – | – | 0.92 |
| al5d-oct-sim | none | – | – | – | 0.00 |

On the test episodes written (2 per robot): the SO-101 is filled in 75 % of the frames, about 3,100 pixels each (1.2 % of the 512 × 512 canvas); the ALOHA in every frame, about 7,300 pixels (2.8 %); the Koch, after its fix, in 14 % of the frames and only about 40 pixels (v1 filled a wrong bar of about 5,800 pixels into every frame). The Panda and G1 test episodes never reach the border, so nothing is filled in.

**Why the fits fail, and what was fixed** (`extension/MAPPING-Fixes.md`):
- **The Koch (fixed in part):** three joints (pan, elbow, wrist flex) had the wrong sign, and v1's free joint offsets (up to 77°) absorbed the error. The aspect was also fitted wrong (16:9; the camera records 4:3). With the signs found by a hypothesis search, no offsets and 4:3, the model follows the arm (train 0.58). The held-out IoU stays at 0.37, which suggests that the camera moved between the training and the test episodes; a per-episode camera fit is next.
- **The ALOHA (fixed in part):** the joint mapping was verified as right (the start pose and the arm side both check out). The fitted aspect was wrong (1.0; the camera records 4:3). Fixed, the held-out IoU rises to 0.43. The rest is the view: only the wrist and the gripper are in the frame, and they fit many cameras. A second camera (approach M of the design) would constrain it.
- **The SO-101 (not yet fixed):** the LeRobot normalized units, mapped linearly onto the joint range, only approximate the calibration, and the fit bends the model to the outline (offsets up to 1.8 rad). The same search (`mapping_search.py`) and the recorded aspect should be tried next.

## Robot by robot

Every figure has 6 test frames, chosen where the robot reaches the border, with five rows:
1. **segmented:** the frame as the night run segmented it (before);
2. **blank canvas:** the frame in the middle of the white 512 × 512 canvas (the baseline), the frame border outlined;
3. **extended:** the canvas with the rendered robot filled in outside the frame (after);
4. **filled in:** the marking mask, orange where pixels were filled in, gray for the original mask;
5. **fitted model on the frame:** the fitted silhouette (magenta) on the original frame, to judge the fit.

### Franka Panda (DREAM)

![Panda extended](extension/figures/panda_extended.jpg)

- The fit follows the arm closely in every frame (row 5).
- Only 4 % of the frames reach the border, so only 3 such frames exist. In the middle one, the gripper is cut by the top edge and the extension completes it above the frame.

### Unitree G1, left arm

![G1 extended](extension/figures/g1_extended.jpg)

- A good fit (0.71), but the arm never leaves the frame, so the extended image equals the blank canvas. The figure shows the fit only.

### SO-101 (camera side)

![SO-101 extended](extension/figures/so101-side_extended.jpg)

- **The upper arm, cut by the top edge, is filled in above the frame** in every column, and it joins the visible arm at the right place.
- **Its shape is rough:** in the first three columns the filled-in part is wider than the real link, a result of the bent model (row 5 shows the outline being followed, not the links).
- Small wrong pieces appear at the right edge (columns 4–5): the model's gripper is placed outside the frame where the real one is inside.

### ViperX 300 of the static ALOHA (camera high, left arm)

![ALOHA extended](extension/figures/aloha-high_extended.jpg)

- After the aspect fix (v2). The v1 figure is `extension/figures/v1/aloha-high_extended.jpg`.
- **The arm is filled in from the left edge**, in the direction it enters, in every column.
- **The fit is better but not good** (row 5: the outline sits on the gripper in most columns, not in column 3). The filled-in forearm is in the right direction; its thickness and its joint with the visible wrist are approximate.

### Koch v1.1 (camera laptop)

![Koch extended](extension/figures/koch-laptop_extended.jpg)

- After the sign fix (v2). The v1 figure is `extension/figures/v1/koch-laptop_extended.jpg`: it filled in a bar above the frame that does not exist.
- **The fitted model now follows the arm** in every column (row 5).
- The arm is rarely cut by the frame in these frames, so only small pieces are filled in, at the top of the elbow (columns 1 and 6). This is the right result: v1's large filling was wrong.

### UR5 (berkeley_autolab_ur5) and AL5D (real)

![UR5 extended](extension/figures/ur5_extended.jpg)

![AL5D extended](extension/figures/al5d-real_extended.jpg)

- **The blank canvas only.** On the UR5 the robot is cut in every frame (the upper-arm link at the right edge, the forearm at the top), so this is where the extension would add the most.
- **The next step for the UR5:** inverse kinematics from the gripper pose to the joints (step 2 of the plan, not built), then the same camera fit.
- **The next step for the AL5D:** a model built from `al5d_ee_pose.py`.

## Without labels at test time (K3, rule 3)

On the test frames, the joints are estimated from the visible mask alone (the camera fixed, starting from the previous frame), and the margin is rendered from that estimate. It is compared with the margin rendered from the true joint labels.

| Configuration | Test episode | Frames | Frames with a margin | Margin IoU, estimate vs labels | Joint error | IoU inside the frame: estimate / labels |
|---|---|---|---|---|---|---|
| so101-side | episode_00040 | 12 | 8 | 0.26 | 36° | 0.63 / 0.53 |
| panda | shuffled_08 | 12 | 0 | – | 12° | 0.59 / 0.88 |

- **The SO-101:** the estimate matches the visible mask better than the labels do (0.63 against 0.53), but its joints are 36° off. The model is bent to fit the outline, and the margin from it is far from the margin from the labels (0.26). The labels themselves do not fit well (0.53), so this compares two imperfect margins.
- **The Panda:** the joints are 12° off and the frames have no margin, so the margin cannot be measured here. Inside the frame, the estimate is worse than the labels (0.59 against 0.88): the optimizer stops in a local optimum.
- **What this shows:** the pipeline runs without labels, as rule 3 requires. To be useful, it needs a better start (a pose regressor, such as the night's visual proprioception) rather than the previous frame.

## What was produced

- **The robot models:** `~/WORK/robot_models/mujoco_menagerie` (sparse clone: panda, so101, low_cost_robot_arm, vx300s, ur5e, g1, aloha). Not in git.
- **Per configuration**, under `<flows>/robot_segmentation_work/extension/<config>/` (`<flows>` = `/mnt/vm_external_5TB_2/robi/iros/BerryPicker-Flows_proprio_transfer`):
  - `camera.yaml`: the fitted camera (look-at point, azimuth, elevation, distance, roll, field of view), the joint offsets and the IoUs;
  - `colors.npz`: the baked color per geom;
  - `<episode>/video_<camera>_extended.mp4`: the extended video, 512 × 512, for 2 test episodes;
  - `<episode>/synth_<camera>.npz`: the marking mask (packbits; True where filled in);
  - `k3.yaml`: the no-labels estimate (SO-101, Panda).
- **The figures:** `extension/figures/<config>_extended.jpg`.

## To rerun

```
cd robot_segmentation/extension
python mapping_search.py koch-laptop   # test joint-mapping hypotheses (signs, arm side), ~10 min with 30 processes
python fit_camera.py panda             # the camera fit (K2), ~8 min per configuration (optional: the number of random cameras, default 2000)
python extend.py panda                 # bake the flat colors per geom (colors.npz)
python figures.py panda so101-side     # the figures
python estimate_pose.py so101-side     # K3 on a test episode
python -c "from extend import write_episodes; write_episodes('panda')"   # the extended videos and marking masks (the blank canvas without camera.yaml)
```
