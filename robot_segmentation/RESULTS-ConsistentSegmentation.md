# Results: consistent robot segmentation

**Implements:** `PLAN-ConsistentSegmentation.md`. Run on Norris, 2026-12-08. Code in `consistency/`.

**The summary:**
- **Offline:** every robot is now consistent on its static parts. The base, the circuit board, the second arm, the coffee machine and the torso are each decided once, for every frame of the episode. The G1 is the exception: part of its torso still comes and goes.
- **Real time:** the four retrained students bring the real-time flicker from 0.12–0.28 down to 0.00–0.10, at 13–21 ms per frame (48–74 Hz).
- **New packs:** the fixed segmentations are written as `<pack>-segfix` packs, next to the night's `-seg` packs, ready for the next run of the transfers.

## How to read the images

Each robot has one image of 6 frames: the frames of the night's contact sheets. The rows, from the top:
1. the original frame;
2. the night's offline mask;
3. the fixed offline mask;
4. for the targets, the night's real-time mask;
5. for the targets, the fixed real-time mask, from the retrained student plus the real-time post-processing (for the AL5D, the night's student).

In the fixed rows, **red** marks what the fix removed and **green** what it added. The "strip" images show 12 frames of one episode in a row, night above and fixed below, so the flicker over time is visible.

## The measures

Measured on the first 10 episodes of each configuration (`consistency/measure.py`):
- **Flicker:** the measure of the design, among the static pixels (temporal std < 6) that the mask touches, the share that are in the mask in only 10–90 % of the frames.
- **Area jump:** the frame-to-frame change of the static area in the mask, relative to its mean.
- **Unexplained flips:** an independent check that does not use the static map. It counts mask pixels that change label between two consecutive frames where the image did not change (|Δgray| < 3), per mask pixel. It is needed because the offline fix forces the static pixels by construction, so offline flicker is 0 by definition. The flips show whether the fix also helps where the definition does not force it.
- **IoU with night:** how much the fix changed the masks.

| Configuration | Masks | Flicker night → fixed | Area jump night → fixed | Unexplained flips night → fixed | IoU with night |
|---|---|---|---|---|---|
| al5d-real | offline | 0.01 → 0.00 | 0.000 → 0.000 | 0.0067 → 0.0073 | 0.89 |
| al5d-real | real time (night's student + post-processing) | 0.01 → 0.00 | 0.000 → 0.000 | 0.0067 → 0.0073 | 0.89 |
| al5d-oct-sim | offline | 0.03 → 0.00 | 0.005 → 0.000 | 0.0095 → 0.0091 | 0.99 |
| so101-side | offline | **0.77 → 0.00** | 0.068 → 0.000 | **0.072 → 0.017** | 0.90 |
| so101-side | real time, retrained | **0.28 → 0.05** | 0.023 → 0.002 | 0.021 → 0.007 | 0.94 |
| koch-laptop | offline | **0.60 → 0.00** | 0.033 → 0.000 | 0.055 → 0.033 | 0.79 |
| koch-laptop | real time, retrained | 0.12 → 0.00 | 0.008 → 0.000 | 0.029 → 0.029 | 0.70 |
| aloha-high | offline | **0.52 → 0.00** | **0.175 → 0.000** | 0.110 → 0.070 | 0.53 |
| panda | offline | 0.11 → 0.00 | 0.004 → 0.000 | 0.009 → 0.007 | 0.99 |
| panda | real time, retrained | 0.12 → 0.05 | 0.004 → 0.001 | 0.007 → 0.005 | 0.96 |
| g1 | offline | 0.38 → **0.47** | 0.034 → 0.035 | 0.054 → 0.044 | 0.98 |
| ur5 | offline | 0.29 → 0.00 | 0.011 → 0.000 | 0.053 → 0.051 | 0.99 |
| ur5 | real time, retrained | 0.23 → 0.10 | 0.024 → 0.035 | 0.008 → 0.007 | 0.95 |

**The retrained real-time students:** validation IoU on the fixed labels, and the time per frame of student plus post-processing (shared A100):

| Student | Night (IoU with SAM 3.1) | Retrained (IoU with fixed labels) | ms/frame |
|---|---|---|---|
| so101-side | 0.84 | 0.91 | 20.9 |
| koch-laptop | 0.75 | 0.77 | 18.3 |
| panda | 0.94 | 0.94 | 13.5 |
| ur5 | 0.87 | 0.87 | 17.0 |

**Against the plan's acceptance:**
- Offline flicker below 0.05: met everywhere except the G1 (explained below).
- Real-time flicker below 0.10: met by the SO-101, Koch and Panda; the UR5 is at the limit (0.10).
- 10 Hz or faster: met by all four.

## Robot by robot

### AL5D (real, camera dev2)

![AL5D real before/after](consistency/figures/al5d-real_before_after.jpg)

The circuit board next to the base is removed in every frame. It is the red patch on the right; its shape comes from the night's `pcb_mask.npz`. The night was already consistent here; the fix changes what is consistently included. The unexplained flips rise slightly (0.0067 → 0.0073), at the edge of the removed board.

### AL5D (simulation, camera dev039)

![AL5D sim before/after](consistency/figures/al5d-oct-sim_before_after.jpg)

Little to fix: IoU 0.99 with the night. This is the check that the fix leaves a consistent segmentation alone.

### SO-101 (camera side)

![SO-101 before/after](consistency/figures/so101-side_before_after.jpg)

![SO-101 strip](consistency/figures/so101-side_strip.jpg)

- **The held red brick is removed in every frame**: SAM 3.1 with the prompt "small red block", subtracted. The prompt "lego brick" was tried first; it also took robot parts and a cardboard box.
- **The base comes back in the frames where SAM 3.1 dropped it**, in green: episodes 4 and 5, and frame #41 of the strip. It comes back only in part where the arm covers the base for most of the episode. That is the remaining problem of this robot.
- **The red part at the foot of the base** is removed in every frame. It matches the prompt "small red block". Whether it is a brick lying there or a red part of the robot, it is now decided the same way in all frames.

### Koch v1.1 (camera laptop)

![Koch before/after](consistency/figures/koch-laptop_before_after.jpg)

![Koch strip](consistency/figures/koch-laptop_strip.jpg)

- **The second arm at the right edge is removed in every frame**, offline and in real time, by an exclusion area.
- **The objects at the left edge** (episode 8) are removed by a second exclusion area.
- **The yellow bricks are removed** (prompt "yellow brick"; "lego brick" took the Lego baseplate, 48 % of the image). SAM 3.1 misses the held brick in some frames, such as the first column.
- **The retrained student does not learn to drop the held brick in every frame.** The yellow tip stays in some of its masks.

### ViperX 300 of the static ALOHA (camera high)

![ALOHA before/after](consistency/figures/aloha-high_before_after.jpg)

![ALOHA strip](consistency/figures/aloha-high_strip.jpg)

The largest change (IoU 0.53 with the night):
- **The coffee machine is removed in every frame.** For this robot, static pixels are never the robot: its arm bases are outside the frame.
- **The right arm is removed:** only the component that reaches the left border is kept. Step 0b showed that the left arm (the one regressed) moves the image-left half (correlation 0.73, against −0.08 for the right half). No polygon is used, because the arms cross the middle when they reach.

### Franka Panda (camera dev000)

![Panda before/after](consistency/figures/panda_before_after.jpg)

Already nearly consistent (IoU 0.99). The fix fills small holes in the pedestal. The retrained student halves the real-time flicker (0.12 → 0.05).

### Unitree G1, left arm (camera dev000)

![G1 before/after](consistency/figures/g1_before_after.jpg)

![G1 strip](consistency/figures/g1_strip.jpg)

- **The head and the legs are removed** (exclusion areas), in the one frame where SAM 3.1 had included the body (column 5).
- **The middle of the torso stays in that frame.** The arm passes in front of it, so it is neither static nor in a region the arm never visits. Neither rule can cut it without cutting the arm. This is why the G1's flicker does not improve (0.38 → 0.47); the unexplained flips do improve (0.054 → 0.044).
- **The next step** is the robot model (T5 of the design): the G1 is a simulator render, and `extension/` now has a fitted camera for it (held-out IoU 0.71). Rendering the left arm gives an exact mask.
- **Two first tries that failed** (see `consistency/rules.yaml`):
  - "static pixels are never the robot" cut holes in the arm: it is white on white and barely changes its pixels when it moves;
  - the default static threshold of 6 left the arm's pixels counted as static. The G1 now uses a threshold of 1.0: the render is noise-free.

### UR5 (camera image)

![UR5 before/after](consistency/figures/ur5_before_after.jpg)

![UR5 strip](consistency/figures/ur5_strip.jpg)

- **A correction of the design.** The design took the grey "upright" at the right for a metal pole. It is the UR5's own upper-arm link: it carries the UR logo, and its pixel std is as high as the forearm's (median 45–53 against 43). The blue disc below it is a joint cap. Both are now kept by the majority vote in every frame of an episode where they are in view.
- **Keeping only the largest component was wrong for the UR5.** The frame cuts the robot into two components, the link and the forearm. The rule now keeps every component of at least 0.5 % of the image.
- **The real-time version** uses a causal static map: frame *t* uses frames 0..*t*, the first 30 frames frames 0..29. The camera and the scene change between episodes. The red trims at the gripper in the first columns are that warm-up: the arm has not moved yet, so its pixels count as static. This is the UR5's remaining problem.

## The remaining problems

1. **The G1 torso** where the arm passes in front of it: needs the model mask (T5).
2. **The SO-101 base** in episodes where the arm covers it most of the time: needs T3 (SAM video tracking) or T5.
3. **The Koch's held brick** where SAM 3.1 misses it, and the student keeps it.
4. **The UR5's real-time warm-up**, the first 30 frames of an episode. The flicker is at the 0.10 limit.

## What was produced

- **The rules per robot:** `consistency/rules.yaml`, with the reason for each entry.
- **The fixed masks:** `<flows>/robot_segmentation_work/fixed/<config>/<episode>_{offline,realtime}.npz`; the retrained real-time masks in `retrained/`.
- **The retrained students:** `<flows>/robot_segmentation_work/students/<config>/models/yolo26_semantic_sam3_<camera>/best`.
- **The new packs** in `ProprioTransfer/`: `random-both-cameras-video-segfix`, `al5d-simandreal-random-video-segfix`, `so101-svla-pickplace-segfix`, `koch-pickplace-lego-segfix`, `aloha-static-coffee-left-segfix`, `panda-dream-freeform-shuffled-segfix`, `g1-left-arm-freeform-segfix`, `ur5-berkeley-autolab-segfix`. They have the same layout as `-seg`, with the cameras `<camera>_offline` and, for the targets, `<camera>_realtime`. A flow needs `-segfix` configurations in the datasets run to use them; none was rerun.

## To rerun

```
cd robot_segmentation/consistency
python object_masks.py so101-side 0 1          # SAM 3.1 object prompts (GPU), per config with objects
python fix_segmentation.py <config>...         # steps 1-5
python retrain_students.py <config>            # step 6: the teacher; prints the CLI train command
python resegment_realtime.py <config>          # step 6: the retrained student + post-processing
python build_fixed_packs.py <config>...        # step 7
python measure.py <config>...; python measure.py --version=retrained <config>...   # step 8
python figures.py <config>...                  # step 9
```
