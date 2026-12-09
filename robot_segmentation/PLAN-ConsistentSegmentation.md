# Plan: consistent robot segmentation

**Implements:** `DESIGN-ConsistentSegmentation.md` (the principle, the review, techniques T1–T7).
**Code:** `robot_segmentation/consistency/`.
**Results:** `RESULTS-ConsistentSegmentation.md`, with before/after images, in this directory.
**Where it runs:** Norris (4 × A100), on the masks and packs of the night run of 2026-12-08.

## What is fixed

**The inputs.** For each of the 8 configurations of the night (`al5d-real`, `al5d-oct-sim`, `so101-side`, `koch-laptop`, `aloha-high`, `panda`, `g1`, `ur5`):
- **the night's offline masks:** `masks_<camera>_offline.npz` of `<pack>-seg`;
- **the real-time masks, for the targets:** `masks_<camera>_realtime.npz`;
- **the original frames:** the original pack.

**The outputs:**
- the **fixed offline masks**;
- **retrained real-time students** for the 4 targets with their own student (SO-101, Koch, Panda, UR5);
- the **fixed real-time masks**;
- new packs `<pack>-segfix`, with the same layout as `-seg`, so that the flows can use them as new configurations (`<config>-segfix`, `<config>-segfixrt`).

The night's `-seg` packs stay unchanged, for comparison.

## The rules, one file per robot

`consistency/rules.yaml` holds, for each configuration, what "the robot" is. All coordinates are fractions of the image (x right, y down), so they hold at any resolution:
- `exclude`: polygons that are never the robot. Examples: the second arm of the Koch, the coffee machine of the ALOHA, the circuit board of the AL5D (from `pcb_mask.npz`), the torso of the G1, the upright of the UR5.
- `seeds`: points on the robot, near the base or where the arm enters the frame. A connected component of the mask is kept only if it touches a seed, or touches the main component (the one with the most seed contacts).
- `objects`: text prompts of objects that are never the robot, even when held ("lego brick"). They are segmented by SAM 3.1 and subtracted (offline only).
- `static_include` (`true`/`false`): whether the static part of the mask, mostly the base, is kept. It is `false` where the whole visible static part is clutter.

The polygons are drawn by looking at the median background and the contact sheet of each camera. Each is written down with its reason.

## The steps

1. **The static map (T1)**, per episode for the offline masks, and per camera for the real-time masks:
   - The static pixels are those where the original video's temporal std of the gray value is below 6 (the measure of the design).
   - The majority vote of the per-frame masks gives each static pixel one label for the whole episode.
   - **Offline:** that label overwrites the masks on the static pixels in every frame of the episode.
   - **Real time:** the label is computed once from the `sp_training` episodes and applied as a fixed map to every frame, which keeps it causal. For a camera that moves between episodes (checked per robot; see step 0), the real-time map is computed from the first 30 frames of the episode and then fixed.
2. **The exclusion polygons (T2)**, applied to every frame, offline and real time.
3. **Connected components (T4):** components that touch neither a seed nor the main component are removed. This is what removes a second arm that the polygons do not cover, or a stray blob.
4. **Held objects (T4), offline only.** SAM 3.1 with the `objects` prompts, on every frame of the configurations that have them (SO-101, Koch), run on the 4 GPUs. The object mask is dilated by 2 pixels and subtracted. The real-time segmenter learns this from its new labels (step 6).
5. **Static map again.** Steps 2–4 can change the vote, so step 1 is rerun on their result.
6. **Retrain the real-time students (T6)** for SO-101, Koch, Panda and UR5:
   - **The labels:** the fixed offline masks on the frames of the night's `split.json`, every 2nd frame, written as a teacher (`teachers_fixed/sam3/<camera>/<episode>/`) so that the CLI's `train --teacher-root` reads them unchanged.
   - **The model:** the same YOLO26 settings as the night.
   - **The real-time mask:** student → steps 2, 3 and the real-time static map of step 1. All are per-frame or fixed, so they stay real-time.
7. **The new packs:** `build_fixed_packs.py` writes `<pack>-segfix` with `video_<camera>_offline.mp4`, the `masks_*.npz`, and for the targets `video_<camera>_realtime.mp4`, all on a white background as before.
8. **The measures (T7):** flicker and area jump, before and after, offline and real time, on the same 10 demonstrations as the design. Also:
   - **the IoU of the fixed masks with the night's masks**, to show how much changed;
   - **the validation IoU of each new student** on the fixed labels;
   - **the speed of the real-time pipeline** (student plus post-processing), which must stay at 10 Hz or faster.
9. **The results document:** `RESULTS-ConsistentSegmentation.md`:
   - the table of measures;
   - for each robot, one image of the same 6 frames: the original, the night's offline mask, the fixed offline mask, the night's real-time mask and the fixed real-time mask, with the pixels that changed tinted (red: removed, green: added);
   - a temporal strip of one episode (12 consecutive frames, before and after) that shows the flicker going away.

**Step 0 (before step 1).** For each camera, measure whether it moves between episodes: the correlation of the median backgrounds of the episodes. The result decides the real-time static map of step 1.

## Per robot

| Configuration | exclude | seeds | objects | Notes |
|---|---|---|---|---|
| al5d-real | the circuit board, from `pcb_mask.npz` | the base | none | the real-time output is the same student plus the same rules |
| al5d-oct-sim | none expected | the base | none | already consistent; a check that the fix changes little |
| so101-side | none expected (the base must stay; T1 does it) | the base | "lego brick" | the base dropout and the finger loss are the targets |
| koch-laptop | the band of the second arm at the right edge, the objects at the left edge | the base | "lego brick" | |
| aloha-high | the coffee machine; the right half, where the right arm is | the edge where the left arm enters | none | only the left arm is regressed |
| panda | none expected | the pedestal | none | the fingers are the target |
| g1 | the torso and the head | the shoulder | none | |
| ur5 | the upright and the mount at the right | the top edge where the arm enters | none | the camera may move per episode (step 0) |

## What is not done here

- **T3 (SAM video tracking)** and **T5 (masks rendered from the robot model)** are not part of this plan. T5 for the camera fit is built by `PLAN-ExtendedSegmentedImage.md`. If the measures after step 8 still show flicker on thin moving parts, T3 and T5 are the next step.
- **No flows are rerun.** The `-segfix` configurations are ready for the next run of the transfers.

## Acceptance

The plan is done when, for each configuration:
- the offline flicker is below 0.05, or the remaining flicker is explained in the results;
- the real-time flicker is below 0.10;
- the real-time pipeline runs at 10 Hz or faster;
- the images show the base, the second arm, the coffee machine, the torso and the upright decided the same way in every frame.
