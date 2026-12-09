# The joint-mapping fixes of the Koch and the ALOHA (2026-12-08)

The camera fits of `RESULTS-ExtendedSegmentedImage.md` (v1) were poor for the Koch (held-out IoU 0.27) and the ALOHA (0.35). This note records what was wrong, the exact changes, the evidence for each, and how to reverse each change.

## Result

| | v1 held-out IoU | v2 held-out IoU | v1 train | v2 train | Test frames filled in, v1 → v2 |
|---|---|---|---|---|---|
| koch-laptop | 0.27 | **0.37** | 0.34 | 0.58 | 100 % (a wrong bar, ~5,800 px) → 14 % (~40 px, the top of the elbow) |
| aloha-high | 0.35 | **0.43** | 0.35 | 0.43 | 100 % → 100 % (~5,900 → ~7,300 px) |

Both are still below the plan's 0.6. The Koch's gap between train (0.58) and held-out (0.37) suggests that the laptop camera was moved between the training and the test episodes. A per-episode camera fit is the next step, as the plan proposed for the UR5.

**Before (v1) and after (v2), the Koch.** In the bottom row, the fitted outline (magenta) now follows the arm in every column. v1 missed it, and filled in a bar that does not exist:

![Koch v1](figures/v1/koch-laptop_extended.jpg)
![Koch v2](figures/koch-laptop_extended.jpg)

**Before (v1) and after (v2), the ALOHA.** The outline now sits on the gripper in most columns (not in column 3):

![ALOHA v1](figures/v1/aloha-high_extended.jpg)
![ALOHA v2](figures/aloha-high_extended.jpg)

## The fixes

### Fix 1. The Koch: the signs of three joints (`robots.py`, `signs`)

- **What was wrong:** the labels (LeRobot's Koch calibration, degrees) were converted to radians with the sign of the model's axes. The shoulder pan, the elbow and the wrist flex turn the other way in the model (`low_cost_robot_arm.xml`).
- **The change:** `signs=[-1, 1, -1, -1, 1, 1]` (pan, lift, elbow, wrist flex, wrist roll, gripper), `zero_deg=[0, 0, 0, 0, 0, 0]`. The zeros are unchanged: the model's zero pose (upper arm up, forearm forward) is LeRobot's Koch zero pose.
- **The evidence** (`mapping_search.py`; WORK/extension/koch-laptop/`mapping_search*.yaml`): 64 hypotheses (5 signs × wrist roll zero 0 or 180°), each with the same short camera fit, without offsets.
  - With the aspect fitted: the top 4 share pan −1, lift +1, elbow −1, wrist flex −1 (held-out 0.37–0.39). The next family is at 0.33; v1's signs are 13th (0.30).
  - With the aspect fixed at 4:3: the same top family (0.38), and v1's signs drop to 29th of 64 (0.24).
  - **The wrist roll cannot be decided** from the silhouettes (sign and 0/180° within 0.05). It is kept at v1's value (+1, 0).

### Fix 2. The Koch: no fitted offsets (`calibrate=False`)

- **What was wrong:** v1 fitted a free offset per joint together with the camera. The offsets reached 77° and absorbed the wrong signs instead of revealing them.
- **The change:** `calibrate=False`. A run bounded to ±15° (`offset_limit_deg`, new in `fit_camera.py`) was tried first. Its offsets went to the bound and overfit: train 0.46, held-out 0.30, against 0.37 without them. That fit is kept as `camera_v2_offsets.yaml`.

### Fix 3. Both: the recorded aspect ratio (`robots.py`, `aspect=4 / 3`)

- **What was wrong:** the frames were resized to 256 × 256, and v1 fitted the original aspect among 1, 4/3 and 16/9. It chose 16/9 for the Koch and 1.0 for the ALOHA (the ALOHA then compensated with a 91° field of view).
- **The change:** `aspect=4 / 3` for both, from the datasets' `meta/info.json`. `observation.images.laptop` and `observation.images.cam_high` are both 480 × 640.
- **The effect on the ALOHA alone:** held-out 0.35 → 0.43, with the joint mapping unchanged.

### Not changed: the ALOHA's joint mapping (verified)

- **The signs:** the first frame of every episode is (0, −0.97, 1.19, 0, −0.29, 0). That is ALOHA's start pose (`START_ARM_POSE` of the ALOHA code) in the Interbotix convention, which the Menagerie vx300s model shares.
- **The side:** the frame-to-frame change of the mask correlates with the left arm's joint motion (0.44), not the right arm's (0.16). The arm at the left edge is the dataset's left arm.
- **The search** (64 hypotheses: left or right × 5 signs) was flat (0.34–0.38). The slightly higher "right arm, elbow −1" entries contradict both checks above, so they are fitting noise. They were not applied.

## How to reverse each fix

The code changes are opt-in entries. Without them, the v1 behaviour is unchanged.

| To reverse | Do |
|---|---|
| Fix 1 (Koch signs) | in `robots.py`, `ROBOTS["koch-laptop"]`: delete `signs` and `zero_deg` |
| Fix 2 (Koch offsets) | set `calibrate=True` (add `offset_limit_deg=15` for the bounded version) |
| Fix 3 (aspect) | delete `aspect` from `ROBOTS["koch-laptop"]` and `ROBOTS["aloha-high"]` |
| The outputs | the v1 files are kept in WORK/extension/<config>/`v1/` (camera.yaml, colors.npz, the episodes, the figure); copy them back. The v1 `robots.py` is WORK/extension/`robots_v1.py`; the v1 figures are `figures/v1/`. |

After a reversal of the code, rerun `fit_camera.py`, `extend.py`, `figures.py` and `write_episodes` for that configuration (see the results document).

WORK = `/mnt/vm_external_5TB_2/robi/iros/BerryPicker-Flows_proprio_transfer/robot_segmentation_work`.

## The files changed

- `robots.py`: the optional entries `signs`, `zero_deg`, `aspect`, `offset_limit_deg`; `Robot(config, mapping=None)` to test a mapping without editing `ROBOTS`; the Koch and ALOHA entries.
- `fit_camera.py`: passes the mapping through; uses `aspect` when set; bounds and penalizes the offsets when `offset_limit_deg` is set; `fit(..., name=)` for the output file.
- `mapping_search.py` (new): the hypothesis search.
- Outputs in WORK/extension/<config>/: `camera.yaml`, `colors.npz`, the episodes (v2); `mapping_search.yaml`, `mapping_search_free_aspect.yaml`, the logs `fit_v2*.log`; Koch `camera_v2_offsets.yaml`.
