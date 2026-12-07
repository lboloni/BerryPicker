# Plan: the ProprioTransfer runs on Norris, overnight

**Status:** a plan (2026-12-07, evening).
- Nothing runs on szenes. The code is pushed from szenes, checked out on Norris, and everything runs there overnight.
- The night starts with the setup (B0), then a probe (Part A) that shows within the first hours whether the transfers are likely to succeed. The full study (B1–B9) follows.

**Goal.**
1. Import three more tabletop robot types from public datasets: the Koch v1.1, the ViperX 300 of ALOHA, and the UR5.
2. Add them to the packs, the contact sheets, the ranges and the comparisons.
3. Finish the segmentation study and build the segmented datasets.
4. Run the full self visual proprioception study.
5. Run the transfers between robots that are most likely to succeed, and mark those that beat the generic encoder.
6. Write a morning report.

**Reader:** the authors, and the Claude session that runs the plan on Norris.

## Before the night, on szenes: push and copy (no runs)

1. Commit and push BerryPicker, ExpRunFlow and the paper repository (this plan, the code of 2026-12-07).
2. Copy to Norris the files that exist only on szenes. These are copies, not runs:
   ```bash
   # the packs (the zip of 2026-12-07; it predates the annotation of the AL5D packs, which B0 redoes on Norris)
   scp -P 112 ~/Downloads/ProprioTransfer-demopacks-2026-12-07.zip \
       norris@193.226.17.131:/mnt/vm_external_5TB_2/robi/iros/BerryPicker-Flows_latent_study/
   # the SAM 3.1 checkpoint (3.3 GB)
   scp -P 112 ~/Documents/Develop/Data/BerryPicker-data-external/sam3/sam3.1_multiplex.pt \
       norris@193.226.17.131:/mnt/vm_external_5TB_2/robi/iros/segmentation_models/
   # the AL5D segmentation students of the pilot (12 MB)
   scp -r -P 112 ~/Documents/Develop/Data/BerryPicker-Flows/RobotSegmentation_pilot/models/unet_sam3_dev2 \
       ~/Documents/Develop/Data/BerryPicker-Flows/RobotSegmentation_pilot/models/yolo26_pre_sam3_dev2 \
       norris@193.226.17.131:/mnt/vm_external_5TB_2/robi/iros/segmentation_models/
   ```
   If the pack zip was already copied with the command of 2026-12-07, the first copy can be skipped.

**Fallbacks on Norris, if a copy is missing:**
- the packs: there is none, because the AL5D packs exist only on szenes. The night then runs on the robots it can import (Koch, ALOHA, UR5, SO-101), and the report says so first;
- the SAM 3.1 checkpoint: download it from Hugging Face. The checkpoint is gated, so this needs a token with access; otherwise segment with the AL5D students and the median background only;
- the AL5D students: retrain them with the pilot's workflow (`_2026_11_robot_segmentation/README.md`, steps 1–5, on `dev2`, SAM 3.1 teacher), about an hour.

**Builds on:**
- `PLAN-SelfVisualProprioception.md`: the self flow, implemented, smoke test passed on szenes;
- `segmentation_study.py`, `Segmentation_ContactSheets.ipynb`: the segmentation study, run on szenes for `al5d-real` and `al5d-oct-sim`;
- `_2026_12_07_lerobot_import/`: the importer of LeRobot datasets, used for the SO-101;
- in the paper repository: `design/DESIGN-RedesignedPaper-Cluj-2026-12.md` (the baselines B1–B4 and the protocol) and `design/DESIGN-GuessingWhichCouldWork.md` (which transfers could work).

## The rules of the experiments

1. **Only transfers between different robots.** A new camera on the same robot, or the simulator and the real camera of the same robot, is not an embodiment transfer and is not run.
2. **Never a cluttered source with a segmented target.** A transfer is one of three variants:
   - **original → original;**
   - **segmented → original;**
   - **segmented → segmented.**

   The source is segmented offline, with the best segmenter. The target is segmented only by a segmenter that runs in real time (at least 10 Hz on one GPU).

   The target-side baselines and the regressor use the same target frames as the transfer they are compared with.
3. **Success** means beating the generic encoder (B3, R1): below the better of `R1-vgg19` and `R1-vit` on the same target frames, in the mean over 3 seeds and in every seed. We do not expect a transfer to beat the target's own encoder trained on all its data. Beating B4 (the own encoder trained on 100 poses) is reported, but it is not required.

## The new robot types

Checked on Hugging Face on 2026-12-07. All are LeRobot datasets of codebase version v3.0, the format of the SO-101 import, so `_2026_12_07_lerobot_import` reads them.

| Robot | Dataset | Episodes, frames, fps | State (labels) | Cameras |
|---|---|---|---|---|
| Koch v1.1 (small Dynamixel arm; the SO-100/101 descends from it) | `lerobot/koch_pick_place_5_lego` | 50, 37,972, 30 | 6 values, `motor_0`…`motor_5` | `laptop`, `phone` (480×640) |
| ViperX 300 (Trossen; the two arms of ALOHA) | `lerobot/aloha_static_coffee` | 50, 55,000, 50 | 14 joints by name: `left_waist`, `left_shoulder`, `left_elbow`, `left_forearm_roll`, `left_wrist_angle`, `left_wrist_rotate`, `left_gripper`, and the same for `right_` | `cam_high`, `cam_low`, two wrist cameras |
| UR5 (Universal Robots) | `lerobot/berkeley_autolab_ur5` | 1,000, 97,939, 5 | 8 values, `motor_0`…`motor_7`, meaning to be checked | `image`, `image_with_depth`, `hand_image` |

**The import of each:**
- **The size** is comparable to the other packs: about 3,000–5,000 frames, whole episodes as demonstrations, the frames at rest dropped (`min_change`), stored as video with BerryPicker's `move_to_video`. The download is deleted after the pack is checked.
- **Koch:** 50 episodes at 10 fps, both cameras. The unit of the motors must be checked from the value ranges: older LeRobot recordings of the Koch are in degrees.
- **ALOHA:** 25 episodes at 10 fps; the cameras `cam_high` and `cam_low` (no wrist cameras: they do not see the arm).
  - The labels are the 7 values of the **left arm**. Both arms are in the image, so the encoder sees the right arm as part of the scene.
  - If the left arm is hidden in most `cam_high` frames, use `cam_low`.
- **UR5:** 50 episodes spread over the dataset (one every 20), at the recorded 5 fps; the camera `image`.
  - The 8 state values must be identified before the labels are used. In Open X-Embodiment the UR5 state holds joint angles, the gripper and an end-effector pose.
  - If the values are a pose (x, y, z, a quaternion, the gripper), the pack gets L3, not L1. Then the UR5 is the first robot with a *recorded* L3, and it is used in the L3 experiments only.
  - The decision and its evidence go into the pack README.

**Where they appear:**
- **packs:** `<demopacks_path>/ProprioTransfer/koch-pickplace-lego`, `aloha-static-coffee-left`, `ur5-berkeley-autolab`, each with its `<pack>.yaml`;
- **level runs:** `koch_L1`, `aloha_left_L1`, and `ur5_L1` or `ur5_L3`, in `make_level_runs.LEVEL_RUNS`;
- **contact sheets and ranges:** new entries in `contact_sheet.ROBOTS`. The units go in `ranges.TOLERANCE` if new;
- **the datasets run:** configurations `koch-laptop`, `koch-phone`, `aloha-high` (or `aloha-low`), `ur5`;
- **the self study, the segmentation study and the transfers**, below.

## Which transfers are most likely to work

The robots form two families:
- **Small servo arms with 5 joints and a gripper:** AL5D, SO-101, Koch.
  - The SO-100/101 is a descendant of the Koch, and LeRobot records both the same way: a fixed camera on a table, the same pick-and-place tasks.
  - The SO-101 and Koch joints have the same order and meaning (shoulder pan, shoulder lift, elbow, wrist flex, wrist roll, gripper), and the AL5D's correspond to them.
- **Larger arms with 6 or 7 joints:** ViperX 300 (6 joints with a forearm roll, plus gripper), UR5 (6), Franka (7), G1 arm (7, simulated).
  - The ViperX and the UR5 have similar chains: base, shoulder, elbow, then three wrist rotations.
  - The Franka adds a redundant joint.

The transfers, ranked by the reasoning of `DESIGN-GuessingWhichCouldWork.md` (shared appearance, shared labels, varied source data, something ImageNet features lack):

| Rank | Source → target | Level | Why |
|---|---|---|---|
| T1 | Koch → SO-101 (`side`) | L1 | the closest embodiments of all: one design lineage, the same joints, the same recording practice |
| T2 | SO-101 (`side`) → Koch | L1 | the reverse of T1 |
| T3 | AL5D (`dev2`) → SO-101 (`side`) | L1 | similar small arms with corresponding joints, different makers and scenes |
| T4 | SO-101 (`side`) → AL5D (`dev2`) | L1 | the reverse of T3 |
| T5 | ViperX (ALOHA) → UR5 | L1, if the UR5 has joints | the most similar pair of larger arms |

**Reserve,** run in this order if the night has time left:
- Koch → AL5D;
- AL5D simulator (`dev039`) → SO-101;
- UR5 → Franka;
- G1 → Franka;
- ViperX → Franka.

**Not run** (rule 1): Koch `laptop` ↔ `phone`, SO-101 `side` ↔ `up`, AL5D `dev2` ↔ `dev3`, AL5D `dev039` ↔ `devR039`.

**Expected.** T1/T2 are the most likely successes. If even they do not beat R1 in segmented → segmented, a frozen supervised encoder probably does not transfer between robots in our setting. The paper then needs another kind of encoder, or the negative result.

---

# Part A: the probe, first thing on Norris (after B0, about 2 hours)

**The question.** Is a transfer between similar arms likely to beat R1 at all? Part A answers it early in the night, with the original frames only, before the long runs. Its result is section 0 of the morning report.

**A1. Implement what the probe needs** (on Norris, in `selfvp_flow.py`, with tests):
1. **`transfer()`:** a regressor stage on the target that uses the source's encoder. Its name is `selfvp_transfer_<encoder>_<source>_to_<target>_<level>_s<seed>`.
2. **`randproj()`:** the R1 regressor stages (`rp_vgg19_pool4_128_s<seed>`, `rp_vit_b_16_128_s<seed>`, as `TransferFlow.randproj_cnn`/`randproj_vit`).
3. **`pending_only`:** the generator keeps only the entries whose results directory has no `time_done` in its `exprun.yaml` (as `get_flow_report` tests it). A rerun in the same workspace then runs only what failed or never ran.
4. **The sanity check:** `Compare_Transfers.ipynb` with the success marks (Part B, step B8). Part A needs only its table.

**A2. Import the Koch.** `koch_pick_place_5_lego`, 50 episodes, 10 fps, both cameras, as described above. Then:
- the level run `koch_L1`;
- the Koch entry of the contact sheet and the ranges.

Check the motor units on the ranges.

**A3. The probe flow**, in the workspace of the night (`flow_name: ProprioTransfer_norris_00`, so that B6 reuses its encoders):
- **the encoders:** the VGG-19 own encoders at L1 of `so101-side`, `al5d-real` and `koch-laptop`, seed 0, 5 epochs, all `sp_training` demonstrations;
- **the stages:** R1-vgg19 on the three targets, and the transfers T1–T4 original → original, with K ∈ {100, all}, frame step 2, 1000 regressor steps;
- **the cost:** 3 encoder trainings and about 14 regressor stages, well under an hour on a GPU.

**A4. Read the probe.** For each transfer: its RMSE over R1's, at K = 100 and with all frames.
- **Below 1:** a success is likely; the night is worth running as planned.
- **1.0–1.2:** possible with segmentation and 3 seeds; run the night as planned.
- **Above 1.2 everywhere:** the frozen supervised encoder is unlikely to transfer. Run the night anyway, because segmented → segmented is untested. Put the warning at the top of the morning report, and propose the label-free encoders (the VAE-GAN of the earlier flows) as the next step.

Write the probe result into the morning report as section 0. Commit the code of A1 on Norris.

---

# Part B: overnight on Norris

**The machine.**
- `ssh -p 112 norris@193.226.17.131`.
- The earlier transfer flows ran in `/mnt/vm_external_5TB_2/robi/iros/`, with the conda env `~/anaconda3/envs/berrypick`.
- Step B0 records the GPUs.

**Rules on Norris:**
- **Long runs:** start each with `nohup … &` and record its PID (`echo $! > <run>.pid`). Stop a run only by its PID, after `ps -p <pid> -o pid,command`; list child processes with `pgrep -P <pid>`. Never `pkill` or `killall`.
- **Libraries:** install what is missing into the one BerryPicker environment. Make no new environment.
- **Commits:** code fixes are committed to `main` on Norris with clear messages, and pushed when the session that runs the plan has the user's approval to push.

**The order of the night:** B0 (setup), Part A (the probe), then B1–B9.

**The time box.** Start about 21:00 and stop starting new work at 06:30. The steps are ordered so that the most important results come first. If the night is short, the report says what was not reached.

## The morning report

**`NIGHT-REPORT-2026-12-08.md`**, written as the night goes, not at the end:
- **Where:** in the paper repository under `results/`, and a copy in the flow directory on Norris.
- **The journal:** a new helper, `night_journal.py` (this directory), appends one line per step to a journal (`night_journal.yaml` in the flow directory). It records the step, the start, the end, the duration, the status (`ok`, `failed`, `fixed and rerun`, `skipped`), a short note, and the links. If the night breaks off, the report still holds everything up to that point.
- **The report** is rendered from the journal after each step. It has these parts, in order:
  1. **The verdict, first**, in two or three sentences: did any transfer succeed? It names the transfers marked **SUCCESS** (in red, as in the comparison) and the best ratio to R1 of each transfer.
  2. **Section 0:** the result of the probe of Part A.
  3. **The table of the steps:** hour, duration, status, and what was fixed.
  4. **The links:**
     - the flow workspaces and their executed flow notebooks;
     - the contact sheets, `Ranges.ipynb` and `Segmentation_ContactSheets.ipynb`;
     - the self-study and transfer comparison notebooks;
     - their key figures.
  5. **The open problems:** what failed after two fixes, and what was not reached.
- **Clickable links:** the key figures and the executed comparison notebooks are copied into `results/night_2026-12-08/` of the paper repository, and the report links to them there. PNG and PDF go through Git LFS (`.gitattributes`); check with `git lfs status`. The links to the large flow workspaces are Norris paths.

## Self-correction

Every step has an acceptance check (below). When a step or a stage fails:
1. **Read the error.** It is in the executed notebook of the stage (`executed-notebooks/` of the flow, the `error` of `get_flow_report`), or in the log of the script.
2. **Classify it and fix it:**

   | Symptom | Likely cause | Fix |
   |---|---|---|
   | `FileNotFoundError` for a pack or a video | data not uploaded, wrong `demopacks_path` | check the settings and the upload; never generate data to fill the gap |
   | `KeyError` on a joint name | level run does not match the pack | regenerate the level runs (`make_level_runs.py`) |
   | CUDA out of memory | batch size | halve `batch_size` of that family, rerun |
   | NaN loss, or RMSE above the mean baseline in every seed | learning rate, or broken labels | check the labels in the pack first; then halve the learning rate |
   | BatchNorm "Expected more than 1 value per channel" | a training batch of one frame | `drop_last` (fixed in `Train_ProprioTuned_VIT` on 2026-12-07) |
   | a segmenter returns empty masks on most frames | wrong prompt, or the robot is not visible | look at the contact sheet; change the prompt (`robot arm`, `robot`, `robotic arm`) |
   | a stage hangs longer than 3× its expected time | stuck kernel | stop it by PID, rerun it alone |

3. **Rerun only what failed.**
   - All flows use the same `flow_name` and workspace, `creation_style: exist-ok`, and `pending_only: true`.
   - A rerun runs only the stages without `time_done`.
   - Encoders already trained are reloaded, not retrained.
   - Never use `discard-old` on a workspace that has finished stages.
4. **At most two fixes per problem.** After the second failed fix:
   - write the problem into the journal as `failed`, with the error and what was tried;
   - skip the stages that depend on it, and go on with the independent ones. `run_flow` uses `on_failure="continue"`;
   - do not change the protocol (the rules above, the success criterion, the seeds, the splits) to make something pass.
5. **Never report a result that is not in the data.** A number in the report comes from a `results.csv` or `summary.csv` of the flow, with its path.

## B0: set up (21:00, about 45 minutes)

1. **The code.** Clone or pull BerryPicker and ExpRunFlow into `~/WORK/`, on `main`, with the commits of Part A.
2. **The environment.** Use the `berrypick` conda env if it imports BerryPicker's requirements; otherwise the venv of `src/install/INSTALL.md`. Install what is missing:
   - `ultralytics` (SAM 3.1 and YOLO26; szenes has 8.4.24);
   - `av`;
   - `huggingface_hub`;
   - `papermill`, `nbformat`, `opencv-python`, `pandas`.

   Record the versions in the journal.
3. **The settings.** `settings-norris.yaml` with:
   - `demopacks_path`, e.g. `/mnt/vm_external_5TB_2/robi/iros/BerryPicker-Demopacks`;
   - `flows_path`, e.g. `/mnt/vm_external_5TB_2/robi/iros/BerryPicker-Flows_proprio_transfer`;
   - `segmentation_models_path`, `sam3_checkpoint`;
   - the CUDA device.

   Point `~/.config/BerryPicker/mainsettings.yaml` at it.
4. **The data**, copied before the night (see "Before the night"):
   - Unzip `ProprioTransfer-demopacks-2026-12-07.zip` into `<demopacks_path>/ProprioTransfer/`.
   - The zip predates the annotation of the AL5D packs. Run `annotate_levels.py` (it adds `al5d-l3-ee-pose` and `al5d-l1-geometric`; about a minute), then check that the level runs in the repository cover the packs (`test_selfvp.py`).
   - Point `sam3_checkpoint` and `segmentation_models_path` at `/mnt/vm_external_5TB_2/robi/iros/segmentation_models/`.
   - If a copy is missing, use the fallback of "Before the night", and write it into the journal.
5. **Acceptance:**
   - `nvidia-smi`, and `torch.cuda.is_available()`;
   - the pack counts match `ProprioTransfer/README.md`;
   - `pytest src/_experimental/_2026_12_07_proprio_transfer` passes. Its `test_selfvp.py` checks the level runs against the packs;
   - the GPU count sets `workers` of `run_flow`.

## B1: import the three robot types (about 1 hour)

1. **Run the importer** for ALOHA and the UR5 as described in "The new robot types". The Koch pack is already made in Part A.
2. **Annotate:** the level runs (`make_level_runs.py`), the entries of `contact_sheet.ROBOTS`, the README of the packs.
3. **Acceptance:**
   - every pack has 25–50 demonstrations, 3,000–6,000 frames, readable videos of every camera, and labels that move;
   - the ranges notebook flags no label of a new robot as static unless it is static in the source dataset;
   - the standard split keeps whole episodes apart.
4. **The UR5 decision** (joints or pose) is written into the journal and the pack README.

## B2: contact sheets and ranges (about 15 minutes)

- Execute `ContactSheet_Robots.ipynb` and `Ranges.ipynb` in place with all robots.
- Copy the figures into the report.
- **Acceptance:** every robot has a sheet and a range figure; look at the new ones.

## B3: implement the rest and smoke-test it (about 1.5 hours)

**Implement on Norris, with tests:**
- `segmentation_study.py`:
  - reads the paths from the settings and uses CUDA;
  - measures the three variants of rule 2 (ridge on frozen features, trained and tested on original or segmented frames, without original → segmented);
  - covers the new configurations.
- `segmentation_choice.yaml`, `build_segmented_packs.py` (B5).
- `selfvp_flow.py`:
  - the segmented encoders (`seg_sources`) and the segmented target frames;
  - B4 (`own-k100`);
  - the three transfer variants;
  - the rule-2 assertion: no original source encoder with `-seg` target frames;
  - `on_failure="continue"`.
- `helper_training_data.load_images_as_proprioception_training`: an optional `training_frames` (count, chosen with the seed of the run) for B4. Its cache name includes the count.
- `Compare_SelfVP.ipynb` with all estimators; `Compare_Transfers.ipynb` with the marks (B8).
- `night_journal.py` and the report.

**Smoke tests** (each must pass before the matching full run):
- the unit tests;
- the self flow with the smoke parameters of szenes, plus `koch-laptop`;
- the segmentation study with 20 frames per group on one new configuration;
- one segmented pack of one demonstration;
- one transfer (`koch-laptop → so101-side`) in the three variants, with B4 and R1. The written runs must show rule 2.

**Timing:** record the minutes per stage of each kind. Set `epochs_sp` (10 for VGG-19; for the ViT, the smallest number at which its validation loss levels off) and `workers`. Write the estimate for the night into the journal. If the estimate exceeds the time box, drop in this order:
1. the seeds 1 and 2 of the levels other than L1;
2. the reserve transfers;
3. the ViT at levels other than L1.

## B4: the segmentation study (about 1.5 hours, runs next to B6)

- **Run** `segmentation_study.py` on all configurations: the eight of szenes and the new `koch-laptop`, `koch-phone`, `aloha-high`, `ur5`.
- **Execute** `Segmentation_ContactSheets.ipynb` in place.
- **Write its assessment:** for each robot, is the segmentation good (sheets, IoU with SAM 3.1, empty and full masks) and useful (the three variants)? This answers the question whether the AL5D segmentation works on the other robots.

**The segmenter per configuration** (`segmentation_choice.yaml`):
- **offline (sources), for quality:**
  - `yolo_al5d` for the AL5D views;
  - `sam3` for the others. Empty masks are filled with the nearest earlier frame;
- **real time (targets), for speed:**
  - `yolo_al5d` for the AL5D;
  - for the SO-101, the Koch, the UR5 and the Franka, a YOLO26 student trained on SAM 3.1 labels of their `sp_training` frames only, with the pilot's workflow (`_2026_11_robot_segmentation/cli.py`, `label --teacher sam3`, `train --arch yolo26_semantic`);
- **when the study contradicts a default,** the study wins, with the reason in the yaml.

## B5: the segmented datasets (about 1 hour)

`build_segmented_packs.py` writes `<pack>-seg` for every configuration that is a source or a target of T1–T5 and the reserve:
- the same demonstrations and `_action.yaml`;
- the white-background video per camera: `video_<camera>_offline.mp4` from the offline segmenter, and `video_<camera>_realtime.mp4` from the real-time one when the configuration is also a target;
- the masks (`masks_<camera>_<kind>.npz`);
- the pack yaml with a `segmentation` entry.

**Acceptance:** a contact sheet of original against segmented per pack, and every video with the frame count of the original.

The datasets run `proprio_transfer_norris.yaml` lists every configuration and its `-seg` variants.

## B6: the full self study (the bulk of the night)

- **Original frames:** every (configuration, level) cell, VGG-19 and ViT own encoders, the estimators `mean`, `median`, `R1-vgg19`, `R1-vit`, `own-*`, with `k_shots: [20, 100, null]`. That is 15 cells on szenes plus the new robots (about 4 cells).
- **The segmented encoders,** for the sources and the targets of the transfers, at L1: evaluated segmented → original and segmented → segmented.
- **B4** for the transfer targets, on original and segmented frames.
- **The order:**
  1. seed 0 of the L1 cells of the transfer robots;
  2. seed 0 of the rest;
  3. seeds 1 and 2.

  The transfers (B7) need only the L1 encoders, so they can start after the first part.

## B7: the transfers (starts as soon as the L1 encoders of seed 0 exist)

- T1–T5, each in the three variants, VGG-19 and ViT, `k_shots: [20, 100, null]`, 3 seeds.
- The regressor stages reuse the encoders of B6 (same workspace, `exist-ok`).
- Then the reserve, in its order, while the time box allows.

## B8: the comparisons and the marks (about 15 minutes, after B6 and B7, and once after seed 0)

**`Compare_SelfVP.ipynb`:** all cells, all estimators.

**`Compare_Transfers.ipynb`:** for each transfer, each K and each target variant, on the same target frames, the rows:
- `mean`, `median`;
- `R1-vgg19`, `R1-vit`;
- `B4-*`;
- `own-*` (the upper reference);
- `transfer-*` (original source), `transfer-seg-*` (segmented source).

**The marks:**
- **SUCCESS** if below the better R1 on the same target frames, in the mean and in every seed. It appears:
  - in large red bold letters above the bar in every figure (matplotlib `color="red"`, `fontweight="bold"`, `fontsize=16`);
  - as a column `success` in `summary.csv`;
  - in the printed markdown summary as `<span style="color:red; font-size:150%"><b>SUCCESS</b></span>`.
- **"near"**, in grey, if below R1 in the mean only.
- A segmented → segmented cell is compared with R1 on the segmented target frames. The summary also says whether it beats the best R1 of both target variants.

**The figures:**
- one per transfer, at K = 100 and with all frames;
- one summary of transfer over R1 for all cells, with the success line at 1.

## B9: the end of the night (06:30)

- Render the final report: the verdict at the top.
- Copy the key figures and the executed comparison notebooks into the paper repository (`results/night_2026-12-08/`, through LFS).
- Commit the report and the figures in the paper repository, and the code fixes in BerryPicker. Push if the session has the user's approval.
- Leave no process running except the ones the report lists, with their PIDs.

## Files

| Where | What | New or changed |
|---|---|---|
| this directory | `PLAN-Norris.md` | new |
| this directory | `selfvp_flow.py` (transfers, R1, B4, segmentation variants, `pending_only`, rule 2), `Flow_SelfVisualProprioception.ipynb`, `Compare_SelfVP.ipynb` | change |
| this directory | `Compare_Transfers.ipynb`, `night_journal.py`, `segmentation_choice.yaml`, `build_segmented_packs.py`, their tests | new |
| this directory | `segmentation_study.py`, `contact_sheet.py`, `ranges.py`, `make_level_runs.py` (the new robots, the settings paths, the three variants) | change |
| `_2026_12_07_lerobot_import/` | support for unnamed motors and episode selection, if the new datasets need it | change |
| `src/sensorprocessing/helper_training_data.py` | `training_frames` for B4 | small change |
| `data/expruns/transfer_datasets/proprio_transfer_norris.yaml`, `data/expruns/robot_levels/` | the configurations and level runs of the new robots | new |
| `data/expruns/selfvp_transfer_compare/` | the defaults of the transfer comparison | new |
| `<demopacks_path>/ProprioTransfer/` on Norris | the new packs, the `-seg` packs, the README | new, change |
| paper repository `results/` | `NIGHT-REPORT-2026-12-08.md`, `night_2026-12-08/` | new |

## Open points

- **The machine name.** "Morris" in the request is taken to be Norris (`norris@193.226.17.131`).
- **The success margin** is zero over R1, in every seed, until the authors fix one.
- **The UR5 state** may be a pose, not joints. Then T5 moves to the reserve, and ViperX → Franka takes its place.
- **Not in this night:**
  - L3 for the Franka, the G1, the SO-101, the Koch and the ViperX (forward kinematics);
  - the many-source encoder with an L3 head;
  - the VAE-GAN control for the G1.
