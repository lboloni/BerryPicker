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

## Before the night, on szenes: push (no runs, no copies of models)

1. Commit and push BerryPicker, ExpRunFlow and the paper repository (this plan, the code of 2026-12-07).
2. **The packs are already on Norris:** `ProprioTransfer-demopacks-2026-12-07.zip` was copied to `/mnt/vm_external_5TB_2/robi/iros/BerryPicker-Flows_latent_study/`. It predates the annotation of the AL5D packs, which B0 redoes.
3. **Nothing else is copied.** Norris obtains the models itself:
   - **the SAM 3.1 checkpoint** `sam3.1_multiplex.pt` (3.3 GB) is downloaded from Hugging Face, `facebook/sam3.1` (https://huggingface.co/facebook/sam3.1). The repository is gated: the Hugging Face account of the token on Norris must have accepted its license. The access check below tests this;
   - **the AL5D segmentation students** (U-Net and YOLO26, trained on SAM 3.1 labels of the AL5D camera `dev2`) are retrained on Norris with the pilot's workflow (B4a);
   - **the pretrained backbones** (VGG-19, ViT-B/16 from torchvision; YOLO26 from Ultralytics) are downloaded on first use.

## First on Norris: check the access (about 15 minutes)

Before anything else, the session on Norris checks that it can reach everything the night needs:

```bash
cd ~/WORK/BerryPicker/src/_experimental/_2026_12_07_proprio_transfer
python check_access.py --out <flows_path>/ProprioTransfer_norris_00 --repos ~/WORK
```

`check_access.py` writes a table (and `check_access.json`), with the remedy of each failure. The checks:

| Check | What is tested | Blocking | If it fails |
|---|---|---|---|
| GitHub, read | `git ls-remote` of https://github.com/lboloni/BerryPicker, https://github.com/lboloni/ExpRunFlow, https://github.com/lboloni/paper-RAS2027-ProprioTransfer | yes | fix the network or the credentials |
| GitHub, push | `git push --dry-run` in each clone | no | commit on Norris; push from szenes in the morning |
| Python packages | `torch`, `torchvision`, `ultralytics`, `av`, `huggingface_hub`, `papermill`, `nbformat`, `pyarrow`, `cv2`, `pandas`, `yaml`, `matplotlib` | yes | install into the BerryPicker environment |
| GPU | `torch.cuda.is_available()`, the number and type of GPUs | yes | the night needs a GPU |
| The pack zip | `/mnt/vm_external_5TB_2/robi/iros/BerryPicker-Flows_latent_study/ProprioTransfer-demopacks-2026-12-07.zip` | yes | copy it again from szenes |
| Free disk | at least 100 GB where the zip is | yes | free space, or another disk for `flows_path` |
| Hugging Face datasets | `meta/info.json` of `lerobot/koch_pick_place_5_lego`, `lerobot/aloha_static_coffee`, `lerobot/berkeley_autolab_ur5`, `lerobot/svla_so101_pickplace` (all public, all v3.0) | yes | the network to huggingface.co |
| Hugging Face token | `HfApi().whoami()` | no | `huggingface-cli login` |
| SAM 3.1 (gated) | `config.json` of https://huggingface.co/facebook/sam3.1 | no | accept the license on the Hugging Face page with the token's account. Until then, the fallback of B4a |
| PyTorch weights | the URLs of `VGG19_Weights.DEFAULT` and `ViT_B_16_Weights.DEFAULT` on download.pytorch.org | yes | the network |
| Ultralytics assets | downloads `yolo26n-seg.pt` (GitHub releases of ultralytics/assets) | no | train the YOLO26 students from scratch (`yolo26n-seg.yaml`) |
| PyPI | https://pypi.org/simple/ultralytics/ | no | use the packages the environment has |

- **The result** goes into the journal as the first line of the night.
- **A blocking failure** that the remedy cannot fix within 30 minutes stops the night. The report then says why, and what is needed.
- **A non-blocking failure** switches to its fallback, which the report names.

**Builds on:**
- `PLAN-SelfVisualProprioception.md`: the self flow, implemented, smoke test passed on szenes;
- `segmentation_study.py`, `Segmentation_ContactSheets.ipynb`: the segmentation study, run on szenes for `al5d-real` and `al5d-oct-sim`;
- `_2026_12_07_lerobot_import/`: the importer of LeRobot datasets, used for the SO-101;
- in the paper repository: `design/historic/DESIGN-RedesignedPaper-Cluj-2026-12.md` (the baselines B1–B4 and the protocol) and `design/historic/DESIGN-GuessingWhichCouldWork.md` (which transfers could work).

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

Checked on Hugging Face on 2026-12-07, from szenes: the file lists, the sizes, and the labels from `meta/info.json` and the data files. All three are LeRobot datasets of codebase version v3.0, the format of the SO-101 import, so `_2026_12_07_lerobot_import` reads them. The importer was fixed the same day for them:
- `LeRobotDataset.names` reads joint names given as a dict (`{"motors": [...]}`);
- `download(repo_id, local_dir, cameras=[...])` downloads only the cameras that are used, with the metadata and the data files.

| | Koch v1.1 | ViperX 300 (ALOHA, left arm) | UR5 |
|---|---|---|---|
| **Dataset** | `lerobot/koch_pick_place_5_lego` | `lerobot/aloha_static_coffee` | `lerobot/berkeley_autolab_ur5` |
| **URL** | https://huggingface.co/datasets/lerobot/koch_pick_place_5_lego | https://huggingface.co/datasets/lerobot/aloha_static_coffee | https://huggingface.co/datasets/lerobot/berkeley_autolab_ur5 |
| **Access** | public | public | public |
| **Episodes, frames, fps** | 50, 37,972, 30 | 50, 55,000 (1,100 per episode), 50 | 1,000, 97,939 (about 98 per episode), 5 |
| **State** (`observation.state`) | 6 values `motor_0`…`motor_5`: shoulder pan, shoulder lift, elbow, wrist flex, wrist roll, gripper, **in degrees** (wrist roll −265…22) | 14 named joints, **in radians**. The labels are the 7 of the left arm: `left_waist`, `left_shoulder`, `left_elbow`, `left_forearm_roll`, `left_wrist_angle`, `left_wrist_rotate`, `left_gripper` | 8 values `motor_0`…`motor_7`: **the end-effector pose**, x, y, z in metres (0.20…0.66, −0.28…0.39, −0.21…0.21), a unit quaternion (4 values, all in one hemisphere), the gripper (0 or 1). **No joint angles.** |
| **Level** | L1 | L1 | **L3 only** |
| **Cameras to download** | `observation.images.laptop`, `observation.images.phone` | `observation.images.cam_high`, `observation.images.cam_low` (not the wrist cameras) | `observation.images.image` (not `image_with_depth`, not `hand_image`) |
| **Download size** | 2.1 GB (both cameras) | about 0.9 GB (of 1.57 GB) | about 5 GB (of 15.5 GB; the selected camera has 26 video files) |
| **Import** | 50 episodes at 10 fps, both cameras | 25 episodes at 10 fps (every fifth frame), both cameras | 50 episodes spread over the dataset (every 20th), at the recorded 5 fps |
| **Pack** | `koch-pickplace-lego` | `aloha-static-coffee-left` | `ur5-berkeley-autolab` |
| **Level run** | `koch_L1` (unit `deg`) | `aloha_left_L1` (unit `rad`) | `ur5_L3` (`m` for x, y, z; none for the quaternion and the gripper) |
| **Configurations** | `koch-laptop`, `koch-phone` | `aloha-high`, `aloha-low` | `ur5` |

**The import of each:**
- **Downloads:** into `<flows_path>/downloads/<dataset>` with `download(repo_id, local_dir, cameras=[...])`. They are deleted after the pack has passed its check.
- **The size** is comparable to the other packs: about 3,000–5,000 frames, whole episodes as demonstrations, the frames at rest dropped (`min_change`), 256 px, stored as video with BerryPicker's `move_to_video`.
- **The Koch** joint names are written as `shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, `gripper`, the order of the SO-101 and of LeRobot's Koch configuration. The mapping is recorded in the pack yaml. Check it on the contact sheet: the first joint must turn the arm about the vertical axis.
- **ALOHA:**
  - both arms are in the images, so the encoder sees the right arm as part of the scene;
  - if the left arm is hidden in many `cam_high` frames, `aloha-low` is the configuration used in the transfers.
- **The UR5:**
  - it is the first robot with a *recorded* L3. It is used only at L3;
  - the quaternion is regressed as its four components. The pack yaml records that all quaternions lie in one hemisphere, so there is no sign ambiguity.

**Where they appear:**
- **packs:** `<demopacks_path>/ProprioTransfer/<pack>`, each with its `<pack>.yaml`, and a row in the README of the packs;
- **level runs:** `make_level_runs.LEVEL_RUNS`;
- **contact sheets and ranges:** entries in `contact_sheet.ROBOTS`, and the units `deg`, `rad`, `m` in `ranges.TOLERANCE` (`m`: 0.002);
- **the datasets run:** the configurations above;
- **the self study, the segmentation study and the transfers**, below.

## Which transfers are most likely to work

The robots form two families:
- **Small servo arms with 5 joints and a gripper:** AL5D, SO-101, Koch.
  - The SO-100/101 is a descendant of the Koch, and LeRobot records both the same way: a fixed camera on a table, the same pick-and-place tasks.
  - The SO-101 and Koch joints have the same order and meaning (shoulder pan, shoulder lift, elbow, wrist flex, wrist roll, gripper), and the AL5D's correspond to them.
- **Larger arms with 6 or 7 joints:** ViperX 300 (6 joints with a forearm roll, plus gripper), UR5 (6), Franka (7), G1 arm (7, simulated).
  - The ViperX and the UR5 have similar chains: base, shoulder, elbow, then three wrist rotations.
  - The Franka adds a redundant joint.
  - The UR5 dataset records only the end-effector pose, so it can be a target only at L3.

The transfers, ranked by the reasoning of `DESIGN-GuessingWhichCouldWork.md` (shared appearance, shared labels, varied source data, something ImageNet features lack):

| Rank | Source → target | Level | Why |
|---|---|---|---|
| T1 | Koch → SO-101 (`side`) | L1 | the closest embodiments of all: one design lineage, the same joints, the same recording practice |
| T2 | SO-101 (`side`) → Koch | L1 | the reverse of T1 |
| T3 | AL5D (`dev2`) → SO-101 (`side`) | L1 | similar small arms with corresponding joints, different makers and scenes |
| T4 | SO-101 (`side`) → AL5D (`dev2`) | L1 | the reverse of T3 |
| T5 | ViperX (ALOHA) → Franka | L1 | the two real larger arms with joint labels. ViperX → UR5 would be closer, but the UR5 data has no joints |

**Reserve,** run in this order if the night has time left:
- AL5D (`dev2`, L3) → UR5 (L3): the first transfer at the end-effector level. The AL5D L3 is computed (`al5d_ee_pose`), the UR5 L3 recorded;
- Koch → AL5D;
- AL5D simulator (`dev039`) → SO-101;
- G1 → Franka.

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
   - `segmentation_models_path`: `<flows_path>/segmentation_models`;
   - `sam3_checkpoint`: `<segmentation_models_path>/sam3.1_multiplex.pt`;
   - the CUDA device.

   Point `~/.config/BerryPicker/mainsettings.yaml` at it.
4. **The packs.**
   - Unzip `/mnt/vm_external_5TB_2/robi/iros/BerryPicker-Flows_latent_study/ProprioTransfer-demopacks-2026-12-07.zip` into `<demopacks_path>`. The zip contains the directory `ProprioTransfer/` with the six packs. Each pack has its description `<pack>/<pack>.yaml`.
   - The zip predates the annotation of the AL5D packs. Run `annotate_levels.py`. It adds `al5d-l3-ee-pose` and `al5d-l1-geometric` and takes about a minute.
   - Then check that the level runs in the repository cover the packs (`test_selfvp.py`).
5. **The SAM 3.1 checkpoint**, if the access check passed:
   ```python
   from huggingface_hub import hf_hub_download
   hf_hub_download("facebook/sam3.1", "sam3.1_multiplex.pt", local_dir="<segmentation_models_path>")
   ```
   It is 3.3 GB. Check the size, and load it once with `SAM3DirectSegmenter` on one AL5D frame.
6. **Acceptance:**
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
4. **The UR5 labels:** check that they are as found on 2026-12-07: x, y, z, a unit quaternion and the gripper. Write this into the pack README. If they differ, stop the UR5 import and write the finding into the journal.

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

## B4a: retrain the AL5D segmentation students (about 1 hour, before B4)

The students of the pilot are not copied; they are retrained on Norris with the pilot's workflow (`_2026_11_robot_segmentation/README.md`), on the March AL5D pack, camera `dev2`:

```bash
cd ~/WORK/BerryPicker
PACK=<demopacks_path>/ProprioTransfer/random-both-cameras-video
OUT=<segmentation_models_path>/al5d_dev2
PY=<python of the BerryPicker environment>
PYTHONPATH=src $PY -m _experimental._2026_11_robot_segmentation.cli inventory --pack-path "$PACK" --result-dir "$OUT" --cameras dev2 --extract-eval
PYTHONPATH=src $PY -m _experimental._2026_11_robot_segmentation.cli baseline --pack-path "$PACK" --result-dir "$OUT" --camera dev2 --split "$OUT/split.json"
PYTHONPATH=src $PY -m _experimental._2026_11_robot_segmentation.cli label --pack-path "$PACK" --result-dir "$OUT" --teacher sam3 \
    --sam3-ckpt <sam3_checkpoint> --camera dev2 --split "$OUT/split.json"
PYTHONPATH=src $PY -m _experimental._2026_11_robot_segmentation.cli train --pack-path "$PACK" --result-dir "$OUT" --teacher sam3 \
    --arch unet --camera dev2 --split "$OUT/split.json"
PYTHONPATH=src $PY -m _experimental._2026_11_robot_segmentation.cli train --pack-path "$PACK" --result-dir "$OUT" --teacher sam3 \
    --arch yolo26_semantic --weights yolo26n-seg.pt --camera dev2 --split "$OUT/split.json"
```

- **The results:** the students are in `$OUT/models/unet_sam3_dev2/best` and `$OUT/models/yolo26_semantic_sam3_dev2/best`. `segmentation_study.py` finds them through the settings key `segmentation_models_path` (as the segmenters `unet_al5d` and `yolo_al5d`), and the checkpoint through `sam3_checkpoint`.
- **Acceptance:** on the validation frames of the pilot's split, the IoU with the SAM 3.1 labels is at least 0.6. The pilot students reached 0.66–0.68 against SAM 3.1 on szenes.
- **Fallback without SAM 3.1** (the gated checkpoint is not accessible):
  - train the students on the motion teacher instead (`--teacher motion`), as the pilot also did;
  - segment the other robots with the median background only;
  - drop the real-time students of the other robots (their teacher is SAM 3.1);
  - for those targets, run only original → original and segmented → original.

  The report says so first.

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
  - for the SO-101, the Koch, the ViperX, the UR5 and the Franka, a YOLO26 student trained on SAM 3.1 labels of their `sp_training` frames only, with the commands of B4a (`label --teacher sam3`, `train --arch yolo26_semantic`), with the pack and camera of the robot;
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
| this directory | `check_access.py` (the access check; written on 2026-12-07) | new |
| this directory | `Compare_Transfers.ipynb`, `night_journal.py`, `segmentation_choice.yaml`, `build_segmented_packs.py`, their tests | new |
| this directory | `segmentation_study.py`, `contact_sheet.py`, `ranges.py`, `make_level_runs.py` (the new robots, the settings paths, the three variants) | change |
| `_2026_12_07_lerobot_import/` | joint names given as a dict, downloads of selected cameras (both done on 2026-12-07); episode selection, if needed | change |
| `src/sensorprocessing/helper_training_data.py` | `training_frames` for B4 | small change |
| `data/expruns/transfer_datasets/proprio_transfer_norris.yaml`, `data/expruns/robot_levels/` | the configurations and level runs of the new robots | new |
| `data/expruns/selfvp_transfer_compare/` | the defaults of the transfer comparison | new |
| `<demopacks_path>/ProprioTransfer/` on Norris | the new packs, the `-seg` packs, the README | new, change |
| paper repository `results/` | `NIGHT-REPORT-2026-12-08.md`, `night_2026-12-08/` | new |

## Open points

- **The machine name.** "Morris" in the request is taken to be Norris (`norris@193.226.17.131`).
- **The success margin** is zero over R1, in every seed, until the authors fix one.
- **The UR5 state** is a pose, not joints (checked on 2026-12-07). The UR5 is therefore an L3 robot only.
- **Not in this night:**
  - L3 for the Franka, the G1, the SO-101, the Koch and the ViperX (forward kinematics);
  - the many-source encoder with an L3 head;
  - the VAE-GAN control for the G1.
