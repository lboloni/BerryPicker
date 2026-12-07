# Plan: the ProprioTransfer runs on Norris

**Status:** a plan (2026-12-07). Nothing is run on Norris yet.

**Goal.** On the Norris server:
1. Finish the segmentation of every robot configuration.
2. Build the segmented datasets.
3. Run the full self visual proprioception study, with and without segmentation, for every latent encoder.
4. Run the five transfers between robots that are most likely to succeed (`design/DESIGN-GuessingWhichCouldWork.md` in the paper repository).
5. Compare everything and mark the transfers that meet the success criterion.

Every full run is preceded by a smoke test on Norris that checks the configuration and the data.

**Builds on:**
- `PLAN-SelfVisualProprioception.md`: the self flow, implemented, with the smoke test passed on szenes on 2026-12-07;
- `segmentation_study.py` and `Segmentation_ContactSheets.ipynb`: the segmentation study, run on szenes for `al5d-real` and `al5d-oct-sim` only;
- `design/DESIGN-RedesignedPaper-Cluj-2026-12.md` (the baselines B1–B4 and the protocol) and `design/DESIGN-GuessingWhichCouldWork.md` (the transfers), both in the paper repository.

**The machine.**
- `ssh -p 112 norris@193.226.17.131`.
- The earlier transfer flows ran there, in `/mnt/vm_external_5TB_2/robi/iros/`, with the conda env `~/anaconda3/envs/berrypick` (Robert's result notes of 2026-11-30).
- The number and type of the GPUs is not yet known. Step 0 records them.

**Rules on Norris** (from the user's global instructions):
- Start each long run with `nohup … &` and record its PID (`echo $! > <run>.pid`).
- Stop a run only by its PID, after `ps -p <pid> -o pid,command`; list child processes with `pgrep -P <pid>`.
- Never `pkill` or `killall`.
- Commit and push directly to `main`, and only when asked.

## Step 0: set up Norris

1. **The code.** Clone or pull BerryPicker and ExpRunFlow into `~/WORK/` and check out `main`.
2. **The environment.** Use the existing `berrypick` conda env if it imports BerryPicker's requirements. Otherwise use the venv made by BerryPicker's install script (`src/install/INSTALL.md`). Do not make a third environment. Install into that environment what is missing:
   - `ultralytics` (SAM 3.1 and the YOLO26 students; szenes has 8.4.24);
   - `av` (the LeRobot importer);
   - `papermill`, `nbformat`, `opencv-python`, `pandas`.

   Record the versions in the results note.
3. **The settings.** A machine settings file `settings-norris.yaml`, with:
   - `demopacks_path` (e.g. `/mnt/vm_external_5TB_2/robi/iros/BerryPicker-Demopacks`);
   - `flows_path` (e.g. `/mnt/vm_external_5TB_2/robi/iros/BerryPicker-Flows_proprio_transfer`);
   - `segmentation_models_path` (new, below);
   - `sam3_checkpoint` (new, below);
   - the CUDA device.

   Point `~/.config/BerryPicker/mainsettings.yaml` at it. Keep a copy next to the other machine settings in `Lotzi-ActivityReports/Projects/2-Continuous/CODE-BerryPicker/settings/`.
4. **The data.** Upload from szenes:
   - **The packs.** Upload them as a new zip of `ProprioTransfer/` with minimal compression. The zip made on 2026-12-07 and copied to `BerryPicker-Flows_latent_study/` predates the annotation of the AL5D packs (the keys `al5d-l3-ee-pose` and `al5d-l1-geometric`), so it must not be used. Unzip it into `<demopacks_path>/ProprioTransfer/`.
   - **The SAM 3.1 checkpoint** `BerryPicker-data-external/sam3/sam3.1_multiplex.pt`.
   - **The AL5D segmentation students** of the pilot: `RobotSegmentation_pilot/models/unet_sam3_dev2/best` and `…/yolo26_pre_sam3_dev2/best` (`config.json` and `weights.pt`).
5. **Check** (record the output in the results note):
   - `nvidia-smi`;
   - `python -c "import torch; print(torch.cuda.is_available(), torch.cuda.device_count())"`;
   - the six packs, their demonstration counts and frame counts against `ProprioTransfer/README.md`;
   - one `_action.yaml` of each AL5D pack contains `al5d-l3-ee-pose`.

**Code changes before Step 1** (on szenes, committed, then pulled on Norris):
- `segmentation_study.py` reads the pilot models and the SAM 3.1 checkpoint from the settings (`segmentation_models_path`, `sam3_checkpoint`) instead of the szenes paths written in the module.
- `segmentation_study.py` picks the device it finds (CUDA, MPS, CPU) for the VGG-19 features.

## Step 1: smoke tests on Norris

Each must pass before the matching full run. A failure is debugged on Norris, fixed in the code, committed, and the smoke test is repeated.

1. **The unit tests:**
   - `pytest src/_experimental/_2026_12_07_proprio_transfer`;
   - the tests of the robot segmentation, `src/test/_experimental/_2026_11_robot_segmentation`.

   `test_selfvp.py` also checks that the level runs cover the packs on Norris. This is the check that the data arrived intact.
2. **The self flow:** `Flow_SelfVisualProprioception.ipynb` with the smoke parameters of szenes:
   - `al5d-real` L0, L1 and L3, `g1`, `so101-side`;
   - one seed, one epoch, one demonstration per encoder, every 10th frame, 50 regressor steps.

   The datasets run is `proprio_transfer_norris`. It must give 21 stages and the comparison figures. Compare the numbers with the szenes smoke run (`BerryPicker-Flows/SelfVP_smoke_00` on szenes). They should be close but not identical: CUDA and MPS differ.
3. **The segmentation:** `segmentation_study.py` on one configuration, with `FRAMES` reduced to 20 per group. It must give masks for all four methods and print the time per frame on Norris.
4. **The segmented pack** (Step 3): build it for one demonstration of `g1`. Check that the frame count, `_action.yaml` and the camera video match the original.
5. **The new flow parts** (Steps 4–5): the smoke parameters with `segmentation: [false, true]`, the estimators R1 and B4, and one transfer (`so101-side → so101-up`).

**Timing.** Record the minutes per stage of each kind (VGG-19 encoder, ViT encoder, regressor stage, SAM 3.1 per frame). Use them to set `epochs_sp` and the number of parallel workers of `run_flow` (`workers`, one per GPU) for the full runs. Write the estimate into the results note before starting.

## Step 2: finish the segmentation study

- **Run** `segmentation_study.py` on all eight configurations, and add `al5d-real-dev3`, the second camera of the March pack, needed for transfer T2. This is 750 frames per configuration and four segmenters.
- **Execute** `Segmentation_ContactSheets.ipynb` on all of them in place.
- **Write the assessment cell** at the end of the notebook. For each robot:
  - is the segmentation good? Look at the sheets, the IoU with SAM 3.1, and the empty and full masks;
  - is it useful? Compare it with the original frames for the robot itself, and for sim-to-real (`al5d-oct-sim ↔ al5d-oct-real`).

**The choice of segmenter per configuration**, written to `segmentation_choice.yaml` in this directory:

| Configuration | Default | Reason |
|---|---|---|
| AL5D (all views) | `yolo_al5d` | trained on the AL5D. On szenes its IoU with SAM 3.1 is 0.66 on both views; it is 40× faster, and it keeps the base and the board, which SAM 3.1 drops |
| Franka, G1, hand, SO-101 | `sam3` | the AL5D students are not trained on these robots; the median background needs a static scene |

- **Empty SAM 3.1 masks** (7% of the frames on szenes) are replaced by the mask of the nearest earlier frame of the same demonstration.
- **When the study contradicts a default,** the choice follows the study and the reason is written in the yaml. Examples: a student that also works on another robot, or SAM 3.1 empty on more than 10% of a configuration's frames.

## Step 3: the segmented datasets

**New script `build_segmented_packs.py`** (this directory). For every configuration and its chosen segmenter, it writes a pack `<demopacks_path>/ProprioTransfer/<pack>-seg`:
- the same demonstrations and `_action.yaml`, copied unchanged;
- for the camera of the configuration, the video with the background set to white (`segmented_demo.apply_white_background`), written with BerryPicker's `move_to_video` code path, as the original packs;
- the masks, `masks_<camera>.npz` per demonstration, so that other fills (gray, silhouette, background swap) can be made later without segmenting again;
- `<pack>-seg.yaml`, the pack description with a `segmentation` entry: the segmenter, its checkpoint, the empty-mask fill and the date.

**Notes:**
- Two configurations share the October AL5D pack (`dev039`, `devR039`), and two share the March pack (`dev2`, `dev3`). Each `-seg` pack holds the segmented videos of all the cameras that are used.
- **Cost:** about 33,000 frames in all, of which about 19,000 go through SAM 3.1. Step 1 gives the time per frame on Norris.
- **Check:** a contact sheet of original against segmented for every `-seg` pack (`segmented_demo.save_white_bg_preview`), and the frame count of every video.
- **The README.** `ProprioTransfer/README.md` gets a section on the `-seg` packs.

**The datasets run** `data/expruns/transfer_datasets/proprio_transfer_norris.yaml`:
- the configurations of `proprio_transfer_szenes.yaml`;
- `al5d-real-dev3`, the March pack with camera `dev3` and levels L0–L3, using the same `robot_levels` runs as `al5d-real`;
- for each configuration `<config>`, a configuration `<config>-seg` with the `-seg` pack and the same camera and levels.

## Step 4: the full self study, with and without segmentation

**Extensions of `selfvp_flow.py`**, `Flow_SelfVisualProprioception.ipynb` and `Compare_SelfVP.ipynb`:
1. **`segmentation: [false, true]`** runs every cell on `<config>` and on `<config>-seg`.
2. **B3, the generic encoder with a random projection** (R1): the runs `rp_vgg19_pool4_128_s<seed>` (`sensorprocessing_random_projection_cnn`) and `rp_vit_b_16_128_s<seed>` (`sensorprocessing_transfer_randproj_vit`), as written by `TransferFlow.randproj_cnn`/`randproj_vit`. They need no training, only a regressor stage per cell.
3. **B4, the target's own encoder trained on 100 poses** (`own-k100`): the same VGG-19 and ViT as the own encoder, trained on 100 frames of `sp_training`.
   - The 100 frames are spread over the demonstrations and chosen with the seed. The regressor uses the same 100 frames (`k_shots` includes 100), as the whiteboard defines B4.
   - This needs a small change in the main code. `helper_training_data.load_images_as_proprioception_training` gets an optional `training_frames` (a count) and uses the seed of the run to choose the frames. Its cache file name must include the count.
   - B4 is run for the five transfer targets only (Step 5), to limit the cost.
4. **The estimators** in `Compare_SelfVP.ipynb`, each with and without segmentation:
   - `mean`, `median` (B2);
   - `R1-vgg19`, `R1-vit` (B3);
   - `own-vgg19`, `own-vit` (the encoder trained on all the target's `sp_training`: the upper reference, not a baseline);
   - `B4-vgg19`, `B4-vit`.

**The matrix.**
- 19 (configuration, level) cells: `al5d-real` 4, `al5d-real-dev3` 4, `al5d-oct-sim` 3, `al5d-oct-real` 3, and one each for `panda`, `g1`, `hand`, `so101-side` and `so101-up`.
- Each cell is run on the original and on the segmented frames, with 2 own encoders and 3 seeds: 228 encoder trainings.
- B4 adds 2 × 2 × 3 = 12 per (target, level) cell.
- With `k_shots: [20, 100, null]`.

PLAN-SelfVisualProprioception.md says "20 cells". That count is wrong: without `al5d-real-dev3` there are 15. Correct it there.

**The run:**
- the full flow, `flow_name: ProprioTransfer_norris_00`, with `seeds: [0, 1, 2]`;
- `epochs_sp` as set in Step 1: 10 for VGG-19, as `vgg19_128.yaml`; for the ViT, the smallest number at which its validation loss has levelled off in the smoke timing;
- `workers` equal to the number of GPUs.

The order is one seed first, the first results checked (`summary.csv`, the figures), then seeds 1 and 2 in the same workspace (`exist-ok` reuses the finished stages).

## Step 5: the five transfers

**The transfers**, from `DESIGN-GuessingWhichCouldWork.md`, most likely first:

| # | Source → target | Levels | Why it may work |
|---|---|---|---|
| T1 | `so101-side` → `so101-up` | L1 | the same robot, a new camera |
| T2 | `al5d-real` (`dev2`) → `al5d-real-dev3` | L0–L3 | the same robot, a new camera |
| T3 | `al5d-real` → `so101-side` | L1 | similar arms whose joints correspond one to one |
| T4 | `so101-side` → `al5d-real` | L1 | the reverse of T3 |
| T5 | `al5d-oct-sim` → `al5d-oct-real` | L1, L2, L3 | sim to real on the same robot and motion; segmentation is the expected help |

**What a transfer is.**
- The own encoder of the source (VGG-19 or ViT, trained in Step 4 on the source's `sp_training` at the given level) is frozen.
- The MLP regressor is fitted on the target's `vp_training` at the target's level and tested on the target's `vp_testing`. This is the `vp()` stage of `selfvp_flow.py` with the source's encoder.
- In T3 and T4 the source level is L1 of the other robot. The regressor learns the target's own L1, so no joint map is needed.
- Each transfer is run with K ∈ {20, 100, all} target frames, 3 seeds, with and without segmentation. When segmented, both the source encoder and the target frames are segmented.

**Implementation.**
- A list `transfers` in the flow parameters, `[source config, source level, target config, target level]`.
- `SelfVPFlow.transfer()` writes `selfvp_transfer_<encoder>_<source>_<slevel>_to_<target>_<tlevel>[_seg]_s<seed>`. It reuses the encoder runs of Step 4: the same workspace, with `exist-ok`.
- The target cells of the five transfers get B4 (Step 4).
- **The cost** is small: about 120 regressor stages and 60 B4 encoders.

## Step 6: the comparison and the success marks

**New notebook `Compare_Transfers.ipynb`** (family `selfvp_transfer_compare`). For each transfer, each target level and each K, it compares, on the same test frames:

| Row | What |
|---|---|
| mean, median | B2 |
| R1-vgg19, R1-vit | B3, the generic encoders with a random projection |
| B4-vgg19, B4-vit | the target's own encoder trained on 100 poses |
| own-vgg19, own-vit | the target's own encoder trained on all its data: the upper reference. We do not expect a transfer to beat it |
| transfer-vgg19, transfer-vit | the source's encoder, frozen |

Each row is reported with and without segmentation, as the normalized RMSE averaged over the dimensions (mean and std over the seeds), with the physical error per dimension in `per_dimension.csv`.

**The success criterion.** A transfer cell (transfer, encoder, segmentation, level, K) is a **success** if it beats the generic encoding. Its RMSE must be below the better of `R1-vgg19` and `R1-vit`:
- in the mean over the seeds;
- in every seed;
- with the R1 taken over both variants, original and segmented. Segmentation alone must not count as a transfer success.

This is the protocol of the redesign, with the margin left at zero until the authors set one. Beating B4 is reported next to it, but it is not required for the mark.

**The marks:**
- in every figure, the bar of a successful transfer cell carries **"SUCCESS"** in large red bold letters (matplotlib `color="red"`, `fontweight="bold"`, `fontsize=16`) above it;
- in `summary.csv`, a column `success`;
- in the markdown summary that the notebook prints, the cell as `<span style="color:red; font-size:150%"><b>SUCCESS</b></span>`;
- a cell that beats R1 in the mean but not in every seed is marked "near" in grey, not red.

**The figures:**
- one per transfer: the rows above as bars, at K = 100 (the setting of the redesign) and with all frames;
- one summary: transfer RMSE divided by R1 RMSE for every transfer cell, with the success line at 1.

## Step 7: report

- **The results note** `results/<date>-ProprioTransfer-Norris.md` in the paper repository, with:
  - the setup of Step 0 (versions, GPUs, timing);
  - the segmentation assessment of Step 2;
  - the self study of Step 4;
  - the transfers and their marks of Step 6.
- **The figures** are regenerated by an analysis script in the paper repository (`analysis/proprio_transfer_norris/make_figures.py`) from the CSV files copied back from Norris, as for the earlier flows.
- **The redesign document** gets an update of "Where we stand".

## Files

| Where | What | New or changed |
|---|---|---|
| this directory | `PLAN-Norris.md` | new |
| this directory | `segmentation_study.py` (paths from the settings, CUDA) | change |
| this directory | `segmentation_choice.yaml`, `build_segmented_packs.py` | new |
| this directory | `selfvp_flow.py` (segmentation, R1, B4, transfers), `Flow_SelfVisualProprioception.ipynb`, `Compare_SelfVP.ipynb` | change |
| this directory | `Compare_Transfers.ipynb`, tests of the new parts | new |
| `src/sensorprocessing/helper_training_data.py` | `training_frames` for B4 | small change |
| `data/expruns/transfer_datasets/proprio_transfer_norris.yaml` | the configurations on Norris, with `-seg` and `al5d-real-dev3` | new |
| `data/expruns/selfvp_transfer_compare/` | the defaults of the transfer comparison | new |
| `CODE-BerryPicker/settings/settings-norris.yaml` (ActivityReports) | the machine settings | new |
| `<demopacks_path>/ProprioTransfer/README.md` on both machines | the `-seg` packs | change |

## Open points

- **The machine name.** This plan assumes "Morris" in the request is Norris, the server of the scp command (`norris@193.226.17.131`).
- **The GPUs and the free disk** on Norris decide `workers` and whether the `-seg` packs go next to the originals.
- **Not yet in the matrix:**
  - L3 for the Franka, the G1 and the SO-101 (no forward kinematics yet). Guess 4 of the design note (many sources with an L3 head) waits for it;
  - the VAE-GAN control of guess 5.
- **The success margin.** The redesign asks for a margin larger than the seed spread, agreed before the search. Until the authors fix it, the mark uses zero margin and every seed.
