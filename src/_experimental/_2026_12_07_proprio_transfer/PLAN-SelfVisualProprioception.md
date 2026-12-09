# Plan: self visual proprioception, for every robot, configuration and representation level

**Status:** implemented (2026-12-07); the smoke test passed on szenes (`BerryPicker-Flows/SelfVP_smoke_00`). The full runs are planned for Norris in `PLAN-Norris.md`.

**Goal.** For each robot, each camera configuration and each representation level of the ProprioTransfer redesign (L0 motor commands, L1 joint angles, L2 IK parameters, L3 end-effector pose; `design/historic/DESIGN-RedesignedPaper-Cluj-2026-12.md` in the paper repository), train visual proprioception on the robot itself and measure the error along every dimension of that representation. Four estimators are compared:

| Estimator | What it is |
|---|---|
| `mean` | predicts the mean of the training labels (baseline B2) |
| `median` | predicts the median of the training labels (baseline B2, median variant) |
| `vgg19-128` | the proprioception-tuned VGG-19 of our earlier papers: `sensorprocessing_propriotuned_cnn`, `VGG19ProprioTunedRegression`, frozen features, latent 128 (as `vgg19_128.yaml`), then the 64-64 MLP regressor |
| `vit-128` | the proprioception-tuned ViT of the earlier papers: `sensorprocessing_propriotuned_Vit`, latent 128 (as `vit_base_128.yaml`), then the same regressor |

"Self" means that the encoder, the regressor and the test all use the same robot, configuration and level. This is the upper reference (the target's own encoder) of the redesign, and B2 at every level. It also answers the question of the whiteboard: in which representation is visual proprioception easiest, and does it matter?

The work is one ExpRunFlow flow, `Flow_SelfVisualProprioception.ipynb`, built like the transfer flows: a generator class writes the exp/runs into the flow workspace and returns the flow entries, and the flow runs them fail-fast and reports.

## The matrix

**Configurations** (a pack and a camera; the packs are those of `<demopacks_path>/ProprioTransfer`):

| Config | Pack | Camera | Levels |
|---|---|---|---|
| `al5d-real` | `random-both-cameras-video` | `dev2` | L0 (6), L1 (5), L2 (6), L3 (7) |
| `al5d-oct-sim` | `al5d-simandreal-random-video` | `dev039` (simulator) | L1 computed (4), L2 (6), L3 (7) |
| `al5d-oct-real` | `al5d-simandreal-random-video` | `devR039` (physical) | L1 computed (4), L2 (6), L3 (7) |
| `panda` | `panda-dream-freeform-shuffled` | `dev000` | L1 (7) |
| `g1` | `g1-left-arm-freeform` | `dev000` | L1 (the 4 joints that move) |
| `hand` | `inspire-hand-freeform-6dof` | `dev000` | L1 (6) |
| `so101-side` | `so101-svla-pickplace` | `side` | L1 (6, LeRobot units) |
| `so101-up` | `so101-svla-pickplace` | `up` | L1 (6, LeRobot units) |

That makes 15 (configuration, level) cells. L3 for the Franka, the G1 and the SO-101 is added when their forward kinematics exists. The Franka's DH parameters are standard, the G1 has a URDF, and the SO-101 MJCF is in Part C of `src/robot/so101/PLAN-LeRobot.md`. Each then adds one cell, with no change to the flow.

**Per cell:** 2 trained encoders (VGG-19, ViT) × `seeds`. The `mean` and `median` baselines come free from the regressor stage. With 3 seeds that is 90 encoder trainings and 90 regressor stages. The flow has a smoke setting: one seed, every 10th frame, one epoch, and a subset of cells.

**The split:** the standard split over the sorted demonstrations, the same everywhere:
- the encoders train on `sp_training` and validate on `sp_validation`;
- the regressors train on `vp_training`;
- the test is `vp_testing`.

Whole demonstrations are kept apart.

## Step 1: each representation level as a robot configuration

The pipeline reads the labels of a frame through a robot exp/run: `position_factory` picks the position class, `action_key` names the recorded key, `JOINTS` the dimensions, and `POS_MIN`/`POS_MAX` the normalization to [0, 1]. A level becomes one robot exp/run.

1. **A generic position class.** `LevelVector` (a `JointPosition` with `ROBOT_NAME = "level_vector"`) is registered in `robot/position_factory.py`. Its exp/run gives `action_key`, `JOINTS`, `POS_MIN`/`POS_MAX`/`POS_DEFAULT`, and a new field `UNITS` (the physical unit of each dimension). This is a small change to the main code; the existing robots are unchanged.
2. **Physical units.** `physical_errors` in `transfer/transfer_data.py` uses `UNITS` when the exp/run has it (RMSE × span, in the unit as recorded). Otherwise it keeps today's rule: AL5D units, or radians converted to degrees.
3. **The computed levels.** `annotate_levels.py` (in this directory) adds the computed levels to the `_action.yaml` of the AL5D packs in `ProprioTransfer/`, as new keys next to the recorded ones:
   - `al5d-l3-ee-pose` (`al5d_ee_pose.ee_pose`: x, y, z in cm, roll, pitch, yaw in degrees, gripper);
   - `al5d-l1-geometric` for the October pack (the geometric IK joint angles).

   The recorded keys are not changed. The pack README records the step. The zip on Norris must be refreshed afterwards.
4. **The robot exp/runs.** `make_level_runs.py` writes one run per (configuration, level) into a new family `robot_levels`, for example `al5d_real_L0`, `al5d_real_L3` and `so101_L1`.
   - `POS_MIN`/`POS_MAX` are the data range of the pack rounded outward, as in the existing Franka and G1 runs. They come from `ranges.load_components`, so the ranges notebook and the flow use the same numbers.
   - Static dimensions (the flags of the ranges notebook) are left out of `JOINTS`, as the G1 run already leaves out its wrist; the run lists them in a comment.
   - The existing robot runs stay as they are. `robot_g1/left_arm` and `robot_franka/panda` are already L1, and they are reused, not duplicated.
5. **The datasets run.** `data/expruns/transfer_datasets/proprio_transfer_<machine>.yaml` lists the configurations: pack (as `ProprioTransfer/<pack>`), camera, and the robot run of each level. One run per machine, as `szenes.yaml`.

Tests:
- `LevelVector` normalization round trip;
- `physical_errors` with `UNITS`;
- `annotate_levels` on a copy of one demonstration (L3 equals `ee_pose`);
- every generated run covers the data of its pack, so `to_normalized_vector` stays in [0, 1].

## Step 2: the median baseline

`Train_TransferRegressor.ipynb` computes the baseline `mean` next to the fitted regressors. Add `median` (`y_train.median(0)`), computed on the same K training frames, with the same per-dimension RMSE rows in `results.csv`. This is a two-line change to the main notebook. Existing results do not change; they gain rows.

The constant baselines are also in `ranges.py`, on the raw values. The flow's numbers are on the normalized labels and in physical units, through the same regressor stage as the encoders, so the four estimators are compared on exactly the same test frames.

## Step 3: the generator and the flow

**`selfvp_flow.py`** (this directory), `SelfVPFlow`. It reuses the pattern and helpers of `transfer/transfer_flow.py` (`import_demopack`, `write`, `train`, `flow_entry`), with these generators:
- `vgg19(config, level, seed)`: a `sensorprocessing_propriotuned_cnn` run with the settings of `vgg19_128.yaml`:
  - `VGG19ProprioTunedRegression`, frozen features, latent 128, image 256;
  - `robot_exp: robot_levels`, `robot_run: <config>_<level>`, and `output_size` from that run;
  - `training_data`/`validation_data` from `sp_training`/`sp_validation` of the configuration, with its camera;
  - `seed`, `epochs`.
- `vit(config, level, seed)`: the same with `sensorprocessing_propriotuned_Vit` and the settings of `vit_base_128.yaml`.
- `vp(config, level, estimator, sp, seed)`: a `visual_proprioception_transfer` run with:
  - `sp_experiment`/`sp_run`, the robot run of the level;
  - `training_data` = `vp_training`, `testing_data` = `vp_testing`;
  - `k_shots: [null, 100]`: all frames, and the limited-data setting of the redesign;
  - `regressors: [mlp]`.

  Its `results.csv` holds `mlp`, `mean` and `median` per dimension.
- `compare()`: one `selfvp_compare` run over all VP runs.

The queue is ordered: each encoder before its regressor stage, and the comparison last. Each encoder is trained once per (configuration, level, seed). Run names: `pt_vgg19_128_<config>_<level>_s<seed>`, `pt_vit_128_<config>_<level>_s<seed>`, `selfvp_<estimator>_<config>_<level>_s<seed>`.

**`Flow_SelfVisualProprioception.ipynb`** (this directory). Its parameters are:
- `flow_name`, `datasets_run`, `configs`, `levels`, `seeds`;
- `epochs_sp`, `frame_step`, `regressor_steps`, `k_shots`;
- `creation_style` (`exist-ok` reuses trained encoders).

The families copied into the workspace are those of `transfer_flow.FAMILIES`, plus `robot_levels`, `sensorprocessing_propriotuned_cnn`, `sensorprocessing_propriotuned_Vit` and `selfvp_compare`. It calls `setup_flow`, `SelfVPFlow(...).build()` and `run_flow`, then `display_flow_report`. **`Flow_SelfVisualProprioception_Smoke`** is the same notebook run with the smoke parameters through papermill, as for `Flow_Transfer_Smoke`.

**The comparison**, `Compare_SelfVP.ipynb` (family `selfvp_compare`). It reads every `results.csv` and writes:
- `per_dimension.csv`: per configuration, level, estimator, K and dimension, the RMSE (normalized and physical), as the mean and std over the seeds;
- `summary.csv`: the same averaged over the dimensions of a level;
- **one figure per configuration**, organized like `Ranges.ipynb`: one row per level, one panel per dimension, with the four estimators as bars (with seed error bars), in physical units;
- **one summary figure:** the normalized RMSE of the four estimators for every (configuration, level), grouped by robot. This answers "does the representation matter?";
- the same at K = 100.

## Step 4: the machine and the run

- The flow runs where the packs are: szenes now, and the Linux machine later, through `datasets_run`. The encoder trainings dominate the cost: 30 at one seed, 90 at three.
- First the smoke flow, then the full flow with one seed, then three seeds.
- The results go into the paper repository as a results note (`results/<date>-SelfVP.md`) with the figures regenerated by an analysis script, as for the transfer flows.

## Files

| Where | What | New or changed |
|---|---|---|
| `src/robot/level_vector.py`, `src/robot/position_factory.py` | `LevelVector`, its registration | new, small change |
| `src/visual_proprioception/transfer/transfer_data.py` | `physical_errors` with `UNITS` | small change |
| `src/visual_proprioception/transfer/Train_TransferRegressor.ipynb` | the `median` baseline | small change |
| `data/expruns/robot_levels/` | the level runs | new, generated |
| `data/expruns/transfer_datasets/proprio_transfer_szenes.yaml` | the configurations | new |
| `data/expruns/selfvp_compare/` | the defaults of the comparison | new |
| this directory | `annotate_levels.py`, `make_level_runs.py`, `selfvp_flow.py`, `Flow_SelfVisualProprioception.ipynb`, `Compare_SelfVP.ipynb`, tests | new |
| `data/expruns/DESIGN-Flows.md` | a paragraph on the new flow | change |

## Open points

- **Normalization of L3.** The pose mixes cm and degrees. Each dimension is normalized by its own range, so the normalized RMSE is comparable across levels; the physical RMSE is reported per unit.
- **L0 and L1 of the March AL5D** are the servo commands, not measured angles (the AL5D has no encoders). L0 and L1 differ only by the calibration of each servo, so their results should be close. That is a check on the pipeline.
- **The SO-101 labels** are in LeRobot's normalized units. Degrees need the calibration of that arm, which the dataset does not include.
