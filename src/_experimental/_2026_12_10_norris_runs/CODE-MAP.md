# CODE-MAP: the names of the committed code that PLAN-Norris-2026-12-09 builds on

**Written by:** phase 0, step 9, on 2026-12-09, from BerryPicker `9b21a1b` and the night's workspace `ProprioTransfer_norris_01`. Every work item of phase 1 uses these names.

Paths below are relative to `src/`. `selfvp_flow.py` and the notebooks without a folder are in `_experimental/_2026_12_07_proprio_transfer/`.

## The configurations and the dataset variants

| What | Where | How it is used |
|---|---|---|
| The configurations | `data/expruns/transfer_datasets/proprio_transfer_norris.yaml`, `configs` | A configuration is `pack` (relative to `demopacks_path`), `camera`, and `levels` (level → `[robot_levels, <run>]`). `SelfVPFlow.__init__` reads it through `Config().get_experiment("transfer_datasets", datasets_run)`. |
| A dataset variant selects a pack | the same file | A variant is a configuration of its own, with another pack and camera. The night's `-seg` variant: `pack: ProprioTransfer/<pack>-seg`, `camera: <camera>_offline`. The `-segrt` variant: the same pack, `camera: <camera>_realtime`. The `-segmented`, `-extended`, `-exthidden` and `-background` variants of W8 are added the same way. |
| The variant suffix | `selfvp_flow.base_config(name)` | Strips `-segrt` or `-seg` to give the configuration on the original frames. Used by the rules of `transfer()` and by `Compare_Transfers.ipynb` to find the R1 of the same target. |
| The robot of a configuration | `name.split("-")[0]` in `SelfVPFlow.transfer` | Two configurations are the same robot when their first word is the same (`so101-side`, `so101-up`). |
| The split groups | `SelfVPFlow.import_packs`, `demonstration.demopack.import_demopack(path, group_chooser_sp_vp_standard)` | Groups of sorted demonstrations: `sp_training` (first 40 %), `sp_validation`, `vp_training` (40–80 %), `vp_testing` (last 20 %). `SelfVPFlow.items(name, group, max_demos)` gives the `[pack stem, demonstration, camera]` items; `max_demos` is `sp_max_demos`. |
| The levels | `SelfVPFlow.levels(name)`, parameter `levels` | `levels: null` gives every level of the configuration; a list keeps only those. |

## The stages and their names

| Stage | Function | Family / run name |
|---|---|---|
| Own encoder (frozen recipe) | `SelfVPFlow.encoder(kind, name, level, seed)`, `kind` = `vgg19` or `vit` | `sensorprocessing_propriotuned_cnn/pt_vgg19_128_<config>_<level>_<recipe>_s<seed>`, `sensorprocessing_propriotuned_Vit/pt_vit_128_<config>_<level>_<recipe>_s<seed>`; `<recipe>` = `recipe_name(recipe)` = `e<epochs>_lr<learning rate>_fz<1 or 0>` (W2). `encoder(..., recipe=None)` takes a dict `epochs`, `learning_rate`, `freeze`; `SelfVPFlow.recipe` fills in the default (`epochs_sp`, the learning rate of `VGG19` or `VIT`, frozen). Each run is trained once (`self.trained`). |
| R1 (generic, not trained) | `SelfVPFlow.randproj(kind, seed)`; declared by the flow parameter `r1: [vgg19, vit]` | `sensorprocessing_random_projection_cnn/rp_vgg19_pool4_128_s<seed>` (projection seed 41983 + seed), `sensorprocessing_transfer_randproj_vit/rp_vit_b_16_128_s<seed>` (52817 + seed). Regressor stage `selfvp_r1-<kind>_<config>_<level>_s<seed>`, estimator `R1-<kind>`. |
| B4 (own encoder on 100 frames) | `SelfVPFlow.b4(kind, name, level, seed)`; declared by `b4: [<config>, ...]` | Encoder run `pt_<kind>_128_<config>_<level>_<recipe>_k100_s<seed>` with `training_frames: 100` (`sensorprocessing/helper_training_data.py`); regressor stage `selfvp_b4-<kind>_<config>_<level>_s<seed>`, estimator `B4-<kind>`. |
| Regressor stage | `SelfVPFlow.vp(kind, sp, name, level, seed, estimator, run)` | `visual_proprioception_transfer/selfvp_<kind>_<config>_<level>_s<seed>`; trains on `vp_training`, tests on `vp_testing`; `regressors: [mlp]`, `k_shots`, `frame_step`, `regressor_steps` from the flow. The notebook is `visual_proprioception/transfer/Train_TransferRegressor.ipynb`; it also computes `mean` and `median`. Defaults of the family: `k_shots [5, 10, 20, 50, 100, 200, null]`, `regressors [mlp, ridge]`. |
| Transfer | `SelfVPFlow.transfer(kind, source, target, level, seed)`; declared by `transfers: [[source, target, level], ...]` | `selfvp_transfer_<kind>_<source>_to_<target>_<level>_s<seed>`, estimator `transfer-<kind>-from-<source>`. The target's regressor stage uses `encoder(kind, source, level, seed)`. Rules: different robots; a `-seg` config is never a target and a `-segrt` never a source; a `-segrt` target needs a `-seg` source. |
| Same-camera segmented | `transfer(..., same_robot=True)`; declared by `seg_self` | `selfvp_self_<kind>_<source>_to_<target>_<level>_s<seed>`, estimator `self-<kind>-from-<source>`. |
| Generic variants (W4) | `SelfVPFlow.generic(name, level, seed)`, `selfvp_flow.GENERIC`; declared by `generic: [<config>, ...]` | Encoder `gen_<variant>_s<seed>` in the family of the R1 of its kind (same projection seed), with the changes of `GENERIC`; regressor stage `selfvp_<variant>_<config>_<level>_s<seed>`, estimator `<variant>` (`G-resnet50`, `G-vit-l`, `G-vgg19-z32`, ...). `ViTRandomProjection` reads `vit_model` (`vit_b_16`, `vit_l_16`) and `pretrained_backbone`; random weights (`pretrained_backbone: false`, or `backbone_weights: null`/`NONE` for the CNN) are seeded by `projection_seed`; `latent_size` equal to the CLS width means no projection. |
| VAE stages (W6) | `SelfVPFlow.vae(kind, name, seed)`, `VAE_FAMILY`, `VAE_GAN`; declared by `vae: [<config>, ...]`, `epochs_vae` | `sensorprocessing_conv_vae_neo/vae-neo_128_<config>_s<seed>` (the settings of `sp_vae_neo_128_128px`) and `sensorprocessing_vae_gan/vae-gan_128_<config>_s<seed>` (`VAE_GAN`: 128 px, `pixel_weight 300`, 300 epochs, latent 128); `random_seed` 73017 + seed; trained on `sp_training`, validated on `sp_validation`; no level in the name. Regressor stage `selfvp_<kind>_<config>_<level>_s<seed>`, estimator `vae-neo` / `vae-gan`. Both trainings read `training_images_dir` / `validation_images_dir` (PNG directories) in place of the demonstrations (`conv_vae_neo.make_dataloaders`). |
| Selection stage (W3) | `SelfVPFlow.selection_stage(run)`; declared by the flow parameter `selection: true` | `<regressor run>_sel`, written next to every regressor stage: trains on the `vp_training` demonstrations that are not in `sp_validation` (matched by their source demonstration, `selections[pack]["_sources"]`, which `import_demopack` now returns), tests on `sp_validation`, `k_shots: [null]`, `regressors: [mlp]`. Listed in `SelfVPFlow.sel_runs`; not in `vp_runs` or `cells`, so not in the comparisons. |
| Comparison | `SelfVPFlow.compare()` | `selfvp_compare/compare_<flow_name>` (`Compare_SelfVP.ipynb`); with transfers also `selfvp_transfer_compare/transfers_<flow_name>` (`Compare_Transfers.ipynb`, family `selfvp_transfer_compare`). |
| Every cell | `SelfVPFlow.cells[run]` | `{config, level, encoder (= estimator), seed}`; written into the comparison run as `cells`, with `tocompare` (the regressor runs). |

## Running

| Name | Where | What it does |
|---|---|---|
| `pending_only` | flow parameter; `SelfVPFlow.build` → `SelfVPFlow.pending` | Keeps the stages whose `<results>/<family>/<run>/exprun.yaml` has no `time_done`, plus the comparisons (always rerun). `builder.all_entries` keeps the full queue for the report. |
| `on_failure` | parameter of `Flow_SelfVisualProprioception.ipynb`, passed to `exprunflow` `run_flow` | `"stop"` or `"continue"` after a failed stage. |
| `workers` | the same notebook | Parallel stages without GPU assignment. |
| `gpus` | the same notebook | `None`, or a list such as `[0, 1, 2, 3]`: then `expruns = builder.phased()` and `run_flow(..., workers=len(gpus), notebook_runner=gpu_runner(gpus))`. |
| `gpu_runner(gpus)` | `selfvp_flow.py` | A `notebook_runner` that takes a free GPU from a queue and runs the stage with the kernel `berrypicker-gpu<i>` (exists on Norris for 0–3). |
| `phased()` | `SelfVPFlow.phased` | Orders the queue: every `Train_` (encoder) stage with `phase: sp`, then the other stages with `phase: vp`, the comparisons last. |
| Workspace | `flow.setup_flow(flow_name, FAMILIES, flows_path=...)` | `selfvp_flow.FAMILIES` are the families copied into the workspace `<flows_path>/<flow_name>`. |
| The night's parameter files | `ProprioTransfer_norris_01/B7_final_params.yaml` | An example of a full parameter set: `configs`, `levels: null`, `b4`, `transfers`, `seg_self`, `r1`, `encoders`, `seeds`, `k_shots: [20, 100, null]`, `frame_step: 1`, `epochs_sp: 10`, `regressor_steps: 3000`, `pending_only: true`, `on_failure: continue`, `gpus: [0, 1, 2, 3]`. |

## The result files

| File | Written by | Columns |
|---|---|---|
| `<results>/visual_proprioception_transfer/<run>/results.csv` | `Train_TransferRegressor.ipynb` | `target, method, regressor, seed, k, k_all, joint, rmse, rmse_physical, unit, sp_run`. `regressor` includes `mean` and `median`; `k_all` is true for K = all. |
| `.../<run>/latents_training_data.pt`, `latents_testing_data.pt` | the same notebook (the latent cache) | The cached latents and labels. They hold no `demo_index` or `frame_index` (W1 adds them). |
| `<results>/selfvp_compare/compare_<flow>/all_results.csv` | `Compare_SelfVP.ipynb` | The `results.csv` columns plus `config, level, encoder, estimator` (`estimator` = the encoder for `mlp`, else the regressor name). |
| `.../per_dimension.csv` | the same | `config, level, estimator, k_all, k, joint, unit, rmse_mean, rmse_std, rmse_physical_mean, rmse_physical_std` (over the seeds). |
| `.../summary.csv` | the same | `config, level, estimator, k_all, k, mean, std, count` (the mean RMSE over the dimensions, over the seeds). |
| `<results>/selfvp_transfer_compare/transfers_<flow>/summary.csv` and `summary.md` | `Compare_Transfers.ipynb` | `source, target, pair, variant, encoder, config, level, k_all, k, seeds, rmse, rmse_std, r1, r1_rmse, ratio, success, mark, beats_r1_both`. A transfer is a SUCCESS when it is below the better of R1-vgg19 and R1-vit in the mean over the seeds and in every seed. |
