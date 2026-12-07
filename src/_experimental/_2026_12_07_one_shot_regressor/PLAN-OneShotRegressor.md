# Plan: guessing the regressor from a single image (`_2026_12_07_one_shot_regressor`)

## Status

Plan (2026-12-07); implemented as a BerryPicker flow, see "Implementation". It turns [DESIGN-OneShotRegressor.md](DESIGN-OneShotRegressor.md) into implementation steps, with these decisions on its open questions (Lotzi, 2026-12-07):

1. **The single image is unlabeled.** It is one randomly chosen image from the dataset of the transfer robot. This is the main line of work: **track A**.
2. **The single labeled image is a separate plan: track B.** A label changes the problem (the regressor gets a fixed anchor point), so it gets its own conditions, baselines and harness mode, described below. It uses the same drawn images as track A, so that the two are paired.
3. **Robot X is the AL5D** (`random-both-cameras-video`, camera `dev2`, `robot_al5d/position_controller_00`). No G1 and no Inspire hand for now. Other robots come later; nothing in the code should name the AL5D except the run parameters.
4. **The success of the LLM is separated from the success of the tools** by the protocol of step 6: a scripted agent that uses the same tools, a 2×2 factorial (agent × tools), a replay of the LLM's own pseudo-labels through a fixed fit, and a perception probe.

Everything else follows the design: a linear head `W` (129 × 6) on the latent of `E`, written by an LLM, evaluated as a `RidgeRegressor` on the AL5D `vp_testing`, with rows in the `results.csv` format of the regressor stage.

## What changes from the design

- The conditions `I0`–`I4` of the design are replaced by `A0`–`A3` (unlabeled) and `B1`–`B3` (labeled), below.
- **Strict one-image rule in track A.** The writer gets no AL5D information except the one image. Therefore, by default:
    - no `+stats` (the AL5D latent mean and standard deviation need many unlabeled frames); it stays as a later, clearly named variant `+stats`;
    - the robot mask is not taken from the trained students of `_2026_11_robot_segmentation`, because they were trained on frames of the same AL5D pack. The mask of the single image comes from the zero-shot `SAM3DirectSegmenter.segment_prompt(frame, "robot arm")` (`teachers.py`), which has never seen the AL5D.
- **The LLM sees the image itself**, as an image block in the prompt, not only its latent. In track A, its own reading of the picture (what pose the arm is in) is the only source of pose information, so it is logged and measured (the perception probe of step 6).
- **All weights are on raw latents.** The regressor stage standardizes the latents with the training statistics, which track A does not have. `R_F` is fitted on standardized Franka latents, as in the regressor stage, and the standardization is then folded into `W_F` (rows divided by the Franka std, bias corrected by the mean), so that `W_F` and the written `W` both apply to raw latents.

## Conditions

### Track A: one unlabeled image

| Condition | What the writer gets about the AL5D |
|---|---|
| `A0` | text only: the six fields, their ranges and units, the AL5D kinematics in words; no image |
| `A1` | `A0` + the image and its latent `E(image)` |
| `A2` | `A1` + the tools `encode`, `predict`, `compute` with a budget (step 4) |
| `A3` | `A2` + the zero-shot SAM mask of the image, and the edits that need it (moving the robot region) |

In every condition the writer also gets `R_F` (as a table), the description of `E` and the latent statistics of the Franka training frames.

### Track B: one labeled image

| Condition | What the writer gets |
|---|---|
| `B1` | `A1` + the label of the image (the six values, normalized and physical) |
| `B2` | `B1` + the tools of `A2` |
| `B3` | `B2` + the mask, as in `A3` |

Why track B is different, and not just `A` with one more number:
- **The anchor is exact.** With the label, the regressor must reproduce it on the image: `[z0, 1] @ W = y0`. The harness enforces this by recomputing the bias row from the other 128 rows (`b = y0 − z0 @ W[:128]`), so the writer only chooses the slopes. In track A, the bias is itself a guess.
- **Pseudo-labels become relative.** An edit of the image gives a *change* of pose relative to a known pose (for example, rotating the arm region about the base by 10° changes `heading` by about 10° from `y0["heading"]`). In track A, the same edit gives a change relative to the writer's own estimate of the pose.
- **Perception is measured in the same session.** Track B runs in two phases: the writer first states its estimate of the pose from the image (as in `A1`), then the label is revealed and it continues. This gives the perception error on exactly the same image and session.
- **The baselines differ**: the constant predictor is the label itself, and the label-only competitor is the K = 1 ridge (step 3).

### Image draws

- The image is drawn from the AL5D `vp_training` frames with `kshot_rows(n, 1, seed)`, seeds 0–4. No hand-picking. The drawn frame index, its demonstration and its (hidden in track A) pose are recorded for every seed.
- The same five images are used in track A and track B.
- `vp_testing` is the only evaluation set. No frame of it is ever shown to the writer, the scripted agent or the harness tools.

## Implementation: a BerryPicker flow

The experiment is a flow in the style of the other BerryPicker flows (`data/expruns/DESIGN-Flows.md`, `DESIGN-ExpRun.md`): every stage is an exp/run with a YAML file and a stage notebook, the flow notebook generates the runs into its workspace and runs them, and the robot data comes from demonstration packs.

### Step 0. Prerequisites

1. **The demonstration packs**: the AL5D (`random-both-cameras-video`) and the Franka (`panda-dream-freeform`) in the `demopacks_path` of the machine, listed in its `transfer_datasets` run (`szenes.yaml`). The flow imports them into its workspace with `import_demopack(..., group_chooser_sp_vp_standard)`, as the transfer flows do; there is no other path to the data.
2. **The encoders**: `randproj-vit_b_16` needs no training. `single-vgg19` is trained by the flow (`Train_TransferEncoder.ipynb`, `epochs_sp`).
3. **SAM 3.1** for the mask: `sam_checkpoint` relative to `data_external` of the machine settings (on szenes: `sam3/sam3.1_multiplex.pt`).
4. **The LLM API**, only for `llm` agents: the `anthropic` package in the BerryPicker venv (installed on szenes 2026-12-07), and credentials (`ant auth login`, or `ANTHROPIC_API_KEY`). The scripted agent needs neither.

### Step 1. The exp/run families

Each family has a `_defaults_<family>.yaml` with its notebook in `input-to-notebook` and an `example_*` run. The flow generates the runs it needs; their names have prefixes that no checked-in run has.

| Family | Notebook | Generated runs | Writes |
|---|---|---|---|
| `oneshot_latents` | `Encode_OneShotLatents.ipynb` | `ol_<sp_run>_<pack>_<group>_fs<step>` | `latents.pt`: `z`, `y`, `demo_index`, and (`keep_images`) the frames |
| `oneshot_task` | `Prepare_OneShotTask.ipynb` | `ot_<encoder>_<target>-from-<source>_img<seed>` | `task.pt`: the drawn image, `z0`, `y0`, `W_F`, the source latent statistics, the mask; `image.png`, `mask.png` |
| `oneshot_baselines` | `Run_OneShotBaselines.ipynb` | `ob_<task run>` | `results.csv` of the baselines (step 3) |
| `oneshot_session` | `Run_OneShotSession.ipynb` | `os_<task run>_<condition>_<agent>_b<budget>[-nocompute]_s<index>` | `session.json`, `results.csv` (with the separation rows), `perception.csv` |
| `oneshot_compare` | `Compare_OneShot.ipynb` | `compare_<flow_name>` | `all_results.csv`, `summary.csv`, `perception.csv`, `comparison_<sp_run>.png` |

The encoders and the K-shot references reuse the transfer families: `sensorprocessing_transfer_randproj_vit`, `sensorprocessing_transfer_encoder`, and `visual_proprioception_transfer` (`Train_TransferRegressor.ipynb`, run `vp_<encoder>-ref_to-<target>_s<seed>`, with `k_shots` and `regressors` of the flow).

### Step 2. The flow: `Flow_OneShotRegressor.ipynb` and `oneshot_flow.py`

`OneShotFlow` extends `TransferFlow` (`transfer_flow.py`), whose pack import, encoder generators and regressor stage it reuses. Its parameters (the parameters cell of the flow notebook):

| Parameter | Default |
|---|---|
| `flow_name` | `OneShot_00` |
| `datasets_run`, `target`, `source` | `szenes`, `al5d`, `panda` |
| `encoders` | `["randproj-vit_b_16"]` (later also `single-vgg19`) |
| `image_seeds` | `[0, 1, 2, 3, 4]` |
| `mask`, `sam_checkpoint` | `True`, `sam3/sam3.1_multiplex.pt` |
| `ridge_lambda`, `source_frame_step` | `1.0`, `5` |
| `conditions` | `A0`–`A3`, `B1`–`B3` (`A3`/`B3` only with `mask`) |
| `agents` | `[{"agent": "scripted"}]`; add `{"agent": "llm", "model": "claude-opus-5-5", "effort": "high"}` for LLM sessions |
| `sessions`, `tool_budgets`, `compute_off` | `3`, `[20]`, `False` |
| `k_shots`, `regressors` | `[1, 5, 10, 20, 50, None]`, `["ridge", "mlp"]` |

The queue, for each encoder: the encoder (trained if needed), the K-shot reference, then for each image seed the latents (each shared by every stage that uses it), the task, the baselines, the sessions of every agent and condition; at the end the comparison. The scripted agent runs one session per (image, condition); an LLM agent runs `sessions`.

### Step 3. The stages

**`Encode_OneShotLatents`**: `load_frames` + `encode_frames` (from `transfer_data` and `transfer_sp`) on the run's `data` items. Only the target's `vp_training` keeps its frames, from which the image is drawn.

**`Prepare_OneShotTask`**:
- draws the image with `kshot_rows(n, 1, image_seed)` from the target's `vp_training` latents (`draw_image`);
- fits `R_F` with `fit_folded`: a ridge on standardized source latents with centered targets, folded back to raw latents;
- records the source latent mean and std, and the RMSE of `R_F` on its training frames;
- with `mask`, runs `SAM3DirectSegmenter.segment_prompt(image, "robot arm")` zero-shot on the single image.

**`Run_OneShotBaselines`** (no agent):
- track A: `const-mid`, `rf-mapped` (the hand mapping `rf_mapping` of the run), and `random-W` (random slopes with the column norms of `rf-mapped`, 10 draws);
- track B: `const-label`, `ridge-k1`, `rf-mapped-anchored`.

**`Run_OneShotSession`**: builds a `Session` (`wsp_harness.py`) from the task, runs the agent of the run, saves the log, evaluates `W`, and adds the separation rows of step 5 for LLM sessions: `+replay`, `+permuted` and, in track A, `+scripted-llmpose`. It also writes `perception.csv`.

**`Compare_OneShot`**: concatenates the `results.csv` of the baselines, the sessions and the K-shot references (as `ref-<regressor>-k<K>`), and summarizes per encoder, track and method. It also draws the per-field graphs of step 6, from the results and from the `weights.pt` that the baselines and sessions save.

### Step 4. The harness: `wsp_harness.py`, `scripted_agent.py`, `prompts/`

A `Session` holds what the condition gives the writer, the tools and their budget, and the log. An agent plays it by calling `session.call(tool, args)`. `LLMAgent` does it through the Messages API, and `ScriptedAgent` calls it directly; both use the same tools.

**The prompt** (`prompts/`, filled in by `build_prompt`):
- `task.md` (the system prompt): the problem, `W`'s format, and the rules;
- `robot.md`: the six fields, their ranges and the kinematics in words;
- `encoder.md`: the description of `E` (from the flow's `ENCODERS`), `R_F` as a table, and the source latent statistics;
- `tools.md` or `no_tools.md`;
- the image (`A1`+), the masked image (`A3`, `B3`) and `z0`;
- `start_A.md` or `start_B.md`.

**The tools**: `estimate_pose` (first, once; in track B it reveals the label), `encode` (up to 8 edits per call; returns the latents and the edited images), `label_edits`, `predict`, `compute` (numpy in a fresh subprocess on the session's arrays, with `save(name, array)`; arrays are passed to `predict` and `submit` as `W_ref`), and `submit`. `encode`, `predict` and `compute` count against `tool_budget`. In track B, `submit` recomputes the bias row so that `W` reproduces the label on `z0`.

**The API loop**: a manual loop.
- Each turn is `client.messages.stream(...)` with `.get_final_message()`, `thinking={"type": "adaptive"}`, `output_config={"effort": ...}` and automatic prompt caching.
- All the tool results of a turn go back in one user message, and the full `response.content` is appended every turn.
- The loop stops on `refusal`, on `max_tokens`, and after one reminder without `submit`. It also stops at the turn limit.
- The session records the usage and the transcript.

**The edit menu** (`oneshot_data.apply_edit`):
- whole-image `shift`, `rotate`, `scale`, `mirror` and `crop_above`;
- with the mask, `shift_robot`, `rotate_robot`, `scale_robot` and `darken_background`. These move the robot region over the image with the robot inpainted (`cv2.inpaint`): with one image there is no median background.

### Step 5. Separating the success of the LLM from the success of the tools

A session's result can come from four places:
- **perception** (P): what the LLM reads from the picture: the pose of the arm;
- **knowledge** (K): what it knows about kinematics, i.e. how an edit of the image changes the six fields (its pseudo-labels);
- **evidence** (E): the latents returned by `encode`, which carry the information about the encoder on the AL5D;
- **computation** (C): the fitting done in `compute`.

P and K are the LLM's contribution; E and C are the tools'. The protocol measures them as follows.

**5.1 The scripted agent.** A non-LLM agent, `scripted_agent.py`, that plays the session through the same tool interface with the same budget:
- pose estimate: in track A, the middle of the ranges (it has no perception); in track B, the label;
- edits: a fixed grid (shifts, rotations about the base, scales), spending the same budget;
- pseudo-labels: hand-written kinematic rules (a rotation about the base by `d` degrees changes `heading` by `d`; a vertical shift changes `height` in proportion; and so on), relative to its pose estimate;
- fit: ridge on the encoded latents and pseudo-labels, with `ridge_lambda`.

This is the "augmented one-shot ridge" of the design, but run inside the harness, so the comparison with the LLM is tool-for-tool.

**5.2 The 2×2 factorial.** Agent ∈ {LLM, scripted} × tools ∈ {none, full}:

| | no tools | tools |
|---|---|---|
| scripted | `const-mid` / `rf-mapped` (A); `const-label` / `ridge-k1` (B) | `scripted-A2` (`-A3`) / `scripted-B2` (`-B3`) |
| LLM | `A1` / `B1` | `A2` (or `A3`) / `B2` (or `B3`) |

- The effect of the LLM is the row difference: LLM+tools vs scripted+tools, and LLM vs scripted without tools.
- The effect of the tools is the column difference: `A2` vs `A1`.
- If the LLM helps only with tools, and the scripted agent with tools is as good, the success belongs to the tools.

**5.3 Replay: is it the labels or the fit?** From every LLM session log, take the edits it encoded and the pseudo-labels it declared, and refit `W_replay` with the scripted agent's ridge. Then:
- `W_replay` ≈ `W_LLM`: the LLM's contribution is in the choice of edits and labels (P + K), not in writing the weights;
- `W_replay` worse: the LLM's own fitting or adjustments add something;
- `W_replay` better: the LLM's fitting hurts.

**5.4 Swaps: which part of P + K matters.** (Not implemented yet: needs an LLM call outside a session.)
- *LLM labels, scripted edits*: one single LLM call (no tools) that gets the scripted agent's fixed edit grid as images and labels each; fit by ridge.
- *Scripted labels, LLM edits*: the LLM session's edits, labeled by the scripted rules (relative to the LLM's pose estimate in track A); fit by ridge.

**5.5 The perception probe.** The pose estimate of `estimate_pose` is compared with the true label of the drawn image (never shown in track A). Report the per-field error. Then rerun the scripted agent of track A with the LLM's pose estimate instead of the middle of the ranges: the difference is the value of perception alone. Track B, which starts from the true label, is the upper end of this axis.

**5.6 Computation off.** Run `A2` with the `compute` tool removed (the writer must produce the numbers of `W` by reasoning and `predict` only). If the result collapses, the closed-form fitting carries the session.

**5.7 Weight controls** (from the design): the written `W` with its six columns permuted (do the columns belong to the right fields?), and the random `W` of step 3.

**5.8 Optional: a model ladder.** The same harness with a smaller model (for example `claude-sonnet-5-5`, `claude-haiku-5-5`). If a much smaller model matches, the result is carried by the tools and the protocol, not by the frontier model. Only if the budget allows.

The headline table of the paper then has one line per source: P (5.5), K (5.4), evidence and computation (5.2, 5.6), the fit (5.3).

### Step 6. Evaluation

For every `W` (baselines, sessions, replays, controls):
- `RidgeRegressor(W)(z_test)` on the target's `eval_group` latents (raw, no standardization);
- the per-field RMSE on the normalized targets, and in physical units with `physical_errors`;
- one row per field in `results.csv`.

The columns are those of the regressor stage (`target`, `method`, `regressor`, `seed`, `k`, `k_all`, `joint`, `rmse`, `rmse_physical`, `unit`), plus:
- `encoder`, `sp_run`, `track`, `condition`, `agent`, `image_seed`, `session`;
- for sessions: `tool_budget`, `tool_calls`, `tokens_in`, `tokens_out`, `wall_s`, `failure`.

The names are:
- `method`: `<agent>-<condition>[-nocompute][+replay|+permuted|+scripted-llmpose]` for sessions, and the baseline names of step 3;
- `regressor`: `linear`;
- `k`: 0 in track A and 1 in track B.

Success, on the mean over the image seeds and the sessions:
1. better than the constant (`const-mid` in A, `const-label` in B) and the random `W`;
2. better than the generic encoder plus ridge on the same information (`scripted-A2`/`-A3`; `ridge-k1` and `scripted-B2`/`-B3`);
3. better than the ridge on K = 5–20 labeled frames (`ref-ridge-k10`, …).

Report the per-seed values, not only the mean: one lucky pose should be visible.

**Graphs per field** (`oneshot_plots.py`, drawn by `Compare_OneShot`). The fields differ widely: in the smoke run, the ridge on all labeled frames improves on the constant for `distance`, `heading` and a little `height`, and not at all for `wrist_angle`, `wrist_rotation` or `gripper`. A mean over the fields hides this. So most graphs put each field on the scale from `const-mid` (gain 0) to `ref-ridge-kall` (gain 1). A field where that ridge does not beat the constant by `learnable_margin` is marked not learnable (n/l). Each graph is written as `.png`, `.pdf` and `.csv` (its data), per encoder:

| # | File | Shows |
|---|---|---|
| 1 | `fields_<sp_run>` | the RMSE per field in physical units, one panel per field, with the constant and the ridge on all frames |
| 2 | `gain_<sp_run>` | methods × fields: the fraction of the reachable gain |
| 3 | `kshot_<sp_run>` | the ridge RMSE against K per field, the written regressors as horizontal lines (how many labeled frames a written regressor is worth, per field) |
| 4 | `seeds_<sp_run>` | the RMSE of every image seed, per method and field |
| 5 | `pairs_<sp_run>` | track A against track B on the same image, per field (what the label adds) |
| 6 | `separation_<sp_run>` | per LLM method and field: its gain next to `+replay`, `+permuted`, `+scripted-llmpose` and the scripted agent (step 5) |
| 7 | `perception` | the pose estimates against the true pose, per field |
| 8 | `scatter_<sp_run>` | predicted against true on the test frames, per field (`detail_methods`, image `detail_image_seed`) |
| 9 | `trajectory_<sp_run>` | the true trajectory and the predictions on one test demonstration |
| 10 | `direction_<sp_run>` | per method and field: the correlation of the prediction with the truth (the direction) and the calibration slope (the scale) |
| 11 | `cosine_<sp_run>` | per method and field: the cosine between the written slopes and those of the ridge on all frames, refitted on the target's training latents (`ridge-all-refit`) |

### Step 7. Milestones

| # | Content | Uses the API |
|---|---|---|
| M1 | The families, the stage notebooks, the flow; the smoke flow with the scripted agent on one image | no |
| M2 | The full flow with the scripted agent on the five images; the images, masks and edits checked by eye | no |
| M3 | First LLM sessions: `agents` + `llm`, conditions `A1`, `A2`, one image, 3 sessions; cost per session measured | yes |
| M4 | Track A on all five images; `A0`, `A3`; `compute_off` | yes |
| M5 | Track B (`B1`–`B3`), on the same images | yes |
| M6 | `single-vgg19`, and M3–M5 on it | yes |
| M7 | Optional: the swaps of 5.4, the `+stats` variant, the model ladder, the EE-pose target of the design | yes |

### Files

| File | Content |
|---|---|
| `PLAN-OneShotRegressor.md` | this plan |
| `Flow_OneShotRegressor.ipynb`, `oneshot_flow.py` | the flow and its generator |
| `Encode_OneShotLatents.ipynb`, `Prepare_OneShotTask.ipynb`, `Run_OneShotBaselines.ipynb`, `Run_OneShotSession.ipynb`, `Compare_OneShot.ipynb` | the stage notebooks |
| `oneshot_plots.py` | the per-field graphs of `Compare_OneShot` |
| `oneshot_data.py` | latents and task loading, `R_F`, the hand mapping, the mask, the edits, the evaluation |
| `wsp_harness.py` | the session, the tools, the prompt, the LLM agent |
| `scripted_agent.py` | the non-LLM agent and the replay fit |
| `prompts/` | the prompt texts |
| `data/expruns/oneshot_*/` | the families, with their defaults and example runs |

## Remaining questions

- The scripted agent's kinematic rules and the hand mapping `rf-mapped` are written by us. They have to be fixed before the first LLM session and not tuned afterwards on `vp_testing`; otherwise the comparison of step 6 favors the tools.
- The `inpaint` fill of the edits leaves artifacts that the encoder may see. If the edits look bad on the five images (M2), the edit menu shrinks to the ones that look clean.
- `random-both-cameras-video` has 10 fps random motion, so neighbouring frames are nearly identical. The image draw is from `vp_training` and evaluation is on `vp_testing`, which are different demonstrations, so this does not leak; it does mean that the drawn image is "typical" of its demonstration.
