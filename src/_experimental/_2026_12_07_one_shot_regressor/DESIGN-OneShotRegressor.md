# Guessing the regressor from a single image (`_2026_12_07_one_shot_regressor`)

## Status and purpose

**Design only, nothing implemented** (2026-12-07). The idea comes from the whiteboard discussion of Levente Tamás, Robi Konjevic and Lotzi on 2026-12-07 (transcribed in Lotzi-ActivityReports, `Projects/1-Working/2027-01-01-PAPER-RAS-ProprioTransfer/ProprioTransfer-Whiteboard-2026-12-07.md`, "Project 2").

The question: given a latent encoder `E` and a proprioception regressor `R_F` trained on one robot (the Franka), and **one picture of a different robot X**, can we create a working regressor `R_X` for X?

The proposal is to create `R_X` by **weight-space programming**: a frontier LLM reads `R_F` and what it can learn about `E` and X, and writes the weights of `R_X` directly, without gradient training on labels of X. The literature on this is in [literature/LITERATURE-WeightSpaceProgramming.md](literature/LITERATURE-WeightSpaceProgramming.md).

This is a follow-up to the transfer work of the RAS 2027 paper (`src/visual_proprioception/transfer/DESIGN-Transfer.md`). It reuses its data loading, encoders, regressors and evaluation protocol, so that its numbers sit in the same tables as the transfer methods.

## The setting

The notation follows the whiteboard and DESIGN-Transfer:
- `E`, the encoder: image → latent `z` (128-dimensional in the transfer flows). Two candidates:
    - `E_F`: trained on the Franka (`single-vgg19-from-panda`, family `sensorprocessing_transfer_encoder`);
    - `E_G`: generic, never trained on a robot (`randproj-vit_b_16`, family `sensorprocessing_transfer_randproj_vit`).
- `R_F`: the regressor latent → normalized Franka joints, fitted on `panda-dream-freeform` `vp_training`.
- `R_X`: the regressor to be produced, latent → the normalized position of X.

**Robot X is the real AL5D** (`random-both-cameras-video`, camera `dev2`, robot `robot_al5d/position_controller_00`). It has 10 demonstrations of random motion, March 2025, 256×256 at 10 fps.

Its position is six fields: `height`, `distance`, `heading`, `wrist_angle`, `wrist_rotation`, `gripper`. `load_frames` normalizes them to [0, 1] with `POS_MIN`/`POS_MAX`. These are the "IK" level of the whiteboard's AL5D representation ladder (motor pulse → motor angles → IK fields → EE pose + gripper).

**`R_X` is a linear head first:** `[z, 1] @ W`, with `W` of shape 129 × 6 = 774 numbers. This is exactly `RidgeRegressor` of `transfer_models.py`, so a written `W` drops into the existing evaluation unchanged. It is also well inside the sizes LLMs have written in the literature: 253 parameters for the tractor controller, about 17K for the MinAtar policies. The 64-64 MLP of the paper (128→64→64→6, about 12.9K weights) is a second stage, only if the linear head works.

## What "one picture" can mean

The information given about X is the main experimental variable. Each condition is a separate method in the results:

| Condition | What the writer gets about X |
|---|---|
| `I0` | the text description of X only (the six fields, their ranges and units, a description of the AL5D kinematics); no image |
| `I1` | `I0` + one unlabeled image of X and its latent `E(image)` |
| `I2` | `I1` + the label (the six position values) of that image |
| `I3` | `I2` + a budget of forward passes: the writer may call `E` on edited versions of the image (see the harness) |
| `I4` | `I3` + the robot mask of the image, from the segmenter of `_2026_11_robot_segmentation` |

In every condition the writer also gets:
- `R_F` as a text table;
- the description of `E` (architecture, latent size, the latent statistics of the Franka training frames);
- the AL5D latent mean and standard deviation of `E`, computed from unlabeled `sp_training` frames.

That last item is optional and is the same information AdaBN (D4a) uses. It is a sub-variant: `+stats` / no stats.

The whiteboard's flow is `I1`/`I2`: "give 1 picture of a different robot X → create a new R_X". `I0` and `I4` bracket it.

## The steps

### 1. Data and split

- Load the AL5D frames with `transfer_data.load_frames`, using the items of `data/expruns/transfer_datasets/szenes.yaml` (`al5d`) and the standard split `group_chooser_sp_vp_standard`. That gives `sp_training` 40%, `sp_validation`, `vp_training`, and `vp_testing` 20%.
- The single image is drawn from `vp_training` with a seed (`kshot_rows(n, 1, seed)`). Use 5 seeds, so that the result does not hang on one lucky pose. Keep the random draw (no hand-picking of "good" poses) and report the pose of each drawn image.
- `vp_testing` is the only evaluation set; the writer never sees any frame of it.

### 2. Encoders and the source regressor

- `E_G`: `randproj-vit_b_16`. It needs no training.
- `E_F`: train `single-vgg19-from-panda` (latent 128) with `Train_TransferEncoder.ipynb`, using the run naming of DESIGN-Transfer (`te_vgg19_128_panda_s0`). The full transfer flow would train it as well, but only the smoke flow has run so far, so it is trained alone here.
- `R_F`: fit a ridge head (`ridge_fit`, the `ridge_lambda` of the transfer flow) on the Franka `vp_training` latents of each `E`. Save `W_F` (129 × 7).
- `native-vgg19` on the AL5D, the upper reference, from the transfer flow (or trained here the same way).

### 3. Baselines on the AL5D (no LLM)

All of these come from the existing regressor stage (`Train_TransferRegressor.ipynb`), with the same `E`:
- `mean`: predict the mean of the training targets. With a single labeled image (`I2`), "the mean" is that image's label.
- ridge with K ∈ {1, 2, 5, 10, 20, 50, all} labeled frames. K = 1 is the label-only competitor of `I2`. K = 5–20 is the "specific trained on limited data" criterion of the whiteboard.
- `randproj` + ridge with the same K values: the "pretrained generic + random reduction" criterion.
- **Augmented one-shot ridge** (a non-LLM control for `I3`): generate pseudo-labeled frames from the single labeled image by the same edits the writer is allowed (translations, rotations and scalings of the robot region). Their labels follow by hand-written rules (for example, a horizontal shift of the arm changes `heading`). Fit a ridge on them. This tests whether the LLM adds anything beyond the obvious augmentation.

### 4. The weight-space programming harness

A small Python harness, `wsp_harness.py`, runs a session with one LLM and returns `W`. It follows the setup of the papers in the literature note: weights as text, a Python sandbox, a budget of tool calls, no gradients on X.

The writer sees:
- the task text: robot X, its six fields, ranges and units, the AL5D kinematics in words (a base turret for `heading`, then `height` and `distance` of the wrist in cylindrical coordinates, `wrist_angle`, `wrist_rotation`, `gripper`);
- `E` (description, latent size), `R_F` as a table (rows: latent dimension, columns: Franka joints, with the joint names);
- the condition's information about X (the table above);
- the output format: a JSON object `{"W": [[...129 rows of 6 numbers...]], "notes": "..."}`, normalized targets, bias in the last row.

The tools (condition `I3` and up), each counted against a budget (20, 50):
- `encode(edit)`: the latent of the single image after an edit from a fixed menu:
    - shift, rotate or scale the masked robot region;
    - mask the arm above a given row;
    - darken the background;
    - mirror.
  This lets the writer find latent directions that move with the arm's geometry, which is the only way to learn about `E` on X without labels.
- `predict(W, edit)`: what a candidate `W` predicts for an edited image.
- `numpy`: free arithmetic on everything it was given. As in weightsmith, a closed-form fit over the writer's own pseudo-labels is allowed, but it has to be written by the writer.

The harness has no access to the AL5D labels beyond the condition's single label, and no access to `vp_testing`. Each session is logged in full: the prompts, the tool calls, the written `W` and the tokens used.

LLMs: whichever frontier models are available (for example Claude Opus 5.5 or Fable 5.2, GPT-6 Astra). Run 3 sessions per condition, per `E`, and per image seed where affordable. Start with one `E`, conditions `I1`–`I3`, one image seed, and 3 sessions each.

### 5. Controls

- A random `W` with the norm of the written `W`, per joint.
- The written `W` with its six columns permuted. If the score does not drop, the writer did not assign joints.
- `R_F` mapped by hand: the Franka joints that most resemble the AL5D fields (base rotation → `heading`, and so on), copied into the corresponding columns. This is the naive "reuse the regressor" answer.
- The text-only condition `I0`. If `I1` is no better, the image was not used.

### 6. Evaluation

- Wrap each written `W` in `RidgeRegressor` and evaluate it on the AL5D `vp_testing` latents exactly as `Train_TransferRegressor` does. Report:
    - the per-joint RMSE on the normalized targets;
    - the RMSE in physical units (`physical_errors`: degrees, percent, and the AL5D units for `height` and `distance`);
    - the mean over joints.
- Write `results.csv` rows in the format of the regressor stage, method `wsp-<llm>-<condition>[-stats]_to-al5d`, so that `Compare_Transfer.ipynb` can put them next to the transfer methods.
- Success follows the whiteboard. On the AL5D:
    1. better than the mean / random;
    2. better than the generic encoder plus a ridge on the same information;
    3. better than a specific regressor fitted on a few labeled frames (K = 5–20).

  The second is the publishable bar ("if we cannot get this, this won't be a journal" was said of the transfer paper; the same holds here). The third would be a strong result.
- Also report the cost of each session (tokens, wall time) next to the cost of labeling K frames.

### 7. Optional: comparing in a shared representation

The whiteboard asks in which representation to compare (joints, IK fields or EE pose), and whether it matters. For `R_X` this means: should the writer produce the AL5D IK fields directly, or an EE pose (x, y, z + gripper), which is closer to what a Franka regressor knows?

A variant target is the EE pose:
- for the AL5D, computed from `heading`, `height` and `distance` (cylindrical to Cartesian);
- for the Franka, by forward kinematics of its 7 joints. Check what `robot_franka` offers before writing new code.

The cons noted on the board still apply: the EE pose is not a unique mapping, loses information, and may be harder. So this is a second phase, after the IK-field target has a result.

## The code

All new code goes in this directory. Nothing outside it changes. It imports from `visual_proprioception.transfer` (`transfer_data`, `transfer_models`, `transfer_sp`) and from the exp/run framework. That differs from the zero-import rule of some sibling experiments, because the point is to be comparable with the transfer tables.

| File | Content |
|---|---|
| `DESIGN-OneShotRegressor.md` | this document |
| `literature/LITERATURE-WeightSpaceProgramming.md` | the related work |
| `oneshot_data.py` | the AL5D latents of `E`, the drawn single images, the edit menu (reusing the robot masks of `_2026_11_robot_segmentation`) |
| `wsp_harness.py` | one weight-space programming session: the prompt, the tools with their budget, parsing and checking the returned `W` (shape, finite values), the log |
| `prompts/` | the task text, the AL5D description, the output format |
| `Run_OneShotBaselines.ipynb` | step 3: the baselines and the augmented one-shot ridge |
| `Run_WeightSpaceProgramming.ipynb` | steps 4–6: the sessions of one condition, the controls, `results.csv` |
| `paper_export.py` | **implemented** (2026-12-07): the results as LaTeX fragments for the paper (below) |

The LLM sessions cost money and need API keys. The harness reads the key from the environment, never from a committed file. Run it on szenes first, with `E_G`, whose latents can be cached once.

## Paper export

The paper (`paper-TBD-DirectWeightProgrammingPropriotransfer`) takes every number, table and figure of its experimental study from this experiment, and never has a number typed in by hand. The path is as follows:

1. The stages write `results.csv` in the format of `Train_TransferRegressor.ipynb`. That is one row per (target, method, regressor, seed, k, joint), with `k_all`, `rmse` (normalized), `rmse_physical`, `unit` and `sp_run`. A written regressor has `regressor = written` and the `k` of the labels it saw: 1 for I2–I4, 0 for I0–I1. Several sessions on the same image are several rows with the same `seed`.
2. `Compare_Transfer.ipynb` (or the same concatenation) gathers them into `all_results.csv`.
3. In the paper, `scripts/import_results.sh <all_results.csv>` runs `paper_export.py`. It writes `src/generated/oneshot/` (committed, never edited by hand), then builds the paper:
    - `numbers.tex`, with `\osrdef{<method>/<regressor>/<k>/<mean|std|n|equivk|joint>}{value}`;
    - `table-main.tex` and `table-joints.tex`;
    - `fig-kshot.pdf` and its CSV;
    - `MANIFEST.json`: the source file, its sha256, and the BerryPicker commit with a dirty flag.

   The paper quotes the numbers with `\osr{key}`. A missing key prints a red `[key?]`, and a missing table or figure prints a placeholder, so the paper builds before the results exist.

The method names are the contract between the stages and the export:

| Method | Rows |
|---|---|
| `oneshot-<E>` | regressor `mean` (k = 1) and `ridge` (k = 1, 2, 5, 10, 20, 50, all) |
| `augridge-<E>` | regressor `ridge`, the augmented one-shot ridge |
| `wsp-<llm>-<condition>-<E>` | regressor `written`; condition `I0`–`I4` |
| `ctrl-<random|permuted|handmap>-<llm>-<condition>-<E>` | regressor `written`, the controls |

Here `<E>` is `EF` or `EG`, and `<llm>` is a short name without hyphens (`astra`, `opus`). `equivk` is the number of labelled frames at which the ridge curve of the same encoder reaches the written regressor's RMSE, interpolated on a log scale. It is "less than 1" if the written regressor is worse than ridge on one frame, and "more than all" if no K reaches it.

The exporter was tested on a synthetic `all_results.csv` (outside both repositories): a test build of the paper showed the tables, the figure and the inline numbers.

## Open questions

- Is the single image labeled? The whiteboard says "1 picture", without saying. `I1` vs `I2` answers it empirically, but the headline claim should name one.
- Is the AL5D the right X? It is the only real robot with many labeled frames on this machine. It is also the most different from the Franka (different camera, background and kinematics), which makes the test hard. The G1 or the hand (simulated) are easier alternatives; the same harness works for them.
- The latent of `E_F` may simply not contain the AL5D's pose: the transfer results suggest a trained projection discards what another robot needs. If `E_F` fails and `E_G` works, that is a finding in itself, and it matches the transfer paper.
- How much of a success is the LLM, and how much the tools? The augmented-ridge control and the permutation control are there to separate them.
