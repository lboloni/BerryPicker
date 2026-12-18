# Visual proprioception by a vision-language model in context (`_2026_12_08_vlm_proprioception`)

**Moved (2026-12-18):** the current version of this document is `paper-2027-IROS-ProprioVLM/design/historic/DESIGN-VLMProprioception.md`. This copy is no longer updated; edit the one in the paper repository.

## Status and purpose

**Status (2026-12-08): partly implemented.** The implementation record is in "Implementation status" at the end.

**The current best practice is in the paper repository** (`paper-RAS2027-ProprioTransfer/design/historic/`, 2026-12-08). Where these designs and this document differ, the designs hold:
- `DESIGN-VLM-Prompt.md`: prompt P0 (the szenes prompt) and P1 (robot ranges, "never one of the examples", one comparison line per field); `context.md` saved by every stage;
- `DESIGN-VLM-ExampleSelection.md`: the examples chosen by k-medoids on ImageNet ViT features, instead of `random` and `extremes`;
- `DESIGN-VLM-Models.md`: Qwen3-VL-8B-Instruct, Qwen3-VL-8B-Thinking, Gemma 4 31B, and their server settings;
- `DESIGN-VLM-Evaluation.md`: the copy check and the stand-in scores (which replace the nearest-example baseline), and the paired ratios with the SUCCESS mark;
- `DESIGN-VLM-Transfer.md`: the transfer between robots (the condition `X<M>T<N>` below, as `S5T1` and its modes).

The runs are `PLAN-VLMComparison-Norris.md` and `PLAN-VLMTransfer-Norris.md` in the same folder. `select_examples.py` here is the comparison of the selection methods of `DESIGN-VLM-ExampleSelection.md`.

**Origin:** idea 2 of the whiteboard of 2026-12-08 in Cluj: *"Regular latents don't transfer, but LLM context does (?)"*. The idea is transcribed in the paper repository, `paper-RAS2027-ProprioTransfer/design/historic/IDEA-2026-12-08-2-VLMContextTransfer.md`. The night run of 2026-12-08 found that no encoder trained on one robot beats the generic encoder R1 on another (`paper-RAS2027-ProprioTransfer/results/night_2026-12-08/RESULTS.md`).

**The method.** A vision-language model (VLM) is shown a small number of labelled examples: images of a robot, each with its pose values. It is then asked for the pose in one new image. There is no training and no encoder or regressor. The pose is estimated in context, one image per query.

**The questions:**
1. **Q1, few labels:** with only N labelled frames of a robot in its context (N = 5 first), and no training, how close does a VLM come to the trained regressors, which use the whole training set? The VLM's cost is inference only, so it is tested on the whole test set. The trained regressors are the reference; regressors fitted on N = 5 frames are not a meaningful baseline (Lotzi, 2026-12-08).
2. **Q2, transfer in context (the whiteboard claim):** do labelled examples of *other* robots in the context improve the estimate on a new robot? This is the in-context version of the encoder transfer.
3. **Q3, which access:** how do the Claude API, a Claude session driven in natural language, and a local VLM compare?

**Predecessor:** a one-off manual run, `src/visual_proprioception/DESIGN-ProprioceptionByClaude.md`. There, Claude estimated the AL5D pose by eye from contact sheets, calibrated on one labelled demonstration:
- heading (normalized RMSE 0.049) and distance (0.109) were recovered;
- height, wrist angle, wrist rotation and the gripper were not (correlation close to 0).

This design turns that run into a repeatable method with three backends, a fixed protocol and the baselines of the transfer experiments.

## The method

```
context:  system text (robot, fields, units, ranges, camera)
          + N examples: [image_i, pose_i]           (the target robot)
          + M examples: [image_j, pose_j, robot_j]  (other robots, Q2 only)
query:    one image of the target robot  ──>  VLM  ──>  {"field": value, ...}
```

- **One query per test frame.** Every frame is estimated independently: no video, and no earlier estimates in the context. A temporal filter (the EMA and Kalman filters of `visproprio_filters.py`) can be applied afterwards, as a separate method.
- **Fixed context.** The context is identical for every query of a run, so it is cached (see the backends). Only the query image changes.
- **Pose values in physical units.** The examples and the answer use the robot's units (degrees, the AL5D height and distance units, percent for the gripper). The VLM reads "heading 35°" more easily than "heading 0.62". The values are converted to normalized form for the evaluation, with the `POS_MIN`/`POS_MAX` of the robot exp/run (`to_normalized_vector`).
- **Structured answer, with an uncertainty per field** (see the next section). A value outside the range seen in the examples is kept but logged. An answer that does not parse is retried once; if it fails again, the frame is recorded as a failure, not replaced by a guess.

### The answer and its uncertainty

For every field, the VLM gives a value and a standard deviation `sigma`, both in the field's physical unit:

```json
{"height":   {"value": 4.2,  "sigma": 1.0},
 "heading":  {"value": 35.0, "sigma": 5.0},
 ...}
```

**The prompt asks for it plainly:**
- `sigma` is the size of the error expected on this image, so that the truth is within ±sigma about two times in three;
- a field that cannot be seen should get its typical value and a sigma close to its full range.

The by-eye run held such fields at typical values without saying so. Here that becomes visible in the answer.

**The evaluation of the uncertainty,** per field, over the test frames:
- **coverage:** the fraction of frames whose truth is within ±1 sigma (well calibrated: 0.68) and within ±2 sigma (0.95);
- **the mean normalized sigma** against the RMSE: is the model too confident, or too careful?
- **error and sigma:** the Spearman correlation between |error| and sigma. Does the model know which frames are hard?
- **the Gaussian negative log-likelihood,** a single number that rewards both accuracy and honest uncertainty. The mean predictor, with sigma equal to the training standard deviation, is its baseline.

**Use downstream:** the sigma is the measurement noise of the Kalman filter of `visproprio_filters.py`. The filtered variant (`+kalman`) weights each frame by its sigma instead of a fixed noise.

The trained regressors give no uncertainty, so this part has no learned baseline except the mean predictor.

### The prompt

The system text, written once per robot (in `prompts/<robot>.md`):
- **the robot:** name, kinematic structure in a few sentences, and its fields with unit and range. The range is the one in the examples, not `POS_MIN`/`POS_MAX`, so that it gives nothing away;
- **the camera:** where it looks from, which way is "up" for the robot, and whether the scene is real or simulated;
- **the answer format:** the JSON object, with the field names in the order of `position_fields(exp_robot)`.

It gives no hints about which visual cue belongs to which field. The by-eye run worked these out itself (dev3 heading scale, base-to-gripper distance). Adding such hints is a separate condition (`H` below).

The examples are interleaved: image, then a line `pose: {"height": 4.1, ...}`. For Q2, each example of another robot is preceded by its robot's name and fields, because the fields differ between robots.

## The backends

The three backends share one interface:

```python
class VLMBackend:
    def estimate(self, context, image) -> dict:   # {"field": value} or raises ParseFailure
    usage: dict                                   # tokens in/out, cached tokens, wall time
```

`context` is built once per run (`build_context(exp, examples)`). `image` is a uint8 tensor [3, H, W] from `load_frames`, sent as PNG.

### B1. Claude through the API (`backend: claude_api`)

- **The call:** the Messages API, through the `anthropic` SDK, as in `wsp_harness.py` of `_2026_12_07_one_shot_regressor` (images as base64 PNG blocks, usage recorded per call).
- **One call per test frame:** the system text and the examples, then the query image as the last user content block.
- **Prompt caching:** a `cache_control` breakpoint after the last example, so that every query after the first reads the context from the cache and pays only for the query image and the answer.
- **Cost: start small and ask (Lotzi, 2026-12-08).** The API is billed per query. Never start a B1 stage on hundreds of frames:
  1. run it first on a few frames (`max_test_frames` of 10 or less);
  2. read the tokens in `usage.json` and estimate the cost of the full test set;
  3. tell the user that cost and run the whole test set only after they agree.

  The stage enforces this: a paid backend refuses to send more than `max_paid_queries` (default 10) queries unless the exp/run sets `confirm_cost: true` (`check_cost` in `vlm_backends.py`).
- **The batch API** for the full runs. The queries of a run are independent, so they can go as one message batch at lower cost and without rate-limit handling. Interactive calls are for the smoke runs.
- **Parameters** (in the exp/run): `model` (default the strongest Claude model, as in the one-shot flow), `effort`, `max_tokens`. Thinking is allowed. The answer is read from the last text block.
- **Size:** a 256×256 image is about 90 input tokens, so 20 examples are about 2,000 tokens of images plus the labels and the system text.

### B2. Claude through natural language (`backend: claude_session`)

This is the by-eye run made repeatable: Claude is given a task in plain language and works on files. It covers what an API call cannot: looking at contact sheets, drawing its own aids (as the heading scale of the by-eye run), cross-checking two cameras, and revising.

- **Preparation:** `Prepare_VLMTask.ipynb` writes a task folder:
  - `examples/`: the example images, with their poses in `examples.csv`;
  - `queries/`: the query images, numbered, with no labels anywhere in the folder;
  - `TASK.md`: the system text above, plus the instruction to write `answers.csv`. It has one row per query image, and for each field two columns, `<field>` and `<field>_sigma`.
- **The run: unattended, with `claude -p`.** It is started by `Run_VLMTask.ipynb`, the stage of B2:
  - the working directory is the task folder, and the prompt is the content of `TASK.md`;
  - only the tools needed are allowed: reading files in the folder, writing `answers.csv` and its own scratch files there, and Python for drawing aids. No network, and nothing outside the folder;
  - `--output-format stream-json` saves the transcript and the usage;
  - the model and the effort are fields of the exp/run, as for B1.
- **Completion check:** after the run, the stage checks that `answers.csv` has a row for every query image and parses. Missing rows are failures; the stage does not re-run the session for them.
- **Blindness rule (as in the by-eye run):** the labels of the query images are not in the task folder. They are joined to `answers.csv` only by `Evaluate_VLMTask.ipynb`, after the run.
- **What it records:** the transcript of the session, `answers.csv` and any images Claude drew. The session may give answers for every query image or for keyframes only. Keyframes only (with interpolation) is a different method, `claude_session_keyframes`, and is reported separately, because it uses the order of the frames.
- **The cost:** one long session instead of hundreds of calls. It is less controlled: the context grows during the session, and later answers have seen the earlier query images.

### B3. A local VLM (`backend: local`)

- **The server:** a VLM served behind an OpenAI-compatible chat endpoint (`/v1/chat/completions`, images as base64 `image_url` parts), so one client covers every server.
- **The exp/run fields:** `base_url`, `model`, `max_tokens`, `temperature: 0`.
- **First setup: szenes** (MacBook Pro M3 Max, 64 GB):
  - **Server:** llama.cpp's `llama-server` (Homebrew, `/opt/homebrew/bin/llama-server`, version 0.5.0, checked 2026-12-08).
  - **Model:** Qwen3-VL-8B-Instruct, already downloaded to `Lotzi-Naplo-Work/models/`:
    - `Qwen3VL-8B-Instruct-Q8_0.gguf` (8.7 GB), the default;
    - `Qwen3VL-8B-Instruct-Q4_K_M.gguf` (5.0 GB), for a speed comparison;
    - `mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf` (0.75 GB), the vision projector, required for images.
  - **Start command:**
    ```
    llama-server -m <models>/Qwen3VL-8B-Instruct-Q8_0.gguf \
                 --mmproj <models>/mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf \
                 --port 8080 -c 32768 --temp 0
    ```
    The stage reads `base_url: http://127.0.0.1:8080/v1`.
  - **Process handling:** the stage starts the server itself, records its PID and stops it by that PID at the end (the PID rule of the global instructions).
  - **Context:** `-c 32768` leaves room for 50 small images and their labels. The first check of the smoke step is how many images the server accepts in one request.
- **Other machines:** vLLM on Norris (4 × A100 40 GB) for a larger model (Qwen3-VL 32B or InternVL3), if the 8B model is promising. Nothing is installed there for this yet.
- **Caching:** llama.cpp reuses the KV cache of an identical prompt prefix within a slot (`cache_prompt`, on by default), so the fixed context is processed once per run. vLLM has prefix caching.
- **Why it matters:**
  - no per-call cost and no data leaving the lab;
  - on the robot, a local VLM is the only deployable form;
  - a negative result for a 7B model alongside a positive one for Claude says how much of the effect is model scale.

## The conditions

Each condition is a separate `method` in the results:

| Name | Context | Question |
|---|---|---|
| `Z0` | system text only, no examples | zero-shot floor |
| `T<N>` | N examples of the target, N ∈ {1, 5, 10, 20, 50}; T5 first | Q1: compared with the regressors trained on the whole training set |
| `X<M>` | M examples of other robots, no target examples | Q2: zero-shot transfer from other robots |
| `X<M>T<N>` | M examples of other robots + N of the target | Q2: does other-robot context help T<N>? |
| `H` + any | the same, with a short paragraph of visual cues per field, written by a person | does knowing the cues help? |
| `2cam` + any | each example and query as a pair of cameras (AL5D `dev2` and `dev3`) | the by-eye run used both cameras |

**Choosing the N examples** (`example_selection`):
- **`random`:** `kshot_rows(n, N, seed)` on `vp_training`. This is the default.
- **`extremes`:** the frame at the minimum and at the maximum of each field, then random frames up to N (as in the by-eye run). It covers the range with few examples, but the regressors do not get this choice, so it is reported separately.

**The other robots for `X`:** robots that share a structure with the target. For a target arm, the other small arms (AL5D, SO-101, Koch) and one large arm (Panda); M = 10 frames per robot, random.

**Q2 answer:** `X<M>T<N>` better than `T<N>` means context from other robots transfers. It is the claim of the whiteboard.

**Q3 answer:** the same conditions on the three backends. B2 only for `T20` and `X10T20` on the AL5D, because it is slow and manual.

## Data and evaluation

**The robots and configurations** are those of the transfer flows (`proprio_transfer_norris.yaml`).
- **Order:**
  1. AL5D real (`random-both-cameras-video`, `dev2`), first: the by-eye baseline exists;
  2. SO-101 side and Koch laptop (small real arms);
  3. Panda (DREAM);
  4. G1 and the Inspire hand (simulated).
- **Level:** L1 (joints) first. The AL5D also at L2 (the IK fields of the by-eye run) and L3 (end-effector pose). A VLM may read a position in space better than a joint angle; this is the representation question of the Cluj redesign.
- **Segmented frames:** optional, as a later condition (`seg`). The idea-1 study suggests segmentation helps on the robot itself.

**The test frames:** all of `vp_testing` of the target, at the `frame_step` of the run (on szenes every 10th frame, 97 frames of the AL5D). With a paid backend, a few frames first (see B1). The examples come from `vp_training`, which consists of other demonstrations, so no test frame or its neighbours is in the context.

**Repetitions:** 3 seeds; the seed changes the examples (`random` selection) and, for the local backend, the sampling. With B1, also 3 repetitions of the same context, which measures the model's own variance.

**The metric:** normalized RMSE per field and its mean over the fields, as in the regressor stage, and the RMSE in physical units (`physical_errors`). Also the correlation per field, because the by-eye run showed fields with low RMSE and no correlation (wrist rotation 0.154 with correlation −0.06). A field held at its typical value is not estimated, even when its RMSE looks acceptable.

**The baselines,** on the same test frames, trained on the whole training set:
- the mean and the median predictor of the whole training set;
- R1-vgg19 and R1-vit with the MLP regressor;
- B4 (encoder trained on 100 target frames);
- the target's own encoder (the upper reference).

### The baseline stage

The night run's baselines (`selfvp_summary.csv`) cannot be used directly: they are not at L2 for the transfer targets, and they use another `frame_step`.

So the VLM flow runs its own baselines, on the same frames as the VLM:
- **Same frames.**
  - The baselines and the VLM stages load `vp_training` and `vp_testing` with the same `frame_step`, so they see the same test frames.
  - Neither caps the number of test frames (`max_test_frames: null`).
- **The estimators,** trained on the whole training set (`k_shots: [null]`):
  - `mean` and `median` (computed by every regressor stage);
  - R1-vgg19 and R1-vit (the training-free encoders of `TransferFlow.randproj_cnn` / `randproj_vit`, with the same seeds);
  - the target's own VGG-19 and ViT trained on `sp_training` (the upper reference).

  All of these go through the existing regressor stage (`visual_proprioception_transfer`, `Train_TransferRegressor.ipynb`) with the MLP regressor, unchanged.
- **B4 is not in the first version.** The local BerryPicker cannot limit an encoder's training to 100 frames. The `training_frames` option of the night code on Norris is not committed yet. B4 is added when that code is.
- **The mean and median of the N examples are not reported** (Lotzi, 2026-12-08). The VLM stage writes only the VLM rows; the reference NLL is that of the training-set mean.
- **Superseded (2026-12-08):** the first smoke run fitted the regressors at K = 5, 20 and 50 as well. Regressors fitted on 5 frames are not a baseline worth reporting; the flow now trains them on the whole training set only.

**Output:** `results.csv` in the format of the regressor stage (`target`, `method`, `regressor`, `seed`, `k`, `k_all`, `joint`, `rmse`, `rmse_physical`, `unit`, with `regressor: vlm-<backend>-<model>` and `k: N`), so the rows join `Compare_SelfVP` unchanged. Also:
- `predictions.csv`: every frame, the estimate and the truth;
- `calls.jsonl`: every request and answer, with usage and time;
- `failures.csv`.

## Implementation plan

New folder `src/_experimental/_2026_12_08_vlm_proprioception/`, following `_2026_12_07_one_shot_regressor`:

| File | What |
|---|---|
| `vlm_backends.py` | `VLMBackend`, `ClaudeAPIBackend` (Messages API, caching, batches), `LocalBackend` (OpenAI-compatible endpoint), `parse_answer` |
| `vlm_context.py` | `build_context`: system text, example selection, interleaved examples, other-robot blocks |
| `prompts/<robot>.md` | the system text per robot; `cues/<robot>.md` for condition `H` |
| `Run_VLMProprioception.ipynb` | the stage: loads frames (`load_frames`), builds the context, queries, writes the outputs (exp/run family `vlm_proprioception`, B1 and B3) |
| `Prepare_VLMTask.ipynb`, `Run_VLMTask.ipynb`, `Evaluate_VLMTask.ipynb` | B2: the task folder, the unattended `claude -p` run, and the join with the labels afterwards |
| `vlm_uncertainty.py` | coverage, sigma against RMSE, the error–sigma correlation, the Gaussian NLL |
| `vlm_flow.py`, `Flow_VLMProprioception.ipynb` | the flow over robots × conditions × backends × seeds, with `pending_only` |
| `src/test/.../test_vlm_proprioception.py` | `parse_answer`, `build_context` (no label of a test frame in a context), a fake backend that returns the training mean (its rows must equal the mean predictor) |

**Steps:**
1. **Smoke, all three backends, on szenes:** AL5D L2, `T20`, 20 test frames, one seed.
   - Check that the answers and the sigmas parse, and that the fake backend reproduces the mean predictor.
   - Check how many images Qwen3-VL accepts in one request.
2. **AL5D L2 against the by-eye run:**
   - B1 and B3 `Z0`, `T5`, `T20`, `T50`, 200 test frames, 3 seeds;
   - B2 `T20` once.
   - Report on the by-eye demonstration as well.
3. **Q1 on all robots:** B1 and B3 `T<N>` at L1, against the baselines at K = N.
4. **Q2:** B1 and B3 `X10`, `X10T5`, `X10T20` on the SO-101, the Koch and the Panda.
5. **Q3:** the three backends side by side, from steps 2–4. Report the failure rate of the local model.

## Expected results and risks

**Expected:**
- **Fields with a large visible change are read well:** heading, reach, large joints; small ones are not (wrist rotation, gripper), as in the by-eye run.
- **At small N:**
  - the trained regressors probably remain better on most fields; the question is how close the VLM comes with no training.
- **Q2 is open.** The fields of other robots differ, so examples of another robot can only teach how a pose looks in an image, not the values. This is the same obstacle as for the latents.

**Risks:**
- **Number formatting:** VLMs may round to typical values, or copy the nearest example. The test is the per-field correlation and the comparison with a nearest-example baseline.
- **The nearest-example baseline** (to add): return the pose of the example whose image is most similar (R1 latent distance). If the VLM does not beat it, it is only retrieving.
- **Memorization:** the DREAM Panda images are public and may be in a model's training data. The AL5D, SO-101 and Koch recordings are less likely to be.
- **Cost and time:** 200 frames × 3 seeds × conditions × robots. The batch API and caching for B1; B3 is limited by GPU time, not money.
- **Local models with few images per prompt:** if a model accepts only a few images, its `T<N>` is limited to that N, or the examples are tiled into one contact sheet. The tiled form is a separate condition.

## Decisions (Lotzi, 2026-12-08)

- **First target: the AL5D real at L2**, the IK fields (height, distance, heading, wrist angle, wrist rotation, gripper):
  - this is where the by-eye run gives a direct comparison;
  - the night-run targets at L1 follow.
  - The by-eye run used demonstration `2025_03_08__14_19_12` of `random-both-cameras-video`. Step 2 reports that demonstration separately, next to the 200 `vp_testing` frames.
- **The local models on szenes,** served by llama.cpp (see B3): Qwen3-VL-8B-Instruct (Q8_0), and Gemma 4 31B-it (Q8_0, `ggml-org/gemma-4-31B-it-GGUF`, downloaded 2026-12-08).
- **The second local model, from a US developer:** Google's **Gemma 4** (released 2026-04-02, Apache 2.0, image input). It comes in E2B, E4B, 26B-A4B (mixture of experts, 4B active) and 31B, all with GGUF builds and a projector (`mmproj`) for llama.cpp; llama.cpp supports it from build b8637 (szenes has 11146). On szenes (64 GB), the 31B at Q8_0 (about 33 GB) fits; the 26B-A4B is the faster choice. Other US options: Meta's Llama 4 (multimodal, but large and under the Llama community license), Microsoft's Phi-4 vision models (15B, short context), AI2's Molmo (strong at pointing, llama.cpp support not checked).
- **B2 runs unattended with `claude -p`** (see B2).
- **The VLM reports an uncertainty for each field** (see "The answer and its uncertainty").

## Implementation status (2026-12-08)

**Implemented** in this folder (`prompts/` holds `<configuration>_<level>.md`; only `al5d-real_L2.md` so far):

| File | What |
|---|---|
| `vlm_context.py` | physical units ↔ normalized, the system text (fields, units, ranges, answer format with sigma), `build_context`, `parse_answer` |
| `vlm_backends.py` | `ClaudeAPIBackend` (Messages API, `claude-opus-5-5` by default in the flow, adaptive thinking, `effort`, cached examples, server-side refusal fallback `fallbacks: "default"`), `LocalBackend` (OpenAI-compatible endpoint), `MeanBackend` (fake), `estimate` (one retry), `LocalServer` (starts llama-server, records its PID, stops it) |
| `vlm_uncertainty.py` | RMSE, correlation, mean sigma, coverage at 1 and 2 sigma, error–sigma Spearman, Gaussian NLL, NLL of the mean predictor |
| `Run_VLMProprioception.ipynb` | the stage (family `vlm_proprioception`) |
| `vlm_flow.py`, `Flow_VLMProprioception.ipynb` | the flow: the baseline stage (own encoders and R1 through the regressor stage), the VLM stages, the comparison |
| `Compare_VLM.ipynb` | the comparison (family `vlm_compare`): `all_results.csv`, `summary.csv`, `uncertainty.csv` |
| `src/test/_experimental/_2026_12_08_vlm_proprioception/test_vlm_proprioception.py` | 12 tests: parsing, units, context, the fake backend reproduces the mean predictor, the uncertainty measures |

**Not implemented yet:**
- B2 (`claude -p`): the `claude` CLI is not installed on szenes;
- the Batches API for B1;
- the conditions `X`, `H`, `2cam`, the `extremes` selection;
- the nearest-example baseline;
- B4;
- the `+kalman` variant.

**Checked on szenes (2026-12-08):**
- llama-server 0.5.0 loads Qwen3-VL-8B Q8_0 with its projector (capabilities `completion`, `multimodal`).
- One request with 20 example images and the query image (256×256) is accepted.
- **Speed:** about 3,400 prompt tokens, 9.8 s for the first query and 3.4 s for the next with the cached prefix.
- **Answer format:** the answer parses, with a sigma for every field. The labels of this check were random, so it says nothing about accuracy.
- B1 has not run: there are no API credentials on szenes (`ant auth login`, or `ANTHROPIC_API_KEY`).

**Plan change (Lotzi, 2026-12-08):** the regressors train on the whole training set; only the VLM gets 5 examples, and it is tested on the whole test set. The flow defaults are now: `k_shots: [null]`, `n_examples: [5]`, `max_test_frames: null`, the own encoders trained 10 epochs on all demonstrations. A paid backend is capped by `max_paid_queries` / `confirm_cost`.

**Runs on szenes** use every 10th frame and one seed (flow `VLM_szenes_01`). The full runs (`frame_step = 1`, three seeds) go to another machine.

**Result of `VLM_szenes_01` (2026-12-08)** (AL5D L2, T5, all 97 test frames; `paper-RAS2027-ProprioTransfer/results/vlm_szenes_01/RESULTS.md`):
- **Every answer of Qwen3-VL-8B is the exact pose of one of its 5 examples.** Its mean normalized RMSE is 0.308, against 0.259 for the mean of the training set and 0.224 for the own VGG-19 trained on the whole training set.
- **The nearest-example baseline is therefore required** before any VLM result can be read as proprioception.

**Gemma 4 31B on szenes (2026-12-08):**
- **Thinking:** with thinking on (the template default), the first frame took 160 s (1,577 hidden reasoning tokens at about 10 tokens/s), which would be 4.3 hours for 97 frames. The Gemma stage now starts llama-server with `--reasoning off` (`local_server.extra_args`), as Qwen runs; its model name is `gemma-4-31b-q8-nothink`.
- **Without thinking, Gemma still reasons in the visible answer** (about 500 tokens), because the prompt allows reasoning before the JSON. Unlike Qwen, it interpolates between the examples instead of copying one.
- **Memory:** with `ctx_size` 32768, the 33 GB model filled the 64 GB of szenes (about 46 GB wired, swap full). Generation fell from 8.5 to 1.5 tokens/s over 4 frames (85, 124, 155, 300 s).
- **Decision (Lotzi, 2026-12-08): Gemma runs with `ctx_size` 8192.** 5 examples, the query and the answer need about 2,600 tokens. If memory is still short, the next steps are the Q4_0 build (18 GB) or the 26B-A4B.
- **The run stopped after 4 of 5 test frames.** Its outputs were written from `calls.jsonl` with the stage's own parsing (`STOPPED_EARLY.md` in its data directory). Results, marked with an asterisk as 4 frames only, are in `paper-RAS2027-ProprioTransfer/results/vlm_szenes_01/RESULTS.md`.

## Implementation status of the best-practice designs (S0b, 2026-12-08)

Step S0b of `paper-RAS2027-ProprioTransfer/design/historic/PLAN-VLMComparison-Norris.md` is implemented:

| Item | Where |
|---|---|
| prompts P0 and P1 | `prompts/task_P0.md`, `prompts/task_P1.md`, `prompts/robots/<configuration>_<level>.md` (the robot description only); the stage parameter `prompt_version` (default P0, the earlier runs); `QUERY_TEXTS` in `vlm_context.py` |
| `context.md` | `context_markdown` in `vlm_context.py`: the system message, the user message with image placeholders, the llama-server command lines |
| the example selection | `vlm_selection.py`: `image_features` (ViT-B/16 on the CPU, cached per target and `frame_step` in the results folder of the stages), `select_examples` (`random`, `kmedoids` on an 80% subsample per seed, `pose_spread`; `fixed` for nested sets), `stand_in_scores`; the stage parameter `example_selection` (default `random`); `selection.json` per stage; `select_examples.py` for the seed sets |
| the copy check | `copy_check` in `vlm_uncertainty.py`: copy rate within 0.01 of the examples as written in the prompt, field copy rates, copied examples, distinct answers, sigma spread; `copy_check.json` per stage |
| the paired ratios | `Compare_VLM.ipynb`: `pairs` of the compare exp/run, `ratios.csv` with SUCCESS; `vlm_checks.csv` |
| the report | `vlm_report.py`: the estimator table (mean and spread over the seeds, ratios to the mean and the better R1, copy rate, stand-in scores), the paired ratios, the per-field correlations, the uncertainty summary |
| the flow | `vlm_flow.py`: `vlm_conditions` ({id, vlm, prompt_version, example_selection, seeds}) and `vlm_pairs`; run names `vlm_<id>_T<N>_<configuration>_<level>_s<seed>`; `method` and the estimator name are the condition ID |

**Checked (2026-12-08, Norris):**
- 27 unit tests pass. With the examples of `VLM_szenes_01`, P0 gives the documented system message exactly.
- A flow with the fake backend (`VLM_s0b_fake`, three conditions, two seeds, CPU only) ran every stage. Its P0 `random` seed-0 examples are rows 172, 151, 175, 10, 57 of `frame_step` 10, the examples of `VLM_szenes_01`, and its `context.md` holds the documented P0 system message.
- **A correction:** with the copy check of `DESIGN-VLM-Evaluation.md` (examples as written in the prompt, 2 decimals), Qwen with P0 in `VLM_norris_01` copies in **481 of 481** answers, not 479. The first count compared with the unrounded examples in normalized units, where the rounding exceeds the tolerance on the narrow height range.
