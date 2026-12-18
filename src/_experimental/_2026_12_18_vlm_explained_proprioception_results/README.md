# Explained proprioception: the results of steps 0, 2 and 2b (Norris, 2026-12-18)

The results of the first runs of `DESIGN-ExplainedProprioception.md` (since 2026-12-18 in `paper-2027-IROS-ProprioVLM/design/`):
can a VLM read the pose of the AL5D from one image if it first finds the parts of the robot and may
answer `null` (prompt P2), with or without a detailed robot description (`H`)? Compared with the
earlier prompt (P1) and with trained regressors, **all on the same 100 validation frames**. The
design holds the reasoning and the decisions; this folder holds the outputs, copied from the flow
workspaces on Norris.

![Normalized RMSE per field on the same 100 validation frames](figures/fields_2x3_same_100_validation_frames.png)

## The result

| Estimator (the same 100 `vp_validation` frames) | normalized RMSE | / median |
|---|---|---|
| R1-VGG-19 (training-free encoder, trained regressor) | **0.215** | 0.85 |
| ViT trained for proprioception | 0.224 | 0.88 |
| R1-ViT | 0.226 | 0.89 |
| VGG-19 trained for proprioception | 0.237 | 0.94 |
| the median, every field `null` | 0.254 | 1.00 |
| Gemma 4 31B, P1 | 0.285 | 1.12 |
| Qwen3.5-122B-A10B, P2 + H | 0.288 | 1.13 |
| Gemma 4 31B, P2 + H | 0.291 | 1.15 |
| Gemma 4 31B, P2 with the short description | 0.309 | 1.22 |
| Qwen3.5-122B-A10B, P2 with the short description | 0.315 | 1.24 |

- **The rule of step 2 is not met** by any P2 condition: none reads a field that P1 does not read.
  Every VLM is worse than answering `null` everywhere; every trained regressor is better.
- **Per field,** the VLMs come close to the trained regressors only on heading (Gemma P1 0.10
  against 0.09-0.12). On distance the regressors reach about 0.11, the VLMs 0.19-0.29. On
  wrist_rotation and gripper nothing beats the median.
- **H misleads Gemma on heading** when the arm reaches up: it takes the elbow, which the tilted
  camera shows at the lower edge, for the wrist, and answers about -70 for a true +60 (7 of 26 such
  frames).
- **The larger model reads no more.** Qwen3.5 gains from H (0.288 against 0.315) but reads only
  heading, and hardly abstains (at most 7% `null`; Gemma 44% on wrist_rotation).
- **Abstaining is right where it happens:** on the frames where Gemma with H answered `null`, P1
  was worse than the fallback. But on the frames it answered, it read no field better than P1.

## Step 2c: the corrected description H2

H2 (`../_2026_12_17_explained_proprioception/descriptions/al5d-real_L2_H2.md`) fixes the heading
rule of H, recalibrates distance from a camera fit on 22 hand-marked training frames, asks for
height, wrist_angle and gripper only in clear cases, and makes wrist_rotation always `null`.
Gemma with H2: **0.319, worse than H (0.291) and P1 (0.285)**. Heading improved over H (0.157
against 0.216) but not to P1 (0.099); wrist_rotation fell to the median (0.246); height, gripper
and distance got worse, because Gemma claimed the "clear case" on nearly every frame (height 4.0
on 88 frames, gripper 90 on 95). `figures/fields_2x3_with_H2.png`, `tables/compare_step2_to_2d/`.

## Step 2d: H3

H3 reads heading and distance by comparison with the examples and answers `null` in the other four
fields, always. Gemma with H3: **0.223, the best VLM result and the first below the median (0.254)**,
among the trained regressors (0.215-0.237). `figures/fields_2x3_P1_H_H2_H3.png`. The choices and
lessons of P1, P2, H, H2 and H3:
`paper-2027-IROS-ProprioVLM/design/SUMMARY-PromptsAndDescriptions.md`.

## Step 0

- **Corrupted frames** (displaced blocks of the image): 10 of 409 validation frames (2.4%), all
  confirmed by eye; about 36 of 905 training frames (4%). `figures/corrupted_candidates_*.png`: the 40
  highest scores of each set, `tables/corrupted_frames/`: the scores of every frame.
- **Gemma finds the parts:** base, forearm and wrist roughly right on 8 of 10 frames.
  `figures/step0_gemma_part_marks_10_frames.png`.

## What is here

| Path | Content |
|---|---|
| `report/SUMMARY.md` | the full report of `vlm_report.py` (its PDF is not committed: 13 MB; it is on Norris in `VLM_explained_step2/report_step2d_pdf/`): the errors, the reading verdict per field, the paired intervals, the abstention check, the repeatability, the trained baselines and the tracking plots |
| `figures/fields_2x3_same_100_validation_frames.png` | the figure above |
| `figures/fields_2x3_vlms_validation_vs_trained_test.png` | an earlier version, before the regressors were scored on the validation frames: the regressors there are on the test frames, so it compares through the median of each set only |
| `tables/compare_step2_and_2b/` | the comparison stage: `all_results.csv`, `reading_verdict.csv`, `step2.csv` (the rule), `field_pairs.csv` (the paired intervals), `abstention.csv`, `repeatability.csv` |
| `tables/trained_baselines_on_step2_frames.csv` | the regressors scored on the 100 frames (`baselines_on_frames.py`) |
| `runs/` | the parameters of the flows (`params_step0.yaml`, `params_step2.yaml`, `params_step2b.yaml`) and the script of the regressor stages |

## How the numbers were made

- **The VLMs:** `Flow_VLMProprioception.ipynb` with `runs/params_step2.yaml`, then `params_step2b.yaml`
  (Qwen added, only the new stages run). Gemma 4 31B Q8_0 and Qwen3.5-122B-A10B Q4_K_M through
  llama-server, thinking off, temperature 0, seed 0, the 5 k-medoids examples of `VLM_norris_02`.
  The 100 frames are evenly spaced over the 409 `vp_validation` frames (frame_step 2).
- **The trained regressors:** the stages of `VLM_norris_02` with their encoders reused, only the
  regressors fitted again, scored on the validation frames, then on the same 100 frames. A rerun on
  the test frames reproduces the encoder exactly but the regressor only to about 0.01 on average, so
  differences of that size between regressors mean nothing.
- **Validation, not test:** the prompts are still being chosen, so the test set is kept for the
  final run (step 4), and the training set is where the examples, H and the regressors come from.

The flow workspaces, with every answer of the VLMs (`calls.jsonl`), are on Norris under
`/mnt/vm_external_10TB/robi/berry_things/BerryPicker-Flows/`: `VLM_explained_step0`,
`VLM_explained_step2`, `VLM_explained_baselines_val`.
