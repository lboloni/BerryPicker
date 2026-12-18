# Explained proprioception: a VLM reads the pose from a description of the robot

**Moved (2026-12-18):** the current version of this document is `paper-2027-IROS-ProprioVLM/design/DESIGN-ExplainedProprioception.md`. This copy is no longer updated; edit the one in the paper repository.

**Status (2026-12-18): plan; the decisions are taken and the first version of `H` is written; prompt P2, the fallback and the measures that need no VLM call (intervals, reading verdict, positions-only estimate, abstention check, repeatability) are implemented (see "Implementation status"). The acquisition of `U` and `S` is not.** It builds on `../_2026_12_08_vlm_proprioception/` (called "the P1 flow" here) and is meant for the IROS VLM project.

**Reader:** the authors, and the Claude session that implements and runs it.

**Separate design:** [DESIGN-LearningFromExperience.md](DESIGN-LearningFromExperience.md), where the VLM improves its own prompt from its errors. This document covers only the detailed prompt: the description of the robot, and reading a frame with it.

## The idea

The earlier prompts (P0, P1) showed labelled examples and asked for the pose of a new image. Here the VLM is told what proprioception is for this robot, and reasons through it:

1. **Acquire, once per robot and camera:** a VLM studies the training set and writes a *robot description*. It says which parts exist, what they look like, where they are, and how each pose field shows in the image.
2. **Read, once per test frame:** the VLM gets the description, a few labelled examples and the new image. It first finds the parts, then decides for each field whether it can be read, then estimates it.
3. **Fall back:** a field that cannot be read is answered `null`, and the code puts in a typical value.

**Questions:**
- **Q1:** does reasoning through parts and visibility beat P1's comparison with the examples?
- **Q2:** does a description acquired from the pictures help, compared with the short general description of P1?
- **Q3:** is a description acquired with labels (supervised) better than one from pictures only (unsupervised)?

## Why change the approach

**The result to beat** (`VLM_norris_02`, real AL5D, 481 test frames, 3 seeds, normalized RMSE):

| Field | Gemma 4 31B, P1 | its correlation | mean of the training set | best trained regressor |
|---|---|---|---|---|
| heading | 0.129 | 0.85 | 0.250 | 0.087 |
| distance | 0.200 | 0.49 | 0.232 | 0.113 |
| wrist_angle | 0.242 | 0.28 | 0.235 | 0.188 |
| height | 0.296 | -0.01 | 0.255 | 0.186 |
| wrist_rotation | 0.335 | -0.02 | 0.285 | 0.323 |
| gripper | 0.396 | -0.01 | 0.296 | 0.330 |
| **average** | **0.266** | | **0.259** | **0.223** (R1-vit) |

The column of the training set is its **mean**. The **median** of the training set, the fallback of `G-P2-short`, `S` and `H`, averages **0.261** over the fields; that is the score of a model that always answers `null`.

- **Guessing costs more than abstaining.** Gemma loses to the mean on the four fields it does not read well. On wrist_rotation and gripper even the trained regressors lose to it.
- **Abstaining alone would beat the mean.** Gemma's heading and distance, with the training mean for the other four fields, average 0.233. This picks the fields after seeing the test results, so it is an indication, not a result. It also means that a lower average is not yet evidence of better reading (see "Separating reading from falling back").

**What the training images show** (30 `dev2` frames of `vp_training`, looked at on 2026-12-17):
- **The prompt describes the camera poorly.** P1 says it sees the robot "from the side and above". The view is nearly straight down, with the base at the right edge, about halfway up.
- **Parts have distinct looks that the prompt never mentions:** a black round base next to a green circuit board with a blue light, a silver forearm with yellow cables, white discs at the wrist, and square black-and-white markers on many parts.
- **Parts leave the image.** In several frames at large negative heading or large distance, the gripper is below the lower edge. The elbow is often cut off at the right.
- **The shadow of the gripper is visible on the table.** It is a candidate cue for height, which the VLMs do not read at all, while R1-vit does to some extent (0.186 against 0.255 for the mean).
- **Some frames are corrupted:** 3 of the 30 have displaced blocks of the image. The by-eye run saw the same.

## Related work

A brief search (2026-12-17), not a survey. The first paper was read in full; the others in part or from search summaries. **I found no work that acquires a description of a robot from its training images and then uses it to read the robot's pose.** The pieces exist separately:

| Work | What it does | Difference from this plan |
|---|---|---|
| [Liang 2025, Training-Free Robot Pose Estimation](https://arxiv.org/html/2512.06017) | **The closest.** GPT-5.1, Gemini 3 Pro, Sonnet 4.5 and Qwen3-VL read the Panda's joint angles from one image, given one labelled reference image. Errors are about 0.4–0.65 rad (23–37°); more reasoning tokens did not help | no robot description, no part-by-part reasoning, no visibility handling, no mean-predictor baseline |
| [PoseLess](https://arxiv.org/abs/2503.07111) | fine-tunes Qwen2.5-VL-3B to map images of a robot hand to joint angles | trained on synthetic pairs |
| [CtRNet-X](https://arxiv.org/abs/2409.10441) | a fine-tuned CLIP decides which robot parts are visible; only their keypoints are used for the camera pose | supports the visibility step; trained, with a known robot model |
| [KptLLM](https://arxiv.org/abs/2411.01846) | says what a keypoint is, then locates it ("identify-then-detect"); this order raised accuracy from 87.7 to 91.7 PCK | supports the order parts first, then values; trained |
| [CapeLLM](https://arxiv.org/abs/2411.06869) | finds keypoints from text descriptions, without example images | the descriptions are written by hand; trained |
| [LLMs as Visual Explainers](https://arxiv.org/abs/2311.11904) | an LLM improves class descriptions using the errors on labelled images | supports the supervised version; classification with CLIP |
| [Verbalized Machine Learning](https://arxiv.org/abs/2406.04344) | the model's parameters are a text, improved by an optimizer LLM on training batches; includes regression | the general form of the supervised version; not about robots |
| [MeasureBench](https://arxiv.org/abs/2510.26865) | VLMs read measuring instruments with about 30% accuracy at best | **a warning:** they recognize things well but turn positions into numbers badly |
| [Does VLM Classification Benefit from LLM Description Semantics?](https://arxiv.org/abs/2412.11917) | asks whether gains from descriptions come from their meaning | why the general description is kept as a control |

The candidate contribution is the combination: an acquired description, part-by-part reading, and explicit abstention, compared with trained regressors and the mean.

## Part 1: acquiring the description

### What it contains

One Markdown file with fixed sections, at most about 900 words:

1. **The view:** where the camera is, which way is up for the robot, and fixed landmarks with their image positions.
2. **The parts,** from base to fingers. For each: color, shape, distinguishing marks, what it connects to, the usual image region, and what it can be confused with.
3. **The fields.** For each of heading, distance, height, wrist_angle, wrist_rotation and gripper: what it means physically, which parts must be visible, what changes in the image as it grows, and what else causes a similar change.
4. **Visibility:** when parts leave the image or hide each other, and which fields are then unreadable.
5. **Calibration (supervised only):** image appearance against value, such as "arm toward the upper left: heading about 40".

Image positions are written from 0 to 1000 in x and y, from the upper left corner. The reader uses the same convention.

### What each version may see

| | Unsupervised (`U`) | Supervised (`S`) |
|---|---|---|
| training images | yes | yes |
| field names, meanings, units, robot limits | yes | yes |
| poses of the training images | **no** | yes |
| sections | 1–4 | 1–5 |
| refinement on labelled training frames | no | yes, at most 3 rounds |
| fallback value | middle of the robot's range | median of the training set |

- **`U` cannot learn the zero or the sign of a field** from pictures alone. That comes from the few labelled examples at reading time. `U` therefore uses exactly N labels.
- **The median needs the training labels,** so `U` cannot use it honestly. On the AL5D this costs little: the middle of the range is close to the training median on every field except heading (-0.2 against -14.9) and distance (6.5 against 6.1).

### The procedure

**Unsupervised,** four calls to the writer VLM:
1. **Parts:** 16 training images chosen by k-medoids (reads no label); write sections 1 and 2.
2. **Motion:** 8 pairs of consecutive-in-time images; say which part moved and how. This separates what moves from what is fixed.
3. **Fields and visibility:** from 1 and 2 and the field meanings, write sections 3 and 4.
4. **Check:** 8 unseen training images; apply the description, list what does not match, and correct it.

**Supervised:** the same, with these changes:
- **Field strips:** for each field, 6 training images ordered by its value, with the values, for sections 3 and 5. The other fields should vary within a strip, so that the writer does not credit the wrong cue.
- **Refinement:** the reader estimates 30 training frames. The writer sees the 8 worst answers with images, truth and reasoning, and revises the description. A revision is kept only if the error falls on 30 *other* training frames.

**Rules:**
- The writer only sees `vp_training`. Prompts are developed on `vp_validation`. `vp_testing` is used once, for the final run.
- Corrupted frames are left out of the writer's images. They stay in the test set, as for every other method.
- Every description is saved with its prompts, its image rows and the writer's model.

### A reference description

A third description, `H`, is [descriptions/al5d-real_L2_H.md](descriptions/al5d-real_L2_H.md). Claude Code wrote it on 2026-12-17 from about 60 labelled frames of `vp_training`, as a best guess; no person has corrected it yet. Its numbers were read by eye and are approximate.

**What `G-P2-H` measures.** `H` was written by a stronger model than the reader, from labelled frames, and it contains calibration (image appearance against value). So `G-P2-H` / `G-P2-short` is the worth of a *supervised, well-written* description, not of a description as such; it is closest to `S`, not to `U`. The paper must say so. **The 60 frames were not recorded,** so it cannot be checked whether they include the 5 k-medoids examples of the reading prompt. `H` states general cues, not the poses of single frames, so the effect should be small, but it cannot be excluded. Corrected versions of `H`, and `U` and `S`, record the rows of every image they were written from (see "The procedure"), and leave out the example rows of the reading prompt. It shows how far a good description can take the reader. If `H` does not help, acquiring one automatically will not either, so **it is tested first**.

## Part 2: reading a frame

One query per frame, as before. The system message holds the task, the description, the fields and the answer format. The user message holds the N examples and the new image. The core of the new prompt, P2 (shortened; the full text is `prompts/task_P2.md`):

```
Work in this order.

0. THE MOST IMPORTANT RULE: say when you cannot see it. null is a good answer; a number not read
   from the image is the worst answer. Every field starts as not readable.

1. PARTS. For each of base, shoulder, elbow, forearm, wrist, gripper, fingers, write:
   <part>: <visible, partly visible or not visible>; at (x, y); recognized by <what you see>

2. FIELDS. For each field, write:
   <field>: needs <parts>; evidence: <the detail and its position, or "none">; readable: <yes or no>;
   compared with the examples: <which are lower, which are higher>; estimate <value or null>

3. The JSON object. Unreadable fields have the value null.
```

**The starting table of fields and parts** (to be corrected in `H`):

| Field | Parts needed | Expected cue in `dev2` |
|---|---|---|
| heading | base, and forearm or wrist | direction of the arm around the base |
| distance | base, wrist | length from the base to the wrist in the image |
| height | wrist | size of the wrist; gap between gripper and shadow |
| wrist_angle | wrist, gripper | how long the gripper looks from above |
| wrist_rotation | gripper | tilt of the finger plane and its markers |
| gripper | both fingers | gap between the fingers |

**The fallback is in the code, not in the VLM.** The code replaces `null` with the fallback value and records that it did. The VLM then never has to know or copy the median, and every fallback can be counted. Its sigma is the training standard deviation for `S` and `H`, and the range divided by √12 for `U`.

**Number of examples:** N = 5, the k-medoids sets of `VLM_norris_02`, so that the results pair with P1. N = 1 is a second step: if the description works, fewer numbers should be needed.

## Evaluation

### Conditions

All use Gemma 4 31B, thinking off (stronger models: see "Models and machines"), the same 5 examples and the same frames. It is the only local model that read any field well.

| ID | Prompt | Description | Status |
|---|---|---|---|
| `G-P1` | P1 | short, general | exists (`G-P1-kmedoids`) |
| `G-P2-short` | P2 | the same short one | new |
| `G-P2-U` | P2 | unsupervised | new |
| `G-P2-S` | P2 | supervised | new |
| `G-P2-H` | P2 | the reference `H` | new |
| `G-P2-H-rep` | P2 | the reference `H`, a second identical run | new: repeatability, step 2 only |

Derived without VLM calls, for every P2 condition: `+positions` and `+positions-fit`, and `G-P1+fallbacks-of-<condition>` (see "Separating reading from falling back").

| Question | Paired ratio |
|---|---|
| Q1, the reasoning | `G-P2-short` / `G-P1` |
| Q2, the description | `G-P2-U` / `G-P2-short` |
| Q3, the labels | `G-P2-S` / `G-P2-U` |
| the possible gain | `G-P2-H` / `G-P2-short` |
| positions against reading | `G-P2-H+positions` / `G-P2-H` |
| only abstaining? | `G-P1+fallbacks-of-G-P2-H` / `G-P2-H` |

SUCCESS keeps its meaning: below 1 in the mean and in every seed.

`G-P2-short` and `G-P2-H` use the training median as fallback. For Q2 and Q3, every condition is also scored with the same fallback, the median, so that the ratios do not measure the choice of fallback.

### Separating reading from falling back

A model that always answers `null` scores the median (0.261, the training median; the table above gives the mean, 0.259) and beats today's VLMs. So every condition also reports, per field:
- **the fallback rate;**
- **error and correlation on the answered frames only,** beside the error of the median on those same frames;
- **the abstention check:** on the frames it declined, the error P1 made there. Good abstention declines frames where P1 was worse than the median;
- **`G-P1` with the fallbacks of `G-P2` applied to it** (estimator `G-P1+fallbacks-of-G-P2-…`). If this equals `G-P2`, the gain came only from abstaining. It needs no new VLM calls.
- **On the frames `G-P2` answered, `G-P2` against `G-P1`** on those same frames, with the paired interval. This, not a lower average, is the evidence of better reading.

**Confidence intervals (added 2026-12-18).** 100 frames and one seed are noisy, and the answers are not fully repeatable even at temperature 0 (frame 55: wrist_rotation `null` in one run, 75 in another). So every comparison of two conditions, and every comparison with the fallback value, carries a 95% paired bootstrap interval of the difference of RMSE, over the frames, resampled within each seed. A difference counts only if its interval excludes 0.

**Repeatability (added 2026-12-18).** `G-P2-H` is run twice with the same settings (`G-P2-H-rep`, flow parameter `vlm_repeats`). Per field: how often exactly one of the two runs is `null`, the mean difference of the values where both answered, and the interval of the difference of their RMSE. A difference between two conditions no larger than this means nothing.

**Positions-only estimate (added 2026-12-18; was a fallback in "Risks").** P2 already writes the position of each part, so the code can compute heading and distance from them without any new VLM call:
- `<condition>+positions`: heading is the direction from the base to the wrist (else the gripper, the fingers or the forearm; not the elbow, which the tilt of the camera moves down in the image), with H's convention, 0 to the left and positive toward the top; distance is the length from the base to the wrist, turned into inches with H's table. The base is the median of its marks over all frames, which needs no label. It uses only what the VLM already had: H and its own marks.
- `<condition>+positions-fit`: a straight line from the same two measures to the labels, fitted on the *other* demonstrations of the same frames (leave one demonstration out). **It reads test labels, so it is an upper bound of what the marks hold, not a method.**
- Where the marks are missing, the answer of the VLM is kept. The other four fields are always the VLM's.

If `+positions` beats the VLM's own heading or distance, the VLM finds the parts but turns them into numbers badly (MeasureBench), and the code should do the conversion.

**Visibility check:** a person marks the gripper as visible or not in 50 validation frames. This gives the accuracy of the visibility step, on which the fallback depends.

**A field counts as read** if its correlation on answered frames is above 0.3, the 95% interval of its error there minus that of the fallback value is below 0, and it is answered in at least half of the frames (`reading_verdict.csv`).

## Implementation

The smallest change: reuse the stage, the backends, the example selection and the comparison of the P1 flow.

| File | Change |
|---|---|
| `../_2026_12_08_vlm_proprioception/prompts/task_P2.md` | new: the prompt above |
| `.../vlm_context.py` | `P2` in `QUERY_TEXTS` and in the range lines; the description read from the path of the exp/run; `parse_answer` accepts `null` |
| `.../Run_VLMProprioception.ipynb` | the fallback, and a `<field>_fallback` column in `predictions.csv`; the copy check on answered fields |
| `.../vlm_uncertainty.py`, `vlm_report.py` | the measures on answered frames, the fallback rate |
| `.../vlm_flow.py` | `description` as a property of a condition; the acquisition stages before the reading stages |
| here: `acquire.py`, `Acquire_Description.ipynb` | the writer: image choice, calls, refinement (exp/run family `robot_description`) |
| here: `prompts/acquire_*.md`, `descriptions/al5d-real_L2_H.md` | the writer's prompts; the reference description (written) |
| `src/test/_experimental/...` | `null` parsing; the fallback; an all-`null` backend reproduces the median predictor; no pose reaches the `U` writer |

P0 and P1 must give exactly their present prompts (the existing test).

**The writer** is the same local model as the reader, Gemma first. No paid API is used.

## Models and machines

Gemma 4 31B carries the main conditions, because the P1 results exist for it. A stronger open model is then run with the best description, as a question of scale.

| Machine | Memory for models | Use |
|---|---|---|
| **Norris** | 4 × A100 40 GB, 160 GB in all | the final runs; the only machine for a model larger than Gemma 4 31B |
| **Glassy** | one RTX 5090, 32 GB; 128 GB of main memory | development and the 100-frame runs, with Gemma 4 31B at Q4_0 (18 GB). A larger model would run partly from main memory, slowly |

**Candidates for the stronger model** (sizes from one web guide; check them and the llama.cpp support on the Hub first):

| Model | Size | Fits on Norris |
|---|---|---|
| Qwen3.5 122B | about 81 GB | 3 GPUs |
| Qwen3-VL 235B | about 143 GB | all 4 GPUs, with little room for the context |

- **The GPUs are shared.** On 2026-12-08 another user held two of the four; check before planning a run.
- **Larger is not certain to be better.** In Liang 2025, Qwen3-VL 235B had a larger error than the 30B (0.553 against 0.395 rad).
- **Q4_0 and Q8_0 Gemma are different conditions.** Results from Glassy are used to choose prompts, and are not mixed with those of Norris.

## Steps and decision points

| Step | What | Continue if |
|---|---|---|
| 0 | Count the corrupted frames. Check on 10 images that Gemma locates the base and the wrist sensibly | it finds the parts; otherwise go to a stronger model at once |
| 1 | Write `H` (first version done, 2026-12-17; corrected versions later) | – |
| 2 | Implement P2, `null` and the fallback. Run `G-P2-short`, `G-P2-H` and `G-P2-H-rep` on about 100 `vp_validation` frames, seed 0, with `G-P1` on the same frames | `G-P2-H` reads (by the rule of "Separating reading from falling back") **at least one field that `G-P1` does not read**; heading alone, which P1 already reads, is not enough (`step2.csv`). The difference must exceed the repeatability. At most 3 versions of P2 |
| 2b | The same frames with a stronger model on Norris, `P2-short` and `P2-H` | decides which models enter step 4 |
| 3 | Implement the acquisition. Run `U` and `S` on the same validation frames; read the descriptions for invented parts | `U` or `S` is better than `short` |
| 4 | Freeze the prompts. Final run: 481 test frames, 3 seeds, all conditions | at least 3 fields read, and below the mean in every seed: go to step 5 |
| 5 | N = 1; a second robot (SO-101 or Panda), with a newly acquired description | – |

**Running time:** P1 took 16.8 s per frame for 464 output tokens. P2 should write about twice as much, so about 35 s per frame. On two GPUs that is about 30 minutes per condition in step 2, and about 7 hours per condition in step 4, or 28 hours for the four new ones. Step 2 measures the real time.

## Risks

- **Finding parts is not measuring.** MeasureBench suggests the VLM may name the wrist correctly and still get the number wrong. The `+positions` estimators test this from step 2 on, at no cost in VLM calls.
- **Some fields may not be in the image.** At 256×256 the finger gap is a few pixels, and the trained regressors fail on it too. Then the right answer is the fallback, and the claim is knowing what cannot be seen, not reading all six fields.
- **Invented evidence.** The VLM may describe parts that are not there. The visibility check and the reading of the descriptions are there to catch this.
- **The markers on the robot** are strong cues that most robots lack. The description may use them, but the paper must say so; the second robot shows whether the method works without them.
- **The labels are the commanded pose,** not the measured one, so part of the error is lag. This is the same for every method.

## Decisions (Lotzi, 2026-12-17)

1. **The fallback for `U`** is the middle of the robot's range.
2. **The writer** is Gemma only; no paid API.
3. **`H`** is Claude's best guess for now; corrected versions come later. If `H` fails in step 2, its errors are checked before the idea is given up.
4. **Stronger VLMs** may be used on Norris or Glassy.

## Implementation status (2026-12-17)

**Implemented,** in `../_2026_12_08_vlm_proprioception/`:
- `prompts/task_P2.md`, and `null` answers, accepted for P2 only. P0 and P1 are unchanged.
- **The exp/run fields** `description` (a path from `src/_experimental`; null: the short description) and `fallback` (`median` or `middle`). A flow sets both per condition.
- **The measures** on answered frames, the fallback rate and the error of the fallback value, in `uncertainty.csv` and in the report; `<field>_fallback` in `predictions.csv`.
- **`vlm_test_group`** in the flow: `vp_validation` to develop a prompt.
- **`fake_null`**, a backend that reads nothing; it reproduces the fallback.
- **A repair:** since `63bf8f0` (2026-12-09), `vlm_flow.py` went over every robot configuration instead of those asked for.

**Implemented 2026-12-18,** in `analysis.py` (here), called by `Compare_VLM.ipynb` and shown by `vlm_report.py`; tests in `src/test/_experimental/_2026_12_17_explained_proprioception/test_analysis.py`:
- the paired bootstrap intervals per field and pair (`field_pairs.csv`);
- the reading verdict per field (`reading_verdict.csv`) and the rule of step 2 (`step2.csv`);
- `G-P1` with the fallbacks of every P2 condition, and the abstention check (`abstention.csv`);
- the repeatability of the pairs in `vlm_repeats` (`repeatability.csv`);
- the `+positions` and `+positions-fit` estimators;
- `fallback.json` in every VLM stage: the fallback value and sigma, which the measures need.

A model-free smoke flow (`VLM_explained_analysis_smoke`, Norris, 2026-12-18: fake backends, 12 validation frames, 2 seeds) ran the whole chain and the report. It shows only that the code runs: the fake backends write no PARTS, so the positions estimate was tested only by the unit tests.

**Not implemented:** the acquisition (`U`, `S`).

## Step 0 (Norris, 2026-12-18)

**Corrupted frames** (`count_corrupted.py`, frame_step 2). A damaged frame differs from both of its neighbours, while they resemble each other; the score is the smaller difference to a neighbour over the difference between the neighbours. The scores are 0.6 for most frames (90% below 0.68), with a separate tail. The highest 40 of each group were checked by eye:
- **vp_validation: 10 of 409 frames (2.4%),** all with a score of 1.8 or more, all confirmed; none of the next 30 (1.2 and below) is damaged. Demonstration 0: 4, demonstration 1: 6.
- **vp_training: about 36 of 905 (4%).** Every frame above 2.3 is damaged (35); between 1.7 and 2.3 about one in four. Two damaged neighbours lower each other's score, so these counts are a lower bound. The earlier "3 of 30" was a small sample.

**Does Gemma locate the parts?** (`VLM_explained_step0`: Gemma 4 31B Q8, thinking off, P2 with `H`, k-medoids examples, 10 evenly spaced validation frames, seed 0; the marks drawn by `show_marks.py`.) **Yes; go on to step 2.**
- The base, forearm and wrist marks are roughly right on 8 of the 10 frames. On row 317 the hand marks are on the table, about 150 of 1000 short of the hand at the upper edge; on row 408 they are slightly off the hand.
- The base is always given as (710, 500), H's position, close to the real one.
- The heading follows the truth (40 against 44, -30 against -34, 40 against 42), with a few misses of about 20 degrees.
- **Gemma hardly abstains:** wrist_rotation was `null` on 2 of 10 frames, every other field was answered, the gripper always, although H asks for `null` unless two finger markers are found. Step 2 measures whether this costs.
- 27 s per frame on one A100 (3,082 input and about 720 output tokens), every answer parsed. ctx_size 16384 needs 38 of the 40 GB of an A100.

**Smoke run** (`VLM_explained_smoke`, szenes, Qwen3-VL-8B, 4 validation frames). It checks the code; 4 frames say nothing about accuracy.
- Every answer parsed at the first attempt, in 16-20 s per frame.
- **Qwen does not really look for the parts.** In the answer inspected with `H`, it gave the wrist the position that `H` states for the base, (710, 500).
- **Qwen rarely abstains:** 1 of 24 fields with `H`, none with the short description.
- **Gemma 4 31B on single frames** (szenes, 2026-12-17) does look for the parts, and its positions are roughly right. Before the stricter wording it answered no `null` on the one frame tried; P2 and `H` were then made stricter about abstaining, the gripper and wrist_rotation. The three frames tried after that are in [DESIGN-LearningFromExperience.md](DESIGN-LearningFromExperience.md).
- **A rule of `H` to check:** "fingers stick out fully: wrist_angle 0 to -25" did not fit frame 55 (true value -16, fingers hardly visible).

## Step 2 (Norris, 2026-12-18)

`VLM_explained_step2`: Gemma 4 31B Q8, thinking off, the k-medoids examples (frame_step 2), 100 evenly spaced `vp_validation` frames, seed 0; the comparison without the step-2b stages is kept in `compare_step2_only/` of the flow. Normalized RMSE averaged over the fields, with the 95% paired interval of the difference:

| Estimator | RMSE | against |
|---|---|---|
| the median, every field `null` | **0.254** | |
| `G-P1+fallbacks-of-G-P2-H` | 0.279 | `G-P2-H`: same [-0.030, 0.009] |
| `G-P1` | 0.285 | |
| `G-P2-H+positions-fit` (upper bound) | 0.289 | `G-P2-H`: same [-0.012, 0.007] |
| `G-P2-H` | 0.291 | `G-P1`: same [-0.013, 0.024]; `G-P2-short`: same [-0.038, 0.001] |
| `G-P2-short` | 0.309 | `G-P1`: **worse** [0.013, 0.035] |
| `G-P2-H+positions` | 0.321 | `G-P2-H`: **worse** [0.021, 0.041] |

**The rule of step 2 is not met.** `G-P1` reads heading (correlation 0.91) and distance (0.54). `G-P2-H` reads distance (0.62) but no longer heading (0.48); `G-P2-short` reads heading only. No P2 condition reads a field that P1 does not. Every VLM condition is still worse than answering `null` everywhere.

- **Repeatability:** `G-P2-H-rep` gave exactly the answers of `G-P2-H` on every frame (temperature 0, the same seed and server). On this machine identical runs do not differ; the uncertainty of a comparison is that of the choice of frames, which the paired intervals carry.
- **Abstention works where it is used.** `G-P2-H` declined wrist_rotation on 44% of the frames, the gripper on 10%, height on 4%. On those frames P1 was worse than the fallback value (wrist_rotation 0.276 against 0.242, gripper 0.485 against 0.342, height 0.409 against 0.254). On the frames it answered, `G-P2-H` was not better than P1 in any field. P1 with the fallbacks of `G-P2-H` is the best VLM estimator (0.279), so the gain of P2 is abstaining, not reading.
- **Positions are not the missing step.** Heading and distance computed from Gemma's marks with H's numbers are worse than its own answers. Fitted on the labels of the other demonstration (an upper bound), they read heading and distance, but the heading of the marks (difference to the fallback -0.05) is far from P1's direct reading (-0.14).
- **The error of H on heading** (Decision 3: the errors of `H` are checked before the idea is given up). Nearly all of it is in the frames where the arm reaches up (true heading above 40: mean error -37, RMSE 68 degrees, against -15 and 19 for P1). In 7 of these 26 frames Gemma answered -65 to -80 for a true 51 to 75: following H's rule, "the direction of the silver tube from the elbow to the wrist", it takes the box at the lower edge, which is the elbow moved down by the tilt of the camera, for the wrist, and reads the arm as pointing down. A corrected `H` would take the heading from the direction from the base to the hand, found first by its white disc and fingers, and say that the elbow is the part near the lower edge. Not done: whether to write this version (one of the at most 3 versions of step 2) is the authors' decision.

## Step 2b (Norris, 2026-12-18)

Qwen3.5-122B-A10B (unsloth Q4_K_M GGUF, 77 GB, on `/mnt/ssd2/vlm_models/qwen35-122b/`), thinking off, one llama-server over the 4 A100s, on the 100 frames of step 2 (`Q35-P2-short`, `Q35-P2-H`, added to `VLM_explained_step2` with `run_only`). About 30 s per frame on one server; 1 h for the two conditions. Every answer parsed. The first start failed because the stage's readiness check did not retry a read timeout while the server loaded; fixed in `vlm_backends.py`.

| Estimator | RMSE | against |
|---|---|---|
| `Q35-P2-H` | 0.288 | `G-P2-H` 0.291: same [-0.021, 0.014]; `Q35-P2-short`: **better** [-0.047, -0.008] |
| `Q35-P2-short` | 0.315 | `G-P2-short` 0.309: same [-0.012, 0.025] |
| `Q35-P2-H+positions` | 0.284 | `Q35-P2-H`: same [-0.012, 0.006] |

- **The larger model does not read more.** Both Qwen conditions read heading only (by the rule), so the rule of step 2 is not met; neither is better than its Gemma counterpart.
- **H helps Qwen** (0.288 against 0.315), mainly in height, wrist_angle and heading (0.141, against Gemma's 0.216 with H; whether Qwen avoids Gemma's elbow-for-wrist error was not checked), but its distance is worse (0.286).
- **Qwen hardly abstains:** at most 7% `null` in any field (wrist_rotation), against Gemma's 44%.
- Decision of step 2b: no model enters step 4 on the strength of step 2; see "The trained baselines on the same frames".

## The trained baselines on the same frames (2026-12-18)

The regressor stages of `VLM_norris_02` (the VGG-19 and ViT encoders trained for proprioception, R1-VGG-19, R1-ViT; seeds 0-2) were scored on the validation frames (`VLM_explained_baselines_val`: the encoders of `VLM_norris_02` linked, not trained again; only the regressors fitted again, with the same data, seeds and settings), then on exactly the 100 frames of step 2 (`baselines_on_frames.py`; the labels agree frame by frame). A rerun of the VGG-19 stage of seed 0 on the test frames reproduces the encoder (latents within 0.001, identical median and mean) but not the MLP bit for bit: 0.237 against 0.226 averaged over the fields, mostly in wrist_rotation and gripper. Differences of about 0.01 between trained estimators mean nothing.

| Estimator, the same 100 validation frames | RMSE | / median |
|---|---|---|
| R1-VGG-19 | **0.215** | 0.85 |
| ViT trained for proprioception | 0.224 | 0.88 |
| R1-ViT | 0.226 | 0.89 |
| VGG-19 trained for proprioception | 0.237 | 0.94 |
| median, every field `null` | 0.254 | 1.00 |
| `G-P1` | 0.285 | 1.12 |
| `Q35-P2-H` | 0.288 | 1.13 |
| `G-P2-H` | 0.291 | 1.15 |

Per field, the VLMs come close to the trained estimators only on heading (`G-P1` 0.10 against 0.09-0.12); on distance the trained estimators are near 0.11, the VLMs 0.19-0.29; on height and wrist_angle the trained estimators are at or below the median and every VLM above it; on wrist_rotation and gripper no estimator beats the median. Figure: `plot_fields.py` (in the report of `vlm_report.py` with the reference `VLM_explained_baselines_val/on_step2_frames`).
