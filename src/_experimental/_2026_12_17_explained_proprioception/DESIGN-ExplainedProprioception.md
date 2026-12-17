# Explained proprioception: a VLM reads the pose from a description of the robot

**Status (2026-12-17): plan; the decisions are taken and the first version of `H` is written; prompt P2 and the fallback are implemented (see "Implementation status"). The acquisition of `U` and `S` is not.** It builds on `../_2026_12_08_vlm_proprioception/` (called "the P1 flow" here) and is meant for the IROS VLM project.

**Reader:** the authors, and the Claude session that implements and runs it.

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

A third description, `H`, is [descriptions/al5d-real_L2_H.md](descriptions/al5d-real_L2_H.md). Claude Code wrote it on 2026-12-17 from about 60 labelled frames of `vp_training`, as a best guess; no person has corrected it yet. Its numbers were read by eye and are approximate. It shows how far a good description can take the reader. If `H` does not help, acquiring one automatically will not either, so **it is tested first**.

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

| Question | Paired ratio |
|---|---|
| Q1, the reasoning | `G-P2-short` / `G-P1` |
| Q2, the description | `G-P2-U` / `G-P2-short` |
| Q3, the labels | `G-P2-S` / `G-P2-U` |
| the possible gain | `G-P2-H` / `G-P2-short` |

SUCCESS keeps its meaning: below 1 in the mean and in every seed.

`G-P2-short` and `G-P2-H` use the training median as fallback. For Q2 and Q3, every condition is also scored with the same fallback, the median, so that the ratios do not measure the choice of fallback.

### Separating reading from falling back

A model that always answers `null` scores the median (0.261) and beats today's VLMs. So every condition also reports, per field:
- **the fallback rate;**
- **error and correlation on the answered frames only,** beside the error of the median on those same frames;
- **the abstention check:** on the frames it declined, the error P1 made there. Good abstention declines frames where P1 was worse than the median;
- **`G-P1` with the fallbacks of `G-P2` applied to it.** If this equals `G-P2`, the gain came only from abstaining. It needs no new VLM calls.

**Visibility check:** a person marks the gripper as visible or not in 50 validation frames. This gives the accuracy of the visibility step, on which the fallback depends.

**A field counts as read** if its correlation on answered frames is above 0.3, its error there is below that of the median, and it is answered in at least half of the frames.

## Learning from experience

(Lotzi, 2026-12-17.) The VLM predicts, sees what was wrong, works out why, and writes corrections for itself. The corrections stay in the prompt, so the system develops its own prompt. The implementation plan is [PLAN-LearningFromExperience.md](PLAN-LearningFromExperience.md).

### The loop

```
read a batch of training frames  ──>  log: parts and positions, evidence, values
        ^                                        │  + the true pose
        │                                        v
corrections in the prompt  <── gate <──  post-mortem: what went wrong, and a correction
   (kept only if they help on other frames)
```

**It borrows three things from reinforcement learning:** trial, reward, and improvement of the policy over rounds. It is not reinforcement learning in the strict sense: no weights change, and the "policy" is the text of the prompt.

**The reward,** per field and frame, is how much the answer beats the fallback, in normalized units:

`reward = |fallback - truth| - |estimate - truth|`, and 0 for `null`.

- A good reading earns a positive reward, `null` earns nothing, and a wrong number costs. So the reward itself teaches when to say "I cannot see it".
- Answering `null` everywhere gives 0. A positive total means real reading.

### The log

For every frame, the log keeps the reasoning in a form that can be checked: where each part was seen, the evidence for each field, the value, the truth, the reward, the diagnosis and the corrections that were used. **The log stays on disk; only the corrections go into the prompt.** A prompt that held the whole log would grow with every frame.

### The post-mortem

The VLM is shown its own answer and the truth. To make the cause visible, it also gets:
- **the image with its claimed positions drawn on it:** is the point named "gripper" on the gripper?
- **two comparison frames** from the training set: one whose true value equals what it answered, and one whose true value equals the truth. The question becomes "why does this image look like the second and not the first?";
- **the error pattern, computed by the code:** for example, "in the last 30 frames your height was 1.2 too high when the true height was below 2". One frame cannot show a systematic error.

It must choose one cause: wrong part; right part but wrong measurement; cue misread; **evidence invented**; should have been `null`; should not have been `null`.

### The corrections

Each is a general rule with a condition, never a fact about one frame:

> **C7 (gripper).** When the wrist is lower than y = 800, the fingers are hidden behind the wrist block. Do not give finger positions: answer null.

- At most 20 corrections. Each keeps count of how often it was used, and whether the reward was then positive.
- **A correction enters the prompt only if it raises the reward on other labelled frames** (the gate). A plausible explanation is not enough: the VLM that invents evidence can also invent a reason for its error.
- They are kept apart from the description, so that the gain of each can be measured.

### Would visual chain of thought with such feedback help?

**Probably for some fields, and the two parts do different work.** This is an expectation to be tested, not a result.

- **The visual chain of thought makes the reasoning checkable.** P2 already asks "the gripper is at (x, y)", but nobody looks whether it is. In the visual version the code marks the claimed positions on the image, cuts out and enlarges the region of the wrist and gripper, and gives both back to the VLM, which confirms or corrects before it estimates.
- **The feedback turns repeated errors into rules.** VLMs are reported to correct themselves poorly without outside feedback ([arXiv 2410.04055](https://arxiv.org/abs/2410.04055)). Here the true pose is that outside feedback.
- **Together** they let the post-mortem separate "looked at the wrong place" from "looked at the right place and misread it". Without positions, both look like a wrong number.

**What three frames showed** (2026-12-17, validation frames, Gemma 4 31B, the stricter P2 with `H`; an illustration, not a result):

| Frame | What happened | What could fix it |
|---|---|---|
| 18, the hand is almost entirely below the image | five correct `null`s; heading -75 against -55 | a correction for steep headings |
| 55, the fingers are hidden | wrist_rotation `null`; but two finger markers were reported, with table between them, at a place where there is only table | the visual check: the marked point is not on the robot |
| 27, the gripper is nearly closed (18) | "left marker, right marker, table between them"; answered 75 | the enlarged cut-out; a correction on what counts as a gap |

Strict wording makes the VLM abstain when a part is out of the image. It does not stop it from inventing evidence for small parts. That is the gap this section addresses.

**Where it will not help:** detail that is not in the image. The recordings are 256×256, so enlarging adds no information; it only gives the VLM more tokens for the same pixels. For such fields the loop should learn to answer `null`.

### How it relates to the rest

- **To the supervised description `S`:** its three refinement rounds are a small version of this loop. If the loop works, it replaces them.
- **To the number of labels:** the loop uses about 200 labelled frames, not 5. It must therefore be compared with the trained regressors *on the same labelled frames*, and is not a few-shot method.
- **Later, on a running robot:** the robot knows the poses it was commanded to take, so it could keep learning without a person labelling anything.

### Related work on learning through the prompt

From a brief search, read only as search summaries:
- **[ReflectCAP](https://arxiv.org/html/2604.12357), the closest:** collects a VLM's recurring errors into "structured reflection notes" that steer it later, without training. It is for image captions, not measurement.
- **[ACE](https://arxiv.org/abs/2510.04618):** keeps the context as a growing list of separate entries. Rewriting the whole text each time was found to lose details, which is why the corrections here are separate entries.
- **[GEPA](https://arxiv.org/abs/2507.19457):** improves prompts by reflecting on errors, and reports beating reinforcement learning on six tasks with far fewer trials. A [later comparison](https://neurips.cc/virtual/2026/169889) found no gain in some settings, so a null result is possible here too.
- **[Reflexion](https://arxiv.org/abs/2303.11366):** an early version of verbal feedback between trials (cited from memory, not found in this search).
- **[Visual Sketchpad](https://arxiv.org/abs/2406.09403):** lets a model draw, crop and zoom while reasoning, with gains on vision tasks, reported mainly for GPT-4o.

I found no work that learns corrections for reading a robot's pose.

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
| 2 | Implement P2, `null` and the fallback. Run `G-P2-short` and `G-P2-H` on about 100 `vp_validation` frames, seed 0, with `G-P1` on the same frames | `H` reads at least one field better than P1 on answered frames. At most 3 versions of P2 |
| 2b | The same frames with a stronger model on Norris, `P2-short` and `P2-H` | decides which models enter step 4 |
| 3 | Implement the acquisition. Run `U` and `S` on the same validation frames; read the descriptions for invented parts | `U` or `S` is better than `short` |
| 4 | Freeze the prompts. Final run: 481 test frames, 3 seeds, all conditions | at least 3 fields read, and below the mean in every seed: go to step 5 |
| 5 | N = 1; a second robot (SO-101 or Panda), with a newly acquired description | – |

**Running time:** P1 took 16.8 s per frame for 464 output tokens. P2 should write about twice as much, so about 35 s per frame. On two GPUs that is about 30 minutes per condition in step 2, and about 7 hours per condition in step 4, or 28 hours for the four new ones. Step 2 measures the real time.

## Risks

- **Finding parts is not measuring.** MeasureBench suggests the VLM may name the wrist correctly and still get the number wrong. If step 2 shows good part positions but poor values, add a condition where the VLM gives only the positions and the code computes heading and distance from them.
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

**Not implemented:** the acquisition (`U`, `S`), `G-P1` with the fallbacks of `G-P2` applied to it, and the abstention check.

**Smoke run** (`VLM_explained_smoke`, szenes, Qwen3-VL-8B, 4 validation frames). It checks the code; 4 frames say nothing about accuracy.
- Every answer parsed at the first attempt, in 16-20 s per frame.
- **Qwen does not really look for the parts.** In the answer inspected with `H`, it gave the wrist the position that `H` states for the base, (710, 500).
- **Qwen rarely abstains:** 1 of 24 fields with `H`, none with the short description.
- **Gemma 4 31B on single frames** (szenes, 2026-12-17) does look for the parts, and its positions are roughly right. Before the stricter wording it answered no `null` on the one frame tried; P2 and `H` were then made stricter about abstaining, the gripper and wrist_rotation. The three frames tried after that are in "Learning from experience".
- **A rule of `H` to check:** "fingers stick out fully: wrist_angle 0 to -25" did not fit frame 55 (true value -16, fingers hardly visible).
