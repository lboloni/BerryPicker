# Plan: learning from experience

**Moved (2026-12-18):** the current version of this document is `paper-2027-IROS-ProprioVLM/design/LearningFromExperience/PLAN-LearningFromExperience.md`. This copy is no longer updated; edit the one in the paper repository.

**Status (2026-12-17): being implemented; see "Implementation status" at the end.** The idea and the reasons are in [DESIGN-LearningFromExperience.md](DESIGN-LearningFromExperience.md).

**Reader:** the Claude session that implements and runs it, and the authors.

**The code does not wait for the 100-frame run of [DESIGN-ExplainedProprioception.md](DESIGN-ExplainedProprioception.md); the runs do** (P1, `P2-short` and `P2-H` on about 100 validation frames), because that run shows whether `H` is a sound starting point. The loop does not need the automatic descriptions.

## What is compared

Two things are added to P2 with `H`, separately and together. All use Gemma 4 31B and the same 5 examples.

| ID | Visual check | Corrections | Question |
|---|---|---|---|
| `G-P2-H` | no | no | the starting point |
| `G-P2-H-V` | yes | no | does looking again help? |
| `G-P2-H-C` | no | yes | does experience help? |
| `G-P2-H-VC` | yes | yes | do they add up? |

**Two controls, without which a gain cannot be interpreted:**
- **`recalibrated`:** the answers of `G-P2-H`, corrected per field by a straight line. The line is fitted on the 90 labelled frames that the loop reads before it has any correction (round 1 and the first gate reading). If this is as good as `C`, the corrections only remove a bias, and no reasoning was learned. It needs no VLM calls.
- **R1-vit trained on 210 random training frames** (`k_shots: [null, 210]` of the flow): what as many labels are worth to an ordinary regressor.

## The data

| Frames | Use |
|---|---|
| `vp_training`, demonstrations 0, 1 and 3 | learning: 30 frames per round, new ones each round |
| `vp_training`, demonstration 2 | the gate: 60 fixed frames, evenly spaced |
| `vp_validation` | choosing between versions of the method |
| `vp_testing` | once, with the corrections frozen |

- **The split is by demonstration,** because neighbouring frames are nearly the same image. **Step 0 (done 2026-12-17):** demonstration 2 covers at least 91% of the range of every field; the others miss up to 19–29% of some field.
- **The label budget** is 5 × 30 + 60 = 210 frames, reported with every result. The two comparison frames of a post-mortem come from the learning demonstrations and are counted besides.
- The 5 examples in the prompt are never learning or gate frames.

## One round

Before round 1, the 60 gate frames are read without corrections.

1. **Read** 30 learning frames with the current prompt. Log every answer.
2. **Score:** the reward per field, and the error pattern per field: the mean signed error, and the same for the low, middle and high third of the range.
3. **Post-mortem** on 8 cases. A case is one field of one frame: the 5 lowest rewards, 2 random ones from the other negative rewards, and the `null` with the largest fallback error (a possible needless `null`). At most one case per frame. Cases where the command of that field was constant since the previous frame are taken first: the arm is never completely still, so this is decided per field.
   - The VLM gets its instructions, the image with its marks, its answer, the truth, and the two comparison frames.
   - It answers in JSON: the cause (one of six), what it should have noticed, and a lesson.
4. **Propose:** one call with the 8 diagnoses, the error patterns and the present corrections. It may add, change or delete corrections, at most one per field. A change that breaks these rules is dropped and logged.
5. **Gate:** read the 60 gate frames with all proposed changes. **Each field is decided on its own:** its change is kept if its mean counted reward rises by more than the standard error of the paired differences. One reading therefore tests up to six changes.

**The counted reward.** A positive reward counts as 0 if the answer rests on a part of the hand that is not near the robot: a mark of the wrist, disc, gripper or fingers more than 60 of 1000 away from the robot mask, for a part that the field's line says it needs. Negative rewards always count. On the trial frames this separates the invented fingers of frame 55 (105 away) from the slightly misplaced ones of frame 39 (26–40).

**Stop** after 5 rounds, or after 2 rounds in which nothing is kept.

**Confirm:** if the final list never ran as a whole (only some changes of a round were kept), the gate frames are read once more with it. **If the final list does not beat the empty list on the gate frames, the stage returns the empty list.**

**The gate frames are reused every round,** so the gate reward becomes optimistic. It only steers the loop and is never reported as a result.

## The visual check (`V`)

Up to three calls per frame instead of one:
1. **Parts:** the VLM answers only PARTS.
2. **The code** rejects every mark of the wrist, white disc, gripper or fingers that is not on the robot (`foreground_mask` of `transfer_data.py`, threshold 0.15, dilation 2). The background is the median of the *training* frames, so no other test image is used. The marks of the other parts are not checked this way: the base and the shoulder belong to the background.
3. **Blind check** of the remaining hand marks: an enlarged cut-out around each, in a new conversation, with "what is in the centre of each image?". A mark is rejected if the answer is not the claimed part.
4. **Second reading,** in the first conversation: the enlarged image with the accepted marks, the enlarged hand region, and the list of rejected marks, stated as a fact. The hand region is centred on the robot pixels nearest to the hand marks, because the marks themselves may be off the robot. The VLM corrects the parts, then writes FIELDS and the answer.

**Do not ask the VLM whether its own marks are correct.** In the two trials of 2026-12-17 it confirmed every mark it checked, including those on the bare table, and once dropped a good value (DESIGN-LearningFromExperience.md, "The check of the positions").

All answers are logged, so the log shows whether the second look changed anything, and whether for the better.

## The log

Everything is in the data directory of the learning stage:

| File | Content |
|---|---|
| `experience.jsonl` | one line per frame read: round, split (`learn`, `gate`), frame, the texts of the answer, the parts with positions, the evidence, and per field the value, the truth, the reward, whether it counts; the corrections the VLM says it used |
| `round_<r>.json` | the post-mortems, the error patterns, the proposal, the dropped changes, the gate decision per field, and the list after the round |
| `corrections.json` | **the result:** the final list, read by the reading stage |
| `corrections.md` | the final list and the history of every change, for a person |
| `post_mortems.md` | every post-mortem with its image, for step 2 below |
| `recalibration.json` | the straight line per field |

**The stage can be resumed:** a frame already in the log, or a round already written, is not asked again.

## The code

Reuse the stage, the backends and the fallback. A run without corrections and without the visual check gives exactly today's P2.

| File | What |
|---|---|
| `experience.py` (new) | no VLM: the reward, the error pattern, parsing of PARTS and FIELDS, the marks, the drawing and cut-outs, the choice of cases and comparison frames, the rules for changes, the gate, the straight line |
| `experience_vlm.py` (new) | the VLM calls: the visual check, the post-mortem, the proposal |
| `prompts/` (new) | `post_mortem.md`, `propose.md`, `blind_check.md`, `second_reading.md` |
| `Learn_Experience.ipynb` (new) | the loop; exp/run family `vlm_experience` |
| `vlm_context.py` | `corrections` at the end of the system message; the user message as a list of parts; `last_json` |
| `vlm_backends.py` | `LocalBackend.chat`: several images and turns; `run_on_backends`, shared by the two stages. The loop is for local models only |
| `Run_VLMProprioception.ipynb` | the stage fields `corrections` (a `vlm_experience` run, default null) and `visual_check` (default false) |
| `vlm_flow.py` | per condition: `visual_check`, `learn` (a learning stage first), `recalibrated_by` (the condition whose learning stage gives the straight line) |
| `Compare_VLM.ipynb`, `vlm_uncertainty.py`, `vlm_report.py` | the `recalibrated` estimator; the mean reward per field |

**Tests,** without a model:
- the reward is 0 for `null`, and positive only when the answer beats the fallback; invented hand marks do not count;
- P2 is unchanged when there are no corrections;
- no frame is both learned from and used in the gate, and the examples are in neither;
- the gate keeps a planted good correction and rejects a planted bad one;
- marks outside the image, or parts not seen, do not break the drawing or the cut-outs;
- the visual check rejects marks off the robot, and does not tell the blind check what was claimed.

## Steps

| Step | What | Go on if | Estimated time on one A100 |
|---|---|---|---|
| 0 | Choose the split (done) | – | – |
| 1 | Implement everything; a smoke run with a small model; read 20 validation frames twice with Gemma | the smoke run writes every file | 15 min |
| 2 | **A person reads 10 post-mortems** beside the images | at least 6 name the true cause | 10 min |
| 3 | The visual check on 100 validation frames. First compare the rejected marks with what a person sees on 20 frames, and measure the shift of the hand marks | keep it if the mean reward rises | about 3 h |
| 4 | The loop, seed 0, 5 rounds; then 100 validation frames | `C` beats both `G-P2-H` and `recalibrated` | about 6.5 h + 1 h |
| 5 | Freeze everything; learn with seeds 1 and 2; the test set, 3 seeds | – | about 13 h + 16 h per condition without `V` |

- **The times assume 40 s per call,** for Gemma at Q8_0. A round is about 100 calls: 30 read, 8 post-mortems, 1 proposal, 60 gate. The first and the confirming gate readings add up to 120 calls. With `V` the reading takes about two to three times as long. Two GPUs halve the times.
- **Step 2 is the cheapest place to fail.** If Gemma cannot explain its own errors when shown the truth, try a stronger model ("Models and machines" in DESIGN-ExplainedProprioception.md) as the post-mortem writer, with Gemma still reading.

## How to read the outcome

| Result | Meaning |
|---|---|
| `C` beats `G-P2-H` and `recalibrated` | the corrections taught more than a constant bias |
| `C` equals `recalibrated` | the loop learned numbers, not seeing; use the straight line |
| The reward rises only because `null` rises | it learned what it cannot see. Useful, but not better reading: report the fallback rate and the error on answered frames |
| `V` helps, `C` does not | the errors come from not looking, not from missing knowledge |
| The gate improves, the validation frames do not | overfitting to the gate frames; use more of them and fewer rounds |

## Risks

- **Invented explanations.** The comparison frames, the drawn image and the gate are there for this; step 2 measures it.
- **Corrections that contradict each other or the description.** The proposal sees all of them, and may delete. The person reads the final list.
- **A prompt that grows until the rules are ignored.** At most 20 corrections; the proposal must delete one to add another.
- **Corrections that fit one robot and camera only.** Expected: they are part of what is acquired per robot. For a second robot the loop runs again from an empty list.
- **Answers are not fully repeatable,** even at temperature 0: for frame 55 the same prompt gave wrist_rotation `null` in one run and 75 in another. Step 1 reads 20 frames twice, to know how large a change means nothing.
- **Noisy truth.** The labels are the commanded poses. While a field moves, a good reading can get a bad reward. The post-mortem prefers cases where the field was constant; the gate averages over all frames.

## Implementation status

As of 2026-12-17:

- **Written:** everything in the code table. The parsers were also checked on stored answers of Qwen 8B and Gemma.
- **Tested without a model:** the unit tests in `src/test/_experimental/_2026_12_17_explained_proprioception`.
- **Not yet shown to work: the loop with a real model.** The smoke run of step 1 was stopped on purpose after 2 of the first 8 gate frames. The post-mortems, the proposal, the gate, the output files, the visual check in the reading stage and the `recalibrated` control in the comparison have not run with a model.
- **Not started:** the 20 frames read twice with Gemma (step 1), and steps 2 to 5.

To run the smoke run again, execute `Flow_VLMProprioception.ipynb` with the flow name `VLM_experience_smoke`. It resumes where it stopped, if the settings are the same. Its parameters:

- `encoders: []`, `r1: [vit]`, `regressor_steps: 20`, `max_test_frames: 4`, `vlm_test_group: vp_validation`;
- `vlm`: `qwen`, Qwen3-VL 8B at Q8_0 on a local `llama-server` (`ctx_size: 16384`);
- `vlm_learning: {rounds: 2, learn_frames: 6, gate_frames: 8, cases_worst: 2, cases_random: 1, cases_null: 1}`;
- `vlm_conditions`, all with P2, `kmedoids`, seed 0 and the description H: `Q` (`recalibrated_by: C`), `C` (`learn: true`), `V` (`visual_check: true`);
- `vlm_pairs`: `C` to `Q`, `C` to `Q-recalibrated`, `V` to `Q`.
