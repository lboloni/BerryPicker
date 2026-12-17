# Plan: learning from experience

**Status (2026-12-17): plan, nothing is implemented.** The idea and the reasons are in [DESIGN-LearningFromExperience.md](DESIGN-LearningFromExperience.md).

**Reader:** the Claude session that implements and runs it, and the authors.

**Starts after step 2 of [DESIGN-ExplainedProprioception.md](DESIGN-ExplainedProprioception.md)** (P1, `P2-short` and `P2-H` on about 100 validation frames), because that run gives the errors to learn from. The description is `H`; the loop does not need the automatic descriptions.

## What is compared

Two things are added to P2 with `H`, separately and together. All use Gemma 4 31B and the same 5 examples.

| ID | Visual check | Corrections | Question |
|---|---|---|---|
| `G-P2-H` | no | no | the starting point |
| `G-P2-H-V` | yes | no | does looking again help? |
| `G-P2-H-C` | no | yes | does experience help? |
| `G-P2-H-VC` | yes | yes | do they add up? |

**Two controls, without which a gain cannot be interpreted:**
- **`recalibrated`:** the answers of `G-P2-H`, corrected per field by a straight line fitted on the loop's labelled frames. If this is as good as `C`, the corrections only remove a constant bias, and no reasoning was learned. It needs no VLM calls beyond `G-P2-H` on those frames.
- **R1-vit trained on the loop's labelled frames only:** what the same labels are worth to an ordinary regressor.

## The data

| Frames | Use |
|---|---|
| `vp_training`, demonstrations 0–2 | learning: 30 frames per round, new ones each round |
| `vp_training`, demonstration 3 | the gate: 60 fixed frames |
| `vp_validation` | choosing between versions of the method |
| `vp_testing` | once, with the corrections frozen |

- **The split is by demonstration,** because neighbouring frames are nearly the same image. Demonstration 3 may not cover every pose; step 0 checks this, and picks another if needed.
- **The label budget** is 5 × 30 + 60 = 210 frames, reported with every result.
- The 5 examples in the prompt are never learning or gate frames.

## One round

1. **Read** 30 learning frames with the current prompt. Log every answer.
2. **Score:** the reward per field. The code also computes the error pattern per field: mean signed error, and the same for low, middle and high true values.
3. **Post-mortem** on 8 frames: the 5 with the lowest reward, and 3 drawn at random from the other frames with a negative reward. One call per frame, with the drawn image and the two comparison frames. The answer is JSON: field, cause, what it should have noticed.
4. **Propose:** one call with the 8 diagnoses, the error patterns and the present corrections. It may add, change or delete corrections, at most one change per field.
5. **Gate:** read the 60 gate frames with the proposed corrections. **Each field is decided on its own:** a field's change is kept if its mean reward rises by more than the standard error of the paired differences. One run therefore tests up to six changes.
6. **Confirm:** if only some changes were kept, the next round's gate run starts from that combination. A field whose reward then falls back below its earlier value loses its last change.

**Stop** after 5 rounds, or after 2 rounds in which nothing is kept.

**The gate frames are reused every round,** so the gate reward becomes optimistic. It only steers the loop and is never reported as a result.

## The visual check (`V`)

Three calls per frame instead of one:
1. The VLM answers only PARTS.
2. The code rejects every mark of the wrist, white disc, gripper or fingers that is not on the robot (`foreground_masks` of `transfer_data.py`, threshold 0.15, dilation 2, against the median background of the demonstration). The marks of the other parts are not checked this way: the base and the shoulder belong to the background.
3. **Blind check** of the remaining wrist, gripper and finger marks: an enlarged cut-out around each, all in one new conversation, with "what is in the centre of each image?". A mark whose answer is not the claimed part is rejected.
4. The VLM gets the image with the accepted marks, the enlarged hand region found from the robot mask (not from its own positions, which may be wrong), and the list of rejected marks. It corrects the parts, then writes FIELDS and the answer.

**Do not ask the VLM whether its own marks are correct.** In the two trials of 2026-12-17 it confirmed every mark it checked, including those on the bare table, and once dropped a good value (DESIGN-LearningFromExperience.md, "The check of the positions").

Both answers are logged, so the log shows whether the second look changed anything, and whether for the better.

## The log

`experience.jsonl`, one line per frame read:

```json
{"round": 2, "split": "learn", "frame": 431, "parts": {"gripper": {"seen": "partly visible", "at": [440, 380]}},
 "fields": {"gripper": {"evidence": "...", "value": 75, "truth": 18, "reward": -0.25}},
 "corrections_used": ["C3"], "diagnosis": {"gripper": {"cause": "invented", "lesson": "..."}}}
```

`corrections.json` holds the list of every round, each with its field, text, round of origin, and counts of use and of positive reward. Deleted corrections stay in the file, marked as deleted.

## The code

Reuse the stage, the backends and the fallback. A run without corrections and without the visual check must give exactly today's P2.

| File | What |
|---|---|
| `experience.py` (new) | `reward`, `error_pattern`, `parse_parts`, `on_robot`, `draw_parts`, `crop_hand`, `comparison_frames`, `post_mortem`, `propose`, `gate` |
| `prompts/post_mortem.md`, `prompts/propose.md`, `prompts/visual_check.md` (new) | the three prompts |
| `Learn_Experience.ipynb` (new) | the loop; exp/run family `vlm_experience` (rounds, frames per round, gate frames, seed); writes the log, `corrections.json` and `corrections.md` |
| `vlm_context.py` | the stage field `corrections` (a path, default null): the text is added at the end of the system message, numbered, with "name the corrections you used" |
| `vlm_backends.py` | a query with several images and turns, needed by the visual check and the post-mortem |
| `Run_VLMProprioception.ipynb` | the stage field `visual_check` (default false) |
| `vlm_flow.py` | `corrections` and `visual_check` per condition; the learning stage before the reading stages |
| `vlm_compare`, `vlm_report.py` | the mean reward per field; the `recalibrated` control |

**Tests,** without a model:
- the reward is 0 for `null`, positive only when the answer beats the fallback;
- P2 is unchanged when `corrections` is null;
- no validation or test frame can enter the learning or gate set; no frame is in both;
- the gate keeps a planted good correction and rejects a planted bad one (a fake backend that obeys it);
- positions out of the image, or parts not seen, do not break the drawing or the cut-out.

## Steps

| Step | What | Go on if | Estimated time on one A100 |
|---|---|---|---|
| 0 | Choose the split; check that the gate demonstration covers the range of each field | – | – |
| 1 | Implement the reward, the log and the drawing; apply them to the validation answers of `G-P2-H`; read 20 of these frames a second time | – | 15 min |
| 2 | **A person reads 10 post-mortems** beside the images | at least 6 name the true cause | 10 min |
| 3 | The visual check on 100 validation frames. First compare the rejected marks with what a person sees on 20 frames, and measure the shift of the hand marks | keep it if the mean reward rises | about 3 h |
| 4 | The loop, seed 0, 5 rounds; then 100 validation frames | `C` beats both `G-P2-H` and `recalibrated` | about 5.5 h + 1 h |
| 5 | Freeze everything; learn with seeds 1 and 2; the test set, 3 seeds | – | about 11 h + 16 h per condition without `V` |

- **The times assume 40 s per call,** for Gemma at Q8_0. A round is about 100 calls: 30 read, 8 post-mortems, 1 proposal, 60 gate. With `V` the reading takes about two to three times as long. Two GPUs halve the times.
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
- **A prompt that grows until the rules are ignored.** At most 20 corrections; unused ones are deleted first.
- **Corrections that fit one robot and camera only.** Expected: they are part of what is acquired per robot. For a second robot the loop runs again from an empty list.
- **Answers are not fully repeatable,** even at temperature 0: for frame 55 the same prompt gave wrist_rotation `null` in one run and 75 in another. Step 1 reads 20 frames twice, to know how large a change means nothing.
- **Noisy truth.** The labels are the commanded poses. While the arm moves, a good reading can get a bad reward, so the 8 post-mortem frames are taken where the command has been constant for the last few frames, when possible.
