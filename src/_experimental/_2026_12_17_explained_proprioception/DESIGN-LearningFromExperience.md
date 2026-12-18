# Learning from experience: a VLM that improves its own prompt for proprioception

**Moved (2026-12-18):** the current version of this document is `paper-2027-IROS-ProprioVLM/design/LearningFromExperience/DESIGN-LearningFromExperience.md`. This copy is no longer updated; edit the one in the paper repository.

**Status (2026-12-17): implemented, not yet run with a model.** The implementation plan is [PLAN-LearningFromExperience.md](PLAN-LearningFromExperience.md).

**Reader:** the authors, and the Claude session that implements it.

## The idea

(Lotzi, 2026-12-17.) A VLM reads the pose of a robot from one image. It then sees what was wrong, works out why, and writes corrections for itself. The corrections stay in the prompt, so the system develops its own prompt.

**What it starts from:** any prompt in which the VLM writes down its reasoning. The first one is P2 of [DESIGN-ExplainedProprioception.md](DESIGN-ExplainedProprioception.md):
- the VLM gets a description of the robot and 5 labelled examples;
- it names the parts it sees and their positions, from 0 to 1000 in x and y;
- for each of the six fields (heading, distance, height, wrist_angle, wrist_rotation, gripper) it gives its evidence and a value, or `null` if it cannot read the field;
- the code replaces `null` by the *fallback*, the median of the training set.

**The two designs are separate questions.** That one asks whether a detailed prompt helps; this one asks whether a prompt can improve itself. The loop never changes the description. It only adds corrections after it.

## The loop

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
- Answering `null` everywhere gives 0.
- **A lucky guess also earns a reward.** On frame 55 the gripper answer had invented evidence, and scored +0.25. So the evidence is checked too (see "The check of the positions"), and a reward whose part was not found on the robot does not count in favour of a correction.

## The log

For every frame, the log keeps the reasoning in a form that can be checked: where each part was seen, the evidence for each field, the value, the truth, the reward, the diagnosis and the corrections that were used. **The log stays on disk; only the corrections go into the prompt.** A prompt that held the whole log would grow with every frame.

## The post-mortem

The VLM is shown its own answer and the truth. To make the cause visible, it also gets:
- **the image with its claimed positions drawn on it:** is the point named "gripper" on the gripper?
- **two comparison frames** from the training set: one whose true value equals what it answered, and one whose true value equals the truth. The question becomes "why does this image look like the second and not the first?";
- **the error pattern, computed by the code:** for example, "in the last 30 frames your height was 1.2 too high when the true height was below 2". One frame cannot show a systematic error.

It must choose one cause: wrong part; right part but wrong measurement; cue misread; **evidence invented**; should have been `null`; should not have been `null`.

## The corrections

Each is a general rule with a condition, never a fact about one frame:

> **C7 (gripper).** When the wrist is lower than y = 800, the fingers are hidden behind the wrist block. Do not give finger positions: answer null.

- At most 20 corrections. Each keeps count of how often it was used, and whether the reward was then positive.
- **A correction enters the prompt only if it raises the reward on other labelled frames** (the gate). A plausible explanation is not enough: the VLM that invents evidence can also invent a reason for its error.
- They are kept apart from the description, so that the gain of each can be measured.

## Would visual chain of thought with such feedback help?

**Probably for some fields, and the two parts do different work.** This is an expectation to be tested, not a result.

- **The visual chain of thought makes the reasoning checkable.** P2 already asks "the gripper is at (x, y)", but nobody looks whether it is. In the visual version the code marks the claimed positions on the image, cuts out and enlarges the region of the wrist and gripper, and the positions are checked before the VLM estimates. How they are checked matters: see the next section.
- **The feedback turns repeated errors into rules.** VLMs are reported to correct themselves poorly without outside feedback ([arXiv 2410.04055](https://arxiv.org/abs/2410.04055)). Here the true pose is that outside feedback.
- **Together** they let the post-mortem separate "looked at the wrong place" from "looked at the right place and misread it". Without positions, both look like a wrong number.

**What three frames showed** (2026-12-17, validation frames, Gemma 4 31B, the stricter P2 with `H`, the description written by Claude; an illustration, not a result):

| Frame | What happened | What could fix it |
|---|---|---|
| 18, the hand is almost entirely below the image | five correct `null`s; heading -75 against -55 | a correction for steep headings |
| 55, the fingers are hidden | wrist_rotation `null`; but two finger markers were reported, with table between them, at a place where there is only table | a check of the positions: the marked point is not on the robot |
| 27, the gripper is nearly closed (18) | "left marker, right marker, table between them"; answered 75 | the enlarged cut-out; a correction on what counts as a gap |

Strict wording makes the VLM abstain when a part is out of the image. It does not stop it from inventing evidence for small parts. That is the gap this design addresses.

## The check of the positions

**Asking the VLM to check its own marks failed in both trials made** (2026-12-17, validation frames, Gemma 4 31B, one prompt and a second look, no learning). It was shown the image with its marks, and the enlarged hand region, and was told that a mark on the bare table is wrong.

| | Frame 55, fingers hidden | Frame 39, hand in full view, gripper open |
|---|---|---|
| marks on the bare table | wrist, white disc, gripper, fingers | gripper, fingers |
| marks on another part | – | wrist and white disc, both on the fingers |
| its verdict | every mark it checked "correct" | every mark it checked "correct" |
| effect on the answer | none | gripper (80, truth 95) and wrist_rotation changed to `null` |
| mean error, before and after | 0.167, 0.167 | 0.117, 0.171 |
| mean error of the median | 0.244 | 0.206 |

- **On frame 39 the second look did harm.** Both finger markers are clearly visible, but it decided that only one was, and dropped a good value.
- **The marks of the hand are too low in the image,** by about 80 to 170 of 1000, on all three frames where the hand is visible (27, 39 and 55; compared by eye). If this holds on more frames, it is a repeated error that a correction, or a constant shift, could remove.

Two frames are few, but they agree with the reported weakness of self-correction. So the check must not depend on the VLM agreeing that it was wrong:
1. **By the code, for the hand only** (wrist, white disc, gripper, fingers): is the mark on the robot at all? The robot is what differs from the median background of the recording (`foreground_masks` in `transfer_data.py`). A mark outside this mask is rejected.
   - **Tried on both frames** (threshold 0.15, dilation 2): it rejected every hand mark that was on the bare table.
   - **Not for the other parts:** it also rejected correct marks of the base and the shoulder, which hardly move and so belong to the background, and a forearm mark just beside the tube.
   - **It does not see a mark on the wrong part:** on frame 39 it accepted the wrist and disc marks that were on the fingers. The mask also contains the shadow. Both are left to the blind check.
2. **Blind:** a small cut-out around each remaining mark goes to the VLM in a new conversation, with "what is in the centre of this image?" and the list of parts plus "bare table". It does not see the name that was claimed, or its earlier answer.
3. **The VLM then reads again,** and is told which marks were rejected, as a fact and not as a question.

**Where it will not help:** detail that is not in the image. The recordings are 256×256, so enlarging adds no information; it only gives the VLM more tokens for the same pixels. For such fields the loop should learn to answer `null`.

## How it relates to the detailed prompt

- **The supervised description (`S` in that design):** its three refinement rounds are a small version of this loop. If the loop works, it replaces them.
- **The number of labels:** the loop uses about 200 labelled frames, not 5. It must therefore be compared with the trained regressors *on the same labelled frames*, and is not a few-shot method.
- **Later, on a running robot:** the robot knows the poses it was commanded to take, so it could keep learning without a person labelling anything.

## Related work on learning through the prompt

From a brief search, read only as search summaries:
- **[ReflectCAP](https://arxiv.org/html/2604.12357), the closest:** collects a VLM's recurring errors into "structured reflection notes" that steer it later, without training. It is for image captions, not measurement.
- **[ACE](https://arxiv.org/abs/2510.04618):** keeps the context as a growing list of separate entries. Rewriting the whole text each time was found to lose details, which is why the corrections here are separate entries.
- **[GEPA](https://arxiv.org/abs/2507.19457):** improves prompts by reflecting on errors, and reports beating reinforcement learning on six tasks with far fewer trials. A [later comparison](https://neurips.cc/virtual/2026/169889) found no gain in some settings, so a null result is possible here too.
- **[Reflexion](https://arxiv.org/abs/2303.11366):** an early version of verbal feedback between trials (cited from memory, not found in this search).
- **[Visual Sketchpad](https://arxiv.org/abs/2406.09403):** lets a model draw, crop and zoom while reasoning, with gains on vision tasks, reported mainly for GPT-4o.

I found no work that learns corrections for reading a robot's pose.
