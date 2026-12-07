# Weight-space programming: LLMs that write neural network weights

Collected on 2026-12-07 for `DESIGN-OneShotRegressor.md`. The idea is called **weight-space programming**. It was named in the MIT CSAIL blog post of 2 November 2026, and most of the follow-up work is from November 2026, nearly all of it preprints.

The summaries were made from the abstracts and the arXiv HTML. Where only part of a paper was read, this is said. The numbers are as the authors report them and have not been checked.

## The two families

1. **A general LLM writes or edits the weights as text** (weight-space programming proper). The LLM reads the weights, and sometimes activations, in its context. With a Python sandbox and a budget of forward passes, it returns new weights, without gradients. This is the idea for `R_X`.
2. **A trained generator outputs weights** (hypernetworks, weight diffusion, LLMs fine-tuned to emit parameters). It is fast at use time, but has to be meta-trained on many tasks first. It is related, but it is the meta-learning route (design D5 of the transfer work) rather than programming.

## 1. Weight-space programming

### Takehi, Teoh, Zhang, Khattab: Sparks of Weight-Space Programming: LLMs can natively read & write neural network weights
- MIT CSAIL, blog post, 2 Nov 2026 (response to comments 12 Nov). Not peer reviewed. https://rikiyat.github.io/blog/weight-space-programming/
- A frontier LLM (GPT-6 Astra) gets the weights as text and a task description. Depending on the experiment, it has no tools, a Python sandbox, or a budget of forward passes. No gradients or training loops.
- Small and mid-size targets:
    - It identifies which of four grid games a 17K-weight PPO MLP plays, and which shape a DDPM MLP draws.
    - It edits 3.5% of a 172K-weight Kinetix car policy so that it succeeds in all 1,024 episodes (the original: 0/256).
    - It writes MinAtar policies (600→32→32→6) **from zero**. In Breakout the written policy scores far above PPO; in Seaquest and Asterix, below.
    - It writes a 1.5M-weight 9×9 Go net that beats small PPO nets.
    - It makes a sparse edit of a 0.8B LLM that raises math benchmarks.
- Stated limits: context length and harness inefficiency. Editing removed obstacles but did not add abilities. The authors say it is "not a method".
- **For us:** the closest precedent for writing a small network from scratch and for repairing a net trained for something else. No regression or vision encoders.

### Oksanen: Weight-space programming for tractor guidance controller (arXiv 2611.21958)
- TU Munich and Aalto, 16 Nov 2026, preprint. https://arxiv.org/abs/2611.21958
- GPT-6 Astra and Claude Fable 5.1 write a 253-parameter steering network (shared 9→4→4 encoder, 22→8→1 head). Text only, the weights as labelled tables, up to 25 proposals scored on 64 feedback paths, a held-out set of 512.
- Two starts:
    - repairing a net trained for **another tractor** (held-out J from 190.5 to 7.8 / 9.4);
    - writing from zero (4.9 / 7.0).

  The written nets beat an evolution strategy and are close to pure pursuit (7.0). PPO from scratch gets 3.4. On the real tractor, all the LLM controllers drove the test path without intervention.
- Limits: one session per model and start, one tractor, a frozen architecture.
- **For us:** the closest in spirit. It is a real machine, a tiny network, and "adapt a net made for one machine to another". Its harness (labelled tables, a few scored proposals) is a model for `wsp_harness.py`.

### Zhang, Wang, Lin: Can LLMs Debug Robots by Editing Their Weights? (arXiv 2611.09376)
- Stanford and X-Era AI, 6 Nov 2026, preprint. https://arxiv.org/abs/2611.09376
- GPT-6 Astra edits the π0.5 VLA (about 3.6B parameters). It sees tensor names and shapes, has a CPU Python workspace and a forward tool, and a budget of 50 requests. It gets no gradients and no new demonstrations.
- It moved 65 token-embedding rows, 0.004% of the weights. LIBERO paraphrase grounding went from 86.3% to 92.0% on 765 held-out variants, significant against a random-direction control. 12 of 13 further sessions declined to edit.
- **For us:** shows the harness design (hidden held-out set, random-direction control, paired tests). The edit is lexical, not visual.

### Coelho, Solowjow: Weight-Space Programming for Targeted Repair of Robot Foundation Models (arXiv 2611.31715)
- 24–25 Nov 2026, preprint. https://arxiv.org/abs/2611.31715 (only the abstract was read; the HTML failed to load).
- An LLM agent repurposes a few near-silent neurons in the π0.5 action expert, so that a recognisable stuck state triggers a corrective motion (for example, lowering the gripper). The edit touches about 0.0002% of the parameters, improves success on recurring failures, and is tested against reversed and random edits, in simulation only.
- **For us:** an edit that keys on a visible state, which is related to keying a regressor on what the image shows.

### Gross: Weight-Space Programming of Policies and Their Verification via Model Checking (arXiv 2611.11604)
- 8 Nov 2026, preprint. https://arxiv.org/abs/2611.11604
- DeepSeek-V4-Pro and Kimi-K3.1-Pro write the full weights of small policy MLPs (up to 2×32) for PRISM MDPs, as JSON, with self-check states. Storm verifies the policies, with up to 5 repair rounds. All 18 runs reach the optimal probability. The most common failure is a **wrong weight shape**.
- **For us:** JSON output with a shape check and a few repair rounds is worth copying.

### Goworek, Hickey, Nanni, O'Reilly: Replicating and Extending Weight-Space Programming (arXiv 2611.21449)
- The Alan Turing Institute, 16 Nov 2026, working note. https://arxiv.org/abs/2611.21449
- Reproduces the MinAtar Breakout result with GPT-6 Astra (scores 307–550; MIT 517). Compares with Claude Opus 5.5 and Qwen.
- **Writing an MNIST classifier (784→32→32→10) from scratch got only 49.6%**, against 82.0% for a hand template and 96.7% trained. The authors conclude that LLMs are not superhuman at this.
- **For us:** the caution. Perceptual mappings are much harder for the writer than game logic. A latent→pose regressor is in between: low-dimensional, but the latent is not interpretable to the writer without the probing tools of condition `I3`.

### Ok, Lee: Weight-Space Programming Doesn't Need Transformers (arXiv 2611.22055)
- POSTECH, 17 Nov 2026, preprint, work in progress. https://arxiv.org/abs/2611.22055
- Claude Opus 5.5, GPT-6.1 Sol and GPT-6 Astra write models for ARC multiple-choice from 10 labelled examples, a sandbox and the validation accuracy. When free to choose, they write sparse tables rather than Transformers (54.4% vs about 36% for written Transformers).
- A frozen DINOv2 encoder feeding a written table reaches 96.1% on CIFAR-10 without labels (this figure is from a summary of the paper, not read directly).
- **For us:** the frozen-encoder-plus-written-head setting is exactly our `E` + `R_X`. Letting the writer choose the head's form is an option for a later phase.

### Abbas, Seraj: weightsmith (GitHub, paper forthcoming)
- https://github.com/adeeb10abbas/weightsmith (README only)
- Claude Opus and Codex editors edit π0.5 in NVIDIA RoboLab through one tool (reads, activation replay, NumPy on the weights, closed-loop evaluation). The edit is a closed-form ridge-style update, ΔW = Kᵀ(KKᵀ + λI)⁻¹V.
- One task went from 27/128 to 106/128, while a random-direction control gave no gain. Six of seven editors did not pass.
- **For us:** the writer may legitimately write a closed-form least-squares edit over its own pseudo-labels. That is why the design's augmented-ridge control matters: it separates the LLM's contribution from the closed form.

## 2. Trained weight generators (related)

### Text-to-LoRA (Charakorn, Cetin, Uesaka, Tang, Lange; Sakana AI; ICML 2025, arXiv 2506.06105) and Doc-to-LoRA (arXiv 2602.15902, Feb 2026)
- https://pub.sakana.ai/doc-to-lora/
- A hypernetwork maps a task description (T2L) or a document (D2L) to LoRA weights in one forward pass. T2L is trained on 479 tasks; D2L is a 309M-parameter Perceiver over a frozen LLM's activations.
- **For us:** the meta-trained alternative. A "robot-description-to-regressor" hypernetwork would need many robots, which is the same obstacle as D5 (four robots are too few).

### Liang et al.: Drag-and-Drop LLMs: Zero-Shot Prompt-to-Weights (NeurIPS 2025, arXiv 2506.16406)
- https://arxiv.org/abs/2506.16406
- A text encoder and a hyper-convolutional decoder map a few unlabeled task prompts to LoRA weights. The authors report it is much cheaper than fine-tuning and beats trained LoRAs on unseen benchmarks.
- **For us:** "a few unlabeled inputs → weights" is our `I1` condition in hypernetwork form.

### Wang, Zhang, Li: NeuroGen / NeuronGen: Neural Network Parameter Generation via LLMs (arXiv 2505.12470)
- May 2025, v3 Nov 2026, preprint. https://arxiv.org/abs/2505.12470
- An LLM (Qwen2-VL-7B, Llama-3-8B) is LoRA-tuned to emit the flat parameter vector of small CNNs, MLPs and RNNs through a projection head, conditioned on a task instruction and a few data samples. It is trained in two stages. Classification only.
- **For us:** the trained-LLM version of the same idea. It needs a corpus of regressors, which we do not have.

### Tian et al.: Text2Weight (ACM MM 2025, arXiv 2508.13633)
- https://arxiv.org/abs/2508.13633
- A diffusion transformer generates a 16K-parameter projection head on a frozen ResNet-18 from CLIP text embeddings of the class descriptions. It beats a universal model on unseen tasks.
- **For us:** a generated head over a frozen encoder, the same shape as `R_X`.

### Fehr, Torr: On-the-fly Weight Generation: A Hypernetwork Proof of Concept on ARC-1D (arXiv 2610.00820)
- Oxford, NeurIPS 2026 workshop spotlight. https://arxiv.org/abs/2610.00820
- A 10K-parameter hypernetwork generates a whole small Transformer (1–10K parameters) from 3 support pairs.

### Han et al.: A Survey of Weight Space Learning: Understanding, Representation, and Generation (arXiv 2603.10090, Mar 2026)
- https://arxiv.org/abs/2603.10090
- A taxonomy of understanding, representation and generation. Weight generation splits into hypernetworks and generative models (autoencoders, GANs, autoregressive, diffusion/flow). It predates weight-space programming.

## Also relevant

- Vacareanu et al.: From Words to Numbers: Your Large Language Model Is Secretly A Capable Regressor When Given In-Context Examples (COLM 2024, arXiv 2404.07544). LLMs do linear and non-linear regression in context. This is the regression side: an LLM can fit a mapping from examples, as opposed to writing it as weights.

## What this means for the design

- No paper has written a **regression head on top of a vision encoder** for a **new robot**. The nearest are:
    - the tractor (adapting a tiny net to another machine);
    - the frozen-encoder tables of Ok and Lee;
    - the MNIST failure of the replication, which is the warning.
- The harness should copy the common practice:
    - weights as labelled tables;
    - JSON output with a shape check;
    - a Python sandbox and a budget of forward passes;
    - a hidden held-out set;
    - random-direction and permutation controls;
    - several sessions per condition;
    - a record of the cost.
- The probing tools (condition `I3`) are what make the latent readable to the writer. Without them, the LLM has only `R_F` and statistics, and the MNIST result suggests that will not be enough.
