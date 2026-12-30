# Implementation plan: frozen general mind with swappable domain runtimes

Date: 26 December 2026. Status: tasks 1–4 are done, except for the open points listed under task 4. Task 7 has been piloted; see the checklist in section 6.
Source: `documents/hiyerarsik_birlesim_tr_v2_duzeltilmis.pdf` (5 November 2026 revision). The proposal PDF was not used.
Training location: Google Colab. The Mac is only for writing code and running small tests.

Labels used below:

- **[Paper]**: the paper specifies it.
- **[Choice]**: the paper leaves it open or contradicts itself; this plan picks something.
- **[Addition]**: not in the paper, but needed to answer its research questions.

## 1. What we are building

A large frozen model (the *general mind*, G) decides what to do. A small domain model (the *runtime*, R) does the work and keeps its state in a table of named vectors (*slots*). They exchange a few learned vectors instead of text.

One step:

1. G reads the goal. Bridge `P↓` turns its hidden state into `m` decision vectors `C`.
2. R receives `C` as a prefix to its input, writes code or a derivation, and runs tools.
3. The external verifier `V` runs the public checks. The result and any error become the *event*, encoded as `u`.
4. The controller picks at most `k_s` slots and proposes a change (*delta*) for each.
5. Bridge `C↑` compresses the proposed memory and `u` into `n` vectors `Z`, plus a proposal summary `z_Δ`. G reads `Z` through gated cross-attention.
6. If `V` passes and the acceptance head `A` agrees, the slots change and G stores a short decision summary.
7. Otherwise memory stays unchanged and G sends a new decision `C`. R tries again, seeing its previous output and the error as text. This repeats until acceptance or until `R` attempts are used.

Steps 3 and 7 differ from the paper's Algorithm 1; section 3, items 3 and 4, explain why.

Trained: `P↓`, `C↑`, the cross-attention blocks, `A`, and per runtime the event encoder `E`, controller `g` and LoRA adapter `η`. Never trained: G and the runtimes' base weights.

### Paper requirement to plan task

| Paper | Requirement | Task |
|---|---|---|
| K1 | Domain-specific named slot memory | 3 |
| K2 | Sparse delta controller, rule layer + learned layer | 3, 7 |
| K3 | Propose–accept loop with verifier veto | 4, 8, 10 |
| K4 | Runtimes swappable behind one interface | 2, 9 |
| Eq. 5–8 | Down bridge, up bridge, gated reading, acceptance head | 2 |
| Eq. 11–15, Fig. 7 | Loss terms and four training stages | 5–8 |
| B0–B5, A1–A4 | Baselines and ablations | 4, 10 |
| AS1–AS5 | Research questions | 11, 12 |
| Eq. 16 | Optional reinforcement learning | 13 |

## 2. Fixed settings

| Item | Value | Reason |
|---|---|---|
| G | `IFM/K2-Horizon-7B`, revision `5f69be4`, frozen, loaded in 4-bit NF4 with `bitsandbytes` | [Choice] Apache-2.0. 6.9B parameters without word tables, 9.0B in total. Larger than the paper's 2–4B by decision |
| Code runtime | `IFM/K2-Horizon-0.9B`, revision `d667db3`, 16-bit + code LoRA | [Choice] Replaces the paper's Qwen2.5-Coder-1.5B. 1.08B parameters in total |
| Math runtime | Same base model and revision + math LoRA | [Choice] Replaces Qwen2.5-Math-1.5B |
| Fallback runtime | `openbmb/MiniCPM5-1B`, revision `ac83f81` | [Choice] Same hidden size (1536) and standard Llama code. Switching rule below |
| Reasoning effort | One fixed setting per model, the same in every arm. Start with `low`; confirm in task 5 | [Choice] K2-Horizon's chat template offers only high, medium and low, with no "off" |
| `d_G`, `d_R` | 4096, 1536 | Model hidden sizes. The fallback runtime matches too |
| `m`, `n` | 32, 16 | [Choice] `m`: issue #3. For `n` the paper gives only `n ∈ [8, 32]` |
| `K`, `k_s` | 16, 3 | `K`: [Choice], issue #8; the paper's worked example has 12. `k_s`: [Paper] |
| Reading layers in G | 4 evenly spaced layers, attention width 1024 | [Choice] |
| `R` (attempts), `τ` | 3, 0.5; `τ` tuned on validation data, `R` reviewed after task 5 | [Choice] Each retry adds a pass through G and the runtime |
| Local test models | Tiny random-weight K2-Horizon models built from the real code with small configs | Only to check that code runs, never for results |

**Bridge size.** With attention width 1024 throughout, the four reading blocks need 67.1M parameters, `P↓` 10.0M and `C↑` 7.4M. With the small acceptance head and layer norms the total is 84.6M, 0.9% of G, just below the paper's 1–2%. `P↓` departs from Eq. 5: it reads all of G's tokens instead of the last one. With Eq. 5 and the same 32 vectors the total would be 129.1M.

**4-bit rules.** Load the original weights in 4-bit; do not use the ready-made GGUF or FP8 files, which are meant for inference. Gradients pass through the frozen 4-bit layers to the bridges. Every arm, including B0, uses the same 4-bit G. Run B0 once in 16-bit to report what 4-bit costs. The bridges and runtimes stay in 16-bit or higher.

**Custom code.** Both K2-Horizon models need `trust_remote_code=True`, so the revisions above are pinned. With the installed library version, `output_hidden_states=True` returned an empty list for the 0.9B model. Read layer outputs with forward hooks instead.

**Cache problem.** `transformers` 5.24.1 and 5.27.1 pass the generation cache as `cache`, but the K2-Horizon code only knows `past_key_values` and ignores the new name. `generate` then forgets everything before the last token and shows no error. Version 5.4.0 is not affected. `models.py` renames the argument, so always load K2-Horizon through it.

**Shared runtime base.** Code and math use the same base weights, so swapping them changes the adapter, encoder and controller, not the whole model. State this when reporting K4. K2-Horizon also publishes code and math expert checkpoints (`rl_code2`, `rl_math2b`), but this plan does not use them.

**When to switch to MiniCPM5-1B.** Switch if the 0.9B model fails the load or gradient checks in task 2, or scores clearly lower than MiniCPM5-1B on validation at the output limit we can afford (task 5). Decide before stage 2, because the bridges must be retrained after a switch.

## 3. Problems in the paper that affect the implementation

These would give wrong or meaningless results if implemented literally.

1. **The verifier can leak test answers.** The paper lets unit tests veto a proposal and also reports pass@1. If the same hidden tests do both, the score is inflated.
   *Fix:* two separate interfaces. `check_public` may be used in the loop: docstring examples for HumanEval, the first assert only for MBPP, equation consistency for math. `score_hidden` is used only by the evaluator. Training labels may use the full tests of training-split items. Error messages shown to G or R come only from `check_public`. Every arm gets the same public information, the same number of attempts and, when it retries, its previous output and error.
2. **The verifier cannot check a delta.** `V(Δ)` is applied to vectors, but tests run on code. *Fix:* `V` checks the code or derivation that produced the delta. A correct program with a badly written slot will still pass, so memory quality is measured separately (task 11).
3. **The reject path ends the task.** In Algorithm 1 only "accepted but failed verification" is retried. Since `A` is trained to predict `V`, a better `A` turns retries into immediate failures. *Fix:* [Choice] a rejection also means "revise and try again", always, until the attempts run out. This departs from Eq. 9, so the paper's version is kept as comparison run A6. Log all four combinations of `A` and `V`.
   *When attempts run out:* submit the attempt with the highest acceptance score among those that passed the public checks, or among all attempts if none passed. Arms without `A` submit their latest passing attempt, or else their latest. Nothing is written to memory.
4. **G may never learn why an attempt failed.** Algorithm 1 builds the summary before `V` runs, while Figure 6 runs `V` first. *Fix:* [Choice] run `V` first and put its result and error into the event. `C↑` reads `u` directly as well as the memory, so the error reaches G even if the controller does not write it to a slot. R gets the exact error as text, because 16 vectors cannot be expected to carry code or line numbers.
   *Consequence:* `A` now sees the public result, so predicting that same result would be trivial. Train `A` to predict whether the work passes the **full** checks of training-split items.
5. **Stage 2 needs a memory that stage 3 creates.** The up bridge is trained before the controller that writes the slots. *Fix:* stage 2 uses the rule-only writer (ablation A4), so A4 is built first.
6. **Text generation blocks gradients to `P↓`.** The task loss cannot flow back through sampled code and tool runs. *Fix:* [Addition] in stage 3 add a loss on R's reference output given `C`, which trains `P↓` directly.
7. **The interference measure can be zero by construction.** With everything frozen and only one runtime active, adding math cannot change code results (Eq. 17). *Fix:* report two numbers: (a) attaching math to finished bridges, expected exactly 0 and used as a software check; (b) bridges trained on code only versus code and math, the real measurement.
8. **The benchmarks barely exercise memory or decisions.** HumanEval, MBPP and GSM8K are single short problems. With few candidate slots, "choose 3" is no choice at all. R also sees the whole problem, so it can ignore `C`. *Fix:* [Addition] the multi-step task set in task 1.
9. **LatentMAS (B5) uses one model for all agents.** Its public code loads a single model and passes that model's internal cache between agents. *Fix:* run B5 with the 4-bit K2-Horizon-7B in every role and state that its parameter budget differs. The public code must first be adapted to K2-Horizon.
10. **CodeUpdateArena has several conflicting updates per function** (161 updates, 54 functions). One adapter cannot learn them all. *Fix:* pick one update per function for each "new version" and repeat with three different selections.
11. **A key comparison is missing.** Without the runtime alone, we cannot tell whether G contributes anything. *Fix:* [Addition] baseline B6, runtime + LoRA + same attempts, no G.
12. **Retries may work without G.** R sees its own error, so it may repair its work whatever G sends. *Fix:* [Addition] comparison run A5: the full system, but every retry reuses the first `C`. G's feedback helps only if the full system beats A5.
13. **Public feedback is often weak.** MBPP shows one assert, and the math check only finds false arithmetic. Many wrong answers therefore produce no error, and a rejection by `A` alone says that something is wrong but not what. Report retry results separately for "error available" and "no error".

## 4. Code layout

```
src/capstone/
  config.py          settings dataclasses, loaded from configs/*.toml
  contract.py        shapes and data types shared by all runtimes
  general_mind.py    frozen G, reading blocks, decision summaries
  bridge.py          P↓, C↑, gated cross-attention, acceptance head, probe decoder
  memory.py          typed slot table, apply delta, change log
  controller.py      rule layer, learned layer, straight-through top-k
  runtime.py         small model + LoRA, event encoder, tools
  verify.py          check_public / score_hidden for code and math
  sandbox.py         runs generated code with limits
  loop.py            Algorithm 1 with the changes in section 3, items 3 and 4
  data.py            dataset loading, splits, traces
  multistep.py       generated multi-step tasks
  train.py           stages 1–4, checkpoint and resume
  baselines.py       B0–B6
  evaluate.py        runs an arm, writes one JSONL row per item
  report.py          metrics, paired tests, tables
configs/             one TOML file per run
notebooks/colab.ipynb   thin launcher only; no logic
tests/
```

The interface every runtime must satisfy:

```python
@dataclass(frozen=True)
class Attempt:
    artifact: Artifact   # the code or derivation R wrote
    feedback: str        # output of check_public, trimmed to a fixed length; may be empty

class Runtime(Protocol):
    domain: str
    def execute(self, task: str, C: Tensor, previous: Attempt | None) -> Artifact: ...  # C: [m, 1536]
    def encode(self, event: Event) -> Tensor: ...                       # [1536]
    def propose(self, u: Tensor, M: Tensor, C: Tensor) -> Proposal: ... # indices, deltas
```

`previous` is `None` on the first attempt and holds only the latest attempt after that. It belongs to the current step and is never stored in slot memory.

The up bridge maps memory `[16, 1536]` plus the event vector `[1536]` to `Z [16, 4096]` and `z_Δ [4096]`. The paper does not define how `z_Δ` is made; here it is one extra learned query in `C↑`, applied to the same input, with the proposal added to the memory. [Choice]

## 5. Working on Colab

- **Environment.** Colab's current runtime has Python 3.13, matching this project. Run `uv sync --frozen`, then `uv run python -m capstone.train ...`. This creates its own environment instead of changing Colab's packages. The lockfile includes Linux GPU builds, but they have **not been tested on Colab**; the first notebook cell must check `torch.cuda.is_available()`.
- **Getting the code there.** Clone from [ata-sesli/capstone](https://github.com/ata-sesli/capstone), which is public.
- **GPU.** The weights should take about 10 GB: 7.6 GB for the 4-bit G, whose word tables stay in 16-bit, and 2.2 GB for the runtime. In 16-bit they would take 20.2 GB. An L4 (24 GB) is the target, with small batches and gradient checkpointing; an A100 (40 GB) is the backup and is needed for the 16-bit B0 run. Training memory is extra, because gradients pass back through G. These are calculations; tasks 2 and 5 measure the real values.
- **Sessions end without warning.** Save trainable weights, optimizer, step, random state and data position to Google Drive every 15 minutes and at each stage end. Write to a temporary name and then rename. Keep the last two. Every command accepts `--resume`.
- **Storage.** Download models to the session's local disk each time. Drive holds only checkpoints, cached features and result files.
- **Load fewer models.** Everything frozen can be computed once and cached:
  - stage 1 needs only R;
  - stage 2 needs only G, with event vectors cached;
  - stage 3 needs both;
  - stage 4 trains the acceptance head from cached features.
- **Generated code** runs on Colab only, never on the Mac. It runs in a separate process with time, memory and file limits and no Drive access. Mount Drive only in the training process, and run code evaluation in a session without Drive mounted. A subprocess limit is not a full security boundary.

**Compute warning.** The closest published work, Bicameral Model, reports about 11 hours on 8 GPUs per run at the 4B size, and 4–55 hours on one GPU at 0.6B. Our G is larger than 4B, and K2-Horizon's makers recommend high reasoning effort with at least 32,768 output tokens, which would make evaluation slow. Our design differs, so this is a caution, not an estimate. Running every variant with three seeds may not be affordable on Colab. Task 5 measures the real cost before we commit, and section 8 ranks what to drop.

## 6. Tasks

Each task lists what must be true before moving on. Write the tests first.

Progress on 30 December 2026. A box is ticked only when the whole task is done.

- [x] 1. Data and math checker
- [x] 2. Interface and bridges
- [x] 3. Slot memory and rule controller
- [x] 4. Code checker, loop and text baselines (open points are listed there)
- [ ] 5. Stage 1 and cost measurement
- [ ] 6. Stage 2: up bridge
- [ ] 7. Stage 3: down bridge and learned controller. Only `P↓` has been piloted, ahead of tasks 5 and 6 and without LoRA:
  - [x] carry one unseen rule in a known pattern
  - [x] carry exact numbers, and most exact words
  - [ ] carry several rules, or the needed one of several
  - [ ] carry new kinds of rules
- [ ] 8. Stage 4: acceptance
- [ ] 9. Second runtime and swapping
- [ ] 10. Remaining baselines and ablations
- [ ] 11. AS1–AS4
- [ ] 12. AS5: library version update
- [ ] 13. Optional: reinforcement learning on `P↓`

### Phase A: working system without learned communication

**1. Data and math checker** (`data.py`, `verify.py`, `multistep.py`)

No code from the datasets, the tasks or a model is run in this task.

- Load HumanEval (164, test only), MBPP (374 train / 90 validation / 500 test), GSM8K (7,473 / 1,319) and MATH (7,500 / 5,000, from `EleutherAI/hendrycks_math`) into one common format. Store downloads in `.cache/huggingface` inside the project folder (gitignored).
- Hold out 10% of GSM8K and MATH training data for validation. Never use test items for tuning.
- Remove training items that nearly duplicate a test item.
- Build the math part of `check_public` and `score_hidden`. Accept equivalent answers, such as `1/2` and `0.5`.
- Write a script that generates multi-step tasks from templates [Addition]: 3–5 edits on one small module, or a derivation with dependent subgoals. Each has a checkable constraint, such as "keep this signature". Each task has two versions: both models see the constraint, or only G sees it, so success requires it to travel through `C`.
- Generate a small sample for the user to review. Do not generate the full set yet.
- *Done when:* split sizes match, no test item appears in training data, the math scorer accepts every reference answer and rejects deliberately wrong ones, and the user has reviewed the sample.

**2. Interface and bridges** (`contract.py`, `bridge.py`, `general_mind.py`)

- Implement Eq. 5–8 (`P↓` later changed, see the experiment below). Attach reading blocks to G with forward hooks.
- *Done when:* with `α = 0`, G's output is bit-identical to the original; G gets no gradients; generation with and without cache agrees; the parameter count is within 1–2% of G.
- Add `bitsandbytes` to the project and repeat the checks on Colab with the real 4-bit G. Also load the real 0.9B runtime and check that gradients reach `C` and its LoRA adapter. Record peak memory for one forward and backward pass.
- **Result (26 December 2026, A100 40 GB, seed 0): all checks passed** with the real weights, with G in 16-bit and in 4-bit. See `results/task2-a100.json`. Reproduce with `notebooks/colab.ipynb`.
  - Cached and uncached logits differ by about 1% from rounding, with and without reading `Z`. They are bit-identical only on the tiny 32-bit models.
  - One forward and backward pass with 512 + 512 tokens and batch 1 peaked at 24.3 GB and took 0.28 s with G in 16-bit. In 4-bit it took 0.34 s. Its 33.0 GB peak includes the 16-bit G that was still loaded. Measured alone on an L4 (28 December 2026), 4-bit peaked at 14.3 GB and took 0.62 s, so it fits.
  - Wiring test: after overfitting four examples, each bridge gave 4 of 4 correct answers, and 0 of 4 with swapped vectors. This does not show that the method generalises.
  - From the same start, gradients and first losses differed clearly between 16-bit and 4-bit, so bridges trained with one should not be assumed to work with the other.
- **Precision check (29 December 2026, A100; issue #2).** The same seven inputs in 16-bit, in 4-bit, and in 16-bit with the weights rounded to 4-bit. See `results/precision-a100.json`; reproduce with `notebooks/hassasiyet.ipynb`.
  - On six inputs the last two were identical, so the differences come from rounding the weights, not from the 4-bit layers.
  - With the current `P↓` the gate gradients had a similar size in 4-bit (median ratio 1.03, range 0.44 to 1.30), but their direction differed on some inputs. Train and use the bridges in the same precision.
  - The 17 to 65 times larger gradients of the first A100 report did not appear again. Their cause is not proven.
- **Down bridge experiment (28 December 2026, L4, 4-bit G, 3 seeds; issue #3).** G reads eight rules and R must name all eight from `C` alone. Chance is about 3%. See `results/bridge-width-l4.json`; reproduce with `notebooks/kopru_deneme.ipynb`.

  | `P↓` reads | Vectors | Size | Accuracy |
  |---|---|---|---|
  | last token (Eq. 5) | 8 | 16.8M | 27.5 ± 2.3% |
  | last token (Eq. 5) | 32 | 54.6M | 30.8 ± 0.7% |
  | all tokens | 8 | 10.0M | 23.8 ± 5.7% |
  | all tokens | 16 | 10.0M | 74.1 ± 33.1% |
  | all tokens | 32 | 10.0M | 77.1 ± 14.4% |
  | all tokens, extra run at learning rate 0.001 | 32 | 10.0M | 99.5 ± 0.2% |

  - Swapped vectors gave about 3% for every version, so the answers came through `C`.
  - This is a synthetic task with 32 known words. It measures how much `C` can carry, not code or math accuracy. The last-token versions still had a training loss of about 1.8 to 2.3 after 1500 steps, so longer training might raise them.
- At `α = 0` only `α` itself receives a gradient on the first step. This is normal, but `α` must be logged to confirm it moves.

**3. Slot memory and rule controller** (`memory.py`, `controller.py`)

- Code slots: module 1, symbols 6, calls 3, types 1, tests 4, risks 1. Math slots: assumptions 2, definitions 2, identities 2, derivations 6, subgoals 3, dependencies 1. [Choice]
  - Measured on 180 generated tasks, with every reference step accepted: with 12 slots, five of the six templates lost one entry per task. With 16 slots none did. The loss came only at the last step, after G had read the memory for the last time, so 12 slots had not hurt these tasks. The extra slots leave room for five-step tasks.
- A name table maps each entity to a slot. When a type is full, reuse its least recently used slot; this counts as one changed row.
- Rule layer: Python `ast` call graph for code, derivation dependencies for math, then a priority queue. This is A4.
- Record every accepted change so memory can be rebuilt from the log.
- *Done when:* no update changes more than `k_s` rows, untouched rows are bit-identical, a rejected proposal changes nothing, and replaying the log reproduces the memory.

**4. Code checker, loop and text baselines** (`sandbox.py`, `verify.py`, `loop.py`, `runtime.py`, `baselines.py`, `evaluate.py`)

- Build the sandbox and the code part of `check_public` and `score_hidden` first.
- Run the reference solutions of the code datasets and the multi-step sample. Generate the full multi-step set only after they pass.
- Implement the loop with a text channel first. This is B1. Every failed or rejected attempt is retried with the previous output and error.
- Give B0 and B6 the same retry rule, using their own previous output and error. B2 gets the same number of candidates.
- Add B0 (G alone), B2 (fixed generate–filter–select pipeline, since Agentless targets whole repositories) and B6 (runtime alone).
- *Done when:* every code reference solution passes its scorer, or is listed and excluded; deliberately wrong ones fail; an endless loop is stopped; a test proves the loop cannot reach `score_hidden`; tests show that a rejected attempt is retried, that the next attempt receives the previous output and error, that memory stays unchanged, and that the loop stops after `R` attempts; all four baselines produce result files from one command, and B0 and B6 are plausible next to published scores for those models. Published K2-Horizon scores use high reasoning effort, so lower scores are expected at a lower setting.
- **Result (29 December 2026, A100, validation split, 20 items per dataset, seed 0).** See `results/task4-a100.json`; reproduce with `notebooks/task4.ipynb` and `--split validation`.

  | Arm | MBPP | GSM8K | MATH | Multi-step | Hidden rule | Seconds per item |
  |---|---|---|---|---|---|---|
  | B0 | 17 | 15 | 18 | 15 | 15 | 9.7 |
  | B1 | 16 | 18 | 16 | 20 | 19 | 15.3 |
  | B2 | 17 | 17 | 16 | 17 | 17 | 25.8 |
  | B6 | 8 | 12 | 14 | 8 | 0 | 22.4 |

  - Hidden rule: 0 of 20 without G and 19 with its instructions, so G passes on information that R does not have. B0 and B1 do not differ clearly on the other datasets (65 and 70 of 80, exact McNemar p = 0.23).
- **Open points before the final runs:**
  - B0 solves the whole multi-step task and boxes a later result: 4 of its 5 errors. Left for later as issue #13.
  - G often writes the solution into its instruction (issue #10). In 60 hidden-rule tasks, 73 of 95 math instructions held the correct result and 70 of 136 code instructions held code. The prompt now forbids both, and `summary.json` reports the remaining share as `instructions_with_solution`. The effect of the new prompt has not been measured yet.
  - The multi-step tasks now have train, validation and test splits that share no rule. Each template has a pattern with numbers, whose values are divided among the splits, and one kind of rule that only the test split has. `bill` and `print_shop` have only 4 validation and 5 test rules each.
  - Repeating the baselines is optional and does not affect the next steps: they already showed that the division of labour works. From now on our system is compared directly with B1 on hidden-rule tasks. Both changes make the B1 and multi-step numbers above incomparable with new runs, so B1 runs once on any new tasks we use. Run `capstone.validate` on Colab before using the new multi-step tasks.

### Phase B: training

**5. Stage 1 and cost measurement** (`train.py`)

- Train each LoRA adapter on training-split solutions and traces. Train `E` to predict event properties (slot type, pass/fail, kind of error). [Choice: the paper gives no loss for `E`]
- Collect failed attempts on training-split items with their public errors. Train the adapter on repairs too: task, failed attempt and error in, reference solution out.
- Before training, compare K2-Horizon-0.9B and MiniCPM5-1B on validation data with the same output limit. Record accuracy, output length and truncated answers. Apply the switching rule from section 2.
- Choose G's and the runtime's reasoning effort and output limit on validation data, then fix them for every arm.
- Time 100 steps of each stage on L4 and A100, and record peak memory and compute units used.
- *Done when:* the adapter is no worse than the base runtime on validation, a killed session resumes with the same loss curve, and we have a measured budget for section 8.

**6. Stage 2: up bridge**

- Train `C↑`, the reading blocks and the probe decoder `D_ω` with the task and reconstruction losses. Memory comes from the rule controller.
- Reconstruction targets are summaries built from logged facts, for example "signature kept, 3 of 3 tests passed" or "failed: returns None for an empty list". Include failed attempts, so G learns to read failures before evaluation.
- Task-loss target: the final answer for math, the decision summary for code. The scored program is always R's accepted artifact, since 16 vectors cannot be expected to carry a full program. [Choice]
- **Go/no-go check:** G must do clearly better with the correct `Z` than with a `Z` taken from another problem. If not, stop and fix this before stage 3. Check separately that G can tell from `Z` whether an attempt failed and what kind of error it had.

**7. Stage 3: down bridge and learned controller**

- **Pilot (29 December 2026, A100, 4-bit G, no LoRA).** Only `P↓` was trained, for 800 steps on hidden-rule tasks. See `results/bridge-training-a100.json` and `notebooks/kopru_egitim.ipynb`.

  | System | 60 tasks | Seconds per task |
  |---|---|---|
  | B1 | 52 | 20.1 |
  | `P↓`, 3 seeds | 33.0 ± 1.0 | 3.1 |
  | `P↓`, G given a wrong rule | 0 | 1.9 |

  - With one rule per template left out of training, `P↓` solved 0 of 23 tasks with those rules and B1 solved 20. It selects among known rules and does not transmit a new one yet. The many-rules pilot below follows up on this.
  - Handing over an instruction took a median of 16.3 s as text and 0.12 s as vectors (`results/handover-time-a100.json`, `notebooks/kopru_hiz.ipynb`).
- **Many-rules pilot (29 December 2026, A100, 4-bit G, no LoRA).** Only `P↓` was trained, on one-step tasks from four rule patterns. R first writes down the rule it received, then solves the task. The test has 120 tasks whose rules do not occur in training. See `results/bridge-many-rules-a100.json` and `notebooks/task4_a100.ipynb`.

  | System | Operation | Shipping | Identifier | Status text | All (120) | Seconds per task |
  |---|---|---|---|---|---|---|
  | B1 | 30 | 30 | 28 | 30 | 118 | 2.1 |
  | `P↓`, 5,563 rules, 2,500 steps, 3 seeds | 12 / 1 / 28 | 1 / 9 / 15 | 5 / 19 / 12 | 0 / 0 / 0 | 18 / 29 / 55 | 0.3 |
  | `P↓`, 11,268 rules, 6,000 steps, 2 seeds | 27 / 30 | 28 / 30 | 22 / 17 | 0 / 0 | 77 / 77 | 0.2 |

  - `P↓` can transmit an unseen rule. Given a wrong rule, it solved 0 of 120, and in the long run R wrote down exactly that wrong rule in 76 of the 90 tasks without status texts.
  - It does not transmit exact words: status texts scored 0, also on rules from training (0 of 18). All identifier errors were in the length; the case and the joining symbol were always right.
  - Limits: the unseen rules are new values in the same four patterns, the tasks have one step, and the long run has two seeds. The training targets skip R's reasoning, so R answers without it; this explains part of the speed difference.
  - Open: new kinds of rules, and the multi-step tasks with this training. The next entry follows up on exact words.
- **Exact words and numbers (30 December 2026, A100, 4-bit G, no LoRA).** Same tasks and test as the many-rules pilot. The new `P↓` (`WordBridge`) also reads G's input word vectors. Before the rules it practises copying random words and numbers, and it keeps copying in every fourth rule step. See `results/bridge-words-a100.json` and `notebooks/kopru_kelime.ipynb`; the code is in `bridge.py` and `train.py`.

  | System | Operation | Shipping | Identifier | Status text | All (120) |
  |---|---|---|---|---|---|
  | B1 | 30 | 30 | 28 | 30 | 118 |
  | Word vectors, no copying, 2 seeds | 30 / 2 | 20 / 8 | 29 / 27 | 0 / 0 | 79 / 37 |
  | Word vectors, copying words, 1 seed | 30 | 20 | 3 | 24 | 77 |
  | Word vectors, copying words and numbers, 2 seeds | 30 / 30 | 30 / 30 | 30 / 30 | 24 / 20 | 114 / 110 |

  - In the last version every number of the unseen rules arrived exactly, in both seeds. It solved 60 of 60 training tasks, and 0 of 120 when G was given a wrong rule. It took 0.2 s per task.
  - All 16 remaining failures are wrong words in status texts: 53 and 47 of 60 words were right. Copying words alone gave 56 of 60. A likely cause, not tested, is that numbers now take part of the same 4,000 copying steps.
  - Limits: the four rule patterns are the same as in training and the tasks have one step. The earlier `P↓` was not tried with the copying practice, so the share of the word vectors in the gain is unknown.
  - Open: a longer copying practice. The next entry tests several rules at once and new kinds of rules.
- **Several rules and new kinds of rules (30 December 2026, L4, 4-bit G, no LoRA).** The bridges above were tested on harder tasks, then trained further on 21 other rule kinds with varied wording and 1 to 5 visible rules. A second version reads G's tokens three times instead of once. One seed each. See `results/bridge-hard-rules-l4.json` and `notebooks/kopru_zor.ipynb`.

  | System | One rule (40) | Two rules (30) | Four rules (30) | One of four (40) | New kinds (60) | Earlier test (120) |
  |---|---|---|---|---|---|---|
  | B1 | 36 | 25 | 27 | 39 | 60 | not run |
  | `P↓` before, 2 seeds | 13 / 1 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 115 / 111 |
  | `P↓`, varied training, 90 minutes | 34 | 0 | 0 | 1 | 1 | 104 |
  | `P↓`, three reading passes, 45 more minutes | 33 | 1 | 0 | 2 | 2 | 108 |

  - **`P↓` does not work yet with several rules or new kinds of rules.** Varied training fixed the dependence on the wording of the tasks, but not these two.
  - With four visible rules, R nearly always wrote the right kind of rule, but with wrong values: 45 of 117 values were right with one pass and 52 of 114 with three, against 114 of 120 when only one rule was visible. Many wrong values also occur in a neighbouring rule.
  - Three reading passes gave no clear gain. The run was short, so this does not rule them out.
  - B1 solves the same tasks, so G understands them and R can carry them out. The loss is in the handover.
  - Next idea, not built or tested: add 32 learned slots after the request in G's input, so that G's own layers choose what to pass on. This must fit in memory, because gradients then pass back through G.
- Train `P↓` and `g` with the task loss, the sparsity loss (Eq. 13) and the added runtime loss (section 3, item 6).
- Train on retries as well as first attempts: G reads the `Z` of a failed attempt and sends a new `C`, and the runtime loss is on the reference output given that `C`, the failed attempt and its error.
- Candidates come from the rule layer; the learned layer ranks them and writes deltas.
- **Go/no-go check:** on tasks where only G sees the constraint, the correct `C` must beat a shuffled `C`. Also report how often there are more than `k_s` candidates; otherwise the learned choice was never tested. On retries, compare the new `C` with reusing the first `C`; this is an early look at A5.

**8. Stage 4: acceptance**

- Train `A` on training-split proposals, labelled by the full checks and not only the public ones. Include enough failures, especially work that passes the public check but fails the full one; the mix is recorded.
- Tune `τ` on validation data.
- *Done when:* `A` beats both always predicting the majority class and simply repeating the public result, and calibration is reported.
- Joint fine-tuning, which the paper lists as optional, only if budget remains.

### Phase C: experiments

**9. Second runtime and swapping**

- Train shared bridges on code and math together, then attach each runtime by configuration only.
- Also freeze bridges trained on code alone and add math by training only math's `E`, `g` and `η`. This is the direct K4 test.
- *Done when:* checksums prove the shared weights did not change during the swap.

**10. Remaining baselines and ablations**

- B3: up direction only. B4: `C↑` reads R's hidden states instead of slots. B5: LatentMAS.
- A1: write all slots. A2: no acceptance step. A3: separate interface per runtime. A4: rule controller only.
- [Addition] A5: retries reuse the first `C`. A6: the paper's Eq. 9, where a rejection ends the task.
- B3, B4, A1 and A3 need their own training. A2, A4 and B5 mostly do not. A5 and A6 need none.

**11. AS1–AS4**

| Question | Comparison | Measures |
|---|---|---|
| AS1 latent vs. text | Full system vs. B1 | pass@1, accuracy, latency per step |
| AS2 interference | Section 3, item 7 | Accuracy difference with interval |
| AS3 clean context | Full vs. B0 and B1 | `ρ` = G's tokens ÷ monolithic tokens; latent vectors reported separately |
| AS4 who decides | B6; A5; shuffled `C`; constraint changed only at G; R's output restricted | Accuracy drop, constraint-following rate, linear probes |

- Report the result after each attempt, the number of attempts used, and how often a retry repairs or breaks the work.
- Count reasoning tokens in every token and latency figure.
- Memory diagnostics: slot stability, correct-slot rate, and accuracy after blanking a slot.
- Assign each failure to one cause: slot choice, delta, interface, decision or verifier.
- Use three training seeds for the main arms. Compare arms on the same items with McNemar's test (pass/fail) and paired bootstrap intervals. [Choice: the paper names no tests]
- HumanEval has only 164 items, so differences of a few points will likely be inconclusive there.

**12. AS5: library version update**

- Use CodeUpdateArena (670 examples, all test). Add VersiCode or GitChameleon 2.0 only if time allows.
- An open teacher model running on Colab turns each update's documentation into examples and exercises. Check them by execution, and remove any that resemble the benchmark's test items.
- Update only the code adapter and controller (Table 5). Section 4.5 of the paper also lists the encoder; keep it frozen and note this.
- Measure new-API accuracy without documentation, retained accuracy on MBPP and HumanEval, and math accuracy. Prove by checksum that G, the bridges and math are unchanged.
- Search K2-Horizon's public training data for the updated APIs first, since an update it has already seen is not new knowledge.
- Compare with the same LoRA update applied to the 4-bit K2-Horizon-7B, so the forgetting claim has a reference.

**13. Optional: reinforcement learning on `P↓`** (Eq. 16)

- Only if tasks 1–12 are finished and stage 3 passed its check. The reward comes only from the verifier, on training-split items.

### Draft: asking G during a step, and long tasks

**Status: draft of 30 December 2026.** Nothing here is built. It adds to tasks 5–12 and changes none of them until the team approves it (section 10, item 7). All of it is [Addition].

**D1. R can ask G while it works**

Today G sends `C` once per attempt and hears back only after the check. With D1:

1. R pauses at fixed points, such as after a function or a derivation step.
2. A small trained gate reads R's hidden states and decides whether to continue or ask.
3. To ask, a bridge turns R's hidden states of this attempt into 32 question vectors. They are also how G sees the unfinished work.
4. G reads the question after the task it has already read, whose cache is kept. `P↓` turns the new states into 32 answer vectors.
5. R continues from where it paused. The first 32 vectors (the instruction) stay in place; the answer is a second block with its own learned mark.

- Only R starts an exchange. G interrupting R is left for later, because G would have to keep watching.
- G, the checker, the slot memory and the retry rules stay the same. Questions and answers are never written to memory.
- What changes in the design:
  - `Runtime.execute` returns a finished artifact, so it needs a way to pause and continue.
  - The question bridge reads hidden states, while `C↑` reads slots. B4 already replaces the slots with hidden states, so B4 must be redefined if D1 is adopted.
  - B1 needs a version in which R may ask in text. Otherwise a gain could come from asking and not from the vectors.
- **New tasks are needed.** In the current one-step tasks the first `C` can already hold everything. In the new ones each side knows something the other does not: G has a rulebook of about 20 rules, and only R sees the case that decides which rule applies.
- **Order of the tests:**
  1. Always ask once, without a gate. The correct question must clearly beat a question taken from another task and beat not asking.
  2. Add the gate, with tasks that need no question mixed in. Its label is whether asking changes a wrong result into a right one, not whether R looks unsure. It must beat asking at random equally often.
  3. Allow several questions in longer tasks.
- If test 1 fails, stop and leave D1 out.

**D2. Long tasks, such as a whole script or a long derivation**

What exists: every step starts with a new prompt that holds the current module or the earlier results, not the old reasoning. G reads notes on accepted work from at most 16 slots. This works with text notes; the vector version is not trained.

What is missing:

- **Splitting.** The multi-step tasks arrive already divided into steps. For an open task, G must write the list of steps first, as text. The public checks of each step must come from the task, or the step is marked as unchecked. G's list must not be treated as proof that a step is right.
- **Compaction inside a step.** Reasoning and answer share a limit of 2,048 tokens, and longer output is cut off. A step that reaches the limit is split into smaller steps, since R's reasoning is already dropped between steps.

Code and final results stay as exact text and are never replaced by vectors, because `P↓` still gets some words wrong. In D1, G reads 32 vectors instead of R's full text, which also keeps G's context short.

**When.** Test 1 of D1 comes before task 6, on short tasks. Then D2. Then both together: R asks during the steps of a long task that G has split.

## 7. Order and dependencies

```
1 ─┬─> 4 ─> 5 ─> 6 ─> 7 ─> 8 ─┬─> 9 ─┬─> 11
2 ─┤        (cost)            ├─> 10 ┘
3 ─┘                          └─> 12        13 last, optional
```

Tasks 1, 2 and 3 are independent, so the team can split them.

## 8. What to drop first if compute runs out

1. **Must have:** B0, B1, B6, full system, A4, A2, A5; code and math; AS1–AS4.
2. **Next:** AS5, B4, A1, A6.
3. **Then:** B3, A3, B5, B2.
4. **Last:** extra update benchmarks, joint fine-tuning, reinforcement learning.

Reduce seeds from three to one for tier 3 before dropping it. Report anything dropped.

## 9. Final verification

- `uv run pytest` and `uv run ruff check` pass.
- A fresh Colab session reproduces one results table from saved checkpoints with one command.
- Checksums of all frozen weights match before and after every stage.
- Every reported number traces to a config, commit, seed and result file.
- Negative results are reported. If B6 matches the full system, the paper's main claim is not supported. If A5 matches it, G's feedback between attempts is not shown to help.

## 10. Decisions

1. **Multi-step constraint tasks (task 1): approved** on 26 December 2026. They are part of task 1.
2. **Teacher model for AS5: an open model on Colab.** This is the working choice. Pick the exact model at task 12, based on the GPU available then.
3. **Colab plan and monthly budget: open.** Decide after task 5's measurements. This sets how much of section 8 is realistic.
4. **Precision of G: open.** 16-bit fits on the A100 and was slightly faster; an L4 needs 4-bit, which fits there with 14.3 GB. The larger gate gradients in 4-bit appeared again on the L4 and are still unexplained. Section 2 still says 4-bit. Choose one before stage 2 and keep it in every arm.
5. **Feedback loop: approved** on 26 December 2026. A rejection is always retried, checks run before the summary, and R sees its previous output and error (section 3, items 3 and 4).
6. **Shape of `P↓`: approved** by the team on 29 December 2026 (issue #3). It reads all of G's tokens with learned queries, with `m = 32`. The Eq. 5 version stays available as `Bridges(sizes, last_token_only=True)`. The proposal must state this departure from Eq. 5.
7. **Asking G during a step, and long tasks: open.** Drafted on 30 December 2026 at the end of section 6. Only R may start an exchange for now. Decide after the first test, in which R always asks once.

## Sources for facts outside the paper

- Model sizes, licences and recommended settings: [K2-Horizon-7B](https://huggingface.co/IFM/K2-Horizon-7B), [K2-Horizon-0.9B](https://huggingface.co/IFM/K2-Horizon-0.9B), [MiniCPM5-1B](https://huggingface.co/openbmb/MiniCPM5-1B).
- Dataset sizes: Hugging Face dataset viewer.
- [Bicameral Model](https://arxiv.org/pdf/2605.11167), Table 14 (compute).
- [LatentMAS code](https://github.com/Gen-Verse/LatentMAS).
- [CodeUpdateArena](https://github.com/leo-liuzy/CodeUpdateArena).
- [Colab runtime versions](https://research.google.com/colaboratory/runtime-version-faq.html).
