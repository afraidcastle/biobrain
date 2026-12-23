# Data/supervision ceiling pilots — pre-registered protocol (card `t_a61c83cc`)

Status: **pre-registered before any frozen-suite v1 evaluation of any mechanism
condition in this card**. Frozen suite v1 (`general_semantics_tasks.jsonl`) sha256
`d427378d7d3525d5145d4fb91984acab7837e7a4a6f578b94b44c7b19ce0195c` is immutable and is
verified before and after every run. Suite v2 (`general_semantics_v2_tasks.jsonl`, sha
`f90ccbeafe84a0bcf84dfb39ed7e2c2cf07adb7ff9491d4ba080e187fa1c9e25`, commit 686205c) is
a blind pre-registered replication ruler: it is never used for training/tuning/development,
its targets are never inspected, and it is evaluated only if a v1 bar below is cleared.

## Question

All adapter/readout mechanisms on the frozen 33.7M cortex are null on content-specific
general-semantics gains, and the base model is ~15× under the Chinchilla token budget
(373.6M tokens over ~45.7M unique tokens, val BPB still falling). This pilot tests two
cheap **train-only supervision** levers per token on the published 33.7M cortex
(`runs/abl_16k_fullkv_gelu_full/best.pt` + sibling `sleep_lora.pt`, the published baseline
state), evaluated on frozen suite v1 + retention:

- **Arm A — auxiliary multi-token prediction heads.** Joint next-token CE + explicit
  next-2 / next-4 auxiliary CE heads (tied-embedding residual heads), equal-token and
  equal-wall-clock ablation against the identical next-token-only continuation.
- **Arm B — soft top-k teacher distillation from GPT-2-124M.** Teacher top-k
  distributions on the *same train-only tokens*, mapped through a documented byte-level
  tokenizer alignment, added to the next-token CE; controls with shuffled and blank
  teacher targets; equal-token comparison against the same next-token control.

B(i) (free-form teacher-generated instruction/QA text) is deliberately **not** used in
this pilot: the frozen v1 primary is raw-prose natural cloze with no note/instruction
context, generated-template data risks template leakage into the frozen suite's
instruction wrappers, and B(ii) directly tests supervision *per train token* without
synthesising new text. This is recorded as a scope decision, not a result.
Additional external text (scope C) is not used.

## Shared setup (all conditions identical unless stated)

- **Base state**: `best.pt` with the default `sleep_lora.pt` **merged exactly** into the
  backbone weights (rank-8 LoRA alpha 16 on qkv/proj/fc1/fc2 of 8 blocks; merge verified
  against `OwnCortex(auto_lora=True)` max logit diff < 1e-3). The merged base is the
  reference for retention and for frozen-v1 base rows (must reproduce published base:
  open 4/144 NLL 6.418, MC 104/144, paraphrase 0/144 NLL 11.558, lm_block BPB 1.3507).
- **Data**: `corpus_v2/v2_16k/train.bin` ONLY (45,721,156 BPE-16k tokens from the 232
  `corpus_v2` train books). Windows (256 tokens) are sampled deterministically from
  inside single train books using the cached recomputed train-book token boundaries
  (`runs/metal_16k/meta_learning/train_boundaries.json`, margin 0 tokens) with data-order
  seed `20261223`: let `offsets[s][r]` be the start of window `r` in step `s` for
  `s = 0..999`, `r = 0..15` (16,000 windows total, 4,096,000 token positions ≈ 0.09
  epoch of the 45.7M unique tokens). Any drawn window that contains a 16-token shingle
  occurring in a frozen v1 or v2 book is rejected at sampling time and redrawn from the
  same deterministic RNG (rejection count recorded; final leakage check = 0). **Every
  condition uses exactly the same `offsets[s][r]` stream.**
- **Optimization**: full fine-tune of the 33,694,208-param backbone (all params) from the
  merged base; AdamW (lr 3e-5, betas 0.9/0.95, weight_decay 0.1), linear warmup 20 steps
  from 0.1×lr then constant, grad clip 1.0, bf16 autocast, batch 16 × ctx 256 = 4,096
  tokens/step, **1,000 steps = 4,096,000 tokens** (unless a guard rollback occurs). LR
  chosen from a train-only/val-guard probe (lr 1e-4 exceeded the +0.02 retention bound in
  40 steps; lr 3e-5 reduced val NLL).
- **Replay + L2 anchor**: every training step computes next-token CE on the full batch
  (100% train-distribution replay of the pretraining objective; mechanism-specific terms
  are added to that same CE, never replacing it) and an L2-SP anchor
  `1e-3 · Σ_backbone (θ − θ0)²` toward the merged base weights (`θ0`).
- **Retention guard**: trainer val NLL on `corpus_v2/v2_16k/val.bin` with the exact
  trainer grid (ctx 256, 30 batches × 192 starts = 5,760 windows / 1,474,560 tokens;
  `val_nll(base merged)` recorded). Guard accepts iff `ΔNLL = val_nll(condition) −
  val_nll(base) ≤ +0.02`; on failure the condition is **rolled back** (checkpoint
  discarded, recorded as `rolled_back`, not evaluated on v1).
- **Seed**: `20261223` (torch/numpy/random); data order from the shared window stream.
- **Artifacts**: `runs/metal_16k/data_supervision/` (checkpoints, logs, teacher-target
  cache, guard/eval JSONs, gitignored `.pt`/`.npz`); results in
  `data_supervision_pilots_results.json` + `.md`.
- **No student self-generation** is used anywhere; no cortex/LoRA used in any prior card
  is modified; no v1/v2 template or book text enters training (leakage check below).

## Arm A — auxiliary multi-token prediction heads (`ft_mtp`)

- Two auxiliary heads inside the cortex: for horizon `k ∈ {2, 4}`, an explicit
  tied-embedding residual linear head `logits_k(h_t) = (h_t W_k + b_k) Eᵀ` with
  `W_k ∈ R^{512×512}`, `b_k ∈ R^{512}`, `E` the frozen tied token embedding (16384×512),
  initialized `W_k = I, b_k = 0` so each aux head starts as a copy of the LM head.
  Added params: `2 × (512×512 + 512) = 525,312` (1.56% of 33.69M). Heads predict tokens
  `t+2` and `t+4` from post-final-LN hidden `h_t` on all valid positions.
- Loss: `CE_next + 0.2 · CE_{t+2} + 0.2 · CE_{t+4}`. Heads are explicit and ablatable
  (discarded at inference; evaluated backbone is the standard next-token LM).
- Conditions:
  - `ft_mtp` (primary A): 1,000 steps with the auxiliary loss.
  - `ft_ntp` (equal-token control): 1,000 steps, identical data order/optimizer/seed,
    CE_next only.
  - `ft_ntp_short` (equal-wall-clock control): same NTP continuation truncated to
    `steps_short = floor(1000 × t_step(ntp) / t_step(mtp))`, where step times are
    measured by a 30-step timing probe (5 warmup + 30 timed steps on a separate model
    copy) run before training and recorded. Matches `ft_mtp`'s wall-clock at fewer tokens.
- Report: added params, step time / tokens-per-second / total seconds, val NLL Δ vs base,
  frozen-v1 metrics.

## Arm B — GPT-2-124M top-k distillation (`ft_distill`)

- **Teacher**: Hugging Face `gpt2` (GPT-2 124M, 12 layers, d 768, 12 heads, vocab 50,257,
  n_positions 1024), loaded `local_files_only=True`, fp16, eval mode; HF cache snapshot
  `607a30d783dfa663caf39e06633721c8d4cfcd7e`. License per HF model card: MIT (OpenAI
  GPT-2 modified-MIT release). **No generation sampling / no prompt templates**: the
  teacher is used only for next-token logits on train-only text. Teacher version, snapshot,
  config and license are recorded in results provenance.
- **Source text**: for each training window, the exact decoded bytes of the 256 BPE-16k
  tokens (train.bin, train-only). Teacher context = the same text prefix as the student
  (teacher tokenised over the same window string; no extra student text).
- **Tokenizer alignment (documented)**: both tokenizers are byte-level BPE.
  (1) Student token byte strings are the UTF-8 bytes of single-token decodes (verified
  that concatenated single-token bytes equal `decode(ids)` for windows; duplicate byte
  strings map to one canonical student id). (2) Teacher token byte strings come from HF
  GPT-2 offsets (char→byte mapped). (3) A position is aligned iff the next-token byte
  boundary of the student equals the next-token byte boundary of the teacher.
  (4) At aligned positions, take teacher top-K (`K = 32`) tokens and map each to a student
  id by exact byte-string equality; sum teacher probabilities per student id; keep the
  position iff matched mass `≥ 0.5`; renormalize the matched support (`≤ 32` unique ids)
  as the target distribution `q`. Positions failing alignment/mass are masked out
  (reported coverage).
- **Loss**: on a batch, `CE_next + 0.5 · softCE_teacher` where
  `softCE_teacher = mean_over_kept_positions( logZ_student − Σ_k q_k · logit_student(s_k) )`
  with `logZ_student` the full-vocab log-normaliser of the student (equivalently KL up to
  teacher entropy). Teacher targets for the exact 1,000-step window stream are cached once
  under `runs/metal_16k/data_supervision/teacher_cache/` and reused by every distill
  condition.
- Conditions:
  - `ft_distill` (primary B): 1,000 steps, teacher targets as above, β = 0.5.
  - `ft_distill_shuffled` (control): identical cache/compute, but within each window the
    target rows `(support ids, probs)` are cyclically shifted by a deterministic random
    offset (same target marginal distribution, destroyed position correspondence).
  - `ft_distill_blank` (control): identical supports/compute, but `q` is uniform over the
    support ids (content-free target).
  - `ft_ntp` / `ft_ntp_short`: shared next-token controls from Arm A.

## Frozen-suite v1 evaluation

Families: `cloze_open` (144), `cloze_mc` (144), `paraphrase` (144, variants A/B),
`lm_block` (12 × 1024-token held-out blocks, BPB at published protocol semantics; base
reference BPB 1.3507 / top-1 32.95%). Base rows are recomputed from the merged base with
the same scorer and must reproduce the published reference values. Per family/condition:
top-1 accuracy (span-exact + first-token for open/paraphrase), mean NLL/token, Wilson CI,
book-cluster bootstrap CI (2,000 resamples) for accuracy difference and NLL/token delta vs
base, exact McNemar vs base, approximate MDE; per-stratum splits for `cloze_open` (answer
length 1 vs 2-3; gold first-token train-frequency quartile from the 12M-token train.bin
sample); mechanism-vs-control paired book-bootstrap CIs and exact McNemar.

## Pre-registered success bars

**Arm A (`ft_mtp` clears only if all hold on frozen v1, primary `cloze_open`):**
(a) span-exact top-1 difference vs base book-bootstrap CI lower bound > 0;
(b) NLL/token delta vs base CI upper bound < 0;
(c) supervision-specific: NLL/token delta vs each of `ft_ntp` and `ft_ntp_short` CI
    upper bound < 0;
(d) retention `Δval NLL ≤ +0.02`.

**Arm B (`ft_distill` clears only if all hold on frozen v1, primary `cloze_open`):**
(a) span-exact top-1 difference vs base book-bootstrap CI lower bound > 0;
(b) NLL/token delta vs base CI upper bound < 0;
(c) content-specific: NLL/token delta vs each of `ft_ntp`, `ft_distill_shuffled`,
    `ft_distill_blank` CI upper bound < 0;
(d) retention `Δval NLL ≤ +0.02`.

If a bar is not met the result is an honest negative: no v2 evaluation and no tuning on
v1. Generic NLL/prefix calibration shifts that controls match are not semantic gains.
`cloze_mc` / `paraphrase` are reported as secondary; any material MC regression is
reported explicitly. A material change is interpreted only with the pre-registered CIs.

## Data hygiene / leakage

- corpus_v2 book-id disjointness from v1 (pg24/82/121/144/62/165) and v2
  (pg77/222/269/166/95/326/130/168/365/1122/383/790) ids is verified (`[]`).
- 16-token shingle 64-bit hash overlap of all sampled training windows (train-only, the
  exact 16,000-window stream) against the concatenated v1+v2 frozen book token streams is
  counted and reported (rate must be ~0; any match reported per window count).
- Teacher targets are distributions over train-only window text; no new text is generated
  or stored. No v2 tasks/targets are read unless a v1 bar is cleared.

## Reproduce

```
python3.13 data_supervision_pilots.py windows          # deterministic 1,000×16 window stream + book-id check
python3.13 data_supervision_pilots.py leakage          # 16-token shingle check vs v1/v2 books
python3.13 data_supervision_pilots.py probe-timing     # 30-step NTP vs MTP step times, steps_short
python3.13 data_supervision_pilots.py cache-teacher --start-step 0 --end-step 400 [--max-seconds 140]
python3.13 data_supervision_pilots.py cache-teacher --start-step 400 --end-step 1000 [--max-seconds 140]
python3.13 data_supervision_pilots.py train --condition ft_ntp --max-seconds 150 [--resume]
python3.13 data_supervision_pilots.py train --condition ft_ntp_short --max-seconds 150 [--resume]
python3.13 data_supervision_pilots.py train --condition ft_mtp --max-seconds 150 [--resume]
python3.13 data_supervision_pilots.py train --condition ft_distill --max-seconds 150 [--resume]
python3.13 data_supervision_pilots.py train --condition ft_distill_shuffled --max-seconds 150 [--resume]
python3.13 data_supervision_pilots.py train --condition ft_distill_blank --max-seconds 150 [--resume]
python3.13 data_supervision_pilots.py guard --condition base|ft_ntp|...
python3.13 data_supervision_pilots.py eval --condition base|ft_ntp|...
python3.13 data_supervision_pilots.py summarize
python3.13 -m unittest tests.test_data_supervision_pilots -v
```
```
