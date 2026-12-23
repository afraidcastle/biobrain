# Integrated pathways pilot (16k continued training) — pre-registered protocol (card `t_d4b2ea2b`)

Status: **pre-registered before any frozen-suite v1 evaluation of any mechanism condition in
this card**. The only frozen-v1 read performed before writing this document is the merged-base
reproduction check (`eval --condition base`), which reproduces the published frozen-v1 base rows
exactly (see "Base & ruler"). Frozen suite v1 (`general_semantics_tasks.jsonl`, sha256
`d427378d7d3525d5145d4fb91984acab7837e7a4a6f578b94b44c7b19ce0195c`) is immutable and is
sha-verified before and after every eval. Suite v2 (`general_semantics_v2_tasks.jsonl`, sha
`f90ccbeafe84a0bcf84dfb39ed7e2c2cf07adb7ff9491d4ba080e187fa1c9e25`) stays blind: it is never
read, trained on, tuned on, or evaluated here; it is run only if a v1 bar below clears (next
session), then reported with and without the flagged pg1122 book.

## Question

Every readout/adaptor mechanism bolted onto the frozen 33.69M 16k cortex has so far been null on
content-specific general-semantics gains. This is the first **architecture-integrated** pilot:
train the memory/copy pathway *inside* the continued-training loop instead of adding it
post-hoc, against a matched continued-NTP baseline at the same base init, seed, data order,
token budget and eval.

## Base & ruler

- **Base state**: `runs/abl_16k_fullkv_gelu_full/best.pt` (sha256 `9ccb5a81…`, 33,694,208 params,
  d 512, 8 layers, RoPE, GELU MLP, full MHA, ctx 256, vocab 16384) with its sibling
  `sleep_lora.pt` (rank 8, alpha 16, 32 modules: qkv/o_proj/mlp.fc1/mlp.fc2) **merged exactly**
  into the weights (`merge-base`): `W' = W + scale·(A@B)ᵀ`, scale 2.0. Merge verified against
  `OwnCortex(auto_lora=True)`: max abs logit diff 2.0e-5 on 5 train windows. The merged state is
  saved as `runs/pathways_16k/merged_base.pt` (state sha256 `47291386216a…`); it is the base init
  for every condition.
- **Frozen v1 base reproduction** (merged base, fp32, same scorer as conditions; ran before this
  protocol was frozen): cloze_open 4/144, NLL/token 6.4178; cloze_mc 104/144; paraphrase 0/144,
  NLL/token 11.5577; lm_block BPB 1.3507 / top-1 0.3295 — identical to the published base.
- **Training data**: `corpus_v2/v2_16k/train.bin` ONLY (45,721,156 BPE-16k tokens from the 232
  `corpus_v2` train books). No v1/v2 book text, prompt, answer or template is used in training,
  episode mining, retrieval stores, or the copy vocabulary. Validation/retention uses
  `corpus_v2/v2_16k/val.bin` only.
- **Stats convention** (`stats_conventions.py` / `stats_conventions.md`): primary endpoint = top-1
  difference on frozen v1 vs the matched comparator. Report (1) paired book-cluster bootstrap 95%
  CI (resample the G=6 books with replacement, pooled accuracy difference, 4,000 resamples,
  seed 1234) and (2) exact two-sided McNemar p on discordant counts. Claim a top-1 gain only if
  the cluster CI excludes 0 in the improving direction AND the exact McNemar p < .05 after Holm
  within the pre-registered family; if they disagree the result is labelled MARGINAL / not
  cleared. Because G=6, always also report the task-level paired bootstrap CI, the exact cluster
  sign-flip permutation p (minimum attainable two-sided 0.03125), discordant counts (b, c), and
  per-book counts. MDE for v1: cloze_open 5.42 pp, cloze_mc 14.78 pp (base rates 4/144,
  104/144). NLL/token comparisons are paired mean differences with task and book-cluster
  bootstrap CIs and cluster sign-flip p (no McNemar for continuous endpoints).

## Shared optimisation setup (identical for all conditions)

- **Dose**: 9,120 steps × batch 16 × ctx 256 = **37,355,520 tokens = 10.0 % of the 373,555,200-token
  base budget** (T3 trigger ≥ 37M). `tokens/step = 4,096` identical for every condition; the same
  deterministic window stream (`windows.json`, seed 20261223) feeds every condition; model init,
  data order and torch/numpy/random seed 20261223 are identical.
- **Window stream**: 145,920 windows (9,120 steps × 16), each sampled inside a single train book
  (recomputed train-book boundaries, cached), uniform over books weighted by length. Any window
  containing a 16-token shingle that occurs in any frozen v1 or v2 book is rejected and redrawn
  (59 rejections); the final 16-token shingle overlap of the stream with all frozen books is 0
  (`leakage.json`: 0/145,920).
- **Optimisation**: full fine-tune of the 33,694,208-param backbone plus the condition's added
  parameters; AdamW (lr 3e-5, betas 0.9/0.95, weight_decay 0.1), linear warmup 100 steps from
  0.1×lr then cosine decay to 0.1×lr (3e-6) over the remaining steps, grad clip 1.0, bf16
  autocast on CUDA. lr 3e-5 is the retention-safe rate validated on this base (lr 1e-4 broke the
  +0.02 retention bound within 40 steps in the earlier pilot).
- **Replay + L2 anchor**: every step includes next-token CE on train-distribution windows (100 %
  of the batch for C0/C3; 12 of 16 windows = 75 % for the mixed-objective arms C1/C2, the other
  4 slots are episodes, so input tokens/step stay 4,096) and an L2-SP anchor
  `1e-3 · Σ_backbone (θ − θ0)²` toward the merged base `θ0` (added modules are not anchored).
- **Retention guard**: trainer-val NLL on `val.bin` with the exact trainer grid (ctx 256, 30
  batches × 192 starts = 5,760 windows / 1,474,560 tokens; base value recorded first). A
  condition is accepted iff `ΔNLL = val_nll(condition) − val_nll(base) ≤ +0.02` (evaluated with
  the condition's deployed eval mode: learned copy gate for C2, condition retrieval mode for
  C3). On failure the checkpoint is moved to `rejected/`, recorded `rolled_back`, and NOT
  evaluated on v1. All conditions are reported including rollbacks.

## Conditions (same base init, seed, data order, tokens/step, eval)

### C0 — matched baseline continued NTP (`c0_ntp`)
All 16 windows/step plain next-token CE from the merged base. No added parameters. This is the
matched comparator for every arm (same base, seed, data, budget, guard, anchor).

### C1 — data/objective shift, no new architecture (`c1_objective`)
Same weights/architecture as C0 (no added params). Per step: 12 NTP windows + 4 **episodes**
mined from train.bin only (`episodes.npz`, deterministic plan from seed; 36,480 episodes total,
18,280 in-context copy and 18,200 masked-span; 1 fallback). Episode construction:
- Body = the step's window 12+j (`windows[s][12+j]`, a train.bin window).
- Gold span = L ∈ {1,2,3} uniform contiguous tokens at a uniform body position p ≥ 8; span must
  not contain the sentinel.
- **Masked-span episode** (50 %): body 256 tokens; the L gold positions are each replaced by the
  blank sentinel token id **93 (`~`)**; loss only on the L gold tokens, each scored from the
  preceding input position (so for a multi-token span the later tokens are predicted after
  sentinel inputs). The sentinel was chosen to occur in train.bin (≈2.5k times per 30M tokens)
  and to appear in **zero** v1 prompt / candidate / answer token ids (test asserted).
- **In-context copy episode** (50 %): gold span chosen from a body window of 191 tokens; a
  64-token passage from a *different* train.bin location (≥ 1,024 tokens away, found via a 4M-
  position occupied-span hash table over train.bin) that contains the same L-token span is
  prepended as context, followed by one newline token (id 198) and the masked body
  (64 + 1 + 191 = 256 tokens). Loss only on the masked span tokens. No template strings are
  used anywhere — only raw train tokens, the sentinel, and the newline token.
- Loss: `CE_ntp(12 windows) + 0.5 · CE_episodes(≤ 12 masked tokens)`. `EPISODE_BETA = 0.5` is
  fixed for C1, C2 and their controls.
- **Control `c1_randomspan`** (content-specific control): identical inputs, episode positions,
  loss and β, but each episode target span is replaced by a random train-only span of the same
  length from a random train.bin location (deterministic per step/slot). Same extra loss term,
  content-specific target removed.

### C2 — pointer-copy decoder, trained in-loop (`c2_copy`)
Backbone as C0 plus a learned copy pathway: `PointerCopyHead` (66,561 params = 2·512·64
copy-attention projections + 2·512+1 gate, 0.20 % of the backbone). At every position t of a
sequence the output distribution is `p = (1−g_t)·p_vocab + g_t·p_copy` where
`p_copy(v) = Σ_{j ≤ t, x_j = v} a_{t,j}`, `a_t = softmax_j((h_t W_q)·(E_{x_j} W_k)/√64)` (causal-
inclusive copy attention over the prompt tokens being read; incl. any retrieved train-only
passage prepended to an episode) and `g_t = σ(w·[h_t ; Σ_j a_{t,j} E_{x_j}] + b)` with gate bias
initialised to −4.0 (g ≈ 0.018 at init, so the model starts inside the retention tolerance and
the copy path still receives gradient). Objective: same mixed batch as C1 (12 NTP windows + the same 4
episodes, β 0.5), with the mixture log-probability used for both terms (NTP: all positions;
episodes: masked positions only). All parameters trained in-loop.
- **Control `c2_shuffled`** (content-specific control): identical architecture, batches and loss,
  but episode targets are random train-only spans (same construction as `c1_randomspan`), i.e.
  shuffled/non-content copy targets.
- **Eval-time plug-ins** (same trained checkpoint, no retraining): `c2_copy@gateoff` (g ≡ 0, pure
  vocab softmax), `c2_copy@gate1` (g ≡ 1, pure copy distribution).
- **Copyable coverage (reported before claiming)**: fraction of frozen-v1 gold spans that appear
  in the prompt tokens (gold ids = encoded " answer" / candidate span as used by the scorer).
  Measured: cloze_open **0/144**, cloze_mc **0/144** (and 0/144 any candidate span), paraphrase
  **1/144** (0.7 %); lm_block next-token-in-window rate **99.78 %**. So the
  copy path cannot by construction supply any v1 cloze-family answer; the pre-registered
  mechanism-sensitive readout for C2 is lm_block BPB + gate statistics, and any cloze gain would
  have to be backbone drift shared with the controls.

### C3 — RETRO-lite (`c3_retro`)
Backbone as C0 plus `RetroStack` (578,562 added params, 1.7 %): learned neighbour embeddings
(2×48 positions + 2 slots) and two small gated cross-attention blocks (dim 128, 4 heads,
LayerNorm, q/k/v/o; 264,193 params each) inserted after decoder blocks 1 and 4 (0-based). Each
cross-attention output is scaled by `tanh(gate)` with gate initialised to 0, so at init the model
is functionally identical to the merged base (verified: max diff 0).
- **Train-only store** (`store`): 119,066 chunks of 48 tokens at stride 384 over train.bin
  (232 train books). Key = hashed TF-IDF unigram + 0.7·bigram vector (1024 dims, signed hashing
  trick, unigram idf from store document frequency, L2-normalised). Query = the same hash of each
  48-token chunk of the model input. 2 neighbours per chunk (48-token chunks → 6 chunks for a
  256-token window; 96 retrieved tokens per chunk).
- **Retrieval active in training AND eval** (never post-hoc). Training query chunks exclude
  store chunks from the same book within ±2,048 tokens of the query's own location. Eval queries
  are v1 prompts from unseen books, which are absent from the store by construction.
- **Retrieval modes (controls)**: `true` = top-2 by key similarity; `random` = 2 uniform random
  store chunks (deterministic seed); `wrongbook` = same query key but restricted to the 25 % of
  train books with the lowest max-similarity to the query (and the query's own book excluded
  during training); `none` = no retrieval (cross-attention skipped).
- **Training controls**: `c3_random`, `c3_wrongbook`, `c3_noretrieval` (same architecture and
  budget, different retrieval mode throughout training). **Eval-time plug-ins** on the trained
  `c3_retro` checkpoint: `c3_retro@random`, `c3_retro@wrongbook`, `c3_retro@none`.
- **Retrievable coverage (reported before claiming)**: fraction of frozen-v1 gold spans present
  in the 2 retrieved neighbours under `true` (and `random`/`wrongbook`), computed in every C3
  eval (`coverage.retrieved_copy_coverage`).

## Frozen-suite v1 evaluation

Families: `cloze_open` (144), `cloze_mc` (144), `paraphrase` (144, variants A/B), `lm_block`
(12 × 1024-token blocks in 48 × 256-token windows, BPB at published protocol semantics). All
conditions (base, 9 training conditions, 5 plug-in evals) are scored by the same fp32 scorer
(`FrozenScorer`, base rows anchored to the published base). Per condition/family: top-1 (span-
exact; first-token for open/paraphrase), Wilson CI, mean NLL/token, per-book counts, answer-
length split (1 vs 2–3), MDE. Paired vs `c0_ntp` for all conditions and all families (top-1:
book-cluster + task bootstrap CI, exact McNemar, cluster sign-flip p, per-book; NLL: paired mean
diff with task/cluster CI and sign-flip p; lm_block: BPB diff). Paraphrase (0/144 base) is
reported as secondary; any material MC regression is reported explicitly.

## Pre-registered hypotheses, predictions and falsification

- **C1**: the masked-span / in-context-copy objective should mainly change calibration (NLL) on
  spans; a top-1 gain on cloze_open requires the sentinel/in-context structure to transfer to
  raw-prose natural cloze, which no earlier readout mechanism achieved. **Prediction**: NLL
  shifts (if any) are matched by `c1_randomspan`; P(C1 clears the full bar) low. Falsified as a
  semantic pathway if `c1_objective` does not beat `c1_randomspan` on content-specific NLL/top-1.
- **C2**: since copyable coverage on v1 cloze families is 0/144, the copy mixture cannot create
  the gold answer; any C2 cloze gain would have to come from backbone drift. **Prediction**: C2
  cloze ≈ C0 (top-1); the gate should learn to copy where copying is possible (lm_block, 99.78 %
  copyable): predict `c2_copy` lm_block BPB ≤ C0 and gate mean higher on lm_block than on
  cloze_open at the last prompt position. Falsified as a copy pathway if `c2_copy` does not
  differ from `c2_shuffled`/`gateoff` on lm_block BPB or if the learned gate is ~0 everywhere.
- **C3**: lexical chunk retrieval can only add content when a retrieved neighbour shares
  vocabulary/entities with the query; for v1 cloze the gold word is by construction rare in the
  prompt, so retrieval coverage of the gold span is expected to be low (reported). **Prediction**:
  lm_block BPB improvement (if any) is the most likely C3 effect; cloze_open top-1 gain unlikely;
  any gain must vanish under `random`/`wrongbook`/`none` retrieval. Falsified as a retrieval
  pathway if `c3_retro` does not beat `c3_random`, `c3_wrongbook` and `c3_noretrieval` (and its
  own eval-time plug-ins) on the same family.

## Pre-registered success bars (frozen v1; per arm vs matched `c0_ntp`)

Pre-registered families (Holm within each family):
- **Primary family (m=3)**: `c1_objective`, `c2_copy`, `c3_retro` vs `c0_ntp` on `cloze_open`
  top-1 (span-exact), exact two-sided McNemar p Holm-adjusted.
- **Content-specific family (m=5)**: `c1_objective` vs `c1_randomspan`, `c2_copy` vs `c2_shuffled`,
  `c3_retro` vs `c3_random`, `c3_retro` vs `c3_wrongbook`, `c3_retro` vs `c3_noretrieval` on
  `cloze_open` top-1, McNemar p Holm-adjusted. Plug-in comparisons (trained mode vs plug-in
  mode on the same checkpoint) are pre-registered diagnostics on `cloze_open` NLL.

An arm **clears the bar** only if ALL hold on frozen v1:
(a) top-1 vs `c0_ntp` (cloze_open): paired book-cluster 95 % CI lower bound > 0 AND exact
    McNemar p < .05 after Holm over the primary family (disagreement → MARGINAL, not cleared);
(b) NLL gain: paired mean NLL/token difference vs `c0_ntp` (cloze_open) has cluster-bootstrap CI
    upper bound < 0 AND task-bootstrap CI upper bound < 0;
(c) content-specific: vs the arm's **primary control** (`c1_randomspan` / `c2_shuffled` /
    `c3_random`): top-1 cluster CI lower bound > 0 AND NLL cluster CI upper bound < 0; and vs
    **every** listed control: NLL cluster CI upper bound < 0; and (C3 only) the arm's trained
    mode beats all of its eval-time plug-in modes on cloze_open NLL (cluster CI upper < 0);
(d) retention: guard accepted (`Δval NLL ≤ +0.02`).
`cloze_mc`, `paraphrase`, `lm_block` are reported as secondary; any material MC regression is
reported explicitly. If no arm clears, the result is an honest negative: no v2 evaluation, no
tuning on v1. If an arm clears, the next step (later active session) is the untuned v2
replication with and without the flagged pg1122 book.

## Leakage / hygiene guards

- corpus_v2 train/val/stream book ids are disjoint from v1 (`24,82,121,144,62,165`) and v2
  (`77,222,269,166,95,326,130,168,365,1122,383,790`) ids (`book_id_overlap_corpus_vs_v1_v2 = []`).
- 16-token shingle hash overlap of the full 145,920-window stream against the concatenated v1+v2
  frozen book token streams: 0 (`leakage.json`).
- Episodes: gold spans come from train.bin windows; context passages come from a different
  train.bin location ≥ 1,024 tokens away; no v1/v2 text, prompts, or templates.
- Sentinel id 93 occurs in no v1 prompt/candidate/answer token id; v1 templates ("Question:",
  "Passage:", "Answer:", the "____" blank) are never used in training data.
- Retrieval store: train.bin only; training queries exclude the same book within ±2,048 tokens
  of their own location; eval queries are unseen v1 books not present in the store.
- No student self-generation, no teacher models, no external text. No cortex/LoRA artifact used
  by earlier cards is modified. No v2 task file or target is read in this card.
- Frozen v1 sha is verified before and after every eval and in `summarize`.

## Local verification (before rental)

- Unit/CPU tests: `tests/test_pathways_16k.py`.
- 2-step local GPU smoke for all 9 conditions (batch 2, RTX 3050 4 GB; peak VRAM ≈ 1.0–1.2 GB,
  ≤ 10 s each; losses finite; `smoke_<cond>.json`).
- Tiny-scale loss-decrease sanity for all 9 conditions (tiny random-init model d 64, 2 layers,
  ctx 64, 40 steps lr 1e-3; `sanity.json`, all decreased).
- Merged-base frozen-v1 reproduction (above) and base retention (`base_val.json`).

## Rental session plan (one-shot, resumable)

`dist/pathways_16k.tgz` + `PATHWAYS_RUNBOOK.md`: upload, unpack, `bash rental_pathways_run.sh`
(build store → verify base → base guard → 9 × (train --resume → guard → eval) → 5 plug-in evals
→ summarize). Local RTX 3050 measurements: steady-state train step ≈ 0.2–0.5 s per 4,096 tokens
(8–20k tok/s, batch 16, bf16), frozen-v1 eval ≈ 25 s per condition, guard (5,760 windows) ≈ 96 s.
On a 24 GB RTX 4090 expect ≈ 3–6 min per 37.36M-token condition (retrieval/copy overhead is
small in the local smoke; budget 1.5× worst case), guards ≈ 10–20 s, evals ≈ 15–30 s each:
total ≈ 60–90 min. Cost ≈ US$0.5–1.5 at $0.5–0.9/h; suggested hard cap 2.5 h ≈ $2.
Download: `pathways_16k_results.json`, `pathways_16k_results.md`, `runs/pathways_16k/evals/`,
`runs/pathways_16k/guards/`, `runs/pathways_16k/*/train.json`, `train_log.jsonl`; optional
checkpoints `runs/pathways_16k/<cond>/ckpt.pt` (≈135 MB each, gitignored).

## Known limitations

- Single seed; one dose (37.36M tokens); MDE at n=144 is large (5.42 pp open, 14.78 pp MC).
- The retrieval index is lexical (hashed unigram+bigram TF-IDF), not a learned/semantic encoder;
  RETRO-lite cross-attends raw neighbour token embeddings, not a separate frozen encoder.
- The copy attention is a single-head bilinear pointer over prompt tokens (no span-pointer);
  copyable coverage on frozen-v1 cloze families is 0 % by protocol, so C2 is primarily a
  mechanism check on lm_block plus an honest cloze test.
- Episodes are synthetic (masked spans over raw train text), not natural cloze questions; the
  sentinel token is unseen in pretraining, so early episode CE is high.
- Retention guard measures trainer-val NLL only (plus frozen-v1 families as behavioural checks).

## Reproduce

```
python3.13 pathways_16k.py windows          # 9,120 x 16 deterministic train-only windows
python3.13 pathways_16k.py leakage          # 16-token shingle check vs frozen v1/v2 books
python3.13 pathways_16k.py episodes         # deterministic episode plan (train.bin only)
python3.13 pathways_16k.py store            # train-only RETRO chunk store
python3.13 pathways_16k.py merge-base       # best.pt + sleep_lora.pt -> merged_base.pt
python3.13 pathways_16k.py eval --condition base --require-base
python3.13 pathways_16k.py guard --condition base
python3.13 pathways_16k.py train --condition c0_ntp --resume       # ... all 9 conditions
python3.13 pathways_16k.py guard --condition c0_ntp                # ... all 9 conditions
python3.13 pathways_16k.py eval --condition c0_ntp                 # ... all 9 conditions
python3.13 pathways_16k.py eval --condition c2_copy --plug gateoff  # ... 5 plug-in evals
python3.13 pathways_16k.py summarize
python3.13 -m unittest tests.test_pathways_16k -v
```
