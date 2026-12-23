# 8k from-scratch plastic-pathway pretraining pilot — pre-registered protocol (card `t_b68d52d0`)

Status: **pre-registered before any arm was trained or evaluated.** At the time of writing,
the 8k development ruler was built and frozen (tasks sha256
`013f9f75d411f01fb5218759ef5675bc351937d7bbd8359751aa841fc98c408c`, 696 tasks, meta
`general_semantics_8k_dev_tasks.meta.json`), the deterministic training assets were prepared
(see "Training data"), and only unit tests / a tiny-model sanity check (d=64, 2 layers) and
2-step smoke tests have run. No arm has been trained for the budget or evaluated on the
development ruler, so no arm-selection or tuning on the ruler has occurred. Nothing here is
edited after seeing arm results.

## Question

The 16k warm-start pathways pilot (`t_d4b2ea2b`) was null for all three arms: paths bolted
onto frozen weights never learned to be used (the C2 copy gate stayed closed at ~0.78 %, the
C3 retrieval gates stayed inert). This pilot tests the architecture bet differently: **pretrain
the 8k backbone and an explicit plastic fast-weight pathway jointly from random init**, on the
same data / window stream / seed / token budget, against a matched plain baseline and a generic
fast-weight ablation. A single-seed pilot with an honest negative accepted.

## Model and arms (from scratch; 8k tokenizer; ctx 256; vocab 8192)

Backbone for every arm is the existing 8k cortex architecture exactly
(`train_cortex.CortexLM`: pre-LN, learned absolute positions, LayerNorm, GELU MLP, causal SDPA,
tied embeddings, GPT-style init 0.02 and residual-projection re-init 0.02/sqrt(2L),
`d_model` 384, 6 layers, 6 heads, `d_ff` 1536, ctx 256, vocab 8192). No existing checkpoint is
loaded; the model is constructed from random init after `seed_all(20261224)`. The backbone init
stream is identical to `CortexLM(cfg)` for p0/p1/p2 (plastic layers are registered after the
backbone init; asserted in `tests/test_plastic_8k.py`).

| arm | description | params | added |
|---|---|---|---|
| **p0** | plain 8k cortex baseline (existing `rental_8k` config: d_ff 1536) | 13,870,848 | 0 |
| **p0b** | parameter-matched plain baseline (d_ff 1704; +0.094 % vs p1/p2) | 14,644,992 | 0 |
| **p1** | excitatory glutamatergic plastic pathway (below) | 14,658,832 | 787,984 (5.68 %) |
| **p2** | generic fast-weight ablation (below) | 14,658,832 | 787,984 |

p0b is included because p1/p2 add 787,984 parameters; it rules out a parameter-count
explanation within ±0.1 %.

### P1 — excitatory glutamatergic plastic pathway (`kind = "bio"`)

Two plastic side-path layers inserted **after backbone blocks 1 and 4 (0-based)** — the same
placement used by the earlier RETRO-lite pilot. Each layer is a 4-head fast-weight associative
memory with `d_k = d_v = 64` (read dim 4·64 = 256 → 384 via `w_o`); 393,992 params per layer:
`ln` (768), `w_q/w_k/w_v` (3 × 98,304), `w_o` (98,304), `gate_a/gate_b` (8). All plastic math
runs in float32 (autocast disabled inside the layer); `w_o` init std 0.02/√(2·6) so the path is
silent at init and the state starts at exactly zero. Per head h, for input h_t = LayerNorm(x_t):

- `q_t = L2norm(W_q h_t)` (signed), `kpre = W_k h_t`, `v_t = softplus(W_v h_t)` (excitatory,
  non-negative).
- **Sparse k-WTA keys (pattern separation):** `k̃ = softplus(kpre)`, keep only the top
  **κ = 32 of 64** components per head (others zero), then L2-normalise → non-negative sparse
  key `k_t` (L1 mass `s_t = Σ k_t ∈ [1, √32]`).
- **NMDA-style coincidence write gate:** `c_t = q_t · k_t ∈ [-1, 1]`,
  **η_t = σ(a_h · c_t + b_h)** with `a_h` initialised 1.0, `b_h` initialised −1.0, both
  learnable (η ≈ 0.27 at init, non-zero gradient). Optional plug-in gates below.
- **Dual timescales + LTD/forgetting by decay:**
  - fast synaptic trace: `S^f_t = λ_f S^f_{t-1} + η_t v_t k_t^T`, `n^f_t = λ_f n^f_{t-1} + η_t s_t`,
    λ_f = 0.9;
  - CaMKII-like slowly decaying tag: `tag_t = λ_tag tag_{t-1} + η_t`, λ_tag = 0.995;
  - slow consolidation trace: `S^s_t = λ_s S^s_{t-1} + η^s_t v_t k_t^T`,
    `n^s_t = λ_s n^s_{t-1} + η^s_t s_t`, with `η^s_t = η_t · tag_t/(tag_t+1)` (bounded
    coincidence × tag consolidation, η^s ≤ η), λ_s = 0.99.
- **Excitatory weights + synaptic scaling / E-I balance:** all writes are outer products of
  non-negative `v_t` and `k_t`, so every entry of `S^f, S^s` is non-negative (verified in
  tests); reads are divisively normalised per head by the slowly-decaying write-mass trace:
  `y^f_t = S^f_t q_t / (n^f_t + 1e-5)`, `y^s_t = S^s_t q_t / (n^s_t + 1e-5)` (inhibitory
  interneuron-like divisive normalisation, bounds read magnitude to the v scale).
- **Readout and residual:** `y_t = 0.5 · (y^f_t + y^s_t)` per head →
  `x ← x + W_o(y)` (residual add after the block; same residual convention as attention/MLP).
- **Streaming state:** per layer state `(S^f, n^f, S^s, n^s, tag)` is carried across contiguous
  256-token chunks. Training: state reset to zero at the start of each NTP window and each
  1024-token episode; within an episode the state is carried across all 4 chunks **with
  gradients** (BPTT over the full 1024 tokens; no intra-episode detach), detached only between
  separate windows/episodes. Evaluation: state carried across all chunks of a sequence.
- **Logging from step 0:** per-log-interval means of gate η (mean/std), slow gate η^s, tag,
  `‖S^f‖_F`, `‖S^s‖_F`, `n^f`, `n^s`, key mass, v mean, readout RMS, plus learned `a_h, b_h`.

### P2 — generic fast-weight mechanism ablation (`kind = "generic"`)

**Identical** placement (after blocks 1 and 4), head count (4), `d_k = d_v = 64`, projections
`w_q/w_k/w_v/w_o` and LayerNorm (exactly the same parameter count / shapes; 787,984 added
params), same masking/loss/data/budget. It removes the biological details and keeps only a
generic fast-weight associative memory (plain linear-attention Hebbian):

- `q_t = L2norm(W_q h_t)`, `k_t = L2norm(W_k h_t)` (dense, signed — no k-WTA, no non-negativity),
  `v_t = W_v h_t` (signed linear — no softplus);
- single timescale `S_t = λ_h S_{t-1} + β_h v_t k_t^T` with a learnable per-head decay
  `λ_h = σ(λ_logit_h)` (init 0.95) and learnable per-head write strength
  `β_h = σ(step_logit_h)` (init 0.5); count normaliser `n_t = λ_h n_{t-1} + 1` (the write
  strength scales the memory/read, not the count);
- no NMDA gate (write is unconditional β_h), no dual timescale, no tag, no sparsity, no
  excitatory constraint, no divisive per-neuron normaliser beyond the count normaliser
  `y_t = S_t q_t / (n_t + 1e-5)`;
- the two extra per-head scalars (`lam_logit`, `step_logit`) match P1's two per-head gate
  scalars, so the parameter budget is exactly identical.

This isolates *whether the biological details matter* beyond any fast weights. Honest outcomes
P2 > P1, P1 = P2 > P0, P1 = P0, or P0 best are all accepted and reported.

### Eval-time plug-in controls (same trained checkpoint, no retraining)

- **p1@gateoff**: coincidence gate η ≡ 0 (no writes; state stays zero ⇒ pure backbone).
- **p1@gate1**: coincidence gate η ≡ 1 (writes always on; tag/slow trace as learned).
- **p1@stateoff**: streaming state reset to zero at every 256-token chunk boundary (the model
  cannot use information beyond the current chunk, like p0).
- **p1@randomwrite**: learned gates, but the value vectors `v` are permuted within each chunk
  (deterministic seed 777 + chunk index) — writes carry non-content values.
- **p2@stateoff**, **p2@randomwrite**: the same two controls for the ablation.

## Training data, mixture and optimisation (identical for p0, p0b, p1, p2)

- **Data**: `corpus_v2/v2_8k/train.bin` ONLY (49,219,644 bpe-8k tokens of the 232 corpus_v2
  train books; 16-token shingle audit against all 29 dev books in `runs/gs8k_dev/leakage.json`,
  0 hits). No book text, prompt, answer, template, or frozen v1/v2 task is used in training,
  episode mining or model selection. `corpus_v2/v2_8k/val.bin` is used only for the reported
  trainer-val NLL (no rollback / early stopping; see below).
- **Dose**: 68,359 steps × 4,096 tokens/step = **279,998,464 tokens = 280.0M** (≈ 20.2
  tokens/param for p0; 19.1 for p0b/p1/p2). Same deterministic `windows.json` stream
  (seed 20261224) for every arm; same episode plan; same init seed 20261224.
- **Per-step mixture** (`tokens/step = 4096`):
  - **8 NTP windows** (8 × 256 tokens) sampled inside single train books (length-weighted),
    each rejecting any 16-token shingle appearing in the 29 dev books; loss = mean next-token
    CE over all 2,048 targets;
  - **2 recall-heavy episodes**, each a contiguous **1,024-token** train.bin stream processed
    as 4 sequential 256-token chunks with carried plastic state; loss only on a masked gold
    span (L ∈ {1,2,3} tokens, replaced by the train-only blank sentinel id 93 `~`) in the final
    chunk, each gold token scored from the preceding input position. Episode types:
    - **slot 0 — long-range masked recall (300–1000 tokens)**: gold span at query position
      q ∈ [770, 1024−L] in the final chunk that also occurs (identical token span) earlier in
      the stream in the last 300–1000 tokens; masks only the query occurrence. Solvable only
      by carrying the earlier occurrence in memory (outside the 256-token context).
    - **slot 1 — short-range masked recall (8–186 tokens)**: same construction, earlier
      occurrence 8–186 tokens before q and inside the final 256-token chunk (attention-
      reachable). Natural in-context copy / masked-span pressure.
  - Episodes use **train.bin tokens only** (no template strings, no synthetic facts, no v1/v2
    book text). Deterministic plan `episodes.npz` (136,718 episodes, seed 20261224; fallback
    count recorded). 50 % of forward tokens are episodes (2,048 / 4,096): recall pressure is
    substantial, not 4/16 windows.
- **Loss**: `CE_ntp + 1.0 · CE_episodes` (mean over the ≤ 6 scored gold tokens per step),
  `EP_BETA = 1.0`.
- **Optimisation**: AdamW, lr 5e-4 (linear warmup 500 steps from lr/500 → 5e-4, cosine decay
  to 5e-5 over the rest), betas (0.9, 0.95), weight_decay 0.1, grad clip 1.0, bf16 autocast
  on CUDA. Same for all arms. From scratch: no pretrained init, no weight anchor, no replay
  of old weights.
- **Checkpoints & selection**: resume checkpoint every 1,000 steps; trainer-val NLL logged on
  a fixed grid (30 batches × 32 windows = 960 windows of 256 tokens, `val.bin`) every 2,000
  steps. **All arms are evaluated at the final step checkpoint** (no early stopping / no
  checkpoint selection), so the comparison is of fixed-budget training runs.

## 8k development ruler (frozen before any arm evaluation; eval-only)

The frozen 16k suites v1/v2 cannot score 8k-BPE models, so a **development ruler** was built
by `build_gs_8k_dev.py` (schema `general_semantics_8k_dev_v1`, `build_gs_8k_dev.py --check`
verifies it). It is explicitly **not** the frozen 16k suite v1 and is not used for training.

- **Books**: the 29 held-out `corpus_v2` books of the v2_8k split — the 13 `val_ids`
  (pg3253, 45, 61262, 708, 36, 1259, 78103, 78120, 223, 393, 10007, 23, 78118) and the 16
  `stream_ids` (pg145, 2147, 78075, 2465, 78091, 3296, 78047, 78053, 78032, 1257, 1661, 1023,
  78025, 16328, 5122, 59892). Asserted disjoint from the 232 train books, from the frozen v1
  books and from the frozen v2 books. Tokenized per book with `corpus_v2/bpe_8k.json`; exact
  token-boundary / round-trip / prompt+answer merge checks on every item.
- **Families (696 tasks, 24 tasks/book + 1 block/book; all with stored token ids)**:
  - `cloze_open` (174 = 6/book): lowercase content-word continuation, 1–3 token span-exact,
    prompt ≤ 180 tokens, gold absent from prompt, ≥ 2 multi-token spans/book; 100 one-, 54
    two-, 20 three-token gold spans (74 multi-token).
  - `cloze_mc` (174): the same items as 4-way choice; three same-token-length distractors from
    balanced strata — same left-word frame (161; 13 frequency-matched-alt when a book lacks
    frames), frequency-matched (174), entity-name swap (119; 55 rare-word when a book has no
    capitalised names) — all boundary-exact, distinct, absent from the prompt.
  - `recall_far` (**232 = 8/book, PRIMARY family**): natural book stream ending right before
    query position q; gold = a content-word span (1–3 tokens, lowercase in STOP excluded,
    word-boundary-exact) that occurs identically 300–1000 tokens earlier in the same stream;
    stream length ≤ 1024 tokens, scored span-exact top-1 (teacher-forced) with chunked
    streaming state carry (p1/p2) vs last-256 context (p0). Outside the 256-token context by
    construction — the mechanism-sensitive family for a recurrent plastic state.
  - `recall_near` (87 = 3/book, diagnostic control): same construction with distance 120–220
    tokens, inside the 256-token window, so p0 can attend to the fact; checks that the plastic
    pathway does not harm ordinary in-context use.
  - `lm_block` (29 blocks = 1/book): one contiguous mid-book block of 8,193 tokens per book
    (32 × 256 chunks, 8,192 targets), scored streaming with chunked state carry; metric BPB
    with bytes/token 3.705; also top-1 NLL token accuracy.
- **MDE** (approx. `2.8·sqrt(2p(1−p)/n)·100` pp): `cloze_open`/`cloze_mc` n=174 → 5.12 pp at
  p=.03, 9.01 at p=.10, 15.01 at p=.50; `recall_far` n=232 → 4.43 / 7.80 / 13.00; `recall_near`
  n=87 → 7.24 / 12.87 / 21.2. Observed-p0 MDEs are reported in the results. The ruler is
  labelled a **development ruler**: effects below ~5–8 pp on the cloze families or ~4–13 pp on
  `recall_far` are underpowered, and paired McNemar power depends on discordant counts (which
  are reported).
- **Hygiene**: the 29 dev books are never sampled into training windows/episodes; the 16-token
  shingle audit (`runs/gs8k_dev/leakage.json`) checks every NTP window and every episode stream
  against the dev-book shingle set (must be 0 hits) and verifies all offsets stay inside
  recomputed train-book boundaries. Frozen 16k v1/v2 task files and books are never read,
  written, or modified; the v2 task file is never opened. Suite v2 stays blind/untouched.

## Statistics convention (all endpoints)

Per `stats_conventions.py`: paired comparison of arm a vs comparator b on the same tasks, report
(1) paired **book-cluster bootstrap** 95 % CI (29 books, resample books with G=29, pooled
accuracy difference in pp, 4,000 resamples, seed 1234), (2) **task-level paired bootstrap** CI,
(3) exact two-sided **McNemar** p on discordant counts (b, c), (4) per-book counts, (5) MDE at
the observed p0 rate. Continuous endpoints (NLL/token, BPB per block) use paired mean
differences with task and book-cluster bootstrap CIs. With G=29 the cluster bootstrap is
usable; the exact cluster sign-flip p is not enumerated (>14 clusters) and is omitted.

### Primary bar (pre-registered)

- **Primary endpoint**: `recall_far` span-exact top-1.
- **Primary comparison family** (Holm m = 4): `p1−p0`, `p1−p2`, `p2−p0`, `p0b−p0`.
- **P1 clears the primary bar** iff on `recall_far` top-1: (a) `p1 vs p0` shows a positive
  difference whose book-cluster CI excludes 0 **and** whose task-level CI excludes 0 **and**
  Holm-adjusted exact McNemar p < .05, **and** (b) the same holds for `p1 vs p2`. Supporting:
  `recall_far` NLL/token difference vs both p0 and p2 with cluster CI upper bound < 0.
- **No harm** (required with the gain): on each of `cloze_open`, `cloze_mc`, `recall_near`
  top-1, P1 vs P0 must NOT have a book-cluster CI entirely below 0 with Holm-adjusted (m=3 per
  family) McNemar p < .05; on `lm_block` BPB, the block-bootstrap CI lower bound of
  `BPB(p1) − BPB(p0)` must not be > 0 (i.e. no significant BPB regression). The same harm
  checks are reported for p2 and p0b.
- **P2 (ablation)** is reported with the same tests vs p0 and vs p1; the verdict distinguishes
  "biological details matter" (p1 > p2) from "any fast weights work" (p2 ≈ p1 > p0).
- **Mechanism diagnostics** (reported, not gating): p1 learned vs p1@gateoff / @gate1 /
  @stateoff / @randomwrite on `recall_far` top-1 and NLL and `lm_block` BPB; same for p2.
- **Falsification / honest negative**: if P1 does not clear `recall_far` vs both p0 and p2, or
  harms another family, the pilot is reported as NULL / HARM and no further scale-up is
  justified by this card. P1 must also be shown to rely on the plastic state (learned >
  stateoff / gateoff) for a mechanistic claim.
- **Single seed**: pilot seed **20261224** only (budget-limited). Any positive is labelled
  `PILOT_POSITIVE_PENDING_REPLICATION`; a claim requires replication at seed 20261225 with the
  frozen ruler and code in a follow-up, and scale-up to the 16k tier can only be considered
  after that (frozen 16k v1 remains the later confirmation ruler; suite v2 stays blind).

## Rental plan (do not run locally for the full budget)

- One-shot `rental_plastic_run.sh` on a rented ≥ 24 GB GPU (RTX 4090 class): 4 training runs
  (280M tokens each) + val + 4 arm evals + 6 plug-in evals + summarize. Local steady-state
  step times on the 4 GB RTX 3050 (Windows) are ~0.11 s (p0/p0b), ~0.38 s (p1), ~0.34 s (p2)
  per 4,096-token step, dominated by Python/kernel-launch overhead in the plastic layers;
  on a Linux RTX 4090 expect roughly 20–30 min (p0/p0b), 45–70 min (p1/p2) per arm plus
  ~10–15 min for evals + summarize → **≈ 2–3.5 h total**. The run is fully resumable
  (checkpoint every 1,000 steps; completed arms/evals skipped on re-run).
- Cost: ≈ US$1.5–3 at US$0.50–0.90/h; **suggested hard cap 3.5 h ≈ US$3** (stop the instance
  at the cap and resume later — nothing is lost beyond the wall time already paid for).
- Local work only: build, unit tests, tiny loss-decrease/gradient-flow sanity, 2-step GPU
  smoke (≤ 3 min per arm on the 4 GB RTX 3050, no full-budget training locally), bundle
  `dist/plastic_8k.tgz`.
