# 2L p1 fast rerun — boosted-LR gate group, query-memory cos/L2 gate features, in-batch negatives (protocol addendum, card `t_a1582744`)

Parent protocols: `plastic_8k_2l_protocol.md` (card `t_247094ac`, 2-layer minimal-cortex 8k
pilot) and `plastic_8k_protocol.md` (card `t_b68d52d0`, frozen 8k development ruler v1,
statistics convention). This addendum only covers the **gate-selectivity rerun** on the
unchanged `2l-p1` fill/bio arm. **All constants, losses, arms and success criteria below were
fixed in `plastic_8k_2l_gate.py` / `configs/plastic_8k_2l_gate.json` before any training run
of the new arms.** Nothing was tuned on the 8k development ruler.

## Why (observed parent fast run)

The parent `2l-p1` fast run (300 x 4,096 = 1,228,800 tokens, seed 20261224) has gates that are
nearly input-insensitive: post-hoc (`posthoc_gate_selectivity_2l.py`,
`gate_selectivity_2l_fast_2l-p1.json`) `gate_a ≈ 0.99`, `gate_b ≈ -1.9`, η ≈ 0.16–0.37 per
head, and Δ(true − wrong_book) ≤ 0.0007 per head with 29-book cluster CIs including 0, because
the gate only consumes the current-token cosine `q_t·k_t` and gets no negative / selective
training signal. This card asks whether a 300-step rerun can make the gate content-selective.
Results here are **mechanism-only**: accuracy on the frozen ruler is expected at floor at 300
steps and is reported directionally, labelled `FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE`.

## Pre-registered changes (combined on the `2l-p1` arm only)

### 1. Gate parameter group — boosted LR, zero warmup, wd 0

- ONLY the gate parameters (`gate_w` (H,3) and `gate_b` (H,) of every gate-feature layer;
  `is_gate_param(name)` matches `*.gate_w` / `*.gate_b`) are in a second AdamW group with
  `lr = mult · base_lr_schedule(step)` where `base_lr_schedule(s) = lr_at_step_2l(s, steps, 0)`
  (cosine 5e-4 → 5e-5, **warmup 0**), **weight_decay 0.0**; `mult = 5` (`p1_gate5x`,
  `p1_gate5x_noneg`) or `mult = 10` (`p1_gate10x`).
- Everything else keeps parent optimisation: lr 5e-4 → 5e-5 cosine after linear warmup 30,
  wd 0.1, betas (0.9, 0.95), **global grad clip 1.0** over all model parameters.
- Logged **every 50 steps** (and step 1 / last), to `train_log.jsonl` and `train.json`
  history: per-layer / per-head gate mean and std (`gate_mean_h*`, `gate_std_h*`),
  `gate_w` / `gate_b` per layer, gate-logit mean/std, η on **positive** vs **wrong-book** vs
  **shuffled** context query positions, feature means [cos_qm, l2_qm, cos_qk] on each
  condition, `gate_bce`, `nce`, loss / CE_ntp / CE_ep, elapsed s, tokens/s, grad norm, and a
  saturation flag (per-head mean η ≤ 0.02 = closed, ≥ 0.98 = saturated, on query positions).

### 2. Explicit query-memory coincidence gate features

New `GateFeatureLayer(p8.FastWeightLayer)` `plastic_8k_2l_gate.py` — identical bio math and
**identical init stream** to the parent layer (same parameter construction order and RNG draws
for `ln/w_q/w_k/w_v/w_o`; asserted in tests: all shared weights bitwise equal to `2l-p1` at
seed 20261224, and forward logits/state identical at init). The scalar gate
`σ(gate_a·(q_t·k_t) + gate_b)` is replaced by a tiny per-head linear gate layer on three
features:

- **Key-side memory** (per plastic layer, per head; state carried across chunks on GPU, no
  host syncs in the inner loop):
  `Kmem_t = λ_K · Kmem_{t-1} + η0_t · k_t k_tᵀ`, `λ_K = 0.99` fixed, memory initialised to 0.
  **Causal strict-previous retrieval**: `r_t = Kmem_{t-1} q_t`, `k_mem_t = normalize(r_t)` so
  the current token's write never feeds its own gate. **Write weight η0 is fixed**,
  `η0_t = σ(1.0·cos(q_t,k_t) − 1.0)` (the parent gate formula at its init constants, not
  learned): using the learned gate inside its own recurrence would make the within-chunk
  recurrence nonlinear and non-parallel, breaking exact chunkwise streaming. η0 adds no
  parameters. Chunk-parallel closed form: `r_t = λ_K^t Kmem_0 q_t + Σ_{s<t} λ_K^{t-1-s} η0_s
  (q_t·k_s) k_s` (one dense (T,T)@(T,dk) matmul per head); end state
  `Kmem_end = λ_K^T Kmem_0 + Σ_s η0_s λ_K^{T-1-s} k_s k_sᵀ`. Streaming is **exact**: layer
  outputs and all states for two chunks == one chunk to 1e-5 float32, and match a sequential
  per-token reference (tests).
- **Gate features** per head and token:
  `[cos_sim(q_t, k_mem_t), L2(q_t, k_mem_t), cos_sim(q_t, k_t)]` (unit-normalised q, k;
  `k_mem = 0` at t=0 gives cos 0, L2 = 1). Note: for unit-normalised vectors
  L2² = 2 − 2·cos, so `cos_qm` and `l2_qm` are monotone-correlated; **both are kept as asked**
  and their per-condition means are logged / reported. Gate logits and η:
  `logit_t = Σ_j gate_w[h,j]·feat_t[j] + gate_b[h]`, `η = σ(logit)`.
- **Initialisation** `gate_w = [0, 0, 1]`, `gate_b = −1` reproduces the old gate exactly at
  init (η ≈ 0.27–0.29; forward output identical to `2l-p1` at init).
- **Added params**: H·3 + H = 16 per plastic layer (32 total for 2 layers) → 7,574,816
  params (+16 over `2l-p1`). **Added FLOPs/token**: dense key-memory read 2·T·dk + end-state
  2·dk·dk + gate layer 6 per head per layer = +327,728 FLOPs/token = **+2.0 %** over 2l-p1's
  16.25M (see `plastic_8k_2l_gate.py layout` / config mirror). Extra streaming state:
  `kmem` (B,H,64,64) float32 per plastic layer (128 KB per stream at B=1). Step time / peak
  VRAM measured in `runs/plastic_8k_2l_gate/smoke/smoke_*.json`.
- Eval-time plugs keep working: `gateoff` (η := 0, no writes), `gate1` (η := 1),
  `stateoff` (all streaming state incl. `kmem` reset at each 256-token chunk boundary),
  `randomwrite` (v permuted within chunk).

### 3. In-batch wrong-book / shuffled negatives + auxiliary supervision

Train-only negatives built **only** from the frozen parent train episode plan
(`runs/gs8k_dev/episodes.npz` on `corpus_v2/v2_8k/train.bin`); never dev books, never v1/v2
books/tasks/templates:

- `wrong_book`: the 1024-token **raw (unmasked)** stream of a different-book train episode. In
  batch first: the other episode slot of the same step when its book differs (591/600 fast
  prefix steps), otherwise (9/600) the first different-book episode scanning forward in the
  frozen plan (≤ 64 steps, both slots). Deterministic; `plastic_8k_2l_gate.py leakage` audits
  0 dev shingles and 0 boundary violations for fast and full prefixes.
- `shuffled`: the same episode's token multiset permuted (`np.random.SeedSequence
  [20261224, step, slot]`).
- A single 4-stream negative batch `[wb0, wb1, sh0, sh1]` runs through the same streaming
  model with a fresh state (4 chunks).
- **Gate BCE** at recall query positions (the episode's scored positions `q−1 … q+L−2`, all in
  the final 256-token chunk; index-aligned in the negative streams): positive context
  target 1 (`p1_gate5x`, `p1_gate10x`), wrong-book and shuffled targets 0, averaged over
  layers × heads × positions × conditions; **λ_bce = 1.0** (fixed).
- **InfoNCE** on the memory readout: for each positive query position the tied-head logit of
  the episode's gold token is read from the true-context readout `h` (s_pos), the wrong-book
  readout at the same index (s_wb) and the shuffled readout (s_sh);
  `L = −log softmax([s_pos, s_wb, s_sh] / τ)[0]` with **τ = 1.0** fixed, averaged over query
  positions; **λ_nce = 0.5** (fixed). This pushes the readout's gold-token logit higher under
  the true context than under both negatives. **No answer CE / NTP loss is applied to the
  negative contexts** (the target is absent there); negative streams affect only the gate BCE
  and the InfoNCE.
- Total loss: `CE_ntp + 1.0·CE_episodes + λ_bce·BCE_gate + λ_nce·InfoNCE`; positive data,
  order and math are exactly the parent `train_step_loss` (same 8 NTP windows, same 2 literal
  episodes x 4 chunks with BPTT; tested equal decomposition).
- **Arms without negatives** (`p1_gate5x_noneg`): features + gate group 5× only; no negative
  batch and no auxiliary loss, to attribute the negative-pair effect.

### Pre-registered arms (same fast budget 300 x 4,096 = 1,228,800 tokens, seed 20261224, same data/order)

| arm | gate features | negatives + aux | gate lr | params |
|---|---|---|---|---|
| `2l-p1` (baseline, unchanged parent) | no (scalar gate) | no | 1× | 7,574,800 |
| `p1_gate5x` | yes | yes | 5× | 7,574,816 |
| `p1_gate10x` | yes | yes | 10× | 7,574,816 |
| `p1_gate5x_noneg` | yes | **no** | 5× | 7,574,816 |

No old arm's math is changed; no new non-gate structural variant. No full/mid training runs
and no rental in this card.

## Evaluation

- **Frozen 8k development ruler v1 unchanged** (`general_semantics_8k_dev_tasks.jsonl`, 696
  tasks, sha `013f9f75…`); `recall_far` primary, no-harm families `cloze_open` / `cloze_mc` /
  `recall_near`, streaming `lm_block` BPB. Accuracy is expected at floor at 300 steps — **do
  not claim semantics**; all results carry the fast label.
- **Primary diagnostic — post-hoc gate selectivity** (`posthoc_gate_selectivity_2l_gate.py`,
  same conditions as the parent script): `recall_far` tasks, 29 books x 4 = 116 tasks, under
  `true` / `wrong_book` (closest-length other-book context, deterministic) / `shuffled`
  (rng 20261224 permutation) / `random_ids` (uniform ids, same length). Per-layer / per-head
  mean η over all context tokens and at the last token; Δ(true − control) per head with
  **29-book cluster bootstrap 95 % CIs** (per-book mean of paired per-task diffs, 2000
  resamples, seed 1234). Gate-feature arms also log feature means per condition.
- **`stateoff` / `gateoff` plugs** (+ `gate1`, `randomwrite`) on the frozen ruler; training
  curves / logs (`train_log.jsonl`, `train.json` history, results MD/JSON).
- Fast-budget runs are executed locally in chunks ≤ 150 s with `--resume` (the model/opt
  checkpoint is written at every chunk exit even when incomplete).

### Pre-registered success criterion — **mechanism-only**

Per arm, on the primary `recall_far` diagnostic, using all-token gates (last-token reported):

- **non-saturated gates**: no head with per-head mean η (any condition) ≤ 0.02 (closed) or
  ≥ 0.98 (saturated);
- **content-selectivity**: per-head mean η(true) > η(wrong_book) **and** η(true) > η(shuffled)
  with the 29-book cluster bootstrap 95 % CI **lower bound > 0** for the paired Δ(true −
  control) at some head/layer.

Verdict classes (pre-registered, `selectivity_summary` / `configs/plastic_8k_2l_gate.json`):

- `MECHANISM_SELECTIVE_BOTH_CONTROLS` — ≥ 1 head with positive CI-excluding-0 Δ for **both**
  wrong-book and shuffled, no closed/saturated majority → **success (mechanism-only)**;
- `PARTIAL_SELECTIVE_ONE_CONTROL` — CI-excluding-0 separation for one control only;
- `NON_SELECTIVE_DELTA_APPROX_0` — Δ ≈ 0 (CIs include 0) → honest negative;
- `SATURATED_GATES`, `COLLAPSED_CLOSED_GATES`, `SATURATED_OR_CLOSED` — saturation/collapse →
  honest negative.

An honest negative (saturation or Δ ≈ 0) is an accepted outcome; no re-tuning on the ruler.

## Leakage / hygiene

- `plastic_8k_2l_gate.py leakage` → `runs/plastic_8k_2l_gate/leakage_gate_negatives.json`:
  16-token shingle audit vs all 29 dev books for every wrong-book and shuffled negative stream
  of both budget prefixes (expect 0 hits, 0 same-book negatives, 0 boundary violations).
- Frozen v1 / v2 suites untouched; v2 task file never opened; parent modules
  `plastic_8k.py` / `plastic_8k_2l.py` unmodified; old arms unchanged (tests).
- Local only: no rent, no push beyond the local commit of this card's files, no docs/website
  edits, no subagents.

## Deliverables (this card)

`plastic_8k_2l_gate.py`, `posthoc_gate_selectivity_2l_gate.py`,
`tests/test_plastic_8k_2l_gate.py`, `configs/plastic_8k_2l_gate.json`, this protocol,
`PLASTIC_2L_GATE_RUNBOOK.md` (+ note in `PLASTIC_2L_RUNBOOK.md`), chunked runner
`local_2l_gate_fast_run.sh`, local fast runs under `runs/plastic_8k_2l_gate/`,
`plastic_8k_2l_gate_results_fast.{json,md}`, gate-selectivity JSONs under
`runs/plastic_8k_2l_gate/gate_selectivity/`, leakage audit JSON; README / readme_copy /
PROJECT_INDEX sync.
