# E4 — Tag-and-capture synaptic cascade: fast eligibility trace → intermediate tag → capture-gated slow weight (long-gap retention, matched controls) — pre-registered protocol (card `t_9ed5e777`)

Parents: `neuroscience_memory_review.md` (points 3–6 and the optional E4 cascade-variable
suggestion), `oracle_memory_ceiling_protocol.md` (card `t_d0b7cb05`, E1),
`pattern_separation_completion_protocol.md` (card `t_dfc29030`, E2: `sparse_highd_512_16`
winner geometry), `plastic_8k_2l_e2_protocol.md` (card `t_f70a94e0`, E2b),
`plastic_8k_2l_e2c_protocol.md` (card `t_7da4e6d9`, E2c) and the E3 parent
`engram_replay_consolidation_protocol.md` + `plastic_8k_2l_e3.py` (card `t_ae000ebd`,
read-only). This addendum only describes **E4**.

Status: every constant, layout, mechanism, arm, budget, endpoint, bar and verdict rule below
is fixed in `plastic_8k_2l_e4.py` + `configs/plastic_8k_2l_e4.json` **before any fast or
exploratory-mid training or evaluation**. Parent modules (`plastic_8k.py`,
`plastic_8k_2l.py`, `plastic_8k_2l_e2.py`, `plastic_8k_2l_e2c.py`, `plastic_8k_2l_e3.py`),
all old arms/checkpoints and E3 artifacts are **not modified**; E4 lives in a new isolated
module with artifacts under `runs/plastic_8k_2l_e4/`. Local only: no rental, no push, no
subagents, no docs/website edits outside README/readme_copy/PROJECT_INDEX sync.
**No text data is used** (no corpus/dev/v1/v2 tasks, no frozen ruler, no text NTP in the
mix), so frozen-ruler no-harm is **not applicable** and is not run; the frozen v1/v2 task
files are never opened (a read-only meta sha check is part of audit).

## 1. Why E4 (and how it complements E3)

- Neuroscience review §3: BioBrain's earlier "dual trace + tag" decays algebraically inside
  one forward pass; there is no **capture/stabilisation event** transferring a fast variable
  into a slower variable and no measured consolidation gain. Synaptic tagging-and-capture
  [Redondo & Morris 2011] and cascade models [Benna & Fusi 2016] require (i) a fast
  eligibility/activity trace, (ii) an intermediate synapse-specific tag that decays over a
  window and by itself does **not** create lasting memory, and (iii) a capture event
  (novelty/surprise/utility or reactivation) inside the window that stabilises the tag into
  a slow weight.
- E1: the 2L/8k backbone can use supplied memory (94.5–95.7%) when delivery works; the
  bottleneck is delivery/selectivity/consolidation. E2: sparse high-d codes (`d=512,k=16`)
  separate and complete (Holm p≤8e-6); K=3 cleanup helps. E2b/E2c: the dense plastic
  fast-weight layer and the cross-chunk associative bridge did not become learnable at fast
  or exploratory mid.
- E3 (`t_ae000ebd`): a **slot-based, content-addressed engram bank** + utility-weighted
  replay adapter achieved 100% fast / 85.5% exploratory-mid delivery and above-chance
  slow-only consolidation (30% vs 12.6% matched), but training the slow replay readout
  jointly through the shared sparse-key encoder degraded key separation (matched-extra-token
  control 100% vs 85.5% → literal `HARM_REGRESSION`).
- E4 is **not** a slot bank and **not** a replay loop. It tests the third mechanism from the
  review: a genuine **per-synapse three-variable cascade** with a windowed tag and a
  capture event that is the *only* write path into a long-timescale weight. The task is
  built so that a one-timescale memory is structurally insufficient: two **conflicting**
  study blocks share the same 8 keys, and a utility marker placed after one block (within
  its tag window) determines which block's mapping is consolidated; a recency-biased or
  forgetful single-timescale memory cannot follow the capture marker, while a
  tag-and-capture system can.

## 2. Mechanistic definition of the cascade (more than two decay constants on one state)

One side-path `CascadeLayer` before `ln_f` (fp32 math). Key/value codes reuse the E2/E3
winner sparse geometry (`d_k=512`, top-k = 16 non-negative support after softplus,
L2-normalized, support fraction 0.03125; `d_v=64` L2-normalized):
`key code = LN(384) → Linear(384→512) → softplus → top-k(16) → L2` applied to the key
token embedding; `value code = LN(384) → Linear(384→64) → L2` applied to the value token
embedding. Encoders are learned end-to-end.

**Content-triggered event positions** (pre-registered excitability rules on token ids):
- **write position** `t`: `ids[t]` is a value symbol and `ids[t-1]` is a key symbol
  (`q_{t-1}` = key code of `ids[t-1]`, `v_t` = value code of `ids[t]`); outer product
  `o_t = q_{t-1} ⊗ v_t` (`d_k × d_v`).
- **capture position** `t`: `ids[t] == CAP_MARK` (the utility/reward marker token).
- **read position** `t`: `ids[t]` is a key symbol (study keys and cue keys).
All other tokens are inert for the side-path (exponential decay is applied lazily at event
positions only; state is carried across chunks with BPTT).

Three synaptic state variables per episode (all `d_k × d_v` matrices, distinct roles):

1. **Fast eligibility trace `e`** — updated by ongoing coincident pre/post activity at
   write positions; decays with `tau_e = 4` tokens; **never read out**; it is the substrate
   from which the tag is induced:
   `e ← exp(-dt/tau_e) · e + eta_e · o_t` (`eta_e = 1.0`).
2. **Intermediate synaptic tag `tau`** — induced from the eligibility state through a
   saturating soft-threshold nonlinearity (not a copy of `e`): 
   `g_ind(e) = e · sigmoid(kappa (|e| − theta))`, `kappa = 4.0`, `theta = 0.25`;
   `tau ← exp(-dt/tau_tag) · tau + g_ind(e_after)` at write positions, where the tag decay
   `tau_tag = W` is the **capture window** (`W = 24` tokens). `tau` is **read out**
   (short-term expression) but it can **never** write the slow weight.
3. **Slow consolidated weight `W_slow`** — updated **only** at a capture position whose
   utility signal is active:
   `W_slow ← exp(-dt/tau_slow) · W_slow + eta_capture · S_t · tau(t)`
   with `S_t = 1[ids[t] == CAP_MARK] = 1.0` (task-level utility/reward burst),
   `eta_capture = 1.0`, `tau_slow = 4096` tokens (effectively persistent over the 768-token
   episode); **capture consumes the captured tag** (`tau ← 0` at the capture position).
   Outside the tag window the tag has decayed (`exp(-lag/W)`); with the pre-registered
   layout the captured block's tag lags at capture are 9–23 tokens (19–69% amplitude) while
   the old conflicting block's tag lags at a late capture are 73–87 tokens (≤4.8% amplitude,
   `e^-3` or smaller). Capture is therefore window- and utility-gated; the tag alone
   (tag-only ablation) never enters `W_slow`.

**Readout** at every key-token position:
`r_tag = qᵀ tau(t)`, `r_slow = qᵀ W_slow(t)` (both lazily decayed to the read time);
`gate = sigmoid(MLP([log1p‖r_tag‖, log1p‖r_slow‖, cos(r_tag, r_slow)]))` (3→8→1, tanh
hidden); `r = gate · read_scale · (r_tag + r_slow)`; injected into the residual stream
through `w_out` (`d_v → d`, init std `0.02/sqrt(2·n_layers)`) before `ln_f`. At the
long-gap probe `tau` is decayed below `1e-4` of its capture amplitude and `r_slow` carries
the memory. No scalar bias gate; `gateoff` (gate forced 0) must reproduce the plain
backbone exactly (tested).

## 3. Learnability-gated capture-gated long-gap retention taskbed

**Skeleton**: unmodified 2L/8k `TwoLLM` plain skeleton (d_model 384, n_heads 6, ctx 256,
vocab 8192, d_ff 1536, learned abs positions restarting per chunk, tied embeddings, from
scratch, seed 20261224). Cascade arms build the identical plain skeleton init stream (same
seed; backbone bitwise equal to `2l-p0`, asserted in tests) and add the `CascadeLayer`
side-path before `ln_f`.

**Episode (768 tokens = 3 chunks of 256)**:
- **Chunk 0 (study, pos 0–255)**:
  - pos 0: `STUDY_MARK`.
  - **Block A** pos 1..16: **N = 8 pairs** `[key_i, vA_i]`; keys = the 8 key symbols
    `6400..6407` in a fresh random permutation; values `vA_i` uniform i.i.d. over the 8
    value symbols `6500..6507`; fresh mapping per episode.
  - pos 25: `CAP_A` slot.
  - **Block B** pos 65..80: the **same 8 key symbols in the same order** with conflicting
    values `vB_i = (vA_i + offset_i) mod 8`, `offset_i ∈ {1..7}` (so `vB_i ≠ vA_i` for every
    pair).
  - pos 89: `CAP_B` slot. Filler elsewhere in chunk 0.
- **Capture timing** (balanced per training step and across dev episodes):
  - `capture="A"`: `CAP_MARK` at pos 25 (block A tag lags 9..23 tokens at capture, in
    window W=24); block B is written **after** capture at 65..80 and its tags are never
    captured → `W_slow` holds block A.
  - `capture="B"`: `CAP_MARK` at pos 89 (block B tags lags 9..23 in window; block A tags
    lags 73..87 → ≤4.8% amplitude) → `W_slow` holds block B.
  - `capture=None` (control): no `CAP_MARK`; gold is the would-be captured block (A if idx
    even else B).
- **Chunk 1 (pos 256–511)**: filler only (long-gap chunk; 0 value tokens, 0 key tokens).
- **Chunk 2 (probe, pos 512–535)**: **Q = 8 queries** `[CUE_MARK, key, SENT]` in shuffled
  order; **gold = the captured block's value token**, supervised next-token at the key
  position (chunk-2 local 1, 4, …, 22); trailing filler. **Zero value tokens anywhere in
  chunks 1–2.** Chunk-local attention (ctx 256, positions restart per chunk) cannot reach
  chunk 0 from chunks 1–2.
- **Long-gap distances** (all > ctx 256 and cross-chunk): study A end (pos 16) → first cue
  key (pos 513) = **497** tokens; study B end (pos 80) → probe = **433**; `CAP_A` (25) →
  probe = **488**; `CAP_B` (89) → probe = **424**.
- Train cue mixture: `true` 0.70 / `noisy_key` 0.15 / `mask_key` 0.15 (gold unchanged;
  15% `mask_key` queries give the side-path no query code, forcing content-gated use).
- 8 supervised tokens/episode, **64 supervised tokens/step** (8 episodes/step × 768 = 6,144
  tokens/step).
- **Seeds/splits**: train RNG `np.random.default_rng([20261224, 101, episode_idx])`, episode
  index `step*8 + slot`; dev RNG `np.random.default_rng([20261225, 201, idx])`, 512 dev
  episodes. RNG draw order is fixed and independent of capture timing / cue mode / probe
  position, so the same dev idx yields the same keys/values/query order across conditions.
  Train and dev episode digests are disjoint over the full mid prefix (audit 0-hit).

**Dev conditions** (identical episodes / corruption positions for every arm; 512 episodes ×
8 queries = 4,096 query rows):
- `true` (primary): alternating capture timing by idx parity (even → `capture="A"`, odd →
  `capture="B"`) → 256 cap_A + 256 cap_B episodes; `cap_A` / `cap_B` are the derived
  2,048-query / 256-episode subsets.
- `no_capture`: same true episodes with `CAP_MARK` removed (gold unchanged) → capture event
  required; cascade should fall to chance.
- `shuffled_memory`: captured block's written values cyclically deranged among the 8 pairs
  (pair i stores value of pair (i+1) mod 8); cues/gold unchanged.
- `random_write`: captured block's written values re-drawn uniformly at random.
- `no_write`: both study blocks replaced by filler (capture marker stays) → no writes/tags.
- `noisy_key`: cue key replaced by another key symbol; `mask_key`: cue key =
  `MASK_PARTIAL` (not a key symbol → no query code); `wrong_value`: same true forward pass
  scored against cyclically permuted gold.
- `short_gap` (diagnostic): probe block moved to chunk 1 (pos 256–279, still cross-chunk;
  gap 241/177 tokens from study A/B) → retention short-gap vs long-gap contrast.
- **Lag-curve diagnostic** (`diag lag_curve`): single block A (pos 1..16) + `CAP_MARK` at
  `BLOCK_A_END + lag`, lag ∈ {2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192} tokens, probe
  in chunk 2, gold = block A values, 256 dev episodes/lag → consolidation/retention curve
  and in-task capture-window sensitivity (in-window lags ≤ 24 vs out-of-window lags).
- **No-state probe**: chunk 1 all filler; chunk 2 has zero value tokens; mapping and
  captured block fresh random per episode (capture marker in chunk 0); cue-symbol lookup on
  a half split, chunk-2 order-2 Markov and marginal predictors must be at chance.

## 4. Arms (3 new definitions + 2 reused parent definitions, read-only)

All arms are trained **from scratch on the identical E4 taskbed stream** (same seed, data
order, episodes, loss, optimizer, budget). Parent text-run checkpoints are not reusable;
only the arm definitions/configs are reused unchanged from `plastic_8k_2l.py` /
`plastic_8k_2l_e2.py` (read-only) and re-asserted in tests.

| arm | status | mode | state variables (per episode) | added params | total params |
|---|---|---|---|---|---|
| `2l-p0` | reused parent def | plain | none | 0 | 6,786,816 |
| `2l-p1` | reused parent def | bio fill | dense parent fast weights 32,768 floats | 787,984 | 7,574,800 |
| `e4-cascade` | **new primary** | cascade | `e` 32,768 + `tau` 32,768 + `W_slow` 32,768 = **98,304 floats** | **247,338** | 7,034,154 |
| `e4-tag-only` | **new control** | tag_only | same tensors allocated (98,304); `W_slow` stays exactly zero (65,536 active floats) | 247,338 | 7,034,154 |
| `e4-single` | **new control** | single | ONE matrix `W1` = 3·512 × 64 = **98,304 floats** (matched total) | 247,338 | 7,034,154 |

New arms = 3 (≤3); reused parent defs = 2. **Exactly what differs** between the three new
arms (identical encoders `w_k`, `w_v`, gate MLP, `w_out`, `read_scale`, identical init,
identical params):
- `e4-cascade` — full three-variable system: `e` (tau_e 4) → `tau` (window W 24) → capture
  at `CAP_MARK` (utility signal 1.0) → `W_slow` (tau_slow 4096); capture consumes the tag;
  readout `gate·read_scale·(r_tag + r_slow)`.
- `e4-tag-only` — identical layer, tag decay and readout, but **capture transfer ablated**
  (no `W_slow` update, no tag reset); `W_slow` state stays exactly zero. This is the
  no-capture / tag-persistence ablation: tags alone must not create persistent memory at
  the long gap.
- `e4-single` — **single-timescale matched-capacity control**: one state matrix `W1`
  (`3·d_k × d_v` = 98,304 floats, equal to `e+tau+W_slow`), single decay `tau_1 = 512`
  tokens (see §8.1 amendment), updated directly at every write position `W1 ← exp(-dt/tau_1) W1 + q_s ⊗ v_t`
  with `q_s = [q, qP₁ᵀ, qP₂ᵀ]` (two fixed random orthogonal 512×512 projections, buffers
  `2·512·512` floats, **0 trainable params**); no `e`, no `tau`, no capture event; readout
  `gate·read_scale·(q_sᵀ W1)` through the same `w_out`. Because its state depends only on
  the two identical-key write blocks (not on where `CAP_MARK` sits), any one-timescale
  decay is structurally recency-biased (block B dominates) or forgetful, and cannot follow
  the capture marker — this is the "not just extra capacity" control. A pre-registered
  eval-time plug sweep over `tau_1 ∈ {16, 32, 64, 128, 256, 512, 4096}` checks that no
  single timescale rescues it.

## 5. Objective, budgets and isolation (identical for all arms)

- **Data/objective**: 8 episodes × 768 tokens = 6,144 tokens/step, pure synthetic
  capture-gated recall episodes; **loss = mean CE over the 64 supervised answer tokens per
  step**, full-vocab softmax, no text NTP. Same loss/optimizer for every arm. AdamW lr
  5e-4 → 5e-5 cosine after linear warmup, betas (0.9, 0.95), weight_decay 0.1, grad clip
  1.0, bf16 autocast on CUDA, fp32 cascade math; identical lr schedule per budget; cascade
  state carried across the 3 chunks with gradients (BPTT), recreated each step.
- **fast** (pre-registered plumbing/learnability smoke): 300 steps × 6,144 = **1,843,200
  tokens**, warmup 30, log_every 25, ckpt_every 100; all 5 arms trained and evaluated;
  label `FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE`.
- **exploratory mid** (**NOT pre-registered evidence**, isolated snapshot only): 3,255
  steps × 6,144 = **19,998,720 tokens** (~20M), warmup 300, log_every 50, ckpt_every 250;
  label `EXPLORATORY_MID_NOT_PREREGISTERED`; arms = all 5. Mid is created only in an
  isolated snapshot `runs/plastic_8k_2l_e4/exploratory_mid_snapshot/` (code copy + manifest
  with sha256 of module/protocol/config/parents + budget constants + label) written before
  any mid training; mid training refuses to start unless the manifest exists and matches
  the current module sha. **Mid runs only if the fast learnability gate passes.** No
  full-budget/rental run.
- **Chunking**: local training in ≤150 s slices with `--resume` (≤3 min GPU cap on the
  4 GB RTX 3050) and ≥20–30 s cooling between chunks; pause and preserve the resume
  checkpoint if the laptop heats; eval/diag/summarize as separate stages.
- **Audit**: `plastic_8k_2l_e4.py audit` asserts episode layout (both study blocks and
  capture slots in chunk 0; 0 value tokens in chunk 2; probe in chunk 2; long-gap distances
  > ctx 256; in-window capture lags 9–23 ≤ W; old-block lags ≥ 3W), symbol-id disjointness
  and range, train/dev stream disjointness over the full mid prefix (0-hit), no-state probe
  at chance, and the frozen v1 ruler meta sha (`013f9f75d411f01f`, read-only check; no
  frozen task file is opened).

## 6. Evaluation, metrics, pre-registered endpoint and verdict rules

**Dev evaluation**: 512 dev episodes × 8 queries = 4,096 query rows per condition, episode
cluster ids (512 clusters; 256 clusters per cap subset); identical dev episodes/corruption
positions for every arm and condition. Metric: **top-1 capture-gated long-gap recall
accuracy** (single value token, chance 12.5%); also NLL/token.

**Primary endpoint**: held-out dev `true` top-1 recall. **Primary confirmatory family
(Holm m = 4)**:
1. `e4-cascade − e4-tag-only` on `true` — capture vs no-capture/tag-only control
   (consolidation beyond tag persistence);
2. `e4-cascade − e4-single` on `true` — three-variable cascade vs matched-capacity
   single-timescale memory;
3. `e4-cascade − e4-single` on `cap_A` (256-episode subset) — capture-gated retention when
   recency cannot help (the single-timescale control cannot be capture-selective);
4. `e4-cascade − 2l-p0` on `true` — delivery vs plain no-memory parent.

A comparison is **cleared** only if diff > 0, paired episode-cluster bootstrap 95% CI
excludes 0 in the improving direction, query-level paired bootstrap 95% CI excludes 0, and
exact two-sided McNemar p < .05 after Holm over the m = 4 family. An **informative gain**
additionally requires the winner's accuracy on that condition to be ≥ 2× chance (25%) (floor
guard pre-registered from the start).

**Fast learnability gate (pre-registered)**: the task is learnable above floor at fast iff
at least one cascade-family arm (`e4-cascade` / `e4-tag-only` / `e4-single`) simultaneously
shows:
(i) dev `true` top-1 ≥ 40% (3.2× chance) OR final logged train answer CE (mean of the last
two logged steps) ≤ 1.60 nats (value-marginal baseline ln 8 = 2.079),
(ii) dev `true` top-1 exceeds `shuffled_memory` on the same arm by > 0 with exact McNemar
p < .05 (genuine memory use),
(iii) dev `no_write` top-1 ≤ 25% (selectivity; no hallucinated memory),
plus finite loss/valid tied weights and the no-state probe at chance (plain `2l-p0` true
top-1 ≤ 20%, reported as task-requires-memory sanity). Additionally reported as a mechanism
check (not a gate condition): per-arm `cap_A` and `cap_B` accuracies and
`min(cap_A, cap_B) ≥ 25%` (capture-gated both-block recall, not recency-only).
If the gate passes → run exploratory mid; if it fails → stop and report
`TASK_NOT_LEARNED_AT_FAST` honestly (no mid; not evidence against tag-and-capture).

**Retention guard (pre-registered, primary cascade arm)**:
- `true` > `shuffled_memory` (exact McNemar p < .05);
- `no_write` ≤ 25%, `mask_key` ≤ 25%, `no_capture` ≤ 25% (gate/selectivity; the memory is
  not hallucinated and requires the capture event);
- `cap_A` ≥ 25% AND `cap_B` ≥ 25% (balanced capture-gated retention, not recency-only);
- non-target conditions (`noisy_key`, `wrong_value`, `short_gap`, `random_write`) reported
  and not spuriously improved.

**Secondary / exploratory (reported, not confirmatory)**: all other pairwise comparisons
(primary vs refs on every condition; per-arm `true` vs shuffled/no_capture/no_write/mask/
noisy/short_gap; tag-only vs single; dense parent vs plain), NLL per token, **capture-window
sensitivity** (eval-time `W` override sweep `W_8, W_12, W_16, W_32, W_48, W_96` vs training
W=24 on cascade `true`/`cap_A`/`cap_B`), **single-timescale sweep** (`tau_16 … tau_4096` on
`e4-single`), **capture-lag retention curve** (`diag lag_curve`), tag/capture ablation plugs
(`tag_off`, `slow_off`, `gateoff`), state/tag occupation stats (tag norm at capture, W norm,
readout norms per chunk, gate, capture counts), efficiency (params, state floats/bytes,
analytic FLOPs/token vs E3 engram and dense parent, measured step time, tok/s, peak VRAM).

**Verdict rules**:
- Fast: `LEARNABLE_RUN_MID` (gate passed) or `TASK_NOT_LEARNED_AT_FAST`.
- Mid/summary reading:
  - `TAG_CAPTURE_CASCADE_SUPPORTED` — all 4 primary comparisons cleared as informative
    gains + retention guard healthy;
  - `TAG_CAPTURE_CASCADE_PARTIAL` — at least one primary comparison cleared as informative
    gain, no significant loss on a primary comparison, retention guard healthy;
  - `NO_CASCADE_GAIN_CLEARED` — task learned at mid, no primary comparison cleared as
    informative gain, no significant loss;
  - `HARM_REGRESSION` — significant loss on a primary comparison (loss direction, cluster
    CI excludes 0, Holm p < .05, above floor);
  - `TASK_NOT_LEARNED_AT_MID` — no side-path arm meets learnability thresholds at mid
    (optimization/taskbed issue, **not** evidence against tag-and-capture).

## 7. Deliverables and commands

`plastic_8k_2l_e4.py` (`snapshot-mid`, `audit`, `probe`, `train`, `eval`, `diag`,
`summarize`, `smoke`, `sanity`, `layout`), `configs/plastic_8k_2l_e4.json`,
`tests/test_plastic_8k_2l_e4.py`, `local_plastic_8k_2l_e4_run.sh` (chunked ≤150 s runner,
resumable with cooling), this protocol, results `plastic_8k_2l_e4_results_fast.{json,md}`
and `plastic_8k_2l_e4_results_mid.{json,md}` (only if the fast learnability gate passes),
artifacts under `runs/plastic_8k_2l_e4/` (audit, probe, sanity, smoke, fast/,
exploratory_mid_snapshot/), README / readme_copy / PROJECT_INDEX sync, local commit of only
E4 files. No push, no rent, no subagents, no website/docs edits; frozen suites/snapshots and
E3 artifacts untouched.

## 8. Post-run notes (added AFTER runs; NOT part of the pre-registration)

### 8.1 Pre-eval protocol amendment (written after the fast training pass, BEFORE any evaluation or mid run)

All taskbed / mechanism / arm / budget / endpoint constants in sections 2–6 are unchanged
from the pre-registration except ONE control-parameter amendment, recorded transparently:

- **`e4-single` single decay `tau_1`: 128 → 512 tokens.** At the originally pre-registered
  `tau_1 = 128`, the single-timescale matched-capacity control's long-gap readout decays to
  `exp(-497/128) ≈ 0.02` before the probe and the arm could not train at fast (train CE stuck
  at ln 8 = 2.07, train top-1 17%, i.e. the training signal vanished — a forgetful control,
  not an informative comparator). After the fast *training* pass and **before any
  evaluation or mid training**, `tau_1` was set to 512 tokens (long-gap readout amplitude
  ~0.38–0.43 at the probe, still a single decay timescale); `e4-single` was retrained from
  scratch at fast (old τ=128 checkpoint archived at
  `runs/plastic_8k_2l_e4/fast/_superseded_e4-single_tau128/`, gitignored) and the eval-time
  `tau_1` sweep 16…4096 includes 128 so the forgetful regime is still reported (12.4% at
  τ=128). No other constant changed; `e4-cascade` / `e4-tag-only` / parent fast runs were
  unaffected.

### 8.2 Fast run (pre-registered, 300 steps × 6,144 = 1,843,200 tokens, all 5 arms)

Label `FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE`; artifacts `runs/plastic_8k_2l_e4/fast/`,
results `plastic_8k_2l_e4_results_fast.{json,md}`.

- **Learnability gate PASSED** (`LEARNABLE_RUN_MID`): `e4-cascade` dev `true` top-1 =
  **100.00%** (nll 0.148 nats; train tail CE 0.95 nats ≤ 1.60), `cap_A` 100.00%, `cap_B`
  100.00%, `short_gap` 100.00%; `true` vs `shuffled_memory` 12.62% (diff +87.38 pp, exact
  McNemar p≈0); `no_capture` 12.35%, `random_write` 12.84%, `no_write` 12.35%, `noisy_key`
  12.11%, `mask_key` 12.96%, `wrong_value` 12.67%, `gateoff` 12.35% — all at chance.
  Plain `2l-p0` 13.53% and dense parent `2l-p1` 13.53% at chance (task requires memory).
- **Tag-only ablation (no capture)**: `e4-tag-only` = 13.48% on `true` (chance), identical to
  its shuffled/no_capture/no_write conditions; `W_norm` = 0 exactly while tag is induced and
  decays (tag norm 1.58 at chunk end, 0 readout at the probe) → tags alone do not create
  persistent long-gap memory.
- **Single-timescale matched-capacity control** (`e4-single`, τ₁=512, same 98,304 state
  floats, same 247,338 params): `true` **50.54%**, `cap_A` **26.71%** vs `cap_B` **74.37%**
  (recency-biased: block B written later dominates its single state), `no_capture` 50.54%
  (identical — it does not use the capture marker), `short_gap` 50.73%, `shuffled_memory`
  6.57%. Eval-time `tau_1` sweep: τ=16/32 12.38% (floor), τ=64 12.79%, τ=256 50.46%,
  τ=512 50.54%, τ=4096 50.24% (cap_A 46.63%, cap_B 53.86%, symmetric ~50% blend) → **no
  single timescale exceeds the ~50% recency/blend ceiling**; the arm is structurally unable
  to follow the capture marker.
- **Primary family at fast** (all 4 cleared as informative gains): cascade − tag-only
  +86.52 pp [cluster CI +85.50,+87.55], Holm p≈0; cascade − single on `true` +49.46 pp
  [+47.02,+51.88], Holm p≈0; cascade − single on `cap_A` +73.29 pp [+71.39,+75.24], Holm
  p≈0; cascade − `2l-p0` +86.47 pp [+85.45,+87.50], Holm p≈0.
- **Capture-window sensitivity (eval-time W override on `e4-cascade`)**: W=8: 96.73%
  (cap_A 97.07 / cap_B 96.39); W=12: 99.93%; W=16: 99.95%; W=32: 100.00%; W=48: 99.95%;
  W=96: 99.49% (cap_B 98.97% — small old-block leak). **Capture-lag retention curve**
  (`diag`, single block A + CAP_MARK at lag): cascade 100% up to lag 32, 90.0% lag 48,
  60.6% lag 64, 21.4% lag 96, 13.9% lag 128, 12.0% lag 192 (= chance); tag-only 12.5% at
  every lag; single 100% at every lag (single-block task has no conflicting block, so the
  lag curve does not discriminate single vs cascade — the conflicting-block `cap_A`/`cap_B`
  conditions do). Ablation plugs on cascade: `tag_off` 100% (slow weight alone carries the
  long-gap memory because the tag has decayed), `slow_off` 12.35% (tag alone dead at the
  long gap), `gateoff` 12.35%.
- **Efficiency, fast measured**: 300-step train 2l-p0 7.64 s (241k tok/s), 2l-p1 28.40 s
  (64.9k tok/s), e4-cascade 57.81 s (31.9k tok/s), e4-tag-only 103.97 s (17.7k tok/s, an
  anomalous slow slice), e4-single 66.37 s (27.8k tok/s); peak VRAM 374.8 MiB (cascade /
  tag-only) / 363.0 MiB (single) / 805.0 MiB (dense parent) / 299.7 MiB (plain). Params /
  analytic added FLOPs (31,189 vs 32,712 E3 engram vs 84,949 single vs 2,490,368 dense
  parent) are clear wins; **state is 98,304 floats (393,216 B fp32) = 3× dense parent
  (32,768 floats) and 59× E3 engram active state (1,664 floats) — the three-variable cascade
  costs state by construction**; wall-clock is ~1.8–2× slower than the dense parent at fast
  (tag bookkeeping, lazy decay elementwise ops and the 3-chunk episode cancel the analytic
  FLOP advantage), reported honestly.

### 8.3 Exploratory mid run (NOT pre-registered, isolated snapshot, 19,998,720 tokens, 5 arms)

Label `EXPLORATORY_MID_NOT_PREREGISTERED`; snapshot
`runs/plastic_8k_2l_e4/exploratory_mid_snapshot/` (module sha `2081558649cf…`, code copy +
manifest), results `plastic_8k_2l_e4_results_mid.{json,md}`. All 5 arms completed (3,255
steps each; chunked ≤150 s slices, 25 s cooling, GPU 52–67 °C).

- **Baselines**: `2l-p0` `true` 12.16% (nll 2.08), `2l-p1` 12.16% (nll 2.08) — both at
  chance at 20M tokens (the dense fast-weight parent does not learn the capture-gated
  long-gap task; consistent with E2b/E2c/E3).
- **Cascade delivery + capture-gated retention (mid)**: `e4-cascade` `true` **99.98%**
  (nll 0.123; train tail CE 0.80), `cap_A` **100.00%**, `cap_B` **99.95%**, `short_gap`
  99.95%; control conditions at chance: `no_capture` 12.60%, `shuffled_memory` 12.62%,
  `random_write` 12.84%, `no_write` 12.60%, `noisy_key` 12.13%, `mask_key` 13.67%,
  `wrong_value` 12.70%, `gateoff` 12.60% (all near 12.5%).
- **Tag-only ablation**: `e4-tag-only` = 12.16% on every condition (`W_norm` = 0 exactly,
  tag induced and decays: cap_tag_norm 1.688, tau_norm 2.572, probe tag readout 0.0) → a
  decaying tag alone creates no persistent long-gap memory.
- **Single-timescale matched-capacity control**: `e4-single` `true` **49.66%**, `cap_A`
  **8.74%** vs `cap_B` **90.58%** (recency bias: the later block B dominates its single
  state), `no_capture` 49.66% (identical — it cannot use the capture marker), `short_gap`
  49.80%, `shuffled_memory` 6.54%, `no_write` 12.60%. Eval-time `tau_1` sweep: τ=16/32
  12.60% (floor), τ=64 13.48%, τ=256 49.90%, τ=512 49.66%, τ=4096 49.29% (cap_A 42.43%,
  cap_B 56.15%) → **no single decay timescale exceeds the ~50% recency/blend ceiling** on
  the conflicting-block task; consistent with its state being independent of the capture
  marker.
- **Primary family (Holm m = 4) — all 4 comparisons cleared as informative gains**:
  1. cascade − tag-only on `true`: **+87.82 pp** [cluster CI +86.84,+88.72], exact McNemar
     p≈0, Holm p≈0;
  2. cascade − single on `true`: **+50.32 pp** [+46.68,+53.98], Holm p≈0;
  3. cascade − single on `cap_A`: **+91.26 pp** [+89.75,+92.68], Holm p≈0;
  4. cascade − `2l-p0` on `true`: **+87.82 pp** [+86.84,+88.72], Holm p≈0.
  Retention guard healthy (`true` > shuffled p≈0; no_capture/no_write/mask ≤ 25%; cap_A and
  cap_B both ≥ 25%). Pre-registered reading: **`TAG_CAPTURE_CASCADE_SUPPORTED`**
  (exploratory mid, single seed, synthetic symbolic task, NOT pre-registered evidence).
- **Capture-window sensitivity (cascade, eval-time W override)**: W=8: 97.88% (cap_A 97.90
  / cap_B 97.85); W=12: 99.95%; W=16: 100.00%; W=32: 99.93%; W=48: 99.80%; W=96: 99.00%
  (cap_B 98.24% — old-block tag leak grows with the window; a longer window than pre-
  registered W=24 does not help). **Capture-lag retention curve** (`diag`, single block A +
  CAP_MARK at lag L): cascade 99.9–100% for L ≤ 32, 99.3% L=48, 86.2% L=64, 29.6% L=96,
  16.1% L=128, 12.6% L=192 (= chance); tag-only 12.8% at every lag; single-timescale 100%
  at every lag (the single-block lag task contains no conflicting block, so the lag curve
  alone does not discriminate single vs cascade — the conflicting-block cap_A/cap_B
  conditions do). Ablation plugs on cascade: `tag_off` 99.98% (slow weight alone carries the
  long-gap memory; the tag has decayed to 0 at the probe), `slow_off` 12.60% (tag alone
  dead), `gateoff` 12.60%.
- **Mechanism stats (dev true, cascade)**: 16 writes/episode, 1 capture/episode, 24 reads;
  write outer norm 1.0, tag induction norm 0.675, tag norm at capture 1.646 → W norm 1.646;
  `tau_norm` 1.195 / `W_norm` 1.646 at chunk-0 end; probe-chunk tag readout 0.0, slow
  readout norm 0.584, gate 0.834; `tau_active_frac` 0.052, `W_active_frac` 0.103;
  `read_scale` grew 1.0 → 1.249.
- **Efficiency, mid measured**: step time 2l-p0 0.024 s (259.8k tok/s), 2l-p1 0.090 s
  (67.9k), e4-cascade 0.215 s (28.6k), e4-tag-only 0.225 s (27.3k), e4-single 0.177 s
  (34.8k); peak VRAM 375.7 MiB (cascade/tag-only) / 363.0 MiB (single) / 806.9 MiB (dense
  parent) / 299.7 MiB (plain); params 7,034,154 (+247,338) vs dense 7,574,800 (+787,984)
  and E3 engram 7,066,922 (+280,106). **Honest**: parameters, analytic added FLOPs/token
  (31,189 vs 32,712 E3 / 84,949 single / 2,490,368 dense parent) and peak VRAM are wins;
  **state is 98,304 floats = 393,216 B fp32/episode (3× dense parent's 32,768 floats; 59×
  E3 engram's 1,664 active floats + 8,192 fixed basis)** because the three variables exist
  by construction; **wall-clock is ~2.4× slower than the dense parent** (28.6k vs 67.9k
  tok/s) — the per-event Python loop, three-matrix lazy exponential decay and the
  41-event/episode tag bookkeeping cancel the analytic FLOP advantage. Efficiency claim is
  therefore credited on params, analytic FLOPs and VRAM only, with the state and wall-clock
  costs stated explicitly.
- **Scope caveats**: single seed 20261224; synthetic symbolic 8-key/8-value capture task
  (not semantics, no text data, frozen suites untouched); 2L/8k skeleton; mid is
  exploratory and NOT pre-registered evidence; the single-timescale control is
  structurally unable to be capture-selective on the conflicting-block task (its state is
  independent of the capture marker), and the capture-gated advantage is demonstrated on
  this task, not on natural language; task-level utility signal `CAP_MARK` is supplied by
  the taskbed (not learned); `read_scale` is shared, not per-variable.
- **Artifacts**: `runs/plastic_8k_2l_e4/{audit_2l_e4.json, probe_e4.json, sanity.json,
  smoke/, fast/, exploratory_mid_snapshot/}` (gitignored); module/config/protocol/tests/
  runner + `plastic_8k_2l_e4_results_{fast,mid}.{json,md}` committed locally. Local only;
  no rent, no push, no subagents; parents, E3 artifacts and frozen suites untouched.

