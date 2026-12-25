# E3 — Engram-based two-system replay-consolidation loop: sparse content-addressed engram buffer + slow learner + utility replay — pre-registered protocol (card `t_ae000ebd`)

Parents: `plastic_8k_2l_protocol.md` (card `t_247094ac`, 2L minimal-cortex 8k plastic
skeleton, seed 20261224, stats convention), `plastic_8k_protocol.md` (card `t_b68d52d0`),
`plastic_8k_2l_e2_protocol.md` (card `t_f70a94e0`), `pattern_separation_completion_protocol.md`
(card `t_dfc29030`, E2: `sparse_highd_512_16` winner geometry), `oracle_memory_ceiling_protocol.md`
(card `t_d0b7cb05`, E1) and `plastic_8k_2l_e2c_protocol.md` (card `t_7da4e6d9`, E2c:
in-model associative bridge at chance at fast/mid). This addendum only describes **E3**.

Status: every constant, layout, mechanism, arm, budget, endpoint, bar and verdict rule below
is fixed in `plastic_8k_2l_e3.py` + `configs/plastic_8k_2l_e3.json` **before any fast or
exploratory-mid training or evaluation**. Parent modules `plastic_8k.py`, `plastic_8k_2l.py`,
`plastic_8k_2l_e2.py`, `plastic_8k_2l_e2c.py`, `pattern_separation_completion.py`,
`oracle_memory_ceiling*.py` and all old arms/checkpoints are **not modified**; E3 lives in a
new isolated module with artifacts under `runs/plastic_8k_2l_e3/`. Local only: no rental, no
push, no subagents, no docs/website edits outside README/readme_copy/PROJECT_INDEX sync.
**No text data is used** (no corpus/dev/v1/v2 tasks, no frozen ruler, no text NTP in the
mix), so frozen-ruler no-harm is **not applicable** and is not run; the frozen v1/v2 task
files are never opened (a read-only meta sha check is part of audit).

## 1. Why E3

- E2 synthetic (`pattern_separation_completion_results.md`, `6244b73`): current k-WTA(32/64)
  codes sit at the pigeonhole overlap floor; sparse high-d codes separate and complete
  (`d=512,k=16`: cos 0.039, completion 41.2%) with Holm p<=8e-6, K=3 completion readout helps
  sparse512 (+13.1 pp).
- E1 (`oracle_memory_ceiling_results_mid.md`): the 2L/8k backbone can use supplied memory
  (94.5–95.7%) when delivery works; the remaining bottleneck is **content-selective
  delivery/selectivity + consolidation**, not the backbone.
- E2c (`plastic_8k_2l_e2c_protocol.md` / results): a hard cross-chunk associative bridge
  with the bio dense per-head fast-weight layer did not become learnable at fast (300 steps)
  or exploratory mid (4,883 steps): all arms at the value-marginal floor (CE ~ ln 16).
- E3 therefore asks: can a **sparse, slot-based, content-addressed fast engram buffer** +
  a **slow learner consolidated by utility-weighted replay of stored engrams** deliver
  content-selective recall on a **learnability-gated** controlled task, at lower
  parameter/FLOP/state cost than the dense parent fast-weight layer, and is any gain beyond
  a **matched-extra-token** control?

## 2. Mechanistic definition of the engram (avoid a rebrand)

Not a dense per-head fast-weight matrix. Two coupled systems in one new module:

### 2.1 Engram allocation/write (fast system)
- **Bank**: `N = 32` slots per episode; each slot holds a sparse high-d key code
  (`d_k = 512`, top-k = 16 non-negative support after softplus, L2-normalized — the E2
  synthetic winner geometry, support fraction 0.03125), a dense value code (`d_v = 64`,
  L2-normalized), occupancy, utility, write count.
- **Content-addressed code**: key code = `LN(384) -> Linear(384->512) -> softplus ->
  top-k(16) -> L2` applied to the *content token embedding* (`tok_emb` of the key token);
  value code = `LN(384) -> Linear(384->64) -> L2` applied to the value token embedding.
  Encoders are learned end-to-end (no fixed codebook); the taskbed's symbol table only
  fixes token ids. The same key encoder is used at write and at cue (content addressing).
- **Write trigger (content/excitability rule)**: at any position `t` where the current
  token is a value symbol and `t-1` is a key symbol (pre-registered excitability mask;
  filler/marker tokens do not excite the buffer). Key code from `tok_emb[t-1]`, value code
  from `tok_emb[t]`.
- **Sparse novelty allocation rule**: compute max cosine similarity `s_max` to occupied
  slots (detached decision). If `s_max < tau_alloc = 0.5` (novel) → allocate to the
  first free slot (if none, the lowest-utility slot). Else → overwrite the most similar
  slot (`tau_overwrite = 0.5`). Record write count, allocation/overwrite counts,
  `s_max_before_write` and novelty per episode.
- **Utility**: `u_i = clamp(1 - s_max_before_write, 0.05, 1.0)` (novelty at write).

### 2.2 Engram retrieval/reactivation (fast system)
- At every key-symbol position a query key code (same sparse encoder) is read over the
  episode bank by **top-2 cosine similarity** (occupied slots only) with temperature
  softmax (`temp = 0.1`), weighted value readout `r`.
- **K = 3 cleanup / pattern-completion readout** steps: `q <- normalize(q + W_c(r))`
  (W_c: 64→512), then re-read (E2: K=3 helps sparse512).
- **Content-feature retrieval gate**: `gate = sigmoid(MLP([s_max, s_max - s_second,
  s_max * occupancy_frac])) * any_occupied` (MLP 3→8→1, tanh). No scalar bias gate; the
  gate is driven by cue-bank content similarity features and is zero when the bank is
  empty.
- Readout enters the residual stream before `ln_f` through `W_out` (64→384).
- Selectivity is tested with paired controls (true vs noisy_key / mask_key / no_write /
  shuffled_memory / random_write / wrong_value) and 512-episode-cluster bootstrap CIs.

### 2.3 Slow system / consolidation (replay)
- **Stored engrams, not raw tokens**: after the write chunk, replay uses the episode's
  stored `(key code, value code)` entries with **utility weights** (`w_i ∝ u_i` over
  occupied slots) and an MSE target `v_i`.
- **Slow adapter**: per-episode low-rank map `W2` (`rank 16 → d_v 64`) over a fixed random
  basis `W1 (512→16, std 0.1)`; `R = 2` inner-loop SGD steps (`lr = 1.0`) after writing
  (gradients detached; the inner loop does not backprop into the outer model). Consolidated
  slow state = `16 × 64 = 1,024` floats/episode.
- **Slow readout**: `gate * slow_scale * (q W1 W2)` with learned scalar `slow_scale`
  (init 0.1) added to the fast readout through the same `W_out` (shared value-code space).
- **Replay-free probe**: `slow_only` disables the fast readout (`fast="off"`) and reads
  consolidated slow weights only; `fast_only` disables the slow readout; `gateoff` zeros
  both gates.
- **Matched-extra-token control arm**: identical skeleton/engram layer/params/bank and the
  same replay steps/shapes/compute, but replay targets a **fixed random key→value mapping**
  (`MATCHED_KEYS = KEY_IDS[0..7]`, `MATCHED_VALUES = VALUE_IDS[[5,0,7,2,4,1,6,3]]`) instead
  of the episode's stored engrams → no content replay, same extra tokens/compute.

### 2.4 Efficiency axis (pre-registered claim)
- Claim: **equal-or-better held-out recall at lower added parameters, lower added
  FLOPs/token and smaller active fast/slow state than the dense parent fast-weight layer**.
- Pre-registered accounting (analytic matmul counts, 2×MACs, amortized over the 512-token
  episode; the engram layer only encodes/reads at content-triggered active positions, 16
  read + 8 write positions per episode):
  - added params: engram **280,106** vs dense parent plastic **787,984** (2.8× fewer);
  - added FLOPs/token: engram **~32,712** (encode 19,200 + read/cleanup 12,360 + replay
    1,152) vs dense parent plastic **2,490,368** (≈76× fewer); total FLOPs/token
    13,796,808 vs 16,254,464;
  - state: fast bank active 8 slots = **640** floats (capacity 2,560), slow consolidated
    **1,024** floats, fixed basis 8,192 floats vs dense parent fast state **32,768** floats;
  - sparse fractions: key support 16/512 = 0.03125, active positions 24/512 = 0.046875.
- **Honest reporting required**: measured step/wall-clock time (tok/s), peak VRAM, and
  Python/loop overhead are reported; if overhead cancels the analytic FLOP/param gain this
  is stated explicitly (efficiency claim is not credited on analytic numbers alone).

## 3. Learnability-gated controlled taskbed (`plastic_8k_2l_e3.py`)

We deliberately do **not** start from the unlearnable E2c bridge. The task is a simpler
single-token associative recall with a cross-chunk memory gap (fewer symbols, shorter
sequences, single-token answer), and it is learnability-gated at fast before any mid run.

**Skeleton**: unmodified 2L/8k `TwoLLM` plain skeleton (d_model 384, n_heads 6, ctx 256,
vocab 8192, d_ff 1536, learned abs positions restarting per chunk, tied embeddings, from
scratch, seed 20261224). Engram arms build the identical plain skeleton init stream (same
seed; backbone bitwise equal to `2l-p0`, asserted in tests) and add the `EngramLayer` side
path before `ln_f`.

**Episode (512 tokens = 2 chunks of 256)**:
- `pos 0`: `WRITE_MARK`.
- `pos 1..16`: **N = 8 pairs** `[key, value]` (key = one of 8 key symbols `6000..6007`,
  distinct keys per episode; value = one of 8 value symbols `6100..6107`, i.i.d. uniform;
  fresh random mapping per episode → the cue key alone carries no information).
- `pos 17..255`: filler (`6200`) → 240-token cross-chunk gap between the last value token
  (`pos 16`) and the first cue key token (`pos 257`, chunk-1 local pos 1); chunk-local
  attention (ctx 256) cannot cross the chunk boundary.
- `pos 256..279` (chunk-1 local `0..23`): **Q = 8 queries** `[CUE_MARK, key, SENT]` (one per
  written pair in deterministic shuffled order). The gold is the pair's value token,
  supervised next-token at the key position (chunk-1 local `1, 4, ..., 22`); gold tokens
  never appear in chunk 1. `pos 280..511`: trailing filler.
- 8 supervised tokens/episode, 64 per step (8 episodes/step × 512 tokens = 4,096).
- **Cue corruption**: train mixture `true` 0.70 / `noisy_key` 0.15 / `mask_key` 0.15 (gold
  unchanged). `noisy_key`: cue key replaced by another key symbol (`6000..6007`);
  `mask_key`: cue key replaced by `MASK_PARTIAL = 6303` (not a key symbol → no query code).
  Dev conditions are all-true / all-noisy_key / all-mask_key with the same corruption
  positions for every arm.

**Seeds/splits**: train RNG `np.random.default_rng([20261224, 101, episode_idx])`, episode
index `step*8 + slot`; dev RNG `np.random.default_rng([20261225, 201, idx])`, 512 dev
episodes. Train and dev episode digests are disjoint (audit over the full mid prefix, 0
overlap; no text data; frozen task files not opened).

**Controls (paired, pre-registered)**:
- `shuffled_memory`: same dev `true` episodes, but write-phase values cyclically deranged
  among the 8 pairs (pair `i` stores value of pair `(i+1) mod 8`); cues/gold unchanged.
  A memoryless model gives identical predictions; a memory model drops.
- `random_write`: same dev `true` episodes, written values re-drawn uniformly at random.
- `no_write`: same dev `true` episodes, chunk-0 write phase removed (filler) → empty bank;
  tests gate selectivity / no hallucinated memory.
- `noisy_key` (retrieves another pair's value → selectivity), `mask_key` (no cue code),
  `wrong_value` (same true forward pass scored against cyclic permuted gold).
- `slow_only` / `fast_only` / `gateoff` plug conditions on `true` (engram arms).
- **No-state probe** (`probe`): chunk 1 contains zero value tokens; cue-symbol lookup on a
  half split, chunk-1 order-2 Markov predictor, marginal predictor and conditional TV are
  at chance.

## 4. Arms (2 new definitions + 2 reused parent definitions, read-only)

All arms are trained **from scratch on the identical E3 taskbed stream** (same seed, data
order, episodes, loss, optimizer, budget). Parent text-run checkpoints are not reusable;
only the arm definitions/configs are reused unchanged from `plastic_8k_2l.py` /
`plastic_8k_2l_e2.py` (read-only) and re-asserted in tests.

| arm | status | layout | kind | d_ff | replay | params | added | role |
|---|---|---|---|---|---|---|---|---|
| `2l-p0` | reused parent def | plain | none | 1536 | — | 6,786,816 | 0 | plain no-memory baseline |
| `2l-p1` | reused parent def | fill | bio | 1536 | — | 7,574,800 | 787,984 | dense fast-weight parent reference |
| `e3-engram-replay` | **new primary** | engram | engram | 1536 | engram | 7,066,922 | 280,106 | engram bank + utility replay consolidation |
| `e3-engram-matched` | **new control** | engram | engram | 1536 | random (fixed mapping) | 7,066,922 | 280,106 | matched-extra-token / no-content-replay control |

New arms = 2 (≤3); reused parent defs = 2. Engram geometry pre-registered: `d_k=512`,
`k-WTA=16`, `d_v=64`, `N=32` slots, `K=3` cleanup, top-2 read, content-feature gate,
`R=2` replay steps, rank 16 slow adapter.

## 5. Objective, budgets and isolation (identical for all arms)

- **Data/objective**: 8 episodes × 512 tokens = 4,096 tokens/step, pure synthetic recall
  episodes; **loss = mean CE over the 64 supervised answer tokens per step**, full-vocab
  softmax, no text NTP. Same loss/optimizer for every arm. AdamW lr 5e-4 → 5e-5 cosine
  after linear warmup, betas (0.9, 0.95), weight_decay 0.1, grad clip 1.0, bf16 autocast on
  CUDA, fp32 engram/plastic math; identical lr schedule per budget; bank state carried
  across the 2 chunks with gradients (BPTT), recreated each step (episodes fresh).
- **fast** (pre-registered plumbing/learnability smoke): 300 steps × 4,096 = 1,228,800
  tokens, warmup 30, log_every 25, ckpt_every 100; all 4 arms trained and evaluated; label
  `FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE`.
- **exploratory mid** (**NOT pre-registered evidence**, isolated snapshot only): 4,883
  steps × 4,096 = 20,000,768 tokens, warmup 300, log_every 50, ckpt_every 250; label
  `EXPLORATORY_MID_NOT_PREREGISTERED`; arms = all 4. Mid is created only in an isolated
  snapshot `runs/plastic_8k_2l_e3/exploratory_mid_snapshot/` (code copy + manifest with
  sha256 of module/protocol/config + budget constants + label) written before any mid
  training; mid training refuses to start unless the manifest exists and matches the
  current module sha. **Mid runs only if the fast learnability gate passes.** No
  full-budget/rental run.
- **Chunking**: local training in ≤150 s slices with `--resume` (≤3 min GPU cap on the
  4 GB RTX 3050) and ≥20–30 s cooling between chunks; pause and preserve the resume
  checkpoint if the laptop heats; eval/summarize as separate stages.
- **Audit**: `plastic_8k_2l_e3.py audit` asserts episode layout (write phase in chunk 0,
  cue phase in chunk 1, 240-token cross-boundary gap), symbol-id disjointness and range,
  train/dev stream disjointness over the full mid prefix (0-hit), no-state probe at chance,
  and the frozen v1 ruler meta sha (`013f9f75d411f01f`, read-only check; no frozen task
  file is opened).

## 6. Evaluation, metrics, pre-registered endpoint and verdict rules

**Dev evaluation**: 512 dev episodes × 8 queries = 4,096 query rows per condition, episode
cluster ids (512 clusters); identical dev episodes/corruption positions for every arm and
condition. Metric: **top-1 associative recall accuracy** (single value token, chance
12.5%). Also report NLL/token.

**Primary endpoint**: held-out dev top-1 recall. **Primary confirmatory family (Holm m = 4)**:
1. `e3-engram-replay − 2l-p0` on `true` (delivery vs plain no-memory),
2. `e3-engram-replay − 2l-p1` on `true` (delivery vs dense fast-weight parent),
3. `e3-engram-replay − e3-engram-matched` on `slow_only` (consolidation/replay, fast buffer off),
4. `e3-engram-replay − e3-engram-matched` on `true` (replay vs matched-extra-token, fast on).

A comparison is **cleared** only if diff > 0, paired 512-episode cluster bootstrap 95% CI
excludes 0 in the improving direction, query-level paired bootstrap 95% CI excludes 0, and
exact two-sided McNemar p < .05 after Holm over the m = 4 family.

**Fast learnability gate (pre-registered)**: the task is learnable above floor at fast iff
at least one engram arm simultaneously shows:
(i) dev `true` top-1 ≥ 40% (3.2× chance) OR final logged train answer CE (mean of the last
two logged steps) ≤ 1.60 nats (value-marginal baseline ln 8 = 2.079),
(ii) dev `true` top-1 exceeds `shuffled_memory` on the same arm by > 0 with exact McNemar
p < .05 (genuine memory use),
(iii) dev `no_write` top-1 ≤ 25% (gate selectivity; no hallucinated memory),
plus finite loss/valid tied weights and the no-state probe at chance (plain `2l-p0` true
top-1 ≤ 20%, reported as task-requires-memory sanity).
If the gate passes → run exploratory mid; if it fails → stop and report
`TASK_NOT_LEARNED_AT_FAST` honestly (no mid; not evidence against engrams).

**Retention guard (pre-registered)**:
- no significant harm of adding the slow path over `fast_only` on `true` (paired McNemar:
  harm if diff < 0 and p < .05);
- `no_write` and `mask_key` top-1 ≤ 25%;
- `true` > `shuffled_memory` (McNemar p < .05);
- non-target conditions (`noisy_key`, `mask_key`, `no_write`, `wrong_value`) reported and
  not spuriously improved; retention guard health is required for the top verdict.

**Secondary / exploratory (reported, not confirmatory)**: all other pairwise comparisons
(primary arm vs refs on every condition; per-arm `true` vs shuffled/no_write/mask/noisy;
engram arm `true` vs `slow_only`/`fast_only`/`gateoff`), NLL per token, bank allocation
stats (writes/alloc/overwrite/active slots/novelty), read gate/s_max, replay MSE/cosine,
efficiency (params, FLOPs, state floats, measured step time, peak VRAM).

**Verdict rules**:
- Fast: `LEARNABLE_RUN_MID` (gate passed) or `TASK_NOT_LEARNED_AT_FAST`.
- Mid/summary reading:
  - `ENGRAM_REPLAY_CONSOLIDATION_PRIMARY_SUPPORTED` — all 4 primary comparisons cleared +
    retention guard healthy;
  - `ENGRAM_DELIVERY_AND_CONSOLIDATION_SUPPORTED_FAST_MATCHED_TIE` — comparisons 1–3
    cleared, 4 tied, retention healthy;
  - `ENGRAM_DELIVERY_SUPPORTED_REPLAY_NOT_CLEARED` — 1–2 cleared, 3 not;
  - `CONSOLIDATION_ONLY_DELIVERY_NOT_CLEARED` — 3 cleared, 1–2 not;
  - `NO_ENGRAM_GAIN_CLEARED` — task learned, no primary gain cleared;
  - `HARM_REGRESSION` — significant loss on a primary comparison;
  - `TASK_NOT_LEARNED_AT_MID` — no arm meets learnability thresholds at mid
    (optimization/taskbed issue, **not** evidence against engrams).

## 7. Deliverables and commands

`plastic_8k_2l_e3.py` (`snapshot-mid`, `audit`, `probe`, `train`, `eval`, `summarize`,
`smoke`, `sanity`, `layout`), `configs/plastic_8k_2l_e3.json`,
`tests/test_plastic_8k_2l_e3.py`, `local_plastic_8k_2l_e3_run.sh` (chunked ≤150 s runner,
resumable with cooling), this protocol, results `plastic_8k_2l_e3_results_fast.{json,md}`
and `plastic_8k_2l_e3_results_mid.{json,md}` (only if the fast learnability gate passes),
artifacts under `runs/plastic_8k_2l_e3/` (audit, probe, sanity, smoke, fast/,
exploratory_mid_snapshot/), README / readme_copy / PROJECT_INDEX sync, local commit of only
E3 files. No push, no rent, no subagents, no website/docs edits; frozen suites/snapshots
untouched.

## 8. Post-run notes (added AFTER runs; NOT part of the pre-registration)

### 8.1 Protocol amendments (written after the fast run, BEFORE any mid training)

All taskbed / mechanism / arm / budget / endpoint constants are unchanged from sections 2–6.
Two analysis-only additions were made after the fast run and before mid (module sha at mid
snapshot: `8b9b8994c8ca…`; mid snapshot manifest in
`runs/plastic_8k_2l_e3/exploratory_mid_snapshot/snapshot_manifest.json`):

1. **Floor guard (`above_floor_2x_chance` / `informative_gain`)**: the pre-registered
   `cleared_gain` rule (diff>0, both 95% CIs exclude 0, Holm p<.05) is kept verbatim, but the
   verdict reading now also requires the winner's accuracy on that condition to be ≥ 2× chance
   (25%) before calling the comparison *informative* gain. Reason: at fast the `slow_only`
   comparison (`e3-engram-replay` − `e3-engram-matched`) was formally cleared at 12.18% vs
   11.40% while both arms were at the 12.5% chance floor — a formal significance between two
   floor-level arms is uninformative, not support.
2. **Post-hoc diagnostic condition `slow_only_matched`** (engram arms only, eval-only, training
   unaffected): slow-only readout direction `r_slow` normalized and rescaled to the ungated
   fast-readout amplitude `||r||`, to separate "is the consolidated slow direction informative?"
   from "is the slow readout amplitude calibrated?". Also added eval statistic
   `slow_dir_r_cos` (cosine between raw slow readout and fast readout). This is NOT a
   pre-registered plug and is reported only as a diagnostic.

### 8.2 Fast run (pre-registered, 300 steps × 4,096 = 1,228,800 tokens, all 4 arms)

Label `FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE`; artifacts `runs/plastic_8k_2l_e3/fast/`,
results `plastic_8k_2l_e3_results_fast.{json,md}`.

- **Learnability gate PASSED** (`LEARNABLE_RUN_MID`): both engram arms dev `true` top-1 =
  **100.00%** (nll 0.186 replay / 0.161 matched) vs chance 12.5%; train tail CE 0.90/0.91 nats
  (≤ 1.60); `true` vs `shuffled_memory` +86.84 pp, exact McNemar p≈0; `no_write` 11.84%/11.45%
  and `mask_key` 11.47% (≤ 25% gate selectivity); plain `2l-p0` 11.50% and dense parent
  `2l-p1` 11.38% at chance (matching the E2c finding that the dense fast-weight layer cannot
  cross-chunk at 300 steps).
- **Content selectivity**: engram arm `noisy_key` 12.89%, `mask_key` 11.47%,
  `shuffled_memory` 13.16%, `random_write` 13.06%, `no_write` 11.84%, `wrong_value` 12.08%,
  `gateoff` 11.84% — all at/near chance, while `true` = 100%.
- **Delivery cleared**: `e3-engram-replay` − `2l-p0` +88.50 pp [cluster CI +87.55,+89.48],
  Holm p≈0; − `2l-p1` +88.62 pp [CI +87.67,+89.60], Holm p≈0.
- **Consolidation at fast**: pre-registered `slow_only` 12.18% vs matched 11.40% — formal
  p=4e-4 but **both at the 12.5% floor** → flagged AT_FLOOR by the floor guard. Post-hoc
  `slow_only_matched` = **80.91%** vs matched control 12.52%: the consolidated slow direction
  is decodable; the pre-registered slow readout was amplitude-limited (`slow_scale` 0.176,
  `slow_r_norm` 0.0026 vs fast `read_r_norm` 0.56). Fast reading:
  `ENGRAM_DELIVERY_SUPPORTED_CONSOLIDATION_AT_FLOOR_UNINFORMATIVE` (smoke only).
- **Efficiency, fast measured**: 300-step train 2l-p0 6.97 s (176k tok/s), 2l-p1 20.99 s
  (58.5k tok/s), e3-engram-replay 23.02 s (53.4k tok/s), e3-engram-matched 23.05 s
  (53.3k tok/s); peak VRAM 322.6 MiB (engram) vs 635.8 MiB (dense parent) / 299.2 MiB
  (plain). Analytic accounting holds on params (280,106 vs 787,984 added = 2.81× fewer),
  added FLOPs/token (32,712 vs 2,490,368 = 76× fewer), total FLOPs/token (13.80M vs 16.25M)
  and state (640 active fast + 1,024 slow vs 32,768 floats). **Honest caveat**: wall-clock at
  fast was ~10% slower than the dense parent (53.4k vs 58.5k tok/s) — Python write loop,
  encoder/cleanup matmuls and 2 inner replay steps cancel part of the analytic FLOP gain.

### 8.3 Exploratory mid run (NOT pre-registered, isolated snapshot, 20,000,768 tokens, 4 arms)

Label `EXPLORATORY_MID_NOT_PREREGISTERED`; snapshot `runs/plastic_8k_2l_e3/exploratory_mid_snapshot/`,
results `plastic_8k_2l_e3_results_mid.{json,md}`. All 4 arms completed (4,883 steps each,
chunked ≤150 s slices, 25 s cooling; GPU ~65–79 °C).

- **Baseline arms at chance**: `2l-p0` true 12.33% (nll 2.0798), `2l-p1` true 12.08%
  (nll 2.083) — the dense fast-weight parent still does not learn cross-chunk recall at
  20M tokens (consistent with E2c mid CE ~2.77 = ln 16 on its task).
- **Engram delivery at mid**: `e3-engram-replay` true **85.52%** (nll 0.5795, tail train CE
  1.21) vs plain 12.33% (+73.19 pp [cluster CI +72.09,+74.27], Holm p≈0) and vs dense parent
  12.08% (+73.44 pp [CI +72.29,+74.54], Holm p≈0) — both informative gains. Controls:
  shuffled_memory 15.36%, random_write 12.70%, no_write 11.99%, mask_key 12.52%,
  noisy_key 15.09%, wrong_value 14.43%, gateoff 11.99%; true vs shuffled +70.17 pp p≈0, true
  vs no_write +73.54 pp p≈0. Key separation: write_novelty 0.576, write_alloc_frac 0.834,
  bank_active_frac 0.2085, read s_max 0.906.
- **Slow consolidation at mid**: `e3-engram-replay` `slow_only` **30.00%** (nll 1.993) vs
  `e3-engram-matched` `slow_only` 12.60% → +17.41 pp [CI +15.99,+18.77], Holm p≈0,
  above the 25% floor → the utility-weighted replay does consolidate the episode's engrams
  into the low-rank slow adapter above chance (`slow_scale` grew 0.1→1.155,
  `slow_dir_r_cos` 0.426, `slow_r_norm` 0.075, replay_cos 0.43). Post-hoc
  `slow_only_matched` = 35.25% vs matched 12.52%.
- **Primary comparison 4 fails — pre-registered reading `HARM_REGRESSION`**:
  `e3-engram-matched` true = **100.00%** (nll 0.1012) vs `e3-engram-replay` 85.52%
  (nll 0.5795): diff −14.48 pp [cluster CI −15.06,−13.89], exact McNemar p≈0, above floor →
  significant loss on `e3-engram-replay − e3-engram-matched` on fast-on `true`, which the
  pre-registered decision rule maps to **HARM_REGRESSION** (literal). The narrow retention
  guard is healthy (A true vs A `fast_only` tie 85.52%; no_write/mask ≤ 25%; true > shuffled):
  the slow addition at eval does not change the fast prediction, so the loss vs the matched
  control is in the *jointly trained fast path* itself, not an eval-time additive corruption.
- **Mechanistic reading**: in the replay arm the slow-path gradient flows through the shared
  key encoder and `W_out`; the matched arm's slow direction is orthogonal (`slow_dir_r_cos`
  0.007) and `slow_scale` shrank to 0.042, so its encoder optimized fast content addressing
  alone (write_novelty 0.979, no overwrites, bank_active_frac 0.25, read s_max 0.991 → 100%).
  In the replay arm the shared encoder trades key separation for value-correlated slow
  mapping (novelty 0.576, 16.6% of writes overwrite, active 6.7/32 slots, s_max 0.906 →
  85.52%). So: **content-addressed engram delivery works and is much cheaper on
  params/FLOPs/VRAM/state; content replay consolidates above-chance slow-only recall; but
  training the slow replay readout jointly through the shared sparse-key encoder interferes
  with fast content-addressed retrieval (−14.5 pp vs the matched-extra-token control at mid).**
- **Efficiency, mid measured**: train 2l-p0 96.3 s (207.6k tok/s), 2l-p1 275.5 s (72.6k
  tok/s), e3-engram-replay 233.1 s (85.8k tok/s, ~15% faster than dense parent),
  e3-engram-matched 281.9 s (70.9k tok/s, ~2% slower); peak VRAM 321.4 vs 631.8 MiB (engram
  half of dense parent; plain 299.2); params 7,066,922 (+280,106) vs dense 7,574,800
  (+787,984). Params / added FLOPs / VRAM / state wins are clear; wall-clock is mixed
  (+15% faster for replay arm, −2% slower for matched arm vs dense parent) so the efficiency
  claim is credited on params/FLOPs/VRAM/state, **not** on a robust wall-clock win.
- **Verdict**: pre-registered reading `HARM_REGRESSION` driven solely by the matched-control
  comparison on fast-on true; delivery vs plain/dense parent and slow-only consolidation vs
  matched control both cleared as informative gains. Single seed, synthetic symbolic recall
  (not semantics), 2L/8k, mid not pre-registered; no text data, no frozen suite used.
- **Fix candidates for a follow-up card (not run here)**: stop-gradient / detach the query
  key code for the slow readout (or give the slow path its own decoder) so replay gradients
  cannot degrade key separation; calibrate/normalize slow readout amplitude (learnable
  normalization; amplitude matching raised slow-only recall); add a retention/L2 anchor or
  orthogonality penalty on key codes; test cross-episode shared structure consolidation
  (this taskbed has fresh per-episode mappings, so consolidation is necessarily episodic);
  utilities were near-uniform (write_novelty ≈ 0.58–0.99) so prioritisation weighting was
  close to uniform — a surprise-skewed task would be needed to test priority selection.
- **Artifacts**: `runs/plastic_8k_2l_e3/{audit_2l_e3.json, probe_e3.json, sanity.json, smoke/,
  fast/, exploratory_mid_snapshot/}` (gitignored); module/config/protocol/tests/runner +
  `plastic_8k_2l_e3_results_{fast,mid}.{json,md}` committed locally. Local only; no rent,
  no push, no subagents; parents and frozen suites untouched.
