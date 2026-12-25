# E2c — in-model associative recall bridge: E2 sparse key geometry (d_k 512/256, k-WTA 16) inside the 2L/8k plastic network on a learnable memory-required taskbed — pre-registered protocol (card `t_7da4e6d9`)

Parents: `plastic_8k_2l_protocol.md` (card `t_247094ac`, 2L minimal-cortex 8k plastic pilot:
arms, budgets, seed 20261224, stats convention), `plastic_8k_protocol.md` (card `t_b68d52d0`),
`plastic_8k_2l_e2_protocol.md` (card `t_f70a94e0`, E2b: E2 key geometry constants and arms),
`pattern_separation_completion_protocol.md` (card `t_dfc29030`, E2 synthetic verdict:
`sparse_highd_512_16` winner) and `oracle_memory_ceiling_protocol.md` (card `t_d0b7cb05`, E1).
This addendum only describes **E2c**: an **in-model, memory-required, learnable associative
recall/completion taskbed** that replaces the two uninformative E2 ports (E1 oracle task supplies
the answer in context; natural-language `recall_far` is at floor at 20M tokens).

Status: every constant, layout, arm, budget, endpoint, bar and verdict rule below is fixed in
`plastic_8k_2l_e2c.py` + `configs/plastic_8k_2l_e2c.json` **before any fast or mid training or
evaluation**. Parent modules `plastic_8k.py`, `plastic_8k_2l.py`, `plastic_8k_2l_e2.py`,
`pattern_separation_completion.py`, `oracle_memory_ceiling*.py` and all old arms/checkpoints are
**not modified**; E2c lives in a new isolated module with artifacts under
`runs/plastic_8k_2l_e2c/`. Local only: no rental, no push, no subagents, no website/doc edits
outside README/readme_copy/PROJECT_INDEX sync. **No text data is used** (no corpus/dev/v1/v2
tasks, no frozen ruler, no text NTP in the mix), so frozen-ruler no-harm is **not applicable**
and is not run; the frozen v1/v2 task files are never opened.

## 1. Why E2c

E2 synthetic (`pattern_separation_completion_results.md`, `6244b73`): current k-WTA(32/64) codes
sit at the pigeonhole overlap floor (pairwise code cosine 0.496 at rho=0 vs floor 0.484) and
complete stored patterns at 0.0% full-pattern exact; sparse high-d codes separate and complete
(`d=512,k=16`: cos 0.039, completion 41.2%; `d=256,k=16`: 0.070 / 11.2%; generic Delta 18.1%),
Holm p<=8e-6. Both in-model ports were uninformative: E1 oracle copies the answer in context
(E2b oracle fast port at floor), and E2b on the natural-language 2L/8k pilot reached only
`recall_far` 0/232 at exploratory mid (token budget far below the capability threshold). E2c
therefore tests the same learned key geometry **inside the actual 2L/8k plastic network** on a
controlled synthetic task where memory is *required* and *learnable*: discrete key→value
associations written in chunk 0 must be recalled from the plastic fast-weight state in chunk 1
after a >256-token filler gap, across a chunk boundary that chunk-local attention (ctx 256)
cannot cross.

## 2. In-model associative recall/completion taskbed (`plastic_8k_2l_e2c.py`)

**Skeleton**: unmodified 2L/8k `TwoLLM` skeleton (d_model 384, n_heads 6, ctx 256, vocab 8192,
d_ff 1536 unless stated, learned abs positions restarting per chunk, tied embeddings, from
scratch, seed 20261224). Same skeleton and configs as the parent/E2b arms; the plastic
side-path is the unchanged `plastic_8k.FastWeightLayer` bio math (`fill` layout, plastic after
blocks 0 and 1); only the two pre-registered key-geometry constants differ between bio arms
(d_k, k-WTA).

**Token symbol table** (all ids inside the 8192 vocab, pairwise disjoint):
key symbols `6000..6007` (K = 8), value symbols `6100..6115` (V = 16), filler `6200`,
`WRITE_MARK 6300`, `CUE_MARK 6301`, `ASK_MARK 6302`, `MASK_PARTIAL 6303`, `SENT 6304`.

**Episode (512 tokens = 2 chunks of 256)**, chunk 0 = write phase + gap filler, chunk 1 = gap
filler + cue phase:
- `pos 0`: `WRITE_MARK`.
- `pos 1..32`: **N = 8 associations**, pair `i` at `1+4i .. 4+4i` = `[k0, k1, v0, v1]`
  (key = L_k = 2 tokens from K = 8 symbols → 64 possible key tuples; value = L_v = 2 tokens
  from V = 16 symbols → 256 possible value tuples). Keys are 8 distinct tuples sampled without
  replacement; values are drawn independently uniform per pair (fresh random mapping per
  episode → cue identity alone carries no information about the value).
- `pos 33..343`: **311 filler tokens** (`6200`) — the memory-required gap.
- `pos 344..391`: **Q = 8 queries** (one query per written pair, in a deterministic shuffled
  order), query `j` at `344+6j .. 349+6j` = `[CUE_MARK, ck0, ck1, ASK_MARK, SENT, SENT]`.
  Answer targets are the pair's two value tokens `[v0, v1]`, supervised next-token at the
  positions of `ASK_MARK` and the first `SENT` (chunk-1 local positions `91+6j`, `92+6j`); the
  gold tokens never appear in the cue chunk's input.
- `pos 392..511`: trailing filler (`6200`).
- **Gap check**: last value token at `pos 32`, first cue key token at `pos 345` → 313-token
  distance with 311 filler tokens strictly between (> 256 context, asserted in tests and
  audit). Chunk-local attention cannot see any value token from chunk 1; a plain no-state
  model receives chunk 1 independently and only sees cue keys.

**Cue corruption** (per query, deterministic from the episode RNG): `true` (no corruption),
`partial` (one of the 2 cue key tokens, chosen by the episode RNG, is replaced by
`MASK_PARTIAL`), `noisy` (one of the 2 cue key tokens is replaced by a different key symbol
from `6000..6007`). **Training** uses a per-query mixture: `true` 0.70, `partial` 0.15,
`noisy` 0.15 (gold unchanged). **Evaluation** runs three separate held-out dev conditions
(all-true, all-partial, all-noisy) with the same corruption positions for every arm.

**Seeds / splits**: train RNG `np.random.default_rng([20261224, 101, episode_idx])`, episode
index `step*8 + slot` (8 episodes/step); dev RNG `np.random.default_rng([20261225, 201, idx])`,
512 dev episodes per condition (idx 0..511). Train and dev use separate seeds and split tags;
train/dev episode digests are disjoint (audit). No held-out text or frozen suite is touched.

**Controls (pre-registered)**:
- `shuffled_memory`: the same dev `true` episodes (same keys, queries, gold) but the write-phase
  values are cyclically deranged among the 8 pairs (pair `i` stores the value of pair
  `(i+1) mod 8`); paired row-by-row with `true` by episode/query; expect chance for a
  memoryless model (identical predictions) and a large drop for a memory model;
- `wrong_value`: from the same `true` forward pass, predictions scored against the gold of the
  next queried pair (cyclic permutation of the 8 queried values; expect ~chance or below);
- **attention-only / no-state probe** (`probe`, before/independent of training): on dev
  episodes, (a) empirical conditional distribution `P(gold | cue key tuple)` is uniform (mean
  total-variation distance from the marginal ≈ sampling noise), (b) a cue-only lookup fit on
  half the dev episodes and tested on the other half is at chance, (c) a chunk-1-only
  order-2 Markov predictor is at chance, and (d) plain arms (`2l-p0`, `2l-p0-wide`) are
  state-free and therefore cannot exceed chance by construction. This verifies that a plain
  no-state model cannot solve the task by attention alone.
- **eval-time plug-ins** for bio arms (same trained checkpoint, parent `plastic_8k` plug
  semantics; true-cue dev condition): `stateoff` (chunk-0 state not passed to chunk 1),
  `gateoff` (η = 0), `gate1` (η = 1), `randomwrite` (values permuted within chunk, fixed seed
  per chunk). Plain arms: no plugs.

**Codes are learned end-to-end**: there is no fixed codebook. Key/value codes are the learned
`w_q`/`w_k`/`w_v` projections of the unchanged bio `FastWeightLayer` applied to the learned
token embeddings and transformer hidden states; top-k (k-WTA) + L2 normalize happen inside the
layer; only `plastic_dk` (64→256/512) and `plastic_kwta` (32→16) differ between arms. The
symbol table only fixes token ids.

## 3. Arms (≤ 3 new definitions + reused parent definitions read-only)

All arms are trained **from scratch on the identical E2c taskbed stream** (same seed, data
order, episodes, loss, optimizer, budget). Parent text-run checkpoints are **not** reusable
because the data/objective differ; the **arm definitions/configs** are reused unchanged from
`plastic_8k_2l_e2.py` / `plastic_8k_2l.py` (read-only) and re-asserted bitwise against parent
builds in tests.

| arm | status | layout | kind | d_ff | d_k | k-WTA | params | role |
|---|---|---|---|---|---|---|---|---|
| `2l-p0` | reused parent definition | plain | none | 1536 | — | — | 6,786,816 | no-memory plain baseline |
| `2l-p0-wide` | reused parent definition (E2b control) | plain | none | 3841 | — | — | 10,327,296 | parameter-matched plain control (−16 params vs d512) |
| `2l-p1` | reused parent definition (matched bio) | fill | bio | 1536 | 64 | 32 | 7,574,800 | matched parent bio baseline |
| `2l-p1-e2-d256k16` | **new secondary** (E2b geometry) | fill | bio | 1536 | 256 | 16 | 8,754,448 | sparse high-d secondary |
| `2l-p1-e2-d512k16` | **new primary** (E2 synthetic winner) | fill | bio | 1536 | 512 | 16 | 10,327,312 | E2 winner geometry |

New arms = 2 (`2l-p1-e2-d512k16`, `2l-p1-e2-d256k16`); `2l-p0`, `2l-p0-wide`, `2l-p1` reuse
parent/E2b arm definitions read-only (≤ 3 new). The "random-code" control is realized by the
eval-time `randomwrite`/`gateoff` plugs on the d512 arm (same geometry, randomized/zero writes).

## 4. Objective, budgets and isolation (identical for all arms)

- **Data/objective**: 8 episodes × 512 tokens = 4,096 tokens/step, pure synthetic bridge
  episodes; **loss = mean CE over the 128 supervised answer tokens per step** (16 per episode:
  8 queries × 2 value tokens), full-vocab softmax, no text NTP. Same loss/optimizer for every
  arm. AdamW lr 5e-4 → 5e-5 cosine after linear warmup, betas (0.9, 0.95), weight_decay 0.1,
  grad clip 1.0, bf16 autocast on CUDA, float32 plastic math; identical lr schedule per budget;
  state carried across the 2 chunks with gradients (BPTT), detached between steps.
- **fast** (pre-registered plumbing/learnability smoke): 300 steps × 4,096 = 1,228,800 tokens,
  warmup 30, log_every 25, ckpt_every 100; all 5 arms trained and evaluated; label
  `FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE`.
- **exploratory mid** (**NOT pre-registered evidence**, isolated snapshot only): 4,883 steps ×
  4,096 = 20,000,768 tokens, warmup 300, log_every 50, ckpt_every 250; label
  `EXPLORATORY_MID_NOT_PREREGISTERED`; primary arms = `2l-p1`, `2l-p0-wide`,
  `2l-p1-e2-d512k16`; optional secondary = `2l-p1-e2-d256k16` (only if primary three finish
  with wall-clock to spare; never in the primary family). Mid is created only in an isolated
  snapshot `runs/plastic_8k_2l_e2c/exploratory_mid_snapshot/` (code copy + manifest with
  sha256 of module/protocol/config + budget constants + label) written before any mid
  training; mid training refuses to start unless the manifest exists and matches the current
  module sha. No full-budget/rental run.
- **Chunking**: local training in ≤ 150 s slices with `--resume` (≤ 3 min GPU cap on the 4 GB
  RTX 3050) and ≥ 20–30 s cooling between chunks; pause and preserve the resume checkpoint if
  the laptop heats; eval/summarize as separate stages.
- **Audit**: `plastic_8k_2l_e2c.py audit` asserts the episode layout (gap 311 filler tokens
  between last value at pos 32 and first cue key at pos 345; > 256), symbol-id disjointness and
  range, train/dev stream disjointness over the fast prefix, attention-only probe results, and
  the frozen v1 ruler meta sha (`013f9f75…`, read-only check that no frozen asset changed; no
  frozen task file is opened).

## 5. Evaluation and metrics (dev only; eval-only)

512 dev episodes × 8 queries = 4,096 query rows per condition, episode-cluster ids (512
clusters); identical dev episodes/corruption positions for every arm and condition:
`true` (primary), `partial`, `noisy`, `shuffled_memory`, `wrong_value` (derived from `true`
predictions); plus plug conditions for bio arms (`stateoff`, `gateoff`, `gate1`,
`randomwrite`) on `true`.

Per condition and arm: **full-pattern exact** (both value tokens of the queried pair correct
under full-vocab argmax), **top-1** (first value token correct), token accuracy, answer NLL per
token; chance levels: full-pattern exact 1/256 = 0.391%, top-1 1/16 = 6.25% (marginal-value
predictor; random token 1/8192). Paired statistics use `stats_conventions.paired_primary_test`
(exact two-sided McNemar over paired queries; 512-episode cluster bootstrap 95% CI and query
paired bootstrap 95% CI), Holm adjustment across the primary family; MDE / floor diagnostics
and exact McNemar min-discordant report.

**Learned-key geometry diagnostics** (bio arms; dev `true` first 128 episodes): for each
plastic layer and head, capture the actual post-softplus/top-k/L2-normalised key codes `k` at
the write phase and report **pairwise code cosine** and **support overlap / k** across the 8
written pairs, at (a) the value-token write positions (mean over the 2 value tokens of each
pair; primary diagnostic) and (b) the key-token positions (secondary). Reference floors:
analytic pigeonhole support floor `pigeonhole_bound(N=8, k, d)` (0.4286 for k=32,d=64; 0.0 for
k=16,d=256/512) and a **random-feature floor** obtained by pushing Gaussian features through
the same layer `ln → w_k → softplus → top-k → L2` pipeline. Report whether sparse geometry
actually separates/binds in the trained network.

**Gate diagnostics**: training-log gate/state statistics via `plastic_8k_2l._gate_summary`
(gate_mean/ gate_slow_mean / sf_norm / ss_norm / out_rms, per layer) and mechanism class via
`plastic_8k_2l.classify_mechanism` using the plug controls; eval-forward gate stats per
condition.

## 6. Pre-registered primary endpoint, families and verdict rules

**Primary endpoint** = held-out dev `true`-cue associative recall on the 4,096 queries (512
episodes): **full-pattern exact** (primary) and **top-1** first-token exact (co-primary).
**Primary confirmatory family (Holm m = 2 per metric)**:
1. `2l-p1-e2-d512k16 − 2l-p1` (isolates E2 key geometry at matched layout/objective),
2. `2l-p1-e2-d512k16 − 2l-p0-wide` (isolates geometry beyond extra parameter capacity).
A comparison is **cleared** only if **both** metrics satisfy: diff > 0, paired 512-episode
cluster bootstrap 95% CI excludes 0 in the improving direction, query-level paired bootstrap
95% CI excludes 0, and exact two-sided McNemar p < .05 after Holm over the m = 2 family.

**Fast learnability gate (pre-registered)**: the task is considered learnable above floor at
fast iff at least one bio arm simultaneously shows:
(i) dev `true` full-pattern exact ≥ 2.0% (≥ 5× chance) OR top-1 ≥ 15.0% (≥ 2.4× chance) OR
final logged train answer CE (mean over the last two logged steps) ≤ 2.20 nats (value-marginal
baseline ln 16 = 2.773 nats),
**and**
(ii) dev `true` top-1 or full-pattern accuracy exceeds the `shuffled_memory` control on the
same arm by > 0 with exact McNemar p < .05 (genuine memory use, not marginal prediction),
plus finite loss/valid tied weights and the attention-only probe at chance.
If the gate passes → run exploratory mid for the primary arms; if it fails → stop and report
`TASK_NOT_LEARNED_AT_FAST` (honest; no mid).

**Secondary / exploratory (reported, not confirmatory)**: top-1 for the primary comparisons;
`partial` and `noisy` cue full-pattern/top-1 for the primary comparisons and per arm;
`2l-p1-e2-d256k16` vs `2l-p1` / `2l-p0-wide`; `2l-p0-wide − 2l-p1`; `2l-p1 − 2l-p0`;
`shuffled_memory` / `wrong_value` / plug controls (learned minus plug with paired CIs);
learned-key geometry and gate diagnostics; per-condition NLL.

**Mid decision rule (exploratory, NOT pre-registered evidence)**:
- `SPARSE_KEY_GEOMETRY_SUPPORTED_IN_MODEL_CANDIDATE_FOR_E3` — both primary comparisons
  cleared, controls healthy (shuffled_memory and wrong_value near chance; stateoff/gateoff
  above chance degradation), and no regression vs `2l-p1` → record as a single-seed
  exploratory candidate for E3 (replicate before any scale-up/port; do not port to 6L).
- `HARM_REGRESSION` — d512 (or d256) significantly below `2l-p1` on the primary endpoint
  (diff < 0, both CIs exclude 0, Holm McNemar p < .05).
- `CODE_GEOMETRY_NO_GAIN_IN_MODEL` — task learned (at least one arm meets the learnability
  thresholds at mid) and no primary gain cleared: attribute parameters (`2l-p0-wide` vs
  `2l-p1`), geometry (`d512` vs `2l-p1`), delivery (plugs/gates/state/geometries); do not port
  to 6L.
- `TASK_NOT_LEARNED_AT_MID` — no arm meets the learnability thresholds at mid: optimization/
  taskbed issue, **not** evidence against E2.

## 7. Deliverables and commands

`plastic_8k_2l_e2c.py` (`snapshot-mid`, `audit`, `probe`, `train`, `eval`, `summarize`,
`smoke`, `sanity`, `layout`), `configs/plastic_8k_2l_e2c.json`,
`tests/test_plastic_8k_2l_e2c.py`, `local_plastic_8k_2l_e2c_run.sh` (chunked ≤150 s runner,
resumable with cooling), this protocol, results `plastic_8k_2l_e2c_results_fast.{json,md}` and
`plastic_8k_2l_e2c_results_mid.{json,md}` (only if the fast learnability gate passes), artifacts
under `runs/plastic_8k_2l_e2c/` (audit, probe, sanity, smoke, fast/, exploratory_mid_snapshot/),
README / readme_copy / PROJECT_INDEX sync, local commit of only E2c files. No push, no rent,
no subagents, no website/docs edits; frozen suites/snapshots untouched.

## 8. Post-run notes (added AFTER runs; NOT part of the pre-registration)

### 7b. Protocol amendment #1 (written after the fast run, BEFORE any mid training)

**Fast run (pre-registered, 300 steps, all 5 arms, `FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE`)**:
every arm is at the value-marginal floor — dev `true` full-pattern exact 0.41% (≈ chance
1/256 = 0.391%), top-1 5.86% (≈ chance 1/16 = 6.25%, modal-value predictor), answer CE
2.7775–2.7778 ≈ ln 16 = 2.773; all conditions (partial/noisy/shuffled_memory/wrong_value)
and all plug-ins are identical; train/val identical; final logged train CE 2.778–2.779 nats
> 2.20. **The pre-registered fast learnability gate FAILED → strict reading
`TASK_NOT_LEARNED_AT_FAST`.** Learned-key geometry at fast is uninformative (pairwise
value-position cosines 0.64–0.94, above the random-feature floor, because association
binding is not learned yet).

**Diagnostic-only follow-up at fast budget** (non-pre-registered, same symbol table, layout
sizes, loss, optimizer and 300-step budget; scratch script, NOT evidence):
(a) cue in the same chunk as the write phase (attention-solvable) reached dev true top-1
26.6% / full 6.7% (train CE 1.92) — the taskbed pipeline/loss/optimization works and learns
above floor; (b) cross-chunk plastic recall with a tiny 38-token boundary gap (write at
chunk-0 end, cue at chunk-1 start) was at chance (top-1 5.76% / full 0.49%) for both
`2l-p1` and `2l-p1-e2-d512k16`; (c) the minimal >256 gap (267 tokens) also at chance.
Conclusion: cross-chunk plastic recall does not emerge in 300 steps (an
optimization/budget-time issue, matching the parent 2L fast-floor → mid-emergence pattern),
not a broken taskbed; the geometry question is untested at fast.

**Decision**: because the card's purpose is the in-model geometry test and the fast floor is
a 300-step budget limitation, the pre-registered exploratory mid budget (4,883 steps; primary
arms `2l-p1`, `2l-p0-wide`, `2l-p1-e2-d512k16`, optional `2l-p1-e2-d256k16`) is run as a
**post-gate diagnostic extension**. The pre-registered fast gate result stands (FAILED); mid
is created in the isolated snapshot before any mid training; all taskbed/arm/endpoint
constants are unchanged. Labels are relabelled transparently: a mid geometry gain →
`POST_GATE_MID_GEOMETRY_GAIN_DIAGNOSTIC_ONLY` (NOT an E3 candidate from this protocol; needs
a new pre-registered replication before any scale-up/6L port); mid learned with no gain →
`CODE_GEOMETRY_NO_GAIN_IN_MODEL_POST_GATE_DIAGNOSTIC`; mid still at floor →
`TASK_NOT_LEARNED_AT_MID`; no-harm regression → `HARM_REGRESSION`.

### 8.1 Observations (added AFTER fast + exploratory mid runs)

- **Fast result stands:** all arms at chance (`TASK_NOT_LEARNED_AT_FAST`: true full 0.41%, top-1 5.86%, CE ~2.777 = ln 16).
- **Mid diagnostic is partial and stopped early:** `2l-p1` completed 4,883/4,883 (final train CE 2.7740, top-1 7.8%, full 0.0%); `2l-p0-wide` completed 4,883/4,883 (CE 2.7730, top-1 7.8%, full 0.0%); `2l-p1-e2-d512k16` was stopped at step 3,600/4,883 after a heat-pause (GPU 83 °C) and pivot to E3. Its last logged CE was 2.7771 (top-1 1.6%, full 0.0%); resume checkpoint is preserved at step 3,500. All three arms remained at the uniform-over-16 ceiling; no mid eval/summarize was run, so the mid diagnostic is **not complete** and is recorded as `EARLY_STOPPED_AT_CHANCE_UNINFORMATIVE` rather than a formal `TASK_NOT_LEARNED_AT_MID` verdict.
- **Interpretation:** the synthetic E2 result is untouched; this bridge task did not become learnable within the 2L/8k fast/mid budgets attempted, so it cannot separate geometry from task/optimization floor. E2 is **parked** (not judged further) pending future task/optimization changes; next active card is E3 (engram-based two-system replay-consolidation loop). No rental, no push, frozen suites untouched; artifacts preserved under `runs/plastic_8k_2l_e2c/`.
