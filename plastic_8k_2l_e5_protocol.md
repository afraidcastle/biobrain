# E5 — Cross-episode systems consolidation + sleep replay/homeostasis + schema-consistency testbed (persistent slow store, retention, replay priority) — pre-registered protocol (card `t_16687479`)

Parents: `plastic_8k_2l_e3c.py` / `plastic_8k_2l_e3c_protocol.md` (card `t_c4f1e540`, E3c,
commit `b1be983`; mid results `_archive/remote_e3c_20261225/plastic_8k_2l_e3c_results_mid.md`),
`plastic_8k_2l_e3d.py` (card `t_383c9c26`, commit `d6d7820`; capture-signal ablation),
`plastic_8k_2l_e3.py` / `plastic_8k_2l_e3b.py` (E3 / E3b), `plastic_8k_2l_e4.py` (E4 tag/capture
mechanism donor), `plastic_8k_2l.py` (2L skeleton, seed 20261224, stats convention),
`plastic_8k_2l_e2*.py` (E2 lineage). This addendum describes **only E5**.

Status: every constant, stream construction, arm, sleep/replay rule, endpoint, floor, Holm family,
gate and verdict rule below is fixed in `plastic_8k_2l_e5.py` + `configs/plastic_8k_2l_e5.json`
**before any v2 fast or exploratory-mid training or evaluation**. **Protocol revision v2
(pre-registered before any v2 run; v1 fast pilot archived as diagnostic only):** the first v1
fast smoke used one **fixed** schema bijection across the entire stream; the backbone LM learned
that mapping in its weights within a few dozen steps (`schema_probe` `fast_only` 100%,
`shuffled_memory`/`no_write` 100%, `violation_probe` `true` 12.5% = chance), so the schema
endpoints were confounded by fast-weight memorization and the memory-specific controls could not
separate schema from memory. v2 therefore makes the schema **block-scoped**: all 8 episodes of a
training block share one bijection, a fresh bijection per block (8! = 40,320 bijections; at most
a few birthday collisions per 512 blocks), so no stream-wide schema can be memorized (see §2).
The fixed-schema v1 fast numbers are kept in the notes as a pilot diagnostic and are
not evidence. Parents (`plastic_8k*.py` up to and including E3d) are imported READ-ONLY and
**not modified**; E5 lives in a new isolated module with
artifacts under `runs/plastic_8k_2l_e5/`. Fast work is local only; no rental spend by the worker,
no push, no subagents, no docs/website edits outside README/readme_copy/PROJECT_INDEX sync. **No
text data is used** (no corpus/dev/v1/v2 tasks, no frozen ruler, no text NTP in the mix), so
frozen-ruler no-harm is **not applicable** and not run; frozen v1/v2 task files are never opened
(meta sha check `013f9f75d411f01f` is part of audit). E3/E3b/E3c reference arms
(`2l-p0`, `2l-p1`, `e3-engram-replay`, `e3-engram-matched`, `e3b-replay-*`, `e3c-capture-*`) are
reused **read-only** from their runs dirs (hashes + expected accuracies verified in `refs`/audit)
for context only: E5 uses a bijective-mapping variant of the taskbed, so those refs are not
primary comparators.

## 1. Why E5 (what E3c/E3d left open; review §1/§5/§6)

E3c mid (`CAPTURE_SEPARATION_SUPPORTED`) showed that the E4 tag→capture transfer into a rank-16
slow adapter with an isolated unit-amplitude readout keeps fast `true` delivery at 99.93% and
restores slow-only consolidation to 91.21% (matched 12.60%), and E3d showed the cascade still
transfers half the write density. But **`w2` was per-episode**: it started at zero every episode
and was discarded after the read chunk. Nothing tested whether a slow store **persists across
episodes**, accumulates structure, resists interference, or benefits from sleep-like
replay/homeostasis; the review's systems-consolidation claims (slow learner trained on
prioritised/interleaved reinstatement; schema/consistency accelerating assimilation) were untested.

E5 keeps the E3/E3c 2L/8k skeleton, sparse fast engram bank (32 slots, d_k 512 top-k 16 softplus+L2,
d_v 64 L2, novelty allocation, top-2 cleanup K=3, content gate), the E4 tag/capture cascade and the
isolated readout `r_slow = gate.detach() * normalize((q.detach() @ W1) @ w2) * 1.0;
out = F.linear(r_fast, W_out) + F.linear(r_slow, W_out.detach())` (zero slow-term CE gradient into
every parameter) and changes ONLY: (i) the slow store persists across episodes, (ii) the episode
stream carries a controllable schema (bijective key→value mappings), (iii) block-boundary sleep
with homeostatic downscaling and prioritised replay from a replay buffer, plus a within-simulator
10-policy sweep. 0 new parameters (7,066,922 total, +280,106 added, identical geometry to E3c/E3d).

## 2. E5 taskbed, streams and schema (pre-registered)

- Episode layout identical to E3/E3c: 512 tokens = 2 chunks of 256; chunk 0 `WRITE_MARK` pos 0, 8
  `[key,value]` pairs pos 1..16; filler to 255; chunk 1 = 8 `[CUE_MARK,key,SENT]` queries pos
  256..279 with gold = stored value supervised at the key position (local 1,4,...,22); 64
  supervised tokens/step (8 episodes/step × 8 queries). Symbols and ids identical (keys 6000..6007,
  values 6100..6107, filler 6200, marks 6300..6304). Chance 12.5%.
- **Bijective mapping variant (v2 block-scoped)**: every episode contains all 8 key symbols
  exactly once (keys permuted per episode; as E3) and the key→value map is a bijection onto the
  8 value symbols (each value exactly once; E3 instead drew iid values with replacement).
  - `consistent` (block-scoped schema): all 8 episodes of training block b (block = 8 consecutive
    episodes = one training step) share the bijection `block_mapping(b) =
    np.random.default_rng([TRAIN_SEED, 777, b]).permutation(8)` (key-symbol index → value-symbol
    index). Fresh per block (8! = 40,320 bijections; ~3 birthday collisions per 512 blocks);
    no cross-block fixed schema to memorize.
  - `inconsistent` (no schema): `mapping` = fresh uniform random bijection per episode.
  - **Matched control**: the RNG draw order is identical in both modes (keys permutation, then
    the 8-value permutation drawn in BOTH modes and overridden by `block_mapping(idx//8)` in
    consistent, then query order, cue types, noise symbols). For each (split, idx) the two modes
    therefore have identical keys, write order, query order, cue types and noise symbols; they
    differ ONLY in the value tokens/gold. Verified in audit (dev 512 + first 1024 train; block
    maps distinct on the first 512 blocks; same-block episodes share the map).
- Train cue mixture as E3: `true` 0.70 / `noisy_key` 0.15 / `mask_key` 0.15 (fresh per step).
  Train RNG `np.random.default_rng([20261224, 101, idx])`; dev `[20261225, 201, idx]`.
- **Probe families** (both `cue_mode` conditions: `true`, `noisy_key`, `mask_key`,
  `shuffled_memory`, `random_write`, `no_write`, + derived `wrong_value`):
  - `schema_probe`: dev episodes (dev rng keys/query order/cue types/noise) carrying the bijection
    of a **target training block** (`block_mapping(block, 'train')`). At a checkpoint/eval the
    target block is the **most recent completed training block** (`block = step − 1`), which is
    identical for every arm at a given step → the same probe episodes and gold for all arms
    (paired rows). It tests whether the persistent slow store accumulated the structure of the
    last block's 8 consistent episodes and transfers it to new episodes of that structure.
  - `violation_probe`: inconsistent dev generator (fresh random bijection per dev episode), no
    schema; standard E3-style memory controls (at chance) for both probe families now (v2 has no
    stream-wide schema shortcut).
- **Retention block probes**: for a pre-registered training block `b` (block = 8 episodes = 1
  training step; training episode idx = b·8+slot), the probe set is 8 episodes (64 rows) built
  from the exact training maps of block b with a fresh dev-derived query order (`probe_tag =
  301 + b`, cue `true`), row book `b####e##`. For the consistent arm all 8 episodes of block b
  share `block_mapping(b)`; for the inconsistent arm each episode has its own random bijection.
  **Short-lag blocks** (evaluated at the first pre-registered curve checkpoint ≥ b+2, i.e. two
  blocks after arrival): `RETENTION_SHORTLAG = {s − 2 : s in curve steps}` = fast
  `(23, 48, 98, 148, 198, 248, 298)`, mid `(23, 48, 98, 248, 498, 998, 1998, 2998, 3998, 4881)`.
  Long-lag blocks also probed at final: `(0, 4, 9, 19, 49, 99, 149, 199, 249, 299, 399, 499,
  999, 1999, 2999, 3999, 4882)` (union, arrived ones only per budget).

## 3. Persistent slow store, sleep, replay and homeostasis (pre-registered)

- **Persistent store**: one rank-16×64 float32 store `S` per active arm (1024 floats; not a
  parameter). It is **never reset between episodes**. Per episode, at the boundary (end of chunk 0;
  identical E4 cascade: `e ← e·exp(−dt/tau_e) + eta_e·(f⊗v)`, `g_ind = e·sigmoid(4(|e|−0.25))`,
  `tau ← tau·exp(−Δt/W) + g_ind`, `f = k @ W1`, `W = 256`, `tau_slow = 4096`,
  `eta_e = eta_capture = 1.0`, `tau_now = tau·exp(−(256−t_t)/256)`):
  `S ← EP_DECAY · S + eta_capture · tau_now`, `EP_DECAY = exp(−512/4096) = 0.8824969`, applied
  **sequentially across the 8 episodes of the training step** (episode 0..7 in stream order;
  episode b's chunk-1 readout uses the store after episode b's own capture). Chunk-1 reads use the
  post-capture store; chunk-0 reads use the prior store (before this step's captures). Batch is
  pre-registered as the block.
- **Sleep** at every block boundary (after every training step of 8 episodes): the store persists;
  a sleep step performs, in this order:
  1. **homeostatic downscaling** `S ← 0.9 · S` (policies with downscale);
  2. **prioritised replay** of R = 16 entries from a FIFO replay buffer (capacity 256 write
     entries; each write event records detached feature `f` (16), value code `v` (64), write
     novelty, slow-basis utility `||f||`, serial, block, key symbol, value symbol, write position;
     ≈ 22,272 floats; no fast-state change): selection = deterministic **Gumbel-top-k** weighted
     sampling without replacement, `score_i = log(w_i) + Gumbel(0,1)` from
     `numpy.default_rng([20261224, 700 + policy_offset, step])`, pick `min(16, n)` descending
     (ties by ascending serial); `S ← S + REPLAY_ETA · Σ_i outer(f_i, v_i)` with
     `REPLAY_ETA = eta_capture / 16 = 0.0625` (total replay mass per sleep ≈ one episode-capture
     equivalent). **Equal replay budget across all replay policies** (R = 16 entries/sleep;
     `oldnew` = 8 recent + 8 old; realized counts logged).
- **Priority formulas** (`PRIORITY_WEIGHT_FLOOR = 0.05` on every weight):
  - `uniform`: `w_i = 1`.
  - `consistency`: `w_i = 0.05 + max(0, cos(f_i @ S, v_i))` with `S` the policy's post-downscale
    store before replay (schema-consistency with the current slow-store estimate).
  - `surprise`: `w_i = 0.05 + write_novelty_i` (fast-bank novelty at the write).
  - `utility`: `w_i = 0.05 + ||f_i|| / max_j ||f_j||` over the buffer (slow-basis write energy).
  - `recency`: `w_i = 0.05 + rank_i/(n−1)` (serial rank, oldest 0 → newest 1).
  - `oldnew`: two disjoint pools, 8 uniform-Gumbel entries from the most recent 2 blocks (current
    + previous) and 8 from older blocks; separate RNG streams (`+0`, `+50`).
  - `matched_deranged` (equal-budget content control): same selection as `uniform`, with the
    selected value codes cyclically deranged (`roll −1` among the selected set).
- **Within-simulator sweep (10 policies, maintained online on the same capture records, all
  detached, zero gradient into the fast path)**: `off` (no downscale, no replay), `consistency`,
  `uniform`, `surprise`, `utility`, `recency`, `oldnew`, `consistency_nodecay` (consistency replay,
  no downscale), `uniform_nodecay` (uniform replay, no downscale), `matched_deranged`. The arm's
  own persistent store is its policy; the other 9 are diagnostics (10,240 floats total; not
  parameters, not new arms). `capture_off` (w2 zero, equals `fast_only` bitwise) is an eval plug,
  not a trained arm.
- **Exact isolation**: all store/replay/tag computations use detached tensors (`no_grad`); the
  readout adds no autograd graph (audited: slow-term-only CE reaches zero engram parameters; slow
  vs readout-cut gradients identical on every tensor; fast-term gradients identical to E3c). Arms
  that share a stream therefore have **bitwise identical** fast/backbone parameters at every step;
  only the persistent store differs.

## 4. New arms (4; 0 new parameters)

| arm | role | stream | sleep replay policy | homeostatic downscale |
|---|---|---|---|---|
| `e5-cross-consistent` | **PRIMARY** | consistent schema | consistency-prioritised (R=16/sleep) | 0.9/block |
| `e5-replay-uniform` | CONTROL (replay policy) | consistent schema | uniform (R=16/sleep) | 0.9/block |
| `e5-replay-off` | CONTROL (sleep ablation) | consistent schema | none (0 entries) | none (1.0) |
| `e5-cross-inconsistent` | CONTROL (schema) | inconsistent (fresh bijection/episode) | consistency-prioritised (R=16/sleep) | 0.9/block |

`e5-cross-inconsistent` shares every hyperparameter with PRIMARY except the stream (schema vs no
schema), so `PRIMARY vs inconsistent` isolates the schema effect; `e5-replay-off` isolates sleep
(downscale + replay); `e5-replay-uniform` isolates priority. Reference arms reused read-only for
context: E3 (`2l-p0`, `2l-p1`, `e3-engram-replay`, `e3-engram-matched`), E3b
(`e3b-replay-detach`, `e3b-replay-frozen-fast`, `e3b-replay-signal`), E3c (`e3c-capture-slow`,
`e3c-capture-learned`, `e3c-capture-off`).

## 5. Evaluation, endpoints, diagnostics, verdict rules (pre-registered)

**Evaluation** (all exact model forwards; eval is read-only: the persistent store is frozen and
the replay buffer untouched): per probe family the conditions `true`, `wrong_value` (derived,
rolled gold), `noisy_key`, `mask_key`, `shuffled_memory`, `random_write`, `no_write`, and plugs on
`true`: `slow_only` (fast readout off, prior store + the episode's own boundary capture),
`slow_only_prior` (fast readout off, prior store only, **no episode capture**), `fast_only` (slow
off), `gateoff`, `slow_only_matched` (diagnostic), `capture_off` (w2 zero). Retention probes are
evaluated at the final checkpoint with `slow_only_prior` (pure store) and `slow_only` (prior +
own capture). Paired stats reuse E2c/E3c conventions: exact two-sided McNemar on paired discordant
rows, query-level paired bootstrap 95% CI, episode-cluster pooled bootstrap 95% CI (N_BOOT=4000,
seed 1234); Holm adjustment within each pre-registered family.

**Assimilation curve** (pre-registered checkpoints; in-training probe stored in `train.json`):
fast steps `(25, 50, 100, 150, 200, 250, 300)`; mid steps `(25, 50, 100, 250, 500, 1000, 2000,
3000, 4000, 4883)`. At each checkpoint: exact active-store `slow_only_prior`, `fast_only`, `true`
on the 128-episode assimilation probe (`schema_probe[:128]`, `violation_probe[:128]`) + exact
active-store `slow_only_prior` on all arrived retention block probes; plus a diagnostic
within-simulator sweep (value-code readout accuracy) for all 10 policy stores. Early checkpoint
for S2: fast step 100 (≥800 episodes), mid step 1000 (8,000 episodes).

**Family S — schema acceleration (Holm m = 2; PRIMARY vs `e5-cross-inconsistent`; superiority,
≥ 25% informative floor (2× chance))**:
- **S1 — schema transfer (steady state)**: `schema_probe` `slow_only_prior` (final) diff > 0,
  both 95% CIs lower > 0, exact McNemar Holm p < .05, PRIMARY accuracy ≥ 25%.
- **S2 — assimilation speed (early)**: `schema_probe[:128]` `slow_only_prior` at the early
  checkpoint (fast 100 / mid 1000), same criteria and floor.
  Curves and steps-to-criterion (first checkpoint ≥ 25% / 50% / 75%) reported for all arms.
  Schema effect on old-episode retention (consistent vs inconsistent probes have different golds,
  so McNemar is not applicable): pooled final retention accuracy with independent episode-cluster
  bootstrap CI and Fisher exact p — **descriptive**.

**Family R — sleep replay & retention (Holm m = 2; PRIMARY vs `e5-replay-off`; identical stream
and probes → paired)**:
- **R1 — short-lag old-episode retention benefit of sleep replay**: for each pre-registered
  short-lag retention block b = (curve step − 2) (fast `(23, 48, 98, 148, 198, 248, 298)`, mid
  `(23, 48, 98, 248, 498, 998, 1998, 2998, 3998, 4881)`), take the exact `slow_only_prior` rows
  of block b at the first pre-registered curve checkpoint ≥ b+2 (two blocks after b arrived),
  pool across blocks; PRIMARY > off, both 95% CIs exclude 0, McNemar Holm p < .05, winner ≥ 25%
  floor.
- **R2 — sleep non-harm to new-episode schema recall (non-inferiority)**: `schema_probe`
  `slow_only_prior` (final) PRIMARY vs off, margin −2.0 pp; cleared iff point diff ≥ −2.0 pp and
  both 95% CIs lower > −2.0 pp and one-sided paired cluster-bootstrap NI p < .05 after Holm.

**Learnability gate (fast, pre-registered)**: at least one new arm simultaneously:
(i) `schema_probe` `true` ≥ 40% OR tail train answer CE (mean of last two logged steps) ≤ 1.60
nats; (ii) on `violation_probe`: `true` > `mask_key` (exact McNemar p < .05) AND `mask_key` ≤ 25%;
(iii) `violation_probe` `shuffled_memory` ≤ 25% AND `no_write` ≤ 25%; (iv) E5 no-state probe
`violation_probe` cue-lookup accuracy ≤ 20% (chance; schema-probe lookup is 1.0 by construct);
plus finite loss, completed run, valid tied weights. Gate passes → prepare/mark the exploratory
mid for the operator; fails → report `TASK_NOT_LEARNED_AT_FAST` honestly.

**Retention guard (per new arm, pre-registered; identical rule on either probe family)**: no
significant harm of the slow path over `fast_only` on `schema_probe` `true` (diff < 0 and McNemar
p < .05 is harm); controls at chance on `violation_probe` (`mask_key`, `no_write`,
`shuffled_memory`, `random_write` ≤ 25%); memory dependence (`true` > `shuffled_memory` and
`true` > `no_write`, McNemar p < .05, on `violation_probe`); schema specificity (`slow_only_prior`
on `violation_probe` ≤ 25% — the prior must not hallucinate a schema when there is none). In v2
`no_write`/`shuffled_memory` on `schema_probe` are also memory controls (no stream-wide schema
shortcut) and are reported; the memory-dependence rule stays on `violation_probe`. Healthy iff
all hold.

**Mid reading rules (pre-registered)**:
- `CROSS_EPISODE_CONSOLIDATION_AND_REPLAY_SUPPORTED` — S1 & S2 cleared, R1 & R2 cleared, retention
  guard healthy, gate passed → strongest systems-consolidation recipe for a later 6L port (no 6L
  growth without explicit approval).
- `CROSS_EPISODE_SCHEMA_SUPPORTED_REPLAY_NEUTRAL` — S1 & S2 cleared, R2 cleared (no harm), R1 not
  cleared (sleep replay neutral for short-lag retention), guard healthy (honest report).
- `REPLAY_OR_HOMEOSTASIS_HARM` — S1/S2 cleared but R2 not cleared (sleep replay/downscale harms
  new-episode schema recall); report honestly.
- `CROSS_EPISODE_SCHEMA_SUPPORTED_GUARD_UNHEALTHY` — S1/S2 cleared, R2 cleared, guard unhealthy.
- `NO_SCHEMA_ACCELERATION` — S1 or S2 not cleared (`consistent == inconsistent` or below floor →
  capture works only within episode / no schema acceleration); sub-labels
  `SCHEMA_STEADY_STATE_ONLY_NO_SPEEDUP` (S1 only) / `SCHEMA_EARLY_ONLY_FADED` (S2 only).
- `TASK_NOT_LEARNED_AT_FAST` / `TASK_NOT_LEARNED_AT_MID` if the gate fails.
- Fast reading: gate only (`LEARNABLE_RUN_MID` / `TASK_NOT_LEARNED_AT_FAST`); S/R families are
  descriptive at fast.

**Diagnostics (all arms)**: full condition tables on both probe families (NLL/token, engram
stats: `write_novelty`, `write_max_sim_pre`, `write_alloc_frac`, `bank_active`, overwrite counts,
read `s_max`, `read_gate`, `read_r_norm`, `slow_r_norm`, `slow_dir_r_cos`), key separation
(`write_key_pair_cos`, `bank_key_pair_cos`), capture/store diagnostics (`cap_tag_norm`,
`cap_w2_norm`, `tau_now_norm`, `slow_store_norm`, per-policy store norms), retention curve table,
assimilation curves, within-simulator replay-policy sweep table (schema/violation/retention,
prior/capture, all 10 policies), params (7,066,922; +280,106), analytic FLOPs/token (E3c engram
31,982 + replay 8 + consistency scoring 140 for the consistency policy), state floats (arm store
1,024 + replay buffer 22,272 + fixed basis 8,192; sweep replicas 10,240), VRAM, wall-clock.

**Falsification clauses (pre-registered)**: if cross-episode slow memory cannot exceed the
no-schema control / 25% floor (S1 or S2 fails) → record that capture works only within episode or
no schema acceleration; if sleep replay/downscale hurts (R2 fails) → record honestly; if neutral
(R1 fails, R2 passes) → record honestly; if both schema acceleration and replay benefit clear →
strongest consolidation recipe for a later 6L port, never auto-scaled.

## 6. Audit / leakage / invariants (pre-registered)

`plastic_8k_2l_e5.py audit` asserts: E3 layout constants unchanged; `block_mapping` is a
bijection (all 512 first block maps distinct, same-block episodes share the map); matched-pair
invariant across modes (dev 512 + first 1024 train: identical keys/query order/cue types/noise;
x differs only at value tokens; consistent mapping == block_mapping(idx//8); inconsistent mapping
a bijection; gold differs ≥ 99% of checked indices); train/dev episode-string overlap 0 over the
full mid prefix (39,064 train episodes per mode vs 512 dev, both modes); no-state probe (schema
lookup 1.0 by construct, violation lookup ≤ 0.20 chance); frozen v1 meta sha unchanged; parent
hashes E3, E3b, E3c, E3d unchanged; 20 read-only E3/E3b/E3c reference evals sha256 + expected
accuracies verified; gradient-path audit for all 4 new arms (slow-term-only CE → zero engram
parameter gradients; slow-term vs readout-cut gradients identical on every tensor; fast-term
grads nonzero; slow readout tensor `requires_grad=False`); capture bank invariance (bank
keys/vals/occ/util untouched by chunk 1, bitwise equal to E3c `capture-slow` at identical init;
eval never mutates stores or the replay buffer; training capture updates stores only and records
8 entries/episode); store / replay audit (sequential recurrence `EP_DECAY·S + eta·tau_now` matches
exactly; store persists across steps; sleep leaves `off` unchanged and changes every replay
policy; equal realized replay budget R=16 for all replay policies; `matched_deranged` differs
from uniform; sleep deterministic; no autograd in stores); init equality (all parameters bitwise
equal to E3 engram arm, common buffers equal, new E5 buffers zero).

## 7. Budgets, heat, rental and deliverables

- **fast** (pre-registered smoke/learnability gate): 300 steps × 4,096 = 1,228,800 tokens, warmup
  30, ckpt_every 100, log_every 25, curve steps `(25,50,100,150,200,250,300)`; all 4 new arms
  trained and evaluated; label `FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE`. Local RTX 3050, slices
  ≤ 170 s with cooling (`local_plastic_8k_2l_e5_run.sh`).
- **exploratory mid** (NOT pre-registered evidence): 4,883 steps × 4,096 = 20,000,768 tokens,
  warmup 300, ckpt_every 250, log_every 50, curve steps as above; isolated snapshot
  `runs/plastic_8k_2l_e5/exploratory_mid_snapshot/` (code copy + manifest with sha256 before any
  mid training; mid refuses to start unless the manifest matches the module sha). **No local mid**
  (heat policy); mid runs only on a rented 4090 by the user via `rental_e5_run.sh` +
  `dist/e5_rental_bundle.tgz` if the fast gate passes.
- **Deliverables**: this protocol, `plastic_8k_2l_e5.py`, `configs/plastic_8k_2l_e5.json`,
  `tests/test_plastic_8k_2l_e5.py`, `local_plastic_8k_2l_e5_run.sh`, `rental_e5_run.sh`,
  `build_e5_rental_bundle.sh` + `dist/e5_rental_bundle.tgz`, fast results
  `plastic_8k_2l_e5_results_fast.{json,md}`, README / readme_copy / PROJECT_INDEX sync, local
  commit of only E5 files. Parents E3/E3b/E3c/E3d modules, arms, results, frozen suites and
  checkpoints untouched; no push, no rent by the worker, no subagents, no docs/website edits.

## 8. Post-run notes (added AFTER runs; NOT part of the pre-registration)

- **v1 fast pilot (archived diagnostic, NOT evidence; `runs/plastic_8k_2l_e5/v1_pilot/`,
  gitignored):** the first fast smoke (300 steps, fixed stream-wide schema `SCHEMA_PERM`) passed
  the gate only via the inconsistent arm and revealed a design confound: the backbone LM
  memorized the fixed schema (schema_probe `true`/`fast_only`/`gateoff`/`slow_only_prior`/
  `shuffled_memory`/`no_write` all 100%, `wrong_value` 0%; violation_probe `true` = `fast_only`
  = 12.50% chance, i.e. the in-context fast engram path was never exercised), so the schema
  endpoints were backbone-driven and the memory controls could not separate schema from memory;
  retention was degenerate (all episodes share one mapping). Protocol revision v2 (block-scoped
  schema, §2) was pre-registered before any v2 training/eval; only v2 numbers count.
- **Fast v2 smoke (local RTX 3050, 2026-12-25; 4 new arms, 300 steps × 4,096 = 1,228,800 tokens;
  training slices ≤ 140 s, eval ~60 s/arm; label `FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE`):**
  learnability gate **PASSED** → `LEARNABLE_RUN_MID`; **all 4 arms learnable** (tail CE
  1.03–1.09; violation `true` 95.2–98.3% vs mask 12.5–13.0%, shuffled ≤ 0.7%, no_write
  12.5–12.9%; probe violation lookup 0.1289). Retention guard **healthy for all 4 arms**
  (true 100% = fast_only; violation controls at chance).
  - **Schema transfer (slow persistent store, block-scoped):** PRIMARY `e5-cross-consistent`
    `slow_only_prior` on schema_probe **87.89%** (slow_only 99.95%, true/fast_only 100%),
    uniform 89.67%, replay-off 87.50% vs schema control `e5-cross-inconsistent` **12.50%** =
    chance (its slow_only_prior on violation 13.23%). Memory-specific controls on both probes:
    mask_key 12.50%, no_write 12.50%, shuffled_memory 2.12%/0.37%, random_write 15.75%/12.65%,
    wrong_value 0.00%/0.71%, gateoff 12.50% — no stream-wide schema shortcut (v2); on
    violation_probe `true` 96.09%, `slow_only` 28.71% vs `slow_only_prior` 13.13%.
    **S1 +75.39 pp** (cluster CI [75.22, 75.59], task CI [74.05, 76.73], McNemar p≈0, Holm 0,
    cleared, ≥25% floor); **S2 (early step 100) 73.73% vs 6.15% = +67.58 pp** (CI [65.53, 69.53],
    Holm 0, cleared). Curve (PRIMARY schema prior): step 25 12.5% (task not yet learned at step
    25: fast_only/true also 12.5%), 50 50.7%, 100 73.7%, 150 53.4%, 200 100%, 250 100%, 300
    88.1% (final-block probe); inconsistent arm stays 0–25% at every checkpoint; violation prior
    stays 11.9–15.1% throughout. Within-simulator sweep (PRIMARY): final schema prior 0.875 all
    policies (recency/oldnew/deranged 1.0), violation prior ~0.13 (chance), retention mean prior
    ~20.6% for every policy at final (long-lag).
  - **Sleep replay / retention:** R1 short-lag old-episode retention (7 blocks: 23, 48, 98, 148,
    198, 248, 298; 448 rows, exact `slow_only_prior` 2 blocks after arrival): PRIMARY **16.74%**
    vs replay-off **12.72%** = **+4.02 pp** (cluster CI [2.23, 5.80], McNemar p=0.00091) but
    **below the pre-registered 25% floor → R1 NOT cleared**; R2 non-inferiority cleared
    (+0.39 pp, NI p=0.0005). Final long-lag retention (blocks 0..299) is ~12.5–25% for
    consistent arms (floor; last block b0299 = 87.5% prior / 100% capture) and 4.7–26.6% prior /
    36–48% capture for the inconsistent arm. Within-simulator sweep on the no-schema stream
    (`e5-cross-inconsistent`): old-block retention **capture** mean recency 0.515, surprise 0.514,
    utility 0.499, matched_deranged 0.493 vs off 0.469, oldnew 0.461, uniform 0.460, consistency
    0.444; nodecay variants lower (0.429–0.472) → homeostatic downscale helps old-block retention
    on the no-schema stream; consistency-priority rehearses the current store and is not a
    retention policy. Schema effect on retention (unpaired): consistent 20.68% vs inconsistent
    13.05% (+7.63 pp, CI [4.41, 11.40], Fisher p=2e-6) — descriptive.
  - **Honest reading at fast (descriptive only; endpoints read at mid):** cross-episode slow
    persistence + block-scoped schema transfer is large and clean (S1/S2 cleared by >65 pp with
    chance-level controls); sleep replay/homeostasis is **non-harmful** (R2 cleared) and
    **neutral-to-weak for retention** at the pre-registered floor (R1 below floor: consistency
    replay slightly beats replay-off on short-lag retention but both are near chance; on the
    no-schema stream recency/surprise replay + homeostatic downscale give the best old-block
    retention in the within-simulator sweep). If this persists at mid the pre-registered reading
    is `CROSS_EPISODE_SCHEMA_SUPPORTED_REPLAY_NEUTRAL`.
  - Diagnostics/mechanism: slow store norm (PRIMARY) ~0.13–0.50 with policy differences; capture
    per episode at boundary (`cap_tag_norm` ~0.06); store decays `EP_DECAY = 0.8825`/episode so
    within-block 8 consistent episodes reinforce the block map (~5.6× steady-state before sleep
    `×0.9`), then the next block's map takes over — the curves track this (prior high after the
    block, ~0.88–1.0 at checkpoints, chance when the probe map has never been seen). Efficiency:
    0 new parameters (7,066,922; +280,106), FLOPs/token 13,796,226 (consistency arms; replay +
    consistency scoring 148) / 13,796,086 (uniform/off), persistent store 1,024 floats + replay
    buffer 22,272 floats (+10,240 sweep replicas), VRAM ~322 MiB, train 63–66 s/arm at fast
    (inline curve probes ~5–7 s each), eval ~60–62 s/arm. Audit: pass (overlap 0, matched-pair
    invariant 1.0 gold-diff, block maps distinct, probe chance, frozen v1 meta sha, E3/E3b/E3c/E3d
    parent hashes, 20 read-only reference evals, gradient-path/capture/store-replay/init audits);
    23 CPU tests pass.
  - **Exploratory mid prepared for the operator (NOT run by the worker; no local mid):**
    `rental_e5_run.sh` + `build_e5_rental_bundle.sh` + `dist/e5_rental_bundle.tgz` (sha256 in
    `dist/e5_rental_bundle.sha256` and README; validated in an unpacked copy: refs ok 20 evals,
    audit ok, 23 tests OK, `snapshot-mid` writes the manifest). Operator command on a rented
    4090: `bash rental_e5_run.sh --budget mid --device cuda` (4,883 steps × 4,096 = 20,000,768
    tokens per arm × 4 arms; resumable 250-step checkpoints including the persistent store, all
    10 sweep stores and the replay buffer; `snapshot-mid` before training; full probes + plugs +
    retention + policy sweep + summarize; copy back the two mid results files,
    `exploratory_mid_snapshot/snapshot_manifest.json`, `evals/eval_e5-*.json`,
    `e5-*/train.json`, `e5-*/train_log.jsonl`). Mid remains
    `EXPLORATORY_MID_NOT_PREREGISTERED`; results recorded after the rental run.

