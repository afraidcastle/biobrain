# E7 — Learned working-memory state vs long-gap episodic consolidation (from-scratch 2L/8k associative carry testbed) — pre-registered protocol (card `t_ddb5987a`)

Parents (READ-ONLY, never modified): `plastic_8k_2l.py` (2L/8k skeleton, seed 20261224; `2l-p0`
plain and `2l-p1` dense fast-weight plastic arm definitions), `plastic_8k.py`, `plastic_8k_2l_e2.py`,
`plastic_8k_2l_e2c.py` (stats helpers), `plastic_8k_2l_e3.py` (E3 taskbed symbol table / training
conventions; card `t_ae000ebd`), `plastic_8k_2l_e3b.py`, `plastic_8k_2l_e3c.py`, `plastic_8k_2l_e3d.py`
(card `t_383c9c26`), `plastic_8k_2l_e4.py` (card `t_9ed5e777`), `plastic_8k_2l_e5.py` (card
`t_16687479`), `plastic_8k_2l_e6.py` + `configs/plastic_8k_2l_e6.json` + `plastic_8k_2l_e6_protocol.md`
(card `t_b8deb988`), `neuroscience_memory_review.md` §4/§6 (working memory is a separate
state-like/synaptic system; judge the fast-weight side-path first on **near-term recall/state-use**
where mid 2L `p1-replace` got 1/232 and generic `p2-replace` 8/232 at 20M). This addendum describes
**only E7**.

Status: every constant, module, write/read rule, arm, budget, endpoint, floor, Holm family, gate and
verdict rule below is fixed in `plastic_8k_2l_e7.py` + `configs/plastic_8k_2l_e7.json` **before any
fast or exploratory-mid training or evaluation**. E7 is an **isolated add-on**: it imports the E3 /
E2 / 2L parent modules read-only, keeps `runs/plastic_8k_2l_e7/` as its own artifact root, and does
not modify parent modules/configs/protocols, old arms, old checkpoints, old results/eval JSONs or
frozen suites. Fast work is local only; no rental spend by the worker, no push, no subagents, no
docs/website edits outside README/readme_copy/PROJECT_INDEX sync. **No text data is used** (no
corpus/dev/v1/v2 tasks, no frozen ruler, no text NTP); frozen v1/v2 task files are never opened
(read-only meta sha `013f9f75d411f01f` is part of audit).

**Pre-registered novelty / what is different from E3–E6.** E3–E6 (and the prior positive
`working_memory.py` / `memory_state.py` readout results, which were on a *frozen* cortex/readout)
never ran a **from-scratch** test that separates a **learned in-model working-memory state**
(near-term carry) from **long-gap episodic consolidation**. E7 is that test, on a new synthetic 2L/8k
associative-carry taskbed: associative facts in chunk 0, queries at two pre-registered delays
(near-term carry <= 32 tokens; long-gap 241–276 tokens, across the chunk boundary), with
distractor/interference and no-fact controls. E7 trains every arm from scratch on the same stream
(no frozen suite, no text) and pre-registers a **near-term primary endpoint first**.

Because E7 introduces a new taskbed stream (E3/E6 streams contain no near-term queries), the
**reused parent definitions `2l-p0` (plain, no memory) and `2l-p1` (dense fast-weight plastic pair,
`plastic_8k_2l.FastWeightLayer` bio fill after both blocks)** are trained from scratch on the E7
stream under the identical budget/seed and serve as the matched plain / dense-fast-weight reference
arms (`REUSED_PARENT_DEF`, exactly the E3 convention). No E3/E6 checkpoint or eval is retrained,
reused or modified.

## 1. Taskbed (new; synthetic; seed 20261224; no text)

512 tokens = 2 chunks of 256 (ctx 256, learned absolute positions restarting per chunk, tied
embeddings, from scratch, seed 20261224, 8 episodes/step = 4,096 tokens/step). Symbols: E3's exact
disjoint id table inside vocab 8192 — keys `6000..6007`, values `6100..6107`, filler 6200, write
mark 6300, cue mark 6301, ask mark 6302, mask-partial 6303, sentinel 6304.

**Chunk 0 (global pos 0..255):**
- pos 0: `WRITE_MARK`.
- pos 1..16: 8 **target facts** `[K_i, V_i]` (pair `i` key at `1+2i`, value at `2+2i`); `K_i` is a
  fresh per-episode permutation of the 8 key symbols and `V_i` a fresh per-episode **permutation of
  the 8 value symbols** (all distinct, one-to-one fresh mapping per episode — so no "copy the
  most-recent / any other pair's value" shortcut above chance).
- pos 17..20: **distractor tokens** `[DV0, FILL, DV1, FILL]`, `DV0/DV1` uniform from the value
  symbols. They are value tokens *not* preceded by a key symbol, so the content-triggered write
  rule never writes them, but a "copy the most recent value token" heuristic now predicts a
  distractor (near-query gold is never the most recent value token in general).
- pos 21..44: 8 **near-term working-memory queries**, one triple `[CUE_MARK, K, SENT]` per slot
  `j = 0..7` at `q0 = 21 + 3j` (loss/supervision position = key position `22 + 3j`; answer emitted
  at the key position, the sentinel follows in the input so the gold value is never in the input at
  a query). Query order `near_pairs[j]` = per-episode deterministic rng permutation of the 8 pairs
  **with rejection** until every near gap (key position − pair value position)
  `20 + 3j − 2i <= NEAR_GAP_MAX = 32` for all slots (fallback identity; realized gaps are
  **6..32 tokens**, logged). Other pairs written between a fact and its near query give
  interference; all 8 facts compete in the state/bank.
- pos 45..255: filler.

**Chunk 1 (global pos 256..511):**
- pos 256..279: 8 **long-gap episodic queries** `[CUE_MARK, K, SENT]` at `q0 = 256 + 3j` (answer
  position `257 + 3j`; local `1 + 3j`), query order `far_pairs[j]` = per-episode full permutation.
  Long-gap = key position − pair value position `= 255 + 3j − 2i` in **241..276 tokens** (min 241 =
  E3 `GAP_DISTANCE`; crosses the chunk boundary, and chunk 1 contains **zero value-symbol tokens**,
  so a long-gap query is impossible without a state carried across the chunk boundary).
- pos 280..511: filler.

**Supervision / objective (identical for every arm).** 16 answer tokens per episode (8 near + 8 far)
x 8 episodes = **128 supervised tokens per step**; loss = pooled mean CE over all 128 answer tokens
(near and far weighted equally — no per-delay re-weighting). Cue mixture per query in training:
`true` 0.70 / `noisy_key` 0.15 / `mask_key` 0.15 (as E3; `noisy_key` = another key symbol, gold
unchanged). Optimizer/objective identical to E3: AdamW lr 5e-4 -> 5e-5 cosine with linear warmup,
betas (0.9, 0.95), wd 0.1, grad clip 1.0, bf16 autocast on CUDA, fp32 inside the state module; no
separation anchor, no replay loss, no text NTP; identical data order for every arm.

**Dev evaluation (identical for every arm):** 512 dev episodes, 16 queries each -> 8,192 query rows
(4,096 near + 4,096 far), 512 episode clusters; top-1 associative recall (chance **12.5%**) and
NLL/token, reported separately for **near** and **far** (plus pooled). Conditions: `true`,
`noisy_key`, `mask_key`, `shuffled_memory` (write values cyclically deranged), `random_write`
(write values re-drawn uniformly), `no_write` (**no-fact control**: write phase + distractors
replaced by filler so no gold value is in context), `wrong_value` (same `true` forward, gold
cyclically permuted within near and within far).

## 2. Learned working-memory state module (`WMStateLayer`, add-on after the 2 plain blocks, before `ln_f`)

All new arms use the unmodified 2L/8k plain skeleton (d_model 384, 2 layers, 6 heads, ctx 256, vocab
8192, d_ff 1536, tied embeddings) and append one `WMStateLayer` (the plain and dense parent arms
append nothing / their own `FastWeightLayer`). The add-on is **learned from scratch** (gradients
flow through it; nothing is detached; no new data, no oracle cue, no gold/label access).

- Encoders (content-addressed, function of the token id only so write and read keys match):
  `k_t = normalize(W_k LN_k(emb(ids_t)))` in R^dk, `v_t = normalize(W_v LN_v(emb(ids_t)))` in
  R^dv (`emb` = the tied token embedding; `dk = 64`, `dv = 32`).
- **Write trigger (content-triggered, no oracle cue):** `write_mask_t = 1[ids_t is a value symbol
  and ids_{t-1} is a key symbol]` — exactly the E3 content-triggered write; on this taskbed it
  fires only at the 8 pair-value positions (2, 4, ..., 16), never on the distractor values or the
  query/triples. At a write position the stored key is the *preceding* key token and the stored
  value is the current value token: `outer_t = k(ids_{t-1}) ⊗ v(ids_t)`.
- **Gated linear recurrence (per-token learned gates from the backbone hidden `h_t`):** a 2-layer
  MLP `gate_mlp(h_t) -> (a_lam, a_eta)` (384 -> 16 -> 2, Tanh, weight init N(0, 0.05), bias_lam
  init logit(0.99), bias_eta init 0) gives `lam_t = sigmoid(a_lam_t)` (decay) and
  `eta_t = sigmoid(a_eta_t)` (write gain); a read gate `rg_t = sigmoid(w_r · h_t + b_r)` (384 -> 1,
  weight init N(0, 0.05), bias 0). State `S` in R^{dk x dv} (start of episode: zeros), carried
  across the chunk boundary:
  `S_t = lam_t * S_{t-1} + write_mask_t * eta_t * outer_t`,
  read at key-token positions from the **pre-update** state: `r_t = k_t^T S_{t-1}` in R^dv
  (k_t = key code of the current key token), readout
  `out_t = read_amp * w_out(rg_t * r_t)` at key positions (zero elsewhere), `x_out = x + out`
  (`w_out`: dv -> 384, init N(0, 0.01); `read_amp` scalar init 0.1).
  Implementation: the recurrence is evaluated in the mathematically equivalent vectorized
  within-chunk form (`r_t = exp(L_t) k_t^T S_init + sum_{s<t} exp(L_t - cs_s) (k_t·k_s) eta_s
  write_s v_s`, with cumulative log-decay `cs`, `L_t = cs_{t-1}`), exact fp32.
- **Added parameters (gated, full size):** ln_k 768 + ln_v 768 + w_k 24,576 + w_v 12,288 +
  w_out 12,288 + read_amp 1 + gate_mlp 6,194 + read_gate 385 = **57,268** -> total **6,844,084**
  (plain `2l-p0` 6,786,816; +0.84% params). Persistent state floats per episode: dk*dv = **2,048**
  (dk=64, dv=32).
- **Analytic added FLOPs/token** (algorithmic counts amortized over the 512-token episode: 32 key
  encodings + 8 value encodings + per-token gates + per-token state update + 24 reads): **22,016**.
  (The vectorized T x T within-chunk implementation is speed-equivalent math; its extra
  implementation score cost is reported separately, not used for the algorithmic comparison.)

### 2.1 Arms (3 new <= 4; 2 reused-definition parents trained fresh on the same E7 stream)

- `e7-wm-state` (**PRIMARY**): plain skeleton + gated `WMStateLayer` (variant `gated`; dk=64, dv=32;
  above). Learned decay + write + read gates, learned encoders, learned readout; 57,268 added
  params; 2,048 state floats.
- `e7-wm-state-wide` (**parameter-matched wide ungated-state control**): same skeleton + same
  encoders/readout **without learned gates** — fixed `lam_t = 1`, `eta_t = 1`, `rg_t = 1` (generic
  additive linear-recurrent state; no gate MLP, no read gate), state rank widened to
  `dk = 81` so added params = **57,217** vs 57,268 (difference -51 = -0.09%, pre-registered
  parameter-match tolerance 0.1%; dv = 32, state floats 2,592). Separates raw state capacity from
  the specific learned gating rule.
- `e7-wm-state-zero` (**matched zero-state control**): identical module/params to `e7-wm-state`
  (gate MLP + read gate constructed, **57,268** params) but the state path is forced off in
  training and eval (no writes, readout 0) -> the forward pass equals the plain `2l-p0` forward
  bitwise at identical init (audited); controls for extra parameters/compute alone.
- `2l-p0` (**plain parent, REUSED_PARENT_DEF, trained fresh on the E7 stream**): 2L/8k plain
  skeleton, 6,786,816 params, 0 state floats; the no-memory reference.
- `2l-p1` (**dense fast-weight parent, REUSED_PARENT_DEF, trained fresh on the E7 stream**): 2L/8k
  skeleton + parent `FastWeightLayer` bio fill after both blocks (4 heads x 64x64, 787,984 added
  params, 7,574,800 total; 2x2x4x64x64 = 65,536 fast-state floats) — the "dense plastic /
  generic fast-weight" comparator. Eval plug `chunkreset` (state reset at the chunk boundary, E2c
  `stateoff` convention).

**Eval plugs (same checkpoint, `true` episodes):** `stateoff` (`flags={"wm":"off"}`: state path
fully disabled -> backbone-only readout), `gateoff` (`flags={"wm":"gateoff"}`: `lam=eta=rg=1`,
i.e. the trained encoders/readout run ungated — isolates learned gating at eval), `chunkreset`
(state reset to zero at the start of chunk 1 — isolates cross-chunk carry; also applied to
`2l-p1`). Plug availability is pre-registered per arm: `e7-wm-state` (stateoff, gateoff,
chunkreset), `e7-wm-state-wide` (stateoff, chunkreset), `e7-wm-state-zero` (stateoff),
`2l-p1` (chunkreset), `2l-p0` (none). **Cross-episode interference diagnostic `carry_prev`**
(WM arms): the episode's initial state is the final state of the preceding dev episode (fresh key
mapping per episode -> stale values for the same key symbols), reported near and far.

## 3. Pre-registered endpoints, families and falsification

Statistics identical to E3/E6: exact two-sided McNemar on paired discordant rows; 512-episode
cluster bootstrap pooled 95% CI and query-level paired bootstrap 95% CI (N_BOOT=4000, seed 1234);
Holm correction within each pre-registered family.

**PRIMARY co-primary family (Holm m = 4; arm `e7-wm-state`; condition `true`, subset `near` =
near-term working-memory carry top-1, 4,096 paired rows):**
- **E-A**: `e7-wm-state` > plain `2l-p0` (no-memory parent).
- **E-B**: `e7-wm-state` > dense fast-weight parent `2l-p1`.
- **E-C**: `e7-wm-state` > `e7-wm-state-wide` (parameter-matched wide ungated-state control).
- **E-D**: `e7-wm-state` > `e7-wm-state-zero` (matched zero-state control).
Each cleared ("informative gain") iff diff > 0, **both** 95% CIs exclude 0, exact two-sided
McNemar Holm-adjusted p < .05 within m=4, **and** the candidate near-term top-1 >= 25% (2x chance
informative floor).

**Pre-registered secondary family — long-gap episodic recall (Holm m = 3; subset `far`, 4,096
paired rows):**
- **F-A**: `e7-wm-state` > `2l-p0`; **F-B**: `e7-wm-state` > `2l-p1`; **F-C**: `e7-wm-state` >
  `e7-wm-state-zero`. Same clearing rule (diff > 0, both CIs exclude 0, McNemar Holm p < .05,
  candidate far top-1 >= 25%).

**Pre-registered state-use diagnostics (within-checkpoint, descriptive):** primary `true` vs
`stateoff` on `near` and on `far`; `true` vs `gateoff` on near/far; `true` vs `chunkreset` on
near/far (near must be an exact 0-diff tie — chunk 0 logits are unaffected by chunk-1 state);
`true` vs `carry_prev` on near/far; same for `e7-wm-state-wide`. These answer "does turning the
state off change near-term only, or both delays?".

**Pre-registered falsification / reading rules (mid only; fast is gate-only):**
- `WM_STATE_NEAR_TERM_ONLY_DISSOCIATION` — E-A..E-D all cleared (informative) AND long-gap
  (`e7-wm-state` `true` far top-1) below the 25% informative floor (pre-registered far-floor
  condition: far top-1 < 0.25 OR F-C not cleared). Predicted working-memory-vs-consolidation
  dissociation; report honestly, **no generalisation claim**.
- `WM_STATE_NEAR_AND_LONG_GAP_SUPPORTED` — E-A..E-D all cleared AND far top-1 >= 25% AND F-C
  cleared (the learned state also carries long-gap; the dissociation is *not* observed).
- `WM_STATE_NEAR_AND_LONG_GAP_ABOVE_FLOOR_UNCLEARED` — E-A..E-D all cleared, far >= 25% but F-C
  not cleared.
- `CAPACITY_NOT_STATE_MECHANISM` — E-A and E-B cleared but E-C and/or E-D not cleared (the gain
  only matches a width/param control -> capacity, not the state mechanism; record negative, do
  not claim a working-memory mechanism).
- `WM_STATE_PARTIAL_PARENT_CONTRAST` — exactly one of E-A/E-B cleared (partial).
- `NO_WM_STATE_GAIN_NEGATIVE` — neither E-A nor E-B cleared (no near-term improvement over
  plain/fast-weight parents; record negative, no mechanism claim).
- `WM_STATE_HARM_NEAR_TERM` — primary near-term top-1 below `2l-p0` or `e7-wm-state-zero` with
  McNemar p < .05 and CI excluding 0 (harm supersedes).
- Retention guard unhealthy suffix `_RETENTION_GUARD_UNHEALTHY` if the guard (below) fails.
- Fast: `LEARNABLE_RUN_MID` / `TASK_NOT_LEARNED_AT_FAST` (gate only; all endpoints descriptive).

**Retention / selectivity guard (per arm):** `true` near > `shuffled_memory` near (McNemar
p < .05); `no_write` (no-fact) near <= 25%; `mask_key` near <= 25%; no significant harm vs plain
`2l-p0` and vs `e7-wm-state-zero` on `true` near (harm = diff < 0 with McNemar p < .05 and cluster
CI excluding 0). Healthy required for the top "supported"/"dissociation" readings.

**Fast learnability gate (pre-registered):** the task is learnable at fast iff (i) at least one
trained arm has dev `true` near top-1 >= 40% OR tail train answer CE (mean of last two logged
steps) <= 1.60 nats; (ii) for the best new state arm by `true` near top-1, dev `true` near >
`shuffled_memory` near with exact McNemar p < .05; (iii) that arm's `no_write` near top-1 <= 25%;
plus finite loss / valid tied weights. `plain_at_floor` (`2l-p0` `true` near <= 25%) is reported
as a pre-registered diagnostic, not a gate blocker (if plain attention itself learns near-term
carry, that is a legitimate result and the mid probe is still informative). If the gate passes ->
prepare/mark the exploratory mid for the operator; if it fails -> stop and report
`TASK_NOT_LEARNED_AT_FAST`.

## 4. Budgets, isolation, chunking and heat

- **fast** (pre-registered smoke/learnability gate): 300 steps x 4,096 = 1,228,800 tokens, warmup
  30, log_every 25, ckpt_every 100; all 5 arms (3 new + 2 reused-def parents) trained and
  evaluated; label `FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE`. Local RTX 3050, slices <= 150 s with
  cooling (`local_plastic_8k_2l_e7_run.sh`); GPU slices <= 170 s.
- **exploratory mid** (**NOT pre-registered evidence**, isolated snapshot only): 4,883 steps x
  4,096 = 20,000,768 tokens per arm, warmup 300, log_every 50, ckpt_every 250; label
  `EXPLORATORY_MID_NOT_PREREGISTERED`; 5 arms. **Do NOT run mid locally** (heat policy). Mid is
  created only in an isolated snapshot `runs/plastic_8k_2l_e7/exploratory_mid_snapshot/` (code copy
  + manifest with sha256 of module/protocol/config/parents + budget constants + label) written
  before any mid training; mid training refuses to start unless the manifest exists and matches
  the current module sha. Mid runs **only on a rented 4090 operated by the user** via
  `rental_e7_run.sh` + `dist/e7_rental_bundle.tgz` and only if the fast learnability gate passes.

## 5. Audit / leakage (pre-registered)

`plastic_8k_2l_e7.py audit` asserts: E7 layout constants (near slots 21..44, near loss 22..43, far
slots 256..279, far loss 257..278 -> local 1..22, 16 answer tokens/episode); all dev episodes
satisfy 6 <= near gap <= 32 and 241 <= far gap <= 276; exactly 8 content-triggered write positions
per episode (value positions 2..16) and no writes in chunk 1; chunk 1 contains zero value-symbol
tokens and near queries contain no gold value token in the input; train/dev episode streams disjoint
over the full mid prefix (39,064 train vs 512 dev, 0 identical 512-token episodes); **no-memory
probe at chance** (most-recent-value-token predictor, last-pair-value predictor, marginal predictor,
key-symbol lookup half-split, in-chunk order-2 Markov — all <= 2x chance on near and far); frozen v1
meta sha unchanged (`013f9f75d411f01f`, read-only meta check, no frozen task file opened); parent
module/config/protocol sha256 unchanged for E3, E3b, E3c, E3d, E4, E5, E6 and the 2L/E2/E2c/p8/
stats_conventions parents; analytic param/state/FLOPs accounting matches the built models for every
arm (incl. parameter match 57,217 vs 57,268 = -0.09%); **init equality** (all backbone keys of
`e7-wm-state`, `e7-wm-state-wide`, `e7-wm-state-zero` are bitwise equal to `2l-p0` at the same
seed); **gradient-path audit** per new arm (all state-module parameters receive non-zero gradients
in the gated/wide arms; the zero arm's state parameters get exactly zero/None gradient; backbone
gradients non-zero; `wm=off` forward is bitwise equal to the zero-variant/plain forward and gives
zero state-parameter gradients); **state mechanism audit** (8 writes in chunk 0, 0 in chunk 1;
state zero before the first write and non-zero at the near-query positions; read at key positions
only; `stateoff`/`gateoff` change logits for the gated arm; `chunkreset` leaves chunk-0 (near)
logits bitwise identical and changes chunk-1 (far) logits; gated `lam` is context-dependent
(std > 0) and strictly inside (0, 1); wide arm has `lam == 1` and `rg == 1`; zero arm state
identically zero; state shapes dk x dv); **training trajectory audit** (2 tiny AdamW steps:
`e7-wm-state-zero` is bitwise equal to `2l-p0` in logits and every parameter (incl. unused state
params unchanged); gated/wide diverge from plain (recorded max diff) and their state params change;
deterministic rebuild under the same seed).

## 6. Deliverables, commands, rental and no-harm boundaries

`plastic_8k_2l_e7.py` (`dump-config`, `layout`, `sanity`, `probe`, `audit`, `train`, `eval`,
`summarize`, `smoke`, `snapshot-mid`), `configs/plastic_8k_2l_e7.json`,
`tests/test_plastic_8k_2l_e7.py`, `local_plastic_8k_2l_e7_run.sh` (chunked <= 150 s runner,
resumable with cooling), `rental_e7_run.sh` + `build_e7_rental_bundle.sh` + `dist/e7_rental_bundle.tgz`
(validated: sanity + audit + tests inside the bundle), this protocol, results
`plastic_8k_2l_e7_results_fast.{json,md}` (and `..._mid.{json,md}` only after the operator's rental
mid run), artifacts under `runs/plastic_8k_2l_e7/` (audit, probe, sanity, smoke, fast/,
exploratory_mid_snapshot/), README / readme_copy / PROJECT_INDEX sync, local commit of only E7
files. No push, no rent by the worker, no local mid, no subagents, no website/docs edits; parents
E3/E3b/E3c/E3d/E4/E5/E6/frozen suites/checkpoints untouched.

## 7. Post-run notes (added AFTER runs; NOT part of the pre-registration)

- **Fast pre-registered smoke run (local RTX 3050, 2026-12-25; 5 arms = 3 new + 2 reused-def
  parents; 300 steps x 4,096 = 1,228,800 tokens per arm; single training slice per arm 9.4-21.1 s,
  evals 3.9-10.2 s/arm, peak VRAM 367-701 MiB; label `FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE`):**
  pre-registered gate **PASSED** -> `LEARNABLE_RUN_MID`. Both new state arms are learnable
  (`e7-wm-state`: tail train CE 1.0605, dev `true` near 100.00% / far 100.00%; `e7-wm-state-wide`:
  tail CE 1.0521, 100.00% / 100.00%; `no_write` near 12.45-12.62%, `mask_key` near 12.50-12.62%);
  the parents are at floor (`2l-p0` plain `true` near 12.38% / far 11.87%, tail CE 2.0815; `2l-p1`
  dense-fast-weight 12.06% / 12.48%, tail CE 2.0802 -> `plain_at_floor = True`); the matched
  zero-state arm `e7-wm-state-zero` is exactly the plain arm (12.38% / 11.87%, tail CE 2.0815).
  Fast readings are descriptive only; endpoints are read at mid.
  - **Sanity / control behaviour at fast:** `stateoff` on `e7-wm-state` and on `e7-wm-state-wide`
    returns 12.50% / 12.50% (state path off = backbone-only readout at chance on the same
    checkpoint; true vs stateoff = +87.50 pp both delays, p≈0). `chunkreset` leaves near at
    100.00% and drops far from 100.00% to 12.50% (true vs chunkreset far = +87.50 pp; near diff
    0.00 pp exact tie) -> long-gap recall depends on the state carried across the chunk boundary.
    `noisy_key` and `shuffled_memory` are 0.00% / 0.00% on both state arms (the model confidently
    follows the cue / stored deranged value, which is never the gold) vs 12-13% at-chance for the
    parents; `random_write` 13.1% / 13.2%; `wrong_value` 0.00% / 0.00%; `no_write` 12.45-12.62%.
  - **Primary family at fast (descriptive only, NOT evidence):** E-A `e7-wm-state` vs `2l-p0`
    near **+87.62 pp** (cluster CI [+86.79, +88.48], task CI [+86.60, +88.65], McNemar p≈0, Holm
    p≈0 -> cleared/informative); E-B vs `2l-p1` **+87.94 pp** ([+87.21, +88.70], p≈0, cleared);
    E-D vs `e7-wm-state-zero` **+87.62 pp** (cleared); **E-C vs `e7-wm-state-wide` +0.00 pp**
    (both arms 100.00% near / 100.00% far; CI [0.00, 0.00], McNemar p=1 -> NOT cleared). Far
    family: F-A +88.13 pp, F-B +87.52 pp, F-C +88.13 pp (all descriptive). So at the 1.23M-token
    fast smoke the gated state and the parameter-matched wide **ungated** state are
    indistinguishable on the pre-registered clean-task endpoints (both saturate) -> the
    pre-registered mid reading `CAPACITY_NOT_STATE_MECHANISM` is a live possibility and will be
    reported honestly if it holds at mid; no working-memory-mechanism claim is made from fast.
  - **State-use / gating diagnostics at fast (descriptive):** realized gated statistics at eval
    (`true`): `lam_write` 0.499, `lam_nonwrite` 0.998, `eta_write` 0.425, read gate 0.849,
    `read_amp` 0.182, `lam_std` 1.7e-4 (the learned gate is almost position-class-specific: it
    learned to decay/reset at the 8 write positions and to persist elsewhere). Cross-episode
    interference diagnostic `carry_prev`: gated near 100.00% / far 99.88% (true vs carry_prev far
    +0.12 pp, p=0.06 ns) vs wide near 55.81% / far 56.59% (true vs carry_prev +44.19 / +43.41 pp,
    p≈0) — the learned write-gate clears the stale previous-episode state within the write block
    whereas the ungated state accumulates it. The `gateoff` plug on the gated checkpoint (lam=eta=
    rg=1) gives 100.00% both delays with lower NLL (0.101 / 0.033) than the default gated path
    (0.259 / 0.315): at fast the learned gates are not yet likelihood-better than ungated on the
    clean task; their observed effect is interference control, not clean-task gain.
  - **Retention guard at fast:** healthy for `e7-wm-state` and `e7-wm-state-wide` (true near >
    shuffled near, p≈0; no_write near <=25%; mask near <=25%; no harm vs plain/zero). The plain
    parents and the zero arm report `healthy=False` only because at chance `true == shuffled`.
  - **Efficiency:** added params 57,268 (gated and zero; totals 6,844,084) / 57,217 (wide; total
    6,844,033; difference -51 = -0.09% within the 0.1% match tolerance); added analytic
    FLOPs/token 22,016 (gated), 10,851 (wide), 0 (zero; unused params); state floats/episode
    2,048 / 2,592 / 0; dense parent `2l-p1` 787,984 added params, 32,768 fast-state floats,
    2,490,368 plastic FLOPs/token.
  - **Audit:** pass — layout (`near_gap` 6..32, `far_gap` 241..276, 8 content-triggered writes at
    value positions 2..16, zero writes in chunk 1, zero value tokens in chunk 1, no gold value at
    a query key, distractor value tokens not preceded by a key), 0 train/dev overlap over the full
    mid prefix (39,064 train vs 512 dev), no-memory probe at chance (marginal 0.125, latest-value
    predictor near/far 0.125, last-pair-value 0.125, key lookup 0.1338, order-2 Markov 0.1338 <=
    0.25 = 2x chance), frozen v1 meta sha unchanged (`013f9f75d411f01f`), all parent hashes
    unchanged (E3, E3b, E3c, E3d, E4, E5, E6 + p8/2L/E2/E2c/stats), analytic params == built
    models for all 5 arms, init equality (all backbone keys of the three WM arms bitwise equal to
    `2l-p0` at the same seed), gradient-path audit (gated: all 14 state parameters incl. gate_mlp
    and read_gate receive non-zero gradients; wide: all 8; zero: exactly zero; `wm=off` forward
    bitwise equal to the zero variant/plain and gives zero state-parameter gradients), state
    mechanism audit (8 writes chunk 0 / 0 chunk 1, state zero before the first write, non-zero
    after, `lam` in (0,1) and context-dependent, `chunkreset` near diff exactly 0.0 and far diff
    > 0, `stateoff` changes near and far logits, `gateoff` changes logits, wide constants exactly
    1, zero state identically zero and bitwise equal to plain), training trajectory audit
    (`e7-wm-state-zero` bitwise equal to `2l-p0` in every parameter and in logits after 2 AdamW
    steps; gated/wide diverge and their state parameters change; deterministic rebuild), 29 CPU
    tests pass.
- **Exploratory mid prepared for the operator (NOT run by the worker; no local mid):**
  `rental_e7_run.sh` + `build_e7_rental_bundle.sh` + `dist/e7_rental_bundle.tgz` (sha256 recorded
  in `dist/e7_rental_bundle.sha256`, README and PROJECT_INDEX; validated in an unpacked copy:
  sanity ok, audit ok, 29 CPU tests ok, `snapshot-mid` wrote the isolated snapshot manifest;
  bundle contains the read-only parents p8/2L/E2/E2c/E3/E3b/E3c/E3d/E4/E5/E6 + their configs and
  protocols + the E7 config/protocol/tests + frozen meta). Operator command on a rented 4090:
  `bash rental_e7_run.sh --budget mid --device cuda` (4,883 steps x 4,096 = 20,000,768 tokens per
  arm x 5 arms, resumable 250-step checkpoints, `snapshot-mid` before training, all
  conditions/plugs + `carry_prev` + summarize; copy back the two mid results files,
  `exploratory_mid_snapshot/snapshot_manifest.json`, `evals/*.json`, `*/train.json`,
  `*/train_log.jsonl`). Mid remains `EXPLORATORY_MID_NOT_PREREGISTERED`; reading rules, Holm
  families and falsification clauses are unchanged. Mid results are recorded after the rental run.
- **File-sha note (transparency):** `/audit_2l_e7.json` `own_files_sha256` records module
  50412c86…, config 0b35694f…, and protocol ce81e9af… (the pre-notes protocol text). These
  post-run notes were appended after the fast run and after the audit; the mid snapshot manifest
  (written at operator time) records the post-notes protocol sha. The fast-run checkpoints were
  produced by the final module sha 50412c86… (the two fast runs shown above, before and after the
  snapshot-mid manifest helper fix, gave identical endpoint numbers; the fix touched only
  `snapshot-mid` hashing, not model/training/eval code).
