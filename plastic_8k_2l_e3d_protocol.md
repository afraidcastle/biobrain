# E3d — Capture-signal ablation: explicit boundary vs write novelty vs prediction error vs utility vs matched-density random capture on the E3c taskbed — pre-registered protocol (card `t_383c9c26`)

Parents (READ-ONLY, never modified): `plastic_8k_2l_e3c.py` + `configs/plastic_8k_2l_e3c.json` +
`plastic_8k_2l_e3c_protocol.md` (card `t_c4f1e540`, E3c, commit `b1be983`), `plastic_8k_2l_e3b.py`
(card `t_ec1f5139`, E3b, `4c30ba2`/`dcad941`), `plastic_8k_2l_e3.py` (card `t_ae000ebd`, E3,
`1fa89f1`), `plastic_8k_2l_e4.py` (card `t_9ed5e777`, E4, `63efa46`; tag/capture rule donor),
`plastic_8k_2l_protocol.md` (card `t_247094ac`, 2L/8k skeleton, seed 20261224), E3c exploratory mid
results `_archive/remote_e3c_20261225/plastic_8k_2l_e3c_results_mid.{json,md}` and
`neuroscience_memory_review.md` §4/§6. This addendum only describes **E3d**.

Status: every constant, mechanism, arm, budget, endpoint, bar, calibration and verdict rule below
is fixed in `plastic_8k_2l_e3d.py` + `configs/plastic_8k_2l_e3d.json` **before any fast or
exploratory-mid training or evaluation**. E3d is an isolated add-on: it imports the E3c module
read-only and reuses the E3c/E3b/E3 modules as read-only parents. Parent modules/configs/protocols,
old arms, old checkpoints, all E3/E3b/E3c/E4 results and eval JSONs and frozen suites are **not
modified**; E3d lives in a new module with artifacts under `runs/plastic_8k_2l_e3d/`. Fast work is
local only; no rental spend by the worker, no push, no subagents, no docs/website edits outside
README/readme_copy/PROJECT_INDEX sync. **No text data is used** (no corpus/dev/v1/v2 tasks, no frozen
ruler, no text NTP in the mix); frozen v1/v2 task files are never opened (a read-only meta sha check
is part of audit). E3/E3b/E3c reference arms are reused **read-only** from their runs/archive dirs
(sha256 + expected accuracies recorded and checked in `refs`/audit); they are not retrained.

## 1. Why E3d (what E3c did and did not test)

E3c exploratory mid (20M tokens, single seed, exploratory; reading `CAPTURE_SEPARATION_SUPPORTED`)
replaced E3's inner replay with an E4 tag/capture cascade into a rank-16 slow adapter `w2` plus an
isolated unit-amplitude slow readout, at **0 new parameters** (7,066,922 total, +280,106 added). On
the 2L/8k synthetic associative-recall taskbed (chance 12.5%):

| E3c mid arm (read-only) | capture signal | `true` | `slow_only` |
|---|---|---|---|
| `e3c-capture-slow` (PRIMARY boundary) | hand boundary at write→read phase boundary (global pos 256) | 99.93% | 91.21% |
| `e3c-capture-learned` (SECONDARY) | endogenous write novelty `n_t = clamp(1 - max_sim_pre, 0.05, 1) >= 0.5` per write event | 99.68% | 93.26% |
| `e3c-capture-off` (CONTROL) | `S_t ≡ 0` (transfer ablated) | 100.00% | 12.43% |
| `e3-engram-matched` (E3 matched control) | — | 100.00% | 12.60% |
| `e3b-replay-detach` (E3b comparator) | — | 100.00% | 12.52% |

The review (§4/§6) argues that a modulatory encoding/capture gate needs a
surprise/prediction-error/utility/reward/context signal, not a hand boundary event or a scalar
`q·k`/novelty scalar. On the E3c taskbed the write-novelty signal is in fact nearly saturated:
`write_novelty` is 0.997 at mid and `n_captures` = all 8 writes/episode at fast/mid (novelty ≈ 1 for
every write because keys are distinct per episode), so `e3c-capture-learned` is effectively
"capture every write". The boundary arm is a hand event; the novelty arm is a density-1 scalar with
almost no variance. **E3d tests which capture signal drives slow consolidation on the identical E3c
taskbed (same bank/taskbed/stream/init/params/budgets; 2L/8k skeleton; seed 20261224; chance
12.5%)**, with a matched-density random capture negative control.

The E3c taskbed has **no objective write conflict/update structure** (fresh random key→value
mapping per episode, 8 distinct keys written once, values i.i.d. uniform over 8 symbols; all writes
are novel), so a raw write "conflict" PE is undefined. E3d therefore uses the **model's own
write-value prediction error** at the write event, explicitly defined and logged below, plus a
distinct per-write slow-basis utility, plus a matched-density random control.

## 2. New capture-signal arms (3 new; zero new parameters)

All new arms use the identical 2L/8k plain skeleton + E3 `EngramLayer` geometry + E3c cascade and
readout plumbing, same init stream (seed 20261224) and same bank/taskbed/stream/init/budgets as
E3c/E3: `N=32` slots, key `d_k=512` top-16 softplus+L2, value `d_v=64` L2, content-triggered
novelty write, top-2 cosine read K=3 cleanup, content-feature gate, fixed random rank-16 slow basis
`W1`, E4 tag/capture cascade (`tau_e=4`, `W=256`, `tau_slow=4096`, `kappa=4`, `theta=0.25`,
`eta_e=eta_capture=1.0`), isolated unit-amplitude slow readout
`r_slow = gate.detach() * normalize((q.detach() @ W1) @ w2) * 1.0`,
`out = F.linear(r_fast, W_out) + F.linear(r_slow, W_out.detach())`. All three add **0 new
parameters** (7,066,922 total, +280,106 added, identical state_dict keys to E3/E3c engram arms;
asserted in tests/audit). `_replay` is inherited and never called. No hand boundary marker is used
by any E3d arm.

**Capture semantics (identical to E3c `capture-learned`):** per-episode state has eligibility `e`
(16×64), intermediate tag `tau` (16×64), last-event times, token offset, pending flag and capture
counter. Each of the 8 engram write events (value token at global pos 2,4,…,16 preceded by a key
token) updates `e ← e·exp(−Δt/tau_e) + eta_e·(f ⊗ v)` with `f = k.detach() @ W1.detach()` and
`v` detached, then the saturating soft-threshold induction `g_ind = e·sigmoid(kappa·(|e| − theta))`,
then `tau ← tau·exp(−Δt/W) + g_ind`. For the E3d arms the cascade over the 8 write events of the
chunk is **replayed exactly** in order once the per-write capture mask `S_t ∈ {0,1}` is known
(the layer stores the detached per-write `g_ind`, `tg` and utility snapshots for the chunk): at each
write event `tau ← tau·exp(−Δt/W) + g_ind`; if `S_t = 1`: `w2 ← w2·exp(−Δt/tau_slow) +
eta_capture·tau_now`, the tag is consumed (`tau ← 0`), `t_w ← tg`, `n_captures += 1`. With
`S_t = 1` at all 8 writes this replay is **exactly equivalent** to E3c's `capture-learned` cascade
(bitwise test at init weights: `w2`, bank tensors and cascade states equal). The capture transfer
uses only detached tensors and leaves the fast bank `keys/vals/occ/util` bitwise unchanged.

### 2.1 `e3d-capture-pe` (PRIMARY) — relative write-value prediction error

Explicit definition (fixed before any run; no boundary marker; detached; no new parameters):

- At each write event (key token at position `t ∈ {1,3,…,15}` of chunk 0, value token at `t+1`),
  the model's **pre-write prediction** is the next-token distribution at position `t` of the LM
  before the engram side-path output is added: `logits_pre[t] = head(ln_f(x_pre[t]))` in fp32,
  where `x_pre` is the residual stream after the transformer blocks (equivalently the model's
  prediction with the engram readout disabled at that position). Enforced by construction: the
  prediction cannot depend on the write it is about to gate.
- Raw PE: `pe_raw_t = −log softmax(logits_pre[t])[v_t]` over the full 8,192 vocabulary (nats).
- **Relative PE (the capture signal):** `pe_rel_t = pe_raw_t − mean_{v ∈ VALUE_IDS}
  (−log softmax(logits_pre[t])[v])`, i.e. the excess negative log-likelihood of the written value
  token over the mean NLL of the 8 possible value symbols under the same prediction (nats;
  positive = the written value was more surprising than the model's value prior at that position).
  Rationale (pre-registered): the raw PE scale collapses from ≈9.0 nats at init (uniform over
  8,192 tokens) to ≈2.1 nats once the model learns the 8-symbol value alphabet (uniform over 8
  values = ln 8), so an absolute threshold calibrated on the train stream at init would decay to
  zero captures. The value-prior-centred relative PE is scale-free, stays O(0.3 nats) throughout
  training, and keeps the write-value prediction error as the signal. Both raw and relative PE are
  logged.
- **Capture event:** `S_t = 1[pe_rel_t >= TAU_PE]`, threshold calibrated on the **train stream only**
  at initialization: the deterministic median of `pe_rel` over the first 64 train episodes
  (8 batches × 8 episodes = 512 write events, train seed 20261224, episodes 0..63, init weights
  seed 20261224, no gradient step, no dev/eval data). Frozen constant:
  `TAU_PE = −0.02126455307006836` nats (calibrated capture fraction `p_cal_pe = 0.500`).

### 2.2 `e3d-capture-utility` (SECONDARY) — relative slow-basis slot utility

A utility/reward-like scalar distinct from raw write novelty (novelty ≈ 1 for all writes on this
taskbed; utility varies by content):

- **Slot utility:** `u_t = ||f_t||_2` where `f_t = k_t.detach() @ W1.detach()` is the rank-16 key
  feature that the capture transfer deposits into the slow adapter `w2` (the write's energy /
  addressability in the rank-16 slow basis; the value codes are unit-norm so `||f ⊗ v|| = ||f||`).
  It is a per-write content quantity (key symbol → slow-basis projection), distinct from write
  novelty (max key similarity), from PE (value-token prior surprisal) and from the fast read.
- **Relative utility (the capture signal):** `u_rel_t = u_t − (1/8)·Σ_j u_j` over the episode's 8
  write events (scale-free across training; the absolute norm drifts with the learned key encoder).
- **Capture event:** `S_t = 1[u_rel_t >= TAU_UTIL]`, threshold calibrated on the same train-stream
  calibration set at init: frozen constant `TAU_UTIL = −0.0026026107370853424`
  (calibrated capture fraction `p_cal_util = 0.500`).

### 2.3 `e3d-capture-random` (CONTROL) — matched-density random capture

Negative control for event timing/gating: capture events are a **uniform random subset of the
episode's 8 write events with exactly k = 4 captures per episode** (density 0.500), matched to the
primary arm's calibrated capture density `p_cal_pe = 0.500` (k = round(p_cal_pe × 8) = 4). The
subset is drawn without replacement by a deterministic per-episode RNG seeded from
`SEED = 20261224`, a fixed tag `917`, and a `blake2b` 64-bit digest of the episode's 512 token ids
(so the same episode gets the same mask in train and in every eval condition whose tokens match,
and the mask is independent of model state, signals, write values and write position). Realized
capture density/count of all three arms is reported (the primary's realized density can drift from
0.500 as the value prior shifts; a mismatch is reported as a diagnostic, never tuned).

### 2.4 Reference arms reused READ-ONLY (never retrained here)

- E3c (mid evals from `_archive/remote_e3c_20261225/runs/plastic_8k_2l_e3c/exploratory_mid_snapshot/`,
  fast evals from `runs/plastic_8k_2l_e3c/fast/evals/`): `e3c-capture-slow` (boundary; mid
  `true` 99.93% / `slow_only` 91.21%), `e3c-capture-learned` (novelty; 99.68% / 93.26%),
  `e3c-capture-off` (100.00% / 12.43%).
- E3: `2l-p0`, `2l-p1`, `e3-engram-replay`, `e3-engram-matched` (matched-extra-token control;
  mid `true` 100.00% / `slow_only` 12.60%).
- E3b: `e3b-replay-detach` (100.00% / 12.52%), `e3b-replay-frozen-fast`, `e3b-replay-signal`.

Total: **13 arms** in eval/summary (10 read-only refs + 3 new arms).

**Signal / frozen-tensor claims (tested on CPU, recorded in audit):**
- (C1) capture bank invariance: the capture replay leaves `keys/vals/occ/util` bitwise unchanged
  in-episode and bitwise equal to `e3c-capture-off` at identical init weights; only `w2` changes;
  capture state built without autograd.
- (C2) slow-term isolation: with the fast readout disabled (`flags={"fast":"off"}`), the CE gradient
  on every engram parameter (`ln_k`, `w_k`, `ln_v`, `w_v`, `cleanup`, `gate_mlp`, `w_out`,
  `slow_scale`) is exactly zero and equals the `{"fast":"off","out_detach":True}` gradients;
  the slow readout tensor has `requires_grad == False`; signal capture (`_e3d_signals` +
  `apply_capture_mask`) runs under `torch.no_grad()` on detached states.
- (C3) fast-term behaviour: with `{"slow":"off"}` every fast engram tensor gets gradient
  `{cleanup, gate_mlp, ln_k, ln_v, w_k, w_v, w_out}` and `slow_scale` gets none.
- (C4) init equality: all three new arms and the E3 engram arms are bitwise equal in `state_dict`
  at init (seed 20261224).
- (C5) PE isolation: `logits_pre` is computed from `x_pre` (post-block residual before the engram
  output) at the 8 write-key positions only; perturbing the capture mask / `w2` leaves
  `logits_pre`, the fast bank and the fast readout bitwise unchanged (tested).
- (C6) replay equivalence: an E3d layer in a test-only `novelty_replay` mode (S = the E3c
  `capture-learned` novelty mask) reproduces E3c `capture-learned`'s `w2` (allclose 1e-6) and
  bank (bitwise) on the same episode at identical init.
- (C7) random mask: deterministic; exactly k = 4 of 8 write events per episode; same mask for the
  same token sequence; independent of signals.

## 3. Taskbed, skeleton and stream (identical to E3c/E3, unchanged)

Exactly E3c §3: unmodified 2L/8k plain skeleton (d_model 384, 2 layers, 6 heads, ctx 256,
vocab 8192, d_ff 1536, learned abs positions restarting per chunk, tied embeddings, from scratch,
seed 20261224); E3 learnability-gated controlled associative recall (512 tokens = 2 chunks;
chunk 0 `WRITE_MARK` + 8 `[key, value]` pairs pos 1..16, keys distinct from symbols 6000..6007,
values uniform from 6100..6107, fresh mapping per episode, filler to 255; chunk 1 8
`[CUE_MARK, key, SENT]` queries pos 256..279 with gold = pair value supervised at the key
position, 64 supervised tokens/step; cue mixture train `true` 0.70 / `noisy_key` 0.15 /
`mask_key` 0.15; same dev 512 episodes / 4,096 queries and conditions `true`, `noisy_key`,
`mask_key`, `shuffled_memory`, `random_write`, `no_write`, `wrong_value` + plugs `slow_only` (fast
readout off), `fast_only` (slow readout off), `gateoff`, post-hoc diagnostic `slow_only_matched`;
identical train/dev RNG streams). Objective/optimizer identical: mean CE over the 64 supervised
answer tokens per step, AdamW lr 5e-4 → 5e-5 cosine with linear warmup, betas (0.9, 0.95), wd 0.1,
grad clip 1.0, bf16 autocast on CUDA, fp32 engram math; no separation anchor, no replay loss, no
text NTP. Identical data order for every arm.

## 4. Budgets, isolation, chunking and heat (identical to E3c)

- **fast** (pre-registered smoke/learnability gate): 300 steps × 4,096 = 1,228,800 tokens,
  warmup 30, log_every 25, ckpt_every 100; all 3 new arms trained and evaluated; label
  `FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE`; E3/E3b/E3c fast references (10 arms) read-only.
  Run locally on the RTX 3050 in short slices (≤150 s, ≥20–30 s cooling).
- **exploratory mid** (**NOT pre-registered evidence**, isolated snapshot only): 4,883 steps ×
  4,096 = 20,000,768 tokens, warmup 300, log_every 50, ckpt_every 250; label
  `EXPLORATORY_MID_NOT_PREREGISTERED`; arms = 3 new arms trained + 10 read-only references.
  **Do NOT run mid locally** (laptop heat policy). Mid is created only in an isolated snapshot
  `runs/plastic_8k_2l_e3d/exploratory_mid_snapshot/` (code copy + manifest with sha256 of
  module/protocol/config/parents E3 + E3b + E3c + budget constants + label) written before any mid
  training; mid training refuses to start unless the manifest exists and matches the current
  module sha. Mid runs **only on a rented 4090 operated by the user** via `rental_e3d_run.sh` +
  `dist/e3d_rental_bundle.tgz` and only if the fast learnability gate passes.

## 5. Evaluation, pre-registered endpoints, diagnostics and verdict rules

Dev evaluation identical to E3c: 4,096 query rows per condition, 512 episode clusters; top-1
associative recall accuracy (chance 12.5%) and NLL/token; exact two-sided McNemar on paired
discordant rows; 512-episode cluster bootstrap 95% CI (pooled) and query-level paired bootstrap
95% CI (N_BOOT=4000, seed 1234).

**Co-primary endpoints (pre-registered; Holm m = 2; primary candidate arm `e3d-capture-pe`):**
- **E-A — fast true delivery non-inferior to E3c boundary**: `e3d-capture-pe` `true` top-1 minus
  read-only E3c mid `e3c-capture-slow` `true` top-1 (99.93%) with **non-inferiority margin −2.0
  pp**. Cleared iff point diff ≥ −2.0 pp **and** 95% cluster bootstrap CI lower bound > −2.0 pp
  **and** 95% query paired bootstrap CI lower bound > −2.0 pp **and** one-sided paired
  episode-cluster bootstrap non-inferiority p (`H0: diff ≤ −2 pp`, seed 1235, N_BOOT=4000, +1
  smoothing) < .05 after Holm (m=2) over {E-A, E-B}. Exact two-sided McNemar p reported
  (descriptive). Comparisons vs read-only `e3b-replay-detach` (100.00%) and `e3-engram-matched`
  (100.00%) reported as secondary checks.
- **E-B — slow-only consolidation above matched control and floor**: `e3d-capture-pe` `slow_only`
  top-1 minus matched-extra-token reference `e3-engram-matched` `slow_only` top-1 (12.60%, E3 mid
  read-only) > 0, both 95% CIs excluding 0, exact two-sided McNemar Holm p < .05 (m=2), **and**
  the arm's `slow_only` accuracy ≥ 25% (2× chance informative floor).

The secondary arm (`e3d-capture-utility`) and the control arm (`e3d-capture-random`) are evaluated
with the identical two comparisons in their own Holm m=2 families, labeled **SECONDARY** and
**CONTROL** respectively (descriptive for the control; the control's own family clearing both is
interpreted through the falsification rule below, not as a positive mechanism claim).

**Signal-specificity family (pre-registered secondary, Holm m = 2):** on `slow_only`,
- **S-A:** `e3d-capture-pe` minus `e3d-capture-random` (does the PE signal select *better* write
  events than a matched-density random subset, or is density alone sufficient?).
- **S-B:** `e3d-capture-utility` minus `e3d-capture-random` (same for utility).
Each cleared iff diff > 0, both 95% CIs exclude 0, exact two-sided McNemar Holm p < .05 (m=2) and
the candidate's `slow_only` ≥ 25% floor. Descriptive comparisons `pe vs boundary`, `utility vs
boundary`, `boundary vs utility/pe`, `pe vs utility`, `pe/utility vs e3c-capture-learned` are
reported (not confirmatory).

**Pre-registered diagnostics (all arms, all conditions):** all 11 conditions above, NLL/token, E3
engram statistics (`write_novelty`, `write_max_sim_pre`, `write_alloc_frac`, `bank_active`,
overwrite counts, read `s_max`, `read_gate`, `read_r_norm`, `slow_r_norm`, `slow_dir_r_cos`,
`slow_scale`, `slow_w2_norm`), key separation (`write_key_pair_cos`, `bank_key_pair_cos`),
capture diagnostics (`cap_tag_norm`, `cap_decay`, `cap_w2_norm`, `cap_signal`, `n_captures`,
`cap_events`, `write_events`, density, `cap_pe_raw`, `cap_pe_rel`, `cap_util`,
`sig_pe_raw_all`, `sig_pe_rel_all`, `sig_util_rel_all`), calibration constants and per-arm realized
capture density/count (train trend + eval), efficiency (params, added params, analytic added
FLOPs/token incl. signal FLOPs, peak VRAM, measured step time/tok/s, state floats). Gradient-path /
capture / replay-ordering audit (tiny model, CPU) records C1–C7.

**Retention guard (per new arm, pre-registered, same as E3/E3b/E3c):** no significant harm of
adding the slow path over `fast_only` on `true` (diff < 0 and McNemar p < .05 is harm); `no_write`
and `mask_key` top-1 ≤ 25%; `true` > `shuffled_memory` (McNemar p < .05); healthy required for the
top "supported" reading.

**Fast learnability gate (pre-registered, same as E3/E3b/E3c):** the task is learnable at fast iff
at least one new arm simultaneously shows (i) dev `true` top-1 ≥ 40% OR tail train answer CE (mean
of last two logged steps) ≤ 1.60 nats, (ii) dev `true` > `shuffled_memory` on the same arm with
exact McNemar p < .05, (iii) dev `no_write` top-1 ≤ 25%; plus finite loss / valid tied weights and
read-only E3 fast reference `2l-p0` `true` ≤ 20% (11.50%). If the gate passes → prepare/mark the
exploratory mid for the operator; if it fails → stop and report `TASK_NOT_LEARNED_AT_FAST`.

**Mid reading rules (pre-registered):**
- Primary arm `e3d-capture-pe`: same classification as E3c with the prefix `PE_`:
  `PE_CAPTURE_SEPARATION_SUPPORTED` (E-A cleared AND E-B informative at ≥25% floor AND retention
  guard healthy), `PE_CONSOLIDATION_AT_FLOOR` (E-A cleared, E-B formally cleared below 25%),
  `PE_CONSOLIDATION_LOST` (E-A cleared, E-B not cleared), `FAST_DELIVERY_LOST` (E-A not cleared),
  `BOTH_CLEARED_RETENTION_GUARD_UNHEALTHY`; secondary/control arms prefixed
  `SECONDARY_<arm>_` / `CONTROL_<arm>_`; `SECONDARY_ARM_CLEARS_BOTH_NEEDS_REPLICATION` if a
  secondary arm clears both while the primary does not; `TASK_NOT_LEARNED_AT_FAST` /
  `TASK_NOT_LEARNED_AT_MID` for gate failures. Fast readings are descriptive only.
- **Falsification reading (pre-registered, per the card):**
  - `ENDOGENOUS_SIGNAL_SPECIFIC` — PE and/or utility clears both its co-primary endpoints
    (informative, retention healthy) AND its corresponding S-A/S-B specificity comparison is
    cleared (beats matched-density random).
  - `ENDOGENOUS_CLEARS_BUT_RANDOM_MATCHES` — PE and/or utility clears both co-primary endpoints
    but neither S-A nor S-B is cleared → **timing/gating/density, not the signal, drives the
    consolidation on this taskbed** (negative control matches).
  - `ENDOGENOUS_FAILS_VS_BOUNDARY` — neither PE nor utility clears both endpoints AND read-only
    E3c boundary (`e3c-capture-slow`) `slow_only` exceeds both by a significant exact McNemar
    gain → the task's boundary capture is an artifact / the endogenous signal is not learned.
  - `INCONCLUSIVE` otherwise (e.g. some endpoints at floor or guard unhealthy); recorded honestly.
- If a secondary/control result contradicts the primary, it is reported as-is; no rule is changed
  and no threshold is retuned after seeing data.

## 6. Audit / leakage (pre-registered)

`plastic_8k_2l_e3d.py audit` asserts: E3/E3c layout constants unchanged (write phase chunk 0, cues
chunk 1, 241-token cross-boundary gap, symbol-id disjointness and vocab range); train/dev episode
stream disjointness over the full mid prefix (39,064 train episodes vs 512 dev, 0 identical
512-token episodes); no-state probe at chance (recomputed via E3); frozen v1 ruler meta sha
unchanged (`013f9f75d411f01f`, read-only meta check, no frozen task file opened); parent module/
config/protocol sha256 match the committed values for E3 (`8b9b8994…`), E3b (`a8b5cec0…`) and E3c
(`145decf0…` module, `f93bc27b…` config, `b515f01f…` protocol); all read-only E3 (8), E3b (6) and
E3c (6) reference eval JSONs are hashed and their expected accuracies checked; calibration
reproducibility (frozen `TAU_PE`/`TAU_UTIL` re-derived from the init model on the 64-episode train
stream within 5e-3); C1–C7 audits (gradient path, capture bank invariance, slow readout detach,
init equality, PE isolation, replay equivalence to E3c `capture-learned`, random mask determinism
and k=4 count); realized capture counts on a single episode per arm; no text data; text data /
frozen task files never opened. Any failure raises.

## 7. Deliverables and commands

`plastic_8k_2l_e3d.py` (`refs`, `calibrate`, `snapshot-mid`, `audit`, `probe`, `train`, `eval`,
`summarize`, `smoke`, `sanity`, `layout`, `gradprobe`), `configs/plastic_8k_2l_e3d.json`,
`tests/test_plastic_8k_2l_e3d.py`, `local_plastic_8k_2l_e3d_run.sh` (chunked ≤150 s runner,
resumable with cooling), `rental_e3d_run.sh` + `build_e3d_rental_bundle.sh` +
`dist/e3d_rental_bundle.tgz` (validated: refs + audit + tests inside the bundle), this protocol,
results `plastic_8k_2l_e3d_results_fast.{json,md}` (and `..._mid.{json,md}` only after the
operator's rental mid run), artifacts under `runs/plastic_8k_2l_e3d/` (audit, probe, calibration,
sanity, smoke, gradprobe, fast/, exploratory_mid_snapshot/), README / readme_copy / PROJECT_INDEX
sync, local commit of only E3d files. No push, no rent by the worker, no local mid, no subagents,
no website/docs edits; parents/E3/E3b/E3c/E4/frozen suites/checkpoints untouched.

## 8. Post-run notes (added AFTER runs; NOT part of the pre-registration)

- **Fast pre-registered smoke run (local RTX 3050, 2026-12-25; 3 new arms, 300 steps × 4,096 =
  1,228,800 tokens; training slices ≤140 s, GPU well under the 3-min cap):** pre-registered gate
  **PASSED** → `LEARNABLE_RUN_MID` (all three arms learnable: tail CE 0.910 / 0.919 / 0.933, dev
  `true` ≫ `shuffled_memory` McNemar p≈0, `no_write` ≤ 12.79%; plain ref `2l-p0` 11.50%).
  - `e3d-capture-pe` (PRIMARY) `true` **99.07%** (nll 0.218), `fast_only` 100.00%, `slow_only`
    **89.09%**, `slow_only_matched` 89.09%, `wrong_value` 11.87%,
    `noisy_key` 12.77%, `mask_key` 11.47%, `shuffled_memory` 13.13%, `random_write` 13.04%,
    `no_write` 12.79%, `gateoff` 12.79%.
  - `e3d-capture-utility` `true` **98.46%**, `slow_only` **88.57%**, `fast_only` 100.00%,
    controls 11.47–13.28%; `e3d-capture-random` `true` **98.22%**, `slow_only` **87.35%**,
    `fast_only` 100.00%, controls 11.47–13.09%. Read-only E3c fast refs: boundary 99.66% /
    93.48%, novelty 99.88% / 94.26%, off 100.00% / 11.45%.
  - **Capture-signal diagnostics at fast (as pre-registered, logged):** calibrated thresholds
    reproduced from the init train stream (`TAU_PE = -0.021265` nats, |Δ|=0; `TAU_UTIL =
    -0.002603` |Δ|=3.7e-9); `pe_raw` mean 9.02 nats at init → 2.28 at fast (the anticipated
    9→2 nats collapse; `pe_rel` stays O(0.3 nats), capture `cap_pe_rel` 0.162, all-write
    `sig_pe_rel_all` -0.0024). Realised capture density: PE **0.616 at eval** (4.93 captures/ep;
    train mean 0.535, first 0.438 → last 0.609; i.e. the gold-value prior sharpening moves
    more writes above the frozen median threshold — reported, never re-tuned); utility **0.500**
    exactly (4.0/ep; `cap_util` 0.0128); random **0.500** exactly (k=4; verified deterministically
    in audit); `cap_decay` 0.992 (within-chunk chunks 2–14 tokens), `cap_tag_norm` 0.043–0.050,
    `slow_w2_norm` 0.071–0.073.
  - **Mechanistic note (important for interpreting the ablation):** with the E3c/E4 cascade the
    intermediate tag **accumulates across non-captured write events** and is flushed at the next
    capture; captures at half density therefore still deposit (almost) the whole episode's
    sequence of `g_ind` outer products into `w2`, with only the tail after the last capture lost
    and earlier writes slightly more decayed (window 256 → per-2-token decay ≈ 0.992). Half-density
    gating thus changes **when/with what weighting** the tag is transferred, not *which* items
    are stored — and the half-density arms still reach `slow_only` 87–89% (vs 93–94% at
    full density), comfortably above the 25% floor. Consequently the fast descriptive
    signal-specificity contrast is small: PE − random = **+1.73 pp** (cluster CI [+0.34, +3.08],
    McNemar p = 0.00197, Holm 0.00394 → cleared at fast, but confounded by PE's higher realised
    density 0.616 vs 0.500); utility − random = **+1.22 pp** (cluster CI [−0.12, +2.54], McNemar
    p = 0.0268, Holm 0.0268 → **not** cleared after Holm/CI rule). Endpoints are only read at
    mid; fast is descriptive.
  - **Co-primary family at fast (descriptive only — endpoints are defined on the exploratory
    mid):** E-A PE vs read-only E3c boundary 99.66%: −0.59 pp (cluster CI [−0.88, −0.29], NI
    bootstrap p 0.00025 → inside the −2 pp margin); E-B PE `slow_only` 89.09% vs matched 11.40%
    = +77.69 pp (CI [+76.27, +79.05], McNemar p≈0). Utility: −1.20 pp / +77.17 pp; random:
    −1.44 pp / +75.95 pp (all inside the −2 pp margin vs the fast boundary reference).
  - **Honest notes:** (i) the inherited retention guard flags **all three new arms unhealthy at
    fast** because `true` (99.07 / 98.46 / 98.22%) is below `fast_only` (100.00%) by 0.93 / 1.54 /
    1.78 pp with exact McNemar p < 0.05 (E3c boundary was also flagged at fast, −0.34 pp): the
    non-zero unit-amplitude slow readout slightly perturbs the fast logits at cue positions. The
    drops are inside the −2 pp E-A margin but formally significant under the guard rule carried
    over unchanged; if this persists at mid, the pre-registered reading is
    `BOTH_CLEARED_RETENTION_GUARD_UNHEALTHY` (primary prefixed `PE_`), not
    `PE_CAPTURE_SEPARATION_SUPPORTED`. No rule changed. (ii) The E3d signal computation adds
    measured wall-clock at fast: 30.3 / 30.8 / 30.4 s per arm vs E3c arms 22.8–27.2 s (dense
    parent 21.0 s) — the deferred 8-event replay loop + snapshot stacking dominates; PE's extra
    fp32 head at 8 write-key positions adds only analytic 98,328 FLOPs/token (7.1% of the dense
    parent's total per token). Peak VRAM 321.9 MiB (E3c 321.9–322.0; dense 635.8).
  - **Fast diagnostics (key separation):** `write_key_pair_cos` 0.637 / 0.646 / 0.637,
    `bank_key_pair_cos` 0.0000 / 0.0000 / 0.0013, `write_novelty` 1.000 / 1.000 / 0.996,
    `read_s_max` 0.9998 / 0.9999 / 0.9999, `read_gate` 0.565, `slow_dir_r_cos` 0.391 / 0.391 /
    0.382 (`slow_r_norm` 0.282 / 0.283 / 0.282).
  - **Audit:** 0 train/dev overlap over the full mid prefix (39,064 train vs 512 dev), probe at
    chance (cue lookup 0.1284, Markov 0.0), frozen v1 meta sha unchanged, E3 + E3b + E3c parent
    hashes and all 20 read-only reference evals (8 E3 + 6 E3b + 6 E3c) verified (sha256 + expected
    accuracies), calibration reproduced, gradient-path audit passes for all 3 arms
    (`slow_term_engram_nonzero = []`, slow-only vs out_detach gradients identical on every
    tensor, readout tensor `requires_grad=False`), capture bank invariance (keys/vals/occ/util
    bitwise unchanged in-episode and == E3c capture-off; w2/tag/e no autograd), init bitwise
    equal to the E3 engram arm, deferred replay bitwise equal to E3c `capture-learned` (w2/tau
    max abs diff 0.0; bank bitwise; identical capture counts), PE-isolation / random-mask /
    per-arm-count signal audits pass; 26 CPU tests pass. Fast results:
    `plastic_8k_2l_e3d_results_fast.{json,md}`; artifacts under gitignored
    `runs/plastic_8k_2l_e3d/`.
- **Exploratory mid prepared for the operator (NOT run by the worker; no local mid):**
  `rental_e3d_run.sh` + `build_e3d_rental_bundle.sh` + `dist/e3d_rental_bundle.tgz` (sha256 in
  `dist/e3d_rental_bundle.sha256` and README/PROJECT_INDEX; validated in an unpacked copy:
  refs ok (20 evals), audit ok (overlap 0, calibration, grad/capture/replay/signal audits, init
  equality), 26 CPU tests OK, `snapshot-mid` writes the isolated snapshot manifest; bundle
  contains the read-only E3/E3b/E3c parents + the 20 reference eval JSONs + their train.jsons +
  frozen meta). Operator command on a rented 4090: `bash rental_e3d_run.sh --budget mid --device
  cuda` (4,883 steps × 4,096 = 20,000,768 tokens per arm × 3 arms, `--budget mid` default,
  resumable 250-step checkpoints, `snapshot-mid` before training, all conditions/plugs +
  summarize; copy back the two mid results files, `exploratory_mid_snapshot/snapshot_manifest.json`,
  `evals/eval_e3d-*.json`, `e3d-*/train.json`, `e3d-*/train_log.jsonl`). Co-primary endpoints
  (E-A non-inferiority margin −2 pp vs read-only E3c boundary 99.93%; E-B superiority vs
  `e3-engram-matched` 12.60% at ≥25% floor), signal-specificity S-A/S-B family, Holm m=2,
  falsification rule and reading rules are unchanged; mid remains
  `EXPLORATORY_MID_NOT_PREREGISTERED`. Mid results are recorded after the rental run.
