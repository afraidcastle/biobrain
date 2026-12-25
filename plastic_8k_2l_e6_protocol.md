# E6 — Bidirectional consolidation + capture-on-replay + metaplasticity (2L synthetic, optional delayed consolidation deferred) — pre-registered protocol (card `t_b8deb988`)

Parents (READ-ONLY, never modified): `plastic_8k_2l_e3c.py` + `configs/plastic_8k_2l_e3c.json` +
`plastic_8k_2l_e3c_protocol.md` (card `t_c4f1e540`, E3c, commit `b1be983`; mid results
`_archive/remote_e3c_20261225/plastic_8k_2l_e3c_results_mid.md`), `plastic_8k_2l_e4.py` (card
`t_9ed5e777`, E4, `63efa46`; tag-and-capture rule donor), `plastic_8k_2l_e3d.py` (card
`t_383c9c26`, E3d, `d6d7820`), `plastic_8k_2l_e3.py` (card `t_ae000ebd`, E3), `plastic_8k_2l_e3b.py`
(card `t_ec1f5139`, E3b), `plastic_8k_2l.py` (2L/8k skeleton, seed 20261224), `neuroscience_memory_review.md`
§3/§7 (optional E4: bidirectional transfer, capture-on-replay, delayed consolidation,
metaplasticity). This addendum describes **only E6**.

Status: every constant, mechanism path, stop-grad rule, replay schedule/priority, threshold rule,
arm, budget, endpoint, floor, Holm family, gate and verdict rule below is fixed in
`plastic_8k_2l_e6.py` + `configs/plastic_8k_2l_e6.json` **before any fast or exploratory-mid
training or evaluation**. E6 is an isolated add-on: it imports the E3/E3b/E3c modules read-only
and reuses the E3/E3b/E3c reference arms as read-only parents; parent modules/configs/protocols,
old arms, old checkpoints, all E3/E3b/E3c/E4/E5 results and eval JSONs and frozen suites are **not
modified**. E6 lives in a new module with artifacts under `runs/plastic_8k_2l_e6/`. Fast work is
local only; no rental spend by the worker, no push, no subagents, no docs/website edits outside
README/readme_copy/PROJECT_INDEX sync. **No text data is used** (no corpus/dev/v1/v2 tasks, no
frozen ruler, no text NTP in the mix); frozen v1/v2 task files are never opened (a read-only meta
sha check `013f9f75d411f01f` is part of audit). E3/E3b/E3c reference arms are reused **read-only**
from their runs/archive dirs (sha256 + expected accuracies verified in `refs`/audit); they are not
retrained.

## 1. Why E6 (what E4/E3c left open; review §3/§7 optional E4)

E3c exploratory mid (20M tokens, single seed, exploratory; `CAPTURE_SEPARATION_SUPPORTED`):
E4 tag→capture transfer into a rank-16 slow adapter with an isolated unit-amplitude readout keeps
fast `true` delivery at 99.93% and restores `slow_only` consolidation to 91.21% (matched 12.60%;
`e3c-capture-learned` 99.68% / 93.26%; `e3c-capture-off` 100.00% / 12.43%). E3d showed the cascade
still transfers half the write density and that the intermediate tag accumulates across
non-captured writes. But all of E4/E3c/E3d is **one-way** (fast eligibility/tag → capture → slow
weights; capture consumes the tag; the slow branch never writes back into the fast branch) and
uses a **fixed** soft-threshold induction threshold `theta = 0.25` and a **hand boundary marker**
(`e3c-capture-slow`) or saturated write novelty (`e3c-capture-learned`). The review's optional E4
explicitly names what is still missing: **bidirectional transfer (slow → fast), capture-on-replay,
delayed consolidation and metaplasticity (prior activity/tag history changing later plasticity)**.
E6 tests the first three on the identical E4/E3c synthetic associative-recall family (2L/8k
skeleton, no text/frozen data, seed 20261224, chance 12.5%, **0 new parameters**: 7,066,922
total, +280,106 added, identical geometry/state_dict keys to E3/E3b/E3c engram arms).

## 2. Taskbed, skeleton, stream (identical to E3c/E3d, unchanged)

Exactly E3c §3: unmodified 2L/8k plain skeleton (d_model 384, 2 layers, 6 heads, ctx 256, vocab
8192, d_ff 1536, learned abs positions restarting per chunk, tied embeddings, from scratch, seed
20261224); E3 learnability-gated controlled associative recall (512 tokens = 2 chunks; chunk 0
`WRITE_MARK` + 8 `[key, value]` pairs pos 1..16, keys distinct from symbols 6000..6007, values
uniform from 6100..6107, fresh mapping per episode, filler to 255; chunk 1 8 `[CUE_MARK, key,
SENT]` queries pos 256..279 with gold = pair value supervised at the key position, 64 supervised
tokens/step; cue mixture train `true` 0.70 / `noisy_key` 0.15 / `mask_key` 0.15; same dev 512
episodes / 4,096 queries and conditions `true`, `noisy_key`, `mask_key`, `shuffled_memory`,
`random_write`, `no_write`, `wrong_value` + plugs `slow_only` (fast readout off), `fast_only`
(slow readout off), `gateoff`, post-hoc diagnostic `slow_only_matched`; identical train/dev RNG
streams). Objective/optimizer identical: mean CE over the 64 supervised answer tokens per step,
AdamW lr 5e-4 → 5e-5 cosine with linear warmup, betas (0.9, 0.95), wd 0.1, grad clip 1.0, bf16
autocast on CUDA, fp32 engram math; no separation anchor, no replay loss, no text NTP. Identical
data order for every arm.

Common base (E3c/E4 cascade, unchanged): `N=32` fast slots, key `d_k=512` top-16 softplus+L2,
value `d_v=64` L2, content-triggered novelty write, top-2 cosine read K=3 cleanup, content-feature
gate, fixed random rank-16 slow basis `W1`, E4 tag/capture cascade (`tau_e=4`, `W=256`,
`tau_slow=4096`, `kappa=4`, `theta=0.25`, `eta_e=eta_capture=1.0`), isolated unit-amplitude slow
readout `r_slow = gate.detach() * normalize((q.detach() @ W1) @ w2) * 1.0`,
`out = F.linear(r_fast, w_out) + F.linear(r_slow, w_out.detach())`. `_replay` is inherited from E3
and never called; there is no inner SGD and no gradient replay. **0 new parameters, 0 new
persistent state floats.**

## 3. New mechanisms (4 new arms total; exact pre-registered rules)

All three mechanisms are **forward-time local rules on detached tensors**: the slow-term CE
gradient reaches **ZERO** parameters (audited per arm: with `flags={"fast":"off"}` every engram
parameter has exactly zero gradient and equals the `out_detach` gradients; the slow readout
tensor has `requires_grad == False`). Note (pre-registered, honest): because the detached slow
readout shifts the logits, the softmax CE gradient depends on the logit values even when the slow
term carries no parameter gradient, so arms with different slow outputs (`e6-bidir`,
`e6-capture-on-replay`, `e6-metaplastic`) have slightly different fast-branch parameter
trajectories than E3c `e3c-capture-slow`; `e6-bidir-off` is **bitwise identical** to E3c
`e3c-capture-slow` in forward, gradients and after 2 training steps (audited).

### 3.1 `e6-bidir` (PRIMARY, MECH1 slow→fast feedback) and `e6-bidir-off` (CONTROL)

- Capture: identical E3c boundary capture at first token of chunk 1 (global pos 256; tag decay
  exp(−lag/256) = 0.37–0.39; transfer `w2 ← w2·exp(−dt/tau_slow) + eta_capture·tau_now`, tag
  consumed) — exactly `e3c-capture-slow`.
- **Feedback path (exact):** at every read position (chunk 0 write keys and chunk 1 cue keys),
  `u_slow = F.normalize(((q.detach() @ W1.detach()) @ w2.detach()), dim=-1, eps=1e-8)` (unit
  vector, `d_v=64`); feedback bias `b_fb = BETA_FB · u_slow` with pre-registered
  **`BETA_FB = 0.5`**; fast read vector biased **before** the shared decoder:
  `r_fast_fb = gate * (r + b_fb)`; slow term unchanged `r_slow = gate.detach() * u_slow * 1.0`;
  `out = F.linear(r_fast_fb, w_out) + F.linear(r_slow, w_out.detach())`.
- Stop-grad rules: `u_slow` is built from detached `q`, `W1`, `w2`; no slow-term CE gradient
  reaches fast keys/any parameter. Plug `fb_off` (`flags={"fb":"off"}`) sets `r_fast_fb = gate * r`;
  `fast_only` (`flags={"slow":"off"}`) zeroes `r_slow` **and** `b_fb` (pure E3 fast read);
  `slow_only` (`flags={"fast":"off"}`) zeroes `r_fast_fb` (incl. `b_fb`) and keeps the pure
  isolated slow readout.
- `e6-bidir-off`: same module, feedback ablated (`variant bidir_off` → `r_fast_fb = gate * r`);
  reproduces `e3c-capture-slow` bitwise at identical init (audit C-BIDIR-OFF).
- Hypothesis: slow→fast feedback improves later retrieval (`true`) or causes interference; the
  paired `e6-bidir` vs `e6-bidir-off` contrast (same stream/init) isolates it (M1; gain +
  non-inferiority margin −2 pp reported + interference flag).
- Diagnostics logged: `fb_norm`, `fb_cos_r`, `r_fast_eff_norm`, plus extra conditions
  `fb_off_true`, `fb_off_slow_only`.

### 3.2 `e6-capture-on-replay` (MECH2 replay/reactivation-opened capture window)

- **Replay event (not a boundary marker):** at each chunk-1 cue key read (global pos ≥ 256,
  token is a key symbol) the standard K=3 cleanup / top-2 read computes final `s_max` and top-1
  slot `i*`. A **replay/reactivation event** is detected iff `s_max ≥ RHO_REPLAY = 0.90` **and**
  `gate ≥ GATE_REPLAY = 0.25` (final cleanup read; gate includes occ_has). The recognized slot's
  stored fast engram (`keys[b,i*]`, `vals[b,i*]`, `util[b,i*]`) is reactivated from the fast bank.
- **Replay schedule / priority (pre-registered):** one replay opportunity per cue key position in
  chunk 1 (8 per episode in `true`/`noisy_key`, 0 in `mask_key` because the mask token is not a
  key symbol), processed **online in ascending token position per episode**, cap `REPLAY_K_MAX =
  8`; priority weight `w_rep = clamp(slot utility, 0.05, 1.0)` (E3 write-novelty util stored per
  slot) multiplies the renewed eligibility deposit. All detached; no new parameters.
- **Tag-window renewal + capture (all detached, exact):** at each replay event in order with
  `outer_rep = (k_slot @ W1) ⊗ v_slot`, `tg = global pos`:
  1. `e ← e·exp(−Δt/tau_e) + eta_e · w_rep · outer_rep` (renewed eligibility, `t_e ← tg`);
  2. `g_ind = e · sigmoid(kappa · (|e| − theta))`;
  3. `tau ← tau·exp(−Δt/W) + g_ind` (renewed tag, `t_t ← tg`);
  4. **capture fires at the replay event:** `w2 ← w2·exp(−Δt/tau_slow) + eta_capture · tau_now`;
     `tau ← 0` (consumed); `t_w ← tg`; `n_captures += 1`.
  The slow readout at a query uses the **post-replay `w2`** (capture before that query's slow
  readout). The chunk-0 tag residue is retained across the 241-token gap with window decay
  exp(−241/256) ≈ 0.39 and is transferred at the first replay event; each later replay event
  captures its own re-inducted engram. No boundary marker is used in the default arm.
- **Controls (exact plugs on the same checkpoint):**
  - `replay_no_capture` (`flags={"replay_capture":"off"}`) — replay events are detected and the
    tag/window is renewed (logged) but the transfer is disabled (`S=0`; `w2` stays zero) →
    `slow_only` at chance, `true` = fast read; i.e. **replay without capture**.
  - `capture_no_replay` (`flags={"replay":"off"}`) — replay events off; the E3c boundary capture at
    pos 256 fires instead (using the chunk-0 tag) — i.e. **capture without replay**; reproduces
    `e3c-capture-slow` bitwise at identical init (audit).
  - matched-extra-token control = read-only `e3-engram-matched` (E3, mid `slow_only` 12.60%).
  - condition keys: `replay_no_capture_true`, `replay_no_capture_slow_only`,
    `capture_no_replay_true`, `capture_no_replay_slow_only`.
- Diagnostics: `rep_events_total`, `rep_event_count`, `rep_frac_of_cue_reads`, `rep_s_max_mean`,
  `rep_gate_mean`, `rep_w_mean`, `rep_event_norm`, `cap_tag_norm`, `cap_w2_norm`, `n_captures`.

### 3.3 `e6-metaplastic` (MECH3 prior tag/capture history → adaptive plasticity threshold)

- Capture: endogenous novelty capture at every write event with
  `S_t = 1[write_novelty_t ≥ 0.5]` (identical E3c `capture-learned`; transfer
  `w2 ← w2·exp(−dt/tau_slow) + eta_capture·tau_now`, tag consumed).
- **Monotone history rule (no hand marker, 0 new parameters):** let `c_k` be the number of prior
  capture events (`S_j = 1`, j < k) in the episode; the soft-threshold induction threshold becomes
  `theta_k = theta0 · (1 + ALPHA_META · c_k / (N_PAIRS − 1))` with `theta0 = 0.25`,
  **`ALPHA_META = 0.5`**, `N_PAIRS − 1 = 7` → `theta_k ∈ [0.25, 0.375]` (monotone non-decreasing
  in prior capture history; homeostatic "tag re-availability": after each capture, the threshold
  for later induction rises, bounded); `g_ind = e·sigmoid(kappa·(|e| − theta_k))`. No parameter
  depends on history; `c_k` increments only on the endogenous capture S (no write-index/hand
  marker). On this taskbed `S_k = 1` for almost every write, so `c_k ≈ k` in practice (realized S
  sequence is logged; the rule remains defined for any S sequence).
- **Matched-mean random control plug `meta_random`** (`flags={"meta":"random"}`): the per-episode
  threshold **multiset is computed from the same S sequence** (identical because S depends only on
  write novelty, not on theta), then a deterministic per-episode random permutation
  (blake2b of the chunk-0 token ids, SEED 20261224, tag 619) assigns the same values to the 8 write
  events. Exact matched mean and marginal distribution (the ladder values
  `[0.25, 0.267857, 0.285714, 0.303571, 0.321429, 0.339286, 0.357143, 0.375]`, mean 0.3125),
  history order destroyed. Plug `meta_fixed` (`flags={"meta":"fixed"}`) uses `theta0` everywhere →
  reproduces E3c `capture-learned` bitwise at identical init (audit).
  - condition keys: `meta_random_true`, `meta_random_slow_only`.
- Fixed-threshold comparators: read-only E3c `e3c-capture-learned` (novelty, fixed θ) and
  `e3c-capture-slow` (boundary, fixed θ).
- Diagnostics: `cap_e6_theta` (mean threshold over captured write events, must lie in
  [0.25, 0.375]), `cap_signal`, `n_captures`.

### 3.4 Optional `e6-delayed` — **DEFERRED**

The ≤4-arm pre-registered budget is used by the three named mechanisms plus the `e6-bidir-off`
control. The optional delayed-consolidation probe (`e6-delayed`: slow write occurs after a
pre-registered offline delay of 256 tokens rather than at the immediate capture event; endpoint =
`slow_only` retention after the delay vs matched control) is **deferred** to a follow-up card and
is not trained or claimed here.

### 3.5 Reference arms reused READ-ONLY (never retrained here)

E3c: `e3c-capture-slow` (boundary; mid `true` 99.93% / `slow_only` 91.21%), `e3c-capture-learned`
(novelty; 99.68% / 93.26%), `e3c-capture-off` (100.00% / 12.43%); E3: `2l-p0` (12.33%),
`2l-p1`, `e3-engram-replay`, `e3-engram-matched` (matched control; mid 100.00% / `slow_only`
12.60%); E3b: `e3b-replay-detach` (100.00% / 12.52%), `e3b-replay-frozen-fast`,
`e3b-replay-signal`. Total: **14 arms** in eval/summary (10 read-only refs + 4 new arms).

## 4. Budgets, isolation, chunking and heat (identical to E3c/E3d)

- **fast** (pre-registered smoke/learnability gate): 300 steps × 4,096 = 1,228,800 tokens,
  warmup 30, log_every 25, ckpt_every 100; all 4 new arms trained and evaluated; label
  `FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE`; 10 fast references read-only. Local RTX 3050, slices
  ≤ 150 s with cooling (`local_plastic_8k_2l_e6_run.sh`); GPU slices ≤ 170 s.
- **exploratory mid** (**NOT pre-registered evidence**, isolated snapshot only): 4,883 steps ×
  4,096 = 20,000,768 tokens, warmup 300, log_every 50, ckpt_every 250; label
  `EXPLORATORY_MID_NOT_PREREGISTERED`; 4 new arms + 10 read-only references. **Do NOT run mid
  locally** (heat policy). Mid is created only in an isolated snapshot
  `runs/plastic_8k_2l_e6/exploratory_mid_snapshot/` (code copy + manifest with sha256 of
  module/protocol/config/parents E3+E3b+E3c+E3d+E4+budget constants+label) written before any mid
  training; mid training refuses to start unless the manifest exists and matches the current
  module sha. Mid runs **only on a rented 4090 operated by the user** via `rental_e6_run.sh` +
  `dist/e6_rental_bundle.tgz` and only if the fast learnability gate passes.

## 5. Evaluation, pre-registered endpoints, diagnostics and verdict rules

Dev evaluation identical to E3c/E3d: 4,096 query rows per condition, 512 episode clusters; top-1
associative recall accuracy (chance 12.5%) and NLL/token; exact two-sided McNemar on paired
discordant rows; 512-episode cluster bootstrap 95% CI (pooled) and query-level paired bootstrap
95% CI (N_BOOT=4000, seed 1234). Additional arm-specific control conditions evaluated on `true`
with the plugs above are stored as extra condition keys (`*_true`, `*_slow_only`).

**Co-primary endpoints (pre-registered; per arm, Holm m = 2):**
- **E-A — fast true delivery non-inferior to E3c boundary**: arm `true` top-1 minus read-only E3c
  mid `e3c-capture-slow` `true` top-1 (99.93%) with **non-inferiority margin −2.0 pp**. Cleared
  iff point diff ≥ −2.0 pp **and** 95% cluster bootstrap CI lower bound > −2.0 pp **and** 95%
  query paired bootstrap CI lower bound > −2.0 pp **and** one-sided paired episode-cluster
  bootstrap non-inferiority p (`H0: diff ≤ −2 pp`, seed 1235, N_BOOT=4000, +1 smoothing) < .05
  after Holm (m=2) over {E-A, E-B}. Exact two-sided McNemar p reported (descriptive).
- **E-B — slow-only consolidation above matched control and floor**: arm `slow_only` top-1 minus
  matched-extra-token reference `e3-engram-matched` `slow_only` top-1 (12.60%, E3 mid read-only)
  > 0, both 95% CIs excluding 0, exact two-sided McNemar Holm p < .05 (m=2), **and** the arm's
  `slow_only` accuracy ≥ 25% (2× chance informative floor).
Each of the 4 new arms gets its own Holm m=2 co-primary family (PRIMARY `e6-bidir`; CONTROL
`e6-bidir-off`; SECONDARY mechanism arms `e6-capture-on-replay`, `e6-metaplastic`).

**Mechanism-specific family (pre-registered secondary):**
- **M1** `e6-bidir` vs `e6-bidir-off` on `true` (paired; same stream/init): the **gain** contrast
  (cleared iff diff > 0, both 95% CIs exclude 0, exact two-sided McNemar Holm p < .05 within the
  m = 3 gain family {M1, M2, M3}) and a **single pre-registered non-inferiority test** (margin
  −2 pp; cleared iff diff ≥ −2 pp, both NI bootstrap CIs lower > −2 pp, one-sided paired
  cluster-bootstrap NI p < .05, no multiplicity family since it is the only NI test); interference
  flag if diff < 0 with McNemar p < .05 and CIs excluding 0.
- **M2** `e6-capture-on-replay` vs read-only `e3c-capture-slow` on `slow_only` (paired; identical
  dev probes): cleared gain iff diff > 0, both CIs exclude 0, exact McNemar Holm p < .05, and
  candidate `slow_only` ≥ 25% floor.
- **M3** `e6-metaplastic` vs the `meta_random` plug on the same checkpoint, `slow_only` (paired
  within-checkpoint; exact matched-mean threshold permutation): cleared gain iff diff > 0, both
  CIs exclude 0, exact McNemar Holm p < .05, candidate `slow_only` ≥ 25% floor.

**Pre-registered diagnostics (all arms, all conditions):** all 11 standard conditions + extra
control conditions, NLL/token, E3 engram statistics, key separation (`write_key_pair_cos`,
`bank_key_pair_cos`), capture diagnostics, mechanism diagnostics (`fb_norm`, `fb_cos_r`,
`r_fast_eff_norm`, `rep_events_total`, `rep_event_count`, `rep_frac_of_cue_reads`,
`rep_s_max_mean`, `rep_gate_mean`, `rep_w_mean`, `rep_event_norm`, `cap_e6_theta`,
`cap_tag_norm`, `cap_w2_norm`, `cap_signal`, `n_captures`), params (7,066,922; +280,106; 0 new),
analytic FLOPs/token by arm (base cascade + mechanism FLOPs; bidir 2, bidir-off 0, replay 464,
metaplastic 32), persistent state floats (0 new), VRAM, wall-clock.

**Retention guard (per new arm, pre-registered, same as E3/E3b/E3c/E3d):** no significant harm of
adding the slow path over `fast_only` on `true` (diff < 0 and McNemar p < .05 is harm); `no_write`
and `mask_key` top-1 ≤ 25%; `true` > `shuffled_memory` (McNemar p < .05); healthy required for the
top "supported" reading.

**Fast learnability gate (pre-registered, same as E3/E3b/E3c/E3d):** the task is learnable at fast
iff at least one new arm simultaneously shows (i) dev `true` top-1 ≥ 40% OR tail train answer CE
(mean of last two logged steps) ≤ 1.60 nats, (ii) dev `true` > `shuffled_memory` on the same arm
with exact McNemar p < .05, (iii) dev `no_write` top-1 ≤ 25%; plus finite loss / valid tied
weights and read-only E3 fast reference `2l-p0` `true` ≤ 20%. If the gate passes → prepare/mark
the exploratory mid for the operator; if it fails → stop and report `TASK_NOT_LEARNED_AT_FAST`.

**Mid reading rules (pre-registered):**
- `BIDIRECTIONAL_CONSOLIDATION_SUPPORTED` — primary `e6-bidir` clears E-A and E-B (informative,
  ≥25% floor), retention guard healthy, AND M1 cleared gain.
- `BIDIRECTIONAL_NONINFERIOR_NO_GAIN` — primary clears E-A and E-B (informative), healthy, M1 not
  cleared gain (feedback non-inferior but no measurable later-retrieval gain; honest negative on
  gain).
- `BIDIRECTIONAL_INTERFERENCE_FAST_DELIVERY_LOST` — primary E-A not cleared (slow→fast feedback
  harms fast delivery).
- `BIDIRECTIONAL_BOTH_CLEARED_RETENTION_GUARD_UNHEALTHY`, `BIDIRECTIONAL_CONSOLIDATION_AT_FLOOR`,
  `BIDIRECTIONAL_CONSOLIDATION_LOST` — as E3c/E3d arm classifications.
- Secondary mechanisms (`e6-capture-on-replay`, `e6-metaplastic`): each arm classified with its own
  co-primary family (`REPLAY_...` / `META_...`); mechanism readings `M2_REPLAY_CAPTURE_WINS` /
  `M2_REPLAY_CAPTURE_NOT_ABOVE_BOUNDARY`, `M3_META_HISTORY_SPECIFIC` /
  `M3_META_HISTORY_NEUTRAL_VS_RANDOM`. A secondary mechanism is "supported" only if its own arm
  clears both co-primary endpoints (informative ≥25% floor) + retention guard healthy AND its
  mechanism contrast (M2/M3) is cleared. If a supported secondary mechanism exists while the
  primary does not clear both, the reading is `SECONDARY_MECHANISM_CLEARS_NEEDS_REPLICATION` (record
  mechanism; **no 6L port without explicit approval**).
- `TASK_NOT_LEARNED_AT_FAST` / `TASK_NOT_LEARNED_AT_MID` if the gate fails.
- Fast reading: gate only (`LEARNABLE_RUN_MID` / `TASK_NOT_LEARNED_AT_FAST`); all endpoints and
  mechanisms are descriptive at fast.
- Falsification clauses: if bidirectional feedback / capture-on-replay / metaplasticity does not
  clear its controls (replay-without-capture at chance, capture-without-replay == boundary,
  meta_random matched-mean control, matched-extra-token) or breaks fast delivery (E-A fails) or
  remains below the 25% floor, record the negative honestly; if any mechanism clears, record the
  exact mechanism and mark it a candidate for a later 6L port (not now).

## 6. Audit / leakage (pre-registered)

`plastic_8k_2l_e6.py audit` asserts: E3/E3c layout constants unchanged; train/dev episode streams
disjoint over the full mid prefix (39,064 train vs 512 dev, 0 identical 512-token episodes); no-state
probe at chance (recomputed via E3); frozen v1 ruler meta sha unchanged (`013f9f75d411f01f`,
read-only meta check, no frozen task file opened); parent module/config/protocol sha256 match the
committed values for E3, E3b, E3c, E3d and E4; all 20 read-only E3 (8), E3b (6) and E3c (6)
reference eval JSONs hashed and expected accuracies checked; gradient-path audit for all 4 new arms
(slow-term-only CE → zero engram parameter gradients; slow-only vs out_detach gradients identical
on every tensor; fast-term grads nonzero; slow readout tensor `requires_grad=False`); capture bank
invariance per arm (keys/vals/occ/util bitwise unchanged in-episode and bitwise equal to E3c
capture-off at identical init; w2/tag/e no autograd; mode-appropriate capture counts); init
equality (all state_dict keys bitwise equal to E3 engram arm); mechanism audits:
C-BIDIR-OFF (`e6-bidir-off` bitwise == `e3c-capture-slow`: logits, w2, bank, capture count),
C-BIDIR-FB (feedback changes logits; `fb=off` == bidir-off layer; fast_only disables feedback;
slow_only feedback norm 0; fb_norm > 0 default), C-REPLAY (1 ≤ default events ≤ 8; deterministic;
`replay_capture=off` leaves w2 == 0 and n_captures == 0 with events ≥ 1 logged; `replay=off`
bitwise == `e3c-capture-slow`; no_write → 0 events/w2 == 0), C-META (`meta=fixed` bitwise ==
`e3c-capture-learned`; adaptive vs fixed and adaptive vs random change w2; random deterministic;
permutation is a permutation of [0..7]; `cap_e6_theta` in [0.25, 0.375]); training trajectory audit
(2 tiny AdamW steps: `e6-bidir-off` bitwise == `e3c-capture-slow`; others recorded with max diff);
efficiency/state accounting (0 new params, 0 new persistent state floats).

## 7. Deliverables, commands, rental and no-harm boundaries

`plastic_8k_2l_e6.py` (`refs`, `snapshot-mid`, `audit`, `probe`, `train`, `eval`, `summarize`,
`smoke`, `sanity`, `layout`, `gradprobe`), `configs/plastic_8k_2l_e6.json`,
`tests/test_plastic_8k_2l_e6.py`, `local_plastic_8k_2l_e6_run.sh` (chunked ≤150 s runner, resumable
with cooling), `rental_e6_run.sh` + `build_e6_rental_bundle.sh` + `dist/e6_rental_bundle.tgz`
(validated: refs + audit + tests inside the bundle), this protocol, results
`plastic_8k_2l_e6_results_fast.{json,md}` (and `..._mid.{json,md}` only after the operator's
rental mid run), artifacts under `runs/plastic_8k_2l_e6/` (audit, probe, gradprobe, sanity, smoke,
fast/, exploratory_mid_snapshot/), README / readme_copy / PROJECT_INDEX sync, local commit of only
E6 files. No push, no rent by the worker, no local mid, no subagents, no website/docs edits;
parents E3/E3b/E3c/E3d/E4/E5/frozen suites/checkpoints untouched.

## 8. Post-run notes (added AFTER runs; NOT part of the pre-registration)

- **Fast pre-registered smoke run (local RTX 3050, 2026-12-25; 4 new arms, 300 steps × 4,096 =
  1,228,800 tokens; single training slice per arm 24.0–36.1 s, evals 31–41 s/arm, GPU slices well
  under the 3-min heat cap; label `FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE`):** pre-registered gate
  **PASSED** → `LEARNABLE_RUN_MID`; **all 4 arms learnable** (tail CE 0.902 / 0.904 / 0.908 /
  0.915; dev `true` 99.39–99.95% ≫ shuffled 13.1–13.3%, McNemar p≈0; `no_write` 11.57–11.91%;
  plain ref `2l-p0` `true` 11.50%). Fast readings are descriptive only; endpoints and mechanism
  readings are read at mid.
  - **Reproducibility control:** `e6-bidir-off` reproduced read-only E3c `e3c-capture-slow`
    exactly on every fast condition (`true` 99.66% / `slow_only` 93.48% / `fast_only` 100.00%,
    all condition ties; audit: bitwise forward/w2/bank/capture counts and bitwise params after 2
    training steps).
  - **MECH1 `e6-bidir` (slow→fast feedback) at fast (descriptive):** `true` **99.39%**
    (`fast_only` 100.00%, `wrong_value` 12.04%, `noisy_key` 12.84%, `mask_key` 11.47%,
    `shuffled_memory` 13.11%, `random_write` 13.06%, `no_write` 11.77%, `gateoff` 11.77%),
    `slow_only` **95.61%** (`slow_only_matched` 95.61%). Co-primary at fast: E-A vs E3c boundary
    99.66% = **−0.27 pp** (cluster CI [−0.49, −0.07], NI bootstrap p 0.00025 → inside the −2 pp
    margin, NI cleared); E-B `slow_only` vs matched 11.40% = **+84.20 pp** (CI [+83.08, +85.35],
    McNemar p≈0, ≥25% floor, informative). Within-checkpoint ablation `fb_off_true` = 99.73% vs
    `true` 99.39% (**−0.34 pp**, CI [−0.51, −0.17], p=0.00012): the feedback bias slightly
    depresses fast delivery; `fb_off_slow_only` = 95.61% (identical, as pre-registered). Paired
    M1 `e6-bidir` vs `e6-bidir-off` on `true` = **−0.27 pp** (CI [−0.49, −0.07], McNemar p
    0.0192, direction loss; NI cleared): at fast the slow→fast feedback is **non-inferior within
    the −2 pp margin but shows no later-retrieval gain and a small interference direction**
    (mechanism read descriptively as negative-at-fast; final verdict at mid). Feedback dynamics:
    `fb_norm` 0.25 (chunk-averaged; 0.5 per cue read), `fb_cos_r` 0.429, `slow_w2_norm` 0.0312
    (vs boundary 0.0282 — the trained encoders shift slightly because the softmax gradient sees
    the fed-back logits; the slow-term CE gradient is still exactly zero for every arm).
  - **MECH2 `e6-capture-on-replay` at fast (descriptive):** `true` **99.95%** (`fast_only`
    100.00%, controls 11.47–13.18%, `no_write` 11.79%, `gateoff` 11.79%), `slow_only` **96.97%**
    (`slow_only_matched` 96.97%). E-A vs boundary = +0.29 pp (NI cleared); E-B vs matched 11.40%
    = **+85.57 pp** (CI [+84.47, +86.65], p≈0, informative). Mechanism contrast M2 vs read-only
    E3c boundary `slow_only` 93.48% = **+3.49 pp** (CI [+2.81, +4.22], McNemar p≈0, Holm p≈0 →
    cleared at fast, descriptive); vs the same checkpoint's `capture_no_replay` plug
    (`slow_only` 95.83%) = **+1.15 pp** (CI [+0.56, +1.76], p=0.00044). Controls behave exactly
    as pre-registered: `replay_no_capture_true` 100.00% / `replay_no_capture_slow_only` 11.79%
    (chance: replay without capture gives no slow memory); `capture_no_replay_true` 99.90% /
    `capture_no_replay_slow_only` 95.83%. Replay events: 8 per episode — every chunk-1 cue read
    was recognized and replayed (`rep_frac_of_cue_reads` 0.5 chunk-averaged = 1.0 within chunk 1;
    `rep_s_max` 0.9996, `rep_w` 0.994, `cap_w2_norm` 0.033) — replay-opened capture consolidates
    at least as well as boundary capture at fast (positive candidate; mid will decide).
  - **MECH3 `e6-metaplastic` at fast (descriptive):** `true` **99.54%**, `slow_only` **91.50%**
    (`slow_only_matched` 91.48%), controls 11.47–13.26%, `no_write` 11.57%. E-A vs boundary =
    −0.12 pp (NI cleared); E-B vs matched 11.40% = **+80.10 pp** (CI [+78.91, +81.32], p≈0,
    informative). But the mechanism contrasts are **negative at fast**: vs matched-mean random
    permutation control `meta_random_slow_only` **93.21%**, adaptive history-ordered threshold
    `slow_only` is **−1.71 pp** (CI [−2.20, −1.25], McNemar p≈0, Holm p≈0 → not cleared,
    direction loss); vs fixed-threshold read-only `e3c-capture-learned` `slow_only` 94.26% it is
    **−2.76 pp** (CI [−3.49, −2.03], p≈0; `true` −0.34 pp). `cap_e6_theta` = 0.3125 exactly
    (the ladder mean; range [0.25, 0.375] as pre-registered, realized S = all 8 writes captured).
    Honest reading: raising the induction threshold monotonically after prior captures
    **attenuates later writes** and hurts consolidation on this taskbed — randomizing the same
    threshold ladder does better than the monotone history rule; recorded as a negative candidate.
  - **Retention guard at fast (honest):** healthy for `e6-capture-on-replay` (`true` 99.95% vs
    `fast_only` 100%, p=0.5 ns), **flagged unhealthy** for `e6-bidir` (99.39%), `e6-bidir-off`
    (99.66%) and `e6-metaplastic` (99.54%) because `true` is below `fast_only` by 0.34–0.61 pp
    with exact McNemar p < 0.05 — the same fast-only pattern E3d flagged for all arms (E3c
    boundary itself was flagged at fast, −0.34 pp; at mid E3c boundary was healthy). All drops
    are inside the −2 pp E-A margin; no rule changed. If this persists at mid the pre-registered
    readings are `BIDIRECTIONAL_BOTH_CLEARED_RETENTION_GUARD_UNHEALTHY` / `REPLAY_...` /
    `META_...` accordingly.
  - Efficiency: 0 new parameters (7,066,922 total; +280,106 added); added FLOPs/token 31,984
    (bidir) / 31,982 (bidir-off) / 32,488 (replay) / 32,056 (metaplastic) i.e. total 13,796,080 /
    13,796,078 / 13,796,584 / 13,796,152 vs dense parent 16,254,464; 0 new persistent state
    floats; peak VRAM ~322 MiB; wall-clock as above.
  - **Audit:** 0 train/dev overlap over the full mid prefix (39,064 train vs 512 dev), probe at
    chance (cue lookup 0.1284, Markov 0.0), frozen v1 meta sha unchanged, E3 + E3b + E3c + E3d +
    E4 parent hashes and all 20 read-only reference evals (8 E3 + 6 E3b + 6 E3c) verified
    (sha256 + expected accuracies), gradient-path audit passes for all 4 arms
    (`slow_term_engram_nonzero = []`, slow-only vs out_detach gradients identical on every
    tensor, readout tensor `requires_grad=False`), capture bank invariance (keys/vals/occ/util
    bitwise unchanged and == E3c capture-off; w2/tag/e no autograd), init bitwise equal to the E3
    engram arm, mechanism audits all pass (C-BIDIR-OFF bitwise == `e3c-capture-slow`; feedback
    active/ablatable/off in fast_only+slow_only; C-REPLAY events 7/8, `replay_capture=off` w2 == 0,
    `replay=off` bitwise == boundary, no_write 0 events; C-META `meta=fixed` bitwise ==
    `e3c-capture-learned`, adaptive ≠ fixed ≠ random, deterministic permutation), training
    trajectory audit passes (`e6-bidir-off` bitwise == `e3c-capture-slow` after 2 steps; the
    other arms' small trajectory divergence recorded and explained); 22 CPU tests pass.
- **Exploratory mid prepared for the operator (NOT run by the worker; no local mid):**
  `rental_e6_run.sh` + `build_e6_rental_bundle.sh` + `dist/e6_rental_bundle.tgz` (sha256 in
  `dist/e6_rental_bundle.sha256` and README/PROJECT_INDEX; validated in an unpacked copy: refs ok
  (20 evals), audit ok, 22 CPU tests OK, `snapshot-mid` writes the isolated snapshot manifest;
  bundle contains the read-only E3/E3b/E3c/E3d/E4 parents + the 20 reference eval JSONs + their
  train.jsons + frozen meta). Operator command on a rented 4090: `bash rental_e6_run.sh --budget
  mid --device cuda` (4,883 steps × 4,096 = 20,000,768 tokens per arm × 4 arms, resumable
  250-step checkpoints, `snapshot-mid` before training, all conditions/plugs + arm-specific
  control conditions + summarize; copy back the two mid results files,
  `exploratory_mid_snapshot/snapshot_manifest.json`, `evals/eval_e6-*.json`, `e6-*/train.json`,
  `e6-*/train_log.jsonl`). Co-primary endpoints (E-A NI −2 pp vs read-only E3c boundary 99.93%;
  E-B superiority vs `e3-engram-matched` 12.60% at ≥25% floor), mechanism family M1/M2/M3, Holm
  families, falsification rule and reading rules are unchanged; mid remains
  `EXPLORATORY_MID_NOT_PREREGISTERED`. Mid results are recorded after the rental run.
- **e6-delayed:** remains DEFERRED (no arm trained or claimed).
