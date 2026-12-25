# E3c — Capture-gated engram consolidation: fast engram delivery at ~100% + slow-only consolidation via E4-style tag/capture transfer and an isolated readout — pre-registered protocol (card `t_c4f1e540`)

Parents: `engram_replay_consolidation_protocol.md` + `plastic_8k_2l_e3.py` (card `t_ae000ebd`,
E3, commit `1fa89f1`), `plastic_8k_2l_e3b_protocol.md` + `plastic_8k_2l_e3b.py` (card
`t_ec1f5139`, E3b, commits `4c30ba2`/`dcad941`), `tag_capture_cascade_protocol.md` +
`plastic_8k_2l_e4.py` (card `t_9ed5e777`, E4, commit `63efa46`; mechanism donor, not a
dependency), `plastic_8k_2l_protocol.md` (card `t_247094ac`, 2L minimal-cortex 8k plastic
skeleton, seed 20261224, stats convention), `plastic_8k_protocol.md` (card `t_b68d52d0`),
`pattern_separation_completion_protocol.md` (card `t_dfc29030`, E2). This addendum only
describes **E3c**.

Status: every constant, mechanism, arm, budget, endpoint, bar and verdict rule below is fixed
in `plastic_8k_2l_e3c.py` + `configs/plastic_8k_2l_e3c.json` **before any fast or exploratory-mid
training or evaluation**. Parent modules (`plastic_8k.py`, `plastic_8k_2l.py`,
`plastic_8k_2l_e2.py`, `plastic_8k_2l_e2c.py`, `plastic_8k_2l_e3.py`, `plastic_8k_2l_e3b.py`,
`plastic_8k_2l_e4.py`), all old arms/checkpoints, E3/E3b/E4 results and eval JSONs and frozen
suites are **not modified**; E3c lives in a new isolated module with artifacts under
`runs/plastic_8k_2l_e3c/`. Fast work is local only; no rental spend by the worker, no push, no
subagents, no docs/website edits outside README/readme_copy/PROJECT_INDEX sync. **No text data
is used** (no corpus/dev/v1/v2 tasks, no frozen ruler, no text NTP in the mix), so frozen-ruler
no-harm is **not applicable** and is not run; frozen v1/v2 task files are never opened (a
read-only meta sha check is part of audit). E3 reference arms (`e3-engram-replay`,
`e3-engram-matched`, `2l-p0`, `2l-p1`) and E3b reference arms (`e3b-replay-detach`,
`e3b-replay-frozen-fast`, `e3b-replay-signal`) are reused **read-only** from their runs dirs
(hashes and expected accuracies recorded in audit); they are not retrained.

## 1. Why E3c (what E3 and E3b actually showed)

E3 exploratory mid (20M tokens, single seed, exploratory) showed the **coupled-gradient
trade-off**: the fast engram delivered 85.52% `true` (vs plain 12.33% / dense 12.08%), the slow
system consolidated (`slow_only` 30.00% vs matched-extra-token 12.60%, above the 25% floor), but
the matched control reached 100.00% `true` → primary comparison **−14.48 pp `HARM_REGRESSION`**.
Mechanism: the only path from the slow system into the fast branch was the **outer slow-readout
CE term** (`r_slow = gate * slow_scale * ((q @ W1) @ w2)` inside the shared `w_out(total)`); its
gradient through `q` and the content gate collapsed the sparse key geometry (`write_novelty`
0.576 vs 0.979, 16.6% of writes overwriting, `read s_max` 0.906 vs 0.991).

E3b exploratory mid isolated the interference path arm by arm (E3's inner replay already
detached its targets and updated only `w2`): `e3b-replay-detach` (stop-grad `q`, `gate`; slow
term reaches `slow_scale` + `w_out.weight`) and `e3b-replay-frozen-fast` (additionally
stop-grad `w_out.weight` for the slow term; slow term reaches `slow_scale` only) restored
fast `true` delivery to **100.00%** and key separation (`write_key_pair_cos` 0.120 / 0.143,
`bank_key_pair_cos` 0.0075 / 0.0094, novelty 0.981 / 0.975, `s_max` 0.988 / 0.983) — but
`slow_only` fell to **12.52% / 12.89%** (matched 12.60%, ns; reading
`HARM_REMOVED_CONSOLIDATION_LOST`). `e3b-replay-signal` (E3 coupling + training-only key
separation anchor) stayed at 100.00% true and reached `slow_only` 14.89% (formally cleared,
below the 25% floor).

**Code-level diagnosis of E3b (fixed before E3c is written, from the read-only E3b outputs):**
the E3b diagnostic `slow_only_matched` — slow readout direction rescaled to the fast readout
amplitude — reached **98.66% (`detach`) / 97.97% (`frozen-fast`)** at mid. The consolidated slow
adapter was therefore intact: `replay_cos` 0.874, `slow_dir_r_cos` 0.874, `slow_w2_norm` 0.132.
What was broken was the **slow readout calibration**: the fixed rank-16 basis `W1` (std
`0.1/sqrt(16)`) shrinks the query feature (`q @ W1` ~ 0.1) and the inner-SGD `w2` (norm 0.13),
so the slow readout amplitude was `slow_r_norm` ≈ **0.001** against the fast readout
`read_r_norm` ≈ **1.000** (`slow_scale` 0.234, gate 0.884): a 3-orders-of-magnitude handicap in
the residual stream that the fast path (which solves the task) never has to fix. E3b's "lost
consolidation" was thus a **readout amplitude artefact** of the shared-scale E3 readout, not a
missing slow memory. E3c fixes exactly that and also makes consolidation event-driven:

1. **isolated, amplitude-calibrated slow readout** (`r_slow = gate.detach() *
   normalize((q.detach() @ W1) @ w2) * 1.0`, decoded with a stop-grad copy of `w_out`): the
   direction comes from the consolidated slow weights, the amplitude is the fast readout's
   natural unit amplitude (value codes are L2-normalised, the fast readout is a convex top-2
   combination, `read_r_norm` ≈ 1), and the slow term sends **zero** CE gradient into every
   parameter. This is the E3b `slow_only_matched` diagnostic promoted to the pre-registered
   architecture.
2. **event/capture-driven slow consolidation** (E4 rule ported to the E3 rank-16 slow basis):
   the E3 utility-weighted inner replay is replaced by an eligibility/tag cascade over engram
   write events; at a pre-registered capture event the tag is transferred into `w2` and
   consumed. There is no inner SGD and no replay CE gradient into anything.

E3c keeps the E3 fast engram bank, taskbed, stream, init, params, loss, optimizer and budgets
**identical** to E3/E3b.

## 2. Candidate arms (3 new, zero new parameters; exact frozen/detached tensors)

All new arms use the identical 2L/8k plain skeleton + E3 `EngramLayer` geometry and init stream
(seed 20261224; backbone + engram params bitwise equal to the E3 engram arms at init, asserted
in tests/audit): `N=32` slots, key `d_k=512` top-k 16 softplus+L2, value `d_v=64` L2,
content-triggered novelty write, top-2 cosine read K=3 cleanup, content-feature gate, fixed
random rank-16 slow basis `W1` (E3 init). All three add **0 new parameters** (7,066,922 total,
+280,106 added, same as E3/E3b engram arms). The E3 inner replay (`EngramLayer._replay`) is
inherited but **never called** in E3c. The E3 fast bank logic (encode, novelty allocation /
overwrite, bank state, cleanup read, content gate) is byte-for-byte the E3 rule.

**Capture cascade (E4 rule, pre-registered constants):** per-episode state adds eligibility `e`
(R×dv = 16×64), intermediate tag `tau` (16×64), last-event times, token offset, pending flag and
capture counter (2,048 cascade floats + 1,024 `w2` floats). At each engram **write event** (value
token preceded by a key token; globally 8 writes at pos 2,4,…,16):
- key feature `f = k.detach() @ W1.detach()` (rank 16), value code `v` detached, outer `f ⊗ v`;
- fast eligibility `e ← e·exp(−Δt/tau_e) + eta_e·(f ⊗ v)` with `tau_e = 4` tokens (never read out);
- saturating soft-threshold induction `g_ind = e · sigmoid(kappa·(|e| − theta))` with
  `kappa = 4.0`, `theta = 0.25`;
- intermediate tag `tau ← tau·exp(−Δt/W) + g_ind` with capture window `W = 256` tokens (= CTX,
  the tag survives one chunk boundary);
- **capture transfer** at the pre-registered event: `w2 ← w2·exp(−Δt/tau_slow) +
  eta_capture·S_t·tau_now` with `tau_slow = 4096`, `eta_e = eta_capture = 1.0`; the capture
  consumes the tag (`tau ← 0`). The transfer uses only detached tensors (no grad history) and
  leaves `keys/vals/occ/util` bitwise unchanged.

| arm | role | capture event / signal `S_t` | slow readout |
|---|---|---|---|
| `e3c-capture-slow` | **PRIMARY confirmatory** | **write-phase → read-phase episode boundary**: first forward after a chunk with writes = first token of chunk 1 (global pos **256**); all 8 writes at pos 2..16 are in-window with lags 254..240 tokens → tag decay `exp(−lag/256)` = 0.371–0.392; `S_t = 1` | `r_slow = gate.detach() * normalize((q.detach() @ W1) @ w2) * 1.0`; `out = F.linear(r_fast, W_out) + F.linear(r_slow, W_out.detach())` |
| `e3c-capture-learned` | SECONDARY mechanism | **endogenous** capture at each write event whose E3 write novelty `n_t = clamp(1 − max_sim_before_write, 0.05, 1) >= 0.5` (= `tau_alloc`: novel allocation vs overwrite); `S_t = 1[n_t >= 0.5]`; no boundary marker | identical |
| `e3c-capture-off` | CONTROL (ablation) | identical bank, cascade trace and readout plumbing; transfer ablated (`S_t ≡ 0`) → `w2` stays bitwise zero | identical (slow readout identically zero) |

Reference arms reused **read-only**: `e3-engram-replay` (7,066,922; E3 primary, 85.52% mid true /
30.00% mid slow_only), `e3-engram-matched` (7,066,922; matched-extra-token control, 100.00% mid
true / 12.60% mid slow_only), plain `2l-p0` (6,786,816), dense parent `2l-p1` (7,574,800),
`e3b-replay-detach` (7,066,922; 100.00% mid true / 12.52% mid slow_only — the E-A comparator),
`e3b-replay-frozen-fast`, `e3b-replay-signal`.

**Exact frozen/detached tensor claims (tested on CPU, recorded in audit):**
- (C1) **Capture invariance**: the capture transfer leaves bank `keys`, `vals`, `occ`, `util`
  bitwise unchanged (`torch.equal` before/after in the same episode) and the full-episode bank
  is bitwise equal to the `e3c-capture-off` control at identical init weights; only `w2`
  changes. `e3c-capture-off` `w2` stays bitwise zero over the whole episode.
- (C2) **Slow-term isolation**: with the fast readout disabled (`flags={"fast":"off"}`, slow
  term only), the CE gradient on **every engram parameter** (`ln_k`, `w_k`, `ln_v`, `w_v`,
  `cleanup`, `gate_mlp`, `w_out`, `slow_scale`) is exactly zero; the same run with the readout
  cut from the graph (`{"fast":"off","out_detach":True}`) has identical logits/CE and identical
  gradients on every tensor (so the slow term contributes **zero** parameter gradient). The slow
  readout tensor itself carries no autograd graph (`requires_grad == False`) for arbitrary
  `q`, `gate`, `w2` inputs, and the capture state (`e`, `tau`, `w2`) is built from detached ops.
- (C3) **Fast-term behaviour**: with the slow readout off (`flags={"slow":"off"}`) every fast
  engram tensor gets gradient `{cleanup, gate_mlp, ln_k, ln_v, w_k, w_v, w_out}` and
  `slow_scale` gets none — identical to E3/E3b.
- (C4) **Init equality**: at init (seed 20261224) all three new arms and the E3 engram arms are
  bitwise equal in `state_dict` (backbone + engram params + buffers, including `slow_w1`).
- (C5) `e3c-capture-off` forward is exactly the fast-only forward (slow term identically zero).

## 3. Taskbed, skeleton and stream (identical to E3, unchanged)

- Skeleton: unmodified 2L/8k `TwoLLM` plain skeleton (d_model 384, 2 layers, 6 heads, ctx 256,
  vocab 8192, d_ff 1536, learned abs positions restarting per chunk, tied embeddings, from
  scratch, seed 20261224). Backbone init stream identical to `2l-p0`.
- Taskbed: E3's learnability-gated controlled associative recall (`plastic_8k_2l_e3.py`
  functions imported read-only): 512 tokens = 2 chunks of 256; chunk 0 `WRITE_MARK` pos 0, 8
  `[key, value]` pairs pos 1..16 (keys distinct from 8 symbols `6000..6007`, values uniform from
  `6100..6107`, fresh random mapping per episode), filler to pos 255 (241-token cross-boundary
  gap to the first cue key at global pos 257); chunk 1 8 `[CUE_MARK, key, SENT]` queries pos
  256..279 with gold = pair value supervised at key position (local 1,4,…,22), trailing filler.
  64 supervised tokens/step (8 episodes/step × 8 queries).
- Cue mixture train: `true` 0.70 / `noisy_key` 0.15 / `mask_key` 0.15. Dev: 512 episodes
  (4,096 queries) with conditions `true`, `noisy_key`, `mask_key`, `shuffled_memory`,
  `random_write`, `no_write`, `wrong_value` (rolled gold on the true pass) and plugs
  `slow_only` (fast readout off), `fast_only` (slow readout off), `gateoff`, plus post-hoc
  diagnostic `slow_only_matched` (slow direction rescaled to the fast amplitude; carried over
  from E3 as a diagnostic — for E3c arms it coincides with the default unit-amplitude readout).
  Train/dev RNG streams identical to E3: `np.random.default_rng([20261224,101,idx])` /
  `[20261225,201,idx]`.
- Objective/optimizer: identical to E3/E3b: mean CE over the 64 supervised answer tokens per
  step, full-vocab softmax, AdamW lr 5e-4 → 5e-5 cosine with linear warmup, betas (0.9, 0.95),
  wd 0.1, grad clip 1.0, bf16 autocast on CUDA, fp32 engram math. No separation anchor, no
  replay loss, no text NTP. A `gateoff`/`slow_off`/`fast_off` plug only affects evaluation,
  never training. Identical data order for every arm.

## 4. Budgets, isolation, chunking and heat (identical to E3/E3b)

- **fast** (pre-registered smoke/learnability gate): 300 steps × 4,096 = 1,228,800 tokens,
  warmup 30, log_every 25, ckpt_every 100; all 3 new arms trained and evaluated; label
  `FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE`. E3/E3b fast references (7 arms) reused read-only.
  Run locally on the RTX 3050 in short slices (≤150 s, ≥20–30 s cooling).
- **exploratory mid** (**NOT pre-registered evidence**, isolated snapshot only): 4,883 steps ×
  4,096 = 20,000,768 tokens, warmup 300, log_every 50, ckpt_every 250; label
  `EXPLORATORY_MID_NOT_PREREGISTERED`; arms = 3 new arms trained + 7 read-only references.
  **Do NOT run mid locally** (laptop heat policy). Mid is created only in an isolated snapshot
  `runs/plastic_8k_2l_e3c/exploratory_mid_snapshot/` (code copy + manifest with sha256 of
  module/protocol/config/parent E3 + E3b + budget constants + label) written before any mid
  training; mid training refuses to start unless the manifest exists and matches the current
  module sha. Mid runs **only on a rented 4090 operated by the user** via
  `rental_e3c_run.sh` + `dist/e3c_rental_bundle.tgz` and only if the fast learnability gate
  passes.

## 5. Evaluation, pre-registered endpoints, diagnostics and verdict rules

**Dev evaluation** (identical to E3): 512 dev episodes × 8 queries = 4,096 query rows per
condition, episode cluster ids (512 clusters); metric = top-1 associative recall accuracy
(chance 12.5%); also NLL/token. Paired tests reuse the E3/E2c convention: exact two-sided
McNemar on paired discordant query rows; 512-episode cluster bootstrap 95% CI (pooled) and
query-level paired bootstrap 95% CI (N_BOOT=4000, seed 1234).

**Co-primary endpoints (pre-registered; Holm m = 2; primary candidate arm
`e3c-capture-slow`):**
- **E-A — fast true delivery non-inferior to E3b detach**: `e3c-capture-slow` `true` top-1
  minus read-only E3b mid `e3b-replay-detach` `true` top-1 (100.00%) with **non-inferiority
  margin −2.0 pp**. Cleared iff point diff ≥ −2.0 pp **and** the 95% cluster bootstrap CI lower
  bound > −2.0 pp **and** the 95% query paired bootstrap CI lower bound > −2.0 pp **and** the
  one-sided paired episode-cluster bootstrap non-inferiority p-value (`H0: diff ≤ −2 pp`,
  RNG seed 1235, N_BOOT=4000, +1 smoothing) is < .05 after Holm (m=2) over {E-A, E-B}. Exact
  two-sided McNemar p vs the comparator is reported (descriptive). The same comparison vs
  read-only `e3-engram-matched` (100.00%) is reported as a secondary check. Rationale: the
  endpoint is a non-inferiority gate (we must not lose > 0–2 pp of the restored 100% delivery).
- **E-B — slow-only consolidation restored**: `e3c-capture-slow` `slow_only` top-1 minus
  matched-extra-token reference `e3-engram-matched` `slow_only` top-1 (12.60%, E3 mid read-only)
  > 0, with both 95% CIs excluding 0, exact two-sided McNemar Holm p < .05 (m=2), **and** the
  arm's `slow_only` accuracy ≥ 25% (2× chance informative floor). A comparison without the
  floor is reported as formal-only / uninformative.

The secondary arm (`e3c-capture-learned`) is evaluated with the identical two comparisons in
its own Holm m=2 family and is labeled **SECONDARY/EXPLORATORY**; the control arm
(`e3c-capture-off`) is evaluated with the same family **descriptively** (expected at chance;
pre-registered ablation check: `slow_only` ≤ 25% and `true` = `fast_only` within 2 pp).
Endpoints are defined on the exploratory mid (20M) run; at the pre-registered fast smoke the
E3/E3b fast replay/detach references are already at 100% `true` and `slow_only` is at floor, so
endpoints are not read at fast and only the fast learnability gate is read there (the fast
condition table including `slow_only` is reported as a diagnostic).

**Pre-registered diagnostics (reported for all arms, all conditions):** all E3 conditions
(`true`, `wrong_value`, `noisy_key`, `mask_key`, `shuffled_memory`, `random_write`, `no_write`,
`slow_only`, `fast_only`, `gateoff`, `slow_only_matched`), NLL/token, E3 engram statistics
(`write_novelty`, `write_max_sim_pre`, `write_alloc_frac`, `bank_active`, overwrite counts,
read `s_max`, `read_gate`, `read_r_norm`, `slow_r_norm`, `slow_dir_r_cos`, `slow_scale`,
`slow_w2_norm`), key-separation diagnostics (`write_key_pair_cos`, `bank_key_pair_cos`) and
capture diagnostics (`cap_tag_norm`, `cap_decay`, `cap_w2_norm`, `cap_signal`, `n_captures`,
`write_outer_norm`, `tag_ind_norm`, `e_norm`, `tau_norm`). Efficiency: params, added params,
analytic added FLOPs/token (capture breakdown), peak VRAM, measured step time/tok/s; state
floats. Gradient-path / capture audit (tiny model, CPU) records per-arm C1–C5.

**Retention guard (per new arm, pre-registered, same as E3/E3b):** no significant harm of
adding the slow path over `fast_only` on `true` (diff < 0 and McNemar p < .05 is harm);
`no_write` and `mask_key` top-1 ≤ 25%; `true` > `shuffled_memory` (McNemar p < .05); non-target
conditions reported and not spuriously improved; retention guard health is required for the
top "separation supported" reading.

**Fast learnability gate (pre-registered, same as E3/E3b):** the task is learnable at fast iff
at least one new arm simultaneously shows (i) dev `true` top-1 ≥ 40% OR tail train answer CE
(mean of last two logged steps) ≤ 1.60 nats, (ii) dev `true` > `shuffled_memory` on the same
arm with exact McNemar p < .05, (iii) dev `no_write` top-1 ≤ 25%; plus finite loss / valid
tied weights and plain `2l-p0` E3 fast reference `true` ≤ 20% (11.50%). If the gate passes →
prepare/mark the exploratory mid for the operator; if it fails → stop and report
`TASK_NOT_LEARNED_AT_FAST` honestly.

**Mid reading rules (pre-registered):**
- `CAPTURE_SEPARATION_SUPPORTED` — primary arm clears E-A (non-inferior) AND E-B (informative
  gain at ≥25% floor) AND its retention guard is healthy AND the capture-off control passes the
  pre-registered ablation check (slow_only ≤ 25%, w2 zero). → first unified fast-engram +
  slow-capture prototype; candidate for a 6L/8k port card only; **no 6L/rental growth without
  explicit approval**.
- `CAPTURE_CONSOLIDATION_AT_FLOOR` — E-A cleared, E-B formally cleared but winner < 25% floor.
- `CAPTURE_CONSOLIDATION_LOST` — E-A cleared, E-B not cleared (consolidation genuinely requires
  coupled gradients; trade-off recorded honestly).
- `FAST_DELIVERY_LOST` — E-A not cleared (fast delivery dropped > 2 pp vs E3b detach; capture
  still interferes). Report gradient-path audit + key-separation diagnostics to localize.
- `BOTH_CLEARED_RETENTION_GUARD_UNHEALTHY` — both endpoints cleared but retention guard
  unhealthy.
- Secondary arms: same classification prefixed `SECONDARY_<arm>_`; control arm prefixed
  `CONTROL_<arm>_` (descriptive). If a secondary arm clears both while the primary does not,
  record `SECONDARY_ARM_CLEARS_BOTH_NEEDS_REPLICATION`.
- `TASK_NOT_LEARNED_AT_FAST` / `TASK_NOT_LEARNED_AT_MID` if learnability thresholds fail
  (optimization/taskbed issue, not evidence about the mechanism).

**Falsification clauses (pre-registered):** if capture consolidation cannot clear the
matched-extra-token comparison / 25% floor → record that consolidation genuinely requires
coupled gradients (no spin); if fast delivery drops again (> 2 pp vs E3b detach) → record that
capture/isolated readout still interferes and localize via diagnostics; if both endpoints clear
→ first unified fast-engram + slow-capture prototype, candidate for a 6L/8k port only, never
auto-scaled to 6L/rental.

## 6. Audit / leakage (pre-registered)

`plastic_8k_2l_e3c.py audit` asserts: E3 layout constants unchanged (write phase chunk 0,
cues chunk 1, 241-token cross-boundary gap, symbol-id disjointness and vocab range); boundary
capture geometry (write positions 2..16, boundary pos 256, lags 254..240, tag decay
0.371–0.392); train/dev episode stream disjointness over the full mid prefix (39,064 train
episodes vs 512 dev, 0 identical 512-token episodes); no-state probe at chance (recomputed via
E3 probe); frozen v1 ruler meta sha unchanged (`013f9f75d411f01f`, read-only meta check, no
frozen task file opened); E3 parent module/config/protocol sha256 match the committed values
(`plastic_8k_2l_e3.py` sha `8b9b8994…`) and E3b parent module/config/protocol sha256 match
(`plastic_8k_2l_e3b.py` sha `a8b5cec0…`); all read-only E3 (8) and E3b (6) reference eval JSONs
are hashed and their expected accuracies checked; no text data used; gradient-path audit
(C2/C3), capture bank invariance (C1), slow-readout detach audit and init equality (C4) recorded
for all three new arms. Any failure raises.

## 7. Deliverables and commands

`plastic_8k_2l_e3c.py` (`refs`, `snapshot-mid`, `audit`, `probe`, `train`, `eval`, `summarize`,
`smoke`, `sanity`, `layout`, `gradprobe`), `configs/plastic_8k_2l_e3c.json`,
`tests/test_plastic_8k_2l_e3c.py`, `local_plastic_8k_2l_e3c_run.sh` (chunked ≤150 s runner,
resumable with cooling), `rental_e3c_run.sh` + `build_e3c_rental_bundle.sh` +
`dist/e3c_rental_bundle.tgz` (validated: refs + audit + tests inside the bundle), this protocol,
results `plastic_8k_2l_e3c_results_fast.{json,md}` (and `..._mid.{json,md}` only after the
operator's rental mid run), artifacts under `runs/plastic_8k_2l_e3c/` (audit, probe, sanity,
smoke, gradprobe, fast/, exploratory_mid_snapshot/), README / readme_copy / PROJECT_INDEX sync,
local commit of only E3c files. No push, no rent by the worker, no local mid, no subagents, no
website/docs edits; parents/E3/E3b/E4/frozen suites/checkpoints untouched.

## 8. Post-run notes (added AFTER runs; NOT part of the pre-registration)

- **Fast pre-registered smoke run (local RTX 3050, 2026-12-25; 3 new arms, 300 steps × 4,096 =
  1,228,800 tokens; training slices ≤120 s, GPU well under the 3-min cap):** pre-registered
  gate **PASSED** → `LEARNABLE_RUN_MID`.
  - `e3c-capture-slow` `true` **99.66%** (nll 0.179, 4,082/4,096), `fast_only` 100.00%,
    `slow_only` **93.48%**, `slow_only_matched` 93.46%, `wrong_value`
    12.01%, `noisy_key` 12.79%, `mask_key` 11.47%, `shuffled_memory` 13.21%, `random_write`
    13.09%, `no_write` 11.91%, `gateoff` 11.91%.
  - `e3c-capture-learned` `true` 99.88% (nll 0.188), `slow_only` **94.26%**, `fast_only` 100.00%,
    controls 11.47–13.18%.
  - `e3c-capture-off` (CONTROL) `true` 100.00%, `slow_only` **11.45%** (= chance), `w2`
    bitwise zero → ablation check **passed**.
  - Learnability gate (all three arms learnable): tail CE 0.904 / 0.904 / 0.907, `true` ≫
    `shuffled_memory` (McNemar p≈0), `no_write` ≤ 12.26%; plain ref `2l-p0` 11.50%.
  - **Fast reading of the co-primary family is descriptive only** (endpoints are defined on the
    exploratory mid): E-A `e3c-capture-slow` `true` 99.66% vs read-only E3b fast detach 100.00%
    = −0.34 pp (cluster CI [−0.54, −0.17]) → inside the −2 pp margin, bootstrap NI p = 0.00025;
    E-B `slow_only` 93.48% vs read-only E3 matched fast 11.40% = +82.08 pp (CI [+80.83, +83.30],
    McNemar p≈0), far above the 25% floor.
  - **Honest notes:** (i) the inherited retention guard flags `e3c-capture-slow` **unhealthy** at
    fast because `true` (99.66%) is 14 queries below `fast_only` (100.00%, exact McNemar
    p = 1.2e-4): a −0.34 pp degradation, inside the E-A non-inferiority margin but formally a
    significant harm under the guard rule carried over from E3/E3b; `capture-learned` and
    `capture-off` guards are healthy. If the same tiny degradation persists at mid, the
    pre-registered reading would be `BOTH_CLEARED_RETENTION_GUARD_UNHEALTHY`, not
    `CAPTURE_SEPARATION_SUPPORTED`; this is recorded as-is and no rule is changed. (ii) The
    logged `slow_r_norm` / `slow_dir_r_cos` diagnostics average over all 16 key-token read
    positions, including the 8 write-chunk positions where `w2 = 0` before capture; chunk-1-only
    slow readout amplitude is ≈ `read_gate` ≈ 0.56 (unit direction) and chunk-1-only
    `slow_dir_r_cos` ≈ 0.84 (as in `capture-learned`'s 0.852 undiluted mean because its captures
    happen in chunk 0). (iii) wall-clock at fast: 24.8 / 27.2 / 22.8 s per arm vs dense parent
    21.0 s (E3b fast 19.9 s) — the Python event loop adds modest overhead; VRAM 322 MiB.
  - Fast diagnostics: key separation preserved (`write_key_pair_cos` 0.6675 / 0.6608 / 0.6653,
    `bank_key_pair_cos` 0.0011 / 0.0011 / 0.0008, `write_novelty` 0.9961, `read_s_max` 0.9997,
    `read_gate` 0.556); capture stats `cap_tag_norm` 0.0563 / 0.0316, `cap_decay` 0.3916,
    `slow_w2_norm` 0.0282 / 0.1569 / 0.0.
  - Audit: 0 train/dev overlap over the full mid prefix (39,064 train episodes vs 512 dev),
    probe at chance (cue lookup 0.1284, Markov 0.0), frozen v1 meta sha unchanged, E3 + E3b
    parent hashes and all 14 read-only reference evals (8 E3 + 6 E3b) verified (sha256 +
    expected accuracies); gradient-path audit passes for all 3 arms (slow-term-only CE reaches
    zero engram parameters; slow-only vs readout-cut gradients identical on every tensor; fast
    engram grads nonzero as E3; readout tensor `requires_grad=False`), capture bank invariance
    passes (keys/vals/occ/util bitwise unchanged in-episode and bitwise equal to `capture-off`;
    `w2`/tag state built with no autograd), init bitwise equal to the E3 engram arm; 23 CPU
    tests pass. Fast results: `plastic_8k_2l_e3c_results_fast.{json,md}`; artifacts under
    gitignored `runs/plastic_8k_2l_e3c/`.
- **Exploratory mid prepared for the operator (NOT run by the worker; no local mid):**
  `rental_e3c_run.sh` + `build_e3c_rental_bundle.sh` + `dist/e3c_rental_bundle.tgz` (sha256
  recorded in `dist/e3c_rental_bundle.sha256` and README, 2.55 MB; E3c module sha256
  `145decf0443e76c4e303adcdb1d0d362f6b1218fed643ea0bb1247adcf06a5cb`; contains the read-only
  parents E3/E3b + the 14 reference eval JSONs + their train.jsons + frozen meta + audit/probe/
  gradprobe/refs/sanity jsons + tests). The bundle was validated locally in an unpacked copy:
  `refs` ok (14 evals), `audit` ok (overlap 0, grad/capture passes, init equality), 23 CPU tests
  OK, `snapshot-mid` writes the isolated snapshot manifest. Operator command on a rented 4090:
  `bash rental_e3c_run.sh --budget mid --device cuda` (4,883 steps × 4,096 = 20,000,768 tokens
  per arm × 3 arms, `--budget mid` default, resumable 250-step checkpoints, `snapshot-mid`
  before training, all conditions/plugs + summarize; copy back the two mid results files,
  `exploratory_mid_snapshot/snapshot_manifest.json`, `evals/eval_e3c-*.json`, `e3c-*/train.json`,
  `e3c-*/train_log.jsonl`). Pre-registered constants, endpoints (E-A non-inferiority margin
  −2 pp vs `e3b-replay-detach` 100.00%; E-B superiority vs `e3-engram-matched` 12.60% at ≥25%
  floor), Holm m=2 families, floors and reading rules are unchanged; mid remains
  `EXPLORATORY_MID_NOT_PREREGISTERED`. Mid results are recorded after the rental run.
