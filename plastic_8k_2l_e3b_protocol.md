# E3b — Stabilize engram replay: detach/freeze the fast engram from slow replay to keep slow-only consolidation (30.0% vs 12.6%) while restoring fast true delivery (85.5% → 100%) — pre-registered protocol (card `t_ec1f5139`)

Parents: `engram_replay_consolidation_protocol.md` + `plastic_8k_2l_e3.py` (card `t_ae000ebd`, E3,
commit `1fa89f1`), `plastic_8k_2l_protocol.md` (card `t_247094ac`, 2L minimal-cortex 8k plastic
skeleton, seed 20261224, stats convention), `plastic_8k_protocol.md` (card `t_b68d52d0`),
`pattern_separation_completion_protocol.md` (card `t_dfc29030`, E2), `oracle_memory_ceiling_protocol.md`
(card `t_d0b7cb05`, E1), `plastic_8k_2l_e2_protocol.md` (card `t_f70a94e0`, E2b),
`plastic_8k_2l_e2c_protocol.md` (card `t_7da4e6d9`, E2c) and `tag_capture_cascade_protocol.md`
(card `t_9ed5e777`, E4; sibling, not a dependency). This addendum only describes **E3b**.

Status: every constant, mechanism, arm, budget, endpoint, bar and verdict rule below is fixed
in `plastic_8k_2l_e3b.py` + `configs/plastic_8k_2l_e3b.json` **before any fast or exploratory-mid
training or evaluation**. Parent modules (`plastic_8k.py`, `plastic_8k_2l.py`,
`plastic_8k_2l_e2.py`, `plastic_8k_2l_e2c.py`, `plastic_8k_2l_e3.py`, `plastic_8k_2l_e4.py`),
all old arms/checkpoints, E3/E4 results and eval JSONs and frozen suites are **not modified**;
E3b lives in a new isolated module with artifacts under `runs/plastic_8k_2l_e3b/`. Local only:
no rental, no push, no subagents, no docs/website edits outside README/readme_copy/PROJECT_INDEX
sync. **No text data is used** (no corpus/dev/v1/v2 tasks, no frozen ruler, no text NTP in the
mix), so frozen-ruler no-harm is **not applicable** and is not run; frozen v1/v2 task files are
never opened (a read-only meta sha check is part of audit). E3 reference arms
(`e3-engram-replay`, `e3-engram-matched`, `2l-p0`, `2l-p1`) are reused **read-only** from
`runs/plastic_8k_2l_e3/{fast,exploratory_mid_snapshot}/evals/` (hashes recorded in audit); they
are not retrained.

## 1. Why E3b (and what E3 actually did wrong)

E3 exploratory mid (20M tokens, single seed, exploratory): engram delivery works
(`e3-engram-replay` `true` 85.52% vs `2l-p0` 12.33% / `2l-p1` 12.08%, Holm p≈0), slow
consolidation exists (`slow_only` 30.00% vs matched-extra-token `slow_only` 12.60%, +17.41 pp
CI [15.99, 18.77], Holm p≈0, above the 25% informative floor), efficiency is strong (added
params 280,106 vs dense 787,984; added FLOPs/token 32,712 vs 2,490,368; peak VRAM 321 vs
632 MiB) — but the matched-extra-token control reached `true` **100.00%** vs replay arm
85.52% → literal reading `HARM_REGRESSION`. Mechanism diagnostics in E3: the replay arm's
sparse key geometry collapsed (`write_novelty` 0.576 vs 0.979, 16.6% of writes overwrite,
6.7/32 active slots, read `s_max` 0.906 vs 0.991), while the matched arm's slow direction was
orthogonal (`slow_dir_r_cos` 0.007) and `slow_scale` shrank to 0.042.

**Code-level diagnosis (fixed before E3b is written, from reading `plastic_8k_2l_e3.py` at
`1fa89f1`):**
1. E3's inner replay (`EngramLayer._replay`) **already detaches** everything from the fast
   branch: `q_rep = keys.detach()`, `v_rep = vals.detach()`, `w_rep = util.detach()*occ.detach()`,
   and the `R=2` inner SGD updates only `w2` via `torch.autograd.grad(loss, [w2_cur])`, returning
   `w2_cur.detach()`. So the inner replay loss/SGD **cannot** push fast keys/values apart and
   is **not** the source of the harm. A naive "detach the replay loss" arm would be a no-op.
2. The only path from the slow/replay system into the fast engram branch is the **outer
   forward readout term** in the joint CE loss:
   `r_slow = gate * slow_scale * ((q · W1_detached) · w2_detached)`,
   `total = r_fast + r_slow`, `out = W_out(total)`.
   Its CE gradient reaches: (i) `q` (the query key code) → `w_k`, `ln_k`, `tok_emb`/backbone
   and the stored bank keys; (ii) the shared content gate `gate_mlp` (and via `[s_max, margin,
   s_max·occ_frac]` back into keys/q); (iii) the shared decoder `w_out`; (iv) `slow_scale`.
   E3's collapsed key geometry is consistent with path (i)/(ii): making `q` linearly decodable
   to the value codes via `W2` reduces key separation.
3. E3b therefore tests, arm by arm, **which outer gradient path causes the interference**, by
   putting stop-gradients / parameter freezes on exactly those tensors while leaving the
   mechanism, taskbed, stream, init, params, loss and budgets identical to E3.

## 2. Candidate arms (3 new, zero new parameters; exact frozen/detached tensors)

All new arms use the identical 2L/8k plain skeleton + E3 `EngramLayer` geometry and init
stream (seed 20261224; backbone + engram params bitwise equal to E3 engram arms at init,
asserted in tests): `N=32` slots, key `d_k=512` top-k 16 softplus+L2, value `d_v=64` L2,
content-triggered novelty write, top-2 cosine read K=3 cleanup, content-feature gate,
utility-weighted replay `R=2` inner SGD lr 1.0 on rank-16 per-episode `W2` over fixed `W1`.
All three add **0 new parameters** (7,066,922 total, +280,106 added, same as E3 engram arms).
Inner replay (`_replay`) is byte-for-byte the E3 rule in all arms (targets detached; bank
`keys`/`vals`/`occ`/`util` bitwise unchanged by `_replay`, asserted in tests/audit).

| arm | role | slow readout in forward (training + eval) | fast-branch params receiving slow-term gradient |
|---|---|---|---|
| `e3b-replay-detach` | **PRIMARY confirmatory** | `r_slow = gate.detach() * slow_scale * ((q.detach() · W1) · w2)`, shared decoder `out = w_out(r_fast + r_slow)` | only `w_out.weight` (shared decoder) + `slow_scale`; **zero** gradient to `w_k`, `ln_k`, `ln_v`, `w_v`, `cleanup`, `gate_mlp`, `tok_emb`/backbone, stored keys/values |
| `e3b-replay-frozen-fast` | secondary mechanism | identical forward values to `detach`, but slow term is decoded with a stop-gradient copy of `w_out.weight`: `out = F.linear(r_fast, W_out) + F.linear(r_slow, W_out.detach())` | **none** — only `slow_scale` receives gradient from the slow readout term; every fast-branch parameter trains only from the fast readout path |
| `e3b-replay-signal` | secondary mechanism | full E3 joint coupling (no detach): `r_slow = gate * slow_scale * ((q · W1) · w2)`, `out = w_out(r_fast + r_slow)`; PLUS explicit separation-preserving, negative-free anchor during training: `L_sep = 1.0 * mean_{i<j} ReLU(cos(k̃_i, k̃_j) − 0)` on the dense pre-top-k normalized key projections `k̃ = L2(softplus(w_k(LN(tok_emb(key_i)))))` of the 8 write keys (hinge penalizes only positive similarity excess; no repulsion for negative similarity) | same as E3 (`q`, `gate`, `w_out`, `slow_scale`) plus `L_sep` gradient into `w_k`/`ln_k`/`tok_emb` |

Reference arms reused **read-only** from E3 (not trained here): `e3-engram-replay`
(7,066,922 params; parent primary), `e3-engram-matched` (7,066,922; matched-extra-token
control), plain `2l-p0` (6,786,816), dense parent `2l-p1` (7,574,800).

**Exact invariance claims (tested on CPU and recorded in audit):**
- (I1) For every arm, the inner replay call `_replay` leaves `keys`, `vals`, `occ`, `util`
  bitwise unchanged (`torch.equal` before/after).
- (I2) With the fast path disabled (`flags={"fast":"off"}`, slow-term-only CE), the gradient
  norms on `engram.{ln_k,w_k,ln_v,w_v,cleanup,gate_mlp}` are exactly zero for
  `e3b-replay-detach` and `e3b-replay-frozen-fast`; `w_out.weight` is exactly zero for
  `e3b-replay-frozen-fast` and nonzero for `e3b-replay-detach`; `slow_scale` is nonzero for
  all three; and for `e3b-replay-signal` all listed fast-branch tensors have nonzero gradient
  from the slow term (same as E3).
- (I3) At init (same seed), backbone and engram parameters are bitwise equal across all new
  arms and the E3 engram arms; in eval mode at init, bank keys/vals/occ/util/w2 and fast
  readout stats are bitwise equal across variants.
- (I4) `e3b-replay-detach` and `e3b-replay-frozen-fast` have identical forward values for
  given weights (they differ only in backward); `e3b-replay-signal` forward equals E3.

## 3. Taskbed, skeleton and stream (identical to E3, unchanged)

- Skeleton: unmodified 2L/8k `TwoLLM` plain skeleton (d_model 384, 2 layers, 6 heads, ctx 256,
  vocab 8192, d_ff 1536, learned abs positions restarting per chunk, tied embeddings, from
  scratch, seed 20261224). Backbone init stream identical to `2l-p0`.
- Taskbed: E3's learnability-gated controlled associative recall (`plastic_8k_2l_e3.py`
  functions imported read-only): 512 tokens = 2 chunks of 256; chunk 0 `WRITE_MARK` pos 0,
  8 `[key, value]` pairs pos 1..16 (keys distinct from 8 symbols `6000..6007`, values uniform
  from `6100..6107`, fresh random mapping per episode), filler to pos 255 (241-token
  cross-boundary gap to first cue key at pos 257); chunk 1 8 `[CUE_MARK, key, SENT]` queries
  pos 256..279 with gold = pair value supervised at key position (local 1,4,...,22), trailing
  filler. 64 supervised tokens/step (8 episodes/step × 8 queries).
- Cue mixture train: `true` 0.70 / `noisy_key` 0.15 / `mask_key` 0.15. Dev: 512 episodes
  (4,096 queries) with conditions `true`, `noisy_key`, `mask_key`, `shuffled_memory`,
  `random_write`, `no_write`, `wrong_value` (rolled gold on the true pass) and plugs
  `slow_only` (fast readout off), `fast_only` (slow readout off), `gateoff`, plus post-hoc
  diagnostic `slow_only_matched` (slow readout direction rescaled to fast amplitude; carried
  over from E3 as a diagnostic, training unaffected). Train/dev RNG streams identical to E3:
  `np.random.default_rng([20261224,101,idx])` / `[20261225,201,idx]`.
- Objective/optimizer: identical to E3: mean CE over the 64 supervised answer tokens per step,
  full-vocab softmax, AdamW lr 5e-4 → 5e-5 cosine with linear warmup, betas (0.9, 0.95), wd
  0.1, grad clip 1.0, bf16 autocast on CUDA, fp32 engram math. For `e3b-replay-signal` ONLY,
  the training objective is `CE + L_sep` (defined above); eval loss/predictions are CE only.
  A `gateoff`/`slow_off` plug only affects evaluation, never training.
- Identical data order for every arm (init stream and batch stream identical to E3).

## 4. Budgets, isolation, chunking and heat (identical to E3)

- **fast** (pre-registered smoke/learnability gate): 300 steps × 4,096 = 1,228,800 tokens,
  warmup 30, log_every 25, ckpt_every 100; all 3 new arms trained and evaluated; label
  `FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE`. E3 fast references (4 arms) reused read-only.
- **exploratory mid** (**NOT pre-registered evidence**, isolated snapshot only): 4,883 steps ×
  4,096 = 20,000,768 tokens, warmup 300, log_every 50, ckpt_every 250; label
  `EXPLORATORY_MID_NOT_PREREGISTERED`; arms = 3 new arms trained + 4 E3 references read-only.
  Mid is created only in an isolated snapshot `runs/plastic_8k_2l_e3b/exploratory_mid_snapshot/`
  (code copy + manifest with sha256 of module/protocol/config/parent E3 + budget constants +
  label) written before any mid training; mid training refuses to start unless the manifest
  exists and matches the current module sha. **Mid runs only if the fast learnability gate
  passes.** No full 140M/280M, no rental.
- **Chunking/heat**: local training in ≤150 s slices with `--resume` (≤3 min GPU cap on the
  4 GB RTX 3050) and ≥20–30 s cooling between chunks; pause and preserve the resume checkpoint
  if the laptop heats (GPU ≥80 °C) or the user asks; eval/summarize as separate stages.

## 5. Evaluation, pre-registered endpoints, diagnostics and verdict rules

**Dev evaluation** (identical to E3): 512 dev episodes × 8 queries = 4,096 query rows per
condition, episode cluster ids (512 clusters); metric = top-1 associative recall accuracy
(chance 12.5%); also NLL/token. Paired tests reuse the E3/E2c convention: exact two-sided
McNemar on paired discordant query rows; 512-episode cluster bootstrap 95% CI (pooled) and
query-level paired bootstrap 95% CI (N_BOOT=4000, seed 1234).

**Co-primary endpoints (pre-registered; Holm m = 2; primary candidate arm =
`e3b-replay-detach`):**
- **E-A — fast true delivery restored**: `e3b-replay-detach` `true` top-1 minus parent
  reference `e3-engram-replay` `true` top-1 (85.52%, E3 mid eval read-only) > 0, with both 95%
  CIs excluding 0 in the improving direction and exact McNemar p < .05 after Holm (m=2) over
  {E-A, E-B}; winner ≥ 25% floor (satisfied by construction if true is near 85–100%).
- **E-B — slow-only consolidation retained**: `e3b-replay-detach` `slow_only` top-1 minus
  matched-extra-token reference `e3-engram-matched` `slow_only` top-1 (12.60%, E3 mid eval
  read-only) > 0, with both 95% CIs excluding 0, exact McNemar Holm p < .05, **and** the arm's
  `slow_only` accuracy ≥ 25% (2× chance informative floor). A comparison without the floor is
  reported as formal-only / uninformative.
The two secondary mechanism arms (`e3b-replay-frozen-fast`, `e3b-replay-signal`) are evaluated
with the identical two comparisons over the identical read-only references, each in its own
Holm m=2 family, and are labeled **SECONDARY/EXPLORATORY mechanism arms** (not the
confirmatory family). Endpoints E-A/E-B are defined on the exploratory mid (20M) run; at the
pre-registered fast smoke the parent E3 fast replay arm was already at 100%, so the endpoints
are not informative at fast and only the fast learnability gate is read there.

**Pre-registered diagnostics (reported for all arms, all conditions):** all E3 conditions
(`true`, `wrong_value`, `noisy_key`, `mask_key`, `shuffled_memory`, `random_write`, `no_write`,
`slow_only`, `fast_only`, `gateoff`, `slow_only_matched`), NLL/token, E3 engram statistics
(`write_novelty`, `write_max_sim_pre`, `write_alloc_frac`, `bank_active`, overwrite counts,
read `s_max`, `read_gate`, `slow_scale`, `slow_dir_r_cos`, `replay_mse`, `replay_cos`) plus two
new key-separation diagnostics computed identically in every arm/condition:
`write_key_pair_cos` (mean off-diagonal cosine of the dense pre-top-k normalized write-key
projections among the 8 written keys) and `bank_key_pair_cos` (mean off-diagonal cosine among
occupied post-top-k bank keys). Efficiency: params, added params, analytic added FLOPs/token
(signal penalty FLOPs reported separately), peak VRAM, measured step time/tok/s. Gradient-path
audit (tiny model, CPU) records per-arm whether slow-term CE gradients reach
`{ln_k, w_k, ln_v, w_v, cleanup, gate_mlp, w_out, slow_scale}` and whether fast-term
gradients do, plus the `_replay` bitwise invariance (I1).

**Retention guard (per new arm, pre-registered, same as E3):** no significant harm of adding
the slow path over `fast_only` on `true` (diff < 0 and McNemar p < .05 is harm); `no_write`
and `mask_key` top-1 ≤ 25%; `true` > `shuffled_memory` (McNemar p < .05); non-target
conditions reported and not spuriously improved; retention guard health is required for the
top "restores both" reading.

**Fast learnability gate (pre-registered, same as E3):** the task is learnable at fast iff at
least one new arm simultaneously shows (i) dev `true` top-1 ≥ 40% OR tail train answer CE
(mean of last two logged steps) ≤ 1.60 nats, (ii) dev `true` > `shuffled_memory` on the same
arm with exact McNemar p < .05, (iii) dev `no_write` top-1 ≤ 25%; plus finite loss / valid
tied weights and plain `2l-p0` E3 fast reference `true` ≤ 20% (11.50%). If the gate passes →
run exploratory mid; if it fails → stop and report `TASK_NOT_LEARNED_AT_FAST` honestly.

**Mid reading rules (pre-registered):**
- `DETACH_RESTORES_BOTH` — primary arm clears E-A (informative gain) AND E-B (informative
  gain at ≥25% floor) AND its retention guard is healthy. → candidate for an E4/scaling
  follow-up card only; **no 6L/rental growth without explicit approval**.
- `HARM_REMOVED_CONSOLIDATION_AT_FLOOR` — E-A cleared, E-B formally cleared but winner < 25%
  floor (consolidation collapsed to floor).
- `HARM_REMOVED_CONSOLIDATION_LOST` — E-A cleared, E-B not cleared (trade-off recorded
  honestly).
- `HARM_PERSISTS` — E-A not cleared (delivery not restored vs parent replay arm); report
  which of keys/values/readout/gate still receive slow-term gradients from the audit and the
  key-separation diagnostics to localize the residual interference.
- Secondary arms: same classification prefixed `SECONDARY_<arm>_`; if a secondary arm clears
  both while the primary does not, record `SECONDARY_ARM_CLEARS_BOTH_NEEDS_REPLICATION`.
- `TASK_NOT_LEARNED_AT_FAST` / `TASK_NOT_LEARNED_AT_MID` if learnability thresholds fail
  (optimization/taskbed issue, not evidence about the mechanism).

**Falsification clauses (pre-registered):** if detach removes the harm but also kills the
slow_only gain → record the trade-off honestly (no spin); if harm persists in all arms →
localize whether replay gradients hit keys, values, readout or gate via the gradient-path
audit and diagnostics; if both endpoints are restored → candidate for E4/scaling follow-up
only, never auto-scaled to 6L/rental.

## 6. Audit / leakage (pre-registered)

`plastic_8k_2l_e3b.py audit` asserts: E3 layout constants unchanged (write phase chunk 0,
cues chunk 1, 241-token cross-boundary gap, symbol-id disjointness and vocab range);
train/dev episode stream disjointness over the full mid prefix (39,064 train episodes vs 512
dev, 0 identical 512-token episodes); no-state probe at chance (recomputed via E3 probe);
frozen v1 ruler meta sha unchanged (`013f9f75d411f01f`, read-only meta check, no frozen task
file opened); E3 parent module/config/protocol sha256 match the committed E3 values
(`plastic_8k_2l_e3.py` sha `8b9b8994c8ca6fba909fe8cd2d4c4549541c83e16405795b2f679c3d103d0bea`,
config `1bf3184caa65c3ba…`, protocol `478a330446ecedf9…`) and all read-only E3 reference
eval JSONs are hashed; no text data used; gradient-path audit and `_replay` bitwise invariance
recorded. Any failure raises.

## 7. Deliverables and commands

`plastic_8k_2l_e3b.py` (`snapshot-mid`, `audit`, `probe`, `train`, `eval`, `summarize`, `smoke`,
`sanity`, `layout`, `gradprobe`), `configs/plastic_8k_2l_e3b.json`,
`tests/test_plastic_8k_2l_e3b.py`, `local_plastic_8k_2l_e3b_run.sh` (chunked ≤150 s runner,
resumable with cooling), this protocol, results `plastic_8k_2l_e3b_results_fast.{json,md}` and
`plastic_8k_2l_e3b_results_mid.{json,md}` (only if the fast learnability gate passes), artifacts
under `runs/plastic_8k_2l_e3b/` (audit, probe, sanity, smoke, fast/, exploratory_mid_snapshot/),
README / readme_copy / PROJECT_INDEX sync, local commit of only E3b files. No push, no rent, no
subagents, no website/docs edits; parents/E3/E4/frozen suites/checkpoints untouched.

## 8. Post-run notes (added AFTER runs; NOT part of the pre-registration)

- **Fast pre-registered smoke run (local RTX 3050, 2026-12-25; 3 new arms, 300 steps × 4,096 =
  1,228,800 tokens; chunked ≤150 s slices, GPU 55–60 °C):** pre-registered gate **PASSED** →
  `LEARNABLE_RUN_MID`. `e3b-replay-detach` / `e3b-replay-frozen-fast` / `e3b-replay-signal`
  `true` = **100.00% / 100.00% / 100.00%** (nll 0.191 / 0.194 / 0.162) vs `2l-p0` 11.50%,
  `2l-p1` 11.38%, E3 fast refs replay/matched 100.00%; controls shuffled 13.16%, random_write
  13.06%, no_write 11.5–12.2%, noisy 12.89%, mask 11.47%, wrong_value 12.08%; `slow_only` at
  floor at fast (12.43 / 11.94 / 11.52%; E3 fast replay ref 12.18%); `slow_only_matched`
  97.80 / 98.34 / 90.53%; retention guards healthy for all three. Co-primary endpoints E-A/E-B
  are **not read at fast** (pre-registered: fast is a smoke only; the E3 fast replay ref is
  already at 100%). New diagnostics at fast (true pass): `write_key_pair_cos` 0.6828 / 0.6503 /
  0.0004 (signal anchor drives dense write-key cosine to ~0); `bank_key_pair_cos` 0.0009 /
  0.0005 / 0.0000. Audit: 0 train/dev overlap over the full mid prefix, probe at chance, frozen
  v1 sha unchanged, E3 parent hashes + all 8 read-only E3 reference eval JSONs verified
  (sha256 + expected accuracies); gradient-path audit passes for all 3 arms (exact slow-term
  coupling: detach = {slow_scale, w_out.weight}, frozen-fast = {slow_scale}, signal = all
  fast-branch engram tensors, with bitwise-zero slow-term gradient on fast-branch tensors for
  the two detached arms); `_replay` bank invariance (keys/vals/occ/util bitwise unchanged)
  passes; 19 CPU tests pass (incl. init bitwise equality with the E3 engram arms and forward
  equivalence I4). Fast results: `plastic_8k_2l_e3b_results_fast.{json,md}`; artifacts under
  gitignored `runs/plastic_8k_2l_e3b/`.
- **Exploratory mid execution (user direction after the pre-registration and after the fast
  run):** the long local mid run is **not** started on the laptop (laptop heat policy); instead
  an isolated rental bundle `dist/e3b_rental_bundle.tgz` (sha256
  `1a5b5008e6b031a78a2cfe20c1cb9724caf7bd14d2547c843c01b6bc0af45c41`, E3b module sha256
  `a8b5cec06436fd070ac43174d3b32dd2d3a75a55ff4cba7a71d36c2890156774`, containing parents, the
  8 read-only E3 reference evals + E3 train.jsons, frozen meta) and `rental_e3b_run.sh` are
  prepared to train the 3 new arms, evaluate all conditions/plugs and summarize on the rented
  RTX 4090 once free: `bash rental_e3b_run.sh --budget mid --device cuda` (optional `--chunked`
  with `MAX_SECONDS=150 COOL_SECONDS=25`; `snapshot-mid` is run on the host before any mid
  training; checkpoints every 250 steps; fully resumable). All pre-registered constants,
  endpoints, Holm m=2 families, floors and reading rules are unchanged; mid remains
  `EXPLORATORY_MID_NOT_PREREGISTERED`. Mid results were read after this note (see next bullet).
- **Exploratory mid run (rented RTX 4090, 2026-12-25; 4,883 steps × 4,096 = 20,000,768 tokens
  per arm × 3 new arms in the isolated snapshot; `EXPLORATORY_MID_NOT_PREREGISTERED`, single
  seed 20261224; copied back to `runs/plastic_8k_2l_e3b/exploratory_mid_snapshot/`, local
  `summarize --budget mid` reproduces the JSON reading with identical numbers; the rental
  instance was destroyed after copy-back):** pre-registered co-primary reading for the primary
  arm `e3b-replay-detach` = **`HARM_REMOVED_CONSOLIDATION_LOST`** — detach/freeze removes the
  E3 harm on fast delivery but removes the `slow_only` consolidation gain with it.
  - **Co-primary family (Holm m=2), `e3b-replay-detach`:** E-A `true` **100.00%** vs E3
    `e3-engram-replay` 85.52% = **+14.48 pp** (cluster CI [+13.89, +15.06], task CI
    [+13.40, +15.55], McNemar p≈0, Holm p≈0, above floor) → **cleared / informative**, fast
    delivery restored; E-B `slow_only` **12.52%** vs E3 `e3-engram-matched` 12.60% =
    **−0.07 pp** (cluster CI [−0.59, +0.44], McNemar p=0.8624, Holm p=0.8624) → **not
    cleared**, consolidation lost (below the 25% floor).
  - **Secondary arms (each in its own Holm m=2 family):** `e3b-replay-frozen-fast` `true`
    100.00% vs E3 replay +14.48 pp (Holm p≈0, cleared / informative); `slow_only` 12.89% vs
    matched 12.60% = +0.29 pp (CI [−0.39, +1.00], p=0.4778, not cleared) →
    `SECONDARY_e3b-replay-frozen-fast_HARM_REMOVED_CONSOLIDATION_LOST`.
    `e3b-replay-signal` `true` 100.00% (+14.48 pp, cleared / informative); `slow_only` 14.89%
    vs matched 12.60% = +2.29 pp (CI [+1.64, +2.98], Holm p≈0, formally cleared but **below
    the 25% informative floor**) → `SECONDARY_e3b-replay-signal_HARM_REMOVED_CONSOLIDATION_AT_FLOOR`.
  - **All conditions / controls (new arms):** `wrong_value` 12.08%, `noisy_key` 12.89%,
    `mask_key` 12.52%, `shuffled_memory` 13.16%, `random_write` 13.06%, `no_write` 12.43 /
    12.55 / 12.55%, `gateoff` same as `no_write`; `fast_only` 100.00%; `slow_only_matched`
    98.66 / 97.97 / 47.31%; retention guards **healthy** for all three (true>shuffled p≈0, no
    harm vs fast_only, gate selectivity true, true>no_write p≈0). E3 references unchanged
    read-only: `2l-p0` 12.33%, `2l-p1` 12.08%, E3 replay true 85.52% / slow_only 30.00% /
    slow_only_matched 35.25%, E3 matched true 100.00% / slow_only 12.60%.
  - **Mechanism / localization:** the coupled outer readout path — slow-term CE through `q`
    and `gate` (plus `w_out` in `frozen-fast`) — is the **shared cause of both effects**.
    Severing it restores fast key separation (`write_key_pair_cos` 0.120 / 0.143 / 3e-6,
    `bank_key_pair_cos` 0.0075 / 0.0094 / 0.0000, `write_novelty` 0.981 / 0.975 / 1.000,
    `write_max_sim_pre` 0.019 / 0.025 / 0.000, read `s_max` 0.988 / 0.983 / 0.986 vs E3
    replay: novelty 0.576, max_sim_pre 0.424, s_max 0.906, 16.6% of writes overwriting), but
    `slow_scale` falls to 0.234 / 0.289 (signal 1.191; E3 replay 1.155) and `slow_only`
    collapses to chance. The separation anchor (`signal`, E3 coupling + training-only `L_sep`)
    keeps `true` at 100% with near-orthogonal write keys yet reaches only 14.89% `slow_only`
    (below floor). Per the pre-registered falsification clause the trade-off is recorded
    honestly: **no arm both removes the harm and retains ≥25% slow-only consolidation.**
  - **Efficiency (mid):** all three arms 7,066,922 params (+280,106; dense parent +787,984),
    added FLOPs/token 32,712 (signal +6,256 training-only), train 190.7 / 180.0 / 167.6 s
    (dense 275.5 s), peak VRAM 315.9 / 315.9 / 317.8 MiB (dense 631.8 MiB), ~105–119k tok/s.
    Caveats: single seed, synthetic symbolic task (no text data), 2L/8k skeleton, mid
    exploratory (NOT pre-registered evidence). Results
    `plastic_8k_2l_e3b_results_mid.{json,md}`. No 6L/rental growth; a follow-up that tries to
    decouple consolidation from fast-key updates (e.g. a two-path objective) needs its own
    card and pre-registration.
