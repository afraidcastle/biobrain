# E8b — E8 language-integration autopsy (card `t_25452719`): pre-registered protocol

Status: **PRE-REGISTERED BEFORE ANY E8b ANALYSIS OR DIAGNOSTIC RUN.** Every definition,
grid, subset, rubric and decision rule below is fixed in this file and in
`configs/plastic_8k_2l_e8b.json` before E8b computes anything. E8b is a **read-only autopsy
+ integration-only intervention pre-registration**: no new mechanism, no 6L/8k port, no
training on the laptop (no local mid/full, no local 300-step smoke — see §7), no rental by
the worker, no push, no subagents, no edits to E8 code/results/checkpoints or any
parent/frozen asset. Only E8b files are added.

## 0. Frozen inputs (never modified; sha256 recorded in `configs/plastic_8k_2l_e8b.json`)

| file | sha256 |
|---|---|
| `plastic_8k_2l_e8.py` (E8 v3 module) | `339694996121089d15e0100def59c6446408b30df4bc83048ae172f5ffc860dd` |
| `plastic_8k_2l_e8_protocol.md` | `35e2346be1e2895bf874cb2aa684018197309a8393647bb9af943e834ba8e801` |
| `plastic_8k_2l_e8_results_full.json` | `107342f8fea413a0b54c866f81ca0b25d2ef50980ad19f8f054674bf810c7315` |
| `plastic_8k_2l_e8_results_full.md` | `bd925d38703d03bf1438b7eaf71b3724ad3130d03487fe7d9daee1fb47ad412b` |
| `plastic_8k_2l_e8_results_fast.json` | `a248d6e421704caa51400078a1c7c0f24cb943f94707c48529d327bc6b76874b` |
| `plastic_8k_2l_e8_results_fast.md` | `a6d3fe3fd52352c73262f6895f0ff9eca69aa4b1e74f21ea7a6a4627690cf103` |
| `configs/plastic_8k_2l_e8.json` | `7946f7bc44dd44a807511186eb18777c9393904a463b5f079a3a06c652cf78a7` |
| `tests/test_plastic_8k_2l_e8.py` | `d8ff4432cdcaae5760a9f9bc638533c969b1305635c8cc75a30949b663b0eea9` |
| `_archive/remote_e8_20261226/e8_results.tgz` | `3cab2dd4548ced9c2d05373166fe1e294d3f453e3b64b93f751f418939464960` |
| `_archive/.../full_snapshot/snapshot_manifest.json` | `efbd75c7f17c33d97069ff2dd6623e99f54df2a8be1e392b0fd26f2d371f9a8a` |
| `runs/plastic_8k_2l_e8/fast/e8-capture/ckpt.pt` | `2f325bc48dd1522e2ea83e8a210ff7684ef9ff6f65c8aa1128206b6537c2effe` |
| `runs/plastic_8k_2l_e8/fast/e8-capture-off/ckpt.pt` | `6a97c60f4256e8262e200ac4891d972501d136daa0d991f15882f53485f533f3` |
| `runs/plastic_8k_2l_e8/fast/e8-p0-obj001/ckpt.pt` | `0ee78cc70c1e8de8dac875051a662911e83f65ac051e5b901a177905d8394445` |
| `runs/plastic_8k_2l_e8/fast/e8-p1-obj001/ckpt.pt` | `d44ca8bc43f35bf4a8849ff41d09b9aa3f2c346c71950371f2ada27bb4edb0c2` |

Full-model checkpoints were NOT archived (only eval/val/train JSONs, `train_log.jsonl`,
snapshot manifest + code); full-model weight surgery is unavailable and no claim about full
weights is made. Full-budget numbers are the saved full evals/logs; any weight/activation
claim is from the **local 300-step fast checkpoints** and carries the label
**FAST_DIAGNOSTIC_NOT_SEMANTIC_EVIDENCE** (never generalised to the full 140M model as
semantic evidence).

E8 full context (read-only): verdict `CAPTURE_HARM_LANGUAGE`; 140M tokens/arm (34,179
steps × 4,096), seed 20261224, λ_ep = 0.01, frozen 8k dev ruler v1
(`013f9f75d411f01f`, 696 tasks). Reproduce the E8 headline numbers from the saved JSONs
before analysis (anchor check).

## 1. Step 1 — offline full-artifact decomposition (CPU; no training, no model load)

All computations read saved files. Definition of the reference: plain arm
`e8-p0-obj001` (6,786,816 params). Deltas are in BPB (= NLL/token / ln2 / 3.705
bytes/token) and in task counts for discrete families.

**A1. Harm size and granularity.**
- Per-arm and per-family summary tables (all 5 families × 4 arms + 11 plugs) from the saved
  full eval JSONs; cross-check every summary against `plastic_8k_2l_e8_results_full.json`.
- `lm_block` per-block (29 blocks, 8,192 tokens each) delta vs plain: token-weighted mean
  delta, min/median/max, number of blocks worse, exact two-sided sign-test p, number of
  blocks with delta > +0.02 BPB. (Saved evals contain ONLY 29 per-book 8,192-token aggregate
  rows for `lm_block` and per-task rows for the other families — there is NO per-token or
  per-position NLL in the saved full evals. The protocol previously expected a possible
  per-position analysis; this is stated explicitly as unavailable: the finest saved
  granularity is per-book block, so "position/token dependence" is tested only at the
  per-block level and no within-block claim is made.) Also report per-family per-book
  deltas for the other families only descriptively (per-task rows).
- Paired block bootstrap over the 29 block deltas (N_BOOT = 4000, seed 1234, percentile 95%
  CI) for arm-vs-plain and plug-vs-plain decomposition comparisons (descriptive; the E8
  confirmatory CIs are already fixed in `plastic_8k_2l_e8_results_full.json` and are quoted,
  not re-derived).

**A2. Read-path decomposition from the full eval plugs.**
For `e8-capture` (learned, `slow_off` = fast-only, `fast_off` = slow-only,
`gateoff` = `stateoff` = all readout off):
- `H_total = B(capture) − B(plain)`
- `H_fast_only = B(slow_off) − B(plain)` (arm's fast bank readout alone)
- `H_slow_only = B(fast_off) − B(plain)` (arm's slow readout alone)
- `H_alloff = B(gateoff) − B(plain)` and `H_alloff_state = B(stateoff) − B(plain)`
- marginal removal contributions: `D_fast = B(capture) − B(slow_off)` (removing fast
  readout from the full model), `D_slow = B(capture) − B(fast_off)`, total removable
  `D_all = B(capture) − B(gateoff)`; overlap/interaction `I = D_fast + D_slow − D_all`.
- Shares of `H_total`: `D_fast/H_total`, `D_slow/H_total`, `I/H_total`, `H_alloff/H_total`
  (signed; interpretable as slow readout share, fast readout share, interaction share,
  residual after all readout off).
For `e8-capture-off` (slow path bitwise zero): `H_total = B(arm) − B(plain)`,
`H_alloff = B(fast_off/gateoff/stateoff) − B(plain)` (assert the three off plugs equal
bitwise to 6 decimals), `D_fast = B(arm) − B(gateoff)`.
- Trunk-language integrity test: each engram arm's readout-off BPB vs plain
  (`gateoff − plain`, `stateoff − plain`) with per-block paired bootstrap CI; also
  val-NLL comparison of the trained checkpoints (saved `val` JSON: val NLL and val BPB).
- Recall decomposition (descriptive): `recall_far` learned vs each plug, task-level
  discordant pairs and exact McNemar p; same for `cloze_mc`/`recall_near`/`cloze_open`
  summary counts. Anchor to `plug` table in `results_full.json`.
- Split of harm into (i) **inference-time additive readout perturbation** (given the
  trained weights: removing the readout at inference restores BPB; quantified by
  `D_all` and `H_alloff`) vs (ii) **training-time effects beyond the readout** (trunk with
  readout off deviates from plain: `H_alloff`, and the cross-arm difference between the
  same active path in capture vs capture-off).

**A3. Training-log diagnostics (4 full `train_log.jsonl`; log_every = 25).**
- For each arm: record count, first/last step, tail = last 25% of logged records; mean of
  every `stats.*` field and every `weight_norms.*` field in the tail; trajectory at the
  logged record nearest each pre-registered step anchor
  [1, 250, 500, 1000, 2500, 5000, 10000, 15000, 20000, 25000, 30000, 34179] for
  `ce_ntp`, `ce_ep`, `ce_long`, `ce_short`, `loss`, and the engram stats `read_gate`,
  `read_s_max`, `read_r_norm`, `slow_r_norm`, `total_r_norm`, `slow_dir_r_cos`,
  `slow_read_abs`, `slow_w2_norm`, `cap_w2_norm`, `cap_tag_norm`, `bank_active`,
  `n_writes`, `n_alloc`, `n_overwrite`, `n_dropped`, `n_captures`, `write_novelty`,
  `write_alloc_frac`, `tau_norm`, `e_norm`, `bank_key_pair_cos`, `slow_scale`, and weight
  norms for engram params (`engram.*` keys present in logs).
- NTP loss gap vs plain: `gap_bpb(arm, s) = (ce_ntp_arm(s) − ce_ntp_plain(s)) / ln2 / 3.705`
  for capture and capture-off (logged steps aligned by exact step value). Report final gap,
  tail (last 25%) mean gap, and divergence onset = first logged step such that
  `gap_bpb >= +0.01` for that and **every** subsequent logged record (None if never).
  Also gap for `capture − capture-off`.
- Saturation/drift: OLS slope over the last 25% of logged records (per 1,000 steps) for
  `read_gate`, `read_s_max`, `slow_w2_norm`, `cap_w2_norm`, `bank_active`, `n_captures`,
  `n_writes`, `n_dropped`, `slow_r_norm`, `total_r_norm`, `slow_dir_r_cos`, `slow_read_abs`,
  `tau_norm`, `e_norm`; first vs last record; flags reported for "constant" (slope
  magnitude < 1e-4/1k steps and range < 1% of mean) vs "drift/saturate". Check explicitly
  whether `n_captures` is constant 2.4/step, `slow_w2_norm` saturates near ~10 (capture),
  `bank_active` near ~16-20/32.
- Descriptive Pearson correlations across logged steps (capture arm): `gap_bpb` vs
  `read_gate`, `read_r_norm`, `slow_r_norm`, `total_r_norm`, `slow_w2_norm`, `bank_active`.

## 2. Step 2 — local fast-checkpoint forward autopsy (read-only; **FAST_DIAGNOSTIC_NOT_SEMANTIC_EVIDENCE**)

Checkpoints: `runs/plastic_8k_2l_e8/fast/{e8-capture,e8-capture-off,e8-p0-obj001}/ckpt.pt`
(300 steps; sha256 above; each saved fast eval JSON's `checkpoint_sha256` is checked equal;
saved fast evals themselves remain untouched). CPU fp32 forward (no training, no parameter
mutation, no edit to frozen data/tasks/checkpoints); derived outputs go only to
`runs/plastic_8k_2l_e8b/`.

**B1. α intervention grid (read-only scaling of the engram side-path output).**
Output of the engram layer is `out = w_out(gate·r_fast) + w_out.detach()(gate·r_slow_unit)`;
the layer returns `x_out = x + out`. Implement in E8b by a forward wrapper around the
loaded model (flags untouched; weights untouched):
- **total readout scale** `α_total` on the whole `out` (both paths): grid
  **α ∈ {0, 0.01, 0.03, 0.1, 0.3, 1.0}**; `x_out(α) = x + α·out` (α=1 must equal the
  unmodified forward to atol 1e-6; α=0 must equal the `gateoff` forward to atol 1e-6).
  Run on `e8-capture`, `e8-capture-off`, `e8-p0-obj001` (p0 has no readout → α is a no-op
  control; run α=1 and α=0 only).
- **slow-only scale** `α_slow` on `r_slow` (r_fast unchanged): grid
  **{0, 0.1, 0.3, 1.0}** on `e8-capture` only (capture-off slow path is bitwise zero; p0
  none). Implemented by scaling `r_slow` before adding to the output (α_slow=1 == learned;
  α_slow=0 == `slow_off` plug to rounding).
- **fast-only scale** `α_fast` on `r_fast` (r_slow unchanged): grid
  **{0, 0.01, 0.03, 0.1, 0.3, 1.0}** on `e8-capture` and `e8-capture-off`. Implemented by
  exact additive decomposition: `out_fast = x_out(flags={slow:off}) − x`,
  `out_slow = x_out(total) − x_out(flags={slow:off})`; `x_out(α_fast) = x + α_fast·out_fast +
  out_slow`. Verify on a probe chunk that read flags do not alter the returned state and
  that α_fast=1 / α_fast=0 reproduce learned / `fast_off` to atol 1e-6.
All interpolation is **read-only geometry on the frozen fast weights**; no retraining.

**B2. Pre-registered evaluation subset and endpoints for B1.**
- `lm_block`: **first 10 blocks of the frozen family order** (`by_fam["lm_block"][:10]`,
  10 × 8,192 tokens) — primary language endpoint `mean NLL/token` → BPB (bytes/token 3.705).
- `recall_far`: **all 232 frozen tasks**, span-exact top-1 (primary), first-token top-1.
- `cloze_mc`: **all 174 frozen tasks**, accuracy.
- Anchor check: for each of the 3 checkpoints at α=1 (learned), also run the **full 29
  `lm_block` blocks** and report BPB vs the saved fast-eval BPB (GPU bf16) — difference is
  expected small (CPU fp32 vs GPU bf16); reported, not asserted bitwise equal. Also run the
  full 29 blocks at α=0 for capture/capture-off and compare to the saved `gateoff` plug
  (`lm_block` BPB on 29 blocks from the saved fast eval JSON) within the same tolerance.
- Each (arm, condition, α) records the 10-block BPB, per-block rows, `recall_far`
  correct/232 (and per-task rows), `cloze_mc` correct/174 (summary only + per-task correct
  flags). All rows saved in `runs/plastic_8k_2l_e8b/alpha_sweep.json`.
- Pre-registered reading of the α curves (diagnostic, fast only): "language harm removed at
  α" iff subset BPB(α) ≤ subset BPB(plain ckpt, α=1) + 0.02; "recall retained" iff
  recall_far(α) ≥ recall_far(learned at α=1); report the smallest α in the grid meeting
  harm-removal and its recall at that α. **Because the fast model's recall_far is 8/232 for
  every E8 fast arm (no recall signal at 300 steps), this curve is explicitly a fast
  diagnostic only and cannot establish or refute any intervention's recall utility.**

**B3. Activation / logit decomposition (fast checkpoints, α=1 vs α=0).**
- Stats collected per token batch on: `lm_block` first 2 blocks (2 × 8,192 tokens, chunked
  256), `recall_far` all 232 tasks, `recall_near` all 87 tasks (streaming, exact same
  chunking/state rules as E8Scorer): per-chunk `read_gate` (mean, sd, quantiles 10/50/90,
  fraction > 0.5 and > 0.9), `read_s_max`, `r_fast` norm, `r_slow` norm, `total_r_norm`,
  pre-engram hidden norm `‖x‖` (norm of block output entering engram), engram out norm
  `‖out‖`, ratio `‖out‖/‖x‖` (mean, quantiles, fraction > 0.05 / > 0.10 / > 0.25),
  `slow_dir_r_cos`, `slow_read_abs`, `bank_active`, `slow_w2_norm`, `r_slow` vs `r_fast`
  cosine. Compare capture vs capture-off vs p0 (p0 has no engram).
- Gate constancy check: gate sd/mean on `lm_block` and `recall_far`, fraction of rows with
  bank empty/invalid; classify gate as constant/trivial if sd < 0.01 or mean outside
  (0.05,0.95) — descriptive.
- Logit decomposition on pre-registered probes: `lm_block` first block (8192 tokens) and
  `recall_far` first 20 tasks in frozen order. For every scored token position, run the
  same state trajectory with readout on (learned α=1) and readout off (gate=0, same state
  — verified bitwise state equality), and record: per-token NLL_on, NLL_off, Δlogit vector
  = logits_on − logits_off; `‖Δlogit‖` mean, `‖logits_on‖` mean, cosine(Δlogit,
  logits_on − mean?) — report simply `‖Δlogit‖/‖logits‖`, top-1 agreement rate,
  mean/median ΔNLL (on − off), fraction of tokens with ΔNLL > 0 (readout hurts) and with
  ΔNLL < 0 (helps), and PPL ratio. For recall probes: does readout flip the gold answer
  toward/away from top-1 (counts). For "does slow direction predict LM token
  distribution": cosine between `w_out @ r_slow_unit` (slow contribution vector) and the
  LM hidden `x`, cosine between `out` and `x`, and cosine between `r_slow_unit` and
  `r_fast/‖r_fast‖` (already `slow_dir_r_cos`); also correlation across tokens between
  gate and ΔNLL sign — descriptive.
- Weight/init inspection: from each fast ckpt, parameter norms for engram submodules
  (`ln_k`, `w_k`, `ln_v`, `w_v`, `cleanup`, `w_out`, `gate_mlp`, `slow_scale`, `slow_w1`
  buffer) and backbone key norms (`tok_emb`, `blocks.0.qkv`, `blocks.0.fc1`, `ln_f`).
  Build a fresh model from the same config at seed 20261224 (`p8.seed_all(SEED)`, no
  training) to record **init** norms for each parameter; report init norm, final norm,
  growth ratio for `w_out`, `gate_mlp`, `w_k`, `w_v`, `cleanup`, `ln_k`, `ln_v`,
  `slow_scale` (scalar value init vs final), and whether `w_out` is zero-init at init
  (norm == 0) or non-zero. For full training (no full ckpts): report engram `weight_norms.*`
  from full `train_log.jsonl` first logged step vs final, and growth ratios.

## 3. Step 3 — hypothesis ranking (pre-registered evidence rubric)

Hypotheses (ranked by strength of evidence from §1–§2; labels SUPPORTED / PARTIAL /
CONTRADICTED with the exact numbers in each row):
- **H1 inference-time readout amplitude/interference**: readout is a sizeable additive
  perturbation (`‖out‖/‖x‖`, readout-off plugs restore plain-level BPB, α→0 recovers
  plain at fast while recall unchanged). SUPPORTED if readout-off BPB ≈ plain (|Δ| < 0.01
  and CI includes or is near 0) AND learned readout BPB > plain + 0.02 AND fast α sweep
  shows BPB monotonically improving toward α=0; CONTRADICTED if harm persists with readout
  off or α→0.
- **H2 gate/readout misalignment**: the readout direction is not aligned with the LM
  residual/token prediction (cos(engram out, hidden) low/negative; slow direction
  duplicates fast read direction rather than an LM-useful residual; logit decomposition
  shows ΔNLL > 0 on most tokens; gate open when bank read is irrelevant). SUPPORTED if
  cos(out, x) ≤ 0.1 or ΔNLL>0 fraction > 0.5 on lm_block, and/or `slow_dir_r_cos` high
  (slow and fast readouts aligned with each other, not with residual).
- **H3 training-time co-adaptation/trunk drift**: trunk weights themselves changed so that
  readout-off differs from plain or training loss gap reflects trunk compromise.
  SUPPORTED if readout-off BPB differs from plain by > +0.01 (CI excludes 0) OR training
  NTP loss divergence persists when readout is disabled by a stage/trunk test; CONTRADICTED
  if readout-off ≈ plain. (Cross-arm fast-only harm difference capture vs capture-off is
  reported as a co-adaptation-of-readout observation, not trunk drift.)
- **H4 optimization/init**: readout starts non-zero/active at step 1 and grows rapidly
  without warmup; `w_out` not zero-init or grows large; gate opens early. SUPPORTED if
  `w_out` init norm > 0 or reaches large growth (>2×) while readout is active from step 1,
  and/or step-1 engram readout is already non-negligible; PARTIAL otherwise.
- **H5 task/signal mismatch**: bank captures carry no language/recall utility: recall_far
  is not improved by readout-on vs capture-off/readout-off in full or fast; captures are
  dense local bigram writes (2.4/step, dropped/overwritten, 32-slot fill) that cannot
  deliver long-distance recall. SUPPORTED if full R-A capture vs capture-off recall_far
  not cleared AND readout-on recall_far ≤ readout-off plugs' recall_far in both arms.
- Final ranking lists hypotheses with evidence for/against and a one-line verdict.

## 4. Intervention decision (pre-registered)

- A **minimal integration-only fix** means ONE changed factor relative to E8, ≤3 new arms
  vs E8 read-only refs, matched tokens (140M/arm full budget), seed 20261224, params,
  objective and frozen data; no new mechanism. Candidate factors (pre-registered as a
  closed list; only a candidate supported by §1–§2 evidence may be registered):
  (I-a) constant readout output scale α0 < 1 (small positive, chosen from the fast α
  sweep's harm-removal point if it exists, e.g. α0 ∈ {0.1, 0.3}); (I-b) readout schedule:
  α(t)=0 for steps ≤ 500 then linear ramp to 1 by step 1000 (bank/train-bank warmup);
  (I-c) zero-init `w_out` (init-only change; both readout paths start at zero);
  (I-d) bank write/capture gating on explicit chunk boundaries/tags (write only at
  boundary, not dense 255 writes/chunk) — only if evidence says dense writes cause the
  readout content; otherwise not registered.
- **Local 300-step fast smoke is pre-registered NOT meaningful for intervention efficacy**
  for the success criterion: at fast budget all four E8 arms tie at 8/232 recall_far
  (zero recall signal; the E8 protocol itself says fast is a learnability/mechanism gate
  only) and language harm is +0.0023 BPB (100× smaller than the +0.053 full harm and far
  below the +0.02 margin). Therefore E8b will **not train any new arm locally** (no local
  smoke, no local mid/full). If a candidate is supported, E8b prepares a validated
  operator-run rental runner + bundle (the worker must not rent) for the smallest
  decisive test that matches E8 refs: full-budget 34,179-step 2L/8k runs of the
  registered intervention arm(s) (≤3 new arms) on the E8 frozen stream/ruler, to be
  compared against the read-only E8 full refs; if no candidate is supported, E8b records
  the honest negative **`INTEGRATION_HARM_NO_CHEAP_FIX`** and recommends closing the
  E3c-language branch, with no new arms and no rental bundle.
- **Success / falsification (registered in advance)**: an intervention fix is supported
  iff at the full 140M budget (i) language harm is removed: `lm_block` BPB of the
  intervention capture arm is non-inferior to plain `e8-p0-obj001` at the +0.02 BPB
  margin (point diff ≤ +0.02 and paired block-bootstrap CI upper ≤ +0.02) **and** no
  cloze_open/cloze_mc/recall_near harm vs plain (E8 no-harm rule); AND (ii) a
  capture-vs-capture-off `recall_far` gain appears (diff > 0, both CIs exclude 0, exact
  McNemar Holm p < .05, candidate accuracy ≥ 5%). If (i) holds but (ii) does not, the
  honest reading is **`INTEGRATION_HARM_REMOVED_NO_UTILITY`** (readout can be turned down
  but adds no recall); if (i) fails, **`INTEGRATION_HARM_NO_CHEAP_FIX`**. A positive
  requires the success criteria on the pre-registered full budget — never fast or a
  post-hoc α. Any positive remains a single-seed pilot pending replication at seed
  20261225.

## 5. E8b outputs (all new; nothing E8 modified)

- `plastic_8k_2l_e8b.py` — analysis/experiment module: subcommands `decompose`,
  `trainlogs`, `alpha` (fast-checkpoint α sweep + diagnostics), `summarize`, `audit`,
  `sanity`.
- `configs/plastic_8k_2l_e8b.json` — frozen input hashes, pre-registered grids/subset/
  thresholds/rubric mirror, card id, status.
- `tests/test_plastic_8k_2l_e8b.py` — CPU unit tests for decomposition arithmetic, α
  wrapper equivalence (α=1 learned, α=0 gateoff, α_fast/α_slow reproduce plugs), sign-test/
  bootstrap helpers, frozen-hash check.
- `plastic_8k_2l_e8b_results.{json,md}` — full-artifact tables (A1–A3), fast-checkpoint
  α sweep (B1–B2) labeled FAST_DIAGNOSTIC_NOT_SEMANTIC_EVIDENCE, activation/logit/weight
  diagnostics (B3), hypothesis ranking (H1–H5), intervention decision and pre-registered
  arm set only if justified.
- `runs/plastic_8k_2l_e8b/` — derived diagnostics (`decompose.json`, `trainlogs.json`,
  `alpha_sweep.json`, `diagnostics.json`, `audit.json`, `sanity.json`).
- README / readme_copy / PROJECT_INDEX sync for E8b design/results; local commit of only
  E8b files (no push, no docs/website, no subagents, no 6L/8k port, no rental by worker).

## 6. Audit / tests (pre-registered)

- Recompute frozen sha256 for the 14 frozen inputs and assert unchanged at end.
- Anchor: saved full results JSON headline numbers match the saved eval JSONs; saved fast
  eval JSON `checkpoint_sha256` equals the fast ckpt files.
- α wrapper equivalence tests on a tiny config (CPU): α_total=1 equals original forward
  (atol 1e-6); α_total=0 equals gateoff (atol 1e-6); α_fast/α_slow endpoints equal
  `fast_off`/`slow_off` (atol 1e-6); read flags do not alter state (bitwise keys/vals/
  occ/w2 for a probe chunk).
- Unit tests for sign test, bootstrap, shares arithmetic, gap/onset detection on synthetic
  series; all CPU; no test mutates E8 files.

## 7. Boundaries

No new mechanism; no 6L/8k port; no training locally (no local mid/full, no 300-step
smoke); no rental by the worker (a validated rental runner/bundle is prepared only if a
supported integration-only candidate exists); no push; no subagents; no edits to E8
results/protocol/module/tests/config/checkpoints or any parent/frozen asset; fast-checkpoint
findings carry **FAST_DIAGNOSTIC_NOT_SEMANTIC_EVIDENCE**; full-artifact findings are
retrospective decomposition of the single-seed E8 full pilot (not new confirmatory
evidence). Honest negative is an acceptable outcome.

## 8. Post-run notes (added AFTER completion; NOT part of the pre-registration)

- Execution environment: local CPU only, `.venv` Python 3.13.18 + torch 2.16.0+cpu
  (fp32), no GPU use, no training. E8b ran: `decompose` + `trainlogs` (seconds),
  `alpha` on the three fast checkpoints (CPU fp32: `e8-p0-obj001` 174 s;
  `e8-capture` 1,353 s; `e8-capture-off` 1,314 s; the two engram arms ran concurrently),
  `sanity`, `audit` (`all_ok=True`, frozen 14/14 hash-verified, fast ckpt hashes ==
  saved fast eval JSONs), `summarize`, and `tests/test_plastic_8k_2l_e8b.py` (14 CPU
  tests OK). E8 files/results/checkpoints were not modified (audit hash check).
- Anchor validation: CPU fp32 recomputation of the saved fast eval numbers agreed
  with the saved GPU bf16 eval JSONs to < 4e-6 BPB on the 29-block `lm_block` (learned
  and total-alpha=0 vs saved `gateoff`), and matched `recall_far` 8/232 and `cloze_mc`
  54/174 exactly for all three checkpoints, so the read-only forward wrapper is
  numerically equivalent to the original forward at alpha=1 and alpha=0 (and
  `slow_off`/`fast_off` endpoints matched the split components to 0.0 in
  `sanity`/tests).
- Final result: decision **`INTEGRATION_HARM_NO_CHEAP_FIX`** (see
  `plastic_8k_2l_e8b_results.{json,md}`); no intervention arm was registered/run, no
  rental bundle was prepared, no rental/push/subagents/local training. Full 140M
  checkpoints were unavailable (not archived), so no full-model alpha sweep or weight
  surgery was possible; all activation/weight/alpha claims are fast-checkpoint
  diagnostics and never substituted for the full-artifact decomposition.
