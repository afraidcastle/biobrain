# Council Discussion Round 2 — Adversarial Verifier V2 (Gate, Memory Recall & Math)

Run: `council/runs/2026-12-22_root_x10/` · Role: **Adversarial Verifier V2**
Read: `discussion_builder_1.md`, `verify_v1_storage.md`, `verify_v3_eval_honesty.md`, `verify_v4_integration.md`, `BUILD.md`, `DECISIONS.md`, `verify_v2_gate_memory.md` (self).
Mode: no source edits. Three new read-only CPU/GPU probes this round (outputs in this run dir): `_v2_probe_pool.py` → `_v2_probe_pool_out.json`; `_v2_probe_lenfpr.py` → `_v2_probe_lenfpr_out.json`; `_v2_probe_m28_multibook.py` → `_v2_probe_m28_multibook_out.json` (GPU 36.5 s).

---

## 0. Position summary

- I accept the builder's classification of V2-01…V2-06, V2-08…V2-14 as **CONFIRMED** and the Batch A → B → C ordering. Gate v2 was not built, so none of my vetoes can be lifted yet.
- I answer the builder's open questions **Q3 (pool size)**, **Q4 (m28 vs margin38)** and **Q5 (freeze vs per-step)** below with new evidence.
- **New evidence changes one earlier conclusion on balance:** `margin38`/`m28` are clearly better than `zmean` on a 4-book negative pool (paired AUC diff **+0.104 [+0.074,+0.134]**), but a single threshold for either feature does **not** hold the FPR budget across prompt lengths (short-prompt FPR .36–.46 vs budget .25) and on the 4-book pool at b=.25 `margin38` gives TPR **.622** with one positive book at **0/8** — i.e. V3 §4.5 A's targets (`TPR ≥ .65`, `per-book floor ≥ .10`) are **not jointly met** on that pool. The builder must pre-register a calibration decision hierarchy rather than discover this on holdout.
- No peer finding that contradicts my measurements survived cross-checking; four phrasing corrections and one substantive sharpening are listed in §5.

---

## 1. Responses to the builder's classifications and questions

### 1.1 V2-01 — quantile off-by-one / ties / rounding / budget edges (CONFIRMED)

The builder's proposed `negative_quantile_threshold(neg_scores, budget, comparison=">=")` is the right shape. Pin these details so the implementation cannot drift:

1. **Sorted descending `s[0..n-1]`; `m = floor(budget*n)`.**
   - `0 ≤ m < n`: `threshold = nextafter_f32(s[m], +inf)`; `gate_use` keeps `score >= threshold`. Then only indices `< m` are strictly greater than `s[m]`, so `#{neg >= threshold} ≤ m` exactly, ties included.
   - `m == n` (budget ≥ 1): `threshold = min(neg)` (all negatives pass) — or reject `budget >= 1` explicitly. Do not use `max(neg)+eps` (that was the R1 bug: FPR 0, TPR 0).
   - `m == 0`: same as the general case → `nextafter(s[0])`.
   - Reject `budget < 0`, `NaN`, `budget > 1` with `ValueError`.
2. **`nextafter` in the score's dtype.** Scores are float32 per-position then averaged in Python float (float64) in `calibrate_gate_for` (`score_many` appends Python floats). Decide the canonical dtype for the score: if prompt scores are Python float64, use `np.nextafter(s[m], inf)` in float64; if float32, use float32 `nextafter`. Record `threshold_dtype` in the artifact and assert after rounding that `#{neg >= threshold} ≤ m` by re-evaluating with the exact comparison used at inference. Do **not** round to 4 dp downward; if 4-dp output is required for readability, emit a separate `threshold_display` and keep the full-precision `threshold`.
3. **Grid facts to record** (from `_v2_probe_math2_out.json`): `margin38` per-row values are multiples of `1/384` (6-term mean of `1/64`), per-prompt mean over T positions has denominator `384·T`; `top1` per-prompt denominator `64·T`; `zmean` is continuous modulo float rounding. `ties_at_thr` on the real 150-prompt pool was 1 for every budget I checked, but all-equal / duplicate-heavy synthetic lists give ties of 600/600 (literal rule FPR 1.0 at every budget) — the rule must be defined on the sorted list, not by assuming few ties.
4. **Degenerate budget:** all-equal negatives + `nextafter` rule gives `threshold > all neg` ⇒ FPR 0 but TPR 0. The artifact must set `"degenerate": true` and report `tpr_at_budget` and `tie_count_at_threshold`; acceptance must not silently count a closed gate as a pass for `TPR ≥ .65`.
5. **Golden vectors for V2-G01:** include the real negative lists saved in `_v2_probe_gate_gpu_out.json` (`summary.neg_quantile_rules` holds the per-budget thresholds) and `_v2_probe_m28_multibook_out.json` (`thresholds` at budgets .10/.15/.25/.40 for `m38`/`m28`/`z`/`s1`), plus synthetic grids 1/64, 1/384, 1/4096, all-equal, n=1/2/150/600, budgets {0,.01,.10,.15,.25,.40,1}. Expected count for each is `min(m, #{neg ≥ threshold}) = m` on grids without ties and `< m` with ties.

Verdict: **V2-V1 stays open** until V2-G01/G02 pass. Builder's plan matches my requirement; no change requested except the dtype/rounding pin above.

### 1.2 V2-02 — canonical freeze window vs per-step gating (Q5; CONFIRMED)

**Answer Q5: adopt option (a) — freeze once per call on the prompt's last `min(64, T)` hidden states and keep the decision for the whole generation.** Reasons with my measurements:

- `generate_text` re-gates each step on `h(cur[-256:])`: on a 33-token stored-book prompt the `top1` gate went `.660 → .577` over 70 steps (spread **.083**, ~4× the R2 pos–val median gap .0195); `margin38` moves more (stored-content score rises with window length, see below). Any threshold in that band flips memory off mid-answer; the decided behavior is not observable to the caller.
- Freezing matches `verifier.prompt_gate` (in-flight) and makes eval and deployment the same decision rule. `ask()`'s computed gate and the `generate_text()` call it makes must be the **same** decision: pass `gate_decision/score` into `generate_text` (or have `generate_text` call `gate_use` once on the assembled prompt) so `ask()` and `generate_text` cannot disagree and do not pay two gate forwards.
- Define the canonical window precisely and put it in the artifact:
  `prompt_ids = encode(prompt)[-max_ctx:]`; `hw = h[-min(64, len(prompt_ids)):]`; score = mean over those rows. T is the prompt's token length after `max_ctx` truncation. `effective_alpha`, `generate_text`, `ask`, `verifier.continuation_logprob`, `span_prune.sharp_generate` all call this one function and cache the decision.
- Consequences to document: `used_memory` is constant for a call; `generate_text(prompt="", …)` has `T=1` → gate over 1 position; a prompt with T<64 averages fewer positions (the score is not length-invariant — see 1.3).
- If the Chair instead wants per-step gating, then calibration must be against mixed prompt+generation windows of length 64, `used` must be reported as a fraction of steps, and V3's aligned/cloze task scoring needs a matched definition. I recommend (a) and I will veto per-step re-gating without that re-calibration.

### 1.3 V2-03 / V2-02 — length-window confound, T=64-matched calibration, pool size (Q3; CONFIRMED)

**New measurement — per-length-bin operating point** (`_v2_probe_lenfpr_out.json`, single-book 400 k neg pool; `_v2_probe_m28_multibook_out.json`, 4-book 600 neg pool), threshold = b=.25 nextafter rule, T = prompt token length:

| pool | feature | T<8 | 8–16 | 16–32 | 32–64 |
|---|---|---|---:|---:|---:|
| 400 k (single book) | `margin38` TPR / FPR | .526 / .244 | .703 / **.339** | .818 / .103 | .938 / .25 |
| 400 k | `zmean` TPR / FPR | .671 / **.400** | .616 / .258 | .466 / .077 | .562 / .00 |
| 4 val books (600) | `margin38` FPR (TPR) | **.362** (.474) | .294 (.594) | .043 (.727) | .00 (.938) |
| 4 val books | `zmean` FPR (TPR) | **.457** (.487) | .202 (.428) | .064 (.341) | .00 (.375) |

Readings:
- **`zmean` is not a safe single-threshold feature across prompt length**: at T<8 its FPR is .40–.46 vs budget .25, while at T≥16 it under-fires (TPR .34–.47). Its standardized score is high on short prompts because the top-1-vs-rest z is extreme with few neighbours-averaged positions. Primary must be the margin family; `zmean` secondary only with length-conditioned calibration.
- **`margin38`/`m28` are more FPR-stable but still length-dependent**: short bins over-fire by 7–11 pp and TPR rises from ~.47 at T<8 to ~.94 at T≥32 on stored content. A single threshold fitted at the pool median T≈12 is therefore not a budget guarantee for either short chat prompts or long `ask` prompts.
- None of R2's tables, V3's gate table, or my earlier audit exercised the **64-position regime**: 24 % of calibration prompts are <8 tokens and only 0.6 % reach 64.

**What I require (reconciles "T=64-matched calibration" with freeze-per-call):**
1. Keep the natural prompt pool for overall FPR/TPR (matched across pos and neg length distributions; V3 §4.4's "matched/reported" is necessary but not sufficient — report the distributions).
2. Add a **fixed-64 stress set** per pool: prompts extended to exactly 64 tokens from the same stored prefix / val text (e.g. 64-token windows ending at sentence boundaries), at least 40 per class. Report TPR/FPR at T=64 separately; acceptance requires holdout FPR at T=64 ≤ budget + .05 (not only the mixed-pool average).
3. Publish per-T-bin FPR/TPR in the artifact (`tpr_by_len_bin`, `fpr_by_len_bin`, bin edges, n per bin). Acceptance: overall holdout FPR ≤ .28 (V3 A) **and no T-bin with point FPR > budget + .10** (or Wilson lower bound > budget). If a bin violates, the builder must either raise the global threshold to the worst bin and report the TPR cost, or ship a length-conditioned threshold table `thresholds_by_len: {"<8": t0, "8-16": t1, ">=16": t2}` with per-bin calibration counts (≥100 neg prompts/bin) and the same nextafter rule per bin. Choose before looking at holdout.
4. `ask()` prompt distribution differs from sentence prefixes: `ask` sends passage + `"Question: …\nAnswer:"` (up to ~230 tokens) so the last 64 tokens are mostly template/question, not passage. Add a template-formatted prompt set to the length report (new test V2-D6).

**Answer Q3 — pool size conflict (V2 ≥300 holdout vs V3 4×60=240).** Ratify the builder's proposal: **4 books × 150 unique normalized prompts = 600 (300 calib / 300 holdout)**, keeping V3's split (calib books `3253, 45, 61262, 708`; eval books are the other 9 val books; no overlap). Evidence:
- **Feasibility** (`_v2_probe_pool_out.json`, CPU over `data/gutenberg_raw/pg*.txt`): in the first 400 k chars each calibration book has 1,456 / 3,559 / 2,851 / 1,777 sentences of 6–32 words and **22,667 / 43,715 / 35,255 / 25,495 unique sentence prefixes** (all word-boundary splits). 150 unique prompts/book is trivially available; no need to borrow eval books. "Unique normalized prompts" = normalize whitespace/lowercase, dedupe by hash.
- **Power** (`_v2_probe_pool_out.json`): at true FPR = .25, the probability that a perfectly calibrated threshold passes the V3 point criterion (`point ≤ .28`) is **.772 at n=120** (4×60, 30 holdout/book), .828 at 150, .868 at 240, **.896 at 300**, .924 at 400. V3's second criterion (`Wilson upper ≤ .38`) is **non-binding** at these n — it is satisfied exactly when `point ≤ .28` (same probabilities), so it adds no protection.
- Therefore: V3's "≥60/book" is a **floor**, not a cap; n_holdout=120 has a 23 % false-fail rate even for a perfect calibration, while 300 holdout (150/book) gives 10 %. Keep the point ≤ .28 criterion, report Wilson + Clopper–Pearson, and pre-register one remedy for a near-miss (e.g. "if .28 < point ≤ .32, draw 300 fresh holdout prompts from the same 4 books and pool; fail only if pooled > .28") so the 10 % noise does not become a retune-on-holdout. Do not retune on holdout for any other reason.
- Positives: keep V3's ≥20 prompts/doc (800 at 10×; 10 holdout/doc) — my earlier 8/book was too noisy for a per-book floor (granularity .125). Runtime check: 800 pos + 600 neg ≈ 1,400 prompts; my 600-neg probe took 33.5 s including 4 books' feature computation, so ~2 min; keep calibration as one job or split pos/neg so each stays under 3 min and cache prompt hidden states if needed.

**Pre-registered budget decision (because b=.25 may not satisfy V3 A on the 4-book pool).** On my 4-book pool with 8 prompts/book (`_v2_probe_m28_multibook_out.json`): `margin38` at b=.25 → threshold .07505, TPR **.622**, val-book FPR max .333, **one positive book at 0/8**; b=.40 → threshold .06337, TPR .778, per-book min .25, but val-book FPR max **.50 > .45**. So neither b=.25 nor b=.40 simultaneously meets V3 A's "TPR ≥ .65, per-book ≥ .10, val-book max ≤ .45" with 8 prompts/book. With 20 prompts/book the per-book floor estimate will change, but the tension is real. Pre-register in `configs/x10_eval_splits.json` or the calibration script: try b values in fixed order `{.25, .30, .40, .15, .10}` on the calibration half only, pick the first that meets `calib FPR ≤ b` (by construction), `calib TPR ≥ .62`, `calib per-book pass min ≥ .10`, `calib val-book FPR max ≤ .45`; evaluate the chosen threshold on holdout **once**; if none qualifies, ship **no gate change** at 10× and document (the legacy .5607 is vetoed). Alternative if Gate Scientist prefers: relax TPR target to ≥ .60 on calibration evidence and record it. Either way the target is fixed before the holdout is computed.

### 1.4 V2-04 — provenance and digest (CONFIRMED)

Agree with the builder's plan; specify the digest so manifest, gate artifact, verifier and tests cannot diverge:

- **`store_content_sha256(mem)`** (one shared function; put it in `live.py` so both `cortex_v2.py` and the new gate module import it):
  ```
  header = canonical_json({"dim": dim, "key_mode": eff_key_mode, "sdr_k": sdr_k,
                           "n_rows": N, "n_docs": n_docs})
  keys_bytes = _pack_bits(keys.to(torch.float32).cpu()).numpy().tobytes()   # SDR: packed uint8
               # dense: keys.to(torch.float32).cpu().numpy().tobytes()
  h = sha256(header || keys_bytes || vals.long().cpu().numpy().tobytes()
                    || doc_ids.long().cpu().numpy().tobytes())
  ```
  Computed on the **effective loaded store** (after load/unpack; for SDR the canonical packed bits are device/dtype independent; for dense cast to float32 on CPU). Exclude `surprises` and `meta` (not used by gating, and surprise quantisation changes on save). Document: order-sensitive; changes on row permutation, doc_id reorder, book replacement at constant N, and append; **stable across a load→save of unchanged content**.
- **Measured facts for the report/tests** (my earlier probe + V1's): file sha is not stable (`a02c4906…` original vs `8e14b2ae…` after re-save via the current `EpisodicMemory.save`; V1 also measured a save changing sha on the 1× store and showing `created` timestamps in the manifest). So `store_sha256` in the gate artifact must be the content digest; keep the file sha only as `file_sha256` in the manifest (V1-16).
- **Manifest gate link:** `{"artifact_file": "<name only>", "artifact_sha256": …, "feature": "margin38|m28", "window_policy": "freeze_prompt_last_min64", "store_content_sha256": …}`; never a bare float. If the manifest cannot include it, omit — do not write `gate_threshold`.
- **Gate schema v2** must include all fields listed in my V2-04 plus the new ones from this discussion: `window_policy`, `threshold_dtype`, `comparison`, `thresholds_by_len` (if used), `fpr_by_len_bin`, `pos_prompts_per_doc`, `n_neg_calib`, `n_neg_holdout`, `neg_books`, `budget_selection_rule`, `budget_status`, `degenerate`, `exact_policy` reference. Fix `dim: 768 → 512`.
- **Loader:** `threshold: null` or absent → raise; unknown feature → raise; `store_content_sha256` mismatch → strict raise / lenient `gate_status="stale"` and do **not** run the v2 threshold (either close the gate or use an explicitly named legacy `top1_mean` artifact); `key_mode`/`sdr_k`/`dim` mismatch same. `margin38`/`m28`/`zmean` thresholds must be finite and ≥ 0.
- **Tests:** V2-G08 mutation set — (a) resave unchanged ⇒ same digest; (b) permute docs/rows ⇒ different; (c) replace one book at same N ⇒ different; (d) append a doc ⇒ different (gate artifact stale); (e) dense→sdr migration ⇒ different; (f) V1's v4 payload + manifest reload ⇒ same digest as pre-save in-memory value. Manifest round-trip idempotence (V1-16): second identical save gives identical manifest bytes except no wall-clock fields.

### 1.5 V2-05 / V2-06 / V2-13 — exact horizon, `exact_thresh` semantics, block-aligned exact flags (CONFIRMED)

- **Deferral of SpanStore accepted** (DECISIONS Phase 2). No "context-stable exact recall" claim until SpanStore passes; meanwhile add the horizon formula and collision caveat to docs/`/own status`/BUILD:
  - Store rows: non-final block `p=0..len(blk)-1` with target `x[s+p+1]` (block-end row targets the next block's first token); final block `p=0..len(blk)-2` (final doc token has no key and is never a target).
  - Exact (hidden-equality) iff query's last `min(L,256)` tokens equal a stored block prefix of that exact length. Corollaries verified on a 600-token store (`_v2_probe_exact_out.json`): aligned T on a non-final block → horizon `256−T+1` (157/9/2/1 for T=100/248/255/256); mid-block → 0; L>256 → 1 only if last 256 tokens equal a full block; **final block off-by-one** (88-token full block no key; prefix 87 exact target final token).
  - **Correction from my own probe 2** (`_v2_probe_exact2_out.json`): under the *deployed* SDR rule (`sim ≥ .97`, i.e. ≥63/64), off-aligned prompts of length 100/128/200 from the same book hit exact at **6/24, 12/24, 19/24** offsets (max sim 1.0); targets were correct in this book because the matched key ends at the same token. So "mid-block gets 0 exact" is true only for strict hidden equality; the deployed flag means "SDR key match ≥ 63/64", not verbatim alignment. Rename user-facing wording to `exact_key_match` (keep `exact` key for API compatibility), and state the collision rate in docs. Do not call this channel "verbatim" until SpanStore.
- **`exact_thresh` unified semantics** (V2-06): `exact_thresh: float | None`; `None` disables; legacy `2.0` accepted as an alias for disabled (so existing callers do not break); raise `ValueError` on `<= 0`, `NaN`, `inf`; require `0 < thr ≤ 1`; record `exact_thresh`, `sdr_k` and the derived **minimum overlap** `ceil(thr*sdr_k)` in manifest/status/result. Mapping: k=64 → 63/64=.984375; k=128 → 125/128=.9766; **k=32 → 32/32 = 1.0** (warn when `ceil(thr*k) == k`: the threshold is effectively "only a perfect match"); k=16 → 16/16. Single knob `exact_sim_thresh` used by `_exact_memory_match`, `generate_text`, `ask`, and (when we enable it in eval) `continuation_logprob`.
- **Tie rule** (V2-06/V2-13): exact decision must scan the **full row** for all sims `>= max_sim - exact_margin` (margin default 0, or explicit 1/64), collect distinct targets; exact iff `max_sim >= thr` and all band rows share one target; else `exact=False, ambiguous=True, reason="tie_conflict"`. Do not use `sims.argmax` or top-k alone: measured duplicate groups reach 81 (10× comp) and 95 (10× raw) rows with 68 targets; 5 (comp) / 7 (raw) conflicting groups exceed k=16; modal target count up to 12. Keep `max_idx` only for reporting the chosen row after the tie check passes. My earlier V2-13 stands: `exact_margin=1/64` does not fix mid-block collisions (in the len-100 offset-1 hit only 1 row was ≥.97).
- **Block-aligned exact flags in eval:** V3 found 0/96 legacy cloze prompts block-aligned and only 79/96 inside the stored prefix, so gated-cloze eval cannot exercise the exact path. V3's aligned positive control (48 tasks, block-aligned prefixes) is the right test — but **it must run with the production exact policy** once V2-06 is implemented, otherwise it measures a gist-only path that chat does not use. Decision requested (see §2/§3 V2-D2): enable the unified exact policy in `continuation_logprob` (with `exact_policy` recorded) for the aligned split and report both `exact_on` and `exact_off`; if the Chair defers enabling it, label the aligned control `gist_only` and do not veto on its accuracy. Either way `exact_policy` must be in the result JSON and identical between `generate_text`/`ask` and the scored path for whichever mode is declared primary.

### 1.6 V2-07 — `m28` vs `margin38` (Q4; PASS — needs a decision, no veto either way)

**Answer Q4: I recommend `m28 = top1 − mean(ranks 2..8)`, but I do not veto `margin38`.** New multi-book evidence (`_v2_probe_m28_multibook_out.json`: 320 pos × 600 neg from the 4 V3 calibration books):

| feature | AUC | pos med | neg med | b=.25 thr | TPR | val-book FPR max | pos-book min |
|---|---:|---:|---:|---:|---:|---:|---:|
| `margin38` | .732 | .0834 | .0592 | .075047 | .622 | .333 | 0 (1 book) |
| `m28` | .731 | .0784 | .0546 | .069643 | .625 | .333 | 0 (1 book) |
| `zmean` | .629 | 7.075 | 6.658 | 7.25756 | .419 | .333 | 0 (1 book) |
| `top1` | .624 | .6289 | .6056 | .64375 | .359 | .367 | 0 (3 books) |
| `m2` | .695 | — | — | — | — | — | — |

Paired bootstrap: `m28 − m38 = −0.0008 [−0.0029, +0.0013]`; `m38 − zmean = +0.104 [+0.074, +0.134]`; `m38 − top1 = +0.108 [+0.071, +0.146]`; `m28 − zmean = +0.103 [+0.073, +0.134]`. My earlier single-book pool gave `m28 − m38 = −0.002 [−0.005, +0.001]`. So on two independent multi-prompt pools the two are statistically indistinguishable, both beat `zmean`/`top1` by ~.10 AUC, and `m28` removes the rank-2 exclusion and the N=8 discontinuity (for all N≥2: N=2 ⇒ `s1−s2`; N=3 ⇒ `s1−mean(s2,s3)`; N≥8 ⇒ `s1−mean(s2..s8)`). No evidence supports the original ranks-3..8 choice; `m2` alone is clearly weaker (so the gain is from averaging ranks 3..8, not from ignoring rank 2's information).

Conditions if the Chair/Gate Scientist switches to `m28`:
1. Gate Scientist sign-off and DECISIONS update (it currently names `margin38`).
2. Implement both behind `gate_feature`; `margin38` remains available as legacy per DECISIONS.
3. **Recalibrate**: thresholds are not interchangeable (`m28` b=.25 = .06964 vs `margin38` .07505 on the 4-book pool; per-prompt values differ). V3 §4.5 A's numbers (.0703, TPR .716) were measured for `margin38` on the 13-val-book pool and must be re-measured for whichever feature ships; acceptance targets stay the same.
4. Golden vectors for both (V2-G06). If the decision is not made before Batch C, ship `margin38` (per DECISIONS) and do not block.

### 1.7 V2-11 — per-candidate gate / scoring (PARTIAL; CONFIRMED)

- BUILD §4.4 records `max_gate_diff 0.0`, `threshold_flips 0`, `used_old = used_new = 292` (1×) and `380` (10×). These are **per-candidate pairs** (96 tasks × 4 = 384): 292/4 = 73 tasks (1×), 380/4 = 95 tasks (10×), exactly V3's task-level 73 and 95. No contradiction — just different units. My V2-11 and V3 F-V3-05 agree the fix is a no-op on the current 96 cloze items and the synthetic long-prompt test is what proves the fix.
- Remaining work as builder states: `candidate_scores` must truncate `pid` **once** using `max(len(cid))` (or pass `prompt_ids` into `continuation_logprob`) so the scoring context is symmetric for prompts near `max_ctx`; `eval_on_cloze` must report per-task `used = any(alpha_eff > 0)`, `changed = (argmax != base argmax)`, and `base` accuracy. `used = rows[0]` is harmless *after* the shared gate (all rows agree) but is still a wrong definition; fix it.
- Edge to test: prompt 250/254/256 tokens × candidates `{1, 4, 7}` tokens; assert identical prompt prefix fed to model, identical gate, identical `alpha_eff`, no shape error for `len(cid) >= max_ctx` (candidate clipped to `max_ctx-1`, prompt truncated to 1 token — document/guard). Also `prompt_gate` adds one full-prompt forward per task: acceptable (~96 short extra forwards), but `ask` should not recompute the same gate twice (see 1.2).
- BUILD §4.4 `max_gate_diff` uses `memory_gate_value` (top1); re-run the symmetry test with the chosen v2 feature when it lands.

### 1.8 Remaining V2 items — confirmations and one leftover

- **V2-08 (`gate_use`):** confirm the truth table in the builder's plan. Add: non-finite score/threshold ⇒ `(False, 0.0)` + one-time warning + `last_gate_error`; `memory_gate_value` must not swallow exceptions silently (set error/status; empty store / empty h are documented 0.0 cases only). **Leftover not listed in builder §2:** the in-flight `span_prune_memory.sharp_generate` still has a direct `float(brain.memory_gate_value(h)) >= brain.gate_threshold` comparison (crashes when `gate_threshold is None`, bypasses `gate_use`). Include it in the AST scan (V2-G12).
- **V2-09 (all-doc positives):** confirm doc-source resolver; add `data/gutenberg_raw/pg{id}.txt` as a source for the 24 train docs in the 10× store (my pool probe found raw texts there; `docs["text"]` is only 8,000 chars). Record per-doc prompt count, source path/type, and a pool digest. `stream[:4]` removal + 40-doc coverage test (V2-G04).
- **V2-10 (`zmean`):** confirm float64 sums/sumsq; `dim=1` chunk reduction; guards. Add: zmean is in `[0, sqrt(N−1)]` and N-dependent → never transfer a zmean threshold across N; if kept as secondary, it needs length-conditioned calibration (1.3).
- **V2-12 (dual-channel):** confirm `sdr_k` authority + per-channel self-check (`max_sim==1.0` self-query for k∈{32,64,128}; `sim ≤ 1.0` always); exact channel status (rows, key_mode, sdr_k, exact_thresh, overlap_min, store_content_sha256) in manifest/status; gate artifact keyed to primary content digest; any append to primary (chat/session) invalidates the gate artifact unless recalibrated.
- **V2-14:** default tie-break `lowest index` for `nearest`/`nearest_index` and exact row selection after the tie check; full-row tie scan cost measured at N=160,864 (< 1 ms per query row in torch; verify in the calibration timing).

---

## 2. Agreement / disagreement with V1, V3, V4 and the builder's plan

### 2.1 V1 (storage) — agree; four cross-slice conditions

I agree with V1's 8 storage vetoes and its evidence; the builder accepts them. Cross-slice conditions from the gate/math side:
1. **V1-09 (`read_tokens` single-commit staging)** must preserve the exact key/target layout (block-end boundary key, final block `h[:-1]`, final token never a target). If staging changes row order or drops the boundary key, my V2-R01 golden values (targets 1868/2045/198/302; horizon 157/9/2/1; final-block 87 vs 88) change. Add V2-R01 to the Batch A test set before refactoring.
2. **V1-06 (exact prune budget)** changes the 10× compressed row count if applied to a rebuild (160,864 → 159,360). Gate artifacts calibrated on 160,864 must go stale on the content digest; do not auto-rebuild the active gist (DECISIONS), and test that loading a 159,360-row store against a 160,864 gate artifact is rejected/warned.
3. **V1-15 (payload v4) / V1-16 (manifest)** — the shared content digest must work on v4 payloads and v2/v3/v4 loads; manifest must stay byte-idempotent for unchanged content (no `created`, no embedded full docs text) and carry `content_sha256` alongside file sha.
4. **V1-01/V1-03 (capacity/session store)** — once chat writes to a session store, benchmark content digests must remain constant across chat sessions; gate artifacts for benchmarks must load read-only. V1's protected allowlist should include the v2 gate artifacts (`memory_gate_*_v2.json`) and token-cache files. I agree with V1's Q11 answer: protected set = `_v4_baseline_manifest.json` entries + `memory_gate_*.json` (+ future `*_v2.json`); session path under `cortex_v2/session/` and gitignored sidecars is acceptable.

No disagreement with V1's evidence. Minor: V1's "not veto for Phase 0" V1-06 still blocks **gate calibration** if the store is rebuilt; keep the active gist frozen so it does not bite in Batch C.

### 2.2 V3 (eval honesty) — agree on findings; resolve three tensions

- **Agree** with F-V3-01 (96/96 in-store, base 31 vs gated 34, p=.25, LOBO 32), F-V3-02 (gate .5607 store TPR .947 / val FPR .833; s1 cannot meet budget), F-V3-03/04 (QA stale/saturated; MDE 12.8 pp; selection on eval), F-V3-05 (eval path ≠ deployment), F-V3-06/07/08/09/10, and vetoes V3-V1…V3-V5/V3-V7. Their gate probe independently reproduces the direction and magnitude of my length/budget findings.
- **Tension 1 — negative pool size.** V3 §4.4 sets 4 books × 60 = 240 (120 holdout). My power calculation from `_v2_probe_pool_out.json` shows n_holdout=120 gives only **77.2 %** pass probability for a perfectly calibrated threshold at budget .25 under V3's own `point ≤ .28` (and `Wilson ≤ .38` is non-binding). **Resolution:** keep V3's 4 calibration books and 4/9 split, use **150 unique prompts/book = 600 (300/300)** per builder's §6.3; pool size is feasible (22k–44k unique prefixes/book in the first 400 k chars). Update V3 §4.4 "≥60/book" to "≥150/book". Positive pool stays V3's ≥20/doc.
- **Tension 2 — feature name.** V3 §4.4 names `margin38` primary. I recommend `m28` (statistically identical, simpler, no N=8 discontinuity), but only after Gate Scientist ratifies; if not ratified, `margin38` per DECISIONS is fine. **V3 §4.5 A's numeric thresholds and TPR/per-book values are margin38-specific and must be recomputed for whichever feature ships.** Both remain far better than s1/zmean; V3-V2's veto of `.5607` stands.
- **Tension 3 — V3 §4.5 A targets vs 4-book pool reality.** My 4-book pool at b=.25 gives `margin38` TPR **.622** (< .65) and one positive book at **0/8** (per-book floor fails at 8/doc; will be re-estimated at 20/doc). At b=.40 val-book FPR max is **.50** (> .45). So the four A targets may not be jointly achievable at a single budget on the pre-registered pool. **Resolution:** pre-register the budget-selection decision rule in 1.3 (try `{.25,.30,.40,.15,.10}` on calibration only; if none passes, ship no gate change at 10× and say so). Do not loosen targets after seeing holdout. If the calibration half passes but holdout misses by ≤ .04 on FPR, the pre-registered fresh-holdout pooling rule applies once.
- **Tension 4 — exact policy in the aligned control (V3-V6 vs V2-06).** V3's aligned positive control expects exact/nearest memory to reach ≥ .80, yet V3 F-V3-05 notes eval passes `exact_thresh=2.0`. With the unified semantics of V2-06, `2.0` disables exact; the aligned control would then test a gist-only path not used in chat. **Resolution:** once V2-06 lands, enable the production exact policy in `continuation_logprob` for the aligned split and report `exact_on` (primary) plus `exact_off` (secondary) with `exact_policy` recorded; non-aligned cloze prompts are unaffected (0/96 block-aligned). If the Chair defers enabling it, relabel the aligned control `gist_only` and do not use its accuracy as a veto.
- **V3-F-V3-02 note:** V3's "val.txt[:400k] is one val book (pg3253)" is confirmed by my probe (`corpus_v2/meta.json` val_ids 13 books; raw texts at `data/gutenberg_raw/`). This also corrects my own earlier "400 k pool" phrasing (§5).
- **V3 pool composition:** V3's 13-val-book pool gave `margin38` AUC .776 and b=.25 threshold .0703; my 4-calib-book pool gives .732 / .07505; single-book 400 k gives .768/.06934; R2's 30 k slice .812/.0642. AUC and threshold still swing with book composition at fixed feature → V3's demand for a frozen, pre-registered multi-book pool is mandatory; the builder's 4-book frozen split satisfies it. Note the 4-book threshold .07505 is the highest so far, which is why the 8-prompt-per-book floor degrades; use the 20/doc holdout before judging the floor.

### 2.3 V4 (integration) — agree; three notes

- **Agree** with V4-12 (= my V2-11), V4-09/V1-05 (= V2-R05), V4-16 (= V2-09), V4-13 (optimizer state: releasing ~270 MB helps the 3-min GPU budget for 800+600 calibration prompts), V4-19 (`/own sleep` invalidates store and gate: the gate artifact's LoRA/checkpoint digest must mark `gate_status="stale"` after a sleep run — add `lora_sha256` check in the gate loader), V4-V9.
- **Caveat on `eval_on_cloze` / `brain.memory = mem`:** `compress_memory.eval_on_cloze` (and `span_prune`) assign the store directly after construction. If Batch A's validation is implemented in a property setter or `memory_path` load path, keep direct `.memory = mem` assignment working for these harnesses, or update them to a documented `set_memory(mem, validate=True)`. Otherwise 0c evaluation breaks.
- **New deployment-distribution edge from V4's `/own ask` path:** `ask` assembles `passage + "Question: …\nAnswer:"`. With freeze-per-call, the gate sees the last `min(64,T)` tokens of that assembled prompt, i.e. mostly the question/template, not the retrieved passage, and is calibrated on sentence prefixes without template. Add the template-formatted prompt set to the length report (V2-D6) and decide whether `/ask`/`/own ask` should gate on the question alone or the assembled prompt; record `gate_prompt` = "question" | "assembled" in the result.
- V4-05 overflow-raise legacy callers and V4-11 `/own ask` help/routing are not gate/math items; I defer to V4/the Chair.

### 2.4 Builder's fix plan (Batches A/B/C)

- **Agree with ordering** A → B → C; gate v2 must stay blocked on B (0c eval honesty) — V3-V2 and V2-V6 both require it. BUILD.md correctly lists gate v2 as not implemented.
- **Batch A constraints from this slice:** preserve exact row layout (V1-09/V2-R01); don't rebuild active gist; shared `store_content_sha256` in `live.py` with tests now (so Batch C can import it); add `sdr_k` authority and `exact_thresh` validation early (they are small and independent of gate v2 — they can ride with Batch A/B as the builder suggests); `span_prune.sharp_generate` direct compare and `ask` window mismatch can be fixed with Batch A/B.
- **Batch B:** when fixing `continuation_logprob`, implement the single-truncation prompt and `exact_policy` parameter; keep the 1× baseline numbers unchanged (BUILD §4 already shows no-op; V3 E11 will verify).
- **Batch C:** start with `gate_v2.py` pure functions + unit tests (quantile, digest, features, golden vectors) on CPU before touching `cortex_v2.py`; then `gate_use`/freeze-window wiring; then calibration on the frozen split; then the single pre-registered budget decision. Implement both `margin38` and `m28` behind the flag from day one; do not hardcode V3's margin38 thresholds as acceptance for m28.
- **Disagreement on one detail:** builder §6.3 says "n_holdout ≥300 (need resolve against V3's 4×60=240)" — resolved above in favour of 600 total; do not fall back to 240 if 600 is inconvenient: split the calibration run into two <3-min jobs (pos/neg or calib/holdout) rather than shrinking the pool.

---

## 3. New edge cases / tests exposed by the combined reports

| ID | Edge case (why it emerged) | Concrete test | Pass criterion |
|---|---|---|---|
| **V2-D1** | **Length-conditioned FPR blow-out** (my window sweep × V3's length-matched pools): at b=.25 `zmean` FPR is .40–.46 in T<8 and `margin38` .36; a single threshold fitted at median T≈12 is not a budget guarantee. | Run calibration on the frozen 4-book pool; for the chosen threshold compute TPR/FPR in bins `<8, 8–16, 16–32, 32–64, 64+` on calib and holdout; add the fixed-64 stress set. | Overall holdout FPR ≤ .28 at n=300; no T-bin point FPR > budget + .10 (or Wilson lower > budget); if violated, ship length-conditioned `thresholds_by_len` with n≥100/bin or fail merge. |
| **V2-D2** | **Aligned positive control vs exact policy** (V3 E05 × V2-06): eval currently disables exact (`exact_thresh=2.0`), so the aligned control would test a path chat does not use; enabling it makes it the first test of the tie-safe exact rule. | After V2-06, run the 48 aligned tasks with `exact_policy="on"` and `"off"`; assert result JSON records `exact_policy`, `exact_thresh`, `sdr_k`, `overlap_min`; assert the aligned positive control passes only in the mode declared primary. | `exact_on` primary: gated macro ≥ .80 and gate fire ≥ .95 (V3 E05); `exact_off` reported; no mixed-policy comparison to chat. |
| **V2-D3** | **Batch A storage changes vs gate artifacts** (V1-06/V1-09/V1-15 × V2-04/V2-05): prune rebuild changes N (160,864→159,360); single-commit `read_tokens` could change row layout; v4 payload changes load path. | (a) Rebuild a scratch 159,360 store, load a gate artifact calibrated on 160,864 → digest mismatch/stale; (b) run V2-R01 golden horizon tests on the refactored `read_tokens`; (c) load v4 payload and compute `store_content_sha256` before/after save. | (a) rejected/stale, never silently used; (b) exact targets/horizons identical; (c) digest equal across v4 round-trip. |
| **V2-D4** | **Content digest vs session store / append / re-save** (V1-01/V1-03/V1-16 × V2-04): file sha changes on resave; chat append must invalidate the gate; benchmark digest must stay fixed. | Hash before/after: unchanged resave; append 1 doc in a scratch session store; chat `/own status`+`/own quote` on benchmark; manifest second save. | Unchanged resave ⇒ same `store_content_sha256`; append ⇒ different + gate stale; benchmark gate/content unchanged by chat; manifest byte-idempotent (no timestamps). |
| **V2-D5** | **`sdr_k` authority × exact_thresh overlap mapping** (V1-05/V4-09 × V2-06): at k=32, `thr=.97` means 32/32=1.0; a store whose requested k was silently overridden changes exact semantics. | Save SDR stores k=32/64/128; load with requested k∈{32,64,128}; record `exact_thresh`, `sdr_k`, `ceil(thr*k)`. | `mem.sdr_k==stored`; self-sim 1.0/exact True all k; warning when `ceil(thr*k)==k`; manifest/status records both. |
| **V2-D6** | **`/ask` assembled-prompt distribution vs calibration** (V4 `/own ask` path × V2-02 freeze window): gate sees last ≤64 tokens of `passage + "Question: …\nAnswer:"`, not the sentence-prefix distribution. | 50 val questions: compute gate on question-only vs assembled prompt (with retrieved passage) with the chosen threshold; record T and gate difference; run a template-formatted calibration set. | Report `gate_prompt` policy; assembled-prompt FPR on unseen questions within budget + .05 or calibration includes template prompts; no silent change of FPR from template shift. |
| **V2-D7** | **Full-row tie scan cost & correctness at scale** (V2-06/V2-13 × V4 4 GB/3-min): exact decision now scans all rows for ties; duplicate groups up to 95 rows. | Time 64-query `query_probs` on 10× raw (318,680 keys) on the 3050; synthetic conflicting group of 95 (68 targets) must abstain, agreeing group must fire. | Device memory within headroom; abstain/fire correct; wall time within existing exact-match budget (baseline 0.05 s/call). |

---

## 4. Minimum must-pass tests and unresolved vetoes before re-verification

### 4.1 Must-pass before I re-verify the gate/math slice
- **Gate math:** V2-G01, V2-G02 (quantile matrix incl. real lists from `_v2_probe_gate_gpu_out.json` / `_v2_probe_m28_multibook_out.json`, all-equal, budgets 0/1, post-rounding recount); V2-G03 (T-bin table + fixed-64 stress set); V2-G04 (40-doc positive coverage + 4-book neg pool + pool digests); V2-G05 (n=300 holdout, point ≤ .28, Wilson + CP reported); V2-G06 (golden vectors for chosen feature); V2-G07 (`gate_use` truth table); V2-G08/G09 (content digest mutations, no bare threshold, stale rejection); V2-G10 (per-book floor at 20/doc); V2-G12 (AST scan incl. `span_prune.sharp_generate`).
- **Exact recall:** V2-R01 (horizon incl. final-block 88 vs 87, mid-block, >256; on refactored `read_tokens`); V2-R02 (full-row tie scan, synthetic 3/17/81, real 95-row group); V2-R03 (`exact_thresh` matrix `None/0/-1/.97/1.0/2.0/NaN` × k 32/64/128); V2-R04 (last-block off-by-one documented/tested); V2-R05 (dual-channel `sdr_k`, self-sim 1.0); V2-R06 (near-miss drift guard report, `.9688` vs `.97`).
- **Verifier/eval:** V2-11 synthetic long-prompt symmetry (250/254/256 tokens, candidates 1/4/7, identical gate/alpha), per-task `used`+`changed`+`base` in `eval_on_cloze`; V3 E01–E07, E09, E10, E14; V4 T7, T8, T13, T14; V1 T01, T05, T09, T17, T23.
- **New:** V2-D1, D2, D3, D4, D5, D6, D7 (D1, D2, D3, D4 are merge-blocking for the gate slice; D5 with Batch A sdr_k; D6/D7 before any chat wiring).

### 4.2 Unresolved vetoes (none lifted by this discussion)
- **My gate/math vetoes:** V2-V1 (quantile rule), V2-V2 (calibration validity: pre-registered 4-book pool, n_holdout 300, T-matched + per-bin evidence, pre-registered budget decision), V2-V3 (provenance/digest/schema/no bare threshold), V2-V4 (exact horizon/tie/exact_thresh semantics; no "context-stable exact recall" claim), V2-V5 (single `gate_use` path/units/truth table, including `span_prune`), V2-V6 (no gate budget selection on the contaminated eval set; synthetic long-prompt symmetry).
- **Peer vetoes still open and gating my slice:** V1-VETO-1 (capacity), V1-VETO-3 (benchmark immutability), V1-VETO-5 (sdr_k), V1-VETO-7 (manifest trust) — my digest/staleness tests depend on them; plus V3-V1/V3-V2/V3-V4/V3-V5/V3-V6 (eval claims, old gate, statistics, provenance, eval-path policy), V4-V2/V4-V9 (immutability, eval integrity), and all remaining V1/V4 storage/integration vetoes for full merge.
- **Lifting rule:** builder's self-report does not lift a veto; I will re-run my probes (`_v2_probe_math*.py`, `_v2_probe_gate_gpu.py`, `_v2_probe_dyn.py`, `_v2_probe_exact*.py`, `_v2_probe_pool.py`, `_v2_probe_lenfpr.py`, `_v2_probe_m28_multibook.py`) plus the named tests against the final tree and BUILD.md, then re-score.

---

## 5. Corrections to my Round-1 report (after peer evidence)

1. **"Protocol pool" is single-book.** V3 shows `val.txt[:400000]` is one val book (`pg3253`); my §V2-03 wording implied a multi-book protocol pool. Correct statement: R2's 30 k slice and my 400 k pool are both fragments of the same single book; the protocol itself must be replaced by V3's 4-book frozen split (4 calib / 9 eval). My AUC/threshold comparisons (`.812/.0642` R2 → `.768/.06934` mine → `.776/.0703` V3 13-book → `.732/.07505` 4-book) are therefore **pool-composition sensitivity** evidence, and the conclusion (pre-register the pool; n=150 underpowered) is unchanged — stronger.
2. **Acceptance criterion for holdout FPR.** I wrote "CI-based acceptance" as if Wilson/CP upper bound added power. Computed: at n=120–460, V3's `point ≤ .28` and `point ≤ .28 & Wilson ≤ .38` have identical pass probabilities (the Wilson bound is non-binding). Correct requirement: `point ≤ .28` at `n_holdout = 300` (10 % false-fail for a perfect gate) with CI reported; pool-a-second-holdout-once if `.28 < point ≤ .32`; do not claim a CI bound protects against false-fail.
3. **Length-confound direction by feature (sharpened).** My V2-02 table showed both features move with T; the T-bin FPR analysis now shows the asymmetry: `zmean` over-fires badly at short prompts (FPR .40 single-book / .457 4-book at T<8) and under-fires at T≥16 (TPR .34–.47), whereas `margin38`'s FPR is more stable (except the 8–16 bin) and its TPR rises with T. So `zmean` should not be a single-threshold primary under any circumstances; margin family remains the choice. (My veto V2-02 stands and is now quantified per bin.)
4. **"Mid-block gets 0 exact" (V2-05).** Correct only for strict hidden-state equality; my second probe (`_v2_probe_exact2_out.json`) showed the deployed `sim ≥ .97` SDR rule fires exact on off-aligned prompts of length 100/128/200 at 6/24, 12/24, 19/24 offsets (targets correct in that book). The horizon formula remains exact for hidden equality; user-facing wording and flags must say "SDR key match ≥ 63/64", not "verbatim/aligned". Already flagged in V2-05/06 but the earlier headline was too strong.
5. **`m28` vs `margin38`.** My Round-1 recommendation rested on a single-book pool (`m28−m38 = −.002 [−.005,+.001]`). Now confirmed on a 4-book pool (`−.0008 [−.0029,+.0013]`) with both > `zmean` by +.104 [+.074,+.134]; I recommend `m28` more firmly, with the caveat that switching requires recalibration (.06964 vs .07505 at b=.25) and Gate Scientist sign-off.
6. **Pool size.** My "n_holdout ≥ 300" is retained and reconciled with V3: 4 books × 150 = 600 (300/300) per builder's proposal; V3's 4×60 = 240 is insufficient for its own acceptance criterion for the holdout (not for AUC — 240 negatives is fine for AUC, 120 holdout is too noisy for the FPR point test). The positive pool should be 20/doc (V3), not my earlier 8/book, for a per-book floor.
7. **`used` count (V2-11).** BUILD's 292 (1×) and 380 (10×) are per-candidate pairs = 73 and 95 tasks; they reconcile exactly with V3's task-level counts. My statement that `rows[0]` equals the per-task gate on the current set is confirmed; after the shared-gate fix the definitional risk is gone, but `used` should still be computed per task and paired with `changed`.
8. **V2-06 overlap mapping addition.** My earlier report gave 63/64 at k=64 and 125/128 at k=128; add that at **k=32, `thr=.97` maps to 32/32=1.0** (warn) and at k=16 to 16/16 — thresholds are not portable across `sdr_k`.
9. **V2-08 leftover.** In-flight `span_prune_memory.sharp_generate` direct comparison was not listed in builder §2; it remains open (add to Batch A/B, not only Batch C).
10. **Provenance wording.** Builder's `_channel_info` uses file `sha256` for manifest channels; that is appropriate for file integrity but must not be used as the gate `store_sha256` — use the shared content digest (V2-04); V1-16's idempotence requirements (no wall-clock `created`, no embedded docs blob) should be applied to the same manifest.

---

## 6. Evidence appendix (this round's runs)

```
python3.13 council/runs/2026-12-22_root_x10/_v2_probe_pool.py         # CPU -> _v2_probe_pool_out.json
python3.13 council/runs/2026-12-22_root_x10/_v2_probe_lenfpr.py      # CPU -> _v2_probe_lenfpr_out.json
python3.13 council/runs/2026-12-22_root_x10/_v2_probe_m28_multibook.py  # GPU 36.5 s -> _v2_probe_m28_multibook_out.json
```
Key numbers (verbatim from JSONs):
```
unique sentence prefixes in first 400k chars:
  pg3253 22,667 | pg45 43,715 | pg61262 35,255 | pg708 25,495
holdout power P(point <= .28 | true FPR .25): n=120 .772 | 150 .828 | 240 .868 | 300 .896 | 400 .924
  (Wilson <= .38 criterion identical; non-binding)
4-book pool (600 neg) vs 320 pos, AUC: s1 .624 | z .629 | m38 .732 | m28 .731 | m2 .695
paired: m28-m38 -0.0008 [-0.0029,+0.0013]; m38-z +0.1036 [+0.0735,+0.1342]; m38-s1 +0.108 [+0.0706,+0.1456]
b=.25 thr: m38 .075047 (TPR .622, val-book FPR max .333, 1 pos book 0/8)
           m28 .069643 (TPR .625, same FPRs) | z 7.257561 (TPR .419) | s1 .64375 (TPR .359, 3 books 0)
b=.40 m38: .063368 TPR .778, val-book FPR max .50, pos-book min .25 (0 books at 0)
T-bin FPR at b=.25 (4-book pool): m38 0-8 .362 | 8-16 .294 | 16-32 .043 | 32-64 .000
                                  z   0-8 .457 | 8-16 .202 | 16-32 .064 | 32-64 .000
single-book 400k pool at b=.25: m38 thr .069336 (TPR .706, FPR .247; bin FPR .244/.339/.103/.25)
                                z   thr 6.906388 (TPR .588, FPR .247; bin FPR .400/.258/.077/.00)
BUILD.md §4.4: max_gate_diff 0.0, threshold_flips 0, used_old=used_new 292 (1x=73x4) / 380 (10x=95x4)
```
Probe scripts and JSON outputs remain in the run dir; none of the repo source or active artifacts was modified this round (the `_v2_probe_*` files are new run-dir artifacts only).
