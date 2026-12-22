# Adversarial Re-verification — V2 (Gate, Memory Recall & Math) — BUILD2

Run: `council/runs/2026-12-22_root_x10/` · Verifier: **V2 (Gate, Recall & Math)** · Target: `BUILD2.md` (uncommitted working tree, HEAD `5b90a86` + dirty).
Mode: **no source edits**. I ran the builder's files and my own read-only probes; all outputs are in this run dir (`_v2_reverify_*`). GPU probes: 5.6 s (feature/freeze/symmetry/exact), 9.2 s (9-book FPR), 26 s wall for a full `eval_x10_gate.py` rerun, 3.3 s per `eval_x10.py` slice — all under 3 min. Active artifacts were hashed before/after and are unchanged (`_v2_reverify_pre_sha.txt`, all `OK`). Test suite: **50 tests, OK** (`python3.13 -m unittest discover -s tests -p "test_phase0*.py"`), py_compile clean per BUILD2.

---

## 0. Verdict and COUNCIL BUILD2 score (V2)

**BUILD2 is a strong, honest build that resolves the core gate/exact math vetoes and correctly keeps gate-v2 provisional/unwired. It is not merge-ready for an active gate-v2 switch:** the committed v2 artifact fails two of V3's pre-registered acceptance criteria on independent evidence (95 % upper bound and the 9-book FPR), the `<8`-token length bin is still over budget, and two metadata defects plus missing exact-horizon tests/docs remain.

| Dimension | Weight | Score | Rationale |
|---|---:|---:|---|
| Correctness | .30 | **3.5** | Pure math, exact semantics, freeze, truth table, digest all verified by real commands and a deterministic full rerun (threshold/pools/AUC identical). Deductions: artifact `tpr_by_len_bin` is book-keyed (wrong field), `exact_overlap_min` wrong for k-mismatch stores, artifact fails 2/7 V3-A FPR criteria + length bin. |
| Edge-case coverage | .25 | **3.5** | 50 tests incl. quantile matrix, N=2/3/8 golden vectors, all-equal ties, truth table, tie scan, digest mutations, split assertions, symmetry. Missing: V2-R01/R04 horizon tests in suite, fixed-64 stress set, length-conditioned thresholds, 2nd holdout seed, independent 9-book FPR in artifact; N=2 zmean and budget-0 degenerate undocumented. |
| Regression safety | .15 | **4.5** | All 8 tracked benchmark artifacts byte-identical after my probes; task file sha reproduced exactly (`3db0a702…`); 1× gated cloze baseline unchanged per BUILD2 §5.2 (V3 to confirm); no remaining direct `gate_threshold` comparisons; v1 gate remains active in chat/eval defaults. |
| Performance & footprint | .15 | **4.5** | Full calibration rerun 23.7 s in my session (vs 131.5 s reported; both <3 min); eval slice 3.3 s/12 tasks; tests 1.5 s; freeze cuts gate forwards; tie scan only on hits. Full 280/180 eval not run (V3/V4 gate). |
| Maintainability | .15 | **4.0** | Clean split (`gate_v2.py` pure math, `provenance.py`, `eval_x10_gate.py`, `eval_x10.py`), schema v2, tests, reproducible commands. Minus: misnamed field, dead `by_doc`/`_auc` line, duplicate per-book/TBR block, `brain_default :=` walrus, chat gate loader still hardcodes `top1_mean`/v1 float. |
| **Weighted** | 1.00 | **3.88** | Not merge-ready: weighted just below 4.0 **and** V2 vetoes not all lifted (see §4). |

**Veto status (V2):** V2-V1 **LIFTED** · V2-V2 **OPEN (narrowed to gate-v2 acceptance: length bin / independent FPR / 64-window)** · V2-V3 **LIFTED** (provenance verified; fix N1/N4/N6 before treating artifact as final) · V2-V4 **OPEN (narrowed: horizon formula + collision rate not documented/tested; exact_thresh & tie rule verified)** · V2-V5 **LIFTED** · V2-V6 **LIFTED** (gate calibration now uses the pre-registered 4-book pool; full corrected eval remains V3's veto).
Peer vetoes remain as reported by V1/V3/V4; I do not lift any of theirs. I lift V2-V3/V5/V6 only for the gate/math slice; merge still needs the peer gates.

---

## 1. Per-item verification (V2-01 … V2-14)

Evidence files: `_v2_reverify_cpu_out.json` (CPU: quantile, features, exact, artifact, tasks, aligned off/on), `_v2_reverify_gpu_out.json` (GPU: parity, N-boundaries, truth table, freeze, symmetry, aligned exact channels, horizon layout), `_v2_reverify_gate_v2.json` + `.report.json` (my full rerun), `_v2_reverify_gate9_out.json` (independent 9-book FPR), `_v2_reverify_eval_al_{off,on}.json`.

| Item | Status | Independent evidence |
|---|---|---|
| **V2-01** Negative-quantile rule (tie/rounding/edges) | **RESOLVED** | My matrix over 4 negative lists (mixed, 1/7680 grid 600, all-equal 600, n=1) × 8 budgets: `achieved ≤ m` everywhere; budget 0 ⇒ threshold > max; budget 1 ⇒ threshold = min(neg), achieved = n; all-equal ⇒ `degenerate=True`, achieved 0, tie_count 600; budget 1 all-equal ⇒ all pass; float32 dtype path ≤ m; `-0.1, 1.1, NaN, inf, "x"`, empty pool, non-finite negative all raise `ValueError`; `apply_threshold` counts `>=`. Artifact: `m=75=floor(.25·300)`, threshold `0.06750800460577012` (not 4-dp), `tie_count=1`. Unit test suite also covers it. Warts: budget-0 always flagged `degenerate` (N5); `threshold_dtype` says float64 while scores are float32 (safe direction, N8). |
| **V2-02** Canonical freeze window; length/window confound | **PARTIAL** | *Freeze*: verified on a 33-token prompt with real 10× store — `generate_text` calls `gate_use` **1×** and `memory.query_probs` 20× (frozen open); with threshold 999 ⇒ `gate_use` 1×, `query_probs` **0×**, output identical to empty-memory base; `ask` ⇒ `gate_use` 1× (query_probs 6 = 1+5), passes `gate_decision`; `sharp_generate` ⇒ `gate_use` 1×. `prompt_gate == memory_gate_value(prompt h)` on real prompts (6 dp). *Length*: still unresolved — pos pool n=800: med 13 tok, max 64, 157 <8, only 4 ≥64; holdout bins `<8` n=88, 8–16 n=117, 16–32 n=85, 32–64 n=10, **64+ n=0**. Artifact `fpr_by_len_bin['<8'] = 0.4205 > 0.35`; independent 9 books `<8` = .458. `thresholds_by_len={}`, no fixed-64 stress set. |
| **V2-03** Calibration pool provenance, power, pre-registration | **PARTIAL** | Pool/provenance resolved: 4 calib books × 150 unique prompts, hash split 75/75 → 300/300; pos 800 (20/doc); seeds/pool digests/neg books in artifact. My full rerun reproduces both pool digests, threshold, AUC .80087 exactly (only provenance.created/command/elapsed differ). Power/acceptance: holdout **point .27 ≤ .28 passes**, but one-sided 95 % **Wilson upper .3141 / Clopper–Pearson .3154 > .30 → fails** V3 §1.7; independent 9-book FPR **.3148 (170/540) > .30 → fails** (per-book min .20 max .40; probe `_v2_reverify_gate9.py`); second holdout seed not run; positives not held out (TPR in-sample, N4c). |
| **V2-04** Provenance, digest, schema v2, manifest | **RESOLVED (core)**; defects N1/N4/N6 | Recomputed content digest `79a07284…5e1e` = artifact/split/store; `validate_gate_artifact` strict passes with real store; 7 mutations all rejected (digest, threshold null, unknown feature, comparison `<`, window 32, sdr_k 32, dim 768); `provenance.check_gate_artifact` v2 `ok` with `content_digest_checked=True`; v1 1× gate correctly `stale` (bytes 1,135,555 vs 1,135,491). Manifest has no bare `gate_threshold` (grep; only `gate_feature`, `exact_thresh`, `exact_overlap_min`). Defects: artifact `tpr_by_len_bin` holds book IDs (N1); eval outputs omit `budget_status`/artifact content digest (N4); validator does not require calibration fields (N6). |
| **V2-05** Exact horizon, last-block, block-aligned flags, SpanStore | **PARTIAL** | Layout preserved on refactored `read_tokens`: 600 tokens → 599 rows; aligned100 sim 1.0 target 1868 ✓, aligned255 2045 ✓, aligned256 198 ✓, block1-100 302 ✓, mid+10 .9375 no exact, **shift +1 len100 sim 1.0 exact target ✓** (SDR collision), final block full 88 tok .7656 no exact, final block prefix 87 exact target 198 ✓; `block=1/257` → `ValueError`. My golden horizon numbers (157/9/2/1; final-block off-by-one) still hold. **Not added**: V2-R01/R04 to the test suite (BUILD2 §7 #5); no README/code mention of horizon, final-block off-by-one, or the mid-block SDR collision rate (grep: zero matches). BUILD2 makes no "context-stable recall" claim and defers SpanStore — accepted. |
| **V2-06** Unified `exact_thresh`, full-row tie scan | **RESOLVED** | `resolve_exact_thresh`: None→None, 2.0→None, .97→.97, 1.0→1.0; 0.0/-1.0/NaN/inf/1.2 raise. SDR self-match at threshold 1.0 ⇒ exact True; None/2.0 disable; 0.0 raises in `query_probs`. Conflicting duplicate pair ⇒ exact False + `exact_ambiguous`; agreeing pair ⇒ one-hot; **20-row group with 18/2 split at k=16 ⇒ abstain**; 20 agreeing ⇒ exact; near-miss second target .75: margin 0 ⇒ exact (correct), margin .25 ⇒ ambiguous; negative margin rejected. Defect: N2 (`exact_overlap_min` stale on k authority override). |
| **V2-07** m28 vs margin38 | **RESOLVED** | `m28` implemented in `gate_v2` and `OwnBrain.memory_gate_value`; parity with golden reference max diff 3.4e-8; artifact uses `margin38` per DECISIONS (my preferred m28 not adopted; no veto — Gate Scientist/Chair choice). Thresholds non-interchangeable (documented in my discussion; no copying of `.0703`). |
| **V2-08** `gate_use` contract, single path, units | **RESOLVED** | Truth table verified on real + empty brains: empty × {thr .5, None, score} ⇒ (False,0.0); non-empty × None ⇒ (True, score); score == threshold ⇒ True; below ⇒ False; NaN/Inf score ⇒ (False,0.0)+`last_gate_error`; NaN threshold ⇒ (False,0.0)+error; empty h ⇒ (False,0.0). grep/AST: **no** remaining direct `>= gate_threshold` comparisons in `*.py`; `generate_text`, `ask`, `effective_alpha`, `verifier`, `sharp_generate` all call `gate_use`; no double gate call. |
| **V2-09** All-doc positives / docs text | **RESOLVED** | 40/40 docs × 20 prompts = 800 in artifact pools; `eval_x10_gate._stored_text` resolves stream `.bin` → token cache (read-only validate) → doc text; legacy `calibrate_gate_for` now iterates store docs with stream/raw-gutenberg resolver (no `stream[:4]`). |
| **V2-10** `zmean` math | **RESOLVED** | `gate_v2.feature_rows` float64 moments; real-store impl vs reference max |Δ| = 4.3e-7; N-boundary N∈{1,2,3,7,8,9,64} diffs ≤1.6e-6; all-equal ⇒ 0; dense cancellation avoided by float64 sums (and `row_zmean` `.double()`). N=2 ⇒ 0 by definition (N7, pin it). |
| **V2-11** Verifier per-candidate symmetry + `used` | **RESOLVED** | Real cortex, prompts 250/254/256 tokens, candidates 1/1/3/6 tokens: `candidate_scores` gives **one** `prompt_len` (250), one gate (.2161/.2342/.2261), one alpha_eff (.2) per task; `prompt_gate` equals direct gate. Direct `continuation_logprob` without `prompt_ids` still truncates per candidate (254→250; score −10.4795 vs shared −10.4042) — documented in its docstring; callers with unequal candidates must use `candidate_scores`. `eval_on_cloze`/`eval_x10` report task-level `used`, `changed`, base; BUILD2 §4.4's 292/380 = 73/95 tasks at 4 candidates, consistent. |
| **V2-12** Dual-channel thresholds / `sdr_k` authority | **PARTIAL** | Authority verified: SDR k=32 store loaded with requested 64 ⇒ `mem.sdr_k=32`, `ignored_requested_sdr_k=64`, warning "requested sdr_k=64 ignored; stored sdr_k=32 is authoritative"; `brain.sdr_k=32`. Exact semantics/manifest record `exact_thresh` + `exact_overlap_min`. Defects: N2 (overlap min 63 instead of 32 on k=32 store), N3 (aligned eval never attaches the raw exact channel: gist exact 18/48, raw exact **48/48**), N10 (chat gate loader ignores feature/schema). |
| **V2-13** Full-row tie scan vs `exact_margin` | **RESOLVED (scan)** | Verified above with groups of 2/20 (>k=16); full-row band `sims >= max_sim − exact_margin`, unique-target rule. Collision caveat documentation open under V2-05. |
| **V2-14** CPU/GPU parity, tie order | **RESOLVED (gate values)** | Real 10× store: `memory_gate_value` vs `gate_v2.feature_score` max |Δ| margin38 3.3e-8, m28 3.4e-8, zmean 4.3e-7, top1 4.1e-8. Gate features are value-based; index tie-break for `nearest` not re-checked in this round (low). |

---

## 2. Gate v2 artifact vs pre-registered acceptance (V3 §1.7, V2 §1.3)

Committed artifact `cortex_v2/memory_gate_16k_x10_compressed_v2.json`: `feature=margin38`, `threshold=0.06750800460577012`, `budget=.25`, `m=75`, `n_calib=300`, `n_holdout=300`, `tie_count=1`, `degenerate=False`, `budget_status=provisional`, `window_policy=freeze_prompt_last_min64`, `store_content_sha256=79a07284…`. My fresh run (`eval_x10_gate.py --out …/_v2_reverify_gate_v2.json`) reproduced it **exactly** (0 meaningful diffs; only `created`/`command`/`elapsed`).

| Criterion (V3 §1.7 + V2-D1) | Required | Measured | Verdict |
|---|---|---:|---|
| Holdout FPR point | ≤ 0.28 (n=300) | 0.27 (81/300) | **PASS** |
| Holdout FPR one-sided 95 % upper | ≤ 0.30 | Wilson **0.3141**, CP **0.3154** | **FAIL** |
| Independent FPR on 9 unseen val books | point ≤ 0.30, no tuning | **0.3148** (170/540; per-book .20–.40; my seed 20261225+5000+i, 60/book) | **FAIL** |
| Holdout TPR | ≥ 0.65 (Wilson lower ≥ .58) | 0.7475 (598/800; pos not split → in-sample) | PASS point (caveat N4c) |
| Per-store-book TPR floor | ≥ .10, no book at 0 | min **.50** (book 158), 0 books at 0 | **PASS** |
| AUC same pool | ≥ 0.72 | 0.80087 | **PASS** |
| Tie/degenerate | tie-safe, full precision, flags | verified (§V2-01) | **PASS** |
| Provenance | digest/feature/window/key/sdr/pools/per-book | present; `tpr_by_len_bin` defective (N1) | PASS with defect |
| Length bins (V2-D1) | no bin > budget+.10 = .35 | holdout `<8` **.4205** (n=88); 8–16 .2991; 16–32 .1059; 32–64 0. Independent 9-book `<8` **.458**, 8–16 .361, 16–32 .153, 32–64 .136 | **FAIL** |
| Fixed-64 stress set | ≥40/class, FPR ≤ budget+.05 | pool has 4/800 pos ≥64, 0/300 holdout neg ≥64 | **NOT RUN/ABSENT** |
| Reproducibility | rerun identical | identical threshold/pools/AUC | PASS |

Candidate table from the pre-registered selection (calib only): `.25` ✓ (TPR .7475, floor .50, book max .307) → selected; `.30` ✓; `.40` ✗ (book max .48 > .45); `.15` ✗ (TPR **.6175** < .62 by .0025; floor .40, book max .187); `.10` ✗ (TPR .511). **Note for the Chair:** at the `.15` threshold `.077431`, my 9-book probe gives FPR **.1685** (and `<8` .3511, 8–16 .187, 16–32 .013) — i.e. a pre-registered `min_tpr` of .60 would have selected `.15` and passed both the independent-FPR and (nearly) the `<8` criteria, at an in-sample TPR cost of 13 pp. Because the .62 floor was pre-registered and already read, the honest path is a **new pre-registration** (e.g. min_tpr .60 and/or length-conditioned thresholds), not a post-hoc retune of this artifact. The current artifact stays `provisional`, unwired — which BUILD2 correctly does.

---

## 3. New issues found in this re-verification (ranked)

| ID | Sev | Finding & evidence | Fix & test |
|---|---|---|---|
| **V2-N1** | MED | **Artifact `tpr_by_len_bin` is book-keyed, not length-binned.** Committed and fresh artifacts: keys `{"1023","1257",…}` identical to `per_book.pos` (verified `tpr_by_len_bin_is_book_keyed=True`); no length-binned TPR exists despite the field name. Cause: `eval_x10_gate.py:280` builds it from `pos_scored.items()` (book ids) not from pos lengths. | Compute `tpr_by_len_bin` from `pos_scored` scores+lens using `_bin(l)` (same bins as `_bin_rates`); keep per-book under `per_book.pos`; add test asserting keys ⊆ {<8,8-16,16-32,32-64,64+} and n sums to 800. |
| **V2-N2** | MED | **`exact_overlap_min` stale under `sdr_k` authority.** Saved 3-row k=32 store loaded with requested `sdr_k=64`: `brain.sdr_k=32`, `memory.sdr_k=32`, but `exact_overlap_min=**63**` (computed pre-load from requested 64; `ceil(.97·32)=32`). Manifest then records `sdr_k=32, exact_overlap_min=63` (contradiction); an exact channel with different k is not reflected at all. | Recompute `exact_overlap_min` after primary load (and per exact channel) from the effective `sdr_k`; add test with k=32 store + requested 64 asserting `overlap_min=32`; record `exact_channel_sdr_k`/overlap in channel status. |
| **V2-N3** | MED | **Aligned eval does not attach the exact channel; `exact_on` tests only the pruned gist store.** All 48 aligned tasks on the committed gist store: `query_probs(exact_thresh=.97)` on the prompt's last hidden state fires exact for **18/48** (all targets correct; gist max quantiles 0.34 / 0.40 / 0.71 / 1.0 / 1.0); on the 10× **raw** store it fires **48/48** (all targets correct; raw max all 1.0). `eval_x10` only evaluates the gist store, so `exact_on` changes scores on 18/48 rows (my limit-12 slice: 4/12; full aligned: 18/48) and predictions on 0 — accuracy is identical **because gated is already 48/48** (base 44/48), not because keys are all pruned as BUILD2 §4 states. Also the aligned smoke used the default **v1 gate .5607/top1_mean**, not the v2 artifact, and the aligned candidates are sub-word fragments (e.g. "ud","ances","ative","T") with base .9167. | Add `--exact-store <raw>` in `eval_x10.py` (attach `OwnBrain.exact_memory` in aligned mode, record `exact_channel` in provenance), rerun aligned with `--gate …_v2.json` and report gist-only vs dual-channel; redesign aligned candidates as whole words (≥4 letters, roundtrip single token) or multi-token gold so base is < .60 per V3 E05. |
| **V2-N4** | LOW-MED | **Eval provenance gaps.** (a) `eval_x10.py` output `gate` block and `provenance.gate` omit `budget_status` (the artifact is `provisional`) and omit the artifact's `store_content_sha256` (present only in `provenance.store`); a result JSON cannot tell it used a provisional gate. (b) `--exact-policy on` hardcodes `0.97` instead of reading `brain.exact_sim_thresh`/manifest. (c) `tpr_at_budget` and `select_budget` TPR use all 800 positives (no positive holdout split) → "holdout TPR" is in-sample. | Put `budget_status`, `store_content_sha256`, `artifact_sha256` into `load_gate` return/provenance.gate; pass `exact_thresh=OwnBrain(...).exact_sim_thresh`; either split pos 10/10 per doc (calib/holdout) or name the metric `calib_tpr` and add a held-out pos TPR. |
| **V2-N5** | LOW | **`negative_quantile_threshold(budget=0.0)` always sets `degenerate=True`** (`achieved==0` by construction) → `select_budget` would reject a valid budget-0 config. | Define degenerate as `(m < n and all_equal) or (tpr_at_budget == 0)` outside the budget-0 case; add budget-0 test. |
| **V2-N6** | LOW | **`validate_gate_artifact` accepts a skeleton.** Required fields `n_calib`, `n_holdout`, `m`, `tpr_at_budget`, `achieved_val_use_holdout`, `pools`, `per_book`, `budget_status`, `window_policy`, `threshold_dtype` are not checked; only schema/feature/threshold/comparison/window/digest/key/sdr/dim. A hand-written dict with those 9 fields + digest validates strict. | Add required-field set, `budget_status ∈ {provisional, validated}`, `comparison==">="`, `window_policy` non-empty, `thresholds_by_len` shape/values if non-empty, `fpr_by_len_bin` key set ⊆ bins; tests. |
| **V2-N7** | LOW | **`zmean` = 0 for N=2** (rest set has one value → var 0 → zeroed). `gate_v2` and `memory_gate_value`/`row_zmean` agree; consistent but a 2-key store can never gate with zmean; not documented. | Pin in a unit test and a one-line docstring ("zmean is 0 for N≤2; use margin38/m28 for tiny stores"). |
| **V2-N8** | LOW | `threshold_dtype="float64"` while scores are float32 (feature mean cast). Threshold is `nextafter64(boundary_float32)+` so equality exclusion is safe; but CPU/GPU score parity ~3.3e-8 (≈4 float32 ulp at .0675) could in principle flip a prompt within 3e-8 of the boundary. | Record `score_dtype: "float32"`; optionally compute the boundary comparison on float32-rounded threshold; negligible probability, note in artifact docs. |
| **V2-N9** | LOW | `eval_x10.py --modes lobo` on `unseen` split: `book_to_doc.get(bid)` → None → `filter_mem(mem, None)` returns the full store, so LOBO == gated for unseen books (and `by_doc` at lines 202–205 is dead). | Guard LOBO: if `did is None`, skip/record `lobo=None` for that task; remove dead block. |
| **V2-N10** | LOW-MED | **Chat gate loader ignores feature/schema.** `chat.py:530-538` reads only `threshold` float from `OWN_GATE` and hardcodes `gate_feature="top1_mean"`; no digest/schema check. If `OWN_GATE` is pointed at the v2 artifact (`threshold .0675`, feature margin38), chat would use top1_mean with a margin38 threshold → gate never fires (or wrong units). | Use a shared `load_gate_artifact(path, mem)` (feature, threshold, digest, budget_status) in chat/status; refuse/warn on v1-vs-v2 mismatch; add test that swapping the path raises or switches both feature and threshold. |

(No new correctness defect found in `gate_v2` math, `provenance` core, `verifier` symmetry, `README`-level claims, or the freeze path beyond those above.)

---

## 4. What must happen before I re-score / lift the two remaining V2 vetoes

**V2-V2 (gate-v2 acceptance; OPEN, narrowed).** The artifact is provisional and unwired — acceptable as BUILD2's honest state. To lift: (1) resolve the length bin — length-conditioned thresholds (`thresholds_by_len` with per-bin n, same nextafter rule) or a re-pre-registered calibration whose `<8` bin and independent 9-book FPR meet target; (2) meet the FPR CI/independent criteria (or have the Chair formally re-issue them with the new pre-registration — the `.15` option on these frozen pools is close: 9-book .1685, `<8` .3511); (3) add a fixed-64 stress set and report TPR/FPR there; (4) run the 2nd holdout seed; (5) include the independent 9-book FPR in the artifact/report; (6) fix N1/N4/N6 so the artifact's own TPR-by-length and provenance are trustworthy; (7) keep `budget_status=provisional` and do not wire into chat until then.
**V2-V4 (exact horizon docs/tests; OPEN, narrowed).** `exact_thresh`, full-row tie scan, and ambiguous flag are verified. To lift: add V2-R01/R04 to `tests/` (600-token store; aligned T=32/100/248/255/256; horizon 256−T+1; mid-block; shift+1 SDR-collision case; final block 88 vs 87; bad block 1/257), and record in README/`/own status`/docstring: exact flag = SDR key match ≥ threshold (not block-aligned verbatim), the horizon formula, the final-block off-by-one, and the observed mid-block collision rates (6/24, 12/24, 19/24 at len 100/128/200). No "context-stable exact recall" claim until SpanStore passes. Also fix N2 (overlap metadata) and N3 (aligned exact channel) in the same pass.
**Fast fixes I want to see in the next build (not vetoes):** N1, N2, N4, N6, N9, N10. **V3's full corrected eval** (stream_clean 280 / unseen 180 / LOBO / 1x_gated) and **V1/V4** storage/integration vetoes remain open independently.

---

## 5. Corrections / notes on BUILD2 claims

1. **"Exact_on/off identical because block-prefix keys are often pruned"** (BUILD2 §4) is only partly right: on the gist store exact fires on 18/48 aligned tasks (scores change, targets correct); accuracy is identical because gated is at 48/48; on the raw store exact fires **48/48**. The aligned control as built cannot test the dual-channel exact path and its base .9167 is a task-design ceiling (sub-word candidates).
2. **"pass V3 A point criteria"** (§3.3) is correct for the *point* criteria I can check (FPR point .27, TPR .7475, floor .50, val-book max .36, AUC .801), but the **one-sided 95 % upper bound ≤ .30** (V3's revised criterion) fails at .3141/.3154, and the independent 9-book FPR is **.3148 > .30** (not computed in BUILD2). Treat the artifact as failing acceptance, not passing.
3. **Build-time discrepancy:** my full `eval_x10_gate.py` rerun took **23.7 s** vs BUILD2's 131.5 s (likely load); more importantly it reproduced the committed artifact **exactly** (threshold, pool digests, AUC, per-book table). The artifact is deterministic.
4. **Manifest idempotence (§7 #7):** I accept the `generation` uuid exclusion; my content digest is stable across resave (V1 verified in BUILD2 tests). No objection.
5. **V2-07:** margin38 was shipped; `m28` is implemented and parity-checked. That is a valid Chair/Gate-Scientist choice; no veto. Thresholds for m28 were not calibrated (my 4-book probe: b=.25 `.06964` vs margin38 `.07505`) — do not copy margin38's threshold/text if switching later.
6. **V2-08 leftover from my Round-1 report** (`span_prune.sharp_generate` direct compare) is fixed: it now uses `brain.gate_use` once per call (verified call count 1) and `gate_threshold=None` is safe.

---

## 6. Evidence appendix (files in this run dir; all read-only except new probe files)

```
_v2_reverify_pre_sha.txt            sha256 of 8 active artifacts before probes (all OK after)
_v2_reverify_cpu.py / _out.json     quantile matrix, golden features, exact/tie, artifact+digest,
                                    provenance, split, task-file checks, aligned off/on compare (FAILS 0)
_v2_reverify_gpu.py / _out.json     feature impl parity, N-boundary, gate_use truth table, freeze call
                                    counts, verifier symmetry, aligned gist/raw exact, horizon layout (5.6 s)
eval_x10_gate.py --out _v2_reverify_gate_v2.json   full independent rerun (23.7 s)
_v2_compare_gate.py                 diff committed vs fresh artifact (0 meaningful diffs)
_v2_reverify_gate9.py / _out.json   independent FPR on 9 unseen val books (540 prompts, 9.2 s) +
                                    FPR at all candidate thresholds
_v2_reverify_tasks.jsonl            build_eval_x10.py rerun (sha 3db0a702… == active file)
_v2_reverify_eval_al_off.json / _on.json   eval_x10.py slice (12 aligned, v2 gate, exact off/on)
_v2_inspect_align.py / _v2_inspect_eval.py  aligned task fields + eval output fields
_v2_reverify_misc.py                sdr_k authority + exact_overlap_min (k=32 store)
```
Key outputs:
```
unittest: Ran 50 tests in 1.5s OK
gate_v2 matrix: FAILS 0; b0 thr>max; b1 thr=min; all-equal degenerate tie_count=600
features: parity real m38 3.3e-8, m28 3.4e-8, zmean 4.3e-7, top1 4.1e-8; N=1,2,3,7,8,9,64 all <=1.6e-6
gate_use: empty→(False,0.0) incl None; nonempty None→(True,score); NaN→(False,0.0)+err
freeze: gen gate_calls=1 qp=20; thr=999 gate 1 qp=0 equals_base=True; ask 1/6; sharp 1/5
verifier: prompts 250/254/256 → prompt_lens [250], gates single, alpha [0.2]; prompt_gate==direct
aligned exact: gist 18/48 (targets ok), raw 48/48 (targets ok); max_gist p50 .7109, p90 1.0
artifact: digest 79a07284… match; strict valid; 7 mutations rejected; m=75; thr 0.06750800460577012
holdout: 81/300=.27; Wilson upper .3141; CP upper .3154 (req <=.30 → FAIL)
9-book: 170/540=.3148 (req <=.30 → FAIL); bins <8 .458, 8-16 .361, 16-32 .153, 32-64 .136
bins holdout: <8 .4205 (req <=.35 → FAIL), 8-16 .2991, 16-32 .1059, 32-64 0
candidate thresholds: .25 .067508 TPR .7475 | .30 .064867 .7875 | .40 .059777 .85 (bookmax .48 fail)
                     .15 .077431 .6175 (min .62 fail; 9-book FPR .1685) | .10 .084535 .51125
task file: sha 3db0a702… == meta; counts 280/180/48/40/60; in_prefix 280/280; legacy_overlap 0
aligned tasks: 48; L ∈ {32..255}; starts ≡0 mod 256; prompt == stored prefix; gold == stored next tok
off/on (limit 12): base 10/12, gated 12/12, score-diff rows 4/12, pred-diff 0
exact_overlap_min k=32 store loaded req 64: sdr_k 32, overlap_min 63 (expected 32)  <-- N2
artifact tpr_by_len_bin keys = book ids (== per_book.pos keys)                 <-- N1
artifact sha before/after: unchanged; active artifacts: all OK
```
