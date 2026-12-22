# Round 2 — Cross-Review (Adversarial Reviewer / Verification Engineer)

**Run:** `council/runs/2026-12-22_root_x10/` · **Reviewed:** `round1_gate_scientist.md`, `round1_memory_engineer.md`, `round1_adversarial.md` · **Mode:** read-only cross-review; no source edits; no new GPU jobs (all quoted probes are from Round 1 or the proposals' recorded evidence).

**Scoring basis:** COUNCIL.md's five dimensions, 0–5 each. COUNCIL.md names a "weighted average" without fixing weights; I use **equal weights (0.20 each)** as the primary table so the ranking is transparent, and report a sensitivity check with weights 30/20/20/15/15 (Correctness/Edge/Regression/Performance/Maintainability) at the end. Scores assess **proposal quality**, not role importance; an out-of-role omission lowers coverage/edge scores where it affects the integrated root plan, but I mark it "out of scope" in the coverage matrix so the Chair can see why.

---

## 0. Verdict

| Rank | Proposal | Equal-weight score | One-line verdict |
|---|---|---:|---|
| 1 | **Memory Engineer** (`SpanStore` v4 + manifest) | **4.40** | Strongest root-cause work and the only proposal that fixes F1/F2/F7/F9/F12; needs fixes to the suffix tie rule, chunk-resume/cache, and session-artifact separation before build. |
| 2 | **Gate Scientist** (`zmean` + budget quantile) | **4.30** | Best gate design and provenance; exactly the right diagnosis, but its threshold rule has an off-by-one/tie error, its positive pool keeps the 4-book imbalance, and its budget sweep runs on the contaminated eval harness. |
| 3 | **Adversarial (this report)** | **4.20** | Verification is strong and reproducible, but it is a failure register + tests + rubric, not a build-ready API/invariant design; lower performance/maintainability proposal scores reflect that. |

**Merge recommendation:** do **not** merge either Round 1 proposal as written. Adopt the Memory Engineer's storage/span architecture and manifest, the Gate Scientist's `zmean`/`gate_use`/v2-artifact design, and gate the build on the Stage 0 fixes in §6 (capacity, chunk resume, eval honesty) plus three protocol corrections found in cross-review (§3). The combined plan can pass the ≥4.0 bar after those corrections; each standalone proposal has at least one veto-level gap.

---

## 1. What I adopt and build on

### From the Gate Scientist (`round1_gate_scientist.md`)

1. **`zmean` as the scale-normalized feature** (§3.2): per-position `z = (s1 − μ_rest)/σ_rest` with top-1 excluded from `μ/σ`, mean over last ≤64 positions. It is the right response to the density drift I measured (my top-1 gate calibration on 40 books: AUC .653, 0.5607 → 94.4% in-store / 83.3% val; their probe shows top-1 collapsing to ~.51–.55 at 10× and `zmean` restoring ~.72). I would adopt it **conditionally** on per-book validation (see §5-N3) and on fixing the calibration quantile rule (§3.1).
2. **Single decision path (§4.2–4.3):** `memory_gate_score`, `memory_gate_value` as a compatibility delegate, and one `gate_use(h)` used by `effective_alpha`, `generate_text`, `ask`, `verifier.py:105-113`, and `span_prune_memory.py:85`. This directly fixes the four-way duplication I flagged (F7/F8/F13); I would go further and make `eval_on_cloze` consume the same feature/artifact (see §5-N2).
3. **Gate artifact v2 schema and loader validation (§4.1, §4.5, I6):** `feature`, `threshold`, `thresholds`, `val_false_use_budget`, `tpr_at_budget`, holdout `val_use_rate_holdout`, `episodes`, `dim`, `key_mode`, `sdr_k`, split/seeds/cortex sha, legacy block; strict/lenient loader; new `_v2.json` filenames leaving v1 untouched. This is the provenance fix my F5 and F15 asked for. I would add `store_sha256`, the positive-pool book list, and a per-book TPR block.
4. **Negative-quantile calibration with an explicit false-use budget** (concept, §5.1) and the **calibration/holdout split of the negative pool** (§5.1 step 2): this makes the operating point a policy choice instead of a side effect of `target_tpr=0.85` on positives, and gives an unbiased `val_use` estimate. I adopt the design after correcting the index math (§3.1).
5. **Legacy default + rollback (I1, I7):** `gate_feature="top1_mean"` default, v1 artifacts byte-untouched, and a single-file test harness (`tests_gate_v2.py`) with 18 edge cases. I would fold these tests into the shared suite.
6. **Theirs to adopt as-is:** their code audit of the call sites matches mine; their observation that `val_use` is reported as `.817` in `memory_x10_results.json` but `.895` in the artifact (I confirmed both in the JSONs) is a good independent finding and supports the "unstable threshold" argument.

**I do not adopt without change:** the positives pool ("identical to today's", `stream_files[:4]`), the threshold quantile formula (§3.1), evaluating budgets only through `eval_on_cloze` on the current 96-task set (§3.1/§5-N2), and the illustrative schema's `"dim": 768` (actual `d_model` is 512; a loader built from the example would reject every real store).

### From the Memory Engineer (`round1_memory_engineer.md`)

1. **The alignment root cause is stated correctly and independently confirmed my F2** (§2–3): stored key `k_{b,p} = hidden(x[s..s+p])`; an exact hit requires the query window to equal `x[s..s+T-1]`; shift by 1 drops to .7656, mid-block .9062, re-anchored block prefix returns 1.0. Their `_probe_mem_out.json` numbers agree with my GPU cases A/B/C/E.
2. **`SpanStore` v4 verbatim channel (§4.1):** per-doc token streams (`uint16`, ~1.0 MB at 10×), derived suffix-hash index, cortex fingerprint staleness, deterministic `match`, arbitrary-length spans, chaining. I adopt this as the **only viable fix** for context-stable verbatim recall without 4× read compute (their A1–A5 alternatives are correctly rejected); it does make "exact recall" a token-suffix lookup rather than a neural confirmation — that semantic change must be explicit in `DECISIONS.md` and in `/own status` (their R1 already flags this).
3. **Manifest + atomic multi-channel persistence (§4.2, P2, INV-5):** `max_items=None` (never shrink a loaded store), `overflow="raise"` default, pre-validation of `doc_id` before writing anything, write all channels, manifest last, tmp+os.replace, never write a channel into another channel's path. This fixes F1, F6 (partly), F7 (persistence), F14 (diagnostics via `exact_status`/`last_trace`).
4. **Storage hardening (P3):** `sdr_k` authority for stored SDR stores (fixes my P2 symptom), row-count/`keys_shape` validation and repair for stale span50/span64 metadata, deterministic per-doc pruning budget (`budget_mode="exact"` with index tie-break; uint16 surprises; matches my P7 numbers 160,864 vs 159,360 and 3,984–4,149/doc), per-doc `rows` accounting, `weights_only=True` for v4, and one `append_rows` call per doc instead of 1,240 `torch.cat`s.
5. **Device footprint (P4):** measured evidence that `OwnCortex` retains the checkpoint optimizer (269.6 MB) on GPU (my F12 concern, now measured); pop optimizer/CPU-map; packed uint8 CPU keys (20.4 MB / 41 ms vs 652.7 MB fp32) with the parity caveat. Their measured dual-10× load peak 1051.4 MB / final peak 1157.1 MB is the kind of number my T35 asked for.
6. **Exact-recall hardening (§4.2):** exact margin `top1 − second` / all-tied-same-target rule for duplicate SDR keys (my P2/Gate ties concern; their probe found 191 conflicting duplicate groups at 10× raw), `_exact_memory_match(h, ids)` shim, `exact_recall` returning a `reason` enum, span stepping with `last_trace`, and the 20 edge cases E1–E20 including long-context with arbitrary lead-ins, ambiguous boileplate, threshold 62/63/64, fingerprint staleness, dtype round trips.
7. **Full-file provenance / reproducibility:** `_probe_mem.py`, `_probe_cpu.py`, `_probe_save.py` outputs in the run dir, source-hash immutability tests; and R11 correctly identifies the `tofile`/`.npy` token-cache problem (I verified it independently).

**I do not adopt without change:** the `match` tie rule "pick earliest match within `prefer_doc`" (§3.1/§5-N4), default-on span emission bypassing sampling/repetition penalty for all prompts (§5-N9), the claim that `sdr_k` mismatch can make `sim > 1` (§3), and the absence of any fix to `scale_memory_x10`'s token-cache/resume path and to `prune_by_surprise`'s `max_items=50000` default (§5-N5). Their R11 treats the cache bug as "not a bug in the store"; the chunk-build script is still broken on re-run.

### From my Round 1 report (`round1_adversarial.md`)

I retain all 16 failure entries and the 39-row test plan as the verification baseline. Three places where Round 2 cross-review updates my own position:

- **F2:** the SpanStore design would resolve the deployment failure semantically; my report only specified the invariant/test, not a fix. I would accept it as the fix **only if** the suffix tie rule, fingerprint, false-trigger rate on real book prompts, and "exactness is a lookup, not a cortex act" label are all explicit.
- **F5/F7 SDR details:** the Memory Engineer's `sdr_k` diagnosis is right in direction but their claim "sims can exceed 1" is wrong: the query is always `want_k`-hot, so `sim = overlap/want_k ≤ 1`; the observed defects are self-query `sim = 0.5` at `want_k=128` (exact disabled silently; my P2) and `sim = 1.0` from a 32-hot query matching any subset of a 64-hot key at `want_k=32` (false-exact risk). The fix (stored `sdr_k` authoritative) is right; tests should assert self-query `sim == 1` for every requested `sdr_k`, not just `≤1`.
- **F8:** neither proposal fixes `verifier.continuation_logprob`'s per-candidate truncation/gating or `rows[0]` `used` (Gate routes the comparison through `gate_use` but keeps the confound and its risk 6 explicitly defers the window mismatch). Since the Gate proposal's budget sweep is evaluated with that harness, this moves from "harness nit" to a **veto on any threshold chosen by that sweep** until fixed.

---

## 2. Coverage matrix: my verified failures vs the two proposals

Status: **A** = addressed explicitly (design + tests), **P** = partial / works only under extra condition, **N** = not addressed, **OS** = out of the proposal's declared scope.

| My failure | Gate proposal | Memory proposal | Comment |
|---|---|---|---|
| **F1** 50k truncation (`max_items` default) | OS (N) | **A** | M: `max_items=None`, overflow raise, INV-3, E10, probe B. G not relevant.
| **F2** block-local keys / boundary & mid-block recall | OS (not covered, §7) | **A** (design) | M's SpanStore removes alignment dependence for verbatim; gist remains block-local; semantic redefinition + tie rule caveats (§3.2, N4).
| **F3** `.npy` cache bug, duplicate re-reads, non-atomic save | N | **P** | M: atomic saves + manifest (INV-5), pre-validation blocks duplicate `doc_id` (INV-8), but `scale_memory_x10.tokens_for_book` still `np.load`s raw-bytes (only documented in R11) and chunk resume has no skip/replace policy.
| **F4** 10× eval leakage ("unseen" in-store; 4-doc QA assert; quote index) | **N/P** | **N** | G keeps `stream_files[:4]` positives and evaluates budget via the 96-task cloze; only flags neg-pool narrowness (risk 4) and 60/36 size (risk 3), not that 36/36 "unseen" cloze are in-store at 10×. M says cloze unchanged/gist-only (R5) and never mentions split semantics.
| **F5** gate provenance; 4/40 books; per-book/length confounds | **A** (gaps) | **P** | G: v2 schema, seeds/split/holdout, `episodes`/`key_mode`/`sdr_k`/`dim`, strict loader, per-store calibration; gap: positives still 4 books, no per-book TPR acceptance, no store sha, `dim` typo. M: manifest records `gate_threshold`/store sha but no calibration design.
| **F6** channel/store/gate mismatch; exact not saved; chat mutates artifacts; 8k fallback | **P** | **P** | G: gate↔store validation (5% episodes tolerance), v2/v1 preference; no channel manifest. M: manifest + multi-channel save + atomic + never cross-write paths; but after the consensus flip chat still calls `save(OWN_MEM)` in place, and the 8k fallback's `OWN_EXACT` is untouched by either.
| **F7** exact brittle / hardcoded `.97` / sdr_k / invisible to ask confidence & eval | **N** (I4 keeps exact untouched) | **A/P** | M: sdr_k authority, margin+tie rule, reasons, fingerprint stale, `used_verbatim`, auto-create empty exact channel; still leaves hardcoded `.97` primary override, `ask` early-return on empty primary, and eval still `exact_thresh=2.0`/gist-only (R5).
| **F8** verifier per-candidate truncation/gating; `used`=rows[0]; exact disabled | **P** | **N** | G: single `gate_use` in verifier (I5) but risk 6 defers the window mismatch; no candidate-length symmetry, no `rows[0]` fix, no exact path in eval; its own budget sweep inherits them. M: keeps cloze gist-only by design.
| **F9** pruning tie inflation, surprise collapse, double quantization | N | **A/P** | M: exact per-doc budget, index tie-break, uint16 surprises, docs rows (INV-11, E14, R8). Misses `prune_by_surprise` default `max_items=50000` (N5) and does not quantify post-prune surprise range (my P6: 16/34 unique values in [.94/.87, 1.0]).
| **F10** `read_tokens(block>ctx)` crash; partial-doc orphans | N | **P** | M: pre-validation, pre-doc atomicity, append once per doc, rollback on span failure; tests E3 only valid blocks `{64,128,256}`; no `block <= max_ctx` guard.
| **F11** Prototype store accepted at load but crashes (`write`/`nearest`) | N | N | Neither mentions `PrototypeMemory` though `compress_memory` can select it; needs an explicit reject-at-load test.
| **F12** O(N²) `cat` growth; load peak memory | **P** (I8 gate cost only) | **A** | M: measured optimizer (269.6 MB), dual load 1051 MB / peak 1157 MB, packed CPU 20.4 MB/41 ms, `append_rows` per doc; still Q=64 CPU cost unmeasured (R7) and 109 MB overhead unexplained (R14).
| **F13** `span_prune` hardcodes `range(4)`; gate mismatch for raw | **P** (call site only) | **P** (stale `keys_shape`/meta repair; R8) | Neither fixes `for d in range(4)` (`span_prune_memory.py:50`) or the .5208-vs-.5195 gate reuse.
| **F14** broad `except` → silent 0.0/None vs fatal primary load | **P** | **P** | G keeps legacy silent 0.0 (I1) but fails loud on unknown feature/schema; M adds `exact_status.reason`, warnings, E19. Corrupt-primary crash path still not unified.
| **F15** result/artifact provenance & stale JSONs | **A** | **A** (mostly) | G: v2 schema with seeds/cortex sha/new sidecars; M: new filenames, manifest sha, fingerprints, probes in run dir. Neither wires `memory_compression_results_16k.json` or the un-scripted `dual_memory_results.json`/`x10_gate_results.json` margin claims to a protocol.
| **F16** docs 8000-char limit; long-question `ask`; negative doc ids; duplicate `find_quotes`; relative paths | **P** (empty prompt E18) | **P** (negative doc ids E13; docs rows) | Neither addresses `ask` left-truncation for long questions, `_QUOTE_INDEX` caching, `find_quotes` shadowing, or the 8k-char docs text cap.

**Neither proposal addresses:** F4 eval leakage, F8 harness confound (Gate partly acknowledges), F11 prototype, F13 `range(4)`, the `memory_compression_results_16k.json` staleness, and the post-flip session-artifact collision. These must be assigned in the merged plan or they become build blockers regardless of which design wins.

---

## 3. Cross-critique of the proposals (defects/risks found in review)

### 3.1 Gate proposal — the calibration quantile rule is off by one and tie logic is inverted

`round1_gate_scientist.md` §5.1 step 3:

> `k = floor(budget * n_calib)` … sort `neg_calib` descending; `t* = neg_sorted[k]` … "Then by construction `#{sn >= t*} ≤ k` (ties included, so empirical FPR ≤ budget …)".

For descending `neg_sorted[0] ≥ neg_sorted[1] ≥ …`, choosing `t* = neg_sorted[k]` makes indices `0..k` all `≥ t*`, so the count is **≥ k+1**; with a continuous distribution `FPR = (k+1)/n > budget`, and with ties (likely on SDR or rounded scores) it can be much worse. It only satisfies `FPR ≤ budget` if the rule uses `>` (strict) with `t* = neg_sorted[k]`, or uses `t* = neg_sorted[k-1]+ε` with `≥`, or takes `k = ceil(budget·n) - 1`. This contradicts their own edge tests 8–9 ("assert achieved FPR ≤ budget"; "`budget=0`, `k=0` → threshold = max(neg)+eps, `achieved_val_use_calib=0`" — with `t*=max(neg)+eps` and `>=`, count is 0 only because of the epsilon over max; with `t*=neg_sorted[0]` count is ≥1; and for `budget=1`, `k=n`, they say threshold = `min(neg)` or lower → TPR~1, but their formula takes the `k<n` false branch → `max(neg)+eps` → TPR 0). This is a proposal-level bug that must be fixed before coding; their test 8/9 would fail against their own protocol if implemented literally. *(Derived from the formula; not executed, as the unattended sandbox blocked new Python this turn.)*

Also in the gate proposal:
- **Positives still 4 books.** §5.1 step 1 says "Pools identical to today's"; my independent 40-book probe (§F5) shows that is exactly the source of the calibration bias (per-book pass rate .62–1.00 at the old threshold; all-40 TPR85 is .5885 vs saved .5607). `zmean` may reduce density drift, but it does not make the *positive pool* representative; their risk 4 only asks about the negative pool. Their §5.2 acceptance has no minimum per-book TPR.
- **Budget sweep is confounded by F8/F4.** Step 4 evaluates gated cloze via `eval_on_cloze`, which (a) constructs `OwnBrain` with default feature (`top1_mean`) and never sees `gate_feature` from the v2 artifact unless the builder adds that wiring, (b) scores candidates with prompt truncation depending on `len(cid)` and per-candidate gates, and (c) counts `used` from `rows[0]` only. The 1×/10× `gated == ungated == .3542` pattern in `memory_x10_results.json` and `x10_gate_results.json` at used 95/93/80/58 is already a warning that this harness cannot resolve a 1–2 task budget difference. Their risk 3 acknowledges the 96-task granularity, not the harness confound.
- **Schema error:** `"dim": 768` in §4.1; actual is 512 (`runs/abl_16k_fullkv_gelu_full/best.pt` config `d_model 512`). Minor as an example, but the loader ("strict: dim mismatch raises") would reject the real store if the example is taken literally.
- **Positive:** the `zmean` cost/complexity and legacy-equivalence design is otherwise solid; the bootstrap/paired CI and the two seed pairs make the feature comparison unusually honest.

### 3.2 Memory proposal — SpanStore tie rule can emit wrong verbatim text with `exact=True`

`round1_memory_engineer.md` §4.1 step 4:

> "ties (repeated boilerplate …) → deterministic resolution: if `prefer_doc` (gist top doc) is among ties pick its earliest match; else `ambiguous=True` and return `None` unless all tied positions agree on the same continuation span …"

If the same `min_suffix`-gram occurs twice **in the same preferred doc** with different continuations (common for chapter headers, "of the", repeated dialogue), and the cue is short enough that both candidates tie at `matched_len`, the rule returns the **earliest** occurrence's 32-token continuation with `exact=True` even if the query actually came from the later occurrence. That is a confident wrong verbatim answer, the worst failure mode for a verbatim channel. Their own measurements show max multiplicity 134 at L=8 and 122 at L=24 across the 40 books. Required: compare all tied matches' continuations; if they disagree, prefer longest verified match (up to `max_match`; extend matching backwards as far as the cue/store allow), else abstain (`ambiguous=True`); never "earliest wins" on equal-length ties. Test N4 below.

Other memory-proposal points:
- **"sim can exceed 1" is wrong** (see §1 above); tests should assert self-query sim=1.0 for every requested `sdr_k` and reject `want_k != stored_k`, not just `sim ≤ 1`.
- **`prune_by_surprise` default `max_items=50000` untouched:** their P3 sets `EpisodicMemory` overflow default to raise, but `compress_memory.prune_by_surprise` still constructs the pruned store with the 50k default (`compress_memory.py:34,51-52`); `OwnBrain`'s no-shrink default hides it on load, yet INV-3 (`max_items ≥ len`) is violated at construction and the first write raises. Needs explicit `max_items=max(N, ...)` in prune, plus test N5.
- **Chunk resume:** `read_tokens` pre-validation now raises on an existing `doc_id`; `scale_memory_x10.do_read` has no skip-existing policy and `tokens_for_book` still calls `np.load` on a raw-bytes cache. Re-running any chunk with books 16–39 still crashes at the first cached book before writing anything; the new atomicity does not make the build resumable. R11 documents the trap but does not fix the script.
- **Session vs benchmark artifacts after flip:** the proposal promises active 1× artifacts untouched "until consensus flips them"; once chat points at the x10 files, `chat.py:915` (`/own read` saves immediately) and `chat.py:1483-1486` (exit save) still call `ob.save(OWN_MEM)` on the shared artifact, and the manifest does not make that read-only. A separate writable session store path (or explicit `save=False`/copy-on-write policy) is missing from both proposals.
- **`generate_text` span default-on:** emitting 32 verbatim tokens whenever an 8-token suffix matches (with `min_suffix=8` yielding ~1.19% non-unique 8-grams and 0.05% val presence) bypasses temperature, top_k and repetition penalty for ordinary prompts; R12 flags the policy question but the pseudocode enables it by default. Needs `exact_policy` default and trace assertion (N9).
- **Positives:** the root-cause analysis, measurements, manifest/atomic design, capacity/sdr_k/prune/docs fixes, optimizer release, packed CPU keys, and E1–E20 are the strongest technical work in this round; R11 discovered the cache bug independently.

### 3.3 Adversarial proposal (self-critique)

- It is a diagnostic/test artifact: it gives 16 verified failures, 39 tests and a rubric, but no implementation-ready API/invariant proposal (hence Correctness/Edge high, Performance/Maintainability 3.5/4.0). For the build phase I should attach the concrete fix spec adopted from both proposals, and execute T35 footprint measurements rather than leaving them as requested evidence.
- Some Round 1 tests are **static/unexecuted** (T07/T07b partial-write, T21b long-candidate shape, T27 8k fallback, T28 cache invalidation) and T35 (peak memory) is unmeasured; those are currently test specifications, not verified results. P8 is a stored-key proxy and is labeled as such; the GPU per-book and boundary probes are the primary evidence.
- My F5 reproduction used 8 prompts/book and 150 val prompts; absolute val_use (.833) differs from the recorded .895 (Gate notes .817 vs .895 for n=200 vs earlier). The qualitative conclusions (book bias, threshold gap, per-book spread) hold across all three samples; builders must re-baseline on the exact artifact.
- I did **not** independently verify the Gate proposal's `zmean` AUC numbers (their probe script is in their scratch, not the repo; my read of their table is consistent with their reported bootstrap). If adopted, the builder should re-run `zmean` with the all-40-book positive pool before setting acceptance ranges.

---

## 4. Scores (COUNCIL dimensions, 0–5; equal-weight average)

| Dimension (weight) | Gate Scientist | Memory Engineer | Adversarial |
|---|---:|---:|---:|
| Correctness (0.20) | 4.0 | 4.5 | 5.0 |
| Edge-case coverage (0.20) | 4.0 | 4.5 | 4.5 |
| Regression safety (0.20) | 4.5 | 4.0 | 4.0 |
| Performance & footprint (0.20) | 4.5 | 4.5 | 3.5 |
| Maintainability (0.20) | 4.5 | 4.5 | 4.0 |
| **Equal-weight average** | **4.30** | **4.40** | **4.20** |
| Sensitivity: weights 30/20/20/15/15 | 4.25 | 4.40 | 4.325 |

Sensitivity note: the rank order (Memory > Gate > Adversarial) flips to (Memory > Adversarial ≈ Gate) only under a Correctness-heavy weighting; the difference between Gate and Adversarial is < 0.1 either way. No proposal reaches 4.0 **with zero vetoes** as written; see §6.

### Evidence behind each score

**Gate Scientist — 4.30**
- *Correctness 4.0:* controlled feature comparison with paired bootstrap (10× `zmean − s1` CI [+0.102, +0.236]); explicit formula and edge handling (`N≤1`, duplicated keys, var floor); invariants I1–I9. Deductions: §5.1 quantile off-by-one/tie claim (contradicts its own tests 8–9); budget sweep evaluated on a harness with F8/F4 confounds; positives still 4 books; schema `dim 768` vs actual 512. If the threshold rule is fixed and per-book evidence added → 4.5.
- *Edge-case coverage 4.0:* 18 cases including N=0/1/2/3/7/8, duplicate keys, chunked sums, NaN/Inf, SDR ties, budgets 0/1, degenerate pools, artifact/store mismatch, legacy equivalence, device parity, artifact-feature mismatch, exact-channel precedence, empty prompt. Missing: per-book positive balance, eval-harness contamination/candidate symmetry, feature threading into `eval_on_cloze`, prototype store.
- *Regression safety 4.5:* v1 artifacts byte-untouched, new `_v2.json` sidecars, `top1_mean` default with `1e-6` equivalence invariant, validated loader, rollback by deleting v2 files; no store format change. Risks: verifier/span_prune call-site edits must reproduce old booleans; numeric threshold/feature mismatch guarded by test 14.
- *Performance/footprint 4.5:* measured 7.9 s for 400 prompts × 10× store with full-row stats; no topk, same sim pass, peak ≤64 MB bound, chunking inherited from `max_elems`; CPU-only risk 7 acknowledged but unmeasured.
- *Maintainability 4.5:* one scorer + `gate_use` + schema + `tests_gate_v2.py`; documentation and failure semantics clear. Minor schema/units traps and 5 call-site edits are manageable.

**Memory Engineer — 4.40**
- *Correctness 4.5:* root-cause proof and measurements match my independent GPU probes (shift1 .7656, mid .9062, re-anchored 1.0); fixes F1/F7/F9/F12 with adjudicated invariants; 20-case test list and 13 invariants. Deductions: `match` earliest-tie rule can return wrong verbatim with `exact=True` (N4); "sim can exceed 1" misdiagnosis; `prune_by_surprise` default capacity untouched; chunk-resume/cache not fixed; session-artifact immutability unresolved after flip.
- *Edge-case coverage 4.5:* E1–E20 cover long context with arbitrary lead-ins, boilerplate multiplicity, duplicate SDR keys/conflicting targets, 62/63/64 thresholds, sdr_k mismatch, max_items/overflow, dual save/reload, post-load append, negative/large doc ids, pruning, CPU/GPU parity, dtype round trips, fingerprint staleness, chaining/doc-end, corruption, unseen false-trigger. Missing: F4 split leakage, F8 candidate confound, `block>ctx`, prototype store, same-doc repeated-suffix tie, ask long-question truncation, chunk cache.
- *Regression safety 4.0:* new filenames, v4 additive payload, v3 still loads, hash-pretest of active 1× artifacts, explicit compatibility table. Deductions for default-behavior changes: `EpisodicMemory.write` raises on overflow by default (call-site audit only promised), `OwnBrain.max_items=None` default, `generate_text` span emission default-on bypassing sampling, and the shared-artifact save path after consensus flip.
- *Performance/footprint 4.5:* measured — optimizer 269.6 MB retained, dual load 1051.4 MB/peak 1157.1 MB, CPU packed 20.4 MB/41 ms vs 652.7 MB fp32, append 0.08 s, projections with explicit bounds and E15 tests. Unmeasured Q=64 CPU cost (projected 2.6 s) and 109 MB unexplained overhead flagged R7/R14.
- *Maintainability 4.5:* coherent new module (`SpanStore`), manifest schema, `exact_status`/`reason` enum, shims for old callers, explicit INV table and open questions. Deduction for scope size (storage v4 + channel manager + verbatim channel + cortex footprint in one round) and open manifest questions.

**Adversarial — 4.20**
- *Correctness 5.0:* every ranked failure has a file:line or a reproduced command; 16 failures, 8 CPU probes and 2 GPU probes reproduced the key numbers; limits and unverified items are stated. No competitor matches this evidence density.
- *Edge-case coverage 4.5:* 39-row matrix spanning capacity, block boundaries (aligned/mid/cross/>ctx), degenerate reads, cache/resume, dual persistence, pruning, gate saturation/per-book/length, eval splits/candidate symmetry, prototype, error paths, 1× baselines, footprint. Deduction: several rows are static-only, T35 unmeasured.
- *Regression safety 4.0:* identifies artifact mutation and supplies baseline numbers/hash checks; does not itself specify the compatibility/migration design.
- *Performance/footprint 3.5:* flags O(N²) growth and load peaks but has no measured footprint beyond small probes and no footprint design; relies on others' measurements.
- *Maintainability 4.0:* clear failure IDs, test IDs, rubric and evidence appendix; lacks build-ready API/invariants and a fix spec, which Round 2 now borrows from both proposals.

---

## 5. Edge cases the other proposals missed (new failure hypotheses + tests)

**N1 — Gate quantile rule: budget breach and budget-edge contradiction (Gate).**
*Hypothesis:* `t* = neg_sorted[floor(b·n)]` with `>=` admits ≥ `k+1` negatives, so achieved FPR > budget; ties inflate further; `budget=0` and `budget=1` behave differently from §7 test 9. *Test:* synthetic negative score lists (continuous grid, all-tie, 1e-3 grid); call the new calibration for budgets `{0, .05, .10, .15, .25, .5, 1.0}`; assert `achieved_val_use_calib ≤ budget` and `achieved_val_use_holdout ≤ budget + 0.03`; for `budget=1` assert finite threshold and TPR ≥ .95; for `budget=0` assert threshold > max(neg) (or count 0). *Expected fix:* use strict `>` at `neg_sorted[k]` or `neg_sorted[k-1]+ε`; record tie_count; test with the actual 1/64 SDR grid.

**N2 — Gate v2 feature not threaded through the eval/budget-sweep harness (Gate + Chair).**
*Hypothesis:* `eval_on_cloze` builds `OwnBrain(cortex, memory_path=None, gate_threshold=...)` with default `gate_feature="top1_mean"`; a `zmean` v2 artifact's budget sweep would silently evaluate top-1 thresholds/units while chat uses `zmean`. *Test:* load a synthetic v2 artifact (`feature="zmean"`), run `eval_on_cloze` (or the builder's sweep function) and `OwnBrain.gate_use` on the same prompts; assert identical gate booleans and `used` counts; assert constructing `OwnBrain(gate_feature="top1_mean")` with a zmean artifact raises (Gate's test 14) and that `eval_on_cloze` has an explicit `gate_feature`/`gate_artifact` argument. *Pass:* sweep table rows contain `feature`, `artifact_sha256`, and per-task gate booleans matching `gate_use`.

**N3 — Per-book TPR acceptance missing (Gate).**
*Hypothesis:* with positives from books 0–3 only, a `zmean` threshold can satisfy all-4-book TPR and holdout val FPR while failing books 4–39 (my top-1 probe: per-book mean .584–.659, pass rate .62–1.00 at a 4-book threshold; book-identity spread .075 vs pos–val gap .0195). *Test:* 8 sentence-prefix prompts per each of 40 books; at the chosen budget report per-book TPR min/median/max and a hard floor (e.g. min ≥ .50 at budget .25, or explicitly document book-specific thresholds); fail acceptance if any book is < .35 while the 4-book average passes. Also report AUC with all-40 positives vs 4-book positives side by side.

**N4 — SpanStore same-doc repeated suffix + "earliest match" tie rule (Memory).**
*Hypothesis:* when the cue's `min_suffix` occurs multiple times in the preferred gist doc with different continuations, `match` returns the earliest occurrence's 32 tokens with `exact=True`, i.e. confident wrong verbatim text. *Test:* synthetic doc `… suffix S at pos 100 → "alpha alpha …"; S at pos 500 → "beta beta …"`, cue = `junk + prefix_of_pos500 + S` ending at pos 500, `prefer_doc=doc`; assert returned `pos == 500` or `ambiguous=True/exact=False`; also run a real prompt ending at one of the max-multiplicity 8-grams/12-grams in the 40 books (max mult 134 at L=8, 122 at L=24) and compare emitted span to the known continuation; count false verbatim attributions on 500 random stored suffixes of length 8/12. *Pass:* zero wrong-span returns with `exact=True`; if the design cannot distinguish, it must return `ambiguous=True` and fall back.

**N5 — `prune_by_surprise` default capacity still 50,000 (Memory + Gate integration).**
*Hypothesis:* Memory's INV-3 ("max_items ≥ len") is enforced only in `OwnBrain`; `compress_memory.prune_by_surprise(mem, 0.5)` constructs `EpisodicMemory(..., max_items=50000)` (default line 34/51) with 160k kept rows; with `overflow="raise"` the next write raises instead of silently dropping (better, but still a broken store/API), and without that change it silently truncates. *Test:* call `prune_by_surprise` directly on `episodic_memory_16k_x10_raw.pt`; assert returned `max_items ≥ len(pruned)` and a subsequent 3-row write succeeds; also test `compress_memory.add` path (it calls `prune_by_surprise` without `MAX_ITEMS`). *Expected:* prune sets capacity to `max(rows, max_items_requested)` and records it in meta.

**N6 — Span coverage vs read limits (Memory).**
*Hypothesis:* chat `/own read` calls `read_text(max_tokens=3000)` → `span.append_doc` stores ≤3000 tokens, while x10 build stores 7,968/book; a cue from tokens 5000–5050 of a book read via chat returns `no_match` although `docs["text"]` holds the first 8,000 chars; docs `n_tokens`/span length/gist rows diverge. *Test:* scratch store; read a 7,968-token book via `read_text(max_tokens=3000)`; assert `len(span.tokens_for(doc)) == 3000`, `len(doc_ids rows) == 2999`, `docs[doc]["n_tokens"] == 2999`; query cue at token 5000 → expect explicit `no_match`/`covered=false` reason (add a per-doc `span_len` to status); same test for the x10 path (7968/7967). *Pass:* status/API makes per-channel coverage explicit; no silent assumption of full-book verbatim.

**N7 — CPU packed popcount vs GPU fp16 tie parity (Memory).**
*Hypothesis:* INV-10 claims identical top-k indices "using lowest-index tie-break", but `torch.topk` on equal similarities (common with duplicate packed keys: 1,403 duplicate rows / 335 groups at 10× raw per their own probe) is not guaranteed to break ties by lowest index consistently across CPU/GPU or chunk boundaries. *Test:* store with 20 duplicate keys (same 64-hot code, different vals), query = that key + 255 random keys; compare `nearest_index`/`topk_neighbors` indices and sims CPU (packed) vs CUDA (fp16) exactly; also force chunk size 1 vs default. *Pass:* identical indices (or API returns sorted-by-index among ties), not just equal sims; if custom tie-break is needed, implement and document complexity.

**N8 — Active artifact immutability after the consensus flip (both).**
*Hypothesis:* both proposals test hashes only while chat still points at 1×; once chat is wired to x10, `/own read` + `/own save`/exit (`chat.py:915, 1483-1486`) writes the shared x10 store in place; Gate's v2 gate file then describes stale bytes/rows. *Test:* hash `episodic_memory_16k_x10_compressed.pt`, `..._x10_raw.pt`, x10 gate JSON and manifest before/after a scripted `printf '/own read ...' | python3.13 chat.py` smoke on a scratch config; assert unchanged; require chat to write to a separate session path (e.g. `cortex_v2/session/...`) or require explicit `--save-path`. This is a test neither proposal includes.

**N9 — Span hijack of sampled generation / policy defaults (Memory; R12 acknowledged but untested).**
*Hypothesis:* `generate_text(prompt, temperature=0.9, repetition_penalty=1.2)` with a prompt whose last 8–12 tokens match stored prose returns a 32-token verbatim span, ignoring sampling and penalty; users typing a quoted phrase get silent continuation. *Test:* prompt = 12-token stored n-gram, `temperature=0.9`, `top_k=40`, `repetition_penalty=1.2`, `use_memory=True`; assert per `exact_policy` either (a) no span unless `temperature<=0`, or (b) span allowed but `last_trace` and a `used_verbatim` flag reported; run 200 such prompts and count span triggers vs `exact_span=False`; assert deterministic output for greedy. Also verify `use_memory=False`/`exact_span=False` yield 0 spans.

**N10 — Stale result/store provenance remains (both).**
*Hypothesis:* `memory_compression_results_16k.json` describes a 16,192-row store (`gate .4929`), the active store is 15,936 rows (`gate .5208`), and `memory_gate_16k_compressed.json` `bytes=1135555` ≠ current 1,135,491; neither proposal's validation covers sidecar result JSONs or the `.json` gate's bytes for v1. *Test:* a provenance check script asserts every gate/store/result tuple matches actual bytes/sha and fails CI otherwise; verify `memory_gate_16k_compressed.json` still loads under new code and is flagged stale until re-emitted.

---

## 6. Merged implementation order, blockers/vetoes, and what would change my scores

### 6.1 Recommended merged order (single builder per stage; no parallel edits to the same files)

| Stage | Content | Source | Exit test / acceptance |
|---|---|---|---|
| **0a — Capacity & save safety** (blocker) | `OwnBrain(max_items=None)` → never shrink loaded store; `EpisodicMemory.write` overflow raise default (`drop_oldest` opt-in); `prune_by_surprise` capacity `max(rows, requested)`, exact per-doc budget/index tie-break, uint16 surprises, docs `rows`; atomic tmp+replace; fix `docs` accounting on trim | Memory P2/P3 + my F1/F9 | My P1 reproduced then fixed (160,864+3 stays 160,867); T01/T02/T22/T23/T24; prune test N5; `prune_by_surprise` direct call keeps capacity |
| **0b — Chunk build/resume** (blocker, empty diff otherwise) | `tokens_for_book` use `np.save`/`np.load` or `np.fromfile` consistently; chunk `--read` skip existing doc ids (or explicit `--replace`), atomic per-book checkpoint, manifest of completed chunk ranges; validate 40×7,967 before finalize; assert doc coverage | my F3 + Memory R11/INV-8 | Re-run `--read 0 10` on a copy: identical row/doc counts, no duplicates; cache-present rerun of 16–20 succeeds; T05–T08; kill-mid-chunk scratch test leaves prior store loadable |
| **0c — Eval honesty** (blocker for any gate/sweep number) | Store-aware cloze labels (membership from selected store docs, not `MEM_BOOKS`), add book-disjoint held-out set (val books) and per-book reporting; `build_qa_set` N-doc parametrization; `QuoteIndex` path from manifest/brain and cache invalidation; `continuation_logprob` same truncation window/gate across candidates; `used` per task; expose exact path or document disabled; `base_best` cleanup | my F4/F8 + Gate §8.6 | For 10×: zero in-store items in "unseen"; 95/96 used replaced by per-task definition; construct a cloze task with unequal candidate lengths and assert identical gate/alpha across rows; rerun 1× baselines byte/score-identical |
| **1 — Gate foundation** | `zmean` spec + `gate_use`/`memory_gate_score`, route all five call sites; v2 artifact schema (+ `store_sha256`, positive book list, per-book TPR), strict/lenient loader; **fixed quantile rule**; calibrate on balanced/all-40 positives; thread feature/artifact into `eval_on_cloze`; keep `top1_mean` default and v1 files untouched | Gate §3–6 + N1–N3 | `tests_gate_v2.py` passes incl. fixed quantile tests; v1 scores bit-equal; 1×/10× v2 artifacts show per-book TPR floor and holdout FPR within budget+.03; sweep table records feature/artifact sha |
| **2 — Storage hardening** | `sdr_k` authority (raise/warn on requested mismatch; test self-sim 1.0 all k), keys_shape/rows validation+repair for v3, `weights_only=True` for v4, CPU packed keys parity test, `OwnCortex` drop optimizer state, `append_rows` once per doc | Memory P3/P4 | E1–E3, E8–E16 subset; N7; `torch.cuda.max_memory_allocated` reported for 1×/10×; 1× artifacts load identically |
| **3 — SpanStore v4 (opt-in)** | New module + fingerprint (checkpoint+LoRA+tokenizer sha) + manifest; **fix tie rule** (longest-match/ambiguous→fallback, never earliest on disagreement); coverage status; `exact_recall` reasons; `generate_text` span stepping behind `exact_policy` default off/safe; `last_trace`/confidence `used_verbatim` | Memory P1/P2 + N4/N6/N9 | E5/E6/E7/E17/E20 + N4/N6/N9; long-context eval (aligned/mid/cross/>ctx) ≥ raw baseline and zero wrong-span `exact=True` on repeated boilerplate; fingerprint stale test |
| **4 — Calibrate & wire** | Build x10 artifacts with all fixes; calibrate v2 gates on fixed harness (1×/10×) and choose budget by pre-registered sweep; chat config from manifest (primary + span + exact policy + gate v2), complete 8k fallback incl. `OWN_EXACT`, **separate writable session store** so chat never writes benchmark artifacts; `/own quote` uses manifest-aware index | both + my F6/F15/N8 | `/own` smoke on scratch config; pre/post sha256 of all active artifacts unchanged; 1× QA/lexical/paraphrase/cloze baselines match recorded values; x10 chat loads primary 160,864 + span 40 docs + gate x10 |
| **5 — Adversarial verification** | Re-run my P1/P2/P4, cache check, GPU cases A/B/C/D/E, per-book gate probe, T01–T35 + E1–E20 + N1–N10; independent builder claims checked by Chair | this report | `VERIFY.md` pass/fail per test; zero vetoes; weighted score ≥4.0 |

### 6.2 Blockers / vetoes for the Chair

- **Veto V1 (data loss):** no merge until 0a lands and my P1-equivalent passes (`max_items` never shrinks; prune capacity fixed). Both chat exit-save paths must be covered.
- **Veto V2 (eval):** no gate/cloze/budget claim may be accepted while F4/F8 are open. In particular the Gate proposal's budget sweep on the current 96-task set is not admissible evidence, regardless of its probe quality.
- **Veto V3 (gate protocol):** Gate artifact cannot ship with the off-by-one/tie quantile rule; must pass N1 tests and include per-book TPR acceptance (N3) and feature threading into eval (N2).
- **Veto V4 (verbatim correctness):** SpanStore cannot be default-on in chat until the same-doc repeated-suffix rule (N4) has a passing adversarial test and the "verbatim lookup, not cortex-confirmed exact" semantic is recorded in `DECISIONS.md`; `exact_policy` default must be decided (N9).
- **Veto V5 (build reproducibility):** chunk resume/cache (0b) must be fixed before x10 stores are regenerated or extended; no re-run of `--read` may crash or duplicate.
- **Veto V6 (benchmark immutability):** after consensus flips chat to x10, `/own read`/`/save`/exit must not write active benchmark stores/gates; manifest alone is not sufficient — separate session path or explicit `--save-path`.
- **Conditional (not veto):** Memory's `EpisodicMemory.write` overflow-default and `OwnBrain.max_items=None` changes require a call-site audit (all `OwnBrain(`/`EpisodicMemory(` constructors in repo) and a compatibility note; Gate's verifier routing requires the 1× cloze/QA baselines rerun.

### 6.3 What evidence would change my scores

- **Gate up (→ ~4.6):** fix quantile rule; add all-40-book positives or per-book TPR floor and pass N1–N3; wire feature into `eval_on_cloze`; report zmean AUC/holdout FPR on 40-book pools (my top-1 probe suggests the 4-book calibration under-serves some books; if zmean holds at ~.70 AUC with per-book min TPR above the floor, Correctness 4.5–5, Edge 4.5). **Gate down (→ ~3.8):** if all-40-book calibration lowers zmean AUC materially or per-book TPR falls below .5 for several books, or if the budget sweep on the fixed harness loses >1 cloze task at budget .25.
- **Memory up (→ ~4.6):** fix the same-doc suffix tie rule (longest/ambiguous), fix `scale_memory_x10` cache/resume and `prune_by_surprise` capacity, provide a separate session store path, run N4/N6/N7/N9; then Correctness 4.7–5, Regression 4.5. **Memory down (→ ~4.0):** if the council judges token-suffix lookup unacceptable as "exact recall" (R1) and requires neural anchor verification, or if false verbatim spans on real prompts exceed the stated tolerance, or default span stepping degrades sampled chat smoke.
- **Adversarial up (→ ~4.4):** execute T35 footprint numbers and add a build-ready fix/invariant appendix (merging the adopted API from both proposals); **down (→ ~4.0):** if builder can show a ranked failure is a probe artifact (e.g. the P1 max_items path never used by the intended chat config, or gate numbers are seed-specific and reversed on the builder's exact artifact). I would want the builder to reproduce P1, P2, P4 and cases A/B/C/E independently before trusting either direction.
- **All proposals:** any claim in Round 2 or BUILD without either a committed script (not scratch-only) or a quoted command transcript caps that proposal's Correctness at 2 under my Round 1 rubric; this applies to the Gate and Memory probe scripts currently sitting in `C:\Users\User\AppData\Local\hermes\cache\scratch` and to my own scratch probes — the builder should commit the final verification scripts under `council/runs/2026-12-22_root_x10/` or `tests/`.

---

## Appendix — machine-readable scores

```json
{
  "round": 2,
  "reviewer": "adversarial",
  "weights_equal": {"correctness": 0.2, "edge_case_coverage": 0.2, "regression_safety": 0.2, "performance_footprint": 0.2, "maintainability": 0.2},
  "proposals": {
    "gate_scientist": {
      "scores": {"correctness": 4.0, "edge_case_coverage": 4.0, "regression_safety": 4.5, "performance_footprint": 4.5, "maintainability": 4.5},
      "weighted_average": 4.30,
      "vetoes": [
        "V3: negative-quantile rule t*=neg_sorted[floor(b*n)] with >= admits >=k+1 negatives (FPR > budget); budget 0/1 contradict test 9",
        "V2: budget sweep relies on eval_on_cloze with F4 in-store 'unseen' labels and F8 per-candidate truncation/gating + rows[0] used",
        "N2: v2 gate feature not threaded into eval_on_cloze; N3: positives still 4/40 books with no per-book TPR floor"
      ],
      "evidence": [
        "round1_gate_scientist.md §5.1 step 3, §7 tests 8-9, §4.1 schema dim 768 vs actual d_model 512",
        "round1_adversarial.md F4, F5, F8, P8/P9 and probe_gpu_gate_books.py",
        "memory_x10_results.json gate_x10_top1 val_use .817 vs artifact .895"
      ]
    },
    "memory_engineer": {
      "scores": {"correctness": 4.5, "edge_case_coverage": 4.5, "regression_safety": 4.0, "performance_footprint": 4.5, "maintainability": 4.5},
      "weighted_average": 4.40,
      "vetoes": [
        "V4: SpanStore tie rule 'earliest match within prefer_doc' can emit wrong verbatim with exact=True (N4); default-on span stepping bypasses sampling/repetition (N9)",
        "V5: scale_memory_x10 token cache (tofile/np.load) and chunk resume/duplicate policy not fixed (R11 only documented; INV-8 re-read creates new doc_id)",
        "V6: after consensus flip chat /own read + /save/exit still write active x10 artifacts; manifest does not enforce a session store",
        "N5: prune_by_surprise default max_items=50000 violates INV-3 at construction"
      ],
      "evidence": [
        "round1_memory_engineer.md §4.1 step 4 tie rule; §4.2 read_tokens doc_id pre-validation; R11; §1 item 4 'sim can exceed 1' misdiagnosis",
        "round1_adversarial.md F1/F2/F3/F6/F9/F12; probe_adv.py P1/P2/P7",
        "_probe_mem_out.json alignment_scan_raw_x10 and dual_mem_after_load 1051.4 MB"
      ]
    },
    "adversarial": {
      "scores": {"correctness": 5.0, "edge_case_coverage": 4.5, "regression_safety": 4.0, "performance_footprint": 3.5, "maintainability": 4.0},
      "weighted_average": 4.20,
      "vetoes": [],
      "limitations": [
        "verification artifact, not a build-ready API/invariant design",
        "T07/T07b/T21b/T27/T28 static-only; T35 footprint unmeasured",
        "P8 proxy and probe val_use .833 vs recorded .895 (sample/pool differences); zmean not independently reproduced"
      ],
      "evidence": ["round1_adversarial.md F1-F16, T01-T35, P1-P9, GPU cases A-E"]
    }
  },
  "recommended_order": ["0a capacity/save", "0b chunk build/resume", "0c eval honesty", "1 gate foundation (fixed quantile, balanced positives, eval wiring)", "2 storage hardening", "3 SpanStore opt-in (fixed tie rule)", "4 calibrate & wire (x10 manifest, separate session store)", "5 adversarial verification"],
  "merge_recommendation": "No Round 1 proposal is merge-ready as written. Combine Memory SpanStore/manifest/storage hardening with Gate zmean/gate_use/v2 artifact; gate the build on Stage 0 fixes and vetoes V1-V6; pass requires score >=4.0 with zero vetoes after corrections."
}
```
