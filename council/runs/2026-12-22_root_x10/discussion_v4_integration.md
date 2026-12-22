# Discussion Round 2 — Adversarial Verifier V4 (Integration, UX & Runtime)

**Run:** `council/runs/2026-12-22_root_x10/` · **Read:** `discussion_builder_1.md`, `BUILD.md`, `verify_v1_storage.md`, `verify_v2_gate_memory.md`, `verify_v3_eval_honesty.md`, `verify_v4_integration.md`, `DECISIONS.md`.
**Mode:** no source edits; no commit. Read-only probes on the **current working tree** (post-BUILD, 19:24–19:28) plus the frozen HEAD baseline in `_v4_baseline/`.
**Current-tree checks:** `tests/test_phase0_safety.py` → **30/30 OK** (0.73 s); active artifacts unchanged vs `_v4_baseline_manifest.json` (`_v4_artifact_check.py` → `[]`, no stray sidecars); 7 source files modified. New probes: `_v4_discussion_probe.py` (A–F), `_v4_discussion_gpu.py`, `_v4_discussion_gpu2.py`, `_v4_discussion_probe3.py`, `_v4_docs_check.py`; outputs in `_v4_discussion*_out.json`, `_v4_docs_check_out.json`.

---

## 0. Bottom line

I accept the builder's classification table as substantially accurate: the BUILD genuinely fixes the 10× 50k collapse *for chat's explicit-cap load*, single-file atomicity, duplicate `doc_id`, cache migration, `span_prune` dynamic docs, `prompt_gate` and `dirty` read-only exit. **But all 9 V4 vetoes are still open in the current tree**, five only partially mitigated. A tenth issue (V1-02 empty SDR store) and two new regressions from the Phase 0 edits are confirmed independently below.

| Veto | Current-tree evidence (19:26) | Status | Lifts when |
|---|---|---|---|
| **V4-V1** capacity/data loss | `_respect_capacity` (`cortex_v2.py:98-113`) returns `None` when `requested is None` → 10× saved cap 500,000 wiped (probe A); 1× default None; chat's `OWN_MAX_ITEMS=500_000` raises 1× saved cap 50,000→500,000 **on save** (probe A `1x_saved_max_items_after_chat_cap=500000`); prune tie inflation 90,357 vs 80,432 (probe3) | **OPEN** (regression: new cap wipe; old 50k drop gone for chat only) | V1-T01..T04 + P1/P4 + probe A/B/C; saved cap preserved, origin recorded |
| **V4-V2** benchmark immutability | `dirty` guard at `chat.py:686,1501` works for status-only exit; **`chat.py:932` `/own read` still saves `OWN_MEM` unconditionally**, `/save` after read saves it; save writes `X.exact.pt` + `X.manifest.json` beside the benchmark (probe E/F); `OWN_MAX_ITEMS` rewrites the 1× saved cap (probe A) | **OPEN** (partial) | Session store + protected-path guard; pre/post sha of §8 artifacts; no sidecars (T8, V1-T23) |
| **V4-V3** exact persistence | 1× dual save/reload from primary alone restores exact 31,875 (`channel_status.ok`, no warnings) — **fixed for non-empty SDR**; empty SDR load raises `RuntimeError` (probe B); 8k fallback still no `OWN_EXACT` (`chat.py:59/65`); `recall_text` (`cortex_v2.py:664`) ignores exact | **OPEN** (partial) | V1-02/V1-19 + V4-07 + status reason; P3/T13 |
| **V4-V4** caller API compat | `live.py:361` `want_k = int(sdr_k) if sdr_k else stored_k` (k=32→self-sim 0.5 not fixed); legacy `/read` still unguarded (`chat.py:735`) with `overflow="raise"`; downward caps in `chat.py:377/383`, `pretrained_brain.py:259`, `roam.py:349/355`; `max_items:null` still `version: 3` (`live.py:321`) | **OPEN** | sdr_k authority, `/read` try, caps removed, v4 bump; T9/T14/T15/V1-T27 |
| **V4-V5** 8k fallback | `chat.py:58-72` fallback block does not reassign `OWN_EXACT`; 16k sleepraw d=512 vs 8k d=384 → silent `none` | **OPEN** | `OWN_EXACT = episodic_memory_8k_sleepraw.pt` (31,744 rows) + gate pairing; T13 |
| **V4-V6** quote index | `get_quote_index` prefers brain docs + `invalidate_quote_index` (good); **duplicate `def find_quotes` still at `chat.py:213` and `:295`**; hybrid returns `[]` when index None; 24 train docs still 8k-char text; `/own read` still 0..15 | **OPEN** (partial) | remove dead def / real fallback; 40-doc quote test; coverage note |
| **V4-V7** resume | cache magic/fromfile migration + idempotent skip landed per BUILD/tests; I did **not** re-run `do_read(16,20)` on a scratch store (not yet verified by me); V1-11 validation (short/out-of-vocab) and V1-20 repair/finalize rows still open | **OPEN** (unit-level only) | scratch `do_read(16,20)`×2 + finalize row counts (T-V7) |
| **V4-V8** docs honesty | `_v4_docs_check.py`: **3/15 pass, 12 fail** — gate bytes 1,135,555≠1,135,491; README 15,872/1.131, table 8,237 "active", chat section 8k default, missing quote/mode/task, x10 unseen caveat absent; PROJECT_INDEX 15,872; `.gitignore` lacks manifest; HELP `/own ask` still promises generation+confidence | **OPEN** | T18 zero fails; README/PROJECT_INDEX/HELP + gate bytes regenerated/marked |
| **V4-V9** eval symmetry | `prompt_gate` landed: gate equal across candidates (GPU probe 0.6721 for all). **Scoring window still candidate-dependent**: `verifier.py:112` truncates `pid` by `max_ctx-len(cid)` → 250 vs 236 prompt tokens for 1-vs-20-token candidate; score of the 1-token candidate changes **+0.064** under a shared 236-window (−2.1896 vs −2.2536). `used` still `rows[0]` (`compress_memory.py:153`) | **OPEN** (narrowed to truncation + used) | shared truncation by max candidate length + per-task `used`; GPU probe `pid_len_differs=false`, `c1_score_delta_from_window=0` |

Baseline rubric score stays **not merge-ready**; provisional integration score of the current tree: Correctness **2.5** (real wins, but cap wipe + stale-manifest pairing + partial-commit save remain), Edge **3.0**, Regression **2.5** (legacy `/read` crash risk, 1× cap rewritten on save, docs stale), Performance **3.5**, Maintainability **3.0** → weighted **2.9**. Target ≥ 4.0 with zero vetoes.

---

## 1. Response to builder classifications and questions

### 1.1 Per-finding response (V4-01 … V4-19)

| ID | Builder class | My response after re-probing current tree |
|---|---|---|
| **V4-01** | CONFIRMED (cap semantics remain V1-01) | **Agree, with a sharper statement.** The 50k catastrophic drop is gone **only because chat passes `OWN_MAX_ITEMS=500_000`**; the default `OwnBrain(cortex, memory_path=…)` now sets `max_items=None` on a saved-500k store (probe A: `x10_default_max_items: null`) — the saved cap is erased, not preserved. On 1× the same chat cap *raises* the persisted 50,000→500,000 when chat saves (probe A); that is a benchmark metadata mutation. Fix `_respect_capacity` precedence (see Q1/Q2 below) and stop passing a cap to the benchmark load. |
| **V4-02** | CONFIRMED (partial; `dirty` fixes read-only exit) | **Agree.** Verified `dirty` guard at `chat.py:686` and `:1501`. Still open: `/own read` saves `OWN_MEM` (`chat.py:932`), `/save` after any read writes it, sidecars are created next to benchmarks, and the 1× saved cap is rewritten (probe A/E/F). Session-store isolation is the only closure; `dirty` is necessary but not sufficient. |
| **V4-03** | CONFIRMED (baseline; exact persistence landed in BUILD; residual V1-02/19 + 8k) | **Agree; narrow V4-V3 accordingly.** Probe E: exact 31,875 restored from primary alone with matching sha, `channel_status` `loaded:31875/ok`, zero warnings — real improvement. Residual remains: empty SDR exact cannot load (probe B, `RuntimeError: cannot reshape tensor of 0 elements`); 8k fallback; `recall_text` still gist-only; `/own status` never prints `channel_status`/`load_warnings`/persisted-vs-session. |
| **V4-04** | CONFIRMED (capacity default fixed; tie inflation open) | **Agree.** Probe3 on current `prune_by_surprise`: 160,864 → **90,357** rows with `max_items` preserved 500,000 and a new object returned (capacity bug fixed). Tie inflation remains +9,925 rows (+12.3 % vs 80,432): docs 4,024→2,533, 3,990→2,174, 4,034→2,320, 4,149→2,571, 4,024→2,535. I accept V1's position that this is **not a standalone Phase-0 merge veto** *only if* BUILD/docs state the active gist is frozen and gate calibration is blocked until V1-06 exact-budget lands. Since your Batch A item 3 includes it, include V1-T17/T18 in the merge gate instead of deferring. |
| **V4-05** | CONFIRMED (regression risk from overflow raise) | **Agree; still open.** `chat.py:735` `res = ep.read(sents, max_tokens=max_tok)` has no `try`; `/read` at cap raises `OverflowError` out of the REPL loop. `EpisodicChat` (`chat.py:377,383`) still assigns 50,000 downward on load, so legacy `/read` hits the cap at 50k again (silently before; traceback now). `pretrained_brain.py:259`, `roam.py:349/355` same. Fix caller-by-caller per your §4 row. |
| **V4-06** | CONFIRMED (meta preservation fixed; format/sidecars not) | **Agree.** Probe E: existing meta keys preserved (+`role` added); `max_items:null`/`overflow` still written under `version: 3`; resave primary sha identical but manifest not byte-identical (`created` timestamp, full docs blob — probe E `resave_manifest_identical:false`); `*.manifest.json` not in `.gitignore` (probe F; `git check-ignore` rc=1). Bump to v4 + document old-loader `TypeError` (V1-T27); move manifests to session dir or ignore them. |
| **V4-07** | CONFIRMED | **Agree; answer to Q6 below.** Fallback block `chat.py:58-72` still leaves `OWN_EXACT` at the 16k path; silent dim drop. Add `OWN_EXACT = Path("cortex_v2/episodic_memory_8k_sleepraw.pt")` and pair the gate with the chosen store (`memory_gate_8k_compressed.json` for 7,936 rows / .5303; `memory_gate_8k.json` if raw). |
| **V4-08** | PARTIAL/CONFIRMED | **Agree.** Brain-docs-first index + invalidation verified in code (`chat.py:265-292`); duplicate `find_quotes` still shadowed (`:213` dead, `:295` live, returns `[]` if index None); 24 train docs via 8k-char `docs.text` (`retrieval_qa.py:125-131`); `/own read` help still 0..15. Test a book ≥16 query and assert 40 docs. |
| **V4-09** | CONFIRMED | **Agree.** `live.py:361` still prefers requested `sdr_k`; `cortex_v2.py:259` and `:342` dim check with no primary-side warning; `/own status` unchanged (`chat.py:856-887`: episodes/docs/alpha/k/temp/key/store, exact path/sim_thresh, bridge, gate float — no rows/cap/sdr_k/load_warnings/channel_status). |
| **V4-10** | CONFIRMED (partial) | **Agree.** Still two full loads (`cortex_v2.py:250` peek + `:257`/`:340` load). Status gaps above. Optional: single load via `EpisodicMemory.from_payload` or pass loaded ck; not blocking by itself if status is fixed. |
| **V4-11** | CONFIRMED | **Agree; answer to Q7 below.** Keep `/own ask` extractive in Batch B; fix HELP/README/status; label `recall_text` gist-only + fallback count; do not route to `b.ask` without Chair decision. |
| **V4-12** | PARTIAL/CONFIRMED | **Agree with BUILD's own caveat, and refine mine.** `prompt_gate` removed the **gate flip** (my earlier probe C alpha 0.0 vs 0.2 no longer reproduces; GPU probe gate equal 0.6721). Remaining defect is the **scoring window**: 1-token candidate scored on 250 prompt tokens, 20-token candidate on 236; delta +0.064 on a real model. `candidate_scores` should compute one truncated prompt from `max(len(cid))` and pass its ids; `continuation_logprob` should accept `prompt_ids`. Plus `used = rows[0]` → per-task `any(alpha_eff>0)`. |
| **V4-13** | CONFIRMED (Phase 3 / next build) | **Agree it's not a 4 GB OOM today; disagree on deferring if cheap.** Measured current tree: heaviest chat config (x10 comp + **x10 raw exact** + task cortex/LoRA) peak **1,550.2 MB**, reserved 1,614 MB of 4,095.5 MB; 1× dual + task 1,264.9 MB. `OwnCortex` still retains `ck["optimizer"]` (`cortex_v2.py:157`, 257.1 MB per cortex on GPU; 514 MB in the x10-dual+task config). Dropping `ck["optimizer"]`/`ck["eval"]` before assigning `self.ck` is ~5 lines and cuts the peak to ~1,040 MB. Put it in Batch A if capacity allows (I'll test `ck_optimizer_mb==0`); if deferred to Phase 3, record this measurement and the rule "≤2 cortex instances, no span channel on 4 GB". |
| **V4-14** | CONFIRMED | **Agree.** `ensure_task_brain` unchanged (`chat.py:587-594`); `task_error` not printed at the failure point; still retries per prompt; second cortex +544 MB (1×) / +543 MB (x10 dual). Fix: print `task_error` once at failure, cache the failure, optionally swap LoRA on the base cortex. |
| **V4-15** | PARTIAL/CONFIRMED | **Agree; evidence status = unit tests + code only.** `tests/` covers `load_token_cache` magic migration, corrupt/empty, `do_read` skip, bounds. I have not re-run `do_read(16,20)` twice against a scratch copy; that end-to-end resume + finalize row-count test (V1-20/V1-T29) remains my V4-V7 gate. |
| **V4-16** | CONFIRMED | **Agree (Phase 1).** `compress_memory.py:102` still `stream_files[:4]`; used by x10 finalize. Gate provenance absent. Not a Phase 0 merge gate; is a precondition for any Phase 1 threshold. |
| **V4-17** | CONFIRMED | **Agree.** `chat.py:377,383`, `pretrained_brain.py:259`, `roam.py:349,355` still lower caps. Fix all to `_respect_capacity` semantics or explicit overflow. |
| **V4-18** | CONFIRMED | **Agree.** Duplicate `find_quotes`, `/own read` 0..15, stream-glob paths unchanged. Batch B docs/help pass + doc-provenance test. |
| **V4-19** | CONFIRMED | **Agree.** `/own sleep` still gives no stale-store warning; `chat.py:950-1033` unchanged. Add `store_stale` based on LoRA sha/mtime vs manifest cortex + LoRA fingerprint; status flag. |

### 1.2 Answers to builder §6 questions

- **Q1 (capacity precedence on saved `None`).** Confirm your proposal with one guard: for **loaded** stores, `requested is None → eff=saved`; finite `requested` on a finite saved cap → `eff=max(saved, len(mem), req)`; on a saved `None` store → keep `None` unless `truncate_cap=True`/explicit session cap is passed (then record origin=`requested`). **Benchmark/read-only loads must ignore `requested` entirely** (do not pass `OWN_MAX_ITEMS` when loading `OWN_MEM`; the session store carries the cap). If you keep a finite cap for a session copy seeded from an unbounded store, it must be a separate object/path, never written back to the benchmark. Test probe A: x10 default→`500000`, 1× default→`50000`, 1× chat-load with no cap override→`50000`, saved None + no session flag→`None`.
- **Q2 (capacity origin / persist effective).** No: persist the **effective loaded cap** only when it was explicitly raised (origin=`requested`/`session`) — for a benchmark load that raises nothing, the saved value must round-trip unchanged. Manifest: `max_items` + `max_items_origin` ∈ {`saved`,`requested`,`session`,`legacy`,`unbounded`} + `max_items_saved_at_load`. That satisfies V1-T02 (100k stays 100k with requested None) and avoids the 1× 50k→500k rewrite in probe A.
- **Q3 (calibration negative pool).** Endorse your 150 prompts/book × 4 val books = 600 proposal, with per-book unique normalized dedupe recorded; split 300 calib / 300 holdout by hash. This meets V2's `n_calib,n_holdout ≥ 300` and V3's ≥4 disjoint books; V3's 240 (120 holdout) is underpowered per V2's own power analysis. If unique prompts <600, report actual `n_holdout`, per-book counts, and accept on Wilson CI bound (not point ≤ budget+.03). Record pool digest + book ids.
- **Q4 (`m28` vs `margin38`).** Defer to Gate Scientist/V2/Chair. From integration side either is fine **iff** one scorer implementation with golden vectors and the feature string carried in artifact/manifest/status; no integration objection to `m28`.
- **Q5 (freeze gate per call).** Support option (a) — freeze on prompt `last min(64,T)` and reuse for the whole call. Rationale: eval (`prompt_gate`) and deployment (`generate_text`/`ask`) must share one contract; per-step re-gating is the semantic gap V2 measured (.083 drift). **Condition:** because it changes 1× chat/cloze behaviour for prompts <64 tokens, rerun 1× gated cloze (recorded 0.3646 / used 73) into scratch and report the delta; no threshold change in that run. My V4-V9 (truncation symmetry + per-task `used`) is independent and can land in Batch A.
- **Q6 (8k exact canonical).** Confirmed **`cortex_v2/episodic_memory_8k_sleepraw.pt`**: 31,744 rows, dim 384, sdr_k 64, docs 4 (probe3). Not `episodic_memory_8k.pt` (v2, 31,872, pre-sleep base) and not `episodic_memory_8k_compressed_base.pt` (8,237, pre-sleep archive). Pair with `episodic_memory_8k_compressed.pt` (7,936 rows) + `memory_gate_8k_compressed.json` (.5303, episodes 7,936, lora_loaded true, `runs/rental_8k/sleep_lora.pt`). Assert 31,744 not 31,868 in T13.
- **Q7 (`/own ask`).** Agree: Batch B corrects help/README + explicit gist/exact/fallback labels + status; leave `/own ask` extractive until Chair approves routing. Do not silently route in the same batch as storage fixes.
- **Q8 (QA 10× text mode).** V3's call; I accept `stored_prefix_only` **if** per-doc text length/coverage is in the artifact and status, and full-text timing is measured first. Not a V4 veto either way.
- **Q9 (rollback / v4).** Agree: bump payload to `version: 4`, keep v2/v3 readable, document that HEAD's `int(ck.get("max_items"))` cannot read `max_items:null`. Add a regression test loading a v4 file with the `_v4_baseline` copy and asserting the documented failure.
- **Q10 (rounding).** Agree: `k = max(1, floor(frac*n + 0.5))`, exact tie-break `(surprise desc, global index asc)`, take exactly `k`, keep `k==n` for frac=1, record `budget_mode` and per-doc before/after. Note active stores stay frozen; this affects future prune builds and gate calibration only.
- **Q11 (protected set).** Use the non-`.py` entries of `_v4_baseline_manifest.json` (24 files: 9 stores incl. 8k pair + 2 gates of record, plus 15 result JSONs) and extend to all `cortex_v2/episodic_memory_*.pt`, `cortex_v2/memory_gate_*.json`, and any `*.manifest.json`/`*.exact.pt`/`*.span.pt` sidecar of those, plus `cortex_v2/episodic_memory_8k_compressed_base.pt`, `episodic_memory_16k_span50/64.pt`, `memory_gate_16k.json`. Session path: `cortex_v2/session/user_memory_16k.pt` (+ sidecars in the same dir). Add to `.gitignore`: `cortex_v2/session/` and `*.manifest.json` (or `cortex_v2/**/*.manifest.json`). `cortex_v2/user_memory_*.pt` at top level is acceptable but a dedicated dir is cleaner and keeps benchmark globs unambiguous.

---

## 2. Agreement / disagreement with V1, V2, V3 and the Plan A/B/C

### 2.1 V1 (storage)
- **Agree with all 8 V1 vetoes** and with V1's T01–T30 as the storage gate. My independent current-tree probes reproduce:
  - V1-01: `_respect_capacity` wipes saved 500,000 → `None` on default load; explicit request ignored on saved-`None` (probe A).
  - V1-02: empty SDR store save→load `RuntimeError` (probe B) — I missed this in my Round 1; add to my must-fix list.
  - V1-03: chat `/own read` + `/save` still target `OWN_MEM`; sidecars created; 1× cap rewritten 50k→500k (probes A/E/F).
  - V1-07: stale manifest (`manifest_status: stale`, warning) still pairs exact 31,870 from the old manifest (probe C).
  - V1-08: `WindowsPath` in docs → `TypeError` after primary `d_nonjson.pt` was already written; manifest absent (probe D).
  - V1-15/V1-16: still `version: 3`; resave manifest not byte-identical (`created` + docs blob).
- **Agree with V1's note that V1-06 is not a standalone Phase 0 veto.** Since builder Batch A item 3 includes exact per-doc budget, treat V1-T17/T18 as part of Batch A acceptance rather than deferring; if dropped from A, BUILD/docs must state gist frozen + gate calibration blocked.
- **Small disagreement on `_respect_capacity` formula wording:** V1's `finite request ⇒ max(saved or 0, len, req)` would turn a saved-`None` store into a finite one. I side with builder's Q1 nuance (saved `None` stays unbounded on loaded stores; session cap only on session copies) — record origin to make both auditable.
- **Not re-verified by me:** V1-10 `span_prune` `keys_shape=[rows, packed_width]`, V1-11 short/out-of-vocab cache, V1-20 `do_read` repair/finalize row count. I accept V1's evidence and will re-run V1's probes T16/T13/T29 in my pass.

### 2.2 V2 (gate/math)
- **Agree with V2-V1…V6** as Phase 1 / gate-artifact vetoes; nothing in Phase 0 ships a new gate, so they do not by themselves block the storage batch, but they block any Phase 1 threshold.
- **Independent confirmation of V2 §5.1 residual:** `prompt_gate` fixes the gate only (`gates_equal=true`); `continuation_logprob` still truncates the prompt per candidate (`verifier.py:112`): 250-token prompt → 1-token candidate uses 250 prompt tokens, 20-token uses 236; 1-token score shifts **+0.064** under a shared window. This agrees with V2-11/V3-05 and is the exact narrowed content of my V4-V9.
- **V2-07 (`m28`):** no integration objection; prefer `m28` for simplicity if Gate Scientist ratifies; golden vectors + single implementation are the integration requirement.
- **V2-02 / freeze-gate:** agree with (a) freeze per call, conditional on the 1× baseline rerun (see Q5). `generate_text` currently re-gates per step (`cortex_v2.py:697-700`) while `prompt_gate`/eval gate once; this production/eval gap should be closed in Phase 1 and documented in BUILD before any threshold claim.
- **V2 §5.6:** `span_prune_memory.sharp_generate` still compares `memory_gate_value(h) >= brain.gate_threshold` (`span_prune_memory.py:106`) and would raise `TypeError` if `gate_threshold` is None — unchanged; keep as a Phase 1.5 routing test.
- **V2-05/V2-06 exact semantics:** agree they are deferred per DECISIONS Phase 2; only the "no context-stable exact claim from aligned-only tests" statement is Phase 0 docs, which BUILD mostly satisfies (unresolved #3).

### 2.3 V3 (eval honesty)
- **Agree with all V3 vetoes V3-V1…V7.** They are claim-level: no 10× accuracy/gate/QA claim until the corrected split and provenance exist. BUILD.md unresolved #1 already retracts F4; that satisfies the letter of V3-V1 **only if** README/x10 JSONs are also labeled (currently README still presents 10× "unseen 44.4%" and 35.4% without caveat — my docs probe fails these).
- **Reconcile my QA baseline numbers with V3-V3:** my T4/T5 rerun on the current 1× store reproduces retrieval 30/30, qa_set 163/163, holdout 163/163, unseen 164/164, paraphrase 10/16 — so the *numbers* are current and reproducible; the *saved artifacts* lack store/sha provenance and are 100 %-saturated. I use them **only as a gross-breakage regression guard**, not as quality evidence and not for 10×; I accept V3's veto on citing them otherwise.
- **V3-V6 (eval path):** my V4-V9 covers the `used` and truncation half for Batch A; exact path in eval (`exact_thresh=2.0`, no override, base/LOBO outputs) stays a Phase 0c/B requirement. Agree no exact-benefit claims without the aligned positive control.
- **Conflict on negative-pool size:** V2 (n_holdout ≥300) vs V3 (4 books × 60 = 240). Resolved in favour of builder's 600 proposal with dedupe and CI acceptance (Q3). 

### 2.4 Builder Plan A/B/C
- **Agree with the three-batch split and ordering** (A storage/immutability/resume → B 0c eval honesty → C gate v2). No mixing of gate threshold changes into storage is correct.
- **One substantive conflict to resolve: BUILD.md unresolved #2 says the session store "remains Phase 1/2", but discussion §5 Batch A item 5 puts the session path in Batch A.** I side with the discussion plan: benchmark immutability (V4-V2 / V1-VETO-3) is a merge gate, so the session path, removal of `OWN_MAX_ITEMS` from the benchmark load, `/own read` save-target change and 8k `OWN_EXACT` must be **in Batch A**, not deferred. Otherwise Phase 0 cannot pass V4-V2 or V1-VETO-3.
- **Add to Batch A (currently missing or listed as "if capacity"):**
  1. V1-02 empty SDR `_unpack_bits` guard + V1-19 empty exact channel status (probe B).
  2. V1-07 stale-manifest companion suppression (probe C) and V1-08 pre-write JSON validation/coercion (probe D).
  3. V1-13 primary dim/vocab/row validation with loud error (probe A–C left silent behavior intact at `cortex_v2.py:259`).
  4. V4-12 shared prompt truncation + per-task `used` (GPU probe delta 0.064; ~15 lines in `verifier.py`/`compress_memory.py`).
  5. V4-05 legacy `/read` try/clean message + remove downward caps in `EpisodicChat`/`pretrained_brain`/`roam` (`chat.py:735,377,383`, etc.).
  6. V4-13 optimizer drop: recommend Batch A (cheap, measured 514 MB of a 1,550 MB peak). If you keep it Phase 3, state the measured peak and the deployment rule in BUILD.md.
  7. V4-06 `.gitignore` (`*.manifest.json`, `cortex_v2/session/`) and v4 bump — small, do it with the other storage changes.
- **Batch B is the right home** for HELP/README/status/docs provenance, QA regeneration, x10 caveats, `/own ask` wording, quote coverage labels, `span_prune` gate route, `x10_gate_results` labeling.
- **Batch C** is fine as scoped; `m28`/`margin38`, freeze-gate, loss-free quantile, all-40-doc calibration belong there, with V4-16's `calibrate_gate_for` `[:4]` fix as a Batch C item (or C-1).
- **Agree with the "keep as regression guards" list** (overflow raise, no silent FIFO, duplicate doc_id rejection, atomic single-file save, cache migration, dynamic span docs, exact save/reload, meta extras, read-only chat exit no-op). My probes confirm all except exact save/reload on an *empty* SDR store and cache resume end-to-end.

---

## 3. New edge cases, minimum must-fix set, and commands I will rerun

### 3.1 New edge cases / tests from the combined reports (not in my Round 1)
| # | Edge case | Source | Test |
|---|---|---|---|
| N1 | Empty SDR store (primary or exact) save→load | V1-02, probe B | `EpisodicMemory(512,'cpu',max_items=None,key_mode='sdr').save()` → `load()` → rows 0; empty SDR exact created/written/saved/reloaded |
| N2 | Non-JSON value (`Path`, numpy scalar) in `docs` → partial commit | V1-08, probe D | save raises before any channel file exists; no `.tmp`; manifest unchanged |
| N3 | Stale manifest still pairs old exact with new primary | V1-07, probe C | `exact_memory is None` + `manifest_status="stale"`, or load refuses |
| N4 | Saved `max_items=None` + finite request; chat cap rewriting 1× saved 50k→500k | V1-01, probe A | default→`500000`; saved None+request→None unless session cap; chat benchmark load ignores `OWN_MAX_ITEMS` |
| N5 | 8k exact row count is 31,744 (not 31,868) and gate pairing | probe3 | simulated 8k-only start prints 31,744 exact + `memory_gate_8k_compressed.json` |
| N6 | Verifier score window (1-token vs 20-token candidate) after `prompt_gate` | V2-11, GPU probe | `pid_len_used` equal, `c1_score_delta_from_window == 0` |
| N7 | `used` per task vs `rows[0]` | V2-11/V3-05, `compress_memory.py:153` | task with only candidate 2 gated counts used |
| N8 | `span_prune.sharp_generate` direct gate compare / `gate_threshold=None` TypeError | V2 §5.6 | route through `gate_use` or explicit guard |
| N9 | `span_prune` `keys_shape` after dynamic docs | V1-10 | `[rows, 512]`; I will re-run V1-T16 |
| N10 | Cache validation (short legacy 500, short `.npy` 500, id ≥ V) | V1-11 | V1-T13 on scratch |
| N11 | `do_read` orphan-row repair & finalize row counts | V1-20 | V1-T29/T30 on scratch copies |
| N12 | Manifest idempotence / docs blob size / `created` | V1-16, probe E | second save manifest identical or digest-stable; docs_count+digest preferred |
| N13 | Sidecar collision / `.exact.pt` naming / hardlink alias | V1-18 | V1-T26 |
| N14 | Legacy `/read` OverflowError escapes REPL | V4-05 | `/read` at 50k store prints clean message or grows |
| N15 | `EpisodicChat`/`pretrained_brain`/`roam` downward 50k caps | V4-17 | load >50k dense store keeps cap |
| N16 | Heaviest chat config on 4 GB: x10 comp + x10 raw exact + task cortex | V4-13, GPU2 | peak ≤ ~1,100 MB after optimizer drop; current 1,550 MB |
| N17 | `/own status` lacks rows/cap/channel_status/load_warnings/persist | V4-10 | status prints all per channel + warnings |
| N18 | 8k fallback when `OWN_CKPT` exists but store missing/corrupt; gate chosen independently of store | V4-07 | gate↔store pairing validated or warning |
| N19 | Stale store after `/own sleep` (LoRA sha vs manifest cortex) | V4-19 | status `store_stale=true`; save warns |
| N20 | `eval_on_cloze` base/LOBO/aligned positive control; provenance block | V3 | E05/E06/E07/E10 (V3 harness) |

### 3.2 Minimum must-fix set before I re-verify (Batch A merge gate)
Ordered; all are verified by independent commands, not builder reports:
1. **V1-01/V4-01** capacity precedence + origin (`_respect_capacity`, no cap on benchmark load) — probe A, V1-T01..T04.
2. **V1-02/V1-19** empty SDR round-trip + empty-exact status — probe B, V1-T05/T07.
3. **V1-03/V4-02/V4-05** session store + protected-path guard + remove downward caps + `/read` catch — T8/T9, V1-T23, probe F.
4. **V1-07/V1-08** manifest trust (no stale pairing) + JSON pre-validation/coercion before any write — probe C/D, V1-T25.
5. **V1-09** per-doc atomicity / `replace_doc` / `block` bounds — V1-T10/T11/T12 (V1-VETO-8).
6. **V1-04/V1-05/V1-13** loud dim/vocab/row validation + save refusal + stored `sdr_k` authority — T14/T15, V1-T19/T20/T22.
7. **V1-10/V1-11/V4-15** `keys_shape` + cache validation + resume repair/finalize rows — probe3, V1-T13/T16/T29.
8. **V4-07/V4-05b** 8k `OWN_EXACT=episodic_memory_8k_sleepraw.pt` (31,744) + gate pairing — T13.
9. **V4-06/V1-15** v4 bump + `.gitignore` manifest/session + meta tests — probe E/F, V1-T27.
10. **V4-10/V4-09** `/own status` rows/cap/channel_status/load_warnings/persist + dim-mismatch diagnostic — status smoke.
11. **V4-12/V2-11** shared truncation + per-task `used` — GPU probe (`pid_len_differs=false`, delta 0).
12. **V4-13** optimizer drop (recommended) — GPU2 peak ≤ ~1,100 MB, `ck_optimizer_mb=0`.
13. **V4-08/V4-18/V4-11** remove duplicate `find_quotes` (or real fallback), 40-doc quote test, HELP/README/status sync — docs check.
14. **V4-16** `calibrate_gate_for` all-doc resolver — Batch C-1, not blocking A.
15. **V4-04/V1-06** exact per-doc prune budget + accounting — include in A per your plan (V1-T17/T18); otherwise explicit "gist frozen, calibration blocked" note.

V3's V1–V7 stay as **claim-level vetoes**; Batch A must land the docs/BUILD labels (they are part of my V4-V8) and Batch B the corrected split/QA.

### 3.3 Exact commands I will rerun

```bash
cd C:/Users/User/OneDrive/Desktop/Experiment

# 0) syntax + unit suite (expect 30+ OK)
python3.13 -m py_compile live.py cortex_v2.py chat.py compress_memory.py \
  scale_memory_x10.py span_prune_memory.py verifier.py tests/test_phase0_safety.py
python3.13 -m unittest discover -s tests -p "test_phase0*.py" -v

# 1) current-tree logic probes (CPU, ~15 s total)
python3.13 council/runs/2026-12-22_root_x10/_v4_discussion_probe.py
python3.13 council/runs/2026-12-22_root_x10/_v4_discussion_probe3.py       # prune ties + 8k arm facts
python3.13 council/runs/2026-12-22_root_x10/_v4_docs_check.py              # docs/README provenance

# 2) GPU probes (each < 15 s; cap 3 min)
python3.13 council/runs/2026-12-22_root_x10/_v4_discussion_gpu.py          # gate/window symmetry
python3.13 council/runs/2026-12-22_root_x10/_v4_discussion_gpu2.py         # x10 dual + task footprint

# 3) artifact immutability (must print [] / no stray sidecars)
python3.13 council/runs/2026-12-22_root_x10/_v4_artifact_check.py

# 4) 1x lexical/hybrid regression into scratch only
python3.13 eval_retrieval_qa.py --out council/runs/2026-12-22_root_x10/_v4_scratch/disc/retrieval.json
python3.13 eval_qa_set.py --qa-set qa_set.json --out council/runs/2026-12-22_root_x10/_v4_scratch/disc/qa_all.json
python3.13 eval_qa_set.py --qa-set qa_set_holdout.json --out council/runs/2026-12-22_root_x10/_v4_scratch/disc/qa_hold.json
python3.13 eval_qa_set.py --qa-set qa_set_unseen.json --out council/runs/2026-12-22_root_x10/_v4_scratch/disc/qa_unseen.json
python3.13 eval_qa_set.py --qa-set paraphrase_qa.json --out council/runs/2026-12-22_root_x10/_v4_scratch/disc/para.json
python3.13 eval_qa_set.py --hybrid --out council/runs/2026-12-22_root_x10/_v4_scratch/disc/qa_hybrid.json

# 5) scratch-config /own smoke (after session store exists; never against active paths)
printf '/own status\n/own quote who wrote bleak house\n/own ask who wrote oliver twist\n/own read <scratch_txt> 200\n/own recall <cue>\n/own task 3+4=\n/own gen the\n/own mode\n/save\n/exit\n' \
  | python3.13 chat.py --broca-epochs 1
# pre/post: sha256sum of §8 artifacts + `git status --short` (no *.manifest.json / *.exact.pt in cortex_v2/)

# 6) 8k-only simulation + resume scratch (V4 T13 / V1 T13/T29) — new scratch scripts to be written by me
# 7) optional: migrate_cortex.py tiny-4k into scratch out-dir; benchmark.py --books 5 clean-message check
```

**Expected after fix (acceptance):** probe A `x10_default_max_items=500000`, `1x_default_max_items=50000`, `1x_with_chat=50000` (cap ignored on benchmark load) or session copy only; probe B `ok rows=0`; probe C `exact_loaded_rows=None`, `manifest_status=stale`; probe D no `d_nonjson.pt`; probe E manifest idempotent/stable and session-dir sidecars; probe F `.gitignore` covers manifest; GPU `gates_equal=true`, `pid_len_differs=false`, `c1_score_delta_from_window=0`; GPU2 peak ≤ ~1,100 MB and `ck_optimizer_mb=0`; probe3 prune 80,432±0 with exact accounting; `_v4_artifact_check.py` `[]` and no stray sidecars; docs 15/15; QA/retrieval outcomes identical to baseline (30/30, 163/163, 163/163, 164/164, 10/16, hybrid 163/163).

---

## 4. Corrections to my earlier report (`verify_v4_integration.md`, HEAD 5b90a86)

1. **V4-12/V4-V9 scope.** My probe C showed a gate flip (alpha 0.0 vs 0.2) at threshold .2765. BUILD's `prompt_gate` removes that: on the real 1× store / 250-token prompt the gate is identical across candidates (0.6721). The remaining defect is **candidate-dependent scoring truncation** (`verifier.py:112`: prompt 250 vs 236 tokens; Δscore +0.064) plus `used = rows[0]`. V4-V9 is narrowed accordingly; the old "alpha flips" wording no longer applies to the current tree.
2. **V4-01 symptom changed.** "First `/own read` collapses x10 to 50,000" is no longer true **when chat passes `OWN_MAX_ITEMS=500_000`**; what is true now is that the *default* `OwnBrain(memory_path=…)` wipes saved `max_items=500000 → None` (`_respect_capacity`), that chat's 500k raises the 1× saved cap 50,000→500,000 on save, and that prune tie inflation remains. I should have flagged the cap-origin/rewrite interaction in Round 1 (it is a consequence of V1-01 + chat's explicit cap).
3. **V4-03 reduced.** Exact persistence does work for non-empty SDR stores via manifest + sha (scratch reload 31,875). The remaining exact-channel blockers are empty SDR stores (V1-02), 8k fallback, status invisibility, and `recall_text` ignoring exact — not "exact is never saved".
4. **V4-04 reduced to tie inflation.** Capacity inheritance is fixed (`prune_by_surprise` keeps 500,000, returns a new object). I should not call V4-04 a Phase-0 capacity veto anymore; it becomes a budget/accounting precondition (V1-06) for Phase 1 calibration.
5. **Missing from my Round 1:** V1-02 empty SDR round-trip (probe B), V1-07 stale-manifest pairing (probe C), V1-08 non-JSON partial commit (probe D), V1-09 per-doc atomicity, V1-10 `keys_shape` regression, and the 1× cap rewrite via `OWN_MAX_ITEMS` (probe A). I adopt them via V1 and re-verified A, B, C, D myself.
6. **OOM framing.** My Round 1 said "not an OOM today"; new GPU2 measurement on the **heaviest** intended chat config (x10 comp + x10 raw exact + task cortex) is 1,550.2 MB peak / 1,614 MB reserved of 4,095.5 MB — still fits, ~2.4 GB headroom, so V4-13 remains a P2 footprint/quality item, not a veto. I add the measurement and the deployment rule if optimizer release is deferred.
7. **QA baselines framing.** My §4.3 listed lexical QA numbers as "must stay green". Per V3-V3 they are a **gross-regression guard only** (saturated, no saved provenance, not 10× evidence); my rerun shows the numbers still reproduce on the current 1× store, which is the only claim I make for them.
8. **Docs check is now executable.** Round 1 cited T18 as a script to write; `_v4_docs_check.py` now exists and currently reports **3/15 pass / 12 fail** (list in §0 V4-V8); it will be part of the re-verification gate.
9. **No change** to my V4-V1/V2/V4/V5/V6/V7/V8 veto substance; V4-V3 and V4-V9 are narrowed as above, V4-V4 gains the explicit v3→v4 rollback + `max_items:null` loader failure evidence (probe A/E).

*End of V4 discussion. Resume after Batch A: run §3.3, map every item in §3.2 to pass/fail with raw outputs, confirm zero vetoes or list remaining, then score.*
