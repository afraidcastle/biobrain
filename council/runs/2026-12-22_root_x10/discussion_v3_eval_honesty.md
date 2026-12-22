# Council Discussion Round 2 — V3 (Eval Honesty & Statistics)

**Role:** Adversarial Verifier V3 (Eval Honesty & Statistics)
**Read:** `discussion_builder_1.md`, `BUILD.md`, `verify_v1_storage.md`, `verify_v2_gate_memory.md`,
`verify_v3_eval_honesty.md` (self), `verify_v4_integration.md`, `DECISIONS.md`, `BRIEF.md`.
**Source edits:** none. Read-only inspection + current-tree checks only (working tree unchanged
since BUILD.md: 7 modified files + `tests/test_phase0_safety.py`, `BUILD.md` untracked).

---

## 0. Bottom line

1. **I accept the builder's classifications of F-V3-01..10 as stated** (all CONFIRMED; F-V3-03/
   F-V3-05 PARTIAL for the two pieces that did land: `chat.get_quote_index` prefers brain docs;
   `verifier.prompt_gate` is shared across candidates). There are no factual disputes with my
   measurements, and the builder's `BUILD.md` is honest that F4 / 0c is unresolved.
2. **All seven V3 vetoes remain open after `BUILD.md`.** `BUILD.md §Known unresolved #1`
   explicitly says the corrected 10× held-out split is not built, no corrected 10× test set
   exists, and 10× labels remain leaky. `DECISIONS.md` Phase 0c *requires* that split, the
   verifier fix and QA/QuoteIndex/provenance fixes; therefore **Phase 0 is incomplete from the
   V3 perspective** even if V1/V4's storage items were fixed. Do not merge as "Phase 0 complete".
3. Nothing in the in-flight edits changes my earlier eval numbers. I re-confirmed that
   `verifier.prompt_gate` is a no-op for the legacy 96 cloze tasks (all prompts 6–53 tokens;
   0/96 exceed 256 with any candidate), so legacy base/gated/LOBO numbers stand as evidence
   against the old split — they are not corrected-eval numbers.
4. The builder's Batch A → B → C sequencing is right, with three changes I require:
   - **Batch B must be the full 0c deliverable, not "at least smoke"** (builder plan §5 Batch B
     item 6). A smoke run of aligned/mem/unseen does not lift V3-V1/V3-V4; the full task file
     and full-mode runs (each mode <3 min) are the acceptance evidence.
   - **Batch B must include the remaining verifier symmetry fix** (`max(len(cid))` shared
     truncation, task-level `used`/`changed`, base/LOBO outputs) — it is a no-op on legacy but
     is required for any corrected eval and synthetic test.
   - **E05 aligned positive control needs the exact path the deployment uses.** Chat uses
     `exact_thresh=0.97` + one-hot override; eval uses `2.0` (no override). Builder schedules
     unified `exact_thresh` semantics (V2-06) in Batch C, after B. That makes E05 ambiguous.
     Either land the minimal unified exact policy in Batch B, or run E05 in two explicit modes
     (`exact_off`, `exact_on`) and accept only the mode that matches the deployment path — no
     memory-benefit claim until that mode passes. Decide before Batch B starts.

---

## 1. Responses to the builder's classifications / questions on V3

### 1.1 V3 finding status vs BUILD.md

| V3 item | Builder class | My confirmation after reading BUILD.md |
|---|---|---|
| F-V3-01 10× leakage / 96-task set | CONFIRMED | Agree. Nothing in BUILD changes tasks/stores. 96/96 in-store, 36/36 "unseen" in-store, 6 LoRA-book items; legacy label must stay "obsolete/contaminated". |
| F-V3-02 gate calibration/.5607 | CONFIRMED | Agree. BUILD ships no new gate and leaves active gate untouched — correct. `.5607` remains invalid as a 10× gate; `x10_gate_results.json` is ad hoc. |
| F-V3-03 QA/QuoteIndex | PARTIAL/CONFIRMED | Agree: `chat.get_quote_index` + invalidation landed (BUILD item 12); eval/QA scripts and `build_qa_set` remain 1×-hardcoded; QA results stale/saturated/no provenance. |
| F-V3-04 statistical claims | CONFIRMED | Agree; no change. |
| F-V3-05 eval vs deploy path | CONFIRMED (partial) | Agree: `prompt_gate` landed; candidate-dependent **scoring** truncation, `exact_thresh=2.0` vs `.97`, `used=rows[0]`, no base/LOBO remain. |
| F-V3-06 store composition | CONFIRMED | Agree; fix is docs/results + frozen split file; 24 train / 16 stream / 0 val, 2 LoRA books. |
| F-V3-07 provenance/staleness | CONFIRMED | Agree. One correction on my side: use V2's **content digest**, not file sha (see §4). |
| F-V3-08 metric definitions | CONFIRMED | Agree. |
| F-V3-09 gate length/tie/loud errors | CONFIRMED | Agree; folded into V2 protocol + strict truth table. |
| F-V3-10 QA unseen pool gone | CONFIRMED | Agree; QA 10× negatives must come from the 9 eval val books. |

### 1.2 10× leakage — answer

Confirmed and unchanged: the corrected split is the only path. Additional conditions on the
builder's plan:

- Do not delete `think_tasks_v1.jsonl` items (they are part of history), but **no `BUILD.md`,
  README, commit message, help text or council summary may present 96-task cloze / "unseen"
  numbers as 10× quality evidence**. Builder's `BUILD.md` is compliant; `README.md:180-188`
  still needs the caveat (V4-08/V4-16) — this is still open.
- `qa_set_unseen.json` must not be used for any 10× call (all 4 books are 10× docs); keep it as
  a legacy 1×-adjacent artifact only.
- In the corrected task file, store each item's source book + doc id and assert
  `unseen arm ∩ store docs = ∅` in code (not just a comment). Also assert the reverse for the
  memory arm (`mem arm ⊆ store docs`) and `mem prompt inside stored prefix` (280/280).
- Label the LoRA books in the task JSON (`group: lora_trained`), and never pool them into the
  clean arms. Base on those 6 legacy items was 4/6 vs 27/90 elsewhere, so they raise base
  accuracy; including them in a clean arm biases against memory.

### 1.3 Corrected split sizes — answer

Builder's planned counts are right in structure; recommended hardening:

| Group | Books | Tasks/book | Tasks | Notes / new conditions |
|---|---|---:|---:|---|
| `stream_clean` memory | 14 stream store books (all 16 stream minus `1661,2147`) | 20 | 280 | Prompts + targets must lie inside the stored 7,968-token prefix. **Yield risk:** stored prefixes decode to 22,850–31,904 chars, and `tasks_v1` yielded 15/book from 30k chars. To reach 20/book for Beowulf (22.8k), `78047` (24.2k), `78053` (26.1k), allow up to 2–3 cloze targets per qualifying sentence with distinct prompt strings; builder must **fail loudly** if any book yields <20 rather than silently shortening the file. |
| `unseen` val | 9 val eval books (`36,1259,78103,78120,223,393,10007,23,78118`) | 20 | 180 | Cleaned text from `data/gutenberg_raw`; use a deterministic 30k-char window; match prompt-length distribution to the memory arm (report min/median/max + quantiles; V2-02 shows the gate score is length-dependent). |
| aligned positive control | 6 `stream_clean` books | 8 | 48 | Start token index ≡ 0 mod 256; prompt = decoded tokens `[start : start+L]`, target = next stored token; 3 distractors from the same book frequency/length-matched; **run `exact_off` and `exact_on` (deployment path)**. |
| LoRA-flag | `1661,2147` | 20 | 40 | Report only. |
| train-flag | 6 train docs (`730,158,345,110,98,1342`) | 10 | 60 | Report only; never "memory adds knowledge". |
| 10× QA | all 40 store docs | ≥6 positives/doc | ≥240 positives | Negatives ≥60 from the 9 eval val books only; split by book 24 dev / 16 test. |

Also required in `build_eval_x10.py`:

- Seed-pinned (e.g. 20261223/20261224) and writes `eval_x10_tasks.jsonl` + sha256.
- No item whose prompt string or answer span appears in `think_tasks_v1.jsonl` (dedupe by
  normalized prompt/answer-span hash); assert 0 legacy overlap.
- For `stream_clean`, assert every prompt **and** target token index `< 7968`; record
  `prompt_token_len`, `start_tok`, `target_tok`.
- Options are shuffled with a recorded per-task seed; 4 options; answer letter balanced across
  tasks/books (roughly 25% each) so a letter prior cannot inflate base.
- Split file `configs/x10_eval_splits.json` frozen as in my §4.1, with **content digest** for
  the store (not file sha — see §4). Include `gate_cal_neg_books` 4 / `unseen_eval_books` 9
  disjointness assertion; include the LoRA/train flags.
- **Task-file changes after first scoring are a new eval**, not a quiet regeneration; the sha
  in the result must match.

### 1.4 Calibration sample-size conflict with V2 (4×60 vs ≥300) — answer: V2 governs; I withdraw 4×60

My §4.4 numbers (`4 gate_cal_neg_books × 60 = 240, 120 holdout`) were an illustrative first
cut, not a power calculation. V2's V2-03/V2-G05 power analysis is correct: at n_holdout=120–150
the FPR CI is ~±.08–.09; a point rule at that n has 17% false-fail / 33% false-pass for a 5pp
over-budget threshold. **I accept V2's requirement: n_calib ≥ 300 and n_holdout ≥ 300.**

**Ratified calibration design (negative pool):**

- 4 calibration val books `{3253, 45, 61262, 708}` × **150 unique prompts/book = 600**, split
  **300 calib / 300 holdout** by normalized-prompt hash, stratified **75/75 per book**.
- Prompts: sentence prefixes from the **full cleaned text** of each book (not `val.txt[:400k]`,
  not a 30k slice); normalized-whitespace dedupe; deterministic seeds. All four books are
  ≥273k chars (`3253` 3.1M, `45` 560k, `61262` 296k, `708` 273k), so 150 unique prefixes/book
  is feasible; if a book cannot supply 150, record the achieved n and do **not** shrink the
  others or silently substitute books — report the reduced n and apply the CI criterion.
- Reject/replace prompts with low content overlap or duplicates; record `n`, per-book counts,
  prompt-length histogram (matched to the target prompt distribution, see below), pool digest,
  seeds, and the split hash in the gate artifact.
- **Threshold from calib only; holdout untouched.** Threshold rule per V2-01 (negative quantile,
  tie-safe, full precision, `comparison`, `budget`, `m`, tie count). Acceptance per V2-G05:
  one-sided/binomial or 95% CI upper bound; no point-only rule.
- **The 9 `unseen_eval_books` must not be used to choose the threshold.** They are the
  independent transfer check: report FPR there (prompt pool from those 9 books, ≥60
  prefixes/book) after the threshold is frozen; do not tune on it. My earlier audit probe used
  all 13 val books for an FPR estimate — that is audit evidence, not the production calibration
  design.

**Positive pool (correction to my earlier 50/50 plan):** because the threshold is chosen from
negatives only, positive prompts are not used to set it. Use **20 unique prompts per store doc
× 40 = 800**, all of them for TPR / per-book floor reporting; no positive holdout is needed if
the feature is pre-registered (feature choice must be made from prior probes — V2/R2/mine — or
on a separate dev pool before these 800 are scored). If the builder wants a feature face-off
(m28 vs margin38) on this pool, split positives 50/50 per doc (400 dev / 400 eval) and report
the eval half only. This gives 20 prompts/book for the per-book floor (V2-G10), fixing the
"8 prompts/book granularity .125" critique without doubling the run. Cost: 800 positives +
600 negatives ≈ 1,400 prompts; my probe did 476 prompts in ~21s → ~60–90s GPU, fits <3 min.

**Prompt-length matching (V2-02 + V3):** gate score depends on window length (m38 rises 2.1×
L=4→64 on stored content). Builder's freeze-per-call on `last min(64,T)` prompt hidden states
is the right deployment contract, but then calibration pools must reflect the prompt lengths
actually used. Requirement: report prompt-length quantiles for pos, neg-calib, neg-holdout,
and the 180 unseen cloze prompts; ensure the neg pool is length-matched (same generator:
sentence prefixes, similar length distribution) and report TPR/FPR per length bin
(`<8, 8–16, 16–32, 32–64, 64+`). If the builder calibrates on ≥64-token prompts only while the
deployment cloze prompts have median 15 tokens, that is a new transfer gap — evaluate at the
deployment length distribution and report both. My recommended primary is "same
sentence-prefix generator for pos/neg, length-matched to eval prompts, plus per-bin table".

### 1.5 Per-candidate gate / verifier — answer

Agree with builder (V3-05, V2-11, V4-12): `prompt_gate` is correct and landed; remaining work
must be in Batch B:

1. **Scoring truncation symmetry:** `continuation_logprob` still truncates `pid` by
   `max_ctx - len(cid)` (`verifier.py:112-113` current tree), so unequal-length candidates see
   different prompt prefixes. Compute the shared prefix **once per task** using
   `max(len(cid))` (or pass explicit `prompt_ids`), then call `continuation_logprob` for each
   candidate with that same prefix. Add synthetic test: prompt lengths 250/254/256 with
   candidate lengths 1/4/20 → identical prompt ids, identical gate/`alpha_eff`, finite scores;
   plus a tokenization edge where a candidate re-encodes differently at the boundary (use
   pre-tokenized cid).
2. **Task-level metrics:** in `eval_on_cloze`/`eval_x10`, `used = any(cand alpha_eff > 0)`
   (identical for all candidates when the shared gate is used, but compute per task), plus
   `changed = argmax != base argmax`, gate value, and base score/prediction. Remove
   `used = rows[0]` as the only gate statistic; report the distribution of gate values too.
3. **Path parity:** one `gate_use()` + one exact policy across `generate_text`, `ask`,
   `effective_alpha`, `verifier`, `eval_x10`. At minimum in Batch B, results record
   `path_id`, `exact_policy`, `exact_thresh_effective`, `gate_window`; if full unification is
   deferred to C, E05 must still report both `exact_off` and `exact_on`.
4. **Synthetic long-prompt test is mandatory** because no legacy cloze prompt triggers the bug
   (prompts 6–53 tokens; V2 and my probe both confirm). The legacy 1×/10× numbers must stay
   exactly unchanged after the fix (base 31/96; 1× gated 35/96, used 73; 10× gated 34/96, used 95),
   which is itself a regression assertion.

### 1.6 Baseline / mode requirements — answer

Required modes on the **same** task file, same cortex/LoRA, same scoring path:

| Mode | Definition | Purpose |
|---|---|---|
| `base` | alpha=0 / no memory contribution (still same model path + prompts) | no-memory baseline; must be computed, not inferred |
| `ungated` | alpha=0.2 always-on | ceiling/cost of no gating; always-on memory baseline |
| `gated` | chosen threshold (legacy or v2 artifact, explicit) | deployment metric |
| `lobo` | gated with the task's own book rows removed from the store | causal own-book control |
| `1x_gated` | 1× store + its own gate artifact on the same tasks | scale comparison / no-regression guard on shared books |
| `exact_off` / `exact_on` | aligned control only (deployment exact path vs disabled) | E05 positive control of readout |

- Report **macro per-book accuracy (primary)** and micro (secondary); per-book table with
  `(k,n)`; Wilson CI per proportion; book-cluster bootstrap CI for macro differences (10k
  resamples, fixed seed); exact two-sided McNemar for paired task flips; Fisher only for
  book-level 2×2.
- Every comparative claim must state delta, CI, p, and MDE for the n used. No "same"/"no
  regression" wording below the equivalence margin; at n=280 paired MDE (φ=.2) ≈ 7.5pp, so
  "same" can only mean "CI excludes harm larger than X" with X stated.
- `base` in the corrected harness must be the same path with `alpha_eff=0` (not a different
  evaluator); verify base matches my independent probe within 1 task on the legacy set if you
  keep a legacy check.
- Do not report `used` alone as evidence of memory benefit; pair it with `changed` and accuracy
  delta. Legacy evidence: 10× gated `used=95` but `changed=3`; 1× gated `used=73`, `changed=6`.

### 1.7 Acceptance thresholds — answer (with revisions)

Feature-agnostic criteria; only the threshold value is feature-specific. If `m28` is chosen
instead of `margin38`, `.0703` is **not** the threshold; the builder must estimate the operating
point on the pre-registered pool and I re-express the gate row against that value.

**Gate (10×, N=160,864; pre-registered feature; b=0.25; n_calib=300 / n_holdout=300):**

| Criterion | Requirement |
|---|---|
| Holdout FPR | one-sided 95% upper bound **≤ 0.30** (b + .05, V2-G05) **and** point ≤ 0.28; n=300; report CP/Wilson and 2nd holdout seed |
| Independent FPR on the 9 eval val books | point ≤ 0.30, no tuning on these books (prompt pool ≥60/book) |
| Holdout macro TPR | ≥ 0.65 (Wilson lower ≥ 0.58) on 800 pos (20/doc) |
| Per-store-book TPR floor | ≥ 0.10 hard (≥2/20 target 0.20) on 20 pos/doc; report per-book Wilson; no book at 0 |
| AUC (same pool) | ≥ 0.72 for the chosen feature (my probe: m38 .776, s1 .644; V2 pool m38 .768, s1 .625 — pool-specific) |
| Tie/degenerate | tie-safe rule per V2-01; `tie_count_at_threshold`, `degenerate`, full-precision threshold, actual grid (`sdr_k=64` → 1/64 steps, `.5607` ≡ ≥36/64=.5625) |
| Provenance | content digest (`store_content_sha256`), feature, window policy, max_tokens, N, dim, V, key_mode, sdr_k, seeds, pool digests, per-book table, code rev; schema v2 |
| Deprecated | s1 top-1 at `.5607`: store TPR .947, val FPR .833 [.767,.884] on my 13-book pool — fail; s1 at b=.25 TPR .344 — fail; no s1 gate accepted |

**Cloze (corrected tasks; macro per-book; paired vs base):**

| Arm | n tasks | Requirement |
|---|---:|---|
| Aligned positive control | 48 | deployment-path gated macro ≥ 0.80 and ≥ base+0.40; gate fire ≥ 0.95. Base expected ~0.25–0.35. Fail ⇒ no readout/memory-benefit claim. Report exact_off and exact_on. |
| Clean stream memory | 280 (14×20) | gated−base macro ≥ **+8.0pp** (primary; paired McNemar p<.05; bootstrap lower CI >0); own-book specificity: `lobo−base` within ±3pp point and `gated−lobo` ≥ +5pp point (CI reported; guard, not separately powered) |
| Unseen val | 180 (9×20) | gate fire ≤ **0.30** overall and ≤ 0.50 per book; gated macro ≥ base − 3pp point; 95% CI lower > −12pp; gated ≥ ungated − 1pp; report ungated |
| Original 4 store books | 80 (4×20) | 10× gated ≥ 1× gated − 2pp point on shared tasks (guard; report CI); base reported |
| LoRA / train flags | 40 / 60 | report only |

Current 96-task evidence against B: gated−base +3.1pp (p=.25), gated−LOBO +2.1pp (2 items),
original-4 0/60, base 31/96. So the bar is "must demonstrate real new effect", not "match old
numbers".

**QA 10× / 1× regression:** see §1.8 and my earlier §4.5 C; unchanged except for uniform
coverage mode and doc_id matching (builder Q8).

### 1.8 QA hardcoding / QuoteIndex — answer (incl. builder Q8)

Agree with the builder's Batch B plan. Specific answers:

- **Q8 (`stored_prefix_only` for 24 train docs):** do **not** mix full text for 16 docs and
  8k/30k-prefix for 24 docs in one index; the BM25 stats and positives are then not comparable
  and 24/40 docs are handicapped. Acceptable configurations:
  1. **Uniform full text for all 40 docs** (cleaned `data/gutenberg_raw` for the 24 train docs;
     stream files or raw for the 16 stream docs). Measure build time/RAM; my estimate ~150s CPU
     / ~1–1.5 GB for ~32M chars — acceptable if it stays under your CPU budget; it is a
     one-time build, not a GPU job.
  2. **Uniform stored-prefix mode for all 40 docs** (decoded first 7,968 tokens, ~23–32k chars),
     labeled `coverage=stored_prefix_7968_tokens`, with `per_doc_chars` recorded; positives
     generated from that same text; state that QA then measures stored-content retrieval, not
     full-book retrieval.
  Either is fine if pre-registered; mixed per-doc modes are not. Do not silently pass
  `QuoteIndex.from_store(x10)` without fixing `_load_doc_text` for the 24 docs (it falls back
  to 8,000-char `info["text"]` for all 40; probe confirms 8000/8000).
- **Positives/negatives:** positives ≥6/doc (entity, cloze, title/metadata) over all 40 docs;
  author metadata only where labels are verified (extend `AUTHORS` for the 40 or omit
  author_metadata for unlabeled docs and say so); negatives ≥60 from the **9 eval val books
  only**; absent-term negatives from the val vocab; assert `neg_source_ids ∩ store_ids = ∅`
  and `pos doc_ids ⊆ store_ids`. Split by book 24 dev / 16 test; report test only; do not tune
  `min_coverage`/`min_score` on test.
- **doc_id not title substring:** change `eval_qa_set.py` `doc_ok` to match `it["doc_id"]`
  against the result's `doc_id` (fallback title only for legacy sets, logged). Fix the
  `unseen_stream` doc-id collision in hybrid mode before any hybrid use.
- **Metrics:** report positives/negatives separately and per-type; headline is not
  `overall_acc` over 123 pos + 40 easy negatives. `kw_ok` for entity/author_topic is
  tautological; keep it as a diagnostic only.
- **1× regression must stay exact:** lexical 163/163, unseen 164/164, retrieval_qa_eval 30/30,
  hybrid 163/163 (scores can differ from lexical; pass/top must match), paraphrase 10/16 if
  included in baseline; rerun **after** any eval/QA code change and with provenance in the
  output. Builder's BUILD.md #3 shows 163/163 both modes with score_maxdiff 0.0 — good, keep as
  guard; but no provenance block in those results yet (that is fine only for 1× regression
  rebuild in Batch B; the saved `qa_set_results.json` remains stale until regenerated).
- **QuoteIndex x10 / chat:** keep my scope: for eval, quotes must work for a train doc ≥16 (e.g.
  "Oliver Twist") once coverage is fixed (V4-V6/V4-08). `/own ask` routing is Chair/V4; V3 has
  no objection to leaving it extractive with corrected docs.

### 1.9 Result provenance — answer (incl. correction: content digest)

Agree with F-V3-07 classification. One material correction forced by V2-04 (I accept it):
**do not key gate/eval provenance to the store's file sha256.** A harmless load→save changes
file bytes (V2 measured `a02c49…` → `8e14b2…`) while `keys||vals||doc_ids` content is identical;
with BUILD's manifest sidecars and chat saves, a file-sha provenance would go stale or falsely
flag integrity. Use V2's shared:

```
store_content_sha256 = sha256(header{version?,dim,key_mode,sdr_k,n_rows,n_docs}
                              || packed_keys_bytes || vals_bytes || doc_ids_bytes)
```

computed after load/normalization; record `file_sha256` only as an auxiliary field. Gate
artifact, manifest channel info, verifier and eval results must all use the same function.

**Required provenance block in every gate/eval/QA result (new artifacts):**

```
provenance: {
  schema, code_git_rev (or dirty+hash), command, timestamp,
  store: {path, content_sha256, file_bytes, rows, dim, n_docs, key_mode, sdr_k},
  gate: {path, file_sha256, schema, feature, threshold, comparison, budget, window_policy},
  tasks: {path, sha256, counts, seeds, in_prefix, prompt_len_quantiles},
  splits: {path, sha256},
  cortex: {checkpoint, ckpt_sha256, lora_path, lora_sha256, lora_loaded, tokenizer_sha256},
  pools: {pos_digest, neg_calib_digest, neg_holdout_digest, n_pos, n_neg_calib, n_neg_holdout},
  metrics: {primary, modes, per_book, cis},
  status: "current" | "stale" | "legacy-adhoc"
}
```

Marker rules: `memory_x10_results.json` (`gate_scale_tests`, `scale_findings`) and
`x10_gate_results.json` get `status: legacy-adhoc` (or are removed from docs as evidence);
stale 1× gate (`bytes 1,135,555` vs active store `1,135,491`) must fail a `require_artifacts`
check until regenerated. **Benchmark allowlist (V1 Q11):** add eval/QA artifacts to V1's 12-file
list + `memory_gate_*.json`: `qa_set.json`, `qa_set_holdout.json`, `qa_set_unseen.json`,
`qa_set*_results.json`, `paraphrase_qa.json`, `paraphrase_qa_results.json`,
`retrieval_qa_eval.json`, `think_tasks_v1.jsonl`, `memory_x10_results.json`,
`x10_gate_results.json`, `_v4_baseline_manifest.json`, `configs/memory_x10_books.json`, and
(after creation) `configs/x10_eval_splits.json` + `eval_x10_tasks.jsonl`. `user_memory_*.pt` in
`cortex_v2/` + `.gitignore` is fine for session paths; no sidecars beside benchmark files.

---

## 2. Agreement / disagreement with V1, V2, V4 and the builder's Plan A/B/C

### V1 (storage) — agree; one scope addition
- All eight V1 vetoes and the in-flight reading are consistent with my eval needs: if a store
  or gate can be silently rewritten/re-saved, every eval/provenance number is untrustworthy.
  I support V1-VETO-1..8 without reservation.
- **Addition to V1's allowlist/Q11:** eval and QA artifacts (above) must be immutable-protected
  too. Also: `prune_by_surprise` tie inflation (160,864 vs 159,360) means any rebuild of the 10×
  gist changes N and invalidates the gate artifact; the active gist must stay frozen for Phase
  0/1 (DECISIONS already says so). V1-06 is a prerequisite to any rebuild, not to today's
  frozen eval.
- V1-T16 `keys_shape=[rows,dim]`/span; V1-T17 exact budget; V1-T13 cache validation — these
  matter to gate calibration sourcing (books 16–39 read via token cache; V2-09). Agree.

### V2 (gate/recall/math) — agree on all blockers; reconcile the open points
1. **Feature (V2-07):** V3 has no field-specific objection to `m28`. V2's evidence (m28−m38 =
   −.002 [−.005,+.001], AUC .766 vs .768) is plausible and m28 avoids the rank-2 exclusion and
   N=8 discontinuity. Conditions: feature is pre-registered **before** scoring the pre-registered
   positive/negative pool (or chosen on a dev half), golden vectors per V2-07, and **all V3
   gate numbers are re-derived for the chosen feature** — `.0703` is a `margin38` artifact; it
   must not be copied into an m28 artifact. Gate Scientist/Chair should ratify; I will accept
   either with evidence.
2. **Sample size (V2-03 vs my §4.4):** V2 governs — 600 unique negatives (150/book × 4 val
   calib books), 300 calib / 300 holdout; my 240 total is withdrawn (see §1.4/§4).
3. **Window / length (V2-02/G03):** I agree the window must be canonical (`last min(64,T)` of
   the prompt hidden states, frozen per call; `prompt_gate` matches). I would not require
   calibration prompts to be 64 tokens long if deployment prompts are 15 tokens; instead
   length-match the pos/neg pools to the deployment prompt distribution (same sentence-prefix
   generator) and report per-bin TPR/FPR, with `window_positions:64` fixed. If builder wants
   the ≥64-token calibration contract, it must also report the <16-token bin (the actual eval
   length) and acceptance must hold there — otherwise it is a new transfer gap. This is a
   nuance, not a conflict; V2's G03 per-bin table is the right instrument.
4. **AUC/threshold differences:** three probe pools give s1 AUC .625 (V2 400k val pool) / .644
   (my 13-book pool) / .653 (R2 30k slice); m38 .768 / .776 / .812; m38 b=.25 threshold .0642
   (Lincoln-only) / .0703 (13-book). Nothing is wrong with any probe; absolute numbers are
   pool-specific at n=150–300, and this is exactly why the builder must pre-register the pool
   and record digests. The ordering m38 > z > s1 reproduces in all pools; the spike in sampled
   negatives changes thresholds ~9%. I accept V2's conclusion that no R2 table number should
   be quoted as acceptance baseline.
5. **`store_sha256` = content digest (V2-04):** accept and adopt (see §1.9/§4).
6. **Eval gate selection (V2-V6):** agree; V2's "current 96-task set does not exercise
   per-candidate truncation" matches my probe and BUILD.md #4; synthetic test is separate from
   corrected split. Good.

### V4 (integration/UX/runtime) — agree; one coordination answer
- Agree with V4-08 (quote index 4 docs → active 40; 24 train docs only 8k text — my probe
  confirms 8,000 chars for all 40 docs), V4-12 (eval gate window; same as V2-11/V3-05), V4-16
  (calibration 4/40 books), V4-18/V4-08 docs claims (README 10× "unseen 44.4%" is in-store),
  V4-V9 (eval integrity: 1× cloze .3646/used 73 and QA baselines must stay unchanged).
- V4 open Q(c) (who owns the verifier window fix): **Batch B owns the code** (truncation
  symmetry + task-level `used`/`changed` + base/LOBO outputs); **V3/V2 own the statistical
  acceptance** (my E05–E07, V2-G03..G13). It is a no-op on legacy 96 tasks; verify by
  regression that legacy numbers don't change, and validate the fix only with the synthetic
  long-prompt test. Agree with V4 that budget sweeps on the old 96 items are inadmissible.
- V4-Q about `/own ask`/8k/rollback are not V3's call; no objection from me.
- V4's probe P3/exact channel and V2-05/V2-06 mean the aligned positive control may not pass
  until exact semantics are fixed; that is why E05's path must be explicit (§0 item 4).

### Builder's Plan A / B / C — agree with order, four conditions
- **A → B → C order is correct; no gate threshold in A.** Agree. Add eval/QA JSONs to A's
  immutability allowlist; content digest helper can land in A (V2 suggests) so B/C share it.
- **B must be complete 0c**: add split file, `build_eval_x10.py`, `eval_x10.py`, full-mode
  runs at designed n (not "at least smoke"), verifier truncation/used/changed/LOBO, QA
  generalization + 10× QA build (or explicit deferral with QA veto acknowledged), provenance
  block + stale detector, docs labels/retractions. My vetoes lift only when E01–E16 pass on
  generated artifacts; smoke runs leave them open.
- **B/C dependency on exact policy:** move minimal unified `exact_thresh` + `gate_use` semantics
  (V2-06/V2-08) into B (or run E05 in both exact modes and gate the claim on the deployment
  mode). Otherwise E05 is undefined while B runs.
- **C:** feature decision (m28 vs margin38) must be recorded before calibration; the gate
  artifact must use content digest, pre-registered 4×150 negatives, 800 positives, 20/book
  per-book floor reporting, per-bin table, holdout acceptance per V2-G05, and independent
  9-val-book FPR report. No 10× threshold ships on the old 96 items. Batch C should not
  re-open B's split or task file; changes are new eval version.
- **Deferred items I agree with:** 36-book matched-genre store is Phase 2/separate artifact
  (do not mutate active store); 1× gist rebuild/reencode deferred; SpanStore v4 deferred; no
  "context-stable exact recall" claim meanwhile.

---

## 3. New edge cases / tests from combined reports; minimum must-change; required re-run numbers

### 3.1 New edge cases and tests (beyond E01–E16 and V2's G/R suite)

| ID | Test | Why / source |
|---|---|---|
| **E17** | Gate-cal/eval-val disjointness: assert calibration threshold used only the 4 `gate_cal_neg_books` calib split; report FPR on the 9 `unseen_eval_books` prompt pool as untouched transfer; no prompt hash appears in both pools. | V3 §1.4 + V2-03; audit probe used 13, production must not tune on 9. |
| **E18** | Length matching: report prompt-length quantiles for pos/neg/eval; per-bin (`<8, 8–16, 16–32, 32–64, 64+`) TPR/FPR on holdout; acceptance holds in the eval-relevant bin. | V2-02/G03; legacy eval prompts 6–53 (median 15). |
| **E19** | Content-vs-file digest: load/save unchanged 1×/10× store (scratch), assert `store_content_sha256` equal while file sha may differ; gate artifact validates content digest; row permutation/book replacement changes it. | V2-04/G08; V1-17. |
| **E20** | Gate staleness after write: after any row-adding save/`/own read` on a scratch copy, gate artifact must be `stale`/refused (content digest mismatch); eval must refuse mismatched gate+store. | V1-01/V1-03, V2-08/V2-12. |
| **E21** | Aligned positive-control exact-path matrix: 48 aligned tasks × {`exact_off`,`exact_on`}; both base/gated; deployment path must be the one gated on. Also include aligned prompts at L=32/64/128/256 and both full/partial last blocks (V2-05 last-block off-by-one). | V3 E05 + V2-05/R01/R04; F-V3-05. |
| **E22** | Prompt-pool contamination: 8-gram/suffix overlap check between store text, val calib prompts, eval-val prompts and eval unseen tasks; record overlap rate (expect negligible, e.g. <0.5%); overlapping prompts removed/replaced. | V2-03 N4; V2 §1 duplicate leakage measured ~0.05% suffix / 4/300 even-odd. |
| **E23** | Prompt-sharing/truncation symmetry: synthetic prompt lengths 250/254/256 with candidate lengths {1,4,20}; assert identical prompt ids, gate, alpha_eff; no candidate-dependent window; also tokenization-boundary candidates (pre-tokenized). | V2-11, V4-12, V3-05. |
| **E24** | LOBO unit test: synthetic 3-book store where removing the task book provably changes the nearest neighbor; assert LOBO excludes exactly that doc's rows (and gate recomputes), no bleed from doc masking. | V3 probe #5 method; makes LOBO numbers trustworthy. |
| **E25** | QA 10× coverage uniformity: either full cleaned text all 40 docs (`per_doc_chars` ≥ ~150k min, build time/RAM recorded) or stored-prefix mode all 40; assert no mixed modes; quote for a train doc ≥16 (e.g. "Oliver Twist") returns its book; per-doc `indexed_chars` table. | V4-08, V3 §1.8, builder Q8. |
| **E26** | QA negative-label integrity: for every negative item, `source_id ∉ store_ids`; for every positive, `doc_id ∈ store_ids` and expected answer present in indexed text. Hybrid: optional `use_memory` must map memory doc ids via brain.docs titles/ids, never `"0".."3"` collision. | V3 F-V3-03/F-V3-10. |
| **E27** | 1× regression matrix after any eval code change: lexical 163/163; unseen 164/164; retrieval 30/30; hybrid 163/163 with identical pass/top; `paraphrase` baseline if included; cloze base 31/96, 1× gated 35/96 used 73, 10× legacy gated 34/96 used 95 (legacy just as regression of the scoring loop, not quality evidence). | V4-V9, V3 probe repro. |
| **E28** | Two holdout seeds: rerun gate holdout split with 2 independent hash seeds; both must meet the CI criterion; report both (no cherry-picking). | V2-G05. |
| **E29** | Per-book yield guard: `build_eval_x10.py` asserts exactly 20 tasks for each of the 14 stream_clean books and 20 for each of the 9 val books, else exits non-zero with counts; allow multiple targets per sentence if needed (distinct prompt strings). No silent 168/280 mismatch. | New (stored prefixes 22.8–31.9k chars; `tasks_v1` yielded 15/30k). |
| **E30** | Result-schema validator: all new result JSONs contain the provenance block, per-book table, CIs, primary metric, mode list, task sha, content digest, and `status`; docs scan shows no unqualified legacy 10× claims (`README` included). | V3 F-V3-07/F-V3-04, V4-18. |
| **E31** | Runtime/VRAM: each eval job mode <180s GPU, peak reported <4GB; gate probe <180s; QA build (CPU) measured; if two cortices are loaded, optimizer state released or numbers reported. | 4GB RTX 3050; V4-13. |
| **E32** | No-write eval: hash all benchmark files (incl. eval/QA JSONs) before/after eval runs; no new sidecars; results written only to an explicit `--out` path; split/task files immutable after freeze. | V1-03/V1-T23, V4-V2, V3 §1.9. |
| **E33** | Clean-arm contamination scan: confirm every memory-arm prompt sentence (and target) appears in the stored prefix, and every unseen-arm prompt/answer sentence does not appear in any store text (store-level membership by 8-gram or exact decoded text lookup). | V3 F-V3-01 geometry; stronger than book-ID check. |
| **E34** | Control with shuffled labels: evaluate memory-arm tasks with a store whose `vals` or `doc_ids` are permuted within doc (or with own-book keys but shuffled targets) — accuracy must fall to base; confirms gains are not from generic mixing/alpha. Optional if LOBO already passes; helpful if gain is large. | Missing control from my audit; complements LOBO. |

### 3.2 Minimum must-change before next verification (V3-blocking)

| # | Change | Evidence required |
|---|---|---|
| M1 | Commit `configs/x10_eval_splits.json` (hashed split, content digest, disjointness assertions, LoRA/train flags) | E01/E02/E17 pass; print of all groups and overlaps |
| M2 | `build_eval_x10.py` producing full task file: 280/180/48/40/60, exact per-book counts, `in_prefix=280/280`, prompt-length quantiles, no legacy overlap, sha | E03/E04/E29/E33 outputs |
| M3 | `eval_x10.py` (or equivalent) with base/ungated/gated/LOBO/1x_gated, per-task gate/used/changed, per-book/CIs/McNemar, provenance block; runs at designed n per mode <3min | Full JSON + stdout for each mode; E06/E07/E14/E30/E31 |
| M4 | `verifier`/`eval` path symmetry: shared prompt truncation using `max(len(cid))`; task-level `used`/`changed`; base/LOBO outputs; path/policy recorded. `prompt_gate` kept | E23 synthetic long-prompt test; legacy numbers unchanged (E27) |
| M5 | Aligned positive control run in exact_off and exact_on; deployment mode identified; E05 result | 48-task table per mode; pass/fail explicit |
| M6 | Gate calibration parameters frozen in a doc/config (feature incl. m28/margin38 decision, 4×150 negatives, 800 positives, b, window policy, tie rule) before scoring; no tuning on eval | config/doc + gate artifact v0/v2 provisional with pool digests, per-book table, holdout CI; E09/E18/E28 |
| M7 | Provenance helper + content digest + stale detector; legacy artifacts marked (`x10_gate_results.json`, `memory_x10_results` extras) in docs; README x10 caveat | E10/E19/E20/E30 output (detector fails current stale 1× gate) |
| M8 | QA generalization (no `assert 4`, no stream-file crash, `doc_id` matching, uniform coverage mode), 10× QA build/eval or explicit deferral accepted as open veto; 1× regression regenerated with provenance | E11/E12/E13/E25/E26/E27 |
| M9 | Batch B documentation: `BUILD.md` update with raw outputs, counts, acceptance rows vs requirements, and explicit "not claimed" list; no smoke-only claims | reviewed file + commands |

If M1–M5 are done but M6–M8 are not, Phase 0c is still **conditional**: no gate change, no QA
10× claim, no 10× quality claim. I will not lift V3-V1..V7 on partial work.

### 3.3 Numbers I will require from the re-run (copy into the next `BUILD.md`)

**Split/tasks:** counts `{stream_clean: 280, unseen: 180, aligned: 48, lora: 40, train: 60}`;
per-book counts all 20/20/8/20/10; `in_prefix=280/280`; `unseen_store_overlap=0`;
`legacy_item_overlap=0`; prompt length min/median/max for mem vs unseen; task sha; split sha;
store `content_sha256`.

**Cloze (macro per-book unless stated):**

| Mode | Base (31/96 legacy check) | clean mem 280 | unseen 180 | original-4 80 | gate fire | changed |
|---|---|---|---|---|---|---|
| base | exact reproduction 31/96 | k/280 | k/180 | k/80 | 0 | — |
| ungated | — | k/280 | k/180 | k/80 | 1.0 | k/280 |
| gated | — | k/280 + Δ vs base (pp), McNemar p, bootstrap CI | k/180 + gate fire overall & per-book | k/80 | k/n | k/n |
| lobo | — | k/280 + Δ gated−lobo | — | k/80 | k/n | — |
| 1x_gated | 35/96, used 73 (legacy reproduction) | k/280 | — | k/80 (1×) | k/n | k/n |
| aligned exact_off/on | base k/48 | gated k/48 (+per-mode) | — | — | ≥.95 | — |

**Gate:** pool counts `n_pos=800 (20/doc)`, `n_neg_calib=300`, `n_neg_holdout=300`, seeds, pool
digests, per-book pos counts; AUC + CI; threshold (feature units, full precision, tie count);
holdout FPR point + CP/Wilson 95% CI + n; TPR macro + Wilson; per-book TPR table; independent
FPR on 9 eval-val books (prompt pool) + per-book max; per-length-bin FPR/TPR; runtime; pass/fail
against §1.7. Also retained: legacy s1 `.5607` FPR on my 13-book pool (for the retraction
section only, not acceptance).

**QA:** 1× lexical 163/163; unseen 164/164; retrieval 30/30; hybrid 163/163 pass/top; 10×
coverage mode + `per_doc_chars`; positives/negatives counts; pos_doc_top1 macro; pos_pass;
neg_abstain; per-type and per-book table; test split only; build time/RAM.

**Provenance/immutability:** `require_artifacts` output (fails current stale 1× gate, passes new
artifacts); hash-before/after of benchmark list around eval runs; no new sidecars; runtime/peak
VRAM per job; git rev/dirty flag.

---

## 4. Corrections to my earlier V3 report

1. **Calibration negative sample size (supersedes §4.4):** my "4 books × 60 prompts = 240
   total (120 holdout)" is withdrawn. V2's ≥300/≥300 requirement governs; the production design
   is 4 books × 150 unique prompts = 600, 300 calib / 300 holdout (75/75 per book), drawn from
   full cleaned book text, hash-split, deduped. My original 240 was underpowered for CI-based
   FPR acceptance (CI ±~.08–.09) and could false-pass a budget overrun.
2. **Positive pool splitting (supersedes §4.4 "50/50 per doc"):** with a negative-quantile
   threshold, positives do not set the threshold. Use 20 unique prompts/doc (800) all for TPR
   and per-book floor reporting; split only if a feature face-off is run on the same pool.
   This satisfies V2-G10's ≥20/book per-book floor with 20/doc.
3. **Store provenance (supersedes §4.1/§4.4/E10 "store sha256"):** provenance key is the
   **content digest** `store_content_sha256` (V2-04), not the file sha. File sha is auxiliary
   only. Update the split file schema (`store.content_sha256`, optional `store.file_bytes`),
   gate artifact, and detector to this.
4. **Gate FPR acceptance (supersedes §4.5 "point ≤.28, Wilson upper ≤.38"):** at n=300 holdout
   the requirement is V2-G05's CI-based rule: one-sided 95% upper bound ≤ budget + .05
   (=0.30 at b=.25) and point ≤ 0.28 (target); record CP/Wilson, both seeds. My earlier .38
   upper bound was sized to 120 prompts and is too loose; the independent 9-val-book FPR check
   (point ≤ .30, per-book max ≤ .45 with ≥60 prompts/book) is report-only, not used to set the
   threshold.
5. **Per-book floor wording:** with all 20 prompts/doc used for TPR, the floor is over 20
   prompts/book (hard ≥ .10 = ≥2/20; target ≥ .20); report Wilson per book. My earlier
   "≥1 of 10 holdout prompts" assumed a positive holdout split that is no longer needed.
6. **Gate calibration negatives must come only from 4 calib val books.** My §4.4 split already
   said this, but my audit probe #3/#4 measured FPR/thresholds on all 13 val books (for an
   independent audit estimate). Those numbers (.833 FPR, .0703 m38 threshold, etc.) remain valid
   as *audit* evidence that the current gate is broken and that m38 is viable; they are not the
   production calibration/pool and must not be quoted as the pre-registered acceptance pool.
   Likewise, AUC spreads across pools (s1 .625–.653, m38 .768–.812) are expected; the
   pre-registered pool is authoritative.
7. **Gate thresholds and feature name:** all acceptance numbers in §4.5/§1.7 are feature-unit
   independent except the quoted reference `.0703` (m38, my 13-book pool). If `m28` is adopted
   (V2-07), re-derive the threshold on the pre-registered pool; do not reuse `.0703`. My probe
   did not measure m28, so I reserve the right to re-check its operating point against the same
   criteria.
8. **Exact-path / aligned control:** my §4.5 B requirement "gated macro ≥ .80" is only
   meaningful for the path deployment actually uses. I accept the builder/V2 point that the
   current verifier disables exact override (`exact_thresh=2.0`); the aligned control must
   report `exact_off` and `exact_on`, and the acceptance applies to the deployment policy
   (currently `exact_on`), with `exact_off` reported as a diagnostic; if the builder chooses to
   remove exact override from chat, then `exact_off` becomes the acceptance path. State the
   choice in `BUILD.md`.
9. **Probe timing/coverage note:** my `_v3_probe_gate.py` positives were 8/doc and my audit
   FPR pool was 12 prompts × 13 val books (156); both are below the production pool sizes now
   required (20/doc positives, 60/book eval-val FPR, 150/book calib). No conclusion depends on
   those sample sizes (the current gate fails by a wide margin: .833 vs ≤.30), but future
   verification of the new artifact will use the production-sized pools, not my smaller probe.
10. **Everything else stands:** 10× leakage counts, base/gated/ungated/LOBO table, gate transfer
    results, QA saturation/staleness, 24 train books, provenance findings, vetoes. The builder
    accepted them; no retraction requested.

---

## 5. Quick answers to the builder's specific questions (V3-touching)

| Builder Q | V3 answer |
|---|---|
| Q3 calibration negative pool size (V2 ≥300 vs V3 4×60) | V2 governs: 4 books × 150 unique = 600, 300/300; positives 20/doc (800) all for TPR; CI-based acceptance per V2-G05; 9 eval val books report-only. |
| Q4 m28 vs margin38 | V3 accepts either if pre-registered with golden vectors and all V3 gate numbers re-derived for the chosen feature; don't copy margin38's `.0703`. Gate Scientist/Chair decide. |
| Q5 freeze gate per call vs re-gate per step | Freeze once per call on `last min(64,T)` prompt hidden states (matches `prompt_gate` and `continuation_logprob`); `ask()` gates the assembled prompt once; `generate_text` must not flip mid-answer. Calibration pools length-matched to deployment prompts; report per-bin. |
| Q8 QA 10× index text mode | Uniform mode for all 40 docs only: full cleaned text if measured within budget, else `stored_prefix_7968_tokens` for all 40 with per-doc char counts; never mixed full/prefix; positives from same text; negatives from 9 eval val books. |
| Q7 `/own ask` | Not V3's lane; no objection to keeping extractive with corrected docs; quote index must cover all 40 docs. |
| Q11 benchmark allowlist | Add eval/QA artifacts listed in §1.9; session `user_memory_*.pt` fine if `.gitignore`d and no sidecars beside benchmarks. |
| V1 Q1/Q2, V2 Q, V4 Q | Not V3's lane; defer to V1/V2/V4. |

---

## 6. Status of V3 vetoes after this discussion

| Veto | Status | Lifts when |
|---|---|---|
| V3-V1 eval claims | **OPEN** | Full corrected split/task/harness runs (M1–M4); legacy numbers relabeled; E05/E06/E07 pass or claims reframed as "no measurable effect" |
| V3-V2 gate | **OPEN** | M6 + E09/E18/E28 on pre-registered pool; no `.5607`; schema/digest; feature decided |
| V3-V3 QA | **OPEN** | M8; uniform 10× QA + 1× exact regression with provenance; E11–E13/E25/E26 |
| V3-V4 statistics | **OPEN** | E14/E30 schema + all claims with counts/CI/paired tests; no equivalence without margin |
| V3-V5 provenance | **OPEN** | M7; content-digest provenance + detector; legacy/adhoc marked |
| V3-V6 eval path | **PARTIAL** (prompt_gate landed) | M4/M5; symmetry, task-level used/changed, exact_off/on aligned control, deployment path parity |
| V3-V7 store composition | **OPEN** | M1/M9 docs/config: 24/16/0 + 2 LoRA flags stated; no val books in store; E01/E02 |

No source edits made. I will verify Batch A/B claims against the actual files with the
E-tests and the numbers in §3.3 when the next BUILD.md lands.
