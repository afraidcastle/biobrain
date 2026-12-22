# Council Decision — 10× Root Upgrade (Round 2 consensus)

Run: `council/runs/2026-12-22_root_x10/`
Reviewers: Gate Scientist (`round2_gate_scientist.md`), Memory Engineer (`round2_memory_engineer.md`), Adversarial Reviewer (`round2_adversarial.md`).

## Scores (consensus mean of the three reviewers' weighted scores)
| Proposal | Consensus | Correctness | Edge cases | Regression | Performance | Maintainability | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| Adversarial | **4.42** | 4.83 | 4.83 | 4.33 | 3.50 | 4.33 | highest evidence rigor; perf weak |
| Memory Engineer | **4.32** | 4.50 | 4.50 | 4.00 | 4.50 | 4.00 | strong design; persistence blockers |
| Gate Scientist | **4.12** | 3.67 | 4.00 | 4.33 | 4.50 | 4.33 | revised recommendation after 40-book probe |

All pass the numeric 4.0 threshold, but **each reviewer carries veto blockers** — no proposal is merge-ready standalone. Full raw scores: `SCORES.json`.

## Verified critical issues (Chair spot-checked)
- **F1 50k silent truncation — CONFIRMED in code:** `cortex_v2.OwnBrain.__init__` defaults `max_items=50000` (`cortex_v2.py:126`), `live.EpisodicMemory.write` FIFO-drops oldest rows above `max_items` (`live.py:206-209`). Loading the 160,864-ep 10× store and writing 3 episodes collapses it to 50,000 rows and drops docs; `OwnBrain.save()` persists the loss.
- **F3 cache/resume — confirmed code path:** `scale_memory_x10.py` writes `.npy` files with `np.asarray(ids, dtype=np.uint16).tofile(cache)`, not `np.save`; a resume containing raw-clean books fails on `np.load`. Duplicate `doc_id` re-reads append rows.
- **F2 block-local key failure — agent GPU probe:** aligned block prefix 8/8 exact; shifting start or crossing token 256 drops exact matches (sims .766–.969 under .97 cut).
- **F4 10× eval leakage — agent report:** 10× "unseen" cloze tasks come from stream books now inside the 40-book store; `QuoteIndex`/chat still hardcoded to 1× compressed store.

Other verified issues from proposals: `sdr_k` mismatch, stale keys_shape, exact channel not saved by `OwnBrain.save`, empty exact channel unwritable, prototype-store API crashes, `span_prune_memory.py` assumes 4 docs, exact pruning budget tie inflation (u8 ties), O(N²) `torch.cat` writes, optimizer state (~270 MB) retained on GPU by `OwnCortex`, gate calibration used only 4/40 books.

## Consensus implementation order
### Phase 0 — Safety and honesty blockers (must land first)
1. **0a Capacity/save safety:** `OwnBrain(max_items=None)` never shrinks; explicit `OverflowError` instead of silent FIFO; loader never lowers saved capacity; chat passes safe cap; `OwnBrain.save` persists primary + exact + span channels atomically (manifest) and never mutates benchmark artifacts.
2. **0b Cache/resume:** use `np.save`/`np.load` or `fromfile` consistently; atomic per-doc writes; reject/replace duplicate doc_id; idempotent chunk resume; fix `span_prune` hardcoded `range(4)`.
3. **0c Eval honesty:** build a corrected 10× held-out split whose test books are **not** in the store; fix per-candidate gate/window in `verifier.continuation_logprob`; remove hardcoded 1× assumptions in QA/QuoteIndex; report gate metrics with provenance (`key_mode`, `sdr_k`, `store_sha256`, cortex/LoRA fingerprint).

### Phase 1 — Gate v2 (after 0c, because current 10× eval cannot arbitrate)
- Primary feature **`margin38 = top1 − mean(top3..8)`**, secondary `zmean` (per Gate Scientist Round-2 all-40-book probe: AUC .812 vs .787; per-book floor .25 vs .12).
- Tie-safe negative-quantile threshold with explicit `val_false_use_budget`; calibration stratified over **all** store docs; per-book floor ≥ .10; holdout report; thresholds are per-store (not transferable across N).
- Artifact schema v2 with feature, threshold curve, holdout split, digest/fingerprint, key mode/`sdr_k`; keep v1 artifacts untouched.
- Single `gate_use()` / `memory_gate_score()` path used by `generate_text`, `ask`, `effective_alpha`, `verifier`, `span_prune` (no gate window mismatch).
- Sweep budget on corrected eval; accept only if 1× QA/chat unchanged.

### Phase 2 — SpanStore v4 + channel manifest
- Token-stream verbatim channel (`span_store.py`: per-doc uint16 streams + suffix index + cortex fingerprint; values are arbitrary token spans; chained continuation escapes 256 ceiling; ~1 MB at 10×, RAM-only index).
- Deterministic repeated-suffix tie rule (prefer doc + offset explicitly; no silent wrong verbatim with `exact=True`).
- Manifest + atomic save/restore for primary/exact/span; chat uses separate writable session store so `/save` never mutates benchmark artifacts.
- Unified `exact_thresh`; explicit `exact_recall()` reason codes; empty exact channel writable; PrototypeMemory capability guard.

### Phase 3 — Storage/runtime hardening
- `sdr_k` authority + stale `keys_shape` fix; uint16 surprises; exact per-doc pruning budget; docs row accounting; CPU packed uint8 keys for large stores; release optimizer state from `OwnCortex`; avoid full-store unpacks; O(N²) write batching.
- Keep active 1× gist store untouched unless corrected evals show improvement.

### Phase 4 — Adversarial verification / score gate
- Run combined edge-case suite T01–T35 + V1–V7; every proposal must resolve F1–F8 blockers; zero vetoes; independent re-score before merge.
- Evidence artifacts: `BUILD.md`, `VERIFY.md`, updated `SCORES.json`.

## Rejected / deferred
- `max` aggregation for gate: rejected (10× AUC .546).
- Learned logistic gate: deferred (Phase 4 research only; insufficient clean data until eval honesty fixed).
- Rebuilding the active 1× gist store now: deferred (regression risk; Phase 3 optional).
- Span-store hijacking sampled generation: off by default until verified (`exact_policy` default off for spans).

## Next action
Launch **Builder Phase 0** as a single agent (no parallel edits), then Adversarial verification against F1/F3/F4 and the corrected gate artifacts. Until Phase 0–1 are verified, do not flip chat to the 10× store or change active gate thresholds.
