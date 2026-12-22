# Phase 2 Brief — SpanStore v4 context-stable verbatim channel

Repo: `C:\Users\User\OneDrive\Desktop\Experiment` (Windows bash, `python3.13`, 4 GB GPU; local GPU runs <3 min).
Read `council/runs/2026-12-22_root_x10/DECISIONS.md` and `FIXUPS.md` only for context; do NOT re-read the large verify reports.

## Goal
Add an opt-in token-span verbatim memory channel that recalls exact continuations independent of the cortex 256-token context window, persists with the existing manifest, and is validated on real stores.

## Required behavior
1. **`span_store.py`**:
   - Per-doc token streams (uint16, full stored prefix), optional metadata; cortex/tokenizer fingerprint (or store content digest).
   - RAM-only suffix index (e.g., 8-gram or configurable L) for fast lookup; lookup prompt's trailing suffix tokens; longest/strongest suffix match wins.
   - Deterministic repeated-suffix tie rule (scan all ties; prefer exact context match / explicit `(doc_id, pos)` order; expose `ambiguous` flag; never silently return wrong verbatim text for divergent continuations — abstain/flag if irresolvable).
   - `recall_tokens(prompt_tokens, max_tokens, min_suffix=...) -> result` supporting chained continuation beyond 256 tokens; abstain if prompt shorter than suffix or no match; false-trigger guard measured on held-out val books (target false-trigger ≤ ~0.1% at L=12, report L=8).
   - `save(path)`/`load(path)` atomic, fingerprint validation, docs metadata; no GPU required.
2. **Build script `build_span_store.py`**: builds span stores for active 1× (4 books) and 10× (40 books, `configs/memory_x10_books.json`) from stream bins/token caches; outputs gitignored `.pt` artifacts under `cortex_v2/` (e.g., `span_memory_16k.pt`, `span_memory_16k_x10.pt`); verify token streams match store docs; disk ~O(corpus tokens), not 22 MB raw exact.
3. **OwnBrain integration (opt-in)**:
   - `OwnBrain` accepts span store path/channel; `save()`/`load()` persist primary + exact + span atomically via existing manifest (reserve `.span.pt`), docs alignment, no silent fallback; manifest/load handles span missing/fingerprint mismatch.
   - `exact_recall()` reports reason (`hidden_exact`, `span`, `none`, `ambiguous`) and can use span when hidden exact misses; long-context continuation via span channel bypasses cortex truncation (chained).
   - Keep span **opt-in/off by default** in chat/generation until verified; no benchmark artifact mutation; active 1× defaults/QA unchanged unless explicitly enabling span.
4. **Evaluation `eval_span_store.py`** (short runs):
   - Real 1× and 10× stores: exact next-token/continuation on stored prompts at block-aligned, mid-block, and >256-token tail positions; chained 400+ token continuation; false-trigger on held-out val books; deterministic tie synthetic; save/load roundtrip; speed/size. Compare to current raw exact channel where applicable.
   - Report honest numbers, no overclaims.
5. **Tests `tests/test_span_store.py`** plus rerun existing 59 tests; compile all touched files.
6. Write **`council/runs/2026-12-22_root_x10/PHASE2_BUILD.md`** (≤4 KB): files changed, commands/raw key outputs, measured recall/false-trigger/size, unresolved issues. No commit/push; no data deletion; active benchmark artifacts untouched.

Working lean: do not spawn agents, do not read huge old reports, keep outputs concise.
