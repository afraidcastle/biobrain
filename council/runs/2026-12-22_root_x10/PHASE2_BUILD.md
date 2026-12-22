# Phase 2 Build — SpanStore v4 (context-stable verbatim channel)

## Files
- `span_store.py` — SpanStore v4: per-doc uint16 token streams, lazy suffix index
  (`suffix_len=8`), suffix-verified recall, deterministic repeated-suffix rule
  (prefer longer context / optional `prefer_doc`; identical continuations flagged
  ambiguous; divergent continuations abstain with `reason="ambiguous"`), atomic
  save/load with `content_sha256` + cortex/tokenizer fingerprint validation.
- `build_span_store.py` — builds real artifacts from `configs/memory_x10_books.json`
  token streams: `cortex_v2/span_memory_16k.pt` (4 docs) and
  `cortex_v2/span_memory_16k_x10.pt` (40 docs).
- `cortex_v2.py` — opt-in span channel: `OwnBrain(span_memory_path=..., span_min_suffix=12)`,
  manifest companion `.span.pt` save/load (sha/generation/content-digest checked),
  `channel_status["span"]`, `exact_recall()` reasons `{hidden_exact, span, ambiguous, none}`,
  `span_continue()`, `generate_text(..., use_span=False)` opt-in. Defaults unchanged.
- `eval_span_store.py` + `span_eval_results.json`; `tests/test_span_store.py` (14 tests).

## Measured (real artifacts; CPU span, 1x cortex compare on 4 GB GPU)
| Metric | 1x (4 docs) | 10x (40 docs) |
|---|---:|---:|
| Disk size | 78 KB (31,872 tok) | 753 KB (318,720 tok) |
| Load / index build | 0.42 s / 0.08 s | 0.45 s / 0.33 s |
| Mid-block prompt (len 32, 16-token continuation) | 60/60 (100%) | 598/600 (99.67%; 2 safe ambiguous; 599/600 with doc hint) |
| Long prompt >256 (len 300) | 32/32 (100%) | 320/320 (100%) |
| Chained ≥400 tokens (48-token steps, 120-token prompt) | 4/4 (100%) | 40/40 (100%; 420 tokens each) |
| Held-out val false-trigger (2,000 prompts) | L12 0/2000; L8 0/2000 | L12 0/2000; L8 0/2000 |
| Save/load roundtrip | content sha equal | — |

**1x hidden-exact vs span** (`OwnBrain` active 1x gist + exact raw + span artifact):
- mid-block prompts: hidden exact 0/24, span 24/24 exact;
- long prompts >256: hidden exact 4/24, span exact 20/20 (remaining 20 covered by span).

Tests: `tests.test_span_store` 14 + existing 59 = **73/73 passing** (1.75 s).
`_v4_artifact_check`: non-source artifacts changed `[]`, stray sidecars `[]`.
`py_compile` clean for touched modules. No commit/push inside this build; active benchmark
artifacts untouched (span artifacts are new gitignored `.pt` files).

## Unresolved / notes
- Chat remains span-off by default; no `/own span` UI flag yet (explicit API only).
- 10x mid-block raw recall had 2/600 ambiguous repeated suffixes -> safely abstained
  (one resolves with `prefer_doc`, one still abstains); this is intentional safety.
- Multi-doc ambiguity depends on context length; 120-token prompts give 40/40 chained.
- Phase 1 leftovers still open: aligned-control base ceiling, v2 gate wiring/chat,
  token-exact task coverage, no measurable memory-benefit claim (corrected eval null).
