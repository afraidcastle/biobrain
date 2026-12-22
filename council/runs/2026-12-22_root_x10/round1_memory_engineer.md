# Round 1 Proposal — Memory Representation Engineer
## Upgrading the memory root: context-stable span recall, dual-channel persistence, 10× footprint

**Run:** `council/runs/2026-12-22_root_x10/`
**Role:** Memory / Runtime Engineer (storage format, scale, save/load, GPU/CPU limits)
**Status:** PROPOSAL ONLY — no source files were edited. All diagnostics were read-only or wrote only to the run directory / scratch.
**Repro artifacts:** `_probe_mem.py` → `_probe_mem_out.json`, `_probe_cpu.py` → `_probe_cpu_stdout.txt` / `_probe_cpu_out.json`, `_probe_save.py` → `_probe_save_stdout.txt` / `_probe_save_out.json` (all in this run directory).

---

## 1. Summary

1. **Why exact recall dies past 256 tokens is an index arithmetic fact, not a retrieval bug.** The cortex has `ctx = 256` (`runs/abl_16k_fullkv_gelu_full/best.pt` config: `d_model 512, n_layers 8, heads 8, ctx 256, vocab 16384`), and `hidden_logits` silently truncates to the last 256 tokens (`train_cortex.py:110-122`, `if T > orig_ctx: x = x[:, -orig_ctx:]`). Every stored key is a hidden state computed over `block[0..p]` with RoPE positions `0..p` (`cortex_v2.py:263-279`), so a stored key at position `p` matches a query **iff** the query's entire window (≤256 tokens, after truncation) equals `block[0..p]` **and** ends at `p`. Measured on the 10× raw store: aligned block prefixes match with `sim = 1.0` and correct next token; a 256-token window shifted by 1 token drops to `sim = 0.7656`; a mid-block 256-window gives `0.9062` (all `< exact_thresh 0.97`). Re-anchoring the same long prompt to the stored block start (`ids[256:400]` of a 400-token prompt) restores `sim = 1.0`, `exact = True`, token `14545 == gold`.
2. **Propose a v4 `SpanStore` verbatim channel that stores per-doc token streams, not 318k SDR keys.** Exactness becomes a token-suffix match against stored streams plus a cortex fingerprint check; spans are *derived slices* of the stored stream (arbitrary length, no boundary truncation). This makes exact recall independent of prompt length, makes exactness deterministic (no SDR collisions), and cuts the exact channel from 22.32 MB / 326 MB GPU to ≈1.0 MB disk / ≈0 MB GPU at 10×.
3. **Propose a persistence manifest + atomic save** so `OwnBrain.save()` persists every channel (primary gist, optional exact-v3, new span channel) and reloads them automatically. Today `save()` writes only `self.memory` (`cortex_v2.py:237-250`); the exact channel written by `read_tokens` (`cortex_v2.py:285-286`) is silently lost — verified on a scratch brain: 119 episodes written to both, one file saved, reload `exact_memory is None`.
4. **Fix four storage-contract defects found by probe** (all reproducible today): (a) `OwnBrain.__init__` forces `memory.max_items = 50000` on loaded stores → one 3-row write silently truncated the 160,864-row 10× store to 50,000 rows (`live.py:206-209`, `cortex_v2.py:165-166`); (b) `EpisodicMemory.load(sdr_k=32)` on a `k=64` store keeps 64-one keys but divides overlaps by 32 (`live.py:308-314`, `live.py:182-186`); (c) surprise uint8 quantization ties make per-doc pruning budgets non-exact — 10× compressed has 3,984–4,149 rows/doc and 160,864 total instead of 40×3,984 = 159,360 (`compress_memory.py:45-50`); (d) `OwnCortex` retains the whole training checkpoint on the GPU (`train_cortex.py:138`, `cortex_v2.py:71`) — measured 546.8 MB allocated for a 42.08M-param model (168.3 MB model + 269.6 MB optimizer).
5. **CPU fallback is currently 982 MB of float32 keys for the 10× dual store** (`live.py:167` sets `sdr_dtype = float32` on CPU when `key_mode="sdr"`). Propose storing/scanning packed uint8 with a byte-popcount LUT on CPU: measured 20.4 MB and 41 ms for a 318,680-key scan (vs 652.7 MB fp32, 18 ms). Bit-identical overlap/k results.

Everything else (gist `surprise-50` store, gate calibration, `span_prune` artifacts, QA/lexical baselines) is **held fixed**; new artifacts use new filenames so the active 1× root and chat defaults are untouched until a consensus step flips them.

---

## 2. Evidence reviewed (file/line and probe output)

| Finding | Evidence |
|---|---|
| Model `ctx=256`, `d=512`, `V=16384`, 8 layers, 42.08M params | `runs/abl_16k_fullkv_gelu_full/best.pt` `config`; probe `config:` line |
| Query windows always truncated to last 256 tokens, local positions 0..255 | `train_cortex.py:110-122`; `cortex_v2.py:255`, `cortex_v2.py:368`, `cortex_v2.py:421` |
| Keys stored for every block prefix incl. boundary key | `cortex_v2.py:267-286` |
| Aligned prefix 128 / 256 / re-anchored block-1 prefix 128, 144 → `sim=1.0`, nearest val == gold | `_probe_mem_out.json` → `alignment_scan_raw_x10`, `long_prompt_reanchored_*` |
| Shifted by 1 token → `sim 0.9375` (long prompt tail) / `0.7656` (256-window shift); mid-block 256-window → `0.9062`; not exact | same |
| Exact path scans 318,680 keys per generated token: 0.05 s/call; gate 0.189 s; 256-token forward 0.132 s | `_probe_mem_out.json` (`exact_match_s`, `gate_s`, `fwd_256_s`) |
| Dual 10× load: 0.34 s; GPU allocated 1051.4 MB; reserved 1084.2 MB; peak after probes 1157.1 MB | `_probe_mem_out.json` (`dual_*`, `final_mem`) |
| OwnCortex alone: 546.8 MB allocated; checkpoint holds 168.3 MB model + 269.6 MB optimizer (`ck["optimizer"]` 269.6 MB) | `_probe_mem_out.json` (`cortex_loaded_mem_after`); optimizer byte probe |
| `OwnBrain(memory_path=x10_comp).memory.max_items == 50000` while `len == 160864`; 3-row write → len 50000; only 14 of 40 doc_ids remain, docs table still 40 | `_probe_cpu_stdout.txt` B; `cortex_v2.py:165-166`; `live.py:206-209` |
| `EpisodicMemory.load(comp, sdr_k=32)` → `mem.sdr_k=32` while unpacked rows have 64 ones; sims divide by 32 (max observed 1.0; can exceed 1) | `_probe_cpu_stdout.txt` A; `live.py:308-314,182-186` |
| 10× compressed total 160,864 vs 159,360 budget; per-doc 3,984–4,149; doc0 kept 4,024 with 101 ties at the min kept surprise byte (245/255) | probe `per-doc rows`; `compress_memory.py:45-50`; `live.py:272,281` |
| `docs[doc].n_tokens == 7967` in compressed stores with 3,984 rows (raw has 7,967 rows) | probe docs meta; `cortex_v2.py:294`, prune copies meta (`compress_memory.py:57`) |
| span50/span64 payloads carry stale `keys_shape [31868,512]` while keys are `[15936/15996, 64]`; span64 `meta.pruning is None` | `span_prune_memory.py:69-74`; probe C |
| Packed SDR key duplicates: raw 10× 1,403 dup rows / 335 groups (191 groups disagree on target token, 254 span >1 doc); compressed 10× 779 rows / 184 groups (153 conflicts); 1× raw 53 rows / 16 groups (14 conflicts) | key-dedup probe |
| Exact-threshold in the collision zone: 2/64 sampled rows in 10× comp had another row with `sim ≥ 0.97` | `_probe_cpu_stdout.txt` A control |
| Dual write then `save()`: primary 119 rows saved, exact 119 rows never written to disk; reload `exact_memory=None`; exact channel meta never gets `docs` | `_probe_save_stdout.txt` F; `cortex_v2.py:237-250,285-286` |
| Append cost at 10× is not the bottleneck: 31×256 appends to a 160k GPU store = 0.08 s (peak alloc 903.7 MB during cat) | `_probe_save_stdout.txt` H |
| CPU 10× raw load: 0.19 s, float32 keys 652.7 MB, `nearest` Q=1 18 ms | `_probe_save_stdout.txt` I |
| CPU packed uint8 popcount scan: 20.4 MB, 41 ms Q=1, bit-exact `sim=1.0` | terminal probe `sims_packed` |
| Suffix index stats over 40-book token streams (318,720 tokens) and 2,184,881-token `val.bin`: L=8 → 98.81 % of positions have a unique 8-gram, 0.05 % of val suffixes present; L=12/16/24/32 → ≥99.3 % unique, 0.00 % val present; L=4 → 6.75 % val present | terminal suffix probe (reported below) |
| 1× store sizes: raw 2.23 MB / 31,868 eps / 4 docs; compressed 1.14 MB / 15,936 eps; span50 1.14 MB; 10× raw 22.32 MB / 318,680; 10× comp 11.44 MB / 160,864 | header probe; `memory_x10_results.json` |
| Factual correction to brief | 10× compressed is **11.44 MB** (`memory_x10_results.json` `compressed.MB: 11.436`); brief's filename `episodic_memory_16k_x10_compressed.11.44 MB` is a typo. Also 10× raw per-doc = 7,967 keys from 7,968 tokens (boundary key retained) — consistent with `cortex_v2.py:271-279`. |
| Chat wiring points | `chat.py:45-56` path constants, `chat.py:544-563` `ensure_own`, `chat.py:638-642` status print, `chat.py:669-671` quit save, `chat.py:883-917` `/own read` + save |
| Benchmarks unaffected by verbatim path | cloze uses `verifier.continuation_logprob` → `brain.memory.query_probs` (`verifier.py:104-113`), not `generate_text`; `recall_test` uses `span_prune_memory.sharp_generate` (`span_prune_memory.py:78-94`) |

---

## 3. Root cause and design constraints

Let a stored doc be token stream `x[0..n-1]` read in blocks of `B = 256` (`cortex_v2.py:255,263`). For block `b` (start `s = 256b`), key `k_{b,p} = hidden(x[s..s+p])` with RoPE positions `0..p`, target `x[s+p+1]`. At query time with prompt `q`, `hidden_logits` computes `h(q[-256:])` with positions `0..T-1`, `T = min(len(q), 256)`. Because the model is causal and positions are local to the window, an exact hit needs

```
q[-T:] == x[s .. s+T-1]     for some block start s and T = min(len(q), 256),   and the match is at p = T-1.
```

Consequences (all empirically confirmed):

* **Prompts that are a prefix of a block** (`len(q) ≤ 256`, prompt starts at `s`) hit. Covers the 16/16 "stored prefix" result.
* **Long prompts**: only the last 256 tokens are compared, so hit requires those 256 tokens to be exactly one stored block — for arbitrary prompt ends this is ~1/256 alignment. During generation from an aligned prompt, once `len > 256` the window slides off the block start and recall dies (this is the reported "breaks beyond 256").
* **Mid-block prompts**: even a short prompt starting at `s+k, k>0`, has a window that is not a block prefix → no stored key has that context → no exact hit, regardless of how verbatim the text is.
* **No finite amount of extra keys at block ends fixes arbitrary alignment cheaply**: covering every end position requires a per-position forward (or stride-`S` read = `256/S`× the read compute and still only 1/`S` coverage). A reasonable engineer's alternative is a query-time trim ensemble up to 255 extra forwards per read — correct but far too slow for chat.

The clean separation: **approximate memory (gist) belongs in SDR hidden-key space; verbatim recall is a token-level suffix lookup, verified against the cortex version that built the store.** Storing the token stream is mandatory anyway to make spans (multi-token values) rather than single-token values, and it is cheap: 2 bytes/token (uint16 for V=16384).

---

## 4. Proposal

### 4.1 P1 — `SpanStore` v4 verbatim / span channel (new module `span_store.py`)

Representation: one flat `uint16` token buffer for all docs + per-doc slice records + a cortex fingerprint. Exactness keys are derived, not stored.

Payload (single `torch.save`, `version: 1`, `kind: "span_store_v4"`):

```python
{
  "version": 1, "kind": "span_store_v4",
  "vocab": 16384, "tokens_dtype": "uint16",
  "tokens": uint16 flat tensor,                 # 318,720 tokens = 637,440 B at 10x
  "doc_tokens": {                                # string doc_id keys, like meta["docs"]
      "0": {"start": 0, "length": 7968, "n_tokens": 7967, "fingerprint": "9ccb5a81e3145821"},
      ...
  },
  "fingerprint": {                               # store-level, all docs built by this cortex
      "checkpoint": "runs/abl_16k_fullkv_gelu_full/best.pt",
      "checkpoint_sha256": "<64 hex>", "lora": "runs/.../sleep_lora.pt", "lora_sha256": "<64 hex>",
      "lora_loaded": true, "ctx": 256, "d_model": 512, "vocab": 16384, "sdr_k": 64
  },
  "span_default": 32, "min_suffix": 12, "max_match": 32,
  "meta": {"docs": {... shared doc metadata (title/source/url/license/text[:8000]) ...},
           "pruning": null, "built": "<iso>"}
}
```

Notes:
* Token streams are the exact `ids` passed to `read_tokens` (same list, including the final token that has no gist target). `n_tokens` for gist/exact row-count reporting is stored per channel, not conflated.
* Fingerprint: sha256 of the checkpoint file bytes (404,383,045 B, measured 0.29 s once) + LoRA file bytes (2,124,213 B) + `lora_loaded` + config fields. Cached on the `OwnCortex` object. **This replaces per-key verification**: if tokens match exactly and the weights are identical, the hidden state and target are identical by determinism, so the match is a genuine cortex-recognized continuation. If the fingerprint differs, the channel is marked stale and exact recall is disabled (stale verbatim text is worse than a miss).
* **Derived index (RAM only)**: suffix hash of the last `min_suffix` (8) tokens at every position, uint64 polynomial rolling hash, sorted `hash[uint64]` + `pos[int32]` arrays. 318,680 × 12 B ≈ 3.8 MB, built at load in ~50–100 ms; rebuilt lazily after `append_doc`. Not persisted (keeps the format minimal and avoids index/format skew).
* **Match algorithm** `match(cue_ids, prefer_doc=None) -> dict | None`:
  1. If `len(cue_ids) < min_suffix` or `min_suffix > max_match`: return `None`.
  2. `h = hash(cue_ids[-min_suffix:])`; binary-search sorted hash array → candidate positions `P`.
  3. For each candidate, compare up to `max_match` (32) tokens backwards against `cue_ids`; record `matched_len`.
  4. Pick max `matched_len`; ties (repeated boilerplate: max multiplicity measured 134 at L=8, 122 at L=24, 118 at L=32) → deterministic resolution: if `prefer_doc` (gist top doc) is among ties pick its earliest match; else `ambiguous=True` and return `None` **unless** all tied positions agree on the same continuation span for `span_default` tokens (common in repeated headers), in which case return that span with `ambiguous=True` and `candidates=k`.
  5. Return `{"doc_id", "pos", "matched_len", "span": tokens[pos+1 : pos+1+span_default], "exact": True, "ambiguous": bool, "candidates": int}`; `span` may be shorter at doc end (`end_of_doc=True`).
* **Span-as-value**: the returned value is a list of token ids of arbitrary length, derived from the canonical stream. No fixed-width span table, no per-anchor row, no truncation at a span boundary. Chaining is automatic: after emitting a span of `S` tokens, the next query's suffix is the stored stream at `pos+S`, so a fresh lookup lands at `pos+S` and can return the next span until doc end or `tokens` budget is exhausted.
* **Confidence**: `exact` requires `matched_len >= min_suffix` (default 8) and fingerprint valid. Defaults chosen from measurement: `L=8` → 0.05 % of val suffix windows present anywhere in 40 books; `L=12` → 0/2000; default `min_suffix=8` for recall coverage, with `verbatim_min_suffix=12` recommended for chat and configurable. Longest-suffix verification (up to 32) is what separates stored prose from an 8-gram collision.

API:

```python
class SpanStore:
    def __init__(self, vocab=16384, min_suffix=8, span_default=32, max_match=32)
    def append_doc(self, doc_id, ids, meta=None, fingerprint=None) -> None   # raises if doc_id exists; validates 0<=id<vocab
    def match(self, cue_ids, prefer_doc=None) -> dict | None
    def span(self, doc_id, pos, length=None) -> list[int]
    def tokens_for(self, doc_id) -> list[int]
    def fingerprint_ok(self, cortex_fp) -> bool
    def __len__(self) -> int            # total tokens
    @property n_docs
    def save(self, path) -> str         # atomic: tmp + os.replace
    @classmethod
    def load(cls, path, build_index=True) -> "SpanStore"
```

### 4.2 P2 — OwnBrain channel management, manifest, save/load consistency

New/changed `OwnBrain` surface (all new parameters keyword-only with defaults so existing positional calls are unchanged):

```python
OwnBrain(cortex, memory_path=None, max_items=None, alpha=0.2, k=16, temp=0.08,
         key_mode="sdr", sdr_k=64, semantic_path=None, gate_threshold=0.65,
         exact_memory_path=None, exact_sim_thresh=0.97,
         exact_margin=0.0,                 # NEW: hidden-exact top1-top2 margin, in similarity units
         span_path=None,                   # NEW: verbatim/span channel (SpanStore v4)
         span_min_suffix=8, span_len=32,   # NEW
         overflow="raise",                 # NEW: "raise" | "drop_oldest" (write path)
         )
```

* `max_items=None` (new default) means **never shrink a loaded store**: effective capacity = `max(store.max_items, len(store))`; an explicit smaller value may only be applied with `truncate=True`. `write()` raises `OverflowError` on overflow unless `overflow="drop_oldest"`. (Fixes the 160,864→50,000 drop; see INV-3.)
* Loading precedence: explicit arguments > manifest entry > plain file. After loading `memory_path`, if `<memory_path>.manifest.json` exists (or `memory_path.with_suffix(".manifest.json")`), load listed channels (exact, span), validate `kind`, `rows`, `key_mode`, `sdr_k`, `dim` and record `self.exact_status = {"loaded": bool, "kind": ..., "reason": ...}`. Missing channel → warn, status reason, no crash (preserves old behavior of `if ep.exists()`).
* Empty exact channel: if `exact_memory_path` is given but file missing/empty, today `self.exact_memory` stays `None` and `read_tokens` never creates it (`cortex_v2.py:182-193,285-286`). New behavior: construct an empty channel of the requested kind and write into it (so a fresh dual store works).
* `save(path=None, companion=True) -> str`:
  1. `self.memory.save(path, meta={docs, next_doc_id, cortex, key_mode, sdr_k, channel:"gist", gate_threshold, alpha, k, temp})` — atomic tmp+replace.
  2. If `self.exact_memory` is not None and non-empty: save to `self.exact_memory_path` if set and not the primary path; else `<path stem>_exact.pt`. Never write into the primary path.
  3. If `self.span` is not None and has docs: save to `self.span_path` if set; else `<path stem>_span.pt`. Atomic.
  4. Write `<path>.manifest.json` **last** (tmp+replace): 
     ```json
     {"manifest_version": 1, "primary": {"path": "...", "kind": "episodic_memory", "rows": 160864,
       "key_mode": "sdr", "sdr_k": 64, "dim": 512, "next_doc_id": 41, "n_docs": 41, "sha256": "..."},
      "exact": {"path": "...", "kind": "episodic_memory", "rows": 318680, "key_mode": "sdr", "sdr_k": 64},
      "span": {"path": "...", "kind": "span_store_v4", "n_docs": 41, "tokens": 325688, "fingerprint": "9ccb5a81e3145821"},
      "gate_threshold": 0.5607, "span_len": 32, "min_suffix": 8, "saved": "<iso>"}
     ```
  5. Return `str(path)` (unchanged return type/chat usage `chat.py:671,915`).
* `save()` when `memory_path is None` still returns None (unchanged), except if channels exist and path is None → no-op as today.
* `read_tokens(ids, provenance=None, block=None, doc_id=None, span=True)`:
  - Pre-validate: doc_id not already in `self.docs`, `not in span.doc_tokens`, and (if exact exists) not present in exact doc ids; if any fails → raise `ValueError` **before** writing anything (atomic across channels).
  - Compute/cache `prev_doc_count` etc.; write gist + exact + `span.append_doc(doc_id, ids_list, meta)`; set docs meta once with `n_tokens` = read positions (gist semantics unchanged) and per-channel rows are derivable on load.
  - If span write fails, do not add `self.docs` entry and leave next_doc_id unchanged (best-effort rollback of in-RAM channels by truncating appended rows).
  - Return dict unchanged keys; add `"channels": {"gist": n, "exact": n or 0, "span": len(ids_list)}` (additive).
* `exact_recall(ids, h=None, prefer_doc=None) -> dict`: public, deterministic. Priority: (1) span channel match (when valid); (2) legacy hidden-exact path (`exact_memory`) with margin rule; (3) None. Returns `{"kind": "span"|"exact", "doc_id", "pos", "matched_len", "span", "sim", "verified": bool, "ambiguous": bool, "reason"}`. `reason` ∈ `{"ok","no_match","too_short","stale_fingerprint","ambiguous","no_channel"}` — one field that tests and `/own status` can assert on.
* `_exact_memory_match(h, ids=None)` kept as a compatibility shim: if `ids` is None, behaves exactly as today (hidden exact on `exact_memory`); returns a `(V,)` one-hot or None.
* Hidden-exact hardening in `query_probs`: add optional `return_stats` keys `topk_sims` (top up-to-8 sims) and `second_sim`; `exact` requires `max_sim ≥ exact_thresh` **and** (`max_sim − second_sim ≥ exact_margin`) **or** all tied rows on the same target token. With `exact_margin=0.0` behavior equals today for backward compatibility. Default for new chat configs: `exact_margin = 1/64` (one SDR bit step) — see §10 risk R6.
* `generate_text` integration (span stepping): keep signature; when `use_memory` and not `exact_span=False`:
  ```
  span_hit = self.exact_recall(cur, h, prefer_doc=gist_top_doc?)   # cheap suffix lookup, no scan, ~µs
  if span_hit and span_hit["kind"] == "span":
      emit tokens = span[:remaining_budget]; out += tokens; cur += tokens; continue
  else: existing exact-h / gist mixing path (with margin check)
  ```
  Deterministic span tokens bypass temperature/top_k (documented; `repetition_penalty` does not apply to verbatim spans). `self.last_trace` records `{"span_hits": n, "span_tokens": n, "exact_hidden": bool, "gist_used": bool}` reset per call — tests read it, chat ignores it.
* `ask`: unchanged flow; `generate_text` may append verbatim spans if the assembled prompt ends inside stored text; `confidence` gains optional `used_verbatim: bool`; `sources` unchanged. Guard: if span channel stale → no verbatim, existing behavior.
* `recall_text` (pattern completion via `memory.nearest`): unchanged in round 1 to limit surface; optional `use_span=False` later.

### 4.3 P3 — Storage hardening in `live.EpisodicMemory` (small, no format break for primary)

| Item | Current | Change | Invariant |
|---|---|---|---|
| SDR `sdr_k` authority | `want_k = sdr_k if sdr_k else stored_k` applied even when store is SDR (`live.py:308-314`) | If `stored_mode=="sdr"`: `mem.sdr_k = stored_k`; if caller requested a different `sdr_k`, keep stored and set `mem.meta["ignored_requested_sdr_k"]=want_k` (or raise when `strict=True`). Dense→SDR migration still uses requested `sdr_k`. | INV-2 |
| `keys_shape` | written from unpacked keys at save (`live.py:287`) but stale in `span50/span64` after row slicing | recompute in `save`; validate on `load` when version≥4; for v3 mismatch: repair + `meta["repairs"]` note (never silent) | INV-1 |
| surprise precision & pruning | uint8 before prune → ties inflate keep set (160,864 vs 159,360) | `prune_by_surprise(..., budget_mode="exact")`: rank by `surprises` then by row index; keep exactly `max(1, round(frac*N_d)`; store `surprises` as uint16 (`/65535`) or keep u8 but define budget on the quantized values. Prefer uint16 (2 B/row → +0.16 MB at 10×) so future pruning is reproducible from the saved store. | INV-11 |
| docs row accounting | `docs[d]["n_tokens"]` = tokens read, unchanged by pruning (7,967 vs 3,984) | save per-channel `rows` in docs meta at save: `docs[d]["rows"] = int((doc_ids==d).sum())`; keep `n_tokens` as "tokens read"; `pruning` meta records `frac`, `rows_before`, `rows_after`, `budget_mode`; `span50/span64` metadata fixed on rebuild, not by editing active files | INV-4 |
| `write` capacity | silent FIFO drop (`live.py:206-209`) | `overflow="raise"` default; `"drop_oldest"` explicit for streaming; when dropping, also prune `docs` entries with zero rows OR keep a `docs_trimmed` marker (documented: retrieval reads doc_ids present) | INV-3 |
| CPU key storage | fp32 unpacked keys on CPU (`live.py:167,318`) | new `cpu_keys="packed"` (default): keep `_packed` uint8 rows on CPU; `_sim_chunk` for packed: popcount of `q_packed & k_packed` via 256-byte LUT, chunked, `sim = overlap / k`; `nearest_index/topk_neighbors/query_probs` share the same `_sim_chunk` so all paths inherit. Keep `"fp16"` option for fast multi-row gate. GPU path unchanged (fp16 unpacked). | INV-10 |
| Multi-block append | `torch.cat` per 256-block call (measured 0.08 s/31 blocks, transient 2× store) | `read_tokens` collects per-block keys/vals/surp/dids and calls `memory.append_rows(...)` once per doc (one cat). Not a perf blocker; reduces peak fragmentation and failure window | — |
| `torch.load` | `weights_only=False` everywhere | v4 payloads should load with `weights_only=True` (only tensors + primitive dict/list) and docs stored as JSON string in a `meta_json` field. Keep a fallback `weights_only=False` for v3 only, with a warning. Test in round 2. | INV-12 |

### 4.4 P4 — OwnCortex / device footprint (runtime)

* `train_cortex.load_checkpoint` / `OwnCortex.__init__`: do **not** keep optimizer state on the compute device. Either `ck = torch.load(path, map_location="cpu")`, `ck.pop("optimizer", None)` before `self.ck = ck`, or set `self.ck = {"config": ck["config"], "step": ck.get("step"), "best_val": ck.get("best_val")}`. Measured reclaim: 269.6 MB optimizer (546.8 → ~277 MB allocated after cortex load; further ~108 MB unexplained overhead to be accounted in build, likely duplicate load buffers). This is outside the memory store but directly determines whether 10× dual chat fits the 4 GB card alongside a task cortex (`chat.py:565-577` constructs a second `OwnCortex`).
* Chat with 10× artifacts should default to gist + span (no v3 raw exact): estimated allocated ≈ 277 MB cortex + 165 MB gist + ≈30 MB activation ≈ 0.5 GB vs 1.05 GB today; keeping raw exact optional adds 326 MB (0.83 GB), still far under 4.29 GB, and peak during load stays below ~1.1 GB.
* Loading a 10× store on CPU: gist packed 10.3 MB + span 0.64 MB + index 3.8 MB ≈ 15 MB incremental vs current 329 MB (gist fp32) + 653 MB (raw fp32) ≈ 982 MB.

---

## 5. API summary (what changes, what stays)

| Symbol | Change | Compatibility |
|---|---|---|
| `live.EpisodicMemory.__init__` | new kw `overflow="raise"`, `cpu_keys="packed"` | positional signature unchanged |
| `live.EpisodicMemory.write` | raises on overflow by default | streaming callers must pass `overflow="drop_oldest"` (only `scale_memory_x10.py` relies on capacity; it sets `MAX_ITEMS=500,000` > max rows) |
| `live.EpisodicMemory.save/load` | version 4 payload; `keys_shape`/`rows` validated; SDR `sdr_k` authoritative; `weights_only`-safe | v3 loads as before; old readers ignore v4 additive keys |
| `cortex_v2.OwnBrain.__init__` | new kwargs `exact_margin`, `span_path`, `span_min_suffix`, `span_len`, `overflow`, `truncate`; `max_items=None` default = never shrink | existing positional/keyword calls unchanged; `chat.py:555-557` keeps working |
| `cortex_v2.OwnBrain.save` | persists all channels + manifest; atomic | returns `str(path)` as before |
| `cortex_v2.OwnBrain.read_tokens` | writes all channels, pre-validates doc_id; result adds `channels` key | old keys unchanged |
| `cortex_v2.OwnBrain.exact_recall` | NEW public method | — |
| `cortex_v2.OwnBrain._exact_memory_match` | optional `ids` arg; shim preserved | unchanged when called with `h` only |
| `cortex_v2.OwnBrain.generate_text` | optional `exact_span=True`; span stepping; `last_trace` | return type str unchanged |
| `cortex_v2.OwnBrain.ask` | confidence adds `used_verbatim` | additive |
| `span_store.SpanStore` | NEW module | — |
| `chat.py` | `OWN_SPAN` path; pass `span_path`; print channel rows + stale status; quit/`/own read` save covers all channels automatically | existing commands/behavior unchanged |
| `scale_memory_x10.py` / new `build_span_store.py` | new build script writes `episodic_memory_16k_x10_span.pt` + manifest; existing artifacts untouched | — |

New artifacts (proposed names; nothing overwritten):
* `cortex_v2/episodic_memory_16k_x10_span.pt` (≈1.0 MB, 40 docs) + `.manifest.json`
* `cortex_v2/episodic_memory_16k_span.pt` (≈0.1 MB, 4 docs) + `.manifest.json`
* Optional v4-rebuilt gist: `cortex_v2/episodic_memory_16k_x10_compressed_v4.pt` (kept separate; gate recalibration is Domain Scientist's call)

---

## 6. Invariants

| ID | Invariant | Enforcement / how tested |
|---|---|---|
| INV-1 | Row alignment: `keys.shape[0] == vals.numel() == doc_ids.numel() == surprises.numel()`; `keys_shape == [rows, dim]`; `dim % 8 == 0` or doc'd padding; version ∈ {3,4} | `EpisodicMemory.load(strict=True)` raises on v4 violations; tests assert after every save/load and after span30-style slices |
| INV-2 | `sdr_k` authority: stored SDR store loads with `mem.sdr_k == stored_k`; requested `sdr_k` only affects dense→sdr migration; `0 ≤ sim ≤ 1` for all queries | test loads `sdr_k=32` on k=64 store, asserts attr 64, `sim ≤ 1`, self-row 1.0 |
| INV-3 | No silent capacity loss: `max_items ≥ len(memory)` always for loaded stores; write raises unless `overflow="drop_oldest"`; after `read_tokens` on a loaded 10× store, `len == prev + n` | test B reproduces old 160,864→50,000; new build must assert 160,864+3 |
| INV-4 | Doc accounting: for every channel, `docs[d]["rows"]` equals stored row count; `next_doc_id > max(doc_ids ∪ docs keys)`; `len(docs)` consistent with doc ids present (or explicit `trimmed` list) | save/load roundtrip tests; prune test |
| INV-5 | Dual persistence: after `save()`, every non-empty channel exists with rows equal to in-RAM counts, manifest exists and lists them, `sha256` matches; reload through `memory_path` alone restores all channels; `save()` never writes a channel into another channel's path; files written tmp+replace | scratch roundtrip test F; crash-sim test (manifest written last; delete manifest → primary still loadable, channels explicit-arg only) |
| INV-6 | Fingerprint gate: span channel exposes `valid`; `valid` iff stored sha256(lora_loaded, checkpoint, lora) matches current cortex; when invalid, `exact_recall` returns `reason="stale_fingerprint"` and `generate_text` never emits verbatim | test with `OwnCortex(auto_lora=False)` vs LoRA-loaded and with a different checkpoint |
| INV-7 | Context stability: for any stored `(doc, p)` and any cue whose suffix (≥ `min_suffix` and ≤ `max_match`) equals `tokens[p-L+1..p]`, `match` returns `(doc, p)` and the span `tokens[p+1..p+S]`, independent of total cue length and of any prefix tokens before the match; identical result with 0/300/4096 prefix tokens | long-context eval; unit test reconstructed cue = junk + tokens[p-40..p] |
| INV-8 | Read completeness: for `len(ids) ≥ 2`, gist rows written = `len(ids) − 1` for any `block ∈ {64,128,256}` (boundary key kept); `len(ids) < 2` writes nothing and leaves `next_doc_id` unchanged; reading same ids twice creates a new doc_id; writing spans never changes gist rows | boundary tests at 2/3/256/257/258/7968 tokens |
| INV-9 | Exactness evidence: hidden-exact one-hot emitted only if `max_sim ≥ exact_sim_thresh` and (`max_sim − second_sim ≥ exact_margin` or all tied rows share the target val); no exact flag is emitted for ties with conflicting targets | duplicate-group test (191 conflicting groups at 10×); threshold boundary test on synthetic overlaps 62/63/64 |
| INV-10 | Device equivalence: `sim` from CPU packed popcount equals GPU fp16 unpacked matmul exactly (both are integer overlap / k; fp16 sums of 0/1 are exact up to 512); top-k indices equal using lowest-index tie-break | random 256-query parity test on 1× + 10×; assert max abs diff = 0 |
| INV-11 | Deterministic pruning: with `budget_mode="exact"`, keep count per doc = `max(1, round(frac * N_d))` exactly; ties broken by lower row index; `frac ≥ 1` removes nothing; reading/saving/loading/re-pruning is idempotent; meta records before/after | test prune(0.5) on 10× raw → total 159,360, per-doc all 3,984; prune(1.0) no-op; two runs byte-identical |
| INV-12 | Backward compatibility: active 1× artifacts load and produce identical outputs/config; old code paths (span50/span64, migrate, compress) keep working; old v3 stores load; v4 primary loads under unmodified `EpisodicMemory.load` (additive fields only); gist `surprise-50` content and gate numbers unchanged | run existing `span_prune_memory.py`/recall protocol against untouched artifacts; load with pristine code copy |
| INV-13 | Determinism/reproducibility: same cortex + same ids → bitwise-identical span payload; index build deterministic across runs; `SpanStore.match` tie-break deterministic | build twice, compare sha256 of payload tensors |

---

## 7. Footprint & performance at 1× and 10×

Measured (RTX 3050 Laptop 4.29 GB, `cuda` allocator; this run):

| Quantity | Measured |
|---|---|
| Model forward 256 tokens | 0.132 s |
| `memory_gate_value` (64 rows × 160,864 keys) | 0.189 s |
| Hidden exact match (318,680 keys, Q=1) | 0.050 s |
| Dual 10× load (comp gist + raw exact) | 0.34 s |
| GPU allocated after `OwnCortex` | 546.8 MB |
| GPU allocated after dual load | 1051.4 MB (reserved 1084.2 MB) |
| GPU peak during fwd + gate + exact + gen | 1157.1 MB |
| GPU append 31×256 at 160k | 0.08 s |
| CPU 10× raw load / keys / Q=1 nearest | 0.19 s / 652.7 MB / 18 ms |
| CPU packed scan 10× raw (Q=1) | 41 ms / 20.4 MB |

Projected after upgrade (10×):

| Item | Now | Proposed |
|---|---|---|
| Gist store disk / GPU | 11.44 MB / 165 MB | unchanged (165 MB) |
| Exact raw store disk / GPU | 22.32 MB / 326 MB | optional, unchanged if kept; default replaced |
| SpanStore disk | — | 0.64 MB tokens + 0.34 MB docs meta + ~0.02 MB tables ≈ **1.0 MB** |
| SpanStore RAM index | — | ~3.8 MB + ~16 MB transient at load (argsort) |
| SpanStore GPU | — | 0 MB |
| OwnCortex GPU | 547 MB | ~277 MB (optimizer released) |
| Dual 10× chat GPU (gist+span, incl. model) | — | est. **~0.45–0.5 GB** allocated |
| gist+raw+span (all three) | 1051 MB | est. **~0.8–0.9 GB** |
| CPU 10× gist+span incremental RSS | 982 MB (gist fp32 + raw fp32) | **~25–35 MB** (packed gist 10.3 MB + tokens 0.64 MB + index 3.8 MB) |
| Exact lookup per generation step | 0.05 s full scan (318k) | ~µs hash lookup; optional verify forward 0.13 s once per trigger |
| Read cost increase at 10× | 0 | none for span (token stream is the already-encoded `ids`); optional stride-`S` anchors would be `256/S`× |

At 1×: gist 1.14 MB unchanged; raw 2.23 MB replaceable by span ≈ 0.064 MB tokens + 0.034 MB docs meta ≈ 0.10 MB.

---

## 8. Alternatives considered (and why rejected as the primary)

| Option | Why not primary |
|---|---|
| A1 Fixed-stride anchor keys (stride `S`, one key per window end) + materialized spans | Exact match only at endpoints ≡ anchor positions (1/`S` of positions); read cost `256/S`× (4× at `S=64`); needs a new GPU pass per anchor row. Useful only as optional hidden verification; the token-suffix path strictly dominates for verbatim text. |
| A2 Query-time trim ensemble (try `r` shifts, recompute h over `256−r` tokens until aligned) | Correct (probe: `ids[256:400]` re-anchor → sim 1.0) but up to 255 extra forwards per read; no better than A1 if read costs are paid upfront. |
| A3 Overlapping-window read (blocks of 256 stride 64) | 4× forward compute for 40 books (1.27M tokens); still only covers stride-64 alignment; does not give multi-token spans. |
| A4 Keep 318k raw keys and add a token-suffix index only for anchoring queries | Still pays 22.3 MB / 326 MB GPU / 0.05 s per token scan and still suffers SDR collisions (191 conflicting duplicate groups at 10×); fixing exactness needs collision-proofing anyway. |
| A5 Materialized span array (`spans[M, S]` uint16 per anchor) instead of canonical stream | Duplicates data; fixed `S` truncates spans at boundaries; a 32-token materialization at 10k anchors is ≈0.64 MB — same cost as the canonical stream (0.64 MB) which supports arbitrary spans and per-doc text reconstruction. Rejected for the canonical stream. |

---

## 9. Edge cases and concrete test approach (18)

All tests run from a new `tests/`-style script (e.g. `eval_memory_v4.py --test-only`) against scratch copies; never against active files. "GPU" tests short (each < 60 s).

| # | Edge case | Why it matters here | Concrete test |
|---|---|---|---|
| E1 | Empty store(s): 0 rows gist, 0 docs span, empty exact | `SpanStore()` must answer `match` → None; `query_probs` returns zero probs, `exact` all False; `save/load` of empty payload; `generate_text` no crash | construct empty stores, call `exact_recall`, `generate_text(use_memory=True)`, `ask`; save/load roundtrip; assert `reason == "no_channel"/"no_match"` |
| E2 | Single-row / single-token stores: 1 episode, 1-token doc, 2-token doc | `write` with 1 row; `_unpack_bits` for N=1; span `len<min_suffix` must abstain; span near doc end returns shorter span with `end_of_doc` | build gist 1 row + span docs of 1, 2, 7, 12 tokens; assert match None below `min_suffix`, exact for 12-token doc; `nearest` shape checks |
| E3 | Read-length boundaries: 2, 3, 255, 256, 257, 258, 7968 tokens; `block` ∈ {64,128,256} | boundary key retention (`cortex_v2.py:271-279`); last short block; row counts | for each len: assert gist rows == len−1, span tokens == len, doc meta rows; repeat with each block size; assert keys differ when block changes (documented) |
| E4 | Reads shorter than suffix threshold (`min_suffix=8/12`) | short prefix recall (recall protocol samples j ∈ [1,240) → ~4.6% prompts < 12) must fall back cleanly | prefix recall by length bin: bins 1–7, 8–11, 12–63, 64–255; assert recall via fallback path vs baseline; report bins |
| E5 | Prompts > 256 (300, 512, 1024 tokens) ending at block boundary, mid-block, last tokens, with arbitrary unmatched prefix | core target | build cue = random-context(300/512/1024 from another doc) + `doc[:p+1]` for p ∈ {100,128,200,255,256,257,300,400,1000,7900}; `exact_recall` must return correct `(doc,p)`, span == gold; `generate_text` greedy must reproduce ≥32 gold tokens; baseline raw SDR recorded for contrast (expected 0 hits) |
| E6 | Ambiguous suffix: repeated boilerplate (max multiplicity 134 at L=8, 128 at L=16), same-suffix different docs; conflicting spans | false verbatim attribution | unit test with synthetic two-doc store sharing 8-gram but diverging after: assert `ambiguous=True, exact=False` when spans differ; with `prefer_doc`, picks preferred doc; deterministic across runs; run on real 8-gram with 134 occurrences in the 40 books |
| E7 | Duplicate SDR keys in hidden-exact path (191 conflicting groups at 10× raw) | wrong target token with `exact=True`; tie-break unspecified for `torch.topk/torch.max` | for each conflicting group, query h reconstructed from `key` by nearest search; assert new rule: either `exact=False` or returned val equals a val agreed by all tied rows with `second_sim` reported; assert `sim ≤ 1.0` |
| E8 | Threshold boundaries: hidden sims at 62/63/64 of 64 bits (0.96875 / 0.98438 / 1.0); `exact_sim_thresh=2.0` disable; `exact_margin=0` vs `1/64` | exact semantics + backward compat | synthetic store with controlled overlaps; `query_probs` exact flags; compare legacy vs new flags on same inputs; assert legacy identical when `exact_margin=0` |
| E9 | `sdr_k`/`key_mode` mismatch on load: `load(sdr_k=32)` on k=64 SDR; `load(key_mode="dense")` on SDR; dense→SDR migration with k=32 | wrong divisor → sims > 1 and false exact | probes A/E; assert `mem.sdr_k == 64`, `max(sim) <= 1.0`; migration store → rows have 32 ones; assert `errors` raised in strict mode |
| E10 | `max_items` override / overflow: default load of 10× comp then write 3 rows; explicit `max_items=50000` without `truncate`; `overflow="drop_oldest"` behavior and docs consistency | silent loss of 110k rows (probe B) | load 10× comp (or small fixture), write 3 rows: assert len+3 when new default; assert ValueError on oversize explicit cap; with drop_oldest assert len == cap, `doc_ids` present ⊂ docs, no dangling doc in `retrieve_sources` |
| E11 | Dual/triple save→reload: write 1 doc to gist+exact+span; `save()`; reload via primary only; assert all channels and docs restored; then reload with explicit paths; manifest missing (simulate) | core persistence bug (probe F) | scratch dir only; compare rows, docs tables, `next_doc_id`, `exact_memory_path`, `span_path`, `exact_status`; assert reload `exact_memory is not None` and rows == 119-ish |
| E12 | Post-load append: load 10× dual, read doc 41, save, reload; doc ids unique, `next_doc_id=41/42`, existing 40 docs untouched; saving again idempotent; span index sees new doc immediately | chat `/own read` on an existing store | fixture: copy 1× dual to scratch, load, read short text, save, reload; assert counts +41st doc tokens present in span; assert no duplicate keys reshuffle existing rows (first N rows unchanged) |
| E13 | Sparse/negative doc ids (−1 rows, gaps 0,5,39), doc_id > 32767 | int16 encoding boundary (`live.py:268-271`), verbatim mapping by doc_id | synthetic stores: -1 rows excluded from span and retrieval; doc_id=40000 forces long dtype and roundtrips; span doc keys string-mapped |
| E14 | Pruning budget/ties/metadata: 10× raw prune(0.5); prune(1.0) no-op; prune on empty and 1-row doc; keys_shape; docs n_tokens vs rows | current inflation 160,864 vs 159,360; stale keys_shape; span64 pruning None | assert per-doc rows exactly 3,984, total 159,360, docs rows updated, `pruning` meta recorded, idempotence under second prune(0.5), empty store returns same object |
| E15 | CPU/GPU parity & footprint: same store loaded on cuda and cpu; 256 random keys as queries; assert identical `idx`/`sims`/`exact`; guard rails: cpu packed ≤ 64 MB incremental, GPU dual ≤ 1.4 GB, GPU gist+span ≤ 0.9 GB | INV-10, budget margins | measure `torch.cuda.max_memory_allocated` and process RSS (`psutil`/`GetProcessMemoryInfo`) around load; equality with `torch.equal` on ints and `allclose(atol=1e-6)` on sims; skip GPU part if CUDA unavailable but run CPU part |
| E16 | Dtype round trips: surprises 0/0.5/1 → u8/u16 → load; vals 32767/32768; doc_ids ±32768/32769; dim 514 (not multiple of 8) packing; empty keys with int16 cast | silent precision loss and overflow casts | synthetic EpisodicMemory for each; save/load; assert ranges preserved within new tolerance (u16 ≤ 1/65535), dtypes promoted correctly; `_unpack_bits(_pack_bits(x), 514) == x` |
| E17 | Fingerprint/staleness: load span with base cortex vs LoRA cortex vs different checkpoint; then `generate_text` must not emit spans; gist still works; `/own status`-equivalent prints stale reason | stale verbatim overrides are a memorization hazard | build tiny span with cortex A (LoRA on); load with `OwnCortex(auto_lora=False)`; assert `exact_status.valid=False`, `generate_text` equals baseline no-span output, `last_trace.span_hits == 0`; restore LoRA → valid |
| E18 | Generation chaining & doc end: prompt at doc tail; span crossing doc end; `tokens` budget < span; `temperature>0`; `use_memory=False`; `exact_span=False`; repetition penalty; then `ask` sanity; unicode decode of spans equals `cortex.decode(tokens)` | output length, loops, API flags | for p near 7960 generate 40 tokens: assert first span truncated at doc end, then falls back (no loop, no repeat of trailing tokens beyond twice); assert `use_memory=False` gives zero spans; `tokens=3` emits exactly 3 |
| E19 | Corruption/validation: truncated file, wrong `kind`, tokens out of vocab, docs offset out of range, rows mismatch, manifest pointing to missing file, v3 file with stale `keys_shape` | must fail readable, not silently misbehave | mutate scratch copies; assert specific exception types/messages and `exact_status.reason`; v3 stale shape loads with repair note and correct len |
| E20 | Unseen-prompt false trigger: 2,000 random val suffixes at L ∈ {4,8,12,16,32}; chat-style template prompts ("Question: ...") | must not hallucinate verbatim continuations on held-out text | run the suffix probe on `val.bin`; assert false-trigger ≤ 0.1 % at default `min_suffix`; assert template prompts hit 0 spans |

(20 rows; requirement was ≥ 10.)

---

## 10. Test plan, acceptance criteria, and commands

**Commands the builder/verifier should run (read-only or scratch outputs):**

1. `python3.13 eval_memory_v4.py --test-only` — runs E1–E20 against scratch fixtures; prints pass/fail per case and writes `council/runs/<run>/test_memory_v4.json`.
2. `python3.13 build_span_store.py --tag 16k --books x10` (and `--tag 16k --books x1`) — builds `*_span.pt` + manifest from `cortex_v2/episodic_memory_16k_x10_raw.pt`'s token sources (`scale_memory_x10.tokens_for_book`); target < 5 s CPU, no GPU forwards.
3. Recall protocol (same as `span_prune_memory.recall_test`): 16 prompts × 4 docs, `gen=16`, seeds fixed; compare `surprise50 / span50 / raw / new-span` — expect new ≥ raw (`mean_top1 ≥ 0.291, exact ≥ 16/64`).
4. Long-context eval (new, `eval_memory_v4.py --long-context`): for each doc p ∈ {100, 200, 255, 256, 300, 400, 1000, 4000, 7900} with 300/512/1024-token lead-ins: `exact` expected 100 %, `mean_top1` 1.0; baseline raw expected 0 % exact.
5. `python3.13 compress_memory.py`-style cloze via `eval_on_cloze` with unchanged store and gate: 1× 36.46 %, 10× 35.42 % (baseline reproduced exactly; verbatim does not enter `continuation_logprob`).
6. Footprint: `_probe_mem.py`-style load report: assert dual 10× ≤ 1.1 GB (or gist+span ≤ 0.5 GB), CPU gist+span ≤ 64 MB incremental, disk span ≤ 1.2 MB.
7. `printf '/own status\n/own gen <stored passage first 20 tokens>\n/exit\n' | python3.13 chat.py` smoke (or the equivalent via direct `OwnBrain` calls if stdin differs) — confirm status line prints span rows + fingerprint valid, generation matches gold span, `/exit` saves manifest and no files overwritten unexpectedly (hash pre/post of active 1× artifacts must be unchanged if config points at 1×).
8. Regression: `sha256sum` of active 1× artifacts + `memory_gate_16k_compressed.json` before/after test run must be unchanged.

**Acceptance:** all INV-1..INV-13 tests pass; E1–E20 pass on CPU and the CUDA subset; recall and long-context thresholds met; cloze numbers unchanged; footprint bounds met; no active artifact modified.

---

## 11. Risks/unknowns and what evidence would change my mind

| # | Risk / unknown | Evidence that would change the proposal |
|---|---|---|
| R1 | **Verbatim channel is token-level retrieval, not a neural representation.** A reviewer may argue exact recall should require the cortex hidden state to confirm the match (otherwise the metric is an n-gram lookup). | If council requires neural confirmation, keep optional anchor keys at stride `S` (0.31 MB at 10×, `S=64`) and a verification forward per trigger (~0.13 s GPU, measured) comparing re-anchored `h` to the anchor key with `sim==1.0`; then exact recall cost = 1 forward per span, still no 22 MB channel. If that fails the "≤ 0.5 GB chat" or latency target, fall back to fingerprint-only. |
| R2 | Fingerprint hashing 404 MB checkpoint adds ~0.3 s and couples to file bytes (checkpoint re-serialized but semantically equal → false stale). | If re-serialized checkpoints must stay valid, fingerprint `sorted(state_dict name, dtype, sha256(bytes))` (cost similar) or config+step+LoRA hashes; measure and pick in build. |
| R3 | SDR k=64 collisions at 10× (191 conflicting duplicate groups) make hidden-exact ambiguous; margin rule `1/64` may cut aligned exact recall below 16/16. | If margin gating drops prefix recall, compare against k=128 exact-channel keys (+16 B/row at 10×: 5 MB) or a 64-bit secondary code from ranks 65–128; adopt whichever gives 0 conflicting groups and keeps recall. Evidence needed: duplicate-group + recall table. |
| R4 | Suffix-length trade-off: default `min_suffix=8` has 0.05 % val false triggers (1/2000) and 1.19 % non-unique 8-grams; `12` removes measured false triggers but drops recall on very short prefixes (fallback path only). | If a larger val sample shows > 0.1 % triggers at 8 or chat smoke shows unwanted continuation, raise default to 12 and rely on fallback hidden path for 8–11-token cues. |
| R5 | Cloze/gating metrics could shift if future wiring lets verbatim participate in candidate scoring. | Current design keeps `continuation_logprob` gist-only; if integrator wires verbatim into scoring, require a re-baselined cloze table for 1× and 10× and a decision by Domain Scientist. |
| R6 | `max_items=None` default changes behavior for callers that relied on the 50k cap (none found for OwnBrain; `scale_memory_x10.py` passes 500,000 explicitly). | If any script relies on silent capping, add explicit `max_items` there; search `OwnBrain(` call sites before finalizing. |
| R7 | CPU packed popcount for multi-row gate (Q=64) ≈ 2.6 s projected (41 ms × 64) — too slow for interactive CPU chat. | If CPU chat is a requirement, keep `cpu_keys="fp16"` (≤ 326 MB) for gate rows or reduce `max_positions` on CPU; benchmark before choosing default. Not measured for Q=64 yet. |
| R8 | Pruning budget fix changes x10 compressed to 159,360 rows; existing gate `.5607` was calibrated on 160,864 (ties included). Rebuilding the active gist would require gate recalibration. | Recommended: do not rebuild active gist in this upgrade; verify gate on v4 copy. If Domain Scientist wants rebuilt gist, recalibrate gate + rerun `gate_scale_tests`. |
| R9 | `torch.load(weights_only=True)` may reject current `meta` (dict with primitives) in some torch builds; docs `text` is large, so storing meta as JSON string is proposed. | Test on torch 2.14.1; if `weights_only=True` fails, keep `weights_only=False` for v3 and require JSON `meta_json` for v4 only. |
| R10 | SpanStore index size/time at 10×/100× (100× → 3.2M tokens, ~40 MB index, ~0.5 s argsort at load). | Acceptable for 10×; if 100× becomes a target, persist a compact mmap-able sorted index or use int32 hash. |
| R11 | Token cache quirk: `corpus_v2/memory_x10_tokens/pg*.npy` are raw `uint16.tofile()` buffers (15,936 B), not `np.save` files, so `np.load` misparses them. Future builders must use `np.fromfile(dtype=np.uint16)`. | Not a bug in the store; documented here so builder scripts do not repeat the mistake. If we standardize the cache in the build round, it's a separate tiny change. |
| R12 | The `exact` path override in `generate_text` is an uncalibrated policy: verbatim spans bypass temperature/top_k and repetition penalty. | If council wants stochastic generation to remain sampled, gate spans behind `exact_policy="greedy_only"` (only when `temperature<=0`) or annotate; measure chat behavior either way. |
| R13 | Fingerprint check does not cover tokenizer changes (vocab must match; `OwnCortex` enforces tokenizer vocab == model vocab at init, `cortex_v2.py:81-82`). | If a tokenizer file is replaced with same vocab but different merges, store tokens are still ids; decode via new tokenizer would differ. Include tokenizer file sha256 in fingerprint. |
| R14 | `OwnCortex` memory overhead above model+optimizer (546.8 − 168.3 − 269.6 ≈ 109 MB) is unexplained; fixing `self.ck` may reclaim only 270 MB. | Build round should print `torch.cuda.memory_allocated()` at each init step and attribute the remainder; if it is LoRA or duplicate load buffers, add cleanup. |

---

## 12. Open questions for other roles

* **Domain Scientist:** (a) minimum exact cue length vs. false-trigger (R4, 0.05 % at L=8 / 0 % at L=12 on val); (b) accept `exact_margin=1/64` for hidden-exact or prefer `sdr_k=128`/secondary hash (R3); (c) is a 159,360-row v4 rebuild desired or should active gist stay at 160,864 with frozen gate (R8)?
* **Systems Architect:** manifest naming/placement (sibling `.manifest.json` vs inside payload meta), whether `save()` should auto-discover channels from manifest or require explicit paths, and whether `OwnBrain.save()` should return the manifest path or keep returning the primary path (propose keep primary path for chat compatibility).
* **Adversarial Reviewer:** try to falsify INV-7 with repeated boilerplate and with a cue shorter than `min_suffix`; try a 10× dual save/reload after loading a store whose exact channel has fresher rows than the primary; try `doc_id` collisions between manifest channels and directly loaded `exact_memory_path`.

---

## 13. Reproduction appendix (exact probe outputs)

`_probe_cpu_stdout.txt` (key lines):

```
A_sdr_k_requested32_loaded_attr: 32   A_row_ones_mean: 64.0
B_len_before: 160864 -> B_len_after_3row_write: 50000 ; B_docs_meta_count_after_drop: 40 ; present doc ids: 14
C_span50_keys_shape_field: [31868, 512] ; C_span50_keys_actual: [15936, 64] ; C_span64_meta_pruning: null
D_roundtrip_reload: keys_equal true, surp_maxdiff 0.0, 40 docs carried
```

`_probe_save_stdout.txt`:

```
F_read: n=119 primary=119 exact=119 ; F_files_after_save: ["_probe_own_save.pt"]
F_reload_primary_len: 119 ; F_reload_exact_len: null ; F_exact_meta_docs_before_save: 0
G: 160864 rows, 160269 unique packed keys (595 duplicate rows)
H: 31x256 appends to 160k store: 0.08 s
I: cpu x10 raw load 0.19 s, keys float32 652.7 MB, nearest 1q 18 ms
```

`_probe_mem_out.json` (key lines):

```
cortex_load_s 0.72, cortex_loaded_mem_after.alloc_MB 546.8
dual_load_s 0.34, dual_mem_after_load.alloc_MB 1051.4, reserved 1084.2
primary_max_items_attr 50000, exact_max_items_attr 500000
fwd_256_s 0.132, gate_s 0.189, exact_match_s 0.05
alignment_scan_raw_x10: aligned_len128 1.0/6247==gold; aligned_len256 1.0/198==gold;
  shift1 0.7656; mid 0.9062; aligned_start256_len128 1.0/991==gold; aligned_start256_len144 1.0/14545==gold
long_prompt_naive_tail_exact false (0.9375); long_prompt_reanchored_exact true (1.0, 14545==gold)
final_mem.peak_MB 1157.1
```

Suffix-index probe (terminal, 40-book corpus 318,720 tokens; val 2,184,881 tokens; 2,000 probes each):

```
L= 4  val_suffix_present 0.0675
L= 8  frac_pos_unique 0.9881  max_mult 134  val_suffix_present 0.0005
L=12  frac_pos_unique 0.9930  max_mult 130  val_suffix_present 0.0000
L=16  frac_pos_unique 0.9941  max_mult 128  val_suffix_present 0.0000
L=24  frac_pos_unique 0.9949  max_mult 122  val_suffix_present 0.0000
L=32  frac_pos_unique 0.9953  max_mult 118  val_suffix_present 0.0000
```

No source file was modified. Scratch file `_probe_own_save.pt` was removed after the probe; scratch temp stores in `_probe_cpu.py`/`_probe_save.py` were written under `%TEMP%` and deleted.
