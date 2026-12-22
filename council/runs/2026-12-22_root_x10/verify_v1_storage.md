# V1 — Adversarial Verification: Storage, Cache & Serialization

**Role:** Adversarial Verifier V1 (Storage & Serialization)
**Run:** `council/runs/2026-12-22_root_x10/` — Round 1 audit (baseline + expected Phase 0), pre-BUILD
**Date:** 2026-12-22 ~19:05–19:25 local
**Scope:** capacity/`max_items`, loader capacity, exact-channel persistence, atomic save + manifest, cache `tofile`/`np.load` legacy compatibility, duplicate `doc_id`, chunk-resume idempotence, `span_prune` doc coverage, prune budget/ties, docs metadata, empty/1-row stores, path aliasing.
**Constraints honored:** no source edits, no GPU jobs, read-only probes on repo artifacts (all writes under scratch).

## 0. Method and snapshots

- **Baseline** = `git archive HEAD` (5b90a86) extracted to scratch: `live.py` 4e971863…, `cortex_v2.py` 20e82816…, `compress_memory.py` 3e09a988…, `scale_memory_x10.py` e3850773…, `span_prune_memory.py` 7605f6e5…, `chat.py` 124b10bc…. All baseline probes import from that snapshot; repo artifacts read from the live tree.
- **In-flight Phase 0** (the sole builder was editing concurrently) snapshot at audit time:
  `live.py 707337d73bc7`, `cortex_v2.py cb8c4957da8c`, `compress_memory.py 149440e8e11f`, `scale_memory_x10.py 4921e908718e`, `span_prune_memory.py 5cd21aeb84a1`, `chat.py 9e6f33c41174`.
  In-flight results are **provisional** — `cortex_v2.py` changed twice during the audit (524ab0c2 → cb8c4957 → 19:14). I will re-run everything against `BUILD.md`'s committed state in Round 2; do not treat in-flight pass/fail as final.
- **Probe scripts + raw logs** are saved in this run dir as `_v1_probe_*.py` and `_v1_*.log` / `_v1_stores.json`. To re-run baseline probes:
  ```bash
  mkdir -p "$SCRATCH/baseline" && git -C <repo> archive HEAD | tar -x -C "$SCRATCH/baseline"
  cd "$SCRATCH" && V1_ROOT="$SCRATCH/baseline" python3.13 _v1_probe_mem.py
  cd "$SCRATCH" && V1_ROOT="$SCRATCH/baseline" python3.13 _v1_probe_brain.py   # stub cortex, CPU
  cd "$SCRATCH" && python3.13 _v1_probe_real.py     # imports baseline code, reads real artifacts
  cd "$SCRATCH" && python3.13 _v1_probe_misc.py
  cd "$SCRATCH" && python3.13 _v1_probe_inflight.py # current working copy (builder snapshot)
  cd "$SCRATCH" && python3.13 _v1_probe_followup.py
  ```
  Scripts create their own `v1work*/` dirs under cwd; nothing in the repo is written. (The in-flight probes use a 32/512-dim stub cortex — no model load, no GPU.)

**Verdict up front.** Baseline violates essentially every storage invariant in the brief. The in-flight Phase 0 code fixes the headline F1 drop, single-file atomicity, duplicate `doc_id`, the cache crash and `span_prune`'s `range(4)` — but I found **7 hard vetoes still open**, including two *new* regressions introduced by the in-flight fixes (saved capacity wiped to `None`; `keys_shape` written with the packed width). Not mergeable as it stands.

## 1. Ranked findings

Legend: **Base** = git HEAD evidence, **In-flight** = builder snapshot verdict. Severity is for merge-blocking.

| # | Sev | Finding | Base | In-flight |
|---|---|---|---|---|
| V1-01 | CRIT-1 | Capacity: loader overrides saved cap; 10× store silently drops 110,864 rows on first write; now saved cap is wiped to `None` instead | FAIL | **FAIL (new)** |
| V1-02 | CRIT-1 | Empty (0-row) SDR store saves OK then **cannot be loaded** (`_unpack_bits` reshape) — kills empty primary and empty exact channel | FAIL | **FAIL** |
| V1-03 | CRIT-1 | `chat.py` `/save`, `/own read`, exit rewrite the active 1× benchmark store in place; now also create `.exact.pt` + `.manifest.json` and rewrite its `max_items` 50,000→500,000 | FAIL | **FAIL** |
| V1-04 | CRIT-1 | Existing non-empty store that fails validation (dim mismatch, typo'd/missing path) yields a silent empty brain; next `save()` overwrites the source with 0 rows | FAIL | **FAIL** |
| V1-05 | HIGH | Stored `sdr_k` not authoritative: k=32 store loaded at default k=64 → self-sim 0.5, `exact=False` for all rows | FAIL | **FAIL** |
| V1-06 | HIGH | Prune tie inflation: uniform / two-valued surprise keeps **100%** of rows (expected 50%); real 10× store +1,504 rows over budget; per-doc 3984–4149 vs 3984; empty store returns the *same object* | FAIL | **FAIL** |
| V1-07 | HIGH | Manifest staleness policy: stale primary (sha mismatch) is still paired with exact channel from the old manifest (mixed generations) | n/a | **FAIL** |
| V1-08 | HIGH | Partial commit: manifest JSON is serialized only after primary+exact are written; a non-JSON value in docs raises after the primary is replaced (new primary + old/absent manifest) | n/a | **FAIL** |
| V1-09 | HIGH | Non-atomic per-doc writes: mid-doc failure leaves orphan rows (no docs entry); `replace_doc=True` drops the old rows first → doc destroyed on failure or on `<2` tokens; `block=1` silently writes 0 rows | FAIL | **FAIL** |
| V1-10 | HIGH | `span_prune_memory.py` fixed `range(4)` but now writes `keys_shape = [rows, packed_width]` (e.g. 64) instead of `[rows, dim]` (512) | FAIL | **FAIL (new)** |
| V1-11 | MED-HIGH | Token-cache validation: short legacy (500 tok), short `.npy` (500), and out-of-vocab values (30,000 ≥ V=16,384) are all accepted silently | FAIL | **FAIL** |
| V1-12 | MED | docs metadata: `n_tokens` (7,967) ≠ kept rows (4,024) after prune; no per-channel `rows`; duplicate read overwrote `n_tokens` downward | FAIL | **FAIL** |
| V1-13 | MED | Load-time validation missing: `vals ≥ V` loads then crashes at query (`IndexError`); `keys.rows=12` vs `vals.rows=8` loads then crashes in `query_probs`; stale `keys_shape` accepted | FAIL | **FAIL** |
| V1-14 | MED | Missing `memory_path` (typo / wrong cwd; chat uses relative paths) silently creates an empty brain; later save creates a new store at that path | FAIL | **FAIL** |
| V1-15 | MED | Format version still `3` despite new `overflow` key and nullable `max_items`; old loader raises `TypeError: int(None)` on new payloads | n/a | **warn** |
| V1-16 | LOW-MED | Manifest duplicates full `docs` text (36 KB now, ~8 MB at 1000 docs), embeds wall-clock `created` (manifest never byte-idempotent), stores absolute paths, and silently lets primary docs win over manifest docs | n/a | warn |
| V1-17 | LOW | Atomic save: fsync file but not parent dir; no retry if Windows `os.replace` hits a reader-held target; hard-crash leaves `.<name>.tmp.<pid>.<uuid>` with no GC | FAIL | partial |
| V1-18 | LOW | Alias guards use `resolve()`: same/upper-case paths raise correctly (verified), but hardlinks/junctions/8.3 names and a primary path that equals a *sidecar* name (`X.exact.pt`) are unchecked; sidecar targets are not checked against benchmark artifacts | FAIL | partial |
| V1-19 | LOW | Empty exact channel (SDR) is dropped at load (`exact_memory=None`, one warning) so `read_tokens` never writes to it and `save()` emits `exact: null`; a 0-row dense exact would be written as a 0-row sidecar that later loads silently as an empty channel | n/a | partial |
| V1-20 | LOW | `scale_memory_x10` resume skips a doc that has rows but no docs entry (cannot repair a crashed doc); finalize checks doc presence only, not rows-per-doc; gate/results JSON writes stay non-atomic (`scale_memory_x10.py:143`) | FAIL | partial |

### V1-01 — Capacity (CRIT-1)

**Baseline (verified on the real 10× store).** `cortex_v2.py:126` defaults `max_items=50000`; `cortex_v2.py:166` assigns `mem.max_items = max_items` unconditionally over the saved 500,000; `live.py:206-209` FIFO-drops. Probe `_v1_probe_real.py` (stub d=512 cortex, CPU, 0.3 s):
```
[H_baseline_x10] rows=160864 max_items=50000 docs=40 loaded=True rows_per_doc_minmax=(3984, 4149)
[H_baseline_after_write] rows=50000 docs_meta=41 docs_in_rows=14 n_missing_docs=27 missing_head=[0,1,2,3,4] dropped=110864
```
Synthetic variant (`_v1_probe_brain.py` case A): saved `max_items=100000`, 60,000 rows → loaded `max_items=50000` → 3-row write drops 10,000 rows; `save()` persists 50,000. Case A2: `max_items=10` on a 500-row store → first write truncates to 10. 1× chat defaults leave only 34,064 rows of headroom (`H3_headroom_1x`): ~11 `/own read`s on the 1× store then silent FIFO, and the exact channel (31,868/50,000) silently drops oldest verbatim rows independently, so gist/exact `doc_ids` diverge (`_v1_probe_misc.py` `channel_capacity_drift`: primary keeps docs 1–4, exact keeps 3–4).

**In-flight.** `live.py:237-239` now raises `OverflowError` by default and `drop_oldest` is opt-in — good. But `cortex_v2.py:98-113` `_respect_capacity`:
```python
if requested is None:
    eff = None                      # <-- discards the saved cap (100000 -> unbounded)
...
eff = None if saved is None else max(saved, req)   # <-- request ignored on unbounded store
```
Measured (`_v1_probe_inflight.py` P1):
```
[P1_cap_saved_100k_default_none] saved_cap=100000 loaded_max_items=None
[P1b_request_cap_on_unbounded] requested=500 loaded_max_items=None rows=50
[P1c_request_lower_than_saved] requested=10 saved=50000 effective=50000
```
So with the new default `max_items=None`, loading a capped store **removes** its cap (unbounded growth → RAM/VRAM blow-up; no OverflowError possible), and a caller cannot impose a cap on an uncapped store. `_respect_capacity` needs: `None` ⇒ keep `saved` (or `max(saved, len)`); explicit finite ⇒ `max(saved or 0, len(mem), req)`; store the origin in meta; a `truncate=True` flag is the only way to lower. Also `chat.py:57` `OWN_MAX_ITEMS=500_000` raises the 1× benchmark store's persisted cap on every chat save (P12b `primary_max_items_after=500000`).

### V1-02 — Empty SDR store is unwritable-to-loadable (CRIT-1)

`live.py:163-168` (`_unpack_bits`, baseline `:138-141`) does `.reshape(packed.shape[0], -1)`; for 0 rows this is ambiguous. `EpisodicMemory.save` succeeds (`keys` = uint8 `[0, dim/8]`); `load` raises.
```
[P2_empty_sdr]  load_error=RuntimeError: cannot reshape tensor of 0 elements into shape [0, -1] ...
[P2c_reload_empty_brain] reload_error=RuntimeError: cannot reshape tensor of 0 elements ...
[P11b2_empty_exact_file] exact_memory_is_none=True warnings=['exact channel load failed: RuntimeError ...']
```
Empty **dense** saves/loads fine (`roundtrip_empty_dense rows_out=0`). Consequences: an emptied store is a bricked file; a 0-row exact channel file can never be loaded (so "empty exact channel writable" is still unmet — `exact_memory` silently becomes `None` with one warning, `read_tokens` stops writing exact, and `P11b4` reloads with `exact: none` and no warning; see V1-19). Fix: `if packed.shape[0] == 0: return packed.new_zeros((0, out_dim), dtype=dtype)` plus a load test for both modes; report a distinct `channel_status` reason for "empty channel" vs "missing".

### V1-03 — Benchmark artifacts are still chat-writable (CRIT-1)

`chat.py:46-48` `OWN_MEM` = `cortex_v2/episodic_memory_16k_compressed.pt`; `chat.py:557` loads it; `chat.py:688`, `:932`, `:1503` call `save(OWN_MEM)` on `/save`, `/own read`, and **exit**. Probe P12 used copies of the real 1× artifacts:
```
[P12b_before] primary_rows=15936 primary_cap=500000 exact_rows=31868 exact_path=...copy_sleepraw.pt
[P12b_after_save] primary_sha_changed=True exact_source_unchanged=True primary_max_items_after=500000
  files=['copy_compressed.pt','copy_compressed.pt.exact.pt','copy_compressed.pt.manifest.json','copy_sleepraw.pt']
  sidecar_rows=31868 manifest=True
```
Merely loading the own brain and quitting rewrites the benchmark gist store (new sha, capacity field changed), adds an 11 MB `.exact.pt` copy and a manifest. DECISIONS 0a says "never mutates benchmark artifacts"; Phase 2 defers the session store. Either move the session-store change into Phase 0 or make `save()` refuse (or write a `.session.pt` copy) when the target is a registered benchmark artifact. Add a sha256 allowlist test (V1-T03).

### V1-04 — Silent empty brain on a non-empty store that fails validation, then clobber (CRIT-1)

`cortex_v2.py:258` only *checks* `mem.keys.shape[1] == cortex.d` and otherwise leaves the default empty memory; there is no `else` and no warning (in-flight `load_warnings=[]`, `channel_status={'gist':'empty','exact':'none','manifest':'absent'}` for a 16-dim store on a 32-dim cortex — P4). `save(pdm)` then wrote a 0-row, 32-dim store over the 16-dim, 30-row source (`P4b_dim_mismatch_clobber rows_after=0 dim_after=32 docs_after=0`). Same silent path for a missing/typo'd `memory_path` (P4 `loaded=False`; `H_x10_load rows=0` when the path was wrong). Corrupt file: `torch.load` raises `UnpicklingError: pickle data was truncated` with no path in the message (`_v1_probe_mem.py non_atomic_save`), and `OwnBrain.__init__` is not wrapped. Required: loud, path-naming error (or at minimum `load_warnings` + `channel_status['gist']='failed:…'` and a hard refusal to save over a path that failed validation). This is a data-loss path, not a nicety.

### V1-05 — `sdr_k` authority (HIGH)

`live.py:361` (baseline `:311`): `want_k = int(sdr_k) if sdr_k else stored_k` still overrides the stored value for SDR stores. Probe `_v1_probe_inflight.py` P3 (store saved k=32, `OwnBrain` default sdr_k=64):
```
[P3_sdr_k_authority] stored_k=32 brain_sdr_k=64 mem_sdr_k=64 self_sims=[0.5,...] exact_frac=0.0
```
Baseline `_v1_probe_misc.py`: k=8 store loaded at k=64 → max_sim 0.125, `exact_frac=0.0`. Self-query must be 1.0 with `exact=True`. Also dense→SDR migration rewrites the source in place if the caller saves back to the same path (`dense_to_sdr_overwrite`), and a later load with another `sdr_k` silently reinterprets the codes. Fix: if `stored_mode=="sdr"`, `want_k = stored_k` (record `ignored_sdr_k` or raise with `strict`); dense migration should refuse in-place save or write to a new path.

### V1-06 — Prune budget and ties (HIGH; veto for any "exact budget" claim)

`compress_memory.py:45,49-50` (baseline, unchanged in-flight): `thr = kthvalue(...)`, `keep = s >= thr` → ties above the k-th value all survive; u8-quantised surprises have only 2–256 distinct values. Measured (`_v1_probe_inflight.py` P6, current code):
```
[P6_prune_uniform]  n_in=4000 expected=2000 kept=4000 frac=1.0
[P6b_prune_two_value] n_in=4000 kept=4000 expected=2000 overshoot=2000
[P6c_prune_empty] same_object=True cap=777
```
Real 10× store (baseline artifact `cortex_v2/episodic_memory_16k_x10_compressed.pt`): per-doc kept 3,984–4,149 vs budget 3,984; total 160,864 vs 159,360 (+1,504, +0.94%); 34 unique surprise values in [0.8706, 1.0]. `episodic_memory_16k_compressed.pt` has 16 unique values in [0.9412, 1.0]; `8k_compressed` has **2** unique values → re-pruning it at 0.5 would keep ~100% (`_v1_probe_misc.py` legacy rows). Also `k = max(1, round(frac*n))` uses banker's rounding: doc sizes 1/3/5/7/9/11 → kept 1,2,2,4,4,6 → fractions 1.00, .67, .40, .57, .44, .55 (`prune_odd_docs`). In-flight fixed capacity inheritance (`cap = max(src, max_items)`), not ties/rounding. Fix: rank by `(surprise desc, row_index asc)` and take exactly `k`; define `k = ceil` or `round-half-up` per doc and record `rows_before/after`; return a copy for the empty case. In-flight also still emits `pruned.episodes = 160,864` with no `pruning` accounting (`scale_memory_x10.py:121-126`).

### V1-07 — Manifest staleness is detected but not enforced (HIGH)

`cortex_v2.py:284-289` warns `manifest stale: primary sha256 mismatch` and continues to the exact section at `:314-332`, which loads the exact channel whenever *its* sha matches the old manifest. Probe (`_v1_probe_followup.py` P9b2; exact matches manifest, primary replaced by a 30-row 2-doc generation):
```
[P9b2_stale_primary] manifest_status=stale primary_rows=30 primary_docs=[0,1]
  exact_loaded=True exact_rows=20 exact_docs=[0]
```
New primary paired with an old exact channel: recalls/sources can disagree with the exact rows, doc ids diverge, and `save()` will then re-bless the mix under a fresh manifest. Policy needed: if `channel_status['manifest']=='stale'`, do **not** wire manifest companion channels (or refuse to load with an explicit override flag), and never let a stale session `save()` without an explicit `accept_mixed_generation=True`. Exact sha mismatch is already handled correctly (`P9b3`: exact dropped with warning).

### V1-08 — Save is not a transaction and validates JSON too late (HIGH)

`cortex_v2.py:422-516`: primary `self.memory.save` at ~:457, exact at ~:466, then `_atomic_write_json(manifest, ...)` at :514. `json.dump` of `self.docs` fails on any non-JSON value (e.g. a `Path` in provenance). Probe P9:
```
[P9_nonjson_docs] save_error=TypeError: Object of type WindowsPath is not JSON serializable
  primary_exists=True primary_rows=18 manifest_exists=False
```
Result: primary replaced (new generation), manifest absent/old → exactly the stale mix V1-07 can't distinguish. Build and JSON-validate the whole manifest (with `default=str` or explicit coercion + a round-trip `json.loads` check of `docs`) **before** writing any channel; write channels, then manifest last (already done); if a later channel write raises, the manifest stays old and readers must treat mismatch as untrusted (V1-07). Multi-file atomicity is impossible, so the detection policy *is* the correctness guarantee — make it strict.

### V1-09 — Per-doc atomicity, `replace_doc` data loss, `block=1` (HIGH)

`cortex_v2.py:567-571` drops old rows before the read; `:576-604` writes block-by-block; `:606-611` records docs only on success. Probes (`_v1_probe_inflight.py` P10, stub cortex, `ctx=8`):
```
[P10_replace_short_read] rows_before=18 rows_after=0 n=0 docs=0      # replace_doc=True with 1-token ids deletes the doc
[P10b_block1] rows=0 n=0                                             # block=1 accepted, silently stores nothing
[P10c_mid_doc_fail] rows_written=8 docs=0 doc_ids=[2] next_doc_id=0  # orphan rows, no docs entry
[P10d_replace_mid_fail] rows_before=28 rows_after=8 docs=0 doc_in_rows=True next_doc_id=1  # old doc destroyed, partial new rows
```
Baseline had the same orphan behavior (no orphan-rollback). Requirements: validate `block >= 2` (or reject `block==1`); compute all rows for a doc first, then append once (also fixes the O(N²) `torch.cat`: 38.8 ms per 256-row write at 160k rows on CPU, ~48 s extrapolated for 318k rows — `write_cost_160k`), and only then mutate `docs`/`next_doc_id`; for `replace_doc=True`, compute before dropping (two-phase swap) or restore on failure. Note `_row_count_for` is exact: 60/60 (n_ids, block) combinations matched actual rows (`_v1_rowcount.log`), so the capacity pre-check is sound.

### V1-10 — `span_prune_memory.py` (HIGH, new regression)

Baseline `:50` `for d in range(4)` on the 10× raw store keeps 15,936 of 318,680 rows (5.0%) and only docs 0–3 (verified by replaying the selection on `cortex_v2/episodic_memory_16k_x10_raw.pt`). In-flight `:55` iterates `doc_list` (fixed) but `:80-81`:
```python
if out.get("keys_packed") or "keys_shape" in out:
    out["keys_shape"] = [int(out["keys"].shape[0]), int(out["keys"].shape[1])]
```
For packed SDR keys, `keys.shape[1]` is the **packed** width (64), not `dim` (512). Probe P7 (1× raw → scratch):
```
[P7_span_build] rows=15936 docs=4 keys_shape=[15936, 64] keys_tensor_shape=[15936, 64] dim=512 packed=True
```
The baseline artifacts `episodic_memory_16k_span50.pt`/`span64.pt` had a stale but dimensionally-correct `[31868, 512]`; the new code produces `[15936, 64]`, which any dim-validating load would reject. Correct form: `[rows, int(out["dim"])]`. Also `run_stats([])` raises `ValueError: max() iterable argument is empty` (verified) — guard empty docs if pruning can drop a whole doc; block rounding is half-even (`block n=3→2, 5→2, 7→4`, i.e. 67%/40%/57%). Atomic tmp+replace write at `:83-91` is good; `keys_shape` recompute must use `dim`.

### V1-11 — Token cache legacy/validation (MED-HIGH)

Baseline `scale_memory_x10.py:61` `np.load(cache)` on a 15,936-byte raw buffer (header-less, `b'3\x00\x80\x01...'`) → `ValueError: This file contains pickled (object) data…` (`_v1_probe_stores.py`). All 24 raw-clean books (indices 16–39) have such caches; any resume that reaches them crashes. In-flight `load_token_cache` (np.magic sniff → `np.fromfile` → atomic rewrite) fixes the crash, but accepts:
```
[P8_legacy_short] legacy_tokens=500 accepted=True len=500 rewritten_npy=True
[P8_npy_short] tokens=500 accepted=True len=500
[P8_npy_out_of_vocab] max_val=30000 vocab=16384 accepted=True max_returned=30000
```
A truncated cache silently becomes a short book (finalize only checks doc presence); ids ≥ vocab become an embedding crash later. Requirements: read with `allow_pickle=False`; validate `ndim==1`, `size == TOKENS_PER_BOOK` (or documented `>= min_tokens`, recorded in the doc meta), `max < V`, dtype cast with range check; on any failure re-encode from raw; atomic tmp+replace (done); keep a read-only mode for verification so a probe doesn't mutate `corpus_v2/memory_x10_tokens/`. Note migration rewrites legacy files in place (`P8 rewritten_npy=True`) — acceptable for the builder, but it must be announced in BUILD.md.

### V1-12 — docs metadata consistency (MED)

Real 10× compressed store (`_v1_probe_stores2.py` / inline check): `docs[0]["n_tokens"]=7967`, actual rows for doc 0 = 4024; all 40 docs report 7967; `docs` has no `rows` key; no `pruning` fields beyond the string `surprise_top50_per_doc`. Duplicate reads also overwrite `n_tokens` downward (baseline D2: rows 18, `n_tokens` 2). Requirements: at `save()` compute per-channel `rows` per doc (and `rows` for exact) into `docs[d]`, keep `n_tokens` as "tokens read", record `pruning = {frac, rows_before, rows_after, budget_mode}`; on `load()`, warn (not silently accept) when `sum(rows) != len(mem)` or `set(docs) != set(doc_ids)`. Also `retrieve_sources` should skip docs with no rows.

### V1-13 — Load-time structural validation (MED)

- `keys.rows != vals.rows`: payload with 12 key rows and 8 val rows loads; `query_probs` → `IndexError: index 11 is out of bounds for dimension 0 with size 8`; `nearest` silently returns values (`row_mismatch` probe). Validate `keys.shape[0] == vals.numel() == doc_ids.numel()` (or explicit repair with a note).
- `vals ≥ V`: 20-row store with `vals=200` loads on `V=64` cortex, crashes at first `query_probs` (`P5`: `RuntimeError: index 200 is out of bounds for dimension 1 with size 64`). Validate `max(vals) < cortex.V` (both channels) in `OwnBrain.__init__`.
- `keys_shape`: baseline `span50/span64` carry the stale `[31868, 512]` vs rows 15,936/15,996 (`_v1_stores.json`); in-flight `span_prune` writes a wrong `[rows, 64]`. Loader ignores `keys_shape` today — if you start validating it, v3 artifacts need repair-with-note, not rejection (regression risk for T13b).
- Legacy v2 (`4k`, `8k`, `8k_sleepraw`) and v3 loads are healthy: rows, `max_items`, `sdr_k`, `keys_dtype=float32`, self-sim 1.0, `exact=1.00`, `docs=4` (`_v1_probe_misc.py` legacy block). Keep that regression.

### V1-14 — Missing path silently empty (MED)

`OwnBrain(memory_path=...)` with a non-existent file sets no warning and `loaded_from_disk=False`; `save()` then creates a brand-new store there. Chat resolves store paths relative to cwd (`chat.py:46-56`, `Path("cortex_v2/…")`) so launching from another directory silently produces an empty brain and (on exit) a new store under that cwd. Fix: explicit paths that don't exist ⇒ raise (or `allow_missing=True`), resolve defaults against `ROOT`.

### V1-15..20 — Lower severity (details in evidence logs)

- **V1-15 format:** `payload["version"]` stays 3 (`_v1_probe_misc`/small probe `payload_version version=3`) while adding `overflow` and nullable `max_items`; baseline loader on a new payload fails `int(None)` (`old_loader_on_new_payload TypeError`). Bump to v4 with documented v2/v3/v4 readers; keep `max_items` numeric or document the break.
- **V1-16 manifest:** 35,824 bytes for 4 docs (8 KB/doc of text); `created` timestamp makes every save's manifest differ while primary/sidecar are byte-identical on a second save (`P12d_second_save_idempotent primary_same=True sidecar_same=True`); `path` fields are absolute; `manifest/docs mismatch` only compares counts.
- **V1-17 atomic save:** verified good on single file — simulated mid-write failure leaves target byte-identical and no tmp (`atomic_fail error=OSError target_unchanged=True leftover_tmp=[]`), success cleans tmp. Missing: parent-dir fsync, retry on Windows `PermissionError` from `os.replace`, GC of orphan tmp files after hard crash, optional `.bak`.
- **V1-18 aliases:** `save(same)` and `save(ALTERNATE-CASE)` both raise `save path is the active exact channel artifact` (`P15`, since the target exists, `resolve()` canonicalises case); `save(path+".manifest.json")` raises. Not covered: hardlinks, junctions/8.3 names, primary path equal to a sidecar of another store, sidecar targets colliding with benchmark artifacts, and case variants of a *non-existent* target (moot until it exists).
- **V1-19 empty exact channel:** P11b2 shows the 0-row SDR exact file fails to load (`exact channel load failed: RuntimeError…`), leaving `exact_memory=None`; `read_tokens` then writes primary only (exact silently skipped) and `save()` writes `channels.exact: null` — P11b3 files show the pre-existing 0-row sidecar left untouched. P11b4 reloads `{'gist':'loaded:18','exact':'none','manifest':'ok'}` with no warning, so a caller cannot tell "no exact channel configured" from "exact channel broken". Fix V1-02, then create/write an empty exact channel on demand and record `channel_status['exact']` reason; for dense empty, avoid writing a 0-row sidecar (or load it as an empty channel with a status note).
- **V1-20 resume/finalize:** `_v1_probe_inflight`/code read: `do_read` skip condition `str(doc_id) in brain.docs or doc_id in _present_docs` (`scale_memory_x10.py:156`) means an orphan row set (rows present, docs missing, from a mid-doc crash) is skipped; finalize then raises `missing_meta` (`:194-197`) but resume cannot repair it. Use `replace_doc=True` when `docs` missing or `rows != expected_rows(doc)`. `do_finalize` still writes `GATE` and results with `write_text` (non-atomic). `pruned` inherits `meta["pruning"]` string only; add accounting.

## 2. What passes (keep these; regression guards)

- **Baseline, 1-row and small stores:** SDR pack/unpack round-trip exact for dims 32/50/66/512 (`pack_d* equal=True`); 1-row store saves/loads with keys/vals/doc_ids equal, surprise max diff 0.0019 (u8), self-query `exact=True`, probability sum 1.0; 25-row store exact; dense empty store round-trips; in-memory empty ops safe (`query_probs` zeros `(Q,V)`, `topk_neighbors` `(Q,0)`, `nearest` zeros).
- **dtype boundaries:** vals/doc_ids > 32767 promote to int64 and round-trip exactly; surprises clamp to [0,1] and quantise to 1/255 (note: `<1/510` → 0, 0.9981 → 1.0, 0.5 → 0.502).
- **In-flight fixes verified:** default overflow raises `OverflowError` (no silent FIFO); duplicate `doc_id` raises `ValueError` (`dup_read raised=True` msg names replace_doc, rows unchanged); explicit `replace_doc` works for normal reads; `block` bounds validated (`block` 0 or >ctx rejected); atomic single-file save; manifest sha validation and exact-sha-mismatch drop; alias refusal for exact path and manifest target; span build covers all docs (`doc_list`, `pruning_doc_count`); legacy cache readable and migrated; `_row_count_for` matches actual rows (60/60); second save byte-idempotent; legacy v2/v3 stores load with self-sim 1.0.

## 3. Concrete tests for BUILD verification (expected behavior)

Each test is a probe I will re-run against the built state; all must pass with zero warnings unless noted. `V1-Txx` are new; mapping to the Round-1 `Txx` list is in brackets.

| ID | Test (command / probe) | Expected |
|---|---|---|
| V1-T01 [T01] | Load 10× compressed with `OwnBrain(cortex, memory_path=…)` **defaults**; read `mem.max_items`, write 3 rows | `max_items == 500000` (saved cap preserved), write succeeds, rows 160,867; no `OverflowError`; docs/rows unchanged |
| V1-T02 | Load synthetic store saved `max_items=100000`, `rows=60000` defaults; save; reload | `max_items==100000` in RAM and on disk; 3-row write ok |
| V1-T03 | Load saved `max_items=100000` with `max_items=10` | effective `100000` (never lowered); no truncation; documented way to shrink (`truncate=True` only) |
| V1-T04 | Store with 5 rows, `max_items=5`, write 1 | `OverflowError` naming rows/cap; rows still 5, docs unchanged; `overflow="drop_oldest"` opt-in drops oldest and is recorded |
| V1-T05 [T32] | Empty SDR store save→load; empty dense; empty `OwnBrain` save→load; 1-row save→load | all round-trip, rows 0/1, dim/key_mode/sdr_k/max_items preserved, no warnings; empty primary ops (`query_probs` zeros, `ask` message) |
| V1-T06 [T22] | Write 2 docs into gist+exact, save, reload with `exact_memory_path` from manifest; compare rows/docs/doc_ids/key_mode/sdr_k/max_items/surprises | gist+exact both restored; exact has new doc; docs==doc_ids; surprise diff ≤ 1/510; `channel_status` all ok |
| V1-T07 | Same with exact channel empty (0 rows) | exact sidecar not written or loads as empty channel; `read_tokens` writes into it; after save/reload exact has the rows |
| V1-T08 [T07] | Simulate mid-save failure (monkeypatch `torch.save` to write half then raise); reload | target file byte-identical to before; load works; no `.tmp` files left |
| V1-T09 [T07] | Crash after primary write before exact/manifest (hand-build manifest with full shas, replace primary, keep exact) | reader reports stale and **does not** pair old exact with new primary; `exact_memory is None` or load refused; `save()` refuses without override |
| V1-T10 [T07b] | Inject failure on 2nd `hidden_logits` call during a 30-token doc (stub cortex) | either rollback to pre-read state or doc present with all blocks; no rows with `doc_id` absent from `docs`; `next_doc_id` consistent |
| V1-T11 | `replace_doc=True` with 1-token ids, `block=1`, and with injected mid-doc failure | 1-token/`block=1`: explicit `ValueError` (or no-op preserving old doc); mid-doc failure: old doc intact |
| V1-T12 [T05] | Read doc 0 twice (no flag); twice with `replace_doc=True`; read doc 0 with different text | first raises `ValueError`; replace leaves exactly the new rows and new `n_tokens`; docs count 1 |
| V1-T13 [T06] | Delete a raw-clean cache copy → `load_token_cache` (migrate); run twice; resume `--read 16 20` on a store already containing 16–19 | identical ids both passes; short legacy (500) and short npy (500) are rejected+re-encoded; ids ≥ V rejected; atomic rewrite; second resume is a no-op (docs/rows identical; no append) |
| V1-T14 [T13] | Save SDR store `sdr_k=32`; load with `sdr_k=64` and `key_mode="dense"` | `mem.sdr_k == 32`, self-sim 1.0, `exact=True` for self-queries; `ignored_requested_sdr_k` or error; `key_mode` stored mode preserved |
| V1-T15 | Dense store loaded `key_mode="sdr"`; save back to the same path | migration refuses in-place save (or writes to new path with note); original dense file unchanged |
| V1-T16 [T13b] | `build_span_store(raw_path=10× raw, out_path=scratch)` | all 40 docs, 159,360±ties rows, `keys_shape == [rows, 512]`, `pruning_doc_count == 40`, atomic write; empty doc → `run_stats` guarded |
| V1-T17 [T23] | `prune_by_surprise` on uniform surprises; two-value; 10× store; doc sizes 1..11; empty | kept == `k` exactly (±0) for each doc; total == Σk; fraction rule documented; empty returns a copy; `max_items` inherited (never 50,000 default) |
| V1-T18 [T24] | Re-prune compressed 1× (16 unique values) and re-save/reload | deterministic kept counts; budget exact; recorded `rows_before/after`; no drift beyond u8 tolerance |
| V1-T19 | Store with `vals` max=30000 on V=16384; payload with keys.rows != vals.rows; stale `keys_shape` | first two raise at load naming the field; stale `keys_shape` is repaired+noted, not fatal (span50/span64 still load) |
| V1-T20 [T15] | Stub cortex d=32, store dim=16 (non-empty); then save | `OwnBrain` raises (or warning + `loaded_from_disk=False` + save refused); source file unchanged (rows 30, dim 16) |
| V1-T21 [T32/T34] | `docs` rows accounting on 10× compressed; duplicate read shorter; doc dropped by prune | `docs[d]["rows"]` matches `doc_ids` counts per channel; warning if mismatch; `n_tokens` not overwritten downward; docs with 0 rows flagged |
| V1-T22 [T28b] | Truncate a copy of the primary; construct `OwnBrain` | explicit error naming the path; no silent empty store; other channels' status reported |
| V1-T23 [T02/T06] | Chat benchmark guard: hash `cortex_v2/episodic_memory_16k_{compressed,sleepraw,span50,span64}.pt` + `memory_gate_*.json`; run `chat.py` (probe mode) `/save`, `/own read`, exit; rehash | all hashes unchanged; no new sidecars in `cortex_v2/`; or current sha refuses and prints clear message |
| V1-T24 [T25] | `OwnBrain(proto_512)` matching dim; `recall_text`, `read_text`, `save` | either supported or capability error at load; no AttributeError mid-call (`'PrototypeMemory' object has no attribute 'nearest'/'write'` today); save preserves kind `prototype_memory` + docs |
| V1-T25 | `save()` with a `Path`/numpy value inside `docs`; manifest serialization | save raises **before** any channel file is replaced; manifest unchanged; or coerce+round-trip validate then write |
| V1-T26 | Alias: `save(path)==save(exact_path)`; case variant; `path+".manifest.json"`; primary = `X.exact.pt` (sidecar of another store); hardlink to exact | all refused with path-naming `ValueError`; no file created/modified |
| V1-T27 | Version: save new payload; load with baseline (archived) `EpisodicMemory.load`; load old v2/v3 with new code | v4 readable by new code; old artifacts (v2 4k/8k, v3 16k/10×) still load self-sim 1.0; version field bumped and documented |
| V1-T28 [T35] | Measure load/write cost: 10× CPU footprint, 256-row write at 160k rows, 40-book chunk read time | footprint ≤ 330 MB CPU gist (+ exact 652 MB), write ≤ ~5 ms/block after batching (currently 38.8 ms), chunk < 180 s; record numbers in BUILD.md |
| V1-T29 | Resume after a hand-removed doc (simulate partial chunk) then `--finalize` | finalize refuses and names missing docs; resume repairs the missing doc; no duplicates |
| V1-T30 | Atomic JSON: kill during `do_finalize` between COMP and GATE | gate/results not written or old ones intact; reader detects store/gate mismatch |

**Acceptance invariants (machine-checkable) for the built state:**
1. `saved_max_items is not None ⇒ loaded effective cap ≥ saved cap` and `loaded cap is persisted on save`.
2. `len(store.memory) == len(store.memory.vals) == keys.rows == doc_ids.rows` at every save/load; `sum(docs rows) == rows`.
3. For any load of an existing file: either `loaded_from_disk == True` with `len > 0`, or an explicit exception/warning naming the path; never a silent empty brain.
4. `save()` never writes to a benchmark artifact, never lowers a cap, never leaves a mixed-generation pair readable without a warning.
5. Self-query: `max_sim == 1.0`, `exact == True` for every row, on any `sdr_k`/`key_mode` combination that loads.

## 4. Hard vetoes (any unresolved ⇒ block merge)

- **V1-VETO-1 (capacity):** no write path may silently drop rows or whole docs. `max_items=None` must keep the saved cap; loader must never lower it; overflow raises `OverflowError` unless `drop_oldest`/`truncate` is explicit. *(Baseline fails; in-flight fails via V1-01 `eff=None`.)*
- **V1-VETO-2 (empty stores):** 0-row stores must save→load for SDR and dense, primary and exact. *(Fails both snapshots: V1-02.)*
- **V1-VETO-3 (benchmark immutability):** chat `/save`, `/own read`, exit and any test must leave `cortex_v2/episodic_memory_16k*` + gates byte-identical (sha256 before/after, no new sidecars). *(Fails both: V1-03.)*
- **V1-VETO-4 (no silent empty/clobber):** existing non-empty stores that fail validation (dim, vocab, row counts, corruption) must be loud and must never be overwritten by a save from the failed load. *(Fails both: V1-04, V1-13, V1-14.)*
- **V1-VETO-5 (`sdr_k`):** stored `sdr_k` authoritative or explicit error; self-query sim 1.0. *(Fails both: V1-05.)*
- **V1-VETO-6 (resume/span coverage):** repeated `--read` is idempotent; legacy `.npy` caches migrate safely (validation of length/vocab); `span_prune` covers all docs and writes `keys_shape == [rows, dim]`. *(In-flight: cache/resume/range fixed, but keys_shape wrong + weak validation: V1-10, V1-11.)*
- **V1-VETO-7 (manifest trust):** no stale/mixed-generation pairing; manifest JSON validated before any channel write; empty channels handled. *(Fails in-flight: V1-07, V1-08, V1-19.)*
- **V1-VETO-8 (per-doc atomicity):** no orphan rows after a mid-doc failure; `replace_doc` cannot lose a doc. *(Fails both: V1-09.)*

**Not veto for Phase 0 (required before Phase 1 gate work):** V1-06 exact prune budget/ties (and docs accounting V1-12) — the gate is calibrated *on* pruned stores, so budget/ties must be fixed before calibration or calibration metrics inherit a +1.5k-row/100%-kept bias; V1-15..20 hardening.

## 5. Scores (COUNCIL rubric, adversarial weights: correctness .20, edge .20, regression .20, perf .20, maint .20)

What I am scoring: (a) the baseline code as found; (b) the **Phase 0 specification in `DECISIONS.md` §0a/0b** as a plan (independent of builder progress); (c) the in-flight snapshot **provisionally** (will be re-scored on `BUILD.md`).

| Target | Correctness | Edge cases | Regression | Perf | Maint | Weighted | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| Baseline (5b90a86) | 0.5 | 1.0 | 2.0 | 2.5 | 2.5 | **1.70** | fails every storage invariant |
| `DECISIONS.md` Phase 0 spec (0a/0b) | 3.0 | 3.0 | 3.5 | 4.0 | 3.5 | **3.40** | does not pass 4.0: spec omits V1-02/04/05/07/08/09 and leaves benchmark immutability enforcement to Phase 2 |
| In-flight snapshot (provisional) | 2.5 | 3.0 | 2.5 | 3.5 | 3.5 | **3.00** | not mergeable; 8 vetoes open; re-verify after BUILD.md |

Rationale highlights: spec correctly identifies F1/F3 and prescribes manifest-last + atomic tmp/replace + loader-never-lowers, which earns perf/maint; loses correctness because it has no empty-store/load-validation/staleness-trust/atomic-doc requirements and no test for benchmark byte-immutability (it is listed as a goal but scheduled Phase 2). In-flight earns partial credit for the real wins (OverflowError, atomic single-file, dup policy, cache migration, span doc list, alias guards, `_row_count_for` verified) but two of its own changes introduced new defects (`eff=None`, `keys_shape=[rows,64]`) and the empty-store/manifest-trust/benchmark issues remain untouched.

## 6. Evidence index (in this run dir)

- `_v1_probe_stores.py` / `_v1_stores.json` — headers of every `cortex_v2/episodic_memory_*.pt` (rows, `max_items`, `sdr_k`, `keys_shape`, surprise range); cache magic/np.load failure; books config (40 unique indices, 16 `stream_bin` + 24 `raw_clean`).
- `_v1_probe_mem.py` / `_v1_mem_baseline.log` — pack/unpack dims; empty/1-row/small round trips; `max_items=None` TypeError; silent FIFO; `sdr_k` mismatch; dtype boundaries; surprise clamp; prune ties/odd docs; non-atomic save (destination 2643→7 bytes, reload `UnpicklingError`).
- `_v1_probe_brain.py` / `_v1_brain_baseline.log` — OwnBrain capacity override (saved 100000 → 50000 → drop 10,000); explicit lower cap; empty exact channel; exact rows lost on save (88→50, doc 5 lost); dim mismatch + clobber (40 rows → 0); duplicate doc_id; alias same path; docs round trip.
- `_v1_probe_real.py` / `_v1_real_baseline.log` — real 10× store: 160,864 → 50,000 on 3-row write, 27 docs gone, 41 docs meta; 1× chat headroom 34,064; x10-as-exact loads with cap 500000.
- `_v1_probe_misc.py` / `_v1_misc_baseline.log` — normalized `sdr_k` mismatch (0.125), row-mismatch crash, x10 CPU footprint 329 MB / 38.8 ms per 256-row write, channel capacity drift, proto AttributeErrors.
- `_v1_probe_inflight.py` / `_v1_inflight.log` — P1–P13 against builder snapshot: cap wipe, empty SDR load error, sdr_k 0.5, dim clobber, vocab crash, prune 100%, span `keys_shape=[15936,64]`, cache short/out-of-vocab accepted, non-JSON docs partial commit, `replace_doc` data loss, `block=1`, orphan rows, chat-copy save.
- `_v1_probe_followup.py` / `_v1_followup.log` — stale-primary + exact pairing; empty exact; chat-copy save sha/files; alias case variants.
- `_v1_small.log` — duplicate read raises; atomic save failure/success; `max_items=None` payload round-trip and old-loader `TypeError`; version still 3.
- `_v1_probe_rowcount.py` / `_v1_rowcount.log` — `_row_count_for` vs actual `read_tokens` row counts, 60/60 combos match.

## 7. Limits / what would change my mind

- In-flight results are snapshot-bound (builder active). If a later build fixes V1-01/02/07/08/09/10 and adds tests T05/T06/T07/T13b, I will raise correctness substantially; the vetoes are about observed behavior, not design preference.
- I did not run any 40-book GPU read (budget/perf numbers for chunk reads are from existing results + CPU write timing); T35 timing on GPU must come from BUILD.md.
- I judged "benchmark artifact" as the 12 files listed in T23 plus `memory_gate_*.json`; if the Chair maintains a newer baseline manifest (e.g. `_v4_baseline_manifest.json`), use that allowlist.
- I did not verify the gate/calibration semantics (V2/V3 scope) or the eval-honesty split (V3/V4); my V1-06 finding is a *storage* budget finding that affects their metrics.
