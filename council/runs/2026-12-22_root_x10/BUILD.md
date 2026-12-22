# Phase 0 Build Report — Safety & Honesty Fixes

Date: 2026-12-22 (Asia/Kuala_Lumpur)
Builder: sole independent Builder (working tree only; **no commit, no push**)
Decision source: `council/runs/2026-12-22_root_x10/DECISIONS.md` § Phase 0

## Files changed
| File | Change summary |
|---|---|
| `live.py` | `EpisodicMemory(max_items=None)` never shrinks; explicit `overflow="raise"` default with `OverflowError` before mutation; opt-in `overflow="drop_oldest"`; capacity/overflow persisted; `max_items=None` round-trips; atomic `tmp + os.replace` saves; legacy payloads without `overflow` default to `raise`. |
| `cortex_v2.py` | `OwnBrain(max_items=None)` default; `_respect_capacity` never lowers saved capacity; `save()` atomically persists primary + `*.exact.pt` + optional `*.span.pt` + `*.manifest.json` with sha256/rows/docs/next_doc_id; manifest is written last; reload recovers exact channel from manifest (validates sha); path-aliasing guards; manifest/docs consistency & stale/corrupt diagnostics (`load_warnings`, `channel_status`); existing store meta (`pruning`, `x10_books`, …) preserved; `read_tokens` validates block/doc_id, rejects duplicate doc_id unless `replace_doc=True`, capacity-prechecks before compute; `ask()` early-return only when all channels empty; `dirty` flag for write tracking. |
| `chat.py` | Passes explicit safe `OWN_MAX_ITEMS = 500_000` to OwnBrain; `QuoteIndex` prefers the active brain docs over hardcoded 1x store and invalidates after `/own read`; read-only chat exit no longer auto-saves a loaded store (`dirty` guard). |
| `compress_memory.py` | `prune_by_surprise(..., max_items=None)` inherits source capacity and never lowers it (old default 50,000 bug removed). |
| `scale_memory_x10.py` | Token cache uses real `.npy` (`np.save` via file handle, atomic replace); legacy raw-uint16 `tofile` caches are detected by magic, read with `np.fromfile`, and atomically migrated; corrupt/empty cache recomputes; `--read` bounds validated; existing doc_ids skipped idempotently; `--finalize` asserts full doc coverage (rows + docs). |
| `span_prune_memory.py` | Dynamic doc ids from `torch.unique` instead of `range(4)`; coverage assertion; `keys_shape` refreshed; atomic output save; optional `build_span_store(raw_path, out_path)` for scratch testing. |
| `verifier.py` | Candidate-independent `prompt_gate()`; `continuation_logprob` uses fixed prompt-only gate window; `candidate_scores` shares one gate across candidates (no per-candidate truncation asymmetry). |
| `tests/test_phase0_safety.py` | **New** 30 CPU regression tests (capacity, save/load/manifest, duplicate doc_id, cache legacy migration, span dynamic docs, prune capacity, verifier symmetry). |

No remote push, no git commit, no data/store deletion. All edits left in working tree for verifiers.

## Commands and raw outputs

### 1) Syntax + new safety tests
```text
$ python3.13 -m py_compile live.py cortex_v2.py chat.py compress_memory.py scale_memory_x10.py span_prune_memory.py verifier.py tests/test_phase0_safety.py
(exit 0, no output)

$ python3.13 -m unittest discover -s tests -p "test_phase0*.py" -v
test_explicit_drop_oldest_policy_still_available ... ok
test_finite_cap_raises_without_mutating_store ... ok
test_invalid_overflow_rejected ... ok
test_legacy_payload_without_overflow_defaults_to_raise ... ok
test_none_capacity_never_shrinks_beyond_old_default ... ok
test_save_load_roundtrip_none_and_finite_capacity ... ok
test_capacity_precheck_row_count_matches_actual_writes ... ok
test_dirty_flag_tracks_writes_and_clears_on_save ... ok
test_loader_never_lowers_saved_capacity ... ok
test_own_brain_default_none_and_grows ... ok
test_read_tokens_capacity_precheck_leaves_zero_rows ... ok
test_read_tokens_validates_block_and_doc_id ... ok
test_ask_not_early_return_when_only_exact_channel_has_rows ... ok
test_corrupt_manifest_warns_and_primary_still_loads ... ok
test_dual_channel_atomic_save_manifest_and_reload ... ok
test_duplicate_doc_id_rejected_and_replace_doc_works ... ok
test_save_path_aliasing_guard_preserves_artifacts ... ok
test_save_preserves_existing_store_meta_extras ... ok
test_stale_exact_checksum_is_not_loaded ... ok
test_stale_primary_manifest_detected ... ok
test_prune_by_surprise_never_lowers_capacity ... ok
test_span_store_covers_dynamic_doc_ids_not_range4 ... ok
test_gate_is_candidate_independent_for_long_prompt ... ok
test_short_prompt_gate_matches_prompt_hidden_states ... ok
test_corrupt_or_empty_cache_returns_none ... ok
test_do_read_skips_already_present_doc_id ... ok
test_legacy_tofile_cache_reads_and_migrates ... ok
test_npy_cache_roundtrip ... ok
test_read_bounds_validation ... ok
test_tokens_for_book_uses_legacy_cache_without_retokenizing ... ok

----------------------------------------------------------------------
Ran 30 tests in 0.690s

OK
```

### 2) Real 1x/10x artifacts probe (read-only on active stores; scratch save removed)
```text
$ python3.13 -  # load cortex, 10x compressed default OwnBrain + 3-row write; 1x dual save/reload on scratch
cortex loaded abl_16k_fullkv_gelu_full lora True d 512 V 16384 2.45s
{
 "x10_comp_loaded_rows": 160864,
 "x10_comp_max_items": null,
 "x10_comp_docs": 40,
 "x10_comp_manifest_status": "absent",
 "x10_after_3row_write_rows": 160867,
 "x10_doc_ids_present": 40,
 "gate_sample": 0.3008,
 "1x_primary_rows": 15936,
 "1x_exact_rows": 31868,
 "saved_files": [
  "_phase0_real_dual.pt",
  "_phase0_real_dual.pt.exact.pt",
  "_phase0_real_dual.pt.manifest.json"
 ],
 "manifest_rows": {"primary": 15936, "exact": 31868},
 "manifest_sha_ok": true,
 "manifest_docs": 4,
 "reload_primary_rows": 15936,
 "reload_exact_rows": 31868,
 "reload_docs": 4,
 "reload_warnings": []
}
elapsed 3.3
```
F1 verified: 160,864 -> 160,867 rows (no 50k collapse, 40 doc ids intact). F6 dual save verified: exact channel survived reload from primary path alone.

### 3) 1x QA regression (lexical + hybrid), output redirected to scratch (active `qa_set_results.json` untouched)
```text
$ python3.13 eval_qa_set.py --out C:/Users/User/AppData/Local/hermes/cache/scratch/qa_after.json --hybrid
[lexical] overall 163/163 (100.0%) | pos pass 123/123 (doc 123, kw 123, answered 123) | neg abstain 40/40
  dev: 113/113 | pos 85/85 | neg 28/28
  test: 50/50 | pos 38/38 | neg 12/12
[hybrid] overall 163/163 (100.0%) | pos pass 123/123 (doc 123, kw 123, answered 123) | neg abstain 40/40
  dev: 113/113 | pos 85/85 | neg 28/28
  test: 50/50 | pos 38/38 | neg 12/12

# programmatic comparison vs existing qa_set_results.json:
{
 "lexical": {"overall_equal": true, "splits_equal": true, "by_type_equal": true,
             "rows_len": [163, 163], "rows_pass_equal": true, "rows_top_equal": true, "score_maxdiff": 0.0},
 "hybrid":  {"overall_equal": true, "splits_equal": true, "by_type_equal": true,
             "rows_len": [163, 163], "rows_pass_equal": true, "rows_top_equal": true, "score_maxdiff": 0.0}
}
```

### 4) Gate-window fix equivalence on current 1x/10x cloze tasks
```text
# compares old per-candidate gate vs new prompt_gate for all 96 cloze tasks x 4 candidates
[
 {"tag": "1x_compressed", "prompts": 96, "pairs": 384, "max_gate_diff": 0.0,
  "threshold_flips": 0, "used_old": 292, "used_new": 292, "gate_thr": 0.5208},
 {"tag": "10x_compressed", "prompts": 96, "pairs": 384, "max_gate_diff": 0.0,
  "threshold_flips": 0, "used_old": 380, "used_new": 380, "gate_thr": 0.5607}
]
```
Existing cloze prompts are short enough that the fix is a no-op on current benchmarks; the symmetry bug path (`prompt+Candidate > 256`) is covered by unit test `test_gate_is_candidate_independent_for_long_prompt`.

### 5) Chat smoke (1x) and active artifact hashes
```text
$ printf "/own status\n/exit\n" | python3.13 chat.py --broca-epochs 1
[own] own BPE cortex ACTIVE: runs\abl_16k_fullkv_gelu_full\best.pt + cortex_v2\episodic_memory_16k_compressed.pt
[own] episodes=15936 docs=4 | ... store=cortex_v2\episodic_memory_16k_compressed.pt
[own] exact/verbatim channel: 31868 episodes | store=cortex_v2\episodic_memory_16k_sleepraw.pt | sim_thresh=0.97
[own] memory gate: 0.5208
You> [saved life state] | affect
exit=0

$ diff hash_before_chat.txt hash_after_chat.txt
ACTIVE_ARTIFACT_HASHES_UNCHANGED
```
Note: an earlier chat smoke run exposed the legacy unconditional exit save (`ob.save(OWN_MEM)` whenever `ob.episodes > 0`). That rewrote `cortex_v2/episodic_memory_16k_compressed.pt` and created sidecars. The original file was restored **byte-identically** (sha256 `a02c4906…611c24`, size 1,135,491, original mtime) and sidecars were quarantined to scratch, then the `dirty` guard was added. The rerun above leaves active stores unchanged.

### 6) Active benchmark artifacts vs verifier baseline manifest
Comparison against `council/runs/2026-12-22_root_x10/_v4_baseline_manifest.json` after all work:
```text
OK  cortex_v2/episodic_memory_16k_compressed.pt          1135491->1135491
OK  cortex_v2/episodic_memory_16k_sleepraw.pt            2234799->2234799
OK  cortex_v2/episodic_memory_16k_x10_raw.pt             22322341->22322341
OK  cortex_v2/episodic_memory_16k_x10_compressed.pt      11436395->11436395
OK  cortex_v2/memory_gate_16k_compressed.json            395->395
OK  cortex_v2/memory_gate_16k_x10_compressed.json        572->572
OK  cortex_v2/episodic_memory_16k.pt                     2234837->2234837
OK  qa_set_results.json / holdout / unseen / paraphrase_qa_results.json / retrieval_qa_eval.json
OK  memory_compression_results_16k.json / memory_reencode_results.json / think_results_16k_gelu_live.json
OK  memory_x10_results.json / x10_gate_results.json / dual_memory_results.json / smoke_v2_bench.json
OK  span_prune_results.json / window_prune_results.json / benchmark_v2_results.json
```
All non-source entries in the verifier baseline manifest still match sha256/size; only the 7 edited source files changed. `cortex_v2/memory_gate_16k_x10_compressed.json` remains untracked from before this build and was not modified.

## Invariants / behavior summary
- `EpisodicMemory(max_items=None)` grows without cap; finite cap + default `overflow="raise"` raises `OverflowError` before mutating tensors; `overflow="drop_oldest"` is explicit opt-in.
- `OwnBrain()` default `max_items=None`; loading never lowers saved capacity (a finite request can only raise a smaller saved cap); legacy saved cap is not silently reduced.
- `OwnBrain.save(path)` writes `path` (primary), `path.exact.pt` (if exact exists), optional `path.span.pt`, then `path.manifest.json` last; manifest carries channel sha256/bytes/rows, docs, docs_count, next_doc_id, key_mode, sdr_k, max_items, cortex, `store_meta_extras`.
- Reload from primary alone restores exact channel via manifest when checksums match; stale/missing/corrupt manifest or channel checksum produces `load_warnings` and skips the untrusted channel rather than silently mixing data.
- Duplicate `doc_id` raises `ValueError` unless `replace_doc=True`; replace removes old rows from both primary and exact before writing the new doc.
- `read_tokens` validates `1 <= block <= max_ctx`, `doc_id >= 0`, and pre-checks capacity so rejected reads leave zero new rows/docs.
- `OwnBrain.ask` only returns the empty-store message when both primary and exact channels are empty.
- `prune_by_surprise` no longer defaults to a 50k cap; it inherits/raises capacity.
- `.npy` token caches are real `.npy` files; legacy `tofile` caches are read and migrated atomically.
- `span_prune_memory.build_span_store` handles arbitrary doc ids, asserts full doc coverage, refreshes `keys_shape`, writes atomically.

## Known unresolved issues (not in Phase 0 or deferred)
1. **F4 10x held-out split not built.** No corrected 10x test split excluding in-store books; 10x cloze labels remain known-leaky. Current active gate/thresholds untouched.
2. **Chat still uses the 1x active store as its writable target** for `/own read` and dirty saves (`OWN_MEM`), though read-only chat no longer auto-saves. A separate user session store (`cortex_v2/user_memory_*.pt`) and explicit artifact-role/lock design remain Phase 1/2 work.
3. **SpanStore v4 is not implemented.** Manifest reserves a `span` channel and `OwnBrain.save` will persist a present `self.span_memory` best-effort, but no span store is wired into chat/load by default; active span artifacts untouched.
4. **No multi-writer lock (N2).** Stale manifests are detected on load, but two concurrent writers can still race; last writer wins.
5. **Mid-doc failure staging.** Capacity, duplicate, block and doc_id checks happen before compute/write, but `read_tokens` still writes block-by-block; a `hidden_logits` exception mid-document could leave partial rows in memory (not persisted unless caller saves). Full per-doc staging/single commit remains open.
6. **Other verified issues outside this task scope:** `sdr_k` authority when loading with a conflicting requested k (callers still pass defaults; store saved sdr_k is used unless explicit mismatch path), stale `keys_shape` read validation, uint16 surprises, exact pruning tie inflation, O(N²) `torch.cat` writes, optimizer state retained by `OwnCortex`, `PrototypeMemory` capability guard.
7. **Existing `episodic_memory_16k_span50.pt` still has its old stale `keys_shape` field on disk** (not modified by policy); future rebuild via `span_prune_memory.py` would write the corrected field.
8. **10x rebuild/resume end-to-end not run** to avoid touching active data; legacy cache migration and idempotent `do_read` skip are covered by unit tests/mocks, and code inspection confirms the path.
