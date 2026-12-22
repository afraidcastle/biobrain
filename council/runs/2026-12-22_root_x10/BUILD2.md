# Phase 0 Consensus FIX BUILD — BUILD2

Date: 2026-12-22 (Asia/Kuala_Lumpur)
Builder: sole independent Builder (working tree only; **no commit, no push**)
Inputs read: `discussion_v1_storage.md`, `discussion_v2_gate_memory.md`, `discussion_v3_eval_honesty.md`, `discussion_v4_integration.md`, `discussion_builder_1.md`, `verify_v1..v4`, `DECISIONS.md`, `BUILD.md`.

This build implements the consensus Batch A storage/safety/session fixes, the exact/gate-v2 building blocks, and a functional Batch B split/task/harness. It does **not** claim that all V1–V4 vetoes are lifted; unresolved items with evidence are in §7. Active benchmark artifacts remain byte-identical (see §6).

---

## 1. Files changed / added

### Modified tracked files
| File | Summary |
|---|---|
| `live.py` | `numpy` import for exact-threshold validation; empty-SDR `_unpack_bits` guard; `_fsync_parent_dir`/`_replace_with_retry` atomic save hardening + stale-tmp cleanup; v4 payload (actual version 4, `overflow`, nullable `max_items`, `max_items_origin`, `max_items_saved`); stored `sdr_k` authoritative with `ignored_requested_sdr_k` + warning; dense→SDR in-place save guard; row/negative-vals load validation; `keys_shape` repair note; full-row exact tie scan with `exact_ambiguous`; `store_content_sha256` shared content digest; `row_zmean` float64; exact_thresh None/legacy 2.0/reject ≤0 NaN. |
| `cortex_v2.py` | Capacity precedence (`_respect_capacity`: saved `None` stays None, finite saved never lowered, `set_cap=True` explicit override, `truncate=True` only shrink); exact channel keeps own saved cap; missing path raises `FileNotFoundError` (or `allow_missing` + failed-load save refusal); dim/vocab mismatch raises; manifest-first sha trust (`strict_manifest` rejects before primary load); stale/unreadable manifest suppresses companions and save refusal; primary/exact generation-token checks; manifest transaction validates/coerces docs and full manifest JSON before committing channels; temp-staging for primary/exact/span; manifest last; no `created` wall-clock, no full docs blob (`docs_sha256`, `docs_count`, `doc_ids`), filename-only channel refs, `content_sha256`, `per_doc_rows`, capacity origin, per-channel generation; `docs` Path→str coercion, text length/digest/source provenance; `channel_docs_mismatch`; `read_tokens` block in [2,max_ctx], per-doc staging + single write commit, no-op for <2 tokens, two-phase replace; frozen gate once per call (`generate_text`/`ask`/`gate_use`), `gate_use` truth table + `last_gate_error`, `memory_gate_value` margin38/m28/zmean/top1, `store_stale()` LoRA fingerprint; `ask` confidence exact/gate fields; `recall_text` exact/gist/fallback labeling; `__init__` accepts `allow_protected_write`; optimizer/eval state dropped on `OwnCortex` load. |
| `compress_memory.py` | `prune_by_surprise` exact per-doc half-up budget, stable `(surprise desc, index asc)` tie-break, frac range validation, new object on empty, capacity inheritance, per-doc `rows_before/after` accounting; `eval_on_cloze` base/gated/ungated with task-level `used`/`changed` and group counts; `calibrate_gate_for` no longer hardcodes 4 stream books (uses store docs/raw/stream resolver); legacy gate calibration remains top1_mean. |
| `scale_memory_x10.py` | Token cache validation (length `TOKENS_PER_BOOK`, uint16 dtype, 1-D, max < vocab), read-only `migrate=False` mode, legacy `tofile` migration only after validation, corrupt/short/OOV rejected and re-encoded; `do_read` skips only docs+row-count complete, repairs orphan/partial docs via `replace_doc=True`; finalize per-doc row-count check; atomic GATE/RES writes; pruning accounting preserved; protected writes explicit `allow_protected_write=True`. |
| `span_prune_memory.py` | `keys_shape = [rows, dim]` (not packed width); `run_stats([])` guard; `sharp_generate` uses `brain.gate_use` once per call freeze (`gate_threshold=None` safe); legacy main uses `gate_feature="top1_mean"`. |
| `verifier.py` | `prompt_gate` + shared prompt prefix once per task (`max(len(cid))`), `prompt_ids` parameter, exact_thresh passed through instead of legacy 2.0, gate decision via `brain.gate_use`; gate/alpha/prompt_len symmetric across candidate lengths; gate window prompt-only. |
| `chat.py` | Benchmark loads read-only; separate writable session copy/channel under `cortex_v2/user_memory/` with `cap_origin="session"` and session exact companion; benchmark file/cap untouched; `/own read`, dirty `/save`, dirty exit target session store; status shows rows/cap/origin/persistence/channel status/warnings/gate feature/`store_stale`; 8k fallback sets `OWN_EXACT=episodic_memory_8k_sleepraw.pt` (31,744 rows, d384); legacy `/read` catches `OverflowError`; task adapter failure printed once and cached (no per-prompt retry); `/own sleep` stale warning attempted; HELP `/own ask` extractive wording; quote index uses active brain docs + invalidates; `/own recall` labels exact/gist/fallback. |
| `pretrained_brain.py`, `roam.py` | Loaded stores no longer get `max_items` lowered to 50k; use `_respect_capacity(..., set_cap=False)` (fresh-created stores keep explicit cap). |
| `retrieval_qa.py` | `QuoteIndex._load_doc_text` falls back to cleaned full `data/gutenberg_raw/pg*.txt` when no stream txt (all 40 docs full coverage; 1× 4 docs unchanged). |
| `README.md`, `readme_copy.md`, `PROJECT_INDEX.md`, `.gitignore` | Corrected active 16k store size (15,936 eps / 1.136 MB), 8k fallback note, 10× legacy contamination/in-store caveat, chat session-store/read-only benchmark description, own helper commands; ignored session dirs, `*.manifest.json`, x10 gate/v2 artifacts. |
| `tests/test_phase0_safety.py` | Rewrote defect-pinning assertions (cap preserve, empty SDR, stale exact suppression, keys_shape `[rows,dim]`, prune copy/budget, cache length/vocab fixtures, block<2, mid-doc failure). |
| `tests/test_phase0_consensus.py` | **New** 20 tests for M1–M12 / gate_v2 / exact semantics / provenance / split config (total suite 50). |

### New files
| File | Purpose |
|---|---|
| `gate_v2.py` | Tie-safe `negative_quantile_threshold` (nextafter_f32/64, full precision, budget 0/1, ties/degenerate), golden feature math (`margin38`, `m28`, `zmean`, `top1`), calibration budget selection, schema-v2 artifact builder/validator. |
| `provenance.py` | shared content-digest `store_block`, file sha, git rev, gate block, `build_provenance`, `check_gate_artifact`/`require_artifacts` stale detector. |
| `eval_x10_gate.py` | Pre-registered 4×150 negatives (300 calib/300 holdout) + 20/doc positives (800) calibration; writes provisional schema-v2 artifact + report; no active gate change. |
| `build_eval_x10.py` | Corrected task builder: 280 stream_clean / 180 unseen / 48 aligned / 40 lora / 60 train; stored-prefix in_prefix 280/280; no legacy prompt overlap; answer letter balance; task meta sha/quantiles. |
| `eval_x10.py` | Corrected harness: base/ungated/gated/LOBO/1x_gated, aligned exact off/on, per-book/macro/micro/Wilson/McNemar/used/changed, provenance block; `--split`/`--limit` job slices. |
| `configs/x10_eval_splits.json` | Frozen split config with store content digest `79a07284…5e1e`, store groups (16 stream/24 train/0 val), 4 calib val books, 9 unseen val books, seeds/assertions/calibration design. |
| `eval_x10_tasks.jsonl`, `eval_x10_tasks.meta.json` | Generated corrected task file and meta (sha in meta). |
| `cortex_v2/memory_gate_16k_x10_compressed_v2.json` | **New provisional** v2 gate artifact (not wired; v1 active untouched); report copied to `council/runs/2026-12-22_root_x10/_build2_gate_v2_report.json`. |
| `council/runs/2026-12-22_root_x10/BUILD2.md` | This report. |

No remote push, no git commit, no deletion of stores/benchmark artifacts.

---

## 2. Storage/safety verification (raw outputs)

### 2.1 Compile + unittest suite (50 tests)
```text
$ python3.13 -m py_compile live.py cortex_v2.py chat.py compress_memory.py scale_memory_x10.py span_prune_memory.py verifier.py gate_v2.py provenance.py eval_x10_gate.py build_eval_x10.py eval_x10.py retrieval_qa.py pretrained_brain.py roam.py tests/test_phase0_safety.py tests/test_phase0_consensus.py
(exit 0, no output)

$ python3.13 -m unittest discover -s tests -p "test_phase0*.py" -q
----------------------------------------------------------------------
Ran 50 tests in 4.224s
OK
```
Coverage highlights (new/modified tests): capacity precedence/set_cap/truncate + exact cap preservation; empty SDR primary+exact round-trip; manifest-first strict zero-load; stale exact suppression; generation-token mismatch equal content; non-JSON docs coercion + exact temp failure atomicity; exact docs mismatch warning; sdr_k authority + dense migration refusal; row/vocab/keys_shape validation; protected path/sidecar alias rules; v4 payload/old-loader `int(None)` failure; docs text provenance/prune accounting; orphan do_read repair + finalize row mismatch; gate_v2 quantile matrix/all-equal/degenerate/full precision; feature golden vectors; gate_use truth table; exact_thresh matrix + full-row tie scan; content digest stability/mutation + gate artifact validator/stale detector; split config disjointness; verifier prefix symmetry; do_read idempotence; span keys_shape/empty run_stats; cache short/OOV/legacy read-only/migration.

### 2.2 Real store capacity + digest probe (read-only active artifacts; real 10×/1× stores)
```text
$ PYTHONPATH=. python3.13 .../build2/real_probe.py
x10_default rows 160864 max_items 500000 origin saved docs 40 status {'gist': 'loaded:160864', 'exact': 'none', 'manifest': 'absent'} warnings []
x10_digest 79a07284292762a9ce05370a70b9c4c852cd4a903345ef45017b735f6c755e1e
1x_default rows 15936 max_items 50000 origin saved docs 4 status {'gist': 'loaded:15936', 'exact': 'none', 'manifest': 'absent'} warnings []
x10_after_write 160865 max_items 500000
elapsed 0.42
```
`max_items` is now preserved (`500000`, not `null`); 10× write grows, no truncation. The 10× content digest is shared by split config, gate artifact, and provenance.

### 2.3 Prune exact budget (in-memory, active stores untouched)
```text
$ PYTHONPATH=. python3.13 .../build2/prune_raw_probe.py
cortex_v2/episodic_memory_16k_x10_raw.pt before 318680 after 159360 cap 500000 expected_per_doc {'0': 3984, '1': 3984, '2': 3984} elapsed 0.17
```
Exact half-up budget: 318,680 → 159,360 (40×3984), no tie inflation; empty returns new object; uniform 4000 rows → 2000 exact (test).

### 2.4 Protected benchmark immutability + docs check
```text
$ python3.13 council/runs/2026-12-22_root_x10/_v4_artifact_check.py
non-source artifacts changed vs baseline manifest: []
source files changed: ['chat.py', 'cortex_v2.py', 'live.py', 'verifier.py', 'compress_memory.py', 'span_prune_memory.py', 'scale_memory_x10.py', 'retrieval_qa.py']
stray sidecar/tmp files in cortex_v2: []

$ python3.13 council/runs/2026-12-22_root_x10/_v4_docs_check.py
14/15 passed; 1 stale/mismatch
FAIL cortex_v2/memory_gate_16k_compressed.json bytes match store | json=1135555 actual=1135491
```
The sole docs failure is the pre-existing stale bytes field in the active 1× gate JSON; it was not modified because active benchmark artifacts are frozen. Chat status-only smoke (`printf '/own status\n/exit\n' | python3.13 chat.py --broca-epochs 1`) showed session copy (`cap=500000 origin=session`, store `cortex_v2\user_memory\user_memory_16k.pt`, `session-copy` label) and did **not** create a session file or sidecars beside benchmarks; post-smoke `_v4_artifact_check.py` still `[]`.

### 2.5 Cache / resume / span
- `scale_memory_x10.load_token_cache`: valid real-length uint16 caches accepted; short legacy/npy and OOV rejected; legacy migration atomic; `migrate=False` read-only does not rewrite. Unit tests pass.
- `do_read`: skips already-complete docs; repairs orphan rows (`docs` missing or row mismatch) via `replace_doc=True`; finalize rejects per-doc row mismatch; GATE/RES writes atomic. Unit/mocked tests pass; real `do_read(16,20)` scratch end-to-end **not run** (see unresolved).
- `span_prune_memory.build_span_store`: `keys_shape=[rows,dim]` asserted by test; `run_stats([])` safe; dynamic doc ids unchanged.

---

## 3. Gate/exact consensus implementation

### 3.1 Frozen gate + single decision path
- `OwnBrain.gate_use(h=None, score=None, threshold=..., feature=...)` implements empty-store always False (even threshold None), non-empty None→(True,score), NaN/Inf/empty-h→(False,0.0)+`last_gate_error`, `score>=threshold` otherwise.
- `effective_alpha`, `generate_text`, `ask` (passes `gate_decision`), `span_prune_memory.sharp_generate`, `verifier.prompt_gate/continuation_logprob` use the same gate decision. `generate_text`/`sharp_generate` evaluate once on prompt hidden states (last min(64,T)) and freeze the decision across generation.
- `memory_gate_value` supports `margin38` (default), `m28`, `zmean` (float64 row moments), `top1_mean/top1`; exceptions set `last_gate_error` and gate closes.
- `exact_thresh`: `None` or legacy `2.0` disables; finite `0<thr<=1` allowed; ≤0/NaN/Inf/>1 rejected; full-row tied-target scan; conflicting ties → `exact=False`, `exact_ambiguous=True`; unified `exact_sim_thresh` used by primary and exact paths; manifest/status record threshold + overlap min.
- `verifier.py`: `candidate_scores` truncates prompt once using `max(len(cid))` and passes shared `prompt_ids`; `continuation_logprob` accepts `prompt_ids`; `exact_thresh` default None (legacy eval disabled); `eval_on_cloze` computes base predictions once, reports `base`, `gated`, `ungated`, `used` (task-level any alpha_eff>0), `changed`, group n.

### 3.2 Gate v2 pure math / provenance
- `gate_v2.negative_quantile_threshold` sorted negatives, `m=floor(budget*n)`, `nextafter(s[m], +inf)` full precision, budget 1→min(neg), budget 0→above max, records `threshold`, `m`, `achieved_val_use_calib`, `tie_count_at_threshold`, `degenerate`, `threshold_dtype`, `comparison`; rejects invalid budgets.
- `gate_v2.feature_rows/feature_score` golden vectors; `select_budget` fixed-order calib-only selection; `make_gate_artifact`/`validate_gate_artifact` schema v2 with feature/window/key_mode/sdr_k/store digest; rejects null/unknown/mismatch; no bare threshold in manifest.
- `provenance.check_gate_artifact` verifies content digest for v2, bytes/episodes for v1; active 1× v1 gate correctly reports `stale` (`artifact=1135555 store=1135491`), v2 reports `ok` with content digest checked.
- `live.store_content_sha256` header `{dim,key_mode,sdr_k,n_rows,n_docs}` + packed keys + int64 vals + int64 doc_ids; stable round-trip, changes on permutation/book replacement; manifest channel info carries both file sha and content sha.

### 3.3 Full pre-registered calibration (Batch B/C-1, actual run)
Split config `configs/x10_eval_splits.json` validates: store 40 docs, digest match, store vs val disjoint, 4 calib / 9 unseen disjoint; `configs/x10_eval_splits.json` sha `a1e32e71…3fb4a`.
```text
$ python3.13 eval_x10_gate.py --out cortex_v2/memory_gate_16k_x10_compressed_v2.json
[gate_v2] assertions ok; digest=79a072842927 docs=40
[gate_v2] pools pos=800 neg_cal=300 neg_hold=300
[gate_v2] selected=0.25 elapsed=131.5s
[gate_v2] wrote report cortex_v2\memory_gate_16k_x10_compressed_v2.report.json (+ artifact=True) in 133.9s
```
Provisional artifact summary:
```text
feature margin38 auc 0.8009
selected budget 0.25 threshold 0.06750800460577012 achieved_val_use_calib 0.25 tie_count 1 calib_tpr 0.7475 calib_pos_book_floor 0.5 calib_neg_book_fpr_max 0.3067 degenerate False
artifact schema gate_v2 feature margin38 threshold 0.06750800460577012 val_false_use_budget 0.25 n_calib 300 n_holdout 300 achieved_val_use_calib 0.25 achieved_val_use_holdout 0.27 tie_count_at_threshold 1 tpr_at_budget 0.7475 degenerate False budget_status provisional store_content_sha256 79a07284292762a9ce05370a70b9c4c852cd4a903345ef45017b735f6c755e1e
fpr_by_len {'<8': {'n': 88, 'rate': 0.4205}, '8-16': {'n': 117, 'rate': 0.2991}, '16-32': {'n': 85, 'rate': 0.1059}, '32-64': {'n': 10, 'rate': 0.0}}
pos_book_floor 0.5 neg_book_max_fpr 0.36
provenance_status current
```
This artifact is **provisional / not wired**; active `.5607` gate untouched. Overall holdout point .27 ≤ .28, TPR .7475, floor .50, val-book max .36 pass V3 A point criteria, **but the `<8` length-bin FPR is .4205 > budget+.10 (.35)**, so V2-D1 length-conditioning is an unresolved fail; see §7.

---

## 4. Corrected 10× eval split / tasks / harness (Batch B)

```text
$ python3.13 build_eval_x10.py
counts: stream_clean 280, unseen 180, aligned 48, lora_trained 40, train_flag 60
per_book: every listed book 20/20/8/20/10; in_prefix: "280/280"; legacy_overlap: 0
prompt_len stream_clean: min 5 median 15 max 46 | unseen: min 5 median 14 max 44
task_sha256: 3db0a702f302bec63304ccfd37a2f45370dbde37470b95de71c7b16075482a04
```
`configs/x10_eval_splits.json` assertions/test pass. Harness smoke:
```text
$ python3.13 eval_x10.py --split aligned --modes gated --exact-policy off --out .../eval_aligned2_off.json
[eval_x10] wrote ... modes=['base', 'gated'] tasks=48 elapsed=20.5s
[base] n=48 micro=44/48=0.9167 macro=0.9167 used=0 changed=None flips=+0/-0 p=None
[gated] n=48 micro=48/48=1.0000 macro=1.0000 used=48 changed=4 flips=+4/-0 p=0.125

$ python3.13 eval_x10.py --split aligned --modes gated --exact-policy on --out .../eval_aligned2_on.json
[base] n=48 micro=44/48=0.9167 macro=0.9167 used=0 changed=None flips=+0/-0 p=None
[gated] n=48 micro=48/48=1.0000 macro=1.0000 used=48 changed=4 flips=+4/-0 p=0.125
```
**Do not treat this as a passing aligned control or a 10× quality result**: base .9167 is too high (task/distractor design), and exact_on/off are identical because the primary 10× store is surprise-50 pruned (block-prefix keys often pruned) and the intended exact/span path is not exercised. Full `stream_clean` 280 / `unseen` 180 / `LOBO` / `1x_gated` runs were **not** executed; see §7.

---

## 5. Regression baselines (final tree)

### 5.1 QA / retrieval (outputs in scratch `build2/`, active QA JSONs untouched)
```text
$ python3.13 eval_retrieval_qa.py --out .../retrieval.json
[lexical] pass 30/30 | doc 20/20 | kw 20/20 | answered 20/20 | neg-abstain 10/10

$ python3.13 eval_qa_set.py --qa-set qa_set.json --out .../qa_all.json
[lexical] overall 163/163 (100.0%) | pos pass 123/123 | neg abstain 40/40
  dev: 113/113 | test: 50/50
$ ... --qa-set qa_set_holdout.json -> overall 163/163
$ ... --qa-set qa_set_unseen.json  -> overall 164/164
$ ... --qa-set paraphrase_qa.json  -> overall 10/16 (pos 6/11, neg 4/5)
$ python3.13 eval_qa_set.py --hybrid --out .../qa_hybrid_final.json
[hybrid] overall 163/163 (100.0%) | pos pass 123/123 | neg abstain 40/40
```
Exact baseline match: retrieval 30/30, lexical 163/163, holdout 163/163, unseen 164/164, paraphrase 10/16, hybrid 163/163.

### 5.2 1× gated cloze (legacy 96 tasks, gate .5208, `gate_feature=top1_mean`, exact off)
```text
$ PYTHONPATH=. python3.13 .../build2/run_1x_cloze.py
gate 0.5208 rows 15936
base: acc 0.3229167 (31/96), mem 0.30, unseen 0.3611, used 0, changed 0
gated: acc 0.3645833 (35/96), mem 0.35, unseen 0.3889, used 73, changed 10
ungated: acc 0.3541667 (34/96), mem 0.3333, unseen 0.3889, used 96, changed 11
elapsed 70.8s
```
Matches baseline `gated .3646 / used 73`; base 31/96 unchanged. Note `changed` is a new task-level metric (argmax differs from base); legacy report only recorded used.

### 5.3 8k fallback / optimizer
- `chat.py` fallback now sets `OWN_EXACT = Path("cortex_v2/episodic_memory_8k_sleepraw.pt")`; verified file headers: 31,744 rows, dim 384, sdr_k 64, 4 docs (not 31,868). Simulated 8k-only startup not run.
- `OwnCortex` drops `ck["optimizer"]`/`ck["eval"]` after load and calls `torch.cuda.empty_cache()` (code change; GPU peak re-measure not re-run this build).

---

## 6. Active-artifact immutability
`_v4_artifact_check.py` final: `non-source artifacts changed vs baseline manifest: []`; `stray sidecar/tmp files in cortex_v2: []`. Active 1×/10× stores, gates, QA JSONs, benchmark results untouched; new v2 gate file and session path are ignored by `.gitignore`; no session store was created by the status-only smoke.

---

## 7. Known unresolved issues (with evidence / scope)

1. **Gate v2 provisional length-bin failure.** `<8`-token holdout FPR .4205 > .25+.10=.35 (artifact above); no length-conditioned thresholds implemented. Artifact is `budget_status="provisional"`, not wired; active `.5607` still invalid per V3-V2. Need length-conditioned threshold or fail gate merge; see `fpr_by_len_bin` in `cortex_v2/memory_gate_16k_x10_compressed_v2.report.json`.
2. **Full corrected x10 eval not run.** Task file + full harness exist; only aligned 48 smoke run. `stream_clean` 280 / `unseen` 180 / LOBO / 1x_gated full modes deferred (GPU job budget and remaining runtime); no 10× quality/gated improvement claim. Aligned control construction currently yields base .9167 and exact_on==exact_off; it does not satisfy V3 E05 and is not used as a veto-lifting result.
3. **Stale active 1× gate artifact.** `memory_gate_16k_compressed.json` bytes field 1,135,555 vs store 1,135,491; `provenance.check_gate_artifact` marks it stale; docs check 14/15. Not modified because active artifacts frozen; requires regeneration/marking by owner.
4. **Legacy ad-hoc 10× evidence.** `memory_x10_results.json` / `x10_gate_results.json` untouched (active/legacy) and README labels the 96-task legacy set contaminated/in-store; no script-produced replacement full result.
5. **SpanStore v4 / horizon tests.** Not implemented (DECISIONS Phase 2). `exact_thresh`/tie scan implemented; full V2-R01/R04 boundary/horizon test suite not added; no "context-stable exact recall" claim made.
6. **Real cache resume / scale chunk job not run.** `load_token_cache` validation/migration and `do_read` orphan repair/finalize row checks are unit/mock tested only (`Ran 50 tests`); real `do_read(16,20)` scratch run and active-cache migration intentionally not executed to avoid touching data caches.
7. **Manifest idempotence tension.** Manifest has no wall-clock `created` and no full docs blob, but a fresh `generation` uuid per save makes manifest bytes differ across two saves of identical content (required by V1-T31 mixed-generation detection). `docs_sha256`/content digests are stable; V2's strict "manifest byte-identical" test may still need a definition excluding `generation`.
8. **Session read/save end-to-end chat smoke.** Status-only smoke verified read-only benchmark no-op and session-copy cap/path; `/own read` through chat into session store was not executed (would create a real user session store); unit tests cover protected guard/session-allowed path and dual save. `/own sleep` stale warning depends on manifest lora_sha; an unsaved session copy with `manifest=None` reports `store_stale=False`.
9. **Docs residual.** 14/15 docs check; README table/chat/x10 caveat updated, but older sections still contain historical numbers/claims; `readme_copy.md` is synced to README. `cortex_v2/memory_gate_16k_compressed.json` bytes mismatch remains as above.
10. **8k-only simulation not run.** Fallback constants verified statically (`OWN_EXACT` line) and 8k file headers verified (31,744 rows/d384); full fallback startup smoke deferred.
11. **Optimizer release GPU measurement not re-run.** Code releases optimizer/eval state; earlier baseline peak 1,550 MB (x10 comp + x10 raw exact + task cortex); new peak expected ~1,040 MB but not measured this build.
12. **`x10_gate_results.json`/`memory_x10_results.json` not marked in-file.** README labels them legacy/ad-hoc; active files untouched per constraints.

---

## 8. Commands used (reproducible)
```bash
cd C:/Users/User/OneDrive/Desktop/Experiment
python3.13 -m py_compile live.py cortex_v2.py chat.py compress_memory.py scale_memory_x10.py \
  span_prune_memory.py verifier.py gate_v2.py provenance.py eval_x10_gate.py build_eval_x10.py \
  eval_x10.py retrieval_qa.py pretrained_brain.py roam.py tests/test_phase0_safety.py tests/test_phase0_consensus.py
python3.13 -m unittest discover -s tests -p "test_phase0*.py" -v
python3.13 council/runs/2026-12-22_root_x10/_v4_artifact_check.py
python3.13 council/runs/2026-12-22_root_x10/_v4_docs_check.py
python3.13 build_eval_x10.py
python3.13 eval_x10_gate.py --out cortex_v2/memory_gate_16k_x10_compressed_v2.json
python3.13 eval_x10.py --split aligned --modes gated --exact-policy off --out .../eval_aligned2_off.json
python3.13 eval_x10.py --split aligned --modes gated --exact-policy on --out .../eval_aligned2_on.json
python3.13 eval_retrieval_qa.py --out .../retrieval.json
python3.13 eval_qa_set.py --qa-set qa_set.json --out .../qa_all.json
python3.13 eval_qa_set.py --qa-set qa_set_holdout.json --out .../qa_hold.json
python3.13 eval_qa_set.py --qa-set qa_set_unseen.json --out .../qa_unseen.json
python3.13 eval_qa_set.py --qa-set paraphrase_qa.json --out .../para.json
python3.13 eval_qa_set.py --hybrid --out .../qa_hybrid_final.json
PYTHONPATH=. python3.13 .../build2/run_1x_cloze.py
# read-only probes:
PYTHONPATH=. python3.13 .../build2/real_probe.py
PYTHONPATH=. python3.13 .../build2/prune_raw_probe.py
PYTHONPATH=. python3.13 .../build2/gate_check_probe.py
```
No commit/push; no data/store deletion; active benchmark artifacts unchanged.
