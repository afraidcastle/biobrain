# Re-verification V4 — Integration, UX & Runtime on BUILD2

**Run:** `council/runs/2026-12-22_root_x10/` · **Role:** Adversarial Verifier V4 (Integration, UX & Runtime)
**Tree audited:** current working tree after BUILD2 (uncommitted; `git diff HEAD` = 14 modified files, +9 untracked new files incl. `tests/`). No source edits by me; probes only under this run dir. GPU jobs: 3.6 s (verifier/VRAM), 13.7 s (1× cloze) — both far under 3 min.
**Inputs read:** `BUILD2.md`, `verify_v4_integration.md`, `discussion_v4_integration.md`, `discussion_v1_storage.md`, `discussion_v2_gate_memory.md`, `discussion_v3_eval_honesty.md`.
**Final-tree checks:** `py_compile` OK; `python3.13 -m unittest discover -s tests -p "test_phase0*.py"` → **Ran 50 tests in 1.587 s, OK**; `_v4_artifact_check.py` → `non-source artifacts changed: []`, `stray sidecar/tmp files: []`; chat smoke session store inspected then removed (tree clean, `cortex_v2/user_memory/` absent).
**New probes this round:** `_v4_reverify_cpu.py`, `_v4_reverify_cpu2.py`, `_v4_reverify_quote.py`, `_v4_reverify_gpu.py`, `_v4_reverify_cloze.py`, `_v4_reverify_resume.py`, `_v4_reverify_session.py` (+ `_v4_reverify_*_out.json`, `_v4_reverify_chat_stdout.txt`, `_v4_reverify_resume_stdout.txt`).

---

## 0. Verdict

**BUILD2 passes V4 integration/UX/runtime verification with one documented partial and no open blocking veto.**

| Veto | Status | Evidence (current tree) |
|---|---|---|
| **V4-V1** capacity/data loss | **RESOLVED** | probe A: x10 default load `max_items=500000` preserved; 1× default `50000`; 1× with chat's `OWN_MAX_ITEMS=500000` → `50000` (request ignored, saved cap stays 50,000); saved `None` + request → `None`. `_respect_capacity(set_cap=False)` default. Prune per-doc exact (probe3 / cpu): 160,864 → 80,439 = sum of per-doc `floor(n*0.5+0.5)`, all 40 docs exact (doc0 4,024→2,012; 4,149→2,075), `max_items` out 500,000, new object. |
| **V4-V2** benchmark immutability | **RESOLVED** | Protected guard refuses benchmark-pattern writes (`OwnBrain.save` and `EpisodicMemory.save` → `ValueError: refusing to write protected benchmark episodic store`; no probe file left). Session path `cortex_v2/user_memory/` allowed and gitignored. Full chat smoke (`/own status`, `/own quote/ask`, **`/own read <file> 120`**, `/own recall`, `/own task`×2, `/own gen`, `/own mode`, `/save`, `/exit`): benchmark sha check `[]`, no stray sidecars; new session store only under `cortex_v2/user_memory/` (`user_memory_16k.pt` v4, 16,055 rows, `max_items_origin=session`, + `.exact.pt` 31,987 rows + `.manifest.json`); `/save` and exit after the read were no-ops (already saved/dirty false). |
| **V4-V3** exact persistence | **RESOLVED** | 1× dual save→reload from primary alone: exact 31,875 restored, `channel_status={gist loaded:15943, exact loaded:31875, manifest ok}`, warnings `[]`. Empty SDR round-trip `ok rows=0`. Session exact 31,987 persisted + manifest channel rows match. 8k fallback exact wired (below). `/own recall` now labels `mode=gist+fallback, exact_steps=0, fallback_steps=20`. |
| **V4-V4** caller API compat | **RESOLVED** | `sdr_k` authority: store saved k=32 loaded with request 64 → `sdr_k=32`, `ignored_requested=64`, self-sim 1.0. Legacy `/read` handler catches `OverflowError` (static true); `EpisodicChat`/`pretrained_brain` no downward cap; `roam` only sets fresh-store cap; `OwnBrain.save` protected guard + `allow_protected_write`. v4 payload (`version=4`, `max_items_origin`, `overflow`) written; HEAD baseline loader on v4 `max_items:null` fails `TypeError int() … None` (documented rollback), and still loads active 1× v3 store (`15936, 50000`). |
| **V4-V5** 8k fallback | **RESOLVED** | Import-time 8k simulation (16k ckpt hidden): `OWN_CKPT=runs/rental_8k/best.pt`, `OWN_MEM=episodic_memory_8k_compressed.pt`, `OWN_EXACT=episodic_memory_8k_sleepraw.pt` (**31,744 rows, dim 384**), `OWN_GATE=memory_gate_8k_compressed.json`, `OWN_SESSION_MEM=user_memory_8k.pt`, `OWN_TASK_LORA=…_8k/star_lora.pt`; exact dim 384 == cortex d 384. (No full 8k chat session run; constants + headers verified.) |
| **V4-V6** quote index | **RESOLVED** | Duplicate removed (`def find_quotes` count = 1). 40-doc brain index: `index_docs=40`, `snippets=245,902`, build **9.3 s**, "who wrote oliver twist" → **Oliver Twist (doc 16)**, "who wrote bleak house" → Bleak House (doc 0); full text via raw fallback (Oliver Twist 892,341 chars vs 8,000-char stored text). 1× index unchanged (4 docs, 46,770 snippets, 1.5 s). `invalidate_quote_index` called after `/own read` (`chat.py:950`). |
| **V4-V7** resume/cache | **RESOLVED** (new recovery gap → R1) | Real scratch `do_read(0,1)` on 22 MB raw copy: skip run `318,680 rows / 40 docs`, 2.6 s, idempotent; corrupt doc 0 (310,713 rows) → repair run re-adds 7,967 rows in RAM to 318,680; cache validation/migration unit-covered. **New:** repair save refused when a stale manifest exists (R1). |
| **V4-V8** docs honesty | **PARTIAL** | `_v4_docs_check.py` **14/15**: README/PROJECT_INDEX/HELP all pass (16k 15,936/1.136, table, chat section 16k default + quote/mode/task, read-only benchmark + session store, x10 contamination caveat, `readme_copy` sync, `.gitignore` manifest/session, `/own ask` extractive). Sole fail: frozen active `memory_gate_16k_compressed.json` `bytes` 1,135,555 vs store 1,135,491 — documented (BUILD2 §7.3), `provenance.check_gate_artifact` returns `stale: true`. Legacy `x10_gate_results.json`/`memory_x10_results.json` labelled in README but not in-file. |
| **V4-V9** eval symmetry / `used` | **RESOLVED** (residual → R2) | `candidate_scores` 250-token prompt: all candidates `prompt_len=236`, `gate=0.2404`, `alpha_eff=0.2`; scores match explicit shared-`prompt_ids` calls (`[-2.253622, -1.564936, -1.479525]`). `eval_on_cloze` task-level `used`/`changed`. 1× cloze reproduced exactly: base 31/96, **gated 35/96 = .364583, used 73, changed 10**, mem-books .35, "unseen" .3889; ungated 34/96 used 96; 13.7 s. QA/retrieval all match (§4). Residual: `propose_verify` still calls `continuation_logprob` without shared `prompt_ids` (R2). |

**Veto count for BUILD2:** RESOLVED **8/9**, PARTIAL **1** (V4-V8, single frozen-artifact residual), OPEN **0**. No V4 veto blocks merge; V4-V8 lifts by annotating the frozen 1× gate as stale in docs/README (or owner regeneration) and labelling the two legacy x10 result JSONs in-file when touched.

---

## 1. Independent evidence (commands and outputs)

### 1.1 Build/suite/immutability
```
python3.13 -m py_compile live.py cortex_v2.py chat.py compress_memory.py scale_memory_x10.py \
  span_prune_memory.py verifier.py retrieval_qa.py pretrained_brain.py roam.py gate_v2.py \
  provenance.py eval_x10_gate.py build_eval_x10.py eval_x10.py \
  tests/test_phase0_safety.py tests/test_phase0_consensus.py      -> COMPILE_OK
python3.13 -m unittest discover -s tests -p "test_phase0*.py"    -> Ran 50 tests in 1.587s OK
python3.13 council/runs/2026-12-22_root_x10/_v4_artifact_check.py
  non-source artifacts changed vs baseline manifest: []
  stray sidecar/tmp files in cortex_v2: []
```
Protection test (`_v4_reverify_cpu.py`): `protected_artifact_reason(cortex_v2/episodic_memory_16k_compressed_probe.pt)` = "benchmark episodic store"; `OwnBrain.save(probe)` → `ValueError` refused, file not created; `EpisodicMemory.save(probe2)` → refused; `OwnBrain.save(cortex_v2/user_memory/_v4_probe_session.pt)` allowed (primary + manifest; probe cleaned).

### 1.2 Chat session isolation end-to-end (`_v4_reverify_chat_stdout.txt`)
Input: `/own status`, `/own quote who wrote bleak house`, `/own ask who wrote bleak house`, `/own read …/chat_read.txt 120`, `/own recall Call me Ishmael`, `/own task 3+4=`, `/own task sort these numbers from smallest to largest: 3, 1, 2`, `/own gen the`, `/own mode`, `/save`, `/exit` (exit 0).
```
[own] episodes=15936 docs=4 cap=500000 origin=session | … key=sdr sdr_k=64 |
      store=cortex_v2\user_memory\user_memory_16k.pt (session-copy)
[own] exact/verbatim channel: 31868 episodes cap=500000 | store=…\user_memory_16k.pt.exact.pt |
      exact_thresh=0.97 overlap_min=63
[own] channels: {'gist': 'session:15936', 'exact': 'session:31868', 'manifest': 'none'} |
      manifest=none | store_stale=False
[own] gate: feature=top1_mean threshold=0.5208 (window=last min(64,T) prompt, frozen per call)
[own quote] extractive search | 3 match(es): 1. [Bleak House | header | score 34.5839 | cov 1.0 | confident]
[own ask] extractive answer | Bleak House | score 34.5839 | cov 1.0 | corpus_v2
[own] read 119 tokens -> episodes 15936 -> 16055
[own] saved -> cortex_v2\user_memory\user_memory_16k.pt (session store; benchmark stores read-only)
[own recall] 20 tokens, mean sim 0.644 … (episodes=16055, mode=gist+fallback, exact_steps=0, fallback_steps=20)
[own task] adapter=star_lora.pt | kind=arith | fallback (unverified)   -> "3+4==The"
[own task] adapter=star_lora.pt | kind=sort | greedy (unverified)
[saved] + affect -> affect_state.json          (no own save: dirty already cleared by /own read)
```
Post-smoke: artifacts `[]`; session dir files `user_memory_16k.pt` (v4, 16,055 rows, cap 500,000, origin `session`, docs 5), `.exact.pt` (v4, 31,987, cap 500,000), `.manifest.json` (channels primary 16,055 / exact 31,987, docs_count 5, payload_version 4); `git check-ignore` true for both; directory removed after inspection.

### 1.3 Save/manifest/capacity probes (`_v4_discussion_probe.py`, current tree)
- A: `x10_default_max_items=500000`, `x10_rows=160864`; `1x_default_max_items=50000`; `1x_with_chat_OWN_MAX_ITEMS=50000`; saved 1× file `max_items=50000`; saved-None+request → `null`.
- B: `empty_sdr_roundtrip: ok rows=0`.
- C: primary replaced, manifest kept → `manifest_status=stale`, `exact_loaded_rows=null` (suppressed; old 31,870 not paired), warnings `["manifest stale: primary sha256 mismatch", "docs missing for row doc_ids: [0, 1, 2, 3]"]`.
- D: `Path` in docs → coerced, save `ok`, primary+manifest written (no partial commit).
- E: dual save/reload from primary alone: exact 31,875 restored; meta preserved + `generation`/`role`; manifest has `docs_count`, `docs_sha256`, `doc_ids`, `payload_version`, `max_items_origin`, no `created`, no full docs blob; `resave_primary_sha_same=false`, `resave_manifest_identical=false` (per-save `generation` uuid — see R3).
- F: `.gitignore` manifest/session = true.

### 1.4 VRAM / optimizer release (`_v4_reverify_gpu.py`)
| Step | alloc MB | peak MB | reserved MB | s |
|---|---:|---:|---:|---:|
| `OwnCortex` load (optimizer released) | 261.8 | 519.5 | 304.0 | 0.63 |
| + x10 comp gist + x10 raw exact | 767.4 | 767.4 | 832.0 | 0.33 |
| generate 8 tok (x10 dual) | 767.4 | 772.5 | 832.0 | **0.22** |
| + task cortex/LoRA | 1045.8 | 1288.6 | 1104.0 | 0.77 |
| task generate 4 tok | 1045.8 | 1288.6 | 1106.0 | 0.05 |
`ck_has_optimizer=false`, `ck_task_has_optimizer=false`. Versus previous BUILD (1,550.2 MB peak / 1,614 reserved, 0.74 s gen8): **peak −262 MB, gen8 −0.52 s**, still ~2.8 GB headroom on the 4,096 MB card. V4-13 resolved.

### 1.5 Regression baselines (all on current tree, outputs in `_v4_scratch/reverify/`)
```
eval_retrieval_qa.py                         -> pass 30/30 | doc 20/20 | kw 20/20 | answered 20/20 | neg-abstain 10/10
eval_qa_set.py --qa-set qa_set.json          -> 163/163
eval_qa_set.py --qa-set qa_set_holdout.json  -> 163/163
eval_qa_set.py --qa-set qa_set_unseen.json   -> 164/164
eval_qa_set.py --qa-set paraphrase_qa.json   -> 10/16 (pos 6/11, neg 4/5)
eval_qa_set.py --hybrid                      -> 163/163
_v4_reverify_cloze.py (1×, gate .5208, top1_mean, exact off, 96 tasks)
  base .322917 (31/96) used 0 | gated .364583 (35/96) used 73 changed 10 | ungated .354167 (34/96) used 96
```
All match the recorded/expected baselines. Per V3, these QA numbers are a gross-regression guard only, not 10× evidence.

### 1.6 Gate provenance (`_v4_reverify_cpu2.py`)
```
memory_gate_16k_compressed.json        -> stale=true  ["v1 gate bytes mismatch: artifact=1135555 store=1135491"]
memory_gate_16k_x10_compressed.json    -> ok=true     (v1; episodes/bytes match)
memory_gate_16k_x10_compressed_v2.json -> ok=true     (gate_v2; content digest checked)
```

---

## 2. New issues found this round

**V4-R1 (MEDIUM, recovery/UX — affects resume after crash).** A stale manifest blocks `do_read` repair *and even the skip/save path*: after a crash between primary replace and manifest write (manifest is written last), the next `do_read` loads the store as `manifest_status=stale`, repairs in RAM, then `brain.save(RAW)` raises `RuntimeError: refusing to save a store loaded with a stale/untrusted manifest; pass accept_mixed_generation=True to override` (`scale_memory_x10.py:202`, `cortex_v2.py:721`). Evidence (`_v4_reverify_resume.py` / stdout): repair run left on-disk rows at 310,713 while RAM had 318,680; removing the stale sidecar allowed the next `do_read` to repair and save (318,680, 3.3 s). Failure is loud and data is not lost (old primary remains loadable), but the scale build cannot self-heal without manual sidecar deletion or an override flag. **Suggested fix:** `do_read` passes `accept_mixed_generation=True` on the rewrite path after validating row counts, or `OwnBrain.save` treats "full rewrite from a validated load + `replace_doc`" as a new generation; alternatively write the manifest before the primary with a `pending` marker. Owner: builder/V1 (manifest trust is V1-VETO-7); not a V4 veto because V4-V7's stated criteria (idempotent skip, repair rows, cache migration) pass.

**V4-R2 (LOW, residual symmetry).** `propose_verify` (`verifier.py:214`) scores sampled continuations with direct `continuation_logprob(...)` calls without a shared `prompt_ids`. On a 250-token prompt the 1-token candidate uses `prompt_len=250` (score −2.18962) while the 20-token candidate uses 236 (score −1.479525); the `candidate_scores` path uses 236 for all. Only matters for prompts >252 tokens; task-adapter prompts are short. **Fix:** compute `shared_pid` once from `max_new_tokens` (or call `candidate_scores` on the samples). No eval claim depends on it.

**V4-R3 (LOW, provenance/idempotence definition).** Per-save `generation` uuid makes **primary file sha change on a re-save of identical content** (probe E `resave_primary_sha_same=false`, manifest `identical=false`). `store_content_sha256`/`docs_sha256` are stable and `provenance`/split config use content digest, so this is sound — but any external check keyed on file sha across re-saves will drift. **Action:** state in BUILD2/README that provenance keys on content digest, not file sha; define V1-T31 as "content digest + rows/docs stable; generation changes".

**V4-R4 (LOW, docs residual).** Frozen active `memory_gate_16k_compressed.json` retains stale `bytes` (1,135,555 vs 1,135,491); `x10_gate_results.json` / `memory_x10_results.json` are labelled only in README, not in-file. Cannot edit active artifacts under V4-V2; add a README/PROJECT_INDEX "stale marker" note (or provenance `gate_status`) so the V4-V8 partial clears.

**V4-R5 (INFO, x10 flip checklist).** Chat is still wired to the 1× store. When flipping `OWN_MEM` to the 10× store, `OWN_EXACT` must switch to the 10× raw channel (318,680 eps) and `OWN_GATE`/`gate_feature` to the v2 artifact in the same change; otherwise the 1× exact channel (4 books) would sit beside a 40-doc gist and the 1× gate feature (`top1_mean`) would be used with an x10 store. Also note `OWN_SESSION_MEM` is seeded from the active benchmark on first dirty save; a pre-existing `user_memory_16k.pt` from the old store would be loaded instead of the new one (delete or version the session file on flip).

**Non-issues re-checked:** `span_prune` `keys_shape = [rows, dim]` now correct (`span_prune_memory.py:84`), `run_stats([])` guarded, `sharp_generate` uses `gate_use`; `calibrate_gate_for` hardcoded `[:4]` removed (all-doc resolver); `roam.py:349` cap applies only to a fresh store (loaded store goes through `_respect_capacity(set_cap=False)` at `:355`); `pretrained_brain.py:259` fixed.

---

## 3. Corrections / clarifications to my earlier reports

1. **Prune aggregate arithmetic (my probe3 vs BUILD2 §2.3).** `prune_by_surprise(160,864 rows, frac=0.5)` → **80,439**, not 80,432. The extra +7 is the per-doc half-up rounding for 7 docs with odd row counts (each `floor(n/2+0.5)`); per-doc exactness holds for all 40 docs (`per_doc_exact=true`, sum of expected = 80,439). My probe3's `expected_half` used global `floor(total/2)` — wrong comparator; corrected here. BUILD2's raw prune (318,680 → 159,360 = 40×3,984) is consistent.
2. **V4-12/V4-V9 scope.** The gate flip I measured at HEAD is gone; the eval path (`candidate_scores`) now shares one truncated prompt and task-level `used`, and legacy 1× numbers are unchanged. Residual asymmetry only remains in `propose_verify` (V4-R2).
3. **V4-V8 scope.** All README/PROJECT_INDEX/HELP checks (14/15) pass; the only failure is the pre-existing frozen 1× gate `bytes` field, which cannot be fixed without touching a protected artifact — hence PARTIAL rather than OPEN/RESOLVED.
4. **`_respect_capacity` and `OwnBrain(max_items=...)`.** Chat's `OWN_MAX_ITEMS=500_000` is now ignored on the benchmark load (saved 50,000 kept), and the session copy carries `cap_origin=session`/`max_items=500_000`. Verified in probe A and chat status output.
5. **Old-loader rollback.** Baseline HEAD `live.EpisodicMemory.load` on a v4 `max_items:null` payload raises `TypeError: int() argument … not 'NoneType'`; active v3 1× store still loads under the old loader (15,936 / 50,000). Documented rollback behavior confirmed.
6. **Test count/coverage.** 50 tests pass; `tests/` is still untracked in git (new); BUILD2's "real do_read not run" is now covered by my scratch probe (V4-R1 found there).

---

## 4. COUNCIL BUILD2 score — V4 (Integration, UX & Runtime)

Rubric 0–5, equal weights (COUNCIL.md dimensions); evidence above.

| Dimension | Score | Basis |
|---|---:|---|
| Correctness | **4.0** | 8/9 V4 vetoes verified resolved on real stores/chat; cap precedence, manifest trust, session isolation, exact persistence, sdr_k, 8k, quote index, eval symmetry all measured. Deductions: V4-R1 stale-manifest recovery deadlock, V4-R3 resave file-sha ambiguity, V4-V8 partial (frozen gate bytes). |
| Edge-case coverage | **4.5** | 50 tests + my independent probes: empty SDR, stale manifest, non-JSON docs coercion, protected/session paths, 8k-only fallback, 40-doc quote index, resume skip/repair, old-loader rollback, VRAM. Gaps: crash-window recovery, `propose_verify` symmetry, raw_clean cache end-to-end. |
| Regression safety | **4.5** | Retrieval 30/30, QA 163/163, holdout 163/163, unseen 164/164, paraphrase 10/16, hybrid 163/163, 1× cloze .364583/used 73/changed 10 — all exact; legacy `/read` catch, downward caps removed, old loader reads active v3. Minus: 1× gate bytes stale, x10 legacy JSONs not in-file labelled. |
| Performance & footprint | **4.5** | Peak 1,288.6 MB (was 1,550.2) after optimizer release; gen8 0.22 s (was 0.74 s); 1× cloze 13.7 s; 40-doc quote index 9.3 s (245,902 snippets); all GPU jobs < 15 s. CPU path only logic-probed, not full-model timed. |
| Maintainability | **4.0** | Clear `gate_v2.py`/`provenance.py`, docs/tests updated, README synced, sidecars gitignored; minus: 14 modified + 9 new untracked files (incl. `tests/`), manifest/generation semantics need a one-paragraph definition, recovery path needs the R1 handling. |
| **Weighted (equal weights)** | **4.3** | 8/9 V4 vetoes RESOLVED, 1 PARTIAL (V4-V8, documented frozen-artifact residual), 0 OPEN. |

**Veto record for SCORES.json:**
```json
{"role": "V4_integration_ux_runtime", "build": "BUILD2",
 "scores": {"Correctness": 4.0, "Edge-case coverage": 4.5, "Regression safety": 4.5,
            "Performance & footprint": 4.5, "Maintainability": 4.0, "weighted": 4.3},
 "vetoes": {"RESOLVED": ["V4-V1","V4-V2","V4-V3","V4-V4","V4-V5","V4-V6","V4-V7","V4-V9"],
            "PARTIAL": ["V4-V8"], "OPEN": []},
 "new_issues": ["V4-R1 stale-manifest blocks do_read repair save (med)","V4-R2 propose_verify per-candidate prompt truncation (low)",
                "V4-R3 primary file sha changes per save via generation uuid (low)","V4-R4 frozen 1x gate bytes + legacy x10 JSON labels (low)",
                "V4-R5 x10 flip checklist: exact/gate/session pairing (info)"],
 "verdict": "PASS with one documented partial (V4-V8); no open V4 veto"}
```

---

## 5. What remains for the Chair (V4 scope)

1. Clear V4-V8 partial: add a stale-marker note for `memory_gate_16k_compressed.json` (README/PROJECT_INDEX or provenance status in README) and in-file "legacy/ad-hoc" labels for `x10_gate_results.json`/`memory_x10_results.json` when those artifacts are next touched (do not mutate them now).
2. Decide ownership of V4-R1 (do_read stale-manifest recovery): one-line `accept_mixed_generation=True` in `scale_memory_x10.do_read` or a manifest `pending` protocol with V1; add a test that simulates the crash window.
3. Fix or accept V4-R2 (pass shared `prompt_ids` in `propose_verify`), and document V4-R3 (content digest is the provenance key; `generation` changes per save).
4. Commit the new untracked files (`gate_v2.py`, `provenance.py`, `eval_x10*.py`, `build_eval_x10.py`, `configs/x10_eval_splits.json`, `eval_x10_tasks.*`, `tests/`) with the source changes; session dir and v2 gate remain ignored.
5. V3/V2 vetoes remain theirs to lift (corrected split full run, length-bin FPR fail, gate v2 provisional, etc.); nothing in V4 blocks those hand-offs.

*Re-verification commands are reproducible from this run dir: `_v4_reverify_cpu.py`, `_v4_reverify_cpu2.py`, `_v4_reverify_quote.py`, `_v4_reverify_gpu.py`, `_v4_reverify_cloze.py`, `_v4_reverify_resume.py`, `_v4_reverify_session.py`, `_v4_artifact_check.py`, `_v4_docs_check.py`, plus the `eval_*` regression commands in §1.5.*
