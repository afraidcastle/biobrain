# V1 Re-Verification — Storage & Serialization (BUILD2)

**Role:** Adversarial Verifier V1 (Storage & Serialization) — re-verification round
**Inputs read:** `BUILD2.md`, `verify_v1_storage.md`, `discussion_v1_storage.md`, `verify_v2..v4`, `discussion_v2..v4`, `discussion_builder_1.md`.
**Tree verified (hashes at start and throughout; the tree did not change during the run):**
`live.py 7c05fa14ee0f`, `cortex_v2.py 1964209afd50`, `compress_memory.py 18395c9699ae`, `scale_memory_x10.py 8d7e5e9c5b52`, `span_prune_memory.py 8726aea302b7`, `chat.py ce488a48cadc`, `verifier.py 22c7a220304e`.
**Mode:** read-only on repo; CPU-only probes; scratch writes only. No source edits. Unit suite run: `python3.13 -m unittest discover -s tests -p "test_phase0*.py"` → **Ran 50 tests in 1.73s, OK**. Chat status-only smoke run (`printf '/own status\n/exit\n' | python3.13 chat.py --broca-epochs 1`, 4.6 s).
**Evidence in this run dir:** `_v1_rev2_core.py` / `_v1_rev2_core.log` (52 checks), `_v1_rev2_aux.py` / `_v1_rev2_aux.log` (48 checks), `_v1_rev2_extra.py` / `_v1_rev2_extra.log` (real x10 + 4k ambiguity), `_v1_rev2_misc.py` / `_v1_rev2_misc.log` (content-digest stability, `exact_overlap_min`, protection classification). 100 scripted PASS/FAIL checks plus targeted print probes, the 50-test unit suite and the chat smoke; every claim below maps to a `[PASS]/[FAIL]` line in those logs.

## 0. Verdict

**All eight V1 hard vetoes are lifted.** V1-01 … V1-11 are RESOLVED with independent evidence (not builder self-report): capacity precedence preserves saved caps on the real 10× store (160,864 → 160,867 on a 3-row write, cap `500000`, origin `saved`), empty SDR stores save→load (including an empty exact channel reported as `empty:0`), `sdr_k` is authoritative (`self_sim_min=1.0`, exact fraction 1.0), load errors are loud (dim/vocab/rows/negative/corrupt/missing, strict-manifest rejects before any `torch.load`), stale manifests suppress companions and refuse re-blessing, the save transaction is atomic under an injected exact-temp failure (primary/manifest/exact byte-identical, no tmp leftovers), `read_tokens` stages compute (mid-doc failure → zero mutation) and `replace_doc` preserves the old doc on failure, `span_prune` writes `keys_shape=[rows, 512]`, cache validation rejects short/OOV/int32/2-D/empty and migrates legacy read-only-correctly, prune hits an exact per-doc budget (10× raw: 318,680 → 159,360, all 40 docs = 3,984), and benchmark artifacts + sidecars are byte-identical after all probes and after the chat smoke.

**One new merge-blocking regression (N1)** and one medium fix (N2) were introduced by the fixes; three smaller issues (N3, N4, N6) and several informational notes follow. With N1 counted as a veto, the PASS gate ("≥4.0 and zero unresolved vetoes") is **not yet met**; the numeric weighted score is 4.10. Fixing N1 (≈3 lines) and N2 (≈6 lines) makes BUILD2 merge-ready from V1's side.

## 1. Prior findings — status with evidence

| ID | Status | Independent evidence (final BUILD2 tree) |
|---|---|---|
| V1-01 capacity | **RESOLVED** | `[PASS] M1_T01/T01b/T02/T02b/T03/T03b/T03c/T04/T05/T05b`; `[PASS] M1` real x10: `rows 160864 → 160867`, `cap 500000 origin saved`; save→reload persists `max_items=100000, origin=saved, version=4`; requested cap ignored on load + warning, `strict_capacity=True` raises; `set_cap=True` explicit override; `truncate=True` drops 40 rows with warning & `origin=truncated`; exact channel keeps own cap (1000 vs primary 500000); default write raises `OverflowError`, `drop_oldest` opt-in yields `[2..6]`. |
| V1-02 empty SDR store | **RESOLVED** | `[PASS] M2_T06` empty SDR `shape=[0,32]`; `T06b` dense; `T06c` empty brain save→load `status {gist: loaded:0, manifest: ok}` no warnings; `T07` empty exact loaded `empty:0`; `T07b` read writes into it (primary 19 / exact 9); `T07c` persisted & reloaded `loaded:9`. |
| V1-03 benchmark immutability | **RESOLVED (for benchmark artifacts)** — new legacy regression N1 | `[PASS] M10_T31…T31e`; protected paths raise `ValueError` and target sha unchanged; session path allowed & cleaned; `[PASS] M12_T37` 36 non-source manifest entries unchanged (`changed_non_source=[]`), `T37b` no sidecars in `cortex_v2/`. Chat smoke: `episodes=15936 docs=4 cap=500000 origin=session | store=cortex_v2\user_memory\user_memory_16k.pt (session-copy)`, exact session copy 31,868 / cap 500000, `manifest=none`; **no session files or sidecars created**. |
| V1-04 silent empty + clobber | **RESOLVED** | `[PASS] M3_T10` row mismatch raises with path; `T10b` negative vals; `T10d` corrupt error names path (`RuntimeError: could not load episodic store …corrupt.pt`); `T11` vocab raises; `T11b` dim raises (`refusing silent empty load`); `T11c` missing path `FileNotFoundError`; `T11d` `allow_missing=True` → `failed:missing` & save refused; `[PASS] M4_T12` strict manifest rejects with **0** `torch.load` calls. |
| V1-05 sdr_k authority | **RESOLVED** (partial for OwnBrain dense migration — see N2) | `[PASS] M3_T08` store k=4 loaded at default 64 → `brain_k=4, mem_k=4, ignored=64`, warning; `T08b` `max_sim_min=1.0, exact_frac=1.0`; `T09` `EpisodicMemory` dense→SDR in-place save refused, source sha unchanged; `T09b` copy to new path ok. `M11_T34` legacy loads self-sim 1.0. |
| V1-06 prune ties/budget | **RESOLVED** | `[PASS] M7_T27` uniform 4000→2000 with `meta.pruning {mode, frac, budget_mode: half_up, rows_before/after}`; `T27b` two-value 4000→2000; `T27c` tie-break index asc `[0..4]`; `T27d` odd docs `{0:1,1:2,2:3,3:4,4:5,5:6}`; `T27e` frac −0.5/1.01/NaN → `ValueError`; `T27f` frac 0 → 0 rows + per-doc accounting; `T27g` n=1→1; `T27h` empty returns copy with accounting; `T27i` cap never lowered; `T27j` repeat deterministic; `T28` **real 10× raw: 159,360 rows, per-doc min=max=3,984, 40 docs, 0.14 s**. |
| V1-07 manifest staleness | **RESOLVED** | `[PASS] M4_T13` stale primary → `manifest=stale, exact=None, manifest_trusted=False, gist loaded:18`; `T13b` save refused without override; `T13c` `accept_mixed_generation=True` allowed; `T14` generation mismatch (sha+content match) → `stale` + exact suppressed; `T15` corrupt manifest → `unreadable`, conservative (exact not wired even with explicit path). |
| V1-08 save transaction | **RESOLVED** | `[PASS] M5_T16` docs with `Path`/`np.float32`/tuple coerced (`p='x\\y'`, `np=0.5`) and saved; `T17` injected exact-temp failure → `primary_same=True manifest_same=True exact_same=True`, `leftover=[]`; `T19` manifest schema: no `docs` blob, no `created`, has `docs_sha256`, `doc_ids`, `per_doc_rows`, `content_sha256`, `generation`, `max_items_origin`, filename-only `file`; `T20` file sha changes per save due to generation (`content_sha256` and `docs_sha256` stable — `_v1_rev2_misc.log`); `T21` v1-style manifest still loads (`ok`, exact 10 rows, docs 2). |
| V1-09 per-doc atomicity | **RESOLVED** | `[PASS] M6_T22` `block=1` ValueError; `T22b` 1-token read preserves 18 rows/1 doc; `T23` injected mid-doc failure → `rows=18 docs=1 next=1` (zero mutation); `T24` replace + mid-doc failure → old rows & title `A` intact; `T24b` duplicate raises; `T24c` replace ok (11 rows, title NEW); `T25` exact-channel cap pre-check → primary 0/exact 0; `T26` dirty flag set/cleared. |
| V1-10 span keys_shape | **RESOLVED** | `[PASS] M8_T29` 1× raw → `keys_shape=[15936, 512]` (`keys=[15936,64]`), 4 docs, 0.02 s; `T29b` reload no `keys_shape` warning; `T29c` `run_stats([])` zeros; `T29d` no tmp; `T29e` 10× raw → 40 docs, `keys_shape=[159360, 512]`, 0.25 s. |
| V1-11 cache validation | **RESOLVED** | `[PASS] M9_T30` valid legacy `pg730.npy` (7,968 ids) accepted, file unchanged with `migrate=False`; `T30b` migrates to `\x93NUMPY` atomically; `T30c` valid npy accepted; `T30d/e` short npy/legacy rejected; `T30f` id 16384 rejected at vocab 16384; `T30g` int32 rejected; `T30h` 2-D rejected; `T30i` empty rejected; `T30j` `tokens_for_book` uses valid cache without re-encode; `T30k` invalid cache re-encoded once and rewritten as npy. |
| V1-12 docs metadata | **PARTIAL** (low) | Provenance added (`n_chars`, `text_sha256`, `text_source`) — `[PASS] M11_T33/T33b`; 10× store: 40/40 docs have provenance (`T33c`). But `docs[d]` still has **no `rows`** field; `n_tokens=7967` while actual rows = 4024 (per-doc truth lives only in manifest `channels.primary.per_doc_rows`, and load checks it: `per_doc_rows mismatch` warning). No warning for a docs entry with zero rows. All 40 docs report `text_source=stored_prefix_only` (stored text is the 8,000-char prefix; full text resolvable via `data/gutenberg_raw` — honest but coarse). |
| V1-13 load validation | **RESOLVED** | `M3_T10/T10b/T10c` row mismatch, negative vals, `keys_shape repaired: stored=[8, 64] actual=[8, 32]`; `T11/T11b` vocab/dim; `M11_T34` all 9 legacy v2/v3 artifacts load with cap preserved (4k 31748, 8k 31872, 8k_compressed 7936, 8k_sleepraw 31744, 16k raw 31872, compressed 15936, sleepraw 31868, span50 15936 + repair warning, x10_comp 160864/500000). Note: 4k exact fraction 7/12 is **by design** — 5 self-queries hit SDR code collisions with conflicting targets → `exact_ambiguous` → `exact=False` (V2-06 tie scan; verified ambiguous count 5). |
| V1-14 missing path | **RESOLVED** | `M3_T11c/T11d`; also real x10 wrong path previously silent is now `FileNotFoundError`. |
| V1-15 version | **RESOLVED** | `payload version=4` (+ `max_items_origin`, `max_items_saved`, `overflow`); test documents old-loader `int(None)` failure; v2/v3 payloads still load (`[PASS] M5_T21`, `M11_T34`). |
| V1-16 manifest | **RESOLVED** | No full docs blob / no `created`; `docs_sha256`, `doc_ids`, `docs_count`, `per_doc_rows`, `content_sha256` + file `sha256`; channel refs basename-only; `content_sha256` stable across two saves of identical content while file sha changes (generation); manifest byte-idempotence therefore not expected — BUILD2 §7.7 documented; V2's test needs the same definition. |
| V1-17 atomic details | **RESOLVED** | `_fsync_parent_dir`, `_replace_with_retry` (5 attempts), stale-tmp GC >24h in `_atomic_torch_save`; `T17` failure atomic + no tmp. Minor: `OwnBrain.save` final channel renames use plain `os.replace` (no retry) while `_atomic_torch_save`/`_atomic_write_json` use the retry helper; directory fsync happens in `_atomic_torch_save` on the tmp dir (same dir). |
| V1-18 aliases | **RESOLVED** | `[PASS] M10_T32` `{exact_path, sidecar_name, hardlink, case_exact: True, case_primary_allowed: True}`: exact path, `.exact.pt` primary name, hardlink to exact (via `os.path.samefile`), and case-variant of exact all raise; case-variant of the primary is treated as the same store (correct). Junction/8.3 names untested. |
| V1-19 empty exact | **RESOLVED** | see V1-02; `status exact: empty:0`, writable, persisted. |
| V1-20 resume/finalize | **RESOLVED (code + mock tests; real chunk run not executed)** | `do_read` skips only when `meta` exists and `rows == n_tokens`, otherwise `replace_doc=True`; `do_finalize` rejects per-doc row mismatch, missing docs/rows, extra docs; GATE/RES via `_atomic_write_json`; prune accounting copied into meta. Unit test `test_do_read_repairs_orphan_rows_and_finalize_checks_rows` passes. Residual evidence gap: BUILD2 §7.6 states a real `do_read(16,20)` scratch chunk was not run — I did not run a GPU chunk either. |

## 2. Hard-veto verdict

| Veto | Status | Basis |
|---|---|---|
| VETO-1 capacity | **LIFTED** | M1_T01–T05 + real x10 |
| VETO-2 empty stores | **LIFTED** | M2_T06–T07c |
| VETO-3 benchmark immutability | **LIFTED** | M10_T31–T31e, M12_T37/T37b, chat smoke |
| VETO-4 no silent empty/clobber | **LIFTED** | M3_T10–T11d, M4_T12 |
| VETO-5 sdr_k | **LIFTED** | M3_T08/T08b/T09 |
| VETO-6 resume/span/cache | **LIFTED** | M8_T29–T29e, M9_T30–T30k, M7_T28 |
| VETO-7 manifest trust/commit | **LIFTED** | M4_T12–T15, M5_T16–T21, M5_T18 |
| VETO-8 per-doc atomicity | **LIFTED** | M6_T22–T26 |

**New conditional veto N1** (introduced this build, see §3). No original V1 veto remains open.

## 3. New issues found in BUILD2

### N1 — HIGH (new V1 veto): legacy user stores are misclassified as protected benchmark artifacts

`live.py:240-242` protects any repo-root file `episodic_memory*.pt`. The two root files `episodic_memory.pt` (478,377 B, 12:20) and `episodic_memory_gpt2.pt` (167,775 B, 10:02) are **legacy user stores**, not benchmark fixtures (they are absent from `_v4_baseline_manifest.json`, gitignored, and V4-T9 expects `/read` on a scratch `episodic_memory.pt` copy to work). Verified from repo root:

```
$ python3.13 -c "... protected_artifact_reason('episodic_memory.pt') ..."
reason root episodic_memory.pt: benchmark store
reason episodic_memory_gpt2.pt: benchmark store
EpisodicChat.save() -> ValueError refusing to write protected benchmark store: episodic_memory.pt …
```

Consequences (all uncaught on the normal repo-root launch):
- `chat.py:395` `EpisodicChat.save()` → `self.live.memory.save(self.checkpoint)` raises. Callers `chat.py:668` (`/save`, no try — only `input()` is wrapped at `chat.py:625-627`) and `chat.py:1505` (exit) do not catch → after a legacy `/read`, `/save`/exit raise `ValueError` (REPL crash / traceback at exit). `HELP` advertises `/save` (`chat.py:318`).
- `pretrained_brain.py:282` `PersistentPretrainedBrain.save()` raises for default `episodic_memory_gpt2.pt`; `pretrained_brain.py:307` calls `self.save()` at the end of every `read_text` → GPT-2 `/cortex` read raises after ingesting (chat wraps some calls, but the read path itself fails).
- `roam.py:402` `live.memory.save(mem_path)` with default `MEMORY_PATH = episodic_memory.pt` / `MEMORY_PATH_GPT2` raises → `roam` ingest fails at save.

Not a benchmark-integrity issue (benchmark files stay untouched), but a user-facing persistence regression introduced by the protection rule. **Fix (either):** drop the `len(parts)==1 and low.startswith("episodic_memory")` branch in `protected_artifact_reason` (root files are user stores; all benchmark stores live under `cortex_v2/`), or pass `allow_protected_write=True` in `EpisodicChat.save`, `PersistentPretrainedBrain.save`, and `roam.py:402` (plus wrap `chat.py:668/1505` in try/except to be safe). Add a test: `EpisodicChat.save()` with a stub `live.memory` on a tmp checkpoint succeeds; `protected_artifact_reason("episodic_memory.pt") is None` while `cortex_v2/episodic_memory_16k_compressed.pt` is still protected. *(V4-T9 will hit this too.)*

### N2 — MEDIUM: `OwnBrain.save()` can overwrite a dense source in place with the migrated SDR store

`EpisodicMemory.save` refuses to write a migrated store over its source (`[PASS] M3_T09`), but `OwnBrain.save` writes the migrated memory to a **temp** path (`self.memory.save(tmp_primary)`) so that guard never fires, then `os.replace(tmp_primary, path)` replaces the dense source. Verified (`_v1_rev2_core.log`):

```
[FAIL] M3_T09c_ownbrain_migration_same_path_refusal: migrated_on_load=True save_to_source_overwrote=True key_mode_now=sdr
```

Repro: save a dense store to `dense.pt`; `b = OwnBrain(cortex, memory_path=dense.pt)` (default `key_mode="sdr"` → migrates); `b.save(dense.pt)` → file is now SDR. Fix: in `OwnBrain.save`, before staging, if `getattr(self.memory, "_migrated_from_dense", False)` and `Path(path).resolve() == Path(self.memory._source_path).resolve()` → raise unless `allow_migration_overwrite=True` (pass through to `memory.save`), and keep the flag until an explicit copy is saved. Add a test.

### N3 — LOW-MEDIUM: `exact_overlap_min` is computed before the stored `sdr_k` is known, and is persisted stale

`cortex_v2.py:351-352` computes `exact_overlap_min = ceil(exact_sim_thresh * int(self.sdr_k))` from the constructor default (`64`) before loading; the load then sets `self.sdr_k = stored_k` but never recomputes. Verified on a k=4 store loaded with default `sdr_k=64`, `exact_sim_thresh=0.97`:

```
[overlap_min] sdr_k 4 exact_overlap_min attr 63 manifest exact_overlap_min 63 exact_thresh 0.97 expected ceil(0.97*4)=4
```

The value is currently informational (the exact decision uses `max_sim >= thr`), but it is written into the manifest and displayed in `/own status` (`overlap_min=63` is right for the 16k 1× session, wrong for any non-64 store). Recompute after `sdr_k` resolution (and after `exact_sim_thresh` changes), or derive it at read time from `self.sdr_k` and `self.exact_sim_thresh`.

### N4 — LOW: prototype-store load regressed

`OwnBrain(memory_path="cortex_v2/compressed_16k_gelu/proto_512.pt")` now raises `AttributeError: 'PrototypeMemory' object has no attribute 'vals'` at `cortex_v2.py:422` (`if len(mem.vals) > 0:` in the new vocab check). In BUILD1 this path loaded (`type=PrototypeMemory, docs=4, loaded=True`), with `recall_text`/`write` failing later (V1-T25). Fix: guard the vocab/row checks with `hasattr(mem, "vals")`, or raise a clear capability error naming the prototype kind. No test covers proto stores.

### N5 — LOW/INFO: noisy `sdr_k` warning on default loads

Loading any store with stored `sdr_k != 64` through `OwnBrain` (default `sdr_k=64`) produces `requested sdr_k=64 ignored; stored sdr_k=N is authoritative` even when the caller never asked for a k. Harmless (and useful when a caller really passes a different k), but it makes "no warnings" checks fail for legitimate non-64 stores (it tripped two of my own assertions, `M1_T01`, `M5_T21`). Suggest a sentinel default (`sdr_k=None`) so the warning only fires on an explicit request.

### N6 — LOW: `docs[d]` has no `rows`; `n_tokens` remains "tokens read"

See V1-12 (PARTIAL). Manifest `channels.primary.per_doc_rows` and exact `per_doc_rows` carry the truth and `load` warns on mismatch; `docs[d]["n_tokens"]` (7,967) is not row count after pruning (4,024) and no warning fires for a docs entry with 0 rows. Either add `rows` to `docs` at save or rename/document `n_tokens` in the manifest and README so a reader does not compute budgets from it.

### N7 — INFO: content digest excludes `surprises`; capacity origin degrades on load

- `store_content_sha256` covers header + keys + vals + doc_ids, excludes `surprises`/`meta` (documented in the docstring). Two stores differing only in surprises share the digest; fine for recall identity, worth a note wherever the digest is used as a full store fingerprint for pruning/gate provenance.
- `prune_by_surprise` sets `cap_origin="pruned"`, but `_respect_capacity` on load rewrites `cap_origin` to `"saved"`/`"unbounded"` (max_items_saved retains the original). If manifest `max_items_origin` is meant to explain provenance after a round-trip, preserve `"pruned"`/`"truncated"` when no explicit override was applied.

### N8 — INFO: residuals already acknowledged by BUILD2

Manifest/channel **file** sha changes on every save of identical content (generation token in meta); `content_sha256` and `docs_sha256` are stable (`_v1_rev2_misc.log`). V2's byte-identical manifest test needs a definition excluding `generation`/meta. Real `do_read(16,20)` scratch chunk and real `/own read` through chat session were not executed (mock/status-smoke only); V4/Chair should run one scratch chunk. Legacy `span50/64` emit a `keys_shape repaired` warning on load (expected; artifacts untouched).

## 4. Test-suite review: do the rewritten tests test fixed behavior?

Yes — no defect-pinning found in the rewritten/added tests (I read `tests/test_phase0_safety.py` lines 150-186, 219-242, 324-352, 419-545 and `tests/test_phase0_consensus.py` lines 70-360, 440-507):

- `test_loader_never_lowers_saved_capacity` now asserts 1000/`saved`, explicit `set_cap` 500, `truncate` 5 rows, unbounded stays `None` (previously asserted `None` for a saved cap — now correct).
- `test_stale_primary_manifest_detected` asserts `exact_memory is None`, `manifest_trusted False` and save refusal (previously only status/warning).
- `test_span_store_covers_dynamic_doc_ids_not_range4` asserts `keys_shape == [rows, dim]` (not packed width), `run_stats([])` safe, no tmp.
- `test_prune_by_surprise_never_lowers_capacity` asserts exact half-up counts, uniform 4000→2000, `assertIsNot(empty)`, `ValueError` on 1.5/−0.1 (previously asserted `assertIs` and only linspace).
- Cache tests use valid 7,968-id in-vocab fixtures (`_ids()`), assert rejection of short/OOV and read-only non-mutation (previously fed `[1,2,3,65535,0]` and 4-token caches).
- New consensus tests match my probes: capacity precedence + exact own cap, empty SDR primary+exact `empty:0`, strict manifest with `mock.patch("cortex_v2.torch.load", side_effect=AssertionError)` (proves zero load), generation-mismatch with equal content (primary hash rewritten to hide sha mismatch → only generation catches it), exact-temp failure atomicity, `channel_docs_mismatch`, `sdr_k` authority, row/vocab/keys_shape, protected path + sidecar alias, v4 payload + documented `int(None)` old-loader failure, orphan `do_read` repair + finalize row mismatch, docs provenance + prune accounting, gate_v2 quantile matrix.

Gaps to add (matching N1–N4, none exist today): (1) `EpisodicChat.save`/`PersistentPretrainedBrain.save`/roam default checkpoint on repo-root path + `protected_artifact_reason("episodic_memory.pt") is None`; (2) `OwnBrain` dense→SDR same-path save refusal; (3) `exact_overlap_min == ceil(thr * sdr_k)` after loading a non-64 store and in manifest; (4) proto-store load (capability error or supported). Also a real (mocked is fine) `do_read` twice → identical rows/docs would close the resume evidence gap.

## 5. COUNCIL scores for BUILD2 (V1 storage/serialization; adversarial weights, equal 0.20)

| Dimension | Score | Rationale |
|---|---:|---|
| Correctness | **4.0** | All 8 V1 vetoes and V1-01…V1-11 resolved with independent repros; two real new defects: N1 (legacy persistence regression, high), N2 (dense in-place overwrite, medium); N3 stale derived field; N4 proto regression. |
| Edge-case coverage | **4.5** | 50 tests (30 rewritten + 20 consensus) are genuine and non-pinning; my 100 scripted checks cover capacity truth table, empty primary/exact, generation-equal-content, injected temp failure, tie budgets, cache rejects, hardlink/case aliases. Missing: N1–N4 tests, real chunk resume. |
| Regression safety | **3.5** | 12 active artifacts + gates + QA JSONs byte-identical (36/36 non-source entries; no sidecars); legacy v2/v3 loads self-sim 1.0; 1× cloze/QA results match baseline per BUILD2; **but** legacy chat `/save`/exit, GPT-2 read auto-save and roam ingest now raise on their default checkpoints (N1), and OwnBrain dense source can be overwritten (N2). |
| Performance & footprint | **4.0** | x10 default load 0.14–0.42 s; prune 10× 0.14–0.17 s; span 1× 0.02 s / 10× 0.25 s; exact full-row tie scan 8 queries 32 ms vs 21 ms without exact (CPU, 160k rows); `read_tokens` now single write (staging removes per-block `torch.cat`). Optimizer-release peak not re-measured (BUILD2 §7.11). |
| Maintainability | **4.5** | Versioned v4 payload, manifest schema v2 with format/payload_version/generation/content sha, provenance helpers, explicit cap semantics, docs+README updated, 50 tests. Minor semantics debt: `n_tokens` vs rows, `cap_origin` lost on load, `exact_overlap_min` computed too early. |
| **Weighted** | **4.10** | (4.0+4.5+3.5+4.0+4.5)/5 |

**Vetoes:** none of the eight original V1 vetoes. **One new conditional veto:** N1 (legacy user stores misclassified as protected; breaks `/save`/exit after `/read`, GPT-2 read auto-save, roam ingest) unless the Chair explicitly scopes legacy persistence out of Phase 0 — in which case it must be recorded as a known regression and `HELP`/README changed. N2 should be fixed in the same batch (cheap).

**Gate verdict (V1):** numeric 4.10 ≥ 4.0, but pass requires zero unresolved vetoes → **not yet PASS while N1 is open**. With N1 (+N2, ideally N3/N4) fixed and 4 tests added, V1 will re-run `_v1_rev2_core.py`, `_v1_rev2_aux.py`, `_v1_rev2_misc.py`, `_v1_rev2_extra.py` and the unit suite, and expects to score ≥4.5 with zero vetoes.

## 6. Artifacts in this run dir

- `_v1_rev2_core.py` / `_v1_rev2_core.log` — 52 checks: M1 capacity (incl. real 10× load/save/reload), M2 empty stores, M3 `sdr_k`/migration/validation, M4 manifest-first/stale/generation/corrupt, M5 non-JSON docs/exact-temp atomicity/channel-docs mismatch/manifest schema/v1-manifest compat, M6 `read_tokens` block/staging/replace/capacity/dirty. Result: 47 PASS, 5 FAIL → 2 real (N2 `M3_T09c`, N3 `M3_N1`) + 2 fixture noise (`sdr_k` warning in `M1_T01`/`M5_T21`) + 1 test arithmetic slip (`M6_T24c`, behavior correct: n=10/rows=10).
- `_v1_rev2_aux.py` / `_v1_rev2_aux.log` — 48 checks: M7 prune, M8 span (1× and 10×), M9 cache, M10 protection/aliases/session write, M11 docs provenance/legacy artifacts/proto/perf, M12 artifact integrity. Result: 46 PASS, 2 FAIL → 1 real (N4 proto) + 1 by-design expectation (4k `exact_frac 7/12` from conflicting SDR ties → `exact_ambiguous`).
- `_v1_rev2_extra.py` / `_v1_rev2_extra.log` — 4k ambiguity count (5/12), real 10× default load (`rows 160864 cap 500000 origin saved docs 40 warnings []`), 3-row write (`160867`), save/reload (`cap 500000`, manifest ok).
- `_v1_rev2_misc.py` / `_v1_rev2_misc.log` — content digest stability (file sha differs, `content_sha256` and `docs_sha256` equal, generations differ), manifest has no `created`/`docs`, `exact_overlap_min=63` vs expected 4 for k=4, protection classification outputs.
- Unit run: `Ran 50 tests in 1.728s OK`; chat status smoke 4.6 s with `cap=500000 origin=session`, no session files created; `_v4_baseline_manifest.json` non-source entries all match after all probes (36 checked), no sidecars in `cortex_v2/`.
