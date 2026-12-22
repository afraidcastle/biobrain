# Verify V4 — Integration, UX & Runtime audit (Round 1 / pre-build baseline)

**Run:** `council/runs/2026-12-22_root_x10/` · **Role:** Adversarial Verifier V4 (Integration, UX & Runtime)
**Audited revision:** git `HEAD` = `5b90a8679ae8f1f4e2948a25770ba35af64878de` (pre-Phase-0). Exact copies of the audited modules are in `_v4_baseline/` (`live.py`, `cortex_v2.py`, `verifier.py`, `compress_memory.py`, `chat.py`; sha256 in §8).
**Build state during audit:** the sole builder began editing the worktree at ~19:05 (`live.py`, `cortex_v2.py`, then `chat.py`, `compress_memory.py`, `scale_memory_x10.py`, `verifier.py`, `span_prune_memory.py`). Every probe below runs against `_v4_baseline/` copies so results are reproducible and are **not** a judgement of the half-built tree. All artifacts (`.pt`, gate/result JSONs) were verified unchanged during the audit (§8).
**Method:** read-only inspection + CPU logic probes (`_v4_probe.py`, `_v4_probe2.py`) + one 7 s GPU footprint probe (`_v4_probe_gpu.py`). No source edits. Scratch writes only under `_v4_scratch/`. GPU job: 6.9 s, peak 1,264.9 MB allocated (RTX 3050 4 GB).

---

## 0. Verdict

Baseline HEAD is **not merge-ready** for Phase 0: chat's `/own` path silently destroys 10× memory and rewrites benchmark artifacts on exit. All blocking items are in DECISIONS Phase 0a/0b/0c/2/4 scope, but the *chat integration, UX and caller-compatibility edges* they imply are not yet fully specified there.

| | Count |
|---|---|
| Findings (P0 critical / P1 high / P2 medium / P3 low) | **5 / 5 / 6 / 3 = 19** |
| Vetoes raised | **9 (V4-V1 … V4-V9)** — all must be cleared before merge |

Baseline rubric (integration/UX/runtime slice of HEAD, 0–5): Correctness **1.5** · Edge-case coverage **2.0** · Regression safety **2.0** · Performance & footprint **3.5** · Maintainability **2.5** → weighted mean **2.3**. Target after build: ≥ 4.0 with zero vetoes.

**Top-line:** `chat.py` loads the 160,864-episode x10 store with the default `max_items=50000`, so the very first `/own read` (or the automatic exit-save) collapses it to 50,000 rows and wipes 27 of 40 books (probe P1). `/own read`, `/save` and `/exit` write in place to the active benchmark store; `/exit` saves even when nothing changed (probe B/P2). The exact verbatim channel is written in RAM but never persisted, losing episodes on reload (probe P3). `prune_by_surprise()` produces stores that violate their own `max_items` (probe P4). `/own quote|ask` and honest-mode chat search the hardcoded 1× 4-book quote index, and the lexical fallback is dead code shadowed by a second `find_quotes` (probe P5). The 8k fallback never switches `OWN_EXACT` (probe P6). `verifier.continuation_logprob`'s gate depends on candidate length (probe C), which contaminates any budget sweep.

---

## 1. Ranked findings

### P0 — Critical

#### V4-01 · Chat load lowers capacity to 50,000; first `/own read` destroys 110,864 episodes / 27 books
- **Evidence:** `chat.py:555-557` (`ensure_own` constructs `OwnBrain(cortex, memory_path=OWN_MEM, …)` with no `max_items`); `cortex_v2.py:126` default `max_items=50000`; `cortex_v2.py:166` `mem.max_items = max_items` (unconditionally lowers the loaded store's saved cap 500,000 → 50,000); `live.py:206-209` FIFO-drops oldest rows. Probe P1: load x10 compressed → `episodes=160864`, `max_items=50000`; one `read_text` (7 tokens) → `episodes=50000`, `rows_per_doc[:5]=[0,0,0,0,0]`, `docs_with_zero_rows=27/40`, `docs=41`.
- **Also hits 1×:** probe A — `/own read` default 3,000 tokens: 12th read hits 50,000; doc 0 gone, doc 1 has 46 rows, doc 2/3 clipped (15,936 → 50,000). The exact channel (31,868, cap 50,000) starts dropping after ~18k tokens of reads.
- **Impact:** silent catastrophic data loss + provenance collapse (`docs` still lists 41 docs, `retrieve_sources` can cite books with zero rows).
- **Fix required:** chat passes an explicit cap (`max_items=None` per DECISIONS 0a), `OwnBrain`/`EpisodicMemory.load` never lower a saved capacity, `/own status` prints `rows / cap` per channel. **Test:** P1 + probe A after build (see §4).

#### V4-02 · `/own read`, `/save`, `/exit` mutate active benchmark artifacts; exit saves even with no edits
- **Evidence:** `chat.py:915` (`saved = b.save(OWN_MEM)` right after `/own read`), `chat.py:669-673` (`/save`), `chat.py:1483-1487` (exit: `if ob is not None and ob.episodes > 0: own_saved = ob.save(OWN_MEM)`). `ensure_own()` is called by `/own status`, `/own on`, `/own quote`, `/own ask`, `/own gen`, so *inspecting* the brain and quitting rewrites the store. Probe B: loading a copy of the 1× compressed store and saving it unchanged changes sha256 (`a02c4906…` → `6e7b7148…`) and re-serialises meta. Probe P2: on x10, save also drops unknown meta keys `pruning`, `x10_books` (`OwnBrain.save` builds a fixed 5-key meta at `cortex_v2.py:242-248`) and persists `max_items=50000`.
- **Impact:** benchmark stores/gates become stale relative to each other after any chat; gate provenance (`episodes`, `bytes`, sha) invalid; with V4-01 the exit-save writes the degraded 50k store permanently.
- **Fix required:** separate writable session store (DECISIONS Phase 2/4) or explicit `--save-path`; exit-save only when dirty; preserve unknown meta keys; never write a channel into another channel's path. **Test:** pre/post sha256 of every artifact in §8 after a scratch-config `/own` smoke.

#### V4-03 · Exact verbatim channel is never persisted; episodes written to it are lost on reload
- **Evidence:** `cortex_v2.py:285-286` writes exact channel in `read_tokens`; `cortex_v2.py:237-250` `OwnBrain.save` saves only `self.memory` (no exact channel, no docs update for exact meta). Probe P3: exact `31868 → 31875` in RAM after `read_text`; `save()` writes 1 file; reload with the same `exact_memory_path` → `31868` (7 lost). Prior probe `_probe_save_out.json` (`F_exact_meta_has_docs_after_write=false`, `F_reload_exact_len=null`) confirms exact meta `docs` is never populated. `/own read` prints `[own] saved -> …` unconditionally.
- **Impact:** verbatim recall silently forgets everything read through chat; reloading a session store has no exact channel; UX is actively misleading.
- **Fix required:** save exact channel + its meta atomically with manifest (Phase 0a/2), or print `exact channel: session-only (not saved)`. **Test:** P3 post-build (exact rows/docs equal before save and after reload).

#### V4-04 · `prune_by_surprise` output violates its own `max_items`; 12 % tie inflation
- **Evidence:** `compress_memory.py:34` `max_items=50000` default; `:51-58` constructs empty `EpisodicMemory(…, max_items=50000)` then assigns tensors directly, bypassing any check; `:274` (`compress_memory.main` variant loop) and `reencode_memory.py:107` call it without a cap. `scale_memory_x10.do_finalize` passes `max_items=500_000` explicitly (`scale_memory_x10.py:121`), so only that path is safe. Probe P4: 160,864 rows → 90,357 rows with `max_items=50000`, `capacity_violated=true`; saved `max_items=50000`; chat reload + 3-row write → 50,000 rows. Tie inflation: 90,357 vs 80,432 budget = **+9,925 rows (+12.3 %)** from uint8 surprise ties (`s >= thr` at `compress_memory.py:50`).
- **Impact:** the same data-loss bomb as V4-01 is baked into every compressed store produced by the generic path; "surprise-50" is really surprise-56.
- **Fix required:** cap = `None if src is None else max(src, requested)`; exact per-doc budget with index tie-break; uint16 surprises; invariant test `len <= max_items` on every produced store. **Test:** P4.

#### V4-05 · `overflow="raise"` default will crash legacy `/read` and `benchmark.py --books > 4` (regression to audit)
- **Evidence (builder in-flight diff, `live.py`):** `write()` now raises `OverflowError` above `max_items` unless `overflow="drop_oldest"`. Callers that relied on FIFO: `chat.py:718` `ep.read(sents, …)` has **no** try/except in the `/read` handler (an exception escapes the REPL loop; compare `/own read`, `/cortex read` which are wrapped); `chat.py:344,361` `EpisodicChat(max_items=50000)` + `mem.max_items = self.max_items` (lowering again); `pretrained_brain.py:259` `mem.max_items = self.max_items`; `roam.py:349,355`; `benchmark.py:50,168` (`memory_max_items=50000`, 12k tokens/book → raises on 5th book; README/ROADMAP already say keep runs ≤4 books, but it must be a clean message, not a traceback).
- **Impact:** a change intended to prevent silent loss can turn routine `/read` use into a hard crash if no caller policy is chosen.
- **Fix required:** decide per-caller policy explicitly (`max_items=None` or `overflow="drop_oldest"`), wrap `/read` handler, document `benchmark.py` limit; test `/read` with a store near cap and `benchmark.py --books 5` (expect clean message or success, never traceback). **Owner:** builder + V4.

### P1 — High

#### V4-06 · New save schema is not rollback-safe (`max_items: null`, `overflow`, sidecars) and `OwnBrain.save` drops unknown meta
- **Evidence:** in-flight `live.py` writes `"max_items": None` and `"overflow"` (v3 payload); baseline `EpisodicMemory.load` (`live.py:307` `int(ck.get("max_items", 200000))`) raises `TypeError` on `null`, so any store re-saved by the new code cannot be opened by the pre-Phase-0 scripts. `cortex_v2.py:242` fixed meta loses `pruning`, `x10_books` (probe P2). Builder's `_own_manifest_path`/`_own_exact_path` create `*.manifest.json` / `*.exact.pt` sidecars next to the primary path; `.gitignore` ignores `*.pt` but **not** `*.manifest.json` → new untracked files appear beside benchmark stores.
- **Impact:** rollback hazard; provenance loss; repo hygiene; any external script that reads `max_items` as int breaks.
- **Fix required:** bump store version (v4) or keep `max_items` integer unless explicitly unbounded; merge unknown meta keys on save; either gitignore `*.manifest.json` or keep manifests in the session dir. **Test:** save with new code → load with `_v4_baseline` copy (document expected failure or compatibility); meta diff before/after save empty; `git status` clean after scratch smoke.

#### V4-07 · 8k fallback never switches `OWN_EXACT`; 8k arm silently has no exact channel and no warning
- **Evidence:** `chat.py:56-68` — fallback reassigns `OWN_CKPT, OWN_MEM_RAW, OWN_MEM_COMPRESSED, OWN_MEM, OWN_SEM, OWN_CONF, OWN_GATE_RAW, OWN_GATE_COMPRESSED, OWN_GATE, OWN_TASK_LORA` but **not** `OWN_EXACT` (stays `cortex_v2/episodic_memory_16k_sleepraw.pt`, line 56). Probe P6: `rental_8k` is `d_model=384, V=8192`; 16k exact store is `d_model=512`; `cortex_v2/episodic_memory_8k_sleepraw.pt` exists; `cortex_v2.OwnBrain` dim check (`cortex_v2.py:188`) silently sets `exact_memory=None`. No startup/status message explains the missing channel. Also fallback triggers only if `OWN_CKPT` is missing (`chat.py:58`), not if stores are missing/corrupt; `OWN_GATE` is chosen independently of `OWN_MEM` (`:52-53`), so a compressed gate can pair with the raw store; chat reads only `threshold` and never validates `episodes`/`bytes`/`store`.
- **Impact:** 8k users lose verbatim recall with zero diagnostics; x10 flip can silently pair 1× gate with 10× store (over-triggering).
- **Fix required:** add `OWN_EXACT = cortex_v2/episodic_memory_8k_sleepraw.pt` in fallback; print exact-channel availability and reason; validate gate↔store (`episodes` within tolerance, `bytes`/sha) on load and warn. **Test:** simulate 8k-only by temporary path override in a scratch script; `/own status` must show 8k store + 8k exact channel (31,868 rows), or explicit "no exact channel".

#### V4-08 · `find_quotes` searches hardcoded 1× 4-book index; second `def find_quotes` shadows lexical fallback
- **Evidence:** `chat.py:210` and `chat.py:278` both define `find_quotes`; the later hybrid version wins. `get_quote_index` (`:262-275`) calls `QuoteIndex.from_store()` whose default is `retrieval_qa.py:24 DEFAULT_STORE = cortex_v2/episodic_memory_16k_compressed.pt`. Probe P5: `quote_index_docs=4` while brain has 40 docs; with `retrieval_qa` unavailable, `find_quotes` returns `[]` (dead legacy lexical path lines 210-255). `_QUOTE_INDEX` is cached globally and `/own read` does not invalidate it.
- **Impact:** with a 10× brain, `/own quote`, `/own ask` and honest-mode chat only search the 1× 4 books; questions about the other 36 books abstain as "no confident passage". The fallback failure mode is silent abstention, not an error.
- **Fix required:** index active brain docs (builder snapshot already prefers `from_brain(brain)` + `invalidate_quote_index()` — verify), keep a real lexical fallback or surface an explicit error, remove the dead duplicate. For the 24 x10 train books not in `corpus_v2/stream`, `QuoteIndex._load_doc_text` falls back to 8k-char `docs[id]["text"]` (`retrieval_qa.py:125-131`; docs text truncated at 8,000 chars, `cortex_v2.py:296`) — state this coverage limit in status or load full text. **Test:** P5 post-build + quote query for a book ≥ index 16 (e.g. "Oliver Twist").

#### V4-09 · `sdr_k`/`key_mode` mismatch on load silently reinterprets a store; dim mismatch silently yields an empty brain
- **Evidence:** `cortex_v2.py:163-169` passes its own `key_mode="sdr"`, `sdr_k=64` defaults into `EpisodicMemory.load`; `live.py:309-314` treats requested `sdr_k` as authoritative (`want_k = int(sdr_k) if sdr_k else stored_k`) and constructs the mem with it, so a 32-hot store queried with a 64-hot query gets self-sim 0.5 and exact recall disabled; `mem.sdr_k` is then saved back as 64. Prior probe `_probe_cpu_out.json` A: requested 32 → stored rows are 64-hot (`row_ones_mean=64.0`), `A_self_maxsim=null` (no sim ≥ .97 self), false-exact 2 with top-1 mismatch. Dim mismatch: `cortex_v2.py:165` `if mem.keys.shape[1] == cortex.d:` else **drops** the loaded mem and leaves `self.memory` empty, `loaded_from_disk=False`, no message; `/own status` prints `episodes=0`.
- **Impact:** exact/recall failures look like model quality; a wrong-dim store looks like an empty brain.
- **Fix required:** stored `key_mode`/`sdr_k` authoritative (warn or raise on mismatch with requested), self-query == 1.0 test for every k; on dim mismatch raise or print a clear diagnostic in `/own status`/startup. **Test:** save sdr_k=32 store in scratch, load via `OwnBrain()` default → `sdr_k==32`, self-sim 1.0; load a 384-d store with 512-d cortex → visible error/warning, not silent empty.

#### V4-10 · `OwnBrain.__init__` loads every store twice; `/own status` misleads on channel/persistence/capacity
- **Evidence:** `cortex_v2.py:154-157` `torch.load` of the whole file just to read `kind`, then `EpisodicMemory.load` loads it again (`:163`, `:186`). Measured CPU load 0.13 s for compressed x10; raw x10 0.19 s (`_probe_save_out.json` I) — tolerable, but doubles peak I/O for the 22 MB raw store and any future larger store. `/own status` (`chat.py:838-867`) prints episodes/docs/alpha/k/temp/key/store, exact channel path + sim_thresh, gate threshold — but **not** rows/cap, not whether exact is persisted (it never is), not gate artifact file/episodes/bytes, not a stale-store warning after `/own sleep`; `b.episodes` counts primary only.
- **Impact:** users cannot see the capacity bomb (V4-01), the loss of exact persistence (V4-03), or gate/store mismatch.
- **Fix required:** single load (or `mmap=True`/metadata header), status line listing per-channel `rows`, `cap`, `key_mode`, `sdr_k`, `dim`, persistence (`persisted` / `session-only`), gate file + `episodes`/`bytes` match, and "stale after sleep" warning. **Test:** status output on scratch x10.

### P2 — Medium

#### V4-11 · `/own ask` help/README describes generation+confidence, implementation is extractive-only; `/own ask`/honest chat never call `OwnBrain.ask`; `/own recall` never uses the exact channel
- **Evidence:** `chat.py:302` help: "`/own ask <question>  grounded answer from own cortex, citing its sources + calibrated confidence`"; implementation `chat.py:1022-1050` calls `find_quotes` and prints an abstain message; `OwnBrain.ask` (`cortex_v2.py:404-464`) and `own_mon` are used only by `/ask` (`chat.py:1133-1161`). `recall_text` (`cortex_v2.py:343-358`) queries `self.memory.nearest` (gist store, surprise-50) and otherwise falls back to cortical argmax; `exact_memory` is not consulted (only `generate_text`/`ask` use it). `/own recall` prints "mean sim" with no `used_exact`/fallback flag, so a generated continuation can be read as verbatim recall.
- **Impact:** user-visible promises in help/README not met; `/own recall` looks worse than the dual-channel README claim because it ignores the verbatim channel.
- **Fix required:** either route `/own ask` through `b.ask` (with abstain threshold) or fix help/README; make `recall_text` consult exact channel or print `gist-only` + per-token fallback count; `/own status` says which channels recall uses. **Test:** smoke `/own ask`, `/own recall` after `/own read` of a scratch file; output must match documented behavior.

#### V4-12 · `verifier.continuation_logprob` gate window depends on candidate length (`alpha` flips across candidates)
- **Evidence:** `verifier.py:88-91` left-truncates `pid` by `max_ctx - len(cid)`; `:106` computes gate over `h[:len(pid)]`; so a longer candidate shortens the prompt window and changes the gate; `compress_memory.py:138` counts `used` from `rows[0]` only. Probe C (250-token prompt, 6,000-row store subset, fake cortex, threshold 0.2765): candidate len 1 → `gate=0.2744, alpha_eff=0.0, score=-9.7041`; candidate len 20 → `gate=0.2805, alpha_eff=0.2, score=-9.9272`. Same prompt, different memory use solely from candidate length.
- **Impact:** any gate threshold / budget sweep run through `eval_on_cloze` scores candidates asymmetrically; 10× budget conclusions are not admissible until fixed (DECISIONS 0c, shared with V3).
- **Fix required:** fix one prompt window and one gate per task, applied identically to all candidates; per-task `used` = any candidate alpha_eff > 0; add unequal-length candidate test. **Test:** probe C post-build (gate/alpha_eff equal across candidate lengths); 1× cloze/QA baselines unchanged.

#### V4-13 · Optimizer state retained on GPU in every `OwnCortex`; chat's two-cortex path holds ~514 MB of dead optimizer state
- **Evidence:** `train_cortex.py:136-143` `torch.load(path, map_location=dev)` maps the whole checkpoint to the device; `runs/abl_16k_fullkv_gelu_full/best.pt` keys `model` 168.3 MB + `optimizer` 269.6 MB; `OwnCortex` keeps `self.ck` (`cortex_v2.py:71`). Probe `_v4_probe_gpu_out.json`: base `OwnCortex` alloc **521.5 MB** (`ck_optimizer_mb=257.1`); +x10 compressed +1× exact → **716.5 MB**; 8-token greedy gen 0.74 s (0.092 s/token), ask 8 tok 0.32 s; task brain second cortex+LoRA → **1,261.0 MB**, peak **1,264.9 MB**, reserved 1,314 MB. Fits 4 GB today (headroom ~2.7 GB), but is 514 MB heavier than needed and leaves no margin for a third cortex, x10 raw (326 MB keys) or larger contexts.
- **Impact:** not an OOM today, but the DECISIONS "optimizer state ~270 MB retained" is twice that in chat; any extra model risks OOM on the 4 GB card, and on CPU it wastes 520 MB RAM.
- **Fix required:** drop `ck["optimizer"]` (and `ck["eval"]` if unused) before storing `self.ck`; `torch.cuda.empty_cache()` once after load. **Test:** rerun `_v4_probe_gpu.py`; assert `ck_optimizer_mb==0`, peak two-brain chat ≤ ~800 MB, gen8 ≤ 3 s.

#### V4-14 · Task adapter loads a second full cortex + LoRA on first task prompt; failures retry every prompt
- **Evidence:** `chat.py:565-577` `ensure_task_brain` builds `OwnCortex(OWN_CKPT, lora_path=OWN_TASK_LORA, auto_lora=False)` (another 168 MB model + 270 MB ck on GPU; probe: +544 MB, 0.89 s) and `OwnBrain(tc, memory_path=None)`. `chat.py:1027-1035`, `1065-1080`, `1369-1378`: if `tb is None` (e.g. OOM/load error) the normal chat path silently falls through to honest-mode reply, `/own ask` falls through to quotes; `task_error` is printed only in `/own status`/`/own task`, not at the failure point; each later task prompt retries the load. Task brain has `memory_path=None` → `memory_path=None`, `docs={}`, `episodes=0`, so `generate_text` uses `use_memory=False` and `continuation_logprob` skips memory (`verifier.py:104`) — the memory path is consistent (verified by probe: `episodes=0`, `max_items=50000`, 4-token gen 0.07 s).
- **Impact:** 4 GB OOM risk with dual 16k + exact + raw; repeated load attempts; user misdiagnosis ("task adapter gave a quote answer" instead of "adapter failed to load").
- **Fix required:** print `task_error` at first failed use; make the task adapter share the base cortex (swap LoRA) or load lazily only when a task prompt arrives and free on failure; bound ckpt memory (V4-13). **Test:** scratch run with `OWN_TASK_LORA` missing/corrupt → one clear message, no silent fallback; measure task-brain load + peak.

#### V4-15 · x10 token cache is raw-bytes `.npy`; resume crashes for chunks 10–39; duplicate `doc_id` not rejected
- **Evidence:** `scale_memory_x10.py:59-69` writes `np.asarray(ids, dtype=np.uint16).tofile(cache)` and reads via `np.load(cache)`; probe P7: 24 `raw_clean` books (indices 16–39), 24 cache files; `np.load` fails `ValueError: This file contains pickled (object) data…`; `np.fromfile(..., uint16)` returns 7,968 values. Affected resume chunks: `10-20, 20-30, 30-40`. `do_read` (`:84-103`) has no skip-existing policy; `read_tokens` would raise or duplicate on re-read.
- **Impact:** `--read 16 20` etc. cannot be resumed; the 40-book root cannot be rebuilt/extended without deleting the cache; a chunk that crashes does not leave a resume manifest.
- **Fix required:** `np.save`/`np.load` (or `np.fromfile` consistently), atomic per-doc writes, skip-or-replace existing doc ids, chunk-completion manifest. **Test:** patch `scale_memory_x10.RAW` to a scratch copy and run `do_read(16, 20)` twice → identical row/doc counts, no cache crash (see §4).

#### V4-16 · Gate calibration in the reusable functions only samples 4 stream books regardless of store size
- **Evidence:** `compress_memory.calibrate_gate_for` (`:87`) `stream_files = sorted(...stream/*.txt)[:4]` — used by `scale_memory_x10.do_finalize` (`:131`) for the 40-book x10 store → positives from 4/40 books (10 %), which is the recorded bias (`memory_gate_16k_x10_compressed.json`: pos .631 vs neg .591, val_use .895). `migrate_cortex.calibrate_memory_gate` (`:118-124`) uses `stream_files[:n_books]` where `n_books = len(brain.docs)` but only 16 `.txt` exist in `corpus_v2/stream` → for a 40-doc brain it would silently cap at 16 books. `cortex_v2.py` has no `store_sha256`/positive-book provenance.
- **Impact:** scale-aware gate (Phase 1) built on these helpers inherits the 4-book positive bias and can't prove which books were sampled.
- **Fix required:** calibration sources from the store's `docs` metadata (book ids → text via stream dir or `data/gutenberg_raw`), stratified over all store docs, and record the positive-book list + store sha in the gate artifact. **Test:** gate artifact contains 40 positive book ids for x10; per-book TPR floor reported (V3 owns numeric acceptance).

### P3 — Low / maintainability

#### V4-17 · Legacy 50k caps remain in 3 other code paths, lowering loaded capacity in place
- **Evidence:** `chat.py:361,363` (`EpisodicChat.ensure`: `mem.max_items = self.max_items`), `pretrained_brain.py:259` (`mem.max_items = self.max_items`), `roam.py:349,355` (`= 50000`). All lower a loaded store's saved cap. Under `overflow="raise"` they turn silent drops into raised errors at the cap; under `max_items=None` they re-introduce truncation. **Fix:** never assign downward; respect stored cap or pass `overflow` explicitly. **Test:** load a >50k legacy dense store, assert `max_items` not lowered.

#### V4-18 · Dead/duplicated code & helpers in `chat.py`
- `find_quotes` defined twice (`chat.py:210` legacy lexical, `chat.py:278` hybrid; `_load_doc_text`/`_doc_snippets`/`_QUOTE_CACHE` only serve the dead one); `OWN_MEM_RAW` only used for the OWN_MEM selection ternary; `/own read` help says `0..15` (`chat.py:878`) but x10 has 40 books — indexes ≥16 or the 24 train books are unreachable by index; `/own read` reads by `sorted(OWN_STREAM_DIR.glob("*.txt"))` (16 files) and only the 4 `corpus_v2/stream` books correspond to the 16k store's 0..3 docs. **Fix:** delete dead path or restore as true fallback; x10 index path; document.

#### V4-19 · `/own sleep` invalidates the active store without warning; `/save` then persists stale keys
- **Evidence:** `chat.py:937-1021` trains LoRA and saves `sleep_lora.pt`; nothing re-encodes or flags `memory` (documented only in `reencode_memory.py:1-8`). After sleep, old SDR keys were encoded by the pre-sleep cortex; new `/own read` rows are adapter-aligned → mixed alignment in one store; gate threshold calibrated pre-sleep. **Fix:** print "memory store now stale (run reencode)" and/or block `/save` of the store until re-encoded; status flag `store_stale=true` when `lora` mtime/sha newer than store meta fingerprint. **Test:** `/own sleep` on scratch → explicit stale warning in status.

---

## 2. Vetoes (block merge until the test passes)

| ID | Veto | Pass criterion / test |
|---|---|---|
| **V4-V1** | Chat/load capacity data loss (V4-01, V4-04, V4-17) | `_v4_probe.py` P1/P4 on new code: x10 load → `max_items` not lowered; one read grows rows by n (no cap); prune output `len <= max_items` (or `max_items=None`) and next 3-row write succeeds; 1× 12-read sequence never zeroes doc 0. |
| **V4-V2** | Benchmark artifact immutability (V4-02) | Scratch-config chat smoke (`/own status`, `/own quote`, `/own ask`, `/own read <file>`, `/own recall`, `/save`, `/exit`): pre/post sha256 of all §8 artifacts identical; exit after status-only is a no-op; chat writes only to session path; `git status` shows no new sidecars next to benchmark files. |
| **V4-V3** | Exact-channel persistence / no silent channel drop (V4-03, V4-07) | Probe P3: exact rows+docs before save == after reload; if session-only, `/own status` says so. 8k fallback shows 8k exact channel or explicit reason; dim mismatch prints error. |
| **V4-V4** | API compatibility for all callers (V4-05, V4-06, V4-09) | Every caller in §3 passes its test; `/read` at cap and `benchmark.py --books 5` never traceback; sdr_k=32 store loads with self-sim 1.0; new save files documented as v4 or loadable by baseline; meta keys preserved. |
| **V4-V5** | 8k fallback completeness (V4-07) | Simulated 8k-only start: active store = `episodic_memory_8k_compressed.pt`, gate = `memory_gate_8k_compressed.json`, `OWN_EXACT = episodic_memory_8k_sleepraw.pt` (31,868 rows), no 16k path printed. |
| **V4-V6** | Quote index follows active store (V4-08) | Probe P5: `quote_index_docs == 40` for x10 brain; book ≥16 query returns its book; invalidate on `/own read`; no dead fallback that silently abstains. |
| **V4-V7** | Scale-build resume integrity (V4-15) | Scratch-copy `do_read(16, 20)` twice: no `np.load` crash, row/doc counts identical, no duplicate doc ids; `--finalize` on scratch copy reproducible. |
| **V4-V8** | Docs honesty (V4-16, §6) | Docs-provenance check passes with zero stale numbers; x10 cloze/used figures carry the split caveat until 0c; chat section matches actual defaults/commands; `/own ask` description matches implementation. |
| **V4-V9** | Eval integrity before any gate/budget claim (V4-12, shared with V3) | Robustness test: `gate`/`alpha_eff` identical across candidate lengths; `used` per task; 1× cloze (`memory_reencode_results.json`: gated .3646, used 73) and QA baselines unchanged after fix. |

---

## 3. API compatibility matrix — changed `OwnBrain` / `EpisodicMemory` callers

Changed surface under Phase 0 (from DECISIONS + in-flight diff): `EpisodicMemory.__init__(overflow=…)`, `write()` overflow policy, `load()` `max_items: null`, `save()` atomic + `overflow` key, `OwnBrain(max_items=None)` default, `OwnBrain.save()` manifest/sidecars/meta, `prune_by_surprise` default, `sdr_k` authority. Baseline compatibility state:

| Caller (baseline lines) | Uses | Risk under Phase 0 | Required test / expected |
|---|---|---|---|
| `chat.py:555` `ensure_own` | `OwnBrain(memory_path=OWN_MEM, …)` default cap | **Breaks today (P1)**; needs explicit cap + session path | P1; status rows/cap; artifact hash unchanged |
| `chat.py:573` `ensure_task_brain` | `OwnBrain(tc, memory_path=None)` | Fine (episodes 0, no writes); new cap ok | `generate_text` 4 tokens; no memory path |
| `chat.py:365,416` `EpisodicChat` (legacy `/read`,`/recall`) | `EpisodicMemory.load(checkpoint, device)` dense default; `.save(meta=…)`; `max_items=50000` | `overflow="raise"` can escape `/read` uncaught; downward cap | `/read` near cap; dense legacy `episodic_memory.pt` loads (v2 payload) |
| `compress_memory.py:91,126` `calibrate_gate_for`, `eval_on_cloze` | `OwnBrain(memory_path=None, gate_threshold=…)` then `brain.memory = mem` | Fine if direct `.memory` assignment still allowed (no validation in setter) | Probe P4 path; `eval_on_cloze` returns `used`; 1× gated .3646 |
| `compress_memory.py:186` | `EpisodicMemory.load(raw_path, device, key_mode="sdr", sdr_k=64)` | Same k; ok | load 31,872 rows, max_items 50000 |
| `compress_memory.py:34,51` `prune_by_surprise` | builds `EpisodicMemory` then assigns tensors | **max_items bug (P4)**; direct assignment bypasses invariants | P4 |
| `reencode_memory.py:80,95,107-109` | `OwnBrain(memory_path=None)`; `brain.save(raw)`; `prune_by_surprise(mem, frac)`; `pruned.save(active, meta=raw_meta)` | New `max_items=None` ok; prune cap from source ok once fixed; new save schema `max_items:null` (rollback) | Static + call `prune_by_surprise` on a copy; `--out-dir` scratch dry run optional (writes `memory_reencode_results.json` at ROOT — do not run against repo) |
| `scale_memory_x10.py:80,82,113,121` | `OwnBrain(…, max_items=500_000)`; `prune_by_surprise(…, max_items=MAX_ITEMS)`; `brain.save(RAW)`; `pruned.save(COMP, meta=meta)` | Explicit cap fine; `meta` passed explicitly preserves `x10_books`; `do_read` cache crash (P7) | Scratch `do_read` resume; `_v4_probe` P7 |
| `migrate_cortex.py:231,259,328` | `OwnBrain(memory_path=None, max_items=50000)`; `brain.save(mem_path)`; reload `OwnBrain(memory_path=mem_path, …)` | 4×7,967 rows < 50k; new max_items None ok; gate calibration helper 16-book cap (V4-16) | `--out-dir` scratch run on `runs/tiny_local_4k/best.pt --tag 4k` exits 0; self-test `reload_loaded_from_disk=true` |
| `span_prune_memory.py:45-75,126-128` | raw `torch.load`/`torch.save` of v3 dict, `ck["keys"][kt]` subset, `range(4)`, `OwnBrain(memory_path=RAW…)` | Works on v3; **will not understand v4 packed/layout or sidecars**; `range(4)` wrong for ≥5 docs; `OwnBrain` default 50k ok for 31,868 | Import + `build_span_store` on scratch copies (monkeypatch RAW/OUT) loads via `OwnBrain`; `range(4)` replaced by `unique(doc_ids)`; run doesn't touch repo outputs |
| `verifier.py:112,104-114` | `brain.memory.query_probs(..., exact_thresh=2.0)`, `brain.memory_gate_value`, `brain.k/temp/alpha` | Needs `OwnBrain` attrs unchanged; gate single-path (V4-12) | probe C |
| `benchmark_v2.py:182` | `EpisodicMemory(d, dev, max_items=50000, sdr_k=64)`, 12k tokens/book | Fine ≤4 books; `>4` now raises (documented) | import; `--books 1` smoke optional (GPU, ~seconds) |
| `benchmark.py:50,168` | `live.memory.max_items = 50000`, `--books N` | `raise` default turns silent cap into exception on book 5 | documented clean message; `smoke_v2_bench.json` hash unchanged |
| `pretrained_brain.py:247,253,259,281` | `EpisodicMemory.load`, `mem.max_items = self.max_items`, `.save(meta=…)` | same as EpisodicChat; dense v3 payload must stay loadable | legacy `episodic_memory.pt` load; `/cortex status` |
| `two_halves.py:143,439`; `memory_bridge.py:75`; `roam.py:349-355,401`; `proto_mem_attn*.py`; `think_eval.py:174`; `eval_qa_set.py:111`; `eval_retrieval_qa.py:121`; `retention_sft.py:205`; `task_sft.py:147,222`; `_probe_*.py` | `EpisodicMemory.load(path, device, key_mode="sdr", sdr_k=64)`, `OwnBrain(memory_path=…)` | Must stay keyword/positional compatible; sdr_k=64 matches active stores; `max_items` attr must exist (None allowed) | `grep` + import smoke + load active 1× store; `think_eval`/`eval_qa_set --hybrid` on 1× unchanged |

**Key invariant for builder:** `EpisodicMemory.load(path, device, key_mode=None, sdr_k=None)` signature/positional order unchanged; `write(keys, vals, surprises, doc_ids=None)` unchanged; `OwnBrain(...)` keyword compat (`max_items`, `gate_threshold`, `exact_memory_path`, `exact_sim_thresh`, `semantic_path`) unchanged; `save(path=None, meta=...)` on `EpisodicMemory` unchanged; direct `.memory` assignment still supported by `compress_memory`/`span_prune`.

---

## 4. Test commands and expected behavior

Working dir: `C:/Users/User/OneDrive/Desktop/Experiment`. `python3.13`. GPU jobs must stay < 3 min; do **not** run commands that write repo artifacts without a scratch path.

### 4.1 Already-run baseline (recorded now; re-run after build)
| # | Command | Baseline result (HEAD 5b90a86) | Post-build pass criterion |
|---|---|---|---|
| T1 | `python3.13 council/runs/2026-12-22_root_x10/_v4_probe.py` | P1: 160,864→50,000 on 7-token read, 27/40 docs zeroed; P2 meta loses `pruning`,`x10_books`; P3 exact 31,868→31,875→31,868; P4 prune 90,357/max 50,000; P5 quote index 4 docs, find_quotes 0 on import fail; P6 d 384 vs 512; P7 np.load fails | P1 rows grow & cap not lowered; P2 meta preserved; P3 exact equal; P4 `len<=max_items`, prune ≤80,432+dump-tie tol; P5 docs=40 & fallback nonzero; P6 exact path switched; P7 cache loads |
| T2 | `python3.13 council/runs/2026-12-22_root_x10/_v4_probe2.py` | A: 1× 12th `/own read` → 50,000, doc 0 gone; B: no-edit save changes sha; C: gate 0.2744 vs 0.2805, alpha flips 0.0 vs 0.2 at thr .2765 | A no cap hit; B sha stable/no-op; C gate & alpha_eff equal across candidates |
| T3 | `python3.13 council/runs/2026-12-22_root_x10/_v4_probe_gpu.py` | 6.9 s; base 521.5 MB; +x10+exact 716.5 MB; gen8 0.74 s; task brain 1,261/1,264.9 MB; `ck_optimizer_mb=257.1` | `ck_optimizer_mb=0`; peak two-brain ≤ ~800–1000 MB; gen8 ≤ 3 s; run < 3 min |
| T4 | `python3.13 eval_retrieval_qa.py --out council/runs/2026-12-22_root_x10/_v4_scratch/retrieval_eval_baseline.json` | 8.9 s; `pass 30/30 | doc 20/20 | kw 20/20 | answered 20/20 | neg-abstain 10/10` | byte/score identical |
| T5 | `python3.13 eval_qa_set.py --qa-set qa_set.json --out <scratch>/qa_all.json` (and `qa_set_holdout.json`, `qa_set_unseen.json`, `paraphrase_qa.json`) | 163/163; 163/163; 164/164; 10/16 (pos 6/11, neg 4/5) | identical |
| T6 | `python3.13 eval_qa_set.py --hybrid --out <scratch>/qa_hybrid.json` (GPU ~seconds) | recorded `qa_set_results.json` hybrid 163/163 | identical, no artifact writes |

### 4.2 Required after build (new)
| # | Command / script | Expected |
|---|---|---|
| T7 | `python3.13 -c "import chat, cortex_v2, live, verifier, compress_memory, span_prune_memory, scale_memory_x10, reencode_memory, migrate_cortex, retrieval_qa, prototype_memory, pretrained_brain, roam, two_halves, task_sft, retention_sft, think_eval"` | exit 0, no GPU required |
| T8 | Scratch-config `/own` smoke: copy active stores to `_v4_scratch/session/`, point chat at them (or use new session path env/arg); `printf '/own status\n/own quote who wrote bleak house\n/own ask who wrote bleak house\n/own ask who wrote oliver twist\n/own recall <cue>\n/own task 3+4=\n/own task sort these numbers from smallest to largest: 3, 1, 2 ->\n/own gen the\n/own mode\n/own off\n/own on\n/save\n/exit\n' | every command returns; status lists rows/cap/channels/persistence/gate+store match; x10 quote finds Bleak House *and* Oliver Twist (book 30); task verified; no traceback; pre/post sha256 of §8 artifacts identical; no new files beside benchmark stores; `git status` no `*.manifest.json` at repo root/cortex_v2 |
| T9 | `printf '/read 0\n/read 1\n/read 2\n/read 3\n/read 4\n/exit\n'` on scratch legacy `episodic_memory.pt` copy | With new overflow default: clean message or success — never an uncaught traceback (V4-05); with `max_items=None` rows grow |
| T10 | `python3.13 council/.../_v4_probe.py` (post-build, no baseline dir) | as T1 pass criteria |
| T11 | `python3.13 benchmark.py --books 5` (GPU; if >3 min use `--books 4`) / inspect code path for clean error | documented clean behavior; `benchmark_results.json` not required to change |
| T12 | `python3.13 migrate_cortex.py --checkpoint runs/tiny_local_4k/best.pt --tag 4k --out-dir council/runs/2026-12-22_root_x10/_v4_scratch/mig_4k` | exit 0; `episodic_memory_4k.pt` + gate written in scratch; self-test `reload_loaded_from_disk=true`, episodes>0; repo artifacts untouched |
| T13 | Scratch 8k-fallback simulation: copy `chat.py` or run a script importing `chat` with `runs/abl_16k_fullkv_gelu_full/best.pt` temporarily shadowed (path constants overridden in the imported module) | `OWN_MEM=episodic_memory_8k_compressed.pt`, `OWN_EXACT=episodic_memory_8k_sleepraw.pt` (31,868), gate 8k; `/own status` shows both; no 16k string |
| T14 | sdr_k test (scratch): build `EpisodicMemory(512,'cpu',max_items=None,key_mode='sdr',sdr_k=32)` with random keys; save; `OwnBrain(..., memory_path=...)` default | `b.memory.sdr_k==32`, self-query `sim==1.0` for all requested k∈{32,64,128} |
| T15 | dim-mismatch test (scratch): save a dense 384-d store; `OwnBrain(FakeCortex(d=512), memory_path=…)` | clear warning/error (or status reason); never silent `episodes=0` |
| T16 | CPU-only: `CUDA_VISIBLE_DEVICES="" python3.13 council/.../_v4_probe_gpu_cpu.py` (same probe, device cpu) | runs on CPU; `EpisodicMemory.load(...,'cpu')` keys float32; no CUDA errors; record x10 load and 4-token generate time (< 60 s expected; baseline nearest 1q 0.018 s) |
| T17 | Save/manifest unit test (scratch): `OwnBrain.save(p)`; assert `manifest.json` written last, lists primary+exact sha256/rows/bytes/dim/key_mode/sdr_k/max_items; both files exist and sha match; exact sidecar path ≠ primary; atomic tmp absent | pass |
| T18 | Docs provenance script: compare `README.md`/`PROJECT_INDEX.md`/`memory_gate_16k_compressed.json` numbers to artifacts (`rows`, `bytes`, `threshold`, `episodes`, default chat constants, command list) | zero stale numbers; list in §6 resolved or explicitly caveated |
| T19 | `git diff --stat` review + `git status --short` | only intended source files + council run artifacts; no stray sidecars/scratch; artifacts unchanged vs §8 manifest |

### 4.3 Smoke tests that must stay green (minimum set)
1. Import smoke (T7).
2. Chat `/own` command suite on scratch config (T8) + hash immutability (V4-V2).
3. Lexical QA: retrieval 30/30, qa_set 163/163, holdout 163/163, unseen 164/164, paraphrase 10/16 (T4–T5).
4. 1× hybrid QA 163/163 and 1× gated cloze 0.3646 / used 73 (`memory_reencode_results.json`) — re-run only into scratch outputs.
5. `think_results_16k_gelu_live.json`, `memory_compression_results_16k.json`, `memory_x10_results.json`, `benchmark_v2_results*.json`, `span_prune_results.json`, `window_prune_results.json`, `dual_memory_results.json` unchanged (sha256, Appendix A).
6. Active 1× and x10 stores + gate JSON unchanged (sha256, Appendix A).
7. `retrieval_qa.py "Who wrote Bleak House?"` → answered with Bleak House (CPU).
8. CPU fallback (T16) and GPU footprint/runtime budget (T3).

---

## 5. UX edge-case checklist for `/own` (beyond DECISIONS)

| Edge | Baseline behavior | Required after fix |
|---|---|---|
| `/own status` then `/exit` | rewrites `OWN_MEM` bytes (probe B) | no-op; session-only save |
| `/own status` on x10 | shows episodes 160,864, hides cap 50,000 (P1) | shows `rows=160,864 cap=none/500k`, both channels, gate match |
| `/own status` on dim-mismatch store | episodes 0, no reason | explicit "store dim 384 ≠ cortex 512; ignored" |
| `/own read` 12th time at 1× | doc 0 silently zeroed (probe A) | grows or clean error; never silent drop |
| `/own read` on x10 | wipes 27 books on first call (P1) | appends; cap from config |
| `/own read` after save/reload | exact rows lost (P3) | exact persisted or flagged session-only |
| `/own recall` on dual store | gist only; generated fallback not flagged (V4-11) | exact/gist labeled; shows `used_exact` or fallback count |
| `/own ask` | extractive only; "no confident passage" when index 1× (V4-08) | quote index = brain docs; or `b.ask` with confidence; error ≠ abstain |
| `/own quote` about book ≥16 | no match on x10 | match within 8k-char text limit, coverage noted |
| `/own task` first call | +544 MB GPU load; silent fallthrough on failure (V4-14) | one-time clear status; error shown; no repeated retries |
| `/own sleep` | accepts LoRA; store silently stale (V4-19) | prints stale warning; status flag |
| `/own on/off`, `/own mode` | no persistence; fine | unchanged |
| `/own sem` | needs semantic store; baseline 1× path exists | unchanged |
| `/own read N` | N∈0..15 only (stream dir 16 files) | documented; x10 40-book index/path supported or rejected clearly |
| `/ask` when own active | `b.ask` gated + confidence | unchanged; verify after gate single-path |

---

## 6. Docs / README claims audit

| Claim | Location | Reality (measured) | Action |
|---|---|---|---|
| Active compressed store 8,237 eps / 0.47 MB | `README.md:26` | That is the 8k arm; active 16k chat store is 15,936 eps / 1,135,491 B (1.136 MB) | Label 8k row; add 16k active row |
| 15,872 eps / 1.131 MB, gate 0.5208 | `README.md:111`; `PROJECT_INDEX.md:33` | File has **15,936** rows, 1,135,491 B, gate 0.5208 | Update to 15,936 / 1.136 MB (recorded 15,872 was an earlier reencode) |
| gate JSON `bytes: 1135555` | `cortex_v2/memory_gate_16k_compressed.json` | Actual file **1,135,491 B** (≥64 B drift; `memory_reencode_results.json` also says 1135555) | Regenerate or annotate; provenance check in T18 |
| `/own` active when `runs/rental_8k/best.pt` + store exist (8k compressed preferred) | `README.md` "Chat wiring" bullet | Actual default is 16k GELU (`chat.py:45-48`); 8k only fallback | Rewrite chat section |
| Command list in chat section lacks `quote`, `mode`, `task` | `README.md:215` area | Implemented in `/help` (`chat.py:298-307`) | Sync |
| "`/save`, `/own read`, exit persist the store" | `README.md:219` | True, and they rewrite benchmark artifacts (V4-02) | State session-store semantics; no longer imply benchmark store is saved in place |
| 10× "gated cloze 35.4% (memory-books 30.0%, unseen 44.4%, used 95/96)" | `README.md:180-188` | "unseen" tasks come from books inside the 40-book store (DECISIONS F4); 44.4% is not unseen | Add caveat until 0c corrected split |
| "10× stores are gitignored local artifacts" | `README.md:187` | `*.pt` ignored; `cortex_v2/memory_gate_16k_x10_compressed.json` untracked/not ignored (git status) | Extend `.gitignore` or reword |
| `/own ask` "grounded answer ... calibrated confidence" | `chat.py:302` HELP; README similarly | Extractive quotes only; `b.ask` is `/ask` (V4-11) | Align docs or implementation |
| Dual-channel "Chat wires sleepraw as exact verbatim channel" | `README.md:173-178` | Loaded; written on read; never persisted (V4-03) | Document persistence |
| `span50`/span64 optional channels, 15,936 eps | `README.md:167-172` | Files exist (`episodic_memory_16k_span50/64.pt`); pruning `range(4)` limit | Note |
| Memo: `PROJECT_INDEX` "re-encoded memory" model | `PROJECT_INDEX.md:33` | Correct default is 16k GELU; eps count stale (above) | Update |
| `readme_copy.md` | root | Identical to README (`cmp` OK) | Keep in sync when editing README |

README/PROJECT_INDEX line numbers refer to the files at audit time (README mtime 18:50, bytes 47,515; manifest hash).

---

## 7. BUILD.md acceptance checklist (for the resumed verification pass)

When resumed, I will verify against `BUILD.md` with real commands, not self-reports:
1. **Diff scope**: only Phase 0 files; no changes to active artifacts (`§8` sha256 unchanged); no new untracked `*.manifest.json`/sidecars in repo; `.gitignore` updated if sidecars are intentional.
2. **V4-V1…V9** each demonstrated by a quoted command/output: re-run T1, T2, T3, T7–T19; record exit codes and JSON outputs in `_v4_*_out.json`.
3. **Claims-to-code**: for each finding V4-01…V4-19 state fixed / deferred (with DECISIONS owner) / rejected with evidence. Deferred items need explicit note (e.g. gate calibration 40-book audit belongs to V3/Phase 1, optimizer release may be Phase 3 unless included).
4. **Rollback/compat**: `EpisodicMemory.load` reads baseline v3 stores (all active stores load); new save format version noted; baseline copies in `_v4_baseline/` used to test old-loader behavior; `chat.py` imports with old and new store files.
5. **Device**: GPU footprint numbers re-measured on the 4 GB RTX 3050 (< 3 min, no OOM); CPU-only path tested.
6. **Docs**: T18 zero stale numbers; README/PROJECT_INDEX/HELP updated; x10 caveat retained until 0c.
7. **Open questions to discuss**: (a) does Phase 0 include a session store path or only `max_items`/overflow? (b) is `OwnBrain.save()` allowed to auto-load `.exact.pt`/manifest sidecars for existing artifacts, or must chat pass explicit `exact_memory_path`? (c) who owns `verifier` gate-window fix — Phase 0c or V3 gate work — and does any 1× baseline change if fixed? (d) should `/own ask` move to `b.ask` or should HELP be corrected? (e) 8k fallback exact path: use `episodic_memory_8k_sleepraw.pt` (31,868, exists) or `episodic_memory_8k.pt` (31,872)? Baseline `reencode_memory` created `*_8k_sleepraw.pt`; confirm which is canonical.

---

## 8. Appendix — baseline manifest, probes, environment

**Environment:** Windows 11, bash (MSYS), `python3.13`, torch CUDA available; RTX 3050 Laptop 4,096 MiB (3,962 MiB free at probe start); 8.07 GB RAM free before probes (16.87 GB total). GPU probe wall 6.9 s, peak alloc 1,264.9 MB, reserved 1,314.0 MB.

**Probe scripts (committed in run dir, self-contained, reuse `_v4_baseline/`):**
- `_v4_probe.py` → `_v4_probe_out.json`, `_v4_probe_stdout.txt` (P1–P7; 7.2 s CPU)
- `_v4_probe2.py` → `_v4_probe2_out.json`, `_v4_probe2_stdout.txt` (A–C; ~10 s CPU)
- `_v4_probe_gpu.py` → `_v4_probe_gpu_out.json` (footprint/timing; 6.9 s GPU)
- `_v4_baseline/` = `git show HEAD:<file>` copies of `live.py`, `cortex_v2.py`, `verifier.py`, `compress_memory.py`, `chat.py` (so probes are immune to the in-flight builder edits). sha256: `live.py 1586ff195855c1ed…`, `cortex_v2.py 6ad9c5a980ece42d…`, `verifier.py fd81e081aa862799…`, `compress_memory.py 57c074de143654e0…`.
- `_v4_baseline_manifest.json` = sha256 + bytes + mtime for 36 source/artifact/result files at audit time. **Artifacts and result JSONs were unchanged when re-checked after probing; only builder-modified source files differed** (`chat.py, cortex_v2.py, live.py, verifier.py, compress_memory.py, span_prune_memory.py, scale_memory_x10.py`).
- `_v4_scratch/` = baseline JSON outputs for QA/retrieval lexical runs (`qa_all_baseline.json`, `qa_holdout_baseline.json`, `qa_unseen_baseline.json`, `para_baseline.json`, `retrieval_eval_baseline.json`).

**Artifact facts measured at audit (for BUILD comparison):**
| Artifact | rows | max_items | docs | key_mode/sdr_k | bytes | sha256 (first 12) |
|---|---:|---:|---:|---|---:|---|
| `cortex_v2/episodic_memory_16k_compressed.pt` | 15,936 | 50,000 | 4 | sdr/64 | 1,135,491 | (in manifest) |
| `cortex_v2/episodic_memory_16k_sleepraw.pt` | 31,868 | 50,000 | 4 | sdr/64 | 2,234,799 | (in manifest) |
| `cortex_v2/episodic_memory_16k_x10_raw.pt` | 318,680 | 500,000 | 40 | sdr/64 | 22,322,341 | (in manifest) |
| `cortex_v2/episodic_memory_16k_x10_compressed.pt` | 160,864 | 500,000 | 40 | sdr/64 | 11,436,395 | (in manifest) |
| `cortex_v2/memory_gate_16k_compressed.json` | — | — | threshold .5208, bytes 1135555 (stale) | — | — | (in manifest) |
| `cortex_v2/memory_gate_16k_x10_compressed.json` | — | — | threshold .5607, eps 160864, bytes 11436395 | — | — | (in manifest) |
| `runs/abl_16k_fullkv_gelu_full/best.pt` | 33.69M params, optimizer 269.6 MB | — | — | — | 404,383,045 | — |

**In-flight snapshot note (not verified):** at 19:05–19:25 the worktree showed `live.py` +71 (atomic save, `overflow` raise default, `max_items=None`), `cortex_v2.py` +356 (manifest/sidecars `*.manifest.json`, `*.exact.pt`, `_respect_capacity`, `_sha256_file`, `_channel_info`), `compress_memory.py` +19 (prune cap from source), `chat.py` +34 (`OWN_MAX_ITEMS=500_000`, brain-docs-first `QuoteIndex`, `invalidate_quote_index`, `max_items=OWN_MAX_ITEMS` in `ensure_own`/`ensure_task_brain`), `scale_memory_x10.py` +95, `verifier.py`, `span_prune_memory.py`. In that snapshot chat still calls `b.save(OWN_MEM)` in place (no session path visible yet), `OWN_EXACT` still unchanged in the 8k fallback, and sidecar manifests are not in `.gitignore`; treat these as **watch items**, not findings, until BUILD.md is final.

*End of V4 Round 1 audit. Resume when BUILD.md is written: run §4.2, map V4-01…V4-19 to fixed/deferred, issue final veto pass/fail and score.*
