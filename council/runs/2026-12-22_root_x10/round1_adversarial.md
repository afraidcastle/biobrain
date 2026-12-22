# Round 1 — Adversarial Review / Verification (Adversarial Reviewer)

**Run:** `council/runs/2026-12-22_root_x10/` · **Date:** 2026-12-22 · **Mode:** read-only (no source edits; no store writes; GPU probes total ≈ 9 s)

**What I inspected:** `cortex_v2.py` (`OwnBrain`, `_exact_memory_match`, `generate_text`/`ask`/`recall_text`), `live.py` (`EpisodicMemory`), `compress_memory.py`, `reencode_memory.py`, `span_prune_memory.py`, `scale_memory_x10.py`, `chat.py` (own-cortex loading, `/own`, `/ask`, `/save`, exit save), `verifier.py`, `tasks_v1.py`, `retrieval_qa.py`, `build_qa_set.py`, `prototype_memory.py`, `train_cortex.py`/`arch_v2.py` (context truncation + RoPE), `configs/memory_x10_books.json`, `corpus_v2/meta.json`, and the result JSONs / store checkpoints (`cortex_v2/*.pt`, `memory_x10_results.json`, `memory_compression_results*.json`, `dual_memory_results.json`, `x10_gate_results.json`, `span_prune_results.json`, `memory_reencode_results.json`, `qa_set*_results.json`, `span_readout_results.json` not deep-dived).

**Probe scripts (scratch, not in repo):** `C:\Users\User\AppData\Local\hermes\cache\scratch\probe_adv.py` (CPU structural probes P1–P9), `probe_gpu_align.py` (block-boundary recall, 3 s GPU), `probe_gpu_gate_books.py` (40-book gate reproduction, 6 s GPU). Outputs are quoted below; raw JSON for the gate probe is `probe_gate_books_out.json` in the same scratch dir. No repo file was modified except this report.

---

## 0. Executive verdict

The recent changes are directionally right (full-block keys, exact override, dual channel, 10× store), but the current root is **not safe to build on without fixing the items below**. Five merge-blocking problems:

1. **Silent 10× data loss:** `OwnBrain`'s default `max_items=50000` is applied to a 160,864-episode store on load; the first write in chat silently discards 27+ books, and `/save`/exit persists the truncated store.
2. **The recall fix does not survive the 256-token block boundary:** keys are block-local (context starts at each 256-block), so exact recall works only for prompts that begin on a block boundary. Crossing 256 or starting mid-block stalls after 0–1 token. The existing recall benchmark only samples block-aligned prompts, so the "16/16 exact" claim does not cover the deployment case.
3. **10× chunk resume is broken in two independent ways:** the token cache is written as raw binary with a `.npy` name and cannot be re-loaded by `np.load`; and re-reading a doc_id appends duplicates without warning. Save is non-atomic and only at chunk end.
4. **10× evaluation labels are wrong / blind:** the "unseen" cloze split is made of 12 stream books that *are* in the 10× store; `gated_used` is 95/96; books 16–39 have no distinct eval items; QA builder asserts exactly 4 indexed books and `QuoteIndex` is hardcoded/cached to the 1× store.
5. **Gate calibration is fitted on 4/40 books and does not generalize:** independent 40-book reproduction gives thr 0.5607 → 94.4% in-store use and 83.3% val false-use (AUC 0.65); per-book mean gate spans 0.584–0.659 (spread 0.075) while the pos–val median gap is 0.0195.

---

## 1. Ranked failure register

Severity = impact × likelihood for the stated council goal. Line numbers are current as read on 2026-12-22.

### F1 — CRITICAL — `max_items` default silently deletes 2/3 of the 10× store (verified)

- **Code:** `cortex_v2.py:126` (`max_items=50000` default) → `cortex_v2.py:166` (`mem.max_items = max_items` applied unconditionally after load) → `live.py:206-209` (FIFO drop from the front on every write). `chat.py:555-557` builds `OwnBrain` with no `max_items`; `chat.py:1483-1486` auto-saves at exit. Also `compress_memory.py:34,51-52` (prune default `max_items=50000`).
- **Verified (P1):** loading `episodic_memory_16k_x10_compressed.pt` (160,864 eps, 40 docs, stored `max_items=500000`) through `OwnBrain(StubCortex(), memory_path=...)` with the chat default yields `max_items=50000`. Writing just 3 new episodes gives:
  `eps=50000`, `doc_ids` present = `{27..39, 40}` (14 docs), `doc0 count=0`, `doc39 count=4006`, while `brain.docs` still has 40 entries.
- **Why it matters:** the first `/own read` in chat (or any `read_tokens` call) destroys docs 0–26 and part of 27 in RAM; the next `/save` or clean exit persists the 50k store. `/stats` then prints `docs=40` while only 14 docs exist. This is the single most likely way an x10 run is silently ruined. `scale_memory_x10.py` passes `MAX_ITEMS=500000` for its own stores, but `compress_memory.py`'s pruned stores get 50000 even when they contain 160k rows; any later `OwnBrain` load does the same.
- **Fix direction:** on load, `max_items = max(requested_or_default, len(mem))` unless the caller explicitly asks to shrink; make truncation raise/count and surface in status; store `max_items` in gate/manifest; in chat, pass the store's `max_items` (or `len`).
- **Test:** T01, T02, T22.

### F2 — CRITICAL — Block-local keys: exact/span recall structurally fails at block boundaries, mid-block starts, and >256 windows (verified on GPU)

- **Code:** `cortex_v2.py:263-284` — each 256-token block is passed to `c.hidden_logits(blk)` **alone**, so position `i` inside a block has only the block-local prefix `blk[:i+1]` as context. The comment at 267–270 ("including the final position, which predicts the first token of the next block … fixes recall") stores one extra *target* at the block end, but the next block's own keys for positions 1..255 were still computed from contexts of length 1..255 starting at the block boundary. `hidden_logits` truncates to the last `ctx` tokens (`train_cortex.py:116-121`, `arch_v2.py:184-185`) and `apply_rope` slices `cos[:T]` (`arch_v2.py:26-35`), so query windows always restart positions at 0 and summarize only their own ≤256-token window.
- **Invariant that actually holds:** a stored key at block-local position `p` equals the query hidden state only if the query's last ≤256 tokens **are** that block prefix. Generation past the 256 boundary or from any offset breaks this immediately.
- **Verified (GPU probe, current 16k GELU + LoRA, in-memory store built from `pg1023.bin` first 1024 tokens, default block 256, 1023 keys, read 0.3 s):**

  | case | prompt | result | step detail |
  |---|---|---|---|
  | A | `ids[0:100]`, gen 8 | **8/8**, all `sim=1.0`, exact | aligned prefix works |
  | B | `ids[0:248]`, gen 20 | **13/20** | tokens 0–8 exact (`sim=1.0`, includes the single boundary target at `ids[256]`); token 9 fails (`gold 4434`, `out 11267`, `sim=.766`); no step ≥.97 afterwards |
  | E | `ids[0:250]`, gen 12 | **11/12** | fails at first post-boundary token (`gold 298` vs `out 423`, `sim=.766`) |
  | C | `ids[10:110]` (mid-block +10), gen 8 | **1/8** | sims `.938, .969, .781, …`; `.969` is 62/64 bits — just under the `.97` exact cut, so no override and the 0.2 mix picks the wrong token |
  | D | `ids[100:200]` (mid-block +100), gen 8 | **6/8** | sims `.906–.969`; never reaches `.97`, so exact override never fires |

- **Benchmark blind spot:** `span_prune_memory.py:104-109` samples prompts with `start = b*256` and `b = rng.integers(0,31)` — i.e. only block-aligned prefixes within one block. That is exactly case A, so the existing recall numbers cannot see the boundary/mid-block/over-256 failures. The dual-channel results (`dual_memory_results.json`) show the same pattern (`len100` exact top1 1.0, `len248` .812 = 13/16) but the file has no producer script or protocol, and the sample is 1 prompt/offset.
- **Why it matters:** the council goal is "context-stable recall/span semantics". Today "span recall" is really "aligned-prefix recall". Any chat prompt is an arbitrary offset; any answer longer than `256 − prompt_len` fails at the block crossing.
- **Fix direction (proposal-level):** define explicit span semantics and make store keys context-consistent: e.g. (a) store sliding 256-token windows at a fixed stride independent of query alignment with per-key window-start/window-len/absolute-offset metadata, or (b) accept aligned-prefix-only semantics and enforce/declare an exact-recall horizon (`≤ min(256−p, block_end−cue_end)`), or (c) for span datasets store deduplicated span windows that overlap by ≥ the max generation length (e.g. stride 128). Whichever is chosen must be stated as an invariant and tested at T09–T13.
- **Test:** T09–T13.

### F3 — CRITICAL — 10× chunk resume crashes; re-reading appends duplicates; saves are non-atomic (verified)

- **Code:** `scale_memory_x10.py:59-68`: cache is read with `np.load(cache)` but written with `np.asarray(ids, dtype=np.uint16).tofile(cache)` — `tofile` writes raw bytes, not `.npy`. Verified: all 24 files in `corpus_v2/memory_x10_tokens/` are 15,936 bytes, head `b'3\x00\x80\x01...'` (no `\x93NUMPY` magic); `np.load` raises `ValueError: This file contains pickled (object) data...`; `np.fromfile(..., dtype=np.uint16)` returns 7,968 tokens. So the first pass works only because the cache does not exist yet; **any re-run of a chunk that includes books 16–39 fails at the first cached book** — precisely the "resumable chunks" promise. A crash after a book's cache is written but before chunk end makes that book permanently unreadable.
- **Duplication:** `read_tokens` never checks `str(doc_id) in self.docs`; `do_read` has no idempotency check (`scale_memory_x10.py:84-103`). Verified with a dummy cortex: reading the same `doc_id=0` twice gives `eps=22` (2×11), `docs=['0']`, `next_doc_id=1`. Re-running `--read 0 10` doubles those books; `prune_by_surprise` then groups both copies under the same doc and keeps top 50% of the doubled set; `docs` silently overwritten. Overlapping ranges (e.g. `--read 5 15` after `--read 0 10`) duplicate books 5–9 with no warning. Also `--read -10 0` silently reads the last 10 books via Python negative indexing (`min(end, len(books))` only clamps the upper end).
- **Atomicity:** `brain.save(RAW)` only after the whole chunk (`scale_memory_x10.py:103`), `torch.save(payload, path)` direct to the final path (`live.py:292`), no temp+rename. A crash during save can corrupt the store accumulated by all previous chunks; a crash during the loop loses that chunk's work entirely.
- **Test:** T05, T06, T07, T08.

### F4 — HIGH — 10× eval labels and QA/quote index are wrong or blind (verified statically)

- **Cloze "unseen" is not unseen at 10×:** `tasks_v1.py:24,42` labels `memory_book` only for `MEM_BOOKS = {pg1023, pg1257, pg145, pg16328}`. The 10× store contains all 16 stream books (config indices 0–15) plus 24 train/val books. Therefore the 36 `memory_book=False` cloze tasks (3 each from pg1661, pg2147, pg2465, pg3296, pg5122, pg59892, pg78025, pg78032, pg78047, pg78053, pg78075, pg78091 — all in the x10 config) are **in-store** at 10×. Verified: `think_tasks_v1.jsonl` cloze_mc = 96 tasks (60 mem / 36 "unseen"); `memory_x10_results.json` says `gated_used: 95` (vs 73 at 1×), `gated_unseen: 0.4444`. The x10 `gated_unseen` number is actually an in-store number; `used=95/96` means the gate never closes on this set, so it cannot detect false memory use either.
- **36/40 books unmeasured:** books 16–39 (the 24 train books) have no cloze, QA, or paraphrase items. All "mem book" numbers are from books 0–3 only.
- **QA builder hardcodes 1× shape:** `build_qa_set.py:114-128` loads docs from `retrieval_qa.DEFAULT_STORE` (line 24 = `cortex_v2/episodic_memory_16k_compressed.pt`) and asserts `len(indexed) == 4` ("expected 4 indexed books and unindexed stream books"). On a 40-doc store this assertion fails outright; on a store containing all 16 stream books the "negatives from unindexed stream books" construction is invalid. `qa_set.json` meta confirms `book_ids: ["1023","1257","145","16328"]`.
- **Live quote index is hardwired and stale:** `chat.py:259-286` — `get_quote_index(brain)` calls `QuoteIndex.from_store()` **with no path**, i.e. the 1× compressed store, and only falls back to `brain` if `from_store` throws. The module-level `_QUOTE_INDEX` is cached forever; `/own read` adding docs does not invalidate it. At 10× (or after `/own read`), `/own quote` searches only the 4 docs of `episodic_memory_16k_compressed.pt`. (`find_quotes` is also defined twice in chat.py — lines 210 and 278 — and the second shadows the first; the legacy lexical path is dead unless the import fails.)
- **Test:** T19, T20, T28, T30.

### F5 — HIGH — Gate calibration is fitted on 4/40 books; TPR85 does not hold on the store's own books; gate statistic is length- and book-dependent (verified)

- **Code:** `compress_memory.py:87-94` uses `sorted((ROOT/"corpus_v2"/"stream").glob("*.txt"))[:4]` = pg1023, pg1257, pg145, pg16328 = books 0–3 (the same 4 as `MEM_BOOKS`). `scale_memory_x10.py:131` calls it with `n_prompts=200` for a 40-book store. So the positive calibration set covers 10% of the books; books 4–39 are unrepresented. The threshold is `pos[round((1-tpr)*(n-1))]` (`compress_memory.py:110-111`), rounded to 4 decimals; comparison is `>=`.
- **Independent reproduction (GPU, same `_sentence_prefixes` method, 8 prompts × 40 books = 320 pos; 150 val prompts; prompts ≤64 tokens; one pass 5.9 s):**
  - all-40 pos median **0.6289**, val median **0.6094**, AUC **0.653** (recorded `.630`, same ballpark)
  - at saved thr **0.5607**: in-store use **0.944**, val false-use **0.833** (recorded `.895`; sample-size/seeds differ, conclusion identical)
  - recalibrated TPR85 over all 40 books: thr **0.5885** → val false-use **0.653**
  - per-book mean gate: min **0.584** (book 28, Pride and Prejudice), max **0.659** (book 21, Tess) → **spread 0.075**; pos–val median gap **0.0195** (book identity moves the feature ~4× more than in-store vs val)
  - per-book pass rate at 0.5607: min **0.62**, max **1.00**; **27/40 books pass at 100%**; no book's mean is below threshold
  - using only books 0–3: TPR85 thr 0.5747 → val_use 0.787 (the recorded thr 0.5607 is even lower)
  - stored-key proxy (P8, self-matches masked, 4 windows × 64 positions per doc): per-doc gate median 0.634, range 0.605–0.687 — same ordering of magnitude.
- **Length confound (P9):** `memory_gate_value` (`cortex_v2.py:214-228`) averages top-1 similarity over `min(len(h),64)` positions of the *last* positions. On the same doc's stored keys: 2 positions → 0.586, 4 → 0.652, 8 → 0.672, 16 → 0.666, 32 → 0.666, 64 → 0.658, 128 → 0.636. Short prompts systematically under-score, long prompts drift; nothing normalizes or records the window.
- **Missing provenance:** both gate JSONs omit `key_mode`, `sdr_k`, feature definition, window length, store digest, and calibration prompt set; `memory_gate_16k_compressed.json` says `bytes: 1135555` while the current store is 1,135,491 bytes (mtime 18:43 vs gate 18:34) and `store: "reencoded_surprise_50"`; loader (`chat.py:549-557`) only reads `threshold`. The `margin` feature (`live.py:240,252`) is computed and is fed to the confidence monitor, but the gate decision never uses it (`grep sim_margin` only hits `live.py`/`cortex_v2.py:436,449`); `x10_gate_results.json` margin runs have no producing script in the repo.
- **Test:** T16, T17, T18, T27.

### F6 — HIGH — Channel/store/gate wiring can silently mismatch; exact channel and chat writes corrupt benchmark artifacts (verified statically)

- **Independent existence checks:** `chat.py:46-53` chooses `OWN_MEM = COMPRESSED if exists else RAW` and `OWN_GATE = COMPRESSED_GATE if exists else RAW_GATE` independently. Deleting/renaming the compressed store (but not its gate) pairs the old raw store (`episodic_memory_16k.pt`, 31,872 eps, pre-sleep base with relative checkpoint meta) with the compressed-store threshold .5208 (recorded raw gate .5195). Nothing checks `store`/`bytes`/episodes in the gate file.
- **8k fallback forgets the exact channel:** `chat.py:56` sets `OWN_EXACT = episodic_memory_16k_sleepraw.pt`; the 8k fallback block (58–68) changes `OWN_MEM*`, `OWN_GATE*`, `OWN_SEM`, `OWN_CONF`, `OWN_TASK_LORA` but **not `OWN_EXACT`**. 8k cortex is `d_model=384, V=8192`; 16k exact is `d=512` → `OwnBrain.__init__` line 188 fails the `keys.shape[1] == cortex.d` check and sets `exact_memory=None` silently, even though `episodic_memory_8k_sleepraw.pt` exists.
- **`/save` writes the experiment store in place:** `chat.py:669-672` and `1483-1486` call `ob.save(OWN_MEM)` where `OWN_MEM` is the shared artifact `cortex_v2/episodic_memory_16k_compressed.pt`. `/own read` also saves it immediately (`chat.py:915-916`). `save()` (`cortex_v2.py:237-250`) persists **primary only**; the exact channel written by `read_tokens` (`cortex_v2.py:285-286`) is lost on restart. One `/own read` adds doc_id 4 to the primary, invalidating: gate calibration, `build_qa_set`'s 4-doc assertion, the QA/paraphrase benchmark identity, and `reencode_memory.py`'s archive assumptions (it only archives if `base` does not exist). Also `docs` never removes entries for episodes dropped by the max_items trim (P1), so stale doc metadata survives saves.
- **No dim/vocab/tokenizer validation on load:** `OwnBrain.__init__` only checks `mem.keys.shape[1] == cortex.d` (`cortex_v2.py:165`); `meta["cortex"]["vocab"]`/tokenizer are ignored. Same-d different-vocab stores would load and then scatter-add into a too-small `V` at query time (`live.py:243,249`). Store meta paths are relative in 1× (`runs\\abl_...`) and absolute in x10 — inconsistent provenance.
- **Test:** T22, T27, T29, T34.

### F7 — HIGH — Exact channel is brittle, inconsistently thresholded, invisible to confidence/eval, and dead when primary is empty (verified)

- **Two thresholds:** `self.exact_sim_thresh` (`cortex_v2.py:129,153`) is used only in `_exact_memory_match` (`:202`); the primary store's exact override is hardcoded to `.97` in `generate_text` (`:379`) and `ask` (`:428`). A caller setting `exact_sim_thresh=0.99` gets a primary override at 0.97; no single knob. `_exact_memory_match` uses `h[-1:]`; `generate_text` calls it on the full `h` — consistent but two call sites duplicate the same policy.
- **sdr_k mismatch silently disables exact:** `live.py:296-314`: when both stored and requested modes are `sdr`, `want_k = int(sdr_k)` is accepted with no comparison to `stored_k`. Verified (P2): loading `sleepraw` (64-hot keys) with `sdr_k=128` gives self-query sims `[0.5, 0.5, …]` and exact flags all False at 0.97; loading a 64-hot store with `sdr_k=32` would report sims 1.0 on wrong keys. No error, no log.
- **SDR granularity vs threshold:** overlap/k steps by 1/64 = 0.015625; `.97` means ≥63/64. In probe C, a near-identical mid-block key at `.969` (=62/64) is classified non-exact; the fallback `0.8·p_base + 0.2·p_memory` then produced the wrong token (`398` vs gold `4473`). There is no "near-exact" band; the exact feature is a step function that flickers with tiny hidden-state drift.
- **Confidence/used_memory can contradict the actual readout:** `ask` computes `p_b`, gate, `mp`, `conf` from the primary only (`:421-442`) and reports `used_memory = gate pass`; the actual answer comes from `generate_text` (`:460`), which may be overridden by the exact channel even when `used_memory=False`, or by the primary exact override when `gate` was evaluated on a different `h` slice. `conf` has no field saying which channel produced the token.
- **Not covered by any harness:** `eval_on_cloze` builds `OwnBrain(cortex, memory_path=None, ...)` and assigns `.memory` only (`compress_memory.py:126-127`), so `exact_memory=None`; `verifier.continuation_logprob` calls `query_probs(..., exact_thresh=2.0)` (`verifier.py:112-113`) so the primary exact override is also disabled in every cloze/QA score. The new readout path is unmeasured except ad-hoc results with no script.
- **Exact-only store unreachable via `ask`:** `ask` returns "I haven't read anything yet" if `len(self.memory)==0` (`cortex_v2.py:406-408`) even with a populated exact channel; `_exact_memory_match`/`generate_text` would work.
- **Test:** T13, T14, T24, T33.

### F8 — MEDIUM-HIGH — `continuation_logprob` scores candidates under different contexts and different gates (verified statically)

- **Code:** `verifier.py:88-94`: `pid = pid[-(max_ctx - len(cid)):]` — the prompt truncation depends on the candidate's token length (`max_ctx=256`, candidates are words of different lengths), so the hidden states of the prompt tail and the gate can differ per candidate. `verifier.py:106-110`: `gate_val = brain.memory_gate_value(h_ctx)` over `h[:min(len(pid), ...)]`, i.e. the last ≤64 prompt positions after that per-candidate truncation. `verifier.py:112-113` disables exact.
- **Consequences:** `candidate_scores` can compare candidate A scored with memory on and candidate B with memory off; `eval_on_cloze`'s `used` counts only `rows[0]["alpha_eff"] > 0` (`compress_memory.py:138`). This confound is visible in the results: `memory_x10_results.json` `cloze_mc` has `gated == ungated == 0.3542`; `x10_gate_results.json` keeps `cloze 0.3542` at used = 95, 93, 80, 58 — the "threshold .08 cuts memory use 95→58 with same cloze" claim cannot be read as a causal gate effect when the per-candidate gate and `used` proxy are ill-defined. `base_best` is an unused parameter (`compress_memory.py:122`). Also `continuation_logprob` with `len(cid) >= max_ctx` can hand `gather` mismatched lengths (edge, T21b).
- **Fix direction:** compute the gate once per prompt with the same window for all candidates; expose per-candidate alpha/gate/exact in rows; count `used` per task; make the harness call the same `should_read`/`_exact_memory_match` path as production.
- **Test:** T20, T21.

### F9 — MEDIUM — Pruning: tie inflation, surprise-range collapse, double quantization (verified)

- `compress_memory.py:45-50`: `keep[idx] = s >= thr` where `thr = kthvalue(s, n-k+1)`. With quantized uint8 surprises (`live.py:272,281`; `load` divides by 255 at `live.py:332-333`), ties at the threshold keep extra episodes. Verified (P7, re-run on `x10_raw`): raw 318,680 → kept **160,864** vs target `40 × round(0.5×7967) = 159,360` (+1,504; +0.94%); per-doc kept range **3,984–4,149** (doc0 4,024 kept vs 3,984 target; +4.1% worst case).
- **Surprise dynamic range collapses after pruning + u8:** verified (P6): `16k_compressed` has only **16 unique surprise values**, all in `[0.941, 1.000]`, mean 0.992; `x10_compressed` has 34 unique values in `[0.871, 1.000]`, mean 0.986; raw sleepraw has 256 values in `[0,1]`. Re-pruning, surprise-ranked retrieval, or using surprise as a gate/feature on a saved compressed store is nearly degenerate. Re-pruning a compressed store also double-quantizes (round to /255 then prune then /255 again) and re-applies per-doc top-50% to an already pruned set.
- `prune_by_surprise`'s default `max_items=50000` (line 34) is the F1 trap for any pruned store >50k; `do_finalize` passes `MAX_ITEMS` correctly, `compress_memory.add` does not.
- **Test:** T23, T24.

### F10 — MEDIUM — `read_tokens` API edge: `block > max_ctx` crashes with an opaque error; mid-doc failure orphans episodes (partly verified)

- **Verified (P4, dummy cortex with ctx=8):** `block=4` and `block=8` give 19 keys for 20 ids (correct `n-1`); `block=9` raises `RuntimeError: Size does not match at dimension 0 expected index [9, 1] to be no larger than self [8, 32]` from the `logits.gather` (the model silently truncated `h/logits` to 8 rows, targets stayed 9). `block=16` same. `block=0` is treated as falsy → default 256; negative block silently empty. `read_text(..., block=...)` passes `block` through without validation; `/own read` always uses the default (256).
- **Degenerate reads (P5):** `len(ids)=0/1` → `n=0, doc_id=None`, docs unchanged (OK); `len(ids)=2` → `n=1`, doc created (OK). A 1-token read never creates a doc.
- **Partial-write orphan (static):** `read_tokens` writes keys block-by-block (`cortex_v2.py:263-290`) but only records `docs[doc_id]`, `next_doc_id`, and returns `doc_id` after the loop (`:291-301`). If a later block raises (e.g. `block>ctx` on a second call, or a CUDA OOM on a big `read_text`), earlier blocks are already in `self.memory` under `doc_id = next_doc_id` with no docs entry and no `next_doc_id` advance; retrieve_sources can return an id whose `docs` metadata is `{}`; the next read reuses the same doc_id and merges with the orphaned episodes.
- **Test:** T03, T04, T07b (orphan case).

### F11 — MEDIUM — Prototype stores load but crash on the new API paths (verified statically)

- `cortex_v2.py:159-161` accepts `kind == "prototype_memory"` (`PrototypeMemory.load`), then `:166` sets `mem.max_items`, `:168-169` reads `mem.key_mode/sdr_k` — all present. But `PrototypeMemory` (`prototype_memory.py:16-125`) has only `topk_neighbors`, `query_probs`, `save`, `load`; **no `write`, no `nearest`**. So `read_tokens` (`:284`) raises `AttributeError: 'PrototypeMemory' object has no attribute 'write'`; `recall_text` (`:352`) raises on `.nearest`. `compress_memory.py:289-319` can select a `proto_K` variant as the active store if it is within 0.5 pt of the best gated accuracy and smallest — currently not selected (16k results chosen `surprise_50`), so this is a latent contract bug. Also `OwnBrain.save` passes `meta=` to `PrototypeMemory.save` fine, but omits `top_values` semantics.
- **Test:** T25.

### F12 — MEDIUM — Footprint/performance: O(N²) `torch.cat` growth and full-store unpack on load (static; candidate OOM contributor)

- `live.py:202-205`: every `write` (each 256-token block, and each block also writes the exact channel when present) does `torch.cat` over the entire existing keys/vals/surprises/doc_ids, reallocating and copying the whole store. Reading 40 books = 1,240 block writes; key bytes copied sum to O(N²/B) (~hundreds of GB at 10×, two channels double it), with peak memory 2× the key tensor at each write. `max_items` trimming also copies. This is a plausible contributor to the reported 4 GB OOM/fragmentation at 10× (I did not reproduce the OOM; see §6).
- `live.py:296-340` (`load`) unpacks all packed keys into a dense float matrix at once (`_unpack_bits` creates `(N, d/8, 8)` uint8 then casts), and `OwnBrain` holds both primary and exact fully on device); chat loads both at startup. No streaming/quantized index.
- `span_prune_memory.py:65` is O(n²) (`set(kept_d)` rebuilt inside the comprehension) — measured run 48.4 s for 4 docs; would be far worse at 40.
- **Test:** T35 (measure peak torch.cuda.max_memory_allocated for load/read/query at 1× and 10×, must be recorded).

### F13 — MEDIUM — `span_prune_memory.py` silently assumes 4 docs and reuses the compressed gate for the raw store (static)

- `span_prune_memory.py:50`: `for d in range(4)`; docs ≥4 are never appended to `keep`, so on an x10 store the resulting "span50" checkpoint would contain only books 0–3 and `doc_stats` only 0–3, with no assertion. `main()` compares `surprise50`, `span50`, and `raw` all at `gate` from `memory_gate_16k_compressed.json` (`:125-131`) even though the raw store's own gate is .5195 vs .5208 (`cloze_raw used 87` vs compressed 73 in `span_prune_results.json`); not an apples-to-apples gate comparison. `sharp_generate` (`:78-94`) duplicates the readout logic and will `TypeError` if `brain.gate_threshold is None` (`:85`). `EVAL_SIZE(out)` uses the global `OUT`, fine. `recall_test` only samples block-aligned starts (see F2).
- **Test:** T27, T13b (span build on 40-doc store must assert coverage).

### F14 — MEDIUM — Error policy is silent-swallow in read paths and fatal in load paths; diagnostics lost (static)

- Swallowed: `memory_gate_value` returns `0.0` on any exception (`cortex_v2.py:224-228`) — a shape/device bug silently closes the gate forever; `_exact_memory_match` returns `None` (`:199-206`); exact store load (`:185-193`) silently drops the channel; semantic bridge load (`:143-148`); confidence monitor (`:458-459`); `chat.ensure_own` gate parse (`:551-554`).
- Fatal: primary `EpisodicMemory.load` (`:163`) is not wrapped; `chat.ensure_own` has no try/except → a truncated checkpoint (possible from F3's non-atomic save) crashes at first own use instead of falling back or warning. Inconsistent: corrupt exact = invisible, corrupt primary = crash.
- No structured status returned by `OwnBrain` (`loaded_from_disk`, channel states, warnings); `/own status` prints whatever survived.
- **Test:** T26, T28b (corrupt checkpoint copies).

### F15 — LOW-MEDIUM — Result provenance and staleness (verified)

- `dual_memory_results.json` and `x10_gate_results.json` are tracked but **no committed script references them** (`grep -rn` over `*.py`: only `reencode_memory.py`/`span_prune_memory.py` write their own result names). The margin-gate claims (AUC .678, val_use .60 at TPR85, threshold .08 → used 58) cannot be reproduced or audited; no prompt set/protocol in the JSON. `dual_memory_results.json` has no protocol, no seed, no definition of "exact"/"random".
- `memory_compression_results_16k.json` is stale: its `chosen` is `surprise_50` 16,192 eps, bytes 1,152,901, gate .4929; the active store is 15,936 eps, 1,135,491 bytes, gate .5208 `reencoded_surprise_50` (`memory_reencode_results.json`). Same filenames are reused across generations; nothing records a store hash, so `gate_threshold` fields in old result files look authoritative but refer to different bytes.
- `cortex_v2/memory_gate_16k_x10_compressed.json` is untracked in `git status`; `cortex_v2/episodic_memory_16k_x10_*` provenance depends on the untracked file.
- **Test:** T31, T32.

### F16 — LOW — Smaller correctness/UX issues found while reading

- `docs["text"]` is only the first 8,000 chars (`cortex_v2.py:295-296`, `read_text` `:307`); `/ask` builds its passage from that field (`:412-418`), so for 7,968-token books only the opening ~1,800 tokens can ever be quoted; chat `_load_doc_text` (`chat.py:166-176`) reads the full stream text for the 16 stream books but falls back to 8,000 chars for books 16–39 (train books are not in `corpus_v2/stream`). `/own quote` over x10 would be limited accordingly.
- `ask` room: `room = max(16, c.max_ctx - len(q_ids) - 12)` (`:417`); when `len(q_ids)` is large enough that the formula floors at 16 (roughly ≥ 236 tokens), the encoded prompt (16-token passage + `"\n\nQuestion: …\nAnswer:"` template + question) exceeds `max_ctx` and `hidden_logits(pids[-max_ctx:])` silently truncates from the left, dropping the retrieved passage and question head (and losing key alignment); no guard/test.
- `recall_text` uses `sim_thresh=0.9995` (`:343`) with SDR (only 1.0 passes) and dense (essentially exact); no use of the exact channel or gate; it also left-truncates the cue (`:348,351`).
- `query_probs` `temp=0` not validated (division by zero); `k<=0` behavior unspecified; `exact_alpha` argument is dead (`live.py:212-253`).
- `read_tokens` doc_id negative (`-1`) is accepted, stored, and then skipped by `retrieve_sources` (`d < 0: continue`, `:328-329`) → invisible memory; pruning groups all `-1` docs together.
- `chat.py:69` `OWN_STREAM_DIR = Path("corpus_v2/stream")` and `_load_doc_text`/`chat.py:894` use relative paths while the rest of the repo uses `ROOT`; running chat from another cwd silently changes book resolution.
- `OwnBrain.__init__` next_doc_id fallback uses `max(int(x) for x in docs)` over all doc keys (`:172-176`) — after a trim to docs 27..40 this would not monotonically increase if docs were missing; fine today.
- `span_prune_memory.recall_test` fixed seed 20261224, n_prompts=16 → 4 per file, 64 total; no power for per-offset claims; `b` range excludes block 31.

---

## 2. Edge-case test plan (expected behavior + current evidence)

Each test must be runnable read-only or on copies; pass criteria are stated as **Expected**. "Current" is what the code does today (probe ID where verified).

| ID | Test (setup → action) | Expected (acceptance) | Current / evidence |
|---|---|---|---|
| T01 | Load 10× compressed store via `OwnBrain(cortex, memory_path=...)` with defaults; inspect `len`, `max_items`; write 3 episodes | `max_items >= len` (or explicit reject); no loss on write; `len == old + 3` | **FAIL** `max_items=50000`, eps 160,864 → 50,000 on 3-ep write; docs 0–26 gone (P1) |
| T02 | Chat: `/own read` a 200-token note on 10× store, `/save`, quit, restart, `/own status` | 40+1 docs, ~163k eps survive; channels consistent | **FAIL** first write trims to 50k; exit saves 50k (F1) |
| T03 | `read_tokens(ids, block=max_ctx+1)` and `block=2*max_ctx` | clear `ValueError("block <= max_ctx")` before any write | **FAIL** RuntimeError from gather, no validation (P4) |
| T04 | `read_tokens([])`, 1-token, 2-token, 3-token | 0/1 → `n=0`, `doc_id=None`, no doc entry, no state change; 2 → `n=1`, one doc; 3 → `n=2` | PASS today (P5); keep as regression |
| T05 | Read same `doc_id` twice (same text; then modified text); `--read 0 10` twice | explicit policy: skip/replace/append-error; docs count and episodes deterministic; no silent doubles | **FAIL** appends duplicates (22 eps / 1 doc in probe; F3) |
| T06 | `--read 16 20` after a completed pass (cache exists for books 16–19) | resumes, reads 4 books, 4×7967 keys | **FAIL** `np.load` raises on raw-binary `.npy` cache (5.9 s probe; F3) |
| T07 | Simulate crash: kill process mid-chunk; corrupt/truncate a copy of RAW; then load | previous checkpoint intact (temp+rename); clear error on corruption; no silent empty store | **FAIL by code**: direct `torch.save` to final path (`live.py:292`); primary load unguarded (F3/F14) |
| T07b | Force a mid-doc failure after block 2 (e.g. monkeypatch `hidden_logits` to throw on 3rd call); then inspect `docs`, `doc_ids`, `next_doc_id` | rollback or complete doc record; no orphan episodes | **FAIL by code**: blocks 1–2 written, docs missing (F10) |
| T08 | `--finalize` on a raw store missing a chunk (remove docs 10–19 via a copy) | assert 40 docs × 7,967 eps and report missing ids; refuse/flag | No assertion (`scale_memory_x10.py:108-128`); produces silently partial results |
| T09 | Exact recall: prompt = block-aligned prefix length 100, gen 8; and length 248, gen 8 within block | exact continuation for the declared horizon, sim 1.0 | PASS for aligned in-block (8/8); declare horizon explicitly (F2) |
| T10 | Exact recall crossing the 256 boundary: prefix 248, gen 20 | spans crossing a block boundary continue verbatim for the declared span length (proposal must state N; e.g. ≥16) | **FAIL** 13/20; fails at first post-boundary token (sim .766), then non-exact (probe B/E) |
| T11 | Mid-block prompt offsets 10 and 100 (len 100, gen 8) | same recally quality as aligned offset 0 (or documented degradation); no silent dependence on offset | **FAIL** 1/8 and 6/8; sims .906–.969 never trigger exact (probe C/D) |
| T12 | Prompt length 300 (>`max_ctx`), gen 8; also a 248-token prompt whose window shifts each step | store/query alignment policy explicit; no silent misalignment; case passes per declared semantics | **FAIL by design**: last-256 truncation + block-local keys; only aligned prefixes match (F2) |
| T13 | Load exact store saved with `sdr_k=64` but `OwnBrain(..., sdr_k=128)`; also `key_mode="dense"` on an SDR store | reject with explicit error or auto-preserve stored sdr_k + warn; exact self-sim 1.0 when valid | **FAIL** self-sim 0.5, exact flags all False (P2); dense→sdr migration silent (P3) |
| T13b | Build span50 store from a 40-doc raw store; verify docs covered | all 40 docs present (or explicit `--docs` list); assert | **FAIL by code** `range(4)` drops docs 4–39 (F13) |
| T14 | `read_tokens` with `block` equal to ctx (256) vs 255 vs 1 | results identical except block partitioning; all positions ≥1 stored exactly once; block=1 documented no-op | 255/256 ok; block=1 silently n=0 — document/test; key count = n−1 in all valid cases (P4/P5) |
| T15 | Store with `vals` ≥ cortex.V (e.g. 32k vocab store loaded with 16k cortex, same d fabricate copy) | load-time error naming vocab mismatch | No vocab check (`cortex_v2.py:165`); runtime scatter error risk |
| T16 | Gate calibration over all 40 books at TPR85; report in-store use, per-book use, val false-use; then use saved 4-book threshold | all-40 TPR85 gives ≥.85 (allow ±.02) in-store use on all books and records val false-use; per-book min reported | **FAIL**: saved thr .5607 → .944 use / .833 val; all-40 TPR85 thr .5885 → val .653; per-book .62–1.00 (probe_gpu_gate_books) |
| T17 | Gate invariance to prompt length: same sentence prefix truncated to 8, 32, 64 tokens; and stored-key windows of 2/4/8/64/128 positions | gate comparable (or explicitly length-normalized/recorded); decision stable near threshold | **FAIL** stored-key proxy 0.586→0.672→0.658; window is implicit (`max_positions=64`) (P9) |
| T18 | Gate book balance: per-book pass rate at threshold over 8 prompts/book | report min/max and require min ≥ some floor (e.g. 0.6) or explicit per-book threshold | Current .62–1.00, 27/40 at 1.0; no reporting (F5) |
| T19 | Cloze split integrity for 10×: list books of every `memory_book=False` item; check membership in x10 store docs | zero in-store books in "unseen" split; ≥1 held-out split with items from val books; books 16–39 represented | **FAIL** 36/36 "unseen" cloze items come from 12 x10-store books; books 16–39 have 0 items (F4) |
| T20 | Cloze candidate symmetry: for 20 tasks, assert per-candidate `gate`, `alpha_eff`, effective prompt length identical across candidates | identical gate/window for all candidates in a task; only continuation differs | **FAIL by code**: prompt truncation depends on `len(cid)` (`verifier.py:88-94`) |
| T21 | Harness accounting: recompute `used` from per-candidate rows; count tasks where any candidate used vs `rows[0]`; count tasks where gated score == base score | `used` defined and counted per task; exact path enabled/reported; invariant "used tasks with base==gated identical" explained | `used` = rows[0] only; exact disabled (`.97`→2.0); gated==ungated=.3542 unexplained (F8) |
| T21b | `continuation_logprob` with a candidate longer than `max_ctx` (e.g. 300 tokens) | graceful truncation or clear error; shapes match | **Risk** shapes mismatch when `len(cid) >= max_ctx` (`verifier.py:88-99`) |
| T22 | Round-trip save/load both channels, after a trim and after new docs: compare len, docs, doc_ids, key_mode, sdr_k, max_items, surprises (float vs u8 tolerance) | exact equality on structure; both channels restored; docs == doc_ids set; `max_items >= len` | **FAIL**: exact not saved; docs stale after trim; max_items resets to caller default (F1/F6) |
| T23 | Prune budget: `prune_by_surprise(mem, 0.5)`; per-doc kept vs `round(frac*n)` | within ±1 episode per doc; total within ±#docs | **FAIL** kept 3984–4149/doc (up to +165); total 160,864 vs 159,360 (P7) |
| T24 | Surprise range after prune+save+load: unique values, min/max; then re-prune compressed store at 0.5 and measure kept fraction | range retains usable resolution (or store float16); re-prune deterministic without double-quantization drift | **FAIL** 16 uniq (1×) / 34 uniq (10×) all ≥.87–.94; re-prune near-degenerate (P6) |
| T25 | Load a `proto_512.pt` as `memory_path`; call `read_text`, `recall_text`, `save` | all supported, or reject at load with clear message | **FAIL** AttributeError (`write`/`nearest` missing) (F11) |
| T26 | Inject failure in gate path (e.g. h on CPU vs memory on CUDA) and in exact path | one-time warning + status field; never silently `0.0`/`None` | **FAIL** broad `except` returns 0.0/None (F14) |
| T27 | Artifact selection: simulate 16k ckpt missing (8k fallback) and x10 switch; inspect loaded channels, gate, dim/vocab | all paths switch together; exact 8k used for 8k; x10 pair = x10 primary + x10 raw + x10 gate; validation errors loud | **FAIL** `OWN_EXACT` stays 16k → dropped by dim check; gate chosen independently; no x10 wiring in chat (F6) |
| T28 | `/own read` new doc → `/own quote` for a phrase in that doc in same session and after restart | new doc quoted immediately; index invalidated; no restart needed | **FAIL** `_QUOTE_INDEX` cached from 1× store; new doc invisible (F4) |
| T28b | Corrupt (truncate) a copy of the primary store, then `OwnBrain` load | explicit error naming path; fallback policy if any; other channels still report | **FAIL** unguarded primary load crashes (F14) |
| T29 | 1× regression: `eval_qa_set.py`, `retrieval_qa_eval.py`, `eval_retrieval_qa.py`?(`qa_set`/holdout/unseen), paraphrase, `span_prune`-style cloze at 1× | exact baseline unchanged: qa_set 163/163 lexical+hybrid, holdout 163/163, unseen 164/164, retrieval_qa 30/30, paraphrase 10/16, cloze gated 36.5% (1×) | Baselines recorded in `qa_set*_results.json`, `retrieval_qa_eval.json`, `paraphrase_qa_results.json`, `memory_reencode_results.json`; must be run against immutable copies |
| T30 | `build_qa_set.py` on a store with 40 docs / all 16 stream books | builder generalizes: N indexed docs, negatives from truly unindexed books, no assert N==4 | **FAIL** `assert len(indexed)==4` (`build_qa_set.py:128`) |
| T31 | Determinism: rerun `calibrate_gate_for` twice on same store/cortex; rerun with n_prompts 200 vs 300 and seed variants | identical threshold for same inputs; report sensitivity across seed/n | Same-input deterministic by inspection (fixed seeds `seed_pos=11, seed_neg=13`); sensitivity unreported; x10 used n=200 while default is 300 → undisclosed subsample |
| T32 | Empty store (0 eps): `memory_gate_value`, `ask`, `recall_text`, `generate_text`, `save`/load, `eval_on_cloze` | no crash; gate 0.0; ask message; save/load 0 rows preserves dim/key_mode | `recall_text` falls back to cortex; `ask` returns not-read message; `prune_by_surprise` returns mem; test anyway |
| T33 | Exact-only configuration: primary empty + exact populated; `ask` and `generate_text` | `ask` uses exact channel and reports which channel answered; no false "nothing read" | **FAIL** `ask` early-returns on `len(self.memory)==0` (F7) |
| T34 | `/own status` after F1 trim; `/stats` docs vs memory docs | docs count consistent with episodes (or explicitly shows orphan docs) | **FAIL** docs=40 vs 14 in-memory doc ids (P1) |
| T35 | Budget/footprint: time read of 40 books (chunked), peak `torch.cuda.max_memory_allocated` for load/query/write, and 3-min cap per command | measured numbers recorded in BUILD/VERIFY; peak < ~3.5 GB with both channels; single read chunk < 180 s | Not currently measured/recorded; `torch.cat` growth is O(N²) (F12) |

**Minimum pass bar for a proposal:** it must map every test above to "covered with command+expected" or explicitly justify why not; no `FAIL` rows may remain on T01, T02, T03, T05–T08, T10–T13, T16, T19, T22, T23, T27, T29 for the built artifact.

---

## 3. Scoring rubric proposal (for Round 2 and build verification)

The COUNCIL.md rubric is the right shape but does not yet penalize the specific failure modes above or require reproducible evidence. I propose to operationalize it as follows; the Chair can drop this block into `round2_*.md` score tables unchanged.

### 3.1 Hard gates (vetoes — any unresolved veto blocks merge regardless of average)

- **V1 No silent data loss:** loading any store and writing N episodes must not drop existing episodes unless the caller passed an explicit, documented shrink request; `save()`/`load()` must preserve both channels, `docs ↔ doc_ids` alignment, `key_mode`, `sdr_k`, `max_items ≥ len`, and must be atomic (temp + replace). (F1, F3, F6, F9)
- **V2 Eval-honesty:** an "unseen"/"held-out" split may contain zero books/items present in the evaluated store; reported `used`/gate counts must be defined per task; candidate scoring must not depend on candidate length; baselines (1× qa_set/holdout/unseen, retrieval_qa 30/30, paraphrase 10/16, 1× cloze 36.5%, chat smoke) must be reproducible unchanged. (F4, F8)
- **V3 Scale-aware gate with provenance:** gate calibration must cover all books in the store (or report per-book results), state the feature, window, key_mode, sdr_k and store digest in the gate artifact, and report in-store use and held-out false-use at both 1× and 10×; the same threshold/feature must be used by `generate_text`, `ask`, the eval harness, and chat. (F5, F7)
- **V4 Explicit context/span semantics:** the proposal must state the exact recall horizon and the behavior at: block-aligned prefix, mid-block start, block-boundary crossing, prompt > ctx. Tests T09–T12 must exist and pass for the declared semantics. (F2)
- **V5 Artifact immutability / reversibility:** chat or tests must not mutate benchmark stores/gates in place; all changes reversible, old artifacts loadable (or explicit migration with backup+warn). (F6)
- **V6 Budgeted and measured:** CPU/GPU tests each ≤ 3 min on the 4 GB RTX 3050; measured peak memory and time reported for load, read, query, save at 1× and 10×; no unmeasured "should fit" claim. (F12)
- **V7 Confirmed defects from this report:** the proposal must address F1–F7 explicitly (fix or declare out-of-scope with owner); leaving any of F1–F5 unfixed without a reasoned disposition is a veto.

### 3.2 Weighted dimensions (0–5 each; weighted average ≥ 4.0 to pass)

| Dimension | Weight | 5 (excellent) | 3 (adequate) | 1 (weak) |
|---|---:|---|---|---|
| Correctness & invariants | 25 | Every claimed invariant has a passing command probe incl. adversarial cases; no silent fallbacks; error policy explicit | Main paths work; 1–2 unverified invariants | Hand-waving; relies on "should work" |
| Scale/statistical validity | 20 | Gate calibrated across all books, per-book + val false-use + AUC/TPR reported at 1×/10×; eval labels audited; sample sizes and seeds stated | Calibration on a balanced subset; val false-use reported but book spread not | 4-book calibration generalized; no false-use metric |
| Context/span recall design | 15 | Span semantics formally defined; aligned/mid/boundary/>ctx all tested; horizon stated; measured on real prompts | Semantics stated; some boundary tests | "Full-block keys" claimed as a fix without boundary test |
| Persistence, compat, reversibility | 15 | Both channels + docs + metadata round-trip; atomic; old stores load or migrate with backup; chat writes isolated | Primary round-trip; exact channel or atomicity incomplete | `save` primary-only; in-place artifact mutation |
| Edge-case & test coverage | 15 | All T01–T35 mapped; new ≥3 missed cases per round; tests are executable and deterministic | ≥15 edge tests, gaps acknowledged | Fewer than 8 or untestable |
| Footprint, reproducibility, maintainability | 10 | Measured time/peak mem; committed scripts produce every JSON with protocol/seed/hash; single gate/readout API; no dead/duplicate code | Measured for main path; some ad-hoc results | Unreproducible JSONs; O(N²) growth unmeasured; duplicated gate logic |

Weighted score = `Σ weight_i × score_i / 100` (0–5). Pass: ≥ 4.0 **and** zero unresolved vetoes (matching COUNCIL.md). A dimension may be capped: Correctness ≤ 2 if any central numeric claim lacks both a committed script and a command transcript; Edge-case ≤ 2 if the proposal reuses block-aligned-only recall tests as evidence.

### 3.3 Required evidence format per scored proposal (Round 2 / VERIFY)

```json
{
  "proposal": "<role or filename>",
  "scores": {"correctness": 0, "scale_validity": 0, "span_design": 0,
             "persistence": 0, "edge_coverage": 0, "footprint_repro": 0},
  "weighted": 0.0,
  "vetoes": ["V1: ... (file:line or probe)"],
  "test_map": {"T01": "pass|fail|partial|not_covered", "...": "..."},
  "claims_evidence": [
    {"claim": "gate AUC .78 at 1x", "provenance": "file:line | script + command", "verified_by": "reviewer probe id"}
  ],
  "new_edge_cases_missed_by_others": ["..."],
  "evidence": ["c:\\...\\file.py:123", "python3.13 <probe> -> ..."]
}
```

### 3.4 Acceptance checks the Chair should run on the built artifact (before declaring success)

1. Re-run probes P1 (max_items), P2 (sdr_k), P4 (block>ctx), the `tofile/np.load` round-trip, and the GPU boundary cases A/B/C/D/E; all must match the proposal's declared semantics.
2. Round-trip a copy of both 1× and 10× stores through load→write 3 eps→save→load; assert `len`, docs, doc_ids, surprises, key_mode, sdr_k, max_items.
3. Run all 1× baselines unchanged on immutable copies; diff summary numbers against `qa_set*_results.json` / `retrieval_qa_eval.json` / `paraphrase_qa_results.json` / `memory_reencode_results.json`.
4. Recompute gate calibration on all 40 books and report per-book min/max use, val false-use, AUC at 1× and 10×; assert the gate file records digest, key_mode, sdr_k, feature, window, seed and command.
5. Verify no chat/eval command writes to `cortex_v2/episodic_memory_16k_compressed.pt` or `memory_gate_16k_compressed.json` (hash before/after).

---

## 4. What would change my mind / limits of this review

- **F1 (max_items):** if the Chair intends `OwnBrain(max_items=...)` to always be a hard cap and chat is never run against a store larger than 50k, the severity drops; but `memory_x10_results.json` and the brief explicitly target 160k in chat, and `compress_memory` creates >50k stores with a 50k cap, so the combination remains a blocker unless enforced by an assert or a load-time error. A caller-side `max_items=max(len)` plus a test would resolve it.
- **F2 (alignment):** my probe used a fresh in-memory store built by the same `read_tokens` path on the current 16k GELU+LoRA cortex. If the intended semantics are explicitly "exact recall only for prompts beginning at a 256-block boundary (as produced by the corpus loader)", then the finding becomes a documentation/eval-label fix rather than a code bug — but the brief's phrase "context-stable recall/span semantics" and `/ask`'s arbitrary-offset passages mean that semantics would not satisfy the goal. My probes did not load the exact channel simultaneously; the exact channel shares the same block-local keys (raw store is built by the same `read_tokens`), so the boundary behavior applies equally.
- **F5 (gate numbers):** my independent reproduction used 8 prompts/book × 40 books (320 pos) and 150 val prompts with the same `_sentence_prefixes` method, whereas the recorded run used 200 prompts from 4 books. The absolute val_use differs (.833 vs .895) due to sampling and prompt text; the 4/40-book bias, threshold gap (.5607 vs all-40 .5885), per-book spread (~.075 vs pos–val gap ~.02) and AUC ~.65 are consistent across both. If a hidden stratified calibration exists, the artifact does not record it — show the script and I will re-score.
- **P8** uses stored keys as query proxies (with self-matches masked) rather than model forward passes; it is corroborating only. The per-book GPU probe is the primary evidence for F5; P9 is a mechanism demonstration, not a population estimate.
- **OOM:** I did not reproduce the 4 GB CUDA OOM in these short probes (in-memory 1k-key store, 2 s load + 0.3 s read + 0.6 s queries; the 10× load + 320 forwards peaked without error in 6 s). F12 is a structural/performance concern from code inspection, not a measured OOM cause. A measured `torch.cuda.max_memory_allocated` for the 10× load + first write (T35) would settle it.
- **Other council members' probe files** (`_probe_cpu.py`, `_probe_mem.py`, `_probe_mem_out.json` in this run directory) were left untouched; I did not rely on them.
- If any of the "current" behaviors above is already fixed in a branch not present in the working tree, point me at the commit and I will re-run the same probes.

---

## Appendix A — Probe command transcripts (excerpts)

All commands run from `C:\Users\User\OneDrive\Desktop\Experiment` with `python3.13`, read-only; probes live in the scratch dir.

**P1/P2/P4/P6/P7 (CPU, `probe_adv.py`):**
```
== P1 max_items via OwnBrain default (what chat.ensure_own does)
loaded eps 160864 max_items 50000 docs 40 key_mode sdr sdr_k 64
next_doc_id 40
after 3-ep write: eps 50000 docs present in memory [27, 28, ..., 39, 40] n_docs_in_mem 14 | docs dict still has 40 entries
counts for doc0/doc39: 0 4006
== P2 exact channel sdr_k mismatch
stored 64-hot loaded with sdr_k=128: self-query sims [0.5, 0.5, 0.5, 0.5, 0.5] vals match [True, ...]
exact flags at thresh .97: [False, False, False, False, False]
== P3 key_mode migration + dtype tolerance
dense saved -> sdr migrated: stored_mode dense loaded mode sdr keys dtype torch.float32 unique per row 64
== P4 read_tokens(block > ctx)
block=4: n=19 keys=(19, 8) vals=(19,) vals/keys equal=True
block=8: n=19 keys=(19, 8) vals=(19,) vals/keys equal=True
block=9: EXC RuntimeError: Size does not match at dimension 0 expected index [9, 1] to be no larger than self [8, 32]
block=16: EXC RuntimeError: Size does not match at dimension 0 expected index [16, 1] to be no larger than self [8, 32]
== P5 degenerate reads (dummy, ctx=8, block=8)
len(ids)=0: n=0 doc_id=None keys=(0, 8) docs=[]
len(ids)=1: n=0 doc_id=None keys=(0, 8) docs=[]
len(ids)=2: n=1 doc_id=0 keys=(1, 8) docs=['0']
len(ids)=3: n=2 doc_id=0 keys=(2, 8) docs=['0']
== P6 surprise dynamic range (u8) on saved stores
episodic_memory_16k_compressed.pt: uniq=16 min=0.941 max=1.000 mean=0.992
episodic_memory_16k_x10_compressed.pt: uniq=34 min=0.871 max=1.000 mean=0.986
episodic_memory_16k_sleepraw.pt: uniq=256 min=0.000 max=1.000 mean=0.783
== P7 prune_by_surprise tie inflation on quantized surprises
raw 318680 -> kept 160864 (0.5048) max_items 318680
per-doc kept min/max 3984 4149 docs 40
 doc0: unique surp=256 thr=0.9608 kept_ge_thr=4024 target~3984
 doc39: unique surp=256 thr=0.8863 kept_ge_thr=4006 target~3984
```

**P8/P9 (stored-key proxies):**
```
== P8 per-doc in-store gate (stored keys as queries, full compressed store)
gate(mean top1 over 64 held-out stored keys) per doc: min 0.605 p25 0.625 med 0.634 p75 0.643 max 0.687
== P9 gate vs number of positions averaged (doc 0)
  2 positions: 0.586 | 4: 0.652 | 8: 0.672 | 16: 0.666 | 32: 0.666 | 64: 0.658 | 128: 0.636
```

**GPU block-alignment probe (`probe_gpu_align.py`, 3.2 s total, cuda:0, `lora True`):**
```
cortex abl_16k_fullkv_gelu_full device cuda:0 ctx 256 lora True (1.9s)
read_tokens: {'n': 1023, 'base_nll': 3.2508, 'base_top1': 0.4174, 'mean_surprise': 0.698, 'doc_id': 0} eps 1023 (0.3s)
[A aligned-block-start len100] top1=8/8   steps sims: all 1.0 (exact True)
[B len248 crosses 256 (gen 20)] top1=13/20 steps sims: 1.0 ×9, then .766, .812, .75, .812, .75, .656, .688, .781, .797, .641, .828
[C mid-block start offset10 len100] top1=1/8  sims .938, .969, .781, .688, .625, .797, .781, .812
[D mid-block start offset100 len100] top1=6/8  sims .938, .906, .938, .969, .922, .906, .969, .75
[E aligned len250 -> crosses at +6] top1=11/12  sims 1.0 ×7, then .766, .812, .75, .812, .75
```

**GPU gate reproduction (`probe_gpu_gate_books.py`, 5.9 s, 40 books × 8 prompts, 150 val):**
```
loaded x10 store eps 160864 key_mode sdr
saved x10 gate threshold 0.5607
ALL 40 books: pos n=320 med=0.6289 | val med=0.6094 | AUC=0.653
at saved thr 0.5607: mem_use(all40)=0.944 val_use=0.833
recalibrated thr(all40, TPR85)=0.5885: val_use=0.653
between-book mean spread: 0.075 (min 0.584 book 28, max 0.659 book 21)
per-book pass-rate at thr: min 0.62 max 1.00 ; 27/40 books at 1.00 ; books with pass rate 0: []
books 0-3 only: n=32 TPR85 thr=0.5747 val_use_at_thr=0.787
```

**Chunk cache check:**
```
files 24
pg110.npy size 15936 head b'3\x00\x80\x01\x13\x01\x04\x01' is_npy False n_u16 7968
  np.load FAIL: ValueError This file contains pickled (object) data...
  fromfile (7968,) min/max 0 16339
```

**Duplicate doc_id read (dummy):**
```
duplicate doc_id read: eps 22 docs ['0'] next_doc_id 1 r 11 11
```

**Artifact facts observed:** `episodic_memory_16k_compressed.pt` (1,135,491 B, mtime 18:43:36) vs `memory_gate_16k_compressed.json` (`bytes 1135555`, mtime 18:34:51); x10 stores: raw 318,680 eps / 22.32 MB, compressed 160,864 eps / 11.44 MB, 40 docs, each raw doc exactly 7,967 eps; active 1× compressed 15,936 eps (4 docs); `16k_sleepraw` 31,868 eps; `16k.pt` 31,872 eps. `memory_compression_results_16k.json` describes a different `surprise_50` store (16,192 eps, 1,152,901 B, gate .4929) than what is active.
