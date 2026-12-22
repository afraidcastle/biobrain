# Adversarial Verification V3 — Evaluation Honesty & Statistical Validity

Run: `council/runs/2026-12-22_root_x10/` · Role: Adversarial Verifier V3 (Eval Honesty & Statistics)
Round: independent Round-1 audit (pre-`BUILD.md`). No source edits. All probes read-only on repo
artifacts; outputs and probe scripts are in this run directory (`_v3_*`).

Status: audit complete; `BUILD.md` verification and Phase-0 pass/fail scoring are pending the
builder's artifact (the E-table in §5 and the veto list in §6 are the acceptance harness).

Baseline: git `HEAD = 5b90a86`. While this audit ran, the builder's Phase 0 edits appeared in the
working tree (`chat.py, compress_memory.py, cortex_v2.py, live.py, scale_memory_x10.py,
span_prune_memory.py, verifier.py`; mtimes 19:12–19:14). **Line citations below refer to HEAD
5b90a86.** Working-tree edits seen: `verifier.prompt_gate`/shared gate, `prune_by_surprise`
capacity fix, token-cache `.npy` fix. They do not change any conclusion here: the evidence
probes reproduce the saved results exactly (below) and are not an artifact of the edits.

---

## 0. Verdict

**The current 10× evaluation cannot arbitrate anything about the 10× store or gate, and every
10× gate/cloze number now in the repo is invalid as evidence.** Four independent facts:

1. **96/96 cloze_mc items come from books that are in the 10× store.** All 36 "unseen" items are
   from 12 books that the 10× build added to the store; 6 of the 36 are from the two books the
   active sleep-LoRA was trained on. There is no unseen cloze item left.
2. **The reported 10× "gated" result is indistinguishable from always-on memory and from no
   memory at all.** Reproduced today: base (no memory) **31/96**; 10× gated **34/96** (McNemar
   p=0.25); 10× ungated **34/96** (identical predictions); gate fires on **95/96**; all 3 flips
   are on books the 10× build added, and **2 of the 3 disappear when the task's own book is
   removed from the store** (leave-one-book-out probe). On the 60 original-store items, memory
   contributes **0/60** in base, gated, ungated and LOBO.
3. **The 10× gate threshold is not a gate.** `0.5607` (calibrated on the first 4 of 40 books)
   fires on **94.7%** of store-book prompts and **83.3% [76.7–88.4%]** of prompts from the 13
   genuinely unseen `val` books; per-val-book false-use is **0.583–1.0**. The 1× threshold
   `0.5208` fires on **98.7%** of val prompts at 10×. Threshold transfer across store size is
   catastrophic for the top-1 feature (FPR .25→.84 on the same prompts when N goes 15,936→160,864).
4. **The 96-task benchmark is underpowered and near chance.** Base accuracy is 31/96 = 32.3%,
   not significantly above the 25% chance level (exact two-sided p=0.131). Minimum detectable
   paired effect at n=96 is **≈12.8pp** (80% power, 2-sided .05); the claimed 1×-vs-10×
   difference is **1 item**. The 1× store variant was chosen by maximising gated accuracy on
   these same 96 items (`compress_memory.py:289-296`; `surprise_50` selected at .375), and the
   active re-encoded store then scores .3646 on the same items — in-sample in both cases.

The honest summary of the current 10× state is: **no measurable memory benefit; gate effectively
open; eval set fully in-store.** That is not a bug in one line — it is an evaluation-protocol
failure. Section 7 gives the corrected protocol and the numbers the builder must hit; Section 9
lists vetoes.

---

## 1. Method and probes (all commands below run from repo root)

I reproduced the saved artifacts first, then ran independent probes that do not depend on the
builder's new code:

| Probe | File | Runtime | What it does |
|---|---|---:|---|
| meta/splits/QA/store audit | `_v3_probe_meta.py` → `_v3_probe_meta_out.json` | CPU ~15s | corpus split overlap with x10 books; think_tasks composition; QA-set meta/results, hashes, mtimes; store metadata/hashes; gate artifacts |
| cloze eval audit | `_v3_probe_cloze.py` → `_v3_probe_cloze_out.json` | GPU ~88s | 96 cloze_mc under base, 10× gated/ungated, 1× gated/ungated; per-task gate, `used`, candidate scores |
| gate distribution per book | `_v3_probe_gate.py` → `_v3_probe_gate_out.json` | GPU ~21s | 320 prompts from the stored prefix of all 40 store books vs 156 prompts from all 13 val books; s1 & margin38; thresholds/budgets |
| store-size transfer | `_v3_probe_transfer.py` → `_v3_probe_transfer_out.json` | GPU ~11s | same prompts through 1× (15,936) and 10× (160,864) stores; cross-apply calibrated thresholds |
| leave-one-book-out | `_v3_probe_lobo.py` → `_v3_probe_lobo_out.json` | GPU ~17s | re-scores cloze with the task book's rows removed from the 10× store (matches HEAD scoring exactly) |
| statistics | `_v3_stats.py` → `_v3_stats_out.json` | CPU ~20s | Wilson CIs, exact McNemar/Fisher, power/MDE, micro vs macro, in-store-prefix geometry |

Reproduce with:

```bash
cd C:/Users/User/OneDrive/Desktop/Experiment
python3.13 council/runs/2026-12-22_root_x10/_v3_probe_meta.py
python3.13 council/runs/2026-12-22_root_x10/_v3_probe_cloze.py       # < 3 min GPU (88s)
python3.13 council/runs/2026-12-22_root_x10/_v3_probe_gate.py
python3.13 council/runs/2026-12-22_root_x10/_v3_probe_transfer.py
python3.13 council/runs/2026-12-22_root_x10/_v3_probe_lobo.py
python3.13 council/runs/2026-12-22_root_x10/_v3_stats.py
python3.13 eval_qa_set.py --out council/runs/2026-12-22_root_x10/_v3_qa_current.json  # 17s
```

**Cross-check that the probes are faithful:** they reproduce the saved artifacts exactly.

| Saved artifact | Saved numbers | My probe (HEAD scoring) | Match |
|---|---|---|---|
| `memory_x10_results.json` cloze | gated .3542, mem .30, unseen .4444, used 95, ungated .3542 | 34/96, 18/60, 16/36, used 95, 34/96 | exact |
| `memory_reencode_results.json` (1×) | base .3229, gated .3646, mem .35, unseen .3889, used 73, ungated .3542 | 31/96, 35/96, 21/60, 14/36, used 73, 34/96 | exact |
| `memory_gate_16k_x10_compressed.json` | thr .5607, mem_use .845, val_use .895 | store TPR .947, val FPR .833 (different prompt pool, same direction) | consistent |
| `qa_set_results.json` | 163/163 lexical and hybrid | current store re-run: 163/163 | exact |

So the problem is not reproducibility of the numbers — it is what they mean.

---

## 2. Ranked findings

Severity: **BLOCKER** = a claim or gate decision built on this is invalid; **HIGH** = must be
fixed before the corrected eval is accepted; **MEDIUM** = required for provenance/robustness.

---

### F-V3-01 — BLOCKER — 10× eval is 100% in-store; "unseen" is not unseen; memory effect is null

**Evidence**

- `tasks_v1.py:24` hardcodes `MEM_BOOKS = {"pg1023","pg1257","pg145","pg16328"}`. Cloze items
  60 mem-book + 36 unseen-labelled are generated from the 16 `corpus_v2/stream` books
  (`tasks_v1.py:34-43, 72-141`). All 16 stream book IDs appear in
  `configs/memory_x10_books.json` (`_v3_probe_meta_out.json` →
  `think_cloze.cross = {(True,True): 60, (False,True): 36}`).
- The "unseen" group is 36 items = 12 books × 3 items. Those 12 books are all in the 10× store
  (x10 docs 4–15). Meta-label `memory_book=False` is computed only against the 4-book 1× set.
- **6 of those 36 items are from `pg1661` and `pg2147`**, the two books in the active LoRA:
  `runs/abl_16k_fullkv_gelu_full/sleep_lora.pt` meta =
  `{mode: seq_replay_guarded, book_a: pg1661, book_b: pg2147, steps: 40}`. On those 6 tasks base
  is already 4/6 (66.7%) vs 27/90 (30.0%) elsewhere.
- **79/96 prompts are literally inside the stored 7,968-token prefix** (49/60 mem-book, 30/36
  unseen-labelled); the rest are from the same books but past the prefix (stored prefix decodes
  to 22,850–31,904 chars; `tasks_v1` samples `text[:30000]`). **0/96** are block-aligned, which
  is the only condition under which the stored hidden key is an exact match (block-local key
  finding F2).
- Memory effect (probe #2, probe #5):

| Mode | acc | 95% Wilson | mem-book (60) | "unseen" (36) | macro/book | used | gate median | flips vs base |
|---|---:|---|---:|---:|---:|---:|---:|---|
| base (no memory) | 31/96 = .3229 | [.238,.422] | 18/60 | 13/36 | .3458 | 0 | — | — |
| 10× gated .5607 | 34/96 = .3542 | [.266,.454] | 18/60 | 16/36 | .4083 | 95 | .639 | +3/−0, McNemar p=.250 |
| 10× ungated (always on) | 34/96 = .3542 | [.266,.454] | 18/60 | 16/36 | .4083 | 96 | .639 | +3/−0 |
| 10× LOBO (own book removed) | 32/96 = .3333 | [.244,.436] | 18/60 | 14/36 | — | 80 | .6005 | +1/−0 |
| 1× gated .5208 | 35/96 = .3646 | [.275,.464] | 21/60 | 14/36 | .3792 | 73 | .571 | +5/−1, p=.219 |
| 1× ungated | 34/96 = .3542 | [.266,.454] | 20/60 | 14/36 | .3750 | 96 | .571 | +5/−2, p=.453 |

  - 10× gated and 10× ungated produce **identical** predictions; memory changes the arg-max on
    only **3 of 95** fired tasks. All 3 flips are on `pg5122`, `pg78032`, `pg78053` — books added
    by the 10× build. LOBO removes own-book rows: 2 of the 3 flips vanish (`full 34 vs lobo 32`),
    so ~2 items are a real (tiny) own-book memory effect; 1 is from other rows.
  - On the four original-store books: base 18/60 = gated 18/60 = ungated 18/60 = LOBO 18/60.
  - Base 31/96 is **not** significantly above chance 25% (exact two-sided p=0.131). Cluster
    bootstrap over books for macro diff 10×−base: **+3.4pp, 95% CI [0.0, +8.3pp]**; 1×−base
    +4.1pp [0.0, +8.3pp]. Both touch zero.
- Stored evidence in `memory_x10_results.json:403-409` reports only `gated` and `ungated`; there is
  no base row. `scale_memory_x10.py:148-152` computes `eval_on_cloze(..., None, gate_thr)`, which
  has no no-memory baseline (`compress_memory.py:122-147`).

**Why it blocks:** the BRIEF sentence "Gated cloze: 1× 36.5%, 10× 35.4%" reads as near-parity
between 1× and 10×. In fact both are within noise of base, and the 10× "gain" is 3 items on
newly added in-store books; the 1×/10× difference is 1 item. Nothing about store quality, gate
quality, or scale is measured. Two-item own-book contribution is not a memory benefit.

**Required fix:** stop using this split for any 10× claim; label the 96-task result "obsolete —
all items in store; base 31/96, gated 34/96 p=.25; own-book ablation 32/96". Adopt §7 (corrected
split, balanced, in-prefix, base/ungated/gated/LOBO + positive control).

**What would change my mind:** a corrected split with ≥280 clean in-prefix mem tasks showing
gated−base ≥ +8pp (CI>0) and full−LOBO ≥ +5pp, plus aligned positive control ≥80%.

---

### F-V3-02 — BLOCKER — Gate calibration and threshold policy are invalid at 10×

**Evidence**

- `compress_memory.py:86-91` (HEAD): positives are sentence prefixes from
  `sorted((corpus_v2/stream).glob("*.txt"))[:4]` = the four original books only; negatives are
  `val.txt[:400000]` = **one val book** (`pg3253`, Lincoln papers; `_v3_probe_meta_out.json`).
  `calibrate_gate_for` picks the threshold as the pos-pool quantile at TPR .85
  (`compress_memory.py:110-118`) and reports `mem_use_rate`/`val_use_rate`. It never samples the
  other 36 store docs, never holds out prompts, and never records a store digest.
- Even the 4-book positive pool contains out-of-store text: `pg16328`'s stored prefix is only
  22,850 chars but the sampler reads `[:30000]` chars (`compress_memory.py:88-89`), so a large
  share of its "positive" prefixes are not in the store.
- Independent gate probe (#3), 320 prompts from the **stored prefix text** of all 40 store docs
  (8/doc) vs 156 prompts from all 13 val books (12/book):

| Feature | AUC | pos med | neg med | @ threshold | store TPR | val FPR (95% CI) | per-store-book pass | per-val-book FPR |
|---|---:|---:|---:|---|---:|---|---:|---:|
| **s1 top-1 (current)** | .644 | .6287 | .5979 | **.5607 (current 10× gate)** | **.947** [.917,.967] | **.833** [.767,.884] | .625–1.0 | **.583–1.0** |
| s1 top-1 | — | — | — | .5208 (current 1× gate) | .994 | **.987** [.954,.996] | .875–1.0 | .917–1.0 |
| margin38 | .776 | .0846 | .0568 | neg-quantile b=.25 → **.0703** | **.716** [.664,.762] | .25 (by construction) | **.25**–1.0 | max **.417** |
| margin38 | — | — | — | b=.15 → .0803 | .544 [.489,.597] | .15 | .125–? | max .333 |
| margin38 | — | — | — | b=.10 → .0890 | .444 | .10 | 0–? | max .25 |
| s1 top-1 | — | — | — | neg-quantile b=.25 → .6458 | **.344** | .25 | **0**–? | — |
| s1 top-1 | — | — | — | b=.40 → .6151 | .666 | .40 | .25–? | — |

  - Gate scientist's 470-prompt probe (pos 320 / val 150 from the single Lincoln book) got
    s1 AUC .653, m38 AUC .812. My pool (all 13 val books) gives s1 .644, m38 .776: the negative
    book composition moves the m38 threshold at b=.25 from **.0642 → .0703** and TPR .766 → .716.
    That is a 9–10% swing in the operating point from which single val book you calibrate on.
  - **Store-size transfer** (probe #4, same 32 first-4-book prompts + 156 val prompts, only N
    changes 15,936 → 160,864):

| Feature | AUC 1× | AUC 10× | threshold calibrated on 1× val at b=.25 | TPR at 10× | FPR at 10× |
|---|---:|---:|---|---:|---:|
| s1 top-1 | .759 | .624 | .5605 (≈ current .5607) | .906 | **.840** |
| s1 top-1 | — | — | b=.15 → .5781 | .844 | **.724** |
| margin38 | .818 | .756 | .0724 | .562 | .212 |
| margin38 | — | — | 10× val b=.25 → .0703 | .625 | .250 |

  - `s1` is quantized on the `sdr_k=64` grid: `.5607` means “≥36/64 = .5625”. Ties + a
    single-book negative pool make the 4-decimal threshold an illusion of precision. Record
    the tie rule and the actual grid in the artifact.
- `memory_gate_16k_x10_compressed.json` records only threshold/method/rates/episodes/bytes; no
  store sha, `key_mode`, `sdr_k`, feature name, seed, positive/negative pool provenance, or
  holdout. `x10_gate_results.json` (margin .0476/.06/.08; "dual_exact16": true) has **no
  producing script anywhere in the repo** (`grep -rln "gate_scale_tests\|scale_findings" *.py`
  → empty; no writer for `x10_gate_results.json`). It is unreproducible narrative.

**Verdict on the current feature/threshold:** s1 at .5607 is effectively open (store TPR .947,
val FPR .833). No threshold of s1 can meet a credible false-use budget while keeping TPR:
at b=.25 TPR is .344; at the threshold where TPR=.666 the val FPR is .40. `margin38` is the
only candidate with a defensible operating point, and only at budget ≥.20–.25.

**Required fix:** gate v2 calibration per §7 and DECISIONS Phase 1: all-40-doc strobe positives
(≥20 prompts/doc, drawn from stored prefix text), negatives from ≥4 disjoint val books
(≥60/book), stratified calib/holdout, negative-quantile threshold with tie rule, per-book
reporting, digest/provenance schema. Do not ship `.5607`.

---

### F-V3-03 — BLOCKER for any QA claim — QA/QuoteIndex hardcoded to the 1× store; sets saturated; stale artifacts

**Evidence**

- `retrieval_qa.py:24` `DEFAULT_STORE = cortex_v2/episodic_memory_16k_compressed.pt`;
  `eval_qa_set.py:89-90`, `eval_retrieval_qa.py:109-110`, `build_qa_set.py:114` all default to it.
- `build_qa_set.py:128`: `assert len(indexed) == 4 and unindexed_files`. `build_qa_set`
  **cannot build a 10× set**:
  - store mode reads `corpus_v2/stream/pg{bid}.txt` for every doc (`:115-121`); 24 of the 40
    store docs are train books with no stream file → `FileNotFoundError` (raw files exist for
    24/24, stream files 16/16 only; `_v3_probe_meta_out.json`).
  - with 40 docs, `unindexed_files` from `stream_dir` is empty → the assert fails anyway.
  - `AUTHORS` (`:30-43`) has verified labels for only 8 of 40 books; author/translator items for
    the other 32 need labels (title-only entity/cloze/title items can proceed without them).
- `QuoteIndex.from_store(x10)` loads 40 docs, but `_load_doc_text` (`retrieval_qa.py:125-131`)
  falls back to `info["text"]` which is **exactly 8,000 chars for all 40 docs** (probe); for the
  24 train docs there is no stream file, so a 10× index would mix full-book text for 16 docs
  with 8k-char prefixes for 24 — inconsistent coverage that silently biases both positives and
  negatives (BM25 df/length stats too).
- Existing QA sets: `qa_set.json` 163 items = 123 pos (author_metadata 11, author_topic 32,
  entity 40, cloze 40) + 40 neg (20 absent-term + 20 unindexed sentence); **all 20 sentence
  negatives come from one book** (`pg78091`, 10× doc 7), not the "12 non-indexed stream books"
  claimed in meta (`build_qa_set.py:292-307` breaks after the first book; meta at `:344`).
  `qa_set_holdout.json` = same 4 books, seed 77777, all 20 negatives from `pg78075`;
  `qa_set_unseen.json` = 4 stream books `1661,2465,5122,59892` — **all now in the 10× store**;
  its 20 sentence negatives are from `pg145`, which is itself a 1× store doc.
- Results are saturated: 163/163 (Wilson 95% CI [.977,1.0]), 164/164 [.977,1.0], 30/30
  [.887,1.0]. Rule of three: a 163-item perfect run only rules out a failure rate above ~1.8%;
  the 30-item `retrieval_qa_eval` only rules out >11.4%. All six types are 100%, dev and test
  both 100%. **There is no discriminative signal**: hybrid and lexical differ in score on 137/163
  rows but produce identical titles and identical pass counts (`qa_set_results.json`); the
  memory bonus `0.35·max(0,sim−0.5)·2` is ~0.04–0.12 against BM25 scores of ~34 (see
  `retrieval_qa.py:238-239`, and row scores such as 34.5292 vs 34.5730 for
  `author_metadata-000`). QA measures BM25 routing, not memory.
- `eval_qa_set.py`:
  - `doc_ok` is `doc_title.lower() in title.lower()` (`:36-39`) — substring, not doc_id. Titles
    with "vol. 3 of 4"/"vol. 4 of 4", "Weird Tales … Number 1/Number 4" make this brittle; the
    item already has `doc_id`.
  - `kw_ok` is near-tautological for `entity` and `author_topic` because the keyword is the
    entity in the query; it is only informative for `author_metadata` and `cloze`.
  - `unseen_stream` mode keys docs `"0".."3"` by enumerate order (`:95-105`); with `--hybrid`
    and any brain whose docs are `"0".."3"` (1× store, or the first four docs of the 10× store),
    `_memory_doc_scores` maps memory hits to **different books** (1× doc 0 = Bleak House vs
    unseen doc 0 = Sherlock Holmes). Memory bonus is tiny so the outcome hides the bug.
- **Staleness is real, not hypothetical:**
  - Active 1× store: `episodic_memory_16k_compressed.pt` mtime **18:43:36**, bytes **1,135,491**.
  - `memory_gate_16k_compressed.json` built **18:34:51**, recorded bytes **1,135,555**;
    `memory_reencode_results.json` built **18:35:01**, bytes **1,135,555**. The gate and the
    reencode record describe a store that no longer exists byte-for-byte.
  - `qa_set_results.json` / `qa_set_holdout_results.json` / `qa_set_unseen_results.json` /
    `retrieval_qa_eval.json` are all mtime **18:10**, 33 minutes before the store was replaced.
    None of these result files record a store path, store sha256, seed, or mtime, so staleness
    is undetectable from the artifact. `retrieval_qa_eval.json` contains only `lexical` (no
    `hybrid` row though the script supports it).
  - Re-running `eval_qa_set.py` today gives 163/163 again, so the current numbers are not
    contradicted — but the artifact chain cannot prove that until regenerated with provenance.
- `chat.py` (working tree) now prefers `QuoteIndex.from_brain(brain)`; `retrieval_qa.DEFAULT_STORE`,
  `eval_*` defaults and `build_qa_set` remain 1×-hardcoded. That is a half-fix: eval/QA scripts
  still silently test the 1× store.

**Verdict:** QA/QuoteIndex may be cited only as a 1× lexical regression check with exact 100%
baselines, and only after regeneration with provenance. It cannot support any 10× claim, any
memory-contribution claim, or any regression claim finer than ~2% (163 items) / ~11% (30 items).

---

### F-V3-04 — BLOCKER for statistical claims — 96-task noise, selection on the eval set, no CIs/paired tests

**Evidence**

- Sample size/power (`_v3_stats_out.json`; paired McNemar, φ=.20 discordance, α=.05 two-sided,
  80% power):

| n | paired MDE (φ=.20) | φ=.15 | φ=.25 | independent 2-proportion MDE |
|---:|---:|---:|---:|---:|
| 96 | **12.8pp** | 11.1pp | 14.3pp | 19.0pp |
| 168 | 9.7pp | 8.4pp | 10.8pp | 14.4pp |
| 240 | 8.1pp | 7.0pp | 9.0pp | 12.0pp |
| 280 | 7.5pp | 6.5pp | 8.4pp | 11.1pp |
| 460 | 5.8pp | 5.1pp | 6.5pp | 8.7pp |

  Every reported 10×/1× gap here is 1–4 items (1–4pp): 1/3 to 1/10 of the noise floor.
- Base 31/96 vs chance 25%: exact two-sided p=0.131 (mean 24, sd 4.24; 31 is only 1.65σ up).
- **Selection on the eval set:** `compress_memory.py:289-296` chooses the smallest store variant
  within 0.5pt of the best `gated_acc` on the **same 96 tasks**, copies it to the active
  `episodic_memory_{tag}_compressed.pt`, and writes that accuracy into the gate artifact. The
  1× "36.5%" is therefore an in-sample number (variant chosen on the same 96 items; winner's
  curse).
  `x10_gate_results.json` selects thresholds/margins on the same 96 items (`used 95→58, same
  cloze`) with no holdout. The 96-item set is the tuning set and the test set.
- **Denominator/weighting trap:** micro accuracy .3542 weights the 4 memory books at 60/96 =
  62.5%; the unweighted per-book macro is **.4083** for the same predictions (and .3458 for
  base). For "unseen" the 36 items are only 3 per book across 12 books. Neither weighting is
  wrong in principle, but the headline number flip-flops by 5.4pp depending on which is used,
  and nobody declared a primary. The gate scientist's "mem vs unseen" comparisons use 60 vs 36
  with 4 vs 12 books — an item-level Fisher test gives p=.188 at 10× (18/60 vs 16/36); it is not
  a book-level result.
- No CIs, no paired tests, no per-book tables in `memory_x10_results.json` or
  `memory_reencode_results.json`; only rounded point estimates and `used`.
- `used` is counted as `float(rows[0].get("alpha_eff")) > 0` (`compress_memory.py:138`); the
  candidate-independent fix is good hygiene, but `used` is a gate statistic, not "memory helped".
  A third metric is needed: effective-change rate (argmax differs from base). At 10× it is
  **3/95 = 3.2%**; at 1× **6/73 = 8.2%**.
- "Same cloze while `used` 95→58" is not an equivalence result; with n=96 and no equivalence
  margin or CI, it is a null result with an MDE of ~13pp. The same applies to "10× ≈ 1× cloze".

**Required fix:** report `(k,n)` + Wilson CI + book-cluster bootstrap CI + exact paired McNemar
for every comparative claim; declare micro or macro primary in advance; never call a difference
"no change" without an equivalence margin and adequate n; keep selection strictly on a dev split
— the eval split is touched once.

---

### F-V3-05 — HIGH — Evaluation path ≠ deployment path (exact recall, gate window, `used`)

**Evidence**

- HEAD `verifier.py:111-113`: `continuation_logprob` calls
  `query_probs(last_h, ..., exact_thresh=2.0)` — exact override is impossible (sim ≤ 1).
  `generate_text` (`cortex_v2.py:376-385`) and `ask()` (`:427-432`) use `exact_thresh=0.97` and
  a one-hot override. So the scored "gated cloze" does not measure the readout chat uses; it
  cannot see the exact-channel benefit later claimed by "dual exact works" probes.
- HEAD `verifier.py:104-110`: gate computed over `h[:len(pid)]` with `h` including the
  candidate's tokens and `pid` possibly left-truncated per candidate (`:90-91`), so candidates of
  different lengths can see different gate windows on long prompts. My probe confirms this is
  **not triggered by the 96 cloze items** (max prompt 53 tokens < 256; gate is identical across
  candidates; my prompt-only-gate reproduction gives exactly 34/96, 18/60, 16/36, used 95), but
  it is a latent bug; the builder's `prompt_gate` fix is correct. Expect no number change from
  that fix alone.
- Three gate windows exist: `generate_text` (current context), `ask` (assembled question +
  retrieved passage), `continuation_logprob` (prompt). Only one `gate_use()` path should decide.
- `eval_on_cloze` passes `base_best=None` and never computes the no-memory baseline; `rows[0]`
  for `used`. `query_probs` exact policy is not parameterized in the result JSON.

**Required fix:** one shared `gate_use()` + one exact policy in `generate_text`, `ask`,
`continuation_logprob`, `eval_on_cloze`; report path ID/policy in results; positive-control
aligned tasks must exercise the exact override path if it is enabled in chat. Do not cite
"dual_exact16: true" without a committed script and task-level numbers.

---

### F-V3-06 — HIGH — Store content confounds: 24/40 store books are in the cortex training set; LoRA books flagged

**Evidence**

- `configs/memory_x10_books.json` selection = "4 active stored + 12 other stream + 24 medium
  train/val (250k–900k chars, sorted descending chars)". Actual overlap with
  `corpus_v2/meta.json`: **in_train 24, in_val 0, in_stream 16**; per-index split: docs 0–15 =
  stream, docs 16–39 = train (`_v3_probe_meta_out.json`). The selection string says "train/val"
  but no val doc was selected; a future rebuild choosing by size from train+val could eat the
  only clean holdout. Freeze and assert val-disjointness in config, not by luck.
- Those 24 books (`730,158,78009,2160,345,110,245,69608,601,98,284,63469,1342,78016,78013,
  78017,1727,161,68957,2413,36034,78104,768,78019`) were trained on for 7,600 steps
  (`run_meta.json`, `best.pt` chosen on val BPB, `train_cortex.py:329-332`). Any "memory"
  benefit measured on them is confounded with parametric knowledge; any base metric on them is
  in-distribution. They also dominate the gate's nearest-neighbour density (60% of rows).
- The active sleep LoRA trained on `pg1661` + `pg2147` (`sleep_lora.pt.meta`), both in the
  store; 6 "unseen" cloze items are from these books. Base on those 6 = 4/6 vs 27/90 elsewhere.
- `memory_x10_results.json` has no per-doc base NLL/top-1, no train/stream column in `books`
  (only index/id/title/token_source), and its `protocol` says "40 books" without saying 24 are
  train-split.
- `val` books are the cortex's validation set for checkpoint selection (best.pt on val NLL), so
  they are clean w.r.t. training and the store, but not pristine w.r.t. model selection. That is
  acceptable for paired memory comparisons (same cortex both arms) and for gate false-use; say
  so explicitly.

**Required fix:** every 10× claim must state the store composition (16 stream / 24 train / 0 val)
and exclude train docs from "memory adds knowledge" claims; label LoRA books; for a matched
unseen control either (a) use val books for memory-specific metrics, or (b) rebuild a store that
reserves 4 stream books for eval (then it is a 36-book store, not 40 — a separate artifact).
Store rebuilds must assert `store_ids ∩ val_ids = ∅` and freeze `configs/x10_eval_splits.json`.

---

### F-V3-07 — HIGH — Provenance/staleness gaps; non-script fields in results

**Evidence**

- 1× store/gate mismatch (F-V3-03): gate says bytes 1,135,555; store is 1,135,491; gate mtime
  18:34:51 < store mtime 18:43:36; QA results 18:10.
- `memory_x10_results.json` claims `verified_by: "scale_memory_x10.py --finalize"`, but the
  finalize writer in HEAD (`scale_memory_x10.py:154-176`) emits `protocol, books, raw,
  compressed, gate, cloze_mc, seconds_finalize` only. The saved file additionally has
  `gate_scale_tests`, `scale_findings`, `cloze_mc.gated_mem_books`, `cloze_mc.gated_unseen`,
  `cloze_mc.ungated` (the writer emits only `gated, gated_mem_books, gated_unseen, gated_used,
  ungated`, so a hand merge happened). No script contains `gate_scale_tests`/`scale_findings`
  (`grep -rln` empty). No script writes `x10_gate_results.json`.
- No artifact records: git rev, store sha256, gate sha256, tasks sha256, cortex/LoRA sha256,
  `key_mode`, `sdr_k`, N, seeds, prompt-pool sizes, command line. Gate JSON has no store digest;
  QA results have none.
- 1× gate json `"bytes": 1135555` vs store; reencode results also 1135555 — the mismatch is
  visible if someone compares bytes, but nothing enforces it.

**Required fix:** a single provenance block in every gate/eval/QA result; a verifier test that
the store sha/bytes and gate sha/bytes in the gate artifact match the files on disk (the current
1× artifact must fail this test until regenerated). All numbers must come from committed scripts;
delete or mark `x10_gate_results.json` as ad-hoc/unreproducible.

---

### F-V3-08 — MEDIUM — Metric definitions and denominators

**Evidence**

- `eval_qa_set.evaluate` `overall_acc` mixes 123 positives and 40 negatives
  (`eval_qa_set.py:50-69`): abstention on easy negatives is 24.5% of the headline; report
  conditional metrics and a pre-declared primary.
- `eval_on_cloze` returns `acc`, `acc_mem_books`, `acc_unseen`, `used` without group n; the
  group sizes (60/36), the fact that 36 = 12 books × 3, and the book-level weighting are not in
  the result JSON.
- `doc_ok` title substring (`eval_qa_set.py:36-39`) vs `doc_id`; `kw_ok` tautology for
  entity/author_topic (F-V3-03).
- `used` = candidate-0 `alpha_eff` (HEAD); should be a task-level gate event; plus report
  effective-change rate.
- Per-doc x10 compressed counts are 3,984–4,149 (tie inflation; 160,864 total vs 159,360
  budget), so a pooled metric weights docs ~4% unequally; macro-per-book avoids that.
- `eval_retrieval_qa.py:90-91` has a placeholder `passed` sum overwritten on the next line; no
  effect, but the script is 30 items and hasn't been re-run with `--hybrid` in the saved file.

**Required fix:** declare primary metric (macro per-book accuracy over the pre-registered
split) + secondary (micro, NLL); always emit per-book counts; use doc_id; per-type QA report;
drop tautological keyword checks from headline or rename them.

---

### F-V3-09 — MEDIUM — Gate feature quality details: length confound, tie/grid, prompt provenance

**Evidence**

- Gate scientist's P9: `s1` mean depends on prompt length (2→128 positions: .586→.672→.636);
  calibration and eval pools both use `_sentence_prefixes`, but eval prompts (sentence prefixes
  from `tasks_v1`, 6–32 words) have a different length distribution than calibration. For
  corrected eval, match/stratify prompt-length distributions across pos/neg and report.
- `sdr_k=64` → s1 values are multiples of 1/64 (.015625); `.5607` == "≥36/64=.5625". A
  quantile threshold rounded to 4 decimals hides ties; tie-safe selection and an explicit tie
  rule are required (Gate Scientist/B2, memory engineer's tie finding agree).
- `memory_gate_value` swallows all exceptions and returns 0.0 (`cortex_v2.py:221-228`), which
  silently disables memory on shape/device mismatch; a failed gate should be a flagged status,
  not a 0 that looks like a low-similarity prompt.

**Required fix:** prompt-length-stratified pools with reported distributions; tie-safe threshold
with grid stated; no silent 0.0 gate on unexpected errors.

---

### F-V3-10 — MEDIUM — "Unseen" QA pool is also gone; no 10× QA set exists

**Evidence**

- `qa_set_unseen.json` books `{1661,2465,5122,59892}` are all 10× store docs (ids 12, 6, 14, 15
  in store order). `qa_set.json`'s 20 sentence negatives are from `pg78091` (10× doc 7). So
  neither existing QA set can be pointed at the 10× store without mislabeling.
- `eval_qa_set.py --store <x10>` with `qa_set.json` would index 40 docs and treat 20 negatives
  from an in-store book as negatives; no test prevents this combination.
- The only raw Gutenberg files not in `corpus_v2` are 2 likely non-English books (pg2000,
  pg27035) and 6 shorts (<35KB), so there is no cheap extra English holdout outside the val
  split; the clean pool is the 13 val books.

**Required fix:** corrected QA negatives must come exclusively from the 9 `U_eval` val books (or
newly downloaded, never-trained books); add an assertion that `qa_meta.negative_source_ids ∩
store_ids = ∅` and `positive doc_ids ⊆ store doc_ids`.

---

## 3. Why these numbers are not salvageable: the short version

1. There is no clean "unseen" item in `think_tasks_v1.jsonl` for the 10× store.
2. Base 31/96; 10× gated 34/96; 10× ungated 34/96; 10× LOBO 32/96; 1× gated 35/96. All within
   ±1.5σ of each other; none beats base at p<.05; 10× gated == ungated prediction-for-prediction.
3. Gate .5607 fires on 95/96 eval prompts (because they are in-store) and on 83% of genuinely
   unseen val-book prompts. It is not a gate; it is an always-on switch with a score.
4. Any claim derived by sweeping thresholds on these 96 items (the `x10_margin_*` rows) is an
   in-sample selection with no holdout; one of its artifacts has no producer at all.
5. The 1× comparator "36.5%" was chosen by maximising gated accuracy on these same items
   (`compress_memory.py:289-296`), and its store/gate artifacts are stale relative to the active
   store.

---

## 4. Corrected 10× held-out evaluation protocol (`x10_eval_v2`)

Goal: make a 10× gate memory decision that is (a) causal (memory content for the task's book is
the only thing that changes), (b) leak-free (no task from a book in the store for the "unseen"
arm), and (c) powered (n≥280 per primary arm) within the 3-min GPU cap per job.

### 4.1 Frozen split file — `configs/x10_eval_splits.json`

Must be committed with `sha256` and asserted before every eval run:

```json
{
  "name": "x10_eval_splits_v2",
  "store": {"path": "cortex_v2/episodic_memory_16k_x10_compressed.pt", "sha256": "<record>"},
  "store_docs": 40,
  "store_groups": {
    "stream_clean": ["1023","1257","145","16328","78075","2465","78091","3296",
                     "78047","78053","78032","78025","5122","59892"],
    "lora_trained": ["1661","2147"],
    "train_flag":   ["730","158","345","110","98","1342"]
  },
  "unseen_eval_books": ["36","1259","78103","78120","223","393","10007","23","78118"],
  "gate_cal_neg_books": ["3253","45","61262","708"],
  "excluded_val_from_store": true,
  "seeds": {"cloze": 20261223, "aligned": 20261224, "prompt_pool": 20261225},
  "assertions": [
    "store_docs ids disjoint from unseen_eval_books",
    "gate_cal_neg_books disjoint from unseen_eval_books",
    "store_docs ids disjoint from all 13 corpus_v2 val_ids",
    "unseen_eval_books subset of val_ids",
    "gate_cal_neg_books subset of val_ids",
    "every mem-group task prompt is inside that book's stored token prefix"
  ]
}
```

Splits used by this audit (all verified in `_v3_probe_meta_out.json`): 13 val ids =
`[3253,45,61262,708,36,1259,78103,78120,223,393,10007,23,78118]`; 16 stream ids = the first 16
in `configs/memory_x10_books.json`; 24 train ids listed in F-V3-06. `pg3253` is the current
gate-negative donor (`val.txt[:400000]`), so it is in the calibration-negative pool, not in
eval. The other 12 val books are split 4 calibration / 9 eval (above) by a fixed rule; do not
re-split after looking.

Why val books are acceptable: not in train_ids, not in val training (val is held-out), not in
the store, not in LoRA data. Caveat: best.pt was selected on val BPB (`train_cortex.py:329-332`),
so these books are "clean wrt training/store" but not a pristine external model-quality test;
state that limitation. There is no other in-corpus clean pool (all 16 stream books are in the
store; leftover raw files are 2 non-English + 6 shorts).

**If the builder wants a matched-genre unseen set** (preferred for the gate's false-use question):
build a *second, smaller* store from 36 books = the current 40 minus 4 stream books reserved as
eval (e.g., `2465, 5122, 59892, 3296`, none LoRA), call it `x10s36`, and use those 4 + 9 val as
the unseen arm. That is a Phase 2 store rebuild, not Phase 0; do not silently drop books from
the active 10× artifact. Record it as a separate store with its own gate.

### 4.2 Task construction (`build_eval_x10.py`, deterministic, new seed)

1. **Natural cloze_mc, memory group** (`stream_clean`, 14 books × 20 tasks = **280**):
   - text source = decoded stored token prefix (7,968 tokens) of each book (NOT `[:30000]` of
     the full file); target sentence must lie wholly inside the prefix; assert 100%.
   - sample sentence (6–32 words), mask one content word (same filter as `tasks_v1`), 3
     distractors from a pool matched in length; seed 20261223; per book exactly 20.
   - record `prompt_token_len`, `char_offset`, `target_id`, `book`, `doc_id`.
   - **do not** deliberately block-align: natural offsets matter for the deployment path.
2. **Natural cloze_mc, unseen group** (`unseen_eval_books`, 9 books × 20 = **180**): same
   generator/filters on cleaned val texts; nothing in the store; same prompt-length distribution
   as the memory group (report KS/Dmax or at least min/median/max + histogram).
3. **Positive control — aligned** (6 `stream_clean` books × 8 = **48**, seed 20261224): take
   block-aligned prefixes of the stored token stream (start token index ≡ 0 mod 256, length
   ≤256), prompt = decoded tokens[block_start:block_start+L], continuation = stored next token;
   candidates = gold token + 3 distractors sampled from same book, near-equal frequency. This
   is the task the exact/nearest memory key can answer if the readout works. (If the eval path
   uses no exact override, make a second variant with exact override enabled and report both.)
4. **LoRA-flag group** (`1661,2147`, 2 × 20 = 40) and **train-flag group** (6 × 10 = 60):
   generated the same way, **reported separately, never pooled into the clean arms** and never
   used for "memory adds knowledge" claims.
5. QA set (`build_qa_set.py` generalized): 10× set over **all 40 docs**; positives ≥6/doc
   (entity/cloze/title) + author metadata where labels verified; negatives ≥60 from the 9
   `unseen_eval_books` only + absent-term vocab from those books; split **by book** (24 dev / 16
   test books, no book in both); index text = cleaned raw full text for all 40 docs (or, if too
   heavy, the stored 30k prefix for all 40 — state which and be consistent). Measure build
   time/RAM; cap 120s / 2 GB. Do not tune `min_coverage`/`min_score` on test.
6. Never reuse `think_tasks_v1.jsonl` items for the corrected evaluation; keep its 96 items only
   as "legacy, contaminated" for historical comparison (reported with the caveat).

### 4.3 Metrics and statistics (pre-register in the tasks JSON)

- **Primary metric:** macro (unweighted) per-book accuracy on the pre-registered group, with
  per-book counts printed; secondary: micro, and mean candidate log-prob margin. For unseen
  arm, also mean token NLL/log-prob (lower variance, useful for non-inferiority).
- **Modes (same task file, same cortex/LoRA, same code path):**
  `base` (alpha=0, no memory), `ungated` (alpha=0.2 always), `gated` (chosen threshold),
  `lobo` (gated with the task book's rows removed — causal control), and `1x_gated` (1× store
  + its own gate artifact on the same tasks). Report gate-fire rate, effective-change rate
  (argmax ≠ base), and `used` per task.
- **Uncertainty:** Wilson interval per proportion; **book-cluster bootstrap** (10k resamples of
  books, fixed seed) for macro differences; exact two-sided McNemar for paired task flips;
  Fisher exact only for book-level 2×2. n and k reported for every number.
- **Decision rules:** a primary comparison is a pre-registered single test; everything else is
  exploratory (label it). No "same accuracy" language without a declared equivalence margin
  (with n≈280, an equivalence claim at ±5pp is **not** certifiable: paired MDE with φ=.2 is
  ~7.5pp; use descriptive "CI lower bound > −X" wording).
- **No selection on eval:** store compression fraction, gate feature, threshold, and prompt
  pool are chosen on calib/dev only; the eval split is scored once per candidate; any re-run
  after a change is a new pre-registered comparison or it is exploratory.
- **Compute budget:** the 96-task × 5-mode probe took 88s on the 3050 with no prompt cache.
  With 280+180+48 tasks, run **one mode per GPU job** (each <3 min) or implement prompt-state
  caching in the evaluator (forward prompt once, reuse for the 4 candidates; ~4× cheaper).
  Expected: base ~50–70s, gated ~60–90s per mode at n≈500; separate jobs fit the cap.

### 4.4 Gate calibration protocol (Phase 1, required before any threshold ships)

- **Prompts:** positive = ≥20 sentence prefixes per store doc from the stored-prefix text
  (40×20=800), stratified 50/50 calib/holdout **per doc** (10 holdout prompts/doc); negative =
  ≥60 sentence prefixes per gate-calibration book from ≥4 `gate_cal_neg_books` (4×60=240),
  stratified 50/50 per book (30 holdout/book). Prompt-length distributions matched/reported;
  no prompt may appear in both calib and holdout (normalized-text hash).
- **Threshold rule:** neg-quantile at explicit `val_false_use_budget` b (≤0.25) on calib; tie-safe
  (define `>=` vs `>` and record the discrete grid); **no retuning** on holdout. Report calib and
  holdout separately.
- **Features:** primary `margin38 = top1 − mean(top3..8)`; secondary `zmean`; `s1` is deprecated
  at 10× (fails F-V3-02 table). Artifact schema v2 must include feature name/formula, b, threshold,
  calibration/holdout seeds, pool sizes, `key_mode`, `sdr_k`, N, store sha256, gate-file sha,
  cortex/LoRA sha, code git rev, per-book TPR/FPR tables, and a declared primary operating point.

### 4.5 Acceptance numbers the builder must hit

**A. Gate (10× store, N=160,864; margin38, b=0.25; label all of these in `BUILD.md`)**

| Criterion | Requirement | Measured today (my probe) | Pass? |
|---|---|---:|---|
| Holdout FPR (point) | ≤ 0.28 | **0.833** (s1 @ .5607), 0.25 (m38 @ .0703, in-sample pool) | s1 **FAIL** |
| Holdout FPR Wilson upper | ≤ 0.38 | 0.884 (s1) | FAIL |
| Holdout macro TPR | ≥ 0.65 (Wilson lower ≥ 0.55) | .716 [.664,.762] m38; .947 s1 | m38 pass on TPR |
| Per-store-book holdout pass floor | ≥ 0.10 (≥1 of 10 holdout prompts each) | m38 min .25 (8-prompt pool); s1 min .625 | m38 likely pass; verify on holdout |
| Per-val-book FPR max (9 eval books) | ≤ 0.45 | s1 1.0; m38 max .417 | s1 FAIL; m38 pass |
| AUC on holdout prompts | ≥ 0.72 | s1 .644; m38 .776 | s1 FAIL; m38 pass |
| Artifact provenance | sha matches store/files; schema v2 | absent | FAIL until built |

Note the measured m38 numbers above used all-40 positives of 8 prompts/doc (not the full
holdout design); the holdout run is expected to land TPR .60–.75, FPR .22–.28, per-book min
≥.15, val-book max FPR ≤.45. If the builder cannot hit TPR≥.65 & FPR≤.28 with margin38, ship
**no gate change** (keep the legacy gate, document the warning); s1 cannot meet it at any
threshold (at b=.25 TPR=.344; at TPR=.666 FPR=.40).

**B. Cloze (corrected tasks; macro per-book; paired vs base)**

| Arm | n tasks | Requirement |
|---|---:|---|
| Aligned positive control | 48 (6 books) | gated macro ≥ **0.80** and ≥ base+0.40; gate fire ≥0.95. Base expected ~0.25–0.33. **Fail ⇒ memory-readout/benefit claims vetoed** |
| Clean stream memory (`stream_clean`) | 280 (14×20) | gated−base macro ≥ **+8.0pp** (primary; paired McNemar p<.05; book-bootstrap lower CI >0); own-book specificity: lobo−base within ±3pp point and gated−lobo ≥ +5pp point (report CI; specificity is a guard, not a separately powered test); ungated reported |
| Unseen val (`unseen_eval_books`) | 180 (9×20) | gate fire ≤ **0.30** overall and ≤0.50 per book; gated macro ≥ base − 3pp (point); 95% CI lower > −12pp; gated ≥ ungated −1pp |
| Original 4 store books (shared with 1× store) | 80 (4×20) | 10× gated ≥ 1× gated − 2pp (no regression vs 1× on same tasks); base reported |
| LoRA-flag / train-flag | 40 / 60 | report only; never pooled; expected to show larger base (contamination warning) |

Current evidence against these: gated−base = +3.1pp (p=.25), gated−LOBO = +2.1pp (2 items),
clean original-4 effect 0/60, unseen contaminated. **Today the builder fails B and cannot
pass A with s1.**

**C. QA (10×) and 1× regression**

| Item | Requirement |
|---|---|
| 10× QA positives | pos_doc_top1 macro ≥ **0.85**, pos_pass macro ≥ 0.80, per-type floor ≥0.70 |
| 10× QA negatives (from 9 U_eval books only) | neg_abstain ≥ **0.90** |
| 10× QA split | by book, 24 dev/16 test; report test only; no tuning on test |
| 1× QA regression | exact **163/163** lexical, **164/164** unseen, **30/30** retrieval_qa_eval; hybrid reported alongside; if any change → rerun with provenance and document |
| Artifact | results embedded with store/gate/tasks sha, seeds, status; stale-artifact detector passes |
| Index coverage | full cleaned text for all 40 docs (or explicit stored-prefix-only mode); per-doc text lengths recorded |

**D. Phase-0 (0c) minimum acceptance — before any Phase-1 gate work is scored**

1. `configs/x10_eval_splits.json` exists, sha-pinned, assertions pass; val/store disjointness
   asserted in code (the builder's store/cache fixes must not have introduced val books).
2. `build_eval_x10.py` produces the task file with counts `280 / 180 / 48 / 40 / 60` and
   `in_prefix=280/280` for the memory arm, seed-pinned, task sha recorded.
3. Eval harness reads one shared task file, prints per-book tables and per-task gate/used/
   changed; base/ungated/gated/LOBO all available; no hardcoded 1× default for the 10× path.
4. Provenance detector: fails on the current stale 1× gate (bytes mismatch) and passes after
   regeneration; all new result JSONs carry the provenance block.
5. `build_qa_set` generalized (no `assert 4`, no crash on train docs, AUTHORS extension path,
   negatives from val split); QuoteIndex full-text coverage for 40 docs or explicit prefix mode.
6. `BUILD.md` must explicitly retract/label the old 10× claims and the x10 margin/budget claims;
   no "gated cloze 35.4% vs 36.5%" or "same cloze with used 58" as evidence.

Phase 1 gate acceptance = A + B (+ C for QA). Any gate threshold without A's provenance and
holdout numbers is provisional only.

---

## 5. Test plan and exact commands (what I will run against `BUILD.md`)

`E*` = eval-honesty tests; script names are the expected builder-committed entry points or my
probes where they already apply.

| ID | Command (from repo root) | Expected / pass condition |
|---|---|---|
| E01 splits | `python3.13 -c "import json; d=json.load(open('configs/x10_eval_splits.json')); print(d)"` | file exists, hashes, all assertions listed; store_ids∩val_ids=∅; unseen∩store=∅ |
| E02 meta leaks | `python3.13 council/runs/2026-12-22_root_x10/_v3_probe_meta.py` | `x10 in_val = []`, `in_stream=16`, `in_train=24`; `think_cloze in_x10_store=96/96` (legacy only); new task file: 0/96 legacy items referenced |
| E03 task build | `python3.13 build_eval_x10.py --out eval_x10_tasks.jsonl --splits configs/x10_eval_splits.json` | prints `mem=280 unseen=180 aligned=48 lora=40 train=60`; `in_prefix=280/280`; sha written |
| E04 task leak assert | built-in `--assert-splits` or my check: encode prompt book ids; any task whose book ∈ store in the unseen arm → exit 1 | 0 violations; every unseen prompt book *not* a store doc |
| E05 aligned control | `python3.13 eval_x10.py --tasks eval_x10_tasks.jsonl --split aligned --modes base,gated --out ...` | gated macro ≥ .80 and ≥ base+.40; gate fire ≥ .95; else veto B |
| E06 clean mem | `python3.13 eval_x10.py --tasks ... --split stream_clean --modes base,ungated,gated,lobo --out ...` | primary: gated−base ≥ +8pp, p<.05, CI lower >0; specificity: lobo−base ∈ [−3,+3]pp point, gated−lobo ≥ +5pp point (CI reported) |
| E07 unseen | `python3.13 eval_x10.py --tasks ... --split unseen --modes base,ungated,gated --out ...` | gate fire ≤ .30 (per book ≤ .50); gated ≥ base−3pp; CI lower > −12pp; per-book table |
| E08 LOBO | `python3.13 council/runs/2026-12-22_root_x10/_v3_probe_lobo.py` (legacy check) | today: full 34, lobo 32, base 31 — documents why old set fails; on new tasks E06 applies |
| E09 gate probe | `python3.13 eval_x10_gate.py --store cortex_v2/episodic_memory_16k_x10_compressed.pt --out gate_v2.json` (or my `_v3_probe_gate.py` style) | m38 holdout FPR ≤.28, TPR ≥.65, per-book floor ≥.10, val-book FPR max ≤.45; s1 @.5607 reported as FAIL |
| E10 provenance | `python3.13 -c "import json,hashlib; g=json.load(open('cortex_v2/memory_gate_16k_x10_compressed.json')); print(g.get('store_sha256'), g.get('schema'))"`; plus a require_artifacts test | gate json has sha/bytes matching the store and key_mode/sdr_k/feature/seeds; stale 1× gate fails check |
| E11 QA 1× regression | `python3.13 eval_qa_set.py --out /tmp/x.json` (to scratch) and `python3.13 retrieval_qa_eval.py --out ...` | lexical 163/163; unseen 164/164; retrieval_qa_eval 30/30; results embed provenance |
| E12 QA 10× build | `python3.13 build_qa_set.py --store cortex_v2/episodic_memory_16k_x10_compressed.pt --out eval_x10_qa.json --neg-books 36,1259,78103,78120,223,393,10007,23,78118` (CLI name to be finalized) | all 40 docs covered with full text (or explicit prefix mode); negatives 0 from store ids; ≥1 per-type per-doc positives |
| E13 QA 10× eval | `python3.13 eval_qa_set.py --qa-set eval_x10_qa.json --store cortex_v2/episodic_memory_16k_x10_compressed.pt --out ...` | pos_doc_top1 ≥.85, pos_pass ≥.80, neg_abstain ≥.90; per-book/per-type tables; test split only |
| E14 metric honesty | inspect result JSONs: every comparative number has `{k,n}`, CI, paired p; micro AND macro; per-book table; primary metric declared; `used` + `changed` per task | no bare rounded point estimate; no "same" without equivalence statement |
| E15 compute | wall time of each eval job | <180s GPU per job; report timing/memory (4 GB cap) |
| E16 source hygiene | `grep -n "\[:4\]\|len(indexed) == 4\|DEFAULT_STORE" compress_memory.py build_qa_set.py eval_qa_set.py eval_retrieval_qa.py retrieval_qa.py scale_memory_x10.py` | no `[:4]` book pools for 10×; no assert 4; eval scripts require explicit store for non-1×; `x10_gate_results.json` removed or marked ad-hoc |

Probe commands and outputs are already present; my probes will be re-run after `BUILD.md` to
verify the builder's claims (not the builder's self-report).

---

## 6. Vetoes (adversarial, V3)

**V3-V1 (BLOCKER, eval claims).** Veto any claim — in `BUILD.md`, commit message, or council
summary — that 10× memory improves, preserves, or "equals" 1× cloze/QA quality on the basis of
`think_tasks_v1.jsonl`'s 96 cloze items or the existing QA sets. All 96 items are from books in
the 10× store, 36/36 "unseen" are in-store, 6 are from LoRA training books, 0 are block-aligned,
10× gated == ungated, base 31/96 vs gated 34/96 (p=.25), LOBO 32/96, original-4 books 0/60.
*Lifts when:* E03/E05/E06/E07 pass on the corrected split, or the claim is explicitly reframed
as "no measurable effect; harness rebuilt; not evaluated".

**V3-V2 (BLOCKER, gate).** Veto shipping `0.5607` (or any s1-derived threshold) as the 10×
gate, and veto any gate acceptance based on TPR85-on-positives, a 4/40-book positive pool, a
single-book (`val.txt[:400k]`) negative pool, or thresholds tuned on the 96-task cloze set.
Evidence: store TPR .947, val FPR .833 [.767,.884], per-val-book FPR .583–1.0; 1×→10×
threshold transfer gives FPR .84; s1 TPR at budget .25 is .344; `x10_gate_results.json` has no
producer. *Lifts when:* E09/E10 pass on a committed gate-calibration script using all 40 docs
and ≥4 disjoint val books with calib/holdout and schema v2; and B (cloze) is reported.

**V3-V3 (BLOCKER, QA).** Veto citing `qa_set_results.json`, `qa_set_holdout_results.json`,
`qa_set_unseen_results.json` or `retrieval_qa_eval.json` as current evidence for the 10× store
or as a regression guarantee beyond gross breakage: they predate the 1× store rewrite
(18:10 vs 18:43), carry no store/sha provenance, are 100%-saturated (163/163 Wilson lower .977;
30/30 lower .887), hybrid == lexical in outcomes, and their sets contain books now in the 10×
store. *Lifts when:* regenerated with provenance; 1× numbers still exact; and the 10× QA set
(E12/E13) exists with negatives from the val pool and full-text coverage.

**V3-V4 (BLOCKER, statistical claims).** Veto "same cloze with 58 used memory", "1× 36.5% ≈
10× 35.4%", and any "no change"/"no regression" claim without a pre-registered equivalence margin
and adequate n (n=96 paired MDE = 12.8pp); veto quoting a rounded accuracy without `(k,n)`, CI,
per-book table, and paired test; veto mixing micro and macro denominators across comparisons or
reporting "unseen" comparisons that pool 4 books vs 12 books. *Lifts when:* E14 passes and all
claims use the §4.3 rules.

**V3-V5 (BLOCKER, provenance).** Veto accepting any eval/gate/QA number whose artifact does not
record and match store sha256/bytes, gate sha256, tasks sha256, cortex+LoRA sha256, `key_mode`,
`sdr_k`, N, seeds, primary metric/feature, and git rev; veto citing `memory_x10_results.json`
`gate_scale_tests`/`scale_findings` or `x10_gate_results.json` as reproducible evidence. The
current 1× gate/store bytes mismatch is a concrete failure of this test. *Lifts when:* E10
passes and stale artifacts are regenerated or marked.

**V3-V6 (HIGH, eval path).** Veto a Phase-0c sign-off that leaves the scored readout (`exact_thresh=2.0`,
no exact override, `used=rows[0]`, no base/LOBO output) different from the deployed
`generate_text`/`ask` path, or that claims exact-channel benefit from ad-hoc probes
("x10_dual_exact16") without the aligned positive control. *Lifts when:* single `gate_use()` +
one exact policy + E05/E06 outputs from that path.

**V3-V7 (MEDIUM, store composition).** Veto any "10× memory root" quality claim that does not
state that 24/40 store books are corpus train-split books and 2 stream books were used for the
sleep LoRA; veto putting val-split books into a future store (assert disjointness). This veto
does not block Phase 0 itself, but blocks any "10× store improves knowledge" framing.

A veto is lifted only by the specific evidence above, verified by an independent tool run (not
by builder self-report); "partially fixed" does not lift.

---

## 7. Open questions / assumptions to verify in the BUILD review

1. Confirm `best.pt` was selected on `v2_16k/val.bin` (yes per `train_cortex.py:329-332`); the
   val-split eval books are therefore model-selection-seen. Accept for paired memory/gate
   comparisons; do not present them as a pristine external generalization test.
2. Confirm `sleep_lora.pt` was trained on the first 6,000 tokens of `pg1661`/`pg2147` (meta says
   book_a/book_b + steps=40; the saved `sleep_cortex_results.json` protocol says tag "8k" — the
   16k adapter's meta says tag 16k, so there may be two runs; verify which data the 16k adapter
   saw before deciding whether to exclude both books or only flag them).
3. Timing of a 40-doc full-text `QuoteIndex` with the corrected text loader (32M chars,
   ~300k snippets) — measure; if >120s or >2 GB, define QA in stored-prefix mode and say so.
4. Whether `eval_x10.py` can share prompt hidden states across candidates to keep 460+ tasks
   under 3 min; if not, run one mode per job and record wall time.
5. 4 GB VRAM: my probes loaded 160k×512 fp16 keys + cortex comfortably; gate probe peak not
   measured in this audit — the builder's own memory engineer should report peak.
6. If the builder wants a matched-genre unseen set, choose the 36-book reserve-store path (§4.1)
   and treat it as a separate artifact; do not mutate the active 40-book store.
7. Any new gate feature must be evaluated on my all-13-val-book prompt pool (not only the
   Lincoln `val.txt[:400k]` slice); the two pools differ by ~9% in threshold/TPR at b=.25.

---

## Appendix A — probe artifacts (all in this run dir)

| File | Contents |
|---|---|
| `_v3_probe_meta_out.json` | split overlap, think task composition by book, QA sets/meta/results/hashes, store metadata/hashes, gate JSONs |
| `_v3_probe_cloze_out.json` | per-task results for base/10×-gated/10×-ungated/1×-gated/1×-ungated, gates, used, candidate scores |
| `_v3_probe_gate_out.json` | per-feature AUC/medians, thresholds at budgets, per-book store/val means, per-book pass boundaries |
| `_v3_probe_transfer_out.json` | raw per-prompt s1/m38 for 1× vs 10× stores, cross-applied thresholds, per-feature summary |
| `_v3_probe_lobo_out.json` | full/LOBO/base per-task rows and flip counts |
| `_v3_stats_out.json` | Wilson CIs, exact tests, MDE table, micro/macro, per-book counts, geometry |
| `_v3_qa_current.json` | re-run of `eval_qa_set.py` lexical on the current 1× store (163/163) |

Key command outputs (verbatim excerpts):

```
geometry: found 79/96 in stored prefix | approx block-aligned 0
[base] 31/96 = 0.3229 | used 0
[x10_gated_0.5607] N=160864 thr=0.5607  34/96 = 0.3542 | used 95 | gate min/med/max 0.533/0.639/0.748
[x10_ungated]      N=160864 thr=None    34/96 = 0.3542 | used 96
[x1_gated_0.5208]  N=15936  thr=0.5208  35/96 = 0.3646 | used 73 | gate min/med/max 0.471/0.569/0.680
full 34/96 mem_books 18/60 used 95 | lobo 32/96 mem_books 18/60 used 80 | base 31/96 mem_books 18/60
full vs base: up 3 down 0 | lobo vs base: up 1 down 0 | full vs lobo: up 2 down 0
s1 @0.5607: store TPR .947 [.917,.967]  val FPR .833 [.767,.884]  val-book FPR .583–1.0
margin38 @.0703 (b=.25): store TPR .716 [.664,.762] book min .25  val-book FPR max .417
transfer s1: AUC x1 .759 -> x10 .624; x1-cal b=.25 thr .5605 -> x10 TPR .906 FPR .840
x10 store split: in_train=24, in_stream=16, in_val=0
think cloze: n=96; cross-tab (memory_book, in_x10_store): {(True,True):60,(False,True):36}
```

End of V3 Round-1 audit.
