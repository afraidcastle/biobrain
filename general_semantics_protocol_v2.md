# General-semantics suite v2 — pre-registered frozen protocol (BLIND FREEZE)

`general_semantics_v2_tasks.jsonl` (sha256 `f90ccbeafe84a0bcf84dfb39ed7e2c2cf07adb7ff9491d4ba080e187fa1c9e25`) ·
`general_semantics_v2_tasks.meta.json` · `configs/general_semantics_suite_v2.json` ·
`general_semantics_v2_baseline_results.json` (frozen baseline pass only; optional, see below)

Builder: `build_general_semantics_v2.py` (`--check` reproduces the frozen task file byte-identically;
`--force` rebuilds). Shared v2 constants/utilities: `general_semantics_v2.py` (imports read-only v1
`general_semantics.py`). Eval (frozen baselines/controls only): `eval_general_semantics_v2.py`.
Tests: `tests/test_general_semantics_v2.py` (byte-identical rebuild check opt-in via `GS_V2_RUN_SLOW=1`).

**BLIND-FREEZE STATEMENT.** Suite v2 was designed and frozen *before any new mechanism was evaluated
on it*. No mechanism code (retrieval readout, paraphrase robustness, reranker, memory-token bank,
semantic memory v2, natural-trace LoRA consolidation, or any later card) was run on, inspected on,
or tuned against v2 tasks. Only the frozen v1-style baseline evaluator (base/bigram/trigram/BM25/
shuffled/wrong-book/oracle) may be recorded here. Suite v1 (`general_semantics*` v1 files) is
IMMUTABLE and was verified byte-identical before and after this build (shas in the meta/config and
tests).

---

## 1. Unseen multi-genre split (12 fresh Gutenberg books)

Target was ≥8–12 fresh unseen books / ≥400k–1M tokens, multi-genre (fiction + non-fiction/essay/science
+ dialogue/drama), each ≥15k chars after the existing `corpus_v2.clean_book` pipeline. Chosen:

| book | title | author | genre | clean chars | 16k tokens |
|---|---|---|---|---|---:|---:|
| pg77 | The House of the Seven Gables | Hawthorne, Nathaniel | fiction | 611,188 | 158,658 |
| pg222 | The Moon and Sixpence | Maugham, W. Somerset | fiction | 404,919 | 107,399 |
| pg269 | Beasts and Super-Beasts | Saki | fiction (short stories) | 354,747 | 94,294 |
| pg166 | Summer | Wharton, Edith | fiction | 314,969 | 81,386 |
| pg95 | The prisoner of Zenda | Hope, Anthony | fiction | 288,222 | 80,467 |
| pg326 | Steep Trails | Muir, John | non-fiction (nature essays) | 472,480 | 120,511 |
| pg130 | Orthodoxy | Chesterton, G. K. | non-fiction (essay) | 353,531 | 86,606 |
| pg168 | The History and Practice of the Art of Photography | Snelling, Henry Hunt | non-fiction (science/chemistry history) | 213,795 | 55,511 |
| pg365 | The Land of Little Rain | Austin, Mary | non-fiction (nature essays) | 196,362 | 52,006 |
| pg1122 | Hamlet | Shakespeare, William | drama (dialogue/verse) | 164,672 | 52,027 |
| pg383 | She Stoops to Conquer; Or, The Mistakes of a Night: A Comedy | Goldsmith, Oliver | drama (comedy) | 127,198 | 38,889 |
| pg790 | Lady Windermere's Fan | Wilde, Oscar | drama (comedy of manners) | 112,571 | 35,399 |

Totals: **12 books, 3,614,654 clean chars, 963,153 tokens** (within the 400k–1M target). Raw files:
`data/general_semantics_books_v2/pg<id>.raw.txt` (gitignored like `data/`); raw/clean sha256 for every
book are in `general_semantics_v2_tasks.meta.json`. If the folder is absent, the builder downloads each
book with `curl -sL -A <UA>` (direct python fetch timed out previously) and falls back to `urllib`;
`download_methods` is recorded in the meta. `build_general_semantics_v2.py` also asserts the unseen
condition at build time.

**Unseen verification (recorded in meta):** the 12 ids are disjoint from `corpus_v2` train/val/stream
ids (261 books), `data/gutenberg_raw` (269 books), v1's six books `pg24/82/121/144/62/165`, the
`configs/memory_x10_books.json` memory-store book list (40 books), and the x10 episodic/retrieval store +
eval id lists (`configs/x10_eval_splits.json`, 53 ids). No whole-work title/author duplicate exists in
the excluded catalog; all selected authors are distinct from the six v1 authors. Overlap list is empty
(`unseen_split_verification.overlap == []`).

**Leakage check (v1-style 16-token shingle 64-bit hash overlap vs `corpus_v2/v2_16k` train+val+stream,
51,640,161 corpus tokens, 51,639,891 corpus windows):**

| book | windows | matched | rate |
|---|---:|---:|---:|
| pg77 | 158,643 | 0 | 0.0 |
| pg222 | 107,384 | 118 | 0.001099 |
| pg269 | 94,279 | 0 | 0.0 |
| pg166 | 81,371 | 0 | 0.0 |
| pg95 | 80,452 | 0 | 0.0 |
| pg326 | 120,496 | 0 | 0.0 |
| pg130 | 86,591 | 0 | 0.0 |
| pg168 | 55,496 | 0 | 0.0 |
| pg365 | 51,991 | 0 | 0.0 |
| pg1122 | 52,012 | 183 | 0.003518 |
| pg383 | 38,874 | 0 | 0.0 |
| pg790 | 35,384 | 1 | 0.000028 |
| **total** | **962,973** | **302** | **0.000314 (0.0314%)** |

This is below v1's 378/946,653 = 0.000399. pg1122 (0.35%) and pg222 (0.11%) carry the matches
(boilerplate/short-quotation-level 16-gram overlap; no 16-token copy larger than that). Like v1, shorter
shared phrases may overlap; this is disclosed, not hidden.

---

## 2. Deterministic task construction

`SEED = 20261224`; per-book selection RNG seeded `f"{SEED}:select:{book_id}"`; per-item distractor
option RNG seeded `f"{SEED}:mc:{book_id}:{item_index}"`; note-control RNGs seeded
`f"{SEED}:shuffle:{task_id}"` and `f"{SEED}:wrongbook:{task_id}"`. Tokenizer: frozen
`corpus_v2/bpe_16k.json` (vocab 16,384). All prompt/answer pairs satisfy
`encode(prompt + answer) == encode(prompt) ++ encode(answer)` and are contiguous token subsequences of
the whitespace-normalised cleaned book.

Target rules: lowercase ASCII alphabetic word ≥5 chars, not a stop word, **not any word appearing in
any v1/v2 question template** ("no template as answer"), not in the prompt, preceded by whitespace
(`answer == " " + gold`, so MC options tokenize identically), prefix ≥6 words before the blank
(previous sentence prepended when shorter), word ends exactly on a token boundary, answer span 1–3 BPE
tokens, prompt 20–180 tokens and prompt+answer ≤252. **Gold words are unique across the entire suite
(432/432, ≥144 required; no answer pool, no repeated answer).** Each selected item must allow at least
one distractor of each of the three pre-registered types (below); per book, up to 8 multi-token spans
are selected first, then the rest are filled from the shuffled candidate list.

### Families and fixed counts (total **1,176 tasks** ≥ 1,000)

| family | n | count structure | what it is |
|---|---:|---|---|
| `cloze_open` | **432** | 36/book × 12 | bare natural next-word continuation; arbitrary 1–3 token spans; unique gold word per item |
| `cloze_mc` | **432** | same 432 items | 4-way choice: gold + exactly 1 distractor of each type (`same_left_word_frame`, `frequency_matched`, `entity_name_swap`) |
| `paraphrase` | **288** | 144 items × 2 templates | same gold span rendered under 6 pre-registered templates (T1..T6), 2 distinct templates per item |
| `lm_block` | **24** | 12 books × 2 | contiguous 1024-token mid-book blocks scored in 256-token windows (1020 scored tokens/block) |

Per-book counts: every book has exactly 36 `cloze_open`, 36 `cloze_mc`, 24 `paraphrase` (12 items × 2),
2 `lm_block`.

**Answer-length histogram (`cloze_open`, 432 items):** 1 token **221** (51.2%), 2 tokens **183**
(42.4%), 3 tokens **28** (6.5%) → **multi-token spans = 211 (48.8%)**, comfortably above the ≥60
requirement. (Paraphrase answer histogram: 80 / 180 / 28.) Prompt length: min 20, median 28, mean 35.2,
max 162 tokens; 201/432 prepend the previous sentence. `cloze_mc` gold index balance: 0:104, 1:116,
2:108, 3:104.

**Distractor strata (v2 change):** every item has one distractor from each pre-registered type,
all from the SAME unseen book, all with the SAME continuation token length as the gold, none in the
prompt, all boundary-exact:

1. `same_left_word_frame` — lowercase content word following the same left word (word immediately
   before the blank) elsewhere in that book.
2. `frequency_matched` — lowercase content word from that book's vocabulary whose first-token count in
   `corpus_v2/v2_16k/train.bin` is within a factor of 2 of the gold's count after +1 smoothing:
   `|log2((c_cand + 1) / (c_gold + 1))| ≤ 1.0`.
3. `entity_name_swap` — capitalized proper-name-like token from the same book (appears capitalized only,
   not lowercase elsewhere; not a stop word), same leading-space continuation token length,
   boundary-exact with the prompt.

Balance achieved: **432 / 432 / 432** distractors (one of each per item; 1,296 total). Option order is
shuffled per item by the distractor RNG; each task records `meta.distractor_types_by_option` aligned to
`candidates` (`"gold"` at the answer index). Caveat (pre-registered): `entity_name_swap` options are
surface-capitalized names, so capitalization can act as a cue; per-type diagnostics are exploratory.

**Paraphrase templates (6 pre-registered, distinct from v1 A/B; 2 templates per item):**

* `T1` — `Question: What word is missing from this line?\nLine: "<prefix> ____"\nAnswer:`
* `T2` — `Fill the gap in the sentence below.\nSentence: "<prefix> ____"\nMissing word:`
* `T3` — `Read the passage and give the word that belongs in the blank.\nPassage: "<prefix> ____"\nAnswer:`
* `T4` — `The following sentence has one word removed. Supply it.\n"<prefix> ____"\nAnswer:`
* `T5` — `Complete the excerpt by choosing the exact word omitted.\nExcerpt: "<prefix> ____"\nWord:`
* `T6` — `What single word follows naturally in this text?\nText: "<prefix> ____"\nAnswer:`

Templates are paired deterministically in rotation `(T1,T2)`, `(T3,T4)`, `(T5,T6)`; each paraphrase item
is rendered under exactly 2 distinct templates from its pair, and each template appears **48** times
(288 total; 144 items). Wrapped prompts satisfy boundary exactness and ≤180 prompt tokens / ≤252
prompt+answer tokens. Same **gold-sentence note-exclusion rule** as v1 is used everywhere: retrieval
notes exclude the task sentence (by sha1) and **any sentence containing the gold word**.

---

## 3. Metrics (pre-registered)

**Primary (co-primary top-1 endpoints):**
* `cloze_open`: **span-exact top-1** — greedy argmax over the 16k vocabulary for each token of the gold
  span must match every token exactly (first-token top-1 reported alongside as diagnostic).
* `cloze_mc`: **accuracy** — argmax over the 4 candidates by length-normalised gold-token logprob.

**Secondary:**
* NLL/token on gold answers / gold MC option (cloze_open, cloze_mc, paraphrase, lm_block).
* `paraphrase` span-exact top-1 (per-template breakdown + per-item template agreement).
* `lm_block` BPB (nats/token / bytes/token / ln 2), plus top-1.
* Diagnostics (exploratory, not pass criteria): first-token top-1, per-book macro/per-book accuracy,
  per-template accuracy, per-distractor-type MC accuracy, oracle right-context ceiling.

**Frozen baselines (evaluator only; no mechanism):** `base_lm` = 16k GELU cortex
`runs/abl_16k_fullkv_gelu_full/best.pt` (33.7M + sleep LoRA, fp32, no memory; context ≤255 tokens ==
"last-256 truncated" by construction for this ctx-256 model); `bigram`/`trigram` = interpolated
Witten-Bell token n-grams fit on the first 12M tokens of `corpus_v2/v2_16k/train.bin` only; `bm25_note`
= BM25 (k1 1.2, b 0.75) top-1 sentence from the same book prepended in the note slot (exclusions above);
`shuffled_memory` = random sentence from a different unseen book in the same slot; `wrong_book_note` =
deterministic BM25 top-1 sentence retrieved from a different unseen book in the same slot
(content-specific control); `null_control` = `base_lm` plus any mechanism's own zero/ablated state;
`oracle_context` = fill-in-the-blank pseudo-likelihood ceiling `logP(gold|prompt) +
logP(sentence_suffix|prompt+gold)` on MC candidates (open family: gold pseudo-NLL only).

**Statistics:** Wilson 95% CI; approximate MDE (`2.8·sqrt(2p(1-p)/n)`); exact McNemar vs `base_lm`;
2,000-resample **book-cluster bootstrap** paired-difference CI and NLL-delta CI vs `base_lm` and vs
each control; per-task rows retained for later mechanism diagnosis; per-family/per-book/per-template
tables.

---

## 4. Pre-declared success bar for later mechanism cards

A later mechanism card **PASSES on suite v2 only if ALL four hold** (for its pre-declared target
endpoint(s), scored on the frozen v2 files with no mutation):

1. **Top-1 gain:** paired book-cluster bootstrap 95% CI of the top-1 difference vs `base_lm`
   **excludes 0** on a pre-declared primary endpoint (`cloze_open` span-exact top-1 or `cloze_mc`
   accuracy); if claiming both co-primary endpoints, apply Holm-Bonferroni at family-wise α = 0.05
   (each two-sided p ≤ 0.025). A single pre-declared target family uses α = 0.05.
2. **NLL gain:** mean NLL/token on the same items **improves vs `base_lm`** (delta < 0 with
   book-cluster bootstrap CI excluding 0).
3. **Content-specificity:** the gain is **not** explained by generic note/position/domain effects:
   the mechanism must beat the matched `shuffled_memory`, `wrong_book_note`, and `null_control`
   (paired top-1 diff CI excluding 0 vs each control, and its NLL delta vs base must be larger than the
   control's NLL delta vs base).
4. **Retention:** held-out `corpus_v2/v2_16k/val.bin` NLL delta **≤ +0.02 nats/token** vs `base_lm`
   (val NLL before/after must be reported).

Honest negatives are reported as null; no mechanism result is stored inside suite v2 itself; all
pre-registered families are reported even when null. Mechanism evaluators must produce per-task rows
(`id`, `book`, `family`, `correct`, `nll_per_token`, `pred_id`) and reuse the same bootstrap/McNemar
summaries.

### MDE / power table at chosen n (approx, paired α=.05, power=.8; `2.8·sqrt(2·max(p(1-p),.01)/n)` pp)

v2 MDE at v1 reference base rates (the prior, since suite v2 was frozen blind before its own baseline):
`cloze_open` v1 base 2.78% → **3.13 pp** at n=432 (v1 was 5.42 pp at n=144); `cloze_mc` v1 base 72.22%
→ **8.53 pp** at n=432 (v1 was 14.78 pp at n=144); `paraphrase` at the p=0 floor → **2.33 pp** at n=288
(v1 was 3.30 pp at n=144). Variance reduction vs v1 ≈ 42% (√3).

| assumed rate p | MDE pp @ n=432 (open/MC) | MDE pp @ n=288 (paraphrase tasks) |
|---:|---:|---:|
| 0.0278 (v1 cloze_open base) | 3.13 | 3.84 |
| 0.00 (v1 paraphrase floor, clamp .01) | 1.91 | 2.33 |
| 0.05 | 4.15 | 5.09 |
| 0.10 | 5.72 | 7.00 |
| 0.20 | 7.62 | 9.33 |
| 0.50 | 9.53 | 11.67 |
| 0.7222 (v1 cloze_mc base) | 8.53 | 10.45 |
| 0.80 | 7.62 | 9.33 |

Required n (approx) to detect an effect at v1 base rates: at 2.78% open, 3 pp needs ~471 items, 5 pp
~170, 8 pp ~67; at 72.22% MC, 5 pp needs ~1,259 items (outside v2 n=432), 8 pp ~492, 10 pp ~315. Thus
v2 is powered for moderate open-vocab gains and ≥~8.5 pp MC gains; smaller MC effects need larger n
and should be reported as underpowered, not null.

**Multiple-comparison note.** There are two co-primary endpoints (`cloze_open` span-exact top-1,
`cloze_mc` accuracy); claims on both require Holm-Bonferroni correction at family-wise α = 0.05 (or
both p ≤ 0.025). A single pre-declared endpoint uses α = 0.05. Secondary metrics (`nll_per_token`,
paraphrase top-1, lm_block BPB), per-book, per-template and per-distractor-type slices are exploratory
and are not pass criteria. Report every book and template; no per-slice cherry-picking; all
pre-registered baselines/families reported.

---

## 5. Exact evaluation commands

```bash
cd "C:/Users/User/OneDrive/Desktop/Experiment"

# 0. v1 immutability / v1 still works
sha256sum general_semantics_tasks.jsonl general_semantics_baseline_results.json \
          general_semantics_protocol.md general_semantics.py build_general_semantics.py \
          eval_general_semantics.py
python3.13 build_general_semantics.py --check

# 1. byte-identical v2 rebuild check (CPU only)
python3.13 build_general_semantics_v2.py --check

# 2. frozen baseline/control pass (no mechanism). Full run may exceed the 3-min GPU cap;
#    split by family and merge (each run <= ~2 min):
python3.13 eval_general_semantics_v2.py --families cloze_open --out /tmp/gs2_open.json
python3.13 eval_general_semantics_v2.py --families cloze_mc --out /tmp/gs2_mc.json
python3.13 eval_general_semantics_v2.py --families paraphrase --out /tmp/gs2_pp.json
python3.13 eval_general_semantics_v2.py --families lm_block --out /tmp/gs2_lm.json
python3.13 eval_general_semantics_v2.py \
  --merge-files /tmp/gs2_open.json,/tmp/gs2_mc.json,/tmp/gs2_pp.json,/tmp/gs2_lm.json \
  --out general_semantics_v2_baseline_results.json

# 3. fast tests (CPU) and opt-in slow rebuild-determinism test
python3.13 -m unittest tests.test_general_semantics_v2 -v
GS_V2_RUN_SLOW=1 python3.13 -m unittest tests.test_general_semantics_v2 -v
```

The frozen baseline pass (frozen evaluator only, allowed by card) is recorded separately in
`general_semantics_v2_baseline_results.json`; its observed numbers do **not** change this pre-registered
protocol or the pass bar.

---

## 6. Known limitations / non-claims

* Natural cloze is next-word prediction in held-out prose (no world-knowledge or multi-hop QA);
  answers are 1–3 BPE token spans from single words (48.8% multi-token), not free-form generation.
* Paraphrase is question-wrapper robustness across 6 pre-registered templates, not synonym paraphrase
  or reading-comprehension QA; v1 showed wrapper-style prompts are OOD for the raw-text cortex.
* Distractors are model-free; `entity_name_swap` uses capitalized proper names from the same book
  (case is a surface cue, reported per-type as exploratory).
* Leakage is 16-token shingle hash overlap; shorter shared phrases/quotations may overlap (0.0314% at
  16 tokens); no whole-work title duplicate exists in the corpus/memory stores.
* Suite v2 was frozen blind; no mechanism claim may be made from a single slice or by mutating v2
  files. Any mechanism claim must satisfy §4 including retention on held-out `val.bin`.
