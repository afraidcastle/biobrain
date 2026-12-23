# General-semantics suite v1 — frozen protocol

`general_semantics_tasks.jsonl` · `general_semantics_tasks.meta.json` ·
`configs/general_semantics_suite.json` · `general_semantics_baseline_results.json`

Builder: `build_general_semantics.py` (`--check` reproduces the frozen file byte-identically;
`--force` rebuilds and bumps nothing — suite name must be bumped to change the protocol).
Eval: `eval_general_semantics.py` (~125 s wall on the RTX 3050, one GPU pass, <3 min cap).
Shared utilities: `general_semantics.py`. Tests: `tests/test_general_semantics.py`.

## Why a new unseen split

The card named Gutenberg books `[11, 16, 35, 41, 46, 55]`, but **all six are in the
`corpus_v2` TRAIN split** of the 16k cortex (`corpus_v2/meta.json` → `train_ids`), so using
them would not be held-out. A fresh, documented unseen split was built instead: six English
Project Gutenberg books whose ids appear in **none** of `corpus_v2` (train/val/stream, 261
books), `data/gutenberg_raw/` (269 raw books) or any prior eval task:

| book | title | author | clean chars | 16k tokens |
|---|---|---|---|---|
| pg24  | O Pioneers! | Cather, Willa | 299,525 | 80,375 |
| pg82  | Ivanhoe: A Romance | Scott, Walter | 1,103,246 | 279,763 |
| pg121 | Northanger Abbey | Austen, Jane | 433,603 | 111,182 |
| pg144 | The Voyage Out | Woolf, Virginia | 763,960 | 190,458 |
| pg62  | A Princess of Mars | Burroughs, Edgar Rice | 370,920 | 96,580 |
| pg165 | McTeague: A Story of San Francisco | Norris, Frank | 636,586 | 163,550 |

Raw files: `data/general_semantics_books/pg<id>.raw.txt` (sha256 in the meta/config), cleaned
with the same `corpus_v2.clean_book` used for the training corpus. If that folder is absent (it
is gitignored like `data/`), `build_general_semantics.py` downloads the six books from Gutenberg
automatically; the frozen meta still records the expected raw sha256 so drift is visible.

**Leakage check** (in `general_semantics_tasks.meta.json`): 16-token shingle 64-bit hash overlap
of the six books against `corpus_v2/v2_16k` train+val+stream = **378 / 946,653 windows
(0.0399%)** — boilerplate-level accidental matches, no 16-token copy. No whole-work duplicate:
title/authors were checked against the 269 raw corpus books (e.g. `pg15` Moby-Dick was rejected
because `pg2701` is in train; `pg33` Scarlet Letter rejected as a title duplicate).

## Seed & task construction (deterministic)

`SEED = 20261223`; per-book RNG seeded `f"{SEED}:{book_id}"`. Tokenizer: frozen
`corpus_v2/bpe_16k.json` (vocab 16,384, sha in meta). Tasks are built on the **token stream**
of the whitespace-normalised cleaned text (offset-aligned to token boundaries), so every
prompt/answer pair satisfies `encode(prompt + answer) == encode(prompt) ++ encode(answer)` and
is a contiguous token subsequence of the unseen book.

Target word rules: lowercase ASCII alphabetic, ≥ 5 chars, not a stop word, not in the prompt,
prefix has ≥ 6 words (previous sentence prepended if shorter), word ends exactly on a token
boundary, answer span 1–3 BPE tokens, prompt 20–180 tokens with prompt+answer ≤ 252 tokens.
**Gold words are unique across the whole suite (144/144)** — no answer pool, no repeated answer.

| family | n | what it is |
|---|---|---|
| `cloze_open` | 144 (24/book) | bare natural continuation; arbitrary token/span answers; metrics: NLL/token, first-token top-1, span-exact top-1 |
| `cloze_mc` | 144 | same items as 4-way choice; 3 distractors from the SAME unseen book, continuation-token-length matched, char length ±1, not in prompt; prefer words following the same left word elsewhere in the book (`same_left_word_frame`, 106/144; fallback `random_book_vocab`, 38/144) |
| `paraphrase` | 144 (72 items × A/B) | same gold span rendered under two unseen question templates; tests prompt-rendering / paraphrase robustness |
| `lm_block` | 12 (6 books × 2) | contiguous 1024-token mid-book blocks scored in 256-token windows: BPB, NLL/token, top-1 |

Answer spans: 1 token 114, 2 tokens 26, 3 tokens 4. Prompt length: 20–169 tokens, mean ~35
(63/144 prepend the previous sentence).

Paraphrase templates (distinct from all prior templates):
A — `Question: Which word most naturally completes this passage?\nPassage: "<prefix> ____"\nAnswer:`
B — `Question: Fill in the missing word in the sentence below.\nSentence: "<prefix> ____"\nAnswer:`

## Baselines (pre-registered)

* **base_lm** — 16k GELU cortex `runs/abl_16k_fullkv_gelu_full/best.pt` (33.7M + sleep LoRA
  294,912), no memory, fp32 forward. Context ≤ 255 tokens.
  **`base_lm` == “last-256 truncated”**: the model's window is 256 tokens, so the memory-free
  baseline is by construction last-256 truncated. Recorded as one baseline (both labels).
* **bigram / trigram** — interpolated Witten-Bell token n-grams fit on the first 12M tokens of
  `corpus_v2/v2_16k/train.bin` only (never the unseen books).
* **bm25_note** — BM25 (k1 1.2, b 0.75) over the *same book's other sentences*; the task
  sentence and **any sentence containing the gold word are excluded**; top-1 sentence is
  prepended as a note (last ≤ ~200 tokens), so retrieval cannot simply hand over the answer.
* **shuffled_memory** — same prepend slot filled with a deterministic random sentence from a
  *different* unseen book (gold-word sentences excluded). Distractor-memory control.
* **oracle_context** — fill-in-the-blank ceiling: pseudo-likelihood
  `logP(gold | prompt) + logP(sentence_suffix | prompt + gold)` on the 4 MC candidates
  (right-context oracle). For `cloze_open` only the gold pseudo-NLL is reported (top-1 over
  16,384 vocab with right context is not computed).

## Statistics recorded

Wilson 95% CI for accuracy; exact McNemar vs base_lm; 2,000-resample **book-cluster bootstrap**
CI for paired accuracy diff and NLL-per-token delta vs base_lm; approximate MDE
(`2.8·sqrt(2p(1-p)/n)`) per family; per-book tables; per-task rows (with `correct`,
`oracle_context` correctness and predictions) for later diagnosis; **per-task ceiling =
`oracle_context` correctness** (MC) plus family-level oracle headroom over base.

## Frozen legacy baseline (kept untouched)

`eval_x10_tasks.jsonl` (sha256 `981a539d…`), `eval_x10_tasks.meta.json`,
`configs/x10_eval_splits.json`, `memory_x10_results.json`, `x10_gate_results.json` are
read-only references. Recorded corrected-10× natural cloze result
(`council/runs/2026-12-22_root_x10/BUILD3.md`): stream_clean base **158/280 = 0.5643**,
memory-gated **158/280 = 0.5643** (used 198, changed 11, flips +3/−3, McNemar p = 1.0,
paired diff CI [−0.0143, 0.0143]), ungated 158, LOBO 156 (0.5571), unseen split 92→93/180.
Verdict: **NULL**. `eval_general_semantics.py` re-checks the sha of those files and embeds the
reference digits in `general_semantics_baseline_results.json` (`frozen_legacy_reference`).

## Results snapshot — suite v1 baseline pass (`general_semantics_baseline_results.json`)

GPU pass 124.7 s (load + n-gram fit + 3 families + 12 blocks), checkpoint sha + LoRA sha in
`provenance`.

### cloze_open (n=144; metrics: span-exact top-1 / first-token top-1 (same unless span>1) / NLL per token)
| baseline | top-1 | NLL/token | ΔNLL vs base (book-bootstrap 95% CI) |
|---|---|---|---|
| base_lm (== last-256 truncated) | 4/144 = 2.78% | 6.4178 | — |
| bigram | 0/144 = 0% | 8.2627 | +1.845 [1.376, 2.249] |
| trigram | 2/144 = 1.39% | 8.2494 | +1.832 [1.421, 2.261] |
| bm25_note | 3/144 = 2.08% | 6.1662 | −0.252 [−0.395, −0.115] |
| shuffled_memory | 6/144 = 4.17% | 6.2023 | −0.216 [−0.397, −0.093] |
| oracle_context (gold pseudo-NLL) | n/a | 4.0824 | — |

### cloze_mc (n=144; base 104/144 = 72.2%, Wilson [0.644, 0.789], MDE ≈ 14.8 pp)
| baseline | accuracy | top-1 paired diff CI vs base | McNemar p |
|---|---|---|---|
| base_lm | 72.2% (104/144) | — | — |
| bigram | 38.9% (56/144) | [−40.3, −25.0] pp | 0.0 |
| trigram | 46.5% (67/144) | [−31.3, −20.8] pp | 0.0 |
| bm25_note | 71.5% (103/144) | [−3.5, +2.1] pp | 1.0 |
| shuffled_memory | 70.8% (102/144) | [−4.2, +1.4] pp | 0.625 |
| **oracle_context (ceiling)** | **86.1% (124/144)** | [+10.4, +17.4] pp | 0.0 |

Per-task ceiling: oracle_context 86.1% vs base 72.2% → **+13.9 pp headroom** if a mechanism
supplies the right context and reads out in both directions. Per-book base: pg24 70.8, pg82
70.8, pg121 79.2, pg144 75.0, pg62 58.3, pg165 79.2.

### paraphrase (n=144 = 72 items × A/B; instruction-wrapped rewordings)
base_lm span-exact **0/144 = 0%**, NLL/token **11.5577** (vs 6.4178 bare prefix), bigram 0% /
11.72, trigram 0% / 12.30; A/B prediction agreement 1.000 (72/72 items; both wrappers end with
the same `Answer:` token). **Honest read: the raw-text cortex has no instruction-following; the
question wrappers are out-of-distribution and accuracy is at the floor — this split currently
measures template brittleness, not paraphrase semantics.**

### lm_block (12 blocks × 1020 scored tokens, contiguous unseen prose)
| baseline | BPB | NLL/token | top-1 |
|---|---|---|---|
| base_lm | **1.3507** | 3.6342 | 32.95% |
| bigram | 1.9384 | 5.2155 | 15.71% |
| trigram | 1.8831 | 5.0668 | 20.43% |

## What this means (and what it does not)

* The frozen suite is usable and non-trivial: open-vocab top-1 is 2.78% for a 33.7M cortex,
  NLL/token 6.42; MC 72.2% with same-frame book distractors; oracle right-context ceiling 86.1%.
* Adding *any* prefixed sentence (correct-book BM25 or wrong-book shuffled) lowers gold NLL by
  ~0.2–0.25 nats and changes top-1 by ≤ +1.4 pp with CIs spanning 0: **no retrieval-specific
  memory benefit** is visible yet, and the shuffled control moves NLL nearly as much as BM25 —
  treat note prepending as a domain/position effect, not memory.
* The suite **cannot** be used to claim general semantics from the earlier early-fact .80
  result: that task had a shared/trained answer pool and a generic query; here answers are 144
  unique arbitrary spans.
* Paraphrase split floors the model (0%, NLL 11.6): any mechanism benefiting this split must
  first fix instruction/template handling; until then report it as a negative control.
* No memory mechanism has been evaluated on this suite yet. Next card (`t_813d5bba`) uses these
  frozen files to diagnose retrieval vs readout vs representation and to test in-store
  memorisation vs unseen-context transfer with the existing SDR episodic store.
* Pre-registered success definition (unchanged from the card): material top-1 **and** NLL gain
  over base_lm/last-256-truncated, with held-out `corpus_v2/v2_16k/val.bin` NLL/BPB retention
  unchanged (dNLL ≤ +0.02), reported with the same CIs/McNemar and honest negative controls.

## Reproduce

```bash
cd "C:/Users/User/OneDrive/Desktop/Experiment"
python3.13 build_general_semantics.py --check        # frozen file reproduces byte-identically
python3.13 eval_general_semantics.py                 # ~125 s GPU, writes baseline results
python3.13 -m unittest tests.test_general_semantics -v
```

## Known limitations / non-claims

* Natural cloze = next-word prediction in held-out prose; no multi-hop, no world-knowledge QA,
  no open-ended generation beyond a 1–3 token span.
* Distractors are model-free (same book vocab + same-left-word frame); they are not
  POS-tagged or adversarially mined.
* `oracle_context` uses the task sentence suffix as right context (pseudo-likelihood); it is a
  readout ceiling given perfect sentence memory, not an end-to-end mechanism.
* Paraphrase templates are instruction-style wrappers and are OOD for a raw-text LM (see above).
* Leakage check is 16-token shingle hash overlap; shorter shared phrases (idioms, quotations)
  may still overlap (0.04% at 16 tokens).
