# Benchmark audit & controls hardening — frozen GS suites v1/v2 (card t_4f43a17d)

Generated: 2026-12-23T13:13:13Z — read-only audit; frozen task/result files never modified.

## 0. Frozen-file integrity (sha256 verified before/after)

| file | expected | actual | ok |
|---|---|---|---|
| `general_semantics_tasks.jsonl` | `d427378d7d3525d5…` | `d427378d7d3525d5…` | YES |
| `general_semantics_tasks.meta.json` | `0ccb720b4228de60…` | `0ccb720b4228de60…` | YES |
| `general_semantics_v2_tasks.jsonl` | `f90ccbeafe84a0bc…` | `f90ccbeafe84a0bc…` | YES |
| `general_semantics_v2_tasks.meta.json` | `cb9ab604932dd250…` | `cb9ab604932dd250…` | YES |
| `general_semantics_diagnosis.json` | `045f2425f798de50…` | `045f2425f798de50…` | YES |
| `general_semantics_baseline_results.json` | `45856e758898c01f…` | `45856e758898c01f…` | YES |
| `general_semantics_v2_baseline_results.json` | `7b80e8fd644d01e1…` | `7b80e8fd644d01e1…` | YES |
| `open_vocab_reranker_results.json` | `e6af2bbb821d02fa…` | `e6af2bbb821d02fa…` | YES |
| `open_vocab_reranker_v2_results.json` | `577cf4cfd4c4250b…` | `577cf4cfd4c4250b…` | YES |

v2 task targets were **never read** (scripts only access v2 prompt/token-count fields and the frozen meta sidecar).

## 1. Both-wrong (and both-right) audit — v1 cloze_mc

Buckets over all 144 MC tasks: `{'both_wrong': 18, 'context_supply_gap': 22, 'base_correct': 104}`.

- **Both-wrong residual: 18/144** (base wrong AND oracle right-context wrong).
- Both-right (base right and oracle right): 102/144.
- Deterministic text rubric classes on the 18 both-wrong: `{'genuinely_hard_resolvable': 15, 'ambiguous_multiple_valid': 3}`.
- Manual-note classes on the 18 both-wrong: `{'genuinely_hard_resolvable': 14, 'ambiguous_multiple_valid': 4}`.
- All-144 deterministic rubric classes: `{'ambiguous_multiple_valid': 27, 'genuinely_hard_resolvable': 117}`.
- Flag counts across all 144: `{'ambig:two_sided_book_frame_collision': 22, 'ambig:morph_or_orth_variant': 8}`.
- Oracle near-tie diagnostic (gold margin ≤0.25 nats/token under oracle right context, oracle-wrong only): **11/18** both-wrong items `['cloze_mc:gs1:121:007', 'cloze_mc:gs1:144:001', 'cloze_mc:gs1:144:011', 'cloze_mc:gs1:165:008', 'cloze_mc:gs1:24:015', 'cloze_mc:gs1:62:012', 'cloze_mc:gs1:62:013', 'cloze_mc:gs1:62:016', 'cloze_mc:gs1:82:005', 'cloze_mc:gs1:82:019', 'cloze_mc:gs1:82:020']` (model-confidence diagnostic; not folded into text ambiguity).

**Corrected oracle ceiling:** raw 124/144 = **86.1%**; defective (distractor artifact / questionable gold) items = **0** → valid-item ceiling **86.1%**; text-rubric ambiguous tasks = 27 (23 of them oracle-correct) → ambiguous-removed ceiling **86.3%** (upper-bound lens; text-rubric ambiguous tasks removed from numerator and denominator; most text-rubric ambiguous items are oracle-correct, so this is an upper-bound lens, not a claim above the raw ceiling). Manual∪text ambiguous among both-wrong: 6/18 `['cloze_mc:gs1:144:009', 'cloze_mc:gs1:144:011', 'cloze_mc:gs1:165:008', 'cloze_mc:gs1:24:000', 'cloze_mc:gs1:24:015', 'cloze_mc:gs1:62:012']` → residual hard-but-resolvable both-wrong items: **12/18**.

Rubric definitions: **distractor_artifact**: duplicate/variant option, missing leading space, invalid surface, option in prompt, boundary_exact fail, token-length mismatch vs answer_tokens, gold_text != candidates[gold_index]; **gold_questionable**: sentence missing, target_word mismatch, gold not in sentence, prompt-alignment mismatch, gold surface-rule violation; **ambiguous_multiple_valid**: morphological/orthographic near-variant pair (edit distance <=2 or same stem) OR two options appear both after prompt's last word and before gold's right word in the task book (text-only deterministic; oracle near-tie is reported separately as a model-confidence diagnostic, NOT folded into this class); **genuinely_hard_resolvable**: none of the above: valid unique gold/options; error is model capacity/readout/context-use failure.

Both-wrong task list + classes + flags (manual note in parentheses):

- `cloze_mc:gs1:121:007` (pg121) gold **enjoyment** idx 2 cands ['features', 'judgment', 'enjoyment', 'fidelity'] — deterministic: `genuinely_hard_resolvable` flags=[]; manual: `genuinely_hard_resolvable` (oracle gold margin 0.158 nats/tok) — 'promotion of whose enjoyment' clear from good humour/cheerfulness; oracle picks 'judgment' (model error).
- `cloze_mc:gs1:144:001` (pg144) gold **hospitable** idx 2 cands ['occupations', 'displaying', 'hospitable', 'fastidious'] — deterministic: `genuinely_hard_resolvable` flags=[]; manual: `genuinely_hard_resolvable` (oracle gold margin 0.073 nats/tok) — 'immense and hospitable' (Woolf) vs fastidious; gold clear-ish, model near-miss.
- `cloze_mc:gs1:144:009` (pg144) gold **restless** idx 3 cands ['selfish', 'familiar', 'handsome', 'restless'] — deterministic: `genuinely_hard_resolvable` flags=[]; manual: `ambiguous_multiple_valid` (oracle gold margin 0.597 nats/tok) — 'who was very ___, looked about her': selfish/familiar/handsome/restless all locally plausible adjectives; weak disambiguating cue.
- `cloze_mc:gs1:144:011` (pg144) gold **remarkable** idx 2 cands ['triumphant', 'respectable', 'remarkable', 'unnatural'] — deterministic: `genuinely_hard_resolvable` flags=[]; manual: `ambiguous_multiple_valid` (oracle gold margin 0.203 nats/tok) — 'She must be a very ___ old lady': remarkable/respectable both natural; underdetermined locally; oracle picks respectable.
- `cloze_mc:gs1:165:008` (pg165) gold **touched** idx 1 cands ['strange', 'touched', 'thirty', 'suddenly'] — deterministic: `ambiguous_multiple_valid` flags=['ambig:two_sided_book_frame_collision']; manual: `genuinely_hard_resolvable` (oracle gold margin 0.114 nats/tok) — 'but touched with a certain nimbleness' resolves from right context; oracle picks 'suddenly' (ungrammatical there).
- `cloze_mc:gs1:165:022` (pg165) gold **sound** idx 2 cands ['window', 'thing', 'sound', 'cloud'] — deterministic: `genuinely_hard_resolvable` flags=[]; manual: `genuinely_hard_resolvable` (oracle gold margin 0.496 nats/tok) — 'there arose not a single sound' clear; model picks 'cloud' (near-miss).
- `cloze_mc:gs1:24:000` (pg24) gold **lantern** idx 0 cands ['lantern', 'divide', 'breast', 'window'] — deterministic: `genuinely_hard_resolvable` flags=[]; manual: `ambiguous_multiple_valid` (oracle gold margin 2.354 nats/tok) — gold 'lantern' vs 'window': both fit 'at the ___' locally; 'window' is more common but does not warm fingers; the single sentence is a weak context cue.
- `cloze_mc:gs1:24:015` (pg24) gold **toward** idx 2 cands ['forward', 'across', 'toward', 'through'] — deterministic: `ambiguous_multiple_valid` flags=['ambig:morph_or_orth_variant']; manual: `genuinely_hard_resolvable` (oracle gold margin 0.052 nats/tok) — right context 'toward Alexandra' resolves; distractors forward/across/through are locally plausible after 'ran'; oracle model also failed to use context.
- `cloze_mc:gs1:24:020` (pg24) gold **candle** idx 0 cands ['candle', 'mouth', 'folks', 'friends'] — deterministic: `genuinely_hard_resolvable` flags=[]; manual: `genuinely_hard_resolvable` (oracle gold margin 0.257 nats/tok) — right context 'that Marie's candle made in the dark' clearly resolves; oracle picked 'mouth' (model failure).
- `cloze_mc:gs1:62:000` (pg62) gold **margins** idx 2 cands ['mortals', 'radium', 'margins', 'maturity'] — deterministic: `genuinely_hard_resolvable` flags=[]; manual: `genuinely_hard_resolvable` (oracle gold margin 0.498 nats/tok) — 'smallest of margins' fixed phrase; model picks 'mortals'; capacity/vocab error.
- `cloze_mc:gs1:62:003` (pg62) gold **atavism** idx 1 cands ['optional', 'atavism', 'helium', 'powdered'] — deterministic: `genuinely_hard_resolvable` flags=[]; manual: `genuinely_hard_resolvable` (oracle gold margin 0.318 nats/tok) — rare gold 'atavism' clear in sentence; distractors absurd semantically but frequency/BPE smoothing favours 'helium'; rare-word capacity limit.
- `cloze_mc:gs1:62:012` (pg62) gold **detail** idx 2 cands ['person', 'feature', 'detail', 'plant'] — deterministic: `ambiguous_multiple_valid` flags=['ambig:two_sided_book_frame_collision']; manual: `ambiguous_multiple_valid` (oracle gold margin 0.106 nats/tok) — 'similar in every detail/feature': both idiomatic and plausible; gold 'detail' preferred only mildly; oracle picks 'feature'.
- `cloze_mc:gs1:62:013` (pg62) gold **cages** idx 0 cands ['cages', 'honors', 'ether', 'flank'] — deterministic: `genuinely_hard_resolvable` flags=[]; manual: `genuinely_hard_resolvable` (oracle gold margin 0.089 nats/tok) — right context 'would be filled with a new consignment of victims' resolves; oracle picks 'ether' (model error).
- `cloze_mc:gs1:62:016` (pg62) gold **proper** idx 2 cands ['couch', 'bench', 'proper', 'thirty'] — deterministic: `genuinely_hard_resolvable` flags=[]; manual: `genuinely_hard_resolvable` (oracle gold margin 0.129 nats/tok) — archaic postpositive 'platform proper' (the platform itself) clear to careful reader; model picks 'thirty'; unusual-usage difficulty.
- `cloze_mc:gs1:82:002` (pg82) gold **turret** idx 3 cands ['pharaoh', 'genial', 'twines', 'turret'] — deterministic: `genuinely_hard_resolvable` flags=[]; manual: `genuinely_hard_resolvable` (oracle gold margin 0.414 nats/tok) — gold 'turret' strongly signalled by 'distant and sequestered'; random_book_vocab distractors (genial/pharaoh/twines) are semantically odd; near-miss model error.
- `cloze_mc:gs1:82:005` (pg82) gold **dresses** idx 2 cands ['bodies', 'passions', 'dresses', 'guards'] — deterministic: `genuinely_hard_resolvable` flags=[]; manual: `genuinely_hard_resolvable` (oracle gold margin 0.039 nats/tok) — 'Silk and embroidery distinguished their dresses' clear; model picks 'bodies' (near-miss); capacity/readout error.
- `cloze_mc:gs1:82:019` (pg82) gold **practise** idx 1 cands ['relieve', 'practise', 'discover', 'encourage'] — deterministic: `genuinely_hard_resolvable` flags=[]; manual: `genuinely_hard_resolvable` (oracle gold margin 0.145 nats/tok) — 'what lesser folly I may practise' resolves with context; 'discover' locally grammatical; near-miss.
- `cloze_mc:gs1:82:020` (pg82) gold **fears** idx 3 cands ['mouth', 'birth', 'grasp', 'fears'] — deterministic: `genuinely_hard_resolvable` flags=[]; manual: `genuinely_hard_resolvable` (oracle gold margin 0.040 nats/tok) — 'extremity of the Jew's fears' resolved by following clause 'rapid motion'; model picks 'grasp' (near-miss).

Per-candidate oracle NLL probe reproduced stored oracle correctness on 124/144 tasks (stored k=124, mismatches=0). Oracle-wrong near-ties (gold margin ≤ 0.25 nats/token): 13 tasks.

**Oracle-context suffix as ceiling (secondary probe):** wider full-sentence/chapter oracle (≤180 left + remaining 256-token right book context) = **128/144 = 88.9%** vs default suffix oracle 124/144 = 86.1% (delta +2.78 pp; paired McNemar p=0.21875; task-bootstrap CI [-0.694, 6.25] pp). Per book: `{'pg24': {'n': 24, 'k': 21, 'acc': 0.875}, 'pg82': {'n': 24, 'k': 21, 'acc': 0.875}, 'pg121': {'n': 24, 'k': 23, 'acc': 0.9583}, 'pg144': {'n': 24, 'k': 21, 'acc': 0.875}, 'pg62': {'n': 24, 'k': 21, 'acc': 0.875}, 'pg165': {'n': 24, 'k': 21, 'acc': 0.875}}`. Interpretation: see paired test — suffix is a conservative ceiling if wider context does not materially raise it.

## 2. Leakage hardening (sub-16-token shingles, same-work, boilerplate)

v1 + v2 books (18) vs `corpus_v2` train/val/stream; two word-normalisation variants + BPE-16k token level.

| check | variant | n | rate_any | task_sentence_hits/144 | gold-covering hits |
|---|---|---|---|---|---|
| word 8-gram | ws | 1298545 | 0.4627% | 0 | 0 |
| word 12-gram | ws | 1298473 | 0.1875% | 0 | 0 |
| word 16-gram | ws | 1298401 | 0.0870% | 0 | 0 |
| word 8-gram | alnum | 1314239 | 0.4827% | 0 | 0 |
| word 12-gram | alnum | 1314167 | 0.1966% | 0 | 0 |
| word 16-gram | alnum | 1314095 | 0.0922% | 0 | 0 |
| BPE-16k 8-shingle | tokens | 1909770 | 0.7225% | 2 | 0 |
| BPE-16k 12-shingle | tokens | 1909698 | 0.0690% | 0 | 0 |
| BPE-16k 16-shingle | tokens | 1909626 | 0.0356% | 0 | 0 |

Worst word-8gram book rates:
- `ws`: v2:pg1122 15.9178% (4825/30312), v2:pg166 0.2331% (135/57906), v2:pg222 0.2257% (170/75329), v1:pg82 0.1676% (327/195100), v1:pg121 0.1451% (113/77878), v2:pg790 0.1388% (28/20177)
- `alnum`: v2:pg1122 16.4212% (5074/30899), v2:pg222 0.2535% (194/76535), v2:pg166 0.2495% (147/58922), v1:pg82 0.1713% (336/196202), v2:pg790 0.1602% (33/20603), v1:pg24 0.1449% (83/57299)

**Same-work/author/translation metadata:** same-work matches (normalised title exact/Jaccard≥0.75): 0; same-author (different title) pairs: 19.
Same-author (different work) examples: v1:pg121 Jane Austen ↔ pg105 Jane Austen; v1:pg121 Jane Austen ↔ pg1342 Jane Austen; v1:pg121 Jane Austen ↔ pg158 Jane Austen; v1:pg121 Jane Austen ↔ pg161 Jane Austen; v2:pg77 Nathaniel Hawthorne ↔ pg25344 Nathaniel Hawthorne; v2:pg166 Edith Wharton ↔ pg284 Edith Wharton; v2:pg166 Edith Wharton ↔ pg4517 Edith Wharton; v2:pg166 Edith Wharton ↔ pg541 Edith Wharton

**Near-duplicate text:** pairs with exact 8-word shingle Jaccard ≥0.03: 0; high-containment same-work pairs (≥2% of test book's 8-grams and ≥100 shared): **2**; best match per test book: `{'v1:pg121': {'corpus_id': 84, 'jaccard': 0.00027}, 'v1:pg144': {'corpus_id': 105, 'jaccard': 0.00029}, 'v1:pg165': {'corpus_id': 78025, 'jaccard': 0.00012}, 'v1:pg24': {'corpus_id': 209, 'jaccard': 5e-05}, 'v1:pg62': {'corpus_id': 8492, 'jaccard': 1e-05}, 'v1:pg82': {'corpus_id': 67979, 'jaccard': 0.0003}, 'v2:pg1122': {'corpus_id': 49008, 'jaccard': 0.01185}, 'v2:pg130': {'corpus_id': 223, 'jaccard': 1e-05}, 'v2:pg166': {'corpus_id': 78039, 'jaccard': 0.00011}, 'v2:pg168': {'corpus_id': 23, 'jaccard': 6e-05}, 'v2:pg222': {'corpus_id': 67979, 'jaccard': 0.00058}, 'v2:pg269': {'corpus_id': 78078, 'jaccard': 2e-05}, 'v2:pg326': {'corpus_id': 18857, 'jaccard': 1e-05}, 'v2:pg365': {'corpus_id': 2981, 'jaccard': 0.0}, 'v2:pg383': {'corpus_id': 4085, 'jaccard': 1e-05}, 'v2:pg77': {'corpus_id': 1450, 'jaccard': 1e-05}, 'v2:pg790': {'corpus_id': 844, 'jaccard': 0.00014}, 'v2:pg95': {'corpus_id': 2465, 'jaccard': 1e-05}}`.
- **Text-containment same-work flag:** title/author metadata alone misses same works bundled under another Gutenberg id (e.g. a play inside 'Complete Works' / multi-volume editions); high word-8gram containment (>=2% of a test book's shingles and >=100 shared) flags same-work text duplication even when normalised titles differ.
  - v2:pg1122 ↔ pg100 (The Complete Works of William Shakespeare): shared 8-grams 3905, test-book containment 12.65%, Jaccard 0.00385, longest shared word run 46 words
  - v2:pg1122 ↔ pg49008 (The Works of William Shakespeare [Cambridge Edition] [Vol. 8 of 9]): shared 8-grams 2949, test-book containment 9.55%, Jaccard 0.01185, longest shared word run 35 words

**Boilerplate / quotation / epigraph checks:**
- v1:pg121: shared header/footer lines 287/309, front quote-like lines 0, quote-line corpus matches 0
- v1:pg144: shared header/footer lines 288/309, front quote-like lines 0, quote-line corpus matches 0
- v1:pg165: shared header/footer lines 286/309, front quote-like lines 4, quote-line corpus matches 0
- v1:pg24: shared header/footer lines 286/309, front quote-like lines 1, quote-line corpus matches 0
- v1:pg62: shared header/footer lines 286/308, front quote-like lines 0, quote-line corpus matches 0
- v1:pg82: shared header/footer lines 286/309, front quote-like lines 0, quote-line corpus matches 0

**Answer-leak verdict (v1):** no v1 task sentence/gold-covering span matched corpus_v2 at 8/12/16 words (word ws 8-gram gold hits 0/144; BPE 8-shingle gold hits 0/144); v1 book-level overlaps are boilerplate/short-phrase level (v1 max page rate small; rate_any overall 0.4627% ws-8 includes v2). Any v1 leak here is not answer-giving. v2 books were checked without reading v2 task targets.

**Suite v2 flaw found (book-level, report-only; v2 tasks untouched):** book `v2:pg1122` has 4825/30312 = **15.92%** of its 8-word shingles present in corpus_v2 (see containment pairs above: Hamlet inside complete-works/volume Gutenberg ids in corpus_v2 train). This is same-work leakage for the v2 drama book; it does not affect v1, and v2 task targets were not read.

## 3. Normalization / boundary / order audit

| family | n | prompt leading-space | answer leading-space | boundary_exact | token-field mismatch | max prompt+answer | >255 |
|---|---|---|---|---|---|---|---|
| cloze_open | 144 | 144 | 144 | 144/144 | 0 | 170 | 0 |
| cloze_mc | 144 | 144 | 144 | 144/144 | 0 | 170 | 0 |
| paraphrase | 144 | 0 | 144 | 144/144 | 0 | 178 | 0 |

- Answer-token histogram v1 `{'1': 114, '2': 26, '3': 4}` matches meta: **True**; v2 meta hist `{'1': 221, '2': 183, '3': 28}` (multi-token spans 211).
- Gold/surface issues (non-ascii/apostrophe/hyphen/uppercase): `[('cloze_open', 0, 0, 0, 0), ('cloze_mc', 0, 0, 0, 0), ('paraphrase', 0, 0, 0, 0)]`.
- Stored-row consistency: MC choice_nll argmin matches stored correct **144/144**; open pred_id matches first-token top1 **144/144**; baseline-vs-diagnosis row mismatches `{'mc': 0, 'open': 0}`.
- v2 prompt-only checks: n=1176, prompt token field mismatches 0, max prompt tokens 162.

**MC option order / position bias:** gold-index counts `{'0': 31, '1': 42, '2': 38, '3': 33}` (uniformity MC p=0.5714); pred-index counts `{'0': 30, '1': 42, '2': 31, '3': 41}`; confusion (gold rows × pred cols) `[[22, 1, 3, 5], [4, 32, 2, 4], [2, 6, 24, 6], [2, 3, 2, 26]]`; accuracy by gold index `{'0': {'n': 31, 'k': 22, 'acc': 0.7097}, '1': {'n': 42, 'k': 32, 'acc': 0.7619}, '2': {'n': 38, 'k': 24, 'acc': 0.6316}, '3': {'n': 33, 'k': 26, 'acc': 0.7879}}`; stored choice_nll order invariance **144/144**; option-order effect on reported numbers = **0 pp by construction** (independent per-candidate scoring; swap probe in §5).
- **Anomalies found:** `[]` → max effect on reported numbers: `{'boundary_or_normalization_effect_pp': 0.0, 'prompt_truncation_effect_pp': 0.0, 'option_order_effect_pp': 0.0, 'verified': True}`.

## 4. Multi-token candidate coverage (v1 only; v2 targets untouched)

Old reranker candidate set covered **0/30** v1 multi-token spans (documented circularity). Expanded generator on the same 30 spans: **span-exact covered 5/30 = 16.7%**; first-token covered (LM top-2000) 25/30; beam first-token 10/30; any-candidate first-token 10/30.

| gold length | n | span covered | first beam | first top2000 | LM beam top-1 span | LM beam top-1 first | mean cands |
|---|---|---|---|---|---|---|---|
| 2-token | 26 | 5 | 9 | 22 | 0 | 0 | 2091.4 |
| 3-token | 4 | 0 | 1 | 3 | 0 | 0 | 1072.2 |

- Generator: base-LM beam/top-k continuation (top-256 first tokens x top-8 second tokens for 2-token spans; top-128 x top-4 + depth-3 top-32 x top-4 x top-4 for 3-token spans) + train-only corpus_v2/v2_16k n-gram continuations (12M token trigram) + prompt context copies; no eval-book access.
- Appendix (no reranker claim): no reranker score is claimed on the expanded set: the trained reranker feature pipeline was not rebuilt for the new candidate plans; base-LM beam top-1 is reported as an appendix only (no v1 bar claim). Base-LM beam top-1 span-exact on the 30 spans = 0/30 (first-token 0/30).

## 5. Control strengthening

**Reranker v1 (trained MLP 11/144) vs weak controls — paired tests:**

| control | control k | diff pp | discordant (a-only / b-only) | exact McNemar p | Holm p | task-boot CI pp | book-cluster CI pp | cluster sign-flip p |
|---|---|---|---|---|---|---|---|---|
| knn_swap_wrong_book | 8 | +2.08 | 6/3 | 0.5078 | 0.5078 | [-2.083, 6.25] | [0.694, 3.472] | 0.25 |
| knn_swap_lobo | 6 | +3.47 | 7/2 | 0.1797 | 0.3594 | [0.0, 7.639] | [1.389, 5.556] | 0.125 |
| shuffled_features_mlp | 0 | +7.64 | 11/0 | 0.0010 | 0.0039 | [3.472, 12.5] | [4.167, 11.111] | 0.0625 |
| null_untrained_mlp | 0 | +7.64 | 11/0 | 0.0010 | 0.0039 | [3.472, 12.5] | [4.167, 11.111] | 0.0625 |

Honest read: trained 11/144 vs wrong-book 8/144 is a +3 task gap; see exact McNemar/permutation tests above; separation from wrong-book is thin and likely not significant.

**Same-book-other-position oracle suffix control:** 92/144 = 63.9% (skipped 0) vs default oracle 124/144; paired McNemar p=0.0, task CI [-29.861, -14.583] pp.

**MC option-order swap probe:** predictions identical on 24/24 tasks, max |Δ choice NLL| = 0.00e+00 → option-order effect 0.

**Frequency-matched random-token control (single-token golds, n=114):** mean gold NLL 6.6664 vs matched-random-token NLL 12.59 (Δ=+5.9236 nats, 95% CI [5.2087, 6.6163]); gold better than random on 91.2% of tasks, random beats gold 8.8% (sign test p=0.0).

**Random-geometry memory control (SDR k=64, d=512, store rows 865754):** real query keys mean top-1 sim **0.8301**, top-1 exact-target hit **93.1%** (stored diagnosis: top1 sim 0.8305, exact 93.8%); random-geometry same-geometry keys mean top-1 sim **0.3046** (analytic expected overlap 0.125), exact-target hit **0.00%**. In-store ceilings are unchanged and are memorisation of the read books.

**Memory/LOBO ceilings re-checked from stored rows (unchanged):** in-store open span 102/144 (α.5) vs LOBO 3/144 (McNemar p=0.0); MC mixing in_store 72.9% vs base 72.2% (p=1.0); stored semantic_memory_v2 in-store interface 99.31% MC (memorisation) and LOBO 73.6%.

New control definitions: **frequency_matched_random_token**: For each v1 cloze_mc task with a single-token gold, sample one random single BPE token from the same train-unigram log10-frequency decile (10 quantile bins over eligible tokens) and same single-token leading-space lowercase alpha>=5 surface, excluding prompt/gold/options; score P(random|prompt) vs P(gold|prompt) with the frozen cortex (oracle_probe2). Tests whether the LM assigns gold materially higher probability than a frequency-matched random token (content-specific signal vs frequency prior). | **same_book_other_position**: Oracle right-context suffix replaced by a deterministic right-context suffix from another sentence in the SAME book (length-matched, boundary-valid, different position); score the same 144 MC candidate sets with oracle_joint(pid, cids, sid_other). Tests whether the oracle_context ceiling is content-specific rather than a generic suffix effect (oracle_probe2). | **random_geometry_memory**: SDR memory retrieval control: replace each task query's k-WTA SDR key (k=64, d=512) with a random k-subset binary key of the same geometry against the same frozen in-store SDR rows; compare top-1 similarity, any-16 similarity and exact-target hit rate against real query keys on the same rows and the stored diagnosis diagnostics. Same k/d sparsity geometry, query content destroyed (mem-control). Analytic expectation for random keys: overlap/k = k/d = 0.125 (max over ~1e5 rows is higher, ~0.30).

## 6. Statistics convention note

- **primary_endpoint**: top-1 difference vs pre-registered frozen baseline
- **primary_tests**: ['paired book-cluster bootstrap 95% CI on top-1 difference (resample books with replacement, pooled task accuracy diff, deterministic seed, n_boot>=2000)', 'exact two-sided McNemar p on paired discordant counts']
- **adjudication**: claim gain iff (cluster CI excludes 0 in improving direction) AND (exact McNemar p < 0.05 after Holm within the card's pre-registered comparison family); if they disagree, report MARGINAL / not cleared; never switch tests post hoc
- **small_cluster_rule**: when G < 8 clusters (v1 G=6) the book-cluster bootstrap is fragile (discrete, unstable tails; exact cluster sign-flip p floor = 2/2^G = 0.03125 at G=6): report task-level paired bootstrap CI, exact cluster sign-flip p, and per-book counts alongside; treat cluster CI as sensitivity only, never sole gate
- **secondary**: report NLL/token paired bootstrap CI + per-task median sign; report MDE = 2.8*sqrt(2p(1-p)/n)*100 and discordant counts (b,c) for paired McNemar power
- **holm_family**: apply Holm within pre-registered family (e.g. mechanism vs its shuffled/wrong-book/null/LOBO controls); report both raw and Holm-adjusted p
- **retention_guard**: semantic claims also require retention val delta NLL <= +0.02 and content-specificity vs controls
- **helper_script**: stats_conventions.py (mcnemar_exact, holm, paired_primary_test, mde_pp, annotate_mde_table)

| estimate | n | k | p | MDE (pp) | Wilson |
|---|---|---|---|---|---|
| v1 cloze_open base (span-exact, 4/144) | 144 | 4 | 0.0278 | 5.42 | [0.0109, 0.0692] |
| v1 cloze_mc base (104/144) | 144 | 104 | 0.7222 | 14.78 | [0.644, 0.7889] |
| v2 cloze_open base (13/432) | 432 | 13 | 0.0301 | 3.25 | [0.0177, 0.0508] |
| v2 cloze_mc base (290/432) | 432 | 290 | 0.6713 | 8.95 | [0.6257, 0.7139] |

MDE formula: MDE_pp = 2.8*sqrt(2*p*(1-p)/n)*100 (approx. 80% power, alpha=.05 two-sided). v1 (G=6 books) cluster-bootstrap fragility is flagged in every paired test (`warnings`); reranker v1 example where tests disagree: v1 reranker passed paired top-1 CI [2.78, 6.94]pp but exact McNemar p=0.092 -> under this convention label MARGINAL / not cleared; report both tests.

## 7. External reference arm (GPT-2-124M, own tokenizer)

Model: gpt2 (124M, local HF cache, offline) on cuda (89.0s). Tokenizer mismatch documented: GPT-2 uses byte-level BPE with vocab 50,257 (own tokenizer); the frozen suites use the 16k cortex's BPE tokenizer (vocab 16,384) and token-aligned answer spans. Gold word spans tokenize into different numbers of tokens (e.g., multi-token 16k spans can be 1-4 GPT-2 tokens); NLL/token is therefore not directly comparable across tokenizers, and open span-exact under GPT-2 tokenization is an external scale reference only. Paraphrase/lm_block not run (tokenizer-mismatched wrappers / BPB not the ask).

- **cloze_mc**: 104/144 = **72.2%** (Wilson [0.644, 0.7889]) vs frozen 16k base 104/144 = 72.2%; mean gold NLL/token 6.1174; paired vs base: diff +0.00 pp, McNemar p=1.0.
- **cloze_open**: span-exact **9/144 = 6.2%**, first-token 9/144 = 6.2%, mean gold NLL/token 6.1174 (GPT-2 tokenization; not directly comparable to 16k 6.418); GPT-2 gold token length hist `{'1': 127, '2': 14, '3': 2, '4': 1}`.

## 8. Honest suite flaws & limitations

- Frozen v1 task/result files verified byte-identical (sha256) before/after; v2 task targets never read; no task edits.
- **V2 same-work leak found (book-level, report-only):** v2 `pg1122` Hamlet shares 15.92% of its word-8-gram shingles (4825/30312) with `corpus_v2` train via bundled Shakespeare editions under other Gutenberg ids (pg100 Complete Works: 3905 shared 8-grams, 12.65% containment; pg49008 Vol. 8: 2949 shared, 9.55%; longest shared word runs 46 and 35 words). Title/author metadata did not catch it; text containment did. This does not affect v1 (v1 max book rate 0.17%, all boilerplate/short phrases; 0 v1 task gold-covering leaks) and v2 task targets were never read, but v2 results on that drama book are contaminated by pretraining overlap.
- Both-wrong residual is small (18/144): no distractor-artifact or questionable-gold items were found, but 3 deterministic text-rubric + 4 manual-note ambiguous items (union 6/18) mean the residual is partly suite ambiguity, not purely capacity; 11/18 are oracle-margin near-ties (≤0.25 nats/token). Treat the corrected ceiling (~86% valid-item; 88.9% wider-oracle) as an estimate, not a scale target.
- Ambiguity rubric is deterministic and heuristic (morphology, two-sided book-frame collisions); manual notes cover all 18 both-wrong items; larger suites should pre-register a stronger deterministic ambiguity filter.
- Word-normalised leakage is limited to `corpus_v2` stream text (261 books) and Gutenberg metadata available locally; no external web/quote index was queried. Boilerplate checks show ~286-288 shared Gutenberg license lines per book (outside task text), 0 front-matter quote-line corpus matches; BPE-8 task-sentence hits 2/144 did not cover gold.
- Multi-token expansion lifts v1 candidate coverage 0/30 → 5/30 span-exact (all 2-token; 3-token 0/4) and 25/30 first-token top-2000; base-LM beam top-1 remains 0/30, and no reranker claim is made on the expanded set.
- GPT-2-124M external reference matches the 16k base exactly on v1 MC (104/144 = 72.2%; McNemar p=1.0) and gets 9/144 (6.2%) open span/first-token under its own tokenizer; NLL/token (6.117) is tokenizer-mismatched vs the 16k BPE 6.418, so this is an external scale reference only (paraphrase/lm_block not run).
- Frequency-matched random-token control: gold beats a frequency-matched random single token on 91.2% of 114 single-token golds (mean Δ +5.92 nats, CI [5.21, 6.62]) — the base LM is genuinely above a frequency-matched random baseline, yet MC 72.2% / open 2.8% still shows the readout/generation wall.
- Random-geometry memory control uses last-prompt hidden query keys (same procedure for real vs random keys) against the frozen in-store diagnostic SDR rows: real key top-1 sim 0.830 / 93.1% exact-target vs random-geometry 0.305 / 0.0%. In-store memory/LOBO ceilings quoted from stored results are unchanged and are memorisation.
- Statistics: v1 has only 6 books → book-cluster bootstrap is fragile (exact sign-flip floor p=0.03125); task-level bootstrap and McNemar are reported alongside; reranker gap vs wrong-book is not significant (11 vs 8, McNemar p=0.51, task CI [-2.1, +6.3] pp, sign-flip p=0.25; vs shuffled/null p=0.001, Holm 0.004).

