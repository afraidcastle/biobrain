# General-semantics failure diagnosis — suite v1 (card t_813d5bba)

Frozen tasks: `general_semantics_tasks.jsonl` sha256 `d427378d7d3525d5…`. Protocol: `general_semantics_protocol.md`. Machine-readable results: `general_semantics_diagnosis.json` (sections `error_tables`, `failure_taxonomy`, `lexical_and_priors`, `bridge_transfer`, `oracle_headroom`, `memory_experiments`).

## 1. Bottom line

**Verdict:** In-store episodic retrieval is near-perfect (exact target row: top-1 93.8%, top-16 97.2%) and an ideal exact-copy readout ceiling is 99.3% MC / 140/144 open first-token, but the additive mixing readout reaches only 72.9% MC and 72.2% open first-token: the bottleneck is the readout/memory-to-logits interface, next the 33.7M representation cap (18/144 MC wrong even with oracle right context; open gold median rank 91), while out-of-store retrieval is empty by construction (unseen books; leave-one-book-out and shuffled controls add nothing).

1. **readout / memory-to-logits interface (episodic copy + instruction formats)** — exact target row top-1 93.8% / top-16 97.2%; ideal exact-copy ceiling 99.3% MC, 140/144 open first-token; actual additive mixing (alpha 0.2/0.5) MC 71.5%/72.9%, open first-token 43.1%/72.2%; exact-hit-but-mixing-not-fixed 37/40 base-wrong MC; oracle right-context MC 0.8611 (net +13.89 pp); paraphrase 0.0 (instruction-wrapper OOD).
2. **representation / 33.7M cortex capacity** — MC wrong with oracle context 18/144 (12.5%); open gold rank top-1 2.78%, top-5 9.7%, top-50 40.3%, top-500 74.3%, median rank 91; 2-3-token spans 0/30 exact.
3. **retrieval (in-store not binding; out-of-store empty by design)** — in-store top-1 book match 99.3%; gate AUC in-store vs LOBO 0.9997; unseen-context LOBO MC acc 72.2% (base 72.2%); shuffled-target control MC 72.2% with NLL worse; BM25/shuffled note baselines no gain -> only in-store associative content has signal.

- **Base cortex (33.7M GELU 16k + sleep LoRA) on unseen books**: `cloze_mc` **72.2%** top-1 (4-way), `cloze_open` **2.78%** span-exact, NLL/token **6.4178**, `lm_block` BPB 1.351, paraphrase **0%**.
- **Oracle right-context ceiling (MC)**: 0.8611 = **+13.89 pp** over base (22 base-wrong tasks fixed by right context); **18/144** tasks remain wrong even with the sentence suffix supplied (representation/ambiguity cap).
- **In-store vs unseen-context memory (SDR store of all 6 unseen books, α=0.2)**: MC acc in_store **71.5%**, unseen-context (leave-one-book-out) **72.2%**, shuffled-targets **72.2%** vs base 72.2%.
- **Retrieval vs readout (MC, in_store)**: top-1 neighbour is in the task's book **99.3%**; a top-16 neighbour lands within ±32 tokens of the target **98.6%**, but the EXACT target row (row predicting the gold token) is in top-16 only **97.2%** (top-1 exact 93.8%; median top-1 SDR sim 0.8281); gate separation in-store vs LOBO AUC **0.9997**; ideal exact-copy readout MC ceiling **0.9931**.
- **Open-vocab memory readout**: span-exact base 4/144 → in_store α=0.2 **57/144** (`0.3958`), α=0.5 first-token **72.2%**, NLL/tok 1.5312 vs base 6.418; unseen-context LOBO α=0.5 first-token 2.1%; ideal exact-copy first-token 140/144 → same readout gap as MC.
- **Decomposition of the 40 base-wrong MC tasks**: any exact-target row in top-16 39, any near-target (±32) 39; memory-fixed at α=0.2 2 (near-hit&fixed 2, fixed w/o near-hit 0); exact-hit-but-mixing-not-fixed 37; exact-retrieval-miss-and-not-fixed 1; harm on base-correct 3.

## 2. Error tables (from frozen baseline results)

### cloze_open

| slice | n | base acc | base NLL/tok | first-token acc | bigram acc | trigram acc | oracle acc | oracle headroom pp |
|---|---|---|---|---|---|---|---|---|
| all | 144 | 0.0278 | 6.4178 | 0.0278 | 0.0 | 0.0139 | — | — |
| book:pg24 | 24 | 0.0 | 6.5396 | 0.0 | 0.0 | 0.0 | — | — |
| plen:<30 | 86 | 0.0233 | 6.2891 | 0.0233 | 0.0 | 0.0116 | — | — |
| alen:1 | 114 | 0.0351 | 6.6664 | 0.0351 | 0.0 | 0.0175 | — | — |
| prev:False | 81 | 0.0247 | 6.1632 | 0.0247 | 0.0 | 0.0 | — | — |
| freq:Q1 | 36 | 0.0 | 7.6774 | 0.0 | 0.0 | 0.0 | — | — |
| inbook_freq:5+ | 101 | 0.0396 | 6.3611 | 0.0396 | 0.0 | 0.0198 | — | — |
| inbook_freq:2-4 | 27 | 0.0 | 6.9212 | 0.0 | 0.0 | 0.0 | — | — |
| plen:30-59 | 43 | 0.0465 | 6.4007 | 0.0465 | 0.0 | 0.0233 | — | — |
| freq:Q3 | 36 | 0.0556 | 5.8388 | 0.0556 | 0.0 | 0.0278 | — | — |
| plen:60+ | 15 | 0.0 | 7.2043 | 0.0 | 0.0 | 0.0 | — | — |
| alen:2-3 | 30 | 0.0 | 5.4729 | 0.0 | 0.0 | 0.0 | — | — |
| prev:True | 63 | 0.0317 | 6.7451 | 0.0317 | 0.0 | 0.0317 | — | — |
| freq:Q4 | 36 | 0.0278 | 5.3334 | 0.0278 | 0.0 | 0.0278 | — | — |
| inbook_freq:1 | 16 | 0.0 | 5.926 | 0.0 | 0.0 | 0.0 | — | — |
| freq:Q2 | 36 | 0.0278 | 6.8215 | 0.0278 | 0.0 | 0.0 | — | — |
| book:pg82 | 24 | 0.0 | 6.5653 | 0.0 | 0.0 | 0.0 | — | — |
| book:pg121 | 24 | 0.0 | 6.3422 | 0.0 | 0.0 | 0.0417 | — | — |
| book:pg144 | 24 | 0.0833 | 5.9968 | 0.0833 | 0.0 | 0.0417 | — | — |
| book:pg62 | 24 | 0.0 | 7.0748 | 0.0 | 0.0 | 0.0 | — | — |
| book:pg165 | 24 | 0.0833 | 5.9879 | 0.0833 | 0.0 | 0.0 | — | — |

### cloze_mc

| slice | n | base acc | base NLL/tok | first-token acc | bigram acc | trigram acc | oracle acc | oracle headroom pp |
|---|---|---|---|---|---|---|---|---|
| all | 144 | 0.7222 | 6.4178 | — | 0.3889 | 0.4653 | 0.8611 | 13.89 |
| book:pg24 | 24 | 0.7083 | 6.5396 | — | 0.3333 | 0.5 | 0.875 | 16.67 |
| plen:<30 | 86 | 0.7558 | 6.2891 | — | 0.407 | 0.5116 | 0.8605 | 10.47 |
| alen:1 | 114 | 0.7368 | 6.6664 | — | 0.4298 | 0.4912 | 0.8772 | 14.04 |
| dsrc:same_left_word_frame | 106 | 0.6792 | 6.2821 | — | 0.3302 | 0.4245 | 0.8396 | 16.04 |
| freq:Q1 | 36 | 0.6111 | 7.6774 | — | 0.1944 | 0.25 | 0.8056 | 19.45 |
| plen:30-59 | 43 | 0.6977 | 6.4007 | — | 0.3488 | 0.3953 | 0.8837 | 18.6 |
| dsrc:random_book_vocab | 38 | 0.8421 | 6.7962 | — | 0.5526 | 0.5789 | 0.9211 | 7.9 |
| freq:Q3 | 36 | 0.75 | 5.8388 | — | 0.4167 | 0.5278 | 0.8611 | 11.11 |
| plen:60+ | 15 | 0.6 | 7.2043 | — | 0.4 | 0.4 | 0.8 | 20.0 |
| alen:2-3 | 30 | 0.6667 | 5.4729 | — | 0.2333 | 0.3667 | 0.8 | 13.33 |
| freq:Q4 | 36 | 0.8333 | 5.3334 | — | 0.6111 | 0.6667 | 0.9167 | 8.34 |
| freq:Q2 | 36 | 0.6944 | 6.8215 | — | 0.3333 | 0.4167 | 0.8611 | 16.67 |
| book:pg82 | 24 | 0.7083 | 6.5653 | — | 0.3333 | 0.375 | 0.7917 | 8.34 |
| book:pg121 | 24 | 0.7917 | 6.3422 | — | 0.4167 | 0.5833 | 0.9583 | 16.66 |
| book:pg144 | 24 | 0.75 | 5.9968 | — | 0.5833 | 0.5833 | 0.875 | 12.5 |
| book:pg62 | 24 | 0.5833 | 7.0748 | — | 0.3333 | 0.2917 | 0.7917 | 20.84 |
| book:pg165 | 24 | 0.7917 | 5.9879 | — | 0.3333 | 0.4583 | 0.875 | 8.33 |

## 3. Failure taxonomy

### cloze_mc (n=144)

- `representation_or_ambiguity_gap`: **18** (12.5%)
- `context_supply_gap`: **22** (15.3%)
- `base_correct`: **104** (72.2%)

Oracle right-context accuracy 0.8611 (124/144); context-supply gap = 15.28 pp (22 tasks), net oracle gain 13.89 pp (oracle flips down 2 base-correct tasks); among base-wrong tasks 55.0% are fixed by right context.

By distractor source: same_left_word_frame: {'representation_or_ambiguity_gap': 15, 'context_supply_gap': 19, 'base_correct': 72}, random_book_vocab: {'base_correct': 32, 'representation_or_ambiguity_gap': 3, 'context_supply_gap': 3}

By answer span length: 1 tok: {'representation_or_ambiguity_gap': 13, 'context_supply_gap': 17, 'base_correct': 84}, 2 tok: {'base_correct': 17, 'representation_or_ambiguity_gap': 4, 'context_supply_gap': 5}, 3 tok: {'base_correct': 3, 'representation_or_ambiguity_gap': 1}

By train-frequency quartile: Q1: {'representation_or_ambiguity_gap': 7, 'context_supply_gap': 7, 'base_correct': 22}, Q3: {'base_correct': 27, 'context_supply_gap': 5, 'representation_or_ambiguity_gap': 4}, Q4: {'base_correct': 30, 'context_supply_gap': 3, 'representation_or_ambiguity_gap': 3}, Q2: {'context_supply_gap': 7, 'base_correct': 25, 'representation_or_ambiguity_gap': 4}

### cloze_open (n=144)

- base span-exact correct 4/144, first-token correct 4/144
- multi-token/open answers by span length:
  - 1 token(s): n=114, first-token 4, span-exact 4, NLL/tok 6.6664 (oracle-gold pseudo-NLL 4.0704)
  - 2 token(s): n=26, first-token 0, span-exact 0, NLL/tok 5.7179 (oracle-gold pseudo-NLL 4.2223)
  - 3 token(s): n=4, first-token 0, span-exact 0, NLL/tok 3.8799 (oracle-gold pseudo-NLL 3.5158)
- oracle-gold pseudo-NLL on base-wrong subset: base 6.5555 → oracle 4.1261 (n=140) — right-context NLL headroom exists even where top-1 fails.

### Sample failures

#### MC context-supply gap (base wrong, right-context oracle correct)

- `cloze_mc:gs1:24:001` (pg24, 1 tok, same_left_word_frame): …' Several of the French girls, Marie knew, were hoping that Emil would take them to supper, and she was' gold=**relieved**, base pred=**getting**, oracle pred=**relieved**, choice NLL=[12.926, 10.71, 7.747, 7.723]
- `cloze_mc:gs1:24:006` (pg24, 1 tok, same_left_word_frame): …' Though she was bent almost double, she was as spry as a gopher. Her face was as' gold=**brown**, base pred=**still**, oracle pred=**brown**, choice NLL=[5.711, 8.327, 13.126, 6.317]
- `cloze_mc:gs1:24:008` (pg24, 1 tok, same_left_word_frame): …' Get them off the old stinking ground, and do not let them go back there until winter. Give them only' gold=**grain**, base pred=**right**, oracle pred=**grain**, choice NLL=[7.311, 11.049, 14.417, 10.982]
- `cloze_mc:gs1:24:010` (pg24, 1 tok, same_left_word_frame): …' “Now go into the store with her, Emil, and get warm.” He opened the door for the child. “Wait a minute, Alexandra. Why can’t I' gold=**drive**, base pred=**always**, oracle pred=**drive**, choice NLL=[15.698, 6.807, 7.119, 12.934]
- `cloze_mc:gs1:82:007` (pg82, 1 tok, random_book_vocab): …' Yet this demure affectation of extreme penitence was whimsically belied by a ludicrous' gold=**meaning**, base pred=**prompt**, oracle pred=**meaning**, choice NLL=[13.888, 9.61, 10.499, 13.541]

#### MC representation/ambiguity gap (base wrong, oracle wrong)

- `cloze_mc:gs1:24:000` (pg24, 1 tok, same_left_word_frame): …' The old man wore his buffalo-skin coat, and occasionally stopped to warm his fingers at the' gold=**lantern**, base pred=**window**, oracle pred=**window**, choice NLL=[10.749, 12.892, 6.426, 6.183]
- `cloze_mc:gs1:24:015` (pg24, 1 tok, same_left_word_frame): …' Marie was standing on a chair, building a little tent of shawls where she was to tell fortunes. She sprang down and ran' gold=**toward**, base pred=**across**, oracle pred=**across**, choice NLL=[3.607, 2.892, 5.221, 5.833]
- `cloze_mc:gs1:24:020` (pg24, 1 tok, same_left_word_frame): …' There was a shiver and a giggle, and every one looked toward the red blur that Marie’s' gold=**candle**, base pred=**mouth**, oracle pred=**mouth**, choice NLL=[9.283, 6.278, 12.06, 8.826]
- `cloze_mc:gs1:82:002` (pg82, 2 tok, random_book_vocab): …' DOUGLAS While the scenes we have described were passing in other parts of the castle, the Jewess Rebecca awaited her fate in a distant and sequestered' gold=**turret**, base pred=**genial**, oracle pred=**genial**, choice NLL=[24.183, 12.089, 21.184, 14.202]
- `cloze_mc:gs1:82:005` (pg82, 1 tok, same_left_word_frame): …'l upon their swarthy arms and legs, of which the former were naked from the elbow, and the latter from mid-leg to ankle. Silk and embroidery distinguished their' gold=**dresses**, base pred=**bodies**, oracle pred=**passions**, choice NLL=[6.683, 7.286, 8.269, 9.919]

## 4. Lexical shortcuts, priors, paraphrase

- Open copy rate (predicted word appears in prompt): base_lm {'n': 144, 'copy_rate': 0.1875, 'acc': 0.0278, 'acc_when_copy': 0.0, 'n_copy': 27, 'n_correct_and_copy': 0}; bigram {'n': 144, 'copy_rate': 0.1528, 'acc': 0.0, 'acc_when_copy': 0.0, 'n_copy': 22, 'n_correct_and_copy': 0}.
- MC: gold option in prompt verified 0/144 (0 by construction).
- MC unigram frequency-prior baseline: **29.2%** (42/144) vs base 72.2%, bigram 38.9%, trigram 46.5% → the 4-way task is not solvable by word frequency alone.
- Bigram crossover: among 144 tasks, base is correct 86% when bigram is right (n=56) and 64% when bigram is wrong (n=88) → long-context evidence matters.
- Paraphrase wrappers (A/B unseen question templates): acc 0.0, NLL/token 11.5577 vs bare prefix 6.4178 (inflation +5.1399), A/B agreement {'n_items_both': 72, 'agreement': 1.0, 'agreement_ci': [0.9493, 1.0]}. Raw-text cortex has no instruction following → template floor.
  - `paraphraseA:gs1:24:000` gold=lantern, pred=' "', nll=17.207; …'completes this passage?\nPassage: " The old man wore his buffalo-skin coat, and occasionally stopped to warm his fingers at the ____"\nAnswer:'
  - `paraphraseA:gs1:24:001` gold=relieved, pred=' "', nll=13.562; …'this passage?\nPassage: " Several of the French girls, Marie knew, were hoping that Emil would take them to supper, and she was ____"\nAnswer:'
  - `paraphraseA:gs1:24:002` gold=maybe, pred=' "', nll=12.821; …'passage?\nPassage: " Well, with the money we buy a half-section from Linstrum and a half from Crow, and a quarter from Struble, ____"\nAnswer:'

## 5. TokenBridgeStore (semantic bridge) transfer

Bridge `cortex_v2/semantic_store_16k.pt` (k=16, meta={'k': 16, 'fit_tokens': 5000000, 'val_top1_20k': 0.14215}); train-only top-16 token transitions.
- `cloze_open`: bridge top-1 **0.00%** (seen last token 100%), gold in top-16 3%, NLL/tok on covered 3.8004
- `cloze_mc`: bridge candidate acc **26.4%** (full-vocab bigram 38.9%, base 72.2%)
- `paraphrase`: distinct last prompt tokens 1, distinct predictions 1 (top-1 '\n'), gold in top-16 0% → context-blind on wrappers.
- Honest read: train-only top-16 token transitions: transfers only as a bigram-style prior; literally context-blind on question-wrapped prompts (single last token -> single prediction).

## 6. In-store vs unseen-context memory, retrieval/readout diagnosis

### cloze_mc memory conditions

| condition | α | acc | first-token acc | NLL/tok | ΔNLL vs base | paired acc CI | McNemar p |
|---|---|---|---|---|---|---|---|
| base | 0 | 0.7222 | — | 6.4178 | — | — | — |
| in_store | 0.2 | 0.7153 | — | 5.6751 | -0.7427 | [-0.0278, 0.0139] | 1.0 |
| in_store | 0.5 | 0.7292 | — | 5.8561 | -0.5616 | [0.0, 0.0208] | 1.0 |
| unseen_context_lobo | 0.2 | 0.7222 | — | 6.5558 | 0.138 | [0.0, 0.0] | 1.0 |
| unseen_context_lobo | 0.5 | 0.7222 | — | 6.9908 | 0.573 | [0.0, 0.0] | 1.0 |
| shuffled_targets | 0.2 | 0.7222 | — | 6.6409 | 0.2231 | [0.0, 0.0] | 1.0 |
| shuffled_targets | 0.5 | 0.7222 | — | 7.1109 | 0.6931 | [0.0, 0.0] | 1.0 |

Diagnostics: {"gate_margin38_in_store_median": 0.1357, "gate_margin38_lobo_median": 0.0484, "gate_margin38_auc_in_store_vs_lobo": 0.9997, "gate_top1_mean_in_store_median": 0.762, "gate_top1_mean_lobo_median": 0.6415, "gate_top1_mean_auc_in_store_vs_lobo": 0.9882, "top1_sim_median_in_store": 0.8281, "top1_sim_mean_in_store": 0.8305, "top1_sim_max_in_store": 1.0, "top1_sim_median_lobo": 0.6406, "sim_margin_median": 0.1719, "frac_top1_sim_ge_0.90": 0.1736, "frac_top1_sim_ge_0.95": 0.0208, "frac_top1_sim_ge_0.97": 0.0139, "top1_book_match_rate": 0.9931, "neighbors_same_book@16_mean": 6.1597, "top1_near_target_rate": 0.9444, "any_near_target@16_rate": 0.9861, "top1_exact_target_rate": 0.9375, "any_exact_target@16_rate": 0.9722, "median_min_exact_dist@16": 0, "frac_target_pos_found": 1.0}

### cloze_open memory conditions

| condition | α | acc | first-token acc | NLL/tok | ΔNLL vs base | paired acc CI | McNemar p |
|---|---|---|---|---|---|---|---|
| base | 0 | 0.0278 | 0.0278 | 6.4178 | — | — | — |
| in_store | 0.2 | 0.3958 | 0.4306 | 2.3013 | -4.1165 | [0.2847, 0.4375] | 0.0 |
| in_store | 0.5 | 0.7083 | 0.7222 | 1.5312 | -4.8866 | [0.5694, 0.7917] | 0.0 |
| unseen_context_lobo | 0.2 | 0.0278 | 0.0278 | 6.5409 | 0.1232 | [0.0, 0.0] | 1.0 |
| unseen_context_lobo | 0.5 | 0.0208 | 0.0208 | 6.9231 | 0.5053 | [-0.0208, 0.0] | 1.0 |
| shuffled_targets | 0.2 | 0.0139 | 0.0139 | 6.6409 | 0.2231 | [-0.0278, 0.0] | 0.5 |
| shuffled_targets | 0.5 | 0.0069 | 0.0069 | 7.1109 | 0.6931 | [-0.0486, 0.0] | 0.25 |

Diagnostics: {"gate_margin38_in_store_median": 0.1357, "gate_margin38_lobo_median": 0.0484, "gate_margin38_auc_in_store_vs_lobo": 0.9997, "gate_top1_mean_in_store_median": 0.762, "gate_top1_mean_lobo_median": 0.6415, "gate_top1_mean_auc_in_store_vs_lobo": 0.9882, "top1_sim_median_in_store": 0.8281, "top1_sim_mean_in_store": 0.8305, "top1_sim_max_in_store": 1.0, "top1_sim_median_lobo": 0.6406, "sim_margin_median": 0.1719, "frac_top1_sim_ge_0.90": 0.1736, "frac_top1_sim_ge_0.95": 0.0208, "frac_top1_sim_ge_0.97": 0.0139, "top1_book_match_rate": 0.9931, "neighbors_same_book@16_mean": 6.1597, "top1_near_target_rate": 0.9444, "any_near_target@16_rate": 0.9861, "top1_exact_target_rate": 0.9375, "any_exact_target@16_rate": 0.9722, "median_min_exact_dist@16": 0, "frac_target_pos_found": 1.0}

**Reading.** in-store memory is the only condition with signal: MC NLL falls by -0.74/-0.56 nats/token at α=0.2/0.5 while MC accuracy stays at base (71.5%/72.9% vs 72.2%) because the additive mixture rarely overturns the base argmax; open-vocab in-store mixing jumps from 4/144 span-exact to 57/144 (α=0.2) and 102/144 (α=0.5, first-token 72.2%, NLL 1.53) — that is in-store memorisation of the read book, not generalisation. Unseen-context (leave-one-book-out) and shuffled-target controls never improve accuracy and worsen NLL (+0.12..+0.69 nats) — no unseen-context transfer. The gate score separates in-store from unseen-context almost perfectly (AUC 0.9997) but is uninformative about base correctness (margin38 AUC 0.44 on MC), so a gate cannot fix the readout gap.

### retrieval / readout decomposition (MC, in_store, α=0.2)

```json
{
 "window_tokens": 32,
 "retrieval_k": 16,
 "alpha": 0.2,
 "base_correct": 104,
 "base_wrong": 40,
 "base_wrong_with_any_near_target@16": 39,
 "base_wrong_with_top1_near_target": 38,
 "base_wrong_any_exact_target@16": 39,
 "base_wrong_top1_exact_target": 38,
 "readout_ceiling_exact_copy_mc_acc": 0.9931,
 "readout_ceiling_exact_copy_base_wrong_fixed": 39,
 "readout_ceiling_exact_copy_base_wrong_still_wrong": 0,
 "fixed_by_in_store_memory_a02": 2,
 "fixed_and_retrieval_near_hit@16": 2,
 "fixed_without_retrieval_near_hit@16": 0,
 "fixed_and_exact_hit@16": 2,
 "readout_miss_near_hit_but_not_fixed": 37,
 "retrieval_miss_near_no_hit_and_not_fixed": 1,
 "exact_retrieval_miss_no_exact_hit_and_not_fixed": 1,
 "exact_hit_but_mixing_not_fixed": 37,
 "mem_harm_base_correct_to_wrong": 3
}
```
### open-family decomposition
```json
{
 "window_tokens": 32,
 "alpha": 0.2,
 "any_near_target@16_rate": 0.9861,
 "any_exact_target@16_rate": 0.9722,
 "nll_delta_on_near_hit_tasks": -4.1776,
 "n_near_hit_tasks": 142,
 "nll_delta_on_near_miss_tasks": 0.2231,
 "n_near_miss_tasks": 2,
 "nll_delta_on_exact_hit_tasks": -4.24,
 "n_exact_hit_tasks": 140,
 "nll_delta_on_no_exact_hit_tasks": 0.205,
 "n_no_exact_hit_tasks": 4,
 "ideal_copy_first_token_top1": 140,
 "base_first_token_correct": 4,
 "base_span_correct": 4,
 "in_store_a02_span_correct": 57,
 "in_store_a02_first_token_correct": 62
}
```
### oracle-answer rank headroom (base LM over V=16384)
```json
{
 "open_gold_rank_base_lm": {
  "all": {
   "n": 144,
   "first_token_rank1": 0.0278,
   "first_token_rank5": 0.0972,
   "first_token_rank50": 0.4028,
   "first_token_rank500": 0.7431,
   "first_token_rank2000": 0.9028,
   "all_answer_tokens_rank1": 0.0278,
   "all_answer_tokens_rank50": 0.4028,
   "all_answer_tokens_rank500": 0.7431,
   "median_first_token_rank": 91
  },
  "single_token": {
   "n": 114,
   "first_token_rank1": 0.0351,
   "first_token_rank5": 0.114,
   "first_token_rank50": 0.4912,
   "first_token_rank500": 0.7982,
   "first_token_rank2000": 0.9211,
   "all_answer_tokens_rank1": 0.0351,
   "all_answer_tokens_rank50": 0.4912,
   "all_answer_tokens_rank500": 0.7982,
   "median_first_token_rank": 53
  },
  "multi_token": {
   "n": 30,
   "first_token_rank1": 0.0,
   "first_token_rank5": 0.0333,
   "first_token_rank50": 0.0667,
   "first_token_rank500": 0.5333,
   "first_token_rank2000": 0.8333,
   "all_answer_tokens_rank1": 0.0,
   "all_answer_tokens_rank50": 0.0667,
   "all_answer_tokens_rank500": 0.5333,
   "median_first_token_rank": 383
  }
 },
 "mc_reference": {
  "base_acc": 0.7222,
  "oracle_context_acc": 0.8611,
  "context_supply_gap_pp": 13.89
 }
}
```

## 7. Bottleneck reading & limitations

- See `verdict` in `general_semantics_diagnosis.json` for the machine-readable summary; the ranking above is derived only from the recorded counters.
- Limitations: cloze is next-word prediction in held-out prose (no multi-hop QA); distractors are model-free; paraphrase templates are OOD instruction wrappers; retrieval probe uses the last prompt hidden state ±32 tokens, a proxy for context supply; the diagnostic gate threshold is post-hoc (AUC reported, no calibrated gate claim); memory results use ungated fixed-α mixing (no retention claim).

## Reproduce
```bash
cd "C:/Users/User/OneDrive/Desktop/Experiment"
# 1) build the diagnostic SDR episodic store of the six unseen books (cortex_v2/session/, gitignored; ~3 min GPU total in 4 runs)
python3.13 diagnose_general_semantics.py --stage build-store --books 24,121,62
python3.13 diagnose_general_semantics.py --stage build-store --books 165 --append
python3.13 diagnose_general_semantics.py --stage build-store --books 82 --append
python3.13 diagnose_general_semantics.py --stage build-store --books 144 --append
# 2) CPU analysis (error tables, taxonomy, priors, bridge transfer) then ~75 s GPU pass, then markdown
python3.13 diagnose_general_semantics.py --stage analysis
python3.13 diagnose_general_semantics.py --stage evaluate
python3.13 diagnose_general_semantics.py --stage report
python3.13 -m unittest tests.test_general_semantics_diagnosis tests.test_general_semantics -q
```
