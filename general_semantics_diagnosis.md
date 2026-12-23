# General-semantics suite v1 — failure & headroom diagnosis (card t_813d5bba)

Suite `general_semantics_v1` · generated 2026-12-23T11:43:12. Frozen tasks sha `d427378d7d3525d5…`, baselines sha `45856e758898c01f…`. Frozen benchmark/baseline files are read-only.

## Verdict

Bottleneck is primarily open-vocab readout/generation and missing grounded context supply, plus paraphrase-template OOD readout; residual ~18/144 MC both-wrong (12.5%) and far-rank open failures bound 33.7M cortex representation/capacity.

- **readout / open-vocab generation**: same items: MC 72.2% vs open 2.8%; oracle_context MC -; paraphrase 0.0%
- **retrieval / context supply**: protocol excludes gold-containing sentences from BM25 notes (0 answer-bearing notes); bm25 vs shuffled vs base shows no retrieval-specific gain
- **representation / 33.7M capacity**: MC both-wrong under oracle context = 18/144; open BPB/ NLL better than trigram but span-exact near floor

## Error table

| family | stratum | n | k | acc | NLL/token | oracle NLL | note |
|---|---|---:|---:|---:|---:|---:|---|
| cloze_open | all | 144 | 4 | 2.8% | 6.418 | 4.082 | bigram=0.0% trigram=1.4% |
| cloze_open | book:pg24 | 24 | 0 | 0.0% | 6.54 | 4.128 | bigram=0.0% trigram=0.0% |
| cloze_open | plen:<30 | 86 | 2 | 2.3% | 6.289 | 4.048 | bigram=0.0% trigram=1.2% |
| cloze_open | alen:1+ | 114 | 4 | 3.5% | 6.666 | 4.07 | bigram=0.0% trigram=1.8% |
| cloze_open | prev:False | 81 | 2 | 2.5% | 6.163 | 4.135 | bigram=0.0% trigram=0.0% |
| cloze_open | freq:Q1 | 36 | 0 | 0.0% | 7.677 | 4.189 | bigram=0.0% trigram=0.0% |
| cloze_open | inbook_freq:5+ | 101 | 4 | 4.0% | 6.361 | 4.025 | bigram=0.0% trigram=2.0% |
| cloze_open | inbook_freq:2-4 | 27 | 0 | 0.0% | 6.921 | 4.381 | bigram=0.0% trigram=0.0% |
| cloze_open | plen:30-59 | 43 | 2 | 4.7% | 6.401 | 4.226 | bigram=0.0% trigram=2.3% |
| cloze_open | freq:Q3 | 36 | 2 | 5.6% | 5.839 | 3.858 | bigram=0.0% trigram=2.8% |
| cloze_open | plen:60+ | 15 | 0 | 0.0% | 7.204 | 3.871 | bigram=0.0% trigram=0.0% |
| cloze_open | alen:2+ | 30 | 0 | 0.0% | 5.473 | 4.128 | bigram=0.0% trigram=0.0% |
| cloze_open | prev:True | 63 | 2 | 3.2% | 6.745 | 4.015 | bigram=0.0% trigram=3.2% |
| cloze_open | freq:Q4 | 36 | 1 | 2.8% | 5.333 | 4.185 | bigram=0.0% trigram=2.8% |
| cloze_open | inbook_freq:1 | 16 | 0 | 0.0% | 5.926 | 3.941 | bigram=0.0% trigram=0.0% |
| cloze_open | freq:Q2 | 36 | 1 | 2.8% | 6.822 | 4.097 | bigram=0.0% trigram=0.0% |
| cloze_open | book:pg82 | 24 | 0 | 0.0% | 6.565 | 4.114 | bigram=0.0% trigram=0.0% |
| cloze_open | book:pg121 | 24 | 0 | 0.0% | 6.342 | 4.067 | bigram=0.0% trigram=4.2% |
| cloze_open | book:pg144 | 24 | 2 | 8.3% | 5.997 | 4.047 | bigram=0.0% trigram=4.2% |
| cloze_open | book:pg62 | 24 | 0 | 0.0% | 7.075 | 4.245 | bigram=0.0% trigram=0.0% |
| cloze_open | book:pg165 | 24 | 2 | 8.3% | 5.988 | 3.894 | bigram=0.0% trigram=0.0% |
| cloze_mc | all | 144 | 104 | 72.2% | 6.418 | - | bigram=38.9% trigram=46.5% |
| cloze_mc | book:pg24 | 24 | 17 | 70.8% | 6.54 | - | bigram=33.3% trigram=50.0% |
| cloze_mc | plen:<30 | 86 | 65 | 75.6% | 6.289 | - | bigram=40.7% trigram=51.2% |
| cloze_mc | alen:1+ | 114 | 84 | 73.7% | 6.666 | - | bigram=43.0% trigram=49.1% |
| cloze_mc | dsrc:same_left_word_frame | 106 | 72 | 67.9% | 6.282 | - | bigram=33.0% trigram=42.4% |
| cloze_mc | freq:Q1 | 36 | 22 | 61.1% | 7.677 | - | bigram=19.4% trigram=25.0% |
| cloze_mc | plen:30-59 | 43 | 30 | 69.8% | 6.401 | - | bigram=34.9% trigram=39.5% |
| cloze_mc | dsrc:random_book_vocab | 38 | 32 | 84.2% | 6.796 | - | bigram=55.3% trigram=57.9% |
| cloze_mc | freq:Q3 | 36 | 27 | 75.0% | 5.839 | - | bigram=41.7% trigram=52.8% |
| cloze_mc | plen:60+ | 15 | 9 | 60.0% | 7.204 | - | bigram=40.0% trigram=40.0% |
| cloze_mc | alen:2+ | 30 | 20 | 66.7% | 5.473 | - | bigram=23.3% trigram=36.7% |
| cloze_mc | freq:Q4 | 36 | 30 | 83.3% | 5.333 | - | bigram=61.1% trigram=66.7% |
| cloze_mc | freq:Q2 | 36 | 25 | 69.4% | 6.822 | - | bigram=33.3% trigram=41.7% |
| cloze_mc | book:pg82 | 24 | 17 | 70.8% | 6.565 | - | bigram=33.3% trigram=37.5% |
| cloze_mc | book:pg121 | 24 | 19 | 79.2% | 6.342 | - | bigram=41.7% trigram=58.3% |
| cloze_mc | book:pg144 | 24 | 18 | 75.0% | 5.997 | - | bigram=58.3% trigram=58.3% |
| cloze_mc | book:pg62 | 24 | 14 | 58.3% | 7.075 | - | bigram=33.3% trigram=29.2% |
| cloze_mc | book:pg165 | 24 | 19 | 79.2% | 5.988 | - | bigram=33.3% trigram=45.8% |

## Failure taxonomy (MC)

Base wrong = 40; buckets: `representation_or_ambiguity_gap`=18, `context_supply_gap`=22, `base_correct`=104. Oracle headroom = 15.28 pp; context-supply share of base wrong = 55.0%.

## Failure taxonomy (open)

Base span-exact 4/144, first-token correct 4. By answer tokens: n=1: `4/114` acc, oracle NLL 4.07, n=2: `0/26` acc, oracle NLL 4.222, n=3: `0/4` acc, oracle NLL 3.516.

## Lexical-overlap & copy shortcuts

Base predicted a prompt-copy token in 27/144 items; accuracy when copying = 0.0% (copying never helped). MC gold-in-prompt verified = 0; unigram-prior MC acc = 29.2% (n=144); open unigram top1 = 0.0%.

## Paraphrase (honest negative)

Base span-exact 0.0%, NLL/token 11.56 vs bare prefix 6.418 (inflation 5.14); A/B agreement 1 — template OOD floor, not paraphrase semantics.

## TokenBridgeStore / semantic bridge transfer

Artifact `cortex_v2/semantic_store_16k.pt` (sha `2deb09f5ed14…`, meta {'k': 16, 'fit_tokens': 5000000, 'val_top1_20k': 0.14215}): a stored bigram-style top-k next-token transition table.

| family | eval | result |
|---|---|---|
| open | unseen context | top1=0/144, gold in top16=5/144 |
| cloze_mc | unseen context | acc=26.4% (38/144) vs bigram ref 38.9% |
| paraphrase | wrapper last token | distinct last tokens=1, distinct predictions=1, gold in top16=0.0% |

Honest read: train-only top-16 token transitions: transfers only as a bigram-style prior; literally context-blind on question-wrapped prompts (single last token -> single prediction).

## In-store vs unseen-context vs shuffled memory (episodic store)

No episodic-store memory experiment attached to this JSON; pool-note and bridge controls above are the available honest controls (in-store exact sentence would require a new memory mechanism conditioning; protocol note prepending BM25 vs shuffled vs base showed no retrieval-specific gain).

## Memory-source comparison: in-store vs unseen-context vs shuffled

| condition | open acc | open NLL | MC acc | MC NLL |
|---|---:|---:|---:|---:|
| unseen_context_base_lm | 2.8% | 6.418 | 72.2% | 6.418 |
| same_book_bm25_note | 2.1% | 6.166 | 71.5% | 6.166 |
| shuffled_wrong_book_note | 4.2% | 6.202 | 70.8% | 6.226 |
| oracle_right_context_ceiling | pseudo-NLL 4.082 | 4.082 | 86.1% | 4.082 |

Honest read: deployed BM25 note has 0 answer-bearing recall by protocol (gold + task sentence excluded); BM25 vs shuffled vs base shows no retrieval-specific memory benefit. Oracle right context gives +13.9pp MC headroom (86.1% vs 72.2%); residual both-wrong 18/144 = representation/capacity. TokenBridgeStore transfers to unseen books at 0/144 top-1 open (5/144 top-16) and 0/144 top-16 on paraphrase wrappers: stored token transitions, not semantic context transfer. No episodic in-store store experiment is claimed in this report.

## Headroom summary

| family | base | oracle/headroom | note |
|---|---:|---:|---|
| cloze_open | 2.8% | oracle pseudo-NLL 4.082 vs base 6.418 (gap 2.335) | open-vocab span-exact ceiling far above 2.8% |
| cloze_mc | 72.2% | oracle_context - (+15.28 pp); oracle-answer 100% | 22 context-fixable, 18 both-wrong residual |
| paraphrase | 0.0% | NLL 11.56 | template OOD floor |

## Honest controls / limitations

- frozen task/baseline files read only (sha256 recorded in protocol/meta)
- shuffled-memory wrong-book note control; oracle_context right-suffix ceiling
- paraphrase family reported as template-OOD negative control (0/144 at floor)
- no shared answer pool; gold words unique 144/144

## Reproduce

```bash
cd "C:/Users/User/OneDrive/Desktop/Experiment"
python3.13 diagnose_general_semantics.py --stage analysis
python3.13 diagnose_general_semantics.py --stage evaluate
python3.13 -m unittest tests.test_general_semantics_diagnosis -v
```

