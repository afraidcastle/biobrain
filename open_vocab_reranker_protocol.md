# Open-vocab copy-and-verify reranker — protocol & reproduction (card `t_193af5d9`)

Frozen benchmark files are immutable: suite v1 (`general_semantics_tasks.jsonl` sha256
`d427378d…`) and suite v2 (`general_semantics_v2_tasks.jsonl` sha256 `f90ccbea…`) are read
only, sha-verified before/after every stage. The six frozen v1 books (`pg24/82/121/144/62/165`)
never enter training data or any memory store: train items are mined only from
`corpus_v2/v2_16k/train.bin` (corpus_v2 train split ids are disjoint from the frozen book ids;
asserted in `--stage items`), and the kNN datastore is the existing train-only store
`cortex_v2/session/retrieval_store_16k.pt` (1,517,568 hidden states from `train.bin` only,
sha-checked by `retrieval_readout.load_train_store`). The frozen eval-book episodic store is
used ONLY for wrong-book / LOBO / in-store control feature swaps.

## Pipeline (all in `open_vocab_reranker.py`)

1. **Train items** (`--stage items`, CPU ~30 s): 1,600 natural cloze items mined from raw
   token windows of `train.bin` (237 windows spread across the 45.7M-token train stream;
   260 windows × 2,048 tokens decoded and token-aligned). Same construction rules as the frozen
   builder: lowercase ascii alpha content word (len ≥ 5, not stopword), word begins and ends on
   BPE token boundaries, 1–3 token answer span decoded as `" " + word`, prompt starts at the
   sentence start (previous sentence if fewer than 6 words precede the target), prompt length
   20–180 tokens, gold not present in prompt, contiguous in the train window, boundary-exact
   `encode(prompt+answer) == encode(prompt) + encode(answer)`. Per-word cap 3, per-window cap 12.
   Result: 1,255 one-token / 248 two-token / 97 three-token golds, 1,273 unique gold words.
   Deterministic split by sha256(item_id) → 1,393 train / 207 val items.

2. **Candidate generation** (identical procedure for train and frozen eval items):
   - LM top-K tokens at the answer position from the frozen 16k GELU cortex logits
     (K=3,000 eval; K=2,000 train).
   - Prompt/context token copies (unique tokens, capped 200) and prompt word spans (2–3 tokens,
     valid single lowercase word spans only).
   - Train-corpus n-gram candidates: bigram top-20 + trigram top-48 next tokens (Witten-Bell
     order-3 `TokenNGram` fit on the first 12M `train.bin` tokens) and n-gram greedy 2–3 token
     word continuations for the top word-start tokens.
   - Train-only hidden-state kNN: top-256 cosine neighbours of the last prompt hidden state in
     the 1.5M-row train store; candidate next tokens (top-96 distinct), retrieved 2–3 token word
     continuations reconstructed from `train.bin` at the retrieved positions (up to 32 each).
   - LM continuation multi-token word spans: top 26 LM word-start first tokens, each extended
     with top-4 allowed lower-alpha continuation pieces (train: 16 seeds × 3); top-8 seeds
     greedily extended to 3 tokens. All multi-token spans must decode to `" " + lowercase alpha
     word (len 3–24)`; spans whose first token was not forwarded (no LM prefix logits) are dropped.
   - Candidate set = deduped union; mean 3,159 candidates/item on frozen v1.
   - Train items additionally include the gold span (label required); eval items NEVER receive
     the gold in candidate generation (coverage is measured, not forced).

3. **Features** (55, fixed order `FEATURES`): LM first/total/mean/min/last logprob, first-token
   log rank, first/step margins, argmax flag, greedy-span flag, LM entropy, top logp; train
   unigram/bigram/trigram log-probs, counts and max; kNN first-token mass/count/max-sim/rank,
   span continuation mass/count/max-sim, frame mass/count (`prev == last prompt token`),
   sim gap; context token/span/frame counts, last-distance, prompt word match; type/suffix/length
   features (n_tokens, char length, starts space, alpha/lowercase, content-target shape, digits,
   apostrophe, punctuation, suffixes ing/ed/ly/s/long). Item-level context features (LM entropy,
   top logp, kNN top-1 sim/margin/weight entropy, prompt length, last-token unigram/degree) are
   broadcast across candidates.

4. **Reranker** (`--stage train`, CPU, deterministic seed 20261223): features standardized on
   train-split rows only (clip ±8); listwise cross-entropy per item over subsampled candidate
   sets (≤280 rows: gold + all multi-token candidates + top-25 LM + 60 non-LM 1-token + sampled
   rest). Primary model: MLP 55→64→1 (GELU) = **3,649 params**; logistic ablation = **56 params**.
   Epoch selected on held-out train-val listwise NLL. Cortex frozen (no adapter/weights changed;
   retention ΔNLL = 0 by construction, checkpoint sha verified unchanged); deterministic CPU
   training/eval. Artifact `runs/metal_16k/open_vocab_reranker/reranker.pt` (gitignored).

5. **Evaluation** (`--stage eval`, CPU): frozen suite v1 `cloze_open` (span-exact top-1,
   first-token top-1, NLL/token) + secondary `cloze_mc` accuracy (4 given candidates, no added
   candidates). NLL/token = reranker softmax over the candidate set divided by gold tokens;
   uncovered items fall back to the frozen base-LM per-item NLL/token. Also reported: NLL over
   covered items only and 50/50 mixture with the full-vocab base distribution.
   Controls: base LM restricted to the same candidate set (argmax lm_total_logp, reproduces all
   144 v1 base predictions), shuffled features (feature rows permuted within item), untrained
   null MLP, wrong-book / LOBO / in-store kNN feature swaps from the frozen eval-book episodic
   store (SDR kNN, 128 neighbours; ceiling/control only). Oracle candidate-set ceiling: gold
   span / gold first token coverage; uniform candidate-set NLL `log|C|/n_tokens`.
   Statistics: Wilson CI, book-cluster bootstrap CI (2,000 resamples) for paired top-1 diff and
   per-token NLL delta, exact McNemar vs base/controls, approximate MDE, per-book, 1-token vs
   2–3-token splits, train-unigram-frequency quartiles.

6. **Ablations** (`--stage ablations`, CPU): 48-hidden MLPs retrained on feature cohorts
   (lm_only, lm_type, lm_ngram, no_type, no_knn, type_only, no_ctx) to diagnose the mechanism.

7. **Untuned v2 replication** (`--stage feat-eval-v2 --chunk i/4`, `--stage eval-v2`): same
   candidate/feature constants and the already-trained reranker applied to frozen suite v2
   (432 open / 432 MC, 12 unseen books). v2 is never used for training, standardization or model
   selection; suite v2 sha verified.

## Reproduce

```bash
python3.13 open_vocab_reranker.py --stage items
python3.13 open_vocab_reranker.py --stage feat-eval           # GPU ~110 s incl. load
python3.13 open_vocab_reranker.py --stage retrieval-controls  # GPU/CPU ~20 s
for i in 0 1 2 3 4; do
  python3.13 open_vocab_reranker.py --stage feat-train --chunk $i/5   # GPU ~90–170 s each
done
python3.13 open_vocab_reranker.py --stage train               # CPU ~150 s
python3.13 open_vocab_reranker.py --stage eval                # CPU ~30 s
python3.13 open_vocab_reranker.py --stage ablations           # CPU ~7 min
for i in 0 1 2 3; do
  python3.13 open_vocab_reranker.py --stage feat-eval-v2 --chunk $i/4  # GPU ~45 s each
done
python3.13 open_vocab_reranker.py --stage eval-v2             # CPU ~25 s
python3.13 -m unittest tests.test_open_vocab_reranker -v      # 14 tests, ~6 s
```

Every GPU stage in this card stayed under 180 s wall time (chunk sizes chosen for the 3-minute
cap); the retrieve store is loaded from local disk and the cortex checkpoint is never modified.

## Results summary (see JSON artifacts for full rows/CI)

- **v1 frozen (`open_vocab_reranker_results.json`)**: base 4/144 (2.78%), NLL 6.4178; reranker
  MLP 11/144 (7.64%, Wilson 4.32–13.16), NLL 5.7413 (Δ −0.676, book-bootstrap CI
  [−0.820,−0.521]); paired top-1 gain +4.86pp CI [2.78,6.94]pp; exact McNemar 10 up / 3 down
  p=0.092. Logistic 9/144 (6.25%), NLL 5.824. Controls: base-within-candidates 4/144 (NLL 6.412),
  shuffled 0/144 (NLL 10.60), null 0/144 (NLL 7.87), wrong-book swap 8/144 (NLL 6.081), LOBO
  6/144 (NLL 6.139), in-store swap 40/144 (27.8%, NLL 3.990; ceiling only). Candidate ceiling:
  span 110/144 (76.4%), first-token 138/144 (95.8%); 1-token 110/114, 2–3-token span 0/30
  (first-token 28/30). Splits: one-token 11/114 vs base 4/114; multi-token 0/30; freq quartiles
  Q1 0/37, Q2 1/36, Q3 4/36, Q4 6/35. MC 92/144 vs base 104/144 (3 up/15 down, p=0.0075).
  Ablations: lm_only 4/144 (NLL 6.454), type_only 1/144 (7.171), lm_type 16/144 (5.649),
  no_type 9/144 (6.065), lm_ngram 9/144 (6.045), no_knn 12/144 (5.589), no_ctx 12/144 (5.625).

- **v2 untuned replication (`open_vocab_reranker_v2_results.json`)**: base 13/432 (3.01%), NLL
  6.2114. Primary MLP 18/432 (4.17%) vs base +1.16pp CI [0.23,2.09]pp (McNemar 7 up/2 down
  p=0.180), NLL 5.6738 (Δ −0.538, CI [−0.790,−0.285]). Logistic 25/432 (5.79%, +2.78pp CI
  [0.93,4.63]pp, p=0.0042), NLL 5.712. Base-within-candidates 12/432 (NLL 6.2112), shuffled
  0/432, null 0/432. Coverage span 230/432 (one-token 211/221, multi 19/211), first-token
  401/432; reranker multi-span 2/211. MC: base 290/432, MLP 235/432 (p<0.001), logistic
  272/432 (p=0.057).

- **Interpretation**: modest, replicating open-vocab readout improvement (CI-excluding-0 NLL
  and book-bootstrap top-1 gains on v1 and the untuned v2 replication), driven mainly by a
  learned LM × word-shape/type interaction (lm_only is at base; type_only is near chance;
  lm_type ≥ full). kNN/context/ngram features add little on this suite (in-store kNN swap still
  shows a large ceiling, 40/144). Multi-token word-span candidate coverage is the binding
  ceiling (0/30 v1; 19/211 v2); secondary MC reranking degrades because the reranker overrides
  LM ranking with the content-word type prior when all options are valid words. Not general
  semantics; in-store copy remains memorization.
