# Retrieval-conditioned readout over a train-only context datastore — protocol (card t_60cbbe85)

Pre-registered protocol for the unseen-context readout experiment on the frozen general-semantics
suite v1 (`general_semantics_tasks.jsonl`, sha256 `d427378d…`; never mutated).

## Question

Can the frozen 16k GELU cortex (33.7M, `runs/abl_16k_fullkv_gelu_full/best.pt`) use a
retrieval-conditioned readout over a **train-only** context datastore to beat the base LM on
contexts **not in the store** (six unseen Gutenberg books), with a content-specific gain that
survives shuffled-target / wrong-book / null-memory controls?

## Levers tried previously on this suite (all null for unseen context)

- open-vocab memory-token bank (generic soft-prefix, controls match);
- semantic-memory v2 (63,232-row hidden-state store, probability-space kNN, top-16, static λ +
  logistic gate: no gain on held-out val either; in-store readout reached 99.3% MC = memorisation);
- natural-trace retention-safe LoRA consolidation (flat top-1; generic NLL shift matched by
  shuffled/replay controls).

## Mechanism (new)

1. **Train-only datastore** — `retrieval_readout.py --stage store`:
   - 6,144 evenly spaced 256-token blocks of `corpus_v2/v2_16k/train.bin` ONLY (1,517,568 rows).
   - Key = frozen-cortex final hidden state at each position (unnormalised fp16); value = the next
     token observed in the training stream; provenance = block index. The six frozen eval books
     never enter the store or any training data.
   - Two key modes: `cos` (l2-normalised hidden state) and `white` (per-dimension standardised
     with store-row mean/sd, then l2-normalised). mu/sd are fitted on store rows only.
2. **Large-store probability-space kNN readout** — top-1024 cosine neighbours:
   `p_knn(y) = Σ_j softmax_j(sim_j / T) · 1[value_j = y]`, `p_mix = (1-λ) p_base + λ p_knn`.
3. **Calibration on held-out `val.bin` only** (never the frozen suite):
   - 20 evenly spaced val blocks (10 calib / 10 check), 208 positions per block (stride 2) →
     1,040 calib + 1,040 check positions.
   - Grid: T ∈ {0.02, 0.05, 0.1, 0.2, 0.5} × λ ∈ {0.02, 0.05, 0.1, 0.2, 0.3, 0.5}, selected on the
     calib half; primary key mode = lower gate check-half NLL.
   - Learned readout head: logistic gate λ(f) = 0.9·σ(w·z + b) over 12 retrieval/base features
     (`top1_sim`, `mean64_sim`, sim margins, `knn_entropy`, `knn_top1_prob`, `knn_mass_on_base_argmax`,
     `base_entropy`, `base_top1_prob`, `argmax_agree`, lexical `frame_mass`, `top1_frame_match`),
     L2-regularised on weights (0.5), fit on the calib half only, checked on the check half.
   - A high-power held-out diagnostic (`--stage valdiag`, 24 blocks × 208 = 4,992 positions,
     calib/check 2,496 each) measures whether the readout generalises on in-distribution unseen
     text at all; the frozen-suite verdict does **not** depend on it.
4. **Evaluation on the frozen suite** (`--stage suite`): cloze_open, cloze_mc, paraphrase (negative
   control). Conditions: base (λ=0), train-store static mix and calibrated gate for both key modes,
   shuffled targets (same keys/sims, values permuted), null uniform memory (`p_knn ≡ 1/V`).
   Oracle ceiling (`--stage instore`): probability-space kNN readout over the frozen diagnostic SDR
   store of all six unseen books (865,754 rows): in-store, leave-one-book-out (wrong-book), and
   shuffled targets — ceiling comparison only, never the claimed mechanism.
5. **No retention risk**: no cortex weight or adapter is modified; the readout is frozen-cortex
   inference plus a small gate fitted on `val.bin` only. Retention ΔNLL = 0.0 by construction;
   checkpoint and task shas verified before/after every stage.

## Statistics reported

Top-1 / span-exact accuracy, first-token accuracy (open), Wilson CI, exact McNemar vs base,
2,000-resample book-cluster bootstrap CI for paired accuracy difference and NLL/token delta,
approximate MDE, per-task NLL win/loss/median, per-book table, and per-block breakdowns
(answer token length 1 vs 2–3; train-frequency quartile computed on the train unigram counts of
`diagnose_general_semantics.train_unigram_counts`). Content specificity is declared only when the
condition beats **both** shuffled-target and null-memory controls with cluster-bootstrap CI
excluding 0.

## Pre-registered success criteria

1. Unseen-context (train-only store) top-1 gain over base with bootstrap CI excluding 0, on
   cloze_open (span/first-token) or cloze_mc.
2. Unseen-context NLL/token gain over base with CI excluding 0.
3. Content-specific: the gain also beats shuffled-target **and** null-memory controls with CI
   excluding 0.
4. Retention unchanged (checkpoint/tasks shas unchanged, val NLL Δ = 0).

An honest negative is an acceptable outcome and must be reported as such; in-store oracle numbers
are memorisation and are never reported as unseen-context generalisation.

## Reproduce

```bash
cd "C:/Users/User/OneDrive/Desktop/Experiment"
python3.13 retrieval_readout.py --stage store --blocks 6144       # ~62 s GPU
python3.13 retrieval_readout.py --stage valdiag --val-blocks 24 --stride 1 --chunk 64
python3.13 retrieval_readout.py --stage suite                     # ~85 s GPU incl. calibration
python3.13 retrieval_readout.py --stage instore                   # ~50 s GPU
python3.13 retrieval_readout.py --stage report
python3.13 -m unittest tests.test_retrieval_readout -q
```
