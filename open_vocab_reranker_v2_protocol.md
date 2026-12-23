# Open-vocab reranker v2 — multi-token coverage + MC-preserving gate (card `t_88f1a7e8`)

Frozen benchmark files are immutable: suite v1 (`general_semantics_tasks.jsonl` sha256
`d427378d7d3525d5145d4fb91984acab7837e7a4a6f578b94b44c7b19ce0195c`) is the primary
evaluation and suite v2 (`general_semantics_v2_tasks.jsonl` sha256
`f90ccbeaf…`) is read-only blind replication, run **only** if the pre-registered v1 bar is met.
The six frozen v1 books never enter training data or any memory store: train items are mined only
from `corpus_v2/v2_16k/train.bin` (corpus_v2 train ids disjoint from frozen book ids; asserted in
`--stage items`), and the kNN datastore is the existing train-only store
`cortex_v2/session/retrieval_store_16k.pt` (1,517,568 hidden states from `train.bin` only).
The frozen eval-book episodic store is used only for wrong-book / LOBO / in-store control swaps.
Cortex checkpoint `runs/abl_16k_fullkv_gelu_full/best.pt` (sha256 `9ccb5a81…`) is never modified;
checkpoint and frozen task sha are verified before/after every GPU/feature/eval stage, and
retention Δval NLL = 0 by construction (no weights/LoRA changed).

## What changed vs v1 (`t_193af5d9`, commit `8e8f5d0`)

v1 is the only clearing mechanism card for the frozen bar, but its 2–3-token word-span candidate
ceiling was 0/30 on suite v1 (the LM continuation stage forwarded only 26 word-start first tokens)
and the reranker overrode strong LM answers on 4-way `cloze_mc` (104 → 92/144, p=0.0075).

1. **Multi-token span candidate coverage** (`open_vocab_reranker_v2.py`):
   - Same base candidate sources as v1 (LM top-3,000, context copies + prompt word spans, train
     n-gram top-k, train-only kNN next tokens/continuations, context/ngram multi spans).
   - Expanded LM continuation word-span stage: top **512** (eval) / **128** (train) LM word-start
     first-token seeds, each extended with the top **16** (eval) / **8** (train) allowed
     lower-alpha continuation pieces; the top **2** valid `(t1,t2)` prefixes per seed are extended
     with the top **2** third pieces. Only spans decoding to `" " + lowercase alpha word,
     len 3–24` are kept.
   - Multi-token candidates are ranked by LM span logprob and capped at **300 two-token +
     150 three-token** per item (v1 cap 220 total); total pool mean **3,466** candidates/item
     (one-token 110 candidate ceiling unchanged, multi ceiling **8/30** on v1).
   - Five continuation/relative-LM features appended to the v1 55-feature schema (60 total):
     `lm_cont_mean_logp`, `lm_cont_min_logp`, `lm_cont_max_logp`, `lm_total_rel`,
     `lm_total_rel_len`.
2. **MC-preserving abstention gate**: explicit pool-level gate features (`n_candidates`,
   `log_n_candidates`, `frac_type_valid`, `any_type_valid`, `top1_type_valid`,
   `lm_pool_top1_prob`, `lm_pool_margin`, `lm_pool_entropy`, `reranker_top1_prob`,
   `reranker_margin`). The gate reranks only when the pool contains a type-valid span, the pool is
   not all-type-valid (`frac_type_valid < tau_frac`; 4-way MC pools are 100% type-valid words),
   pool-normalised LM confidence is low (`lm_pool_top1_prob < tau_conf`), and the pool is not
   smaller than `tau_min_pool`; otherwise it falls back to the LM argmax over the given pool.
   Thresholds selected on **train-only** items only (see Selection).

## Pipeline & constants (all in `open_vocab_reranker_v2.py`)

- Train items (`--stage items`, CPU): reuse the 1,600 natural cloze items mined only from
  `train.bin` (1,255 one-token / 248 two-token / 97 three-token golds; frozen books disjoint,
  asserted; `runs/metal_16k/open_vocab_reranker_v2/train_items.json`, meta source
  `corpus_v2/v2_16k/train.bin only`). Deterministic split by sha256(item_id) → 1,393 train /
  207 val items.
- Feature extraction (`--stage feat-train --chunk i/16` GPU ~105–123 s each; `--stage feat-eval
  --chunk i/4` ~2 min each; `--stage feat-eval-mc` ~23 s): candidate/feature pipeline identical
  to eval for train and open items; train items include the gold span as label (never added for
  eval candidates), and **all multi-token candidates (up to 450/item) are kept in training rows**
  (row cap 700, deterministic subsample of 1-token negatives) so evaluation never sees unseen
  multi-token negatives.
- Reranker (`--stage train`, CPU): 60 features standardized on train rows (clip ±8); listwise
  cross-entropy per item; MLP 60→64→1 (GELU) **3,969 params** and logistic ablation **61 params**;
  deterministic seed 20261223; epoch selected on the train-only full-pool gate-cal listwise NLL
  (see below). Saved artifact `runs/metal_16k/open_vocab_reranker_v2/reranker.pt` (gitignored).
- Gate calibration caches (train-only, GPU ~15 s + 2×~160 s): `--stage gate-cal --chunk i/2`
  runs full-pool eval-mode features for 96 val-split train items (same eval constants);
  `--stage gate-mc` builds 89 train-only 4-option MC-like pools from those val items using the
  frozen builder's distractor rules applied to each item's 2048-token `train.bin` window
  (content-word distractors, same word length ±1, same token count, boundary exact, prefer
  words following the same left word elsewhere in the window, else random window vocab of the
  gold token length).
- Gate selection (`--stage gate`, CPU ~10 s): grid over `tau_conf ∈ {0.10,0.15,…,0.95}`,
  `tau_min_pool ∈ {2,4,6,8,16,32,64,128}`, `tau_frac ∈ {0.80,0.85,0.90,0.95,0.99,1.0}`;
  admissible = train open-val span-exact accuracy ≥ un-gated reranker accuracy **and** train
  MC-like 4-way accuracy ≥ LM argmax accuracy; select max train open accuracy, then MC accuracy,
  then open rerank coverage, then smaller `tau_min_pool`, larger `tau_conf`, smaller `tau_frac`.
  Selected: **`tau_conf=0.95, tau_min_pool=2, tau_frac=0.95, require_type_valid=1`** (train open
  20/96 = ungated, train MC-like 78/89 = LM argmax, rerank 96/96 open / 0/89 MC-like).
  `runs/metal_16k/open_vocab_reranker_v2/gate.pt` (gitignored).
- Evaluation (`--stage eval`, CPU ~70 s): frozen v1 `cloze_open` (span-exact top-1, first-token
  top-1, NLL/token with uncovered base-LM fallback) and secondary `cloze_mc` with the gate
  (LM argmax fallback). Controls: base LM within candidates, shuffled features, untrained null
  MLP, wrong-book / LOBO / in-store kNN feature swaps from the frozen eval-book episodic store
  (controls only), plus oracle candidate ceiling and 1-token / multi-token / frequency-quartile
  splits. Statistics: Wilson CI, book-cluster bootstrap CI (2,000 resamples) for paired top-1
  diff and per-token NLL delta, exact McNemar vs base and controls, paired MC book bootstrap.
- Multiple seeds/constants: `LM_TOP=3000` (train 2000), `KNN_K=256`, `KNN_TEMP=0.1`,
  `SEED1_EVAL=512` / `SEED1_TRAIN=128`, `CONT_TOP_EVAL=16` / `CONT_TOP_TRAIN=8`, `STAGE2_TOP=2`,
  `CONT3_TOP=2`, `MULTI_CAP_2=300`, `MULTI_CAP_3=150`, `TRAIN_ROWS_CAP=700`.

## Pre-registered bar (v1 primary `cloze_open`, gate reranker)

(a) paired book-bootstrap 95% CI of top-1 gain vs base lower bound > 0;
(b) NLL/token delta vs base CI upper bound < 0;
(c) content-specific: beats shuffled-features, untrained null and wrong-book-swap controls
    (pairwise CIs + exact McNemar + top-1 separation from wrong-book reported);
(d) no `cloze_mc` regression: paired MC acc-diff CI lower bound ≥ −1 item, or non-significant
    exact McNemar;
(e) retention Δval NLL ≤ +0.02.

Bar not met → honest negative, no v2 run.

## Results (JSON `open_vocab_reranker_v2_v1_results.json`)

Frozen v1 sha verified unchanged (`d427378d…`), cortex sha unchanged (`9ccb5a81…`).

- **Candidate ceiling before training**: span-exact covered **118/144 (81.9%)** vs v1 110/144;
  one-token 110/114, **2–3-token 8/30** (v1 0/30; all 8 from `lm_multi`), first-token 138/144
  (95.8%). Mean candidates 3,466.1 (450 multi). Multi coverage uses 512 LM word-start seeds
  with top-16 continuation pieces and top-2×2 second/third pieces, cap 300/150 by LM logprob.
- **Primary gate reranker (MLP 60→64→1, 3,969 params)**: span-exact **14/144 = 9.72%**
  (Wilson [5.88,15.66]), first-token 14, NLL/token **5.6392** (Δ **−0.7786**, book-bootstrap CI
  **[−0.9770,−0.5778]**); paired top-1 gain **+6.94pp CI [3.47,10.42]pp**; exact McNemar vs base
  11 up / 1 down **p=0.0063**. Logistic 15/144 (10.42%, NLL 5.7254, Δ −0.6923 CI
  [−0.8380,−0.5379], McNemar p=0.0074).
- **Gate behaviour on v1**: gate reranked 144/144 open items (all open pools contain type-invalid
  candidates and have `lm_pool_top1_prob < 0.95` / `frac_type_valid < 0.95`), and abstained on
  **144/144** `cloze_mc` items (all 4-option pools are 100% type-valid words → LM argmax
  fallback). **MC = 104/144 (72.22%), diff 0 items, CI [0,0], McNemar p=1.0** — target met;
  un-gated v2 reranker on MC is 95/144 (3 up/12 down, p=0.035) vs base 104.
- **Controls (same gate)**: base LM within candidates 4/144 (NLL 6.4413), shuffled features
  1/144 (NLL 9.4036), untrained null 0/144 (7.7317), wrong-book kNN swap **15/144** (NLL
  5.7015), LOBO swap 13/144 (5.6941), in-store swap 86/144 (3.3703; ceiling only).
  vs shuffled: +13 items, McNemar p=0.0010, NLL CI [−4.454,−3.011]; vs null: +14, p=0.0001,
  NLL CI [−2.562,−1.609]; **vs wrong-book: top-1 −1 item (14 vs 15, flips 2 up/3 down, McNemar
  p=1.0 NS), NLL Δ −0.0623 CI [−0.0906,−0.0229] (significantly better NLL/token)**.
- **Splits**: one-token 14/114 vs base 4/114; multi-token **0/30** vs candidate ceiling 8/30
  (the reranker still predicts zero multi-token spans exactly; it is conservative with
  multi-token candidates and all its wins are 1-token); frequency quartiles Q1 0/37, Q2 1/36,
  Q3 5/36, Q4 8/35.
- **Bar audit**: (a) top-1 CI lower > 0 **PASS**; (b) NLL CI upper < 0 **PASS**; (c) content-
  specific beats shuffled/null **PASS**, beats wrong-book top-1 point estimate **FAIL** (15 vs
  14; NLL significantly better, top-1 separation NS); (d) MC no regression **PASS** (0 items);
  (e) retention ΔNLL 0.0 **PASS**.
- **Verdict**: **honest negative on the strict pre-registered bar** because (c) is not met on the
  wrong-book top-1 control (one-item reversal within noise; NLL/token is significantly better
  than wrong-book). Per the pre-registration, **suite v2 replication was NOT run** and no v2
  result artifact exists. Positive findings: the MC-preserving gate holds at 104/144 exactly,
  multi-token candidate coverage rose from 0/30 to 8/30, and the gated reranker improves frozen
  v1 open span-exact 4→14/144 (CI-excluding-0) and NLL/token (CI-excluding-0), but the
  multi-token candidates are not yet converted into any exact multi-token wins, and top-1
  content specificity vs wrong-book kNN feature swap is not established.

## Reproduce

```bash
python3.13 open_vocab_reranker_v2.py --stage items
python3.13 open_vocab_reranker_v2.py --stage gate-cal --chunk 0/2   # train-only full-pool val
python3.13 open_vocab_reranker_v2.py --stage gate-cal --chunk 1/2
for i in $(seq 0 15); do
  python3.13 open_vocab_reranker_v2.py --stage feat-train --chunk $i/16  # GPU ~105–123 s each
done
python3.13 open_vocab_reranker_v2.py --stage feat-eval --chunk 0/4  # GPU ~2 min each
python3.13 open_vocab_reranker_v2.py --stage feat-eval --chunk 1/4
python3.13 open_vocab_reranker_v2.py --stage feat-eval --chunk 2/4
python3.13 open_vocab_reranker_v2.py --stage feat-eval --chunk 3/4
python3.13 open_vocab_reranker_v2.py --stage feat-eval-mc
python3.13 open_vocab_reranker_v2.py --stage retrieval-controls
python3.13 open_vocab_reranker_v2.py --stage gate-mc
python3.13 open_vocab_reranker_v2.py --stage train            # CPU ~4.8 min (both models)
python3.13 open_vocab_reranker_v2.py --stage gate             # CPU ~10 s
python3.13 open_vocab_reranker_v2.py --stage eval             # CPU ~70 s
python3.13 -m unittest tests.test_open_vocab_reranker_v2 -v
```

Every local GPU stage stayed under the 180 s laptop cap (chunk sizes chosen for the 3-minute
cap); no suite-v2 stage was run because the v1 bar was not met. Caches/artifacts under
`runs/metal_16k/open_vocab_reranker_v2/` are gitignored.
