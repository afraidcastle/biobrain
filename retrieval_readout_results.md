# Retrieval-conditioned readout over a train-only context datastore — results (card t_60cbbe85)

Frozen suite v1 tasks sha256 `d427378d7d3525d5145d4fb91984acab7837e7a4a6f578b94b44c7b19ce0195c` (unchanged). Cortex `runs/abl_16k_fullkv_gelu_full/best.pt` sha256 `9ccb5a81e3145821…` (34220544 params, frozen, sleep LoRA loaded=True).

## Verdict

HONEST NEGATIVE: no unseen-context top-1 gain (MC 104/144 = 72.2% flat, open 4/144 flat, 0-2 flips, CIs include 0); a tiny mean NLL shift exists vs base (CI excludes 0 in white/cos static+gate) but it is outlier-driven (median per-task NLL worsens) and NOT content-specific: the uniform-null control matches it within CI. In-distribution held-out val.bin shows only a small content-specific NLL gain (+0.017 nats/token) with no top-1 gain and no content-word-slice gain; the in-store oracle readout reaches 99.3% MC / 77.8-90.3% open first-token while wrong-book LOBO and shuffled controls add nothing significant.

## Mechanism

- Train-only datastore: `1517568` rows of frozen-cortex hidden states at `corpus_v2/v2_16k/train.bin` positions (6144 blocks x 247 rows); values = observed next token. The six eval books never enter the store.
- Readout: `p_mix = (1-lam) p_base + lam p_knn` over top-1024 cosine neighbours (`cos` = l2-normalised hidden states, `white` = per-dimension standardised then l2-normalised; mu/sd fitted on store rows only).
- Calibrated on held-out `val.bin` blocks only: temperature x static lambda grid on the first half, logistic gate on 12 retrieval/base features fit on the first half and checked on the second half. Selected: key mode `white`, T=0.1, lam=0.05.

### Frozen-suite conditions (cloze_open == cloze_mc prompts; NLL per token; CIs are 2000-resample book-cluster bootstrap)

| family | condition | acc (k/n) | first-tok | NLL/tok | flips +/- | McNemar p | acc diff CI | dNLL CI |
|---|---|---|---|---|---|---|---|---|
| cloze_open | base_no_memory | 0.0278 (4/144) | 0.0278 | 6.4178 | 0/0 | 1.0 | [0.0, 0.0] | 0.0 [0.0, 0.0] |
| cloze_open | knn_static_white | 0.0278 (4/144) | 0.0278 | 6.3620 | 0/0 | 1.0 | [0.0, 0.0] | -0.0557 [-0.1111, -0.0021] |
| cloze_open | knn_gate_white | 0.0278 (4/144) | 0.0278 | 6.3617 | 0/0 | 1.0 | [0.0, 0.0] | -0.0561 [-0.1115, -0.0025] |
| cloze_open | knn_static_cos | 0.0278 (4/144) | 0.0278 | 6.3656 | 0/0 | 1.0 | [0.0, 0.0] | -0.0521 [-0.0966, -0.0061] |
| cloze_open | knn_gate_cos | 0.0278 (4/144) | 0.0278 | 6.3651 | 0/0 | 1.0 | [0.0, 0.0] | -0.0527 [-0.0972, -0.0069] |
| cloze_open | shuffled_targets_static | 0.0278 (4/144) | 0.0278 | 6.4462 | 0/0 | 1.0 | [0.0, 0.0] | 0.0285 [0.0196, 0.0361] |
| cloze_open | shuffled_targets_gate | 0.0278 (4/144) | 0.0278 | 6.4464 | 0/0 | 1.0 | [0.0, 0.0] | 0.0286 [0.0197, 0.0361] |
| cloze_open | null_uniform_static | 0.0278 (4/144) | 0.0278 | 6.3953 | 0/0 | 1.0 | [0.0, 0.0] | -0.0224 [-0.0709, 0.013] |
| cloze_open | null_uniform_gate | 0.0278 (4/144) | 0.0278 | 6.3967 | 0/0 | 1.0 | [0.0, 0.0] | -0.021 [-0.0662, 0.012] |
| cloze_mc | base_no_memory | 0.7222 (104/144) |  | 6.4178 | 0/0 | 1.0 | [0.0, 0.0] | 0.0 [0.0, 0.0] |
| cloze_mc | knn_static_white | 0.7222 (104/144) |  | 6.3620 | 0/0 | 1.0 | [0.0, 0.0] | -0.0557 [-0.1111, -0.0021] |
| cloze_mc | knn_gate_white | 0.7222 (104/144) |  | 6.3617 | 0/0 | 1.0 | [0.0, 0.0] | -0.0561 [-0.1115, -0.0025] |
| cloze_mc | knn_static_cos | 0.7361 (106/144) |  | 6.3656 | 2/0 | 0.5 | [0.0, 0.0278] | -0.0521 [-0.0966, -0.0061] |
| cloze_mc | knn_gate_cos | 0.7361 (106/144) |  | 6.3651 | 2/0 | 0.5 | [0.0, 0.0278] | -0.0527 [-0.0972, -0.0069] |
| cloze_mc | shuffled_targets_static | 0.7222 (104/144) |  | 6.4462 | 0/0 | 1.0 | [0.0, 0.0] | 0.0285 [0.0196, 0.0361] |
| cloze_mc | shuffled_targets_gate | 0.7222 (104/144) |  | 6.4464 | 0/0 | 1.0 | [0.0, 0.0] | 0.0286 [0.0197, 0.0361] |
| cloze_mc | null_uniform_static | 0.7222 (104/144) |  | 6.3953 | 0/0 | 1.0 | [0.0, 0.0] | -0.0224 [-0.0709, 0.013] |
| cloze_mc | null_uniform_gate | 0.7222 (104/144) |  | 6.3967 | 0/0 | 1.0 | [0.0, 0.0] | -0.021 [-0.0662, 0.012] |
| paraphrase | base_no_memory | 0.0000 (0/144) | 0.0000 | 11.5577 | 0/0 | 1.0 | [0.0, 0.0] | 0.0 [0.0, 0.0] |
| paraphrase | knn_static_white | 0.0000 (0/144) | 0.0000 | 11.5973 | 0/0 | 1.0 | [0.0, 0.0] | 0.0396 [0.0317, 0.0446] |
| paraphrase | knn_gate_white | 0.0000 (0/144) | 0.0000 | 11.5990 | 0/0 | 1.0 | [0.0, 0.0] | 0.0413 [0.0328, 0.0469] |
| paraphrase | knn_static_cos | 0.0000 (0/144) | 0.0000 | 11.5954 | 0/0 | 1.0 | [0.0, 0.0] | 0.0377 [0.026, 0.0446] |
| paraphrase | knn_gate_cos | 0.0000 (0/144) | 0.0000 | 11.5965 | 0/0 | 1.0 | [0.0, 0.0] | 0.0388 [0.0267, 0.0461] |
| paraphrase | shuffled_targets_static | 0.0000 (0/144) | 0.0000 | 11.3570 | 0/0 | 1.0 | [0.0, 0.0] | -0.2007 [-0.3954, -0.0216] |
| paraphrase | shuffled_targets_gate | 0.0000 (0/144) | 0.0000 | 11.3563 | 0/0 | 1.0 | [0.0, 0.0] | -0.2013 [-0.3969, -0.0214] |
| paraphrase | null_uniform_static | 0.0000 (0/144) | 0.0000 | 10.5486 | 0/0 | 1.0 | [0.0, 0.0] | -1.0091 [-1.1218, -0.9193] |
| paraphrase | null_uniform_gate | 0.0000 (0/144) | 0.0000 | 10.5704 | 0/0 | 1.0 | [0.0, 0.0] | -0.9873 [-1.095, -0.9011] |

### Per-block breakdowns (primary gate condition, cloze_open / cloze_mc)

- **cloze_open**: answer tokens 1: acc 0.0351 nll 6.5912; 2-3: acc 0.0 nll 5.4895
  - train-freq quartiles: Q1: acc 0.0 nll 7.6439; Q2: acc 0.0278 nll 6.764; Q3: acc 0.0556 nll 5.7613; Q4: acc 0.0278 nll 5.2776

- **cloze_mc**: answer tokens 1: acc 0.7368 nll 6.5912; 2-3: acc 0.6667 nll 5.4895
  - train-freq quartiles: Q1: acc 0.6111 nll 7.6439; Q2: acc 0.6944 nll 6.764; Q3: acc 0.75 nll 5.7613; Q4: acc 0.8333 nll 5.2776

### Held-out val.bin diagnostic (in-distribution unseen text; check half, 2,496 positions)

- base NLL 3.35427 acc 0.36098 -> gate NLL 3.33713 (dNLL 0.01715 CI [0.00552, 0.03151], dacc -0.0008 CI [-0.00321, 0.0012]); static dNLL CI [0.00576, 0.02704].
- shuffled-target NLL 3.38998; null-uniform NLL 3.38894 (both worse than base: content-specific vs controls on val).
- content-word gold slice (n=325): base NLL 6.0928, gate dNLL 0.01888 CI [-0.00587, 0.05194] (not significant).

### Oracle ceiling only (frozen SDR episodic store of all six unseen books; 865,754 rows, K=64, T=0.05)

| condition | MC acc lam0.1 | MC acc lam0.5 | open first-tok lam0.5 | open span lam0.5 | open NLL lam0.5 |
|---|---|---|---|---|---|
| in_store | 0.9931 (flips 39/0) | 0.9931 | 0.7778 | 0.7014 | 1.47706 |
| lobo | 0.7431 (flips 3/0) | 0.7361 | 0.0278 | 0.0278 | 6.73811 |
| shuffled_targets | 0.7222 (flips 0/0) | 0.7222 | 0.0069 | 0.0069 | 7.03146 |

Reading: in-store oracle kNN readout reproduces the known ceiling (MC 99.3%); LOBO from five other unseen books gives +3 MC flips (p=0.25) with no NLL CI gain and open-vocab flat at base; shuffled targets are worse.

## Success criteria checklist (pre-registered)

- unseen_context_top1_gain_ci: **FAIL** — {"cloze_open:knn_static_white": false, "cloze_open:knn_gate_white": false, "cloze_open:knn_static_cos": false, "cloze_open:knn_gate_cos": false, "cloze_mc:knn_static_white": false, "cloze_mc:knn_gate_white": false, "cloze_mc:knn_static_cos": false, "cloze_mc:knn_gate_cos": false}
- unseen_context_nll_gain_ci: **PASS** — {"cloze_open:knn_static_white": true, "cloze_open:knn_gate_white": true, "cloze_mc:knn_static_white": true, "cloze_mc:knn_gate_white": true}
- content_specific_acc: **FAIL** — {"cloze_open:knn_static_white": false, "cloze_open:knn_gate_white": false, "cloze_mc:knn_static_white": false, "cloze_mc:knn_gate_white": false}
- content_specific_nll: **FAIL** — {"cloze_open:knn_static_white": false, "cloze_open:knn_gate_white": false, "cloze_mc:knn_static_white": false, "cloze_mc:knn_gate_white": false}
- retention: **PASS** — No adapter or cortex weight was modified (readout is frozen-cortex inference + a small logistic gate fit on val.bin only), so held-out val NLL delta is 0.0 by construction.

## Reproduce
```bash
cd "C:/Users/User/OneDrive/Desktop/Experiment"
python3.13 retrieval_readout.py --stage store --blocks 6144      # ~62 s GPU; artifact cortex_v2/session/retrieval_store_16k.pt (gitignored)
python3.13 retrieval_readout.py --stage valdiag --val-blocks 24 --stride 1 --chunk 64
python3.13 retrieval_readout.py --stage suite
python3.13 retrieval_readout.py --stage instore
python3.13 retrieval_readout.py --stage report
python3.13 -m unittest tests.test_retrieval_readout -q
```

