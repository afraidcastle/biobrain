# Data/supervision ceiling pilots — multi-token heads + GPT-2 distillation (t_a61c83cc)

- Created: 2026-12-23T10:21:01Z
- Protocol: `data_supervision_pilots_protocol.md`
- Frozen suite v1 sha256: `d427378d7d3525d5145d4fb91984acab7837e7a4a6f578b94b44c7b19ce0195c` (verified before/after: True)
- Verdicts: **Arm A (MTP): honest_negative_not_cleared**; **Arm B (distill): honest_negative_not_cleared**; any bar cleared: False
- Suite v2: not evaluated; blind replication ruler; no v1 bar cleared
- Scope: teacher-generated instruction/QA augmentation NOT implemented by pre-registered scope decision (raw-prose cloze primary; template-leakage risk; distillation tests supervision per token directly)
- Retention: guarded full fine-tune: val.bin ΔNLL <= +0.02 required; rollback on failure; replay = NTP CE on 100% train windows + L2-SP anchor 1e-3

## Base reproduction (merged base = best.pt + sleep_lora.pt)

```json
{
 "cloze_open": {
  "correct": 4,
  "n": 144,
  "mean_nll_per_token": 6.4178,
  "reference": {
   "n": 144,
   "correct": 4,
   "mean_nll_per_token": 6.4178
  },
  "ok": true
 },
 "cloze_mc": {
  "correct": 104,
  "n": 144,
  "reference": {
   "n": 144,
   "correct": 104,
   "mean_nll_per_token": 6.4178
  },
  "ok": true
 },
 "paraphrase": {
  "correct": 0,
  "n": 144,
  "mean_nll_per_token": 11.5577,
  "reference": {
   "n": 144,
   "correct": 0,
   "mean_nll_per_token": 11.5577
  },
  "ok": true
 },
 "lm_block": {
  "bpb": 1.3507,
  "top1": 0.3295,
  "reference": {
   "n_blocks": 12,
   "bpb": 1.3507,
   "top1": 0.3295
  },
  "ok": true
 }
}
```

## Training (train-only 1,000×16 window stream, retention-guarded fine-tune)

| condition | steps | tokens | seconds | tok/s | added params | lr | status |
|---|---|---|---|---|---|---|---|
| ft_ntp | 1000/1000 | 4096000 | 155.64 | 26317.9 | 0 | 3e-05 | completed |
| ft_ntp_short | 878/878 | 3596288 | 136.45 | 26355.7 | 0 | 3e-05 | completed |
| ft_mtp | 1000/1000 | 4096000 | 226.2 | 18107.9 | 525312 | 3e-05 | completed |
| ft_distill | 1000/1000 | 4096000 | 216.95 | 18879.9 | 0 | 3e-05 | completed |
| ft_distill_shuffled | 1000/1000 | 4096000 | 217.22 | 18856.0 | 0 | 3e-05 | completed |
| ft_distill_blank | 1000/1000 | 4096000 | 215.85 | 18976.1 | 0 | 3e-05 | completed |

- Probe step times: NTP 0.17298 s, MTP 0.19685 s (slowdown 1.138×); equal-wall-clock control `ft_ntp_short` = 878 steps (3596288 tokens).

## Retention guard (exact trainer val grid, 1,474,560 tokens)

- base val NLL: 3.619607
| condition | val NLL | ΔNLL vs base | accepted |
|---|---|---|---|
| ft_distill | 3.627073 | 0.007466 | True |
| ft_distill_blank | 3.688781 | 0.069174 | False |
| ft_distill_shuffled | 3.884983 | 0.265376 | False |
| ft_mtp | 3.625992 | 0.006385 | True |
| ft_ntp | 3.620472 | 0.000865 | True |
| ft_ntp_short | 3.624681 | 0.005074 | True |

## Data hygiene / leakage

- book-id overlap corpus_v2 vs v1/v2: `[]`
- 16-token shingle overlap of all 16000 training windows vs v1+v2 books: **0/3856000 = 0.0** (windows with any match: 0; 4 contaminated windows rejected and redrawn at sampling)
- teacher-target alignment coverage: aligned 0.9442, kept 0.7583 of positions; mean matched top-32 mass 0.7966

## Pre-registered bars

### arm_a (honest_negative_not_cleared)
- open_top1_ci_excl_0: False
- open_nll_ci_excl_0: False
- retention_ok: True
- retention_delta_val_nll: 0.006385
- nll_better_than_ft_ntp: True
- nll_better_than_ft_ntp_short: True
- all: False

### arm_b (honest_negative_not_cleared)
- open_top1_ci_excl_0: False
- open_nll_ci_excl_0: False
- retention_ok: True
- retention_delta_val_nll: 0.007466
- nll_better_than_ft_ntp: True
- nll_better_than_ft_distill_shuffled: False
- nll_better_than_ft_distill_blank: False
- all: False

## Frozen suite v1 — per family / condition

### cloze_open

| condition | n | acc | Wilson | nll/tok | vs base acc CI | vs base nll CI | McNemar p |
|---|---|---|---|---|---|---|---|
| base | 144 | 0.0278 | [0.0109, 0.0692] | 6.4178 | - | - | - |
| ft_ntp | 144 | 0.0139 | [0.0038, 0.0492] | 6.4334 | [-0.02778, 0.0] | [-0.1012, 0.12187] | 0.5 |
| ft_ntp_short | 144 | 0.0278 | [0.0109, 0.0692] | 6.4539 | [0.0, 0.0] | [-0.09526, 0.15257] | 1.0 |
| ft_mtp | 144 | 0.0139 | [0.0038, 0.0492] | 6.3814 | [-0.02778, 0.0] | [-0.17207, 0.08894] | 0.5 |
| ft_distill | 144 | 0.0139 | [0.0038, 0.0492] | 6.3004 | [-0.02778, 0.0] | [-0.31472, 0.05732] | 0.5 |

### cloze_mc

| condition | n | acc | Wilson | nll/tok | vs base acc CI | vs base nll CI | McNemar p |
|---|---|---|---|---|---|---|---|
| base | 144 | 0.7222 | [0.644, 0.7889] | 6.4178 | - | - | - |
| ft_ntp | 144 | 0.7014 | [0.6222, 0.7701] | 6.4334 | [-0.03472, -0.00694] | [-0.1012, 0.12187] | 0.4531 |
| ft_ntp_short | 144 | 0.7222 | [0.644, 0.7889] | 6.4539 | [-0.02083, 0.02083] | [-0.09526, 0.15257] | 1.0 |
| ft_mtp | 144 | 0.7153 | [0.6367, 0.7826] | 6.3814 | [-0.02083, 0.0] | [-0.17207, 0.08894] | 1.0 |
| ft_distill | 144 | 0.7083 | [0.6295, 0.7764] | 6.3004 | [-0.03472, 0.01389] | [-0.31472, 0.05732] | 0.6875 |

### paraphrase

| condition | n | acc | Wilson | nll/tok | vs base acc CI | vs base nll CI | McNemar p |
|---|---|---|---|---|---|---|---|
| base | 144 | 0.0 | [0.0, 0.026] | 11.5577 | - | - | - |
| ft_ntp | 144 | 0.0 | [0.0, 0.026] | 11.264 | [0.0, 0.0] | [-0.46117, -0.14531] | 1.0 |
| ft_ntp_short | 144 | 0.0 | [0.0, 0.026] | 11.4446 | [0.0, 0.0] | [-0.26728, 0.02276] | 1.0 |
| ft_mtp | 144 | 0.0 | [0.0, 0.026] | 11.4132 | [0.0, 0.0] | [-0.36643, 0.02451] | 1.0 |
| ft_distill | 144 | 0.0 | [0.0, 0.026] | 11.6568 | [0.0, 0.0] | [-0.10579, 0.27187] | 1.0 |

### lm_block

| condition | bpb | nll/tok | top1 | Δbpb vs base |
|---|---|---|---|---|
| base | 1.3507 | 3.6342 | 0.3295 | - |
| ft_ntp | 1.3499 | 3.6322 | 0.3308 | -0.00087 |
| ft_ntp_short | 1.3514 | 3.6361 | 0.3323 | 0.00064 |
| ft_mtp | 1.3518 | 3.6373 | 0.3282 | 0.00109 |
| ft_distill | 1.3594 | 3.6577 | 0.32 | 0.00874 |

## Content/supervision specificity (primary vs controls, cloze_open)

| primary | control | acc diff CI | nll diff CI | McNemar p |
|---|---|---|---|---|
| ft_mtp | ft_ntp | [0.0, 0.0] | [-0.09923, -0.00292] | 1.0 |
| ft_mtp | ft_ntp_short | [-0.02778, 0.0] | [-0.11369, -0.03293] | 0.5 |
| ft_distill | ft_ntp | [0.0, 0.0] | [-0.26522, -0.01403] | 1.0 |

## cloze_open strata (ft_mtp)

```json
{
 "answer_length": {
  "1": {
   "n": 114,
   "acc": 0.0175,
   "mean_nll_per_token": 6.6035,
   "base_acc": 0.0351,
   "base_nll": 6.6664
  },
  "2-3": {
   "n": 30,
   "acc": 0.0,
   "mean_nll_per_token": 5.5375,
   "base_acc": 0.0,
   "base_nll": 5.4729
  }
 },
 "freq_quartile": {
  "Q1": {
   "n": 36,
   "acc": 0.0,
   "mean_nll_per_token": 7.7068,
   "base_acc": 0.0
  },
  "Q2": {
   "n": 36,
   "acc": 0.0,
   "mean_nll_per_token": 6.8789,
   "base_acc": 0.0278
  },
  "Q3": {
   "n": 36,
   "acc": 0.0278,
   "mean_nll_per_token": 5.8166,
   "base_acc": 0.0556
  },
  "Q4": {
   "n": 36,
   "acc": 0.0278,
   "mean_nll_per_token": 5.1235,
   "base_acc": 0.0278
  }
 }
}
```

## cloze_open strata (ft_distill)

```json
{
 "answer_length": {
  "1": {
   "n": 114,
   "acc": 0.0175,
   "mean_nll_per_token": 6.5008,
   "base_acc": 0.0351,
   "base_nll": 6.6664
  },
  "2-3": {
   "n": 30,
   "acc": 0.0,
   "mean_nll_per_token": 5.5389,
   "base_acc": 0.0,
   "base_nll": 5.4729
  }
 },
 "freq_quartile": {
  "Q1": {
   "n": 36,
   "acc": 0.0,
   "mean_nll_per_token": 7.7416,
   "base_acc": 0.0
  },
  "Q2": {
   "n": 36,
   "acc": 0.0,
   "mean_nll_per_token": 6.7156,
   "base_acc": 0.0278
  },
  "Q3": {
   "n": 36,
   "acc": 0.0278,
   "mean_nll_per_token": 5.7637,
   "base_acc": 0.0556
  },
  "Q4": {
   "n": 36,
   "acc": 0.0278,
   "mean_nll_per_token": 4.9807,
   "base_acc": 0.0278
  }
 }
}
```

## Teacher provenance

```json
{
 "model_id": "gpt2",
 "family": "GPT-2 124M (OpenAI)",
 "params": 124439808,
 "config": {
  "n_layer": 12,
  "n_embd": 768,
  "n_head": 12,
  "vocab_size": 50257,
  "n_positions": 1024
 },
 "local_files_only": true,
 "revision": "main",
 "snapshot": "607a30d783dfa663caf39e06633721c8d4cfcd7e",
 "license": "MIT (HF model card gpt2; OpenAI GPT-2 modified MIT release)",
 "prompt_templates": null,
 "sampling": null,
 "use": "next-token top-k logits on train-only text only; no generated text"
}
```

