# Meta-learning pilot results — episodic first-order MAML readout head (t_ee4b5ba4)

- Created: 2026-12-23T09:05:11Z
- Protocol: `meta_learning_pilot_protocol.md`
- Frozen suite v1 sha256: `d427378d7d3525d5145d4fb91984acab7837e7a4a6f578b94b44c7b19ce0195c` (verified before/after)
- Verdict: **honest_negative_not_cleared**
- Conditions evaluated: base, blank_support, meta, random_init, shuffled_support, static, wrong_support
- Suite v2: not evaluated; blind replication ruler; v1 bar not cleared
- Retention: no cortex weights changed; head is query-time only; val.bin dNLL=0.0
- lm_block: unchanged by construction (head query-last only); base BPB 1.3507 / top-1 32.95%
- Arm B: learned consolidation rule (Reptile/MAML-LoRA) not implemented in this pilot card

## Training (train-only episodes, internal-val books held out)

| mode | params | lr_inner | outer_lr | epochs | base val NLL/top1 | final val NLL/top1 | head sha |
|---|---|---|---|---|---|---|---|
| meta | 262656 | 0.02 | 0.0003 | 3 | 6.224 / 0.05 | 5.617390136420727 / 0.12857142857142856 | 5d652b7b0140 |
| static | 262656 | 0.02 | 0.0003 | 3 | 6.224 / 0.05 | 5.407789115474692 / 0.15 | d4108244d1fc |

Inner-lr diagnostics on train-only internal-val episodes (`probe-lr`):

| lr | support NLL before | after | reduction | rms dA move |
|---|---|---|---|---|
| 0.02 | 3.4758 | 1.8546 | 1.6212 | 0.000614 |
| 0.05 | 3.4758 | 0.9055 | 2.5702 | 0.001299 |
| 0.2 | 3.4758 | 13.8789 | -10.4032 | 0.006098 |
| 1.0 | 3.4758 | 128.4717 | -124.996 | 0.04703 |

Selected `lr_inner = 0.02` by the pre-registered rule.

## Data hygiene / leakage

- book-id overlap corpus_v2 vs v1/v2: `[]`
- 16-token shingle overlap of train episodes vs v1+v2 books: **0/55716 = 0.0**
- holdout internal train books: 20; train/val episodes: 1400/140
- checkpoint sha unchanged: True; sleep LoRA unchanged: True; val.bin dNLL = 0.0

## Pre-registered bar

- open_top1_ci_excl_0: True
- open_nll_ci_excl_0: False
- content_specific_vs_shuffled: False
- content_specific_vs_wrong: True
- content_specific_vs_blank: True
- retention_ok: True
- retention_val_delta_nll: 0.0
- all: False

## Frozen suite v1 — per family / condition

### cloze_open

| condition | n | acc | Wilson | nll/tok | vs base acc CI | vs base nll CI | McNemar p |
|---|---|---|---|---|---|---|---|
| base | 144 | 0.0278 | [0.0109, 0.0692] | 6.4178 | - | - | - |
| meta | 144 | 0.0556 | [0.0284, 0.1058] | 6.2797 | [0.01389, 0.04167] | [-0.40228, 0.10847] | 0.2891 |
| static | 144 | 0.0764 | [0.0432, 0.1316] | 5.964 | [0.02778, 0.06944] | [-0.69265, -0.21199] | 0.0654 |
| random_init | 144 | 0.0347 | [0.0149, 0.0787] | 6.4424 | [0.0, 0.02083] | [-0.15604, 0.16914] | 1.0 |
| shuffled_support | 144 | 0.0625 | [0.0332, 0.1145] | 6.2621 | [0.01389, 0.05556] | [-0.4011, 0.07944] | 0.125 |
| wrong_support | 144 | 0.0556 | [0.0284, 0.1058] | 7.1041 | [-0.02778, 0.07639] | [-0.20511, 1.93189] | 0.2891 |
| blank_support | 144 | 0.0 | [0.0, 0.026] | 29.4061 | [-0.05556, 0.0] | [22.01751, 23.59295] | 0.125 |

### cloze_mc

| condition | n | acc | Wilson | nll/tok | vs base acc CI | vs base nll CI | McNemar p |
|---|---|---|---|---|---|---|---|
| base | 144 | 0.7222 | [0.644, 0.7889] | 6.4178 | - | - | - |
| meta | 144 | 0.6597 | [0.5791, 0.7321] | 6.2797 | [-0.11806, -0.00694] | [-0.40228, 0.10847] | 0.049 |
| static | 144 | 0.6736 | [0.5934, 0.7448] | 5.964 | [-0.10417, 0.0] | [-0.69265, -0.21199] | 0.0923 |
| random_init | 144 | 0.6806 | [0.6006, 0.7512] | 6.4424 | [-0.08333, 0.0] | [-0.15604, 0.16914] | 0.1094 |
| shuffled_support | 144 | 0.6597 | [0.5791, 0.7321] | 6.2621 | [-0.11806, -0.00694] | [-0.4011, 0.07944] | 0.049 |
| wrong_support | 144 | 0.6944 | [0.615, 0.7638] | 7.1041 | [-0.09028, 0.03472] | [-0.20511, 1.93189] | 0.5235 |
| blank_support | 144 | 0.5625 | [0.4809, 0.6409] | 29.4061 | [-0.22917, -0.09722] | [22.01751, 23.59295] | 0.0032 |

### paraphrase

| condition | n | acc | Wilson | nll/tok | vs base acc CI | vs base nll CI | McNemar p |
|---|---|---|---|---|---|---|---|
| base | 144 | 0.0 | [0.0, 0.026] | 11.5577 | - | - | - |
| meta | 144 | 0.0 | [0.0, 0.026] | 10.1724 | [0.0, 0.0] | [-1.96095, -0.87142] | 1.0 |
| static | 144 | 0.0 | [0.0, 0.026] | 9.5446 | [0.0, 0.0] | [-2.44009, -1.62705] | 1.0 |
| random_init | 144 | 0.0 | [0.0, 0.026] | 12.1288 | [0.0, 0.0] | [0.31137, 0.84662] | 1.0 |
| shuffled_support | 144 | 0.0 | [0.0, 0.026] | 10.2343 | [0.0, 0.0] | [-2.02922, -0.68006] | 1.0 |
| wrong_support | 144 | 0.0 | [0.0, 0.026] | 10.6687 | [0.0, 0.0] | [-1.83693, 0.33419] | 1.0 |
| blank_support | 144 | 0.0 | [0.0, 0.026] | 45.9899 | [0.0, 0.0] | [31.54591, 36.834] | 1.0 |

## Content specificity (meta vs controls)

### cloze_open

| control | acc diff CI | nll diff CI | McNemar p |
|---|---|---|---|
| shuffled_support | [-0.02083, 0.0] | [-0.06516, 0.09233] | 1.0 |
| wrong_support | [-0.04167, 0.04167] | [-2.05552, -0.03225] | 1.0 |
| blank_support | [0.02778, 0.09028] | [-23.82602, -22.023] | 0.0078 |
| static | [-0.03472, -0.00694] | [0.15011, 0.46528] | 0.25 |
| random_init | [0.00694, 0.03472] | [-0.45623, 0.04262] | 0.5078 |

### cloze_mc

| control | acc diff CI | nll diff CI | McNemar p |
|---|---|---|---|
| shuffled_support | [0.0, 0.0] | [-0.06516, 0.09233] | 1.0 |
| wrong_support | [-0.09722, 0.02778] | [-2.05552, -0.03225] | 0.2266 |
| blank_support | [0.02778, 0.16701] | [-23.82602, -22.023] | 0.0595 |
| static | [-0.0625, 0.02778] | [0.15011, 0.46528] | 0.7539 |
| random_init | [-0.0625, 0.02083] | [-0.45623, 0.04262] | 0.6636 |

### paraphrase

| control | acc diff CI | nll diff CI | McNemar p |
|---|---|---|---|
| shuffled_support | [0.0, 0.0] | [-0.2246, 0.07801] | 1.0 |
| wrong_support | [0.0, 0.0] | [-1.39147, 0.21286] | 1.0 |
| blank_support | [0.0, 0.0] | [-38.13957, -33.16376] | 1.0 |
| static | [0.0, 0.0] | [0.29431, 1.01136] | 1.0 |
| random_init | [0.0, 0.0] | [-2.57275, -1.4012] | 1.0 |

## cloze_open strata (meta)

```json
{
 "answer_length": {
  "1": {
   "n": 114,
   "acc": 0.0702,
   "mean_nll_per_token": 6.1824,
   "base_acc": 0.0351,
   "base_nll": 6.6664
  },
  "2-3": {
   "n": 30,
   "acc": 0.0,
   "mean_nll_per_token": 6.6494,
   "base_acc": 0.0,
   "base_nll": 5.4729
  }
 },
 "freq_quartile": {
  "Q1": {
   "n": 36,
   "acc": 0.0,
   "mean_nll_per_token": 7.4123,
   "base_acc": 0.0
  },
  "Q2": {
   "n": 36,
   "acc": 0.0278,
   "mean_nll_per_token": 6.5276,
   "base_acc": 0.0278
  },
  "Q3": {
   "n": 36,
   "acc": 0.0278,
   "mean_nll_per_token": 6.0391,
   "base_acc": 0.0556
  },
  "Q4": {
   "n": 36,
   "acc": 0.1667,
   "mean_nll_per_token": 5.1396,
   "base_acc": 0.0278
  }
 }
}
```

