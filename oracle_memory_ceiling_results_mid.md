# E1 oracle-memory ceiling — budget `mid` (card t_d0b7cb05)

_created 2026-12-24T06:16:49Z · single seed 20261224 · 8k development ruler v1 (general_semantics_8k_dev_v1, tasks sha `013f9f75d411f01f`) — NOT the frozen 16k suite_

**Evidence class:** EXPLORATORY_MID_NOT_PREREGISTERED — 4,883 steps x 4,096 = 20,000,768 tokens (2.64 tok/param oracle-2l-p1), isolated snapshot, NOT pre-registered: directional probe only, far below the ~140M full budget; do not treat accuracy/nulls as semantic evidence.

## Verdict

- budget verdict: **EXPLORATORY_MID_NOT_PREREGISTERED** (directional: `EXPLORATORY_ONLY`)
- E1 reading: **PLAIN_ARM_EXPLOITS_SUPPLIED_MEMORY_BACKBONE_OK_DELIVERY_SELECTIVITY_IS_THE_BOTTLENECK**
- plain arm `oracle-2l-p0`: `ORACLE_MEMORY_USABLE`; bio arm `oracle-2l-p1`: `ORACLE_MEMORY_USABLE`
- fast is a 1.23M-token smoke (NOT semantic evidence); the falsification reading is decisive only at the exploratory mid budget or a full run. If the plain arm cannot exploit the supplied span, do not blame the gate.

## Task format (pre-registered)

- markers: KEY=149, QUERY=150, ANS=151, PAD=152 (single ids absent from train.bin and the 29 dev books); ctx A 120 tokens; L in [1, 2, 3]
- template: `A [KEY] slot [QUERY] A [ANS] -> T`; prompt len 243+L; example len 243+2L <= 249 <= 256
- conditions: ['oracle', 'wrong_book', 'shuffled', 'none']; loss `CE_ntp + 1.0*CE_oracle_answer`

## Four-condition dev table (held-out 348 examples = 29 books x 12)

| arm | condition | correct/n | span-exact top-1 | first-token top-1 | NLL/token |
|---|---|---|---|---|---|
| oracle-2l-p0 | oracle | 330/348 | 94.8% | 98.6% | 0.4862 |
| oracle-2l-p0 | wrong_book | 0/348 | 0.0% | 1.7% | 13.2009 |
| oracle-2l-p0 | shuffled | 114/348 | 32.8% | 33.6% | 10.9704 |
| oracle-2l-p0 | none | 0/348 | 0.0% | 0.0% | 10.6462 |
| oracle-2l-p1 | oracle | 333/348 | 95.7% | 98.0% | 0.4854 |
| oracle-2l-p1 | wrong_book | 0/348 | 0.0% | 1.7% | 13.1774 |
| oracle-2l-p1 | shuffled | 114/348 | 32.8% | 33.6% | 10.9762 |
| oracle-2l-p1 | none | 0/348 | 0.0% | 0.6% | 9.5880 |
| oracle-2l-p1-replace | oracle | 329/348 | 94.5% | 98.6% | 0.4691 |
| oracle-2l-p1-replace | wrong_book | 0/348 | 0.0% | 1.7% | 13.0941 |
| oracle-2l-p1-replace | shuffled | 115/348 | 33.1% | 33.9% | 10.9359 |
| oracle-2l-p1-replace | none | 0/348 | 0.0% | 0.0% | 9.5112 |

## By-length breakdown (span-exact top-1)

| arm | L | n | oracle | wrong_book | shuffled | none | oracle NLL/tok |
|---|---|---|---|---|---|---|---|
| oracle-2l-p0 | 1 | 116 | 114/116 (98.3%) | 0/116 | 114/116 | 0/116 | 0.5917 |
| oracle-2l-p0 | 2 | 116 | 111/116 (95.7%) | 0/116 | 0/116 | 0/116 | 0.3974 |
| oracle-2l-p0 | 3 | 116 | 105/116 (90.5%) | 0/116 | 0/116 | 0/116 | 0.5103 |
| oracle-2l-p1 | 1 | 116 | 114/116 (98.3%) | 0/116 | 114/116 | 0/116 | 0.5888 |
| oracle-2l-p1 | 2 | 116 | 112/116 (96.5%) | 0/116 | 0/116 | 0/116 | 0.3872 |
| oracle-2l-p1 | 3 | 116 | 107/116 (92.2%) | 0/116 | 0/116 | 0/116 | 0.5163 |
| oracle-2l-p1-replace | 1 | 116 | 115/116 (99.1%) | 0/116 | 115/116 | 0/116 | 0.5859 |
| oracle-2l-p1-replace | 2 | 116 | 109/116 (94.0%) | 0/116 | 0/116 | 0/116 | 0.3921 |
| oracle-2l-p1-replace | 3 | 116 | 105/116 (90.5%) | 0/116 | 0/116 | 0/116 | 0.4815 |

## Primary mechanism check (span-exact top-1; Holm m=3 per arm)

| arm | comp | task set | n | oracle | control | diff pp | cluster CI pp | task CI pp | McNemar p | Holm p | cleared | NLL diff | NLL cluster CI |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| oracle-2l-p0 | P1 oracle - wrong_book | all | 348 | 94.8% | 0.0% | +94.83 | [92.816, 96.839] | [92.529, 97.126] | 0 | 0 | **True** | -12.8757 | [-13.17588, -12.591852] |
| oracle-2l-p0 | P2 oracle - shuffled | L>=2 | 232 | 93.1% | 0.0% | +93.10 | [90.086, 96.121] | [89.655, 96.121] | 0 | 0 | **True** | -12.5872 | [-12.850705, -12.26928] |
| oracle-2l-p0 | P3 oracle - none | all | 348 | 94.8% | 0.0% | +94.83 | [92.816, 96.839] | [92.529, 97.126] | 0 | 0 | **True** | -10.2093 | [-10.43471, -9.980491] |
- `oracle-2l-p0` verdict: **ORACLE_MEMORY_USABLE**
| oracle-2l-p1 | P1 oracle - wrong_book | all | 348 | 95.7% | 0.0% | +95.69 | [93.678, 97.701] | [93.391, 97.701] | 0 | 0 | **True** | -12.8585 | [-13.114758, -12.609739] |
| oracle-2l-p1 | P2 oracle - shuffled | L>=2 | 232 | 94.4% | 0.0% | +94.40 | [90.948, 97.414] | [91.379, 96.983] | 0 | 0 | **True** | -12.5915 | [-12.856997, -12.26921] |
| oracle-2l-p1 | P3 oracle - none | all | 348 | 95.7% | 0.0% | +95.69 | [93.678, 97.701] | [93.391, 97.701] | 0 | 0 | **True** | -9.1954 | [-9.432931, -8.953358] |
- `oracle-2l-p1` verdict: **ORACLE_MEMORY_USABLE**
| oracle-2l-p1-replace | P1 oracle - wrong_book | all | 348 | 94.5% | 0.0% | +94.54 | [92.241, 96.552] | [91.954, 96.839] | 0 | 0 | **True** | -12.7570 | [-13.02589, -12.483899] |
| oracle-2l-p1-replace | P2 oracle - shuffled | L>=2 | 232 | 92.2% | 0.0% | +92.24 | [89.224, 95.259] | [88.793, 95.69] | 0 | 0 | **True** | -12.5524 | [-12.823767, -12.250367] |
| oracle-2l-p1-replace | P3 oracle - none | all | 348 | 94.5% | 0.0% | +94.54 | [92.241, 96.552] | [91.954, 96.839] | 0 | 0 | **True** | -9.7821 | [-9.986877, -9.588765] |
- `oracle-2l-p1-replace` verdict: **ORACLE_MEMORY_USABLE**

## Training curves (train-domain probe, 64 episodes, never trained on)

| arm | probe | oracle acc | wrong_book acc | shuffled acc | none acc | oracle CE/tok | wrong_book CE/tok | shuffled CE/tok | none CE/tok |
|---|---|---|---|---|---|---|---|---|---|
| oracle-2l-p0 | probe_first | 0.0% | 0.0% | 0.0% | 0.0% | 9.1193 | 9.1192 | 9.1194 | 9.1181 |
| oracle-2l-p0 | probe_last | 95.3% | 0.0% | 39.1% | 0.0% | 0.6014 | 13.0413 | 9.7350 | 10.8608 |
| oracle-2l-p1 | probe_first | 0.0% | 0.0% | 0.0% | 0.0% | 9.1201 | 9.1199 | 9.1198 | 9.1190 |
| oracle-2l-p1 | probe_last | 98.4% | 0.0% | 42.2% | 0.0% | 0.5986 | 12.9176 | 9.6778 | 10.0369 |
| oracle-2l-p1-replace | probe_first | 0.0% | 0.0% | 0.0% | 0.0% | 9.1469 | 9.1474 | 9.1473 | 9.1458 |
| oracle-2l-p1-replace | probe_last | 98.4% | 0.0% | 42.2% | 0.0% | 0.5657 | 12.8755 | 9.5482 | 10.1030 |

## Frozen 8k dev ruler v1 (no-harm / regression check vs parent baseline, same budget)

| arm | cloze_open | cloze_mc | recall_far | recall_near | lm_block BPB | no_harm | harm families |
|---|---|---|---|---|---|---|---|
| oracle-2l-p0 | 1/174 | 86/174 | 11/232 | 5/87 | 1.8930 | True | [] |
| oracle-2l-p1 | 1/174 | 88/174 | 12/232 | 5/87 | 1.9053 | True | [] |
| oracle-2l-p1-replace | 0/174 | 82/174 | 11/232 | 5/87 | 1.9178 | True | [] |

| arm | family | arm | parent | diff pp | cluster CI pp | Holm p | harm |
|---|---|---|---|---|---|---|---|
| oracle-2l-p0 | cloze_open | 0.6% | 0.0% | +0.57 | [0.0, 1.724] | 1.0 | False |
| oracle-2l-p0 | cloze_mc | 49.4% | 31.0% | +18.39 | [12.069, 23.563] | 4.2e-05 | False |
| oracle-2l-p0 | recall_near | 5.8% | 0.0% | +5.75 | [1.149, 10.345] | 0.125 | False |
| oracle-2l-p0 | lm_block BPB | — | — | -0.4228 | [-0.436774, -0.406689] | — | False |
| oracle-2l-p1 | cloze_open | 0.6% | 0.0% | +0.57 | [0.0, 1.724] | 1.0 | False |
| oracle-2l-p1 | cloze_mc | 50.6% | 34.5% | +16.09 | [8.046, 24.138] | 0.000525 | False |
| oracle-2l-p1 | recall_near | 5.8% | 0.0% | +5.75 | [1.149, 10.345] | 0.125 | False |
| oracle-2l-p1 | lm_block BPB | — | — | -0.4502 | [-0.464125, -0.435155] | — | False |
| oracle-2l-p1-replace | cloze_open | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | 1.0 | False |
| oracle-2l-p1-replace | cloze_mc | 47.1% | 36.2% | +10.92 | [4.023, 18.391] | 0.032922 | False |
| oracle-2l-p1-replace | recall_near | 5.8% | 1.1% | +4.60 | [1.149, 9.195] | 0.25 | False |
| oracle-2l-p1-replace | lm_block BPB | — | — | -0.3930 | [-0.407451, -0.377994] | — | False |

## Gate / plug-in diagnostics (plastic arms; diagnostic only, not part of the primary bar)

| arm | gate_mean_tail | gate_slow_tail | sf_norm_tail | ss_norm_tail | out_rms_tail | openness |
|---|---|---|---|---|---|---|
| oracle-2l-p1 | 0.285956 | 0.267315 | 13.687288 | 108.479193 | 0.132367 | **ENGAGED_GATES_OPEN** |
| oracle-2l-p1-replace | 0.296187 | 0.277408 | 15.352613 | 133.092426 | 0.136851 | **ENGAGED_GATES_OPEN** |

| arm@plug | oracle top-1 (learned) | oracle top-1 (plug) | learned−plug pp | cluster CI pp | McNemar p | NLL diff | NLL cluster CI |
|---|---|---|---|---|---|---|---|
| oracle-2l-p1@gateoff | 95.7% | 95.4% | +0.29 | [-0.575, 1.149] | 1 | -0.0231 | [-0.042888, -0.008391] |
| oracle-2l-p1@gate1 | 95.7% | 95.4% | +0.29 | [0.0, 0.862] | 1 | -0.0025 | [-0.004042, -0.001078] |
| oracle-2l-p1@randomwrite | 95.7% | 95.4% | +0.29 | [0.0, 0.862] | 1 | -0.0071 | [-0.009313, -0.004832] |
| oracle-2l-p1@stateoff | 95.7% | 95.7% | +0.00 | [0.0, 0.0] | 1 | +0.0000 | [0.0, 0.0] |
| oracle-2l-p1-replace@gateoff | 94.5% | 93.7% | +0.86 | [-0.287, 2.011] | 0.375 | -0.0094 | [-0.014366, -0.005251] |
| oracle-2l-p1-replace@gate1 | 94.5% | 94.8% | -0.29 | [-0.862, 0.0] | 1 | -0.0016 | [-0.002752, -0.000568] |
| oracle-2l-p1-replace@randomwrite | 94.5% | 94.2% | +0.29 | [-0.862, 1.437] | 1 | -0.0142 | [-0.023057, -0.006991] |
| oracle-2l-p1-replace@stateoff | 94.5% | 94.5% | +0.00 | [0.0, 0.0] | 1 | +0.0000 | [0.0, 0.0] |

## Leakage audit (16-token shingles vs 29 dev books)

- fast: 9600 streams, hits {'oracle': 0, 'wrong_book': 0, 'shuffled': 0, 'none': 0} (total 0)
- mid: 156256 streams, hits {'oracle': 0, 'wrong_book': 0, 'shuffled': 0, 'none': 0} (total 0)
- probe: 256 streams, hits {'oracle': 0, 'wrong_book': 0, 'shuffled': 0, 'none': 0} (total 0)
- full_plan: 156512 streams, hits {'oracle': 0, 'wrong_book': 0, 'shuffled': 0, 'none': 0} (total 0)
- boundary violations: 0; dev plan checks: {'n_examples': 348, 'n_marker_violations': 0, 'n_bounds_violations': 0, 'n_wrong_equal_or_same_book_violations': 0}

## Cost / timing

- train seconds: {'oracle-2l-p0': 270.82, 'oracle-2l-p1': 622.97, 'oracle-2l-p1-replace': 396.41}
- eval seconds: {'oracle-2l-p0': 14.4, 'oracle-2l-p1': 60.4, 'oracle-2l-p1-replace': 37.8}
- plug eval seconds: {'oracle-2l-p1@gateoff': 61.0, 'oracle-2l-p1@gate1': 59.6, 'oracle-2l-p1@randomwrite': 62.3, 'oracle-2l-p1@stateoff': 56.9, 'oracle-2l-p1-replace@gateoff': 37.9, 'oracle-2l-p1-replace@gate1': 37.7, 'oracle-2l-p1-replace@randomwrite': 38.9, 'oracle-2l-p1-replace@stateoff': 35.6}

Honest negative accepted; see `oracle_memory_ceiling_protocol.md` for the pre-registered task, plans, bars and caveats. Exact-copy ceiling — not a semantic claim.

