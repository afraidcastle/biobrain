# E1 oracle-memory ceiling — budget `fast` (card t_d0b7cb05)

_created 2026-12-24T06:17:56Z · single seed 20261224 · 8k development ruler v1 (general_semantics_8k_dev_v1, tasks sha `013f9f75d411f01f`) — NOT the frozen 16k suite_

**Evidence class:** FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE — 300 steps x 4,096 = 1,228,800 tokens (0.16-0.18 tok/param, far below Chinchilla); plumbing/mechanism smoke only, NOT semantic evidence. A positive/interesting signal => exploratory mid / full needed.

## Verdict

- budget verdict: **FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE** (directional: `SUGGESTIVE_ORACLE_SIGNAL_NEEDS_MID_OR_FULL`)
- E1 reading: **PLAIN_ARM_CANNOT_EXPLOIT_SUPPLIED_MEMORY_AT_THIS_BUDGET**
- plain arm `oracle-2l-p0`: `ORACLE_MEMORY_NOT_USABLE`; bio arm `oracle-2l-p1`: `ORACLE_MEMORY_NOT_USABLE`
- fast is a 1.23M-token smoke (NOT semantic evidence); the falsification reading is decisive only at the exploratory mid budget or a full run. If the plain arm cannot exploit the supplied span, do not blame the gate.

## Task format (pre-registered)

- markers: KEY=149, QUERY=150, ANS=151, PAD=152 (single ids absent from train.bin and the 29 dev books); ctx A 120 tokens; L in [1, 2, 3]
- template: `A [KEY] slot [QUERY] A [ANS] -> T`; prompt len 243+L; example len 243+2L <= 249 <= 256
- conditions: ['oracle', 'wrong_book', 'shuffled', 'none']; loss `CE_ntp + 1.0*CE_oracle_answer`

## Four-condition dev table (held-out 348 examples = 29 books x 12)

| arm | condition | correct/n | span-exact top-1 | first-token top-1 | NLL/token |
|---|---|---|---|---|---|
| oracle-2l-p0 | oracle | 9/348 | 2.6% | 8.1% | 6.7489 |
| oracle-2l-p0 | wrong_book | 6/348 | 1.7% | 6.6% | 6.8039 |
| oracle-2l-p0 | shuffled | 9/348 | 2.6% | 7.5% | 6.7876 |
| oracle-2l-p0 | none | 6/348 | 1.7% | 6.0% | 6.7991 |
| oracle-2l-p1 | oracle | 6/348 | 1.7% | 6.6% | 6.7501 |
| oracle-2l-p1 | wrong_book | 7/348 | 2.0% | 6.9% | 6.7866 |
| oracle-2l-p1 | shuffled | 6/348 | 1.7% | 6.6% | 6.7752 |
| oracle-2l-p1 | none | 7/348 | 2.0% | 6.9% | 6.7824 |
| oracle-2l-p1-replace | oracle | 13/348 | 3.7% | 12.6% | 6.4485 |
| oracle-2l-p1-replace | wrong_book | 3/348 | 0.9% | 5.2% | 7.2630 |
| oracle-2l-p1-replace | shuffled | 13/348 | 3.7% | 7.5% | 6.9409 |
| oracle-2l-p1-replace | none | 1/348 | 0.3% | 0.3% | 8.0418 |

## By-length breakdown (span-exact top-1)

| arm | L | n | oracle | wrong_book | shuffled | none | oracle NLL/tok |
|---|---|---|---|---|---|---|---|
| oracle-2l-p0 | 1 | 116 | 9/116 (7.8%) | 6/116 | 9/116 | 6/116 | 7.1003 |
| oracle-2l-p0 | 2 | 116 | 0/116 (0.0%) | 0/116 | 0/116 | 0/116 | 6.7235 |
| oracle-2l-p0 | 3 | 116 | 0/116 (0.0%) | 0/116 | 0/116 | 0/116 | 6.6487 |
| oracle-2l-p1 | 1 | 116 | 6/116 (5.2%) | 7/116 | 6/116 | 7/116 | 7.1123 |
| oracle-2l-p1 | 2 | 116 | 0/116 (0.0%) | 0/116 | 0/116 | 0/116 | 6.7060 |
| oracle-2l-p1 | 3 | 116 | 0/116 (0.0%) | 0/116 | 0/116 | 0/116 | 6.6587 |
| oracle-2l-p1-replace | 1 | 116 | 13/116 (11.2%) | 3/116 | 13/116 | 1/116 | 6.5708 |
| oracle-2l-p1-replace | 2 | 116 | 0/116 (0.0%) | 0/116 | 0/116 | 0/116 | 6.4357 |
| oracle-2l-p1-replace | 3 | 116 | 0/116 (0.0%) | 0/116 | 0/116 | 0/116 | 6.4162 |

## Primary mechanism check (span-exact top-1; Holm m=3 per arm)

| arm | comp | task set | n | oracle | control | diff pp | cluster CI pp | task CI pp | McNemar p | Holm p | cleared | NLL diff | NLL cluster CI |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| oracle-2l-p0 | P1 oracle - wrong_book | all | 348 | 2.6% | 1.7% | +0.86 | [0.0, 2.011] | [0.0, 2.011] | 0.25 | 0.75 | **False** | -0.0658 | [-0.094957, -0.039976] |
| oracle-2l-p0 | P2 oracle - shuffled | L>=2 | 232 | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | **False** | -0.0495 | [-0.071626, -0.030516] |
| oracle-2l-p0 | P3 oracle - none | all | 348 | 2.6% | 1.7% | +0.86 | [0.0, 2.011] | [0.0, 2.011] | 0.25 | 0.75 | **False** | -0.0572 | [-0.08232, -0.035884] |
- `oracle-2l-p0` verdict: **ORACLE_MEMORY_NOT_USABLE**
| oracle-2l-p1 | P1 oracle - wrong_book | all | 348 | 1.7% | 2.0% | -0.29 | [-0.862, 0.0] | [-0.862, 0.0] | 1 | 1 | **False** | -0.0435 | [-0.06193, -0.026903] |
| oracle-2l-p1 | P2 oracle - shuffled | L>=2 | 232 | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | **False** | -0.0327 | [-0.047207, -0.020256] |
| oracle-2l-p1 | P3 oracle - none | all | 348 | 1.7% | 2.0% | -0.29 | [-0.862, 0.0] | [-0.862, 0.0] | 1 | 1 | **False** | -0.0382 | [-0.054767, -0.023809] |
- `oracle-2l-p1` verdict: **ORACLE_MEMORY_NOT_USABLE**
| oracle-2l-p1-replace | P1 oracle - wrong_book | all | 348 | 3.7% | 0.9% | +2.87 | [1.149, 5.172] | [1.149, 4.885] | 0.001953 | 0.005493 | **True** | -1.0299 | [-1.202522, -0.875447] |
| oracle-2l-p1-replace | P2 oracle - shuffled | L>=2 | 232 | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | **False** | -0.6136 | [-0.708534, -0.52371] |
| oracle-2l-p1-replace | P3 oracle - none | all | 348 | 3.7% | 0.3% | +3.45 | [1.149, 6.034] | [1.437, 5.747] | 0.001831 | 0.005493 | **True** | -1.9047 | [-2.13672, -1.694097] |
- `oracle-2l-p1-replace` verdict: **ORACLE_MEMORY_PARTIAL**

## Training curves (train-domain probe, 64 episodes, never trained on)

| arm | probe | oracle acc | wrong_book acc | shuffled acc | none acc | oracle CE/tok | wrong_book CE/tok | shuffled CE/tok | none CE/tok |
|---|---|---|---|---|---|---|---|---|---|
| oracle-2l-p0 | probe_first | 0.0% | 0.0% | 0.0% | 0.0% | 9.0723 | 9.0722 | 9.0725 | 9.0717 |
| oracle-2l-p0 | probe_last | 12.5% | 6.2% | 12.5% | 7.8% | 6.5309 | 6.6804 | 6.5735 | 6.6523 |
| oracle-2l-p1 | probe_first | 0.0% | 0.0% | 0.0% | 0.0% | 9.0727 | 9.0725 | 9.0729 | 9.0720 |
| oracle-2l-p1 | probe_last | 9.4% | 10.9% | 9.4% | 9.4% | 6.5584 | 6.6543 | 6.5861 | 6.6355 |
| oracle-2l-p1-replace | probe_first | 0.0% | 0.0% | 0.0% | 0.0% | 9.1157 | 9.1160 | 9.1161 | 9.1145 |
| oracle-2l-p1-replace | probe_last | 15.6% | 3.1% | 15.6% | 0.0% | 6.0875 | 7.3219 | 6.5107 | 8.1647 |

## Frozen 8k dev ruler v1 (no-harm / regression check vs parent baseline, same budget)

| arm | cloze_open | cloze_mc | recall_far | recall_near | lm_block BPB | no_harm | harm families |
|---|---|---|---|---|---|---|---|
| oracle-2l-p0 | 0/174 | 51/174 | 0/232 | 0/87 | 2.6000 | True | [] |
| oracle-2l-p1 | 0/174 | 51/174 | 0/232 | 0/87 | 2.6046 | True | [] |
| oracle-2l-p1-replace | 0/174 | 51/174 | 0/232 | 0/87 | 2.5798 | True | [] |

| arm | family | arm | parent | diff pp | cluster CI pp | Holm p | harm |
|---|---|---|---|---|---|---|---|
| oracle-2l-p0 | cloze_open | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | 1.0 | False |
| oracle-2l-p0 | cloze_mc | 29.3% | 20.7% | +8.62 | [3.448, 13.793] | 0.02439 | False |
| oracle-2l-p0 | recall_near | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | 1.0 | False |
| oracle-2l-p0 | lm_block BPB | — | — | -0.0310 | [-0.035301, -0.027003] | — | False |
| oracle-2l-p1 | cloze_open | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | 1.0 | False |
| oracle-2l-p1 | cloze_mc | 29.3% | 22.4% | +6.90 | [1.724, 12.069] | 0.050703 | False |
| oracle-2l-p1 | recall_near | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | 1.0 | False |
| oracle-2l-p1 | lm_block BPB | — | — | -0.0227 | [-0.026977, -0.018733] | — | False |
| oracle-2l-p1-replace | cloze_open | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | 1.0 | False |
| oracle-2l-p1-replace | cloze_mc | 29.3% | 21.3% | +8.05 | [2.299, 13.793] | 0.037623 | False |
| oracle-2l-p1-replace | recall_near | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | 1.0 | False |
| oracle-2l-p1-replace | lm_block BPB | — | — | -0.0394 | [-0.043123, -0.035728] | — | False |

## Gate / plug-in diagnostics (plastic arms; diagnostic only, not part of the primary bar)

| arm | gate_mean_tail | gate_slow_tail | sf_norm_tail | ss_norm_tail | out_rms_tail | openness |
|---|---|---|---|---|---|---|
| oracle-2l-p1 | 0.272055 | 0.253599 | 11.154985 | 97.328194 | 0.028316 | **ENGAGED_GATES_OPEN** |
| oracle-2l-p1-replace | 0.287566 | 0.268854 | 13.704491 | 117.32984 | 0.029704 | **ENGAGED_GATES_OPEN** |

| arm@plug | oracle top-1 (learned) | oracle top-1 (plug) | learned−plug pp | cluster CI pp | McNemar p | NLL diff | NLL cluster CI |
|---|---|---|---|---|---|---|---|
| oracle-2l-p1@gateoff | 1.7% | 1.7% | +0.00 | [0.0, 0.0] | 1 | -0.0011 | [-0.001813, -0.000319] |
| oracle-2l-p1@gate1 | 1.7% | 1.7% | +0.00 | [0.0, 0.0] | 1 | +0.0008 | [0.000126, 0.001576] |
| oracle-2l-p1@randomwrite | 1.7% | 1.7% | +0.00 | [0.0, 0.0] | 1 | +0.0001 | [-0.000366, 0.000494] |
| oracle-2l-p1@stateoff | 1.7% | 1.7% | +0.00 | [0.0, 0.0] | 1 | +0.0000 | [0.0, 0.0] |
| oracle-2l-p1-replace@gateoff | 3.7% | 3.7% | +0.00 | [0.0, 0.0] | 1 | -0.0015 | [-0.003442, 0.000527] |
| oracle-2l-p1-replace@gate1 | 3.7% | 3.7% | +0.00 | [0.0, 0.0] | 1 | -0.0001 | [-0.000302, 0.000165] |
| oracle-2l-p1-replace@randomwrite | 3.7% | 3.7% | +0.00 | [0.0, 0.0] | 1 | +0.0000 | [-0.000203, 0.000284] |
| oracle-2l-p1-replace@stateoff | 3.7% | 3.7% | +0.00 | [0.0, 0.0] | 1 | +0.0000 | [0.0, 0.0] |

## Leakage audit (16-token shingles vs 29 dev books)

- fast: 9600 streams, hits {'oracle': 0, 'wrong_book': 0, 'shuffled': 0, 'none': 0} (total 0)
- mid: 156256 streams, hits {'oracle': 0, 'wrong_book': 0, 'shuffled': 0, 'none': 0} (total 0)
- probe: 256 streams, hits {'oracle': 0, 'wrong_book': 0, 'shuffled': 0, 'none': 0} (total 0)
- full_plan: 156512 streams, hits {'oracle': 0, 'wrong_book': 0, 'shuffled': 0, 'none': 0} (total 0)
- boundary violations: 0; dev plan checks: {'n_examples': 348, 'n_marker_violations': 0, 'n_bounds_violations': 0, 'n_wrong_equal_or_same_book_violations': 0}

## Cost / timing

- train seconds: {'oracle-2l-p0': 30.83, 'oracle-2l-p1': 50.69, 'oracle-2l-p1-replace': 40.81}
- eval seconds: {'oracle-2l-p0': 17.3, 'oracle-2l-p1': 68.8, 'oracle-2l-p1-replace': 38.3}
- plug eval seconds: {'oracle-2l-p1@gateoff': 66.9, 'oracle-2l-p1@gate1': 76.9, 'oracle-2l-p1@randomwrite': 65.7, 'oracle-2l-p1@stateoff': 62.3, 'oracle-2l-p1-replace@gateoff': 39.5, 'oracle-2l-p1-replace@gate1': 40.0, 'oracle-2l-p1-replace@randomwrite': 44.2, 'oracle-2l-p1-replace@stateoff': 38.9}

Honest negative accepted; see `oracle_memory_ceiling_protocol.md` for the pre-registered task, plans, bars and caveats. Exact-copy ceiling — not a semantic claim.

