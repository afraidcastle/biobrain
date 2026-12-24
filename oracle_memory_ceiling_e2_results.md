# E2 port — sparse high-d bio key geometry in the 2L/8k E1 oracle arm (card `t_dfc29030`)

_created 2026-12-24T07:06:56Z · budget `fast` · **FAST_PORT_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE — 300 steps x 4,096 = 1,228,800 tokens; same non-evidential class as E1 fast. E1 fast was at the floor for both parents.**_

## Verdict

- reading: **`PORT_FAST_AT_FLOOR_NOT_INFORMATIVE_HONEST_NEGATIVE`**
- fast port gate (oracle span-exact top-1 >= 10% (>= 35/348) AND P3 oracle-none cleared (Holm m=3)): oracle **9/348 (2.6%)**, k_min 35, P3 cleared=False (Holm p 0.375) → **promising=False** (AT_FLOOR -> stop; no mid run (honest uninformative port))
- frozen 8k dev ruler v1 no-harm vs parent `2l-p1` baseline (same budget): **no_harm=True**, harm families []

## Ported setting (E2 synthetic winner → 2L/8k)

- synthetic winner `sparse_highd_512_16`: completion full-pattern exact 41.2% at the operating point (vs current k-WTA 32/64 0.0%); verdict `SUPPORTED_CURRENT_CODES_HIGH_OVERLAP_SPARSE_HIGHD_WINS`
- port arm **`oracle-2l-p1-e2-d512k16`** = base `2l-p1` with only the bio key geometry swapped: d_k 64→**512**, k-WTA 32→**16** (k/d 0.5→0.03125); dv 64, heads 4 unchanged
- params 10,327,312 vs parent 7,574,800 (+2,752,512, ratio 1.3634) — NOT parameter matched (dk 8× grows w_q/w_k); backbone init bitwise equal to parent (layout check)
- unchanged: seed 20261224, E1 train/dev plans, loss, 4 conditions, eval protocol, frozen 8k dev ruler v1; parents `oracle_memory_ceiling.py`/`plastic_8k.py`/`plastic_8k_2l.py` untouched; artifacts isolated in `runs/oracle_memory_ceiling_e2/`

## Training (fast port)

- step 300/300 completed=True, tokens 1,228,800, 52.9 s, 23227.8 tok/s, params 10,327,312 (+3,540,496)
- probe (64 train-domain episodes) oracle acc: first 0.0% → last 14.1%; controls last: wrong_book 9.4%, shuffled 14.1%, none 9.4%

## Four-condition dev table (held-out 348 = 29 books × 12; span-exact top-1)

| arm | params | condition | correct/n | span-exact | first-token | NLL/token |
|---|---|---|---|---|---|---|
| `oracle-2l-p1-e2-d512k16` | 10,327,312 | oracle | 9/348 | 2.6% | 9.8% | 6.6980 |
| `oracle-2l-p1-e2-d512k16` | 10,327,312 | wrong_book | 6/348 | 1.7% | 7.5% | 6.7792 |
| `oracle-2l-p1-e2-d512k16` | 10,327,312 | shuffled | 9/348 | 2.6% | 7.8% | 6.7456 |
| `oracle-2l-p1-e2-d512k16` | 10,327,312 | none | 5/348 | 1.4% | 6.6% | 6.7720 |
| `oracle-2l-p0` (E1 fast) | 6,786,816 | oracle | 9/348 | 2.6% | 8.1% | 6.7489 |
| `oracle-2l-p0` (E1 fast) | 6,786,816 | wrong_book | 6/348 | 1.7% | 6.6% | 6.8039 |
| `oracle-2l-p0` (E1 fast) | 6,786,816 | shuffled | 9/348 | 2.6% | 7.5% | 6.7876 |
| `oracle-2l-p0` (E1 fast) | 6,786,816 | none | 6/348 | 1.7% | 6.0% | 6.7991 |
| `oracle-2l-p1` (E1 fast) | 7,574,800 | oracle | 6/348 | 1.7% | 6.6% | 6.7501 |
| `oracle-2l-p1` (E1 fast) | 7,574,800 | wrong_book | 7/348 | 2.0% | 6.9% | 6.7866 |
| `oracle-2l-p1` (E1 fast) | 7,574,800 | shuffled | 6/348 | 1.7% | 6.6% | 6.7752 |
| `oracle-2l-p1` (E1 fast) | 7,574,800 | none | 7/348 | 2.0% | 6.9% | 6.7824 |
| `oracle-2l-p1-replace` (E1 fast) | 6,590,216 | oracle | 13/348 | 3.7% | 12.6% | 6.4485 |
| `oracle-2l-p1-replace` (E1 fast) | 6,590,216 | wrong_book | 3/348 | 0.9% | 5.2% | 7.2630 |
| `oracle-2l-p1-replace` (E1 fast) | 6,590,216 | shuffled | 13/348 | 3.7% | 7.5% | 6.9409 |
| `oracle-2l-p1-replace` (E1 fast) | 6,590,216 | none | 1/348 | 0.3% | 0.3% | 8.0418 |

By-length breakdown (span-exact top-1):

| arm | L | n | oracle | wrong_book | shuffled | none |
|---|---|---|---|---|---|---|
| `oracle-2l-p1-e2-d512k16` | 1 | 116 | 7.8% | 5.2% | 7.8% | 4.3% |
| `oracle-2l-p1-e2-d512k16` | 2 | 116 | 0.0% | 0.0% | 0.0% | 0.0% |
| `oracle-2l-p1-e2-d512k16` | 3 | 116 | 0.0% | 0.0% | 0.0% | 0.0% |
| `oracle-2l-p0` (E1 fast) | 1 | 116 | 7.8% | 5.2% | 7.8% | 5.2% |
| `oracle-2l-p0` (E1 fast) | 2 | 116 | 0.0% | 0.0% | 0.0% | 0.0% |
| `oracle-2l-p0` (E1 fast) | 3 | 116 | 0.0% | 0.0% | 0.0% | 0.0% |
| `oracle-2l-p1` (E1 fast) | 1 | 116 | 5.2% | 6.0% | 5.2% | 6.0% |
| `oracle-2l-p1` (E1 fast) | 2 | 116 | 0.0% | 0.0% | 0.0% | 0.0% |
| `oracle-2l-p1` (E1 fast) | 3 | 116 | 0.0% | 0.0% | 0.0% | 0.0% |
| `oracle-2l-p1-replace` (E1 fast) | 1 | 116 | 11.2% | 2.6% | 11.2% | 0.9% |
| `oracle-2l-p1-replace` (E1 fast) | 2 | 116 | 0.0% | 0.0% | 0.0% | 0.0% |
| `oracle-2l-p1-replace` (E1 fast) | 3 | 116 | 0.0% | 0.0% | 0.0% | 0.0% |

## Primary mechanism check (E1 family, Holm m=3; span-exact top-1)

| arm | comp | task set | n | arm | control | diff pp | cluster CI pp | task CI pp | McNemar p | Holm p | cleared | NLL diff |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `oracle-2l-p1-e2-d512k16` | P1 oracle - wrong_book | all | 348 | 2.6% | 1.7% | +0.86 | [0.0, 2.011] | [0.0, 2.011] | 0.25 | 0.5 | **False** | -0.094 |
| `oracle-2l-p1-e2-d512k16` | P2 oracle - shuffled | L>=2 | 232 | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | **False** | -0.058 |
| `oracle-2l-p1-e2-d512k16` | P3 oracle - none | all | 348 | 2.6% | 1.4% | +1.15 | [0.0, 2.586] | [0.287, 2.299] | 0.125 | 0.375 | **False** | -0.087 |
| `oracle-2l-p0` | P1 oracle - wrong_book | all | 348 | 2.6% | 1.7% | +0.86 | [0.0, 2.011] | [0.0, 2.011] | 0.25 | 0.75 | **False** | -0.066 |
| `oracle-2l-p0` | P2 oracle - shuffled | L>=2 | 232 | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | **False** | -0.049 |
| `oracle-2l-p0` | P3 oracle - none | all | 348 | 2.6% | 1.7% | +0.86 | [0.0, 2.011] | [0.0, 2.011] | 0.25 | 0.75 | **False** | -0.057 |
| `oracle-2l-p1` | P1 oracle - wrong_book | all | 348 | 1.7% | 2.0% | -0.29 | [-0.862, 0.0] | [-0.862, 0.0] | 1 | 1 | **False** | -0.044 |
| `oracle-2l-p1` | P2 oracle - shuffled | L>=2 | 232 | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | **False** | -0.033 |
| `oracle-2l-p1` | P3 oracle - none | all | 348 | 1.7% | 2.0% | -0.29 | [-0.862, 0.0] | [-0.862, 0.0] | 1 | 1 | **False** | -0.038 |
| `oracle-2l-p1-replace` | P1 oracle - wrong_book | all | 348 | 3.7% | 0.9% | +2.87 | [1.149, 5.172] | [1.149, 4.885] | 0.00195 | 0.00549 | **True** | -1.030 |
| `oracle-2l-p1-replace` | P2 oracle - shuffled | L>=2 | 232 | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | **False** | -0.614 |
| `oracle-2l-p1-replace` | P3 oracle - none | all | 348 | 3.7% | 0.3% | +3.45 | [1.149, 6.034] | [1.437, 5.747] | 0.00183 | 0.00549 | **True** | -1.905 |

Port arm primary verdict: `ORACLE_MEMORY_NOT_USABLE`

## Frozen 8k dev ruler v1 (no-harm vs parent `2l-p1` baseline, same budget)

| arm | family | value |
|---|---|---|
| `oracle-2l-p1-e2-d512k16` | cloze_open | 0/174 (0.0%) |
| `oracle-2l-p1-e2-d512k16` | cloze_mc | 50/174 (28.7%) |
| `oracle-2l-p1-e2-d512k16` | recall_far | 0/232 (0.0%) |
| `oracle-2l-p1-e2-d512k16` | recall_near | 0/87 (0.0%) |
| `oracle-2l-p1-e2-d512k16` | lm_block | BPB 2.5797 |

| family | arm | parent | diff pp | cluster CI pp | Holm p | harm | gain |
|---|---|---|---|---|---|---|---|
| cloze_open | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | 1 | False | False |
| cloze_mc | 28.7% | 22.4% | +6.32 | [2.299, 10.345] | 0.157 | False | False |
| recall_near | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | 1 | False | False |
| lm_block BPB | — | — | -0.0476 | [-0.051502, -0.043858] | — | False | True |

## Gate diagnostics (diagnostic only)

- gate_mean_tail 0.265653, gate_slow_mean_tail 0.247179, sf_norm_tail 10.473417, out_rms_tail 0.00594 → ENGAGED_GATES_OPEN

## Cost / timing

- train 52.9 s, eval 65.5 s; local GPU only (no rent, no push).

Honest port scope: single seed 20261224; fast is a 1.23M-token smoke (non-evidential); the completion readout was not ported (no streaming form); dk=512 is not parameter matched to the parent. See `pattern_separation_completion_protocol.md` section 5 for the pre-registered gate.

