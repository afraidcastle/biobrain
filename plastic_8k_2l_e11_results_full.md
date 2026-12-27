# E11 generalization stress test — 2L/8k selective memory-token interface (card `t_16d3eebf`)

- budget: **full** — E11 GENERALIZATION STRESS TEST at the pre-registered seed 20261226: 3 new arms (e11-cond-mem / e11-cond-mem-shuffled / e11-plain) on the 2L/8k skeleton, same interface as E10b/E10c, trained from scratch on the pre-registered 5-slot E11 mix (34,179 steps x 4,096 = 139,997,184 tokens/arm) and evaluated on the frozen E10b anchor suite + five new held-out generalization suites (axis1 held-out query templates, axis2 multi-fact K=1/2/4/8, axis3 gap 0/64/192/448/704 + same-entity/same-object distractor facts, axis4 natural prose query) + the frozen 8k ruler v1 language-health guard; single-seed PILOT; no 6L/8k port; honest negative accepted.
- reading: **`MEMTOKEN_MULTIFACT_FAILED`** (scope: FULL_BUDGET_PRE_REGISTERED_READING)
- seed 20261226 (data seed 20261224, plan seed 20261227, suite seed 20261228)
- objective: CE_ntp + 0.01 * mean_{5 slots} CE_fact(slot) (lam_fact 0.01, 5 fact slots: syn_poss, nat, multi, varied, gap)
- protocol: `plastic_8k_2l_e11_protocol.md`; module: `plastic_8k_2l_e11.py`

## Arms (standard plain-path frozen 8k ruler v1)

| arm | kind | params | env_step | val BPB | lm_block BPB | cloze_open | cloze_mc | recall_near | recall_far | attn mem (ruler) |
|---|---|---|---|---|---|---|---|---|---|---|
| e11-cond-mem | cond/mem | 7,017,728 | 34179 | 1.51769 | 1.56448 | 0.0172 | 0.6724 | 0.1609 | 21/232 | None |
| e11-cond-mem-shuffled | cond/shuffled | 7,017,728 | 34179 | 1.51918 | 1.56640 | 0.0230 | 0.6494 | 0.1494 | 17/232 | None |
| e11-plain | plain/plain | 6,786,816 | 34179 | 1.52215 | 1.56908 | 0.0172 | 0.6322 | 0.1264 | 18/232 | None |

## Anchor: frozen E10b early-fact test suite (600 tasks; Holm m=5, floor 30%, >= 90% target)

primary `e11-cond-mem[memory]` pooled top-1 **99.83%** (599/600); F-A..F-D cleared True, F-E cleared True, primary cleared True

| comparison | a acc | b acc | diff pp | cluster CI | task CI | p (Holm) | cleared |
|---|---|---|---|---|---|---|---|
| e11-cond-mem[memory]_vs_e11-cond-mem-shuffled[learned] | 0.9983 | 0.3767 | +62.17 | [58.234, 65.878] | [58.333, 66.0] | 0.0 | True |
| e11-cond-mem[memory]_vs_e10-param-plain[truncated] | 0.9983 | 0.3583 | +64.00 | [60.399, 67.633] | None | 0.0 | True |
| e11-cond-mem[memory]_vs_e10-plain[truncated] | 0.9983 | 0.3533 | +64.50 | [60.784, 68.138] | None | 0.0 | True |
| e11-cond-mem[memory]_vs_e10-plain[note] | 0.9983 | 0.4750 | +52.33 | [48.226, 56.406] | None | 0.0 | True |
| e11-cond-mem[memory]_vs_e11-cond-mem[memoff] | 0.9983 | 0.2967 | +70.17 | [66.552, 73.806] | [66.5, 73.667] | 0.0 | True |

## Generalization axes

### axis 1 — held-out query templates (trained fact template; 8 novel query phrasings x 40)

### axis1 pooled

primary acc 100.00% (320/320), threshold 0.6 met True, all 4 controls cleared True, passed True, collision_rate 0.0

| comparison | a acc | b acc | diff pp | cluster CI | task CI | p (Holm) | cleared |
|---|---|---|---|---|---|---|---|
| vs_shuffled_arm | 1.0000 | 0.2437 | +75.62 | [70.724, 80.303] | [70.938, 80.312] | 0.0 | True |
| vs_plain_truncated | 1.0000 | 0.2375 | +76.25 | [71.565, 80.665] | [71.555, 80.938] | 0.0 | True |
| vs_own_memoff | 1.0000 | 0.2594 | +74.06 | [69.04, 78.759] | [69.062, 78.75] | 0.0 | True |
| vs_plain_note | 1.0000 | 0.5094 | +49.06 | [44.0, 54.154] | [43.438, 54.375] | 0.0 | True |

| template | query template | primary | memoff | shuffled arm | plain trunc | plain note | stale eval |
|---|---|---|---|---|---|---|---|
| H0 | `Where was {name}'s {obj} kept? In the` | 1.0000 | 0.325 | 0.25 | 0.25 | 0.45 | 0.225 |
| H1 | `The {obj} of {name} was kept in the` | 1.0000 | 0.275 | 0.325 | 0.25 | 0.6 | 0.25 |
| H2 | `{name}'s {obj} was stored inside the` | 1.0000 | 0.15 | 0.15 | 0.15 | 0.3 | 0.2 |
| H3 | `In which place was {name}'s {obj} kept? The` | 1.0000 | 0.35 | 0.3 | 0.325 | 0.55 | 0.25 |
| H4 | `You will find {name}'s {obj} in the` | 1.0000 | 0.225 | 0.2 | 0.125 | 0.475 | 0.125 |
| H5 | `{name} kept the {obj} in the` | 1.0000 | 0.325 | 0.2 | 0.3 | 0.65 | 0.225 |
| H6 | `The place where {name}'s {obj} was kept is the` | 1.0000 | 0.2 | 0.25 | 0.275 | 0.525 | 0.125 |
| H7 | `Looking for {name}'s {obj}, you should go to the` | 1.0000 | 0.225 | 0.275 | 0.225 | 0.525 | 0.125 |

### axis 2 — multi-fact interference / capacity curve (K = 1, 2, 4, 8 simultaneous facts x 200)

| K | primary acc | threshold | met | controls cleared | passed | collision rate | collision share of errors | shuffled | memoff | plain trunc | plain note | stale eval |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1.0000 | 0.9 | True | True | True | 0.0 | None | 0.24 | 0.27 | 0.305 | 0.63 | 0.25 |
| 2 | 0.4700 | 0.8 | False | True | False | 0.465 | 0.8774 | 0.275 | 0.27 | 0.22 | 0.35 | 0.0 |
| 4 | 0.2500 | 0.6 | False | False | False | 0.75 | 1.0 | 0.27 | 0.255 | 0.255 | 0.295 | 0.0 |
| 8 | 0.2200 | 0.4 | False | False | False | 0.78 | 1.0 | 0.255 | 0.185 | 0.225 | 0.255 | 0.13 |

### axis2 K=1 comparison family

primary acc 100.00% (200/200), threshold 0.9 met True, all 4 controls cleared True, passed True, collision_rate 0.0

| comparison | a acc | b acc | diff pp | cluster CI | task CI | p (Holm) | cleared |
|---|---|---|---|---|---|---|---|
| vs_shuffled_arm | 1.0000 | 0.2400 | +76.00 | [69.791, 81.482] | [70.0, 82.0] | 0.0 | True |
| vs_plain_truncated | 1.0000 | 0.3050 | +69.50 | [63.076, 75.728] | [63.0, 75.5] | 0.0 | True |
| vs_own_memoff | 1.0000 | 0.2700 | +73.00 | [66.667, 79.0] | [66.5, 79.0] | 0.0 | True |
| vs_plain_note | 1.0000 | 0.6300 | +37.00 | [30.456, 43.815] | [30.5, 43.5] | 0.0 | True |

### axis2 K=2 comparison family

primary acc 47.00% (94/200), threshold 0.8 met False, all 4 controls cleared True, passed False, collision_rate 0.465

| comparison | a acc | b acc | diff pp | cluster CI | task CI | p (Holm) | cleared |
|---|---|---|---|---|---|---|---|
| vs_shuffled_arm | 0.4700 | 0.2750 | +19.50 | [10.204, 28.718] | [10.0, 28.5] | 0.000186 | True |
| vs_plain_truncated | 0.4700 | 0.2200 | +25.00 | [15.423, 34.171] | [16.0, 34.0] | 4e-06 | True |
| vs_own_memoff | 0.4700 | 0.2700 | +20.00 | [10.605, 29.146] | [11.0, 29.5] | 0.000165 | True |
| vs_plain_note | 0.4700 | 0.3500 | +12.00 | [1.896, 22.336] | [2.0, 22.0] | 0.025021 | True |

### axis2 K=4 comparison family

primary acc 25.00% (50/200), threshold 0.6 met False, all 4 controls cleared False, passed False, collision_rate 0.75

| comparison | a acc | b acc | diff pp | cluster CI | task CI | p (Holm) | cleared |
|---|---|---|---|---|---|---|---|
| vs_shuffled_arm | 0.2500 | 0.2700 | -2.00 | [-9.645, 5.941] | [-10.0, 5.5] | 1.0 | False |
| vs_plain_truncated | 0.2500 | 0.2550 | -0.50 | [-9.548, 8.416] | [-9.5, 8.0] | 1.0 | False |
| vs_own_memoff | 0.2500 | 0.2550 | -0.50 | [-8.654, 7.922] | [-9.5, 8.5] | 1.0 | False |
| vs_plain_note | 0.2500 | 0.2950 | -4.50 | [-13.727, 4.523] | [-13.5, 4.5] | 1.0 | False |

### axis2 K=8 comparison family

primary acc 22.00% (44/200), threshold 0.4 met False, all 4 controls cleared False, passed False, collision_rate 0.78

| comparison | a acc | b acc | diff pp | cluster CI | task CI | p (Holm) | cleared |
|---|---|---|---|---|---|---|---|
| vs_shuffled_arm | 0.2200 | 0.2550 | -3.50 | [-12.255, 4.717] | [-11.5, 5.0] | 1.0 | False |
| vs_plain_truncated | 0.2200 | 0.2250 | -0.50 | [-8.856, 7.844] | [-8.5, 7.5] | 1.0 | False |
| vs_own_memoff | 0.2200 | 0.1850 | +3.50 | [-4.188, 11.0] | [-5.0, 12.0] | 1.0 | False |
| vs_plain_note | 0.2200 | 0.2550 | -3.50 | [-11.893, 4.879] | [-12.0, 5.0] | 1.0 | False |

### axis 3a — longer writer gaps (A + g filler tokens inside the 768-token writer span; 120/bucket)

| gap g | primary acc | threshold | met | controls cleared | passed | collision rate | shuffled | memoff | plain trunc | plain note |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 1.0000 | 0.9 | True | True | True | 0.0 | 0.2333 | 0.2583 | 0.225 | 0.6417 |
| 64 | 0.9917 | 0.8 | True | True | True | 0.0 | 0.2167 | 0.275 | 0.2667 | 0.6167 |
| 192 | 0.9667 | 0.8 | True | True | True | 0.0 | 0.3 | 0.2833 | 0.2667 | 0.6 |
| 448 | 0.8667 | 0.8 | True | True | True | 0.0 | 0.2417 | 0.2083 | 0.275 | 0.6417 |
| 704 | 0.7250 | 0.6 | True | True | True | 0.0 | 0.2833 | 0.2583 | 0.2667 | 0.5667 |

### axis3_gap g=0 comparison family

primary acc 100.00% (120/120), threshold 0.9 met True, all 4 controls cleared True, passed True, collision_rate 0.0

| comparison | a acc | b acc | diff pp | cluster CI | task CI | p (Holm) | cleared |
|---|---|---|---|---|---|---|---|
| vs_shuffled_arm | 1.0000 | 0.2333 | +76.67 | [68.75, 84.299] | [69.167, 84.167] | 0.0 | True |
| vs_plain_truncated | 1.0000 | 0.2250 | +77.50 | [69.767, 84.615] | [70.0, 85.0] | 0.0 | True |
| vs_own_memoff | 1.0000 | 0.2583 | +74.17 | [65.833, 81.82] | [65.833, 81.667] | 0.0 | True |
| vs_plain_note | 1.0000 | 0.6417 | +35.83 | [27.586, 43.861] | [27.5, 44.167] | 0.0 | True |

### axis3_gap g=64 comparison family

primary acc 99.17% (119/120), threshold 0.8 met True, all 4 controls cleared True, passed True, collision_rate 0.0

| comparison | a acc | b acc | diff pp | cluster CI | task CI | p (Holm) | cleared |
|---|---|---|---|---|---|---|---|
| vs_shuffled_arm | 0.9917 | 0.2167 | +77.50 | [69.91, 84.615] | [70.0, 85.0] | 0.0 | True |
| vs_plain_truncated | 0.9917 | 0.2667 | +72.50 | [64.286, 80.0] | [64.167, 80.0] | 0.0 | True |
| vs_own_memoff | 0.9917 | 0.2750 | +71.67 | [62.185, 80.166] | [63.333, 79.167] | 0.0 | True |
| vs_plain_note | 0.9917 | 0.6167 | +37.50 | [29.06, 46.218] | [29.167, 46.667] | 0.0 | True |

### axis3_gap g=192 comparison family

primary acc 96.67% (116/120), threshold 0.8 met True, all 4 controls cleared True, passed True, collision_rate 0.0

| comparison | a acc | b acc | diff pp | cluster CI | task CI | p (Holm) | cleared |
|---|---|---|---|---|---|---|---|
| vs_shuffled_arm | 0.9667 | 0.3000 | +66.67 | [57.255, 75.862] | [57.5, 75.833] | 0.0 | True |
| vs_plain_truncated | 0.9667 | 0.2667 | +70.00 | [61.193, 78.226] | [60.0, 78.333] | 0.0 | True |
| vs_own_memoff | 0.9667 | 0.2833 | +68.33 | [58.974, 77.311] | [59.167, 77.5] | 0.0 | True |
| vs_plain_note | 0.9667 | 0.6000 | +36.67 | [27.731, 45.602] | [26.667, 46.667] | 0.0 | True |

### axis3_gap g=448 comparison family

primary acc 86.67% (104/120), threshold 0.8 met True, all 4 controls cleared True, passed True, collision_rate 0.0

| comparison | a acc | b acc | diff pp | cluster CI | task CI | p (Holm) | cleared |
|---|---|---|---|---|---|---|---|
| vs_shuffled_arm | 0.8667 | 0.2417 | +62.50 | [51.695, 72.5] | [51.667, 73.333] | 0.0 | True |
| vs_plain_truncated | 0.8667 | 0.2750 | +59.17 | [49.557, 68.614] | [49.167, 69.167] | 0.0 | True |
| vs_own_memoff | 0.8667 | 0.2083 | +65.83 | [55.737, 75.592] | [56.667, 75.0] | 0.0 | True |
| vs_plain_note | 0.8667 | 0.6417 | +22.50 | [12.307, 33.058] | [11.667, 33.333] | 9.8e-05 | True |

### axis3_gap g=704 comparison family

primary acc 72.50% (87/120), threshold 0.6 met True, all 4 controls cleared True, passed True, collision_rate 0.0

| comparison | a acc | b acc | diff pp | cluster CI | task CI | p (Holm) | cleared |
|---|---|---|---|---|---|---|---|
| vs_shuffled_arm | 0.7250 | 0.2833 | +44.17 | [31.355, 56.669] | [31.667, 55.833] | 0.0 | True |
| vs_plain_truncated | 0.7250 | 0.2667 | +45.83 | [34.426, 57.018] | [34.167, 57.5] | 0.0 | True |
| vs_own_memoff | 0.7250 | 0.2583 | +46.67 | [35.246, 57.724] | [35.0, 58.333] | 0.0 | True |
| vs_plain_note | 0.7250 | 0.5667 | +15.83 | [4.274, 27.731] | [3.333, 27.521] | 0.016348 | True |

### axis 3b — distractor facts with the same entity / same object

| kind | primary acc | threshold | met | controls cleared | passed | collision rate | shuffled | memoff | plain trunc | plain note | stale eval |
|---|---|---|---|---|---|---|---|---|---|---|---|
| distract_entity | 0.4400 | 0.7 | False | False | False | 0.535 | 0.265 | 0.29 | 0.24 | 0.42 | 0.0 |
| distract_object | 0.4250 | 0.7 | False | False | False | 0.52 | 0.315 | 0.205 | 0.285 | 0.375 | 0.0 |

### axis3_distract distract_entity comparison family

primary acc 44.00% (88/200), threshold 0.7 met False, all 4 controls cleared False, passed False, collision_rate 0.535

| comparison | a acc | b acc | diff pp | cluster CI | task CI | p (Holm) | cleared |
|---|---|---|---|---|---|---|---|
| vs_shuffled_arm | 0.4400 | 0.2650 | +17.50 | [8.695, 26.263] | [9.0, 26.0] | 0.000465 | True |
| vs_plain_truncated | 0.4400 | 0.2400 | +20.00 | [11.282, 28.294] | [10.5, 29.5] | 0.000316 | True |
| vs_own_memoff | 0.4400 | 0.2900 | +15.00 | [5.555, 24.457] | [5.5, 25.0] | 0.009238 | True |
| vs_plain_note | 0.4400 | 0.4200 | +2.00 | [-8.586, 12.936] | [-9.0, 13.0] | 0.791007 | False |

### axis3_distract distract_object comparison family

primary acc 42.50% (85/200), threshold 0.7 met False, all 4 controls cleared False, passed False, collision_rate 0.52

| comparison | a acc | b acc | diff pp | cluster CI | task CI | p (Holm) | cleared |
|---|---|---|---|---|---|---|---|
| vs_shuffled_arm | 0.4250 | 0.3150 | +11.00 | [2.97, 18.974] | [3.0, 19.0] | 0.02816 | True |
| vs_plain_truncated | 0.4250 | 0.2850 | +14.00 | [3.431, 24.743] | [4.0, 23.5] | 0.025251 | True |
| vs_own_memoff | 0.4250 | 0.2050 | +22.00 | [11.795, 31.938] | [13.0, 31.0] | 4e-05 | True |
| vs_plain_note | 0.4250 | 0.3750 | +5.00 | [-6.533, 16.281] | [-5.0, 15.5] | 0.407486 | False |

### axis 4 — natural prose query (real val-book sentence containing the entity + frozen NAT_QUERY cue)

### axis4 pooled

primary acc 100.00% (200/200), threshold 0.6 met True, all 4 controls cleared True, passed True, collision_rate 0.0

| comparison | a acc | b acc | diff pp | cluster CI | task CI | p (Holm) | cleared |
|---|---|---|---|---|---|---|---|
| vs_shuffled_arm | 1.0000 | 0.2350 | +76.50 | [70.157, 82.234] | [70.5, 82.0] | 0.0 | True |
| vs_plain_truncated | 1.0000 | 0.2050 | +79.50 | [73.529, 85.0] | [73.5, 85.0] | 0.0 | True |
| vs_own_memoff | 1.0000 | 0.2400 | +76.00 | [70.098, 81.683] | [70.0, 82.0] | 0.0 | True |
| vs_plain_note | 1.0000 | 0.2500 | +75.00 | [68.837, 80.693] | [68.5, 81.0] | 0.0 | True |

## Language-health guard (frozen 8k ruler v1, standard plain path)

| comparison | bpb arm | bpb ref | diff | CI | NI cleared | harm |
|---|---|---|---|---|---|---|
| e11-cond-mem_vs_e10-plain | 1.56448 | 1.56778 | -0.00330 | None | True | False |
| e11-cond-mem_vs_e10-param-plain | 1.56448 | 1.56431 | +0.00017 | None | True | False |
| e11-cond-mem-shuffled_vs_e10-plain | 1.56640 | 1.56778 | -0.00138 | None | True | False |
| e11-plain_vs_e10-plain | 1.56908 | 1.56778 | +0.00130 | None | True | False |

| no-harm family | e11-cond-mem | e11-cond-mem-shuffled | e11-plain |
|---|---|---|---|
| cloze_open | 0.0172 vs 0.0172 (p_H 1.0, harm False) | 0.0230 vs 0.0172 (p_H 1.0, harm False) | 0.0172 vs 0.0172 (p_H 1.0, harm False) |
| cloze_mc | 0.6724 vs 0.6724 (p_H 1.0, harm False) | 0.6494 vs 0.6724 (p_H 1.0, harm False) | 0.6322 vs 0.6724 (p_H 1.0, harm False) |
| recall_near | 0.1609 vs 0.1724 (p_H 1.0, harm False) | 0.1494 vs 0.1724 (p_H 1.0, harm False) | 0.1264 vs 0.1724 (p_H 1.0, harm False) |

- language_ok: **True**; retention_ok True; memoff_parity_ok True; harm arms []
- retention guard: {'e11-cond-mem': {'lm_block_no_harm': True, 'no_harm_families_clean': True, 'healthy': True}, 'e11-cond-mem-shuffled': {'lm_block_no_harm': True, 'no_harm_families_clean': True, 'healthy': True}, 'e11-plain': {'lm_block_no_harm': True, 'no_harm_families_clean': True, 'healthy': True}}
- @memoff parity: {'bpb_standard': 1.56448, 'bpb_memoff': 1.56448, 'diff_standard_minus_memoff': 0.0, 'row_identical_to_standard': True, 'bpb_memoff_vs_e10_plain_plus_margin': -0.0033, 'ok': True}
- forced-memory stress (`e11-cond-mem@forced_mem`, descriptive): lm_block diff +0.31328 BPB CI [0.30029, 0.325802]; harms language **True**

## Secondary recall_far (Holm m=3; floor 5%)

- e11-cond-mem_vs_e10-plain: 0.0905 vs 0.0776 (diff +1.29 pp, CI [-0.431, 3.017], p_H 1.0, cleared False, harm False)
- e11-cond-mem_vs_e10-param-plain: 0.0905 vs 0.0862 (diff +0.43 pp, CI [-2.155, 3.017], p_H 1.0, cleared False, harm False)
- e11-cond-mem_vs_e8-p0-obj001: point only {'a_acc': 0.0905, 'b_acc': 0.0819}

## Reading

- reading: **`MEMTOKEN_MULTIFACT_FAILED`**
- mechanical full-rule label: `MEMTOKEN_MULTIFACT_FAILED` (failed_axes ['multifact', 'distractor', 'axis2', 'axis3_distract', 'axis2_collision', 'distract_collision'])
- detail: audit_ok True, anchor_ok True (top-1 0.9983), lang_harm False, lang_ok True
- primary axis accuracies: {'anchor': 0.9983, 'axis1': 1.0, 'axis2_K1': 1.0, 'axis2_K2': 0.47, 'axis2_K4': 0.25, 'axis2_K8': 0.22, 'axis3_gap_0': 1.0, 'axis3_gap_64': 0.9917, 'axis3_gap_192': 0.9667, 'axis3_gap_448': 0.8667, 'axis3_gap_704': 0.725, 'axis3_distract_entity': 0.44, 'axis3_distract_object': 0.425, 'axis4': 1.0}
- axis thresholds met: {'axis1': True, 'axis2': False, 'axis3_gap': True, 'axis3_distract': False, 'axis4': True}
- axis controls cleared: {'axis1': True, 'axis2': False, 'axis3_gap': True, 'axis3_distract': False, 'axis4': True}
- axis collision bars: {'axis2_k8': False, 'distract': False}

## Honesty notes (pre-registered)

- single-seed PILOT at seed 20261226; replication at an independent seed is required before any 16k/6L port decision; no 6L/8k port work was done.
- the interface code (MemPosTwoLLM, writer, forward_with_memory, ruler scorer) is the E10b/E10c code (imported read-only); init-digit equality with E10c at seed 20261225 is audited.
- E11 changes the training mix (5 fact slots: single possessive, natural sentence, multi-fact K=2/4, training-only varied templates, writer gap 64/192/448) and the evaluation taskbed; the frozen E10b 600-task suite is the in-distribution anchor; read-only E10 refs remain the language-health comparators.
- forced-memory stress is descriptive: if standard conditional eval is clean but forced memory harms, the interface is safe only when query-gated.
