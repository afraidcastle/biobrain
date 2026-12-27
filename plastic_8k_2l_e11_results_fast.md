# E11 generalization stress test — 2L/8k selective memory-token interface (card `t_16d3eebf`)

- budget: **fast** — FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE — 300 steps x 4,096 = 1,228,800 tokens (0.17-0.18 tok/param, far below Chinchilla); pre-registered fast gate only; NOT semantic evidence about the E11 generalization stress test.
- reading: **`FAST_GATE_PASSED_RUN_FULL_ON_RENTAL`** (scope: FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE)
- seed 20261226 (data seed 20261224, plan seed 20261227, suite seed 20261228)
- objective: CE_ntp + 0.01 * mean_{5 slots} CE_fact(slot) (lam_fact 0.01, 5 fact slots: syn_poss, nat, multi, varied, gap)
- protocol: `plastic_8k_2l_e11_protocol.md`; module: `plastic_8k_2l_e11.py`

## Fast gate

- i_all_completed_finite_loss_decreased: **True**
- ii_mechanism_engaged: **True**
- iii_objective_language_sanity: **True**
- iv_audit_ok: **True**
- verdict: **`FAST_GATE_PASSED_RUN_FULL_ON_RENTAL`** (bpb primary plain path 2.28030 vs E10 fast plain 2.27801 / E8 fast 2.27627; mechanism {'e11-cond-mem': {'mem_norm_tail': 0.27514978249867755, 'mem_task_diff_tail': 0.03272942701975504, 'attn_last_L0_tail': 0.5365522702534994, 'attn_last_L1_tail': 0.40428120891253155}, 'e11-cond-mem-shuffled': {'mem_norm_tail': 0.27332870165507, 'mem_task_diff_tail': 0.03385168934861819, 'attn_last_L0_tail': 0.5354240338007609, 'attn_last_L1_tail': 0.41155362129211426}})

## Arms (standard plain-path frozen 8k ruler v1)

| arm | kind | params | env_step | val BPB | lm_block BPB | cloze_open | cloze_mc | recall_near | recall_far | attn mem (ruler) |
|---|---|---|---|---|---|---|---|---|---|---|
| e11-cond-mem | cond/mem | 7,017,728 | 300 | 2.25827 | 2.28030 | 0.0000 | 0.3333 | 0.0345 | 7/232 | None |
| e11-cond-mem-shuffled | cond/shuffled | 7,017,728 | 300 | 2.25829 | 2.28032 | 0.0000 | 0.3333 | 0.0345 | 7/232 | None |
| e11-plain | plain/plain | 6,786,816 | 300 | 2.25883 | 2.28071 | 0.0000 | 0.3333 | 0.0345 | 7/232 | None |

## Anchor: frozen E10b early-fact test suite (600 tasks; Holm m=5, floor 30%, >= 90% target)

primary `e11-cond-mem[memory]` pooled top-1 **35.17%** (211/600); F-A..F-D cleared False, F-E cleared False, primary cleared False

| comparison | a acc | b acc | diff pp | cluster CI | task CI | p (Holm) | cleared |
|---|---|---|---|---|---|---|---|
| e11-cond-mem[memory]_vs_e11-cond-mem-shuffled[learned] | 0.3517 | 0.3483 | +0.33 | [0.0, 0.847] | [0.0, 0.833] | 1.0 | False |
| e11-cond-mem[memory]_vs_e10-param-plain[truncated] | 0.3517 | 0.3433 | +0.83 | [-3.396, 5.04] | [-3.5, 5.0] | 1.0 | False |
| e11-cond-mem[memory]_vs_e10-plain[truncated] | 0.3517 | 0.3550 | -0.33 | [-4.606, 3.865] | [-5.0, 4.167] | 1.0 | False |
| e11-cond-mem[memory]_vs_e10-plain[note] | 0.3517 | 0.3483 | +0.33 | [-4.006, 4.626] | [-4.004, 4.833] | 1.0 | False |
| e11-cond-mem[memory]_vs_e11-cond-mem[memoff] | 0.3517 | 0.3433 | +0.83 | [-3.621, 5.107] | [-3.667, 5.167] | 1.0 | False |

## Generalization axes

### axis 1 — held-out query templates (trained fact template; 8 novel query phrasings x 40)

### axis1 pooled

primary acc 22.81% (73/320), threshold 0.6 met False, all 4 controls cleared False, passed False, collision_rate 0.0

| comparison | a acc | b acc | diff pp | cluster CI | task CI | p (Holm) | cleared |
|---|---|---|---|---|---|---|---|
| vs_shuffled_arm | 0.2281 | 0.2313 | -0.31 | [-1.479, 0.645] | [-1.25, 0.625] | 1.0 | False |
| vs_plain_truncated | 0.2281 | 0.2469 | -1.88 | [-7.619, 4.088] | [-7.812, 3.75] | 1.0 | False |
| vs_own_memoff | 0.2281 | 0.2687 | -4.06 | [-10.77, 2.565] | [-10.625, 2.5] | 1.0 | False |
| vs_plain_note | 0.2281 | 0.2375 | -0.94 | [-6.33, 4.747] | [-6.25, 4.375] | 1.0 | False |

| template | query template | primary | memoff | shuffled arm | plain trunc | plain note | stale eval |
|---|---|---|---|---|---|---|---|
| H0 | `Where was {name}'s {obj} kept? In the` | 0.2500 | 0.325 | 0.275 | 0.3 | 0.225 | 0.25 |
| H1 | `The {obj} of {name} was kept in the` | 0.2750 | 0.25 | 0.275 | 0.3 | 0.3 | 0.275 |
| H2 | `{name}'s {obj} was stored inside the` | 0.2000 | 0.225 | 0.2 | 0.125 | 0.125 | 0.2 |
| H3 | `In which place was {name}'s {obj} kept? The` | 0.2250 | 0.275 | 0.225 | 0.225 | 0.25 | 0.225 |
| H4 | `You will find {name}'s {obj} in the` | 0.2250 | 0.3 | 0.225 | 0.2 | 0.2 | 0.225 |
| H5 | `{name} kept the {obj} in the` | 0.3000 | 0.275 | 0.325 | 0.25 | 0.275 | 0.3 |
| H6 | `The place where {name}'s {obj} was kept is the` | 0.1000 | 0.3 | 0.1 | 0.325 | 0.275 | 0.1 |
| H7 | `Looking for {name}'s {obj}, you should go to the` | 0.2500 | 0.2 | 0.225 | 0.25 | 0.25 | 0.225 |

### axis 2 — multi-fact interference / capacity curve (K = 1, 2, 4, 8 simultaneous facts x 200)

| K | primary acc | threshold | met | controls cleared | passed | collision rate | collision share of errors | shuffled | memoff | plain trunc | plain note | stale eval |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.2150 | 0.9 | False | False | False | 0.0 | 0.0 | 0.215 | 0.28 | 0.255 | 0.255 | 0.205 |
| 2 | 0.2200 | 0.8 | False | False | False | 0.295 | 0.3782 | 0.22 | 0.215 | 0.23 | 0.24 | 0.21 |
| 4 | 0.2250 | 0.6 | False | False | False | 0.775 | 1.0 | 0.225 | 0.24 | 0.27 | 0.275 | 0.22 |
| 8 | 0.2250 | 0.4 | False | False | False | 0.775 | 1.0 | 0.22 | 0.25 | 0.235 | 0.225 | 0.23 |

### axis2 K=1 comparison family

primary acc 21.50% (43/200), threshold 0.9 met False, all 4 controls cleared False, passed False, collision_rate 0.0

| comparison | a acc | b acc | diff pp | cluster CI | task CI | p (Holm) | cleared |
|---|---|---|---|---|---|---|---|
| vs_shuffled_arm | 0.2150 | 0.2150 | +0.00 | [-1.493, 1.463] | [-1.5, 1.5] | 1.0 | False |
| vs_plain_truncated | 0.2150 | 0.2550 | -4.00 | [-11.5, 3.093] | [-11.0, 3.0] | 0.936981 | False |
| vs_own_memoff | 0.2150 | 0.2800 | -6.50 | [-14.286, 1.005] | [-15.0, 1.5] | 0.592128 | False |
| vs_plain_note | 0.2150 | 0.2550 | -4.00 | [-10.881, 2.564] | [-11.0, 3.0] | 0.936981 | False |

### axis2 K=2 comparison family

primary acc 22.00% (44/200), threshold 0.8 met False, all 4 controls cleared False, passed False, collision_rate 0.295

| comparison | a acc | b acc | diff pp | cluster CI | task CI | p (Holm) | cleared |
|---|---|---|---|---|---|---|---|
| vs_shuffled_arm | 0.2200 | 0.2200 | +0.00 | [-1.493, 1.463] | [-1.5, 1.5] | 1.0 | False |
| vs_plain_truncated | 0.2200 | 0.2300 | -1.00 | [-7.653, 5.642] | [-7.5, 5.5] | 1.0 | False |
| vs_own_memoff | 0.2200 | 0.2150 | +0.50 | [-6.952, 8.29] | [-7.5, 8.5] | 1.0 | False |
| vs_plain_note | 0.2200 | 0.2400 | -2.00 | [-7.895, 3.941] | [-8.0, 4.0] | 1.0 | False |

### axis2 K=4 comparison family

primary acc 22.50% (45/200), threshold 0.6 met False, all 4 controls cleared False, passed False, collision_rate 0.775

| comparison | a acc | b acc | diff pp | cluster CI | task CI | p (Holm) | cleared |
|---|---|---|---|---|---|---|---|
| vs_shuffled_arm | 0.2250 | 0.2250 | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1.0 | False |
| vs_plain_truncated | 0.2250 | 0.2700 | -4.50 | [-11.006, 2.463] | [-11.5, 2.5] | 0.787314 | False |
| vs_own_memoff | 0.2250 | 0.2400 | -1.50 | [-9.501, 6.5] | [-9.5, 6.5] | 1.0 | False |
| vs_plain_note | 0.2250 | 0.2750 | -5.00 | [-11.34, 1.478] | [-11.5, 1.5] | 0.696684 | False |

### axis2 K=8 comparison family

primary acc 22.50% (45/200), threshold 0.4 met False, all 4 controls cleared False, passed False, collision_rate 0.775

| comparison | a acc | b acc | diff pp | cluster CI | task CI | p (Holm) | cleared |
|---|---|---|---|---|---|---|---|
| vs_shuffled_arm | 0.2250 | 0.2200 | +0.50 | [-1.02, 2.326] | [-1.0, 2.5] | 1.0 | False |
| vs_plain_truncated | 0.2250 | 0.2350 | -1.00 | [-7.772, 5.971] | [-8.0, 6.0] | 1.0 | False |
| vs_own_memoff | 0.2250 | 0.2500 | -2.50 | [-9.896, 5.155] | [-10.0, 5.0] | 1.0 | False |
| vs_plain_note | 0.2250 | 0.2250 | +0.00 | [-6.634, 6.772] | [-6.5, 6.5] | 1.0 | False |

### axis 3a — longer writer gaps (A + g filler tokens inside the 768-token writer span; 120/bucket)

| gap g | primary acc | threshold | met | controls cleared | passed | collision rate | shuffled | memoff | plain trunc | plain note |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.2750 | 0.9 | False | False | False | 0.0 | 0.2833 | 0.25 | 0.25 | 0.2917 |
| 64 | 0.2417 | 0.8 | False | False | False | 0.0 | 0.2417 | 0.275 | 0.2667 | 0.2667 |
| 192 | 0.2000 | 0.8 | False | False | False | 0.0 | 0.2083 | 0.2083 | 0.2083 | 0.275 |
| 448 | 0.1917 | 0.8 | False | False | False | 0.0 | 0.1917 | 0.2167 | 0.2083 | 0.2167 |
| 704 | 0.2500 | 0.6 | False | False | False | 0.0 | 0.2417 | 0.25 | 0.2167 | 0.25 |

### axis3_gap g=0 comparison family

primary acc 27.50% (33/120), threshold 0.9 met False, all 4 controls cleared False, passed False, collision_rate 0.0

| comparison | a acc | b acc | diff pp | cluster CI | task CI | p (Holm) | cleared |
|---|---|---|---|---|---|---|---|
| vs_shuffled_arm | 0.2750 | 0.2833 | -0.83 | [-2.565, 0.0] | [-2.5, 0.0] | 1.0 | False |
| vs_plain_truncated | 0.2750 | 0.2500 | +2.50 | [-7.826, 12.727] | [-7.5, 11.667] | 1.0 | False |
| vs_own_memoff | 0.2750 | 0.2500 | +2.50 | [-9.566, 14.516] | [-8.333, 14.167] | 1.0 | False |
| vs_plain_note | 0.2750 | 0.2917 | -1.67 | [-10.436, 7.018] | [-10.0, 6.667] | 1.0 | False |

### axis3_gap g=64 comparison family

primary acc 24.17% (29/120), threshold 0.8 met False, all 4 controls cleared False, passed False, collision_rate 0.0

| comparison | a acc | b acc | diff pp | cluster CI | task CI | p (Holm) | cleared |
|---|---|---|---|---|---|---|---|
| vs_shuffled_arm | 0.2417 | 0.2417 | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1.0 | False |
| vs_plain_truncated | 0.2417 | 0.2667 | -2.50 | [-12.097, 7.144] | [-12.5, 7.5] | 1.0 | False |
| vs_own_memoff | 0.2417 | 0.2750 | -3.33 | [-14.286, 7.5] | [-14.167, 7.5] | 1.0 | False |
| vs_plain_note | 0.2417 | 0.2667 | -2.50 | [-11.207, 6.349] | [-11.667, 5.833] | 1.0 | False |

### axis3_gap g=192 comparison family

primary acc 20.00% (24/120), threshold 0.8 met False, all 4 controls cleared False, passed False, collision_rate 0.0

| comparison | a acc | b acc | diff pp | cluster CI | task CI | p (Holm) | cleared |
|---|---|---|---|---|---|---|---|
| vs_shuffled_arm | 0.2000 | 0.2083 | -0.83 | [-3.906, 1.755] | [-4.167, 1.667] | 1.0 | False |
| vs_plain_truncated | 0.2000 | 0.2083 | -0.83 | [-9.649, 8.198] | [-10.0, 9.167] | 1.0 | False |
| vs_own_memoff | 0.2000 | 0.2083 | -0.83 | [-10.925, 8.943] | [-11.667, 10.0] | 1.0 | False |
| vs_plain_note | 0.2000 | 0.2750 | -7.50 | [-15.833, 0.82] | [-16.667, 1.667] | 0.544184 | False |

### axis3_gap g=448 comparison family

primary acc 19.17% (23/120), threshold 0.8 met False, all 4 controls cleared False, passed False, collision_rate 0.0

| comparison | a acc | b acc | diff pp | cluster CI | task CI | p (Holm) | cleared |
|---|---|---|---|---|---|---|---|
| vs_shuffled_arm | 0.1917 | 0.1917 | +0.00 | [-3.39, 3.333] | [-3.333, 3.333] | 1.0 | False |
| vs_plain_truncated | 0.1917 | 0.2083 | -1.67 | [-10.811, 7.2] | [-10.833, 7.5] | 1.0 | False |
| vs_own_memoff | 0.1917 | 0.2167 | -2.50 | [-11.712, 6.452] | [-12.5, 6.667] | 1.0 | False |
| vs_plain_note | 0.1917 | 0.2167 | -2.50 | [-11.114, 5.785] | [-10.021, 5.833] | 1.0 | False |

### axis3_gap g=704 comparison family

primary acc 25.00% (30/120), threshold 0.6 met False, all 4 controls cleared False, passed False, collision_rate 0.0

| comparison | a acc | b acc | diff pp | cluster CI | task CI | p (Holm) | cleared |
|---|---|---|---|---|---|---|---|
| vs_shuffled_arm | 0.2500 | 0.2417 | +0.83 | [-1.725, 3.848] | [-1.667, 4.167] | 1.0 | False |
| vs_plain_truncated | 0.2500 | 0.2167 | +3.33 | [-5.602, 11.966] | [-5.833, 12.5] | 1.0 | False |
| vs_own_memoff | 0.2500 | 0.2500 | +0.00 | [-9.324, 9.169] | [-10.0, 10.0] | 1.0 | False |
| vs_plain_note | 0.2500 | 0.2500 | +0.00 | [-8.696, 8.333] | [-8.333, 8.333] | 1.0 | False |

### axis 3b — distractor facts with the same entity / same object

| kind | primary acc | threshold | met | controls cleared | passed | collision rate | shuffled | memoff | plain trunc | plain note | stale eval |
|---|---|---|---|---|---|---|---|---|---|---|---|
| distract_entity | 0.2500 | 0.7 | False | False | False | 0.265 | 0.245 | 0.265 | 0.27 | 0.265 | 0.25 |
| distract_object | 0.2300 | 0.7 | False | False | False | 0.24 | 0.22 | 0.26 | 0.24 | 0.235 | 0.23 |

### axis3_distract distract_entity comparison family

primary acc 25.00% (50/200), threshold 0.7 met False, all 4 controls cleared False, passed False, collision_rate 0.265

| comparison | a acc | b acc | diff pp | cluster CI | task CI | p (Holm) | cleared |
|---|---|---|---|---|---|---|---|
| vs_shuffled_arm | 0.2500 | 0.2450 | +0.50 | [0.0, 1.587] | [0.0, 1.5] | 1.0 | False |
| vs_plain_truncated | 0.2500 | 0.2700 | -2.00 | [-9.14, 5.236] | [-9.5, 5.013] | 1.0 | False |
| vs_own_memoff | 0.2500 | 0.2650 | -1.50 | [-9.794, 6.966] | [-10.0, 7.0] | 1.0 | False |
| vs_plain_note | 0.2500 | 0.2650 | -1.50 | [-7.982, 5.026] | [-8.0, 5.0] | 1.0 | False |

### axis3_distract distract_object comparison family

primary acc 23.00% (46/200), threshold 0.7 met False, all 4 controls cleared False, passed False, collision_rate 0.24

| comparison | a acc | b acc | diff pp | cluster CI | task CI | p (Holm) | cleared |
|---|---|---|---|---|---|---|---|
| vs_shuffled_arm | 0.2300 | 0.2200 | +1.00 | [0.0, 2.604] | [0.0, 2.5] | 1.0 | False |
| vs_plain_truncated | 0.2300 | 0.2400 | -1.00 | [-9.045, 6.468] | [-9.0, 6.5] | 1.0 | False |
| vs_own_memoff | 0.2300 | 0.2600 | -3.00 | [-11.5, 5.0] | [-11.0, 5.0] | 1.0 | False |
| vs_plain_note | 0.2300 | 0.2350 | -0.50 | [-7.853, 6.468] | [-7.5, 6.5] | 1.0 | False |

### axis 4 — natural prose query (real val-book sentence containing the entity + frozen NAT_QUERY cue)

### axis4 pooled

primary acc 26.00% (52/200), threshold 0.6 met False, all 4 controls cleared False, passed False, collision_rate 0.0

| comparison | a acc | b acc | diff pp | cluster CI | task CI | p (Holm) | cleared |
|---|---|---|---|---|---|---|---|
| vs_shuffled_arm | 0.2600 | 0.2600 | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1.0 | False |
| vs_plain_truncated | 0.2600 | 0.2700 | -1.00 | [-5.181, 3.077] | [-5.0, 3.0] | 1.0 | False |
| vs_own_memoff | 0.2600 | 0.2500 | +1.00 | [-2.476, 4.478] | [-2.5, 4.5] | 1.0 | False |
| vs_plain_note | 0.2600 | 0.2800 | -2.00 | [-5.79, 1.531] | [-5.5, 1.5] | 1.0 | False |

## Language-health guard (frozen 8k ruler v1, standard plain path)

| comparison | bpb arm | bpb ref | diff | CI | NI cleared | harm |
|---|---|---|---|---|---|---|
| e11-cond-mem_vs_e10-plain | 2.28030 | 2.27801 | +0.00229 | [0.000905, 0.003759] | True | False |
| e11-cond-mem_vs_e10-param-plain | 2.28030 | 2.27735 | +0.00295 | [0.00188, 0.004057] | True | False |
| e11-cond-mem-shuffled_vs_e10-plain | 2.28032 | 2.27801 | +0.00231 | [0.000927, 0.003781] | True | False |
| e11-plain_vs_e10-plain | 2.28071 | 2.27801 | +0.00271 | [0.001364, 0.004157] | True | False |

| no-harm family | e11-cond-mem | e11-cond-mem-shuffled | e11-plain |
|---|---|---|---|
| cloze_open | 0.0000 vs 0.0000 (p_H 1.0, harm False) | 0.0000 vs 0.0000 (p_H 1.0, harm False) | 0.0000 vs 0.0000 (p_H 1.0, harm False) |
| cloze_mc | 0.3333 vs 0.3161 (p_H 1.0, harm False) | 0.3333 vs 0.3161 (p_H 1.0, harm False) | 0.3333 vs 0.3161 (p_H 1.0, harm False) |
| recall_near | 0.0345 vs 0.0345 (p_H 1.0, harm False) | 0.0345 vs 0.0345 (p_H 1.0, harm False) | 0.0345 vs 0.0345 (p_H 1.0, harm False) |

- language_ok: **True**; retention_ok True; memoff_parity_ok True; harm arms []
- retention guard: {'e11-cond-mem': {'lm_block_no_harm': True, 'no_harm_families_clean': True, 'healthy': True}, 'e11-cond-mem-shuffled': {'lm_block_no_harm': True, 'no_harm_families_clean': True, 'healthy': True}, 'e11-plain': {'lm_block_no_harm': True, 'no_harm_families_clean': True, 'healthy': True}}
- @memoff parity: {'bpb_standard': 2.2803, 'bpb_memoff': 2.2803, 'diff_standard_minus_memoff': 0.0, 'row_identical_to_standard': True, 'bpb_memoff_vs_e10_plain_plus_margin': 0.00229, 'ok': True}
- forced-memory stress (`e11-cond-mem@forced_mem`, descriptive): lm_block diff +0.03047 BPB CI [0.028693, 0.032147]; harms language **True**

## Secondary recall_far (Holm m=3; floor 5%)

- e11-cond-mem_vs_e10-plain: 0.0302 vs 0.0345 (diff -0.43 pp, CI [-1.293, 0.0], p_H 1.0, cleared False, harm False)
- e11-cond-mem_vs_e10-param-plain: 0.0302 vs 0.0345 (diff -0.43 pp, CI [-1.293, 0.0], p_H 1.0, cleared False, harm False)
- e11-cond-mem_vs_e8-p0-obj001: point only {'a_acc': 0.0302, 'b_acc': 0.0819}

## Reading

- reading: **`FAST_GATE_PASSED_RUN_FULL_ON_RENTAL`**
- mechanical full-rule label: `MEMTOKEN_ANCHOR_FAILED` (failed_axes ['anchor', 'template_only', 'multifact', 'gap', 'distractor', 'natquery', 'axis1', 'axis2', 'axis3_gap', 'axis3_distract', 'axis4', 'axis2_collision', 'distract_collision'])
- detail: audit_ok True, anchor_ok False (top-1 0.3517), lang_harm False, lang_ok True
- primary axis accuracies: {'anchor': 0.3517, 'axis1': 0.2281, 'axis2_K1': 0.215, 'axis2_K2': 0.22, 'axis2_K4': 0.225, 'axis2_K8': 0.225, 'axis3_gap_0': 0.275, 'axis3_gap_64': 0.2417, 'axis3_gap_192': 0.2, 'axis3_gap_448': 0.1917, 'axis3_gap_704': 0.25, 'axis3_distract_entity': 0.25, 'axis3_distract_object': 0.23, 'axis4': 0.26}
- axis thresholds met: {'axis1': False, 'axis2': False, 'axis3_gap': False, 'axis3_distract': False, 'axis4': False}
- axis controls cleared: {'axis1': False, 'axis2': False, 'axis3_gap': False, 'axis3_distract': False, 'axis4': False}
- axis collision bars: {'axis2_k8': False, 'distract': False}

## Honesty notes (pre-registered)

- single-seed PILOT at seed 20261226; replication at an independent seed is required before any 16k/6L port decision; no 6L/8k port work was done.
- the interface code (MemPosTwoLLM, writer, forward_with_memory, ruler scorer) is the E10b/E10c code (imported read-only); init-digit equality with E10c at seed 20261225 is audited.
- E11 changes the training mix (5 fact slots: single possessive, natural sentence, multi-fact K=2/4, training-only varied templates, writer gap 64/192/448) and the evaluation taskbed; the frozen E10b 600-task suite is the in-distribution anchor; read-only E10 refs remain the language-health comparators.
- forced-memory stress is descriptive: if standard conditional eval is clean but forced memory harms, the interface is safe only when query-gated.
