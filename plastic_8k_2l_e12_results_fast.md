# E12 multi-fact binding/capacity repair — 2L/8k selective memory-token interface (card `t_6924547d`)

- budget: **fast** — FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE — 300 steps x 4,096 = 1,228,800 tokens (0.17-0.18 tok/param, far below Chinchilla); pre-registered fast gate only; NOT semantic evidence about the E12 multi-fact repair.
- reading: **`FAST_GATE_PASSED_RUN_FULL_ON_RENTAL`** (scope: FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE)
- seed 20261227 (data seed 20261224, plan seed 20261228, suite seed 20261229)
- objective: CE_ntp + 0.01 * mean_{5 slots} CE_fact(slot) (lam_fact 0.01, 5 fact slots: syn_poss, nat, multi, varied, gap)
- protocol: `plastic_8k_2l_e12_protocol.md`; module: `plastic_8k_2l_e12.py`

## Fast gate

- i_all_completed_finite_loss_decreased: **True**
- ii_mechanism_engaged: **True**
- iii_objective_language_sanity: **True**
- iv_audit_ok: **True**
- verdict: **`FAST_GATE_PASSED_RUN_FULL_ON_RENTAL`** (bpb primary plain path 2.28054 vs E10 fast plain 2.27801 / E8 fast 2.27627; mechanism {'e12-slot-mem': {'mem_norm_tail': 0.1958720584710439, 'mem_task_diff_tail': 0.09640050182739894, 'attn_last_L0_tail': 0.5107436577479044, 'attn_last_L1_tail': 0.40924259026845294}, 'e12-slot-mem-shuffled': {'mem_norm_tail': 0.2246483564376831, 'mem_task_diff_tail': 0.11420571804046631, 'attn_last_L0_tail': 0.5538782278696696, 'attn_last_L1_tail': 0.4410233199596405}, 'e12-cond-mem-k16': {'mem_norm_tail': 0.22088694075743356, 'mem_task_diff_tail': 0.025996310636401176, 'attn_last_L0_tail': 0.6793822248776754, 'attn_last_L1_tail': 0.5988404949506124}})

## Arms (standard plain-path frozen 8k ruler v1)

| arm | kind | params | env_step | val BPB | lm_block BPB | cloze_open | cloze_mc | recall_near | recall_far | attn mem (ruler) |
|---|---|---|---|---|---|---|---|---|---|---|
| e12-slot-mem | cond/mem | 7,017,728 | 300 | 2.25903 | 2.28054 | 0.0000 | 0.3391 | 0.0345 | 9/232 | None |
| e12-slot-mem-shuffled | cond/shuffled | 7,017,728 | 300 | 2.25877 | 2.28025 | 0.0000 | 0.3448 | 0.0345 | 9/232 | None |
| e12-cond-mem-k16 | cond/mem | 7,223,552 | 300 | 2.2582 | 2.27973 | 0.0000 | 0.3448 | 0.0345 | 9/232 | None |
| e12-plain | plain/plain | 6,786,816 | 300 | 2.25809 | 2.27959 | 0.0000 | 0.3391 | 0.0345 | 9/232 | None |

## Anchor: frozen E10b early-fact test suite (600 tasks; Holm m=5, floor 30%, >= 90% target)

primary `e12-slot-mem[memory]` pooled top-1 **35.00%** (210/600); F-A..F-D cleared False, F-E cleared False, primary cleared False

| comparison | a acc | b acc | diff pp | cluster CI | task CI | p (Holm) | cleared |
|---|---|---|---|---|---|---|---|
| e12-slot-mem[memory]_vs_e12-slot-mem-shuffled[learned] | 0.3500 | 0.3450 | +0.50 | [-1.356, 2.404] | [-1.333, 2.333] | 1.0 | False |
| e12-slot-mem[memory]_vs_e10-param-plain[truncated] | 0.3500 | 0.3433 | +0.67 | [-3.151, 4.553] | [-3.333, 4.667] | 1.0 | False |
| e12-slot-mem[memory]_vs_e10-plain[truncated] | 0.3500 | 0.3550 | -0.50 | [-3.975, 2.917] | [-4.167, 3.333] | 1.0 | False |
| e12-slot-mem[memory]_vs_e10-plain[note] | 0.3500 | 0.3483 | +0.17 | [-3.396, 3.631] | [-3.667, 3.833] | 1.0 | False |
| e12-slot-mem[memory]_vs_e12-slot-mem[memoff] | 0.3500 | 0.3200 | +3.00 | [-0.156, 6.199] | [-0.5, 6.333] | 0.554695 | False |

## Generalization axes

### axis 1 — held-out query templates (trained fact template; 8 novel query phrasings x 40)

### axis1 pooled

primary acc 25.62% (82/320), threshold 0.6 met False, all 4 controls cleared False, passed False, collision_rate 0.0

| comparison | a acc | b acc | diff pp | cluster CI | task CI | p (Holm) | cleared |
|---|---|---|---|---|---|---|---|
| vs_shuffled_arm | 0.2562 | 0.2594 | -0.31 | [-2.462, 1.786] | [-2.188, 1.875] | 1.0 | False |
| vs_plain_truncated | 0.2562 | 0.2531 | +0.31 | [-3.459, 3.988] | [-4.062, 4.375] | 1.0 | False |
| vs_own_memoff | 0.2562 | 0.2687 | -1.25 | [-5.793, 3.406] | [-5.938, 3.438] | 1.0 | False |
| vs_plain_note | 0.2562 | 0.2500 | +0.62 | [-3.268, 4.451] | [-3.438, 4.688] | 1.0 | False |

| template | query template | primary | memoff | shuffled arm | plain trunc | plain note | stale eval |
|---|---|---|---|---|---|---|---|
| H0 | `Where was {name}'s {obj} kept? In the` | 0.2750 | 0.275 | 0.275 | 0.25 | 0.225 | 0.275 |
| H1 | `The {obj} of {name} was kept in the` | 0.2000 | 0.325 | 0.2 | 0.3 | 0.25 | 0.175 |
| H2 | `{name}'s {obj} was stored inside the` | 0.3000 | 0.25 | 0.3 | 0.15 | 0.175 | 0.3 |
| H3 | `In which place was {name}'s {obj} kept? The` | 0.3500 | 0.3 | 0.275 | 0.275 | 0.275 | 0.35 |
| H4 | `You will find {name}'s {obj} in the` | 0.2250 | 0.275 | 0.225 | 0.25 | 0.225 | 0.225 |
| H5 | `{name} kept the {obj} in the` | 0.1500 | 0.3 | 0.2 | 0.275 | 0.275 | 0.125 |
| H6 | `The place where {name}'s {obj} was kept is the` | 0.3500 | 0.2 | 0.4 | 0.3 | 0.35 | 0.325 |
| H7 | `Looking for {name}'s {obj}, you should go to the` | 0.2000 | 0.225 | 0.2 | 0.225 | 0.225 | 0.2 |

### axis 2 — multi-fact interference / capacity curve (K = 1, 2, 4, 8 simultaneous facts x 200)

| K | primary acc | threshold | met | controls cleared | passed | collision rate | collision share of errors | shuffled | memoff | plain trunc | plain note | stale eval |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.2850 | 0.9 | False | False | False | 0.0 | 0.0 | 0.26 | 0.28 | 0.315 | 0.305 | 0.27 |
| 2 | 0.2050 | 0.8 | False | False | False | 0.23 | 0.2893 | 0.215 | 0.23 | 0.26 | 0.225 | 0.195 |
| 4 | 0.2250 | 0.6 | False | False | False | 0.775 | 1.0 | 0.245 | 0.26 | 0.255 | 0.24 | 0.215 |
| 8 | 0.2550 | 0.4 | False | False | False | 0.745 | 1.0 | 0.27 | 0.265 | 0.255 | 0.255 | 0.255 |

### axis2 K=1 comparison family

primary acc 28.50% (57/200), threshold 0.9 met False, all 4 controls cleared False, passed False, collision_rate 0.0

| comparison | a acc | b acc | diff pp | cluster CI | task CI | p (Holm) | cleared |
|---|---|---|---|---|---|---|---|
| vs_shuffled_arm | 0.2850 | 0.2600 | +2.50 | [0.0, 5.291] | [0.0, 5.0] | 0.5 | False |
| vs_plain_truncated | 0.2850 | 0.3150 | -3.00 | [-9.615, 3.535] | [-9.5, 3.0] | 1.0 | False |
| vs_own_memoff | 0.2850 | 0.2800 | +0.50 | [-6.636, 7.39] | [-6.0, 7.0] | 1.0 | False |
| vs_plain_note | 0.2850 | 0.3050 | -2.00 | [-8.04, 4.433] | [-8.0, 4.0] | 1.0 | False |

### axis2 K=2 comparison family

primary acc 20.50% (41/200), threshold 0.8 met False, all 4 controls cleared False, passed False, collision_rate 0.23

| comparison | a acc | b acc | diff pp | cluster CI | task CI | p (Holm) | cleared |
|---|---|---|---|---|---|---|---|
| vs_shuffled_arm | 0.2050 | 0.2150 | -1.00 | [-4.412, 2.392] | [-4.5, 2.5] | 1.0 | False |
| vs_plain_truncated | 0.2050 | 0.2600 | -5.50 | [-11.112, 0.0] | [-11.0, 0.0] | 0.320572 | False |
| vs_own_memoff | 0.2050 | 0.2300 | -2.50 | [-7.937, 3.382] | [-8.0, 3.0] | 1.0 | False |
| vs_plain_note | 0.2050 | 0.2250 | -2.00 | [-6.965, 2.913] | [-7.0, 3.0] | 1.0 | False |

### axis2 K=4 comparison family

primary acc 22.50% (45/200), threshold 0.6 met False, all 4 controls cleared False, passed False, collision_rate 0.775

| comparison | a acc | b acc | diff pp | cluster CI | task CI | p (Holm) | cleared |
|---|---|---|---|---|---|---|---|
| vs_shuffled_arm | 0.2250 | 0.2450 | -2.00 | [-6.091, 1.933] | [-6.0, 2.0] | 1.0 | False |
| vs_plain_truncated | 0.2250 | 0.2550 | -3.00 | [-9.001, 2.804] | [-9.0, 3.0] | 1.0 | False |
| vs_own_memoff | 0.2250 | 0.2600 | -3.50 | [-9.646, 2.564] | [-10.0, 3.0] | 1.0 | False |
| vs_plain_note | 0.2250 | 0.2400 | -1.50 | [-6.702, 3.536] | [-7.0, 3.5] | 1.0 | False |

### axis2 K=8 comparison family

primary acc 25.50% (51/200), threshold 0.4 met False, all 4 controls cleared False, passed False, collision_rate 0.745

| comparison | a acc | b acc | diff pp | cluster CI | task CI | p (Holm) | cleared |
|---|---|---|---|---|---|---|---|
| vs_shuffled_arm | 0.2550 | 0.2700 | -1.50 | [-3.981, 0.508] | [-4.0, 0.5] | 1.0 | False |
| vs_plain_truncated | 0.2550 | 0.2550 | +0.00 | [-5.612, 5.501] | [-6.0, 5.5] | 1.0 | False |
| vs_own_memoff | 0.2550 | 0.2650 | -1.00 | [-7.255, 5.289] | [-7.0, 5.0] | 1.0 | False |
| vs_plain_note | 0.2550 | 0.2550 | +0.00 | [-5.103, 5.076] | [-5.5, 5.0] | 1.0 | False |

### axis 3a — longer writer gaps (A + g filler tokens inside the 768-token writer span; 120/bucket)

| gap g | primary acc | threshold | met | controls cleared | passed | collision rate | shuffled | memoff | plain trunc | plain note |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.2333 | 0.9 | False | False | False | 0.0 | 0.225 | 0.25 | 0.2583 | 0.25 |
| 64 | 0.2500 | 0.8 | False | False | False | 0.0 | 0.2583 | 0.2917 | 0.2583 | 0.2667 |
| 192 | 0.2750 | 0.8 | False | False | False | 0.0 | 0.275 | 0.2583 | 0.25 | 0.2833 |
| 448 | 0.2250 | 0.8 | False | False | False | 0.0 | 0.225 | 0.2667 | 0.225 | 0.2167 |
| 704 | 0.2333 | 0.6 | False | False | False | 0.0 | 0.2417 | 0.2333 | 0.225 | 0.2333 |

### axis3_gap g=0 comparison family

primary acc 23.33% (28/120), threshold 0.9 met False, all 4 controls cleared False, passed False, collision_rate 0.0

| comparison | a acc | b acc | diff pp | cluster CI | task CI | p (Holm) | cleared |
|---|---|---|---|---|---|---|---|
| vs_shuffled_arm | 0.2333 | 0.2250 | +0.83 | [-2.609, 4.8] | [-2.5, 4.167] | 1.0 | False |
| vs_plain_truncated | 0.2333 | 0.2583 | -2.50 | [-9.735, 4.651] | [-9.167, 4.167] | 1.0 | False |
| vs_own_memoff | 0.2333 | 0.2500 | -1.67 | [-8.943, 5.932] | [-9.167, 5.833] | 1.0 | False |
| vs_plain_note | 0.2333 | 0.2500 | -1.67 | [-8.197, 4.466] | [-7.5, 5.0] | 1.0 | False |

### axis3_gap g=64 comparison family

primary acc 25.00% (30/120), threshold 0.8 met False, all 4 controls cleared False, passed False, collision_rate 0.0

| comparison | a acc | b acc | diff pp | cluster CI | task CI | p (Holm) | cleared |
|---|---|---|---|---|---|---|---|
| vs_shuffled_arm | 0.2500 | 0.2583 | -0.83 | [-4.688, 2.655] | [-4.167, 2.5] | 1.0 | False |
| vs_plain_truncated | 0.2500 | 0.2583 | -0.83 | [-6.838, 5.042] | [-6.667, 5.0] | 1.0 | False |
| vs_own_memoff | 0.2500 | 0.2917 | -4.17 | [-11.864, 3.762] | [-11.667, 4.167] | 1.0 | False |
| vs_plain_note | 0.2500 | 0.2667 | -1.67 | [-7.692, 4.132] | [-7.5, 4.167] | 1.0 | False |

### axis3_gap g=192 comparison family

primary acc 27.50% (33/120), threshold 0.8 met False, all 4 controls cleared False, passed False, collision_rate 0.0

| comparison | a acc | b acc | diff pp | cluster CI | task CI | p (Holm) | cleared |
|---|---|---|---|---|---|---|---|
| vs_shuffled_arm | 0.2750 | 0.2750 | +0.00 | [-2.439, 2.564] | [-2.5, 2.5] | 1.0 | False |
| vs_plain_truncated | 0.2750 | 0.2500 | +2.50 | [-2.609, 8.265] | [-2.5, 8.333] | 1.0 | False |
| vs_own_memoff | 0.2750 | 0.2583 | +1.67 | [-6.423, 9.244] | [-5.833, 9.167] | 1.0 | False |
| vs_plain_note | 0.2750 | 0.2833 | -0.83 | [-6.897, 5.001] | [-6.667, 5.0] | 1.0 | False |

### axis3_gap g=448 comparison family

primary acc 22.50% (27/120), threshold 0.8 met False, all 4 controls cleared False, passed False, collision_rate 0.0

| comparison | a acc | b acc | diff pp | cluster CI | task CI | p (Holm) | cleared |
|---|---|---|---|---|---|---|---|
| vs_shuffled_arm | 0.2250 | 0.2250 | +0.00 | [-3.252, 3.306] | [-3.333, 3.333] | 1.0 | False |
| vs_plain_truncated | 0.2250 | 0.2250 | +0.00 | [-7.018, 7.087] | [-6.667, 6.667] | 1.0 | False |
| vs_own_memoff | 0.2250 | 0.2667 | -4.17 | [-11.504, 2.586] | [-11.667, 3.333] | 1.0 | False |
| vs_plain_note | 0.2250 | 0.2167 | +0.83 | [-5.263, 7.144] | [-5.0, 6.667] | 1.0 | False |

### axis3_gap g=704 comparison family

primary acc 23.33% (28/120), threshold 0.6 met False, all 4 controls cleared False, passed False, collision_rate 0.0

| comparison | a acc | b acc | diff pp | cluster CI | task CI | p (Holm) | cleared |
|---|---|---|---|---|---|---|---|
| vs_shuffled_arm | 0.2333 | 0.2417 | -0.83 | [-4.762, 2.586] | [-5.0, 2.5] | 1.0 | False |
| vs_plain_truncated | 0.2333 | 0.2250 | +0.83 | [-6.723, 8.335] | [-6.667, 7.521] | 1.0 | False |
| vs_own_memoff | 0.2333 | 0.2333 | +0.00 | [-8.182, 7.76] | [-9.167, 8.333] | 1.0 | False |
| vs_plain_note | 0.2333 | 0.2333 | +0.00 | [-7.258, 7.258] | [-7.5, 6.667] | 1.0 | False |

### axis 3b — distractor facts with the same entity / same object

| kind | primary acc | threshold | met | controls cleared | passed | collision rate | shuffled | memoff | plain trunc | plain note | stale eval |
|---|---|---|---|---|---|---|---|---|---|---|---|
| distract_entity | 0.2350 | 0.7 | False | False | False | 0.22 | 0.225 | 0.245 | 0.265 | 0.26 | 0.235 |
| distract_object | 0.2950 | 0.7 | False | False | False | 0.25 | 0.305 | 0.26 | 0.285 | 0.29 | 0.275 |

### axis3_distract distract_entity comparison family

primary acc 23.50% (47/200), threshold 0.7 met False, all 4 controls cleared False, passed False, collision_rate 0.22

| comparison | a acc | b acc | diff pp | cluster CI | task CI | p (Holm) | cleared |
|---|---|---|---|---|---|---|---|
| vs_shuffled_arm | 0.2350 | 0.2250 | +1.00 | [-2.618, 4.788] | [-3.0, 5.0] | 1.0 | False |
| vs_plain_truncated | 0.2350 | 0.2650 | -3.00 | [-8.247, 2.151] | [-8.5, 3.0] | 1.0 | False |
| vs_own_memoff | 0.2350 | 0.2450 | -1.00 | [-5.742, 3.646] | [-6.5, 4.5] | 1.0 | False |
| vs_plain_note | 0.2350 | 0.2600 | -2.50 | [-7.001, 2.0] | [-7.5, 2.5] | 1.0 | False |

### axis3_distract distract_object comparison family

primary acc 29.50% (59/200), threshold 0.7 met False, all 4 controls cleared False, passed False, collision_rate 0.25

| comparison | a acc | b acc | diff pp | cluster CI | task CI | p (Holm) | cleared |
|---|---|---|---|---|---|---|---|
| vs_shuffled_arm | 0.2950 | 0.3050 | -1.00 | [-5.025, 2.791] | [-5.0, 3.0] | 1.0 | False |
| vs_plain_truncated | 0.2950 | 0.2850 | +1.00 | [-4.02, 6.001] | [-4.012, 6.0] | 1.0 | False |
| vs_own_memoff | 0.2950 | 0.2600 | +3.50 | [-2.476, 9.474] | [-2.5, 10.0] | 1.0 | False |
| vs_plain_note | 0.2950 | 0.2900 | +0.50 | [-4.233, 5.085] | [-4.0, 5.0] | 1.0 | False |

### axis 4 — natural prose query (real val-book sentence containing the entity + frozen NAT_QUERY cue)

### axis4 pooled

primary acc 24.50% (49/200), threshold 0.6 met False, all 4 controls cleared False, passed False, collision_rate 0.0

| comparison | a acc | b acc | diff pp | cluster CI | task CI | p (Holm) | cleared |
|---|---|---|---|---|---|---|---|
| vs_shuffled_arm | 0.2450 | 0.2350 | +1.00 | [-0.935, 3.0] | [-1.0, 3.0] | 1.0 | False |
| vs_plain_truncated | 0.2450 | 0.2450 | +0.00 | [-3.627, 3.684] | [-4.0, 3.5] | 1.0 | False |
| vs_own_memoff | 0.2450 | 0.2600 | -1.50 | [-3.961, 0.505] | [-4.0, 0.5] | 1.0 | False |
| vs_plain_note | 0.2450 | 0.2500 | -0.50 | [-3.109, 2.041] | [-3.0, 2.0] | 1.0 | False |

## Mechanism control: widened pooled writer K=16 (`e12-cond-mem-k16`, descriptive unless K16_ONLY)

| suite | K16 acc | K16 threshold | met | K16 controls cleared | K16 collision | K16 next-task | K16 memoff | plain trunc | plain note |
|---|---|---|---|---|---|---|---|---|---|
| axis2 K=1 | 0.2900 | 0.9 | False | False | 0.0 | n/a | n/a | n/a | n/a |
| axis2 K=2 | 0.1900 | 0.8 | False | False | 0.23 | n/a | n/a | n/a | n/a |
| axis2 K=4 | 0.2400 | 0.6 | False | False | 0.76 | n/a | n/a | n/a | n/a |
| axis2 K=8 | 0.2650 | 0.4 | False | False | 0.735 | n/a | n/a | n/a | n/a |
| distract_entity | 0.2500 | 0.7 | False | False | 0.2 | n/a | n/a | n/a | n/a |
| distract_object | 0.2850 | 0.7 | False | False | 0.245 | n/a | n/a | n/a | n/a |
- wide flags: capacity_ok False, binding_ok False, controls_ok False, language_clean True, wide_repair_ok False
- primary capacity_ok False, binding_ok False, single_fact_ok False

## Language-health guard (frozen 8k ruler v1, standard plain path)

| comparison | bpb arm | bpb ref | diff | CI | NI cleared | harm |
|---|---|---|---|---|---|---|
| e12-slot-mem_vs_e10-plain | 2.28054 | 2.27801 | +0.00253 | [0.001142, 0.003942] | True | False |
| e12-slot-mem_vs_e10-param-plain | 2.28054 | 2.27735 | +0.00319 | [0.002293, 0.004115] | True | False |
| e12-slot-mem-shuffled_vs_e10-plain | 2.28025 | 2.27801 | +0.00224 | [0.000856, 0.003638] | True | False |
| e12-cond-mem-k16_vs_e10-plain | 2.27973 | 2.27801 | +0.00172 | [0.000319, 0.003136] | True | False |
| e12-cond-mem-k16_vs_e10-param-plain | 2.27973 | 2.27735 | +0.00237 | [0.001531, 0.003261] | True | False |
| e12-plain_vs_e10-plain | 2.27959 | 2.27801 | +0.00158 | [0.00021, 0.002982] | True | False |

| no-harm family | e12-slot-mem | e12-slot-mem-shuffled | e12-cond-mem-k16 | e12-plain |
|---|---|---|---|---|
| cloze_open | 0.0000 vs 0.0000 (p_H 1.0, harm False) | 0.0000 vs 0.0000 (p_H 1.0, harm False) | 0.0000 vs 0.0000 (p_H 1.0, harm False) | 0.0000 vs 0.0000 (p_H 1.0, harm False) |
| cloze_mc | 0.3391 vs 0.3161 (p_H 1.0, harm False) | 0.3448 vs 0.3161 (p_H 1.0, harm False) | 0.3448 vs 0.3161 (p_H 1.0, harm False) | 0.3391 vs 0.3161 (p_H 1.0, harm False) |
| recall_near | 0.0345 vs 0.0345 (p_H 1.0, harm False) | 0.0345 vs 0.0345 (p_H 1.0, harm False) | 0.0345 vs 0.0345 (p_H 1.0, harm False) | 0.0345 vs 0.0345 (p_H 1.0, harm False) |

- language_ok: **True**; retention_ok True; memoff_parity_ok True; harm arms []
- retention guard: {'e12-slot-mem': {'lm_block_no_harm': True, 'no_harm_families_clean': True, 'healthy': True}, 'e12-slot-mem-shuffled': {'lm_block_no_harm': True, 'no_harm_families_clean': True, 'healthy': True}, 'e12-cond-mem-k16': {'lm_block_no_harm': True, 'no_harm_families_clean': True, 'healthy': True}, 'e12-plain': {'lm_block_no_harm': True, 'no_harm_families_clean': True, 'healthy': True}}
- @memoff parity: {'bpb_standard': 2.28054, 'bpb_memoff': 2.28054, 'diff_standard_minus_memoff': 0.0, 'row_identical_to_standard': True, 'bpb_memoff_vs_e10_plain_plus_margin': 0.00253, 'ok': True}
- forced-memory stress (`e12-slot-mem@forced_mem`, descriptive): lm_block diff +0.02663 BPB CI [0.025784, 0.027423]; harms language **True**

## Secondary recall_far (Holm m=3; floor 5%)

- e12-slot-mem_vs_e10-plain: 0.0388 vs 0.0345 (diff +0.43 pp, CI [0.0, 1.293], p_H 1.0, cleared False, harm False)
- e12-slot-mem_vs_e10-param-plain: 0.0388 vs 0.0345 (diff +0.43 pp, CI [0.0, 1.293], p_H 1.0, cleared False, harm False)
- e12-slot-mem_vs_e8-p0-obj001: point only {'a_acc': 0.0388, 'b_acc': 0.0819}

## Reading

- reading: **`FAST_GATE_PASSED_RUN_FULL_ON_RENTAL`**
- mechanical full-rule label: `MULTIFACT_ANCHOR_FAILED` (failed_axes ['anchor', 'single_fact_regression', 'axis1', 'axis2', 'axis3_gap', 'axis3_distract', 'axis4', 'axis2_collision', 'distract_collision'])
- detail: audit_ok True, anchor_ok False (top-1 0.35), lang_harm False, lang_ok True
- primary axis accuracies: {'anchor': 0.35, 'axis1': 0.2562, 'axis2_K1': 0.285, 'axis2_K2': 0.205, 'axis2_K4': 0.225, 'axis2_K8': 0.255, 'axis3_gap_0': 0.2333, 'axis3_gap_64': 0.25, 'axis3_gap_192': 0.275, 'axis3_gap_448': 0.225, 'axis3_gap_704': 0.2333, 'axis3_distract_entity': 0.235, 'axis3_distract_object': 0.295, 'axis4': 0.245}
- axis thresholds met: {'axis1': False, 'axis2': False, 'axis3_gap': False, 'axis3_distract': False, 'axis4': False}
- axis controls cleared: {'axis1': False, 'axis2': False, 'axis3_gap': False, 'axis3_distract': False, 'axis4': False}
- axis collision bars: {'axis2_k8': False, 'distract': False}

## Honesty notes (pre-registered)

- single-seed PILOT at seed 20261227; independent-seed replication is required before any 16k/6L port decision; no 6L/8k port work was done.
- the K=8 backbone/mem_pos/bank init stream is bitwise identical to E10b/E10c/E11 (interface-unchanged proof: E12 primary at seed 20261226 == E11 init digest 5a28d198...; at seed 20261227 == 5f32883d...); only the write rule for multi-fact writer inputs is new.
- E12 training mix: slot 0 single possessive, slot 1 natural sentence, slot 2 = 5-way cycle multi K=2/4/8 + distract_entity + distract_object, slot 3 training-only varied templates, slot 4 writer gap 64/192/448; evaluation suites are the FROZEN E11 suites (read-only); the frozen E10b 600-task suite is the in-distribution anchor; read-only E10 refs remain the language-health comparators.
- slot-resolved writer: single-segment inputs keep the exact E11 pooled write; multi-fact inputs (K>=2 fact sentences, explicit boundaries from the task construction) write fact j into slot j (token j of the bank write of fact sentence j; absent slots zero); the wide control pools the whole writer input into K=16 tokens.
- forced-memory stress is descriptive: if standard conditional eval is clean but forced memory harms, the interface is safe only when query-gated.
