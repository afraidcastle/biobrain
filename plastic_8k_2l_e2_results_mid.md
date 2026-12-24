# E2b — sparse key geometry (d512/k16) in the 2L/8k plastic language pilot — budget `mid` (card t_f70a94e0)

_created 2026-12-24T09:13:30Z · single seed 20261224 · 8k development ruler v1 (696 tasks, sha `013f9f75d411f01f`) — NOT the frozen 16k suite_

**Evidence class:** EXPLORATORY_MID_NOT_PREREGISTERED — 4,883 steps x 4,096 = 20,000,768 tokens (2.00 tok/param 2l-p1-e2-d512k16; 1.94 2l-p1), isolated snapshot, NOT pre-registered: directional probe only, far below the ~140M full budget; do not treat accuracy/nulls as semantic evidence.

## Verdict

- budget verdict: **EXPLORATORY_MID_NOT_PREREGISTERED** (directional reading: **`AT_FLOOR_OR_UNINFORMATIVE`**)
- primary comparisons cleared (Holm m=2): {'2l-p1-e2-d512k16_vs_2l-p1': False, '2l-p1-e2-d512k16_vs_2l-p0-wide': False}; any_harm=False
- `2l-p1-e2-d512k16` no-harm vs `2l-p1`: True (harm families []; lm_block harm=False)
- single-seed exploratory probe (seed 20261224): mid is NOT pre-registered; a positive is a candidate for E3 only and needs replication at the full ~140M budget / seed 20261225 with this frozen protocol before any scale-up or 6L port; honest negative/uninformative accepted. 2L is a minimal-cortex mechanism harness — do NOT compare its absolute numbers with the 6-layer runs.

## Geometry (only constants changed vs parent bio arm)

- parent `2l-p1`: d_k 64, k-WTA 32 (k/d 0.5), dv 64, heads 4
- new primary `2l-p1-e2-d512k16`: d_k 512, k-WTA 16 (k/d 0.03125), dv 64, heads 4
- new secondary `2l-p1-e2-d256k16`: d_k 256, k-WTA 16 (k/d 0.0625), dv 64, heads 4
- E2 synthetic winner: `sparse_highd_512_16`; completion readout NOT ported (no streaming form)

## Budget and timings

- steps 4883 x 4096 = 20,000,768 tokens; warmup 300 steps; seed 20261224; pre_registered=False
- tokens/param: {'2l-p0': 2.947, '2l-p0b': 2.64, '2l-p1': 2.64, '2l-p0-wide': 1.937, '2l-p1-e2-d256k16': 2.285, '2l-p1-e2-d512k16': 1.937}
- train seconds: {'2l-p1-e2-d512k16': 1538.55, '2l-p1': 1551.88, '2l-p0-wide': 386.42}
- val seconds: {'2l-p1-e2-d512k16': 5.5, '2l-p1': 3.4, '2l-p0-wide': 2.2}
- arm eval seconds: {'2l-p1-e2-d512k16': 69.9, '2l-p1': 65.8, '2l-p0-wide': 12.0}
- plug eval seconds: {('2l-p1-e2-d512k16', 'gateoff'): 63.9, ('2l-p1-e2-d512k16', 'gate1'): 69.0, ('2l-p1-e2-d512k16', 'stateoff'): 59.5, ('2l-p1-e2-d512k16', 'randomwrite'): 66.8, ('2l-p1', 'gateoff'): 68.0, ('2l-p1', 'gate1'): 64.6, ('2l-p1', 'stateoff'): 63.0, ('2l-p1', 'randomwrite'): 68.6}
- mid snapshot: module sha `f54d41bb0c0f`, rule `013f9f75d411f01f`, code `code_snapshot_plastic_8k_2l_e2.py`

## Arm summaries

| arm | status | layout | d_k | k-WTA | params | cloze_open | cloze_mc | recall_far | recall_near | lm_block BPB | val NLL | train s | tok/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2l-p1-e2-d512k16 | NEW_PRIMARY | fill | 512 | 16 | 10,327,312 | 0/174 | 57/174 | 0/232 (nll 8.09887) | 0/87 | 2.3550 | 5.8335 | 1538.55 | 12999.8 |
| 2l-p1 | REUSED_PARENT | fill | 64 | 32 | 7,574,800 | 0/174 | 63/174 | 0/232 (nll 8.10108) | 0/87 | 2.3596 | 5.8565 | 1551.88 | 12888.1 |
| 2l-p0-wide | NEW_CONTROL | plain | — | — | 10,327,296 | 0/174 | 61/174 | 2/232 (nll 7.58648) | 1/87 | 2.3018 | 5.8688 | 386.42 | 51758.8 |

## Primary endpoint `recall_far` (top-1, Holm m=2; cleared = diff>0 & both CIs exclude 0 & Holm p<.05)

| comparison | a | b | diff pp | cluster CI pp | task CI pp | McNemar p | Holm p | cleared gain | NLL diff | NLL cluster CI |
|---|---|---|---|---|---|---|---|---|---|---|
| 2l-p1-e2-d512k16 vs 2l-p1 | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | False | -0.0022 | [-0.065286, 0.059687] |
| 2l-p1-e2-d512k16 vs 2l-p0-wide | 0.0% | 0.9% | -0.86 | [-2.155, 0.0] | [-2.155, 0.0] | 0.5 | 1 | False | +0.5124 | [0.446056, 0.579249] |

## Secondary / exploratory `recall_far` comparisons (NOT confirmatory)

| comparison | a | b | diff pp | cluster CI pp | task CI pp | McNemar p | NLL diff | NLL cluster CI |
|---|---|---|---|---|---|---|---|---|
| 2l-p0-wide_vs_2l-p1 | 0.9% | 0.0% | +0.86 | [0.0, 2.155] | [0.0, 2.155] | 0.5 | -0.5146 | [-0.603881, -0.430655] |

## Other families vs matched parent `2l-p1` (harm checks)

| family | arm | a | b | diff pp | cluster CI pp | Holm p (m) | harm |
|---|---|---|---|---|---|---|---|
| cloze_open | 2l-p1-e2-d512k16 | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | 1.0 (m=1) | False |
| cloze_mc | 2l-p1-e2-d512k16 | 32.8% | 36.2% | -3.45 | [-8.621, 1.724] | 0.263176 (m=1) | False |
| recall_near | 2l-p1-e2-d512k16 | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | 1.0 (m=1) | False |
| lm_block BPB | 2l-p1-e2-d512k16 | — | — | -0.0046 | [-0.009221, -0.000244] | — | False |
| lm_block BPB | 2l-p0-wide | — | — | -0.0578 | [-0.061433, -0.054247] | — | False |

## Gate / openness diagnostics (training log; mechanism status)

| arm | gate_mean_tail | gate_mean_last | gate_slow_tail | sf_norm_tail | ss_norm_tail | out_rms_tail | mechanism_status |
|---|---|---|---|---|---|---|---|
| 2l-p1-e2-d512k16 | 0.263655 | 0.260682 | 0.253117 | 37.414896 | 353.776413 | 1.9178 | **ENGAGED_WITH_STATE_USE** |
| 2l-p1 | 0.300674 | 0.293038 | 0.289983 | 33.980445 | 321.307489 | 2.281908 | **ENGAGED_WITH_STATE_USE** |

## Plug-in controls (learned minus plug; positive diff pp = learned better)

| arm@plug | recall_far diff pp | cluster CI | McNemar p | lm_block BPB diff | CI |
|---|---|---|---|---|---|
| 2l-p1-e2-d512k16@gateoff | +0.00 | [0.0, 0.0] | 1 | -0.0830 | [-0.090835, -0.076687] |
| 2l-p1-e2-d512k16@gate1 | +0.00 | [0.0, 0.0] | 1 | -0.0062 | [-0.007308, -0.004945] |
| 2l-p1-e2-d512k16@stateoff | +0.00 | [0.0, 0.0] | 1 | +0.0622 | [0.057098, 0.067324] |
| 2l-p1-e2-d512k16@randomwrite | +0.00 | [0.0, 0.0] | 1 | -0.0189 | [-0.021311, -0.016794] |
| 2l-p1@gateoff | +0.00 | [0.0, 0.0] | 1 | -0.0110 | [-0.017913, -0.005842] |
| 2l-p1@gate1 | +0.00 | [0.0, 0.0] | 1 | -0.0041 | [-0.004569, -0.003719] |
| 2l-p1@stateoff | +0.00 | [0.0, 0.0] | 1 | +0.0606 | [0.05613, 0.065058] |
| 2l-p1@randomwrite | +0.00 | [0.0, 0.0] | 1 | +0.0039 | [0.002497, 0.005131] |

## Diagnostic vs E2 oracle fast port `oracle-2l-p1-e2-d512k16` (cross-objective, NOT comparable)

- reference: params 10327312, source `runs/oracle_memory_ceiling_e2/fast/evals/eval_oracle-2l-p1-e2-d512k16.json`, summaries: recall_far 0/232, lm_block BPB 2.5797

| comparison | a | oracle | diff pp | cluster CI pp | McNemar p | Holm p (m) | lm_block BPB diff | CI |
|---|---|---|---|---|---|---|---|---|
| 2l-p1-e2-d512k16_vs_oracle_e2_fast_d512k16 | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | 1 | 1 (m=2) | -0.2247 | [-0.237186, -0.211616] |
| 2l-p1_vs_oracle_e2_fast_d512k16 | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | 1 | 1 (m=2) | -0.2201 | [-0.232858, -0.20654] |

- caveat: different training objective/data (E1 oracle-copy episodes + NTP) and budget class (fast 300 steps vs this run); reference only

## MDE / floor diagnostics

- 2l-p1 cloze_open: acc 0.000 (n=174), MDE ~0.0 pp (DEGENERATE at 0)
- 2l-p1 cloze_mc: acc 0.362 (n=174), MDE ~14.43 pp
- 2l-p1 recall_far: acc 0.000 (n=232), MDE ~0.0 pp (DEGENERATE at 0)
- 2l-p1 recall_near: acc 0.000 (n=87), MDE ~0.0 pp (DEGENERATE at 0)
- 2l-p0-wide cloze_open: acc 0.000 (n=174), MDE ~0.0 pp (DEGENERATE at 0)
- 2l-p0-wide cloze_mc: acc 0.351 (n=174), MDE ~14.32 pp
- 2l-p0-wide recall_far: acc 0.009 (n=232), MDE ~2.4 pp
- 2l-p0-wide recall_near: acc 0.011 (n=87), MDE ~4.53 pp
- 2l-p1-e2-d512k16 cloze_open: acc 0.000 (n=174), MDE ~0.0 pp (DEGENERATE at 0)
- 2l-p1-e2-d512k16 cloze_mc: acc 0.328 (n=174), MDE ~14.09 pp
- 2l-p1-e2-d512k16 recall_far: acc 0.000 (n=232), MDE ~0.0 pp (DEGENERATE at 0)
- 2l-p1-e2-d512k16 recall_near: acc 0.000 (n=87), MDE ~0.0 pp (DEGENERATE at 0)
- floor-aware MDE (`recall_far`): parent `2l-p1` acc 0.0; exact McNemar after Holm (m=2) needs >= 7 net discordant gains with zero losses = 3.02 pp

## Leakage audit

- fast: windows 0/2400, episodes 0/600, boundary_viol 0
- mid: windows 0/39064, episodes 0/9766, boundary_viol 0
- frozen ruler v1 sha `013f9f75d411f01fb5218759ef5675bc351937d7bbd8359751aa841fc98c408c`

Honest negative/uninformative accepted; see `plastic_8k_2l_e2_protocol.md` for the pre-registered arms, primary comparisons, bar and caveats.
