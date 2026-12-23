# 2-layer minimal-cortex 8k plastic pilot — budget `fast` (card t_247094ac)

_created 2026-12-23T20:14:02Z · single seed 20261224 · 8k development ruler v1 (696 tasks, sha `013f9f75d411f01f`) — NOT the frozen 16k suite_

**Evidence class:** FAST 2-min plumbing/mechanism smoke pilot ONLY (~1.23M tokens = 0.16-0.18 tok/param, far below Chinchilla ~140M for 7.57M) — NOT semantic evidence; do not interpret accuracy/nulls as evidence. A positive/interesting signal => re-run with --budget full.

## Verdict

- verdict: **FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE** (scientific verdict if full budget: `NULL`)
- positive bio arms: []; harm bio arms: []
- `2l-p1` (fill): vs p0 cleared=False, vs generic cleared=False, no_harm=True [], mechanism=ENGAGED_NO_GAIN_CAPACITY_OR_UNDERPOWERED -> clears=False
- `2l-p1-replace` (replace): vs p0 cleared=False, vs generic cleared=False, no_harm=True [], mechanism=ENGAGED_NO_GAIN_CAPACITY_OR_UNDERPOWERED -> clears=False
- single-seed pilot (seed 20261224): a positive must replicate at seed 20261225 with this frozen protocol/code before any claim or scale-up; honest negative accepted. 2L is a minimal-cortex mechanism harness — do NOT compare its absolute numbers with the 6-layer runs.

## Budget and timings

- steps 300 x 4096 = 1,228,800 tokens; warmup 30 steps; seed 20261224; 0.162 tok/param (2l-p1), 0.181 (2l-p0)
- train seconds per arm: {'2l-p0': 20.13, '2l-p0b': 25.16, '2l-p1': 101.23, '2l-p2': 77.7, '2l-p1-replace': 57.65, '2l-p2-replace': 45.86} (max 101.23 s; all_arms_under_120s=True)
- val seconds: {'2l-p0': 1.0, '2l-p0b': 2.0, '2l-p1': 2.2, '2l-p2': 3.2, '2l-p1-replace': 2.9, '2l-p2-replace': 2.6}
- arm eval seconds (frozen ruler, 696 tasks): {'2l-p0': 11.6, '2l-p0b': 11.1, '2l-p1': 64.6, '2l-p2': 45.8, '2l-p1-replace': 39.3, '2l-p2-replace': 29.1}
- smoke steady step s (local GPU): {'2l-p0': 0.0587, '2l-p0b': 0.057, '2l-p1': 0.3258, '2l-p2': 0.2564, '2l-p1-replace': 0.182, '2l-p2-replace': 0.1442}; peak VRAM MB: {'2l-p0': 404.2, '2l-p0b': 428.2, '2l-p1': 685.7, '2l-p2': 595.3, '2l-p1-replace': 478.6, '2l-p2-replace': 445.6}
- full-budget (34,179 steps) local 3050 estimate s: {'2l-p0': 2006.3, '2l-p0b': 1948.2, '2l-p1': 11135.5, '2l-p2': 8763.5, '2l-p1-replace': 6220.6, '2l-p2-replace': 4928.6}

## Arm summaries

| arm | layout | params | cloze_open | cloze_mc | recall_far | recall_near | lm_block BPB | val NLL | train s | tok/s |
|---|---|---|---|---|---|---|---|---|---|---|
| 2l-p0 | plain | 6,786,816 | 0/174 | 36/174 | 0/232 (nll 8.76469) | 0/87 | 2.6311 | 6.7251 | 20.13 | 61046.4 |
| 2l-p0b | plain | 7,574,784 | 0/174 | 45/174 | 0/232 (nll 8.72995) | 0/87 | 2.6250 | 6.7101 | 25.16 | 48831.7 |
| 2l-p1 | fill | 7,574,800 | 0/174 | 39/174 | 0/232 (nll 8.73133) | 0/87 | 2.6274 | 6.7156 | 101.23 | 12139.2 |
| 2l-p2 | fill | 7,574,800 | 0/174 | 39/174 | 0/232 (nll 8.73228) | 0/87 | 2.6239 | 6.7056 | 77.7 | 15815.0 |
| 2l-p1-replace | replace | 6,590,216 | 0/174 | 37/174 | 0/232 (nll 8.7466) | 0/87 | 2.6192 | 6.6945 | 57.65 | 21316.1 |
| 2l-p2-replace | replace | 6,590,216 | 0/174 | 38/174 | 0/232 (nll 8.71939) | 0/87 | 2.6198 | 6.6952 | 45.86 | 26795.0 |

## Primary endpoint `recall_far` (top-1, Holm m=6)

| comparison | a | b | diff pp | cluster CI pp | task CI pp | McNemar p | Holm p | cleared gain | NLL diff | NLL cluster CI |
|---|---|---|---|---|---|---|---|---|---|---|
| 2l-p1 vs 2l-p0 | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | False | -0.0334 | [-0.05175, -0.014484] |
| 2l-p1 vs 2l-p2 | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | False | -0.0009 | [-0.016792, 0.014314] |
| 2l-p1-replace vs 2l-p0 | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | False | -0.0181 | [-0.04763, 0.012009] |
| 2l-p1-replace vs 2l-p2-replace | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | False | +0.0272 | [0.016364, 0.038147] |
| 2l-p2 vs 2l-p0 | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | False | -0.0324 | [-0.052388, -0.011781] |
| 2l-p0b vs 2l-p0 | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | False | -0.0347 | [-0.061415, -0.008235] |

## Other families vs 2l-p0 (harm checks; Holm m=5 per family)

| family | arm | a | b | diff pp | cluster CI pp | Holm p | harm |
|---|---|---|---|---|---|---|---|
| cloze_open | 2l-p0b | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | 1.0 | False |
| cloze_open | 2l-p1 | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | 1.0 | False |
| cloze_open | 2l-p2 | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | 1.0 | False |
| cloze_open | 2l-p1-replace | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | 1.0 | False |
| cloze_open | 2l-p2-replace | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | 1.0 | False |
| cloze_mc | 2l-p0b | 25.9% | 20.7% | +5.17 | [1.724, 9.195] | 0.058595 | False |
| cloze_mc | 2l-p1 | 22.4% | 20.7% | +1.72 | [-1.149, 4.598] | 1.0 | False |
| cloze_mc | 2l-p2 | 22.4% | 20.7% | +1.72 | [-1.149, 4.598] | 1.0 | False |
| cloze_mc | 2l-p1-replace | 21.3% | 20.7% | +0.57 | [-2.874, 4.023] | 1.0 | False |
| cloze_mc | 2l-p2-replace | 21.8% | 20.7% | +1.15 | [-1.724, 4.598] | 1.0 | False |
| recall_near | 2l-p0b | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | 1.0 | False |
| recall_near | 2l-p1 | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | 1.0 | False |
| recall_near | 2l-p2 | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | 1.0 | False |
| recall_near | 2l-p1-replace | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | 1.0 | False |
| recall_near | 2l-p2-replace | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | 1.0 | False |
| lm_block BPB | 2l-p0b | — | — | -0.0061 | [-0.00723, -0.005059] | — | False |
| lm_block BPB | 2l-p1 | — | — | -0.0037 | [-0.004544, -0.002736] | — | False |
| lm_block BPB | 2l-p2 | — | — | -0.0071 | [-0.007996, -0.006198] | — | False |
| lm_block BPB | 2l-p1-replace | — | — | -0.0118 | [-0.013701, -0.009635] | — | False |
| lm_block BPB | 2l-p2-replace | — | — | -0.0112 | [-0.013062, -0.009051] | — | False |

## Gate / openness diagnostics (mechanism engagement)

| arm | gate_mean_tail | gate_mean_last | gate_slow_tail | sf_norm_tail | ss_norm_tail | beta/lam tail | out_rms_tail | mechanism_status |
|---|---|---|---|---|---|---|---|---|
| 2l-p1 | 0.286235 | 0.285329 | 0.275612 | 12.07712 | 113.460013 | — | 0.033716 | **ENGAGED_NO_GAIN_CAPACITY_OR_UNDERPOWERED** |
| 2l-p1-replace | 0.289663 | 0.288632 | 0.27899 | 10.465158 | 97.901219 | — | 0.019252 | **ENGAGED_NO_GAIN_CAPACITY_OR_UNDERPOWERED** |
| 2l-p2 | None | None | None | None | None | 0.497362/0.948991 | 0.030249 | **GENERIC_ABLATION_NO_BIOLOGICAL_GATE** |
| 2l-p2-replace | None | None | None | None | None | 0.497825/0.949063 | 0.024511 | **GENERIC_ABLATION_NO_BIOLOGICAL_GATE** |

## Plug-in controls (learned minus plug; positive diff pp = learned better)

| arm@plug | recall_far diff pp | cluster CI | McNemar p | lm_block BPB diff | CI |
|---|---|---|---|---|---|
| 2l-p1@gateoff | +0.00 | [0.0, 0.0] | 1 | +0.0003 | [0.000324, 0.000371] |
| 2l-p1@gate1 | +0.00 | [0.0, 0.0] | 1 | +0.0000 | [9e-06, 1.1e-05] |
| 2l-p1@stateoff | +0.00 | [0.0, 0.0] | 1 | +0.0000 | [3e-06, 5e-06] |
| 2l-p1@randomwrite | +0.00 | [0.0, 0.0] | 1 | +0.0000 | [7e-06, 9e-06] |
| 2l-p1-replace@gateoff | +0.00 | [0.0, 0.0] | 1 | +0.0006 | [0.000529, 0.000644] |
| 2l-p1-replace@gate1 | +0.00 | [0.0, 0.0] | 1 | +0.0000 | [2e-06, 3e-06] |
| 2l-p1-replace@stateoff | +0.00 | [0.0, 0.0] | 1 | +0.0000 | [-1e-06, 4e-06] |
| 2l-p1-replace@randomwrite | +0.00 | [0.0, 0.0] | 1 | +0.0000 | [1.3e-05, 1.9e-05] |
| 2l-p2@stateoff | +0.00 | [0.0, 0.0] | 1 | -0.0000 | [-1e-05, -3e-06] |
| 2l-p2@randomwrite | +0.00 | [0.0, 0.0] | 1 | -0.0001 | [-9.9e-05, -7.8e-05] |
| 2l-p2-replace@stateoff | +0.00 | [0.0, 0.0] | 1 | +0.0000 | [2e-06, 4e-06] |
| 2l-p2-replace@randomwrite | +0.00 | [0.0, 0.0] | 1 | -0.0001 | [-8e-05, -5.3e-05] |

## MDE at observed 2L rates

- 2l-p0 cloze_open: acc 0.000 (n=174), MDE ~0.0 pp
- 2l-p0 cloze_mc: acc 0.207 (n=174), MDE ~12.16 pp
- 2l-p0 recall_far: acc 0.000 (n=232), MDE ~0.0 pp
- 2l-p0 recall_near: acc 0.000 (n=87), MDE ~0.0 pp
- 2l-p0b cloze_open: acc 0.000 (n=174), MDE ~0.0 pp
- 2l-p0b cloze_mc: acc 0.259 (n=174), MDE ~13.14 pp
- 2l-p0b recall_far: acc 0.000 (n=232), MDE ~0.0 pp
- 2l-p0b recall_near: acc 0.000 (n=87), MDE ~0.0 pp
- 2l-p0 recall_far near floor: True (p0 acc 0.0000)
- floor-aware MDE (`recall_far`): normal-approx MDE at p0 0.0 pp (DEGENERATE at p0=0); exact McNemar after Holm needs >= 8 net discordant gains with zero losses = 3.45 pp

Honest negative accepted; see `plastic_8k_2l_protocol.md` for pre-registered bars and caveats.
