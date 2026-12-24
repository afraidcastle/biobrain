# E2b — sparse key geometry (d512/k16) in the 2L/8k plastic language pilot — budget `fast` (card t_f70a94e0)

_created 2026-12-24T07:47:24Z · single seed 20261224 · 8k development ruler v1 (696 tasks, sha `013f9f75d411f01f`) — NOT the frozen 16k suite_

**Evidence class:** FAST 2-min plumbing/mechanism smoke pilot ONLY (~1.23M tokens = 0.12-0.18 tok/param, far below Chinchilla ~140M) — NOT semantic evidence; do not interpret accuracy/nulls as evidence. A positive/interesting signal => re-run --budget mid.

## Verdict

- budget verdict: **FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE** (directional reading: **`AT_FLOOR_OR_UNINFORMATIVE`**)
- primary comparisons cleared (Holm m=2): {'2l-p1-e2-d512k16_vs_2l-p1': False, '2l-p1-e2-d512k16_vs_2l-p0-wide': False}; any_harm=False
- `2l-p1-e2-d256k16` no-harm vs `2l-p1`: True (harm families []; lm_block harm=False)
- `2l-p1-e2-d512k16` no-harm vs `2l-p1`: True (harm families []; lm_block harm=False)
- single-seed exploratory probe (seed 20261224): mid is NOT pre-registered; a positive is a candidate for E3 only and needs replication at the full ~140M budget / seed 20261225 with this frozen protocol before any scale-up or 6L port; honest negative/uninformative accepted. 2L is a minimal-cortex mechanism harness — do NOT compare its absolute numbers with the 6-layer runs.

## Geometry (only constants changed vs parent bio arm)

- parent `2l-p1`: d_k 64, k-WTA 32 (k/d 0.5), dv 64, heads 4
- new primary `2l-p1-e2-d512k16`: d_k 512, k-WTA 16 (k/d 0.03125), dv 64, heads 4
- new secondary `2l-p1-e2-d256k16`: d_k 256, k-WTA 16 (k/d 0.0625), dv 64, heads 4
- E2 synthetic winner: `sparse_highd_512_16`; completion readout NOT ported (no streaming form)

## Budget and timings

- steps 300 x 4096 = 1,228,800 tokens; warmup 30 steps; seed 20261224; pre_registered=True
- tokens/param: {'2l-p0': 0.181, '2l-p0b': 0.162, '2l-p1': 0.162, '2l-p0-wide': 0.119, '2l-p1-e2-d256k16': 0.14, '2l-p1-e2-d512k16': 0.119}
- train seconds: {'2l-p0': 20.13, '2l-p0b': 25.16, '2l-p1': 101.23, '2l-p0-wide': 40.84, '2l-p1-e2-d256k16': 207.94, '2l-p1-e2-d512k16': 175.71}
- val seconds: {'2l-p0': 1.0, '2l-p0b': 2.0, '2l-p1': 2.2, '2l-p0-wide': 1.4, '2l-p1-e2-d256k16': 2.8, '2l-p1-e2-d512k16': 3.6}
- arm eval seconds: {'2l-p0': 11.6, '2l-p0b': 11.1, '2l-p1': 64.6, '2l-p0-wide': 10.5, '2l-p1-e2-d256k16': 56.6, '2l-p1-e2-d512k16': 56.0}
- plug eval seconds: {('2l-p1-e2-d512k16', 'gateoff'): 56.1, ('2l-p1-e2-d512k16', 'stateoff'): 51.6, ('2l-p1-e2-d512k16', 'randomwrite'): 58.1}

## Arm summaries

| arm | status | layout | d_k | k-WTA | params | cloze_open | cloze_mc | recall_far | recall_near | lm_block BPB | val NLL | train s | tok/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2l-p0 | REUSED_PARENT | plain | — | — | 6,786,816 | 0/174 | 36/174 | 0/232 (nll 8.76469) | 0/87 | 2.6311 | 6.7251 | 20.13 | 61046.4 |
| 2l-p0b | REUSED_PARENT | plain | — | — | 7,574,784 | 0/174 | 45/174 | 0/232 (nll 8.72995) | 0/87 | 2.6250 | 6.7101 | 25.16 | 48831.7 |
| 2l-p1 | REUSED_PARENT | fill | 64 | 32 | 7,574,800 | 0/174 | 39/174 | 0/232 (nll 8.73133) | 0/87 | 2.6274 | 6.7156 | 101.23 | 12139.2 |
| 2l-p0-wide | NEW_CONTROL | plain | — | — | 10,327,296 | 0/174 | 40/174 | 0/232 (nll 8.67756) | 0/87 | 2.6058 | 6.6489 | 40.84 | 30087.3 |
| 2l-p1-e2-d256k16 | NEW_SECONDARY | fill | 256 | 16 | 8,754,448 | 0/174 | 40/174 | 0/232 (nll 8.71919) | 0/87 | 2.6223 | 6.7019 | 207.94 | 5909.4 |
| 2l-p1-e2-d512k16 | NEW_PRIMARY | fill | 512 | 16 | 10,327,312 | 0/174 | 41/174 | 0/232 (nll 8.74199) | 0/87 | 2.6231 | 6.7040 | 175.71 | 6993.3 |

## Primary endpoint `recall_far` (top-1, Holm m=2; cleared = diff>0 & both CIs exclude 0 & Holm p<.05)

| comparison | a | b | diff pp | cluster CI pp | task CI pp | McNemar p | Holm p | cleared gain | NLL diff | NLL cluster CI |
|---|---|---|---|---|---|---|---|---|---|---|
| 2l-p1-e2-d512k16 vs 2l-p1 | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | False | +0.0107 | [-0.007659, 0.027529] |
| 2l-p1-e2-d512k16 vs 2l-p0-wide | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | False | +0.0644 | [0.032927, 0.096576] |

## Secondary / exploratory `recall_far` comparisons (NOT confirmatory)

| comparison | a | b | diff pp | cluster CI pp | task CI pp | McNemar p | NLL diff | NLL cluster CI |
|---|---|---|---|---|---|---|---|---|
| 2l-p1-e2-d256k16_vs_2l-p1 | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | -0.0121 | [-0.02927, 0.003747] |
| 2l-p1-e2-d256k16_vs_2l-p0-wide | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | +0.0416 | [0.011443, 0.071119] |
| 2l-p0-wide_vs_2l-p1 | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | -0.0538 | [-0.084801, -0.023913] |
| 2l-p1-e2-d512k16_vs_2l-p0b | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | +0.0120 | [-0.020108, 0.042877] |
| 2l-p1-e2-d256k16_vs_2l-p0b | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | -0.0108 | [-0.039428, 0.016762] |

## Other families vs matched parent `2l-p1` (harm checks)

| family | arm | a | b | diff pp | cluster CI pp | Holm p (m) | harm |
|---|---|---|---|---|---|---|---|
| cloze_open | 2l-p1-e2-d256k16 | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | 1.0 (m=2) | False |
| cloze_open | 2l-p1-e2-d512k16 | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | 1.0 (m=2) | False |
| cloze_mc | 2l-p1-e2-d256k16 | 23.0% | 22.4% | +0.57 | [-1.724, 2.874] | 1.0 (m=2) | False |
| cloze_mc | 2l-p1-e2-d512k16 | 23.6% | 22.4% | +1.15 | [-1.724, 4.023] | 1.0 (m=2) | False |
| recall_near | 2l-p1-e2-d256k16 | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | 1.0 (m=2) | False |
| recall_near | 2l-p1-e2-d512k16 | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | 1.0 (m=2) | False |
| lm_block BPB | 2l-p1-e2-d256k16 | — | — | -0.0050 | [-0.005937, -0.004034] | — | False |
| lm_block BPB | 2l-p1-e2-d512k16 | — | — | -0.0043 | [-0.005268, -0.003212] | — | False |
| lm_block BPB | 2l-p0-wide | — | — | -0.0215 | [-0.023122, -0.019871] | — | False |

## Gate / openness diagnostics (training log; mechanism status)

| arm | gate_mean_tail | gate_mean_last | gate_slow_tail | sf_norm_tail | ss_norm_tail | out_rms_tail | mechanism_status |
|---|---|---|---|---|---|---|---|
| 2l-p1 | 0.286235 | 0.285329 | 0.275612 | 12.07712 | 113.460013 | 0.033716 | **INSUFFICIENT_EVIDENCE_NO_PLUGS** |
| 2l-p1-e2-d256k16 | 0.26969 | 0.271466 | 0.259096 | 10.568262 | 98.750355 | 0.009777 | **INSUFFICIENT_EVIDENCE_NO_PLUGS** |
| 2l-p1-e2-d512k16 | 0.273101 | 0.272846 | 0.262487 | 11.48843 | 107.341421 | 0.006726 | **ENGAGED_NO_GAIN_CAPACITY_OR_UNDERPOWERED** |

## Plug-in controls (learned minus plug; positive diff pp = learned better)

| arm@plug | recall_far diff pp | cluster CI | McNemar p | lm_block BPB diff | CI |
|---|---|---|---|---|---|
| 2l-p1-e2-d512k16@gateoff | +0.00 | [0.0, 0.0] | 1 | +0.0001 | [0.000106, 0.000122] |
| 2l-p1-e2-d512k16@stateoff | +0.00 | [0.0, 0.0] | 1 | +0.0000 | [0.0, 0.0] |
| 2l-p1-e2-d512k16@randomwrite | +0.00 | [0.0, 0.0] | 1 | +0.0000 | [4e-06, 5e-06] |

## Diagnostic vs E2 oracle fast port `oracle-2l-p1-e2-d512k16` (cross-objective, NOT comparable)

- reference: params 10327312, source `runs/oracle_memory_ceiling_e2/fast/evals/eval_oracle-2l-p1-e2-d512k16.json`, summaries: recall_far 0/232, lm_block BPB 2.5797

| comparison | a | oracle | diff pp | cluster CI pp | McNemar p | Holm p (m) | lm_block BPB diff | CI |
|---|---|---|---|---|---|---|---|---|
| 2l-p1-e2-d512k16_vs_oracle_e2_fast_d512k16 | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | 1 | 1 (m=2) | +0.0434 | [0.039444, 0.047502] |
| 2l-p1_vs_oracle_e2_fast_d512k16 | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | 1 | 1 (m=2) | +0.0476 | [0.043858, 0.051502] |

- caveat: different training objective/data (E1 oracle-copy episodes + NTP) and budget class (fast 300 steps vs this run); reference only

## MDE / floor diagnostics

- 2l-p1 cloze_open: acc 0.000 (n=174), MDE ~0.0 pp (DEGENERATE at 0)
- 2l-p1 cloze_mc: acc 0.224 (n=174), MDE ~12.52 pp
- 2l-p1 recall_far: acc 0.000 (n=232), MDE ~0.0 pp (DEGENERATE at 0)
- 2l-p1 recall_near: acc 0.000 (n=87), MDE ~0.0 pp (DEGENERATE at 0)
- 2l-p0-wide cloze_open: acc 0.000 (n=174), MDE ~0.0 pp (DEGENERATE at 0)
- 2l-p0-wide cloze_mc: acc 0.230 (n=174), MDE ~12.63 pp
- 2l-p0-wide recall_far: acc 0.000 (n=232), MDE ~0.0 pp (DEGENERATE at 0)
- 2l-p0-wide recall_near: acc 0.000 (n=87), MDE ~0.0 pp (DEGENERATE at 0)
- 2l-p1-e2-d512k16 cloze_open: acc 0.000 (n=174), MDE ~0.0 pp (DEGENERATE at 0)
- 2l-p1-e2-d512k16 cloze_mc: acc 0.236 (n=174), MDE ~12.74 pp
- 2l-p1-e2-d512k16 recall_far: acc 0.000 (n=232), MDE ~0.0 pp (DEGENERATE at 0)
- 2l-p1-e2-d512k16 recall_near: acc 0.000 (n=87), MDE ~0.0 pp (DEGENERATE at 0)
- floor-aware MDE (`recall_far`): parent `2l-p1` acc 0.0; exact McNemar after Holm (m=2) needs >= 7 net discordant gains with zero losses = 3.02 pp

## Leakage audit

- fast: windows 0/2400, episodes 0/600, boundary_viol 0
- mid: windows 0/39064, episodes 0/9766, boundary_viol 0
- frozen ruler v1 sha `013f9f75d411f01fb5218759ef5675bc351937d7bbd8359751aa841fc98c408c`

Honest negative/uninformative accepted; see `plastic_8k_2l_e2_protocol.md` for the pre-registered arms, primary comparisons, bar and caveats.
