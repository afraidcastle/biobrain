# E10 — attention-read memory-token bank on 2L/8k language — full budget results (card `t_5651a6d6`)

Evidence label: **SINGLE-SEED PILOT at the pre-registered ~140M-token budget (34,179 steps x 4,096 = 139,997,184 tokens; 19.9-20.6 tok/param): any positive is PILOT_POSITIVE_PENDING_REPLICATION and must replicate at seed 20261225 before any claim; honest negative accepted.**

- budget: 34179 steps × 4,096 tokens = 139,997,184 tokens/arm; warmup 500; seed 20261224
- objective: `CE_ntp(8 frozen windows x 256 targets = 2,048 NTP targets; mem arms: each window preceded by K=8 memory tokens written from the up-to-768 preceding stream tokens) + 0.01 * CE_fact(2 frozen early-fact tasks per step, 4-way candidate CE)`
- reading: **`ATTENTION_INTERFACE_STILL_HARMS_LANGUAGE`** (mechanical full-budget rule applied to this budget; NOT evidential at fast — see `reading_scope`) · fast gate passed: `False` (TASK_NOT_LEARNED_AT_FAST_OR_GATE_FAILED)
- protocol: `plastic_8k_2l_e10_protocol.md` · evidence: `SINGLE-SEED PILOT at the pre-registered ~140M-token budget (34,179 steps x 4,096 = 139,997,184 tokens; 19.9-20.6 tok/param): any positive is PILOT_POSITIVE_PENDING_REPLICATION and must replicate at seed 20261225 before any claim; honest negative accepted.`

## Arms

| arm | role | kind | params | added | FLOPs/tok | recall_far | lm_block BPB | val NLL | earlyfact test top1 | test NLL(cand) | train s | peak VRAM MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `e10-memtoken` | PRIMARY attention-read memory-token bank (writer + prepended memory tokens) | memtoken | 7,014,656 | 227,840 | 13,765,385 | 0.0647 (15/232) | 1.57633 | 5.0402 | 0.99 | 0.0532 | 713.99 | 1101.5 |
| `e10-memtoken-shuffled` | CONTROL (shuffled-memory): same bank/params/compute, memory written from a different example (batch roll by 1; next sequence at eval) | memtoken | 7,014,656 | 227,840 | 13,765,385 | 0.0690 (16/232) | 1.60122 | 4.8634 | 0.34 | 1.31821 | 709.83 | 1101.5 |
| `e10-param-plain` | CONTROL (param-matched plain): d_ff 1684 (+227,328 params vs +227,840 bank params; -512 relative = 99.993% match) | plain | 7,014,144 | 227,328 | 14,218,752 | 0.0862 (20/232) | 1.56431 | 3.8996 | 0.3583 | 1.59036 | 528.44 | 1101.5 |
| `e10-plain` | PLAIN 2L/8k baseline under the same objective/stream | plain | 6,786,816 | 0 | 13,764,096 | 0.0776 (18/232) | 1.56778 | 3.9076 | 0.3533 | 1.58919 | 525.62 | 1098.0 |

## Frozen 8k dev ruler families (frozen v1 sha `013f9f75d411f01f`, 696 tasks)

| arm | mode | cloze_open | cloze_mc | recall_far | recall_near | lm_block BPB | lm_block top1 |
|---|---|---|---|---|---|---|---|
| `e10-memtoken` | mem | 0.0000 | 0.5345 | 0.0647 | 0.0920 | 1.57633 | 0.2840 |
| `e10-memtoken-shuffled` | shuffled | 0.0057 | 0.6092 | 0.0690 | 0.0805 | 1.60122 | 0.2754 |
| `e10-param-plain` | plain | 0.0172 | 0.6264 | 0.0862 | 0.1609 | 1.56431 | 0.2873 |
| `e10-plain` | plain | 0.0172 | 0.6724 | 0.0776 | 0.1724 | 1.56778 | 0.2855 |

## Primary family — frozen early-fact test suite pooled top-1 (600 tasks; Holm m=5, floor >= 30%)

| key | diff pp | cluster CI | task CI | McNemar p | Holm p | cleared | direction | a acc | b acc |
|---|---|---|---|---|---|---|---|---|---|
| F-A memtoken vs shuffled-memory arm (memory-content control) | +65.00 | [60.932, 68.982] | [61.167, 68.667] | 0.0 | 0.0 | True | gain | 0.9900 | 0.3400 |
| F-B memtoken vs param-matched plain (parameter/optimization control) | +63.17 | [59.487, 66.842] | [59.333, 67.0] | 0.0 | 0.0 | True | gain | 0.9900 | 0.3583 |
| F-C memtoken vs plain 2L/8k baseline (truncated LM) | +63.67 | [59.894, 67.464] | [60.0, 67.333] | 0.0 | 0.0 | True | gain | 0.9900 | 0.3533 |
| F-D memtoken vs external-note prompt baseline | +51.50 | [47.531, 55.422] | [47.5, 55.5] | 0.0 | 0.0 | True | gain | 0.9900 | 0.4750 |
| F-E memtoken learned vs own memory-off plug (same-backbone memory readout effect) | +66.00 | [62.157, 69.605] | [62.167, 69.667] | 0.0 | 0.0 | True | gain | 0.9900 | 0.3300 |

### Early-fact per-split secondary (synthetic 400 / natural 200, Holm m=5 each)

**synthetic**

| key | diff pp | cluster CI | task CI | McNemar p | Holm p | cleared | a acc | b acc |
|---|---|---|---|---|---|---|---|---|
| F-A memtoken vs shuffled-memory arm (memory-content control) | +76.75 | [72.351, 80.905] | [72.5, 80.75] | 0.0 | 0.0 | True | 1.0000 | 0.2325 |
| F-B memtoken vs param-matched plain (parameter/optimization control) | +74.25 | [70.052, 78.465] | [69.994, 78.25] | 0.0 | 0.0 | True | 1.0000 | 0.2575 |
| F-C memtoken vs plain 2L/8k baseline (truncated LM) | +73.00 | [68.718, 77.394] | [68.5, 77.25] | 0.0 | 0.0 | True | 1.0000 | 0.2700 |
| F-D memtoken vs external-note prompt baseline | +59.00 | [54.156, 63.789] | [54.0, 63.75] | 0.0 | 0.0 | True | 1.0000 | 0.4100 |
| F-E memtoken learned vs own memory-off plug (same-backbone memory readout effect) | +75.00 | [70.936, 79.187] | [70.744, 79.25] | 0.0 | 0.0 | True | 1.0000 | 0.2500 |

**natural**

| key | diff pp | cluster CI | task CI | McNemar p | Holm p | cleared | a acc | b acc |
|---|---|---|---|---|---|---|---|---|
| F-A memtoken vs shuffled-memory arm (memory-content control) | +41.50 | [34.343, 48.438] | [34.5, 48.5] | 0.0 | 0.0 | True | 0.9700 | 0.5550 |
| F-B memtoken vs param-matched plain (parameter/optimization control) | +41.00 | [34.737, 47.318] | [34.0, 47.5] | 0.0 | 0.0 | True | 0.9700 | 0.5600 |
| F-C memtoken vs plain 2L/8k baseline (truncated LM) | +45.00 | [38.35, 51.759] | [38.0, 52.0] | 0.0 | 0.0 | True | 0.9700 | 0.5200 |
| F-D memtoken vs external-note prompt baseline | +36.50 | [29.648, 43.35] | [30.0, 43.0] | 0.0 | 0.0 | True | 0.9700 | 0.6050 |
| F-E memtoken learned vs own memory-off plug (same-backbone memory readout effect) | +48.00 | [41.176, 55.122] | [41.5, 55.0] | 0.0 | 0.0 | True | 0.9700 | 0.4900 |

### Early-fact val-suite diagnostic (hold-out template, train names; descriptive)

| key | a acc | b acc | diff pp | McNemar p |
|---|---|---|---|---|
| F-A memtoken vs shuffled-memory arm (memory-content control) | 0.9833 | 0.3900 | +59.33 | 0.0 |
| F-B memtoken vs param-matched plain (parameter/optimization control) | 0.9833 | 0.3400 | +64.33 | 0.0 |
| F-C memtoken vs plain 2L/8k baseline (truncated LM) | 0.9833 | 0.3367 | +64.67 | 0.0 |
| F-D memtoken vs external-note prompt baseline | 0.9833 | 0.5533 | +43.00 | 0.0 |

## Language-health family — `lm_block` BPB (non-inferiority margin +0.02 BPB; Holm m=4)

| key | BPB(a) | BPB(b) | diff | block-bootstrap 95% CI | NI cleared | harm | paired rows |
|---|---|---|---|---|---|---|---|
| L-A memtoken vs plain e10-plain (same objective/data) | 1.57633 | 1.56778 | +0.00855 | [0.006218, 0.011169] | True | False | True |
| L-B memtoken vs read-only E8 plain e8-p0-obj001 | 1.57633 | 1.56955 | +0.00678 | n/a | True | False | False |
| L-C memtoken vs param-matched plain e10-param-plain | 1.57633 | 1.56431 | +0.01201 | [0.009077, 0.015049] | True | False | True |
| L-D shuffled-memory vs plain e10-plain | 1.60122 | 1.56778 | +0.03344 | [0.028797, 0.038819] | False | True | True |

Read-only E8 plain ref `e8-p0-obj001`: lm_block BPB 1.56955, recall_far acc 0.0819 (source `plastic_8k_2l_e8_results_full.json`).

## No-harm families vs e10-plain (Holm m=2 within family)

- **cloze_open**:
  - `e10-memtoken`: diff -1.72 pp, cluster CI [-4.023, 0.0], McNemar p 0.25, Holm p 0.5, harm=False, gain=False
  - `e10-memtoken-shuffled`: diff -1.15 pp, cluster CI [-2.874, 0.0], McNemar p 0.5, Holm p 0.5, harm=False, gain=False
- **cloze_mc**:
  - `e10-memtoken`: diff -13.79 pp, cluster CI [-22.414, -4.598], McNemar p 0.002233, Holm p 0.004466, harm=True, gain=False
  - `e10-memtoken-shuffled`: diff -6.32 pp, cluster CI [-13.793, 1.149], McNemar p 0.098872, Holm p 0.098872, harm=False, gain=False
- **recall_near**:
  - `e10-memtoken`: diff -8.05 pp, cluster CI [-13.793, -3.448], McNemar p 0.015625, Holm p 0.015625, harm=True, gain=False
  - `e10-memtoken-shuffled`: diff -9.20 pp, cluster CI [-14.943, -3.448], McNemar p 0.007812, Holm p 0.015624, harm=True, gain=False

## Secondary — `recall_far` span-exact top-1 on the frozen 8k ruler (Holm m=3, floor >= 5%)

| key | diff pp | cluster CI | task CI | McNemar p | Holm p | cleared | direction |
|---|---|---|---|---|---|---|---|
| R-A memtoken vs plain e10-plain | -1.29 | [-3.017, 0.0] | [-3.017, 0.0] | 0.25 | 0.25 | False | loss |
| R-B memtoken vs param-matched plain e10-param-plain | -2.16 | [-4.31, 0.0] | [-4.741, 0.0] | 0.125 | 0.25 | False | loss |
| R-C memtoken vs read-only E8 plain e8-p0-obj001 | point only a=0.0647 b=0.0819 | n/a | n/a | n/a | n/a | False | n/a |

## Interface diagnostics (descriptive)

- `e10-memtoken` memory_test: attn_last_L0 0.655473, attn_last_L1 0.427378, mem_norm 0.600866, mem_pair_cos 0.319947, mem_consec_diff 0.1634
- `e10-memtoken` shuffled_eval_test: attn_last_L0 0.6556, attn_last_L1 0.427005, mem_norm 0.600866, mem_pair_cos 0.319947, mem_consec_diff 0.164354
- `e10-memtoken` ruler attn mass on memory tokens: cloze_open=None, cloze_mc=None, recall_far=0.131164, recall_near=None, lm_block=0.134327
- `e10-memtoken-shuffled` learned_test: attn_last_L0 0.378888, attn_last_L1 0.351898, mem_norm 2.659392, mem_pair_cos 0.150227, mem_consec_diff 0.042336
- `e10-memtoken-shuffled` ruler attn mass on memory tokens: cloze_open=None, cloze_mc=None, recall_far=0.09705, recall_near=None, lm_block=0.100905

## Retention guard

- `e10-memtoken`: healthy=False lm_block_bpb_diff_vs_plain=+0.00855 CI [0.006218, 0.011169] harm_families=['cloze_mc', 'recall_near']
- `e10-memtoken-shuffled`: healthy=False lm_block_bpb_diff_vs_plain=+0.03344 CI [0.028797, 0.038819] harm_families=['recall_near']
- `e10-param-plain`: healthy=True lm_block_bpb_diff_vs_plain=-0.00346 CI [-0.005705, -0.001112] harm_families=[]
- `e10-plain`: healthy=True lm_block_bpb_diff_vs_plain=+0.00000 CI [0.0, 0.0] harm_families=[]

## Plug-in diagnostics (within-checkpoint; descriptive)

| arm@plug | recall_far | lm_block BPB | attn mass (lm_block) |
|---|---|---|---|
| `e10-memtoken@memoff` | 15/232 | 1.99959 | None |
| `e10-memtoken@shuffled_mem` | 16/232 | 1.60561 | 0.1341 |
| `e10-memtoken-shuffled@memoff` | 14/232 | 1.92507 | None |

## Fast gate (pre-registered; criterion (iii) refined by the fast-budget amendment, see protocol §10)

- i_all_completed_finite_loss_decreased: `True`
- ii_mechanism_engaged: `False`
- iii_objective_language_sanity: `True`
- iv_audit_ok: `True`
- all_objective_applied: `True`
  - `e10-memtoken`: completed=True step=34179 ce_ntp 9.061043 -> 3.946764 ce_fact 1.542171 -> 1.718482
  - `e10-memtoken-shuffled`: completed=True step=34179 ce_ntp 9.061085 -> 4.010814 ce_fact 1.546638 -> 1.886339
  - `e10-param-plain`: completed=True step=34179 ce_ntp 9.069875 -> 3.971689 ce_fact 1.517338 -> 1.849567
  - `e10-plain`: completed=True step=34179 ce_ntp 9.070447 -> 3.954844 ce_fact 1.510344 -> 1.860472
- e10-plain lm_block BPB 1.56778 vs E8 fast plain ref 2.27627 + tol 0.03

### Fact-term learnability diagnostic (informational only; not a gate criterion)

- draft criterion: `primary tail-25% train ce_fact mean < first logged ce_fact` — min pairwise arm-series corr 0.3138 (task-mix noise dominates at 300 steps)
- `e10-memtoken`: first 1.5422, mean 0.1477 (sd 0.3989), first25 0.4268, last25 0.0533, last 1.7185, draft criterion met=True
- `e10-memtoken-shuffled`: first 1.5466, mean 1.2902 (sd 0.4903), first25 1.3785, last25 1.2373, last 1.8863, draft criterion met=True
- `e10-param-plain`: first 1.5173, mean 1.286 (sd 0.4878), first25 1.3647, last25 1.2351, last 1.8496, draft criterion met=True
- `e10-plain`: first 1.5103, mean 1.2871 (sd 0.483), first25 1.3695, last25 1.2353, last 1.8605, draft criterion met=True


## Reading rules (pre-registered)

primary must beat truncated LM, external-note, shuffled-memory and param-matched controls on the frozen early-fact/carry test suite (paired CIs exclude 0 + Holm m=5 McNemar p<.05, acc >= 30% floor) AND show no language harm (lm_block BPB non-inferior at +0.02 margin vs e10-plain and the read-only E8 plain ref e8-p0-obj001; no cloze_open/cloze_mc/recall_near harm vs e10-plain) with retention guard healthy -> MEMTOKEN_LANGUAGE_CANDIDATE (candidate for a controlled 16k/6L port decision later; do NOT start 6L here). If attention mass on memory tokens < 0.02 or the shuffled control matches (F-A not cleared) and the primary family is not cleared -> MEMTOKEN_ATTENTION_UNUSED_NEGATIVE. If language harm persists -> ATTENTION_INTERFACE_STILL_HARMS_LANGUAGE. If e10-plain lm_block BPB >= 1.76955 (E8 plain 1.56955 + 0.20) -> LANGUAGE_BASELINE_DID_NOT_RECOVER.

## Efficiency accounting (analytic; see `efficiency_spec`)

- bank added params: 227,840 (memtoken total 7,014,656; param-matched plain total 7,014,144 = -512 vs bank = 0.99775x)
- plain FLOPs/token (T=256): 13,764,096; added memory-interface FLOPs per nominal token: 1,288.6 (0.009% of base; 3.66% of the model-forward positions); E8 engram readout added 853,151 FLOPs/token (6.20%) and 280,106 params.

