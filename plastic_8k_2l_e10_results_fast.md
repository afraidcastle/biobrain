# E10 — attention-read memory-token bank on 2L/8k language — fast budget results (card `t_5651a6d6`)

Evidence label: **FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE — 300 steps x 4,096 = 1,228,800 tokens (0.17-0.18 tok/param, far below Chinchilla); pre-registered fast gate only; NOT semantic evidence about the attention-read memory-token interface.**

- budget: 300 steps × 4,096 tokens = 1,228,800 tokens/arm; warmup 30; seed 20261224
- objective: `CE_ntp(8 frozen windows x 256 targets = 2,048 NTP targets; mem arms: each window preceded by K=8 memory tokens written from the up-to-768 preceding stream tokens) + 0.01 * CE_fact(2 frozen early-fact tasks per step, 4-way candidate CE)`
- reading: **`LANGUAGE_BASELINE_DID_NOT_RECOVER`** (mechanical full-budget rule applied to this budget; NOT evidential at fast — see `reading_scope`) · fast gate passed: `True` (FAST_GATE_PASSED_RUN_FULL_ON_RENTAL)
- protocol: `plastic_8k_2l_e10_protocol.md` · evidence: `FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE — 300 steps x 4,096 = 1,228,800 tokens (0.17-0.18 tok/param, far below Chinchilla); pre-registered fast gate only; NOT semantic evidence about the attention-read memory-token interface.`

## Arms

| arm | role | kind | params | added | FLOPs/tok | recall_far | lm_block BPB | val NLL | earlyfact test top1 | test NLL(cand) | train s | peak VRAM MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `e10-memtoken` | PRIMARY attention-read memory-token bank (writer + prepended memory tokens) | memtoken | 7,014,656 | 227,840 | 13,765,385 | 0.0345 (8/232) | 2.27498 | 5.8020 | 0.3333 | 1.35379 | 17.43 | 445.2 |
| `e10-memtoken-shuffled` | CONTROL (shuffled-memory): same bank/params/compute, memory written from a different example (batch roll by 1; next sequence at eval) | memtoken | 7,014,656 | 227,840 | 13,765,385 | 0.0345 (8/232) | 2.27566 | 5.8003 | 0.3283 | 1.35341 | 17.2 | 445.2 |
| `e10-param-plain` | CONTROL (param-matched plain): d_ff 1684 (+227,328 params vs +227,840 bank params; -512 relative = 99.993% match) | plain | 7,014,144 | 227,328 | 14,218,752 | 0.0345 (8/232) | 2.27735 | 5.7937 | 0.3433 | 1.42288 | 12.04 | 392.1 |
| `e10-plain` | PLAIN 2L/8k baseline under the same objective/stream | plain | 6,786,816 | 0 | 13,764,096 | 0.0345 (8/232) | 2.27801 | 5.7943 | 0.355 | 1.41643 | 11.93 | 386.9 |

## Frozen 8k dev ruler families (frozen v1 sha `013f9f75d411f01f`, 696 tasks)

| arm | mode | cloze_open | cloze_mc | recall_far | recall_near | lm_block BPB | lm_block top1 |
|---|---|---|---|---|---|---|---|
| `e10-memtoken` | mem | 0.0000 | 0.3103 | 0.0345 | 0.0345 | 2.27498 | 0.1268 |
| `e10-memtoken-shuffled` | shuffled | 0.0000 | 0.3218 | 0.0345 | 0.0345 | 2.27566 | 0.1268 |
| `e10-param-plain` | plain | 0.0000 | 0.3161 | 0.0345 | 0.0345 | 2.27735 | 0.1267 |
| `e10-plain` | plain | 0.0000 | 0.3161 | 0.0345 | 0.0345 | 2.27801 | 0.1262 |

## Primary family — frozen early-fact test suite pooled top-1 (600 tasks; Holm m=5, floor >= 30%)

| key | diff pp | cluster CI | task CI | McNemar p | Holm p | cleared | direction | a acc | b acc |
|---|---|---|---|---|---|---|---|---|---|
| F-A memtoken vs shuffled-memory arm (memory-content control) | +0.50 | [-0.858, 1.929] | [-1.0, 2.0] | 0.663624 | 1.0 | False | gain | 0.3333 | 0.3283 |
| F-B memtoken vs param-matched plain (parameter/optimization control) | -1.00 | [-3.306, 1.252] | [-3.333, 1.333] | 0.479888 | 1.0 | False | loss | 0.3333 | 0.3433 |
| F-C memtoken vs plain 2L/8k baseline (truncated LM) | -2.17 | [-4.818, 0.516] | [-4.833, 0.504] | 0.142071 | 0.710355 | False | loss | 0.3333 | 0.3550 |
| F-D memtoken vs external-note prompt baseline | -1.50 | [-3.667, 0.663] | [-3.667, 0.667] | 0.232693 | 0.930772 | False | loss | 0.3333 | 0.3483 |
| F-E memtoken learned vs own memory-off plug (same-backbone memory readout effect) | -0.67 | [-2.665, 1.338] | [-2.667, 1.333] | 0.635828 | 1.0 | False | loss | 0.3333 | 0.3400 |

### Early-fact per-split secondary (synthetic 400 / natural 200, Holm m=5 each)

**synthetic**

| key | diff pp | cluster CI | task CI | McNemar p | Holm p | cleared | a acc | b acc |
|---|---|---|---|---|---|---|---|---|
| F-A memtoken vs shuffled-memory arm (memory-content control) | +1.00 | [-0.765, 2.828] | [-1.0, 3.0] | 0.454498 | 1.0 | False | 0.2375 | 0.2275 |
| F-B memtoken vs param-matched plain (parameter/optimization control) | -1.00 | [-4.067, 2.111] | [-4.25, 2.25] | 0.643969 | 1.0 | False | 0.2375 | 0.2475 |
| F-C memtoken vs plain 2L/8k baseline (truncated LM) | -2.25 | [-5.764, 1.015] | [-5.75, 1.0] | 0.232693 | 1.0 | False | 0.2375 | 0.2600 |
| F-D memtoken vs external-note prompt baseline | -1.50 | [-4.156, 1.034] | [-4.0, 1.0] | 0.32694 | 1.0 | False | 0.2375 | 0.2525 |
| F-E memtoken learned vs own memory-off plug (same-backbone memory readout effect) | +0.25 | [-2.469, 2.934] | [-2.75, 3.0] | 1.0 | 1.0 | False | 0.2375 | 0.2350 |

**natural**

| key | diff pp | cluster CI | task CI | McNemar p | Holm p | cleared | a acc | b acc |
|---|---|---|---|---|---|---|---|---|
| F-A memtoken vs shuffled-memory arm (memory-content control) | -0.50 | [-2.66, 1.596] | [-2.5, 2.0] | 1.0 | 1.0 | False | 0.5250 | 0.5300 |
| F-B memtoken vs param-matched plain (parameter/optimization control) | -1.00 | [-3.865, 1.914] | [-4.0, 2.0] | 0.726562 | 1.0 | False | 0.5250 | 0.5350 |
| F-C memtoken vs plain 2L/8k baseline (truncated LM) | -2.00 | [-6.468, 2.552] | [-6.5, 2.5] | 0.523467 | 1.0 | False | 0.5250 | 0.5450 |
| F-D memtoken vs external-note prompt baseline | -1.50 | [-5.612, 2.66] | [-6.0, 3.0] | 0.647606 | 1.0 | False | 0.5250 | 0.5400 |
| F-E memtoken learned vs own memory-off plug (same-backbone memory readout effect) | -2.50 | [-4.951, -0.503] | [-5.0, -0.5] | 0.0625 | 0.3125 | False | 0.5250 | 0.5500 |

### Early-fact val-suite diagnostic (hold-out template, train names; descriptive)

| key | a acc | b acc | diff pp | McNemar p |
|---|---|---|---|---|
| F-A memtoken vs shuffled-memory arm (memory-content control) | 0.3167 | 0.3100 | +0.67 | 0.625 |
| F-B memtoken vs param-matched plain (parameter/optimization control) | 0.3167 | 0.3300 | -1.33 | 0.503445 |
| F-C memtoken vs plain 2L/8k baseline (truncated LM) | 0.3167 | 0.3133 | +0.33 | 1.0 |
| F-D memtoken vs external-note prompt baseline | 0.3167 | 0.3300 | -1.33 | 0.454498 |

## Language-health family — `lm_block` BPB (non-inferiority margin +0.02 BPB; Holm m=4)

| key | BPB(a) | BPB(b) | diff | block-bootstrap 95% CI | NI cleared | harm | paired rows |
|---|---|---|---|---|---|---|---|
| L-A memtoken vs plain e10-plain (same objective/data) | 2.27498 | 2.27801 | -0.00302 | [-0.003475, -0.002518] | True | False | True |
| L-B memtoken vs read-only E8 plain e8-p0-obj001 | 2.27498 | 2.27627 | -0.00128 | [-0.001956, -0.000704] | True | False | True |
| L-C memtoken vs param-matched plain e10-param-plain | 2.27498 | 2.27735 | -0.00237 | [-0.003692, -0.001088] | True | False | True |
| L-D shuffled-memory vs plain e10-plain | 2.27566 | 2.27801 | -0.00235 | [-0.002776, -0.001877] | True | False | True |

Read-only E8 plain ref `e8-p0-obj001`: lm_block BPB 2.27627, recall_far acc 0.0345 (source `runs/plastic_8k_2l_e8/fast/evals/eval_e8-p0-obj001.json`).

## No-harm families vs e10-plain (Holm m=2 within family)

- **cloze_open**:
  - `e10-memtoken`: diff +0.00 pp, cluster CI [0.0, 0.0], McNemar p 1.0, Holm p 1.0, harm=False, gain=False
  - `e10-memtoken-shuffled`: diff +0.00 pp, cluster CI [0.0, 0.0], McNemar p 1.0, Holm p 1.0, harm=False, gain=False
- **cloze_mc**:
  - `e10-memtoken`: diff -0.57 pp, cluster CI [-2.299, 1.149], McNemar p 1.0, Holm p 1.0, harm=False, gain=False
  - `e10-memtoken-shuffled`: diff +0.57 pp, cluster CI [-1.149, 2.299], McNemar p 1.0, Holm p 1.0, harm=False, gain=False
- **recall_near**:
  - `e10-memtoken`: diff +0.00 pp, cluster CI [0.0, 0.0], McNemar p 1.0, Holm p 1.0, harm=False, gain=False
  - `e10-memtoken-shuffled`: diff +0.00 pp, cluster CI [0.0, 0.0], McNemar p 1.0, Holm p 1.0, harm=False, gain=False

## Secondary — `recall_far` span-exact top-1 on the frozen 8k ruler (Holm m=3, floor >= 5%)

| key | diff pp | cluster CI | task CI | McNemar p | Holm p | cleared | direction |
|---|---|---|---|---|---|---|---|
| R-A memtoken vs plain e10-plain | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1.0 | 1.0 | False | tie |
| R-B memtoken vs param-matched plain e10-param-plain | +0.00 | [-1.293, 1.293] | [-1.293, 1.293] | 1.0 | 1.0 | False | tie |
| R-C memtoken vs read-only E8 plain e8-p0-obj001 | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1.0 | 1.0 | False | tie |

## Interface diagnostics (descriptive)

- `e10-memtoken` memory_test: attn_last_L0 0.498954, attn_last_L1 0.380928, mem_norm 0.118966, mem_pair_cos 0.335428, mem_consec_diff 0.027131
- `e10-memtoken` shuffled_eval_test: attn_last_L0 0.498966, attn_last_L1 0.380788, mem_norm 0.118966, mem_pair_cos 0.335428, mem_consec_diff 0.027119
- `e10-memtoken` ruler attn mass on memory tokens: cloze_open=None, cloze_mc=None, recall_far=0.027337, recall_near=None, lm_block=0.026101
- `e10-memtoken-shuffled` learned_test: attn_last_L0 0.480385, attn_last_L1 0.31529, mem_norm 0.112041, mem_pair_cos 0.258821, mem_consec_diff 0.018745
- `e10-memtoken-shuffled` ruler attn mass on memory tokens: cloze_open=None, cloze_mc=None, recall_far=0.026096, recall_near=None, lm_block=0.024752

## Retention guard

- `e10-memtoken`: healthy=True lm_block_bpb_diff_vs_plain=-0.00302 CI [-0.003475, -0.002518] harm_families=[]
- `e10-memtoken-shuffled`: healthy=True lm_block_bpb_diff_vs_plain=-0.00235 CI [-0.002776, -0.001877] harm_families=[]
- `e10-param-plain`: healthy=True lm_block_bpb_diff_vs_plain=-0.00065 CI [-0.002106, 0.000868] harm_families=[]
- `e10-plain`: healthy=True lm_block_bpb_diff_vs_plain=+0.00000 CI [0.0, 0.0] harm_families=[]

## Plug-in diagnostics (within-checkpoint; descriptive)

| arm@plug | recall_far | lm_block BPB | attn mass (lm_block) |
|---|---|---|---|
| `e10-memtoken@memoff` | 8/232 | 2.28125 | None |
| `e10-memtoken@shuffled_mem` | 8/232 | 2.27569 | 0.026174 |
| `e10-memtoken-shuffled@memoff` | 8/232 | 2.28071 | None |

## Fast gate (pre-registered; criterion (iii) refined by the fast-budget amendment, see protocol §10)

- i_all_completed_finite_loss_decreased: `True`
- ii_mechanism_engaged: `True`
- iii_objective_language_sanity: `True`
- iv_audit_ok: `True`
- all_objective_applied: `True`
  - `e10-memtoken`: completed=True step=300 ce_ntp 9.061069 -> 5.811464 ce_fact 1.54554 -> 1.053561
  - `e10-memtoken-shuffled`: completed=True step=300 ce_ntp 9.061129 -> 5.813335 ce_fact 1.543968 -> 1.124661
  - `e10-param-plain`: completed=True step=300 ce_ntp 9.069868 -> 5.820864 ce_fact 1.517338 -> 1.0203
  - `e10-plain`: completed=True step=300 ce_ntp 9.070404 -> 5.826227 ce_fact 1.509871 -> 1.002319
- e10-plain lm_block BPB 2.27801 vs E8 fast plain ref 2.27627 + tol 0.03

### Fact-term learnability diagnostic (informational only; not a gate criterion)

- draft criterion: `primary tail-25% train ce_fact mean < first logged ce_fact` — min pairwise arm-series corr 0.9626 (task-mix noise dominates at 300 steps)
- `e10-memtoken`: first 1.5455, mean 1.3396 (sd 0.6318), first25 1.2262, last25 1.9583, last 1.0536, draft criterion met=False
- `e10-memtoken-shuffled`: first 1.544, mean 1.3834 (sd 0.7147), first25 1.2248, last25 2.1655, last 1.1247, draft criterion met=False
- `e10-param-plain`: first 1.5173, mean 1.4018 (sd 0.6752), first25 1.4088, last25 2.1363, last 1.0203, draft criterion met=False
- `e10-plain`: first 1.5099, mean 1.4107 (sd 0.7448), first25 1.1835, last25 2.177, last 1.0023, draft criterion met=False


## Reading rules (pre-registered)

primary must beat truncated LM, external-note, shuffled-memory and param-matched controls on the frozen early-fact/carry test suite (paired CIs exclude 0 + Holm m=5 McNemar p<.05, acc >= 30% floor) AND show no language harm (lm_block BPB non-inferior at +0.02 margin vs e10-plain and the read-only E8 plain ref e8-p0-obj001; no cloze_open/cloze_mc/recall_near harm vs e10-plain) with retention guard healthy -> MEMTOKEN_LANGUAGE_CANDIDATE (candidate for a controlled 16k/6L port decision later; do NOT start 6L here). If attention mass on memory tokens < 0.02 or the shuffled control matches (F-A not cleared) and the primary family is not cleared -> MEMTOKEN_ATTENTION_UNUSED_NEGATIVE. If language harm persists -> ATTENTION_INTERFACE_STILL_HARMS_LANGUAGE. If e10-plain lm_block BPB >= 1.76955 (E8 plain 1.56955 + 0.20) -> LANGUAGE_BASELINE_DID_NOT_RECOVER.

## Efficiency accounting (analytic; see `efficiency_spec`)

- bank added params: 227,840 (memtoken total 7,014,656; param-matched plain total 7,014,144 = -512 vs bank = 0.99775x)
- plain FLOPs/token (T=256): 13,764,096; added memory-interface FLOPs per nominal token: 1,288.6 (0.009% of base; 3.66% of the model-forward positions); E8 engram readout added 853,151 FLOPs/token (6.20%) and 280,106 params.

