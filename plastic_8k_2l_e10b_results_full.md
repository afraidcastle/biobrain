# E10b — selective, position-safe attention-read memory-token interface on 2L/8k language — full budget results (card `t_93285871`)

Evidence label: **SINGLE-SEED PILOT at the pre-registered ~140M-token budget (34,179 steps x 4,096 = 139,997,184 tokens; 19.9 tok/param): any positive is PILOT_POSITIVE_PENDING_REPLICATION and must replicate at seed 20261225 before any claim; honest negative accepted.**

- budget: 34179 steps × 4,096 tokens = 139,997,184 tokens/arm; warmup 500; seed 20261224
- objective: `CE_ntp(8 frozen windows x 256 targets = 2,048 NTP targets) + 0.01 * CE_fact(2 frozen early-fact tasks per step, 4-way candidate CE). e10b-cond-mem / e10b-cond-mem-shuffled: CE_ntp is a PLAIN forward (no memory tokens) and ONLY CE_fact uses the memory path (A -> K=8 memory tokens at dedicated positions -> Q); e10b-dropout / e10b-posfix: CE_ntp also uses the memory path (each NTP window preceded by K=8 memory tokens written from the up-to-768 preceding stream tokens); dropout nulls p=0.5 of the 8 NTP windows per step (K zero vectors) deterministically`
- reading: **`SELECTIVE_MEMTOKEN_LANGUAGE_CANDIDATE`** (mechanical full-budget rule applied to this budget; NOT evidential at fast — see `reading_scope`) · fast gate passed: `False` (TASK_NOT_LEARNED_AT_FAST_OR_GATE_FAILED)
- protocol: `plastic_8k_2l_e10b_protocol.md` · reading detail: primary test top-1 0.9983, F-A..F-D cleared True, language_harm False, dropout_removes_harm False, posfix_removes_harm False, forced_memory_stress_harms True

## Arms

| arm | role | kind | NTP mem | params | added | FLOPs/tok | recall_far | lm_block BPB | val NLL | earlyfact test top1 | train s | peak VRAM MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `e10b-cond-mem` | PRIMARY selective conditional on-demand memory (dedicated memory positions; NTP + standard ruler eval run the plain path) | cond | False | 7,017,728 | 230,912 | 13,764,544 | 0.0776 (18/232) | 1.56588 | 3.9042 | 0.9983 | 1262.92 | 1101.5 |
| `e10b-cond-mem-shuffled` | CONTROL (shuffled-memory, conditional): same bank/params/compute, memory on the query path written from a different example | cond | False | 7,017,728 | 230,912 | 13,764,544 | 0.0862 (20/232) | 1.56630 | 3.9056 | 0.3283 | 1231.42 | 1101.5 |
| `e10b-dropout` | CONTROL (memory dropout): always-on memory on every NTP window + dedicated memory positions, 50% of NTP windows get null (zero) memory | memtoken | True | 7,017,728 | 230,912 | 13,765,385 | 0.0733 (17/232) | 1.56617 | 4.5422 | 0.9883 | 1429.15 | 1101.5 |
| `e10b-posfix` | CONTROL (posfix): E10 always-on memory on NTP and ruler chunks with dedicated memory positions only (no dropout, no routing) | memtoken | True | 7,017,728 | 230,912 | 13,765,385 | 0.0733 (17/232) | 1.56462 | 4.5154 | 0.9883 | 1407.8 | 1101.5 |

Read-only E10 references (never modified): `e10-plain` lm_block BPB 1.56778, `e10-param-plain` 1.56431 (source `plastic_8k_2l_e10_results_full.json`); E8 plain `e8-p0-obj001` lm_block BPB 1.56955, recall_far 0.0819.

## Frozen 8k dev ruler families (frozen v1 sha `013f9f75d411f01f`, 696 tasks; cond arms on their STANDARD PLAIN path, always-on arms on their memory path)

| arm | mode | cloze_open | cloze_mc | recall_far | recall_near | lm_block BPB | lm_block top1 | attn mass (lm_block) |
|---|---|---|---|---|---|---|---|---|
| `e10b-cond-mem` | plain | 0.0057 | 0.6782 | 0.0776 | 0.1609 | 1.56588 | 0.2873 | None |
| `e10b-cond-mem-shuffled` | plain | 0.0172 | 0.6264 | 0.0862 | 0.1379 | 1.56630 | 0.2866 | None |
| `e10b-dropout` | mem | 0.0000 | 0.6437 | 0.0733 | 0.1379 | 1.56617 | 0.2864 | 0.158431 |
| `e10b-posfix` | mem | 0.0000 | 0.4885 | 0.0733 | 0.0805 | 1.56462 | 0.2865 | 0.19395 |

## Primary family — frozen early-fact test suite pooled top-1 (600 tasks; Holm m=5, floor >= 30%, primary reading requires >= 90%)

| key | diff pp | cluster CI | task CI | McNemar/Fisher p | Holm p | cleared | direction | a acc | b acc | method |
|---|---|---|---|---|---|---|---|---|---|---|
| F-A cond-mem vs shuffled-memory conditional arm (memory-content control) | +67.00 | [63.055, 70.785] | [63.167, 70.667] | McNemar 0.0 | 0.0 | True | gain | 0.9983 | 0.3283 | paired (exact two-sided McNemar + task & book-cluster bootstrap 95% CIs) |
| F-B cond-mem vs read-only E10 param-matched plain e10-param-plain (parameter/optimization control) | +64.00 | [60.434, 67.637] | n/a | Fisher 0.0 | 0.0 | True | gain | 0.9983 | 0.3583 | per-book cluster bootstrap on the pooled top-1 diff (n_boot=4000, seed=1234; E10 results-JSON per_book counts) + exact two-sided Fisher on pooled counts; E10 ref per-task rows unavailable at full |
| F-C cond-mem vs read-only E10 plain 2L/8k baseline e10-plain (truncated LM) | +64.50 | [60.826, 68.189] | n/a | Fisher 0.0 | 0.0 | True | gain | 0.9983 | 0.3533 | per-book cluster bootstrap on the pooled top-1 diff (n_boot=4000, seed=1234; E10 results-JSON per_book counts) + exact two-sided Fisher on pooled counts; E10 ref per-task rows unavailable at full |
| F-D cond-mem vs read-only E10 external-note prompt baseline e10-plain[note] | +52.33 | [48.239, 56.324] | n/a | Fisher 0.0 | 0.0 | True | gain | 0.9983 | 0.4750 | per-book cluster bootstrap on the pooled top-1 diff (n_boot=4000, seed=1234; E10 results-JSON per_book counts) + exact two-sided Fisher on pooled counts; E10 ref per-task rows unavailable at full |
| F-E cond-mem learned vs own memory-off plug (same-backbone memory readout effect) | +72.00 | [68.491, 75.626] | [68.333, 75.5] | McNemar 0.0 | 0.0 | True | gain | 0.9983 | 0.2783 | paired (exact two-sided McNemar + task & book-cluster bootstrap 95% CIs) |

### Early-fact per-split secondary (synthetic 400 / natural 200, Holm m=5 each)

**synthetic**

| key | diff pp | cluster CI | task CI | McNemar/Fisher p | Holm p | cleared | a acc | b acc |
|---|---|---|---|---|---|---|---|---|
| F-A cond-mem vs shuffled-memory conditional arm (memory-content control) | +78.00 | [73.67, 81.968] | [73.75, 81.75] | McNemar 0.0 | 0.0 | True | 1.0000 | 0.2200 |
| F-B cond-mem vs read-only E10 param-matched plain e10-param-plain (parameter/optimization control) | +74.25 | [69.922, 78.478] | n/a | Fisher 0.0 | 0.0 | True | 1.0000 | 0.2575 |
| F-C cond-mem vs read-only E10 plain 2L/8k baseline e10-plain (truncated LM) | +73.00 | [68.558, 77.273] | n/a | Fisher 0.0 | 0.0 | True | 1.0000 | 0.2700 |
| F-D cond-mem vs read-only E10 external-note prompt baseline e10-plain[note] | +59.00 | [54.321, 63.819] | n/a | Fisher 0.0 | 0.0 | True | 1.0000 | 0.4100 |
| F-E cond-mem learned vs own memory-off plug (same-backbone memory readout effect) | +75.75 | [71.707, 80.0] | [71.5, 79.75] | McNemar 0.0 | 0.0 | True | 1.0000 | 0.2425 |

**natural**

| key | diff pp | cluster CI | task CI | McNemar/Fisher p | Holm p | cleared | a acc | b acc |
|---|---|---|---|---|---|---|---|---|
| F-A cond-mem vs shuffled-memory conditional arm (memory-content control) | +45.00 | [38.0, 52.041] | [38.0, 51.5] | McNemar 0.0 | 0.0 | True | 0.9950 | 0.5450 |
| F-B cond-mem vs read-only E10 param-matched plain e10-param-plain (parameter/optimization control) | +43.50 | [36.893, 50.0] | n/a | Fisher 0.0 | 0.0 | True | 0.9950 | 0.5600 |
| F-C cond-mem vs read-only E10 plain 2L/8k baseline e10-plain (truncated LM) | +47.50 | [40.74, 54.167] | n/a | Fisher 0.0 | 0.0 | True | 0.9950 | 0.5200 |
| F-D cond-mem vs read-only E10 external-note prompt baseline e10-plain[note] | +39.00 | [32.353, 45.673] | n/a | Fisher 0.0 | 0.0 | True | 0.9950 | 0.6050 |
| F-E cond-mem learned vs own memory-off plug (same-backbone memory readout effect) | +64.50 | [58.0, 71.134] | [58.0, 71.0] | McNemar 0.0 | 0.0 | True | 0.9950 | 0.3500 |

### Early-fact val-suite diagnostic (descriptive; not a verdict input)

| key | a acc | b acc | diff pp | Holm p |
|---|---|---|---|---|
| F-A cond-mem vs shuffled-memory conditional arm (memory-content control) | 1.0000 | 0.4067 | +59.33 | 0.0 |
| F-B cond-mem vs read-only E10 param-matched plain e10-param-plain (parameter/optimization control) | 1.0000 | 0.3400 | +66.00 | 0.0 |
| F-C cond-mem vs read-only E10 plain 2L/8k baseline e10-plain (truncated LM) | 1.0000 | 0.3367 | +66.33 | 0.0 |
| F-D cond-mem vs read-only E10 external-note prompt baseline e10-plain[note] | 1.0000 | 0.5533 | +44.67 | 0.0 |
| F-E cond-mem learned vs own memory-off plug (same-backbone memory readout effect) | 1.0000 | 0.3200 | +68.00 | 0.0 |

## Language-health family — `lm_block` BPB vs read-only E10 refs (NI margin +0.02 BPB; Holm m=4)

| key | BPB(a) | BPB(b) | diff | block-bootstrap 95% CI | NI cleared | harm | paired rows | method |
|---|---|---|---|---|---|---|---|---|
| L-A cond-mem (standard plain path) vs read-only e10-plain | 1.56588 | 1.56778 | -0.00190 | n/a | True | False | False | point diff (E10 full per-book rows unavailable; E10 protocol point-only convention) |
| L-B cond-mem (standard plain path) vs read-only e10-param-plain | 1.56588 | 1.56431 | +0.00157 | n/a | True | False | False | point diff (E10 full per-book rows unavailable; E10 protocol point-only convention) |
| L-C dropout (always-on memory) vs read-only e10-plain | 1.56617 | 1.56778 | -0.00161 | n/a | True | False | False | point diff (E10 full per-book rows unavailable; E10 protocol point-only convention) |
| L-D posfix (always-on memory, dedicated positions) vs read-only e10-plain | 1.56462 | 1.56778 | -0.00316 | n/a | True | False | False | point diff (E10 full per-book rows unavailable; E10 protocol point-only convention) |

### Paired in-bundle `lm_block` BPB contrasts (29-book paired block bootstrap)

| key | diff BPB | block CI | task CI | n blocks |
|---|---|---|---|---|
| W-A cond-mem vs dropout (paired in-bundle arm contrast) | -0.00029 | [-0.00258, 0.001908] | [-0.002586, 0.001792] | 29 |
| W-B cond-mem vs posfix (paired in-bundle arm contrast) | +0.00126 | [-0.000554, 0.00313] | [-0.000483, 0.003041] | 29 |
| W-C cond-mem vs cond-mem-shuffled (paired in-bundle arm contrast) | -0.00042 | [-0.001693, 0.000997] | [-0.001692, 0.000984] | 29 |

### Per-arm `lm_block` BPB vs read-only e10-plain (retention)

| arm | BPB | diff vs e10-plain | CI | NI cleared | harm | paired rows |
|---|---|---|---|---|---|---|
| `e10b-cond-mem` | 1.56588 | -0.00190 | n/a | True | False | False |
| `e10b-cond-mem-shuffled` | 1.56630 | -0.00148 | n/a | True | False | False |
| `e10b-dropout` | 1.56617 | -0.00161 | n/a | True | False | False |
| `e10b-posfix` | 1.56462 | -0.00316 | n/a | True | False | False |

## No-harm families vs read-only e10-plain (Holm m=4: the 4 new arms)

- **cloze_open**:
  - `e10b-cond-mem`: acc 0.0057 vs plain 0.0172, diff -1.15 pp, cluster CI n/a, Holm p 1.0, harm=False, gain=False (unpaired exact two-sided Fisher on pooled counts vs read-only E10 full results (E10 full per-task/per-book ruler rows unavailable))
  - `e10b-cond-mem-shuffled`: acc 0.0172 vs plain 0.0172, diff +0.00 pp, cluster CI n/a, Holm p 1.0, harm=False, gain=False (unpaired exact two-sided Fisher on pooled counts vs read-only E10 full results (E10 full per-task/per-book ruler rows unavailable))
  - `e10b-dropout`: acc 0.0000 vs plain 0.0172, diff -1.72 pp, cluster CI n/a, Holm p 0.991354, harm=False, gain=False (unpaired exact two-sided Fisher on pooled counts vs read-only E10 full results (E10 full per-task/per-book ruler rows unavailable))
  - `e10b-posfix`: acc 0.0000 vs plain 0.0172, diff -1.72 pp, cluster CI n/a, Holm p 0.991354, harm=False, gain=False (unpaired exact two-sided Fisher on pooled counts vs read-only E10 full results (E10 full per-task/per-book ruler rows unavailable))
- **cloze_mc**:
  - `e10b-cond-mem`: acc 0.6782 vs plain 0.6724, diff +0.57 pp, cluster CI n/a, Holm p 1.0, harm=False, gain=False (unpaired exact two-sided Fisher on pooled counts vs read-only E10 full results (E10 full per-task/per-book ruler rows unavailable))
  - `e10b-cond-mem-shuffled`: acc 0.6264 vs plain 0.6724, diff -4.60 pp, cluster CI n/a, Holm p 1.0, harm=False, gain=False (unpaired exact two-sided Fisher on pooled counts vs read-only E10 full results (E10 full per-task/per-book ruler rows unavailable))
  - `e10b-dropout`: acc 0.6437 vs plain 0.6724, diff -2.87 pp, cluster CI n/a, Holm p 1.0, harm=False, gain=False (unpaired exact two-sided Fisher on pooled counts vs read-only E10 full results (E10 full per-task/per-book ruler rows unavailable))
  - `e10b-posfix`: acc 0.4885 vs plain 0.6724, diff -18.39 pp, cluster CI n/a, Holm p 0.002934, harm=True, gain=False (unpaired exact two-sided Fisher on pooled counts vs read-only E10 full results (E10 full per-task/per-book ruler rows unavailable))
- **recall_near**:
  - `e10b-cond-mem`: acc 0.1609 vs plain 0.1724, diff -1.15 pp, cluster CI n/a, Holm p 1.0, harm=False, gain=False (unpaired exact two-sided Fisher on pooled counts vs read-only E10 full results (E10 full per-task/per-book ruler rows unavailable))
  - `e10b-cond-mem-shuffled`: acc 0.1379 vs plain 0.1724, diff -3.45 pp, cluster CI n/a, Holm p 1.0, harm=False, gain=False (unpaired exact two-sided Fisher on pooled counts vs read-only E10 full results (E10 full per-task/per-book ruler rows unavailable))
  - `e10b-dropout`: acc 0.1379 vs plain 0.1724, diff -3.45 pp, cluster CI n/a, Holm p 1.0, harm=False, gain=False (unpaired exact two-sided Fisher on pooled counts vs read-only E10 full results (E10 full per-task/per-book ruler rows unavailable))
  - `e10b-posfix`: acc 0.0805 vs plain 0.1724, diff -9.20 pp, cluster CI n/a, Holm p 0.434972, harm=False, gain=False (unpaired exact two-sided Fisher on pooled counts vs read-only E10 full results (E10 full per-task/per-book ruler rows unavailable))

## Secondary — `recall_far` span-exact top-1 on the frozen 8k ruler (Holm m=3, floor >= 5%)

| key | diff pp | cluster CI | task CI | McNemar/Fisher p | Holm p | cleared | harm |
|---|---|---|---|---|---|---|---|
| R-A cond-mem vs read-only e10-plain | +0.00 | [-2.155, 2.155] | n/a | Fisher 1.0 | 1.0 | False | False |
| R-B cond-mem vs read-only e10-param-plain | -0.86 | [-3.017, 1.293] | n/a | Fisher 0.865809 | 1.0 | False | False |
| R-C cond-mem vs read-only E8 plain e8-p0-obj001 (point only) | point only a=0.0776 b=0.0819 | n/a | n/a | n/a | n/a | False | n/a |

## Forced-memory stress diagnostic (`e10b-cond-mem@forced_mem`, descriptive)

- forced-mem ruler summaries: cloze_open 0.0057, cloze_mc 0.6782, recall_near 0.1609, recall_far 0.0862, lm_block BPB 1.83807 (standard plain-path BPB 1.56588)
- lm_block BPB forced vs standard: +0.27219 CI [0.262339, 0.282883] -> forced_harm=True
- cloze_open: forced 0.0057 vs standard 0.0057, diff +0.00 pp, CI [0.0, 0.0], Holm p 1.0, harm=False
- cloze_mc: forced 0.6782 vs standard 0.6782, diff +0.00 pp, CI [0.0, 0.0], Holm p 1.0, harm=False
- recall_near: forced 0.1609 vs standard 0.1609, diff +0.00 pp, CI [0.0, 0.0], Holm p 1.0, harm=False
- attn mass on forced memory tokens: 0.026674 (lm_block)
- forced_memory_stress_harms_language: `True` — if the standard conditional eval is clean but forced memory still harms, the interface is safe only when query-gated, not always-on

## Interface diagnostics (descriptive)

- `e10b-cond-mem` memory_test: attn_last_L0 0.802997, attn_last_L1 0.560596, mem_norm 0.457723, mem_pair_cos 0.435931, mem_consec_diff 0.558315
- `e10b-cond-mem` shuffled_eval_test: attn_last_L0 0.80264, attn_last_L1 0.559816, mem_norm 0.457723, mem_pair_cos 0.435931, mem_consec_diff 0.561024
- `e10b-cond-mem` ruler attn mass on memory tokens: cloze_open=None, cloze_mc=None, recall_far=None, recall_near=None, lm_block=None
- `e10b-cond-mem-shuffled` learned_test: attn_last_L0 0.437645, attn_last_L1 0.595155, mem_norm 2.370659, mem_pair_cos 0.505722, mem_consec_diff 0.100587
- `e10b-cond-mem-shuffled` ruler attn mass on memory tokens: cloze_open=None, cloze_mc=None, recall_far=None, recall_near=None, lm_block=None
- `e10b-dropout` memory_test: attn_last_L0 0.683328, attn_last_L1 0.507125, mem_norm 0.458953, mem_pair_cos 0.123208, mem_consec_diff 0.185025
- `e10b-dropout` shuffled_eval_test: attn_last_L0 0.683168, attn_last_L1 0.505937, mem_norm 0.458953, mem_pair_cos 0.123208, mem_consec_diff 0.18615
- `e10b-dropout` ruler attn mass on memory tokens: cloze_open=None, cloze_mc=None, recall_far=0.150161, recall_near=None, lm_block=0.158431
- `e10b-posfix` memory_test: attn_last_L0 0.680128, attn_last_L1 0.558908, mem_norm 0.458579, mem_pair_cos 0.07237, mem_consec_diff 0.179427
- `e10b-posfix` shuffled_eval_test: attn_last_L0 0.679737, attn_last_L1 0.557858, mem_norm 0.458579, mem_pair_cos 0.07237, mem_consec_diff 0.180457
- `e10b-posfix` ruler attn mass on memory tokens: cloze_open=None, cloze_mc=None, recall_far=0.184903, recall_near=None, lm_block=0.19395

## Retention guard

- `e10b-cond-mem`: healthy=True lm_block_bpb_diff_vs_plain=-0.00190 CI n/a harm_families=[]
- `e10b-cond-mem-shuffled`: healthy=True lm_block_bpb_diff_vs_plain=-0.00148 CI n/a harm_families=[]
- `e10b-dropout`: healthy=True lm_block_bpb_diff_vs_plain=-0.00161 CI n/a harm_families=[]
- `e10b-posfix`: healthy=False lm_block_bpb_diff_vs_plain=-0.00316 CI n/a harm_families=['cloze_mc']

## Plug-in diagnostics (within-checkpoint; paired vs the arm's standard eval)

| arm@plug | mode | recall_far | lm_block BPB | lm_block diff vs std (CI) | attn mass (lm_block) |
|---|---|---|---|---|---|
| `e10b-cond-mem@memoff` | plain | 18/232 | 1.56588 | 0.0 [0.0, 0.0] | None |
| `e10b-cond-mem@forced_mem` | mem | 20/232 | 1.83807 | -0.272185 [-0.282883, -0.262339] | 0.026674 |
| `e10b-cond-mem-shuffled@memoff` | plain | 20/232 | 1.56630 | 0.0 [0.0, 0.0] | None |
| `e10b-dropout@memoff` | plain | 15/232 | 1.79982 | -0.233647 [-0.2423, -0.224532] | None |
| `e10b-posfix@memoff` | plain | 19/232 | 1.79032 | -0.225702 [-0.233242, -0.218505] | None |

## Fast gate (pre-registered; E8/E10 gate convention)

- i_all_completed_finite_loss_decreased: `True`
- ii_mechanism_engaged: `False`
- iii_objective_language_sanity: `True`
- iv_audit_ok: `True`
- all_objective_applied: `True`
  - `e10b-cond-mem`: completed=True step=34179 ce_ntp 9.070446968078613 -> 3.9766340255737305 ce_fact 1.526153326034546 -> 0.1307644098997116
  - `e10b-cond-mem-shuffled`: completed=True step=34179 ce_ntp 9.070446968078613 -> 3.958845615386963 ce_fact 1.5348093509674072 -> 1.810513973236084
  - `e10b-dropout`: completed=True step=34179 ce_ntp 9.057947158813477 -> 3.9459409713745117 ce_fact 1.526153326034546 -> 0.01313337218016386
  - `e10b-posfix`: completed=True step=34179 ce_ntp 9.058910369873047 -> 3.9124276638031006 ce_fact 1.526153326034546 -> 0.3697439134120941
- primary standard (plain path) lm_block BPB 1.56588 vs E8 fast plain ref 2.27627 + tol 0.03 and vs E10 fast e10-plain 2.27801 + tol

### Fact-term learnability diagnostic (informational only; not a gate criterion)

- draft criterion: `primary tail-25% train ce_fact mean < first logged ce_fact`
- `e10b-cond-mem`: first 1.5262, mean 0.1408 (sd 0.4179), first25 0.4808, last25 0.0124, last 0.1308, draft criterion met=True
- `e10b-cond-mem-shuffled`: first 1.5348, mean 1.2853 (sd 0.4803), first25 1.3669, last25 1.2343, last 1.8105, draft criterion met=True
- `e10b-dropout`: first 1.5262, mean 0.1255 (sd 0.3751), first25 0.394, last25 0.0323, last 0.0131, draft criterion met=True
- `e10b-posfix`: first 1.5262, mean 0.1476 (sd 0.4023), first25 0.4153, last25 0.0577, last 0.3697, draft criterion met=True


## Reading rules (pre-registered)

primary `e10b-cond-mem` must clear ALL early-fact controls (F-A vs shuffled-conditional arm, F-B vs read-only E10 param-matched plain, F-C vs read-only e10-plain truncated, F-D vs read-only e10-plain external-note; paired exact McNemar + cluster/task CIs where both arms are in-bundle, per-book cluster CI + exact Fisher for read-only refs; Holm m=5; floor >= 30%) AND reach >= 90% pooled test top-1 AND show no language harm on the frozen 8k ruler's standard PLAIN-PATH eval (lm_block BPB non-inferior vs e10-plain and e10-param-plain at +0.02 BPB; no cloze_open/cloze_mc/recall_near harm vs e10-plain) with a healthy retention guard AND @memoff plug BPB <= e10-plain + 0.02 -> SELECTIVE_MEMTOKEN_LANGUAGE_CANDIDATE (single-seed PILOT_POSITIVE_PENDING_REPLICATION; candidate for controlled replication / 16k decision later; do NOT start 6L here). If the primary passes early-fact but standard language harm persists -> SELECTIVE_MEMTOKEN_STILL_HARMS_LANGUAGE. If early-fact fails/collapses or the attention mass on memory tokens is ~0 (< 0.02) -> SELECTIVE_MEMTOKEN_FACT_FAILED. If the standard conditional eval is clean but the forced-memory stress diagnostic still harms -> report that the interface is safe only when query-gated, not always-on. Also report whether e10b-dropout or e10b-posfix separately removes harm.

## Efficiency accounting (analytic; see `efficiency_spec`)

- added params: bank 227,840 + dedicated mem_pos 3,072 = 230,912 (E10b total 7,017,728; read-only E10 param-plain total 7,014,144 = 0.99949x of E10b)
- plain FLOPs/token (T=256): 13,764,096; added memory-interface FLOPs per nominal token: cond arms 448.5, always-on arms 1,288.6 (0.003% / 0.009% of base)

