# E10c — independent-seed replication (seed 20261225, E10b parent seed 20261224) of the E10b selective, position-safe attention-read memory-token interface on 2L/8k language — full budget results (card `t_1609c630`)

Evidence label: **INDEPENDENT-SEED REPLICATION at the pre-registered seed 20261225 (E10b parent used seed 20261224) of the E10b SELECTIVE_MEMTOKEN_LANGUAGE_CANDIDATE pilot: same 4 arms / architecture / objective / data order rules / ~140M-token budget (34,179 steps x 4,096 = 139,997,184 tokens; 19.9 tok/param) / frozen endpoints; pre-registered replication rule; honest negative accepted; no 6L/8k port.**

- budget: 34179 steps × 4,096 tokens = 139,997,184 tokens/arm; warmup 500; seed 20261225 (E10b parent seed 20261224; DATA_SEED 20261224)
- objective: `CE_ntp(8 frozen windows x 256 targets = 2,048 NTP targets) + 0.01 * CE_fact(2 frozen early-fact tasks per step, 4-way candidate CE). e10b-cond-mem / e10b-cond-mem-shuffled: CE_ntp is a PLAIN forward (no memory tokens) and ONLY CE_fact uses the memory path (A -> K=8 memory tokens at dedicated positions -> Q); e10b-dropout / e10b-posfix: CE_ntp also uses the memory path (each NTP window preceded by K=8 memory tokens written from the up-to-768 preceding stream tokens); dropout nulls p=0.5 of the 8 NTP windows per step (K zero vectors) deterministically`
- reading: **`SELECTIVE_MEMTOKEN_LANGUAGE_CANDIDATE_REPLICATED`** (mechanical full-budget replication rule applied to this budget; NOT evidential at fast — see `reading_scope`) · replicated: `True` · fast gate passed: `False` (TASK_NOT_LEARNED_AT_FAST_OR_GATE_FAILED)
- protocol: `plastic_8k_2l_e10c_protocol.md` · replication of `E10b SELECTIVE_MEMTOKEN_LANGUAGE_CANDIDATE (seed 20261224, card t_93285871, commit 4d55f31)` · reading detail: primary test top-1 0.995, F-A..F-D cleared True, language_harm False, retention healthy True, @memoff parity True, dropout_removes_harm False, posfix_removes_harm False, forced_memory_stress_harms True

## Arms

| arm | role | kind | NTP mem | params | added | FLOPs/tok | recall_far | lm_block BPB | val NLL | earlyfact test top1 | train s | peak VRAM MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `e10b-cond-mem` | PRIMARY selective conditional on-demand memory (dedicated memory positions; NTP + standard ruler eval run the plain path) | cond | False | 7,017,728 | 230,912 | 13,764,544 | 0.0733 (17/232) | 1.56651 | 3.9041 | 0.995 | 1964.96 | 1104.1 |
| `e10b-cond-mem-shuffled` | CONTROL (shuffled-memory, conditional): same bank/params/compute, memory on the query path written from a different example | cond | False | 7,017,728 | 230,912 | 13,764,544 | 0.0905 (21/232) | 1.57132 | 3.9164 | 0.3283 | 2032.04 | 1104.1 |
| `e10b-dropout` | CONTROL (memory dropout): always-on memory on every NTP window + dedicated memory positions, 50% of NTP windows get null (zero) memory | memtoken | True | 7,017,728 | 230,912 | 13,765,385 | 0.0733 (17/232) | 1.58370 | 4.6318 | 0.9867 | 2631.54 | 1103.1 |
| `e10b-posfix` | CONTROL (posfix): E10 always-on memory on NTP and ruler chunks with dedicated memory positions only (no dropout, no routing) | memtoken | True | 7,017,728 | 230,912 | 13,765,385 | 0.0733 (17/232) | 1.57603 | 4.8871 | 0.9867 | 2588.16 | 1103.1 |

Read-only E10 references (never modified): `e10-plain` lm_block BPB 1.56778, `e10-param-plain` 1.56431 (source `plastic_8k_2l_e10_results_full.json`); E8 plain `e8-p0-obj001` lm_block BPB 1.56955, recall_far 0.0819.

## Replication vs read-only E10b parent (seed 20261224) — descriptive, NOT a verdict input

- parent: card `t_93285871`, seed 20261224, reading `SELECTIVE_MEMTOKEN_LANGUAGE_CANDIDATE`, source `plastic_8k_2l_e10b_results_full.json` (sha `5fb9ce347686aac1a3480dbfe002ed62534ba00688d7c78abd9e182ae732dbcc`)
- primary early-fact test top-1: E10c 0.9950 (597/600) vs E10b 0.9983 (599/600), diff -0.33 pp, cluster CI [-1.036, 0.332], Fisher p 0.624374

| arm | lm_block BPB E10c / E10b | cloze_mc E10c / E10b | recall_near E10c / E10b | recall_far E10c / E10b | early-fact test top1 E10c / E10b |
|---|---|---|---|---|---|
| `e10b-cond-mem` | 1.56651 / 1.56588 | 0.6897 / 0.6782 | 0.1724 / 0.1609 | 0.0733 / 0.0776 | 0.995 / 0.9983 |
| `e10b-cond-mem-shuffled` | 1.57132 / 1.56630 | 0.6782 / 0.6264 | 0.1494 / 0.1379 | 0.0905 / 0.0862 | 0.3283 / 0.3283 |
| `e10b-dropout` | 1.58370 / 1.56617 | 0.6149 / 0.6437 | 0.0920 / 0.1379 | 0.0733 / 0.0733 | 0.9867 / 0.9883 |
| `e10b-posfix` | 1.57603 / 1.56462 | 0.4770 / 0.4885 | 0.0920 / 0.0805 | 0.0733 / 0.0733 | 0.9867 / 0.9883 |

DESCRIPTIVE replication-consistency side-by-side vs the read-only E10b seed-20261224 parent; NOT a verdict input — the E10c reading applies the SAME pre-registered conditions to the seed-20261225 arms against the read-only E10 refs.

## Frozen 8k dev ruler families (frozen v1 sha `013f9f75d411f01f`, 696 tasks; cond arms on their STANDARD PLAIN path, always-on arms on their memory path)

| arm | mode | cloze_open | cloze_mc | recall_far | recall_near | lm_block BPB | lm_block top1 | attn mass (lm_block) |
|---|---|---|---|---|---|---|---|---|
| `e10b-cond-mem` | plain | 0.0115 | 0.6897 | 0.0733 | 0.1724 | 1.56651 | 0.2870 | None |
| `e10b-cond-mem-shuffled` | plain | 0.0172 | 0.6782 | 0.0905 | 0.1494 | 1.57132 | 0.2854 | None |
| `e10b-dropout` | mem | 0.0057 | 0.6149 | 0.0733 | 0.0920 | 1.58370 | 0.2800 | 0.156863 |
| `e10b-posfix` | mem | 0.0000 | 0.4770 | 0.0733 | 0.0920 | 1.57603 | 0.2835 | 0.167685 |

## Primary family — frozen early-fact test suite pooled top-1 (600 tasks; Holm m=5, floor >= 30%, primary reading requires >= 90%)

| key | diff pp | cluster CI | task CI | McNemar/Fisher p | Holm p | cleared | direction | a acc | b acc | method |
|---|---|---|---|---|---|---|---|---|---|---|
| F-A cond-mem vs shuffled-memory conditional arm (memory-content control) | +66.67 | [62.875, 70.458] | [62.833, 70.333] | McNemar 0.0 | 0.0 | True | gain | 0.9950 | 0.3283 | paired (exact two-sided McNemar + task & book-cluster bootstrap 95% CIs) |
| F-B cond-mem vs read-only E10 param-matched plain e10-param-plain (parameter/optimization control) | +63.67 | [60.127, 67.301] | n/a | Fisher 0.0 | 0.0 | True | gain | 0.9950 | 0.3583 | per-book cluster bootstrap on the pooled top-1 diff (n_boot=4000, seed=1234; E10 results-JSON per_book counts) + exact two-sided Fisher on pooled counts; E10 ref per-task rows unavailable at full |
| F-C cond-mem vs read-only E10 plain 2L/8k baseline e10-plain (truncated LM) | +64.17 | [60.504, 67.792] | n/a | Fisher 0.0 | 0.0 | True | gain | 0.9950 | 0.3533 | per-book cluster bootstrap on the pooled top-1 diff (n_boot=4000, seed=1234; E10 results-JSON per_book counts) + exact two-sided Fisher on pooled counts; E10 ref per-task rows unavailable at full |
| F-D cond-mem vs read-only E10 external-note prompt baseline e10-plain[note] | +52.00 | [47.931, 56.074] | n/a | Fisher 0.0 | 0.0 | True | gain | 0.9950 | 0.4750 | per-book cluster bootstrap on the pooled top-1 diff (n_boot=4000, seed=1234; E10 results-JSON per_book counts) + exact two-sided Fisher on pooled counts; E10 ref per-task rows unavailable at full |
| F-E cond-mem learned vs own memory-off plug (same-backbone memory readout effect) | +70.83 | [67.128, 74.446] | [67.167, 74.5] | McNemar 0.0 | 0.0 | True | gain | 0.9950 | 0.2867 | paired (exact two-sided McNemar + task & book-cluster bootstrap 95% CIs) |

### Early-fact per-split secondary (synthetic 400 / natural 200, Holm m=5 each)

**synthetic**

| key | diff pp | cluster CI | task CI | McNemar/Fisher p | Holm p | cleared | a acc | b acc |
|---|---|---|---|---|---|---|---|---|
| F-A cond-mem vs shuffled-memory conditional arm (memory-content control) | +77.75 | [73.544, 81.75] | [73.5, 81.75] | McNemar 0.0 | 0.0 | True | 0.9975 | 0.2200 |
| F-B cond-mem vs read-only E10 param-matched plain e10-param-plain (parameter/optimization control) | +74.00 | [69.643, 78.272] | n/a | Fisher 0.0 | 0.0 | True | 0.9975 | 0.2575 |
| F-C cond-mem vs read-only E10 plain 2L/8k baseline e10-plain (truncated LM) | +72.75 | [68.338, 77.121] | n/a | Fisher 0.0 | 0.0 | True | 0.9975 | 0.2700 |
| F-D cond-mem vs read-only E10 external-note prompt baseline e10-plain[note] | +58.75 | [54.06, 63.614] | n/a | Fisher 0.0 | 0.0 | True | 0.9975 | 0.4100 |
| F-E cond-mem learned vs own memory-off plug (same-backbone memory readout effect) | +76.75 | [72.362, 81.188] | [72.5, 80.75] | McNemar 0.0 | 0.0 | True | 0.9975 | 0.2300 |

**natural**

| key | diff pp | cluster CI | task CI | McNemar/Fisher p | Holm p | cleared | a acc | b acc |
|---|---|---|---|---|---|---|---|---|
| F-A cond-mem vs shuffled-memory conditional arm (memory-content control) | +44.50 | [37.755, 51.295] | [37.5, 51.5] | McNemar 0.0 | 0.0 | True | 0.9900 | 0.5450 |
| F-B cond-mem vs read-only E10 param-matched plain e10-param-plain (parameter/optimization control) | +43.00 | [36.598, 49.223] | n/a | Fisher 0.0 | 0.0 | True | 0.9900 | 0.5600 |
| F-C cond-mem vs read-only E10 plain 2L/8k baseline e10-plain (truncated LM) | +47.00 | [40.415, 53.572] | n/a | Fisher 0.0 | 0.0 | True | 0.9900 | 0.5200 |
| F-D cond-mem vs read-only E10 external-note prompt baseline e10-plain[note] | +38.50 | [31.884, 45.098] | n/a | Fisher 0.0 | 0.0 | True | 0.9900 | 0.6050 |
| F-E cond-mem learned vs own memory-off plug (same-backbone memory readout effect) | +59.00 | [51.785, 66.0] | [52.0, 65.5] | McNemar 0.0 | 0.0 | True | 0.9900 | 0.4000 |

### Early-fact val-suite diagnostic (descriptive; not a verdict input)

| key | a acc | b acc | diff pp | Holm p |
|---|---|---|---|---|
| F-A cond-mem vs shuffled-memory conditional arm (memory-content control) | 0.9867 | 0.4200 | +56.67 | 0.0 |
| F-B cond-mem vs read-only E10 param-matched plain e10-param-plain (parameter/optimization control) | 0.9867 | 0.3400 | +64.67 | 0.0 |
| F-C cond-mem vs read-only E10 plain 2L/8k baseline e10-plain (truncated LM) | 0.9867 | 0.3367 | +65.00 | 0.0 |
| F-D cond-mem vs read-only E10 external-note prompt baseline e10-plain[note] | 0.9867 | 0.5533 | +43.33 | 0.0 |
| F-E cond-mem learned vs own memory-off plug (same-backbone memory readout effect) | 0.9867 | 0.3233 | +66.33 | 0.0 |

## Language-health family — `lm_block` BPB vs read-only E10 refs (NI margin +0.02 BPB; Holm m=4)

| key | BPB(a) | BPB(b) | diff | block-bootstrap 95% CI | NI cleared | harm | paired rows | method |
|---|---|---|---|---|---|---|---|---|
| L-A cond-mem (standard plain path) vs read-only e10-plain | 1.56651 | 1.56778 | -0.00127 | n/a | True | False | False | point diff (E10 full per-book rows unavailable; E10 protocol point-only convention) |
| L-B cond-mem (standard plain path) vs read-only e10-param-plain | 1.56651 | 1.56431 | +0.00220 | n/a | True | False | False | point diff (E10 full per-book rows unavailable; E10 protocol point-only convention) |
| L-C dropout (always-on memory) vs read-only e10-plain | 1.58370 | 1.56778 | +0.01592 | n/a | True | False | False | point diff (E10 full per-book rows unavailable; E10 protocol point-only convention) |
| L-D posfix (always-on memory, dedicated positions) vs read-only e10-plain | 1.57603 | 1.56778 | +0.00825 | n/a | True | False | False | point diff (E10 full per-book rows unavailable; E10 protocol point-only convention) |

### Paired in-bundle `lm_block` BPB contrasts (29-book paired block bootstrap)

| key | diff BPB | block CI | task CI | n blocks |
|---|---|---|---|---|
| W-A cond-mem vs dropout (paired in-bundle arm contrast) | -0.01719 | [-0.022556, -0.012239] | [-0.022714, -0.012179] | 29 |
| W-B cond-mem vs posfix (paired in-bundle arm contrast) | -0.00952 | [-0.01292, -0.00615] | [-0.01301, -0.006278] | 29 |
| W-C cond-mem vs cond-mem-shuffled (paired in-bundle arm contrast) | -0.00482 | [-0.006688, -0.00311] | [-0.006832, -0.003021] | 29 |

### Per-arm `lm_block` BPB vs read-only e10-plain (retention)

| arm | BPB | diff vs e10-plain | CI | NI cleared | harm | paired rows |
|---|---|---|---|---|---|---|
| `e10b-cond-mem` | 1.56651 | -0.00127 | n/a | True | False | False |
| `e10b-cond-mem-shuffled` | 1.57132 | +0.00354 | n/a | True | False | False |
| `e10b-dropout` | 1.58370 | +0.01592 | n/a | True | False | False |
| `e10b-posfix` | 1.57603 | +0.00825 | n/a | True | False | False |

## No-harm families vs read-only e10-plain (Holm m=4: the 4 new arms)

- **cloze_open**:
  - `e10b-cond-mem`: acc 0.0115 vs plain 0.0172, diff -0.57 pp, cluster CI n/a, Holm p 1.0, harm=False, gain=False (unpaired exact two-sided Fisher on pooled counts vs read-only E10 full results (E10 full per-task/per-book ruler rows unavailable))
  - `e10b-cond-mem-shuffled`: acc 0.0172 vs plain 0.0172, diff +0.00 pp, cluster CI n/a, Holm p 1.0, harm=False, gain=False (unpaired exact two-sided Fisher on pooled counts vs read-only E10 full results (E10 full per-task/per-book ruler rows unavailable))
  - `e10b-dropout`: acc 0.0057 vs plain 0.0172, diff -1.15 pp, cluster CI n/a, Holm p 1.0, harm=False, gain=False (unpaired exact two-sided Fisher on pooled counts vs read-only E10 full results (E10 full per-task/per-book ruler rows unavailable))
  - `e10b-posfix`: acc 0.0000 vs plain 0.0172, diff -1.72 pp, cluster CI n/a, Holm p 0.991354, harm=False, gain=False (unpaired exact two-sided Fisher on pooled counts vs read-only E10 full results (E10 full per-task/per-book ruler rows unavailable))
- **cloze_mc**:
  - `e10b-cond-mem`: acc 0.6897 vs plain 0.6724, diff +1.72 pp, cluster CI n/a, Holm p 1.0, harm=False, gain=False (unpaired exact two-sided Fisher on pooled counts vs read-only E10 full results (E10 full per-task/per-book ruler rows unavailable))
  - `e10b-cond-mem-shuffled`: acc 0.6782 vs plain 0.6724, diff +0.57 pp, cluster CI n/a, Holm p 1.0, harm=False, gain=False (unpaired exact two-sided Fisher on pooled counts vs read-only E10 full results (E10 full per-task/per-book ruler rows unavailable))
  - `e10b-dropout`: acc 0.6149 vs plain 0.6724, diff -5.75 pp, cluster CI n/a, Holm p 0.941246, harm=False, gain=False (unpaired exact two-sided Fisher on pooled counts vs read-only E10 full results (E10 full per-task/per-book ruler rows unavailable))
  - `e10b-posfix`: acc 0.4770 vs plain 0.6724, diff -19.54 pp, cluster CI n/a, Holm p 0.001326, harm=True, gain=False (unpaired exact two-sided Fisher on pooled counts vs read-only E10 full results (E10 full per-task/per-book ruler rows unavailable))
- **recall_near**:
  - `e10b-cond-mem`: acc 0.1724 vs plain 0.1724, diff +0.00 pp, cluster CI n/a, Holm p 1.0, harm=False, gain=False (unpaired exact two-sided Fisher on pooled counts vs read-only E10 full results (E10 full per-task/per-book ruler rows unavailable))
  - `e10b-cond-mem-shuffled`: acc 0.1494 vs plain 0.1724, diff -2.30 pp, cluster CI n/a, Holm p 1.0, harm=False, gain=False (unpaired exact two-sided Fisher on pooled counts vs read-only E10 full results (E10 full per-task/per-book ruler rows unavailable))
  - `e10b-dropout`: acc 0.0920 vs plain 0.1724, diff -8.05 pp, cluster CI n/a, Holm p 0.713523, harm=False, gain=False (unpaired exact two-sided Fisher on pooled counts vs read-only E10 full results (E10 full per-task/per-book ruler rows unavailable))
  - `e10b-posfix`: acc 0.0920 vs plain 0.1724, diff -8.05 pp, cluster CI n/a, Holm p 0.713523, harm=False, gain=False (unpaired exact two-sided Fisher on pooled counts vs read-only E10 full results (E10 full per-task/per-book ruler rows unavailable))

## Secondary — `recall_far` span-exact top-1 on the frozen 8k ruler (Holm m=3, floor >= 5%)

| key | diff pp | cluster CI | task CI | McNemar/Fisher p | Holm p | cleared | harm |
|---|---|---|---|---|---|---|---|
| R-A cond-mem vs read-only e10-plain | -0.43 | [-2.586, 1.724] | n/a | Fisher 1.0 | 1.0 | False | False |
| R-B cond-mem vs read-only e10-param-plain | -1.29 | [-3.448, 0.862] | n/a | Fisher 0.732244 | 1.0 | False | False |
| R-C cond-mem vs read-only E8 plain e8-p0-obj001 (point only) | point only a=0.0733 b=0.0819 | n/a | n/a | n/a | n/a | False | n/a |

## Forced-memory stress diagnostic (`e10b-cond-mem@forced_mem`, descriptive)

- forced-mem ruler summaries: cloze_open 0.0115, cloze_mc 0.6897, recall_near 0.1724, recall_far 0.0819, lm_block BPB 1.82927 (standard plain-path BPB 1.56651)
- lm_block BPB forced vs standard: +0.26277 CI [0.252247, 0.272321] -> forced_harm=True
- cloze_open: forced 0.0115 vs standard 0.0115, diff +0.00 pp, CI [0.0, 0.0], Holm p 1.0, harm=False
- cloze_mc: forced 0.6897 vs standard 0.6897, diff +0.00 pp, CI [0.0, 0.0], Holm p 1.0, harm=False
- recall_near: forced 0.1724 vs standard 0.1724, diff +0.00 pp, CI [0.0, 0.0], Holm p 1.0, harm=False
- attn mass on forced memory tokens: 0.022165 (lm_block)
- forced_memory_stress_harms_language: `True` — if the standard conditional eval is clean but forced memory still harms, the interface is safe only when query-gated, not always-on

## Interface diagnostics (descriptive)

- `e10b-cond-mem` memory_test: attn_last_L0 0.744255, attn_last_L1 0.535585, mem_norm 0.449605, mem_pair_cos 0.486436, mem_consec_diff 0.547224
- `e10b-cond-mem` shuffled_eval_test: attn_last_L0 0.743835, attn_last_L1 0.534705, mem_norm 0.449605, mem_pair_cos 0.486436, mem_consec_diff 0.550259
- `e10b-cond-mem` ruler attn mass on memory tokens: cloze_open=None, cloze_mc=None, recall_far=None, recall_near=None, lm_block=None
- `e10b-cond-mem-shuffled` learned_test: attn_last_L0 0.435397, attn_last_L1 0.761238, mem_norm 3.730833, mem_pair_cos 0.437743, mem_consec_diff 0.129937
- `e10b-cond-mem-shuffled` ruler attn mass on memory tokens: cloze_open=None, cloze_mc=None, recall_far=None, recall_near=None, lm_block=None
- `e10b-dropout` memory_test: attn_last_L0 0.693472, attn_last_L1 0.520102, mem_norm 0.444978, mem_pair_cos 0.18639, mem_consec_diff 0.185046
- `e10b-dropout` shuffled_eval_test: attn_last_L0 0.693388, attn_last_L1 0.520411, mem_norm 0.444978, mem_pair_cos 0.18639, mem_consec_diff 0.186195
- `e10b-dropout` ruler attn mass on memory tokens: cloze_open=None, cloze_mc=None, recall_far=0.151444, recall_near=None, lm_block=0.156863
- `e10b-posfix` memory_test: attn_last_L0 0.658916, attn_last_L1 0.573716, mem_norm 0.44937, mem_pair_cos 0.085064, mem_consec_diff 0.169267
- `e10b-posfix` shuffled_eval_test: attn_last_L0 0.658854, attn_last_L1 0.571916, mem_norm 0.44937, mem_pair_cos 0.085064, mem_consec_diff 0.170166
- `e10b-posfix` ruler attn mass on memory tokens: cloze_open=None, cloze_mc=None, recall_far=0.160837, recall_near=None, lm_block=0.167685

## Retention guard

- `e10b-cond-mem`: healthy=True lm_block_bpb_diff_vs_plain=-0.00127 CI n/a harm_families=[]
- `e10b-cond-mem-shuffled`: healthy=True lm_block_bpb_diff_vs_plain=+0.00354 CI n/a harm_families=[]
- `e10b-dropout`: healthy=True lm_block_bpb_diff_vs_plain=+0.01592 CI n/a harm_families=[]
- `e10b-posfix`: healthy=False lm_block_bpb_diff_vs_plain=+0.00825 CI n/a harm_families=['cloze_mc']

## Plug-in diagnostics (within-checkpoint; paired vs the arm's standard eval)

| arm@plug | mode | recall_far | lm_block BPB | lm_block diff vs std (CI) | attn mass (lm_block) |
|---|---|---|---|---|---|
| `e10b-cond-mem@memoff` | plain | 17/232 | 1.56651 | 0.0 [0.0, 0.0] | None |
| `e10b-cond-mem@forced_mem` | mem | 19/232 | 1.82927 | -0.262766 [-0.272321, -0.252247] | 0.022165 |
| `e10b-cond-mem-shuffled@memoff` | plain | 21/232 | 1.57132 | 0.0 [0.0, 0.0] | None |
| `e10b-dropout@memoff` | plain | 14/232 | 1.83336 | -0.24966 [-0.261864, -0.237203] | None |
| `e10b-posfix@memoff` | plain | 15/232 | 1.93417 | -0.358142 [-0.371765, -0.342816] | None |

## Fast gate (pre-registered; E8/E10 gate convention)

- i_all_completed_finite_loss_decreased: `True`
- ii_mechanism_engaged: `False`
- iii_objective_language_sanity: `True`
- iv_audit_ok: `True`
- all_objective_applied: `True`
  - `e10b-cond-mem`: completed=True step=34179 ce_ntp 9.061355590820312 -> 3.9822378158569336 ce_fact 1.5454866886138916 -> 0.0027491578366607428
  - `e10b-cond-mem-shuffled`: completed=True step=34179 ce_ntp 9.061355590820312 -> 3.977362632751465 ce_fact 1.502549648284912 -> 1.7985310554504395
  - `e10b-dropout`: completed=True step=34179 ce_ntp 9.06041145324707 -> 3.995771646499634 ce_fact 1.5454866886138916 -> 1.0090222358703613
  - `e10b-posfix`: completed=True step=34179 ce_ntp 9.060394287109375 -> 3.9533443450927734 ce_fact 1.5454866886138916 -> 0.883891224861145
- primary standard (plain path) lm_block BPB 1.56651 vs E8 fast plain ref 2.27627 + tol 0.03 and vs E10 fast e10-plain 2.27801 + tol

### Fact-term learnability diagnostic (informational only; not a gate criterion)

- draft criterion: `primary tail-25% train ce_fact mean < first logged ce_fact`
- `e10b-cond-mem`: first 1.5455, mean 0.133 (sd 0.3972), first25 0.4464, last25 0.0182, last 0.0027, draft criterion met=True
- `e10b-cond-mem-shuffled`: first 1.5025, mean 1.2796 (sd 0.473), first25 1.3543, last25 1.2315, last 1.7985, draft criterion met=True
- `e10b-dropout`: first 1.5455, mean 0.1214 (sd 0.3655), first25 0.3763, last25 0.037, last 1.009, draft criterion met=True
- `e10b-posfix`: first 1.5455, mean 0.1417 (sd 0.3813), first25 0.4029, last25 0.0542, last 0.8839, draft criterion met=True


## Reading rules (pre-registered)

E10c independent-seed replication (seed 20261225) of the E10b candidate: primary `e10b-cond-mem` must clear ALL early-fact controls (F-A vs shuffled-conditional arm, F-B vs read-only E10 param-matched plain, F-C vs read-only e10-plain truncated, F-D vs read-only e10-plain external-note; paired exact McNemar + cluster/task CIs where both arms are in-bundle, per-book cluster CI + exact Fisher for read-only refs; Holm m=5; floor >= 30%) AND reach >= 90% pooled test top-1 AND show no language harm on the frozen 8k ruler's standard PLAIN-PATH eval (lm_block BPB non-inferior vs e10-plain and e10-param-plain at +0.02 BPB; no cloze_open/cloze_mc/recall_near harm vs e10-plain) with a healthy retention guard AND @memoff plug BPB <= e10-plain + 0.02 -> SELECTIVE_MEMTOKEN_LANGUAGE_CANDIDATE_REPLICATED. If early-fact fails/collapses or the attention mass on memory tokens is ~0 (< 0.02) -> SELECTIVE_MEMTOKEN_REPLICATION_FAILED_FACT. If early-fact passes but standard language harm / unhealthy retention / @memoff parity failure occurs -> SELECTIVE_MEMTOKEN_REPLICATION_FAILED_LANGUAGE_HARM. If early-fact passes, no harm, but a required NI condition is not met -> SELECTIVE_MEMTOKEN_REPLICATION_FAILED_UNCLEARED. suffix _AUDIT_NOT_OK if the audit fails. Forced-memory stress is reported honestly (if standard clean but forced harms -> safe only when query-gated, not always-on); the descriptive E10b side-by-side is not a verdict input; no rescue/arm tweaks; no 6L work.

## Efficiency accounting (analytic; see `efficiency_spec`)

- added params: bank 227,840 + dedicated mem_pos 3,072 = 230,912 (E10b total 7,017,728; read-only E10 param-plain total 7,014,144 = 0.99949x of E10b)
- plain FLOPs/token (T=256): 13,764,096; added memory-interface FLOPs per nominal token: cond arms 448.5, always-on arms 1,288.6 (0.003% / 0.009% of base)

