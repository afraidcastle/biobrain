# E10c — independent-seed replication (seed 20261225, E10b parent seed 20261224) of the E10b selective, position-safe attention-read memory-token interface on 2L/8k language — fast budget results (card `t_1609c630`)

Evidence label: **FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE — 300 steps x 4,096 = 1,228,800 tokens (0.17-0.18 tok/param, far below Chinchilla); pre-registered fast gate only; NOT semantic evidence about the selective position-safe memory-token interface.**

- budget: 300 steps × 4,096 tokens = 1,228,800 tokens/arm; warmup 30; seed 20261225 (E10b parent seed 20261224; DATA_SEED 20261224)
- objective: `CE_ntp(8 frozen windows x 256 targets = 2,048 NTP targets) + 0.01 * CE_fact(2 frozen early-fact tasks per step, 4-way candidate CE). e10b-cond-mem / e10b-cond-mem-shuffled: CE_ntp is a PLAIN forward (no memory tokens) and ONLY CE_fact uses the memory path (A -> K=8 memory tokens at dedicated positions -> Q); e10b-dropout / e10b-posfix: CE_ntp also uses the memory path (each NTP window preceded by K=8 memory tokens written from the up-to-768 preceding stream tokens); dropout nulls p=0.5 of the 8 NTP windows per step (K zero vectors) deterministically`
- reading: **`SELECTIVE_MEMTOKEN_REPLICATION_FAILED_FACT`** (mechanical full-budget replication rule applied to this budget; NOT evidential at fast — see `reading_scope`) · replicated: `False` · fast gate passed: `True` (FAST_GATE_PASSED_RUN_FULL_ON_RENTAL)
- protocol: `plastic_8k_2l_e10c_protocol.md` · replication of `E10b SELECTIVE_MEMTOKEN_LANGUAGE_CANDIDATE (seed 20261224, card t_93285871, commit 4d55f31)` · reading detail: primary test top-1 0.3233, F-A..F-D cleared False, language_harm False, retention healthy True, @memoff parity True, dropout_removes_harm True, posfix_removes_harm True, forced_memory_stress_harms False

## Arms

| arm | role | kind | NTP mem | params | added | FLOPs/tok | recall_far | lm_block BPB | val NLL | earlyfact test top1 | train s | peak VRAM MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `e10b-cond-mem` | PRIMARY selective conditional on-demand memory (dedicated memory positions; NTP + standard ruler eval run the plain path) | cond | False | 7,017,728 | 230,912 | 13,764,544 | 0.0345 (8/232) | 2.27681 | 5.7901 | 0.3233 | 19.56 | 390.4 |
| `e10b-cond-mem-shuffled` | CONTROL (shuffled-memory, conditional): same bank/params/compute, memory on the query path written from a different example | cond | False | 7,017,728 | 230,912 | 13,764,544 | 0.0345 (8/232) | 2.27664 | 5.7896 | 0.3217 | 20.52 | 390.4 |
| `e10b-dropout` | CONTROL (memory dropout): always-on memory on every NTP window + dedicated memory positions, 50% of NTP windows get null (zero) memory | memtoken | True | 7,017,728 | 230,912 | 13,765,385 | 0.0345 (8/232) | 2.27307 | 5.7970 | 0.3233 | 22.22 | 447.4 |
| `e10b-posfix` | CONTROL (posfix): E10 always-on memory on NTP and ruler chunks with dedicated memory positions only (no dropout, no routing) | memtoken | True | 7,017,728 | 230,912 | 13,765,385 | 0.0345 (8/232) | 2.27212 | 5.7969 | 0.3367 | 23.51 | 447.4 |

Read-only E10 references (never modified): `e10-plain` lm_block BPB 2.27801, `e10-param-plain` 2.27735 (source `runs/plastic_8k_2l_e10/fast/evals/eval_e10-plain.json`); E8 plain `e8-p0-obj001` lm_block BPB 1.56955, recall_far 0.0819.

## Replication vs read-only E10b parent (seed 20261224) — descriptive, NOT a verdict input

- parent: card `t_93285871`, seed 20261224, reading `SELECTIVE_MEMTOKEN_FACT_FAILED`, source `plastic_8k_2l_e10b_results_fast.json` (sha `886cdf9a366636a6e66deddd1faf0f31052c5003657f40d96ca941beefbb81ec`)
- primary early-fact test top-1: E10c 0.3233 (194/600) vs E10b 0.3233 (194/600), diff +0.00 pp, cluster CI [-1.887, 1.815], Fisher p 1.0

| arm | lm_block BPB E10c / E10b | cloze_mc E10c / E10b | recall_near E10c / E10b | recall_far E10c / E10b | early-fact test top1 E10c / E10b |
|---|---|---|---|---|---|
| `e10b-cond-mem` | 2.27681 / 2.27814 | 0.3276 / 0.3103 | 0.0460 / 0.0345 | 0.0345 / 0.0345 | 0.3233 / 0.3233 |
| `e10b-cond-mem-shuffled` | 2.27664 / 2.27811 | 0.3333 / 0.3103 | 0.0460 / 0.0345 | 0.0345 / 0.0345 | 0.3217 / 0.3233 |
| `e10b-dropout` | 2.27307 / 2.27468 | 0.3276 / 0.3103 | 0.0460 / 0.0345 | 0.0345 / 0.0345 | 0.3233 / 0.335 |
| `e10b-posfix` | 2.27212 / 2.27532 | 0.3276 / 0.3046 | 0.0460 / 0.0345 | 0.0345 / 0.0345 | 0.3367 / 0.3417 |

DESCRIPTIVE replication-consistency side-by-side vs the read-only E10b seed-20261224 parent; NOT a verdict input — the E10c reading applies the SAME pre-registered conditions to the seed-20261225 arms against the read-only E10 refs.

## Frozen 8k dev ruler families (frozen v1 sha `013f9f75d411f01f`, 696 tasks; cond arms on their STANDARD PLAIN path, always-on arms on their memory path)

| arm | mode | cloze_open | cloze_mc | recall_far | recall_near | lm_block BPB | lm_block top1 | attn mass (lm_block) |
|---|---|---|---|---|---|---|---|---|
| `e10b-cond-mem` | plain | 0.0000 | 0.3276 | 0.0345 | 0.0460 | 2.27681 | 0.1265 | None |
| `e10b-cond-mem-shuffled` | plain | 0.0000 | 0.3333 | 0.0345 | 0.0460 | 2.27664 | 0.1265 | None |
| `e10b-dropout` | mem | 0.0000 | 0.3276 | 0.0345 | 0.0460 | 2.27307 | 0.1270 | 0.025697 |
| `e10b-posfix` | mem | 0.0000 | 0.3276 | 0.0345 | 0.0460 | 2.27212 | 0.1272 | 0.028687 |

## Primary family — frozen early-fact test suite pooled top-1 (600 tasks; Holm m=5, floor >= 30%, primary reading requires >= 90%)

| key | diff pp | cluster CI | task CI | McNemar/Fisher p | Holm p | cleared | direction | a acc | b acc | method |
|---|---|---|---|---|---|---|---|---|---|---|
| F-A cond-mem vs shuffled-memory conditional arm (memory-content control) | +0.17 | [-0.527, 0.979] | [-0.5, 0.833] | McNemar 1.0 | 1.0 | False | gain | 0.3233 | 0.3217 | paired (exact two-sided McNemar + task & book-cluster bootstrap 95% CIs) |
| F-B cond-mem vs read-only E10 param-matched plain e10-param-plain (parameter/optimization control) | -2.00 | [-5.536, 1.518] | [-5.333, 1.167] | McNemar 0.261469 | 0.784407 | False | loss | 0.3233 | 0.3433 | paired (exact two-sided McNemar + task & book-cluster bootstrap 95% CIs; E10 fast per-task reference rows available) |
| F-C cond-mem vs read-only E10 plain 2L/8k baseline e10-plain (truncated LM) | -3.17 | [-6.544, 0.171] | [-6.5, 0.0] | McNemar 0.067052 | 0.33526 | False | loss | 0.3233 | 0.3550 | paired (exact two-sided McNemar + task & book-cluster bootstrap 95% CIs; E10 fast per-task reference rows available) |
| F-D cond-mem vs read-only E10 external-note prompt baseline e10-plain[note] | -2.50 | [-5.397, 0.498] | [-5.5, 0.333] | McNemar 0.110016 | 0.440064 | False | loss | 0.3233 | 0.3483 | paired (exact two-sided McNemar + task & book-cluster bootstrap 95% CIs; E10 fast per-task reference rows available) |
| F-E cond-mem learned vs own memory-off plug (same-backbone memory readout effect) | +0.50 | [-1.488, 2.479] | [-1.333, 2.167] | McNemar 0.711071 | 1.0 | False | gain | 0.3233 | 0.3183 | paired (exact two-sided McNemar + task & book-cluster bootstrap 95% CIs) |

### Early-fact per-split secondary (synthetic 400 / natural 200, Holm m=5 each)

**synthetic**

| key | diff pp | cluster CI | task CI | McNemar/Fisher p | Holm p | cleared | a acc | b acc |
|---|---|---|---|---|---|---|---|---|
| F-A cond-mem vs shuffled-memory conditional arm (memory-content control) | +0.00 | [-0.985, 1.028] | [-1.0, 1.0] | McNemar 1.0 | 1.0 | False | 0.2300 | 0.2300 |
| F-B cond-mem vs read-only E10 param-matched plain e10-param-plain (parameter/optimization control) | -1.75 | [-5.928, 2.73] | [-5.75, 2.5] | McNemar 0.476688 | 1.0 | False | 0.2300 | 0.2475 |
| F-C cond-mem vs read-only E10 plain 2L/8k baseline e10-plain (truncated LM) | -3.00 | [-7.77, 1.772] | [-7.5, 1.25] | McNemar 0.224245 | 1.0 | False | 0.2300 | 0.2600 |
| F-D cond-mem vs read-only E10 external-note prompt baseline e10-plain[note] | -2.25 | [-6.326, 1.724] | [-6.25, 1.75] | McNemar 0.313503 | 1.0 | False | 0.2300 | 0.2525 |
| F-E cond-mem learned vs own memory-off plug (same-backbone memory readout effect) | +0.50 | [-2.432, 3.302] | [-2.0, 3.25] | McNemar 0.850554 | 1.0 | False | 0.2300 | 0.2250 |

**natural**

| key | diff pp | cluster CI | task CI | McNemar/Fisher p | Holm p | cleared | a acc | b acc |
|---|---|---|---|---|---|---|---|---|
| F-A cond-mem vs shuffled-memory conditional arm (memory-content control) | +0.50 | [0.0, 1.571] | [0.0, 2.0] | McNemar 1.0 | 1.0 | False | 0.5100 | 0.5050 |
| F-B cond-mem vs read-only E10 param-matched plain e10-param-plain (parameter/optimization control) | -2.50 | [-7.773, 2.513] | [-7.5, 2.5] | McNemar 0.424356 | 1.0 | False | 0.5100 | 0.5350 |
| F-C cond-mem vs read-only E10 plain 2L/8k baseline e10-plain (truncated LM) | -3.50 | [-7.389, 0.0] | [-7.0, 0.0] | McNemar 0.118469 | 0.592345 | False | 0.5100 | 0.5450 |
| F-D cond-mem vs read-only E10 external-note prompt baseline e10-plain[note] | -3.00 | [-6.699, 0.498] | [-6.5, 0.5] | McNemar 0.179565 | 0.71826 | False | 0.5100 | 0.5400 |
| F-E cond-mem learned vs own memory-off plug (same-backbone memory readout effect) | +0.50 | [0.0, 1.571] | [0.0, 2.0] | McNemar 1.0 | 1.0 | False | 0.5100 | 0.5050 |

### Early-fact val-suite diagnostic (descriptive; not a verdict input)

| key | a acc | b acc | diff pp | Holm p |
|---|---|---|---|---|
| F-A cond-mem vs shuffled-memory conditional arm (memory-content control) | 0.3167 | 0.3033 | +1.33 | 0.625 |
| F-B cond-mem vs read-only E10 param-matched plain e10-param-plain (parameter/optimization control) | 0.3167 | 0.3300 | -1.33 | 1.0 |
| F-C cond-mem vs read-only E10 plain 2L/8k baseline e10-plain (truncated LM) | 0.3167 | 0.3133 | +0.33 | 1.0 |
| F-D cond-mem vs read-only E10 external-note prompt baseline e10-plain[note] | 0.3167 | 0.3300 | -1.33 | 1.0 |
| F-E cond-mem learned vs own memory-off plug (same-backbone memory readout effect) | 0.3167 | 0.2967 | +2.00 | 0.71826 |

## Language-health family — `lm_block` BPB vs read-only E10 refs (NI margin +0.02 BPB; Holm m=4)

| key | BPB(a) | BPB(b) | diff | block-bootstrap 95% CI | NI cleared | harm | paired rows | method |
|---|---|---|---|---|---|---|---|---|
| L-A cond-mem (standard plain path) vs read-only e10-plain | 2.27681 | 2.27801 | -0.00120 | [-0.002251, -7e-06] | True | False | True | paired 29-book block bootstrap + task bootstrap (E10 fast rows available) |
| L-B cond-mem (standard plain path) vs read-only e10-param-plain | 2.27681 | 2.27735 | -0.00055 | [-0.001948, 0.000807] | True | False | True | paired 29-book block bootstrap + task bootstrap (E10 fast rows available) |
| L-C dropout (always-on memory) vs read-only e10-plain | 2.27307 | 2.27801 | -0.00493 | [-0.005903, -0.003963] | True | False | True | paired 29-book block bootstrap + task bootstrap (E10 fast rows available) |
| L-D posfix (always-on memory, dedicated positions) vs read-only e10-plain | 2.27212 | 2.27801 | -0.00589 | [-0.006945, -0.00484] | True | False | True | paired 29-book block bootstrap + task bootstrap (E10 fast rows available) |

### Paired in-bundle `lm_block` BPB contrasts (29-book paired block bootstrap)

| key | diff BPB | block CI | task CI | n blocks |
|---|---|---|---|---|
| W-A cond-mem vs dropout (paired in-bundle arm contrast) | +0.00373 | [0.003316, 0.004162] | [0.003313, 0.004192] | 29 |
| W-B cond-mem vs posfix (paired in-bundle arm contrast) | +0.00469 | [0.004123, 0.005229] | [0.004136, 0.005266] | 29 |
| W-C cond-mem vs cond-mem-shuffled (paired in-bundle arm contrast) | +0.00017 | [0.000133, 0.0002] | [0.000133, 0.000199] | 29 |

### Per-arm `lm_block` BPB vs read-only e10-plain (retention)

| arm | BPB | diff vs e10-plain | CI | NI cleared | harm | paired rows |
|---|---|---|---|---|---|---|
| `e10b-cond-mem` | 2.27681 | -0.00120 | [-0.002251, -7e-06] | True | False | True |
| `e10b-cond-mem-shuffled` | 2.27664 | -0.00137 | [-0.002412, -0.000176] | True | False | True |
| `e10b-dropout` | 2.27307 | -0.00493 | [-0.005903, -0.003963] | True | False | True |
| `e10b-posfix` | 2.27212 | -0.00589 | [-0.006945, -0.00484] | True | False | True |

## No-harm families vs read-only e10-plain (Holm m=4: the 4 new arms)

- **cloze_open**:
  - `e10b-cond-mem`: acc 0.0000 vs plain 0.0000, diff +0.00 pp, cluster CI [0.0, 0.0], Holm p 1.0, harm=False, gain=False (paired (E10 fast per-task rows available))
  - `e10b-cond-mem-shuffled`: acc 0.0000 vs plain 0.0000, diff +0.00 pp, cluster CI [0.0, 0.0], Holm p 1.0, harm=False, gain=False (paired (E10 fast per-task rows available))
  - `e10b-dropout`: acc 0.0000 vs plain 0.0000, diff +0.00 pp, cluster CI [0.0, 0.0], Holm p 1.0, harm=False, gain=False (paired (E10 fast per-task rows available))
  - `e10b-posfix`: acc 0.0000 vs plain 0.0000, diff +0.00 pp, cluster CI [0.0, 0.0], Holm p 1.0, harm=False, gain=False (paired (E10 fast per-task rows available))
- **cloze_mc**:
  - `e10b-cond-mem`: acc 0.3276 vs plain 0.3161, diff +1.15 pp, cluster CI [-5.172, 7.471], Holm p 1.0, harm=False, gain=False (paired (E10 fast per-task rows available))
  - `e10b-cond-mem-shuffled`: acc 0.3333 vs plain 0.3161, diff +1.72 pp, cluster CI [-5.172, 8.046], Holm p 1.0, harm=False, gain=False (paired (E10 fast per-task rows available))
  - `e10b-dropout`: acc 0.3276 vs plain 0.3161, diff +1.15 pp, cluster CI [-5.747, 7.471], Holm p 1.0, harm=False, gain=False (paired (E10 fast per-task rows available))
  - `e10b-posfix`: acc 0.3276 vs plain 0.3161, diff +1.15 pp, cluster CI [-5.172, 7.471], Holm p 1.0, harm=False, gain=False (paired (E10 fast per-task rows available))
- **recall_near**:
  - `e10b-cond-mem`: acc 0.0460 vs plain 0.0345, diff +1.15 pp, cluster CI [0.0, 3.448], Holm p 1.0, harm=False, gain=False (paired (E10 fast per-task rows available))
  - `e10b-cond-mem-shuffled`: acc 0.0460 vs plain 0.0345, diff +1.15 pp, cluster CI [0.0, 3.448], Holm p 1.0, harm=False, gain=False (paired (E10 fast per-task rows available))
  - `e10b-dropout`: acc 0.0460 vs plain 0.0345, diff +1.15 pp, cluster CI [0.0, 3.448], Holm p 1.0, harm=False, gain=False (paired (E10 fast per-task rows available))
  - `e10b-posfix`: acc 0.0460 vs plain 0.0345, diff +1.15 pp, cluster CI [0.0, 3.448], Holm p 1.0, harm=False, gain=False (paired (E10 fast per-task rows available))

## Secondary — `recall_far` span-exact top-1 on the frozen 8k ruler (Holm m=3, floor >= 5%)

| key | diff pp | cluster CI | task CI | McNemar/Fisher p | Holm p | cleared | harm |
|---|---|---|---|---|---|---|---|
| R-A cond-mem vs read-only e10-plain | +0.00 | [-1.293, 1.293] | [-1.293, 1.293] | McNemar 1.0 | 1.0 | False | False |
| R-B cond-mem vs read-only e10-param-plain | +0.00 | [0.0, 0.0] | [0.0, 0.0] | McNemar 1.0 | 1.0 | False | False |
| R-C cond-mem vs read-only E8 plain e8-p0-obj001 (point only) | point only a=0.0345 b=0.0819 | n/a | n/a | n/a | n/a | False | n/a |

## Forced-memory stress diagnostic (`e10b-cond-mem@forced_mem`, descriptive)

- forced-mem ruler summaries: cloze_open 0.0000, cloze_mc 0.3276, recall_near 0.0460, recall_far 0.0345, lm_block BPB 2.28043 (standard plain-path BPB 2.27681)
- lm_block BPB forced vs standard: +0.00362 CI [0.002775, 0.004615] -> forced_harm=False
- cloze_open: forced 0.0000 vs standard 0.0000, diff +0.00 pp, CI [0.0, 0.0], Holm p 1.0, harm=False
- cloze_mc: forced 0.3276 vs standard 0.3276, diff +0.00 pp, CI [0.0, 0.0], Holm p 1.0, harm=False
- recall_near: forced 0.0460 vs standard 0.0460, diff +0.00 pp, CI [0.0, 0.0], Holm p 1.0, harm=False
- attn mass on forced memory tokens: 0.025805 (lm_block)
- forced_memory_stress_harms_language: `False` — if the standard conditional eval is clean but forced memory still harms, the interface is safe only when query-gated, not always-on

## Interface diagnostics (descriptive)

- `e10b-cond-mem` memory_test: attn_last_L0 0.348749, attn_last_L1 0.35257, mem_norm 0.146691, mem_pair_cos 0.567193, mem_consec_diff 0.01738
- `e10b-cond-mem` shuffled_eval_test: attn_last_L0 0.348786, attn_last_L1 0.352539, mem_norm 0.146691, mem_pair_cos 0.567193, mem_consec_diff 0.017451
- `e10b-cond-mem` ruler attn mass on memory tokens: cloze_open=None, cloze_mc=None, recall_far=None, recall_near=None, lm_block=None
- `e10b-cond-mem-shuffled` learned_test: attn_last_L0 0.343183, attn_last_L1 0.35916, mem_norm 0.147263, mem_pair_cos 0.563903, mem_consec_diff 0.018607
- `e10b-cond-mem-shuffled` ruler attn mass on memory tokens: cloze_open=None, cloze_mc=None, recall_far=None, recall_near=None, lm_block=None
- `e10b-dropout` memory_test: attn_last_L0 0.460217, attn_last_L1 0.252584, mem_norm 0.065191, mem_pair_cos 0.284658, mem_consec_diff 0.027243
- `e10b-dropout` shuffled_eval_test: attn_last_L0 0.46029, attn_last_L1 0.252614, mem_norm 0.065191, mem_pair_cos 0.284658, mem_consec_diff 0.027236
- `e10b-dropout` ruler attn mass on memory tokens: cloze_open=None, cloze_mc=None, recall_far=0.026779, recall_near=None, lm_block=0.025697
- `e10b-posfix` memory_test: attn_last_L0 0.495339, attn_last_L1 0.361797, mem_norm 0.092477, mem_pair_cos 0.390292, mem_consec_diff 0.028291
- `e10b-posfix` shuffled_eval_test: attn_last_L0 0.495412, attn_last_L1 0.361752, mem_norm 0.092477, mem_pair_cos 0.390292, mem_consec_diff 0.028253
- `e10b-posfix` ruler attn mass on memory tokens: cloze_open=None, cloze_mc=None, recall_far=0.029691, recall_near=None, lm_block=0.028687

## Retention guard

- `e10b-cond-mem`: healthy=True lm_block_bpb_diff_vs_plain=-0.00120 CI [-0.002251, -7e-06] harm_families=[]
- `e10b-cond-mem-shuffled`: healthy=True lm_block_bpb_diff_vs_plain=-0.00137 CI [-0.002412, -0.000176] harm_families=[]
- `e10b-dropout`: healthy=True lm_block_bpb_diff_vs_plain=-0.00493 CI [-0.005903, -0.003963] harm_families=[]
- `e10b-posfix`: healthy=True lm_block_bpb_diff_vs_plain=-0.00589 CI [-0.006945, -0.00484] harm_families=[]

## Plug-in diagnostics (within-checkpoint; paired vs the arm's standard eval)

| arm@plug | mode | recall_far | lm_block BPB | lm_block diff vs std (CI) | attn mass (lm_block) |
|---|---|---|---|---|---|
| `e10b-cond-mem@memoff` | plain | 8/232 | 2.27681 | 0.0 [0.0, 0.0] | None |
| `e10b-cond-mem@forced_mem` | mem | 8/232 | 2.28043 | -0.003621 [-0.004615, -0.002775] | 0.025805 |
| `e10b-cond-mem-shuffled@memoff` | plain | 8/232 | 2.27664 | 0.0 [0.0, 0.0] | None |
| `e10b-dropout@memoff` | plain | 8/232 | 2.27974 | -0.006669 [-0.007081, -0.006273] | None |
| `e10b-posfix@memoff` | plain | 8/232 | 2.27988 | -0.007767 [-0.008186, -0.007357] | None |

## Fast gate (pre-registered; E8/E10 gate convention)

- i_all_completed_finite_loss_decreased: `True`
- ii_mechanism_engaged: `True`
- iii_objective_language_sanity: `True`
- iv_audit_ok: `True`
- all_objective_applied: `True`
  - `e10b-cond-mem`: completed=True step=300 ce_ntp 9.061355590820312 -> 5.823013782501221 ce_fact 1.5454866886138916 -> 1.2615025043487549
  - `e10b-cond-mem-shuffled`: completed=True step=300 ce_ntp 9.061355590820312 -> 5.822762489318848 ce_fact 1.502549648284912 -> 1.277000904083252
  - `e10b-dropout`: completed=True step=300 ce_ntp 9.06041145324707 -> 5.810876846313477 ce_fact 1.5454866886138916 -> 1.235734462738037
  - `e10b-posfix`: completed=True step=300 ce_ntp 9.060394287109375 -> 5.80739688873291 ce_fact 1.5454866886138916 -> 1.220905065536499
- primary standard (plain path) lm_block BPB 2.27681 vs E8 fast plain ref 2.27627 + tol 0.03 and vs E10 fast e10-plain 2.27801 + tol

### Fact-term learnability diagnostic (informational only; not a gate criterion)

- draft criterion: `primary tail-25% train ce_fact mean < first logged ce_fact`
- `e10b-cond-mem`: first 1.5455, mean 1.4465 (sd 0.6775), first25 1.2251, last25 2.1654, last 1.2615, draft criterion met=False
- `e10b-cond-mem-shuffled`: first 1.5025, mean 1.4454 (sd 0.6761), first25 1.2128, last25 2.1724, last 1.277, draft criterion met=False
- `e10b-dropout`: first 1.5455, mean 1.4036 (sd 0.6786), first25 1.28, last25 2.112, last 1.2357, draft criterion met=False
- `e10b-posfix`: first 1.5455, mean 1.3932 (sd 0.658), first25 1.2658, last25 2.0784, last 1.2209, draft criterion met=False


## Reading rules (pre-registered)

E10c independent-seed replication (seed 20261225) of the E10b candidate: primary `e10b-cond-mem` must clear ALL early-fact controls (F-A vs shuffled-conditional arm, F-B vs read-only E10 param-matched plain, F-C vs read-only e10-plain truncated, F-D vs read-only e10-plain external-note; paired exact McNemar + cluster/task CIs where both arms are in-bundle, per-book cluster CI + exact Fisher for read-only refs; Holm m=5; floor >= 30%) AND reach >= 90% pooled test top-1 AND show no language harm on the frozen 8k ruler's standard PLAIN-PATH eval (lm_block BPB non-inferior vs e10-plain and e10-param-plain at +0.02 BPB; no cloze_open/cloze_mc/recall_near harm vs e10-plain) with a healthy retention guard AND @memoff plug BPB <= e10-plain + 0.02 -> SELECTIVE_MEMTOKEN_LANGUAGE_CANDIDATE_REPLICATED. If early-fact fails/collapses or the attention mass on memory tokens is ~0 (< 0.02) -> SELECTIVE_MEMTOKEN_REPLICATION_FAILED_FACT. If early-fact passes but standard language harm / unhealthy retention / @memoff parity failure occurs -> SELECTIVE_MEMTOKEN_REPLICATION_FAILED_LANGUAGE_HARM. If early-fact passes, no harm, but a required NI condition is not met -> SELECTIVE_MEMTOKEN_REPLICATION_FAILED_UNCLEARED. suffix _AUDIT_NOT_OK if the audit fails. Forced-memory stress is reported honestly (if standard clean but forced harms -> safe only when query-gated, not always-on); the descriptive E10b side-by-side is not a verdict input; no rescue/arm tweaks; no 6L work.

## Efficiency accounting (analytic; see `efficiency_spec`)

- added params: bank 227,840 + dedicated mem_pos 3,072 = 230,912 (E10b total 7,017,728; read-only E10 param-plain total 7,014,144 = 0.99949x of E10b)
- plain FLOPs/token (T=256): 13,764,096; added memory-interface FLOPs per nominal token: cond arms 448.5, always-on arms 1,288.6 (0.003% / 0.009% of base)

