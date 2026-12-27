# E10b — selective, position-safe attention-read memory-token interface on 2L/8k language — fast budget results (card `t_93285871`)

Evidence label: **FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE — 300 steps x 4,096 = 1,228,800 tokens (0.17-0.18 tok/param, far below Chinchilla); pre-registered fast gate only; NOT semantic evidence about the selective position-safe memory-token interface.**

- budget: 300 steps × 4,096 tokens = 1,228,800 tokens/arm; warmup 30; seed 20261224
- objective: `CE_ntp(8 frozen windows x 256 targets = 2,048 NTP targets) + 0.01 * CE_fact(2 frozen early-fact tasks per step, 4-way candidate CE). e10b-cond-mem / e10b-cond-mem-shuffled: CE_ntp is a PLAIN forward (no memory tokens) and ONLY CE_fact uses the memory path (A -> K=8 memory tokens at dedicated positions -> Q); e10b-dropout / e10b-posfix: CE_ntp also uses the memory path (each NTP window preceded by K=8 memory tokens written from the up-to-768 preceding stream tokens); dropout nulls p=0.5 of the 8 NTP windows per step (K zero vectors) deterministically`
- reading: **`SELECTIVE_MEMTOKEN_FACT_FAILED`** (mechanical full-budget rule applied to this budget; NOT evidential at fast — see `reading_scope`) · fast gate passed: `True` (FAST_GATE_PASSED_RUN_FULL_ON_RENTAL)
- protocol: `plastic_8k_2l_e10b_protocol.md` · reading detail: primary test top-1 0.3233, F-A..F-D cleared False, language_harm False, dropout_removes_harm True, posfix_removes_harm True, forced_memory_stress_harms False

## Arms

| arm | role | kind | NTP mem | params | added | FLOPs/tok | recall_far | lm_block BPB | val NLL | earlyfact test top1 | train s | peak VRAM MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `e10b-cond-mem` | PRIMARY selective conditional on-demand memory (dedicated memory positions; NTP + standard ruler eval run the plain path) | cond | False | 7,017,728 | 230,912 | 13,764,544 | 0.0345 (8/232) | 2.27814 | 5.7948 | 0.3233 | 23.64 | 390.4 |
| `e10b-cond-mem-shuffled` | CONTROL (shuffled-memory, conditional): same bank/params/compute, memory on the query path written from a different example | cond | False | 7,017,728 | 230,912 | 13,764,544 | 0.0345 (8/232) | 2.27811 | 5.7947 | 0.3233 | 63.33 | 390.4 |
| `e10b-dropout` | CONTROL (memory dropout): always-on memory on every NTP window + dedicated memory positions, 50% of NTP windows get null (zero) memory | memtoken | True | 7,017,728 | 230,912 | 13,765,385 | 0.0345 (8/232) | 2.27468 | 5.8037 | 0.335 | 90.53 | 447.4 |
| `e10b-posfix` | CONTROL (posfix): E10 always-on memory on NTP and ruler chunks with dedicated memory positions only (no dropout, no routing) | memtoken | True | 7,017,728 | 230,912 | 13,765,385 | 0.0345 (8/232) | 2.27532 | 5.8081 | 0.3417 | 90.04 | 447.4 |

Read-only E10 references (never modified): `e10-plain` lm_block BPB 2.27801, `e10-param-plain` 2.27735 (source `runs/plastic_8k_2l_e10/fast/evals/eval_e10-plain.json`); E8 plain `e8-p0-obj001` lm_block BPB 1.56955, recall_far 0.0819.

## Frozen 8k dev ruler families (frozen v1 sha `013f9f75d411f01f`, 696 tasks; cond arms on their STANDARD PLAIN path, always-on arms on their memory path)

| arm | mode | cloze_open | cloze_mc | recall_far | recall_near | lm_block BPB | lm_block top1 | attn mass (lm_block) |
|---|---|---|---|---|---|---|---|---|
| `e10b-cond-mem` | plain | 0.0000 | 0.3103 | 0.0345 | 0.0345 | 2.27814 | 0.1262 | None |
| `e10b-cond-mem-shuffled` | plain | 0.0000 | 0.3103 | 0.0345 | 0.0345 | 2.27811 | 0.1261 | None |
| `e10b-dropout` | mem | 0.0000 | 0.3103 | 0.0345 | 0.0345 | 2.27468 | 0.1268 | 0.026358 |
| `e10b-posfix` | mem | 0.0000 | 0.3046 | 0.0345 | 0.0345 | 2.27532 | 0.1268 | 0.029481 |

## Primary family — frozen early-fact test suite pooled top-1 (600 tasks; Holm m=5, floor >= 30%, primary reading requires >= 90%)

| key | diff pp | cluster CI | task CI | McNemar/Fisher p | Holm p | cleared | direction | a acc | b acc | method |
|---|---|---|---|---|---|---|---|---|---|---|
| F-A cond-mem vs shuffled-memory conditional arm (memory-content control) | +0.00 | [-0.501, 0.497] | [-0.5, 0.5] | McNemar 1.0 | 1.0 | False | tie | 0.3233 | 0.3233 | paired (exact two-sided McNemar + task & book-cluster bootstrap 95% CIs) |
| F-B cond-mem vs read-only E10 param-matched plain e10-param-plain (parameter/optimization control) | -2.00 | [-5.237, 1.163] | [-5.004, 1.0] | McNemar 0.23538 | 0.70614 | False | loss | 0.3233 | 0.3433 | paired (exact two-sided McNemar + task & book-cluster bootstrap 95% CIs; E10 fast per-task reference rows available) |
| F-C cond-mem vs read-only E10 plain 2L/8k baseline e10-plain (truncated LM) | -3.17 | [-6.446, 0.0] | [-6.333, 0.0] | McNemar 0.061386 | 0.30693 | False | loss | 0.3233 | 0.3550 | paired (exact two-sided McNemar + task & book-cluster bootstrap 95% CIs; E10 fast per-task reference rows available) |
| F-D cond-mem vs read-only E10 external-note prompt baseline e10-plain[note] | -2.50 | [-5.329, 0.171] | [-5.167, 0.167] | McNemar 0.095924 | 0.383696 | False | loss | 0.3233 | 0.3483 | paired (exact two-sided McNemar + task & book-cluster bootstrap 95% CIs; E10 fast per-task reference rows available) |
| F-E cond-mem learned vs own memory-off plug (same-backbone memory readout effect) | -1.00 | [-3.088, 0.982] | [-3.167, 1.0] | McNemar 0.440799 | 0.881598 | False | loss | 0.3233 | 0.3333 | paired (exact two-sided McNemar + task & book-cluster bootstrap 95% CIs) |

### Early-fact per-split secondary (synthetic 400 / natural 200, Holm m=5 each)

**synthetic**

| key | diff pp | cluster CI | task CI | McNemar/Fisher p | Holm p | cleared | a acc | b acc |
|---|---|---|---|---|---|---|---|---|
| F-A cond-mem vs shuffled-memory conditional arm (memory-content control) | +0.00 | [-0.752, 0.743] | [-0.75, 0.75] | McNemar 1.0 | 1.0 | False | 0.2350 | 0.2350 |
| F-B cond-mem vs read-only E10 param-matched plain e10-param-plain (parameter/optimization control) | -1.25 | [-5.142, 2.885] | [-5.5, 2.75] | McNemar 0.625407 | 1.0 | False | 0.2350 | 0.2475 |
| F-C cond-mem vs read-only E10 plain 2L/8k baseline e10-plain (truncated LM) | -2.50 | [-7.073, 2.015] | [-7.0, 2.0] | McNemar 0.320293 | 1.0 | False | 0.2350 | 0.2600 |
| F-D cond-mem vs read-only E10 external-note prompt baseline e10-plain[note] | -1.75 | [-5.627, 1.99] | [-5.75, 2.0] | McNemar 0.442626 | 1.0 | False | 0.2350 | 0.2525 |
| F-E cond-mem learned vs own memory-off plug (same-backbone memory readout effect) | -1.50 | [-4.524, 1.463] | [-4.75, 1.75] | McNemar 0.440799 | 1.0 | False | 0.2350 | 0.2500 |

**natural**

| key | diff pp | cluster CI | task CI | McNemar/Fisher p | Holm p | cleared | a acc | b acc |
|---|---|---|---|---|---|---|---|---|
| F-A cond-mem vs shuffled-memory conditional arm (memory-content control) | +0.00 | [0.0, 0.0] | [0.0, 0.0] | McNemar 1.0 | 1.0 | False | 0.5000 | 0.5000 |
| F-B cond-mem vs read-only E10 param-matched plain e10-param-plain (parameter/optimization control) | -3.50 | [-8.122, 1.036] | [-8.0, 1.0] | McNemar 0.167068 | 0.501204 | False | 0.5000 | 0.5350 |
| F-C cond-mem vs read-only E10 plain 2L/8k baseline e10-plain (truncated LM) | -4.50 | [-7.729, -1.508] | [-8.0, -1.5] | McNemar 0.011719 | 0.058595 | False | 0.5000 | 0.5450 |
| F-D cond-mem vs read-only E10 external-note prompt baseline e10-plain[note] | -4.00 | [-7.107, -1.053] | [-7.5, -1.0] | McNemar 0.021484 | 0.085936 | False | 0.5000 | 0.5400 |
| F-E cond-mem learned vs own memory-off plug (same-backbone memory readout effect) | +0.00 | [0.0, 0.0] | [0.0, 0.0] | McNemar 1.0 | 1.0 | False | 0.5000 | 0.5000 |

### Early-fact val-suite diagnostic (descriptive; not a verdict input)

| key | a acc | b acc | diff pp | Holm p |
|---|---|---|---|---|
| F-A cond-mem vs shuffled-memory conditional arm (memory-content control) | 0.2833 | 0.2833 | +0.00 | 1.0 |
| F-B cond-mem vs read-only E10 param-matched plain e10-param-plain (parameter/optimization control) | 0.2833 | 0.3300 | -4.67 | 0.115268 |
| F-C cond-mem vs read-only E10 plain 2L/8k baseline e10-plain (truncated LM) | 0.2833 | 0.3133 | -3.00 | 0.563226 |
| F-D cond-mem vs read-only E10 external-note prompt baseline e10-plain[note] | 0.2833 | 0.3300 | -4.67 | 0.062705 |
| F-E cond-mem learned vs own memory-off plug (same-backbone memory readout effect) | 0.2833 | 0.3000 | -1.67 | 0.664612 |

## Language-health family — `lm_block` BPB vs read-only E10 refs (NI margin +0.02 BPB; Holm m=4)

| key | BPB(a) | BPB(b) | diff | block-bootstrap 95% CI | NI cleared | harm | paired rows | method |
|---|---|---|---|---|---|---|---|---|
| L-A cond-mem (standard plain path) vs read-only e10-plain | 2.27814 | 2.27801 | +0.00013 | [-2e-06, 0.000253] | True | False | True | paired 29-book block bootstrap + task bootstrap (E10 fast rows available) |
| L-B cond-mem (standard plain path) vs read-only e10-param-plain | 2.27814 | 2.27735 | +0.00079 | [-0.000726, 0.00224] | True | False | True | paired 29-book block bootstrap + task bootstrap (E10 fast rows available) |
| L-C dropout (always-on memory) vs read-only e10-plain | 2.27468 | 2.27801 | -0.00332 | [-0.003736, -0.002899] | True | False | True | paired 29-book block bootstrap + task bootstrap (E10 fast rows available) |
| L-D posfix (always-on memory, dedicated positions) vs read-only e10-plain | 2.27532 | 2.27801 | -0.00269 | [-0.003078, -0.002284] | True | False | True | paired 29-book block bootstrap + task bootstrap (E10 fast rows available) |

### Paired in-bundle `lm_block` BPB contrasts (29-book paired block bootstrap)

| key | diff BPB | block CI | task CI | n blocks |
|---|---|---|---|---|
| W-A cond-mem vs dropout (paired in-bundle arm contrast) | +0.00345 | [0.00304, 0.003876] | [0.00302, 0.003874] | 29 |
| W-B cond-mem vs posfix (paired in-bundle arm contrast) | +0.00282 | [0.002401, 0.003238] | [0.002391, 0.003238] | 29 |
| W-C cond-mem vs cond-mem-shuffled (paired in-bundle arm contrast) | +0.00003 | [9e-06, 4.5e-05] | [1e-05, 4.4e-05] | 29 |

### Per-arm `lm_block` BPB vs read-only e10-plain (retention)

| arm | BPB | diff vs e10-plain | CI | NI cleared | harm | paired rows |
|---|---|---|---|---|---|---|
| `e10b-cond-mem` | 2.27814 | +0.00013 | [-2e-06, 0.000253] | True | False | True |
| `e10b-cond-mem-shuffled` | 2.27811 | +0.00011 | [-3.3e-05, 0.000231] | True | False | True |
| `e10b-dropout` | 2.27468 | -0.00332 | [-0.003736, -0.002899] | True | False | True |
| `e10b-posfix` | 2.27532 | -0.00269 | [-0.003078, -0.002284] | True | False | True |

## No-harm families vs read-only e10-plain (Holm m=4: the 4 new arms)

- **cloze_open**:
  - `e10b-cond-mem`: acc 0.0000 vs plain 0.0000, diff +0.00 pp, cluster CI [0.0, 0.0], Holm p 1.0, harm=False, gain=False (paired (E10 fast per-task rows available))
  - `e10b-cond-mem-shuffled`: acc 0.0000 vs plain 0.0000, diff +0.00 pp, cluster CI [0.0, 0.0], Holm p 1.0, harm=False, gain=False (paired (E10 fast per-task rows available))
  - `e10b-dropout`: acc 0.0000 vs plain 0.0000, diff +0.00 pp, cluster CI [0.0, 0.0], Holm p 1.0, harm=False, gain=False (paired (E10 fast per-task rows available))
  - `e10b-posfix`: acc 0.0000 vs plain 0.0000, diff +0.00 pp, cluster CI [0.0, 0.0], Holm p 1.0, harm=False, gain=False (paired (E10 fast per-task rows available))
- **cloze_mc**:
  - `e10b-cond-mem`: acc 0.3103 vs plain 0.3161, diff -0.57 pp, cluster CI [-1.724, 0.0], Holm p 1.0, harm=False, gain=False (paired (E10 fast per-task rows available))
  - `e10b-cond-mem-shuffled`: acc 0.3103 vs plain 0.3161, diff -0.57 pp, cluster CI [-1.724, 0.0], Holm p 1.0, harm=False, gain=False (paired (E10 fast per-task rows available))
  - `e10b-dropout`: acc 0.3103 vs plain 0.3161, diff -0.57 pp, cluster CI [-3.448, 2.299], Holm p 1.0, harm=False, gain=False (paired (E10 fast per-task rows available))
  - `e10b-posfix`: acc 0.3046 vs plain 0.3161, diff -1.15 pp, cluster CI [-2.874, 0.0], Holm p 1.0, harm=False, gain=False (paired (E10 fast per-task rows available))
- **recall_near**:
  - `e10b-cond-mem`: acc 0.0345 vs plain 0.0345, diff +0.00 pp, cluster CI [0.0, 0.0], Holm p 1.0, harm=False, gain=False (paired (E10 fast per-task rows available))
  - `e10b-cond-mem-shuffled`: acc 0.0345 vs plain 0.0345, diff +0.00 pp, cluster CI [0.0, 0.0], Holm p 1.0, harm=False, gain=False (paired (E10 fast per-task rows available))
  - `e10b-dropout`: acc 0.0345 vs plain 0.0345, diff +0.00 pp, cluster CI [0.0, 0.0], Holm p 1.0, harm=False, gain=False (paired (E10 fast per-task rows available))
  - `e10b-posfix`: acc 0.0345 vs plain 0.0345, diff +0.00 pp, cluster CI [0.0, 0.0], Holm p 1.0, harm=False, gain=False (paired (E10 fast per-task rows available))

## Secondary — `recall_far` span-exact top-1 on the frozen 8k ruler (Holm m=3, floor >= 5%)

| key | diff pp | cluster CI | task CI | McNemar/Fisher p | Holm p | cleared | harm |
|---|---|---|---|---|---|---|---|
| R-A cond-mem vs read-only e10-plain | +0.00 | [0.0, 0.0] | [0.0, 0.0] | McNemar 1.0 | 1.0 | False | False |
| R-B cond-mem vs read-only e10-param-plain | +0.00 | [-1.293, 1.293] | [-1.293, 1.293] | McNemar 1.0 | 1.0 | False | False |
| R-C cond-mem vs read-only E8 plain e8-p0-obj001 (point only) | point only a=0.0345 b=0.0819 | n/a | n/a | n/a | n/a | False | n/a |

## Forced-memory stress diagnostic (`e10b-cond-mem@forced_mem`, descriptive)

- forced-mem ruler summaries: cloze_open 0.0000, cloze_mc 0.3103, recall_near 0.0345, recall_far 0.0345, lm_block BPB 2.28784 (standard plain-path BPB 2.27814)
- lm_block BPB forced vs standard: +0.00971 CI [0.008455, 0.010947] -> forced_harm=False
- cloze_open: forced 0.0000 vs standard 0.0000, diff +0.00 pp, CI [0.0, 0.0], Holm p 1.0, harm=False
- cloze_mc: forced 0.3103 vs standard 0.3103, diff +0.00 pp, CI [0.0, 0.0], Holm p 1.0, harm=False
- recall_near: forced 0.0345 vs standard 0.0345, diff +0.00 pp, CI [0.0, 0.0], Holm p 1.0, harm=False
- attn mass on forced memory tokens: 0.024891 (lm_block)
- forced_memory_stress_harms_language: `False` — if the standard conditional eval is clean but forced memory still harms, the interface is safe only when query-gated, not always-on

## Interface diagnostics (descriptive)

- `e10b-cond-mem` memory_test: attn_last_L0 0.351217, attn_last_L1 0.462745, mem_norm 0.191899, mem_pair_cos 0.66883, mem_consec_diff 0.019311
- `e10b-cond-mem` shuffled_eval_test: attn_last_L0 0.351267, attn_last_L1 0.462747, mem_norm 0.191899, mem_pair_cos 0.66883, mem_consec_diff 0.019364
- `e10b-cond-mem` ruler attn mass on memory tokens: cloze_open=None, cloze_mc=None, recall_far=None, recall_near=None, lm_block=None
- `e10b-cond-mem-shuffled` learned_test: attn_last_L0 0.348578, attn_last_L1 0.469235, mem_norm 0.199434, mem_pair_cos 0.648059, mem_consec_diff 0.017405
- `e10b-cond-mem-shuffled` ruler attn mass on memory tokens: cloze_open=None, cloze_mc=None, recall_far=None, recall_near=None, lm_block=None
- `e10b-dropout` memory_test: attn_last_L0 0.430461, attn_last_L1 0.356468, mem_norm 0.075346, mem_pair_cos 0.255821, mem_consec_diff 0.026705
- `e10b-dropout` shuffled_eval_test: attn_last_L0 0.430482, attn_last_L1 0.356366, mem_norm 0.075346, mem_pair_cos 0.255821, mem_consec_diff 0.026711
- `e10b-dropout` ruler attn mass on memory tokens: cloze_open=None, cloze_mc=None, recall_far=0.027135, recall_near=None, lm_block=0.026358
- `e10b-posfix` memory_test: attn_last_L0 0.446043, attn_last_L1 0.444276, mem_norm 0.098574, mem_pair_cos 0.326176, mem_consec_diff 0.028089
- `e10b-posfix` shuffled_eval_test: attn_last_L0 0.446047, attn_last_L1 0.443998, mem_norm 0.098574, mem_pair_cos 0.326176, mem_consec_diff 0.028098
- `e10b-posfix` ruler attn mass on memory tokens: cloze_open=None, cloze_mc=None, recall_far=0.02975, recall_near=None, lm_block=0.029481

## Retention guard

- `e10b-cond-mem`: healthy=True lm_block_bpb_diff_vs_plain=+0.00013 CI [-2e-06, 0.000253] harm_families=[]
- `e10b-cond-mem-shuffled`: healthy=True lm_block_bpb_diff_vs_plain=+0.00011 CI [-3.3e-05, 0.000231] harm_families=[]
- `e10b-dropout`: healthy=True lm_block_bpb_diff_vs_plain=-0.00332 CI [-0.003736, -0.002899] harm_families=[]
- `e10b-posfix`: healthy=True lm_block_bpb_diff_vs_plain=-0.00269 CI [-0.003078, -0.002284] harm_families=[]

## Plug-in diagnostics (within-checkpoint; paired vs the arm's standard eval)

| arm@plug | mode | recall_far | lm_block BPB | lm_block diff vs std (CI) | attn mass (lm_block) |
|---|---|---|---|---|---|
| `e10b-cond-mem@memoff` | plain | 8/232 | 2.27814 | 0.0 [0.0, 0.0] | None |
| `e10b-cond-mem@forced_mem` | mem | 8/232 | 2.28784 | -0.009705 [-0.010947, -0.008455] | 0.024891 |
| `e10b-cond-mem-shuffled@memoff` | plain | 8/232 | 2.27811 | 0.0 [0.0, 0.0] | None |
| `e10b-dropout@memoff` | plain | 8/232 | 2.28134 | -0.006658 [-0.007245, -0.006091] | None |
| `e10b-posfix@memoff` | plain | 8/232 | 2.28353 | -0.008206 [-0.008797, -0.007645] | None |

## Fast gate (pre-registered; E8/E10 gate convention)

- i_all_completed_finite_loss_decreased: `True`
- ii_mechanism_engaged: `True`
- iii_objective_language_sanity: `True`
- iv_audit_ok: `True`
- all_objective_applied: `True`
  - `e10b-cond-mem`: completed=True step=300 ce_ntp 9.070404052734375 -> 5.827317237854004 ce_fact 1.5270618200302124 -> 1.0633385181427002
  - `e10b-cond-mem-shuffled`: completed=True step=300 ce_ntp 9.070404052734375 -> 5.827114105224609 ce_fact 1.5344572067260742 -> 1.073105812072754
  - `e10b-dropout`: completed=True step=300 ce_ntp 9.057973861694336 -> 5.813492774963379 ce_fact 1.5270618200302124 -> 1.085250735282898
  - `e10b-posfix`: completed=True step=300 ce_ntp 9.058956146240234 -> 5.815280437469482 ce_fact 1.5270618200302124 -> 1.0805155038833618
- primary standard (plain path) lm_block BPB 2.27814 vs E8 fast plain ref 2.27627 + tol 0.03 and vs E10 fast e10-plain 2.27801 + tol

### Fact-term learnability diagnostic (informational only; not a gate criterion)

- draft criterion: `primary tail-25% train ce_fact mean < first logged ce_fact`
- `e10b-cond-mem`: first 1.5271, mean 1.4251 (sd 0.6277), first25 1.1815, last25 2.1219, last 1.0633, draft criterion met=False
- `e10b-cond-mem-shuffled`: first 1.5345, mean 1.4235 (sd 0.624), first25 1.1824, last25 2.1191, last 1.0731, draft criterion met=False
- `e10b-dropout`: first 1.5271, mean 1.3145 (sd 0.6298), first25 1.1787, last25 1.9451, last 1.0853, draft criterion met=False
- `e10b-posfix`: first 1.5271, mean 1.34 (sd 0.6184), first25 1.2105, last25 1.9512, last 1.0805, draft criterion met=False


## Reading rules (pre-registered)

primary `e10b-cond-mem` must clear ALL early-fact controls (F-A vs shuffled-conditional arm, F-B vs read-only E10 param-matched plain, F-C vs read-only e10-plain truncated, F-D vs read-only e10-plain external-note; paired exact McNemar + cluster/task CIs where both arms are in-bundle, per-book cluster CI + exact Fisher for read-only refs; Holm m=5; floor >= 30%) AND reach >= 90% pooled test top-1 AND show no language harm on the frozen 8k ruler's standard PLAIN-PATH eval (lm_block BPB non-inferior vs e10-plain and e10-param-plain at +0.02 BPB; no cloze_open/cloze_mc/recall_near harm vs e10-plain) with a healthy retention guard AND @memoff plug BPB <= e10-plain + 0.02 -> SELECTIVE_MEMTOKEN_LANGUAGE_CANDIDATE (single-seed PILOT_POSITIVE_PENDING_REPLICATION; candidate for controlled replication / 16k decision later; do NOT start 6L here). If the primary passes early-fact but standard language harm persists -> SELECTIVE_MEMTOKEN_STILL_HARMS_LANGUAGE. If early-fact fails/collapses or the attention mass on memory tokens is ~0 (< 0.02) -> SELECTIVE_MEMTOKEN_FACT_FAILED. If the standard conditional eval is clean but the forced-memory stress diagnostic still harms -> report that the interface is safe only when query-gated, not always-on. Also report whether e10b-dropout or e10b-posfix separately removes harm.

## Efficiency accounting (analytic; see `efficiency_spec`)

- added params: bank 227,840 + dedicated mem_pos 3,072 = 230,912 (E10b total 7,017,728; read-only E10 param-plain total 7,014,144 = 0.99949x of E10b)
- plain FLOPs/token (T=256): 13,764,096; added memory-interface FLOPs per nominal token: cond arms 448.5, always-on arms 1,288.6 (0.003% / 0.009% of base)

