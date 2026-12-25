# E7 learned working-memory state vs long-gap episodic consolidation — budget `fast` (card t_ddb5987a)

_created 2026-12-25T12:21:44Z - single seed 20261224 - 2L/8k skeleton - new synthetic associative carry taskbed (no text) - local only (fast)_

**Evidence class:** FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE — 300 steps x 4,096 = 1,228,800 tokens (0.18 tok/param, far below any capability budget); plumbing/learnability smoke only, NOT semantic evidence about a learned working-memory state.

**Reading:** `NOT_READ_AT_FAST` - fast gate passed: `True` (`LEARNABLE_RUN_MID`)

## Taskbed
- 512-token episodes (2 x 256 chunks), seed 20261224, 8 episodes/step = 4,096 tokens/step; 16 answer tokens/episode (128 supervised/step), chance 0.125.
- chunk 0: WRITE_MARK + 8 pairs at pos 1..16 + distractor value tokens at 17,19 + 8 near-term queries at slots 21..44 (loss at key pos [22, 25, 28, 31, 34, 37, 40, 43]; realized gaps <= 32 tokens, others written in between).
- chunk 1: 8 long-gap queries at 256..279 (loss local [1, 4, 7, 10, 13, 16, 19, 22]; gap 241..276 tokens, zero value tokens in chunk 1).
- conditions: true, noisy_key, mask_key, shuffled_memory, random_write, no_write, wrong_value; dev episodes 512 (8192 rows = 4096 near + 4096 far).

## Arms

| arm | role | params | added | flops/token | true near | true far | shuffled near | no_write near | mask near | train s | VRAM MiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2l-p0 | REUSED_PARENT_DEF (plain 2L/8k no-memory parent, | 6786816 | 0 | 13764096 | 0.1238 | 0.1187 | 0.1243 | 0.1204 | 0.1199 | 9.35 | 367.2 |
| 2l-p1 | REUSED_PARENT_DEF (dense fast-weight plastic par | 7574800 | 787984 | 16254464 | 0.1206 | 0.1248 | 0.1213 | 0.1250 | 0.1301 | 21.07 | 701.0 |
| e7-wm-state | PRIMARY confirmatory candidate: gated low-rank l | 6844084 | 57268 | 13786112 | 1.0000 | 1.0000 | 0.0000 | 0.1245 | 0.1262 | 13.51 | 436.3 |
| e7-wm-state-wide | CONTROL: parameter-matched wide ungated-state co | 6844033 | 57217 | 13774947 | 1.0000 | 1.0000 | 0.0000 | 0.1262 | 0.1250 | 13.02 | 413.7 |
| e7-wm-state-zero | CONTROL: matched zero-state control (same params | 6844084 | 57268 | 13764096 | 0.1238 | 0.1187 | 0.1243 | 0.1204 | 0.1199 | 9.61 | 367.5 |

## Condition table (near / far top-1, NLL)

### 2l-p0

| cond | near top-1 | far top-1 | near nll | far nll |
|---|---|---|---|---|
| true | 0.1238 | 0.1187 | 2.0798 | 2.0807 |
| wrong_value | 0.1240 | 0.1260 | nan | nan |
| noisy_key | 0.1272 | 0.1248 | 2.0794 | 2.0801 |
| mask_key | 0.1199 | 0.1255 | 2.0799 | 2.0806 |
| shuffled_memory | 0.1243 | 0.1187 | 2.0797 | 2.0807 |
| random_write | 0.1240 | 0.1187 | 2.0796 | 2.0807 |
| no_write | 0.1204 | 0.1187 | 2.0806 | 2.0807 |

### 2l-p1

| cond | near top-1 | far top-1 | near nll | far nll |
|---|---|---|---|---|
| true | 0.1206 | 0.1248 | 2.0802 | 2.0798 |
| wrong_value | 0.1267 | 0.1211 | nan | nan |
| noisy_key | 0.1313 | 0.1238 | 2.0793 | 2.0798 |
| mask_key | 0.1301 | 0.1250 | 2.0796 | 2.0796 |
| shuffled_memory | 0.1213 | 0.1248 | 2.0802 | 2.0798 |
| random_write | 0.1191 | 0.1250 | 2.0802 | 2.0798 |
| no_write | 0.1250 | 0.1245 | 2.0797 | 2.0797 |
| plug:chunkreset | 0.1206 | 0.1265 | 2.0802 | 2.0797 |

### e7-wm-state

| cond | near top-1 | far top-1 | near nll | far nll |
|---|---|---|---|---|
| true | 1.0000 | 1.0000 | 0.2589 | 0.3154 |
| wrong_value | 0.0000 | 0.0000 | nan | nan |
| noisy_key | 0.0000 | 0.0000 | 3.6751 | 3.5367 |
| mask_key | 0.1262 | 0.1250 | 2.0878 | 2.0908 |
| shuffled_memory | 0.0000 | 0.0000 | 3.7103 | 3.5871 |
| random_write | 0.1309 | 0.1316 | 3.0181 | 2.9528 |
| no_write | 0.1245 | 0.1250 | 2.0920 | 2.1922 |
| plug:stateoff | 0.1250 | 0.1250 | 2.1482 | 2.1922 |
| plug:gateoff | 1.0000 | 1.0000 | 0.1012 | 0.0326 |
| plug:chunkreset | 1.0000 | 0.1250 | 0.2589 | 2.1922 |
| carry_prev | 1.0000 | 0.9988 | - | - |

### e7-wm-state-wide

| cond | near top-1 | far top-1 | near nll | far nll |
|---|---|---|---|---|
| true | 1.0000 | 1.0000 | 0.2706 | 0.2781 |
| wrong_value | 0.0000 | 0.0000 | nan | nan |
| noisy_key | 0.0000 | 0.0000 | 3.5164 | 3.4775 |
| mask_key | 0.1250 | 0.1250 | 2.0909 | 2.0937 |
| shuffled_memory | 0.0000 | 0.0000 | 3.5392 | 3.5158 |
| random_write | 0.1311 | 0.1311 | 2.8957 | 2.8847 |
| no_write | 0.1262 | 0.1250 | 2.1191 | 2.1634 |
| plug:stateoff | 0.1250 | 0.1250 | 2.1672 | 2.1634 |
| plug:chunkreset | 1.0000 | 0.1250 | 0.2706 | 2.1634 |
| carry_prev | 0.5581 | 0.5659 | - | - |

### e7-wm-state-zero

| cond | near top-1 | far top-1 | near nll | far nll |
|---|---|---|---|---|
| true | 0.1238 | 0.1187 | 2.0798 | 2.0807 |
| wrong_value | 0.1240 | 0.1260 | nan | nan |
| noisy_key | 0.1272 | 0.1248 | 2.0794 | 2.0801 |
| mask_key | 0.1199 | 0.1255 | 2.0799 | 2.0806 |
| shuffled_memory | 0.1243 | 0.1187 | 2.0797 | 2.0807 |
| random_write | 0.1240 | 0.1187 | 2.0796 | 2.0807 |
| no_write | 0.1204 | 0.1187 | 2.0806 | 2.0807 |
| plug:stateoff | 0.1238 | 0.1187 | 2.0798 | 2.0807 |
| carry_prev | 0.1238 | 0.1187 | - | - |

## Primary family — near-term carry (Holm m=4, `true` near subset)

| key | diff pp | cluster CI | task CI | McNemar p | Holm p | cleared | informative |
|---|---|---|---|---|---|---|---|
| e7-wm-state_vs_2l-p0__near | +87.62 | [+86.79, +88.48] | [+86.60, +88.65] | 0 | 0 | True | True |
| e7-wm-state_vs_2l-p1__near | +87.94 | [+87.21, +88.70] | [+86.94, +88.92] | 0 | 0 | True | True |
| e7-wm-state_vs_e7-wm-state-wide__near | +0.00 | [+0.00, +0.00] | [+0.00, +0.00] | 1 | 1 | False | False |
| e7-wm-state_vs_e7-wm-state-zero__near | +87.62 | [+86.79, +88.48] | [+86.60, +88.65] | 0 | 0 | True | True |

## Far family — long-gap episodic recall (Holm m=3, `true` far subset)

| key | diff pp | cluster CI | task CI | McNemar p | Holm p | cleared | informative |
|---|---|---|---|---|---|---|---|
| e7-wm-state_vs_2l-p0__far | +88.13 | [+87.38, +88.92] | [+87.13, +89.11] | 0 | 0 | True | True |
| e7-wm-state_vs_2l-p1__far | +87.52 | [+87.16, +87.92] | [+86.50, +88.50] | 0 | 0 | True | True |
| e7-wm-state_vs_e7-wm-state-zero__far | +88.13 | [+87.38, +88.92] | [+87.13, +89.11] | 0 | 0 | True | True |

## State-use diagnostics (within-checkpoint, `true` vs plug; diff pp = true - plug)

| arm | contrast | subset | diff pp | cluster CI | McNemar p |
|---|---|---|---|---|---|
| e7-wm-state | true_vs_stateoff__near | near | +87.50 | [+87.50, +87.50] | 0 |
| e7-wm-state | true_vs_stateoff__far | far | +87.50 | [+87.50, +87.50] | 0 |
| e7-wm-state | true_vs_gateoff__near | near | +0.00 | [+0.00, +0.00] | 1 |
| e7-wm-state | true_vs_gateoff__far | far | +0.00 | [+0.00, +0.00] | 1 |
| e7-wm-state | true_vs_chunkreset__near | near | +0.00 | [+0.00, +0.00] | 1 |
| e7-wm-state | true_vs_chunkreset__far | far | +87.50 | [+87.50, +87.50] | 0 |
| e7-wm-state | true_vs_carry_prev__near | near | +0.00 | [+0.00, +0.00] | 1 |
| e7-wm-state | true_vs_carry_prev__far | far | +0.12 | [+0.02, +0.24] | 0.0625 |
| e7-wm-state-wide | true_vs_stateoff__near | near | +87.50 | [+87.50, +87.50] | 0 |
| e7-wm-state-wide | true_vs_stateoff__far | far | +87.50 | [+87.50, +87.50] | 0 |
| e7-wm-state-wide | true_vs_chunkreset__near | near | +0.00 | [+0.00, +0.00] | 1 |
| e7-wm-state-wide | true_vs_chunkreset__far | far | +87.50 | [+87.50, +87.50] | 0 |
| e7-wm-state-wide | true_vs_carry_prev__near | near | +44.19 | [+43.02, +45.36] | 0 |
| e7-wm-state-wide | true_vs_carry_prev__far | far | +43.41 | [+42.28, +44.56] | 0 |
| e7-wm-state-zero | true_vs_stateoff__near | near | +0.00 | [+0.00, +0.00] | 1 |
| e7-wm-state-zero | true_vs_stateoff__far | far | +0.00 | [+0.00, +0.00] | 1 |
| e7-wm-state-zero | true_vs_carry_prev__near | near | +0.00 | [+0.00, +0.00] | 1 |
| e7-wm-state-zero | true_vs_carry_prev__far | far | +0.00 | [+0.00, +0.00] | 1 |

## Retention guard

- `2l-p0`: healthy=False true_near=0.123779 true_gt_shuffled=False no_write_ok=True mask_ok=True any_harm=False
- `2l-p1`: healthy=False true_near=0.120605 true_gt_shuffled=False no_write_ok=True mask_ok=True any_harm=False
- `e7-wm-state`: healthy=True true_near=1.0 true_gt_shuffled=True no_write_ok=True mask_ok=True any_harm=False
- `e7-wm-state-wide`: healthy=True true_near=1.0 true_gt_shuffled=True no_write_ok=True mask_ok=True any_harm=False
- `e7-wm-state-zero`: healthy=False true_near=0.123779 true_gt_shuffled=False no_write_ok=True mask_ok=True any_harm=False

## Learnability gate (fast)

- `2l-p0`: learnable=False true_near=0.123779 tail_ce=2.0815 crit_i=False crit_ii=False crit_iii=True
- `2l-p1`: learnable=False true_near=0.120605 tail_ce=2.0802 crit_i=False crit_ii=False crit_iii=True
- `e7-wm-state`: learnable=True true_near=1.0 tail_ce=1.0605 crit_i=True crit_ii=True crit_iii=True
- `e7-wm-state-wide`: learnable=True true_near=1.0 tail_ce=1.0521 crit_i=True crit_ii=True crit_iii=True
- `e7-wm-state-zero`: learnable=False true_near=0.123779 tail_ce=2.0815 crit_i=False crit_ii=False crit_iii=True
- `any_new_arm_learnable`: True
- `any_learnable`: True
- `best_new_arm`: e7-wm-state
- `best_new_arm_learnable`: True
- `plain_at_floor`: True

## Verdict

- reading: `NOT_READ_AT_FAST`
- fast gate passed: `True` (LEARNABLE_RUN_MID)
- detail: `{"primary": "not read at fast (fast is a 1.23M-token smoke; endpoints are defined on the exploratory mid run)", "note": "all fast endpoints descriptive"}`

## Reading rules (pre-registered)

WM_STATE_NEAR_TERM_ONLY_DISSOCIATION: E-A..E-D all cleared AND far top-1 < 25% (or F-C not cleared) -> predicted working-memory-vs-consolidation dissociation, no generalisation claim; WM_STATE_NEAR_AND_LONG_GAP_SUPPORTED: E-A..E-D cleared AND far >= 25% AND F-C cleared; CAPACITY_NOT_STATE_MECHANISM: E-A/E-B cleared but E-C and/or E-D not (capacity, not the state mechanism -> record negative, no mechanism claim); WM_STATE_PARTIAL_PARENT_CONTRAST: exactly one of E-A/E-B cleared; NO_WM_STATE_GAIN_NEGATIVE: neither E-A nor E-B cleared; WM_STATE_HARM_NEAR_TERM: primary near below plain/zero (p<.05, CI excl 0); suffix _RETENTION_GUARD_UNHEALTHY when the guard fails.

