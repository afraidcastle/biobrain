# E3 engram replay-consolidation — budget `mid` (card t_ae000ebd)

_created 2026-12-25T05:24:52Z - single seed 20261224 - 2L/8k skeleton - local only_

**Evidence class:** EXPLORATORY_MID_NOT_PREREGISTERED — 4,883 steps x 4,096 = 20,000,768 tokens, isolated snapshot, single seed 20261224; directional probe only, NOT pre-registered evidence.

## Verdict

- budget verdict: **mid**
- reading: **HARM_REGRESSION**
- pre-registered fast learnability gate: **PASSED** (LEARNABLE_RUN_MID)
- retention guard healthy: **True** (true=0.855225, fast_only=0.855225, slow_only=0.300049, no_write=0.119873, mask=0.125244, shuffled=0.153564)

## Task and mechanism

- synthetic associative recall: 8 key->value pairs written in chunk 0 (single-token keys from 8 symbols, values uniform from 8 symbols, fresh mapping per episode); 8 queries in chunk 1 after a 241-token cross-boundary memory gap; chance top-1 = 0.125.
- fast engram bank: 32 slots, sparse key d_k=512 top-k=16 (support fraction 0.0312), value d_v=64, top-2 read, K=3 cleanup readout, content-feature gate; novelty alloc rule tau=0.5.
- slow consolidation: utility-weighted replay (utility = novelty at write), R=2 inner SGD steps lr=1.0 on per-episode low-rank adapter rank 16 over a fixed random basis (16x64 = 1024 floats/episode).
- matched-extra-token control: identical layer/params/capacity and replay steps, but replay targets a FIXED random key->value mapping (no content replay).

## Arms and efficiency

| arm | status | kind | replay | params | added | FLOPs/tok | train s | tok/s | peak VRAM MiB |
|---|---|---|---|---|---|---|---|---|---|
| 2l-p0 | REUSED_PARENT_DEF | none | None | 6786816 | 0 | 13764096 | 96.34 | 207597.7 | 299.2 |
| 2l-p1 | REUSED_PARENT_DEF | bio | None | 7574800 | 787984 | 16254464 | 275.47 | 72605.9 | 631.8 |
| e3-engram-replay | NEW_E3_ARM | engram | engram | 7066922 | 280106 | 13796808 | 233.05 | 85820.5 | 321.4 |
| e3-engram-matched | NEW_E3_ARM | engram | random | 7066922 | 280106 | 13796808 | 281.91 | 70947.4 | 321.4 |

- efficiency accounting: engram added params 280106 vs dense parent plastic 787984 (x2.81 fewer); engram added FLOPs/token 32712 ({'encode': 19200.0, 'read_cleanup': 12360.0, 'replay': 1152.0}) vs dense parent plastic 2490368 (ratio 0.0131); total FLOPs/token 13796808 vs dense parent 16254464.
- state: fast bank capacity 2560 floats (active 8 slots 640), slow consolidated state 1024 floats/episode, fixed basis 8192 floats; dense parent fast state 32768 floats. Active position fraction 0.03125, key support fraction 0.03125.

## Condition table (top-1 accuracy; chance 12.5%)

| arm | true | wrong_value | noisy_key | mask_key | shuffled_memory | random_write | no_write | slow_only | fast_only | gateoff | slow_only_matched |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2l-p0 | 12.33% | 12.08% | 12.04% | 11.89% | 12.33% | 12.33% | 12.33% | - | - | - | - |
| 2l-p1 | 12.08% | 12.11% | 12.01% | 12.06% | 12.08% | 12.08% | 12.04% | - | - | - | - |
| e3-engram-replay | 85.52% | 14.43% | 15.09% | 12.52% | 15.36% | 12.70% | 11.99% | 30.00% | 85.52% | 11.99% | 35.25% |
| e3-engram-matched | 100.00% | 12.08% | 12.89% | 12.52% | 13.16% | 13.06% | 12.62% | 12.60% | 100.00% | 12.62% | 12.52% |

## Primary family (Holm m=4; cleared iff diff>0, both CIs exclude 0, Holm p<.05; informative gain additionally requires winner >= 2x chance = 25%)

| comparison | condition | n | A | B | diff pp | cluster CI pp | task CI pp | McNemar p | Holm p | cleared | above floor | informative |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e3-engram-replay_vs_2l-p0 | true | 4096 | 85.52% | 12.33% | +73.19 | [+72.09, +74.27] | [+71.68, +74.63] | 0 | 0 | **True** | True | True |
| e3-engram-replay_vs_2l-p1 | true | 4096 | 85.52% | 12.08% | +73.44 | [+72.29, +74.54] | [+71.95, +74.88] | 0 | 0 | **True** | True | True |
| e3-engram-replay_vs_e3-engram-matched | slow_only | 4096 | 30.00% | 12.60% | +17.41 | [+15.99, +18.77] | [+15.87, +18.90] | 0 | 0 | **True** | True | True |
| e3-engram-replay_vs_e3-engram-matched | true | 4096 | 85.52% | 100.00% | -14.48 | [-15.06, -13.89] | [-15.55, -13.40] | 0 | 0 | **False** | True | False |

## Learnability gate (pre-registered)

| arm | tail CE | true | shuffled | no_write | crit i | true vs shuffled (diff pp, p) | crit ii | crit iii | learnable |
|---|---|---|---|---|---|---|---|---|---|
| e3-engram-replay | 1.2129 | 85.52% | 15.36% | 11.99% | True | +70.17, 0 | True | True | True |
| e3-engram-matched | 0.8157 | 100.00% | 13.16% | 12.62% | True | +86.84, 0 | True | True | True |

## Secondary / controls (descriptive, not confirmatory)

| comparison | n | A | B | diff pp | cluster CI pp | McNemar p | direction |
|---|---|---|---|---|---|---|---|
| e3-engram-replay_vs_2l-p0__true | 4096 | 85.52% | 12.33% | +73.19 | [+72.09, +74.27] | 0 | gain |
| e3-engram-replay_vs_2l-p0__noisy_key | 4096 | 15.09% | 12.04% | +3.05 | [+1.56, +4.54] | 5.6e-05 | gain |
| e3-engram-replay_vs_2l-p0__mask_key | 4096 | 12.52% | 11.89% | +0.63 | [-0.95, +2.20] | 0.42921 | gain |
| e3-engram-replay_vs_2l-p0__shuffled_memory | 4096 | 15.36% | 12.33% | +3.03 | [+1.54, +4.47] | 7.8e-05 | gain |
| e3-engram-replay_vs_2l-p0__no_write | 4096 | 11.99% | 12.33% | -0.34 | [-1.73, +1.07] | 0.674499 | loss |
| e3-engram-replay_vs_2l-p1__true | 4096 | 85.52% | 12.08% | +73.44 | [+72.29, +74.54] | 0 | gain |
| e3-engram-replay_vs_2l-p1__noisy_key | 4096 | 15.09% | 12.01% | +3.08 | [+1.51, +4.59] | 6.2e-05 | gain |
| e3-engram-replay_vs_2l-p1__mask_key | 4096 | 12.52% | 12.06% | +0.46 | [-1.05, +1.95] | 0.570581 | gain |
| e3-engram-replay_vs_2l-p1__shuffled_memory | 4096 | 15.36% | 12.08% | +3.27 | [+1.76, +4.74] | 1.7e-05 | gain |
| e3-engram-replay_vs_2l-p1__no_write | 4096 | 11.99% | 12.04% | -0.05 | [-1.51, +1.37] | 0.973955 | loss |
| e3-engram-replay_vs_e3-engram-matched__true | 4096 | 85.52% | 100.00% | -14.48 | [-15.06, -13.89] | 0 | loss |
| e3-engram-replay_vs_e3-engram-matched__slow_only | 4096 | 30.00% | 12.60% | +17.41 | [+15.99, +18.77] | 0 | gain |
| e3-engram-replay_vs_e3-engram-matched__fast_only | 4096 | 85.52% | 100.00% | -14.48 | [-15.09, -13.89] | 0 | loss |
| e3-engram-replay_vs_e3-engram-matched__noisy_key | 4096 | 15.09% | 12.89% | +2.20 | [+1.56, +2.83] | 0 | gain |
| e3-engram-replay_vs_e3-engram-matched__mask_key | 4096 | 12.52% | 12.52% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3-engram-replay_vs_e3-engram-matched__shuffled_memory | 4096 | 15.36% | 13.16% | +2.20 | [+1.51, +2.86] | 0 | gain |
| e3-engram-replay_vs_e3-engram-matched__no_write | 4096 | 11.99% | 12.62% | -0.63 | [-1.25, -0.02] | 0.063568 | loss |
| 2l-p1_vs_2l-p0__true | 4096 | 12.08% | 12.33% | -0.24 | [-1.12, +0.66] | 0.625549 | loss |
| 2l-p0_true_vs_shuffled_memory | 4096 | 12.33% | 12.33% | +0.00 | [+0.00, +0.00] | 1 | tie |
| 2l-p0_true_vs_no_write | 4096 | 12.33% | 12.33% | +0.00 | [+0.00, +0.00] | 1 | tie |
| 2l-p0_true_vs_mask_key | 4096 | 12.33% | 11.89% | +0.44 | [-0.76, +1.69] | 0.48551 | gain |
| 2l-p0_true_vs_noisy_key | 4096 | 12.33% | 12.04% | +0.29 | [-0.68, +1.32] | 0.597539 | gain |
| 2l-p1_true_vs_shuffled_memory | 4096 | 12.08% | 12.08% | +0.00 | [+0.00, +0.00] | 1 | tie |
| 2l-p1_true_vs_no_write | 4096 | 12.08% | 12.04% | +0.05 | [-0.07, +0.17] | 0.6875 | gain |
| 2l-p1_true_vs_mask_key | 4096 | 12.08% | 12.06% | +0.02 | [-0.07, +0.12] | 1 | gain |
| 2l-p1_true_vs_noisy_key | 4096 | 12.08% | 12.01% | +0.07 | [-0.07, +0.24] | 0.548828 | gain |
| e3-engram-replay_true_vs_shuffled_memory | 4096 | 85.52% | 15.36% | +70.17 | [+68.92, +71.46] | 0 | gain |
| e3-engram-replay_true_vs_no_write | 4096 | 85.52% | 11.99% | +73.54 | [+72.36, +74.68] | 0 | gain |
| e3-engram-replay_true_vs_mask_key | 4096 | 85.52% | 12.52% | +73.00 | [+71.80, +74.15] | 0 | gain |
| e3-engram-replay_true_vs_noisy_key | 4096 | 85.52% | 15.09% | +70.43 | [+69.12, +71.78] | 0 | gain |
| e3-engram-replay_true_vs_slow_only | 4096 | 85.52% | 30.00% | +55.52 | [+54.32, +56.69] | 0 | gain |
| e3-engram-replay_true_vs_fast_only | 4096 | 85.52% | 85.52% | +0.00 | [-0.17, +0.17] | 1 | tie |
| e3-engram-replay_true_vs_gateoff | 4096 | 85.52% | 11.99% | +73.54 | [+72.36, +74.68] | 0 | gain |
| e3-engram-matched_true_vs_shuffled_memory | 4096 | 100.00% | 13.16% | +86.84 | [+85.84, +87.84] | 0 | gain |
| e3-engram-matched_true_vs_no_write | 4096 | 100.00% | 12.62% | +87.38 | [+86.33, +88.35] | 0 | gain |
| e3-engram-matched_true_vs_mask_key | 4096 | 100.00% | 12.52% | +87.48 | [+86.43, +88.48] | 0 | gain |
| e3-engram-matched_true_vs_noisy_key | 4096 | 100.00% | 12.89% | +87.11 | [+85.99, +88.18] | 0 | gain |
| e3-engram-matched_true_vs_slow_only | 4096 | 100.00% | 12.60% | +87.40 | [+86.35, +88.40] | 0 | gain |
| e3-engram-matched_true_vs_fast_only | 4096 | 100.00% | 100.00% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3-engram-matched_true_vs_gateoff | 4096 | 100.00% | 12.62% | +87.38 | [+86.33, +88.35] | 0 | gain |

## Notes

- `slow_only_matched` (engram arms only) is a POST-HOC DIAGNOSTIC added after the fast run and before mid: slow-only readout direction rescaled to the fast readout amplitude (training constants unchanged; not pre-registered).
- The floor guard (`above_floor_2x_chance` / `informative_gain`, winner >= 25%) is a POST-HOC guard added after the fast run and before mid so that a formally significant difference between two arms that are both at the 12.5% chance floor is reported as uninformative, not as support.
- All constants (taskbed, engram geometry d_k 512 / k-WTA 16 / d_v 64, arms, budgets, endpoint, Holm m=4 family, learnability gate, verdict rules) were fixed in `plastic_8k_2l_e3.py` + `configs/plastic_8k_2l_e3.json` + `engram_replay_consolidation_protocol.md` before any fast/exploratory-mid training.
- No text data is used (no frozen ruler, no text NTP in the mix); the frozen v1/v2 task files are never opened; frozen v1 meta sha check (013f9f75d411f01f) is part of audit.
- Local only: no rental, no push, no subagents; chunked <=150 s slices with resume and >=20-30 s cooling; old parent modules/checkpoints untouched.

