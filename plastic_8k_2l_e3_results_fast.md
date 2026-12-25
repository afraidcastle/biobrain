# E3 engram replay-consolidation — budget `fast` (card t_ae000ebd)

_created 2026-12-25T05:05:53Z - single seed 20261224 - 2L/8k skeleton - local only_

**Evidence class:** FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE — 300 steps x 4,096 = 1,228,800 tokens (0.17 tok/param, far below any capability budget); plumbing/learnability smoke only, NOT semantic evidence about engrams.

## Verdict

- budget verdict: **fast**
- reading: **ENGRAM_DELIVERY_SUPPORTED_CONSOLIDATION_AT_FLOOR_UNINFORMATIVE**
- pre-registered fast learnability gate: **PASSED** (LEARNABLE_RUN_MID)
- retention guard healthy: **True** (true=1.0, fast_only=1.0, slow_only=0.121826, no_write=0.118408, mask=0.114746, shuffled=0.131592)

## Task and mechanism

- synthetic associative recall: 8 key->value pairs written in chunk 0 (single-token keys from 8 symbols, values uniform from 8 symbols, fresh mapping per episode); 8 queries in chunk 1 after a 241-token cross-boundary memory gap; chance top-1 = 0.125.
- fast engram bank: 32 slots, sparse key d_k=512 top-k=16 (support fraction 0.0312), value d_v=64, top-2 read, K=3 cleanup readout, content-feature gate; novelty alloc rule tau=0.5.
- slow consolidation: utility-weighted replay (utility = novelty at write), R=2 inner SGD steps lr=1.0 on per-episode low-rank adapter rank 16 over a fixed random basis (16x64 = 1024 floats/episode).
- matched-extra-token control: identical layer/params/capacity and replay steps, but replay targets a FIXED random key->value mapping (no content replay).

## Arms and efficiency

| arm | status | kind | replay | params | added | FLOPs/tok | train s | tok/s | peak VRAM MiB |
|---|---|---|---|---|---|---|---|---|---|
| 2l-p0 | REUSED_PARENT_DEF | none | None | 6786816 | 0 | 13764096 | 6.97 | 176266.4 | 299.2 |
| 2l-p1 | REUSED_PARENT_DEF | bio | None | 7574800 | 787984 | 16254464 | 20.99 | 58529.6 | 635.8 |
| e3-engram-replay | NEW_E3_ARM | engram | engram | 7066922 | 280106 | 13796808 | 23.02 | 53378.0 | 322.6 |
| e3-engram-matched | NEW_E3_ARM | engram | random | 7066922 | 280106 | 13796808 | 23.05 | 53307.2 | 322.6 |

- efficiency accounting: engram added params 280106 vs dense parent plastic 787984 (x2.81 fewer); engram added FLOPs/token 32712 ({'encode': 19200.0, 'read_cleanup': 12360.0, 'replay': 1152.0}) vs dense parent plastic 2490368 (ratio 0.0131); total FLOPs/token 13796808 vs dense parent 16254464.
- state: fast bank capacity 2560 floats (active 8 slots 640), slow consolidated state 1024 floats/episode, fixed basis 8192 floats; dense parent fast state 32768 floats. Active position fraction 0.03125, key support fraction 0.03125.

## Condition table (top-1 accuracy; chance 12.5%)

| arm | true | wrong_value | noisy_key | mask_key | shuffled_memory | random_write | no_write | slow_only | fast_only | gateoff | slow_only_matched |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2l-p0 | 11.50% | 11.62% | 11.47% | 11.47% | 11.50% | 11.50% | 11.50% | - | - | - | - |
| 2l-p1 | 11.38% | 11.60% | 11.52% | 11.47% | 11.35% | 11.38% | 11.45% | - | - | - | - |
| e3-engram-replay | 100.00% | 12.08% | 12.89% | 11.47% | 13.16% | 13.06% | 11.84% | 12.18% | 100.00% | 11.84% | 80.91% |
| e3-engram-matched | 100.00% | 12.08% | 12.89% | 11.47% | 13.16% | 13.06% | 11.45% | 11.40% | 100.00% | 11.45% | 12.52% |

## Primary family (Holm m=4; cleared iff diff>0, both CIs exclude 0, Holm p<.05; informative gain additionally requires winner >= 2x chance = 25%)

| comparison | condition | n | A | B | diff pp | cluster CI pp | task CI pp | McNemar p | Holm p | cleared | above floor | informative |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e3-engram-replay_vs_2l-p0 | true | 4096 | 100.00% | 11.50% | +88.50 | [+87.55, +89.48] | [+87.57, +89.43] | 0 | 0 | **True** | True | True |
| e3-engram-replay_vs_2l-p1 | true | 4096 | 100.00% | 11.38% | +88.62 | [+87.67, +89.60] | [+87.67, +89.58] | 0 | 0 | **True** | True | True |
| e3-engram-replay_vs_e3-engram-matched | slow_only | 4096 | 12.18% | 11.40% | +0.78 | [+0.37, +1.17] | [+0.39, +1.20] | 0.000208 | 0.000416 | **True** | False | False |
| e3-engram-replay_vs_e3-engram-matched | true | 4096 | 100.00% | 100.00% | +0.00 | [+0.00, +0.00] | [+0.00, +0.00] | 1 | 1 | **False** | True | False |

## Learnability gate (pre-registered)

| arm | tail CE | true | shuffled | no_write | crit i | true vs shuffled (diff pp, p) | crit ii | crit iii | learnable |
|---|---|---|---|---|---|---|---|---|---|
| e3-engram-replay | 0.9004 | 100.00% | 13.16% | 11.84% | True | +86.84, 0 | True | True | True |
| e3-engram-matched | 0.9072 | 100.00% | 13.16% | 11.45% | True | +86.84, 0 | True | True | True |

## Secondary / controls (descriptive, not confirmatory)

| comparison | n | A | B | diff pp | cluster CI pp | McNemar p | direction |
|---|---|---|---|---|---|---|---|
| e3-engram-replay_vs_2l-p0__true | 4096 | 100.00% | 11.50% | +88.50 | [+87.55, +89.48] | 0 | gain |
| e3-engram-replay_vs_2l-p0__noisy_key | 4096 | 12.89% | 11.47% | +1.42 | [-0.07, +2.96] | 0.055162 | gain |
| e3-engram-replay_vs_2l-p0__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3-engram-replay_vs_2l-p0__shuffled_memory | 4096 | 13.16% | 11.50% | +1.66 | [+0.22, +3.08] | 0.026626 | gain |
| e3-engram-replay_vs_2l-p0__no_write | 4096 | 11.84% | 11.50% | +0.34 | [-0.24, +0.90] | 0.294814 | gain |
| e3-engram-replay_vs_2l-p1__true | 4096 | 100.00% | 11.38% | +88.62 | [+87.67, +89.60] | 0 | gain |
| e3-engram-replay_vs_2l-p1__noisy_key | 4096 | 12.89% | 11.52% | +1.37 | [-0.10, +2.90] | 0.064878 | gain |
| e3-engram-replay_vs_2l-p1__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3-engram-replay_vs_2l-p1__shuffled_memory | 4096 | 13.16% | 11.35% | +1.81 | [+0.39, +3.22] | 0.015705 | gain |
| e3-engram-replay_vs_2l-p1__no_write | 4096 | 11.84% | 11.45% | +0.39 | [-0.20, +0.93] | 0.220545 | gain |
| e3-engram-replay_vs_e3-engram-matched__true | 4096 | 100.00% | 100.00% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3-engram-replay_vs_e3-engram-matched__slow_only | 4096 | 12.18% | 11.40% | +0.78 | [+0.37, +1.17] | 0.000208 | gain |
| e3-engram-replay_vs_e3-engram-matched__fast_only | 4096 | 100.00% | 100.00% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3-engram-replay_vs_e3-engram-matched__noisy_key | 4096 | 12.89% | 12.89% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3-engram-replay_vs_e3-engram-matched__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3-engram-replay_vs_e3-engram-matched__shuffled_memory | 4096 | 13.16% | 13.16% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3-engram-replay_vs_e3-engram-matched__no_write | 4096 | 11.84% | 11.45% | +0.39 | [-0.02, +0.78] | 0.076369 | gain |
| 2l-p1_vs_2l-p0__true | 4096 | 11.38% | 11.50% | -0.12 | [-0.39, +0.12] | 0.458258 | loss |
| 2l-p0_true_vs_shuffled_memory | 4096 | 11.50% | 11.50% | +0.00 | [+0.00, +0.00] | 1 | tie |
| 2l-p0_true_vs_no_write | 4096 | 11.50% | 11.50% | +0.00 | [+0.00, +0.00] | 1 | tie |
| 2l-p0_true_vs_mask_key | 4096 | 11.50% | 11.47% | +0.02 | [-0.37, +0.44] | 1 | gain |
| 2l-p0_true_vs_noisy_key | 4096 | 11.50% | 11.47% | +0.02 | [-0.51, +0.56] | 1 | gain |
| 2l-p1_true_vs_shuffled_memory | 4096 | 11.38% | 11.35% | +0.02 | [+0.00, +0.07] | 1 | gain |
| 2l-p1_true_vs_no_write | 4096 | 11.38% | 11.45% | -0.07 | [-0.22, +0.05] | 0.453125 | loss |
| 2l-p1_true_vs_mask_key | 4096 | 11.38% | 11.47% | -0.10 | [-0.49, +0.27] | 0.712231 | loss |
| 2l-p1_true_vs_noisy_key | 4096 | 11.38% | 11.52% | -0.15 | [-0.71, +0.39] | 0.66595 | loss |
| e3-engram-replay_true_vs_shuffled_memory | 4096 | 100.00% | 13.16% | +86.84 | [+85.84, +87.84] | 0 | gain |
| e3-engram-replay_true_vs_no_write | 4096 | 100.00% | 11.84% | +88.16 | [+87.16, +89.16] | 0 | gain |
| e3-engram-replay_true_vs_mask_key | 4096 | 100.00% | 11.47% | +88.53 | [+87.57, +89.53] | 0 | gain |
| e3-engram-replay_true_vs_noisy_key | 4096 | 100.00% | 12.89% | +87.11 | [+85.99, +88.18] | 0 | gain |
| e3-engram-replay_true_vs_slow_only | 4096 | 100.00% | 12.18% | +87.82 | [+86.84, +88.82] | 0 | gain |
| e3-engram-replay_true_vs_fast_only | 4096 | 100.00% | 100.00% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3-engram-replay_true_vs_gateoff | 4096 | 100.00% | 11.84% | +88.16 | [+87.16, +89.16] | 0 | gain |
| e3-engram-matched_true_vs_shuffled_memory | 4096 | 100.00% | 13.16% | +86.84 | [+85.84, +87.84] | 0 | gain |
| e3-engram-matched_true_vs_no_write | 4096 | 100.00% | 11.45% | +88.55 | [+87.57, +89.55] | 0 | gain |
| e3-engram-matched_true_vs_mask_key | 4096 | 100.00% | 11.47% | +88.53 | [+87.57, +89.53] | 0 | gain |
| e3-engram-matched_true_vs_noisy_key | 4096 | 100.00% | 12.89% | +87.11 | [+85.99, +88.18] | 0 | gain |
| e3-engram-matched_true_vs_slow_only | 4096 | 100.00% | 11.40% | +88.60 | [+87.65, +89.58] | 0 | gain |
| e3-engram-matched_true_vs_fast_only | 4096 | 100.00% | 100.00% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3-engram-matched_true_vs_gateoff | 4096 | 100.00% | 11.45% | +88.55 | [+87.57, +89.55] | 0 | gain |

## Notes

- `slow_only_matched` (engram arms only) is a POST-HOC DIAGNOSTIC added after the fast run and before mid: slow-only readout direction rescaled to the fast readout amplitude (training constants unchanged; not pre-registered).
- The floor guard (`above_floor_2x_chance` / `informative_gain`, winner >= 25%) is a POST-HOC guard added after the fast run and before mid so that a formally significant difference between two arms that are both at the 12.5% chance floor is reported as uninformative, not as support.
- All constants (taskbed, engram geometry d_k 512 / k-WTA 16 / d_v 64, arms, budgets, endpoint, Holm m=4 family, learnability gate, verdict rules) were fixed in `plastic_8k_2l_e3.py` + `configs/plastic_8k_2l_e3.json` + `engram_replay_consolidation_protocol.md` before any fast/exploratory-mid training.
- No text data is used (no frozen ruler, no text NTP in the mix); the frozen v1/v2 task files are never opened; frozen v1 meta sha check (013f9f75d411f01f) is part of audit.
- Local only: no rental, no push, no subagents; chunked <=150 s slices with resume and >=20-30 s cooling; old parent modules/checkpoints untouched.

