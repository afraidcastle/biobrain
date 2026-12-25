# E3b stabilized engram replay (detach/freeze fast engram) — budget `mid` (card t_ec1f5139)

_created 2026-12-25T09:39:46Z - single seed 20261224 - 2L/8k skeleton - local only (fast); parent E3 refs read-only_

**Evidence class:** EXPLORATORY_MID_NOT_PREREGISTERED — 4,883 steps x 4,096 = 20,000,768 tokens, isolated snapshot, single seed 20261224; directional probe only, NOT pre-registered evidence.

## Verdict

- budget verdict: **mid**
- reading: **HARM_REMOVED_CONSOLIDATION_LOST**
- pre-registered fast learnability gate: **PASSED** (LEARNABLE_RUN_MID)
- retention guard [e3b-replay-detach]: **True** (true=1.0, fast_only=1.0, slow_only=0.125244, no_write=0.124268, mask=0.125244, shuffled=0.131592)
- retention guard [e3b-replay-frozen-fast]: **True** (true=1.0, fast_only=1.0, slow_only=0.128906, no_write=0.125488, mask=0.125244, shuffled=0.131592)
- retention guard [e3b-replay-signal]: **True** (true=1.0, fast_only=1.0, slow_only=0.148926, no_write=0.125488, mask=0.125244, shuffled=0.131592)
- reading detail: {"primary_core": "HARM_REMOVED_CONSOLIDATION_LOST", "secondary": {"e3b-replay-frozen-fast": "SECONDARY_e3b-replay-frozen-fast_HARM_REMOVED_CONSOLIDATION_LOST", "e3b-replay-signal": "SECONDARY_e3b-replay-signal_HARM_REMOVED_CONSOLIDATION_AT_FLOOR"}}

## Mechanism variants (which tensors are frozen/detached; 0 new parameters)

| arm | role | stop-gradient in slow readout | slow-term CE gradient reaches | slow-term CE gradient zero |
|---|---|---|---|---|
| e3b-replay-detach | PRIMARY confirmatory candidate | q (query key code) in slow readout feature; gate (content gate) in slow readout | slow_scale, w_out.weight | w_k, ln_k, ln_v, w_v, cleanup, gate_mlp, tok_emb/backbone, bank keys, bank values, W1 buffer, w2 |
| e3b-replay-frozen-fast | SECONDARY mechanism candidate | q (query key code) in slow readout feature; gate (content gate) in slow readout; w_out.weight in slow readout decode | slow_scale | w_k, ln_k, ln_v, w_v, cleanup, gate_mlp, w_out.weight, tok_emb/backbone, bank keys, bank values, W1 buffer, w2 |
| e3b-replay-signal | SECONDARY mechanism candidate | none (E3 coupling) | slow_scale, w_out.weight, gate_mlp, w_k, ln_k, tok_emb/backbone (same as E3), plus L_sep into w_k/ln_k/tok_emb | cleanup, ln_v, w_v |

- Inner replay (`_replay`) is inherited unchanged from E3 in every arm (targets detached; R=2 inner SGD steps on w2 only; bank keys/vals/occ/util bitwise unchanged, verified by tests + audit `replay_invariance`).
- E3 reference arms (`2l-p0`, `2l-p1`, `e3-engram-replay`, `e3-engram-matched`) are read-only E3 artifacts (sha256-verified).

## Task and mechanism

- synthetic associative recall identical to E3: 8 key->value pairs written in chunk 0 (single-token keys from 8 symbols, values uniform from 8 symbols, fresh mapping per episode); 8 queries in chunk 1 after a 241-token cross-boundary memory gap; chance top-1 = 0.125.
- fast engram bank: 32 slots, sparse key d_k=512 top-k=16 (support fraction 0.0312), value d_v=64, top-2 read, K=3 cleanup readout, content-feature gate; novelty alloc rule tau=0.5.
- slow consolidation: utility-weighted replay (utility = novelty at write), R=2 inner SGD steps lr=1.0 on per-episode low-rank adapter rank 16 over a fixed random basis (16x64 = 1024 floats/episode).
- matched-extra-token control (E3 ref): identical layer/params/capacity and replay steps, but replay targets a FIXED random key->value mapping (no content replay).

## Arms and efficiency

| arm | status | variant | replay | params | added | FLOPs/tok | train s | tok/s | peak VRAM MiB |
|---|---|---|---|---|---|---|---|---|---|
| 2l-p0 | REUSED_E3_REF_READ_ONLY | None | None | 6786816 | 0 | 13764096 | 96.34 | 207597.7 | 299.2 |
| 2l-p1 | REUSED_E3_REF_READ_ONLY | None | None | 7574800 | 787984 | 16254464 | 275.47 | 72605.9 | 631.8 |
| e3-engram-replay | REUSED_E3_REF_READ_ONLY | e3 | engram | 7066922 | 280106 | 13796808 | 233.05 | 85820.5 | 321.4 |
| e3-engram-matched | REUSED_E3_REF_READ_ONLY | e3 | random | 7066922 | 280106 | 13796808 | 281.91 | 70947.4 | 321.4 |
| e3b-replay-detach | NEW_E3B_ARM | detach | engram | 7066922 | 280106 | 13796808 | 190.7 | 104878.7 | 315.9 |
| e3b-replay-frozen-fast | NEW_E3B_ARM | frozen_fast | engram | 7066922 | 280106 | 13796808 | 180.03 | 111094.3 | 315.9 |
| e3b-replay-signal | NEW_E3B_ARM | signal | engram | 7066922 | 280106 | 13796808 | 167.59 | 119344.6 | 317.8 |

- efficiency accounting: added params 280106 (all E3b variants +0 vs E3) vs dense parent plastic 787984 (x2.81 fewer); added FLOPs/token 32712 ({'encode': 19200.0, 'read_cleanup': 12360.0, 'replay': 1152.0}) vs dense parent plastic 2490368 (ratio 0.0131); total FLOPs/token 13796808 vs dense parent 16254464.
- e3b-replay-signal adds the training-only separation anchor: +6256 analytic FLOPs/token (total 13803064); eval loss is CE only.
- state: fast bank capacity 2560 floats (active 8 slots 640), slow consolidated state 1024 floats/episode, fixed basis 8192 floats; dense parent fast state 32768 floats.

## Condition table (top-1 accuracy; chance 12.5%)

| arm | true | wrong_value | noisy_key | mask_key | shuffled_memory | random_write | no_write | slow_only | fast_only | gateoff | slow_only_matched |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2l-p0 | 12.33% | 12.08% | 12.04% | 11.89% | 12.33% | 12.33% | 12.33% | - | - | - | - |
| 2l-p1 | 12.08% | 12.11% | 12.01% | 12.06% | 12.08% | 12.08% | 12.04% | - | - | - | - |
| e3-engram-replay | 85.52% | 14.43% | 15.09% | 12.52% | 15.36% | 12.70% | 11.99% | 30.00% | 85.52% | 11.99% | 35.25% |
| e3-engram-matched | 100.00% | 12.08% | 12.89% | 12.52% | 13.16% | 13.06% | 12.62% | 12.60% | 100.00% | 12.62% | 12.52% |
| e3b-replay-detach | 100.00% | 12.08% | 12.89% | 12.52% | 13.16% | 13.06% | 12.43% | 12.52% | 100.00% | 12.43% | 98.66% |
| e3b-replay-frozen-fast | 100.00% | 12.08% | 12.89% | 12.52% | 13.16% | 13.06% | 12.55% | 12.89% | 100.00% | 12.55% | 97.97% |
| e3b-replay-signal | 100.00% | 12.08% | 12.89% | 12.52% | 13.16% | 13.06% | 12.55% | 14.89% | 100.00% | 12.55% | 47.31% |

## Key-separation diagnostics (mean pairwise cosine of write/bank keys; new arms only; E3 refs predate this diagnostic)

| arm | write_key_pair_cos (dense pre-top-k) | bank_key_pair_cos (post-top-k occupied) | write_novelty | write_max_sim_pre | read_s_max | slow_scale |
|---|---|---|---|---|---|---|
| 2l-p0 | - | - | - | - | - | - |
| 2l-p1 | - | - | - | - | - | - |
| e3-engram-replay | - | - | 0.575595 | 0.424405 | 0.905539 | 1.155166 |
| e3-engram-matched | - | - | 0.978875 | 0.021125 | 0.991344 | 0.041665 |
| e3b-replay-detach | 0.120443 | 0.007461 | 0.98111 | 0.01889 | 0.988153 | 0.234267 |
| e3b-replay-frozen-fast | 0.142968 | 0.009352 | 0.975361 | 0.024639 | 0.98284 | 0.288539 |
| e3b-replay-signal | 3e-06 | 0.0 | 1.0 | 0.0 | 0.98625 | 1.190986 |

## Co-primary family — primary arm `e3b-replay-detach` (Holm m=2; cleared iff diff>0, both CIs exclude 0, Holm p<.05; informative gain additionally requires winner >= 2x chance = 25%)

| comparison | condition | n | A | B | diff pp | cluster CI pp | task CI pp | McNemar p | Holm p | cleared | above floor | informative |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e3b-replay-detach_vs_e3-engram-replay | true | 4096 | 100.00% | 85.52% | +14.48 | [+13.89, +15.06] | [+13.40, +15.55] | 0 | 0 | **True** | True | True |
| e3b-replay-detach_vs_e3-engram-matched | slow_only | 4096 | 12.52% | 12.60% | -0.07 | [-0.59, +0.44] | [-0.64, +0.46] | 0.862403 | 0.862403 | **False** | False | False |

## Secondary/exploratory family — arm `e3b-replay-frozen-fast` (Holm m=2; cleared iff diff>0, both CIs exclude 0, Holm p<.05; informative gain additionally requires winner >= 2x chance = 25%)

| comparison | condition | n | A | B | diff pp | cluster CI pp | task CI pp | McNemar p | Holm p | cleared | above floor | informative |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e3b-replay-frozen-fast_vs_e3-engram-replay | true | 4096 | 100.00% | 85.52% | +14.48 | [+13.89, +15.06] | [+13.40, +15.55] | 0 | 0 | **True** | True | True |
| e3b-replay-frozen-fast_vs_e3-engram-matched | slow_only | 4096 | 12.89% | 12.60% | +0.29 | [-0.39, +1.00] | [-0.44, +1.02] | 0.477752 | 0.477752 | **False** | False | False |

## Secondary/exploratory family — arm `e3b-replay-signal` (Holm m=2; cleared iff diff>0, both CIs exclude 0, Holm p<.05; informative gain additionally requires winner >= 2x chance = 25%)

| comparison | condition | n | A | B | diff pp | cluster CI pp | task CI pp | McNemar p | Holm p | cleared | above floor | informative |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e3b-replay-signal_vs_e3-engram-replay | true | 4096 | 100.00% | 85.52% | +14.48 | [+13.89, +15.06] | [+13.40, +15.55] | 0 | 0 | **True** | True | True |
| e3b-replay-signal_vs_e3-engram-matched | slow_only | 4096 | 14.89% | 12.60% | +2.29 | [+1.64, +2.98] | [+1.66, +2.95] | 0 | 0 | **True** | False | False |

## Learnability gate (pre-registered; new arms)

| arm | tail CE | true | shuffled | no_write | crit i | true vs shuffled (diff pp, p) | crit ii | crit iii | learnable |
|---|---|---|---|---|---|---|---|---|---|
| e3b-replay-detach | 0.8169 | 100.00% | 13.16% | 12.43% | True | +86.84, 0 | True | True | True |
| e3b-replay-frozen-fast | 0.8153 | 100.00% | 13.16% | 12.55% | True | +86.84, 0 | True | True | True |
| e3b-replay-signal | 0.8391 | 100.00% | 13.16% | 12.55% | True | +86.84, 0 | True | True | True |

- plain no-state E3 ref `2l-p0` true top-1: 0.123291 (crit iv at floor <= 20%: True)

## Retention guard (per new arm, pre-registered)

| arm | true | fast_only | slow_only | no_write | mask_key | noisy_key | shuffled | true>shuffled p | slow vs fast_only no-harm | gate selectivity | healthy |
|---|---|---|---|---|---|---|---|---|---|---|---|
| e3b-replay-detach | 100.00% | 100.00% | 12.52% | 12.43% | 12.52% | 12.89% | 13.16% | 0 | True | True | **True** |
| e3b-replay-frozen-fast | 100.00% | 100.00% | 12.89% | 12.55% | 12.52% | 12.89% | 13.16% | 0 | True | True | **True** |
| e3b-replay-signal | 100.00% | 100.00% | 14.89% | 12.55% | 12.52% | 12.89% | 13.16% | 0 | True | True | **True** |

## Secondary / controls (descriptive, not confirmatory)

| comparison | n | A | B | diff pp | cluster CI pp | McNemar p | direction |
|---|---|---|---|---|---|---|---|
| e3b-replay-detach_vs_2l-p0__true | 4096 | 100.00% | 12.33% | +87.67 | [+86.69, +88.60] | 0 | gain |
| e3b-replay-detach_vs_2l-p0__noisy_key | 4096 | 12.89% | 12.04% | +0.85 | [-0.59, +2.32] | 0.253603 | gain |
| e3b-replay-detach_vs_2l-p0__mask_key | 4096 | 12.52% | 11.89% | +0.63 | [-0.95, +2.20] | 0.42921 | gain |
| e3b-replay-detach_vs_2l-p0__shuffled_memory | 4096 | 13.16% | 12.33% | +0.83 | [-0.54, +2.17] | 0.272916 | gain |
| e3b-replay-detach_vs_2l-p0__no_write | 4096 | 12.43% | 12.33% | +0.10 | [-1.32, +1.51] | 0.924651 | gain |
| e3b-replay-detach_vs_2l-p1__true | 4096 | 100.00% | 12.08% | +87.92 | [+86.89, +88.89] | 0 | gain |
| e3b-replay-detach_vs_2l-p1__noisy_key | 4096 | 12.89% | 12.01% | +0.88 | [-0.64, +2.39] | 0.245417 | gain |
| e3b-replay-detach_vs_2l-p1__mask_key | 4096 | 12.52% | 12.06% | +0.46 | [-1.05, +1.95] | 0.570581 | gain |
| e3b-replay-detach_vs_2l-p1__shuffled_memory | 4096 | 13.16% | 12.08% | +1.07 | [-0.34, +2.49] | 0.151267 | gain |
| e3b-replay-detach_vs_2l-p1__no_write | 4096 | 12.43% | 12.04% | +0.39 | [-1.10, +1.85] | 0.632888 | gain |
| e3b-replay-detach_vs_e3-engram-replay__true | 4096 | 100.00% | 85.52% | +14.48 | [+13.89, +15.06] | 0 | gain |
| e3b-replay-detach_vs_e3-engram-replay__slow_only | 4096 | 12.52% | 30.00% | -17.48 | [-18.90, -16.06] | 0 | loss |
| e3b-replay-detach_vs_e3-engram-replay__noisy_key | 4096 | 12.89% | 15.09% | -2.20 | [-2.83, -1.56] | 0 | loss |
| e3b-replay-detach_vs_e3-engram-replay__mask_key | 4096 | 12.52% | 12.52% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3b-replay-detach_vs_e3-engram-replay__shuffled_memory | 4096 | 13.16% | 15.36% | -2.20 | [-2.86, -1.51] | 0 | loss |
| e3b-replay-detach_vs_e3-engram-replay__no_write | 4096 | 12.43% | 11.99% | +0.44 | [+0.00, +0.88] | 0.07255 | gain |
| e3b-replay-detach_vs_e3-engram-matched__true | 4096 | 100.00% | 100.00% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3b-replay-detach_vs_e3-engram-matched__slow_only | 4096 | 12.52% | 12.60% | -0.07 | [-0.59, +0.44] | 0.862403 | loss |
| e3b-replay-detach_vs_e3-engram-matched__fast_only | 4096 | 100.00% | 100.00% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3b-replay-detach_vs_e3-engram-matched__noisy_key | 4096 | 12.89% | 12.89% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3b-replay-detach_vs_e3-engram-matched__mask_key | 4096 | 12.52% | 12.52% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3b-replay-detach_vs_e3-engram-matched__shuffled_memory | 4096 | 13.16% | 13.16% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3b-replay-detach_vs_e3-engram-matched__no_write | 4096 | 12.43% | 12.62% | -0.20 | [-0.71, +0.32] | 0.542507 | loss |
| e3b-replay-frozen-fast_vs_2l-p0__true | 4096 | 100.00% | 12.33% | +87.67 | [+86.69, +88.60] | 0 | gain |
| e3b-replay-frozen-fast_vs_2l-p0__noisy_key | 4096 | 12.89% | 12.04% | +0.85 | [-0.59, +2.32] | 0.253603 | gain |
| e3b-replay-frozen-fast_vs_2l-p0__mask_key | 4096 | 12.52% | 11.89% | +0.63 | [-0.95, +2.20] | 0.42921 | gain |
| e3b-replay-frozen-fast_vs_2l-p0__shuffled_memory | 4096 | 13.16% | 12.33% | +0.83 | [-0.54, +2.17] | 0.272916 | gain |
| e3b-replay-frozen-fast_vs_2l-p0__no_write | 4096 | 12.55% | 12.33% | +0.22 | [-1.20, +1.64] | 0.799213 | gain |
| e3b-replay-frozen-fast_vs_2l-p1__true | 4096 | 100.00% | 12.08% | +87.92 | [+86.89, +88.89] | 0 | gain |
| e3b-replay-frozen-fast_vs_2l-p1__noisy_key | 4096 | 12.89% | 12.01% | +0.88 | [-0.64, +2.39] | 0.245417 | gain |
| e3b-replay-frozen-fast_vs_2l-p1__mask_key | 4096 | 12.52% | 12.06% | +0.46 | [-1.05, +1.95] | 0.570581 | gain |
| e3b-replay-frozen-fast_vs_2l-p1__shuffled_memory | 4096 | 13.16% | 12.08% | +1.07 | [-0.34, +2.49] | 0.151267 | gain |
| e3b-replay-frozen-fast_vs_2l-p1__no_write | 4096 | 12.55% | 12.04% | +0.51 | [-0.98, +1.95] | 0.521433 | gain |
| e3b-replay-frozen-fast_vs_e3-engram-replay__true | 4096 | 100.00% | 85.52% | +14.48 | [+13.89, +15.06] | 0 | gain |
| e3b-replay-frozen-fast_vs_e3-engram-replay__slow_only | 4096 | 12.89% | 30.00% | -17.11 | [-18.58, -15.67] | 0 | loss |
| e3b-replay-frozen-fast_vs_e3-engram-replay__noisy_key | 4096 | 12.89% | 15.09% | -2.20 | [-2.83, -1.56] | 0 | loss |
| e3b-replay-frozen-fast_vs_e3-engram-replay__mask_key | 4096 | 12.52% | 12.52% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3b-replay-frozen-fast_vs_e3-engram-replay__shuffled_memory | 4096 | 13.16% | 15.36% | -2.20 | [-2.86, -1.51] | 0 | loss |
| e3b-replay-frozen-fast_vs_e3-engram-replay__no_write | 4096 | 12.55% | 11.99% | +0.56 | [-0.05, +1.22] | 0.122352 | gain |
| e3b-replay-frozen-fast_vs_e3-engram-matched__true | 4096 | 100.00% | 100.00% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3b-replay-frozen-fast_vs_e3-engram-matched__slow_only | 4096 | 12.89% | 12.60% | +0.29 | [-0.39, +1.00] | 0.477752 | gain |
| e3b-replay-frozen-fast_vs_e3-engram-matched__fast_only | 4096 | 100.00% | 100.00% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3b-replay-frozen-fast_vs_e3-engram-matched__noisy_key | 4096 | 12.89% | 12.89% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3b-replay-frozen-fast_vs_e3-engram-matched__mask_key | 4096 | 12.52% | 12.52% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3b-replay-frozen-fast_vs_e3-engram-matched__shuffled_memory | 4096 | 13.16% | 13.16% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3b-replay-frozen-fast_vs_e3-engram-matched__no_write | 4096 | 12.55% | 12.62% | -0.07 | [-0.76, +0.64] | 0.895345 | loss |
| e3b-replay-signal_vs_2l-p0__true | 4096 | 100.00% | 12.33% | +87.67 | [+86.69, +88.60] | 0 | gain |
| e3b-replay-signal_vs_2l-p0__noisy_key | 4096 | 12.89% | 12.04% | +0.85 | [-0.59, +2.32] | 0.253603 | gain |
| e3b-replay-signal_vs_2l-p0__mask_key | 4096 | 12.52% | 11.89% | +0.63 | [-0.95, +2.20] | 0.42921 | gain |
| e3b-replay-signal_vs_2l-p0__shuffled_memory | 4096 | 13.16% | 12.33% | +0.83 | [-0.54, +2.17] | 0.272916 | gain |
| e3b-replay-signal_vs_2l-p0__no_write | 4096 | 12.55% | 12.33% | +0.22 | [-1.25, +1.69] | 0.802129 | gain |
| e3b-replay-signal_vs_2l-p1__true | 4096 | 100.00% | 12.08% | +87.92 | [+86.89, +88.89] | 0 | gain |
| e3b-replay-signal_vs_2l-p1__noisy_key | 4096 | 12.89% | 12.01% | +0.88 | [-0.64, +2.39] | 0.245417 | gain |
| e3b-replay-signal_vs_2l-p1__mask_key | 4096 | 12.52% | 12.06% | +0.46 | [-1.05, +1.95] | 0.570581 | gain |
| e3b-replay-signal_vs_2l-p1__shuffled_memory | 4096 | 13.16% | 12.08% | +1.07 | [-0.34, +2.49] | 0.151267 | gain |
| e3b-replay-signal_vs_2l-p1__no_write | 4096 | 12.55% | 12.04% | +0.51 | [-1.00, +2.00] | 0.528139 | gain |
| e3b-replay-signal_vs_e3-engram-replay__true | 4096 | 100.00% | 85.52% | +14.48 | [+13.89, +15.06] | 0 | gain |
| e3b-replay-signal_vs_e3-engram-replay__slow_only | 4096 | 14.89% | 30.00% | -15.11 | [-16.41, -13.84] | 0 | loss |
| e3b-replay-signal_vs_e3-engram-replay__noisy_key | 4096 | 12.89% | 15.09% | -2.20 | [-2.83, -1.56] | 0 | loss |
| e3b-replay-signal_vs_e3-engram-replay__mask_key | 4096 | 12.52% | 12.52% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3b-replay-signal_vs_e3-engram-replay__shuffled_memory | 4096 | 13.16% | 15.36% | -2.20 | [-2.86, -1.51] | 0 | loss |
| e3b-replay-signal_vs_e3-engram-replay__no_write | 4096 | 12.55% | 11.99% | +0.56 | [+0.12, +1.00] | 0.016509 | gain |
| e3b-replay-signal_vs_e3-engram-matched__true | 4096 | 100.00% | 100.00% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3b-replay-signal_vs_e3-engram-matched__slow_only | 4096 | 14.89% | 12.60% | +2.29 | [+1.64, +2.98] | 0 | gain |
| e3b-replay-signal_vs_e3-engram-matched__fast_only | 4096 | 100.00% | 100.00% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3b-replay-signal_vs_e3-engram-matched__noisy_key | 4096 | 12.89% | 12.89% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3b-replay-signal_vs_e3-engram-matched__mask_key | 4096 | 12.52% | 12.52% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3b-replay-signal_vs_e3-engram-matched__shuffled_memory | 4096 | 13.16% | 13.16% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3b-replay-signal_vs_e3-engram-matched__no_write | 4096 | 12.55% | 12.62% | -0.07 | [-0.54, +0.39] | 0.84537 | loss |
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
| e3b-replay-detach_true_vs_shuffled_memory | 4096 | 100.00% | 13.16% | +86.84 | [+85.84, +87.84] | 0 | gain |
| e3b-replay-detach_true_vs_no_write | 4096 | 100.00% | 12.43% | +87.57 | [+86.57, +88.55] | 0 | gain |
| e3b-replay-detach_true_vs_mask_key | 4096 | 100.00% | 12.52% | +87.48 | [+86.43, +88.48] | 0 | gain |
| e3b-replay-detach_true_vs_noisy_key | 4096 | 100.00% | 12.89% | +87.11 | [+85.99, +88.18] | 0 | gain |
| e3b-replay-detach_true_vs_slow_only | 4096 | 100.00% | 12.52% | +87.48 | [+86.47, +88.45] | 0 | gain |
| e3b-replay-detach_true_vs_fast_only | 4096 | 100.00% | 100.00% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3b-replay-detach_true_vs_gateoff | 4096 | 100.00% | 12.43% | +87.57 | [+86.57, +88.55] | 0 | gain |
| e3b-replay-frozen-fast_true_vs_shuffled_memory | 4096 | 100.00% | 13.16% | +86.84 | [+85.84, +87.84] | 0 | gain |
| e3b-replay-frozen-fast_true_vs_no_write | 4096 | 100.00% | 12.55% | +87.45 | [+86.47, +88.43] | 0 | gain |
| e3b-replay-frozen-fast_true_vs_mask_key | 4096 | 100.00% | 12.52% | +87.48 | [+86.43, +88.48] | 0 | gain |
| e3b-replay-frozen-fast_true_vs_noisy_key | 4096 | 100.00% | 12.89% | +87.11 | [+85.99, +88.18] | 0 | gain |
| e3b-replay-frozen-fast_true_vs_slow_only | 4096 | 100.00% | 12.89% | +87.11 | [+86.08, +88.11] | 0 | gain |
| e3b-replay-frozen-fast_true_vs_fast_only | 4096 | 100.00% | 100.00% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3b-replay-frozen-fast_true_vs_gateoff | 4096 | 100.00% | 12.55% | +87.45 | [+86.47, +88.43] | 0 | gain |
| e3b-replay-signal_true_vs_shuffled_memory | 4096 | 100.00% | 13.16% | +86.84 | [+85.84, +87.84] | 0 | gain |
| e3b-replay-signal_true_vs_no_write | 4096 | 100.00% | 12.55% | +87.45 | [+86.43, +88.45] | 0 | gain |
| e3b-replay-signal_true_vs_mask_key | 4096 | 100.00% | 12.52% | +87.48 | [+86.43, +88.48] | 0 | gain |
| e3b-replay-signal_true_vs_noisy_key | 4096 | 100.00% | 12.89% | +87.11 | [+85.99, +88.18] | 0 | gain |
| e3b-replay-signal_true_vs_slow_only | 4096 | 100.00% | 14.89% | +85.11 | [+84.08, +86.13] | 0 | gain |
| e3b-replay-signal_true_vs_fast_only | 4096 | 100.00% | 100.00% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3b-replay-signal_true_vs_gateoff | 4096 | 100.00% | 12.55% | +87.45 | [+86.43, +88.45] | 0 | gain |

## Notes

- `slow_only_matched` (engram arms only) is the E3 post-hoc diagnostic carried over: slow-only readout direction rescaled to the fast readout amplitude (training unaffected).
- The floor guard (`above_floor_2x_chance` / `informative_gain`, winner >= 25%) is carried over from E3; a formally cleared comparison between two floor-level arms is reported as uninformative, not as support.
- All E3b constants (three variants with exact frozen/detached tensors, taskbed, engram geometry, arms, budgets, co-primary endpoints, Holm m=2 families, learnability gate, verdict rules) were fixed in `plastic_8k_2l_e3b.py` + `configs/plastic_8k_2l_e3b.json` + `plastic_8k_2l_e3b_protocol.md` before any fast or exploratory-mid training.
- E3 reference arms and their eval JSONs are read-only (sha256 verified in `ref_check`); E3 parent module/config/protocol hashes were verified unchanged in audit.
- No text data is used (no frozen ruler, no text NTP in the mix); frozen v1/v2 task files are never opened; frozen v1 meta sha check (013f9f75d411f01f) is part of audit.
- Fast is a 300-step smoke/learnability gate only (NOT semantic evidence); exploratory mid (if run) is 4,883 steps = 20,000,768 tokens in an isolated snapshot, single seed, NOT pre-registered evidence.

