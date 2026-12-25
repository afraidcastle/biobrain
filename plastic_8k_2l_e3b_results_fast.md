# E3b stabilized engram replay (detach/freeze fast engram) — budget `fast` (card t_ec1f5139)

_created 2026-12-25T09:23:50Z - single seed 20261224 - 2L/8k skeleton - local only (fast); parent E3 refs read-only_

**Evidence class:** FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE — 300 steps x 4,096 = 1,228,800 tokens (0.17 tok/param, far below any capability budget); plumbing/learnability smoke only, NOT semantic evidence about the engram stabilization arms.

## Verdict

- budget verdict: **fast**
- reading: **LEARNABLE_RUN_MID**
- pre-registered fast learnability gate: **PASSED** (LEARNABLE_RUN_MID)
- retention guard [e3b-replay-detach]: **True** (true=1.0, fast_only=1.0, slow_only=0.124268, no_write=0.121582, mask=0.114746, shuffled=0.131592)
- retention guard [e3b-replay-frozen-fast]: **True** (true=1.0, fast_only=1.0, slow_only=0.119385, no_write=0.117432, mask=0.114746, shuffled=0.131592)
- retention guard [e3b-replay-signal]: **True** (true=1.0, fast_only=1.0, slow_only=0.115234, no_write=0.115234, mask=0.114746, shuffled=0.131592)
- reading detail: {"primary": "not read at fast (fast is a 1.23M-token smoke; the E3 fast reference replay arm is already at 100%)", "secondary": {"e3b-replay-frozen-fast": "not read at fast", "e3b-replay-signal": "not read at fast"}}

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
| 2l-p0 | REUSED_E3_REF_READ_ONLY | None | None | 6786816 | 0 | 13764096 | 6.97 | 176266.4 | 299.2 |
| 2l-p1 | REUSED_E3_REF_READ_ONLY | None | None | 7574800 | 787984 | 16254464 | 20.99 | 58529.6 | 635.8 |
| e3-engram-replay | REUSED_E3_REF_READ_ONLY | e3 | engram | 7066922 | 280106 | 13796808 | 23.02 | 53378.0 | 322.6 |
| e3-engram-matched | REUSED_E3_REF_READ_ONLY | e3 | random | 7066922 | 280106 | 13796808 | 23.05 | 53307.2 | 322.6 |
| e3b-replay-detach | NEW_E3B_ARM | detach | engram | 7066922 | 280106 | 13796808 | 19.93 | 61641.2 | 322.1 |
| e3b-replay-frozen-fast | NEW_E3B_ARM | frozen_fast | engram | 7066922 | 280106 | 13796808 | 20.34 | 60424.1 | 322.1 |
| e3b-replay-signal | NEW_E3B_ARM | signal | engram | 7066922 | 280106 | 13796808 | 21.06 | 58334.7 | 323.9 |

- efficiency accounting: added params 280106 (all E3b variants +0 vs E3) vs dense parent plastic 787984 (x2.81 fewer); added FLOPs/token 32712 ({'encode': 19200.0, 'read_cleanup': 12360.0, 'replay': 1152.0}) vs dense parent plastic 2490368 (ratio 0.0131); total FLOPs/token 13796808 vs dense parent 16254464.
- e3b-replay-signal adds the training-only separation anchor: +6256 analytic FLOPs/token (total 13803064); eval loss is CE only.
- state: fast bank capacity 2560 floats (active 8 slots 640), slow consolidated state 1024 floats/episode, fixed basis 8192 floats; dense parent fast state 32768 floats.

## Condition table (top-1 accuracy; chance 12.5%)

| arm | true | wrong_value | noisy_key | mask_key | shuffled_memory | random_write | no_write | slow_only | fast_only | gateoff | slow_only_matched |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2l-p0 | 11.50% | 11.62% | 11.47% | 11.47% | 11.50% | 11.50% | 11.50% | - | - | - | - |
| 2l-p1 | 11.38% | 11.60% | 11.52% | 11.47% | 11.35% | 11.38% | 11.45% | - | - | - | - |
| e3-engram-replay | 100.00% | 12.08% | 12.89% | 11.47% | 13.16% | 13.06% | 11.84% | 12.18% | 100.00% | 11.84% | 80.91% |
| e3-engram-matched | 100.00% | 12.08% | 12.89% | 11.47% | 13.16% | 13.06% | 11.45% | 11.40% | 100.00% | 11.45% | 12.52% |
| e3b-replay-detach | 100.00% | 12.08% | 12.89% | 11.47% | 13.16% | 13.06% | 12.16% | 12.43% | 100.00% | 12.16% | 97.80% |
| e3b-replay-frozen-fast | 100.00% | 12.08% | 12.89% | 11.47% | 13.16% | 13.06% | 11.74% | 11.94% | 100.00% | 11.74% | 98.34% |
| e3b-replay-signal | 100.00% | 12.08% | 12.89% | 11.47% | 13.16% | 13.06% | 11.52% | 11.52% | 100.00% | 11.52% | 90.53% |

## Key-separation diagnostics (mean pairwise cosine of write/bank keys; new arms only; E3 refs predate this diagnostic)

| arm | write_key_pair_cos (dense pre-top-k) | bank_key_pair_cos (post-top-k occupied) | write_novelty | write_max_sim_pre | read_s_max | slow_scale |
|---|---|---|---|---|---|---|
| 2l-p0 | - | - | - | - | - | - |
| 2l-p1 | - | - | - | - | - | - |
| e3-engram-replay | - | - | 0.989271 | 0.010729 | 0.999015 | 0.176133 |
| e3-engram-matched | - | - | 0.994584 | 0.005416 | 0.999226 | 0.092328 |
| e3b-replay-detach | 0.682808 | 0.000862 | 0.996982 | 0.003018 | 0.999202 | 0.169808 |
| e3b-replay-frozen-fast | 0.650328 | 0.00045 | 0.998426 | 0.001574 | 0.999228 | 0.169546 |
| e3b-replay-signal | 0.000372 | 0.0 | 1.0 | 0.0 | 0.999084 | 0.169546 |

## Co-primary family — primary arm `e3b-replay-detach` (Holm m=2; cleared iff diff>0, both CIs exclude 0, Holm p<.05; informative gain additionally requires winner >= 2x chance = 25%)

| comparison | condition | n | A | B | diff pp | cluster CI pp | task CI pp | McNemar p | Holm p | cleared | above floor | informative |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e3b-replay-detach_vs_e3-engram-replay | true | 4096 | 100.00% | 100.00% | +0.00 | [+0.00, +0.00] | [+0.00, +0.00] | 1 | 1 | **False** | True | False |
| e3b-replay-detach_vs_e3-engram-matched | slow_only | 4096 | 12.43% | 11.40% | +1.03 | [+0.15, +1.93] | [+0.15, +1.95] | 0.028269 | 0.056538 | **False** | False | False |

## Secondary/exploratory family — arm `e3b-replay-frozen-fast` (Holm m=2; cleared iff diff>0, both CIs exclude 0, Holm p<.05; informative gain additionally requires winner >= 2x chance = 25%)

| comparison | condition | n | A | B | diff pp | cluster CI pp | task CI pp | McNemar p | Holm p | cleared | above floor | informative |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e3b-replay-frozen-fast_vs_e3-engram-replay | true | 4096 | 100.00% | 100.00% | +0.00 | [+0.00, +0.00] | [+0.00, +0.00] | 1 | 1 | **False** | True | False |
| e3b-replay-frozen-fast_vs_e3-engram-matched | slow_only | 4096 | 11.94% | 11.40% | +0.54 | [-0.12, +1.22] | [-0.15, +1.27] | 0.143245 | 0.28649 | **False** | False | False |

## Secondary/exploratory family — arm `e3b-replay-signal` (Holm m=2; cleared iff diff>0, both CIs exclude 0, Holm p<.05; informative gain additionally requires winner >= 2x chance = 25%)

| comparison | condition | n | A | B | diff pp | cluster CI pp | task CI pp | McNemar p | Holm p | cleared | above floor | informative |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e3b-replay-signal_vs_e3-engram-replay | true | 4096 | 100.00% | 100.00% | +0.00 | [+0.00, +0.00] | [+0.00, +0.00] | 1 | 1 | **False** | True | False |
| e3b-replay-signal_vs_e3-engram-matched | slow_only | 4096 | 11.52% | 11.40% | +0.12 | [-0.41, +0.64] | [-0.41, +0.64] | 0.714026 | 1 | **False** | False | False |

## Learnability gate (pre-registered; new arms)

| arm | tail CE | true | shuffled | no_write | crit i | true vs shuffled (diff pp, p) | crit ii | crit iii | learnable |
|---|---|---|---|---|---|---|---|---|---|
| e3b-replay-detach | 0.9019 | 100.00% | 13.16% | 12.16% | True | +86.84, 0 | True | True | True |
| e3b-replay-frozen-fast | 0.901 | 100.00% | 13.16% | 11.74% | True | +86.84, 0 | True | True | True |
| e3b-replay-signal | 0.9012 | 100.00% | 13.16% | 11.52% | True | +86.84, 0 | True | True | True |

- plain no-state E3 ref `2l-p0` true top-1: 0.11499 (crit iv at floor <= 20%: True)

## Retention guard (per new arm, pre-registered)

| arm | true | fast_only | slow_only | no_write | mask_key | noisy_key | shuffled | true>shuffled p | slow vs fast_only no-harm | gate selectivity | healthy |
|---|---|---|---|---|---|---|---|---|---|---|---|
| e3b-replay-detach | 100.00% | 100.00% | 12.43% | 12.16% | 11.47% | 12.89% | 13.16% | 0 | True | True | **True** |
| e3b-replay-frozen-fast | 100.00% | 100.00% | 11.94% | 11.74% | 11.47% | 12.89% | 13.16% | 0 | True | True | **True** |
| e3b-replay-signal | 100.00% | 100.00% | 11.52% | 11.52% | 11.47% | 12.89% | 13.16% | 0 | True | True | **True** |

## Secondary / controls (descriptive, not confirmatory)

| comparison | n | A | B | diff pp | cluster CI pp | McNemar p | direction |
|---|---|---|---|---|---|---|---|
| e3b-replay-detach_vs_2l-p0__true | 4096 | 100.00% | 11.50% | +88.50 | [+87.55, +89.48] | 0 | gain |
| e3b-replay-detach_vs_2l-p0__noisy_key | 4096 | 12.89% | 11.47% | +1.42 | [-0.07, +2.96] | 0.055162 | gain |
| e3b-replay-detach_vs_2l-p0__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3b-replay-detach_vs_2l-p0__shuffled_memory | 4096 | 13.16% | 11.50% | +1.66 | [+0.22, +3.08] | 0.026626 | gain |
| e3b-replay-detach_vs_2l-p0__no_write | 4096 | 12.16% | 11.50% | +0.66 | [-0.24, +1.59] | 0.181628 | gain |
| e3b-replay-detach_vs_2l-p1__true | 4096 | 100.00% | 11.38% | +88.62 | [+87.67, +89.60] | 0 | gain |
| e3b-replay-detach_vs_2l-p1__noisy_key | 4096 | 12.89% | 11.52% | +1.37 | [-0.10, +2.90] | 0.064878 | gain |
| e3b-replay-detach_vs_2l-p1__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3b-replay-detach_vs_2l-p1__shuffled_memory | 4096 | 13.16% | 11.35% | +1.81 | [+0.39, +3.22] | 0.015705 | gain |
| e3b-replay-detach_vs_2l-p1__no_write | 4096 | 12.16% | 11.45% | +0.71 | [-0.20, +1.64] | 0.148103 | gain |
| e3b-replay-detach_vs_e3-engram-replay__true | 4096 | 100.00% | 100.00% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3b-replay-detach_vs_e3-engram-replay__slow_only | 4096 | 12.43% | 12.18% | +0.24 | [-0.54, +1.10] | 0.602193 | gain |
| e3b-replay-detach_vs_e3-engram-replay__noisy_key | 4096 | 12.89% | 12.89% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3b-replay-detach_vs_e3-engram-replay__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3b-replay-detach_vs_e3-engram-replay__shuffled_memory | 4096 | 13.16% | 13.16% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3b-replay-detach_vs_e3-engram-replay__no_write | 4096 | 12.16% | 11.84% | +0.32 | [-0.49, +1.15] | 0.492071 | gain |
| e3b-replay-detach_vs_e3-engram-matched__true | 4096 | 100.00% | 100.00% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3b-replay-detach_vs_e3-engram-matched__slow_only | 4096 | 12.43% | 11.40% | +1.03 | [+0.15, +1.93] | 0.028269 | gain |
| e3b-replay-detach_vs_e3-engram-matched__fast_only | 4096 | 100.00% | 100.00% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3b-replay-detach_vs_e3-engram-matched__noisy_key | 4096 | 12.89% | 12.89% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3b-replay-detach_vs_e3-engram-matched__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3b-replay-detach_vs_e3-engram-matched__shuffled_memory | 4096 | 13.16% | 13.16% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3b-replay-detach_vs_e3-engram-matched__no_write | 4096 | 12.16% | 11.45% | +0.71 | [-0.17, +1.59] | 0.137145 | gain |
| e3b-replay-frozen-fast_vs_2l-p0__true | 4096 | 100.00% | 11.50% | +88.50 | [+87.55, +89.48] | 0 | gain |
| e3b-replay-frozen-fast_vs_2l-p0__noisy_key | 4096 | 12.89% | 11.47% | +1.42 | [-0.07, +2.96] | 0.055162 | gain |
| e3b-replay-frozen-fast_vs_2l-p0__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3b-replay-frozen-fast_vs_2l-p0__shuffled_memory | 4096 | 13.16% | 11.50% | +1.66 | [+0.22, +3.08] | 0.026626 | gain |
| e3b-replay-frozen-fast_vs_2l-p0__no_write | 4096 | 11.74% | 11.50% | +0.24 | [-0.46, +0.95] | 0.567749 | gain |
| e3b-replay-frozen-fast_vs_2l-p1__true | 4096 | 100.00% | 11.38% | +88.62 | [+87.67, +89.60] | 0 | gain |
| e3b-replay-frozen-fast_vs_2l-p1__noisy_key | 4096 | 12.89% | 11.52% | +1.37 | [-0.10, +2.90] | 0.064878 | gain |
| e3b-replay-frozen-fast_vs_2l-p1__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3b-replay-frozen-fast_vs_2l-p1__shuffled_memory | 4096 | 13.16% | 11.35% | +1.81 | [+0.39, +3.22] | 0.015705 | gain |
| e3b-replay-frozen-fast_vs_2l-p1__no_write | 4096 | 11.74% | 11.45% | +0.29 | [-0.39, +1.00] | 0.479577 | gain |
| e3b-replay-frozen-fast_vs_e3-engram-replay__true | 4096 | 100.00% | 100.00% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3b-replay-frozen-fast_vs_e3-engram-replay__slow_only | 4096 | 11.94% | 12.18% | -0.24 | [-0.85, +0.39] | 0.484957 | loss |
| e3b-replay-frozen-fast_vs_e3-engram-replay__noisy_key | 4096 | 12.89% | 12.89% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3b-replay-frozen-fast_vs_e3-engram-replay__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3b-replay-frozen-fast_vs_e3-engram-replay__shuffled_memory | 4096 | 13.16% | 13.16% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3b-replay-frozen-fast_vs_e3-engram-replay__no_write | 4096 | 11.74% | 11.84% | -0.10 | [-0.71, +0.51] | 0.817046 | loss |
| e3b-replay-frozen-fast_vs_e3-engram-matched__true | 4096 | 100.00% | 100.00% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3b-replay-frozen-fast_vs_e3-engram-matched__slow_only | 4096 | 11.94% | 11.40% | +0.54 | [-0.12, +1.22] | 0.143245 | gain |
| e3b-replay-frozen-fast_vs_e3-engram-matched__fast_only | 4096 | 100.00% | 100.00% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3b-replay-frozen-fast_vs_e3-engram-matched__noisy_key | 4096 | 12.89% | 12.89% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3b-replay-frozen-fast_vs_e3-engram-matched__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3b-replay-frozen-fast_vs_e3-engram-matched__shuffled_memory | 4096 | 13.16% | 13.16% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3b-replay-frozen-fast_vs_e3-engram-matched__no_write | 4096 | 11.74% | 11.45% | +0.29 | [-0.37, +0.95] | 0.445712 | gain |
| e3b-replay-signal_vs_2l-p0__true | 4096 | 100.00% | 11.50% | +88.50 | [+87.55, +89.48] | 0 | gain |
| e3b-replay-signal_vs_2l-p0__noisy_key | 4096 | 12.89% | 11.47% | +1.42 | [-0.07, +2.96] | 0.055162 | gain |
| e3b-replay-signal_vs_2l-p0__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3b-replay-signal_vs_2l-p0__shuffled_memory | 4096 | 13.16% | 11.50% | +1.66 | [+0.22, +3.08] | 0.026626 | gain |
| e3b-replay-signal_vs_2l-p0__no_write | 4096 | 11.52% | 11.50% | +0.02 | [-0.59, +0.61] | 1 | gain |
| e3b-replay-signal_vs_2l-p1__true | 4096 | 100.00% | 11.38% | +88.62 | [+87.67, +89.60] | 0 | gain |
| e3b-replay-signal_vs_2l-p1__noisy_key | 4096 | 12.89% | 11.52% | +1.37 | [-0.10, +2.90] | 0.064878 | gain |
| e3b-replay-signal_vs_2l-p1__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3b-replay-signal_vs_2l-p1__shuffled_memory | 4096 | 13.16% | 11.35% | +1.81 | [+0.39, +3.22] | 0.015705 | gain |
| e3b-replay-signal_vs_2l-p1__no_write | 4096 | 11.52% | 11.45% | +0.07 | [-0.51, +0.66] | 0.873248 | gain |
| e3b-replay-signal_vs_e3-engram-replay__true | 4096 | 100.00% | 100.00% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3b-replay-signal_vs_e3-engram-replay__slow_only | 4096 | 11.52% | 12.18% | -0.66 | [-1.27, -0.07] | 0.035211 | loss |
| e3b-replay-signal_vs_e3-engram-replay__noisy_key | 4096 | 12.89% | 12.89% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3b-replay-signal_vs_e3-engram-replay__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3b-replay-signal_vs_e3-engram-replay__shuffled_memory | 4096 | 13.16% | 13.16% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3b-replay-signal_vs_e3-engram-replay__no_write | 4096 | 11.52% | 11.84% | -0.32 | [-0.90, +0.27] | 0.328809 | loss |
| e3b-replay-signal_vs_e3-engram-matched__true | 4096 | 100.00% | 100.00% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3b-replay-signal_vs_e3-engram-matched__slow_only | 4096 | 11.52% | 11.40% | +0.12 | [-0.41, +0.64] | 0.714026 | gain |
| e3b-replay-signal_vs_e3-engram-matched__fast_only | 4096 | 100.00% | 100.00% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3b-replay-signal_vs_e3-engram-matched__noisy_key | 4096 | 12.89% | 12.89% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3b-replay-signal_vs_e3-engram-matched__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3b-replay-signal_vs_e3-engram-matched__shuffled_memory | 4096 | 13.16% | 13.16% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3b-replay-signal_vs_e3-engram-matched__no_write | 4096 | 11.52% | 11.45% | +0.07 | [-0.46, +0.59] | 0.855822 | gain |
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
| e3b-replay-detach_true_vs_shuffled_memory | 4096 | 100.00% | 13.16% | +86.84 | [+85.84, +87.84] | 0 | gain |
| e3b-replay-detach_true_vs_no_write | 4096 | 100.00% | 12.16% | +87.84 | [+86.84, +88.87] | 0 | gain |
| e3b-replay-detach_true_vs_mask_key | 4096 | 100.00% | 11.47% | +88.53 | [+87.57, +89.53] | 0 | gain |
| e3b-replay-detach_true_vs_noisy_key | 4096 | 100.00% | 12.89% | +87.11 | [+85.99, +88.18] | 0 | gain |
| e3b-replay-detach_true_vs_slow_only | 4096 | 100.00% | 12.43% | +87.57 | [+86.57, +88.60] | 0 | gain |
| e3b-replay-detach_true_vs_fast_only | 4096 | 100.00% | 100.00% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3b-replay-detach_true_vs_gateoff | 4096 | 100.00% | 12.16% | +87.84 | [+86.84, +88.87] | 0 | gain |
| e3b-replay-frozen-fast_true_vs_shuffled_memory | 4096 | 100.00% | 13.16% | +86.84 | [+85.84, +87.84] | 0 | gain |
| e3b-replay-frozen-fast_true_vs_no_write | 4096 | 100.00% | 11.74% | +88.26 | [+87.35, +89.21] | 0 | gain |
| e3b-replay-frozen-fast_true_vs_mask_key | 4096 | 100.00% | 11.47% | +88.53 | [+87.57, +89.53] | 0 | gain |
| e3b-replay-frozen-fast_true_vs_noisy_key | 4096 | 100.00% | 12.89% | +87.11 | [+85.99, +88.18] | 0 | gain |
| e3b-replay-frozen-fast_true_vs_slow_only | 4096 | 100.00% | 11.94% | +88.06 | [+87.11, +89.04] | 0 | gain |
| e3b-replay-frozen-fast_true_vs_fast_only | 4096 | 100.00% | 100.00% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3b-replay-frozen-fast_true_vs_gateoff | 4096 | 100.00% | 11.74% | +88.26 | [+87.35, +89.21] | 0 | gain |
| e3b-replay-signal_true_vs_shuffled_memory | 4096 | 100.00% | 13.16% | +86.84 | [+85.84, +87.84] | 0 | gain |
| e3b-replay-signal_true_vs_no_write | 4096 | 100.00% | 11.52% | +88.48 | [+87.50, +89.48] | 0 | gain |
| e3b-replay-signal_true_vs_mask_key | 4096 | 100.00% | 11.47% | +88.53 | [+87.57, +89.53] | 0 | gain |
| e3b-replay-signal_true_vs_noisy_key | 4096 | 100.00% | 12.89% | +87.11 | [+85.99, +88.18] | 0 | gain |
| e3b-replay-signal_true_vs_slow_only | 4096 | 100.00% | 11.52% | +88.48 | [+87.50, +89.48] | 0 | gain |
| e3b-replay-signal_true_vs_fast_only | 4096 | 100.00% | 100.00% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3b-replay-signal_true_vs_gateoff | 4096 | 100.00% | 11.52% | +88.48 | [+87.50, +89.48] | 0 | gain |

## Notes

- `slow_only_matched` (engram arms only) is the E3 post-hoc diagnostic carried over: slow-only readout direction rescaled to the fast readout amplitude (training unaffected).
- The floor guard (`above_floor_2x_chance` / `informative_gain`, winner >= 25%) is carried over from E3; a formally cleared comparison between two floor-level arms is reported as uninformative, not as support.
- All E3b constants (three variants with exact frozen/detached tensors, taskbed, engram geometry, arms, budgets, co-primary endpoints, Holm m=2 families, learnability gate, verdict rules) were fixed in `plastic_8k_2l_e3b.py` + `configs/plastic_8k_2l_e3b.json` + `plastic_8k_2l_e3b_protocol.md` before any fast or exploratory-mid training.
- E3 reference arms and their eval JSONs are read-only (sha256 verified in `ref_check`); E3 parent module/config/protocol hashes were verified unchanged in audit.
- No text data is used (no frozen ruler, no text NTP in the mix); frozen v1/v2 task files are never opened; frozen v1 meta sha check (013f9f75d411f01f) is part of audit.
- Fast is a 300-step smoke/learnability gate only (NOT semantic evidence); exploratory mid (if run) is 4,883 steps = 20,000,768 tokens in an isolated snapshot, single seed, NOT pre-registered evidence.

