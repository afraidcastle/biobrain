# E3d capture-signal ablation (boundary vs novelty vs prediction error vs utility vs random) — budget `fast` (card t_383c9c26)

_created 2026-12-25T10:46:53Z - single seed 20261224 - 2L/8k skeleton - local only (fast); E3/E3b/E3c refs read-only_

**Evidence class:** FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE — 300 steps x 4,096 = 1,228,800 tokens (0.17 tok/param, far below any capability budget); plumbing/learnability smoke only, NOT semantic evidence about capture signals for slow consolidation.

## Verdict

- budget verdict: **fast**
- reading: **LEARNABLE_RUN_MID**
- pre-registered fast learnability gate: **PASSED** (LEARNABLE_RUN_MID)
- falsification reading: **NOT_READ_AT_FAST** (signal specificity: **NOT_READ_AT_FAST**)
- retention guard [e3d-capture-pe]: **False** (true=0.990723, fast_only=1.0, slow_only=0.890869, no_write=0.12793, mask=0.114746, shuffled=0.131348)
- retention guard [e3d-capture-utility]: **False** (true=0.984619, fast_only=1.0, slow_only=0.885742, no_write=0.118652, mask=0.114746, shuffled=0.132812)
- retention guard [e3d-capture-random]: **False** (true=0.982178, fast_only=1.0, slow_only=0.873535, no_write=0.121094, mask=0.114746, shuffled=0.130615)
- E3c capture-off reference ablation: {"e3c-capture-off": {"slow_only_top1": 0.114502, "true_top1": 1.0, "fast_only_top1": 1.0, "slow_only_at_or_below_floor_25": true, "true_equals_fast_only_within_2pp": true, "ok": true}}
- reading detail: {"primary": "not read at fast (fast is a 1.23M-token smoke; endpoints are defined on the exploratory mid run)", "secondary": {"e3d-capture-utility": "not read at fast", "e3d-capture-random": "not read at fast"}, "signal_specificity": "not read at fast"}

## Mechanism variants (capture rule, frozen/detached tensors; 0 new parameters)

| arm | role | capture mode | capture event / signal | slow-term CE gradient reaches | slow-term CE gradient zero |
|---|---|---|---|---|---|
| e3d-capture-pe | PRIMARY confirmatory candidate | pe | endogenous: each engram write event (key at pos t in [1, 3, 5, 7, 9, 11, 13, 15], value at t+1) whose relative write-value prediction error pe_rel_t = NLL_pre(value_t) - mean_{8 value symbols} NLL_pre >= TAU_PE (-0.021265 nats; train-stream median at init); logits_pre = head(ln_f(x_pre[t])) BEFORE the engram side-path output; no boundary marker; S_t = 1[pe_rel_t >= TAU_PE] per write event | none | ALL parameters (w_k, ln_k, ln_v, w_v, cleanup, gate_mlp, w_out, slow_scale, tok_emb/backbone, bank keys/values, W1 buffer, w2 state, tag state) |
| e3d-capture-utility | SECONDARY mechanism candidate | utility | endogenous: each engram write event whose relative slow-basis slot utility u_rel_t = ||k_t @ W1|| - mean_{episode 8 writes} ||k_j @ W1|| >= TAU_UTIL (-0.0026026107; train-stream median at init); distinct from raw write novelty; no boundary marker; S_t = 1[u_rel_t >= TAU_UTIL] per write event | none | ALL parameters (same isolation as e3d-capture-pe) |
| e3d-capture-random | CONTROL (matched-density random capture) | random | uniform random subset of exactly k = 4 of the episode's 8 write events (density 0.500), matched to the primary arm's calibrated density p_cal_pe = 0.500; per-episode deterministic mask seeded by blake2b of the 512 episode token ids with SEED=20261224, tag 917; independent of model state, signals, values and write position; S_t = 1[write event in random subset of size 4] per episode | none | ALL parameters (same isolation as e3d-capture-pe) |

- E3d uses NO inner replay and NO gradient replay of engram entries: consolidation is the local E4 tag->capture transfer `w2 <- w2*exp(-dt/tau_slow) + eta_capture*S_t*tau_now` replayed exactly over the 8 write events once the capture mask S is known (0 new parameters; `_replay` inherited from E3 is never called).
- The slow readout is isolated and amplitude-calibrated: `r_slow = gate.detach() * normalize((q.detach() @ W1) @ w2) * 1.0; out = F.linear(r_fast, W_out) + F.linear(r_slow, W_out.detach())`.
- E3 references (`2l-p0`, `2l-p1`, `e3-engram-replay`, `e3-engram-matched`), E3b references (`e3b-replay-detach`, `e3b-replay-frozen-fast`, `e3b-replay-signal`) and E3c references (`e3c-capture-slow` boundary, `e3c-capture-learned` novelty, `e3c-capture-off`) are read-only artifacts (sha256-verified).

## Task and mechanism

- synthetic associative recall identical to E3/E3c: 8 key->value pairs written in chunk 0 (single-token keys from 8 symbols, values uniform from 8 symbols, fresh mapping per episode); 8 queries in chunk 1 after a 241-token cross-boundary memory gap; chance top-1 = 0.125.
- fast engram bank (unchanged E3/E3c): 32 slots, sparse key d_k=512 top-k=16, value d_v=64, top-2 read, K=3 cleanup readout, content-feature gate; novelty alloc rule tau=0.5.
- capture cascade in the rank-16 slow basis (E4 rule, unchanged): tau_e=4.0, window W=256.0 tokens, tau_slow=4096.0, induction kappa=4.0, theta=0.25, eta_e=1.0, eta_capture=1.0; write key positions [1, 3, 5, 7, 9, 11, 13, 15], value positions [2, 4, 6, 8, 10, 12, 14, 16].
- signal calibration (train stream, init only; no eval): first 64 train episodes (episodes 0..63, train_mix, seed 20261224), init weights seed 20261224; 8 batches x 8 episodes = 512 write events; no gradient step; no dev/eval data; TAU_PE = **-0.0212645531** nats (median of pe_rel; calibrated fraction 0.5), TAU_UTIL = **-0.0026026107** (median of utility_rel; calibrated fraction 0.5); random control captures exactly k=4 of 8 write events per episode (density 0.500).
- PE definition: pre-write LM prediction at write-key position t: logits_pre[t] = head(ln_f(x_pre[t])) fp32 with x_pre = post-block residual before the engram side-path output; pe_raw_t = -log softmax(logits_pre[t])[value_{t+1}]; pe_rel_t = pe_raw_t - mean_{v in 8 value symbols}(-log softmax(logits_pre[t])[v]).
- utility definition: u_t = ||k_t @ W1||_2 (rank-16 slow-basis write energy, detached key code k_t, fixed buffer W1); u_rel_t = u_t - mean over the episode's 8 write events.
- E3c reference signals (read-only): boundary `S_t = 1` at first token of chunk 1 (global pos 256); novelty `S_t = 1[write_novelty_t >= 0.5]` per write event; off `S_t = 0`.

## Arms and efficiency

| arm | status | variant | replay_mode | params | added | FLOPs/tok | train s | tok/s | peak VRAM MiB |
|---|---|---|---|---|---|---|---|---|---|
| 2l-p0 | REUSED_E3_REF_READ_ONLY | None | None | 6786816 | 0 | 13764096 | 6.97 | 176266.4 | 299.2 |
| 2l-p1 | REUSED_E3_REF_READ_ONLY | None | None | 7574800 | 787984 | 16254464 | 20.99 | 58529.6 | 635.8 |
| e3-engram-replay | REUSED_E3_REF_READ_ONLY | e3 | engram | 7066922 | 280106 | 13796808 | 23.02 | 53378.0 | 322.6 |
| e3-engram-matched | REUSED_E3_REF_READ_ONLY | e3 | random | 7066922 | 280106 | 13796808 | 23.05 | 53307.2 | 322.6 |
| e3b-replay-detach | REUSED_E3B_REF_READ_ONLY | detach | engram | 7066922 | 280106 | 13796808 | 19.93 | 61641.2 | 322.1 |
| e3b-replay-frozen-fast | REUSED_E3B_REF_READ_ONLY | frozen_fast | engram | 7066922 | 280106 | 13796808 | 20.34 | 60424.1 | 322.1 |
| e3b-replay-signal | REUSED_E3B_REF_READ_ONLY | signal | engram | 7066922 | 280106 | 13796808 | 21.06 | 58334.7 | 323.9 |
| e3c-capture-slow | REUSED_E3C_REF_READ_ONLY | capture_slow | capture | 7066922 | 280106 | 13796078 | 24.8 | 49551.5 | 322.0 |
| e3c-capture-learned | REUSED_E3C_REF_READ_ONLY | capture_learned | capture | 7066922 | 280106 | 13796078 | 27.24 | 45110.1 | 321.9 |
| e3c-capture-off | REUSED_E3C_REF_READ_ONLY | capture_off | capture | 7066922 | 280106 | 13796078 | 22.8 | 53905.4 | 321.9 |
| e3d-capture-pe | NEW_E3D_ARM | capture_pe | capture | 7066922 | 280106 | 13894424 | 30.29 | 40561.6 | 321.9 |
| e3d-capture-utility | NEW_E3D_ARM | capture_utility | capture | 7066922 | 280106 | 13796144 | 30.8 | 39901.7 | 321.9 |
| e3d-capture-random | NEW_E3D_ARM | capture_random | capture | 7066922 | 280106 | 13796096 | 30.35 | 40482.9 | 321.9 |

- efficiency accounting: added params 280106 (all E3d variants +0 vs E3/E3c) vs dense parent plastic 787984; base engram added FLOPs/token 32000 ({'encode': 19200.0, 'read_cleanup': 12360.0, 'capture_cascade': 440.0, 'capture_breakdown': {'write_feature': 256.0, 'outer': 32.0, 'soft_threshold_induction': 80.0, 'eligibility_tag_update': 48.0, 'capture_transfer_expected_4_captures': 24.0}}); signal FLOPs/token {'e3d-capture-pe': 98328, 'e3d-capture-utility': 48, 'e3d-capture-random': 0}; per-arm added FLOPs/token {'e3d-capture-pe': 130328, 'e3d-capture-utility': 32048, 'e3d-capture-random': 32000} (ratios vs dense plastic {'e3d-capture-pe': 0.0523, 'e3d-capture-utility': 0.0129, 'e3d-capture-random': 0.0128}); total FLOPs/token {'e3d-capture-pe': 13894424, 'e3d-capture-utility': 13796144, 'e3d-capture-random': 13796096} vs dense parent 16254464.
- state: fast bank capacity 2560 floats (active 8 slots 640), slow consolidated state 1024 floats + cascade trace 2048 floats per episode + transient per-write snapshot 8224 floats; fixed basis 8192 floats; dense parent fast state 32768 floats.

## Capture-signal diagnostics (new arms)

| arm | matched density | realized density (eval true) | captures/ep | train density (mean / first / last) | cap_pe_raw | cap_pe_rel | cap_util | sig_pe_rel_all | sig_util_rel_all | cap_tag_norm | cap_decay | slow_w2_norm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e3d-capture-pe | 0.5 | 0.616211 | 4.9297 | 0.534856 / 0.4375 / 0.609375 | 2.276979 | 0.161607 | None | -0.002386 | None | 0.043049 | 0.992218 | 0.073369 |
| e3d-capture-utility | 0.5 | 0.5 | 4.0 | 0.509615 / 0.5 / 0.5 | None | None | 0.012808 | None | 0.0 | 0.050074 | 0.992218 | 0.072856 |
| e3d-capture-random | 0.5 | 0.5 | 4.0 | 0.5 / 0.5 / 0.5 | None | None | None | None | None | 0.049136 | 0.992218 | 0.071395 |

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
| e3c-capture-slow | 99.66% | 12.01% | 12.79% | 11.47% | 13.21% | 13.09% | 11.91% | 93.48% | 100.00% | 11.91% | 93.46% |
| e3c-capture-learned | 99.88% | 12.11% | 12.84% | 11.47% | 13.18% | 13.06% | 12.26% | 94.26% | 100.00% | 12.26% | 94.26% |
| e3c-capture-off | 100.00% | 12.08% | 12.89% | 11.47% | 13.16% | 13.06% | 11.45% | 11.45% | 100.00% | 11.45% | 11.45% |
| e3d-capture-pe | 99.07% | 11.87% | 12.77% | 11.47% | 13.13% | 13.04% | 12.79% | 89.09% | 100.00% | 12.79% | 89.09% |
| e3d-capture-utility | 98.46% | 11.96% | 12.82% | 11.47% | 13.28% | 13.04% | 11.87% | 88.57% | 100.00% | 11.87% | 88.57% |
| e3d-capture-random | 98.22% | 12.13% | 12.74% | 11.47% | 13.06% | 13.09% | 12.11% | 87.35% | 100.00% | 12.11% | 87.35% |

## Key-separation / capture diagnostics (dev `true` pass; new arms + E3/E3b/E3c refs)

| arm | write_key_pair_cos | bank_key_pair_cos | write_novelty | write_max_sim_pre | read_s_max | read_gate | cap_tag_norm | cap_decay | slow_w2_norm | slow_r_norm | slow_dir_r_cos |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2l-p0 | - | - | - | - | - | - | - | - | - | - | - |
| 2l-p1 | - | - | - | - | - | - | - | - | - | - | - |
| e3-engram-replay | - | - | 0.989271 | 0.010729 | 0.999015 | 0.559199 | - | - | 0.276629 | 0.002587 | 0.741356 |
| e3-engram-matched | - | - | 0.994584 | 0.005416 | 0.999226 | 0.559111 | - | - | 0.165084 | 0.000392 | 0.008468 |
| e3b-replay-detach | 0.682808 | 0.000862 | 0.996982 | 0.003018 | 0.999202 | 0.559902 | - | - | 0.139216 | 0.000527 | 0.859408 |
| e3b-replay-frozen-fast | 0.650328 | 0.00045 | 0.998426 | 0.001574 | 0.999228 | 0.560079 | - | - | 0.14056 | 0.000526 | 0.875393 |
| e3b-replay-signal | 0.000372 | 0.0 | 1.0 | 0.0 | 0.999084 | 0.559867 | - | - | 0.159683 | 0.000764 | 0.778942 |
| e3c-capture-slow | 0.667514 | 0.00112 | 0.996081 | 0.003919 | 0.999687 | 0.556307 | 0.056332 | 0.391606 | 0.028166 | 0.278153 | 0.418009 |
| e3c-capture-learned | 0.660841 | 0.001119 | 0.996084 | 0.003916 | 0.999665 | 0.557508 | 0.031628 | - | 0.156945 | 0.557508 | 0.852424 |
| e3c-capture-off | 0.665292 | 0.000835 | 0.997077 | 0.002923 | 0.999124 | 0.560161 | - | - | 0.0 | 0.0 | 0.0 |
| e3d-capture-pe | 0.637164 | 0.0 | 1.0 | 0.0 | 0.999823 | 0.564631 | 0.043049 | 0.992218 | 0.073369 | 0.282315 | 0.391049 |
| e3d-capture-utility | 0.645591 | 0.0 | 1.0 | 0.0 | 0.999866 | 0.565142 | 0.050074 | 0.992218 | 0.072856 | 0.282571 | 0.390805 |
| e3d-capture-random | 0.637112 | 0.001263 | 0.995581 | 0.004419 | 0.99987 | 0.564667 | 0.049136 | 0.992218 | 0.071395 | 0.282334 | 0.381561 |

## Co-primary family — primary arm `e3d-capture-pe` (Holm m=2; E-A non-inferiority: diff >= -2 pp, both 95% CIs lower > -2 pp, bootstrap p Holm<.05; E-B/S: diff>0, both CIs exclude 0, McNemar Holm p<.05, winner >= 25%)

| comparison | kind | condition | n | A | B | diff pp | cluster CI pp | task CI pp | McNemar p | p_for_holm | Holm p | cleared | above floor | informative |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e3d-capture-pe_vs_e3c-capture-slow | non_inferiority | true | 4096 | 99.07% | 99.66% | -0.59 | [-0.88, -0.29] | [-0.88, -0.32] | 3.9e-05 | 0.00025 | 0.00025 | **True** | True | True |
| e3d-capture-pe_vs_e3-engram-matched | superiority | slow_only | 4096 | 89.09% | 11.40% | +77.69 | [+76.27, +79.05] | [+76.32, +79.00] | 0 | 0 | 0 | **True** | True | True |

## Secondary/exploratory family — arm `e3d-capture-utility` (Holm m=2; E-A non-inferiority: diff >= -2 pp, both 95% CIs lower > -2 pp, bootstrap p Holm<.05; E-B/S: diff>0, both CIs exclude 0, McNemar Holm p<.05, winner >= 25%)

| comparison | kind | condition | n | A | B | diff pp | cluster CI pp | task CI pp | McNemar p | p_for_holm | Holm p | cleared | above floor | informative |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e3d-capture-utility_vs_e3c-capture-slow | non_inferiority | true | 4096 | 98.46% | 99.66% | -1.20 | [-1.59, -0.83] | [-1.56, -0.85] | 0 | 0.00025 | 0.00025 | **True** | True | True |
| e3d-capture-utility_vs_e3-engram-matched | superiority | slow_only | 4096 | 88.57% | 11.40% | +77.17 | [+75.83, +78.52] | [+75.85, +78.52] | 0 | 0 | 0 | **True** | True | True |

## Secondary/exploratory family — arm `e3d-capture-random` (Holm m=2; E-A non-inferiority: diff >= -2 pp, both 95% CIs lower > -2 pp, bootstrap p Holm<.05; E-B/S: diff>0, both CIs exclude 0, McNemar Holm p<.05, winner >= 25%)

| comparison | kind | condition | n | A | B | diff pp | cluster CI pp | task CI pp | McNemar p | p_for_holm | Holm p | cleared | above floor | informative |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e3d-capture-random_vs_e3c-capture-slow | non_inferiority | true | 4096 | 98.22% | 99.66% | -1.44 | [-1.85, -1.05] | [-1.83, -1.07] | 0 | 0.007248 | 0.007248 | **True** | True | True |
| e3d-capture-random_vs_e3-engram-matched | superiority | slow_only | 4096 | 87.35% | 11.40% | +75.95 | [+74.54, +77.42] | [+74.58, +77.30] | 0 | 0 | 0 | **True** | True | True |

## Signal-specificity family (candidate signal vs matched-density random capture) (Holm m=2; E-A non-inferiority: diff >= -2 pp, both 95% CIs lower > -2 pp, bootstrap p Holm<.05; E-B/S: diff>0, both CIs exclude 0, McNemar Holm p<.05, winner >= 25%)

| comparison | kind | condition | n | A | B | diff pp | cluster CI pp | task CI pp | McNemar p | p_for_holm | Holm p | cleared | above floor | informative |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e3d-capture-pe_vs_e3d-capture-random | superiority | slow_only | 4096 | 89.09% | 87.35% | +1.73 | [+0.34, +3.08] | [+0.66, +2.83] | 0.001969 | 0.001969 | 0.003938 | **True** | True | True |
| e3d-capture-utility_vs_e3d-capture-random | superiority | slow_only | 4096 | 88.57% | 87.35% | +1.22 | [-0.12, +2.54] | [+0.15, +2.32] | 0.026755 | 0.026755 | 0.026755 | **False** | True | False |

## Falsification (pre-registered)

- reading: **NOT_READ_AT_FAST**; signal specificity: **NOT_READ_AT_FAST**
- boundary (`e3c-capture-slow`) vs arms on slow_only: {"e3d-capture-pe": {"diff_pp": 4.39, "mcnemar_exact_p": 0.0, "direction": "gain", "boundary_higher_significant": true}, "e3d-capture-utility": {"diff_pp": 4.91, "mcnemar_exact_p": 0.0, "direction": "gain", "boundary_higher_significant": true}}
- rule: ENDOGENOUS_SIGNAL_SPECIFIC: PE and/or utility clears both co-primary endpoints (informative, retention healthy) AND its S-A/S-B comparison is cleared; ENDOGENOUS_CLEARS_BUT_RANDOM_MATCHES: clears endpoints but neither S-A nor S-B cleared (timing/gating/density, not signal-specific); ENDOGENOUS_FAILS_VS_BOUNDARY: neither clears endpoints and read-only E3c boundary slow_only exceeds both with exact McNemar p<.05; INCONCLUSIVE otherwise.

## Learnability gate (pre-registered; new arms)

| arm | tail CE | true | shuffled | no_write | crit i | true vs shuffled (diff pp, p) | crit ii | crit iii | learnable |
|---|---|---|---|---|---|---|---|---|---|
| e3d-capture-pe | 0.9103 | 99.07% | 13.13% | 12.79% | True | +85.94, 0 | True | True | True |
| e3d-capture-utility | 0.9191 | 98.46% | 13.28% | 11.87% | True | +85.18, 0 | True | True | True |
| e3d-capture-random | 0.9327 | 98.22% | 13.06% | 12.11% | True | +85.16, 0 | True | True | True |

- plain no-state E3 ref `2l-p0` true top-1: 0.11499 (crit iv at floor <= 20%: True)

## Retention guard (per new arm, pre-registered)

| arm | true | fast_only | slow_only | no_write | mask_key | noisy_key | shuffled | true>shuffled p | slow vs fast_only no-harm | gate selectivity | healthy |
|---|---|---|---|---|---|---|---|---|---|---|---|
| e3d-capture-pe | 99.07% | 100.00% | 89.09% | 12.79% | 11.47% | 12.77% | 13.13% | 0 | False | True | **False** |
| e3d-capture-utility | 98.46% | 100.00% | 88.57% | 11.87% | 11.47% | 12.82% | 13.28% | 0 | False | True | **False** |
| e3d-capture-random | 98.22% | 100.00% | 87.35% | 12.11% | 11.47% | 12.74% | 13.06% | 0 | False | True | **False** |

## Secondary / controls (descriptive, not confirmatory)

| comparison | n | A | B | diff pp | cluster CI pp | McNemar p | direction |
|---|---|---|---|---|---|---|---|
| e3d-capture-pe_vs_2l-p0__true | 4096 | 99.07% | 11.50% | +87.57 | [+86.60, +88.57] | 0 | gain |
| e3d-capture-pe_vs_2l-p0__noisy_key | 4096 | 12.77% | 11.47% | +1.29 | [-0.20, +2.83] | 0.079044 | gain |
| e3d-capture-pe_vs_2l-p0__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3d-capture-pe_vs_2l-p0__shuffled_memory | 4096 | 13.13% | 11.50% | +1.64 | [+0.15, +3.10] | 0.028886 | gain |
| e3d-capture-pe_vs_2l-p0__no_write | 4096 | 12.79% | 11.50% | +1.29 | [+0.34, +2.27] | 0.006414 | gain |
| e3d-capture-pe_vs_2l-p1__true | 4096 | 99.07% | 11.38% | +87.70 | [+86.72, +88.72] | 0 | gain |
| e3d-capture-pe_vs_2l-p1__noisy_key | 4096 | 12.77% | 11.52% | +1.25 | [-0.22, +2.76] | 0.09202 | gain |
| e3d-capture-pe_vs_2l-p1__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3d-capture-pe_vs_2l-p1__shuffled_memory | 4096 | 13.13% | 11.35% | +1.78 | [+0.34, +3.22] | 0.017132 | gain |
| e3d-capture-pe_vs_2l-p1__no_write | 4096 | 12.79% | 11.45% | +1.34 | [+0.39, +2.29] | 0.004869 | gain |
| e3d-capture-pe_vs_e3-engram-replay__true | 4096 | 99.07% | 100.00% | -0.93 | [-1.25, -0.66] | 0 | loss |
| e3d-capture-pe_vs_e3-engram-replay__slow_only | 4096 | 89.09% | 12.18% | +76.90 | [+75.49, +78.32] | 0 | gain |
| e3d-capture-pe_vs_e3-engram-replay__noisy_key | 4096 | 12.77% | 12.89% | -0.12 | [-0.29, +0.03] | 0.332306 | loss |
| e3d-capture-pe_vs_e3-engram-replay__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3d-capture-pe_vs_e3-engram-replay__shuffled_memory | 4096 | 13.13% | 13.16% | -0.02 | [-0.17, +0.12] | 1 | loss |
| e3d-capture-pe_vs_e3-engram-replay__no_write | 4096 | 12.79% | 11.84% | +0.95 | [+0.07, +1.83] | 0.032105 | gain |
| e3d-capture-pe_vs_e3-engram-matched__true | 4096 | 99.07% | 100.00% | -0.93 | [-1.25, -0.66] | 0 | loss |
| e3d-capture-pe_vs_e3-engram-matched__slow_only | 4096 | 89.09% | 11.40% | +77.69 | [+76.27, +79.05] | 0 | gain |
| e3d-capture-pe_vs_e3-engram-matched__fast_only | 4096 | 100.00% | 100.00% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3d-capture-pe_vs_e3-engram-matched__noisy_key | 4096 | 12.77% | 12.89% | -0.12 | [-0.29, +0.03] | 0.332306 | loss |
| e3d-capture-pe_vs_e3-engram-matched__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3d-capture-pe_vs_e3-engram-matched__shuffled_memory | 4096 | 13.13% | 13.16% | -0.02 | [-0.17, +0.12] | 1 | loss |
| e3d-capture-pe_vs_e3-engram-matched__no_write | 4096 | 12.79% | 11.45% | +1.34 | [+0.41, +2.25] | 0.003393 | gain |
| e3d-capture-pe_vs_e3b-replay-detach__true | 4096 | 99.07% | 100.00% | -0.93 | [-1.25, -0.66] | 0 | loss |
| e3d-capture-pe_vs_e3b-replay-detach__slow_only | 4096 | 89.09% | 12.43% | +76.66 | [+75.27, +78.10] | 0 | gain |
| e3d-capture-pe_vs_e3b-replay-detach__fast_only | 4096 | 100.00% | 100.00% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3d-capture-pe_vs_e3b-replay-detach__noisy_key | 4096 | 12.77% | 12.89% | -0.12 | [-0.29, +0.03] | 0.332306 | loss |
| e3d-capture-pe_vs_e3b-replay-detach__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3d-capture-pe_vs_e3b-replay-detach__shuffled_memory | 4096 | 13.13% | 13.16% | -0.02 | [-0.17, +0.12] | 1 | loss |
| e3d-capture-pe_vs_e3b-replay-detach__no_write | 4096 | 12.79% | 12.16% | +0.63 | [-0.27, +1.54] | 0.181368 | gain |
| e3d-capture-pe_vs_e3c-capture-slow__true | 4096 | 99.07% | 99.66% | -0.59 | [-0.88, -0.29] | 3.9e-05 | loss |
| e3d-capture-pe_vs_e3c-capture-slow__slow_only | 4096 | 89.09% | 93.48% | -4.39 | [-5.47, -3.37] | 0 | loss |
| e3d-capture-pe_vs_e3c-capture-slow__noisy_key | 4096 | 12.77% | 12.79% | -0.02 | [-0.22, +0.17] | 1 | loss |
| e3d-capture-pe_vs_e3c-capture-slow__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3d-capture-pe_vs_e3c-capture-slow__shuffled_memory | 4096 | 13.13% | 13.21% | -0.07 | [-0.24, +0.10] | 0.581055 | loss |
| e3d-capture-pe_vs_e3c-capture-slow__no_write | 4096 | 12.79% | 11.91% | +0.88 | [+0.12, +1.64] | 0.029135 | gain |
| e3d-capture-pe_vs_e3c-capture-learned__true | 4096 | 99.07% | 99.88% | -0.81 | [-1.12, -0.51] | 0 | loss |
| e3d-capture-pe_vs_e3c-capture-learned__slow_only | 4096 | 89.09% | 94.26% | -5.18 | [-6.27, -4.12] | 0 | loss |
| e3d-capture-pe_vs_e3c-capture-learned__noisy_key | 4096 | 12.77% | 12.84% | -0.07 | [-0.27, +0.12] | 0.647606 | loss |
| e3d-capture-pe_vs_e3c-capture-learned__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3d-capture-pe_vs_e3c-capture-learned__shuffled_memory | 4096 | 13.13% | 13.18% | -0.05 | [-0.24, +0.15] | 0.803619 | loss |
| e3d-capture-pe_vs_e3c-capture-learned__no_write | 4096 | 12.79% | 12.26% | +0.54 | [-0.22, +1.29] | 0.176916 | gain |
| e3d-capture-utility_vs_2l-p0__true | 4096 | 98.46% | 11.50% | +86.96 | [+85.96, +88.01] | 0 | gain |
| e3d-capture-utility_vs_2l-p0__noisy_key | 4096 | 12.82% | 11.47% | +1.34 | [-0.12, +2.86] | 0.069119 | gain |
| e3d-capture-utility_vs_2l-p0__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3d-capture-utility_vs_2l-p0__shuffled_memory | 4096 | 13.28% | 11.50% | +1.78 | [+0.32, +3.25] | 0.01701 | gain |
| e3d-capture-utility_vs_2l-p0__no_write | 4096 | 11.87% | 11.50% | +0.37 | [-0.15, +0.85] | 0.171565 | gain |
| e3d-capture-utility_vs_2l-p1__true | 4096 | 98.46% | 11.38% | +87.08 | [+86.06, +88.16] | 0 | gain |
| e3d-capture-utility_vs_2l-p1__noisy_key | 4096 | 12.82% | 11.52% | +1.29 | [-0.17, +2.78] | 0.080754 | gain |
| e3d-capture-utility_vs_2l-p1__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3d-capture-utility_vs_2l-p1__shuffled_memory | 4096 | 13.28% | 11.35% | +1.93 | [+0.49, +3.39] | 0.009721 | gain |
| e3d-capture-utility_vs_2l-p1__no_write | 4096 | 11.87% | 11.45% | +0.42 | [-0.07, +0.93] | 0.114468 | gain |
| e3d-capture-utility_vs_e3-engram-replay__true | 4096 | 98.46% | 100.00% | -1.54 | [-1.95, -1.15] | 0 | loss |
| e3d-capture-utility_vs_e3-engram-replay__slow_only | 4096 | 88.57% | 12.18% | +76.39 | [+75.05, +77.76] | 0 | gain |
| e3d-capture-utility_vs_e3-engram-replay__noisy_key | 4096 | 12.82% | 12.89% | -0.07 | [-0.27, +0.10] | 0.677639 | loss |
| e3d-capture-utility_vs_e3-engram-replay__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3d-capture-utility_vs_e3-engram-replay__shuffled_memory | 4096 | 13.28% | 13.16% | +0.12 | [-0.12, +0.37] | 0.424356 | gain |
| e3d-capture-utility_vs_e3-engram-replay__no_write | 4096 | 11.87% | 11.84% | +0.02 | [-0.49, +0.59] | 1 | gain |
| e3d-capture-utility_vs_e3-engram-matched__true | 4096 | 98.46% | 100.00% | -1.54 | [-1.95, -1.15] | 0 | loss |
| e3d-capture-utility_vs_e3-engram-matched__slow_only | 4096 | 88.57% | 11.40% | +77.17 | [+75.83, +78.52] | 0 | gain |
| e3d-capture-utility_vs_e3-engram-matched__fast_only | 4096 | 100.00% | 100.00% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3d-capture-utility_vs_e3-engram-matched__noisy_key | 4096 | 12.82% | 12.89% | -0.07 | [-0.27, +0.10] | 0.677639 | loss |
| e3d-capture-utility_vs_e3-engram-matched__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3d-capture-utility_vs_e3-engram-matched__shuffled_memory | 4096 | 13.28% | 13.16% | +0.12 | [-0.12, +0.37] | 0.424356 | gain |
| e3d-capture-utility_vs_e3-engram-matched__no_write | 4096 | 11.87% | 11.45% | +0.42 | [+0.02, +0.83] | 0.0498 | gain |
| e3d-capture-utility_vs_e3b-replay-detach__true | 4096 | 98.46% | 100.00% | -1.54 | [-1.95, -1.15] | 0 | loss |
| e3d-capture-utility_vs_e3b-replay-detach__slow_only | 4096 | 88.57% | 12.43% | +76.15 | [+74.73, +77.59] | 0 | gain |
| e3d-capture-utility_vs_e3b-replay-detach__fast_only | 4096 | 100.00% | 100.00% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3d-capture-utility_vs_e3b-replay-detach__noisy_key | 4096 | 12.82% | 12.89% | -0.07 | [-0.27, +0.10] | 0.677639 | loss |
| e3d-capture-utility_vs_e3b-replay-detach__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3d-capture-utility_vs_e3b-replay-detach__shuffled_memory | 4096 | 13.28% | 13.16% | +0.12 | [-0.12, +0.37] | 0.424356 | gain |
| e3d-capture-utility_vs_e3b-replay-detach__no_write | 4096 | 11.87% | 12.16% | -0.29 | [-1.20, +0.64] | 0.575615 | loss |
| e3d-capture-utility_vs_e3c-capture-slow__true | 4096 | 98.46% | 99.66% | -1.20 | [-1.59, -0.83] | 0 | loss |
| e3d-capture-utility_vs_e3c-capture-slow__slow_only | 4096 | 88.57% | 93.48% | -4.91 | [-5.98, -3.88] | 0 | loss |
| e3d-capture-utility_vs_e3c-capture-slow__noisy_key | 4096 | 12.82% | 12.79% | +0.02 | [-0.20, +0.24] | 1 | gain |
| e3d-capture-utility_vs_e3c-capture-slow__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3d-capture-utility_vs_e3c-capture-slow__shuffled_memory | 4096 | 13.28% | 13.21% | +0.07 | [-0.17, +0.32] | 0.690038 | gain |
| e3d-capture-utility_vs_e3c-capture-slow__no_write | 4096 | 11.87% | 11.91% | -0.05 | [-0.49, +0.41] | 0.921191 | loss |
| e3d-capture-utility_vs_e3c-capture-learned__true | 4096 | 98.46% | 99.88% | -1.42 | [-1.83, -1.02] | 0 | loss |
| e3d-capture-utility_vs_e3c-capture-learned__slow_only | 4096 | 88.57% | 94.26% | -5.69 | [-6.76, -4.66] | 0 | loss |
| e3d-capture-utility_vs_e3c-capture-learned__noisy_key | 4096 | 12.82% | 12.84% | -0.02 | [-0.24, +0.20] | 1 | loss |
| e3d-capture-utility_vs_e3c-capture-learned__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3d-capture-utility_vs_e3c-capture-learned__shuffled_memory | 4096 | 13.28% | 13.18% | +0.10 | [-0.17, +0.37] | 0.571588 | gain |
| e3d-capture-utility_vs_e3c-capture-learned__no_write | 4096 | 11.87% | 12.26% | -0.39 | [-0.85, +0.07] | 0.121371 | loss |
| e3d-capture-random_vs_2l-p0__true | 4096 | 98.22% | 11.50% | +86.72 | [+85.64, +87.77] | 0 | gain |
| e3d-capture-random_vs_2l-p0__noisy_key | 4096 | 12.74% | 11.47% | +1.27 | [-0.20, +2.78] | 0.085162 | gain |
| e3d-capture-random_vs_2l-p0__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3d-capture-random_vs_2l-p0__shuffled_memory | 4096 | 13.06% | 11.50% | +1.56 | [+0.07, +3.00] | 0.036701 | gain |
| e3d-capture-random_vs_2l-p0__no_write | 4096 | 12.11% | 11.50% | +0.61 | [-0.02, +1.25] | 0.061378 | gain |
| e3d-capture-random_vs_2l-p1__true | 4096 | 98.22% | 11.38% | +86.84 | [+85.79, +87.89] | 0 | gain |
| e3d-capture-random_vs_2l-p1__noisy_key | 4096 | 12.74% | 11.52% | +1.22 | [-0.20, +2.71] | 0.098905 | gain |
| e3d-capture-random_vs_2l-p1__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3d-capture-random_vs_2l-p1__shuffled_memory | 4096 | 13.06% | 11.35% | +1.71 | [+0.24, +3.15] | 0.022125 | gain |
| e3d-capture-random_vs_2l-p1__no_write | 4096 | 12.11% | 11.45% | +0.66 | [+0.05, +1.29] | 0.042633 | gain |
| e3d-capture-random_vs_e3-engram-replay__true | 4096 | 98.22% | 100.00% | -1.78 | [-2.20, -1.37] | 0 | loss |
| e3d-capture-random_vs_e3-engram-replay__slow_only | 4096 | 87.35% | 12.18% | +75.17 | [+73.73, +76.66] | 0 | gain |
| e3d-capture-random_vs_e3-engram-replay__noisy_key | 4096 | 12.74% | 12.89% | -0.15 | [-0.39, +0.10] | 0.344928 | loss |
| e3d-capture-random_vs_e3-engram-replay__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3d-capture-random_vs_e3-engram-replay__shuffled_memory | 4096 | 13.06% | 13.16% | -0.10 | [-0.29, +0.07] | 0.480682 | loss |
| e3d-capture-random_vs_e3-engram-replay__no_write | 4096 | 12.11% | 11.84% | +0.27 | [-0.24, +0.81] | 0.351125 | gain |
| e3d-capture-random_vs_e3-engram-matched__true | 4096 | 98.22% | 100.00% | -1.78 | [-2.20, -1.37] | 0 | loss |
| e3d-capture-random_vs_e3-engram-matched__slow_only | 4096 | 87.35% | 11.40% | +75.95 | [+74.54, +77.42] | 0 | gain |
| e3d-capture-random_vs_e3-engram-matched__fast_only | 4096 | 100.00% | 100.00% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3d-capture-random_vs_e3-engram-matched__noisy_key | 4096 | 12.74% | 12.89% | -0.15 | [-0.39, +0.10] | 0.344928 | loss |
| e3d-capture-random_vs_e3-engram-matched__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3d-capture-random_vs_e3-engram-matched__shuffled_memory | 4096 | 13.06% | 13.16% | -0.10 | [-0.29, +0.07] | 0.480682 | loss |
| e3d-capture-random_vs_e3-engram-matched__no_write | 4096 | 12.11% | 11.45% | +0.66 | [+0.12, +1.20] | 0.020681 | gain |
| e3d-capture-random_vs_e3b-replay-detach__true | 4096 | 98.22% | 100.00% | -1.78 | [-2.20, -1.37] | 0 | loss |
| e3d-capture-random_vs_e3b-replay-detach__slow_only | 4096 | 87.35% | 12.43% | +74.93 | [+73.51, +76.44] | 0 | gain |
| e3d-capture-random_vs_e3b-replay-detach__fast_only | 4096 | 100.00% | 100.00% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3d-capture-random_vs_e3b-replay-detach__noisy_key | 4096 | 12.74% | 12.89% | -0.15 | [-0.39, +0.10] | 0.344928 | loss |
| e3d-capture-random_vs_e3b-replay-detach__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3d-capture-random_vs_e3b-replay-detach__shuffled_memory | 4096 | 13.06% | 13.16% | -0.10 | [-0.29, +0.07] | 0.480682 | loss |
| e3d-capture-random_vs_e3b-replay-detach__no_write | 4096 | 12.11% | 12.16% | -0.05 | [-0.88, +0.78] | 0.954125 | loss |
| e3d-capture-random_vs_e3c-capture-slow__true | 4096 | 98.22% | 99.66% | -1.44 | [-1.85, -1.05] | 0 | loss |
| e3d-capture-random_vs_e3c-capture-slow__slow_only | 4096 | 87.35% | 93.48% | -6.13 | [-7.25, -4.93] | 0 | loss |
| e3d-capture-random_vs_e3c-capture-slow__noisy_key | 4096 | 12.74% | 12.79% | -0.05 | [-0.32, +0.22] | 0.850554 | loss |
| e3d-capture-random_vs_e3c-capture-slow__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3d-capture-random_vs_e3c-capture-slow__shuffled_memory | 4096 | 13.06% | 13.21% | -0.15 | [-0.37, +0.05] | 0.263176 | loss |
| e3d-capture-random_vs_e3c-capture-slow__no_write | 4096 | 12.11% | 11.91% | +0.20 | [-0.17, +0.56] | 0.366294 | gain |
| e3d-capture-random_vs_e3c-capture-learned__true | 4096 | 98.22% | 99.88% | -1.66 | [-2.08, -1.25] | 0 | loss |
| e3d-capture-random_vs_e3c-capture-learned__slow_only | 4096 | 87.35% | 94.26% | -6.91 | [-8.08, -5.74] | 0 | loss |
| e3d-capture-random_vs_e3c-capture-learned__noisy_key | 4096 | 12.74% | 12.84% | -0.10 | [-0.37, +0.17] | 0.596615 | loss |
| e3d-capture-random_vs_e3c-capture-learned__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3d-capture-random_vs_e3c-capture-learned__shuffled_memory | 4096 | 13.06% | 13.18% | -0.12 | [-0.34, +0.07] | 0.404873 | loss |
| e3d-capture-random_vs_e3c-capture-learned__no_write | 4096 | 12.11% | 12.26% | -0.15 | [-0.41, +0.12] | 0.361595 | loss |
| e3d-capture-pe_vs_e3d-capture-utility__slow_only | 4096 | 89.09% | 88.57% | +0.51 | [-0.81, +1.83] | 0.350563 | gain |
| e3d-capture-pe_vs_e3d-capture-utility__true | 4096 | 99.07% | 98.46% | +0.61 | [+0.22, +1.02] | 0.003065 | gain |
| e3d-capture-pe_vs_e3d-capture-random__true | 4096 | 99.07% | 98.22% | +0.85 | [+0.41, +1.29] | 0.000103 | gain |
| e3d-capture-utility_vs_e3d-capture-random__true | 4096 | 98.46% | 98.22% | +0.24 | [-0.24, +0.73] | 0.331834 | gain |
| e3c-capture-slow_vs_e3c-capture-learned__slow_only | 4096 | 93.48% | 94.26% | -0.78 | [-1.56, -0.05] | 0.048791 | loss |
| e3c-capture-learned_vs_e3c-capture-slow__slow_only | 4096 | 94.26% | 93.48% | +0.78 | [+0.05, +1.56] | 0.048791 | gain |
| e3c-capture-slow_vs_e3c-capture-off__slow_only | 4096 | 93.48% | 11.45% | +82.03 | [+80.79, +83.25] | 0 | gain |
| e3b-replay-detach_vs_e3-engram-replay__true | 4096 | 100.00% | 100.00% | +0.00 | [+0.00, +0.00] | 1 | tie |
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
| e3b-replay-frozen-fast_true_vs_shuffled_memory | 4096 | 100.00% | 13.16% | +86.84 | [+85.84, +87.84] | 0 | gain |
| e3b-replay-frozen-fast_true_vs_no_write | 4096 | 100.00% | 11.74% | +88.26 | [+87.35, +89.21] | 0 | gain |
| e3b-replay-frozen-fast_true_vs_mask_key | 4096 | 100.00% | 11.47% | +88.53 | [+87.57, +89.53] | 0 | gain |
| e3b-replay-frozen-fast_true_vs_noisy_key | 4096 | 100.00% | 12.89% | +87.11 | [+85.99, +88.18] | 0 | gain |
| e3b-replay-signal_true_vs_shuffled_memory | 4096 | 100.00% | 13.16% | +86.84 | [+85.84, +87.84] | 0 | gain |
| e3b-replay-signal_true_vs_no_write | 4096 | 100.00% | 11.52% | +88.48 | [+87.50, +89.48] | 0 | gain |
| e3b-replay-signal_true_vs_mask_key | 4096 | 100.00% | 11.47% | +88.53 | [+87.57, +89.53] | 0 | gain |
| e3b-replay-signal_true_vs_noisy_key | 4096 | 100.00% | 12.89% | +87.11 | [+85.99, +88.18] | 0 | gain |
| e3c-capture-slow_true_vs_shuffled_memory | 4096 | 99.66% | 13.21% | +86.45 | [+85.42, +87.50] | 0 | gain |
| e3c-capture-slow_true_vs_no_write | 4096 | 99.66% | 11.91% | +87.74 | [+86.74, +88.77] | 0 | gain |
| e3c-capture-slow_true_vs_mask_key | 4096 | 99.66% | 11.47% | +88.18 | [+87.21, +89.19] | 0 | gain |
| e3c-capture-slow_true_vs_noisy_key | 4096 | 99.66% | 12.79% | +86.87 | [+85.74, +87.94] | 0 | gain |
| e3c-capture-slow_true_vs_slow_only | 4096 | 99.66% | 93.48% | +6.18 | [+5.54, +6.88] | 0 | gain |
| e3c-capture-slow_true_vs_fast_only | 4096 | 99.66% | 100.00% | -0.34 | [-0.54, -0.17] | 0.000122 | loss |
| e3c-capture-slow_true_vs_gateoff | 4096 | 99.66% | 11.91% | +87.74 | [+86.74, +88.77] | 0 | gain |
| e3c-capture-learned_true_vs_shuffled_memory | 4096 | 99.88% | 13.18% | +86.69 | [+85.67, +87.72] | 0 | gain |
| e3c-capture-learned_true_vs_no_write | 4096 | 99.88% | 12.26% | +87.62 | [+86.62, +88.62] | 0 | gain |
| e3c-capture-learned_true_vs_mask_key | 4096 | 99.88% | 11.47% | +88.40 | [+87.45, +89.38] | 0 | gain |
| e3c-capture-learned_true_vs_noisy_key | 4096 | 99.88% | 12.84% | +87.04 | [+85.89, +88.11] | 0 | gain |
| e3c-capture-learned_true_vs_slow_only | 4096 | 99.88% | 94.26% | +5.62 | [+5.00, +6.30] | 0 | gain |
| e3c-capture-learned_true_vs_fast_only | 4096 | 99.88% | 100.00% | -0.12 | [-0.24, -0.02] | 0.0625 | loss |
| e3c-capture-learned_true_vs_gateoff | 4096 | 99.88% | 12.26% | +87.62 | [+86.62, +88.62] | 0 | gain |
| e3c-capture-off_true_vs_shuffled_memory | 4096 | 100.00% | 13.16% | +86.84 | [+85.84, +87.84] | 0 | gain |
| e3c-capture-off_true_vs_no_write | 4096 | 100.00% | 11.45% | +88.55 | [+87.57, +89.53] | 0 | gain |
| e3c-capture-off_true_vs_mask_key | 4096 | 100.00% | 11.47% | +88.53 | [+87.57, +89.53] | 0 | gain |
| e3c-capture-off_true_vs_noisy_key | 4096 | 100.00% | 12.89% | +87.11 | [+85.99, +88.18] | 0 | gain |
| e3c-capture-off_true_vs_slow_only | 4096 | 100.00% | 11.45% | +88.55 | [+87.57, +89.53] | 0 | gain |
| e3c-capture-off_true_vs_fast_only | 4096 | 100.00% | 100.00% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3c-capture-off_true_vs_gateoff | 4096 | 100.00% | 11.45% | +88.55 | [+87.57, +89.53] | 0 | gain |
| e3d-capture-pe_true_vs_shuffled_memory | 4096 | 99.07% | 13.13% | +85.94 | [+84.89, +86.99] | 0 | gain |
| e3d-capture-pe_true_vs_no_write | 4096 | 99.07% | 12.79% | +86.28 | [+85.20, +87.40] | 0 | gain |
| e3d-capture-pe_true_vs_mask_key | 4096 | 99.07% | 11.47% | +87.60 | [+86.60, +88.62] | 0 | gain |
| e3d-capture-pe_true_vs_noisy_key | 4096 | 99.07% | 12.77% | +86.30 | [+85.18, +87.40] | 0 | gain |
| e3d-capture-pe_true_vs_slow_only | 4096 | 99.07% | 89.09% | +9.99 | [+9.03, +11.01] | 0 | gain |
| e3d-capture-pe_true_vs_fast_only | 4096 | 99.07% | 100.00% | -0.93 | [-1.25, -0.66] | 0 | loss |
| e3d-capture-pe_true_vs_gateoff | 4096 | 99.07% | 12.79% | +86.28 | [+85.20, +87.40] | 0 | gain |
| e3d-capture-utility_true_vs_shuffled_memory | 4096 | 98.46% | 13.28% | +85.18 | [+84.06, +86.30] | 0 | gain |
| e3d-capture-utility_true_vs_no_write | 4096 | 98.46% | 11.87% | +86.60 | [+85.55, +87.69] | 0 | gain |
| e3d-capture-utility_true_vs_mask_key | 4096 | 98.46% | 11.47% | +86.99 | [+85.96, +88.04] | 0 | gain |
| e3d-capture-utility_true_vs_noisy_key | 4096 | 98.46% | 12.82% | +85.64 | [+84.47, +86.82] | 0 | gain |
| e3d-capture-utility_true_vs_slow_only | 4096 | 98.46% | 88.57% | +9.89 | [+8.98, +10.84] | 0 | gain |
| e3d-capture-utility_true_vs_fast_only | 4096 | 98.46% | 100.00% | -1.54 | [-1.95, -1.15] | 0 | loss |
| e3d-capture-utility_true_vs_gateoff | 4096 | 98.46% | 11.87% | +86.60 | [+85.55, +87.69] | 0 | gain |
| e3d-capture-random_true_vs_shuffled_memory | 4096 | 98.22% | 13.06% | +85.16 | [+84.08, +86.28] | 0 | gain |
| e3d-capture-random_true_vs_no_write | 4096 | 98.22% | 12.11% | +86.11 | [+85.06, +87.21] | 0 | gain |
| e3d-capture-random_true_vs_mask_key | 4096 | 98.22% | 11.47% | +86.74 | [+85.67, +87.82] | 0 | gain |
| e3d-capture-random_true_vs_noisy_key | 4096 | 98.22% | 12.74% | +85.47 | [+84.30, +86.62] | 0 | gain |
| e3d-capture-random_true_vs_slow_only | 4096 | 98.22% | 87.35% | +10.86 | [+9.84, +11.84] | 0 | gain |
| e3d-capture-random_true_vs_fast_only | 4096 | 98.22% | 100.00% | -1.78 | [-2.20, -1.37] | 0 | loss |
| e3d-capture-random_true_vs_gateoff | 4096 | 98.22% | 12.11% | +86.11 | [+85.06, +87.21] | 0 | gain |

## Notes

- `slow_only` (engram arms) is the pre-registered slow-only consolidation plug: fast readout off, slow readout on. `slow_only_matched` is the E3/E3b post-hoc diagnostic (slow direction rescaled to the fast readout amplitude; for E3c/E3d arms the default readout already uses unit amplitude, so the two nearly coincide).
- All E3d constants (three variants with exact capture rules and frozen/detached tensors, signal calibration on the train stream at init, taskbed, engram geometry, arms, budgets, co-primary endpoints with the -2 pp non-inferiority margin vs read-only E3c boundary, signal-specificity family, Holm m=2 families, learnability gate, verdict/falsification rules) were fixed in `plastic_8k_2l_e3d.py` + `configs/plastic_8k_2l_e3d.json` + `plastic_8k_2l_e3d_protocol.md` before any fast or exploratory-mid training.
- E3/E3b/E3c reference arms and their eval JSONs are read-only (sha256 verified in `ref_check`); parent module/config/protocol hashes were verified unchanged in audit.
- No text data is used (no frozen ruler, no text NTP in the mix); frozen v1/v2 task files are never opened; frozen v1 meta sha check (013f9f75d411f01f) is part of audit.
- Fast is a 300-step smoke/learnability gate only (NOT semantic evidence); exploratory mid (if run) is 4,883 steps = 20,000,768 tokens in an isolated snapshot, single seed, NOT pre-registered evidence.

