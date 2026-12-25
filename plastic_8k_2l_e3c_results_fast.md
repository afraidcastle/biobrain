# E3c capture-gated engram consolidation — budget `fast` (card t_c4f1e540)

_created 2026-12-25T09:55:44Z - single seed 20261224 - 2L/8k skeleton - local only (fast); E3/E3b refs read-only_

**Evidence class:** FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE — 300 steps x 4,096 = 1,228,800 tokens (0.17 tok/param, far below any capability budget); plumbing/learnability smoke only, NOT semantic evidence about capture-gated consolidation.

## Verdict

- budget verdict: **fast**
- reading: **LEARNABLE_RUN_MID**
- pre-registered fast learnability gate: **PASSED** (LEARNABLE_RUN_MID)
- retention guard [e3c-capture-slow]: **False** (true=0.996582, fast_only=1.0, slow_only=0.934814, no_write=0.119141, mask=0.114746, shuffled=0.13208)
- retention guard [e3c-capture-learned]: **True** (true=0.998779, fast_only=1.0, slow_only=0.942627, no_write=0.122559, mask=0.114746, shuffled=0.131836)
- retention guard [e3c-capture-off]: **True** (true=1.0, fast_only=1.0, slow_only=0.114502, no_write=0.114502, mask=0.114746, shuffled=0.131592)
- capture-off control ablation: {"e3c-capture-off": {"slow_only_top1": 0.114502, "true_top1": 1.0, "fast_only_top1": 1.0, "slow_only_at_or_below_floor_25": true, "true_equals_fast_only_within_2pp": true, "ok": true}}
- reading detail: {"primary": "not read at fast (fast is a 1.23M-token smoke; endpoints are defined on the exploratory mid run)", "secondary": {"e3c-capture-learned": "not read at fast", "e3c-capture-off": "not read at fast"}}

## Mechanism variants (capture rule, frozen/detached tensors; 0 new parameters)

| arm | role | capture mode | capture event / signal | slow-term CE gradient reaches | slow-term CE gradient zero |
|---|---|---|---|---|---|
| e3c-capture-slow | PRIMARY confirmatory candidate | boundary | write-phase -> read-phase episode boundary (first token of chunk 1, global pos 256; 8 engram writes at pos 2..16, lags 240..254 tokens, in-window tag decay exp(-lag/256) = 0.37-0.39); S_t = 1 at the boundary event | none | ALL parameters (w_k, ln_k, ln_v, w_v, cleanup, gate_mlp, w_out, slow_scale, tok_emb/backbone, bank keys/values, W1 buffer, w2 state, tag state) |
| e3c-capture-learned | SECONDARY mechanism candidate | novelty | endogenous: each engram write event whose write novelty n_t = clamp(1 - max_sim_before_write, 0.05, 1) >= 0.5 (= E3 tau_alloc: novel allocation rather than overwrite); no boundary marker; S_t = 1[n_t >= 0.5] per write event | none | ALL parameters (same isolation as e3c-capture-slow) |
| e3c-capture-off | CONTROL (capture-transfer ablation) | off | none: identical bank, cascade trace and isolated readout; transfer ablated; S_t = 0 everywhere -> w2 stays bitwise zero | none | ALL parameters (same isolation as e3c-capture-slow) |

- E3c uses NO inner replay and NO gradient replay of engram entries: consolidation is the local E4 tag->capture transfer `w2 <- w2*exp(-dt/tau_slow) + eta_capture*S_t*tau_now` over the fixed rank-16 basis W1 (0 new parameters; `_replay` inherited from E3 is never called).
- The slow readout is isolated and amplitude-calibrated: `r_slow = gate.detach() * normalize((q.detach() @ W1) @ w2) * 1.0; out = F.linear(r_fast, W_out) + F.linear(r_slow, W_out.detach())`.
- E3 reference arms (`2l-p0`, `2l-p1`, `e3-engram-replay`, `e3-engram-matched`) and E3b reference arms (`e3b-replay-detach`, `e3b-replay-frozen-fast`, `e3b-replay-signal`) are read-only artifacts (sha256-verified).

## Task and mechanism

- synthetic associative recall identical to E3: 8 key->value pairs written in chunk 0 (single-token keys from 8 symbols, values uniform from 8 symbols, fresh mapping per episode); 8 queries in chunk 1 after a 241-token cross-boundary memory gap; chance top-1 = 0.125.
- fast engram bank (unchanged E3): 32 slots, sparse key d_k=512 top-k=16 (support fraction 0.0312), value d_v=64, top-2 read, K=3 cleanup readout, content-feature gate; novelty alloc rule tau=0.5.
- capture cascade in the rank-16 slow basis (E4 rule): tau_e=4.0, window W=256.0 tokens, tau_slow=4096.0, induction kappa=4.0, theta=0.25, eta_e=1.0, eta_capture=1.0; boundary capture pos 256 with write->boundary lags [254, 252, 250, 248, 246, 244, 242, 240] and tag decay [0.3708, 0.3737, 0.3766, 0.3796, 0.3825, 0.3855, 0.3886, 0.3916].
- capture-learned uses the endogenous write-novelty threshold S_t = 1[write_novelty_t >= 0.5]; capture-off sets S_t = 0.
- matched-extra-token control (E3 ref): identical layer/params/capacity and replay steps, but replay targets a FIXED random key->value mapping (slow_only 12.60% at mid).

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
| e3c-capture-slow | NEW_E3C_ARM | capture_slow | capture | 7066922 | 280106 | 13796078 | 24.8 | 49551.5 | 322.0 |
| e3c-capture-learned | NEW_E3C_ARM | capture_learned | capture | 7066922 | 280106 | 13796078 | 27.24 | 45110.1 | 321.9 |
| e3c-capture-off | NEW_E3C_ARM | capture_off | capture | 7066922 | 280106 | 13796078 | 22.8 | 53905.4 | 321.9 |

- efficiency accounting: added params 280106 (all E3c variants +0 vs E3/E3b) vs dense parent plastic 787984 (x2.81 fewer); added FLOPs/token 31982 ({'encode': 19200.0, 'read_cleanup': 12360.0, 'capture_cascade': 422.0, 'capture_breakdown': {'write_feature': 256.0, 'outer': 32.0, 'soft_threshold_induction': 80.0, 'eligibility_tag_update': 48.0, 'capture_transfer': 6.0}}) vs E3 engram 32712 and dense parent plastic 2490368 (ratio 0.0128); total FLOPs/token 13796078 vs dense parent 16254464.
- state: fast bank capacity 2560 floats (active 8 slots 640), slow consolidated state 1024 floats + cascade trace 2048 floats per episode, fixed basis 8192 floats; dense parent fast state 32768 floats.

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

## Key-separation / capture diagnostics (dev `true` pass; new arms + E3/E3b engam refs)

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

## Co-primary family — primary arm `e3c-capture-slow` (Holm m=2; E-A non-inferiority: diff >= -2 pp, both 95% CIs lower > -2 pp, bootstrap p Holm<.05; E-B: diff>0, both CIs exclude 0, McNemar Holm p<.05, winner >= 25%)

| comparison | kind | condition | n | A | B | diff pp | cluster CI pp | task CI pp | McNemar p | p_for_holm | Holm p | cleared | above floor | informative |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e3c-capture-slow_vs_e3b-replay-detach | non_inferiority | true | 4096 | 99.66% | 100.00% | -0.34 | [-0.54, -0.17] | [-0.54, -0.17] | 0.000122 | 0.00025 | 0.00025 | **True** | True | True |
| e3c-capture-slow_vs_e3-engram-matched | superiority | slow_only | 4096 | 93.48% | 11.40% | +82.08 | [+80.83, +83.30] | [+80.86, +83.25] | 0 | 0 | 0 | **True** | True | True |

## Secondary/exploratory family — arm `e3c-capture-learned` (Holm m=2; E-A non-inferiority: diff >= -2 pp, both 95% CIs lower > -2 pp, bootstrap p Holm<.05; E-B: diff>0, both CIs exclude 0, McNemar Holm p<.05, winner >= 25%)

| comparison | kind | condition | n | A | B | diff pp | cluster CI pp | task CI pp | McNemar p | p_for_holm | Holm p | cleared | above floor | informative |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e3c-capture-learned_vs_e3b-replay-detach | non_inferiority | true | 4096 | 99.88% | 100.00% | -0.12 | [-0.24, -0.02] | [-0.24, -0.02] | 0.0625 | 0.00025 | 0.00025 | **True** | True | True |
| e3c-capture-learned_vs_e3-engram-matched | superiority | slow_only | 4096 | 94.26% | 11.40% | +82.86 | [+81.69, +84.03] | [+81.69, +84.01] | 0 | 0 | 0 | **True** | True | True |

## Secondary/exploratory family — arm `e3c-capture-off` (Holm m=2; E-A non-inferiority: diff >= -2 pp, both 95% CIs lower > -2 pp, bootstrap p Holm<.05; E-B: diff>0, both CIs exclude 0, McNemar Holm p<.05, winner >= 25%)

| comparison | kind | condition | n | A | B | diff pp | cluster CI pp | task CI pp | McNemar p | p_for_holm | Holm p | cleared | above floor | informative |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e3c-capture-off_vs_e3b-replay-detach | non_inferiority | true | 4096 | 100.00% | 100.00% | +0.00 | [+0.00, +0.00] | [+0.00, +0.00] | 1 | 0.00025 | 0.0005 | **True** | True | True |
| e3c-capture-off_vs_e3-engram-matched | superiority | slow_only | 4096 | 11.45% | 11.40% | +0.05 | [-0.22, +0.32] | [-0.22, +0.29] | 0.855536 | 0.855536 | 0.855536 | **False** | False | False |

## Learnability gate (pre-registered; new arms)

| arm | tail CE | true | shuffled | no_write | crit i | true vs shuffled (diff pp, p) | crit ii | crit iii | learnable |
|---|---|---|---|---|---|---|---|---|---|
| e3c-capture-slow | 0.9044 | 99.66% | 13.21% | 11.91% | True | +86.45, 0 | True | True | True |
| e3c-capture-learned | 0.9037 | 99.88% | 13.18% | 12.26% | True | +86.69, 0 | True | True | True |
| e3c-capture-off | 0.9073 | 100.00% | 13.16% | 11.45% | True | +86.84, 0 | True | True | True |

- plain no-state E3 ref `2l-p0` true top-1: 0.11499 (crit iv at floor <= 20%: True)

## Retention guard (per new arm, pre-registered)

| arm | true | fast_only | slow_only | no_write | mask_key | noisy_key | shuffled | true>shuffled p | slow vs fast_only no-harm | gate selectivity | healthy |
|---|---|---|---|---|---|---|---|---|---|---|---|
| e3c-capture-slow | 99.66% | 100.00% | 93.48% | 11.91% | 11.47% | 12.79% | 13.21% | 0 | False | True | **False** |
| e3c-capture-learned | 99.88% | 100.00% | 94.26% | 12.26% | 11.47% | 12.84% | 13.18% | 0 | True | True | **True** |
| e3c-capture-off | 100.00% | 100.00% | 11.45% | 11.45% | 11.47% | 12.89% | 13.16% | 0 | True | True | **True** |

## Secondary / controls (descriptive, not confirmatory)

| comparison | n | A | B | diff pp | cluster CI pp | McNemar p | direction |
|---|---|---|---|---|---|---|---|
| e3c-capture-slow_vs_2l-p0__true | 4096 | 99.66% | 11.50% | +88.16 | [+87.21, +89.14] | 0 | gain |
| e3c-capture-slow_vs_2l-p0__noisy_key | 4096 | 12.79% | 11.47% | +1.32 | [-0.12, +2.86] | 0.073937 | gain |
| e3c-capture-slow_vs_2l-p0__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3c-capture-slow_vs_2l-p0__shuffled_memory | 4096 | 13.21% | 11.50% | +1.71 | [+0.24, +3.13] | 0.022566 | gain |
| e3c-capture-slow_vs_2l-p0__no_write | 4096 | 11.91% | 11.50% | +0.42 | [-0.22, +1.05] | 0.221011 | gain |
| e3c-capture-slow_vs_2l-p1__true | 4096 | 99.66% | 11.38% | +88.28 | [+87.31, +89.26] | 0 | gain |
| e3c-capture-slow_vs_2l-p1__noisy_key | 4096 | 12.79% | 11.52% | +1.27 | [-0.17, +2.78] | 0.08623 | gain |
| e3c-capture-slow_vs_2l-p1__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3c-capture-slow_vs_2l-p1__shuffled_memory | 4096 | 13.21% | 11.35% | +1.86 | [+0.41, +3.30] | 0.013167 | gain |
| e3c-capture-slow_vs_2l-p1__no_write | 4096 | 11.91% | 11.45% | +0.46 | [-0.15, +1.10] | 0.165979 | gain |
| e3c-capture-slow_vs_e3-engram-replay__true | 4096 | 99.66% | 100.00% | -0.34 | [-0.54, -0.17] | 0.000122 | loss |
| e3c-capture-slow_vs_e3-engram-replay__slow_only | 4096 | 93.48% | 12.18% | +81.30 | [+80.10, +82.52] | 0 | gain |
| e3c-capture-slow_vs_e3-engram-replay__noisy_key | 4096 | 12.79% | 12.89% | -0.10 | [-0.22, +0.00] | 0.289062 | loss |
| e3c-capture-slow_vs_e3-engram-replay__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3c-capture-slow_vs_e3-engram-replay__shuffled_memory | 4096 | 13.21% | 13.16% | +0.05 | [-0.05, +0.15] | 0.625 | gain |
| e3c-capture-slow_vs_e3-engram-replay__no_write | 4096 | 11.91% | 11.84% | +0.07 | [-0.44, +0.64] | 0.858119 | gain |
| e3c-capture-slow_vs_e3-engram-matched__true | 4096 | 99.66% | 100.00% | -0.34 | [-0.54, -0.17] | 0.000122 | loss |
| e3c-capture-slow_vs_e3-engram-matched__slow_only | 4096 | 93.48% | 11.40% | +82.08 | [+80.83, +83.30] | 0 | gain |
| e3c-capture-slow_vs_e3-engram-matched__fast_only | 4096 | 100.00% | 100.00% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3c-capture-slow_vs_e3-engram-matched__noisy_key | 4096 | 12.79% | 12.89% | -0.10 | [-0.22, +0.00] | 0.289062 | loss |
| e3c-capture-slow_vs_e3-engram-matched__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3c-capture-slow_vs_e3-engram-matched__shuffled_memory | 4096 | 13.21% | 13.16% | +0.05 | [-0.05, +0.15] | 0.625 | gain |
| e3c-capture-slow_vs_e3-engram-matched__no_write | 4096 | 11.91% | 11.45% | +0.46 | [-0.07, +1.00] | 0.104204 | gain |
| e3c-capture-slow_vs_e3b-replay-detach__true | 4096 | 99.66% | 100.00% | -0.34 | [-0.54, -0.17] | 0.000122 | loss |
| e3c-capture-slow_vs_e3b-replay-detach__slow_only | 4096 | 93.48% | 12.43% | +81.05 | [+79.81, +82.28] | 0 | gain |
| e3c-capture-slow_vs_e3b-replay-detach__fast_only | 4096 | 100.00% | 100.00% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3c-capture-slow_vs_e3b-replay-detach__noisy_key | 4096 | 12.79% | 12.89% | -0.10 | [-0.22, +0.00] | 0.289062 | loss |
| e3c-capture-slow_vs_e3b-replay-detach__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3c-capture-slow_vs_e3b-replay-detach__shuffled_memory | 4096 | 13.21% | 13.16% | +0.05 | [-0.05, +0.15] | 0.625 | gain |
| e3c-capture-slow_vs_e3b-replay-detach__no_write | 4096 | 11.91% | 12.16% | -0.24 | [-1.12, +0.64] | 0.619297 | loss |
| e3c-capture-learned_vs_2l-p0__true | 4096 | 99.88% | 11.50% | +88.38 | [+87.43, +89.36] | 0 | gain |
| e3c-capture-learned_vs_2l-p0__noisy_key | 4096 | 12.84% | 11.47% | +1.37 | [-0.10, +2.90] | 0.063972 | gain |
| e3c-capture-learned_vs_2l-p0__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3c-capture-learned_vs_2l-p0__shuffled_memory | 4096 | 13.18% | 11.50% | +1.68 | [+0.24, +3.12] | 0.024523 | gain |
| e3c-capture-learned_vs_2l-p0__no_write | 4096 | 12.26% | 11.50% | +0.76 | [+0.15, +1.37] | 0.018509 | gain |
| e3c-capture-learned_vs_2l-p1__true | 4096 | 99.88% | 11.38% | +88.50 | [+87.52, +89.48] | 0 | gain |
| e3c-capture-learned_vs_2l-p1__noisy_key | 4096 | 12.84% | 11.52% | +1.32 | [-0.15, +2.86] | 0.074923 | gain |
| e3c-capture-learned_vs_2l-p1__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3c-capture-learned_vs_2l-p1__shuffled_memory | 4096 | 13.18% | 11.35% | +1.83 | [+0.41, +3.27] | 0.014386 | gain |
| e3c-capture-learned_vs_2l-p1__no_write | 4096 | 12.26% | 11.45% | +0.81 | [+0.20, +1.44] | 0.011437 | gain |
| e3c-capture-learned_vs_e3-engram-replay__true | 4096 | 99.88% | 100.00% | -0.12 | [-0.24, -0.02] | 0.0625 | loss |
| e3c-capture-learned_vs_e3-engram-replay__slow_only | 4096 | 94.26% | 12.18% | +82.08 | [+80.91, +83.28] | 0 | gain |
| e3c-capture-learned_vs_e3-engram-replay__noisy_key | 4096 | 12.84% | 12.89% | -0.05 | [-0.17, +0.05] | 0.625 | loss |
| e3c-capture-learned_vs_e3-engram-replay__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3c-capture-learned_vs_e3-engram-replay__shuffled_memory | 4096 | 13.18% | 13.16% | +0.02 | [-0.07, +0.15] | 1 | gain |
| e3c-capture-learned_vs_e3-engram-replay__no_write | 4096 | 12.26% | 11.84% | +0.42 | [-0.10, +0.95] | 0.131924 | gain |
| e3c-capture-learned_vs_e3-engram-matched__true | 4096 | 99.88% | 100.00% | -0.12 | [-0.24, -0.02] | 0.0625 | loss |
| e3c-capture-learned_vs_e3-engram-matched__slow_only | 4096 | 94.26% | 11.40% | +82.86 | [+81.69, +84.03] | 0 | gain |
| e3c-capture-learned_vs_e3-engram-matched__fast_only | 4096 | 100.00% | 100.00% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3c-capture-learned_vs_e3-engram-matched__noisy_key | 4096 | 12.84% | 12.89% | -0.05 | [-0.17, +0.05] | 0.625 | loss |
| e3c-capture-learned_vs_e3-engram-matched__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3c-capture-learned_vs_e3-engram-matched__shuffled_memory | 4096 | 13.18% | 13.16% | +0.02 | [-0.07, +0.15] | 1 | gain |
| e3c-capture-learned_vs_e3-engram-matched__no_write | 4096 | 12.26% | 11.45% | +0.81 | [+0.29, +1.34] | 0.003731 | gain |
| e3c-capture-learned_vs_e3b-replay-detach__true | 4096 | 99.88% | 100.00% | -0.12 | [-0.24, -0.02] | 0.0625 | loss |
| e3c-capture-learned_vs_e3b-replay-detach__slow_only | 4096 | 94.26% | 12.43% | +81.84 | [+80.64, +83.06] | 0 | gain |
| e3c-capture-learned_vs_e3b-replay-detach__fast_only | 4096 | 100.00% | 100.00% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3c-capture-learned_vs_e3b-replay-detach__noisy_key | 4096 | 12.84% | 12.89% | -0.05 | [-0.17, +0.05] | 0.625 | loss |
| e3c-capture-learned_vs_e3b-replay-detach__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3c-capture-learned_vs_e3b-replay-detach__shuffled_memory | 4096 | 13.18% | 13.16% | +0.02 | [-0.07, +0.15] | 1 | gain |
| e3c-capture-learned_vs_e3b-replay-detach__no_write | 4096 | 12.26% | 12.16% | +0.10 | [-0.76, +0.95] | 0.862978 | gain |
| e3c-capture-off_vs_2l-p0__true | 4096 | 100.00% | 11.50% | +88.50 | [+87.55, +89.48] | 0 | gain |
| e3c-capture-off_vs_2l-p0__noisy_key | 4096 | 12.89% | 11.47% | +1.42 | [-0.07, +2.96] | 0.055162 | gain |
| e3c-capture-off_vs_2l-p0__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3c-capture-off_vs_2l-p0__shuffled_memory | 4096 | 13.16% | 11.50% | +1.66 | [+0.22, +3.08] | 0.026626 | gain |
| e3c-capture-off_vs_2l-p0__no_write | 4096 | 11.45% | 11.50% | -0.05 | [-0.46, +0.34] | 0.906294 | loss |
| e3c-capture-off_vs_2l-p1__true | 4096 | 100.00% | 11.38% | +88.62 | [+87.67, +89.60] | 0 | gain |
| e3c-capture-off_vs_2l-p1__noisy_key | 4096 | 12.89% | 11.52% | +1.37 | [-0.10, +2.90] | 0.064878 | gain |
| e3c-capture-off_vs_2l-p1__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3c-capture-off_vs_2l-p1__shuffled_memory | 4096 | 13.16% | 11.35% | +1.81 | [+0.39, +3.22] | 0.015705 | gain |
| e3c-capture-off_vs_2l-p1__no_write | 4096 | 11.45% | 11.45% | +0.00 | [-0.39, +0.39] | 1 | tie |
| e3c-capture-off_vs_e3-engram-replay__true | 4096 | 100.00% | 100.00% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3c-capture-off_vs_e3-engram-replay__slow_only | 4096 | 11.45% | 12.18% | -0.73 | [-1.17, -0.29] | 0.001404 | loss |
| e3c-capture-off_vs_e3-engram-replay__noisy_key | 4096 | 12.89% | 12.89% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3c-capture-off_vs_e3-engram-replay__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3c-capture-off_vs_e3-engram-replay__shuffled_memory | 4096 | 13.16% | 13.16% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3c-capture-off_vs_e3-engram-replay__no_write | 4096 | 11.45% | 11.84% | -0.39 | [-0.83, +0.05] | 0.097031 | loss |
| e3c-capture-off_vs_e3-engram-matched__true | 4096 | 100.00% | 100.00% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3c-capture-off_vs_e3-engram-matched__slow_only | 4096 | 11.45% | 11.40% | +0.05 | [-0.22, +0.32] | 0.855536 | gain |
| e3c-capture-off_vs_e3-engram-matched__fast_only | 4096 | 100.00% | 100.00% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3c-capture-off_vs_e3-engram-matched__noisy_key | 4096 | 12.89% | 12.89% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3c-capture-off_vs_e3-engram-matched__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3c-capture-off_vs_e3-engram-matched__shuffled_memory | 4096 | 13.16% | 13.16% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3c-capture-off_vs_e3-engram-matched__no_write | 4096 | 11.45% | 11.45% | +0.00 | [-0.27, +0.29] | 1 | tie |
| e3c-capture-off_vs_e3b-replay-detach__true | 4096 | 100.00% | 100.00% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3c-capture-off_vs_e3b-replay-detach__slow_only | 4096 | 11.45% | 12.43% | -0.98 | [-1.85, -0.10] | 0.035872 | loss |
| e3c-capture-off_vs_e3b-replay-detach__fast_only | 4096 | 100.00% | 100.00% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3c-capture-off_vs_e3b-replay-detach__noisy_key | 4096 | 12.89% | 12.89% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3c-capture-off_vs_e3b-replay-detach__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3c-capture-off_vs_e3b-replay-detach__shuffled_memory | 4096 | 13.16% | 13.16% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e3c-capture-off_vs_e3b-replay-detach__no_write | 4096 | 11.45% | 12.16% | -0.71 | [-1.59, +0.20] | 0.132691 | loss |
| e3c-capture-slow_vs_e3c-capture-off__slow_only | 4096 | 93.48% | 11.45% | +82.03 | [+80.79, +83.25] | 0 | gain |
| e3c-capture-learned_vs_e3c-capture-slow__slow_only | 4096 | 94.26% | 93.48% | +0.78 | [+0.05, +1.56] | 0.048791 | gain |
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

## Notes

- `slow_only` (engram arms) is the pre-registered slow-only consolidation plug: fast readout off, slow readout on. `slow_only_matched` is the E3/E3b post-hoc diagnostic carried over (slow direction rescaled to the fast readout amplitude; for E3c arms the default readout already uses unit amplitude, so the two nearly coincide).
- `e3c-capture-off` is the pre-registered ablation control: identical bank, cascade and readout plumbing with the transfer ablated (w2 stays zero).
- All E3c constants (three variants with exact capture rules and frozen/detached tensors, taskbed, engram geometry, arms, budgets, co-primary endpoints with the -2 pp non-inferiority margin, Holm m=2 families, learnability gate, verdict rules) were fixed in `plastic_8k_2l_e3c.py` + `configs/plastic_8k_2l_e3c.json` + `plastic_8k_2l_e3c_protocol.md` before any fast or exploratory-mid training.
- E3/E3b reference arms and their eval JSONs are read-only (sha256 verified in `ref_check`); parent module/config/protocol hashes were verified unchanged in audit.
- No text data is used (no frozen ruler, no text NTP in the mix); frozen v1/v2 task files are never opened; frozen v1 meta sha check (013f9f75d411f01f) is part of audit.
- Fast is a 300-step smoke/learnability gate only (NOT semantic evidence); exploratory mid (if run) is 4,883 steps = 20,000,768 tokens in an isolated snapshot, single seed, NOT pre-registered evidence.

