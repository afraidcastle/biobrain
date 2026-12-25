# E6 bidirectional consolidation + capture-on-replay + metaplasticity — budget `fast` (card t_b8deb988)

_created 2026-12-25T11:57:11Z - single seed 20261224 - 2L/8k skeleton - local only (fast); E3/E3b/E3c refs read-only_

**Evidence class:** FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE — 300 steps x 4,096 = 1,228,800 tokens (0.17 tok/param, far below any capability budget); plumbing/learnability smoke only, NOT semantic evidence about bidirectional consolidation / capture-on-replay / metaplasticity.

## Verdict

- budget verdict: **fast**
- reading: **LEARNABLE_RUN_MID**
- pre-registered fast learnability gate: **PASSED** (LEARNABLE_RUN_MID)
- mechanism readings: {"M1": "NOT_READ_AT_FAST", "M2": "NOT_READ_AT_FAST", "M3": "NOT_READ_AT_FAST", "supported_mechanisms": []}
- falsification reading: **NOT_READ_AT_FAST**
- retention guard [e6-bidir]: **False** (true=0.993896, fast_only=1.0, slow_only=0.956055, no_write=0.117676, mask=0.114746, shuffled=0.131104)
- retention guard [e6-bidir-off]: **False** (true=0.996582, fast_only=1.0, slow_only=0.934814, no_write=0.119141, mask=0.114746, shuffled=0.13208)
- retention guard [e6-capture-on-replay]: **True** (true=0.999512, fast_only=1.0, slow_only=0.969727, no_write=0.11792, mask=0.114746, shuffled=0.131836)
- retention guard [e6-metaplastic]: **False** (true=0.995361, fast_only=1.0, slow_only=0.915039, no_write=0.115723, mask=0.114746, shuffled=0.132568)
- E3c capture-off reference ablation: {"e3c-capture-off": {"slow_only_top1": 0.114502, "true_top1": 1.0, "fast_only_top1": 1.0, "slow_only_at_or_below_floor_25": true, "true_equals_fast_only_within_2pp": true, "ok": true}}
- reading detail: {"primary": "not read at fast (fast is a 1.23M-token smoke; endpoints are defined on the exploratory mid run)", "secondary": {"e6-bidir-off": "not read at fast", "e6-capture-on-replay": "not read at fast", "e6-metaplastic": "not read at fast"}, "mechanisms": "not read at fast"}

## Mechanism variants (forward-time detached; 0 new parameters)

| arm | role | capture mode | capture event / signal | slow-term CE gradient reaches | slow-term CE gradient zero |
|---|---|---|---|---|---|
| e6-bidir | PRIMARY confirmatory candidate (MECH1 slow->fast feedback) | boundary | identical E3c boundary capture at first token of chunk 1 (global pos 256); slow->fast feedback bias applied at every read; S_t = 1 at the boundary event (unchanged E3c capture-slow) | none | ALL parameters (w_k, ln_k, ln_v, w_v, cleanup, gate_mlp, w_out, slow_scale, tok_emb/backbone, bank keys/values, W1 buffer, w2 state, tag state) |
| e6-bidir-off | CONTROL (slow->fast feedback ablated; one-way E3c) | boundary | identical E3c boundary capture; feedback gain forced to 0; S_t = 1 at the boundary event (unchanged E3c capture-slow) | none | ALL parameters (same isolation as e6-bidir) |
| e6-capture-on-replay | MECH2 candidate (replay/reactivation-opened capture window) | replay | replay/reactivation event at each chunk-1 cue key read whose fast bank read recognizes a stored engram (s_max >= 0.9, gate >= 0.25); the recognized slot's stored (key,value,utility) is replayed into the cascade and the capture fires AT that event; no boundary marker; replay schedule = every cue key position in cue order (<= 8/episode), priority weight w_rep = clamp(slot utility, 0.05, 1.0); S_t = 1 at each replay event; phase-0 tag residue decays over the 241-token gap (window W) and is transferred at the first replay; plugs: replay_no_capture (S=0, w2 stays zero), capture_no_replay (replay events off, boundary capture only == E3c capture-slow) | none | ALL parameters (same isolation as e6-bidir) |
| e6-metaplastic | MECH3 candidate (prior tag/capture history -> adaptive plasticity threshold) | novelty_meta | endogenous novelty capture at each engram write event with write novelty n_t = clamp(1 - max_sim_before_write, 0.05, 1) >= 0.5 (identical E3c capture-learned); the soft-threshold induction threshold adapts with prior capture history c_k (number of prior captures in the episode): theta_k = theta0 * (1 + ALPHA_META * c_k / 7), theta0 = 0.25, ALPHA_META = 0.5 (range [0.25, 0.375]); no hand marker; 0 new params; control plug meta_random = per-episode random permutation of the same threshold ladder (exact matched mean/multiset); S_t = 1[n_t >= 0.5] per write event (unchanged E3c) | none | ALL parameters (same isolation as e6-bidir) |

- MECH1 bidir: u_slow = F.normalize(((q.detach() @ W1) @ w2).detach()); b_fb = BETA_FB * u_slow (dv=64, detached); r_fast_fb = gate * (r + b_fb); r_slow = gate * u_slow * 1.0; out = F.linear(r_fast_fb, w_out) + F.linear(r_slow, w_out.detach()); u_slow built from q.detach(), W1.detach(), w2.detach(); slow-term CE reaches zero parameters; fast=off zeroes r_fast_fb (incl. b_fb); slow=off zeroes r_slow and b_fb.
- MECH2 capture-on-replay: at each chunk-1 cue key read (global pos >= CTX): s_max >= 0.9 and gate >= 0.25 on the final cleanup read; recognized slot = final top-1 slot (occ-only, gate includes occ); schedule: one replay opportunity per cue key position in chunk 1, processed online in ascending token position per episode; <= REPLAY_K_MAX = 8 replay events per episode; priority: w_rep = clamp(slot utility, 0.05, 1.0) multiplies the renewed eligibility deposit (E3 write-novelty util stored per slot); e <- e*exp(-dt/tau_e) + eta_e*w_rep*(k_slot@W1 outer v_slot); g_ind = e*sigmoid(kappa*(|e|-theta)); tau <- tau*exp(-dt/W) + g_ind; capture S=1: w2 <- w2*exp(-dt/tau_slow) + eta_capture*tau_now; tau <- 0; slow readout at that query uses post-replay w2; chunk-0 tag residue decays over the 241-token gap (W) and is transferred at the first replay event.
- MECH3 metaplastic: capture at each write event with write novelty n_t >= 0.5; c_k = number of prior capture events S_j=1 (j<k) in the episode; theta_k = theta0 * (1 + ALPHA_META * c_k / 7); g_ind = e*sigmoid(kappa*(|e| - theta_k)); monotone non-decreasing in prior capture history; no hand marker; 0 new parameters; control: meta_random: per-episode deterministic random permutation of the same 8-value threshold ladder (blake2b of chunk-0 token ids, SEED 20261224, tag 619) -> exact matched mean and multiset, history order destroyed.
- e6-delayed: **DEFERRED** — <=4-arm pre-registered budget used by the three named mechanisms + the bidir-off control; optional delayed-consolidation probe deferred to a follow-up card and not trained/evaluated here.
- The slow readout is isolated and amplitude-calibrated: `r_slow = gate.detach() * normalize((q.detach() @ W1) @ w2) * 1.0` (capture-on-replay: `w2` after that query's replay capture); `out = F.linear(r_fast, w_out) + F.linear(r_slow, w_out.detach())`; for e6-bidir `r_fast = gate * (r + BETA_FB * u_slow)`. `_replay` inherited from E3 is never called.
- E3 (`2l-p0`, `2l-p1`, `e3-engram-replay`, `e3-engram-matched`), E3b (`e3b-replay-detach`, `e3b-replay-frozen-fast`, `e3b-replay-signal`) and E3c (`e3c-capture-slow`, `e3c-capture-learned`, `e3c-capture-off`) references are read-only artifacts (sha256-verified).

## Task and mechanism

- synthetic associative recall identical to E3/E3c: 8 key->value pairs written in chunk 0 (single-token keys from 8 symbols, values uniform from 8 symbols, fresh mapping per episode); 8 queries in chunk 1 after a 241-token cross-boundary memory gap; chance top-1 = 0.125.
- fast engram bank (unchanged): 32 slots, sparse key d_k=512 top-k=16, value d_v=64, top-2 read, K=3 cleanup readout, content-feature gate; novelty alloc rule tau=0.5.
- capture cascade in the rank-16 slow basis (E4 rule, unchanged): tau_e=4.0, window W=256.0 tokens, tau_slow=4096.0, induction kappa=4.0, theta=0.25, eta_e=1.0, eta_capture=1.0; write key positions [1, 3, 5, 7, 9, 11, 13, 15], value positions [2, 4, 6, 8, 10, 12, 14, 16]; boundary pos 256.

## Arms and efficiency

| arm | status | variant | capture_mode | params | added | FLOPs/tok | train s | tok/s | peak VRAM MiB |
|---|---|---|---|---|---|---|---|---|---|
| 2l-p0 | REUSED_E3_REF_READ_ONLY | None | None | 6786816 | 0 | 13764096 | 6.97 | 176266.4 | 299.2 |
| 2l-p1 | REUSED_E3_REF_READ_ONLY | None | None | 7574800 | 787984 | 16254464 | 20.99 | 58529.6 | 635.8 |
| e3-engram-replay | REUSED_E3_REF_READ_ONLY | e3 | None | 7066922 | 280106 | 13796808 | 23.02 | 53378.0 | 322.6 |
| e3-engram-matched | REUSED_E3_REF_READ_ONLY | e3 | None | 7066922 | 280106 | 13796808 | 23.05 | 53307.2 | 322.6 |
| e3b-replay-detach | REUSED_E3B_REF_READ_ONLY | detach | None | 7066922 | 280106 | 13796808 | 19.93 | 61641.2 | 322.1 |
| e3b-replay-frozen-fast | REUSED_E3B_REF_READ_ONLY | frozen_fast | None | 7066922 | 280106 | 13796808 | 20.34 | 60424.1 | 322.1 |
| e3b-replay-signal | REUSED_E3B_REF_READ_ONLY | signal | None | 7066922 | 280106 | 13796808 | 21.06 | 58334.7 | 323.9 |
| e3c-capture-slow | REUSED_E3C_REF_READ_ONLY | capture_slow | boundary | 7066922 | 280106 | 13796078 | 24.8 | 49551.5 | 322.0 |
| e3c-capture-learned | REUSED_E3C_REF_READ_ONLY | capture_learned | novelty | 7066922 | 280106 | 13796078 | 27.24 | 45110.1 | 321.9 |
| e3c-capture-off | REUSED_E3C_REF_READ_ONLY | capture_off | off | 7066922 | 280106 | 13796078 | 22.8 | 53905.4 | 321.9 |
| e6-bidir | NEW_E6_ARM | bidir | boundary | 7066922 | 280106 | 13796080 | 24.01 | 51175.4 | 322.0 |
| e6-bidir-off | NEW_E6_ARM | bidir_off | boundary | 7066922 | 280106 | 13796078 | 26.54 | 46300.5 | 322.0 |
| e6-capture-on-replay | NEW_E6_ARM | capture_on_replay | replay | 7066922 | 280106 | 13796584 | 36.09 | 34052.2 | 322.0 |
| e6-metaplastic | NEW_E6_ARM | metaplastic | novelty_meta | 7066922 | 280106 | 13796152 | 28.66 | 42870.7 | 321.9 |

- efficiency accounting: added params 280106 (all E6 variants +0 vs E3/E3c/E3d) vs dense parent plastic 787984; base cascade FLOPs/token by arm {'e6-bidir': 31982, 'e6-bidir-off': 31982, 'e6-capture-on-replay': 32024, 'e6-metaplastic': 32024}; mechanism FLOPs/token {'e6-bidir': 2, 'e6-bidir-off': 0, 'e6-capture-on-replay': 464, 'e6-metaplastic': 32}; total added FLOPs/token {'e6-bidir': 31984, 'e6-bidir-off': 31982, 'e6-capture-on-replay': 32488, 'e6-metaplastic': 32056}; total FLOPs/token {'e6-bidir': 13796080, 'e6-bidir-off': 13796078, 'e6-capture-on-replay': 13796584, 'e6-metaplastic': 13796152} vs dense parent 16254464.
- state: fast bank capacity 2560 floats (active 8 slots 640), slow consolidated state 1024 floats + cascade trace 2048 floats per episode + fixed basis 8192 floats; **new persistent state floats = 0**; dense parent fast state 32768 floats.

## Mechanism diagnostics (new arms, dev `true` + extra control conditions)

| arm | fb_norm | fb_cos_r | rep_events | rep_frac_cues | rep_s_max | rep_w | cap_e6_theta | cap_events | n_captures | slow_w2_norm | extra conditions (top1) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| e6-bidir | 0.25 | 0.42898 | None | None | None | None | None | 8.0 | 8.0 | 0.031205 | fb_off_true=99.73%, fb_off_slow_only=95.61% |
| e6-bidir-off | 0.0 | 0.0 | None | None | None | None | None | 8.0 | 8.0 | 0.028166 | - |
| e6-capture-on-replay | 0.0 | 0.0 | 64.0 | 0.5 | 0.99961 | 0.994161 | None | 64.0 | 64.0 | 0.0 | replay_no_capture_true=100.00%, replay_no_capture_slow_only=11.79%, capture_no_replay_true=99.90%, capture_no_replay_slow_only=95.83% |
| e6-metaplastic | 0.0 | 0.0 | None | None | None | None | 0.3125 | 64.0 | 128.0 | 0.122526 | meta_random_true=99.76%, meta_random_slow_only=93.21% |

## Condition table (top-1 accuracy; chance 12.5%)

| arm | true | wrong_value | noisy_key | mask_key | shuffled_memory | random_write | no_write | slow_only | fast_only | gateoff | slow_only_matched | fb_off_true | fb_off_slow_only | replay_no_capture_true | replay_no_capture_slow_only | capture_no_replay_true | capture_no_replay_slow_only | meta_random_true | meta_random_slow_only |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2l-p0 | 11.50% | 11.62% | 11.47% | 11.47% | 11.50% | 11.50% | 11.50% | - | - | - | - | - | - | - | - | - | - | - | - |
| 2l-p1 | 11.38% | 11.60% | 11.52% | 11.47% | 11.35% | 11.38% | 11.45% | - | - | - | - | - | - | - | - | - | - | - | - |
| e3-engram-replay | 100.00% | 12.08% | 12.89% | 11.47% | 13.16% | 13.06% | 11.84% | 12.18% | 100.00% | 11.84% | 80.91% | - | - | - | - | - | - | - | - |
| e3-engram-matched | 100.00% | 12.08% | 12.89% | 11.47% | 13.16% | 13.06% | 11.45% | 11.40% | 100.00% | 11.45% | 12.52% | - | - | - | - | - | - | - | - |
| e3b-replay-detach | 100.00% | 12.08% | 12.89% | 11.47% | 13.16% | 13.06% | 12.16% | 12.43% | 100.00% | 12.16% | 97.80% | - | - | - | - | - | - | - | - |
| e3b-replay-frozen-fast | 100.00% | 12.08% | 12.89% | 11.47% | 13.16% | 13.06% | 11.74% | 11.94% | 100.00% | 11.74% | 98.34% | - | - | - | - | - | - | - | - |
| e3b-replay-signal | 100.00% | 12.08% | 12.89% | 11.47% | 13.16% | 13.06% | 11.52% | 11.52% | 100.00% | 11.52% | 90.53% | - | - | - | - | - | - | - | - |
| e3c-capture-slow | 99.66% | 12.01% | 12.79% | 11.47% | 13.21% | 13.09% | 11.91% | 93.48% | 100.00% | 11.91% | 93.46% | - | - | - | - | - | - | - | - |
| e3c-capture-learned | 99.88% | 12.11% | 12.84% | 11.47% | 13.18% | 13.06% | 12.26% | 94.26% | 100.00% | 12.26% | 94.26% | - | - | - | - | - | - | - | - |
| e3c-capture-off | 100.00% | 12.08% | 12.89% | 11.47% | 13.16% | 13.06% | 11.45% | 11.45% | 100.00% | 11.45% | 11.45% | - | - | - | - | - | - | - | - |
| e6-bidir | 99.39% | 12.04% | 12.84% | 11.47% | 13.11% | 13.06% | 11.77% | 95.61% | 100.00% | 11.77% | 95.61% | 99.73% | 95.61% | - | - | - | - | - | - |
| e6-bidir-off | 99.66% | 12.01% | 12.79% | 11.47% | 13.21% | 13.09% | 11.91% | 93.48% | 100.00% | 11.91% | 93.46% | - | - | - | - | - | - | - | - |
| e6-capture-on-replay | 99.95% | 12.08% | 12.82% | 11.47% | 13.18% | 13.04% | 11.79% | 96.97% | 100.00% | 11.79% | 96.97% | - | - | 100.00% | 11.79% | 99.90% | 95.83% | - | - |
| e6-metaplastic | 99.54% | 12.04% | 12.82% | 11.47% | 13.26% | 13.09% | 11.57% | 91.50% | 100.00% | 11.57% | 91.48% | - | - | - | - | - | - | 99.76% | 93.21% |

## Key-separation / capture diagnostics (dev `true` pass; new arms + E3/E3b/E3c refs)

| arm | write_key_pair_cos | bank_key_pair_cos | write_novelty | write_max_sim_pre | read_s_max | read_gate | cap_tag_norm | slow_w2_norm | slow_r_norm | slow_dir_r_cos |
|---|---|---|---|---|---|---|---|---|---|---|
| 2l-p0 | - | - | - | - | - | - | - | - | - | - |
| 2l-p1 | - | - | - | - | - | - | - | - | - | - |
| e3-engram-replay | - | - | 0.989271 | 0.010729 | 0.999015 | 0.559199 | - | 0.276629 | 0.002587 | 0.741356 |
| e3-engram-matched | - | - | 0.994584 | 0.005416 | 0.999226 | 0.559111 | - | 0.165084 | 0.000392 | 0.008468 |
| e3b-replay-detach | 0.682808 | 0.000862 | 0.996982 | 0.003018 | 0.999202 | 0.559902 | - | 0.139216 | 0.000527 | 0.859408 |
| e3b-replay-frozen-fast | 0.650328 | 0.00045 | 0.998426 | 0.001574 | 0.999228 | 0.560079 | - | 0.14056 | 0.000526 | 0.875393 |
| e3b-replay-signal | 0.000372 | 0.0 | 1.0 | 0.0 | 0.999084 | 0.559867 | - | 0.159683 | 0.000764 | 0.778942 |
| e3c-capture-slow | 0.667514 | 0.00112 | 0.996081 | 0.003919 | 0.999687 | 0.556307 | 0.056332 | 0.028166 | 0.278153 | 0.418009 |
| e3c-capture-learned | 0.660841 | 0.001119 | 0.996084 | 0.003916 | 0.999665 | 0.557508 | 0.031628 | 0.156945 | 0.557508 | 0.852424 |
| e3c-capture-off | 0.665292 | 0.000835 | 0.997077 | 0.002923 | 0.999124 | 0.560161 | - | 0.0 | 0.0 | 0.0 |
| e6-bidir | 0.674823 | 0.002677 | 0.9915 | 0.0085 | 0.999499 | 0.551263 | 0.062411 | 0.031205 | 0.275631 | 0.42898 |
| e6-bidir-off | 0.667514 | 0.00112 | 0.996081 | 0.003919 | 0.999687 | 0.556307 | 0.056332 | 0.028166 | 0.278153 | 0.418009 |
| e6-capture-on-replay | 0.683891 | 0.001851 | 0.994161 | 0.005839 | 0.99961 | 0.553568 | 0.033376 | 0.0 | 0.276784 | 0.437222 |
| e6-metaplastic | 0.638264 | 0.0 | 1.0 | 0.0 | 0.999745 | 0.559466 | 0.024758 | 0.122526 | 0.559466 | 0.807845 |

## Co-primary family — primary arm `e6-bidir` (Holm m=2; E-A non-inferiority: diff >= -2 pp, both 95% CIs lower > -2 pp, bootstrap p Holm<.05; E-B/M: diff>0, both CIs exclude 0, McNemar Holm p<.05, winner >= 25%)

| comparison | kind | condition | n | A | B | diff pp | cluster CI pp | task CI pp | McNemar p | p_for_holm | Holm p | cleared | above floor | informative |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e6-bidir_vs_e3c-capture-slow | non_inferiority | true | 4096 | 99.39% | 99.66% | -0.27 | [-0.49, -0.07] | [-0.49, -0.07] | 0.019211 | 0.00025 | 0.00025 | **True** | True | True |
| e6-bidir_vs_e3-engram-matched | superiority | slow_only | 4096 | 95.61% | 11.40% | +84.20 | [+83.08, +85.35] | [+83.08, +85.28] | 0 | 0 | 0 | **True** | True | True |

## Arm family — `e6-bidir-off` (Holm m=2; E-A non-inferiority: diff >= -2 pp, both 95% CIs lower > -2 pp, bootstrap p Holm<.05; E-B/M: diff>0, both CIs exclude 0, McNemar Holm p<.05, winner >= 25%)

| comparison | kind | condition | n | A | B | diff pp | cluster CI pp | task CI pp | McNemar p | p_for_holm | Holm p | cleared | above floor | informative |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e6-bidir-off_vs_e3c-capture-slow | non_inferiority | true | 4096 | 99.66% | 99.66% | +0.00 | [+0.00, +0.00] | [+0.00, +0.00] | 1 | 0.00025 | 0.00025 | **True** | True | True |
| e6-bidir-off_vs_e3-engram-matched | superiority | slow_only | 4096 | 93.48% | 11.40% | +82.08 | [+80.83, +83.30] | [+80.86, +83.25] | 0 | 0 | 0 | **True** | True | True |

## Arm family — `e6-capture-on-replay` (Holm m=2; E-A non-inferiority: diff >= -2 pp, both 95% CIs lower > -2 pp, bootstrap p Holm<.05; E-B/M: diff>0, both CIs exclude 0, McNemar Holm p<.05, winner >= 25%)

| comparison | kind | condition | n | A | B | diff pp | cluster CI pp | task CI pp | McNemar p | p_for_holm | Holm p | cleared | above floor | informative |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e6-capture-on-replay_vs_e3c-capture-slow | non_inferiority | true | 4096 | 99.95% | 99.66% | +0.29 | [+0.12, +0.49] | [+0.12, +0.49] | 0.004181 | 0.00025 | 0.00025 | **True** | True | True |
| e6-capture-on-replay_vs_e3-engram-matched | superiority | slow_only | 4096 | 96.97% | 11.40% | +85.57 | [+84.47, +86.65] | [+84.50, +86.67] | 0 | 0 | 0 | **True** | True | True |

## Arm family — `e6-metaplastic` (Holm m=2; E-A non-inferiority: diff >= -2 pp, both 95% CIs lower > -2 pp, bootstrap p Holm<.05; E-B/M: diff>0, both CIs exclude 0, McNemar Holm p<.05, winner >= 25%)

| comparison | kind | condition | n | A | B | diff pp | cluster CI pp | task CI pp | McNemar p | p_for_holm | Holm p | cleared | above floor | informative |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e6-metaplastic_vs_e3c-capture-slow | non_inferiority | true | 4096 | 99.54% | 99.66% | -0.12 | [-0.32, +0.05] | [-0.32, +0.07] | 0.301758 | 0.00025 | 0.00025 | **True** | True | True |
| e6-metaplastic_vs_e3-engram-matched | superiority | slow_only | 4096 | 91.50% | 11.40% | +80.10 | [+78.91, +81.32] | [+78.86, +81.35] | 0 | 0 | 0 | **True** | True | True |

## Mechanism-specific family (M1 bidir feedback, M2 capture-on-replay vs boundary, M3 metaplastic vs meta_random plug) (Holm m=3; E-A non-inferiority: diff >= -2 pp, both 95% CIs lower > -2 pp, bootstrap p Holm<.05; E-B/M: diff>0, both CIs exclude 0, McNemar Holm p<.05, winner >= 25%)

| comparison | kind | condition | n | A | B | diff pp | cluster CI pp | task CI pp | McNemar p | p_for_holm | Holm p | cleared | above floor | informative |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e6-bidir_vs_e6-bidir-off | paired_superiority_and_ni | true | 4096 | 99.39% | 99.66% | -0.27 | [-0.49, -0.07] | [-0.49, -0.07] | 0.019211 | 0.019211 | 0.019211 | **False** | True | False |
| e6-capture-on-replay_vs_e3c-capture-slow | paired_superiority | slow_only | 4096 | 96.97% | 93.48% | +3.49 | [+2.81, +4.22] | [+2.73, +4.30] | 0 | 0 | 0 | **True** | True | True |
| e6-metaplastic_vs_e6-metaplastic@meta_random | within_checkpoint_plug_control | slow_only | 4096 | 91.50% | 93.21% | -1.71 | [-2.20, -1.25] | [-2.22, -1.22] | 0 | 0 | 0 | **False** | True | False |

## Mechanism readings (pre-registered)

- M1: **NOT_READ_AT_FAST**; M2: **NOT_READ_AT_FAST**; M3: **NOT_READ_AT_FAST**; supported mechanisms: []
- rule: BIDIRECTIONAL_CONSOLIDATION_SUPPORTED: primary clears E-A (NI -2pp) + E-B (informative >=25% floor), retention guard healthy, AND M1 (bidir vs bidir-off true) cleared gain; BIDIRECTIONAL_NONINFERIOR_NO_GAIN: primary clears both endpoints + healthy but M1 not cleared; BIDIRECTIONAL_INTERFERENCE_FAST_DELIVERY_LOST: E-A not cleared; REPLAY/META mechanisms: their own arm must clear both co-primary endpoints + healthy AND M2/M3 mechanism contrast cleared; any secondary mechanism clearing while primary does not -> SECONDARY_MECHANISM_CLEARS_NEEDS_REPLICATION (no 6L port without approval).

## Learnability gate (pre-registered; new arms)

| arm | tail CE | true | shuffled | no_write | crit i | true vs shuffled (diff pp, p) | crit ii | crit iii | learnable |
|---|---|---|---|---|---|---|---|---|---|
| e6-bidir | 0.9018 | 99.39% | 13.11% | 11.77% | True | +86.28, 0 | True | True | True |
| e6-bidir-off | 0.9044 | 99.66% | 13.21% | 11.91% | True | +86.45, 0 | True | True | True |
| e6-capture-on-replay | 0.9083 | 99.95% | 13.18% | 11.79% | True | +86.77, 0 | True | True | True |
| e6-metaplastic | 0.9153 | 99.54% | 13.26% | 11.57% | True | +86.28, 0 | True | True | True |

- plain no-state E3 ref `2l-p0` true top-1: 0.11499 (crit iv at floor <= 20%: True)

## Retention guard (per new arm, pre-registered)

| arm | true | fast_only | slow_only | no_write | mask_key | noisy_key | shuffled | true>shuffled p | slow vs fast_only no-harm | gate selectivity | healthy |
|---|---|---|---|---|---|---|---|---|---|---|---|
| e6-bidir | 99.39% | 100.00% | 95.61% | 11.77% | 11.47% | 12.84% | 13.11% | 0 | False | True | **False** |
| e6-bidir-off | 99.66% | 100.00% | 93.48% | 11.91% | 11.47% | 12.79% | 13.21% | 0 | False | True | **False** |
| e6-capture-on-replay | 99.95% | 100.00% | 96.97% | 11.79% | 11.47% | 12.82% | 13.18% | 0 | True | True | **True** |
| e6-metaplastic | 99.54% | 100.00% | 91.50% | 11.57% | 11.47% | 12.82% | 13.26% | 0 | False | True | **False** |

## Secondary / controls (descriptive, not confirmatory)

| comparison | n | A | B | diff pp | cluster CI pp | McNemar p | direction |
|---|---|---|---|---|---|---|---|
| e6-bidir_vs_2l-p0__true | 4096 | 99.39% | 11.50% | +87.89 | [+86.91, +88.89] | 0 | gain |
| e6-bidir_vs_2l-p0__noisy_key | 4096 | 12.84% | 11.47% | +1.37 | [-0.10, +2.88] | 0.063972 | gain |
| e6-bidir_vs_2l-p0__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e6-bidir_vs_2l-p0__shuffled_memory | 4096 | 13.11% | 11.50% | +1.61 | [+0.17, +3.03] | 0.031127 | gain |
| e6-bidir_vs_2l-p0__no_write | 4096 | 11.77% | 11.50% | +0.27 | [-0.32, +0.85] | 0.392988 | gain |
| e6-bidir_vs_2l-p1__true | 4096 | 99.39% | 11.38% | +88.01 | [+87.01, +89.01] | 0 | gain |
| e6-bidir_vs_2l-p1__noisy_key | 4096 | 12.84% | 11.52% | +1.32 | [-0.12, +2.83] | 0.074923 | gain |
| e6-bidir_vs_2l-p1__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e6-bidir_vs_2l-p1__shuffled_memory | 4096 | 13.11% | 11.35% | +1.76 | [+0.34, +3.17] | 0.018542 | gain |
| e6-bidir_vs_2l-p1__no_write | 4096 | 11.77% | 11.45% | +0.32 | [-0.22, +0.90] | 0.301683 | gain |
| e6-bidir_vs_e3-engram-replay__true | 4096 | 99.39% | 100.00% | -0.61 | [-0.85, -0.39] | 0 | loss |
| e6-bidir_vs_e3-engram-replay__slow_only | 4096 | 95.61% | 12.18% | +83.42 | [+82.30, +84.57] | 0 | gain |
| e6-bidir_vs_e3-engram-replay__noisy_key | 4096 | 12.84% | 12.89% | -0.05 | [-0.20, +0.07] | 0.753906 | loss |
| e6-bidir_vs_e3-engram-replay__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e6-bidir_vs_e3-engram-replay__shuffled_memory | 4096 | 13.11% | 13.16% | -0.05 | [-0.22, +0.12] | 0.774414 | loss |
| e6-bidir_vs_e3-engram-replay__no_write | 4096 | 11.77% | 11.84% | -0.07 | [-0.61, +0.49] | 0.863415 | loss |
| e6-bidir_vs_e3-engram-matched__true | 4096 | 99.39% | 100.00% | -0.61 | [-0.85, -0.39] | 0 | loss |
| e6-bidir_vs_e3-engram-matched__slow_only | 4096 | 95.61% | 11.40% | +84.20 | [+83.08, +85.35] | 0 | gain |
| e6-bidir_vs_e3-engram-matched__fast_only | 4096 | 100.00% | 100.00% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e6-bidir_vs_e3-engram-matched__noisy_key | 4096 | 12.84% | 12.89% | -0.05 | [-0.20, +0.07] | 0.753906 | loss |
| e6-bidir_vs_e3-engram-matched__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e6-bidir_vs_e3-engram-matched__shuffled_memory | 4096 | 13.11% | 13.16% | -0.05 | [-0.22, +0.12] | 0.774414 | loss |
| e6-bidir_vs_e3-engram-matched__no_write | 4096 | 11.77% | 11.45% | +0.32 | [-0.12, +0.78] | 0.182077 | gain |
| e6-bidir_vs_e3b-replay-detach__true | 4096 | 99.39% | 100.00% | -0.61 | [-0.85, -0.39] | 0 | loss |
| e6-bidir_vs_e3b-replay-detach__slow_only | 4096 | 95.61% | 12.43% | +83.18 | [+82.01, +84.35] | 0 | gain |
| e6-bidir_vs_e3b-replay-detach__fast_only | 4096 | 100.00% | 100.00% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e6-bidir_vs_e3b-replay-detach__noisy_key | 4096 | 12.84% | 12.89% | -0.05 | [-0.20, +0.07] | 0.753906 | loss |
| e6-bidir_vs_e3b-replay-detach__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e6-bidir_vs_e3b-replay-detach__shuffled_memory | 4096 | 13.11% | 13.16% | -0.05 | [-0.22, +0.12] | 0.774414 | loss |
| e6-bidir_vs_e3b-replay-detach__no_write | 4096 | 11.77% | 12.16% | -0.39 | [-1.34, +0.59] | 0.454422 | loss |
| e6-bidir_vs_e3c-capture-slow__true | 4096 | 99.39% | 99.66% | -0.27 | [-0.49, -0.07] | 0.019211 | loss |
| e6-bidir_vs_e3c-capture-slow__slow_only | 4096 | 95.61% | 93.48% | +2.12 | [+1.44, +2.83] | 0 | gain |
| e6-bidir_vs_e3c-capture-slow__noisy_key | 4096 | 12.84% | 12.79% | +0.05 | [-0.12, +0.22] | 0.774414 | gain |
| e6-bidir_vs_e3c-capture-slow__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e6-bidir_vs_e3c-capture-slow__shuffled_memory | 4096 | 13.11% | 13.21% | -0.10 | [-0.27, +0.07] | 0.387695 | loss |
| e6-bidir_vs_e3c-capture-slow__no_write | 4096 | 11.77% | 11.91% | -0.15 | [-0.64, +0.34] | 0.653598 | loss |
| e6-bidir_vs_e3c-capture-learned__true | 4096 | 99.39% | 99.88% | -0.49 | [-0.73, -0.24] | 8.8e-05 | loss |
| e6-bidir_vs_e3c-capture-learned__slow_only | 4096 | 95.61% | 94.26% | +1.34 | [+0.58, +2.10] | 0.000916 | gain |
| e6-bidir_vs_e3c-capture-learned__noisy_key | 4096 | 12.84% | 12.84% | +0.00 | [-0.17, +0.17] | 1 | tie |
| e6-bidir_vs_e3c-capture-learned__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e6-bidir_vs_e3c-capture-learned__shuffled_memory | 4096 | 13.11% | 13.18% | -0.07 | [-0.24, +0.10] | 0.581055 | loss |
| e6-bidir_vs_e3c-capture-learned__no_write | 4096 | 11.77% | 12.26% | -0.49 | [-1.00, +0.02] | 0.084981 | loss |
| e6-bidir-off_vs_2l-p0__true | 4096 | 99.66% | 11.50% | +88.16 | [+87.21, +89.14] | 0 | gain |
| e6-bidir-off_vs_2l-p0__noisy_key | 4096 | 12.79% | 11.47% | +1.32 | [-0.12, +2.86] | 0.073937 | gain |
| e6-bidir-off_vs_2l-p0__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e6-bidir-off_vs_2l-p0__shuffled_memory | 4096 | 13.21% | 11.50% | +1.71 | [+0.24, +3.13] | 0.022566 | gain |
| e6-bidir-off_vs_2l-p0__no_write | 4096 | 11.91% | 11.50% | +0.42 | [-0.22, +1.05] | 0.221011 | gain |
| e6-bidir-off_vs_2l-p1__true | 4096 | 99.66% | 11.38% | +88.28 | [+87.31, +89.26] | 0 | gain |
| e6-bidir-off_vs_2l-p1__noisy_key | 4096 | 12.79% | 11.52% | +1.27 | [-0.17, +2.78] | 0.08623 | gain |
| e6-bidir-off_vs_2l-p1__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e6-bidir-off_vs_2l-p1__shuffled_memory | 4096 | 13.21% | 11.35% | +1.86 | [+0.41, +3.30] | 0.013167 | gain |
| e6-bidir-off_vs_2l-p1__no_write | 4096 | 11.91% | 11.45% | +0.46 | [-0.15, +1.10] | 0.165979 | gain |
| e6-bidir-off_vs_e3-engram-replay__true | 4096 | 99.66% | 100.00% | -0.34 | [-0.54, -0.17] | 0.000122 | loss |
| e6-bidir-off_vs_e3-engram-replay__slow_only | 4096 | 93.48% | 12.18% | +81.30 | [+80.10, +82.52] | 0 | gain |
| e6-bidir-off_vs_e3-engram-replay__noisy_key | 4096 | 12.79% | 12.89% | -0.10 | [-0.22, +0.00] | 0.289062 | loss |
| e6-bidir-off_vs_e3-engram-replay__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e6-bidir-off_vs_e3-engram-replay__shuffled_memory | 4096 | 13.21% | 13.16% | +0.05 | [-0.05, +0.15] | 0.625 | gain |
| e6-bidir-off_vs_e3-engram-replay__no_write | 4096 | 11.91% | 11.84% | +0.07 | [-0.44, +0.64] | 0.858119 | gain |
| e6-bidir-off_vs_e3-engram-matched__true | 4096 | 99.66% | 100.00% | -0.34 | [-0.54, -0.17] | 0.000122 | loss |
| e6-bidir-off_vs_e3-engram-matched__slow_only | 4096 | 93.48% | 11.40% | +82.08 | [+80.83, +83.30] | 0 | gain |
| e6-bidir-off_vs_e3-engram-matched__fast_only | 4096 | 100.00% | 100.00% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e6-bidir-off_vs_e3-engram-matched__noisy_key | 4096 | 12.79% | 12.89% | -0.10 | [-0.22, +0.00] | 0.289062 | loss |
| e6-bidir-off_vs_e3-engram-matched__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e6-bidir-off_vs_e3-engram-matched__shuffled_memory | 4096 | 13.21% | 13.16% | +0.05 | [-0.05, +0.15] | 0.625 | gain |
| e6-bidir-off_vs_e3-engram-matched__no_write | 4096 | 11.91% | 11.45% | +0.46 | [-0.07, +1.00] | 0.104204 | gain |
| e6-bidir-off_vs_e3b-replay-detach__true | 4096 | 99.66% | 100.00% | -0.34 | [-0.54, -0.17] | 0.000122 | loss |
| e6-bidir-off_vs_e3b-replay-detach__slow_only | 4096 | 93.48% | 12.43% | +81.05 | [+79.81, +82.28] | 0 | gain |
| e6-bidir-off_vs_e3b-replay-detach__fast_only | 4096 | 100.00% | 100.00% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e6-bidir-off_vs_e3b-replay-detach__noisy_key | 4096 | 12.79% | 12.89% | -0.10 | [-0.22, +0.00] | 0.289062 | loss |
| e6-bidir-off_vs_e3b-replay-detach__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e6-bidir-off_vs_e3b-replay-detach__shuffled_memory | 4096 | 13.21% | 13.16% | +0.05 | [-0.05, +0.15] | 0.625 | gain |
| e6-bidir-off_vs_e3b-replay-detach__no_write | 4096 | 11.91% | 12.16% | -0.24 | [-1.12, +0.64] | 0.619297 | loss |
| e6-bidir-off_vs_e3c-capture-slow__true | 4096 | 99.66% | 99.66% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e6-bidir-off_vs_e3c-capture-slow__slow_only | 4096 | 93.48% | 93.48% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e6-bidir-off_vs_e3c-capture-slow__noisy_key | 4096 | 12.79% | 12.79% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e6-bidir-off_vs_e3c-capture-slow__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e6-bidir-off_vs_e3c-capture-slow__shuffled_memory | 4096 | 13.21% | 13.21% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e6-bidir-off_vs_e3c-capture-slow__no_write | 4096 | 11.91% | 11.91% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e6-bidir-off_vs_e3c-capture-learned__true | 4096 | 99.66% | 99.88% | -0.22 | [-0.39, -0.05] | 0.022461 | loss |
| e6-bidir-off_vs_e3c-capture-learned__slow_only | 4096 | 93.48% | 94.26% | -0.78 | [-1.56, -0.05] | 0.048791 | loss |
| e6-bidir-off_vs_e3c-capture-learned__noisy_key | 4096 | 12.79% | 12.84% | -0.05 | [-0.15, +0.05] | 0.726562 | loss |
| e6-bidir-off_vs_e3c-capture-learned__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e6-bidir-off_vs_e3c-capture-learned__shuffled_memory | 4096 | 13.21% | 13.18% | +0.02 | [-0.10, +0.15] | 1 | gain |
| e6-bidir-off_vs_e3c-capture-learned__no_write | 4096 | 11.91% | 12.26% | -0.34 | [-0.68, -0.02] | 0.070394 | loss |
| e6-capture-on-replay_vs_2l-p0__true | 4096 | 99.95% | 11.50% | +88.45 | [+87.50, +89.43] | 0 | gain |
| e6-capture-on-replay_vs_2l-p0__noisy_key | 4096 | 12.82% | 11.47% | +1.34 | [-0.12, +2.90] | 0.068804 | gain |
| e6-capture-on-replay_vs_2l-p0__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e6-capture-on-replay_vs_2l-p0__shuffled_memory | 4096 | 13.18% | 11.50% | +1.68 | [+0.24, +3.12] | 0.024366 | gain |
| e6-capture-on-replay_vs_2l-p0__no_write | 4096 | 11.79% | 11.50% | +0.29 | [-0.29, +0.83] | 0.345593 | gain |
| e6-capture-on-replay_vs_2l-p1__true | 4096 | 99.95% | 11.38% | +88.57 | [+87.60, +89.58] | 0 | gain |
| e6-capture-on-replay_vs_2l-p1__noisy_key | 4096 | 12.82% | 11.52% | +1.29 | [-0.17, +2.83] | 0.080412 | gain |
| e6-capture-on-replay_vs_2l-p1__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e6-capture-on-replay_vs_2l-p1__shuffled_memory | 4096 | 13.18% | 11.35% | +1.83 | [+0.39, +3.25] | 0.014279 | gain |
| e6-capture-on-replay_vs_2l-p1__no_write | 4096 | 11.79% | 11.45% | +0.34 | [-0.22, +0.90] | 0.264893 | gain |
| e6-capture-on-replay_vs_e3-engram-replay__true | 4096 | 99.95% | 100.00% | -0.05 | [-0.12, +0.00] | 0.5 | loss |
| e6-capture-on-replay_vs_e3-engram-replay__slow_only | 4096 | 96.97% | 12.18% | +84.79 | [+83.67, +85.89] | 0 | gain |
| e6-capture-on-replay_vs_e3-engram-replay__noisy_key | 4096 | 12.82% | 12.89% | -0.07 | [-0.17, +0.00] | 0.25 | loss |
| e6-capture-on-replay_vs_e3-engram-replay__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e6-capture-on-replay_vs_e3-engram-replay__shuffled_memory | 4096 | 13.18% | 13.16% | +0.02 | [-0.07, +0.12] | 1 | gain |
| e6-capture-on-replay_vs_e3-engram-replay__no_write | 4096 | 11.79% | 11.84% | -0.05 | [-0.51, +0.41] | 0.915187 | loss |
| e6-capture-on-replay_vs_e3-engram-matched__true | 4096 | 99.95% | 100.00% | -0.05 | [-0.12, +0.00] | 0.5 | loss |
| e6-capture-on-replay_vs_e3-engram-matched__slow_only | 4096 | 96.97% | 11.40% | +85.57 | [+84.47, +86.65] | 0 | gain |
| e6-capture-on-replay_vs_e3-engram-matched__fast_only | 4096 | 100.00% | 100.00% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e6-capture-on-replay_vs_e3-engram-matched__noisy_key | 4096 | 12.82% | 12.89% | -0.07 | [-0.17, +0.00] | 0.25 | loss |
| e6-capture-on-replay_vs_e3-engram-matched__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e6-capture-on-replay_vs_e3-engram-matched__shuffled_memory | 4096 | 13.18% | 13.16% | +0.02 | [-0.07, +0.12] | 1 | gain |
| e6-capture-on-replay_vs_e3-engram-matched__no_write | 4096 | 11.79% | 11.45% | +0.34 | [-0.17, +0.83] | 0.210766 | gain |
| e6-capture-on-replay_vs_e3b-replay-detach__true | 4096 | 99.95% | 100.00% | -0.05 | [-0.12, +0.00] | 0.5 | loss |
| e6-capture-on-replay_vs_e3b-replay-detach__slow_only | 4096 | 96.97% | 12.43% | +84.55 | [+83.47, +85.64] | 0 | gain |
| e6-capture-on-replay_vs_e3b-replay-detach__fast_only | 4096 | 100.00% | 100.00% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e6-capture-on-replay_vs_e3b-replay-detach__noisy_key | 4096 | 12.82% | 12.89% | -0.07 | [-0.17, +0.00] | 0.25 | loss |
| e6-capture-on-replay_vs_e3b-replay-detach__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e6-capture-on-replay_vs_e3b-replay-detach__shuffled_memory | 4096 | 13.18% | 13.16% | +0.02 | [-0.07, +0.12] | 1 | gain |
| e6-capture-on-replay_vs_e3b-replay-detach__no_write | 4096 | 11.79% | 12.16% | -0.37 | [-1.20, +0.46] | 0.408625 | loss |
| e6-capture-on-replay_vs_e3c-capture-slow__true | 4096 | 99.95% | 99.66% | +0.29 | [+0.12, +0.49] | 0.004181 | gain |
| e6-capture-on-replay_vs_e3c-capture-slow__slow_only | 4096 | 96.97% | 93.48% | +3.49 | [+2.81, +4.22] | 0 | gain |
| e6-capture-on-replay_vs_e3c-capture-slow__noisy_key | 4096 | 12.82% | 12.79% | +0.02 | [-0.10, +0.17] | 1 | gain |
| e6-capture-on-replay_vs_e3c-capture-slow__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e6-capture-on-replay_vs_e3c-capture-slow__shuffled_memory | 4096 | 13.18% | 13.21% | -0.02 | [-0.17, +0.12] | 1 | loss |
| e6-capture-on-replay_vs_e3c-capture-slow__no_write | 4096 | 11.79% | 11.91% | -0.12 | [-0.61, +0.34] | 0.687885 | loss |
| e6-capture-on-replay_vs_e3c-capture-learned__true | 4096 | 99.95% | 99.88% | +0.07 | [-0.05, +0.20] | 0.453125 | gain |
| e6-capture-on-replay_vs_e3c-capture-learned__slow_only | 4096 | 96.97% | 94.26% | +2.71 | [+2.03, +3.42] | 0 | gain |
| e6-capture-on-replay_vs_e3c-capture-learned__noisy_key | 4096 | 12.82% | 12.84% | -0.02 | [-0.15, +0.12] | 1 | loss |
| e6-capture-on-replay_vs_e3c-capture-learned__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e6-capture-on-replay_vs_e3c-capture-learned__shuffled_memory | 4096 | 13.18% | 13.18% | +0.00 | [-0.15, +0.15] | 1 | tie |
| e6-capture-on-replay_vs_e3c-capture-learned__no_write | 4096 | 11.79% | 12.26% | -0.46 | [-0.90, -0.02] | 0.050251 | loss |
| e6-metaplastic_vs_2l-p0__true | 4096 | 99.54% | 11.50% | +88.04 | [+87.08, +89.06] | 0 | gain |
| e6-metaplastic_vs_2l-p0__noisy_key | 4096 | 12.82% | 11.47% | +1.34 | [-0.15, +2.86] | 0.068804 | gain |
| e6-metaplastic_vs_2l-p0__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e6-metaplastic_vs_2l-p0__shuffled_memory | 4096 | 13.26% | 11.50% | +1.76 | [+0.32, +3.20] | 0.018672 | gain |
| e6-metaplastic_vs_2l-p0__no_write | 4096 | 11.57% | 11.50% | +0.07 | [-0.49, +0.61] | 0.862403 | gain |
| e6-metaplastic_vs_2l-p1__true | 4096 | 99.54% | 11.38% | +88.16 | [+87.18, +89.16] | 0 | gain |
| e6-metaplastic_vs_2l-p1__noisy_key | 4096 | 12.82% | 11.52% | +1.29 | [-0.17, +2.78] | 0.080412 | gain |
| e6-metaplastic_vs_2l-p1__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e6-metaplastic_vs_2l-p1__shuffled_memory | 4096 | 13.26% | 11.35% | +1.90 | [+0.49, +3.35] | 0.010741 | gain |
| e6-metaplastic_vs_2l-p1__no_write | 4096 | 11.57% | 11.45% | +0.12 | [-0.41, +0.66] | 0.726876 | gain |
| e6-metaplastic_vs_e3-engram-replay__true | 4096 | 99.54% | 100.00% | -0.46 | [-0.68, -0.27] | 4e-06 | loss |
| e6-metaplastic_vs_e3-engram-replay__slow_only | 4096 | 91.50% | 12.18% | +79.32 | [+78.10, +80.57] | 0 | gain |
| e6-metaplastic_vs_e3-engram-replay__noisy_key | 4096 | 12.82% | 12.89% | -0.07 | [-0.22, +0.05] | 0.548828 | loss |
| e6-metaplastic_vs_e3-engram-replay__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e6-metaplastic_vs_e3-engram-replay__shuffled_memory | 4096 | 13.26% | 13.16% | +0.10 | [-0.10, +0.29] | 0.454498 | gain |
| e6-metaplastic_vs_e3-engram-replay__no_write | 4096 | 11.57% | 11.84% | -0.27 | [-0.76, +0.24] | 0.333705 | loss |
| e6-metaplastic_vs_e3-engram-matched__true | 4096 | 99.54% | 100.00% | -0.46 | [-0.68, -0.27] | 4e-06 | loss |
| e6-metaplastic_vs_e3-engram-matched__slow_only | 4096 | 91.50% | 11.40% | +80.10 | [+78.91, +81.32] | 0 | gain |
| e6-metaplastic_vs_e3-engram-matched__fast_only | 4096 | 100.00% | 100.00% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e6-metaplastic_vs_e3-engram-matched__noisy_key | 4096 | 12.82% | 12.89% | -0.07 | [-0.22, +0.05] | 0.548828 | loss |
| e6-metaplastic_vs_e3-engram-matched__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e6-metaplastic_vs_e3-engram-matched__shuffled_memory | 4096 | 13.26% | 13.16% | +0.10 | [-0.10, +0.29] | 0.454498 | gain |
| e6-metaplastic_vs_e3-engram-matched__no_write | 4096 | 11.57% | 11.45% | +0.12 | [-0.27, +0.54] | 0.639973 | gain |
| e6-metaplastic_vs_e3b-replay-detach__true | 4096 | 99.54% | 100.00% | -0.46 | [-0.68, -0.27] | 4e-06 | loss |
| e6-metaplastic_vs_e3b-replay-detach__slow_only | 4096 | 91.50% | 12.43% | +79.08 | [+77.81, +80.32] | 0 | gain |
| e6-metaplastic_vs_e3b-replay-detach__fast_only | 4096 | 100.00% | 100.00% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e6-metaplastic_vs_e3b-replay-detach__noisy_key | 4096 | 12.82% | 12.89% | -0.07 | [-0.22, +0.05] | 0.548828 | loss |
| e6-metaplastic_vs_e3b-replay-detach__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e6-metaplastic_vs_e3b-replay-detach__shuffled_memory | 4096 | 13.26% | 13.16% | +0.10 | [-0.10, +0.29] | 0.454498 | gain |
| e6-metaplastic_vs_e3b-replay-detach__no_write | 4096 | 11.57% | 12.16% | -0.59 | [-1.44, +0.32] | 0.231764 | loss |
| e6-metaplastic_vs_e3c-capture-slow__true | 4096 | 99.54% | 99.66% | -0.12 | [-0.32, +0.05] | 0.301758 | loss |
| e6-metaplastic_vs_e3c-capture-slow__slow_only | 4096 | 91.50% | 93.48% | -1.98 | [-2.73, -1.20] | 2e-06 | loss |
| e6-metaplastic_vs_e3c-capture-slow__noisy_key | 4096 | 12.82% | 12.79% | +0.02 | [-0.15, +0.20] | 1 | gain |
| e6-metaplastic_vs_e3c-capture-slow__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e6-metaplastic_vs_e3c-capture-slow__shuffled_memory | 4096 | 13.26% | 13.21% | +0.05 | [-0.15, +0.24] | 0.803619 | gain |
| e6-metaplastic_vs_e3c-capture-slow__no_write | 4096 | 11.57% | 11.91% | -0.34 | [-0.93, +0.22] | 0.307067 | loss |
| e6-metaplastic_vs_e3c-capture-learned__true | 4096 | 99.54% | 99.88% | -0.34 | [-0.56, -0.12] | 0.004344 | loss |
| e6-metaplastic_vs_e3c-capture-learned__slow_only | 4096 | 91.50% | 94.26% | -2.76 | [-3.49, -2.03] | 0 | loss |
| e6-metaplastic_vs_e3c-capture-learned__noisy_key | 4096 | 12.82% | 12.84% | -0.02 | [-0.20, +0.15] | 1 | loss |
| e6-metaplastic_vs_e3c-capture-learned__mask_key | 4096 | 11.47% | 11.47% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e6-metaplastic_vs_e3c-capture-learned__shuffled_memory | 4096 | 13.26% | 13.18% | +0.07 | [-0.12, +0.27] | 0.647606 | gain |
| e6-metaplastic_vs_e3c-capture-learned__no_write | 4096 | 11.57% | 12.26% | -0.68 | [-1.27, -0.12] | 0.03031 | loss |
| e6-bidir:true_vs_fb_off_true | 4096 | 99.39% | 99.73% | -0.34 | [-0.51, -0.17] | 0.000122 | loss |
| e6-bidir:slow_only_vs_fb_off_slow_only | 4096 | 95.61% | 95.61% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e6-capture-on-replay:true_vs_replay_no_capture_true | 4096 | 99.95% | 100.00% | -0.05 | [-0.12, +0.00] | 0.5 | loss |
| e6-capture-on-replay:slow_only_vs_replay_no_capture_slow_only | 4096 | 96.97% | 11.79% | +85.18 | [+84.06, +86.30] | 0 | gain |
| e6-capture-on-replay:true_vs_capture_no_replay_true | 4096 | 99.95% | 99.90% | +0.05 | [-0.05, +0.15] | 0.625 | gain |
| e6-capture-on-replay:slow_only_vs_capture_no_replay_slow_only | 4096 | 96.97% | 95.83% | +1.15 | [+0.56, +1.76] | 0.000437 | gain |
| e6-metaplastic:true_vs_meta_random_true | 4096 | 99.54% | 99.76% | -0.22 | [-0.39, -0.07] | 0.011719 | loss |
| e6-metaplastic:slow_only_vs_meta_random_slow_only | 4096 | 91.50% | 93.21% | -1.71 | [-2.20, -1.25] | 0 | loss |
| e3c-capture-slow_vs_e6-capture-on-replay__true | 4096 | 99.66% | 99.95% | -0.29 | [-0.49, -0.12] | 0.004181 | loss |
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
| e6-bidir_true_vs_shuffled_memory | 4096 | 99.39% | 13.11% | +86.28 | [+85.25, +87.31] | 0 | gain |
| e6-bidir_true_vs_no_write | 4096 | 99.39% | 11.77% | +87.62 | [+86.62, +88.65] | 0 | gain |
| e6-bidir_true_vs_mask_key | 4096 | 99.39% | 11.47% | +87.92 | [+86.94, +88.92] | 0 | gain |
| e6-bidir_true_vs_noisy_key | 4096 | 99.39% | 12.84% | +86.55 | [+85.42, +87.62] | 0 | gain |
| e6-bidir_true_vs_slow_only | 4096 | 99.39% | 95.61% | +3.78 | [+3.25, +4.32] | 0 | gain |
| e6-bidir_true_vs_fast_only | 4096 | 99.39% | 100.00% | -0.61 | [-0.85, -0.39] | 0 | loss |
| e6-bidir_true_vs_gateoff | 4096 | 99.39% | 11.77% | +87.62 | [+86.62, +88.65] | 0 | gain |
| e6-bidir-off_true_vs_shuffled_memory | 4096 | 99.66% | 13.21% | +86.45 | [+85.42, +87.50] | 0 | gain |
| e6-bidir-off_true_vs_no_write | 4096 | 99.66% | 11.91% | +87.74 | [+86.74, +88.77] | 0 | gain |
| e6-bidir-off_true_vs_mask_key | 4096 | 99.66% | 11.47% | +88.18 | [+87.21, +89.19] | 0 | gain |
| e6-bidir-off_true_vs_noisy_key | 4096 | 99.66% | 12.79% | +86.87 | [+85.74, +87.94] | 0 | gain |
| e6-bidir-off_true_vs_slow_only | 4096 | 99.66% | 93.48% | +6.18 | [+5.54, +6.88] | 0 | gain |
| e6-bidir-off_true_vs_fast_only | 4096 | 99.66% | 100.00% | -0.34 | [-0.54, -0.17] | 0.000122 | loss |
| e6-bidir-off_true_vs_gateoff | 4096 | 99.66% | 11.91% | +87.74 | [+86.74, +88.77] | 0 | gain |
| e6-capture-on-replay_true_vs_shuffled_memory | 4096 | 99.95% | 13.18% | +86.77 | [+85.77, +87.79] | 0 | gain |
| e6-capture-on-replay_true_vs_no_write | 4096 | 99.95% | 11.79% | +88.16 | [+87.18, +89.19] | 0 | gain |
| e6-capture-on-replay_true_vs_mask_key | 4096 | 99.95% | 11.47% | +88.48 | [+87.50, +89.48] | 0 | gain |
| e6-capture-on-replay_true_vs_noisy_key | 4096 | 99.95% | 12.82% | +87.13 | [+86.01, +88.18] | 0 | gain |
| e6-capture-on-replay_true_vs_slow_only | 4096 | 99.95% | 96.97% | +2.98 | [+2.52, +3.47] | 0 | gain |
| e6-capture-on-replay_true_vs_fast_only | 4096 | 99.95% | 100.00% | -0.05 | [-0.12, +0.00] | 0.5 | loss |
| e6-capture-on-replay_true_vs_gateoff | 4096 | 99.95% | 11.79% | +88.16 | [+87.18, +89.19] | 0 | gain |
| e6-metaplastic_true_vs_shuffled_memory | 4096 | 99.54% | 13.26% | +86.28 | [+85.25, +87.31] | 0 | gain |
| e6-metaplastic_true_vs_no_write | 4096 | 99.54% | 11.57% | +87.96 | [+87.01, +88.97] | 0 | gain |
| e6-metaplastic_true_vs_mask_key | 4096 | 99.54% | 11.47% | +88.06 | [+87.08, +89.09] | 0 | gain |
| e6-metaplastic_true_vs_noisy_key | 4096 | 99.54% | 12.82% | +86.72 | [+85.60, +87.79] | 0 | gain |
| e6-metaplastic_true_vs_slow_only | 4096 | 99.54% | 91.50% | +8.03 | [+7.32, +8.77] | 0 | gain |
| e6-metaplastic_true_vs_fast_only | 4096 | 99.54% | 100.00% | -0.46 | [-0.68, -0.27] | 4e-06 | loss |
| e6-metaplastic_true_vs_gateoff | 4096 | 99.54% | 11.57% | +87.96 | [+87.01, +88.97] | 0 | gain |

## Notes

- `slow_only` is the pre-registered slow-only plug (fast readout off; for e6-bidir the feedback bias is also off); `fast_only` turns the slow readout and feedback bias off; `slow_only_matched` is the E3/E3b post-hoc diagnostic.
- All E6 constants (3 mechanisms with exact paths/stop-grad/replay schedule/priority/monotone threshold rule + matched-mean random plug, 4 arms, taskbed, engram geometry, budgets, co-primary endpoints with -2 pp NI margin vs read-only E3c boundary, mechanism family Holm m=3, learnability gate, verdict rules) were fixed in `plastic_8k_2l_e6.py` + `configs/plastic_8k_2l_e6.json` + `plastic_8k_2l_e6_protocol.md` before any fast or exploratory-mid training.
- e6-delayed is DEFERRED (not trained/evaluated; <=4-arm budget used by the three named mechanisms + bidir-off control).
- E3/E3b/E3c reference arms and their eval JSONs are read-only (sha256 verified in `ref_check`); parent module/config/protocol hashes E3/E3b/E3c/E3d/E4 verified unchanged in audit.
- No text data is used (no frozen ruler, no text NTP in the mix); frozen v1/v2 task files are never opened; frozen v1 meta sha check (013f9f75d411f01f) is part of audit.
- Fast is a 300-step smoke/learnability gate only (NOT semantic evidence); exploratory mid (if run) is 4,883 steps = 20,000,768 tokens in an isolated snapshot, single seed, NOT pre-registered evidence.

