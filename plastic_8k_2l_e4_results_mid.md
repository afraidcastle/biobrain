# E4 tag-and-capture synaptic cascade — budget `mid` (card t_9ed5e777)

_created 2026-12-25T06:48:47Z - single seed 20261224 - 2L/8k skeleton - local only_

**Evidence class:** EXPLORATORY_MID_NOT_PREREGISTERED — 3,255 steps x 6,144 = 19,998,720 tokens, isolated snapshot, single seed 20261224; directional probe only, NOT pre-registered evidence.

## Verdict

- budget verdict: **mid**
- reading: **TAG_CAPTURE_CASCADE_SUPPORTED**
- pre-registered fast learnability gate: **PASSED** (LEARNABLE_RUN_MID)
- retention guard healthy: **True** (true=0.999756, cap_A=1.0, cap_B=0.999512, short_gap=0.999512, no_capture=0.125977, no_write=0.125977, mask=0.136719, shuffled=0.126221)

## Task and mechanism

- synthetic capture-gated long-gap retention: 768 tokens = 3 chunks x 256; chunk 0 study: block A (8 key->value pairs, pos 1..16), CAP_A slot pos 25, conflicting block B (same 8 keys/order, different values, pos 65..80), CAP_B slot pos 89; chunk 1 filler; chunk 2 probe (8 queries [CUE_MARK, key, SENT], single value token gold = captured block's value, chance 0.125). Long-gap distances: study A -> probe 497 tokens, study B -> probe 433, CAP_A -> probe 488, CAP_B -> probe 424 (all > ctx 256, cross-chunk).
- three-variable synaptic cascade: fast eligibility e (tau_e=4.0 tokens, updated by coincidence q_(t-1) (x) v_t, never read out) -> intermediate tag tau (saturating soft-threshold induction g_ind(e)=e*sigmoid(4.0(|e|-0.25)), decays with capture window W=24.0 tokens, readable) -> slow weight W (updated ONLY at a CAP_MARK capture event: W <- lam_slow W + 1.0 * S_t * tau(t), S_t = utility marker 1.0; capture consumes the tag; tau_slow=4096.0 tokens; readable). Key/value code geometry d_k=512, k-WTA 16, d_v=64 (E2/E3 sparse geometry).
- arms: `e4-cascade` (full tag+capture), `e4-tag-only` (identical layer/params/state capacity, capture transfer ablated -> W stays zero), `e4-single` (single-timescale matched-capacity: ONE state matrix 3*d_k x d_v = same 98,304 state floats, single decay tau_1=512.0 tokens, fixed orthogonal key expansion, no tag/capture), `2l-p0` plain parent reference, `2l-p1` dense fast-weight parent reference.

## Arms and efficiency

| arm | status | mode | params | added | FLOPs/tok | train s | tok/s | peak VRAM MiB |
|---|---|---|---|---|---|---|---|---|
| 2l-p0 | REUSED_PARENT_DEF | None | 6786816 | 0 | 13764096 | 76.98 | 259783.6 | 299.7 |
| 2l-p1 | REUSED_PARENT_DEF | None | 7574800 | 787984 | 16254464 | 294.4 | 67929.4 | 806.9 |
| e4-cascade | NEW_E4_ARM | cascade | 7034154 | 247338 | 13795285 | 699.0 | 28610.5 | 375.7 |
| e4-tag-only | NEW_E4_ARM | tag_only | 7034154 | 247338 | 13795285 | 733.67 | 27258.4 | 375.7 |
| e4-single | NEW_E4_ARM | single | 7034154 | 247338 | 13849045 | 574.95 | 34783.5 | 363.0 |

- params: cascade added 247338 vs E3 engram 280106 and dense parent plastic 787984 (same added params for cascade / tag-only / single; fixed random orthogonal projections are buffers, 0 trainable params).
- added FLOPs/token (analytic, amortized): cascade 31189 ({'encode': 13312.0, 'outer_write': 1365.3, 'elementwise_write': 5461.3, 'lazy_decay': 5248.0, 'read': 5632.0, 'capture': 170.7}) vs single-timescale control 84949 vs E3 engram 32712 and dense parent plastic 2490368.
- state: cascade e+tau+W = 98304 floats (393216 B fp32/episode) vs single-timescale W1 = 98304 floats (matched) vs E3 engram 1664 active floats (+ 8192 fixed basis) vs dense parent fast state 32768 floats; single-timescale fixed projection buffers 524288 floats. Active event positions 41/episode (0.05339), key support 0.03125.
- FLOPs are analytic matmul/elementwise counts (2 x MACs) amortized over the 768-token episode; the cascade layer only touches state at content-triggered event positions (16 writes + 24 key reads + 1 capture = 41). Lazy exponential decay is applied only at event positions (not every token). Python loop overhead is not in FLOPs: measured wall-clock, step time and peak VRAM are reported in results; if tag bookkeeping cancels any efficiency gain this is stated explicitly.

## Condition table (top-1 accuracy; chance 12.5%)

| arm | true | cap_A | cap_B | short_gap | no_capture | shuffled_memory | random_write | no_write | noisy_key | mask_key | wrong_value |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2l-p0 | 12.16% | 11.47% | 12.84% | 12.16% | 12.16% | 12.16% | 12.16% | 12.16% | 12.16% | 12.16% | 12.16% |
| 2l-p1 | 12.16% | 11.47% | 12.84% | 12.16% | 12.16% | 12.16% | 12.16% | 12.16% | 12.16% | 12.16% | 12.16% |
| e4-cascade | 99.98% | 100.00% | 99.95% | 99.95% | 12.60% | 12.62% | 12.84% | 12.60% | 12.13% | 13.67% | 12.70% |
| e4-tag-only | 12.16% | 11.47% | 12.84% | 12.16% | 12.16% | 12.16% | 12.16% | 12.16% | 12.16% | 12.16% | 12.16% |
| e4-single | 49.66% | 8.74% | 90.58% | 49.80% | 49.66% | 6.54% | 5.83% | 12.60% | 14.11% | 11.69% | 14.31% |

## Primary family (Holm m=4; cleared iff diff>0, both CIs exclude 0, Holm p<.05; informative gain additionally requires winner >= 2x chance = 25%)

| comparison | condition | n | A | B | diff pp | cluster CI pp | task CI pp | McNemar p | Holm p | cleared | above floor | informative |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e4-cascade_vs_e4-tag-only | true | 4096 | 99.98% | 12.16% | +87.82 | [+86.84, +88.72] | [+86.82, +88.82] | 0 | 0 | **True** | True | True |
| e4-cascade_vs_e4-single | true | 4096 | 99.98% | 49.66% | +50.32 | [+46.68, +53.98] | [+48.83, +51.83] | 0 | 0 | **True** | True | True |
| e4-cascade_vs_e4-single | cap_A | 2048 | 100.00% | 8.74% | +91.26 | [+89.75, +92.68] | [+89.99, +92.43] | 0 | 0 | **True** | True | True |
| e4-cascade_vs_2l-p0 | true | 4096 | 99.98% | 12.16% | +87.82 | [+86.84, +88.72] | [+86.82, +88.82] | 0 | 0 | **True** | True | True |

## Learnability gate (pre-registered)

| arm | tail CE | true | shuffled | no_write | cap_A | cap_B | crit i | true vs shuffled (diff pp, p) | crit ii | crit iii | learnable |
|---|---|---|---|---|---|---|---|---|---|---|---|
| e4-cascade | 0.8036 | 99.98% | 12.62% | 12.60% | 100.00% | 99.95% | True | +87.35, 0 | True | True | True |
| e4-tag-only | 2.0803 | 12.16% | 12.16% | 12.16% | 11.47% | 12.84% | False | +0.00, 1 | False | True | False |
| e4-single | 1.3166 | 49.66% | 6.54% | 12.60% | 8.74% | 90.58% | True | +43.12, 0 | True | True | True |
- plain reference `2l-p0` true top1 = 12.16% (at chance <= 20%: True)

## Capture-window sensitivity / single-timescale sweep (eval plugs)

| arm | plug | true | cap_A | cap_B |
|---|---|---|---|---|
| e4-cascade | tag_off | 99.98% | 100.00% | 99.95% |
| e4-cascade | slow_off | 12.60% | 12.45% | 12.74% |
| e4-cascade | gateoff | 12.60% | 12.45% | 12.74% |
| e4-cascade | W_8 | 97.88% | 97.90% | 97.85% |
| e4-cascade | W_12 | 99.95% | 99.95% | 99.95% |
| e4-cascade | W_16 | 100.00% | 100.00% | 100.00% |
| e4-cascade | W_32 | 99.93% | 99.95% | 99.90% |
| e4-cascade | W_48 | 99.80% | 99.85% | 99.76% |
| e4-cascade | W_96 | 99.00% | 99.76% | 98.24% |
| e4-tag-only | tag_off | 12.16% | 11.47% | 12.84% |
| e4-tag-only | slow_off | 12.16% | 11.47% | 12.84% |
| e4-tag-only | gateoff | 12.16% | 11.47% | 12.84% |
| e4-single | gateoff | 12.60% | 12.11% | 13.09% |
| e4-single | tau_16 | 12.60% | 12.11% | 13.09% |
| e4-single | tau_32 | 12.60% | 12.11% | 13.09% |
| e4-single | tau_64 | 13.48% | 12.55% | 14.40% |
| e4-single | tau_256 | 49.90% | 3.96% | 95.85% |
| e4-single | tau_512 | 49.66% | 8.74% | 90.58% |
| e4-single | tau_4096 | 49.29% | 42.43% | 56.15% |

## Capture-lag retention curve (diag; single block A + CAP_MARK at lag tokens)

| arm | lag 2 | lag 4 | lag 8 | lag 12 | lag 16 | lag 24 | lag 32 | lag 48 | lag 64 | lag 96 | lag 128 | lag 192 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e4-cascade | 99.9% | 99.9% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 99.3% | 86.2% | 29.6% | 16.1% | 12.6% |
| e4-tag-only | 12.8% | 12.8% | 12.8% | 12.8% | 12.8% | 12.8% | 12.8% | 12.8% | 12.8% | 12.8% | 12.8% | 12.8% |
| e4-single | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |

## Per-arm mechanism stats (dev true)

- `2l-p1`: 
- `e4-cascade`: read_c0_r_tag_norm=0.197285, read_c0_r_slow_norm=0.1616, read_c0_gate=0.799664, read_c0_total_norm=0.339326, write_outer_norm=1.0, tag_ind_norm=0.675072, cap_tag_norm=1.645829, cap_W_norm=1.645829, e_norm=1.286111, tau_norm=1.194998, W_norm=1.645829, tau_active_frac=0.051548, W_active_frac=0.102513, read_scale=1.249062, n_writes_per_ep=5.333333, n_captures_per_ep=0.333333, n_reads_per_ep=8.0, read_c2_r_tag_norm=0.0, read_c2_r_slow_norm=0.583783, read_c2_gate=0.83411, read_c2_total_norm=0.608581
- `e4-tag-only`: read_c0_r_tag_norm=0.461405, read_c0_r_slow_norm=0.0, read_c0_gate=0.50003, read_c0_total_norm=0.211114, write_outer_norm=0.999999, tag_ind_norm=0.467389, cap_tag_norm=1.688339, cap_W_norm=0.0, e_norm=1.61441, tau_norm=2.57235, W_norm=0.0, tau_active_frac=0.138657, W_active_frac=0.0, read_scale=0.915017, n_writes_per_ep=5.333333, n_captures_per_ep=0.333333, n_reads_per_ep=8.0, read_c2_r_tag_norm=0.0, read_c2_r_slow_norm=0.0, read_c2_gate=0.5, read_c2_total_norm=0.0
- `e4-single`: read_c0_r_tag_norm=1.450021, read_c0_r_slow_norm=0.0, read_c0_gate=0.809664, read_c0_total_norm=1.495243, write_outer_norm=1.732051, single_W1_norm=5.968445, single_W1_active_frac=0.735648, read_scale=1.211825, n_writes_per_ep=5.333333, n_captures_per_ep=0.0, n_reads_per_ep=8.0, read_c2_r_tag_norm=1.545874, read_c2_r_slow_norm=0.0, read_c2_gate=0.833257, read_c2_total_norm=1.561177

## Secondary / controls (descriptive, not confirmatory)

| comparison | n | A | B | diff pp | cluster CI pp | McNemar p | direction |
|---|---|---|---|---|---|---|---|
| e4-cascade_vs_2l-p0__true | 4096 | 99.98% | 12.16% | +87.82 | [+86.84, +88.72] | 0 | gain |
| e4-cascade_vs_2l-p0__short_gap | 4096 | 99.95% | 12.16% | +87.79 | [+86.84, +88.70] | 0 | gain |
| e4-cascade_vs_2l-p0__no_capture | 4096 | 12.60% | 12.16% | +0.44 | [-1.02, +1.85] | 0.593458 | gain |
| e4-cascade_vs_2l-p0__shuffled_memory | 4096 | 12.62% | 12.16% | +0.46 | [-0.95, +1.83] | 0.548308 | gain |
| e4-cascade_vs_2l-p0__no_write | 4096 | 12.60% | 12.16% | +0.44 | [-1.02, +1.85] | 0.593458 | gain |
| e4-cascade_vs_2l-p0__noisy_key | 4096 | 12.13% | 12.16% | -0.02 | [-1.51, +1.42] | 1 | loss |
| e4-cascade_vs_2l-p0__mask_key | 4096 | 13.67% | 12.16% | +1.51 | [+0.02, +2.98] | 0.060691 | gain |
| e4-cascade_vs_2l-p1__true | 4096 | 99.98% | 12.16% | +87.82 | [+86.84, +88.72] | 0 | gain |
| e4-cascade_vs_2l-p1__short_gap | 4096 | 99.95% | 12.16% | +87.79 | [+86.84, +88.70] | 0 | gain |
| e4-cascade_vs_2l-p1__no_capture | 4096 | 12.60% | 12.16% | +0.44 | [-1.02, +1.85] | 0.593458 | gain |
| e4-cascade_vs_2l-p1__shuffled_memory | 4096 | 12.62% | 12.16% | +0.46 | [-0.95, +1.83] | 0.548308 | gain |
| e4-cascade_vs_2l-p1__no_write | 4096 | 12.60% | 12.16% | +0.44 | [-1.02, +1.85] | 0.593458 | gain |
| e4-cascade_vs_2l-p1__noisy_key | 4096 | 12.13% | 12.16% | -0.02 | [-1.51, +1.42] | 1 | loss |
| e4-cascade_vs_2l-p1__mask_key | 4096 | 13.67% | 12.16% | +1.51 | [+0.02, +2.98] | 0.060691 | gain |
| e4-cascade_vs_e4-tag-only__true | 4096 | 99.98% | 12.16% | +87.82 | [+86.84, +88.72] | 0 | gain |
| e4-cascade_vs_e4-tag-only__short_gap | 4096 | 99.95% | 12.16% | +87.79 | [+86.84, +88.70] | 0 | gain |
| e4-cascade_vs_e4-tag-only__no_capture | 4096 | 12.60% | 12.16% | +0.44 | [-1.02, +1.85] | 0.593458 | gain |
| e4-cascade_vs_e4-tag-only__shuffled_memory | 4096 | 12.62% | 12.16% | +0.46 | [-0.95, +1.83] | 0.548308 | gain |
| e4-cascade_vs_e4-tag-only__no_write | 4096 | 12.60% | 12.16% | +0.44 | [-1.02, +1.85] | 0.593458 | gain |
| e4-cascade_vs_e4-tag-only__noisy_key | 4096 | 12.13% | 12.16% | -0.02 | [-1.51, +1.42] | 1 | loss |
| e4-cascade_vs_e4-tag-only__mask_key | 4096 | 13.67% | 12.16% | +1.51 | [+0.02, +2.98] | 0.060691 | gain |
| e4-cascade_vs_e4-single__true | 4096 | 99.98% | 49.66% | +50.32 | [+46.68, +53.98] | 0 | gain |
| e4-cascade_vs_e4-single__short_gap | 4096 | 99.95% | 49.80% | +50.15 | [+46.39, +53.96] | 0 | gain |
| e4-cascade_vs_e4-single__no_capture | 4096 | 12.60% | 49.66% | -37.06 | [-40.84, -33.28] | 0 | loss |
| e4-cascade_vs_e4-single__shuffled_memory | 4096 | 12.62% | 6.54% | +6.08 | [+5.22, +6.96] | 0 | gain |
| e4-cascade_vs_e4-single__no_write | 4096 | 12.60% | 12.60% | +0.00 | [-1.47, +1.47] | 1 | tie |
| e4-cascade_vs_e4-single__noisy_key | 4096 | 12.13% | 14.11% | -1.98 | [-3.05, -0.85] | 0.000458 | loss |
| e4-cascade_vs_e4-single__mask_key | 4096 | 13.67% | 11.69% | +1.98 | [+0.44, +3.52] | 0.013031 | gain |
| e4-tag-only_vs_e4-single__true | 4096 | 12.16% | 49.66% | -37.50 | [-41.23, -33.79] | 0 | loss |
| e4-tag-only_vs_2l-p0__true | 4096 | 12.16% | 12.16% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e4-single_vs_2l-p0__true | 4096 | 49.66% | 12.16% | +37.50 | [+33.79, +41.23] | 0 | gain |
| 2l-p1_vs_2l-p0__true | 4096 | 12.16% | 12.16% | +0.00 | [+0.00, +0.00] | 1 | tie |
| 2l-p0_true_vs_shuffled_memory | 4096 | 12.16% | 12.16% | +0.00 | [+0.00, +0.00] | 1 | tie |
| 2l-p0_true_vs_no_capture | 4096 | 12.16% | 12.16% | +0.00 | [+0.00, +0.00] | 1 | tie |
| 2l-p0_true_vs_no_write | 4096 | 12.16% | 12.16% | +0.00 | [+0.00, +0.00] | 1 | tie |
| 2l-p0_true_vs_mask_key | 4096 | 12.16% | 12.16% | +0.00 | [+0.00, +0.00] | 1 | tie |
| 2l-p0_true_vs_noisy_key | 4096 | 12.16% | 12.16% | +0.00 | [+0.00, +0.00] | 1 | tie |
| 2l-p0_true_vs_short_gap | 4096 | 12.16% | 12.16% | +0.00 | [+0.00, +0.00] | 1 | tie |
| 2l-p1_true_vs_shuffled_memory | 4096 | 12.16% | 12.16% | +0.00 | [+0.00, +0.00] | 1 | tie |
| 2l-p1_true_vs_no_capture | 4096 | 12.16% | 12.16% | +0.00 | [+0.00, +0.00] | 1 | tie |
| 2l-p1_true_vs_no_write | 4096 | 12.16% | 12.16% | +0.00 | [+0.00, +0.00] | 1 | tie |
| 2l-p1_true_vs_mask_key | 4096 | 12.16% | 12.16% | +0.00 | [+0.00, +0.00] | 1 | tie |
| 2l-p1_true_vs_noisy_key | 4096 | 12.16% | 12.16% | +0.00 | [+0.00, +0.00] | 1 | tie |
| 2l-p1_true_vs_short_gap | 4096 | 12.16% | 12.16% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e4-cascade_true_vs_shuffled_memory | 4096 | 99.98% | 12.62% | +87.35 | [+86.35, +88.38] | 0 | gain |
| e4-cascade_true_vs_no_capture | 4096 | 99.98% | 12.60% | +87.38 | [+86.40, +88.33] | 0 | gain |
| e4-cascade_true_vs_no_write | 4096 | 99.98% | 12.60% | +87.38 | [+86.40, +88.33] | 0 | gain |
| e4-cascade_true_vs_mask_key | 4096 | 99.98% | 13.67% | +86.30 | [+85.25, +87.35] | 0 | gain |
| e4-cascade_true_vs_noisy_key | 4096 | 99.98% | 12.13% | +87.84 | [+86.77, +88.94] | 0 | gain |
| e4-cascade_true_vs_short_gap | 4096 | 99.98% | 99.95% | +0.02 | [+0.00, +0.07] | 1 | gain |
| e4-cascade_true_vs_plug_tag_off | 4096 | 99.98% | 99.98% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e4-cascade_true_vs_plug_slow_off | 4096 | 99.98% | 12.60% | +87.38 | [+86.40, +88.33] | 0 | gain |
| e4-cascade_true_vs_plug_gateoff | 4096 | 99.98% | 12.60% | +87.38 | [+86.40, +88.33] | 0 | gain |
| e4-cascade_true_vs_plug_W_8 | 4096 | 99.98% | 97.88% | +2.10 | [+1.66, +2.54] | 0 | gain |
| e4-cascade_true_vs_plug_W_12 | 4096 | 99.98% | 99.95% | +0.02 | [-0.05, +0.12] | 1 | gain |
| e4-cascade_true_vs_plug_W_16 | 4096 | 99.98% | 100.00% | -0.02 | [-0.07, +0.00] | 1 | loss |
| e4-cascade_true_vs_plug_W_32 | 4096 | 99.98% | 99.93% | +0.05 | [+0.00, +0.12] | 0.5 | gain |
| e4-cascade_true_vs_plug_W_48 | 4096 | 99.98% | 99.80% | +0.17 | [+0.05, +0.29] | 0.015625 | gain |
| e4-cascade_true_vs_plug_W_96 | 4096 | 99.98% | 99.00% | +0.98 | [+0.64, +1.37] | 0 | gain |
| e4-tag-only_true_vs_shuffled_memory | 4096 | 12.16% | 12.16% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e4-tag-only_true_vs_no_capture | 4096 | 12.16% | 12.16% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e4-tag-only_true_vs_no_write | 4096 | 12.16% | 12.16% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e4-tag-only_true_vs_mask_key | 4096 | 12.16% | 12.16% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e4-tag-only_true_vs_noisy_key | 4096 | 12.16% | 12.16% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e4-tag-only_true_vs_short_gap | 4096 | 12.16% | 12.16% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e4-tag-only_true_vs_plug_tag_off | 4096 | 12.16% | 12.16% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e4-tag-only_true_vs_plug_slow_off | 4096 | 12.16% | 12.16% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e4-tag-only_true_vs_plug_gateoff | 4096 | 12.16% | 12.16% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e4-single_true_vs_shuffled_memory | 4096 | 49.66% | 6.54% | +43.12 | [+39.82, +46.46] | 0 | gain |
| e4-single_true_vs_no_capture | 4096 | 49.66% | 49.66% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e4-single_true_vs_no_write | 4096 | 49.66% | 12.60% | +37.06 | [+33.33, +40.77] | 0 | gain |
| e4-single_true_vs_mask_key | 4096 | 49.66% | 11.69% | +37.96 | [+34.23, +41.65] | 0 | gain |
| e4-single_true_vs_noisy_key | 4096 | 49.66% | 14.11% | +35.55 | [+31.71, +39.33] | 0 | gain |
| e4-single_true_vs_short_gap | 4096 | 49.66% | 49.80% | -0.15 | [-0.66, +0.34] | 0.627431 | loss |
| e4-single_true_vs_plug_gateoff | 4096 | 49.66% | 12.60% | +37.06 | [+33.33, +40.77] | 0 | gain |
| e4-single_true_vs_plug_tau_16 | 4096 | 49.66% | 12.60% | +37.06 | [+33.33, +40.77] | 0 | gain |
| e4-single_true_vs_plug_tau_32 | 4096 | 49.66% | 12.60% | +37.06 | [+33.33, +40.77] | 0 | gain |
| e4-single_true_vs_plug_tau_64 | 4096 | 49.66% | 13.48% | +36.18 | [+32.52, +39.89] | 0 | gain |
| e4-single_true_vs_plug_tau_256 | 4096 | 49.66% | 49.90% | -0.24 | [-1.20, +0.73] | 0.581151 | loss |
| e4-single_true_vs_plug_tau_512 | 4096 | 49.66% | 49.66% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e4-single_true_vs_plug_tau_4096 | 4096 | 49.66% | 49.29% | +0.37 | [-2.90, +3.71] | 0.707997 | gain |

### per-arm cap balance (derived from true rows)

| arm | cap_A top1 | cap_B top1 | diff pp |
|---|---|---|---|
| 2l-p0 | 11.47% | 12.84% | -1.37 |
| 2l-p1 | 11.47% | 12.84% | -1.37 |
| e4-cascade | 100.00% | 99.95% | +0.05 |
| e4-tag-only | 11.47% | 12.84% | -1.37 |
| e4-single | 8.74% | 90.58% | -81.84 |

## Notes

- Pre-registered: taskbed layout, capture window W=24, utility capture signal S_t=1[CAP_MARK], capture update rule (capture consumes the tag), tau_slow=4096, single-timescale tau_1=512, arms, budgets, endpoint, Holm m=4 family, floor guard (winner >= 2x chance required for informative gain), learnability gate, verdict rules were fixed in `plastic_8k_2l_e4.py` + `configs/plastic_8k_2l_e4.json` + `tag_capture_cascade_protocol.md` before any fast/exploratory-mid training.
- No text data is used (no frozen ruler, no text NTP in the mix); the frozen v1/v2 task files are never opened; frozen v1 meta sha check (013f9f75d411f01f) is part of audit.
- Local only: no rental, no push, no subagents; chunked <=150 s slices with resume and >=20-30 s cooling; old parent modules/checkpoints and E3 artifacts untouched.

