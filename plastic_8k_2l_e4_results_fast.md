# E4 tag-and-capture synaptic cascade — budget `fast` (card t_9ed5e777)

_created 2026-12-25T05:56:03Z - single seed 20261224 - 2L/8k skeleton - local only_

**Evidence class:** FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE — 300 steps x 6,144 = 1,843,200 tokens (0.26 tok/param, far below any capability budget); plumbing/learnability smoke only, NOT semantic evidence about tag-and-capture.

## Verdict

- budget verdict: **fast**
- reading: **TAG_CAPTURE_CASCADE_SUPPORTED**
- pre-registered fast learnability gate: **PASSED** (LEARNABLE_RUN_MID)
- retention guard healthy: **True** (true=1.0, cap_A=1.0, cap_B=1.0, short_gap=1.0, no_capture=0.123535, no_write=0.123535, mask=0.129639, shuffled=0.126221)

## Task and mechanism

- synthetic capture-gated long-gap retention: 768 tokens = 3 chunks x 256; chunk 0 study: block A (8 key->value pairs, pos 1..16), CAP_A slot pos 25, conflicting block B (same 8 keys/order, different values, pos 65..80), CAP_B slot pos 89; chunk 1 filler; chunk 2 probe (8 queries [CUE_MARK, key, SENT], single value token gold = captured block's value, chance 0.125). Long-gap distances: study A -> probe 497 tokens, study B -> probe 433, CAP_A -> probe 488, CAP_B -> probe 424 (all > ctx 256, cross-chunk).
- three-variable synaptic cascade: fast eligibility e (tau_e=4.0 tokens, updated by coincidence q_(t-1) (x) v_t, never read out) -> intermediate tag tau (saturating soft-threshold induction g_ind(e)=e*sigmoid(4.0(|e|-0.25)), decays with capture window W=24.0 tokens, readable) -> slow weight W (updated ONLY at a CAP_MARK capture event: W <- lam_slow W + 1.0 * S_t * tau(t), S_t = utility marker 1.0; capture consumes the tag; tau_slow=4096.0 tokens; readable). Key/value code geometry d_k=512, k-WTA 16, d_v=64 (E2/E3 sparse geometry).
- arms: `e4-cascade` (full tag+capture), `e4-tag-only` (identical layer/params/state capacity, capture transfer ablated -> W stays zero), `e4-single` (single-timescale matched-capacity: ONE state matrix 3*d_k x d_v = same 98,304 state floats, single decay tau_1=512.0 tokens, fixed orthogonal key expansion, no tag/capture), `2l-p0` plain parent reference, `2l-p1` dense fast-weight parent reference.

## Arms and efficiency

| arm | status | mode | params | added | FLOPs/tok | train s | tok/s | peak VRAM MiB |
|---|---|---|---|---|---|---|---|---|
| 2l-p0 | REUSED_PARENT_DEF | None | 6786816 | 0 | 13764096 | 7.64 | 241126.0 | 299.7 |
| 2l-p1 | REUSED_PARENT_DEF | None | 7574800 | 787984 | 16254464 | 28.4 | 64892.4 | 805.0 |
| e4-cascade | NEW_E4_ARM | cascade | 7034154 | 247338 | 13795285 | 57.81 | 31882.9 | 374.8 |
| e4-tag-only | NEW_E4_ARM | tag_only | 7034154 | 247338 | 13795285 | 103.97 | 17727.6 | 374.8 |
| e4-single | NEW_E4_ARM | single | 7034154 | 247338 | 13849045 | 66.37 | 27771.5 | 363.0 |

- params: cascade added 247338 vs E3 engram 280106 and dense parent plastic 787984 (same added params for cascade / tag-only / single; fixed random orthogonal projections are buffers, 0 trainable params).
- added FLOPs/token (analytic, amortized): cascade 31189 ({'encode': 13312.0, 'outer_write': 1365.3, 'elementwise_write': 5461.3, 'lazy_decay': 5248.0, 'read': 5632.0, 'capture': 170.7}) vs single-timescale control 84949 vs E3 engram 32712 and dense parent plastic 2490368.
- state: cascade e+tau+W = 98304 floats (393216 B fp32/episode) vs single-timescale W1 = 98304 floats (matched) vs E3 engram 1664 active floats (+ 8192 fixed basis) vs dense parent fast state 32768 floats; single-timescale fixed projection buffers 524288 floats. Active event positions 41/episode (0.05339), key support 0.03125.
- FLOPs are analytic matmul/elementwise counts (2 x MACs) amortized over the 768-token episode; the cascade layer only touches state at content-triggered event positions (16 writes + 24 key reads + 1 capture = 41). Lazy exponential decay is applied only at event positions (not every token). Python loop overhead is not in FLOPs: measured wall-clock, step time and peak VRAM are reported in results; if tag bookkeeping cancels any efficiency gain this is stated explicitly.

## Condition table (top-1 accuracy; chance 12.5%)

| arm | true | cap_A | cap_B | short_gap | no_capture | shuffled_memory | random_write | no_write | noisy_key | mask_key | wrong_value |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2l-p0 | 13.53% | 14.89% | 12.16% | 13.53% | 13.53% | 13.53% | 13.53% | 13.53% | 13.28% | 13.23% | 13.84% |
| 2l-p1 | 13.53% | 14.89% | 12.16% | 13.53% | 13.53% | 13.53% | 13.53% | 13.53% | 13.26% | 13.23% | 13.84% |
| e4-cascade | 100.00% | 100.00% | 100.00% | 100.00% | 12.35% | 12.62% | 12.84% | 12.35% | 12.11% | 12.96% | 12.67% |
| e4-tag-only | 13.48% | 14.84% | 12.11% | 13.48% | 13.48% | 13.48% | 13.48% | 13.48% | 13.26% | 13.23% | 13.84% |
| e4-single | 50.54% | 26.71% | 74.37% | 50.73% | 50.54% | 6.57% | 6.64% | 12.38% | 13.26% | 13.01% | 13.45% |

## Primary family (Holm m=4; cleared iff diff>0, both CIs exclude 0, Holm p<.05; informative gain additionally requires winner >= 2x chance = 25%)

| comparison | condition | n | A | B | diff pp | cluster CI pp | task CI pp | McNemar p | Holm p | cleared | above floor | informative |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e4-cascade_vs_e4-tag-only | true | 4096 | 100.00% | 13.48% | +86.52 | [+85.50, +87.55] | [+85.42, +87.60] | 0 | 0 | **True** | True | True |
| e4-cascade_vs_e4-single | true | 4096 | 100.00% | 50.54% | +49.46 | [+47.02, +51.88] | [+47.92, +51.05] | 0 | 0 | **True** | True | True |
| e4-cascade_vs_e4-single | cap_A | 2048 | 100.00% | 26.71% | +73.29 | [+71.39, +75.24] | [+71.39, +75.24] | 0 | 0 | **True** | True | True |
| e4-cascade_vs_2l-p0 | true | 4096 | 100.00% | 13.53% | +86.47 | [+85.45, +87.50] | [+85.38, +87.55] | 0 | 0 | **True** | True | True |

## Learnability gate (pre-registered)

| arm | tail CE | true | shuffled | no_write | cap_A | cap_B | crit i | true vs shuffled (diff pp, p) | crit ii | crit iii | learnable |
|---|---|---|---|---|---|---|---|---|---|---|---|
| e4-cascade | 0.9507 | 100.00% | 12.62% | 12.35% | 100.00% | 100.00% | True | +87.38, 0 | True | True | True |
| e4-tag-only | 2.0782 | 13.48% | 13.48% | 13.48% | 14.84% | 12.11% | False | +0.00, 1 | False | True | False |
| e4-single | 1.397 | 50.54% | 6.57% | 12.38% | 26.71% | 74.37% | True | +43.97, 0 | True | True | True |
- plain reference `2l-p0` true top1 = 13.53% (at chance <= 20%: True)

## Capture-window sensitivity / single-timescale sweep (eval plugs)

| arm | plug | true | cap_A | cap_B |
|---|---|---|---|---|
| e4-cascade | tag_off | 100.00% | 100.00% | 100.00% |
| e4-cascade | slow_off | 12.35% | 12.74% | 11.96% |
| e4-cascade | gateoff | 12.35% | 12.74% | 11.96% |
| e4-cascade | W_8 | 96.73% | 97.07% | 96.39% |
| e4-cascade | W_12 | 99.93% | 99.90% | 99.95% |
| e4-cascade | W_16 | 99.95% | 99.90% | 100.00% |
| e4-cascade | W_32 | 100.00% | 100.00% | 100.00% |
| e4-cascade | W_48 | 99.95% | 100.00% | 99.90% |
| e4-cascade | W_96 | 99.49% | 100.00% | 98.97% |
| e4-tag-only | tag_off | 13.48% | 14.84% | 12.11% |
| e4-tag-only | slow_off | 13.48% | 14.84% | 12.11% |
| e4-tag-only | gateoff | 13.48% | 14.84% | 12.11% |
| e4-single | gateoff | 12.38% | 12.89% | 11.87% |
| e4-single | tau_16 | 12.38% | 12.89% | 11.87% |
| e4-single | tau_32 | 12.38% | 12.89% | 11.87% |
| e4-single | tau_64 | 12.79% | 13.23% | 12.35% |
| e4-single | tau_256 | 50.46% | 28.22% | 72.71% |
| e4-single | tau_512 | 50.54% | 26.71% | 74.37% |
| e4-single | tau_4096 | 50.24% | 46.63% | 53.86% |

## Capture-lag retention curve (diag; single block A + CAP_MARK at lag tokens)

| arm | lag 2 | lag 4 | lag 8 | lag 12 | lag 16 | lag 24 | lag 32 | lag 48 | lag 64 | lag 96 | lag 128 | lag 192 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e4-cascade | 100.0% | 100.0% | 100.0% | 99.9% | 99.8% | 99.7% | 99.6% | 90.0% | 60.6% | 21.4% | 13.9% | 12.0% |
| e4-tag-only | 12.5% | 12.5% | 12.5% | 12.5% | 12.5% | 12.5% | 12.5% | 12.5% | 12.5% | 12.5% | 12.5% | 12.5% |
| e4-single | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |

## Per-arm mechanism stats (dev true)

- `2l-p1`: 
- `e4-cascade`: read_c0_r_tag_norm=0.097935, read_c0_r_slow_norm=0.111408, read_c0_gate=0.537437, read_c0_total_norm=0.110559, write_outer_norm=1.0, tag_ind_norm=0.497849, cap_tag_norm=1.240431, cap_W_norm=1.240431, e_norm=1.260153, tau_norm=0.904167, W_norm=1.240431, tau_active_frac=0.053697, W_active_frac=0.107394, read_scale=1.072381, n_writes_per_ep=5.333333, n_captures_per_ep=0.333333, n_reads_per_ep=8.0, read_c2_r_tag_norm=0.0, read_c2_r_slow_norm=0.398357, read_c2_gate=0.540799, read_c2_total_norm=0.231111
- `e4-tag-only`: read_c0_r_tag_norm=0.094658, read_c0_r_slow_norm=0.0, read_c0_gate=0.500009, read_c0_total_norm=0.046942, write_outer_norm=0.999999, tag_ind_norm=0.379201, cap_tag_norm=1.057152, cap_W_norm=0.0, e_norm=1.300195, tau_norm=1.578593, W_norm=0.0, tau_active_frac=0.212883, W_active_frac=0.0, read_scale=0.991811, n_writes_per_ep=5.333333, n_captures_per_ep=0.333333, n_reads_per_ep=8.0, read_c2_r_tag_norm=0.0, read_c2_r_slow_norm=0.0, read_c2_gate=0.5, read_c2_total_norm=0.0
- `e4-single`: read_c0_r_tag_norm=1.37876, read_c0_r_slow_norm=0.0, read_c0_gate=0.540063, read_c0_total_norm=0.80386, write_outer_norm=1.73205, single_W1_norm=5.981356, single_W1_active_frac=0.742158, read_scale=1.064185, n_writes_per_ep=5.333333, n_captures_per_ep=0.0, n_reads_per_ep=8.0, read_c2_r_tag_norm=1.541549, read_c2_r_slow_norm=0.0, read_c2_gate=0.54344, read_c2_total_norm=0.891552

## Secondary / controls (descriptive, not confirmatory)

| comparison | n | A | B | diff pp | cluster CI pp | McNemar p | direction |
|---|---|---|---|---|---|---|---|
| e4-cascade_vs_2l-p0__true | 4096 | 100.00% | 13.53% | +86.47 | [+85.45, +87.50] | 0 | gain |
| e4-cascade_vs_2l-p0__short_gap | 4096 | 100.00% | 13.53% | +86.47 | [+85.45, +87.50] | 0 | gain |
| e4-cascade_vs_2l-p0__no_capture | 4096 | 12.35% | 13.53% | -1.17 | [-2.61, +0.29] | 0.124836 | loss |
| e4-cascade_vs_2l-p0__shuffled_memory | 4096 | 12.62% | 13.53% | -0.90 | [-2.29, +0.46] | 0.235001 | loss |
| e4-cascade_vs_2l-p0__no_write | 4096 | 12.35% | 13.53% | -1.17 | [-2.61, +0.29] | 0.124836 | loss |
| e4-cascade_vs_2l-p0__noisy_key | 4096 | 12.11% | 13.28% | -1.17 | [-2.71, +0.29] | 0.115512 | loss |
| e4-cascade_vs_2l-p0__mask_key | 4096 | 12.96% | 13.23% | -0.27 | [-1.90, +1.34] | 0.760168 | loss |
| e4-cascade_vs_2l-p1__true | 4096 | 100.00% | 13.53% | +86.47 | [+85.45, +87.50] | 0 | gain |
| e4-cascade_vs_2l-p1__short_gap | 4096 | 100.00% | 13.53% | +86.47 | [+85.45, +87.50] | 0 | gain |
| e4-cascade_vs_2l-p1__no_capture | 4096 | 12.35% | 13.53% | -1.17 | [-2.61, +0.29] | 0.124836 | loss |
| e4-cascade_vs_2l-p1__shuffled_memory | 4096 | 12.62% | 13.53% | -0.90 | [-2.29, +0.46] | 0.235001 | loss |
| e4-cascade_vs_2l-p1__no_write | 4096 | 12.35% | 13.53% | -1.17 | [-2.61, +0.29] | 0.124836 | loss |
| e4-cascade_vs_2l-p1__noisy_key | 4096 | 12.11% | 13.26% | -1.15 | [-2.69, +0.34] | 0.123254 | loss |
| e4-cascade_vs_2l-p1__mask_key | 4096 | 12.96% | 13.23% | -0.27 | [-1.90, +1.34] | 0.760168 | loss |
| e4-cascade_vs_e4-tag-only__true | 4096 | 100.00% | 13.48% | +86.52 | [+85.50, +87.55] | 0 | gain |
| e4-cascade_vs_e4-tag-only__short_gap | 4096 | 100.00% | 13.48% | +86.52 | [+85.50, +87.55] | 0 | gain |
| e4-cascade_vs_e4-tag-only__no_capture | 4096 | 12.35% | 13.48% | -1.12 | [-2.59, +0.34] | 0.141285 | loss |
| e4-cascade_vs_e4-tag-only__shuffled_memory | 4096 | 12.62% | 13.48% | -0.85 | [-2.25, +0.51] | 0.26152 | loss |
| e4-cascade_vs_e4-tag-only__no_write | 4096 | 12.35% | 13.48% | -1.12 | [-2.59, +0.34] | 0.141285 | loss |
| e4-cascade_vs_e4-tag-only__noisy_key | 4096 | 12.11% | 13.26% | -1.15 | [-2.69, +0.34] | 0.123254 | loss |
| e4-cascade_vs_e4-tag-only__mask_key | 4096 | 12.96% | 13.23% | -0.27 | [-1.90, +1.34] | 0.760168 | loss |
| e4-cascade_vs_e4-single__true | 4096 | 100.00% | 50.54% | +49.46 | [+47.02, +51.88] | 0 | gain |
| e4-cascade_vs_e4-single__short_gap | 4096 | 100.00% | 50.73% | +49.27 | [+46.05, +52.52] | 0 | gain |
| e4-cascade_vs_e4-single__no_capture | 4096 | 12.35% | 50.54% | -38.18 | [-40.72, -35.65] | 0 | loss |
| e4-cascade_vs_e4-single__shuffled_memory | 4096 | 12.62% | 6.57% | +6.05 | [+5.25, +6.86] | 0 | gain |
| e4-cascade_vs_e4-single__no_write | 4096 | 12.35% | 12.38% | -0.02 | [-1.42, +1.42] | 1 | loss |
| e4-cascade_vs_e4-single__noisy_key | 4096 | 12.11% | 13.26% | -1.15 | [-2.25, -0.05] | 0.042155 | loss |
| e4-cascade_vs_e4-single__mask_key | 4096 | 12.96% | 13.01% | -0.05 | [-1.37, +1.27] | 0.969001 | loss |
| e4-tag-only_vs_e4-single__true | 4096 | 13.48% | 50.54% | -37.06 | [-39.70, -34.33] | 0 | loss |
| e4-tag-only_vs_2l-p0__true | 4096 | 13.48% | 13.53% | -0.05 | [-0.12, +0.00] | 0.5 | loss |
| e4-single_vs_2l-p0__true | 4096 | 50.54% | 13.53% | +37.01 | [+34.28, +39.65] | 0 | gain |
| 2l-p1_vs_2l-p0__true | 4096 | 13.53% | 13.53% | +0.00 | [+0.00, +0.00] | 1 | tie |
| 2l-p0_true_vs_shuffled_memory | 4096 | 13.53% | 13.53% | +0.00 | [+0.00, +0.00] | 1 | tie |
| 2l-p0_true_vs_no_capture | 4096 | 13.53% | 13.53% | +0.00 | [+0.00, +0.00] | 1 | tie |
| 2l-p0_true_vs_no_write | 4096 | 13.53% | 13.53% | +0.00 | [+0.00, +0.00] | 1 | tie |
| 2l-p0_true_vs_mask_key | 4096 | 13.53% | 13.23% | +0.29 | [-0.90, +1.44] | 0.657133 | gain |
| 2l-p0_true_vs_noisy_key | 4096 | 13.53% | 13.28% | +0.24 | [-0.17, +0.66] | 0.308168 | gain |
| 2l-p0_true_vs_short_gap | 4096 | 13.53% | 13.53% | +0.00 | [+0.00, +0.00] | 1 | tie |
| 2l-p1_true_vs_shuffled_memory | 4096 | 13.53% | 13.53% | +0.00 | [+0.00, +0.00] | 1 | tie |
| 2l-p1_true_vs_no_capture | 4096 | 13.53% | 13.53% | +0.00 | [+0.00, +0.00] | 1 | tie |
| 2l-p1_true_vs_no_write | 4096 | 13.53% | 13.53% | +0.00 | [+0.00, +0.00] | 1 | tie |
| 2l-p1_true_vs_mask_key | 4096 | 13.53% | 13.23% | +0.29 | [-0.90, +1.44] | 0.657133 | gain |
| 2l-p1_true_vs_noisy_key | 4096 | 13.53% | 13.26% | +0.27 | [-0.15, +0.68] | 0.260426 | gain |
| 2l-p1_true_vs_short_gap | 4096 | 13.53% | 13.53% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e4-cascade_true_vs_shuffled_memory | 4096 | 100.00% | 12.62% | +87.38 | [+86.38, +88.40] | 0 | gain |
| e4-cascade_true_vs_no_capture | 4096 | 100.00% | 12.35% | +87.65 | [+86.65, +88.62] | 0 | gain |
| e4-cascade_true_vs_no_write | 4096 | 100.00% | 12.35% | +87.65 | [+86.65, +88.62] | 0 | gain |
| e4-cascade_true_vs_mask_key | 4096 | 100.00% | 12.96% | +87.04 | [+86.01, +88.04] | 0 | gain |
| e4-cascade_true_vs_noisy_key | 4096 | 100.00% | 12.11% | +87.89 | [+86.84, +88.97] | 0 | gain |
| e4-cascade_true_vs_short_gap | 4096 | 100.00% | 100.00% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e4-cascade_true_vs_plug_tag_off | 4096 | 100.00% | 100.00% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e4-cascade_true_vs_plug_slow_off | 4096 | 100.00% | 12.35% | +87.65 | [+86.65, +88.62] | 0 | gain |
| e4-cascade_true_vs_plug_gateoff | 4096 | 100.00% | 12.35% | +87.65 | [+86.65, +88.62] | 0 | gain |
| e4-cascade_true_vs_plug_W_8 | 4096 | 100.00% | 96.73% | +3.27 | [+2.78, +3.81] | 0 | gain |
| e4-cascade_true_vs_plug_W_12 | 4096 | 100.00% | 99.93% | +0.07 | [+0.00, +0.17] | 0.25 | gain |
| e4-cascade_true_vs_plug_W_16 | 4096 | 100.00% | 99.95% | +0.05 | [+0.00, +0.12] | 0.5 | gain |
| e4-cascade_true_vs_plug_W_32 | 4096 | 100.00% | 100.00% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e4-cascade_true_vs_plug_W_48 | 4096 | 100.00% | 99.95% | +0.05 | [+0.00, +0.12] | 0.5 | gain |
| e4-cascade_true_vs_plug_W_96 | 4096 | 100.00% | 99.49% | +0.51 | [+0.32, +0.73] | 1e-06 | gain |
| e4-tag-only_true_vs_shuffled_memory | 4096 | 13.48% | 13.48% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e4-tag-only_true_vs_no_capture | 4096 | 13.48% | 13.48% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e4-tag-only_true_vs_no_write | 4096 | 13.48% | 13.48% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e4-tag-only_true_vs_mask_key | 4096 | 13.48% | 13.23% | +0.24 | [-0.95, +1.39] | 0.71692 | gain |
| e4-tag-only_true_vs_noisy_key | 4096 | 13.48% | 13.26% | +0.22 | [-0.20, +0.64] | 0.368188 | gain |
| e4-tag-only_true_vs_short_gap | 4096 | 13.48% | 13.48% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e4-tag-only_true_vs_plug_tag_off | 4096 | 13.48% | 13.48% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e4-tag-only_true_vs_plug_slow_off | 4096 | 13.48% | 13.48% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e4-tag-only_true_vs_plug_gateoff | 4096 | 13.48% | 13.48% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e4-single_true_vs_shuffled_memory | 4096 | 50.54% | 6.57% | +43.97 | [+41.65, +46.34] | 0 | gain |
| e4-single_true_vs_no_capture | 4096 | 50.54% | 50.54% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e4-single_true_vs_no_write | 4096 | 50.54% | 12.38% | +38.16 | [+35.62, +40.70] | 0 | gain |
| e4-single_true_vs_mask_key | 4096 | 50.54% | 13.01% | +37.52 | [+34.94, +40.11] | 0 | gain |
| e4-single_true_vs_noisy_key | 4096 | 50.54% | 13.26% | +37.28 | [+34.62, +39.89] | 0 | gain |
| e4-single_true_vs_short_gap | 4096 | 50.54% | 50.73% | -0.20 | [-1.64, +1.27] | 0.7589 | loss |
| e4-single_true_vs_plug_gateoff | 4096 | 50.54% | 12.38% | +38.16 | [+35.62, +40.70] | 0 | gain |
| e4-single_true_vs_plug_tau_16 | 4096 | 50.54% | 12.38% | +38.16 | [+35.62, +40.70] | 0 | gain |
| e4-single_true_vs_plug_tau_32 | 4096 | 50.54% | 12.38% | +38.16 | [+35.62, +40.70] | 0 | gain |
| e4-single_true_vs_plug_tau_64 | 4096 | 50.54% | 12.79% | +37.74 | [+35.23, +40.28] | 0 | gain |
| e4-single_true_vs_plug_tau_256 | 4096 | 50.54% | 50.46% | +0.07 | [-0.83, +1.00] | 0.917319 | gain |
| e4-single_true_vs_plug_tau_512 | 4096 | 50.54% | 50.54% | +0.00 | [+0.00, +0.00] | 1 | tie |
| e4-single_true_vs_plug_tau_4096 | 4096 | 50.54% | 50.24% | +0.29 | [-1.85, +2.42] | 0.704314 | gain |

### per-arm cap balance (derived from true rows)

| arm | cap_A top1 | cap_B top1 | diff pp |
|---|---|---|---|
| 2l-p0 | 14.89% | 12.16% | +2.73 |
| 2l-p1 | 14.89% | 12.16% | +2.73 |
| e4-cascade | 100.00% | 100.00% | +0.00 |
| e4-tag-only | 14.84% | 12.11% | +2.73 |
| e4-single | 26.71% | 74.37% | -47.66 |

## Notes

- Pre-registered: taskbed layout, capture window W=24, utility capture signal S_t=1[CAP_MARK], capture update rule (capture consumes the tag), tau_slow=4096, single-timescale tau_1=512, arms, budgets, endpoint, Holm m=4 family, floor guard (winner >= 2x chance required for informative gain), learnability gate, verdict rules were fixed in `plastic_8k_2l_e4.py` + `configs/plastic_8k_2l_e4.json` + `tag_capture_cascade_protocol.md` before any fast/exploratory-mid training.
- No text data is used (no frozen ruler, no text NTP in the mix); the frozen v1/v2 task files are never opened; frozen v1 meta sha check (013f9f75d411f01f) is part of audit.
- Local only: no rental, no push, no subagents; chunked <=150 s slices with resume and >=20-30 s cooling; old parent modules/checkpoints and E3 artifacts untouched.

