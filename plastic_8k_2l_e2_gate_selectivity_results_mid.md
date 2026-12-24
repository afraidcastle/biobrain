# E2b post-hoc gate-selectivity probe — exploratory mid (card `t_f70a94e0`, diagnostic only)

Method: parent `posthoc_gate_selectivity_2l_gate.py` (card `t_a1582744`) applied to the mid checkpoints `2l-p1-e2-d512k16` and `2l-p1` by `posthoc_gate_selectivity_2l_e2.py`: `recall_far` prompts of the frozen 8k dev ruler v1 (116 tasks = 29 books × 4) under four context conditions (true / wrong_book / shuffled / random_ids), mean learned gate η per plastic layer/head over all context tokens, Δ(true − control) per head with 29-book cluster bootstrap 95% CIs (2000 resamples, seed 1234). Diagnostic only, never part of the primary bar.

| arm | layer | condition | η per head (all tokens) |
|---|---|---|---|
| `2l-p1-e2-d512k16` | fill:0 | true | 0.2832, 0.2409, 0.2692, 0.2820 |
| `2l-p1-e2-d512k16` | fill:0 | wrong_book | 0.2836, 0.2410, 0.2692, 0.2818 |
| `2l-p1-e2-d512k16` | fill:0 | shuffled | 0.2831, 0.2407, 0.2691, 0.2820 |
| `2l-p1-e2-d512k16` | fill:0 | random_ids | 0.3559, 0.1767, 0.2770, 0.1651 |
| `2l-p1-e2-d512k16` | fill:1 | true | 0.2388, 0.2550, 0.2695, 0.2627 |
| `2l-p1-e2-d512k16` | fill:1 | wrong_book | 0.2393, 0.2555, 0.2691, 0.2631 |
| `2l-p1-e2-d512k16` | fill:1 | shuffled | 0.2387, 0.2550, 0.2690, 0.2620 |
| `2l-p1-e2-d512k16` | fill:1 | random_ids | 0.2765, 0.2943, 0.2811, 0.3448 |
| `2l-p1` | fill:0 | true | 0.2262, 0.2311, 0.2320, 0.2898 |
| `2l-p1` | fill:0 | wrong_book | 0.2259, 0.2308, 0.2326, 0.2894 |
| `2l-p1` | fill:0 | shuffled | 0.2263, 0.2312, 0.2319, 0.2896 |
| `2l-p1` | fill:0 | random_ids | 0.2253, 0.2226, 0.2064, 0.4290 |
| `2l-p1` | fill:1 | true | 0.4021, 0.3179, 0.3114, 0.4039 |
| `2l-p1` | fill:1 | wrong_book | 0.4019, 0.3163, 0.3118, 0.4035 |
| `2l-p1` | fill:1 | shuffled | 0.4020, 0.3198, 0.3099, 0.4040 |
| `2l-p1` | fill:1 | random_ids | 0.3853, 0.2374, 0.4317, 0.3483 |

## Δ(true − control) per head (29-book cluster bootstrap 95% CI)

| arm | layer | control | Δ per head | CI lo | CI hi | positive-CI heads | CI-excludes-0 heads |
|---|---|---|---|---|---|---|---|
| `2l-p1-e2-d512k16` | fill:0 | wrong_book | -0.00032, -0.00022, -0.00002, +0.00023 | -0.00233, -0.00532, -0.00093, -0.00487 | +0.00167, +0.00391, +0.00094, +0.00459 | 0/4 | 0/4 |
| `2l-p1-e2-d512k16` | fill:0 | shuffled | +0.00026, +0.00006, +0.00006, -0.00004 | -0.00006, -0.00065, -0.00012, -0.00064 | +0.00058, +0.00076, +0.00025, +0.00055 | 0/4 | 0/4 |
| `2l-p1-e2-d512k16` | fill:0 | random_ids | -0.07251, +0.06490, -0.00804, +0.11762 | -0.07470, +0.06145, -0.00869, +0.11364 | -0.07014, +0.06796, -0.00735, +0.12145 | 2/4 | 4/4 |
| `2l-p1-e2-d512k16` | fill:1 | wrong_book | -0.00056, -0.00038, -0.00014, +0.00001 | -0.00180, -0.00341, -0.01170, -0.00642 | +0.00077, +0.00304, +0.01016, +0.00740 | 0/4 | 0/4 |
| `2l-p1-e2-d512k16` | fill:1 | shuffled | +0.00015, +0.00005, +0.00017, +0.00083 | -0.00007, -0.00034, -0.00146, -0.00027 | +0.00037, +0.00040, +0.00187, +0.00185 | 0/4 | 0/4 |
| `2l-p1-e2-d512k16` | fill:1 | random_ids | -0.03753, -0.03943, -0.01091, -0.08288 | -0.03887, -0.04179, -0.01915, -0.08767 | -0.03625, -0.03685, -0.00353, -0.07700 | 0/4 | 4/4 |
| `2l-p1` | fill:0 | wrong_book | +0.00006, -0.00001, -0.00047, +0.00025 | -0.00312, -0.00381, -0.00323, -0.00211 | +0.00293, +0.00332, +0.00254, +0.00240 | 0/4 | 0/4 |
| `2l-p1` | fill:0 | shuffled | -0.00009, -0.00012, +0.00003, +0.00009 | -0.00031, -0.00040, -0.00023, -0.00052 | +0.00013, +0.00016, +0.00029, +0.00073 | 0/4 | 0/4 |
| `2l-p1` | fill:0 | random_ids | +0.00138, +0.00898, +0.02528, -0.13856 | -0.00093, +0.00618, +0.02308, -0.14083 | +0.00369, +0.01171, +0.02757, -0.13622 | 2/4 | 3/4 |
| `2l-p1` | fill:1 | wrong_book | +0.00013, +0.00092, -0.00027, +0.00036 | -0.00135, -0.01265, -0.00491, -0.00119 | +0.00164, +0.01307, +0.00477, +0.00195 | 0/4 | 0/4 |
| `2l-p1` | fill:1 | shuffled | +0.00010, -0.00203, +0.00159, -0.00019 | -0.00015, -0.00390, +0.00055, -0.00049 | +0.00034, -0.00034, +0.00263, +0.00010 | 1/4 | 2/4 |
| `2l-p1` | fill:1 | random_ids | +0.01645, +0.08236, -0.12103, +0.05464 | +0.01515, +0.07212, -0.12539, +0.05267 | +0.01770, +0.09160, -0.11629, +0.05649 | 3/4 | 4/4 |

## Reading (diagnostic only)

- **No evidence of gate selectivity to memory content in either arm**: for `wrong_book` Δ(true − control) is ~1e-4–1e-3 and all 8 per-head 29-book CIs include 0 in both `2l-p1-e2-d512k16` and parent `2l-p1` (0/8 CI-excluding heads, 0/8 positive-CI heads). For `shuffled` Δ is ~1e-4–2e-3 and CIs include 0 in all 8 heads of `2l-p1-e2-d512k16` and 6/8 heads of `2l-p1` (the 2 parent-head exclusions have opposite signs: 1 positive, 1 negative).
- `random_ids` (out-of-distribution tokens) does move gates (CIs exclude 0) but with mixed signs across heads and arms — an input-statistics effect, not content selectivity.
- The sparse high-d d512/k16 geometry did **not** make learned gates more selective than the parent k-WTA 32/64 codes at this budget; together with the floor `recall_far` endpoint (0/232 both arms) this is consistent with the parent gate-selectivity null (card `t_a1582744`) and E1's delivery/selectivity bottleneck reading. Single seed; mid budget is exploratory (20,000,768 tokens, NOT pre-registered).
