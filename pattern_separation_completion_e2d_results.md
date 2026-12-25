# E2d — Attractor-style pattern completion vs one-shot and K=3 cleanup results (card `t_9d002c05`)

_created 2026-12-25T10:49:28Z · PRE_REGISTERED_SYNTHETIC_TESTBED (deterministic seeds, CPU, no training; 5 worlds; read-only E2 generator/geometry) · seeds: master 20261224, 5 worlds · device cpu · module sha `3c9afd2bd47c` · config sha `6590a38942ef` · protocol sha `e5bfa8e6b4a9`_

Pre-registered in `pattern_separation_completion_e2d_protocol.md` + `configs/pattern_separation_completion_e2d.json` before any run. Read-only E2 parent (`pattern_separation_completion.py`, results untouched); no text/dev/frozen-suite files read; no training; codes are fixed random E2 projections; no readout has trainable parameters; local CPU only (no rent, no push, no subagents).

## Verdict

- **verdict**: `ATTRACTOR_NO_WIN_NEGATIVE`
- primary geometry: `sparse_highd_512_16` (E2 winner); primary readout family = 4 (`e2d-oneshot`, `e2d-k3-cleanup`, `e2d-attractor-iter`, `e2d-attractor-iter-no-inhib`) + 1 geometry-independent control (`e2d-hopping`)
- **no pre-registered high-interference condition satisfied the win rule** (attr must clear vs both one-shot and K=3 cleanup, Holm m=3, task+cluster CIs exclude 0) → honest negative; **no port to 6L/language, no 2L test proposed**
- port: **`NO_PORT_NEGATIVE`** (no 6L port, no language port, no rental in this card)
- regime note (pre-registered grid, cue `m0.25_n0`, N=32, mean over worlds, diagnostic only — NOT part of the win rule): ρ=0: attr 100.0% vs oneshot 95.0% / k3 99.4%; ρ=0.1: attr 90.0% vs oneshot 87.5% / k3 99.4%; ρ=0.2: attr 2.5% vs oneshot 72.5% / k3 91.2%; ρ=0.4: attr 0.0% vs oneshot 28.1% / k3 41.2%
- the pre-registered naive ±1 Hopfield control (`e2d-hopping`) collapses to the all-(−1) state in 2 synchronous steps at every cell (sparse-pattern mean issue; see the post-hoc section) → a centered sparse Hopfield diagnostic (`e2d-hopping-centered`) is reported post-hoc only and is NOT in the verdict

## Readouts (fixed, parameter-free)

| key | label | definition |
|---|---|---|
| `oneshot` | `e2d-oneshot` | read-only E2 `raw`: `r = read_state(state, c0)` (normalized coincidence read) |
| `k3` | `e2d-k3-cleanup` | read-only E2 `completion_iter3`: `psc.completion_readout(geom, R, state, c0, iters=3)` |
| `attractor` | `e2d-attractor-iter` | `s=cKᵀ; u=sK; c←WTA_k(u)/‖WTA_k(u)‖₂` (k = geometry k), T=8, early stop sup-norm ≤ 1e-06; `r=read_state(state,c_T)` |
| `attractor_no_inhib` | `e2d-attractor-iter-no-inhib` | same recurrence without WTA: `c←u/‖u‖₂`, T=8; `r=read_state(state,c_T)` |
| `hopping` | `e2d-hopping` | classic ±1 Hopfield over raw patterns: ξ=2x−1, W=ξᵀξ (implicit), s₀=2·cue−1, h=W s, s←sign(h) (sign(0)=+1), T=8 synchronous; r=(s_T+1)/2 → decode |

Stored state / parameter accounting (leading-order matmul FLOPs per probe; N=32):

| geometry | d | k | stored K/V/S floats | attractor extra params | oneshot FLOPs | k3 FLOPs | attractor FLOPs | hopping factored / dense FLOPs |
|---|---|---|---|---|---|---|---|---|
| `current_kwta64` | 64 | 32 | 2048+32768+65536 | 0 | 165,888 | 466,944 | 198,656 | 589,824 / 8,454,144 |
| `sparse_highd_256_16` | 256 | 16 | 8192+32768+262144 | 0 | 368,640 | 1,277,952 | 499,712 | 589,824 / 8,454,144 |
| `sparse_highd_512_16` | 512 | 16 | 16384+32768+524288 | 0 | 638,976 | 2,359,296 | 901,120 | 589,824 / 8,454,144 |

Hopping stores ξ = N·D = 32,768 floats factored (≡ dense W = D² = 1,048,576 floats) and is **not** parameter/compute matched; reported honestly.

## Separation diagnostics (N=32 stored patterns, all 496 pairs; mean over 5 worlds; read-only E2 geometry)

| geometry | ρ | input overlap | code cosine | support overlap | pigeonhole bound | margin vs ρ=0 | d′ vs ρ=0 |
|---|---|---|---|---|---|---|---|
| `current_kwta64` | 0 | 0.032 | **0.496** ± 0.067 | 0.508 | 0.484 | +0.000 | +0.00 |
| `current_kwta64` | 0.1 | 0.119 | **0.540** ± 0.066 | 0.542 | 0.484 | +0.043 | +0.65 |
| `current_kwta64` | 0.2 | 0.207 | **0.576** ± 0.065 | 0.573 | 0.484 | +0.080 | +1.21 |
| `current_kwta64` | 0.4 | 0.417 | **0.653** ± 0.060 | 0.635 | 0.484 | +0.157 | +2.48 |
| `sparse_highd_256_16` | 0 | 0.032 | **0.070** ± 0.062 | 0.070 | 0.032 | +0.000 | +0.00 |
| `sparse_highd_256_16` | 0.1 | 0.119 | **0.092** ± 0.070 | 0.091 | 0.032 | +0.022 | +0.34 |
| `sparse_highd_256_16` | 0.2 | 0.207 | **0.129** ± 0.081 | 0.127 | 0.032 | +0.059 | +0.82 |
| `sparse_highd_256_16` | 0.4 | 0.417 | **0.229** ± 0.096 | 0.219 | 0.032 | +0.160 | +1.98 |
| `sparse_highd_512_16` | 0 | 0.032 | **0.039** ± 0.048 | 0.039 | 0.000 | +0.000 | +0.00 |
| `sparse_highd_512_16` | 0.1 | 0.119 | **0.054** ± 0.054 | 0.053 | 0.000 | +0.015 | +0.29 |
| `sparse_highd_512_16` | 0.2 | 0.207 | **0.086** ± 0.067 | 0.084 | 0.000 | +0.047 | +0.81 |
| `sparse_highd_512_16` | 0.4 | 0.417 | **0.169** ± 0.087 | 0.162 | 0.000 | +0.130 | +1.85 |

## Pre-registered high-interference conditions (all ρ=0.4)

| id | role | mask | noise | N | probes |
|---|---|---|---|---|---|
| `H0_OP_mask25_N32` | operating_point | 0.25 | 0.0 | 32 | 160 |
| `H1_mask50_N32` | severe_masking | 0.5 | 0.0 | 32 | 160 |
| `H2_mask25_noise25_N32` | mask_plus_noise | 0.25 | 0.25 | 32 | 160 |
| `H3_mask50_noise25_N32` | severe_mask_plus_noise | 0.5 | 0.25 | 32 | 160 |
| `H4_noise25_N32` | noise_only | 0.0 | 0.25 | 32 | 160 |
| `H5_mask25_N64` | high_load | 0.25 | 0.0 | 64 | 320 |

### `current_kwta64` — high-interference summaries and paired contrasts

**`H0_OP_mask25_N32`** (mask 0.25, noise 0.0, N=32, n=160)

| readout | top-1 | full-pattern exact | Wilson 95% | NLL | margin | conv frac | mean iters |
|---|---|---|---|---|---|---|---|
| `e2d-oneshot` | 53.8% | **0.0%** | [0.000, 0.023] | 3.367 | 0.000 | — | — |
| `e2d-k3-cleanup` | 4.4% | **0.0%** | [0.000, 0.023] | 3.467 | -0.010 | — | — |
| `e2d-attractor-iter` | 3.1% | **0.0%** | [0.000, 0.023] | 3.466 | -0.010 | 1.000 | 5.10 |
| `e2d-attractor-iter-no-inhib` | 3.1% | **0.0%** | [0.000, 0.023] | 3.467 | -0.009 | 1.000 | 5.00 |
| `e2d-hopping` | 3.1% | **0.0%** | [0.000, 0.023] | 3.466 | 0.000 | 1.000 | 2.00 |

| contrast (attr − ref) | attr | ref | diff pp | task CI pp | world-cluster CI pp | McNemar p | Holm p | cleared |
|---|---|---|---|---|---|---|---|---|
| attractor − e2d-oneshot | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | **False** |
| attractor − e2d-k3-cleanup | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | **False** |
| attractor − e2d-attractor-iter-no-inhib | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | **False** |
| attractor − e2d-hopping | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | **False** |

**`H1_mask50_N32`** (mask 0.5, noise 0.0, N=32, n=160)

| readout | top-1 | full-pattern exact | Wilson 95% | NLL | margin | conv frac | mean iters |
|---|---|---|---|---|---|---|---|
| `e2d-oneshot` | 33.1% | **0.0%** | [0.000, 0.023] | 3.390 | -0.002 | — | — |
| `e2d-k3-cleanup` | 3.1% | **0.0%** | [0.000, 0.023] | 3.466 | -0.010 | — | — |
| `e2d-attractor-iter` | 3.1% | **0.0%** | [0.000, 0.023] | 3.467 | -0.010 | 1.000 | 5.09 |
| `e2d-attractor-iter-no-inhib` | 3.1% | **0.0%** | [0.000, 0.023] | 3.467 | -0.009 | 1.000 | 5.00 |
| `e2d-hopping` | 3.1% | **0.0%** | [0.000, 0.023] | 3.466 | 0.000 | 1.000 | 2.00 |

| contrast (attr − ref) | attr | ref | diff pp | task CI pp | world-cluster CI pp | McNemar p | Holm p | cleared |
|---|---|---|---|---|---|---|---|---|
| attractor − e2d-oneshot | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | **False** |
| attractor − e2d-k3-cleanup | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | **False** |
| attractor − e2d-attractor-iter-no-inhib | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | **False** |
| attractor − e2d-hopping | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | **False** |

**`H2_mask25_noise25_N32`** (mask 0.25, noise 0.25, N=32, n=160)

| readout | top-1 | full-pattern exact | Wilson 95% | NLL | margin | conv frac | mean iters |
|---|---|---|---|---|---|---|---|
| `e2d-oneshot` | 41.2% | **0.0%** | [0.000, 0.023] | 3.381 | -0.001 | — | — |
| `e2d-k3-cleanup` | 3.1% | **0.0%** | [0.000, 0.023] | 3.467 | -0.010 | — | — |
| `e2d-attractor-iter` | 3.1% | **0.0%** | [0.000, 0.023] | 3.466 | -0.010 | 1.000 | 5.09 |
| `e2d-attractor-iter-no-inhib` | 3.1% | **0.0%** | [0.000, 0.023] | 3.467 | -0.009 | 1.000 | 5.00 |
| `e2d-hopping` | 3.1% | **0.0%** | [0.000, 0.023] | 3.466 | 0.000 | 1.000 | 2.00 |

| contrast (attr − ref) | attr | ref | diff pp | task CI pp | world-cluster CI pp | McNemar p | Holm p | cleared |
|---|---|---|---|---|---|---|---|---|
| attractor − e2d-oneshot | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | **False** |
| attractor − e2d-k3-cleanup | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | **False** |
| attractor − e2d-attractor-iter-no-inhib | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | **False** |
| attractor − e2d-hopping | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | **False** |

**`H3_mask50_noise25_N32`** (mask 0.5, noise 0.25, N=32, n=160)

| readout | top-1 | full-pattern exact | Wilson 95% | NLL | margin | conv frac | mean iters |
|---|---|---|---|---|---|---|---|
| `e2d-oneshot` | 20.0% | **0.0%** | [0.000, 0.023] | 3.406 | -0.004 | — | — |
| `e2d-k3-cleanup` | 3.1% | **0.0%** | [0.000, 0.023] | 3.467 | -0.010 | — | — |
| `e2d-attractor-iter` | 3.1% | **0.0%** | [0.000, 0.023] | 3.467 | -0.010 | 1.000 | 5.08 |
| `e2d-attractor-iter-no-inhib` | 3.1% | **0.0%** | [0.000, 0.023] | 3.467 | -0.009 | 1.000 | 5.00 |
| `e2d-hopping` | 3.1% | **0.0%** | [0.000, 0.023] | 3.466 | 0.000 | 1.000 | 2.00 |

| contrast (attr − ref) | attr | ref | diff pp | task CI pp | world-cluster CI pp | McNemar p | Holm p | cleared |
|---|---|---|---|---|---|---|---|---|
| attractor − e2d-oneshot | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | **False** |
| attractor − e2d-k3-cleanup | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | **False** |
| attractor − e2d-attractor-iter-no-inhib | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | **False** |
| attractor − e2d-hopping | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | **False** |

**`H4_noise25_N32`** (mask 0.0, noise 0.25, N=32, n=160)

| readout | top-1 | full-pattern exact | Wilson 95% | NLL | margin | conv frac | mean iters |
|---|---|---|---|---|---|---|---|
| `e2d-oneshot` | 57.5% | **0.0%** | [0.000, 0.023] | 3.360 | 0.001 | — | — |
| `e2d-k3-cleanup` | 3.8% | **0.0%** | [0.000, 0.023] | 3.467 | -0.010 | — | — |
| `e2d-attractor-iter` | 3.1% | **0.0%** | [0.000, 0.023] | 3.466 | -0.010 | 1.000 | 5.13 |
| `e2d-attractor-iter-no-inhib` | 3.1% | **0.0%** | [0.000, 0.023] | 3.467 | -0.009 | 1.000 | 5.00 |
| `e2d-hopping` | 3.1% | **0.0%** | [0.000, 0.023] | 3.466 | 0.000 | 1.000 | 2.00 |

| contrast (attr − ref) | attr | ref | diff pp | task CI pp | world-cluster CI pp | McNemar p | Holm p | cleared |
|---|---|---|---|---|---|---|---|---|
| attractor − e2d-oneshot | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | **False** |
| attractor − e2d-k3-cleanup | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | **False** |
| attractor − e2d-attractor-iter-no-inhib | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | **False** |
| attractor − e2d-hopping | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | **False** |

**`H5_mask25_N64`** (mask 0.25, noise 0.0, N=64, n=320)

| readout | top-1 | full-pattern exact | Wilson 95% | NLL | margin | conv frac | mean iters |
|---|---|---|---|---|---|---|---|
| `e2d-oneshot` | 16.9% | **0.0%** | [0.000, 0.012] | 4.106 | -0.004 | — | — |
| `e2d-k3-cleanup` | 1.6% | **0.0%** | [0.000, 0.012] | 4.159 | -0.011 | — | — |
| `e2d-attractor-iter` | 1.6% | **0.0%** | [0.000, 0.012] | 4.159 | -0.010 | 1.000 | 4.99 |
| `e2d-attractor-iter-no-inhib` | 1.6% | **0.0%** | [0.000, 0.012] | 4.160 | -0.009 | 1.000 | 5.00 |
| `e2d-hopping` | 1.6% | **0.0%** | [0.000, 0.012] | 4.159 | 0.000 | 1.000 | 2.00 |

| contrast (attr − ref) | attr | ref | diff pp | task CI pp | world-cluster CI pp | McNemar p | Holm p | cleared |
|---|---|---|---|---|---|---|---|---|
| attractor − e2d-oneshot | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | **False** |
| attractor − e2d-k3-cleanup | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | **False** |
| attractor − e2d-attractor-iter-no-inhib | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | **False** |
| attractor − e2d-hopping | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | **False** |

### `sparse_highd_256_16` — high-interference summaries and paired contrasts

**`H0_OP_mask25_N32`** (mask 0.25, noise 0.0, N=32, n=160)

| readout | top-1 | full-pattern exact | Wilson 95% | NLL | margin | conv frac | mean iters |
|---|---|---|---|---|---|---|---|
| `e2d-oneshot` | 97.5% | **10.0%** | [0.062, 0.156] | 2.888 | 0.033 | — | — |
| `e2d-k3-cleanup` | 25.6% | **11.2%** | [0.072, 0.171] | 3.247 | -0.007 | — | — |
| `e2d-attractor-iter` | 3.8% | **0.0%** | [0.000, 0.023] | 3.463 | -0.018 | 0.294 | 7.99 |
| `e2d-attractor-iter-no-inhib` | 3.1% | **0.0%** | [0.000, 0.023] | 3.468 | -0.013 | 0.075 | 8.00 |
| `e2d-hopping` | 3.1% | **0.0%** | [0.000, 0.023] | 3.466 | 0.000 | 1.000 | 2.00 |

| contrast (attr − ref) | attr | ref | diff pp | task CI pp | world-cluster CI pp | McNemar p | Holm p | cleared |
|---|---|---|---|---|---|---|---|---|
| attractor − e2d-oneshot | 0.0% | 10.0% | -10.00 | [-15.0, -5.625] | [-16.25, -5.0] | 3.1e-05 | 6.2e-05 | **False** |
| attractor − e2d-k3-cleanup | 0.0% | 11.2% | -11.25 | [-16.25, -6.875] | [-16.875, -6.25] | 8e-06 | 2.4e-05 | **False** |
| attractor − e2d-attractor-iter-no-inhib | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | **False** |
| attractor − e2d-hopping | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | **False** |

**`H1_mask50_N32`** (mask 0.5, noise 0.0, N=32, n=160)

| readout | top-1 | full-pattern exact | Wilson 95% | NLL | margin | conv frac | mean iters |
|---|---|---|---|---|---|---|---|
| `e2d-oneshot` | 75.0% | **1.9%** | [0.006, 0.054] | 3.058 | 0.014 | — | — |
| `e2d-k3-cleanup` | 11.9% | **2.5%** | [0.010, 0.062] | 3.383 | -0.023 | — | — |
| `e2d-attractor-iter` | 3.1% | **0.0%** | [0.000, 0.023] | 3.466 | -0.018 | 0.294 | 8.00 |
| `e2d-attractor-iter-no-inhib` | 3.1% | **0.0%** | [0.000, 0.023] | 3.468 | -0.013 | 0.163 | 8.00 |
| `e2d-hopping` | 3.1% | **0.0%** | [0.000, 0.023] | 3.466 | 0.000 | 1.000 | 2.00 |

| contrast (attr − ref) | attr | ref | diff pp | task CI pp | world-cluster CI pp | McNemar p | Holm p | cleared |
|---|---|---|---|---|---|---|---|---|
| attractor − e2d-oneshot | 0.0% | 1.9% | -1.88 | [-4.375, 0.0] | [-4.375, 0.0] | 0.25 | 0.5 | **False** |
| attractor − e2d-k3-cleanup | 0.0% | 2.5% | -2.50 | [-5.0, -0.625] | [-4.375, -0.625] | 0.125 | 0.375 | **False** |
| attractor − e2d-attractor-iter-no-inhib | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | **False** |
| attractor − e2d-hopping | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | **False** |

**`H2_mask25_noise25_N32`** (mask 0.25, noise 0.25, N=32, n=160)

| readout | top-1 | full-pattern exact | Wilson 95% | NLL | margin | conv frac | mean iters |
|---|---|---|---|---|---|---|---|
| `e2d-oneshot` | 88.1% | **3.1%** | [0.013, 0.071] | 2.990 | 0.021 | — | — |
| `e2d-k3-cleanup` | 15.6% | **4.4%** | [0.021, 0.087] | 3.346 | -0.018 | — | — |
| `e2d-attractor-iter` | 3.8% | **0.0%** | [0.000, 0.023] | 3.464 | -0.018 | 0.263 | 7.99 |
| `e2d-attractor-iter-no-inhib` | 3.1% | **0.0%** | [0.000, 0.023] | 3.468 | -0.013 | 0.069 | 8.00 |
| `e2d-hopping` | 3.1% | **0.0%** | [0.000, 0.023] | 3.466 | 0.000 | 1.000 | 2.00 |

| contrast (attr − ref) | attr | ref | diff pp | task CI pp | world-cluster CI pp | McNemar p | Holm p | cleared |
|---|---|---|---|---|---|---|---|---|
| attractor − e2d-oneshot | 0.0% | 3.1% | -3.12 | [-6.25, -0.625] | [-6.875, 0.0] | 0.0625 | 0.125 | **False** |
| attractor − e2d-k3-cleanup | 0.0% | 4.4% | -4.38 | [-7.5, -1.875] | [-7.5, -1.875] | 0.0156 | 0.0469 | **False** |
| attractor − e2d-attractor-iter-no-inhib | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | **False** |
| attractor − e2d-hopping | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | **False** |

**`H3_mask50_noise25_N32`** (mask 0.5, noise 0.25, N=32, n=160)

| readout | top-1 | full-pattern exact | Wilson 95% | NLL | margin | conv frac | mean iters |
|---|---|---|---|---|---|---|---|
| `e2d-oneshot` | 55.6% | **0.0%** | [0.000, 0.023] | 3.138 | 0.002 | — | — |
| `e2d-k3-cleanup` | 7.5% | **0.6%** | [0.001, 0.035] | 3.424 | -0.027 | — | — |
| `e2d-attractor-iter` | 3.1% | **0.0%** | [0.000, 0.023] | 3.467 | -0.018 | 0.350 | 7.99 |
| `e2d-attractor-iter-no-inhib` | 3.1% | **0.0%** | [0.000, 0.023] | 3.468 | -0.013 | 0.119 | 8.00 |
| `e2d-hopping` | 3.1% | **0.0%** | [0.000, 0.023] | 3.466 | 0.000 | 1.000 | 2.00 |

| contrast (attr − ref) | attr | ref | diff pp | task CI pp | world-cluster CI pp | McNemar p | Holm p | cleared |
|---|---|---|---|---|---|---|---|---|
| attractor − e2d-oneshot | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | **False** |
| attractor − e2d-k3-cleanup | 0.0% | 0.6% | -0.62 | [-1.875, 0.0] | [-1.875, 0.0] | 1 | 1 | **False** |
| attractor − e2d-attractor-iter-no-inhib | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | **False** |
| attractor − e2d-hopping | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | **False** |

**`H4_noise25_N32`** (mask 0.0, noise 0.25, N=32, n=160)

| readout | top-1 | full-pattern exact | Wilson 95% | NLL | margin | conv frac | mean iters |
|---|---|---|---|---|---|---|---|
| `e2d-oneshot` | 99.4% | **10.6%** | [0.067, 0.164] | 2.891 | 0.034 | — | — |
| `e2d-k3-cleanup` | 28.1% | **11.2%** | [0.072, 0.171] | 3.256 | -0.008 | — | — |
| `e2d-attractor-iter` | 3.1% | **0.0%** | [0.000, 0.023] | 3.464 | -0.018 | 0.263 | 8.00 |
| `e2d-attractor-iter-no-inhib` | 3.1% | **0.0%** | [0.000, 0.023] | 3.468 | -0.013 | 0.081 | 8.00 |
| `e2d-hopping` | 3.1% | **0.0%** | [0.000, 0.023] | 3.466 | 0.000 | 1.000 | 2.00 |

| contrast (attr − ref) | attr | ref | diff pp | task CI pp | world-cluster CI pp | McNemar p | Holm p | cleared |
|---|---|---|---|---|---|---|---|---|
| attractor − e2d-oneshot | 0.0% | 10.6% | -10.62 | [-15.625, -6.25] | [-16.875, -6.25] | 1.5e-05 | 3e-05 | **False** |
| attractor − e2d-k3-cleanup | 0.0% | 11.2% | -11.25 | [-16.25, -6.875] | [-20.0, -5.0] | 8e-06 | 2.4e-05 | **False** |
| attractor − e2d-attractor-iter-no-inhib | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | **False** |
| attractor − e2d-hopping | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | **False** |

**`H5_mask25_N64`** (mask 0.25, noise 0.0, N=64, n=320)

| readout | top-1 | full-pattern exact | Wilson 95% | NLL | margin | conv frac | mean iters |
|---|---|---|---|---|---|---|---|
| `e2d-oneshot` | 94.1% | **0.3%** | [0.001, 0.018] | 3.834 | 0.015 | — | — |
| `e2d-k3-cleanup` | 5.0% | **0.0%** | [0.000, 0.012] | 4.132 | -0.016 | — | — |
| `e2d-attractor-iter` | 1.6% | **0.0%** | [0.000, 0.012] | 4.158 | -0.012 | 0.575 | 7.95 |
| `e2d-attractor-iter-no-inhib` | 1.6% | **0.0%** | [0.000, 0.012] | 4.160 | -0.010 | 0.756 | 7.94 |
| `e2d-hopping` | 1.6% | **0.0%** | [0.000, 0.012] | 4.159 | 0.000 | 1.000 | 2.00 |

| contrast (attr − ref) | attr | ref | diff pp | task CI pp | world-cluster CI pp | McNemar p | Holm p | cleared |
|---|---|---|---|---|---|---|---|---|
| attractor − e2d-oneshot | 0.0% | 0.3% | -0.31 | [-0.938, 0.0] | [-0.938, 0.0] | 1 | 1 | **False** |
| attractor − e2d-k3-cleanup | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | **False** |
| attractor − e2d-attractor-iter-no-inhib | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | **False** |
| attractor − e2d-hopping | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | **False** |

### `sparse_highd_512_16` — high-interference summaries and paired contrasts

**`H0_OP_mask25_N32`** (mask 0.25, noise 0.0, N=32, n=160)

| readout | top-1 | full-pattern exact | Wilson 95% | NLL | margin | conv frac | mean iters |
|---|---|---|---|---|---|---|---|
| `e2d-oneshot` | 98.8% | **28.1%** | [0.217, 0.355] | 2.676 | 0.049 | — | — |
| `e2d-k3-cleanup` | 53.1% | **41.2%** | [0.339, 0.490] | 2.856 | 0.032 | — | — |
| `e2d-attractor-iter` | 4.4% | **0.0%** | [0.000, 0.023] | 3.461 | -0.019 | 0.119 | 8.00 |
| `e2d-attractor-iter-no-inhib` | 3.1% | **0.0%** | [0.000, 0.023] | 3.468 | -0.014 | 0.013 | 8.00 |
| `e2d-hopping` | 3.1% | **0.0%** | [0.000, 0.023] | 3.466 | 0.000 | 1.000 | 2.00 |

| contrast (attr − ref) | attr | ref | diff pp | task CI pp | world-cluster CI pp | McNemar p | Holm p | cleared |
|---|---|---|---|---|---|---|---|---|
| attractor − e2d-oneshot | 0.0% | 28.1% | -28.12 | [-35.0, -21.25] | [-35.0, -18.734] | 0 | 0 | **False** |
| attractor − e2d-k3-cleanup | 0.0% | 41.2% | -41.25 | [-48.75, -33.75] | [-52.5, -26.875] | 0 | 0 | **False** |
| attractor − e2d-attractor-iter-no-inhib | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | **False** |
| attractor − e2d-hopping | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | **False** |

**`H1_mask50_N32`** (mask 0.5, noise 0.0, N=32, n=160)

| readout | top-1 | full-pattern exact | Wilson 95% | NLL | margin | conv frac | mean iters |
|---|---|---|---|---|---|---|---|
| `e2d-oneshot` | 81.2% | **13.8%** | [0.093, 0.199] | 2.823 | 0.027 | — | — |
| `e2d-k3-cleanup` | 31.2% | **20.6%** | [0.151, 0.276] | 3.124 | -0.002 | — | — |
| `e2d-attractor-iter` | 2.5% | **0.0%** | [0.000, 0.023] | 3.464 | -0.019 | 0.106 | 8.00 |
| `e2d-attractor-iter-no-inhib` | 3.1% | **0.0%** | [0.000, 0.023] | 3.468 | -0.014 | 0.013 | 8.00 |
| `e2d-hopping` | 3.1% | **0.0%** | [0.000, 0.023] | 3.466 | 0.000 | 1.000 | 2.00 |

| contrast (attr − ref) | attr | ref | diff pp | task CI pp | world-cluster CI pp | McNemar p | Holm p | cleared |
|---|---|---|---|---|---|---|---|---|
| attractor − e2d-oneshot | 0.0% | 13.8% | -13.75 | [-19.375, -8.75] | [-18.75, -9.375] | 0 | 0 | **False** |
| attractor − e2d-k3-cleanup | 0.0% | 20.6% | -20.62 | [-27.5, -14.375] | [-28.125, -15.0] | 0 | 0 | **False** |
| attractor − e2d-attractor-iter-no-inhib | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | **False** |
| attractor − e2d-hopping | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | **False** |

**`H2_mask25_noise25_N32`** (mask 0.25, noise 0.25, N=32, n=160)

| readout | top-1 | full-pattern exact | Wilson 95% | NLL | margin | conv frac | mean iters |
|---|---|---|---|---|---|---|---|
| `e2d-oneshot` | 89.4% | **11.2%** | [0.072, 0.171] | 2.785 | 0.034 | — | — |
| `e2d-k3-cleanup` | 35.0% | **25.6%** | [0.195, 0.329] | 3.058 | 0.007 | — | — |
| `e2d-attractor-iter` | 3.8% | **0.0%** | [0.000, 0.023] | 3.462 | -0.019 | 0.100 | 7.99 |
| `e2d-attractor-iter-no-inhib` | 3.1% | **0.0%** | [0.000, 0.023] | 3.468 | -0.014 | 0.006 | 8.00 |
| `e2d-hopping` | 3.1% | **0.0%** | [0.000, 0.023] | 3.466 | 0.000 | 1.000 | 2.00 |

| contrast (attr − ref) | attr | ref | diff pp | task CI pp | world-cluster CI pp | McNemar p | Holm p | cleared |
|---|---|---|---|---|---|---|---|---|
| attractor − e2d-oneshot | 0.0% | 11.2% | -11.25 | [-16.25, -6.25] | [-15.0, -8.125] | 8e-06 | 1.6e-05 | **False** |
| attractor − e2d-k3-cleanup | 0.0% | 25.6% | -25.62 | [-32.5, -18.75] | [-35.0, -16.25] | 0 | 0 | **False** |
| attractor − e2d-attractor-iter-no-inhib | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | **False** |
| attractor − e2d-hopping | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | **False** |

**`H3_mask50_noise25_N32`** (mask 0.5, noise 0.25, N=32, n=160)

| readout | top-1 | full-pattern exact | Wilson 95% | NLL | margin | conv frac | mean iters |
|---|---|---|---|---|---|---|---|
| `e2d-oneshot` | 54.4% | **6.2%** | [0.034, 0.111] | 2.968 | 0.007 | — | — |
| `e2d-k3-cleanup` | 19.4% | **10.6%** | [0.067, 0.164] | 3.278 | -0.019 | — | — |
| `e2d-attractor-iter` | 3.1% | **0.0%** | [0.000, 0.023] | 3.464 | -0.019 | 0.094 | 8.00 |
| `e2d-attractor-iter-no-inhib` | 3.1% | **0.0%** | [0.000, 0.023] | 3.468 | -0.014 | 0.000 | 8.00 |
| `e2d-hopping` | 3.1% | **0.0%** | [0.000, 0.023] | 3.466 | 0.000 | 1.000 | 2.00 |

| contrast (attr − ref) | attr | ref | diff pp | task CI pp | world-cluster CI pp | McNemar p | Holm p | cleared |
|---|---|---|---|---|---|---|---|---|
| attractor − e2d-oneshot | 0.0% | 6.2% | -6.25 | [-10.0, -2.5] | [-9.375, -3.75] | 0.00195 | 0.00391 | **False** |
| attractor − e2d-k3-cleanup | 0.0% | 10.6% | -10.62 | [-15.625, -6.25] | [-16.875, -6.25] | 1.5e-05 | 4.5e-05 | **False** |
| attractor − e2d-attractor-iter-no-inhib | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | **False** |
| attractor − e2d-hopping | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | **False** |

**`H4_noise25_N32`** (mask 0.0, noise 0.25, N=32, n=160)

| readout | top-1 | full-pattern exact | Wilson 95% | NLL | margin | conv frac | mean iters |
|---|---|---|---|---|---|---|---|
| `e2d-oneshot` | 100.0% | **31.2%** | [0.246, 0.388] | 2.636 | 0.055 | — | — |
| `e2d-k3-cleanup` | 63.7% | **47.5%** | [0.399, 0.552] | 2.746 | 0.044 | — | — |
| `e2d-attractor-iter` | 3.8% | **0.0%** | [0.000, 0.023] | 3.460 | -0.019 | 0.113 | 8.00 |
| `e2d-attractor-iter-no-inhib` | 3.1% | **0.0%** | [0.000, 0.023] | 3.468 | -0.014 | 0.006 | 8.00 |
| `e2d-hopping` | 3.1% | **0.0%** | [0.000, 0.023] | 3.466 | 0.000 | 1.000 | 2.00 |

| contrast (attr − ref) | attr | ref | diff pp | task CI pp | world-cluster CI pp | McNemar p | Holm p | cleared |
|---|---|---|---|---|---|---|---|---|
| attractor − e2d-oneshot | 0.0% | 31.2% | -31.25 | [-38.141, -24.375] | [-41.25, -21.25] | 0 | 0 | **False** |
| attractor − e2d-k3-cleanup | 0.0% | 47.5% | -47.50 | [-55.0, -40.0] | [-61.875, -33.125] | 0 | 0 | **False** |
| attractor − e2d-attractor-iter-no-inhib | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | **False** |
| attractor − e2d-hopping | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | **False** |

**`H5_mask25_N64`** (mask 0.25, noise 0.0, N=64, n=320)

| readout | top-1 | full-pattern exact | Wilson 95% | NLL | margin | conv frac | mean iters |
|---|---|---|---|---|---|---|---|
| `e2d-oneshot` | 95.0% | **2.5%** | [0.013, 0.049] | 3.718 | 0.022 | — | — |
| `e2d-k3-cleanup` | 10.9% | **1.9%** | [0.009, 0.040] | 4.094 | -0.016 | — | — |
| `e2d-attractor-iter` | 2.2% | **0.0%** | [0.000, 0.012] | 4.157 | -0.014 | 0.225 | 7.98 |
| `e2d-attractor-iter-no-inhib` | 1.6% | **0.0%** | [0.000, 0.012] | 4.160 | -0.012 | 0.237 | 7.99 |
| `e2d-hopping` | 1.6% | **0.0%** | [0.000, 0.012] | 4.159 | 0.000 | 1.000 | 2.00 |

| contrast (attr − ref) | attr | ref | diff pp | task CI pp | world-cluster CI pp | McNemar p | Holm p | cleared |
|---|---|---|---|---|---|---|---|---|
| attractor − e2d-oneshot | 0.0% | 2.5% | -2.50 | [-4.375, -0.938] | [-4.375, -0.938] | 0.00781 | 0.0234 | **False** |
| attractor − e2d-k3-cleanup | 0.0% | 1.9% | -1.88 | [-3.438, -0.625] | [-4.375, 0.0] | 0.0312 | 0.0625 | **False** |
| attractor − e2d-attractor-iter-no-inhib | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | **False** |
| attractor − e2d-hopping | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | **False** |

## NLL contrasts (paired mean difference attr − ref; negative = attractor better; primary geometry `sparse_highd_512_16`)

| condition | ref | diff | item CI | world-cluster CI |
|---|---|---|---|---|
| `H0_OP_mask25_N32` | e2d-oneshot | +0.786 | [0.73689, 0.83576] | [0.71467, 0.84516] |
| `H0_OP_mask25_N32` | e2d-k3-cleanup | +0.606 | [0.50425, 0.70724] | [0.3822, 0.78152] |
| `H0_OP_mask25_N32` | e2d-attractor-iter-no-inhib | -0.007 | [-0.01381, -0.00018] | [-0.01008, -0.00416] |
| `H0_OP_mask25_N32` | e2d-hopping | -0.004 | [-0.02032, 0.01116] | [-0.00741, -0.0016] |
| `H1_mask50_N32` | e2d-oneshot | +0.641 | [0.58278, 0.70532] | [0.57852, 0.71282] |
| `H1_mask50_N32` | e2d-k3-cleanup | +0.339 | [0.25863, 0.42712] | [0.2481, 0.43543] |
| `H1_mask50_N32` | e2d-attractor-iter-no-inhib | -0.004 | [-0.01149, 0.00234] | [-0.0065, -0.00211] |
| `H1_mask50_N32` | e2d-hopping | -0.002 | [-0.01788, 0.01364] | [-0.0037, 0.00033] |
| `H2_mask25_noise25_N32` | e2d-oneshot | +0.677 | [0.62537, 0.72792] | [0.62591, 0.72734] |
| `H2_mask25_noise25_N32` | e2d-k3-cleanup | +0.403 | [0.30982, 0.5012] | [0.26798, 0.52974] |
| `H2_mask25_noise25_N32` | e2d-attractor-iter-no-inhib | -0.007 | [-0.01369, 1e-05] | [-0.00988, -0.00432] |
| `H2_mask25_noise25_N32` | e2d-hopping | -0.004 | [-0.0202, 0.01122] | [-0.00685, -0.00205] |
| `H3_mask50_noise25_N32` | e2d-oneshot | +0.497 | [0.43974, 0.55972] | [0.46405, 0.52354] |
| `H3_mask50_noise25_N32` | e2d-k3-cleanup | +0.186 | [0.11784, 0.26145] | [0.10752, 0.28894] |
| `H3_mask50_noise25_N32` | e2d-attractor-iter-no-inhib | -0.004 | [-0.01101, 0.0027] | [-0.00644, -0.00112] |
| `H3_mask50_noise25_N32` | e2d-hopping | -0.001 | [-0.01756, 0.01394] | [-0.00386, 0.00121] |
| `H4_noise25_N32` | e2d-oneshot | +0.825 | [0.77772, 0.87244] | [0.73601, 0.89924] |
| `H4_noise25_N32` | e2d-k3-cleanup | +0.714 | [0.61652, 0.81467] | [0.4887, 0.91237] |
| `H4_noise25_N32` | e2d-attractor-iter-no-inhib | -0.008 | [-0.01494, -0.00099] | [-0.01184, -0.0044] |
| `H4_noise25_N32` | e2d-hopping | -0.005 | [-0.02146, 0.01044] | [-0.00901, -0.00219] |
| `H5_mask25_N64` | e2d-oneshot | +0.439 | [0.41861, 0.46019] | [0.39567, 0.47019] |
| `H5_mask25_N64` | e2d-k3-cleanup | +0.063 | [0.04549, 0.08306] | [0.03869, 0.08732] |
| `H5_mask25_N64` | e2d-attractor-iter-no-inhib | -0.003 | [-0.00604, -8e-05] | [-0.00588, -0.00026] |
| `H5_mask25_N64` | e2d-hopping | -0.002 | [-0.00926, 0.00544] | [-0.00476, 0.00096] |

## Secondary family F2 at operating point (primary geometry `sparse_highd_512_16`, Holm m=2)

| contrast | contrast acc | oneshot acc | diff pp | task CI pp | world-cluster CI pp | McNemar p | Holm p | cleared |
|---|---|---|---|---|---|---|---|---|
| k3 - oneshot | 41.2% | 28.1% | +13.12 | [7.5, 19.375] | [8.125, 18.125] | 4.9e-05 | 4.9e-05 | **True** |
| attractor_no_inhib - oneshot | 0.0% | 28.1% | -28.12 | [-35.0, -21.25] | [-35.0, -18.734] | 0 | 0 | **False** |

## Iteration / convergence diagnostics at high-interference conditions

Per-iteration full-pattern exact (t=1..8):

### `current_kwta64`

| condition | readout | t=1 | t=2 | t=3 | t=4 | t=5 | t=6 | t=7 | t=8 |
|---|---|---|---|---|---|---|---|---|---|
| `H0_OP_mask25_N32` | `e2d-attractor-iter` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `H0_OP_mask25_N32` | `e2d-attractor-iter-no-inhib` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `H0_OP_mask25_N32` | `e2d-hopping` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `H1_mask50_N32` | `e2d-attractor-iter` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `H1_mask50_N32` | `e2d-attractor-iter-no-inhib` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `H1_mask50_N32` | `e2d-hopping` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `H2_mask25_noise25_N32` | `e2d-attractor-iter` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `H2_mask25_noise25_N32` | `e2d-attractor-iter-no-inhib` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `H2_mask25_noise25_N32` | `e2d-hopping` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `H3_mask50_noise25_N32` | `e2d-attractor-iter` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `H3_mask50_noise25_N32` | `e2d-attractor-iter-no-inhib` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `H3_mask50_noise25_N32` | `e2d-hopping` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `H4_noise25_N32` | `e2d-attractor-iter` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `H4_noise25_N32` | `e2d-attractor-iter-no-inhib` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `H4_noise25_N32` | `e2d-hopping` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `H5_mask25_N64` | `e2d-attractor-iter` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `H5_mask25_N64` | `e2d-attractor-iter-no-inhib` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `H5_mask25_N64` | `e2d-hopping` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

Attractor fixed-point diagnostics (mean over probes/worlds; `support_eq_any` = fixed-point support equals some stored key's support):

| condition | conv frac attr | mean iters attr | conv frac no-inhib | mean iters no-inhib | conv frac hop | mean iters hop | key_top1 | support_eq_true | support_eq_any | mean self-overlap |
|---|---|---|---|---|---|---|---|---|---|---|
| `H0_OP_mask25_N32` | 1.000 | 5.10 | 1.000 | 5.00 | 1.000 | 2.00 | 0.031 | 0.000 | 0.000 | 0.768 |
| `H1_mask50_N32` | 1.000 | 5.09 | 1.000 | 5.00 | 1.000 | 2.00 | 0.031 | 0.000 | 0.000 | 0.768 |
| `H2_mask25_noise25_N32` | 1.000 | 5.09 | 1.000 | 5.00 | 1.000 | 2.00 | 0.031 | 0.000 | 0.000 | 0.768 |
| `H3_mask50_noise25_N32` | 1.000 | 5.08 | 1.000 | 5.00 | 1.000 | 2.00 | 0.031 | 0.000 | 0.000 | 0.767 |
| `H4_noise25_N32` | 1.000 | 5.13 | 1.000 | 5.00 | 1.000 | 2.00 | 0.031 | 0.000 | 0.000 | 0.768 |
| `H5_mask25_N64` | 1.000 | 4.99 | 1.000 | 5.00 | 1.000 | 2.00 | 0.016 | 0.000 | 0.000 | 0.759 |

### `sparse_highd_256_16`

| condition | readout | t=1 | t=2 | t=3 | t=4 | t=5 | t=6 | t=7 | t=8 |
|---|---|---|---|---|---|---|---|---|---|
| `H0_OP_mask25_N32` | `e2d-attractor-iter` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `H0_OP_mask25_N32` | `e2d-attractor-iter-no-inhib` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `H0_OP_mask25_N32` | `e2d-hopping` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `H1_mask50_N32` | `e2d-attractor-iter` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `H1_mask50_N32` | `e2d-attractor-iter-no-inhib` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `H1_mask50_N32` | `e2d-hopping` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `H2_mask25_noise25_N32` | `e2d-attractor-iter` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `H2_mask25_noise25_N32` | `e2d-attractor-iter-no-inhib` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `H2_mask25_noise25_N32` | `e2d-hopping` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `H3_mask50_noise25_N32` | `e2d-attractor-iter` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `H3_mask50_noise25_N32` | `e2d-attractor-iter-no-inhib` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `H3_mask50_noise25_N32` | `e2d-hopping` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `H4_noise25_N32` | `e2d-attractor-iter` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `H4_noise25_N32` | `e2d-attractor-iter-no-inhib` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `H4_noise25_N32` | `e2d-hopping` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `H5_mask25_N64` | `e2d-attractor-iter` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `H5_mask25_N64` | `e2d-attractor-iter-no-inhib` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `H5_mask25_N64` | `e2d-hopping` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

Attractor fixed-point diagnostics (mean over probes/worlds; `support_eq_any` = fixed-point support equals some stored key's support):

| condition | conv frac attr | mean iters attr | conv frac no-inhib | mean iters no-inhib | conv frac hop | mean iters hop | key_top1 | support_eq_true | support_eq_any | mean self-overlap |
|---|---|---|---|---|---|---|---|---|---|---|
| `H0_OP_mask25_N32` | 0.294 | 7.99 | 0.075 | 8.00 | 1.000 | 2.00 | 0.037 | 0.000 | 0.000 | 0.437 |
| `H1_mask50_N32` | 0.294 | 8.00 | 0.163 | 8.00 | 1.000 | 2.00 | 0.031 | 0.000 | 0.000 | 0.432 |
| `H2_mask25_noise25_N32` | 0.263 | 7.99 | 0.069 | 8.00 | 1.000 | 2.00 | 0.031 | 0.000 | 0.000 | 0.436 |
| `H3_mask50_noise25_N32` | 0.350 | 7.99 | 0.119 | 8.00 | 1.000 | 2.00 | 0.031 | 0.000 | 0.000 | 0.431 |
| `H4_noise25_N32` | 0.263 | 8.00 | 0.081 | 8.00 | 1.000 | 2.00 | 0.031 | 0.000 | 0.000 | 0.436 |
| `H5_mask25_N64` | 0.575 | 7.95 | 0.756 | 7.94 | 1.000 | 2.00 | 0.019 | 0.000 | 0.000 | 0.409 |

### `sparse_highd_512_16`

| condition | readout | t=1 | t=2 | t=3 | t=4 | t=5 | t=6 | t=7 | t=8 |
|---|---|---|---|---|---|---|---|---|---|
| `H0_OP_mask25_N32` | `e2d-attractor-iter` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `H0_OP_mask25_N32` | `e2d-attractor-iter-no-inhib` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `H0_OP_mask25_N32` | `e2d-hopping` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `H1_mask50_N32` | `e2d-attractor-iter` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `H1_mask50_N32` | `e2d-attractor-iter-no-inhib` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `H1_mask50_N32` | `e2d-hopping` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `H2_mask25_noise25_N32` | `e2d-attractor-iter` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `H2_mask25_noise25_N32` | `e2d-attractor-iter-no-inhib` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `H2_mask25_noise25_N32` | `e2d-hopping` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `H3_mask50_noise25_N32` | `e2d-attractor-iter` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `H3_mask50_noise25_N32` | `e2d-attractor-iter-no-inhib` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `H3_mask50_noise25_N32` | `e2d-hopping` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `H4_noise25_N32` | `e2d-attractor-iter` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `H4_noise25_N32` | `e2d-attractor-iter-no-inhib` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `H4_noise25_N32` | `e2d-hopping` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `H5_mask25_N64` | `e2d-attractor-iter` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `H5_mask25_N64` | `e2d-attractor-iter-no-inhib` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `H5_mask25_N64` | `e2d-hopping` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

Attractor fixed-point diagnostics (mean over probes/worlds; `support_eq_any` = fixed-point support equals some stored key's support):

| condition | conv frac attr | mean iters attr | conv frac no-inhib | mean iters no-inhib | conv frac hop | mean iters hop | key_top1 | support_eq_true | support_eq_any | mean self-overlap |
|---|---|---|---|---|---|---|---|---|---|---|
| `H0_OP_mask25_N32` | 0.119 | 8.00 | 0.013 | 8.00 | 1.000 | 2.00 | 0.031 | 0.000 | 0.000 | 0.372 |
| `H1_mask50_N32` | 0.106 | 8.00 | 0.013 | 8.00 | 1.000 | 2.00 | 0.031 | 0.000 | 0.000 | 0.369 |
| `H2_mask25_noise25_N32` | 0.100 | 7.99 | 0.006 | 8.00 | 1.000 | 2.00 | 0.031 | 0.000 | 0.000 | 0.371 |
| `H3_mask50_noise25_N32` | 0.094 | 8.00 | 0.000 | 8.00 | 1.000 | 2.00 | 0.031 | 0.000 | 0.000 | 0.368 |
| `H4_noise25_N32` | 0.113 | 8.00 | 0.006 | 8.00 | 1.000 | 2.00 | 0.031 | 0.000 | 0.000 | 0.373 |
| `H5_mask25_N64` | 0.225 | 7.98 | 0.237 | 7.99 | 1.000 | 2.00 | 0.019 | 0.000 | 0.000 | 0.351 |

## Controls at the operating point (H0; mean over worlds and probes)

| geometry | control | readout | top-1 | full-pattern exact | NLL |
|---|---|---|---|---|---|
| `current_kwta64` | shuffled_cue | `e2d-oneshot` | 3.8% | 0.0% | 3.467 |
| `current_kwta64` | shuffled_cue | `e2d-k3-cleanup` | 4.4% | 0.0% | 3.467 |
| `current_kwta64` | shuffled_cue | `e2d-attractor-iter` | 3.1% | 0.0% | 3.467 |
| `current_kwta64` | shuffled_cue | `e2d-attractor-iter-no-inhib` | 3.1% | 0.0% | 3.467 |
| `current_kwta64` | shuffled_cue | `e2d-hopping` | 3.1% | 0.0% | 3.466 |
| `current_kwta64` | wrong_memory | `e2d-oneshot` | 3.1% | 0.0% | 3.503 |
| `current_kwta64` | wrong_memory | `e2d-k3-cleanup` | 3.1% | 0.0% | 3.502 |
| `current_kwta64` | wrong_memory | `e2d-attractor-iter` | 3.1% | 0.0% | 3.503 |
| `current_kwta64` | wrong_memory | `e2d-attractor-iter-no-inhib` | 3.1% | 0.0% | 3.502 |
| `current_kwta64` | wrong_memory | `e2d-hopping` | 3.1% | 0.0% | 3.505 |
| `current_kwta64` | no_memory | `e2d-oneshot` | 3.1% | 0.0% | 3.466 |
| `current_kwta64` | no_memory | `e2d-k3-cleanup` | 3.1% | 0.0% | 3.466 |
| `current_kwta64` | no_memory | `e2d-attractor-iter` | 3.1% | 0.0% | 3.466 |
| `current_kwta64` | no_memory | `e2d-attractor-iter-no-inhib` | 3.1% | 0.0% | 3.466 |
| `current_kwta64` | no_memory | `e2d-hopping` | 3.1% | 0.0% | 3.466 |
| `sparse_highd_256_16` | shuffled_cue | `e2d-oneshot` | 1.9% | 0.0% | 3.488 |
| `sparse_highd_256_16` | shuffled_cue | `e2d-k3-cleanup` | 2.5% | 0.0% | 3.478 |
| `sparse_highd_256_16` | shuffled_cue | `e2d-attractor-iter` | 3.1% | 0.0% | 3.470 |
| `sparse_highd_256_16` | shuffled_cue | `e2d-attractor-iter-no-inhib` | 3.1% | 0.0% | 3.468 |
| `sparse_highd_256_16` | shuffled_cue | `e2d-hopping` | 3.1% | 0.0% | 3.466 |
| `sparse_highd_256_16` | wrong_memory | `e2d-oneshot` | 3.8% | 0.0% | 3.504 |
| `sparse_highd_256_16` | wrong_memory | `e2d-k3-cleanup` | 3.1% | 0.0% | 3.504 |
| `sparse_highd_256_16` | wrong_memory | `e2d-attractor-iter` | 3.1% | 0.0% | 3.503 |
| `sparse_highd_256_16` | wrong_memory | `e2d-attractor-iter-no-inhib` | 3.1% | 0.0% | 3.503 |
| `sparse_highd_256_16` | wrong_memory | `e2d-hopping` | 3.1% | 0.0% | 3.505 |
| `sparse_highd_256_16` | no_memory | `e2d-oneshot` | 3.1% | 0.0% | 3.466 |
| `sparse_highd_256_16` | no_memory | `e2d-k3-cleanup` | 3.1% | 0.0% | 3.466 |
| `sparse_highd_256_16` | no_memory | `e2d-attractor-iter` | 3.1% | 0.0% | 3.466 |
| `sparse_highd_256_16` | no_memory | `e2d-attractor-iter-no-inhib` | 3.1% | 0.0% | 3.466 |
| `sparse_highd_256_16` | no_memory | `e2d-hopping` | 3.1% | 0.0% | 3.466 |
| `sparse_highd_512_16` | shuffled_cue | `e2d-oneshot` | 3.8% | 0.0% | 3.564 |
| `sparse_highd_512_16` | shuffled_cue | `e2d-k3-cleanup` | 4.4% | 0.0% | 3.496 |
| `sparse_highd_512_16` | shuffled_cue | `e2d-attractor-iter` | 2.5% | 0.0% | 3.472 |
| `sparse_highd_512_16` | shuffled_cue | `e2d-attractor-iter-no-inhib` | 3.1% | 0.0% | 3.468 |
| `sparse_highd_512_16` | shuffled_cue | `e2d-hopping` | 3.1% | 0.0% | 3.466 |
| `sparse_highd_512_16` | wrong_memory | `e2d-oneshot` | 3.8% | 0.0% | 3.502 |
| `sparse_highd_512_16` | wrong_memory | `e2d-k3-cleanup` | 3.1% | 0.0% | 3.503 |
| `sparse_highd_512_16` | wrong_memory | `e2d-attractor-iter` | 3.1% | 0.0% | 3.502 |
| `sparse_highd_512_16` | wrong_memory | `e2d-attractor-iter-no-inhib` | 3.1% | 0.0% | 3.502 |
| `sparse_highd_512_16` | wrong_memory | `e2d-hopping` | 3.1% | 0.0% | 3.505 |
| `sparse_highd_512_16` | no_memory | `e2d-oneshot` | 3.1% | 0.0% | 3.466 |
| `sparse_highd_512_16` | no_memory | `e2d-k3-cleanup` | 3.1% | 0.0% | 3.466 |
| `sparse_highd_512_16` | no_memory | `e2d-attractor-iter` | 3.1% | 0.0% | 3.466 |
| `sparse_highd_512_16` | no_memory | `e2d-attractor-iter-no-inhib` | 3.1% | 0.0% | 3.466 |
| `sparse_highd_512_16` | no_memory | `e2d-hopping` | 3.1% | 0.0% | 3.466 |

## Capacity summary at ρ=0.4 (full-pattern exact ≥ 0.5 → capacity_50; mean over 5 worlds)

| geometry | cue level | readout | capacity_50 | full exact by N (8, 16, 32, 64, 128, 256) |
|---|---|---|---|---|
| `current_kwta64` | `m0_n0` | `e2d-oneshot` | 0 | 0.00 0.00 0.00 0.00 0.00 0.00 |
| `current_kwta64` | `m0_n0` | `e2d-k3-cleanup` | 0 | 0.00 0.00 0.00 0.00 0.00 0.00 |
| `current_kwta64` | `m0_n0` | `e2d-attractor-iter` | 0 | 0.00 0.00 0.00 0.00 0.00 0.00 |
| `current_kwta64` | `m0_n0` | `e2d-attractor-iter-no-inhib` | 0 | 0.00 0.00 0.00 0.00 0.00 0.00 |
| `current_kwta64` | `m0_n0` | `e2d-hopping` | 0 | 0.00 0.00 0.00 0.00 0.00 0.00 |
| `current_kwta64` | `m0_n0.25` | `e2d-oneshot` | 0 | 0.00 0.00 0.00 0.00 0.00 0.00 |
| `current_kwta64` | `m0_n0.25` | `e2d-k3-cleanup` | 0 | 0.00 0.00 0.00 0.00 0.00 0.00 |
| `current_kwta64` | `m0_n0.25` | `e2d-attractor-iter` | 0 | 0.00 0.00 0.00 0.00 0.00 0.00 |
| `current_kwta64` | `m0_n0.25` | `e2d-attractor-iter-no-inhib` | 0 | 0.00 0.00 0.00 0.00 0.00 0.00 |
| `current_kwta64` | `m0_n0.25` | `e2d-hopping` | 0 | 0.00 0.00 0.00 0.00 0.00 0.00 |
| `current_kwta64` | `m0.25_n0` | `e2d-oneshot` | 0 | 0.00 0.00 0.00 0.00 0.00 0.00 |
| `current_kwta64` | `m0.25_n0` | `e2d-k3-cleanup` | 0 | 0.00 0.00 0.00 0.00 0.00 0.00 |
| `current_kwta64` | `m0.25_n0` | `e2d-attractor-iter` | 0 | 0.00 0.00 0.00 0.00 0.00 0.00 |
| `current_kwta64` | `m0.25_n0` | `e2d-attractor-iter-no-inhib` | 0 | 0.00 0.00 0.00 0.00 0.00 0.00 |
| `current_kwta64` | `m0.25_n0` | `e2d-hopping` | 0 | 0.00 0.00 0.00 0.00 0.00 0.00 |
| `current_kwta64` | `m0.25_n0.25` | `e2d-oneshot` | 0 | 0.00 0.00 0.00 0.00 0.00 0.00 |
| `current_kwta64` | `m0.25_n0.25` | `e2d-k3-cleanup` | 0 | 0.00 0.00 0.00 0.00 0.00 0.00 |
| `current_kwta64` | `m0.25_n0.25` | `e2d-attractor-iter` | 0 | 0.00 0.00 0.00 0.00 0.00 0.00 |
| `current_kwta64` | `m0.25_n0.25` | `e2d-attractor-iter-no-inhib` | 0 | 0.00 0.00 0.00 0.00 0.00 0.00 |
| `current_kwta64` | `m0.25_n0.25` | `e2d-hopping` | 0 | 0.00 0.00 0.00 0.00 0.00 0.00 |
| `current_kwta64` | `m0.5_n0` | `e2d-oneshot` | 0 | 0.00 0.00 0.00 0.00 0.00 0.00 |
| `current_kwta64` | `m0.5_n0` | `e2d-k3-cleanup` | 0 | 0.00 0.00 0.00 0.00 0.00 0.00 |
| `current_kwta64` | `m0.5_n0` | `e2d-attractor-iter` | 0 | 0.00 0.00 0.00 0.00 0.00 0.00 |
| `current_kwta64` | `m0.5_n0` | `e2d-attractor-iter-no-inhib` | 0 | 0.00 0.00 0.00 0.00 0.00 0.00 |
| `current_kwta64` | `m0.5_n0` | `e2d-hopping` | 0 | 0.00 0.00 0.00 0.00 0.00 0.00 |
| `current_kwta64` | `m0.5_n0.25` | `e2d-oneshot` | 0 | 0.00 0.00 0.00 0.00 0.00 0.00 |
| `current_kwta64` | `m0.5_n0.25` | `e2d-k3-cleanup` | 0 | 0.00 0.00 0.00 0.00 0.00 0.00 |
| `current_kwta64` | `m0.5_n0.25` | `e2d-attractor-iter` | 0 | 0.00 0.00 0.00 0.00 0.00 0.00 |
| `current_kwta64` | `m0.5_n0.25` | `e2d-attractor-iter-no-inhib` | 0 | 0.00 0.00 0.00 0.00 0.00 0.00 |
| `current_kwta64` | `m0.5_n0.25` | `e2d-hopping` | 0 | 0.00 0.00 0.00 0.00 0.00 0.00 |
| `sparse_highd_256_16` | `m0_n0` | `e2d-oneshot` | 16 | 1.00 0.91 0.46 0.05 0.00 0.00 |
| `sparse_highd_256_16` | `m0_n0` | `e2d-k3-cleanup` | 16 | 1.00 0.91 0.47 0.05 0.00 0.00 |
| `sparse_highd_256_16` | `m0_n0` | `e2d-attractor-iter` | 0 | 0.00 0.00 0.00 0.00 0.00 0.00 |
| `sparse_highd_256_16` | `m0_n0` | `e2d-attractor-iter-no-inhib` | 0 | 0.00 0.00 0.00 0.00 0.00 0.00 |
| `sparse_highd_256_16` | `m0_n0` | `e2d-hopping` | 0 | 0.00 0.00 0.00 0.00 0.00 0.00 |
| `sparse_highd_256_16` | `m0_n0.25` | `e2d-oneshot` | 8 | 0.82 0.38 0.11 0.00 0.00 0.00 |
| `sparse_highd_256_16` | `m0_n0.25` | `e2d-k3-cleanup` | 16 | 1.00 0.55 0.11 0.00 0.00 0.00 |
| `sparse_highd_256_16` | `m0_n0.25` | `e2d-attractor-iter` | 0 | 0.00 0.00 0.00 0.00 0.00 0.00 |
| `sparse_highd_256_16` | `m0_n0.25` | `e2d-attractor-iter-no-inhib` | 0 | 0.00 0.00 0.00 0.00 0.00 0.00 |
| `sparse_highd_256_16` | `m0_n0.25` | `e2d-hopping` | 0 | 0.00 0.00 0.00 0.00 0.00 0.00 |
| `sparse_highd_256_16` | `m0.25_n0` | `e2d-oneshot` | 8 | 0.82 0.40 0.10 0.00 0.00 0.00 |
| `sparse_highd_256_16` | `m0.25_n0` | `e2d-k3-cleanup` | 16 | 0.95 0.57 0.11 0.00 0.00 0.00 |
| `sparse_highd_256_16` | `m0.25_n0` | `e2d-attractor-iter` | 0 | 0.00 0.00 0.00 0.00 0.00 0.00 |
| `sparse_highd_256_16` | `m0.25_n0` | `e2d-attractor-iter-no-inhib` | 0 | 0.00 0.00 0.00 0.00 0.00 0.00 |
| `sparse_highd_256_16` | `m0.25_n0` | `e2d-hopping` | 0 | 0.00 0.00 0.00 0.00 0.00 0.00 |
| `sparse_highd_256_16` | `m0.25_n0.25` | `e2d-oneshot` | 8 | 0.60 0.24 0.03 0.00 0.00 0.00 |
| `sparse_highd_256_16` | `m0.25_n0.25` | `e2d-k3-cleanup` | 8 | 0.97 0.40 0.04 0.00 0.00 0.00 |
| `sparse_highd_256_16` | `m0.25_n0.25` | `e2d-attractor-iter` | 0 | 0.00 0.00 0.00 0.00 0.00 0.00 |
| `sparse_highd_256_16` | `m0.25_n0.25` | `e2d-attractor-iter-no-inhib` | 0 | 0.00 0.00 0.00 0.00 0.00 0.00 |
| `sparse_highd_256_16` | `m0.25_n0.25` | `e2d-hopping` | 0 | 0.00 0.00 0.00 0.00 0.00 0.00 |
| `sparse_highd_256_16` | `m0.5_n0` | `e2d-oneshot` | 0 | 0.35 0.09 0.02 0.00 0.00 0.00 |
| `sparse_highd_256_16` | `m0.5_n0` | `e2d-k3-cleanup` | 8 | 0.75 0.31 0.03 0.00 0.00 0.00 |
| `sparse_highd_256_16` | `m0.5_n0` | `e2d-attractor-iter` | 0 | 0.00 0.00 0.00 0.00 0.00 0.00 |
| `sparse_highd_256_16` | `m0.5_n0` | `e2d-attractor-iter-no-inhib` | 0 | 0.00 0.00 0.00 0.00 0.00 0.00 |
| `sparse_highd_256_16` | `m0.5_n0` | `e2d-hopping` | 0 | 0.00 0.00 0.00 0.00 0.00 0.00 |
| `sparse_highd_256_16` | `m0.5_n0.25` | `e2d-oneshot` | 0 | 0.20 0.04 0.00 0.00 0.00 0.00 |
| `sparse_highd_256_16` | `m0.5_n0.25` | `e2d-k3-cleanup` | 8 | 0.60 0.17 0.01 0.00 0.00 0.00 |
| `sparse_highd_256_16` | `m0.5_n0.25` | `e2d-attractor-iter` | 0 | 0.00 0.00 0.00 0.00 0.00 0.00 |
| `sparse_highd_256_16` | `m0.5_n0.25` | `e2d-attractor-iter-no-inhib` | 0 | 0.00 0.00 0.00 0.00 0.00 0.00 |
| `sparse_highd_256_16` | `m0.5_n0.25` | `e2d-hopping` | 0 | 0.00 0.00 0.00 0.00 0.00 0.00 |
| `sparse_highd_512_16` | `m0_n0` | `e2d-oneshot` | 32 | 1.00 1.00 0.93 0.26 0.02 0.00 |
| `sparse_highd_512_16` | `m0_n0` | `e2d-k3-cleanup` | 32 | 1.00 1.00 0.93 0.26 0.02 0.00 |
| `sparse_highd_512_16` | `m0_n0` | `e2d-attractor-iter` | 0 | 0.40 0.00 0.00 0.00 0.00 0.00 |
| `sparse_highd_512_16` | `m0_n0` | `e2d-attractor-iter-no-inhib` | 0 | 0.00 0.00 0.00 0.00 0.00 0.00 |
| `sparse_highd_512_16` | `m0_n0` | `e2d-hopping` | 0 | 0.00 0.00 0.00 0.00 0.00 0.00 |
| `sparse_highd_512_16` | `m0_n0.25` | `e2d-oneshot` | 16 | 0.97 0.78 0.31 0.02 0.00 0.00 |
| `sparse_highd_512_16` | `m0_n0.25` | `e2d-k3-cleanup` | 16 | 1.00 0.94 0.47 0.03 0.00 0.00 |
| `sparse_highd_512_16` | `m0_n0.25` | `e2d-attractor-iter` | 0 | 0.35 0.00 0.00 0.00 0.00 0.00 |
| `sparse_highd_512_16` | `m0_n0.25` | `e2d-attractor-iter-no-inhib` | 0 | 0.00 0.00 0.00 0.00 0.00 0.00 |
| `sparse_highd_512_16` | `m0_n0.25` | `e2d-hopping` | 0 | 0.00 0.00 0.00 0.00 0.00 0.00 |
| `sparse_highd_512_16` | `m0.25_n0` | `e2d-oneshot` | 16 | 0.88 0.64 0.28 0.03 0.00 0.00 |
| `sparse_highd_512_16` | `m0.25_n0` | `e2d-k3-cleanup` | 16 | 1.00 0.91 0.41 0.02 0.00 0.00 |
| `sparse_highd_512_16` | `m0.25_n0` | `e2d-attractor-iter` | 0 | 0.28 0.00 0.00 0.00 0.00 0.00 |
| `sparse_highd_512_16` | `m0.25_n0` | `e2d-attractor-iter-no-inhib` | 0 | 0.00 0.00 0.00 0.00 0.00 0.00 |
| `sparse_highd_512_16` | `m0.25_n0` | `e2d-hopping` | 0 | 0.00 0.00 0.00 0.00 0.00 0.00 |
| `sparse_highd_512_16` | `m0.25_n0.25` | `e2d-oneshot` | 8 | 0.90 0.40 0.11 0.00 0.00 0.00 |
| `sparse_highd_512_16` | `m0.25_n0.25` | `e2d-k3-cleanup` | 16 | 0.97 0.78 0.26 0.01 0.00 0.00 |
| `sparse_highd_512_16` | `m0.25_n0.25` | `e2d-attractor-iter` | 0 | 0.28 0.00 0.00 0.00 0.00 0.00 |
| `sparse_highd_512_16` | `m0.25_n0.25` | `e2d-attractor-iter-no-inhib` | 0 | 0.00 0.00 0.00 0.00 0.00 0.00 |
| `sparse_highd_512_16` | `m0.25_n0.25` | `e2d-hopping` | 0 | 0.00 0.00 0.00 0.00 0.00 0.00 |
| `sparse_highd_512_16` | `m0.5_n0` | `e2d-oneshot` | 8 | 0.60 0.26 0.14 0.02 0.00 0.00 |
| `sparse_highd_512_16` | `m0.5_n0` | `e2d-k3-cleanup` | 16 | 0.95 0.68 0.21 0.01 0.00 0.00 |
| `sparse_highd_512_16` | `m0.5_n0` | `e2d-attractor-iter` | 0 | 0.28 0.00 0.00 0.00 0.00 0.00 |
| `sparse_highd_512_16` | `m0.5_n0` | `e2d-attractor-iter-no-inhib` | 0 | 0.00 0.00 0.00 0.00 0.00 0.00 |
| `sparse_highd_512_16` | `m0.5_n0` | `e2d-hopping` | 0 | 0.00 0.00 0.00 0.00 0.00 0.00 |
| `sparse_highd_512_16` | `m0.5_n0.25` | `e2d-oneshot` | 8 | 0.50 0.19 0.06 0.01 0.00 0.00 |
| `sparse_highd_512_16` | `m0.5_n0.25` | `e2d-k3-cleanup` | 8 | 0.75 0.46 0.11 0.01 0.00 0.00 |
| `sparse_highd_512_16` | `m0.5_n0.25` | `e2d-attractor-iter` | 0 | 0.20 0.00 0.00 0.00 0.00 0.00 |
| `sparse_highd_512_16` | `m0.5_n0.25` | `e2d-attractor-iter-no-inhib` | 0 | 0.00 0.00 0.00 0.00 0.00 0.00 |
| `sparse_highd_512_16` | `m0.5_n0.25` | `e2d-hopping` | 0 | 0.00 0.00 0.00 0.00 0.00 0.00 |

## Capacity curves — full grid (mean full-pattern exact over 5 worlds)

### `current_kwta64`

| ρ | cue | readout | N=8 | N=16 | N=32 | N=64 | N=128 | N=256 |
|---|---|---|---|---|---|---|---|---|
| 0 | `m0_n0` | `e2d-oneshot` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0 | `m0_n0` | `e2d-k3-cleanup` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0 | `m0_n0` | `e2d-attractor-iter` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0 | `m0_n0` | `e2d-attractor-iter-no-inhib` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0 | `m0_n0` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0 | `m0_n0.25` | `e2d-oneshot` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0 | `m0_n0.25` | `e2d-k3-cleanup` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0 | `m0_n0.25` | `e2d-attractor-iter` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0 | `m0_n0.25` | `e2d-attractor-iter-no-inhib` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0 | `m0_n0.25` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0 | `m0.25_n0` | `e2d-oneshot` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0 | `m0.25_n0` | `e2d-k3-cleanup` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0 | `m0.25_n0` | `e2d-attractor-iter` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0 | `m0.25_n0` | `e2d-attractor-iter-no-inhib` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0 | `m0.25_n0` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0 | `m0.25_n0.25` | `e2d-oneshot` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0 | `m0.25_n0.25` | `e2d-k3-cleanup` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0 | `m0.25_n0.25` | `e2d-attractor-iter` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0 | `m0.25_n0.25` | `e2d-attractor-iter-no-inhib` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0 | `m0.25_n0.25` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0 | `m0.5_n0` | `e2d-oneshot` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0 | `m0.5_n0` | `e2d-k3-cleanup` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0 | `m0.5_n0` | `e2d-attractor-iter` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0 | `m0.5_n0` | `e2d-attractor-iter-no-inhib` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0 | `m0.5_n0` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0 | `m0.5_n0.25` | `e2d-oneshot` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0 | `m0.5_n0.25` | `e2d-k3-cleanup` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0 | `m0.5_n0.25` | `e2d-attractor-iter` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0 | `m0.5_n0.25` | `e2d-attractor-iter-no-inhib` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0 | `m0.5_n0.25` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.1 | `m0_n0` | `e2d-oneshot` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.1 | `m0_n0` | `e2d-k3-cleanup` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.1 | `m0_n0` | `e2d-attractor-iter` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.1 | `m0_n0` | `e2d-attractor-iter-no-inhib` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.1 | `m0_n0` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.1 | `m0_n0.25` | `e2d-oneshot` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.1 | `m0_n0.25` | `e2d-k3-cleanup` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.1 | `m0_n0.25` | `e2d-attractor-iter` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.1 | `m0_n0.25` | `e2d-attractor-iter-no-inhib` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.1 | `m0_n0.25` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.1 | `m0.25_n0` | `e2d-oneshot` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.1 | `m0.25_n0` | `e2d-k3-cleanup` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.1 | `m0.25_n0` | `e2d-attractor-iter` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.1 | `m0.25_n0` | `e2d-attractor-iter-no-inhib` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.1 | `m0.25_n0` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.1 | `m0.25_n0.25` | `e2d-oneshot` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.1 | `m0.25_n0.25` | `e2d-k3-cleanup` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.1 | `m0.25_n0.25` | `e2d-attractor-iter` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.1 | `m0.25_n0.25` | `e2d-attractor-iter-no-inhib` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.1 | `m0.25_n0.25` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.1 | `m0.5_n0` | `e2d-oneshot` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.1 | `m0.5_n0` | `e2d-k3-cleanup` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.1 | `m0.5_n0` | `e2d-attractor-iter` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.1 | `m0.5_n0` | `e2d-attractor-iter-no-inhib` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.1 | `m0.5_n0` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.1 | `m0.5_n0.25` | `e2d-oneshot` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.1 | `m0.5_n0.25` | `e2d-k3-cleanup` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.1 | `m0.5_n0.25` | `e2d-attractor-iter` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.1 | `m0.5_n0.25` | `e2d-attractor-iter-no-inhib` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.1 | `m0.5_n0.25` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0_n0` | `e2d-oneshot` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0_n0` | `e2d-k3-cleanup` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0_n0` | `e2d-attractor-iter` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0_n0` | `e2d-attractor-iter-no-inhib` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0_n0` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0_n0.25` | `e2d-oneshot` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0_n0.25` | `e2d-k3-cleanup` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0_n0.25` | `e2d-attractor-iter` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0_n0.25` | `e2d-attractor-iter-no-inhib` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0_n0.25` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0.25_n0` | `e2d-oneshot` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0.25_n0` | `e2d-k3-cleanup` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0.25_n0` | `e2d-attractor-iter` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0.25_n0` | `e2d-attractor-iter-no-inhib` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0.25_n0` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0.25_n0.25` | `e2d-oneshot` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0.25_n0.25` | `e2d-k3-cleanup` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0.25_n0.25` | `e2d-attractor-iter` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0.25_n0.25` | `e2d-attractor-iter-no-inhib` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0.25_n0.25` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0.5_n0` | `e2d-oneshot` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0.5_n0` | `e2d-k3-cleanup` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0.5_n0` | `e2d-attractor-iter` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0.5_n0` | `e2d-attractor-iter-no-inhib` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0.5_n0` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0.5_n0.25` | `e2d-oneshot` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0.5_n0.25` | `e2d-k3-cleanup` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0.5_n0.25` | `e2d-attractor-iter` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0.5_n0.25` | `e2d-attractor-iter-no-inhib` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0.5_n0.25` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0_n0` | `e2d-oneshot` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0_n0` | `e2d-k3-cleanup` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0_n0` | `e2d-attractor-iter` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0_n0` | `e2d-attractor-iter-no-inhib` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0_n0` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0_n0.25` | `e2d-oneshot` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0_n0.25` | `e2d-k3-cleanup` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0_n0.25` | `e2d-attractor-iter` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0_n0.25` | `e2d-attractor-iter-no-inhib` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0_n0.25` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0.25_n0` | `e2d-oneshot` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0.25_n0` | `e2d-k3-cleanup` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0.25_n0` | `e2d-attractor-iter` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0.25_n0` | `e2d-attractor-iter-no-inhib` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0.25_n0` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0.25_n0.25` | `e2d-oneshot` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0.25_n0.25` | `e2d-k3-cleanup` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0.25_n0.25` | `e2d-attractor-iter` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0.25_n0.25` | `e2d-attractor-iter-no-inhib` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0.25_n0.25` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0.5_n0` | `e2d-oneshot` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0.5_n0` | `e2d-k3-cleanup` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0.5_n0` | `e2d-attractor-iter` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0.5_n0` | `e2d-attractor-iter-no-inhib` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0.5_n0` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0.5_n0.25` | `e2d-oneshot` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0.5_n0.25` | `e2d-k3-cleanup` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0.5_n0.25` | `e2d-attractor-iter` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0.5_n0.25` | `e2d-attractor-iter-no-inhib` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0.5_n0.25` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

### `sparse_highd_256_16`

| ρ | cue | readout | N=8 | N=16 | N=32 | N=64 | N=128 | N=256 |
|---|---|---|---|---|---|---|---|---|
| 0 | `m0_n0` | `e2d-oneshot` | 1.000 | 1.000 | 1.000 | 0.953 | 0.311 | 0.001 |
| 0 | `m0_n0` | `e2d-k3-cleanup` | 1.000 | 1.000 | 1.000 | 0.953 | 0.312 | 0.001 |
| 0 | `m0_n0` | `e2d-attractor-iter` | 1.000 | 1.000 | 0.906 | 0.166 | 0.002 | 0.000 |
| 0 | `m0_n0` | `e2d-attractor-iter-no-inhib` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0 | `m0_n0` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0 | `m0_n0.25` | `e2d-oneshot` | 1.000 | 1.000 | 0.856 | 0.278 | 0.011 | 0.000 |
| 0 | `m0_n0.25` | `e2d-k3-cleanup` | 1.000 | 1.000 | 0.981 | 0.556 | 0.020 | 0.000 |
| 0 | `m0_n0.25` | `e2d-attractor-iter` | 1.000 | 1.000 | 0.744 | 0.041 | 0.000 | 0.000 |
| 0 | `m0_n0.25` | `e2d-attractor-iter-no-inhib` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0 | `m0_n0.25` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0 | `m0.25_n0` | `e2d-oneshot` | 1.000 | 0.938 | 0.738 | 0.231 | 0.002 | 0.000 |
| 0 | `m0.25_n0` | `e2d-k3-cleanup` | 1.000 | 1.000 | 0.975 | 0.491 | 0.006 | 0.000 |
| 0 | `m0.25_n0` | `e2d-attractor-iter` | 1.000 | 1.000 | 0.688 | 0.028 | 0.000 | 0.000 |
| 0 | `m0.25_n0` | `e2d-attractor-iter-no-inhib` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0 | `m0.25_n0` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0 | `m0.25_n0.25` | `e2d-oneshot` | 1.000 | 0.762 | 0.325 | 0.031 | 0.000 | 0.000 |
| 0 | `m0.25_n0.25` | `e2d-k3-cleanup` | 1.000 | 0.988 | 0.769 | 0.212 | 0.002 | 0.000 |
| 0 | `m0.25_n0.25` | `e2d-attractor-iter` | 1.000 | 0.925 | 0.362 | 0.003 | 0.000 | 0.000 |
| 0 | `m0.25_n0.25` | `e2d-attractor-iter-no-inhib` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0 | `m0.25_n0.25` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0 | `m0.5_n0` | `e2d-oneshot` | 0.875 | 0.625 | 0.231 | 0.016 | 0.000 | 0.000 |
| 0 | `m0.5_n0` | `e2d-k3-cleanup` | 1.000 | 0.950 | 0.731 | 0.128 | 0.000 | 0.000 |
| 0 | `m0.5_n0` | `e2d-attractor-iter` | 1.000 | 0.938 | 0.319 | 0.003 | 0.000 | 0.000 |
| 0 | `m0.5_n0` | `e2d-attractor-iter-no-inhib` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0 | `m0.5_n0` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0 | `m0.5_n0.25` | `e2d-oneshot` | 0.800 | 0.388 | 0.069 | 0.000 | 0.000 | 0.000 |
| 0 | `m0.5_n0.25` | `e2d-k3-cleanup` | 0.925 | 0.762 | 0.419 | 0.022 | 0.000 | 0.000 |
| 0 | `m0.5_n0.25` | `e2d-attractor-iter` | 0.900 | 0.775 | 0.138 | 0.000 | 0.000 | 0.000 |
| 0 | `m0.5_n0.25` | `e2d-attractor-iter-no-inhib` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0 | `m0.5_n0.25` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.1 | `m0_n0` | `e2d-oneshot` | 1.000 | 1.000 | 1.000 | 0.772 | 0.084 | 0.000 |
| 0.1 | `m0_n0` | `e2d-k3-cleanup` | 1.000 | 1.000 | 1.000 | 0.772 | 0.084 | 0.000 |
| 0.1 | `m0_n0` | `e2d-attractor-iter` | 1.000 | 0.812 | 0.212 | 0.003 | 0.000 | 0.000 |
| 0.1 | `m0_n0` | `e2d-attractor-iter-no-inhib` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.1 | `m0_n0` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.1 | `m0_n0.25` | `e2d-oneshot` | 1.000 | 0.925 | 0.662 | 0.119 | 0.000 | 0.000 |
| 0.1 | `m0_n0.25` | `e2d-k3-cleanup` | 1.000 | 1.000 | 0.912 | 0.225 | 0.002 | 0.000 |
| 0.1 | `m0_n0.25` | `e2d-attractor-iter` | 1.000 | 0.738 | 0.050 | 0.000 | 0.000 | 0.000 |
| 0.1 | `m0_n0.25` | `e2d-attractor-iter-no-inhib` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.1 | `m0_n0.25` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.1 | `m0.25_n0` | `e2d-oneshot` | 0.975 | 0.938 | 0.544 | 0.094 | 0.003 | 0.000 |
| 0.1 | `m0.25_n0` | `e2d-k3-cleanup` | 1.000 | 1.000 | 0.869 | 0.206 | 0.008 | 0.000 |
| 0.1 | `m0.25_n0` | `e2d-attractor-iter` | 1.000 | 0.700 | 0.037 | 0.000 | 0.000 | 0.000 |
| 0.1 | `m0.25_n0` | `e2d-attractor-iter-no-inhib` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.1 | `m0.25_n0` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.1 | `m0.25_n0.25` | `e2d-oneshot` | 0.975 | 0.625 | 0.219 | 0.028 | 0.002 | 0.000 |
| 0.1 | `m0.25_n0.25` | `e2d-k3-cleanup` | 1.000 | 0.925 | 0.588 | 0.062 | 0.002 | 0.000 |
| 0.1 | `m0.25_n0.25` | `e2d-attractor-iter` | 1.000 | 0.512 | 0.019 | 0.000 | 0.000 | 0.000 |
| 0.1 | `m0.25_n0.25` | `e2d-attractor-iter-no-inhib` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.1 | `m0.25_n0.25` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.1 | `m0.5_n0` | `e2d-oneshot` | 0.750 | 0.550 | 0.225 | 0.022 | 0.000 | 0.000 |
| 0.1 | `m0.5_n0` | `e2d-k3-cleanup` | 0.975 | 0.887 | 0.537 | 0.069 | 0.002 | 0.000 |
| 0.1 | `m0.5_n0` | `e2d-attractor-iter` | 0.875 | 0.512 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.1 | `m0.5_n0` | `e2d-attractor-iter-no-inhib` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.1 | `m0.5_n0` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.1 | `m0.5_n0.25` | `e2d-oneshot` | 0.725 | 0.388 | 0.062 | 0.003 | 0.000 | 0.000 |
| 0.1 | `m0.5_n0.25` | `e2d-k3-cleanup` | 0.900 | 0.787 | 0.287 | 0.013 | 0.000 | 0.000 |
| 0.1 | `m0.5_n0.25` | `e2d-attractor-iter` | 0.850 | 0.350 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.1 | `m0.5_n0.25` | `e2d-attractor-iter-no-inhib` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.1 | `m0.5_n0.25` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0_n0` | `e2d-oneshot` | 1.000 | 1.000 | 0.956 | 0.434 | 0.014 | 0.000 |
| 0.2 | `m0_n0` | `e2d-k3-cleanup` | 1.000 | 1.000 | 0.956 | 0.438 | 0.014 | 0.000 |
| 0.2 | `m0_n0` | `e2d-attractor-iter` | 0.825 | 0.087 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0_n0` | `e2d-attractor-iter-no-inhib` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0_n0` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0_n0.25` | `e2d-oneshot` | 0.950 | 0.775 | 0.406 | 0.025 | 0.000 | 0.000 |
| 0.2 | `m0_n0.25` | `e2d-k3-cleanup` | 1.000 | 0.925 | 0.631 | 0.053 | 0.000 | 0.000 |
| 0.2 | `m0_n0.25` | `e2d-attractor-iter` | 0.750 | 0.013 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0_n0.25` | `e2d-attractor-iter-no-inhib` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0_n0.25` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0.25_n0` | `e2d-oneshot` | 0.975 | 0.750 | 0.381 | 0.031 | 0.002 | 0.000 |
| 0.2 | `m0.25_n0` | `e2d-k3-cleanup` | 1.000 | 0.938 | 0.606 | 0.047 | 0.000 | 0.000 |
| 0.2 | `m0.25_n0` | `e2d-attractor-iter` | 0.825 | 0.025 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0.25_n0` | `e2d-attractor-iter-no-inhib` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0.25_n0` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0.25_n0.25` | `e2d-oneshot` | 0.850 | 0.562 | 0.144 | 0.006 | 0.000 | 0.000 |
| 0.2 | `m0.25_n0.25` | `e2d-k3-cleanup` | 1.000 | 0.838 | 0.388 | 0.016 | 0.000 | 0.000 |
| 0.2 | `m0.25_n0.25` | `e2d-attractor-iter` | 0.600 | 0.013 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0.25_n0.25` | `e2d-attractor-iter-no-inhib` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0.25_n0.25` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0.5_n0` | `e2d-oneshot` | 0.625 | 0.300 | 0.119 | 0.009 | 0.000 | 0.000 |
| 0.2 | `m0.5_n0` | `e2d-k3-cleanup` | 0.900 | 0.725 | 0.287 | 0.006 | 0.000 | 0.000 |
| 0.2 | `m0.5_n0` | `e2d-attractor-iter` | 0.500 | 0.013 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0.5_n0` | `e2d-attractor-iter-no-inhib` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0.5_n0` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0.5_n0.25` | `e2d-oneshot` | 0.425 | 0.150 | 0.019 | 0.003 | 0.000 | 0.000 |
| 0.2 | `m0.5_n0.25` | `e2d-k3-cleanup` | 0.850 | 0.550 | 0.106 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0.5_n0.25` | `e2d-attractor-iter` | 0.375 | 0.025 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0.5_n0.25` | `e2d-attractor-iter-no-inhib` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0.5_n0.25` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0_n0` | `e2d-oneshot` | 1.000 | 0.912 | 0.463 | 0.050 | 0.000 | 0.000 |
| 0.4 | `m0_n0` | `e2d-k3-cleanup` | 1.000 | 0.912 | 0.475 | 0.050 | 0.000 | 0.000 |
| 0.4 | `m0_n0` | `e2d-attractor-iter` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0_n0` | `e2d-attractor-iter-no-inhib` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0_n0` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0_n0.25` | `e2d-oneshot` | 0.825 | 0.375 | 0.106 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0_n0.25` | `e2d-k3-cleanup` | 1.000 | 0.550 | 0.113 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0_n0.25` | `e2d-attractor-iter` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0_n0.25` | `e2d-attractor-iter-no-inhib` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0_n0.25` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0.25_n0` | `e2d-oneshot` | 0.825 | 0.400 | 0.100 | 0.003 | 0.000 | 0.000 |
| 0.4 | `m0.25_n0` | `e2d-k3-cleanup` | 0.950 | 0.575 | 0.113 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0.25_n0` | `e2d-attractor-iter` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0.25_n0` | `e2d-attractor-iter-no-inhib` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0.25_n0` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0.25_n0.25` | `e2d-oneshot` | 0.600 | 0.237 | 0.031 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0.25_n0.25` | `e2d-k3-cleanup` | 0.975 | 0.400 | 0.044 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0.25_n0.25` | `e2d-attractor-iter` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0.25_n0.25` | `e2d-attractor-iter-no-inhib` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0.25_n0.25` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0.5_n0` | `e2d-oneshot` | 0.350 | 0.087 | 0.019 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0.5_n0` | `e2d-k3-cleanup` | 0.750 | 0.312 | 0.025 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0.5_n0` | `e2d-attractor-iter` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0.5_n0` | `e2d-attractor-iter-no-inhib` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0.5_n0` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0.5_n0.25` | `e2d-oneshot` | 0.200 | 0.037 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0.5_n0.25` | `e2d-k3-cleanup` | 0.600 | 0.175 | 0.006 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0.5_n0.25` | `e2d-attractor-iter` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0.5_n0.25` | `e2d-attractor-iter-no-inhib` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0.5_n0.25` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

### `sparse_highd_512_16`

| ρ | cue | readout | N=8 | N=16 | N=32 | N=64 | N=128 | N=256 |
|---|---|---|---|---|---|---|---|---|
| 0 | `m0_n0` | `e2d-oneshot` | 1.000 | 1.000 | 1.000 | 1.000 | 0.994 | 0.680 |
| 0 | `m0_n0` | `e2d-k3-cleanup` | 1.000 | 1.000 | 1.000 | 1.000 | 0.994 | 0.683 |
| 0 | `m0_n0` | `e2d-attractor-iter` | 1.000 | 1.000 | 1.000 | 0.994 | 0.853 | 0.099 |
| 0 | `m0_n0` | `e2d-attractor-iter-no-inhib` | 0.100 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0 | `m0_n0` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0 | `m0_n0.25` | `e2d-oneshot` | 1.000 | 1.000 | 0.969 | 0.800 | 0.397 | 0.010 |
| 0 | `m0_n0.25` | `e2d-k3-cleanup` | 1.000 | 1.000 | 1.000 | 0.978 | 0.720 | 0.052 |
| 0 | `m0_n0.25` | `e2d-attractor-iter` | 1.000 | 1.000 | 1.000 | 0.963 | 0.514 | 0.006 |
| 0 | `m0_n0.25` | `e2d-attractor-iter-no-inhib` | 0.025 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0 | `m0_n0.25` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0 | `m0.25_n0` | `e2d-oneshot` | 1.000 | 1.000 | 0.950 | 0.797 | 0.303 | 0.004 |
| 0 | `m0.25_n0` | `e2d-k3-cleanup` | 1.000 | 1.000 | 0.994 | 0.978 | 0.641 | 0.027 |
| 0 | `m0.25_n0` | `e2d-attractor-iter` | 1.000 | 1.000 | 1.000 | 0.966 | 0.461 | 0.002 |
| 0 | `m0.25_n0` | `e2d-attractor-iter-no-inhib` | 0.025 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0 | `m0.25_n0` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0 | `m0.25_n0.25` | `e2d-oneshot` | 0.975 | 0.925 | 0.700 | 0.378 | 0.045 | 0.000 |
| 0 | `m0.25_n0.25` | `e2d-k3-cleanup` | 1.000 | 0.988 | 0.975 | 0.794 | 0.311 | 0.005 |
| 0 | `m0.25_n0.25` | `e2d-attractor-iter` | 1.000 | 0.988 | 0.956 | 0.819 | 0.192 | 0.000 |
| 0 | `m0.25_n0.25` | `e2d-attractor-iter-no-inhib` | 0.025 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0 | `m0.25_n0.25` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0 | `m0.5_n0` | `e2d-oneshot` | 0.975 | 0.850 | 0.512 | 0.219 | 0.020 | 0.000 |
| 0 | `m0.5_n0` | `e2d-k3-cleanup` | 0.975 | 0.975 | 0.912 | 0.713 | 0.230 | 0.004 |
| 0 | `m0.5_n0` | `e2d-attractor-iter` | 0.975 | 0.963 | 0.887 | 0.716 | 0.136 | 0.001 |
| 0 | `m0.5_n0` | `e2d-attractor-iter-no-inhib` | 0.025 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0 | `m0.5_n0` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0 | `m0.5_n0.25` | `e2d-oneshot` | 0.850 | 0.600 | 0.281 | 0.069 | 0.000 | 0.000 |
| 0 | `m0.5_n0.25` | `e2d-k3-cleanup` | 0.925 | 0.863 | 0.731 | 0.394 | 0.062 | 0.000 |
| 0 | `m0.5_n0.25` | `e2d-attractor-iter` | 0.950 | 0.875 | 0.750 | 0.375 | 0.031 | 0.000 |
| 0 | `m0.5_n0.25` | `e2d-attractor-iter-no-inhib` | 0.025 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0 | `m0.5_n0.25` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.1 | `m0_n0` | `e2d-oneshot` | 1.000 | 1.000 | 1.000 | 0.994 | 0.859 | 0.191 |
| 0.1 | `m0_n0` | `e2d-k3-cleanup` | 1.000 | 1.000 | 1.000 | 0.994 | 0.861 | 0.193 |
| 0.1 | `m0_n0` | `e2d-attractor-iter` | 1.000 | 1.000 | 0.981 | 0.400 | 0.009 | 0.000 |
| 0.1 | `m0_n0` | `e2d-attractor-iter-no-inhib` | 0.025 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.1 | `m0_n0` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.1 | `m0_n0.25` | `e2d-oneshot` | 1.000 | 1.000 | 0.956 | 0.575 | 0.094 | 0.002 |
| 0.1 | `m0_n0.25` | `e2d-k3-cleanup` | 1.000 | 1.000 | 1.000 | 0.856 | 0.214 | 0.002 |
| 0.1 | `m0_n0.25` | `e2d-attractor-iter` | 1.000 | 1.000 | 0.906 | 0.125 | 0.002 | 0.000 |
| 0.1 | `m0_n0.25` | `e2d-attractor-iter-no-inhib` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.1 | `m0_n0.25` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.1 | `m0.25_n0` | `e2d-oneshot` | 1.000 | 1.000 | 0.875 | 0.494 | 0.080 | 0.001 |
| 0.1 | `m0.25_n0` | `e2d-k3-cleanup` | 1.000 | 1.000 | 0.994 | 0.812 | 0.202 | 0.003 |
| 0.1 | `m0.25_n0` | `e2d-attractor-iter` | 1.000 | 1.000 | 0.900 | 0.119 | 0.000 | 0.000 |
| 0.1 | `m0.25_n0` | `e2d-attractor-iter-no-inhib` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.1 | `m0.25_n0` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.1 | `m0.25_n0.25` | `e2d-oneshot` | 0.950 | 0.850 | 0.569 | 0.166 | 0.008 | 0.000 |
| 0.1 | `m0.25_n0.25` | `e2d-k3-cleanup` | 1.000 | 0.963 | 0.900 | 0.491 | 0.052 | 0.000 |
| 0.1 | `m0.25_n0.25` | `e2d-attractor-iter` | 0.975 | 0.963 | 0.650 | 0.037 | 0.000 | 0.000 |
| 0.1 | `m0.25_n0.25` | `e2d-attractor-iter-no-inhib` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.1 | `m0.25_n0.25` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.1 | `m0.5_n0` | `e2d-oneshot` | 0.950 | 0.787 | 0.481 | 0.103 | 0.011 | 0.000 |
| 0.1 | `m0.5_n0` | `e2d-k3-cleanup` | 1.000 | 0.963 | 0.881 | 0.438 | 0.036 | 0.000 |
| 0.1 | `m0.5_n0` | `e2d-attractor-iter` | 0.975 | 0.950 | 0.650 | 0.025 | 0.000 | 0.000 |
| 0.1 | `m0.5_n0` | `e2d-attractor-iter-no-inhib` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.1 | `m0.5_n0` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.1 | `m0.5_n0.25` | `e2d-oneshot` | 0.625 | 0.512 | 0.212 | 0.006 | 0.000 | 0.000 |
| 0.1 | `m0.5_n0.25` | `e2d-k3-cleanup` | 0.850 | 0.750 | 0.569 | 0.169 | 0.006 | 0.000 |
| 0.1 | `m0.5_n0.25` | `e2d-attractor-iter` | 0.875 | 0.787 | 0.381 | 0.009 | 0.000 | 0.000 |
| 0.1 | `m0.5_n0.25` | `e2d-attractor-iter-no-inhib` | 0.025 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.1 | `m0.5_n0.25` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0_n0` | `e2d-oneshot` | 1.000 | 1.000 | 1.000 | 0.941 | 0.405 | 0.027 |
| 0.2 | `m0_n0` | `e2d-k3-cleanup` | 1.000 | 1.000 | 1.000 | 0.941 | 0.405 | 0.027 |
| 0.2 | `m0_n0` | `e2d-attractor-iter` | 1.000 | 0.825 | 0.106 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0_n0` | `e2d-attractor-iter-no-inhib` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0_n0` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0_n0.25` | `e2d-oneshot` | 1.000 | 0.963 | 0.800 | 0.325 | 0.023 | 0.000 |
| 0.2 | `m0_n0.25` | `e2d-k3-cleanup` | 1.000 | 1.000 | 0.969 | 0.503 | 0.036 | 0.000 |
| 0.2 | `m0_n0.25` | `e2d-attractor-iter` | 1.000 | 0.725 | 0.025 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0_n0.25` | `e2d-attractor-iter-no-inhib` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0_n0.25` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0.25_n0` | `e2d-oneshot` | 1.000 | 0.950 | 0.725 | 0.272 | 0.030 | 0.001 |
| 0.2 | `m0.25_n0` | `e2d-k3-cleanup` | 1.000 | 0.988 | 0.912 | 0.447 | 0.039 | 0.000 |
| 0.2 | `m0.25_n0` | `e2d-attractor-iter` | 1.000 | 0.762 | 0.025 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0.25_n0` | `e2d-attractor-iter-no-inhib` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0.25_n0` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0.25_n0.25` | `e2d-oneshot` | 0.950 | 0.700 | 0.419 | 0.084 | 0.002 | 0.000 |
| 0.2 | `m0.25_n0.25` | `e2d-k3-cleanup` | 1.000 | 0.975 | 0.756 | 0.228 | 0.009 | 0.000 |
| 0.2 | `m0.25_n0.25` | `e2d-attractor-iter` | 1.000 | 0.575 | 0.006 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0.25_n0.25` | `e2d-attractor-iter-no-inhib` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0.25_n0.25` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0.5_n0` | `e2d-oneshot` | 0.750 | 0.450 | 0.287 | 0.069 | 0.006 | 0.000 |
| 0.2 | `m0.5_n0` | `e2d-k3-cleanup` | 1.000 | 0.825 | 0.619 | 0.191 | 0.009 | 0.000 |
| 0.2 | `m0.5_n0` | `e2d-attractor-iter` | 0.875 | 0.450 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0.5_n0` | `e2d-attractor-iter-no-inhib` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0.5_n0` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0.5_n0.25` | `e2d-oneshot` | 0.650 | 0.300 | 0.113 | 0.009 | 0.000 | 0.000 |
| 0.2 | `m0.5_n0.25` | `e2d-k3-cleanup` | 0.925 | 0.675 | 0.369 | 0.056 | 0.000 | 0.000 |
| 0.2 | `m0.5_n0.25` | `e2d-attractor-iter` | 0.775 | 0.263 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0.5_n0.25` | `e2d-attractor-iter-no-inhib` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0.5_n0.25` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0_n0` | `e2d-oneshot` | 1.000 | 1.000 | 0.925 | 0.256 | 0.016 | 0.000 |
| 0.4 | `m0_n0` | `e2d-k3-cleanup` | 1.000 | 1.000 | 0.925 | 0.256 | 0.016 | 0.000 |
| 0.4 | `m0_n0` | `e2d-attractor-iter` | 0.400 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0_n0` | `e2d-attractor-iter-no-inhib` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0_n0` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0_n0.25` | `e2d-oneshot` | 0.975 | 0.775 | 0.312 | 0.022 | 0.000 | 0.000 |
| 0.4 | `m0_n0.25` | `e2d-k3-cleanup` | 1.000 | 0.938 | 0.475 | 0.025 | 0.000 | 0.000 |
| 0.4 | `m0_n0.25` | `e2d-attractor-iter` | 0.350 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0_n0.25` | `e2d-attractor-iter-no-inhib` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0_n0.25` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0.25_n0` | `e2d-oneshot` | 0.875 | 0.637 | 0.281 | 0.025 | 0.003 | 0.000 |
| 0.4 | `m0.25_n0` | `e2d-k3-cleanup` | 1.000 | 0.912 | 0.412 | 0.019 | 0.000 | 0.000 |
| 0.4 | `m0.25_n0` | `e2d-attractor-iter` | 0.275 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0.25_n0` | `e2d-attractor-iter-no-inhib` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0.25_n0` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0.25_n0.25` | `e2d-oneshot` | 0.900 | 0.400 | 0.113 | 0.003 | 0.000 | 0.000 |
| 0.4 | `m0.25_n0.25` | `e2d-k3-cleanup` | 0.975 | 0.775 | 0.256 | 0.009 | 0.000 | 0.000 |
| 0.4 | `m0.25_n0.25` | `e2d-attractor-iter` | 0.275 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0.25_n0.25` | `e2d-attractor-iter-no-inhib` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0.25_n0.25` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0.5_n0` | `e2d-oneshot` | 0.600 | 0.263 | 0.138 | 0.016 | 0.002 | 0.000 |
| 0.4 | `m0.5_n0` | `e2d-k3-cleanup` | 0.950 | 0.675 | 0.206 | 0.013 | 0.000 | 0.000 |
| 0.4 | `m0.5_n0` | `e2d-attractor-iter` | 0.275 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0.5_n0` | `e2d-attractor-iter-no-inhib` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0.5_n0` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0.5_n0.25` | `e2d-oneshot` | 0.500 | 0.188 | 0.062 | 0.006 | 0.000 | 0.000 |
| 0.4 | `m0.5_n0.25` | `e2d-k3-cleanup` | 0.750 | 0.463 | 0.106 | 0.009 | 0.000 | 0.000 |
| 0.4 | `m0.5_n0.25` | `e2d-attractor-iter` | 0.200 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0.5_n0.25` | `e2d-attractor-iter-no-inhib` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0.5_n0.25` | `e2d-hopping` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

## No port / no 2L proposal (honest negative)

The attractor readout did not beat one-shot AND K=3 cleanup in any pre-registered high-interference condition on the primary geometry. Per the pre-registered falsification rule this is recorded as a negative result; no 6L/language port and no 2L test are proposed.

## Regime note (pre-registered grid; cue `m0.25_n0`, N=32; mean over 5 worlds; diagnostic)

| geometry | ρ | `e2d-oneshot` | `e2d-k3-cleanup` | `e2d-attractor-iter` | `e2d-attractor-iter-no-inhib` | `e2d-hopping` |
|---|---|---|---|---|---|---|
| `current_kwta64` | 0 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `current_kwta64` | 0.1 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `current_kwta64` | 0.2 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `current_kwta64` | 0.4 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `sparse_highd_256_16` | 0 | 73.8% | 97.5% | 68.8% | 0.0% | 0.0% |
| `sparse_highd_256_16` | 0.1 | 54.4% | 86.9% | 3.8% | 0.0% | 0.0% |
| `sparse_highd_256_16` | 0.2 | 38.1% | 60.6% | 0.0% | 0.0% | 0.0% |
| `sparse_highd_256_16` | 0.4 | 10.0% | 11.2% | 0.0% | 0.0% | 0.0% |
| `sparse_highd_512_16` | 0 | 95.0% | 99.4% | 100.0% | 0.0% | 0.0% |
| `sparse_highd_512_16` | 0.1 | 87.5% | 99.4% | 90.0% | 0.0% | 0.0% |
| `sparse_highd_512_16` | 0.2 | 72.5% | 91.2% | 2.5% | 0.0% | 0.0% |
| `sparse_highd_512_16` | 0.4 | 28.1% | 41.2% | 0.0% | 0.0% | 0.0% |

The WTA attractor works at low interference (ρ=0: 100.0% full-pattern exact at N=32 for `sparse_highd_512_16`) but collapses at ρ≥0.2; all pre-registered high-interference conditions are at ρ=0.4, so this is diagnostic only and not a win.

## Post-hoc diagnostic (NOT pre-registered): centered covariance sparse Hopfield control (`e2d-hopping-centered`)

- status: `POST_HOC_NOT_PREREGISTERED_EXPLORATORY`
- note: POST_HOC_NOT_PREREGISTERED (exploratory generic associative control added after the first pre-registered run): the pre-registered naive +/-1 Hopfield (e2d-hopping) collapsed to the all-(-1) state in 2 synchronous steps at every cell because sparse 32-of-1024 patterns have large positive pairwise overlap (xi_i.xi_j ~ 896) so the field is dominated by the negative mean. The centered covariance sparse Hopfield below (patterns x - p with p = A_RAW/D_RAW, binary 0/1 state, s <- 1[h > 0]) is reported separately as a post-hoc diagnostic only; it does NOT enter the pre-registered verdict, F1/F2 contrasts, or the win rule.
- definition: centered covariance sparse Hopfield (0/1 state): xc = x - p with p = A_RAW/D_RAW = 0.03125; h = ((s - p) @ xc^T) @ xc; s <- 1[h > 0]; T=8 synchronous; converged on exact stability; r = s_T; geometry-independent

| condition | top-1 | full-pattern exact | Wilson 95% | NLL | margin | conv frac | mean iters |
|---|---|---|---|---|---|---|---|
| `H0_OP_mask25_N32` | 11.9% | **0.0%** | [0.000, 0.023] | 2.795 | -0.000 | 1.000 | 2.81 |
| `H1_mask50_N32` | 12.5% | **0.0%** | [0.000, 0.023] | 2.792 | -0.000 | 1.000 | 2.97 |
| `H2_mask25_noise25_N32` | 11.2% | **0.0%** | [0.000, 0.023] | 2.880 | -0.000 | 1.000 | 2.52 |
| `H3_mask50_noise25_N32` | 8.8% | **0.0%** | [0.000, 0.023] | 2.821 | -0.000 | 1.000 | 2.67 |
| `H4_noise25_N32` | 7.5% | **0.0%** | [0.000, 0.023] | 2.819 | -0.000 | 1.000 | 2.90 |
| `H5_mask25_N64` | 2.5% | **0.0%** | [0.000, 0.012] | 3.950 | -0.057 | 0.591 | 7.26 |

Post-hoc paired contrasts (Holm m=3 within geometry×condition; cleared = diff>0, both CIs exclude 0, Holm p<0.05 — exploratory only):

| geometry | condition | contrast | a | b | diff pp | task CI pp | world-cluster CI pp | McNemar p | Holm p | cleared |
|---|---|---|---|---|---|---|---|---|---|---|
| `current_kwta64` | `H0_OP_mask25_N32` | hopping_centered - oneshot | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | False |
| `current_kwta64` | `H0_OP_mask25_N32` | hopping_centered - k3 | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | False |
| `current_kwta64` | `H0_OP_mask25_N32` | attractor - hopping_centered | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | False |
| `current_kwta64` | `H1_mask50_N32` | hopping_centered - oneshot | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | False |
| `current_kwta64` | `H1_mask50_N32` | hopping_centered - k3 | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | False |
| `current_kwta64` | `H1_mask50_N32` | attractor - hopping_centered | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | False |
| `current_kwta64` | `H2_mask25_noise25_N32` | hopping_centered - oneshot | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | False |
| `current_kwta64` | `H2_mask25_noise25_N32` | hopping_centered - k3 | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | False |
| `current_kwta64` | `H2_mask25_noise25_N32` | attractor - hopping_centered | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | False |
| `current_kwta64` | `H3_mask50_noise25_N32` | hopping_centered - oneshot | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | False |
| `current_kwta64` | `H3_mask50_noise25_N32` | hopping_centered - k3 | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | False |
| `current_kwta64` | `H3_mask50_noise25_N32` | attractor - hopping_centered | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | False |
| `current_kwta64` | `H4_noise25_N32` | hopping_centered - oneshot | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | False |
| `current_kwta64` | `H4_noise25_N32` | hopping_centered - k3 | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | False |
| `current_kwta64` | `H4_noise25_N32` | attractor - hopping_centered | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | False |
| `current_kwta64` | `H5_mask25_N64` | hopping_centered - oneshot | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | False |
| `current_kwta64` | `H5_mask25_N64` | hopping_centered - k3 | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | False |
| `current_kwta64` | `H5_mask25_N64` | attractor - hopping_centered | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | False |
| `sparse_highd_256_16` | `H0_OP_mask25_N32` | hopping_centered - oneshot | 0.0% | 10.0% | -10.00 | [-15.0, -5.625] | [-16.25, -5.0] | 3.1e-05 | 6.2e-05 | False |
| `sparse_highd_256_16` | `H0_OP_mask25_N32` | hopping_centered - k3 | 0.0% | 11.2% | -11.25 | [-16.25, -6.875] | [-16.875, -6.25] | 8e-06 | 2.4e-05 | False |
| `sparse_highd_256_16` | `H0_OP_mask25_N32` | attractor - hopping_centered | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | False |
| `sparse_highd_256_16` | `H1_mask50_N32` | hopping_centered - oneshot | 0.0% | 1.9% | -1.88 | [-4.375, 0.0] | [-4.375, 0.0] | 0.25 | 0.5 | False |
| `sparse_highd_256_16` | `H1_mask50_N32` | hopping_centered - k3 | 0.0% | 2.5% | -2.50 | [-5.0, -0.625] | [-4.375, -0.625] | 0.125 | 0.375 | False |
| `sparse_highd_256_16` | `H1_mask50_N32` | attractor - hopping_centered | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | False |
| `sparse_highd_256_16` | `H2_mask25_noise25_N32` | hopping_centered - oneshot | 0.0% | 3.1% | -3.12 | [-6.25, -0.625] | [-6.875, 0.0] | 0.0625 | 0.125 | False |
| `sparse_highd_256_16` | `H2_mask25_noise25_N32` | hopping_centered - k3 | 0.0% | 4.4% | -4.38 | [-7.5, -1.875] | [-7.5, -1.875] | 0.0156 | 0.0469 | False |
| `sparse_highd_256_16` | `H2_mask25_noise25_N32` | attractor - hopping_centered | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | False |
| `sparse_highd_256_16` | `H3_mask50_noise25_N32` | hopping_centered - oneshot | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | False |
| `sparse_highd_256_16` | `H3_mask50_noise25_N32` | hopping_centered - k3 | 0.0% | 0.6% | -0.62 | [-1.875, 0.0] | [-1.875, 0.0] | 1 | 1 | False |
| `sparse_highd_256_16` | `H3_mask50_noise25_N32` | attractor - hopping_centered | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | False |
| `sparse_highd_256_16` | `H4_noise25_N32` | hopping_centered - oneshot | 0.0% | 10.6% | -10.62 | [-15.625, -6.25] | [-16.875, -6.25] | 1.5e-05 | 3e-05 | False |
| `sparse_highd_256_16` | `H4_noise25_N32` | hopping_centered - k3 | 0.0% | 11.2% | -11.25 | [-16.25, -6.875] | [-20.0, -5.0] | 8e-06 | 2.4e-05 | False |
| `sparse_highd_256_16` | `H4_noise25_N32` | attractor - hopping_centered | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | False |
| `sparse_highd_256_16` | `H5_mask25_N64` | hopping_centered - oneshot | 0.0% | 0.3% | -0.31 | [-0.938, 0.0] | [-0.938, 0.0] | 1 | 1 | False |
| `sparse_highd_256_16` | `H5_mask25_N64` | hopping_centered - k3 | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | False |
| `sparse_highd_256_16` | `H5_mask25_N64` | attractor - hopping_centered | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | False |
| `sparse_highd_512_16` | `H0_OP_mask25_N32` | hopping_centered - oneshot | 0.0% | 28.1% | -28.12 | [-35.0, -21.25] | [-35.0, -18.734] | 0 | 0 | False |
| `sparse_highd_512_16` | `H0_OP_mask25_N32` | hopping_centered - k3 | 0.0% | 41.2% | -41.25 | [-48.75, -33.75] | [-52.5, -26.875] | 0 | 0 | False |
| `sparse_highd_512_16` | `H0_OP_mask25_N32` | attractor - hopping_centered | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | False |
| `sparse_highd_512_16` | `H1_mask50_N32` | hopping_centered - oneshot | 0.0% | 13.8% | -13.75 | [-19.375, -8.75] | [-18.75, -9.375] | 0 | 0 | False |
| `sparse_highd_512_16` | `H1_mask50_N32` | hopping_centered - k3 | 0.0% | 20.6% | -20.62 | [-27.5, -14.375] | [-28.125, -15.0] | 0 | 0 | False |
| `sparse_highd_512_16` | `H1_mask50_N32` | attractor - hopping_centered | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | False |
| `sparse_highd_512_16` | `H2_mask25_noise25_N32` | hopping_centered - oneshot | 0.0% | 11.2% | -11.25 | [-16.25, -6.25] | [-15.0, -8.125] | 8e-06 | 1.6e-05 | False |
| `sparse_highd_512_16` | `H2_mask25_noise25_N32` | hopping_centered - k3 | 0.0% | 25.6% | -25.62 | [-32.5, -18.75] | [-35.0, -16.25] | 0 | 0 | False |
| `sparse_highd_512_16` | `H2_mask25_noise25_N32` | attractor - hopping_centered | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | False |
| `sparse_highd_512_16` | `H3_mask50_noise25_N32` | hopping_centered - oneshot | 0.0% | 6.2% | -6.25 | [-10.0, -2.5] | [-9.375, -3.75] | 0.00195 | 0.00391 | False |
| `sparse_highd_512_16` | `H3_mask50_noise25_N32` | hopping_centered - k3 | 0.0% | 10.6% | -10.62 | [-15.625, -6.25] | [-16.875, -6.25] | 1.5e-05 | 4.5e-05 | False |
| `sparse_highd_512_16` | `H3_mask50_noise25_N32` | attractor - hopping_centered | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | False |
| `sparse_highd_512_16` | `H4_noise25_N32` | hopping_centered - oneshot | 0.0% | 31.2% | -31.25 | [-38.141, -24.375] | [-41.25, -21.25] | 0 | 0 | False |
| `sparse_highd_512_16` | `H4_noise25_N32` | hopping_centered - k3 | 0.0% | 47.5% | -47.50 | [-55.0, -40.0] | [-61.875, -33.125] | 0 | 0 | False |
| `sparse_highd_512_16` | `H4_noise25_N32` | attractor - hopping_centered | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | False |
| `sparse_highd_512_16` | `H5_mask25_N64` | hopping_centered - oneshot | 0.0% | 2.5% | -2.50 | [-4.375, -0.938] | [-4.375, -0.938] | 0.00781 | 0.0234 | False |
| `sparse_highd_512_16` | `H5_mask25_N64` | hopping_centered - k3 | 0.0% | 1.9% | -1.88 | [-3.438, -0.625] | [-4.375, 0.0] | 0.0312 | 0.0625 | False |
| `sparse_highd_512_16` | `H5_mask25_N64` | attractor - hopping_centered | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | False |

Post-hoc centered-Hopfield controls at H0 (mean over worlds and probes):

| geometry | control | top-1 | full-pattern exact | NLL |
|---|---|---|---|---|
| `current_kwta64` | shuffled_cue | 1.2% | 0.0% | 3.658 |
| `current_kwta64` | wrong_memory | 45.0% | 0.0% | 3.210 |
| `current_kwta64` | no_memory | 3.1% | 0.0% | 3.466 |
| `sparse_highd_256_16` | shuffled_cue | 1.2% | 0.0% | 3.658 |
| `sparse_highd_256_16` | wrong_memory | 45.0% | 0.0% | 3.210 |
| `sparse_highd_256_16` | no_memory | 3.1% | 0.0% | 3.466 |
| `sparse_highd_512_16` | shuffled_cue | 1.2% | 0.0% | 3.658 |
| `sparse_highd_512_16` | wrong_memory | 45.0% | 0.0% | 3.210 |
| `sparse_highd_512_16` | no_memory | 3.1% | 0.0% | 3.466 |

Post-hoc centered-Hopfield capacity (full-pattern exact; ρ ∈ {0, 0.2, 0.4}; mean over 5 worlds):

| ρ | cue | N=8 | N=16 | N=32 | N=64 | N=128 | N=256 |
|---|---|---|---|---|---|---|---|
| 0 | `m0_n0` | 0.150 | 0.025 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0 | `m0_n0.25` | 0.100 | 0.013 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0 | `m0.25_n0` | 0.125 | 0.013 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0 | `m0.25_n0.25` | 0.025 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0 | `m0.5_n0` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0 | `m0.5_n0.25` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0_n0` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0_n0.25` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0.25_n0` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0.25_n0.25` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0.5_n0` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | `m0.5_n0.25` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0_n0` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0_n0.25` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0.25_n0` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0.25_n0.25` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0.5_n0` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | `m0.5_n0.25` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

## Limitations / non-goals

- Synthetic binary patterns; fixed random projections (no training); auto-associative values; top-a decode with known active count; 5 worlds (world-cluster CIs fragile); readouts parameter-free, deterministic, fixed before the run; no tuning on test.
- Attractor operates in the code space of stored keys (E2 geometry); ±1 Hopfield control operates on raw stored patterns and is not parameter/compute matched. The pre-registered naive ±1 Hopfield is degenerate on sparse 32-of-1024 patterns (all-−1 fixed point); the post-hoc centered sparse Hopfield is exploratory and not part of the verdict.
- Local CPU only; no text/dev/frozen-suite files read; no rent, no push, no subagents, no 6L/8k work, no docs/website edits.
- Read-only note: E2's `capacity_curve` grid cells hold the last world's value (E2's run_grid overwrote each cell per world); E2d aggregates the mean over all 5 worlds. E2's pooled operating-point/contrast tables are unaffected; E2 files/results were not modified.

## Cost / timing (CPU)

- total 185.889 s; grid 125.09 s (state build 1.289 s, reads 118.297 s); 2160 geometry-cells, 181440 geometry-probes (+ shared hopping cells); device CPU (no GPU used).

