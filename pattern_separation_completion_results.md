# E2 — Pattern separation / completion testbed results (card `t_dfc29030`)

_created 2026-12-24T07:17:34Z · PRE_REGISTERED_SYNTHETIC_TESTBED (deterministic seeds, CPU, no training; 5 worlds) · seeds: master 20261224, 5 worlds · device cpu · module sha `9291cd35212c` · config sha `5d7955abd8d6`_

Pre-registered in `pattern_separation_completion_protocol.md` + `configs/pattern_separation_completion.json` before any run. No text/dev/frozen-suite files read; no training; codes are fixed random projections.

## Verdict

- **verdict**: `SUPPORTED_CURRENT_CODES_HIGH_OVERLAP_SPARSE_HIGHD_WINS`
- current k-WTA(32/64) code cosine at ρ=0 (distinct contexts): **0.496** (high-overlap threshold 0.30 → high_overlap=True)
- separation contrasts cleared (code cosine at ρ=0.4 reduced ≥ 0.20): **['generic_delta', 'sparse_highd_256_16', 'sparse_highd_512_16']**
- completion contrasts cleared (completion full-pattern exact at operating point): **['generic_delta', 'sparse_highd_256_16', 'sparse_highd_512_16']**
- winner (primary conditions): **`sparse_highd_512_16`** — completion full-pattern exact 41.2%; spec {'kind': 'bio_kwta', 'd': 512, 'k': 16, 'proj': 'gaussian', 'read': 'norm'}
- completion readout (K=3) vs raw: **HELPS** (helps ['sparse_highd_512_16'], hurts [])
- port gate: **`PORT_RECOMMENDED`**

## Conditions / encoders (fixed random, no training)

| config | role | kind | d | k | k/d | proj | read |
|---|---|---|---|---|---|---|---|
| `current_kwta64` | condition | bio_kwta | 64 | 32 | 0.500 | gaussian | norm |
| `sparse_highd_256_16` | condition | bio_kwta | 256 | 16 | 0.062 | gaussian | norm |
| `sparse_highd_512_16` | condition | bio_kwta | 512 | 16 | 0.031 | gaussian | norm |
| `generic_delta` | condition | dense_delta | 64 | dense | None | gaussian | linear |
| `random_projection_dense64` | control | dense_hebb | 64 | dense | None | gaussian | linear |
| `orthogonal_sparse_256_16` | control | bio_kwta | 256 | 16 | 0.062 | semi_orthogonal | norm |
| `random_codes_256_16` | control | random_sparse | 256 | 16 | 0.062 | none | norm |

## Separation index (N=32 stored patterns, pairwise code cosine; mean over 5 worlds)

| config | ρ | input overlap | code cosine | support overlap | pigeonhole bound | margin vs ρ=0 | d′ vs ρ=0 |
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
| `generic_delta` | 0 | 0.032 | **0.033** ± 0.128 | — | — | +0.000 | +0.00 |
| `generic_delta` | 0.1 | 0.119 | **0.124** ± 0.127 | — | — | +0.091 | +0.71 |
| `generic_delta` | 0.2 | 0.207 | **0.196** ± 0.125 | — | — | +0.162 | +1.29 |
| `generic_delta` | 0.4 | 0.417 | **0.402** ± 0.099 | — | — | +0.369 | +3.22 |
| `random_projection_dense64` | 0 | 0.032 | **0.032** ± 0.126 | — | — | +0.000 | +0.00 |
| `random_projection_dense64` | 0.1 | 0.119 | **0.122** ± 0.123 | — | — | +0.090 | +0.72 |
| `random_projection_dense64` | 0.2 | 0.207 | **0.193** ± 0.119 | — | — | +0.161 | +1.31 |
| `random_projection_dense64` | 0.4 | 0.417 | **0.402** ± 0.117 | — | — | +0.370 | +3.04 |
| `orthogonal_sparse_256_16` | 0 | 0.032 | **0.072** ± 0.063 | 0.072 | 0.032 | +0.000 | +0.00 |
| `orthogonal_sparse_256_16` | 0.1 | 0.119 | **0.096** ± 0.072 | 0.095 | 0.032 | +0.024 | +0.35 |
| `orthogonal_sparse_256_16` | 0.2 | 0.207 | **0.133** ± 0.083 | 0.130 | 0.032 | +0.060 | +0.82 |
| `orthogonal_sparse_256_16` | 0.4 | 0.417 | **0.208** ± 0.093 | 0.201 | 0.032 | +0.136 | +1.70 |
| `random_codes_256_16` | 0 | 0.032 | **0.064** ± 0.061 | — | — | +0.000 | +0.00 |
| `random_codes_256_16` | 0.1 | 0.119 | **0.062** ± 0.059 | — | — | -0.003 | -0.04 |
| `random_codes_256_16` | 0.2 | 0.207 | **0.062** ± 0.058 | — | — | -0.002 | -0.03 |
| `random_codes_256_16` | 0.4 | 0.417 | **0.064** ± 0.059 | — | — | -0.001 | -0.01 |

Code cosine per-pair distributions (q05/q50/q95) at ρ=0.4:

| config | q05 | q50 | q95 |
|---|---|---|---|
| `current_kwta64` | 0.551 | 0.657 | 0.749 |
| `sparse_highd_256_16` | 0.067 | 0.219 | 0.396 |
| `sparse_highd_512_16` | 0.054 | 0.175 | 0.322 |
| `generic_delta` | 0.235 | 0.404 | 0.562 |
| `random_projection_dense64` | 0.200 | 0.406 | 0.591 |
| `orthogonal_sparse_256_16` | 0.060 | 0.199 | 0.378 |
| `random_codes_256_16` | 0.000 | 0.062 | 0.188 |

Separation contrasts at ρ=0.4 (pair-level paired bootstrap; reduction = current − contrast):

| contrast | current cos | contrast cos | reduction | item CI | world-cluster CI | cleared |
|---|---|---|---|---|---|---|
| sparse_highd_256_16 vs current_kwta64 | 0.653 | 0.229 | +0.424 | [0.41963, 0.42837] | [0.40622, 0.44191] | **True** |
| sparse_highd_512_16 vs current_kwta64 | 0.653 | 0.169 | +0.485 | [0.48047, 0.48883] | [0.45963, 0.50955] | **True** |
| generic_delta vs current_kwta64 | 0.653 | 0.402 | +0.251 | [0.24661, 0.25581] | [0.20649, 0.2853] | **True** |

At ρ=0 (distinct contexts), reduction = current − contrast:

| contrast | current cos | contrast cos | reduction | item CI | world-cluster CI | cleared |
|---|---|---|---|---|---|---|
| sparse_highd_256_16 vs current_kwta64 | 0.496 | 0.070 | +0.427 | [0.42337, 0.43036] | [0.42348, 0.42995] | **True** |
| sparse_highd_512_16 vs current_kwta64 | 0.496 | 0.039 | +0.458 | [0.45452, 0.46093] | [0.45259, 0.46159] | **True** |
| generic_delta vs current_kwta64 | 0.496 | 0.033 | +0.463 | [0.45762, 0.46874] | [0.45933, 0.46687] | **True** |

## Operating point: ρ=0.4, cue mask=0.25, N=32 (n=5×32 paired probes)

| config | readout | top-1 | full-pattern exact | Wilson 95% | NLL |
|---|---|---|---|---|---|
| `current_kwta64` | raw | 53.8% | **0.0%** | [0.000, 0.023] | 3.367 |
| `current_kwta64` | completion_iter3 | 4.4% | **0.0%** | [0.000, 0.023] | 3.467 |
| `sparse_highd_256_16` | raw | 97.5% | **10.0%** | [0.062, 0.156] | 2.888 |
| `sparse_highd_256_16` | completion_iter3 | 25.6% | **11.2%** | [0.072, 0.171] | 3.247 |
| `sparse_highd_512_16` | raw | 98.8% | **28.1%** | [0.217, 0.355] | 2.676 |
| `sparse_highd_512_16` | completion_iter3 | 53.1% | **41.2%** | [0.339, 0.490] | 2.856 |
| `generic_delta` | raw | 73.8% | **20.6%** | [0.151, 0.276] | 1.190 |
| `generic_delta` | completion_iter3 | 38.1% | **18.1%** | [0.129, 0.248] | 3.665 |
| `random_projection_dense64` | raw | 99.4% | **3.8%** | [0.017, 0.079] | 3.024 |
| `random_projection_dense64` | completion_iter3 | 10.6% | **1.2%** | [0.003, 0.044] | 3.405 |
| `orthogonal_sparse_256_16` | raw | 98.8% | **13.8%** | [0.093, 0.199] | 2.817 |
| `orthogonal_sparse_256_16` | completion_iter3 | 36.9% | **21.2%** | [0.156, 0.282] | 3.139 |
| `random_codes_256_16` | raw | 5.0% | **0.0%** | [0.000, 0.023] | 3.477 |
| `random_codes_256_16` | completion_iter3 | n/a | n/a (not defined for random codebook) | — | — |

### Primary completion contrasts vs `current_kwta64` (completion_iter3 full-pattern exact; Holm m=3)

| contrast | n | contrast | current | diff pp | task CI pp | world-cluster CI pp | McNemar p | Holm p | cleared |
|---|---|---|---|---|---|---|---|---|---|
| sparse_highd_256_16 - current_kwta64 | 160 | 18/160 (11.2%) | 0/160 (0.0%) | +11.25 | [6.875, 16.25] | [6.25, 16.875] | 8e-06 | 8e-06 | **True** |
| sparse_highd_512_16 - current_kwta64 | 160 | 66/160 (41.2%) | 0/160 (0.0%) | +41.25 | [33.75, 48.75] | [26.875, 52.5] | 0 | 0 | **True** |
| generic_delta - current_kwta64 | 160 | 29/160 (18.1%) | 0/160 (0.0%) | +18.12 | [12.5, 24.375] | [14.375, 23.75] | 0 | 0 | **True** |

### Secondary contrasts at the operating point

| endpoint | contrast | contrast acc | current acc | diff pp | task CI pp | world-cluster CI pp | McNemar p | Holm p | cleared |
|---|---|---|---|---|---|---|---|---|---|
| completion_iter3 top-1 | sparse_highd_256_16 - current_kwta64 | 25.6% | 4.4% | +21.25 | [14.375, 28.75] | [16.25, 26.25] | 0 | 0 | True |
| completion_iter3 top-1 | sparse_highd_512_16 - current_kwta64 | 53.1% | 4.4% | +48.75 | [40.625, 56.875] | [28.75, 63.75] | 0 | 0 | True |
| completion_iter3 top-1 | generic_delta - current_kwta64 | 38.1% | 4.4% | +33.75 | [26.234, 41.875] | [27.5, 40.625] | 0 | 0 | True |
| raw full-pattern exact | sparse_highd_256_16 - current_kwta64 | 10.0% | 0.0% | +10.00 | [5.625, 15.0] | [5.0, 16.25] | 3.1e-05 | 3.1e-05 | True |
| raw full-pattern exact | sparse_highd_512_16 - current_kwta64 | 28.1% | 0.0% | +28.12 | [21.25, 35.0] | [18.734, 35.0] | 0 | 0 | True |
| raw full-pattern exact | generic_delta - current_kwta64 | 20.6% | 0.0% | +20.62 | [14.375, 26.875] | [16.875, 24.375] | 0 | 0 | True |
| raw top-1 | sparse_highd_256_16 - current_kwta64 | 97.5% | 53.8% | +43.75 | [35.625, 51.875] | [30.625, 55.625] | 0 | 0 | True |
| raw top-1 | sparse_highd_512_16 - current_kwta64 | 98.8% | 53.8% | +45.00 | [37.5, 53.125] | [30.0, 57.5] | 0 | 0 | True |
| raw top-1 | generic_delta - current_kwta64 | 73.8% | 53.8% | +20.00 | [9.375, 30.625] | [10.625, 30.0] | 0.000313 | 0.000313 | True |

NLL contrasts (paired mean difference, negative = contrast better):

| endpoint | contrast | diff | item CI | world-cluster CI |
|---|---|---|---|---|
| completion_iter3 NLL | sparse_highd_256_16 - current_kwta64 | -0.220 | [-0.27818, -0.16664] | [-0.27881, -0.15221] |
| completion_iter3 NLL | sparse_highd_512_16 - current_kwta64 | -0.611 | [-0.70116, -0.51902] | [-0.78945, -0.38641] |
| completion_iter3 NLL | generic_delta - current_kwta64 | +0.198 | [-0.19403, 0.58929] | [-0.28882, 0.63752] |
| raw NLL | sparse_highd_256_16 - current_kwta64 | -0.479 | [-0.51094, -0.44667] | [-0.52347, -0.43886] |
| raw NLL | sparse_highd_512_16 - current_kwta64 | -0.691 | [-0.73585, -0.65037] | [-0.7527, -0.61814] |
| raw NLL | generic_delta - current_kwta64 | -2.177 | [-2.27769, -2.0712] | [-2.30444, -2.04907] |

### Readout gain: completion_iter3 vs raw (full-pattern exact, within condition; Holm m=4)

| condition | raw | completion | diff pp | task CI pp | world-cluster CI pp | McNemar p | Holm p | verdict |
|---|---|---|---|---|---|---|---|---|
| `current_kwta64` | 0.0% | 0.0% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | neutral |
| `sparse_highd_256_16` | 10.0% | 11.2% | +1.25 | [0.0, 3.125] | [0.0, 3.75] | 0.5 | 1 | neutral |
| `sparse_highd_512_16` | 28.1% | 41.2% | +13.12 | [7.5, 19.375] | [8.125, 18.125] | 4.9e-05 | 0.000196 | HELPS |
| `generic_delta` | 20.6% | 18.1% | -2.50 | [-6.891, 1.875] | [-4.375, -0.625] | 0.424 | 1 | neutral |

## Controls at the operating point (raw linear read)

| config | condition | top-1 | full-pattern exact | NLL |
|---|---|---|---|---|
| `current_kwta64` | main (completion table above) | — | — | — |
| `current_kwta64` | shuffled_cue | 3.8% | 0.0% | 3.467 |
| `current_kwta64` | wrong_memory | 3.1% | 0.0% | 3.503 |
| `current_kwta64` | no_memory | 3.1% | 0.0% | 3.466 |
| `sparse_highd_256_16` | main (completion table above) | — | — | — |
| `sparse_highd_256_16` | shuffled_cue | 1.9% | 0.0% | 3.488 |
| `sparse_highd_256_16` | wrong_memory | 3.8% | 0.0% | 3.504 |
| `sparse_highd_256_16` | no_memory | 3.1% | 0.0% | 3.466 |
| `sparse_highd_512_16` | main (completion table above) | — | — | — |
| `sparse_highd_512_16` | shuffled_cue | 3.8% | 0.0% | 3.564 |
| `sparse_highd_512_16` | wrong_memory | 3.8% | 0.0% | 3.502 |
| `sparse_highd_512_16` | no_memory | 3.1% | 0.0% | 3.466 |
| `generic_delta` | main (completion table above) | — | — | — |
| `generic_delta` | shuffled_cue | 1.2% | 0.0% | 4.260 |
| `generic_delta` | wrong_memory | 2.5% | 0.0% | 3.489 |
| `generic_delta` | no_memory | 3.1% | 0.0% | 3.466 |
| `random_projection_dense64` | main (completion table above) | — | — | — |
| `random_projection_dense64` | shuffled_cue | 3.8% | 0.0% | 3.677 |
| `random_projection_dense64` | wrong_memory | 1.9% | 0.0% | 3.471 |
| `random_projection_dense64` | no_memory | 3.1% | 0.0% | 3.466 |
| `orthogonal_sparse_256_16` | main (completion table above) | — | — | — |
| `orthogonal_sparse_256_16` | shuffled_cue | 3.8% | 0.0% | 3.489 |
| `orthogonal_sparse_256_16` | wrong_memory | 4.4% | 0.0% | 3.505 |
| `orthogonal_sparse_256_16` | no_memory | 3.1% | 0.0% | 3.466 |
| `random_codes_256_16` | main (completion table above) | — | — | — |
| `random_codes_256_16` | shuffled_cue | 1.9% | 0.0% | 3.512 |
| `random_codes_256_16` | wrong_memory | 3.8% | 0.0% | 3.506 |
| `random_codes_256_16` | no_memory | 3.1% | 0.0% | 3.466 |

## Capacity curve (full grid; mean full-pattern exact over worlds)

### `current_kwta64`

| ρ | mask | readout | N=8 | N=16 | N=32 | N=64 | N=128 | N=256 |
|---|---|---|---|---|---|---|---|---|
| 0 | 0 | raw | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0 | 0 | completion_iter3 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0 | 0.25 | raw | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0 | 0.25 | completion_iter3 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0 | 0.5 | raw | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0 | 0.5 | completion_iter3 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.1 | 0 | raw | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.1 | 0 | completion_iter3 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.1 | 0.25 | raw | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.1 | 0.25 | completion_iter3 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.1 | 0.5 | raw | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.1 | 0.5 | completion_iter3 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | 0 | raw | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | 0 | completion_iter3 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | 0.25 | raw | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | 0.25 | completion_iter3 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | 0.5 | raw | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | 0.5 | completion_iter3 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | 0 | raw | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | 0 | completion_iter3 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | 0.25 | raw | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | 0.25 | completion_iter3 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | 0.5 | raw | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.4 | 0.5 | completion_iter3 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

### `sparse_highd_256_16`

| ρ | mask | readout | N=8 | N=16 | N=32 | N=64 | N=128 | N=256 |
|---|---|---|---|---|---|---|---|---|
| 0 | 0 | raw | 1.000 | 1.000 | 1.000 | 0.984 | 0.383 | 0.000 |
| 0 | 0 | completion_iter3 | 1.000 | 1.000 | 1.000 | 0.984 | 0.383 | 0.000 |
| 0 | 0.25 | raw | 1.000 | 0.938 | 0.719 | 0.266 | 0.000 | 0.000 |
| 0 | 0.25 | completion_iter3 | 1.000 | 1.000 | 0.969 | 0.484 | 0.008 | 0.000 |
| 0 | 0.5 | raw | 0.875 | 0.688 | 0.156 | 0.016 | 0.000 | 0.000 |
| 0 | 0.5 | completion_iter3 | 1.000 | 1.000 | 0.719 | 0.109 | 0.000 | 0.000 |
| 0.1 | 0 | raw | 1.000 | 1.000 | 1.000 | 0.969 | 0.156 | 0.000 |
| 0.1 | 0 | completion_iter3 | 1.000 | 1.000 | 1.000 | 0.969 | 0.156 | 0.000 |
| 0.1 | 0.25 | raw | 0.875 | 0.812 | 0.594 | 0.219 | 0.000 | 0.000 |
| 0.1 | 0.25 | completion_iter3 | 1.000 | 1.000 | 0.906 | 0.406 | 0.008 | 0.000 |
| 0.1 | 0.5 | raw | 1.000 | 0.562 | 0.344 | 0.078 | 0.000 | 0.000 |
| 0.1 | 0.5 | completion_iter3 | 1.000 | 1.000 | 0.625 | 0.156 | 0.000 | 0.000 |
| 0.2 | 0 | raw | 1.000 | 1.000 | 0.938 | 0.172 | 0.016 | 0.000 |
| 0.2 | 0 | completion_iter3 | 1.000 | 1.000 | 0.938 | 0.172 | 0.016 | 0.000 |
| 0.2 | 0.25 | raw | 1.000 | 0.875 | 0.344 | 0.031 | 0.000 | 0.000 |
| 0.2 | 0.25 | completion_iter3 | 1.000 | 1.000 | 0.531 | 0.031 | 0.000 | 0.000 |
| 0.2 | 0.5 | raw | 0.625 | 0.188 | 0.156 | 0.000 | 0.000 | 0.000 |
| 0.2 | 0.5 | completion_iter3 | 0.875 | 0.625 | 0.344 | 0.000 | 0.000 | 0.000 |
| 0.4 | 0 | raw | 1.000 | 1.000 | 0.875 | 0.016 | 0.000 | 0.000 |
| 0.4 | 0 | completion_iter3 | 1.000 | 1.000 | 0.875 | 0.016 | 0.000 | 0.000 |
| 0.4 | 0.25 | raw | 0.750 | 0.562 | 0.219 | 0.000 | 0.000 | 0.000 |
| 0.4 | 0.25 | completion_iter3 | 0.875 | 0.688 | 0.219 | 0.000 | 0.000 | 0.000 |
| 0.4 | 0.5 | raw | 0.375 | 0.125 | 0.062 | 0.000 | 0.000 | 0.000 |
| 0.4 | 0.5 | completion_iter3 | 0.625 | 0.500 | 0.062 | 0.000 | 0.000 | 0.000 |

### `sparse_highd_512_16`

| ρ | mask | readout | N=8 | N=16 | N=32 | N=64 | N=128 | N=256 |
|---|---|---|---|---|---|---|---|---|
| 0 | 0 | raw | 1.000 | 1.000 | 1.000 | 1.000 | 0.992 | 0.633 |
| 0 | 0 | completion_iter3 | 1.000 | 1.000 | 1.000 | 1.000 | 0.992 | 0.637 |
| 0 | 0.25 | raw | 1.000 | 1.000 | 0.969 | 0.828 | 0.242 | 0.000 |
| 0 | 0.25 | completion_iter3 | 1.000 | 1.000 | 1.000 | 1.000 | 0.688 | 0.035 |
| 0 | 0.5 | raw | 1.000 | 0.812 | 0.406 | 0.109 | 0.023 | 0.000 |
| 0 | 0.5 | completion_iter3 | 1.000 | 1.000 | 0.875 | 0.656 | 0.219 | 0.004 |
| 0.1 | 0 | raw | 1.000 | 1.000 | 1.000 | 1.000 | 0.836 | 0.137 |
| 0.1 | 0 | completion_iter3 | 1.000 | 1.000 | 1.000 | 1.000 | 0.844 | 0.137 |
| 0.1 | 0.25 | raw | 1.000 | 1.000 | 0.906 | 0.562 | 0.094 | 0.000 |
| 0.1 | 0.25 | completion_iter3 | 1.000 | 1.000 | 1.000 | 0.875 | 0.211 | 0.004 |
| 0.1 | 0.5 | raw | 1.000 | 0.812 | 0.438 | 0.156 | 0.008 | 0.000 |
| 0.1 | 0.5 | completion_iter3 | 1.000 | 1.000 | 0.969 | 0.547 | 0.023 | 0.000 |
| 0.2 | 0 | raw | 1.000 | 1.000 | 1.000 | 0.984 | 0.305 | 0.012 |
| 0.2 | 0 | completion_iter3 | 1.000 | 1.000 | 1.000 | 0.984 | 0.305 | 0.012 |
| 0.2 | 0.25 | raw | 1.000 | 1.000 | 0.781 | 0.203 | 0.008 | 0.000 |
| 0.2 | 0.25 | completion_iter3 | 1.000 | 1.000 | 0.938 | 0.391 | 0.000 | 0.000 |
| 0.2 | 0.5 | raw | 1.000 | 0.625 | 0.344 | 0.047 | 0.016 | 0.000 |
| 0.2 | 0.5 | completion_iter3 | 1.000 | 0.875 | 0.656 | 0.141 | 0.008 | 0.000 |
| 0.4 | 0 | raw | 1.000 | 1.000 | 0.969 | 0.125 | 0.016 | 0.000 |
| 0.4 | 0 | completion_iter3 | 1.000 | 1.000 | 0.969 | 0.125 | 0.016 | 0.000 |
| 0.4 | 0.25 | raw | 0.875 | 0.625 | 0.281 | 0.000 | 0.000 | 0.000 |
| 0.4 | 0.25 | completion_iter3 | 1.000 | 0.875 | 0.344 | 0.000 | 0.000 | 0.000 |
| 0.4 | 0.5 | raw | 0.375 | 0.312 | 0.125 | 0.016 | 0.000 | 0.000 |
| 0.4 | 0.5 | completion_iter3 | 0.875 | 0.625 | 0.219 | 0.016 | 0.000 | 0.000 |

### `generic_delta`

| ρ | mask | readout | N=8 | N=16 | N=32 | N=64 | N=128 | N=256 |
|---|---|---|---|---|---|---|---|---|
| 0 | 0 | raw | 1.000 | 1.000 | 0.656 | 0.391 | 0.180 | 0.090 |
| 0 | 0 | completion_iter3 | 1.000 | 1.000 | 0.656 | 0.391 | 0.180 | 0.090 |
| 0 | 0.25 | raw | 1.000 | 1.000 | 0.469 | 0.250 | 0.117 | 0.051 |
| 0 | 0.25 | completion_iter3 | 1.000 | 1.000 | 0.594 | 0.312 | 0.148 | 0.062 |
| 0 | 0.5 | raw | 0.875 | 0.625 | 0.375 | 0.109 | 0.039 | 0.012 |
| 0 | 0.5 | completion_iter3 | 1.000 | 0.938 | 0.531 | 0.281 | 0.125 | 0.066 |
| 0.1 | 0 | raw | 1.000 | 0.875 | 0.562 | 0.266 | 0.141 | 0.059 |
| 0.1 | 0 | completion_iter3 | 1.000 | 0.875 | 0.562 | 0.266 | 0.141 | 0.059 |
| 0.1 | 0.25 | raw | 0.875 | 0.812 | 0.406 | 0.141 | 0.070 | 0.043 |
| 0.1 | 0.25 | completion_iter3 | 0.875 | 0.812 | 0.469 | 0.188 | 0.094 | 0.047 |
| 0.1 | 0.5 | raw | 0.750 | 0.500 | 0.156 | 0.031 | 0.008 | 0.008 |
| 0.1 | 0.5 | completion_iter3 | 1.000 | 0.750 | 0.406 | 0.188 | 0.086 | 0.039 |
| 0.2 | 0 | raw | 1.000 | 0.875 | 0.594 | 0.328 | 0.117 | 0.066 |
| 0.2 | 0 | completion_iter3 | 1.000 | 0.875 | 0.594 | 0.328 | 0.117 | 0.066 |
| 0.2 | 0.25 | raw | 1.000 | 0.875 | 0.594 | 0.250 | 0.078 | 0.051 |
| 0.2 | 0.25 | completion_iter3 | 1.000 | 0.875 | 0.562 | 0.312 | 0.094 | 0.059 |
| 0.2 | 0.5 | raw | 1.000 | 0.625 | 0.219 | 0.062 | 0.016 | 0.012 |
| 0.2 | 0.5 | completion_iter3 | 1.000 | 0.750 | 0.469 | 0.234 | 0.078 | 0.035 |
| 0.4 | 0 | raw | 0.625 | 0.438 | 0.250 | 0.094 | 0.102 | 0.059 |
| 0.4 | 0 | completion_iter3 | 0.625 | 0.438 | 0.250 | 0.094 | 0.102 | 0.059 |
| 0.4 | 0.25 | raw | 0.750 | 0.438 | 0.156 | 0.031 | 0.062 | 0.023 |
| 0.4 | 0.25 | completion_iter3 | 0.625 | 0.375 | 0.125 | 0.062 | 0.062 | 0.023 |
| 0.4 | 0.5 | raw | 0.500 | 0.188 | 0.125 | 0.047 | 0.039 | 0.004 |
| 0.4 | 0.5 | completion_iter3 | 0.625 | 0.250 | 0.156 | 0.062 | 0.039 | 0.016 |

### `random_projection_dense64`

| ρ | mask | readout | N=8 | N=16 | N=32 | N=64 | N=128 | N=256 |
|---|---|---|---|---|---|---|---|---|
| 0 | 0 | raw | 1.000 | 1.000 | 0.656 | 0.281 | 0.000 | 0.000 |
| 0 | 0 | completion_iter3 | 1.000 | 1.000 | 0.656 | 0.281 | 0.000 | 0.000 |
| 0 | 0.25 | raw | 1.000 | 0.938 | 0.562 | 0.047 | 0.000 | 0.000 |
| 0 | 0.25 | completion_iter3 | 1.000 | 0.938 | 0.500 | 0.172 | 0.000 | 0.000 |
| 0 | 0.5 | raw | 1.000 | 0.750 | 0.281 | 0.031 | 0.000 | 0.000 |
| 0 | 0.5 | completion_iter3 | 1.000 | 0.938 | 0.562 | 0.078 | 0.000 | 0.000 |
| 0.1 | 0 | raw | 1.000 | 1.000 | 0.469 | 0.094 | 0.000 | 0.000 |
| 0.1 | 0 | completion_iter3 | 1.000 | 1.000 | 0.469 | 0.094 | 0.000 | 0.000 |
| 0.1 | 0.25 | raw | 0.750 | 0.812 | 0.312 | 0.031 | 0.016 | 0.000 |
| 0.1 | 0.25 | completion_iter3 | 0.875 | 0.812 | 0.312 | 0.016 | 0.000 | 0.000 |
| 0.1 | 0.5 | raw | 1.000 | 0.688 | 0.125 | 0.000 | 0.000 | 0.000 |
| 0.1 | 0.5 | completion_iter3 | 1.000 | 0.812 | 0.250 | 0.016 | 0.000 | 0.000 |
| 0.2 | 0 | raw | 1.000 | 0.938 | 0.781 | 0.000 | 0.000 | 0.000 |
| 0.2 | 0 | completion_iter3 | 1.000 | 0.938 | 0.781 | 0.000 | 0.000 | 0.000 |
| 0.2 | 0.25 | raw | 1.000 | 0.938 | 0.500 | 0.016 | 0.000 | 0.000 |
| 0.2 | 0.25 | completion_iter3 | 1.000 | 0.938 | 0.594 | 0.000 | 0.000 | 0.000 |
| 0.2 | 0.5 | raw | 0.750 | 0.625 | 0.219 | 0.000 | 0.000 | 0.000 |
| 0.2 | 0.5 | completion_iter3 | 1.000 | 0.938 | 0.531 | 0.000 | 0.000 | 0.000 |
| 0.4 | 0 | raw | 1.000 | 0.500 | 0.062 | 0.000 | 0.000 | 0.000 |
| 0.4 | 0 | completion_iter3 | 1.000 | 0.500 | 0.062 | 0.000 | 0.000 | 0.000 |
| 0.4 | 0.25 | raw | 1.000 | 0.438 | 0.062 | 0.000 | 0.000 | 0.000 |
| 0.4 | 0.25 | completion_iter3 | 1.000 | 0.438 | 0.062 | 0.000 | 0.000 | 0.000 |
| 0.4 | 0.5 | raw | 0.750 | 0.250 | 0.031 | 0.000 | 0.000 | 0.000 |
| 0.4 | 0.5 | completion_iter3 | 1.000 | 0.312 | 0.000 | 0.000 | 0.000 | 0.000 |

### `orthogonal_sparse_256_16`

| ρ | mask | readout | N=8 | N=16 | N=32 | N=64 | N=128 | N=256 |
|---|---|---|---|---|---|---|---|---|
| 0 | 0 | raw | 1.000 | 1.000 | 1.000 | 0.938 | 0.312 | 0.000 |
| 0 | 0 | completion_iter3 | 1.000 | 1.000 | 1.000 | 0.938 | 0.320 | 0.000 |
| 0 | 0.25 | raw | 1.000 | 0.938 | 0.719 | 0.172 | 0.000 | 0.000 |
| 0 | 0.25 | completion_iter3 | 1.000 | 1.000 | 0.906 | 0.391 | 0.008 | 0.000 |
| 0 | 0.5 | raw | 0.875 | 0.688 | 0.312 | 0.000 | 0.000 | 0.000 |
| 0 | 0.5 | completion_iter3 | 1.000 | 1.000 | 0.688 | 0.078 | 0.000 | 0.000 |
| 0.1 | 0 | raw | 1.000 | 1.000 | 1.000 | 0.781 | 0.148 | 0.000 |
| 0.1 | 0 | completion_iter3 | 1.000 | 1.000 | 1.000 | 0.781 | 0.148 | 0.000 |
| 0.1 | 0.25 | raw | 0.875 | 0.812 | 0.594 | 0.078 | 0.000 | 0.000 |
| 0.1 | 0.25 | completion_iter3 | 1.000 | 1.000 | 0.875 | 0.234 | 0.000 | 0.000 |
| 0.1 | 0.5 | raw | 0.875 | 0.750 | 0.312 | 0.000 | 0.000 | 0.000 |
| 0.1 | 0.5 | completion_iter3 | 1.000 | 1.000 | 0.656 | 0.047 | 0.000 | 0.000 |
| 0.2 | 0 | raw | 1.000 | 1.000 | 1.000 | 0.156 | 0.016 | 0.000 |
| 0.2 | 0 | completion_iter3 | 1.000 | 1.000 | 1.000 | 0.156 | 0.016 | 0.000 |
| 0.2 | 0.25 | raw | 1.000 | 0.938 | 0.375 | 0.000 | 0.000 | 0.000 |
| 0.2 | 0.25 | completion_iter3 | 1.000 | 1.000 | 0.625 | 0.000 | 0.000 | 0.000 |
| 0.2 | 0.5 | raw | 0.875 | 0.500 | 0.250 | 0.000 | 0.000 | 0.000 |
| 0.2 | 0.5 | completion_iter3 | 1.000 | 0.812 | 0.406 | 0.000 | 0.000 | 0.000 |
| 0.4 | 0 | raw | 1.000 | 1.000 | 0.750 | 0.047 | 0.000 | 0.000 |
| 0.4 | 0 | completion_iter3 | 1.000 | 1.000 | 0.750 | 0.047 | 0.000 | 0.000 |
| 0.4 | 0.25 | raw | 1.000 | 0.625 | 0.250 | 0.000 | 0.000 | 0.000 |
| 0.4 | 0.25 | completion_iter3 | 1.000 | 0.875 | 0.344 | 0.000 | 0.000 | 0.000 |
| 0.4 | 0.5 | raw | 0.250 | 0.312 | 0.062 | 0.000 | 0.000 | 0.000 |
| 0.4 | 0.5 | completion_iter3 | 0.875 | 0.562 | 0.125 | 0.000 | 0.000 | 0.000 |

### `random_codes_256_16`

| ρ | mask | readout | N=8 | N=16 | N=32 | N=64 | N=128 | N=256 |
|---|---|---|---|---|---|---|---|---|
| 0 | 0 | raw | — | — | — | — | — | — |
| 0 | 0 | completion_iter3 | — | — | — | — | — | — |
| 0 | 0.25 | raw | — | — | — | — | — | — |
| 0 | 0.25 | completion_iter3 | — | — | — | — | — | — |
| 0 | 0.5 | raw | — | — | — | — | — | — |
| 0 | 0.5 | completion_iter3 | — | — | — | — | — | — |
| 0.1 | 0 | raw | — | — | — | — | — | — |
| 0.1 | 0 | completion_iter3 | — | — | — | — | — | — |
| 0.1 | 0.25 | raw | — | — | — | — | — | — |
| 0.1 | 0.25 | completion_iter3 | — | — | — | — | — | — |
| 0.1 | 0.5 | raw | — | — | — | — | — | — |
| 0.1 | 0.5 | completion_iter3 | — | — | — | — | — | — |
| 0.2 | 0 | raw | — | — | — | — | — | — |
| 0.2 | 0 | completion_iter3 | — | — | — | — | — | — |
| 0.2 | 0.25 | raw | — | — | — | — | — | — |
| 0.2 | 0.25 | completion_iter3 | — | — | — | — | — | — |
| 0.2 | 0.5 | raw | — | — | — | — | — | — |
| 0.2 | 0.5 | completion_iter3 | — | — | — | — | — | — |
| 0.4 | 0 | raw | — | — | — | — | — | — |
| 0.4 | 0 | completion_iter3 | — | — | — | — | — | — |
| 0.4 | 0.25 | raw | — | — | 0.000 | — | — | — |
| 0.4 | 0.25 | completion_iter3 | — | — | — | — | — | — |
| 0.4 | 0.5 | raw | — | — | — | — | — | — |
| 0.4 | 0.5 | completion_iter3 | — | — | — | — | — | — |

## Dual-trace diagnostic (parent λ_f=0.9, λ_s=0.99 weighting, ρ=0.4, mask=0, N=32)

| config | read | mean full | Q1 oldest | Q2 | Q3 | Q4 newest |
|---|---|---|---|---|---|---|
| `current_kwta64` | static | **0.000** | 0.000 | 0.000 | 0.000 | 0.000 |
| `current_kwta64` | dual-trace | **0.006** | 0.000 | 0.000 | 0.000 | 0.025 |
| `sparse_highd_256_16` | static | **0.463** | 0.375 | 0.450 | 0.550 | 0.475 |
| `sparse_highd_256_16` | dual-trace | **0.244** | 0.000 | 0.000 | 0.125 | 0.850 |

## Geometry-only diagnostic (random k=16-of-256 codebook, cue = masked code copy)

| ρ | mask | top-1 at N=32 |
|---|---|---|
| 0 | 0 | 100.0% |
| 0 | 0.25 | 100.0% |
| 0 | 0.5 | 100.0% |
| 0.4 | 0 | 100.0% |
| 0.4 | 0.25 | 100.0% |
| 0.4 | 0.5 | 100.0% |

Full-pattern exact is not defined for a random codebook (the stored value is the raw 32-of-1024 pattern, which a random code does not encode); top-1 is the geometry-only reference for k=16-of-256 codes with a masked-code cue.

## Cost / timing (CPU)

- total 358.296 s; grid 308.536 s (state build 13.273 s, reads 277.737 s); 2165 cells, 181600 probes; device CPU (no GPU used).

