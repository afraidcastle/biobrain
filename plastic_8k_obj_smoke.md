# 6L/8k objective repair — local short smoke (card `t_14581379`)

_created 2026-12-25T10:06:03Z · **SMOKE_ONLY_NOT_EVIDENCE** · device `cuda` (NVIDIA GeForce RTX 3050 Laptop GPU) · 60 steps × 4096 tokens = 245,760 tokens/arm · constant lr 5e-4 (parent smoke convention)_

Short local smoke only — **not a result**: verifies the full-size p0 code path, finiteness, loss decrease, step time and peak VRAM for the four pre-registered objective arms. The pre-registered 280M-token arms run on a rented RTX 4090 via `rental_obj_run.sh`.

| arm | objective | loss start | loss end | first3 mean | last5 mean | decreased | step s (median) | tok/s | peak VRAM MB |
|---|---|---|---|---|---|---|---|---|---|
| obj-ntp-only | λ_ep=0.0 · mix ntp16 | 9.0429 | 6.5253 | 8.6560 | 6.5743 | True | 0.057 | 65140 | 971.1 |
| obj-ep-0.0 | λ_ep=0.0 · mix parent_50_50 | 9.0454 | 6.5756 | 8.6467 | 6.6398 | True | 0.055 | 73849 | 646.4 |
| obj-ep-0.01 | λ_ep=0.01 · mix parent_50_50 | 9.1313 | 6.6113 | 8.7216 | 6.6894 | True | 0.060 | 65343 | 643.5 |
| obj-ep-0.1 | λ_ep=0.1 · mix parent_50_50 | 9.9040 | 7.1001 | 9.4217 | 7.3698 | True | 0.063 | 63168 | 645.2 |

Objective mechanics (parent equivalence at λ=1, λ linearity, zero episode gradient at λ=0, episode gradient flow at λ=0.1, obj-ntp-only 16-window equivalence) are asserted by the CPU `sanity` command and `tests/test_plastic_8k_obj.py`.
