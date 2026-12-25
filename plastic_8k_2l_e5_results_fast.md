# E5 cross-episode systems consolidation + sleep replay/homeostasis + schema — budget `fast` (card t_16687479)

_created 2026-12-25T11:33:31Z - single seed 20261224 - 2L/8k skeleton - local only (fast); exploratory mid via rental bundle_

**Evidence class:** FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE — 300 steps x 4,096 = 1,228,800 tokens (0.17 tok/param, far below any capability budget); plumbing/learnability smoke only, NOT semantic evidence about cross-episode consolidation, replay or schema.

## Verdict

- budget verdict: **fast**
- reading: **LEARNABLE_RUN_MID**
- learnability gate: **PASSED** (new arms: e5-cross-consistent, e5-replay-uniform, e5-replay-off, e5-cross-inconsistent)
- retention guard [e5-cross-consistent]: **True** (true=1.0, fast_only=1.0, slow_only_prior=0.878906, viol controls {'true': 0.960938, 'mask_key': 0.125, 'no_write': 0.125, 'shuffled_memory': 0.003662, 'random_write': 0.126465, 'wrong_value': 0.00708, 'slow_only_prior': 0.131348})
- retention guard [e5-replay-uniform]: **True** (true=1.0, fast_only=1.0, slow_only_prior=0.896729, viol controls {'true': 0.956055, 'mask_key': 0.125, 'no_write': 0.128662, 'shuffled_memory': 0.006348, 'random_write': 0.123535, 'wrong_value': 0.006592, 'slow_only_prior': 0.132324})
- retention guard [e5-replay-off]: **True** (true=1.0, fast_only=1.0, slow_only_prior=0.875, viol controls {'true': 0.952393, 'mask_key': 0.129883, 'no_write': 0.127686, 'shuffled_memory': 0.006836, 'random_write': 0.124756, 'wrong_value': 0.008057, 'slow_only_prior': 0.130859})
- retention guard [e5-cross-inconsistent]: **True** (true=1.0, fast_only=1.0, slow_only_prior=0.125, viol controls {'true': 0.982666, 'mask_key': 0.125, 'no_write': 0.126465, 'shuffled_memory': 0.002197, 'random_write': 0.126953, 'wrong_value': 0.001465, 'slow_only_prior': 0.132324})

## Arms and mechanism (0 new parameters; persistent rank-16 slow store)

| arm | role | policy | stream | sleep replay | sleep downscale | params | FLOPs/tok |
|---|---|---|---|---|---|---|---|
| e5-cross-consistent | PRIMARY | consistency | consistent | True | True | 7066922 | 13796226 |
| e5-replay-uniform | uniform replay control | uniform | consistent | True | True | 7066922 | 13796086 |
| e5-replay-off | sleep ablation (off) | off | consistent | False | False | 7066922 | 13796086 |
| e5-cross-inconsistent | schema control | consistency | inconsistent | True | True | 7066922 | 13796226 |

- persistent slow store: `S <- EP_DECAY * S + eta_capture * tau_now` per episode (EP_DECAY=0.882497), sequential stream order; never reset per episode; sleep every 8 episodes: `S <- 0.9 * S` then R=16 replay entries by deterministic Gumbel-top-k weighted sampling (REPLAY_ETA=0.0625).
- schema: consistent = fixed bijection key->value `SCHEMA_PERM`; inconsistent = fresh uniform random bijection per episode (matched keys/query order/cue noise); 8 pairs, 8 values, chance 12.5%.

## Condition table — schema_probe (consistent dev, 512 episodes, 4,096 rows; chance 12.5%)

| arm | true | wrong_value | noisy_key | mask_key | shuffled_memory | random_write | no_write | slow_only | slow_only_prior | fast_only | gateoff | capture_off |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e5-cross-consistent | 100.00% | 0.00% | 0.00% | 12.50% | 2.12% | 15.75% | 12.50% | 99.95% | 87.89% | 100.00% | 12.50% | 100.00% |
| e5-replay-uniform | 100.00% | 0.00% | 0.00% | 12.50% | 2.59% | 15.97% | 14.75% | 99.98% | 89.67% | 100.00% | 14.75% | 100.00% |
| e5-replay-off | 100.00% | 0.00% | 0.00% | 12.26% | 2.54% | 15.50% | 14.53% | 97.92% | 87.50% | 100.00% | 14.53% | 100.00% |
| e5-cross-inconsistent | 100.00% | 0.00% | 0.00% | 12.50% | 0.00% | 12.30% | 7.64% | 96.14% | 12.50% | 100.00% | 7.64% | 100.00% |

## Condition table — violation_probe (inconsistent dev, 512 episodes, 4,096 rows; chance 12.5%)

| arm | true | wrong_value | noisy_key | mask_key | shuffled_memory | random_write | no_write | slow_only | slow_only_prior | fast_only | gateoff | capture_off |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e5-cross-consistent | 96.09% | 0.71% | 0.61% | 12.50% | 0.37% | 12.65% | 12.50% | 28.71% | 13.13% | 100.00% | 12.50% | 100.00% |
| e5-replay-uniform | 95.61% | 0.66% | 0.59% | 12.50% | 0.63% | 12.35% | 12.87% | 28.17% | 13.23% | 100.00% | 12.87% | 100.00% |
| e5-replay-off | 95.24% | 0.81% | 0.44% | 12.99% | 0.68% | 12.48% | 12.77% | 26.68% | 13.09% | 100.00% | 12.77% | 100.00% |
| e5-cross-inconsistent | 98.27% | 0.15% | 0.20% | 12.50% | 0.22% | 12.70% | 12.65% | 41.72% | 13.23% | 100.00% | 12.65% | 100.00% |

## Family S — schema acceleration (Holm m=2; PRIMARY vs e5-cross-inconsistent; superiority, >=25% floor)

| key | condition | n | A | B | diff pp | cluster CI pp | task CI pp | McNemar p | Holm p | cleared | above floor |
|---|---|---|---|---|---|---|---|---|---|---|---|
| S1 | S1 schema transfer (steady state) | 4096 | 87.89% | 12.50% | +75.39 | [75.22, 75.586] | [74.048, 76.733] | 0.0 | 0.0 | **True** | True |
| S2 | S2 assimilation speed (early checkpoint) | 1024 | 73.73% | 6.15% | +67.58 | [65.527, 69.531] | [64.646, 70.312] | 0.0 | 0.0 | **True** | True |

## Family R — sleep replay & retention (Holm m=2; PRIMARY vs e5-replay-off)

| key | condition | n | A | B | diff pp | cluster CI pp | task CI pp | p (McNemar / NI) | Holm p | cleared |
|---|---|---|---|---|---|---|---|---|---|---|
| R1 | R1 short-lag old-episode retention (sleep replay vs off) | 448 | 16.74% | 12.72% | +4.02 | [2.232, 5.804] | [1.786, 6.473] | 0.000912 | 0.000912 | **False** |
| R2 | R2 sleep non-harm: schema_probe slow_only_prior non-inferior to e5-replay-off | 4096 | 87.89% | 87.50% | +0.39 | [0.22, 0.586] | [0.22, 0.586] | 0.00025 | 0.0005 | **True** |

## Learnability gate (pre-registered)

| arm | tail CE | true schema | true violation | mask viol | shuffled viol | no_write viol | crit i | crit ii | crit iii | crit iv | learnable |
|---|---|---|---|---|---|---|---|---|---|---|---|
| e5-cross-consistent | 1.0548 | 1.0 | 0.960938 | 0.125 | 0.003662 | 0.125 | True | True | True | True | **True** |
| e5-replay-uniform | 1.0279 | 1.0 | 0.956055 | 0.125 | 0.006348 | 0.128662 | True | True | True | True | **True** |
| e5-replay-off | 1.0556 | 1.0 | 0.952393 | 0.129883 | 0.006836 | 0.127686 | True | True | True | True | **True** |
| e5-cross-inconsistent | 1.0887 | 1.0 | 0.982666 | 0.125 | 0.002197 | 0.126465 | True | True | True | True | **True** |

- probe: violation lookup 0.12891 (chance), schema lookup 1.0 (construct).

## Assimilation curves (exact active-store `slow_only_prior`, 128-episode probe)

| arm | step | episodes | schema prior | schema fast_only | schema true | violation prior |
|---|---|---|---|---|---|---|
| e5-cross-consistent | 25 | 200 | 0.125 | 0.125 | 0.125 | 0.125 |
| e5-cross-consistent | 50 | 400 | 0.506836 | 0.630859 | 0.835938 | 0.119141 |
| e5-cross-consistent | 100 | 800 | 0.737305 | 1.0 | 1.0 | 0.129883 |
| e5-cross-consistent | 150 | 1200 | 0.53418 | 0.981445 | 1.0 | 0.128906 |
| e5-cross-consistent | 200 | 1600 | 1.0 | 1.0 | 1.0 | 0.126953 |
| e5-cross-consistent | 250 | 2000 | 1.0 | 1.0 | 1.0 | 0.131836 |
| e5-cross-consistent | 300 | 2400 | 0.880859 | 1.0 | 1.0 | 0.145508 |
| e5-replay-uniform | 25 | 200 | 0.125 | 0.125 | 0.125 | 0.125 |
| e5-replay-uniform | 50 | 400 | 0.723633 | 0.803711 | 0.945312 | 0.125 |
| e5-replay-uniform | 100 | 800 | 0.910156 | 0.966797 | 1.0 | 0.120117 |
| e5-replay-uniform | 150 | 1200 | 0.958984 | 1.0 | 1.0 | 0.113281 |
| e5-replay-uniform | 200 | 1600 | 1.0 | 1.0 | 1.0 | 0.126953 |
| e5-replay-uniform | 250 | 2000 | 1.0 | 1.0 | 1.0 | 0.131836 |
| e5-replay-uniform | 300 | 2400 | 0.904297 | 1.0 | 1.0 | 0.150391 |
| e5-replay-off | 25 | 200 | 0.125 | 0.125 | 0.125 | 0.125 |
| e5-replay-off | 50 | 400 | 0.429688 | 0.564453 | 0.77832 | 0.126953 |
| e5-replay-off | 100 | 800 | 0.899414 | 1.0 | 1.0 | 0.123047 |
| e5-replay-off | 150 | 1200 | 0.764648 | 1.0 | 1.0 | 0.117188 |
| e5-replay-off | 200 | 1600 | 0.974609 | 1.0 | 1.0 | 0.128906 |
| e5-replay-off | 250 | 2000 | 1.0 | 1.0 | 1.0 | 0.131836 |
| e5-replay-off | 300 | 2400 | 0.875 | 1.0 | 1.0 | 0.144531 |
| e5-cross-inconsistent | 25 | 200 | 0.125 | 0.125 | 0.125 | 0.125 |
| e5-cross-inconsistent | 50 | 400 | 0.125 | 0.125 | 0.483398 | 0.126953 |
| e5-cross-inconsistent | 100 | 800 | 0.061523 | 1.0 | 0.988281 | 0.135742 |
| e5-cross-inconsistent | 150 | 1200 | 0.0 | 1.0 | 0.998047 | 0.12793 |
| e5-cross-inconsistent | 200 | 1600 | 0.25 | 1.0 | 1.0 | 0.12793 |
| e5-cross-inconsistent | 250 | 2000 | 0.125 | 1.0 | 0.992188 | 0.146484 |
| e5-cross-inconsistent | 300 | 2400 | 0.125 | 1.0 | 1.0 | 0.139648 |

## Retention (exact active-store `slow_only_prior` / `slow_only` capture, final ckpt)

| arm | block | prior | capture |
|---|---|---|---|
| e5-cross-consistent | b0000 | 12.50% | 56.25% |
| e5-cross-consistent | b0004 | 12.50% | 68.75% |
| e5-cross-consistent | b0009 | 12.50% | 60.94% |
| e5-cross-consistent | b0019 | 12.50% | 70.31% |
| e5-cross-consistent | b0023 | 25.00% | 62.50% |
| e5-cross-consistent | b0048 | 14.06% | 70.31% |
| e5-cross-consistent | b0049 | 12.50% | 64.06% |
| e5-cross-consistent | b0098 | 12.50% | 59.38% |
| e5-cross-consistent | b0099 | 25.00% | 68.75% |
| e5-cross-consistent | b0148 | 25.00% | 70.31% |
| e5-cross-consistent | b0149 | 25.00% | 67.19% |
| e5-cross-consistent | b0198 | 25.00% | 70.31% |
| e5-cross-consistent | b0199 | 0.00% | 59.38% |
| e5-cross-consistent | b0248 | 12.50% | 62.50% |
| e5-cross-consistent | b0249 | 25.00% | 67.19% |
| e5-cross-consistent | b0298 | 12.50% | 70.31% |
| e5-cross-consistent | b0299 | 87.50% | 100.00% |
| e5-replay-uniform | b0000 | 12.50% | 59.38% |
| e5-replay-uniform | b0004 | 12.50% | 60.94% |
| e5-replay-uniform | b0009 | 12.50% | 59.38% |
| e5-replay-uniform | b0019 | 15.62% | 68.75% |
| e5-replay-uniform | b0023 | 25.00% | 65.62% |
| e5-replay-uniform | b0048 | 14.06% | 71.88% |
| e5-replay-uniform | b0049 | 12.50% | 64.06% |
| e5-replay-uniform | b0098 | 12.50% | 59.38% |
| e5-replay-uniform | b0099 | 25.00% | 68.75% |
| e5-replay-uniform | b0148 | 25.00% | 68.75% |
| e5-replay-uniform | b0149 | 23.44% | 67.19% |
| e5-replay-uniform | b0198 | 25.00% | 70.31% |
| e5-replay-uniform | b0199 | 0.00% | 57.81% |
| e5-replay-uniform | b0248 | 12.50% | 68.75% |
| e5-replay-uniform | b0249 | 25.00% | 67.19% |
| e5-replay-uniform | b0298 | 9.38% | 70.31% |
| e5-replay-uniform | b0299 | 87.50% | 100.00% |
| e5-replay-off | b0000 | 12.50% | 56.25% |
| e5-replay-off | b0004 | 12.50% | 64.06% |
| e5-replay-off | b0009 | 12.50% | 54.69% |
| e5-replay-off | b0019 | 12.50% | 67.19% |
| e5-replay-off | b0023 | 25.00% | 65.62% |
| e5-replay-off | b0048 | 12.50% | 67.19% |
| e5-replay-off | b0049 | 12.50% | 56.25% |
| e5-replay-off | b0098 | 12.50% | 54.69% |
| e5-replay-off | b0099 | 25.00% | 60.94% |
| e5-replay-off | b0148 | 25.00% | 60.94% |
| e5-replay-off | b0149 | 25.00% | 67.19% |
| e5-replay-off | b0198 | 25.00% | 60.94% |
| e5-replay-off | b0199 | 0.00% | 56.25% |
| e5-replay-off | b0248 | 12.50% | 62.50% |
| e5-replay-off | b0249 | 25.00% | 65.62% |
| e5-replay-off | b0298 | 12.50% | 67.19% |
| e5-replay-off | b0299 | 87.50% | 96.88% |
| e5-cross-inconsistent | b0000 | 7.81% | 43.75% |
| e5-cross-inconsistent | b0004 | 12.50% | 48.44% |
| e5-cross-inconsistent | b0009 | 10.94% | 37.50% |
| e5-cross-inconsistent | b0019 | 12.50% | 35.94% |
| e5-cross-inconsistent | b0023 | 10.94% | 42.19% |
| e5-cross-inconsistent | b0048 | 9.38% | 35.94% |
| e5-cross-inconsistent | b0049 | 4.69% | 40.62% |
| e5-cross-inconsistent | b0098 | 14.06% | 37.50% |
| e5-cross-inconsistent | b0099 | 15.62% | 42.19% |
| e5-cross-inconsistent | b0148 | 12.50% | 39.06% |
| e5-cross-inconsistent | b0149 | 17.19% | 45.31% |
| e5-cross-inconsistent | b0198 | 15.62% | 39.06% |
| e5-cross-inconsistent | b0199 | 9.38% | 46.88% |
| e5-cross-inconsistent | b0248 | 17.19% | 35.94% |
| e5-cross-inconsistent | b0249 | 7.81% | 39.06% |
| e5-cross-inconsistent | b0298 | 17.19% | 46.88% |
| e5-cross-inconsistent | b0299 | 26.56% | 43.75% |

## Within-simulator replay-policy sweep (value-code readout accuracy, equal budget R=16; prior = store only, capture = prior + episode capture)

### arm `e5-cross-consistent` (stream `consistent`)

| policy | schema prior | schema capture | violation prior | violation capture | retention mean prior | retention mean capture |
|---|---|---|---|---|---|---|
| off | 0.875 | 1.0 | 0.130859 | 0.16333 | 0.205882 | 0.233456 |
| consistency | 0.875 | 0.987549 | 0.130859 | 0.172852 | 0.205882 | 0.240809 |
| uniform | 0.875 | 1.0 | 0.130859 | 0.169922 | 0.205882 | 0.240809 |
| surprise | 0.875 | 1.0 | 0.130859 | 0.160645 | 0.205882 | 0.227941 |
| utility | 0.875 | 1.0 | 0.130859 | 0.164062 | 0.205882 | 0.233456 |
| recency | 1.0 | 1.0 | 0.135498 | 0.16748 | 0.205882 | 0.240809 |
| oldnew | 1.0 | 1.0 | 0.135498 | 0.168457 | 0.205882 | 0.240809 |
| consistency_nodecay | 0.875 | 0.955322 | 0.130859 | 0.170654 | 0.205882 | 0.236213 |
| uniform_nodecay | 0.875 | 1.0 | 0.130859 | 0.16333 | 0.205882 | 0.227941 |
| matched_deranged | 1.0 | 1.0 | 0.135498 | 0.16333 | 0.205882 | 0.234375 |

### arm `e5-cross-inconsistent` (stream `inconsistent`)

| policy | schema prior | schema capture | violation prior | violation capture | retention mean prior | retention mean capture |
|---|---|---|---|---|---|---|
| off | 0.375 | 0.607422 | 0.133789 | 0.451172 | 0.147978 | 0.46875 |
| consistency | 0.125 | 0.598389 | 0.133789 | 0.4375 | 0.142463 | 0.443934 |
| uniform | 0.25 | 0.681885 | 0.133057 | 0.441162 | 0.130515 | 0.459559 |
| surprise | 0.375 | 0.643066 | 0.134033 | 0.494629 | 0.145221 | 0.513787 |
| utility | 0.375 | 0.655029 | 0.133057 | 0.488037 | 0.139706 | 0.499081 |
| recency | 0.375 | 0.703369 | 0.137939 | 0.506836 | 0.147059 | 0.514706 |
| oldnew | 0.125 | 0.631348 | 0.135742 | 0.45166 | 0.132353 | 0.461397 |
| consistency_nodecay | 0.375 | 0.508301 | 0.137939 | 0.411621 | 0.147059 | 0.429228 |
| uniform_nodecay | 0.375 | 0.625 | 0.133057 | 0.453369 | 0.136949 | 0.471507 |
| matched_deranged | 0.375 | 0.595459 | 0.130615 | 0.479492 | 0.145221 | 0.492647 |


## Schema effect on old-episode retention (consistent vs inconsistent, unpaired probes)

- pooled retention prior: consistent 20.68% vs inconsistent 13.05%; diff +7.63 pp (cluster bootstrap CI [4.412, 11.397]); Fisher exact p 2e-06 (descriptive; probes have different golds so McNemar is not applicable).

- descriptive uniform-replay S1 (vs inconsistent): diff +77.17 pp, p 0.0, cleared True

## Notes

- The slow term sends zero CE gradient into every parameter, so arms on the same stream have bitwise identical fast/backbone parameters; only the persistent slow store differs.
- `slow_only_prior` = persistent prior store readout with fast readout off and NO episode capture; `slow_only` = prior store + the episode's own boundary capture; `fast_only` = slow off; `capture_off` = w2 zero (equals fast_only).
- `schema_probe` at a checkpoint/eval uses the mapping of the most recent completed training block (block = step − 1); in v2 the schema is block-scoped and fresh per block (few birthday collisions per 512 blocks), so `no_write`/`shuffled_memory` are memory controls on both probe families.
- Protocol revision v2 (pre-registered before any v2 run): the v1 fast pilot used one fixed schema across the whole stream; the backbone memorized it (`fast_only` 100%, `violation_probe` true 12.5%), confounding the schema endpoints; v2 scopes the schema to blocks. v1 fast numbers are archived as a pilot diagnostic only.
- Within-simulator sweep metric is value-code readout accuracy (diagnostic; gate amplitude cancels in the argmax); endpoints use exact model conditions.
- No text data is used; frozen v1/v2 task files are never opened; parents E3/E3b/E3c/E3d, frozen suites and checkpoints are read-only.

