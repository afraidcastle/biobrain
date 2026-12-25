# E2c — in-model associative recall bridge — partial mid diagnostic (card `t_7da4e6d9`)

_created 2026-12-25 · **EARLY_STOPPED_AT_CHANCE_UNINFORMATIVE** · exploratory mid, 20,000,768 tokens budget (4,883 steps × 4,096), single seed 20261224 · NOT completed for all arms_

## Verdict

- **Fast result stands:** `TASK_NOT_LEARNED_AT_FAST` — true full 0.41% (chance 0.39%), top-1 5.86% (chance 6.25%), CE ~2.777 = ln 16; all arms identical to controls.
- **Mid diagnostic partial:** all trained arms remained at the uniform-over-16 ceiling (CE ~2.773–2.777); no eval/summarize was run because the run was stopped early for laptop heat (GPU 83 °C) and user pivot to E3. Recorded as **early-stopped at chance / uninformative**, not a formal `TASK_NOT_LEARNED_AT_MID` verdict.
- **E2 synthetic result is untouched** (sparse high-d separation/completion win); the bridge task itself is unlearnable at these 2L/8k budgets, so it cannot separate code geometry from task/optimization floor. E2 parked pending future task changes; no E3/6L port.

## Arms / partial mid status

| arm | d_k / k-WTA | params | completed steps | final train CE | final train top-1 | full-pattern | status |
|---|---|---|---|---|---|---|---|
| `2l-p1` | 64 / 32 | 7,574,800 | 4,883 / 4,883 | 2.7740 | 7.8% | 0.0% | complete at chance |
| `2l-p0-wide` | — plain | 10,327,296 | 4,883 / 4,883 | 2.7730 | 7.8% | 0.0% | complete at chance |
| `2l-p1-e2-d512k16` | 512 / 16 | 10,327,312 | 3,600 / 4,883 | 2.7771 | 1.6% | 0.0% | early stopped; checkpoint at step 3,500 |

Chance: top-1 = 1/16 = 6.25%; full-pattern exact = 1/256 = 0.391%; uniform CE = ln 16 = 2.7726.
Resume checkpoint: `runs/plastic_8k_2l_e2c/exploratory_mid_snapshot/2l-p1-e2-d512k16/ckpt.pt` (step 3,500); `train.json` for p1/p0-wide and d512 partial are under the same snapshot. No mid evals were produced.
