# E2c — in-model associative recall bridge (E2 sparse key geometry in the 2L/8k network) — budget `fast` (card `t_7da4e6d9`)

_created 2026-12-24T11:11:04Z · single seed 20261224 · taskbed: synthetic associative recall, 512 tokens/episode (write chunk 0 + 311-token filler gap + cue chunk 1), 8 pairs/episode, 8 queries/episode, 512 dev episodes × 3 cue conditions = 4096 queries/condition_

**Evidence class:** FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE — 300 steps x 4,096 = 1,228,800 tokens (0.12-0.18 tok/param, far below any capability budget); plumbing/learnability smoke only, NOT semantic evidence about the E2 geometry.

## Verdict

- budget verdict: **TASK_NOT_LEARNED_AT_FAST**
- learnability gate passed: **False** (pre-registered: ≥1 bio arm dev true full-pattern ≥2.0% OR top-1 ≥15.0% OR final train CE ≤2.20 nats, AND true > shuffled_memory with McNemar p<.05)
- primary comparisons cleared (both full-pattern exact AND top-1, Holm m=2): {'2l-p1-e2-d512k16_vs_2l-p1': False, '2l-p1-e2-d512k16_vs_2l-p0-wide': False}
- FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE; mid may be run ONLY if the pre-registered learnability gate passes. Gate failed: stop at fast with TASK_NOT_LEARNED_AT_FAST (honest).

## Taskbed (synthetic bridge, fixed before any run)

- 512 tokens = 2 chunks of 256; pos 0 WRITE_MARK; pos 1..32 = 8 pairs [k0 k1 v0 v1] (key = 2 of 8 symbols, value = 2 of 16 symbols, random per episode); pos 33..343 = 311 filler tokens (gap > 256); pos 344..391 = 8 queries [CUE_MARK ck0 ck1 ASK_MARK SENT SENT]; first cue key at pos 345 vs last value at pos 32 → 313-token gap
- supervised answer tokens: 128/step (8 episodes × 8 queries × 2 tokens); train seed 20261224, dev seed 20261225; cue train mixture true/partial/noisy = [0.7, 0.15, 0.15]
- chance: top-1 = 1/16 = 0.0625, full-pattern exact = 1/256 = 0.00391; no text data / no frozen ruler used (frozen-ruler no-harm not applicable)

## Budget and timings

- steps 300 × 4096 = 1,228,800 tokens; warmup 30; pre_registered=True
- tokens/param: {'2l-p0': 0.1811, '2l-p0-wide': 0.119, '2l-p1': 0.1622, '2l-p1-e2-d256k16': 0.1404, '2l-p1-e2-d512k16': 0.119}
- train seconds: {'2l-p0': 10.04, '2l-p0-wide': 10.97, '2l-p1': 40.15, '2l-p1-e2-d256k16': 39.0, '2l-p1-e2-d512k16': 41.39}
- eval seconds: {'2l-p0': 3.5, '2l-p0-wide': 4.4, '2l-p1': 8.6, '2l-p1-e2-d256k16': 10.9, '2l-p1-e2-d512k16': 15.3}

## Arm summaries (dev true-cue primary endpoint + controls)

| arm | status | layout | d_k | k-WTA | params | true full% | true top1% | partial full% | noisy full% | shuffled full% | wrong full% | true NLL | train s | tok/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2l-p0 | REUSED_PARENT_DEF | plain | — | — | 6,786,816 | 0.41% | 5.86% | 0.41% | 0.41% | 0.41% | 0.41% | 2.7776 | 10.04 | 122432.1 |
| 2l-p0-wide | REUSED_PARENT_DEF | plain | — | — | 10,327,296 | 0.41% | 5.86% | 0.41% | 0.41% | 0.41% | 0.41% | 2.7775 | 10.97 | 112030.8 |
| 2l-p1 | REUSED_PARENT_DEF | fill | 64 | 32 | 7,574,800 | 0.41% | 5.86% | 0.41% | 0.41% | 0.41% | 0.41% | 2.7776 | 40.15 | 30606.8 |
| 2l-p1-e2-d256k16 | NEW_E2C_ARM | fill | 256 | 16 | 8,754,448 | 0.41% | 5.86% | 0.41% | 0.41% | 0.41% | 0.41% | 2.7774 | 39.0 | 31504.4 |
| 2l-p1-e2-d512k16 | NEW_E2C_ARM | fill | 512 | 16 | 10,327,312 | 0.41% | 5.86% | 0.41% | 0.41% | 0.41% | 0.41% | 2.7778 | 41.39 | 29685.1 |

## Primary endpoint `true`-cue recall (Holm m=2; cleared = gain & cluster CI>0 & query CI>0 & Holm McNemar p<.05, for BOTH metrics)

### full-pattern exact

| comparison | a | b | diff pp | cluster CI pp | query CI pp | McNemar p | Holm p | cleared |
|---|---|---|---|---|---|---|---|---|
| 2l-p1-e2-d512k16_vs_2l-p1 | 0.42% | 0.42% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | False |
| 2l-p1-e2-d512k16_vs_2l-p0-wide | 0.42% | 0.42% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | False |

### top-1 first token

| comparison | a | b | diff pp | cluster CI pp | query CI pp | McNemar p | Holm p | cleared |
|---|---|---|---|---|---|---|---|---|
| 2l-p1-e2-d512k16_vs_2l-p1 | 5.86% | 5.86% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | False |
| 2l-p1-e2-d512k16_vs_2l-p0-wide | 5.86% | 5.86% | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1 | 1 | False |

## Secondary / exploratory comparisons (NOT confirmatory; no Holm bar)

| condition | metric | comparison | a% | b% | diff pp | cluster CI pp | McNemar p |
|---|---|---|---|---|---|---|---|
| true | full-pattern | 2l-p1-e2-d256k16_vs_2l-p1 | 0.42% | 0.42% | +0.00 | [0.0, 0.0] | 1 |
| true | full-pattern | 2l-p1-e2-d256k16_vs_2l-p0-wide | 0.42% | 0.42% | +0.00 | [0.0, 0.0] | 1 |
| true | full-pattern | 2l-p0-wide_vs_2l-p1 | 0.42% | 0.42% | +0.00 | [0.0, 0.0] | 1 |
| true | full-pattern | 2l-p1_vs_2l-p0 | 0.42% | 0.42% | +0.00 | [0.0, 0.0] | 1 |
| true | top-1 | 2l-p1-e2-d256k16_vs_2l-p1 | 5.86% | 5.86% | +0.00 | [0.0, 0.0] | 1 |
| true | top-1 | 2l-p1-e2-d256k16_vs_2l-p0-wide | 5.86% | 5.86% | +0.00 | [0.0, 0.0] | 1 |
| true | top-1 | 2l-p0-wide_vs_2l-p1 | 5.86% | 5.86% | +0.00 | [0.0, 0.0] | 1 |
| true | top-1 | 2l-p1_vs_2l-p0 | 5.86% | 5.86% | +0.00 | [0.0, 0.0] | 1 |
| partial | full-pattern | 2l-p1-e2-d256k16_vs_2l-p1 | 0.42% | 0.42% | +0.00 | [0.0, 0.0] | 1 |
| partial | full-pattern | 2l-p1-e2-d256k16_vs_2l-p0-wide | 0.42% | 0.42% | +0.00 | [0.0, 0.0] | 1 |
| partial | full-pattern | 2l-p0-wide_vs_2l-p1 | 0.42% | 0.42% | +0.00 | [0.0, 0.0] | 1 |
| partial | full-pattern | 2l-p1_vs_2l-p0 | 0.42% | 0.42% | +0.00 | [0.0, 0.0] | 1 |
| partial | top-1 | 2l-p1-e2-d256k16_vs_2l-p1 | 5.86% | 5.86% | +0.00 | [0.0, 0.0] | 1 |
| partial | top-1 | 2l-p1-e2-d256k16_vs_2l-p0-wide | 5.86% | 5.86% | +0.00 | [0.0, 0.0] | 1 |
| partial | top-1 | 2l-p0-wide_vs_2l-p1 | 5.86% | 5.86% | +0.00 | [0.0, 0.0] | 1 |
| partial | top-1 | 2l-p1_vs_2l-p0 | 5.86% | 5.86% | +0.00 | [0.0, 0.0] | 1 |
| noisy | full-pattern | 2l-p1-e2-d256k16_vs_2l-p1 | 0.42% | 0.42% | +0.00 | [0.0, 0.0] | 1 |
| noisy | full-pattern | 2l-p1-e2-d256k16_vs_2l-p0-wide | 0.42% | 0.42% | +0.00 | [0.0, 0.0] | 1 |
| noisy | full-pattern | 2l-p0-wide_vs_2l-p1 | 0.42% | 0.42% | +0.00 | [0.0, 0.0] | 1 |
| noisy | full-pattern | 2l-p1_vs_2l-p0 | 0.42% | 0.42% | +0.00 | [0.0, 0.0] | 1 |
| noisy | top-1 | 2l-p1-e2-d256k16_vs_2l-p1 | 5.86% | 5.86% | +0.00 | [0.0, 0.0] | 1 |
| noisy | top-1 | 2l-p1-e2-d256k16_vs_2l-p0-wide | 5.86% | 5.86% | +0.00 | [0.0, 0.0] | 1 |
| noisy | top-1 | 2l-p0-wide_vs_2l-p1 | 5.86% | 5.86% | +0.00 | [0.0, 0.0] | 1 |
| noisy | top-1 | 2l-p1_vs_2l-p0 | 5.86% | 5.86% | +0.00 | [0.0, 0.0] | 1 |

## Controls

| arm | shuffled full% | shuffled top1% | wrong-value full% | partial full% | noisy full% | true-vs-shuffled full diff pp | McNemar p |
|---|---|---|---|---|---|---|---|
| 2l-p0 | 0.41% | 5.86% | 0.41% | 0.41% | 0.41% | +0.00 | 1 |
| 2l-p0-wide | 0.41% | 5.86% | 0.41% | 0.41% | 0.41% | +0.00 | 1 |
| 2l-p1 | 0.41% | 5.86% | 0.41% | 0.41% | 0.41% | +0.00 | 1 |
| 2l-p1-e2-d256k16 | 0.41% | 5.86% | 0.41% | 0.41% | 0.41% | +0.00 | 1 |
| 2l-p1-e2-d512k16 | 0.41% | 5.86% | 0.41% | 0.41% | 0.41% | +0.00 | 1 |

### Plug-in controls (learned minus plug; positive = learned better)

| arm@plug | learned full% | plug full% | diff full pp | cluster CI | McNemar p | learned top1% | plug top1% | diff top1 pp | McNemar p |
|---|---|---|---|---|---|---|---|---|---|
| 2l-p1@stateoff | 0.41% | 0.41% | +0.00 | [0.0, 0.0] | 1 | 5.86% | 5.86% | +0.00 | 1 |
| 2l-p1@gateoff | 0.41% | 0.41% | +0.00 | [0.0, 0.0] | 1 | 5.86% | 5.86% | +0.00 | 1 |
| 2l-p1@gate1 | 0.41% | 0.41% | +0.00 | [0.0, 0.0] | 1 | 5.86% | 5.86% | +0.00 | 1 |
| 2l-p1@randomwrite | 0.41% | 0.41% | +0.00 | [0.0, 0.0] | 1 | 5.86% | 5.86% | +0.00 | 1 |
| 2l-p1-e2-d256k16@stateoff | 0.41% | 0.39% | +0.02 | [0.0, 0.073] | 1 | 5.86% | 5.86% | +0.00 | 1 |
| 2l-p1-e2-d256k16@gateoff | 0.41% | 0.41% | +0.00 | [0.0, 0.0] | 1 | 5.86% | 5.86% | +0.00 | 1 |
| 2l-p1-e2-d256k16@gate1 | 0.41% | 0.41% | +0.00 | [0.0, 0.0] | 1 | 5.86% | 5.86% | +0.00 | 1 |
| 2l-p1-e2-d256k16@randomwrite | 0.41% | 0.41% | +0.00 | [0.0, 0.0] | 1 | 5.86% | 5.86% | +0.00 | 1 |
| 2l-p1-e2-d512k16@stateoff | 0.41% | 0.41% | +0.00 | [0.0, 0.0] | 1 | 5.86% | 5.86% | +0.00 | 1 |
| 2l-p1-e2-d512k16@gateoff | 0.41% | 0.41% | +0.00 | [0.0, 0.0] | 1 | 5.86% | 5.86% | +0.00 | 1 |
| 2l-p1-e2-d512k16@gate1 | 0.41% | 0.41% | +0.00 | [0.0, 0.0] | 1 | 5.86% | 5.86% | +0.00 | 1 |
| 2l-p1-e2-d512k16@randomwrite | 0.41% | 0.41% | +0.00 | [0.0, 0.0] | 1 | 5.86% | 5.86% | +0.00 | 1 |

## Learnability gate (pre-registered)

| arm | train tail CE | true full% | true top1% | shuffled full% | shuffled top1% | crit i | true>shuffled full (p) | true>shuffled top1 (p) | learnable |
|---|---|---|---|---|---|---|---|---|---|
| 2l-p1 | 2.7779 | 0.41% | 5.86% | 0.41% | 5.86% | False | +0.00 (1) | +0.00 (1) | False |
| 2l-p1-e2-d256k16 | 2.7783 | 0.41% | 5.86% | 0.41% | 5.86% | False | +0.00 (1) | +0.00 (1) | False |
| 2l-p1-e2-d512k16 | 2.7784 | 0.41% | 5.86% | 0.41% | 5.86% | False | +0.00 (1) | +0.00 (1) | False |

- any bio arm learnable: **False**

## Learned-key geometry (dev true, first 128 episodes; post-top-k L2 key codes)

| arm | layer | d_k | k-WTA | k/d | value-pos pairwise cos | value-pos support cos | key-pos pairwise cos | random-feature cos | pigeonhole support floor (N=8) |
|---|---|---|---|---|---|---|---|---|---|
| 2l-p1 | 0 | 64 | 32 | 0.5 | 0.9090 | 0.9054 | 0.6958 | 0.6553 | 0.42857 |
| 2l-p1 | 1 | 64 | 32 | 0.5 | 0.9207 | 0.9195 | 0.8938 | 0.6542 | 0.42857 |
| 2l-p1-e2-d256k16 | 0 | 256 | 16 | 0.0625 | 0.6409 | 0.5916 | 0.8748 | 0.1173 | 0.0 |
| 2l-p1-e2-d256k16 | 1 | 256 | 16 | 0.0625 | 0.8182 | 0.8035 | 0.9495 | 0.1191 | 0.0 |
| 2l-p1-e2-d512k16 | 0 | 512 | 16 | 0.03125 | 0.7507 | 0.6874 | 0.9488 | 0.0606 | 0.0 |
| 2l-p1-e2-d512k16 | 1 | 512 | 16 | 0.03125 | 0.9412 | 0.9236 | 0.9845 | 0.0622 | 0.0 |

## Gate / mechanism diagnostics (training log)

| arm | gate_mean_tail | gate_slow_tail | sf_norm_tail | ss_norm_tail | out_rms_tail | mechanism_status |
|---|---|---|---|---|---|---|
| 2l-p0 | None | None | None | None | None | None |
| 2l-p0-wide | None | None | None | None | None | None |
| 2l-p1 | 0.280899 | 0.268906 | 18.56568 | 172.201728 | 0.152822 | ENGAGED_NO_GAIN_CAPACITY_OR_UNDERPOWERED |
| 2l-p1-e2-d256k16 | 0.301581 | 0.289304 | 20.463027 | 189.034565 | 0.113307 | ENGAGED_NO_GAIN_CAPACITY_OR_UNDERPOWERED |
| 2l-p1-e2-d512k16 | 0.275306 | 0.263105 | 11.619984 | 106.854911 | 0.021054 | ENGAGED_NO_GAIN_CAPACITY_OR_UNDERPOWERED |

## MDE / floor diagnostics

| arm | true full% | true top1% | MDE full pp | MDE top1 pp |
|---|---|---|---|---|
| 2l-p0 | 0.41% | 5.86% | 0.4 | 1.45 |
| 2l-p0-wide | 0.41% | 5.86% | 0.4 | 1.45 |
| 2l-p1 | 0.41% | 5.86% | 0.4 | 1.45 |
| 2l-p1-e2-d256k16 | 0.41% | 5.86% | 0.4 | 1.45 |
| 2l-p1-e2-d512k16 | 0.41% | 5.86% | 0.4 | 1.45 |

- exact McNemar minimum net discordant gains (Holm m=2, alpha .05): 7 queries

Honest negative/uninformative accepted; see `plastic_8k_2l_e2c_protocol.md` for the pre-registered taskbed, arms, bars and verdict rules.
