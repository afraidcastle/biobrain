# E8 — 2L/8k language test of the E3c capture-gated engram + repaired objective (λ_ep=0.01) — fast budget results (card `t_9baf70e6`)

Evidence label: **FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE — 300 steps x 4,096 = 1,228,800 tokens (0.16-0.18 tok/param, far below Chinchilla); pre-registered fast gate only; NOT semantic evidence about the capture-gated engram recipe in language.**

- budget: 300 steps × 4,096 tokens = 1,228,800 tokens/arm; warmup 30; seed 20261224
- objective: `CE_ntp(8 frozen windows x 256 targets = 2,048 NTP targets) + 0.01 * CE_episodes(<= 6 scored literal gold tokens per step)`
- reading: **`LANGUAGE_OBJECTIVE_DID_NOT_RECOVER`** · fast gate passed: `True` (FAST_GATE_PASSED_RUN_FULL_ON_RENTAL)
- NOTE: at the 300-step fast budget the reading string is the full-budget rule applied mechanically and is **NOT evidential** (`FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE`); the full-budget recovery floor 2.09935 BPB is the old 6L lambda_ep=1.0 compromised level and is unreachable for a 1.23M-token 2L smoke. Fast p0 lm_block BPB 2.276 vs the old 2L lambda_ep=1.0 fast reference 2.631 = the repaired objective improves the 2L language baseline; the capture-vs-capture-off recall_far comparison is a tie at fast (see below) and the fast gate, not this string, decides on the full rental run.
- protocol: `plastic_8k_2l_e8_protocol.md` · evidence: `FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE — 300 steps x 4,096 = 1,228,800 tokens (0.16-0.18 tok/param, far below Chinchilla); pre-registered fast gate only; NOT semantic evidence about the capture-gated engram recipe in language.`

## Arms

| arm | role | kind | params | added | FLOPs/tok | recall_far | lm_block BPB | val NLL | train s | tok/s | peak VRAM MB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `e8-capture` | PRIMARY confirmatory candidate | engram | 7,066,922 | 280,106 | 14,617,247 | 0.0345 (8/232) | 2.27860 | 5.7900 | 157.88 | 7782.9 | 391.5 |
| `e8-capture-off` | CONTROL (capture-transfer ablation) | engram | 7,066,922 | 280,106 | 14,617,247 | 0.0345 (8/232) | 2.27656 | 5.7895 | 315.13 | 3899.3 | 391.5 |
| `e8-p0-obj001` | PLAIN language baseline (required) | none | 6,786,816 | 0 | 13,764,096 | 0.0345 (8/232) | 2.27627 | 5.7895 | 16.19 | 75921.2 | 385.5 |
| `e8-p1-obj001` | DENSE plastic parent / conservative parameter-match upper bound for the bank's +280,106 added params | bio | 7,574,800 | 787,984 | 16,254,464 | 0.0345 (8/232) | 2.27230 | 5.7787 | 88.52 | 13881.1 | 655.4 |

## All frozen 8k dev ruler families (frozen v1 sha `013f9f75d411f01f`, 696 tasks)

| arm | cloze_open | cloze_mc | recall_far | recall_near | lm_block BPB | lm_block top1 |
|---|---|---|---|---|---|---|
| `e8-capture` | 0.0000 | 0.3103 | 0.0345 | 0.0345 | 2.27860 | 0.1258 |
| `e8-capture-off` | 0.0000 | 0.3103 | 0.0345 | 0.0345 | 2.27656 | 0.1261 |
| `e8-p0-obj001` | 0.0000 | 0.3103 | 0.0345 | 0.0345 | 2.27627 | 0.1261 |
| `e8-p1-obj001` | 0.0000 | 0.2931 | 0.0345 | 0.0345 | 2.27230 | 0.1282 |

## Recall family — `recall_far` span-exact top-1 (Holm m=4, floor ≥ 5%)

| key | diff pp | cluster CI | task CI | McNemar p | Holm p | cleared | direction |
|---|---|---|---|---|---|---|---|
| R-A capture vs capture-off (slow-path ablation) | +0.00 | [+0, +0] | [+0, +0] | 1 | 1 | False | tie |
| R-B capture vs plain e8-p0-obj001 | +0.00 | [+0, +0] | [+0, +0] | 1 | 1 | False | tie |
| R-C capture vs dense plastic parent e8-p1-obj001 (conservative param upper bound) | +0.00 | [+0, +0] | [+0, +0] | 1 | 1 | False | tie |
| R-D capture-off vs plain e8-p0-obj001 (fast-bank-only effect) | +0.00 | [+0, +0] | [+0, +0] | 1 | 1 | False | tie |

## Language-health family — `lm_block` BPB (non-inferiority margin +0.02 BPB)

| key | BPB(a) | BPB(b) | diff | block-bootstrap 95% CI | NI cleared | harm |
|---|---|---|---|---|---|---|
| L-A capture vs capture-off | 2.27860 | 2.27656 | +0.00204 | [+0.001671, +0.002471] | True | False |
| L-B capture vs plain e8-p0-obj001 | 2.27860 | 2.27627 | +0.00234 | [+0.001849, +0.00287] | True | False |
| L-C capture vs dense plastic parent e8-p1-obj001 | 2.27860 | 2.27230 | +0.00630 | [+0.005629, +0.006879] | True | False |

## No-harm families vs plain (Holm m=3 within family)

- **cloze_open**:
  - `e8-capture` vs `e8-p0-obj001`: diff +0.00 pp, cluster CI [+0, +0], McNemar p 1, Holm p 1, harm=False, gain=False
  - `e8-capture-off` vs `e8-p0-obj001`: diff +0.00 pp, cluster CI [+0, +0], McNemar p 1, Holm p 1, harm=False, gain=False
- **cloze_mc**:
  - `e8-capture` vs `e8-p0-obj001`: diff +0.00 pp, cluster CI [+0, +0], McNemar p 1, Holm p 1, harm=False, gain=False
  - `e8-capture-off` vs `e8-p0-obj001`: diff +0.00 pp, cluster CI [+0, +0], McNemar p 1, Holm p 1, harm=False, gain=False
- **recall_near**:
  - `e8-capture` vs `e8-p0-obj001`: diff +0.00 pp, cluster CI [+0, +0], McNemar p 1, Holm p 1, harm=False, gain=False
  - `e8-capture-off` vs `e8-p0-obj001`: diff +0.00 pp, cluster CI [+0, +0], McNemar p 1, Holm p 1, harm=False, gain=False

## Plug-in diagnostics (within-checkpoint; descriptive)

| arm@plug | recall_far | lm_block BPB | recall_far learned−plug diff pp | McNemar p | plug loses (recall_far) |
|---|---|---|---|---|---|
| `e8-capture@slow_off` | 0.0345 | 2.27676 | +0.00 | 1 | False |
| `e8-capture@fast_off` | 0.0345 | 2.27779 | +0.00 | 1 | False |
| `e8-capture@gateoff` | 0.0345 | 2.27636 | +0.00 | 1 | False |
| `e8-capture@stateoff` | 0.0345 | 2.27636 | +0.00 | 1 | False |
| `e8-capture-off@fast_off` | 0.0345 | 2.27626 | +0.00 | 1 | False |
| `e8-capture-off@gateoff` | 0.0345 | 2.27626 | +0.00 | 1 | False |
| `e8-capture-off@stateoff` | 0.0345 | 2.27626 | +0.00 | 1 | False |
| `e8-p1-obj001@gateoff` | 0.0259 | 2.28676 | +0.86 | 0.5 | False |
| `e8-p1-obj001@gate1` | 0.0345 | 2.27662 | +0.00 | 1 | False |
| `e8-p1-obj001@stateoff` | 0.0345 | 2.27212 | +0.00 | 1 | False |
| `e8-p1-obj001@randomwrite` | 0.0259 | 2.28309 | +0.86 | 0.5 | False |

## Retention guard

- `e8-capture`: healthy=False lm_block_bpb_diff_vs_plain=+0.00234 CI [+0.001849, +0.00287] harm_families=[]
- `e8-capture-off`: healthy=False lm_block_bpb_diff_vs_plain=+0.00030 CI [+0.000125, +0.000462] harm_families=[]
- `e8-p0-obj001`: healthy=True lm_block_bpb_diff_vs_plain=+0.00000 CI [+0, +0] harm_families=[]
- `e8-p1-obj001`: healthy=True lm_block_bpb_diff_vs_plain=-0.00396 CI [-0.004318, -0.003538] harm_families=[]

## Old read-only λ_ep=1.0 2L/8k references (context only; same fast budget only)

- `2l-p0` (read-only): recall_far 0.0000, lm_block BPB 2.63107, val NLL 6.725136, params 6,786,816
- `2l-p1` (read-only): recall_far 0.0000, lm_block BPB 2.62736, val NLL 6.715586, params 7,574,800
- old-ref sha checks ok: True

## Fast gate (pre-registered)

- i_all_completed_finite_loss_decreased: `True`
- ii_capture_mechanism_engaged: `True`
- iii_objective_001_language_sanity: `True`
- iv_audit_ok: `True`
- objective applied (λ_ep=0.01 in all 4 arms): `True`
- e8-p0-obj001 lm_block BPB 2.27627 vs old 2l-p0 λ=1.0 fast ref 2.63107 + tol 0.03

## Train diagnostics tail (last 25% of logged steps; exact training fast-path flags)

- `e8-capture`: read_gate=0.507719, read_s_max=0.334243, bank_active=25.6, write_novelty=0.203439, write_alloc_frac=0.065596, n_writes=121.533333, n_dropped=184.466667, n_captures=2.4, slow_w2_norm=2.544517, cap_tag_norm=2.371768, cap_decay=0.996101, tau_norm=1.421424, e_norm=0.152231
- `e8-capture-off`: read_gate=0.506877, read_s_max=0.341004, bank_active=25.6, write_novelty=0.208404, write_alloc_frac=0.064683, n_writes=126.066667, n_dropped=179.933333, n_captures=0.0, slow_w2_norm=0.0, tau_norm=1.803955, e_norm=0.167243

## Reading rules (pre-registered)

capture improves recall_far(top-1) over e8-capture-off AND plain e8-p0-obj001 (both CIs exclude 0, Holm m=4 McNemar p<.05, acc >= 5% floor) without hurting language (lm_block BPB non-inferior at +0.02 margin vs capture-off and plain; no cloze_open/cloze_mc/recall_near harm vs plain) and retention guard healthy -> CAPTURE_LANGUAGE_CANDIDATE_RECIPE (candidate for a subsequent 6L/8k port only; do NOT start 6L here). If capture-off matches capture (R-A not cleared) -> CAPTURE_ABLATION_NULL_NEGATIVE (record honestly and stop). If e8-p0-obj001 lm_block BPB >= 2.09935 (old 6L lambda=1.0 compromised level) -> LANGUAGE_OBJECTIVE_DID_NOT_RECOVER.

