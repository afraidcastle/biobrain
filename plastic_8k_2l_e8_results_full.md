# E8 — 2L/8k language test of the E3c capture-gated engram + repaired objective (λ_ep=0.01) — full budget results (card `t_9baf70e6`)

Evidence label: **SINGLE-SEED PILOT at the pre-registered ~140M-token budget (34,179 steps x 4,096 = 139,997,184 tokens; 18.5-20.6 tok/param): any positive is PILOT_POSITIVE_PENDING_REPLICATION and must replicate at seed 20261225 before any claim; honest negative accepted.**

- budget: 34179 steps × 4,096 tokens = 139,997,184 tokens/arm; warmup 500; seed 20261224
- objective: `CE_ntp(8 frozen windows x 256 targets = 2,048 NTP targets) + 0.01 * CE_episodes(<= 6 scored literal gold tokens per step)`
- reading: **`CAPTURE_HARM_LANGUAGE`** · fast gate passed: `True` (FAST_GATE_PASSED_RUN_FULL_ON_RENTAL)
- protocol: `plastic_8k_2l_e8_protocol.md` · evidence: `SINGLE-SEED PILOT at the pre-registered ~140M-token budget (34,179 steps x 4,096 = 139,997,184 tokens; 18.5-20.6 tok/param): any positive is PILOT_POSITIVE_PENDING_REPLICATION and must replicate at seed 20261225 before any claim; honest negative accepted.`

## Arms

| arm | role | kind | params | added | FLOPs/tok | recall_far | lm_block BPB | val NLL | train s | tok/s | peak VRAM MB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `e8-capture` | PRIMARY confirmatory candidate | engram | 7,066,922 | 280,106 | 14,617,247 | 0.0733 (17/232) | 1.62292 | 3.9170 | 14102.68 | 9927.0 | 1261.6 |
| `e8-capture-off` | CONTROL (capture-transfer ablation) | engram | 7,066,922 | 280,106 | 14,617,247 | 0.0647 (15/232) | 1.61962 | 3.9108 | 14192.34 | 9864.3 | 1261.6 |
| `e8-p0-obj001` | PLAIN language baseline (required) | none | 6,786,816 | 0 | 13,764,096 | 0.0819 (19/232) | 1.56955 | 3.9180 | 720.64 | 194268.3 | 1098.0 |
| `e8-p1-obj001` | DENSE plastic parent / conservative parameter-match upper bound for the bank's +280,106 added params | bio | 7,574,800 | 787,984 | 16,254,464 | 0.0647 (15/232) | 1.66497 | 4.0213 | 3285.78 | 42607.0 | 1123.2 |

## All frozen 8k dev ruler families (frozen v1 sha `013f9f75d411f01f`, 696 tasks)

| arm | cloze_open | cloze_mc | recall_far | recall_near | lm_block BPB | lm_block top1 |
|---|---|---|---|---|---|---|
| `e8-capture` | 0.0172 | 0.6724 | 0.0733 | 0.1379 | 1.62292 | 0.2759 |
| `e8-capture-off` | 0.0115 | 0.6494 | 0.0647 | 0.1379 | 1.61962 | 0.2772 |
| `e8-p0-obj001` | 0.0172 | 0.6954 | 0.0819 | 0.1149 | 1.56955 | 0.2856 |
| `e8-p1-obj001` | 0.0172 | 0.6379 | 0.0647 | 0.0920 | 1.66497 | 0.2606 |

## Recall family — `recall_far` span-exact top-1 (Holm m=4, floor ≥ 5%)

| key | diff pp | cluster CI | task CI | McNemar p | Holm p | cleared | direction |
|---|---|---|---|---|---|---|---|
| R-A capture vs capture-off (slow-path ablation) | +0.86 | [-1.293, +3.017] | [-1.293, +3.017] | 0.6875 | 1 | False | gain |
| R-B capture vs plain e8-p0-obj001 | -0.86 | [-3.017, +1.293] | [-3.017, +1.293] | 0.6875 | 1 | False | loss |
| R-C capture vs dense plastic parent e8-p1-obj001 (conservative param upper bound) | +0.86 | [-0.862, +2.586] | [-0.862, +2.586] | 0.625 | 1 | False | gain |
| R-D capture-off vs plain e8-p0-obj001 (fast-bank-only effect) | -1.72 | [-3.448, -0.431] | [-3.879, -0.431] | 0.125 | 0.5 | False | loss |

## Language-health family — `lm_block` BPB (non-inferiority margin +0.02 BPB)

| key | BPB(a) | BPB(b) | diff | block-bootstrap 95% CI | NI cleared | harm |
|---|---|---|---|---|---|---|
| L-A capture vs capture-off | 1.62292 | 1.61962 | +0.00330 | [+0.001556, +0.004941] | True | False |
| L-B capture vs plain e8-p0-obj001 | 1.62292 | 1.56955 | +0.05337 | [+0.05033, +0.05678] | False | True |
| L-C capture vs dense plastic parent e8-p1-obj001 | 1.62292 | 1.66497 | -0.04205 | [-0.0471, -0.03763] | True | False |

## No-harm families vs plain (Holm m=3 within family)

- **cloze_open**:
  - `e8-capture` vs `e8-p0-obj001`: diff +0.00 pp, cluster CI [+0, +0], McNemar p 1, Holm p 1, harm=False, gain=False
  - `e8-capture-off` vs `e8-p0-obj001`: diff -0.57 pp, cluster CI [-1.724, +0], McNemar p 1, Holm p 1, harm=False, gain=False
- **cloze_mc**:
  - `e8-capture` vs `e8-p0-obj001`: diff -2.30 pp, cluster CI [-6.322, +1.724], McNemar p 0.3877, Holm p 0.3877, harm=False, gain=False
  - `e8-capture-off` vs `e8-p0-obj001`: diff -4.60 pp, cluster CI [-9.195, +0], McNemar p 0.07681, Holm p 0.1536, harm=False, gain=False
- **recall_near**:
  - `e8-capture` vs `e8-p0-obj001`: diff +2.30 pp, cluster CI [+0, +5.747], McNemar p 0.5, Holm p 1, harm=False, gain=False
  - `e8-capture-off` vs `e8-p0-obj001`: diff +2.30 pp, cluster CI [-2.299, +6.897], McNemar p 0.625, Holm p 1, harm=False, gain=False

## Plug-in diagnostics (within-checkpoint; descriptive)

| arm@plug | recall_far | lm_block BPB | recall_far learned−plug diff pp | McNemar p | plug loses (recall_far) |
|---|---|---|---|---|---|
| `e8-capture@slow_off` | 0.0819 | 1.58523 | -0.86 | 0.625 | False |
| `e8-capture@fast_off` | 0.0819 | 1.58668 | -0.86 | 0.625 | False |
| `e8-capture@gateoff` | 0.0905 | 1.56928 | -1.72 | 0.2188 | False |
| `e8-capture@stateoff` | 0.0905 | 1.56928 | -1.72 | 0.2188 | False |
| `e8-capture-off@fast_off` | 0.0905 | 1.56817 | -2.59 | 0.03125 | False |
| `e8-capture-off@gateoff` | 0.0905 | 1.56817 | -2.59 | 0.03125 | False |
| `e8-capture-off@stateoff` | 0.0905 | 1.56817 | -2.59 | 0.03125 | False |
| `e8-p1-obj001@gateoff` | 0.0129 | 1.94388 | +5.17 | 0.000488 | True |
| `e8-p1-obj001@gate1` | 0.0647 | 1.69478 | +0.00 | 1 | False |
| `e8-p1-obj001@stateoff` | 0.0690 | 1.60131 | -0.43 | 1 | False |
| `e8-p1-obj001@randomwrite` | 0.0043 | 3.41364 | +6.03 | 0.000122 | True |

## Retention guard

- `e8-capture`: healthy=False lm_block_bpb_diff_vs_plain=+0.05337 CI [+0.05033, +0.05678] harm_families=[]
- `e8-capture-off`: healthy=False lm_block_bpb_diff_vs_plain=+0.05007 CI [+0.04676, +0.05356] harm_families=[]
- `e8-p0-obj001`: healthy=True lm_block_bpb_diff_vs_plain=+0.00000 CI [+0, +0] harm_families=[]
- `e8-p1-obj001`: healthy=False lm_block_bpb_diff_vs_plain=+0.09542 CI [+0.0917, +0.09965] harm_families=[]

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
- e8-p0-obj001 lm_block BPB 1.56955 vs old 2l-p0 λ=1.0 fast ref 2.63107 + tol 0.03

## Train diagnostics tail (last 25% of logged steps; exact training fast-path flags)

- `e8-capture`: read_gate=0.474703, read_s_max=0.372532, bank_active=17.195614, write_novelty=0.187272, write_alloc_frac=0.031074, n_writes=305.998246, n_dropped=0.001754, n_captures=2.4, slow_w2_norm=9.971363, cap_tag_norm=8.693111, cap_decay=0.996101, tau_norm=4.838729, e_norm=0.213845
- `e8-capture-off`: read_gate=0.506036, read_s_max=0.27923, bank_active=11.939474, write_novelty=0.210935, write_alloc_frac=0.021565, n_writes=306.0, n_dropped=0.0, n_captures=0.0, slow_w2_norm=0.0, tau_norm=6.357657, e_norm=0.268634

## Reading rules (pre-registered)

capture improves recall_far(top-1) over e8-capture-off AND plain e8-p0-obj001 (both CIs exclude 0, Holm m=4 McNemar p<.05, acc >= 5% floor) without hurting language (lm_block BPB non-inferior at +0.02 margin vs capture-off and plain; no cloze_open/cloze_mc/recall_near harm vs plain) and retention guard healthy -> CAPTURE_LANGUAGE_CANDIDATE_RECIPE (candidate for a subsequent 6L/8k port only; do NOT start 6L here). If capture-off matches capture (R-A not cleared) -> CAPTURE_ABLATION_NULL_NEGATIVE (record honestly and stop). If e8-p0-obj001 lm_block BPB >= 2.09935 (old 6L lambda=1.0 compromised level) -> LANGUAGE_OBJECTIVE_DID_NOT_RECOVER.

