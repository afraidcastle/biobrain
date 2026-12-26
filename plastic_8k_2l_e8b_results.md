# E8b — E8 language-integration autopsy (card `t_25452719`) — results

Evidence labels: **full-artifact decomposition** = SINGLE-SEED PILOT at the pre-registered ~140M-token budget (E8 full, retrospective decomposition; not new confirmatory evidence). **Fast-checkpoint alpha/diagnostic findings** = FAST_DIAGNOSTIC_NOT_SEMANTIC_EVIDENCE — local 300-step fast checkpoints (1,228,800 tokens, far below Chinchilla); read-only forward autopsy only.

- decision: **`INTEGRATION_HARM_NO_CHEAP_FIX`**
- justified new arms: [] · rental bundle prepared: False
- recommendation: Recommend closing the E3c-language branch. The +0.053 BPB harm is an inference-time additive readout perturbation (gateoff/stateoff restore plain-level BPB; trunk NLL is intact), caused jointly by the fast content-gated bank readout and the stop-grad slow readout (both individually harmful, superadditive when combined) and NOT by a collapsed LM trunk. Turning the readout off raises recall_far (capture 17 -> 21/232, capture-off 15 -> 21/232): the active readout has negative utility on both language and recall. The fast checkpoint alpha sweep confirms the mechanism is amplitude-additive (harm monotone in alpha, removed at alpha<=0.3) but the fast model's harm is only +0.002 BPB and its recall is 8/232 for every alpha, so it cannot test a fix; the full harm is 27x larger and no full checkpoint exists for weight surgery. Candidate integration-only factors considered from the closed pre-registered list (I-a constant readout scale, I-b readout warmup schedule, I-c zero-init w_out, I-d write/capture boundary gating) all act on the amplitude/timing of the same readout (or bank write content) that has no recall utility: the pre-registered success criterion requires BOTH language non-inferiority AND a capture-vs-capture-off recall_far gain, and the full 140M run already failed to show any capture-vs-capture-off gain (R-A +0.86 pp, p=0.6875; readout-off recall 21 >= readout-on 15-17). Scaling the readout down trivially reduces to the readout-off condition whose recall ties plain/off plugs (expected reading INTEGRATION_HARM_REMOVED_NO_UTILITY, not a success). No new arm or rental bundle is justified; the worker does not rent or train locally.
- protocol: `plastic_8k_2l_e8b_protocol.md` · module: `plastic_8k_2l_e8b.py` · config: `configs/plastic_8k_2l_e8b.json`

## 1. Offline full-artifact decomposition (E8 full 140M arms; read-only)

### 1.1 Arms and frozen 8k ruler families

| arm | params (+added) | cloze_open | cloze_mc | recall_far | recall_near | lm_block BPB | lm_block top1 | val NLL |
|---|---|---|---|---|---|---|---|---|
| `e8-capture` | 7,066,922 (+280,106) | 3/174 (0.0172) | 117/174 (0.6724) | 17/232 (0.0733) | 12/87 (0.1379) | **1.62292** | 0.2759 | 3.9170 |
| `e8-capture-off` | 7,066,922 (+280,106) | 2/174 (0.0115) | 113/174 (0.6494) | 15/232 (0.0647) | 12/87 (0.1379) | **1.61962** | 0.2772 | 3.9108 |
| `e8-p0-obj001` | 6,786,816 (+0) | 3/174 (0.0172) | 121/174 (0.6954) | 19/232 (0.0819) | 10/87 (0.1149) | **1.56955** | 0.2856 | 3.9180 |
| `e8-p1-obj001` | 7,574,800 (+787,984) | 3/174 (0.0172) | 111/174 (0.6379) | 15/232 (0.0647) | 8/87 (0.0920) | **1.66497** | 0.2606 | 4.0213 |

Per-arm deltas vs plain `e8-p0-obj001` (Δpp for accuracy families, ΔBPB for `lm_block`; descriptive):

| arm | Δcloze_open pp | Δcloze_mc pp | Δrecall_far pp | Δrecall_near pp | Δlm_block BPB | Δval NLL |
|---|---|---|---|---|---|---|
| `e8-capture` | +0.00 | -2.30 | -0.86 | +2.30 | +0.05337 | -0.00101 |
| `e8-capture-off` | -0.57 | -4.60 | -1.72 | +2.30 | +0.05007 | -0.00721 |
| `e8-p0-obj001` | +0.00 | +0.00 | +0.00 | +0.00 | +0.00000 | +0.00000 |
| `e8-p1-obj001` | +0.00 | -5.75 | -1.72 | -2.30 | +0.09542 | +0.10335 |

Granularity: saved full evals have 29 per-book 8192-token lm_block rows and per-task rows for cloze_open(174)/cloze_mc(174)/recall_far(232)/recall_near(87); no per-token or per-position NLL **No per-token or per-position NLL exists** in the saved full evals, so `lm_block` harm is tested at the per-block (29-book) level only; no within-block/position claim is made.

### 1.2 Per-block `lm_block` BPB deltas vs plain `e8-p0-obj001` (29 blocks)

| comparison | mean ΔBPB | median | min..max | blocks worse/better | sign-test p | blocks Δ>+0.02 | block-boot 95% CI |
|---|---|---|---|---|---|---|---|
| e8-capture vs plain | +0.05337 | +0.05279 | +0.03964 .. +0.08158 | 29/0 | 3.725e-09 | 29 | [+0.05026, +0.05681] |
| e8-capture-off vs plain | +0.05007 | +0.04878 | +0.02914 .. +0.07332 | 29/0 | 3.725e-09 | 29 | [+0.04665, +0.05355] |
| e8-capture@gateoff vs plain | -0.00027 | -0.00062 | -0.00580 .. +0.00672 | 14/15 | 1 | 0 | [-0.00125, +0.00072] |
| e8-capture@stateoff vs plain | -0.00027 | -0.00062 | -0.00580 .. +0.00672 | 14/15 | 1 | 0 | [-0.00125, +0.00072] |
| e8-capture-off@gateoff vs plain | -0.00138 | -0.00109 | -0.00940 .. +0.00975 | 9/20 | 0.06143 | 0 | [-0.00280, -0.00001] |
| e8-capture-off@stateoff vs plain | -0.00138 | -0.00109 | -0.00940 .. +0.00975 | 9/20 | 0.06143 | 0 | [-0.00280, -0.00001] |
| e8-capture@slow_off vs plain | +0.01568 | +0.01601 | +0.00817 .. +0.02870 | 29/0 | 3.725e-09 | 5 | [+0.01400, +0.01757] |
| e8-capture@fast_off vs plain | +0.01713 | +0.01725 | +0.00863 .. +0.03281 | 29/0 | 3.725e-09 | 6 | [+0.01533, +0.01916] |
| e8-capture@gateoff vs capture-off@gateoff | +0.00112 | +0.00107 | -0.01490 .. +0.01094 | 17/12 | 0.4583 | 0 | [-0.00064, +0.00269] |

### 1.3 Read-path decomposition from the full eval plugs (`lm_block` BPB)

`e8-capture`:

| quantity | BPB / Δ | share of H_total |
|---|---|---|
| plain `e8-p0-obj001` | 1.56955 | - |
| learned `e8-capture` | 1.62292 (H_total **+0.05337**) | 1.000 |
| `@slow_off` (fast readout only) | 1.58523 (H_fast_only +0.01568) | - |
| `@fast_off` (slow readout only) | 1.58668 (H_slow_only +0.01713) | - |
| `@gateoff` (all readout off) | 1.56928 (H_alloff -0.00027) | -0.005 |
| `@stateoff` (all readout off) | 1.56928 (H_alloff -0.00027) | - |
| marginal removal D_fast = learned − slow_off | +0.03769 | 0.706 |
| marginal removal D_slow = learned − fast_off | +0.03624 | 0.679 |
| interaction I = D_fast + D_slow − D_all | +0.02029 | 0.380 |

`e8-capture-off` (slow path bitwise zero):

| quantity | BPB / Δ |
|---|---|
| learned `e8-capture-off` | 1.61962 (H_total **+0.05007**) |
| `@fast_off` / `@gateoff` / `@stateoff` (identical) | 1.56817 (H_alloff -0.00138) |
| D_all = learned − gateoff | +0.05145 |

Reading: the full +0.0534 BPB harm of `e8-capture` is entirely an **inference-time additive readout** effect — all readout off (gateoff/stateoff) gives 1.56928 vs plain 1.56955 (-0.00027 BPB, 29-block CI [-0.00125, +0.00072]), and the trunk with readout off is plain-level. Both readout subpaths are individually harmful (fast-only +0.01568; slow-only +0.01713; 29/29 blocks worse in both) and their joint removal overlap is superadditive (+0.02029); `e8-capture-off`'s +0.05007 is 100% the fast content-gated readout (readout-off Δ -0.00138 BPB). Training-time trunk drift is excluded (H3): with readout off both arms' BPB is plain-level and trunk-only val NLL differs from plain by <0.008. The harm is **global, not concentrated**: every one of the 29 blocks is worse than plain for both engram arms (capture min block Δ +0.03964 > +0.02 margin; capture-off min +0.02914).

All 11 full eval plugs (`lm_block` BPB and `recall_far`, descriptive; includes the dense-parent plugs `gate1`/`randomwrite` and capture-off equivalents):

| arm@plug | lm_block BPB | ΔBPB vs plain | recall_far | Δrecall_far vs learned | plug description |
|---|---|---|---|---|---|
| `e8-capture-off@fast_off` | 1.56817 | -0.00138 | 21/232 | +6 | fast readout forced to zero (slow readout only; isolates the capture slow path) |
| `e8-capture-off@gateoff` | 1.56817 | -0.00138 | 21/232 | +6 | engram content gate -> 0 (no fast readout) / bio coincidence gate -> 0 (dense p1) |
| `e8-capture-off@stateoff` | 1.56817 | -0.00138 | 21/232 | +6 | streaming state reset to zero at every 256-token chunk boundary |
| `e8-capture@fast_off` | 1.58668 | +0.01713 | 19/232 | +2 | fast readout forced to zero (slow readout only; isolates the capture slow path) |
| `e8-capture@gateoff` | 1.56928 | -0.00027 | 21/232 | +4 | engram content gate -> 0 (no fast readout) / bio coincidence gate -> 0 (dense p1) |
| `e8-capture@slow_off` | 1.58523 | +0.01568 | 19/232 | +2 | slow readout forced to zero (fast bank readout only) |
| `e8-capture@stateoff` | 1.56928 | -0.00027 | 21/232 | +4 | streaming state reset to zero at every 256-token chunk boundary |
| `e8-p1-obj001@gate1` | 1.69478 | +0.12523 | 15/232 | +0 | bio coincidence gate -> 1 (dense p1) |
| `e8-p1-obj001@gateoff` | 1.94388 | +0.37433 | 3/232 | -12 | engram content gate -> 0 (no fast readout) / bio coincidence gate -> 0 (dense p1) |
| `e8-p1-obj001@randomwrite` | 3.41364 | +1.84408 | 1/232 | -14 | dense p1: learned gates, v vectors permuted within each chunk |
| `e8-p1-obj001@stateoff` | 1.60131 | +0.03176 | 16/232 | +1 | streaming state reset to zero at every 256-token chunk boundary |

(`e8-capture@gateoff` and `@stateoff` are identical to 6 decimals; so are `e8-capture-off@fast_off/gateoff/stateoff`. Dense-parent `e8-p1-obj001@gateoff` (1.94388) and `@randomwrite` (3.41364) are catastrophic for language and recall, as expected for the dense plastic parent; `@gate1` (1.69478) and `@stateoff` (1.60131) are closer to its learned 1.66497. None of these are the engram recipe.)

### 1.4 Recall-family plug decomposition (full `recall_far`, 232 tasks, descriptive)

| arm@plug | plug recall_far | learned recall_far | discordant (plug-only/learned-only) | exact McNemar p | plug vs plain |
|---|---|---|---|---|---|
| `e8-capture-off@fast_off` | 21/232 | 15/232 | 6/0 | 0.03125 | 21 vs 19 (p=0.6875) |
| `e8-capture-off@gateoff` | 21/232 | 15/232 | 6/0 | 0.03125 | 21 vs 19 (p=0.6875) |
| `e8-capture-off@stateoff` | 21/232 | 15/232 | 6/0 | 0.03125 | 21 vs 19 (p=0.6875) |
| `e8-capture@fast_off` | 19/232 | 17/232 | 3/1 | 0.625 | 19 vs 19 (p=1) |
| `e8-capture@gateoff` | 21/232 | 17/232 | 5/1 | 0.2188 | 21 vs 19 (p=0.625) |
| `e8-capture@slow_off` | 19/232 | 17/232 | 3/1 | 0.625 | 19 vs 19 (p=1) |
| `e8-capture@stateoff` | 21/232 | 17/232 | 5/1 | 0.2188 | 21 vs 19 (p=0.625) |
| `e8-p1-obj001@gate1` | 15/232 | 15/232 | 0/0 | 1 | 15 vs 19 (p=0.125) |
| `e8-p1-obj001@gateoff` | 3/232 | 15/232 | 0/12 | 0.0004883 | 3 vs 19 (p=3.052e-05) |
| `e8-p1-obj001@randomwrite` | 1/232 | 15/232 | 0/14 | 0.0001221 | 1 vs 19 (p=7.629e-06) |
| `e8-p1-obj001@stateoff` | 16/232 | 15/232 | 1/0 | 1 | 16 vs 19 (p=0.375) |

The readout-off plugs have **higher** `recall_far` than learned in both engram arms (capture 21 vs 17; capture-off 21 vs 15, p=0.031): the active bank readout reduces recall_far as well as language BPB. No plug shows the learned readout helps recall.

### 1.5 Trunk-only language checks (val NLL is computed fresh single-chunk = empty bank = zero engram output, so it measures the trunk only)

| arm | val NLL | val BPB | Δval NLL vs plain |
|---|---|---|---|
| `e8-capture` | 3.91696 | 1.52523 | -0.00101 |
| `e8-capture-off` | 3.91076 | 1.52282 | -0.00721 |
| `e8-p0-obj001` | 3.91798 | 1.52563 | +0.00000 |
| `e8-p1-obj001` | 4.02133 | 1.56587 | +0.10335 |

## 2. Full training-log diagnostics (all 4 arms, 1,369 logged train steps, log_every=25)

| arm | final step | ce_ntp | ce_ep | final gap vs plain BPB | tail-mean gap | gap onset (persistent ≥ +0.01 BPB) |
|---|---|---|---|---|---|---|
| `e8-capture` | 34179 | 4.00695 | 4.18417 | 0.01080 | 0.00028 | 34179 |
| `e8-capture-off` | 34179 | 3.98879 | 4.04608 | 0.00373 | -0.00076 | None |
| `e8-p0-obj001` | 34179 | 3.97921 | 3.73018 | n/a | n/a | n/a |
| `e8-p1-obj001` | 34179 | 4.04247 | 3.92236 | 0.02463 | 0.02733 | 34025 |

Note: training NTP windows pass `fresh_no_read=True` (empty bank → engram output identically zero), so `ce_ntp` is a **trunk-only** loss; the readout only enters training through the λ_ep=0.01 episode loss. The trunk NTP gap therefore never shows the +0.05 readout harm; the full-eval harm lives entirely in the active readout path. `e8-capture` tail-mean gap is +0.0003 BPB (noise) and only the final logged record happens to reach +0.0108 BPB; `e8-capture-off` never crosses +0.01; the dense parent `e8-p1-obj001` diverges from ~step 8000-12000 to +0.106 val NLL. Capture minus capture-off training gap: final +0.0071 BPB, tail-mean +0.0010, range [-0.0215, +0.0167] - no sustained divergence of the capture trunk.

### 2.1 Selected trajectory anchors, `e8-capture` (step: ce_ntp | read_gate | read_r_norm | slow_r_norm | total_r_norm | slow_dir_r_cos | slow_w2_norm | bank_active | n_captures | writes/drops)

| step | ce_ntp | read_gate | read_r_norm | slow_r_norm | total_r_norm | slow_dir_r_cos | slow_w2_norm | bank_active | n_captures | writes/drops |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 9.07045 | 0.5004 | 0.3795 | 0.5004 | 0.6495 | 0.0714 | 1.174 | 25.6 | 2.40 | 66/239.6 |
| 250 | 6.07670 | 0.5011 | 0.4071 | 0.5011 | 0.7019 | 0.2127 | 1.617 | 25.6 | 2.40 | 95/211.0 |
| 500 | 5.72921 | 0.5127 | 0.3687 | 0.5127 | 0.6651 | 0.1369 | 2.133 | 25.6 | 2.40 | 148/158.0 |
| 1000 | 5.30709 | 0.5340 | 0.4726 | 0.5340 | 0.9005 | 0.6030 | 3.555 | 25.6 | 2.40 | 259/47.0 |
| 2500 | 4.68808 | 0.5246 | 0.3995 | 0.5246 | 0.8436 | 0.6605 | 6.266 | 24.4 | 2.40 | 297/9.2 |
| 5000 | 4.54055 | 0.5179 | 0.4703 | 0.5179 | 0.9465 | 0.8515 | 10.383 | 20.4 | 2.40 | 305/0.8 |
| 10000 | 4.35664 | 0.5026 | 0.4625 | 0.5026 | 0.8660 | 0.6956 | 11.047 | 14.3 | 2.40 | 306/0.0 |
| 15000 | 4.15740 | 0.4961 | 0.4581 | 0.4961 | 0.8300 | 0.6651 | 12.364 | 15.3 | 2.40 | 306/0.0 |
| 20000 | 4.07280 | 0.4858 | 0.4657 | 0.4858 | 0.9049 | 0.8651 | 8.699 | 17.6 | 2.40 | 306/0.0 |
| 25000 | 3.87105 | 0.4789 | 0.4614 | 0.4789 | 0.8651 | 0.7956 | 11.122 | 16.0 | 2.40 | 306/0.0 |
| 30000 | 3.88541 | 0.4737 | 0.4509 | 0.4737 | 0.8627 | 0.8166 | 9.398 | 16.0 | 2.40 | 306/0.0 |
| 34179 | 4.00695 | 0.4729 | 0.4626 | 0.4729 | 0.8323 | 0.7192 | 9.719 | 15.8 | 2.40 | 306/0.0 |

### 2.2 Tail (last 25%) diagnostics and drift

| metric | capture tail mean | capture-off tail mean | capture drift slope /1k steps (last 25%) |
|---|---|---|---|
| `read_gate` | 0.4747 | 0.5060 | -0.00053 |
| `read_s_max` | 0.3724 | 0.2793 | -0.00004 |
| `read_r_norm` | 0.4582 | 0.4937 | -0.00044 |
| `slow_r_norm` | 0.4747 | 0.0000 | -0.00053 |
| `total_r_norm` | 0.8799 | 0.4937 | -0.00256 |
| `slow_dir_r_cos` | 0.8354 | 0.0000 | -0.00441 |
| `slow_w2_norm` | 9.9742 | 0.0000 | -0.06140 |
| `cap_w2_norm` | 16.6236 | n/a | -0.10233 |
| `cap_tag_norm` | 8.6956 | n/a | -0.05600 |
| `bank_active` | 17.1936 | 11.9388 | -0.17912 |
| `bank_occ_max` | 23.3243 | 16.2092 | -0.19728 |
| `n_captures` | 2.4000 | 0.0000 | -0.00000 |
| `n_writes` | 305.9983 | 306.0000 | 0.00109 |
| `n_dropped` | 0.0017 | 0.0000 | -0.00109 |
| `n_overwrite` | 296.4910 | 299.4023 | 0.09457 |
| `write_novelty` | 0.1873 | 0.2109 | 0.00069 |
| `write_alloc_frac` | 0.0311 | 0.0216 | -0.00031 |
| `tau_norm` | 4.8402 | 6.3578 | -0.03281 |
| `e_norm` | 0.2139 | 0.2686 | -0.00107 |
| `bank_key_pair_cos` | 0.2060 | 0.2662 | 0.00259 |
| `slow_scale` | 0.1000 | 0.1000 | -0.00000 |

Saturation/drift: `n_captures` is **constant 2.4/step** (slope 0) across the whole run; `n_writes` saturates at 306/step with 0 drops after ~step 5000; `bank_active` declines from 25.6/32 to ~15.8/32; `read_gate` ~0.50 → 0.473 (slow, small drift); `slow_w2_norm` grows 1.17 → saturates ~9-12 (tail 9.97, small negative slope over last 25%); `slow_dir_r_cos` rises 0.07 → 0.6-0.85 and stays high (tail 0.835): the slow direction is aligned with the fast bank read direction. Weight norms: `w_out` grows from 1.560 (init, **not zero-init**) to 4.459 (2.86×), `gate_mlp.2` ×2.74, `w_v` ×1.89, `cleanup` ×1.52; `ln_k`/`ln_v` shrink to 0.40× and `w_k` to 0.70×; `slow_scale` stays 0.1 (and is not used in the forward path — unit-amplitude slow readout).

### 2.3 Trunk-only val NLL trajectory (every 2,000 steps, Δ vs plain; val uses fresh single-chunk = readout off)

| step | capture Δ | capture-off Δ | p1 Δ |
|---|---|---|---|
| 2000 | -0.0042 | -0.0044 | -0.0386 |
| 4000 | +0.0025 | +0.0007 | +0.0081 |
| 6000 | -0.0038 | -0.0015 | +0.0164 |
| 8000 | -0.0008 | -0.0037 | +0.0268 |
| 10000 | +0.0020 | -0.0009 | +0.0287 |
| 12000 | +0.0019 | +0.0025 | +0.0532 |
| 14000 | -0.0013 | -0.0030 | +0.0665 |
| 16000 | -0.0024 | -0.0026 | +0.0845 |
| 18000 | -0.0001 | -0.0015 | +0.0879 |
| 20000 | -0.0005 | -0.0024 | +0.0894 |
| 22000 | +0.0018 | -0.0031 | +0.0991 |
| 24000 | +0.0002 | -0.0031 | +0.0985 |
| 26000 | -0.0003 | -0.0036 | +0.0994 |
| 28000 | +0.0017 | -0.0053 | +0.1057 |
| 30000 | -0.0002 | -0.0043 | +0.1011 |
| 32000 | +0.0002 | -0.0056 | +0.1057 |
| 34000 | +0.0014 | -0.0059 | +0.1061 |

Trunk language learning is intact in both engram arms (capture and capture-off val NLL stay within ±0.008 of plain for the whole run; capture-off is slightly better); the dense parent diverges from ~step 8000 onward (+0.106 NLL), confirming the trunk-time language failure is specific to p1, not the engram arms.

## 3. Local fast-checkpoint forward autopsy — **FAST_DIAGNOSTIC_NOT_SEMANTIC_EVIDENCE — local 300-step fast checkpoints (1,228,800 tokens, far below Chinchilla); read-only forward autopsy only**

Checkpoints: 300-step local fast checkpoints `runs/plastic_8k_2l_e8/fast/{e8-capture,e8-capture-off,e8-p0-obj001}/ckpt.pt` (sha256 verified against the saved fast eval JSONs). CPU fp32 read-only forward; frozen tasks unchanged; no training.

### 3.1 Anchor checks vs saved fast eval JSONs (GPU bf16)

| arm | saved learned 29-block BPB | CPU fp32 learned 29-block BPB | diff | CPU recall_far | saved recall_far | saved gateoff 29-block BPB | CPU total-alpha=0 29-block BPB | diff vs saved gateoff |
|---|---|---|---|---|---|---|---|---|
| `e8-capture` | 2.27860 | 2.27860 | +3.79e-06 | 8 | 8 | 2.27636 | 2.27636 | +2.49e-06 |
| `e8-capture-off` | 2.27656 | 2.27656 | +1.84e-06 | 8 | 8 | 2.27626 | 2.27626 | +2.83e-06 |
| `e8-p0-obj001` | 2.27627 | 2.27627 | -3.58e-06 | 8 | 8 | n/a | 2.27627 | +nan |

Plain fast reference: subset BPB 2.23788 (first 10 frozen `lm_block` blocks), full 29-block anchor 2.27627, recall_far 8/232, cloze_mc 54/174.

### 3.2 Alpha sweep (readout output scaling; 10-block lm_block subset primary; recall_far all 232; cloze_mc all 174)

`e8-capture`:

| condition | α | (α_fast, α_slow) | lm_block subset BPB | Δ vs plain | 29-block BPB | Δ vs plain | recall_far | Δ vs learned | cloze_mc | harm ≤ +0.02 |
|---|---|---|---|---|---|---|---|---|---|---|
| fast:0.0 | 0.0 | (0.0, 1.0) | 2.23915 | +0.00126 | n/a | n/a | 8/232 | +0 | 54/174 | True |
| fast:0.01 | 0.01 | (0.01, 1.0) | 2.23915 | +0.00126 | n/a | n/a | 8/232 | +0 | 54/174 | True |
| fast:0.03 | 0.03 | (0.03, 1.0) | 2.23915 | +0.00127 | n/a | n/a | 8/232 | +0 | 54/174 | True |
| fast:0.1 | 0.1 | (0.1, 1.0) | 2.23917 | +0.00129 | n/a | n/a | 8/232 | +0 | 54/174 | True |
| fast:0.3 | 0.3 | (0.3, 1.0) | 2.23926 | +0.00138 | n/a | n/a | 8/232 | +0 | 54/174 | True |
| fast:1.0 | 1.0 | (1.0, 1.0) | 2.23989 | +0.00200 | n/a | n/a | 8/232 | +0 | 54/174 | True |
| slow:0.0 | 0.0 | (1.0, 0.0) | 2.23823 | +0.00035 | n/a | n/a | 8/232 | +0 | 54/174 | True |
| slow:0.1 | 0.1 | (1.0, 0.1) | 2.23828 | +0.00040 | n/a | n/a | 8/232 | +0 | 54/174 | True |
| slow:0.3 | 0.3 | (1.0, 0.3) | 2.23846 | +0.00058 | n/a | n/a | 8/232 | +0 | 54/174 | True |
| slow:1.0 | 1.0 | (1.0, 1.0) | 2.23989 | +0.00200 | n/a | n/a | 8/232 | +0 | 54/174 | True |
| total:0.0 | 0.0 | (0.0, 0.0) | 2.23799 | +0.00010 | 2.27636 | +0.00010 | 8/232 | +0 | 54/174 | True |
| total:0.01 | 0.01 | (0.01, 0.01) | 2.23798 | +0.00010 | n/a | n/a | 8/232 | +0 | 54/174 | True |
| total:0.03 | 0.03 | (0.03, 0.03) | 2.23798 | +0.00009 | n/a | n/a | 8/232 | +0 | 54/174 | True |
| total:0.1 | 0.1 | (0.1, 0.1) | 2.23797 | +0.00008 | n/a | n/a | 8/232 | +0 | 54/174 | True |
| total:0.3 | 0.3 | (0.3, 0.3) | 2.23807 | +0.00019 | n/a | n/a | 8/232 | +0 | 54/174 | True |
| total:1.0 | 1.0 | (1.0, 1.0) | 2.23989 | +0.00200 | 2.27860 | +0.00234 | 8/232 | +0 | 54/174 | True |

`e8-capture-off`:

| condition | α | (α_fast, α_slow) | lm_block subset BPB | Δ vs plain | 29-block BPB | Δ vs plain | recall_far | Δ vs learned | cloze_mc | harm ≤ +0.02 |
|---|---|---|---|---|---|---|---|---|---|---|
| fast:0.0 | 0.0 | (0.0, 1.0) | 2.23789 | +0.00000 | n/a | n/a | 8/232 | +0 | 54/174 | True |
| fast:0.01 | 0.01 | (0.01, 1.0) | 2.23788 | -0.00000 | n/a | n/a | 8/232 | +0 | 54/174 | True |
| fast:0.03 | 0.03 | (0.03, 1.0) | 2.23788 | -0.00000 | n/a | n/a | 8/232 | +0 | 54/174 | True |
| fast:0.1 | 0.1 | (0.1, 1.0) | 2.23787 | -0.00001 | n/a | n/a | 8/232 | +0 | 54/174 | True |
| fast:0.3 | 0.3 | (0.3, 1.0) | 2.23787 | -0.00001 | n/a | n/a | 8/232 | +0 | 54/174 | True |
| fast:1.0 | 1.0 | (1.0, 1.0) | 2.23812 | +0.00023 | n/a | n/a | 8/232 | +0 | 54/174 | True |
| total:0.0 | 0.0 | (0.0, 0.0) | 2.23789 | +0.00000 | 2.27626 | -0.00000 | 8/232 | +0 | 54/174 | True |
| total:0.01 | 0.01 | (0.01, 0.01) | 2.23788 | -0.00000 | n/a | n/a | 8/232 | +0 | 54/174 | True |
| total:0.03 | 0.03 | (0.03, 0.03) | 2.23788 | -0.00000 | n/a | n/a | 8/232 | +0 | 54/174 | True |
| total:0.1 | 0.1 | (0.1, 0.1) | 2.23787 | -0.00001 | n/a | n/a | 8/232 | +0 | 54/174 | True |
| total:0.3 | 0.3 | (0.3, 0.3) | 2.23787 | -0.00001 | n/a | n/a | 8/232 | +0 | 54/174 | True |
| total:1.0 | 1.0 | (1.0, 1.0) | 2.23812 | +0.00023 | 2.27656 | +0.00030 | 8/232 | +0 | 54/174 | True |

Notes: `cloze_mc` is alpha-invariant because every prompt+candidate sequence is < 256 tokens (single chunk → empty bank → zero engram readout; max seq len 170); `recall_near` is likewise single-chunk (zero readout). At the fast budget all arms have recall_far 8/232, so recall differences are zero/chance-level and **cannot** test intervention recall utility — this sweep is a diagnostic of language sensitivity to the readout amplitude only.

Fast alpha-sweep synthesis (diagnostic only): at 300 steps the learned readout costs only +0.0020 BPB on the 10-block subset (+0.00234 on 29 blocks) - ~27x smaller than the full 140M harm (+0.0534) - and the harm grows monotonically with the total readout scale (alpha 0.0: +0.00010 BPB vs plain; 0.01-0.1: +0.00008..+0.00010; 0.3: +0.00019; 1.0: +0.00200). The slow-only and fast-only grids are each monotone in their own alpha (slow 0→1: +0.00035→+0.00200; fast 0→1: +0.00126→+0.00200), i.e. both readout subpaths are additive perturbations at fast too. Because there is no recall signal at 300 steps, the alpha sweep cannot show whether an amplitude fix would trade recall utility (there is none to preserve at fast, and none at full - see H5).

### 3.3 Activation / readout decomposition (fast checkpoints)

**`e8-capture`** — per-token distributions (active chunks = chunk index ≥ 1; all tokens include chunk 0 where gate=0):

| probe | scope | field | mean | sd | q10/q50/q90 | frac > threshold |
|---|---|---|---|---|---|---|
| lm_block blocks 0-1 | all_tokens | gate | 0.4920 | 0.0884 | 0.507/0.508/0.510 | 0.5:0.969, 0.9:0.000 |
| lm_block blocks 0-1 | all_tokens | r_fast_norm | 0.3769 | 0.1190 | 0.222/0.410/0.494 |  |
| lm_block blocks 0-1 | all_tokens | r_slow_norm | 0.4920 | 0.0884 | 0.507/0.508/0.510 |  |
| lm_block blocks 0-1 | all_tokens | total_r_norm | 0.6691 | 0.2473 | 0.347/0.683/0.964 |  |
| lm_block blocks 0-1 | all_tokens | ratio | 0.0345 | 0.0195 | 0.008/0.034/0.060 | 0.05:0.221, 0.1:0.001, 0.25:0.000 |
| lm_block blocks 0-1 | all_tokens | x_norm | 14.4183 | 2.7688 | 10.918/14.262/17.874 |  |
| lm_block blocks 0-1 | all_tokens | out_total_norm | 0.4795 | 0.2496 | 0.123/0.493/0.799 |  |
| lm_block blocks 0-1 | all_tokens | out_fast_norm | 0.2318 | 0.1262 | 0.065/0.236/0.391 |  |
| lm_block blocks 0-1 | all_tokens | out_slow_norm | 0.3786 | 0.0965 | 0.248/0.420/0.430 |  |
| lm_block blocks 0-1 | all_tokens | cos_out_x | 0.2072 | 0.2321 | -0.177/0.273/0.425 |  |
| lm_block blocks 0-1 | all_tokens | cos_slow_x | 0.1896 | 0.2603 | -0.271/0.274/0.426 |  |
| lm_block blocks 0-1 | all_tokens | cos_slow_fast | 0.2322 | 0.5832 | -0.672/0.339/0.901 |  |
| lm_block blocks 0-1 | all_tokens | cos_fast_slow_out | 0.2740 | 0.8157 | -0.963/0.812/0.992 |  |
| lm_block blocks 0-1 | active_chunks_chunkidx_ge_1 | gate | 0.5079 | 0.0010 | 0.507/0.508/0.510 | 0.5:1.000, 0.9:0.000 |
| lm_block blocks 0-1 | active_chunks_chunkidx_ge_1 | r_fast_norm | 0.3890 | 0.0994 | 0.240/0.414/0.494 |  |
| lm_block blocks 0-1 | active_chunks_chunkidx_ge_1 | r_slow_norm | 0.5079 | 0.0010 | 0.507/0.508/0.510 |  |
| lm_block blocks 0-1 | active_chunks_chunkidx_ge_1 | total_r_norm | 0.6907 | 0.2196 | 0.388/0.696/0.965 |  |
| lm_block blocks 0-1 | active_chunks_chunkidx_ge_1 | ratio | 0.0356 | 0.0188 | 0.010/0.035/0.060 | 0.05:0.229, 0.1:0.001, 0.25:0.000 |
| lm_block blocks 0-1 | active_chunks_chunkidx_ge_1 | x_norm | 14.4109 | 2.7656 | 10.906/14.259/17.860 |  |
| lm_block blocks 0-1 | active_chunks_chunkidx_ge_1 | out_total_norm | 0.4950 | 0.2381 | 0.145/0.506/0.800 |  |
| lm_block blocks 0-1 | active_chunks_chunkidx_ge_1 | out_fast_norm | 0.2393 | 0.1210 | 0.074/0.245/0.391 |  |
| lm_block blocks 0-1 | active_chunks_chunkidx_ge_1 | out_slow_norm | 0.3908 | 0.0695 | 0.291/0.421/0.430 |  |
| lm_block blocks 0-1 | active_chunks_chunkidx_ge_1 | cos_out_x | 0.2139 | 0.2328 | -0.184/0.281/0.427 |  |
| lm_block blocks 0-1 | active_chunks_chunkidx_ge_1 | cos_slow_x | 0.1957 | 0.2622 | -0.279/0.282/0.427 |  |
| lm_block blocks 0-1 | active_chunks_chunkidx_ge_1 | cos_slow_fast | 0.2397 | 0.5910 | -0.680/0.376/0.903 |  |
| lm_block blocks 0-1 | active_chunks_chunkidx_ge_1 | cos_fast_slow_out | 0.2829 | 0.8272 | -0.965/0.834/0.992 |  |
| recall_far answers | all_tokens | gate | 0.5086 | 0.0011 | 0.507/0.509/0.510 | 0.5:1.000, 0.9:0.000 |
| recall_far answers | all_tokens | r_fast_norm | 0.4224 | 0.0971 | 0.268/0.463/0.508 |  |
| recall_far answers | all_tokens | r_slow_norm | 0.5086 | 0.0011 | 0.507/0.509/0.510 |  |
| recall_far answers | all_tokens | total_r_norm | 0.7135 | 0.1918 | 0.444/0.742/0.952 |  |
| recall_far answers | all_tokens | ratio | 0.0289 | 0.0166 | 0.008/0.027/0.052 | 0.05:0.132, 0.1:0.000, 0.25:0.000 |
| recall_far answers | all_tokens | x_norm | 15.6390 | 3.5842 | 11.077/15.502/20.341 |  |
| recall_far answers | all_tokens | out_total_norm | 0.4297 | 0.2231 | 0.134/0.425/0.744 |  |
| recall_far answers | all_tokens | out_fast_norm | 0.2375 | 0.1095 | 0.089/0.245/0.376 |  |
| recall_far answers | all_tokens | out_slow_norm | 0.3360 | 0.0887 | 0.179/0.374/0.419 |  |
| recall_far answers | all_tokens | cos_out_x | 0.1304 | 0.2333 | -0.218/0.178/0.384 |  |
| recall_far answers | all_tokens | cos_slow_x | 0.1438 | 0.2361 | -0.227/0.189/0.393 |  |
| recall_far answers | all_tokens | cos_slow_fast | 0.2081 | 0.5135 | -0.555/0.302/0.834 |  |
| recall_far answers | all_tokens | cos_fast_slow_out | 0.2085 | 0.8103 | -0.943/0.679/0.985 |  |
| recall_far all tokens | all_tokens | gate | 0.3964 | 0.2102 | 0.000/0.507/0.509 | 0.5:0.781, 0.9:0.000 |
| recall_far all tokens | all_tokens | r_fast_norm | 0.3011 | 0.1814 | 0.000/0.359/0.492 |  |
| recall_far all tokens | all_tokens | r_slow_norm | 0.3964 | 0.2102 | 0.000/0.507/0.509 |  |
| recall_far all tokens | all_tokens | total_r_norm | 0.5337 | 0.3271 | 0.000/0.604/0.922 |  |
| recall_far all tokens | all_tokens | ratio | 0.0235 | 0.0196 | 0.000/0.021/0.051 | 0.05:0.106, 0.1:0.000, 0.25:0.000 |
| recall_far all tokens | all_tokens | x_norm | 14.6240 | 3.0095 | 10.777/14.491/18.528 |  |
| recall_far all tokens | all_tokens | out_total_norm | 0.3302 | 0.2616 | 0.000/0.307/0.722 |  |
| recall_far all tokens | all_tokens | out_fast_norm | 0.1735 | 0.1374 | 0.000/0.153/0.375 |  |
| recall_far all tokens | all_tokens | out_slow_norm | 0.2582 | 0.1594 | 0.000/0.327/0.416 |  |
| recall_far all tokens | all_tokens | cos_out_x | 0.1330 | 0.2195 | -0.175/0.163/0.392 |  |
| recall_far all tokens | all_tokens | cos_slow_x | 0.1210 | 0.2369 | -0.239/0.161/0.393 |  |
| recall_far all tokens | all_tokens | cos_slow_fast | 0.1532 | 0.4490 | -0.468/0.024/0.793 |  |
| recall_far all tokens | all_tokens | cos_fast_slow_out | 0.1645 | 0.7064 | -0.921/0.000/0.980 |  |
| recall_far all tokens | active_chunks_chunkidx_ge_1 | gate | 0.5067 | 0.0242 | 0.507/0.508/0.510 | 0.5:0.998, 0.9:0.000 |
| recall_far all tokens | active_chunks_chunkidx_ge_1 | r_fast_norm | 0.3849 | 0.0991 | 0.239/0.404/0.497 |  |
| recall_far all tokens | active_chunks_chunkidx_ge_1 | r_slow_norm | 0.5067 | 0.0242 | 0.507/0.508/0.510 |  |
| recall_far all tokens | active_chunks_chunkidx_ge_1 | total_r_norm | 0.6821 | 0.1885 | 0.442/0.678/0.937 |  |
| recall_far all tokens | active_chunks_chunkidx_ge_1 | ratio | 0.0301 | 0.0171 | 0.009/0.028/0.054 | 0.05:0.135, 0.1:0.000, 0.25:0.000 |
| recall_far all tokens | active_chunks_chunkidx_ge_1 | x_norm | 14.6459 | 3.0200 | 10.784/14.519/18.569 |  |
| recall_far all tokens | active_chunks_chunkidx_ge_1 | out_total_norm | 0.4221 | 0.2206 | 0.138/0.408/0.745 |  |
| recall_far all tokens | active_chunks_chunkidx_ge_1 | out_fast_norm | 0.2217 | 0.1159 | 0.073/0.216/0.385 |  |
| recall_far all tokens | active_chunks_chunkidx_ge_1 | out_slow_norm | 0.3300 | 0.0938 | 0.166/0.368/0.418 |  |
| recall_far all tokens | active_chunks_chunkidx_ge_1 | cos_out_x | 0.1700 | 0.2352 | -0.223/0.236/0.405 |  |
| recall_far all tokens | active_chunks_chunkidx_ge_1 | cos_slow_x | 0.1547 | 0.2579 | -0.282/0.240/0.405 |  |
| recall_far all tokens | active_chunks_chunkidx_ge_1 | cos_slow_fast | 0.1958 | 0.4994 | -0.548/0.253/0.826 |  |
| recall_far all tokens | active_chunks_chunkidx_ge_1 | cos_fast_slow_out | 0.2102 | 0.7926 | -0.942/0.622/0.984 |  |

Logit decomposition (lm_block block 0, 8,192 tokens; learned α=1 vs readout-off α=0, same state): mean |Δlogit|=11.7926 vs mean |logit_off|=231.2136 (ratio 0.0510); top-1 agreement on/off=0.9414; mean ΔNLL(on−off)=+0.00444, median +0.00264; frac tokens hurt=0.5271, helps=0.4417; mean KL(off→on)=0.00666; gold top-1 on/off 1264/1275.
Recall logit decomposition (first 20 recall_far tasks, scored answer tokens): n=28, mean ΔNLL(on−off)=+0.03104, frac hurt=0.714, frac helps=0.286, gold top-1 on/off 0/0.

**`e8-capture-off`** — per-token distributions (active chunks = chunk index ≥ 1; all tokens include chunk 0 where gate=0):

| probe | scope | field | mean | sd | q10/q50/q90 | frac > threshold |
|---|---|---|---|---|---|---|
| lm_block blocks 0-1 | all_tokens | gate | 0.4911 | 0.0882 | 0.506/0.507/0.508 | 0.5:0.969, 0.9:0.000 |
| lm_block blocks 0-1 | all_tokens | r_fast_norm | 0.3674 | 0.1126 | 0.225/0.392/0.485 |  |
| lm_block blocks 0-1 | all_tokens | r_slow_norm | 0.0000 | 0.0000 | 0.000/0.000/0.000 |  |
| lm_block blocks 0-1 | all_tokens | total_r_norm | 0.3674 | 0.1126 | 0.225/0.392/0.485 |  |
| lm_block blocks 0-1 | all_tokens | ratio | 0.0138 | 0.0083 | 0.004/0.013/0.025 | 0.05:0.000, 0.1:0.000, 0.25:0.000 |
| lm_block blocks 0-1 | all_tokens | x_norm | 14.4979 | 2.7707 | 10.993/14.345/17.966 |  |
| lm_block blocks 0-1 | all_tokens | out_total_norm | 0.1934 | 0.1079 | 0.063/0.178/0.343 |  |
| lm_block blocks 0-1 | all_tokens | out_fast_norm | 0.1934 | 0.1079 | 0.063/0.178/0.343 |  |
| lm_block blocks 0-1 | all_tokens | out_slow_norm | 0.0000 | 0.0000 | 0.000/0.000/0.000 |  |
| lm_block blocks 0-1 | all_tokens | cos_out_x | 0.1316 | 0.2887 | -0.324/0.211/0.455 |  |
| lm_block blocks 0-1 | all_tokens | cos_slow_x | 0.0000 | 0.0000 | 0.000/0.000/0.000 |  |
| lm_block blocks 0-1 | all_tokens | cos_slow_fast | 0.0000 | 0.0000 | 0.000/0.000/0.000 |  |
| lm_block blocks 0-1 | all_tokens | cos_fast_slow_out | 0.0000 | 0.0000 | 0.000/0.000/0.000 |  |
| lm_block blocks 0-1 | active_chunks_chunkidx_ge_1 | gate | 0.5070 | 0.0010 | 0.506/0.507/0.509 | 0.5:1.000, 0.9:0.000 |
| lm_block blocks 0-1 | active_chunks_chunkidx_ge_1 | r_fast_norm | 0.3793 | 0.0927 | 0.240/0.397/0.486 |  |
| lm_block blocks 0-1 | active_chunks_chunkidx_ge_1 | r_slow_norm | 0.0000 | 0.0000 | 0.000/0.000/0.000 |  |
| lm_block blocks 0-1 | active_chunks_chunkidx_ge_1 | total_r_norm | 0.3793 | 0.0927 | 0.240/0.397/0.486 |  |
| lm_block blocks 0-1 | active_chunks_chunkidx_ge_1 | ratio | 0.0143 | 0.0081 | 0.005/0.013/0.025 | 0.05:0.000, 0.1:0.000, 0.25:0.000 |
| lm_block blocks 0-1 | active_chunks_chunkidx_ge_1 | x_norm | 14.4903 | 2.7676 | 10.981/14.339/17.952 |  |
| lm_block blocks 0-1 | active_chunks_chunkidx_ge_1 | out_total_norm | 0.1997 | 0.1038 | 0.070/0.187/0.344 |  |
| lm_block blocks 0-1 | active_chunks_chunkidx_ge_1 | out_fast_norm | 0.1997 | 0.1038 | 0.070/0.187/0.344 |  |
| lm_block blocks 0-1 | active_chunks_chunkidx_ge_1 | out_slow_norm | 0.0000 | 0.0000 | 0.000/0.000/0.000 |  |
| lm_block blocks 0-1 | active_chunks_chunkidx_ge_1 | cos_out_x | 0.1358 | 0.2923 | -0.328/0.225/0.458 |  |
| lm_block blocks 0-1 | active_chunks_chunkidx_ge_1 | cos_slow_x | 0.0000 | 0.0000 | 0.000/0.000/0.000 |  |
| lm_block blocks 0-1 | active_chunks_chunkidx_ge_1 | cos_slow_fast | 0.0000 | 0.0000 | 0.000/0.000/0.000 |  |
| lm_block blocks 0-1 | active_chunks_chunkidx_ge_1 | cos_fast_slow_out | 0.0000 | 0.0000 | 0.000/0.000/0.000 |  |
| recall_far answers | all_tokens | gate | 0.5076 | 0.0011 | 0.506/0.508/0.509 | 0.5:1.000, 0.9:0.000 |
| recall_far answers | all_tokens | r_fast_norm | 0.4206 | 0.0958 | 0.271/0.456/0.507 |  |
| recall_far answers | all_tokens | r_slow_norm | 0.0000 | 0.0000 | 0.000/0.000/0.000 |  |
| recall_far answers | all_tokens | total_r_norm | 0.4206 | 0.0958 | 0.271/0.456/0.507 |  |
| recall_far answers | all_tokens | ratio | 0.0146 | 0.0076 | 0.005/0.014/0.024 | 0.05:0.000, 0.1:0.000, 0.25:0.000 |
| recall_far answers | all_tokens | x_norm | 15.7074 | 3.5616 | 11.095/15.582/20.352 |  |
| recall_far answers | all_tokens | out_total_norm | 0.2169 | 0.0947 | 0.079/0.223/0.341 |  |
| recall_far answers | all_tokens | out_fast_norm | 0.2169 | 0.0947 | 0.079/0.223/0.341 |  |
| recall_far answers | all_tokens | out_slow_norm | 0.0000 | 0.0000 | 0.000/0.000/0.000 |  |
| recall_far answers | all_tokens | cos_out_x | 0.1070 | 0.2671 | -0.275/0.174/0.425 |  |
| recall_far answers | all_tokens | cos_slow_x | 0.0000 | 0.0000 | 0.000/0.000/0.000 |  |
| recall_far answers | all_tokens | cos_slow_fast | 0.0000 | 0.0000 | 0.000/0.000/0.000 |  |
| recall_far answers | all_tokens | cos_fast_slow_out | 0.0000 | 0.0000 | 0.000/0.000/0.000 |  |
| recall_far all tokens | all_tokens | gate | 0.3957 | 0.2098 | 0.000/0.506/0.508 | 0.5:0.781, 0.9:0.000 |
| recall_far all tokens | all_tokens | r_fast_norm | 0.3031 | 0.1796 | 0.000/0.367/0.486 |  |
| recall_far all tokens | all_tokens | r_slow_norm | 0.0000 | 0.0000 | 0.000/0.000/0.000 |  |
| recall_far all tokens | all_tokens | total_r_norm | 0.3031 | 0.1796 | 0.000/0.367/0.486 |  |
| recall_far all tokens | all_tokens | ratio | 0.0113 | 0.0093 | 0.000/0.010/0.024 | 0.05:0.000, 0.1:0.000, 0.25:0.000 |
| recall_far all tokens | all_tokens | x_norm | 14.7011 | 3.0116 | 10.843/14.574/18.618 |  |
| recall_far all tokens | all_tokens | out_total_norm | 0.1590 | 0.1220 | 0.000/0.146/0.334 |  |
| recall_far all tokens | all_tokens | out_fast_norm | 0.1590 | 0.1220 | 0.000/0.146/0.334 |  |
| recall_far all tokens | all_tokens | out_slow_norm | 0.0000 | 0.0000 | 0.000/0.000/0.000 |  |
| recall_far all tokens | all_tokens | cos_out_x | 0.1036 | 0.2505 | -0.269/0.084/0.424 |  |
| recall_far all tokens | all_tokens | cos_slow_x | 0.0000 | 0.0000 | 0.000/0.000/0.000 |  |
| recall_far all tokens | all_tokens | cos_slow_fast | 0.0000 | 0.0000 | 0.000/0.000/0.000 |  |
| recall_far all tokens | all_tokens | cos_fast_slow_out | 0.0000 | 0.0000 | 0.000/0.000/0.000 |  |
| recall_far all tokens | active_chunks_chunkidx_ge_1 | gate | 0.5057 | 0.0241 | 0.506/0.507/0.508 | 0.5:0.998, 0.9:0.000 |
| recall_far all tokens | active_chunks_chunkidx_ge_1 | r_fast_norm | 0.3874 | 0.0924 | 0.251/0.408/0.493 |  |
| recall_far all tokens | active_chunks_chunkidx_ge_1 | r_slow_norm | 0.0000 | 0.0000 | 0.000/0.000/0.000 |  |
| recall_far all tokens | active_chunks_chunkidx_ge_1 | total_r_norm | 0.3874 | 0.0924 | 0.251/0.408/0.493 |  |
| recall_far all tokens | active_chunks_chunkidx_ge_1 | ratio | 0.0144 | 0.0080 | 0.005/0.013/0.026 | 0.05:0.000, 0.1:0.000, 0.25:0.000 |
| recall_far all tokens | active_chunks_chunkidx_ge_1 | x_norm | 14.7234 | 3.0220 | 10.852/14.599/18.655 |  |
| recall_far all tokens | active_chunks_chunkidx_ge_1 | out_total_norm | 0.2032 | 0.1001 | 0.074/0.200/0.342 |  |
| recall_far all tokens | active_chunks_chunkidx_ge_1 | out_fast_norm | 0.2032 | 0.1001 | 0.074/0.200/0.342 |  |
| recall_far all tokens | active_chunks_chunkidx_ge_1 | out_slow_norm | 0.0000 | 0.0000 | 0.000/0.000/0.000 |  |
| recall_far all tokens | active_chunks_chunkidx_ge_1 | cos_out_x | 0.1324 | 0.2764 | -0.305/0.207/0.440 |  |
| recall_far all tokens | active_chunks_chunkidx_ge_1 | cos_slow_x | 0.0000 | 0.0000 | 0.000/0.000/0.000 |  |
| recall_far all tokens | active_chunks_chunkidx_ge_1 | cos_slow_fast | 0.0000 | 0.0000 | 0.000/0.000/0.000 |  |
| recall_far all tokens | active_chunks_chunkidx_ge_1 | cos_fast_slow_out | 0.0000 | 0.0000 | 0.000/0.000/0.000 |  |

Logit decomposition (lm_block block 0, 8,192 tokens; learned α=1 vs readout-off α=0, same state): mean |Δlogit|=4.4660 vs mean |logit_off|=231.3012 (ratio 0.0193); top-1 agreement on/off=0.9789; mean ΔNLL(on−off)=+0.00095, median +0.00000; frac tokens hurt=0.4994, helps=0.4694; mean KL(off→on)=0.00106; gold top-1 on/off 1273/1277.
Recall logit decomposition (first 20 recall_far tasks, scored answer tokens): n=28, mean ΔNLL(on−off)=+0.00830, frac hurt=0.571, frac helps=0.429, gold top-1 on/off 0/0.

Fast activation synthesis (diagnostic only): on active chunks (chunk index ≥ 1) the content gate is effectively a **constant** at fast (capture mean/sd 0.5079/0.0010, capture-off 0.5070/0.0010; q10–q90 0.507–0.510) — the gate MLP does not content-select at 300 steps. The capture readout is a sizeable fraction of the hidden norm at fast (‖out‖/‖x‖ mean 0.0356, q90 0.060; capture-off 0.0143, q90 0.025) and is only weakly aligned with the residual (cos(out,x) mean 0.214; slow component cos(slow,x) 0.196; cos slow-vs-fast read directions 0.24, vs 0.83 tail in the full 140M training log). On `recall_far` answer tokens the capture readout ratio is 0.029 (q90 0.052) and the first-20-task logit decomposition is negative on 71% of scored tokens (ΔNLL +0.031 mean, gold top-1 0/0 on/off). `recall_near` (all 87 tasks) and `cloze_mc` are single-chunk (<256) so the bank is empty and every readout statistic is identically 0 — the fast no-harm families cannot see the readout at all.

### 3.4 Weight / init inspection (fast checkpoints; init = fresh model at seed 20261224)

| arm | key | init norm | final norm | ratio | slow_scale init→final |
|---|---|---|---|---|---|
| `e8-capture` | `engram.w_out.weight` | 1.5601 | 1.8783 | 1.204 |  |
| `e8-capture` | `engram.gate_mlp.0.weight` | 0.2557 | 0.2797 | 1.094 |  |
| `e8-capture` | `engram.gate_mlp.2.weight` | 0.0718 | 0.1030 | 1.435 |  |
| `e8-capture` | `engram.cleanup.weight` | 3.6010 | 3.6568 | 1.015 |  |
| `e8-capture` | `engram.w_k.weight` | 8.8791 | 8.8834 | 1.000 |  |
| `e8-capture` | `engram.w_v.weight` | 3.1645 | 3.2434 | 1.025 |  |
| `e8-capture` | `engram.ln_k.weight` | 19.5959 | 19.4318 | 0.992 |  |
| `e8-capture` | `engram.ln_v.weight` | 19.5959 | 19.4253 | 0.991 |  |
| `e8-capture` | `engram.slow_w1` | 2.2645 | 2.2645 | 1.000 |  |
| `e8-capture` | `engram.slow_scale` | 0.1000 | 0.1000 | 1.000 | 0.1000 → 0.1000 |
| `e8-capture-off` | `engram.w_out.weight` | 1.5601 | 1.8614 | 1.193 |  |
| `e8-capture-off` | `engram.gate_mlp.0.weight` | 0.2557 | 0.2791 | 1.091 |  |
| `e8-capture-off` | `engram.gate_mlp.2.weight` | 0.0718 | 0.0997 | 1.389 |  |
| `e8-capture-off` | `engram.cleanup.weight` | 3.6010 | 3.6717 | 1.020 |  |
| `e8-capture-off` | `engram.w_k.weight` | 8.8791 | 8.9011 | 1.002 |  |
| `e8-capture-off` | `engram.w_v.weight` | 3.1645 | 3.2425 | 1.025 |  |
| `e8-capture-off` | `engram.ln_k.weight` | 19.5959 | 19.4354 | 0.992 |  |
| `e8-capture-off` | `engram.ln_v.weight` | 19.5959 | 19.4243 | 0.991 |  |
| `e8-capture-off` | `engram.slow_w1` | 2.2645 | 2.2645 | 1.000 |  |
| `e8-capture-off` | `engram.slow_scale` | 0.1000 | 0.1000 | 1.000 | 0.1000 → 0.1000 |

## 4. Hypothesis ranking (pre-registered rubric)

| rank | hypothesis | status | evidence for | evidence against |
|---|---|---|---|---|
| 1 | **H1** inference-time readout amplitude / interference | **SUPPORTED** | full: capture H_total=+0.05337, capture-off H_total=+0.05007; all readout off restores plain-level BPB: capture@gateoff -0.00027 (block CI -0.00125..+0.00072), capture-off@gateoff -0.00138. fast: capture total-alpha subset BPB 2.23799 at alpha=0.0 -> 2.23989 at alpha=1.0 vs plain 2.23788; harm nondecreasing in alpha=True. | H1 alone is incomplete: fast diagnostics show the content gate is effectively a constant (~0.507 on active chunks, sd 0.001) and the readout direction is only mildly aligned with the LM residual, so direction/gate properties matter (H2); removal contributions overlap superadditively (interaction +0.02029). Fast evidence is diagnostic only. |
| 2 | **H2** gate/readout misalignment (direction not aligned with LM residual) | **SUPPORTED** | fast lm_block ||out||/||x|| mean=0.0345, q90=0.0595; cos(out,x) mean on active chunks=0.2139; gate all-token mean=0.4920, sd=0.0884; gate on active chunks mean=0.5079, sd=0.0010, q10/q50/q90=0.507/0.508/0.510 - the content gate is near-constant (~0.507), i.e. not content-selective; fast lm_block logit decomp: mean dNLL(on-off)=+0.00444, frac tokens hurt=0.527, top1 agreement on/off=0.941, ||dlogit||/||logit||=0.051; full train slow_dir_r_cos: step-1 0.071 -> step-34179 0.719 (slow direction aligns with the fast bank read direction, not with the LM residual) | cos(out,x)/directions are measured on 300-step fast checkpoints only (**FAST_DIAGNOSTIC_NOT_SEMANTIC_EVIDENCE**) and the full model has no activation data; a high/large alignment metric would need the full checkpoint. |
| 3 | **H4** optimization/init (readout active from step 0, no zero-init/warmup) | **SUPPORTED** | full train step-1: read_gate=0.5004, slow_w2_norm=1.174, read_r_norm=0.3795, n_captures=2.4 (readout active from the first logged step, gate already ~0.5); w_out norm 1.5601 -> 4.4586 (growth 2.86x); gate_mlp.2 growth 2.74x; slow_scale constant at 0.1 (unused scalar in forward). fast ckpt weights: w_out init norm=1.5601 (zero-init=False), final at 300 steps=1.8783. | w_out growth is moderate (~3x) and the readout is still the same object that has zero recall utility (H5); init alone is a contributor, not the source of the task-signal failure. |
| 4 | **H5** task/signal mismatch (bank captures carry no language/recall utility) | **SUPPORTED** | full recall_far: capture 17/232, capture-off 15/232, plain 19/232; readout-off plugs: capture@gateoff 21/232 (learned 17, n10=5, n01=1, p=0.219), capture-off@gateoff 21/232 (learned 15, n10=6, n01=0, p=0.0312) - turning the readout OFF increases recall_far in both arms (no recall utility of the readout). bank content: n_captures constant at 2.4/step all run; bank_active 15.8/32; 306 writes/step with 297.4 overwrites and 0 drops; write_novelty 0.195; bank_key_pair_cos 0.217 - a dense local bigram store overwriting its 32 slots, not a long-range recall store. full recall family R-A capture vs capture-off: +0.86 pp, CI [-1.29, +3.02], McNemar p=0.6875, not cleared; capture vs plain -0.86 pp, not cleared. | Recall_far is near floor for all arms (15-21/232); the task may simply be too hard at this scale/budget, so 'no utility' is a statement about the E8 testbed, not proof that no engram of this family can ever help recall. |
| 5 | **H3** training-time co-adaptation / trunk drift | **CONTRADICTED** | full readout-off trunk vs plain: capture@gateoff -0.00027 BPB (CI -0.00125..+0.00072), capture-off@gateoff -0.00138 BPB (CI -0.00280..-0.00001); val NLL (fresh single chunk = trunk only) capture -0.00101, capture-off -0.00721 vs plain; training NTP gap (measure NTP windows with fresh_no_read=True = trunk only) capture final +0.0108 BPB tail-mean +0.0003, capture-off final +0.0037 tail-mean -0.0008 | Trunk-language learning is intact (|trunk diff| < 0.01 BPB, val NLL within +/-0.008 of plain); the harm is only present when the learned readout is active at inference. The same fast-only readout is more harmful in capture-off (+0.05007) than in capture (+0.01568), which is a readout co-adaptation difference, not a collapsed trunk. |

## 5. Intervention decision (pre-registered)

- reading: **`INTEGRATION_HARM_NO_CHEAP_FIX`**
- justified new arms: []; rental bundle prepared: False
- rationale: Recommend closing the E3c-language branch. The +0.053 BPB harm is an inference-time additive readout perturbation (gateoff/stateoff restore plain-level BPB; trunk NLL is intact), caused jointly by the fast content-gated bank readout and the stop-grad slow readout (both individually harmful, superadditive when combined) and NOT by a collapsed LM trunk. Turning the readout off raises recall_far (capture 17 -> 21/232, capture-off 15 -> 21/232): the active readout has negative utility on both language and recall. The fast checkpoint alpha sweep confirms the mechanism is amplitude-additive (harm monotone in alpha, removed at alpha<=0.3) but the fast model's harm is only +0.002 BPB and its recall is 8/232 for every alpha, so it cannot test a fix; the full harm is 27x larger and no full checkpoint exists for weight surgery. Candidate integration-only factors considered from the closed pre-registered list (I-a constant readout scale, I-b readout warmup schedule, I-c zero-init w_out, I-d write/capture boundary gating) all act on the amplitude/timing of the same readout (or bank write content) that has no recall utility: the pre-registered success criterion requires BOTH language non-inferiority AND a capture-vs-capture-off recall_far gain, and the full 140M run already failed to show any capture-vs-capture-off gain (R-A +0.86 pp, p=0.6875; readout-off recall 21 >= readout-on 15-17). Scaling the readout down trivially reduces to the readout-off condition whose recall ties plain/off plugs (expected reading INTEGRATION_HARM_REMOVED_NO_UTILITY, not a success). No new arm or rental bundle is justified; the worker does not rent or train locally.

Success/falsification rule (registered in advance): a fix must, at the full 140M budget, remove language harm (`lm_block` BPB non-inferior to plain at +0.02 margin, no cloze/recall_near harm) AND show a capture-vs-capture-off `recall_far` gain (CIs exclude 0, Holm McNemar p<.05, ≥5% floor). At fast (300 steps) all arms tie at 8/232 recall_far and language harm is +0.0023 BPB, so the local fast gate is not meaningful for intervention efficacy; no local training was run. Honest negative accepted.

## 6. Artifacts, audit, commands

- `plastic_8k_2l_e8b.py` — `decompose`, `trainlogs`, `alpha`, `summarize`, `audit`, `sanity`
- `configs/plastic_8k_2l_e8b.json` — pre-registered hashes/grids/subset/rules
- `runs/plastic_8k_2l_e8b/{decompose.json, trainlogs.json, alpha_sweep.json, diagnostics.json, alpha/<arm>.json, audit.json, sanity.json}`
- tests: `tests/test_plastic_8k_2l_e8b.py`; audit all_ok: True

