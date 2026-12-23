# Open-vocab reranker v3 — representation-aware verifier + compute/accuracy Pareto (card t_96392e00)

- Frozen suite v1 sha256 `d427378d7d3525d5145d4fb91984acab7837e7a4a6f578b94b44c7b19ce0195c` (unchanged=True); cortex sha256 `9ccb5a81e314582152def9ac11abdd6d3d719d9ac2f2a2698d720cd0d9b578c8` (unchanged=True); retention Δval NLL = 0 (cortex frozen).
- Train-only data: 300 train / 0 val items from `corpus_v2/v2_16k/train.bin`; surface features + candidate pools reused unchanged from reranker v2.
- Model selection: train-only full-pool gate-cal listwise NLL (val-split train.bin items).
- Stats convention: paired book-cluster bootstrap CI + exact two-sided McNemar (task-level CI, exact cluster sign-flip p and per-book table in results JSON), Holm within the pre-registered family.

## Models (all < 1M params)

| model | params | best epoch | train gate-cal top1 | notes |
|---|---|---|---|---|
| repr_linear_s20261223 | 67 | 59 | 18/86 | surface60 + 6 repr scalars, linear |
| repr_mlp_s20261223 | 4353 | 29 | 18/86 | same 66 features, MLP 64 GELU |
| crossattn32_s20261223 | 76355 | 23 | 16/86 | cross-attn over prompt H (d_r=32) + prompt pooling + surface encoder |
| repr_mlp_s20261224 | 4353 | 30 | 18/86 | same 66 features, MLP 64 GELU |
| repr_mlp_s20261225 | 4353 | 28 | 21/86 | same 66 features, MLP 64 GELU |
| crossattn64_s20261223 | 152515 | 23 | 17/86 | cross-attn over prompt H (d_r=64) + prompt pooling + surface encoder |
| crossattn128_s20261223 | 304835 | 20 | 15/86 | cross-attn over prompt H (d_r=128) + prompt pooling + surface encoder |

## Frozen v1 cloze_open (primary)

| condition | k/n | acc | first-tok | NLL/tok | ΔNLL CI | McNemar p | cluster CI pp | gate |
|---|---|---|---|---|---|---|---|---|
| base_lm_within_cands | 4/144 | 0.0278 | 4/144 | 6.4413 | [0.02, 0.0266] | 1.0 | [0.0, 0.0] | 144 |
| crossattn128_s20261223 | 13/144 | 0.0903 | 13/144 | 5.6303 | [-1.0521, -0.4945] | 0.022461 | [2.778, 9.722] | 144 |
| crossattn128_s20261223_ungated | 13/144 | 0.0903 | 13/144 | 5.6303 | [-1.0521, -0.4945] | 0.022461 | [2.778, 9.722] | 144 |
| crossattn32_s20261223 | 13/144 | 0.0903 | 13/144 | 5.7912 | [-0.8523, -0.3655] | 0.003906 | [2.778, 9.028] | 144 |
| crossattn32_s20261223_ungated | 13/144 | 0.0903 | 13/144 | 5.7912 | [-0.8523, -0.3655] | 0.003906 | [2.778, 9.028] | 144 |
| crossattn64_s20261223 | 13/144 | 0.0903 | 13/144 | 5.7006 | [-0.9502, -0.4507] | 0.011719 | [2.778, 9.028] | 144 |
| crossattn64_s20261223_ungated | 13/144 | 0.0903 | 13/144 | 5.7006 | [-0.9502, -0.4507] | 0.011719 | [2.778, 9.028] | 144 |
| ctrl_knn_swap_in_store | 65/144 | 0.4514 | 67/144 | 3.0815 | [-3.5333, -3.1022] | 0.0 | [40.278, 44.444] | 144 |
| ctrl_knn_swap_in_store_ungated | 65/144 | 0.4514 | 67/144 | 3.0815 | [-3.5333, -3.1022] | 0.0 | [40.278, 44.444] | 144 |
| ctrl_knn_swap_lobo | 14/144 | 0.0972 | 14/144 | 5.6016 | [-1.084, -0.5299] | 0.021271 | [3.472, 9.722] | 144 |
| ctrl_knn_swap_lobo_ungated | 14/144 | 0.0972 | 14/144 | 5.6016 | [-1.084, -0.5299] | 0.021271 | [3.472, 9.722] | 144 |
| ctrl_knn_swap_wrong_book | 13/144 | 0.0903 | 13/144 | 5.6046 | [-1.078, -0.558] | 0.035156 | [2.778, 9.028] | 144 |
| ctrl_knn_swap_wrong_book_ungated | 13/144 | 0.0903 | 13/144 | 5.6046 | [-1.078, -0.558] | 0.035156 | [2.778, 9.028] | 144 |
| ctrl_null_untrained | 0/144 | 0.0000 | 0/144 | 7.7464 | [0.9806, 1.6897] | 0.125 | [-5.556, 0.0] | 144 |
| ctrl_null_untrained_ungated | 0/144 | 0.0000 | 0/144 | 7.7464 | [0.9806, 1.6897] | 0.125 | [-5.556, 0.0] | 144 |
| ctrl_shuffled_repr | 1/144 | 0.0069 | 1/144 | 5.9712 | [-0.7195, -0.1766] | 0.375 | [-5.556, 1.389] | 144 |
| ctrl_shuffled_repr_ungated | 1/144 | 0.0069 | 1/144 | 5.9712 | [-0.7195, -0.1766] | 0.375 | [-5.556, 1.389] | 144 |
| ctrl_shuffled_surface | 1/144 | 0.0069 | 1/144 | 10.4058 | [3.3265, 4.5551] | 0.375 | [-4.861, 0.0] | 144 |
| ctrl_shuffled_surface_ungated | 1/144 | 0.0069 | 1/144 | 10.4058 | [3.3265, 4.5551] | 0.375 | [-4.861, 0.0] | 144 |
| ctrl_wrong_prompt_h | 6/144 | 0.0417 | 6/144 | 5.9376 | [-0.679, -0.2971] | 0.753906 | [0.0, 2.778] | 144 |
| ctrl_wrong_prompt_h_ungated | 6/144 | 0.0417 | 6/144 | 5.9376 | [-0.679, -0.2971] | 0.753906 | [0.0, 2.778] | 144 |
| repr_linear_s20261223 | 13/144 | 0.0903 | 13/144 | 5.6095 | [-1.0164, -0.5855] | 0.022461 | [2.778, 9.028] | 144 |
| repr_linear_s20261223_ungated | 13/144 | 0.0903 | 13/144 | 5.6095 | [-1.0164, -0.5855] | 0.022461 | [2.778, 9.028] | 144 |
| repr_mlp_s20261223 | 16/144 | 0.1111 | 16/144 | 5.5858 | [-1.1151, -0.539] | 0.004181 | [5.556, 11.806] | 144 |
| repr_mlp_s20261223_ungated | 16/144 | 0.1111 | 16/144 | 5.5858 | [-1.1151, -0.539] | 0.004181 | [5.556, 11.806] | 144 |
| repr_mlp_s20261224 | 16/144 | 0.1111 | 16/144 | 5.631 | [-1.0903, -0.4756] | 0.004181 | [5.556, 11.806] | 144 |
| repr_mlp_s20261224_ungated | 16/144 | 0.1111 | 16/144 | 5.631 | [-1.0903, -0.4756] | 0.004181 | [5.556, 11.806] | 144 |
| repr_mlp_s20261225 | 16/144 | 0.1111 | 16/144 | 5.6005 | [-1.1143, -0.5076] | 0.004181 | [5.556, 11.806] | 144 |
| repr_mlp_s20261225_ungated | 16/144 | 0.1111 | 16/144 | 5.6005 | [-1.1143, -0.5076] | 0.004181 | [5.556, 11.806] | 144 |
| repr_mlp_seedavg3 | 16/144 | 0.1111 | 16/144 | 6.4454 | [-0.1501, 0.192] | 0.004181 | [5.556, 11.806] | 144 |
| repr_mlp_seedavg3_ungated | 16/144 | 0.1111 | 16/144 | 6.4454 | [-0.1501, 0.192] | 0.004181 | [5.556, 11.806] | 144 |
| v2_surface_logistic | 15/144 | 0.1042 | 15/144 | 5.7254 | [-0.838, -0.5379] | 0.007385 | [4.167, 11.111] | 144 |
| v2_surface_logistic_ungated | 15/144 | 0.1042 | 15/144 | 5.7254 | [-0.838, -0.5379] | 0.007385 | [4.167, 11.111] | 144 |
| v2_surface_mlp64 | 14/144 | 0.0972 | 14/144 | 5.6392 | [-0.977, -0.5778] | 0.006348 | [3.472, 10.417] | 144 |
| v2_surface_mlp64_ungated | 14/144 | 0.0972 | 14/144 | 5.6392 | [-0.977, -0.5778] | 0.006348 | [3.472, 10.417] | 144 |

## Per-length / frequency splits (primary)

- one-token: ungated {'n': 114, 'span_k': 16, 'span_acc': 0.1404, 'first_k': 16, 'first_acc': 0.1404} vs base {'n': 114, 'span_k': 4}; gated {'n': 114, 'span_k': 16, 'span_acc': 0.1404, 'first_k': 16, 'first_acc': 0.1404}
- multi-token (2–3): ungated {'n': 30, 'span_k': 0, 'span_acc': 0.0, 'first_k': 0, 'first_acc': 0.0} vs base {'n': 30, 'span_k': 0}; gated {'n': 30, 'span_k': 0, 'span_acc': 0.0, 'first_k': 0, 'first_acc': 0.0}
- candidate coverage: span-exact 118/144 (multi-token 8/30); first-token 138/144
- freq quartiles: {"1": {"n": 37, "rerank_span_k": 0, "rerank_span_acc": 0.0, "base_span_k": 0, "base_span_acc": 0.0, "candidate_ceiling_k": 30, "mean_nll": 7.3566, "mean_base_nll": 7.5717}, "2": {"n": 36, "rerank_span_k": 1, "rerank_span_acc": 0.0278, "base_span_k": 1, "base_span_acc": 0.0278, "candidate_ceiling_k": 31, "mean_nll": 6.0776, "mean_base_nll": 6.9282}, "3": {"n": 36, "rerank_span_k": 6, "rerank_span_acc": 0.1667, "base_span_k": 2, "base_span_acc": 0.0556, "candidate_ceiling_k": 29, "mean_nll": 5.0476, "mean_base_nll": 5.9115}, "4": {"n": 35, "rerank_span_k": 9, "rerank_span_acc": 0.2571, "base_span_k": 1, "base_span_acc": 0.0286, "candidate_ceiling_k": 28, "mean_nll": 3.7614, "mean_base_nll": 5.1936}}

## Secondary cloze_mc

| condition | k/n | acc | diff items | CI | McNemar p | gate rerank | ungated k |
|---|---|---|---|---|---|---|---|
| crossattn128_s20261223 | 104/144 | 0.7222 | 0 | [0.0, 0.0] | 1.0 | 0 | 100 |
| crossattn32_s20261223 | 104/144 | 0.7222 | 0 | [0.0, 0.0] | 1.0 | 0 | 99 |
| crossattn64_s20261223 | 104/144 | 0.7222 | 0 | [0.0, 0.0] | 1.0 | 0 | 99 |
| repr_linear_s20261223 | 104/144 | 0.7222 | 0 | [0.0, 0.0] | 1.0 | 0 | 100 |
| repr_mlp_s20261223 | 104/144 | 0.7222 | 0 | [0.0, 0.0] | 1.0 | 0 | 85 |
| repr_mlp_s20261224 | 104/144 | 0.7222 | 0 | [0.0, 0.0] | 1.0 | 0 | 86 |
| repr_mlp_s20261225 | 104/144 | 0.7222 | 0 | [0.0, 0.0] | 1.0 | 0 | 92 |
| v2_surface_mlp64 | 104/144 | 0.7222 | 0 | [0.0, 0.0] | 1.0 | 0 | 95 |
| v2_surface_logistic | 104/144 | 0.7222 | 0 | [0.0, 0.0] | 1.0 | 0 | 97 |
| repr_mlp_seedavg3 | 104/144 | 0.7222 | 0 | [0.0, 0.0] | 1.0 | 0 | 88 |

## Compute/accuracy Pareto (scope C)

| condition | params | cand scored/item | GPU s/item | k/144 | acc | NLL/tok | McNemar p |
|---|---|---|---|---|---|---|---|
| base_lm_frozen | 0 | 0.0 | 0.0 | 4 | 0.0278 | 6.4178 | None |
| v2_surface_logistic | 61 | 3466.1 | None | 15 | 0.1042 | 5.7254 | 0.007385 |
| v2_surface_mlp64 | 3969 | 3466.1 | None | 14 | 0.0972 | 5.6392 | 0.006348 |
| crossattn128_s20261223 | 304835 | 3466.1 | 23.13 | 13 | 0.0903 | 5.6303 | 0.022461 |
| crossattn32_s20261223 | 76355 | 3466.1 | 22.51 | 13 | 0.0903 | 5.7912 | 0.003906 |
| crossattn64_s20261223 | 152515 | 3466.1 | 22.8 | 13 | 0.0903 | 5.7006 | 0.011719 |
| repr_linear_s20261223 | 67 | 3466.1 | 10.68 | 13 | 0.0903 | 5.6095 | 0.022461 |
| repr_mlp_s20261223 | 4353 | 3466.1 | 11.26 | 16 | 0.1111 | 5.5858 | 0.004181 |
| repr_mlp_s20261224 | 4353 | 3466.1 | 11.25 | 16 | 0.1111 | 5.631 | 0.004181 |
| repr_mlp_s20261225 | 4353 | 3466.1 | 10.46 | 16 | 0.1111 | 5.6005 | 0.004181 |
| repr_mlp_seedavg3 | 4353 | 3466.1 | 45.6 | 16 | 0.1111 | 6.4454 | 0.004181 |

### Budget sweep (primary ungated, score only top-K candidates by LM prior)

| budget | cand scored | gold in budget | k/144 | acc | NLL/tok | est GPU ms/item |
|---|---|---|---|---|---|---|
| 10 | 10.0 | 24 | 14 | 0.0972 | 6.0675 | 0.03 |
| 25 | 25.0 | 43 | 16 | 0.1111 | 5.8401 | 0.09 |
| 50 | 50.0 | 56 | 16 | 0.1111 | 5.7085 | 0.17 |
| 100 | 100.0 | 68 | 16 | 0.1111 | 5.6123 | 0.34 |
| 250 | 250.0 | 83 | 16 | 0.1111 | 5.5362 | 0.86 |
| 750 | 750.0 | 103 | 16 | 0.1111 | 5.517 | 2.58 |
| 1500 | 1500.0 | 109 | 16 | 0.1111 | 5.5666 | 5.16 |
| None | 3466.1 | 118 | 16 | 0.1111 | 5.5858 | 11.93 |

- two-stage surface(top-K=100)→primary: k=16/144 acc=0.1111 NLL=5.5782 (candidates scored = 3,466 surface + 100 repr = ~3566/item; repr cost ~2.9% of full)

## Verdict (pre-registered bar)

- bar_met: **True**
- bar flags: {"a_top1_ci_lower_gt_0_and_mcnemar_holm_lt_05_ungated": true, "a_gated": true, "b_nll_ci_upper_lt_0_ungated": true, "c_content_specific_beats_controls_ungated": true, "d_mc_no_regression_gated": true, "e_retention_delta_le_0p02": true}
- primary ungated: {"k": 16, "n": 144, "acc": 0.1111, "nll": 5.5858, "top1_gain_pp": 8.33, "top1_gain_ci_pp": [5.556, 11.806], "mcnemar_p": 0.004181, "nll_gain_nats": 0.832, "nll_delta_ci": [-1.1151, -0.539]}
- primary gated: {"k": 16, "n": 144, "acc": 0.1111, "nll": 5.5858}
- MC gated: {"k": 104, "base_k": 104, "diff_items": 0, "mcnemar_p": 1.0, "ungated_k": 85}; MC ungated k=85
- controls separation: {"ctrl_shuffled_surface": {"primary_acc": 0.1111, "control_acc": 0.0069, "primary_minus_control_pp": 10.42, "primary_nll": 5.5858, "control_nll": 10.4058, "pair_mcnemar_p": 0.000275, "pair_cluster_ci_pp": [5.556, 15.278]}, "ctrl_shuffled_repr": {"primary_acc": 0.1111, "control_acc": 0.0069, "primary_minus_control_pp": 10.42, "primary_nll": 5.5858, "control_nll": 5.9712, "pair_mcnemar_p": 6.1e-05, "pair_cluster_ci_pp": [4.861, 17.361]}, "ctrl_wrong_prompt_h": {"primary_acc": 0.1111, "control_acc": 0.0417, "primary_minus_control_pp": 6.94, "primary_nll": 5.5858, "control_nll": 5.9376, "pair_mcnemar_p": 0.001953, "pair_cluster_ci_pp": [4.861, 9.722]}, "ctrl_null_untrained": {"primary_acc": 0.1111, "control_acc": 0.0, "primary_minus_control_pp": 11.11, "primary_nll": 5.5858, "control_nll": 7.7464, "pair_mcnemar_p": 3.1e-05, "pair_cluster_ci_pp": [5.556, 17.361]}, "ctrl_knn_swap_wrong_book": {"primary_acc": 0.1111, "control_acc": 0.0903, "primary_minus_control_pp": 2.08, "primary_nll": 5.5858, "control_nll": 5.6046, "pair_mcnemar_p": 0.375, "pair_cluster_ci_pp": [0.0, 4.861]}, "ctrl_knn_swap_lobo": {"primary_acc": 0.1111, "control_acc": 0.0972, "primary_minus_control_pp": 1.39, "primary_nll": 5.5858, "control_nll": 5.6016, "pair_mcnemar_p": 0.625, "pair_cluster_ci_pp": [-1.389, 4.861]}, "ctrl_knn_swap_in_store": {"primary_acc": 0.1111, "control_acc": 0.4514, "primary_minus_control_pp": -34.03, "primary_nll": 5.5858, "control_nll": 3.0815, "pair_mcnemar_p": 0.0, "pair_cluster_ci_pp": [-37.5, -30.556]}}
- caveats: ["surface features / candidate pools reused unchanged from open_vocab_reranker_v2 (commit 77b6f37)", "gate thresholds are the v2 train-only selection (used as-is; not retrained)", "untuned v2 replication runs only if bar_met on frozen v1", "controls not in the pre-registered family are descriptive only"]

## Blind untuned replication on frozen suite v2 (run because the v1 bar cleared)

Model + gate fixed on train.bin-only training and v1 evaluation; v2 never used for training, tuning, or threshold selection. v2 tasks sha verified; report with and without pg1122 (audit t_4f43a17d found a same-work leak at v2:pg1122).

| condition | k/n | acc | NLL/tok | McNemar p | cluster CI pp |
|---|---|---|---|---|---|
| base_lm_within_cands | 12/432 | 0.0278 | 6.2335 | 1.0 | [-0.694, 0.0] |
| v2_surface_mlp64 | 22/432 | 0.0509 | 5.5726 | 0.003906 | [0.926, 3.472] |
| v2_surface_logistic | 22/432 | 0.0509 | 5.6265 | 0.003906 | [0.694, 3.704] |
| repr_mlp_s20261223 | 25/432 | 0.0579 | 5.7039 | 0.000488 | [1.157, 4.63] |
| repr_mlp_s20261223_gated_v2gate | 25/432 | 0.0579 | 5.7039 | 0.000488 | [1.157, 4.63] |
| crossattn128_s20261223 | 23/432 | 0.0532 | 5.7231 | 0.006348 | [0.694, 4.398] |
| crossattn32_s20261223 | 22/432 | 0.0509 | 5.7885 | 0.011719 | [0.694, 3.709] |
| crossattn64_s20261223 | 21/432 | 0.0486 | 5.7583 | 0.021484 | [0.231, 3.935] |
| repr_linear_s20261223 | 23/432 | 0.0532 | 5.6405 | 0.001953 | [1.157, 3.704] |
| repr_mlp_s20261224 | 24/432 | 0.0556 | 5.736 | 0.000977 | [1.157, 4.167] |
| repr_mlp_s20261225 | 24/432 | 0.0556 | 5.7306 | 0.000977 | [0.926, 4.63] |
| ctrl_shuffled_surface | 0/432 | 0.0000 | 8.9479 | 0.000244 | [-5.556, -0.926] |
| ctrl_shuffled_repr | 0/432 | 0.0000 | 5.7991 | 0.000244 | [-5.556, -0.926] |
| ctrl_wrong_prompt_h | 19/432 | 0.0440 | 5.8318 | 0.179565 | [-0.231, 3.009] |

- v2 verdict: {"untuned_replication": true, "primary_k": 25, "primary_n": 432, "primary_acc": 0.0579, "primary_nll": 5.7039, "top1_gain_pp": 2.78, "top1_mcnemar_vs_base_p": 0.000488, "cluster_ci_pp": [1.157, 4.63], "nll_gain_nats": 0.5075, "nll_delta_ci": [-0.71, -0.31], "baseline_v2_open_acc": 0.0301, "note": "model + gate fixed on train.bin/v1 only; v2 never used for training/tuning; report with and without pg1122 (v2 drama same-work leak)"}
- v2 without pg1122: {"n": 396, "primary_k": 22, "primary_acc": 0.0556, "base_k": 12, "base_acc": 0.0303}
- v2 pairwise primary vs others: {"base_lm_within_cands": {"mcnemar_p": 0.000244, "diff_pp": 3.01, "cluster_ci_pp": [1.389, 4.861], "nll_delta": -0.5296, "nll_delta_ci": [-0.7324, -0.3315]}, "v2_surface_mlp64": {"mcnemar_p": 0.25, "diff_pp": 0.69, "cluster_ci_pp": [0.0, 1.389], "nll_delta": 0.1314, "nll_delta_ci": [0.0304, 0.2392]}, "v2_surface_logistic": {"mcnemar_p": 0.25, "diff_pp": 0.69, "cluster_ci_pp": [0.0, 1.389], "nll_delta": 0.0775, "nll_delta_ci": [-0.0574, 0.2046]}, "repr_mlp_s20261223_gated_v2gate": {"mcnemar_p": 1.0, "diff_pp": 0.0, "cluster_ci_pp": [0.0, 0.0], "nll_delta": 0.0, "nll_delta_ci": [0.0, 0.0]}, "crossattn128_s20261223": {"mcnemar_p": 0.726562, "diff_pp": 0.46, "cluster_ci_pp": [-0.694, 1.62], "nll_delta": -0.0191, "nll_delta_ci": [-0.1164, 0.0794]}, "crossattn32_s20261223": {"mcnemar_p": 0.548828, "diff_pp": 0.69, "cluster_ci_pp": [-0.694, 2.083], "nll_delta": -0.0846, "nll_delta_ci": [-0.231, 0.0624]}, "crossattn64_s20261223": {"mcnemar_p": 0.289062, "diff_pp": 0.93, "cluster_ci_pp": [-0.231, 2.315], "nll_delta": -0.0543, "nll_delta_ci": [-0.1821, 0.0715]}, "repr_linear_s20261223": {"mcnemar_p": 0.6875, "diff_pp": 0.46, "cluster_ci_pp": [-0.463, 1.389], "nll_delta": 0.0635, "nll_delta_ci": [-0.0343, 0.1585]}, "repr_mlp_s20261224": {"mcnemar_p": 1.0, "diff_pp": 0.23, "cluster_ci_pp": [0.0, 0.694], "nll_delta": -0.0321, "nll_delta_ci": [-0.0569, -0.0069]}, "repr_mlp_s20261225": {"mcnemar_p": 1.0, "diff_pp": 0.23, "cluster_ci_pp": [-0.463, 0.926], "nll_delta": -0.0267, "nll_delta_ci": [-0.0425, -0.0112]}, "ctrl_shuffled_surface": {"mcnemar_p": 0.0, "diff_pp": 5.79, "cluster_ci_pp": [2.778, 9.028], "nll_delta": -3.244, "nll_delta_ci": [-4.3221, -2.0959]}, "ctrl_shuffled_repr": {"mcnemar_p": 0.0, "diff_pp": 5.79, "cluster_ci_pp": [2.778, 9.028], "nll_delta": -0.0951, "nll_delta_ci": [-0.2404, 0.0551]}, "ctrl_wrong_prompt_h": {"mcnemar_p": 0.109375, "diff_pp": 1.39, "cluster_ci_pp": [-0.231, 3.472], "nll_delta": -0.1278, "nll_delta_ci": [-0.2945, 0.0265]}}
- v2 splits: {"one_token": {"n": 221, "primary_k": 22, "base_k": 12, "candidate_ceiling_k": 211}, "multi_token": {"n": 211, "primary_k": 3, "base_k": 0, "candidate_ceiling_k": 84}}
- v2 MC secondary: {"primary_gated_v2gate": {"n": 432, "k": 262, "acc": 0.6065, "base_k": 290, "flips_up": 23, "flips_down": 51, "mcnemar_p": 0.0015, "gate_rerank_items": 272, "ungated_k": 231}, "v2_surface_mlp64_gated": {"n": 432, "k": 286, "acc": 0.662, "base_k": 290, "flips_up": 27, "flips_down": 31, "mcnemar_p": 0.694, "gate_rerank_items": 272, "ungated_k": 283}, "primary_ungated_k": 231}

