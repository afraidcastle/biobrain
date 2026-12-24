# runs/ index

Checkpoints are large; do not move active paths used by chat/eval commands without updating them.

## Active

| Path | Model / doc | Status and metrics |
|---|---|---|
| `runs/rental_8k/best.pt` | 8k baseline cortex (13.87M) | Active 8k model: trainer BPB 1.388 / top-1 33.24%; benchmark BPB 1.449 / 31.70%. Sleep adapter `sleep_lora.pt`; multicycle variant also here. |
| `runs/abl_16k_fullkv_gelu_full/best.pt` | **16k full-MHA + GELU (33.69M)** — config `abl_16k_fullkv_gelu_full.json` | **New best 16k LM backbone**: trainer val NLL **3.6123 / BPB 1.291 / top-1 33.89%**; frozen benchmark **1.363 / 31.78%**; suite re-run on it: gated cloze **37.5%** (base) / 36.5% live adapted; compressed store surprise_50 1.15 MB; confidence ECE 0.0272/AUROC 0.8205; full sleep adapter `sleep_lora.pt` (526k) + retention adapters `runs/ret_lora64_replay_16k_gelu/`. |
| `runs/rental_16k_35m_vram/best.pt` | 16k baseline cortex (33.70M, d512 L8 H8 GELU d_ff2048) | Previous baseline / still active chat memory harness: trainer BPB 1.2935 / NLL 3.6186 / top-1 33.66%; benchmark BPB 1.369 / 31.60%; streaming episodic 35.88%. Sleep adapter + task adapters + memory artifacts belong to this base. |
| `runs/rental_16k_35m_v2/best.pt` | 16k arch_v2 GQA4 (33.76M) | Failed full-budget result: trainer BPB 1.309 best / 1.312 final; benchmark 1.378; keep as negative control. |
| `runs/abl_16k_fullkv_dropout/` (+ logs for `abl_16k_fullkv_learnedpos/`) | 16k full-MHA + dropout 0.1 / learned positions | Logs local: dropout 3.6420 / 1.302 / 33.09%; learned-pos 3.6851 / 1.317 / 32.61%; checkpoints remained on destroyed instance (logs kept). |
| `runs/abl_16k_fullkv_gelu/best.pt` | 16k arch_v2 full-MHA + GELU (d_ff2064, 33.69M) | 196.6M-token ablation winner: NLL 3.6303 / BPB 1.298 / top-1 33.45% (vs SwiGLU full-MHA 1.306 and baseline/v2 ~1.319). |
| `runs/abl_16k_fullkv_layernorm/best.pt` | 16k full-MHA SwiGLU + LayerNorm | Ablation: 3.6631 / 1.309 / 33.02% at 196.6M tokens — slightly worse than RMSNorm. |
| `runs/abl_16k_fullkv_lr3e4/best.pt` | 16k full-MHA SwiGLU, lr 3e-4 | Ablation: 3.7286 / 1.333 / 32.32% at 196.6M tokens — underfits; lr 5e-4 stays. |
| `runs/abl_16k_v2_fullkv_full/` | Full-budget validation of full-MHA (33.69M, 7600 steps, 373.6M tokens) | Finished: best NLL 3.6381 / BPB 1.300 / top-1 33.55% @6800 (final 3.6451/1.303/33.53%); benchmark 1.372/31.52%; streaming 35.61%. Tracks baseline closely but does not beat it; keep for reference. |
| `runs/ret_lora64_replay_8k/{sft_lora.pt,star_lora.pt}` | 8k task/STaR adapters (LoRA r64, 50% replay) | Active 8k task adapter (`star_lora.pt` used by LoRA bank). |
| `runs/ret_lora64_replay_16k/{sft_lora.pt,star_lora.pt}` | 16k baseline task/STaR adapters (LoRA r64, 50% replay) | Active retention-path task adapters for 16k baseline. |
| `runs/ret_lora64_replay_16k_gelu/{sft_lora.pt,star_lora.pt}` | **16k GELU full-MHA task/STaR adapters** (LoRA r64, 50% replay, 4.21M params) | New-backbone task adapters: arith_open greedy **30.0% / pass@4 63.3%**, sort 93.3%, arith_mcq 40.0%, val NLL 3.8438→3.8756 (+0.032). |
| `runs/ret_lora64_replay35_8k/` | Replay-35% ablation adapters | Small ablation artifact; kept for comparison. |
| `runs/ret_lora_8k/`, `runs/ret_lora_replay_8k/` | Earlier retention ablations | Small LoRA runs kept for reference. |
| `runs/task_sft/`, `runs/task_sft_16k/` | Full-FT task SFT/STaR checkpoints (old, forgets) | Superseded by retention LoRA path; kept as negative/forgetting reference. |
| `runs/tiny_local_4k/` | Tiny local test checkpoint | Used by benchmark/migrate smoke examples (`--tag 4k`). |
| `runs/pathways_16k/` | Integrated pathways pilot artifacts (card `t_d4b2ea2b`) | `merged_base.pt` (merged 16k cortex, 33,694,208 params, state sha `47291386216a…`, reproduces frozen-v1 base exactly), `windows.json` (9,120×16), `episodes.npz` (36,480), `retro_store.npz` (119,066 chunks), `merge_verify.json`, `leakage.json` (0/145,920), `base_val.json` (val NLL 3.6196), `evals/eval_base.json`, `smoke/` (9 smoke + sanity). Per-condition checkpoints (`<cond>/ckpt.pt`) appear here only after the rental run. |
| `runs/plastic_8k_2l_e2/` | E2b sparse key geometry in the 2L/8k language pilot artifacts (card `t_f70a94e0`, gitignored) | `leakage_2l_e2.json` (0 hits fast 0/2,400+0/600, mid 0/39,064+0/9,766), `smoke/` (4-step new arms), `sanity.json`, `fast/` (`2l-p1-e2-d512k16`, `2l-p1-e2-d256k16`, `2l-p0-wide` train/ckpt/val/evals + d512 plugs; parent fast refs read-only from `runs/plastic_8k_2l/fast/`), `exploratory_mid_snapshot/` (`snapshot_manifest.json` module sha `f54d41bb0c0f` + code copy, `2l-p1-e2-d512k16`/`2l-p1`/`2l-p0-wide` train/ckpt/val/evals + 4 plugs each, `run.log`), `gate_selectivity/` (2 JSONs). Results `plastic_8k_2l_e2_results_{fast,mid}.{json,md}` + `plastic_8k_2l_e2_gate_selectivity_results_mid.md`. |
| `runs/metal_16k/open_vocab_reranker_v3/` | Copy-and-verify v3 caches (card `t_96392e00`, gitignored; no checkpoint weights) | Prompt hidden states `h_train_chunk_0.pt` (1,600 train.bin items, L×512 fp16), `h_eval_open.pt`/`h_eval_mc.pt` (frozen v1), `h_v2_chunk_0.pt`/`h_v2_mc.pt` (frozen v2 replication only), `trainfull_shard_0..8.pt` (300 train items × 3,466-candidate full eval-style pools + 60 surface features), `v2_open_shard_0..11.pt` (432 v2 open pools), `v2_mc.pt`, `models.pt` (repr_linear 67, repr_mlp 4,353 ×3 seeds, crossattn32/64/128 = 76k/153k/305k params, selected epochs), `repr_scalars_cache*.pt`. Cortex checkpoint untouched; results in `open_vocab_reranker_v3_results.json` + `.md` and `open_vocab_reranker_v3_v2_results.json`. |

## Archived (`_archive/superseded_runs/`)

| Path | Why archived |
|---|---|
| `_archive/superseded_runs/smoke_v2_16k/` | 773 MB smoke-test checkpoints for v2; not used for evaluation. |
| `_archive/superseded_runs/ret_full_replay_8k/` | Full-FT retention ablation (replaced by LoRA range). |
| `_archive/superseded_runs/ret_full_replay_kl_8k/` | Full-FT + KL retention ablation. |
| `_archive/superseded_runs/ret_full_replay30_8k/` | Full-FT replay-30% ablation. |

Bundles moved to `../dist/`. Docs map at `../PROJECT_INDEX.md`.
