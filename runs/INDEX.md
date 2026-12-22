# runs/ index

Checkpoints are large; do not move active paths used by chat/eval commands without updating them.

## Active

| Path | Model / doc | Status and metrics |
|---|---|---|
| `runs/rental_8k/best.pt` | 8k baseline cortex (13.87M) | Active 8k model: trainer BPB 1.388 / top-1 33.24%; benchmark BPB 1.449 / 31.70%. Sleep adapter `sleep_lora.pt`; multicycle variant also here. |
| `runs/abl_16k_fullkv_gelu_full/best.pt` | **16k full-MHA + GELU (33.69M)** — config `abl_16k_fullkv_gelu_full.json` | **New best 16k LM backbone**: trainer val NLL **3.6123 / BPB 1.291 / top-1 33.89%**; frozen benchmark **1.363 / 31.78%**; streaming episodic 35.48%. Beats baseline 16k on LM/benchmark; memory/sleep/task suite not yet re-run on this backbone. |
| `runs/rental_16k_35m_vram/best.pt` | 16k baseline cortex (33.70M, d512 L8 H8 GELU d_ff2048) | Previous baseline / still active chat memory harness: trainer BPB 1.2935 / NLL 3.6186 / top-1 33.66%; benchmark BPB 1.369 / 31.60%; streaming episodic 35.88%. Sleep adapter + task adapters + memory artifacts belong to this base. |
| `runs/rental_16k_35m_v2/best.pt` | 16k arch_v2 GQA4 (33.76M) | Failed full-budget result: trainer BPB 1.309 best / 1.312 final; benchmark 1.378; keep as negative control. |
| `runs/abl_16k_fullkv_dropout/` (+ logs for `abl_16k_fullkv_learnedpos/`) | 16k full-MHA + dropout 0.1 / learned positions | Logs local: dropout 3.6420 / 1.302 / 33.09%; learned-pos 3.6851 / 1.317 / 32.61%; checkpoints remained on destroyed instance (logs kept). |
| `runs/abl_16k_fullkv_gelu/best.pt` | 16k arch_v2 full-MHA + GELU (d_ff2064, 33.69M) | 196.6M-token ablation winner: NLL 3.6303 / BPB 1.298 / top-1 33.45% (vs SwiGLU full-MHA 1.306 and baseline/v2 ~1.319). |
| `runs/abl_16k_fullkv_layernorm/best.pt` | 16k full-MHA SwiGLU + LayerNorm | Ablation: 3.6631 / 1.309 / 33.02% at 196.6M tokens — slightly worse than RMSNorm. |
| `runs/abl_16k_fullkv_lr3e4/best.pt` | 16k full-MHA SwiGLU, lr 3e-4 | Ablation: 3.7286 / 1.333 / 32.32% at 196.6M tokens — underfits; lr 5e-4 stays. |
| `runs/abl_16k_v2_fullkv_full/` | Full-budget validation of full-MHA (33.69M, 7600 steps, 373.6M tokens) | Finished: best NLL 3.6381 / BPB 1.300 / top-1 33.55% @6800 (final 3.6451/1.303/33.53%); benchmark 1.372/31.52%; streaming 35.61%. Tracks baseline closely but does not beat it; keep for reference. |
| `runs/ret_lora64_replay_8k/{sft_lora.pt,star_lora.pt}` | 8k task/STaR adapters (LoRA r64, 50% replay) | Active 8k task adapter (`star_lora.pt` used by LoRA bank). |
| `runs/ret_lora64_replay_16k/{sft_lora.pt,star_lora.pt}` | 16k task/STaR adapters (LoRA r64, 50% replay) | Active retention-path task adapters for 16k baseline. |
| `runs/ret_lora64_replay35_8k/` | Replay-35% ablation adapters | Small ablation artifact; kept for comparison. |
| `runs/ret_lora_8k/`, `runs/ret_lora_replay_8k/` | Earlier retention ablations | Small LoRA runs kept for reference. |
| `runs/task_sft/`, `runs/task_sft_16k/` | Full-FT task SFT/STaR checkpoints (old, forgets) | Superseded by retention LoRA path; kept as negative/forgetting reference. |
| `runs/tiny_local_4k/` | Tiny local test checkpoint | Used by benchmark/migrate smoke examples (`--tag 4k`). |

## Archived (`_archive/superseded_runs/`)

| Path | Why archived |
|---|---|
| `_archive/superseded_runs/smoke_v2_16k/` | 773 MB smoke-test checkpoints for v2; not used for evaluation. |
| `_archive/superseded_runs/ret_full_replay_8k/` | Full-FT retention ablation (replaced by LoRA range). |
| `_archive/superseded_runs/ret_full_replay_kl_8k/` | Full-FT + KL retention ablation. |
| `_archive/superseded_runs/ret_full_replay30_8k/` | Full-FT replay-30% ablation. |

Bundles moved to `../dist/`. Docs map at `../PROJECT_INDEX.md`.
