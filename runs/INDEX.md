# runs/ index

Checkpoints are large; do not move active paths used by chat/eval commands without updating them.

## Active

| Path | Model / doc | Status and metrics |
|---|---|---|
| `runs/rental_8k/best.pt` | 8k baseline cortex (13.87M) | Active 8k model: trainer BPB 1.388 / top-1 33.24%; benchmark BPB 1.449 / 31.70%. Sleep adapter `sleep_lora.pt`; multicycle variant also here. |
| `runs/rental_16k_35m_vram/best.pt` | 16k baseline cortex (33.70M, d512 L8 H8) | **Best 16k model**: trainer BPB 1.2935 / NLL 3.6186 / top-1 33.66%; benchmark BPB 1.369 / 31.60%; streaming episodic 35.88%. Sleep adapter `sleep_lora.pt`. |
| `runs/rental_16k_35m_v2/best.pt` | 16k arch_v2 GQA4 (33.76M) | Failed full-budget result: trainer BPB 1.309 best / 1.312 final; benchmark 1.378; keep as negative control. |
| `runs/abl_16k_v2_fullkv/best.pt` | 16k arch_v2 full-MHA (KV8, d_ff1376, 33.69M) | Ablation winner at 196.6M tokens: NLL 3.6544 / BPB 1.306 / top-1 33.17% (vs baseline/v2 ~1.319 at same tokens). |
| `runs/abl_16k_v2_dropout/best.pt` | 16k arch_v2 GQA4 + dropout 0.1 | Ablation: NLL 3.6641 / BPB 1.310 / top-1 32.87% at 196.6M tokens. |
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
