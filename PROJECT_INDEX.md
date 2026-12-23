# BioBrain Experiment — folder map

Root: `C:\Users\User\OneDrive\Desktop\Experiment`

**Important:** active scripts, data and artifact folders stay at their existing relative paths (`runs/`, `cortex_v2/`, `corpus_v2/`, `data/`, `configs/`) because code imports siblings and loads these paths directly. Do not move them without updating the scripts.

## Top-level layout

| Path | What lives there |
|---|---|
| `README.md`, `readme_copy.md` | Design thesis, measured results, runbook snippets, roadmap status (identical copy kept as `readme_copy.md`) |
| `PROJECT_INDEX.md` | This folder map |
| `ROADMAP.md`, `HANDOFF.md`, `HANDOFF_PROMPT.txt` | Older planning/handoff notes |
| `RENTAL_RUNBOOK.md`, `requirements-rental.txt` | Remote GPU setup/run instructions and deps |
| `dist/` | Portable rental bundles (`corpus_v2_8k.tgz`, `corpus_v2_16k.tgz`, `corpus_v2_16k_v2.tgz`) |
| `docs/` | Static portfolio website for GitHub Pages (`index.html`, `style.css`, `app.js`, `.nojekyll`) — publish from branch `main`, folder `/docs` |
| `configs/` | Training configs: active 8k (`rental_8k.json`), 16k baseline (`rental_16k_35m_vram.json`), arch_v2, ablations (`abl_16k_v2_fullkv.json`, `abl_16k_v2_fullkv_full.json`, `abl_16k_v2_dropout.json`), 16k/32k 35M/60M scale rungs |
| `runs/` | Model checkpoints and LoRA adapters — see `runs/INDEX.md` |
| `corpus_v2/` | Cleaned corpus + BPE tokenizers and token bins: `v2_4k/`, `v2_8k/`, `v2_16k/`, `v2_32k/`, `bpe_*.json`, `val.txt`, `meta.json`, `tokenizer_stats.json` |
| `data/gutenberg_raw/` | Raw public-domain Gutenberg text downloaded by `corpus_v2.py` |
| `data/general_semantics_books/` | Frozen unseen split for the general-semantics suite v1 (`pg{24,82,121,144,62,165}` raw/clean/ids/vocab caches; not part of `corpus_v2`; gitignored like `data/`) |
| `data/general_semantics_books_v2/` | Frozen unseen multi-genre split for suite v2 (`pg{77,222,269,166,95,326,130,168,365,1122,383,790}` raw/clean/ids/vocab caches; fiction + non-fiction/essay/science + drama; not in `corpus_v2`, raw cache, v1 books or memory stores; gitignored like `data/`) |
| `general_semantics*` | Frozen general-semantics benchmark v1: `general_semantics.py` (utils), `build_general_semantics.py` (builder, `--check`), `eval_general_semantics.py` (baselines/controls), `general_semantics_tasks.jsonl` (444 tasks), `.meta.json`, `configs/general_semantics_suite.json`, `general_semantics_protocol.md`, `general_semantics_baseline_results.json`; diagnosis: `diagnose_general_semantics.py`, `general_semantics_diagnosis.json`, `general_semantics_diagnosis.md` (episodic-store SDR in-store/LOBO/shuffled experiment uses gitignored `cortex_v2/session/episodic_memory_gs_unseen.pt`, rebuild via `--stage build-store`); follow-up mechanisms: `memory_tokens_openvocab.py`, `semantic_memory_v2.py`, `natural_trace_consolidation.py`, `retrieval_readout.py` (+ `retrieval_readout_protocol.md`, `retrieval_readout_results.json/.md`; train-only store `cortex_v2/session/retrieval_store_16k.pt` gitignored, rebuild with `--stage store`) |
| `general_semantics_v2*` | Blind pre-registered general-semantics suite v2: `general_semantics_v2.py` (v2 constants/helpers, imports v1 utils read-only), `build_general_semantics_v2.py` (builder, `--check` byte-identical; curl-UA download fallback), `eval_general_semantics_v2.py` (frozen baselines/controls incl. `wrong_book_note`; `--shard i/n` + `--merge-files`), `general_semantics_v2_tasks.jsonl` (1,176 tasks: 432 open / 432 MC / 288 paraphrase / 24 lm_block), `general_semantics_v2_tasks.meta.json`, `configs/general_semantics_suite_v2.json`, `general_semantics_protocol_v2.md` (pre-registered pass bar + MDE table), `general_semantics_v2_baseline_results.json`, `tests/test_general_semantics_v2.py` |
| `instruction_robustness*` | Paraphrase/instruction robustness on frozen GS v1 (card `t_b8f3e58b`): `instruction_robustness.py` (`build`/`train-lora`/`train-head`/`eval`/`baselines`/`summarize`), `instruction_robustness_results.json` + per-run dir `instruction_robustness_results/` (evals, train JSONs incl. rejected attempts, baselines), adapters/head/trace cache under gitignored `runs/metal_16k/instruction_robustness/`, `tests/test_instruction_robustness.py` (15 tests). Honest negative: paraphrase top-1 stays 0/144; NLL shifts are generic non-instruction-selective format calibration; wrapper-removal cheat baseline reported explicitly |
| `meta_learning_pilot*` | Meta-learning pilot — episodic first-order MAML readout head on frozen GS v1 (card `t_ee4b5ba4`): `meta_learning_pilot.py` (`boundaries`/`prepare`/`probe-lr`/`train --mode meta|static`/`cache-eval`/`eval --condition`/`summarize`), `meta_learning_pilot_protocol.md`, `meta_learning_pilot_results.json` + `.md`, partial evals in `meta_learning_results/`, train/eval caches + heads (`meta_head.pt`, `static_head.pt`; 262,656 params) under gitignored `runs/metal_16k/meta_learning/`, `tests/test_meta_learning_pilot.py` (13 tests). Honest negative: open 4/144→8/144 meta (NLL 6.418→6.280, NLL CI includes 0, McNemar p=0.289), matched by shuffled-support 9/144 (6.262) and beaten by static same-head 11/144 (5.964); MC 104→95 meta (p=0.049); paraphrase 0/144; base reproduced exactly; leakage 0/55,716; cortex/LoRA unchanged (retention ΔNLL 0); v2 not run; Arm B not implemented |
| `data_supervision_pilots*` | Data/supervision ceiling pilots on the 33.7M cortex (card `t_a61c83cc`): `data_supervision_pilots.py` (`windows`/`leakage`/`probe-timing`/`cache-teacher`/`train`/`guard`/`eval`/`summarize`), `data_supervision_pilots_protocol.md`, `data_supervision_pilots_results.json` + `.md`, gitignored artifacts under `runs/metal_16k/data_supervision/` (condition ckpts, GPT-2 top-k target cache, guards, evals, rejected), `tests/test_data_supervision_pilots.py` (22 tests). Honest negative both arms (retention-guarded full fine-tune, 4.1M train-only tokens, lr 3e-5, base reproduced exactly, leakage 0/3,856,000, v2 not run): Arm A MTP heads (525,312 added params) open 2/144 NLL 6.381 vs base 4/144 6.418, MC 103, BPB 1.3518, val Δ +0.0064 (NLL better than NTP control but no top-1/NLL gain vs base); Arm B GPT-2-124M top-32 distillation open 2/144 NLL 6.300, MC 102, BPB 1.3594, val Δ +0.0075 (no top-1 gain, BPB worse; shuffled/blank controls failed retention +0.265/+0.069 and were rolled back); B(i) generation augmentation intentionally not implemented |
| `open_vocab_reranker*` | Open-vocab copy-and-verify reranker on frozen GS v1 + untuned v2 replication (card `t_193af5d9`): `open_vocab_reranker.py` (`items`/`feat-eval`/`retrieval-controls`/`feat-train --chunk i/n`/`train`/`eval`/`ablations`/`feat-eval-v2 --chunk i/n`/`eval-v2`), `open_vocab_reranker_protocol.md`, `open_vocab_reranker_results.json`, `open_vocab_reranker_v2_results.json`, train-only caches + `reranker.pt` (MLP 3,649 params; logistic 56) under gitignored `runs/metal_16k/open_vocab_reranker/`, `tests/test_open_vocab_reranker.py` (14 tests). v1 open 4/144→11/144 (top-1 CI [2.78,6.94]pp; McNemar p=0.092), NLL 6.418→5.741 (CI excludes 0); untuned v2 13/432→18/432 (+logistic 25/432), NLL 6.211→5.674; mechanism LM × word-type; multi-token span ceiling 0/30 v1, 19/211 v2; MC secondary degrades |
| `cortex_v2/` | Active memory artifacts: SDR episodic stores, compressed/16k variants, semantic bridge stores, confidence models, gate JSONs |
| `_archive/` | Historical demos, probes, old results, session logs, and `superseded_runs/` (moved old checkpoints: smoke, full-FT retention ablations) |
| Top-level `.py` | Active code + experiment scripts. Entry points: `chat.py`, `benchmark_v2.py`, `train_cortex.py`, `migrate_cortex.py`, `compress_memory.py`, `think_eval.py`, `sleep_cortex.py`, `retention_sft.py`, `task_sft.py`, `lora_bank.py`, `proto_lora_bank.py`, `proto_mem_attn_v2.py`, `verify_arch_v2.py`, `arch_v2.py`, `cortex_v2.py`, `live.py`, `verifier.py`, `tasks_v1.py` |
| Top-level `*_results*.json`, `lab_log.jsonl`, `lab_state.json` | Experiment logs/results; standard experiment scripts write outputs beside themselves by design |
| Legacy root files (`predict*.pt`, `live_base.pt`, `bio_brain.pt`, `episodic_memory.pt`, `semantic_store*.pt`, `corpus_big.txt`, ...) | v1 / historical arms still referenced by old scripts and some fallbacks; kept in place intentionally |

## Active artifacts quick reference

- **8k cortex**: `runs/rental_8k/best.pt` (13.87M; trainer BPB 1.388 / benchmark 1.449); sleep adapter `runs/rental_8k/sleep_lora.pt`; task adapter `runs/ret_lora64_replay_8k/star_lora.pt`.
- **16k cortex — new best LM backbone**: `runs/abl_16k_fullkv_gelu_full/best.pt` (33.69M; full-MHA + GELU, trainer BPB **1.291** / top-1 **33.89%**, benchmark **1.363** / 31.78%, streaming episodic 35.48%); **suite re-run done**: gated cloze **37.5%** base / 36.5% live adapted, ECE .0272/AUROC .8205, sleep B −0.0627/val −0.0282, retention STaR greedy 30.0%/pass@4 63.3%/sort 93.3%. Adapters: `sleep_lora.pt` in the run dir, `runs/ret_lora64_replay_16k_gelu/`.
- **16k baseline (archived previous chat base)**: `runs/rental_16k_35m_vram/best.pt` (33.70M; trainer BPB 1.2935 / benchmark 1.369; streaming 35.88%); sleep `runs/rental_16k_35m_vram/sleep_lora.pt`; task `runs/ret_lora64_replay_16k/star_lora.pt`; its memory artifacts were archived in `_archive/baseline16k_artifacts/` before the GELU suite overwrote `cortex_v2/*_16k*`. **Active chat default**: `chat.py` uses the GELU base + re-encoded memory + sleep LoRA + `/own task` router (`runs/ret_lora64_replay_16k_gelu/star_lora.pt`).
- **arch_v2 experiments**: `runs/rental_16k_35m_v2/` (GQA4 v2, lost at full budget), `runs/abl_16k_fullkv_gelu_full/` (full-budget winner: 1.291 vs baseline 1.2935), `runs/abl_16k_fullkv_gelu/`, `runs/abl_16k_fullkv_layernorm/`, `runs/abl_16k_fullkv_lr3e4/`, `runs/abl_16k_v2_fullkv_full/` (SwiGLU full-MHA: 1.300), `runs/abl_16k_v2_fullkv/`, `runs/abl_16k_v2_dropout/`.
- **Active memory**: `cortex_v2/episodic_memory_16k_compressed.pt` + `memory_gate_16k_compressed.json` (active chat store, 15,936 eps / 1.136 MB, gate 0.5208; gate JSON bytes field is stale vs current store); `cortex_v2/episodic_memory_8k_compressed.pt` + `memory_gate_8k_compressed.json` remain the 8k fallback (0.47 MB, exact sleepraw 31,744 rows / d=384).
- **Bundles**: upload from `dist/` (see `RENTAL_RUNBOOK.md`).
- **Superseded runs**: `_archive/superseded_runs/` (smoke v2 and full-FT retention ablations; old full-FT `runs/task_sft*` still in `runs/` for reference).

## Common commands

```bash
# 8k local chat
python3.13 chat.py

# 16k benchmark / memory migration / compression / thinking eval (use 16k checkpoint)
python3.13 benchmark_v2.py --tag 16k --checkpoint runs/rental_16k_35m_vram/best.pt
python3.13 think_eval.py --tag 8k --checkpoint runs/rental_8k/best.pt --samples 8
python3.13 proto_lora_bank.py

# Arch v2 ablation full-budget status (remote log)
ssh brain-gpu 'grep "\\[eval\\]" /root/runs/abl_16k_v2_fullkv_full.log | tail'
```
