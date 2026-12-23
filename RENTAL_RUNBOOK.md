# RENTAL RUNBOOK — own-cortex training on corpus_v2 (Stage 2)

Everything below is prepared and smoke-tested locally. Rent a GPU only for the
`train_cortex.py` run; all data/tokenizer/benchmark prep is done.

> **Integrated pathways pilot (card `t_d4b2ea2b`)**: use `PATHWAYS_RUNBOOK.md` and
> `rental_pathways_run.sh` with `dist/pathways_16k.tgz` instead. That pilot continues the
> published 16k cortex for 37,355,520 tokens per condition across 9 matched conditions
> (C0 baseline, C1 objective shift, C2 pointer-copy decoder, C3 RETRO-lite + controls),
> with its own bundle, base checkpoint and one-shot runner. This file only covers the
> original from-scratch `train_cortex.py` stage-2 run.

## What is frozen locally

**Corpus v2 (`corpus_v2.py`, `corpus_v2/meta.json`)**
- 269 raw Gutenberg books -> **261 clean books** (boilerplate stripped: `*** START/END ***`,
  license headers removed; 6 short, 2 non-English; 0 duplicate content hashes).
- 190.1M cleaned chars: train 232 books (167.8M chars), val 13 books (8.2M),
  stream 16 books (14.1M, whole-book held-out reading books).
- Raw cache kept at `data/gutenberg_raw/` (198 MB); splits at `corpus_v2/`.

**Byte-level BPE (`tokenize_v2.py`, `corpus_v2/tokenizer_stats.json`)**
- `corpus_v2/bpe_4k.json`: vocab 4096, 3.364 chars/token, **54.05M train tokens**, 2.58M val, 4.42M stream; round-trip exact.
- `corpus_v2/bpe_8k.json`: vocab 8192, 3.705 chars/token, **49.22M train tokens**, 2.35M val, 4.03M stream; round-trip exact.
- `corpus_v2/bpe_16k.json`: vocab 16384, **4.036 chars/token**, **45.72M train tokens**, 2.18M val, 3.73M stream; round-trip exact.
- `corpus_v2/bpe_32k.json`: vocab 32768, **4.244 chars/token**, **43.32M train tokens**, 2.08M val, 3.53M stream; round-trip exact.
- Token streams (uint16): `corpus_v2/v2_8k/` (train.bin 98 MB, val.bin 4.7 MB, stream/ 16 bins ~8 MB; 107 MB total),
  `corpus_v2/v2_16k/` and `corpus_v2/v2_32k/` for scaling.

**Frozen benchmark v2 (`benchmark_v2.py`, results in `benchmark_v2_results.json`)**
- Protocol v2: BPB (bits/byte) + top-1; val_tokens 200k, baseline_tokens 5M,
  GPT-2 reference 300k bytes, streaming read 12,000 / test 1,500, SDR k=64,
  alpha .2, k 16, temp .08.
- Baselines, 8k: unigram **BPB 2.707** (top-1 6.36%), bigram **BPB 2.318** (top-1 11.76%).
- Reference: **GPT-2 124M zero-shot BPB 1.275** on raw `corpus_v2/val.txt` (top-1 32.5%).
- Baselines, 4k: unigram 2.887, bigram 2.319.

**Own transformer trainer (`train_cortex.py`)**
- Config-driven decoder-only LM: pre-LN LayerNorm, causal SDPA, tied embeddings,
  learned positions, GELU MLP, GPT-style init; AdamW, bf16 autocast, grad accumulation,
  cosine LR + warmup, grad clip; fixed deterministic val windows; JSONL logs;
  `latest.pt` every eval + `best.pt` on best val; `--resume`; `hidden_logits()` for SDR streaming.
- Smoke tests passed: tiny 4k config (2.14M params, 100 steps, ~69k tok/s on RTX 3050,
  resume verified), benchmark own-model path verified (val BPB 2.809, streaming SDR read 11,906 episodes).
- Rental config `configs/rental_8k.json`: **13.87M params** (d=384, 6 layers, 6 heads,
  d_ff 1536, ctx 256, vocab 8192), batch 16 × accum 4, **max_steps 9000 = 147.5M tokens**
  (~3 epochs), lr 6e-4, eval every 250 steps, eval_batches 30.
- Scale-ladder configs: `configs/rental_16k_35m_vram.json` used for run 1 (**batch 192 × accum 1, 7,600 steps = 373.6M tokens,
  20.5 GB VRAM / 99% util on a 24 GB 4090, 326.7k tok/s, 1,143 s**); run it with
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python train_cortex.py --config configs/rental_16k_35m_vram.json`.
  **Arch v2 full-budget run**: `configs/rental_16k_35m_v2.json` (**33.76M params**, RMSNorm+RoPE+SwiGLU+GQA, batch 192 × accum 1,
  7,600 steps = 373.6M tokens, out `runs/rental_16k_35m_v2`); bundle `dist/corpus_v2_16k_v2.tgz` (includes `arch_v2.py`);
  run `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True /venv/main/bin/python train_cortex.py --config configs/rental_16k_35m_v2.json`
  (smoke-tested locally 3 steps; benchmark path verified). Local verification of arch_v2 vs baseline: 3/3 seeds
  ΔBPB −0.1033 (−4.72%), 1,000-step ΔBPB −0.1292 (−6.58%), 60.0k vs 70.4k tok/s (−14.8% after op fusion).
  Untrained rungs: `configs/rental_16k_60m.json` (59.83M, 39,000 steps = 639.0M tok),
  `configs/rental_32k_35m.json` (35.80M, 22,600 steps), `configs/rental_32k_60m.json` (60.48M, 39,000 steps)
  (default batch 16 × accum 4; for 24 GB cap, scale micro-batch like the vram config and keep tokens/step constant).
  Upload matching `corpus_v2/v2_{16k,32k}/` + `bpe_{16k,32k}.json`; after a run pass tag-specific outputs to
  `benchmark_v2.py --tag … --checkpoint …`, `migrate_cortex.py --tag … --checkpoint …`,
  `compress_memory.py --tag … --checkpoint … --out-dir cortex_v2/compressed_<tag>`,
  `think_eval.py --tag … --checkpoint …`, `sleep_cortex.py --tag … --checkpoint … --out sleep_cortex_results_<tag>.json
  --adapter-out runs/<run>/sleep_lora.pt`, and **retention task SFT** `retention_sft.py --tag … --checkpoint …
  --mode lora --lora-rank 64 --lora-alpha 128 --replay-frac 0.5 --replay-ctx 96 --steps 450 --lr 5e-4 --star-steps 150
  --star-lr 1e-4 --out retention_lora64_replay_<tag>.json --out-dir runs/ret_lora64_replay_<tag>` (use this instead of full-FT
  `task_sft.py`, which forgets general text).
- Measured on RTX 3050 (4 GB, bf16): **33.3k tok/s** → ~74 min total.
  On a 4090 expect roughly **5–8× faster → ~10–20 min** (estimate 150–250k tok/s).

## Files to upload (≈110 MB data + code)
```
train_cortex.py  benchmark_v2.py  live.py
configs/rental_8k.json  requirements-rental.txt  RENTAL_RUNBOOK.md
corpus_v2/v2_8k/            # train.bin, val.bin, stream/*.bin, meta.json (107 MB)
corpus_v2/bpe_8k.json  corpus_v2/meta.json  corpus_v2/tokenizer_stats.json
corpus_v2/val.txt           # optional (GPT-2 reference / inspection, 8 MB)
```
Suggested bundle:
```
tar czf corpus_v2_8k.tgz train_cortex.py benchmark_v2.py live.py configs/rental_8k.json \
    requirements-rental.txt RENTAL_RUNBOOK.md corpus_v2/v2_8k corpus_v2/bpe_8k.json \
    corpus_v2/meta.json corpus_v2/tokenizer_stats.json corpus_v2/val.txt
```
(Upload via the Vast/Ollama instance's file upload or `scp`/`rsync`; keep the same relative paths. Prebuilt bundles are in
`dist/` — `dist/corpus_v2_8k.tgz`, `dist/corpus_v2_16k.tgz`, `dist/corpus_v2_16k_v2.tgz`.)

## On the rented instance
```bash
# 1) verify environment (most Vast PyTorch images already have torch; check CUDA)
python -c "import torch, numpy; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
# torch not installed / CPU wheel: python -m pip install torch --index-url https://download.pytorch.org/whl/cu124
# 2) unpack + smoke run (2 steps) to confirm VRAM/throughput
tar xzf corpus_v2_8k.tgz
python train_cortex.py --config configs/rental_8k.json --max-steps 2 --out runs/smoke
# 3) full run (resumable; safe to preempt/restart)
python train_cortex.py --config configs/rental_8k.json 2>&1 | tee runs/rental_8k.log
# if interrupted:
python train_cortex.py --config configs/rental_8k.json --resume 2>&1 | tee -a runs/rental_8k.log
```
- Outputs: `runs/rental_8k/latest.pt`, `best.pt` (~166 MB incl optimizer), `train_log.jsonl`, `run_meta.json`.
- Watch: `tail -f runs/rental_8k/train_log.jsonl` / console `[eval] ... bpb ...`.
- Stop when step 9000 reached or val BPB plateaus; `best.pt` is the one to keep.

## After the run
```bash
python benchmark_v2.py --tag 8k --checkpoint runs/rental_8k/best.pt
# rebuild the brain layer for the new cortex (SDR episodic store + provenance,
# token semantic bridge, confidence calibration; run locally after downloading best.pt):
python3.13 migrate_cortex.py --checkpoint runs/rental_8k/best.pt --tag 8k
```
Migration outputs: `cortex_v2/episodic_memory_8k.pt`, `cortex_v2/semantic_store_8k.pt`,
`cortex_v2/confidence_model_8k.json`, `cortex_v2/migration_meta_8k.json`.
- Downloads to bring home: `runs/rental_8k/best.pt`, `runs/rental_8k/train_log.jsonl`,
  `runs/rental_8k/run_meta.json`, `benchmark_v2_results.json`.
- Target reference points: bigram BPB 2.318, GPT-2 1.275. Success = val BPB clearly below bigram
  and episodic streaming gain positive (as with GPT-2: +1.7 pt top-1 / NLL −0.21).

## Budget / safety
- 4090 class on Vast.ai ~US$0.30–0.50/h; expected 10–20 min → **~$0.10–0.30**.
- Hard cap: **2 h / ~$1.00**; if `train_log` tok/s < 40k on a 4090, stop and check (wrong GPU/CPU fallback).
- Prefer interruptible/spot with `--resume`; `eval_interval=250` → ≤ a few minutes of work at risk.
- No network needed during training; no secrets; data is public-domain Gutenberg.

## Known limitations / what to do next (after this run)
- Mind lexicon is still the 178-word fable set; `episodic_memory.pt`/`semantic_store*.pt`/
  confidence model are word-500 and **incompatible with the BPE cortex** → after the run,
  rebuild episodic store (SDR), semantic bridge, confidence calibration on the new tokenizer
  (`migrate_cortex.py` — next P1 task).
- Streaming gain on the tiny 2.14M smoke model was negative (−0.74 pt) because it was
  undertrained; re-check with the 13.87M rental run.
