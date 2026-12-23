# PLASTIC ASYNC RUNBOOK — 8k plastic pilot addendum: async/delayed plasticity vs exact sync control on a rented 24 GB GPU

One-shot, resumable execution of card `t_cd6b1204` (extension of card `t_b68d52d0`):
- **p1_async** — chunk-commit (asynchronous / delayed) plasticity: reads at every token, plastic
  fast-weight state committed only at 64-token sub-chunk boundaries (read staleness `t % 64 + 1`
  tokens, mean 32.5, max 64); identical architecture/params/init to parent `p1`;
- **p1_sync** — the exact sync control (= parent `p1`: immediate per-token writes, bit-identical
  implementation; a completed parent `p1` checkpoint/eval is reused when present);
- **p0** — supporting plain baseline (parent `p0` eval reused when present, otherwise trained);
- identical data stream, **280.0M tokens**, seed 20261224, frozen **8k development ruler**
  (696 tasks), plug-in diagnostics on `p1_async`, paired-statistics summary.

Pre-registered protocol addendum: `plastic_8k_async_protocol.md` (immutable; parent protocol
`plastic_8k_protocol.md` unchanged). Nothing here spends money automatically — rent, then run
one command.

## Bundle

`dist/plastic_8k_async.tgz` (manifest `dist/plastic_8k_async_manifest.json` with sha256 of every
file; the parent bundle `dist/plastic_8k.tgz` is untouched). Unpack at the instance root:

```
rental_plastic_async_run.sh               # one-shot runner (this runbook's commands)
plastic_8k_async_protocol.md  PLASTIC_ASYNC_RUNBOOK.md  PLASTIC_RUNBOOK.md  plastic_8k_protocol.md
plastic_8k.py  plastic_8k_async.py  plastic_8k_audit.py  build_gs_8k_dev.py  train_cortex.py  general_semantics.py  stats_conventions.py  corpus_v2.py
configs/plastic_8k.json  configs/plastic_8k_async.json  configs/gs8k_dev.json
requirements-rental.txt  tests/test_plastic_8k.py  tests/test_plastic_8k_async.py
general_semantics_8k_dev_tasks.jsonl  general_semantics_8k_dev_tasks.meta.json   # frozen 8k dev ruler (696 tasks)
runs/gs8k_dev/train_boundaries.json  windows.json  episodes.npz  leakage.json  heldout_books.npz
runs/plastic_8k/smoke/smoke_*.json  runs/plastic_8k/sanity.json          # parent local evidence
runs/plastic_8k_async/smoke/smoke_p1_async.json  smoke_p1_sync.json  sanity.json  audit.json  bench.json
corpus_v2/v2_8k/train.bin  val.bin  meta.json  corpus_v2/bpe_8k.json  corpus_v2/meta.json
runs/gs8k_dev/bundle_manifest_async.json
```

Not bundled on purpose: any checkpoint (training is from scratch only), frozen 16k suites
v1/v2 (v2 stays blind/untouched), book text, dev ruler generation inputs.

Local verification already done (this card; all re-runnable):
- **chunkwise-parallel validation**: `tests/test_plastic_8k_async.py` (20 tests, 1 skip until the
  config mirror is built → none at bundle time): sync dual-trace read vs slow token-by-token
  float64 reference at real layer dims (B=2, 4 heads, d_k=d_v=64, T=256) — max abs diff
  **< 1e-5** on reads and weight matrices (normalisers at scale 15–67: < 1e-5 relative);
  chunk-commit parallel vs chunk-commit sequential at T=256 and partial T=100, with carried
  state — < 1e-5; boundary state of async == sync to float32 rounding (< 1e-5) while reads
  differ; p2 generic `linear_memory` vs sequential — < 1e-5; gradients parallel vs sequential
  < 1e-4; `p1_sync` outputs/states/stats **bit-identical** to parent `FastWeightLayer` /
  `PlasticLM`, init **bit-identical** to parent `p1`; train-step sync == parent
  `train_step_loss` exactly; synthetic summarize verdicts (superior / non-inferior / null).
- **chunkwise vs sequential timing** (`runs/plastic_8k_async/bench.json`, RTX 3050 4 GB, B=8,
  T=256, real layer dims): p1 bio layer forward **15.7 ms vs 816 ms sequential (52×;
  131k vs 2.5k tok/s)**, fwd+bwd **55.5 ms vs 4.64 s (84×)**; p2 generic forward 10.6 ms vs
  578 ms (54×), fwd+bwd 39.0 ms vs 2.14 s (55×). Async chunk-commit isolated-layer fwd+bwd
  55.3 ms ≈ 1.00× sync (4 sub-chunk passes); on the full 8k training step it is **slower**:
  0.78–0.82 s vs 0.47 s per 4,096-token step on the RTX 3050 (~1.7×).
- **VRAM / CUDA-async audit** (`runs/plastic_8k_async/audit.json`, RTX 3050):
  forward+backward of a full step with stats off = **0 host synchronisations** (no
  `.item()/.tolist()/.numpy()/.cpu()/float()`, no device→host copy, no `cuda.synchronize`),
  independent of T (64/128/256); stats-on adds 26 float() per chunk (13 per layer per chunk) and
  is computed on log steps only; backward 0; clip 0; AdamW 136 `.item()` from PyTorch's own
  per-parameter step counter (constant per step). Every tensor produced in a forward is on GPU
  (0 CPU, 0 float64); largest tensor = tied-head logits (2×256×8192 = 4.19M elements); no
  tensor larger than logits, no V×V matrix. Plastic state fp32 on GPU (B=1: 262,240 B; B=8:
  2,097,920 B; 1,048,960 B per layer); AdamW moments fp32 on GPU (117.3 MB total state);
  decay buffers preallocated (`_DECAY_CACHE` constant across chunks, 345,868 B); peak
  `torch.cuda.max_memory_allocated` **1,035.6 MB** (~1.04 GB) for a full step, reserved 1.23 GB
  (4 GB card); H2D per step 49,152 B (x, y, episode batch). Non-blocking copies: only
  `PinnedBatchPrefetcher` (pinned host → device on a side stream), bit-identical to the sync
  `.to(device)` copy and 2-step training-equivalent; 0 unpinned non-blocking copies.
  Checkpoint/resume exact (parent `save_ckpt` → `map_location="cpu"` reload →
  loss diff 0.0, param diff 0.0; config round-trips `plastic_async`/`plastic_async_chunk`;
  optimizer moments land on the param device).
- **local 2-step GPU smoke** (`runs/plastic_8k_async/smoke/`): `p1_sync` losses
  [17.63838, 16.07142] (identical to parent p1 smoke), steady 0.47 s/step, peak 1.01 GB;
  `p1_async` losses [17.63824, 16.07525], steady 0.78–0.82 s/step, peak 0.87 GB; both finite,
  from-scratch random init, gate gradients non-zero.
- **tiny sanity** (`runs/plastic_8k_async/sanity.json`, d=64, 2 layers, 40 steps CPU):
  loss decreases for both `p1_sync` (9.011→7.447) and `p1_async` (9.012→7.417); gate gradients
  non-zero; async stats log `commit_delay_tokens=64`, `read_staleness_mean=32.5`.

## Exact commands on the instance

```bash
# 1) upload dist/plastic_8k_async.tgz, then:
tar xzf plastic_8k_async.tgz
cd plastic_8k_async
# 2) environment check
python -c "import torch, numpy, tokenizers; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
# 3) ONE-SHOT RUN (resumable; log: runs/plastic_8k_async/plastic_async_run.log):
bash rental_plastic_async_run.sh
```

The script runs, in order:

```bash
python build_gs_8k_dev.py --check                # frozen 8k dev ruler sha + boundaries
python plastic_8k.py leakage                     # re-audit training assets (~5 min CPU)
# p0 reference: reuse runs/plastic_8k/evals/eval_p0.json if present, else
#   python plastic_8k.py train --arm p0 --resume ; val --arm p0 ; eval --arm p0
# p1_sync control: reuse runs/plastic_8k/p1/ckpt.pt if present (completed), else
#   python plastic_8k_async.py train --arm p1_sync --resume ; val ; eval
python plastic_8k_async.py train --arm p1_async --resume    # 279,998,464 tokens (68,359 x 4,096)
python plastic_8k_async.py val   --arm p1_async
python plastic_8k_async.py eval  --arm p1_async             # 8k dev ruler (5 families)
python plastic_8k_async.py eval --arm p1_async --plug gateoff
python plastic_8k_async.py eval --arm p1_async --plug gate1
python plastic_8k_async.py eval --arm p1_async --plug stateoff
python plastic_8k_async.py eval --arm p1_async --plug randomwrite
python plastic_8k_async.py summarize                        # plastic_8k_async_results.json + .md
```

Notes:
- `--force` re-runs evals even when JSON exists; `--rebuild-assets` recomputes
  boundaries/windows/episodes/leakage (bundled, normally not needed).
- **Resume**: re-run `bash rental_plastic_async_run.sh` (or the individual
  `plastic_8k_async.py train --arm p1_async --resume` → `val` → `eval` → `summarize`).
  Checkpoints every 1,000 steps to `runs/plastic_8k_async/<arm>/ckpt.pt`; a completed
  checkpoint makes `train --resume` a no-op; existing eval/val JSONs are skipped.
- Optional on CUDA: `python plastic_8k_async.py train --arm p1_async --resume --prefetch`
  stages the next episode batch on a side CUDA stream from pinned memory (verified identical;
  no-op flag on CPU).
- Watch: `tail -f runs/plastic_8k_async/plastic_async_run.log`,
  `tail -f runs/plastic_8k_async/p1_async/train_log.jsonl` (loss, ce_ntp, ce_ep, ce_long/short,
  gate stats + `L*.commit_delay_tokens`, `L*.read_staleness_mean/max`, tok/s).
- Re-run the local audit / benchmark on the instance if wanted:
  `python plastic_8k_audit.py --device cuda` → `runs/plastic_8k_async/audit.json`;
  `python plastic_8k_async.py bench --device cuda`.

## Expected runtimes and cost

Local steady-state on RTX 3050 4 GB: p0/p0b 0.11 s/step, p1_sync 0.47 s/step, p1_async
0.78–0.82 s/step (~1.7× sync; chunk-commit runs 4 sub-chunk passes per 256-token chunk).
On a Linux RTX 4090 the same ~4–8× launch-overhead/wider-SM reduction as the parent runbook is
expected (sync plastic p1 45–70 min; async p1_async ≈ 70–110 min).

| stage | count | estimate on a 4090 24 GB (Linux) |
|---|---|---|
| dev ruler check + leakage audit | 1 | ~5 min (CPU-bound) |
| train 280M p0 / p1_sync (only if parent run not present) | 0–2 | ~20–30 min (p0), ~45–70 min (p1_sync) |
| train 280M p1_async (always) | 1 | ~70–110 min |
| val NLL (p1_async, p1_sync) | 0–2 | ~1–2 min total |
| 8k dev ruler evals (p1_async + 4 plugs + p1_sync [+ p0]) | 5–7 | ~1–2 min each |
| summarize (paired stats, 29 books, 4,000 bootstraps) | 1 | ~2–5 min (CPU) |
| **total, parent p0/p1 present** | | **≈ 1.3–2 h** |
| **total, standalone** | | **≈ 2.5–3.5 h** |

Cost at US$0.50–0.90/h for a 24 GB RTX 4090: **≈ US$0.7–1.8** (parent present) /
**≈ US$1.3–3.2** (standalone). **Suggested hard cap: 2.25 h ≈ US$2 when reusing the parent
run; 4 h ≈ US$3.6 standalone** (the run is fully resumable; stopping at the cap loses nothing
beyond wall time). Prefer an interruptible/spot instance. Disk: data+assets ≈ 130 MB,
checkpoints ≈ 60 MB each → allow ≥ 2 GB free.

Warning signs: if `tok/s` is below ~8k on a 4090 for `p1_async` (or ~10k for `p1_sync`), check
`device cuda` in the log header and that you are not on a CPU-only box.

## Download list (back to the local repo)

Required (small):
```
plastic_8k_async_results.json
plastic_8k_async_results.md
runs/plastic_8k_async/plastic_async_run.log
runs/plastic_8k_async/evals/            # eval_p1_async.json, eval_p1_async_plug_<plug>.json, eval_p1_sync.json [, eval_p0.json copy]
runs/plastic_8k_async/val/val_<arm>.json
runs/plastic_8k_async/<arm>/train.json  train_log.jsonl  run_meta.json
```
If standalone mode trained p0/p1_sync, also download `runs/plastic_8k/evals/eval_p0.json`,
`runs/plastic_8k/val/val_p0.json`, `runs/plastic_8k/p0/train.json` etc.

Optional (large, gitignored): `runs/plastic_8k_async/p1_async/ckpt.pt` (~60 MB) — copy into
the local repo at the same relative path, then `python3.13 plastic_8k_async.py summarize`
reproduces the results JSON/MD and `python3.13 plastic_8k_async.py eval --arm p1_async --force`
re-scores locally.

Local after download: `python3.13 plastic_8k_async.py summarize` and
`python3.13 -m unittest tests.test_plastic_8k_async -v`.

## What counts as a result (pre-registered)

Paired comparison on the frozen 8k development ruler, primary endpoint **`recall_far`
span-exact top-1**, Holm m = 2 over `p1_async − p1_sync` and `p1_async − p0`:
`p1_async` is justified iff it (1) beats or equals `p1_sync` — superiority (positive diff,
book-cluster CI excluding 0, task CI excluding 0, Holm McNemar p < .05) or non-inferiority
(cluster CI lower bound > −5.0 pp and NLL/token cluster-CI upper bound < +0.10) — and (2) does
no harm vs sync on `cloze_open`, `cloze_mc`, `recall_near` top-1 (no cluster CI below 0 with
Holm m = 3 McNemar p < .05) and `lm_block` BPB (block-bootstrap CI lower bound not > 0).
Verdicts: `ASYNC_JUSTIFIED_SUPERIOR`, `ASYNC_JUSTIFIED_NONINFERIOR`, else
`ASYNC_NULL_OR_WORSE` (honest negative). Sync remains the default implementation unless async
is superior (no compute benefit was measured). Single seed 20261224: positives are
`PILOT_POSITIVE_PENDING_REPLICATION` and need seed 20261225 replication. Suite v2 stays
blind/untouched; frozen 16k v1 remains the later confirmation ruler.
