# PLASTIC RUNBOOK — 8k from-scratch plastic-pathway pilot on a rented 24 GB GPU

One-shot, resumable execution of card `t_b68d52d0`: 4 matched from-scratch 8k models
(p0 plain 13.87M, p0b parameter-matched plain 14.64M, p1 excitatory glutamatergic fast-weight
pathway 14.66M, p2 generic fast-weight ablation 14.66M), **280.0M tokens each** on the same
deterministic data stream (8 NTP windows + 2 x 1024-token masked-recall episodes per step),
trainer-val NLL, evaluation on the frozen **8k development ruler** (696 tasks), 6 eval-time
plug-in controls and a single paired-statistics summary. Everything is built and smoke-tested
locally; this runbook is only about running the prepared bundle. Nothing here spends money
automatically — rent the instance yourself, then run one command.

Pre-registered protocol: `plastic_8k_protocol.md` (immutable for this card; do not tune on the
8k development ruler after seeing results).

## Bundle

`dist/plastic_8k.tgz` (manifest in `dist/plastic_8k_manifest.json` with sha256 of every file).
Unpack at the instance root — the same relative layout the code expects:

```
rental_plastic_run.sh                     # one-shot runner (this runbook's commands)
PLASTIC_RUNBOOK.md  plastic_8k_protocol.md
plastic_8k.py  build_gs_8k_dev.py  train_cortex.py  general_semantics.py  stats_conventions.py  corpus_v2.py
configs/plastic_8k.json  configs/gs8k_dev.json
requirements-rental.txt  tests/test_plastic_8k.py
general_semantics_8k_dev_tasks.jsonl  general_semantics_8k_dev_tasks.meta.json   # frozen 8k dev ruler (696 tasks)
runs/gs8k_dev/train_boundaries.json    # 232 train-book token boundaries of v2_8k/train.bin
runs/gs8k_dev/windows.json             # 68,359 steps x (8 NTP windows + 2 episode anchors), precomputed
runs/gs8k_dev/episodes.npz             # 136,718 deterministic masked-recall episodes (long/short)
runs/gs8k_dev/leakage.json             # 16-token shingle audit vs the 29 dev books: 0 hits
runs/gs8k_dev/heldout_books.npz        # 29 held-out dev books as uint16 ids (eval/leakage only)
corpus_v2/v2_8k/train.bin  val.bin  meta.json   # train-only tokenized v2_8k data (train 98 MB, val 4.7 MB)
corpus_v2/bpe_8k.json  corpus_v2/meta.json      # 8k tokenizer + corpus split meta
runs/plastic_8k/smoke/smoke_*.json  runs/plastic_8k/sanity.json   # local smoke/sanity evidence
runs/gs8k_dev/bundle_manifest.json     # sha256 of every bundled file
```

Not in the bundle on purpose: any existing checkpoint (training is from scratch only), the
16k frozen suites v1/v2 (v2 stays blind/untouched), book text, dev ruler generation inputs
(books are re-encoded from `heldout_books.npz`; `build_gs_8k_dev.py --check` verifies the
frozen tasks without book text), per-arm checkpoints (created on the instance).

Local verification already done:
- frozen 8k dev ruler: 696 tasks, sha256 `013f9f75d411…`; `build_gs_8k_dev.py --check` OK;
  29 books disjoint from train and from v1/v2; every cloze item exact-boundary checked; no
  gold span contains the training sentinel id;
- training assets: 16-token shingle leakage audit 0/546,872 NTP windows and 0/136,718 episode
  streams hitting the 29 dev books; 0 boundary violations; 859/136,718 episode fallbacks
  (0.63 %);
- 16 CPU unit tests pass (`tests/test_plastic_8k.py`), including exact backbone-init identity
  with `train_cortex.CortexLM`, param counts (p0 13,870,848; p0b 14,644,992; p1/p2 14,658,832;
  added 787,984), sequential-reference equivalence of the parallel fast-weight read, the
  streaming state carry, gateoff/stateoff plug behaviour, episode materialization, tiny-model
  loss decrease with non-zero gate gradients, and summarize/verdict wiring;
- tiny-model sanity (d=64, 2 layers, 40 steps, CPU): loss decreases for p0, p1 and p2;
  gradients reach `gate_a/gate_b` (p1) and `lam_logit/step_logit` (p2);
- 2-step 8k GPU smoke per arm on the local RTX 3050 4 GB (bf16): finite losses, peak VRAM
  0.64–1.01 GB, loss step 2: p0 16.07, p0b 15.17, p1 16.07, p2 16.07 (random init, from
  scratch — no existing checkpoint loaded); steady step time 0.11 s (p0/p0b), 0.38 s (p1),
  0.33 s (p2).

## Exact commands on the instance

```bash
# 1) upload the bundle (Vast/Ollama upload, scp, rsync …), then:
tar xzf plastic_8k.tgz
cd plastic_8k                 # bundle root (contains rental_plastic_run.sh)
# 2) environment check (most Vast PyTorch images already have torch + CUDA)
python -c "import torch, numpy, tokenizers; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
# torch missing/CPU wheel: python -m pip install torch --index-url https://download.pytorch.org/whl/cu124
# tokenizers missing: python -m pip install tokenizers   (requirements-rental.txt lists both)
# 3) ONE-SHOT RUN (resumable; logs to runs/plastic_8k/plastic_run.log):
bash rental_plastic_run.sh
```

The script runs, in order:

```bash
python build_gs_8k_dev.py --check                 # frozen 8k dev ruler sha + boundaries (stops if altered)
python plastic_8k.py leakage                       # re-audit training assets vs the 29 dev books (needs ~5 min CPU)
# for arm in p0 p0b p1 p2:
python plastic_8k.py train --arm <arm> --resume    # 279,998,464 tokens (68,359 x 4,096)
python plastic_8k.py val   --arm <arm>             # fixed 960-window val grid, v2_8k/val.bin
python plastic_8k.py eval  --arm <arm>             # 8k dev ruler: cloze_open, cloze_mc, recall_far, recall_near, lm_block
python plastic_8k.py eval --arm p1 --plug gateoff     # eta := 0 (pure backbone)
python plastic_8k.py eval --arm p1 --plug gate1       # eta := 1 (writes always on)
python plastic_8k.py eval --arm p1 --plug stateoff    # state reset every 256-token chunk
python plastic_8k.py eval --arm p1 --plug randomwrite # learned gates, value vectors permuted within chunk
python plastic_8k.py eval --arm p2 --plug stateoff
python plastic_8k.py eval --arm p2 --plug randomwrite
python plastic_8k.py summarize                     # plastic_8k_results.json + .md
```

Notes / options:
- `--force` re-runs evals even when the JSON exists; `--rebuild-assets` recomputes
  boundaries/windows/episodes/leakage (slow; assets are bundled, so not needed normally).
- **Resume**: if the instance is preempted or you stop it, re-run `bash rental_plastic_run.sh`
  (or `python plastic_8k.py train --arm <arm> --resume` then `val` then `eval`). Training
  checkpoints every 1,000 steps to `runs/plastic_8k/<arm>/ckpt.pt`; a completed checkpoint
  makes `train --resume` a no-op; existing eval/val JSONs are skipped.
- Watch progress: `tail -f runs/plastic_8k/plastic_run.log`,
  `tail -f runs/plastic_8k/<arm>/train_log.jsonl` (loss, ce_ntp, ce_ep, ce_long/ce_short,
  gate stats per log interval, tok/s).
- Manual single-stage example: `python plastic_8k.py train --arm p1 --resume` (add
  `--max-seconds 600` to chunk a long run).
- The leakage re-audit takes ~5 min CPU; if you want to skip re-verification on a trusted
  bundled asset set, run training directly — the shipped `leakage.json` records the audit.

## Expected runtimes and cost

Local steady-state measurements (RTX 3050 4 GB, Windows, bf16 + fp32 plastic math, batch 8x256
NTP + 2x4x256 episodes per step): p0/p0b 0.11 s/step, p1 0.38 s/step, p2 0.33 s/step. The
plastic layers are launch-overhead-dominated (headless benchmark: one bio layer fwd+bwd ~25 ms
on Windows for any batch size 2–8); Linux/CUDA launch overhead and a 4090's wider SMs cut this
by roughly 4–8x.

| stage | count | estimate on a 4090 24 GB (Linux) |
|---|---|---|
| dev ruler check + leakage audit | 1 | ~5 min (CPU-bound) |
| train 280M tokens p0 / p0b | 2 | ~20–30 min each |
| train 280M tokens p1 / p2 | 2 | ~45–70 min each (plastic layers) |
| val NLL per arm | 4 | ~1 min total |
| 8k dev ruler evals (4 arms + 6 plugs) | 10 | ~1–2 min each (chunked streaming; lm_block 29x32 chunks) |
| summarize (paired stats, 29 books, 4,000 bootstraps) | 1 | ~2–5 min (CPU) |
| **total** | | **≈ 2–3.5 h** |

Cost: at US$0.50–0.90/h for a 24 GB RTX 4090 instance → **≈ US$1.5–3** for a full clean
session. **Suggested hard budget cap: 3.5 h ≈ US$3** (set a Vast/hourly cap or watch the
clock; the run is fully resumable, so stopping at the cap costs nothing beyond the time
already used). Prefer an interruptible/spot instance. Disk: data+assets ≈ 130 MB, 4
checkpoints ≈ 60 MB each → allow ≥ 2 GB free.

Warning signs: if `tok/s` in `train_log.jsonl` is below ~20k (p0/p0b) or ~10k (p1/p2) on a
4090, check that CUDA is really used (`device cuda` in the log header) and you did not land
on a CPU-only box. If plastic arms are >2x slower than the estimates, stop and resume on a
faster instance — checkpoints are portable.

## Download list (back to the local repo)

Required (small):
```
plastic_8k_results.json
plastic_8k_results.md
runs/plastic_8k/plastic_run.log
runs/plastic_8k/evals/                 # eval_<arm>.json, eval_<arm>_plug_<plug>.json
runs/plastic_8k/val/val_<arm>.json
runs/plastic_8k/<arm>/train.json
runs/plastic_8k/<arm>/train_log.jsonl
runs/plastic_8k/<arm>/run_meta.json
```
Optional (large, gitignored; only if you want to re-evaluate locally):
`runs/plastic_8k/<arm>/ckpt.pt` (~60 MB each; copy into the local repo at the same relative
path, then `python3.13 plastic_8k.py summarize` reproduces the results JSON and
`python3.13 plastic_8k.py eval --arm <arm> --force` re-scores locally).

Local after download: `python3.13 plastic_8k.py summarize` (statistics only) and
`python3.13 -m unittest tests.test_plastic_8k -v`.

## What counts as a result (pre-registered)

Per arm vs p0 on the 8k development ruler, the bar is in `plastic_8k_protocol.md`:
**primary endpoint `recall_far` span-exact top-1** — p1 must beat p0 AND p2 with a paired
book-cluster bootstrap (29 books) CI excluding 0, a task-bootstrap CI excluding 0, and
Holm-adjusted (m=4 over p1−p0, p1−p2, p2−p0, p0b−p0) exact McNemar p < .05; supporting NLL
gain vs both; **no harm** on cloze_open, cloze_mc, recall_near top-1 (no cluster CI below 0
with Holm McNemar p < .05) and on lm_block BPB (block-bootstrap CI lower bound not > 0).
p1 must also show reliance on the plastic state (learned > stateoff/gateoff/randomwrite).
`cloze_mc`, `cloze_near`, `lm_block` and the plug-in controls are reported in full; the
p1 vs p2 ablation is the mechanism question ("do the biological details matter?"). Honest
negatives are expected and accepted. Single-seed pilot (seed 20261224): any positive is
labelled `PILOT_POSITIVE_PENDING_REPLICATION` and requires replication at seed 20261225 before
any claim or 16k scale-up. Suite v2 stays blind/untouched; the frozen 16k v1 stays the later
confirmation ruler.

## Known limitations (unchanged from the protocol)

- The 8k development ruler is a new, hashed, pre-registered **development** suite (29 held-out
  v2_8k books; 174 cloze_open/mc, 232 recall_far, 87 recall_near, 29 lm_block), not the
  frozen 16k v1; MDE at n=174/232 is ~5–13 pp (cloze) / ~4–13 pp (recall_far) depending on
  the base rate — small effects are underpowered.
- `recall_far` places the fact 300–1000 tokens back in a natural book stream; a p0 model sees
  only the last 256 tokens, so p0's recall_far rate should be near a local-context guess —
  the bar is whether p1's plastic state supplies usable long-range recall without harming
  other families.
- The episodic training mixture is natural-token masked recall (no templates, no synthetic
  facts): slot 0 long-range (300–1000), slot 1 short-range (8–186); p1 and p2 receive the
  identical episode plan and loss.
- Single seed, single dose (280M tokens), 8k tier only; the plastic pathway is a research
  prototype and is not wired into chat.

## Addendum (card `t_cd6b1204`) — asynchronous/delayed plasticity variant + chunkwise & VRAM validation

This parent bundle (`dist/plastic_8k.tgz`) and everything above are unchanged. The follow-up
engineering card adds the **chunk-commit C=64 async/delayed plasticity arm** (`p1_async`) with
its **exact sync control** (`p1_sync` = parent `p1`), chunkwise-parallel validation and the
VRAM/CUDA-async audit. Its own pre-registered protocol is `plastic_8k_async_protocol.md`, its
runbook `PLASTIC_ASYNC_RUNBOOK.md`, its bundle `dist/plastic_8k_async.tgz` (42 files; sha256 in
`dist/plastic_8k_async_manifest.json`) with one-shot runner `rental_plastic_async_run.sh`; when the parent `p0`/`p1`
results are present they are reused (expected ≈ 1.3–2 h ≈ US$0.7–1.8, cap 2.25 h ≈ $2;
standalone ≈ 2.5–3.5 h, cap 4 h ≈ $3.6). Do not edit this parent protocol after seeing results.
