# PATHWAYS RUNBOOK — integrated pathways pilot on a rented 24 GB GPU

One-shot, resumable execution of card `t_d4b2ea2b`: 9 matched conditions (4 primaries + 5
content-specific controls) at **37,355,520 tokens each** (10.0 % of the base budget), retention
guards, frozen-v1 evals, 5 eval-time plug-in controls and a single results summary. Everything
is built and smoke-tested locally; this runbook is only about running the prepared bundle.
Nothing here spends money automatically — rent the instance yourself, then run one command.

Pre-registered protocol: `pathways_16k_protocol.md` (immutable for this card; do not tune on
v1 after seeing results).

## Bundle

`dist/pathways_16k.tgz` (≈ 210 MB, manifest in `dist/pathways_16k_manifest.json` with sha256 of
every file). Unpack at the instance root — the same relative layout the code expects:

```
rental_pathways_run.sh                     # one-shot runner (this runbook's commands)
PATHWAYS_RUNBOOK.md  pathways_16k_protocol.md
pathways_16k.py  arch_v2.py  train_cortex.py  sleep_cortex.py  general_semantics.py  stats_conventions.py
configs/pathways_16k.json                  # documentation mirror of the pre-registered run constants
requirements-rental.txt
tests/test_pathways_16k.py
runs/pathways_16k/merged_base.pt           # merged 16k cortex (best.pt + sleep_lora.pt), 33,694,208 params, ~168 MB
runs/pathways_16k/windows.json             # 9,120 x 16 deterministic train-only window stream (precomputed)
runs/pathways_16k/episodes.npz             # 36,480 deterministic episodes (masked-span / in-context copy)
runs/pathways_16k/manifest.json            # shas of inputs + base reproduction reference
runs/metal_16k/meta_learning/train_boundaries.json   # train-book token boundaries (for retrieval book ids)
corpus_v2/v2_16k/train.bin  val.bin  meta.json       # train-only tokenized v2_16k data (train 91 MB, val 4.4 MB)
corpus_v2/bpe_16k.json  corpus_v2/meta.json
general_semantics_tasks.jsonl  general_semantics_tasks.meta.json   # frozen v1 tasks (444) + meta (sha checked)
data/general_semantics_books/pg*.ids.npy   # frozen v1 books (leakage/coverage checks only; no text needed)
```

Not in the bundle on purpose: suite v2 tasks (stays blind), v1/v2 book text, `best.pt`
(404 MB, replaced by the verified `merged_base.pt`), the retrieval store and per-condition
checkpoints (both rebuilt on the instance).

Local verification already done (see `runs/pathways_16k/smoke/*.json` locally):
- merged base reproduces frozen v1 exactly: open **4/144** (NLL 6.4178), MC **104/144**,
  paraphrase **0/144** (NLL 11.5577), lm_block **BPB 1.3507** / top-1 0.3295;
- 2-step GPU smoke for all 9 conditions: finite losses, peak VRAM 1.0–1.2 GB (RTX 3050 4 GB),
  ≤ 10 s each; tiny-model 40-step sanity: loss decreases for all 9 conditions;
- 41 unit/CPU tests pass (`tests/test_pathways_16k.py`).

## Exact commands on the instance

```bash
# 1) upload the bundle (Vast/Ollama upload, scp, rsync …), then:
tar xzf pathways_16k.tgz
cd pathways_16k            # bundle root (contains rental_pathways_run.sh)
# 2) environment check (most Vast PyTorch images already have torch + CUDA)
python -c "import torch, numpy, tokenizers; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
# torch missing/CPU wheel: python -m pip install torch --index-url https://download.pytorch.org/whl/cu124
# tokenizers missing: python -m pip install tokenizers   (requirements-rental.txt lists both)
# 3) ONE-SHOT RUN (resumable; logs to runs/pathways_16k/pathways_run.log):
bash rental_pathways_run.sh
```

The script runs, in order:

```bash
python pathways_16k.py store                                  # train-only RETRO chunk store (~10 s CPU/GPU)
python pathways_16k.py eval --condition base --require-base   # base must reproduce frozen v1 (stops if not)
python pathways_16k.py guard --condition base                 # base trainer-val NLL reference
# for each cond in c0_ntp c1_objective c1_randomspan c2_copy c2_shuffled c3_retro c3_random c3_wrongbook c3_noretrieval:
python pathways_16k.py train --condition <cond> --resume      # 37,355,520 tokens (9,120 x 16 x 256)
python pathways_16k.py guard --condition <cond>               # val dNLL <= +0.02, rollback on failure
python pathways_16k.py eval --condition <cond>                # frozen v1: cloze_open, cloze_mc, paraphrase, lm_block
python pathways_16k.py eval --condition c2_copy  --plug gateoff
python pathways_16k.py eval --condition c2_copy  --plug gate1
python pathways_16k.py eval --condition c3_retro --plug random
python pathways_16k.py eval --condition c3_retro --plug wrongbook
python pathways_16k.py eval --condition c3_retro --plug none
python pathways_16k.py summarize                              # pathways_16k_results.json + .md
```

Notes / options:
- `--force` re-runs evals even when the JSON exists; `--skip-store` reuses an existing
  `runs/pathways_16k/retro_store.npz`. Both are optional flags to `rental_pathways_run.sh`.
- **Resume**: if the instance is preempted or you stop it, re-run `bash rental_pathways_run.sh`
  (or `python pathways_16k.py train --condition <cond> --resume` then `guard` then `eval`).
  Training checkpoints every 400 steps to `runs/pathways_16k/<cond>/ckpt.pt`; a completed
  checkpoint makes `train --resume` a no-op; existing eval JSONs are skipped.
- **Retention rollback**: if a condition's `Δval NLL > +0.02`, its checkpoint is moved to
  `runs/pathways_16k/rejected/`, the guard JSON records `rolled_back: true`, the condition is
  skipped in eval and reported in `pathways_16k_results.json` (`bars.<arm>.verdict =
  not_evaluated`, reason `rolled_back_retention_failed`). The script continues.
- Watch progress: `tail -f runs/pathways_16k/pathways_run.log`,
  `tail -f runs/pathways_16k/<cond>/train_log.jsonl`.
- Manual single-stage example (if you want to run conditions by hand):
  `python pathways_16k.py train --condition c1_objective --resume` (add `--max-seconds 600` to
  chunk a long run; the script prints tok/s each 50 steps).

## Expected runtimes (RTX 4090 24 GB class) and cost

Local measurements (RTX 3050 4 GB, bf16): steady-state train step 0.2–0.5 s per 4,096 tokens
(8–20k tok/s at batch 16), base guard (5,760 val windows = 1.47M tokens) 96 s, frozen-v1 eval
≈ 25 s per condition, RETRO evaluation adds ~1–2× on eval calls (retrieval overhead in the
training loop was small in the smoke; budget 1.5× worst case).

| stage | count | estimate on a 4090 |
|---|---|---|
| store build | 1 | ~10 s |
| base eval + base guard | 1 + 1 | ~1 min |
| train 37.36M tokens (c0/c1 arms) | 5 | ~3–4 min each |
| train 37.36M tokens (c2 copy arms, c3 retro arms) | 4 | ~4–6 min each (copy mixture / retrieval overhead) |
| guards | 9 | ~10–20 s each |
| frozen-v1 evals | 15 (9 conditions + 5 plug-ins + base) | ~15–40 s each (c3 with retrieval ~1–2 min) |
| summarize | 1 | ~1–3 min (CPU statistics) |
| **total** | | **≈ 60–90 min** |

Cost: at US$0.50–0.90/h for a 24 GB RTX 4090 instance → **≈ US$0.5–1.5** for a full clean
session. **Suggested hard budget cap: 2.5 h ≈ US$2** (set a Vast/hourly cap or watch the clock;
the run is fully resumable, so stopping at the cap costs nothing beyond the time already used).
Prefer an interruptible/spot instance. Disk: store 257 MB + 9 checkpoints × ~400 MB while
training (completed ones are ~135–170 MB) → allow ≥ 6 GB free.

Warning signs: if `tok/s` in `train_log.jsonl` is below ~15k on a 4090, check that CUDA is
really used (`device cuda` in the log header) and you did not land on a CPU-only box.

## Download list (back to the local repo)

Required (small):
```
pathways_16k_results.json
pathways_16k_results.md
runs/pathways_16k/pathways_run.log
runs/pathways_16k/evals/                # eval_base.json, eval_<cond>.json, eval_<cond>_plug_<plug>.json
runs/pathways_16k/guards/               # guard_base.json, guard_<cond>.json (rollbacks included)
runs/pathways_16k/<cond>/train.json     # per-condition training summary (tokens, tok/s, history)
runs/pathways_16k/<cond>/train_log.jsonl
runs/pathways_16k/store_meta.json
```
Optional (large, gitignored; only if you want to re-evaluate or inspect weights locally):
`runs/pathways_16k/<cond>/ckpt.pt` (~135–170 MB each; copy into the local repo at the same
relative path, then `python3.13 pathways_16k.py summarize` reproduces the results JSON,
`python3.13 pathways_16k.py eval --condition <cond> --force` re-scores locally).

Local after download: `python3.13 pathways_16k.py summarize` (statistics only) and
`python3.13 -m unittest tests.test_pathways_16k -v`.

## What counts as a result (pre-registered)

Per arm vs matched `c0_ntp` on frozen v1, the bar is in `pathways_16k_protocol.md`: cloze_open
top-1 book-cluster CI > 0 AND McNemar p < .05 after Holm (m=3), NLL gain (cluster + task CI
upper < 0), content-specific vs its control(s) (Holm m=5) and retention OK; `c3_retro` must
also beat its eval-time `random`/`wrongbook`/`none` plug-ins on cloze_open NLL. `cloze_mc`,
paraphrase and lm_block are secondary; any MC regression is reported. Honest negatives are
expected and accepted. **Do not run suite v2 unless an arm clears the v1 bar**; if one does,
the untuned v2 replication (with and without the flagged pg1122 book) is a separate active-
session step with the v2 assets, not part of this bundle.

## Known limitations (unchanged from the protocol)

Copyable coverage on frozen-v1 cloze families is ~0 % (0/144 open, 0/144 MC, 1/144 paraphrase;
lm_block 99.78 %), so C2 is primarily a mechanism check on lm_block plus an honest cloze test;
C3's retrieval index is lexical (hashed TF-IDF unigram+bigram) and its gold-span retrieval
coverage is reported before any claim; single seed, single dose, MDE 5.42 pp (open) / 14.78 pp
(MC) at n=144.
