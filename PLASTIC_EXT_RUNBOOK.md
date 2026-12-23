# PLASTIC EXT RUNBOOK — 8k plastic pilot extension (paraphrased / abstract episodes) on a rented 24 GB GPU

One-shot, resumable execution of card `t_b6002d79`: the episode/objective-reform extension of
the 8k from-scratch plastic-pathway pilot. Same 8k backbone / config / data / budget as the
parent pilot (68,359 steps × 4,096 tokens = **280.0M tokens**, seed 20261224, 8 NTP windows +
2 × 1,024-token episodes per step). The only change is the episode objective mixture:

- **p1_literal_only** = the **parent p1 run** (100 % literal episodes) — reused, not retrained;
  it is `runs/plastic_8k/p1/ckpt.pt` produced by the parent bundle `dist/plastic_8k.tgz`.
- **p1_mixed** = p1 architecture trained with **50 % literal / 25 % paraphrase / 25 % role-binding
  (abstract)** episodes.
- **p1_random_episodes** = p1 architecture trained on the **random-target control** plan (gold =
  random train-only span absent from the episode stream).
- **p2_mixed** (optional, `--with-p2-mixed`) = generic fast-weight ablation on the mixed plan.

All arms are evaluated on the **8k development ruler v2** (1,102 tasks = frozen v1's 696 tasks
verbatim + new `recall_para` 232 + `recall_role` 174), with eval-time plug-in controls and a
single paired-statistics summary (`plastic_8k_ext_results.json/.md`). Everything is built and
smoke-tested locally; this runbook is only about running the prepared bundle. Nothing here
spends money automatically — rent the instance yourself, then run one command.

Pre-registered protocol: `plastic_8k_ext_protocol.md` (immutable for this card; do not tune on
the ruler after seeing results).

## Bundle

`dist/plastic_8k_ext_episodes.tgz` (manifest `dist/plastic_8k_ext_manifest.json` with sha256 of
every file; 80.6 MB, 49 files — exact bundle sha256 in the manifest `bundle_sha256`). Unpack
**at the same instance/directory root** where the parent bundle was already run:

```
plastic_8k_ext/rental_plastic_ext_run.sh          # one-shot runner (this runbook's commands)
plastic_8k_ext/PLASTIC_EXT_RUNBOOK.md  plastic_8k_ext_protocol.md
plastic_8k_ext/plastic_8k_ext.py  plastic_8k_ext/episodes_8k_ext.py  plastic_8k_ext/plastic_8k.py
plastic_8k_ext/build_gs_8k_dev.py  plastic_8k_ext/build_gs_8k_dev_v2.py  plastic_8k_ext/train_cortex.py
plastic_8k_ext/general_semantics.py  plastic_8k_ext/general_semantics_v2.py
plastic_8k_ext/stats_conventions.py  plastic_8k_ext/corpus_v2.py
plastic_8k_ext/configs/plastic_8k_ext.json  configs/gs8k_dev_v2.json  configs/plastic_8k.json
plastic_8k_ext/tests/test_plastic_8k.py  tests/test_plastic_8k_episodes.py
plastic_8k_ext/general_semantics_8k_dev_v2_tasks.jsonl (+ .meta.json)   # frozen ruler v2 (1,102 tasks)
plastic_8k_ext/general_semantics_8k_dev_tasks.jsonl (+ .meta.json)      # frozen ruler v1 (unchanged)
plastic_8k_ext/runs/gs8k_dev/ext/episodes_ext.npz         # mixed plan (136,718 episodes)
plastic_8k_ext/runs/gs8k_dev/ext/episodes_ext_random.npz  # random-target control plan (136,718)
plastic_8k_ext/runs/gs8k_dev/ext/leakage_ext.json         # shingle/integrity/template audit
plastic_8k_ext/runs/gs8k_dev/{train_boundaries,windows,episodes,leakage,heldout_books}  # parent assets
plastic_8k_ext/corpus_v2/v2_8k/{train.bin,val.bin,meta.json}  corpus_v2/bpe_8k.json  corpus_v2/meta.json
plastic_8k_ext/runs/plastic_8k_ext/{smoke,sanity.json}    # local smoke/sanity evidence
```

Expected layout on the instance (parent bundle unpacked as `plastic_8k/`, run once):

```
<root>/plastic_8k/     # parent bundle after `bash rental_plastic_run.sh`:
                       #   runs/plastic_8k/{p0,p0b,p1,p2}/ckpt.pt  (p1 = p1_literal_only)
<root>/plastic_8k_ext/ # this bundle; cd here and run `bash rental_plastic_ext_run.sh`
                       #   (it reads ../plastic_8k/runs/plastic_8k/<arm>/ckpt.pt)
```

If you unpack both into one merged directory, the same relative path
(`runs/plastic_8k/<arm>/ckpt.pt`) is found automatically — the extension looks for the parent
checkpoint in `<ext>/runs/plastic_8k/<arm>/`, `<ext>/../plastic_8k/runs/plastic_8k/<arm>/` and
`<ext>/../runs/plastic_8k/<arm>/` (first existing wins).

Not in the bundle on purpose: any existing checkpoint (training is from scratch only), the
frozen 16k suites v1/v2 (v2 stays blind/untouched), book text, per-arm checkpoints.

Local verification already done:
- frozen 8k dev ruler v1 **unchanged** (`build_gs_8k_dev.py --check`, 696 tasks, sha
  `013f9f75d411…`); ruler v2 built and frozen (`build_gs_8k_dev_v2.py --check`, 1,102 tasks,
  sha `51bc21c9cd86…`; v1 subset byte-identical to v1; para relations morphological 167 /
  synonym 46 / orthographic-case 19; every recall_para item has the gold absent from its
  stream; every recall_role item has bindings ≥ 300 tokens before the query and a unique value);
- extension plans: literal **68,378**, paraphrase **34,180**, abstract **34,160** (stratified
  50/25/25 per slot; 18 emergency fallbacks converted to literal); recorded degenerate literal
  fallbacks for paraphrase **7,422** (21.7 %; 1,998 long / 5,424 short); relaxed/wide abstract
  episodes **1,043** (3.1 %; 80 `wide`); effective composition 50.0 % literal / 25.0 %
  paraphrase (78.3 % genuine / 21.7 % degenerate) / 25.0 % role-binding (96.9 % strict);
- 16-token shingle audit of **every** materialized extension episode stream (mixed 136,718 +
  random 136,718) vs the 29 dev books: **0 hits**; 0 boundary violations; 0 integrity failures;
  frozen v1/v2 template disjointness: 0 role-glyph occurrences in frozen templates, no template
  string introduced;
- **19** new CPU unit tests pass (`tests/test_plastic_8k_episodes.py`, 36 s); parent 16 tests and
  the full suite keep passing;
- tiny-model sanity (d 64, 2 layers, p1, 30 steps, fixed 12 ext steps): loss 18.06 → 15.36,
  all three episode variants seen, `gate_a/gate_b` gradients non-zero;
- 2-step 8k GPU smoke per extension arm on the local RTX 3050 4 GB (bf16, from scratch): finite
  losses; `p1_mixed` 18.69 → 18.05, `p1_random_episodes` 18.21 → 17.31, `p2_mixed` 18.69 → 18.04;
  steady step time 0.41 s (`p1_mixed`), 0.42 s (`p1_random_episodes`), 0.33 s (`p2_mixed`) —
  same as the parent p1 0.38 s / p2 0.33 s; peak VRAM 0.92–1.01 GB;
- extracted bundle: `build_gs_8k_dev.py --check` + `build_gs_8k_dev_v2.py --check` OK, tests OK.

## Exact commands on the instance

```bash
# 0) prerequisite: the parent bundle already ran (runs/plastic_8k/p1/ckpt.pt exists)
tar xzf plastic_8k_ext_episodes.tgz
cd plastic_8k_ext
# 1) environment check (most Vast PyTorch images already have torch + CUDA)
python -c "import torch, numpy, tokenizers; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
# 2) ONE-SHOT RUN (resumable; logs to runs/plastic_8k_ext/plastic_ext_run.log):
bash rental_plastic_ext_run.sh                    # core: p1_mixed + p1_random_episodes + evals + summarize
# bash rental_plastic_ext_run.sh --with-p2-mixed  # optional extra arm (p2_mixed)
```

The script runs, in order:

```bash
python build_gs_8k_dev.py --check        # frozen v1 ruler unchanged (stops if altered)
python build_gs_8k_dev_v2.py --check     # frozen v2 ruler sha + boundaries
python episodes_8k_ext.py leakage        # re-audit ext plans vs the 29 dev books (~3-5 min CPU; --skip-leakage to skip)
python plastic_8k_ext.py train --arm p1_mixed --resume            # 279,998,464 tokens
python plastic_8k_ext.py val   --arm p1_mixed
python plastic_8k_ext.py train --arm p1_random_episodes --resume  # 279,998,464 tokens
python plastic_8k_ext.py val   --arm p1_random_episodes
python plastic_8k_ext.py eval  --arm p1_literal_only              # parent p1 ckpt on ruler v2
python plastic_8k_ext.py eval  --arm p1_mixed
python plastic_8k_ext.py eval  --arm p1_random_episodes
python plastic_8k_ext.py eval  --arm p0                           # optional: if ../plastic_8k/runs/plastic_8k/p0/ckpt.pt exists
python plastic_8k_ext.py eval  --arm p0b                          # optional
python plastic_8k_ext.py eval  --arm p2                           # optional
python plastic_8k_ext.py eval  --arm p1_mixed --plug gateoff      # eta := 0 (pure backbone)
python plastic_8k_ext.py eval  --arm p1_mixed --plug gate1        # eta := 1
python plastic_8k_ext.py eval  --arm p1_mixed --plug stateoff     # state reset every 256-token chunk
python plastic_8k_ext.py eval  --arm p1_mixed --plug randomwrite  # learned gates, v permuted within chunk
python plastic_8k_ext.py summarize                                # plastic_8k_ext_results.json + .md
```

Notes / options:
- `--force` re-runs evals even when the JSON exists; `--rebuild-assets` recomputes the ext plans
  and leakage audit (slow; plans are bundled); `--skip-leakage` trusts the bundled audit.
- **Resume**: re-run `bash rental_plastic_ext_run.sh`; training checkpoints every 1,000 steps to
  `runs/plastic_8k_ext/<arm>/ckpt.pt`; completed arms are a no-op; existing eval JSONs skipped.
- Watch progress: `tail -f runs/plastic_8k_ext/plastic_ext_run.log`,
  `tail -f runs/plastic_8k_ext/<arm>/train_log.jsonl` (loss, ce_ntp, ce_ep, per-variant CE
  `per_kind` = 0 literal / 1 paraphrase / 2 abstract, `ep_types`, gate stats, tok/s).
- Manual single-stage example: `python plastic_8k_ext.py train --arm p1_mixed --resume --max-seconds 600`.
- Eval of the parent checkpoints (`p0`, `p0b`, `p2`, and `p1_literal_only` = `p1`) searches
  `<ext>/runs/plastic_8k/<arm>/ckpt.pt`, `<ext>/../plastic_8k/runs/plastic_8k/<arm>/ckpt.pt` and
  `<ext>/../runs/plastic_8k/<arm>/ckpt.pt` (first existing wins) — no copying needed.

## Expected runtimes and cost

Local steady-state measurements from the parent (RTX 3050 4 GB, Windows, bf16 + fp32 plastic
math): p1 0.38 s/step; the extension changes only the episode streams (same tensor shapes and
same 2 × 4 × 256 chunks), so step cost is unchanged (smoke confirms it).

| stage | count | estimate on a 4090 24 GB (Linux) |
|---|---|---|
| ruler checks + ext leakage audit | 1 | ~3–6 min (CPU-bound) |
| train 280M tokens `p1_mixed` / `p1_random_episodes` | 2 | ~45–70 min each (plastic layers) |
| train `p2_mixed` (optional) | 1 | ~45–70 min |
| val NLL per new arm | 2–3 | ~1 min total |
| v2 evals (1,102 tasks, chunked streaming; `p1_literal_only`, `p1_mixed`, `p1_random_episodes`, optional p0/p0b/p2/p2_mixed) | 3–7 | ~6–10 min each |
| plug-in evals (`p1_mixed@gateoff/gate1/stateoff/randomwrite`, optional p2_mixed) | 4–6 | ~25–60 min total |
| summarize (paired stats, 29 books, 4,000 bootstraps) | 1 | ~3–6 min (CPU) |
| **total (core)** | | **≈ 2.5–3.7 h** |
| **total (with p2_mixed)** | | **≈ 3.5–5 h** |

Cost: at US$0.50–0.90/h for a 24 GB RTX 4090 instance → **≈ US$1.3–3.3 core / US$1.8–4.5 with
p2_mixed**. **Suggested hard budget cap: 4 h core (≈ US$3.6), 5.5 h with p2_mixed** (set a
Vast/hourly cap or watch the clock; the run is fully resumable — stopping at the cap costs
nothing beyond the time already used). Prefer an interruptible/spot instance. Disk:
data+assets ≈ 140 MB in this bundle beyond the parent's, 2–3 new checkpoints ≈ 60 MB each.

Warning signs: if `tok/s` is below ~10k on a 4090, check `device cuda` in the log header. If
evals take > 15 min each, check `--no-amp` was not passed by accident.

## Download list (back to the local repo)

Required (small):
```
plastic_8k_ext_results.json
plastic_8k_ext_results.md
runs/plastic_8k_ext/plastic_ext_run.log
runs/plastic_8k_ext/evals/            # eval_v2_<arm>.json, eval_v2_<arm>__plug_<plug>.json
runs/plastic_8k_ext/val/val_<arm>.json
runs/plastic_8k_ext/<arm>/train.json  train_log.jsonl  run_meta.json
```
Optional (large, gitignored; only if you want to re-evaluate locally):
`runs/plastic_8k_ext/<arm>/ckpt.pt` (~60 MB each; copy into the local repo at the same relative
path, plus the parent `runs/plastic_8k/p1/ckpt.pt` for `p1_literal_only`, then
`python3.13 plastic_8k_ext.py summarize` reproduces the results JSON).

Local after download: `python3.13 plastic_8k_ext.py summarize` (statistics only) and
`python3.13 -m unittest tests.test_plastic_8k_episodes -v`.

## What counts as a result (pre-registered)

Per `plastic_8k_ext_protocol.md`, on the frozen 8k development ruler v2:
**extension primary endpoint = `recall_para` span-exact top-1** (literal copy impossible by
construction; cf. `recall_role` for the abstract mechanism):

- **H1**: `p1_mixed` must beat **`p1_literal_only`** (the parent p1 run) AND
  **`p1_random_episodes`** on `recall_para` top-1 with a positive difference whose book-cluster
  bootstrap CI (29 books) and task-bootstrap CI both exclude 0 and whose Holm-adjusted (m=4
  confirmatory family c1..c4) exact McNemar p < .05.
- **H2**: `p1_mixed` > `p1_literal_only` on `recall_role` top-1 with the same criterion.
- **No harm** (required with the gain): `cloze_open`, `cloze_mc`, `recall_near`, `recall_far`
  top-1 (Holm m=2 per family vs `p1_literal_only` and `p1_random_episodes`) and `lm_block` BPB
  (block-bootstrap CI lower bound not > 0). `recall_far` (c4) is the retention check.
- Verdicts: `PILOT_POSITIVE_PENDING_REPLICATION` / `PILOT_POSITIVE_WITH_HARM` / `HARM` / `NULL`;
  `abstract_mechanism_learned` reported separately. Single seed (20261224): any positive needs
  replication at seed 20261225 before a claim; the frozen 16k suites stay untouched (v1
  confirmation, v2 blind). Honest negatives are expected and accepted.

## Known limitations (from the protocol)

- `recall_role` is a format-transfer/mechanism family: the role-binding grammar is introduced
  by this reform, so literal-only/p0/p2 models are at chance by design; a gain there proves the
  mechanism was learned, not general language competence. `recall_para` is the primary endpoint.
- The paraphrase relation is a fixed pre-registered table (inflection rules + 59 irregular
  families + case + 93 synonym groups); a gain shows generalisation to held-out books under this
  relation, not to arbitrary paraphrase.
- Degenerate fallbacks are recorded per episode in the plan and counted in the audit: 21.7 % of
  paraphrase training episodes (mostly the short/attention-reachable slot) fall back to a literal
  exact-copy episode; 3.1 % of role-binding episodes use the relaxed value pool / wide binding
  region. The ruler's `recall_para` / `recall_role` tasks contain no fallbacks.
- The ruler is a **development** ruler built from the 29 held-out v2_8k books, not the frozen
  16k v1; MDE at n=232 (`recall_para`) is ~4.4–13 pp and at n=174 (`recall_role`) ~5.1–15 pp
  depending on base rate — small effects are underpowered. Single seed, single dose (280M
  tokens), 8k tier only.
