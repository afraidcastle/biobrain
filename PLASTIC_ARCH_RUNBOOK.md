# PLASTIC ARCH RUNBOOK — 8k plastic pilot architecture-reform extension on a rented 24 GB GPU

One-shot, resumable execution of card `t_aba6bdfd`: the frozen parent program (card
`t_b68d52d0`: p0 / p0b / p1 / p2, 4 × 280.0M tokens; run first if not already done, skipped
when complete) **plus** the 4 architecture-reform arms of this extension (3 pre-registered
structural variants), all evaluated on the frozen **8k development ruler** (696 tasks) with
the eval-time plug-in controls and one paired-statistics summary. Everything is built,
unit-tested and smoke-tested locally; this runbook is only about running the prepared bundle.
Nothing here spends money automatically — rent the instance yourself, then run one command.

Pre-registered protocol: `plastic_8k_arch_protocol.md` (arch extension) + `plastic_8k_protocol.md`
(frozen parent). Do not tune on the 8k development ruler after seeing results.

## The 4 new arms (iso-parameter at the parent p1/p2 budget 14,658,832, ±0.02 %)

| arm | layout | attention | plastic layers | d_ff | params | FLOPs/token |
|---|---|---|---|---|---|---|
| `p1_hybrid_replace` | V1 bio | 4/6 blocks full causal (blocks 1 & 4 replaced) | bio ×2 in the attention slot of blocks 1,4 | 1792 | 14,657,296 | 30.80M |
| `p2_hybrid_replace` | V3 generic ablation of V1 | same | generic ×2 | 1792 | 14,657,296 | 30.48M |
| `p1_attn_min` | V2 bio | 6/6 blocks local window 32 only | bio ×6 (after every block) | 1194 | 14,658,864 | 32.12M |
| `p2_attn_min` | V3 generic ablation of V2 | same | generic ×6 | 1194 | 14,658,864 | 31.14M |

Comparators stay the parent arms: `p0` 13,870,848 / `p0b` 14,644,992 (param-matched plain) /
`p1` bio side-paths 14,658,832 / `p2` generic side-paths 14,658,832. Same 8k tokenizer,
`v2_8k/train.bin` windows/episodes (frozen assets, unchanged), 68,359 × 4,096 = 279,998,464
tokens per arm, seed 20261224, same optimiser, same ruler, same statistics. Core plastic block
math and the frozen ruler v1 are unchanged; no new family was added.

## Bundle

`dist/plastic_8k_arch.tgz` (manifest `dist/plastic_8k_arch_manifest.json`, sha256 of every
file). **Self-contained** — it repeats the parent pilot files/assets so one upload is enough;
the parent bundle `dist/plastic_8k.tgz` is untouched. Unpack at the instance root:

```
plastic_8k_arch/
  rental_plastic_arch_run.sh          # one-shot runner (this runbook's commands)
  PLASTIC_ARCH_RUNBOOK.md  plastic_8k_arch_protocol.md  PLASTIC_RUNBOOK.md  plastic_8k_protocol.md
  plastic_8k_arch.py  plastic_8k.py   # arch module + frozen parent module
  build_gs_8k_dev.py  train_cortex.py  general_semantics.py  stats_conventions.py  corpus_v2.py
  configs/plastic_8k_arch.json  configs/plastic_8k.json  configs/gs8k_dev.json
  requirements-rental.txt  rental_plastic_run.sh
  tests/test_plastic_8k_arch.py  tests/test_plastic_8k.py
  general_semantics_8k_dev_tasks.jsonl  general_semantics_8k_dev_tasks.meta.json   # frozen 8k dev ruler
  runs/gs8k_dev/train_boundaries.json  windows.json  episodes.npz  leakage.json  heldout_books.npz
  corpus_v2/v2_8k/train.bin  val.bin  meta.json   corpus_v2/bpe_8k.json  corpus_v2/meta.json
  runs/plastic_8k/smoke/smoke_*.json  runs/plastic_8k/sanity.json          # parent local evidence
  runs/plastic_8k_arch/smoke/smoke_*.json  runs/plastic_8k_arch/sanity.json # arch local evidence
  runs/gs8k_dev/arch_bundle_manifest.json  # sha256 of every bundled file
```

Not in the bundle on purpose: any existing checkpoint (from scratch only), the 16k frozen
suites v1/v2 (v2 stays blind/untouched), book text, dev-ruler generation inputs, per-arm
checkpoints (created on the instance).

## Local verification already done (this card)

- `tests/test_plastic_8k_arch.py` (18 CPU tests, all pass; parent `tests/test_plastic_8k.py`
  16 tests still pass; full suite keeps passing): analytic param budget == built model and
  inside ±0.02 % of 14,658,832 for every arch arm; exact `CortexLM(d_ff)` skeleton-init
  identity; plastic-layer init stream identical to `plastic_8k.PlasticLM` (replaced/swapped
  blocks do not advance the RNG); bio/generic counterparts share identical non-plastic and
  `w_q/w_k/w_v/w_o` init; `WindowedBlock` param identity + mask semantics (position i cannot
  see < i−31); hybrid block structure, no `qkv` in blocks 1/4, MLPs in all 6 blocks, gateoff ==
  MLP-only reference; arch forward == `plastic_8k.PlasticLM` when the reform is switched off;
  cfg/checkpoint round-trip; tiny training step with non-zero gate gradients for all 4 arms;
  tiny streaming eval on all 5 families with state carry vs stateoff; tiny sanity loss
  decrease; synthetic summarize wiring (POSITIVE / NULL / HARM); parent module untouched;
  config mirror.
- tiny sanity (`plastic_8k_arch.py sanity`, d 64, 6 layers, 40 steps, CPU): loss decreases
  9.02 → 7.33–7.37 for all 4 arms, gate/scale gradients non-zero in every plastic layer.
- 4-step GPU smoke per arm (RTX 3050 4 GB, Windows, bf16 + fp32 plastic math, ≤3 min/arm;
  `runs/plastic_8k_arch/smoke/smoke_<arm>.json`): finite losses; peak VRAM 0.89–1.68 GB;

| arm | params | FLOPs/token | steady step s (3050) | tokens/s (3050) | peak VRAM MB | losses (4 steps) |
|---|---|---|---|---|---|---|
| p1_hybrid_replace | 14,657,296 | 30.80M | 0.568 | ~7,210 | 969 | 17.63, 15.02, 15.80, 15.91 |
| p2_hybrid_replace | 14,657,296 | 30.48M | 0.471 | ~8,700 | 891 | 17.64, 15.02, 15.81, 15.86 |
| p1_attn_min | 14,658,864 | 32.12M | 1.688 | ~2,430 | 1,678 | 18.26, 15.76, 15.58, 16.34 |
| p2_attn_min | 14,658,864 | 31.14M | 1.443 | ~2,840 | 1,397 | 18.28, 15.78, 15.60, 16.39 |

  (parent arms, same machine: p0/p0b 0.11 s, 643/665 MB; p1 0.38 s, 1,009 MB; p2 0.33 s,
  1,009 MB). Per-step losses vary because every step scores a different data mixture.
- extracted-bundle `build_gs_8k_dev.py --check`, `plastic_8k_arch.py layout`, and both test
  modules pass inside the tgz.

## Exact commands on the instance

```bash
# 1) upload the bundle (Vast/Ollama upload, scp, rsync …), then:
tar xzf plastic_8k_arch.tgz
cd plastic_8k_arch              # bundle root (contains rental_plastic_arch_run.sh)
# 2) environment check (most Vast PyTorch images already have torch + CUDA)
python -c "import torch, numpy, tokenizers; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
# torch missing/CPU wheel: python -m pip install torch --index-url https://download.pytorch.org/whl/cu124
# tokenizers missing: python -m pip install tokenizers   (requirements-rental.txt lists both)
# 3) ONE-SHOT RUN (resumable; logs to runs/plastic_8k_arch/plastic_arch_run.log):
bash rental_plastic_arch_run.sh
```

The script runs, in order:

```bash
python build_gs_8k_dev.py --check                 # frozen 8k dev ruler sha + boundaries (stops if altered)
python plastic_8k.py leakage                      # re-audit frozen training assets vs the 29 dev books (~5 min CPU)
# (1) frozen parent comparators, skipped when already complete:
for arm in p0 p0b p1 p2:
  python plastic_8k.py train --arm <arm> --resume
  python plastic_8k.py val   --arm <arm>
  python plastic_8k.py eval  --arm <arm>
python plastic_8k.py eval --arm p1 --plug {gateoff,gate1,stateoff,randomwrite}
python plastic_8k.py eval --arm p2 --plug {stateoff,randomwrite}
python plastic_8k.py summarize                    # plastic_8k_results.json + .md
# (2) architecture-reform arms (4 new runs):
for arm in p1_hybrid_replace p2_hybrid_replace p1_attn_min p2_attn_min:
  python plastic_8k_arch.py train --arm <arm> --resume
  python plastic_8k_arch.py val   --arm <arm>
  python plastic_8k_arch.py eval  --arm <arm>
python plastic_8k_arch.py eval --arm {p1_hybrid_replace,p1_attn_min} --plug {gateoff,gate1,stateoff,randomwrite}
python plastic_8k_arch.py eval --arm {p2_hybrid_replace,p2_attn_min} --plug {stateoff,randomwrite}
# (3) stats, Holm m=4 bar, no-harm, mechanism, generic ablations, verdict:
python plastic_8k_arch.py summarize               # plastic_8k_arch_results.json + .md
```

Notes / options:
- `--force` re-runs evals even when the JSON exists; `--rebuild-assets` recomputes
  boundaries/windows/episodes/leakage; `--skip-parent` trains only the 4 arch arms (use when
  the parent p0/p0b/p1/p2 checkpoints/evals already exist on the instance or were downloaded
  into `runs/plastic_8k/`).
- **Resume**: if the instance is preempted or you stop at the cap, re-run
  `bash rental_plastic_arch_run.sh`. Training checkpoints every 1,000 steps to
  `runs/plastic_8k_arch/<arm>/ckpt.pt` (parent: `runs/plastic_8k/<arm>/ckpt.pt`); a completed
  checkpoint makes `train --resume` a no-op; existing val/eval JSONs are skipped.
- Watch progress: `tail -f runs/plastic_8k_arch/plastic_arch_run.log`,
  `tail -f runs/plastic_8k_arch/<arm>/train_log.jsonl` (loss, ce_ntp, ce_ep, ce_long/ce_short,
  per-layer gate/beta/lam/out_rms stats, tok/s).
- Manual single arm: `python plastic_8k_arch.py train --arm p1_hybrid_replace --resume`
  (add `--max-seconds 600` to chunk a long run).
- `python plastic_8k_arch.py layout` prints the param / FLOPs-per-token table for all 8 arms.

## Expected runtimes and cost

Local steady step times on the 4 GB RTX 3050 (Windows, bf16) are launch-overhead-dominated
(per-layer Python/kernel launches; the plastic layers cost the same for batch 2–8). On a Linux
RTX 4090 the parent measured 0.11 s/step → ~20–30 min per 280M-token run and 0.38 s/step →
~45–70 min (≈ 6–10× speedup). Scaling the measured arch step times with the same factor:

| stage | arms | local step s | estimate on a 4090 24 GB (Linux) |
|---|---|---|---|
| parent comparators | p0, p0b | 0.11 | ~20–30 min each |
| parent comparators | p1, p2 | 0.38 / 0.33 | ~45–70 min each |
| V1 hybrid pair | p1_hybrid_replace, p2_hybrid_replace | 0.57 / 0.47 | ~1–1.7 h + ~0.8–1.4 h |
| V2 attn-min pair | p1_attn_min, p2_attn_min | 1.69 / 1.44 | ~2.5–4.5 h + ~2–3.5 h |
| dev ruler check + leakage audit | 1 | — | ~5 min (CPU) |
| val NLL (8 arms) | 8 | — | ~2–3 min total |
| evals: parent 4 arms + 6 plugs, arch 4 arms + 8 plugs | 22 | — | ~1–2 min each (parent/hybrid), ~4–8 min each for the 6-layer `attn_min` evals |
| summarize (paired stats, 29 books, 4,000 bootstraps) | 2 | — | ~3–8 min total (CPU) |
| **one-shot total (parent + arch)** | 8 runs | — | **≈ 9.5–14.5 h** |

Suggested budget caps (the run is fully resumable, so stopping at a cap costs nothing beyond
the wall time already paid for; prefer an interruptible/spot instance):

- **Stage A — parent comparators + V1 hybrid pair (answers H1 and the hybrid half of H3):**
  ≈ 4–6.5 h → **cap 6.5 h ≈ US$3–6** at US$0.50–0.90/h.
- **Stage B — V2 attn-min pair (answers H2 and the attn-min half of H3):** ≈ 4.5–8 h →
  **cap 8 h**; resume on the same disk after Stage A, or upload the downloaded Stage A
  `runs/plastic_8k{,_arch}/` results first and re-run (completed arms are skipped).
- **One-shot:** ≈ 9.5–14.5 h → **suggested hard cap 14 h ≈ US$7–13**.
- Disk: data+assets ≈ 130 MB, 8 checkpoints ≈ 60 MB each → allow ≥ 2 GB free.
- VRAM: 1.68 GB peak measured for the heaviest arm (`p1_attn_min`, 4 GB 3050) → no 24 GB
  pressure; keep the pre-registered batch/schedule unchanged.

Warning signs: if `tok/s` in `train_log.jsonl` is below ~20k (p0/p0b), ~10k (p1/p2), ~6k
(hybrid) or ~2.5k (`attn_min`) on a 4090, check that CUDA is really used (`device cuda` in the
log header). If an arm is >2× slower than estimated, stop and resume on a faster instance —
checkpoints are portable.

## Download list (back to the local repo)

Required (small):
```
plastic_8k_arch_results.json
plastic_8k_arch_results.md
plastic_8k_results.json            # parent arms (optional but useful)
plastic_8k_results.md
runs/plastic_8k_arch/plastic_arch_run.log
runs/plastic_8k_arch/evals/       # eval_<arch arm>.json, eval_<arch arm>_plug_<plug>.json
runs/plastic_8k_arch/val/val_<arch arm>.json
runs/plastic_8k_arch/<arch arm>/train.json  train_log.jsonl  run_meta.json
runs/plastic_8k/evals/  runs/plastic_8k/val/  runs/plastic_8k/<arm>/train.json  train_log.jsonl  run_meta.json
```
Optional (large, gitignored; only if you want to re-evaluate locally):
`runs/plastic_8k_arch/<arm>/ckpt.pt` and `runs/plastic_8k/<arm>/ckpt.pt` (~60 MB each; copy
into the local repo at the same relative path, then
`python3.13 plastic_8k_arch.py summarize` reproduces the arch results JSON/MD and
`python3.13 plastic_8k_arch.py eval --arm <arm> --force` re-scores locally).

Local after download: `python3.13 plastic_8k_arch.py summarize` (statistics only) and
`python3.13 -m unittest tests.test_plastic_8k_arch tests.test_plastic_8k -v`.

## What counts as a result (pre-registered; see `plastic_8k_arch_protocol.md`)

Primary endpoint `recall_far` span-exact top-1. Primary Holm family m = 4:
`p1_hybrid_replace − p0b`, `p1_hybrid_replace − p2_hybrid_replace`,
`p1_attn_min − p0b`, `p1_attn_min − p2_attn_min`. A bio reform arm clears the bar iff:
(a) gain vs **p0b** AND vs its **generic counterpart** (diff > 0, book-cluster bootstrap CI
excluding 0, task-bootstrap CI excluding 0, Holm-adjusted exact McNemar p < .05);
(b) **no harm** vs p0b on `cloze_open`, `cloze_mc`, `recall_near` top-1 (Holm m = 4 per family;
harm = cluster CI upper < 0 and Holm p < .05) and on `lm_block` BPB (block-bootstrap CI lower
bound ≤ 0);
(c) **mechanism**: learned beats both `@stateoff` and `@gateoff` on `recall_far`.
Verdict: `ARCH_POSITIVE_PENDING_REPLICATION` (any bio arm clears) / `HARM` (a bio arm fails
no-harm and none clears) / `NULL`. Single seed 20261224: any positive is
`ARCH_POSITIVE_PENDING_REPLICATION` and needs seed 20261225 replication with this frozen
protocol/code before any claim or 16k scale-up. Honest negatives are expected and accepted.
Suite v2 stays blind/untouched; frozen 16k v1 stays the later confirmation ruler.

## Known limitations

- The 8k development ruler is the parent's hashed development suite (29 held-out v2_8k books;
  174 cloze_open/mc, 232 recall_far, 87 recall_near, 29 lm_block), not the frozen 16k v1; MDE
  at observed rates is reported (`mde_observed` in the results JSON) — small effects are
  underpowered.
- All comparisons are **iso-parameter**, not iso-FLOPs: `attn_min` has ~6 % more analytic
  FLOPs/token than p0b (6 plastic layers) and is measurably ~2.4–2.9× slower per step than
  p1 on the local GPU (real tokens/s + VRAM are reported per arm); `hybrid_replace` is
  ~1.2–1.5× p1's step time. Attention-bilinear FLOPs drop 33 % (V1) / 76 % (V2).
- For `attn_min`, `recall_near` (distance 120–220) is *not* attention-reachable (window 32),
  so mid-range recall must also come from the plastic state; the no-harm check is unchanged.
- Single seed, single dose (280M tokens), 8k tier only; the plastic pathway is a research
  prototype and is not wired into chat.
