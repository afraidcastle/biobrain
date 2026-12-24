# PLASTIC 2L RUNBOOK — 2-layer minimal-cortex 8k plastic pilot (card `t_247094ac`)

Cheap **minimal-cortex** mechanism / iteration harness: the frozen parent 8k plastic pilot
(`plastic_8k.py`, card `t_b68d52d0`) shrunk to **2 transformer blocks** (~6.79M plain
baseline, 7.57M fill arms, 6.59M replace arms) on the same frozen data plan, literal
masked-recall episodes, 8k tokenizer, seed 20261224 and frozen 8k development ruler v1 (696
tasks). **Not evidence about scaling** — never compare absolute numbers with the 6-layer
280M-token runs. Everything is built, unit-tested and smoke-tested locally; nothing was
rented and the full 140M-token budget was NOT run locally.

Pre-registered protocol: `plastic_8k_2l_protocol.md` (+ parent `plastic_8k_protocol.md`).
Do not tune on the 8k development ruler after seeing results.

## Two budgets (`--budget fast|full`; `fast` is the DEFAULT)

| budget | steps × tokens/step | tokens | warmup | purpose | local RTX 3050 train |
|---|---|---|---|---|---|
| `fast` (**default**) | 300 × 4,096 | 1,228,800 (0.16–0.18 tok/param) | 30 | plumbing/mechanism smoke pilot — **NOT semantic evidence** | 20–101 s/arm (all ≤ 120 s) |
| `full` | 34,179 × 4,096 | 139,997,184 (~140M; 18.5–20.6 tok/param) | 500 | pre-registered single-seed pilot | ≈ 0.5–3.1 h/arm (chunked) |

The fast budget was fixed from the 4-step GPU smoke step times (see below) **before** any arm
was trained/evaluated. Fast-mode accuracy and nulls are **not semantic evidence** (≈1.23M
tokens is far below Chinchilla ~140M for 7.57M); a positive/interesting fast signal ⇒ re-run
with `--budget full`. Fast summarize verdict is always
`FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE` (the same statistics plus
`scientific_verdict_if_full_budget` are reported directionally).

## The 6 arms (2 pre-registered layouts; same data/seed/optim/budget)

| arm | layout | kind | d_ff | params | added | steady step s (3050) | peak VRAM MB | fast train s |
|---|---|---|---|---|---|---|---|---|
| `2l-p0` | plain | none | 1536 | 6,786,816 | 0 | 0.059 | 404 | 20.1 |
| `2l-p0b` | plain (param-matched) | none | 2049 | 7,574,784 | 0 | 0.057 | 428 | 25.2 |
| `2l-p1` (**primary**) | fill (`attn→plastic→attn→plastic`) | bio | 1536 | 7,574,800 | 787,984 | 0.326 | 686 | 101.2 |
| `2l-p2` | fill | generic | 1536 | 7,574,800 | 787,984 | 0.256 | 595 | 77.7 |
| `2l-p1-replace` | replace (`attn→plastic`: block 1 attention → plastic) | bio | 1536 | 6,590,216 | 393,992 | 0.182 | 479 | 57.7 |
| `2l-p2-replace` | replace | generic | 1536 | 6,590,216 | 393,992 | 0.144 | 446 | 45.9 |

Bio plastic math is the unchanged parent `FastWeightLayer` (NMDA coincidence gate, k-WTA
sparse keys, dual timescales + tag, excitatory values, divisive normalisers, streaming state,
gate/weight logging every 25 steps). Episodes: frozen parent **literal-only** masked-recall
plan (100 % literal; no paraphrase/abstract mixture). Ruler: frozen 8k dev v1 unchanged
(`recall_far` primary; `recall_near`, `cloze_open`, `cloze_mc`, `lm_block` no-harm). 16-token
shingle audit vs the 29 dev books: 0 hits for both budget prefixes
(`runs/plastic_8k_2l/leakage_2l.json`). Frozen v1/v2 books/tasks/templates untouched; the v2
task file is never opened.

## Bundle `dist/plastic_8k_2l.tgz` (manifest `dist/plastic_8k_2l_manifest.json`)

Self-contained; parent `dist/plastic_8k.tgz` untouched. Unpack at the instance root:

```
plastic_8k_2l/
  rental_plastic_2l_run.sh          # one-shot resumable runner (default --budget full)
  PLASTIC_2L_RUNBOOK.md  plastic_8k_2l_protocol.md  plastic_8k_protocol.md  PLASTIC_RUNBOOK.md
  plastic_8k_2l.py  plastic_8k.py   # 2L module + frozen parent module
  build_gs_8k_dev.py  train_cortex.py  general_semantics.py  stats_conventions.py  corpus_v2.py
  configs/plastic_8k_2l.json  configs/plastic_8k.json  configs/gs8k_dev.json
  requirements-rental.txt
  tests/test_plastic_8k_2l.py  tests/test_plastic_8k.py
  general_semantics_8k_dev_tasks.jsonl  general_semantics_8k_dev_tasks.meta.json   # frozen ruler v1
  runs/gs8k_dev/train_boundaries.json  windows.json  episodes.npz  leakage.json  heldout_books.npz
  runs/plastic_8k_2l/leakage_2l.json
  corpus_v2/v2_8k/train.bin  val.bin  meta.json   corpus_v2/bpe_8k.json  corpus_v2/meta.json
  runs/plastic_8k_2l/smoke/smoke_*.json  sanity.json                 # local smoke/sanity evidence
  runs/plastic_8k_2l/fast/{arm}/train.json  fast/val/val_*.json      # local fast-mode evidence
  plastic_8k_2l_results_fast.json  plastic_8k_2l_results_fast.md     # local fast-mode results (NOT evidence)
  runs/plastic_8k_2l/bundle_manifest.json
```

Not bundled: checkpoints (from scratch only), 16k frozen suites v1/v2 (v2 blind/untouched),
book text, dev-ruler generation inputs.

## Rental run (full budget; ~140M tokens/arm)

```
tar xzf plastic_8k_2l.tgz && cd plastic_8k_2l
bash rental_plastic_2l_run.sh                # default --budget full; resumable, skips done stages
# options: --budget fast|full  --force  --rebuild-assets
```

Expected **≈ 1.5–2.2 h ≈ US$0.8–2.0** on a 24 GB RTX 4090 at US$0.5–0.9/h (plain arms ≈ 5–8
min each; fill plastic arms ≈ 25–35 min each, `2l-p1` slowest; replace arms ≈ 12–20 min
each; + evals/plugs/summarize; **suggested cap 3 h**). The 5–10 min/arm estimate in the task
body holds only for the plain arms — the plastic-layer Python/kernel-launch overhead dominates
at 2 layers too (0.326 s/step for `2l-p1` vs 0.059 s for `2l-p0` on the 3050). Stop the
instance any time: re-running resumes from checkpoints (every 1,000 steps) and skips completed
stages.

### Local chunked run (4 GB RTX 3050, ≤ 3 min GPU slices; ≈ 9.7 h total for full budget)

```
MAX_SECONDS=150 bash rental_plastic_2l_run.sh --budget full --chunked
# or per arm directly:
python3.13 plastic_8k_2l.py train --arm 2l-p1 --budget full --resume --max-seconds 150
```

Run the same command until `train.json` reports `completed: true` (the runner prints a note
while an arm is still incomplete). Note: evaluation of one arm on the frozen ruler takes
~12–65 s on the 3050 (stateful arms slower) — within the 3-minute cap.

## Pre-registered bar (see protocol for exact definitions)

Primary endpoint `recall_far` span-exact top-1, Holm m = 6 family
`{2l-p1−2l-p0, 2l-p1−2l-p2, 2l-p1-replace−2l-p0, 2l-p1-replace−2l-p2-replace, 2l-p2−2l-p0,
2l-p0b−2l-p0}`: bio arm clears only if BOTH its vs-p0 and vs-generic comparisons have
book-cluster AND task bootstrap 95 % CIs excluding 0 in the improving direction and
Holm-adjusted exact McNemar p < .05, with no harm on `cloze_open`/`cloze_mc`/`recall_near`
(Holm m=5) and `lm_block` BPB, AND gate diagnostics classify it `ENGAGED_WITH_STATE_USE`
(stateoff or gateoff plug-in shows a loss). Verdicts (full budget):
`PILOT_POSITIVE_PENDING_REPLICATION` / `HARM` / `NULL`; single seed 20261224, positives need
seed 20261225 replication. Gate/openness classes: `NOT_ENGAGED_GATES_CLOSED` (tail gate
η < 0.05), `GATES_SATURATED_NO_SELECTIVITY` (> 0.95), `ENGAGED_WITH_STATE_USE`,
`ENGAGED_NO_GAIN_CAPACITY_OR_UNDERPOWERED`, `GENERIC_ABLATION_NO_BIOLOGICAL_GATE`. MDE at
observed p0 rates reported; if p0 is at floor (0.000) the normal-approx MDE degenerates and
the exact floor is reported (Holm m=6 needs ≥ 8 net discordant gains with zero losses).

## Local verification already done (this card)

- `tests/test_plastic_8k_2l.py`: 20 CPU tests pass (analytic == built params, init identity
  with `CortexLM` and parent `PlasticLM`, bio/generic init identity, replace block structure +
  gateoff reference, budget/lr constants, frozen-plan prefix fit, tiny train/eval/plugs,
  tiny sanity, synthetic summarize POSITIVE/NULL/HARM + fast/full labels + gate classes,
  config mirror, frozen ruler sha).
- tiny sanity (`plastic_8k_2l.py sanity`, 2-layer d 64): loss 9.01 → 7.40–7.45 all 6 arms;
  gate/scale gradients non-zero in every plastic layer.
- 4-step GPU smoke per arm (RTX 3050 4 GB; table above): finite losses, peak VRAM 404–686 MB
  (well under 1 GB).
- **fast (default) budget run locally** (300 steps, ≤ 120 s train per arm):
  train 20.1 / 25.2 / 101.2 / 77.7 / 57.7 / 45.9 s; val 1.0–3.2 s; frozen-ruler eval 11.6 /
  11.1 / 64.6 / 45.8 / 39.3 / 29.1 s; 12 plug-in evals; `plastic_8k_2l_results_fast.{json,md}`.
  Observed (non-evidential): `recall_far` 0/232 all arms (floor), `cloze_mc` 21–26 %,
  `cloze_open`/`recall_near` 0 %, `lm_block` BPB 2.619–2.631, val NLL 6.695–6.725; gates open
  (tail mean η ≈ 0.286–0.290, slow gate ≈ 0.276, ‖S‖ non-zero) but plug-in diffs ≈ 0 →
  `ENGAGED_NO_GAIN_CAPACITY_OR_UNDERPOWERED` — expected for a 1.23M-token smoke; directional
  only, NOT semantic evidence.
- Full 140M-token runs NOT executed locally; no rental spend; no push.

## Follow-up card `t_a1582744` — gate-selectivity fast rerun (see `PLASTIC_2L_GATE_RUNBOOK.md`)

`plastic_8k_2l_gate.py` / `posthoc_gate_selectivity_2l_gate.py` / `local_2l_gate_fast_run.sh`
add three pre-registered changes on the unchanged `2l-p1` arm at the same fast budget (300 ×
4,096, seed 20261224): (1) gate-only AdamW group with lr 5× / 10× base, warmup 0, wd 0.0
(rest of the model unchanged); (2) explicit query-memory coincidence gate features
[cos(q_t,k_mem), L2(q_t,k_mem), cos(q_t,k_t)] from a fixed-decay causal outer-product key
memory per head (chunkwise exact); (3) train-only in-batch wrong-book + shuffled negatives
with auxiliary gate BCE (λ 1.0) and readout InfoNCE (λ 0.5, τ 1.0). New arms `p1_gate5x`,
`p1_gate10x`, `p1_gate5x_noneg` (+16 params → 7,574,816; +2.0 % FLOPs/token). Protocol
`plastic_8k_2l_gate_protocol.md`, config `configs/plastic_8k_2l_gate.json`, tests
`tests/test_plastic_8k_2l_gate.py`. Old arms / parent modules untouched. Local fast runs only
(no rent, no full/mid budget, no push); success is mechanism-only gate selectivity on
`recall_far` (true vs wrong-book / shuffled, 29-book cluster bootstrap CIs).
