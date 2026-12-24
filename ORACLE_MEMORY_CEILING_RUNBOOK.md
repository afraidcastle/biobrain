# ORACLE MEMORY CEILING RUNBOOK — E1: can the 2L/8k model exploit directly supplied target spans? (card `t_d0b7cb05`)

Cheap, decisive diagnostic from the neuroscience scoping review (`neuroscience_memory_review.md`,
E1) on the unchanged 2-layer minimal-cortex 8k harness (`plastic_8k_2l.py`). The model is asked
to copy a **target span (1–3 tokens) supplied directly in its context** with an explicit `KEY /
QUERY / ANS` marker format. This is an **exact-copy ceiling, not a semantic claim**: if a plain
2L attention model cannot use an oracle-supplied span, the bottleneck is the backbone/objective,
not the gate / memory delivery; if it can, delivery/selectivity is the bottleneck.

Pre-registered protocol: `oracle_memory_ceiling_protocol.md` (+ parent `plastic_8k_protocol.md`,
`plastic_8k_2l_protocol.md`). Do not tune on the 8k development ruler after seeing results.
Local only: no rent, no push, no subagents, no docs/website edits. Parent modules
(`plastic_8k.py`, `plastic_8k_2l.py`, `plastic_8k_2l_gate.py`) and frozen suites v1/v2 untouched
(v2 never opened).

## Task format (pre-registered; 8k tokenizer, ctx 256)

Markers are single token ids **absent from train.bin and all 29 dev books** (verified 0/0 by full
token histogram): `KEY=149`, `QUERY=150`, `ANS=151`, `PAD=152`.

```
[ A (120 tokens) ] [KEY] [ slot (L tokens) ] [QUERY] [ A (120 tokens) ] [ANS]  ->  T (L tokens)
```

`A` is a contiguous 120-token natural window inside one book; `T = tokens[off+120 : off+120+L]`
is its natural continuation; `L ∈ {1,2,3}`. Prompt length `243+L`; full example `243+2L ≤ 249 ≤ 256`
(right-padded with `PAD`, never scored). Answer losses at positions `242+L … 242+2L-1`
(`ANS` marker + gold answer prefix, teacher-forced). Query/answer positions are identical across
conditions (the slot always has length `L`).

| condition | slot | meaning |
|---|---|---|
| `oracle` | `T` | true target span supplied in context (visible copy route) |
| `wrong_book` | `W` (same `L`, different book, `W ≠ T`) | slot content is not the answer |
| `shuffled` | `perm(T)` (`L=2` swap, `L=3` left rotation `(t2,t3,t1)`; `perm(T) ≠ T` enforced) | hard negative; `L=1` has no non-identity permutation → excluded from the shuffled comparison (`L≥2` subset, 232/348 dev tasks) |
| `none` | `[PAD]×L` | no oracle span (true no-memory baseline) |

## Frozen plans (built by `oracle_memory_ceiling.py plan` before any run)

- **Train plan** `runs/oracle_memory_ceiling/train_plan.npz` (+ meta), source
  `corpus_v2/v2_8k/train.bin` **only**: 39,064 training episodes (indices `0…39,063`; fast uses
  `0…2,399`) + 64 probe episodes (`39,064…39,127`, never trained on, train-domain probe only) =
  39,128. `L` uniform `{1,2,3}` (measured 13,045 / 12,911 / 13,108). Per-index RNG
  `SeedSequence([20261224, 1, i])`; reject any 16-token shingle hit vs the 29 dev books,
  `perm(T)==T`, or marker id.
- **Dev plan** `runs/oracle_memory_ceiling/dev_plan.npz` (+ meta), source the 29 held-out dev books
  (`runs/gs8k_dev/heldout_books.npz`), **eval-only, never trained on**: 348 held-out examples =
  29 books × 12 (4 per `L` per book → 116 / 116 / 116; `L≥2` shuffled subset 232).
- **Leakage audit** (`oracle_memory_ceiling.py leakage` → `runs/oracle_memory_ceiling/leakage_oracle.json`):
  all 4 condition streams of every train-plan episode vs the union 16-token shingle set of the
  29 dev books = **0 hits** (fast 2,400 ep × 4 = 9,600 streams; mid 39,064 × 4 = 156,256;
  full plan incl. probe 39,128 × 4 = 156,512); 0 boundary violations; 0 marker/perm violations;
  dev plan: 0 marker/range/wrong-book violations. Measured `train 49,219,644` / `dev 6,376,710`
  tokens, marker histogram all 0/0.
- Config mirror: `configs/oracle_memory_ceiling.json` (written by `plan`).

## Arms (unchanged parent 2L models, same init stream + seed 20261224; only data/objective changes)

| arm | base | layout | kind | params | added |
|---|---|---|---|---|---|
| `oracle-2l-p0` (**primary falsification arm**) | `2l-p0` | plain | none | 6,786,816 | 0 |
| `oracle-2l-p1` | `2l-p1` | fill (`attn→plastic→attn→plastic`) | bio | 7,574,800 | 787,984 |
| `oracle-2l-p1-replace` (optional, ≤3 arms) | `2l-p1-replace` | replace (block-1 attn → plastic) | bio | 6,590,216 | 393,992 |

Built by `plastic_8k_2l.build_model(base_arm, seed=20261224)`; state dicts bitwise equal to the
parent arm at the same seed (tested). Core `FastWeightLayer` math unchanged.

## Training (4,096 tokens/step = 50/50 token mix: 8 NTP windows + 8 oracle episodes)

- NTP: the frozen parent `runs/gs8k_dev/windows.json` plan, same order (`steps_data[s]`).
- Episodes: 8 independent 256-token chunks per step (fresh state), plan indices `8s … 8s+7`,
  **oracle condition only**. Loss `CE_ntp + 1.0 · CE_oracle_answer` (mean over answer positions).
- AdamW lr 5e-4 → 5e-5 cosine, betas (0.9, 0.95), wd 0.1, grad clip 1.0, bf16 autocast (CUDA),
  fp32 plastic math, from scratch.

| budget | steps × 4,096 | tokens | warmup | status | local 3050 (smoke est.) |
|---|---|---|---|---|---|
| `fast` (**default**) | 300 | 1,228,800 (0.16–0.18 tok/param) | 30 | **pre-registered**, `FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE` | p0 22 s, p1 48 s, replace 35 s |
| `mid` | 4,883 | 20,000,768 (2.64 tok/param p1) | 300 | **NOT pre-registered**, `EXPLORATORY_MID_NOT_PREREGISTERED`, isolated snapshot | p0 ≈ 6 min, p1 ≈ 13 min (chunked ≤150 s) |

Mid runs write under `runs/oracle_memory_ceiling/exploratory_mid_snapshot/` with a
`snapshot_manifest.json` (sha256 of module/protocol/config/plans + a code copy) created before
training; the pre-registered fast protocol/constants are not mutated. No full 140M/280M run, no
rent.

## Commands

```
python3.13 oracle_memory_ceiling.py plan          # build plans + config mirror (once)
python3.13 oracle_memory_ceiling.py leakage       # 16-token shingle audit vs 29 dev books (expect 0)
python3.13 oracle_memory_ceiling.py sanity        # tiny 2L d64 loss-decrease + gate-grad check
python3.13 oracle_memory_ceiling.py smoke --steps 3
python3.13 oracle_memory_ceiling.py train --arm oracle-2l-p0 --budget fast --resume --max-seconds 150
python3.13 oracle_memory_ceiling.py eval  --arm oracle-2l-p0 --budget fast
python3.13 oracle_memory_ceiling.py eval  --arm oracle-2l-p1 --budget fast --plug gateoff
python3.13 oracle_memory_ceiling.py summarize --budget fast
```

Chunked local runner (resumable; each train chunk and each eval/plug process ≤150 s):

```
bash local_oracle_memory_ceiling_run.sh                    # fast, all stages (3 arms)
BUDGET=mid bash local_oracle_memory_ceiling_run.sh         # exploratory mid (p0, p1) isolated snapshot
STAGES="eval summarize" bash local_oracle_memory_ceiling_run.sh
```

Logs: `runs/oracle_memory_ceiling/fast/run.log`, `.../exploratory_mid_snapshot/run.log`.

## Evaluation and pre-registered bar

1. **Held-out dev oracle endpoint** (348 examples, 4 conditions, fresh state per example; batched
   scoring verified equal to `plastic_8k.StreamScorer.score_span` in tests): span-exact top-1
   (primary), first-token top-1, gold NLL/token, per-book and per-`L` breakdowns.
2. **Primary mechanism check per arm** (Holm m = 3): `P1 oracle − wrong_book` (348),
   `P2 oracle − shuffled` (`L≥2`, 232), `P3 oracle − none` (348). Cleared iff `diff_pp > 0` AND
   book-cluster bootstrap 95 % CI lower > 0 AND task bootstrap 95 % CI lower > 0 AND
   Holm-adjusted exact two-sided McNemar p < .05.
   Arm verdicts: `ORACLE_MEMORY_USABLE` (all 3) / `ORACLE_MEMORY_PARTIAL` (P1 or P3 only) /
   `ORACLE_MEMORY_NOT_USABLE`.
3. **Frozen 8k dev ruler v1** (696 tasks, sha `013f9f75…`) all 5 families via parent
   `eval_family` + `StreamScorer`; no-harm vs the parent baseline arm of the same budget
   (fast: `runs/plastic_8k_2l/fast/evals/eval_<base>.json`; mid: the parent's local exploratory
   snapshot, now archived at
   `_archive/local_snapshots/plastic_8k_2l_20261224/plastic_8k_2l/runs/plastic_8k_2l/mid/evals/eval_<base>.json`):
   harm iff a no-harm family top-1 diff has cluster CI < 0 and Holm (m=3) McNemar p < .05, or
   `lm_block` BPB block-bootstrap CI lower > 0.
4. **Training probe** (64 train-domain episodes, never trained on): CE/token and span-exact
   top-1 at steps 1, 50, 100 … (fast) / 1, 250, 500 … (mid) under all 4 conditions.
5. **Gate diagnostics** (plastic arms): training gate tail η + openness class, and dev-oracle
   plug-ins `gateoff`, `gate1`, `stateoff` (trivially identical on single-chunk episodes),
   `randomwrite` (learned − plug paired top-1/NLL), plus the same plugs on the ruler.

**Falsification reading (mid is decisive; fast is a 1.23M-token smoke only):**
plain `oracle-2l-p0` `ORACLE_MEMORY_USABLE` → backbone can exploit supplied memory; memory
delivery/selectivity is the bottleneck (E2/E3 follow). `ORACLE_MEMORY_NOT_USABLE` → backbone/
objective cannot exploit supplied memory at this budget; do not blame the gate.
`ORACLE_MEMORY_PARTIAL` → partial copy only, not a clean pass.

## Local verification done (this card)

- `tests/test_oracle_memory_ceiling.py`: 15 CPU tests pass (marker absence/histogram 0/0;
  template lengths/positions/alignment; permutations; 4 conditions same positions; plan
  determinism/prefix/cleanliness/boundaries; dev plan counts 348 = 116×3, 232 `L≥2`; leakage
  audit 0; analytic == built params; bitwise init identity with parent `2l-p0`/`2l-p1`/
  `2l-p1-replace`; batched scoring == `StreamScorer.score_span` for plain + plastic + gateoff;
  train-step shapes/stats/gate gradients; probe eval; tiny sanity loss decrease + gate grads;
  budgets/labels; parent arms + frozen ruler sha unchanged; config mirror constants; synthetic
  summarize USABLE / PARTIAL / NOT_USABLE + Holm + verdict reading + MD tables).
- `oracle_memory_ceiling.py sanity --steps 60` (tiny 2-layer d64, 8 oracle episodes):
  loss 9.03 → 2.02 for all 3 arms; gate grads non-zero in every plastic layer.
- `oracle_memory_ceiling.py smoke --steps 3` (RTX 3050 4 GB): `oracle-2l-p0` steady 0.074 s/step,
  peak 407 MB; `oracle-2l-p1` 0.161 s/step, 726 MB; `oracle-2l-p1-replace` 0.116 s/step, 532 MB
  (`runs/oracle_memory_ceiling/smoke/smoke_*.json`). Finite losses.
- Fast budget (300 steps, pre-registered smoke) and (if run) the exploratory mid snapshot:
  see `oracle_memory_ceiling_results_fast.{json,md}` / `oracle_memory_ceiling_results_mid.{json,md}`
  and the Results section of the protocol.
- Frozen v1/v2 suites untouched; v2 task file never opened; parent modules unmodified; no
  rental spend, no push.

## Artifacts

```
oracle_memory_ceiling.py  oracle_memory_ceiling_protocol.md  ORACLE_MEMORY_CEILING_RUNBOOK.md
configs/oracle_memory_ceiling.json  tests/test_oracle_memory_ceiling.py
local_oracle_memory_ceiling_run.sh
runs/oracle_memory_ceiling/train_plan.npz (+ _meta.json)  dev_plan.npz (+ _meta.json)
runs/oracle_memory_ceiling/leakage_oracle.json  sanity.json  smoke/smoke_*.json
runs/oracle_memory_ceiling/fast/{arm}/{ckpt.pt,train.json,train_log.jsonl,run_meta.json}
runs/oracle_memory_ceiling/fast/evals/eval_{arm}[_plug_{plug}].json  fast/run.log
runs/oracle_memory_ceiling/exploratory_mid_snapshot/...              (only if mid run)
oracle_memory_ceiling_results_fast.{json,md}  (oracle_memory_ceiling_results_mid.{json,md})
```

## Results summary (details in protocol Results + results JSON/MD)

**Fast (300 steps, 1,228,800 tokens, `FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE`):**
`oracle-2l-p0` 9/348 oracle vs 6/348 wrong_book / 6/348 none (`ORACLE_MEMORY_NOT_USABLE`);
`oracle-2l-p1` 6/348 vs 7 / 7 (`NOT_USABLE`); `oracle-2l-p1-replace` 13/348 (all `L=1`) vs 3 / 1
(`ORACLE_MEMORY_PARTIAL`, P1/P3 cleared, P2 `L≥2` 0 vs 0 not). Nothing at `L≥2` is learned in
300 steps. Ruler v1 no harm (cloze_mc 29.3% vs parent 20.7–22.4%; BPB 2.58–2.60 vs 2.62–2.63).

**Exploratory mid (4,883 steps, 20,000,768 tokens, `EXPLORATORY_MID_NOT_PREREGISTERED`):**
all three arms **`ORACLE_MEMORY_USABLE`** on the 348 held-out dev examples —

| arm | oracle span-exact | wrong_book | shuffled `L≥2` | none | Holm m=3 |
|---|---|---|---|---|---|
| `oracle-2l-p0` | 330/348 = 94.8% | 0/348 | 0/232 | 0/348 | P1/P2/P3 cleared, p≈0 |
| `oracle-2l-p1` | 333/348 = 95.7% | 0/348 | 0/232 | 0/348 | cleared, p≈0 |
| `oracle-2l-p1-replace` | 329/348 = 94.5% | 0/348 | 0/232 | 0/348 | cleared, p≈0 |

By `L` (p0/p1/replace oracle): `L=1` 98.3/98.3/99.1%, `L=2` 95.7/96.5/94.0%, `L=3`
90.5/92.2/90.5%. Train-domain probe: oracle acc 0.0% → 0.19 @250 → 0.80 @1,000 → 0.95–0.98
final; wrong_book/none stay 0.0; `shuffled` 0.39–0.42 (= the `L=1` identity third).
**Reading: `PLAIN_ARM_EXPLOITS_SUPPLIED_MEMORY_BACKBONE_OK_DELIVERY_SELECTIVITY_IS_THE_BOTTLENECK`.**
Gate diagnostics: gates open (η tail 0.286 / 0.296); `gateoff`/`gate1`/`randomwrite` change
dev-oracle top-1 by ≤ 1 task (p ≥ .375, CIs include 0; NLL ±0.002–0.023), `stateoff` identical
→ the copy is attention-driven, not plastic-state-driven; bio fill ≈ plain (95.7% vs 94.8%).
Ruler v1 mid: no harm; all arms better than the parent same-budget baseline (BPB 1.89–1.92 vs
2.31–2.36; `cloze_mc` 47–51% vs 31–36%; `recall_far` 11–12/232 vs 0–1/232) — secondary,
exploratory, not a pre-registered claim. Single seed 20261224; mid ~7× below the 140M budget;
exact-copy ceiling, not semantics.

Mid snapshot note: the snapshot code copy differs from the final module only in the
reporting-only `parent_baseline_eval` archive-path lookup added after the runs (the parent mid
baseline was archived by a sibling cleanup commit); training code/math is identical.
