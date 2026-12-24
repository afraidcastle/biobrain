# E1 — Oracle-memory ceiling: can the 2L/8k model exploit directly supplied target spans? (pre-registered protocol, card `t_d0b7cb05`)

Parent protocols: `plastic_8k_protocol.md` (frozen 8k development ruler v1, statistics convention)
and `plastic_8k_2l_protocol.md` / `plastic_8k_2l_gate_protocol.md` (2-layer minimal-cortex 8k
plastic harness). Motivation: `neuroscience_memory_review.md` section E1.

**Status.** Every constant, data rule, arm, loss, evaluation, comparison family and verdict rule
below was fixed in `oracle_memory_ceiling.py` / `configs/oracle_memory_ceiling.json` **before any
training or evaluation run** of this card. The **fast** budget (300 steps = 1,228,800 tokens) is
the pre-registered local budget; its outcomes are labelled
`FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE`. The **mid** budget (4,883 steps = 20,000,768 tokens) is
*not* pre-registered: it is an exploratory, isolated-snapshot run, labelled
`EXPLORATORY_MID_NOT_PREREGISTERED`, run only if fast is inconclusive and time allows. No
constant, plan, control or criterion was re-tuned after seeing any result; the Results section
at the end is appended after the runs (reporting only). Do not tune on the 8k development ruler.
No rent, no push, no subagents, no docs/website edits; frozen v1/v2 suites untouched, v2 never
opened; parent modules `plastic_8k.py`, `plastic_8k_2l.py`, `plastic_8k_2l_gate.py` unmodified.

## Question and falsification logic

Does the same 2-layer 8k backbone (plain and bio-plastic fill variants) exploit a **directly
supplied target span** — an oracle copy/associative task that a plain 2-layer attention model
can solve by copying — before spending more on gates/consolidation?

- If a plain `oracle-2l-p0` cannot beat its wrong-book / shuffled / none controls on held-out
  span-exact top-1 at the decisive budget → the backbone/objective cannot exploit supplied
  memory at that budget; do **not** blame the gate or memory delivery.
- If oracle does work → memory delivery/selectivity is the bottleneck; E2/E3 follow.

The task is deliberately an **exact-copy ceiling, not a semantic claim**: memorising/attending
the oracle slot and copying it verbatim is allowed and sufficient.

## Task: explicit oracle-copy episodes within ctx 256 (8k tokenizer, vocab 8192)

Markers are single token ids that **never occur** in `corpus_v2/v2_8k/train.bin` (49,219,644
tokens) or in the 29 held-out dev books (6,376,710 tokens) — verified by full token histogram
(all four counts 0/0) and re-asserted at plan build:

| role | token id | vocab char |
|---|---|---|
| `KEY` (oracle/value marker) | 149 | unused byte-level token |
| `QUERY` marker | 150 | unused byte-level token |
| `ANS` (answer marker) | 151 | unused byte-level token |
| `PAD` (empty slot / right padding) | 152 | unused byte-level token |

Fixed template (`A` = context span of **120** natural tokens; `L` = target-span length):

```
[ A (120 tokens) ] [KEY] [ slot (L tokens) ] [QUERY] [ A (120 tokens) ] [ANS]  ->  target span T (L tokens)
```

- Every example is built from one contiguous natural window `[off, off+120+L)` inside a single
  book; `A = tokens[off:off+120]`, target `T = tokens[off+120:off+120+L]` (the natural
  continuation of `A`). `L ∈ {1, 2, 3}`.
- Prompt length (everything before the answer tokens) = `243 + L`; full example length
  `= 243 + 2L ∈ {245, 247, 249}` ≤ 256. Training chunks are right-padded to 256 with `PAD`;
  `PAD` positions are never scored. The answer-span losses are at positions
  `242+L … 242+2L-1` (logits at the `ANS` marker and the gold answer prefix), predicting
  `T[0..L-1]` (teacher-forced, same convention as the frozen ruler's `score_span`).
- Answer/query positions are **identical across all four conditions** (the slot always has
  length `L`, the slot position is always `[121, 121+L)`).

Four evaluation conditions (same `A`, same `T`, same positions):

| condition | slot content | meaning |
|---|---|---|
| `oracle` | `T` | true target span supplied in context (visible copy/associative route) |
| `wrong_book` | `W` (length `L`, span from a **different** book/window, `W ≠ T` token-wise) | slot content is not the answer; must NOT be the answer |
| `shuffled` | `perm(T)` | hard negative: `T`'s token multiset permuted (`L=2`: swap; `L=3`: left rotation `(t2,t3,t1)`); plans reject any example with `perm(T) == T`, so for `L≥2` it is always a strict non-identity permutation. For `L=1` no non-identity permutation exists → `shuffled ≡ oracle` and `L=1` tasks are **excluded** from the `shuffled` comparison (shuffled is evaluated on the `L≥2` subset: 232/348 dev tasks). |
| `none` | `[PAD]×L` | no oracle span (empty slot, only query/context) — the true no-memory baseline |

`wrong_book` for **train** episodes is `L` tokens from a different train book (different
`book_id`, uniform position, `W ≠ T`); for **dev** examples `L` tokens from a different dev book.
`T`, `W` never contain marker ids (guaranteed by the 0/0 histogram; re-checked).

### Deterministic plans (built before any training; hashed in meta/config)

- **Train plan** (`runs/oracle_memory_ceiling/train_plan.npz`, source: `corpus_v2/v2_8k/train.bin`
  only, 232 train books via `runs/gs8k_dev/train_boundaries.json`):
  - `N_TRAIN_EP_MID = 4,883 × 8 = 39,064` training episodes (indices `0 … 39,063`), plus
    `N_PROBE = 64` **probe** episodes (indices `39,064 … 39,127`, never trained on; used only
    for training-curve diagnostics on train-domain episodes). Total plan `39,128` episodes.
  - Fast 300-step budget uses episodes `0 … 2,399` (300 × 8); exploratory mid uses `0 … 39,063`.
  - `L` uniform on `{1,2,3}` (probability 1/3 each); per-index RNG
    `SeedSequence([20261224, 1, i])`; book sampled length-weighted over books (same weighting
    rule as the parent window plan); offset uniform inside the book's valid range
    `[tok_start, tok_end - 123)`; reject and resample if any 16-token shingle of the natural
    segment `tokens[off:off+120+L]` hits the 29-dev-book shingle set, or if `perm(T)==T` (`L≥2`),
    or if a marker id occurs.
  - `wrong_off` sampled in a different-book range `[tok_start2, tok_end2 - 3)`, `W = tokens[wrong_off:wrong_off+L]`,
    `W ≠ T`.
- **Dev plan** (`runs/oracle_memory_ceiling/dev_plan.npz`, source: the 29 held-out dev books in
  `runs/gs8k_dev/heldout_books.npz`; **eval-only, never trained on**):
  - **348** held-out examples = 29 books × 12, `L` balanced per book: 4×`L=1`, 4×`L=2`, 4×`L=3`
    (116 per length; `L≥2` shuffled subset = 232; 29-book clusters × 12 tasks).
  - Per-example RNG `SeedSequence([20261224, 2, book_index, j])`; offset uniform inside the
    book's valid range; resample if `perm(T)==T` or a marker id occurs. `wrong_off` sampled from
    the next dev book `(book_index + 1 + k) % 29` (different book), `W ≠ T`.

### Leakage / hygiene audit (`oracle_memory_ceiling.py leakage`)

16-token shingles (`plastic_8k.SHINGLE_K`) of **every composed stream of all four conditions**
for every train-plan episode (fast prefix 2,400, mid prefix 39,064, probe 64, full 39,128)
against the union shingle set of all 29 held-out dev books: **expect 0 hits**; boundary
violations (window inside a single book, `off ≥ tok_start`, `off+120+L ≤ tok_end`, `wrong_off`
inside its book) **expect 0**. Dev-plan checks: 0 examples with marker ids; all in bounds. The
train source is train.bin only; the dev books are never used for training; the frozen ruler
tasks are not used for training; frozen v1/v2 suites untouched; v2 task file never opened.

## Arms (identical 2L/8k skeleton, init stream, seed 20261224, data order and budget)

Each oracle arm is the **unchanged** parent 2-layer model built by
`plastic_8k_2l.build_model(base_arm, seed=20261224)` (same init stream as `2l-p0` / `2l-p1` /
`2l-p1-replace`; asserted bitwise in tests); only the **training data objective** changes
(oracle-copy episodes + NTP mix instead of the parent masked-recall episodes). Core plastic math
is the unchanged frozen parent `plastic_8k.FastWeightLayer` (bio: k-WTA keys, NMDA gate
η = σ(a·(q·k)+b), dual timescale + tag, excitatory values, divisional normalisers; generic
unchanged). Old arms are not changed; parent files are not mutated.

| arm | base arm | layout | kind | params | added | role |
|---|---|---|---|---|---|---|
| `oracle-2l-p0` | `2l-p0` | plain | none | 6,786,816 | 0 | plain 2-layer attention backbone (primary falsification arm) |
| `oracle-2l-p1` | `2l-p1` | fill (`attn→plastic→attn→plastic`) | bio | 7,574,800 | 787,984 | bio plastic side-path after both blocks |
| `oracle-2l-p1-replace` (optional, ≤3 arms) | `2l-p1-replace` | replace (block-1 attention → plastic) | bio | 6,590,216 | 393,992 | run only if budget allows |

Fast and mid arms are pre-registered as `oracle-2l-p0` and `oracle-2l-p1`; the optional third
arm is built/tested and may be run at fast (and mid) if time allows — never more than 3 arms.

## Training (identical for every arm within a budget)

- **Per step (4,096 tokens = 50/50 NTP/episode token mix)**: 8 NTP windows of 256 tokens from the
  frozen parent `runs/gs8k_dev/windows.json` plan **in the same order** as the parent (`steps_data[s]`,
  step `s`), plus **8 oracle episodes** of 256 tokens (single chunk each, fresh state
  `state=None`, indices `s·8 … s·8+7` of the train plan). NTP part is the exact parent
  `train_step_loss` NTP branch; episode part is the oracle 4-condition-compatible oracle
  condition only.
- **Loss**: `L = CE_ntp + 1.0 · CE_oracle_answer`, where `CE_ntp` is the mean token CE over the
  8 NTP windows (2,048 token positions), and `CE_oracle_answer` is the mean CE over all
  answer-span token positions of the 8 episodes (teacher-forced; `L̄ = 2` positions/episode on
  average → 16 positions/step, each episode weighted equally per scored token). `LOSS_EP_BETA = 1.0`.
  No negative contexts in the training loss (controls are evaluation-only; training curves on
  negative contexts come from the probe).
- **Optimisation**: AdamW, lr 5e-4 → 5e-5 cosine, betas (0.9, 0.95), weight_decay 0.1, global
  grad clip 1.0, bf16 autocast on CUDA, float32 plastic math; from scratch (no pretrained init,
  no anchor, no replay).
  - **fast** (pre-registered): 300 steps × 4,096 = **1,228,800 tokens** (0.162 tok/param
    `oracle-2l-p1`, 0.181 `oracle-2l-p0`), warmup 30 steps, log every 25 steps, probe every 50
    steps, checkpoint every 50 steps; resumable chunked ≤ 150 s.
  - **mid** (exploratory, **NOT pre-registered**, isolated snapshot): 4,883 steps × 4,096 =
    **20,000,768 tokens** (2.64 tok/param `oracle-2l-p1`, 2.95 `oracle-2l-p0`), warmup 300 steps
    (same convention as the parent exploratory mid snapshot), log every 50 steps, probe every
    250 steps, checkpoint every 250 steps; artifacts under
    `runs/oracle_memory_ceiling/exploratory_mid_snapshot/` with a `snapshot_manifest.json`
    recording sha256 of this module/protocol/config/plans and a code copy; chunked ≤ 150 s with
    `--resume`. No repo protocol mutation.
- **Training probe (train-domain, non-evidential)**: the 64 probe episodes (indices
  `39,064 … 39,127`, never trained on) are evaluated under all four conditions at steps
  1, 50, 100, … (fast) / 1, 250, 500, … (mid) with the current model (detached, eval mode,
  fresh state per episode). Reported: CE/token and span-exact top-1 per condition
  (`oracle` vs `wrong_book` / `shuffled` / `none`) — the training-curve diagnostic of whether
  the model is copying the slot.
- **Checkpoints**: every arm evaluated at the final checkpoint; resume supported; epoch/step
  and data order identical across arms and budgets (prefix of the same frozen plan).

## Evaluation (held-out dev, 348 examples, eval-only; plus frozen 8k dev ruler v1)

1. **Oracle-memory endpoint** (`oracle_memory_ceiling.py eval --arm <arm> --budget <fast|mid>`):
   the 348 dev examples under the four conditions, batched single-chunk forward with fresh state
   per example (identical to scoring every example alone; cross-checked against
   `plastic_8k.StreamScorer.score_span` on tiny models in tests). Metrics per condition:
   - **span-exact top-1** (all `L` gold tokens equal to greedy argmax, teacher-forced gold
     prefix — primary endpoint),
   - first-token top-1, gold NLL / token (`mean_nll_per_token`),
   - per-book and per-`L` breakdowns; rows stored per task.
2. **Frozen 8k development ruler v1, unchanged** (`general_semantics_8k_dev_tasks.jsonl`, 696
   tasks, sha `013f9f75…`): all 5 families (`cloze_open` 174, `cloze_mc` 174, `recall_far` 232,
   `recall_near` 87, `lm_block` 29 blocks BPB) via the exact parent `plastic_8k.eval_family` +
   `StreamScorer`, with the parent plug-ins for plastic arms (`gateoff`, `gate1`, `stateoff`,
   `randomwrite`). Reported as **no-harm / regression check** vs the parent baseline arm of the
   same budget (`runs/plastic_8k_2l/fast/evals/eval_<base>.json` for fast;
   `_plastic_8k_2l_local/.../mid/evals/eval_<base>.json` for the exploratory mid). Harm =
   any no-harm family (`cloze_open`, `cloze_mc`, `recall_near`) top-1 difference vs the parent
   baseline with book-cluster bootstrap 95 % CI entirely below 0 and Holm-adjusted (m = 3 per
   family) exact McNemar p < .05, or `lm_block` BPB block-bootstrap 95 % CI lower bound > 0.
   At the fast budget all ruler families are at/near floor for 2L, so this is a directional
   no-harm check, not a semantic claim.

### Pre-registered primary mechanism check (per arm, held-out 348 dev examples)

Three paired comparisons on **span-exact top-1** (same tasks, same positions):

| id | comparison | task set |
|---|---|---|
| P1 | `oracle − wrong_book` | all 348 |
| P2 | `oracle − shuffled` | `L≥2` subset (232 tasks; `L=1` excluded — permutation undefined) |
| P3 | `oracle − none` | all 348 |

Family size **m = 3** (Holm within arm). For each comparison: paired book-cluster bootstrap
(29 books, 4,000 resamples, seed 1234, pooled per-book accuracy difference) 95 % CI, paired
task-level bootstrap 95 % CI (4,000 resamples), and exact two-sided McNemar p on discordant
counts. A comparison is **cleared** iff `diff_pp > 0` AND both 95 % CIs exclude 0 in the
improving direction (lower bound > 0) AND the Holm-adjusted exact McNemar p < 0.05. Supporting:
gold NLL/token paired difference (oracle − control) with book-cluster CI upper bound < 0.

**Arm verdict** (pre-registered classes):

- `ORACLE_MEMORY_USABLE` — P1, P2 and P3 all cleared (the primary mechanism check passes).
- `ORACLE_MEMORY_PARTIAL` — not all three cleared, but at least P1 or P3 cleared with oracle >
  control on the `L=1` subset (partial copy capability; reported as directional, NOT success).
- `ORACLE_MEMORY_NOT_USABLE` — otherwise (oracle at/near controls; honest negative).

**Budget-level reading**:

- fast (pre-registered, underpowered by construction, 1.23M tokens):
  `FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE`; the same statistics and a directional reading
  (`fast_directional_reading`: `SUGGESTIVE_ORACLE_SIGNAL_NEEDS_MID_OR_FULL` if any arm reaches
  `ORACLE_MEMORY_USABLE`/`PARTIAL`, else `FAST_UNDERPOWERED_NO_SIGNAL`) are reported.
- mid (exploratory, NOT pre-registered): `EXPLORATORY_MID_NOT_PREREGISTERED`; the plain arm's
  verdict is the E1 falsification reading:
  - `oracle-2l-p0` = `ORACLE_MEMORY_USABLE` → **backbone can exploit supplied memory; memory
    delivery/selectivity is the bottleneck** (E2/E3 follow);
  - `oracle-2l-p0` = `ORACLE_MEMORY_PARTIAL` → partial copy only; not a clean pass; report
    by-`L` and do not claim full usability;
  - `oracle-2l-p0` = `ORACLE_MEMORY_NOT_USABLE` → **backbone/objective cannot exploit supplied
    memory at this budget** (do not blame the gate); gate/consolidation work is premature.
  The bio arm's verdict is reported alongside (does the plastic side-path help or hinder the
  same ceiling?).
- Single seed 20261224. Any positive is a single-seed mechanism signal (forwarded to the
  prompt "replicate at seed 20261225 with this frozen protocol/code before any claim");
  honest negatives accepted. Nothing here is a semantic/general-capability claim.

### Gate / mechanism diagnostics (plastic arms, reported; not part of the primary bar)

- Training gate openness from `train.json` history (`_gate_summary` of the parent 2L module):
  tail mean gate η over the last 25 % of logged steps; classes as parent: `< 0.05`
  `NOT_ENGAGED_GATES_CLOSED`, `> 0.95` `GATES_SATURATED_NO_SELECTIVITY`, else open
  (`ENGAGED_GATES_OPEN`), plus slow gate η, `‖S^f‖`, `‖S^s‖`, readout RMS, weight norms.
- Eval plug-ins on the dev oracle examples (plastic arms): `gateoff` (η := 0), `gate1`
  (η := 1), `randomwrite` (v permuted within chunk, seed 777), `stateoff` (streaming state reset
  at chunk boundaries — trivially identical to learned here because every oracle episode is a
  single 256-token chunk; reported for completeness). Learned − plug paired differences on
  `oracle` span-exact top-1 (book-cluster CI) and gold NLL/token (cluster CI): does the plastic
  state itself contribute to exploiting the supplied span? Also the same plug-ins on the frozen
  ruler for no-harm/direction.

## Budgets, timing and deliverables

- **fast**: 300 steps/arm on the local RTX 3050 (4 GB), train chunk ≤ 150 s with `--resume`;
  expected ≈ 20–120 s train/arm + eval. **mid** (exploratory, only if fast is inconclusive and
  time allows): 4,883 steps, chunked ≤ 150 s with `--resume`, artifacts in the isolated
  snapshot. No full 140M/280M runs, no rental.
- **Deliverables**: this protocol; `oracle_memory_ceiling.py`;
  `configs/oracle_memory_ceiling.json`; `tests/test_oracle_memory_ceiling.py`;
  `runs/oracle_memory_ceiling/` plans + leakage audit (16-token shingles vs 29 dev books = 0)
  + smoke/sanity + fast (and mid if done) runs/evals;
  `oracle_memory_ceiling_results_fast.{json,md}` (+ `_mid.{json,md}` if mid done) with the
  four-condition table, by-`L` breakdown, CIs + exact McNemar after Holm, training curves on
  oracle vs negative contexts, gate diagnostics for the plastic arm, ruler no-harm table;
  `ORACLE_MEMORY_CEILING_RUNBOOK.md` + chunked runner `local_oracle_memory_ceiling_run.sh`;
  README / readme_copy / PROJECT_INDEX sync; local commit only of this card's files.

## Results

_Appended after the runs — reporting only; no pre-registered constant, plan, bar or verdict
rule was changed. Local only (RTX 3050 4 GB), single seed 20261224, no rent, no push._

### Audit / build facts

- Plans: train 39,128 episodes (`L` 13,045 / 12,911 / 13,108; 232 books), dev 348 examples
  (29 books × 12; 116 per `L`; `L≥2` 232). Marker histogram 0/0 in train (49,219,644 tokens) and
  29 dev books (6,376,710 tokens).
- Leakage (`runs/oracle_memory_ceiling/leakage_oracle.json`): all 4 condition streams vs the 29
  dev books' 16-token shingles → fast 0/9,600, mid 0/156,256, probe 0/256, full plan 0/156,512;
  0 boundary/marker/perm violations; dev plan 0 marker/range/wrong-book violations.
- Tests: `tests/test_oracle_memory_ceiling.py` 15/15 pass; sanity (tiny 2L d64, 8 oracle
  episodes) loss 9.03 → 2.02 (all arms, gate grads non-zero); smoke 3 steps: steady
  0.074 / 0.161 / 0.116 s/step, peak VRAM 407 / 726 / 532 MB (`p0` / `p1` / `p1-replace`).
- Mid snapshot: `runs/oracle_memory_ceiling/exploratory_mid_snapshot/snapshot_manifest.json`
  records pre-training sha256 (`module` f1f6f426…, plans …); code copy
  `code_snapshot_oracle_memory_ceiling.py`. After the mid run, `parent_baseline_eval` gained a
  fallback lookup for the parent mid baseline (it was moved under
  `_archive/local_snapshots/plastic_8k_2l_20261224/...` by a sibling cleanup commit) and the
  config string was updated — reporting only; the snapshot copy differs from the current
  module only in that baseline-path lookup (`diff` = `parent_baseline_eval` + config mirror
  string). Training code/math unchanged.

### Fast budget (300 steps = 1,228,800 tokens) — **FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE**

Local fast run (3 arms, 30.8 / 50.7 / 40.8 s train) is a 300-step smoke and is **NOT usable** as
evidence; directional only:

| arm | oracle | wrong_book | shuffled (all / `L≥2`) | none | verdict |
|---|---|---|---|---|---|
| `oracle-2l-p0` | 9/348 (2.6%) | 6/348 | 9 (L=1 identity) / 0/232 | 6/348 | `ORACLE_MEMORY_NOT_USABLE` (P1 +0.86 pp CI [0, 2.01], p=.25) |
| `oracle-2l-p1` | 6/348 (1.7%) | 7/348 | 6 / 0/232 | 7/348 | `ORACLE_MEMORY_NOT_USABLE` |
| `oracle-2l-p1-replace` | 13/348 (3.7%; all `L=1` 13/116) | 3/348 | 13 / 0/232 | 1/348 | `ORACLE_MEMORY_PARTIAL` (P1 +2.87 pp CI [1.15, 5.17] Holm p=.0055; P3 +3.45 pp CI [1.15, 6.03] Holm p=.0055; P2 0 vs 0 not cleared) |

Train-domain probe at step 300: oracle/none span-exact = 12.5%/7.8% (p0), 9.4%/9.4% (p1),
15.6%/0.0% (replace); oracle CE/tok 6.53 / 6.56 / 6.09 vs none 6.65 / 6.64 / 8.16. Nothing at
`L≥2` is learned in 300 steps. Ruler v1: no harm all arms (cloze_mc 29.3% vs parent 20.7–22.4%;
BPB 2.58–2.60 vs 2.62–2.63). `oracle_memory_ceiling_results_fast.{json,md}`.

### Exploratory mid budget (4,883 steps = 20,000,768 tokens) — **EXPLORATORY_MID_NOT_PREREGISTERED**

Isolated snapshot run (train 270.8 / 623.0 / 396.4 s, chunked ≤ 150 s; not pre-registered,
~7× below the 140M full budget, single seed). **All three arms clear the pre-registered primary
mechanism check by a wide margin** (`oracle_memory_ceiling_results_mid.{json,md}`):

| arm | oracle span-exact | wrong_book | shuffled (all / `L≥2`) | none | P1 / P2 / P3 | verdict |
|---|---|---|---|---|---|---|
| `oracle-2l-p0` | **330/348 = 94.8%** (first tok 98.6%, NLL/tok 0.486) | 0/348 | 114 (L=1 identity; `L≥2` 0/232) | 0/348 | +94.83 / +93.10 / +94.83 pp; cluster CI [92.82, 96.84] / [90.09, 96.12] / [92.82, 96.84]; task CI [92.53, 97.13] / [89.66, 96.12] / [92.53, 97.13]; Holm p < 1e-6 (exact p = 0) | **`ORACLE_MEMORY_USABLE`** |
| `oracle-2l-p1` | **333/348 = 95.7%** (98.0%, 0.485) | 0/348 | 114 (0/232) | 0/348 | +95.69 / +94.40 / +95.69 pp; CIs [93.68, 97.70] / [90.95, 97.41] / [93.68, 97.70]; Holm p ≈ 0 | **`ORACLE_MEMORY_USABLE`** |
| `oracle-2l-p1-replace` | **329/348 = 94.5%** (98.6%, 0.469) | 0/348 | 115 (0/232) | 0/348 | +94.54 / +92.24 / +94.54 pp; CIs [92.24, 96.55] / [89.22, 95.26] / [92.24, 96.55]; Holm p ≈ 0 | **`ORACLE_MEMORY_USABLE`** |

By length (oracle span-exact, `L=1 / L=2 / L=3`): p0 98.3% / 95.7% / 90.5%; p1 98.3% / 96.5% /
92.2%; replace 99.1% / 94.0% / 90.5%. Controls are at 0/348 (wrong_book, none; `L≥2` shuffled
0/232) — wrong_book and shuffled slots are copied faithfully only when they *are* the answer.
Gold-NLL/token diffs (oracle − control) are −12.86 / −12.59 / −10.21 (p0), −12.86 / −12.59 /
−9.20 (p1), −12.76 / −12.55 / −9.78 (replace); all cluster CIs exclude 0.

Training curves (train-domain probe, 64 never-trained episodes, span-exact oracle acc):
step 1 0.0% → 250 0.19 → 500 0.34–0.45 → 750 0.59–0.69 → 1,000 0.80–0.81 → 1,500 0.83–0.91 →
final 0.953 (p0) / 0.984 (p1) / 0.984 (replace), while `wrong_book`/`none` stay at 0.0 and
`shuffled` at 0.391–0.422 (= the `L=1` identity third). Final probe CE/tok: oracle
0.60 / 0.60 / 0.57 vs wrong_book 13.04 / 12.92 / 12.88 vs none 10.86 / 10.04 / 10.10; oracle CE
drops steeply from ~3.3 at step 500 to 1.6–1.7 at step 1,000 and ~0.6 by step 4,000.

**E1 reading: `PLAIN_ARM_EXPLOITS_SUPPLIED_MEMORY_BACKBONE_OK_DELIVERY_SELECTIVITY_IS_THE_BOTTLENECK`.**
At 20M tokens the plain 2L attention model (and both bio-plastic variants) copies the directly
supplied target span almost perfectly on held-out dev books (`L=1` 98–99%, `L=2` 94–97%,
`L=3` 90–92%), while the same class of model gets 0–1/232 on the ruler's `recall_far` (long-range
recall from its own stream) at the same budget. **The earlier 2L failure is not "the backbone
cannot use memory"; it is memory delivery/selectivity** (retrieving the right span into context
/ from the plastic state). E2/E3 follow; this does not validate the gate.

- **Gate / plastic diagnostics (diagnostic only):** gates are open (tail mean η 0.286 for
  `p1`, 0.296 for `p1-replace`; slow gate 0.267 / 0.277; `‖S^f‖` 13.7 / 15.4, `‖S^s‖` 108.5 /
  133.1; `ENGAGED_GATES_OPEN`). Dev-oracle plug-ins: `p1` learned 95.7% vs `gateoff` 95.4%
  (+0.29 pp, cluster CI [−0.58, 1.15], McNemar p=1; NLL +0.023 worse without gates, CI
  [0.008, 0.043]), `gate1` 95.4% (+0.29 pp, p=1), `randomwrite` 95.4% (+0.29 pp, p=1),
  `stateoff` identical (95.7%, 0.0000); `p1-replace` learned 94.5% vs `gateoff` 93.7%
  (+0.86 pp, CI [−0.29, 2.01], p=.375), `gate1` 94.8% (−0.29 pp, p=1), `randomwrite` 94.2%,
  `stateoff` identical. **The plastic state contributes at most ~0.02–0.04 NLL/token and no
  detectable top-1: the oracle copy is attention-driven, consistent with the gate-selectivity
  negative.** The bio fill arm is numerically ≈ the plain arm (95.7% vs 94.8%, 3 tasks), i.e.
  at this budget the plastic side-path neither adds nor removes copy capability.
- **Frozen 8k dev ruler v1 (no-harm):** no harm for any arm; at mid all arms are in fact
  *better* than the parent same-budget baseline: `cloze_mc` 86 / 88 / 82 of 174 (49.4 / 50.6 /
  47.1%) vs parent 54 / 60 / 63 (31.0 / 34.5 / 36.2%); `recall_far` 11 / 12 / 11 of 232 vs
  parent 0 / 0 / 1; `recall_near` 5/87 each vs 0 / 0 / 1; `lm_block` BPB 1.893 / 1.905 / 1.918
  vs 2.316 / 2.356 / 2.311 (−0.39…−0.45, all cluster CIs < 0); `cloze_open` 1 / 1 / 0 of 174 vs
  0 / 0 / 0. The oracle-copy+NTP objective therefore does not harm LM/cloze and appears to be a
  better NTP curriculum at this budget (dense answer-position supervision on natural spans +
  clean NTP windows). This is a secondary, exploratory observation on the development ruler —
  not a pre-registered claim and not a semantic claim.
- **Caveats:** single seed 20261224; mid is NOT pre-registered and ~7× below the 140M budget;
  exact-copy toy task (target literally present, single pair, no multi-pair interference /
  selection needed) — a ceiling, not semantics; `shuffled` is informative only for `L≥2`;
  fast (1.23M tokens) shows no usable signal for p0/p1 (and only `L=1` partial for replace) —
  the copy circuit forms between ~1.2M and 20M tokens (probe: ~0.8 oracle acc by step 1,000 = 4M
  tokens); dev is the 8k development ruler (tune with care); any positive must replicate at seed
  20261225 and the full budget before a claim about the 2L harness, and nothing here is evidence
  about the 6-layer / 16k models or general semantics.
- **Next (per review):** E2 pattern separation/completion testbed; E3 two-system replay loop.
  Do not spend more on gate selectivity for this failure mode: the gate is not the limiter of
  supplied-memory use; delivery/selectivity (getting the right span into context / out of the
  plastic state) is.

### Timing (mid snapshot, RTX 3050 4 GB)

Train 270.8 s (`p0`) / 623.0 s (`p1`) / 396.4 s (`p1-replace`), each in ≤ 150 s chunks with
`--resume`; dev-oracle + ruler eval 14.4 / 60.4 / 37.8 s; each ruler plug-in eval 35.6–62.3 s.
Fast: train 30.8 / 50.7 / 40.8 s; evals 17.3 / 68.8 / 38.3 s; plug-ins 38.9–76.9 s.

