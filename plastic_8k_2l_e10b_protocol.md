# E10b — selective, position-safe attention-read memory-token interface on 2L/8k language (card `t_93285871`) — pre-registered protocol

Parents (READ-ONLY, never modified): `plastic_8k.py` (frozen 8k dev ruler v1 + stream helpers),
`plastic_8k_2l.py` (2L/8k language harness), `memory_tokens.py` (frozen `MemoryTokenBank`),
`plastic_8k_2l_e10.py` + `plastic_8k_2l_e10_protocol.md` + `plastic_8k_2l_e10_results_full.{json,md}`
(E10, commit `0cfbd99`: attention-read memory-token bank, `ATTENTION_INTERFACE_STILL_HARMS_LANGUAGE`),
`plastic_8k_2l_e8.py`/`plastic_8k_2l_e8b.py` (+ protocols/results), `stats_conventions.py`,
`general_semantics.py`, `train_cortex.py`, the frozen early-fact plan/suites under
`runs/plastic_8k_2l_e10/` and the frozen 8k dev ruler v1 (`013f9f75d411f01f`, 696 tasks).
This addendum describes **only E10b**, an isolated add-on with artifacts under
`runs/plastic_8k_2l_e10b/`.

Status: every constant, mapping, arm, budget, endpoint, floor, margin, Holm family, gate and
verdict rule below is fixed in `plastic_8k_2l_e10b.py` + `configs/plastic_8k_2l_e10b.json`
**before any fast or full training or evaluation**. Fast work is local only (CPU tests +
300-step fast gate, slices ≤ 150 s, no local full/mid run); no rental spend by the worker, no
push, no subagents, no docs/website edits outside README/readme_copy/PROJECT_INDEX sync; no
6L/8k port work. Frozen assets, E10/E8/E8b parents and E10 checkpoints/plan/suites are
untouched (parent + frozen hashes verified in audit). E9 stays parked.

## 1. Role and scope (language-harm fix test, not scaling evidence)

E10 (full 140M-token arms, commit `0cfbd99`) showed that the K=8 attention-read memory-token
bank **solves the frozen early-fact task** (test top-1 0.9900 vs shuffled .3400 / param-plain
.3583 / plain .3533 / external-note .4750; F-A..F-E all cleared; attention mass on memory
0.54–0.70) but reading was `ATTENTION_INTERFACE_STILL_HARMS_LANGUAGE`: cloze_mc 0.5345 vs
0.6724 plain (−13.79 pp), recall_near 0.0920 vs 0.1724 (−8.05 pp), lm_block BPB 1.57633 vs
1.56778 (+0.00855, inside the +0.02 NI margin), recall_far 15/232 vs 18/232; shuffled arm BPB
1.60122 (+0.03344 harm); `e10-memtoken@memoff` BPB 1.99959 vs 1.56778 (plain path collapsed).
Diagnosis in the card: (a) memory was prepended to EVERY NTP window and ruler chunk, so the
backbone co-adapted to always-available memory; (b) memory tokens reused `pos_emb` rows
0..K−1 while query tokens also use rows 0..K−1 (**duplicate absolute positions**).

**E10b is a pre-registered language-harm fix test with two changes:**
1. **Position fix (all four E10b memory arms):** dedicated learned memory-position embedding
   `mem_pos` [K=8, d=384] (3,072 params) for the memory tokens; query tokens keep their exact
   plain positions.  No memory token uses `pos_emb`; no query token uses `mem_pos`.
2. **Selective on-demand routing (primary `e10b-cond-mem`):** memory tokens are prepended ONLY
   on the early-fact / retrieval-query path (A → K memory tokens → Q); ordinary NTP windows
   and the standard frozen-ruler language evaluation run the **plain LM path** with no memory
   tokens, and that plain NTP path is **trained from scratch** jointly with the memory path.

E10b is an interface test, NOT scaling evidence; absolute numbers are not comparable with 6L.

## 2. Interface (position fix, routing, dropout, arms)

### 2.1 Position mapping (EXACT; all 4 E10b arms)

- Model: `MemPosTwoLLM(m2.TwoLLM)` — the unmodified plain 2L/8k skeleton (`d_model` 384, 2
  blocks, 6 heads, `d_ff` 1536, ctx 256, vocab 8192, learned absolute positions `pos_emb`
  [256, 384], tied embeddings, seed 20261224, from scratch) **plus** a dedicated learned
  `mem_pos` parameter [K=8, d=384], created after the backbone with `N(0, 0.02^2)` (the
  `pos_emb` init convention).  Backbone init stream is bitwise identical to `m2.TwoLLM` /
  `m2.build_model('2l-p0')` (audited).
- Memory token input: `x_mem[k] = mem_k + mem_pos[k]`, k = 0..K−1.
- Query token input: `x_q[t] = tok_emb(q_t) + pos_emb[t]`, t = 0..T−1 (plain positions
  0..255, exactly as the plain path; no shift, no dropped token).
- Forward sequence: `x = [x_mem[0..K−1], x_q[0..T−1]]`, length `K + T ≤ 264`.  Query logits =
  `logits[K : K+T]`.  Causal attention: query token t attends to all K memory tokens and to
  query tokens 0..t.
- Chunking on the frozen ruler is identical to `p8.StreamScorer` / `p8.eval_family lm_block`
  (end-aligned ≤256-token chunks); `val_nll` is the trunk-only plain single-chunk forward on
  the fixed 960-window val grid.
- Audit invariants: manual-attention replica == model forward; blocks[0] input query slice ==
  `tok_emb(q) + pos_emb(0..T−1)` exactly and memory slice == `mem + mem_pos` exactly;
  perturbing `pos_emb` rows 0..K−1 leaves the memory slice unchanged and changes the query
  slice; perturbing `mem_pos` changes the memory slice and leaves the query slice unchanged;
  zeroing all attention `qkv` weights makes memory tokens have zero effect on query logits
  (≤ 1e-6 bitwise; no additive residual readout/head/logits bias); plain `forward_chunk` is
  invariant to `mem_pos` (bitwise).

### 2.2 Writer (identical frozen bank as E10)

`memory_tokens.MemoryTokenBank(d_model=384, n_tokens=8, rank=64, max_pos=64)` (+227,840
params). `mem = bank.write(tok_emb(A).detach(), mask)` → [B,8,384] from the **detached**
token embeddings of the early segment A (no gradient into `tok_emb` through the write path).
Reader = the LM's own causal self-attention (no additive residual path, no vocab readout head).

### 2.3 Conditional routing (PRIMARY `e10b-cond-mem`; also `e10b-cond-mem-shuffled`)

- **NTP path:** the 8 frozen 256-token windows are forwarded with the PLAIN path
  (`model.forward_chunk`): no memory tokens, no `mem_pos`.  This path is trained (not
  frozen/wrapped): `CE_ntp` is a real plain LM loss on the same windows as E10/E8.
- **Early-fact path:** memory written from A is prepended at the dedicated memory positions to
  the query Q; the 4 single-token place candidates are read from the logits at the last query
  token (`logits[K + |Q| − 1]`); `CE_fact` = 4-way candidate CE.
- **Standard frozen-ruler language evaluation:** mode **plain** — every chunk is a plain
  forward with no memory tokens (`E10bRulerScorer(mode='plain')` ≡ `p8.StreamScorer`).
- **Own memory-off plug (`@memoff`)** for cond arms is the same plain forward (evaluated
  explicitly and asserted row-identical to the standard eval).
- **Forced-memory stress plug (`@forced_mem`, primary only, descriptive):** the same cond
  checkpoint evaluated with memory tokens force-prepended to every ruler chunk a>0 (memory
  written from `ids[max(0, a−768):a]` at the dedicated positions, the always-on-arm rule).
  Pre-registered reading: if the standard conditional eval is clean but the forced-memory
  stress still harms language, state that the interface is **safe only when query-gated, not
  always-on**.

### 2.4 Memory-token dropout (`e10b-dropout`)

Memory on every NTP window as in the always-on arms (dedicated positions), but each of the 8
NTP windows is independently nulled with **p = 0.5**: at training step s (0-indexed) the mask
is `numpy.random.default_rng([SEED, s]).random(8) < 0.5` (deterministic given (SEED, s),
independent of device/optimizer state).  A nulled window's memory is **K zero vectors at the
dedicated memory positions** (slots present, no content); nulled windows give the writer no
gradient.  The early-fact query path memory is **always on** (dropout applies to NTP windows
only).  Dropout is **OFF at evaluation** (memory always on for the arm's learned interface).
Measured over steps 0..299 the mean null fraction is ≈ 0.5 (audited: |mean − 0.5| ≤ 0.07).
The step with an all-keep mask reproduces the posfix step bitwise; any drop changes `CE_ntp`.

### 2.5 Arms (4 new; identical data/order/seed/steps/objective)

| arm | role | kind | NTP windows | early-fact path | standard ruler eval | ruler plugs |
|---|---|---|---|---|---|---|
| `e10b-cond-mem` | **PRIMARY** selective conditional on-demand memory | cond | plain (no memory) | memory (dedicated positions) | plain | `memoff`, `forced_mem` |
| `e10b-cond-mem-shuffled` | CONTROL (memory-content, conditional): memory written from a different example (early-fact batch roll by 1; next task at eval) | cond | plain | memory from next task | plain | `memoff` |
| `e10b-dropout` | CONTROL (memory dropout): memory on every NTP window, 50% per-window null memory (dedicated positions), eval all-on | memtoken | memory (50% null) | memory | mem | `memoff` |
| `e10b-posfix` | CONTROL (posfix): E10 always-on memory on NTP and ruler chunks with dedicated positions only (no dropout, no routing) | memtoken | memory (all on) | memory | mem | `memoff` |

Early-fact eval modes: `e10b-cond-mem` {`memory`, `memoff`, `shuffled_eval`};
`e10b-cond-mem-shuffled` {`learned` (= next task's A), `memoff`}; `e10b-dropout` and
`e10b-posfix` {`memory`, `memoff`, `shuffled_eval`}.  `memory` = memory written from the
task's own A at dedicated positions; `memoff` = plain Q forward; `shuffled_eval` = memory from
the next task's A.

### 2.6 Read-only E10 references (never modified; plain-path identity)

The read-only references are E10's `e10-plain` (plain 2L/8k d_ff 1536, 6,786,816 params),
`e10-param-plain` (d_ff 1684, 7,014,144 params; ≈ the E10b total 7,017,728 = **99.95 % /
−3,584 params** because E10b adds the 3,072-param `mem_pos`), and E8's plain `e8-p0-obj001`
(recall_far point ref).  **Plain-path identity (verified in audit):** the E10b plain NTP path
uses the same frozen windows, objective, optimizer, seed and steps as E10's plain arm, and its
forward is bitwise identical to `m2.TwoLLM.forward_chunk`; the audit asserts that an E10b
conditional step with `lam_fact = 0` reproduces `e10.e10_step_loss(kind='plain')`'s `CE_ntp`
bitwise (≤1e-6).  Identity of code/data/objective/seed is therefore bitwise.

**What the read-only E10 artifacts expose (pre-registered statistical consequence):** the E10
*full* artifacts in the repo are the aggregate results JSON (`plastic_8k_2l_e10_results_full.json`)
with per-book (`per_book`) counts but **no per-task rows and no full checkpoints**, so
comparisons against read-only E10 refs at full budget use a **per-book cluster bootstrap CI on
the pooled diff + exact two-sided Fisher test on pooled counts** (no task CI / no McNemar); at
the *fast* budget the E10 fast per-task eval JSONs exist locally and are used for **full
paired** tests (exact McNemar + task & book-cluster bootstrap CIs).  All in-bundle contrasts
(F-A, F-E, within-bundle language contrasts, plugs, forced-memory stress) are always paired.
E10 ref per-book counts are recovered from the read-only E10 full results `per_book.b_k`/`n`
of the corresponding E10 comparison and audited (sums match the E10 reported `b_k`/`b_acc`).

## 3. Objective (all 4 arms; identical data / order / seed / steps)

`loss = CE_ntp + 0.01 · CE_fact`:

- **CE_ntp**: the same 8 frozen NTP windows × 256 targets = 2,048 NTP targets/step
  (`runs/gs8k_dev/windows.json`, `corpus_v2/v2_8k/train.bin`).  Cond arms: plain forward (no
  memory tokens).  Always-on arms: each window preceded by K=8 memory tokens written from the
  up-to-768 preceding stream tokens (`mm[max(book_start, off−768):off]`) at dedicated positions;
  `e10b-dropout` nulls p=0.5 of the windows per step (K zero vectors).
- **CE_fact**: mean over the 2 frozen early-fact training tasks of the step (slot 0 synthetic
  carry + slot 1 natural early-fact, from the frozen E10 plan) of the 4-way candidate CE at the
  last query token; ALL four arms use the memory path here.
- **λ_fact = 0.01** (repaired-objective convention; AdamW is scale-invariant for the writer's
  own parameters, which receive CE_fact gradient only).  For cond arms the writer and `mem_pos`
  receive CE_fact gradient only; the backbone receives CE_ntp (plain) + 0.01 · CE_fact
  (memory-path) gradient.  The frozen masked-recall episodes (`episodes.npz`) are NOT used.
- AdamW lr 5e-4 / wd 0.1 / betas (0.9, 0.95) / grad clip 1.0, bf16 autocast on CUDA, cosine
  decay to 5e-5 with linear warmup; seed 20261224; from scratch.

## 4. Taskbed, frozen assets, leakage (unchanged from E10)

Identical frozen E10 assets, sha-verified: early-fact train plan
(`runs/plastic_8k_2l_e10/earlyfact_plan_train.npz`, sha `f4ff470b…`), val suite 300
(`c31ac803…`), test suite 600 (`4e1c6ce9…`), plan_meta; frozen 8k ruler v1
(`013f9f75d411f01f`, 696 tasks); frozen NTP windows; frozen train/val bins.  No new task data
is built.  The leakage audit (`plastic_8k_2l_e10b.py leakage` → `runs/plastic_8k_2l_e10b/leakage_e10b.json`)
re-runs the 16-token shingle audit on the same 68,358 training streams + 900 suite tasks and
must report 0 held-out-book shingle hits, 0 truncated-tail candidate hits, 0 gap violations and
0 suite tasks with ≥50 % of their A+Q shingles in `train.bin`.  The E10b plan/suites are the
hash-verified E10 files (nothing rebuilt).

## 5. Endpoints, pre-registered statistics, floors and readings

**Primary endpoint — frozen early-fact test suite pooled top-1 (600 tasks: 400 synthetic + 200
natural; 4-way candidate choice, chance 25 %).**  In-bundle: exact two-sided McNemar on paired
discordant tasks + val-segment cluster bootstrap (book = `filler_off // 8192`) and task paired
bootstrap 95 % CIs (N_BOOT = 4000, seed 1234).  Read-only E10 refs at full: per-book cluster
bootstrap 95 % CI on the pooled diff (N_BOOT = 4000, seed 1234; resample books with replacement
from the E10 `per_book` counts) + exact two-sided Fisher on pooled counts; at fast: paired
rows.  Holm within family; candidate-softmax gold NLL reported alongside.

**Primary family (Holm m = 5; informative floor acc ≥ 30 %):**
- **F-A** `e10b-cond-mem[memory]` vs `e10b-cond-mem-shuffled[learned]` — paired (content control);
- **F-B** `e10b-cond-mem[memory]` vs read-only E10 `e10-param-plain[truncated]` (param/opt control);
- **F-C** `e10b-cond-mem[memory]` vs read-only E10 `e10-plain[truncated]` (truncated LM baseline);
- **F-D** `e10b-cond-mem[memory]` vs read-only E10 `e10-plain[note]` (external-note baseline);
- **F-E** `e10b-cond-mem[memory]` vs `e10b-cond-mem[memoff]` — paired (own memory-off plug).

Cleared ("informative gain") iff diff > 0, **all** reported 95 % CIs exclude 0 (paired: cluster
and task; read-only-ref: cluster only), Holm-adjusted p < .05, and the candidate arm's pooled
top-1 ≥ 30 %.  **Primary cleared** = F-A **and** F-B **and** F-C **and** F-D cleared **and**
pooled test top-1 ≥ **90 %** (≥ 540/600; card requirement).  Secondary (Holm m = 5 within each
split): the same comparisons on synthetic-only (n = 400) and natural-only (n = 200); val suite
(n = 300) is descriptive only.

**Language-health family — frozen 8k ruler v1 `lm_block` BPB (29 blocks × 8192 tokens; sha
`013f9f75d411f01f`; non-inferiority margin +0.02 BPB; Holm m = 4):**
- **L-A** `e10b-cond-mem` (standard PLAIN-path eval) vs read-only `e10-plain`;
- **L-B** `e10b-cond-mem` (standard PLAIN-path eval) vs read-only `e10-param-plain`;
- **L-C** `e10b-dropout` (always-on memory path) vs read-only `e10-plain`;
- **L-D** `e10b-posfix` (always-on memory path, dedicated positions) vs read-only `e10-plain`.
Cleared non-inferior iff point diff ≤ +0.02 BPB **and** (when paired 29-book rows exist at
fast) the paired block-bootstrap 95 % CI upper bound ≤ +0.02; harm iff point diff > +0.02 BPB
(point-only convention at full per the E10 protocol; at fast also CI lower > 0).
Paired **in-bundle** `lm_block` contrasts (descriptive, 29-book paired block bootstrap + task
bootstrap CIs): W-A cond-mem vs dropout, W-B cond-mem vs posfix, W-C cond-mem vs
cond-mem-shuffled.  Per-arm `lm_block` BPB vs read-only `e10-plain` is also reported for all
four arms (retention).

**No-harm families vs read-only `e10-plain` (Holm m = 4: the 4 arms, within each family):**
`cloze_open`, `cloze_mc`, `recall_near` top-1.  At fast: paired exact McNemar + cluster CI
(E10 fast rows).  At full: exact two-sided Fisher on pooled counts (arm's k/n vs E10 plain's
k/n from the E10 full results); **harm** iff arm acc < plain acc and Holm p < .05; gain
reported symmetrically.

**Forced-memory stress diagnostic (`e10b-cond-mem@forced_mem`, descriptive):** paired (same
checkpoint) contrast of forced-memory vs standard eval on the frozen ruler: lm_block BPB diff
(29-book paired block bootstrap CI; `forced_harm` iff diff > +0.02 and CI lower > 0) and
`cloze_open`/`cloze_mc`/`recall_near` paired exact McNemar + cluster CI (Holm m = 3;
`harm` iff diff < 0, CI upper < 0 and Holm p < .05).  `forced_memory_stress_harms_language` =
lm_block harm OR any no-harm family harm.  Pre-registered reading: if the standard conditional
eval is clean but forced memory still harms → the interface is safe only when query-gated, not
always-on.

**Secondary — `recall_far` span-exact top-1 on the frozen ruler (Holm m = 3, floor ≥ 5 %):**
R-A cond-mem vs read-only `e10-plain`; R-B vs read-only `e10-param-plain`; R-C vs read-only E8
`e8-p0-obj001` (point only).  Same paired (fast) / per-book cluster CI + Fisher (full) rule.

**Retention guard (per arm):** `lm_block` BPB harm vs `e10-plain` (point diff > +0.02 at full;
paired CI lower > 0 at fast) and no harm in any no-harm family; healthy required for the top
reading and for `dropout_removes_harm` / `posfix_removes_harm`.

**`@memoff` parity (primary):** the primary's registered `@memoff` plug `lm_block` BPB ≤
`e10-plain` + 0.02 (for cond arms this is the standard plain path; asserted identical to it).

**Removes-harm flags (pre-registered definition):** for arm X ∈ {dropout, posfix,
cond-mem-shuffled}: `X_removes_harm` = (standard `lm_block` BPB diff vs `e10-plain` ≤ +0.02 and
no lm_block harm) **and** no harm in any no-harm family **and** its `@memoff` plug `lm_block`
BPB ≤ `e10-plain` + 0.02 (usable plain path).

**Interface diagnostics (descriptive):** attention probability mass from the scoring (last real
query) token onto the K memory-token key positions (summed over K, mean over heads, per block)
for fact queries (`memory` mode), for the dropout/posfix ruler chunks, for the forced-memory
stress chunks and for the `memoff` plugs (None by construction); memory-token L2 norms,
pairwise cosine, consecutive-task memory distance; dropout null fraction per logged step;
writer/read separation; params/FLOPs/VRAM/step-time accounting.

**MDE:** at the E10 plain truncated accuracy p0 on n = 600: `2.8·sqrt(2p0(1−p0)/n)` pp; exact
McNemar bar after Holm m = 5; informative floor 180/600; primary reading floor 540/600 (90 %).

**Pre-registered readings (full budget; fast reports the same statistics descriptively):**
- `SELECTIVE_MEMTOKEN_LANGUAGE_CANDIDATE` — primary cleared (F-A..F-D cleared and ≥ 90 % test
  top-1) **and** L-A and L-B non-inferior **and** no cloze_open/cloze_mc/recall_near harm for
  the primary **and** retention guard healthy for the primary **and** `@memoff` parity
  (≤ plain + 0.02) **and** audit ok → candidate for a controlled replication / 16k decision
  later (do NOT start 6L here).  Any positive is single-seed `PILOT_POSITIVE_PENDING_REPLICATION`.
- `SELECTIVE_MEMTOKEN_FACT_FAILED` — primary early-fact fails (not all of F-A..F-D cleared, or
  pooled test top-1 < 90 %), **or** attention mass on memory tokens for the fact queries < 0.02
  or memory norm < 0.01 (interface unused / collapsed).
- `SELECTIVE_MEMTOKEN_STILL_HARMS_LANGUAGE` — primary passes early-fact but standard language
  harm persists (L-A or L-B harm, or any no-harm family harm for the primary, or retention
  guard unhealthy, or `@memoff` parity fails).
- `SELECTIVE_MEMTOKEN_PARTIAL_UNCLEARED` — otherwise (e.g. fact cleared, no harm, but a required
  NI/flags condition not met).
- suffix `_AUDIT_NOT_OK` if the audit did not pass.
- fast-only verdicts: `FAST_GATE_PASSED_RUN_FULL_ON_RENTAL` / gate failed
  (`TASK_NOT_LEARNED_AT_FAST_OR_GATE_FAILED`).

**Fast gate (pre-registered; E8/E10 gate convention, 4 criteria):** (i) all 4 arms complete
300 steps with finite loss and tail train `ce_ntp` < step-1 `ce_ntp`; (ii) mechanism engaged:
primary tail (last 25 % of logged steps) `mem_norm` > 0.01, `mem_task_diff` > 0.01, mean over
blocks of `attn_mass_mem_last_L*` > 0.02; shuffled tail `mem_norm` > 0.01; posfix tail
`mem_ntp_norm` > 0.01 (always-on memory path active); (iii) objective language sanity: the
primary's standard (plain-path) `lm_block` BPB ≤ E8 fast plain ref 2.27627 + 0.03 **and** ≤ E10
fast `e10-plain` 2.27801 + 0.03 (trained plain path not collapsed at 300 steps); (iv) audit
`all_ok`; and λ_fact = 0.01 recorded in all arms' train/eval JSONs.  The draft learnability
check ("primary tail-25 % train `ce_fact` mean < first logged `ce_fact`") is retained only as
an informational diagnostic (2-task batch noise at 300 steps; same as E10).  Early-fact
learning is NOT expected at 300 steps; at fast the early-fact suites are descriptive.  If the
gate passes, the full-budget rental bundle is prepared; else honest negative.

## 6. Budgets, isolation, chunking, heat

- **fast** (pre-registered local gate): 300 steps × 4,096 = 1,228,800 tokens/arm, warmup 30,
  log_every 25, ckpt at end; label `FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE`; 4 arms trained,
  val'd, ruler-eval'd (standard + plugs) and early-fact-eval'd locally on the RTX 3050 in
  slices ≤ 150 s with `--resume` and ≥ 25 s cooling (`local_plastic_8k_2l_e10b_run.sh`).
- **full** (pre-registered single-seed pilot; **NOT run locally**): 34,179 steps × 4,096 =
  **139,997,184 tokens/arm** (the first 34,179 steps of the frozen NTP window plan + the first
  34,179 steps of the frozen early-fact train plan), warmup 500, val every 2,000 steps,
  **resumable 250-step checkpoints**; label `SINGLE-SEED PILOT ... PILOT_POSITIVE_PENDING_
  REPLICATION` (replicate at seed 20261225).  Full training refuses to start unless the
  isolated snapshot (`runs/plastic_8k_2l_e10b/full_snapshot/snapshot_manifest.json`, written by
  `snapshot-full` before any full training, with module/protocol/config/plan sha256 + parent/
  frozen checks + budgets) exists and matches the current module sha.  Full runs **only** on a
  rented cheaper GPU (8 GB VRAM ample; E10 fast-gate peak VRAM < 1.5 GB) operated by the user
  via `rental_e10b_run.sh` + `dist/e10b_rental_bundle.tgz`; the worker never rents.

## 7. Audit (`plastic_8k_2l_e10b.py audit`)

Asserts: constants (λ_fact 0.01, K 8, rank 64, max_pos 64, bank 227,840, mem_pos 3,072, added
230,912, total 7,017,728, dropout p 0.5 + RNG scheme, gap 256, mem_ctx 768, budgets 300/34,179,
tokens 1,228,800/139,997,184, seed, floors/margins/Holm, 4 arms); frozen asset hashes (7) and
dev-ruler sha `013f9f75…`; parent hashes (E10 module/protocol/config/results/plan/suites/fast
refs + E8/E8b/memory tool files); frozen plan/suite sha256 vs E10 plan_meta, counts 600/300,
0 gap/tail/gold violations, sampled plan integrity; leakage audit clean (68,358 train streams
+ 900 suite streams); analytic == built params for all 4 arms (7,017,728 = 6,786,816 + 227,840
+ 3,072); efficiency spec vs computed; init equality (4 backbones bitwise equal; `mem_pos`
equal; banks equal; backbone == `m2.build_model('2l-p0')` bitwise; plain forward parity of
`MemPosTwoLLM` with `m2.TwoLLM`); **position fix** (blocks[0] input query slice == plain
embeddings and memory slice == mem + mem_pos; perturbing `pos_emb` rows 0..K−1 leaves the
memory slice unchanged; perturbing `mem_pos` leaves the query slice and the plain path
unchanged; no query token dropped; T=256 forward length K+256; manual-attention replica ==
forward; zero-qkv ⇒ memory effect ≤ 1e-6; memory changes query logits at init); **conditional
routing** (cond NTP `CE_ntp` == `e10.e10_step_loss(kind='plain')` `CE_ntp` ≤ 1e-6;
`ntp_memory_applied == 0`; CE_ntp-only step gives exactly zero gradient to the bank and
`mem_pos` while the plain backbone receives gradient; CE_fact-only step sends nonzero gradient
to all 7 writer tensors, `mem_pos` and the backbone; early-segment-only token rows get exactly
zero `tok_emb` gradient; writer input detached; write path no gradient to `tok_emb`); **dropout**
(mask deterministic, 50 % mean null fraction, all-keep step == posfix step, some-drop step
differs, null memory = zeros); **objective** linearity in λ_fact ∈ {0, 0.01, 0.1, 1.0} for
cond and always-on arms; shuffled conditional source = rolled example; 2-step tiny trajectories
finite and arms diverge (banks cond vs shuffled, models cond vs posfix, dropout vs posfix);
ruler scorer (plain parity with `p8.StreamScorer`; first chunk plain; later chunks memory-
conditioned; shuffled-with-same-source == mem; mode mapping per arm/plug); E10 read-only ref
hashes/values and per-book integrity; own-file sha256.

## 8. Deliverables, commands, rental policy, no-harm boundaries

`plastic_8k_2l_e10b.py` (`layout`, `sanity`, `leakage`, `audit`, `snapshot-full`, `smoke`,
`train`, `val`, `eval`, `eval-fact`, `summarize`, `dump-config`),
`configs/plastic_8k_2l_e10b.json`, `tests/test_plastic_8k_2l_e10b.py`,
`local_plastic_8k_2l_e10b_run.sh`, `rental_e10b_run.sh`, `build_e10b_rental_bundle.sh`,
`dist/e10b_rental_bundle.tgz` (if the fast gate passes), this protocol, results
`plastic_8k_2l_e10b_results_fast.{json,md}` (and `..._full.{json,md}` only after the operator's
rental run), artifacts under `runs/plastic_8k_2l_e10b/` (leakage, sanity, audit, smoke,
fast/), README / readme_copy / PROJECT_INDEX sync, local commit of only E10b files.  No push,
no rent by the worker, no local full run, no subagents, no website/docs edits, **no 6L/8k port
work**; E10/E8/E8b parents, E10 checkpoints/results and frozen suites/checkpoints untouched;
E9 stays parked.

## 9. Post-run notes (added AFTER runs; NOT part of the pre-registration)

### 9.1 Fast run (300 steps, 1,228,800 tokens/arm; local RTX 3050; FAST_SMOKE_ONLY)

- All 4 arms completed 300 steps, finite, `ce_ntp` 9.070/9.070/9.058/9.059 →
  5.827/5.827/5.813/5.815; train 23.6 s (cond-mem) / 63.3 s (cond-shuffled) / 90.5 s (dropout) /
  90.0 s (posfix) — the spread is laptop GPU clock/load variance on the same 3050 (peak VRAM
  390–447 MiB; the 8 GB rental GPU is ample).  `e10b-dropout` mask null fraction ≈ 0.50 (logged
  `ntp_drop_frac` 0.38–0.62 across logged steps).
- Audit `all_ok` (frozen 7/7, parents incl. E10/E8, plan/suite sha, leakage: train 0/68,358
  held-out shingle hits, 0 tail candidate hits, 0 gap violations; suites 900/900 held-out text
  by design, 2 boilerplate shingles in `train.bin` touching 1/900 task (max share 6.7 %),
  dev-ruler overlap 38 boilerplate shingles; analytic == built params 7,017,728 = 6,786,816 +
  227,840 + 3,072; init equality; position-fix invariants: blocks[0] input query slice ==
  `tok_emb + pos_emb(0..T−1)` exactly (0.0), memory slice == `mem + mem_pos` exactly (0.0);
  perturbing `pos_emb` rows 0..K−1 leaves the memory slice unchanged and changes the query
  slice; perturbing `mem_pos` changes the memory slice and leaves both the query slice and the
  plain forward at exactly 0.0; T=256 forward length 264; manual attention replica 2.1e-7;
  zero-qkv memory effect 2.4e-7; memory effect at init 0.316; cond `CE_ntp` == E10 plain step
  `CE_ntp` at abs diff **0.0** (bitwise plain-path identity); cond CE_ntp-only step: bank grads
  all 0.0, `mem_pos` grad 0.0, all 20 plain-backbone params nonzero; CE_fact-only step: all 7
  writer tensors + `mem_pos` + backbone nonzero, early-segment-only token rows exactly 0.0;
  dropout mask deterministic, mean null fraction 0.4958 over steps 0..299, all-keep step ==
  posfix step bitwise (9.008936882019043 both), some-drop step differs; objective linear in
  λ_fact; 2-step trajectories finite and arms diverge; ruler scorer plain parity 0.0, first
  chunk plain 0.0, later-chunk memory effect 0.0096, shuffled-with-same-source 0.0; E10 ref
  per-book sums match the E10 full results).  36 CPU unit tests pass.
- Frozen ruler (standard modes; cond arms on their plain path): `lm_block` BPB
  cond-mem 2.27814 / cond-shuffled 2.27811 / dropout 2.27468 / posfix 2.27532 vs read-only
  E10 fast `e10-plain` 2.27801 and `e10-param-plain` 2.27735 → L-A +0.00013 BPB (paired
  29-book CI [−0.000002, 0.000253]), L-B +0.00079 (CI [−0.00073, 0.00224]), L-C −0.00332,
  L-D −0.00269 → all NI at +0.02 cleared; no `cloze_open`/`cloze_mc`/`recall_near` harm (all
  ties / ≤1.15 pp, no significant harm); `recall_far` 8/232 in all four arms (tie); retention
  guard healthy for all arms.  Paired in-bundle: cond-mem vs dropout +0.00345 BPB
  [0.00304, 0.00388], vs posfix +0.00282 [0.00240, 0.00324], vs cond-shuffled +0.00003.
- Early-fact test suite (600 tasks): cond-mem 32.33 % / [memoff] 33.33 % / [shuffled_eval]
  32.17 %; cond-shuffled 32.33 % / [memoff] 33.5 %; dropout 33.5 % / [memoff] 34.17 % /
  [shuffled_eval] 32.67 %; posfix 34.17 % / [memoff] 35.5 % / [shuffled_eval] 33.67 % — all at
  the natural-split prior (≈53 % natural / 25 % synthetic), i.e. **no early-fact learning at
  300 steps** (expected: it is the full-budget object of study); F-A…F-E all not cleared at
  fast; the mechanical reading string is therefore `SELECTIVE_MEMTOKEN_FACT_FAILED` at fast
  (non-evidential; `reading_scope` in the results JSON).
- Fast gate: (i) all 4 arms completed/finite/ce_ntp decreased — True; (ii) mechanism engaged —
  True: primary tail-25 % `mem_norm` 0.192–0.199, `mem_task_diff` 0.019, mean attn mass on
  memory (fact queries) L0 0.351 / L1 0.463; shuffled tail `mem_norm` 0.199; posfix tail
  `mem_ntp_norm` 0.099; (iii) objective language sanity — True: primary standard (plain-path)
  `lm_block` BPB 2.27814 ≤ E8 fast plain ref 2.27627 + 0.03 and ≤ E10 fast `e10-plain`
  2.27801 + 0.03; (iv) audit `all_ok` — True; λ_fact 0.01 recorded in all arms →
  `FAST_GATE_PASSED_RUN_FULL_ON_RENTAL`.  (Draft ce_fact learnability criterion met=False for
  all 4 arms — informational only, same 2-task batch-noise pattern as E10.)
- Diagnostics: fact-query attention mass on memory tokens cond-mem L0 0.351 / L1 0.463
  (mem_pair_cos 0.669, mem_consec_diff 0.019), shuffled arm L0 0.349 / L1 0.469; rule-attn
  mass on ruler chunks for the always-on arms ≈ uniform-geometry baseline (dropout 0.0264,
  posfix 0.0295 on lm_block; geometry K/(K+T) = 8/264 ≈ 0.0303); forced-memory stress
  (`e10b-cond-mem@forced_mem`): lm_block BPB 2.28784 vs standard 2.27814 (+0.00971 BPB, CI
  [0.008455, 0.010947]) and forced attention mass 0.0249; `@memoff` plugs: cond-mem identical
  to standard (diff exactly 0.0), dropout@memoff 2.28134 (std mem 2.27468), posfix@memoff
  2.28353 (std mem 2.27532).
- Rental bundle `dist/e10b_rental_bundle.tgz` (sha256 in `dist/e10b_rental_bundle.sha256`)
  validated by unpacking + staging the frozen assets from `dist/plastic_8k_2l.tgz`: sanity,
  audit, tests, `snapshot-full`, smoke OK.  Full 140M arms NOT run (operator's rented 8 GB GPU
  via `rental_e10b_run.sh`).
- Implementation note (not a pre-registration change): the eval JSON `params` field initially
  double-counted `mem_pos` (a `num_params` override on `MemPosTwoLLM` on top of the parent's
  `sum(p.numel() for p in self.parameters())`); the override was removed, the unit test
  `test_params_full` now asserts `m.num_params() + b.num_params() == 7,017,728`, and the fast
  evals/summary were regenerated (checkpoints unchanged; all metrics identical, `params` field
  corrected to 7,017,728).

