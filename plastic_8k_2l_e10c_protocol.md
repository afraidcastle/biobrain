# E10c — independent-seed replication (seed 20261225) of the E10b selective, position-safe attention-read memory-token interface on 2L/8k language (card `t_1609c630`) — pre-registered protocol

Parent (READ-ONLY, never modified): E10b card `t_93285871`, commit `8304b96` (fast) /
`4d55f31` (full): `plastic_8k_2l_e10b.py`, `plastic_8k_2l_e10b_protocol.md`,
`configs/plastic_8k_2l_e10b.json`, `tests/test_plastic_8k_2l_e10b.py`,
`plastic_8k_2l_e10b_results_fast.{json,md}`, `plastic_8k_2l_e10b_results_full.{json,md}`,
`runs/plastic_8k_2l_e10b/{leakage_e10b,audit_2l_e10b,sanity}.json` + fast evals/fact-evals/val
+ fast checkpoints (all hash-pinned in E10c). Also read-only: `plastic_8k.py` (frozen 8k dev
ruler v1 + stream helpers), `plastic_8k_2l.py` (2L/8k skeleton), `memory_tokens.py` (frozen
`MemoryTokenBank`), `plastic_8k_2l_e10.py` + protocol + full/fast results (E10, commit
`0cfbd99`), `plastic_8k_2l_e8.py`/`e8b.py` (+ protocols/results), `stats_conventions.py`,
`general_semantics.py`, `train_cortex.py`, the frozen early-fact plan/suites under
`runs/plastic_8k_2l_e10/` and the frozen 8k dev ruler v1 (`013f9f75d411f01f`, 696 tasks).
This document describes **only E10c**, an isolated add-on with artifacts under
`runs/plastic_8k_2l_e10c/`.

Status: every constant, mapping, arm, budget, endpoint, floor, margin, Holm family, gate and
verdict rule below is fixed in `plastic_8k_2l_e10c.py` + `configs/plastic_8k_2l_e10c.json`
**before any fast or full training or evaluation of E10c**. Fast work is local only (CPU tests
+ 300-step fast gate, slices ≤ 150 s, no local full/mid run); no rental spend by the worker,
no push, no subagents, no docs/website edits outside README/readme_copy/PROJECT_INDEX sync; no
6L/8k port work. Frozen assets, E10b/E10/E8/E8b parents and all parent checkpoints/plan/suites
are untouched (parent + frozen hashes verified in audit). E9 stays parked.

## 1. Role and scope (independent-seed replication of a single-seed pilot)

E10b (full 140M-token arms, seed 20261224, commit `4d55f31`) read
`SELECTIVE_MEMTOKEN_LANGUAGE_CANDIDATE` as a **single-seed pilot**
(`PILOT_POSITIVE_PENDING_REPLICATION`): primary `e10b-cond-mem` early-fact test top-1 0.9983
vs shuffled-conditional 0.3283 / E10 param-plain 0.3583 / E10 plain 0.3533 / E10 note 0.4750
(F-A..F-E cleared; synthetic 1.000 / natural 0.995); standard frozen 8k ruler on the trained
plain path: `lm_block` BPB 1.56588 vs E10 plain 1.56778 (NI), vs E10 param-plain 1.56431 (NI),
`cloze_mc` 0.6782 vs 0.6724 (+0.57 pp, no harm), `recall_near` 0.1609 vs 0.1724 (−1.15 pp,
ns), `recall_far` 18/232 vs 18/232, `cloze_open` 0.0057 vs 0.0172 (ns), retention healthy,
`@memoff` parity exact (1.56588). Limits reported honestly: `e10b-cond-mem@forced_mem` harms
language (`lm_block` BPB 1.83807 vs 1.56588, +0.27219; forced attention mass 0.0267) — the
interface is safe **only when query-gated**, not always-on; `e10b-posfix` still harms
`cloze_mc` (0.4885 vs 0.6724, −18.39 pp) at early-fact 0.9883, so dedicated positions alone do
not fix harm; `e10b-dropout` looked clean on no-harm families but `@memoff` 1.79982 (`@memoff`
parity fails). E10b's pre-registered rule: **any positive is PILOT_POSITIVE_PENDING_REPLICATION
and must replicate at seed 20261225 before any claim.**

**E10c is that pre-registered independent-seed replication.** It reproduces the SAME four E10b
arms (identical arm names, architecture, interface, objective, data order rules, frozen
suites/plan/ruler, budget and pre-registered endpoints/statistics) at **seed 20261225**
instead of 20261224, and applies the SAME pre-registered conditions (written in E10b before
its run) to the seed-20261225 result. No new mechanism, no post-hoc endpoint/floor/margin/Holm
change, no rescue or arm tweaks. E10c is an interface/replication test, NOT scaling evidence;
absolute numbers are not comparable with 6L.

## 2. Seed change (EXACT — only SEED and initialization differ)

- `SEED = 20261225` (E10b parent `BASE_SEED = 20261224`); `DATA_SEED = 20261224` unchanged
  (`p8.DATA_SEED`). `assert SEED == 20261225 and DATA_SEED == 20261224`.
- **What changes:** (a) model initialization — `build_model` calls `p8.seed_all(seed)` before
  constructing `MemPosTwoLLM` and the `MemoryTokenBank` (so backbone, `mem_pos` and bank
  weights are drawn from the seed-20261225 stream; `torch.manual_seed` before construction is
  the only RNG consumer); (b) the deterministic `e10b-dropout` per-NTP-window null-memory mask
  RNG `numpy.random.default_rng([SEED, step]).random(8) < 0.5`, which is a function of the run
  seed by the frozen E10b rule (the primary conditional arms do not use this mask).
- **What does NOT change:** architecture (`MemPosTwoLLM` + `MemoryTokenBank(384, K=8, rank=64,
  max_pos=64)` + `mem_pos` [8,384]; 7,017,728 params), interface, arm set/specs, objective
  `CE_ntp + 0.01·CE_fact`, frozen NTP windows (`runs/gs8k_dev/windows.json`), frozen early-fact
  train plan + suites (`runs/plastic_8k_2l_e10/`, sha `f4ff470b…` / `c31ac803…` / `4e1c6ce9…`),
  frozen 8k ruler v1 (`013f9f75d411f01f`), train/val bins, budgets (fast 300 steps; full
  34,179 steps × 4,096 = 139,997,184 tokens/arm, warmup 500, val every 2,000, resumable
  250-step checkpoints), optimizer (AdamW lr 5e-4, wd 0.1, betas (0.9, 0.95), grad clip 1.0,
  cosine to 5e-5, bf16 autocast on CUDA), and every endpoint/statistic/floor/margin/Holm
  family/gate/reading rule.
- **Seed verification (audit, bitwise):** sha256 digest `init_digest(model, bank)` over sorted
  state_dict tensors (backbone + `mem_pos` + bank):
  - E10b parent at seed 20261224: `3cda1169ed179276f96c02b15429ce5a4277d82cb6e502e6af8c854295c79b7b`
    (all 4 E10b arms share it; pinned in E10c and re-derived by calling the read-only E10b
    module at seed 20261224);
  - E10c code at seed 20261224: must equal the E10b digest bitwise (proves the model code is
    unchanged; only the default seed constant differs);
  - E10c at seed 20261225: `8a46c643dd9496904d254f2e1945d852c02b679831fe5c792b0cac80c1401f06`
    (must differ from the E10b digest, max abs weight diff > 1e-4; all 4 E10c arms equal);
  - m2 plain `2l-p0` digests pinned: 20261224 `80c111ea…`, 20261225 `32dd1d5e…`; E10c
    backbone at 20261225 == `m2.build_model('2l-p0', seed=20261225)` bitwise.
- **E10b artifacts bitwise-untouched check:** every E10b parent file is sha256-pinned
  (`PARENT_SHA256`: module, protocol, config, fast/full results JSON+MD, tests, runners,
  artifact builder, leakage/audit/sanity JSON). Locally-present E10b fast artifacts (evals,
  fact-evals, val, train.json/run_meta/train_log) are sha256-pinned in
  `E10B_OPTIONAL_SHA256` (checked when present; not shipped in the rental bundle), and each
  E10b fast checkpoint `ckpt.pt` is checked against the `ckpt_sha256` recorded in its pinned
  `train.json` (seed 20261224) — a transitive bitwise check of the seed-20261224 trained
  artifacts.

## 3. Interface, arms, objective (identical to E10b)

### 3.1 Position mapping (EXACT; all 4 arms)

`MemPosTwoLLM(m2.TwoLLM)`: unmodified plain 2L/8k skeleton (`d_model` 384, 2 blocks, 6 heads,
`d_ff` 1536, ctx 256, vocab 8192, learned absolute positions `pos_emb` [256,384], tied
embeddings, from scratch) plus dedicated learned `mem_pos` [K=8, d=384] (3,072 params,
`N(0, 0.02²)`). Memory token input `x_mem[k] = mem_k + mem_pos[k]`; query token input
`x_q[t] = tok_emb(q_t) + pos_emb[t]` (t = 0..T−1, exact plain positions; no shift/drop);
forward `x = [x_mem, x_q]`, length K+T ≤ 264; query logits = `logits[K:K+T]`; causal attention.
No additive residual path, no readout head, no logits bias. Writer: frozen
`memory_tokens.MemoryTokenBank(384, K=8, rank=64, max_pos=64)` on detached token embeddings
of early segment A (`tok_emb(A).detach()`). Audit invariants identical to E10b (blocks[0]
input slices exact; `pos_emb` 0..K−1 perturbation leaves memory slice unchanged; `mem_pos`
perturbation leaves query slice and plain forward unchanged; manual-attention replica ==
forward; zero-qkv ⇒ memory effect ≤ 1e-6 bitwise; no query token dropped; T=256 forward length
264).

### 3.2 Conditional routing (`e10b-cond-mem`, `e10b-cond-mem-shuffled`)

NTP path: plain forward (`model.forward_chunk`, no memory tokens) — trained, not wrapped.
Early-fact path: memory written from A prepended at dedicated positions; 4-way candidate CE
at `logits[K + |Q| − 1]`. Standard frozen-ruler eval: **plain** mode (no memory tokens);
`@memoff` plug = same plain forward (asserted row-identical). `@forced_mem` stress plug
(primary only, descriptive): memory tokens written from `ids[max(0, a−768):a]` force-prepended
to every ruler chunk a>0.

### 3.3 Memory-token dropout (`e10b-dropout`)

Memory on every NTP window; each of the 8 NTP windows independently nulled with p = 0.5:
mask = `numpy.random.default_rng([SEED, step]).random(8) < 0.5` (deterministic given
(SEED, step), independent of device/optimizer state); nulled window memory = K zero vectors
at the dedicated positions; early-fact query memory always on; dropout OFF at evaluation.
At E10c's replication seed the mask sequence is the seed-20261225 stream (same rule).
All-keep step reproduces the posfix step bitwise; any drop changes `CE_ntp`.

### 3.4 Arms (4; identical names/specs to E10b)

| arm | role | kind | NTP windows | early-fact path | standard ruler eval | ruler plugs |
|---|---|---|---|---|---|---|
| `e10b-cond-mem` | **PRIMARY** selective conditional on-demand memory | cond | plain (no memory) | memory (dedicated positions) | plain | `memoff`, `forced_mem` |
| `e10b-cond-mem-shuffled` | CONTROL (memory-content, conditional): memory from a rolled example / next task at eval | cond | plain | memory from next task | plain | `memoff` |
| `e10b-dropout` | CONTROL (memory dropout): memory on every NTP window, 50% per-window null memory, eval all-on | memtoken | memory (50% null) | memory | mem | `memoff` |
| `e10b-posfix` | CONTROL (posfix): always-on dedicated positions only (no dropout, no routing) | memtoken | memory (all on) | memory | mem | `memoff` |

Early-fact eval modes: `e10b-cond-mem` {`memory`, `memoff`, `shuffled_eval`};
`e10b-cond-mem-shuffled` {`learned` (= next task's A), `memoff`}; `e10b-dropout` and
`e10b-posfix` {`memory`, `memoff`, `shuffled_eval`}.

### 3.5 Read-only references

- **Verdict comparators (unchanged from E10b):** E10 `e10-plain` (plain 2L/8k d_ff 1536,
  6,786,816 params), E10 `e10-param-plain` (d_ff 1684, 7,014,144; 0.99949× E10c total), E8
  plain `e8-p0-obj001` (recall_far point ref); full-budget E10 refs expose per-book counts →
  per-book cluster bootstrap CI on pooled diff + exact two-sided Fisher; fast E10 refs have
  paired rows → paired McNemar + cluster/task CIs. Plain-path code/objective/data order is
  identical to E10's plain arm (same frozen windows/plan/objective); the audit asserts
  E10c cond `CE_ntp` == `e10.e10_step_loss(kind='plain')` `CE_ntp` bitwise on the same
  weights (≤1e-6, expected 0.0) and plain forward parity with `m2.TwoLLM` (0.0). Init seed
  differs by design (replication).
- **Replication parent (NEW; descriptive only, NOT a verdict input):** read-only E10b
  full/fast results (`plastic_8k_2l_e10b_results_{full,fast}.json`). E10c reports a
  side-by-side table (per-arm `lm_block` BPB, `cloze_open`/`cloze_mc`/`recall_near`/`recall_far`
  accuracies, val BPB, early-fact test top-1 per mode) and the primary early-fact test top-1
  difference vs E10b with an unpaired per-book cluster bootstrap CI + exact Fisher p
  (E10b per-book counts; both seeds evaluate the same frozen 600-task test suite).

### 3.6 Objective (all 4 arms; identical data/order/steps)

`loss = CE_ntp + 0.01 · CE_fact`; 8 frozen NTP windows × 256 targets = 2,048 NTP
targets/step; CE_fact = mean over the 2 frozen early-fact training tasks per step of the
4-way candidate CE at the last query token; λ_fact = 0.01; frozen `episodes.npz` NOT used.
Cond arms: writer + `mem_pos` receive CE_fact gradient only; backbone receives plain
`CE_ntp` + `0.01·CE_fact` (memory path) gradient. Identical optimizer/budget/seed for all
arms.

## 4. Taskbed, frozen assets, leakage (unchanged from E10/E10b)

Identical frozen E10 assets, sha-verified: early-fact train plan (`f4ff470b…`), val suite 300
(`c31ac803…`), test suite 600 (`4e1c6ce9…`), plan_meta; frozen 8k ruler v1
(`013f9f75d411f01f`, 696 tasks); frozen NTP windows; frozen train/val bins. No new task data
is built. The leakage audit (`plastic_8k_2l_e10c.py leakage` →
`runs/plastic_8k_2l_e10c/leakage_e10c.json`) re-runs the 16-token shingle audit on the same
68,358 training streams + 900 suite tasks and must report 0 held-out-book shingle hits, 0
truncated-tail candidate hits, 0 gap violations and 0 suite tasks with ≥50% of their A+Q
shingles in `train.bin`.

## 5. Endpoints, pre-registered statistics, floors and readings

All endpoints/statistics/floors/Holm families are **identical to the E10b protocol**:

- **Primary endpoint:** frozen early-fact test suite pooled top-1 (600 tasks: 400 synthetic +
  200 natural; 4-way candidate choice, chance 25%). In-bundle: exact two-sided McNemar +
  val-segment cluster bootstrap and task paired bootstrap 95% CIs (N_BOOT = 4000, seed 1234).
  Read-only E10 refs: per-book cluster bootstrap CI + exact Fisher at full / paired at fast.
  Holm within family.
- **Primary family (Holm m = 5; informative floor acc ≥ 30%):** F-A `e10b-cond-mem[memory]`
  vs `e10b-cond-mem-shuffled[learned]`; F-B vs E10 `e10-param-plain[truncated]`; F-C vs E10
  `e10-plain[truncated]`; F-D vs E10 `e10-plain[note]`; F-E vs own `memoff`. Cleared iff diff
  > 0, all reported 95% CIs exclude 0, Holm p < .05, candidate acc ≥ 30%. **Primary cleared**
  = F-A..F-D cleared **and** pooled test top-1 ≥ **90%** (≥540/600). Secondary (Holm m = 5
  each): synthetic-only (n=400), natural-only (n=200); val (n=300) descriptive only.
- **Language-health family — frozen 8k ruler v1 `lm_block` BPB (29 blocks × 8192 tokens; NI
  margin +0.02 BPB; Holm m = 4):** L-A `e10b-cond-mem` (plain-path eval) vs E10 `e10-plain`;
  L-B vs E10 `e10-param-plain`; L-C `e10b-dropout` (memory path) vs `e10-plain`; L-D
  `e10b-posfix` vs `e10-plain`. Non-inferior iff point diff ≤ +0.02 BPB (and at fast paired
  block-bootstrap CI upper ≤ +0.02); harm iff point diff > +0.02 (full point-only convention;
  fast also CI lower > 0). In-bundle paired `lm_block` contrasts W-A cond-mem vs dropout, W-B
  vs posfix, W-C vs cond-mem-shuffled descriptive.
- **No-harm families vs read-only `e10-plain` (Holm m = 4 per family):** `cloze_open`,
  `cloze_mc`, `recall_near` top-1. Harm iff arm acc < plain acc and Holm p < .05 (fast:
  paired exact McNemar + cluster CI; full: exact two-sided Fisher on pooled counts); gain
  reported symmetrically.
- **Forced-memory stress diagnostic (`e10b-cond-mem@forced_mem`, descriptive):** paired
  forced vs standard eval: `lm_block` BPB diff (29-book paired block bootstrap CI;
  `forced_harm` iff diff > +0.02 and CI lower > 0) and no-harm families paired exact McNemar
  + cluster CI (Holm m = 3; harm iff diff < 0, CI upper < 0, Holm p < .05).
  `forced_memory_stress_harms_language` = lm_block harm OR any no-harm family harm. Reported
  honestly (if standard conditional eval clean but forced memory harms → the interface is
  safe only when query-gated, not always-on).
- **Secondary `recall_far` (Holm m = 3, floor ≥ 5%):** R-A cond-mem vs `e10-plain`; R-B vs
  `e10-param-plain`; R-C vs E8 `e8-p0-obj001` (point only).
- **Retention guard (per arm):** `lm_block` BPB harm vs `e10-plain` and no harm in any no-harm
  family; healthy required for the replication reading.
- **`@memoff` parity (primary):** `@memoff` plug `lm_block` BPB ≤ `e10-plain` + 0.02 (for cond
  arms the plain forward; asserted identical to the standard eval).
- **Removes-harm flags** for dropout/posfix/cond-mem-shuffled: same definition as E10b
  (LM NI + no family harm + `@memoff` usable plain path).
- **Diagnostics:** attention mass on memory tokens, memory norms/cosine/task-diff, dropout
  null fraction, writer/read separation, params/FLOPs/VRAM/step-time.
- **MDE:** at E10 plain truncated accuracy p0 on n=600: `2.8·sqrt(2p0(1−p0)/n)` pp; exact
  McNemar bar after Holm m=5; informative floor 180/600; primary reading floor 540/600.

**Pre-registered E10c readings (full budget; fast applies the same rule mechanically and is
NON-EVIDENTIAL):**
- `SELECTIVE_MEMTOKEN_LANGUAGE_CANDIDATE_REPLICATED` — primary cleared (F-A..F-D cleared and
  pooled test top-1 ≥ 90%) **and** L-A **and** L-B non-inferior **and** no
  `cloze_open`/`cloze_mc`/`recall_near` harm for the primary **and** retention guard healthy
  **and** `@memoff` parity (≤ plain + 0.02) **and** audit ok. This is the only outcome that
  replicates the E10b candidate (no 6L port, no further claim beyond "replicated at an
  independent seed on this 2L/8k taskbed").
- `SELECTIVE_MEMTOKEN_REPLICATION_FAILED_FACT` — primary early-fact fails (not all of F-A..F-D
  cleared or pooled test top-1 < 90%), **or** attention mass on memory tokens for the fact
  queries < 0.02, or memory norm < 0.01 (interface unused/collapsed).
- `SELECTIVE_MEMTOKEN_REPLICATION_FAILED_LANGUAGE_HARM` — primary passes early-fact but
  standard language harm persists (L-A or L-B harm, or any no-harm family harm for the
  primary, or retention guard unhealthy, or `@memoff` parity fails).
- `SELECTIVE_MEMTOKEN_REPLICATION_FAILED_UNCLEARED` — early-fact passes and no harm, but a
  required NI condition (L-A or L-B) is not established.
- suffix `_AUDIT_NOT_OK` if the audit did not pass.
- fast-only verdicts: `FAST_GATE_PASSED_RUN_FULL_ON_RENTAL` / gate failed
  (`TASK_NOT_LEARNED_AT_FAST_OR_GATE_FAILED`).
- **No rescue / no arm tweaks / no post-hoc changes**: if the seed-20261225 result fails, the
  honest failure reading is recorded as-is.
- The descriptive E10b side-by-side block never changes the reading.

## 6. Budgets, isolation, chunking, heat (identical to E10b)

- **fast** (pre-registered local gate): 300 steps × 4,096 = 1,228,800 tokens/arm, warmup 30,
  log_every 25, ckpt at end; label `FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE`; 4 arms trained,
  val'd, ruler-eval'd (standard + plugs) and early-fact-eval'd locally on the RTX 3050 in
  slices ≤ 150 s with `--resume` and ≥ 25 s cooling (`local_plastic_8k_2l_e10c_run.sh`).
- **full** (pre-registered independent-seed replication; **NOT run locally**): 34,179 steps ×
  4,096 = **139,997,184 tokens/arm** (first 34,179 steps of the frozen NTP window plan + first
  34,179 steps of the frozen early-fact train plan), warmup 500, val every 2,000 steps,
  resumable 250-step checkpoints; label `INDEPENDENT-SEED REPLICATION ... seed 20261225`.
  Full training refuses to start unless `runs/plastic_8k_2l_e10c/full_snapshot/snapshot_manifest.json`
  exists (written by `snapshot-full` before any full training; module/protocol/config/plan
  sha256 + parent/frozen checks + seed constants) and matches the current module sha. Full
  runs ONLY on a rented cheaper GPU (8 GB VRAM ample) operated by the user via
  `rental_e10c_run.sh` + `dist/e10c_rental_bundle.tgz`; the worker never rents.

**Fast gate (pre-registered; E8/E10/E10b gate convention, 4 criteria):** (i) all 4 arms
complete 300 steps with finite loss and tail train `ce_ntp` < step-1 `ce_ntp`; (ii) mechanism
engaged: primary tail (last 25% of logged steps) `mem_norm` > 0.01, `mem_task_diff` > 0.01,
mean over blocks of `attn_mass_mem_last_L*` > 0.02; shuffled tail `mem_norm` > 0.01; posfix
tail `mem_ntp_norm` > 0.01; (iii) objective language sanity: primary standard (plain-path)
`lm_block` BPB ≤ E8 fast plain ref 2.27627 + 0.03 **and** ≤ E10 fast `e10-plain` 2.27801 +
0.03; (iv) audit `all_ok`; and λ_fact = 0.01 recorded in all arms' train/eval JSONs. Early-fact
learning is NOT expected at 300 steps; its suites are descriptive at fast.

## 7. Audit (`plastic_8k_2l_e10c.py audit`)

Asserts the E10b audit set (constants λ_fact 0.01, K 8, rank 64, max_pos 64, bank 227,840,
mem_pos 3,072, added 230,912, total 7,017,728, dropout p 0.5 + RNG scheme, gap 256, mem_ctx
768, budgets 300/34,179, tokens 1,228,800/139,997,184, floors/margins/Holm, 4 arms; frozen
asset hashes (7) and dev-ruler sha `013f9f75…`; parent hashes incl. E10/E8/E8b/memory tools;
frozen plan/suite sha + counts 600/300 + 0 gap/tail/gold violations + sampled plan integrity;
leakage clean 68,358 train streams + 900 suite streams; analytic == built params ×4; init
equality across arms and == `m2.build_model('2l-p0')`; plain forward parity; position-fix
invariants; conditional routing `CE_ntp` == E10 plain step `CE_ntp` bitwise + gap-free
gradients; dropout determinism/rate/all-keep/some-drop; objective linearity; 2-step
trajectories; scorer parity/mode mapping; E10 ref per-book integrity) **plus**:

- constants `SEED == 20261225`, `DATA_SEED == 20261224`, `BASE_SEED == 20261224`;
- `check_parents`: all 14 E10b core parent files + 36 optional E10b fast artifacts (when
  present) sha256-pinned; each E10b fast `ckpt.pt` bytes == `ckpt_sha256` in pinned
  `train.json` (seed 20261224); E10b module default seed still 20261224;
- `seed_verification`: E10b init digest at 20261224 == pinned `3cda1169…`; E10c code at
  20261224 == E10b init bitwise; E10c at 20261225 == pinned `8a46c643…` and differs from E10b
  (max abs weight diff > 1e-4; state_dict keys identical); m2 plain digests pinned;
- own-file sha256 list (E10c module, config, tests, protocol, runners, bundle builder).

## 8. Deliverables, commands, rental policy, no-harm boundaries

`plastic_8k_2l_e10c.py` (`layout`, `sanity`, `leakage`, `audit`, `snapshot-full`, `smoke`,
`train`, `val`, `eval`, `eval-fact`, `summarize`, `dump-config`),
`configs/plastic_8k_2l_e10c.json`, `tests/test_plastic_8k_2l_e10c.py`,
`local_plastic_8k_2l_e10c_run.sh`, `rental_e10c_run.sh`, `build_e10c_rental_bundle.sh`,
`dist/e10c_rental_bundle.tgz` + `.sha256` (if the fast gate passes), this protocol, results
`plastic_8k_2l_e10c_results_fast.{json,md}` (and `..._full.{json,md}` only after the
operator's rental run), artifacts under `runs/plastic_8k_2l_e10c/` (leakage, sanity, audit,
smoke, fast/), README / readme_copy / PROJECT_INDEX sync, local commit of only E10c files. No
push, no rent by the worker, no local full run, no subagents, no website/docs edits, **no 6L/8k
port work**; E10b/E10/E8/E8b parents, parent checkpoints/results and frozen suites/checkpoints
untouched; E9 stays parked.

## 9. Post-run notes (added AFTER runs; NOT part of the pre-registration)

### 9.1 Fast run (300 steps, 1,228,800 tokens/arm; local RTX 3050; FAST_SMOKE_ONLY)

- All 4 arms completed 300 steps at seed 20261225, finite, `ce_ntp` 9.061/9.061/9.060/9.060 →
  5.823/5.823/5.811/5.807; train 19.6 s (cond-mem) / 20.5 s (cond-shuffled) / 22.2 s
  (dropout) / 23.5 s (posfix); peak VRAM 390.4 / 390.4 / 447.4 / 447.4 MiB (8 GB GPU ample).
  Dropout logged null fraction mean 0.538 over the 13 logged steps (rule p=0.5, deterministic
  `default_rng([20261225, step])`); audit mean over steps 0..299 within |mean−0.5| ≤ 0.07.
- Audit `all_ok`: frozen 7/7; parent hashes 43/43 (E10b 14 core + E10/E8/E8b/memory tools)
  and 36/36 locally-present E10b fast artifacts; all 4 E10b fast checkpoints match
  `ckpt_sha256` in pinned E10b `train.json` (seed 20261224) → E10b artifacts bitwise
  untouched; seed verification: E10b init digest at 20261224 `3cda1169…` == pinned; E10c code
  at 20261224 == `3cda1169…` bitwise; E10c at 20261225 `8a46c643…` == pinned, max abs weight
  diff vs E10b 0.1513, state_dict keys identical; m2 plain pins ok; plan/suite sha; leakage
  0/68,358 held-out-shingle hits, 0 tail-candidate, 0 gap; suites 900/900 held-out text by
  design, 2 boilerplate shingles touching 1/900 task (max 6.7%), dev-ruler overlap 38;
  analytic == built params 7,017,728 × 4; init equality across arms == `m2.build_model
  ('2l-p0', seed=20261225)` bitwise; position-fix invariants (blocks[0] input query slice ==
  plain embeddings 0.0, memory slice == mem+mem_pos 0.0; `pos_emb` 0..7 perturbation memory
  unchanged; `mem_pos` perturbation query slice and plain forward 0.0); T=256 forward length
  264; manual attention replica 2.1e-7; zero-qkv memory effect 2.4e-7; cond `CE_ntp` ==
  `e10.e10_step_loss(kind='plain')` `CE_ntp` at abs diff **0.0** (bitwise); cond CE_ntp-only
  step bank/`mem_pos` grads 0.0, all 20 plain-backbone tensors nonzero; CE_fact-only step all
  7 writer tensors + `mem_pos` + backbone nonzero, early-segment-only `tok_emb` rows 0.0;
  dropout mask deterministic, mean null fraction 0.4958 over steps 0..299, all-keep step ==
  posfix step bitwise, some-drop differs; objective linear in λ_fact; 2-step trajectories
  finite and arms diverge; scorer parity 0.0, first chunk plain 0.0, later-chunk memory effect
  0.0096, shuffled-with-same-source 0.0; E10 ref per-book sums match E10 full results.
  **41 CPU tests pass**.
- Frozen ruler (standard modes; cond arms plain path): `lm_block` BPB cond-mem **2.27681** /
  cond-shuffled 2.27664 / dropout 2.27307 / posfix 2.27212 vs read-only E10 fast `e10-plain`
  2.27801 and `e10-param-plain` 2.27735 → L-A −0.00120 (paired 29-book CI [−0.002251,
  −7e-06]), L-B −0.00055 (CI [−0.001948, 0.000807]), L-C −0.00493, L-D −0.00589 → all NI at
  +0.02 cleared, harm False; paired in-bundle: cond-mem vs dropout +0.00373 [0.003316,
  0.004162], vs posfix +0.00469 [0.004123, 0.005229], vs cond-shuffled +0.00017 [0.000133,
  0.0002]; no `cloze_open`/`cloze_mc`/`recall_near` harm (cloze_mc +1.15/+1.72/+1.15/+1.15 pp,
  recall_near +1.15 pp all; ns); `recall_far` 8/232 in all four arms (tie); retention guard
  healthy for all arms.
- Early-fact test suite (600 tasks): cond-mem 32.33% / [memoff] 31.83% / [shuffled_eval] 32.17%;
  cond-shuffled 32.17% / [memoff] 32.0%; dropout 32.33% / [memoff] 32.83% / [shuffled_eval]
  32.0%; posfix 33.67% / [memoff] 33.17% / [shuffled_eval] 32.83% — all at the natural-split
  prior (≈53% natural / 25% synthetic), i.e. **no early-fact learning at 300 steps** (expected;
  the full budget is the object of study); F-A..F-E not cleared; mechanical non-evidential
  fast reading `SELECTIVE_MEMTOKEN_REPLICATION_FAILED_FACT` (`reading_scope` in JSON).
- Mechanism engaged: primary tail-25% `mem_norm` 0.157, `mem_task_diff` 0.053, mean attn mass
  on memory (fact queries) L0 0.351 / L1 0.417 (mean blocks 0.384); shuffled tail `mem_norm`
  0.159; posfix tail `mem_ntp_norm` 0.0934; dropout ruler attn mass 0.0257, posfix 0.0287
  (≈ uniform 8/264 = 0.0303). `@forced_mem` (descriptive): `lm_block` 2.28043 vs standard
  2.27681 (+0.00362 BPB, CI [0.002775, 0.004615]), forced attn mass 0.0258, forced_harm False
  at fast; `@memoff`: cond-mem identical to standard (diff exactly 0.0), cond-shuffled
  identical, dropout 2.27974, posfix 2.27988.
- Replication consistency vs read-only E10b fast (descriptive, NOT a verdict input): primary
  early-fact test 32.33% (194/600) vs E10b fast 32.33% (194/600) (diff +0.00 pp, cluster CI
  [−1.887, 1.815], Fisher p 1.0); cond-mem `lm_block` 2.27681 vs E10b fast 2.27814 (−0.00133);
  val BPB 2.25461 vs 2.25644; all four arms within 0.001–0.003 BPB of their E10b-fast
  counterparts.
- **Fast gate: (i) 4/4 complete/finite/ce_ntp↓ True; (ii) mechanism engaged True; (iii) primary
  plain-path BPB 2.27681 ≤ E8 fast plain ref 2.27627+0.03 and ≤ E10 fast plain 2.27801+0.03
  True; (iv) audit ok True; λ_fact 0.01 in all JSONs → `FAST_GATE_PASSED_RUN_FULL_ON_RENTAL`.**
  (Draft train-batch `ce_fact` learnability criterion met=False for all 4 arms — informational
  only.)
- Full 140M arms NOT run locally; rental bundle `dist/e10c_rental_bundle.tgz` (sha256 in
  `dist/e10c_rental_bundle.sha256`; built from this tree) validated in an unpacked copy with
  frozen assets staged from `dist/plastic_8k_2l.tgz` (`--strip-components=1`): sanity all_ok,
  audit all_ok, 41 tests OK, `snapshot-full`, smoke 46–127k tok/s, peak VRAM 390–408 MiB,
  est. full 0.31–0.83 h/arm on the laptop 3050 → 8 GB GPU ample. Operator runs
  `bash rental_e10c_run.sh --device cuda` on a rented GPU.

