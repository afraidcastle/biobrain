# E10 — attention-read memory-token bank on 2L/8k language (writer → K memory tokens prepended for self-attention; no additive readout) — pre-registered protocol (card `t_5651a6d6`)

Parents (READ-ONLY, never modified): `plastic_8k.py` (frozen 8k dev ruler v1 + stream helpers),
`plastic_8k_2l.py` (2L/8k language harness; arm/model skeleton, budgets, val grid),
`memory_tokens.py` + `working_memory_memory_token_bank.py` (the true memory-token bank, its
task construction and the frozen 16k results this card ports), `plastic_8k_2l_e8.py` /
`plastic_8k_2l_e8b.py` (+ their protocol/results: E8 full negative `da8e3cb`, E8b autopsy
`21d9a4a` `INTEGRATION_HARM_NO_CHEAP_FIX`), `stats_conventions.py`, `general_semantics.py`,
`train_cortex.py`. This addendum describes **only E10**, an isolated add-on with artifacts under
`runs/plastic_8k_2l_e10/`.

Status: every constant, mapping, arm, budget, endpoint, floor, margin, Holm family, gate and
verdict rule below is fixed in `plastic_8k_2l_e10.py` + `configs/plastic_8k_2l_e10.json`
**before any fast or full training or evaluation**. Fast work is local only (CPU tests +
300-step fast gate, slices ≤ 150 s, no local full run); no rental spend by the worker, no
push, no subagents, no docs/website edits outside README/readme_copy/PROJECT_INDEX sync; no
6L/8k port work. Frozen suites/checkpoints and the E8/E8b/E3c parents are untouched (parent and
frozen hashes verified in audit).

## 1. Role and scope (interface test, not scaling evidence)

E8 (commit `da8e3cb`) tested the E3c capture-gated engram bank on 2L/8k language under the
repaired objective λ_ep = 0.01: full 140M arms gave `CAPTURE_HARM_LANGUAGE` (capture lm_block
BPB +0.053 vs plain, recall_far 17/232 vs plain 19/232, capture-off 15/232). E8b (commit
`21d9a4a`) decomposed the full artifacts: the +0.053 BPB harm is **100 % an inference-time
additive residual readout perturbation** (gateoff/stateoff restore plain-level BPB 1.56928 vs
1.56955; readout directions ~orthogonal to the hidden state; gate ~constant 0.507; readout-off
raises recall_far), and closed the E3c-language branch (`INTEGRATION_HARM_NO_CHEAP_FIX`).
The strongest language-adjacent memory result on this project is the **true K=8 memory-token
bank** (`memory_tokens.py`, frozen 16k cortex): a learned writer encodes an early fact segment
into K=8 memory vectors that are prepended to the query context so the LM's **own
self-attention** reads them (no vocab readout head, no additive residual path); with a frozen
16k cortex it reached synthetic carry .9226 vs .2202 and natural early-fact .8000 vs truncated
.4667 / note .4000. **E10 tests a better memory interface for 2L/8k language: attention-read
memory tokens instead of E8's additive engram-bank readout.** It is an interface test, NOT
scaling evidence; absolute numbers are not comparable with 6L runs.

## 2. Interface (PRIMARY `e10-memtoken`; no additive readout)

All 4 arms use the unmodified plain 2L/8k skeleton (`d_model` 384, 2 blocks, 6 heads, `d_ff`
1536 — or 1684 for the param-matched plain control — ctx 256, vocab 8192, learned absolute
positions, tied embeddings, seed 20261224, from scratch, trained **jointly** with the writer
for the mem arms).

- **Writer** = the frozen `memory_tokens.MemoryTokenBank(d_model=384, n_tokens=8, rank=64,
  max_pos=64)` (+227,840 params: pool_query 384, pool_pos 64, down 384×64+64, up 64→8×384,
  token_gain/token_bias 2×8×384). `mem = bank.write(tok_emb(A).detach(), mask)` → [B,8,384]
  from the **detached** token embeddings of the early segment A (no gradient into `tok_emb`
  through the write path; the original bank's detach rule).
- **Reader** = the LM's own causal self-attention. Memory tokens are prepended as input
  embeddings: `x = [m_0..m_{K−1}, tok_emb(Q)]`; position embeddings: **memory tokens use
  `pos_emb` rows 0..K−1, query tokens use their exact plain positions 0..T−1** (no position
  shift, no query token dropped; forward length K+T ≤ 264); every query token attends causally
  to all K memory tokens and to earlier/matching query tokens; `logits = head(ln_f(blocks(x)))`.
  **No additive residual output path, no learned readout head, no logits bias** — memory tokens
  enter only as input embeddings in the attention context (audited: zeroing the blocks' qkv
  weights makes memory tokens have zero effect on query logits, bitwise ≤ 1e-6).
- **Pre-registered deviation from `memory_tokens.forward_query_with_memory`**: the frozen 16k
  helper left-truncates the query chunk to `ctx−K` and shifts query positions by +K (RoPE).
  The 2L/8k model has ctx 256 with learned absolute positions and the frozen ruler scores
  every chunk token, so the query chunk keeps all tokens and its plain positions; only the K
  memory tokens are added at slots 0..K−1. This is the only difference from the original
  read mapping and it is fixed across all arms, steps, and evaluations.
- **Write/read mapping to the language protocol** (identical training-time interface):
  - *NTP windows*: for mem arms each of the 8 frozen 256-token windows is preceded by K=8
    memory tokens written from the **up-to-768 tokens immediately preceding that window in the
    same train book** (`train.bin[max(book_tok_start, off−768):off]`); CE_ntp targets are
    unchanged (2,048 targets/step). A window whose prefix is empty (offsets at book start;
    ~0 % of the frozen plan) gets a null memory (bank mask all-False). This applies the
    early-segment→memory→query mapping to ordinary stream text so the interface is also
    trained on real language (the lm_block language-health check is then in-distribution).
    Plain arms run the same windows as plain forwards (A truncated).
  - *Early-fact tasks*: A = early fact sentence ids (synthetic) or a real sentence ids
    (natural); Q = query template ids; memory written from A is prepended to Q; the 4
    single-token place candidates are read from the logits at the last query token; CE_fact =
    4-way candidate CE (the original `memory_tokens.py` training objective).
- **Inference interface on the frozen 8k ruler** (same rule for every chunk of every task,
  identical end-aligned ≤256-token chunking to `p8.StreamScorer` / `p8.eval_family lm_block`):
  chunk `[a, a+256)` with `a > 0` is preceded by K memory tokens written from
  `ids[max(0, a−768):a]` of the same task sequence; chunk `a == 0` is a plain forward (no
  memory). `val_nll` stays trunk-only (fresh single-chunk plain forward on the fixed
  960-window grid, E8 convention) plus an extra with-memory val diagnostic.
- **Shuffled control (`e10-memtoken-shuffled`)**: identical bank/params/compute; memory for
  NTP window j is written from window (j+1) mod 8's preceding 768 tokens, for early-fact task
  i from the other task's A (batch roll by 1), and at evaluation from the next sequence of the
  same family (cyclic: lm_block block (i+1) mod 29; fact suites next task; plug
  `shuffled_mem` on the primary arm does the same). Labels are always the task's own.
- **Param-matched plain control (`e10-param-plain`)**: plain 2L/8k with `d_ff` 1684
  (+227,328 params = 0.99775× the bank's +227,840; −512 params vs the bank = 99.993 %), same
  objective/data/seed/budget. `e10-plain` is the plain 2L/8k baseline (d_ff 1536).
- **Exact accounting**: bank +227,840 params (total 7,014,656 memtoken/shuffled; 7,014,144
  param-plain; 6,786,816 plain). FLOPs/token (analytic, T=256): plain 13,764,096; param plain
  14,218,752; mem arms 13,765,385 = base + 1,288.6 FLOPs per **nominal** token
  (0.0094 %; ≈3.7 % of the actual model-forward positions: writer 976,896 FLOPs/step + 80
  memory positions/step × 53,766 FLOPs). For comparison the E8 additive engram readout added
  280,106 params and 853,151 FLOPs/token (+6.20 %). Memory state per example: K×d = 3,072
  floats; writer's per-step input = up to 768×384 detached embeddings.

## 3. Objective (all 4 arms; identical data / order / seed / steps)

`loss = CE_ntp + 0.01 · CE_fact`:

- **CE_ntp**: the same 8 frozen NTP windows × 256 targets = 2,048 NTP targets/step
  (`runs/gs8k_dev/windows.json`, `corpus_v2/v2_8k/train.bin`) as the parent/E8 plan; for mem
  arms the windows are memory-conditioned as in §2.
- **CE_fact**: mean over the 2 frozen early-fact training tasks of the step (slot 0 synthetic
  carry + slot 1 natural early-fact, built from the frozen train stream only) of the 4-way
  candidate cross-entropy at the last query token. 2 gold answer tokens/step.
- **λ_fact = 0.01** (the repaired-objective weight convention): AdamW is scale-invariant for
  the writer's own parameters (they receive CE_fact gradient only), so λ_fact controls only
  the backbone's memory-attention gradient; measured at init on the real 2L/8k model,
  ‖∇_backbone CE_fact‖ / ‖∇_backbone CE_ntp‖ ≈ 12.4, so λ_fact = 0.01 contributes ≈ 12 % of
  the backbone gradient norm. **The frozen masked-recall episodes (`episodes.npz`) are NOT
  used in E10** (pre-registered option "pre-registered early-fact objective identical across
  arms"); they remain untouched for E8/E8b read-only refs.
- AdamW lr 5e-4 / wd 0.1 / betas (0.9, 0.95) / grad clip 1.0, bf16 autocast on CUDA, cosine
  decay to 5e-5 with linear warmup; seed 20261224; from scratch.

## 4. Early-fact taskbed (frozen; port of `working_memory_memory_token_bank.py`)

- **Pools**: PLACE_POOL (22 words — all verified single-token in `bpe_8k`, candidate tokens),
  NAMES (TRAIN_NAMES = first 10, TEST_NAMES = last 6), OBJECTS (TRAIN_OBJECTS = first 9,
  TEST_OBJECTS = last 5), templates: `possessive` ("{name}'s {obj} is kept in the {gold}." /
  "{name}'s {obj} is kept in the") for training; `for` ("For {name}, the {obj} is kept in the
  {gold}." / "For {name}, the {obj} is kept in the") for val/test (held-out template); natural
  query "The place mentioned in the earlier passage was".
- **Layout**: early segment A (fact sentence or real sentence ids, 4..60 tokens) + filler gap
  B = **256 tokens** from the frozen stream (candidate-free: none of the 4 candidate place
  tokens occurs in B, nor in the last-256 window A+B+Q) + query Q. Because |B|+|Q| ≥ 264 > 256,
  the truncated last-256 window contains only B's tail and Q — the early segment A is always
  ≥ 256 tokens before the query and never visible to the truncated baseline.
- **Splits** (deterministic, seed 20261226; compact frozen plan + suite JSONL; sha256 in
  `plan_meta.json`, audited):
  - *train plan* (`runs/plastic_8k_2l_e10/earlyfact_plan_train.npz`, 34,179 steps × 2 tasks):
    slot 0 synthetic carry (TRAIN_NAMES/TRAIN_OBJECTS, possessive template, filler from
    `train.bin` inside a book via `train_boundaries.json`); slot 1 natural early-fact (real
    sentence — 40..240 chars, ≤ 32 words, starts uppercase, ends with sentence punctuation,
    exactly one place-pool word appearing as a standalone word whose candidate token id is in
    the re-encoded sentence ids — from a decoded 64-token window of `train.bin`, filler from
    `train.bin`). Gold/distractors are drawn from the places absent from the filler window so
    the truncated window stays candidate-free. sha256 `f4ff470b86d333f042b7e70bcfcdc4a3f13af269ba6333ace4cb3f8b041e73ba`.
  - *val suite* (`earlyfact_suite_val.jsonl`, 300 tasks: 200 synthetic with
    TRAIN_NAMES/TRAIN_OBJECTS, 100 natural; filler + natural sentences from `val.bin`;
    diagnostic only, not a verdict input). sha256 `c31ac803476eec63e5d1d80216f984fb6da3a038e7c642d369c5c899d11417da`.
  - *test suite* (`earlyfact_suite_test.jsonl`, **600 tasks** = 400 synthetic with held-out
    TEST_NAMES/TEST_OBJECTS + held-out `for` template + `val.bin` filler, and 200 natural
    early-fact from `val.bin`; the primary endpoint). sha256 `4e1c6ce9c94f667cfe5b807dae68c77303384b933946c87f548e1fde3006c90d`.
  - Clusters for the clustered bootstrap: `filler_off // 8192` in `val.bin` (245 test / 195
    val clusters).
- **Ports / no-leakage boundary**: no frozen v1/v2 book/task/template and no dev-ruler task is
  used as task data; natural sentences come only from the frozen `train.bin` (train plan) and
  the frozen `val.bin` (val/test suites, held out from training). Leakage audit: (i) 16-token
  shingle audit of all 68,358 training task streams (A+B+Q) against the 29 held-out 8k books
  = **0 hits** (the plan builder rejects any stream containing a held-out shingle, the same
  rejection rule as the frozen parent windows/episodes plan), 0 truncated-tail candidate hits,
  0 gap violations; the frozen NTP windows are the hash-verified parent plan (0 hits in the
  parent/E8 audit); (ii) eval-suite provenance: the val/test suites are drawn from the frozen
  corpus_v2 validation split `val.bin` (held-out books, never trained on), so their streams DO
  share shingles with the held-out books by design (they are held-out evaluation text);
  audited instead is that no suite task leaks into training — every suite task's A+Q
  16-shingles are checked against the whole frozen `train.bin` (superset of the frozen NTP
  windows) and against the frozen dev-ruler task sequences; audited criterion: no suite task
  has ≥ 50 % of its A+Q shingles in `train.bin` (measured 2 shingle values / 1 of 900 tasks,
  ~0.1 %, common-English boilerplate; dev-ruler overlap 38 boilerplate shingles). Also
  recorded for transparency: `val.bin` is the corpus_v2 validation split drawn from the same
  29 held-out book set as the dev ruler; the model never trains on it.

## 5. Arms (4 new; identical data/order/seed/steps/objective)

| arm | role | kind | interface | params | added vs plain | FLOPs/token (analytic) |
|---|---|---|---|---|---|---|
| `e10-memtoken` | **PRIMARY** | memtoken | K=8 attention-read memory tokens from A, prepended to Q | 7,014,656 | +227,840 | 13,765,385 |
| `e10-memtoken-shuffled` | CONTROL (memory-content) | memtoken | identical bank/params/compute; memory written from a different example | 7,014,656 | +227,840 | 13,765,385 |
| `e10-param-plain` | CONTROL (param-matched plain) | plain | d_ff 1684 plain 2L/8k | 7,014,144 | +227,328 | 14,218,752 |
| `e10-plain` | PLAIN baseline | plain | plain 2L/8k d_ff 1536 | 6,786,816 | 0 | 13,764,096 |

Eval plugs (same trained checkpoint): `e10-memtoken` {`memoff` memory tokens omitted,
`shuffled_mem` memory written from the next sequence}; `e10-memtoken-shuffled` {`memoff`};
`e10-param-plain` {}; `e10-plain` {}. Early-fact suite modes: `e10-memtoken` {`memory`,
`memoff`, `shuffled_eval`}; `e10-memtoken-shuffled` {`learned` (= next task's A), `memoff`};
`e10-param-plain` / `e10-plain` {`truncated` (last 256 of A+B+Q), `note` (external note prompt
"Earlier passage: <A text>\n<Q text>")}.

## 6. Budgets, isolation, chunking, heat

- **fast** (pre-registered local gate): 300 steps × 4,096 = 1,228,800 tokens/arm, warmup 30,
  log_every 25, ckpt at end; label `FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE`; 4 arms trained,
  val'd, ruler-eval'd and early-fact-eval'd locally; local RTX 3050, slices ≤ 150 s with
  `--resume` and ≥ 25 s cooling (`local_plastic_8k_2l_e10_run.sh`).
- **full** (pre-registered single-seed pilot; **NOT run locally**): 34,179 steps × 4,096 =
  **139,997,184 tokens/arm** (the first 34,179 steps of the frozen NTP window plan + the first
  34,179 steps of the frozen early-fact train plan), warmup 500, val every 2,000 steps,
  **resumable 250-step checkpoints**; label `SINGLE-SEED PILOT ... PILOT_POSITIVE_PENDING_
  REPLICATION` (replicate at seed 20261225). Full training refuses to start unless the
  isolated snapshot (`runs/plastic_8k_2l_e10/full_snapshot/snapshot_manifest.json`, written by
  `snapshot-full` before any full training, with module/protocol/config/plan sha256 + parent/
  frozen checks + budgets) exists and matches the current module sha. Full runs **only** on a
  rented cheaper GPU (8 GB VRAM ample; measured fast-gate peak VRAM < 1.5 GB) operated by the
  user via `rental_e10_run.sh` + `dist/e10_rental_bundle.tgz`; the worker never rents.

## 7. Endpoints, pre-registered statistics, floors and readings

**Primary endpoint — frozen early-fact test suite pooled top-1 (600 tasks: 400 synthetic +
200 natural; 4-way candidate choice, chance 25 %).** Exact two-sided McNemar on paired
discordant tasks; val-segment cluster bootstrap pooled 95 % CI (`book`/`cluster` field =
`filler_off // 8192`); task paired bootstrap 95 % CI (N_BOOT = 4000, seed 1234); Holm within
the family; candidate-softmax gold NLL reported alongside.

**Primary family (Holm m = 5; informative floor acc ≥ 30 %):**
- **F-A** `e10-memtoken[memory]` vs `e10-memtoken-shuffled[learned]` (memory-content control);
- **F-B** `e10-memtoken[memory]` vs `e10-param-plain[truncated]` (parameter/optimization control);
- **F-C** `e10-memtoken[memory]` vs `e10-plain[truncated]` (truncated LM baseline);
- **F-D** `e10-memtoken[memory]` vs `e10-plain[note]` (external-note prompt baseline);
- **F-E** `e10-memtoken[memory]` vs `e10-memtoken[memoff]` (own same-backbone memory-off plug).

Cleared ("informative gain") iff diff > 0, **both** 95 % CIs exclude 0, exact two-sided
McNemar Holm-adjusted p < .05, **and** the candidate arm's pooled top-1 ≥ 30 % (above the
25 % 4-way chance; floor = 180/600). **Primary cleared** = F-A **and** F-B **and** F-C **and**
F-D cleared (F-E is the same-backbone plug). Secondary (descriptive, Holm m = 5 within each
split): the same comparisons on synthetic-only (n = 400) and natural-only (n = 200); the val
suite (n = 300) is a diagnostic only.

**Language-health family — frozen 8k ruler v1 `lm_block` BPB (29 blocks × 8192 tokens; sha
`013f9f75d411f01f`; non-inferiority margin +0.02 BPB; Holm m = 4):**
- **L-A** `e10-memtoken` vs `e10-plain` (same objective/data; primary language contrast);
- **L-B** `e10-memtoken` vs read-only E8 plain ref `e8-p0-obj001` (1.56955 full; paired block
  rows when the E8 eval JSON is present — fast — else the point diff);
- **L-C** `e10-memtoken` vs `e10-param-plain`; **L-D** `e10-memtoken-shuffled` vs `e10-plain`.
Cleared non-inferior iff point diff ≤ +0.02 BPB **and** paired 29-book block-bootstrap 95 % CI
upper bound ≤ +0.02 BPB; harm iff point diff > +0.02 BPB and CI lower bound > 0 (point-only
when no paired rows).

**No-harm families vs `e10-plain` (Holm m = 2 per family: memtoken, shuffled):** `cloze_open`,
`cloze_mc`, `recall_near` top-1 — harm = cluster CI upper bound < 0 and Holm McNemar p < .05;
gain reported symmetrically.

**Secondary — `recall_far` span-exact top-1 on the frozen ruler (Holm m = 3, floor ≥ 5 %):**
R-A `e10-memtoken` vs `e10-plain`; R-B vs `e10-param-plain`; R-C vs `e8-p0-obj001` read-only.

**Retention guard (per arm):** no `lm_block` BPB harm vs `e10-plain` (block CI lower > 0 with
diff > 0) and no harm in any no-harm family; healthy required for the top reading.

**Interface diagnostics (descriptive):** mean attention probability mass from the scoring
(last real query) token onto the K memory-token key positions (summed over K, averaged over
heads, per block) on the early-fact test suite and on the ruler chunks; memory-token L2 norms,
pairwise cosine, consecutive-task memory distance (content dependence), write/read separation
(writer input detached; the write path carries no gradient to token embeddings; no additive
readout path), attention mass per ruler
family, params/FLOPs/VRAM/step-time.

**MDE:** at the observed plain truncated accuracy p0 on n = 600, `2.8·sqrt(2p0(1−p0)/n)` pp
and the exact McNemar bar after Holm m = 5; informative floor 180/600 (30 %).

**Pre-registered readings (full budget; fast reports the same statistics descriptively):**
- `MEMTOKEN_LANGUAGE_CANDIDATE` — primary cleared (F-A..F-D) **and** L-A and L-B non-inferior
  **and** no cloze_open/cloze_mc/recall_near harm **and** retention guard healthy **and**
  audit ok → candidate for a controlled 16k/6L port decision later (do NOT start 6L here).
  Any positive is single-seed `PILOT_POSITIVE_PENDING_REPLICATION`.
- `ATTENTION_INTERFACE_STILL_HARMS_LANGUAGE` — language harm (L-A harm, L-B harm, or any
  no-harm family harm) regardless of the early-fact result.
- `MEMTOKEN_ATTENTION_UNUSED_NEGATIVE` — primary not cleared **and** (mean attention mass on
  memory tokens < 0.02 [< ~1/5 of the 0.106 uniform-causal baseline] **or** the shuffled
  control matches: F-A not cleared).
- `MEMTOKEN_PARTIAL_UNCLEARED` — otherwise (e.g. gain on some controls only, or
  attention used but no cleared gain).
- `LANGUAGE_BASELINE_DID_NOT_RECOVER` — `e10-plain` `lm_block` BPB ≥ **1.76955** (E8 plain
  1.56955 + 0.20) → harness/objective did not recover a usable language baseline; honest stop.
- suffix `_AUDIT_NOT_OK` if the audit did not pass.
- fast-only verdicts: `FAST_GATE_PASSED_RUN_FULL_ON_RENTAL` / gate failed.

**Fast gate (pre-registered; criterion (iii) refined by the fast-budget amendment recorded in
§10 — the E8 gate convention):** (i) all 4 arms complete 300 steps with finite loss and tail
train `ce_ntp` < step-1 `ce_ntp`; (ii) mechanism engaged: primary tail (last 25 % of logged
steps) `mem_norm` > 0.01, `mem_task_diff` > 0.01, `mem_ntp_norm` > 0.01, mean over blocks of
`attn_mass_mem_last_L*` > 0.02, shuffled tail `mem_norm` > 0.01; (iii) objective language
sanity: `e10-plain` `lm_block` BPB ≤ E8 fast plain ref 2.27627 + 0.03 (same rule as E8's gate
criterion iii); (iv) audit `all_ok`; and λ_fact = 0.01 recorded in all arms' train/eval JSONs.
The *draft* learnability check ("primary mean tail-25 % train `ce_fact` < first-logged
`ce_fact`") is retained only as an **informational diagnostic**: per-step `ce_fact` is a
2-task batch statistic whose task-mix variance (series correlated ≥ 0.96 across arms at the
same steps) swamps any 300-step trend — see §10. If the gate passes, the full-budget rental
bundle is ready for the operator; else `TASK_NOT_LEARNED_AT_FAST_OR_GATE_FAILED`. Early-fact
learning is NOT expected at the 300-step smoke budget (it is the full-budget object of study);
at fast the early-fact suites are reported descriptively.

## 8. Audit (`plastic_8k_2l_e10.py audit`)

Asserts: constants (λ_fact 0.01, K 8, rank 64, max_pos 64, bank 227,840 params, gap 256,
mem_ctx 768, budgets 300/34,179, tokens 1,228,800/139,997,184, seed, floors/margins/Holm);
frozen asset hashes (7) and dev-ruler sha `013f9f75...`; parent hashes (incl. E8/E8b/memory
tool files); frozen plan/suite sha256 vs `plan_meta.json`, suite counts 600/300, gap 0 /
truncated-tail candidate hits 0 / gold-in-filler 0, sampled plan integrity; leakage audit
clean (all 68,358 train streams + 900 suite streams, 0 hits); analytic == built params for all
4 arms (7,014,656 / 7,014,656 / 7,014,144 / 6,786,816; added 227,840 / 227,840 / 227,328 / 0);
efficiency spec vs computed; init equality (memtoken == shuffled == plain backbones bitwise;
banks equal; `e10-plain` == `m2.build_model('2l-p0')` bitwise; param-plain == direct TwoLLM
d_ff 1684); interface (manual attention replica == model forward; zero-qkv ⇒ memory tokens
have zero effect [no additive readout]; memory changes query logits via attention; writer
input detached); gradient path (writer input detached; the bank output has no gradient path
to `tok_emb`; a CE_fact-only step [λ_ntp = 0, λ_fact = 1] sends nonzero gradient to all 7
writer parameter tensors and to the backbone while early-segment-only token rows get exactly
zero `tok_emb` gradient; the pre-registered λ_fact = 0.01 step sends nonzero gradient to the
writer and the backbone [for mem arms the NTP memory is also read through the same bank, so
CE_ntp trains the writer through the interface by design]; 2-step tiny
trajectory finite; memtoken vs shuffled banks diverge; shuffled source = rolled example);
objective linearity in λ_fact ∈ {0, 0.01, 0.1, 1.0}; ruler scorer (plain parity with
`p8.StreamScorer`, a==0 chunk plain, later chunks memory-conditioned, shuffled-with-same
source == mem); E8 read-only ref hashes/values; own-file sha256.

## 9. Deliverables, commands, rental policy, no-harm boundaries

`plastic_8k_2l_e10.py` (`build-plan`, `layout`, `sanity`, `leakage`, `audit`, `snapshot-full`,
`smoke`, `train`, `val`, `eval`, `eval-fact`, `summarize`, `dump-config`),
`configs/plastic_8k_2l_e10.json`, `tests/test_plastic_8k_2l_e10.py`,
`local_plastic_8k_2l_e10_run.sh`, `rental_e10_run.sh`, `build_e10_rental_bundle.sh`,
`dist/e10_rental_bundle.tgz` (if the fast gate passes), this protocol, results
`plastic_8k_2l_e10_results_fast.{json,md}` (and `..._full.{json,md}` only after the operator's
rental run), artifacts under `runs/plastic_8k_2l_e10/` (plan, suites, leakage, sanity, audit,
smoke, fast/), README / readme_copy / PROJECT_INDEX sync, local commit of only E10 files. No
push, no rent by the worker, no local full run, no subagents, no website/docs edits, **no
6L/8k port work**; E8/E8b/E3c parents and frozen suites/checkpoints untouched.

## 10. Post-run notes (added AFTER runs; NOT part of the pre-registration)

### 10.1 Fast-budget amendment (made after the 300-step fast run, BEFORE any full-budget run)

- **What changed**: the draft fast-gate learnability criterion "(iii) primary mean tail-25 %
  train `ce_fact` < first-logged `ce_fact`" was replaced by the E8 gate convention criterion
  "(iii) objective language sanity: `e10-plain` `lm_block` BPB ≤ E8 fast plain ref 2.27627 +
  0.03" (the gate now has 4 criteria, exactly like E8: i all completed/finite/loss-decreased,
  ii mechanism engaged, iii objective language sanity, iv audit ok). **No confirmatory
  endpoint, arm, floor, margin, Holm family, reading string, or full-budget rule was changed.**
- **Why**: the draft criterion evaluated a 2-task batch statistic (`ce_fact` = CE on
  synthetic + natural task of that step, sd 0.63–0.74 across the 13 logged steps) against a
  single first-logged step (1.55). Measured at fast: memtoken series [1.546, 0.989, 1.144,
  0.922, 0.733, 2.133, 0.828, 1.847, 0.894, 0.504, 2.514, 2.308, 1.054], first 1.5455,
  first-25 % mean 1.226, last-25 % mean 1.958, draft criterion met=False for **all four arms**
  (plain also fails: 1.510 → last-25 % 2.177), and the per-step series is essentially the same
  across arms (min pairwise Pearson r = 0.963): the variation is which tasks were sampled at
  that step, not learning. The criterion therefore had no power to detect learning at 300
  steps; it is retained in the results JSON/MD as an **informational diagnostic**
  (`fast_gate.fact_learnability_diagnostic`) with both the draft (not met) and the series.
- **Consequence**: the fast gate passes on the 4 E8-convention criteria
  (`FAST_GATE_PASSED_RUN_FULL_ON_RENTAL`). Whether the fact term can be learned at all is not
  established at fast (early-fact test top-1 33.3 % pooled = 23.8 % synthetic / 52.5 % natural
  ≈ the unigram-prior baseline of the natural split; it is the full-budget object of study).

### 10.2 Fast run (300 steps, 1,228,800 tokens/arm; local RTX 3050; FAST_SMOKE_ONLY)

- All 4 arms completed 300 steps, finite, ce_ntp 9.06/9.06/9.07/9.07 → 5.81/5.81/5.82/5.83;
  train 12–17 s per arm (70.5k–103k tok/s), peak VRAM 387–445 MiB (cheaper 8 GB GPU is ample:
  smoke est. full-run wall 0.33–0.59 h/arm on the laptop's 3050).
- Frozen ruler: `lm_block` BPB memtoken 2.27498 / shuffled 2.27566 / param-plain 2.27735 /
  plain 2.27801 → memtoken vs plain −0.0030 BPB (block-boot CI [−0.00348, −0.00252]), vs E8
  plain ref `e8-p0-obj001` 2.27627 −0.0013 BPB (CI [−0.00196, −0.00070]), vs param-plain
  −0.0024 BPB → NI at +0.02 cleared; no cloze_open/cloze_mc/recall_near harm (all ties);
  `recall_far` 8/232 (3.45 %) in all four arms (tie). Same-checkpoint plug: `@memoff`
  lm_block 2.28125, `@shuffled_mem` 2.27569 → at fast the −0.006 BPB gain from prepending
  memory tokens is almost entirely "extra context positions", not memory *content*
  (real vs shuffled differ by 0.0007 BPB); expected for a 300-step smoke.
- Early-fact test suite (600 tasks): memtoken[memory] 33.33 % / [memoff] 34.0 % /
  [shuffled_eval] 32.67 %; shuffled arm 32.83 % / [memoff] 33.5 %; param-plain 34.33 %
  (truncated) / 33.83 % (note); plain 35.5 % (truncated) / 34.83 % (note) — all near the
  natural-split prior (~53 % natural, ~25 % synthetic = chance on the 4-way candidate choice
  for held-out names/objects), i.e. **no early-fact learning and no memory benefit at 300
  steps**; F-A…F-E all not cleared (all CIs include 0).
- Interface diagnostics: writer/content engaged at fast (mem_norm 0.133, mem_task_diff 0.064,
  mem_ntp_norm 0.118, pair cos 0.35); attention mass on the K memory-token key positions, last
  query token: L0 0.499 / L1 0.381 (test suite, geometry baseline 8/18 ≈ 0.44 for L0);
  ruler chunks: recall_far 0.0273, lm_block 0.0261 (geometry baseline 8/(256+8) ≈ 0.030 → ≈
  uniform). So the mass diagnostic is at the uniform-causal baseline; it cannot by itself show
  the memory is *used* — that is what the behavioural F-A/F-E contrasts are for.
- Val (960-window fixed grid, trunk-only): 5.8020 / 5.8003 / 5.7937 / 5.7943; with-memory
  diagnostic (mem arms) 5.7865 / 5.7869 (memory tokens slightly reduce val NLL on the val
  stream at fast, i.e. the NTP-trained memory is not harmful to language modelling).
- Audit `all_ok` (frozen 7/7, parents, plan/suite sha, leakage: train 0/68,358 held-out
  shingle hits, 0 tail candidate hits, 0 gap violations; suites: 900/900 held-out text by
  design, 2 boilerplate shingles in train.bin touching 1/900 task (max share 6.7 %), dev-ruler
  overlap 38 boilerplate shingles; analytic == built params; init equality; interface
  invariant; gradient path; scorer parity). 32 CPU unit tests pass.
- Rental bundle `dist/e10_rental_bundle.tgz` (sha256 recorded in
  `dist/e10_rental_bundle.sha256`) validated by unpacking + staging the frozen assets from
  `dist/plastic_8k_2l.tgz`: sanity, leakage, audit, 32 tests, `snapshot-full`, smoke OK.
  Full 140M arms NOT run (operator's rented 8 GB GPU via `rental_e10_run.sh`).
- Note for the full run / portability: the E8-E8b lesson stands (additive readout hurt
  language); E10's interface has **no additive readout** — memory tokens only enter as
  prepended input embeddings, so the language-health contrast L-A/L-B is the direct test.
  If the full run shows F-A…F-D cleared with L-A/L-B non-inferior → `MEMTOKEN_LANGUAGE_CANDIDATE`
  (port decision later; no 6L work here); if not, honest negative per §7.
