# E8 — 2L/8k language test of the E3c capture-gated engram + repaired objective (λ_ep = 0.01) — pre-registered protocol (card `t_9baf70e6`)

Parents (READ-ONLY, never modified): `plastic_8k.py` (t_b68d52d0, frozen 8k dev ruler v1,
stats/val helpers), `plastic_8k_2l.py` (t_247094ac, 2L/8k language harness, frozen 2L
language stream, `2l-p0`/`2l-p1` arm definitions, budgets, val grid), `plastic_8k_2l_e3.py`
(t_ae000ebd, sparse engram bank geometry `EngramLayer`, encoders, bank state fields),
`plastic_8k_2l_e3c.py` (t_c4f1e540, capture-gated slow consolidation + isolated
unit-amplitude slow readout constants/rules), `plastic_8k_obj.py` (t_14581379, repaired
objective λ_ep = 0.01 convention), `plastic_8k_2l_e7.py` (t_ddb5987a, isolated-card
conventions). This addendum describes **only E8**, an isolated add-on with artifacts under
`runs/plastic_8k_2l_e8/`.

Status: every constant, mapping, arm, budget, endpoint, floor, margin, Holm family, gate and
verdict rule below is fixed in `plastic_8k_2l_e8.py` + `configs/plastic_8k_2l_e8.json`
**before any fast or full training or evaluation**. Fast work is local only (CPU tests +
300-step fast gate, slices ≤ 150 s, no local full run); no rental spend by the worker, no
push, no subagents, no docs/website edits outside README/readme_copy/PROJECT_INDEX sync; no
6L/8k port work. Frozen suites/checkpoints and parents E3/E3b/E3c/E3d/E4/E5/E6/E7 are
untouched (parent hashes verified in audit).

## 1. Role and scope (mechanism / language-port candidate test, not scaling evidence)

E3c (commit `b1be983`; mid 20M exploratory `CAPTURE_SEPARATION_SUPPORTED`) showed that a
sparse content-addressed engram bank (N=32 slots, d_k 512 k-WTA 16, d_v 64, top-2 read, K=3
cleanup, content gate) plus an E4-style eligibility/tag cascade transferring a rank-16 slow
adapter `w2` at a write→read episode boundary — read out through a fully stop-gradient,
unit-amplitude isolated slow readout — restores fast delivery (99.93% `true`) and gives a
usable slow-only readout (91.21% vs matched 12.60%) with **0 new parameters** (+280,106 added
over plain `2l-p0`). The 6L objective repair (`plastic_8k_obj_results_full`) showed the parent
λ_ep = 1.0 loss compromised language health and that **λ_ep = 0.01** restored 6L `p0` BPB
2.099 → 1.475 and `recall_far` 4.7% → 10.3%. E8 is the controlled 2L/8k **language** test of
the E3c capture-gated engram recipe under λ_ep = 0.01 on the frozen 2L language stream,
**before** any 6L/8k port. It is a mechanism/language-port candidate test, NOT scaling
evidence; its absolute numbers are not comparable with 6-layer runs.

## 2. Objective (all 4 new arms; 6L repaired-objective convention)

`loss = CE_ntp + 0.01 · CE_episodes` (identical to `plastic_8k_obj` `obj-ep-0.01`):

- CE_ntp: 8 frozen NTP windows × 256 targets = 2,048 NTP targets/step
  (`runs/gs8k_dev/windows.json`, `corpus_v2/v2_8k/train.bin`);
- CE_episodes: pooled mean CE over the scored literal gold tokens of the 2 frozen
  **literal-only** 1,024-token masked-recall episodes of the step
  (`runs/gs8k_dev/episodes.npz`, ≤ 6 gold tokens/step — the frozen parent convention; the
  plan is reused verbatim, no paraphrase/abstract mixture, no frozen v1/v2 books/tasks);
- token mix unchanged: 4,096 stream tokens/step (2,048 NTP + 2,048 episode-stream tokens);
- exact λ = 0.01, seed 20261224, identical frozen data/order/budget for every arm; **no
  λ_ep = 1.0 arm is newly trained or tuned** — old 2L/8k λ_ep = 1.0 runs remain read-only
  context references (`plastic_8k_2l_results_fast.json` / `runs/plastic_8k_2l/fast/`).

## 3. Language mapping of the E3c engram (minimal faithful port; pre-registered)

All new engram arms use the unmodified plain 2L/8k skeleton (`d_model` 384, 2 blocks, 6
heads, `d_ff` 1536, ctx 256, vocab 8192, learned abs positions, tied embeddings, seed
20261224, from scratch) and append the E3c-identical engram layer as a side-path after both
blocks, before `ln_f` (exact E3/E3c placement; parameter/buffer set = ln_k 768, w_k 512×384,
ln_v 768, w_v 64×384, cleanup 64×512, w_out 384×64, gate_mlp 3→8→1, slow_scale, fixed
`slow_w1` W1 [512×16] buffer; **+280,106 added params, total 7,066,922**; the E3 symbol-id
buffers are retained only for state-dict parity and unused at runtime).

Because natural language has no reserved key/value symbol table, the E3/E3c token-id rules
are re-mapped as follows (the only differences from E3c; everything else is byte-for-byte the
E3/E3c rule):

- **Content classes = full vocabulary.** Every token is both key content and value content.
- **Read**: at every token position `t = 0..T-1` of every chunk, query
  `q_t = encode_key(ids_t)` — E3 `encode_key` unchanged (ln_k → w_k → softplus → k-WTA 16
  over d_k 512 → L2) on the token embedding.
- **Write event**: at every local position `t = 1..T-1` of each 256-token chunk (255 writes
  per chunk, 1,020 per 1,024-token episode; no write at local pos 0, no cross-chunk wrap):
  stored key = `encode_key(ids_{t-1})` (detached; the preceding token's key code = the
  previous position's read key), stored value = `encode_value(ids_t)` (E3 `encode_value`
  unchanged: ln_v → w_v → L2 over d_v 64; the write keeps the autograd graph like E3/E3c so
  `ln_v`/`w_v` receive fast-read gradient; test flag `write_detach` detaches it). This is the
  exact E3 “value token preceded by key token” content trigger with class = full vocab
  (bigram association: what followed this token earlier).
- **Chunk-synchronous causal order**: within a chunk all reads (every position) use the bank
  state produced by **earlier chunks only** (strictly before this chunk); the chunk's own
  writes are applied afterwards and carried to the next chunk. This is the exact E3/E3c
  write-phase → read-phase separation applied chunk by chunk; within-chunk context is left to
  the attention blocks. A fresh single-chunk forward (`state=None`) therefore has an empty
  bank and an identically-zero engram output (bitwise equal to plain at the same init;
  audited).
- **Bank geometry/rules unchanged**: N = 32 slots, d_k = 512 (k-WTA 16 support), d_v = 64,
  top-2 cosine read with temperature `temp = 0.1`, K = 3 cleanup steps (`cleanup` 64→512),
  content gate `sigmoid(gate_mlp([s_max, margin, s_max·occ_frac])) · occ_has`, `w_out`
  64→384, novelty `clamp(1 − max_sim_before_write, 0.05, 1)`, `tau_alloc = 0.5`: novel key →
  first free slot, repeated key (max_sim ≥ tau_alloc) → overwrite the most similar slot.
  **Pre-registered dense-stream overflow branch:** novel key with no free slot → the write is
  **dropped** (`n_dropped` counted, no eviction; `util` therefore never gates eviction). The
  E3 low-utility eviction branch never fired in E3's 8-write episodes; applying its
  write-time-novelty utility densely would evict repeated (frequent) keys, so the unexercised
  branch is fixed to drop. Cascade events still occur at every local pos 1..T-1 (the cascade
  tracks the token stream, not slot contents). On real text the bank fills within chunk 0 and
  then holds the episode's first 32 distinct keys, refreshed by repeated keys.
- **Capture-gated slow system identical to E3c primary**: boundary capture fires at the first
  forward call after a chunk with writes = first token of the next chunk of the same episode
  (global pos 256, 512, 768; **3 captures per 1,024-token episode**). With dense writes the
  last write of a chunk is at local pos 255 → boundary lag 1 token → tag decay
  exp(−1/256) = 0.996101 (pre-registered, audited). E4 cascade constants unchanged:
  `tau_e = 4`, window `W = 256`, `tau_slow = 4096`, `kappa = 4.0`, `theta = 0.25`,
  `eta_e = eta_capture = 1.0`; per write event `f = k @ W1` (rank 16), eligibility
  `e ← e·exp(−dt/4) + (f ⊗ v)`, `g_ind = e·sigmoid(4(|e|−0.25))`,
  `tau ← tau·exp(−dt/256) + g_ind`; at capture `w2 ← w2·exp(−dt/4096) + S_t·tau_now`,
  `tau ← 0`, `S_t = 1`. All cascade tensors are detached; **no replay CE gradient to fast
  keys** (the E3 inner replay is inherited but never called); bank `keys/vals/occ/util` are
  bitwise unchanged by the capture transfer.
- **Isolated unit-amplitude slow readout identical to E3c**:
  `r_slow = gate.detach() · normalize((q.detach() @ W1) @ w2.detach()) · 1.0`;
  `out = w_out(r_fast) + w_out.detach()(r_slow)`. The slow term sends **zero** CE gradient to
  every parameter (C2 audit); `r_slow` is identically zero for `e8-capture-off` (w2 bitwise
  zero).
- **Exact implementation fast paths (no semantic change; audited):** (a) fresh single-chunk
  training NTP windows pass `flags['fresh_no_read']=True` (empty bank → compute skipped;
  logits bitwise equal); (b) training episode chunks 0..2 (all frozen loss positions lie in
  the final chunk) pass `skip_read` (chunk reads never enter the loss or the state) and the
  final chunk passes `skip_write` (its writes are never read; episode state discarded); loss
  and every parameter gradient are bitwise equal to the full forward (audited); (c) the bank
  write loop and the E4 cascade use an exact vectorized fast path once all batch rows are
  full (all sims in one matmul; last-write-wins per slot when overwrites keep stored keys —
  always true for identical-token repeats of sparse k-WTA keys; `flags['seq_ref']=True`
  forces the plain sequential reference for audits/tests; vectorized vs sequential state and
  logits agree to ≤ 4e-7 / 2e-6). Training logs under (b) report read diagnostics from the
  final chunk and write/cascade diagnostics across chunks 0..2; cascade diagnostics are
  sampled every 16th write position.

## 4. Arms (4 new; identical data/order/seed/budget/objective)

| arm | role | kind | params | added vs p0 | FLOPs/token (analytic) |
|---|---|---|---|---|---|
| `e8-capture` | **PRIMARY** | engram: E3c bank + boundary capture-gated slow readout | 7,066,922 | +280,106 | 14,617,247 |
| `e8-capture-off` | CONTROL (mechanism ablation) | identical bank/cascade/readout, S_t ≡ 0 → w2 bitwise zero | 7,066,922 | +280,106 | 14,617,247 |
| `e8-p0-obj001` | PLAIN language baseline (required) | plain 2L/8k p0 | 6,786,816 | +0 | 13,764,096 |
| `e8-p1-obj001` | DENSE plastic parent / conservative parameter-match control | parent `2l-p1` bio fast-weight fill (4 heads × 64×64, dual trace, tag) | 7,574,800 | +787,984 | 16,254,464 |

**Pre-registered fourth-arm choice:** the task allows `e8-p1-obj001` *or* a parameter-matched
plain/dense control for the added bank params. E8 registers **`e8-p1-obj001`** as the fourth
arm: the dense plastic parent adds **787,984** params = 2.81× the bank's +280,106 (a
conservative **over-match** upper bound), while `e8-p0-obj001` adds 0 (lower bound); the
bank's +280,106 lies strictly between. A capture gain over both plain (same backbone, fewer
params) and `e8-p1-obj001` (same backbone, 2.81× more params) therefore cannot be a
parameter-count effect. `e8-p1-obj001` also gives the λ_ep = 0.01 result for the dense
plastic parent (context for any later 6L port). No separate `d_ff`-matched arm is registered
(the parent's `2l-p0b` matched the *fill plastic* envelope, not the bank's +280,106; an
integer `d_ff` cannot match +280,106 within ±16 params).

Eval plugs (same trained checkpoint, eval only; pre-registered per arm):
`e8-capture` {`slow_off` slow readout zeroed, `fast_off` fast readout zeroed (= slow-only
diagnostic), `gateoff` content gate → 0, `stateoff` state reset at every chunk boundary};
`e8-capture-off` {`fast_off`, `gateoff`, `stateoff`}; `e8-p1-obj001` {`gateoff`, `gate1`,
`stateoff`, `randomwrite`} (parent plugs); `e8-p0-obj001` {}.

Efficiency accounting (analytic, from `efficiency_spec`): engram +280,106 params;
+853,151 FLOPs/token (6.20% of plain p0; 34.3% of the dense parent's 2,490,368 plastic
FLOPs/token); fast bank state floats capacity 32×(16+64+2)=2,624, full-key fields 32×578;
slow state 3×16×64+4 = 3,076 floats/episode; fixed basis 8,192 floats; total episode state
21,572 floats (dense parent 32,768 fast-state floats). Dense parent plastic FLOPs/token
2,490,368.

## 5. Budgets, isolation, chunking, heat

- **fast** (pre-registered local gate): 300 steps × 4,096 = 1,228,800 tokens/arm, warmup 30,
  log_every 25, ckpt at end; label `FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE`; 4 arms trained
  and evaluated (no reads of any old λ=1.0 arm); local RTX 3050, training slices ≤ 150 s with
  `--resume` and ≥ 25 s cooling (`local_plastic_8k_2l_e8_run.sh`).
- **full** (pre-registered single-seed pilot; **NOT run locally**): 34,179 steps × 4,096 =
  **139,997,184 tokens/arm**, warmup 500, val every 2,000 steps, **resumable 250-step
  checkpoints**; label `SINGLE-SEED PILOT at the pre-registered ~140M-token budget (18.5-20.6
  tok/param): any positive is PILOT_POSITIVE_PENDING_REPLICATION and must replicate at seed
  20261225`. Full training refuses to start unless the isolated snapshot
  (`runs/plastic_8k_2l_e8/full_snapshot/snapshot_manifest.json`, written by `snapshot-full`
  before any full training, with module/protocol/config sha256 + parent/frozen checks +
  budgets) exists and matches the current module sha. Full runs **only** on a rented cheaper
  GPU (8 GB VRAM is sufficient; measured fast-gate VRAM < 1 GB) operated by the user via
  `rental_e8_run.sh` + `dist/e8_rental_bundle.tgz`; the worker never rents.

## 6. Endpoints, pre-registered statistics, floors and readings

Frozen 8k development ruler v1 (696 tasks, sha `013f9f75d411f01f`, 29 books; eval only):
`recall_far` 232 (mechanism target), `lm_block` 29 blocks (BPB, language health),
`cloze_open` 174, `cloze_mc` 174, `recall_near` 87 (no-harm), val NLL on the fixed
960-window grid, learning curve, train episode diagnostics (short/long span CE), leakage
audit 0, params/FLOPs/VRAM/step-time. Statistics identical to the 2L/E3/E7 conventions:
exact two-sided McNemar on paired discordant rows; 29-book cluster bootstrap pooled 95% CI;
query/task paired bootstrap 95% CI (N_BOOT = 4000, seed 1234); paired block bootstrap 95% CI
on `lm_block` BPB; Holm within each pre-registered family.

**Primary recall family (Holm m = 4; arm `e8-capture`; endpoint `recall_far` span-exact
top-1, n = 232):**
- **R-A** `e8-capture` vs `e8-capture-off` (capture/slow-path ablation — mechanism);
- **R-B** `e8-capture` vs `e8-p0-obj001` (plain baseline);
- **R-C** `e8-capture` vs `e8-p1-obj001` (dense plastic parent / conservative param-match);
- **R-D** `e8-capture-off` vs `e8-p0-obj001` (fast-bank-only effect).

Cleared ("informative gain") iff diff > 0, **both** 95% CIs exclude 0, exact two-sided
McNemar Holm-adjusted p < .05, **and** the candidate arm's `recall_far` accuracy ≥ 5%
(12/232; pre-registered informative floor).

**Language-health family (`lm_block` BPB; non-inferiority margin +0.02 BPB; Holm m = 3):**
- **L-A** `e8-capture` vs `e8-capture-off`; **L-B** `e8-capture` vs `e8-p0-obj001`;
  **L-C** `e8-capture` vs `e8-p1-obj001`.
Cleared non-inferior iff point diff ≤ +0.02 BPB **and** paired block-bootstrap 95% CI upper
bound ≤ +0.02 BPB; harm iff point diff > +0.02 BPB and CI lower bound > 0.

**No-harm families vs plain (Holm m = 3 within each family; `e8-capture` and
`e8-capture-off`):** `cloze_open`, `cloze_mc`, `recall_near` top-1 — harm = cluster CI upper
bound < 0 and Holm McNemar p < .05 (gain reported symmetrically).

**Retention guard (per arm):** no `lm_block` BPB harm vs plain (block CI lower > 0 with
point diff > 0 is harm) and no harm in any no-harm family; healthy required for the top
reading.

**MDE:** at the observed `e8-p0-obj001` rate `2.8·sqrt(2p(1−p)/n)` pp; at p0 = 0 the
normal-approx MDE degenerates and the exact McNemar floor after Holm m = 4 is reported.

**Pre-registered readings (full budget; fast reports the same statistics descriptively):**
- `CAPTURE_LANGUAGE_CANDIDATE_RECIPE` — R-A **and** R-B cleared (with the ≥ 5% floor), L-A
  and L-B non-inferior, no cloze/recall_near harm, retention guard healthy, audit ok →
  candidate recipe for a subsequent 6L/8k port **only (do NOT start 6L here)**.
- `CAPTURE_GAIN_VS_OFF_ONLY` — R-A cleared, R-B not cleared (slow path adds over the fast
  bank but the bank arm is not better than plain; honest partial).
- `BANK_ONLY_GAIN_NO_SLOW` — R-D cleared, R-A not cleared (fast bank alone helps; capture adds
  nothing over it).
- `CAPTURE_ABLATION_NULL_NEGATIVE` — R-A not cleared (capture-off matches capture) → record
  honestly and stop.
- `CAPTURE_HARM_LANGUAGE` — L-B harm or any no-harm-family harm by `e8-capture`.
- `LANGUAGE_OBJECTIVE_DID_NOT_RECOVER` — `e8-p0-obj001` `lm_block` BPB ≥ **2.09935** (the old
  6L λ=1.0 compromised level, read-only ref) → objective/harness did not recover a usable
  language baseline; honest stop.
- `CAPTURE_PARTIAL_UNCLEARED` — otherwise.
- suffix `_AUDIT_NOT_OK` if the audit did not pass.
- fast-only verdicts: `FAST_GATE_PASSED_RUN_FULL_ON_RENTAL` / gate failed.

**Fast gate (pre-registered):** (i) all 4 arms complete 300 steps with finite loss and tail
train `ce_ntp` < step-1 `ce_ntp`; (ii) `e8-capture` mechanism engaged at fast: capture
`slow_w2_norm` > 0, `bank_active` ≥ 1, read gate tail mean in (0.05, 0.95); `e8-capture-off`
`slow_w2_norm` ≡ 0 bitwise; (iii) language sanity: `e8-p0-obj001` `lm_block` BPB ≤ old 2l-p0
λ=1.0 fast reference (2.63107, read-only) + 0.03 BPB tolerance (= 2.66107); (iv) audit
`all_ok`; and λ_ep = 0.01 recorded in all 4 arms' train/eval JSONs. If the gate passes, the
full-budget rental bundle is ready for the operator; else `TASK_NOT_LEARNED_AT_FAST_OR_GATE_FAILED`.

## 7. Probe, leakage, disjointness (pre-registered)

- Probe uses the **eval-only** frozen-plan episodes `[68,358, 68,870)` (512 episodes) —
  outside both the fast prefix (0..599) and the full prefix (0..68,357) — and reports:
  long/short counts, gold-length histogram, earlier-occurrence availability (1.000),
  earlier-occurrence in final chunk vs cross-chunk fraction, and no-state predictors that see
  only the final 256-token chunk (`in_chunk_bigram`, `in_chunk_unigram`, global `marginal`).
  Requirement: all no-state predictors ≤ 25% and 0 offset overlap with the full training
  prefix.
- Leakage: fresh 16-token shingle audit of the fast prefix (2,400 windows + 600 episodes +
  boundary check) = 0/2,400 + 0/600 + 0 violations; the full prefix (273,432 windows +
  68,358 episodes, identical frozen plan) is verified against the read-only sha-checked
  parent audit `runs/plastic_8k_2l/leakage_2l.json` (0 hits, 0 violations) — not recomputed.

## 8. Audit (pre-registered; `plastic_8k_2l_e8.py audit`)

Asserts: constants (λ_ep 0.01, 34,179 × 4,096 = 139,997,184, engram geometry, capture
constants equal to E3c, boundary decay); frozen asset hashes (7) and dev-tasks sha equals the
frozen v1 sha `013f9f75d411f01f`; parent hashes (23 files, incl. E3c `145decf0…`, E3
`8b9b8994…`, E7 `50412c86…`); old λ=1.0 reference eval/val file hashes + expected values;
leakage fast-prefix fresh + full-prefix hash-verified zero; probe disjointness + no-state
predictors; analytic == built params for all 4 arms (7,066,922 / 7,066,922 / 6,786,816 /
7,574,800; added 280,106 / 280,106 / 0 / 787,984); efficiency spec; **init equality**
(backbone of e8-capture == e8-capture-off == e8-p0-obj001 bitwise; all engram params of
capture == off; e8-p0-obj001 == `m2.build_model('2l-p0')`, e8-p1-obj001 == `m2.build_model('2l-p1')`
bitwise); **gradient-path** (C1 capture bank invariance: keys/vals/occ/e/tau bitwise equal to
capture-off per chunk, w2 zero in chunk 0 and zero for capture-off, nonzero after the first
boundary; C2 slow-term isolation: fast-off CE gradients on every engram parameter zero (or
None) and equal to fast-off + `out_detach`; slow readout tensors `requires_grad == False`;
C3 fast-term: slow-off gradients nonzero on `w_k`, `w_v`, `cleanup`, `gate_mlp`, `w_out` and
None on `slow_scale`); **language mechanism** (captures at chunks 1,2,3 = [0,1,2,3]; 255
writes in chunk 0 with alloc > 0, overwrite > 0, drops > 0; chunk-0 empty-bank read rows
invalid and gate 0; chunk-1 read gate inside (0.05, 0.95); boundary decay exp(−1/256);
chunk-0 logits capture == capture-off == plain bitwise; chunk 1+ capture logits differ from
both capture-off and slow_off; `stateoff` resets = plain bitwise; `fresh_no_read` == full
forward bitwise; empty-bank engram == plain bitwise); **objective** (linearity in λ ∈ {0,
0.01, 0.1, 1.0}; λ=1 equivalence to `p8.train_step_loss` loss + gradients; episode gradient
actually flows at λ = 0.01); **training fast-path** (auto_skip loss + all parameter gradients
bitwise equal to the full forward); **training trajectory** (2 AdamW steps: finite,
decreasing, parameters change, capture vs capture-off parameters diverge).

## 9. Deliverables, commands, rental policy, no-harm boundaries

`plastic_8k_2l_e8.py` (`dump-config`, `layout`, `sanity`, `probe`, `audit`, `snapshot-full`,
`train`, `val`, `eval`, `summarize`, `smoke`), `configs/plastic_8k_2l_e8.json`,
`tests/test_plastic_8k_2l_e8.py`, `local_plastic_8k_2l_e8_run.sh` (chunked ≤ 150 s local
runner, resumable with cooling), `rental_e8_run.sh` + `build_e8_rental_bundle.sh` +
`dist/e8_rental_bundle.tgz` (validated: sanity + probe + audit + tests inside the unpacked
bundle; sha manifest; read-only refs verified; full budget constants; 250-step checkpoints;
isolated snapshot), this protocol, results `plastic_8k_2l_e8_results_fast.{json,md}` (and
`..._full.{json,md}` only after the operator's rental run), artifacts under
`runs/plastic_8k_2l_e8/` (sanity, probe, leakage, audit, smoke, fast/, full_snapshot/),
README / readme_copy / PROJECT_INDEX sync, local commit of only E8 files. No push, no rent
by the worker, no local full run, no subagents, no website/docs edits, **no 6L/8k port
work**; parents E3/E3b/E3c/E3d/E4/E5/E6/E7 and frozen suites/checkpoints untouched.

## 10. Post-run notes (added AFTER runs; NOT part of the pre-registration)

**10.1 Implementation notes (computational only; pre-registered mathematics unchanged).**

- *Capture-off tag bookkeeping.* The mechanism switch between `e8-capture` and `e8-capture-off`
  is S_t (1 vs 0) at the chunk boundary: both arms run the boundary capture event bookkeeping
  (tag decay to the boundary, `tau <- 0`, clock update); `e8-capture-off` adds nothing to `w2`
  and reports `n_captures = 0`. This is the pre-registered "same integration, capture S=0"
  ablation and is what makes C1 (`keys/vals/occ/e/tau` bitwise equal per chunk) hold.
- *Exact bank-write fast path.* The dense language mapping writes at 255 positions per chunk,
  and the on-device (CUDA) sequential event loop is launch-bound (~70 kernels per write
  event; measured 2.3 s per 4,096-token step for the engram arms, 22 h for a 34,179-step arm).
  The default path runs the **same sequential E3c write rule, in the same order, on CPU float32
  tensors** (`_bank_write_seq_cpu`) and rebuilds `vals` on the training device from the last
  write position per slot (`gather` + `where`), so the write-value autograd graph is unchanged;
  `flags['seq_ref']=True` forces the original on-device sequential loop as the reference.
  Equivalence evidence (sanity + audit, tiny model): step loss fast == seq_ref (abs diff 0.0 on
  the real step-0 batch), max parameter-gradient diff 3.7e-9, bank `keys/vals/occ` **bitwise
  equal**, episode logits max diff 3.6e-7, state max diff 2.0e-6, `w_v` gradient nonzero in
  both. A 300-step `e8-capture` fast run under the earlier on-device implementation and one
  under the final build match to <= 1e-3 in loss (step-300 loss 5.8677 vs 5.8678, `ce_ntp`
  5.8184 vs 5.8185). Speed: 300 fast steps 487 s -> 158 s (0.53 s/step), i.e. the full 34,179-step
  arm drops from ~22 h to ~5 h on the 3050-class laptop; the residual cost is the 3 x 255-iteration
  CPU event loop per step, so a host with a faster CPU scales it down.
- *Audit item wording.* The write-count check is `n_writes + n_dropped == 255` per chunk (the
  E3c rule drops novel writes when the 32-slot bank is full; `n_writes` = alloc + overwrite), and
  the bank fast-path check is `fastpath_bank_vs_seq_ref` / `fastpath_vs_seq_ref` (sanity).
- *Diagnostic fix.* `write_max_sim_pre`, `write_novelty`, `write_alloc_frac` are weighted means
  (`acc.add(name, sum/weight, weight)`); an earlier build accumulated them un-normalised
  (diagnostics only — no effect on loss, gradients or weights: `e8-p0-obj001` / `e8-p1-obj001`
  weights are bitwise identical across the rebuild). Training and validation were re-run after
  the fix and every eval was recomputed on the final checkpoints (all 15 eval JSONs'
  `checkpoint_sha256` equal the final `ckpt.pt` hashes).
- *GPU backward nondeterminism.* The engram arms' training is reproducible only to float
  rounding between runs (`p0`/`p1` weights are bitwise reproducible; the engram arms' `val_nll`
  differs at 1e-5 across rebuilds) because the top-k read's backward scatter-add into the bank
  values is atomic on CUDA. Single seed only, as pre-registered.

**10.2 Fast-gate run — local RTX 3050 4 GB laptop GPU, 300 steps x 4,096 = 1,228,800 tokens/arm,
warmup 30, seed 20261224, lambda_ep = 0.01, `FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE`.**

| arm | params (added) | recall_far | recall_near | cloze_open | cloze_mc | lm_block BPB | lm_block top1 | val NLL | train s | tok/s | peak VRAM MiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `e8-capture` | 7,066,922 (+280,106) | 8/232 0.0345 | 3/87 0.0345 | 0/174 | 54/174 0.3103 | **2.27860** | 0.1258 | **5.789975** | 157.9 | 7,783 | 391.5 |
| `e8-capture-off` | 7,066,922 (+280,106) | 8/232 0.0345 | 3/87 0.0345 | 0/174 | 54/174 0.3103 | 2.27656 | 0.1261 | 5.789520 | 315.1* | 3,899 | 391.5 |
| `e8-p0-obj001` | 6,786,816 (+0) | 8/232 0.0345 | 3/87 0.0345 | 0/174 | 54/174 0.3103 | 2.27627 | 0.1261 | 5.789526 | 16.2* | 75,921 | 385.5 |
| `e8-p1-obj001` | 7,574,800 (+787,984) | 8/232 0.0345 | 3/87 0.0345 | 0/174 | 51/174 0.2931 | 2.27230 | 0.1282 | 5.778736 | 88.5* | 13,881 | 655.4 |

`*` wall times measured while three eval processes ran in parallel (machine loaded); the clean
first fast run measured capture 169.4 s (7,255 tok/s), capture-off 171.1 s (7,181), p0 10.8 s
(113,608), p1 41.7 s (29,446); idle-GPU smoke: 0.569 / 0.623 / 0.034 / 0.142 s per step
(capture, capture-off, p0, p1). VRAM 385-656 MiB -> an 8 GB GPU has >6x headroom.

Read-only old 2L/8k lambda_ep = 1.0 fast references (context only): `2l-p0` recall_far 0/232,
lm_block BPB 2.63107, val NLL 6.725136; `2l-p1` 0/232, 2.62736, 6.715586. **The repaired
objective transfers to the 2L harness in the right direction**: `e8-p0-obj001` lm_block BPB
2.27627 vs 2.63107 (-0.355) and val NLL 5.7895 vs 6.7251 (-0.936); the capture/capture-off arms
sit at the same language level (val NLL 5.7895-5.7900).

- **Fast gate (pre-registered): PASSED -> `FAST_GATE_PASSED_RUN_FULL_ON_RENTAL`.** (i) all 4 arms
  300/300 steps, finite, tail `ce_ntp` < step-1 `ce_ntp` (9.0704 -> 5.8185/5.8182/5.8183/5.8161);
  (ii) `e8-capture` mechanism engaged at fast: `slow_w2_norm` 2.545, `bank_active` 25.6/32,
  `read_gate` 0.5077 in (0.05, 0.95); `e8-capture-off` `slow_w2_norm` exactly 0.0, `n_captures` 0;
  (iii) `e8-p0-obj001` lm_block BPB 2.27627 <= 2.63107 + 0.03; (iv) audit `all_ok`; lambda_ep =
  0.01 recorded in all 4 train + eval JSONs (`objective_matches` True for every arm).
- **Primary recall family at fast (descriptive only, NOT evidence):** all four arms tie at
  **8/232 = 3.45%** `recall_far` (and 3/87 `recall_near`): R-A capture vs capture-off **+0.00 pp**
  (cluster CI [0, 0], task CI [0, 0], exact McNemar p = 1, Holm 1, not cleared), R-B vs plain
  +0.00 pp, R-C vs dense +0.00 pp, R-D capture-off vs plain +0.00 pp. At 300 steps the engram bank
  has not learned to use stored values for the far-recall answers (all arms also below the 5%
  informative floor of 12/232); the captures/allocs happen (`n_captures` 2.4, `n_writes` 121.5
  + `n_dropped` 184.5 per step-mean = 255 events per write chunk across 2 rows; `write_novelty`
  0.203; `bank_active` 25.6/32) but the readout does not change the top-1 answer.
- **Language-health family at fast:** capture vs capture-off **+0.00204 BPB** (block-bootstrap CI
  [+0.00167, +0.00247]); vs plain **+0.00234** ([+0.00185, +0.00287]); vs dense **+0.00630**
  ([+0.00563, +0.00688]) - all three non-inferior at the +0.02 BPB margin (`cleared_non_inferior`
  True, `harm` False - harm needs point > +0.02 and CI lower > 0). No-harm families vs plain
  (cloze_open, cloze_mc, recall_near): all ties (0.00 pp, p = 1). **The engram readout costs a
  small but consistent LM BPB at fast** (+0.002 over the identical capture-off arm, CI excludes
  0); the `gateoff` and `slow_off` plugs recover it (2.27636 / 2.27676), i.e. the cost comes from
  the not-yet-useful readout added to the residual stream. **Retention guard at fast:**
  `e8-capture` healthy = False and `e8-capture-off` healthy = False solely because the guard's
  strict block-CI rule (`CI lower > 0` with `diff > 0`) flags the +0.00234 / +0.00029 BPB; both
  are far inside the +0.02 non-inferiority margin and no cloze/recall_near harm family is
  flagged. `p0`/`p1` healthy = True (p1 -0.00396 BPB). Same "flagged at fast" pattern as E3d/E6/E7.
- **Plugs (within-checkpoint, descriptive):** capture `slow_off` 8/232, BPB 2.27676; `fast_off`
  8/232, 2.27779 (slow readout only - same 8 answers); `gateoff` 8/232, 2.27636; `stateoff`
  8/232, 2.27636. capture-off `fast_off`/`gateoff`/`stateoff` all 8/232, 2.27626. p1 `gateoff`
  6/232 (2.28676), `gate1` 8/232 (2.27662), `stateoff` 8/232 (2.27212), `randomwrite` 6/232
  (2.28309). No plug moves recall_far for the engram arms at fast.
- **MDE at fast:** at p0 3.45% the normal-approximation MDE is 4.74 pp; the exact McNemar bar
  after Holm m = 4 is >= 8 net discordant gains with zero losses (= 3.45 pp = the observed
  8/232); the pre-registered informative floor is 12/232 (5%). A fast-budget gain would therefore
  have needed >= 12/232 vs 0-8/232; the full 140M budget (100x more tokens) is where the
  pre-registered reading applies.
- **Reading string at fast:** the mechanical full-budget rule applied to these fast statistics
  prints `LANGUAGE_OBJECTIVE_DID_NOT_RECOVER` because fast `e8-p0-obj001` lm_block BPB 2.2763 is
  >= the old-6L-compromised floor 2.09935 BPB - a threshold that is unreachable by design for a
  1.23M-token 2L smoke (the old 2L lambda_ep = 1.0 fast reference is 2.631). It is **not**
  evidential (`verdict.budget_verdict = FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE`,
  `reading_scope` in the results JSON); the fast gate above, not this string, decides on the
  full-budget rental run. Any full-budget outcome remains a single-seed pilot
  (`PILOT_POSITIVE_PENDING_REPLICATION` at best, replicate at seed 20261225).
- **Honest fast picture:** (a) the lambda_ep = 0.01 repaired objective materially improves the 2L
  language baseline (BPB -0.355, val NLL -0.936 vs the old lambda_ep = 1.0 2L fast runs);
  (b) the E3c capture-gated bank is engaged at fast (captures, allocs, drops, nonzero slow `w2`,
  read gate ~0.51, content-gated readout) but **adds no recall_far gain over capture-off or plain
  at 300 steps** and costs +0.002 BPB; (c) therefore the fast evidence is a learnability/mechanism
  gate only - the pre-registered reading (candidate recipe vs honest negative) can only be
  decided at the full 139,997,184-token budget, which is prepared for the operator and NOT run
  here. If at full budget capture-off matches capture, the pre-registered reading is
  `CAPTURE_ABLATION_NULL_NEGATIVE` (record honestly and stop, no 6L/8k port).

**10.3 Audit, probe, leakage (final module, `runs/plastic_8k_2l_e8/audit_2l_e8.json`).**

`all_ok = True`, problems []. constants (lambda_ep 0.01, 34,179 x 4,096 = 139,997,184,
engram geometry 512/16/64/32/top-2/temp 0.1/K3, capture constants equal to E3c, boundary decay
0.996101); frozen assets 7/7 hashes + frozen v1 tasks sha `013f9f75d411f01f` unchanged; parent
hashes 23/23 unchanged; old lambda_ep = 1.0 refs 4/4 sha + expected values; leakage: fresh
fast-prefix audit 0/2,400 windows + 0/600 episode streams + 0 boundary violations, full prefix
verified against the read-only parent leakage audit (0/273,432 + 0/68,358 + 0 violations) and
**0** hits; probe (512 eval-only frozen-plan episodes [68,358, 68,870), 612 queries, gold-length
histogram 1:430 / 2:64 / 3:18, earlier occurrence available 1.000, 50% cross-chunk): overlap with
the full training prefix 0; no-state predictors overall in-chunk bigram 17.77% / unigram 12.11% /
marginal 12.70% (long 16.80 / 14.84 / 15.23; short 18.75 / 9.38 / 10.16) - all <= 25%;
analytic == built params for all 4 arms (7,066,922 / 7,066,922 / 6,786,816 / 7,574,800; added
280,106 / 280,106 / 0 / 787,984) and FLOPs/token 14,617,247 / 14,617,247 / 13,764,096 /
16,254,464 (+853,151 = +6.20% over plain, 34.26% of the dense parent's 2,490,368 plastic
FLOPs/token); init equality (capture == capture-off == p0 backbone bitwise; p0 == `m2 2l-p0`;
p1 == `m2 2l-p1`); gradient path C1 (keys/vals/occ/e/tau bitwise equal capture vs capture-off
per chunk; w2 zero in chunk 0, nonzero after the first boundary; w2 requires_grad False), C2
(fast-off engram gradients all zero and equal to fast-off + out_detach; slow readout tensors
require_grad False), C3 (slow-off gradients nonzero on w_k, w_v, cleanup, gate_mlp, w_out;
`slow_scale` None); language mechanism (captures at chunks [0, 1, 2, 3]; chunk 0: 98 effective
writes + 157 drops = 255 events, 8 allocs, 90 overwrites; chunk-0 read rows invalid and gate 0;
chunk-1 read gate 0.5004; boundary decay 0.996101; chunk-0 logits capture == capture-off ==
plain bitwise; chunk 1+ capture logits differ from capture-off (0.149 / 0.137 / 0.137),
slow_off and gate_off; stateoff == plain bitwise; fresh_no_read == full forward bitwise;
empty-bank engram == plain bitwise); objective (linearity over lambda in {0, 0.01, 0.1, 1.0};
lambda = 1 equals parent `p8.train_step_loss` loss and gradients with diff 0.0; episode gradient
flows at lambda = 0.01: max grad diff vs lambda = 0 is 0.0147); training fast path (`auto_skip`
loss and all parameter gradients bitwise equal to the full forward); bank fast path vs the
on-device sequential reference (loss diff 0.0, max grad diff 3.7e-9, keys/vals/occ bitwise
equal); training trajectory (2 AdamW steps finite/decreasing, capture vs capture-off parameters
diverge by 3.6e-3, capture parameters change). **30 CPU tests pass.**

**10.4 Rental bundle (full 140M arms; prepared, NOT run by the worker).**

`rental_e8_run.sh --device cuda` (default `--budget full`: 34,179 steps x 4,096 = 139,997,184
tokens per arm, warmup 500, val every 2,000 steps, resumable 250-step checkpoints, isolated
`snapshot-full` before any full training, sanity + probe + audit, smoke (step time/VRAM), val,
frozen 8k dev ruler eval for all 4 arms + 11 registered plugs, summarize) +
`build_e8_rental_bundle.sh` + `dist/e8_rental_bundle.tgz` (sha256 in
`dist/e8_rental_bundle.sha256`, README, PROJECT_INDEX). Data: unpack the read-only parent bundle
`dist/plastic_8k_2l.tgz` (frozen train.bin/val.bin/windows.json/episodes.npz/tasks.jsonl +
meta, all sha-verified by sanity/audit) into the same root as `e8_rental_bundle.tgz`, then
`bash rental_e8_run.sh`. Bundle validation evidence (`runs/plastic_8k_2l_e8/bundle_validation.json`,
CPU only, unpacked copy): bundle files 40, sanity `all_ok=True`, probe ok, audit `all_ok=True`
(parent 23/23, frozen 7/7, old refs ok), 30 CPU tests OK, `snapshot-full` wrote
`full_snapshot/snapshot_manifest.json` with the same module sha as the audited module, so full
training on the rented host will start only from the snapshot-verified code. VRAM: measured peak
385-656 MiB (8 GB GPU is ample). Wall time on the rented host: measure with the smoke stage the
runner runs first (`est_full_h` printed per arm); at 3050-laptop speed expect ~5 h per engram
arm (p0 ~0.3 h, p1 ~1.3 h), less on a host with a faster CPU (the bank event loop is CPU-bound).

**10.5 File-sha note (transparency).**

`audit_2l_e8.json` `own_files_sha256` records the final module sha (see the JSON), the config
mirror, the tests and this protocol *with* these post-run notes; the fast-run checkpoints were
produced by that final module (fast training and validation were re-run after the diagnostic
fix, and all 15 eval JSONs carry the final `ckpt.pt` sha256). The earlier on-device-implementation
fast run (kept gitignored under `runs/plastic_8k_2l_e8/fast_old_impl_archive/` and
`fast_train_prev_diag/` for transparency) gave the same endpoint numbers to <= 4 decimals (e.g.
`e8-capture` recall_far 8/232, lm_block BPB 2.27862, val NLL 5.789967).

