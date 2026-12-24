# E2b — sparse high-d bio key geometry (d_k 512/256, k-WTA 16) in the 2L/8k plastic language pilot — pre-registered protocol addendum (card `t_f70a94e0`)

Parents: `plastic_8k_2l_protocol.md` (card `t_247094ac`, 2-layer minimal-cortex 8k plastic
pilot: arms, literal-episode objective, budgets, frozen ruler v1, statistics convention),
`plastic_8k_protocol.md` (card `t_b68d52d0`), `oracle_memory_ceiling_protocol.md`
(card `t_d0b7cb05`, E1) and `pattern_separation_completion_protocol.md` section 5
(card `t_dfc29030`, E2 synthetic verdict + fast 2L/8k oracle port). This addendum only
describes **E2b**: the E2 winning key geometry tested **where memory is required** — the
2L/8k plastic language pilot (literal masked-recall episodes + NTP, frozen 8k dev ruler v1).

Status: every constant, arm, budget, primary comparison, bar and verdict rule below is fixed
in `plastic_8k_2l_e2.py` + `configs/plastic_8k_2l_e2.json` **before any fast or mid training
or evaluation**. Parent modules `plastic_8k_2l.py`, `plastic_8k.py`,
`oracle_memory_ceiling.py`, `oracle_memory_ceiling_e2.py`, `pattern_separation_completion.py`
and old arms/checkpoints are **not modified**; E2b lives in a new add-on module with isolated
artifacts under `runs/plastic_8k_2l_e2/`. Local only: no rental, no push, no subagents, no
website/doc edits outside README/readme_copy/PROJECT_INDEX sync; frozen v1 ruler is read
only and the frozen v2 task file is never opened.

## 1. Why E2b

E2 synthetic verdict (`pattern_separation_completion_results.md`, commit `6244b73`): the
parent bio k-WTA(32/64) key codes sit at the pigeonhole overlap floor (pairwise code cosine
0.496 at ρ=0 vs floor 0.484; 0.653 at ρ=0.4) and complete stored patterns at **0.0%
full-pattern exact** at the pre-registered operating point (ρ=0.4, cue mask 0.25, N=32).
Sparse high-d codes separate and complete: `sparse_highd_512_16` (d_k 512, k 16, k/d 0.03125)
cos 0.039 at ρ=0 and completion 41.2% (+13.1 pp with the K=3 completion readout); `256_16`
0.070 / 11.2%; generic Δ-rule 18.1% (all Holm m=3 p ≤ 8e-6; controls at chance).

The E2 fast port (`oracle-2l-p1-e2-d512k16` in the E1 oracle-copy task) was at the floor
(dev oracle 9/348 vs none 5/348, P3 Holm .375) and is uninformative because (a) the E1 fast
budget is below the floor of detectability (E1 fast was at the floor while E1 mid reached
94.5–95.7%) and (b) the E1 oracle task supplies the answer in context, so plastic key
geometry is not needed to solve it (E1 mid: copy is attention-driven, plug-ins change
top-1 ≤ 1 task). E2b therefore tests the same winning key geometry in the 2L/8k **language
pilot** where the mechanism must retrieve from its streaming plastic state across a 256-token
recall span (literal masked-recall episodes, primary ruler family `recall_far`).

## 2. Model and arms (≤ 3 new arms; reused parent references read-only)

Same 2-layer minimal-cortex 8k backbone as `plastic_8k_2l.py` (d_model 384, 4 plastic heads,
dv 64, ctx 256, vocab 8192, d_ff 1536 unless stated, learned abs positions, tied embeddings,
from scratch, seed 20261224, backbone init stream identical to the parent skeleton — asserted
in tests). Fill layout only (`attn → plastic → attn → plastic`, plastic after blocks 0 and 1,
**parent `plastic_8k.FastWeightLayer` bio math unchanged** except the two pre-registered key
geometry constants):

| arm | status | layout | kind | d_ff | d_k | k-WTA | k/d | d_v | heads | params | added | vs parent |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `2l-p0` | parent ref | plain | none | 1536 | — | — | — | — | — | 6,786,816 | 0 | — |
| `2l-p0b` | parent ref | plain | none | 2049 | — | — | — | — | — | 7,574,784 | 0 | params ≈ `2l-p1` |
| `2l-p0-wide` | **NEW (plain control)** | plain | none | 3841 | — | — | — | — | — | 10,327,296 | 0 | param-matched to `2l-p1-e2-d512k16` (−16 params, 0.0002%) |
| `2l-p1` | **parent ref (matched parent bio)** | fill | bio | 1536 | 64 | 32 | 0.500 | 64 | 4 | 7,574,800 | 787,984 | parent primary arm |
| `2l-p1-e2-d256k16` | **NEW (secondary geometry)** | fill | bio | 1536 | 256 | 16 | 0.0625 | 64 | 4 | 8,754,448 | 1,967,632 | d_k 4×, k-WTA 16 |
| `2l-p1-e2-d512k16` | **NEW (primary E2 winner)** | fill | bio | 1536 | 512 | 16 | 0.03125 | 64 | 4 | 10,327,312 | 3,540,496 | d_k 8×, k-WTA 16 |

Only the two key-geometry constants change in the bio `FastWeightLayer`:
`plastic_dk` 64→512 (or 256) and `plastic_kwta` 32→16; `plastic_dv` 64, `plastic_heads` 4,
learned `w_q`/`w_k`/`w_v`/`w_o`, softplus → top-k (k-WTA) → L2-normalize key ops, NMDA
coincidence gate η = σ(a·(q·k^\*)+b), dual trace λ_f 0.9 / λ_s 0.99 + CaMKII tag,
excitatory softplus values, divisive normalizers, zero state init are the unchanged parent
code. The E2 K=3 completion readout is **not** ported (no streaming form in `FastWeightLayer`).

Why `2l-p0-wide`: d_k 512 grows `w_q`/`w_k` 8× per plastic layer (+2,752,512 params, +36.3%,
10.33M vs 7.57M). `2l-p0-wide` is a plain 2-layer arm with `d_ff = 3841` solved to the
parameter envelope of the d512 arm (10,327,296 = d512 − 16 params; asserted in tests), so a
d512 gain over it cannot be a parameter-count effect; conversely a `2l-p1-e2-d512k16` gain
over `2l-p1` with no gain over `2l-p0-wide` is attributed to extra capacity, not geometry.
`2l-p0b` (7.57M plain) is the reused parent reference for the 7.57M envelope and for the
`2l-p1`/`2l-p0b` parent-envelope comparison. `2l-p1` is the matched parent bio arm
(identical data/order/seed/budget/layout, only d_k/k-WTA differ).

## 3. Data, objective, budgets and isolation (identical for all arms)

- **Data**: `corpus_v2/v2_8k/train.bin` ONLY, via the frozen parent literal-episode plan
  `runs/gs8k_dev/windows.json` (8 NTP windows of 256 tokens/step) + `runs/gs8k_dev/episodes.npz`
  (2 × 1,024-token literal masked-recall episodes/step; 100% literal, no paraphrase/abstract
  mixture). Same frozen-plan prefix convention as parent 2L: step `s` uses the `s`-th plan
  row. No frozen v1/v2 books/tasks/templates are used; the frozen v2 task file is never
  opened.
- **Loss/optimisation**: `CE_ntp + 1.0 · CE_episodes`, streaming plastic state carried
  across the 4 episode chunks with gradients (BPTT), detached between steps; AdamW lr 5e-4 →
  5e-5 cosine after linear warmup, betas (0.9, 0.95), weight_decay 0.1, grad clip 1.0, bf16
  autocast on CUDA, float32 plastic math; same loss on every arm. Identical lr schedule per
  budget across arms.
- **fast** (pre-registered, 300 steps × 4,096 = 1,228,800 tokens, warmup 30): plumbing/sanity
  + directional smoke only; label `FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE`. New arms are
  trained and evaluated at fast; `2l-p0`, `2l-p0b`, `2l-p1` fast evaluations are **reused
  read-only** from the parent fast run (`runs/plastic_8k_2l/fast/evals/`, same seed/plan/
  budget) — parent fast checkpoints/evals are not retrained or rewritten.
- **exploratory mid** (**NOT pre-registered**, 4,883 steps × 4,096 = 20,000,768 tokens,
  warmup 300, log_every 50, ckpt_every 250, val_every 1000): label
  `EXPLORATORY_MID_NOT_PREREGISTERED`; 2.00 tok/param for `2l-p1-e2-d512k16`, 1.94 for
  `2l-p1`, 2.28 for `2l-p1-e2-d256k16`, 1.94 for `2l-p0-wide`; still far below the ~140M
  full budget (18.5–20.6 tok/param) — directional probe only. The mid run is added **only
  in an isolated snapshot** `runs/plastic_8k_2l_e2/exploratory_mid_snapshot/` created before
  any mid training: `plastic_8k_2l_e2.py` code copy, protocol, config, `snapshot_manifest.json`
  with sha256 of module/protocol/config/train.bin/windows/episodes/frozen ruler + budget
  constants + label. Mid training refuses to start unless the snapshot manifest exists and
  the current module sha matches the snapshot code sha.
- **Chunking**: local training runs in ≤ 150 s slices with `--resume` (≤ 3 min GPU cap on
  the 4 GB RTX 3050), eval/val separate stages. No full 140M/280M budget, no rental.
- **Mid arm set (pre-registered)**: primary = `2l-p1-e2-d512k16` (new), `2l-p1` (matched
  parent bio, trained in the same isolated snapshot with the same plan/budget) and
  `2l-p0-wide` (parameter-matched plain control). `2l-p1-e2-d256k16` is run at fast; at mid
  it is **optional secondary** (only if the primary three complete with wall-clock to spare;
  if run it also needs `2l-p0b` mid? no — its plain references are `2l-p0b`/`2l-p0-wide`;
  reported exploratory, never in the primary family).
- **Leakage / 0-hit audit**: `plastic_8k_2l_e2.py leakage` re-checks the fast prefix
  (2,400 windows + 600 episode streams) and the exploratory mid prefix (39,064 windows +
  9,766 episode streams) of the frozen literal plan against the 29 dev books' 16-token
  shingles: require 0 held-out-shingle hits and 0 boundary violations. Frozen 8k dev ruler
  v1 task file sha (`013f9f75…`) is re-asserted unchanged.

## 4. Evaluation (frozen 8k development ruler v1; eval-only)

`general_semantics_8k_dev_tasks.jsonl` (696 tasks, sha
`013f9f75d411f01fb5218759ef5675bc351937d7bbd8359751aa841fc98c408c`): `cloze_open` 174,
`cloze_mc` 174, **`recall_far` 232 (primary)**, `recall_near` 87 (no-harm), `lm_block` 29
(BPB, no-harm; streaming). Same eval code path as parent (`p8.StreamScorer` / `eval_family`),
same task/book cluster bootstrap CIs (`stats_conventions.paired_primary_test`, book-cluster +
task bootstrap 95% CI), exact two-sided McNemar p, Holm adjustment, and the same `lm_block`
BPB block-bootstrap paired test (`byte_per_token` from dev meta).

Eval-time plug-ins (same trained checkpoint, no retraining; parent harness supports them):
`gateoff`, `gate1`, `stateoff`, `randomwrite` for bio arms (`2l-p1`, `2l-p1-e2-d512k16`,
`2l-p1-e2-d256k16`); none registered for plain arms. Training gate/openness diagnostics and
mechanism classification are the parent `plastic_8k_2l._gate_summary` /
`classify_mechanism` (reported for every plastic arm).

Optional post-hoc gate-selectivity probe (if wall-clock allows, diagnostic only): the parent
`posthoc_gate_selectivity_2l_gate.py` method applied to the mid `2l-p1-e2-d512k16` and
`2l-p1` checkpoints — `recall_far` prompts under true / wrong_book / shuffled / random_ids
contexts, mean gate η per head (+ last position), Δ(true − control) with 29-book cluster
bootstrap CIs. Never part of the primary bar.

## 5. Pre-registered primary endpoint and falsification

**Primary endpoint**: frozen ruler v1 `recall_far` span-exact top-1 (n = 232), evaluated at
the exploratory mid checkpoint for the primary mid arm `2l-p1-e2-d512k16`.

**Primary confirmatory family (Holm m = 2, two-sided)**:
1. `2l-p1-e2-d512k16 − 2l-p1` (isolates the E2 key geometry at matched layout/objective),
2. `2l-p1-e2-d512k16 − 2l-p0-wide` (isolates the key geometry beyond extra parameter
   capacity).

A comparison is **cleared** only if all hold: diff > 0 **and** paired 29-book cluster
bootstrap 95% CI excludes 0 in the improving direction **and** task-level paired bootstrap
95% CI excludes 0 **and** exact two-sided McNemar p < .05 after Holm over the m = 2 family.

**No-harm requirement (required with any gain)**: vs matched parent `2l-p1`, none of
`cloze_open`, `cloze_mc`, `recall_near` top-1 may have a book-cluster CI entirely below 0
with Holm-adjusted (m = number of new bio arms tested in the family; m = 1 for d512 primary
at mid) McNemar p < .05, and the `lm_block` BPB block-bootstrap CI lower bound of
`BPB(d512) − BPB(2l-p1)` must not be > 0.

**Secondary / exploratory (reported, not confirmatory)**: `2l-p1-e2-d256k16 − 2l-p1`
(and vs `2l-p0-wide`), `2l-p1-e2-d512k16 − 2l-p0b` (if p0b mid exists),
`2l-p0-wide − 2l-p1` (capacity-only control), NLL/token differences for the primary
comparisons, plug-in controls, gate diagnostics, LP/BPB no-harm for all new arms, and a
diagnostic comparison of ruler v1 `recall_far` / `lm_block` BPB against the E2 oracle fast
port `oracle-2l-p1-e2-d512k16` (fast, different objective/data; exact McNemar + Holm over
the 2-arm reference family, labelled non-comparable cross-objective diagnostic only).

**Fast label**: fast results are always `FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE`; their
`recall_far` floor is expected (parent fast 0/232 all arms) and not evidence for/against E2.
The falsification decision is read only at exploratory mid.

**Mid decision rule (pre-registered; exploratory, NOT pre-registered evidence)**:
- `SPARSE_KEY_GEOMETRY_SUPPORTED_IN_LANGUAGE_CANDIDATE_FOR_E3` — both primary comparisons
  cleared and no-harm passes → record as candidate for E3 (single seed, exploratory mid,
  needs replication at the full ~140M budget / seed 20261225 before any scale-up or 6L port;
  do **not** port to 6L on this result alone).
- `HARM` — any new bio arm harms `cloze_open`/`cloze_mc`/`recall_near` or `lm_block` BPB vs
  `2l-p1` by the no-harm rule.
- `AT_FLOOR_OR_UNINFORMATIVE` — no primary gain cleared and parent `2l-p1` `recall_far`
  top-1 < 5% (endpoint near/at floor: normal-approx MDE degenerates; report exact McNemar
  min-discordant floor and do **not** call this evidence against E2).
- `NULL_NO_GAIN_AT_MID` — no primary gain cleared and parent `2l-p1` `recall_far` ≥ 5%
  (endpoint measurable): record attribution — parameters (`2l-p0-wide` vs `2l-p1` gap),
  geometry (`d512` vs `2l-p1`), delivery (plug-ins, gate diagnostics/selectivity), capacity;
  do not port to 6L.

If primary d512 comparisons clear at mid → candidate for E3 (replicate/scale before 6L). If
no gain → record why (params/geometry/delivery) as above. Mid is exploratory and
single-seed; honest nulls/uninformative results are acceptable.

## 6. Post-run notes (added AFTER fast + mid runs; NOT part of the pre-registration)

All sections 1–6 above were fixed before any fast/mid training or evaluation. Mid snapshot
`runs/plastic_8k_2l_e2/exploratory_mid_snapshot/snapshot_manifest.json` hashed this protocol
at its pre-run state (module sha `f54d41bb0c0f` at snapshot time; the module was not edited
after the snapshot). Observations:

- **Fast (300 steps, 1,228,800 tokens; `FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE`)**: new arms
  all at the `recall_far` floor (0/232 all arms; `cloze_mc` 23.6% d512 / 23.0% d256 / 23.0%
  p0-wide; `lm_block` BPB 2.6231 / 2.6223 / 2.6058; parent refs 0/232, BPB 2.6274 p1 /
  2.6250 p0b / 2.6311 p0). No-harm vs `2l-p1` passes; primary comparisons not cleared;
  reading `AT_FLOOR_OR_UNINFORMATIVE` (expected at fast).
- **Exploratory mid (4,883 steps, 20,000,768 tokens; `EXPLORATORY_MID_NOT_PREREGISTERED`)**:
  primary arms `2l-p1-e2-d512k16` 0/232, `2l-p1` 0/232, `2l-p0-wide` 2/232 (0.86%) on
  `recall_far`; `recall_near` 0/87, 0/87, 1/87; `cloze_open` 0/174 all; `cloze_mc` 57/174
  (32.8%) d512 vs 63/174 (36.2%) p1 (diff −3.45 pp, CI [−8.62, +1.72], Holm p .263, no
  harm) vs 61/174 p0-wide; `lm_block` BPB 2.3550 d512, 2.3596 p1, 2.3018 p0-wide; val NLL
  5.8335 / 5.8565 / 5.8688. Primary comparisons not cleared (d512−p1 0.00 pp, McNemar p 1;
  d512−p0-wide −0.86 pp, Holm p 1); no-harm passes → **reading `AT_FLOOR_OR_UNINFORMATIVE`
  (floor-aware MDE: Holm m=2 needs ≥ 7 net discordant gains = 3.02 pp; parent `2l-p1` 0/232
  so the endpoint is at the floor → NOT evidence against E2)**. Do not port to 6L; not an E3
  candidate from this run.
- **Optional mid d256 not run**: the primary endpoint is at floor and `2l-p1-e2-d256k16` was
  already evaluated at fast (0/232 floor); no pre-registered decision depends on it.
- **Plug-ins / state use at mid**: `recall_far` top-1 diff is 0/232 for every plug (floor).
  NLL/BPB: `gateoff` hurts both arms (d512 NLL 8.554 vs 8.099; BPB 2.438 vs 2.355) and
  `randomwrite` hurts d512 NLL (8.206 vs 8.099) → gates/writes are used; but `stateoff`
  slightly **improves** NLL/BPB in both arms (d512 7.582 / 2.293 vs 8.099 / 2.355; p1 7.576 /
  2.299 vs 8.101 / 2.360) → within-chunk plasticity helps, carried cross-chunk streaming
  state is not yet useful and adds noise at this budget. Gate η tail mean 0.264 (d512) vs
  0.301 (p1); parent mechanism class `ENGAGED_WITH_STATE_USE`.
- **Post-hoc gate-selectivity probe** (`posthoc_gate_selectivity_2l_e2.py`, 116 recall_far
  tasks × true/wrong_book/shuffled/random_ids, 29-book CIs; `plastic_8k_2l_e2_gate_selectivity_results_mid.md`):
  no content selectivity in either arm — wrong_book Δ ~1e-4–1e-3 with all 8 per-head CIs
  including 0 in both arms; shuffled likewise (only 2/8 parent-head CIs exclude 0, opposite
  signs); random_ids moves gates with mixed signs (input-statistics effect).
- **Diagnostic vs E2 oracle fast port**: cross-objective only — ruler `recall_far` 0/232
  both; `lm_block` BPB 2.355 (d512 mid) vs 2.580 (oracle fast port), i.e. the language-pilot
  objective reaches much better BPB but still 0 recall at this budget.


## 7. Deliverables and commands

`plastic_8k_2l_e2.py` (`snapshot-mid`, `leakage`, `train`, `val`, `eval`, `summarize`,
`smoke`, `sanity`, `layout`), `configs/plastic_8k_2l_e2.json`,
`tests/test_plastic_8k_2l_e2.py`, `local_plastic_8k_2l_e2_run.sh` (chunked ≤150 s runner,
resumable), this protocol, results `plastic_8k_2l_e2_results_fast.{json,md}` and
`plastic_8k_2l_e2_results_mid.{json,md}` (if mid run), artifacts under
`runs/plastic_8k_2l_e2/` (smoke, sanity, leakage, fast/, exploratory_mid_snapshot/),
optional `posthoc_gate_selectivity_2l_e2.py` + its JSON if run, README / readme_copy /
PROJECT_INDEX sync, local commit of only E2b files. (Run done: gate-selectivity JSONs under
`runs/plastic_8k_2l_e2/gate_selectivity/` and summary
`plastic_8k_2l_e2_gate_selectivity_results_mid.md`.)
