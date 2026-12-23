# 2-layer minimal-cortex 8k plastic pilot — pre-registered protocol addendum (card `t_247094ac`)

Parent protocol: `plastic_8k_protocol.md` (card `t_b68d52d0`, frozen 8k development ruler v1,
statistics convention). This addendum only describes the **minimal-cortex 2-layer** pilot.

Status: the design constants, budgets, bar and diagnostics below were fixed in
`plastic_8k_2l.py` **before any 2L training or evaluation**; the fast token budget was fixed
from the 4-step GPU smoke step-time measurement (`runs/plastic_8k_2l/smoke/`) **before** any
arm was trained or evaluated. The local **fast** budget (default, 2-min mode) was then run and
is reported in `plastic_8k_2l_results_fast.{json,md}`; it is labelled non-evidential by
construction. The **full** budget (~140M tokens) has NOT been run — nothing in the
pre-registered bar, thresholds or primary family was changed after seeing fast results
(additions after the fast run were reporting-only: a floor-aware MDE field and timing tables).
Do not tune on the 8k development ruler after seeing results.

## Role and scope (not scaling evidence)

This is a **mechanism / iteration harness**, not evidence about scaling. The 8k plastic
backbone is shrunk to **2 transformer blocks** so the integrated plastic mechanism can be
prototyped, wired, logged and smoke-trained quickly on a 4 GB RTX 3050 with fewer attention
shortcuts. **Do not compare its absolute numbers with the 6-layer 280M-token runs.**

## Model (from scratch; 8k tokenizer; ctx 256; vocab 8192)

Exact 8k `CortexLM` architecture with `n_layers = 2` instead of 6: pre-LN, learned absolute
positions, LayerNorm, GELU MLP, causal SDPA attention, tied embeddings, GPT-style init 0.02
and residual-projection re-init 0.02/sqrt(2L), `d_model` 384, 6 heads, `d_ff` 1536, ctx 256,
vocab 8192. No checkpoint is loaded; built from random init after `seed_all(20261224)`. The
backbone init stream is identical to `CortexLM(cfg)` for the same 2-layer config (asserted in
`tests/test_plastic_8k_2l.py`); plastic layers are registered after the backbone init. The
plastic block math is the unchanged frozen parent
`plastic_8k.FastWeightLayer` / `dual_trace_read` / `linear_memory` (bio: low-rank per-head
state, k-WTA 32/64 sparse non-negative keys, NMDA coincidence gate η = σ(a·(q·k)+b), dual
timescales λ_f 0.9 / λ_s 0.99 + CaMKII tag λ_tag 0.995, excitatory softplus values, divisive
per-head normalisers, zero state init; generic: single learnable per-head decay λ_h and write
strength β_h, dense signed L2 keys, signed linear values, count normaliser).

### Placement fix (≤ 3 structural layouts; 2 used)

The 6-layer pilot put plastic after blocks 1 and 4; with only 2 blocks that placement is
degenerate, so two layouts are pre-registered:

- **fill** — plastic side-path AFTER BOTH blocks: `attn → plastic → attn → plastic`
  (registered in the parent `PlasticLM.plastic` dict, keys `"0"`, `"1"`).
- **replace** — block 1's attention sublayer REPLACED by the plastic block
  (`attn → plastic`; block 0 is a normal attention block; MLPs + residuals kept in both
  blocks; the plastic block is a `HybridBlock2L` with its own LayerNorm and residual add).

### Arms (identical data / 8k tokenizer / seed 20261224 / data order / budget)

| arm | layout | kind | d_ff | plastic layers | params | added | FLOPs/token (T=256) |
|---|---|---|---|---|---|---|---|
| `2l-p0` | plain | none | 1536 | 0 | 6,786,816 | 0 | 13.76M |
| `2l-p0b` | plain | none | 2049 | 0 | 7,574,784 | 0 | 15.34M |
| `2l-p1` (**primary**) | fill | bio | 1536 | after blocks 0,1 | 7,574,800 | 787,984 | 16.25M |
| `2l-p2` | fill | generic | 1536 | after blocks 0,1 | 7,574,800 | 787,984 | 15.93M |
| `2l-p1-replace` | replace | bio | 1536 | in block 1 (replaces attention) | 6,590,216 | 393,992 | 13.63M |
| `2l-p2-replace` | replace | generic | 1536 | in block 1 (replaces attention) | 6,590,216 | 393,992 | 13.47M |

`2l-p0b` (d_ff 2049) is included because the fill arms add 787,984 params (11.6 % over
`2l-p0`) and is parameter-matched within ±16 params (< 0.0003 %) — it rules out a
parameter-count explanation for the fill layout. The replace arms have **fewer** parameters
than `2l-p0` (−2.9 %), so any gain there is not a parameter-count effect either. Exact
analytic breakdowns are in `configs/plastic_8k_2l.json` and asserted against built models in
tests.

## Budgets (`--budget fast|full`; `fast` is the DEFAULT)

Default **fast** mode was requested by the user to make each arm's training stage complete in
≈ 2 minutes on the local RTX 3050 (train stage ≤ 120 s including startup). Step times were
measured first with a 4-step GPU smoke (`runs/plastic_8k_2l/smoke/smoke_*.json`, 4 GB
RTX 3050):

| arm | steady step s | peak VRAM MB | 300 steps train s (measured) | 34,179 steps local 3050 est. |
|---|---|---|---|---|
| 2l-p0 | 0.059 | 404 | 20.1 | ≈ 0.56 h |
| 2l-p0b | 0.057 | 428 | 25.2 | ≈ 0.54 h |
| 2l-p1 | 0.326 | 686 | 101.2 | ≈ 3.09 h |
| 2l-p2 | 0.256 | 595 | 77.7 | ≈ 2.43 h |
| 2l-p1-replace | 0.182 | 479 | 57.7 | ≈ 1.73 h |
| 2l-p2-replace | 0.144 | 446 | 45.9 | ≈ 1.37 h |

- **fast (DEFAULT)**: `300 steps × 4,096 tokens/step = 1,228,800 tokens` (0.162 tok/param
  for the 7.57M fill arms, 0.181 for `2l-p0`), warmup 30 steps then cosine to 5e-5. The
  slowest arm (`2l-p1`) measured 101.2 s train — under the 120 s limit. The budget is
  identical across all arms (same tokens/step/seed/data order). Note: the user's rough
  estimate of 1,000–2,000 steps assumed a ~0.05 s/step step; measured plastic-layer Python /
  kernel-launch overhead makes `2l-p1` 3–5× slower than plain arms (0.326 vs 0.059 s/step),
  so the fixed 300-step budget is the largest round budget whose slowest arm trains in
  ≤ 120 s. The budget was fixed from the smoke measurement before any arm was evaluated.
- **full**: `34,179 steps × 4,096 tokens/step = 139,997,184 tokens` (~140M = 20.6 tok/param
  for `2l-p0`, 18.5 tok/param for the 7.57M fill arms), warmup 500 steps then cosine to 5e-5.
  Selectable with `--budget full`; artifacts go to `runs/plastic_8k_2l/full/`.

**Tradeoff label (pre-registered):** fast mode (~1.23M tokens, ~0.16–0.18 tok/param) is a
**plumbing / mechanism smoke pilot — far below Chinchilla (~140M tokens for 7.57M) and
underpowered**; its accuracy and nulls are NOT semantic evidence. What it validates: gradient
flow and gate engagement (gates/weight norms logged every 25 steps), loss decrease,
architecture/placement wiring, streaming-state correctness, and a fast directional
`p1`-vs-`p0`/`p2` look. Its summarize verdict is forced to
`FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE` (with `scientific_verdict_if_full_budget` reported
alongside). A positive/interesting fast signal ⇒ re-run with `--budget full`.

## Training data, episodes and optimisation (identical for all arms)

- **Data**: `corpus_v2/v2_8k/train.bin` ONLY via the frozen parent deterministic plan
  `runs/gs8k_dev/windows.json` (8 NTP windows of 256 tokens/step) and
  `runs/gs8k_dev/episodes.npz` (**literal-only** masked-recall plan, 2 × 1,024-token episodes
  per step). **Episode choice (pre-registered): the frozen parent literal plan is reused
  verbatim — 100 % literal masked recall, NO paraphrase/abstract mixture from the episode
  extension card**, identical for every arm; no per-arm mixing. The 2L budgets are prefixes of
  the same frozen plan (300 / 34,179 steps ≤ 68,359 parent steps). No frozen v1/v2 books,
  tasks, templates or role glyphs are used; the frozen v2 task file is never opened.
- **Leakage audit**: `plastic_8k_2l.py leakage` re-checks every window and episode stream of
  both budget prefixes against the 29 dev books' 16-token shingles
  (`runs/plastic_8k_2l/leakage_2l.json`): fast prefix 0/2,400 windows + 0/600 episodes; full
  prefix 0/273,432 windows + 0/68,358 episodes; 0 boundary violations.
- **Loss**: `CE_ntp + 1.0 · CE_episodes` (same as parent), bf16 autocast on CUDA, float32
  plastic math, streaming state carried across the 4 episode chunks with gradients (BPTT),
  detached between windows/episodes.
- **Optimisation**: AdamW, lr 5e-4 → 5e-5 cosine after linear warmup, betas (0.9, 0.95),
  weight_decay 0.1, grad clip 1.0. Warmup: 500 steps for `full`; **30 steps for `fast`**
  (10 % of the 300-step budget — a 500-step warmup cannot fit inside 300 steps); a custom
  `--max-steps` run uses `min(budget_warmup, target//10)`. Identical across arms within a
  budget. No pretrained init, no anchor, no replay.
- **Val**: separate stage on the fixed 960-window `val.bin` grid (`plastic_8k_2l.py val`);
  `fast` logs val only at the end (no mid-training val, keeps train ≤ 120 s); `full` also
  logs val every 2,000 steps. Val is reported, never used for selection or rollback.
- **Checkpoints**: `full` saves a resumable checkpoint every 1,000 steps and supports
  `--resume` / `--max-seconds` chunking (≤ 3 min GPU slices locally); `fast` saves at the end.
  All arms are evaluated at the final checkpoint.
- **Logging**: every 25 steps (and step 1 / last) the train log records loss, `CE_ntp`,
  `CE_episode`, lr, tokens/s, elapsed s, per-layer plastic stats (gate η mean/std, slow gate,
  tag, `‖S^f‖`, `‖S^s‖`, normalisers, key mass, v mean, readout RMS) and weight norms
  (Frobenius norm of every Linear/LayerNorm/Embedding + gate/scale scalars). Train seconds,
  tokens/s and eval seconds are reported per arm.

## Ruler (frozen 8k development ruler v1, unchanged; eval-only)

`general_semantics_8k_dev_tasks.jsonl` (696 tasks, sha
`013f9f75d411f01fb5218759ef5675bc351937d7bbd8359751aa841fc98c408c`): `cloze_open` 174,
`cloze_mc` 174, **`recall_far` 232 (primary)**, `recall_near` 87 (no-harm),
`lm_block` 29 (BPB, no-harm; streaming). No family or task was changed; ruler v2
(`recall_para`/`recall_role`) is untouched and never opened by this card.

Eval-time plug-ins (same trained checkpoint, no retraining): `gateoff`, `gate1`, `stateoff`,
`randomwrite` for `2l-p1` / `2l-p1-replace`; `stateoff`, `randomwrite` for `2l-p2` /
`2l-p2-replace`.

### Pre-registered hypotheses and falsification (2L-specific)

- **H1 (fill)**: `2l-p1` beats **both** `2l-p0` and `2l-p2` on `recall_far` span-exact top-1:
  for each comparison, the paired book-cluster bootstrap 95 % CI excludes 0 in the improving
  direction **and** the task-level bootstrap 95 % CI excludes 0 **and** the exact two-sided
  McNemar p < .05 after Holm correction over the pre-registered primary family (m = 6):
  `{2l-p1 − 2l-p0, 2l-p1 − 2l-p2, 2l-p1-replace − 2l-p0, 2l-p1-replace − 2l-p2-replace,
  2l-p2 − 2l-p0, 2l-p0b − 2l-p0}`. Supporting: `recall_far` NLL/token difference vs both
  `2l-p0` and `2l-p2` with cluster CI upper bound < 0.
- **H1r (replace)**: `2l-p1-replace` beats **both** `2l-p0` and `2l-p2-replace` by the same
  criterion (its parameter count is already below `2l-p0`).
- **No harm** (required with either gain): for each bio arm vs `2l-p0`, none of
  `cloze_open`, `cloze_mc`, `recall_near` top-1 may have a book-cluster CI entirely below 0
  with Holm-adjusted (m = 5 per family: `2l-p0b, 2l-p1, 2l-p2, 2l-p1-replace, 2l-p2-replace`
  vs `2l-p0`) McNemar p < .05, and the `lm_block` BPB block-bootstrap CI lower bound of
  `BPB(bio) − BPB(2l-p0)` must not be > 0.
- **Mechanism requirement**: a bio arm clears the bar only if its gate/openness diagnostics
  classify it **`ENGAGED_WITH_STATE_USE`**, i.e. at least one of the `stateoff` / `gateoff`
  plug-in controls shows a loss of the learned model on `recall_far` (top-1 cluster CI > 0 or
  NLL/token cluster CI < 0). Otherwise the result is NULL even if the primary tests clear.
- **Gate/openness diagnostics** (reported for every plastic arm; pre-registered classes):
  training gate openness `g` = mean over plastic layers of the tail mean of gate η from the
  train log (last 25 % of logged steps):
  - `NOT_ENGAGED_GATES_CLOSED`: `g < 0.05` — gates never open, mechanism not engaged;
  - `GATES_SATURATED_NO_SELECTIVITY`: `g > 0.95` — gate saturated, coincidence selectivity
    lost;
  - `ENGAGED_WITH_STATE_USE`: a state/gate plug-in shows a significant loss (above);
  - `ENGAGED_NO_GAIN_CAPACITY_OR_UNDERPOWERED`: gates open (0.05 ≤ g ≤ 0.95) but no gain and
    no state use — mechanism engaged but capacity-limited or budget-underpowered;
  - `INSUFFICIENT_EVIDENCE_NO_PLUGS` (no plug-in evals) / `GENERIC_ABLATION_NO_BIOLOGICAL_GATE`
    (for `2l-p2` / `2l-p2-replace`, where β/λ replace the gate).
- **MDE / power**: MDE is reported at the observed `2l-p0` and `2l-p0b` rates with the
  pre-registered formula `2.8·sqrt(2p(1−p)/n)` pp. If `2l-p0` is near floor (`p0 < 0.05`, or
  0.000 as expected at the fast budget) the normal-approx MDE degenerates and the exact
  McNemar floor is reported instead (Holm m=6 needs ≥ 8 net discordant gains with zero losses
  = 3.45 pp on n = 232); such a result is labelled underpowered. Discordant counts and
  per-book counts are in the results JSON.
- **Verdicts**: `full` budget → `PILOT_POSITIVE_PENDING_REPLICATION` if H1 or H1r clears
  (including no-harm and mechanism), else `HARM` if a bio arm harms a family, else `NULL`.
  Single seed 20261224 — any positive must replicate at seed 20261225 with this frozen
  protocol/code before any claim; honest negatives are accepted. `fast` budget → verdict is
  always `FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE`, with the same statistics and
  `scientific_verdict_if_full_budget` reported directionally only.

## Rental plan (full budget only; do not run the full budget locally on 4 GB)

`rental_plastic_2l_run.sh` on a rented ≥ 24 GB GPU: 6 full-budget runs (139,997,184 tokens
each) + 6 vals + 6 arm evals + 12 plug-in evals + summarize, fully resumable. From the
measured 3050 step times (table above) a 4090 should be dominated by the same Python /
kernel-launch overhead in the plastic layers: expect roughly plain arms ~5–8 min each, fill
plastic arms ~25–35 min each (`2l-p1` slowest), replace arms ~12–20 min each → **≈ 1.5–2.2 h
total including evals ≈ US$0.8–2.0** at US$0.5–0.9/h; suggested cap 3 h. The 5–10 min/arm
estimate in the task body holds only for plain arms; plastic-layer overhead dominates at 2
layers too. Locally the full budget is ≈ 9.7 h total chunked at ≤ 3 min
(`--max-seconds 150 --resume`).

## Local build/smoke/tests done on this card (nothing full-budget run)

- `tests/test_plastic_8k_2l.py` (20 CPU tests): exact analytic/built param counts, skeleton
  == `CortexLM` init, fill == `p8.PlasticLM`, bio/generic init identity, replace block
  structure + gateoff reference, budget/lr constants, frozen-plan prefix fit, tiny training
  with gate gradients, tiny streaming eval on all 5 families + plugs, tiny sanity loss
  decrease, synthetic summarize wiring (POSITIVE/NULL/HARM, fast vs full labels, gate
  classes), config mirror, frozen ruler sha untouched.
- tiny sanity (`plastic_8k_2l.py sanity`, 2-layer d 64): loss 9.01 → 7.40–7.45 all 6 arms,
  gate/scale gradients non-zero in every plastic layer.
- 4-step GPU smoke per arm (RTX 3050 4 GB; ≤ 3 min/arm): table above; peak VRAM 404–686 MB
  (well under 1 GB); finite losses.
- fast-budget local run (default config, 300 steps): train 20.1–101.2 s/arm (all ≤ 120 s),
  val 1.0–3.2 s, frozen-ruler eval 11.6–64.6 s/arm, 12 plug-in evals. Observed (non-evidential):
  all arms 0/232 `recall_far` (floor), `cloze_mc` 21–26 %, `cloze_open`/`recall_near` 0 %,
  `lm_block` BPB 2.619–2.631, val NLL 6.695–6.725; gates open (tail mean η ≈ 0.286–0.290 for
  bio arms, slow gate ≈ 0.276, state norms non-zero) but plug-in differences ≈ 0 →
  `ENGAGED_NO_GAIN_CAPACITY_OR_UNDERPOWERED`, exactly the expected 2-min smoke outcome; not
  semantic evidence.
