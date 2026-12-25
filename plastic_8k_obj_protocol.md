# 6L/8k objective repair — NTP-only and episode-loss-weight ablation — pre-registered protocol (card `t_14581379`)

Parents: `plastic_8k_protocol.md` + `plastic_8k.py` (card `t_b68d52d0`, full 280M-token 6L/8k
pilot, results `_archive/remote_plastic_8k_20261225/{plastic_8k_results.md,runs/plastic_8k/…}`
at commits `dcad941`/`63efa46`/`1fa89f1`). This card repairs the **objective** of the 6L/8k
pilot before any language-scale mechanism claim. Parent module, arms, checkpoints, results,
frozen assets, frozen 8k dev ruler v1 and the 16k suites v1/v2 are **not modified**; the
objective variants live in a new isolated module `plastic_8k_obj.py` importing `plastic_8k.py`
read-only. Local build/tests/short smoke only; the four full 280M-token arms run on a rented
RTX 4090 via a validated bundle/runner (`dist/obj_rental_bundle.tgz` + `rental_obj_run.sh`).
No push, no rent by the worker, no subagents, no website/docs edits outside README /
readme_copy / PROJECT_INDEX sync.

Status: every constant, arm, loss, budget, endpoint, band, decision rule and audit check below
is fixed in `plastic_8k_obj.py` + `configs/plastic_8k_obj.json` **before any full-budget arm
is trained** (only local CPU unit tests, a tiny-model CPU sanity check and a short non-evidential
GPU smoke have run; see §10 written after the smoke).

## 1. The confound being repaired

The parent full 280M-token 6L/8k pilot was `NULL` (p0 / p0b / p1 / p2 all 11–12/232
`recall_far`; p1 vs p0 +0.43 pp, Holm p = 1), and its language baseline was compromised:

- parent `p0`: `lm_block` BPB **2.09935**, val NLL **5.288773** (val BPB 2.0594);
- earlier 8k 13.87M model `rental_8k`: val BPB **1.387978** at **147.5M NTP-only tokens**
  (9,000 steps × 16,384 tok/step; lr 6e-4 → 6e-5, 3 % warmup, seed 1337).

Why the two are not comparable as trained in the parent: a parent step has 8 NTP windows
(2,048 NTP targets, loss mean over 2,048 tokens) plus 2 masked-recall episodes (2,048 stream
tokens, ≤ 6 scored gold tokens/step), and `loss = CE_ntp + 1.0 · CE_episodes` (mean over ≤ 6
gold tokens). So

1. NTP saw only **140M NTP tokens** (68,359 × 2,048) — close to `rental_8k`'s 147.5M, so raw
   NTP token count is **not** the obvious culprit, but the batch is 4× smaller (4,096 vs
   16,384 tok/step, NTP 2,048 tok/step), lr/warmup differ (5e-4 / 500-step warmup vs 6e-4 /
   3 %), and the data is the frozen `windows.json` stream (seed 20261224) rather than
   `rental_8k`'s contiguous stream (seed 1337);
2. episode gradients are weighted **orders of magnitude harder per token**: a mean over ≤ 6
   gold tokens vs a mean over 2,048 NTP tokens puts ~2048/6 ≈ **341×** more weight on each
   episode token at λ_ep = 1.0 (and the episode is a masked-recall task whose gold tokens are
   in the final 256-token chunk).

This card isolates the two factors with a 2 × 2-style design on the unchanged 6L `p0` skeleton:
NTP amount (140M vs 280M NTP tokens) × episode gradient weight (λ_ep ∈ {0, 0.01, 0.1} vs
parent 1.0 reference).

## 2. Isolation and frozen assets (unchanged)

- **Architecture**: exact parent `p0` skeleton (`train_cortex.CortexLM` 8k: d_model 384,
  6 layers, 6 heads, d_ff 1536, ctx 256, vocab 8192, learned absolute positions, LayerNorm,
  GELU, causal SDPA, tied embeddings, GPT-style init 0.02, residual-projection re-init
  0.02/√(2L)), **13,870,848 params**, built by the frozen parent `p8.build_model("p0")` after
  `seed_all(20261224)`; no plastic layers, no existing checkpoint loaded (from scratch).
- **Data**: frozen parent assets only — `corpus_v2/v2_8k/train.bin` (sha `e53f54f0…`),
  `val.bin` (sha `10b27dbc…`), `runs/gs8k_dev/windows.json` (sha `52f47a57…`, 68,359 steps ×
  10 slots, seed 20261224), `runs/gs8k_dev/episodes.npz` (sha `13b1574c…`, 136,718 masked-recall
  episodes, 859 fallbacks), `train_boundaries.json` (sha `f8339136…`), `heldout_books.npz` (sha
  `2d8b8970…`) and the frozen 8k dev ruler v1 (`general_semantics_8k_dev_tasks.jsonl` sha
  **`013f9f75d411f01f`**…, 696 tasks, eval-only). No dev book text, no 16k v1/v2 task file is
  read, written or trained on.
- **Episode definitions / cue / control design**: unchanged (same `episodes.npz`; sentinel id
  93; slot 0 long-range 300–1000 tokens, slot 1 short-range 8–186 tokens in the final chunk;
  same 4-chunk carry and scored positions).
- **Seed**: 20261224 (init and data).
- **Parent read-only reference**: archived parent `p0` eval `_archive/remote_plastic_8k_20261225/
  runs/plastic_8k/evals/eval_p0.json` (sha `7e9ff462…`) and val `…/val/val_p0.json` (sha
  `31d16122…`); results `…/plastic_8k_results.json` (sha `f713a696…`), md `0f4cf0cf…`. The
  `refs` command checks all shas and the expected numbers (lm_block BPB 2.09935, val NLL
  5.288773, val BPB 2.0594, val top-1 0.15068, family counts 1/174, 79/174, 11/232, 3/87).
  Parent `p0` is λ_ep = 1.0 and is **not retrained**.

## 3. Pre-registered objective arms (4 arms, matched 280M-token budget)

All four arms: **68,359 steps × 4,096 tokens/step = 279,998,464 tokens** (identical step count,
forward-token count and LR schedule to the parent pilot). Exact per-step loss config:

| arm | mix | λ_ep | NTP targets / step | episode-stream tokens / step | loss |
|---|---|---|---|---|---|
| `obj-ntp-only` | `ntp16` | 0.0 | **4,096** (16 × 256) | 0 | `CE_ntp` mean over 4,096 targets |
| `obj-ep-0.0` | `parent_50_50` | 0.0 | 2,048 (8 × 256) | 2,048 (2 × 1,024) | `CE_ntp + 0.0 · CE_ep` |
| `obj-ep-0.01` | `parent_50_50` | 0.01 | 2,048 | 2,048 | `CE_ntp + 0.01 · CE_ep` |
| `obj-ep-0.1` | `parent_50_50` | 0.1 | 2,048 | 2,048 | `CE_ntp + 0.1 · CE_ep` |
| parent `p0` (read-only) | `parent_50_50` | 1.0 | 2,048 | 2,048 | `CE_ntp + 1.0 · CE_ep` |

- **`obj-ntp-only`** (clean language ceiling/control): a single batch of 16 × 256-token NTP
  windows — the 8 frozen NTP windows of the step **plus** 8 contiguous 256-token windows
  derived from the 2 frozen 1,024-token episode anchors (`anchor_off + c·256`, c = 0..3,
  raw unmasked `train.bin` tokens, next-token shift). This uses the exact same under-lying
  token pool as the 50/50 arms (no new data asset, no modification of `windows.json`) and
  yields **279,998,464 NTP tokens**. Differences from `rental_8k` are stated explicitly and
  not hidden: batch 4,096 vs 16,384 tok/step, 280M vs 147.5M tokens, lr 5e-4 (warmup 500
  steps) vs 6e-4 (3 % warmup), seed 20261224 vs 1337, frozen window stream vs contiguous.
- **`obj-ep-0.0` / `obj-ep-0.01` / `obj-ep-0.1`**: identical 50/50 NTP + episode token mix,
  data path and forward order to parent `p0`; only the scalar weight on the episode-CE mean
  changes (λ_ep). At λ_ep = 0.0 the episode forward is still computed (so the token mix and
  step compute are identical and episode CE/accuracy diagnostics are logged), but it
  contributes exactly zero gradient (asserted bitwise in `sanity`/tests: gradients equal a
  pure NTP-8-window backward pass).
- **Implementation equivalence** (asserted in `sanity` and `tests/test_plastic_8k_obj.py`):
  `obj_step_loss` with `parent_50_50` and λ_ep = 1.0 reproduces
  `plastic_8k.train_step_loss` exactly (loss, `ce_ntp`, `ce_ep`, `ep_n_scored` and all
  parameter gradients bitwise equal on the tiny model); loss is linear in λ_ep; episode
  gradient flow is zero at λ_ep = 0 and non-zero at λ_ep = 0.1; `obj-ntp-only` equals a
  manual 16-window NTP CE forward.

## 4. Optimisation, checkpoints, validation (identical for all four arms)

AdamW lr 5e-4 → 5e-5 (linear warmup 500 steps, cosine over the remaining 68,359 steps — the
parent `lr_at_step` schedule), betas (0.9, 0.95), weight_decay 0.1, grad clip 1.0, bf16
autocast on CUDA, from scratch. Resume checkpoint every 1,000 steps (overwritten `ckpt.pt`),
train log every 25 steps (includes `ce_ntp`, `ce_ep`, `ce_long`, `ce_short`, `ep_n_scored`,
`ep_tok_acc`, `ep_span_acc`, `ntp_targets`), trainer-val NLL on `v2_8k/val.bin` (fixed
960-window grid: 30 batches × 32 × 256 tokens = 245,760 tokens) every 2,000 steps. All arms
are evaluated at the **final step checkpoint** (no early stopping / model selection).
`val`/`eval`/`probe-eval` refuse any checkpoint that is not a completed 68,359-step run.

## 5. Pre-registered endpoints, bands and decision rule

### (a) Language health (primary repair endpoint)

- **Frozen 8k ruler `lm_block` BPB** (29 blocks × 8,192 tokens = 237,568 targets, bytes/token
  3.705, streaming scorer identical to parent) and **trainer-val NLL/BPB** (245,760 tokens).
- Pre-registered recovery bands on `lm_block` BPB: **`FULL_RECOVERY` ≤ 1.55**,
  **`PARTIAL_RECOVERY` ≤ 1.85**, **`NO_RECOVERY` > 1.85**; the same bands are reported for val
  BPB as secondary. `language_recovered` = band is FULL/PARTIAL **and** the paired
  block-level `lm_block` BPB difference vs parent `p0` has a book-cluster bootstrap 95 % CI
  whose upper bound is < 0 (lower = better; `plastic_8k.cont_pair_test` on `bpb`, 29 books,
  4,000 resamples, seed 1234); pooled per-token BPB difference is also reported.
- **Target range 1.39–1.45**: the task's target reference is `rental_8k`'s 1.388. Caveat
  stated honestly: 1.388 is a **val-grid** BPB (122,880-token grid, 16,384-tok/step, 147.5M
  tokens); `rental_8k`'s `lm_block` BPB was never measured, so the gap (`arm lm_block BPB −
  1.39`, `− 1.45` and val BPB vs 1.388) is reported as a rough ceiling, not an exact matched
  comparison.

### (b) Frozen 8k development ruler families vs parent `p0`

For every arm and each of `cloze_open` (174), `cloze_mc` (174), `recall_far` (232, **primary
family**), `recall_near` (87): paired top-1 comparison vs read-only parent `p0` rows on the
same frozen tasks with the parent statistics convention (`stats_conventions.py`):
`sc.paired_primary_test` (29-book cluster bootstrap pooled 95 % CI, task-level paired
bootstrap 95 % CI, exact two-sided McNemar p on discordant counts, 4,000 resamples, seed
1234) and `cont_pair_test` on `nll_per_token`; **Holm m = 4 across the four arms per family**;
`harm` = CI entirely below 0 and Holm p < .05; `gain` = CI entirely above 0 and Holm p < .05;
MDE at the parent rate reported per family. These are the "no-harm / mechanism-family"
endpoints (recovery itself is judged on language health, so gains on recall are welcome but
not required).

### (c) Episode learning diagnostics (does downweighting kill episode learning?)

- **Train diagnostics** (from `train_log.jsonl`, logged every 25 steps): `ce_ep`, `ce_long`,
  `ce_short`, token top-1 accuracy `ep_tok_acc`, span-exact `ep_span_acc` (both accumulators
  over the ≤ 6 scored gold tokens/step); tail = mean over the last 5 logged steps; trajectory
  at 5 %, 25 %, 50 %, 75 %, 100 % of training. `obj-ntp-only` has `ce_ep = n/a` by construction.
- **Eval-only masked-recall episode probe** (`runs/plastic_8k_obj/episode_probe.npz`,
  built once by `probe-build`, bundled): **128 episodes = 64 long-range + 64 short-range**,
  built from `train.bin` **only** with the parent episode rules (`L ∈ {1,2,3}` p .5/.3/.2,
  `q ∈ [770, 1024−L]`, sentinel id 93, long 300–1000 tokens earlier, short 8–186 tokens earlier
  with `p ≥ 768`, 4 × 256-token chunks), deterministic per-episode RNG
  `[20261224, 7001, i]`, offsets and raw 1,024-token streams **disjoint from all 136,718
  training episode anchors** (audit 0 overlap), 16-token shingle audit 0 hits (full 1,025-token
  spans), never trained on. Metrics per kind and overall: teacher-forced CE/token, token
  top-1, **span-exact accuracy**; plus a non-learned unigram reference (train.bin token
  frequencies; CE and top-1 at the same gold tokens).
- **Classes** (pre-registered, on the short-range probe because it is attention-reachable by
  plain `p0`; long-range needs recurrent state and is reported separately as a diagnostic for
  future plastic arms): **`EPISODES_LEARNED`** short-range span-exact ≥ 25 % (≥ 16/64),
  **`EPISODES_PARTIAL`** ≥ 5 %, **`EPISODES_KILLED`** < 5 %. `episode_learning_preserved` =
  `EPISODES_LEARNED`. Long-range: `LONG_RANGE_LEARNED` if span-exact ≥ 25 % or CE ≤ 3.0 nats,
  else `LONG_RANGE_NOT_LEARNED` (expected for plain `p0`, since the earlier occurrence is
  300–1000 tokens back, outside the 256-token context).
- Parent `p0`'s training log/checkpoint was not archived, so the parent λ_ep = 1.0 episode
  trajectory is not directly measurable; the four arms are the direct contrast. The archived
  parent `p1` training log tail is included as **context only** (labelled).

### (d) Efficiency / VRAM / step time

Per arm: params (all 13,870,848), tokens/step and NTP/episode-stream split, train seconds,
tokens/s, seconds/step, peak VRAM MB (from `train.json`), eval/probe wall time.

### Pre-registered decision rule and reading labels

> If a weighted-episode arm or `obj-ntp-only` recovers language health while preserving
> episode learning, adopt that objective for future 6L mechanism heads; if `obj-ntp-only` also
> fails to recover (~2.09 like parent), investigate implementation / lr / batch before blaming
> episodes; if downweighting kills episode learning, record the trade-off and propose a better
> normalization (e.g. sum-CE/token-count rather than a per-episode mean).

Implemented deterministically in `summarize_cmd` (checked in tests on synthetic worlds):

1. `NTP_ONLY_ALSO_NOT_RECOVERED_INVESTIGATE_IMPL_LR_BATCH` — if `obj-ntp-only` is
   `NO_RECOVERY` (> 1.85, i.e. ~2.09 like parent); all λ arms still reported; no adoption.
2. `OBJECTIVE_REPAIRED_ADOPT_CANDIDATE` — else if some arm is `language_recovered` **and**
   `EPISODES_LEARNED`; adoption candidate = first arm in the fixed order
   `[obj-ep-0.1, obj-ep-0.01, obj-ep-0.0, obj-ntp-only]` (prefer the largest λ_ep that still
   recovers and learns), with the lm_block BPB / probe trade-off table reported alongside.
3. `LANGUAGE_RECOVERY_KILLS_EPISODE_LEARNING_TRADEOFF` — else if some arm is
   `language_recovered` but none of those preserves episodes; record the trade-off and
   propose the sum-CE / token-count normalization (below).
4. `NULL_NO_LANGUAGE_RECOVERY` — otherwise; report honestly.

Proposed follow-up normalization (pre-registered as the fallback only, **not** trained here):
`loss = Σ_ntp CE_ntp / N_ntp + λ · Σ_ep CE_ep / N_ep_normalizer` where the episode term is
normalized by a fixed token count (e.g. the NTP token count, or the expected scored-token
count 6) instead of a per-step mean over the realized ≤ 6 tokens — i.e. sum-CE / token-count
so that a step with 2 scored tokens does not get 3× the pull of a step with 6 and the
per-token weight ratio is constant and explicit.

## 6. Audit / leakage (pre-registered)

`plastic_8k_obj.py audit` (writes `runs/plastic_8k_obj/audit_obj.json` +
`…/leakage_obj.json`): `refs` checks (frozen asset shas, frozen 8k ruler sha prefix
`013f9f75d411f01f`, 696 tasks / family counts, parent reference shas + expected numbers,
config mirror); boundary check of every one of the 683,590 frozen windows/anchors inside its
train book; **parent-criterion leakage audit = 0 hits**: 16-token shingle set of the 29
held-out dev books against all 546,872 NTP input windows (256 tokens) and all 136,718
episode streams (1,024 tokens), 0 boundary violations; plus a stricter **diagnostic** check of
the single additional 16-token shingle that ends on each window's final next-token target
(257th token for NTP, 1,025th for anchors) — any hits are recorded with step/slot/off/book and
the frozen parent stream is left untouched (the pre-registered criterion remains 0 input-window
/ episode-stream hits; hits are identical for every arm because the stream is shared); probe
audit (64/64 kinds, geometry, sentinel masking, gold tokens match train.bin, 0 overlap with
training anchors by offset and by raw-stream digest, 0 heldout-shingle hits over the full
1,025-token spans); tiny-model init/params check. Any pre-registered-criterion failure raises.

## 7. Budgets, heat and rental plan

- **Local (this card)**: CPU unit tests (`tests/test_plastic_8k_obj.py`), CPU tiny-model
  `sanity` (8 steps per arm + exact objective-gradient checks), `probe-build`, `audit`
  (leakage 0), and a **short local GPU smoke** (`smoke --steps 60 --device cuda`, 60 × 4,096 =
  245,760 tokens/arm, constant lr 5e-4 like the parent smoke, 4 arms, ≈ 30 s total on the
  4 GB RTX 3050) labelled `SMOKE_ONLY_NOT_EVIDENCE`. **No full 280M-token run locally.**
- **Rental (later, by the user/card after review)**: `rental_obj_run.sh` on a rented RTX 4090
  runs `refs → audit → train(train+val) × 4 arms → val × 4 → eval(frozen ruler) × 4 →
  probe-eval × 4 → summarize --budget full`; fully resumable (1,000-step checkpoints, completed
  arms/evals skipped); estimated ~15–25 min/arm ≈ 1–2 h total + ~15 min evals/summarize by the
  pilot rates, ≈ US$1–3; bundle `dist/obj_rental_bundle.tgz` self-contained (code, parent,
  data, frozen assets, probe, frozen ruler, parent reference eval/val) with sha256 manifest,
  frozen-ruler sha check, resume and eval/val/summarize.

## 8. Deliverables

`plastic_8k_obj.py`, `configs/plastic_8k_obj.json`, `plastic_8k_obj_protocol.md`,
`tests/test_plastic_8k_obj.py`, `local_plastic_8k_obj_run.sh`, `rental_obj_run.sh`,
`build_obj_rental_bundle.py`, `dist/obj_rental_bundle.tgz` (+ `dist/obj_rental_bundle_manifest.json`,
frozen-ruler sha check, validated by extracting and running refs/audit/tests inside),
`plastic_8k_obj_smoke.json` + `plastic_8k_obj_smoke.md` (local non-evidential smoke),
artifacts under gitignored `runs/plastic_8k_obj/` (`episode_probe.npz`, `refs_obj.json`,
`audit_obj.json`, `leakage_obj.json`, `sanity_obj.json`, `smoke/`), README / readme_copy /
PROJECT_INDEX sync (design + smoke; full results only after the rental run), local commit of
only these files. Parent/frozen assets, arms, checkpoints and the 16k suites v1/v2 untouched;
no push, no spend, no subagents, no website/docs edits.

## 9. Predicted-outcome notes (pre-registered expectations, recorded honestly later)

- Episode per-token gradient weight ratio at λ_ep: λ_ep · (2,048 / ≤6) ≈ 341·λ_ep, so λ_ep =
  0.1 is still ~34× per episode token, λ_ep = 0.01 ~3.4×, λ_ep = 0 zero. We therefore expect a
  graded trade-off: `obj-ep-0.1` may retain episode learning (short-range probe) at partial
  language recovery; `obj-ntp-only` should give the best language health and zero episode
  learning by construction; `obj-ep-0.0` separates "140M NTP tokens with no episode gradient
  pressure" from "280M NTP tokens". Any outcome is reported per the decision rule; no outcome
  is spun.

## 10. Post-build notes (added AFTER local tests/smoke; NOT part of the pre-registration)

- **Code/tests**: `plastic_8k_obj.py` (module sha256 `636477d0…`) + `configs/plastic_8k_obj.json`
  (`78a62ffd…`) + `tests/test_plastic_8k_obj.py` (14 CPU tests pass, 37 s): config-mirror
  identity with the module constants, arm/budget/lambda table, frozen ruler sha `013f9f75…` +
  read-only parent p0 reference shas/expected values, exact backbone-init identity with parent
  `p0` and `CortexLM`, derived-anchor-window layout, exact parent-objective equivalence at
  λ_ep = 1.0, λ linearity, zero episode gradient at λ_ep = 0, episode gradient flow at
  λ_ep = 0.1, `obj-ntp-only` 16-window equivalence, probe determinism/geometry/masking/no
  overlap, probe eval on a tiny model, partial-checkpoint eval guard, and 4 synthetic
  summarize worlds covering every verdict reading (`OBJECTIVE_REPAIRED_ADOPT_CANDIDATE` with
  `obj-ep-0.1` and with `obj-ntp-only` candidates, `NTP_ONLY_ALSO_NOT_RECOVERED_INVESTIGATE_IMPL_LR_BATCH`,
  `LANGUAGE_RECOVERY_KILLS_EPISODE_LEARNING_TRADEOFF`).
- **Tiny CPU sanity** (`sanity`, real frozen step data, tiny p0 skeleton, 8 steps/arm): all four
  arms' loss decreased (ntp-only 9.012→8.571, ep-0.0 9.009→8.581, ep-0.01 9.098→8.669, ep-0.1
  9.907→9.473); objective checks all pass with exact values — parent equivalence at λ=1.0:
  loss/`ce_ntp`/`ce_ep`/all-gradient max abs diff **0.0**; λ linearity abs diff ≤ 4.4e-7;
  zero episode gradient at λ=0: max grad diff vs pure 8-window NTP **0.0**; episode gradient
  flow at λ=0.1: max grad diff **0.147**; `obj-ntp-only` vs manual 16-window NTP CE diff 0.0
  (`ntp_targets` 4,096, episode-stream tokens 0).
- **Episode probe** (`runs/plastic_8k_obj/episode_probe.npz`, sha256 `5aaa6ddd…`): 128 episodes
  = 64 long-range + 64 short-range, mean draws 1.02, built from `train.bin` only; audit ok
  (0 overlap with training-anchor offsets/streams, 0 heldout-shingle hits over the full
  1,025-token spans, 128/128 sentinel masking, 0 geometry violations, 0 long-range episodes
  inside the final chunk). Unigram reference on the probe gold tokens: overall CE 5.685 /
  top-1 11.84% (long 5.564 / 14.29%, short 5.809 / 9.33%).
- **Audit / leakage** (`runs/plastic_8k_obj/audit_obj.json`, `leakage_obj.json`): refs ok
  (all frozen asset shas, frozen 8k ruler `013f9f75d411f01f`, parent reference shas + expected
  numbers); **parent-criterion leakage 0**: 0/546,872 NTP input windows, 0/136,718 episode
  streams, 0/683,590 boundary violations. The additional diagnostic check of the single extra
  16-token shingle ending on each window's final next-token target token found **4/546,872**
  NTP windows (steps/slots 16213/4, 41280/6, 45107/0, 55595/0; recorded with spans in
  `leakage_obj.json`) and **0/136,718** episode anchors. These 4 windows are frozen in the
  parent `windows.json` and shared identically by all arms; they touch 4 target tokens out of
  279,998,464 (0.0000014%); the frozen asset was not modified. Recorded honestly per §6.
- **Short local GPU smoke** (`smoke --steps 60 --device cuda`, RTX 3050 Laptop 4 GB, 60 steps ×
  4,096 = 245,760 tokens/arm, constant lr 5e-4 like the parent smoke, **SMOKE_ONLY_NOT_EVIDENCE**;
  `plastic_8k_obj_smoke.json` + `.md`, ~16 s total): losses 9.043→6.525 (`obj-ntp-only`),
  9.045→6.576 (`obj-ep-0.0`), 9.131→6.611 (`obj-ep-0.01`), 9.904→7.100 (`obj-ep-0.1`), all
  finite and decreasing (last-5 mean < first-3 mean); median step 0.055–0.063 s; peak VRAM
  971 MB (`obj-ntp-only`, batch 16) vs 643–646 MB (50/50 arms, batch 8 + 4 × batch 2); ~70–128k
  tok/s. This is a code-path smoke, not evidence.
- **Rental bundle**: `dist/obj_rental_bundle.tgz` + `dist/obj_rental_bundle_manifest.json`
  (bundle sha256 and per-file sha256 recorded in the manifest; 28 files, ~76.6 MB: module,
  frozen parent, deps, protocol, config, tests, `rental_obj_run.sh`, frozen ruler + assets,
  train/val bins + tokenizer, probe, read-only parent p0 eval/val/results + p1 train-log
  context). Validated by extracting into a clean directory and re-checking every hash + frozen
  ruler sha + parent reference sha, then running inside the extracted bundle: `refs` ok,
  `audit`/leakage 0 ok (`ntp=0/546872 ep=0/136718 bad=0 probe_overlap=0`), 14 CPU tests pass,
  2-step CPU full-size `smoke` finite. **No rental spend, no full local 280M-token training,
  no push; parent/frozen assets/checkpoints untouched.** Full 280M-token results are recorded
  only after the rental run (`rental_obj_run.sh` → `plastic_8k_obj_results_full.{json,md}`).
