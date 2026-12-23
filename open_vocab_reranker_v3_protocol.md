# Copy-and-verify v3 — representation-aware verifier + compute/accuracy Pareto (card `t_96392e00`)

Frozen benchmark files are immutable: suite v1 (`general_semantics_tasks.jsonl` sha256
`d427378d7d3525d5145d4fb91984acab7837e7a4a6f578b94b44c7b19ce0195c`) is the primary evaluation and
suite v2 (`general_semantics_v2_tasks.jsonl` sha256
`f90ccbeafe84a0bcf84dfb39ed7e2c2cf07adb7ff9491d4ba080e187fa1c9e25`) is the read-only blind
replication ruler, run **only after the v1 bar cleared** (it did, see below). The six frozen v1
books (pg24/82/121/144/62/165) and twelve v2 books never enter training data, candidate
generators or memory stores; the frozen eval-book episodic store
(`cortex_v2/session/episodic_memory_gs_unseen.pt`) is used only for kNN-swap control features.
Cortex checkpoint `runs/abl_16k_fullkv_gelu_full/best.pt` (sha256 `9ccb5a81…`) is never modified;
task/checkpoint shas are verified before and after every GPU/feature/eval stage and retention
Δval NLL = 0 by construction (no weights or adapters changed).

## Scope (narrowed on the board, comment 19)

Card t_96392e00 was narrowed to what t_88f1a7e8 (`open_vocab_reranker_v2.py`, commit `77b6f37`)
does not cover:
- **(B) representation-aware verifier** — prompt hidden states, candidate token embeddings,
  attentional pooling / cross-attention over prompt tokens, candidate-in-context LM re-scoring
  logp and kNN/retrieval agreement plus the existing surface features; < ~1M params; train-only
  data; document architecture/params;
- **(C) accuracy-vs-compute Pareto** — params, candidates scored/item, seconds/item, top-K
  candidate-budget sweep, two-stage surface→repr re-scoring, 3-seed self-consistency, vs base LM
  and the v2 reranker.

The multi-token candidate generator and the MC-preserving gate are **reused unchanged** from
`open_vocab_reranker_v2.py` (candidate pools and 60 surface features in
`runs/metal_16k/open_vocab_reranker_v2/`; gate thresholds `tau_conf=0.95, tau_min_pool=2,
tau_frac=0.95, require_type_valid=1`). Not rebuilt here.

## Design

### Representation inputs (from the frozen cortex, no weight changes)
- Prompt last-layer hidden states `H ∈ R^{L×512}` (cortex forward, `ln_f` output, prompt only;
  L ≤ 173) cached for all 1,600 train.bin-mined train items (`--stage h-train`), frozen v1 open/MC
  prompts (`--stage h-eval`), and v2 prompts only for the replication (`--stage h-v2`,
  `--stage h-v2-mc`). Extraction is ~0.012 s/prompt on the RTX 3050 (H is deterministic).
- Candidate token embeddings `E[t] ∈ R^{512}` from the tied input embedding table (`tok_emb`).

### Parameter-free representation scalars (`item_repr_scalars`, 6 dims)
For a candidate span with mean token embedding `c` (mean over its 1–3 valid tokens), prompt last
state `h_last = H[-1]` and attention-pooled prompt context `h_pool = softmax(H h_last / √d) H`:
1. `cos_mean_last` = cos(c, h_last)
2. `dot_mean_last` = c·h_last / √d
3. `cos_mean_pool` = cos(c, h_pool)  (attentional pooling over prompt tokens)
4. `cos_first_last` = cos(E[t1], h_last)
5. `attn_peak_mean` = max over prompt positions of softmax(c Hᵀ/√d) (prompt-attention peak)
6. `log_norm_mean` = log(1+‖c‖)

Candidate-in-context LM re-scoring logprobs and kNN/retrieval agreement are already part of the
reused 60 surface features (`lm_total_logp`, `lm_first_logp`, `lm_cont_*`, `knn_*`), so the
combined feature vector is 66-dim.

### Verifier family (all < 1M params, trained from scratch on train-only data)
| model | params | description |
|---|---|---|
| `v2_surface_logistic` | 61 | reused v2 surface-only baseline (60 features, linear) |
| `v2_surface_mlp64` | 3,969 | reused v2 surface-only baseline (60 → 64 GELU → 1) |
| `repr_linear` | 67 | 60 surface + 6 repr scalars, linear (listwise logistic) |
| `repr_mlp` (**primary**) | 4,353 | same 66 features, 66 → 64 GELU → 1 |
| `crossattn32/64/128` | 76,355 / 152,515 / 304,835 | candidate tokens as queries `Q = W_q E[t]`, prompt hidden states as keys/values `H_k = W_k H, H_v = W_v H`, masked single-head cross-attention over prompt tokens, learned attentional prompt pooling query `q_pool`, candidate content projection `W_c E[t]`, cosine(`z_cross`, `cand_c`), surface+repr encoder `W_s` (66 → d_r), LayerNorm + dropout(0.2), MLP 64 → 1 |

The primary model was pre-registered as the compact representation-aware MLP (`repr_mlp`) — it is
the cheapest model that carries every representation pathway (prompt hidden states, candidate
embeddings, attentional pooling) with only 4,353 parameters. The cross-attention verifiers are
the same-feature richer learned attention arms kept for the architecture ladder; they under-
performed at this data scale (see results). A learned cross-attention module was not assumed to
be better a priori.

### Training data (train-only)
- Items: the 1,600 natural cloze items mined from `corpus_v2/v2_16k/train.bin` only (v2 card
  `t_88f1a7e8`); frozen book overlap asserted empty. Train items: 1,393 train split / 207 val split
  (sha256(item_id) % 100 < 12).
- **Full eval-style pools for train items.** The v2 700-row training cache contains all 450
  multi-token candidates but only ~250 single-token negatives (top-25 LM + sampled), which is a
  severe mismatch with the 3,466-candidate eval pool. Representation features that score arbitrary
  candidate embeddings cannot be trained on that subsample: an early probe (models trained on the
  700-row cache) showed the cross-attention verifier overfitting the sparse row distribution and
  `repr_mlp`/`crossattn` scoring *worse* on train-only full-pool validation than the surface MLP
  (`gc_nll` 4.86 / 4.96 vs 4.79). We therefore extracted **full eval-style candidate pools
  (3,466 candidates, same constants as eval) for 300 train-split train.bin items**
  (`--stage feat-train-full --chunk i/9`, 33–34 items per ~2 min run, gold span always added with
  prefix rows; artifacts `runs/metal_16k/open_vocab_reranker_v3/trainfull_shard_*.pt`). The 300
  ids are fixed deterministically (`trainfull_ids.json`, seed 20261223, train split only). Training
  uses the full pool listwise loss (no row subsampling).
- Model selection: train-only full-pool **gate-cal** items (96 val-split train.bin items already
  cached by v2, full 3,466-candidate pool, 86 with covered gold) — identical protocol to v2.
  Epoch with lowest gate-cal listwise NLL is kept. No frozen-v1/v2 data is used for training,
  normalization, early stopping or threshold selection. **Disclosure:** an early diagnostic probe
  on v1 was run with the first (700-row-cache) models before switching to full-pool training; it
  was not used to select features, hyperparameters or thresholds, and frozen v1 was not used again
  until the final evaluation of the train-only-selected models.
- Normalization: surface features use v2's robust train-row mean/std (clip ±8); the 6 repr
  scalars have their own mean/std fit on the 300 train full-pool items (clip ±8).
- Optimization: Adam, lr 1e-3 (repr_linear / repr_mlp, wd 1e-4) or lr 1e-4 (crossattn, wd 0.05,
  dropout 0.2), batch 16 items, gradient clip 5.0, seeds 20261223 (+1, +2 for the 3-seed primary
  check). Epochs: 60 for repr models (best epochs 28–30), 24 for crossattn32/64/128 (best 20–23);
  each training run < 2.5 min on the RTX 3050 (GPU cap 3 min).
- Leakage: only additive data vs v2 is (a) cortex hidden states of train.bin prompts (no new
  text), (b) 300 full-pool feature rows for train.bin items already audited in v2 (train split
  disjoint from frozen v1/v2 books and from the retrieval store); no v1/v2 book ids/tasks/text in
  training or candidate generators; frozen task/checkpoint shas asserted before/after every stage.

### Pre-registered evaluation and bar (frozen v1 primary)
- Primary endpoint: `cloze_open` span-exact top-1 (base LM 4/144 = 2.78%, NLL 6.418).
- Stats convention (audit `t_4f43a17d`, `stats_conventions.paired_primary_test`): a top-1 gain is
  claimed only when the paired book-cluster bootstrap 95% CI excludes 0 **and** exact two-sided
  McNemar p < .05 after Holm within the pre-registered 4-comparison family:
  F1 primary gated vs base, F2 primary ungated vs base, F3 primary ungated vs v2 surface MLP,
  F4 primary ungated vs wrong-prompt-hidden-state control. Also reported: task-level paired
  bootstrap CI, exact cluster sign-flip p, per-book table, Wilson CI, MDE, NLL/token paired
  bootstrap CI.
- Content-specificity: primary must beat shuffled-surface, shuffled-representation, untrained-null
  and wrong-prompt-hidden-state controls and must not be beaten by wrong-book / LOBO kNN-swap
  controls; pairwise separation (top-1 McNemar + NLL CI) is reported for every control.
- Multi-token coverage: reported separately (inherited from the v2 candidate generator: 8/30
  span-exact, 28/30 first-token); multi-token top-1 reported separately.
- MC no-regression: reuse the v2 gate policy as-is; report gated and ungated MC accuracy.
- Retention: cortex frozen, Δval NLL = 0.
- v2 untuned replication: run only after the v1 bar clears; model/gate/thresholds fixed on
  train.bin/v1; report with and without `pg1122` (v2 drama same-word leakage found by audit).

## Commands

```bash
python3.13 open_vocab_reranker_v3.py --stage h-train --chunk 0/1          # prompt hidden states, train items (~33 s)
python3.13 open_vocab_reranker_v3.py --stage h-eval                        # frozen v1 open+MC hidden states (~27 s)
python3.13 open_vocab_reranker_v3.py --stage feat-train-full --chunk i/9   # 300 train items, full eval-style pools (9 x ~2 min)
python3.13 open_vocab_reranker_v3.py --stage train --only <model keys>     # per-model runs (< 3 min each)
python3.13 open_vocab_reranker_v3.py --stage eval                          # frozen v1 eval, controls, Pareto, MD
python3.13 open_vocab_reranker_v3.py --stage pairwise                      # pairwise primary-vs-condition table
# only because the v1 bar cleared:
python3.13 open_vocab_reranker_v3.py --stage h-v2 --chunk 0/1
python3.13 open_vocab_reranker_v3.py --stage h-v2-mc
python3.13 open_vocab_reranker_v3.py --stage feat-v2-open --chunk i/12     # 432 v2 open items (12 x ~2 min)
python3.13 open_vocab_reranker_v3.py --stage feat-v2-mc
python3.13 open_vocab_reranker_v3.py --stage eval-v2
python3.13 open_vocab_reranker_v3.py --stage md
```

## Results — frozen suite v1 (primary)

Model selection on train-only gate-cal full-pool listwise NLL (`gc_nll`, 86 covered items):
`repr_mlp` 4.237 / 4.225 / 4.200 (3 seeds) < `repr_linear` 4.452 < `crossattn128` 4.493 <
`crossattn64` 4.583 < `crossattn32` 4.758 < v2 `surface_mlp64` 4.789 < v2 `surface_logistic` 4.969.

| condition (cloze_open, n=144) | k | acc | NLL/tok | ΔNLL CI | McNemar p | cluster CI pp |
|---|---|---|---|---|---|---|
| base LM (frozen) | 4 | 2.78% | 6.418 | — | — | — |
| v2 surface logistic (61 params) | 15 | 10.42% | 5.725 | [−0.838, −0.538] | 0.0074 | [4.17, 11.11] |
| v2 surface MLP64 (3,969 params) | 14 | 9.72% | 5.639 | [−0.977, −0.578] | 0.0063 | [3.47, 10.42] |
| repr_linear (67) | 13 | 9.03% | 5.610 | [−1.016, −0.586] | 0.0225 | [2.78, 9.03] |
| **repr_mlp (4,353) — primary** | **16** | **11.11%** | **5.586** | **[−1.115, −0.539]** | **0.0042** (Holm 0.0125) | **[5.56, 11.81]** |
| repr_mlp seed +1 / +2 | 16 / 16 | 11.11% | 5.631 / 5.601 | — | 0.0042 | [5.56, 11.81] |
| repr_mlp seedavg3 (self-consistency) | 16 | 11.11% | 6.445 | — | 0.0042 | [5.56, 11.81] |
| crossattn32 / 64 / 128 (76k/153k/305k) | 13 / 13 / 13 | 9.03% | 5.791 / 5.701 / 5.630 | — | 0.004–0.022 | [2.78, 9.03–9.72] |
| repr_mlp — shuffled surface features | 1 | 0.69% | 10.406 | — | vs prim 0.0003 | — |
| repr_mlp — shuffled candidate representation | 1 | 0.69% | 5.971 | — | vs prim 6.1e-5 | — |
| repr_mlp — wrong-prompt hidden states (cross-book H swap) | 6 | 4.17% | 5.938 | — | vs prim 0.0020 | — |
| repr_mlp — untrained null | 0 | 0% | 7.746 | — | vs prim 3e-5 | — |
| repr_mlp — wrong-book kNN swap | 13 | 9.03% | 5.605 | — | vs prim 0.375 | — |
| repr_mlp — LOBO kNN swap | 14 | 9.72% | 5.602 | — | vs prim 0.625 | — |
| repr_mlp — in-store kNN swap (ceiling) | 65 | 45.14% | 3.082 | — | — | — |

- Primary: **16/144 (11.11%) vs base 4/144**, +8.33 pp, book-cluster CI [5.56, 11.81] pp,
  task CI [3.47, 13.89] pp, exact McNemar p = 0.0042 (Holm 0.0125 within the 4-comparison family),
  exact cluster sign-flip p = 0.03125 (the minimum for G=6 books), flips 14 up / 2 down.
  NLL/token 6.418 → 5.586 (Δ −0.832 nats, CI [−1.115, −0.539]; task median improves, 120/144 improve).
  All 3 seeds give 16/144; MDE at n=144 is 5.42 pp.
- Per-book v1 primary vs base: pg144 6 vs 2, pg165 4 vs 2, pg121 2 vs 0, pg62 2 vs 0, pg24 1 vs 0,
  pg82 1 vs 0 (all six books ≥ base, no single book drives the gain).
- Split by answer length: **all gains are one-token** — 16/114 vs base 4/114 (p=0.0042);
  multi-token 2–3: 0/30 vs base 0/30 despite the v2 pool covering 8/30 span-exact / 28/30
  first-token (multi-token coverage > 0 reported separately; mean multi-token NLL 5.31 vs 5.47).
- Content-specificity: representation pathway is content-specific — wrong-prompt hidden-state
  swap drops 16 → 6 (McNemar p=0.0020; ΔNLL −0.352 CI [−0.549, −0.127]), shuffled candidate
  representation 16 → 1 (p=6.1e-5, ΔNLL −0.386 CI [−0.508, −0.239]), shuffled surface 16 → 1,
  untrained null 0. **kNN retrieval features remain weak**: swapping them to wrong-book / LOBO
  gives 13 / 14/144 — primary is higher but the separation is not significant (p=0.375 / 0.625;
  ΔNLL CIs include 0), same failure mode as v2, now isolated to the retrieval features rather
  than the representation features. In-store swap (eval books read into the episodic store) 65/144
  is a memorisation ceiling, not general semantics.
- vs the v2 surface reranker on the same pool: primary 16 vs 14/144 (+1.39 pp, p=0.69; ΔNLL
  −0.053 CI [−0.165, +0.066]) → the representation upgrade is directionally better than v2 but
  **not significantly better than v2's surface reranker**; the significant gain is vs the base LM.
- Secondary `cloze_mc`: with the reused v2 gate the gate abstains on 144/144 items →
  **104/144 = base exactly** (0 flips). **Ungated** the representation MLP degrades MC to 85/144
  (v2 surface ungated 95/144) → the MC no-regression bar holds only via the v2 gate; the
  representation features hurt MC when applied without abstention. (v1 MC base 104/144; oracle 86.1%.)
- Bar flags: top-1 CI + Holm McNemar ✓, NLL ✓, content-specific vs representation controls ✓
  (with the wrong-book/LOBO caveat above), MC no-regression via v2 gate ✓, retention ✓
  → `bar_met = true` under the card's pre-registered rule; v2 replication therefore run.
- Retention: cortex checkpoint and frozen tasks byte-identical (shas verified before/after);
  no adapter trained → Δval NLL = 0.

## Results — compute/accuracy Pareto (scope C)

Measured on the frozen v1 open pools (144 items, 3,466 candidates/item), verifier scoring only
on cached pools (prompt forward / feature extraction excluded; prompt hidden states cost ~12 ms
per prompt on the RTX 3050 and are one-time). Wall-clock per item on GPU:

| condition | params | cand scored/item | GPU ms/item | k/144 | acc | NLL/tok |
|---|---|---|---|---|---|---|
| base LM (frozen) | 0 | 0 | 0 | 4 | 2.78% | 6.418 |
| v2 surface logistic | 61 | 3,466 | n/a (CPU artifact) | 15 | 10.42% | 5.725 |
| v2 surface MLP64 | 3,969 | 3,466 | n/a (CPU artifact) | 14 | 9.72% | 5.639 |
| repr_linear | 67 | 3,466 | 10.7 | 13 | 9.03% | 5.610 |
| **repr_mlp (primary)** | **4,353** | **3,466** | **11.3** | **16** | **11.11%** | **5.586** |
| repr_mlp seedavg3 | 4,353 | 3,466 × 3 | 45.6 | 16 | 11.11% | 6.445 |
| crossattn32 | 76,355 | 3,466 | 22.5 | 13 | 9.03% | 5.791 |
| crossattn64 | 152,515 | 3,466 | 22.8 | 13 | 9.03% | 5.701 |
| crossattn128 | 304,835 | 3,466 | 23.1 | 13 | 9.03% | 5.630 |

Budget sweep (primary repr_mlp ungated, score only the top-K candidates ranked by pool LM
logprob `lm_total_logp`; NLL falls back to base when gold is outside the scored subset):

| budget K | gold in budget | k/144 | acc | NLL/tok | est. GPU ms/item |
|---|---|---|---|---|---|
| 10 | 24 | 14 | 9.72% | 6.068 | 0.03 |
| 25 | 43 | 16 | 11.11% | 5.840 | 0.09 |
| 50 | 56 | 16 | 11.11% | 5.709 | 0.17 |
| 100 | 68 | 16 | 11.11% | 5.612 | 0.34 |
| 250 | 83 | 16 | 11.11% | 5.536 | 0.86 |
| 750 | 103 | 16 | 11.11% | 5.517 | 2.58 |
| 1500 | 109 | 16 | 11.11% | 5.567 | 5.16 |
| all 3,466 | 118 | 16 | 11.11% | 5.586 | 11.9 |

- Top-1 saturates at **K=25 candidates** (0.09 ms/item, ~130× cheaper than scoring the full
  pool) with the same 16/144; NLL keeps improving up to K≈250–750 (5.52–5.54 vs 5.586 full).
- Two-stage surface→repr: surface MLP scores the full 3,466 (CPU-fast) and the representation
  MLP re-scores its top-100 → 16/144, NLL 5.578 (same top-1 as full repr, NLL between K=100 and
  K=250; repr compute ~3% of full-pool scoring).
- 3-seed self-consistency (z-normalized average of the three primary models) keeps 16/144 but
  hurts NLL (6.445) — score averaging across seeds breaks calibration; no compute-accuracy win
  over the single model.
- Architecture ladder: more parameters (76k–305k cross-attention) did not improve over the 4.3k
  parameter feature MLP at this data scale (300 train items); the learned cross-attention arms
  are ~2× slower to score and 3 tasks worse in top-1.

## Results — blind untuned replication on frozen suite v2

Run only because the v1 bar cleared; model, normalization, gate and thresholds fixed on
train.bin-only training / v1 evaluation; v2 tasks never read for training/tuning (task sha
verified before/after; targets only scored).

| condition (v2 cloze_open, n=432) | k | acc | NLL/tok | McNemar p | cluster CI pp |
|---|---|---|---|---|---|
| base LM (frozen v2 baseline) | 13 | 3.01% | 6.211 | — | — |
| base LM within candidate pool | 12 | 2.78% | 6.234 | — | — |
| v2 surface MLP64 | 22 | 5.09% | 5.573 | 0.0039 | [0.93, 3.47] |
| v2 surface logistic | 22 | 5.09% | 5.627 | 0.0039 | [0.69, 3.70] |
| **repr_mlp (primary, untuned)** | **25** | **5.79%** | **5.704** | **0.00049** | **[1.16, 4.63]** |
| repr_mlp seed +1 / +2 | 24 / 24 | 5.56% | 5.736 / 5.731 | 0.0010 | [0.93, 4.63] |
| repr_linear | 23 | 5.32% | 5.641 | 0.0020 | [1.16, 3.70] |
| crossattn32 / 64 / 128 | 22 / 21 / 23 | 5.09 / 4.86 / 5.32% | 5.789 / 5.758 / 5.723 | 0.012–0.022 | — |
| shuffled surface features | 0 | 0% | 8.948 | — | — |
| shuffled candidate representation | 0 | 0% | 5.799 | vs prim 0 | — |
| wrong-prompt hidden states | 19 | 4.40% | 5.832 | vs prim 0.109 | — |

- Primary v2 replication: **25/432 (5.79%) vs base 13/432 (3.01%)**, +2.78 pp, book-cluster CI
  [1.16, 4.63], McNemar p = 0.00049, NLL 6.211 → 5.704 (Δ −0.508 nats, CI [−0.71, −0.31]).
  Direction and size replicate (v2 card's own reranker replication: 18/432 MLP, 25/432 logistic);
  the representation MLP lands at the top of that band.
- Without `pg1122` (v2 drama book with the same-work leak): 22/396 = 5.56% vs base 12/396 = 3.03%
  → the gain is not driven by the leaked book (3 of 25 hits are in pg1122).
- Splits: one-token 22/221 (base 12/221); multi-token 3/211 (base 0/211) — the first multi-token
  top-1 hits appear on v2 (candidate ceiling 84/211), unlike v1 (0/30).
- Content-specificity on v2: shuffled representation 0/432 (p≈0); wrong-prompt hidden states
  19/432 — primary 25 vs 19, +1.39 pp, McNemar p = 0.109, ΔNLL −0.128 CI [−0.295, +0.027]:
  **not significantly separated from wrong-prompt at n=432** (weaker content-specificity than v1).
  vs v2 surface MLP: 25 vs 22, p=0.25, ΔNLL +0.131 (worse NLL than surface on v2).
- MC on v2: **regression** — with the reused v2 gate, the gate fires on 272/432 v2 MC pools
  (their option sets have type-valid fraction < 0.95, unlike v1's 144/144 abstention) and
  primary gated MC = 262/432 vs base 290/432 (p=0.0015; v2 surface gated 286, p=0.69). The v2
  gate is therefore **not MC-preserving outside v1's pool shape**; MC no-regression does not
  replicate. (Ungated: primary 231, v2 surface 283.)

## Interpretation and honest caveats

1. Adding 6 parameter-free representation scalars (prompt last hidden state, attention-pooled
   prompt context, candidate token embeddings) to the v2 surface features lifts frozen v1 open
   top-1 from 4/144 to 16/144 (11.11%) with NLL 5.586, and replicates blind on v2 (25/432 vs 13).
   The gain is 1-token only, and the model is still 4.3k parameters on frozen hidden states.
2. The representation pathway passes content-specificity controls that v2's retrieval features
   did not: wrong-prompt hidden-state swap, shuffled candidate representation and shuffled
   surface features all collapse (v1 16→6/1/1; v2 25→19/0/0). The kNN-retrieval columns remain
   non-content-specific (wrong-book/LOBO swaps 13–14/144, NS) — the v2 failure mode persists in
   the retrieval features only.
3. But the upgrade over v2's surface reranker is small and not significant (+1.39 pp, p=0.69;
   NLL NS), and on v2 the representation model is not significantly better than wrong-prompt H
   (p=0.109), nor better NLL than the surface MLP. Treat it as "representation-aware features
   help calibration/ranking of 1-token open-vocab candidates vs base", not as a new mechanism win.
4. MC no-regression holds only on v1 via the reused v2 gate; ungated representation scoring
   degrades MC (85/144 v1, 231/432 v2), and on v2 the gate itself fires and degrades MC
   (262/432). A v3 gate with a true type/word-length validity rule would be needed before any
   MC use.
5. Compute/accuracy: top-1 saturates at ~25 LM-prior candidates (0.09 ms/item verifier compute),
   full-pool scoring is only needed for NLL. Bigger learned cross-attention verifiers did not
   beat the 4.3k feature MLP at 300 train items; more train items or stronger negative sampling
   would be the next lever if this direction is continued (not tested).
6. Multi-token spans: candidate coverage 8/30 (v1) / 84/211 (v2) is >0 from the reused v2
   generator, but v1 top-1 remains 0/30 (v2 3/211). Multi-token selection is still unsolved.
7. Research prototype only — nothing wired into `chat.py`.

## Pitfalls discovered

- **Full eval-style pools are required to train representation-aware verifiers.** The v2
  surviving 700-row training cache (all multi-token + ~250 single-token negatives) lets a model
  that scores arbitrary candidate embeddings overfit the sparse row distribution: `repr_mlp` and
  `crossattn` were worse on train-only full-pool validation than the surface MLP (gc_nll
  4.86/4.96 vs 4.79) and the cross-attn diverged after 2–4 epochs with lr 3e-4/1e-3. Training on
  300 train items × full 3,466-candidate pools (listwise loss, no subsampling) fixed it
  (`repr_mlp` gc_nll 4.20–4.24; cross-attn monotone decreasing with lr 1e-4, wd 0.05, dropout 0.2).
- **The precomputed mean candidate embedding `c` is expensive inside a per-batch cross-attention
  forward** ([B,N,512] gathers ×3 per batch). Its cosine with `h_last` is parameter-free and can
  be precomputed once per item as `cos_mean_last` (already one of the 6 repr scalars), which made
  batched cross-attention ~5× faster.
- **Greedy padding across variable prompt lengths wastes 3–4× attention cost**: bucket training
  batches by prompt length (sorted) before shuffling batches; padding rows by candidate count
  needs a per-item mask for the listwise loss (`N` varies 3,454–3,478 across items).
- **z-normalized 3-seed score averaging destroys NLL calibration** even when top-1 is unchanged
  (v1 NLL 5.586 → 6.445). Do not present seed-averaged NLL as a reranker NLL.
- **The v2 gate is v1-pool-shaped**: `require_type_valid=1` + `tau_frac=0.95` abstained on all
  144 v1 MC pools (all options type-valid) but fires on 272/432 v2 MC pools, causing a 290→262
  MC regression. Any gate reuse across suites must re-check the type-valid distribution.

## Files

- `open_vocab_reranker_v3.py` — hidden-state extraction, full-pool train feature extraction,
  representation features/models, training, v1/v2 evaluation, Pareto, MD writer.
- `open_vocab_reranker_v3_results.json` / `.md` — v1 metrics, controls, splits, Pareto, rows.
- `open_vocab_reranker_v3_v2_results.json` — blind v2 replication.
- `tests/test_open_vocab_reranker_v3.py` — unit/schema/leakage/frozen-shard tests.
- Gitignored artifacts under `runs/metal_16k/open_vocab_reranker_v3/` (hidden states,
  trainfull shards, models.pt, repr scalar caches, v2 feature shards).
