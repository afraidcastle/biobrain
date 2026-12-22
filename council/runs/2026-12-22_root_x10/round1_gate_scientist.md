# Round 1 — Gate Scientist: scale-aware memory gate for 1× and 10×

Run: `council/runs/2026-12-22_root_x10/` · Role: Domain Scientist (gate calibration, retrieval math)
Status: **proposal only** — no source files modified.

---

## 1. Summary and recommendation

**Problem.** The current gate is a fixed threshold on the mean of per-position top-1
nearest-neighbour similarity (`cortex_v2.py:214-228`). That statistic is **store-density
dependent**: as N grows, the maximum similarity of a random query over N SDR keys drifts up
(the null floor rises), so both classes shift upward and the gap compresses. Measured in the
frozen artifacts: 1× `pos_med .578 / neg_med .522, AUC .784, val_use .55` vs 10×
`pos_med .631 / neg_med .591, AUC .630, val_use .895` (`memory_x10_results.json` lines
411-466). At 10× the gate is effectively open — it admits ~90% of validation prompts — and
the TPR85 rule (`compress_memory.py:78-119`) optimizes in-store recall, not false use.

**Recommendation (one sentence).** Replace the raw top-1 score with a **per-query
standardized excess score `zmean`** — top-1 similarity minus the mean of the *other* N−1
similarities in the same row, divided by their std, averaged over the last ≤64 positions —
and **calibrate its threshold per store from the negative (val) score quantile at an explicit
`val_false_use_budget`**, keeping the legacy top-1 feature and v1 artifacts bit-compatible
behind a feature flag.

**Why this feature (read-only probe, §2).** On the same prompt pool, `zmean` beats the current
top-1 mean at both scales and degrades less with scale:
1× AUC **0.851 / 0.801** (seeds 11/13 vs 21/23) and 10× AUC **0.718 / 0.719**, vs top-1 mean
0.707 / 0.648 (1×) and 0.549 / 0.510 (10×). At 10× the difference is outside the 95% bootstrap
CI (paired diff **+0.102 to +0.236**). A secondary feature, `margin38 = top1 − mean(top3..8)`,
is a close runner-up (10× AUC .701 / .688) and is the fallback if `zmean`'s full-row stats are
ever too costly.

**What this does not fix.** 10× discrimination is intrinsically weaker than 1× (best AUC
~.72 vs ~.85); `zmean` is a normalization + honest budget, not a new retrieval signal.
Recommendation is therefore to (a) make the gate's operating point explicit and controlled,
(b) keep the budget as the documented knob, and (c) defer any learned gate to a validated
Phase 2 (§7).

---

## 2. Evidence from read-only inspection and probes

### 2.1 Current implementation (code audit)

| Where | Fact |
|---|---|
| `cortex_v2.py:128,134` | `OwnBrain(..., gate_threshold=0.65)`, stored as float/None. No feature name, no calibration metadata. |
| `cortex_v2.py:214-228` | `memory_gate_value`: mean over last ≤64 rows of `memory.topk_neighbors(hw, k=1)` top-1 sim. Returns `0.0` on empty store / empty `h` / any exception. |
| `cortex_v2.py:230-235` | `effective_alpha`: returns `(alpha, gate)` if `gate >= threshold` else `(0, gate)`. |
| `cortex_v2.py:370-385` | `generate_text`: exact-channel match is checked **before** the gate; gated branch mixes `alpha`, or uses one-hot `mp` when the *primary* store reports `exact` at `0.97`. |
| `cortex_v2.py:423-432` | `ask()`: recomputes gate at last token only for confidence reporting and `use_mem`; calls `generate_text` again which re-gates. |
| `verifier.py:105-113` | Duplicated gate logic for eval: computes `memory_gate_value(h_ctx)` over `h[:len(pid)]` (full prompt, not last-64), compares `>= thr`, sets `alpha_eff = alpha`. |
| `span_prune_memory.py:85` | Third call site: `memory_gate_value(h) >= brain.gate_threshold`. |
| `chat.py:51-52, 549-556` | Loads only the `"threshold"` float from `memory_gate_16k*.json`; defaults 0.65. |
| `compress_memory.py:78-119` | `calibrate_gate_for`: threshold = (1−target_tpr) percentile of **positive** prompt scores; reports `val_use_rate` but does not constrain it. `target_tpr=0.85`, `n_prompts=300` (1×) / 200 (`scale_memory_x10.py:131`). |
| `live.py:153-210` | `EpisodicMemory` supports `dense` and `sdr` keys; SDR sims are `overlap / sdr_k`, quantized in steps of 1/64. |
| `live.py:379-397` | `topk_neighbors` already computes the full similarity matrix in row chunks (`max_elems=8M`), then `topk`. So row sum/sumsq for `zmean` is nearly free relative to the existing sim pass. |
| `live.py:408-470` | Existing learned `MemoryGate` (7 features, logistic, standardised, `alpha_lo/alpha_max`) is used only by the live learner — a design precedent, not currently in `OwnBrain`. |
| `cortex_v2.py:237-250` | `OwnBrain.save()` persists store/docs only — the gate artifact is a separate sidecar; nothing validates that the artifact matches the loaded store. |

Artifacts: 1× compressed `threshold .5208, mem_use .853, val_use .653, 15936 eps`
(`cortex_v2/memory_gate_16k_compressed.json`); 10× `.5607, mem_use .845, val_use .895,
160864 eps` (`cortex_v2/memory_gate_16k_x10_compressed.json`). Note the 10× `val_use` is
reported as **.817** in `memory_x10_results.json` (`gate_x10_top1`) and **.895** in the
artifact — same protocol, different `n_prompts` (200 vs. earlier run) and/or pool. That
spread (~8 pts at budget ~15%) is itself evidence that the TPR85 threshold is unstable and
that the *negative* side needs to be the calibrated quantity.

### 2.2 Read-only probe (proposal basis)

Script: `C:\Users\User\AppData\Local\hermes\cache\scratch\gate_diag2.py` (outside the repo;
not a source change). It reproduces `compress_memory.calibrate_gate_for`'s prompt pools
exactly (first 4 `corpus_v2/stream/*.txt`, 30 k chars each → pos; `corpus_v2/val.txt`
400 k chars → neg; `_sentence_prefixes`, 200 prompts per class, `[:64]` tokens), runs the
real `OwnCortex` + `OwnBrain` with the 16k GELU cortex (+sleep LoRA), and computes per
prompt, over the last ≤64 positions:

- `s1_mean` — legacy feature (mean of per-position top-1 sim);
- `z_mean` — per position `z = (s1 − μ_rest)/σ_rest` where `μ_rest, σ_rest` are the mean/std
  of the **other N−1** similarities in the same row (top-1 entry excluded from the stats);
  prompt score = mean over positions;
- `margin38_mean` — mean over positions of `s1 − mean(ranks 3..8)` (max k=8);
- `margin2_mean` — mean over positions of `s1 − s2`;
- `*_max` — max over positions (tested and rejected, see below).

Command (98 s total for all four runs):

```
python3.13 gate_diag2.py cortex_v2/episodic_memory_16k_compressed.pt   f_x1_s11.json  x1  11 13
python3.13 gate_diag2.py cortex_v2/episodic_memory_16k_x10_compressed.pt f_x10_s11.json x10 11 13
python3.13 gate_diag2.py cortex_v2/episodic_memory_16k_x10_compressed.pt f_x10_s21.json x10 21 23
python3.13 gate_diag2.py cortex_v2/episodic_memory_16k_compressed.pt   f_x1_s21.json  x1  21 23
```

Results (AUC labels = prompt drawn from stored-book pool vs val pool; TPR@b = fraction of pos
prompts with score ≥ the neg (1−b) quantile):

| Store | Seeds | Feature | AUC | pos med | neg med | TPR@10% | TPR@15% | TPR@20% | TPR@30% |
|---|---|---|---|---|---|---|---|---|---|
| 1× (N=15,936) | 11/13 | `s1_mean` (current) | 0.707 | 0.5740 | 0.5371 | .43 | .48 | .52 | .57 |
| 1× | 11/13 | **`z_mean`** | **0.851** | 6.172 | 5.214 | .64 | .69 | .77 | .84 |
| 1× | 11/13 | `margin38_mean` | 0.857 | 0.0952 | 0.0591 | .66 | .79 | .80 | .89 |
| 1× | 21/23 | `s1_mean` | 0.648 | 0.5630 | 0.5392 | .27 | .36 | .41 | .51 |
| 1× | 21/23 | **`z_mean`** | **0.801** | 6.050 | 5.168 | .39 | .56 | .66 | .79 |
| 1× | 21/23 | `margin38_mean` | 0.783 | 0.0887 | 0.0588 | .37 | .56 | .63 | .78 |
| 10× (N=160,864) | 11/13 | `s1_mean` (current) | 0.549 | 0.6258 | 0.6136 | .18 | .26 | .29 | .39 |
| 10× | 11/13 | **`z_mean`** | **0.718** | 7.125 | 6.392 | .28 | .42 | .46 | .65 |
| 10× | 11/13 | `margin38_mean` | 0.701 | 0.0729 | 0.0555 | .32 | .36 | .46 | .61 |
| 10× | 11/13 | `margin2_mean` | 0.657 | 0.0362 | 0.0251 | .21 | .29 | .35 | .61 |
| 10× | 21/23 | `s1_mean` | 0.510 | 0.6146 | 0.6094 | .09 | .13 | .23 | .38 |
| 10× | 21/23 | **`z_mean`** | **0.719** | 7.047 | 6.334 | .28 | .36 | .44 | .62 |
| 10× | 21/23 | `margin38_mean` | 0.688 | 0.0755 | 0.0542 | .23 | .40 | .52 | .62 |

Bootstrap (500 resamples, 10× seed 11/13, labels resampled): `z_mean` AUC .718, 95% CI
[.668, .761]; `margin38_mean` .701 [.650, .749]; `s1_mean` .549 [.492, .603]; paired
`z_mean − s1_mean` diff 95% CI **[+0.102, +0.236]**.

Observations that shape the design:
1. **Top-1 saturates**: at 10× the top-1 medians of pos/neg are `.626/.614` and AUC collapses
   to ~.53 in this probe; `z` removes the shared upward drift and restores ~.72.
2. **`max` aggregation is the wrong direction**: `z_max` AUC .546 at 10× (vs .718 for mean);
   outliers are the norm as N grows. Mean over positions is right.
3. **`z`'s calibration threshold is not transferable across N**: neg (1−0.15) quantile is
   ~5.7–5.9 at 1× and ~7.3–7.4 at 10×, but is stable across seeds within a store (10×:
   7.32 vs 7.42, ~1.4%). ⇒ calibrate per store and store the threshold curve; do **not**
   hardcode or interpolate a universal threshold.
4. **Absolute numbers differ from `memory_x10_results.json`** (`gate_x1` AUC .784; my probe
   .71 for `s1_mean` at 1×). The probes use different store build/prompt count; within-probe
   comparisons are valid, absolute AUCs are not directly comparable. Flagged as a risk (§8).
5. **Cost is small**: the full 10× run (400 prompts × forward + full-row stats) took 7.9 s on
   the RTX 3050, ~4.7–6.2 s at 1×. Calibration fits comfortably in the 3-minute cap.

---

## 3. Exact feature specification

All features operate on `hw = h[-min(T, max_positions):]`, `max_positions=64`, inside
`torch.inference_mode()`, in float32 after `EpisodicMemory._sim_chunk` (which already divides
SDR overlaps by `sdr_k`). `N = len(memory)`.

### 3.1 `top1_mean` (legacy, default until a v2 artifact opts in)
`mean_t max_n s[t,n]`. Implemented by current `memory_gate_value`; must remain numerically
identical (§5, I1).

### 3.2 `zmean` (recommended primary, `gate_score_v2`)
Per query row `t` (rows processed in chunks of `max(1, max_elems // max(N,1))` rows, same
chunking rule as `topk_neighbors`, `max_elems=8_000_000`):

```
s        = sims_row.float()                 # length N
s1, i1   = s.max(dim=0)                     # top-1 value and index
if N <= 1:  z_t = 0.0
else:
    sum_r  = s.sum() - s1
    sq_r   = (s*s).sum() - s1*s1
    mu     = sum_r / (N - 1)
    var    = max(sq_r / (N - 1) - mu*mu, 1e-12)
    z_t    = (s1 - mu) / sqrt(var)
```

`score = mean_t z_t`; `score = 0.0` if `N == 0`, `T == 0`, or the store/h is invalid.
Notes:
- The top-1 entry is excluded from `mu`, `var` so small stores do not self-suppress the score
  (including it in the diagnostic gave similar 10× numbers, but is wrong at small N).
- No top-k is needed for scoring: max + sum + sumsq only. This is *cheaper* than the
  `topk(k=1)` call path in the current implementation (same full sim pass, one fewer topk).
- `var` floor `1e-12` prevents `0/0` on duplicate keys. `s1` is in `[0, 1]` for SDR (dense
  cosine can be negative; formula still applies).
- `zmean` is unitless. Typical 10× values: neg median ~6.3–6.4, pos ~7.0–7.1.

### 3.3 `margin38` (fallback / comparison)
`m_t = s1 − mean(top[2:min(8,N)])` (ranks 3..8, 6 terms; requires top-k k=8 → `topk_neighbors(hw, k=8)`);
`score = mean_t m_t`. For `N < 3`, fall back to `s1 − s2` if `N ≥ 2` else `0.0`. SDR-unit
values (1/64 grid); 10× pos med .073, neg med .055.

### 3.4 `logistic` (Phase 2 only, not on the root path)
Logistic over standardized `[z_mean, margin38_mean, margin2_mean]` (optionally cortex
`base_entropy` at the last position), parameters + mean/std stored in the artifact, fit on a
book-disjoint calibration split with `pos` vs `neg` labels or correctness labels. Explicitly
**not** part of Round 1 build; see §7 for the acceptance bar before it may replace `zmean`.

**Feature selection is recorded in the artifact and read at load; the feature name is a
required field in v2 artifacts.** If absent → legacy `top1_mean` (v1 behavior).

---

## 4. API and compatibility changes (build-ready, minimal)

Targeted edits, all in `cortex_v2.py` unless noted. No store-format change.

1. **Constructor** (`cortex_v2.py:124-134`): add keyword-only `gate_feature="top1_mean"` and
   optional `gate_calibration=None` (dict). Valid set `{"top1_mean","zmean","margin38"}`;
   unknown → raise `ValueError` at construction (fail loud, not at first gate call).
2. **Single scorer**:
   - `OwnBrain.memory_gate_score(h, max_positions=64, feature=None) -> float` — dispatch on
     `feature or self.gate_feature`; all feature math lives in one helper
     `_gate_score_top1 / _gate_score_zmean / _gate_score_margin38` (shared sim-pass helper
     returning row `s1, mu, sigma` avoids three passes).
   - `OwnBrain.memory_gate_value(h, max_positions=64)` — **backward-compatible name**:
     delegates to `memory_gate_score(h, max_positions=max_positions)` (so any caller that
     compares to `brain.gate_threshold` stays in the artifact's units). Keep
     `memory_gate_top1(h, max_positions=64)` as the explicit legacy computation, and document
     that in v1 mode `memory_gate_value` is bit-identical to today's.
   - `OwnBrain.gate_use(h, max_positions=64) -> tuple[bool, float]` — single place for the
     `threshold is None or score >= threshold` rule (also handles empty-store short-circuit:
     `(False, 0.0)`).
3. **Route all call sites through `gate_use` / `memory_gate_score`**:
   `effective_alpha` (`cortex_v2.py:230-235`), `generate_text` (`:375-376`), `ask` (`:423-425`),
   `verifier.continuation_logprob` (`verifier.py:105-113`), `span_prune_memory.py:85`. The
   verifier must stop re-deriving the decision and call `brain.gate_use(h_ctx)` (its
   `h[:len(pid)]` slicing is unchanged — see §8 risk on position window mismatch).
4. **Calibration function** (`compress_memory.py:78-119`): add
   `calibrate_gate_for(mem, cortex, feature="zmean", val_false_use_budget=None, n_prompts=300, ...)`
   returning the existing keys **plus** `feature`, `val_false_use_budget`, `thresholds`,
   `tpr_at_budget`, `holdout_val_use_rate`, `episodes`, `key_mode`, `sdr_k`, `dim`,
   `n_prompts`, `seeds`, `split`. When `val_false_use_budget is None`, preserve the exact
   legacy TPR85 top-1 behaviour (v1 callers: `scale_memory_x10.py:131`,
   `reencode_memory.py:116` unchanged).
5. **Artifact loading helper** (`cortex_v2.py`, e.g. `load_gate_artifact(path)`): returns dict;
   `apply_gate_artifact(brain, art)`: sets `gate_feature`, `gate_threshold`, `gate_calibration`;
   in `strict=True` mode raises if `art.get("episodes")` differs from `len(brain.memory)` by
   more than 5% or if key_mode/sdr_k/dim mismatch; otherwise warns once. `chat.py:549-556` uses
   it and prefers `memory_gate_16k_compressed_v2.json` then falls back to the v1 file.
6. **New artifact files (v1 untouched)**: `cortex_v2/memory_gate_16k_compressed_v2.json`,
   `cortex_v2/memory_gate_16k_x10_compressed_v2.json`. Existing `memory_gate_16k*.json` remain
   semantically and byte-wise untouched; `_archive/` copies not needed.
7. **No signature breaks**: `own_brain.save()` unchanged; `ask()` keeps `confidence` keys
   (`memory_gate`, `used_memory`) and adds `"gate_feature"`; `effective_alpha` signature is
   untouched.

### 4.1 Artifact schema v2 (exact keys)

```json
{
 "schema": 2,
 "tag": "16k_x10", "store": "x10_surprise_50",
 "feature": "zmean",
 "threshold": 7.3237,
 "val_false_use_budget": 0.25,
 "method": "neg_quantile_budget",
 "thresholds": {"0.10": 8.0, "0.15": 7.3237, "0.20": 7.10, "0.25": 6.95, "0.30": 6.80},
 "tpr_at_budget": {"0.10": 0.28, "0.15": 0.42, "0.20": 0.46, "0.25": 0.55, "0.30": 0.65},
 "val_use_rate_calib": 0.25, "val_use_rate_holdout": 0.24, "mem_use_rate": 0.55,
 "episodes": 160864, "dim": 768, "key_mode": "sdr", "sdr_k": 64,
 "calibration": {
   "pos_pool": "corpus_v2/stream/*.txt[:4]", "neg_pool": "corpus_v2/val.txt",
   "split": "neg odd/even by index; seed_calib=11, seed_holdout=23",
   "n_prompts": 300, "max_positions": 64, "max_tokens": 64,
   "cortex_checkpoint": "runs/abl_16k_fullkv_gelu_full/best.pt",
   "lora": "sleep_lora.pt", "cortex_sha256": "<sha256 of best.pt>",
   "scorer_version": "gate_score_v2"
 },
 "legacy": {"threshold_top1": 0.5607, "val_use_rate_top1": 0.895,
            "mem_use_rate_top1": 0.845}
}
```
(The numeric threshold/tpr values above are illustrative from the probe's budget table;
the builder must emit the values computed by the real calibration run at n=300.)

---

## 5. Calibration protocol (1× and 10×)

### 5.1 Shared protocol
1. Pools identical to today's (`compress_memory.py:87-94`): pos = sentence prefixes of first
   four `corpus_v2/stream/*.txt` (30 k chars each); neg = sentence prefixes of
   `corpus_v2/val.txt` (400 k chars). `max_tokens=64`, `max_positions=64`, `n_prompts=300`
   per class.
2. **Deterministic split of the negative pool**: draw 2·n_prompts negatives with a fixed seed
   block, split **even/odd indices** into `neg_calib` (n) and `neg_holdout` (n); pos pool
   likewise split (for TPR reporting only, not used to fit the threshold). Threshold is fit on
   `neg_calib` only; `val_use_rate_holdout` is reported as the unbiased false-use estimate.
   (Fixed seeds: calib 11, holdout 23; document in artifact.)
3. **Threshold rule with the budget** (`neg_quantile_budget`): let `k = floor(budget * n_calib)`.
   Sort `neg_calib` descending; `t* = neg_sorted[k]` if `k < n` else `max(neg)+eps`. Then by
   construction `#{sn >= t*} ≤ k` (ties included, so empirical FPR ≤ budget, possibly strictly
   less when ties are heavy — report `achieved_val_use_calib` and `tie_count`). TPR =
   `mean(sp >= t*)`. Emit `thresholds` for budgets `{.10,.15,.20,.25,.30,.40}` so the budget
   can be changed later without a GPU run, plus the chosen `threshold`.
4. **Choose the operating budget by a pre-registered sweep**: evaluate gated `cloze_mc`
   (`eval_on_cloze`, 96 tasks) at each budget and pick the **smallest budget whose gated
   accuracy is within 1 task (/96, ≈1.0 pt) of the uncalibrated baseline** (1× 36.5%,
   10× 35.4%); tie-break by lower `used`. Record the sweep table in the artifact
   (`"budget_sweep"`). Until that sweep is run, default `val_false_use_budget = 0.25`
   (10× probe: TPR ≈ .55, expected cloze `used` ≈ 50–55/96, matching the margin-.08 point
   that preserved 35.4% at 58/96 used). **Do not** ship a budget below .20 without the sweep.
5. **No threshold reuse across stores**: run steps 1–4 separately at 1× and 10× (and at any
   future N); v2 artifact records `episodes`; loader enforces §4.5.

### 5.2 Per-scale expectations / acceptance ranges
| | 1× (N=15,936) | 10× (N=160,864) |
|---|---|---|
| `zmean` calibration AUC (n=300, seed 11/13) | expect 0.78–0.87 | expect 0.68–0.76 |
| chosen-budget holdout FPR | ≤ budget + 0.03 | ≤ budget + 0.03 |
| selected TPR at budget .25 (probe-guide) | ~0.78–0.84 | ~0.50–0.60 |
| gated cloze | ≥ 35/96 (36.5% baseline) | ≥ 34/96 (35.4% baseline) |
| calibration runtime | ≤ 20 s GPU | ≤ 30 s GPU |
These are acceptance *ranges* measured from the probe, not hard thresholds except the
holdout-FPR and cloze rows.

---

## 6. Invariants

- **I1 Legacy equivalence.** With `gate_feature="top1_mean"` (default) or a v1 artifact,
  `memory_gate_value` / `effective_alpha` / `ask` / `verifier` produce scores equal to the
  pre-change implementation to within `1e-6` for any `N ≥ 1`, `T ≥ 1`, and exactly `0.0` for
  `N == 0`, `T == 0`, or exception paths.
- **I2 Determinism & parity.** Same `(store, h, feature, max_positions)` → identical score
  across calls. CUDA (SDR keys fp16) vs CPU (fp32) score difference ≤ `1e-3`; if the artifact
  threshold is within `1e-2` of a prompt score, both devices must agree on `gate_use`
  (test forces thresholds away from ties).
- **I3 Finiteness.** Score is always finite (no NaN/Inf) and `0.0` for empty store, empty `h`,
  `N == 1`, or duplicate-key rows (`var` floor).
- **I4 Gate is a pure enabler.** Gate can only return `alpha_eff ∈ {0, alpha}`; it never
  changes `alpha`, `k`, `temp`, store contents, or the exact-channel priority
  (`cortex_v2.py:370-373`). Exact override at `exact_thresh=0.97` in `generate_text`/`ask`
  and `_exact_memory_match` semantics are untouched.
- **I5 Single decision rule.** `generate_text`, `ask`, `effective_alpha`, `verifier`, and
  `span_prune_memory` all call `brain.gate_use`; `alpha_eff > 0 ⇔ gate_use == True`. No
  duplicated `>= threshold` comparisons remain outside `gate_use`.
- **I6 Artifact validity.** Loader rejects unknown `feature`, missing `threshold`, or
  `episodes` mismatch > 5% in strict mode; warns and continues in lenient mode (default for
  chat) but prints the mismatch. `threshold` must be the entry for `val_false_use_budget` in
  `thresholds`.
- **I7 Backward compat / no collateral.** `EpisodicMemory` .pt format, save/load, meta, docs,
  `key_mode`/`sdr_k` unchanged; v1 gate JSONs unchanged; `qa_set*` lexical/QA benchmarks,
  `benchmark_v2_results*` and chat smoke behavior unchanged with v1 artifacts. Removing the
  v2 files reverts behavior fully.
- **I8 Footprint.** Gate scoring stays within the existing sim-pass chunking
  (`max_elems=8M`): no full `(T, N)` tensor materialized; peak extra memory ≤ 64 MB at
  T=64, N=160,864; measured gate cost at 10× ≤ 1.5× current `memory_gate_value` on the same
  device (expected < 1.1×: no topk, just sum/sumsq).
- **I9 Confidence/telemetry.** `ask()["confidence"]` keeps `memory_gate` and `used_memory`
  keys; `memory_gate` is in the artifact's feature units and `gate_feature` is added so a
  consumer cannot silently mistake z-units for sim-units. `ConfidenceMonitor` features are
  unaffected (they use `query_probs` `max_sim`/`sim_margin`, not the gate).

---

## 7. Edge cases and test approach

All tests are read-only w.r.t. artifacts; unit tests construct synthetic `EpisodicMemory`
stores (dense and SDR) + random hidden states, and run on CPU. Integration tests use the
real 1×/10× artifacts on GPU under the 3-minute cap. Proposed file (build phase):
`tests_gate_v2.py` (plain asserts, `python3.13 tests_gate_v2.py`), plus JSON results.

| # | Case | Expected behavior | Test approach |
|---|---|---|---|
| 1 | Empty store (`N=0`) | `score=0.0`, `gate_use=(False,0.0)`, `effective_alpha=(0.0,0.0)` | Synthetic `EpisodicMemory(dim=768)`, random `h`; assert no exception and exact 0.0 for all features. |
| 2 | Single episode (`N=1`) | `zmean=0.0` (no `N−1`); `margin38=0.0`; `top1_mean=s1`; `gate_use` uses artifact threshold normally | Store with one key; query = that key and a random key; assert finite, no div-by-zero, `z=0.0`. |
| 3 | Tiny store `N=2,3,7,8` | `zmean` uses `N−1`; `margin38` reduces k to `min(8,N)`, then `s1−s2` for `N=2`, `0.0` for `N=1` | Loop N; compare `zmean` against a pure-Python/NumPy reference formula on the same sims (`rtol=1e-5`). |
| 4 | All-identical / duplicate keys | `var=0` → floor `1e-12`, score finite (large positive); no NaN | Store = same key×64; query = that key; assert `math.isfinite`, record value; ensure artifact threshold test still booleans. |
| 5 | `N` much larger than `max_elems` chunk (`chunk=1` row) | Same score as unchunked reference (sums accumulate in float32 row-wise; tolerance 1e-4) | N=20,000 dense keys, T=8; compare default `max_elems=8M` vs forced `max_elems=1024` (chunk=1) — catches sum/sumsq accumulation or row-slicing bugs. |
| 6 | Hidden-state shapes: `T=0`, `T=1`, `T=63`, `T=300`, `T=2000` | Uses last `min(T,64)`; `T=0` → 0.0; score equals mean over last 64 for long input | Feed `h` tensors of each length with known rows; assert equality with manual mean of `z` over `h[-64:]` and 0.0 for empty. |
| 7 | Non-finite input (`h` contains NaN/Inf) | `score=0.0` (guard in scorer), no propagation into `alpha_eff`/cache | Insert NaN row in `h`; assert 0.0 and `gate_use False`; also `torch.full(..., float('nan'))`. |
| 8 | Quantized SDR ties at threshold (1/64 grid) | Rule `score >= thr`; threshold selection is tie-safe (`#{sn>=t*} ≤ floor(budget*n)`); `gate_use` true on exact equality | Store where neg scores are exact multiples of 1/64; run `calibrate_gate_for` budget loop; assert achieved FPR ≤ budget for budgets {.01,.1,.15,.25,.5} and boundary prompt with score == threshold returns True. |
| 9 | Budget extreme / infeasible: `budget=0`, very small so `k=0`, `budget ≥ 1` | `k=0` → threshold = max(neg)+eps, TPR may be 0, `achieved_val_use_calib=0`; no `IndexError`; `budget=1` → threshold = min(neg) (or lower), TPR ~1; record `achieved` vs requested | Call `calibrate_gate_for` with synthetic score lists (or stubbed scorer) for each budget; assert no exception, `val_use_rate ≤ budget`, warnings flagged in result. |
| 10 | Calibration pool degenerate: prompt yields <2 tokens, or no prompts survive encode | Skipped like today (`len(ids)<2 → continue`); if pos empty → legacy `fallback` dict with feature recorded; no NaN thresholds | Stub `_sentence_prefixes`/encode to return short sequences and empty lists; assert `method=="fallback"` and finite threshold. |
| 11 | Store/artifact scale mismatch | Strict: raise `ValueError`; lenient: warn + use artifact threshold, record `loaded_episodes` vs `artifact_episodes` | Load x10 v2 artifact against 1× store and vice versa; assert strict raises, lenient returns warning string; assert chat path never crashes. |
| 12 | Legacy v1 artifact & no-artifact default | `feature` absent → `top1_mean`, scores byte-equal to baseline; no artifact → default threshold 0.65 as today | Load `memory_gate_16k_compressed.json` and a nonexistent path; compare scores on 20 fixed prompts against recorded baseline (`pre_change_gate_scores.json` captured before the edit). |
| 13 | Legacy code paths still consistent (eval/`ask`/`span_prune`) | `verifier.alpha_eff > 0` iff `brain.gate_use` true; `ask()["confidence"]["used_memory"]` matches `generate_text`'s branch on the same prompt | Integration: run `candidate_scores` and `ask` on 10 fixed prompts; assert per-prompt boolean equality between the three call sites and `used` counts equal `eval_on_cloze`'s. |
| 14 | Artifact ↔ feature coupling: zmean artifact but `gate_feature` left at default | Loader sets `brain.gate_feature` from artifact; if a caller overrides `gate_feature` explicitly to `top1_mean` with a zmean threshold → constructor/loader raises on mismatch (or requires `force_units=True`) | Construct `OwnBrain(..., gate_feature="top1_mean")`, apply zmean artifact; assert error message names units mismatch. |
| 15 | Device parity & 4 GB CUDA | CPU vs CUDA scores within 1e-3; chunked loop memory bounded; no OOM at 10× | Run edge 5 with N=160,864, T=64 on CUDA and CPU (SDR keys fp16 on CUDA, fp32 CPU); compare per-prompt scores; record `torch.cuda.max_memory_allocated()` and wall time. |
| 16 | Incremental/chunked build uses a stale x10 artifact | `episodes` differs >5% → lenient warning; no crash; explicit re-run of calibration documented | Load x10 artifact, truncate store to 80,432 eps; assert warning and `top1_mean` fallback still returns finite scores under both features. |
| 17 | Exact-channel precedence with new gate | When exact channel matches, output is one-hot exact regardless of gate score; gate score not required to be computed on that step; `zmean` never changes exact path | Build 1× store with an exact episode; prompt = stored prefix; assert generated first token equals stored token even with an artificially gigantic threshold (`gate_use` False) — exact path still fires. |
| 18 | Whitespace/empty prompt in `ask`/`generate_text` | `cortex.encode("")` → `[]` → prompt `[0]`; gate computed on 1 row; response unchanged structure | Call `ask("")` and `generate_text("")` under v1 and v2 artifacts; assert return dict keys/answer type unchanged and no exception. |

Not covered here (other council roles): context >256 RoPE truncation/span semantics, dual-channel
persistence, pruning, store save/load. Gate tests must not silently change those.

---

## 8. Risks, unknowns, and what would change my mind

1. **Signal is genuinely weaker at 10× (AUC ~.72 not ~.85).** Normalizing fixes the drift, not
   the collision density. If the chosen budget forces TPR below ~0.35 at 10× and gated cloze
   loses >1 task, the right response is not a looser gate but a *denser-store* root fix
   (per-document retrieval before gating, SDR `k`/`sdr_k` re-tune, key whitening, or splitting
   the primary channel by doc cluster). Evidence that would trigger this: sweep table showing
   monotone cloze decline with tighter budget on 10×.
2. **Probe vs. reported numbers discrepancy.** My probe's 1× top-1 AUC (.648–.707) is below the
   reported `.784` (`memory_x10_results.json`), likely because the 16k compressed store was
   rebuilt at 18:43 and/or prompt count differs. Comparisons *within* this probe (z vs top-1)
   are controlled and bootstrap-separated, but absolute AUC acceptance ranges in §5.2 must be
   re-baselined by the builder on the exact artifact being calibrated.
3. **Only 96 cloze tasks and 60 memory/36 unseen split.** One task = 1.04 pt; the budget sweep
   cannot resolve accuracy differences below ~1 task. The sweep's tie-break rule (smallest
   budget within 1 task) is deliberately conservative but noisy. Evidence that changes the
   plan: a second eval set (paraphrase/QA) or repeated seeds showing the chosen budget hurts
   elsewhere.
4. **Negative pool represents "unseen" loosely.** `val.txt` is a single held-out slice; a
   10× store containing 40 books may have different density-vs-unseen tradeoff than a user
   prompt. Round-2/domain review should ask whether neg should include unseen *books* not in
   `val.txt` and OOD prompts. What changes my mind: holdout FPR at the chosen threshold exceeds
   budget by >5 pts on a fresh book-disjoint neg set.
5. **Row-stats composition drift during online writes.** `z` is normalized against the current
   store; appending episodes changes `mu/sigma` for all future queries. Calibration is only
   valid for the store at calibration time. The `episodes` check + recalibration-after-build
   rule covers it; a future "recalibrate after every 25% growth" hook is out of scope.
6. **Position-window mismatch.** `OwnBrain` gates on the last ≤64 rows of whatever `h` it is
   given; `verifier` passes the full prompt (`h[:len(pid)]`), so with prompts >64 tokens the
   verifier averages a different window than chat. This predates the proposal; the probe used
   last-64 consistently. Builder should either make `verifier` use `h[-64:]` (behaviour change,
   needs 1× eval re-baseline) or document the difference. Recommendation: keep `verifier`
   as-is for this build (avoid moving eval baselines), record the mismatch in `DECISIONS.md`.
7. **Cost of full-row stats on CPU-only fallback.** The 4 GB GPU is the happy path. On CPU at
   10×, 64 × 160k × 768 MACs per prompt is heavy; the existing `memory_gate_value` already
   pays the same sim cost, so the marginal cost is small, but I have not measured CPU-only
   wall time. What changes my mind: measured gate cost >1.5× baseline → switch default to
   `margin38` (k=8 topk; same sim pass, no sumsq) and keep `zmean` opt-in.
8. **Learned gate temptation.** A logistic fit on 60/36 labeled prompts risks overfitting and
   cannot be justified by AUC alone. Only accept if cross-seed/book CV shows ≥ +0.03 AUC over
   `zmean` with disjoint bootstrap CI *and* no cloze regression *and* a stored calibration
   object. Otherwise stay with `zmean`.
9. **Ties / SDR quantization.** Scores live on a 1/64 grid; budgets below ~5% can be
   unattainable exactly (step size 1/n). The tie-safe threshold rule avoids exceeding budget
   but can silently make TPR 0. Report `achieved_val_use_calib` and `tie_count`; never claim
   budget adherence without them.

---

## 9. Build-phase plan and acceptance checks (for the builder, not this round)

Suggested edit order (single builder, after consensus):
1. `cortex_v2.py`: add `_gate_stats_row` helper + `_gate_score_top1/_zmean/_margin38`,
   `memory_gate_score`, `memory_gate_top1`, `gate_use`, `gate_feature` kwarg, artifact loader;
   make `memory_gate_value` delegate; route `effective_alpha`, `generate_text`, `ask`.
2. `verifier.py:105-113` and `span_prune_memory.py:85`: call `brain.gate_use` /
   `memory_gate_score`.
3. `compress_memory.py:78-119`: `feature` + `val_false_use_budget` + split/tie-safe quantile;
   leave legacy path byte-identical when `val_false_use_budget is None`.
4. `chat.py`: prefer `_v2.json`, call `apply_gate_artifact`, print feature in `/own` status.
5. New `tests_gate_v2.py`; run on CPU then GPU; write results JSON under the run dir.

Acceptance (all must hold for merge):
- `PYTHONPATH=. python3.13 tests_gate_v2.py` passes all edge cases above; results file lists
  pass/fail per case id and the measured latency/memory.
- `python3.13 - <<'PY'` style baseline check: 20 fixed prompts through `OwnBrain` before/after
  give equal `top1_mean` scores (≤1e-6) and identical `gate_use`.
- 1× and 10× v2 artifacts exist with correct schema; 10× held-out val FPR ≤ chosen budget+0.03;
  AUC in expected ranges on the *actual* rebuild; sweep table recorded.
- Gated cloze: 1× ≥ 35/96 at 36.5% baseline; 10× ≥ 34/96 at 35.4% baseline; `used` reported.
- `qa_set*.json` / lexical baseline outputs unchanged; `chat.py` loads v1 if v2 absent.
- Total GPU time for calibration + cloze sweep ≤ 3 min (expected ≈ 15–30 s based on 7.9 s
  probe for 400 prompts and 14.8 s finalize in `memory_x10_results.json`).

---

## 10. Evidence appendix (commands and raw highlights)

```
$ grep -n 'memory_gate_value\|effective_alpha' cortex_v2.py
214:    def memory_gate_value(self, h, max_positions=64):
230:    def effective_alpha(self, h, alpha=None):

$ grep -n 'calibrate_gate_for' compress_memory.py scale_memory_x10.py verifier.py span_prune_memory.py
compress_memory.py:78:def calibrate_gate_for(...)
compress_memory.py:103:  out.append(brain.memory_gate_value(h, max_positions=64))
compress_memory.py:236:  gate_info = calibrate_gate_for(store, cortex)
scale_memory_x10.py:131: gate = calibrate_gate_for(pruned, cortex, target_tpr=0.85, n_prompts=200)
```

Probe outputs (full JSON in `scratch/f_x1_s11.json`, `f_x1_s21.json`, `f_x10_s11.json`,
`f_x10_s21.json`): see table §2.2; bootstrap cited above was computed from `f_x10_s11.json`
(500 resamples, seed 0). x10 calibration+cloze cost baseline: `"seconds_finalize": 14.8`
(`memory_x10_results.json`).

---

### One-line handoff to Round 2
> Adopt `zmean = mean_t (s1 − μ_rest)/σ_rest` (top-1 excluded from row stats) with a
> per-store, tie-safe negative-quantile threshold at an explicit `val_false_use_budget`
> (default 0.25 pending a cloze sweep), legacy `top1_mean` default for v1 artifacts, new
> `_v2.json` sidecars, and one shared `gate_use` call path across chat/eval/ask/prune.
