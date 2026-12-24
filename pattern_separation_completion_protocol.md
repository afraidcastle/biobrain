# E2 — Pattern separation and pattern completion testbed (pre-registered protocol, card `t_dfc29030`)

Parent context: `neuroscience_memory_review.md` section E2; E1 results
`oracle_memory_ceiling_results_mid.md` (commit `c3c4177`: the 2L/8k backbone can exploit
directly supplied memory at 94.5–95.7% while wrong-book / no-oracle are 0% → memory
delivery/selectivity is the bottleneck); parent key/read primitives in `plastic_8k.py`
(`FastWeightLayer` bio key path, `dual_trace_read`) and `plastic_8k_2l.py`.

**Status.** Every constant, stream rule, condition, metric, contrast, verdict rule and the
port gate below was fixed in `pattern_separation_completion.py` and
`configs/pattern_separation_completion.json` **before any evaluation run** of this card.
The synthetic grid is deterministic (CPU, fixed seeds), so "local fast/synthetic results"
is the full pre-registered synthetic result; there is no train/test budget to tune.
The Results are reported in `pattern_separation_completion_results.{json,md}` (appended
after the run; nothing in this file is re-tuned after seeing any number).

No text / dev / frozen-suite / task files are read by this testbed (no v1/v2 suite access,
no frozen-suite leakage risk). Local only: no rent, no push, no subagents, no docs/website
edits. Parent modules `plastic_8k.py`, `plastic_8k_2l.py`, `plastic_8k_2l_gate.py`,
`oracle_memory_ceiling.py` are not mutated by E2.

## Question and falsification logic

Do the **current k-WTA(32/64) key codes** of the parent bio plastic pathway separate
overlapping stored contexts, and do they support **pattern completion** from a partial
cue? If they do not, do **sparser / higher-dimensional decorrelated codes** and/or an
**iterative completion readout** fix it?

- If current k-WTA(32/64) codes show high pairwise code overlap across *distinct*
  contexts (ρ=0) and no sparse/high-d code or completion readout improves pattern
  completion at the operating point → the separation/completion concern is supported and
  the geometric setting to port (if any) is identified.
- Falsification: current codes separate distinct contexts well (low pairwise overlap at
  ρ=0) **and** no sparse/high-d code / cleanup readout gives a completion advantage at
  the operating point (CIs include 0) → the E2 hypothesis is falsified; report an honest
  negative and do **not** port.

## 1. Controlled associative-memory testbed (synthetic, seed 20261224)

No text is used. All randomness comes from `numpy.random.SeedSequence` streams derived
from the master seed **20261224**; **5 independent worlds** `world ∈ {0..4}` are the
statistical clusters (`SeedSequence([20261224, 7, world])` spawns child streams tagged
`store`, `cue`/eval, `shuffled`, `encoder`, `random_codes`). Store sets and eval streams
are disjoint by seed: store supports come from the `store` stream; cue masks / shuffled
cues come from separate `eval` streams; no cue mask or shuffled pattern is ever drawn
from a store stream, and shuffled-cue patterns are asserted disjoint from all stored
supports in their (world, ρ) store.

### Stored patterns (values) and controlled overlap

- Stored raw patterns are binary vectors `x ∈ {0,1}^{D}` with **D = D_RAW = 1024** and
  **a = A_RAW = 32** active dims (active fraction **3.125%**).
- **Overlap rungs** ρ ∈ {0, 0.1, 0.2, 0.4}: for each (world, ρ) a store of
  `N_MAX = 256` patterns is generated with a shared core of `c = round(ρ·a)` active dims
  common to every pattern in that store; each pattern = core ∪ random `(a − c)` dims
  from the complement. ρ=0 → independent 32-subsets. Expected measured input pairwise
  overlap ≈ ρ (chance term included; measured value is reported, not assumed).
- **Capacity curve** `N ∈ {8, 16, 32, 64, 128, 256}`: the store at capacity N is the
  first N patterns of the same `N_MAX` store (nested prefixes), so capacity curves are
  paired within a world.

### Key → value associations, memory, cue, completion

- Each stored item is a **key → value association**: key `k_i = E(x_i)` (encoder below),
  value `v_i = x_i` (the stored raw pattern itself, auto-associative pattern
  completion). `S` is a fast-weight/associative state over all N items written in fixed
  order `0..N-1`:
  - bio / dense Hebbian: `S = Σ_i v_i k_iᵀ`; read `r = S c` (signed dense) or the parent's
    normalized coincidence read `r = S c / (Σ_i k_i·c + ε)` (non-negative sparse keys,
    `ε = 1e-8`, equals `dual_trace_read`'s score/count normalization at zero decay).
  - `generic_delta`: Δ-rule `S ← S + η (v_i − S k_i) k_iᵀ` per item, `η = 1.0`; read
    `r = S c` (no gate, no sparsity, no dual trace).
- **Partial/noisy cue**: for probe item j, mask (set to 0) a random `round(m·a)` of its
  active raw dims, `m ∈ {0, 0.25, 0.5}` (m=0 clean cue, m=0.5 half the pattern removed),
  then encode the cue with the same encoder: `c = E(cue_raw)`. Every stored item is
  probed at every (ρ, m, N) cell.
- **Decode** (all scale-free): top-1 = `argmax_i cos(r, v_i)` over the N stored value
  patterns; full-pattern exact = the top-a (a=32) dims of `r` equal the stored pattern
  support exactly; NLL = `−log softmax_i(τ·cos(r, v_i))_j` at the true item j with
  **τ = 10.0**.
- **Raw readout** = one linear state read from the cue code as above.
- **Completion readout** `completion_iter3` (**K = 3 iterations**, pre-registered within
  1–5): `p_0 = top-a binary(r_0)`; for t = 1..3: `c_t = E(p_{t−1})` (same encoder),
  `r_t = read(S, c_t)`; decode from `r_3`. It uses **only the state and the encoder** —
  no stored-value dictionary lookup (the nearest-stored-pattern dictionary *is* what
  top-1 measures; adding it as the readout would make top-1 trivially the same number).
  Not defined for the `random_codes` floor control (its encoder is not input-driven).

## 2. Encoders / codes compared (≤ 4 conditions + controls)

**Codes are fixed random — nothing in E2 is trained.** The projection for each
(world, condition) is drawn from its own seeded stream. The testbed isolates *code
geometry* (dimension d, sparsity k, nonnegativity, projection decorrelation) from
learning; the parent's trained `w_k` is not modelled (a geometric lower bound below
addresses the "a learned projection could fix it" objection).

| condition | role | d | k | active frac | encoder (fixed random) | read |
|---|---|---|---|---|---|---|
| `current_kwta64` | baseline condition | 64 | 32 | 50% | Gaussian R (1024→64) → softplus → k-WTA top-32 → L2 norm (parent `FastWeightLayer` bio key ops) | normalized |
| `sparse_highd_256_16` | condition | 256 | 16 | 6.25% | Gaussian R (1024→256) → softplus → top-16 → L2 norm | normalized |
| `sparse_highd_512_16` | condition | 512 | 16 | 3.125% | Gaussian R (1024→512) → softplus → top-16 → L2 norm | normalized |
| `generic_delta` | architecture control | 64 | dense signed | 100% | Gaussian R → L2 norm; Δ-rule memory | linear `S c` |
| `random_projection_dense64` | decorrelation control | 64 | dense signed | 100% | Gaussian R → L2 norm; Hebbian memory | linear `S c` |
| `orthogonal_sparse_256_16` | decorrelation control | 256 | 16 | 6.25% | semi-orthogonal R (QR of Gaussian, orthonormal rows) → softplus → top-16 → L2 norm | normalized |
| `random_codes_256_16` | floor control | 256 | 16 | 6.25% | random 16-of-256 codes independent of x; cue = independent random code | normalized |

- Gaussian entries `σ = 0.4/√a` so the pre-activation `z = x Rᵀ` has per-dim std 0.4 — the
  parent `w_k·LN(h)` init scale (`0.02·√384 ≈ 0.39`). Softplus is monotone, so the top-k
  support is the top-k of `z`; `.k` on softplus values then L2 normalize, exactly the
  parent's three key lines.
- `semi_orthogonal` rescales the orthonormal rows so `z` has the same per-dim std 0.4.
- LayerNorm on the raw binary pattern is **omitted** (documented limitation): in the
  parent, `h = ln(x)` is applied to dense transformer hidden states; applying LayerNorm
  to a sparse 0/1 pattern would subtract a constant (a/D) and add a fixed per-row bias
  `−mean·R1/std` to every item, an artifact of the synthetic input rather than the key
  geometry. The key ops themselves are unit-tested to equal the parent
  `FastWeightLayer` bio key code for the same weights (test
  `test_encoder_matches_parent_fastweightlayer_key_path`).
- **Analytic geometry floor (diagnostic, pre-registered).** For *any* assignment of N
  support sets of size k over d dims — learned or random, no assumption on shared structure —
  the mean pairwise support overlap is bounded below: `overlap/k ≥ max(0, N·k/d − 1)/(N−1)`
  (balanced-load / pigeonhole; ρ-independent). At N=32: `current_kwta64` (k=32,d=64) ≥
  **0.484**; `sparse_highd_256_16` ≥ **0.032**; `sparse_highd_512_16` ≥ **0.000**. No
  learned projection can escape this bound; the reported bound is the idealized binary-code
  floor for the *support overlap*, and the measured support overlap is reported next to it
  (a real-valued softplus-weighted code's cosine is ≈ its support overlap when weights are
  near-uniform, and is reported separately).
- **Geometry-only diagnostic** `geometry_randomcodes_256_16` (not a condition, no
  encoder): random 16-of-256 codebook, cue = stored code with `round(m·16)` active dims
  masked → reference for what pure k/d geometry supports.

## 3. Metrics / separation index

Computed on the **N = 32** store of each (world, ρ) (`separation_store_n = 32`, all
C(32,2)=496 pairs):

- `input_overlap(ρ)`: mean `|x_i ∩ x_j| / a` of stored raw patterns.
- `code_cos(ρ)`: mean pairwise cosine of stored keys (primary separation quantity).
- `code_support_overlap(ρ)`: mean `|supp_i ∩ supp_j| / k` (binary/sparse keys only).
- **separation margin** `= code_cos(ρ) − code_cos(0)` (how much input similarity leaks
  into code overlap; lower = better separation) and
  **d′** `= (mean cos_ρ − mean cos_0)/sqrt(0.5(var_ρ + var_0))`.
- distributions: mean, std, q05/q50/q95 over the 496 pairs per world, then mean over
  worlds; `pigeonhole_bound(N, k, d) = max(0, N·k/d − 1)/(N−1)` (analytic support-overlap
  floor for ANY k-of-d code assignment, ρ-independent) per condition.

Primary separation endpoint: `code_cos(0.4)` at N=32; secondary: `code_cos(0)`, margin,
d′, support overlap, measured input overlap, bound.

## 4. Pre-registered endpoints, contrasts, controls, statistics

- **Operating point**: ρ = 0.4 (similar contexts), cue mask = 0.25, capacity N = 32 →
  5 worlds × 32 items = **160 paired probes**.
- **Primary endpoint E2-B**: *completion full-pattern exact accuracy* at the operating
  point with the K=3 completion readout. Contrasts vs `current_kwta64`:
  `sparse_highd_256_16`, `sparse_highd_512_16`, `generic_delta` (Holm m=3). Cleared iff
  diff > 0, task-item bootstrap 95% CI excludes 0, world-cluster bootstrap 95% CI
  excludes 0, and exact two-sided McNemar p < 0.05 after Holm (the card's two-test
  convention, `stats_conventions.paired_primary_test`, clusters = 5 worlds — cluster CIs
  are fragile with 5 clusters and reported as sensitivity evidence alongside the
  item-level CI and exact McNemar; the item-level CI + McNemar carry the claim).
- **Primary separation endpoint E2-A**: mean pairwise `code_cos(0.4)` at N=32; a contrast
  clears a separation reduction iff the paired difference `current − contrast` has task-pair
  bootstrap and world-cluster bootstrap 95% CIs excluding 0 (in the reducing direction)
  **and** the absolute reduction is ≥ **0.20**.
- **Secondary**: `code_cos(0)`, margin, d′, support overlap, measured input overlap,
  pigeonhole bound; raw-readout completion (top-1, full-pattern exact, NLL); completion
  top-1 and NLL at the operating point; full capacity curves.
- **Readout gain (E2-C)**: within-condition `completion_iter3` vs `raw` full-pattern exact
  at the operating point (paired probes; McNemar + both CIs; Holm m=4 over the primary
  conditions). HELPS iff point diff > 0, both CIs exclude 0, Holm p < 0.05 for some
  primary condition; HURTS iff point diff < 0 and both CIs lie below 0 for some primary
  condition; else NEUTRAL.
- **Controls** (evaluated at the operating point, all encoder configurations):
  - `shuffled_cue`: cue = code of a random raw pattern not in the store (eval stream,
    asserted disjoint from stored supports) → accuracy at chance.
  - `wrong_memory`: memory state built from the next world's store (same ρ, N); cues from
    the probed world → accuracy at chance.
  - `no_memory`: `S = 0` (zero state) → chance.
  - `random_codes_256_16`: encoder condition control above (random codebook, independent
    cue) → chance.
  - `random_projection_dense64`, `orthogonal_sparse_256_16`: encoder controls (same
    memory/read/decode pipeline).
- **Capacity curve**: full grid 7 encoder configs × 5 worlds × ρ∈{0,0.1,0.2,0.4} ×
  m∈{0,0.25,0.5} × N∈{8,16,32,64,128,256}, raw and completion readout; the
  `random_codes` floor control is evaluated at the operating point only (its cue is
  input-independent; the m axis would be degenerate).
- **Dual-trace diagnostic** (parent `dual_trace_read` weighting, λ_f=0.9, λ_s=0.99,
  weights `0.5·λ^{N−1−t}` by storage position, denominator `Σ_t w(t)·s_k(t)` with
  `s_k(t)` the key activation sum; static = uniform weights): for `current_kwta64` and
  `sparse_highd_256_16` at ρ=0.4, m=0, N=32; report full-pattern exact by position
  quartile, static vs dual-trace. Diagnostic only (not the primary bar).
- **Seeds**: master 20261224; 5 worlds; every cell deterministic. Bootstrap seeds fixed
  (`stats_conventions.paired_primary_test` default seed 1234; separation bootstrap 2026).
- **Logging**: exact d, k, active fraction, projection type, ρ, m, N, k-iteration count,
  τ, step/cell/probe counts, wall seconds, device (CPU), and the config/module SHA-256.
- **Verdict rules** (pre-registered):
  - `current_codes_high_overlap` iff `code_cos(ρ=0, current_kwta64) ≥ 0.30`.
  - `SUPPORTED` iff `current_codes_high_overlap` and ≥ 1 primary contrast clears E2-A and
    ≥ 1 primary contrast clears E2-B (honest negative otherwise:
    `FALSIFIED_NO_SEPARATION` / `FALSIFIED_NO_COMPLETION`).
  - `winner` among primary conditions = highest completion full-pattern exact at the
    operating point, must clear both sep and comp vs current; ties → lower
    `code_cos(0.4)`, then lower NLL.

## 5. Optional language port (gate fixed here)

Port **only if** the synthetic verdict is `SUPPORTED` and a `winner` is identified
(else `NO_PORT` and stop). Port = swap the winning key geometry (d_k, k) into the
**2L/8k E1 oracle task**'s bio fill arm in an **isolated snapshot** (new module
`oracle_memory_ceiling_e2.py` + new arm name; parent `oracle_memory_ceiling.py`,
`plastic_8k_2l.py`, `plastic_8k.py` unchanged; same seed 20261224, same train/dev plans,
same `oracle`/`wrong_book`/`shuffled`/`none` controls, same loss), compare against the
parent `oracle-2l-p0` / `oracle-2l-p1` baselines at the same budget, and run the frozen
8k dev ruler v1 no-harm check. Budgets: **fast 300 steps (1,228,800 tokens)** first; only
if fast shows a signal that is not at floor do the exploratory **mid 4,883 steps
(20,000,768 tokens)** in an isolated snapshot. **No full 140M/280M run, no rent.** If
fast is at the floor (E1 fast was at the floor for both arms: 2.6% vs 1.7%), report the
honest negative / uninformative port and stop. The completion readout is only ported if
the synthetic win comes from it *and* it has a streaming form (a readout that needs a
stored value dictionary is not portable into the streaming layer and is reported as
not-portable).

**Port gate, operationalized before the port run:**

- Synthetic winner (from the pre-registered grid): `sparse_highd_512_16` — bio k-WTA
  geometry d_k=512, k=16 (k/d=0.03125, completion full-pattern exact 41.2% vs 0.0% for
  `current_kwta64`). The port swaps only `plastic_dk` 64→512 and `plastic_kwta` 32→16 in
  the `oracle-2l-p1` bio fill arm (`oracle-2l-p1-e2-d512k16`; dv=64, 4 heads, learned
  w_k, dual-trace read unchanged; backbone init bitwise equal to parent; params
  10,327,312 vs 7,574,800 = +36.4% → **not** parameter matched, stated as a caveat).
  The completion readout is **not** ported: it needs top-a binarisation over the stored
  value support and has no streaming form in the FastWeightLayer read.
- **Fast port is `PROMISING` iff** the port arm's dev oracle-condition span-exact top-1
  ≥ **10%** (≥ **35/348**) **and** P3 (oracle − none) clears the E1 bar (diff > 0, both
  cluster and task CIs exclude 0, Holm m=3 p < 0.05). Otherwise `AT_FLOOR` → stop, no mid
  run, honest uninformative-port report. Mid is run only on `PROMISING`, in an isolated
  snapshot, and only if time/GPU allow; no full run, no rent.

## Limitations (stated before results)

- Synthetic binary patterns, fixed random projections (no learning), no LayerNorm on raw
  patterns, static store (no decay/consolidation in the primary store; the dual-trace
  decay is a separate diagnostic), auto-associative values, top-a decode with known
  active count, 5 worlds (world-cluster CIs fragile). These bound external validity to
  the parent 8k language model; the port gate above is the only bridge.
