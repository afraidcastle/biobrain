# E2d — Attractor-style pattern completion readout vs one-shot and K=3 cleanup (pre-registered protocol, card `t_9d002c05`)

Parent context: E2 `pattern_separation_completion_protocol.md` / `pattern_separation_completion.py`
(card `t_dfc29030`; results `pattern_separation_completion_results.{json,md}`) and
`neuroscience_memory_review.md` §2 (CA3 autoassociation/attractor recall from partial cues) and §6
("no attractor-style completion evaluated separately"; "an attractor readout"). E2 tested only a
**one-shot** sparse readout (`raw`) and a fixed **K=3 cleanup** readout (`completion_iter3`): current
k-WTA(32/64) keys sit on the pigeonhole overlap floor (cos 0.496 at ρ=0, 0.653 at ρ=0.4) and complete
0/160, while `sparse_highd_512_16` drops cos to 0.039/0.169 and completes 41.2% via K=3 cleanup
(28.1% one-shot). E2 never evaluated an **attractor-style** completion readout. E2d evaluates a
CA3-style recurrent autoassociator with lateral inhibition (winner-take-all sparsity), its
no-inhibition ablation, and a classic ±1 Hopfield control against the read-only E2 one-shot and K=3
cleanup references, on the **same** deterministic synthetic pattern set with controlled overlap ρ,
cue masking, cue noise and load sweeps.

**Status.** Every constant, readout, condition, endpoint, contrast, threshold, verdict rule and
port rule below was fixed in `pattern_separation_completion_e2d.py` and
`configs/pattern_separation_completion_e2d.json` **before any evaluation run** of this card. The
synthetic grid is deterministic (CPU, fixed seeds), so the "local synthetic results" are the full
pre-registered result; there is no train/test budget to tune and **no parameter is tuned on test**.
The Results are reported in `pattern_separation_completion_e2d_results.{json,md}` (written after
the run; nothing in this file is re-tuned after seeing any number).

**Read-only parents.** E2's `pattern_separation_completion.py`, its config, its results and the
frozen parent modules are **read-only** and are not modified. E2d imports the E2 module and calls
its generator/geometry primitives (`make_store`, `make_cues`, `make_projection`, `encode_keys`,
`build_state`, `read_state`, `completion_readout`, `decode_metrics`, `separation_stats`,
`pair_vectors`, `stream`, `CONDITIONS`, `SEED`, `D_RAW`, `A_RAW`, `RHOS`, `CUE_MASKS`,
`CAPACITIES`, `NLL_TAU`, `K_ITERS`). No text / dev / frozen-suite / task files are read (no v1/v2
suite access, no frozen-suite leakage risk). Local CPU only: no rent, no push, no subagents, no
docs/website edits, no 6L/8k work started.

## Question and falsification logic

The E2 review explicitly asks for an **attractor-style completion readout** as a separate readout
to evaluate. Does a CA3-style recurrent attractor readout (iterative pattern completion over the
stored sparse patterns with winner-take-all lateral inhibition) beat the E2 one-shot sparse readout
and the E2 K=3 cleanup readout at high interference (overlapping contexts), high cue noise/masking,
and/or high load — and is any win caused by the lateral inhibition (vs the matched no-inhibition
ablation)?

- **Falsification (pre-registered):** if the attractor readout does **not** beat one-shot **and**
  K=3 cleanup under **any** pre-registered high-interference condition (§5), record an honest
  negative (`ATTRACTOR_NO_WIN_NEGATIVE`) and **stop**: no port to 6L or language, no 2L test
  proposed.
- If it clearly wins (same rule) in at least one pre-registered high-interference condition, record
  the regime (geometry, ρ, mask, noise, load, effect sizes, convergence) and **propose a later 2L
  test** (§5, conditional) — **not** a 6L port and not a language port; no 6L/8k/rental work is
  started in this card.

## 1. Synthetic testbed (read-only E2 generator, same seeds)

- **Worlds / seeds:** master seed **20261224** (E2's), **5 independent worlds** `world ∈ {0..4}`,
  using E2's `SeedSequence` streams (`store` tag 1, `encoder` tag 4, `cue` tag 2, `shuffled` tag 3).
- **Stored raw patterns:** binary `x ∈ {0,1}^{D_RAW}` with `D_RAW = 1024`, `A_RAW = 32` active
  dims (3.125%), identical to E2 (`psc.make_store`).
- **Overlap rungs:** ρ ∈ {0, 0.1, 0.2, 0.4} (shared core `c = round(ρ·32)` active dims common to
  every pattern of that (world, ρ) store), identical to E2. Expected/measured input overlap is
  reported, not assumed.
- **Capacities:** `N ∈ {8, 16, 32, 64, 128, 256}`, nested prefixes of the same `N_MAX = 256`
  store (paired within a world), identical to E2.
- **Codes / geometry:** the three bio k-WTA geometries of E2, defined and implemented by E2
  (`psc.CONDITIONS`, fixed random projection `R`, `psc.make_projection`/`psc.encode_keys`, no
  training):
  - `current_kwta64` (d=64, k=32, k/d=0.50) — parent geometry baseline (secondary);
  - `sparse_highd_256_16` (d=256, k=16, k/d=0.0625) — secondary;
  - `sparse_highd_512_16` (d=512, k=16, k/d=0.03125) — the E2 winner and **primary geometry**.
  Codes are fixed random (nothing is trained in E2d). The cue code is `c_0 = E(cue_raw)` with the
  same encoder (read-only E2 call), so one-shot/K=3/attractor see the same cue.
- **Cue mask (E2 same):** `m ∈ {0, 0.25, 0.5}`: set to 0 `round(m·32)` of the probed item's active
  raw dims (E2 eval stream; `psc.make_cues`).
- **Cue noise (new axis, additive false positives):** `n ∈ {0, 0.25}`: after masking, set to 1
  `round(n·32)` (= 0 or 8) random dims drawn **from the complement of the item's stored support**
  (so they are pure false-positive bits, never removals). Noise RNG stream:
  `SeedSequence([20261224, 11, world, rho_idx, mask_idx, noise_idx])` — tag **11** is unused by E2
  (E2 uses tags 1,2,3,4,5,6,7,9,10), so the noise stream is disjoint from store/eval streams. At
  `n = 0` the cue is bitwise E2's `make_cues` cue. Noise dims are distinct from the item's true
  support; a masked true dim is never re-added by noise.
- **Cue levels in the full grid:** 6 combinations `(m, n) ∈ {0, 0.25, 0.5} × {0, 0.25}`, keys
  `m{m:g}_n{n:g}`.
- **Store/probe pairing:** every stored item is probed at every (ρ, m, n, N) cell (as in E2);
  probe item index equals the true stored item index.

### Readout parameter / state accounting (fixed, pre-registered)

No readout has trainable parameters. Stored state for the E2 memory state is `K (N×d)`, `V (N×D)`,
`S (D×d)` floats (E2 `build_state`); the attractor reuses the **same** stored keys `K` (it adds 0
params and 0 stored floats; `W = KᵀK` is implicit). The classic Hopfield control stores `ξ (N×D)`
floats (factored) or, equivalently, a dense symmetric `W = ξᵀξ (D×D = 1,048,576 floats)`; it is a
**geometry-independent generic associative control** and is **not** parameter/compute matched to
the attractor — the mismatch is reported in the accounting table, not hidden. Leading-order
matmul FLOPs per probe (top-k / normalization / decode-top-a overheads omitted), `D=1024`:

| readout | extra params | stored floats | per-probe leading FLOPs |
|---|---|---|---|
| `e2d-oneshot` (E2 ref) | 0 | K+V+S (N·d + N·D + D·d) | encode `D·d` + read `N·d + N·D` + decode `2·N·D` |
| `e2d-k3-cleanup` (E2 ref, K=3) | 0 | same | encode `D·d` + 4 reads `4(N·d+N·D)` + 3 re-encodes `3·D·d` + decode `2·N·D` |
| `e2d-attractor-iter` (T=8) | 0 | same (W implicit) | encode `D·d` + `T·2·N·d` + final read `N·d+N·D` + decode `2·N·D` |
| `e2d-attractor-iter-no-inhib` (T=8) | 0 | same (W implicit) | same as attractor |
| `e2d-hopping` (T=8, ±1 Hopfield) | 0 | ξ `N·D` factored (≡ dense `W`: `D²` floats) | `T·2·N·D` factored (`T·D²` dense) + decode `2·N·D`; no encoder |

The numbers for N=32 are computed by `accounting()` and stored in the results JSON.

## 2. Readouts (4-primary family + 1 control)

**Primary readout family = 4** (2 read-only E2 references + 2 new readouts). `e2d-hopping` is one
geometry-independent associative control, not in the primary Holm family. All readouts receive the
same cue code `c_0 = E(cue_raw)` (except hopping, which receives the raw binary cue) and are
decoded with E2's `decode_metrics` against the stored value patterns `V` (top-1 = argmax cos,
full-pattern exact = top-`a` (=32) dims of the read equal the stored support exactly, NLL =
`−log softmax_i(10·cos(r, v_i))_j`, τ=10).

1. **`e2d-oneshot`** (read-only E2 `raw` reference): `r = read_state(state, c_0)` — the parent's
   normalized coincidence read (`scores = c_0 Kᵀ`, `r = scores V / (scores.sum()+ε)`).
2. **`e2d-k3-cleanup`** (read-only E2 `completion_iter3` reference, K=3): E2's
   `completion_readout(geom, R, state, c_0, iters=3)`: 3× (top-a binarize `r` → re-encode with the
   same encoder `E` → re-read). No stored-value dictionary lookup.
3. **`e2d-attractor-iter`** (new): CA3-style recurrent autoassociator over the stored sparse keys
   `K` (N×d, non-negative, k-of-d, L2-normalised) with **lateral inhibition / winner-take-all
   sparsity**. Iteration, for `t = 1..T` with **T = 8** (pre-registered; early stop on convergence):
   - `s_t = c_{t-1} Kᵀ` (`s_t ∈ [0,1]^N`, overlap scores with the N stored sparse patterns);
   - `u_t = s_t K` (Hebbian retrieval `= (KᵀK) c_{t-1}`, the recurrent collateral field in d-dim
     code space; non-negative since K, c ≥ 0);
   - **lateral inhibition / WTA sparsity:** `c_t = WTA_k(u_t) = top-k(u_t) / ||top-k(u_t)||_2`,
     where `k` is the geometry's code sparsity (k=32 for `current_kwta64`; k=16 for
     `sparse_highd_256_16` and `sparse_highd_512_16`). If `||u_t|| = 0` the previous state is kept.
   - **convergence:** probe-wise `max_d |c_t − c_{t−1}| ≤ 1e-6`; converged probes are frozen;
     record `iters_used ∈ {1..8}`, `converged` (bool), and final step change. `iters_used = 8`
     when not converged within T.
   - readout: `r = read_state(state, c_T)` (same E2 normalized coincidence read) → decode.
   No value dictionary lookup (the attractor uses only the stored key codes `K` and the same E2
   state read); `W = KᵀK` is not extra state/params.
4. **`e2d-attractor-iter-no-inhib`** (new ablation): identical recurrence, same T = 8, same `K` and
   `c_0`, **without** lateral inhibition/competition: `c_t = u_t / ||u_t||_2` (dense L2-normalised
   code-space state), convergence `max_d |c_t − c_{t−1}| ≤ 1e-6`, same readout.
5. **`e2d-hopping`** (control): explicit multi-step **classic ±1 Hopfield** cue denoising over the
   stored raw sparse patterns, geometry-independent (no encoder, no E2 codes). Memories
   `ξ_i = 2·x_i − 1 ∈ {−1,+1}^D` (N×D); weight matrix `W = Σ_i ξ_i ξ_iᵀ` (implicit `ξᵀξ`);
   cue `s_0 = 2·cue_raw − 1 ∈ {−1,+1}^D` (masked bits are −1/inactive, noise bits +1);
   synchronous update for `t = 1..T`, **T = 8**: `h_t = W s_{t−1} = (s_{t−1} ξᵀ) ξ`,
   `s_t = sign(h_t)` with the deterministic tie rule `sign(0) = +1`. Convergence: exact stability
   `s_t == s_{t−1}` (converged probes frozen); record `iters_used`, `converged`. Readout:
   `r = (s_T + 1)/2 ∈ {0,1}^D` → E2 `decode_metrics` against `V`.

## 3. Separation and iteration diagnostics

- **Code separation (E2 definitions, N=32 store, all C(32,2)=496 pairs, mean over 5 worlds):**
  mean pairwise code cosine `code_cos(ρ)`, support overlap, measured input overlap, pigeonhole
  bound (reuse E2's analytic formula), separation margin `= code_cos(ρ) − code_cos(0)`, `d′` vs
  ρ=0. Computed with E2's `separation_stats`/`pair_vectors` for the three geometries; reported for
  all ρ ∈ {0, 0.1, 0.2, 0.4}.
- **Readout score margin** at the operating point and high-interference conditions: mean over
  probes of `cos(r, v_true) − max_{i≠true} cos(r, v_i)` (single item → 0).
- **Iteration / convergence counts:** for `attractor`, `attractor_no_inhib`, `hopping`: fraction
  converged within T, mean `iters_used`, mean final step change (code readouts). For the attractor
  also fixed-point diagnostics: fraction of probes whose converged code support equals the true
  stored key support (`support_eq_true`), equals **any** stored key's support
  (`support_eq_any`), argmax-key top-1 accuracy (`key_top1`), mean self-overlap `c_T·k_true`.
- **Per-iteration curves** at the 6 high-interference conditions: full-pattern exact / top-1 / NLL
  by iteration `t = 1..T` for `attractor`, `attractor_no_inhib`, `hopping` (mean over probes and
  worlds).
- **Capacity curve:** full grid over 3 geometries × 5 worlds × 4 ρ × 6 cue levels × 6 N for all
  4 primary readouts, plus hopping (computed once per cell; geometry-independent). Capacity cells
  are the **mean over all 5 worlds** per cell. (Read-only observation: E2's `capacity_curve` cells
  hold only the last world's value because E2's grid assignment overwrote each world; E2d
  aggregates over worlds and leaves E2 untouched. E2's pooled operating-point/contrast tables are
  unaffected.) Capacity diagnostic `capacity_50`: largest N ∈ grid with mean full-pattern exact
  ≥ 0.5 at ρ=0.4 for each geometry/cue level/readout (`0` if none).

## 4. Operating point and pre-registered high-interference conditions

All high-interference conditions are at **ρ = 0.4** (similar stored contexts; 5 worlds):

| id | mask m | noise n | N | paired probes | role |
|---|---|---|---|---|---|
| `H0_OP_mask25_N32` | 0.25 | 0.0 | 32 | 160 | **operating point** (same as E2, primary endpoint) |
| `H1_mask50_N32` | 0.50 | 0.0 | 32 | 160 | severe masking |
| `H2_mask25_noise25_N32` | 0.25 | 0.25 | 32 | 160 | mask + noise |
| `H3_mask50_noise25_N32` | 0.50 | 0.25 | 32 | 160 | severe mask + noise |
| `H4_noise25_N32` | 0.0 | 0.25 | 32 | 160 | noise only |
| `H5_mask25_N64` | 0.25 | 0.0 | 64 | 320 | high load |

**Primary geometry:** `sparse_highd_512_16` (E2 winner). The verdict is evaluated on the primary
geometry; `current_kwta64` and `sparse_highd_256_16` are secondary (same readouts, reported
separately; a win only on a secondary geometry is recorded as a diagnostic regime, not as the
primary verdict).

## 5. Endpoints, contrasts, statistics, verdict rules (pre-registered)

- **Primary endpoint E2d-A (operating point H0, primary geometry, n=160 paired probes):**
  full-pattern exact accuracy of the 4 primary readouts; primary contrasts vs `attr`:
  `attr − oneshot`, `attr − k3`, `attr − no_inhib` (3 contrasts, **Holm m=3** within H0).
- **High-interference win family F1 (primary):** for each high-interference condition
  `h ∈ {H0..H5}` and each geometry, the same 3 paired contrasts vs `attr` (Holm m=3 within
  (geom, h)). A contrast is **cleared** iff `diff > 0` (attr higher), the task/probe paired
  bootstrap 95% CI excludes 0, the world-cluster bootstrap 95% CI excludes 0, and the exact
  two-sided McNemar p after Holm < 0.05 (E2's convention, `stats_conventions.paired_primary_test`,
  seed 1234, n_boot=4000; 5-world cluster CIs are fragile and reported as sensitivity evidence
  alongside the item CI and exact McNemar — the item CI + McNemar carry the claim).
- **Win rule (primary geometry):** `ATTRACTOR_WINS` iff **in at least one** pre-registered
  high-interference condition `h`, `attr − oneshot` is cleared **and** `attr − k3` is cleared.
  Otherwise `ATTRACTOR_NO_WIN_NEGATIVE` (honest negative; record and stop; no port).
  `inhibition_contributes = true` iff in the winning condition(s) `attr − no_inhib` is also
  cleared (mechanism flag; the win rule itself does not require it; the flag is reported).
  Secondary diagnostics: which conditions attr beats only one of one-shot/K3; per-secondary-geometry
  wins (same rule); attr − hopping control contrast (Holm m=1 within (geom, h), same cleared rule).
- **Secondary family F2 (at H0, primary geometry, Holm m=2):** `k3 − oneshot` (replicates E2's
  cleanup gain) and `no_inhib − oneshot`, same cleared rule.
- **NLL contrasts:** paired mean differences (negative = attractor better) of
  `attr − oneshot`, `attr − k3`, `attr − no_inhib`, `attr − hopping` at H0..H5 (primary geometry)
  and all geometries, with paired probe bootstrap and world-cluster bootstrap 95% CIs
  (`psc.paired_mean_diff_ci`, seed 2026).
- **Controls (at H0, all geometries, all readouts):** `shuffled_cue` (cue = code of a random raw
  pattern disjoint from the store, E2 `make_shuffled_raw`, asserted disjoint), `wrong_memory`
  (memory keys/values/state from the next world's store, same ρ, N; cue from the probed world;
  decoded against the probed world's values), `no_memory` (zeroed key memory and zero state) →
  chance. Hopping controls use the raw cue/memories analogously.
- **Conditional later 2L proposal (only if `ATTRACTOR_WINS`):** record the winning regime
  (geometry, ρ, mask, noise, N, accuracies, CIs) and a proposed later **2L/8k** test sketch (e.g.
  an isolated add-on over the 2L/8k associative bridge/engram-bank readout that replaces the
  one-shot/K=3 readout with the pre-registered attractor iteration at matched budget; new card,
  not run here). **No 6L port, no language port, no rental, no 6L/8k work** in this card. If
  `ATTRACTOR_NO_WIN_NEGATIVE`, no port or 2L test is proposed.
- **Logging:** exact d, k, ρ, mask, noise, N, T, convergence tolerance, seed, per-cell counts,
  timing, device CPU, module/config/protocol SHA-256.

## 6. Limitations (stated before results)

- Synthetic binary patterns, fixed random projections (no learning), auto-associative values,
  top-a decode with known active count, 5 worlds (world-cluster CIs fragile), single seed
  convention. Readouts are deterministic and parameter-free; no hidden tuning on test. The
  attractor operates in the **code space** of the stored keys (the E2 geometry); the ±1 Hopfield
  control operates directly on the **raw stored patterns** and is not parameter/compute matched.
  These bound external validity to the parent 2L/8k language models; no port is claimed here.

## Addendum after the first pre-registered run (POST-HOC, exploratory only; not pre-registered)

The pre-registered naive ±1 Hopfield control `e2d-hopping` collapsed to the all-(−1) state in
2 synchronous steps at every cell in the first run (conv frac 1.000, mean iters 2.00, full-pattern
exact 0.0%, top-1 at chance): mapping sparse 32-of-1024 binary patterns to ±1 gives every stored
pattern large negative mean magnetization, so pairwise overlaps `ξ_i·ξ_j ≈ 896 > 0` and the field
`h = W s` is dominated by the negative mean; the network has no memory of the ×−1 structure. To
keep a meaningful generic associative control for this sparse testbed, a **centered covariance
sparse Hopfield** diagnostic `e2d-hopping-centered` was added after that run: patterns
`xc = x − p` with `p = A_RAW/D_RAW = 0.03125`, binary 0/1 state, `h = ((s − p) xcᵀ) xc`,
`s ← 1[h > 0]`, T = 8 synchronous, exact-stability convergence, `r = s_T`, geometry-independent
(same T and stored-state/factored-FLOP accounting as the naive ±1 control).

This diagnostic is **exploratory and post-hoc**: it is reported in a separate
`post_hoc_diagnostic` block (JSON + markdown) and does **not** enter the pre-registered verdict,
the F1/F2 contrast families, the win rule, or the port rule. The pre-registered constants, the
readout family, the high-interference conditions, the statistics and the verdict are unchanged;
the only re-generated numbers are the deterministic results after adding this diagnostic and the
regime-note table (which reads pre-registered grid cells and is diagnostic only).

