# Round 2 — Gate Scientist: cross-review, scores, merged order

Run: `council/runs/2026-12-22_root_x10/` · Role: Domain Scientist (gate calibration) · Round 2
Read: `round1_gate_scientist.md` (self), `round1_memory_engineer.md`, `round1_adversarial.md`.
No source edits. One new read-only probe was run for this round (§1).

---

## 0. Verdict at a glance

- **Memory Engineer** is the strongest *build* proposal: measured fixes for real data-loss and
  persistence bugs (50k truncation, exact-channel save loss, sdr_k, chunk cache, pruning ties)
  and a well-specified `SpanStore` v4. Main weakness: breadth — it bundles storage, span,
  chat wiring, CPU packing and optimizer cleanup into one packet, and explicitly leaves the
  10× eval-label and per-candidate gate-window problems to others.
- **Adversarial** is the strongest *round-1 artifact overall*: verified, line-cited failures
  (F1–F5 with probe transcripts) and a usable veto/test framework (T01–T35, V1–V7). It is not
  a design proposal — Perf/footprint is diagnostic, not measured (no OOM reproduction, no
  fix design) — which is why that dimension is scored below the others.
- **Gate (mine)** is sound on feature math and single-path API, but my Round-1 calibration
  protocol was **incomplete on book coverage** and my feature ranking was measured on 4 books
  only. The new all-40-book probe (§1) shows **`margin38` is better than `zmean` on the store's
  own books** (AUC .812 vs .787; TPR at 25% budget .766 vs .678; per-book min pass .25 vs .12)
  and confirms adversarial's 4/40-book finding. I revise my recommendation accordingly and
  withdraw the 4-book acceptance ranges.

### Score table (COUNCIL rubric dimensions, 0–5; weights stated in §5)

| Proposal | Correctness | Edge cases | Regression safety | Perf/footprint | Maintainability | **Weighted** | Equal-weight |
|---|---:|---:|---:|---:|---:|---:|---:|
| Gate (`round1_gate_scientist.md`) | 3.0 | 4.0 | 4.5 | 4.5 | 4.0 | **3.88** | 4.00 |
| Memory (`round1_memory_engineer.md`) | 4.5 | 5.0 | 4.0 | 4.5 | 3.5 | **4.35** | 4.30 |
| Adversarial (`round1_adversarial.md`) | 5.0 | 5.0 | 4.5 | 3.5 | 4.5 | **4.60** | 4.50 |

Only Memory and Adversarial clear the COUNCIL 4.0 bar on the weighted rubric; Gate is
conditional on the §4 revisions and the §7 blockers. Rationale and evidence per row in §5.

---

## 1. New evidence run this round (all-40-book gate probe, 10×)

Adversarial's F5 showed calibration uses 4/40 books and book identity moves the top-1 gate
~4× more than the pos–val gap. I replicated that prompt pool (`probe_gpu_gate_books.py`
method: 8 sentence prefixes per book × 40 books = 320 pos; 150 val prompts; ≤64 tokens;
same 16k GELU + sleep LoRA, 10× compressed store) and evaluated my Round-1 features on it.

Script: `C:\Users\User\AppData\Local\hermes\cache\scratch\gate_diag3.py`
Output: `gate_diag3_out.json` · Command: `python3.13 gate_diag3.py` · Runtime **8.5 s GPU**
(loaded N=160,864, pos=320, val=150).

| Feature | AUC | pos med | neg med | gap | book-mean min–max | book spread | spread/gap |
|---|---:|---:|---:|---:|---|---:|---:|
| `s1_mean` (current) | 0.653 | 0.6289 | 0.6094 | 0.0195 | 0.584–0.659 | 0.0754 | 3.9× |
| `z_mean` (my R1 primary) | 0.787 | 7.075 | 6.165 | 0.910 | 6.403–8.110 | 1.706 | 1.9× |
| `margin38_mean` (my R1 fallback) | **0.812** | 0.0834 | 0.0502 | 0.0332 | 0.0557–0.1083 | 0.0525 | 1.6× |

`s1_mean` reproduces adversarial's numbers exactly (AUC .653, pos .6289, val .6094, spread
.075, gap .0195) — good cross-probe agreement.

Thresholds from the **negative** (val) quantile at each budget (all 40 books for TPR and
per-book pass; first-4 columns show what the old pos pool would produce):

| Feature | Budget | thr (all-40 neg) | TPR (all-40) | book pass min | books at 0 | thr if pos = books 0–3 | val_use at that thr |
|---|---:|---:|---:|---:|---:|---:|---:|
| s1 | 0.10 | 0.6514 | 0.306 | 0.00 | 5 | 0.6813 | 0.027 |
| s1 | 0.25 | 0.6370 | 0.406 | 0.00 | 1 | 0.6719 | 0.040 |
| z | 0.15 | 7.0600 | 0.516 | 0.12 | 0 | 7.6724 | 0.080 |
| z | 0.25 | 6.6947 | 0.678 | 0.12 | 0 | 7.3695 | 0.093 |
| margin38 | 0.15 | 0.0752 | 0.613 | 0.00 | 1 | 0.0987 | 0.033 |
| margin38 | 0.25 | 0.0642 | 0.766 | 0.25 | 0 | 0.0877 | 0.073 |

Readings that change my R1 recommendation:
1. **`margin38` > `zmean` on real all-book coverage** (AUC .812 vs .787; TPR .766 vs .678 at
   budget .25; higher min per-book pass .25 vs .12). My 4-book probe had them reversed
   (.851 vs .857 at 1×, .718 vs .701 at 10×). `margin38` also needs only top-8 per row (no
   full-row sumsq) → cheaper on CPU packed keys. **Make `margin38` primary, `zmean` secondary.**
2. **My negative-quantile calibration is immune to the 4-book *threshold* bias** (threshold
   comes from neg), but not to biased *reporting/budget selection*: first-4 thresholds are
   6–37% higher than all-40 thresholds (e.g. margin .0877 vs .0642), so TPR/coverage computed
   from books 0–3 would overstate difficulty at budget and understate false use. The protocol
   must stratify positives over **all** docs and report per-book pass.
3. **Per-book spread persists for every feature** (spread/gap 1.6–1.9× even for margin38). It is
   much better than the current 3.9× but still means a single scalar threshold leaves books at
   very different pass rates. Budget .25 is the lowest point probed where every book fires for
   margin38; budget .15 has one book at 0. This makes a per-book floor (e.g. min pass ≥ 0.10)
   an explicit acceptance criterion, not a nice-to-have.

---

## 2. What I adopt from the Memory Engineer proposal

| # | From memory | Why I adopt it into the gate plan |
|---|---|---|
| M1 | **`max_items=None` = never shrink a loaded store; `OverflowError` otherwise; `truncate=True` explicit** (probe: 160,864 → 50,000 after a 3-row write; `cortex_v2.py:165-166`, `live.py:206-209`) | Precondition for gate validity. A gate artifact is calibrated to `episodes=160,864`; silent trimming changes N and store density beneath a fixed threshold. My R1 edge 11/16 assumed the loader could detect N mismatch — it must not be possible to create the mismatch silently in the first place. Adopt as **V1 blocker**; keep my `episodes` ±5% check as the second line. |
| M2 | **`sdr_k` authority on SDR load; reject/diagnose requested ≠ stored; `0 ≤ sim ≤ 1`** (probe: k=64 store loaded with `sdr_k=32` gives sims 1.0 on wrong keys; `live.py:308-314`) | Gate features are defined on `overlap / sdr_k`. Wrong divisor silently rescales `s1` and thresholds. Gap artifact/loader must record and verify `key_mode`+`sdr_k` (my R1 had this in schema but no test of the load path; M2 supplies it), plus a `sim ≤ 1` invariant on the gate score inputs. |
| M3 | **`SpanStore` v4 token-suffix verbatim channel with cortex/LoRA sha256 fingerprint** (aligned-prefix hidden keys only work at block starts; suffix L=8 → 0.05% val present; 1.0 MB at 10×) | Resolves F2 structurally instead of "more hidden keys". For the gate: (a) verbatim/span hits must bypass the gate and not change `zmean`/`margin38` scoring; (b) the same fingerprint object should validate the **gate artifact** (my R1 only hashed the checkpoint, not LoRA/tokenizer; see new edge N1). |
| M4 | **Manifest + atomic save of all channels; exact channel persisted; pre-validate duplicate doc_id before writing** (probe F: 119 exact rows lost; `cortex_v2.py:237-250`; `read_tokens` writes exact at `:285-286` and only records docs at `:291-301`) | My R1 assumed `OwnBrain.save()` round-trips and that a gate artifact can be regenerated from the store. If the primary/exact channel is silently lost, recalibration reproduces different data. Adopt before the gate v2 artifact is built. Also adopt the duplicate-doc guard: duplicate reads change N/content and therefore calibrated thresholds. |
| M5 | **Chunk cache bug: files are `tofile` raw uint16 with `.npy` names; `np.load` fails; read with `np.fromfile(dtype=np.uint16)`** (24 files, 15,936 B, no `\x93NUMPY`) | Gate calibration depends on reproducible re-builds of the store for 1×/10×. A resume that crashes on cached books 16–39 blocks re-calibration after any fix. Adopt reader fallback + assert cache format before any rebuild; memory's note that `np.load` in `scale_memory_x10.py:59-68` must be fixed is a build blocker for the 10× scale path. |
| M6 | **Prune budget exactness: uint8 ties inflate 159,360 → 160,864; per-doc 3,984–4,149; propose uint16 surprises + rank tie-break** (`compress_memory.py:45-50`, `live.py:272,281`) | Threshold is a function of N and store density. If gist is rebuilt to 159,360, the current 160,864 gate artifact is stale (memory R8 says don't rebuild active gist now). Adopt: keep active gist frozen; if rebuilt, gate recalibration is mandatory and the budget sweep rerun. |
| M7 | **CPU packed uint8 keys with popcount LUT; same `_sim_chunk` for all paths; measured 20.4 MB / 41 ms vs 652.7 MB** (`live.py:167`) | Gate scoring on CPU at 10× currently pays fp32 unpacked keys. `margin38` only needs top-8 per row, which packed popcount can provide after the same overlap scan; `zmean` needs row sumsq, also available from popcount. Adopt `margin38` as the CPU-friendly default (also reduces my R1 risk 2.7). Note M's R7 caveat: Q=64 multi-row gate on packed CPU ≈2.6 s projected — must be measured before making packed the chat default for gate rows. |
| M8 | **OwnCortex retains optimizer state: 546.8 MB allocated, 269.6 MB optimizer; drop it from the device** (`train_cortex.py:138`, `cortex_v2.py:71`) | Directly affects the 4 GB budget for gate calibration + budget sweep + cloze on the same GPU. Adopt as a precondition for the 10× calibration job in the 3-minute cap. |
| M9 | **INV table + E1–E20 + explicit acceptance commands, read-only fixtures, hash-before/after artifacts** | Adopt the format (INV-1..13 style and "assert old artifact hashes unchanged" check) into my gate acceptance section. |

Not adopted as-is: M's entire P1–P4 packet in one build. Sequencing in §7 splits it; the gate
change should not wait on SpanStore, and SpanStore should not be the vehicle that first proves
the manifest.

---

## 3. What I adopt from the Adversarial proposal

| # | From adversarial | Effect on the gate proposal |
|---|---|---|
| A1 | **F1** `max_items=50000` silently deletes 110k rows on first write (P1); `chat.py` never passes it; exit auto-saves the trim | Same as M1 — a gate artifact calibrated to 160,864 must be invalidated loudly, not silently re-pointed at 50,000 rows. Adopt **V1**. |
| A2 | **F2** block-local keys: aligned prefix only; boundary crossing fails (13/20, 11/12); mid-block offsets .938–.969 never exact; benchmark samples only `b*256` (`span_prune_memory.py:104-109`) | Withdraws reliance on "16/16 exact" as evidence of context-stable recall. Gate plan adopts M3 (token suffix) as the recall fix; adds the requirement that the eval/gate harness never use block-aligned-only sampling for any recall claim. |
| A3 | **F3** chunk `tofile` vs `np.load`, duplicate `doc_id` reads append silently, non-atomic save, negative `--read` range; **F10** `block > ctx` crashes and orphans episodes | Adopt duplicate-doc policy and atomic save (already in M4/M5); gate calibration must run on a validated, complete store (`--finalize` assertion for 40 docs × rows, T08) — otherwise gate stats are computed on a partial store with a plausible-looking N. |
| A4 | **F4** 10× eval leakage: 36/36 "unseen" cloze items are from x10-store books; `used=95/96`; QA builder asserts 4 docs; `/own quote` index cached to 1× store | **Direct hit on my R1 §5.1 step 4**: I proposed choosing the budget by a cloze sweep. On the current 10× set there is no truly unseen cloze item, `gated == ungated` regardless of gate, so the sweep cannot distinguish a good budget from an always-open gate. Adopt: budget selection is **blocked** until a corrected 10× unseen split exists (items from books not in the store, all 40 docs represented in mem split). If that is not ready, ship **no budget change at 10×** and keep the legacy gate with a documented warning (or choose budget on 1× only). |
| A5 | **F5** calibration on 4/40 books; saved .5607 → 94.4% in-store / 83.3% val; all-40 TPR85 .5885 → 65.3% val; per-book means .584–.659 vs gap .0195; **P9** length confound (2→128 positions: .586→.672→.636) | Adopt fully: all-book stratification, per-book reporting, fixed window provenance. My §1 probe confirms and extends it: the same 4-book bias inflates pos thresholds (first-4 margin .0877 vs all-40 .0642 by budget .25). My calibration must audit length dependence for the new feature too (new edge N5). |
| A6 | **F6** `OWN_MEM`/`OWN_GATE` selected independently; 8k fallback leaves 16k `OWN_EXACT`; `/save` writes the active experiment store; no vocab check | Adopt: gate artifact v2 gets `store_sha256` (not just `episodes`), `key_mode`, `sdr_k`, `dim`, `cortex`+LoRA hashes and `feature`; `chat.py` selects gate **from the chosen store's artifact**, never the other one; add vocab check in `OwnBrain.__init__`. Adopt **V5** (no in-place active-store saves) — my R1 did not address chat mutating the 1× artifact. |
| A7 | **F7** two exact thresholds (.97 hardcoded vs `exact_sim_thresh`); eval disables exact (`exact_thresh=2.0`); `ask` used_memory can contradict the actual channel; exact-only store unreachable in `ask` | Adopt as telemetry/invariant inputs: my `gate_use` remains the only mix decision, but `ask()`/`generate_text()` must report which channel answered (my `gate_feature` addition extended to `exact_used`/`span_used`), and the eval harness must declare that it measures gist-only gating. Do not change `exact_sim_thresh` default in the gate build. |
| A8 | **F8** per-candidate prompt truncation and per-candidate gate (`verifier.py:88-94,106-110`); `used` counted from `rows[0]` only; gated==ungated and "used 95→58 same cloze" cannot be read as causal | **Second direct hit on my R1 acceptance**: my §5.2 cloze acceptance and budget sweep assume `used`/`alpha_eff` measure the gate. Adopt: fix `continuation_logprob` to compute the gate once per prompt with a candidate-independent window and count `used` per task; rerun the 1×/10× baselines before any gate threshold is chosen. Until then, report gate work as calibration-only, not accuracy improvement. |
| A9 | **F9** pruning tie inflation/double quantization; **F11** prototype store lacks write/nearest; **F12** O(N²) `torch.cat`/full unpack; **F13** span_prune range(4); **F14** broad `except` returns 0.0 on gate error; **F15** unreproducible margin/dual JSON, stale gate bytes; **F16** docs text 8k, ask room truncation, negative doc ids | Adopt: N as a calibration variable (M6/F9), no silent `0.0` gate on shape/device errors — log a warning/status except for the documented empty-store case (revise my R1 edge 7: empty → 0.0, unexpected exception → flagged status, not silent), and provenance: every gate number must come from a committed calibration script with store digest and seeds; my R1 artifacts already require this, F15 raises the bar (the brief's margin .678 numbers are now unsourced; my §1 probe supersedes them). |
| A10 | **V1–V7 veto framework and T01–T35** with expected/current columns; "minimum pass bar" | Adopt as the acceptance frame for the gate build. Mapping: my R1 edges 1–18 ↔ T16, T17, T18, T20, T21, T31, T32, T33, plus T01/T22/T27 for artifact/loader. Add adversarial's V1–V7 to my veto list in §7. |

---

## 4. What I revise in my own Round-1 proposal

1. **Feature choice.** Change primary from `zmean` to **`margin38`** (`top1 − mean(ranks 3..8)`,
   fallback `s1−s2` for N=2, `0.0` for N=1), with `zmean` retained as a co-equal option behind
   the same flag. Basis: all-40-book probe §1 (AUC .812 vs .787; TPR@25 .766 vs .678; per-book
   min .25 vs .12; cheaper: top-8 only). The two are within noise on 4-book probes, so this is
   a "pick the better all-book evidence and re-check at build" decision, not a claim of a
   decisive gap — the margin gap on 320/150 prompts is ~1.5 SE, and both beat `s1_mean`.
2. **Calibration protocol.**
   - Pos pool: **all docs in the store**, 8 prompts/doc (320 at 10×, 32 at 1×; all 4 at 1× is
     the entire store so the 4-book bias is a 10×-only issue, but the protocol is shared).
     Report per-book pass min/max and books with 0.
   - Neg pool: val prompts split into calib/holdout (my R1 §5.1 step 2 retained); fit threshold
     only on calib; report `val_use_rate_holdout`. Because threshold comes from neg, the 4-book
     pos bias cannot move it — but budget selection/reporting must use all-book TPR.
   - Add acceptance: all-book TPR at chosen budget reported; per-book min pass ≥ 0.10
     (margin38: budget .25 meets .25; .15 has one book at 0 → prefer .25 unless the corrected
     eval says otherwise).
   - **Budget selection blocked** on corrected 10× eval (A4/A8); if unavailable, keep legacy
     .5607 at 10× and do not ship a new threshold, or choose budget on 1× only and mark 10×
     `"budget_status": "provisional"`.
   - Add `window`/`positions` (<=64) and length-binned AUC/TPR to the artifact (P9/N5).
3. **Artifact schema v2 additions** (from A6/M3): `store_sha256` (hash of payload keys+vals+
   doc_ids or full file — decide in build; must change when content changes at constant N),
   `cortex_checkpoint_sha256` + `lora_sha256` + `tokenizer_sha256` (shared fingerprint object
   with SpanStore), `vocab`, `key_mode`/`sdr_k` verified against loaded store, `feature`
   `"margin38"`, `window_positions: 64`, `n_docs`, `per_book` summary, `budget_status`.
   Loader rejects (strict) or warns (lenient) on any mismatch; stale gate policy: do not run
   the mix with an unverified threshold — either keep legacy threshold (explicitly) or close
   the gate; decide in build, but never silently use stale.
4. **Gate error policy** (A9/F14): empty store / empty `h` → 0.0 (documented); any unexpected
   exception → warn once, set `last_gate_error`, and return 0.0 (gate closed) rather than
   treating it as "matched nothing" silently. My R1 edge 7 still passes (score 0.0) but status
   must be observable.
5. **Acceptance ranges** in R1 §5.2 are withdrawn (they were 4-book probe values). Replace with
   the §1 table and bootstrap CIs to be re-measured in build on the corrected pools. My R1's
   "10× AUC 0.68–0.76" was too pessimistic for `margin38` on all-40 books (.812), and my
   "1× .78–.87" remains to be re-measured at 1× (all 4 docs = full store, so the 1× pool is
   unbiased by construction).
6. **No change** to: `gate_use` single-path API, legacy `top1_mean` default/v1 artifact
   compatibility, exact-before-gate ordering, `thresholds` budget table, tie-safe neg quantile
   rule, new filenames.

---

## 5. Scores (proposal quality, not role)

Weights (stated): Correctness **0.30**, Edge-case coverage **0.20**, Regression safety **0.20**,
Performance/footprint **0.15**, Maintainability **0.15**. Equal-weight average shown for
robustness. Pass = weighted ≥ 4.0 and zero unresolved vetoes (COUNCIL.md).

### 5.1 Gate — **3.88 weighted (4.00 equal)**

| Dim | Score | Evidence for / against |
|---|---:|---|
| Correctness | 3.0 | Feature formula, single decision rule, tie-safe neg-quantile rule, holdout split and schemas are concrete and match `cortex_v2.py:214-235`; probe reproducible (7.9 s, bootstrap diff +0.102..+0.236). **Against:** calibration protocol as written kept a 4-book positive pool; acceptance ranges were 4-book estimates; feature ranking reversed on the full 40-book pool (§1); did not catch that the 10× cloze set cannot arbitrate a gate budget (A4/A8), so its central budget-selection step is currently inexecutable. |
| Edge cases | 4.0 | 18 cases with expected behavior and executable approach (N=0/1/2/3/7/8, duplicate keys, chunking, shape/length, NaN, ties, budget extremes, fallback, mismatch, device parity, exact precedence, empty prompt); maps to adversarial T16/T17/T18/T20/T31/T32. **Against:** missed book-spread/per-book coverage, length confound, threshold rounding, artifact staleness on LoRA/tokenizer, content-change-at-constant-N. |
| Regression safety | 4.5 | Strong: legacy `top1_mean` default, byte-equal v1 behavior, new `_v2.json` files, v1 untouched, single `gate_use` path, exact precedence untouched, reversibility by deleting v2 files, QA/lexical unchanged. Minor: no explicit active-store immutability or chat wiring mismatch audit (A6; memory M4). |
| Performance/footprint | 4.5 | Measured: 400 prompts in 7.9 s GPU; `margin38` needs only top-8 per row (no extra sim pass); chunked rows; calibration+cloze fits 3-min cap (finalize baseline 14.8 s). Against: no CPU-only measurement (M7/R7 flags packed Q=64 ≈2.6 s projected); score assumes existing fp32/fp16 keys. |
| Maintainability | 4.0 | One scorer/`gate_use` call path replacing 5 duplicated comparisons; artifact schema explicit; legacy path preserved. Against: adds a feature dispatch layer + calibration/loader helpers touching `cortex_v2.py`, `compress_memory.py`, `verifier.py`, `span_prune_memory.py`, `chat.py`; no single script proposed for generating/verifying artifacts (adversarial F15 bar). |

**Vetoes on Gate proposal:** none blocking by itself, but two conditional vetoes: V2-eval
(no budget selection on current 10× cloze, A4/A8) and V3-provenance (artifact must add store
digest + cortex/LoRA/tokenizer fingerprint). Weighted rises to ~4.2 if revisions §4 land with
corrected-pool numbers and per-book floor.

### 5.2 Memory — **4.35 weighted (4.30 equal)**

| Dim | Score | Evidence for / against |
|---|---:|---|
| Correctness | 4.5 | Every major claim has a probe transcript: 160,864→50,000 on 3-row write (B), sdr_k=32→64 ones (A), 119 exact rows lost on save (F), `np.load` fails on 24 caches, per-doc prune 3,984–4,149, block-local key geometry with sim .766/.906 at shifts, 0.05% val 8-gram present, 41 ms packed scan. Invariants INV-1..13 precise. Minor: SpanStore match/tie/fingerprint logic is designed but not executed; CPU Q=64 gate (2.6 s) is projected, not measured. |
| Edge cases | 5.0 | 20 cases E1–E20 with fixtures and expected values (empty/tiny stores, boundaries 2/3/255/256/257/7968, block sizes, ambiguity on real max-multiplicity 134, duplicate SDR groups 191, sdr_k, max_items overflow, triple save/reload, negative doc ids, dtype ranges, fingerprint staleness, corruption, val false-trigger at L=4..32). Covers adversarial T01/T03/T05/T11/T15/T19-equivalent. |
| Regression safety | 4.0 | Explicit new artifacts, active 1× untouched, v3 loads, legacy path shim, INV-12/13 determinism, hash-before/after rule. **Against:** changes `EpisodicMemory.write` default to raise (needs call-site audit, R6), adds a v4 format (readers of v4 under old code unverified), changes exactness policy (`exact_margin=1/64`, R3 could cut aligned recall), `time`/`weights_only` uncertain (R9); large surface in one change; does not itself fix 10× eval labels or verifier gate window. |
| Performance/footprint | 4.5 | Excellent measured footprint: optimizer 269.6 MB reclaim, dual 10× 1.05 GB vs projected ~0.5 GB gist+span, CPU gist+span ~15–35 MB vs 982 MB, span ~1 MB, 0.05 s/token scan → µs suffix lookup, O(N²) append measured 0.08 s/31 blocks (not the bottleneck). Against: memory overhead unexplained (~109 MB, R14), fingerprint 404 MB hash 0.3 s, ArgSort transient ~16 MB, CPU packed multi-row gate unmeasured. |
| Maintainability | 3.5 | Thorough docs, invariants, alternatives table (A1–A5), explicit risks/unknowns and open questions. **Against:** one packet contains a new module (`span_store.py`), manifest, EpisodicMemory v4, CPU packed backend, OwnCortex optimizer fix, chat wiring, and multiple artifact builders — high coordination cost and multiple merge points; harder to review than a sliced plan (which §7 provides). |

**Vetoes on Memory proposal:** none on its core (it directly resolves V1/V4/V5-check concerns),
but the `exact_margin`/`sdr_k`/overflow changes need call-site audits and the gist rebuild R8
must stay out of this build (keep 160,864 rows frozen). Re-score ↑ if the build verifies
SpanStore on real stores and if overflow="raise" survives all `OwnBrain(`/`EpisodicMemory(`
call sites; ↓ if fingerprint/fp16/CPU-packed costs or exact_margin recall loss show up.

### 5.3 Adversarial — **4.60 weighted (4.50 equal)**

| Dim | Score | Evidence for / against |
|---|---:|---|
| Correctness | 5.0 | Findings independently checked where I could: `s1_mean` all-40 AUC .653 and per-book numbers reproduce exactly (§1); `max_items` line logic matches `cortex_v2.py:166`; `memory_gate_value` broad `except → 0.0` at `:224-228`; per-candidate truncation at `verifier.py:88-94`; `used` from `rows[0]` at `compress_memory.py:138`. F2/F3/F4/F5 line refs are accurate and probes are specified. |
| Edge cases | 5.0 | T01–T35 with expected/evidence/current columns; failure register F1–F16 ranked with reproduction transcripts; includes hard-to-find ones (block-local key boundary, tofile cache, 36/36 leak, QA builder assert 4, QuoteIndex cache, prototype store contract, O(N²) cat). |
| Regression safety | 4.5 | V1–V7 and minimum pass bar; immutability/hash-before-after; 1× baselines enumerated with result files; strong protection of benchmarks. Slight knock: it is a review artifact, so it doesn't itself specify the compat path (e.g. legacy artifact default) — adopts nothing, so nothing to break, but also no shim design. |
| Performance/footprint | 3.5 | F12 identifies O(N²) growth and full unpack structurally, and demands T35 measurements; but explicitly did not reproduce the OOM and offers no footprint design or measured remediation. This is the one dimension where a review cannot compete with a build proposal. |
| Maintainability | 4.5 | Clear, self-contained, testable acceptance (T01–T35, V1–V7, JSON score schema); the rubric operationalization is directly reusable. Against: extremely long; some low-severity notes (F16) could be split into a later ticket; no priority-ordered minimal fix list beyond "F1–F7" (the §7 merge order supplies the ordering). |

**Vetoes on Adversarial proposal:** none. It functions as the verification backbone; its V1–V7
are adopted into §7. Re-score ↓ only if any F claim failed on re-probe (none did in my checks);
↑ if it also produced a concrete minimal design + measured OOM baseline.

---

## 6. Edge cases the other proposals missed / new failure hypotheses (with tests)

N1. **Gate artifact ↔ cortex/LoRA/tokenizer staleness.** Neither R1 ties the gate threshold to
   the exact model that produced it: memory fingerprints checkpoint+LoRA for `SpanStore`, not
   the gate; adversarial notes gate JSON lacks provenance but not the LoRA case. A store
   calibrated with sleep LoRA loaded with `auto_lora=False` or after a new sleep run has a
   shifted score distribution and a stale threshold.
   *Test:* compute gate scores on 100 fixed prompts with LoRA on vs `OwnCortex(auto_lora=False)`;
   store `lora_sha256` + `checkpoint_sha256` + `tokenizer_sha256` in the v2 artifact; loader
   must set `gate_status="stale_fingerprint"` and refuse/flag gating (not silently use the
   threshold). Also assert `chat` `/own status` prints it.

N2. **Same-N content change defeats the `episodes` check.** Replacing a book, re-reading a
   chunk, or swapping doc ids can keep `N=160,864` while density changes; ±5% count check
   still passes. Adversarial asks for digest in the gate file; memory's manifest hashes
   files; neither applies a *content* digest to the gate artifact.
   *Test:* take a copy of the 10× store, permute doc_ids (same multiset of keys, same N) or
   replace 1 book's rows with another book's; artifact `episodes` matches; loader must reject
   via `store_sha256` computed over `(keys.tobytes, vals, doc_ids)` (or on-disk file sha256,
   choose in build). Include a test that the hash changes under both mutations.

N3. **`key_mode` auto-migration silently invalidates the feature units.** Memory P3 and
   adversarial P3 verified dense→sdr migration on load (64-hot rows, mode becomes sdr). A gate
   artifact calibrated for `feature=margin38, key_mode=sdr, sdr_k=64` could be paired with a
   store whose on-disk mode was dense, migrated at load; scores are then overlap/k in [0,1]
   with a different distribution than dense cosine, and the threshold is meaningless.
   *Test:* save a dense 768-d store with a dense gate artifact, load through `OwnBrain` with
   defaults (sdr); artifact check must see effective `(key_mode, sdr_k)` after migration and
   raise/warn. Also 8k fallback (A6): `OWN_EXACT` dim mismatch must be loud, not silent None.

N4. **Negative pool contamination by store text.** Calibration negatives are sentence prefixes
   from `corpus_v2/val.txt`; nobody verifies that val.txt is disjoint from the 10× store's
   books. Memory's suffix probe suggests L=8 val presence 0.05%, but the gate calibration
   does not run that check, and 0.05% is 1 in 2,000 prompts at L=8; a single contaminated
   prompt shifts the quantile slightly but a whole passage would not be detectable from AUC alone.
   *Test:* before calibration, run the calibrated suffix index (M3) of store streams against the
   400 k-char val pool; require exact 8-gram overlap in the negative pool ≤ 0.1% (else flag
   and exclude overlapping prompts). Record the overlap rate in the artifact. Also ensure the
   holdout split's neg prompts are not near-duplicates of calib prompts (Jaccard/8-gram).

N5. **Length/position-window dependence of the new feature itself.** Adversarial P9 measured
   the current top-1 gate varying .586→.672→.636 across 2/4/8/16/32/64/128 positions on stored
   keys. Round 1 only measured `zmean`/`margin38` with `<=64` positions; neither checked short
   prompts (fewer than 64 positions averaged) or windows >64. Short prompts have larger score
   variance and `z` subtracts a row mean that can be dominated by top-1 at small N.
   *Test:* use 8/32/64-token variants of the same prompts and stored-key windows of T=2/4/8/16/
   32/64/128; bin AUC and TPR by prompt-token length (<8, 8–15, 16–31, 32–63, 64+); declare
   canonical `max_positions=64` and require per-bin TPR within ±0.15 of overall or record it.
   This is also a direct check of the `margin38` vs `zmean` choice at short lengths.

N6. **Selection overfitting of the budget sweep on 96 tasks.** My R1 (and the brief's margin
   experiment) chooses among several budgets using the same 96-task set; the max over 6
   budgets on 96 binary tasks has an expected upward bias of ~1–1.5 tasks (SE ≈ 5 pt), so a
   "smallest budget within 1 task of baseline" rule can pick a threshold that does not
   generalize, especially with the 10× leak (A4) making all budgets look identical.
   *Test:* simulate with the corrected eval set (once A4 is fixed): 2-fold or bootstrap split
   of tasks by book; choose budget on fold A, evaluate on fold B; require the chosen budget's
   fold-B accuracy within 1 task of baseline. If no budget passes on fold B, choose the
   highest budget (.40) or keep legacy. Pre-register budget .25 for 10× and test the sweep
   only as a diagnostic. Report the sweep table with per-fold numbers.

(All six are testable in <60 s CPU/GPU; N1/N2/N3 need only a few forward passes at 1× or a
synthetic store, N4/N6 are CPU-only, N5 is ~20–40 s GPU.)

---

## 7. Merged implementation order, blockers, vetoes

Single builder edits `cortex_v2.py`/`live.py`/`chat.py`; order minimizes rework and makes
each gate claim measurable before the next layer changes the store.

### Phase 0 — Preconditions (no gate behavior change; can be built before/parallel to gate code)
1. **Storage safety (M1/M2/A1/A3):** `max_items` never shrinks loaded stores; `sdr_k`
   authority; duplicate doc_id policy; atomic save in `EpisodicMemory.save`; `block <= ctx`
   validation and doc rollback on mid-doc failure. Tests: memory E10/E11/E14, adversarial
   T01–T03, T05–T07, T13.
2. **Chunk cache/resume (M5/A3):** `np.fromfile` fallback for `memory_x10_tokens/*.npy`;
   `--read` idempotency check; `--finalize` assert 40 docs × rows. This is a blocker for any
   10× re-calibration or store rebuild.
3. **Eval honesty (A4/A8):** fix `continuation_logprob` to compute the gate once per prompt
   with candidate-independent truncation; count `used` per task; build a corrected 10× unseen
   split (books not in the store, all docs represented); fix `build_qa_set` 4-doc assert and
   live quote-index path. **Blocker for gate budget selection.**
4. **Chat immutability (A6):** stop saving/resaving active experiment stores in place; load
   gate from the chosen store's artifact; 8k fallback path must switch exact channel too;
   vocab/dim validation. Blocker for running chat against x10 safely.

### Phase 1 — Gate v2 calibration & API (my revised proposal; small, independent of P2/P3)
5. Add `margin38` (primary) and `zmean` (secondary) + `top1_mean` (legacy default) features,
   `memory_gate_score`, `gate_use`, `gate_feature`, artifact v2 schema (with `store_sha256`,
   model/LoRA/tokenizer fingerprint, per-book summary, window, budget_status), loader.
6. Route `effective_alpha`, `generate_text`, `ask`, `verifier`, `span_prune_memory` through
   `gate_use`. Keep v1 artifacts and default behavior.
7. Write `calibrate_gate_for(..., feature="margin38", val_false_use_budget=0.25)` with
   all-doc pos stratification (8 prompts/doc), neg calib/holdout split (seed 11/23), tie-safe
   negative quantile, budget table `{.10,.15,.20,.25,.30,.40}`, per-book pass report, neg-pool
   overlap check (N4). Run at 1× and 10× on frozen stores; emit
   `memory_gate_16k_compressed_v2.json` and `memory_gate_16k_x10_compressed_v2.json`.
   Run unit tests (my R1 edges 1–18, N1/N2/N3/N5) and produce `gate_v2_results.json`.
8. **Budget decision:** if Phase 0 step 3 is not done, set `budget_status="provisional"` and
   keep legacy threshold at 10× (or ship 1× only); if done, run pre-registered budget .25 on
   10× and the fold test N6; accept only if holdout FPR ≤ .28 and per-book min pass ≥ .10 and
   corrected-eval accuracy ≥ baseline −1 task.

### Phase 2 — Persistence + verbatim channel (memory P1/P2/M3/M4; A2/A6)
9. `SpanStore` v4 + manifest + `OwnBrain.save` all channels + fingerprint; default chat
   gist+span; exact raw optional. Gate precedent: span/exact hits bypass gate, `gate_use`
   decision unchanged, `last_trace` reports channel. Tests: memory E11/E12/E17/E18, adversarial
   T10–T12, T22.

### Phase 3 — Footprint & storage hardening (M6/M7/M8/F9/F12; only after gate v2 is frozen)
10. Release optimizer state from GPU; CPU packed keys behind `cpu_keys` (measure Q=64 gate
    latency before default); exact uint16 surprises/pruning on new builds only. **Do not**
    rebuild the active gist to 159,360 rows in this upgrade; if later rebuilt, rerun Phase 1
    calibration and the budget decision (memory R8).

### Phase 4 — Research only (not root)
11. Learned logistic gate: only if all-book CV shows ≥ +0.03 AUC over margin38 with disjoint
    bootstrap CI and the Phase 0 eval harness confirms no accuracy regression; otherwise no.

### Vetoes / blockers (any unresolved blocks merge)
- **B1 (V1):** no silent store truncation/data loss; `episodes` in a gate artifact cannot be
  made stale by a first write. → Phase 0.1.
- **B2 (V2):** no 10× gate budget selection on a leaked eval set or a per-candidate gate
  window. → Phase 0.3; gate can ship only as calibration-only/provisional until fixed.
- **B3 (V3):** gate artifact without store content digest + model/LoRA/tokenizer fingerprint +
  feature/window/key_mode/sdr_k + per-book report → no merge of any v2 gate file.
- **B4 (V4):** no claim of context-stable exact recall from aligned-only tests; SpanStore or
  an explicit declared horizon is required. → Phase 2.
- **B5 (V5):** no in-place mutation of active benchmark stores/gates by chat or tests;
  hash-before/after asserted. → Phase 0.4.
- **B6 (gate I4/I5):** exact/span precedence unchanged, single `gate_use` call path, legacy
  v1 artifacts byte-compatible. → Phase 1.5–1.6.

---

## 8. What would change my scores / limits

- **Gate (3.88):** ↑ to ~4.2–4.3 if Phase 1 ships with all-doc stratification, `margin38`
  verified on all-40 books, holdout FPR in `[budget−0.02, budget+0.03]`, per-book min ≥ .10,
  and the corrected-eval budget decision; ↓ if the all-book probe's margin38 vs zmean gap is
  noise (bootstrap CI on 320/150 prompts not yet computed for margin38; could overlap), in
  which case the feature flag still allows either and the correctness score should be judged
  on the protocol, not the feature choice.
- **Memory (4.35):** ↑ if SpanStore passes E5/E6/E17 on real 10× data, `overflow="raise"` is
  audited across all call sites, and CPU packed Q=64 is benchmarked; ↓ if `exact_margin=1/64`
  cuts aligned-prefix recall or if the v4/manifest format cannot be loaded by old readers
  without error (needs explicit version gate).
- **Adversarial (4.60):** ↑ if it adds a minimal measured remediation (not just requirements)
  and an OOM measurement; ↓ only if a re-probe falsifies one of F1–F5 (my independent check
  reproduced F5's .653 and per-book numbers exactly, so unlikely).
- **Evidence that changes the merged plan:** if the corrected 10× eval shows base≈gated for
  all budgets (plausible given `gated==ungated`), then the gate has no measurable accuracy
  job at 10×; its purpose becomes false-use control only and the budget can be chosen purely
  by holdout FPR + per-book pass (e.g. .15–.25), without the 96-task sweep. If the corrected
  eval shows a memory effect, the sweep + N6 fold test become mandatory.

---

## 9. Appendix — commands and key output for this round

```
$ python3.13 C:/Users/User/AppData/Local/hermes/cache/scratch/gate_diag3.py
loaded N=160864 pos=320 val=150 in 8.4s
s1       {"auc": 0.653, "pos_med": 0.6289, "neg_med": 0.6094, "book_spread": 0.0754,
          "pos_neg_gap": 0.0195, "budgets": {"0.25": {"thr": 0.637, "tpr": 0.406, "book_pass_min": 0.0, ...}}}
z        {"auc": 0.787, "pos_med": 7.075, "neg_med": 6.1648, "book_spread": 1.7062,
          "pos_neg_gap": 0.9102, "budgets": {"0.15": {"thr": 7.06, "tpr": 0.516, "book_pass_min": 0.12},
          "0.25": {"thr": 6.6947, "tpr": 0.678, "book_pass_min": 0.12}}}
margin38 {"auc": 0.812, "pos_med": 0.0834, "neg_med": 0.0502, "book_spread": 0.0525,
          "pos_neg_gap": 0.0332, "budgets": {"0.15": {"thr": 0.0752, "tpr": 0.613, "book_pass_min": 0.0},
          "0.25": {"thr": 0.0642, "tpr": 0.766, "book_pass_min": 0.25}}}
wrote gate_diag3_out.json in 8.5s
```

Cross-check with adversarial's `probe_gpu_gate_books.py` output: all-40 pos n=320 med .6289,
val med .6094, AUC .653, saved .5607 → mem_use .944 / val_use .833 — identical to the s1 row
of my probe. Full per-book z means in `gate_diag3_out.json`.
