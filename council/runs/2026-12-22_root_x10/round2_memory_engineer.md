# Round 2 — Cross-Review & Scores: Memory / Runtime Engineer
**Run:** `council/runs/2026-12-22_root_x10/` · **Mode:** read-only (no source edits; probes under run dir / scratch; 2 short GPU probes ≈ 10 s total)
**Inputs:** `round1_gate_scientist.md`, `round1_adversarial.md`, `round1_memory_engineer.md` (+ my Round-1 probe files)
**Probe artifacts this round:** `_probe_round2.py` → `_probe_round2_out.json`, `_probe_round2_b.py` → `_probe_round2_b_out.json` (in this run directory).

---

## 0. Verdict up front

- **Adopt from the gate proposal:** the `zmean` feature, the negative-quantile budget threshold with a `thresholds` curve, the v2 artifact schema/provenance, and — most important for the build — **one shared `gate_use` / `memory_gate_score` call path used by chat, ask, verifier and prune** with `gate_feature` carried so z-units can never be mistaken for sim-units.
- **Adopt from the adversarial review:** its blocker list is correct and independently corroborates my probes on `max_items` (F1), block-local keys (F2) and SDR `sdr_k` (F7). I adopt: `block > max_ctx` validation, explicit duplicate-`doc_id` policy, per-doc write staging (no orphan rows on mid-doc failure), the cache `tofile` resume bug as a blocker (I had filed it only as a risk), `span_prune_memory`'s `range(4)` assumption, eval-label leakage caveats, chat not writing the shared experiment store, single `exact_thresh`, channel-provenance in confidence, `ask` when gist is empty, `PrototypeMemory` capability check, and its V1–V7 veto list as merge gates.
- **One correction to the adversarial review:** F12's magnitude ("hundreds of GB copied → plausible OOM contributor") is not supported by measurement — appending 31×256 rows to a 160k-row GPU store takes **0.08 s** (transient ≈2× key tensor). The measured 10× dual footprint is 1,051 MB = 491 MB keys + 168 MB model + **270 MB retained optimizer** + ~110 MB other, so releasing `OwnCortex.ck` and replacing the raw exact channel are the real footprint fixes.
- **Three new-edge hypotheses I probed and falsified** (recorded so nobody spends build time on them): SDR top-64 codes are stable across GPU runs and CPU↔GPU on 6 prefixes; `zmean` fp32 `sum/sumsq` equals the fp64 reference to ≤1e-5 at 10×; no BPE token or 16-token span in a 3,000-position sample decodes with U+FFFD.
- **Six new edge cases/failure hypotheses that neither other proposal covers** (§4), with test methods; one is quantified (gate `±5% episodes` tolerance accepts a store whose zmean moved by up to 0.09 on a ~6 % row change).

---

## 1. What I adopt / build on from the gate proposal

| Gate idea | Where it lands in my Round-1 design | Change to my proposal |
|---|---|---|
| **`zmean = mean_t (s1 − μ_rest)/σ_rest`**, top-1 excluded from row stats; mean over last ≤64 positions; `var` floor 1e-12; `0.0` for N∈{0,1} | Replaces nothing in my store format (good — orthogonal to persistence). I adopt it as the gate feature interface and require the gate artifact's `feature` to travel with `gate_threshold` in **my manifest** (`"gate": {"feature", "threshold", "budget", "artifact_sha256", "store_sha256"}`). | My manifest previously stored only `gate_threshold`; extend it and make it the join key between store and gate artifact. |
| **Single shared sim pass returning row stats** (`s1, Σs, Σs²`) instead of `topk(k=1)` | I need this for my **CPU packed popcount path**: overlap/k sums and sums-of-squares are computable from integer popcounts chunk-by-chunk without unpacking keys (`Σ(ov/k)`, `Σ(ov/k)²`). Propose `EpisodicMemory.row_stats(q, need_topk=...)` used by `zmean`, `margin38` and `top1_mean`; the existing `topk_neighbors` becomes a thin consumer. | New shared helper in my P3 table (replaces "gate can reuse `topk_neighbors`"). |
| **Negative-quantile, tie-safe threshold + `thresholds` curve + holdout split** (`neg_quantile_budget`, achieved FPR ≤ budget, report `achieved_val_use_calib`/`tie_count`) | Adopt verbatim for the artifact contract; my acceptance tests will assert FPR ≤ budget + 0.03 on the holdout split and that the chosen `threshold` equals `thresholds[budget]`. | — |
| **Gate provenance schema v2** (`feature, threshold, val_false_use_budget, thresholds, episodes, dim, key_mode, sdr_k, calibration{seeds, pools, cortex_sha256, scorer_version}`) | Adopt, **plus** the two fields it lacks (see §4 N1): `store_sha256` and `tokenizer_sha256`. My manifest's `sha256` (computed at save) supplies `store_sha256`; the gate builder must fail if it is missing rather than recompute silently. | New: gate artifacts must carry exact `episodes` + `store_sha256`; no ±5% episode tolerance (evidence §4 N1). |
| **`gate_feature` + unit-safe loader** (unknown feature → ValueError; strict episode/mode checks; v1 absent → `top1_mean`) | Adopt; loader sets `brain.gate_feature` and `gate_threshold` atomically so `memory_gate_value` callers cannot compare z-units to a sim threshold. My manifest loader will merge `apply_gate_artifact(strict=...)` results into `brain.channel_status["gate"]`. | — |
| **Route `effective_alpha`, `generate_text`, `ask`, `verifier`, `span_prune_memory` through `gate_use`** | Adopt. One caveat: with my verbatim span channel the gate must only gate the **gist branch**. I add an explicit test: `gate_use == (False, 0.0)` (empty/tiny store) must **not** disable `SpanStore.match` (this combines gate I4 with adversarial T33). | New explicit precedence test (E21 in §4/§6 table). |
| **Legacy `top1_mean` default, v1 JSONs untouched, `_v2.json` sidecars, no format change** | Adopt; fits my "new files only, active artifacts untouched" rule. Gate v2 sidecars get named in the manifest, not by overwriting. | — |
| **Cloze sweep budget selection (smallest budget within 1 task of baseline)** | Adopt as the *procedure*, but qualify the evidence: adversarial T19/T21 shows the 96-task cloze harness has leaked "unseen" labels at 10× and per-candidate gate asymmetry (`verifier.py:88-113`). So the sweep is a **harness-preserving regression check**, not proof of 10× generalization. | My acceptance criterion "cloze unchanged" is downgraded to "harness unchanged"; I will not cite it as generalization evidence. |
| **Gate CPU cost (risk 7, unmeasured there)** | I can now give a number: packed-CPU Q=1 scan at 10× raw = 41 ms; Q=64 gate rows ≈ 2.6 s/prompt at 10× raw (~1.3 s on 10× gist). Recommendation: on CPU use `cpu_keys="fp16"` for gate rows or reduce `max_positions`; do not run `zmean` with 64 packed rows in interactive CPU chat. | New measurement feeding gate risk 7 and my R7. |
| **Gate proposal gaps I would not merge as-is** | (a) §5.1 keeps the **pos pool = first 4 stream files** at 10×, while adversarial's 40-book probe shows per-book mean spread 0.075 vs pos–val gap 0.0195 and pass rates 0.62–1.00 (27/40 books at 1.00). zmean may reduce this; it is untested. → Require positive pool stratified over **all docs in the store** (e.g. 8 prompts/doc) and report per-book pass-rate min/max + overall AUC. (b) Schema example has `dim: 768`; this cortex is **d=512** — illustrative only, but a literal copy would trip my loader. (c) verifier window mismatch (`h[:len(pid)]` vs last-64) is deferred by gate risk 6; acceptable only if `DECISIONS.md` records it and a parity test pins it. | Conditional: my veto V-M3 (§5). |

---

## 2. What I adopt / build on from the adversarial review

**Agreement / corroboration (independent measurements converge):**

| Failure | Adversarial probe | My Round-1 probe | Joint conclusion |
|---|---|---|---|
| F1 `max_items` 50k drop | P1: eps 160,864 → 50,000 on 3-row write; 14 docs left; docs still 40 | probe B: same, 3-row write → 50,000; present doc ids {0, 27..40}, docs 40 | Blocker. Fix is `max_items=None` = never shrink (my INV-3) + explicit `overflow` policy + chat passing store capacity. Their {27..40} vs my {0,27..40} differ only because my 3 synthetic rows carried doc_id 0. |
| F2 block-local keys | GPU A–E: aligned 8/8; len248 13/20 fails at first post-boundary token (`sim .766`); mid-block 1/8 & 6/8; `.969` never crosses `.97` | aligned 128/256/144 → `sim 1.0`, gold; shift-1 `0.7656`; mid `0.9062`; long-prompt tail `0.9375`; re-anchored `1.0` | Root cause identical; their probe adds the token-level decay table after the boundary, mine adds the re-anchor demonstration. Both show the existing recall protocol samples only block-aligned prompts (`span_prune_memory.py:104-109`). |
| F7 `sdr_k` mismatch | P2: 64-hot loaded with `sdr_k=128` → self-sim 0.5, exact all False | probe A: `sdr_k=32` on k=64 → rows still 64 ones, attr 32, false-exact 2/64 | Blocker for exact channel; fix is authoritative `stored_k` (my INV-2). |
| F9 pruning tie inflation | P7: 160,864 kept vs 159,360 target; per-doc 3,984–4,149; doc0 4,024 with ties | same numbers + tie counts (101 at byte 245 for doc0) | Fix in my INV-11 (`budget_mode="exact"`); also agree with F9's u8 range collapse: adopt `surprises` uint16 at save. |
| F6 dual save loss | static: `save()` primary-only | probe F: 119/119 written in both, 1 file saved, reload `exact_memory=None` | Blocker, fixed by manifest + atomic save (my P2/INV-5). |

**New things I adopt (not in my Round 1, or under-weighted):**

1. **`block > max_ctx` validation (T03, F10).** My E3 only covered read-length boundaries; `block=9` with ctx 8 raises an opaque `logits.gather` RuntimeError after truncation. Adopt: validate `1 <= block <= c.max_ctx` (and reject non-int/negative) in `read_tokens`/`read_text` before any compute; test with a dummy cortex.
2. **Per-doc write staging (T07b, F10 orphan).** My P3 "collect blocks then one append" becomes: compute **all** blocks of a doc into local key/val/surprise/doc tensors first, validate, then one commit (gist/exact/span + docs + next_doc_id) — any mid-doc failure leaves zero rows. Test by monkeypatching `hidden_logits` to throw on the 3rd block.
3. **Duplicate `doc_id` policy (T05, F3).** My P2 pre-validated uniqueness but had no `replace` path. Adopt explicit: existing `doc_id` → `ValueError` unless `replace_doc=True` (rebuild that doc's rows and span slice); `scale_memory_x10.do_read` gets an idempotency check and `--read` bounds validation (their negative-indexing point).
4. **Cache `tofile` resume bug (T06, F3) promoted to blocker.** I hit the same wall while probing (`np.load` misparses the 15,936-byte `uint16.tofile` buffers) and filed it as risk R11; adversarial verified the resume failure is deterministic for books 16–39. Adopt: `tokens_for_book` reads with `np.fromfile(dtype=np.uint16)` (or migrates cache to real `.npy` with a magic check), plus a `--read 16 20` resume test.
5. **Atomic save (T07, F3).** Already my P2 (tmp + `os.replace`, manifest written last). Add their crash-injection test and corrupt-copy load test (T28b); add a checksum in the manifest for each channel.
6. **`span_prune_memory.py:50` `range(4)` (T13b, F13).** I missed this. Adopt: any span build takes doc ids from the store's `doc_ids` and asserts coverage before writing; my `build_span_store.py` will do the same for 40 docs. Also adopt F13's gate-comparison caveat (raw store evaluated with compressed gate).
7. **Eval honesty (T19–T21, F4/F8).** Adopt in full as *caveats + follow-up*: 36/36 "unseen" cloze items at 10× come from in-store books; `verifier.continuation_logprob` truncates the prompt by candidate length → per-candidate gate; `used` counts only `rows[0]`. My acceptance numbers must therefore be labelled: "cloze harness preserved (labels known-leaky at 10×)", not "generalization preserved". I will run the 1× baselines on immutable copies per T29.
8. **Chat/eval must not mutate experiment artifacts (F6).** Adopt: `/own read`, `/save` and exit-save write to a separate user store (`cortex_v2/user_memory_*.pt` + its manifest) unless an explicit `--writable-artifacts` flag is set; the manifest records `store_role: "experiment" | "user"`; tests hash active artifacts before/after. My P2 only prevented cross-channel clobbering — this adds role separation.
9. **Single `exact_thresh` (F7).** Adopt: one config consumed by `_exact_memory_match`, the primary exact override in `generate_text` (`:379`) and `ask` (`:428`); stored in manifest; test that changing it moves both paths.
10. **Channel provenance in confidence (F7 + gate I9).** My `last_trace` + `conf["used_verbatim"]` extended to `conf["channel"] ∈ {"none","gist","exact","verbatim"}`, `conf["gate_feature"]`, and a test that `ask()`'s reported `used_memory` agrees with the actual `generate_text` branch for 10 prompts.
11. **`ask` early return when gist is empty (T33, F7).** Adopt: `ask` proceeds if gist, exact or span channel has content; early-return message only when all channels are empty. Needed for exact/verbatim-only usage.
12. **`PrototypeMemory` capability check (T25, F11).** Adopt: `OwnBrain` load validates `kind` supports the operations the requested mode needs (`write`, `nearest`, `query_probs`, `save`) and raises a clear error (or records `channel_status["gist"]="unsupported:prototype"` and disables gist) instead of an `AttributeError` inside `read_tokens`.
13. **Error policy (F14).** Adopt structured `brain.channel_status` (per channel: loaded/rows/reason) and `brain.load_warnings`; gate/exact/span failures surface a reason once rather than returning `0.0`/`None` with no trace; primary load failure raises with path + hint (no silent empty store).
14. **Chat wiring (F6/T27):** `OWN_EXACT` must follow the 8k fallback block; `OWN_SPAN` added alongside; `/own status` prints channel rows, gate feature, span-vs-gist doc counts, manifest digest short, fingerprint valid/stale. `QuoteIndex` must be invalidated on `/own read` and built from the active store path, not `QuoteIndex.from_store()` defaults.
15. **`doc_id < 0` rejected by default (F16)** unless `allow_negative_doc_id=True`; `docs["text"]` 8,000-char cap can be lifted for the active store by decoding from my span token stream (`OwnBrain.doc_text(doc_id, max_chars=None)`), test decode equals `cortex.decode(span.tokens_for(doc_id))`.
16. **F12 load-peak point:** adopt the "unpack creates `(N, d/8, 8)` uint8 transient before cast" observation (raw 10×: 163 MB transient CPU before the 326 MB fp16 copy); my packed-CPU path removes both. Reject the O(N²) causal claim (measurement in §0).
17. **Their score/veto machinery:** adopt V1–V7 verbatim as merge gates (mapped in §5). I do not adopt their alternative dimension weights for this table because the task fixes the five COUNCIL dimensions; I use weights stated in §3.

**Adversarial T01–T35 mapped to Round-1 proposals (after my adoptions):**

| Test | Covered by | Test | Covered by |
|---|---|---|---|
| T01 max_items | memory R1 (P2/INV-3) ✓ | T19 cloze leakage | **adopt** (eval, not in R1 of gate/memory) |
| T02 chat read/save/restart | memory R1 E12 + adopt F6 user-store | T20 candidate symmetry | **adopt** (eval/verifier) |
| T03 block>ctx | **adopt** (new to me) | T21 harness accounting | **adopt** (eval) |
| T04 degenerate reads | memory R1 E2/E3 (partial; adopt `block=1` doc) | T21b cid ≥ ctx | **adopt** (verifier guard) |
| T05 duplicate doc_id | memory P2 pre-validate; **adopt `replace`** | T22 roundtrip both channels | memory R1 E11/INV-5 ✓ (+ their fields) |
| T06 cache resume | memory R11 risk → **promote to blocker** | T23 prune budget | memory R1 E14/INV-11 ✓ |
| T07 atomic save | memory R1 P2 ✓ | T24 surprise range/re-prune | memory E16 partial; **adopt re-prune rule** |
| T07b mid-doc orphan | **adopt** per-doc staging | T25 prototype store | **adopt** capability check |
| T08 finalize missing chunk | **adopt** assertion | T26 error policy | memory `reason` partial; **adopt status fields** |
| T09 aligned prefix | gate R1/ memory R1 baseline ✓ | T27 8k artifact switch | **adopt** (chat wiring) |
| T10 boundary crossing | memory R1 E5 ✓ | T28 quote index | **adopt** (chat) |
| T11 mid-block start | memory R1 E5 ✓ | T28b corrupt checkpoint | memory E19 partial; **adopt copy tests** |
| T12 prompt > ctx | memory R1 E5 ✓ | T29 1× baselines | memory acceptance partial; **adopt full list** |
| T13 sdr_k mismatch | memory R1 E9/INV-2 ✓ (also gate I7) | T30 build_qa_set | **adopt** (eval builder) |
| T13b span50 range(4) | **adopt** (new to me) | T31 determinism | memory INV-13 ✓ (+ gate seeds) |
| T14 block variants | memory R1 E3 ✓ | T32 empty store | memory E1 ✓ (gate test 1/2) |
| T15 vocab mismatch | memory INV-1/E19 partial → **adopt load check** | T33 exact-only ask | **adopt** (`ask` early return) |
| T16 gate all-40 | gate R1 conditional (pos pool gap) | T34 /own status after trim | memory INV-4 partial → **adopt status** |
| T17 gate length invariance | adversarial only; **gate missed** | T35 footprint measured | memory R1 footprint ✓ (their requirement) |
| T18 gate per-book balance | adversarial only; **gate missed** | | |

---

## 3. Scores (proposal quality, COUNCIL rubric)

Weights used for the weighted average (stated because COUNCIL.md lists dimensions without weights): **Correctness 0.25, Edge-case coverage 0.20, Regression safety 0.20, Performance/footprint 0.15, Maintainability 0.20** (sum 1.00). Simple mean in brackets for reference. Proposal quality, not role, is scored.

| Dimension (weight) | Gate scientist | Memory engineer (self) | Adversarial reviewer |
|---|---:|---:|---:|
| Correctness (0.25) | 4.0 | 4.5 | 4.5 |
| Edge-case coverage (0.20) | 4.0 | 4.0 | 5.0 |
| Regression safety (0.20) | 4.0 | 4.0 | 4.5 |
| Performance & footprint (0.15) | 4.5 | 4.5 | 3.5 |
| Maintainability (0.20) | 4.5 | 4.0 | 4.5 |
| **Weighted average** | **4.18** (4.20) | **4.20** (4.20) | **4.45** (4.40) |
| Vetoes | conditional V-M3 | conditional V-M2/V-M3 scope; none on its own core | none as review; one correction (F12) |

### 3.1 Gate scientist — 4.18

* **Correctness 4.0.** Feature spec is explicit and implementable (`zmean` formula, top-1 excluded from `mu/var`, chunked row stats, `var` floor, N≤1 → 0). Probe is strong: 1× AUC .851/.801, 10× .718/.719 across two seed pairs, bootstrap paired difference +0.102…+0.236, `max` aggregation rejected on data. Deductions: (a) §5.1 keeps the 4-book positive pool at 10× even though adversarial's 40-book probe shows per-book spread 0.075 > pos–val gap 0.0195 and pass rates 0.62–1.00; `zmean` per-book balance is untested, so the calibration protocol does not yet guarantee the "≥.85 TPR on all books" implied by its §5.2 ranges; (b) schema example `dim: 768` vs actual d=512; (c) verifier window mismatch left open (risk 6) so "single decision rule" holds for the comparison but not for the input window; (d) exact/verbatim interplay only asserted as "untouched" (test 17), not designed.
* **Edge-case coverage 4.0.** 18 cases, good on gate math extremes (N=0,1,2,3,7,8; chunk boundary; NaN; SDR ties; budget=0/1; degenerate pools; stale artifact; legacy byte-equality; CPU/GPU parity; empty prompt). Missing the two empirical edges that matter most at 10× (per-book calibration balance; length/window invariance — adversarial's P9 shows 0.586→0.672→0.636 across window sizes for top-1; zmean's dependence on the number of positions averaged is not analysed). No test for store-digest binding or same-count rebuilds (my N1).
* **Regression safety 4.0.** Strong: legacy `top1_mean` default, bit-compat assertion to 1e-6, v1 JSONs untouched, `_v2.json` sidecars, loader lenient/ strict, 1× QA/lexical baselines in acceptance. Deduction: acceptance uses 10× gated cloze ≥34/96 as evidence while adversarial T19/T21 shows the 10× "unseen" split is entirely in-store and `gated == ungated`; the budget sweep is therefore a regression check only. Also `memory_gate_value` changing units when an artifact sets `gate_feature` can silently surprise any external caller comparing to a hard-coded 0.65 (mitigated by loader, not by signature).
* **Performance & footprint 4.5.** Measured: 7.9 s for 400 prompts on 10× with full-row stats; zmean avoids `topk`; I8 chunks at ≤64 MB extra. Deduction: CPU-only wall time unmeasured (risk 7); I supply the number (≈2.6 s/prompt at 10× raw with packed keys, ≈1.3 s on gist).
* **Maintainability 4.5.** One scorer + validator + artifact schema, clear edit list, handoff line, legacy path byte-identical. Minor: three features + thresholds curve + splits + artifact loader is more surface than the root needs at this stage, but it is coherent and documented.

### 3.2 Memory engineer (self) — 4.20

* **Correctness 4.5.** Root cause verified with GPU probes (aligned 1.0; shift-1 .7656; mid .9062; long-tail .9375; re-anchor 1.0 → gold token). Six storage/runtime defects reproduced with real commands (max_items drop; sdr_k authority; pruning ties 160,864 vs 159,360; stale `keys_shape`/missing pruning tag; dual save loss 119 vs 0; optimizer-retained 546.8 MB). Invariants numbered and testable. Deductions: span channel is unbuilt and verified only at component level (no end-to-end `exact_recall` run); the claim "tokens + fingerprint ⇒ hidden identical" is a determinism argument — probed this round and holds in sample (GPU run-to-run maxdiff 0.0; GPU↔CPU 1e-5; top-64 overlap 64/64 on 6 prefixes), but the build should still include a two-run repeat probe; `sdr_k`/`max_items` fixes duplicate adversarial's findings (not an error, but limits novelty).
* **Edge-case coverage 4.0.** 20 cases incl. 0/1-row stores, boundaries, boilerplate ambiguity (max mult 134), dtype/u8/u16, fingerprint staleness, doc-end chaining. Self-critique of misses confirmed by the other two: `block > max_ctx` (E3 gap), `span_prune` `range(4)`, duplicate `doc_id` replace policy, `ask` early return, `PrototypeMemory` channel, verifier per-candidate asymmetry, 10× eval-label leakage, and the cache `tofile` bug was a risk (R11) not a test. All adopted above.
* **Regression safety 4.0.** New artifacts/new module; active 1×/10× files untouched; v3 loads preserved; legacy `_exact_memory_match(h)` shim; manifest is additive; acceptance requires unchanged baselines. Deductions: changing `write` default to `overflow="raise"` needs a call-site audit beyond `scale_memory_x10.py` (e.g. `live.LiveLearner` paths); `cpu_keys="packed"` default is a behavior/performance change for CPU users of `EpisodicMemory` generally; `OwnCortex` optimizer release is outside the memory store and needs the second-cortex (task adapter) check.
* **Performance & footprint 4.5.** Measured: dual 10× load 0.34 s / 1,051.4 MB alloc / 1,157.1 MB peak; cortex 546.8 MB with 269.6 MB optimizer; CPU raw fp32 652.7 MB vs packed 20.4 MB @ 41 ms Q=1; append 0.08 s; exact scan 0.05 s. Projections labelled as projections. Deduction: Q=64 packed gate cost only projected (now ≈2.6 s); span match latency is design-level (hash + verify) not measured end-to-end.
* **Maintainability 4.0.** Clean module boundary (`SpanStore`), manifest schema, invariant table, 20-case test table. Deduction: larger blast radius than gate (new module + changes to `live.py`, `cortex_v2.py`, `chat.py`, builders) and four new concepts (manifest, fingerprint, overflow policy, packed CPU keys) land at once; ordering in §5 splits it so each step is independently revertible.

### 3.3 Adversarial reviewer — 4.45

* **Correctness 4.5.** Highest verification density of the three: nine CPU probes, GPU A–E decay table, 40-book gate reproduction with per-book spread, cache magic check, duplicate-read probe. Every F1–F6 claim I re-checked matches my independent numbers. Deduction: F12 "O(N²) … hundreds of GB … plausible OOM contributor" is unmeasured and, per my measurement, not a bottleneck (0.08 s; transient 2× keys); the actual measured 10× hogs are optimizer retention and dual keys. Minor: F15 "untracked" is a git-state observation; F10 `block>ctx` and `read_text` paths are partly static; the "hundreds of GB" wording overstates.
* **Edge-case coverage 5.0.** 35 numbered tests with expected behavior + current evidence, plus §3.4 acceptance checks and two independent probe protocols; 8 edge-case directions I had not enumerated (block>ctx, duplicate doc_id, cache resume, orphan blocks, eval leakage, candidate asymmetry, prototype crash, quote index). Only missed edge categories are the span-channel-specific ones that did not exist in its scope (§4) and gate-math precision (cross-device / fp32) — none expected of a review of current code.
* **Regression safety 4.5.** Veto list V1–V7, baseline values pinned, immutability of artifacts, require measured `max_memory_allocated`. Deduction: the proposed bar "no FAIL rows may remain on T01…T13" would veto any build without a design for T10–T12, which the review deliberately leaves open (acceptable for a review, but it is a gate without a spec); also its §3.2 dimension weights differ from COUNCIL.md (fine as a suggestion, not adopted here).
* **Performance & footprint 3.5.** Correctly flags unpack-all-on-load, per-write `cat`, and unmeasured 10× peaks, and demands T35 numbers; but contributes no measured load/read/query/peak figures of its own for the 10× store (probe runtimes only: 3.2 s, 5.9 s), and the one quantitative footprint claim (F12) is wrong in magnitude. The direction (measure, don't assume) is right.
* **Maintainability 4.5.** Failure register with IDs/severities/line refs, test table, JSON evidence schema, acceptance checklist — directly usable by builder and verifier. Deduction: some fix directions overlap/conflict (F2 options a/b/c without picking one; T10–T12 thresholds depend on semantics chosen).

---

## 4. New edge cases / failure hypotheses the other proposals missed

Probed items marked **[probed]**. None of these appears in either Round-1 proposal or its test tables.

**N1 — Gate artifact `±5% episodes` tolerance accepts a different store [probed].**
Gate §4.5 / I6 rejects only when `episodes` differs by >5%. Fixing my pruning-tie defect changes 10× compressed from 160,864 to 159,360 rows (−0.94 %) and changes which keys are present; a rebuilt store with same row count (different keys, e.g. re-read with LoRA change) passes the check with 0 % difference. `zmean`'s μ/σ are computed over the current store's N rows, so the score shifts.
*Measured* (`_probe_round2_b_out.json`, 3 val prompts, 10× compressed): dropping 1 % of rows (N 160,864 → 159,255) moves zmean by −0.024…+0.0001; dropping ~6 % (→151,292) moves it by up to **−0.090**. Real pruning-fix changes are of that order. **Fix:** gate artifact must carry `store_sha256` + exact `episodes` and loader must fail closed (strict) or warn with `reason="store_digest_mismatch"` (lenient); never accept on count tolerance alone.
*Test:* build a 0.99×-subsample copy of the 10× gist store, recalibrate, load the full-store artifact (row delta 1 % < 5 %) → strict raises, lenient warns + reports Δz on 20 fixed prompts; assert manifest `store_sha256` equals artifact `store_sha256`.

**N2 — Concurrent saves: last writer wins and orphans the other writer's companion channel.**
Neither proposal defines multi-writer behavior. Two chat processes (or a chat plus a background `/own read` builder) on the same store: P1 loads, adds doc 41, saves primary→manifest; P2 (stale, loaded earlier) adds doc 41' and saves → manifest sha matches P2's primary but exact/span files may be P1's or a mix; readers see manifest/ channel digest mismatch.
*Test:* spawn two processes on a scratch copy, each `OwnBrain(memory_path=copy)` → `read_tokens` one distinct doc → `save()`; assert: second save raises `StoreConflictError` (compare manifest `sha256`/`mtime`/`store_id` before replacing; or exclusive lock file `*.lock`), leaving first writer's store intact; after adding lock, exactly one succeeds and manifest digests validate. Also assert no partial mixed state is loadable (loader validates per-channel sha).

**N3 — Gist trim/prune orphans the span channel (channel-set divergence).**
`overflow="drop_oldest"` (or a future gist rebuild/prune) removes gist rows/doc ids while the span channel still holds those docs. Then `exact_recall` returns spans for a doc that `retrieve_sources`/`ask` cannot cite (`docs` entry may be gone), and `n_tokens` checks disagree between channels.
*Test (fixture):* gist 5 docs + span 5 docs, write until `max_items` trims to 2 docs; assert `exact_recall` for trimmed docs returns `reason="doc_not_in_active_channels"` (policy: span follows gist membership, or explicit `span_only=True` mode), and `brain.channel_status` reports `gist_docs=2, span_docs=5` with a warning; same test after `prune_by_surprise`-style rebuild of gist (rows changed, doc set same → allowed, but manifest must record both row counts).

**N4 — Suffix-hash collision must be harmless (verify-by-token).**
`SpanStore.match` uses a 64-bit rolling hash over the suffix window. Birthday bound at 318k positions is ~3e-9, so collisions are negligible in production, but a hash bug (wrong base, integer width, token id ≥ base) would silently return a wrong span if candidates were trusted without verification.
*Test:* build the index with a deliberately degenerate hash (8-bit / base 1, forcing heavy collisions) on a synthetic 3-doc store; assert `match` still returns only token-verified positions (never a wrong span), returns `ambiguous=True`/None when tied positions disagree, and is deterministic across two runs. Also property-test `hash(cue[-L:])` equals index hash for 1,000 random positions including tokens 0 and 16383.

**N5 — `save()` path aliasing clobbers a companion channel.**
`brain.save(path)` with `path == exact_memory_path` or `path == span_path` (a realistic copy/paste mistake, or `save(OWN_MEM)` where `OWN_MEM` was set to the span file) would overwrite the exact/span payload with the gist payload; my P2 only forbade writing channels into the primary path.
*Test:* construct a brain with all three channels in scratch; call `save(span_path)`, `save(exact_path)`, `save(primary_path)`, `save(manifest_path)`; assert the first three raise `ValueError("path is another channel's artifact")` (compare resolved paths), the last writes manifest atomically; assert sha256 of every channel file unchanged after each rejected call.

**N6 — Crash between channel writes leaves a stale manifest that points to new files.**
My manifest is written last (good), but if crash happens after primary is replaced and before manifest, the old manifest's `primary.sha256`/`rows` no longer match the file on disk. Loader must detect this instead of loading channels by stale manifest metadata (e.g. old exact path or old counts).
*Test:* on scratch copies, save once; overwrite primary with a new save (or append bytes) while leaving manifest untouched; load via manifest: assert `channel_status["manifest"]="stale"` with the mismatching field, primary loads (its own meta is self-describing), companion channels load only if their sha matches manifest, and the loader does **not** trust stale row counts; then `save()` rewrites a consistent manifest. Also test truncated/corrupt manifest JSON → warning + explicit-arg-only load.

**N7 — Tokenizer swap with same vocab size.**
Fingerprint covers checkpoint + LoRA bytes; adversarial F15 covers stale result files; neither covers a tokenizer file replaced with same `vocab_size` but different merges/byte mapping. Stored token ids then decode to different text and span boundaries shift (ids are still valid `< V`).
*Test:* copy `corpus_v2/bpe_16k.json`, alter a merge/vocab entry without changing count, construct `OwnCortex(tokenizer_path=copy)`, load a span built with the original → assert `exact_status.reason == "stale_tokenizer"` (fingerprint includes `tokenizer_sha256`), `generate_text` emits no spans; and a decode spot-check over stored tokens differs. (My R13 listed this as a risk; it is a missing test in both other proposals.)

**Hypotheses probed and FALSIFIED this round (do not spend build effort):**

| Hypothesis | Probe result (`_probe_round2_out.json`) | Verdict |
|---|---|---|
| SDR top-64 codes / exact flags flip between GPU runs or GPU↔CPU (fp16 vs fp32), at 0.97 threshold | L ∈ {32,64,128,200,255,256}: GPU run-to-run `maxdiff = 0.0`; GPU↔CPU `maxdiff = 1e-5`; top-64 overlap **64/64** in all 6; CPU forward 256 tok = 0.086 s | Not observed. Keep `exact_margin` hardening for duplicate-key ties only; no cross-device veto needed. |
| `zmean` fp32 `sum/sumsq` variance cancellation (sq/N − mu²) at 10× with 1/64-quantized sims | 3 prompts (T=38/18/13, N=160,864): fp32 vs fp64 `max_abs_z_diff ≤ 1e-5`; `min_var32 ≈ 2.1e-3–3.2e-3`; rows with diff >1e-3: 0 | Not observed; still use float64 accumulators as free insurance, no blocker. |
| Span token slices split UTF-8 multibyte characters → U+FFFD in decoded spans | 3,000 random positions: 0 single tokens and 0 16-token spans decode with U+FFFD in `bpe_16k` | Not observed for this tokenizer; keep a boundary scan test only as cheap regression (other vocab/tokenizers could differ). |

---

## 5. Merged implementation order, blockers/vetoes, score sensitivity

### 5.1 Recommended order (single builder per phase; each phase leaves the old defaults working)

**Phase 0 — Storage safety and loader contract (small, no new concepts).** `live.py` + `cortex_v2.py` + `verifier.py` one-line wrapper only.
1. `EpisodicMemory`: `max_items=None` never-shrink semantics; `overflow∈{raise,drop_oldest}`; authoritative `sdr_k`; `keys_shape`/`rows` validation; atomic `tmp+os.replace` save; optional `surprises` uint16 with version bump; `cpu_keys` flag (default unchanged until benchmarked).
2. `OwnBrain`/`read_tokens`: validate `1≤block≤max_ctx`; reject `doc_id<0`; duplicate-doc policy with `replace_doc`; per-doc staging (compute all blocks → validate → single commit); single `exact_thresh`; `ask` early-return only when all channels empty; `channel_status`/`load_warnings`; `PrototypeMemory` capability check; stop broad-silent `except` in gate/exact (reason returned once).
3. `OwnCortex`: drop optimizer/step from `self.ck` (measured −269.6 MB); print attribution of remaining overhead for R14.
4. `scale_memory_x10.tokens_for_book`: `np.fromfile`/magic-checked cache; `--read` bounds validation; duplicate-doc skip/error; `--finalize` doc-coverage assertion.
*Tests:* adversarial T01–T05, T07b, T08, T13, T15, T25, T26, T28b, T32, T33; my E2, E3, E9, E10, E13, E18, E19; INV-1/2/3/8/11 unit tests. **Blocker:** none. **Owner gate:** V1, V7 (F1, F7, F10).

**Phase 1 — Verbatim span channel + manifest + chat isolation (my P1/P2 + adversarial F6/F13).**
5. `span_store.py` (`SpanStore`, tests N2–N7, E1–E8, E14–E20, E21); `build_span_store.py` (doc ids from store, not `range(4)`); 10× + 1× span artifacts + manifests (~1.0 MB / 0.10 MB).
6. `OwnBrain.save/load` manifest (channel roles, sha256, fingerprints incl. `tokenizer_sha256`, gate link), `generate_text` span stepping, `exact_recall`, `last_trace`, confidence `channel`.
7. `chat.py`: `OWN_SPAN`, 8k fallback for `OWN_EXACT`/`OWN_SPAN`, write to user store (not experiment artifact) unless `--writable-artifacts`, `QuoteIndex` invalidation/active path, `/own status` channel lines.
*Acceptance:* recall protocol ≥ raw (16/64 exact, mean_top1 ≥0.291); long-context eval 100 % vs raw 0 %; val suffix false-trigger ≤0.1 % at default `min_suffix`; 1× QA/lexical/cloze baselines unchanged on immutable copies; footprint: gist+span chat ≤0.5 GB allocated, span disk ≤1.2 MB; hash of active artifacts unchanged after chat smoke. **Blockers:** Phase 0; Integrator/Architect sign-off on user-store routing. **Owner gate:** V1, V4, V5, V6.

**Phase 2 — Gate v2 (gate scientist + adversarial calibration fixes).**
8. `memory_gate_score/gate_use/gate_feature` + route `effective_alpha`, `generate_text`, `ask`, `verifier`, `span_prune_memory`.
9. `calibrate_gate_for(v2)`: **positive pool stratified over all docs in the store** (not first 4), per-book pass-rate reporting, neg calib/holdout split, tie-safe budget, `store_sha256` + exact `episodes` in artifact, thresholds curve; `_v2.json` sidecars for 1× and 10×; cloze budget sweep labelled as harness-preservation only.
*Tests:* gate 1–18 + adversarial T16–T18 + my N1 + E21 (verbatim unaffected when gate closed). **Blocker:** gate artifact without digest/exact-count is vetoed (V-M3); per-book floor must be reported (e.g., ≥0.6 at chosen budget, else escalate to Domain Scientist root fix). **Owner gate:** V3.

**Phase 3 — Eval-harness honesty (adversarial F4/F8/F13/T19–T21, T29–T30, T28).**
10. `verifier.continuation_logprob`: gate computed once per prompt with shared window, exact path reported not silently disabled, candidate-length truncation guard; `used` per task.
11. Relabel/extend cloze splits for 10× (or explicitly mark in-store); `build_qa_set` N-doc generalization; `span_prune_memory` doc coverage + gate argument; `QuoteIndex` from active store; `docs["text"]` full via `doc_text()`.
*Tests:* T19–T21, T21b, T28, T29, T30, T31; 1× baselines re-run on copies. **Blocker:** Phase 2 for gate-field parity; T29 must pass before any benchmark number is cited in DECISIONS. **Owner gate:** V2.

Rationale for order: Phase 0 removes silent corruption paths before any new format exists; Phase 1 delivers the council's recall goal with no gate dependency (verbatim bypasses similarity gating by token evidence); Phase 2 is orthogonal to storage and can be scored on its own artifact; Phase 3 fixes the measuring instruments so final claims are interpretable. No phase touches active artifacts; chat flips to new artifacts only at the end of Phase 1/2 via manifest presence.

### 5.2 Blockers / vetoes (my votes as Memory/Runtime Engineer)

* **V-M1 (hard):** any write path that can drop rows without explicit caller opt-in (`max_items`). → Phase 0 must land.
* **V-M2 (hard):** `save()` that persists only the primary channel, writes non-atomically, or lets two channels alias paths. → Phase 0/1 with manifest + path-aliasing guard.
* **V-M3 (hard, conditional on gate adoption):** gate artifact accepted without exact `episodes` + `store_sha256` + all-doc stratified positive calibration. Gate scientist's §5.1 as written fails this; amend before emitting `_v2.json`.
* **V-M4 (hard):** chat or tests writing to `cortex_v2/episodic_memory_16k_*` / `memory_gate_16k_*` in place. → user-store split (Phase 1) or explicit flag.
* **V-M5 (hard):** verbatim span emission with stale fingerprint or ambiguous/conflicting duplicate keys without `ambiguous` flag; hidden-exact one-hot with `sim == second_sim` (conflicting duplicates, 191 groups at 10×) without margin handling.
* **V-M6 (hard):** span channel membership diverging from gist without explicit policy + `channel_status` warning (N3).
* **V-M7 (soft):** introducing `zmean` into the manifest/chat default before the all-doc calibration + per-book report exists. Gate v1 stays default until then.
* I **endorse adversarial V1–V7** with the two notes: F12 magnitude corrected; T10–T12 must be scored against the declared span contract (their "FAIL by design" is a spec gap, not a test failure).
* My own proposal is **not mergeable standalone**: it needs gate provenance (manifest ↔ gate digest), adversarial's Phase 0/3 items, and F6 chat isolation. Score reflects that.

### 5.3 What would change my scores

| Proposal | Evidence that raises | Evidence that lowers |
|---|---|---|
| Gate scientist | §5.1 amended to all-doc stratified positives + per-book pass-rate min/max + `store_sha256`/exact-count; amended protocol shows per-book min ≥0.6 at chosen budget and holdout FPR ≤ budget+0.03 on a rebuilt store; verifier window parity test included → Correctness 4.5, Edge 4.5 → weighted **≈4.48** | 40-book zmean per-book pass rate still spans e.g. 0.6–1.0 with min book below floor at budget .25 (i.e., normalization doesn't fix book dependence); or cloze sweep shows >1 task drop at .25 → scale-validity concern, Correctness ≤3.5, weighted ≤4.0; CPU gate cost >1.5× baseline → Perf 3.5 |
| Memory (self) | End-to-end span build on 10×: long-context eval 100 %, recall ≥ raw, ambiguous-suffix exits ≥5 % flagged not wrong, all invariants pass probes (INV-7/9/10), T-map with zero uncovered rows, chat smoke clean with digests unchanged → Edge 4.5, Maint 4.5 → **≈4.45** | Fingerprint false-stales on re-serialized checkpoint without state-dict hashing; ambiguous suffix rate >5 % on real prompts or no span trigger on chat templates (utility fails); packed-CPU gate unusable and no fp16 fallback; a probe finds span channel returns a wrong-doc span on repeated boilerplate → Correctness ≤3.5, Edge ≤3.5 → **≈3.8** |
| Adversarial | Measured peak-memory profile for load/read/query/save at 10× with an OOM attribution, or a retraction/quantification of F12's "hundreds of GB" → Perf 4.5, weighted **≈4.60**; also if T01–T35 acceptance map is adopted verbatim by the Chair | If its test bar is applied literally without span semantics (T10–T12 "must pass" with no spec) and blocks the build, or if T16/T18/T19/T20 findings are disputed by gate/memory with new evidence → Regression/Edge adjust down (≈4.2); F12 already keeps Perf at 3.5 |

---

## 6. Evidence appendix (this round)

**Falsified hypotheses** (`_probe_round2_out.json`):

```
N1  L=32..256: gpu_run2run_maxdiff 0.0; gpu_cpu_maxdiff 1e-5; top64 overlap 64/64 all; t_cpu 0.02-0.088s
N2  N=160864: z32_mean == z64_mean (5.537/5.8278/5.7454); max_abs_z_diff <= 1e-5; min_var32 2.1e-3..3.2e-3
N3  3000 positions: single tokens -> U+FFFD: 0; 16-token spans -> U+FFFD: 0
```

**Gate tolerance quantified** (`_probe_round2_b_out.json`):

```
full N=160864 z=[5.5370, 5.8278, 5.7454]
subset 0.99 N=159255 (delta -0.99%) z_diff=[-0.0241, +0.0001, -0.0001]
subset next  N=151292 (delta -5.95%) z_diff=[-0.0236, -0.0896, -0.0235]
```

**Round-1 measurements reused:** dual 10× load 0.34 s / 1,051.4 MB alloc / 1,157.1 MB peak; `OwnCortex` 546.8 MB with 269.6 MB optimizer; append 31×256 = 0.08 s; exact scan 318,680 keys = 0.05 s; CPU raw fp32 652.7 MB vs packed 20.4 MB @ 41 ms Q=1; 160,864→50,000 truncation on 3-row write; dual save loses exact channel (119 vs 0); 160,864 vs 159,360 prune budget; 1,403 duplicate raw keys / 191 conflicting target groups; suffix stats L=8 0.05 % val present, L≥12 0/2000.

No source files modified. Probes wrote only to this run directory (`_probe_round2*.py|json|txt`); no store artifacts were written.
