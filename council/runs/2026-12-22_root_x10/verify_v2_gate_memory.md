# Adversarial Verifier V2 — Gate, Memory Recall & Math — Round 1 Audit

Run: `council/runs/2026-12-22_root_x10/` · Role: **Adversarial Verifier V2 (Gate, Memory Recall & Math)**
Mode: **read-only** (no source edits). Probes written only under this run dir (`_v2_probe_*.py` / `_v2_probe_*_out.json`). GPU wall time: 59.7 s (gate probe), 17.1 s (dynamic probe), 10.0 s + 5.0 s + 11.7 s (exact probes) — each under the 3-min cap.
Caveat: the Phase 0 builder was editing the working tree concurrently during this audit (`git diff HEAD` showed uncommitted changes to `cortex_v2.py`, `live.py`, `verifier.py`, `compress_memory.py`, `chat.py`, `scale_memory_x10.py`, `span_prune_memory.py`). Feature/math probes compute gates directly from store tensors (`_sim_chunk`) and are independent of the in-flight gate code; integration notes in §5 refer to the diff seen at ~19:10–19:16. No builder file was modified by me.

---

## 0. Verdict (ranked)

The two core designs are directionally right (`margin38` > `zmean` > `top1` reproduces on an independent prompt pool; all-doc stratification is the right call; `SpanStore` is the right fix for block-local exact recall), but **six veto-level defects block any v2 gate artifact or "context-stable recall" claim as specified**. Ranked by merge impact:

| ID | Severity | Finding | Veto |
|---|---|---|---|
| **V2-01** | BLOCKER | Negative-quantile rule is off by one; ties / rounding / budget 0 and 1 are wrong or contradictory | **V2-V1** |
| **V2-02** | BLOCKER | Calibration prompt length (median 12 tok, 0.6 % reach 64) ≠ deployment window (last ≤64); `margin38` rises 2.1× from L=4→64 on stored content; gate drifts 0.083 during one generation | **V2-V2** |
| **V2-03** | BLOCKER | Round-2 feature probe used a 30 k-char val slice (150 prompts), not the protocol's 400 k pool; AUCs move by .04–.07 between pools; acceptance `holdout ≤ budget+.03` is under-powered (17 % false-fail, 33 % false-pass at n=150) | **V2-V2** |
| **V2-04** | BLOCKER | Provenance: `store_sha256` needs a precise content definition (file sha changes on a re-save of identical content); manifest must never carry a bare threshold; artifact must carry feature/window/key_mode/sdr_k/achieved-FPR/tie count | **V2-V3** |
| **V2-05** | BLOCKER | "Exact = block-aligned verbatim" is false: SDR 64/64 code collisions make mid-block prompts (len 100/128/200) hit `exact=True` in 6/24, 12/24, 19/24 offsets; last-block off-by-one (full final block never matches); horizon closed form | **V2-V4** |
| **V2-06** | BLOCKER | `exact_thresh` semantics: `0.0`/`-1.0` ⇒ exact on any query (one-hot garbage); `1.0` does **not** disable; margin rule must scan all tied rows (duplicate groups up to 95 rows, 7 conflicting groups > k=16) | **V2-V4** |
| **V2-07** | HIGH | `margin38` excludes rank 2 and changes with N; `m28 = top1−mean(top2..8)` is statistically identical (paired diff −0.002 [−0.005, +0.001]), simpler and avoids a special case. Either justify exclusion or adopt `m28` | — |
| **V2-08** | HIGH | `gate_use` contract incomplete: empty store vs `threshold=None`, NaN threshold/score, remaining direct `memory_gate_value >= gate_threshold` call sites (in-flight `span_prune_memory.sharp_generate`), `ask` vs `generate_text` window mismatch | **V2-V5** |
| **V2-09** | HIGH | All-doc positives must be sourced from token cache / stream files: books 16–39 have no `corpus_v2/stream` file and `docs["text"]` is truncated to 8000 chars; `calibrate_gate_for` still hardcodes `stream[:4]` | — |
| **V2-10** | HIGH | `zmean` details: `s.max(dim=0)` snippet is wrong for chunked rows; float32 cancellation matters only for dense near-uniform rows (55 % z error at var≈1e-8); SDR grid sums are exact in float32 (verified) | — |
| **V2-11** | MED | Verifier per-candidate gate/window: **no current cloze task triggers it** (prompts 6–53 tok, max cand 7 tok); long-prompt spread measured 0.0008; in-flight `prompt_gate` fix removes gate dependence but leaves candidate-dependent prompt truncation for scoring; single-token-prompt collapse if candidate ≈ 255 tok | — |
| **V2-12** | MED | Dual-channel/`sdr_k`: gate calibrated on gist, exact bypasses gate; `live.load` still accepts requested `sdr_k` over stored k (in-flight); mismatched k silently kills exact (`sim=0.5`); each channel must self-check `0≤sim≤1`, self-sim=1.0 | — |
| **V2-13** | MED | `exact_margin=1/64` does not address the mid-block collisions (second sim was below max in those hits); "all tied rows same target" needs an all-row tie scan, not top-k | — |
| **V2-14** | LOW | CPU/GPU parity for SDR gate features is exact to ≤5e-7 (verified); index tie order (topk) is not guaranteed across devices — values-based gate unaffected, exact/`nearest` index path needs deterministic tie-break or abstain | — |

---

## 1. What I verified as sound (independent evidence)

| Claim | My check | Result |
|---|---|---|
| `margin38` > `zmean` > `top1_mean` on all-40-book positives | Independent val pool from full 400 k `val.txt` (150 prompts, seed 13), 320 pos (8/book, seeds 100+idx), same 16k GELU+LoRA, 10× compressed store | AUC `m38 .768 [.723,.813]` > `z .715 [.665,.766]` > `s1 .625 [.570,.676]`; paired bootstrap `m38−z = +.054 [+.015,+.092]`, `m38−s1 = +.145 [+.093,+.196]` (`_v2_probe_gate_gpu_out.json`) |
| CPU/GPU parity (SDR fp16 keys on CUDA vs fp32 on CPU) | Same prompts both devices (`_v2_probe_dyn_out.json`) | s1 diff `0.0`; z ≤ `4.8e-7`; m38 ≤ `2e-8` |
| No float32 variance cancellation for `zmean` on SDR grid | N=160,864 row of `ov/64` (`_v2_probe_math2_out.json`) | sum error `0.0`, sumsq error `1.2e-3` ⇒ var error ≈ `7.6e-9`; z64 vs z32 rel err < 1e-6 |
| Exact channel does not misfire on unrelated text | 150 val + 320 in-store sentence prompts queried against 10× raw (318,680 keys) and 10× compressed last hidden state | max_sim ≤ `0.797`; `0/470` ≥ `.97` |
| Current cloze eval does not hit per-candidate truncation | Tokenized all 96 `think_tasks_v1.jsonl` cloze prompts | prompt len 6–53 (med 15); max candidate 7; `0/96` have `len(pid)+len(cid) > 256` |
| Calibration pool duplicate leakage small | `_sentence_prefixes` with replacement, 300/600 draws from val | 298/300 unique; even/odd split overlap 4/300; first-300 vs last-300 overlap 2 |
| `torch.save` deterministic for identical payload | Save same store twice to scratch | identical sha; content digest `keys||vals||doc_ids` equal |

---

## 2. Detailed findings

### V2-01 (BLOCKER) — Negative-quantile rule: off-by-one, ties, rounding, budget edges

**Spec (Gate R1 §5.1 step 3):** `k = floor(budget*n)`, sort `neg_calib` descending, `t* = neg_sorted[k]`, claim `#{sn >= t*} ≤ k` and "empirical FPR ≤ budget".
**Falsified:** `t*` is the (k+1)-th largest; every index `0..k` is `≥ t*`, so the count is **≥ k+1** (more with ties). On the real val scores I collected (`_v2_probe_gate_gpu_out.json`, n=150):

| Feature | budget | round1 `>=` achieved FPR | strict `>` / nextafter `>=` | `ties_at_thr` |
|---|---:|---:|---:|---:|
| `zmean` | .10 | .1067 | .1000 | 1 |
| `zmean` | .15 | .1533 | .1467 | 1 |
| `zmean` | .25 | .2533 | .2467 | 1 |
| `zmean` | .40 | .4067 | .4000 | 1 |
| `margin38` | .25 | .2533 | .2467 | 1 |
| `margin38` | .40 | .4067 | .4000 | 1 |

The same literal rule on synthetic lists (`_v2_probe_math_out.json`):
- all-equal negatives (`[0.0625]*600`): **FPR 1.0 at every budget** (including 0 and .5) — tie catastrophe.
- `budget=1.0`: `k=n` ⇒ `t*=max(neg)+eps` ⇒ **FPR 0, TPR ≈ 0** (the spec's own test 9 expects TPR≈1 and threshold=min(neg)); `budget=0`: FPR `1/600` = 0.0017 (rounding-free rule), not 0.
- 4-dp rounding of the threshold changes membership: margin38 grid at budget .25 moved achieved FPR `.2583 → .2483`; two cases moved by one count. `margin38` per-row values live on a `1/384` grid (6-term mean of `1/64`), per-prompt mean over T=12 → `1/4608`; `top1` over T=12 lives on `1/768`. 4 digits is too coarse to call "budget-safe".
- Edge budgets: `budget<0` / `NaN` / `>1` undefined; `k==n` branch wrong; `all-equal` degeneracy (threshold > all values ⇒ FPR 0 ∧ TPR 0) must be reported, not silently accepted.

**Required rule (pick one and write it in the artifact):**
Let s[0]≥…≥s[n−1] be sorted calib negatives, `m = floor(budget*n)`.
- `0 ≤ m < n`: `threshold = nextafter_f32(s[m], +inf)`; `gate_use` keeps `score >= threshold`. Then `#{neg ≥ threshold} ≤ m` exactly (only indices `< m` are strictly `> s[m]`).
  - Equivalent alternative: `threshold = s[m]` with **strict `>`** in `gate_use` — but legacy is `>=`, so prefer nextafter.
- `m == 0`: same formula (`nextafter(s[0])`).
- `m == n` (budget ≥ 1): `threshold = min(neg)` (all pass) — or explicitly reject `budget ≥ 1`.
- Do **not** round the threshold down to 4 dp; if rounding is required, round **up** (`ceil` to float32) and recompute `achieved_val_use_calib` after rounding.
- Artifact must record: `comparison: ">="`, `budget`, `n_calib`, `m`, `threshold` (full float), `achieved_val_use_calib`, `achieved_val_use_holdout`, `tie_count_at_threshold`, `tpr_at_budget`, and a `degenerate: true` flag when TPR=0 or budget unattainable.
- Tests: budgets `{0, .01, .10, .15, .25, .40, 1.0}` on (a) real neg score lists saved to the run dir, (b) 1/64, 1/384, 1/4096 grids, (c) all-equal, (d) n=1, n=2, n=150, n=600; assert `achieved ≤ budget` after rounding too; assert `budget=1` yields threshold at min(neg); assert degenerate flag on all-equal.

### V2-02 (BLOCKER) — Length / position-window confound is not a footnote, it is the operating point

**Measured facts**
1. Gate calibration prompts are **short**: tokenized `_sentence_prefixes` pools (`_v2_probe_math_out.json`):
   - pos 4-book (300): med **11** tok, p75 16, mean 13.0; **30.0 % < 8 tok**, 72.3 % < 16, 99.7 % < 64.
   - neg val (300): med **12**, p75 18, mean 13.0; 28.7 % < 8, 69.7 % < 16, 100 % < 64.
   - pos all-40 (320): med **12**, p75 19, mean 14.2; 23.7 % < 8, 66.9 % < 16, 99.4 % < 64; only **0.6 %** reach 64.
   So every score in the R1/R2 tables is a mean over ~3–20 positions, `max_positions=64` is essentially never exercised.
2. **Same-content window length sweep** (query = last L tokens of the same 64-token window; 20 windows per source, `_v2_probe_dyn_out.json`):

| L (positions averaged) | 4 | 8 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|---:|
| `margin38` pos (book0) | .0773 | .0752 | .0912 | .1148 | **.1642** |
| `margin38` val | .0552 | .0614 | .0539 | .0531 | .0523 |
| `zmean` pos | 7.32 | 7.27 | 7.62 | 7.83 | **8.66** |
| `zmean` val | 7.07 | 6.37 | 6.20 | 6.06 | 6.03 |
| `top1` pos | .666 | .650 | .646 | .648 | .689 |
| `top1` val | .713 | .669 | .642 | .617 | .602 |

   On stored content `margin38` more than doubles (`.077 → .164`) while val stays flat (`.055 → .052`). The budget-.25 threshold fitted on short prompts (`.0693` on my pool) is far below the 64-window in-store score (`.164`) and above the 64-window val score (`.052`) ⇒ at deployment the same artifact uses nearly **all** in-store prompts and few val prompts — the calibrated "budget .25" is not the operating point. `zmean` moves oppositely for val (7.07 → 6.03), so its FPR shrinks with window length while TPR grows. Neither is length-invariant; choosing between them on short prompts may not hold at 64.
3. **Prompt-level correlation with T** (pos, T 3–64): `margin38` r = **+0.295**, `m28` +0.305, `m2` +0.342, `zmean` +0.045, `top1` −0.088. Length-binned AUC (pos vs val): `margin38` .640 (<8 tok) / .736 (8–16) / **.925** (16–32); `zmean` .615/.730/.816; `top1` .573/.603/.759. So AUC is strongly length-dependent and the pools are short.
4. **Gate drifts inside one generation.** `generate_text` re-gates every step on `h(cur[-256:])`, so the window grows from T to 64 and slides. On a 33-token book prompt, `memory_gate_value` went `.660 → .577` over 70 steps (spread **0.083**, 3× the round-2 pos–val median gap of .0195 for top1 / 2.5× the .028 gap for margin38; window 33 → 64). Any threshold in that band flips mid-generation ⇒ memory turns off mid-answer. Meanwhile eval (after the 0c fix) gates once on the prompt. Production and eval gate semantics differ.

**Required:** declare a canonical gate window and make calibration, `generate_text`, `ask`, verifier and `span_prune` use it.
- Either (a) gate **once per call** on the last `min(64, len(prompt))` prompt hidden states and keep that decision for the whole generation (matches eval; freeze gate), or (b) re-gate per step and calibrate on window = last 64 positions of mixed prompt+generation contexts (then the budget applies to a context length, not to a prompt). (a) is simpler, matches `verifier.prompt_gate`, and is what the current eval fix implies; choose it and document that "used_memory" is constant for a task.
- Build calibration prompts at the **canonical window**: concatenate/extend prompts to exactly 64 tokens (e.g., take the sentence prefix ending at the chosen point and pad left with preceding text), or calibrate a length-matched pool with a distribution matching deployment (ask templates are 100–240 tokens!). Record token-length distribution (histogram + min/median/max) in the artifact; report AUC/TPR/FPR by T bins `<8, 8–16, 16–32, 32–64, 64+`, and require per-bin FPR ≤ budget + tolerance.
- Acceptance must include the cross-window check: threshold chosen on calibration pool must yield holdout FPR within budget at **T=64** (not only at the pool's median T=12).

### V2-03 (BLOCKER) — Calibration pool provenance and statistical power

- **The Round-2 40-book probe did not use the 400 k val pool.** `gate_diag3.py` lines 39 and 77–78 pass `val_text` (400 k chars) to `feats_of`, which slices `text[:30000]`. So its 150 val prompts are from the first **30 k chars** of `val.txt`, while `calibrate_gate_for` (compress_memory.py:90) uses the first **400 k chars** and `n=300`. The R2 table's `.812 / .787 / .653` and all thresholds are therefore from a different neg pool than the protocol being specified.
- **Re-run on the protocol pool (400 k chars, 150 neg):** `m38 .768`, `z .715`, `s1 .625` (vs R2 `.812/.787/.653`). Order is preserved (`m38 > z > s1`, paired diff m38−z +.054 [+.015,+.092]); absolute AUCs and thresholds are not portable across val samples of n=150. The R2 table's numbers must not be quoted as the v2 acceptance baseline; re-measure with a pre-registered pool.
- **Sample sizes:** 320 positives (8/book) and 150 negatives. AUC 95 % CI is ±.045; per-book pass at 8 prompts has granularity .125 (1/8) and SE up to .18. A "per-book floor ≥ .10" is effectively "≥ 1 of 8 prompts" — not a meaningful floor. Recommend ≥20 prompts/book (800 pos at 10×, ~20 s GPU) and report Wilson intervals; floor expressed as Wilson lower bound or ≥2 of 8 with a stated CI.
- **Acceptance tolerance is under-powered:** with n_holdout=150 and budget .25, `P(holdout FPR ≤ budget+.03 | perfectly calibrated)` = **0.828** (17 % false-fail); `P(pass | true FPR = budget+.05)` = **0.332** (1-in-3 chance to pass a threshold 20 % over budget). At n=300 those are .896 and .246; at budget .30/n=150: .790. Replace the point rule with: holdout `n ≥ 300` (draw ≥600 negatives, split), report Clopper–Pearson/Wilson 95 % CI, accept if the CI upper bound ≤ budget + .05 **and** point ≤ budget + 2·SE (or use a binomial test with pre-registered α). At minimum state the test as "≤ budget + 2 SE" and record n.
- **Feature selection on the reporting set:** `margin38` was promoted over `zmean` using the same 320/150 probe that reports its AUC; paired CI on that probe was not computed. My independent pool still favors m38 (+.054), so the direction is credible, but the protocol should pre-register `margin38` and report paired bootstrap CIs for `m38−z`, `m28−m38`, `m38−s1` on the pre-registered neg pool; do not re-select features using the holdout used for acceptance.
- **Positive pool sourcing (V2-09):** the calibration protocol says "all store docs", but books 16–39 have no `corpus_v2/stream/pg*.txt` (only `memory_x10_tokens/pg*.npy`, raw uint16 `tofile` buffers, 15,936 B each), and `docs[d]["text"]` is 8,000 chars for all 40 docs while a book is 7,968 tokens ≈ 30 k chars. So `docs["text"]` covers only ~25 % of each book, and a naive "load doc text from the store meta" calibration will sample a biased prefix and decode-errors for raw caches. Specify: per-doc text = stream file if present else `np.fromfile(cache, dtype=uint16)` decoded (`np.load` fails on these files today); record per-doc source, n_prompts and a digest of the positive pool in the artifact; update `calibrate_gate_for` to take a doc list (not `stream[:4]`) and to handle whatever Phase 0b changes the cache format to.
- **Neg pool contamination:** val.txt vs 40-store books is not checked in code (N4 from R2). Add the 8-gram/suffix overlap check before calibration and record overlap rate; exclude overlapping prompts.

### V2-04 (BLOCKER) — Threshold provenance: digest, units, manifest

- **`store_sha256` must be a content digest of the *effective* store, not a file sha.** Measured: loading the 1× compressed store and re-saving it with the current `EpisodicMemory.save` yields a **different file sha** than the original (`a02c49…` vs `8e14b2…`) although `keys||vals||doc_ids` content sha is identical; two saves of the same payload are byte-identical. File sha would therefore go stale after any harmless load→save, and after the Phase 0 save() now adds `overflow` / manifest sidecars. Define: `store_sha256 = sha256(header || packed_keys_bytes || vals_bytes || doc_ids_bytes)` with header `{dim, key_mode, sdr_k, n_rows, n_docs}`, computed **after** load/migration/unpacking decisions; assert it changes when a book is replaced, rows permuted, or doc_ids reordered at constant N (the R2 N2 test). Same function must be used by the gate artifact, the manifest and the verifier.
- **Manifest must not carry a bare `gate_threshold`.** R1 schema puts `gate_threshold: 0.5607` in the manifest; v2 thresholds are in `margin38`/`zmean` units (.0642 / 6.69). A loader reading a float threshold without its `feature`+`window` silently compares wrong units (top1 .56 vs margin38 .064 ⇒ gate always open). If a threshold is in the manifest at all, it must be `{artifact_file, artifact_sha256, feature, window}` and never a bare float; or omit it from the manifest.
- **Artifact required fields:** `schema`, `feature` (enum), `scorer_version`, `window_positions: 64`, `window_policy` ("last_min_T_64" | "fixed_64"), `max_tokens`, `threshold` (full precision), `comparison: ">="`, `val_false_use_budget`, `thresholds` (per-budget table), `achieved_val_use_calib`, `achieved_val_use_holdout`, `tie_count_at_threshold`, `tpr_at_budget`, `tpr_by_len_bin`, `per_book` (pass rate + n per book), `n_pos`, `n_neg_calib`, `n_neg_holdout`, `pos_pool`/`neg_pool` digests + seeds, `episodes`, `n_docs`, `dim`, `vocab`, `key_mode`, `sdr_k`, `store_sha256`, `cortex_checkpoint_sha256`, `lora_sha256`/`lora_loaded`, `tokenizer_sha256`, `budget_status` ("provisional"|"validated"), `degenerate` flag. Fix schema example `dim: 768 → 512` (actual `d_model=512`; a strict loader built from the example rejects every real store). Keep the `episodes` ±5 % check only as a secondary hint — the exact digest is authoritative.
- **Loader validation:** missing/`null` `threshold` must raise (never mean "always on"); unknown `feature` raise; threshold must equal `thresholds[str(budget)]`; `key_mode`/`sdr_k`/`dim`/digest mismatch ⇒ strict raise, lenient warn + `gate_status="stale"` and do **not** run a v2 threshold against a mismatched store (either fall back to explicit legacy top-1 threshold with `feature="top1_mean"` or close the gate); `margin38`/`zmean` thresholds must be finite and ≥ 0 (feature outputs are non-negative: top1 is the max, so `s1 ≥ mean(rest)`); threshold 0 ⇒ warn "always-open".
- `gate_use` must take the decision from the loaded artifact/feature pair, never from a field named `gate_threshold` alone; `/own status` prints feature/units/staleness.

### V2-05 (BLOCKER) — Exact recall math: horizon, last-block off-by-one, and SDR collisions

Store layout (`read_tokens`, block B=256, block-local RoPE): for block b at s=256b with a next token, rows p=0..len(blk)−1, row p = `hidden(x[s..s+p])`, target `x[s+p+1]` (p=len−1 targets `x[s+len]`, the next block's first token). For the **last** block (`has_next=False`, `h=h[:-1]`), rows p=0..len−2 only; **the final token of a doc is never a target and has no key**.

Therefore for a query q of length L, with `W = q[-min(L,256):]`, an exact hit requires `W` to equal a block prefix `x[s..s+p]` with `p = min(L,256)-1` (same length and same tokens), i.e.:
- `L ≤ 256`: the **whole prompt** must start on a block boundary (offset ≡ 0 mod 256) and match that block's prefix. Mid-block starts get **0** exact tokens. An aligned prompt of length T on a non-final block gets **`256 − T + 1`** exact tokens (the `+1` is the block-end key that predicts the next block's first token), then the window slides off the block start (sim drops to .7656).
- `L > 256`: exact only if the **last 256 tokens are a complete block**; then exactly **1** token (target of the p=255 boundary key), then fail.
- Final block: prompt of length `b_len` (full final block) has **no** matching key; only prefixes ≤ `b_len−1` match (horizon `b_len − T` for the final block).

**Verified on GPU** (`_v2_probe_exact.py`, 600-token in-memory store, block 256):

| case | result |
|---|---|
| aligned block0 prefix len 100 / 255 / 256 | sim 1.0, exact, target = gold |
| aligned block1 prefix len 100, full len 256 | sim 1.0, exact, target = gold |
| mid-block +10 len 100 / +100 len 100 / +10 len 256 | max sim .9375 / .9375 / .7969, **0** exact |
| shift +1 len 256 | .7656, no exact |
| last-256 window ending at doc end | .7656, no exact |
| **final block full (88 tok)** | **.7656, no exact** |
| **final block prefix len 87** | **1.0, exact, target = ids[599]** (gold) |
| doc prefix len 599 (>256) | .9063, no exact |
| generation horizon from T=100 / 248 / 255 / 256 | **157 / 9 / 2 / 1** exact steps (= 256−T+1) |
| generation from mid-block +10 | **0** exact steps |

**False-exact via SDR quantization** (`_v2_probe_exact2.py`): query a 600-token book store with off-aligned mid-block prompts (offsets 1..24) and count sims ≥ .97:

| prompt len | 32 | 64 | 100 | 128 | 200 | 256 |
|---|---:|---:|---:|---:|---:|---:|
| offsets with sim ≥ .97 (of 24) | 1 | 2 | **6** | **12** | **19** | 0 |
| — offsets | 8 | 1,20 | 1,2,3,12,16,21 | 1,2,3,4,5,8,9,10,11,18,19,24 | 19 of 24 | — |
| targets wrong | 0 | 0 | 0 | 0 | 0 | 0 |

So "exact=True ⇒ prompt is a verbatim block-aligned prefix" is **false**: 64/64 top-code collisions let shifted prompts of length 100–200 fire the one-hot exact override frequently. In this book the emitted target happened to be correct (the matched key ends at the same token), which means the exact flag is not a verbatim certificate but the readout mostly still works for near-aligned in-book prompts; the hazard is that a collision with a *different* continuation (duplicate/boilerplate groups, cross-book near-duplicates) emits a wrong token with no gate. Also note the near-miss cluster for in-store arbitrary-offset 64-token windows: p90 .9375, max **.9688** (62/64) on the 1× store — one SDR bit below `.97`. Any `sdr_k` change, LoRA update or drift flips these into exact.

**Consequences / required:**
- Do not claim "context-stable exact recall" from the aligned-only `recall_test` (samples `start=b*256`, `j ∈ [1, 240)`; it never tests the final block, mid-block, >256 windows, or the full-block prompt). If `SpanStore` is deferred, publish the horizon formula above as an invariant, add it to `/own status` and the docs, and add boundary tests (T=2, 100, 248, 255, 256, 257, 600; final block full vs prefix; mid-block offsets 1..24; prompt >256).
- The `exact_margin=1/64` rule (Memory R1 §4.2) **does not fix** the mid-block collisions: in the len-100 offset-1 hit, only 1 row was ≥ .97 (second sim < .984), so margin passes and the shifted prompt still fires exact. The margin rule only helps conflicting duplicate-key ties.

### V2-06 (BLOCKER) — `exact_thresh` semantics, tie rule, and duplicate groups

- **`exact_thresh` is used as a raw `max_sim >= thresh` comparison** (`live.py:244`), and callers pass `2.0` to "disable". Measured on `_v2_probe_exact.py`:
  - `thr=0.97`, aligned ⇒ exact True; mid-block ⇒ False.
  - `thr=1.0` ⇒ **still exact True** on aligned queries because SDR sims are exactly `1.0` (64/64). So 1.0 is **not** an off switch.
  - `thr=0.0` and `thr=-1.0` ⇒ **exact True on any query** (mid-block sim .9375 → one-hot override; single-key store unrelated query sim .1719 → exact True). If any future caller/config passes 0.0 intending "off", it gets maximal false-exact.
  - `thr=2.0` disables by accident (sims ≤ 1).
  Required: unified API `exact_thresh: float | None`; `None` disables; validate `0 < thr ≤ 1` (raise on ≤0 or non-finite, or explicitly document `0 = always exact` behind a named constant — but never `0` as "disable"); keep `2.0` accepted as legacy disable; single knob for primary override (`generate_text:379`/`ask:428` hardcode .97) and `exact_sim_thresh` (default .97); record the effective threshold + `sdr_k` in the artifact/manifest/status (`.97` maps to ≥63/64 at k=64, ≥125/128 at k=128, **32/32 = 1.0 at k=32** — small-k stores cannot express .97 exactly).
- **Duplicate packed keys** (`_v2_probe_math_out.json`, all SQL-free CPU): 1× comp 11 groups/37 rows (max 10, 10 conflicting); 10× comp 184 groups/779 rows (max **81**, 153 conflicting, 709 rows, **5 conflicting groups > k=16**, 209 rows, max modal target count 5); 10× raw 335 groups/1,403 rows (max **95** with 68 unique targets, 191 conflicting, 902 rows, **7 conflicting groups > k=16**, 292 rows, max modal count 12); sleepraw 16 groups/53 rows. `query_probs` uses `sims.argmax(dim=1)` (first max, tie order unspecified) and `topk(k=16)` for the mixing weights. A margin/tie rule that only inspects top-k cannot see ties outside k (group sizes 21–95 exceed 16), and `argmax` picks an arbitrary row. Required: for the exact decision, scan the full row for `sims == max_sim` (or `>= max_sim - margin`), collect distinct targets; exact iff all tied rows share one target and `max_sim >= exact_thresh`; otherwise `exact=False` + `ambiguous=True` reason. Test with synthetic groups of size 3/17/81 and real conflicting groups (e.g. 1× group target_top 4434, 10× target_top 198/528/290).

### V2-07 (HIGH) — `margin38` definition: rank-2 exclusion and N-dependence

`margin38 = top1 − mean(ranks 3..8)` (6 terms, top-8 needed); fallback `s1−s2` for N=2, `0` for N=1. Issues:
- Excluding rank 2 discards the strongest ambiguity signal (a near-duplicate second match). `m28 = top1 − mean(ranks 2..8)` is **statistically indistinguishable** on my pool (AUC .766 vs .768; paired diff `m28−m38 = −.002 [−.005,+.001]`, `p=0.06`), is defined continuously for all N≥2 (`N=2 ⇒ s1−s2`, `N=3 ⇒ s1−mean(s2,s3)`), needs no `N=8` discontinuity and no separate N=3..7 branch. `m2 = s1−s2` alone is clearly weaker (.717, `m2−m38 = −.051 [−.075,−.028]`). Either adopt `m28` or state why rank 2 is deliberately excluded (and then still fix the N=3..7 definition: with `top[2:min(8,N)]` for N=3 the mean is `s3` only, for N=7 it has 5 terms — scale changes at N=8; document + golden vectors).
- Golden reference implementation for tests (drawn from the spec):
  - `top1(s) = s[0]`.
  - `margin38(s) = s[0] − mean(s[2:min(8,N)])` if N≥3; `s[0]−s[1]` if N=2; `0.0` if N≤1.
  - `zmean` per row: `mu = mean(s[1:])`, `var = mean((s[1:]−mu)^2)` (population, divide by N−1), `z = (s[0]−mu)/sqrt(max(var,1e-12))`; `0.0` if N≤1.
  - Prompt score = mean over last `min(T,64)` positions; `0.0` if T=0 or N=0.
  - Both features are non-negative (`s[0]` is the maximum); `zmean` is bounded by `sqrt(N−1)` → thresholds are N-dependent; artifact records N and digest.
- Tests: literal numpy reference vs implementation on synthetic sim matrices at N = 0,1,2,3,7,8,9,64,1000 (rtol 1e-5), row-chunked vs unchunked (`max_elems` small), duplicate-key rows, all-zero rows, dense negative cosines.

### V2-08 (HIGH) — `gate_use` contract and remaining duplicate call sites

Define and test the full truth table:
- `len(memory) == 0`: `(False, 0.0)` for any threshold, **including `None`**.
- `len(memory) > 0`, `threshold is None`: `(True, score)` (legacy "no gating").
- `len(memory) > 0`, threshold set: `(score >= threshold, score)`; `score` is the artifact feature's units.
- non-finite score or threshold: `(False, 0.0)` + one-time warning and `last_gate_error` (do not silently return 0.0 as "no match"); NaN threshold must not gate open.
- empty `h`/`T=0`: `(False, 0.0)`.

In the in-flight tree (19:10 diff): `span_prune_memory.sharp_generate` still does `float(brain.memory_gate_value(h)) >= brain.gate_threshold` (crashes on `None`, bypasses `gate_use`); `ask()` computes the gate over the full `pids[-max_ctx:]` prompt template (last 64 of prompt+passage+template) while `generate_text` re-gates per step; `ask` reports `used_memory` from the primary gate while the returned answer may be overridden by `_exact_memory_match` or the primary's `.97` exact path, and its confidence has no `exact_used`/`span_used` field. Route every site through `gate_use` (`effective_alpha`, `generate_text`, `ask`, `verifier`, `span_prune`), add channel flags to `ask()["confidence"]` and `last_trace`, and add a test that scans the source for remaining `>= *gate_threshold` comparisons (AST/regex) and fails if any exist outside `gate_use`.

### V2-10 (HIGH) — `zmean` implementation traps

- R1 §3.2 snippet `s1, i1 = s.max(dim=0)` is only valid for a 1-row tensor; with the specified row-chunking (`chunk = max(1, max_elems//N)`) the reduction must be `dim=1`. A literal implementation on a 2-D chunk returns column-wise max (or shape error). Write the chunk loop, not the snippet, and test `chunk=1` vs default vs unchunked.
- Precision: SDR grid (multiples of 1/64) sums are **exact** in float32 up to N≈2^18 (verified: sum error 0.0; sumsq error 1.2e-3 over N=160,864 ⇒ var error 7.6e-9). Dense near-uniform rows are not: synthetic N=160,864 row with σ=1e-3 gives z error 0.8 %, σ=1e-4 gives **z 4.396 → 1.994 (55 % error)** from `E[x²]−μ²` cancellation. Either compute `sum/sumsq` in float64 for `zmean` (cheap) or restrict `zmean` to SDR and raise/warn for dense. Also clamp var ≥ 1e-12 and guard `N==1`, `duplicate keys`, `all-equal rows` (z=0).
- `var` floor `1e-12` on duplicate/all-identical rows: assert finite; document that an all-identical-key store yields z=0 and therefore never gates (gate closed; only exact path can fire). A 1-key store cannot gate under `zmean` or `margin38` (both 0.0) — per-store calibration for N<8 must flag degenerate.

### V2-11 (MED) — Verifier per-candidate gate: real effect, but not on the current eval set

- Audited all 96 cloze tasks: prompt token lengths 6–53 (med 15), max candidate 7 tokens, `0/96` with `len(pid)+len(cid) > 256`. So in the current eval the per-candidate truncation never fires and all candidates share the same prompt hidden states/gate; `used = rows[0]["alpha_eff"] > 0` equals the per-task gate here. **Fixing `continuation_logprob` will not change the 1×/10× cloze numbers on this set** — which also means the current eval cannot validate the fix.
- On a synthetic long prompt (240–256 tokens) with 1–4-token candidates (`_v2_probe_dyn_out.json`), `len_pid` ranges 253–255 and gate spread is ≤ **0.0008** (negligible) because only 1–4 tokens of a 64-window shift. If a candidate approaches `max_ctx` (e.g. a long generated continuation passed to `continuation_logprob`), `pid` is truncated to 1 token (`pid=[0]` fallback if empty) and the gate is computed on one token — a large discontinuity. Fix as the builder did for gate (`prompt_gate` once per task) **and** truncate the prompt once per task using `max(len(cid))` (or the task's longest candidate) so every candidate is scored with the same prefix; add a synthetic test with unequal candidate lengths at prompt len 250/254/256 and assert identical prompt prefix, identical gate/`alpha_eff`, and no shape mismatch (`len(cid) >= max_ctx`).
- `verifier.prompt_gate` in the in-flight diff adds one extra full-prompt forward per task (fine) and is consistent with "gate once per prompt"; note it uses `memory_gate_value` (last 64) while the scoring context truncates `pid` to `max_ctx − len(cid)`; for prompts ≤ 192 tokens no difference; for 200–256 tokens the gate window is the last 64 of the full prompt, which is also the last 64 of any truncated prompt (since truncation is from the left) — consistent as long as truncation leaves ≥64 prompt tokens. Document that.

### V2-12 (MED) — Dual-channel gating/threshold consistency

- The gate is calibrated on the primary gist store only; `_exact_memory_match` runs **before** the gate in `generate_text` (I4, intended) and uses `exact_sim_thresh`; the primary's exact override inside the gated branch uses hardcoded `.97`. So two thresholds and two channels; thresholds must be unified (V2-06) and the exact channel's own calibration/status recorded (which store, N, sdr_k, threshold, `exact_margin`).
- In-flight `live.py` still lets `want_k = int(sdr_k)` override stored `sdr_k` on SDR stores (`EpisodicMemory.load`); `OwnBrain.__init__` passes `sdr_k=self.sdr_k` to the exact channel too. If primary k=64 and exact k=128 (or a caller passes 32), self-sim becomes .5 and exact silently dies; with want_k=32, 32-hot queries match 32-subsets of 64-hot keys with sim 1.0 (false exact). Phase 3 authority fix must: keep each store's own `sdr_k`, warn/raise on requested mismatch, and tests must assert self-query sim == 1.0 for every requested k and `sim <= 1.0` always.
- Manifest exact sidecar: with Phase 0 `OwnBrain.save` now writing `.exact.pt`, a chat `/own read` grows **both** channels and both docs; a gate artifact calibrated on the old N/store digest must be invalidated and recalibrated (digest check) — do not let chat silently use a stale v2 threshold. `exact_thresh` units depend on k; record it.

### V2-14 (LOW) — device parity / tie order

- SDR gate features: identical prompts, GPU fp16 keys vs CPU fp32 keys → s1 diff 0.0, z ≤ 4.8e-7, m38 ≤ 2e-8; feature arithmetic uses values only, so `topk` tie ordering does not affect gate scores. Index-selecting paths (`nearest`, `nearest_index`, `query_probs.argmax`, `exact` row choice) do depend on tie order; CPU/GPU may differ, and `torch.topk` ties are not specified by index. For exact ties, either scan all tied rows and abstain on conflict (V2-06) or define lowest-index tie-break explicitly and test both devices; `nearest_index` tests must compare values, not arbitrary indices, unless the tie rule is implemented.

---

## 3. Required tests (concrete, with expected results)

### Gate v2
| ID | Test | Pass criterion |
|---|---|---|
| V2-G01 | **Quantile rule matrix.** Save real neg score lists (from calibration) and synthetic grids (1/64, 1/384, 1/4096, all-equal, n=1,2,150,600) to JSON; run the calibration function for budgets {0,.01,.10,.15,.25,.40,1.0}. | `achieved_val_use_calib ≤ budget` for every budget incl. after rounding; `budget=1` threshold=min(neg), TPR≈1; `budget=0` threshold>max(neg), FPR=0; all-equal flagged `degenerate` (TPR=0 reported, not hidden); full float threshold recorded; `tie_count_at_threshold` matches independent recomputation. |
| V2-G02 | **Threshold equality semantics.** For a neg score exactly equal to the stored threshold, and one float32 ulp above/below: assert `gate_use` truth matches `#{neg≥thr} ≤ floor(b·n)`; assert `>=` vs `>` documented and consistent in all callers. | No off-by-one; threshold that lands exactly on a neg score never admits more than m negatives (nextafter rule). |
| V2-G03 | **Window-length invariance / calibration match.** Same 20 windows per source (book0 stored, val) evaluated at L=4,8,16,32,64; report mean score, TPR, FPR per L; run calibration at canonical window (T=64 prompts) and evaluate on 64-window holdout. | Per-L table recorded; threshold from calibration yields holdout FPR within [budget−.02, budget+.03] at **L=64**; if not, fail merge. |
| V2-G04 | **Calibration pool provenance.** Artifact includes pos/neg pool digests, seeds, n, token-length histogram, per-book n_prompts and source (stream vs token cache); recompute digests from files/token cache; assert books 16–39 present and sourced via `np.fromfile` cache (no `np.load` crash). | All 40 books contribute ≥8 prompts (10×) / all 4 docs (1×); digest mismatch raises. |
| V2-G05 | **Holdout FPR power.** With holdout n=300: report point + Wilson/CP 95 % CI; acceptance `CI_hi ≤ budget+.05` and `point ≤ budget+2SE`. Re-run with 2 different holdout seeds; report both. | Criterion passes only if CI-based; record n and CI in artifact. |
| V2-G06 | **Feature math golden vectors.** N∈{0,1,2,3,7,8,9,64,1000} synthetic sims; compare `top1_mean`, `zmean`, `margin38` (and `m28` if chosen) against numpy reference; chunk=1 vs default; all-zero row, duplicate-key row, dense negative cosines; NaN/Inf h. | rtol 1e-5; finite; N=0/1 ⇒ 0.0; N=2 margin=s1−s2; no NaN. |
| V2-G07 | **`gate_use` truth table.** Empty store × {threshold None, 0, .5, NaN}; non-empty × {None, ≥0, NaN}; NaN/Inf h; `T=0`. | Empty ⇒ (False,0.0) always; None on non-empty ⇒ (True, score); NaN ⇒ (False,0.0)+warning; no exception; `effective_alpha`, `generate_text`, `ask`, `verifier`, `span_prune` agree on 10 fixed prompts. |
| V2-G08 | **Provenance/stale loader.** Artifact with `store_sha256` from effective store; mutate store by (a) row permutation, (b) replacing one book at constant N, (c) re-saving unchanged store, (d) dense→sdr migration, (e) N change; load strict/lenient. | (a),(b),(e) mismatch; (c) match (content digest, not file sha); (d) mismatch or explicit post-migration recompute; strict raises, lenient warns + `gate_status="stale"` and does not use v2 threshold; `threshold: null`/missing raises; unknown feature raises; threshold 0 warns. |
| V2-G09 | **Manifest units.** Save a brain with a v2 gate artifact; inspect manifest + loader: no bare threshold floats read without `feature`; `gate_threshold` from v1 json with a v2 artifact ⇒ loader error. | No unit confusion; test passes. |
| V2-G10 | **Per-book floor.** ≥20 prompts/book (or Wilson CI), report per-book pass min/median/max at chosen budget + AUC all-40 vs first-4 side by side. | Per-book floor defined via Wilson lower bound ≥.10 (or ≥2/8 with stated CI); no book at 0 for the chosen budget (or explicitly documented + remediation). |
| V2-G11 | **Cross-device gate parity.** Save 20 fixed prompts' hidden states; compute all 3 features on CPU and GPU (SDR keys); compare; also test `max_elems` chunking. | |Δ| ≤ 1e-3 (target 1e-5); same gate_use for thresholds not within 1e-4 of a score. |
| V2-G12 | **Call-site scan.** AST/grep for `>= *gate_threshold` comparisons outside `gate_use`; run `span_prune_memory.sharp_generate` with `gate_threshold=None` and a margin38 feature. | Zero remaining direct comparisons; `sharp_generate` works with None and v2 units. |
| V2-G13 | **Feature selection report.** On pre-registered neg pool: paired bootstrap `m38−z`, `m28−m38`, `m38−s1`, with 95 % CI; feature fixed before holdout evaluation. | Recorded; if CI for m38 vs z includes 0, note it explicitly (my pool: +.054 [+.015,+.092]; R2 pool +.025, CI not computed). |

### Memory recall math
| ID | Test | Pass criterion |
|---|---|---|
| V2-R01 | **Exact horizon table.** 600-token store; query aligned prefixes T=2,100,200,248,255,256,257,512,600; mid-block offsets 1..24 at len 32/64/100/128/200/256; final block full vs prefix; doc >256 prefixes. Assert sims + exact + target + generation horizon `256−T+1` (non-final block). | Exact iff closed-form condition holds; horizons 157/9/2/1/0 reproduce; final-block full block is not exact; mid-block offsets are either exact with **correct** target or not exact (record which; any wrong-target exact = fail). |
| V2-R02 | **Exact collision semantics.** Assert exact=True requires all rows at max_sim to agree on target (full-row scan); conflicting-tie synthetic groups size 3, 17, 81; real duplicate groups (1× group target 4434; 10× 81-row group) queried by their key's hidden state. | Conflicting ties ⇒ `exact=False`, `ambiguous=True`, reason recorded; no arbitrary `argmax` selection; margin rule sees ties outside top-k. |
| V2-R03 | **`exact_thresh` semantics.** `thr ∈ {None, 0.0, -1.0, 0.97, 1.0, 2.0, NaN}` × {aligned, mid-block, single-key unrelated}; `sdr_k ∈ {32, 64, 128}` mapping to overlap. | `None`/2.0 disabled; 0.0/-1.0 raise (or documented constant, never "disable"); 1.0 documented as requires 1.0; overlap threshold formula recorded with sdr_k; self-sim == 1.0 for every requested k. |
| V2-R04 | **Last-block off-by-one.** 88-token final block: full prompt ⇒ no exact; prefix 87 ⇒ exact target = final token; ensure `read_tokens` drops final position only on last block. | Matches table; add to docs as an invariant. |
| V2-R05 | **Dual-channel thresholds.** Primary sdr_k=64 + exact sdr_k=128 (or store with k different from caller); load with defaults and mismatched `sdr_k`; assert self-sim 1.0 each channel, `<=1` all sims, warnings; exact channel dim mismatch warns (not silent None). | No silent exact death; status fields populated; gate calibrated on primary only; exact threshold+store digest recorded. |
| V2-R06 | **SDR drift guard.** 1× store, 64-token windows from stored book at random offsets: report max sim distribution (p90 .9375, max .9688) and how many are within one bit of exact (≥.96). Record in docs as the safety margin of `.97`. | Report exists; if a new LoRA/checkpoint changes any window score across .97, exact-threshold recalibration is mandatory. |
| V2-R07 | **Dense zmean precision.** N=160,864 dense near-uniform row with σ=1e-3/1e-4; compare float32 vs float64 z. | Implementation uses float64 or restricts to SDR; error < 1 %. |
| V2-R08 | **Store digest mutation test (gate-side).** See V2-G08. | Same hash function across gate artifact/manifest/verifier. |

---

## 4. Vetoes (any unresolved blocks merge)

- **V2-V1 (quantile math).** No v2 gate artifact/pipeline that implements the R1 §5.1 step-3 rule literally, or lacks an explicit tie-safe threshold + budget-0/1 + rounding rule, may merge. Must pass V2-G01/G02 on real score lists and all-equal grids.
- **V2-V2 (calibration validity).** No v2 threshold may be wired into `generate_text`/`ask`/chat unless: neg pool is pre-registered (full 400 k `val.txt` or a book-disjoint held-out set, not a 30 k slice), n_calib ≥ 300 and n_holdout ≥ 300, calibration is length-matched to the canonical gate window (T=64) or stratified with per-bin evidence, per-book sampling is ≥ 20 prompts/book with a CI-based floor, and holdout acceptance is CI-based (not `point ≤ budget+.03` at n=150). Until then budget_status = `provisional` and the legacy top-1 threshold stays active.
- **V2-V3 (provenance).** No v2 gate file without: feature + canonical window + scorer_version + key_mode/sdr_k + effective-store content digest + cortex/LoRA/tokenizer digests + achieved FPR/tie count + per-budget table + per-book report; no manifest bare `gate_threshold`; no file-sha-as-store_sha256 without documenting re-save invalidation.
- **V2-V4 (exact semantics).** No claim of "context-stable exact recall" from aligned-only tests; the horizon formula (256−T+1, 0 mid-block, final-block off-by-one), the mid-block SDR collision rate, and the duplicate-key tie rule must be recorded and tested (V2-R01..R04). Unified `exact_thresh` with `None` disable and validated 0<thr≤1 is required before any caller changes or new exact policy ships; span channel remains off by default until its own N4-style tie test passes.
- **V2-V5 (single path/units).** No merge while any caller compares `memory_gate_value(h) >= gate_threshold` directly (AST scan) or while a v2 threshold can be read without its feature; `gate_use` truth table (empty/None/NaN/0) must pass.
- **V2-V6 (eval gate selection).** Budget selection on current cloze is blocked while 0c is in flight; note that the current 96-task set does not exercise per-candidate truncation, so a synthetic long-prompt symmetry test is required in addition to the corrected split.

---

## 5. Interaction with the in-flight Phase 0 fixes (observed diff, not a build review)

1. **0c `verifier.prompt_gate`**: computes the gate on the prompt alone (`pids[-max_ctx:]`, `memory_gate_value` over last 64) and `candidate_scores` passes `shared_gate`. This matches "gate once per prompt" and removes the per-candidate gate confound. It leaves the **candidate-dependent prompt truncation** for scoring (`pid = pid[-(max_ctx-len(cid)):]`) — fix with a single truncation using max candidate length; add the synthetic long-prompt test (V2-11). It also does **not** by itself change current cloze numbers (no prompt > 53 tokens; `0/96` truncate), so 1×/10× cloze baselines cannot validate it.
2. **Per-step re-gating in `generate_text`** is unchanged: gate is re-evaluated on `h(cur[-256:])` at every token; with `prompt_gate` in eval this creates a production/eval semantic gap for prompts < 64 tokens (trajectory spread .083). Either freeze the gate per call from the prompt, or calibrate at 64 and state per-step window = last 64 of current context; don't mix.
3. **0a `max_items=None` / overflow raise / `prune_by_surprise` inherit cap** looks right for gate validity (no silent N change). Note `prune_by_surprise` still uses `s >= thr` (pruning tie inflation persists); if the gist is ever rebuilt, N changes (160,864 → 159,360) and the gate artifact must be recalibrated (digest/`episodes`). Active gist must stay frozen as DECISIONS says.
4. **0a `OwnBrain.save()` now writes `.exact.pt` + `.manifest.json` with `sha256` of file bytes** (`_channel_info`). Two hazards: (i) file sha of the primary changes on re-save of identical content (measured) so any gate-artifact `store_sha256` based on file bytes will go stale after chat/save; use a shared content-digest function; (ii) manifest/docs sidecar writes and `/own read` grow both channels and docs — a v2 gate artifact calibrated before the write is stale and must be rejected/recalibrated, not silently reused. Also `manifest` must not carry a bare `gate_threshold` (units).
5. **`live.load` sdr_k authority not yet in the diff** (still `want_k` overrides stored k on SDR): dual-channel exact loading passes `sdr_k=self.sdr_k`; exact channel can be silently disabled (`sim=0.5`) or false-exact (`sim=1.0` on subsets). Phase 3 fix + V2-R05 test; do not wire chat to dual x10 before.
6. **`span_prune_memory.sharp_generate`** still has a direct `memory_gate_value(h) >= brain.gate_threshold` comparison (and TypeError on `None`); route through `gate_use` in Phase 1.5.
7. **`chat.py`** still reads only the `threshold` float from v1 JSON; when the v2 artifact loader lands, gate selection must follow the chosen store's artifact (not the other store's), and `/own status` must print feature + units + staleness (existing B3/V3 requirements).
8. **Verifier `candidate_scores`** now does one extra prompt forward per task; cost is small (~96 extra short forwards; measured gate probe 470 forwards in 46 s on the 3050 with the 10× store; a 0c re-run stays well under 3 min). 

---

## 6. Limits / what would change my mind

- My gate AUCs use a different val prompt sample (full 400 k chars, seed 13, n=150) than the R2 probe (30 k chars, n=150); both show `m38 > z > s1`. Absolute AUC/TPR in either probe are sample-specific at n=150; the builder's calibration on the pre-registered pool is the authority, and I will re-check the artifact against V2-G03..G05 when BUILD.md lands.
- My window-length sweep uses 20 consecutive 64-token windows per source from book0/val, not the sentence-prefix pool; it demonstrates mechanism and direction (stored content rises with L, val flat), not a population estimate. The decisive evidence will be the builder's length-matched calibration table.
- The mid-block collision scan uses one book (pg1023, 600-token store) at offsets 1–24. It establishes existence and order of magnitude; a 40-book scan would refine the rate. Targets happened correct in all scanned offsets, so I cannot claim observed wrong verbatim outputs on this book — only the structural route (duplicate conflicting keys, cross-book collisions) and the false "exact = aligned" implication.
- I did not re-run the GPU boundary probe on the 10× raw store; my exact probe uses a 600-token in-memory store built by the current `read_tokens`, which reproduces the closed-form layout and matches Adversarial/Memory probes' numbers (9/20, 11/12 etc.).
- Probe outputs are saved in `_v2_probe_*_out.json`; scripts are in the run dir and can be re-run after the builder's Phase 0/1 changes to verify the fixes (they are read-only except for those JSON outputs).

---

## 7. Appendix — probes and key commands/outputs

All commands run from `C:\Users\User\OneDrive\Desktop\Experiment` with `python3.13`; no repo source modified.

```
python3.13 council/runs/2026-12-22_root_x10/_v2_probe_math.py      # 40 s CPU -> _v2_probe_math_out.json
python3.13 council/runs/2026-12-22_root_x10/_v2_probe_math2.py     # 5 s CPU  -> _v2_probe_math2_out.json
python3.13 council/runs/2026-12-22_root_x10/_v2_probe_gate_gpu.py  # 59.7 s GPU -> _v2_probe_gate_gpu_out.json
python3.13 council/runs/2026-12-22_root_x10/_v2_probe_dyn.py       # 17.1 s GPU -> _v2_probe_dyn_out.json
python3.13 council/runs/2026-12-22_root_x10/_v2_probe_exact.py     # 10.0 s GPU -> _v2_probe_exact_out.json
python3.13 council/runs/2026-12-22_root_x10/_v2_probe_exact2.py    # 5.0 s GPU  -> _v2_probe_exact2_out.json
python3.13 council/runs/2026-12-22_root_x10/_v2_probe_exact3.py    # 11.7 s GPU -> _v2_probe_exact3_out.json
```

Highlights (exact strings in the JSONs):
```
prompt token lengths: pos40 med=12 p75=19 frac_lt8=.237 frac_lt16=.669 frac_lt64=.994
                      neg300 med=12 frac_lt8=.287 frac_lt16=.697
cloze prompt tokens: n=96 min=6 med=15 max=53 max_candidate=7 n_sum_gt_256=0
AUC (my 400k val pool): s1 .625 [.570,.676]  z .715 [.665,.766]  m38 .768 [.723,.813]
  paired: m38-z +.0536 [.0151,.0924]; m28-m38 -.002 [-.0046,.0006]; m2-m38 -.0509 [-.0747,-.0283]
quantile (real z neg, n=150): round1 FPR .1067/.1533/.2533/.4067 vs strict .10/.1467/.2467/.40
window sweep (pos book0) m38: L=4 .07734 8 .07521 16 .09119 32 .1148 64 .16419
window sweep (val)        m38: .05521 .06143 .05387 .05307 .05231
gate trajectory (33-tok prompt, 70 steps): min .5774 max .6600 spread .0826 window 33->64
CPU-GPU parity: s1 0.0, z <=4.8e-7, m38 <=2e-8
dup keys x10 raw: 335 groups/1403 rows, max group 95 (68 targets), 191 conflicting, 7 groups >16
dup keys x10 comp: 184 groups/779 rows, max 81, 153 conflicting, 5 groups >16
exact horizons: T=100->157, 248->9, 255->2, 256->1, mid-block->0; final block full 88tok no key, prefix 87 exact
mid-block exact>=.97 (24 offsets): len32 1, len64 2, len100 6, len128 12, len200 19, len256 0 (all targets ok)
exact_thresh: 0.0/-1.0 -> exact True on unrelated query; 1.0 -> exact True on self-match; 2.0 disables
cross-doc false exact: 0/160 >= .97 (max .7656); 1x in-store offset windows len64 p90 .9375 max .9688
file sha: original a02c4906... vs resave 8e14b2ae... (content sha equal)
```
