# V3 Re-verification — Corrected 10× Eval Split, Tasks, Harness & Gate v2 (BUILD2)

**Role:** Adversarial Verifier V3 (Eval Honesty & Statistics)
**Round:** re-verification of `BUILD2.md` (Phase 0 Consensus FIX BUILD)
**Read:** `BUILD2.md`, `verify_v3_eval_honesty.md`, `discussion_v3_eval_honesty.md`,
`discussion_v1_storage.md`, `discussion_v2_gate_memory.md`, `discussion_v4_integration.md`.
**Source edits:** none. All probes read-only on repo artifacts; scratch outputs are in this
run dir (`_v3b_*`). GPU budget respected: every job I ran was ≤ 45 s; the full corrected
eval that BUILD2 deferred was run by me in four short jobs (see §3).

---

## 0. Verdict

BUILD2 is a **substantial, real improvement** over BUILD: the split config, task builder and
harness exist and work; the gate-v2 calibration design is faithful to the consensus (4×150
negatives, 300/300 split, 20/doc positives, tie-safe quantile, content digest, schema v2); the
50 unit tests pass; active benchmark artifacts are byte-identical; 1× QA/cloze baselines
reproduce exactly. **However, V3's eval-honesty vetoes are not lifted:**

1. **The corrected eval, when actually run, shows no memory benefit.** BUILD2 deferred full
   runs as "GPU budget". I ran them: 34.4 s (mem base+gated), 42.1 s (ungated+LOBO), 29.1 s
   (unseen), 25.3 s (1×_gated), 9.6 s (aligned). Primary arm `stream_clean` (280):
   base **77/280 = 27.5%**, gated **81/280 = 28.9%** (+1.4pp, McNemar p=.289, book-bootstrap
   95% CI [−0.36, +3.21]pp; gate fired 212/280, predictions changed on 13). This is far below
   the pre-registered +8pp bar; ungated 80/280, LOBO 74/280, 1×_gated 79/280. The gate-v2
   artifact fires on 212 mem tasks but moves the answer only 13 times (net +4 tasks). These
   numbers are not in BUILD2 and must be the ones reported.
2. **E05 aligned positive control is invalid, not merely failing.** Gold answers are often
   punctuation or subword fragments (`','`, `'.'`, `'ud'`, `'ce'`, `'ian'`), prompts are cut
   mid-word; base = 44/48 = **91.7%**. The cause is the `.strip()` round-trip filter, which
   keeps only tokens that encode without a leading space. It cannot test the exact/nearest
   readout.
3. **Gate v2 fails acceptance.** Holdout FPR .27 (81/300; Wilson 95% CI [.223,.323]) passes the
   peer-ratified *point* rule (≤.28 at n=300), but the `<8`-token bin is .4205 (37/88, CI
   [.323,.525]) and `8–16` is .2991 — both over `budget+.10 = .35` / `.30` (V2-D1, V3 E18).
   On the **9 untouched eval-val books** my independent probe gets **FPR 110/360 = .3056
   [.260,.355]**, per-book max .45; and on the actual unseen cloze prompts gate fire is
   35/180 = 19.4% overall but **per-book max .65** (pg78103, 13/20) vs the ≤.50 criterion.
   Artifact bug: `tpr_by_len_bin` contains 40 book ids, not length bins; `thresholds_by_len`
   is `{}`; no TPR-by-length data exists.
4. **Task validity defects:** 10 natural tasks have the answer word inside the prompt; 24
   prompts (19 stream_clean, 5 aligned) reuse a legacy contaminated sentence; 57 natural tasks
   (28 mem, 23 unseen, 3+3 lora/train) have a gold-uppercase/all-distractors-lowercase case
   cue; all 280 mem tasks have ≥1
   multi-token option and gold candidates average 0.39 BPE tokens shorter than distractors;
   all prompts are text-in-prefix but only **53/280** are token-exact in the stored stream.
5. **QA 10×, doc_id matching, uniform coverage mode and QA provenance are untouched**
   (`eval_qa_set.py`, `build_qa_set.py` mtimes 18:07). V3-V3 stays OPEN.

**COUNCIL BUILD2 weighted score (V3 eval-honesty slice): 3.40 / 5, six V3 vetoes open**
(§9) → **not merge-ready**. Details and evidence below.

---

## 1. What I verified, and whether BUILD2's claims are real

| BUILD2 claim | My independent check | Verdict |
|---|---|---|
| 50 unit tests pass | `python3.13 -m unittest discover -s tests -p "test_phase0*.py" -q` → `Ran 50 tests in 2.013s OK` | **TRUE** |
| Task counts `280/180/48/40/60`, per-book 20/20/8/20/10 | Independent parse of `eval_x10_tasks.jsonl` (608 lines) → exact; `meta.task_sha256` = file sha `3db0a702…`; split sha `a1e32e71…` = meta | **TRUE** (see §4 for per-book letter nuance: train_flag 10/book is 3/3/2/2; stream_clean/unseen/lora/aligned exactly balanced) |
| `in_prefix 280/280` | Text containment in decoded stored prefix: 280/280. Token-sequence match in stored tokens: **53/280**; target follows prompt 278/280 | **TRUE at text level, misleading as stated** |
| `legacy_overlap 0` | Exact normalized prompt overlap: 0/608. Near-overlap (same sentence / 8-gram / prefix containment): **24/608** (19 stream_clean, 5 aligned) | **TRUE exact-only; incomplete** |
| Prompt length stats min5/med15/max46 (mem), min5/med14/max44 (unseen) | Independent tokenization gives exact same quantiles; overall bins match (mem 33/121/108/18, unseen 23/76/68/13) | **TRUE** |
| Aligned smoke: base 44/48, gated 48/48, exact on/off identical | Reproduced **and** repeated with the v2 gate: base 44/48 = .9167, gated 48/48 (used 48, changed 4, +4/−0, p=.125). Exact-on vs off: predictions identical; scores differ by up to .771 on some candidates | **Numbers TRUE; builder's scratch smoke ran the default v1 `top1_mean` `.5607` gate, not v2** (`eval_aligned2_*.json` gate block: feature top1_mean, threshold .5607, schema v1) |
| Gate v2 artifact: thr .067508, holdout .27, TPR .7475, floor .50, neg-book max .36, AUC .8009 | Artifact fields match; builder's scratch `gate_full.json` is byte-equivalent numerically (differs only in `provenance.command`—scratch path), so the repo artifact is reproducible from `eval_x10_gate.py`. My independent sample: TPR 152/200 = .76 [.696,.814]; AUC .786; neg FPR on 9 eval books .3056 [.260,.355] | **Numbers REAL / reproducible**; generalization fails (§3) |
| Active artifacts byte-identical | `_v4_artifact_check.py`: `non-source artifacts changed vs baseline manifest: []`, no stray sidecars | **TRUE** |
| 1× QA regression: 30/30, 163/163, 163/163, 164/164, 10/16, hybrid 163/163 | Builder scratch `qa_all/hold/unseen/hybrid` match baseline files exactly (checked); my earlier lexical rerun 163/163. QA outputs still contain **no provenance block** | **Numbers TRUE; no provenance** |
| 1× cloze: base 31/96, gated 35/96, used 73, changed 10 | Builder scratch `run_1x_cloze_final.txt` matches; my earlier probe base 31/96, 1× gated 35/96, used 73; matches `memory_reencode_results.json` | **TRUE** |
| Full corrected eval not run (GPU budget) | I ran it in **34–44 s per job** (see §3); not a budget blocker | **Claim true, deferral unjustified** |

---

## 2. Independent full corrected evaluation (the numbers BUILD2 did not run)

Commands (all with the provisional v2 gate; outputs in this run dir):

```bash
python3.13 eval_x10.py --split stream_clean --modes base,gated \
  --gate cortex_v2/memory_gate_16k_x10_compressed_v2.json --out .../_v3b_mem_base_gated.json
python3.13 eval_x10.py --split stream_clean --modes ungated,lobo --gate ..._v2.json --out .../_v3b_mem_ungated_lobo.json
python3.13 eval_x10.py --split stream_clean --modes 1x_gated --gate ..._v2.json --out .../_v3b_mem_1x_full.json
python3.13 eval_x10.py --split unseen --modes base,gated,ungated --gate ..._v2.json --out .../_v3b_unseen_full.json
```

### 2.1 `stream_clean` memory arm (14 books × 20 = 280 tasks; primary)

| Mode | k/n | macro (=micro) | 95% Wilson | used | pred changed | flips vs base (McNemar p) |
|---|---:|---:|---|---:|---:|---|
| base | 77/280 | **.2750** | [.226,.330] | 0 | — | — |
| **gated (v2)** | 81/280 | **.2893** | [.239,.345] | 212/280 (75.7%) | 13 | +6/−2 (p=.289) |
| ungated (α=.2 always) | 80/280 | .2857 | [.236,.341] | 280 | 18 | +7/−4 (p=.549) |
| LOBO (own book rows removed) | 74/280 | .2643 | [.216,.319] | 63 | 4 | +0/−3 (p=.250) |
| 1×_gated (.5208 top1) | 79/280 | .2821 | [.233,.338] | 238 | 10 | +4/−2 (p=.688) |

Book-cluster bootstrap (4,000 resamples over the 14 books, seed 1234):

- gated − base = **+1.42pp, CI [−0.36, +3.21]pp** (not significant; MDE for n=280 paired ≈ 7.5pp)
- gated − LOBO = **+2.47pp, CI [+1.07, +4.29]pp** (own-book presence has a small positive effect, but **below the +5pp point target**)
- LOBO − base = −1.08pp, CI [−2.14, 0.0]pp (other-book memory slightly hurts; 74 vs 77)
- 10× gated − 1× gated = +0.71pp, CI [−0.71, +2.14]pp
- ungated − base = +1.08pp, CI [−1.43, +3.93]pp

Original four shared books (80 tasks): base 25/80 = .3125; gated 27/80 = .3375 (used 56);
ungated 28/80 = .35; LOBO 24/80 = .30; 1×_gated 28/80 = .35. **10× gated − 1× gated = −1.25pp**
(point guard ≥ −2pp just passes; small n).

Gate-on vs gate-off: 212 used tasks base .3066 → gated .3255 (+1.9pp); 68 unused tasks
base = gated .1765. So all the gated gain is 6 net flips among 212 fired tasks; 68 tasks
never see memory.

Gate fire by prompt-length bin (eval distribution): `<8` 16/33=.485, `8–16` 87/121=.719,
`16–32` 91/108=.843, `32–64` 18/18=1.0 — TPR is strongly length-dependent.

### 2.2 `unseen` arm (9 val books × 20 = 180 tasks)

| Mode | k/n | macro | 95% Wilson | used |
|---|---:|---:|---|---:|
| base | 69/180 | **.3833** | [.315,.456] | 0 |
| gated (v2) | 69/180 | .3833 | [.315,.456] | 35/180 = **19.4%** |
| ungated | 70/180 | .3889 | [.321,.462] | 180 (changed 1) |

Per-book gate fire: `pg78103` **.65 (13/20)**, `pg223` .40, `pg23` .20, `pg393` .20, `pg36` .10,
`pg1259` .05, `pg78118` .05, `pg78120` .10, `pg10007` .00. Overall ≤.30 passes; **per-book ≤.50
fails** for one eval book. Gate fire by length bin: `<8` .217, `8–16` .303, `16–32` .103,
`32–64` 0.0. Memory changes nothing on unseen (gated == base).

**Interpretation:** the corrected, leak-free eval says what the legacy set hinted: at 10× the
gist store + gate adds ~1.4pp on its own in-prefix tasks (not significant) and nothing on
unseen; gate-on is 76% of mem tasks but only 13/212 answers change. The "10× ≈ 1×" framing is
now replaced by "both ≈ base". The baselines are also arms-mismatched (unseen base 38.3% >
mem base 27.5%), so only within-arm paired comparisons are meaningful.

---

## 3. Gate v2 artifact verification

**Artifact (`cortex_v2/memory_gate_16k_x10_compressed_v2.json`) fields checked:**
schema gate_v2, feature margin38, threshold .06750800460577012 (float64), comparison >=,
window 64 / freeze_prompt_last_min64, budget .25, n_calib 300 / n_holdout 300, m 75,
achieved calib .25 / holdout .27, tie_count 1, tpr_at_budget .7475, per-book TPR .50–1.0,
neg-holdout per-book FPR .1867–.36, AUC .8009, store content digest `79a07284…`, 40 docs,
key_mode sdr, sdr_k 64, dim 512, vocab 16384, pools digests, budget_status **provisional**,
provenance present. Calibration split/code check: `eval_x10_gate.py` uses only the 4 calib
books for negatives; 9 eval books untouched; threshold from calib negatives only; nextafter
rule tie-safe. Positive/negative pools size and per-book counts are real (report `pos.n=800`,
`neg_calib.n=300`, `neg_holdout.n=300`, per-book counts).

**Independent spot-check (not the builder's pools):** my `_v3b_gate_probe.py` sampled 200
positives (5/doc, new seed) and 360 negatives from the **9 eval-val books** (40/book, new
seeds), same scoring path:

| Metric | Artifact (calib/holdout) | My independent sample |
|---|---:|---:|
| Pos TPR at .067508 | .7475 (800 pos) | **152/200 = .760** [.696,.814] |
| Holdout FPR | .27 (81/300) [.223,.323] | — |
| FPR on 9 eval-val books | not measured | **110/360 = .3056** [.260,.355] |
| Per-book FPR max | .36 (4 calib books) | **.45** (book 1259; 78103 .40, 10007 .35, 23 .325, 36/78120 .275, 223 .25, 393 .15, 78118 .275) |
| FPR `<8` / `8–16` / `16–32` bins | .4205 (37/88) / .2991 (35/117) / .1059 (9/85) | **.4731** (44/93) / .3214 (54/168) / .1222 (11/90) |
| TPR by length bin | **missing** (`tpr_by_len_bin` = 40 book ids; `thresholds_by_len` = {}) | .6275 (`<8`) / .7143 / .9375 / 1.0 |
| AUC | .8009 | .7858 (sample) |

**Assessment against the acceptance criteria:**

- **Overall holdout FPR point .27 ≤ .28: PASS** under the peer-ratified rule (V2 discussion:
  point ≤.28 at n=300, CI reported; second-holdout pooling once if .28<point≤.32). My earlier
  `discussion_v3` hard rule "one-sided 95% upper ≤.30" gives .323 and would fail; V2 showed at
  n=120–460 the Wilson bound is non-binding for point ≤.28 and I **withdraw the CI-upper rule
  as a hard criterion** (kept as a reported CI). The decisive failures are the next three.
- **Length bins (V2-D1, V3 E18): FAIL.** `<8` holdout FPR .4205 > budget+.10=.35; even
  `8–16` .2991 > .25. My independent 9-book sample reproduces this (`<8` .473, `8–16` .321).
  `thresholds_by_len` is empty and `tpr_by_len_bin` is mislabeled; no length-conditioned
  threshold or worst-bin raising was done. Positive TPR is also length-dependent (.63 at
  `<8` vs .94 at 16–32); artifact gives no TPR-by-length.
- **Independent transfer to the 9 untouched eval-val books: FAIL.** Point .3056 > .28
  target / .30 report cap; per-book max .45 (at the ≤.45 boundary). The 4-calib-book holdout
  .27 is optimistic versus the 9 eval books (.306). (Part is pool length mix: holdout has
  29.3% `<8` prompts vs 12.8% in the unseen eval prompts; reweighted by the eval prompt-length
  distribution the holdout bin rates give ~.22, so the overall eval prompt fire rate .194 is
  consistent — but the calibration pool's own `<8` bin and the independent prefix pool fail,
  and book-level variation is large.)
- **Per-book gate fire on unseen cloze: FAIL** (pg78103 .65 > .50).
- **Provisional, not wired: correct**; v1 `.5607` remains active in chat/default eval. But
  `eval_x10.py` **defaults to the invalid v1 `.5607` gate** (line 159) and accepts any v1 JSON
  without staleness/units validation; BUILD2's aligned smoke used exactly that default (v1
  top1), not the v2 artifact. Full corrected runs require explicit `--gate v2`.

**Gate veto V3-V2: OPEN.** Progress is real (math/tie/provenance/pool all good), operating
point not accepted.

---

## 4. Task/split audit: leakage, disjointness, coverage, answer quality

### 4.1 What passes

- **Split config** (`configs/x10_eval_splits.json`): store content digest matches; store
  composition 24 train / 16 stream / 0 val; `stream_clean` (14), `lora_trained` (2),
  `train_flag` (6), `train_books` (24) partition the 40 docs; `unseen_eval_books` (9) and
  `gate_cal_neg_books` (4) are disjoint from each other and from store docs and are subsets of
  `corpus_v2 val_ids`. I verified all of these against `corpus_v2/meta.json` and the store.
- **No leakage of unseen books into the store:** 180/180 unseen prompts come from their val
  source text; exact prompt substring in any store text: **1/180**; 12-token shingle overlap
  against all 40 stored prefixes: **0.00 max**. (The 1 substring is a generic collision, not a
  book leak.)
- **No duplicate prompts** across 608 tasks; no duplicate candidates; `answer_text` always
  equals `candidates[answer]`; answer never out of range.
- **Answer-letter balance:** per group exact (stream 70/70/70/70, unseen 45×4, aligned 12×4,
  lora 10×4, train 15×4); per book exact for 20-task books (5/5/5/5) and 8-task aligned
  (2/2/2/2); train_flag (10 tasks/book) is 3/3/2/2 for each book (group balanced; report-only).
- **Per-book yield:** exactly 20/20/8/20/10; builder raises if a book yields too few.
- **Baseline preservation:** active artifacts unchanged (checked); 1× QA/cloze baselines as
  in §1.

### 4.2 New task-validity issues (must fix before these tasks can support acceptance)

| # | Issue | Measured | Impact / fix |
|---|---|---|---|
| **T1** | **Answer word appears in the prompt** (multiple targets per sentence, no check target absent from prefix) | Exact-word: **10 natural tasks** (5 stream_clean, 3 unseen, 2 train; substring 11 natural). Examples: `stream_clean-1023-002` prompt `"There is much good in it; there are many"` answer **good**; `stream_clean-1257-010` answer `battles` already in prompt; `stream_clean-5122-013` answer `alone`. (Aligned 8 extra are punctuation-substring cases.) | Copy cue; task is not a valid cloze. Reject targets already in prefix (and prefer targets not in any option prompt); regenerate and bump task sha. |
| **T2** | **Near-duplicate of legacy contaminated prompts** | 24/608 (19 stream_clean = 6.8% of mem arm; 5 aligned) share ≥8-word shingle or prefix containment with `think_tasks_v1` prompts; 0 share the same answer word. `meta.legacy_overlap=0` is exact-string only | Old 96 items were the tuning set; sharing their sentences weakens independence. Exclude these 24 or report `legacy_near_overlap`; fix the meta metric. |
| **T3** | **Case cue** | 58 tasks total: stream 28 (10%), unseen 23 (12.8%), lora 3, train 3, aligned 1: gold is Capitalized while all distractors are lowercase | Surface cue + base prior penalty mid-sentence. Lowercase all candidates or match case style; also display options consistently. |
| **T4** | **Token-level in-prefix is much lower than text-level** | Text containment 280/280; exact token-sequence present in stored tokens **53/280 (18.9%)**; target follows prompt 278/280 | Not a leak, but "in_prefix 280/280" is a text-containment check (it even runs on the same decoded text it was extracted from) and must be relabelled; record token-exact fraction. Also explains why exact/nearest memory helps so little on natural prompts. |
| **T5** | **Multi-token candidates + length-normalized scoring** | All 280 mem, 175/180 unseen, 59/60 train, 40/40 lora tasks have ≥1 candidate >1 BPE token (max 6). Gold token count − distractor mean: mem **−0.39** (1.83 vs 2.22), train −0.51, lora −0.65; unseen −0.03 | `continuation_logprob` averages per-token logprob; unequal token counts bias candidates. Restrict natural cloze to single-token options (with correct leading-space encoding) or length-match options in tokens; report token-length stats. |
| **T6** | **Sentence clustering / non-independence** | 280 mem tasks come from ≈**225 source-sentence clusters** (195 singles, 18 pairs, 5 triples, 3 quads, 2×5, 2×6; max 6 tasks from one sentence via nested prefixes) | Exact McNemar assumes independent pairs; effective n ≈225 (MDE ≈8.3pp rather than 7.5). Use one target per sentence or a sentence-cluster bootstrap/permutation for p-values; report both. |
| **T7** | **Aligned positive control is invalid** | Golds are punctuation/subword fragments (`','`, `'.'`, `'ud'`, `'ce'`, `'ian'`, `'ers'`, …), 53/192 candidates non-alphabetic, prompts end mid-word (`"…Ml"`). Base **44/48 = 91.7%**; gated 48/48 both exact policies | `make_aligned` requires `tok.encode(tok.decode(ids).strip()) == ids`, which filters out space-prefixed word tokens and leaves only odd ones. Redesign: token-id-level prompts/candidates or leading-space candidate text; prefer block boundaries that end at word boundaries; distractors same POS/frequency band; base target .25–.40; record `exact_used` per task. E05 remains FAIL. |
| **T8** | **Exact path in eval ≠ deployment exact path** | `generate_text`/`ask` use **one-hot replacement** when `query_probs` reports exact (`p_mix = mp`); `verifier.continuation_logprob` always mixes `(1−α)p_base + α·mp` even when exact fired. Rows record `exact_policy` but not `exact_used` | Eval `exact_on` understates deployment exact behaviour. Align the scored path with deployment (or declare `gist_only` as primary and do not treat E05 as an exact test). |
| **T9** | Meta fields | `in_prefix` and `legacy_overlap` overstate coverage as noted; `tpr_by_len_bin` in the gate artifact is mislabeled; `thresholds_by_len` empty | Fix labels/fields; a schema test should reject a `tpr_by_len_bin` whose keys are book ids. |

Minor: `pg78103` (book "The trouble at Pinelands") has per-book unseen gate fire .65; gate
false-use varies strongly by book — a per-book guard is needed in calibration.

---

## 5. V3 veto status after BUILD2

| Veto | Status | Evidence / what remains |
|---|---|---|
| **V3-V1 eval claims** | **OPEN (partial)** | Split/tasks/harness exist; no legacy claims in BUILD2; README caveat present. But full corrected eval was not run by builder; E05 fails; my full run shows null (+1.4pp). No 10× improvement claim may be made; must report the null and fix T1–T8. |
| **V3-V2 gate** | **OPEN (partial)** | v2 artifact real and reproducible; schema/digest/tie/pool good. Fails `<8` bin (.4205), independent 9-eval-book FPR (.306), per-book unseen fire (.65), TPR-by-length missing/mislabeled; provisional not wired; default eval gate still v1 `.5607`. |
| **V3-V3 QA** | **OPEN** | `eval_qa_set.py`/`build_qa_set.py` unchanged; no 10× QA, no doc_id matching, no uniform coverage, no QA provenance. 1× numeric baselines verified unchanged (gross-regression guard only). |
| **V3-V4 statistics** | **OPEN (partial)** | Harness has macro/micro, micro Wilson, per-book k/n, exact McNemar, task-level `used`, aggregate changed/flips. Missing per-task `changed`, macro CI/book-cluster bootstrap, per-book CI, MDE/equivalence discipline, gate-fire-by-bin. Full-split runs now exist and show +1.4pp ns. |
| **V3-V5 provenance** | **OPEN (partial)** | `provenance.py` content digest, detector works (1× stale gate detected; v2 ok); eval/gate outputs carry store/gate/tasks/cortex provenance. Missing: `pools` in eval provenance, gate `budget_status`, code hashes (all new files untracked, git rev still `5b90a86 dirty=true`), legacy artifacts marked only in README; QA no provenance. |
| **V3-V6 eval path** | **OPEN (partial)** | `prompt_gate` + shared prompt truncation (`max(len(cid))`) + `prompt_ids` + task-level `used` + base/LOBO all implemented and verified (synthetic test present). Residual: exact path soft-mix vs deployment one-hot (T8); per-task `changed` absent; E05 aligned control invalid (T7); default gate v1. |
| **V3-V7 store composition** | **RESOLVED** | Config states 16 stream / 24 train / 0 val, LoRA/train flags, val-disjoint assertions; README caveat says legacy 96 in-store; audit confirms store 24/16/0 and unseen/calib not in store. Minor: eval result provenance doesn't print composition. |

---

## 6. M1–M9 status

| Item | Status | Evidence |
|---|---|---|
| **M1 split config** | **RESOLVED (minor note)** | `configs/x10_eval_splits.json` frozen, sha `a1e32e71…`, content digest, groups, calibration design, val ids, assertions; test_split_config_disjointness passes; audit confirms. Note: `eval_x10.py` loads the config but does not itself assert task-file↔split consistency. |
| **M2 build_eval_x10.py** | **PARTIAL** | Counts/sha/per-book/prompt-lengths/balance correct; text in-prefix 280/280; exact legacy 0. Fails validity: T1 answer-in-prompt (10 natural), T2 near-legacy (24), T3 case cue (58), T4 token-level prefix (53/280), T5 multi-token/length bias, T6 sentence clusters, T7 aligned invalid; meta labels overstated. |
| **M3 eval_x10 harness** | **PARTIAL** | Modes base/ungated/gated/lobo/1x_gated work; slices 7–12s, full arms 25–44s/job; per-book tables, micro/macro, micro Wilson, exact McNemar, task-level gate/used, provenance. Missing: per-task `changed`, macro CI/bootstrap, per-book CI, per-bin gate rates, MDE; no validation of split config / task meta on subset; default `--gate` is invalid v1 `.5607`; `load_gate` accepts v1 without staleness check; doesn't record gate `budget_status`; `--exact-policy on` not production-equivalent. |
| **M4 verifier/eval path** | **PARTIAL** | Shared prompt truncation via `max(len(cid))`, `prompt_ids`, task-level `used`, base/LOBO in `eval_on_cloze`/`eval_x10`, synthetic symmetry test, `exact_thresh` validation; 1× legacy numbers unchanged. Residual exact one-hot vs mixture (T8), no per-task changed in rows, `exact_used` not reported. |
| **M5 aligned control** | **OPEN / FAIL** | Base .9167; gold punctuation/subwords; exact on/off predictions identical; E05 not passed. Must redesign (T7). |
| **M6 gate calibration** | **PARTIAL** | Pre-registered design implemented and run: 4×150 negatives (300/300 by hash), 800 positives, 20/doc, tie-safe, fixed budget order, schema v2, content digest; artifact numbers reproducible. Fails acceptance: `<8` bin FPR .4205, independent 9-eval-book FPR .306, per-book unseen fire .65, TPR-by-len mislabeled/missing, no length-conditioned thresholds. |
| **M7 provenance** | **PARTIAL** | `provenance.py`, content-digest detection, schema v2, eval provenance block, stale detector verified; git rev dirty + untracked code, no code hashes/file list, eval `pools` None, gate `budget_status` not in eval provenance, legacy files not marked in-file, QA no provenance. |
| **M8 QA generalization** | **OPEN** | 1× numeric baseline verified unchanged; but no `eval_qa_set`/`build_qa_set` change, no doc_id matching, no uniform 40-doc coverage, no 10× QA, no provenance. |
| **M9 documentation** | **PARTIAL** | BUILD2 honest with 12 unresolved items; README legacy caveat added; docs check 14/15 (stale 1× gate). But BUILD2 says holdout passes V3 A "point criteria" while `<8` fails; omits TPR-by-len absence; does not report that its aligned smoke used the v1 top1 default gate; does not state full corrected runs were feasible in ~35 s/job; `x10_gate_results` not marked in-file. |

---

## 7. E-test status (V3 harness)

| ID | Status | Result |
|---|---|---|
| E01 | PASS | split config/sha; groups/val disjoint verified |
| E02 | PARTIAL | counts/book disjoint pass; `in_prefix` text-only (token 53/280); legacy exact 0 but near 24 |
| E03 | PARTIAL | task file counts/sha/balance pass; T1–T7 validity defects |
| E04 | PASS | unseen prompts not in store books; 1/180 generic substring; 12-gram 0 |
| E05 | **FAIL** | aligned base .9167; gold punctuation/subwords; invalid control |
| E06 | **FAIL** | gated−base +1.4pp (p=.29) vs +8pp; gated−LOBO +2.5pp point vs +5; +1.4pp CI includes 0 |
| E07 | PARTIAL/FAIL | overall unseen fire .194 ≤.30 pass; per-book max .65 >.50 fail; gated=base; gated vs ungated −.56pp |
| E08 | PARTIAL | LOBO implemented and ran; no dedicated LOBO unit test found; gate recompute works |
| E09 | **FAIL** | gate numbers real/reproducible; `<8` bin, independent 9-book FPR, per-book fire, TPR-by-len fail |
| E10 | PARTIAL | content digest/gate/tasks/cortex present; pools None; no code hashes; stale 1× detected, v2 ok |
| E11 | PARTIAL | 1× QA/recall numbers match; outputs still lack provenance |
| E12/E13 | **FAIL** | no 10× QA build/eval |
| E14 | PARTIAL | macro/micro/Wilson-micro/per-book/McNemar/used; no per-task changed, no macro CI/bootstrap, no MDE |
| E15 | PASS | full mem 34.4 s/42.1 s, unseen 29.1 s, 1× 25.3 s, aligned 9.6 s; gate 133.9 s; 50 tests 2.0 s |
| E16 | PARTIAL | `calibrate_gate_for` de-hardcoded, tests added; eval_x10 default v1 gate footgun; QA files unchanged |
| E17 | PARTIAL | threshold only 4 calib books (good); independent 9-eval-book FPR absent from artifact (my probe .306); disjointness asserted |
| E18 | **FAIL** | FPR bins present (`<8` fails); TPR bins missing/mislabeled; `thresholds_by_len` empty |
| E19 | PASS | content vs file digest helper/test; artifact uses content digest |
| E20 | PASS (unit) | content digest mutation + gate loader tests; write→stale not end-to-end |
| E21 | **FAIL/PARTIAL** | aligned exact on/off predictions identical; exact path soft-mix not production one-hot; no exact_used |
| E22 | PARTIAL | split/val disjoint enforced in script; explicit 8-gram store/val overlap check still absent (my audit: 0) |
| E23 | PASS | `test_verifier_prompt_prefix_symmetry` passes; code review confirms shared `max(len(cid))` |
| E24 | PARTIAL | no synthetic LOBO unit test; my slice/full run shows it works (14-task slice: base 3, lobo 2) |
| E25/E26 | **FAIL** | QA 10× coverage / doc_id / negatives not done (retrieval_qa full-text fallback only) |
| E27 | PASS numbers / PARTIAL provenance | 1× QA 163/163, 164/164, 30/30, hybrid 163/163, paraphrase 10/16; 1× cloze base 31, gated 35, used 73, changed 10; no provenance in QA JSON |
| E28 | NOT DONE | second holdout seed not run |
| E29 | PASS | exact per-book counts; builder raises if short |
| E30 | PARTIAL | provenance block exists; incomplete fields; docs partly updated |
| E31 | PARTIAL | eval timings measured; optimizer-release GPU peak not re-measured |
| E32 | PASS | active artifacts unchanged; my eval outputs in run dir; no writes to benchmarks |
| E33 | PARTIAL | text-in-prefix 280/280; token-exact 53/280; unseen 1 exact substring, 0 12-gram overlap |
| E34 | NOT DONE | shuffled-label control not run |

---

## 8. Ranked new findings

**F-V3B-01 (BLOCKER, positive control) — Aligned control invalid.** Golds punctuation/subword
fragments; prompts mid-word; base 44/48 = .9167. Caused by `.strip()` token round-trip filter
in `make_aligned`; exact on/off identical predictions. Redesign (token-id prompts/candidates or
leading-space word tokens; word-boundary blocks; plausible distractors). Without a valid
positive control the readout cannot be certified. Evidence: §4.2 T7, `_v3b_aligned_v2*.json`.

**F-V3B-02 (BLOCKER, gate acceptance) — Gate v2 fails its own operating point.** `<8` bin
holdout FPR .4205 (CI [.323,.525]) vs budget+.10=.35; `8–16` .299; independent 9-eval-book
FPR .3056 [.260,.355], per-book max .45; per-book unseen gate fire .65; `tpr_by_len_bin`
mislabeled/absent; no length-conditioned thresholds. Numbers in the artifact are real and
reproducible; the operating point is not acceptable. Evidence: §3, artifact/report,
`_v3b_gate_probe_out.json`.

**F-V3B-03 (BLOCKER for any memory claim) — Full corrected eval is null.** 280 mem: base
77/280 27.5% vs gated 81/280 28.9% (+1.4pp, p=.289, CI [−0.36,+3.21]pp); ungated 80/280;
LOBO 74/280 (gated−lobo +2.47pp CI [1.07,4.29]); 1× gated 79/280; gate fired 212, changed 13.
Unseen 180: 69/180 gated = base; gate fire 19.4% overall, per-book max .65. The primary
acceptance criterion (+8pp) is far from met; the evidence supports "no measurable memory
benefit" at 10× with margin38 gate. Runtime 25–44 s/job — the deferral was unnecessary.

**F-V3B-04 (HIGH, task validity) — Answer-in-prompt / near-legacy / case cue / token-length
bias / clustering.** T1 10 natural tasks with answer word in prompt (5 mem, 3 unseen, 2 train;
substring 11 natural); T2 24 near-legacy prompts (19 mem, 5 aligned; 0 but 19/280 = 6.8% of
mem arm shared sentence); T3 58 tasks with gold-capitalized/all-lowercase distractors; T4 text
in-prefix 280/280 vs token-exact 53/280; T5 all natural tasks have multi-token options and
gold tokens shorter than distractors in mem (−0.39); T6 ≈225 sentence clusters/280, max 6.
Fix in builder; task sha will change.

**F-V3B-05 (HIGH, stats/harness) — Incomplete metric contract.** Missing per-task `changed`
(only aggregate), macro CI/book-cluster bootstrap, per-book CI, MDE/equivalence rules,
gate-fire-by-length; `eval_x10` row `gate` rounded 4dp; `eval_x10` provenance lacks `pools`,
gate `budget_status`, code hashes; default `--gate` is legacy v1 `.5607` and `load_gate` accepts
v1 without staleness check; `--exact-policy on` not deployment-equivalent (T8); `eval_x10`
doesn't validate task file against split config on `--limit`. Though my own bootstrap/CI
analysis shows the null robustly, the harness should produce these itself.

**F-V3B-06 (MEDIUM, provenance) — Content digest/provenance good but not pinned.** Device/
store/gate/tasks/cortex digests present and detector works; but `git_rev=5b90a86 dirty=true`
with all new files untracked gives no reproducible code identity; no per-file code hashes;
legacy artifacts labeled only in README; 1× stale gate remains (frozen, 14/15 docs check);
QA outputs lack provenance.

**F-V3B-07 (MEDIUM, QA) — 10× QA not started.** `eval_qa_set.py`/`build_qa_set.py` untouched
(18:07), no doc_id matching, no uniform coverage mode, no 10× QA set/negatives from 9 eval
books, no provenance. 1× numeric baseline verified (gross-regression only).

**F-V3B-08 (LOW/MEDIUM, reporting) — BUILD2 overstates gate acceptance and understates
feasibility.** BUILD2 §3.3 says holdout point passes V3 A and only `<8` fails; it doesn't
mention my stricter CI rule (now withdrawn as a hard criterion; V2's point rule governs) or the
independent 9-book transfer/per-book fire; `tpr_by_len_bin` is claimed but wrong. It also says
full runs deferred by GPU budget; measured 25–44 s per job. BUILD2 §4 smoke used the v1 gate
without stating it. Docs check 14/15 remains.

---

## 9. COUNCIL BUILD2 scores (V3 eval-honesty slice)

Weights: equal 0.20 per COUNCIL rubric dimension (as used by V1 round 1). Scale 0–5.

| Dimension | Score | Rationale |
|---|---:|---|
| Correctness | **2.5** | Split/tasks/harness/gate-v2 machinery work and are reproducible; but E05 invalid, gate acceptance fails length/transfer/per-book, T1–T8 task-validity defects, stats contract incomplete, original gate default footgun. Full corrected eval (which I ran) is null vs +8pp criterion. |
| Edge-case coverage | **2.5** | 50 unit tests pass; broad storage/gate/tie/digest/verifier-symmetry coverage. But missed answer-in-prompt, near-legacy, case cue, token-length bias, sentence clustering, aligned design, length-bin TPR, per-book gate fire; no QA-10× tests. |
| Regression safety | **4.5** | Active benchmark artifacts byte-identical (independently checked); 1× QA 163/163, 164/164, 30/30, hybrid 163/163, paraphrase 10/16; 1× cloze base 31/96, gated 35/96, used 73; 50 tests pass; corrected tasks leave legacy files untouched. |
| Performance & footprint | **4.0** | Gate calibration 133.9 s; full corrected arms 25–44 s/job; aligned 9.6 s; tests 2.0 s; no OOM on 4 GB with 160k keys + cortex. (Optimizer-release GPU peak not re-measured.) |
| Maintainability | **3.5** | Clean modules (`gate_v2.py`, `provenance.py`, harness/split builder), documented unresolved list, honest provisional label. Deductions: mislabeled artifact fields, empty threshold table, dirty-git provenance for untracked code, default v1 gate, docs 14/15. |
| **Weighted** | **3.40** | Below the 4.0 pass threshold. |

Machine-readable:

```json
{"role":"V3_eval_honesty","target":"BUILD2",
 "scores":{"correctness":2.5,"edge_case_coverage":2.5,"regression_safety":4.5,
           "performance_footprint":4.0,"maintainability":3.5},
 "weights":{"correctness":0.2,"edge_case_coverage":0.2,"regression_safety":0.2,
            "performance_footprint":0.2,"maintainability":0.2},
 "weighted":3.40,
 "vetoes_open":["V3-V1","V3-V2","V3-V3","V3-V4","V3-V5","V3-V6"],
 "vetoes_resolved":["V3-V7"],
 "verdict":"not merge-ready; 6 V3 vetoes open/partial"}
```

**Vetoes block merge regardless of score.** V3-V7 resolved; V3-V1–V3-V6 remain open/partial.

---

## 10. Required next build (minimum before V3 sign-off) and numbers to report

1. **Fix tasks and rebuild (`build_eval_x10.py`)** — reject targets whose word appears in
   prefix (fixes 10 natural tasks); exclude or report legacy near-overlaps (24; 19 mem); align
   candidate case (58 cues); restrict natural cloze to single-token options or token-length
   match (all natural tasks currently mixed; mem gold −0.39 tokens); one target per sentence
   or add sentence-cluster bootstrap/permutation; fix `meta.in_prefix` (text vs token-exact
   53/280) and `legacy_overlap` (add near overlap); report new task sha and counts. Rerun
   E01–E04; expected still 280/180/48/40/60.
2. **Fix aligned control** (E05): token-level prompts/candidates or leading-space word tokens;
   word-boundary blocks; plausible same-band distractors; target base 0.25–0.40, gated ≥0.80,
   gate fire ≥0.95; record `exact_used`; make eval exact path match deployment one-hot
   override (or declare gist_only primary and stop calling it an exact test).
3. **Gate v2 acceptance** — either (a) length-conditioned `thresholds_by_len` with ≥100 calib
   negs per bin and nextafter rule per bin, or (b) raise the global threshold to the worst bin
   and report TPR cost; add `tpr_by_len_bin` computed correctly (keys = bins, not 40 books);
   include the 9-eval-book FPR check in the artifact/report (my sample .306, per-book max .45);
   per-book unseen fire ≤.50 (currently pg78103 .65); overall unseen fire ≤.30 (currently
   .194); `budget_status` remains provisional until these pass; do not wire.
4. **Harness metric contract** — per-task `changed`, macro CI + book-cluster bootstrap, per-book
   CI, MDE/equivalence statement, gate fire/used by length bin; provenance `pools` +
   `budget_status` + code hashes (commit or hash untracked files); make `--gate` require v2
   for corrected eval (or default to v2 with warning; refuse invalid v1); validate splits vs
   task file on every run; report per-mode elapsed; run full arms (cost is small).
5. **QA** — generalize `build_qa_set`/`eval_qa_set` (no `assert 4`, full-text loader, uniform
   `stored_prefix` or full coverage, `doc_id` matching, negatives only from 9 eval val books,
   split by book); build/run 10× QA; add provenance; keep 1× regression exact.
6. **Provenance/docs** — mark legacy artifacts in-file (or remove from evidence); regenerate or
   annotate stale 1× gate bytes (owner); docs 15/15; state that full corrected eval is null
   unless a new feature/readout changes it.

**Numbers I will require on the re-run (updated after BUILD2):** task counts/balance/per-book
yields + fixes for T1–T6; aligned base/gated/exact-on/off with exact_used; mem 280
base/gated/ungated/LOBO/1x_gated macro + Wilson + McNemar + book-bootstrap CI (currently
+1.4pp, p=.29, CI [−0.36,+3.21]); unseen 180 gated fire overall & per-book (currently .194
overall, .65 max), gated−base; gate holdout point + CI + `<8`/`8–16` bin FPR (currently .27 /
.4205 / .2991) + independent 9-book FPR (.306) + TPR by bin + AUC; QA 10× numbers; provenance
detector output; timings.

---

## 11. Corrections to my earlier reports

1. **`changed` vs accuracy flips (discussion_v3 §1.6):** I wrote "1× gated used=73, changed=6".
   Wrong label: 6 is the number of accuracy flips (+5/−1); `changed` (argmax ≠ base, any
   direction) is **10** (builder's 1× run: base changed 0, gated changed 10, ungated changed 11;
   10× legacy gated changed=3, which happens to equal its flips +3/−0). Use "changed" =
   prediction difference and "flips" = accuracy difference.
2. **Gate FPR acceptance — CI-upper rule withdrawn as hard criterion.** In discussion_v3 §1.7 I
   required a one-sided 95% upper ≤.30; V2's power analysis showed the Wilson bound is
   non-binding for `point ≤ .28` at n=300, and the peer-ratified rule is point ≤.28 at
   n_holdout=300 with CI reported (pool a second holdout once if .28<point≤.32). Under that
   rule the builder's holdout **.27 passes** (Wilson CI [.223,.323] reported). I therefore do
   not fail the gate on the CI upper alone. The gate still fails on the `<8` bin (.4205), the
   independent 9-eval-book FPR (.306), per-book unseen fire (.65) and missing TPR-by-length —
   those are the findings to act on.
3. **Answer-in-prompt count:** my earlier "43 tasks with answer in prompt" was substring-based
   and included aligned punctuation; exact-word natural prompts are **10** (5 mem, 3 unseen,
   2 train); substring natural 11; aligned punctuation cases 8 (not meaningful). The natural
   10 are the defect.
4. **`in_prefix 280/280`** measured by me in the audit plan was text-level; BUILD2 implements
   text-level only. Token-sequence match is **53/280**; record both.
5. **My gate probe sample (13 val books) vs production pool:** production calibration uses
   4 books (300/300); the 9 eval val books are report-only. My independent 9-book FPR (.306)
   is a report-only transfer estimate, not a threshold-selection result.
6. **Full corrected eval is feasible:** I ran mem base+gated in 34.4 s, ungated+LOBO 42.1 s,
   1× 25.3 s, unseen 29.1 s, aligned 9.6 s. The BUILD2 statement "GPU job budget and remaining
   runtime" is not a valid reason to omit it; it was omitted by choice.
7. **Nothing else in verify_v3/discussion_v3 is retracted:** 10× legacy contamination counts,
   base/gated/LOBO legacy table, gate .5607 failure, QA saturation/staleness, 24 train books,
   content-digest provenance, M1–M9 definitions, and all veto definitions stand; this file
   updates their status only.

---

## Appendix — artifacts created by this verification (all in this run dir)

| File | Purpose |
|---|---|
| `_v3b_audit_tasks.py` / `_v3b_audit_tasks_out.json` | independent task/split audit: sha, counts, balance, answer-in-prompt, legacy overlap, token/prefix geometry |
| `_v3b_gate_probe.py` / `_v3b_gate_probe_out.json` | independent gate probe: 200 pos + 360 neg from 9 eval-val books, per-book/bin rates, AUC, raw scores |
| `_v3b_slice_tasks.jsonl` | one-task-per-book stratified slice (37 tasks) |
| `_v3b_slice_mem.json`, `_v3b_slice_unseen.json`, `_v3b_slice_mem_1x.json` | quick slices (7–8 s) |
| `_v3b_mem_base_gated.json` | full stream_clean 280: base + gated (34.4 s) |
| `_v3b_mem_ungated_lobo.json` | full stream_clean 280: base + ungated + LOBO (42.1 s) |
| `_v3b_mem_1x_full.json` | full stream_clean 280: base + 1x_gated (25.3 s) |
| `_v3b_unseen_full.json` | full unseen 180: base + gated + ungated (29.1 s) |
| `_v3b_aligned_v2.json`, `_v3b_aligned_v2_on.json` | aligned 48 with v2 gate, exact off/on |
| `_v3b_analyze_results.py` | bootstrap/McNemar/per-book/cluster analyses of the above |

Key raw command outputs are quoted in §1–§3; all probe scripts are re-runnable read-only except
for their JSON outputs in this run dir. No repo source file was edited by V3.
