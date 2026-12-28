# BioBrain — design thesis & current state

**Thesis (the hybrid contract).**
> The **cortex** is a conventional, efficient modern transformer trained with standard deep learning.
> The **memory / consolidation layer** is biologically inspired **compression**: fast one-shot
> episodic writing, sparse distributed codes, surprise-gated encoding, sleep-like consolidation
> into a slow cortex, and confidence-gated retrieval.
> Goal: a **smaller** modern cortex plus compact memory/consolidation that is **comparable to a
> larger plain language model** on held-out knowledge and tasks — and keep proving it by ablation.

We do **not** try to make backprop/attention biologically plausible, and we do **not** call the
transformer "a simulated brain". Biological roots live where brains outperform naive transformers:
compressing experience into reusable memory without catastrophic forgetting.

**Folder map:** `PROJECT_INDEX.md` (layout, active entry points, common commands). Checkpoint/run index:
`runs/INDEX.md`. Rental bundles: `dist/`. Superseded checkpoints: `_archive/superseded_runs/`. Static portfolio
site: `docs/` (GitHub Pages-ready; publish from `main` → `/docs`).

**License.** Code in this repository is licensed under the **GNU Affero General Public License, version 3.0 or later**
(`AGPL-3.0-or-later`; see `LICENSE`). Documentation, research notes and blog prose under `docs/` are licensed under
**Creative Commons Attribution-ShareAlike 4.0 International** (`CC-BY-SA-4.0`; see `LICENSE-CONTENT`). Project
Gutenberg source texts and derived tokenized data keep their public-domain/Project Gutenberg provenance
(`THIRD_PARTY.md`). Model checkpoints are not committed; if redistributed, release them under `AGPL-3.0-or-later` unless
a file states otherwise. Contributions are accepted under the same terms with a DCO sign-off (`CONTRIBUTING.md`);
community expectations are in `CODE_OF_CONDUCT.md` and security reports follow `SECURITY.md`.
Copyright (C) 2026 afraidcastle and contributors. No warranty.

**Latest additions (2026-12-28):**
- **E12 multi-fact binding/capacity repair for the selective memory-token interface at 2L/8k — fast gate PASSED (`FAST_GATE_PASSED_RUN_FULL_ON_RENTAL`); `FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE`; full 140M-token arms NOT run by the worker — operator card follows for a LOCAL CHUNKED Windows RTX 3050 run (150 s slices + 25 s cooling, resumable, $0; no rental), validated bundle also shipped (card `t_6924547d`; parents E11 `t_16d3eebf` commit `97fe537`/`53299bc` `MEMTOKEN_MULTIFACT_FAILED` + E10c/E10b/E10/E8/E8b read-only, hash-pinned; isolated add-on; no rent/push/subagents/6L port)**: pre-registered repair of the E11 multi-fact/distractor collision failure (single pooled writer superposes facts). 4 new arms at seed **20261227** (≤4): **`e12-slot-mem` (PRIMARY)** fact-slot-resolved writer — single-fact inputs keep the exact E11 pooled K=8 write, multi-fact inputs (K≥2 fact sentences with explicit boundaries from the task construction, independently BPE-encoded per fact) write fact j into dedicated memory slot j (token j of the frozen `MemoryTokenBank(384,K=8,rank=64,max_pos=64)` write of fact sentence j; absent slots zero; no extra parameters; same `e10c.MemPosTwoLLM` + `mem_pos` [8,384] + conditional query-gated routing; 7,017,728 params); **`e12-slot-mem-shuffled`** content control (same slot writer/params/compute, memory from another example; 7,017,728); **`e12-cond-mem-k16`** widened E11 pooled writer K=16 (`MemoryTokenBank(384,n_tokens=16,rank=64,max_pos=64)` + `mem_pos` [16,384], 7,223,552 params, no segmentation → raw capacity vs binding/segmentation); **`e12-plain`** matched plain control under the E12 mix (6,786,816). NEW pre-registered 5-slot training mix (34,179 steps × 4,096 = 139,997,184 tokens/arm full): slot 0 single possessive, slot 1 natural sentence, **slot 2 = 5-way cycle multi K=2/4/8 + same-entity + same-object distractors (TRAIN stream/entities only, explicit fact boundaries)**, slot 3 4 training-only varied templates, slot 4 writer gap 64/192/448; objective `CE_ntp + 0.01·mean_{5 slots} CE_fact`; **evaluation suites = frozen E11 suites read-only** (anchor 600 + axis1 320 + axis2 K=1/2/4/8×200 + axis3_gap 0/64/192/448/704×120 + axis3_distract entity/object×200 + axis4 200; shas pinned, never rebuilt) with E12's segment contract (1,000 multi-fact tasks → 3,600 fact segments, max 11 tokens, verified == notes_text). Plan frozen (`e12_plan_train.npz` sha `fe710200…`, 170,895 streams); leakage **0/170,895** held-out-shingle hits, 0 tail/gap/writer-span/cand-in-filler/multi/segment violations, 0 train.bin shingles in suites; sanity **59/59** `all_ok` (init digests Windows-pinned: slot arms `5f32883d…`, K=16 `ac6eed0b…`, plain backbone `3fbb43b8…`, E12@20261226 == E11 `5a28d198…`, E11 module@20261227 == E12 primary); audit `all_ok`; **31 CPU tests** pass. **Fast (300×4,096 = 1,228,800 tokens/arm, local RTX 3050, 17–30 s/arm, VRAM 387–393 MiB)**: all 4 arms complete (`ce_ntp` 9.0529 → 5.8210/5.8206/5.8207/5.8224; `ce_fact` ≈ ln 4, no early-fact learning expected). **Fast gate PASSED**: mechanism engaged (primary tail `mem_norm` 0.196, `mem_task_diff` 0.096, fact-query attention on memory L0 0.511 / L1 0.409; shuffled 0.225/0.114/0.554/0.441; K=16 0.221/0.026/0.679/0.599); plain-path `lm_block` BPB slot-mem **2.28054** (+0.00253 CI [0.001142, 0.003942] vs E10 fast plain 2.27801; +0.00319 vs param-plain 2.27735), shuffled 2.28025, K=16 2.27973, plain 2.27959 → all 6 NI at +0.02, harm False; no cloze_open/cloze_mc/recall_near harm; retention healthy all 4; `@memoff` parity exact 0.0; `recall_far` 9/232 all arms vs plain 0.0345 (not cleared, no harm); forced-memory stress +0.02663 BPB CI [0.025784, 0.027423] → forced_harm True (safe only when query-gated); suites at chance at 300 steps (anchor 35.0 %, axis1 25.62 %, axis2 K=1 28.5/K=2 20.5/K=4 22.5/K=8 25.5 %, collision K=4 0.775 / K=8 0.745, gap 22.5–27.5 %, distract entity 23.5/object 29.5 %, axis4 24.5 %; K=16 also at chance; mechanical non-evidential label `MULTIFACT_ANCHOR_FAILED`). Validated bundle `dist/e12_rental_bundle.tgz` sha256 `1e991e9716328385cf18310002261d9e1d3318d8fb26257b36f58f37407e2755` (12.30 MB) unpacked + frozen assets from `dist/plastic_8k_2l.tgz`: sanity 59/59, audit `all_ok`, 31 tests OK, `snapshot-full`, smoke 0.066–0.099 s/step, VRAM 389–396 MiB, est. full 0.56–0.97 h/arm laptop 3050 (~4–5 h for 4 arms + evals) → operator runs **local chunked on Windows RTX 3050** (`bash local_plastic_8k_2l_e12_run.sh --budget full --device cuda`; 150 s slices + 25 s cooling, resumable, `$0`, Windows init-digest pins; no rental). **Full-budget pre-registered readings (cascade)**: `MULTIFACT_MEMTOKEN_GENERALIZES_CANDIDATE` iff audit ok + anchor cleared (F-A..F-D, ≥ 90 %) + single-fact retention (axis1, axis3_gap, axis4) + capacity (axis2 K=1/2/4/8 ≥ 0.90/0.80/0.60/0.40) + binding (K=8 collision ≤ 0.20, distract ≥ 0.70 each + collision ≤ 0.15) + all 4 controls cleared per suite (Holm m=4) + language health clean; else `MULTIFACT_LANGUAGE_HARM` / `_ANCHOR_FAILED` / `_SINGLEFACT_REGRESSION` / `_BINDING_FAILED` / `_K16_ONLY` / `_SLOT_MEM_FAILED` / `_CONTROLS_UNCLEARED` (+ `_AUDIT_NOT_OK`); single-seed PILOT, replication before any 16k/6L decision, no rescue/arm/template tweaks, no 6L port; local commit only E12 files, unpushed.
- **E11 generalization stress test of the replicated selective memory-token interface at 2L/8k — FULL 140M-token/arm results (3 arms, local RTX 3050 chunked, $0; card `t_c9109167` operator, implementation card `t_16d3eebf` commit `97fe537`): honest negative `MEMTOKEN_MULTIFACT_FAILED`** (pre-registered cascade applied mechanically; audit `all_ok=True`; reading scope `FULL_BUDGET_PRE_REGISTERED_READING`; seed 20261226; `failed_axes` multifact, distractor, axis2, axis3_distract, axis2_collision, distract_collision; hard failures multifact + distractor; failed generalization axes: axis2 and axis3_distract). **Anchor (frozen E10b early-fact 600)**: primary `e11-cond-mem[memory]` top-1 **99.83 %** (599/600), F-A..F-E all cleared (vs shuffled arm 0.3767, e10-param-plain 0.3583, e10-plain 0.3533, e10-plain[note] 0.4750, own memoff 0.2967; Holm m=5, all p≈0; +52.33 … +70.17 pp) → anchor cleared. **Generalization axes (primary `e11-cond-mem[memory]`)**: **axis1 held-out query templates 100.00 % (320/320)** (all 8 novel templates H0–H7 = 1.0000; all 4 controls cleared; collision 0.0) → PASSED; **axis2 multi-fact K=1 100.00 %** (200/200, passed) but **K=2 47.00 %** (threshold 0.80; collision rate 0.465, 87.7 % of errors are collision), **K=4 25.00 %** (thr 0.60; collision 0.75, 100 % of errors), **K=8 22.00 %** (thr 0.40; collision 0.78, 100 % of errors; K=4/K=8 controls NOT cleared vs shuffled arm / plain truncated / own memoff / plain note; K=2 controls cleared) → axis2 FAILED (thresholds K=2/4/8 + K=8 collision bar); **axis3_gap (writer gap inside the 768-token span) g=0 100.00 %, 64 99.17 %, 192 96.67 %, 448 86.67 %, 704 72.50 %** — every threshold met and all 4 controls cleared, collision 0.0 → PASSED; **axis3_distract same-entity 44.00 % / same-object 42.50 %** (thr 0.70 each; collision 0.535 / 0.52; not cleared vs `e11-plain[note]`; the other three controls cleared) → FAILED; **axis4 natural prose query 100.00 % (200/200)** (all 4 controls cleared; collision 0.0) → PASSED. **Language health (frozen 8k ruler v1, standard plain path)**: `lm_block` BPB cond-mem **1.56448** (−0.00330 vs read-only e10-plain 1.56778; +0.00017 vs e10-param-plain 1.56431), shuffled 1.56640 (−0.00138), plain 1.56908 (+0.00130) → L-A/L-B and in-bundle rows all NI at +0.02, harm False, harm arms []; no `cloze_open`/`cloze_mc`/`recall_near` harm for any arm (cloze_open 0.0172 / 0.0230 / 0.0172 vs plain 0.0172; cloze_mc 0.6724 / 0.6494 / 0.6322 vs 0.6724; recall_near 0.1609 / 0.1494 / 0.1264 vs 0.1724); retention guard healthy for all 3 arms; `@memoff` parity exact 0.0 (identical row); `recall_far` cond-mem 21/232 = 0.0905 vs e10-plain 18/232 = 0.0776 (R-A not cleared, no harm); forced-memory stress (descriptive) `e11-cond-mem@forced_mem` `lm_block` BPB 1.87776 vs standard 1.56448 (+0.31328, CI [0.30029, 0.325802]) → forced_harm True (safe only when query-gated, as E10b/E10c). **Mechanism**: primary anchor attn mass on memory L0 0.729 / L1 0.544, `mem_norm` 1.104, `mem_pair_cos` 0.417 (ruler chunks ~chance). Val BPB cond-mem 1.51769 (top1 0.30092), shuffled 1.51918 (0.30109), plain 1.52215 (0.30127). **Run**: 3 arms × 34,179 steps × 4,096 = 139,997,184 tokens/arm (seed 20261226, data seed 20261224; train_seconds 2196 / 2195 / 2855 s; 150 s GPU slices + 25 s cooling, resumable; resumed from e11-plain checkpoint 22500 after the user pause; peak VRAM 1,102 MiB), RTX 3050 Laptop 4 GB, **cost $0** local, 0 rental instances ever started; wall ≈ 2 h 50 min span incl. ~40 min user pause (21:20→00:11 local). Platform note: the init-digest pins are Windows-torch specific (E10c lesson), so the user approved the local chunked run preserving the pre-registration verbatim (no re-pin, no arm/template/threshold/seed change, no 6L port). `runs/plastic_8k_2l_e11/full_snapshot/snapshot_manifest.json` written before training (module sha `bfdccef6…`, protocol sha `e5b169d5…`, parents_ok/frozen_ok true); sanity 44/44 `all_ok`, audit `all_ok=True`; artifacts archived under `_archive/local_e11_20261227/` (untracked); single-seed PILOT — anchor + axis1 + axis3_gap + axis4 are clean positives while the pre-registered union fails on multi-fact capacity (K≥2) and distractor interference; no rescue/arm/template tweaks, no 6L/8k port; local commit only E11 full-result files + README/readme_copy/PROJECT_INDEX sync, unpushed

- **E11 generalization stress test of the replicated selective memory-token interface at 2L/8k — fast gate PASSED (`FAST_GATE_PASSED_RUN_FULL_ON_RENTAL`); `FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE`; full 140M-token arms NOT run locally, validated rental bundle ready (card `t_16d3eebf`; parents E10c `t_1609c630` commit `04fd6cc` / E10b `t_93285871` commit `4d55f31` + E10/E8/E8b parents and frozen assets read-only/hash-pinned; isolated add-on; local fast only; no rent/push/subagents/6L port)**: pre-registered **generalization stress test** of the replicated E10b/E10c interface (same code imported read-only: `e10c.MemPosTwoLLM` + frozen `MemoryTokenBank(384,K=8,rank=64,max_pos=64)` + dedicated `mem_pos` [8,384] + conditional on-demand routing; init digest at seed 20261225 == E10c `8a46c643…` bitwise) under a NEW pre-registered 5-slot training mix at seed **20261226** (formal objective `CE_ntp + 0.01·mean_{5 slots} CE_fact`; slots: single possessive, natural sentence, multi-fact K=2/4, 4 training-only varied templates, writer gap 64/192/448 inside the 768-token span) and a NEW frozen held-out taskbed (built from `val.bin` only, TEST entities only, suite text 16-shingle disjoint from train.bin, 0/170,895 train streams with a held-out shingle): frozen **E10b anchor** 600 + **axis1** held-out query templates 320 (8 novel paraphrases/word orders never trained on) + **axis2** multi-fact K=1/2/4/8 × 200 (collision metric) + **axis3_gap** g=0/64/192/448/704 × 120 + **axis3_distract** same-entity/same-object × 200 + **axis4** natural prose query 200 (real val-book sentence with the entity + frozen NAT_QUERY cue); 3 arms (`e11-cond-mem` PRIMARY / `e11-cond-mem-shuffled` / `e11-plain` matched plain), 34,179×4,096 = 139,997,184 tokens/arm full. **Fast (300×4,096, local RTX 3050, 16.8–21.7 s/arm, VRAM 387–390 MiB)**: `lm_block` BPB cond-mem **2.28030** / shuffled 2.28032 / plain 2.28071 vs read-only E10 fast plain 2.27801 / param-plain 2.27735 → L-A +0.00229 (CI [0.000905, 0.003759]), L-B +0.00295 (CI [0.001880, 0.004057]), L-C +0.00231, L-D +0.00271 → all NI at +0.02, harm False; no cloze_open/cloze_mc/recall_near harm (cloze_mc 0.3333 vs 0.3161, recall_near 0.0345 = plain); `recall_far` 7/232 all arms; `@memoff` parity exact 0.0; retention healthy all; forced-memory stress (descriptive) `lm_block` 2.31076 (+0.03047 BPB, CI [0.028693, 0.032147]) → forced_harm True (safe only when query-gated, same as E10b/E10c); mechanism engaged (tail `mem_norm` 0.275, `mem_task_diff` 0.033, fact-query attn L0 0.537 / L1 0.404); suites at 300 steps all at chance (anchor 35.17 %, axis1 22.81 %, multi 21.5–22.5 %, gap 19.2–27.5 %, distract 23–25 %, axis4 26.0 %; collision rate K=4/8 = 0.775 ≈ candidate chance; no early-fact learning at 300 steps; mechanical non-evidential label `MEMTOKEN_ANCHOR_FAILED`); fast gate (i–iv + λ_fact) **PASSED**; 28 CPU tests; sanity 44/44; audit `all_ok` (frozen 7/7, parents incl. E10c, anchor suites intact, plan/suite shas, leakage clean, interface checks: init pins, position-fix invariants, routing CE_ntp == E10 plain bitwise 0.0, NTP-only ⇒ bank/mem_pos grads 0, fact-only ⇒ detached tok_emb rows 0, shuffled == rotated-batch, eval-mode consistency, reading-rule units). Rental bundle `dist/e11_rental_bundle.tgz` (sha256 `b6d734b159b00a3b9c732158d459f2fd1567da6237e589f3042ca34e4db9e7c8`, 8.23 MB) validated in an unpacked copy + frozen assets from `dist/plastic_8k_2l.tgz`: sanity all_ok 44/44, audit all_ok, 28 tests OK, `snapshot-full`, smoke 0.064–0.070 s/step, VRAM 386–393 MiB, est. full 0.61–0.67 h/arm laptop 3050 → 8 GB GPU ample; operator `bash rental_e11_run.sh --device cuda`. **Full-budget pre-registered readings (cascade)**: `SELECTIVE_MEMTOKEN_GENERALIZES_CANDIDATE` only if audit ok AND anchor cleared (F-A..F-D, ≥ 90 %) AND every axis threshold met (axis1 ≥ 0.60; multi K=1/2/4/8 ≥ 0.90/0.80/0.60/0.40 with K=8 collision ≤ 0.20; gap 0/64/192/448/704 ≥ 0.90/0.80/0.80/0.80/0.60; distract ≥ 0.70 each with collision ≤ 0.15; axis4 ≥ 0.60) AND every control cleared (vs shuffled arm / plain truncated / own memoff / plain note; Holm m=4 per suite) AND language health fully clean → else honest failure label `MEMTOKEN_LANGUAGE_HARM` / `_ANCHOR_FAILED` / `_TEMPLATE_ONLY` / `_MULTIFACT_FAILED` / `_GAP_FAILED` / `_DISTRACTOR_FAILED` / `_NATQUERY_FAILED` / `_GENERALIZATION_UNCLEARED` (+ `_AUDIT_NOT_OK`); single-seed PILOT, replication required before any 16k/6L port; no rescue/arm/template tweaks; full arms NOT run locally (operator card follows); no 6L port; local commit only E11 files, unpushed
- **E10c independent-seed replication (seed 20261225) of the E10b SELECTIVE_MEMTOKEN_LANGUAGE_CANDIDATE pilot on 2L/8k language — FULL 140M-token/arm results (4 arms, local RTX 3050 chunked, $0; card `t_547af8f2` operator, implementation card `t_1609c630` commit `53232cf`): reading `SELECTIVE_MEMTOKEN_LANGUAGE_CANDIDATE_REPLICATED`** (pre-registered replication rule applied mechanically; audit `all_ok=True`; budget verdict `INDEPENDENT_SEED_REPLICATION_PRE_REGISTERED`, replicated `True`). **Primary `e10b-cond-mem` early-fact test top-1 0.9950 (597/600)** (synthetic 399/400 = 0.9975, natural 198/200 = 0.9900; val 296/300 = 0.9867) vs shuffled conditional 0.3283, read-only e10-param-plain 0.3583, e10-plain 0.3533, e10-plain[note] 0.4750, own memoff 0.2867 → **F-A..F-E all cleared** (Holm m=5, all p≈0: +66.67 pp CI [62.875, 70.458] / +63.67 pp CI [60.127, 67.301] / +64.17 pp CI [60.504, 67.792] / +52.00 pp CI [47.931, 56.074] / +70.83 pp CI [67.128, 74.446]); always-on controls also learn the task (dropout 0.9867, posfix 0.9867, shuffled conditional 0.3283 = chance). **Language health** (frozen 8k ruler v1, 696 tasks; cond arms evaluated on their standard PLAIN path): `lm_block` BPB cond-mem **1.56651** vs read-only e10-plain 1.56778 (**−0.00127**) and e10-param-plain 1.56431 (**+0.00220**) → L-A/L-B NI at +0.02 cleared, harm False; dropout 1.58370 (+0.01592, NI cleared, harm False), posfix 1.57603 (+0.00825, NI cleared, harm False), shuffled 1.57132 (+0.00354); paired in-bundle cond-mem vs dropout −0.01719 CI [−0.022556, −0.012239], vs posfix −0.00952 CI [−0.01292, −0.00615], vs shuffled −0.00482 CI [−0.006688, −0.00311]; **no `cloze_open`/`cloze_mc`/`recall_near` harm for cond-mem** (cloze_open 0.0115 vs 0.0172, cloze_mc 0.6897 vs 0.6724, recall_near 0.1724 = plain 0.1724); retention guard healthy for cond-mem/shuffled/dropout, unhealthy for posfix (`cloze_mc` 0.4770 vs 0.6724, −19.54 pp, Holm p 0.0013; dropout cloze_mc 0.6149, −5.75 pp, harm False); `recall_far` 17/232 = 0.0733 vs plain 18/232 = 0.0776 (−0.43 pp, CI [−2.586, 1.724], Fisher p 1.0; R-A not cleared, no harm); `@memoff` cond-mem identical to standard (diff 0.0), dropout 1.83336, posfix 1.93417. **Mechanism**: primary memory_test attn mass L0 0.744 / L1 0.536 (mean 0.640), `mem_norm` 0.450, `mem_pair_cos` 0.486. **Forced-memory stress (honest report)**: `e10b-cond-mem@forced_mem` `lm_block` BPB **1.82927** vs standard 1.56651 (+0.26277, CI [0.252247, 0.272321], attn mass 0.0222, cloze/recall_near unchanged, recall_far 19/232) → forced_harm **True**: the interface is safe only when query-gated, not always-on. Val BPB cond-mem 1.52024 (val_top1 0.30085), shuffled 1.52501, dropout 1.80359, posfix 1.903. **Descriptive side-by-side vs read-only E10b (seed 20261224, NOT a verdict input)**: primary test top-1 0.9950 (597/600) vs 0.9983 (599/600), diff −0.33 pp, cluster CI [−1.036, 0.332], Fisher p 0.624; cond-mem `lm_block` 1.56651 vs 1.56588 (+0.00063); val BPB 1.52024 vs 1.52025; forced_mem +0.26277 vs +0.272185; the always-on controls differed more across seeds (dropout `lm_block` 1.58370 vs 1.56617, posfix 1.57603 vs 1.56462; `cloze_mc` dropout 0.6437→0.6149, posfix 0.4885→0.4770). **Run**: 4 arms × 34,179 steps × 4,096 = 139,997,184 tokens/arm (seed 20261225, data seed 20261224; train_seconds 1965 / 2032 / 2632 / 2588 s; 150 s GPU slices + 25 s cooling; 250-step checkpoints + chunk-end checkpoint so resume continues from any step), wall ≈ 3 h 29 min (15:41→19:10 local), RTX 3050 Laptop 4 GB (peak VRAM 1,104 MB), **cost $0** local (the earlier destroyed Linux-rental attempt cost $0.110; 0 instances left). **Platform note**: the pre-registered init-digest pins `3cda1169…` (E10b/20261224) and `8a46c643…` (E10c/20261225) are Windows-torch-specific; the Linux rental host (same code, torch 2.14.1+cu130) reproduced every internal equality but at 1–4 float32 ULP (max abs diff 1.12e-8 → digests `73a376ea…` / `447241cc…`), so the pre-registered run script refused to train there; the user approved running the full 4 arms locally (Option A) preserving the pre-registration verbatim (no re-pin, no edits to arms/endpoints/floor/margin/seed, no 6L port). `runs/plastic_8k_2l_e10c/full_snapshot/snapshot_manifest.json` written before training (module sha `0a7b8bb7…`, protocol sha `ba6fb94b…`, parents_ok/frozen_ok true); sanity + audit `all_ok=True`; artifacts archived under `_archive/local_e10c_20261227/` (untracked: `e10c_results.tgz`, runs copy, results); local commit only E10c full-result files + README/readme_copy/PROJECT_INDEX sync, unpushed
- **E10 attention-read memory-token bank on 2L/8k language — fast gate PASSED (`FAST_GATE_PASSED_RUN_FULL_ON_RENTAL`); `FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE`; full 140M-token arms NOT run locally, validated rental bundle ready (card `t_5651a6d6`; parents E8 `t_9baf70e6`, E8b `t_25452719`, 2L `t_247094ac`; E8/E8b/E3c parents + frozen assets untouched; no 6L port)**: tests a better memory interface after E8b's `INTEGRATION_HARM_NO_CHEAP_FIX` (the +0.053 BPB harm was 100 % inference-time additive readout): the true K=8 memory-token bank (`memory_tokens.MemoryTokenBank(384, K=8, rank=64, max_pos=64)`, +227,840 params, 7,014,656 total) trained jointly on 2L/8k with a writer over the **detached** token embeddings of an early segment A (the up-to-768 preceding stream tokens for NTP windows / the fact sentence for early-fact tasks), and the K memory vectors **prepended as input embeddings** for the LM's own causal self-attention (memory tokens at `pos_emb` 0..7, query tokens at their plain positions 0..T−1; **no additive residual path, no readout head**; zero-qkv audit ⇒ memory has zero effect on query logits; +1,289 FLOPs/token = 0.009 % vs the E8 readout's +853,151 = 6.2 %). Objective `CE_ntp(8 frozen windows × 256 targets, memory-conditioned) + 0.01·CE_fact(2 early-fact tasks/step, 4-way single-token place-candidate CE)` identical across 4 arms: `e10-memtoken` (PRIMARY), `e10-memtoken-shuffled` (same bank/params/compute, memory written from a rolled example / next sequence at eval), `e10-param-plain` (d_ff 1684, +227,328 = 0.9978×), `e10-plain`; frozen early-fact suites from the frozen train/val stream only (val 300; **test 600 = 400 synthetic with held-out names/objects/`for` template + 200 natural sentences from `val.bin`**, 256-token candidate-free filler gap so the truncated last-256 baseline never sees A), frozen 8k ruler v1 (696 tasks; sha `013f9f75d411f01f`). Fast (300×4,096 = 1,228,800 tokens/arm, local RTX 3050, 12–17 s/arm, peak VRAM 387–445 MiB): `lm_block` BPB memtoken **2.27498** / shuffled 2.27566 / param-plain 2.27735 / plain **2.27801** / read-only E8 plain fast ref 2.27627 → Δ −0.0030 vs plain (block CI [−0.00348,−0.00252]), NI at +0.02 cleared, no cloze_open/cloze_mc/recall_near harm, `recall_far` 8/232 tie; early-fact test top-1 33.3 % (memory) / 34.0 % (memoff) / 32.7 % (shuffled_eval) / 32.8 % (shuffled arm) / 34.3 % (param-plain truncated) / 35.5 % (plain truncated) — **no early-fact learning and no memory benefit at 300 steps** (natural split ~53 % = candidate unigram prior, synthetic ~25 % = chance; F-A…F-E all not cleared); memory mechanism engaged in training (`mem_norm` 0.133, `mem_task_diff` 0.064, `mem_ntp_norm` 0.118, pair cos 0.35); attention mass to memory tokens 0.499/0.381 (L0/L1, short queries ≈ uniform causal geometry 8/18) and 0.026–0.027 on ruler chunks (≈ uniform 8/264), so mass alone is NOT evidence of use — the behavioural F-A/F-E contrasts are; with-memory val diagnostic 5.7865 vs trunk 5.8020 (memory not harmful to LM). **Fast-budget amendment (protocol §10)**: the draft gate criterion on the 2-task train `ce_fact` batch statistic had no power (per-step series correlated r ≥ 0.96 across arms; all 4 arms fail it) → replaced by the E8-convention gate (i complete/finite/loss↓, ii mechanism engaged, iii `e10-plain` BPB ≤ 2.27627+0.03, iv audit ok); no confirmatory endpoint/floor/margin/reading rule changed. 32 CPU tests; audit `all_ok` (pooled-with-parent-hash audit: frozen 7/7, parents, plan/suite sha, **leakage train 0/68,358 held-out-shingle hits / 0 tail-candidate / 0 gap**, suites 900/900 held-out text by design, 2 boilerplate shingles in train.bin touching 1/900 task, dev-ruler overlap 38 boilerplate shingles; analytic == built params; init equality; interface invariant; gradient path; scorer parity). Rental bundle `dist/e10_rental_bundle.tgz` (sha256 `1a7641c099659fb0639e4bf27e049c386fcc4f8b3476f07a32d7d67f506890ae`, validated in an unpacked copy + frozen assets from `dist/plastic_8k_2l.tgz`: sanity, leakage 66.7 s, audit, 32 tests, `snapshot-full`, smoke, full-budget training slice OK; resumable 250-step checkpoints; ~0.5 h/arm on the laptop 3050; operator runs `bash rental_e10_run.sh --device cuda`). Full-budget pre-registered readings (single-seed `PILOT_POSITIVE_PENDING_REPLICATION`): F-A..F-D early-fact vs shuffled / param-plain / plain-truncated / plain-note (Holm m=5, floor ≥ 30 %, paired CIs + McNemar) AND L-A/L-B `lm_block` BPB NI at +0.02 AND no cloze/recall_near harm AND retention guard → `MEMTOKEN_LANGUAGE_CANDIDATE` (port decision later; **no 6L work here**); else `ATTENTION_INTERFACE_STILL_HARMS_LANGUAGE` / `MEMTOKEN_ATTENTION_UNUSED_NEGATIVE` / `MEMTOKEN_PARTIAL_UNCLEARED` / `LANGUAGE_BASELINE_DID_NOT_RECOVER`
- **E10b selective, position-safe attention-read memory-token interface on 2L/8k language — fast gate PASSED (`FAST_GATE_PASSED_RUN_FULL_ON_RENTAL`); `FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE`; full 140M-token arms NOT run locally, validated rental bundle ready (card `t_93285871`; parent E10 `t_5651a6d6` commit `0cfbd99` + E8/E8b/2L parents + frozen assets read-only/untouched; isolated add-on; local fast only; no rent/push/subagents/6L port)**: pre-registered **language-harm fix test** after E10 (`ATTENTION_INTERFACE_STILL_HARMS_LANGUAGE`: early-fact 0.990 but cloze_mc −13.79 pp, recall_near −8.05 pp, shuffled BPB +0.033, `e10-memtoken@memoff` BPB 1.99959; diagnosis: memory on every NTP window/ruler chunk + duplicate absolute positions). Two changes: **(1) position fix** — dedicated learned `mem_pos` [8,384] (+3,072 params; total 7,017,728 = 6,786,816 + bank 227,840 + mem_pos 3,072) for memory tokens; query tokens keep exact plain positions `tok_emb(q) + pos_emb(0..T−1)`; memory never uses `pos_emb`, query never uses `mem_pos` (audit: blocks[0] input query slice == plain embeddings / memory slice == mem+mem_pos exactly; `pos_emb` 0..7 perturbation leaves the memory slice unchanged; `mem_pos` perturbation leaves the query slice and plain forward exactly unchanged; T=256 forward length 264; zero-qkv ⇒ zero memory effect ≤1e-6); **(2) selective on-demand routing** — PRIMARY `e10b-cond-mem` prepends memory tokens ONLY on the early-fact query path (A → K=8 memory → Q); NTP windows and standard frozen-ruler eval run the **trained plain LM path** (cond `CE_ntp` == `e10.e10_step_loss(kind='plain')` CE_ntp bitwise, abs diff 0.0; CE_ntp-only step: bank/`mem_pos` grads exactly 0, plain backbone trained). 4 new arms: `e10b-cond-mem` (PRIMARY), `e10b-cond-mem-shuffled` (conditional; memory from a rolled example / next task), `e10b-dropout` (always-on memory on every NTP window + deterministic p=0.5 per-window null-memory dropout `default_rng([SEED, step])`, K zero vectors, off at eval), `e10b-posfix` (E10 always-on memory + dedicated positions only — isolates duplicate positions); read-only E10 refs `e10-plain`/`e10-param-plain`/E8 `e8-p0-obj001` (plain code/data/objective/seed bitwise identical; E10 full per-book counts; E10 fast paired rows at fast). Objective `CE_ntp(8 frozen windows × 256) + 0.01·CE_fact(2 frozen E10 early-fact tasks)`; frozen E10 plan/suites + 8k ruler v1 (sha `013f9f75d411f01f`). Fast (300×4,096 = 1,228,800 tokens/arm, local RTX 3050, 23.6–90.5 s/arm, peak VRAM 390–447 MiB): `lm_block` BPB cond-mem **2.27814** / cond-shuffled 2.27811 / dropout 2.27468 / posfix 2.27532 vs E10 fast plain 2.27801 / param-plain 2.27735 → L-A +0.00013 (paired CI [−0.000002,0.000253]), L-B +0.00079, L-C −0.00332, L-D −0.00269 → all NI at +0.02 cleared; no cloze_open/cloze_mc/recall_near harm; `recall_far` 8/232 in all arms; retention guard healthy for all arms; early-fact test top-1 32.3 % / 32.3 % / 33.5 % / 34.2 % (chance; **no fact learning at 300 steps**, F-A…F-E not cleared); mechanism engaged (cond fact-query attn mass L0 0.351 / L1 0.463, `mem_norm` 0.192; posfix `mem_ntp_norm` 0.099); forced-memory stress (`e10b-cond-mem@forced_mem`) `lm_block` 2.28784 (+0.00971 BPB, CI [0.008455,0.010947]) vs standard plain-path; `@memoff`: cond identical to standard (diff 0.0), dropout 2.28134, posfix 2.28353; fast gate (i complete/finite/loss↓, ii mechanism engaged, iii cond plain-path BPB ≤ 2.27627+0.03 and ≤ 2.27801+0.03, iv audit ok) PASSED; 36 CPU tests; audit `all_ok` (frozen 7/7, parents incl. E10/E8, plan/suite sha, leakage train 0/68,358 held-out-shingle hits / 0 tail / 0 gap, params, init equality, position-fix invariants, routing/dropout/gradient checks, scorer parity, E10 ref per-book integrity). Rental bundle `dist/e10b_rental_bundle.tgz` (sha256 `3f07472140ee3aed575b4966e7d0914cff54f565c83be0cf8b3cab550bbe5678`, validated in an unpacked copy + frozen assets from `dist/plastic_8k_2l.tgz`: sanity, audit, 36 tests, `snapshot-full`, smoke ~0.6–0.8 h/arm laptop 3050, 390–407 MiB). Full-budget readings (single-seed `PILOT_POSITIVE_PENDING_REPLICATION`): cond-mem F-A..F-D cleared (Holm m=5, floor ≥ 30 %) + ≥ 90 % test top-1 AND L-A/L-B `lm_block` NI at +0.02 AND no cloze/recall_near harm AND retention guard healthy AND `@memoff` ≤ plain+0.02 → `SELECTIVE_MEMTOKEN_LANGUAGE_CANDIDATE`; fact passes but standard language harm persists → `SELECTIVE_MEMTOKEN_STILL_HARMS_LANGUAGE`; fact fails/collapses or attn mass < 0.02 → `SELECTIVE_MEMTOKEN_FACT_FAILED`; forced-memory stress reported separately ("safe only when query-gated" if clean-but-forced-harm); dropout/posfix removes-harm flags reported; no 6L work here
- **E10c independent-seed replication (seed 20261225) of the E10b SELECTIVE_MEMTOKEN_LANGUAGE_CANDIDATE pilot on 2L/8k language — fast gate PASSED (`FAST_GATE_PASSED_RUN_FULL_ON_RENTAL`); `FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE`; full 140M-token arms NOT run locally, validated rental bundle ready (card `t_1609c630`; parent E10b `t_93285871` commit `4d55f31` + E10b/E10/E8/E8b parents and frozen assets read-only/hash-pinned; isolated add-on; local fast only; no rent/push/subagents/6L port)**: independent-seed replication required by E10b's pre-registered `PILOT_POSITIVE_PENDING_REPLICATION` rule. **Only the seed changes**: `SEED` 20261224→**20261225** (model initialization via `p8.seed_all`; deterministic `e10b-dropout` mask RNG `default_rng([SEED, step])`), `DATA_SEED` stays 20261224; architecture (`MemPosTwoLLM` + frozen `MemoryTokenBank(384,K=8,rank=64,max_pos=64)` + dedicated `mem_pos` [8,384]; 7,017,728 params), arms (`e10b-cond-mem` PRIMARY / `e10b-cond-mem-shuffled` / `e10b-dropout` / `e10b-posfix`), objective `CE_ntp + 0.01·CE_fact`, frozen E10 plan/suites + frozen 8k ruler v1 (`013f9f75d411f01f`), 140M budget (34,179×4,096 = 139,997,184 tokens/arm; warmup 500), endpoints, floors, margins, Holm families and reading conditions are identical to E10b. **Seed verification (audit)**: E10b init digest at 20261224 `3cda1169…` == pinned and re-derived from the untouched E10b module; E10c code at 20261224 reproduces it **bitwise**; E10c at 20261225 `8a46c643…` == pinned and differs (max abs weight diff 0.1513, identical state_dict keys); m2 plain digests pinned; all 4 E10c arms equal at 20261225 and backbone == `m2.build_model('2l-p0', seed=20261225)`. **E10b artifacts bitwise untouched**: 43/43 parent hashes (14 E10b core + E10/E8/E8b/memory tools), 36/36 locally-present E10b fast artifacts (`E10B_OPTIONAL_SHA256`), and all 4 E10b fast checkpoints byte-identical to `ckpt_sha256` in pinned E10b `train.json` (seed 20261224). **Fast at seed 20261225** (300×4,096 = 1,228,800 tokens/arm, local RTX 3050, 19.6–23.5 s/arm, peak VRAM 390–447 MiB): `lm_block` BPB cond-mem **2.27681** / cond-shuffled 2.27664 / dropout 2.27307 / posfix 2.27212 vs read-only E10 fast plain 2.27801 / param-plain 2.27735 → L-A −0.00120 (paired 29-book CI [−0.002251, −7e−06]), L-B −0.00055 (CI [−0.001948, 0.000807]), L-C −0.00493, L-D −0.00589 → all NI at +0.02 cleared, harm False; paired in-bundle cond-mem vs dropout +0.00373, vs posfix +0.00469, vs shuffled +0.00017; no `cloze_open`/`cloze_mc`/`recall_near` harm (ns); `recall_far` 8/232 in all four arms; retention guard healthy all; early-fact test top-1 32.33 % / 32.17 % / 32.33 % / 33.67 % (chance; **no early-fact learning at 300 steps**; F-A..F-E not cleared; mechanical non-evidential fast reading `SELECTIVE_MEMTOKEN_REPLICATION_FAILED_FACT`); mechanism engaged (primary tail-25 % `mem_norm` 0.157, `mem_task_diff` 0.053, fact-query attn mass on memory L0 0.351 / L1 0.417; shuffled `mem_norm` 0.159; posfix `mem_ntp_norm` 0.093; dropout mask null frac ≈ 0.5); forced-memory stress (`e10b-cond-mem@forced_mem`, descriptive) `lm_block` 2.28043 vs standard 2.27681 (+0.00362 BPB, CI [0.002775, 0.004615], attn mass 0.0258, forced_harm False at fast); `@memoff` cond-mem identical to standard (diff 0.0), dropout 2.27974, posfix 2.27988; fast gate (i complete/finite/ce_ntp↓ 9.06→5.81–5.82, ii mechanism engaged, iii primary plain-path BPB ≤ 2.27627+0.03 and ≤ 2.27801+0.03, iv audit ok, λ_fact 0.01) **PASSED**; 41 CPU tests; audit `all_ok` (seed verification, E10b untouched, frozen 7/7, plan/suite sha, leakage 0/68,358 held-out-shingle hits / 0 tail / 0 gap, params, init equality, position-fix/routing/dropout/gradient/scorer/E10-ref-integrity checks). Descriptive replication consistency vs E10b fast (NOT a verdict input): primary test top-1 32.33 % (194/600) vs 32.33 % (194/600) (diff +0.00 pp, cluster CI [−1.887, 1.815], Fisher p 1.0); cond-mem `lm_block` 2.27681 vs 2.27814 (−0.00133); val BPB 2.25461 vs 2.25644. Rental bundle `dist/e10c_rental_bundle.tgz` (sha256 `5e94b7813bda1d4b88f175840db85ba393f2664521bf8fef42e04d2b1fe04eb8`, 3.17 MB) validated in an unpacked copy + frozen assets staged from `dist/plastic_8k_2l.tgz` (`--strip-components=1`): sanity all_ok, audit all_ok, 41 tests OK, `snapshot-full`, smoke 63–101k tok/s, peak VRAM 390–408 MiB, est. full 0.39–0.61 h/arm on the laptop 3050 → 8 GB GPU ample; operator `bash rental_e10c_run.sh --device cuda`. **Full-budget pre-registered replication readings**: replicate only if seed-20261225 `e10b-cond-mem` clears F-A..F-D (Holm m=5, floor ≥ 30 %) AND reaches ≥ 90 % pooled test top-1 AND standard plain-path language health is clean (L-A/L-B `lm_block` BPB NI at +0.02 vs read-only E10 refs, no `cloze_open`/`cloze_mc`/`recall_near` harm, retention healthy, `@memoff` parity) → `SELECTIVE_MEMTOKEN_LANGUAGE_CANDIDATE_REPLICATED`; else honest failure mode `SELECTIVE_MEMTOKEN_REPLICATION_FAILED_FACT` / `_LANGUAGE_HARM` / `_UNCLEARED` (+ `_AUDIT_NOT_OK` if audit fails); forced-memory stress reported honestly; E10b side-by-side descriptive only; no rescue/arm tweaks; full 140M arms NOT run locally (operator card follows); local commit only E10c files, unpushed
- **E8b E8 language-integration autopsy — honest negative `INTEGRATION_HARM_NO_CHEAP_FIX`; recommend closing the E3c-language branch (card `t_25452719`; E8 `t_9baf70e6` full results commit `da8e3cb` read-only; E8 parents/results/checkpoints/frozen assets untouched; read-only artifact decomposition + local fast-checkpoint forward autopsy; no training, no rent, no push, no subagents, no 6L/8k port)** (`plastic_8k_2l_e8b.py`, `plastic_8k_2l_e8b_protocol.md`, `configs/plastic_8k_2l_e8b.json`, `tests/test_plastic_8k_2l_e8b.py` 14 CPU tests, results `plastic_8k_2l_e8b_results.{json,md}`, derived artifacts `runs/plastic_8k_2l_e8b/`). Context: E8 full 140M arms read **`CAPTURE_HARM_LANGUAGE`** — capture `recall_far` 17/232, capture-off 15/232, plain p0 19/232, dense p1 15/232; capture `lm_block` BPB **1.62292** vs capture-off 1.61962 vs plain **1.56955** (+0.0534 harm, 29/29 blocks worse, min block Δ +0.0396 > +0.02 margin, CI [+0.0503,+0.0568]); capture-off +0.0501. **Full decomposition (retrospective single-seed pilot):** turning the readout off restores plain-level BPB in both arms — capture@gateoff = @stateoff = 1.56928 (Δ −0.00027, CI [−0.00125,+0.00072]), capture-off@fast_off = @gateoff = @stateoff = 1.56817 (Δ −0.00138, CI [−0.00280,−0.00001]); trunk-only val NLL (fresh single chunk = zero engram readout) differs from plain by −0.0010 (capture) / −0.0072 (capture-off), and trunk-only training NTP gap (NTP windows use `fresh_no_read=True`) is tail-mean +0.0003 / −0.0008 BPB → harm is **100% inference-time additive readout perturbation, not trunk drift** (H3 contradicted). Capture readout decomposition: D_fast +0.0377 (70.6% of H_total), D_slow +0.0362 (67.9%), superadditive overlap I +0.0203 (38.0%), residual after all readout off −0.00027; fast-only alone +0.0157 and slow-only alone +0.0171 (29/29 blocks worse each); capture-off +0.0501 is 100% fast content-gated readout. Recall plugs: readout-off raises `recall_far` in both arms — capture@gateoff 21 vs 17 (n10/n01 5/1, p=0.219), capture-off@gateoff 21 vs 15 (6/0, p=0.0312); plain 19 → the readout has negative utility on recall too. Train logs (1,369 steps/arm): `n_captures` constant **2.4/step**, `n_writes` saturates 306/step (0 drops after ~5k), `bank_active` 25.6→15.8/32, `read_gate` ~0.50→0.473, `slow_w2_norm` 1.17→~10 (tail 9.97), `slow_dir_r_cos` 0.07→0.6–0.85 (tail 0.835), `w_out` norm 1.560 (init; **not zero-init**)→4.459 (2.86×), `gate_mlp.2` ×2.74; `slow_scale` 0.1 unused in forward; dense p1 diverges to +0.106 val NLL while both engram arms stay within ±0.008 of plain. **Fast-checkpoint forward autopsy (`FAST_DIAGNOSTIC_NOT_SEMANTIC_EVIDENCE`, 300-step local ckpts; CPU fp32 read-only wrapper matches saved GPU bf16 evals to <4e-6 BPB on 29 blocks and exact recall/cloze counts):** α sweep on the pre-registered 10-block `lm_block` subset + all 232 `recall_far` + 174 `cloze_mc`: capture total α 0→1 subset BPB 2.23799→2.23989 vs plain 2.23788 (harm +0.00010→+0.00200, monotone; ~27× smaller than full +0.0534), α≤0.3 removes fast harm; slow-only (+0.00035→+0.00200) and fast-only (+0.00126→+0.00200) each monotone; `recall_far` 8/232 and `cloze_mc` 54/174 at every α (`recall_near`/`cloze_mc` single-chunk <256 → empty bank → α-invariant; fast has no recall signal, so α sweep cannot test intervention recall utility). Activations: active-chunk content gate is effectively **constant ~0.507** (sd 0.001, not content-selective), ‖out‖/‖x‖ 0.0356 capture vs 0.0143 capture-off (q90 0.060/0.025), cos(out,x) 0.214, cos(slow,x) 0.196, cos(slow,fast) 0.24 vs 0.83 full-log tail; lm_block block-0 logit decomp mean ΔNLL(on−off) +0.00444, 52.7% tokens hurt / 44.2% help, top-1 agreement 94.1%, gold top-1 1264 vs 1275; recall answer tokens 71% hurt (ΔNLL +0.031, gold top-1 0/0); fast `w_out` 1.560→1.878 at 300 steps (1.20×; full 2.86×). **Hypothesis ranking:** H1 inference-time readout amplitude/interference SUPPORTED; H2 gate/readout misalignment SUPPORTED (near-constant gate; mildly aligned, net-harmful readout direction; slow readout duplicates fast bank-read direction; full-model activations unavailable); H4 optimization/init SUPPORTED (readout active with gate ~0.5 at step 1, no zero-init/warmup, w_out grows 2.86×); H5 task/signal mismatch SUPPORTED (dense local bigram writes 2.4 captures/step, 297 overwrites/step, ~15.8/32 slots; readout-off recall ≥ readout-on; E8 R-A capture vs capture-off +0.86 pp CI [−1.29,+3.02] p=0.6875 not cleared); H3 training-time trunk drift CONTRADICTED (readout-off plain-level; val NLL within ±0.008). **Decision: `INTEGRATION_HARM_NO_CHEAP_FIX`** — candidate integration-only factors (I-a scaled readout, I-b readout warmup, I-c zero-init `w_out`, I-d boundary write gating) can at best remove harm by suppressing a readout with no recall utility; the pre-registered dual success criterion (language non-inferior at +0.02 AND capture-vs-capture-off `recall_far` gain) cannot be met; no new arm registered/run, no rental bundle prepared (no rent/local training), recommend closing the E3c-language branch. Audit `all_ok` (frozen 14/14 sha unchanged, fast ckpt sha == eval JSONs); local commit only E8b files.
- **E8 2L/8k language test of the E3c capture-gated engram + repaired objective (λ_ep=0.01) — fast gate PASSED (`FAST_GATE_PASSED_RUN_FULL_ON_RENTAL`, `FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE`); full 140M-token arms NOT run locally; validated cheaper-8 GB-GPU rental bundle ready (`dist/e8_rental_bundle.tgz` sha256 `954ea99ee431096c41fd3e1e0dbda8a7b81c99e3a4fb5fb09364fb1db54d47b8`)** (`plastic_8k_2l_e8.py`, `configs/plastic_8k_2l_e8.json`, `plastic_8k_2l_e8_protocol.md`, `tests/test_plastic_8k_2l_e8.py` 30 CPU tests, `local_plastic_8k_2l_e8_run.sh`, `rental_e8_run.sh`, `build_e8_rental_bundle.sh`, `dist/e8_rental_bundle.tgz` + `.sha256`, results `plastic_8k_2l_e8_results_fast.{json,md}`, card `t_9baf70e6`; parents E3/E3b/E3c/E3d/E4/E5/E6/E7 + frozen suites/checkpoints untouched; local only, unpushed; no 6L/8k port work). Controlled 2L/8k **language** test of the E3c capture-gated engram recipe **under the repaired objective `CE_ntp + 0.01·CE_episodes`** over the frozen 2L language stream (`corpus_v2/v2_8k/train.bin`, frozen `runs/gs8k_dev/windows.json` + literal-only `episodes.npz`, seed 20261224, frozen 8k dev ruler v1 sha `013f9f75d411f01f`), 4 new arms (matched data/order/seed/budget): `e8-capture` (PRIMARY; E3c sparse content-addressed bank — 32 slots, d_k 512 k-WTA 16, d_v 64, top-2 read temp 0.1, K3 cleanup, content gate, novelty alloc, overflow = drop, boundary capture-gated rank-16 slow readout, **+0 params over E3c**, +280,106 over plain / 7,066,922 total, +853,151 FLOPs/token = +6.20% over plain = 34.26% of the dense parent's plastic FLOPs; language mapping: read at every token `q_t = encode_key(ids_t)`, write at local pos 1..255 `key = encode_key(ids_{t-1})` (detached), `value = encode_value(ids_t)`, chunk-synchronous read-before-write, 3 boundary captures per 1,024-token episode, E4 cascade constants unchanged, zero replay CE into fast keys, isolated unit-amplitude slow readout with zero CE gradient, bank `keys/vals/occ/util` untouched by capture), `e8-capture-off` (S_t ≡ 0, same integration, `w2` bitwise zero, `n_captures` 0), `e8-p0-obj001` (plain baseline), `e8-p1-obj001` (dense plastic parent, +787,984 = 2.81× bank params conservative upper bound). Fast (300×4,096 = 1,228,800 tokens/arm, local RTX 3050, slices ≤150 s, train 157.9 s capture / 171.1 s capture-off / 10.8 s p0 / 41.7 s p1 clean, VRAM 385–656 MiB): **all 4 arms recall_far 8/232 (3.45%), recall_near 3/87, cloze_open 0/174, cloze_mc 54/174 (p1 51/174)**; `lm_block` BPB capture 2.27860 / capture-off 2.27656 / p0 2.27627 / p1 2.27230; val NLL 5.7900 / 5.7895 / 5.7895 / 5.7787. **λ_ep=0.01 transfers to the 2L harness**: `e8-p0-obj001` lm_block BPB 2.27627 vs old 2L λ_ep=1.0 fast ref 2.63107 (−0.355) and val NLL 5.7895 vs 6.7251 (−0.936). Primary family (descriptive at fast): R-A capture vs capture-off **+0.00 pp** (tie, cluster/task CI [0,0], exact McNemar p=1, Holm 1, not cleared), R-B/R-C vs plain/dense +0.00 pp, R-D capture-off vs plain +0.00 pp — the bank is engaged at fast (`slow_w2_norm` 2.545, `bank_active` 25.6/32, `read_gate` 0.5077, `n_captures` 2.4, `n_writes` 121.5 + `n_dropped` 184.5 per step-mean = 255 events/chunk, `write_novelty` 0.203; capture-off `slow_w2_norm` exactly 0.0) but does not yet change any top-1 answer; language health L-A/L-B/L-C **+0.00204 / +0.00234 / +0.00630 BPB** (block CIs exclude 0, all non-inferior at +0.02, harm False); no-harm families ties; retention guard flags the +0.0023 BPB at fast (strict CI rule; same fast-only pattern as E3d/E6/E7). Fast gate: (i) 4/4 arms 300/300 finite, tail ce_ntp 5.8185/5.8182/5.8183/5.8161 < 9.0704; (ii) mechanism engaged; (iii) p0 BPB 2.27627 ≤ 2.63107+0.03; (iv) audit all_ok; λ_ep=0.01 in all train/eval JSONs → **PASSED**; the mechanical full-budget reading string at fast is `LANGUAGE_OBJECTIVE_DID_NOT_RECOVER` only because the pre-registered full-budget recovery floor 2.09935 BPB is the old 6L compromised level and unreachable in a 1.23M-token 2L smoke (non-evidential; `reading_scope` in the JSON). Audit `all_ok`: frozen 7/7, parents 23/23, old λ=1.0 refs 4/4 sha+values, leakage 0/2,400+0/600 fresh + 0/273,432+0/68,358 (read-only parent audit) + 0 boundary, probe 512 eval-only episodes overlap 0 with no-state predictors 17.77/12.11/12.70% ≤25%, analytic == built params for all 4 arms, init equality (capture == capture-off == p0 backbone; p0 == `2l-p0`; p1 == `2l-p1`), C1–C3 gradient-path (bank bitwise equal capture vs capture-off per chunk; zero slow-term CE gradient; fast-term grads nonzero), language mechanism (captures [0,1,2,3]; chunk 0: 98 effective writes + 157 drops = 255 events; chunk-0 logits capture == capture-off == plain bitwise; chunk-1 gate 0.5004; decay 0.996101), objective λ=1 ≡ parent (diff 0.0) and λ=0.01 episode gradient flows (0.0147), training fast-path bitwise equal, **bank-write fast path (CPU-side exact sequential loop + last-write value gather) == on-device sequential reference** (loss diff 0.0, max grad diff 3.7e-9, keys/vals/occ bitwise equal; 300-step trajectory matches the earlier on-device build within 1e-3), trajectory audit ok. **Rental bundle prepared (full 34,179 × 4,096 = 139,997,184 tokens/arm, warmup 500, val every 2,000, resumable 250-step checkpoints, isolated `snapshot-full` before training, all 4 arms + 11 plugs, summarize), validated in an unpacked copy** (sanity all_ok, probe ok, audit all_ok, 30 tests OK, snapshot manifest written; data staged from `dist/plastic_8k_2l.tgz`; operator: `bash rental_e8_run.sh --device cuda`; step time is CPU-bound in the bank event loop → smoke prints `est_full_h`: ~5 h per engram arm at 3050-class speed, p0 ~0.3 h, p1 ~1.3 h; 8 GB VRAM ample at 385–656 MiB peak). Honest fast picture: objective repair helps 2L language strongly; capture adds no `recall_far` gain at 300 steps; the pre-registered reading (candidate recipe vs `CAPTURE_ABLATION_NULL_NEGATIVE`) can only be decided by the operator's full-budget run.
- **E7 learned working-memory state vs long-gap episodic consolidation — fast gate PASSED (`LEARNABLE_RUN_MID`); new from-scratch 2L/8k associative-carry testbed (synthetic, no text; seed 20261224; chance 12.5%): chunk 0 = WRITE_MARK + 8 key→value facts (fresh per-episode permutations of 8 keys and 8 values, pos 1..16) + distractor value tokens at 17/19 + 8 **near-term** `[CUE,key,SENT]` queries at slots 21..44 (realized gaps 6..32 tokens; other pairs and distractors in between; near-term primary) ; chunk 1 = 8 **long-gap** queries at 256..279 (gap 241..276 tokens across the chunk boundary, zero value tokens in chunk 1); pooled CE over 16 answer tokens/episode (128/step). Fast (300×4,096 = 1,228,800 tokens, `FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE`, local RTX 3050, train 9.4–21.1 s/arm, VRAM 367–701 MiB): `e7-wm-state` (PRIMARY; learned gated low-rank linear-recurrent WM state — content-addressed key/value encoders, per-token learned decay `lam_t = sigmoid(gate_mlp(h_t))` and write gain, learned read gate, state `S∈R^{64×32}` carried across the chunk boundary, `S_t = lam_t S_{t-1} + write_mask_t eta_t (k_{t-1} v_t^T)`, read `r_t = k_t^T S_{t-1}`, `out_t = read_amp·w_out(rg_t r_t)` at key tokens; content-triggered E3 write rule, 8 writes/episode; 57,268 added params, total 6,844,084; 2,048 state floats; 22,016 added FLOPs/token) true near **100.00%** / far **100.00%** (`no_write` 12.45%, `mask_key` 12.62%, `noisy_key` 0.00%, `shuffled_memory` 0.00%, `random_write` 13.09–13.16%, `wrong_value` 0.00%; `stateoff` 12.50%/12.50%; `chunkreset` near 100.00% / far 12.50% — long-gap depends on the state carried across the chunk boundary; `gateoff` 100%/100% with lower NLL); `e7-wm-state-wide` (parameter-matched wide **ungated** state control: lam=eta=rg=1, no gate MLP, dk 81, 57,217 added = −51 = −0.09% vs primary; 2,592 state floats) also **100.00% / 100.00%** → pre-registered **E-C (gated vs wide) is a +0.00 pp tie at fast** (descriptive; `CAPACITY_NOT_STATE_MECHANISM` is a live mid reading); `e7-wm-state-zero` (matched zero-state control, same 57,268 params, state path forced off) reproduces plain `2l-p0` bitwise (12.38% / 11.87%, tail CE 2.0815); dense fast-weight parent `2l-p1` at chance 12.06% / 12.48%; E-A vs plain **+87.62 pp**, E-B vs dense **+87.94 pp**, E-D vs zero **+87.62 pp**, far family F-A/F-B/F-C +87.5–88.1 pp (all descriptive at fast). Only fast gated-vs-wide difference: cross-episode interference `carry_prev` 100.00%/99.88% (gated; realized λ_write 0.499, λ_nonwrite 0.998, η_write 0.425, read gate 0.849, read_amp 0.182) vs 55.81%/56.59% (wide) — the learned write-gate clears stale previous-episode state. Pre-registered endpoints: near primary family Holm m=4 {E-A vs plain `2l-p0`, E-B vs dense `2l-p1`, E-C vs wide ungated control, E-D vs matched zero-state control}; far family Holm m=3 {F-A/F-B/F-C} (exact McNemar + cluster & task bootstrap CIs + ≥25% floor); state-use diagnostics (`true` vs `stateoff`/`gateoff`/`chunkreset`/`carry_prev` near & far); readings `WM_STATE_NEAR_TERM_ONLY_DISSOCIATION` (E-A..E-D cleared, far below floor — predicted working-memory-vs-consolidation dissociation, no generalisation claim) / `WM_STATE_NEAR_AND_LONG_GAP_SUPPORTED` / `CAPACITY_NOT_STATE_MECHANISM` / `NO_WM_STATE_GAIN_NEGATIVE` / `WM_STATE_HARM_NEAR_TERM` + retention-guard suffix. Audit pass (layout gaps 6–32 / 241–276, 8 writes at 2..16, 0 train/dev overlap over full mid prefix 39,064 vs 512, no-memory probe at chance 0.125–0.134, frozen v1 sha, parent hashes E3/E3b/E3c/E3d/E4/E5/E6 + p8/2L/E2/E2c/stats, init equality vs `2l-p0`, gradient-path, state mechanism, training-trajectory [zero arm bitwise == plain after 2 steps], efficiency), 29 CPU tests; exploratory mid (4,883×4,096 = 20,000,768 tokens × 5 arms, isolated snapshot, `EXPLORATORY_MID_NOT_PREREGISTERED`) **prepared, NOT run**: `dist/e7_rental_bundle.tgz` sha256 `0fce1fba36df306c14609f8427f66a2eebd0d5082130fd7acdd8b043aa8899e2` (0.53 MB; validated in an unpacked copy: sanity ok, audit ok, 29 tests OK, `snapshot-mid` writes the manifest; `bash rental_e7_run.sh --budget mid --device cuda`, resumable 250-step checkpoints); no rent/push/subagents by the worker** (`plastic_8k_2l_e7.py`, protocol `plastic_8k_2l_e7_protocol.md`, `configs/plastic_8k_2l_e7.json`, `tests/test_plastic_8k_2l_e7.py`, `local_plastic_8k_2l_e7_run.sh`, `rental_e7_run.sh`, `build_e7_rental_bundle.sh`, `dist/e7_rental_bundle.tgz` + `.sha256`, results `plastic_8k_2l_e7_results_fast.{json,md}`, card `t_ddb5987a`; parents E3 `t_ae000ebd` / E6 `t_b8deb988` etc. reused read-only, parents/frozen suites/checkpoints untouched, no text data, local fast only).
- **E6 bidirectional consolidation + capture-on-replay + metaplasticity — fast gate PASSED (`LEARNABLE_RUN_MID`); fast (300×4,096 = 1,228,800 tokens, `FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE`, local RTX 3050, slices ≤140 s): `e6-bidir-off` reproduces read-only E3c `e3c-capture-slow` exactly (true 99.66% / slow_only 93.48%); `e6-bidir` (detached slow→fast bias, BETA_FB 0.5) true 99.39% / slow_only 95.61% vs E3c boundary 99.66% (−0.27 pp, NI −2 pp cleared; paired M1 vs bidir-off −0.27 pp, no gain / small interference direction; `fb_off` true 99.73%); `e6-capture-on-replay` true 99.95% / slow_only 96.97% (M2 vs boundary slow_only +3.49 pp, CI [+2.81,+4.22], Holm≈0, cleared at fast; replay_no_capture slow_only 11.79% chance, capture_no_replay 95.83%); `e6-metaplastic` true 99.54% / slow_only 91.50% but vs matched-mean random threshold plug 93.21% = −1.71 pp (Holm≈0, negative) and vs fixed-threshold E3c capture-learned 94.26% = −2.76 pp — monotone history threshold hurts at fast; retention guard healthy for replay, flagged at fast for bidir/bidir-off/metaplastic (same fast-only pattern as E3d); `e6-delayed` DEFERRED — exploratory mid (20M) prepared as a validated rental bundle (not yet run)** (`plastic_8k_2l_e6.py`, protocol `plastic_8k_2l_e6_protocol.md`, `configs/plastic_8k_2l_e6.json`, `tests/test_plastic_8k_2l_e6.py` 22 CPU tests, `local_plastic_8k_2l_e6_run.sh`, `rental_e6_run.sh`, `build_e6_rental_bundle.sh`, `dist/e6_rental_bundle.tgz` + `.sha256`, results `plastic_8k_2l_e6_results_fast.{json,md}`, card `t_b8deb988`; parents E3 `t_ae000ebd` / E3b `t_ec1f5139` / E3c `t_c4f1e540` / E4 `t_9ed5e777` / E3d `t_383c9c26` reused read-only; parents untouched, no text data, local fast only). Isolated add-on over the E4/E3c synthetic associative-recall family (2L/8k skeleton, seed 20261224, chance 12.5%, **0 new parameters** 7,066,922 total / +280,106 added, 0 new persistent state floats; E4 tag/capture cascade + isolated unit-amplitude slow readout `r_slow = gate.detach()*normalize((q.detach()@W1)@w2)*1.0`, slow-term CE reaches ZERO parameters for every arm; all mechanisms forward-time detached). Four new arms (≤4): `e6-bidir` (PRIMARY; identical E3c boundary capture + detached slow→fast feedback vector `b_fb = 0.5·normalize((q.detach()@W1)@w2.detach())` into the fast read: `r_fast = gate*(r + b_fb)` before the shared decoder; `fb=off`, `fast_only`, `slow_only` zero it as pre-registered), `e6-bidir-off` (CONTROL; same module, feedback ablated, bitwise identical to E3c capture-slow in forward/w2/bank and after 2 training steps), `e6-capture-on-replay` (MECH2; at each chunk-1 cue key read the fast read recognizes a stored engram when `s_max ≥ 0.90` and `gate ≥ 0.25`; the recognized slot's stored key/value/utility is replayed into the E4 cascade with priority `w_rep = clamp(slot utility, 0.05, 1.0)` in cue order (≤8 events/episode) and the capture fires AT the replay event (`w2 ← w2·exp(-dt/tau_slow) + eta_capture·tau_now`, tag consumed); slow readout at that query uses the post-replay w2; controls `replay_no_capture` (S=0 → w2 zero), `capture_no_replay` (boundary-only == E3c capture-slow), matched-extra-token read-only E3 `e3-engram-matched`), `e6-metaplastic` (MECH3; novelty capture S=1[n_t≥0.5] with monotone history-adaptive induction threshold `theta_k = 0.25·(1 + 0.5·c_k/7)` where `c_k` = prior captures in the episode, range [0.25, 0.375], no hand marker, 0 new params; control plug `meta_random` = deterministic per-episode random permutation (blake2b, tag 619) of the same per-episode threshold ladder → exact matched mean/multiset; `meta=fixed` bitwise == E3c capture-learned). Optional `e6-delayed` DEFERRED (design sketch in protocol). Co-primary per arm (Holm m=2): E-A fast `true` non-inferior to read-only E3c boundary (99.93% mid; −2 pp margin, both CIs lower > −2 pp, NI bootstrap p Holm<.05); E-B `slow_only` > read-only E3 `e3-engram-matched` (12.60% mid; diff>0, CIs exclude 0, McNemar Holm p<.05, ≥25% floor). Mechanism family M1 bidir vs bidir-off true (paired gain + single NI test), M2 capture-on-replay vs E3c boundary slow_only, M3 metaplastic vs meta_random plug slow_only (Holm m=3 gain family). **Fast diagnostics:** `e6-capture-on-replay` replays all 8 cues/episode (`rep_frac` 1.0 within chunk 1, s_max 0.9996, w 0.994, w2 norm 0.033); `e6-metaplastic` cap_e6_theta 0.3125 exactly (ladder mean); `e6-bidir` fb_norm 0.5 per cue read, fb_cos_r 0.429; controls wrong_value 12.01–12.11%, noisy_key 12.79–12.84%, mask_key 11.47%, shuffled 13.11–13.26%, random_write 13.04–13.09%, no_write 11.57–11.91%, gateoff same; key separation preserved. Efficiency: added FLOPs/token 31,984 (bidir) / 31,982 (bidir-off) / 32,488 (replay) / 32,056 (metaplastic) — total 13,796,080 / 13,796,078 / 13,796,584 / 13,796,152 vs dense 16,254,464; persistent state floats 0 new; VRAM ~322 MiB; train 24.0/26.5/36.1/28.7 s, eval 31–41 s/arm. Audit pass (0 train/dev overlap over full mid prefix, probe at chance, frozen v1 sha, E3/E3b/E3c/E3d/E4 hashes + 20 read-only ref evals, gradient-path/capture/init/mechanism/trajectory audits), 22 CPU tests. Exploratory mid (4,883×4,096 = 20,000,768 tokens × 4 arms, isolated snapshot, `EXPLORATORY_MID_NOT_PREREGISTERED`) **prepared, NOT run**: `dist/e6_rental_bundle.tgz` sha256 `0f310ac2ac9652db354a4d8817538b1cdce978f70d007b29ad3c7472bf98dd81` (3.82 MB; validated in an unpacked copy: refs ok 20 evals, audit ok, 22 tests OK, `snapshot-mid` writes the manifest; `bash rental_e6_run.sh --budget mid --device cuda`, resumable 250-step checkpoints); no local mid, no rent/push/subagents by the worker
- **E5 cross-episode systems consolidation + sleep replay/homeostasis + block-scoped schema testbed — fast gate PASSED (`LEARNABLE_RUN_MID`); fast v2 (300×4,096 = 1,228,800 tokens, `FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE`, local RTX 3050, slices ≤140 s): persistent slow-store schema transfer `slow_only_prior` 87.89% vs no-schema control 12.50% (S1 +75.39 pp, CI [75.22, 75.59], Holm 0; S2 early step 100 73.73% vs 6.15%, +67.58 pp; all controls at chance, retention guard healthy for all 4 arms); sleep consistency-priority replay non-harmful (R2 cleared) but retention-neutral at floor (R1 16.74% vs 12.72% = +4.02 pp, below 25% floor → not cleared); within-simulator 10-policy sweep on the no-schema stream: recency/surprise replay + homeostatic downscale best for old-block retention (capture 0.515/0.514/0.499 vs off 0.469, consistency 0.444, nodecay 0.429–0.472) — exploratory mid (20M) prepared as a validated rental bundle (not yet run)** (`plastic_8k_2l_e5.py`, protocol `plastic_8k_2l_e5_protocol.md`, `configs/plastic_8k_2l_e5.json`, `local_plastic_8k_2l_e5_run.sh`, `rental_e5_run.sh`, `build_e5_rental_bundle.sh`, `dist/e5_rental_bundle.tgz` + `.sha256`, results `plastic_8k_2l_e5_results_fast.{json,md}`, card `t_16687479`; parents E3 `t_ae000ebd` / E3b `t_ec1f5139` / E3c `t_c4f1e540` / E3d `t_383c9c26` reused read-only; parents untouched, no text data, local fast only). Isolated add-on over read-only E3c/E3d, **0 new params** (7,066,922 total, +280,106), same 2L/8k skeleton, sparse fast engram bank, E4 tag/capture cascade and isolated unit-amplitude slow readout (`r_slow = gate.detach()*normalize((q.detach()@W1)@w2)*1.0`, slow-term CE reaches ZERO parameters); the rank-16 slow store **persists across episodes** (`S <- EP_DECAY·S + eta_capture·tau_now`, `EP_DECAY=exp(-512/4096)=0.8825`, sequential stream order; never reset; per-step batch = block of 8 episodes) and a **sleep** step at every block boundary performs homeostatic downscaling (`S <- 0.9·S`) plus prioritised replay of R=16 entries from a 256-entry FIFO write buffer (Gumbel-top-k weighted sampling, `REPLAY_ETA=1/16`; equal budget all policies; all detached). Four new arms: `e5-cross-consistent` (PRIMARY; consistent block-scoped schema, consistency-prioritised replay + downscale), `e5-replay-uniform` (uniform replay + downscale), `e5-replay-off` (no replay/downscale), `e5-cross-inconsistent` (schema control; fresh random bijection per episode, same sleep recipe). Schema v2 is **block-scoped**: all 8 episodes of a training block share a fresh bijection (`block_mapping(b) = default_rng([TRAIN_SEED,777,b]).permutation(8)`), never repeated stream-wide; consistent/inconsistent episodes are RNG-matched (identical keys/query order/cue noise; differ only in value tokens). Because the slow term sends zero CE gradient, arms on the same stream have bitwise identical fast/backbone parameters; the layer also maintains a **within-simulator 10-policy sweep** on the same capture records (`off, consistency, uniform, surprise, utility, recency, oldnew, consistency_nodecay, uniform_nodecay, matched_deranged`; 10,240 floats diagnostic stores). **Fast v2:** all 4 arms learnable (tail CE 1.03–1.09); schema_probe PRIMARY `slow_only_prior` **87.89%**, `slow_only` 99.95%, `true`/`fast_only` 100%, controls shuffled 2.12%, no_write 12.50%, mask_key 12.50%, random_write 15.75%, wrong_value 0.00%, gateoff 12.50%; inconsistent arm prior 12.50% (chance); violation_probe true 96.09%, slow_only 28.71%, prior 13.13%, controls 0.37–12.65%; S1 +75.39 pp (Holm 0, ≥25% floor), S2 +67.58 pp (step 100), R1 +4.02 pp below floor (not cleared), R2 non-inferiority cleared (+0.39 pp, NI p 0.0005), retention guard healthy all 4; schema effect on retention +7.63 pp (unpaired, Fisher 2e-6). Curves: schema prior rises 12.5% (step 25, task not yet learned) → 50.7% (50) → 73.7% (100) → 100% (200/250) → 88.1% (300, last-block probe); inconsistent stays 0–25%. **Protocol revision v2** (pre-registered before any v2 run): the v1 fast pilot with one fixed stream-wide schema showed the backbone memorizing it (`fast_only` 100%, `shuffled_memory`/`no_write` 100%, violation_probe true 12.5% = chance, retention degenerate) — archived diagnostic only (`runs/plastic_8k_2l_e5/v1_pilot/`, gitignored). Efficiency: added FLOPs/token 13,796,226 (consistency arms; replay 8 + consistency scoring 140) / 13,796,086 (uniform/off) vs dense 16,254,464; persistent state 1,024 floats store + 22,272 replay buffer (+10,240 sweep replicas); VRAM ~322 MiB; train 63–66 s/arm, eval ~60 s/arm at fast. Audit: pass (0 train/dev overlap, matched-pair invariant gold-diff 1.0, block maps distinct, probe violation chance, frozen v1 sha, E3/E3b/E3c/E3d parent hashes + 20 read-only reference evals, gradient-path/capture/store-replay/init audits); 23 CPU tests. Exploratory mid (4,883×4,096 = 20,000,768 tokens × 4 arms, isolated snapshot, `EXPLORATORY_MID_NOT_PREREGISTERED`) **prepared, NOT run**: `dist/e5_rental_bundle.tgz` sha256 `fe2442461d3a1ee866b2b8f3cfc4a8334634ada2c24259d71d48d317a201f5fc` (3.77 MB; validated in an unpacked copy: refs ok 20 evals, audit ok, 23 tests OK, `snapshot-mid` writes the manifest; `bash rental_e5_run.sh --budget mid --device cuda`, resumable 250-step checkpoints incl. persistent store + 10 sweep stores + replay buffer); no rent/push/subagents by the worker
- **E2d attractor-style pattern completion readout — honest negative at high interference (`ATTRACTOR_NO_WIN_NEGATIVE`): the CA3-style WTA recurrent autoassociator over the E2 sparse keys completes 0.0% at ρ=0.4 (`sparse_highd_512_16`) vs E2 one-shot 28.1% and K=3 cleanup 41.2%, collapsing to a spurious common-blend fixed point at ρ≥0.2; it only edges the cleanup readout at low interference (ρ=0, N=32: 100.0% vs 99.4% / 95.0%), which is diagnostic only and NOT a pre-registered win — no 6L/language port, no 2L test proposed** (`pattern_separation_completion_e2d.py`, protocol `pattern_separation_completion_e2d_protocol.md`, `configs/pattern_separation_completion_e2d.json`, `tests/test_pattern_separation_completion_e2d.py` 28 CPU tests, results `pattern_separation_completion_e2d_results.{json,md}`, card `t_9d002c05`; read-only E2 parent `t_dfc29030` untouched/hash-verified; local CPU only, no rent/push/subagents). Pre-registered before any run: isolated add-on over the read-only E2 generator/geometry (`psc.make_store/make_cues/make_projection/encode_keys/build_state/read_state/completion_readout`), same seed 20261224, 5 worlds, binary 1024-d patterns with 32 active, ρ∈{0,0.1,0.2,0.4}, cue mask m∈{0,0.25,0.5} + new additive cue-noise axis n∈{0,0.25} (8 false-positive dims from the complement of the stored support, own tag-11 stream), N∈{8..256}. **Readouts (4-primary family + 1 control, all parameter-free):** read-only E2 `e2d-oneshot` (`read_state`) and `e2d-k3-cleanup` (`completion_readout`, K=3), new `e2d-attractor-iter` (`s=cKᵀ; u=sK; c←WTA_k(u)/‖WTA_k(u)‖₂`, k=geometry k, T=8, early stop sup-norm ≤1e-6, `r=read_state(state,c_T)`, 0 extra params/floats), matched `e2d-attractor-iter-no-inhib` (same recurrence `c←u/‖u‖₂`), and geometry-independent `e2d-hopping` (naive ±1 Hopfield `W=ξᵀξ`, T=8). **Pre-registered high-interference conditions (all ρ=0.4):** H0 operating point (mask 0.25, noise 0, N=32, 160 paired probes), H1 (mask 0.5), H2 (mask 0.25+noise 0.25), H3 (mask 0.5+noise 0.25), H4 (noise only), H5 (N=64); win rule = attr clears vs BOTH one-shot and K=3 (diff>0, task+world-cluster CIs exclude 0, exact McNemar Holm m=3 within geometry×condition) in ≥1 condition on the primary geometry; contrasts incl. attr−no-inhib ablation, F2 (k3−oneshot) at H0, NLL contrasts, shuffled/wrong/no-memory controls. **Grid:** 3 geometries (`current_kwta64`, `sparse_highd_256_16`, `sparse_highd_512_16`) × 5 worlds × 4 ρ × 6 cue levels × 6 N = 2,160 geometry-cells / 181,440 geometry-probes (+ shared hopping cells), deterministic, **185.9 s CPU**. **Results (mean full-pattern exact over 5 worlds / paired probes):** E2 refs reproduce E2 exactly (primary geometry H0: oneshot 28.1%, k3 41.2%; 256/16: 10.0/11.2%; current: 0.0/0.0; separation code cos 0.496/0.039/0.169 identical). **Attractor at H0–H5 on the primary geometry: 0.0% full exact at every condition** (top-1 2.5–4.4%, NLL 3.46–4.16) vs one-shot 28.1/13.8/11.2/6.2/31.2/2.5% and k3 41.2/20.6/25.6/10.6/47.5/1.9% — all attr contrasts negative, none cleared (H0 attr−one-shot −28.12 pp [task CI −35.0,−21.25; cluster −35.0,−18.734], attr−k3 −41.25 pp [−48.75,−33.75; −52.5,−26.875], McNemar p≈0); attr−no-inhib 0.0 vs 0.0 ns (ablation also 0.0% full, top-1 3.1% chance — linear recurrence collapses to the leading eigenvector/common blend); no wins on secondary geometries either (`current_kwta64` 0% everywhere; `sparse_highd_256_16` attr 0% at H0–H5). Iteration diagnostics (H0): attr conv frac 0.119 / mean iters 8.00, key top-1 3.1%, support_eq_true 0.000, support_eq_any 0.000, mean self-overlap 0.372 → spurious non-stored fixed points; no-inhib conv 0.013. **Regime note (pre-registered grid, diagnostic only, cue m0.25_n0, N=32):** `sparse_highd_512_16` ρ=0: attr **100.0%** vs k3 99.4%/oneshot 95.0%; ρ=0.1: 90.0 vs 99.4/87.5; ρ=0.2: 2.5 vs 91.2/72.5; ρ=0.4: 0.0 vs 41.2/28.1 (capacity at ρ=0 m0_n0: attr 1.000 up to N=64, 0.853@128, 0.099@256; ρ=0.4 m0.25_n0: attr 0.275@8 then 0.000) → the WTA attractor only works in the low-interference/low-N regime, outside the pre-registered high-interference win rule. **Controls** at H0 all at chance for the 4 primary readouts (top-1 ≤4.4%, full 0.0%). **Pre-registered naive ±1 Hopfield `e2d-hopping` collapsed to the all-(−1) state in 2 synchronous steps at every cell** (conv frac 1.000, mean iters 2.00, full 0.0%, top-1 3.1%) because sparse 32-of-1024 ±1 patterns have pairwise overlap ≈896>0 (field dominated by the negative mean); a **post-hoc, NOT pre-registered centered covariance sparse Hopfield diagnostic** (`e2d-hopping-centered`, `xc=x−p`, p=0.03125, 0/1 state `s←1[h>0]`, T=8; documented in the protocol addendum/config, excluded from the verdict) also completes 0.0% at H0–H5 (top-1 7.5–12.5%, dense states; capacity ρ=0 m0_n0 0.150@8 → 0@32) — classical Hopfield variants do not solve this sparse completion task either. **Accounting:** stored state K+V+S (primary 16,384+32,768+524,288 floats at N=32), attractor adds 0 params/floats; leading FLOPs/probe at N=32: oneshot 638,976, k3 2,359,296, attractor 901,120 (T upper bound), hopping 589,824 factored / 8,454,144 dense (not param/compute matched). **Verdict `ATTRACTOR_NO_WIN_NEGATIVE`, port `NO_PORT_NEGATIVE`** (falsification clause: no port to 6L/language, no 2L test proposed). Read-only note: E2's `capacity_curve` cells hold the last world's value (E2 run_grid overwrote per world); E2d aggregates the mean over all 5 worlds; E2's pooled tables are unaffected and E2 files/results were not modified.
- **E3d capture-signal ablation — fast gate PASSED (`LEARNABLE_RUN_MID`); fast (300×4,096 = 1,228,800 tokens, `FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE`, local RTX 3050, slices ≤140 s): prediction-error capture `e3d-capture-pe` `true` 99.07% / `slow_only` 89.09%, slow-basis-utility capture `e3d-capture-utility` 98.46% / 88.57%, matched-density random capture `e3d-capture-random` 98.22% / 87.35% (density 0.500, k=4/8 per episode); read-only E3c refs boundary 99.66% / 93.48%, novelty 99.88% / 94.26%, capture-off 100.00% / 11.45%; matched-extra-token 11.40% — exploratory mid (20M) prepared as a validated rental bundle (not yet run)** (`plastic_8k_2l_e3d.py`, protocol `plastic_8k_2l_e3d_protocol.md`, `configs/plastic_8k_2l_e3d.json`, `local_plastic_8k_2l_e3d_run.sh`, `rental_e3d_run.sh`, `build_e3d_rental_bundle.sh`, `dist/e3d_rental_bundle.tgz` + `.sha256` `ad9253a284bdb3fd3bfe32eec377207167bf9891356e6b2483f27add77de5a38`, results `plastic_8k_2l_e3d_results_fast.{json,md}`, card `t_383c9c26`; parents E3 `t_ae000ebd` / E3b `t_ec1f5139` / E3c `t_c4f1e540` reused read-only; parents untouched, no text data, local fast only). Isolated add-on over E3c, **0 new params** (7,066,922 total, +280,106), same 2L/8k skeleton / E3 taskbed / stream / init / budgets, same E4 tag→capture cascade and isolated unit-amplitude slow readout (slow-term CE reaches zero parameters); only the capture signal changes. Three new arms: `e3d-capture-pe` (PRIMARY) **relative write-value prediction error** `pe_rel_t = NLL_pre(value_t) − mean_{8 value symbols} NLL_pre` under the pre-write LM prediction `head(ln_f(x_pre[t]))` at the write-key position `t` (post-block residual BEFORE the engram side-path output; fp32; 8 write events/episode; no boundary marker); `e3d-capture-utility` (SECONDARY) **relative slow-basis slot utility** `u_rel_t = ||k_t @ W1|| − mean_{episode 8 writes}` (rank-16 write energy, distinct from raw write novelty); `e3d-capture-random` (CONTROL) uniform random subset of exactly k=4 of 8 write events per episode (density 0.500, deterministic blake2b-seeded per-episode mask independent of signals/values/position), matched to the primary's calibrated capture density. Thresholds calibrated on the **train stream only at init** (first 64 train episodes, 512 write events, no gradient step, no eval): `TAU_PE = −0.0212645531` nats, `TAU_UTIL = −0.0026026107` (both medians, calibrated capture fraction 0.500; validated to reproduce in audit). Capture replay is exact E3c E4 semantics deferred over the 8 write events; a test-only `novelty_replay` mode is **bitwise equal** to E3c `capture-learned` (w2/tau max abs diff 0.0, bank bitwise, same counts). Fast diagnostics: raw PE collapses 9.02 → 2.28 nats as expected while `pe_rel` stays O(0.3 nats); realised capture density at eval **PE 0.616** (4.93/ep; train mean 0.535, first 0.438 → last 0.609 — the frozen train-init median threshold drifts up as the value prior sharpens; reported, never re-tuned), **utility 0.500** (4.0/ep), **random 0.500** exactly; `cap_decay` 0.992, `cap_tag_norm` 0.043–0.050, `slow_w2_norm` 0.071–0.073; controls `wrong_value` 11.87–12.13%, `noisy_key` 12.74–12.82%, `mask_key` 11.47%, `shuffled_memory` 13.06–13.28%, `random_write` 13.04–13.09%, `no_write` 11.87–12.79%, `gateoff` same; key separation preserved (`write_key_pair_cos` 0.637–0.646, `bank_key_pair_cos` 0.0000–0.0013, `read_s_max` 0.9998–0.9999). **Mechanistic reading (pre-registered falsification):** with the E3c/E4 cascade the intermediate tag **accumulates across non-captured writes and flushes at the next capture**, so half-density gating changes *when/with what weighting* the tag is transferred, not *which* items are stored — all three half-density arms still reach `slow_only` 87–89% (vs 93–94% at full density), far above the 25% floor. Consequently fast descriptive specificity is small: PE − random = **+1.73 pp** (cluster CI [+0.34, +3.08], McNemar p=0.00197, Holm 0.00394 → cleared at fast but **confounded** by PE's higher realised density 0.616 vs 0.500); utility − random = **+1.22 pp** (CI [−0.12, +2.54], Holm 0.0268 → not cleared). E-A/E-B at fast (descriptive only; endpoints read at mid): PE vs read-only E3c boundary 99.66% = −0.59 pp (CI [−0.88, −0.29], NI bootstrap p 0.00025 → inside −2 pp margin), `slow_only` 89.09% vs matched 11.40% = +77.69 pp; utility −1.20 / +77.17 pp; random −1.44 / +75.95 pp. **Honest notes:** the inherited retention guard flags **all three new arms unhealthy at fast** (`true` 99.07/98.46/98.22% vs `fast_only` 100.00%, −0.93/−1.54/−1.78 pp, exact McNemar p<0.05; E3c boundary was also flagged at fast −0.34 pp) — the non-zero unit-amplitude slow readout slightly perturbs the fast logits; if it persists at mid the pre-registered reading is `BOTH_CLEARED_RETENTION_GUARD_UNHEALTHY`, not `PE_CAPTURE_SEPARATION_SUPPORTED`; no rule changed. Efficiency: added params 280,106 (+0 vs E3/E3c; dense 787,984); analytic added FLOPs/token base 32,000 (capture 440 with 4 expected captures) + signal PE 98,328 (fp32 head at 8 key positions), utility 48, random 0 → total 13,894,424 / 13,796,144 / 13,796,096 vs dense 16,254,464; peak VRAM 321.9 MiB (E3c 321.9–322.0, dense 635.8); train 30.3/30.8/30.4 s vs E3c 22.8–27.2 s (deferred 8-event replay loop + snapshot stacking dominates); transient per-write snapshot 8,224 floats/episode. Audit: 0 train/dev overlap over the full mid prefix (39,064 vs 512), probe at chance, frozen v1 sha unchanged, E3 + E3b + E3c parent hashes and all 20 read-only reference evals verified (sha256 + expected accuracies), calibration reproduced, gradient-path audit passes all 3 arms (`slow_term_engram_nonzero=[]`, slow-only vs out_detach grads identical on every tensor, readout `requires_grad=False`), capture bank invariance (bank bitwise unchanged and == E3c capture-off; w2/tag/e no autograd), init bitwise equal to the E3 engram arm, replay equivalence bitwise, PE-isolation/random-mask/per-arm-count signal audits pass; 26 CPU tests. Exploratory mid (4,883×4,096 = 20,000,768 tokens × 3 arms, isolated snapshot, `EXPLORATORY_MID_NOT_PREREGISTERED`) **prepared but NOT run**: `dist/e3d_rental_bundle.tgz` sha256 `ad9253a284bdb3fd3bfe32eec377207167bf9891356e6b2483f27add77de5a38` (3.7 MB; validated in an unpacked copy: refs ok 20 evals, audit ok, 26 tests OK, `snapshot-mid` writes the manifest; `bash rental_e3d_run.sh --budget mid --device cuda`, resumable 250-step checkpoints, `snapshot-mid` before training); no rental spend by the worker, no local mid, no push/subagents.
- **6L/8k objective repair — NTP-only vs episode-loss-weight ablation pre-registered (4 × 280M arms), local build/tests/audit + short non-evidential smoke + validated rental bundle ready; full arms NOT run locally**: the full 280M 6L/8k pilot was NULL (p0/p0b/p1/p2 all 11–12/232 `recall_far`) and its language baseline was confounded — parent `p0` `lm_block` BPB **2.09935** / val NLL **5.288773** vs the earlier 8k 13.87M `rental_8k` val BPB **1.388** (147.5M NTP-only tokens). Parent steps used `loss = CE_ntp` (mean over 2,048 NTP targets = 140M NTP tokens total, batch 4,096 tok/step) `+ 1.0·CE_ep` (mean over ≤ 6 scored gold tokens/step → ~341× per-token weight). Isolated module `plastic_8k_obj.py` (frozen `plastic_8k.py` untouched; unchanged 6L `p0` skeleton 13,870,848 params, frozen `windows.json`/`episodes.npz`, seed 20261224, frozen 8k ruler `013f9f75d411f01f`) pre-registers **4 matched arms, 68,359 steps × 4,096 tokens = 279,998,464 tokens each**, AdamW lr 5e-4→5e-5 (warmup 500): `obj-ntp-only` (pure NTP 4,096 targets/step = 280M NTP tokens: the 8 frozen NTP windows + 8 contiguous 256-token chunks derived from the 2 frozen 1,024-token episode anchors, raw unmasked), `obj-ep-0.0` / `obj-ep-0.01` / `obj-ep-0.1` (parent 50/50 NTP+episode token mix, `loss = CE_ntp + λ_ep·CE_ep`, λ_ep ∈ {0, 0.01, 0.1}; episode forward kept at λ=0 with exactly zero episode gradient); parent `p0` λ_ep = 1.0 is a read-only archived reference (eval/val JSONs sha256- and value-verified). Endpoints: language health (`lm_block` BPB bands FULL_RECOVERY ≤ 1.55 / PARTIAL ≤ 1.85 / NO > 1.85 + paired 29-book block-bootstrap CI vs parent p0; val NLL/BPB; target range 1.39–1.45 reported with the honest caveat that `rental_8k`'s 1.388 is a different val grid), frozen-ruler families vs parent p0 (`cloze_open`, `cloze_mc`, `recall_far` primary 232, `recall_near`; paired book/task CIs + exact McNemar, Holm m=4 per family), episode diagnostics (train `ce_ep`/`ep_tok_acc`/`ep_span_acc` + eval-only 128-episode probe: 64 long / 64 short, `train.bin` only, 0 overlap with training anchors, unigram reference), efficiency (params/tok/s/step s/peak VRAM), and a pre-registered decision rule (adopt recovered+episode-learned objective; investigate implementation/lr/batch if `obj-ntp-only` also ~2.09; record trade-off + propose sum-CE/token-count normalization if downweighting kills episode learning). Local verification: **14 CPU tests pass**; exact objective checks (parent equivalence at λ=1.0 loss/CE/all-gradient diff **0.0**; λ linearity ≤ 4.4e-7; zero episode gradient at λ=0 max grad diff **0.0**; episode gradient flow at λ=0.1 max grad diff 0.147; `obj-ntp-only` vs manual 16-window NTP CE diff **0.0**); tiny CPU sanity loss decrease all 4 arms (9.01→8.57 / 9.01→8.58 / 9.10→8.67 / 9.91→9.47); audit **leakage 0** (0/546,872 NTP input windows, 0/136,718 episode streams, 0/683,590 boundary violations; probe overlap 0; stricter diagnostic: 4/546,872 frozen parent NTP windows touch a dev 16-shingle at the final next-token target token — recorded with steps/spans, shared by all arms, 4 target tokens of 280M); **short non-evidential GPU smoke** (60 steps × 4,096 = 245,760 tokens/arm, RTX 3050 4 GB, ~16 s: losses 9.04→6.53 / 9.05→6.58 / 9.13→6.61 / 9.90→7.10, all decreasing; median step 0.055–0.063 s; peak VRAM 971 MB ntp-only vs 643–646 MB 50/50 arms; `plastic_8k_obj_smoke.{json,md}`). Validated rental bundle `dist/obj_rental_bundle.tgz` sha256 `3d1a0575c06a251fe996cde1ccca3274e4ae84751f47915c5d8be4eae1c5dedd` (+ `dist/obj_rental_bundle_manifest.json`; 28 files, 76.6 MB; re-extracted: every hash + frozen ruler sha + parent reference sha ok, and refs + audit/leakage 0 + 14 tests + 2-step CPU smoke re-run inside the extracted bundle) with `rental_obj_run.sh` (resumable 1,000-step checkpoints; refs → audit → train+val ×4 → eval ×4 → probe-eval ×4 → summarize; full arms ≈ 15–25 min/arm on a rented RTX 4090, not run; no rental spend, no push, no subagents; parents/frozen suites/checkpoints untouched; full results recorded only after the rental) (`plastic_8k_obj.py`, protocol `plastic_8k_obj_protocol.md`, `configs/plastic_8k_obj.json`, `local_plastic_8k_obj_run.sh`, `rental_obj_run.sh`, `build_obj_rental_bundle.py`, tests `tests/test_plastic_8k_obj.py`, card `t_14581379`; parent card `t_b68d52d0`).
- **E3c capture-gated engram consolidation — fast gate PASSED (`LEARNABLE_RUN_MID`); fast: isolated unit-amplitude slow readout + E4-style tag/capture transfer gives fast engram `true` 99.66% (within the pre-registered −2 pp non-inferiority margin vs E3b detach 100.00%) AND `slow_only` consolidation 93.48% vs matched-extra-token 11.40% (capture-learned 99.88% / 94.26%; capture-off control 100.00% / 11.45% with `w2` bitwise zero) — exploratory mid (20M) prepared as a validated rental bundle (not yet run)** (`plastic_8k_2l_e3c.py`, protocol `plastic_8k_2l_e3c_protocol.md`, `configs/plastic_8k_2l_e3c.json`, `local_plastic_8k_2l_e3c_run.sh`, `rental_e3c_run.sh`, `build_e3c_rental_bundle.sh`, `dist/e3c_rental_bundle.tgz`, results `plastic_8k_2l_e3c_results_fast.{json,md}`, card `t_c4f1e540`; parents E3 `t_ae000ebd` / E3b `t_ec1f5139` reused read-only; parents untouched, no text data, local fast only). Diagnosis from E3b mid: `slow_only_matched` reached 98.66% (detach) / 97.97% (frozen-fast), so the consolidated slow adapter was intact; the slow readout amplitude (`slow_r_norm` ≈ 0.001 vs fast `read_r_norm` ≈ 1.000) was the broken piece. E3c keeps the E3 fast engram bank/taskbed/stream/init/params/budgets identical, adds **0 params** (7,066,922, +280,106), and replaces E3's inner replay with: (1) an isolated, amplitude-calibrated slow readout `r_slow = gate.detach() * normalize((q.detach() @ W1) @ w2) * 1.0`, `out = F.linear(r_fast, W_out) + F.linear(r_slow, W_out.detach())` (slow-term CE reaches **zero** parameters; `slow_scale` unused); (2) an E4 tag/capture cascade in the rank-16 slow basis (`tau_e=4`, window `W=256`, `tau_slow=4096`, soft-threshold `kappa=4`, `theta=0.25`, `eta_e=eta_capture=1.0`): write events deposit eligibility `e` → intermediate tag `tau` → at the capture event `w2 <- w2*exp(-dt/tau_slow) + eta_capture*S_t*tau_now` (tag consumed; detached; no inner SGD, no replay CE). Variants: `e3c-capture-slow` (PRIMARY; boundary capture at the write-phase→read-phase episode boundary, first token of chunk 1, global pos 256; all 8 writes at pos 2..16 in-window, decay 0.37–0.39), `e3c-capture-learned` (SECONDARY; endogenous `S_t = 1[write_novelty_t >= 0.5]` per write event, no marker), `e3c-capture-off` (CONTROL; transfer ablated, `w2` bitwise zero). Fast (300×4,096 = 1,228,800 tokens, `FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE`, local RTX 3050, chunked ≤120 s): gate **PASSED** — `e3c-capture-slow` `true` **99.66%** (vs E3b detach 100.00%, −0.34 pp; non-inferiority CI lower −0.54 pp > −2 pp margin), `slow_only` **93.48%** vs E3 matched 11.40% (+82.08 pp), `fast_only` 100%, `slow_only_matched` 93.46%; `e3c-capture-learned` 99.88% / 94.26%; `e3c-capture-off` 100.00% / 11.45% (ablation ok: slow_only at chance, true = fast_only); controls for new arms `wrong_value` 12.01–12.11%, `noisy_key` 12.79–12.84%, `mask_key` 11.47%, `shuffled_memory` 13.18–13.21%, `random_write` 13.06–13.09%, `no_write` 11.91 / 12.26 / 11.45%, `gateoff` same as no_write; key separation preserved (`write_key_pair_cos` 0.668 / 0.661 / 0.665, `bank_key_pair_cos` 0.0011 / 0.0011 / 0.0008, `write_novelty` 0.996, `read_s_max` 0.9997); capture stats `cap_tag_norm` 0.056 / 0.032, `cap_decay` 0.392, `slow_w2_norm` 0.028 / 0.157 / 0; retention guard healthy for capture-learned/off, **flagged unhealthy for capture-slow at fast** (true 99.66% vs fast_only 100.00%: 14 queries, McNemar p=1.2e-4, −0.34 pp — inside the E-A margin but a significant tiny degradation under the inherited guard rule; recorded honestly). Efficiency: added params 280,106 (+0 vs E3/E3b; dense parent 787,984), added FLOPs/token 31,982 (capture cascade 422 replacing E3 replay 1,152; dense parent plastic 2,490,368, ratio 0.0128), peak VRAM 321.9–322.0 MiB (dense 635.8), train 24.8 / 27.2 / 22.8 s (dense 21.0 s), cascade state 2,048 + `w2` 1,024 floats/episode. Audit: 0 train/dev overlap over the full mid prefix, probe at chance, frozen v1 sha unchanged, 14 read-only E3/E3b reference evals verified (sha256 + expected accuracies), gradient-path audit (`slow_term_engram_nonzero = []`, slow-only vs out_detach gradients identical on every tensor, readout tensor `requires_grad=False`), capture bank invariance (keys/vals/occ/util bitwise unchanged in-episode and bitwise equal to capture-off; `w2`/tag state no autograd), init bitwise equal to E3 engram arm; 23 CPU tests. Co-primary endpoints (Holm m=2, read only at the exploratory mid): E-A `true` non-inferior to read-only E3b mid `e3b-replay-detach` (100.00%) with −2 pp margin (bootstrap + CI rule); E-B `slow_only` vs read-only E3 `e3-engram-matched` (12.60%) with ≥25% floor; falsification rules pre-registered. Exploratory mid (4,883×4,096 = 20,000,768 tokens × 3 arms, isolated snapshot, `EXPLORATORY_MID_NOT_PREREGISTERED`) is **prepared but NOT run**: `dist/e3c_rental_bundle.tgz` sha256 `8cafd1c46a92db755cde33b6d3351dc91d00ad3b8c84459dea2b25bd2d5ced2d` (module sha `145decf0443e76c4e303adcdb1d0d362f6b1218fed643ea0bb1247adcf06a5cb`; validated in an unpacked copy: refs + audit + 23 tests pass; `rental_e3c_run.sh --budget mid --device cuda`, resumable 250-step checkpoints, `snapshot-mid` before training); no rental spend by the worker, no local mid, no push/subagents.
- **E3b stabilize engram replay — fast gate PASSED; exploratory mid (20M, rented RTX 4090) reading `HARM_REMOVED_CONSOLIDATION_LOST`: detach/freeze restores fast `true` delivery (100.00% vs E3 85.52%, +14.48 pp, Holm p≈0) and key separation but removes the E3 `slow_only` consolidation gain (detach 12.52% / frozen-fast 12.89% vs matched 12.60%, ns; signal 14.89% formally cleared but below the 25% floor)** (`plastic_8k_2l_e3b.py`, protocol `plastic_8k_2l_e3b_protocol.md`, `configs/plastic_8k_2l_e3b.json`, `local_plastic_8k_2l_e3b_run.sh`, `rental_e3b_run.sh`, `build_e3b_rental_bundle.sh`, `dist/e3b_rental_bundle.tgz`, results `plastic_8k_2l_e3b_results_{fast,mid}.{json,md}`, card `t_ec1f5139`; parent card E3 `t_ae000ebd`; parents untouched, no text data, local fast + rented RTX 4090 mid). E3's inner replay (`_replay`) was already detached (targets detached, only per-episode `w2` updated; bank keys/vals/occ/util bitwise unchanged), so the only slow→fast path is the outer forward readout term in the joint CE; E3b isolates it with 3 zero-parameter variants over the identical E3 taskbed/stream/init/params/budgets (7,066,922 params, +280,106): `e3b-replay-detach` (PRIMARY; stop-grad `q` and `gate` in the slow readout → slow-term CE gradient reaches only `slow_scale` + shared `w_out.weight`), `e3b-replay-frozen-fast` (SECONDARY; same + stop-grad `w_out` for the slow term → only `slow_scale`), `e3b-replay-signal` (SECONDARY; E3 joint coupling + training-only separation anchor `L_sep = mean ReLU(cos(kd_i, kd_j))` on dense pre-top-k write keys, +6,256 analytic FLOPs/token, eval CE only). Fast (300 steps × 4,096 = 1,228,800 tokens, `FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE`, local RTX 3050): gate **PASSED** → `LEARNABLE_RUN_MID` — all three new arms `true` **100.00%** (nll 0.191/0.194/0.162) vs plain `2l-p0` 11.50% / dense `2l-p1` 11.38%; controls shuffled 13.16%, random_write 13.06%, no_write 11.5–12.2%, noisy 12.89%, mask 11.47%, wrong_value 12.08%; `slow_only` at floor at fast (12.43 / 11.94 / 11.52%, same as E3's fast replay ref 12.18%), `slow_only_matched` 97.80 / 98.34 / 90.53%; retention guards healthy; new `write_key_pair_cos` 0.683 / 0.650 / 0.0004 (signal anchor collapses dense write-key cosine). Audit 0 train/dev overlap over the full mid prefix, probe at chance, frozen v1 sha unchanged, E3 parent module/config/protocol sha + all 8 read-only E3 reference eval JSONs verified (sha256 + expected accuracies); gradient-path audit (exact, via identical-logit readout-cut backward pass) shows slow-term CE gradients bitwise zero on `w_k/ln_k/ln_v/w_v/cleanup/gate_mlp/tok_emb/backbone` for detach and frozen-fast, and reaching all fast-branch tensors for signal; `_replay` bank invariance verified; 19 CPU tests. Co-primary endpoints (Holm m=2, read only at mid): E-A `e3b-replay-detach` `true` vs E3 `e3-engram-replay` 85.52%; E-B `e3b-replay-detach` `slow_only` vs E3 `e3-engram-matched` 12.60% with ≥25% floor; falsification rules pre-registered. **Exploratory mid (4,883 steps × 4,096 = 20,000,768 tokens × 3 arms, isolated snapshot, `EXPLORATORY_MID_NOT_PREREGISTERED`) ran on the rented RTX 4090 (user-approved; bundle sha `1a5b5008…`, module sha `a8b5cec0…`, resumable 250-step checkpoints, `--device cuda`; copied back under gitignored `runs/plastic_8k_2l_e3b/exploratory_mid_snapshot/`, local `summarize --budget mid` reproduces the JSON reading; instance destroyed): reading **`HARM_REMOVED_CONSOLIDATION_LOST`** — E-A `e3b-replay-detach` `true` 100.00% vs E3 replay 85.52% = +14.48 pp (cluster CI [+13.89,+15.06], task CI [+13.40,+15.55], Holm p≈0) cleared informative (fast delivery restored); E-B `slow_only` 12.52% vs E3 matched 12.60% = −0.07 pp (CI [−0.59,+0.44], p=0.862) not cleared (consolidation lost). Secondary: `e3b-replay-frozen-fast` true 100.00% (+14.48 pp, cleared) / slow_only 12.89% (+0.29 pp, ns) → LOST; `e3b-replay-signal` true 100.00% (+14.48 pp, cleared) / slow_only 14.89% (+2.29 pp, Holm p≈0 but below the 25% floor) → AT_FLOOR. Controls for the new arms: wrong_value 12.08%, noisy_key 12.89%, mask_key 12.52%, shuffled 13.16%, random_write 13.06%, no_write 12.43–12.55%, gateoff same; fast_only 100%; slow_only_matched 98.66 / 97.97 / 47.31%; retention guards healthy. Detach/freeze restores key separation (`write_key_pair_cos` 0.120 / 0.143 / 3e-6, `bank_key_pair_cos` 0.0075 / 0.0094 / 0, `write_novelty` 0.981 / 0.975 / 1.000, `s_max` 0.988 / 0.983 / 0.986 vs E3 replay novelty 0.576, max_sim_pre 0.424, s_max 0.906): the coupled slow-term CE path through `q`+`gate` (+`w_out` for frozen-fast) is the shared cause of BOTH the E3 harm and the slow_only gain — severing it fixes delivery but kills consolidation (falsification clause recorded honestly). Mid efficiency: params 7,066,922 (+280,106), added FLOPs/token 32,712 (signal +6,256 training-only), train 190.7 / 180.0 / 167.6 s vs dense 275.5 s, peak VRAM 315.9 / 315.9 / 317.8 vs 631.8 MiB. Mid results `plastic_8k_2l_e3b_results_mid.{json,md}`; no 6L/rental growth without a new card.**
- **E4 tag-and-capture synaptic cascade — fast learnability gate PASSED; fast + exploratory-mid reading `TAG_CAPTURE_CASCADE_SUPPORTED`: genuine three-variable cascade (fast eligibility trace e → intermediate synaptic tag τ with capture window W=24 tokens → slow weight W_slow written ONLY at a `CAP_MARK` utility capture event, which consumes the tag) reaches 99.98% long-gap capture-gated recall (cap_A 100%, cap_B 99.95%) vs tag-only ablation 12.16% (chance; W stays exactly 0 → tags alone create no persistent memory), matched-capacity single-timescale control 49.66% (cap_A 8.74% vs cap_B 90.58% recency-biased; τ₁ sweep 16…4096 never exceeds ~50%), plain `2l-p0` 12.16% and dense parent `2l-p1` 12.16% at chance; all 4 Holm comparisons cleared as informative gains (+87.82 / +50.32 / +91.26 / +87.82 pp, Holm p≈0); controls at chance (no_capture 12.6%, shuffled 12.6%, random_write 12.8%, no_write 12.6%, noisy 12.1%, mask 13.7%); capture-window sweep W=8 97.9% … W=96 99.0%, capture-lag retention curve 100% ≤ lag 32 → 86.2% lag 64 → 29.6% lag 96 → chance ≥ lag 128 (tag-only 12.8% everywhere); efficiency honest: added params 247,338 vs E3 engram 280,106 vs dense parent 787,984, analytic added FLOPs/token 31,189 vs 2,490,368 dense parent, peak VRAM 375.7 vs 806.9 MiB dense, but **state 98,304 floats (393,216 B fp32) = 3× dense parent / 59× E3 active** and **wall-clock ~2.4× slower than dense parent** (28.6k vs 67.9k tok/s; tag bookkeeping cancels the analytic FLOP gain) → efficiency credited on params/FLOPs/VRAM only; 17 CPU tests, audit 0 train/dev overlap, no text data, frozen suites untouched, local only (no rent/push/subagents), single seed 20261224, synthetic symbolic task (not semantics), mid exploratory NOT pre-registered; pre-eval amendment: control τ₁ 128→512 (at 128 the single-timescale control could not train, CE stuck at ln 8; τ=128 still reported in sweep) (`plastic_8k_2l_e4.py`, protocol `tag_capture_cascade_protocol.md`, `configs/plastic_8k_2l_e4.json`, `local_plastic_8k_2l_e4_run.sh`, results `plastic_8k_2l_e4_results_{fast,mid}.{json,md}`, card `t_9ed5e777`; parent card E3 `t_ae000ebd`).
- **E3 engram-based two-system replay-consolidation loop — fast gate PASSED; mid: engram delivery +73 pp vs plain/dense parent (both at chance), slow-only replay consolidation above floor (30.0% vs 12.6% matched), but joint replay degrades fast content addressing vs matched-extra-token control (85.5% vs 100%, −14.5 pp) → pre-registered reading `HARM_REGRESSION`; efficiency wins on params/FLOPs/VRAM/state, wall-clock mixed** (`plastic_8k_2l_e3.py`, card `t_ae000ebd`; isolated add-on, parents untouched, local only, no text/frozen data): learnability-gated controlled associative-recall taskbed (512 tokens = 2 chunks of 256; 8 key→value pairs with single-token keys from 8 symbols / values from 8 symbols, fresh mapping per episode; 8 `[CUE,key,SENT]` queries in chunk 1 after a 241-token cross-boundary gap; chance 12.5%). **Mechanism:** fast sparse content-addressed engram bank (`N=32` slots; key `d_k=512`, top-k=16 softplus+L2 sparse code from token embedding, value `d_v=64` L2; content-triggered write at value tokens; novelty rule `s_max<0.5` → allocate first free/low-util slot else overwrite most similar; allocation stats logged) + content-addressed top-2 read with `K=3` cleanup readout, content-feature gate MLP `[s_max, margin, s_max·occupancy]` (not a scalar bias gate), readout via `W_out`; **slow system:** utility-weighted replay (`u = novelty`) of stored `(key,value)` engram codes with `R=2` inner SGD steps on a per-episode low-rank adapter (rank 16 over fixed basis; 1,024 floats/episode). Arms (2 new + 2 reused parent defs, from scratch, seed 20261224, same stream/loss/optimizer/budget): `e3-engram-replay` (7,066,922 params, +280,106), `e3-engram-matched` (same layer/params/compute but replay targets a fixed random mapping — matched-extra-token/no-content-replay control), plain `2l-p0` (6,786,816), dense fast-weight parent `2l-p1` (7,574,800). **Fast** (300 steps = 1.23M tokens, pre-registered smoke): gate **PASSED** — both engram arms `true` 100% (nll 0.186/0.161), `no_write` 11.8/11.5%, `mask_key` 11.5%, `shuffled_memory` 13.2%, `random_write` 13.1%, `noisy_key` 12.9%, `wrong_value` 12.1%, `gateoff` 11.8% (all at chance); plain 11.5% / dense parent 11.4% at chance; delivery cleared vs both (+88.5/+88.6 pp, Holm p≈0); pre-registered `slow_only` 12.2% vs 11.4% at floor (flagged by post-hoc floor guard) but post-hoc amplitude-matched `slow_only_matched` 80.9% vs 12.5% matched → consolidated direction decodable, amplitude was the bottleneck. **Exploratory mid** (4,883×4,096 = 20,000,768 tokens, isolated snapshot, NOT pre-registered; chunked ≤150 s/25 s cooling, GPU ≤79 °C): `2l-p0` 12.33% / `2l-p1` 12.08% (dense parent still at chance at 20M); `e3-engram-replay` `true` **85.52%** (nll 0.580) vs plain +73.19 pp [CI +72.09,+74.27] and dense parent +73.44 pp [CI +72.29,+74.54], Holm p≈0; controls 12.0–15.4% (shuffled 15.36%, noisy_key 15.09%, wrong_value 14.43%, random_write 12.70%, mask 12.52%, no_write 11.99%, gateoff 11.99%); `slow_only` **30.00%** vs matched `slow_only` 12.60% (+17.41 pp [CI +15.99,+18.77], Holm p≈0; amplitude-matched 35.25% vs 12.52%); **but** matched control `true` = **100.00%** (nll 0.101) vs replay arm 85.52% → primary comparison 4 −14.48 pp [CI −15.06,−13.89], Holm p≈0, above floor → literal reading **`HARM_REGRESSION`**. Mechanistic: replay gradients through the shared sparse key encoder reduce key separation (write_novelty 0.576 vs 0.979; 16.6% overwrites, 6.7/32 active slots, s_max 0.906 vs 0.991), whereas the matched arm's slow direction is orthogonal (`slow_dir_r_cos` 0.007) and `slow_scale` shrank to 0.042 → 100%. Narrow retention guard healthy (A true = A fast_only; no_write/mask ≤25%; true > shuffled). **Efficiency:** added params 280,106 vs 787,984 (2.81× fewer), added FLOPs/token 32,712 vs 2,490,368 (76× fewer; total 13.80M vs 16.25M), active state 640 fast + 1,024 slow floats vs 32,768 dense-parent state, peak VRAM 321 MiB vs 632 MiB (plain 299), train time mid 233 s (85.8k tok/s) vs dense 275 s (72.6k) / matched 282 s (70.9k); fast wall-clock was ~10% slower than dense parent → **honest**: params/FLOPs/VRAM/state gain, no robust wall-clock win. 16 CPU tests; audit 0 train/dev overlap, probe at chance, frozen v1 sha unchanged, no text data. Fix candidates (follow-up): stop-grad/separate decoder for slow path, amplitude normalization, key-separation anchor, cross-episode shared-structure consolidation. Results `plastic_8k_2l_e3_results_{fast,mid}.{json,md}`, protocol `engram_replay_consolidation_protocol.md`, `configs/plastic_8k_2l_e3.json`, `local_plastic_8k_2l_e3_run.sh`.
- **E2c in-model associative recall bridge — at chance at fast and exploratory mid; E2 synthetic untouched, E2 parked** (`plastic_8k_2l_e2c.py`, card `t_7da4e6d9`): E2 key geometry (d512/d256 k-WTA16) inside the 2L/8k plastic network on a 2-chunk associative bridge (gap 311 filler tokens): fast 300 steps all 5 arms at the value-marginal floor (full 0.41%, top-1 5.86%, CE 2.777 = ln 16, controls identical). Exploratory mid stopped early for GPU heat: `2l-p1` 4,883/4,883 CE 2.774, `2l-p0-wide` 4,883/4,883 CE 2.773, `2l-p1-e2-d512k16` 3,600/4,883 CE 2.777 (resume checkpoint step 3,500 preserved) → recorded early-stopped at chance/uninformative, not a geometry verdict; diagnostic showed within-chunk cue is learnable (top-1 26.6% at 300 steps) while cross-chunk plastic recall does not emerge at these budgets.

**Latest additions (2026-12-24):**
- **E2b sparse key geometry (d_k 512, k-WTA 16) in the 2L/8k plastic language pilot — exploratory mid at the `recall_far` floor → uninformative (not evidence against E2)** (`plastic_8k_2l_e2.py`,
  card `t_f70a94e0`): ports the E2 winning bio key geometry (d_k 64→512, k-WTA 32→16, k/d 0.03125;
  dv 64, 4 heads, parent `FastWeightLayer` math unchanged) into the 2L/8k language pilot (literal
  masked-recall episodes + NTP, frozen 8k dev ruler v1, primary `recall_far`), with `d_k=256,k=16`
  secondary and a **parameter-matched plain control** `2l-p0-wide` (d_ff 3841, 10,327,296 = d512
  −16 params) plus reused parent refs `2l-p0`/`2l-p0b`/`2l-p1`. Fast 300-step smoke (1.23M tokens,
  non-evidential): all new arms `recall_far` 0/232 floor, no-harm, reading `AT_FLOOR_OR_UNINFORMATIVE`.
  **Exploratory mid** (4,883×4,096 = 20,000,768 tokens, isolated snapshot, NOT pre-registered):
  `2l-p1-e2-d512k16` 0/232, matched parent `2l-p1` 0/232, plain `2l-p0-wide` 2/232 (0.86%) on
  `recall_far`; `cloze_mc` 32.8% d512 / 36.2% p1 (−3.45 pp, ns, no harm) / 35.1% p0-wide;
  `lm_block` BPB 2.3550 / 2.3596 / 2.3018; val NLL 5.8335 / 5.8565 / 5.8688. Primary comparisons
  (Holm m=2) not cleared (`d512 − p1` +0.00 pp p=1; `d512 − p0-wide` −0.86 pp Holm 1) → parent at
  0/232 means the endpoint is at the floor (Holm m=2 MDE ≥ 7 net discordant gains = 3.02 pp) →
  **`AT_FLOOR_OR_UNINFORMATIVE`, NOT evidence against E2**; do not port to 6L, not an E3
  candidate. Plug-ins: `gateoff`/`randomwrite` hurt NLL/BPB (writes used) but `stateoff` slightly
  improves NLL/BPB in both arms (within-chunk plasticity used, carried cross-chunk state not yet
  useful); post-hoc gate-selectivity probe (116 `recall_far` tasks × true/wrong_book/shuffled/
  random_ids, 29-book CIs) shows **no content selectivity** in either arm. 14 CPU tests; leakage
  0 hits fast 0/2,400+0/600, mid 0/39,064+0/9,766; local only, no rent/push/full; results
  `plastic_8k_2l_e2_results_{fast,mid}.{json,md}` + `plastic_8k_2l_e2_gate_selectivity_results_mid.md`.
- **E2 pattern separation / completion testbed — SUPPORTED (synthetic, deterministic, CPU only)** (`pattern_separation_completion.py`,
  card `t_dfc29030`): controlled associative-memory testbed (binary 1024-d stored patterns, 32 active;
  overlap rungs ρ∈{0,0.1,0.2,0.4} via a shared core; partial cue = mask 0/25/50% of the active bits;
  capacity N∈{8…256}; 5 worlds, seed 20261224; fixed random projections, no training; 7 encoder configs
  = 4 conditions + 3 controls; 27 CPU tests). **Current k-WTA(32/64) keys have pairwise code cosine 0.496
  at ρ=0 (distinct contexts) — at the 0.484 pigeonhole floor for any 32-of-64 code — and 0.653 at ρ=0.4,
  vs 0.070/0.229 (`sparse_highd_256_16`) and 0.039/0.169 (`sparse_highd_512_16`).** Operating point
  (ρ=0.4, mask 0.25, N=32, 160 paired probes): completion full-pattern exact **0.0%** for k-WTA(32/64) vs
  **11.2%** (256/16), **41.2%** (512/16, winner), **18.1%** (generic Δ-rule d=64) — all Holm m=3 p≤8e-6
  cleared; raw-readout top-1 53.8% vs 97.5/98.8/73.8%. The K=3 iterative cleanup readout **helps only
  `sparse_highd_512_16`** (28.1%→41.2%, +13.1 pp, Holm p=2e-4) and is neutral elsewhere. Controls
  (shuffled cue / wrong memory / no memory / random codes) at chance; capacity curves (256/16 ρ=0,m=0:
  1.0 up to N=64, 0.38@128; 512/16: 1.0 to N=64, 0.99@128, 0.63@256; current 0.0 everywhere);
  dual-trace diagnostic (parent λ_f=.9/λ_s=.99 weights wipe the oldest quartile: Q1 0.00 vs 0.38 static
  for 256/16). **Port (pre-registered gate)**: winner geometry (d_k=512, k-WTA 16) swapped into the 2L/8k
  E1 bio fill arm (`oracle-2l-p1-e2-d512k16`, 10.33M vs 7.57M params, backbone init bitwise equal) →
  **fast 300-step port is at the floor** (dev oracle 9/348 = 2.6% vs none 5/348; P3 not cleared, Holm
  p=.375; ruler v1 no harm) → gate `AT_FLOOR`, no mid run, **honest uninformative port**.
- **E1 oracle-memory ceiling — exploratory mid POSITIVE, fast smoke null** (`oracle_memory_ceiling.py`,
  card `t_d0b7cb05`): the unchanged 2L/8k models were asked to copy a target span (1–3 tokens)
  supplied **directly in context** (`A [KEY] slot [QUERY] A [ANS] -> T`; markers 149–152 absent
  from train.bin and the 29 dev books; ctx 256), trained on an oracle-copy + NTP 50/50 token mix
  (4,096 tok/step; deterministic 39,128-episode train plan from `train.bin` only + 64 probe
  episodes; 348 held-out dev examples from the 29 dev books; 0/156,512 leakage hits; 15 tests).
  **Fast 300-step smoke** (1.23M tokens, `FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE`):
  `oracle-2l-p0` 9/348 oracle vs 6/348 wrong_book/none and `oracle-2l-p1` 6/348 vs 7/7
  (`ORACLE_MEMORY_NOT_USABLE`), `oracle-2l-p1-replace` 13/348 (all `L=1`) `ORACLE_MEMORY_PARTIAL`.
  **Exploratory mid** (4,883 steps = 20,000,768 tokens, isolated snapshot,
  `EXPLORATORY_MID_NOT_PREREGISTERED`): **all 3 arms `ORACLE_MEMORY_USABLE`** — oracle
  span-exact **330/348 (94.8%)** `p0`, **333/348 (95.7%)** `p1`, **329/348 (94.5%)** `p1-replace`
  vs **0/348** wrong_book, **0/348** none and **0/232** `L≥2` shuffled (Holm m=3 p≈0; cluster CI
  lower ≥ 89.2 pp; `L=1` 98–99%, `L=2` 94–97%, `L=3` 90–92%); train-domain probe 0% → 0.95–0.98
  while controls stay 0.0. **Reading: the 2L backbone can exploit directly supplied memory → the
  earlier 2L `recall_far` failure (0–1/232 at mid) is memory delivery/selectivity, not backbone
  incapacity.** Gates open (η tail 0.286–0.296) but `gateoff`/`gate1`/`randomwrite` change
  dev-oracle top-1 by ≤1 task and `stateoff` is identical → the copy is attention-driven, not
  plastic-state-driven; bio fill ≈ plain (95.7% vs 94.8%). Frozen ruler v1: **no harm**; all
  arms better than parent mid baseline (BPB 1.893–1.918 vs 2.311–2.356; `cloze_mc` 47–51% vs
  31–36%; `recall_far` 11–12/232 vs 0–1/232 — secondary, exploratory). Single seed 20261224;
  exact-copy ceiling, not semantics; E2/E3 follow.
- **8k from-scratch plastic-pathway pilot built + bundled** (`plastic_8k.py`, commit `d16a932`):
  frozen 8k dev ruler (696 tasks / 29 held-out books, sha `013f9f75…`), 4 core arms (`p0`
  13.87M, `p0b` 14.64M, `p1` excitatory-glutamatergic fast-weight 14.66M, `p2` generic
  fast-weight ablation; 280M tokens each, literal masked-recall episodes) + `dist/plastic_8k.tgz`;
  leakage 0; 450 tests pass; **local full-budget 280M-token runs completed for `p0` and `p0b`**
  (chunked locally 02:20–08:11; frozen-ruler eval: `cloze_mc` 79/174 and 85/174, `recall_far`
  11/232 and 12/232, `cloze_open` 1/174, `lm_block` BPB 2.099 / 2.093; val BPB 2.059 / 2.056;
  results in `_archive/local_snapshots/plastic_8k_20261224/`). `p1` was stopped mid-run at
  step 36,900/68,359 (resumable checkpoint preserved there); `p2` not run; extension and rental
  runs still pending.
- **Three extension bundles built & smoke-tested** (local only; commits `2257c80`, `8907c92`,
  `c9ef6e3`): async/delayed plasticity (chunk-commit C=64 vs sync, chunkwise-parallel
  equivalence <1e-5, VRAM/CUDA audit), architecture reform (`p1_hybrid_replace`,
  `p1_attn_min` + generic ablations at 14.66M), and episode/objective reform (literal /
  paraphrase / role-binding-abstract / random train-only plans; frozen 8k dev ruler v2 = v1 +
  `recall_para` 232 + `recall_role` 174 = 1,102 tasks; `p1_mixed` vs `p1_literal_only`); all
  pending full runs.
- **2-layer minimal-cortex pilot built + fast/mid exploratory runs** (`plastic_8k_2l.py`,
  commit `385e8f5`): 6.59–7.57M, 6 arms (fill vs replace, p0/p0b/p1/p2); fast 300-step
  (1.23M tok) and exploratory **mid 20.0M-token** (4,883 steps, added only in the isolated
  snapshot, NOT pre-registered) runs on the RTX 3050. Non-evidential: all arms at/near floor
  on `recall_far` (0–8/232; best is generic `p2-replace` 8/232, p1 0–1/232), `cloze_open`
  0/174, `cloze_mc` 21–36%, `lm_block` BPB 2.30–2.63; `p1` fill harms BPB at mid (+0.040).
  Frozen dev v1/v2 untouched; full 140M-token 2L run not executed; no rental.
- **Gate-selectivity diagnostic**: post-hoc eval (`posthoc_gate_selectivity_2l.py`; 116
  `recall_far` tasks / 29 books; true vs wrong-book vs shuffled vs random-ids) shows learned
  gates are content-insensitive — Δ(true−wrong_book) ≤0.0013 per head (29-book cluster CIs
  include 0) at fast and mid; gates behave as learned per-head biases, not selective
  coincidence detectors. Fix under test: `plastic_8k_2l_gate.py` (commit `c38e171`) adds
  explicit query-memory cos/L2 gate features, a gate-only AdamW group (5×/10× LR, warmup 0,
  wd 0), and in-batch wrong-book/shuffled negatives (gate BCE + readout InfoNCE); fast rerun
  in progress.
- **Roadmap status (2026-12-25; evidence-based)**: #1 Backbone v2 done at 33.7M (GELU full-MHA
  best BPB 1.291), ctx512/60M deferred by the DO NOT SCALE decision; #2/#4 active — full 6L/8k
  280M plastic pilot NULL was an episode-loss objective confound; objective repair restored
  BPB 2.10→1.42–1.58 and frozen 8k ruler gains (cloze_mc +20.7–27.6 pp, recall_far +3.5–5.6 pp);
  from-scratch synthetic E3c capture-gated engram separation passes (99.93% fast / 91.21%
  slow-only vs matched 12.60%), E4 cascade 99.98%, E5 cross-episode schema 90.58% vs 12.50%,
  while E2d attractor, E3d signal specificity, E3b replay-detach, E5 sleep replay, E6
  bidir/replay-capture/metaplasticity and E7 gated-state mechanism are honest negatives; E8
  2L/8k language test (E3c recipe + λ_ep=0.01, full 140M) is the active next test, no 6L port yet;
  #3 LoRA bank/router prototype done, MoE-60M deferred; #5 STaR/task + verifier v3 readout done,
  meta-MAML null. Non-parameter #3 measurement done, #7 compression closed, #5 efficiency
  engineering-only, #6 continual paused, #2 data/training budget gated (T3/T4). Closed/eliminated:
  post-hoc frozen-cortex bolt-ons, dream/neuromod/hypnagogic controllers, prototype-compression
  follow-ups, MoE-60M pre-scale, meta-routing, synthetic early-fact showpieces. Full details below.

**Latest additions (2026-12-22):**
- **10× memory root + SpanStore**: 318,680 raw eps / 22.32 MB, 160,864 surprise-50 / 11.44 MB, 40 docs,
  0.75 MB SpanStore; 10× heldout midblock 598/600, long300 320/320, chained 39/40, false triggers 0/2000.
- **Gate v2 + learned bridge wired into chat**: 18-feature bridge (bridge∧gate-v2) NLL **1.963** vs 2.308
  gate-only, top-1 .653 vs .639, 0 unseen-val harm; single MetalCortex LoRA bank (base/sleep/task) + router +
  bridge + merged 10× root in `chat.py`.
- **Retention-safe episodic→LoRA distillation** (v6 tuned, last-2 rank-64): val Δ +.0014, heldout stored
  .4667→.4917, memory-active .0588→.0784 vs teacher .961; modest, not default-wired.
- **Memory-conditioned reading + selective attention prototypes**: Path 1/2 reading (with-note .592→.742
  in-dist, .733→.783 unseen paraphrase); distractor suppressor .458 vs .396 LoRA-only on hard multi-note;
  dopamine/cortisol/hypnagogic/subject-head/divided-attention/associative-search/hysteresis controllers
  (experimental; full numbers and negative results in roadmap below).
- **Parameter-free working-memory buffer + KV cache + benchmark** (`working_memory.py`, `working_memory_eval.py`,
  `working_memory_results.json`, `working_memory_tasks.jsonl`): bounded active note buffer (BM25 / recent / salient /
  decoy policies) + exact KV-cache forward for `CortexLMv2`; 60 synthetic planted-fact tasks across 6 held-out Gutenberg
  books disjoint from the 10× root and x10 splits (facts 300–700 tokens back; outside ctx256 60/60). Direct-prefix
  continuation: BM25 buffer top-1 **.717 (D) / .750 (E)** and NLL **.756 / .745** vs truncated ctx256 **.217 / 2.592**
  and no-note .20–.25 / 2.35–2.41; decoy/recent/salient controls .217–.25; retrieval gold-in-note **1.000**. By kind
  (D/E): single **.806**, hard-distractor **.833**, multi-hop .333/.500 (weak — honest). KV cache exact equivalence
  (max logit diff 1.81e-5, greedy match) but 0.93–0.99× greedy-microbenchmark (launch-bound at 33M/110 tokens); cache
  4.39 MB. Wired opt-in as `/own wm on|off|status|clear` in `chat.py`; 157 tests OK.
- **Reward/neuromod × working-memory buffer wired + tested** (`WorkingMemoryBuffer.feedback`, `working_memory_reward_eval.py`,
  `/own wm reward good|bad`): per-note utility eligibility trace + `MixedNeuromod` (dopamine/cortisol) coupling. Positive/negative
  feedback credits/debits the last retrieved notes and weights BM25/salient ranking; low accuracy raises cortisol / lowers effective
  dopamine → stricter cutoff + fewer active notes; static behavior is unchanged until the first feedback event (no-harm check).
  Synthetic ambiguous-retrieval feedback test: static **0.00**, reward-coupled **0.90** (first success ep 3, 2nd half 1.00),
  inverted-feedback control 0.00; neuromod schedule cortisol .15→1.0→0.0, cutoff .80→.98→.80. Chat reward flow smoke-tested
  (note injected, `credited_orders=[0]`, neuro state updated); **157 tests OK**.
- **Two-step/scratchpad readout for multi-hop** (`evidence_aligned_query`, `evidence_copy_index`; eval policies
  `bm25_scratchpad`, `bm25_scratchpad_copy`): alignment-only retargets the query prefix to the retrieved relation
  sentence (`Clara's map opens the` → `The map opens the`); multi-hop top-1 D **.333→.417**, E **.500→.500**, overall
  D .717→.733 / E .750→.750 (small NLL gain). Adding an **extractive copy/pointer** from the aligned evidence
  continuation solves the planted-fact benchmark **60/60** (single/hard/multihop all 1.0; NLL ~.0018; copy_used 1.0).
  Honest scope: this is verbatim copy from a synthetic evidence sentence, not model reasoning — an upper-bound readout
  scaffold that would need a learned copy head / paraphrase tests for real generality. 157 tests OK.
- **Learned copy/pointer head + harder multi-hop readout suite** (`copy_pointer_head.py`,
  `working_memory_hard_eval.py`, `working_memory_hard_results.json`, `working_memory_hard_tasks.jsonl`): 15-feature
  pointer reranker (409 params, listwise CE) trained on 144 tasks from 3 train books (8 train templates), validated on
  48 tasks from 1 book; tested on **216 tasks** from 6 unseen books with disjoint names/objects/places/phrases and
  unseen templates, including lure sentences where **all candidates appear in the note** with equal lexical overlap.
  Test top-1: rule exact copy **.667**, naive overlap heuristic **.542**, **learned pointer 1.000** (unseen single /
  paraphrase / lure single / lure multi / lure phrase / role-binding all 1.0); train/val 1.000; checkpoint
  `runs/metal_16k/copy_pointer_head.pt`. Honest scope: readout-level synthetic benchmark with evidence supplied; no
  cortex weights changed; feature-based alignment/copy reranker, not a token-level pointer over arbitrary text.
- **Pointer readout path + LM-level hard benchmark** (`WorkingMemoryBuffer.readout`, hybrid scores in
  `copy_pointer_head.py`, chat `/own wm pick <query> :: <a> | <b> ...`, `working_memory_lm_eval.py`,
  `working_memory_lm_results.json`): base 16k cortex on 216 unseen hard tasks gets **.2685** without a note and
  **.4306** with a note; learned pointer **1.0000**; hybrid LM+pointer alpha tuned on val selected **1.0 (pointer
  only)**, so hybrid = 1.0000. Chat smoke verified `/own wm pick` retrieved note and chose `village`.
- **Token-level span pointer (open-ended, no candidates)** (`span_pointer.py`, `span_pointer_eval.py`,
  `span_pointer_results.json`, `span_pointer_tasks.jsonl`): 18 token features + 674-param start/end MLP; 288 unseen
  test tasks from 6 unseen books with disjoint vocab/templates. Exact span: learned **.7917** vs fixed copy-length
  rules **.5625**; by kind: unseen single/phrase/number/lure **1.000**, negation **.4583**, deeper bridge chain
  **.2917** (honest remaining failures).
- **Learned gated in-cortex memory state at 8k** (`memory_state.py`, `memory_state_train.py`,
  `memory_state_results.json`, `runs/rental_8k/memory_state.pt`): **628,048 trainable params** (<1M) on frozen
  13.87M 8k CortexLM; >256-token stream where baseline last-256 window cannot see the early fact chunk. On 192
  unseen test tasks (unseen books/names/objects/template, shared answer tokens): **.9896** vs no-state **.2656**;
  train/val 1.000; zero-state wrapper equivalence 0.0, fast-vs-full wrapper 0.0. Honest scope: synthetic key-value
  recall, state written on fact chunk and carried through filler, shared answer vocab, low-rank vocab readout.
- **Reward/utility pointer feedback + pointer-teacher LoRA consolidation** (`working_memory_reward_pointer_eval.py`,
  `working_memory_consolidation.py`): reward utility separated clean (+1) vs noisy-label (−1) train tasks; reward
  weighted sample weighting added, but clean test 1.0 in both rounds (ceiling effect; noisy train 0.0). Pointer
  teacher traces (144 train successes) into last-2-layer rank-16 LoRA (98,304 params): two stronger runs rejected by
  the retention guard (val NLL +0.0118 / +0.0303); accepted 20-step replay-heavy run val NLL delta **−0.0005**,
  held-out test top-1 **.4306→.4306**, gold mean log-prob **−5.9219→−5.8593** (+0.0626); adapter saved
  `runs/metal_16k/pointer_teacher_lora.pt`. Honest scope: modest consolidation signal, no top-1 gain yet.
- **Real 16k cortex test of the learned memory state: NEGATIVE / NOT TRANSFERRED** (`working_memory_real_cortex.py`,
  `working_memory_real_cortex_results.json`, `runs/metal_16k/memory_state_16k.pt`): ported the gated bank to the
  frozen 33.69M 16k CortexLMv2 (857,244 params, fast/full wrapper diff 0.0). Synthetic >256 carry training stalled
  (train loss ~1.317 vs chance 1.386; test **.2262** vs no-state **.2083**, n=168). On held-out natural-text
  early-fact tasks (6 unseen books, 60 tasks, real early sentence + 250-token real filler with candidate tokens
  filtered out): LM last-256 **.4667**, LM external-note **.4000**, learned memory state **.1833**. So the 8k
  synthetic carry success did **not** transfer via the low-rank state readout to the real 16k cortex/natural text.
- **True memory-token bank on real 16k cortex: carry + natural-text gain** (`memory_tokens.py`,
  `working_memory_memory_token_bank.py`, `working_memory_memory_token_16k_results.json`,
  `working_memory_memory_token_natural_results.json`, `runs/metal_16k/memory_token_bank_16k_natural.pt`): K=8
  learned memory vectors written from chunk A are **prepended as embeddings to the query chunk** so frozen 16k
  self-attention reads them; **303,744 params**, no vocab readout head. Carry test **.9226** vs query-only **.2202**
  (n=168, synthetic-only training); training mixed with 90 natural-text train sentences (3 train books) gives carry
  key test **.9000** and **held-out natural-text early-fact .8000** vs LM truncated **.4667**, LM external-note
  **.4000**, prior low-rank state **.1833** (6 unseen test books, 60 tasks; natural train/test books disjoint;
  answer-place vocabulary shared/trained; generic query template; single natural-fact benchmark, not general QA).
- **Working memory status**: explicit parameter-free buffer + learned pointer readout + token-span pointer + 8k
  learned memory-state prototype + **true 16k memory-token bank with natural-text gain** exist; corrected 10× general
  cloze is still null, and natural QA/general semantics remain broader than this early-fact benchmark; architecture
  priority 4 **~55%** (consolidation ~50–60%, still short of general >256 language modeling). Corrected 10× general
  cloze remains null (`158/280`, p=1.0).

---

## 1. What is biologically inspired vs. modern-standard

| Layer | Implementation | Label | Scales by |
|---|---|---|---|
| Slow cortex | decoder-only transformer, pre-LN, tied embeddings, SDPA, learned positions, GELU MLP, BPE-8192, ctx 256, 13.87M params (`train_cortex.py`, `runs/rental_8k/best.pt`) | **modern standard DL** (bio only as loose inspiration) | more data/tokens, tokenizer 16k–32k, 35–60M+ params, ctx 512–1024, task SFT / rejection sampling |
| Fast episodic memory | SDR sparse keys (`k=64`, packed) + target tokens + doc provenance, one-shot writes (no gradients) (`live.py` `EpisodicMemory`, `cortex_v2.py` `OwnBrain`). **Active 16k store**: 15,936 episodes / 4 books = **1.136 MB** (surprise-50 per doc); **8k arm**: 8,237 episodes = **0.47 MB**; raw kept for ablation | **biologically inspired** (hippocampal fast memory, sparse codes, salience-gated retention) | more episodes, gated reads, summarised spans, ANN index |
| Semantic bridge | top-16 next-token transitions per BPE token from 5M train tokens (`cortex_v2.TokenBridgeStore`, 1.61 MB) | loosely inspired (semantic memory); implementation is standard statistics | sparse transition/prototype store for 16k–32k vocab |
| Sleep / consolidation | own-cortex LoRA sleep implemented (`sleep_cortex.py`): rank-8 LoRA on all 6 blocks' qkv/proj/fc1/fc2 = 294,912 params, replay + L2 anchor + old/new NLL guard with rollback; accepted adapter `runs/rental_8k/sleep_lora.pt`. GPT-2 arm LoRA sleep (`lora_sleep.py`, `sleep_pretrained.py`) remains | **biologically inspired** (systems consolidation, replay, forgetting guard) | more steps/books, richer replay, adapter into chat, scale ladder |
| Confidence / executive | calibrated 7-feature self-monitor (`confidence.py`, `confidence_model_8k.json`), global workspace (`workspace.py`), affect/drives (`affect.py`), self-talk (`two_halves.py`), propose→verify→select (`verifier.py`) | **biologically inspired** cognitive architecture, conventional implementation | gated memory reads, better verifiers, thinking-task training |
| Old core | Hebbian/Oja SNN hippocampus + Broca GRU (`bio_brain.py`, `continual.py`, `cortex.py`), word-500 arm | most biologically literal, separate arm | kept as historical/control arm, not the scale-up target |

---

## 2. Current measured state (2026-12-22)

### Data & tokenizers (`corpus_v2/`, `tokenize_v2.py`)
- 269 raw Gutenberg books → **261 clean books** (boilerplate stripped, 0 duplicate hashes; 190.1M chars):
  **train 232 (167.8M) / val 13 (8.2M) / stream 16 (14.1M)** whole-book splits.
- Byte-level BPE: **8k** vocab 8192, 3.705 chars/token, **49.22M train tokens** (2.35M val, 4.03M stream), round-trip exact;
  **4k** vocab 4096, 3.364 chars/token, 54.05M train tokens; **16k** vocab 16384, **4.036 chars/token**, 45.72M train tokens
  (2.18M val, 3.73M stream); **32k** vocab 32768, **4.244 chars/token**, 43.32M train tokens (2.08M val, 3.53M stream).
  Token `.bin` streams in `corpus_v2/v2_{4k,8k,16k,32k}/` (`tokenize_v2.py --vocabs 16384 32768`, 16k/32k done).

### Frozen benchmark v2 (`benchmark_v2.py`, `benchmark_v2_results.json`)
Protocol v2: BPB (bits/byte) primary; 200k val tokens; n-gram baselines fit on 5M train tokens; GPT-2 124M zero-shot reference on 300k bytes; streaming read 12k / test 1.5k with SDR memory (k=64, α=0.2, k=16, temp=0.08).

| Model / baseline | BPB | top-1 | Notes |
|---|---|---|---|
| Unigram (8k) | 2.707 | 6.36% | reference-only baseline |
| Bigram (8k) | 2.318 | 11.76% | 5M tokens fit |
| GPT-2 124M zero-shot | **1.275** | 32.5% | 9× more params; own tokenizer |
| **Own `rental_8k` (13.87M)** trainer val | **1.388** | 33.24% | fixed random windows, nll 3.5645 |
| Own `rental_8k` benchmark slice | **1.449** | 31.70% | 200k contiguous tokens, nll 3.7222 |
| **Own `abl_16k_fullkv_gelu_full` (33.69M)** trainer val | **1.291** | **33.89%** | **new best** · full-MHA+GELU · nll 3.6123 |
| Own `abl_16k_fullkv_gelu_full` benchmark slice | **1.363** | 31.78% | 200k contiguous tokens, nll 3.8128 |
| Own `rental_16k_35m` (33.70M baseline) trainer val | 1.293 | 33.66% | 373.6M tokens, nll 3.6186 |
| Own `rental_16k_35m` benchmark slice | 1.369 | 31.60% | 200k contiguous tokens, nll 3.8300 |

- `rental_8k`: d=384, 6 layers, 6 heads, d_ff 1536, ctx 256, V=8192, 13,870,848 params;
  trained **147.456M tokens (9,000 steps, ~3 epochs)** in **682.9 s = 215,915 tok/s** on a rented
  RTX 4090 48 GB (Vast.ai, $0.356/hr → **≈ $0.07 GPU cost**). Config `configs/rental_8k.json`;
  checkpoint `runs/rental_8k/best.pt` (159 MB incl. optimizer); logs `runs/rental_8k/train_log.jsonl`.
- Monotone val curve: BPB 2.097 @250 → 1.454 @4250 → 1.394 @8000 → **1.388 @9000**.
- Honest read: 8k (13.87M) is close to GPT-2-124M on top-1 and ~9–14% worse on the fair cross-tokenizer BPB metric;
  at **16k / 33.69M (full-MHA + GELU)**, trainer val is **BPB 1.291 / top-1 33.89%** vs GPT-2-124M zero-shot 1.275 / 32.5%
  (3.7× fewer params; BPB +0.016, top-1 +1.39 pt); benchmark slice is BPB 1.363 / top-1 31.78% vs GPT-2 1.275 / 32.5%
  (+6.9% BPB). GPT-2 is also a 2019 model; we are not claiming Qwen/DeepSeek parity.

### Scale run 1 — 16k / 33.70M (`configs/rental_16k_35m_vram.json`, `runs/rental_16k_35m_vram/`)
- Arch: d=512, 8 layers, 8 heads, d_ff 2048, ctx 256, V=16384, **33.70M params**; trained **373.555M tokens**
  (7,600 steps, batch 192 × accum 1, lr 5e-4 cosine) in **1,143.4 s = 326,704 tok/s** on RTX 4090 **24 GB**.
  bf16 autocast + fp32 master weights/optimizer; batch 192 measured at **20.5 GB VRAM, 98–99% util, ~346 W**
  (batch 256 OOM; 16×4 baseline used only 2.8 GB / 70% util at 255k tok/s — batch 192 gave +28% throughput).
  GPU cost ≈ $0.11 at $0.356/hr. Val BPB: 1.501@2k → 1.350@2.8k → 1.329@3.6k → **1.293@7.6k** (top-1 33.66%).
- Brain layer 16k (`migrate_cortex.py --tag 16k`, `compress_memory.py --tag 16k`): raw SDR store 31,872 eps / 2.23 MB
  (pg1023 streaming eval base 32.84% / 3.9162 → episodic 33.04% / 3.8068, dNLL −0.1094, recall 99.9%);
  **compressed active = proto_2048, 2,048 prototypes / 0.183 MB (12.2×), gated cloze 36.5%** (mem 40.0, unseen 30.6, used 83)
  — **prototype k-means flips positive at 16k** (raw gated 35.4%; surprise_25 33.3%). Semantic bridge 3.21 MB / val top-1 14.21%
  / 96.1% coverage; confidence ECE 0.0313, Brier 0.1492, AUROC 0.8379, acc 35.5%. Benchmark streaming: base 35.41% → episodic
  **35.88%** (dNLL −0.0461), recall 99.9%.
- Thinking eval 16k (`think_results_16k.json`): cloze base **33.3%** (8k: 30.2%) → gated **36.5%** (mem 40.0, unseen 30.6);
  order_perm 15.0%, sort_numbers 66.7%, arith_mcq 16.7%, open generation 0%.
- Sleep 16k (`sleep_cortex_results_16k.json`, adapter `runs/rental_16k_35m_vram/sleep_lora.pt`): A-only rejected (dNLL −0.0071
  below min_gain; rolled back); B replay guarded accepted: B tail **−0.0435**, A tail −0.0002, val **−0.0124**; no-replay
  unguarded forgot A +0.0337 and val +0.0455.
- Task SFT/STaR 16k (`task_sft_results_16k.json`, checkpoints `runs/task_sft_16k/`): arith_open greedy **0% → 33.3% SFT → 70.0%
  STaR** (pass@4 86.7%, sample 55.0%; STaR accepted 432/1600 = 27.0%); sort_numbers 66.7% → **100% SFT** → 86.7% STaR;
  arith_mcq 16.7% → 33.3% → 23.3%; val retention NLL 3.8795 → 5.7292 → 5.9058 (same general-text forgetting tradeoff).

### New best 16k backbone — full-MHA + GELU (`configs/abl_16k_fullkv_gelu_full.json`, `runs/abl_16k_fullkv_gelu_full/`)
- Arch: arch_v2 block = RMSNorm + RoPE + **full MHA (n_kv_heads=8)** + **GELU MLP (d_ff=2064)**, d=512, 8 layers, 8 heads,
  ctx 256, V=16384, **33,694,208 params**. Trained **373.555M tokens** (7,600 steps, batch 192 × 1, lr 5e-4 cosine) in
  **1,346.7 s = 277,392 tok/s** on a rented RTX 4090 48 GB (~20.2 GB VRAM, ~99% util).
- Trainer val: **NLL 3.6123 / BPB 1.291 / top-1 33.89%** — beats baseline 16k **3.6186 / 1.2935 / 33.66%** (−0.0025 BPB,
  +0.23 pt top-1). Monotone curve from log: 1.297@4800 → 1.294@5200 → 1.293@5600 → 1.291@7600.
- Frozen benchmark (`benchmark_v2_results_16k_gelu_full.json`): **BPB 1.363 / top-1 31.78% / nll 3.8128** vs baseline
  1.369 / 31.60% / 3.8300 — **wins both trainer val and frozen benchmark**. Streaming pg1023: 11,953 read → 11,953 eps;
  base 34.07% / 3.3003 → episodic 35.48% / 3.2709 (**+1.41 pt, dNLL −0.0293**), recall 99.9% (baseline streaming was
  35.88%; full suite re-run below).
- **Memory suite on the new backbone** (base weights; all artifacts under `cortex_v2/*_16k*`, baseline copies in `_archive/baseline16k_artifacts/`):
  * `migrate_cortex` (35 s): raw SDR **31,872 eps / 2.23 MB**; streaming eval base 32.06% / 3.9922 →
    episodic 31.86% / 3.8698 (**dNLL −0.1223**, recall 99.9%); gate **0.5195**; semantic bridge 3.21 MB /
    val top-1 14.21% / 96.1% coverage; confidence **ECE 0.0272 / Brier 0.1531 / AUROC 0.8205 / acc 35.2%**.
  * `compress_memory` (2m53): raw 2.23 MB → gated 36.5%; **surprise_50 wins: 1.15 MB (1.9×), gate 0.4929,
    gated cloze 37.5% (mem 38.3 / unseen 36.1, used 69)** — best gated cloze so far; prototypes negative again.
  * `think_eval` base (50 s): cloze **33.3% → gated 37.5%** (mem 38.3); order_perm 20.0%, sort 63.3%,
    arith_mcq 26.7%, open 0%.
  * `sleep_cortex` (89 s, fixed full LoRA **526,336 params**, 32 modules): A no-replay −0.0412;
    A→B no-replay **guard rejects/rolls back** (B −0.0605, A +0.0322, val +0.0246); A→B **replay+guard accepted:
    B −0.0627, A +0.0040, val −0.0282**. Adapter `runs/abl_16k_fullkv_gelu_full/sleep_lora.pt`.
  * `reencode_memory` through the fixed adapter: 15,936 eps / 1.136 MB, gate **0.5208**; live gated cloze
    **36.5%** (base 32.3 / unseen 38.9, used 73) — matches baseline-16k live 36.5% while the no-adapter base reaches 37.5%.
    Live adapted `think_eval`: order_perm 25.0%, sort 63.3%, arith_mcq 23.3%, open 0%.
  * `retention_sft` full LoRA r64+50% replay (**4,210,688 params**): base → SFT → STaR: arith_open greedy
    **0% → 6.7% → 30.0%** (pass@4 **0% → 23.3% → 63.3%**, sample 29.2%); sort **63.3% → 93.3% → 93.3%**;
    arith_mcq 26.7% → 43.3% → 40.0%; val NLL 3.8438 → 3.8694 → **3.8756 (+0.032 drift only)**.
    Adapters `runs/ret_lora64_replay_16k_gelu/{sft_lora.pt,star_lora.pt}`.
- **LoRA target bug fixed (`sleep_cortex.py`)**: the injector only wrapped `qkv` on arch_v2 blocks (131k sleep / 1.05M
  r64 params instead of 526k / 4.21M) because v2 names layers `o_proj` and `mlp.fc1/fc2`; now targets all block/MLP Linears
  (SwiGLU `mlp.w12/w_down` supported). Old buggy adapters/results kept as `*_qkvonly_bug.*`.
- **Chat wired (P40/P41)**: `chat.py` defaults to the GELU full-MHA base + re-encoded compressed memory + sleep LoRA
  (8k fallback if 16k artifacts are missing). `/own status` shows base/LoRA/memory/task state; `/own task [on|off|status|<prompt>]`
  auto-routes arithmetic/sorting prompts to the retention task adapter (`runs/ret_lora64_replay_16k_gelu/star_lora.pt`)
  with propose→verify (8 samples; prints verified/unverified); `/own sleep` tag inference fixed for 16k; **honest chat mode**
  (default): question prompts are answered extractively from stored books via `/own quote <query>` or via `/own ask` with
  citations, and abstain when no passage scores strongly; non-task chat says what the model can actually do instead of
  emitting raw gibberish. `/own mode raw` restores free-form continuation; `/own gen <prompt>` still does raw continuation.
  Smoke-tested (`/own quote Who wrote Bleak House?` → “BLEAK HOUSE by CHARLES DICKENS”; Esther Summerson quote; unknown
  question abstains; verified Maya=20; raw mode works).
- **Standalone retrieval/QA (P42/P43)**: `retrieval_qa.py` (`QuoteIndex.from_store/from_brain`, BM25 over sentence/header
  snippets from full `corpus_v2/stream/pg*.txt`, title/author/translator boosts, author-intent routing to the matched book's
  title page, optional SDR-memory document boost when a loaded `OwnBrain` is passed, abstention via coverage ≥ 0.6 + score ≥ 1.0; CLI:
  `python3.13 retrieval_qa.py "Who wrote Bleak House?"`). `eval_retrieval_qa.py` checks 20 positives (authors, translators,
  author-by-topic paraphrases, entities, passages) and 10 negative controls: **30/30 lexical, 30/30 hybrid**
  (`retrieval_qa_eval.json`). `chat.py` `/own quote`, `/own ask`, and honest-mode questions now call
  `QuoteIndex.search(brain=b, use_memory=True)`.
- **Systematic QA benchmark (P44)**: `build_qa_set.py` deterministically builds `qa_set.json` (seed 20261222,
  **163 items**: 11 author-metadata, 32 author-by-topic, 40 entity, 40 cloze, 20 absent-term negatives from
  unindexed books, 20 unindexed-book sentence negatives; 113 dev / 50 test; provenance spans + answer keywords).
  `eval_qa_set.py` reports overall, dev/test, and per-type results (answer = answered ∧ top-1 book ∧ answer keyword
  in quote). Main set: **163/163 lexical, 163/163 hybrid** (`qa_set_results.json`). An independent second-seed
  set (`qa_set_holdout.json`, seed 77777) also scores **163/163 lexical** (`qa_set_holdout_results.json`).
  Caveat: auto-generated templates/cloze guarantee lexical overlap with the source span, so this tests the extractive
  retriever on its intended family, not open-domain paraphrase/semantic QA; the primary set was also debugged during
  construction (possessive entities, stopword stemming, author-intent over-trigger).
- **Hard QA probes (P45)**: `build_qa_set.py --book-ids 1661,2465,5122,59892` builds `qa_set_unseen.json` on 4
  **unseen stream books** (Sherlock Holmes, Carmen, Trail of the Lonesome Pine, Changeling; seed 31337; negatives from the
  other books): **164/164 lexical** (`qa_set_unseen_results.json`). `build_paraphrase_set.py` builds `paraphrase_qa.json`:
  16 hand-authored stress items (9 author paraphrases, 2 passage paraphrases, 5 absent-book negatives).
  Document-level IDF-weighted author routing + Gutenberg boilerplate cleanup lifted paraphrase score **5/16 → 10/16**
  (6/9 author, 0/2 passage, 4/5 negatives abstain; `paraphrase_qa_results.json`). Remaining misses are semantic
  collisions (e.g., generic vocabulary matching the wrong book; orphan-boy negative matching Middlemarch) — evidence
  that deeper paraphrase QA needs embeddings or a trained span/QA readout, not more lexical rules.
- **Trained span readout prototype (P46)**: `train_span_readout.py` builds a 46,770-span memory from `QuoteIndex`
  snippets, pools frozen cortex `tok_emb` means (centered), and trains a two-tower MLP readout with a learned null/abstain
  vector on QA seeds 10101–10104 + 1,500 masked-sentence augmentation items; dev seed 10105 selects epochs/threshold.
  Dev-selected 50-epoch run (~108 s incl. eval): main **90/163 (55.2%)**, holdout **88/163 (54.0%)**, unseen books
  **64/164 (39.0%)**, paraphrase **2/16 (12.5%)**; 30-epoch run: 81/163, 77/163, 71/164, 4/16. Lexical `QuoteIndex`
  reference remains 100%/100%/100%/10/16. Result: negative/weak prototype — trained readout over frozen mean token
  embeddings helps some template QA but does not beat lexical search and overfits stored-book vocabulary; next needs
  contextual span encoders/cross-attention or richer supervision, not just more epochs.
- **Root fixes: key coverage + sharp exact recall + pruning study (P47)**: `read_tokens` stored only `blk[:-1]` keys
  (255/block), leaving block-boundary targets with no memory key; now stores every prefix position including the
  boundary target (7,967 eps/doc raw; re-encoded active store 15,936 eps / 1.136 MB, gate 0.5208, gated cloze 36.5%
  unchanged). `OwnBrain.generate_text`/`ask` now let exact episodic matches (max sim ≥ 0.97) override the cortical
  guess: 16-token continuation from a stored prefix goes **0.38 → 16/16 exact** (raw store) and crossing a block
  boundary **0.12 → 13/16** (context >256 still truncates/misaligns). Pruning study at equal 50% budget (1.136 MB):
  surprise-50 has mean contiguous run **1.9** keys and 0% of positions in runs ≥16; span-window pruning gives
  mean run **124.5** (100% in runs ≥16) and lifts sharp recall exact 1/64→10/64 (top-1 .127→.215), but trades
  gated cloze: surprise-50 **36.5%**, span64 34.4%, span32 35.4%, span16 35.4%, raw (2.23 MB) 33.3%.
  Active store stays surprise-50 (best cloze); `cortex_v2/episodic_memory_16k_span64.pt` saved as optional
  contiguous-span channel (`span_prune_results.json`, `window_prune_results.json`).
- **Dual-channel episodic memory (P48)**: `OwnBrain(..., exact_memory_path=...)` loads optional second channel;
  `generate_text` checks exact matches first and copies them, falling back to the gated surprise-50 gist mix;
  `read_tokens` writes both channels; gated cloze path stays on primary (unchanged 36.5%). Chat wires
  `episodic_memory_16k_sleepraw.pt` (31,868 eps, 2.235 MB) as exact verbatim channel alongside active compressed
  store (1.135 MB): stored-prefix 16-token continuation **0.31 → 1.00 exact**, random 16-token recall
  **top-1 .127 → .295, exact 1/64 → 16/64**; optional span64 exact channel gives .188 / 8/64 (total 2.27 MB vs 3.37 MB).
  Primary gist store still highest cloze; dual_raw chosen for chat verbatim recall (`dual_memory_results.json`).
- **10× memory root (P49)**: `configs/memory_x10_books.json` selects 40 books (4 active + 12 other stream + 24
  medium train books); `scale_memory_x10.py` encodes 40 × 7,968 tokens in resumable chunks (6–29 s each, under the
  3-min cap): **318,680 raw episodes / 22.32 MB**, **160,864 surprise-50 episodes / 11.44 MB**. Gate 0.5607;
  **legacy 96-task cloze is contaminated/in-store and is not 10× quality evidence** (gated 35.4% vs 36.5% at 1×:
  memory-books 30.0%, "unseen" 44.4% — every item is from a book in the 40-book store; base 31/96, gated 34/96,
  LOBO 32/96). Corrected split/harness: `configs/x10_eval_splits.json`, `build_eval_x10.py`, `eval_x10.py`.
  Gate 0.5607 saturates with 160k keys (pos .631 vs neg .591, AUC .63 vs .78 at 1×; val_use .895 at TPR85);
  margin38 primary (see `eval_x10_gate.py` and provisional `memory_gate_16k_x10_compressed_v2.json`). Legacy
  `memory_x10_results.json` / `x10_gate_results.json` are ad-hoc/legacy-labeled; stores are gitignored local artifacts.

### Migrated brain layer for `rental_8k` (`migrate_cortex.py --tag 8k`)
- **Episodic store**: raw `cortex_v2/episodic_memory_8k.pt` = 31,872 SDR episodes / 4 stream books, 2.14 MB;
  active compressed `cortex_v2/episodic_memory_8k_compressed.pt` = **8,237 episodes (top 25% surprise per doc), 0.47 MB**
  (compact v3: int16 vals/doc ids, uint8 surprise; 4.5× smaller). Raw migration streaming eval: base 29.41% / 3.9098 →
  episodic 30.78% / 3.8184 (+1.37 pt, dNLL −0.0914), sharp recall 100%. Benchmark-v2 streaming (12k read): 29.99% → 30.92%
  (+0.94 pt) but dNLL +0.0635 at fixed α=0.2 (protocol v2 left ungated).
- **Memory compression** (`compress_memory.py` → `memory_compression_results.json`, `cortex_v2/compressed/`): evaluated
  on cloze_mc n=96 with each store's sentence-prefix TPR-85% gate: raw 2.14 MB → gated **34.4%** (38.3 mem / 27.8 unseen);
  compact 1.73 MB → 34.4%; **surprise_25 0.47 MB → 36.5% (40.0 mem / 30.6 unseen, 4.5× smaller, chosen active)**;
  surprise_50 0.88 MB → 36.5%; surprise_10 0.25 MB → 34.4%; surprise_5 0.18 MB → 32.3%. Prototype k-means stores
  (proto_512..4096: 0.04–0.30 MB) were a **negative result** — low self-recall (20–35%) and no consistent gain.
  Dropping low-surprise episodes reduces interference (ungated raw 32.3% → surprise_25 35.4%). After the sleep LoRA
  adapter is active, `reencode_memory.py` re-reads the 4 stream books through the adapted cortex (7,936 eps / 0.457 MB,
  `memory_reencode_results.json`; pre-sleep store archived as `episodic_memory_8k_compressed_base.pt`), restoring live
  gated cloze from 35.4% to **36.5%** with the adapter active (gate recalibrated 0.5303; docs preserved: 4).
- **Semantic bridge** `cortex_v2/semantic_store_8k.pt`: 1.61 MB, 5M tokens, val top-1 13.57%, 97.6% token coverage.
- **Confidence** `cortex_v2/confidence_model_8k.json`: 4,080 positions, **ECE 0.0222 / Brier 0.1559 / AUROC 0.8082**.
- **Memory gate** (`cortex_v2/memory_gate_8k_compressed.json` / `memory_gate_8k.json`): read gate on mean nearest-neighbour
  similarity over ≤64 hidden states, calibrated by `migrate_cortex.py` / `compress_memory.py` on independent
  **sentence-prefix prompts** (stream vs val) with a recall-oriented rule: threshold = 15th percentile of in-store prompt
  scores (TPR≈85%). Active re-encoded compressed store: **threshold 0.5303** (adapter-aligned); pre-sleep base store gate ~0.525;
  raw store: 0.601. Live `OwnBrain`/chat/`verifier` use gated memory reads; `benchmark_v2` streaming protocol is left ungated (frozen v2).
- Migration runtime ~9 s locally. `cortex_v2/migration_meta_8k.json` holds all metrics + runtime self-test;
  `migrate_cortex.py` now auto-calibrates the memory gate for future checkpoints; `compress_memory.py` compresses and
  picks the active store.

### Chat wiring (`chat.py`)
- `/own` arm is **active by default** for the 16k GELU cortex `runs/abl_16k_fullkv_gelu_full/best.pt` + active re-encoded store (8k `runs/rental_8k/best.pt` is fallback only; `--no-own` disables):
  normal free-form chat and `/ask` use the own cortex; `/own off` returns to hippocampus+Broca / GPT-2 arms.
- Commands: `/own [status|on|off|read <N|path> [max_tokens]|recall <cue>|gen <prompt>|ask <question>|quote <query>|mode [honest|raw]|task [on|off|status|<prompt>]|sem <token_id> [k]|sleep [N|path] [steps]]`; `OwnCortex` auto-loads sibling `sleep_lora.pt`.
- `/own` sessions load **benchmark stores read-only**; `/save`, `/own read`, and dirty exit persist a separate writable session store under `cortex_v2/user_memory/` (with its own manifest/exact sidecars). They never rewrite the benchmark gist/gate artifacts; read-only `/own status` + exit is a no-op.
- `/ask` prints sources/URLs, top-1 prob, entropy, best sim, **calibrated P(correct)**; `/own ask` is extractive quote search, `/own recall` labels exact/gist/fallback steps.
- Own-only helpers: `/own quote <query>` (active-brain quote index), `/own mode [honest|raw]`, `/own task [on|off|status|<prompt>]`; `/own read` indexes stream books 0–15 or an explicit file path into the session store.
- Exact-memory caveat (V2-R01/R04): the `exact` flag means an SDR key match ≥ `exact_thresh` (not block-aligned verbatim text). `read_tokens` block=256 writes a 256-token block as 255 rows; full blocks give `n-1` rows, final short blocks drop their last token (e.g. 600 tokens→599 rows, 257→256, 256→255). Observed mid-block SDR collisions: 6/24, 12/24, 19/24 at len 100/128/200 — no "context-stable exact recall" claim until SpanStore passes. Provenance keys on `store_content_sha256` (content digest); the per-save file sha changes with the generation token.
- Caveat: 13.9M-cortex generation is locally fluent English but not globally coherent; `/ask` answers are not yet reliable.

### Thinking evaluation v1 (`tasks_v1.py`, `verifier.py`, `think_eval.py`, `think_results.json`)
236 verifiable tasks from held-out stream books + synthetic (cloze MCQ/open, sentence ordering, number sorting, arithmetic MCQ/open).

| Task | Base | + SDR memory (raw→compressed, gated) | Chance |
|---|---|---|---|
| Cloze MCQ (96) | 30.2% | 34.4% → **36.5%** | 25% |
| — books in memory (60) | 30.0% | 38.3% → **40.0%** | 25% |
| — unseen books (36) | 30.6% | 27.8% → **30.6%** (no penalty) | 25% |
| Sentence ordering, 24 permutations (20) | **10.0%** | — | 4.2% |
| Sort 4 numbers (30) | **60.0%** | — | 25% |
| Arithmetic MCQ (30) | 36.7% | — | 25% |
| Open cloze / arithmetic generation, greedy / pass@8 (K=8) | 0% greedy; pass@8 0–3.3% | — | — |

Read: memory helps **only when the text is actually in the store**; the sentence-prefix gate + surprise-25% compressed
store lifts gated cloze to **36.5%** (base 30.2%, +6.3 pt; memory books 40.0% = +10 pt; unseen 30.6% = base, zero
penalty) at **0.47 MB** (4.5× smaller than raw). Likelihood-as-critic search works on ordering/sorting; symbolic/open
generation is at the floor for a 13.9M next-token cortex — no test-time thinking gain yet.
With the sleep LoRA adapter auto-loaded (`think_eval.py` default), the pre-sleep store scored 35.4% gated (the adapter
shifted memory keys); after **re-encoding the store under the adapted cortex** (`reencode_memory.py`, 7,936 eps / 0.457 MB,
gate 0.5303) the live system is back at **36.5% gated** (base 30.2%; mem books 38.3, unseen 33.3; `--no-lora` base-model
ablation 36.5% with mem 40.0 / unseen 30.6).

### Own-cortex sleep consolidation (`sleep_cortex.py`, `sleep_cortex_results.json`)
Held-out stream books **A=pg1661, B=pg2147**; train on first 6,000 tokens of a book, evaluate the held-out next 1,020 tokens; retention = previous-book tail + 2,048-token val slice. Rank-8 LoRA (alpha 16, 294,912 params ≈ 2.1% of base) on `qkv/proj/fc1/fc2` of all 6 blocks; lr 1e-4, 40 steps, batch 4, L2 anchor 1e-3; guard accepts iff new-tail `dNLL ≤ −0.01` and retention `dNLL ≤ +0.02` (rollback otherwise).

Base: A tail nll 3.5790 / top1 31.57%; B tail 4.2452 / 25.29%; val 3.7181 / 33.14%.

| Mode | New-tail dNLL (dtop1) | Old retention | Guard result |
|---|---|---|---|
| A, no replay | **−0.0226** (+0.49 pt) | val +0.0119 | accepted |
| A → B, no replay, unguarded | B **−0.0513** (+0.19 pt) | A tail **+0.0335**, val +0.0198 | would fail; shows forgetting |
| A → B, no replay, guarded | B −0.0513 | A tail +0.0335 | **rejected, rolled back** |
| A → B, replay 25% (A_train+val) + guard | B **−0.0393** (+0.29 pt) | A tail +0.0119, val **−0.0151** | **accepted**, adapter saved |

Findings: replay cuts forgetting of A by ~3× (+0.0335 → +0.0119) while keeping a real new-book gain (−0.0393) and even improving general val (−0.0151); the guard blocks unreplayed sleep that would hurt old memory; saved adapter (`runs/rental_8k/sleep_lora.pt`, 1.2 MB) reloads and reproduces B tail nll 4.2021 vs base 4.2452 (A 3.5683 vs 3.5790).

**Multi-cycle sleep** (`sleep_cycles.py`, `sleep_cycles_results.json`): books **pg2465 → pg3296 → pg5122** sequentially from a fresh base + zero LoRA, replay 25% from a growing buffer of previous books + val, guard on new tail and every previously slept book's tail + val. Guarded replay accepted 2/3 — cycle 2 was **rolled back** (new tail −0.0666 but pg2465 tail +0.0348 > tol 0.02). Final vs base: **val −0.0262, pg2465 −0.0115, pg5122 −0.0438, pg3296 +0.0056**; adapter `runs/rental_8k/sleep_lora_multicycle.pt` (reload verified). Unguarded no-replay ablation final: val **+0.0247**, pg2465 **+0.0182**, pg3296 −0.0255, pg5122 −0.0421 — old books/val drift negative without replay/guard. Active chat adapter remains `runs/rental_8k/sleep_lora.pt`; multi-cycle adapter saved separately.

**Wired live**: `OwnCortex` auto-loads a sibling `sleep_lora.pt` (base params 13.87M + LoRA 294,912 shown separately); `/own status` displays `lora: loaded (<path>; <mode>)`. `/own sleep [book N | path] [steps]` (default book 4, 40 steps) trains on the first 6,000 tokens, replay 25% val, lr 1e-4, guard (−0.01 new / +0.02 val), saves on accept (previous adapter backed up to `sleep_lora_prev.pt`), rolls back on reject. Verified in chat: `/own sleep 6 40` on pg2465 → new-tail nll 3.5900 → 3.5396 (**−0.0504**), top1 32.2 → 32.3%, val 3.7149 → 3.6889 (**−0.0260**), accepted & saved. Fast-memory keys were encoded by the pre-sleep cortex; `reencode_memory.py` now rebuilds the compressed store under the adapted cortex and recovers live gated cloze to 36.5% (see above). Still to do: longer multi-cycle runs at scale, richer replay buffers, and choosing/switching adapters deliberately.

### Task SFT + rejection sampling (STaR) (`task_sft.py`, `task_sft_results.json`)
Full fine-tune of a copy of the base cortex (no sleep adapter; base `best.pt` untouched) on fresh synthetic word-arithmetic
and number-sorting tasks, response-only loss: **300 steps, batch 32, lr 2e-4** (~8.5 s on the 3050), then one **STaR** round
from 200 fresh prompts × K=8 samples at T=0.8, keeping verifier-correct samples (**190/1600 = 11.9% accepted**), 120 steps
lr 5e-5 on accepted + 60% synthetic replay. Evaluated on the frozen `think_tasks_v1` held-out suite:

| Task | Base | SFT | STaR |
|---|---|---|---|
| arith_open greedy | 0.0% | 3.3% | **36.7%** |
| arith_open pass@4 | 3.3% | 33.3% | **70.0%** |
| arith_open sample acc | 0.8% | 10.8% | **30.8%** |
| sort_numbers (MCQ) | 60.0% | **100%** | 96.7% |
| arith_mcq | 36.7% | 20.0% | 33.3% |
| val retention NLL (2040 tok) | 3.7181 | 4.4378 | 4.5538 |

Read: verifier-filtered self-training is the big unlock (**+33.4 pt greedy arith over SFT, +36.7 pt over base**; sorting
solved by SFT); cost: general val NLL regresses 3.72 → 4.55 (task fine-tune forgets general language) — fixed by the
retention path below. Checkpoints: `runs/task_sft/sft.pt`, `runs/task_sft/star.pt`.

### Retention fix for task SFT/STaR (`retention_sft.py`, `retention_*_8k.json`, `retention_lora64_replay_16k.json`)
Full fine-tune without retention forgot general text badly (8k val NLL 3.718 → 4.554, +0.836; 16k 3.880 → 5.906, +2.026).
Evaluated modes/knobs on the same frozen suite (8k unless noted; val NLL = 2,040-token retention slice, base 8k 3.7181/33.14%,
base 16k 3.8795/31.23%):

| Variant | Val NLL SFT → STaR | STaR arith greedy / pass@4 | Sort | Arith MCQ |
|---|---|---|---|---|
| Full FT, no replay (old) | 4.438 → 4.554 (+0.836) | 36.7% / 70.0% | 96.7% | 33.3% |
| Full + replay 30% | 3.886 → 3.894 (+0.176) | 23.3% / 46.7% | 96.7% | 33.3% |
| Full + replay 50% | 3.848 → 3.849 (+0.131) | 26.7% / 50.0% | 93.3% | 46.7% |
| Full + replay 50% + KL 0.2 | 3.830 → **3.834 (+0.116)** | 20.0% / 56.7% | 100% | 36.7% |
| LoRA r16 only | 3.844 → 3.865 (+0.146) | 10.0% / 23.3% | 83.3% | 36.7% |
| LoRA r32 + replay 50% | 3.727 → 3.733 (+0.015) | 10.0% / 20.0% | 90.0% | 43.3% |
| **LoRA r64 + replay 50% (8k)** | 3.739 → **3.744 (+0.026)** | 20.0% / **56.7%** | 90.0% | 36.7% |
| **LoRA r64 + replay 50% (16k)** | 3.915 → **3.917 (+0.037)** | **36.7% / 60.0%** | 86.7% | 26.7% |
| Full FT no replay (16k, old) | 5.729 → 5.906 (+2.026) | 70.0% / 86.7% | 86.7% | 23.3% |

**Fix**: task SFT/STaR on **LoRA rank-64 adapters (alpha 128) with 50% corpus replay** (`--steps 450 --lr 5e-4`,
`--star-steps 150 --star-lr 1e-4`). Forgetting drops **~54× at 16k** (+2.026 → +0.037 NLL, top-1 31.23 → 31.81%),
while keeping strong task gains (16k STaR arith greedy **36.7% / pass@4 60%**, sort 86.7%; 8k 20% / 56.7%). Full + replay
50% remains the option if you want higher 8k greedy (26.7%) at +0.13 NLL drift; KL 0.2 adds a bit more retention.
Adapters saved separately (`runs/ret_lora64_replay_16k/{sft_lora.pt,star_lora.pt}`, `runs/ret_lora64_replay_8k/*`);
base weights unchanged. Future task SFT should use `retention_sft.py`, not full-FT `task_sft.py`.

### Architecture roadmap — biology × metal (prototype in progress)
Rule: biology where it buys compression, adaptivity and continual learning (sparse codes, one-shot memory, gating, replay,
sleep); modern GPU "metal" mechanics everywhere throughput/reliability matter (tensor cores, bf16/fp8, FlashAttention, MoE /
batched GEMMs, KV caches). Avoid unstructured sparsity/spiking that fights tensor cores.

Priority order:
1. **Backbone v2 (metal)**: RoPE instead of learned positions (context 512→1024), RMSNorm, SwiGLU, GQA, FlashAttention/fused
   SDPA, paged/quantized KV cache, torch.compile/Triton kernels. Target 35M and 60M rungs; cheap to ablate at 8k.
2. **Memory as an attention module, not a logit blend**: retrieval cross-attention layer in the middle of the stack
   (top-k compressed memory spans → memory tokens/keys, per-layer gated cross-attention), **learned gate** MLP on
   max-sim/margin/entropy/agreement, hybrid exact-salient + prototype store, auto re-encode after sleep. Should improve
   multi-token/open QA, not just single-token cloze.
3. **Sparse conditional compute (GPU-native)**: top-2-of-4/8 MoE FFN with shared expert + load balancing at 60M+; first,
   a **LoRA expert bank + router** (sleep/task/domain adapters selected by context) — retention by construction.
4. **Working memory + consolidation**: parameter-free buffer + KV cache done (`working_memory.py`, see benchmark below);
   next learned linear-attention/gated recurrent state or memory-token bank for in-model >256 context;
   distill episodic retrieval successes into LoRA sleep adapters (episodic→cortical consolidation) with replay/guard.
5. **System-2 control loop**: propose→verify→select wired into generation, STaR on verifiable tasks with retention
   (LoRA r64 + 50% replay), scratchpad traces; optional meta-learned routing/plasticity.
Not doing: fine-grained spiking, unstructured pruning, averaging independent runs, more memory compression before the
attention-level read path, 60M training without retention and memory re-encoding.

**Roadmap status (2026-12-25; evidence-based):**
- **#1 Backbone v2 — done at 33.7M** (GELU full-MHA + RoPE + RMSNorm best: BPB 1.291 / top-1 33.89%); ctx512 and
  60M parked by the DO NOT SCALE decision (T1–T4 triggers).
- **#2 Memory as attention module — frozen-cortex bolt-ons closed; active route is integrated from-scratch
  engram/capture on the 2L/8k minimal-cortex testbed → E8 language test.** Evidence this cycle: E1 oracle ceiling
  94.5–95.7% vs 0% wrong-book/none (backbone can use supplied memory; delivery/selectivity is the bottleneck);
  E2 synthetic sparse separation/completion win (cos 0.039 vs 0.496; completion 41.2% vs 0%), language ports at
  floor/parked; **full 6L/8k 280M plastic pilot NULL** (p0/p0b/p1/p2 all 11–12/232 recall_far; p1−p0 +0.43 pp,
  CI [−0.86,+1.72], Holm p=1) **but the parent objective was confounded** (`CE_ntp + 1.0·CE_ep` ≈341× per-token
  episode weight; BPB 2.09 vs 1.39 earlier); **objective repair** (`obj-ntp-only` 1.419, `obj-ep-0.0` 1.472,
  `obj-ep-0.01` 1.475, `obj-ep-0.1` 1.581 BPB; cloze_mc +20.7–27.6 pp, recall_far +3.5–5.6 pp, recall_near
  +8.1–17.2 pp, episodes learned) confirms the confound and gives the repaired objective; **E3c engram capture
  separation SUPPORTED** (boundary capture-slow true 99.93% / slow_only 91.21% vs matched 12.60%; novelty capture
  99.68% / 93.26%; capture-off 100% / 12.43%; 0 new params, 280K added params vs 788K dense, 31,982 vs 2.49M
  added FLOPs/token, 316 vs 632 MiB); E4 tag-and-capture cascade 99.98% vs 49.66% single-timescale / 12.16%
  tag-only; E5 cross-episode persistent slow store + schema consistency **supported** (90.58% vs 12.50%
  slow_only_prior; early assimilation 100% vs 33.5%), explicit sleep replay **neutral/negative**; E3d capture
  signal specificity **negative** (PE/utility/random; boundary/novelty best); E6 bidirectional feedback,
  capture-on-replay and metaplasticity **all negative** vs E3c boundary; E7 working-memory state
  **capacity-not-state-mechanism** (gated = param-matched wide +0.00 pp; gateoff still 100%; state carries gap).
  **Next: E8 2L/8k language test of E3c capture + repaired objective (λ_ep=0.01), full 140M arms on cheaper GPU;
  no 6L/8k port until E8 reads.** No positive on the frozen v1/v2 semantics suites yet (only frozen 8k dev ruler).
- **#3 Sparse conditional compute — LoRA expert bank/router prototype positive and wired in chat**; MoE-60M deferred
  until scaling reopens.
- **#4 Working memory + consolidation — external buffer + KV cache done; learned in-model >256 state still unsolved
  in language.** E3c capture-gated slow readout is the first clean fast-delivery/slow-consolidation separation
  (91.21% slow_only, zero replay gradient into fast keys); E5 shows cross-episode persistent schema consolidation
  (90.58% vs 12.50%) without needing sleep replay; E7 finds state capacity (100% near/far vs ~12% parents) but no
  support for the gated low-rank state rule (param-matched wide ties; gateoff still 100%). Language/6L validation
  is the open next step (E8).
- **#5 System-2 control — retention-safe STaR/task experts done; verifier v3 representation readout gave a first
  v1-clearing readout gain** (16/144 open, replicated untuned v2 25/432, but v2 MC regression); meta-MAML readout
  null; full propose→verify loop not wired.
- **Non-parameter roadmap**: **#1 memory useful = active front**; #2 data/training budget gated (T3 ≥37M-token
  data/teacher pilot, T4 BPB slope); **#3 measurement done** (frozen v1/v2, audit, two-test stats convention, 8k dev
  ruler v1/v2); #4 task/post-training done; #5 inference efficiency closed as engineering; #6 continual learning
  paused; **#7 structured compression closed**; #8 System-2 mostly paused except verifier/abstention.
- **Eliminated / do not re-open without new evidence**: post-hoc frozen-cortex memory/readout bolt-ons (verifier
  remains a diagnostic/readout, not a memory module); dream/neuromod/hypnagogic/cortisol/subject-head/
  divided-attention controllers; prototype/summary compression; MoE-60M pre-scale; meta-learned routing/plasticity;
  synthetic early-fact/share-vocab showpieces as headline evidence; **iterative attractor completion readout
  (E2d negative)**; **capture-signal specificity (PE/utility) as a driver over boundary/novelty (E3d)**;
  **replay-gradient consolidation into the fast store (E3/E3b)**; **explicit sleep replay/homeostasis as a
  retention booster (E5 neutral/negative)**; **bidirectional slow→fast feedback, capture-on-replay and
  metaplasticity (E6 negative)**; **gated low-rank working-memory state as a mechanism (E7 capacity-not-state;
  generic state capacity works, the gate rule does not)**.
- **Proposed exploratory data-axis probes (not run)**: orthographic/glyph-shape token side information (render the 8k
  vocab across fonts → tiny CNN → fuse embedding; morphology/rare-token/context-use hypothesis) and a
  text-diversity mixture; both need pre-registration and 0-leakage audits.

Prototype status (local 8k, RTX 3050, <3 min runs):
- **Backbone v2 — verified gain + speed-optimized** (`arch_v2.py`, `proto_arch_v2.py`, `verify_arch_v2.py`,
  `verify_arch_v2_ms_opt.json`, `verify_arch_v2_long_opt.json`): parameter-matched 13.88M block (RMSNorm+RoPE+SwiGLU+GQA,
  n_kv_heads=3, d_ff=1168) vs 13.87M baseline, same data order/optimizer/LR, BF16, fixed 64×256-token val windows:
  * **Multi-seed (3 seeds × 300 steps / 1.23M tokens)**: 3/3 wins; paired ΔBPB **−0.1033 ± 0.0012 (−4.72% ± 0.06%)**,
    top-1 **+3.79 ± 0.31 pt**; baseline BPB 2.188–2.194 vs v2 2.083–2.091.
  * **Longer run (seed 1337, 1,000 steps / 4.10M tokens)**: baseline BPB **1.9626** / top-1 17.61% vs v2 **1.8334** /
    top-1 21.05% → **ΔBPB −0.1292 (−6.58%), top-1 +3.44 pt**; v2 ahead at every eval (200/400/600/800/1000:
    2.124 vs 2.212, 1.973 vs 2.103, 1.888 vs 2.024, 1.842 vs 1.973, 1.833 vs 1.963); gain grows with tokens.
  * **Speed**: after optimization (native `F.rms_norm`, GQA SDPA `enable_gqa=True`, fused qkv + SwiGLU gate/up GEMMs)
    v2 does **60.0k vs 70.4k tok/s baseline (−14.8%)**, improved from −30% before. `torch.compile` unavailable locally
    (no Triton on Windows); fused kernels would close the rest. All local runs <3 min on the 3050.
  * **Trainer integration**: `train_cortex.py` now has `build_model(cfg)` / `load_checkpoint` selecting
    `arch_v2.CortexLMv2` when `cfg["arch"] == "v2"`; full-budget config ready: **`configs/rental_16k_35m_v2.json`**
    (33.76M params, d512 L8 H8 KV4 d_ff1552, V=16384, ctx256, batch192×1, 7,600 steps = 373.6M tokens, lr 5e-4,
    output `runs/rental_16k_35m_v2`).
  * **Component ablations (P36/P38) at 16k/33.7M, 196.6M tokens (4.3 epochs), batch160×4800 steps** (single-job 4090):
    | Variant | Params | Val NLL | BPB | Top-1 | Notes |
    |---|---|---|---|---|---|
    | baseline (matched tokens) | 33.70M | ~3.65 | ~1.319 | ~32.4% | from full-run log @step4000 |
    | v2 GQA4 (matched tokens) | 33.76M | ~3.66 | ~1.319 | ~32.4% | from full-run log @step4000 |
    | full-MHA (KV8, d_ff1376) SwiGLU ref | 33.69M | 3.6544 | 1.306 | 33.17% | clears baseline/v2 by ~0.013 BPB |
    | + dropout 0.1 | 33.69M | 3.6420 | 1.302 | 33.09% | small BPB gain, top-1 slightly lower |
    | learned positions (no RoPE) | 33.69M | 3.6851 | 1.317 | 32.61% | clearly worse — **RoPE earns its keep** |
    | lr 3e-4 (vs 5e-4) | 33.69M | 3.7286 | 1.333 | 32.32% | underfits at this budget — keep lr 5e-4 |
    | LayerNorm (vs RMSNorm) | 33.70M | 3.6631 | 1.309 | 33.02% | slightly worse/similar — keep RMSNorm |
    | **GELU MLP (d_ff2064)** | 33.69M | **3.6303** | **1.298** | **33.45%** | **winner; also ~9% faster** |
    **Finding: GQA KV4 was the main long-run bottleneck; full-MHA + RoPE + RMSNorm + GELU is the winning combo.**
    * Full-MHA SwiGLU full-budget (`abl_16k_v2_fullkv_full`, 1,444 s = 258.6k tok/s): best 3.6381 / BPB 1.300 /
      33.55% @6800; benchmark 1.372 / 31.52% — recovered ~60% of v2's deficit, still trailed baseline.
    * **GELU full-MHA full-budget (`abl_16k_fullkv_gelu_full`, 1,346.7 s = 277.4k tok/s): 3.6123 / BPB 1.291 /
      33.89% — beats baseline 3.6186 / 1.2935 / 33.66% and benchmark 1.363 vs 1.369.** New best 16k backbone; still ~15%
      slower than baseline (277k vs 328k tok/s). Artifacts `runs/abl_16k_fullkv_gelu_full/`,
      `benchmark_v2_results_16k_gelu_full.json`; all ablation logs/checkpoints kept under `runs/abl_16k_*`.
- **Memory cross-attention — negative on single-token lookup, keep sharp retrieval** (`proto_mem_attn.py`,
  `mem_attn_proto_results.json`): 589,906-param trainable gated cross-attention readout (query=hidden, keys=retrieved
  SDR episode keys, values=target token embeddings, learned gate on max-sim/margin/mean-sim, residual to lm_head) over
  the 31,872-episode SDR store; 5,520 train positions (75% in-store blocks + 25% unseen val blocks), 400 steps. Held-out
  eval on 1,500 in-store book positions (aligned blocks, max_sim=1.0) and 1,500 unseen val positions:
  | Readout | In-store NLL / top-1 | Unseen-val NLL / top-1 | Gate mean (mem / unseen) |
  |---|---|---|---|
  | base cortex | 4.5748 / 26.33% | 3.8190 / 32.07% | — |
  | old SDR logit mix (k=8, T=.08, α=.2) | **1.3490 / 74.53%** | 3.9239 / 31.00% | — |
  | memory cross-attn (learned gate) | 2.9292 / 52.67% | 6.6242 / 18.73% | 0.989 / 0.954 |
  Read: when the episode matches exactly (sim=1.0), direct sparse retrieval + sharp softmax is already near-lossless
  (NLL 1.35 vs base 4.57); soft cross-attention learns a worse copy and its gate fails to suppress on unseen text
  (hurts val badly). Do not wire cross-attention yet. Next: **span-level/multi-token retrieval evaluation** (where logit
  mixing genuinely fails), explicit gate supervision/thresholding on max-sim, and initialize from direct-retrieval
  distributions (distillation) instead of random projections.
- **Memory readout v2 — per-token gate is the win** (`proto_mem_attn_v2.py`, `mem_attn_v2_proto_results.json`):
  explicit similarity gate `sigmoid((top_sim − 0.80)/0.05)`, cross-attn trained on in-store blocks only (sim=1.0);
  compares base, old fixed-α mix, old mix with the per-token gate, and gated cross-attn:
  | Readout | In-store NLL / top-1 | Unseen NLL / top-1 | Gate mean mem / unseen |
  |---|---|---|---|
  | base | 4.0907 / 26.80% | 3.6530 / 32.00% | — |
  | old mix (fixed α=.2) | **1.3206 / 77.67%** | 3.7742 / 31.47% | — |
  | **old mix + per-token max-sim gate** | 1.3332 / 76.87% | **3.6567 / 31.87% (+0.004 vs base)** | — |
  | cross-attn v2 + per-token gate | 2.7638 / 56.60% | 3.7550 / 31.27% | 0.982 / 0.071 |
  Finding: **per-token max-sim gating of sharp retrieval removes the unseen penalty almost completely**
  (unseen +0.121 → +0.004 NLL) while preserving in-store recall; cross-attention still loses to sharp retrieval on exact
  single-token lookup and its soft gate leaks on unseen (0.071). Action: adopt per-token similarity gating for memory
  reads in `OwnBrain`/verifier; keep cross-attn for span-level/multi-token targets (not wired).
- **LoRA expert bank + router — positive** (`lora_bank.py`, `proto_lora_bank.py`, `lora_bank_proto_results.json`):
  multi-expert wrapper over the frozen 8k cortex (supports different adapter ranks: base / sleep r8 / task r64),
  switching in place without changing base weights; 12-feature prompt router (tiny MLP, task vs prose) trained on
  synthetic task prompts + val prose. Frozen-suite eval:
  | Expert | Val NLL / top-1 | Book A/B tails | Arith MCQ | Sort | Arith greedy / pass@4 |
  |---|---|---|---|---|---|
  | base | 3.6918 / 32.8% | 3.5790 / 4.2452 | 36.7% | 60.0% | 0.0% / 6.7% |
  | sleep (r8) | **3.6780 / 33.1%** | **3.5683 / 4.2021** | 43.3% | 63.3% | 0.0% / 3.3% |
  | task (r64+replay) | 3.7223 / 31.8% | 3.5993 / 4.2522 | 36.7% | **90.0%** | **20.0% / 53.3%** |
  Router: **task-prompt acc 100%, prose acc 100%**. Routed bank: task→task expert (sort 90%, arith 20%/53.3%), prose→sleep
  expert (val NLL 3.6780, book tails 3.5683/4.2021) — best-of-both with **retention by construction**. (Feature router is
  easy on this split; next: hidden-state router for ambiguous prompts, and wire bank into chat.)
- **Memory cloze gate finding (P33 follow-up)**: per-token max-sim does not separate memory vs unseen cloze prompts
  (max-sim mean 0.417 vs 0.414, q10/50/90 nearly identical), so the prompt-mean TPR gate stays for cloze; per-token gating
  only helps exact-streaming lookup (block sim 1.0 vs 0.6). Don't swap gates blindly; evaluate per task.
- **Data lessons**: store covers only first ~8k tokens/book (31 aligned 256-blocks); unaligned/out-of-store sampling
  gives max-sim ~0.57; aligned in-store blocks give exact sim=1.0. Always check retrieval max-sim when debugging memory.

Next prototype steps: (a) extend `arch_v2` to ctx 512 and train longer at 35M with retained task/memory harness;
(b) memory cross-attn v2 with span targets + gate supervision; (c) LoRA expert-bank router; (d) MoE at 60M rung.

### Efficiency snapshot (measured; 16k GELU full-MHA + merged 10× root)
- **Training compute:** 33.69M params trained on **373.6M tokens (~11.1 tokens/param — undertrained vs
  compute-optimal budgets)**, 7,600 steps × batch 192 × ctx 256, 1,346.7 s (~22.4 min) on a rented 4090 =
  **277.4k tok/s** (~56 effective TFLOP/s, ~75.5 PFLOP total). More tokens/data at the same size is cheaper
  leverage than more parameters.
- **Quality per parameter:** BPB **1.291** vs GPT-2-124M **1.275** — **3.7× fewer parameters** for only
  **+1.25% BPB**; benchmark BPB 1.363. Strong parameter efficiency.
- **Storage:** checkpoint 386 MB on disk (includes dead optimizer state; pure fp32 weights 134.8 MB, bf16 ~67 MB);
  sleep LoRA 2.1 MB, task LoRA 17 MB, metal router 74 KB, bridge gate 5.6 KB. 10× memory root 34.5 MB total
  (gist 11.44 + exact 22.32 + span 0.75 MB) for 318,720 tokens (~108 B/token; gist ~36 B/token); 1× root 3.44 MB.
- **Runtime/GPU:** local RTX 3050 4 GB, merged 10× root peaks **884 MB allocated / 944 MB reserved**
  (metal stack 749 MB / 1.10 GB); naive generation **~24 tok/s** (no KV cache), context steps flat
  ~0.35–0.39 s regardless of length because >256 tokens are truncated; span lookup ~0.026 s;
  gate+bridge adds ~60 ms prompt overhead. Startup cortex load ~3.3 s + brain load ~1.8 s.
- **Not yet measured/optimized:** power per token, KV-cache incremental decoding, quantization (bf16/int8/4-bit),
  batched generation. These are straightforward efficiency wins.

### Frozen general-semantics suite v1 (`general_semantics_*`, 2026-12-23)

Addresses roadmap gap **#3 Measurement**: frozen held-out general-semantics benchmark built from
natural text with **no shared answer pool** and **no generic query template**
(`general_semantics_protocol.md` is the authoritative protocol; all files frozen + sha-checked).

- **Unseen split**: the requested Gutenberg ids `[11,16,35,41,46,55]` are all in `corpus_v2`
  **train** (not held out), so six fresh English Gutenberg books were downloaded that appear in no
  corpus split/raw cache: `pg24` O Pioneers!, `pg82` Ivanhoe, `pg121` Northanger Abbey, `pg144` The
  Voyage Out, `pg62` A Princess of Mars, `pg165` McTeague (`data/general_semantics_books/`, raw
  sha256 in meta). 16-token shingle overlap vs `corpus_v2/v2_16k` train+val+stream = **0.0399%**
  (378/946,653 windows, boilerplate-level).
- **Tasks** (`general_semantics_tasks.jsonl`, 444, seed 20261223, token-aligned on the 16k BPE):
  `cloze_open` 144 (bare natural continuation, arbitrary 1–3-token span answers, **144 unique gold
  words**, prompts 20–169 tokens, 63 prepend previous sentence), `cloze_mc` 144 (same items, 4
  options; distractors from the SAME unseen book, token-length matched, 106/144 follow the same
  left word elsewhere in the book, 38 fallback random book vocab), `paraphrase` 144 (72 items × two
  unseen question templates A/B), `lm_block` 12 (2 × 1024-token mid-book blocks for BPB/top-1).
- **Frozen legacy baseline kept untouched**: corrected 10× natural cloze `eval_x10_tasks.jsonl`
  (sha256 `981a539d…`), recorded NULL: base **158/280 = .5643**, memory-gated **158/280 = .5643**
  (p=1.0, CI [−.0143, .0143]), LOBO 156, unseen 92→93/180.
- **Baseline pass** (`general_semantics_baseline_results.json`; eval 124 s GPU incl. load; checkpoint
  + LoRA sha in provenance; all baselines report Wilson CI, McNemar, 2,000-resample book-cluster
  bootstrap CI, MDE):
  - `base_lm` (33.7M GELU 16k + sleep LoRA; == last-256 truncated since ctx=256): `cloze_open`
    span-exact **4/144 = 2.78%**, NLL/token **6.418**; `cloze_mc` **104/144 = 72.2%** (per book
    58–79%); `lm_block` **BPB 1.3507**, top-1 **32.95%**; `paraphrase` **0/144**, NLL 11.56.
  - bigram / trigram (Witten-Bell fit on 12M `v2_16k/train.bin` tokens): open 0% / 1.39%, NLL 8.26 /
    8.25; MC 38.9% / 46.5%; lm_block BPB 1.938 / 1.883, top-1 15.7% / 20.4%.
  - `bm25_note` vs `shuffled_memory` (note slot, gold-word sentences excluded): MC **71.5%** vs
    **70.8%** (both ≈ base 72.2%, CIs span 0); open NLL 6.166 vs 6.202 (both ~−0.2 nats vs base,
    shuffled nearly as much as BM25) → **no retrieval-specific memory benefit yet**; treat note
    NLL shifts as domain/position priming, not memory.
  - `oracle_context` (left + right context fill-in-the-blank ceiling, MC only): **86.1% (124/144)
    = +13.9 pp over base** → real readout headroom if a mechanism supplies context; per-task rows
    carry oracle correctness.
  - Paraphrase templates floor the raw-text LM (0%, NLL 11.56, A/B agreement 1.0) → honest negative /
    template-brittleness control (no instruction following at 33.7M raw-text cortex).
- Files: `general_semantics.py` (shared utils: books, token-aligned sentences, BM25, TokenNGram,
  stats), `build_general_semantics.py` (`--check` reproduces frozen file byte-identically),
  `eval_general_semantics.py` (all baselines/controls), `configs/general_semantics_suite.json`,
  `general_semantics_tasks.meta.json`, `general_semantics_baseline_results.json`,
  `tests/test_general_semantics.py` (17 tests + 1 slow opt-in; 180 total tests pass).

### Frozen general-semantics suite v2 — blind pre-registered replication ruler (`general_semantics_v2*`, 2026-12-23)

Card `t_a3b2ff9f`. **Frozen BLIND before any mechanism was evaluated on it** (`t_60cbbe85` retrieval
readout, `t_b8f3e58b` paraphrase robustness, `t_193af5d9` reranker or later): no mechanism code was run,
inspected or tuned against v2 tasks; only the frozen v1-style baseline evaluator was recorded
(`general_semantics_protocol_v2.md` is the pre-registered protocol; v2 task file sha
`f90ccbea…`; suite v1 files verified byte-identical before/after and still pass `--check` + tests).

- **Unseen multi-genre split** (12 fresh Gutenberg books, 3,614,654 clean chars / **963,153 tokens**,
  each ≥112k chars / ≥35k tokens; none in `corpus_v2` 261 ids, `data/gutenberg_raw` 269 ids, v1's six
  books, `memory_x10` store list (40) or x10 store/eval ids (53); overlap `[]`):
  * fiction (5): `pg77` The House of the Seven Gables, `pg222` The Moon and Sixpence, `pg269` Beasts and
    Super-Beasts, `pg166` Summer, `pg95` The Prisoner of Zenda;
  * non-fiction / essay / science (4): `pg326` Steep Trails, `pg130` Orthodoxy, `pg168` The History and
    Practice of the Art of Photography, `pg365` The Land of Little Rain;
  * drama/dialogue (3): `pg1122` Hamlet, `pg383` She Stoops to Conquer, `pg790` Lady Windermere's Fan.
  16-token shingle overlap vs `corpus_v2/v2_16k` train+val+stream = **302/962,973 = 0.0314%** (v1
  0.0399%; matches concentrated in `pg1122` 183 and `pg222` 118, `pg790` 1, rest 0).
- **Tasks** (`general_semantics_v2_tasks.jsonl`, **1,176**, seed 20261224, token-aligned 16k BPE):
  `cloze_open` **432** (36/book; **432 unique gold words**, ≥144; 1–3-token spans: 221 one-token / 183
  two-token / 28 three-token → **211 multi-token spans = 48.8%** ≥60; prompt 20–162 tokens, median 28,
  201 prepend previous sentence), `cloze_mc` **432** (same items, 4 same-token-length options;
  **balanced** distractors = exactly 1 `same_left_word_frame` + 1 `frequency_matched` (train freq
  within 2× after +1) + 1 `entity_name_swap` (same-book proper name) per item → 432/432/432; all from
  the same book, not in prompt), `paraphrase` **288** (144 items × 2 templates from **6 pre-registered
  templates T1–T6**, 48 uses each, distinct from v1 A/B; same gold spans), `lm_block` **24** (12 books ×
  2 × 1024-token mid-book blocks, 1020 scored tokens/block). No shared answer pool, no template word as
  answer, v1 note-exclusion rule (task sentence + any gold-word sentence excluded).
- **Pre-registered protocol** (`general_semantics_protocol_v2.md`): primary co-primary endpoints
  `cloze_open` span-exact top-1 and `cloze_mc` accuracy; secondary NLL/token, paraphrase top-1,
  lm_block BPB; per-book/per-template/per-distractor-type exploratory only. Pass bar for later
  mechanism cards: **top-1 CI excluding 0 vs base_lm AND NLL gain vs base AND content-specific vs
  shuffled/wrong-book/null controls AND retention val NLL delta ≤ +0.02**, with Holm-Bonferroni across
  the two co-primary endpoints. MDE at v1 base rates: open 2.78% → **3.13 pp** (v1 5.42), MC 72.22%
  → **8.53 pp** (v1 14.78), paraphrase floor 2.33 pp at n=288 (full power grid in protocol).
- **Frozen baseline pass** (`general_semantics_v2_baseline_results.json`; frozen evaluator only, no
  mechanism; 5 partial runs merged by family/shard, 588 s GPU total, every run ≤3 min):
  `base_lm` (33.7M GELU 16k + sleep LoRA; == last-256 truncated) `cloze_open` **13/432 = 3.01%**
  span-exact, NLL/token **6.211** (replicates v1 2.78% / 6.418); `cloze_mc` **290/432 = 67.13%**
  (harder than v1 72.2%), NLL 6.211; `paraphrase` **0/288**, NLL 9.431 (wrapper OOD again);
  `lm_block` **BPB 1.4915**, top-1 31.63% (multi-genre incl. verse drama harder than v1 1.351).
  bigram/trigram: open 0% / 1.16% NLL 7.67/7.81; MC 42.1% / 47.2%; BPB 2.128 / 2.091.
  Note controls in the same slot: `bm25_note` 66.9% (NLL 6.002), `shuffled_memory` 66.9% (6.131),
  `wrong_book_note` 66.9% (6.108) — all ≈ base, paired CIs span 0 and the BM25 NLL shift (−0.21) is
  largely reproduced by shuffled/wrong-book (−0.08/−0.10) → no retrieval-specific memory benefit yet,
  same honest pattern as v1. `oracle_context` MC ceiling **346/430 = 80.47%** (2 tasks skipped: no
  right context) = **+13.34 pp headroom** over base. No mechanism was evaluated on v2.
- Files: `general_semantics_v2.py` (v2 constants/helpers; imports v1 utils read-only),
  `build_general_semantics_v2.py` (`--check` reproduces frozen tasks byte-identically; curl-UA
  download fallback), `eval_general_semantics_v2.py` (frozen baselines/controls incl. `wrong_book_note`;
  `--shard i/n` + `--merge-files` for ≤3-min GPU runs), `general_semantics_v2_tasks.jsonl`,
  `general_semantics_v2_tasks.meta.json`, `configs/general_semantics_suite_v2.json`,
  `general_semantics_protocol_v2.md`, `general_semantics_v2_baseline_results.json`,
  `tests/test_general_semantics_v2.py` (11 tests: 10 fast in ~6 s + 1 `GS_V2_RUN_SLOW=1` rebuild
  check ~49 s).

#### Diagnosis v1 (card `t_813d5bba`) — readout, not in-store retrieval, is the bottleneck

`diagnose_general_semantics.py` (~8 s CPU analysis + ~73 s GPU pass) → `general_semantics_diagnosis.json`
+ `.md`; tests `tests/test_general_semantics_diagnosis.py`. Error tables, failure taxonomy, priors,
TokenBridgeStore audit, and a real episodic-store experiment (SDR k=64 store of **all six unseen
books**, 865,754 rows aligned to the frozen tokenization; `cortex_v2/session/` store is gitignored
and rebuilt by 4 `--stage build-store` calls, ~3 min GPU total).

- **Oracle / representation headroom**: MC oracle right-context **124/144 = 86.1%** (net +13.9 pp;
  22 context-supply-gap flips, 2 base-correct flips down, **18/144 = 12.5% wrong even with the
  sentence suffix** = representation/ambiguity residue). Open gold rank under base LM: top-1 2.8%,
  top-5 9.7%, top-50 40.3%, top-500 74.3%, top-2000 90.3%, **median rank 91** (multi-token spans
  median 383; 2–3-token spans 0/30 exact) — coarse distribution sense, no sharp readout.
- **Priors / shortcuts**: unigram frequency-prior MC **29.2%** (near 25% chance); copy predictions
  0/27 correct; base 86% when bigram right vs 64% when bigram wrong; gold option never in prompt;
  `TokenBridgeStore` = train-only top-16 transitions: open top-1 0/144 (gold top-16 3.5%), MC 26.4%
  vs full bigram 38.9%, paraphrase wrapper last token `:` → one prediction (`\n`), 0% top-16 →
  stored token transitions only, no context/paraphrase transfer.
- **In-store vs unseen-context vs shuffled memory** (in_store / leave-one-book-out / permuted
  targets; ungated fixed-α mixing): MC acc base 72.2%, in_store 71.5% (α.2) / 72.9% (α.5), LOBO
  72.2%, shuffled 72.2%; MC NLL/token Δ in_store **−0.74 / −0.56**, LOBO +0.14 / +0.57, shuffled
  +0.22 / +0.69. Open-vocab: span-exact base 4/144 → in_store **57/144** (α.2) → **102/144** (α.5,
  first-token 72.2%, NLL 1.53); LOBO 2.8%/2.1%. In-store gains are memorisation of the read books
  (not generalisation); LOBO/shuffled/BM25 controls add nothing.
- **Retrieval vs readout**: in_store top-1 neighbour in task book **99.3%**; the **exact target row**
  (row storing the gold next-token target) is top-1 **93.8%** / in top-16 **97.2%** (median top-1
  SDR sim 0.828); gate margin38 AUC in-store vs LOBO **0.9997** (but AUC 0.44 for base correctness).
  **Ideal exact-copy readout ceiling = 99.3% MC (39/40 base-wrong fixed), 140/144 open first-token**,
  yet additive mixing fixes only **2/40 base-wrong MC at α.2** (harm 3/104 base-correct) → **37/40
  exact-hit-but-mixing-not-fixed**. Verdict: **#1 readout / memory-to-logits interface (episodic copy
  + instruction formats), #2 33.7M representation/capacity (12.5% MC residue, median rank 91),
  #3 retrieval (not binding in-store; empty out-of-store by design)**.

### Retrieval-conditioned readout that generalises across unseen contexts (card `t_60cbbe85`) — honest NULL

`retrieval_readout.py` (results `retrieval_readout_results.json` + `.md`, protocol
`retrieval_readout_protocol.md`, tests `tests/test_retrieval_readout.py`; artifact
`cortex_v2/session/retrieval_store_16k.pt`, gitignored, rebuild with `--stage store`) tests whether a
large-store probability-space kNN readout over a **train-only** context datastore can beat the frozen
16k GELU cortex on contexts **not in the store** (six unseen books).

- **Mechanism**: 1,517,568-row datastore = frozen-cortex hidden states at 6,144 blocks of
  `corpus_v2/v2_16k/train.bin` only (values = observed next token; eval books never enter), top-1024
  cosine neighbours, `p_mix = (1-λ) p_base + λ p_knn`, `cos` vs whitened (`white`) keys, temperature
  × static-λ grid + L2 logistic gate (12 features) fitted on held-out `val.bin` halves only. Selected:
  `white`, T=0.1, λ=0.05. No cortex weight/adapter modified (retention ΔNLL 0.0 by construction);
  checkpoint + suite shas unchanged, base recompute matches frozen baseline (acc mismatches 0,
  max NLL diff 1e-6).
- **Frozen suite — no unseen-context top-1 gain**: `cloze_mc` **104/144 = 72.2%** flat for white
  static/gate (0 flips); `cos` keys give 106/144 (+2 flips, McNemar p=0.5, paired CI [0.0, 0.0278]);
  `cloze_open` **4/144 = 2.78%** flat; `paraphrase` 0/144. Mean NLL/token shift vs base is small
  (6.418 → 6.362, CI [−0.111, −0.002]) but **outlier-driven** (per-task median *worsens* +0.026;
  37/144 tasks improve) and **not content-specific**: null-uniform memory matches it within CI
  (dNLL vs null −0.034, CI [−0.108, +0.043]; vs shuffled −0.085, CI [−0.146, −0.026]).
  Shuffled-target NLL is worse (+0.029, CI excludes 0).
- **Held-out val.bin diagnostic (in-distribution, 2,496 check positions)**: base 3.3543 → gate
  3.3371 NLL/token (Δ +0.0172, CI [0.0055, 0.0315]; static Δ CI [0.0058, 0.0270]); shuffled 3.390 /
  null 3.389 (both worse → content-specific on val), but accuracy is flat/slightly down
  (dacc −0.0008) and the content-word gold slice (n=325, base NLL 6.093) is not significant
  (Δ +0.019, CI [−0.006, 0.052]).
- **Oracle ceiling (frozen SDR store of the six books, 865,754 rows, K=64, T=0.05)**:
  in-store MC **99.31%** (143/144), open first-token 77.8% / span 70.1% at λ=0.5 (90.3% first-token at
  λ=1.0), NLL 1.48; **LOBO (wrong book)** MC 74.3% at λ=0.1 (+3 flips, McNemar p=0.25, NLL CI
  includes 0), open flat at base 2.78%; **shuffled** MC 72.2%, open 0.69%.
- **Verdict**: honest negative — no material unseen-context top-1 or content-specific NLL gain; the
  in-store 99.3% remains memorisation. What would move the needle: candidate-level learned readout
  trained on train-stream cloze, or paraphrase/instruction robustness (see follow-up cards
  `t_b8f3e58b`, `t_193af5d9`); scale/integration stay gated on those.
- Files: `retrieval_readout.py`, `retrieval_readout_protocol.md`, `retrieval_readout_results.json`,
  `retrieval_readout_results.md`, `tests/test_retrieval_readout.py` (21 tests).

### Instruction / paraphrase robustness (card `t_b8f3e58b`) — honest negative on top-1; NLL gains are generic format calibration

`instruction_robustness.py` (results `instruction_robustness_results.json`, per-run JSONs in
`instruction_robustness_results/`, artifacts `runs/metal_16k/instruction_robustness/`, tests
`tests/test_instruction_robustness.py`; 15 tests). Frozen suite v1 untouched (sha verified; base rerun
reproduces k = 0 / 4 / 104 and BPB 1.3507 exactly). Training traces are 1,350 natural cloze items mined
ONLY from `corpus_v2/v2_16k/train.bin` (1,200 train / 150 held-out items), rendered with **14 train
templates**, **4 held-out internal-val templates** and **4 wrong-instruction templates** — all distinct
from frozen v1 A/B and from the six reserved v2 replication templates (v2 never touched).

- **Frozen paraphrase (144) base**: 0/144 span-exact, 0/144 first-token, NLL/token 11.558, A/B agreement
  1.0; bare prefix without wrapper = 6/144 rows (3/72 items) at NLL 6.537 → **template penalty +5.021 nats**.
- **Retention-safe delta LoRA** (last-2 blocks `qkv`+`o_proj`, rank 16, 98,304 params, replay 12×128
  train tokens weight 3.0, L2 anchor 0.1, lr 5e-5, 750 steps, 130 s; val guard 8,192 tokens ≤ +0.02):
  accepted for `instr_multi` (+0.01798), `shuffled` (+0.01568), `wrong_wrapper` (+0.01820); higher-lr
  attempts rejected (+0.041 / +0.031 / +0.022) and rolled back. **`instr_multi` frozen paraphrase:
  0/144 top-1 (span and first-token)**, NLL 11.558→**9.101** (Δ −2.456, CI [−3.064, −2.048]);
  held-out internal-val NLL 11.401→**8.727** across all 4 unseen templates but still 0/300 top-1;
  A/B agreement 1.0→0.778 (A and B now emit different *wrong* tokens). It also caused small but
  CI-excluding-0 no-regression damage: bare `cloze_open` NLL 6.418→6.454 (+0.036 [0.0087, 0.0597]),
  `lm_block` BPB 1.3507→1.3549 (+0.0042 [0.0024, 0.0064]), MC 104→102 (p=0.5).
- **Gated instruction-conditioned readout head** (rank-4 low-rank + vocab bias, 83,968 params; applied
  ONLY when the prompt ends with `Answer:` ids 32,1804,1475,25): **0/144 top-1**, NLL 11.558→**10.835**
  (Δ −0.723 [−1.015, −0.435]); zero change on bare open/MC/lm_block and val by construction. Shuffled-answer
  head is also negative on top-1 and improves NLL by −0.527; correct beats shuffled by only 0.196 nats.
- **Controls / characterisation**: wrong-wrapper-trained LoRA matches correct-instruction LoRA exactly
  (NLL 9.099 vs 9.101; Δ −2.458 vs −2.456), shuffled-answer LoRA −1.844; evaluating the instruction
  adapter under semantically *wrong* wrappers gives the same NLL (9.044) as under correct wrappers, and
  the head likewise (10.800 vs 10.835). No gain is **instruction-selective**: the LM learns a generic
  "after `Answer:` emit a content word" format/bias calibration, not the instruction meaning.
- **Few-shot / in-context**: held-out-template demos 0/144, NLL 11.556 (Δ −0.002 NS); template-matched
  demos 0/144, 11.513 (Δ −0.045 [−0.078, −0.021]) — no in-context format induction at 33.7M.
- **Template canonicalisation / wrapper removal (explicit cheat baseline)**: parser recovers the bare
  prefix for 144/144 rows (identical to the frozen bare prompts); scores 6/144 = 4.17% (Wilson
  [1.92%, 8.79%], NLL 6.537, Δ −5.021 CI [−5.543, −4.310], exact McNemar p=0.031 vs base 0) and equals
  the base bare-prefix rows. This is wrapper removal, NOT instruction handling; it only quantifies the
  template penalty.
- **Verdict**: bar not met by any approach (paraphrase top-1 gain with CI excluding 0 AND NLL gain AND
  content/instruction-specific vs controls AND no regression AND retention ≤ +0.02). Top-1 (span and
  first-token) stays 0/144; NLL gains are generic non-instruction-selective calibration matched by the
  wrong-wrapper control and partially by shuffled answers; LoRA also violates bare-prefix/lm_block
  no-regression. v2 replication was not run (v1 bar not cleared). Remaining lever is answer generation /
  readout and capacity, not prompt-format robustness: bare open 4/144 with MC oracle 86.1%.

### Open-vocab copy-and-verify reranker (card `t_193af5d9`) — modest positive open readout gain, mechanism = LM × word-type; MC degrades

`open_vocab_reranker.py` (results `open_vocab_reranker_results.json`,
`open_vocab_reranker_v2_results.json`, protocol `open_vocab_reranker_protocol.md`, artifact
`runs/metal_16k/open_vocab_reranker/reranker.pt` gitignored, tests
`tests/test_open_vocab_reranker.py`; 14 tests). Frozen suite v1/v2 untouched (sha verified
`d427378d…` / `f90ccbea…`); candidate base-LM argmax reproduces all 144 v1 and 432 v2 base
predictions exactly. Train items: 1,600 natural cloze items mined only from
`corpus_v2/v2_16k/train.bin` (1,255/248/97 one/two/three-token golds, 1,273 unique golds, 237
windows; frozen six books disjoint, asserted); cortex frozen (no adapter, retention ΔNLL 0).

- **Candidates/features/reranker**: LM top-3,000, context copies + prompt word spans, train
  n-gram top-k, train-only 1.5M-row kNN next tokens/continuations (256 neighbours, T=0.1), LM
  continuation multi-token word spans; 55 features (LM logprob/rank/margin/entropy, train
  uni/bi/trigram, kNN mass/count/sim/rank/span/frame, context counts, type/suffix/length);
  MLP 55→64→1 **3,649 params** (+ logistic 56-param ablation), listwise CE, deterministic CPU,
  epoch selected on train-val. Mean 3,159 candidates/item; candidate-set ceiling v1 span
  110/144 (76.4%), first-token 138/144 (95.8%); 2–3-token span ceiling **0/30** (first-token
  28/30) — word-piece fragmentation is the binding candidate-generation wall.
- **v1 frozen `cloze_open`**: base 4/144 (2.78%), NLL 6.4178; **reranker 11/144 = 7.64%**
  (Wilson [4.32,13.16]), first-token 11, **NLL 5.7413** (Δ −0.676, book-bootstrap CI
  [−0.820,−0.521]; 50/50 base mixture NLL 5.875); paired top-1 +4.86pp CI [2.78,6.94]pp;
  exact McNemar 10 up/3 down **p=0.092**. Logistic 9/144 (6.25%), NLL 5.824. Controls:
  base-within-candidates 4/144 (NLL 6.412), shuffled 0/144 (10.60), null 0/144 (7.87),
  wrong-book kNN swap 8/144 (6.081), LOBO 6/144 (6.139), in-store swap 40/144 (27.8%, 3.990;
  ceiling only). vs wrong-book: top-1 +3 items NS (p=0.51), NLL CI [−0.470,−0.186] excludes 0.
  Splits: 1-token 11/114 vs base 4/114; 2–3-token 0/30; freq quartiles Q1 0/37, Q2 1/36,
  Q3 4/36, Q4 6/35. **Secondary `cloze_mc` degrades**: 92/144 vs base 104/144 (3 up/15 down,
  p=0.0075; logistic 95/144 p=0.049) — reranker overrides strong LM with content-word type
  prior when all 4 options are valid words.
- **Ablations (frozen-eval diagnostics)**: `lm_only` 4/144 (NLL 6.454), `type_only` 1/144
  (7.171), `lm_type` **16/144** (5.649), `no_type` 9/144, `lm_ngram` 9/144, `no_knn` 12/144
  (5.589), `no_ctx` 12/144 (5.625) → gain is an LM × word-shape/type interaction (~LM × length
  /suffix calibration), not kNN/context copying; ngram/kNN add little.
- **Untuned v2 replication** (same reranker/constants, v2 never trained or selected on):
  primary MLP 18/432 = 4.17% vs base 13/432 = 3.01% (+1.16pp CI [0.23,2.09]pp; McNemar 7 up/2
  down p=0.180), NLL 5.6738 vs 6.2114 (Δ −0.538 CI [−0.790,−0.285]); logistic 25/432 = 5.79%
  (+2.78pp CI [0.93,4.63]pp, p=0.0042). Coverage span 230/432 (one-token 211/221, multi
  19/211), first-token 401/432; reranker multi-span 2/211; MC base 290 vs MLP 235 (p<0.001) /
  logistic 272 (p=0.057).
- **Verdict**: v1 rule bar cleared narrowly (CI-excluding-0 top-1 + NLL gain, beats
  shuffled/null/wrong-book on NLL; top-1 separation from wrong-book NS; exact McNemar vs base
  p=0.092) and the direction replicates untuned on v2 (primary +1.16pp, logistic +2.78pp, NLL
  gain). Honest caveats: mechanism is largely LM × word-type calibration; multi-token span
  coverage caps the family (0/30 v1, 19/211 v2); MC secondary is a consistent negative. Not
  general semantics; in-store copy remains memorization.

### Open-vocab reranker v2 — multi-token span coverage + MC-preserving gate (card `t_88f1a7e8`) — honest negative on strict bar (c); gate holds

`open_vocab_reranker_v2.py` (results `open_vocab_reranker_v2_v1_results.json`, protocol
`open_vocab_reranker_v2_protocol.md`; artifacts under gitignored
`runs/metal_16k/open_vocab_reranker_v2/`, including 60-feature `reranker.pt` and `gate.pt`;
tests `tests/test_open_vocab_reranker_v2.py`). Train-only, cortex frozen (checkpoint sha
`9ccb5a81…` verified before/after; retention ΔNLL 0 by construction); frozen suite v1 sha
`d427378d…` unchanged; 1,600 train items reused from `train.bin` only; deterministic seed
20261223; every GPU stage < 180 s. **Suite v2 replication was not run** (v1 bar not met).

- **Multi-token candidate coverage**: expanded LM word-start continuation stage — 512 eval /
  128 train word-start seeds × top-16 / top-8 continuation pieces, top-2 valid prefixes per
  seed extended by top-2 third pieces, valid `" " + lowercase alpha word` spans only, capped at
  300 two-token + 150 three-token per item by LM span logprob; mean 3,466 candidates/item
  (450 multi). Candidate ceiling v1 span **118/144 (81.9%)** vs v1 110/144; **2–3-token span
  coverage 8/30 (v1 0/30**, all 8 from `lm_multi`); first-token 138/144. Five continuation /
  relative-LM features appended to the 55 v1 features (60 total).
- **MC-preserving gate**: explicit pool gate features (pool LM top-1 prob/margin/entropy,
  fraction/availability of type-valid candidates, top-1 type validity, pool size, reranker
  confidence); rerank only if pool has a type-valid span, `frac_type_valid < tau_frac`,
  `lm_pool_top1_prob < tau_conf`, `n_candidates ≥ tau_min_pool`; thresholds selected on
  train-only items only (96 train-val full-pool items + 89 train-only 4-option MC-like pools
  built from each item's `train.bin` window with the frozen distractor rules). Selected
  `tau_conf=0.95, tau_min_pool=2, tau_frac=0.95`: reranks 96/96 train open, 0/89 train MC-like;
  reranker MLP 60→64→1 **3,969 params** (+ logistic 61), epoch selected on train-only full-pool
  gate-cal listwise NLL.
- **Frozen v1 `cloze_open` (gate)**: base 4/144 (2.78%), NLL 6.4178; **gate MLP 14/144 = 9.72%**
  (Wilson [5.88,15.66]), NLL **5.6392** (Δ −0.7786, book-bootstrap CI [−0.9770,−0.5778]);
  top-1 gain +6.94pp CI [3.47,10.42]pp, McNemar 11 up/1 down **p=0.0063**; logistic 15/144
  (NLL 5.7254). Gate reranked all 144 open items. **MC with gate: 104/144 = 72.22% (diff 0 items,
  CI [0,0], p=1.0; 0/144 reranked)** — target met; ungated v2 MC 95/144 (p=0.035) vs base 104.
- **Controls (same gate)**: base-within-candidates 4/144 (6.4413), shuffled 1/144 (9.4036),
  null 0/144 (7.7317), wrong-book kNN swap **15/144** (5.7015), LOBO 13/144 (5.6941), in-store
  86/144 (3.3703; ceiling only). vs shuffled +13 (p=0.0010, NLL CI [−4.454,−3.011]); vs null
  +14 (p=0.0001, NLL CI [−2.562,−1.609]); **vs wrong-book top-1 −1 item (14 vs 15, flips 2 up/
  3 down, McNemar p=1.0 NS), NLL Δ −0.0623 CI [−0.0906,−0.0229] significantly better**.
- **Splits**: 1-token 14/114 vs base 4/114; multi-token 0/30 (ceiling 8/30; all wins are
  1-token, reranker still predicts no multi-token spans exactly); quartiles Q1 0/37, Q2 1/36,
  Q3 5/36, Q4 8/35.
- **Verdict**: pre-registered bar (a) top-1 CI>0 PASS, (b) NLL CI<0 PASS, (d) no MC regression
  PASS, (e) retention PASS; **(c) strict content-specific control check FAIL** — primary 14/144
  vs wrong-book kNN swap 15/144 (one-item reversal within noise; NLL significantly better;
  top-1 separation NS). Honest negative: **no v2 replication run**. Positive: MC-preserving gate
  holds exactly at 104/144, multi-token candidate coverage 0/30 → 8/30, and gated reranker
  improves v1 open top-1 & NLL with CI-excluding-0 gains; multi-token candidates are not yet
  converted into exact multi-token wins and top-1 content specificity vs wrong-book is not
  established.

### Copy-and-verify v3 — representation-aware verifier + compute/accuracy Pareto (card `t_96392e00`)

`open_vocab_reranker_v3.py` (results `open_vocab_reranker_v3_results.json` + `.md`, blind v2
`open_vocab_reranker_v3_v2_results.json`, protocol `open_vocab_reranker_v3_protocol.md`, tests
`tests/test_open_vocab_reranker_v3.py`; artifacts under gitignored
`runs/metal_16k/open_vocab_reranker_v3/`). Builds on reranker v2: candidate pools (3,466/item,
multi-token coverage 8/30) and 60 surface features + v2 gate reused unchanged; adds prompt
last-layer hidden states `H` (L×512) and candidate token embeddings from the frozen cortex
(no weight change, retention ΔNLL 0) as 6 parameter-free representation scalars (cosine/dot of
candidate mean embedding vs prompt last state and vs attention-pooled prompt context
`softmax(H h_last/√d) H`, first-token cosine, prompt-attention peak, log norm), plus learned
cross-attention verifiers. Train-only: 300 train.bin items × full eval-style 3,466-candidate pools
(the v2 700-row cache overfits representation scoring); model selection on train-only gate-cal
full-pool listwise NLL. Primary `repr_mlp` 66→64→1 **4,353 params** (ladder: repr_linear 67,
crossattn32/64/128 76k/153k/305k; all <1M).

- **Frozen v1 `cloze_open` (primary)**: base 4/144 (2.78%), NLL 6.418 → **16/144 = 11.11%**
  (first-token 16), NLL **5.586** (Δ −0.832, CI [−1.115,−0.539]); book-cluster CI [5.56,11.81]pp,
  task CI [3.47,13.89]pp, exact McNemar 14 up/2 down **p=0.0042** (Holm 0.0125 in the
  4-comparison family), cluster sign-flip p=0.03125; all 3 seeds 16/144; all 6 books ≥ base.
  v2 surface MLP 14/144, logistic 15/144 → primary +1.39pp over v2 surface (p=0.69, NLL NS).
- **Controls**: shuffled surface 1/144, shuffled candidate representation 1/144 (p=6e-5),
  wrong-prompt hidden states 6/144 (p=0.0020, ΔNLL −0.352 CI [−0.549,−0.127]), untrained null
  0/144; **wrong-book kNN swap 13/144 (p=0.375), LOBO 14/144 (p=0.625)** → representation
  pathway is content-specific, retrieval features still are not; in-store swap 65/144 ceiling.
- **Splits**: all gains 1-token (16/114 vs 4/114, p=0.0042); multi-token 0/30 (candidate ceiling
  8/30 > 0, reported separately). MC secondary: v2 gate abstains 144/144 → **104/144 = base
  exactly**; ungated representation MLP degrades MC to 85/144 (gate required).
- **Pareto (C)**: top-1 saturates at **K=25 LM-prior candidates** (0.09 ms/item verifier compute,
  16/144, NLL 5.840) vs 11.9 ms for full 3,466-candidate scoring (NLL 5.586; best NLL 5.517 at
  K=750); two-stage surface→repr top-100 = 16/144, NLL 5.578; 3-seed score averaging keeps
  16/144 but worsens NLL (6.445); cross-attention arms score 13/144 at 2× compute.
- **Blind untuned v2 replication** (run because the v1 bar cleared): **25/432 = 5.79%** vs base
  13/432 (3.01%), +2.78pp CI [1.16,4.63], McNemar p=0.00049, NLL 6.211→5.704 (CI [−0.71,−0.31]);
  without `pg1122` 22/396 (base 12/396); 22/221 1-token + 3/211 multi-token. Shuffled repr
  0/432; wrong-prompt 19/432 (p=0.109 NS). **MC regression on v2**: v2 gate fires on 272/432
  v2 MC pools → 262/432 vs base 290 (p=0.0015) — the v2 gate is v1-pool-shaped, MC
  no-regression does not replicate.

### Benchmark audit & controls hardening — frozen GS suites v1/v2 (card `t_4f43a17d`)

`benchmark_audit.py` (stages `cpu` / `leakage` / `oracle-probe1` / `oracle-probe1b` / `oracle-probe2` /
`mem-control` / `multitoken` / `gpt2-ref` / `report`), `leakage_audit.py`, `stats_conventions.py` +
`stats_conventions.md`, `benchmark_audit_results.json` + `.md`, `leakage_audit_results.json`,
`stats_conventions_results.json`, `tests/test_benchmark_audit.py`. Read-only: frozen v1/v2
task/meta/diagnosis/baseline/reranker files verified byte-identical before/after; v2 task targets
never read; no task edits. Every GPU stage < 3 min (15–89 s).

- **Both-wrong audit (v1 cloze_mc, 18/144 both wrong)**: deterministic text rubric finds **0
  distractor-artifact / questionable-gold items**, 3 ambiguous/15 hard-but-resolvable; manual notes
  (all 18) find 4 ambiguous; union **6/18 ambiguous, 12/18 hard-but-resolvable**. 11/18 are
  oracle-margin near-ties (≤0.25 nats/token; diagnostic only). Corrected ceiling: raw **124/144 =
  86.1%** (valid-item 86.1%; ambiguous-removed lens 86.3%). Per-candidate oracle NLL reproduced stored
  124/144 exactly. Wider full-sentence/chapter oracle (≤180 left + remaining 256-token right context)
  = **128/144 = 88.9%** (+2.78 pp, McNemar p=0.219 NS) → suffix oracle is a conservative ceiling.
- **Leakage**: v1 book word 8/12/16-gram overlap with corpus_v2 train/val/stream is **0.15–0.17%**
  max per book (boilerplate/short phrases; 0 v1 task-sentence or gold-covering leaks at 8/12/16 words
  or BPE tokens). **V2 flaw found:** `pg1122` Hamlet has **15.92%** word-8-gram overlap with corpus_v2
  train via bundled Shakespeare editions under other ids (pg100 Complete Works 12.65% containment /
  3905 shared 8-grams; pg49008 Vol.8 9.55%; longest shared runs 46/35 words) — title/author metadata
  missed it, text containment caught it. Same-work metadata matches 0; same-author pairs 19; strict
  near-duplicate Jaccard pairs 0; Gutenberg boilerplate ~286–288 shared license lines outside task
  text; front-matter quote/epigraph corpus matches 0.
- **Normalization/boundary/order**: all v1 boundary_exact **144/144**, leading-space answer/options
  144/144, token-field mismatches 0, max prompt+answer 178 (0 >255), hist 114/26/4 matches meta,
  stored-row recomputation 144/144, vector errors 0; gold non-ascii/apostrophe/hyphen/uppercase 0.
  v2 prompt-only checks: 1176 tasks, max 162 tokens, 0 field mismatches. Gold-index uniform
  (31/42/38/33, MC p=0.571); option scoring is index-independent → position/order effect **0 pp**
  (stored argmin + 24-task rotated swap probe: identical predictions/NLL).
- **Multi-token coverage (v1 30 spans, circularity 0/30)**: expanded LM beam + train-only n-gram +
  prompt-copy generator lifts span-exact candidate coverage **0/30 → 5/30 (16.7%; all 2-token; 3-token
  0/4)** and first-token top-2000 **25/30**; base-LM beam top-1 still **0/30** (no reranker claim on
  expanded set; coverage only).
- **Controls**: reranker 11/144 vs wrong-book 8/144 gap is **NS** (exact McNemar p=0.508, task CI
  [−2.1,+6.3] pp, cluster sign-flip p=0.25) while vs shuffled/null 0/144 is p=0.001 (Holm 0.004).
  Same-book-other-position oracle suffix: 92/144 vs 124/144 (McNemar p<1e-4; task CI [−29.9,−14.6] pp)
  → oracle right-context ceiling is content-specific. Frequency-matched random-token control: gold
  beats matched random single token on 91.2%/114 (mean Δ +5.92 nats, CI [5.21,6.62]). Random-geometry
  SDR memory control: real query keys top-1 sim 0.830 / 93.1% exact-target vs random 0.305 / 0.0%;
  stored memory/LOBO in-store ceilings unchanged (semantic_memory_v2 in-store 99.31% MC is
  memorisation; LOBO at base).
- **Stats convention**: primary = paired book-cluster bootstrap CI + exact McNemar, claim only if
  both agree after Holm, G<8 cluster-fragility warning (v1 G=6; sign-flip floor p=0.03125) + task
  bootstrap/per-book; MDE: v1 5.42 pp open / 14.78 pp MC, v2 3.25 pp open / 8.95 pp MC. Reranker v1
  is the worked disagreement (CI passes, McNemar p=0.092 → MARGINAL).
- **External reference**: GPT-2-124M (cached, offline, own tokenizer) on frozen v1: MC **104/144 =
  72.2%** (same as 16k base 104/144, McNemar p=1.0), open span/first-token **9/144 = 6.2%**; gold
  NLL/token 6.117 is tokenizer-mismatched vs 16k BPE 6.418 (documented; paraphrase/lm_block not run).

### Integrated pathways pilot — matched baseline + objective/data shift + pointer-copy decoder + RETRO-lite (card `t_d4b2ea2b`) — bundle built & smoke-tested; rental execution pending

`pathways_16k.py` (subcommands `windows`/`leakage`/`episodes`/`store`/`merge-base`/`train`/`guard`/
`eval`/`summarize`/`smoke`/`sanity`), protocol `pathways_16k_protocol.md`, runbook
`PATHWAYS_RUNBOOK.md`, one-shot `rental_pathways_run.sh`, bundle builder `build_pathways_bundle.py`,
`configs/pathways_16k.json` (constant mirror), bundle `dist/pathways_16k.tgz` + `dist/pathways_16k_manifest.json`, tests
`tests/test_pathways_16k.py` (41 tests; full suite keeps passing). Gitignored artifacts under
`runs/pathways_16k/` (merged base, windows, episode plan, retrieval store, smoke/sanity evidence,
per-condition checkpoints). Frozen suite v1 sha verified before/after (`d427378d…`); **v2 never
read**; no rental spend in this card; full 37.36M-token runs are NOT executed locally (3-min GPU
cap) — only 2-step smokes, a tiny-model sanity check and the base reproduction were run.

- **Base / ruler**: merged 16k cortex (`best.pt` sha `9ccb5a81…` + `sleep_lora.pt` merged exactly,
  `W' = W + 2·(A@B)ᵀ`; 33,694,208 params; state sha `47291386216a…`; merge verified against
  `OwnCortex(auto_lora=True)` max abs logit diff 2.0e-5). Merged base reproduces published frozen
  v1 exactly: **open 4/144** (NLL 6.4178), **MC 104/144**, **paraphrase 0/144** (NLL 11.5577),
  **lm_block BPB 1.3507** / top-1 0.3295; trainer-val NLL 3.6196 (bf16 grid). Eval scorer
  `FrozenScorer` = fp32 next-token log-probs fed to the same `score_span`/`score_candidates`/
  `lm_block` rows.
- **Dose / optimisation**: **9,120 steps × batch 16 × ctx 256 = 37,355,520 tokens = 10.0 % of the
  373,555,200-token base budget** (T3 trigger ≥ 37M), identical tokens/step and identical
  deterministic window stream for every condition; lr 3e-5 (100-step warmup, cosine to 0.1×lr),
  AdamW 0.9/0.95, wd 0.1, clip 1.0, bf16, L2-SP anchor 1e-3 to the merged base, retention guard
  `Δval NLL ≤ +0.02` with rollback (exact trainer grid, 1,474,560 tokens), seed 20261223.
- **Train-only data + guards**: 145,920 windows from `corpus_v2/v2_16k/train.bin` only (inside
  single train books; 59 windows containing frozen v1/v2 16-token shingles rejected at sampling;
  final shingle overlap **0/145,920**; book-id overlap `[]`). **Episodes** (`episodes.npz`,
  deterministic): 36,480 = 18,280 in-context copy (gold span repeated in a 64-token context
  passage from a different train location ≥ 1,024 tokens away + newline + masked 191-token body)
  + 18,200 masked-span (1–3 token spans, each masked token replaced by blank sentinel id **93
  (`~`)**, which occurs in train.bin but in **zero** v1 prompt/candidate/answer token ids;
  1 fallback); no template strings. **RETRO store**: 119,066 chunks of 48 tokens (stride 384)
  over train.bin, key = hashed TF-IDF unigram + 0.7·bigram vector (1,024 dims), 2 neighbours.
- **Conditions (same base/seed/data/budget)**: `c0_ntp` plain continued NTP (0 added params);
  `c1_objective` mixed objective 12 NTP + 4 episodes, loss `CE + 0.5·CE_ep`, no new arch (control
  `c1_randomspan` = same episodes with random train-span targets); `c2_copy` = `PointerCopyHead`
  **66,561 params** (rank-64 bilinear copy attention over prompt tokens, causal-inclusive;
  learned gate mixing `(1−g)·p_vocab + g·p_copy`, gate bias init −4.0 → g≈0.018) trained in-loop
  on the same mixed batch (control `c2_shuffled`; eval-time plug-ins `gateoff`, `gate1`);
  `c3_retro` = `RetroStack` **578,562 params** (2 gated cross-attn blocks dim 128, 4 heads after
  decoder blocks 1 and 4, zero-init gates → identity at init; neighbour embeddings; retrieval
  active in training and eval; training-query exclusion ±2,048 tokens same book) with controls
  `c3_random`, `c3_wrongbook` (25 % least-similar train books), `c3_noretrieval`, and eval-time
  plug-ins `c3_retro@{random,wrongbook,none}`.
- **Coverage diagnostics (reported before any claim)**: copyable coverage of frozen-v1 gold spans
  in the prompt = **0/144 cloze_open, 0/144 cloze_mc (0/144 any candidate span), 1/144 paraphrase
  (0.7 %)**; lm_block next-token-in-window **99.78 %** → the copy path cannot supply any v1
  cloze answer by construction, so C2's mechanism-sensitive readout is lm_block BPB + gate
  stats; retrieved-gold coverage computed per C3 eval. Pre-registered stats: audit two-test
  convention (paired book-cluster bootstrap CI + exact McNemar, Holm m=3 primary family
  `cloze_open` arm vs C0; Holm m=5 content-specific family; task CI, cluster sign-flip p,
  per-book, MDE 5.42/14.78 pp); bar = top-1 CI>0 AND McNemar Holm p<.05 AND NLL gain AND
  content-specific AND retention OK.
- **Local verification (this card)**: 2-step GPU smoke for all 9 conditions (batch 2; peak VRAM
  1.0–1.2 GB; ≤ 10 s; finite losses; `runs/pathways_16k/smoke/`); tiny random-init 40-step sanity
  (d 64, 2 layers, ctx 64) loss decreases for all 9 (`sanity.json`); base eval 25 s and base guard
  96 s on the RTX 3050 (steady-state train step 0.2–0.5 s per 4,096 tokens ≈ 8–20k tok/s);
  mini 2-step pipeline (c0/c2/c3 train → guard → eval → gateoff/gate1 → summarize) exercised in
  a temp dir; 41 unit/CPU tests (sentinel absence, episode masking/incopy, copy causality/gate
  mixture, retro identity at init, retrieval exclusion/wrong-book/random modes, tiny LoRA merge
  exactness, guard logic, bar/Holm logic, synthetic summarize end-to-end).
- **Status**: **no results yet** — the 37.36M-token runs require the rented 24 GB GPU session
  (`PATHWAYS_RUNBOOK.md`: upload `dist/pathways_16k.tgz`, `bash rental_pathways_run.sh`;
  expected ≈ 60–90 min ≈ US$0.5–1.5, suggested cap 2.5 h ≈ $2; download results JSON/MD, evals,
  guards, train JSONs, optional checkpoints). Suite v2 is eligible only if an arm clears the v1
  bar.

### 8k from-scratch plastic-pathway pretraining pilot — excitatory glutamatergic fast-weight block vs baseline vs generic fast-weight ablation (card `t_b68d52d0`) — bundle built & smoke-tested; rental execution pending

`plastic_8k.py` (subcommands `boundaries`/`windows`/`episodes`/`leakage`/`train`/`val`/`eval`/
`summarize`/`smoke`/`sanity`), 8k dev-ruler builder `build_gs_8k_dev.py` (frozen
`general_semantics_8k_dev_tasks.jsonl` + `.meta.json`, sha `013f9f75…`, 696 tasks from the 29
held-out v2_8k books = 13 val + 16 stream, asserted disjoint from train and v1/v2; 174
`cloze_open`, 174 `cloze_mc`, 232 `recall_far` (**primary**, fact 300–1000 tokens back),
87 `recall_near` control, 29 `lm_block` 8,192-token streaming blocks; **development ruler, not
frozen 16k v1**), protocol `plastic_8k_protocol.md`, runbook `PLASTIC_RUNBOOK.md`, one-shot
`rental_plastic_run.sh`, bundle builder `build_plastic_bundle.py`,
`configs/plastic_8k.json` + `configs/gs8k_dev.json` (constant mirrors), bundle
`dist/plastic_8k.tgz` (76.0 MB, 31 files, sha `c3e6ae34…`) + `dist/plastic_8k_manifest.json`,
tests `tests/test_plastic_8k.py` (16 tests; full suite keeps passing). Gitignored artifacts
under `runs/gs8k_dev/` (boundaries, windows, episodes, leakage, heldout_books) and
`runs/plastic_8k/` (smoke/sanity evidence). **v2 task file never opened; no rental spend;
no full-budget local training.** Follow-up architecture bet after the null 16k warm-start
pathways pilot: train backbone + plastic pathway **jointly from random init** at the cheaper
8k tier (same data/window stream/seed/token budget).

- **Arms (from scratch, from-scratch init seed 20261224, 8k CortexLM backbone 13,870,848
  params)**: `p0` plain 8k cortex (existing `rental_8k` config, d_ff 1536); `p0b`
  parameter-matched plain (d_ff 1704, **14,644,992** params, +0.09 % vs p1/p2); `p1`
  excitatory glutamatergic plastic pathway (**14,658,832** params, +787,984 = 2 side-path
  fast-weight layers after blocks 1 and 4, 4 heads d_k=d_v=64: non-negative softplus values,
  sparse k-WTA keys (32/64), NMDA coincidence write gate η=σ(a·q·k+b) (a init 1, b init −1),
  dual timescales λ_f 0.9 / λ_s 0.99 with CaMKII tag (λ_tag 0.995, η_s=η·tag/(tag+1)),
  divisive per-head write-mass normaliser, silent zero state, float32 plastic math);
  `p2` generic fast-weight ablation (same placement/dims/**exactly equal params**: plain
  linear-attention Hebbian S=λS+βvkᵀ, learnable per-head λ init 0.95 / β init 0.5, dense
  signed keys/values, count normaliser, no gate/sparsity/dual timescale/excitatory
  constraint). Eval-time plug-ins: `p1@{gateoff,gate1,stateoff,randomwrite}`,
  `p2@{stateoff,randomwrite}`.
- **Dose / data / optimisation**: **68,359 steps × 4,096 tokens = 279,998,464 tokens ≈ 280.0M
  (20.2 tok/param p0)**, identical for all arms; per step 8 NTP windows (8×256) + 2
  recall-heavy **1,024-token masked-recall episodes** carried across 4 chunks with gradients
  (BPTT; state reset per window/episode, detached between steps), loss `CE_ntp +
  1.0·CE_episodes`; episodes from `v2_8k/train.bin` only (sentinel id 93 `~`, no templates):
  slot 0 long-range (gold span repeated 300–1000 tokens earlier in the stream), slot 1
  short-range (8–186 tokens, attention-reachable); 136,718 episodes, 859 fallbacks (0.63 %).
  AdamW lr 5e-4 (500-step warmup, cosine to 5e-5), betas .9/.95, wd 0.1, clip 1.0, bf16,
  final-step checkpoint evaluated (no model selection), trainer-val NLL on `v2_8k/val.bin`
  (960-window grid) every 2,000 steps.
- **Guards**: train-only windows/episodes sampled inside recomputed train-book boundaries
  (232 books, drift −577 tokens) with 16-token shingle rejection vs the 29 dev books; final
  audit **0/546,872** NTP windows, **0/136,718** episode streams, 0 boundary violations
  (`runs/gs8k_dev/leakage.json`); dev ruler exact-boundary checked and frozen before any arm
  eval; sentinel never a gold id.
- **Pre-registered bar / stats**: paired book-cluster bootstrap CI (29 books, 4,000 resamples)
  AND task bootstrap CI excluding 0 AND Holm-adjusted (m=4: p1−p0, p1−p2, p2−p0, p0b−p0)
  exact McNemar p<.05 on `recall_far` top-1 for BOTH p1>p0 and p1>p2, plus no-harm on
  cloze_open/cloze_mc/recall_near top-1 and lm_block BPB; p1 must rely on the plastic state
  (learned > stateoff/gateoff/randomwrite); single-seed pilot → any positive labelled
  `PILOT_POSITIVE_PENDING_REPLICATION` requiring seed 20261225 replication; honest negative
  accepted. MDE n=232 at p=.03/.10/.50 = 4.43/7.80/13.00 pp.
- **Local verification (this card)**: 16 unit/CPU tests pass (frozen dev-ruler sha +
  boundaries + disjoint books, exact backbone-init identity with `train_cortex.CortexLM`,
  param counts, parallel fast-weight read == sequential reference float64, streaming carry and
  gateoff/stateoff plugs, episode materialization, shingle helper, tiny loss-decrease with
  non-zero gate gradients, eval-family end-to-end on a tiny model, synthetic summarize/verdict
  wiring, config mirror); tiny sanity (d 64, 2 layers, 40 steps) loss decreases p0/p1/p2;
  2-step GPU smoke per arm on RTX 3050 4 GB: finite losses, peak VRAM 0.64–1.01 GB, steady
  step 0.11 s (p0/p0b), 0.38 s (p1), 0.33 s (p2); extracted-bundle `build_gs_8k_dev.py --check`
  + tests pass inside the tgz.
- **Status**: **no results yet** — 4 × 280M-token runs need the rented 24 GB GPU
  (`PLASTIC_RUNBOOK.md`: upload `dist/plastic_8k.tgz`, `bash rental_plastic_run.sh`;
  estimated ≈ 2–3.5 h ≈ US$1.5–3, suggested cap 3.5 h ≈ $3; resumable every 1,000 steps;
  download results JSON/MD, evals, val, train logs, optional checkpoints). Suite v2 stays
  blind; frozen 16k v1 is the later 16k confirmation ruler.
- **Follow-up after the full rental run (card `t_14581379`)**: the full 280M-token 6L/8k pilot
  came back **NULL** (p0/p0b/p1/p2 all 11–12/232 `recall_far`; p1 vs p0 +0.43 pp, Holm p=1) and
  its baseline was confounded (`lm_block` BPB 2.09935 / val NLL 5.288773 for p0 vs 1.388 val
  BPB for the earlier 8k `rental_8k`, with `CE_ntp + 1.0·CE_episodes` giving episode tokens
  ~341× the per-token NTP weight and only 140M NTP tokens). The objective repair is
  pre-registered in `plastic_8k_obj.py` + `plastic_8k_obj_protocol.md` (4 × 280M arms:
  `obj-ntp-only` and `obj-ep-{0.0,0.01,0.1}` vs read-only parent λ=1.0; frozen ruler families
  + episode probe; validated rental bundle `dist/obj_rental_bundle.tgz`, not yet run). See the
  2026-12-25 "Latest additions" bullet.

### 8k plastic pilot addendum — async/delayed plasticity (chunk-commit C=64) vs exact sync control + chunkwise-parallel & VRAM/CUDA-async validation (card `t_cd6b1204`) — bundle built & smoke-tested; rental execution pending

`plastic_8k_async.py` (subcommands `smoke`/`sanity`/`bench`/`train`/`val`/`eval`/`summarize`),
`plastic_8k_audit.py` (VRAM / CUDA-async audit check script), protocol addendum
`plastic_8k_async_protocol.md`, runbook `PLASTIC_ASYNC_RUNBOOK.md`, one-shot runner
`rental_plastic_async_run.sh`, bundle builder `build_plastic_async_bundle.py`, config mirror
`configs/plastic_8k_async.json`, bundle `dist/plastic_8k_async.tgz` (76.0 MB, 42 files, sha
`14c33e45…`) + `dist/plastic_8k_async_manifest.json` (parent `dist/plastic_8k.tgz` untouched,
sha `c3e6ae34…`), tests `tests/test_plastic_8k_async.py` (20 tests). Gitignored evidence under
`runs/plastic_8k_async/` (`smoke/`, `sanity.json`, `audit.json`, `bench.json`). **v2 task file
never opened; no rental spend; no full-budget local training; suite v2 untouched.**

- **Arms** (same 8k backbone, data, 280.0M-token schedule, seed 20261224, frozen 8k dev ruler;
  both arms are the parent `p1` architecture/params (14,658,832; +787,984) with bit-identical
  init, differing only in read/write timing): `p1_sync` = exact sync control (= parent `p1`,
  immediate per-token writes; outputs/states/stats bit-identical to parent
  `FastWeightLayer`/`PlasticLM`; a completed parent `p1` checkpoint is reused when present);
  `p1_async` = **chunk-commit C=64** delayed plasticity — reads at every token use the fast and
  slow weight matrices + normalisers committed at the previous 64-token sub-chunk boundary
  (read staleness `t % 64 + 1` tokens: mean 32.5, max 64), writes commit at each sub-chunk
  boundary with the same λ-decay recurrence as sync (boundary states equal sync to float32
  rounding; deterministic single grid, no races/atomics). Short streams (<64 tokens, zero
  start state) give a zero plastic read by construction. Eval-time plugs on `p1_async`:
  `gateoff/gate1/stateoff/randomwrite`.
- **Pre-registered bar** (`plastic_8k_async_protocol.md`): primary endpoint `recall_far`
  span-exact top-1, Holm m=2 over `p1_async−p1_sync` and `p1_async−p0`; `p1_async` is justified
  iff it **beats or matches `p1_sync`** — superiority (cluster + task CI excluding 0, Holm
  McNemar p<.05) or non-inferiority (cluster CI lower bound > −5.0 pp and NLL/token cluster-CI
  upper bound < +0.10) — and does **no harm vs sync** on cloze_open/cloze_mc/recall_near
  top-1 or lm_block BPB; verdicts `ASYNC_JUSTIFIED_SUPERIOR` / `ASYNC_JUSTIFIED_NONINFERIOR` /
  `ASYNC_NULL_OR_WORSE` (honest negative; sync stays the default unless async is superior —
  no compute advantage was measured). Single seed; positives need seed 20261225 replication.
- **Chunkwise-parallel validation**: the parent already has the chunkwise form (inter-chunk
  state carry + intra-chunk masked decay-weighted matmuls, per-token gates/decays); verified
  rather than duplicated. Against slow token-by-token float64 references at real layer dims
  (4 heads, d_k=d_v=64, T=256): max abs diff **< 1e-5** on reads and weight matrices for p1
  sync, p1 chunk-commit (incl. partial sub-chunk T=100 and carried state) and p2 generic;
  normalisers (scale 15–67) < 1e-5 relative; parallel-vs-sequential gradients < 1e-4. Benchmark
  (`bench.json`, RTX 3050, B=8/T=256): p1 layer forward **15.7 ms vs 816 ms sequential (52×;
  131k vs 2.5k tok/s)**, fwd+bwd 55.5 ms vs 4.64 s (84×); p2 forward 10.6 ms vs 578 ms (54×),
  fwd+bwd 39.0 ms vs 2.14 s (55×); async chunk-commit fwd+bwd 1.0× sync in isolation but the
  full 8k step is ~1.7× slower (0.78–0.82 s vs 0.47 s per 4,096 tokens on the 4 GB card).
- **VRAM / CUDA-async audit** (`audit.json`): forward+backward of a full step with stats off =
  **0 host syncs** (no item/tolist/numpy/cpu/float, no device→host copy, no cuda.synchronize),
  independent of T=64/128/256; inner training loop stats-free (log steps only; stats-on = 26
  float()/chunk = 13 per layer); every forward tensor on GPU, fp32 plastic math, 0 float64,
  largest tensor = tied-head logits (B·T·V), no V×V; plastic state fp32 on GPU (B=1 262,240 B;
  B=8 2,097,920 B; 1,048,960 B/layer); AdamW moments fp32 on GPU (117.3 MB); decay buffers
  preallocated (345,868 B, stable across chunks); peak `torch.cuda.max_memory_allocated`
  **1,035.6 MB** for a full step; H2D 49,152 B/step; only non_blocking copies are pinned→device
  in `PinnedBatchPrefetcher`, bit-identical to the sync copy and 2-step training-equivalent
  (0 unpinned); checkpoint/resume exact (loss/param diff 0.0, config round-trips
  `plastic_async`/`plastic_async_chunk`).
- **Local verification**: 20 new CPU/GPU tests (both plastic modules: 36 tests pass, full suite
  keeps passing); tiny sanity (d=64, 2 layers, 40 steps) loss decreases for `p1_sync`
  9.011→7.447 and `p1_async` 9.012→7.417 with non-zero gate gradients and lag stats logged;
  2-step GPU smoke per arm: `p1_sync` losses [17.63838, 16.07142] (identical to parent p1
  smoke), steady 0.47 s/step, peak 1.01 GB; `p1_async` [17.63824, 16.07525], steady
  0.78–0.82 s/step, peak 0.87 GB; extracted-bundle `build_gs_8k_dev.py --check` (696 tasks,
  sha `013f9f75d411…`) + 36 tests pass inside the tgz; tiny-model train/val/eval/plug pipeline
  exercised end-to-end on the full 696-task ruler.
- **Status**: **no results yet** — the `p1_async` 280M-token run (plus `p1_sync`/`p0` when the
  parent run is not present) requires the rented 24 GB GPU (`PLASTIC_ASYNC_RUNBOOK.md`: upload
  `dist/plastic_8k_async.tgz`, `bash rental_plastic_async_run.sh`; ≈ 1.3–2 h ≈ US$0.7–1.8 with
  parent `p0`/`p1` results reused, suggested cap 2.25 h ≈ $2; standalone ≈ 2.5–3.5 h ≈
  US$1.3–3.2, cap 4 h ≈ $3.6; resumable every 1,000 steps).

### 8k plastic pilot extension — architecture-reform variants: attention→plastic replacement / attention-minimal window-32 backbone + generic ablations (card `t_aba6bdfd`) — bundle built & smoke-tested; rental execution pending

`plastic_8k_arch.py` (subcommands `train`/`val`/`eval`/`summarize`/`smoke`/`sanity`/`layout`),
protocol addendum `plastic_8k_arch_protocol.md`, runbook `PLASTIC_ARCH_RUNBOOK.md`, one-shot
runner `rental_plastic_arch_run.sh`, bundle builder `build_plastic_8k_arch_bundle.py`, config
mirror `configs/plastic_8k_arch.json`, bundle `dist/plastic_8k_arch.tgz` (76.0 MB, 42 files, sha
`cc3fc64b…`) + `dist/plastic_8k_arch_manifest.json` (parent `dist/plastic_8k.tgz` untouched, sha
`c3e6ae34…`), tests `tests/test_plastic_8k_arch.py` (18 tests). Parent module `plastic_8k.py`,
the core plastic block math and the frozen 8k dev ruler v1 are unchanged (bundle carries the
frozen parent files, verified against the parent manifest). Gitignored evidence under
`runs/plastic_8k_arch/` (`smoke/`, `sanity.json`). **v2 task file never opened; no rental spend;
no full-budget local training.**

- **Question / 3 pre-registered structural variants (4 new runs)**, all at the parent p1/p2
  parameter envelope **14,657,296–14,658,864 (±0.02 % of 14,658,832)**; `d_ff` solved per layout
  (iso-parameter, not iso-width): `p1_hybrid_replace` (V1 bio) — the attention sublayer of
  **blocks 1 & 4** (the parent p1 side-path placement) is removed and replaced by the unchanged
  bio `FastWeightLayer` in the attention slot (4/6 full-attention blocks; attention params
  −33.3 % = −1,181,184; attention bilinear FLOPs/token 0.79M vs 1.18M), MLPs + residuals kept
  in all 6 blocks, d_ff 1792, **14,657,296** params; `p1_attn_min` (V2 bio) — causal
  **local-window-32** attention in all 6 blocks (identical params; keys attended 30.06 vs 128.5,
  attention bilinear −76 %) plus a bio plastic layer **after every block** (6 layers, 2,363,952
  params) so the plastic state is the only long-range channel, d_ff 1194, **14,658,864** params
  (iso-parameter and attention-light, *not* total-FLOP-light: 32.12M vs 30.26M FLOPs/token at
  T=256; `recall_near` 120–220 tokens is no longer attention-reachable); `p2_hybrid_replace`,
  `p2_attn_min` (V3 generic ablations) — same layouts/dims/params with the parent p2 generic
  fast-weight block (separates architecture from biology). Comparators stay the parent arms
  p0/p0b/p1/p2; same 8k tokenizer, frozen windows/episodes, 68,359×4,096 = 279,998,464 tokens,
  seed 20261224, frozen 8k dev ruler (696 tasks, sha `013f9f75d411…`), plugs bio
  `{gateoff,gate1,stateoff,randomwrite}` / generic `{stateoff,randomwrite}`. Exact skeleton-init
  identity with `CortexLM(d_ff)`, plastic init stream identical to `plastic_8k.PlasticLM`, and
  bio/generic counterparts share identical initial weights.
- **Pre-registered bar** (`plastic_8k_arch_protocol.md`): primary endpoint `recall_far` top-1;
  Holm m=4 family {V1−p0b, V1−V3_hyb, V2−p0b, V2−V3_amin}; a bio arm clears iff gain vs **p0b**
  AND vs its generic counterpart (book-cluster + task bootstrap CI exclude 0, Holm McNemar
  p<.05) + no harm vs p0b on cloze_open/cloze_mc/recall_near top-1 (Holm m=4) and lm_block BPB
  + mechanism (learned > `@stateoff` and `@gateoff`); verdicts `ARCH_POSITIVE_PENDING_REPLICATION`
  / `HARM` / `NULL`; single seed (positives need seed 20261225 replication); honest negative
  accepted.
- **Local verification**: 18 new CPU tests pass (analytic params == built models; exact
  `CortexLM(d_ff)` skeleton init; plastic init stream == `plastic_8k.PlasticLM`; window-mask
  semantics; hybrid structure + gateoff == MLP-only reference; arch forward == parent when the
  reform is off; cfg/checkpoint round-trip; tiny train step with non-zero gate grads; tiny
  streaming eval on all 5 families; tiny sanity; synthetic summarize POSITIVE/NULL/HARM; parent
  module untouched; config mirror), parent 16 tests still pass, full suite keeps passing; tiny
  sanity (d 64, 6 layers, 40 steps) loss 9.02 → 7.33–7.37 for all 4 arms; 4-step GPU smoke on
  RTX 3050 4 GB: finite losses, peak VRAM 891–1,678 MB, steady **0.568 / 0.471 / 1.688 / 1.443 s**
  per 4,096-token step (hybrid bio/generic, attn-min bio/generic) vs parent p0 0.11 / p1 0.38 /
  p2 0.33 → FLOPs/token 30.80M / 30.48M / 32.12M / 31.14M; extracted bundle `build_gs_8k_dev.py
  --check` + 34 tests pass, frozen parent files match the parent bundle manifest.
- **Status**: **no results yet** — parent comparators (skipped when already complete) + 4 arch
  runs need the rented 24 GB GPU (`PLASTIC_ARCH_RUNBOOK.md`: upload `dist/plastic_8k_arch.tgz`,
  `bash rental_plastic_arch_run.sh`; parent ≈ 2–3.5 h + arch ≈ 6.5–11 h → one-shot ≈ 9.5–14.5 h
  ≈ US$5–13, suggested one-shot cap 14 h; Stage A = parent + V1 hybrid pair ≈ 4–6.5 h cap 6.5 h
  ≈ US$3–6; resumable every 1,000 steps). Suite v2 stays blind; frozen 16k v1 is the later 16k
  confirmation ruler.

### 8k plastic pilot extension — episode/objective reform: paraphrased + abstract (role-binding) episodes, `p1_mixed` vs `p1_literal_only` ablation, 8k development ruler v2 (`recall_para` / `recall_role`) (card `t_b6002d79`) — bundle built & smoke-tested; rental execution pending

`episodes_8k_ext.py` (`episodes`/`episodes-random`/`leakage`: deterministic extension episode
plans + audit), `plastic_8k_ext.py` (`train`/`val`/`eval`/`summarize`/`smoke`/`sanity`),
`build_gs_8k_dev_v2.py` (frozen 8k development ruler v2 + `--check`), protocol addendum
`plastic_8k_ext_protocol.md`, runbook `PLASTIC_EXT_RUNBOOK.md`, one-shot runner
`rental_plastic_ext_run.sh`, bundle builder `build_plastic_ext_bundle.py`, config mirrors
`configs/plastic_8k_ext.json` + `configs/gs8k_dev_v2.json`, bundle
`dist/plastic_8k_ext_episodes.tgz` (80.6 MB, 49 files, sha `2029b8a2154a…`) +
`dist/plastic_8k_ext_manifest.json` (parent `dist/plastic_8k.tgz` untouched, sha `c3e6ae34…`),
tests `tests/test_plastic_8k_episodes.py` (19 tests). Parent `plastic_8k.py` is extended only by
an optional `ep_streams` argument to `train_step_loss` and `recall_*` family dispatch in
`eval_family`; parent p1 architecture, block math, episode plan and frozen 8k dev ruler v1
(sha `013f9f75…`) are unchanged and the parent tests still pass. Gitignored artifacts under
`runs/gs8k_dev/ext/` (`episodes_ext.npz`, `episodes_ext_random.npz`, `leakage_ext.json`) and
`runs/plastic_8k_ext/` (`smoke/`, `sanity.json`). **v2 task file never opened; no rental spend;
no full-budget local training.**

- **Question / episode reform** (`plastic_8k_ext_protocol.md`): the parent episode objective is
  *literal* (gold span occurs identically earlier). This extension tests whether paraphrased and
  abstract episodes buy semantic generalisation beyond literal copy, and what they cost, at the
  parent budget (280.0M tokens = 68,359×4,096, seed 20261224, 8 NTP windows + 2×1,024-token
  episodes/step; p1 architecture unchanged). Plans are built ONLY from `v2_8k/train.bin` tokens +
  pre-registered markers (no v1/v2 book/task/template, no external text or model):
  **literal** (parent construction, long 300–1000 / short 8–186), **paraphrase** (gold word at
  `q`; earlier span is a *paraphrase variant* under `para_forms` = regular inflection rules
  forward+backward ∪ 59-family irregular table ∪ case variants ∪ 93-group synonym table; the
  exact gold token span is absent from the memory/attention region `[q−1000,q)` / `[q−256,q)`,
  so literal copy is impossible; slot-0 band 300–1000, slot-1 band 8–240 inside the final
  chunk), **abstract / role-binding** (6 pre-registered single-token role glyphs `# ^ < $ > \`
  bound as `glyph value \n` at permuted positions, K=6, value = unique non-STOP word span ≤3
  tokens; query `glyph ~` at `q−1`; long slot all bindings ≥300 tokens before `q`, short slot
  inside the final chunk), **random** control (gold = random train-only span absent from the
  stream). Mixed plan = stratified per slot `{literal×2, paraphrase×1, abstract×1}` per 4 steps:
  as built **literal 68,378 / paraphrase 34,180 / abstract 34,160** (136,718; 7,422 paraphrase
  episodes = 21.7 % are recorded degenerate literal fallbacks, 1,043 = 3.1 % abstract relaxed/wide,
  18 emergency fallbacks → effective 50.0 % literal / 19.6 % genuine paraphrase / 24.0 % strict
  role-binding / 5.8 % literal fallback).
- **Arms**: `p1_literal_only` = the **parent p1 run** (parent `episodes.npz`, 100 % literal;
  reused, not retrained); `p1_mixed` = p1 + mixed episodes; `p1_random_episodes` = p1 +
  random-target control; `p2_mixed` optional (p2 generic fast weights + mixed).
- **Ruler v2** (`build_gs_8k_dev_v2.py`; v1 read-only, sha-verified, copied verbatim; v1 file
  untouched): 1,102 tasks = v1's 696 + **`recall_para`** 232 (gold word at `q`; a paraphrase
  variant 300–1000 tokens earlier; gold absent from the 1000-token region and the whole stream;
  relations: morphological 167 / synonym 46 / orthographic-case 19; gold length 1/2/3 = 196/26/10;
  stream 329–1021 tokens) + **`recall_role`** 174 (role-binding construction on held-out book
  streams: 1,024-token stream, 6 bindings ≥300 tokens before the query at position 1023, unique
  target value; gold length 1/2/3 = 111/43/20; distance 328–1006). Both families are eval-only,
  exact token-boundary checked, no fallbacks.
- **Pre-registered bar**: confirmatory family Holm m=4 on top-1 (book-cluster + task bootstrap
  95 % CIs exclude 0 and exact McNemar Holm p<.05): c1 `p1_mixed−p1_literal_only` on `recall_para`
  (PRIMARY), c2 `p1_mixed−p1_random_episodes` on `recall_para`, c3 `p1_mixed−p1_literal_only` on
  `recall_role` (abstract mechanism), c4 `p1_mixed−p1_literal_only` on `recall_far` (retention);
  H1 cleared iff c1 and c2 clear; H2 iff c3; no-harm on cloze_open/cloze_mc/recall_near/recall_far
  (Holm m=2 per family) and lm_block BPB (block-bootstrap CI lower bound not >0); verdicts
  `PILOT_POSITIVE_PENDING_REPLICATION` / `PILOT_POSITIVE_WITH_HARM` / `HARM` / `NULL`; single
  seed (replication seed 20261225 before any claim); MDE `recall_para` n=232 ≈ 4.4–13 pp,
  `recall_role` n=174 ≈ 5.1–15 pp. `recall_role` is a format-transfer/mechanism family (the
  grammar is introduced by the reform, so literal-only/p0/p2 are at chance by design);
  `recall_para` is the primary endpoint.
- **Local verification**: plans audited (`leakage_ext.json`: 0/136,718 mixed + 0/136,718 random
  16-token shingles vs all 29 dev books, 0 boundary violations, 0 integrity failures, frozen
  v1/v2 template disjointness 0 role-glyph hits, no template string); **19 new CPU tests**
  (`tests/test_plastic_8k_episodes.py`, 36 s) + parent 16 tests + full suite pass; tiny p1 robust
  (`sanity.json`: loss 18.06 → 15.36, all 3 variants seen, gate grads non-zero); 2-step GPU smoke
  per arm on the RTX 3050 4 GB (bf16, from scratch): `p1_mixed` 18.69 → 18.05, `p1_random_episodes`
  18.21 → 17.31, `p2_mixed` 18.69 → 18.04; steady **0.41 / 0.42 / 0.33 s** per 4,096-token step
  (= parent p1 0.38 s / p2 0.33 s), peak VRAM 0.92–1.01 GB; extracted bundle `build_gs_8k_dev.py
  --check` + `build_gs_8k_dev_v2.py --check` + tests OK.
- **Status**: **no results yet** — the extension runs need the rented GPU
  (`PLASTIC_EXT_RUNBOOK.md`: unpack `dist/plastic_8k_ext_episodes.tgz` beside the already-run
  parent bundle, `bash rental_plastic_ext_run.sh`; core = 2×280M-token runs + v2 evals of
  `p1_literal_only`/`p1_mixed`/`p1_random_episodes` (+optional p0/p0b/p2) + plug-ins + summarize
  ≈ 2.5–3.7 h ≈ US$1.3–3.3, cap 4 h; with optional `p2_mixed` ≈ 3.5–5 h ≈ US$1.8–4.5, cap 5.5 h;
  resumable every 1,000 steps). Suite v2 stays blind; frozen 16k v1 is the later confirmation
  ruler.

### 2-layer minimal-cortex 8k plastic pilot — fast 2-min default smoke mode + full 140M option (card `t_247094ac`) — local build/tests/smoke + fast + exploratory mid runs done; full budget NOT run

`plastic_8k_2l.py` (`leakage`/`train`/`val`/`eval`/`summarize`/`smoke`/`sanity`/`layout`),
protocol addendum `plastic_8k_2l_protocol.md`, runbook `PLASTIC_2L_RUNBOOK.md`, one-shot
resumable runner `rental_plastic_2l_run.sh`, bundle builder `build_plastic_2l_bundle.py`,
config mirror `configs/plastic_8k_2l.json`, bundle `dist/plastic_8k_2l.tgz` (76.1 MB, 53
files, sha `ba847bda…`) + `dist/plastic_8k_2l_manifest.json` (parent `dist/plastic_8k.tgz`
untouched, sha `c3e6ae34…`), tests `tests/test_plastic_8k_2l.py` (20 tests). Built on the
frozen parent module `plastic_8k.py` (unchanged primitives; the committed parent module also
carries the sibling ext card's optional `ep_streams` argument; parent 16 tests still pass).
Gitignored evidence under `runs/plastic_8k_2l/` (`smoke/`, `sanity.json`, `leakage_2l.json`,
`fast/`). **No rental spend; no remote push; frozen 8k dev ruler v1 and v1/v2 books/tasks
untouched; v2 task file never opened.**

- **Role / model**: cheap **minimal-cortex** mechanism & iteration harness — 8k `CortexLM`
  shrunk to **2 layers** (d_model 384, 6 heads, d_ff 1536, ctx 256, vocab 8192, learned pos,
  tied embeddings, exact `CortexLM` skeleton init) to prototype the integrated plastic
  mechanism faster and with fewer attention shortcuts. **Not evidence about scaling** — never
  compare absolute numbers with the 6-layer 280M-token runs. Placement fix (2 layouts):
  **fill** = plastic side-path after BOTH blocks (`attn→plastic→attn→plastic`, parent
  `FastWeightLayer` bio math / generic ablation); **replace** = block 1's attention sublayer
  replaced by the plastic block (`attn→plastic`, MLPs+residuals kept). 6 arms: `2l-p0`
  6,786,816; `2l-p0b` 7,574,784 (d_ff 2049, param-matched to ±16); `2l-p1` bio fill 7,574,800
  (+787,984); `2l-p2` generic fill 7,574,800; `2l-p1-replace` bio 6,590,216 (+393,992,
  fewer than `2l-p0`); `2l-p2-replace` generic 6,590,216. Same data (frozen parent windows +
  **literal-only** masked-recall episodes — no paraphrase/abstract mixture, identical per
  arm), 8k tokenizer, seed 20261224, loss/AdamW/clip/bf16 rules; 16-token shingle audit
  0 hits for both budget prefixes (fast 0/2,400 windows + 0/600 episodes; full 0/273,432 +
  0/68,358; 0 boundary violations).
- **Budgets** (`--budget fast|full`, default `fast`): **fast** = 300 × 4,096 = **1,228,800
  tokens** (0.16–0.18 tok/param; warmup 30), fixed from the measured 4-step GPU smoke so the
  slowest arm trains in ≤ 120 s on the local RTX 3050 (`2l-p1` 0.326 s/step; plain arms
  0.057–0.059 s/step — plastic Python/kernel-launch overhead dominates, so the budget is 300
  steps, not 1,000–2,000). Labelled **plumbing/mechanism smoke pilot ONLY — far below
  Chinchilla (~140M for 7.57M), NOT semantic evidence**; verdict is always
  `FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE` (scientific verdict reported separately). **full**
  = 34,179 × 4,096 = **139,997,184 tokens** (~140M = 20.6 tok/param for `2l-p0`, 18.5 for the
  7.57M fill arms; warmup 500), selectable with `--budget full`; artifacts under
  `runs/plastic_8k_2l/full/`, resumable checkpoint every 1,000 steps, chunkable locally with
  `--max-seconds`/`--resume`.
- **Pre-registered bar** (`plastic_8k_2l_protocol.md`): primary `recall_far` span-exact top-1,
  Holm m=6 family `{2l-p1−2l-p0, 2l-p1−2l-p2, 2l-p1-replace−2l-p0, 2l-p1-replace−2l-p2-replace,
  2l-p2−2l-p0, 2l-p0b−2l-p0}` (book-cluster + task bootstrap CIs exclude 0, exact McNemar
  Holm p<.05); no-harm vs `2l-p0` on `cloze_open`/`cloze_mc`/`recall_near` (Holm m=5) and
  `lm_block` BPB; positive also requires gate diagnostics `ENGAGED_WITH_STATE_USE` (stateoff
  or gateoff plug-in shows a loss). Gate/openness classes distinguish
  `NOT_ENGAGED_GATES_CLOSED` (tail gate η<0.05) / `GATES_SATURATED_NO_SELECTIVITY` (>0.95) /
  `ENGAGED_WITH_STATE_USE` / `ENGAGED_NO_GAIN_CAPACITY_OR_UNDERPOWERED`; floor-aware MDE
  reported when `2l-p0` is near floor (at p0=0 the normal-approx MDE degenerates; exact
  McNemar after Holm m=6 needs ≥ 8 net discordant gains with zero losses = 3.45 pp on 232).
  Verdicts (full): `PILOT_POSITIVE_PENDING_REPLICATION` / `HARM` / `NULL`; single seed
  20261224, positives need seed 20261225 replication.
- **Local verification**: 20 CPU tests pass (`tests/test_plastic_8k_2l.py`, 49 s; parent 16
  pass); tiny 2-layer sanity loss 9.01 → 7.40–7.45 all 6 arms, gate/scale grads non-zero;
  4-step GPU smoke per arm (RTX 3050 4 GB): steady **0.059 / 0.057 / 0.326 / 0.256 / 0.182 /
  0.144 s/step**, peak VRAM **404–686 MB** (well under 1 GB); extracted bundle manifest shas,
  `build_gs_8k_dev.py --check`, 2L 20 tests + parent 16 tests OK.
- **Fast-mode run done locally (non-evidential)**: train **20.1 / 25.2 / 101.2 / 77.7 / 57.7 /
  45.9 s** per arm (all ≤ 120 s), val 1.0–3.2 s, frozen-ruler eval 11.6 / 11.1 / 64.6 / 45.8 /
  39.3 / 29.1 s, 12 plug-in evals; results `plastic_8k_2l_results_fast.{json,md}`: all arms
  `recall_far` 0/232 (floor), `cloze_mc` 21–26 %, `cloze_open`/`recall_near` 0 %, `lm_block`
  BPB 2.619–2.631, val NLL 6.695–6.725; gates open (tail mean η ≈ 0.286–0.290, slow gate
  ≈ 0.276, ‖S‖ non-zero) but plug-in diffs ≈ 0 → `ENGAGED_NO_GAIN_CAPACITY_OR_UNDERPOWERED`
  — expected for a 1.23M-token smoke, not semantic evidence. **Full 140M-token runs NOT
  executed locally; rental pending** (`PLASTIC_2L_RUNBOOK.md`: unpack
  `dist/plastic_8k_2l.tgz`, `bash rental_plastic_2l_run.sh`; ≈ 1.5–2.2 h ≈ US$0.8–2.0 on a
  4090, cap 3 h; local chunked full run ≈ 9.7 h).
- **Exploratory mid-budget run done locally (2026-12-24; NOT pre-registered)**: a `mid` budget
  (4,883 × 4,096 = **20,000,768 tokens** = 2.64 tok/param, ~1/7 of full) was added **only inside
  the isolated snapshot** `_archive/local_snapshots/plastic_8k_2l_20261224/` (repo/protocol untouched) and run chunked on
  the RTX 3050 in 150 s slices; train 322.6 / 396.4 / 2,252.4 / 1,195.2 / 877.7 / 696.3 s per
  arm, val 1.6–3.3 s, evals 10.6–57.6 s, 4 plug-in evals; results
  `_archive/local_snapshots/plastic_8k_2l_20261224/plastic_8k_2l/plastic_8k_2l_results_mid.{json,md}` (exploratory,
  non-evidential):
  | arm | recall_far | cloze_mc | lm_block BPB | val NLL |
  |---|---|---|---|---|
  | 2l-p0 | 0/232 | 54/174 (31.0%) | 2.3157 | 5.8930 |
  | 2l-p0b | 0/232 | 57/174 (32.8%) | 2.3087 | 5.8710 |
  | 2l-p1 | 0/232 | 60/174 (34.5%) | 2.3555 (+0.040 harm) | 5.8573 |
  | 2l-p2 | 0/232 | 62/174 (35.6%) | 2.3466 (+0.031 harm) | 5.8250 |
  | 2l-p1-replace | 1/232 | 63/174 (36.2%) | 2.3108 | 5.8804 |
  | 2l-p2-replace | 8/232 (3.5%) | 58/174 (33.3%) | 2.2967 | 5.8311 |
  `cloze_open` 0/174 and `recall_near` ≤3/87 everywhere; no arm clears the bar. Directional
  oddity: generic `2l-p2-replace` 8/232 vs bio `2l-p1-replace` 1/232 (McNemar p=.0156, Holm
  p=.094, not cleared). Mechanism class flips to `ENGAGED_WITH_STATE_USE` at this budget
  (plug-in deltas non-zero) but recall is still absent. **Not semantic evidence; full 140M runs
  still NOT executed.**
- **Post-hoc gate-selectivity diagnostic (fast + mid; non-evidential)**: `posthoc_gate_selectivity_2l.py`
  feeds 116 `recall_far` dev tasks (29 books; 72,057 tokens/condition) under true / wrong-book
  (closest-length different book) / shuffled-ids / random-ids. Gates are content-insensitive at
  both budgets: mid `2l-p1` fill L0 η/head true `[0.363, 0.321, 0.267, 0.268]` vs wrong-book
  `[0.363, 0.321, 0.267, 0.268]` (Δ ≤0.0002, 29-book cluster CIs include 0), shuffled same
  within ~0.0005; mid `2l-p1-replace` true `[0.222, 0.284, 0.259, 0.306]` vs wrong-book
  `[0.222, 0.285, 0.260, 0.306]` (Δ ≤0.0013, CIs include 0); random-ids shifts some heads
  ±0.05–0.18 (distribution shift, no collapse to 0). Gates act as learned per-head biases, not
  selective coincidence detectors.
- **Gate-selectivity rerun — fast run DONE: honest negative (mechanism-only)** (`plastic_8k_2l_gate.py`,
  `posthoc_gate_selectivity_2l_gate.py`, commit `c38e171` + results commit, card `t_a1582744`):
  GateFeatureLayer adds a causal key-memory state with direct `[cos(q,k_mem), L2(q,k_mem),
  cos(q,k_t)]` gate inputs; gate-only AdamW group (`p1_gate5x` 5×, `p1_gate10x` 10×) warmup 0,
  wd 0; train-only wrong-book + shuffled negatives with gate BCE (λ=1.0) + readout InfoNCE
  (λ=0.5, τ=1.0); ablation `p1_gate5x_noneg`; 7,574,816 params (+16), +2.0% FLOPs; old arms
  unchanged; 23 CPU tests (+20 parent pass), 0 leakage hits (fast 0/600+0/600, full
  0/68,358+0/68,358 negatives), clean 3-step smoke (0.746/0.717/0.413 s/step; peak VRAM
  1410/1405/833 MB). All three arms completed the fast 300-step budget (train 235/220/135 s)
  with frozen-ruler evals + 4 plugs; results `plastic_8k_2l_gate_results_fast.{json,md}`,
  selectivity JSONs `runs/plastic_8k_2l_gate/gate_selectivity/*.json`. **All arms
  NON-SELECTIVE** (post-hoc `recall_far`, 116 tasks, 29-book CIs): `p1_gate5x` Δ(true−wrong_book)
  −0.0003…−0.0005 and Δ(true−shuffled) +0.0001 (all CIs include 0), `p1_gate10x` same
  (−0.0008…−0.0002 / +0.0000…+0.0004, CIs include 0), `noneg` 2/8 heads tiny shuffled-only
  Δ ≈ +1.7e-4 (CI lo 2e-5; wrong-book CIs include 0; `PARTIAL_SELECTIVE_ONE_CONTROL`, not
  success); baseline `2l-p1` same null pattern (Δ ≤0.0008). Gates non-saturated η ≈ 0.33–0.34
  (none ≤0.02 or ≥0.98). Why: gate BCE stayed 0.62–0.67 (chance 0.64), InfoNCE 0.77–1.29
  (3-way chance 1.099), and train-time query-memory cos is *higher* for shuffled than true
  context (0.46 vs 0.31 at step 300) — permuted within-book repeats raise key-memory overlap.
  Ruler (non-evidential): `recall_far` 0/232 all arms (floor), `cloze_mc` 44/44/40 vs 39
  baseline, `lm_block` BPB 2.6284/2.6282/2.6252 vs 2.6274, val NLL 6.7158/6.7129/6.7090 vs
  6.7156; plugs top-1 diff 0.00 pp, only `gateoff` NLL/token +0.0036/+0.0056 with CI
  excluding 0. **No rental spend; no remote push; frozen 8k dev ruler v1/v2 and 16k v1/v2
  untouched.**

### E1 oracle-memory ceiling — can the 2L/8k model exploit directly supplied target spans? (card `t_d0b7cb05`)

Motivation: `neuroscience_memory_review.md` E1. `oracle_memory_ceiling.py` (+
`oracle_memory_ceiling_protocol.md`, `ORACLE_MEMORY_CEILING_RUNBOOK.md`,
`configs/oracle_memory_ceiling.json`, `tests/test_oracle_memory_ceiling.py` 15 CPU tests,
`local_oracle_memory_ceiling_run.sh`; results `oracle_memory_ceiling_results_fast.{json,md}` +
`oracle_memory_ceiling_results_mid.{json,md}`). Parent modules and frozen v1/v2 suites untouched
(v2 never opened); local only (RTX 3050 4 GB), single seed 20261224, no rent, no push.

- **Task (exact-copy ceiling, not semantics)**: markers `KEY=149`, `QUERY=150`, `ANS=151`,
  `PAD=152` (single vocab ids with **0 occurrences** in train.bin 49,219,644 tokens and the 29
  dev books 6,376,710 tokens); template `A(120 tok) [KEY] slot(L) [QUERY] A(120) [ANS] -> T(L)`
  (`L ∈ {1,2,3}`, prompt 243+L, example 243+2L ≤ 249 ≤ 256; answer loss at positions
  242+L…242+2L-1). Conditions with identical query/answer positions: `oracle` slot = T;
  `wrong_book` slot = W (same L, different book, W ≠ T); `shuffled` slot = perm(T) (L=2 swap,
  L=3 left rotation; `perm(T) ≠ T` enforced; L=1 has no non-identity permutation → excluded
  from the shuffled comparison, `L≥2` subset 232); `none` slot = `[PAD]×L`.
- **Plans / audit**: deterministic train plan 39,128 episodes (`train.bin` only; 39,064
  training + 64 never-trained probe episodes; `L` 13,045/12,911/13,108; `SeedSequence
  [20261224, 1, i]`; reject dev-shingle hits) + dev plan 348 examples = 29 books × 12
  (4 per L per book; eval-only, never trained on). 16-token shingle audit of **all 4 condition
  streams** of every train-plan episode vs the 29 dev books: **0 hits** (fast 0/9,600, mid
  0/156,256, probe 0/256, full plan 0/156,512), 0 boundary/marker/perm violations, 0 dev-plan
  violations. Smoke: 0.074/0.161/0.116 s/step, peak VRAM 407/726/532 MB for
  `oracle-2l-p0`/`oracle-2l-p1`/`oracle-2l-p1-replace` (unchanged parent models, init bitwise
  equal to parent arms; 6,786,816 / 7,574,800 / 6,590,216 params).
- **Training**: 4,096 tokens/step = 8 frozen parent NTP windows + 8 oracle episodes (single
  256-token chunk, fresh state), 50/50 token mix; loss `CE_ntp + 1.0·CE_oracle_answer`; AdamW
  5e-4→5e-5 cosine, wd 0.1, clip 1.0, bf16 autocast, fp32 plastic math, from scratch.
  Fast = 300 steps (1,228,800 tokens, warmup 30, `FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE`);
  **mid** = 4,883 steps (20,000,768 tokens, warmup 300, isolated snapshot under
  `runs/oracle_memory_ceiling/exploratory_mid_snapshot/` with `snapshot_manifest.json` hashes +
  code copy, **NOT pre-registered**, `EXPLORATORY_MID_NOT_PREREGISTERED`).
- **Fast smoke (non-evidential)**: `oracle-2l-p0` 9/348 oracle vs 6/348 wrong_book, 6/348 none
  (`ORACLE_MEMORY_NOT_USABLE`, P1 +0.86 pp CI [0, 2.01] p=.25); `oracle-2l-p1` 6/348 vs 7/7
  (`NOT_USABLE`); `oracle-2l-p1-replace` 13/348 (all `L=1`) vs 3/1 (`ORACLE_MEMORY_PARTIAL`,
  P1 +2.87 pp CI [1.15, 5.17] Holm p=.0055, P3 +3.45 pp CI [1.15, 6.03] Holm p=.0055, P2 `L≥2`
  0 vs 0 not cleared). Nothing at `L≥2` is learned in 300 steps; ruler v1 no harm (cloze_mc
  29.3% vs parent 20.7–22.4%; BPB 2.58–2.60 vs 2.62–2.63).
- **Exploratory mid (decisive reading, NOT pre-registered)**: all three arms
  **`ORACLE_MEMORY_USABLE`** on the 348 held-out dev examples —

  | arm | oracle span-exact | first-tok | wrong_book | shuffled `L≥2` | none | P1/P2/P3 (Holm m=3) |
  |---|---|---|---|---|---|---|
  | `oracle-2l-p0` | 330/348 = 94.8% (NLL/tok 0.486) | 98.6% | 0/348 | 0/232 | 0/348 | +94.83/+93.10/+94.83 pp; cluster CI [92.82,96.84]/[90.09,96.12]/[92.82,96.84]; task CI lower ≥89.66; p≈0 → cleared |
  | `oracle-2l-p1` | 333/348 = 95.7% (0.485) | 98.0% | 0/348 | 0/232 | 0/348 | +95.69/+94.40/+95.69 pp; cluster CI [93.68,97.70]/[90.95,97.41]/[93.68,97.70]; p≈0 → cleared |
  | `oracle-2l-p1-replace` | 329/348 = 94.5% (0.469) | 98.6% | 0/348 | 0/232 | 0/348 | +94.54/+92.24/+94.54 pp; cluster CI [92.24,96.55]/[89.22,95.26]/[92.24,96.55]; p≈0 → cleared |

  By `L` (oracle): `L=1` 98.3/98.3/99.1%, `L=2` 95.7/96.5/94.0%, `L=3` 90.5/92.2/90.5%.
  Train-domain probe (64 never-trained episodes): oracle acc 0.0% → 0.19 @250 → 0.80 @1,000 →
  final 0.953/0.984/0.984; `wrong_book`/`none` stay 0.0; `shuffled` 0.391–0.422 (= the `L=1`
  identity third); CE/tok oracle 0.60/0.60/0.57 vs wrong_book 13.04/12.92/12.88 vs none
  10.86/10.04/10.10. **Reading: `PLAIN_ARM_EXPLOITS_SUPPLIED_MEMORY_BACKBONE_OK_DELIVERY_SELECTIVITY_IS_THE_BOTTLENECK`**
  — the 2L backbone and objective can exploit directly supplied memory; the earlier 2L recall
  failure is memory delivery/selectivity, not "the backbone cannot use memory". E2/E3 follow.
- **Gate / plastic diagnostics (diagnostic only)**: gates open (η tail 0.286 / 0.296; slow gate
  0.267 / 0.277); dev-oracle plugs `p1`: learned 95.7% vs `gateoff` 95.4% (+0.29 pp, cluster CI
  [−0.58, 1.15], McNemar p=1; NLL +0.023 worse without gates CI [0.008, 0.043]), `gate1` 95.4%
  (+0.29 pp, p=1), `randomwrite` 95.4% (+0.29 pp, p=1), `stateoff` identical; `p1-replace`:
  learned 94.5% vs `gateoff` 93.7% (+0.86 pp, CI [−0.29, 2.01], p=.375), `gate1` 94.8% (−0.29
  pp), `randomwrite` 94.2%, `stateoff` identical. The plastic state adds ≤ ~0.02–0.04 NLL/tok
  and no detectable top-1: the oracle copy is attention-driven; bio fill ≈ plain (95.7% vs
  94.8%, 3 tasks).
- **Frozen 8k dev ruler v1 (no-harm)**: no harm for any arm at either budget. At mid all arms
  are *better* than the parent same-budget baseline: `cloze_mc` 86/88/82 of 174 (49.4/50.6/
  47.1%) vs 54/60/63 (31.0/34.5/36.2%); `recall_far` 11/12/11 of 232 vs 0/0/1; `recall_near`
  5/87 each vs 0/0/1; `lm_block` BPB 1.893/1.905/1.918 vs 2.316/2.356/2.311 (−0.39…−0.45, CIs
  exclude 0); `cloze_open` 1/1/0 of 174 vs 0/0/0 — the oracle-copy+NTP objective is also a
  better NTP curriculum at this budget (secondary, exploratory, not a pre-registered claim).
- **Timing**: mid train 270.8/623.0/396.4 s (≤150 s chunks, `--resume`), eval 14.4/60.4/37.8 s,
  plugs 35.6–62.3 s each; fast train 30.8/50.7/40.8 s. **Caveats**: single seed 20261224; mid
  ~7× below the 140M budget and NOT pre-registered; exact-copy toy task (single pair, no
  interference/selection) — a ceiling, not semantics; fast (1.23M tokens) shows no usable
  signal (copy circuit forms between ~1.2M and 20M tokens). Any positive needs seed 20261225 +
  full budget replication; nothing here is evidence about the 6L/16k models or general semantics.
  Snapshot note: the mid code copy differs from the final module only in a reporting-only
  `parent_baseline_eval` archive-path lookup added after the runs (the parent mid baseline was
  moved under `_archive/local_snapshots/plastic_8k_2l_20261224/` by the cleanup commit).

### E2 pattern separation / completion testbed — k-WTA(32/64) codes overlap at ~0.50; sparse high-d codes + cleanup readout win (synthetic); fast 2L/8k port at floor (card `t_dfc29030`)

Motivation: `neuroscience_memory_review.md` E2, after E1 (mid: the 2L/8k backbone can exploit
supplied memory at 94.5–95.7% → delivery/selectivity is the bottleneck). `pattern_separation_completion.py`
(+ `pattern_separation_completion_protocol.md` pre-registered before any run, `configs/pattern_separation_completion.json`,
`tests/test_pattern_separation_completion.py` 27 CPU tests; results `pattern_separation_completion_results.{json,md}`)
and the isolated port `oracle_memory_ceiling_e2.py` (+ `configs/oracle_memory_ceiling_e2.json`,
`tests/test_oracle_memory_ceiling_e2.py` 10 CPU tests; `oracle_memory_ceiling_e2_results.{json,md}`).
Synthetic testbed only: no text/dev/frozen-suite files read; **no training anywhere** (all codes are
fixed random projections); parent modules and frozen v1/v2 untouched; local only (no rent, no push).

- **Testbed (deterministic, CPU, 5 worlds, master seed 20261224)**: stored raw patterns are binary
  `1024-d` with `32` active (`3.125%`); **overlap rungs** `ρ∈{0, 0.1, 0.2, 0.4}` = shared core of
  `round(ρ·32)` active dims common to the store (+ random complement; measured input overlap
  0.032/0.119/0.207/0.417); **capacity** `N∈{8,16,32,64,128,256}` nested prefixes; **key→value**
  memory (value = the stored pattern itself): Hebbian `S=Σ v_i k_iᵀ` with the parent's normalized
  coincidence read `r = S c / (Σ k_i·c + ε)` for non-negative sparse keys, plain `r = S c` for dense
  signed, or generic Δ-rule `S ← S + η(v_i − S k_i)k_iᵀ` (`η=1`); **partial cue** = mask
  `round(m·32)` of the probed item's active bits, `m∈{0, 0.25, 0.5}` (eval streams disjoint from
  store streams); decode: top-1 = `argmax_i cos(r, v_i)`, **full-pattern exact** = top-32 dims of `r`
  equal the stored support, NLL = `−log softmax_i(10·cos)_j`. **Readouts**: `raw` linear state read;
  `completion_iter3` = 3× (`top-a` binarize → re-encode with the same encoder → re-read), no stored
  dictionary lookup. **Codes**: `current_kwta64` (d=64, k=32, k/d=0.5; parent `FastWeightLayer` bio key
  ops = Gaussian projection → softplus → top-k → L2 norm, unit-tested equal to the parent key path),
  `sparse_highd_256_16` (k/d 0.0625), `sparse_highd_512_16` (k/d 0.03125), `generic_delta` (dense
  signed d=64, Δ-rule), controls `random_projection_dense64`, `orthogonal_sparse_256_16`
  (QR-orthonormalized projection), `random_codes_256_16` (random codebook floor).
- **Separation (N=32 store, mean pairwise code cosine over 5 worlds; input overlap in brackets)**:

  | config | ρ=0 (distinct) | ρ=0.1 | ρ=0.2 | ρ=0.4 (similar) | margin ρ.4−ρ0 | d′ | support overlap (ρ=0 / ρ=.4) | pigeonhole floor |
  |---|---|---|---|---|---|---|---|---|
  | `current_kwta64` | **0.496** | 0.540 | 0.576 | **0.653** | +0.157 | 2.48 | 0.508 / 0.635 | 0.484 |
  | `sparse_highd_256_16` | **0.070** | 0.092 | 0.129 | **0.229** | +0.160 | 1.98 | 0.070 / 0.219 | 0.032 |
  | `sparse_highd_512_16` | **0.039** | 0.054 | 0.086 | **0.169** | +0.130 | 1.85 | 0.039 / 0.162 | 0.000 |
  | `generic_delta` | 0.033 | 0.124 | 0.196 | 0.402 | +0.369 | 3.22 | dense | — |
  | `random_projection_dense64` | 0.032 | 0.122 | 0.193 | 0.402 | +0.370 | 3.04 | dense | — |
  | `orthogonal_sparse_256_16` | 0.072 | 0.096 | 0.133 | 0.208 | +0.136 | 1.70 | 0.072 / 0.201 | 0.032 |
  | `random_codes_256_16` | 0.064 | 0.062 | 0.062 | 0.064 | −0.001 | −0.01 | — | — |

  The current 32-of-64 non-negative sparse code sits at its **analytic floor** `max(0, Nk/d−1)/(N−1)`
  = 0.484 for *any* 32-of-64 code assignment (learned or random): at 50% active, "distinct" contexts
  already share half their active dims. Dense signed 64-d codes and sparse high-d codes are far
  lower; the orthogonalized projection changes little (0.208 vs 0.229). Separation contrasts vs
  current at ρ=0.4 (pair bootstrap, 2,480 pairs): reductions +0.424 (256/16), +0.485 (512/16), +0.251
  (generic) — item CIs [0.420,0.428]/[0.480,0.489]/[0.247,0.256], world-cluster CIs exclude 0, all ≥
  the 0.20 bar → **cleared**.
- **Operating point (ρ=0.4, cue mask 0.25, N=32; 160 paired probes; chance top-1 = 3.1%)**:

  | config | readout | top-1 | full-pattern exact | NLL |
  |---|---|---|---|---|
  | `current_kwta64` | raw | 53.8% | **0.0%** | 3.367 |
  | `current_kwta64` | completion_iter3 | 4.4% | **0.0%** | 3.467 |
  | `sparse_highd_256_16` | raw | 97.5% | 10.0% | 2.888 |
  | `sparse_highd_256_16` | completion_iter3 | 25.6% | **11.2%** | 3.247 |
  | `sparse_highd_512_16` | raw | 98.8% | 28.1% | 2.676 |
  | `sparse_highd_512_16` | completion_iter3 | 53.1% | **41.2%** | 2.856 |
  | `generic_delta` | raw | 73.8% | 20.6% | 1.190 |
  | `generic_delta` | completion_iter3 | 38.1% | **18.1%** | 3.665 |
  | `random_projection_dense64` | raw / comp | 99.4% / 10.6% | 3.8% / 1.2% | 3.024 / 3.405 |
  | `orthogonal_sparse_256_16` | raw / comp | 98.8% / 36.9% | 13.8% / 21.2% | 2.817 / 3.139 |
  | `random_codes_256_16` (floor) | raw | 5.0% | 0.0% | 3.477 |

  **Primary endpoint** (completion_iter3 full-pattern exact vs `current_kwta64` 0/160, Holm m=3):
  256/16 18/160 (11.2%) +11.25 pp, task CI [6.88, 16.25], cluster CI [6.25, 16.88], McNemar 8e-6 →
  **cleared**; 512/16 66/160 (41.2%) +41.25 pp, CI [33.75, 48.75], p≈0 → **cleared**; generic 29/160
  (18.1%) +18.12 pp, CI [12.5, 24.38], p≈0 → **cleared**. Raw-readout full exact: 10.0% / 28.1% /
  20.6% vs 0.0% (all cleared, p ≤ 3e-5). Top-1 contrasts: +43.8 / +45.0 / +20.0 pp (all cleared);
  raw NLL −0.48 / −0.69 / −2.18 vs current. **Verdict: `SUPPORTED_CURRENT_CODES_HIGH_OVERLAP_SPARSE_HIGHD_WINS`**;
  winner **`sparse_highd_512_16`** (highest completion full-pattern exact; clears both separation
  and completion). **Readout gain** (completion vs raw, within condition, Holm m=4): **HELPS only
  `sparse_highd_512_16`** +13.12 pp (task CI [7.5, 19.4], cluster CI [8.1, 18.1], McNemar 4.9e-5,
  Holm 2e-4); neutral for 256/16 (+1.25 pp, p=.5), generic_delta (−2.50 pp, p=.42; task CI includes
  0) and current (0/0); top-1 of the hard-cleanup readout *drops* for weaker codes (current 53.8→4.4%,
  256/16 97.5→25.6%) because a wrong top-a binarization poisons the re-query — cleanup only pays when
  the first read is already accurate.
- **Controls (operating point)**: shuffled cue / wrong memory / no memory / `random_codes` all at
  chance (top-1 1.2–5.0%, full-pattern exact 0.0%, NLL 3.47–4.26). **Geometry-only reference**:
  random k=16-of-256 codebook with a masked-code cue identifies the item 100% at N=32 at every mask
  (the sparse encoders' raw top-1 97.5–98.8% is near that geometry ceiling; full-pattern exact is
  limited by cue encoding + value-space crowding, not by item ID).
- **Capacity (full-pattern exact, mean over worlds; ρ=0 / mask 0 unless noted)**:
  `current_kwta64` **0.000 in every cell** (all ρ, masks, N=8…256 — top-a decode of a convex
  mixture with ~0.5 pairwise weights fails even at N=8); 256/16 ρ=0,m=0 1.00 at N=8–32, 0.98@64,
  0.38@128, 0@256; 512/16 1.00 at N=8–64, 0.99@128, 0.63@256; generic_delta 1.00/1.00/0.66/0.39/0.18/0.09
  (N=8→256, d=64 rank-limited); dense64 1.00/1.00/0.66/0.28/0/0. With a 25% mask at ρ=0.4: 256/16
  raw 0.75/0.56/0.22/0… and completion 0.88/0.69/0.22/0…; 512/16 raw 0.88/0.63/0.28/0… and completion
  1.00/0.88/0.34/0…; cleanup readout adds capacity mostly at small N and high mask.
- **Dual-trace diagnostic (parent `dual_trace_read` weighting λ_f=0.9, λ_s=0.99, ρ=0.4, mask=0, N=32)**:
  static read 256/16 full exact 0.463 (Q1 oldest 0.375, Q4 newest 0.475) → dual-trace weighting
  **0.244 (Q1 0.000, Q2 0.000, Q3 0.125, Q4 0.850)**: the parent's fast decay wipes the oldest
  quartile at 32 stored items; the slow trace alone carries them. `current_kwta64` 0.000 static /
  0.006 dual-trace. Diagnostic only — the parent's dual-trace state is a recency-biased reader, which
  compounds the key-overlap problem for old items.
- **Port (pre-registered gate in protocol §5; isolated `oracle_memory_ceiling_e2.py`)**: ported the
  winner's key geometry only — `oracle-2l-p1-e2-d512k16` = E1 bio fill arm `2l-p1` with
  `plastic_dk` 64→512, `plastic_kwta` 32→16 (dv 64, 4 heads, learned `w_k`, dual-trace read
  unchanged; backbone init **bitwise equal** to parent; 10,327,312 vs 7,574,800 params = +36.4%,
  flops/token 24.51M vs 16.25M → **not** parameter matched). Same seed, E1 train/dev plans, loss,
  4 conditions, eval protocol, frozen 8k dev ruler v1; artifacts only under
  `runs/oracle_memory_ceiling_e2/`. **Fast 300 steps = 1,228,800 tokens in 52.9 s (23.2k tok/s),
  eval 65.5 s**: dev oracle 9/348 (2.6%, all `L=1` 7.8%) vs wrong_book 6/348 (1.7%), shuffled
  9/348 (2.6%), none 5/348 (1.4%); P1 +0.86 pp (CI [0, 2.01], McNemar .25), P3 +1.15 pp (CI [0,
  2.59], Holm .375) → **no cleared comparison, `ORACLE_MEMORY_NOT_USABLE`** at fast — the same floor
  as E1 fast parents (p0 9/348, p1 6/348, p1-replace 13/348). Fast gate: oracle ≥ 10% (≥ 35/348) and
  P3 cleared → **not met** → **`PORT_FAST_AT_FLOOR_NOT_INFORMATIVE_HONEST_NEGATIVE`, no mid run**.
  Ruler v1 **no harm** (cloze_open 0/174; cloze_mc 50/174 = 28.7% vs parent `2l-p1` fast baseline
  22.4%, +6.3 pp CI [2.3, 10.3] Holm p=.157; recall_far 0/232; recall_near 0/87; lm_block BPB 2.580
  vs parent 2.627). Gate open (η tail .266). The completion readout was **not** ported (needs top-a
  binarization over stored value supports; no streaming form in the FastWeightLayer read).
- **Honest reading**: (1) the parent's k-WTA(32/64) code is geometrically unable to separate
  contexts — at 50% active the mean pairwise overlap of distinct codes is ≥0.484 for *any* encoder,
  and the measured 0.496 sits at that floor; completion from partial cues fails (0.0% full-pattern
  exact at every capacity) even though raw top-1 is 53.8% (weak item ID from the convex read). (2)
  Sparser high-dimensional codes (d=256/512, k=16) separate far better (0.070/0.039 at ρ=0) and
  complete (11.2%/41.2% at the hard operating point, ~100% at N≤64 with clean cues); the iterative
  cleanup readout adds +13.1 pp only for the best-separated code. (3) The synthetic win does **not**
  port at the pre-registered fast 300-step budget because the E1 oracle task itself is at the floor
  at 1.23M tokens (nothing is learned by any arm until ~20M tokens) — the fast port is uninformative
  about the geometry, not a negative for sparse keys. (4) Caveats: synthetic binary patterns, fixed
  random projections (no learned `w_k`; a learned projection cannot beat the 0.484 floor at k/d=0.5,
  but could reshape the ρ=0.4 leak), no LayerNorm on raw patterns, top-a decode with known active
  count, static store, 5 worlds, single seed; the port is parameter-unmatched (+36.4%) and fast-only.
  **Next step if pursued**: a mid-budget (4,883-step) run of `oracle-2l-p1-e2-d512k16` would be the
  first informative port test (needs the fast gate waived or a mid budget pre-registered).

### E2b sparse key geometry (d_k 512, k-WTA 16) in the 2L/8k plastic language pilot — fast at floor; exploratory mid at the `recall_far` floor → uninformative, not evidence against E2 (card `t_f70a94e0`)

Motivation: E2 showed the parent k-WTA(32/64) codes sit at the ~0.484 pigeonhole overlap floor and
complete stored patterns at 0.0% (synthetic), while sparse high-d codes (`d=512, k=16`) separate
and complete (41.2%). The E2 fast 2L/8k oracle port was at floor and uninformative because the E1
oracle task supplies the answer in context and 300 steps is below the floor of detectability. E2b
therefore tests the E2 winning key geometry **where memory is required**: the 2L/8k plastic
language pilot (literal masked-recall episodes + NTP, frozen 8k dev ruler v1, primary
`recall_far`). Files: `plastic_8k_2l_e2.py` (add-on over frozen `plastic_8k_2l.py` /
`plastic_8k.py`, neither modified), `plastic_8k_2l_e2_protocol.md` (pre-registered before runs +
post-run notes), `configs/plastic_8k_2l_e2.json`, `tests/test_plastic_8k_2l_e2.py` (14 CPU tests),
`local_plastic_8k_2l_e2_run.sh` (chunked ≤150 s runner), `posthoc_gate_selectivity_2l_e2.py`,
results `plastic_8k_2l_e2_results_{fast,mid}.{json,md}` +
`plastic_8k_2l_e2_gate_selectivity_results_mid.md`, artifacts under gitignored
`runs/plastic_8k_2l_e2/` (smoke, sanity, `leakage_2l_e2.json`, `fast/`, `exploratory_mid_snapshot/`
with `snapshot_manifest.json` + code copy, `gate_selectivity/`). Local only: no rent, no push, no
subagents, no full 140M budget, frozen suites/snapshots untouched.

- **Arms** (fill layout, parent bio `FastWeightLayer` math unchanged except key geometry; dv 64,
  4 heads; same seed 20261224, literal plan, loss, lr):
  - `2l-p1-e2-d512k16` (NEW primary): d_k 64→**512**, k-WTA 32→**16** (k/d 0.03125) — 10,327,312
    params (+3,540,496; flops/token 24.51M vs 16.25M).
  - `2l-p1-e2-d256k16` (NEW secondary): d_k 64→**256**, k-WTA 32→**16** (k/d 0.0625) — 8,754,448
    params.
  - `2l-p0-wide` (NEW parameter-matched plain control): d_ff 3841 — 10,327,296 params (−16 vs d512
    arm, 0.0002%), flops/token 20.85M.
  - Reused parent references (read-only at fast): `2l-p0` 6,786,816, `2l-p0b` 7,574,784, matched
    parent bio `2l-p1` 7,574,800 (d_k 64, k-WTA 32); `2l-p1` also trained at mid in the isolated
    snapshot. Backbone init bitwise equal to parent (tested); the E2 K=3 completion readout is NOT
    ported (no streaming form).
- **Budgets / isolation / leakage**: fast 300×4,096 = 1,228,800 tokens (warmup 30;
  `FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE`); exploratory mid 4,883×4,096 = 20,000,768 tokens
  (warmup 300; `EXPLORATORY_MID_NOT_PREREGISTERED`, isolated snapshot module sha `f54d41bb0c0f`,
  frozen ruler sha `013f9f75…`, chunked 150 s slices with resume). Leakage 16-token shingles vs
  29 dev books: fast 0/2,400 windows + 0/600 episodes; mid 0/39,064 windows + 0/9,766 episodes;
  0 boundary violations.
- **Fast (non-evidential)**: new arms `recall_far` 0/232 all (floor); `cloze_mc` 23.6% d512 /
  23.0% d256 / 23.0% p0-wide (parents 22.4% p1, 25.9% p0b, 20.7% p0); `lm_block` BPB 2.6231 /
  2.6223 / 2.6058 (parent p1 2.6274); no-harm vs `2l-p1` passes; primary comparisons not cleared;
  reading `AT_FLOOR_OR_UNINFORMATIVE`.
- **Exploratory mid (primary result)**:

  | arm | d_k / k-WTA | params | `cloze_open` | `cloze_mc` | `recall_far` | `recall_near` | `lm_block` BPB | val NLL | train s |
  |---|---|---|---|---|---|---|---|---|---|
  | `2l-p1-e2-d512k16` | 512 / 16 | 10,327,312 | 0/174 | 57/174 (32.8%) | **0/232** (nll 8.099) | 0/87 | 2.3550 | 5.8335 | 1538.6 |
  | `2l-p1` (matched parent) | 64 / 32 | 7,574,800 | 0/174 | 63/174 (36.2%) | **0/232** (nll 8.101) | 0/87 | 2.3596 | 5.8565 | 1551.9 |
  | `2l-p0-wide` (plain control) | — | 10,327,296 | 0/174 | 61/174 (35.1%) | **2/232** (0.86%, nll 7.586) | 1/87 | 2.3018 | 5.8688 | 386.4 |

  - Primary endpoint (`recall_far` top-1, 29-book cluster + task bootstrap CIs, exact McNemar,
    Holm m=2): `d512 − 2l-p1` **+0.00 pp** (0/232 vs 0/232; p=1; NLL diff −0.002 CI [−0.065,
    +0.060]); `d512 − 2l-p0-wide` **−0.86 pp** (0/232 vs 2/232; cluster CI [−2.16, 0.0]; McNemar
    p=.5, Holm p=1; NLL diff +0.512 CI [+0.446, +0.579]). **Neither cleared.**
  - No-harm vs `2l-p1`: `cloze_open` 0=0, `recall_near` 0=0, `cloze_mc` −3.45 pp CI [−8.62,
    +1.72] Holm p=.263 (ns), `lm_block` BPB −0.0046 CI [−0.0092, −0.0002] (no harm; tiny BPB
    gain); `2l-p0-wide` BPB −0.0578 vs p1. Reading: **`AT_FLOOR_OR_UNINFORMATIVE`** — parent
    `2l-p1` is 0/232, and the pre-registered floor-aware MDE (Holm m=2) needs ≥ 7 net discordant
    gains (3.02 pp); the endpoint is at the floor, so this is **NOT evidence against E2**.
    Optional mid d256 not run (secondary; fast 0/232 floor; no pre-registered decision depends on
    it).
  - Plug-ins (same checkpoint): `recall_far` top-1 diff 0/232 for every plug; NLL/BPB show
    `gateoff` clearly hurts both arms (d512 NLL 8.554 vs 8.099, BPB 2.438 vs 2.355) and
    `randomwrite` hurts d512 NLL (8.206 vs 8.099) → gates/writes used; `stateoff` slightly
    **improves** NLL/BPB (d512 7.582 / 2.293; p1 7.576 / 2.299) → within-chunk plasticity helps,
    carried cross-chunk streaming state is not yet useful at this budget (both arms). Gate η tail
    .264 (d512) / .301 (p1); parent mechanism class `ENGAGED_WITH_STATE_USE`. Gate-selectivity
    probe (true/wrong_book/shuffled/random_ids, 116 `recall_far` tasks, 29-book CIs): **no content
    selectivity in either arm** (wrong_book Δ ~1e-4–1e-3, all 8 per-head CIs include 0 both arms;
    shuffled likewise, only 2/8 parent-head CIs exclude 0 with opposite signs; random_ids moves
    gates with mixed signs).
  - Diagnostic vs E2 oracle fast port (cross-objective, not comparable): `recall_far` 0/232 both;
    `lm_block` BPB 2.355 (d512 mid, language pilot) vs 2.580 (oracle fast port).
- **Decision/reading**: endpoint at floor → **uninformative, not evidence against E2**; do **not**
  port to 6L and not an E3 candidate from this run. Secondary metrics are consistent with "extra
  capacity or sparse geometry neither delivers recall at 20M tokens": d512 ≈ matched parent p1 on
  cloze_mc (slightly lower, ns), tiny BPB/val-NLL edge (BPB −0.0046, val NLL −0.023), while the
  parameter-matched plain `2l-p0-wide` has the best BPB (2.3018) and is the only arm with any
  `recall_far` hits (2/232, 0.86%, non-significant). Attribution of the null (params vs geometry
  vs delivery) cannot be made at a floor endpoint; the plug/selectivity diagnostics point to the
  same delivery/selectivity bottleneck as E1 and the parent 2L gate rerun. Single seed, exploratory
  mid, literal episodes only, 2L minimal-cortex harness (do NOT compare absolute numbers with 6L
  runs); an informative test needs the full ~140M budget / seed replication.

### E2d attractor-style pattern completion readout vs one-shot and K=3 cleanup — honest negative at high interference; WTA attractor works only at low interference (ρ≤0.1), diagnostic (card `t_9d002c05`)

Motivation: E2 (`pattern_separation_completion.py`, card `t_dfc29030`) evaluated only a **one-shot**
sparse readout (`raw`) and a fixed **K=3 cleanup** readout (`completion_iter3`) on its synthetic
associative-memory testbed; the review (§2/§6) explicitly asks for an **attractor-style completion
readout** as a separate readout. E2d adds a CA3-style recurrent autoassociator over the stored sparse
keys with winner-take-all lateral inhibition (`e2d-attractor-iter`), its matched no-inhibition
ablation (`e2d-attractor-iter-no-inhib`) and a naive ±1 Hopfield control (`e2d-hopping`), and
compares them against the read-only E2 one-shot and K=3 cleanup references on the **same**
deterministic pattern set with controlled overlap ρ, cue masking, a new additive cue-noise axis and
load sweeps. Files: `pattern_separation_completion_e2d.py` (isolated add-on importing the read-only
E2 generator/geometry primitives; E2 module/config/results untouched and hash-verified),
`pattern_separation_completion_e2d_protocol.md` (pre-registered before any run + post-hoc addendum),
`configs/pattern_separation_completion_e2d.json`, `tests/test_pattern_separation_completion_e2d.py`
(28 CPU tests), results `pattern_separation_completion_e2d_results.{json,md}`. Local CPU only: no
text/dev/frozen-suite files read, no rent, no push, no subagents, no 6L/8k work.

- **Testbed (read-only E2):** seed 20261224, 5 worlds, binary 1024-d stored patterns with 32 active,
  ρ∈{0,0.1,0.2,0.4} (shared core `round(ρ·32)`), cue mask m∈{0,0.25,0.5} plus new **additive cue
  noise** n∈{0,0.25} (`round(n·32)=8` random false-positive dims from the complement of the stored
  support, own tag-11 stream; n=0 is bitwise E2's cue), capacities N∈{8,16,32,64,128,256}; geometries
  `current_kwta64` (secondary, parent), `sparse_highd_256_16` (secondary), `sparse_highd_512_16`
  (**primary**, E2 winner). Separation diagnostics recomputed with E2's definitions and identical to
  E2 (code cosine 0.496/0.039–0.070/0.169–0.229 at ρ=0/0.4, pigeonhole floors 0.484/0.032/0.000).
- **Readouts (4-primary family + 1 control; all parameter-free, 0 trainable params):**
  `e2d-oneshot` = read-only E2 `read_state`; `e2d-k3-cleanup` = read-only E2 `completion_iter3`
  (`psc.completion_readout`, K=3); `e2d-attractor-iter` = `s=cKᵀ; u=sK; c←WTA_k(u)/‖WTA_k(u)‖₂`
  (k = geometry code sparsity 32/16/16), T=8, early stop sup-norm ≤1e-6, `r=read_state(state,c_T)`
  (adds **0 params / 0 stored floats**; W=KᵀK implicit); `e2d-attractor-iter-no-inhib` = same
  recurrence with `c←u/‖u‖₂`; `e2d-hopping` = classic ±1 Hopfield over raw patterns
  (`ξ=2x−1`, `W=ξᵀξ`, `s←sign(h)`, sign(0)=+1, T=8 synchronous; stored ξ N·D floats factored ≡ dense
  W D²=1,048,576 floats — not parameter/compute matched, reported honestly). Leading FLOPs/probe at
  N=32 (primary): oneshot 638,976, k3 2,359,296, attractor 901,120 (T upper bound), hopping 589,824
  factored / 8,454,144 dense.
- **Pre-registered high-interference conditions (all ρ=0.4, 5 worlds):** H0 operating point (mask
  0.25, noise 0, N=32, 160 paired probes), H1 (mask 0.5), H2 (mask 0.25 + noise 0.25), H3 (mask 0.5
  + noise 0.25), H4 (noise only), H5 (N=64). Win rule: at the primary geometry, in ≥1 condition the
  attractor clears vs **both** one-shot and K=3 (diff>0, task+world-cluster bootstrap 95% CIs exclude
  0, exact two-sided McNemar Holm m=3 within geometry×condition). F2 at H0: `k3 − oneshot` and
  `no_inhib − oneshot` (Holm m=2). NLL paired-difference CIs, shuffled-cue / wrong-memory /
  no-memory controls, per-iteration curves and convergence/fixed-point diagnostics logged.
- **Full grid:** 3 geometries × 5 worlds × 4 ρ × 6 cue levels × 6 N = 2,160 geometry-cells / 181,440
  geometry-probes (+ shared hopping cells), deterministic, **185.9 s CPU**.
- **Results — verdict `ATTRACTOR_NO_WIN_NEGATIVE`, port `NO_PORT_NEGATIVE`:** E2 refs reproduce E2
  exactly (H0 primary: oneshot 28.1%, k3 41.2%; 256/16 10.0/11.2%; `current_kwta64` 0.0/0.0). At
  **H0–H5 on `sparse_highd_512_16` the attractor is 0.0% full-pattern exact at every condition**
  (top-1 2.5–4.4% ≈ chance, NLL 3.46–4.16) vs one-shot 28.1/13.8/11.2/6.2/31.2/2.5% and k3
  41.2/20.6/25.6/10.6/47.5/1.9%; all attractor contrasts are negative and none cleared (H0 attr −
  one-shot −28.12 pp [task CI −35.0,−21.25; cluster −35.0,−18.734]; attr − k3 −41.25 pp
  [−48.75,−33.75; −52.5,−26.875], McNemar p≈0). The no-inhibition ablation is also 0.0% full
  (top-1 3.1%): the linear recurrence converges to the leading eigenvector / shared-core blend
  (attr−no-inhib 0.0 vs 0.0 ns). No secondary-geometry wins (`current_kwta64` 0% everywhere;
  `sparse_highd_256_16` attr 0% at H0–H5). Iteration diagnostics at H0: attr conv frac 0.119, mean
  iters 8.00, key top-1 3.1%, support_eq_true 0.000, support_eq_any 0.000, mean self-overlap 0.372 →
  the WTA orbit ends in spurious **non-stored** fixed points at ρ≥0.2. Controls at H0 all at chance
  for the 4 primary readouts (top-1 ≤4.4%, full 0.0%).
- **Regime note (pre-registered grid, diagnostic only; cue m0.25_n0, N=32, primary geometry):**
  ρ=0 attr **100.0%** vs k3 99.4% / oneshot 95.0%; ρ=0.1 90.0 vs 99.4/87.5; ρ=0.2 2.5 vs 91.2/72.5;
  ρ=0.4 0.0 vs 41.2/28.1. Capacity at ρ=0 (m0_n0): attr 1.000 up to N=64, 0.853@128, 0.099@256; at
  ρ=0.4 (m0.25_n0): attr 0.275@8 then 0.000. The WTA attractor only works at low interference/low N
  and is **outside** the pre-registered high-interference win test → diagnostic, not a win.
- **Pre-registered naive ±1 Hopfield is degenerate on sparse patterns:** `e2d-hopping` collapses to
  the all-(−1) state in 2 synchronous steps at every cell (conv frac 1.000, mean iters 2.00, full
  0.0%, top-1 3.1%) because 32-of-1024 ±1 patterns have pairwise overlap ≈896>0 and `W s` is
  dominated by the negative mean. A **post-hoc, NOT pre-registered** centered covariance sparse
  Hopfield diagnostic (`e2d-hopping-centered`, `xc=x−p`, p=0.03125, 0/1 state, `s←1[h>0]`, T=8;
  protocol addendum + separate `post_hoc_diagnostic` JSON/markdown block, excluded from the verdict)
  also completes 0.0% at H0–H5 (top-1 7.5–12.5%, dense states; capacity ρ=0 m0_n0 0.150@8 → 0@32;
  controls full 0.0%). Classical Hopfield variants do not solve this sparse completion task either.
- **Reading:** at high interference (ρ=0.4) the CA3-style WTA recurrent autoassociator over the E2
  sparse key codes does not beat the E2 one-shot or K=3 cleanup readouts — it is far worse (0% vs
  28–41%) and its fixed points are spurious blends when stored-code crosstalk is comparable to the
  self-term; the pre-registered falsification clause therefore applies: **record the negative and
  stop — no 6L/language port, no 2L test proposed, no 2L/6L/8k work started**. The low-interference
  ρ≤0.1 / low-N regime where the attractor matches or slightly edges cleanup (ρ=0 N=32: 100.0% vs
  99.4%/95.0%) is recorded as a regime observation only (no formal test; outside the win rule).
- **Caveats:** synthetic binary patterns; fixed random projections (no learned `w_k`); auto-
  associative values; top-a decode with known active count; 5 worlds (cluster CIs fragile; item CI +
  exact McNemar carry the claim); single seed; readouts parameter-free and fixed before the run; the
  attractor operates in code space of stored keys while the Hopfield controls operate in raw pattern
  space (not parameter/compute matched). Read-only observation: E2's `capacity_curve` cells hold the
  last world's value (E2's run_grid overwrote each cell per world); E2d aggregates the mean over all
  5 worlds. E2's pooled operating-point/contrast tables are unaffected and E2 files/results were not
  modified.

### Meta-learning pilot — episodic first-order MAML readout head (card `t_ee4b5ba4`) — honest negative

`meta_learning_pilot.py` (results `meta_learning_pilot_results.json` + `.md`, protocol
`meta_learning_pilot_protocol.md`, artifacts under gitignored
`runs/metal_16k/meta_learning/` (`meta_head.pt`, `static_head.pt`, train/eval caches,
`train_boundaries.json`, `lr_selection.json`), partial evals in `meta_learning_results/`,
tests `tests/test_meta_learning_pilot.py`, 13 tests). Frozen suite v1 sha verified
before/after (`d427378d…`); base reproduced exactly from the cached forwards (open 4/144,
NLL 6.4178; MC 104/144; paraphrase 0/144, NLL 11.5577). v2 not evaluated. Cortex + sleep
LoRA shas unchanged (head is query-time only): val.bin retention ΔNLL = **0.0**.

- **Train-only episodes/hygiene**: 1,400 train + 140 internal-val natural single-token
  cloze episodes mined only from `corpus_v2/v2_16k/train.bin` (prompt 20–180 tokens,
  content word ≥5 chars, gold word absent from prompt); 20 train books held out as
  book-disjoint internal validation; train-book boundaries recomputed from
  `corpus_v2/meta.json` + `bpe_16k` (232 books, drift −584 tokens) and episodes sampled
  ≥2,000 tokens from boundaries. Leakage: book-id overlap `[]`, 16-token shingle overlap
  vs v1+v2 books **0/55,716**.
- **Mechanism**: readout head `head_logits(h) = (h(I+ΔA)+b)E^T = base_logits + (hΔA+b)E^T`
  (ΔA 512×512 + b 512 = **262,656 params**, init ΔA=b=0 = base LM). Support = last K=32
  causal prompt positions (`h_t → p_{t+1}`). Inner loop = k=3 SGD steps on support CE;
  `lr_inner` chosen on internal-val episodes by pre-registered rule: grid
  {0.02,0.05,0.2,1.0} gave support NLL 3.476→1.855 / 0.906 / 13.88 / 128.47 → selected
  **0.02**. Outer loop = first-order MAML over 1,400 train episodes (batch 16, Adam 3e-4,
  3 epochs, 264 steps, 8 s; 1e-3/3e-3 overfit internal val). Static control = same head
  trained directly on train query CE (2.6 s). Internal-val query NLL/top-1: base
  6.224/5.0%, meta 5.617/12.9%, static 5.408/15.0%.
- **v1 frozen suite** (acc / NLL per token; book-bootstrap CIs vs base, exact McNemar):

| condition | cloze_open | NLL/tok | cloze_mc | paraphrase |
|---|---|---|---|---|
| base | 4/144 (2.78%) | 6.418 | 104/144 (72.2%) | 0/144, 11.558 |
| **meta** (first-order MAML) | **8/144 (5.56%)** | **6.280** | **95/144 (66.0%)** | 0/144, 10.172 |
| static (same head, no inner loop) | 11/144 (7.64%) | 5.964 | 97/144 (67.4%) | 0/144, 9.545 |
| shuffled_support | 9/144 (6.25%) | 6.262 | 95/144 (66.0%) | 0/144, 10.234 |
| wrong_support | 8/144 (5.56%) | 7.104 | 100/144 (69.4%) | 0/144, 10.669 |
| random_init + inner loop | 5/144 (3.47%) | 6.442 | 98/144 (68.1%) | 0/144, 12.129 |
| blank_support (no inner steps) | 0/144 | 29.406 | 81/144 (56.3%) | 0/144, 45.990 |

- **Open**: meta top-1 4→8/144, paired book-bootstrap CI [1.39, 4.17]pp excludes 0, but
  **NLL CI [−0.402, +0.108] includes 0** and exact McNemar is **p=0.289** (6 up / 2 down).
  **Not content-specific**: shuffled-support matches/exceeds it (9/144, NLL 6.262;
  meta−shuffled NLL CI [−0.065, +0.092], acc CI [−2.08, 0.0]pp); wrong-support NLL CI
  [−2.056, −0.032] only because wrong support hurts NLL (7.104) while top-1 ties; blank
  support is badly calibrated (29.4) so meta-init alone is meaningless. Static beats meta
  (meta−static NLL CI [+0.150, +0.465], acc CI [−3.47, −0.69]pp). Gain is composed
  entirely of one-token items (8/114 vs base 4/114; 2–3-token 0/30 both; freq Q4 6/36 vs
  base 1/36), i.e. generic support-adaptation/calibration from 32 prompt tokens.
- **MC regresses**: meta 104→95 (CI [−11.8, −0.69]pp, McNemar p=0.049); shuffled identical
  95; static 97 (p=0.092). **Paraphrase** stays 0/144 everywhere; NLL drops (meta −1.39,
  shuffled −1.32, wrong −0.89, static −2.01) are generic wrapper calibration.
- **Verdict**: bar not cleared (`open_top1_ci_excl_0` True; `open_nll_ci_excl_0` False;
  `content_specific_vs_shuffled` False; retention True) → `honest_negative_not_cleared`.
  No v2 evaluation. Arm B (Reptile/MAML-LoRA consolidation rule) not implemented — card
  allows at least one arm; recorded as untested follow-up. Lesson: a meta-learned readout
  initialization + inner-loop support adaptation at this scale acts as a generic
  calibration/adaptation rule and does not add content-specific unseen-context semantics;
  the diagnosed readout bottleneck #1 is not fixed by episodic head meta-learning alone
  (static training of the same head is stronger on open and better on MC).

### Data/supervision ceiling pilots — multi-token heads + GPT-2-124M distillation (card `t_a61c83cc`) — honest negative on both arms

`data_supervision_pilots.py` (protocol `data_supervision_pilots_protocol.md`, results
`data_supervision_pilots_results.json` + `.md`, tests `tests/test_data_supervision_pilots.py`,
22 tests; full suite 322 pass). Artifacts (condition checkpoints, GPT-2 top-k target cache,
guards, evals, rejected checkpoints) under gitignored `runs/metal_16k/data_supervision/`.
Frozen suite v1 sha verified before/after (`d427378d…`); **v2 never read/evaluated**. All
conditions are retention-guarded full fine-tunes of the published merged baseline
(`best.pt` + `sleep_lora.pt`; merge verified max logit diff 2.2e-5; base reproduced exactly:
open 4/144, NLL 6.418; MC 104/144; paraphrase 0/144, NLL 11.558; lm_block BPB 1.3507).

- **Shared train-only stream + hygiene**: 1,000 steps × batch 16 × 256 ctx = 4,096,000 token
  positions (≈0.09 epoch) from `corpus_v2/v2_16k/train.bin` only, sampled inside single train
  books from recomputed boundaries, seed 20261223, identical stream for every condition.
  Book-id overlap corpus_v2 vs v1/v2 `[]`; 4 windows containing frozen-book 16-token
  shingles rejected and redrawn at sampling; final 16-token shingle overlap
  **0/3,856,000**.
- **Optimization**: AdamW lr 3e-5 (20-step warmup), betas 0.9/0.95, wd 0.1, clip 1.0, bf16,
  1,000 steps, 100% next-token CE replay + L2-SP anchor 1e-3 to the merged base; retention
  guard = exact trainer val grid (1,474,560 tokens) ΔNLL ≤ +0.02 else rollback (lr 1e-4 had
  exceeded +0.02 in 40 probe steps; lr 3e-5 selected). Timing probe: NTP 0.173 s/step, MTP
  0.197 s/step (1.14× slower) → equal-wall-clock control `ft_ntp_short` = 878 steps
  (3,596,288 tokens).
- **Arm A — explicit next-2/next-4 auxiliary heads** (`ft_mtp`): tied-embedding residual
  heads `(h W_k + b_k) Eᵀ`, 512×512+512 each = **525,312 added params** (1.56% of 33.69M),
  identity init, loss `CE + 0.2·CE₂ + 0.2·CE₄`, discarded at inference. Retention
  Δval NLL **+0.0064** (accepted). Frozen v1: **open 2/144, NLL 6.381** (acc CI [−2.78, 0]pp,
  NLL CI [−0.172, +0.089] includes 0), MC 103/144, paraphrase 0/144 (11.413), lm_block BPB
  1.3518. Equal-token NTP control `ft_ntp`: open 2/144, NLL 6.433, MC 101/144 (vs base acc
  CI [−3.47, −0.69]pp), BPB **1.3499** (−0.0009); equal-wall-clock `ft_ntp_short`: open
  4/144, NLL 6.454, MC 104/144, BPB 1.3514. MTP NLL is lower than both NTP controls
  (ft_mtp−ft_ntp CI [−0.099, −0.003]; vs short [−0.114, −0.033]) but top-1 vs base CI
  does not exclude 0 and NLL vs base CI includes 0 → bar not cleared.
- **Arm B — GPT-2-124M soft top-k distillation** (`ft_distill`): local HF `gpt2` snapshot
  `607a30d…` (124.4M, MIT modified OpenAI release; logits only, no generation, no prompt
  templates; provenance recorded). Byte-level BPE alignment: both tokenizers mapped to exact
  token byte strings; positions aligned where student and teacher next-token byte boundaries
  coincide (**94.4%**); teacher top-32 supported tokens with matched mass ≥ 0.5 kept
  (**75.8%** of student positions; mean matched mass 0.797); loss
  `CE + 0.5·(logZ − Σ q_k logit_{s_k})`. Retention Δval NLL **+0.0075** (accepted). Frozen
  v1: **open 2/144, NLL 6.300** (acc CI [−2.78, 0]pp, NLL CI [−0.315, +0.057] includes 0),
  MC 102/144, paraphrase 0/144 (11.657), lm_block BPB **1.3594** (+0.0087 worse). Lower NLL
  than `ft_ntp` (CI [−0.265, −0.014]) but no top-1 gain vs base and BPB regression; controls
  `ft_distill_shuffled` (Δval NLL +0.265) and `ft_distill_blank` (+0.069) exceeded the
  +0.02 retention guard and were rolled back per protocol (checkpoints moved to
  `rejected/`, not evaluated on v1), so content-specificity vs those controls is unavailable.
- **Verdict**: both arms `honest_negative_not_cleared`; no v2 evaluation. Caveats: budget is
  tiny (4.1M tokens = 1.1% of the base 373.6M-token run) and lr was capped by the retention
  guard; B(i) teacher-generated instruction/QA augmentation was not implemented by
  pre-registered scope decision (raw-prose cloze primary, template-leakage risk; B(ii)
  tests supervision per token directly); scope C not used. These pilots therefore do not
  rule out data/supervision gains at larger token budgets — they show no cheap gain at
  4.1M tokens / lr 3e-5 from MTP heads or GPT-2 top-32 distillation.

### Scale/context decision — do NOT scale yet (card `t_a1f7848d`)

`scale_decision.py` (CPU-only, deterministic: `--stage analyze|report|check`; results
`scale_decision_results.json` + `scale_decision.md`; tests `tests/test_scale_decision.py`,
21 tests; full suite 343 pass). Re-derives the gate ledger from the five parent mechanism
artifacts and the axis-specific headroom from the frozen suites, the diagnosis, the base run
log and the local fine-tune timing; no GPU run and no frozen file touched (v1/v2 shas verified).

- **Decision: DO NOT SCALE** — no ctx 512+, no 60M/32k rung, no longer training, no new-data
  pretraining spend, no GPU rental. Rule: an axis needs (1) a mechanism card clearing the GS v1
  pre-registered bar AND (2) that mechanism attributing the binding residual bottleneck to the
  axis the spend buys.
- **Gate ledger (5 cards): 1/5 cleared narrowly** (`t_193af5d9` open-vocab reranker: open
  4→11/144, NLL −0.676, v2 untuned +1.16pp — mechanism LM × word-type calibration, 1-token only,
  multi-token span 0/30, MC degrades, wrong-book top-1 separation NS); **honest negatives**:
  `t_60cbbe85` retrieval readout, `t_b8f3e58b` paraphrase/instruction, `t_ee4b5ba4` meta-learning,
  `t_a61c83cc` MTP + distillation. No cleared card unlocks a scale axis.
- **Context length: zero headroom.** All 1,584 frozen cloze/paraphrase prompts fit ctx 256 (v1
  max 176, v2 max 162; 0 over ctx) → 0 logits change at ctx 512+; only the 36 `lm_block` tasks
  (1024-token blocks scored as 4×256 windows, BPB/retention) would re-segment.
- **Capacity: bounded residue smaller than the readout gap.** Oracle right context: v1 MC
  72.22→86.11% (+13.89pp; 18/144 = 12.5% residue), v2 67.13→80.47% (+13.34pp; 71/432 = 16.4%
  residue; 2 no-right-context skipped). Readout ceilings: in-store exact-copy 99.31% MC
  (LOBO 74.3% retrieval parent / 72.2% diagnosis store ≈ base), open-vocab candidate ceiling
  110/144 vs 11/144 achieved. Diagnosis ranks readout #1, representation #2, retrieval #3.
- **Data: data-bound, BPB plateaued.** 45.72M unique train tokens × 8.17 epochs (373.6M seen);
  Chinchilla 20× = 673.9M tokens → unique/Chinchilla 0.068, so more steps on the same corpus
  have no measured headroom. Val BPB best 1.2899 @6800, final 1.2913 @7600, last-400 Δ +0.00044.
- **Compute (projections only)**: local fine-tune 18.1–26.4k tok/s (4.096M tokens in 136–226 s);
  base run 373.6M tokens in 1,344 s (22.4 min) on the rental-class GPU; 60M same-token rung ≈
  40 min, 32k/60M config (639.0M tokens) ≈ 69 min; local full base budget ≈ 3.9–5.7 h chunked.
- **Reopen triggers**: T1 ctx — a cleared mechanism's residual errors are context-bound (>256) or
  a frozen suite has prompts >256; T2 capacity — a cleared mechanism's residual is dominated by
  oracle-context-wrong; T3 data — a data/supervision pilot at ≥37M tokens clears the bar; T4
  longer training — val BPB resumes a ≥0.005/400-step decline or unique/Chinchilla rises. Not
  sufficient alone: BPB slope, Chinchilla deficit, oracle MC headroom.

### Beyond parameter scaling — prioritized non-parameter roadmap (start here)
Scaling parameters is only one lever; the current evidence points to the following higher-leverage work at the
same 33.7M size (parameter scaling remains a later controlled rung):
1. **Make memory useful, not just stored** — memory-conditioned training/sleep distillation (train cortex to
   exploit retrieved memory), context-aligned SDR keys, span-level readout; corrected 10× cloze is still null
   (`158/280` gated = base, p=1.0), while the learned bridge improves stored-prefix readout (NLL −1.84 vs −1.49
   gate-only, 0 unseen-val harm).
   *Started:* bridge + metal stack wired into `chat.py`; v1 distillation rejected by retention guard
   (val +0.069, heldout .467 base / .850 teacher / .408 distilled). **v2** (bigger teacher pool 181 rows,
   50% train.bin replay, lr 1e-4, 80 steps) passed the guard (val +0.0084) and improved heldout slightly
   (.467→.475), but memory-active prompts (n=51) showed **no gain** (.0588 base = .0588 distilled vs .961
   teacher) — adapter saved as `runs/metal_16k/memory_distill_lora_v2.pt` but not wired. **v3** (hard gold-token
   CE, rank-64, 266 rows, 100 steps) fitted memory prompts strongly (mem CE 5.34→1.34; memory-active
   heldout .059→.098 vs teacher .961) but broke retention (val +0.167) and was **rejected**; next:
   lower LR/steps or stronger replay/anchor + early stop. **v4** (rank-64, lr 1e-4, replay 1×, checkpointing)
   passed the guard at step 10 (val +0.0119) but had no memory-active gain. **v5** (lr 2e-4, replay 4×)
   had no accepted checkpoint. **v6 workaround — last-2-layer rank-64 LoRA** (`distill_memory_lora_v6.py`):
   train only blocks 6–7, lr 2e-4, 120 steps with checkpoint selection → accepted at step 20 with
   full-val Δ **+0.0024**, heldout stored prompts **.4667→.4917**, memory-active (n=51) **.0588→.0784**
   (teacher .961). Modest but retention-safe consolidation; adapter saved as
   `runs/metal_16k/memory_distill_lora_v6.pt`, not default-wired into chat (no broad general gain).
   **Tuning sweep** (`tune_memory_distill.py`): best is finer-checkpoint v6 at **step 15** (val Δ **+0.0014**,
   heldout stored **.4667→.4917**, memory-active **.0588→.0784**; adapter `runs/metal_16k/tune_lora_last2_m5.pt`).
   3-layer lr1e-4, rank128, attention-only, MLP-only and lr3e-4 sweeps did not beat it (all plateau ≤.0784).
   **Path 1+2 started** (`memory_conditioned_eval.py`): masked-word reading tasks with stored-span notes and
   4-way candidates (distractors absent from note). Inference conditioning (Path 1): base with note improves NLL
   (indist 1.498→1.386; unseen paraphrase 1.141→1.055) but top-1 stays ~.60/.733. Training last-2 rank64 LoRA
   (Path 2) passed retention (val +0.0056) and improved heldout with-note top-1 (indist .592→.742; unseen
   paraphrase .733→.783), with a +1.7 pt within-adapter note benefit (NLL .849→.758 / .770→.709). Positive proof
   of concept on an easy-distractor task; not yet wired into chat.
   **Distractor suppressor** (`distractor_suppressor.py`; optional `token_gate` in `arch_v2.BlockV2/CortexLMv2`):
   query-conditioned per-token key/value gate for memory notes using query-token overlap + local smoothing. Hard
   multi-note task (4 notes; distractor candidates drawn from distractor notes): base with-note .344, LoRA-only
   .396 (val +.0091), **suppressor on .458** (val +.0008; gate gold .979 vs distractor .472); unseen paraphrase
   with-note .302 vs .292 LoRA-only. Selective attention works in-distribution; unseen paraphrase still partial and
   NLL slightly worse (2.319 vs 2.223); not default-wired.
   **Dopamine drive** (`dopamine.py`): low tonic (0.25) raises focus gain (stronger suppression), unseen token
   bigrams trigger novelty phasic bursts (briefly relax focus), and accuracy/loss RPE raises dopamine + reward trace
   that scales suppressor gradient plasticity. Result (`selective_attention_supp_dop_results.json`): accepted
   (val +.0091), gate gold .970 vs distractor .371 (stronger than .979/.472 without dopamine), heldout with-note
   top-1 .4375 (vs .3958 LoRA-only; .4583 suppressor-only), NLL improved to 2.086 in-dist / 3.172 paraphrase
   (vs 2.319 / 3.730 suppressor-only). Stronger suppression + better NLL; top-1 roughly tied with suppressor-only.
   **Hypnagogic subject pivot** (`hypnagogic.py`): low focus enters a capped daydream (relaxed focus gain); a
   subject-associated token snaps back, boosts focus, and nudges the subject vector toward it. Heldout diagnostic
   (`hypnagogic_eval.py`): daydream 26.1% of steps, 438 snaps, 1,386 pivots, but **snap precision .523 vs .500
   chance** (subject mean association .303 vs distractor .287); IDF lexical overlap also failed (.0039 vs .0050).
   State machine/tests pass (91 total); the bottleneck is a subject-association representation that can separate
   heldout subject vs distractor tokens — static embeddings/hidden states/hand overlap are too weak on arbitrary
   books. Needs a learned subject-relevance head (or title/entity + memory-key representation) next.
   **Learned subject-relevance head** (`subject_head.py`, `divided_attention.py`, `subject_relevance_eval.py`):
   MLP on full hidden states overfit heldout docs (AUC .483); a compact **local-pooled cosine head** (features:
   token cosine, 8-token and 16-token local cosine) trained on 26 fit docs / calibrated on 6 / tested on 8 reached
   test **AUC .635 vs .599 cosine baseline**. Hypnagogic snap precision improved only to **.526 vs .500 chance**
   (threshold transfer from 6 calib docs noisy). **Divided attention** (2 subject vectors + background): three-way
   accuracy **.467 vs .333 chance**, but severe interference/winner-take-all — subject B recall ~1.0 while subject A
   mean recall .358; split attention is unstable. Head artifact: `runs/metal_16k/subject_relevance_head.pt`.
   **Cortisol/stress drive** (`cortisol.py`, wired into `HypnagogicPivot.step(stress=...)`): rolling accuracy below
   threshold (0.60) raises cortisol; recovery decays it. High cortisol raises the effective low-focus threshold
   (+.35·stress), extends daydream caps (+6·stress steps), and deepens relaxation (-.25·stress). Controlled
   low-accuracy→recovery diagnostic (`cortisol_eval.py`): low phase stress .15→1.0 and daydream fraction
   **0% → 91.3%** (no-stress baseline 0% because focus .32 > .30); recovery stress→0 and daydream 18.7%;
   16 daydream entries. Controller diagnostic, not yet end-to-end task accuracy.
   **Cortisol on real heldout multi-note task** (`cortisol_heldout_eval.py`, trained suppressor+LoRA): baseline
   fixed focus-gain 1.0 = **.4583 ind / .3021 paraphrase**; cortisol/daydream = **.4062 / .2917** (NLL 2.319→2.421,
   3.73→3.785). Stress saturated ~.97 because threshold .60 is above heldout accuracy ~.30–.46; daydream 94.8% of
   examples; snaps 0 (snap threshold .80 > mean association .588); mean focus-gain .344 weakened suppression.
   Negative result: chronic daydreaming hurts; next needs adaptive accuracy threshold, capped stress/daydream
   exposure, and calibrated snap threshold before retesting.
   **Mixed cortisol + dopamine** (`mixed_neuromod.py`): cortisol suppresses effective dopamine; positive
   accuracy RPE (plus small novelty) buffers cortisol; effective dopamine feeds daydream focus. Controlled schedule:
   low accuracy → eff-dop .224 / stress .981 / daydream 90.7%; recovery → eff-dop 1.5 / stress 0 / daydream **0.7%**
   (vs 18.7% cortisol-only tail). Real heldout multi-note task (`mixed_heldout_eval.py`): in-dist **.4479** vs
   fixed-focus .4583 vs cortisol-only .4062; paraphrase **.3021** = baseline (cortisol-only .2917); daydream down
   to **12.5% / 39.6%**; stress ends 0. Coupling rescues cortisol damage but does not beat the fixed baseline yet;
   snaps still 0 (threshold .80 > assoc .588).
   **Calibrated snap threshold** (`calibrated_snap_eval.py`; 85th percentile of training association = **.6315**):
   cortisol-only in-dist **.4479** (vs .4062 with fixed .80; 12 snaps, daydream 50%, stress ends .652) but paraphrase
   .2917; mixed in-dist **.4583 = fixed baseline** (NLL 2.3229, daydream 0%, 1 snap), paraphrase **.3021 = baseline**
   (NLL 3.7496, daydream 24%, 3 snaps), stress ends 0. Calibrated snaps make snapping fire and rescue the
   cortisol-only and mixed controllers to baseline, but do not beat fixed focus; snap accuracy is weak/small-n
   (0/1 in-dist, 1/3 paraphrase).
   **Snap-threshold sweep** (`snap_sweep_eval.py`, mixed controller, train-assoc percentiles 50–95): accuracy
   stays at baseline **.4583 ind / .3021 paraphrase** for pcts 50–90 (pct95 drops to .4479 in-dist); minor NLL
   improvements only (pct90 in-dist 2.3172 vs 2.3194 baseline; pct50 paraphrase 3.7227 vs 3.7300), with daydream
   10%–40% and snap accuracy 0–.5. Threshold calibration alone cannot beat fixed focus — association quality /
   controller dynamics are the limiter.
   **Reorienting-cost hysteresis** (`HypnagogicPivot` params `reorient_cost`, `reorient_required`,
   `reorient_decay`; `hysteresis_eval.py`): after daydreaming, snap threshold rises and requires consecutive strong
   cues; debt decays only while focused. Cue diagnostic: no hysteresis snaps on a 1-step transient cue 100%;
   hysteresis 0% on 1-step, 100% on ≥2-step cues at latency 2. Heldout multi-note (snap pct50): no-hyst .4583/
   .3021; hysteresis **.4479/.3021** with snaps 4→0 and daydream 10%→40% paraphrase (paraphrase NLL 3.723→3.757).
   Realistic reorienting cost makes returning to focus harder, as hypothesized; on a task with no reward for
   daydream exploration this hurts slightly — needs an associative-search task with exploration payoff to test upside.
   **Associative search** (`associative_search_eval.py`, heldout docs, local head note-level AUC .646, calibrated snap
   threshold .5265, 24 episodes, 2 positives + 8 distractors each): no hysteresis precision .409 transient / .318
   sustained, first-snap success .375/.292, false alerts .542/.625. **2-cue hysteresis only**: sustained precision
   rises to **.545**, false alerts fall to **.208**, success .250; transient success collapses .375→.083. Stronger
   reorient cost (.10×2, .25) never fires (effective threshold above real note scores); soft cost .03/.05 yields
   almost no snaps. Reorienting cost trades false alarms for missed transient associations — best when cues are
   sustained/repeated.
   **Threshold-gated hysteresis** (`HypnagogicPivot` params `hysteresis_stress_threshold`,
   `hysteresis_dopamine_threshold`; `hysteresis_eval.py`, `associative_search_eval.py`): hysteresis starts only
   when stress ≥ .5 AND effective dopamine ≤ .35; otherwise normal 1-cue snapping. Heldout multi-note: gated equals
   no-hysteresis (**.4583/.3021**, NLL 2.3229/3.7224, 1/3 snaps; never engaged because stress/dopamine thresholds
   weren't crossed). Associative search: **gated_normal = no-hysteresis** (transient success .375 / sustained .292,
   precision .409/.318) while **gated_stressed = 2-cue hysteresis** (sustained precision .545, false .208, success
   .25; transient .083). Gate reserves reorienting cost for stressed/low-dopamine drift only.
   **Parameter-free working memory + benchmark** (`working_memory.py`, `working_memory_eval.py`): bounded active note
   buffer (budget 56 tokens, max 3 notes, BM25 relative-score cutoff 0.8; plus recent/salient/decoy/none policies) and
   an exact KV-cache forward pass for `arch_v2.CortexLMv2`. Benchmark: 60 deterministic planted-fact tasks across 6
   held-out Gutenberg books (11, 16, 35, 41, 46, 55; all disjoint from the 10× root, x10 unseen, and gate-calibration
   books), 36 single-fact + 12 hard 4-fact distractors + 12 two-hop; all facts verified outside the last-256 baseline
   window (60/60). Direct-prefix templates D/E: BM25 buffer top-1 **.7167 / .7500**, NLL **.7555 / .7452** vs truncated
   ctx256 **.2167 / 2.5916** and no-note .2000–.2500 / 2.35–2.41; decoy .2167, recent .2333/.2500, salient .2167/.2500;
   retrieval gold-in-note 100%. By kind (D/E): single **.8056**, hard-distractor **.8333**, multi-hop .3333/.5000
   (weak). KV cache equivalence max |Δlogit| 1.81e-5, greedy match true; greedy speed 0.93–0.99× (slower: 33M/110-token
   microbenchmark is launch-bound, cache copies 4.39 MB). Wired as opt-in `/own wm on|off|status|clear` in `chat.py`
   (observes chat/read text, injects BM25 notes into `/own gen` and raw chat); 157 tests OK. Still missing: learned
   recurrent/memory-token state inside the cortex; multi-hop readout (weak) is the clear next target.
   **Reward + neuromod coupling** (`WorkingMemoryBuffer.feedback`, `working_memory_reward_eval.py`): per-note utility
   eligibility trace (`utility += lr * outcome`, clipped [-1,1]) now weights BM25/salient ranking; feedback also drives
   `MixedNeuromod` (dopamine tonic .55 + cortisol baseline .15/window 20), whose state narrows effective cutoff and
   `max_notes` (low effective dopamine/higher cortisol → stricter cutoff/fewer notes). Static rank is unchanged before the
   first feedback (no-harm check: notes identical across bm25/salient/recent). Synthetic ambiguous-retrieval feedback
   benchmark (5 equal-BM25 notes, hidden target order 2, 20 episodes, 64-token budget, max 1 note): static accuracy
   **0.00**, reward-coupled **0.90** (first success ep 3; first half .80, second half 1.00; final target utility +1.0),
   inverted-feedback control **0.00**. Low-accuracy schedule (12 events) cortisol **.15→1.0**, effective cutoff
   **.80→.98**, max_notes 3→1; recovery (30 events) cortisol **→0.0**, cutoff **→.80**. Chat: `/own wm reward good|bad`
   credits/debits the last retrieved notes and updates neuromod state; smoke-tested (note injected, credited [0],
   feedback_events 1). 157 tests OK. Honest scope: synthetic feedback mechanism check — no LM weights changed; multi-hop
   readout of the static benchmark is still weak (.333/.500), and reward utility could ossify misattributed notes.
   **Two-step/scratchpad readout (tried)**: `evidence_aligned_query` aligns the query suffix to the retrieved evidence
   sentence and rewrites the completion prefix (`Clara's map opens the` → `The map opens the`); alignment-only improves
   multi-hop D .3333→.4167, E .5000→.5000 (overall D .7167→.7333, E .7500→.7500; NLL 1.320→1.222 / 1.215→1.077).
   Adding `evidence_copy_index` (extractive copy/pointer from the aligned sentence's continuation word) gives 60/60
   top-1 (single/hard/multihop all 1.0; NLL .0017/.0018; copy used 100%). Honest interpretation: the copy channel is
   an upper-bound verbatim-readout scaffold on synthetic planted facts, not a reasoning win; the base cortex still
   ignores even a verbatim note when candidate token priors are strong, and real multi-hop/paraphrase would need a
   learned copy/pointer head. 157 tests OK.
   **Learned copy/pointer head + hard readout suite (done)**: `copy_pointer_head.py` implements a 15-feature
   evidence-alignment/copy feature extractor and a tiny 15→24→1 MLP (409 params) trained listwise over 4 candidate
   choices. Train/val/test split by books AND disjoint lexical pools (train/val names/objects/places/phrases never in
   test); test templates are unseen wordings. Harder lures put every candidate in the note with equal query
   subject/object overlap, so pure lexical heuristics fail and the head must weight candidate-aligned suffix/stem
   alignment and copy features. Dataset: 144 train + 48 val + 216 test tasks (6 unseen test books, 6 unseen test
   templates). Test top-1: rule_copy **.6667**, heuristic_overlap **.5417**, learned_pointer **1.0000** (all six unseen
   test kinds 1.0; train/val 1.0; val NLL ~0). Checkpoint saved at `runs/metal_16k/copy_pointer_head.pt` (8 KB);
   artifacts `working_memory_hard_results.json`, `working_memory_hard_tasks.jsonl`; 157 tests OK. Honest scope:
   readout-level synthetic benchmark with evidence supplied, no cortex weights trained; the head is a learned
   alignment/copy reranker, not a token-level pointer into arbitrary prose and not a general reasoning claim.
   **Readout path + harder open-ended + state + consolidation (done)**: `WorkingMemoryBuffer.readout` and chat
   `/own wm pick <query> :: <a> | <b> ...` now use the learned pointer head (hybrid LM+pointer score supported);
   smoke test chose `village` from a retrieved note. LM-level hard benchmark (`working_memory_lm_eval.py`, 216 unseen
   test tasks): base LM no-note **.2685**, with-note **.4306**, pointer **1.0000**, hybrid val-selected alpha=1.0
   (pointer only) **1.0000**. Token-level span pointer (`span_pointer.py`, 674 params, 18 features, 288 unseen test
   tasks): exact span **.7917** vs fixed-length rule **.5625**; solves unseen single/phrase/number/lure 1.0, fails
   negation .4583 and deeper bridge .2917 — clear next target for deeper composition. Learned 8k in-cortex memory
   state (`memory_state.py`, **628,048 params** on frozen 13.87M 8k cortex): >256 stream (fact chunk outside last-256
   baseline), 192 unseen test tasks **.9896** vs baseline **.2656**, train/val 1.0, zero-state and fast/full wrapper
   equivalence ~0; caveats: synthetic key-value recall, write on fact chunk only, shared answer vocabulary, low-rank
   readout. Reward/utility pointer weighting (`working_memory_reward_pointer_eval.py`): clean utility +1, noisy-label
   −1; sample-weighting added; held-out test at 1.0 ceiling both rounds (no measured gain; honest negative). Pointer
   teacher→last-2-layer rank-16 LoRA (`working_memory_consolidation.py`, 98,304 params): two long runs rejected by
   retention guard (+.0118/+ .0303 val NLL); replay-heavy 20-step run accepted (val NLL delta **−.0005**, test top-1
   .4306→.4306, gold logprob −5.9219→−5.8593, +.0626), adapter `runs/metal_16k/pointer_teacher_lora.pt`.
   **Real 16k cortex test (NEGATIVE / not transferred)**: `working_memory_real_cortex.py` ported the gated memory bank
   to frozen 33.69M 16k CortexLMv2 (857,244 params; fast/full wrapper diff 0.0). >256 synthetic carry training
   stalled (train loss ~1.317 vs chance 1.386; test .2262 vs baseline .2083, n=168). Held-out natural-text early-fact
   tasks (60 tasks, 6 unseen books, real early sentence + 250-token real filler with candidate tokens removed from
   filler): LM truncated **.4667**, LM external-note **.4000**, learned state **.1833**. The 8k synthetic carry
   success did not transfer to the real 16k cortex or natural text; next step is fixing the state/write/readout
   bottleneck and evaluation at 16k before claiming general semantics. 158 tests OK.
   **True memory-token bank (follow-up, positive mechanism / neutral natural)**: `memory_tokens.py` writes K=8
   memory tokens from chunk A and prepends them as embeddings to the query chunk so the frozen 16k self-attention
   reads them directly (303,744 params, no vocab readout head; tests in `tests/test_memory_token_bank.py`). On the
   same real-16k synthetic carry test: **.9226** vs query-only **.2202** (n=168; train 1.0, val .7857). On the same
   held-out natural-text early-fact tasks: memory tokens **.4667**, LM truncated .4667, LM note .4000, prior
   low-rank state .1833 — big improvement over the failed state readout and ties the truncated baseline, but no
   natural-text edge yet. 162 tests OK.
   **Natural-task training for the memory-token bank (done)**: training mixed with 90 natural early-fact sentences from
   the 3 train books (plus 60 synthetic carry tasks) yields held-out natural-text **.8000** vs LM truncated **.4667**
   and external-note **.4000** (6 unseen books, 60 tasks; answer-place vocab shared/trained; disjoint train/test
   books; generic query template), carry test .9000 vs query-only .2000; bank 303,744 params; artifact
   `runs/metal_16k/memory_token_bank_16k_natural.pt`, results `working_memory_memory_token_natural_results.json`.
   Honest scope: first clear >baseline natural-text gain for the working-memory token bank on this controlled
   early-fact benchmark; corrected general cloze and broad natural QA still not solved; 162 tests OK.
2. **Data & training budget** — more lawful open-access corpora/domains, dedupe, curriculum, longer training/epochs,
   dropout/regularization/LR-batch tuning, RoPE context 512+; current ~11 tokens/param is far below compute-optimal.
3. **Measurement** — fix the aligned control ceiling (.875 base, target .25–.40), token-exact task coverage
   (53/280), statistical power; make improvements falsifiable before scaling. **Frozen general-semantics
   suite v1 now exists** (`general_semantics_tasks.jsonl`, 6 fresh unseen books, 144 unique arbitrary-answer
   spans, no shared pool/template; base MC 72.2% / open 2.78% / oracle ceiling 86.1% / BPB 1.351; see
   `general_semantics_protocol.md`); use it — not synthetic early-fact or the mutated 10× set — as the
   general-semantics ruler. **Suite v2 is now frozen blind too** (`general_semantics_protocol_v2.md`;
   12 fresh multi-genre books, 1,176 tasks, 6 templates, balanced 3-type distractors, 211 multi-token
   spans; base open 3.01%, MC 67.1%, oracle 80.5%, BPB 1.492; MDE 3.13 pp open / 8.53 pp MC) and is
   the pre-registered replication ruler for later mechanism cards alongside v1.
4. **Task/post-training** — richer synthetic tasks, scratchpad/STaR, propose→verify, retention-safe multi-task
   adapters; arith_mcq task expert only .267 vs .200 base, sort .867 vs .733.
5. **Inference efficiency** — KV-cache decoding, quantization/4-bit, batching, faster attention; ~24 tok/s naive.
6. **Continual learning** — auto re-encode memory after `/own sleep`, episodic→LoRA consolidation with replay/guard,
   broader router/expert data.
7. **Structured memory compression** — prototypes/summaries hybrid with salient-exact spans; better pruning policy
   than surprise-50.
8. **System-2/control** — confidence calibration, abstention, retrieval tools, cited QA, better routing/verification.

Only scale parameters after data tokens, memory utilization, measurement quality, and training recipe are stronger —
otherwise 3.7× compute buys ~1% BPB and the model still barely uses its memory.

---

## 3. Evidence rules — what counts as "comparable at smaller scale"

Every scale-up or bio-claim must be judged on the same frozen ruler:

1. **Primary metric**: BPB on held-out `corpus_v2/val.txt` (cross-tokenizer fair), plus top-1 where candidates match;
   task accuracy on `think_eval.py`; streaming gain/recall on held-out stream books.
2. **Always report cost & size**: params, unique/seen tokens, GPU-hours/cost, checkpoint bytes, memory bytes.
3. **Mandatory ablations** before claiming the memory layer helps:
   - memory ON vs OFF;
   - **gated** retrieval (max_sim / calibrated confidence) vs ungated mix — must remove the unseen-book penalty;
   - SDR keys (`k=64`) vs dense keys; surprise-gated writes vs uniform writes;
   - compressed/prototype episodes vs raw token episodes (memory bytes vs accuracy);
   - sleep consolidation ON vs OFF: **new-book gain vs old-book retention** (no catastrophic forgetting);
   - memory scaling: accuracy gain per MB / per episode, and vs simply enlarging the cortex by the same cost.
4. **Comparisons to larger plain models**: GPT-2-124M reference (BPB 1.275) and, when relevant, a same-corpus
   larger own transformer (35M / 60M ladder); report parameter ratio, data ratio, and memory bytes.
5. **No cherry-picking**: report both the trainer's fixed-window val and benchmark-v2 val slice (we currently report
   1.388 and 1.449); report failures (e.g. unseen-memory −8.4 pt, open generation 0%).

**Explicit non-claims**: cortex is not bio-plausible; no AGI claim; no general reasoning claim at 13.9M;
no parity with Qwen/DeepSeek.

---

## 4. Current gaps & next steps (priority order)

1. ~~Gate memory reads~~ **done** plus ~~re-encode memory after sleep~~ **done**: prompt-mean similarity gate with sentence-prefix TPR-85% calibration; active adapter-aligned compressed store 7,936 eps / 0.457 MB gate 0.5303, live gated cloze 36.5% (base 30.2%; mem 38.3, unseen 33.3). Refinement: learned feature gate, model-versioned memory auto-refresh in chat when `/own sleep` accepts.
2. ~~Compress the memory store~~ **done (v1)**: compact v3 dtype serialization + surprise top-25%-per-doc pruning → 0.47 MB; prototype k-means negative. Next: summary/chunk prototypes with better clustering + hybrid prototype+salient-exact store; evaluate recall/QA fidelity, not only cloze.
3. ~~Own-cortex sleep~~ **done (v1 + wired)** plus **multi-cycle**: rank-8 LoRA (294,912 params) + replay + L2 anchor + old/new guard with rollback; single-cycle A→B replay adapter `runs/rental_8k/sleep_lora.pt`; 3-book guarded replay (`sleep_cycles.py`) accepted 2/3, final val −0.0262 / pg2465 −0.0115 / pg5122 −0.0438 / pg3296 +0.0056; unguarded no-replay forgot (val +0.0247, pg2465 +0.0182). Live `/own sleep [N|path] [steps]` + auto-load verified. Next: longer cycles, auto re-encode memory after `/own sleep`, choose/switch adapters.
4. ~~Task SFT / STaR~~ **done (v1 + retention fixed)**: synthetic arithmetic+sorting SFT + one STaR round; old full FT reached arith_open greedy **0% → 36.7%** (8k) / **70%** (16k) but forgot general text (+0.84 / +2.03 val NLL). **Retention fix (`retention_sft.py`)**: LoRA rank-64 + 50% corpus replay → 8k val NLL **+0.026** (STaR greedy 20%, pass@4 56.7%), 16k val NLL **+0.037** (~54× less forgetting; STaR greedy **36.7%**, pass@4 **60%**, sort 86.7%). Next: richer task SFT at scale using the retention path; optional routing/gating of task adapter vs base; retention-regularised multi-task data.
5. **Scale ladder** **run 1 done: 16k / 33.70M** — 373.6M tokens at 326.7k tok/s (1,143 s) with batch 192 filling 20.5/24 GB VRAM,
   98–99% util; trainer val **BPB 1.293** (benchmark 1.369), gated cloze 36.5% (base 33.3%), proto_2048 active 0.183 MB,
   STaR arith_open greedy **70%**, sleep replay accepted. Next: 60M / 32k rungs (`configs/rental_16k_60m.json`,
   `rental_32k_35m.json`, `rental_32k_60m.json`) when a GPU is available; each needs the same post-run suite
   (`benchmark_v2`, `migrate_cortex`, `compress_memory`, `think_eval`, `sleep_cortex`, `task_sft` — pass `--tag`, `--checkpoint`,
   and tag-specific `--out`/`--adapter-out`/`--out-dir` so 8k artifacts are not overwritten).
   **Scale/context decision (`t_a1f7848d`)**: do not start the 60M/32k rungs or any ctx-512/deeper-training run yet —
   1/5 mechanism cards cleared narrowly and only on readout calibration, ctx 512+ would change 0/1,584 frozen prompts
   (max 176 tokens), capacity residue is 12.5–16.4% vs a larger readout gap, and val BPB plateaued at 8.17 epochs over
   45.7M unique tokens; see the scale/context decision section for the reopen triggers (T1–T4).
6. Keep the legacy word-500 hippocampus/Broca arm as a control, not the scale-up target.

---

## 5. Reproduce (python3.13, project root)

```bash
# local checks
python3.13 corpus_v2.py --clean-only          # rebuild clean corpus splits from data/gutenberg_raw
python3.13 tokenize_v2.py --vocabs 4096 8192  # BPE + uint16 token bins
python3.13 benchmark_v2.py --tag 8k --baselines --gpt2
python3.13 benchmark_v2.py --tag 8k --checkpoint runs/rental_8k/best.pt
python3.13 migrate_cortex.py --checkpoint runs/rental_8k/best.pt --tag 8k --semantic-tokens 5000000
python3.13 compress_memory.py --tag 8k        # surprise pruning/prototypes -> compressed active store + gate
python3.13 sleep_cortex.py --tag 8k --book-a 4 --book-b 5   # own-cortex LoRA sleep + replay + guard experiment
python3.13 sleep_cycles.py --tag 8k --books 6 7 8          # multi-book / multi-cycle sleep (+ unguarded ablation)
python3.13 reencode_memory.py --tag 8k                     # rebuild compressed store under adapted cortex + recalibrate gate
python3.13 task_sft.py --steps 300 --star-steps 120        # baseline synthetic task SFT + STaR (no retention)
python3.13 retention_sft.py --mode lora --lora-rank 64 --lora-alpha 128 --replay-frac 0.5 --replay-ctx 96 --steps 450 --lr 5e-4 --star-steps 150 --star-lr 1e-4 --out retention_lora64_replay_8k.json --out-dir runs/ret_lora64_replay_8k
python3.13 retention_sft.py --checkpoint runs/rental_16k_35m_vram/best.pt --tag 16k --mode lora --lora-rank 64 --lora-alpha 128 --replay-frac 0.5 --replay-ctx 96 --steps 450 --lr 5e-4 --star-steps 150 --star-lr 1e-4 --out retention_lora64_replay_16k.json --out-dir runs/ret_lora64_replay_16k
python3.13 tasks_v1.py && python3.13 think_eval.py --tag 8k --samples 8
python3.13 chat.py                             # own cortex active; /own status, /own ask, /own off ...
# rented GPU (see RENTAL_RUNBOOK.md for upload list / commands / budget cap)
python train_cortex.py --config configs/rental_8k.json
```

Key files: `corpus_v2.py`, `tokenize_v2.py`, `train_cortex.py` (`configs/`), `benchmark_v2.py`,
`general_semantics.py` / `build_general_semantics.py` / `eval_general_semantics.py` (frozen general-semantics suite v1),
`general_semantics_v2.py` / `build_general_semantics_v2.py` / `eval_general_semantics_v2.py` (blind-frozen suite v2),
`benchmark_audit.py` / `leakage_audit.py` / `stats_conventions.py` (+ `.md`) (read-only benchmark audit & controls hardening),
`pathways_16k.py` / `build_pathways_bundle.py` / `rental_pathways_run.sh` / `PATHWAYS_RUNBOOK.md` / `pathways_16k_protocol.md` (integrated pathways pilot: matched baseline, objective/data shift, pointer-copy decoder, RETRO-lite; rental bundle),
`plastic_8k.py` / `build_gs_8k_dev.py` / `build_plastic_bundle.py` / `rental_plastic_run.sh` / `PLASTIC_RUNBOOK.md` / `plastic_8k_protocol.md` (8k from-scratch plastic-pathway pilot: excitatory glutamatergic fast-weight block vs plain baseline vs param-matched baseline vs generic fast-weight ablation; frozen 8k dev ruler; rental bundle),
`plastic_8k_obj.py` / `build_obj_rental_bundle.py` / `rental_obj_run.sh` / `local_plastic_8k_obj_run.sh` / `plastic_8k_obj_protocol.md` / `configs/plastic_8k_obj.json` / `tests/test_plastic_8k_obj.py` (6L/8k objective repair, card `t_14581379`: NTP-only vs episode-loss-weight λ_ep ∈ {0, 0.01, 0.1} on the unchanged plain 6L p0 skeleton, 4 × 280M arms, parent λ_ep = 1.0 read-only reference; frozen ruler lm_block BPB bands + ruler families + eval-only 128-episode masked-recall probe; validated `dist/obj_rental_bundle.tgz`, full arms not run locally),
`plastic_8k_arch.py` / `build_plastic_8k_arch_bundle.py` / `rental_plastic_arch_run.sh` / `PLASTIC_ARCH_RUNBOOK.md` / `plastic_8k_arch_protocol.md` (8k plastic pilot architecture-reform extension: attention→plastic replacement in blocks 1&4, window-32 attention-minimal backbone + plastic after every block, generic fast-weight ablations; rental bundle),
`plastic_8k_async.py` / `plastic_8k_audit.py` / `build_plastic_async_bundle.py` / `rental_plastic_async_run.sh` / `PLASTIC_ASYNC_RUNBOOK.md` / `plastic_8k_async_protocol.md` (8k plastic pilot addendum: chunk-commit C=64 async/delayed plasticity vs exact sync control, chunkwise-parallel validation, VRAM/CUDA-async audit; rental bundle),
`plastic_8k_ext.py` / `episodes_8k_ext.py` / `build_gs_8k_dev_v2.py` / `build_plastic_ext_bundle.py` / `rental_plastic_ext_run.sh` / `PLASTIC_EXT_RUNBOOK.md` / `plastic_8k_ext_protocol.md` (8k plastic pilot episode/objective-reform extension: paraphrased + abstract role-binding + random episodes, `p1_mixed` vs parent `p1_literal_only` ablation, frozen 8k development ruler v2 with `recall_para` / `recall_role`; rental bundle),
`plastic_8k_2l.py` / `build_plastic_2l_bundle.py` / `rental_plastic_2l_run.sh` / `PLASTIC_2L_RUNBOOK.md` / `plastic_8k_2l_protocol.md` (2-layer minimal-cortex 8k plastic pilot: 6.79M–7.57M model, fill/replace placements, fast 2-min default smoke budget + full 140M option, gate/openness diagnostics; rental bundle),
`plastic_8k_2l_gate.py` / `posthoc_gate_selectivity_2l_gate.py` / `PLASTIC_2L_GATE_RUNBOOK.md` / `plastic_8k_2l_gate_protocol.md` / `local_2l_gate_fast_run.sh` / `configs/plastic_8k_2l_gate.json` (2L p1 gate-selectivity fast rerun, card `t_a1582744`: query-memory cos/L2 gate features, boosted gate AdamW group 5×/10×, wrong-book/shuffled negatives + gate BCE/InfoNCE; arms `p1_gate5x`/`p1_gate10x`/`p1_gate5x_noneg`; honest negative on selectivity),
`oracle_memory_ceiling.py` / `oracle_memory_ceiling_protocol.md` / `ORACLE_MEMORY_CEILING_RUNBOOK.md` / `local_oracle_memory_ceiling_run.sh` / `configs/oracle_memory_ceiling.json` (E1 oracle-memory ceiling, card `t_d0b7cb05`: 2L/8k oracle-copy task with KEY/QUERY/ANS markers 149–151, 4 conditions oracle/wrong_book/shuffled/none, deterministic train/dev plans, fast 300-step smoke + exploratory mid 4,883-step isolated snapshot; mid: all 3 arms `ORACLE_MEMORY_USABLE` 94.5–95.7% vs 0% controls → delivery/selectivity is the bottleneck; results `oracle_memory_ceiling_results_fast.{json,md}` + `_mid.{json,md}`),
`pattern_separation_completion.py` / `pattern_separation_completion_protocol.md` / `configs/pattern_separation_completion.json` (E2 pattern separation/completion testbed, card `t_dfc29030`: synthetic deterministic CPU testbed — binary 1024-d patterns, 32 active; overlap ρ∈{0,0.1,0.2,0.4}; partial cue mask 0/25/50%; capacity N∈{8…256}; 5 worlds; fixed random codes (no training); conditions `current_kwta64` (parent k-WTA 32/64 key ops, unit-tested equal to `FastWeightLayer`), `sparse_highd_256_16`, `sparse_highd_512_16`, `generic_delta`; controls `random_projection_dense64`, `orthogonal_sparse_256_16`, `random_codes_256_16`, shuffled cue / wrong memory / no memory; readouts raw linear vs `completion_iter3`; current k-WTA(32/64) code cosine 0.496 at ρ=0 (pigeonhole floor 0.484) / 0.653 at ρ=0.4, completion full-pattern exact 0.0% at the operating point vs 11.2%/41.2%/18.1% for 256/16, 512/16 (winner), Δ-rule; cleanup readout HELPS only 512/16 (+13.1 pp); verdict `SUPPORTED_CURRENT_CODES_HIGH_OVERLAP_SPARSE_HIGHD_WINS`, port gate `PORT_RECOMMENDED`; 27 CPU tests; results `pattern_separation_completion_results.{json,md}`),
`pattern_separation_completion_e2d.py` / `pattern_separation_completion_e2d_protocol.md` / `configs/pattern_separation_completion_e2d.json` / `tests/test_pattern_separation_completion_e2d.py` / `pattern_separation_completion_e2d_results.{json,md}` (E2d attractor-style pattern completion readout, card `t_9d002c05`; read-only E2 parent `t_dfc29030` untouched/hash-verified; isolated add-on, local CPU only, no rent/push/subagents, no 6L/8k work): read-only E2 generator/geometry with a new additive cue-noise axis n∈{0,0.25} (8 false-positive dims from the complement of the stored support, tag-11 stream), cue mask m∈{0,0.25,0.5}, ρ∈{0,0.1,0.2,0.4}, N∈{8..256}, 5 worlds, seed 20261224, 3 geometries (`current_kwta64`, `sparse_highd_256_16`, `sparse_highd_512_16` primary). Readouts (4-primary + 1 control, all parameter-free): read-only E2 `e2d-oneshot` (`read_state`) and `e2d-k3-cleanup` (`completion_readout` K=3), new `e2d-attractor-iter` (`s=cKᵀ; u=sK; c←WTA_k(u)/‖WTA_k(u)‖₂`, k=geometry k, T=8, early stop sup-norm ≤1e-6, 0 extra params/floats, W=KᵀK implicit), matched `e2d-attractor-iter-no-inhib` (`c←u/‖u‖₂`), geometry-independent `e2d-hopping` (naive ±1 Hopfield `ξ=2x−1`, `W=ξᵀξ`, sign(0)=+1, T=8; N·D floats factored ≡ dense D²=1,048,576; not param/compute matched). Pre-registered high-interference conditions at ρ=0.4: H0 operating point (mask 0.25, noise 0, N=32, 160 paired probes), H1 mask 0.5, H2 mask 0.25+noise 0.25, H3 mask 0.5+noise 0.25, H4 noise only, H5 N=64; win rule attr clears vs BOTH one-shot and K=3 (Holm m=3 within geometry×condition, task + world-cluster bootstrap CIs exclude 0, exact McNemar) in ≥1 condition on the primary geometry; F2 k3−oneshot/no_inhib−oneshot at H0 (Holm m=2); NLL paired CIs; shuffled/wrong/no-memory controls; iteration/convergence/fixed-point diagnostics. Grid 2,160 geometry-cells / 181,440 geometry-probes (+ shared hopping cells), deterministic, 185.9 s CPU. **Results: verdict `ATTRACTOR_NO_WIN_NEGATIVE`, port `NO_PORT_NEGATIVE`** — E2 refs reproduce E2 exactly (H0 primary oneshot 28.1% / k3 41.2%; 256/16 10.0/11.2%; current 0.0/0.0; separation cos identical); on `sparse_highd_512_16` at H0–H5 the attractor is **0.0% full-pattern exact at every condition** (top-1 2.5–4.4%, NLL 3.46–4.16) vs one-shot 28.1/13.8/11.2/6.2/31.2/2.5% and k3 41.2/20.6/25.6/10.6/47.5/1.9%; H0 attr−oneshot −28.12 pp [−35.0,−21.25; −35.0,−18.734], attr−k3 −41.25 pp [−48.75,−33.75; −52.5,−26.875], McNemar p≈0, none cleared; no-inhib ablation also 0.0% full (top-1 3.1% chance, leading-eigenvector blend; attr−no-inhib 0 vs 0 ns); no secondary-geometry wins. Iteration H0: attr conv frac 0.119, mean iters 8.00, key top-1 3.1%, support_eq_true/any 0.000, mean self-overlap 0.372 → spurious non-stored fixed points at ρ≥0.2. Regime note (pre-registered grid, cue m0.25_n0, N=32, diagnostic only): primary ρ=0 attr 100.0% vs k3 99.4%/oneshot 95.0%; ρ=0.1 90.0/99.4/87.5; ρ=0.2 2.5/91.2/72.5; ρ=0.4 0.0/41.2/28.1 (capacity ρ=0 m0_n0: attr 1.000 to N=64, 0.853@128, 0.099@256; ρ=0.4 m0.25_n0: 0.275@8 then 0.000) → low-interference/low-N regime only, outside the win rule. Controls at H0 at chance for the 4 primary readouts (top-1 ≤4.4%, full 0.0%). Pre-registered naive ±1 `e2d-hopping` collapsed to all-(−1) in 2 synchronous steps at every cell (conv 1.000, iters 2.00, full 0.0%, top-1 3.1%; sparse ±1 mean); post-hoc NOT-pre-registered centered covariance sparse Hopfield diagnostic (`e2d-hopping-centered`, xc=x−p, p=0.03125, 0/1 state, s←1[h>0], T=8; protocol addendum + separate `post_hoc_diagnostic` block, excluded from verdict) also 0.0% full at H0–H5 (top-1 7.5–12.5%, dense; ρ=0 m0_n0 0.150@8 → 0@32; controls full 0.0%). No 6L/language port, no 2L test proposed (falsification clause); E2's capacity_curve cells hold the last world only (read-only observation; E2d aggregates 5 worlds; E2 files/results untouched); 28 CPU tests pass; results `pattern_separation_completion_e2d_results.{json,md}`),
`oracle_memory_ceiling_e2.py` / `configs/oracle_memory_ceiling_e2.json` (E2 → 2L/8k port, card `t_dfc29030`: arm `oracle-2l-p1-e2-d512k16` = E1 `oracle-2l-p1` bio fill arm with only the key geometry swapped `plastic_dk` 64→512, `plastic_kwta` 32→16; 10,327,312 params vs 7,574,800 (+36.4%, not param-matched); backbone init bitwise equal to parent; same seed/plans/loss/conditions/eval; isolated artifacts `runs/oracle_memory_ceiling_e2/`; fast 300 steps 52.9 s: dev oracle 9/348 (2.6%) vs none 5/348, P1/P3 not cleared, `ORACLE_MEMORY_NOT_USABLE`; ruler v1 no harm; fast gate `AT_FLOOR` → no mid run, honest uninformative port; 10 CPU tests; results `oracle_memory_ceiling_e2_results.{json,md}`),
`plastic_8k_2l_e2.py` / `posthoc_gate_selectivity_2l_e2.py` / `local_plastic_8k_2l_e2_run.sh` / `plastic_8k_2l_e2_protocol.md` / `configs/plastic_8k_2l_e2.json` (E2b sparse key geometry d_k 512/k-WTA 16 in the 2L/8k plastic language pilot, card `t_f70a94e0`: add-on over frozen parent 2L module; arms `2l-p1-e2-d512k16` 10,327,312 / `2l-p1-e2-d256k16` 8,754,448 / parameter-matched plain `2l-p0-wide` d_ff 3841 10,327,296 + reused parent refs `2l-p0`/`2l-p0b`/`2l-p1`; fast 300×4,096 smoke + exploratory mid 4,883×4,096 = 20,000,768 tokens in isolated snapshot, NOT pre-registered; leakage 0/2,400+0/600 fast, 0/39,064+0/9,766 mid; fast all arms 0/232 floor; mid primary `2l-p1-e2-d512k16` 0/232 vs `2l-p1` 0/232 vs `2l-p0-wide` 2/232, primary comparisons (Holm m=2) not cleared → `AT_FLOOR_OR_UNINFORMATIVE` (not evidence against E2; no 6L port); `cloze_mc` 32.8/36.2/35.1%, BPB 2.3550/2.3596/2.3018, val NLL 5.8335/5.8565/5.8688; gate off/randomwrite hurt NLL/BPB, stateoff slightly improves (cross-chunk state not yet useful), gate-selectivity probe non-selective; results `plastic_8k_2l_e2_results_{fast,mid}.{json,md}` + `plastic_8k_2l_e2_gate_selectivity_results_mid.md`),
`cortex_v2.py`, `migrate_cortex.py`, `lora_sleep.py`, `verifier.py`, `tasks_v1.py`, `think_eval.py`,
`live.py`, `confidence.py`, `chat.py`, `RENTAL_RUNBOOK.md`, `lab_log.jsonl`, `lab_state.json`.
See `bio-brain-project` skill for module map, invariants and hard-won gotchas.
