# BioBrain experiment compendium — what works, what does not, what can be ported

_Compiled 2026-12-25 from a read-through of the experiment folder: 190 top-level Python modules, ~60 protocol/result Markdown files, `README.md`, `PROJECT_INDEX.md`, result JSON/Markdown, archived remote results under `_archive/remote_*_20261225/`, and git history/tests. Evidence rules: frozen suites v1/v2 and the 8k dev ruler v1 are never mutated; fast = smoke only; mid = exploratory unless pre-registered; claims require matched controls and paired CIs + exact McNemar after Holm. Frozen shas: GS v1 `d427378d…`, GS v2 `f90ccbea…`, 8k dev ruler v1 `013f9f75d411f01f`._

---

## 1. Executive summary

1. **The strongest recent result is a synthetic mechanism, not yet a language result.** The sparse content-addressed **engram bank + capture-gated slow consolidation** (E3c) delivers **99.93% true / 91.21% `slow_only`** vs **12.60%** matched control on the 2L/8k associative-recall taskbed, at **+0 new params** over E3c's bank, **280,106 added params** (vs 787,984 dense fast-weight parent), **31,982 added FLOPs/token** (vs 2.49M), **316 MiB** VRAM (vs 632 MiB), with **zero replay gradient into fast keys**. It resolves E3's harm and E3b's consolidation loss.
2. **The full 6L/8k plastic-core NULL was an objective confound, not a refutation.** Parent loss `CE_ntp + 1.0·CE_ep` gave ~341× per-token episode weight and crushed language health (BPB 2.099 vs earlier 8k 1.388). Objective repair recovered BPB **1.419–1.581**, frozen-ruler `cloze_mc` **+20.7–27.6 pp**, `recall_far` **+3.5–5.6 pp**, `recall_near` **+8.1–17.2 pp**, and episode probes learned. Practical best balance: **λ_ep = 0.01** (1.475 BPB, 10.3% recall_far, 50% episode probe); pure NTP ceiling 1.419. Adoption candidate by fixed rule is λ=0.1 (1.581), but 0.01 is the better practical choice.
3. **The ontology of the working mechanism is now clearer.** What works: sparse high-d keys (E2), content-addressed engram delivery (E3c), boundary/novelty capture into a detached slow store (E3c/E4), persistent schematic slow memory across episodes (E5), and repaired episode weighting. What does not: scalar gates, replay gradients into fast keys, prediction-error/utility capture specificity, explicit sleep replay/homeostasis, bidirectional feedback, capture-on-replay, metaplasticity, gated low-rank working-memory rules, attractor completion readout, freeze-and-dream-style controllers, and all frozen-cortex memory bolt-ons tried earlier.
4. **Two major language tests are still outstanding:** **E8** (2L/8k language test of E3c capture + λ_ep=0.01; full 140M arms on a cheaper GPU; running) and **E9** (grow-and-prune on the engram bank; queued behind E8). **No 6L/8k port is queued** until E8 reads.
5. **What is port-ready today** splits into (a) production/chat wiring already present (working-memory buffer + KV cache, pointer/span heads, metal stack + gate v2 bridge, sleep LoRA + replay/guard, retention-safe LoRA SFT/STaR, memory-token bank prototype), (b) mechanism recipes ready for the next controlled language test (E3c bank + capture, repaired objective, E5 schema/persistent store), and (c) things explicitly not to port (closed/nulled mechanisms listed below).

---

## 2. Master results table (chronological / by family)

### 2.1 Backbone, metal stack, and frozen benchmarks (pre-dec-24)

| Item | Result | Evidence / status | Portability |
|---|---|---|---|
| Backbone v2 at 16k / 33.7M (`arch_v2.py`, `configs/abl_16k_fullkv_gelu_full.json`) | Best **BPB 1.291 / top-1 33.89%**; GELU full-MHA + RoPE + RMSNorm beats SwiGLU/GQA variants; RoPE earns its keep; RMSNorm slightly better; lr 5e-4 beats 3e-4 | Full 196.6M-token ablation on 4090; multi-seed block wins at 13.88M (ΔBPB −0.103 short / −0.129 long); v2 speed −14.8% vs baseline | **Port-ready** for future 16k backbone; do not reopen 60M/ctx512 until scaling triggers |
| Frozen GS suite v1 / v2 | Base v1: open 4/144, MC 104/144, oracle ceiling ~86%, BPB 1.351; v2 base: open 3.01%, MC 67.13%, oracle 80.47%, BPB 1.4915 | v1 frozen 6 books; v2 blind 12 books, 1,176 tasks; audit v1 clean, v2 has one same-work leak at `pg1122` | Measurement ruler only; never train on these books/tasks |
| Scale/context decision | **DO NOT SCALE** currently | T1–T4 triggers; 3.7× compute buys ~1% BPB while memory remains underused | Keep gate closed until data/memory/objective evidence changes |
| Benchmark audit | v1 clean; v2 `pg1122` same-work leak flagged; oracle ceiling corrected 86.1%; GPT-2-124M reference MC 104/144 | Controls hardened; stats convention adopted | Use audit rules for every future claim |

### 2.2 Legacy chat / memory stack (still wired or available)

| Mechanism | What works | What does not / caveat | Port status |
|---|---|---|---|
| 10× memory root + SpanStore | 10× heldout midblock 598/600, long300 320/320, chained 39/40, false triggers 0/2000 | Large external store; exact-flag caveat for SDR keys; not a cortex memory solution | Existing chat memory backend |
| Gate v2 + learned bridge | Bridge∧gate-v2 NLL **1.963** vs 2.308 gate-only; top-1 .653 vs .639; zero unseen-val harm | Stored-prefix / retrieval readout only; corrected 10× general cloze still null (158/280 = base) | **Wired in chat.py**; keep as read path, not general-semantics evidence |
| Parameter-free working-memory buffer + KV cache | BM25 buffer top-1 **.717/.750** vs truncated .217/.250 on 60 planted-fact tasks; KV cache exact (max logit diff 1.8e-5) | Multi-hop weak (.333/.500); KV cache speed 0.93–0.99× (launch-bound); 4.39 MB cache | **Opt-in `/own wm` in chat.py**; positive on controlled tasks |
| Reward/neuromod × working-memory buffer | Synthetic ambiguous retrieval **0.00 → 0.90**; inverted feedback 0.00; no-harm before first feedback | Synthetic mechanism check; no weights changed; reward can ossify misattributed notes | Opt-in chat `/own wm reward`; mechanism prototype |
| Learned copy/pointer head (409 params) | Synthetic hard suite **1.000** vs rule copy .667 / heuristic .542; 216 unseen tasks | Readout-level with evidence supplied; not token-level arbitrary prose | Wired via `/own wm pick`; use as readout scaffold only |
| Token-level span pointer (674 params) | 288 unseen tasks exact span **.7917** vs rule .5625; single/phrase/number/lure 1.0 | Negation .458, deeper bridge .292; open-ended composition weak | Readout prototype; next target deeper composition |
| Gated in-cortex memory state at 8k (628K params on frozen 13.87M) | Synthetic >256 carry **.9896** vs no-state .2656; 192 unseen tasks | Did **not transfer** to real 16k cortex: synthetic .226 vs .208, natural early-fact .183 vs truncated .467; needs internal state bottleneck fix | **Do not port as-is**; 8k synthetic only |
| True memory-token bank on frozen 16k (K=8, 303,744 params) | Synthetic carry **.9226** vs .2202; natural early-fact with natural training **.8000** vs truncated .4667 / external-note .4000 (60 tasks, 6 unseen books) | Single controlled early-fact benchmark; shared answer-place vocab; no broad QA/general cloze yet | **Best memory-token prototype**; candidate for controlled extension, not advertised as general memory |
| Sleep LoRA + replay/guard | New-book gain with 25% replay and guard; multi-cycle accepted 2/3 with rollback of harmful cycle; re-encoding restores live gated cloze to 36.5% | Guard rejects harmful no-replay sleep; multi-cycle can still roll back; adapter/load/re-encode plumbing works | **Wired live** `/own sleep`; keep replay+guard+reencode |
| Task SFT + STaR | STaR arith_open greedy **36.7%** (pass@4 70%) vs base 0%; sort solved; retention fix via LoRA r64 + 50% replay (+0.037 NLL at 16k vs +2.026 full FT) | Full FT forgets general language; LoRA r64 retains strong task gains with small drift; task suite synthetic | **Port-ready engineering pattern** for adapters; use `retention_sft.py`, not full FT |
| Episodic→LoRA memory distillation v1–v6 | v6 tuned last-2-layer rank-64: val Δ +.0014, heldout stored **.4667→.4917**, memory-active **.0588→.0784** vs teacher .961 | Modest; v3/v4 fail retention; no general gain; not default wired | Low priority; keep as consolidation research artifact |
| Retrieval-conditioned readout over train-only datastore | In-store oracle ceiling reproduces MC 99.3%; no unseen-context gain (MC 104/144 flat, open 4/144 flat) | Content-specific NLL gain absent; outlier-driven shifts only | **Closed** |
| Instruction/paraphrase robustness | Honest negative on top-1; NLL shifts are generic format calibration; wrapper-strip cheat checked | No instruction-selective mechanism | **Closed** |
| Open-vocab reranker v1 / v2 / v3 | v1 4→11/144 (7.64%, narrow bar); v2 4→14/144 (9.72%) but strict bar (c) fails (wrong-book 15 vs 14), gate holds | v3 16/144 = 11.11% on v1 (McNemar p=0.0042), v2 untuned 25/432 = 5.79% (p=0.0005) but **v2 MC regression** 262 vs 290 (p=0.0015); multi-token 0/30 v1; controls OK; v2 pg1122 audit leak | **Readout/verifier diagnostic only**; not a memory module |
| Meta-learning MAML pilot | Honest negative: open 4→8/144, NLL CI includes 0; shuffled-support 9/144, static head 11/144; MC 104→95 | No transfer/retention gain | **Closed** |
| Data/supervision ceiling pilots (MTP heads, GPT-2 distillation) | Both arms `honest_negative_not_cleared` | No ceiling lifted on frozen v1 | **Closed** |
| Integrated pathways pilot (16k continued training, 9 conditions) | All C0/C1/C2/C3 + controls **honest_negative_not_cleared**; base open 4/144; c1 random-span/c2 shuffled rolled back by retention guard | Data/objective/pointer copy/RETRO-lite at 37.36M tokens did not move frozen v1 | **Closed** |
| 8k plastic extensions (arch/async/ext) | Built, CPU tests/leakage/smoke bundles; no full rental results | Full runs still unexecuted; not evidence | Deferred; old bundles only |
| Dopamine/cortisol/hypnagogic/subject-head/divided-attention controllers | Some synthetic/mechanism diagnostics; incomplete; not beating fixed baseline | Cortisol chronic daydream hurts; mixed rescues to baseline; snap precision ~chance; divided attention interference | **Closed / do not re-open** without new evidence |
| Prototype/summary compression, post-hoc frozen-cortex memory bolt-ons | Negative/no consistent gain; prototype k-means low self-recall | — | **Closed** |

### 2.3 From-scratch plastic / engram arc (E-series)

| Experiment | Verdict / key numbers | Evidence class | Can it be ported? |
|---|---|---|---|
| **E1 oracle-memory ceiling** (`oracle_memory_ceiling.py`) | **Positive**: 2L/8k arms exploit supplied spans at **94.5–95.7%** (330–333/348) vs wrong-book/none 0%; shuffled only L=1 (114/348) and **0/116 for L=2,3**; Holm p<.001; `PLAIN_ARM_EXPLOITS_SUPPLIED_MEMORY_BACKBONE_OK_DELIVERY_SELECTIVITY_IS_THE_BOTTLENECK` | Exploratory mid 20M tokens, 2L/8k | Backbone-capacity diagnostic; **not a module**; use to define delivery/selectivity tests |
| **E2 separation/completion** (`pattern_separation_completion.py`) | **Supported synthetic**: current k-WTA64 code cos **0.496** (floor .484), completion **0/160 (0%)**; sparse d512/k16 cos **0.039**, completion **41.2%** (66/160, Holm p<1e-6); d256 11.2%; generic Delta 18.1%; K=3 cleanup helps d512 +13.1 pp only | Synthetic deterministic; no text | **Port the geometry insight** (d_k512/k16, sparse high-d keys, content gate/K3 cleanup) into key encoders; do not port k-WTA64 as-is |
| **E2b sparse geometry in 2L language** | `AT_FLOOR_OR_UNINFORMATIVE`: fast oracle port 9/348 vs none 5/348 (P3 not cleared, Holm .375), mid `recall_far` **0/232** all arms | Fast + exploratory mid 20M | **Not yet portable to language**; E8 should test with capture/objective; old port uninformative |
| **E2c in-model associative bridge** | Fast `TASK_NOT_LEARNED_AT_FAST`: all arms chance CE 2.777 = ln16; mid early-stopped at chance (p1 4,883 CE 2.774; p0-wide 4,883 CE 2.773; d512 3,600/4,883 CE 2.777) | Fast + partial mid; task/training floor | **Closed/parked** until easier task; no geometry verdict |
| **E2d attractor completion** | **Negative** `ATTRACTOR_NO_WIN_NEGATIVE`: iterative attractor (+/− lateral inhibition) never cleared win rule vs one-shot and K=3 cleanup in pre-registered high-interference conditions; naive ±1 Hopfield collapses; post-hoc centered diagnostic low-ρ only; no port | Deterministic synthetic CPU | **Do not port**; attractor readout closed |
| **E3 engram + replay consolidation** | **Mixed / harm**: fast true 100%, mid delivery **85.52%** vs plain/dense ~12% (+73 pp, Holm p≈0); `slow_only` **30.00%** vs matched **12.60%**; efficiency 280K added params vs 788K dense, 32.7K vs 2.49M added FLOPs/token, 321 vs 632 MiB; **but matched control true 100% → HARM_REGRESSION −14.48 pp**: replay gradients degraded fast-key separation | Exploratory mid 20M, synthetic | **Do not port replay-gradient coupling**; keep the sparse bank/delivery idea; use E3c capture instead |
| **E3b stabilize replay (detach/freeze/signal)** | **`HARM_REMOVED_CONSOLIDATION_LOST`**: detach/frozen-fast restore true **100%** and key separation (write cos 0.12/0.009 vs E3 .576) but `slow_only` falls to **12.52/12.89%** (matched 12.60, ns); signal 14.89% below 25% floor | Exploratory mid 20M | **Do not port detach-only**; proves replay coupling did both |
| **E3c capture-gated engram consolidation** | **`CAPTURE_SEPARATION_SUPPORTED`**: primary `capture-slow` true **99.93%**, `slow_only` **91.21%** vs matched **12.60%** (+78.6 pp, Holm p≈0); novelty capture 99.68% / **93.26%**; capture-off 100% / 12.43%; all controls ~12–13%; 0 new params, 280,106 added, 31,982 added FLOPs/token, 316 MiB VRAM; slow-term CE reaches zero params; fast-key separation preserved | Exploratory mid 20M, single seed, synthetic | **Top mechanism candidate**; E8 is testing the 2L/8k language port now; do not 6L port until E8 reads |
| **E3d capture-signal ablation** | **`PE_BOTH_CLEARED_RETENTION_GUARD_UNHEALTHY`**, falsification **`ENDOGENOUS_FAILS_VS_BOUNDARY` / `RANDOM_MATCHES_ENDOGENOUS`**: PE 98.61% / 79.86%; utility 97.85% / 83.37%; random 98.49% / 85.38%; boundary 99.93% / 91.21%; novelty 99.68% / 93.26%; all new arms `fast_only` 100 but reward guard unhealthy; tag accumulation makes timing/density matter more than signal | Exploratory mid 20M | **Do not port PE/utility signal specificity**; boundary/novelty capture rule stays |
| **E4 tag-and-capture cascade** | **`TAG_CAPTURE_CASCADE_SUPPORTED`**: capture window W=24, capture consumes tag; true **99.98%** (cap_A 100%, cap_B 99.95%) vs tag-only 12.16%, matched single-timescale 49.66% (recency 8.74/90.58), parents 12.16%; all Holm p≈0; added params 247,338; FLOPs 31,189 vs 2.49M; VRAM 376 vs 807 MiB; state 98,304 floats (3× dense) and ~2.4× slower | Exploratory mid 20M, synthetic; hand CAP_MARK | **Port the cascade rule** (tag decay, capture window, transfer-on-capture, consumes tag) as basis of E3c; do not port hand CAP_MARK claim as general signal |
| **E5 cross-episode systems consolidation + sleep + schema** | **`CROSS_EPISODE_SCHEMA_SUPPORTED_REPLAY_NEUTRAL`**: persistent slow store; schema-consistent `slow_only_prior` **90.58% vs 12.50% inconsistent** (+78.08 pp, Holm p≈0); early assimilation 100% vs 33.5%; replay-uniform old-episode retention **12.03% vs 15.00% replay-off = −2.97 pp** (not a benefit; Holm p=8e-6); replay-off schema prior 75.59%; controls ~12% | Exploratory mid 20M | **Port persistent slow store + schema consistency idea**; **do not port explicit sleep replay/homeostasis as retention booster** |
| **E6 bidirectional/replay-capture/metaplasticity** | **All negative**: `BIDIRECTIONAL_BOTH_CLEARED_RETENTION_GUARD_UNHEALTHY`; M1 `BIDIR_INTERFERENCE`; M2 `REPLAY_CAPTURE_NOT_ABOVE_BOUNDARY` (99.73/92.02 vs boundary 99.93/91.21); M3 `META_HISTORY_NEUTRAL_VS_RANDOM` (99.71/90.87 vs random 99.76/92.82); bidir 98.97/92.70, bidir-off 99.93/91.21; no supported mechanisms; delayed arm deferred | Exploratory mid 20M, synthetic | **Do not port** bidir/replay-capture/metaplasticity |
| **E7 working-memory state vs episodic** | **`CAPACITY_NOT_STATE_MECHANISM`**: gated low-rank state near/far 100/100 vs parents 22–23/12.6; param-matched wide **100/100 (+0.00 pp tie)**; gateoff still 100%; zero control ~23/12.6; stateoff/chunkreset kill far; `carry_prev` lower (~73/69 vs wide 71/56); guards healthy | Exploratory mid 20M, synthetic | **Do not port the gated low-rank state rule**; generic state capacity works but is not a validated working-memory mechanism; needs language evidence |
| **Objective repair (6L/8k p0)** | **`OBJECTIVE_REPAIRED_ADOPT_CANDIDATE`**: λ=1 parent BPB 2.099/val NLL 5.289; `obj-ntp-only` **1.419**/3.521; `obj-ep-0.0` 1.472/3.661; `obj-ep-0.01` **1.475**/3.673; `obj-ep-0.1` 1.581/3.957; frozen ruler improvements: cloze_mc +20.7–27.6 pp, recall_far +3.5–5.6 pp, recall_near +8.1–17.2 pp; episode probes learned (short span-exact 35.9–51.6%); leakage 0 | Full 280M × 4 arms, pre-registered, rented 4090 | **Port immediately** as training objective for all future 6L plastic/hybrid arms; practical best λ_ep=0.01; NTP-only language ceiling |
| **E8 2L/8k language port of E3c + λ_ep=0.01** | **Running** (`t_9baf70e6`; worker building `plastic_8k_2l_e8.py`); controls: capture-off, plain p0, param-matched; full 140M arms on cheaper GPU | Pending | **Decision gate before any 6L port** |
| **E9 grow/prune on engram bank** | **Queued** (`t_56f62175`, gated after E8): slot grow/prune (dynamic cap 32→64/96, utility/usage pruning) and optional sparse-mask variant under capacity stress; fixed-32 E3c refs; no evidence yet | Todo | Pending; do not assume grow/prune is active in current engram code |

### 2.4 6L from-scratch core pilot (2026-12-25)

| Arm (280M tokens) | Recall_far | Cloze_mc | Cloze_open | Recall_near | lm_block BPB | Val NLL |
|---|---|---|---|---|---|---|
| p0 plain | 11/232 (4.7%) | 79/174 (45.4%) | 1/174 | 3/87 | 2.0993 | 5.2888 |
| p0b param-matched | 12/232 (5.2%) | 85/174 (48.9%) | 1/174 | 4/87 | 2.0926 | 5.2789 |
| p1 bio plastic | 12/232 (5.2%) | 84/174 (48.3%) | 0/174 | 3/87 | 2.0914 | 5.1322 |
| p2 generic fast-weight | 12/232 (5.2%) | 88/174 (50.6%) | 1/174 | 7/87 | 2.0784 | 5.0696 |

Verdict: **NULL** (p1−p0 recall_far +0.43 pp, CI [−0.86, +1.72], Holm p=1). Crucially, the later objective repair shows this run was **uninterpretable for mechanisms** (language health crushed by episode loss weighting). Do not use this pilot as evidence against engrams/capture.

---

## 3. What works — consolidated list

**Synthetic mechanism wins (clean, controlled, pre-registered or exploratory-mid; not yet language-general):**
1. **E3c sparse engram bank + boundary/novelty capture-gated slow consolidation** — 99.93% fast / 91.21% slow-only, matched 12.60%, 0 new params beyond bank, 2.8× fewer added params / 76× fewer added FLOPs than dense fast weights, zero replay gradient into fast keys.
2. **E4 tag-and-capture cascade** — capture window W=24, tag consumes on capture, 99.98% vs 49.66% single-timescale / 12.16% tag-only; mechanistic explanation of why capture works.
3. **E5 persistent slow schema store** — schema-consistent 90.58% prior slow recall vs 12.50% inconsistent; early assimilation 100% vs 33.5%; no sleep replay needed for schema gain.
4. **E2 sparse high-d geometry** — d_k512/k16 separates (cos 0.039) and completes (41.2%) vs current k-WTA64 0.496 / 0%; content-gated K3 cleanup helps.
5. **E1 oracle ceiling diagnostic** — backbone uses supplied memory at 94.5–95.7%; wrong-book/none 0%; delivery/selectivity is the bottleneck.
6. **Objective repair** — λ_ep=0.01 fixes language health on 6L p0 without killing episode learning; pure NTP ceiling 1.419 BPB.

**Legacy/controlling positives (controlled benchmarks or engineering):**
- Backbone v2 (33.7M) BPB 1.291; RoPE/RMSNorm/GELU choices validated.
- Retention-safe LoRA r64 + 50% replay task/STaR training; sleep LoRA with replay+guard; re-encode memory after sleep.
- Parameter-free working-memory buffer + KV cache; learned pointer/span readout on controlled synthetic tasks; reward/neuromod buffer coupling synthetic gain.
- Memory-token bank on 16k: natural early-fact .8000 vs .4667 truncated (single controlled benchmark, 303,744 params).
- Gate v2 + learned bridge stored-prefix NLL 1.963 vs 2.308, no unseen-val harm (read path only).
- Verifier v3 readout: first v1-clearing representation readout (16/144 open; v2 25/432) — but MC regression and readout-only.

**What "works" does NOT mean:** none of the E-series synthetic results has yet moved the frozen general-semantics suites v1/v2; all positives are single-seed exploratory/controlled with explicit caveats. E8 is the gate.

---

## 4. What does NOT work / is closed

**E-series negatives (honest, do not port):**
- **E3 replay gradient consolidation** (HARM_REGRESSION; matched control true 100% vs 85.52%).
- **E3b detach/freeze-only**: restores 100% delivery but kills slow consolidation (12.5–12.9% vs matched 12.60); consolidation requires a different path (capture, E3c).
- **E2d iterative attractor / Hopfield completion readout**: no win over one-shot/K3; closed.
- **E3d prediction-error/utility capture signal specificity**: PE/utility/random no better than boundary/novelty; random matches endogenous; retention guards unhealthy.
- **E5 explicit sleep replay + homeostatic downscale as retention booster**: replay-uniform old-episode retention 12.03 vs 15.00 replay-off (−2.97 pp); nearest thing to neutral; schema gain came from persistent store/schema, not replay.
- **E6 bidirectional slow→fast feedback**: interference; bidir-off matches E3c; guard unhealthy for bidir.
- **E6 capture-on-replay**: 99.73/92.02, non-inferior but not above boundary 99.93/91.21.
- **E6 metaplasticity (history-dependent threshold)**: neutral vs matched random-threshold (99.71/90.87 vs 99.76/92.82).
- **E7 gated low-rank working-memory state rule**: param-matched wide ties +0.00 pp; gateoff still 100%; generic state capacity carries, gating not supported; no near/far dissociation (both 100%; chunkreset kills far).
- **E2b/E2c language ports**: at floor / task not learned; E2 parked.
- **Full 6L p1/p2 NULL**: confounded by objective; do not report as mechanism negative; rerun only with repaired objective if porting.
- **2L language fast/mid runs** (`2l-p1`, `p1-replace`, etc.): floor on recall_far (0–8/232), BPB 2.30–2.63; full 140M not run; gate selectivity null (gates behave as per-head bias; Δ(true−wrong_book) ≤0.0013, 29-book CIs include 0).

**Legacy negatives / closed:**
- Post-hoc frozen-cortex memory/readout bolt-ons; retrieval-conditioned readout; natural-trace LoRA; semantic memory v2; instruction/paraphrase robustness; meta-MAML readout; data/supervision ceiling (MTP/distill); integrated pathways 9 conditions; open-vocab reranker v2 strict bar / v3 MC regression; learned memory-state 16k transfer; prototype/summary compression; dopamine/cortisol/hypnagogic/subject-head/divided-attention controllers (mostly neutral/negative); full-FT task SFT forgetting (retention regression; use LoRA + replay instead); MoE-60M pre-scale; meta-learned routing/plasticity; synthetic early-fact showpieces as headline evidence.
- **Note on grow-and-prune:** the old `bio_brain.py` `GrowingSparseSNNLayer.grow_and_prune` still exists (growth for unreachable outputs; low-magnitude prune; prune disabled by default in `auto_train`/`continual`), but the active from-scratch plastic/engram line does **not** currently use grow/prune. E9 will test it on the engram bank.

---

## 5. What can be ported

### 5.1 Port now (engineering / already wired, evidence-backed within scope)

| Item | Where | Port action / scope |
|---|---|---|
| **Repaired objective λ_ep=0.01** | `plastic_8k_obj.py` / objective repair results | Use `CE_ntp + 0.01·CE_episodes` (or pre-registered token-normalized equivalent) for every future 6L plastic/hybrid training run; keep pure `obj-ntp-only` as language ceiling; never use λ=1.0 for 50/50 mix without re-baselining. For 2L/8k E8 uses same objective. |
| **Backbone v2** | `arch_v2.py`, `configs/…gelu_full.json` | Keep GELU full-MHA + RoPE + RMSNorm for 16k/33.7M/future; do not reopen 60M/ctx512 without new scale triggers. |
| **Metal stack + gate v2 bridge** | `metal_stack.py`, `bridge_readout.py`, `chat.py` | Already wired in chat; keep as retrieval read path; do not treat as general-semantics fix. |
| **Working-memory buffer + KV cache + pointer/span readouts** | `working_memory.py`, `copy_pointer_head.py`, `span_pointer.py` | Opt-in chat `/own wm`; controlled-benchmark only; readout-level; span pointer negation/deeper bridge weak. |
| **Memory-token bank** | `memory_tokens.py`, `working_memory_memory_token_bank.py`, `runs/metal_16k/memory_token_bank_16k_natural.pt` | Candidate for controlled early-fact >256 memory; 303,744 params; natural training needed; not general QA. |
| **Sleep LoRA + replay/guard + reencode** | `sleep_cortex.py`, `sleep_cycles.py`, `reencode_memory.py`, `chat.py` `/own sleep` | Keep as episodic→cortical consolidation procedure; always guard and re-encode store after sleep; multi-cycle rollback expected. |
| **Retention-safe LoRA SFT/STaR** | `retention_sft.py`, `runs/ret_lora64_replay_*` | Use LoRA r64 (alpha 128) + 50% replay for task adaptation; never full-FT without retention. |
| **Verifier v3 representation readout** | `open_vocab_reranker_v3` / verifier scripts | Diagnostic/readout only; v1 open 16/144, v2 replication 25/432 but MC regression; do not call memory module. |

### 5.2 Port candidates — synthetic-only, require language validation before 6L/port

| Candidate | Evidence | Port gate / next step |
|---|---|---|
| **E3c sparse engram bank + boundary/novelty capture slow store** | **Best mechanism** (99.93/91.21 synthetic, 280K added params, ~31.9K FLOPs/token, 316 MiB, zero replay grad) | **E8 is testing the 2L/8k language port with λ_ep=0.01**. Port to 6L only if E8 beats capture-off and matched plain on frozen 8k ruler without language harm. |
| **E4 tag-and-capture cascade rule** | 99.98% vs 49.66% single-timescale | Already folded into E3c; port the rule (not the hand CAP_MARK claim) if E8 passes. |
| **E5 persistent slow store + schema consistency** | 90.58% vs 12.50% schema prior; early assimilation | Candidate for cross-episode/continual language later; **do not** include sleep replay/homeostasis (neutral/negative). |
| **E2 sparse key geometry** | Synthetic separation/completion win | Key geometry to test in the E8/E3c port; old E2b language port flat, so validate again with capture/objective. |
| **E7 generic carry state capacity** | 100% near/far vs ~12% parents, but param-matched wide tie | Not a validated mechanism; only consider as generic state module with width-matched control; needs language test; do not claim gating. |
| **E9 grow/prune on engram bank** | Pending (queued behind E8) | Wait for E9; capacity-stress taskbed + fixed-32 controls; no port unless it beats fixed bank under overload and preserves standard E3c. |

### 5.3 Do not port (closed branches)

- Replay-gradient consolidation into fast keys (E3), detach-only replay (E3b), prediction-error/utility capture signal specificity (E3d), explicit sleep replay/homeostasis (E5), bidirectional slow→fast feedback (E6), capture-on-replay (E6), history-order metaplasticity (E6), gated low-rank WM state rule (E7), attractor completion readout (E2d), E2b/E2c language ports as currently configured, old 6L p1/p2 arms (confounded; not evidence).
- All frozen-cortex memory/readout bolt-ons, retrieval-conditioned readout, instruction/paraphrase robustness, meta-MAML, MTP/distillation, pathways, prototype compression, controller zoo (dopamine/cortisol/hypnagogic/subject-head/divided-attention), MoE-60M pre-scale, meta-routing.
- Scalar learned gates as a memory mechanism; k-WTA64 current code geometry without sparse high-d fix.

---

## 6. Recommended port path and decision gates

1. **Finish E8 first** (2L/8k language; E3c bank + λ_ep=0.01; capture-off/plain/param controls; full 140M arms on cheap 8 GB GPU). Decision: if `e8-capture` clears `recall_far` / `lm_block` vs controls without language harm → proceed to a **6L/8k port card** with repaired objective; if flat/null → iterate on language capture interface, not 6L.
2. **Let E9 run after E8** (grow/prune engram bank under capacity pressure). Only combine with E3c/6L if it beats fixed-32 under overload without standard regression.
3. **If E8 passes, port in this order:**
   - Objective λ_ep=0.01 (mandatory) and E3c engram bank + capture slow readout into 6L/8k from scratch.
   - Matched controls: plain p0, dense p1 / param-matched, capture-off, matched-extra-token; frozen 8k ruler; full 280M; leak audit 0.
   - Only after a 6L/8k win, consider 16k/33.7M and frozen v1/v2 suites. Do not reopen scaling/60M without triggers.
4. **Keep all port claims within evidence class:** synthetic/exploratory mid is directional only; single seed; no general-semantics claim until frozen v1/v2 results exist. Repaired objective fixed the old language baseline; treat old 6L p1/p2 null as uninterpretable.

## 7. Artifact map

- Core results: `README.md` §2, `readme_copy.md` (synced), `PROJECT_INDEX.md`, `ROADMAP.md`.
- Frozen suites: `general_semantics_tasks.jsonl` (v1 sha `d427378d…`), v2 hashed; `general_semantics_protocol{,_v2}.md`; `build_gs_8k_dev*.py`.
- E1–E7: `oracle_memory_ceiling*`, `pattern_separation_completion*`, `plastic_8k_2l_e2*`/`e2c*`/`e3*`/`e3b*`/`e3c*`/`e3d*`/`e4*`/`e5*`/`e6*`/`e7*`.
- Objective repair: `plastic_8k_obj*`, `dist/obj_rental_bundle.tgz` (sha `3d1a0575…`), results in `_archive/remote_obj_20261225/`.
- Remote mid results: `_archive/remote_{e3c,e3d,e5,e6,e7,obj}_20261225/`; `_archive/remote_plastic_8k_20261225/plastic_8k_results.md`.
- E8/E9: `plastic_8k_2l_e8.py` in progress; E9 queued.
- Licensing: `LICENSE` (AGPL-3.0-or-later), `LICENSE-CONTENT` (CC BY-SA 4.0), `CONTRIBUTING.md` (DCO), `CODE_OF_CONDUCT.md`, `SECURITY.md`, `.github/` issue and PR templates, `THIRD_PARTY.md`.
