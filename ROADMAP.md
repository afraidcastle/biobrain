# BioBrain — Overnight Lab Roadmap

> **Current design thesis & status (2026-12-22): see [`README.md`](README.md).**
> Hybrid contract: a conventional modern transformer **cortex** + a biologically inspired **compressed memory / consolidation layer** (SDR episodic store, surprise-gated writes, sleep consolidation, confidence-gated retrieval), aiming to match larger plain LMs at smaller scale. Current cortex: `runs/rental_8k/best.pt` (13.87M params, BPB 1.388 trainer-val / 1.449 benchmark-v2; GPT-2-124M reference 1.275), migrated store `cortex_v2/episodic_memory_8k.pt` (31,872 episodes, 2.14 MB), `/own` wired active in `chat.py`; thinking eval v1 in `think_results.json`.
> The sections below are the **historical overnight-lab backlog** from the earlier `corpus_big.txt` / word-500 phase (their numbers refer to that stage; do not revert to them).

Cadence: **one item per 30-minute auto tick**. Hard cap ≈ **3 min of GPU per tick** (keep the laptop cool).
Working dir: `C:\Users\User\OneDrive\Desktop\Experiment` · Python: `python3.13` (torch lives only there)
Kit entry point: `live.py` (`LiveLearner` + `EpisodicMemory` + `sleep()` consolidation) · `chat.py` · `predict_transformer.py`
Base checkpoints (do NOT retrain): `live_base.pt`, `predict_transformer.pt`
Corpus: `corpus_big.txt` — 125 Gutenberg books, ~12.84M tokens. Books 0–99 = pretrain, 100–124 = stream (`live.PRETRAIN_DOCS = 100`).

Known-good reference numbers (from the 4-book streaming demo, `live_report.json`):
held-out last-10% top-1 base → episodic +0.8…+1.4 pt; verbatim recall of read text 16% → 87–91%;
sleep ≈ neutral (old base −0.15 pt, new base +0.16 pt).

Rules for every tick: one item only; short bounded tests; **hard cap ≈ 3 min of GPU per tick**; no new heavy deps; never delete files; keep checkpoints;
never start a long GPU job after a tick that already used GPU. Record results in `lab_log.jsonl` and `lab_state.json`.

---

## Backlog — work ONLY the first unchecked item

- [x] **A. `benchmark.py` — frozen streaming protocol**  ✅ done 2026-12-22 (v1; smoke `--books 2`: 22 s wall / ~10 s GPU, old-val base 16.57%, base+episodic 16.05→16.83% (+0.79 pt), recall 17.5→92.3%, sleep rejected/rolled back (raw old 16.57→15.85). Episodes capped at 50k and read at 12k tok/book → keep runs ≤4 books, 14 books exceeded the cap/OOMed. Results: `benchmark_results.json`, protocol frozen in `benchmark.PROTO`)
  Fixed, comparable streaming benchmark over `corpus_big.txt`: 100 pretrain books / 25 stream books, fixed seed, fixed
  token caps per book, no base retraining (load `live_base.pt`). Reports per-run: held-out continuation top-1
  (base and base+episodic, last 10% of each stream book), verbatim recall on text just read (sharp k=1 mode),
  old-knowledge retention (pretrain val top-1 before/after sleep), and sleep delta (old-base Δ, new-base Δ, accepted).
  Writes `benchmark_results.json`; supports `--books N` (smoke: 1–2 books) and `--no-sleep`; reuses the frozen
  protocol so two runs are directly comparable. Acceptance: `python3.13 benchmark.py --books 2` runs under the cap
  and emits a complete JSON record.

- [x] **B. Persistent `EpisodicMemory` (save/load to disk) wired into `chat.py`**  ✅ done 2026-12-22 05:14 (live.py: `EpisodicMemory.save/load/nearest`, `LiveLearner.recall`, `load_live_vocab`, `load_live_base`; chat.py: `EpisodicChat` + `/read <N|path> [max_tokens]`, `/recall <cue>`, `/sleep`/`/save`/`/exit` persist `episodic_memory.pt`, vocab cached in `live_vocab.json`; verified: 239 episodes written, fresh process loaded them and recalled "she in with one -> child and appeared to remember her better days with a" verbatim (sim 1.000), unseen cue rejected, all old chat commands OK. Also fixed pre-existing `/predict` crash in `predict.py` and `/stats` NameError. A concurrent duplicate tick briefly edited chat.py/left `chat_memory.py` — see lab_log notes)
  Serialize the episodic store (`keys`, `vals`, `surprises`, plus dim/meta) to a checkpoint file (e.g. `episodic_memory.pt`),
  add `save()`/`load()` to `EpisodicMemory` (or a small wrapper), and wire into `chat.py`: `/read <file|N>` (read a text
  into episodic memory), `/recall <cue>` (k=1 sharp recall of what was read), `/sleep` (consolidate + persist).
  Memory must survive a process restart. Acceptance: read → exit → relaunch → `/recall` returns recalled text from the
  saved store; existing chat commands still work.

- [x] **C. Learned memory gate replacing the fixed `alpha=0.2` in `live.LiveLearner._mix`**  ✅ done 2026-12-22 05:51 (`live.MemoryGate`: 7 per-position features `max_sim, sim_margin, base_entropy, base_margin, mem_top1, mem_entropy, agree` → `alpha = lo + (hi-lo)·sigmoid(w·f+b)`, fit by CE or smooth top-1 margin; `LiveLearner(gate=...)` opt-in, default path bit-identical (benchmark v1 book-1 reproduced: base 15.17%, episodic 15.63%, +0.47 pt, recall 0.1624→0.9553). `gate_eval.py` cross-book 2-fold on benchmark v1 books 1–2 (3556 held-out positions, 10 variants, variant chosen on train fold only): **gate ties fixed α=0.2 — mean eval fixed 16.83% vs gate 16.85% (+0.025 pt; b1→b2 18.17 vs 18.17, b2→b1 15.53 vs 15.48), best scalar 16.79%, base 16.05%**. Selected gates all sit at α≈0.20–0.206. Diagnostics: per-position α oracle 21.77% (ceiling) but the features barely separate helpful from harmful positions (max_sim 0.937 vs 0.929, base margin 0.072 vs 0.182) and only the sharpest max_sim quartile prefers α=0.3 (+0.68 pt on that quartile). Pooled gate saved in `memory_gate.json`, positions in `gate_positions.pt`)
  Fit a small logistic gate over per-position features (top-1 cosine similarity to the episodic neighbours, entropy of the
  base distribution, top1–top2 margin, maybe memory agreement) that predicts when the episodic blend helps; keep the exact
  k=1 sharp recall path untouched. Train the gate on recorded (features → episodic-correct) positions from a bounded run
  and report held-out top-1 with learned gate vs fixed alpha (0.2 and the best scalar). Acceptance: measured comparison
  on the same book(s), logged with numbers; no regression vs the fixed-alpha baseline.

- [x] **D. Layer-selective sleep consolidation + semantic consolidation into the neocortex**  ✅ done 2026-12-22 06:22 (`live.LiveLearner.sleep(adapt_blocks=None|k, semantic=None)` + `_set_trainable`: k=1 trains 27.7% of params — top block + ln_f + tied head, lower blocks + embeddings frozen; default None = whole model, unchanged. `semantic_store.SemanticStore`: quantile selection of top/bottom 25% surprise episodes → co-occurrence C, PPMI→SVD→top-k codes (neocortex recipe), transition table T, context-space smoothing over the code graph; save/load `semantic_store.pt`; `sleep_eval.py --books 1` = 46 s GPU / 3 doses×3 variants). Measured on benchmark v1 book 1 (12017 read tok → 11092 episodes, base 15.17%, episodic 15.63% +0.47 pt; old-val 16.57%): sleep 60 steps lr 3e-5 — all: old raw −0.57 pt, new −0.11 pt, **rejected**; top1: old −0.34 pt, new −0.21 pt, accepted (within tol); top2: old −0.48 pt, new +0.21 pt, accepted. Dose 120 steps lr 1e-4 — all rejected (old −1.34, new −1.56), top1 rejected (old −1.18, new −0.57), top2 rejected (old −1.58, new −0.88). Layer-selective sleep consistently forgets less (|old Δ| top1 < top2 < all at both doses) but sleep is still ~neutral-to-negative on new-book base → guard keeps rejecting; semantic store: selected 5546/11092 (50%), held-out top-1 unigram 5.0% / bigram(all read) 11.1% / store raw 12.0% / ctx-smoothed 12.1% (λ 0.2–0.5) / output-space smoothing 11.4% (hurts). Files: `live.py`, `semantic_store.py`, `sleep_results.json`, `semantic_store.pt`, `sleep_eval.py`)
  `sleep()` currently fine-tunes the whole 3.3M model. Add an option to freeze the lower transformer blocks and adapt only
  the top block / head (opt-in flag, default behaviour unchanged), and add a semantic-consolidation step that distils
  high-confidence / high-surprise episodes into the slow semantic store (`neocortex.SemanticCortex` codes or an equivalent
  semantic projection). Acceptance: bounded sleep run reporting old-base Δ, new-base Δ, accepted/rolled-back, and whether
  semantic consolidation moved any measurable number.

- [x] **E. BPE / subword vocabulary upgrade**  ✅ done 2026-12-22 06:29 (`bpe_vocab.py`: pure-Python byte-level BPE, GPT-2-style pre-tokeniser (leading space = part of the word), 256 bytes + EOS + 1,536 merges → vocab **1,793**, 0% OOV, exact round-trip, trains in 6 s CPU on 30 M chars of pretrain books 0–59 → `bpe_vocab.json`; `bpe_eval.py`: bounded equal-wall-clock tiny-transformer comparison (d=128/2 layers/ctx 128, pretrain books 0–19 = 139k sents, 40 s per model, val = held-out last 10% of stream books 101–102). Stats on those 2 stream books (198,599 words): **V=500 word vocab drops 38.5% of tokens = 56.0% of characters**; BPE 1.75 tok/word, 2.51 chars/token. Tiny models: word-500 (0.48M params, 17 epochs/1.56M tok) **bpc 2.061 on vocab-word chars**, top-1 16.1%/top-5 34.8%; BPE-1793 (0.64M params, 8 epochs/3.16M tok) **bpc 2.192 on the same chars (+0.13 bpc worse)** but full coverage — **bpc_all 2.945 over every word** incl. the 38.5% OOV tokens the word model never sees. Conclusion: BPE removes the OOV hole but at this tiny budget does NOT beat the word model on shared characters; `live_base.pt` untouched (word-level, unusable with BPE) — `bpe_vocab.py --show "..."` prints subword splits. Files: `bpe_vocab.py`, `bpe_eval.py`, `bpe_vocab.json`, `bpe_results.json`, `bpe_tiny.pt`, `bpe_word_tiny.pt`)
  Replace/augment the V=500 word vocab with a small BPE so OOV content words stop being dropped; keep `live_base.pt`
  usable or train a tiny base within the budget. Lowest priority: do not start it while A–D are incomplete.

---

## Status log conventions

- `lab_log.jsonl` — append only, ONE JSON object per line:
  `{"ts": "...", "item": "A", "action": "implemented|tested|blocked|noop", "summary": "...", "files": ["..."], "test_cmd": "...", "test_result": "...", "gpu_seconds": 0, "next": "..."}`
- `lab_state.json` — machine-readable state: `items[<id>].status ∈ {todo, in_progress, blocked, done}`, `last_tick`, `gpu_minutes_used` (cumulative), `current_item`.
- Tick a checkbox here ONLY when the item is implemented AND its bounded test passed.

---

## Weak-spot pass (follow-up session) — all done 2026-12-22

- [x] **W1. Sleep consolidation tuning** — opt-in knobs in `live.sleep` (`anchor`, `old_weight`, `select`, `early_stop`/`eval_every`, `head`/`topK_nh`, `rng_seed`) + `benchmark.py --sleep-*`. Target (+0.5 pt new, old drop ≤0.3 pt) **not met**: pure-new ceiling ≈ +0.4 pt; best accepted = 8-book day `adapt_blocks=2 old_weight=0.45 batch=16 lr=7e-5 300 steps tol=0.003 seed=1234` → new **+0.33 pt / old −0.22 pt** (seed-sensitive; without seed override +0.38/−0.53 rejected). Defaults bit-identical. Results: `sleep_sweep_results.json` (~44 variants).
- [x] **W2. Multi-book SemanticStore + third term** — `live._mix` `(1−a−b)p_base + a p_ep + b p_sem`; 4 books: b=0.05 → +0.07 pt (noise), higher b worse; 8 books no gain → **default off**. Saved `semantic_store_mb.pt`, `semantic_store_mb_q50.pt`; `memory_bridge` prefers them. Results: `benchmark_sem_b4.json`, `benchmark_sem_b8.json`.
- [x] **W3. Quartile gate (CPU)** — `gate_quartile_eval.py`: best in-sample 16.90% vs 16.70 fixed; cross-book mean **+0.035 pt** → not wired. `gate_quartile_results.json`.
- [x] **W4. Confidence/self-monitor + abstention** — `confidence.py`, `confidence_eval.py`: CV ECE **0.0227**, AUROC 0.697; abstention: top-50% **24.07%**, top-70% 20.17%, top-80% 18.91%. Wired into `mind.py` (abstain threshold 0.05, “(I don't know)”) and `chat.py` (“I don't know.” + `/teach` hint).
- [x] **W5. Inference-time search** — `search.py` one-step lookahead: cloze 1500 positions base 16.93 / mix greedy 18.00 / lookahead **18.40 (+0.40 pt)** / oracle@5 37.8; `chat.py /search <words>`.
- [x] **W6. Cognitive state persistence** — `mind_state.json` (workspace/affect/drives/seen) + `affect_state.json` save/load; `chat.py` restores at startup, `/mind` restores, `/save` and exit persist; verified round-trips.
- [ ] **W7. Full-coverage BPE base (optional)** — needs ~17 min GPU run; keep word-level `live_base.pt`.

### Next candidates (after W1–W6)
1. Unified conversational QA (`/ask`): episodic/semantic recall + confidence abstention + Broca answer.
2. Drive-driven reading order experiment (curiosity selects next book; boredom triggers `/sleep`).
3. Revisit sleep after a larger/full-coverage base model (data ceiling was the blocker).
