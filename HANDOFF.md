# BioBrain — handoff brief (fresh Hermes session)

Project: `C:\Users\User\OneDrive\Desktop\Experiment` (Windows, bash terminal). Python: **`python3.13`** (torch lives only there; torch 2.14.1+cu130, CUDA RTX 3050 Laptop 4.3 GB).
**Load the skill `bio-brain-project` first** (`skill_view(name="bio-brain-project")`) — it holds the module map, conventions and gotchas. This file is the compact authoritative context from the previous (very long) session.

## What this project is
A biologically-inspired brain layered on a tiny language model:
- hippocampus (spiking sparse associative memory, one-shot teaching) — `bio_brain.py`, `continual.py`
- neocortex semantic codes + spreading-activation thought — `neocortex.py`, `word_codes.json`
- Broca speech GRU conditioned on tone/concept — `cortex.py`, `speech_cortex.pt`
- **live learner** (`live.py`): frozen transformer cortex + one-shot kNN `EpisodicMemory` (no gradient) + sleep consolidation + drives
- **cognitive layer**: global workspace (`workspace.py`), affect/appraisal (`affect.py`), integrative loop (`mind.py`), memory bridge (`memory_bridge.py`)
- chat orchestrator `chat.py` (commands: `/think /mind /predict /read /recall /dream /teach /sleep /stats /emotion /save /exit`)

## Verified current state (numbers to trust)

**Corpus / models**
- `corpus_big.txt`: 125 Gutenberg books, 8.0M train / 0.88M val tokens at V=500 word vocab. Baselines on the standard split: unigram 7.2%, bigram 15.3%, trigram 17.7%.
- `live_base.pt`: transformer d=256, 4 layers, ctx 128, 3.32M params — pretrained 2 epochs **only on books 0–99** (val top‑1 17.1%). This is the base used for streaming evaluation.
- `predict_transformer.pt`: same config trained 12 epochs on all 125 books → 20.3% top‑1 / 43.6% top‑5 — **contaminated for stream books, don't use for episodic benchmarks** (pretrain-val baselines only).
- `corpus_big.txt` / `live_base.pt` / `predict_transformer.pt` / `episodic_memory.pt` / `semantic_store.pt` must not be overwritten or deleted.

**Episodic learner (`live.py`)** — the working piece
- Episodic memory = kNN over last-layer hidden states (`k=16, temp=0.08, alpha=0.2`), mixed `p = (1-a)·p_base + a·p_mem`; sharp recall mode (`k=1,temp=0.01,alpha=0.8`) for verbatim recall.
- Streaming results on held-out last 10% of unseen books: base→+episodic **+0.8 to +1.4 pt** top‑1; verbatim recall of read text **16%→87–91%**; no weights changed.
- Persistent store `episodic_memory.pt` (fp16 keys) + `live_vocab.json` ({version, vocab[500]}); keys depend on `live_base.pt` — if base retrained, invalidate store.
- `EpisodicMemory.query_probs(..., return_maxsim=True)` gives `{'max_sim','sim_margin'}` diagnostics.

**Benchmark v1 (`benchmark.py`, frozen PROTO)** — the ruler for comparisons
- `python3.13 benchmark.py --books 2` (~22 s wall, ~10 s GPU; never >4 books; memory cap 50k episodes): old‑val base 16.57%, base 16.05% → episodic 16.83% (+0.79 pt), recall 17.5→92.3%, sleep rejected/rolled back.
- Has `--books N`, `--no-sleep`, `--device`, `--out`. Writes `benchmark_results.json`.

**Sleep consolidation** (`LiveLearner.sleep`) — WEAK SPOT #1
- Layer-selective `adapt_blocks=k` (top k blocks + ln_f + tied head; k=1 trains 27.7% params, k=2 51.4%); lower blocks/embeddings frozen.
- Results (book 1, old-val 16.57%): 60 steps lr 3e‑5 — all: old −0.57 pt/new −0.11 rejected; top1: old −0.34/new −0.21 accepted; top2: old −0.48/new +0.21 accepted. Stronger dose 120@1e‑4 all rejected. **Sleep is neutral-to-negative on new-book base accuracy.** Guard rolls back when old drops > tol.
- `replay_priority=1.0` kwarg added (affect/drive quota multiplier): `eff_frac=clamp(surprise_frac*priority,0.05,1.0)`; verified 1.4 → 126/149 blocks replayed (vs ~90 at 1.0); CLI `--replay-priority`.
- `prepare_old_replay` keeps full pretrain stream for unbiased rehearsal sampling.
- `semantic_store.SemanticStore` (slow memory): quantile-selected episodes → C, PPMI→SVD→top‑k codes, transition table T, context-space smoothing; `consolidate(vals, surprises)`, `probs(ctx, smooth, lam)`, `evaluate(sents)`, save/load `semantic_store.pt` (~3 MB). Book 1 held-out top‑1: unigram 5.0 / bigram-all 11.1 / store raw 12.0 / ctx-smoothed 12.1%. Distilled from **one book only** so far.

**Learned memory gate** — WEAK SPOT #3
- `live.MemoryGate` (7 features → logistic alpha), opt-in `LiveLearner(gate=...)`; cross-book 2-fold on books 1–2 (3556 positions): gate **ties fixed α=0.2** (16.85 vs 16.83%, +0.025 pt); oracle per-position α 21.77%; sharpest `max_sim` quartile (>0.962) prefers α=0.3 (+0.68 pt on that quartile).
- `gate_positions.pt` holds feats + p_base/p_mem + targets → CPU-only follow-up experiments (no GPU).

**BPE** — `bpe_vocab.py` (pure-Python byte BPE, vocab 1793, 0% OOV, round-trip exact, 6 s CPU) + `bpe_eval.py`/`bpe_results.json`. Tiny 40 s comparison: word‑500 bpc 2.061 (top‑1 16.1%) vs BPE 2.192 on shared chars; bpc_all 2.945 (covers 100%, word vocab drops 38.5% tokens/56% chars). No BPE base trained (~17 min GPU needed — out of scope unless asked).

**GPT-2 comparisons** — `compare_models.py` / `gap_eval.py` / `model_comparison.json` / `gap_eval.json`
- V=500 top‑1 on 300 positions: ours 15.0% vs GPT‑2 zero-shot 15.3% (trigram 16.0%). BPC on identical filtered stream: ours 1.514 vs GPT‑2 1.945 (diff −0.43 [−0.46,−0.40]); raw stream GPT‑2 doc-context BPB 1.545 vs our V=500 model covering only 55% of chars (68.6% tokens). `transformers` installed; gpt2 cached.
- Do not over-claim: ours wins only on the narrow filtered protocol; on full raw text GPT‑2 is far ahead.

**Cognitive layer (just built)**
- `workspace.GlobalWorkspace(capacity=5, decay=0.85, threshold=0.08, max_age=12)` — decay/evict/refresh/compete, broadcast, save/load.
- `affect.Affect` — `appraise(surprise, novelty, accuracy, repetition, drives)` → valence/arousal/mood; `temperature_scale()`, `replay_priority()`.
- `mind.Mind(seed, personality, capacity)` — per tick: propose (semantic spread, curiosity novelty boost, refractory) → attend (softmax temp×affect) → appraise → broadcast; homeostatic `_update_drives` (original `DriveSystem.update` collapses curiosity/knowledge in solo loops — don't use); blocks immediate repeats. Runs CPU ~1 s. `python3.13 mind.py --input "cat" --steps 10 --trace`, `--personality explorer`, `--no-memory`.
- `memory_bridge.MemoryBridge` — loads `live_vocab.json` + `semantic_store.pt` + `episodic_memory.pt` transitions; `recall(word,k)` proposes next words (semantic probs + episodic bigram counts). `Mind.hear()` injects `kind="recall"` items into workspace when a word is recognised; `_propose` merges memory (weighted 1.5×s) with spread; chosen recall thoughts show `(recall)` in trace.
- `chat.py` wiring: `life.affect = Affect()`; each normal turn appraises (conf/novelty); `choose_tone()` maps mood→Broca tone when |valence|≥0.1 or arousal≥0.5; `scaled_modifiers()` scales speech temperature by `affect.temperature_scale()`; `/think` passes scaled temp; `/predict` temp × scale; `/stats` prints `[affect]`.
- Whole-brain smoke test: `python3.13 chat.py` → `/mind cat`, `/think cat`, `/read 100`, `/recall <cue>`, `/sleep`, `/stats`.

## WEAK SPOTS TO FIX (priority order)

1. **Sleep consolidation is neutral/negative** (weak spot #1).
   Goal: new-book base top‑1 **+≥0.5 pt** while old-knowledge drop ≤0.3 pt, measured with `benchmark.py` v1.
   Ideas: longer "days" (stream 4–8 books before sleeping instead of 1); `adapt_blocks=1` or even adapters (LoRA-style low-rank on attention/FFN) rather than full layers; lower lr (1e‑5) / more steps with strong rehearsal; `old_ratio` higher; surprise fraction 0.4–0.8; replay_priority 0.6–1.4 from `Affect.replay_priority()`; check old-val eval uses enough sentences (use `pre_val[:4000]`).
   Must keep default `sleep()` behaviour bit-identical for existing benchmark runs (new options opt-in).
2. **SemanticStore + memory bridge only from one book** (#2).
   Distill semantic store across several streamed books (`LiveLearner.read_book` accumulates `self.memory.vals/surprises`; run `semantic_store.consolidate(...)` or `sleep(semantic=store)`), then test blending `p_semantic = store.probs(...)` as a **third term** in `LiveLearner._mix` (alongside episodic kNN): `p = (1-a-b)*p_base + a*p_episodic + b*p_semantic` — sweep small b (0.05–0.2) on `benchmark.py`, report top‑1. Also `memory_bridge` should reflect multi-book store.
3. **Learned memory gate gives no gain** (#3) — CPU-only experiment using `gate_positions.pt`: implement & test the quartile rule (`alpha=0.3` when `max_sim>~0.962`, else 0.2) or a 2-3 feature gate restricted to that quartile; compare to fixed 0.2 on the saved positions (same 3556), then wire as opt-in in `_mix` only if it beats fixed. No GPU needed.
4. **Confidence / self-monitor + abstention** (#4).
   Add a small `confidence.py`: per-prediction confidence from base entropy/margin + episodic support (`max_sim`, memory agreement); calibrated abstention ("I don't know" / ask) in `chat.py` and `mind.py`. Evaluate expected calibration error (ECE) / accuracy-vs-confidence on held-out benchmark positions (use `gate_positions.pt` or benchmark run); file `confidence_eval.py` with numbers. Wire into chat: low confidence → say unsure instead of guessing (without breaking existing behaviours; keep `/teach` hint).
5. **Inference-time search ("thinking before speaking")** (#5, after 1–4).
   `search.py`: generate k candidate continuations/proposals from LM + episodic/semantic; score by coherence/surprise/drives; pick best before Broca speaks; evaluate on cloze/consistency vs greedy/sampling. Small bounded experiments.
6. **Cognitive state persistence** (#6).
   Save/load `Mind` state (workspace slots, affect valence/arousal, drives, seen counts) to JSON (e.g. `mind_state.json`) and `life.affect` in `chat.py`, so mood/working memory survive restarts; hook into `/save`, `/exit`, startup.
7. (Optional/later) full-coverage BPE base (~17 min GPU, needs user ok) → update bridge/mind; keep word checkpoints intact.

## Rules / gotchas
- **Run scripts, never `python3.13 -c "..."`** — unattended approval blocks inline `-c`. Write a `.py` file and run `python3.13 file.py`.
- **GPU cap: keep each run ≤3 minutes of GPU** (laptop heat concern; user awake now, but respect cap; CPU analyses are free). Use `CUDA_VISIBLE_DEVICES=""`/`--device cpu` when possible.
- **Never delete/overwrite** `live_base.pt`, `predict_transformer.pt`, `corpus_big.txt`, `corpus_fake...`, `episodic_memory.pt`, `semantic_store.pt`, `live_report.json`, `ROADMAP.md`, `lab_log.jsonl`, `lab_state.json`. New files alongside; append logs.
- Measured on GPU: 4 GB VRAM is tight — free models via `del`/`torch.cuda.empty_cache()`, batch ≤64 for GPT-2 comparisons.
- Benchmarks: after any change, rerun `python3.13 benchmark.py --books 2 [--no-sleep]` and compare to the reference numbers above; never report without a measured number.
- Update `bio-brain-project` skill (`skill_manage(action="patch")`) and append to `lab_log.jsonl` + update `lab_state.json` / `ROADMAP.md` when an item is done (append-only log, one JSON object per line: `{"ts","item","action","summary","files","test_cmd","test_result","metrics","notes","next"}`).
- Background cron jobs are **paused** (`fa6c2ee7f313` default, `ed2010749134` auto-worker) — no ticks running; don't resume unless asked.
- Previous session history is huge; do not try to read it all — `HANDOFF.md` + skill + `ROADMAP.md`/`lab_state.json`/`lab_log.jsonl` are the context.
