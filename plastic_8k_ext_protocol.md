# 8k plastic pilot extension — paraphrased / abstract (role-binding) episodes + P1-mixed vs literal-only ablation (card `t_b6002d79`)

Status: **pre-registered before any extension arm is trained or evaluated.** At the time of
writing: the extension episode plans (`runs/gs8k_dev/ext/episodes_ext.npz`,
`episodes_ext_random.npz`) are built and audited (`runs/gs8k_dev/ext/leakage_ext.json`), the
development ruler v2 (`general_semantics_8k_dev_v2_tasks.jsonl`, 1,102 tasks, sha
`51bc21c9cd86…`, v1 subset sha `013f9f75d411…` unchanged) is frozen, and only CPU unit tests,
a tiny-model sanity check and a 2-step GPU smoke per arm have run. No extension arm has been
trained for the budget or evaluated on the ruler, so no arm-selection or tuning on the ruler has
occurred. Nothing here is edited after seeing arm results.

Parent: card `t_b68d52d0` / `plastic_8k_protocol.md` (8k from-scratch plastic-pathway pilot:
p0 / p0b / p1 / p2, 280.0M tokens, seed 20261224, frozen 8k development ruler v1). This card
is the split-out **episode/objective-reform** piece: it does **not** change the p1 architecture.

## Question

The parent pilot asks whether pretraining an excitatory glutamatergic fast-weight pathway
jointly from scratch helps long-range masked recall (`recall_far`). Its episode objective is
**literal**: the gold span appears identically earlier in the stream. This extension asks:

1. **Does the episode objective buy semantic generalisation beyond literal copy?** i.e. if the
   supporting evidence in the context is a *paraphrase* of the gold (morphological /
   orthographic / pre-registered synonym variant — never the exact gold tokens) or an
   *abstract role binding* (a pre-registered role glyph is bound to an arbitrary value span and
   queried by glyph), does a p1 model trained with those episodes learn them and transfer to
   held-out books, compared with the same p1 architecture trained on literal-only episodes?
2. **What does it cost?** Does the reform hurt literal recall (`recall_far`), in-context recall
   (`recall_near`), cloze (`cloze_open`, `cloze_mc`) or language-modelling BPB (`lm_block`)?

## Arms (same 8k backbone / config / data / budget as the parent pilot)

Backbone, optimisation, data stream, NTP windows, seed (20261224), lr schedule, budget
(68,359 steps × 4,096 tokens = 279,998,464 tokens, 8 NTP windows + 2 × 1,024-token episodes per
step) are **identical to the parent** (`plastic_8k.py` constants, `windows.json`). Only the
episode plan fed to the two episode slots changes.

| arm | architecture | episodes (2 × 1,024 tokens / step) | params |
|---|---|---|---|
| **p1_literal_only** | p1 (parent) | parent `episodes.npz`: 100 % literal (long + short slots) | 14,658,832 |
| **p1_mixed** | p1 (unchanged) | mixed extension plan: 50 % literal, 25 % paraphrase, 25 % role-binding | 14,658,832 |
| **p1_random_episodes** | p1 (unchanged) | random-target control plan: gold = random train-only span absent from the stream | 14,658,832 |
| **p2_mixed** (optional) | p2 (generic fast weights) | mixed extension plan | 14,658,832 |

- **p1_literal_only = the parent p1 run, reused, not retrained.** Same architecture, same
  literal episodes (parent `episodes.npz`), same budget. Stated explicitly: the literal-only
  baseline is the parent p1 checkpoint evaluated on the v2 ruler.
- **p1_random_episodes** isolates "extra 1,024-token episode loss" from recall-structured
  targets: same stream/loss structure, but the scored gold span is drawn from a random other
  offset of `train.bin` and does not occur anywhere in the episode stream (no in-context
  support ⇒ targets are random train-only spans).
- **p2_mixed** is optional (cheap to add on the same bundle); the pre-registered bars do not
  depend on it.

## Extension episode plan (deterministic, built ONLY from `corpus_v2/v2_8k/train.bin`)

Implemented in `episodes_8k_ext.py`; anchors are the parent `windows.json` episode anchors
(50 % of the 4,096 tokens/step are episodes, exactly as in the parent). Every episode is a
1,024-token stream of train.bin tokens processed as 4 × 256-token chunks with the plastic state
carried across chunks (BPTT); the loss is the mean CE over the gold tokens at the masked query
positions `q−1 … q+L−2` in the final chunk (`q ≥ 770`), masked with the parent-registered blank
sentinel id **93** (`~`), loss weight `EP_BETA = 1.0`. No v1/v2 book, task file or template
string is read or used; no external text or model is used.

Pre-registered per-episode variant mixture (`p1_mixed`, `p2_mixed`): stratified per slot —
every block of 4 step indices carries `{literal ×2, paraphrase ×1, abstract ×1}` permuted by
`SeedSequence([DATA_SEED_EXT=20261235, slot, 20261224])`; slot 0 = long-range slot, slot 1 =
short-range slot (parent slot semantics). Target counts: **literal 68,360, paraphrase 34,180,
abstract 34,178** (total 136,718 = 2 × 68,359).

**As-built plan counts** (`episodes_ext.npz`, sha `91a61c89…`, from the audit): literal **68,378**
(34,188 long / 34,190 short; includes 18 emergency fallbacks converted from paraphrase/abstract
and 430 parent-style literal fallbacks), paraphrase **34,180** (17,090 / 17,090; of which
**7,422 = 21.7 % are recorded degenerate literal fallbacks** — 1,998 long, 5,424 short — because
no paraphrase pair satisfying the no-literal-copy constraint exists in that stream), abstract
**34,160** (17,081 / 17,079; **1,043 = 3.1 % relaxed/fallback**, 80 of them `wide` region;
1,473 including wide). Effective composition of the mixed plan: 50.0 % literal, 25.0 %
paraphrase (78.3 % genuine paraphrase pairs / 21.7 % degenerate literal), 25.0 % role-binding
(96.9 % strict unique-value bindings). The degenerate episodes are recorded per episode
(`fallback`, `wide` flags) and counted in `leakage_ext.json`; `recall_para` / `recall_role` on
the ruler contain no fallbacks.

### literal (variant 0) — parent construction
Slot 0: the identical gold span (L ∈ {1,2,3} with probs 0.5/0.3/0.2) occurs earlier at distance
300–1,000 tokens. Slot 1: identical span 8–186 tokens earlier inside the final chunk (`p ≥ 768`).
(Same construction code path as `plastic_8k.py episodes`; the mixed plan draws its own literal
instances, a fresh deterministic sample of the same distribution.)

### paraphrase (variant 1)
- Gold = a whole word at `q` in the final chunk (train.bin token span of natural token length
  1–3, lowercase not in `STOP`, word-boundary-exact), masked with the sentinel.
- Supporting evidence = an earlier **paraphrase variant** of the gold word under the
  pre-registered relation **`para_forms(word)`** = regular English inflection rules
  (forward+backward: plural/3sg, past, -ing, comparative/superlative, -ly, plus inverse stripping)
  ∪ a fixed **59-family** irregular table (say/said, come/came, know/knew, man/men, good/better …)
  ∪ **case** variants (lowercase ↔ capitalised) ∪ a fixed hand-written **synonym** table
  (**93 groups / 364 word forms**: say/tell/speak, big/large/great, happy/glad/pleased …;
  `SYN_GROUPS` in `episodes_8k_ext.py`, fixed before any run). No external resource.
- **Literal copy impossible:** the exact gold surface must NOT occur anywhere in the model's
  memory/attention region before `q` (slot 0: `[q−1000, q)`; slot 1: `[q−256, q)`).
- Slot 0 band: anchor distance 300–1,000 tokens. Slot 1 band: 8–240 tokens, anchor inside the
  final 256-token chunk (`p ≥ 768`). Widened second pass (still literal-free): slot 0 any anchor
  ≥ 300 tokens back; slot 1 band unchanged.
- Deterministic fallback (recorded, `fallback` flag): when a 1,024-token stream admits no
  paraphrase pair under those constraints (mostly the short slot of low-density text), the slot
  falls back to a literal exact-copy episode. The audit reports the exact degenerate count per
  slot; these episodes still count as `paraphrase` in the mixture accounting.

### abstract / role-binding (variant 2)
- **Pre-registered role glyphs (6 single tokens, rarest distinct punctuation tokens in the 8k
  vocab):** ids `(2, 61, 27, 3, 29, 59)` = `#  ^  <  $  >  \` (`ROLE_IDS`, natural train
  frequency 26–145 occurrences in 49.2M tokens).
- Construction on the train stream at `off` (the natural 1,024 tokens are the carrier):
  - K = 6 bindings written at positions `b_r` (one per equal segment of the binding region,
    minimum gap 8 tokens, role→position permutation random per episode). A binding is
    `role_glyph  value  \n`: the glyph overwrites token `b_r`, the value is the natural token
    span at `b_r+1 … b_r+L_r` (whole word, ≤ 3 tokens, non-STOP, **occurs exactly once** in the
    stream), and `\n` (id 198, parent separator) overwrites `b_r+1+L_r`.
  - Slot 0: all bindings ≥ 300 tokens before the query (outside the 256-token context).
    Slot 1: bindings inside the final 256-token chunk (`b ≥ 768`, attention-reachable).
  - Query: at `q ∈ [770, 1021]` (short slot `q ∈ [840, 1021]`), token `q−1` is the target role
    glyph and `q … q+L−1` is the masked gold; the gold is the value bound to that role.
    Matching must be structural (glyph → value): the value occurs once, the role order is
    random, and the target role is random, so content similarity and "most recent value"
    heuristics carry no signal beyond 1/K.
  - Relaxed fallback (recorded, `fallback` flag): if the strict pool fails (junk/table streams
    with almost no words), the short binding region is widened back to `[512, q−20]` (`wide`) and
    the value pool is relaxed to any space-led 1–3-token span (numbers allowed) that need not be
    unique. Both flags are stored per episode and audited.

### random (variant 3) — control plan `episodes_ext_random.npz`
Literal-shaped stream, gold span (L ∈ {1,2,3}) drawn from a random other offset of `train.bin`
and verified absent from the whole episode stream. Used by `p1_random_episodes`.

### Leakage / hygiene audit (`runs/gs8k_dev/ext/leakage_ext.json`)
16-token shingle audit of **every** materialized extension episode stream (mixed 136,718 +
random 136,718) against the 29 held-out dev books: **0 hits**; all anchors inside recomputed
train-book boundaries (**0 violations**); per-episode integrity assertions (sentinel placement,
gold present at the anchor/binding, paraphrase anchor ≠ gold and gold absent from the memory
region, abstract value unique & role glyph counts, random gold absent from stream): **0 bad**.
Frozen v1/v2 template disjointness: the extension introduces **no** template string; the only
added markers are the role glyphs / newline / sentinel, and the role glyphs occur **0** times in
any frozen v1/v2 question template (`general_semantics_v2.TEMPLATES`, `V1_TEMPLATES`; the v2
task file was never opened).

## 8k development ruler v2 (`build_gs_8k_dev_v2.py`)

Frozen **before** any extension arm evaluation. The frozen v1 ruler is read, sha-verified and
copied **verbatim** into v2 — it is never modified (`general_semantics_8k_dev_tasks.jsonl` sha
`013f9f75…` unchanged; v1 meta unchanged). v2 adds two pre-registered mechanism families on the
**same 29 held-out corpus_v2 books** with the **same whole-book bpe-8k encodings** and exact
token-boundary checks (1,102 tasks; v2 sha `51bc21c9cd86…`, meta
`general_semantics_8k_dev_v2_tasks.meta.json`):

| family | n | construction |
|---|---|---|
| `cloze_open` / `cloze_mc` / `recall_far` (primary) / `recall_near` / `lm_block` | 174 / 174 / 232 / 87 / 29 | copied verbatim from frozen v1 |
| **`recall_para`** (extension primary) | **232** (8/book) | gold word span (1–3 tokens, natural token length) at `q`; a paraphrase variant of the same word (`para_forms`: morphological 167, synonym 46, orthographic/case 19; 0 other) occurs 300–1,000 tokens earlier; the exact gold surface does **not** occur anywhere in the 1,000-token region before `q` and the gold does not occur in the stream at all (literal copy impossible); stream = natural held-out book tokens up to `q`, scored span-exact top-1 teacher-forced with chunked state carry |
| **`recall_role`** (abstract mechanism) | **174** (6/book) | the abstract construction above applied to held-out book token streams of length 1,024: 6 role-glyph → value bindings at random positions ≥ 300 tokens before the query, all inside the earlier part of the stream (outside the 256-token context), stream ends with the target role glyph at position 1023 (query), the gold is the unique value bound to that glyph; scored span-exact top-1 teacher-forced with chunked state carry |

Pre-registered properties: `recall_para` never has a literal earlier occurrence of the gold;
`recall_role` always has all bindings ≥ 300 tokens before the query (the last two chunks may be
attended, the bindings may not), the target value occurs exactly once in the stream, and every
role glyph occurs exactly once at its binding (+ once at the query for the target role).

**Known confound, stated up front:** `recall_role` is a *format-transfer / mechanism* family.
The role-binding grammar is introduced by this reform, so the parent literal-only p1/p0/p2
models are at chance by design; a gain there shows the reform teaches the mechanism, not that it
improves general language competence. `recall_para` is the primary extension endpoint because
it is the family the literal-only model has (in principle) all the data to solve but no
objective pressure to; a gain there is the semantic-generalisation claim under test.

**MDE** (approximate paired `2.8·sqrt(2p(1−p)/n)·100` pp): `recall_para` n=232 → 4.43 pp at
p=.03, 7.80 at p=.10, 13.0 at p=.50; `recall_role` n=174 → 5.12 / 9.01 / 15.0; the v1 families
are as in the parent protocol. Observed-base MDEs are reported in the results. Effects below
these are underpowered.

## Pre-registered hypotheses and falsification

- **H1 (paraphrase transfer — extension primary).** On `recall_para` top-1, **p1_mixed > p1_literal_only
  and p1_mixed > p1_random_episodes** with the full criterion (positive difference, book-cluster
  bootstrap CI and task-level CI both exclude 0, Holm-adjusted exact McNemar p < .05 over the
  confirmatory family below). If H1 fails while `recall_role` also fails, the objective reform
  buys nothing at this scale → reported NULL, no scale-up justified by this card.
- **H2 (abstract mechanism).** On `recall_role` top-1, p1_mixed > p1_literal_only (same
  criterion; c3). Falsified if p1_mixed stays at the literal-only level on `recall_role` (the
  mechanism is not learnable at 14.6M params / 280M tokens) — an important honest negative for
  the architecture-reform card.
- **H3 (no harm).** p1_mixed must not harm any of `cloze_open`, `cloze_mc`, `recall_near`,
  `recall_far` top-1 or `lm_block` BPB relative to p1_literal_only (and relative to
  p1_random_episodes). Harm ⇒ verdict `PILOT_POSITIVE_WITH_HARM` / `HARM`: the reform trades
  literal/in-context performance for paraphrase, which is reported as such.
- **Retention (c4).** `recall_far` p1_mixed vs p1_literal_only is the retention check: a
  reform that gains paraphrase but *loses* literal recall is reported but does not clear H1's
  no-harm requirement.

### Statistics convention (identical to the parent protocol)

Per `stats_conventions.py`: paired comparison on the same tasks — (1) paired **book-cluster
bootstrap** 95 % CI (29 books resampled with G = 29, pooled accuracy difference in pp, 4,000
resamples, seed 1234), (2) **task-level paired bootstrap** CI, (3) exact two-sided **McNemar**
p on discordant counts, (4) per-book counts, (5) MDE at the observed base rate. Continuous
endpoints (NLL/token, BPB) use paired mean differences with task and book-cluster bootstrap CIs.

- **Confirmatory family (Holm m = 4, all two-sided):**
  - **c1 (PRIMARY):** p1_mixed − p1_literal_only on `recall_para` top-1
  - **c2:** p1_mixed − p1_random_episodes on `recall_para` top-1
  - **c3:** p1_mixed − p1_literal_only on `recall_role` top-1
  - **c4:** p1_mixed − p1_literal_only on `recall_far` top-1
- **H1 cleared** iff c1 and c2 clear the full criterion. **H2 cleared** iff c3 clears it.
- **No harm** per family in {`cloze_open`, `cloze_mc`, `recall_near`, `recall_far`}: p1_mixed vs
  {p1_literal_only, p1_random_episodes}, Holm m = 2 McNemar per family; harm iff the
  book-cluster CI is entirely below 0 and Holm p < .05. `lm_block`: block-bootstrap CI of
  `BPB(p1_mixed) − BPB(baseline)`; harm iff its lower bound > 0.
- **Verdict:** `PILOT_POSITIVE_PENDING_REPLICATION` (H1 cleared, no harm),
  `PILOT_POSITIVE_WITH_HARM` (H1 cleared, harm present), `HARM` (no H1 gain, harm present),
  else `NULL`. `abstract_mechanism_learned` = H2 cleared (reported separately).
- **Single seed** 20261224 only (budget). Any positive is `PILOT_POSITIVE_PENDING_REPLICATION`:
  a claim needs replication at seed 20261225 with the frozen v2 ruler and code; the frozen 16k
  suites (v1 confirmation, v2 blind) are untouched.

## Rental plan (do not run the full budget locally)

- `rental_plastic_ext_run.sh` on a ≥ 24 GB GPU (RTX 4090 class): 2 × 280M-token training runs
  (`p1_mixed`, `p1_random_episodes`; optional `p2_mixed`) + trainer-val + v2 evals for
  `p1_literal_only` (= parent p1 checkpoint), `p1_mixed`, `p1_random_episodes` (+ optional
  `p0`, `p0b`, `p2`, `p2_mixed`) + plug-in controls + summarize. Fully resumable (checkpoint
  every 1,000 steps; completed arms/evals skipped on re-run).
- The parent training runs (p0/p0b/p1/p2) are **not** repeated here: run the parent bundle first
  (`dist/plastic_8k.tgz`), which produces `runs/plastic_8k/p1/ckpt.pt` = `p1_literal_only`;
  this extension bundle (`dist/plastic_8k_ext_episodes.tgz`) contains everything else including
  the parent checkpoints' eval code paths.
- Time/cost estimates (Linux RTX 4090, from the parent's measured step times): p1-like arms
  45–70 min each → 1.5–2.3 h for the two required runs; v2 evals (1,102 tasks × 5 arms,
  chunked state carry) + val + plug-ins ≈ 0.7–1.3 h; summarize ≈ 1–2 min → **≈ 2.5–3.7 h**
  core, **≈ 3.5–5 h with p2_mixed**. At US$0.50–0.90/h: **≈ US$1.3–3.3 core / US$1.8–4.5 with
  p2_mixed**. **Suggested hard cap: 4 h core (≈ US$3.6), 5.5 h with p2_mixed**; stop the
  instance at the cap and resume later (resumable, nothing lost but paid wall time).
- Local work only: build, unit tests, tiny loss-decrease/gradient-flow sanity, 2-step GPU smoke
  per extension arm (≤ 3 min each on the 4 GB RTX 3050), bundle
  `dist/plastic_8k_ext_episodes.tgz`. No full-budget training locally, no rental spend, no push.
