# E11 — Generalization stress test of the replicated selective memory-token interface at 2L/8k (card `t_16d3eebf`): pre-registered protocol

Parents (READ-ONLY, hash-pinned in the audit; never modified):
- E10c card `t_1609c630`, commit `53232cf` (module) / `04fd6cc` (full results):
  `SELECTIVE_MEMTOKEN_LANGUAGE_CANDIDATE_REPLICATED` (seed 20261225) of E10b card `t_93285871`,
  commit `8304b96` (module) / `4d55f31` (full): `SELECTIVE_MEMTOKEN_LANGUAGE_CANDIDATE`
  (seed 20261224). E10c full: `e10b-cond-mem` early-fact test top-1 **0.9950** (597/600) vs
  shuffled 0.3283 / `e10-param-plain` 0.3583 / `e10-plain` 0.3533 / note 0.4750; standard
  plain-path `lm_block` BPB **1.56651** vs `e10-plain` 1.56778 (NI) / `e10-param-plain` 1.56431
  (NI); `cloze_mc` 0.6897, `recall_near` 0.1724, no harm; `@memoff` parity exact; forced-memory
  stress harms (interface safe only when query-gated); `recall_far` 17/232 vs 18/232 plain.
- Read-only reference artifacts: E10 (`plastic_8k_2l_e10*.{py,md,json}`; E10 full results JSON
  + E10 fast eval / fact-eval rows), E8 full results, frozen early-fact plan/suites
  (`runs/plastic_8k_2l_e10/`), frozen 8k ruler v1 (`013f9f75d411f01f`, 696 tasks),
  `plastic_8k.py`, `plastic_8k_2l.py`, `plastic_8k_2l_e10.py`, `plastic_8k_2l_e10b.py`,
  `plastic_8k_2l_e10c.py`, `memory_tokens.py`, `stats_conventions.py`.

Status: every constant, template string, slot definition, suite construction, threshold,
comparison family, Holm family, gate and reading rule below is fixed in
`plastic_8k_2l_e11.py` + `configs/plastic_8k_2l_e11.json` **before any fast or full training
or evaluation of E11**. Fast work is local only (CPU tests + 300-step fast gate, slices ≤ 150 s,
no local full/mid run); no rental spend by the worker, no push, no subagents, no docs/website
edits outside README/readme_copy/PROJECT_INDEX sync; **no 6L/8k port work**. Frozen assets and
all parent checkpoints/plan/suites are untouched (parent + frozen hashes verified in audit). E9
stays parked.

## 1. Role and scope

E10b/E10c established a replicated **controlled early-fact / carry** interface: dedicated
learned memory positions + attention-read K=8 memory-token bank + conditional on-demand
routing (memory only on the retrieval-query path) solves a 600-task early-fact test suite
(99.50%) at zero measured language harm, with 8k ruler `recall_far` unchanged (17–18/232) —
i.e. NOT broad language memory. E11 is the **pre-registered generalization stress test**: does
the same interface (same code, same parameters, same training objective convention) generalize
beyond the exact E10b/E10c early-fact format when trained on a richer pre-registered mix,
without losing the language-health guarantee?

E11 is an isolated add-on over read-only E10b/E10c/frozen parents: artifacts live under
`runs/plastic_8k_2l_e11/`; it does not alter E10b/E10c/E10/E8/E8b code, plans, suites, rulers
or results. Single-seed PILOT: any positive is `..._CANDIDATE` and needs independent-seed
replication before any 16k/6L port decision; **no 6L port here**.

## 2. Seed (only new constants)

- `SEED = 20261226` (model init for all 3 arms; `p8.seed_all(SEED)` before construction, bank
  created after the model); `DATA_SEED = 20261224` (frozen windows/train.bin/val.bin unchanged);
  `PLAN_SEED = 20261227` (E11 train-plan build RNG); `SUITE_SEED = 20261228` (E11 suite build
  RNG). `assert SEED == 20261226 and DATA_SEED == 20261224 and PLAN_SEED == 20261227 and
  SUITE_SEED == 20261228`.
- **Interface-unchanged proof (audit, bitwise):** `plastic_8k_2l_e11.py` imports
  `e10c.MemPosTwoLLM`, `e10c.write_memory`, `e10c.forward_with_memory`,
  `e10c.plain_query_logits`, `e10c.E10cRulerScorer` read-only, and the E11 init digest at seed
  **20261225** must equal the pinned E10c digest
  `8a46c643dd9496904d254f2e1945d852c02b679831fe5c792b0cac80c1401f06`; at `SEED = 20261226` the
  cond-arm digest is pinned to `5a28d19814e4dd06175ca1dd05b19137b8989519141dc6478b4ce31bcc326563`
  (both cond arms identical), the backbone-only digest of every arm equals the `m2` plain
  digest `f8f3252fea2f1a55a34560579db4d34f7ce554b1843727f7744aa45a6110f295` (=
  `m2.build_model('2l-p0', seed=20261226)` bitwise; the plain arm digest equals it).

## 3. Interface, arms, objective

### 3.1 Interface (IDENTICAL to E10b/E10c; all cond arms)

`MemPosTwoLLM(m2.TwoLLM)`: unmodified plain 2L/8k skeleton (d_model 384, 2 blocks, 6 heads,
d_ff 1536, ctx 256, vocab 8192, learned absolute positions `pos_emb` [256,384], tied
embeddings, from scratch) plus dedicated learned `mem_pos` [K=8, d=384] (3,072 params,
N(0, 0.02²)). Memory token input `x_mem[k] = mem_k + mem_pos[k]`; query token input
`x_q[t] = tok_emb(q_t) + pos_emb[t]` (t = 0..T−1, exact plain positions); forward
`x = [x_mem, x_q]`, length K+T ≤ 264; query logits = `logits[K:K+T]`; causal attention. No
additive residual path, no readout head, no logits bias. Writer: frozen
`memory_tokens.MemoryTokenBank(384, K=8, rank=64, max_pos=64)` (227,840 params) on detached
token embeddings of the task's **writer input** (`tok_emb(w_ids).detach()`; the writer pools
with the frozen learned attention pool + masked softmax over the padded writer input — the
`pool_pos` positional term applies only when the writer input length ≤ 64, so for longer
writer inputs (gaps) the pool is content-only by the frozen bank's design).
Params: cond arms 7,017,728 (6,786,816 + 230,912); `e11-plain` 6,786,816 (no bank, no
mem_pos; `m2.TwoLLM`). `e10-param-plain` (7,014,144; 0.99949× E11 cond) remains the read-only
parameter-matched reference.

### 3.2 Conditional routing

NTP path: plain forward (`model.forward_chunk`, no memory tokens) for **all 3 arms** — trained,
not wrapped. Retrieval path: memory written from the task's writer input and prepended at the
dedicated memory positions. Standard frozen-ruler eval: **plain** mode (no memory tokens) for
all 3 arms; `@memoff` plug = same plain forward; `@forced_mem` stress plug (primary only,
descriptive) = forced memory from `ids[max(0, a−768):a]` on every ruler chunk a>0.

### 3.3 Arms (3 new; ≤ 4 allowed)

| arm | role | kind | NTP path | retrieval path | standard ruler eval | ruler plugs |
|---|---|---|---|---|---|---|
| `e11-cond-mem` | **PRIMARY** selective conditional on-demand memory | cond | plain | memory (dedicated positions) | plain | `memoff`, `forced_mem` |
| `e11-cond-mem-shuffled` | CONTROL (memory-content, conditional): memory written from the NEXT fact slot of the batch during training (roll by 1 over the 5 slots) and from the next task at eval | cond | plain | memory from another example | plain | `memoff` |
| `e11-plain` | CONTROL (matched plain LM under the E11 mix): no bank, no mem_pos | plain | plain | plain query logits | plain | `memoff` |

The E11 training mix differs from E10's, so the E10 plain refs are NOT bitwise-identical
controls for the fact suites; `e11-plain` is the matched plain control under the new mix.
E10 `e10-plain` / `e10-param-plain` remain the read-only **language-health** comparators
(same frozen ruler, same plain path) and the **anchor** suite comparators.

Retrieval-path eval modes: `e11-cond-mem` {`memory`, `memoff`, `shuffled_eval`, `stale_eval`};
`e11-cond-mem-shuffled` {`learned` (= next task's writer input), `memoff`}; `e11-plain`
{`truncated`, `note`}. `stale_eval`: memory written from the task's in-context stale /
distractor fact segment when one exists (axis2 K≥2: a non-target fact sentence, preferring one
sharing the name or object with the target; axis3_distract: the other fact sentence); otherwise
the NEXT task's writer input (rows record `stale_kind` ∈ {`in_context_stale_fact`,
`next_task`}). `truncated`: plain LM over the last 256 tokens of `writer_input + b_ids +
query` (`b_ids` = the task's 256-token candidate-free filler; for the anchor this is exactly
E10's truncated A+B+Q rule). `note`: plain LM on
`"Earlier passage: " + notes_text + "\n" + query_text` (last 256 tokens; E10's note rule).

### 3.4 Objective

`loss = CE_ntp + 0.01 · CE_fact`, where `CE_ntp` = mean next-token CE over the 8 frozen NTP
windows (2,048 targets, plain forward), and `CE_fact` = **mean over the 5 pre-registered fact
slots of the step** of the 4-way candidate CE at the last query token (`lam_fact = 0.01` on
the slot mean; convention identical to E10/E10b/E10c, which averaged over their 2 slots).
Cond arms: the writer + `mem_pos` receive CE_fact gradient only; the backbone receives the
plain `CE_ntp` + `0.01·CE_fact` (memory path) gradient; the writer input is detached
(`tok_emb(w).detach()`). `e11-plain`: `CE_fact` uses plain query logits (no memory) → floor
control. Frozen `episodes.npz` NOT used. Identical optimizer (AdamW lr 5e-4, wd 0.1, betas
(0.9, 0.95), grad clip 1.0, cosine to 5e-5, bf16 autocast on CUDA), budget, seed for all arms.

## 4. E11 pre-registered training mix (frozen plan `runs/plastic_8k_2l_e11/e11_plan_train.npz`)

`PLAN_STEPS = 34,179`; **5 fact slots per step**, one task per slot, deterministic per
(step, slot) with `numpy.random.default_rng([PLAN_SEED, step, slot])`:

| slot | name | construction (frozen train.bin stream / TRAIN names & objects only) |
|---|---|---|
| 0 | `syn_poss` | single synthetic fact `T_FACT_POSS` (`{name}'s {obj} is kept in the {gold}.`), name ∈ TRAIN_NAMES (10), obj ∈ TRAIN_OBJECTS (9), query `T_QUERY_POSS`; writer input = A only; gold + 3 distractors drawn from the places absent from a candidate-free 256-token train filler window (`b_ids`). |
| 1 | `nat` | E10b natural early-fact sentence: real sentence (40–240 chars, ≤ 32 words, exactly one place-pool word as a standalone word, 4–60 tokens) from the frozen train stream (`e10.find_natural_sentence` rule with held-out-shingle rejection), query = frozen `NAT_QUERY`; writer input = the sentence only (≤ 64 tokens). |
| 2 | `multi` | `k_f ∈ {2, 4}`: `k_f = 2` if step even else 4. `k_f` distinct `(name, obj)` pairs sampled without replacement from TRAIN_NAMES×TRAIN_OBJECTS (90 pairs); `k_f` distinct place values sampled from the places absent from a candidate-free 256-token train filler window; facts = the `k_f` `T_FACT_POSS` sentences joined by a single space, random target index `t`; query = `T_QUERY_POSS` for the target pair. 4 candidates = gold + `min(3, k_f−1)` other-fact values (without replacement) + random absent places not among the fact values; candidates permuted. |
| 3 | `varied` | single synthetic fact with one of the **4 training-only varied (fact, query) template pairs** `TRAIN_VARIED[i]`, `i = step % 4` (see §4.1); TRAIN names/objects; writer input = A only; candidates gold + 3 from the absent list of a 256-token window. |
| 4 | `gap` | single synthetic `T_FACT_POSS` (TRAIN names/objects); **writer input = A + the first g tokens of a 704-token candidate-free train filler window**, `g = (64, 192, 448)[step % 3]`; candidates = gold + 3 from the absent list of the whole 704-token window; query `T_QUERY_POSS`. Writer input length = `|A| + g ≤ 768` (writer span `MEM_CTX = 768`). |

Every training stream (`A + filler + Q`; for slot 4: `A + 704-token window + Q`) is rejected
and redrawn if it contains any held-out 8k-dev 16-token shingle (same rule as E10). The
candidate-free rule (no candidate place token in the filler/window) is enforced for all slots.
The `b_ids` 256-token filler is never model input; it exists for the E10 tail-256 convention
and the leakage audit.

### 4.1 Templates (exact strings; pre-registered; training and held-out sets disjoint)

Training templates: `T_FACT_POSS = "{name}'s {obj} is kept in the {gold}."`,
`T_QUERY_POSS = "{name}'s {obj} is kept in the"`, frozen `NAT_QUERY`, plus the 4 training-only
varied pairs `TRAIN_VARIED`:
1. `"{name} hid the {obj} inside the {gold}."` / `"Where did {name} hide the {obj}? It was in the"`
2. `"{name} put the {obj} in the {gold} long ago."` / `"The {obj} that {name} put away was left in the"`
3. `"There is a {obj} of {name} in the {gold}."` / `"Which place has the {obj} of {name}? The"`
4. `"The {obj} belonging to {name} lies in the {gold}."` / `"The {obj} belonging to {name} lies in the"`

Held-out query templates (axis 1 only; NEVER in training; 8 novel paraphrases/word orders of
the trained possessive fact):
`H0 "Where was {name}'s {obj} kept? In the"`, `H1 "The {obj} of {name} was kept in the"`,
`H2 "{name}'s {obj} was stored inside the"`, `H3 "In which place was {name}'s {obj} kept? The"`,
`H4 "You will find {name}'s {obj} in the"`, `H5 "{name} kept the {obj} in the"`,
`H6 "The place where {name}'s {obj} was kept is the"`,
`H7 "Looking for {name}'s {obj}, you should go to the"`.

Justification of the mix: axis 1 in the card requires training on the existing E10b early-fact
templates and evaluating novel held-out query templates; "varied templates" in the training
mix is implemented with these 4 **training-only** template pairs, which never appear in any
E11 evaluation suite; no held-out template string is ever trained on.

## 5. E11 evaluation suites (frozen, built from the frozen held-out val stream only)

All suites are built with `numpy.random.default_rng([SUITE_SEED, suite_code, ...])` from
`corpus_v2/v2_8k/val.bin` (eval-only; disjoint books from train.bin): disjoint shuffled grids
of candidate-free 256-token windows (E10 rule) and, for gaps, candidate-free 704-token windows
(`off // 8192` cluster ids). **Suite-text cleanliness:** the frozen corpus_v2 whole-book split
contains a few duplicate Project Gutenberg editions across val and train books, so an
unfiltered `val.bin` window can share 16-grams with `train.bin` (observed for 4/2,920 raw task
sequences, all inside duplicate-edition gap filler, max 50.7% of one task's shingles). Every
E11 suite task sequence (`w_ids + q_ids`, including the 704-token gap filler and the axis4
prose query) is therefore required by construction to be **16-shingle disjoint from
`train.bin`**: gap filler windows and axis4 prose sentences are redrawn until clean (the
leakage audit asserts 0 matching shingles / 0 tasks touched; the read-only frozen E10b anchor
is the only exception and is verified 0). `b_ids` = the drawn 256-token candidate-free filler
(for gap tasks = tokens `448..704` of the 704-token window). Query/context tokens are encoded
with the frozen `bpe_8k`. All four synthetic suites use **TEST_NAMES (6) / TEST_OBJECTS (5)**
pairs only — never in E11 training (90 train pairs vs 30 test pairs; entity sets disjoint).
The anchor is the frozen E10b/E10 test suite (600 tasks) loaded read-only.

| suite | tasks | construction |
|---|---|---|
| `anchor` | 600 | frozen E10b/E10 test suite (400 synthetic `for` template with TEST names/objects + 200 natural); `b_ids` from its frozen val filler offsets; in-distribution anchor. |
| `axis1` | 320 | 8 held-out query templates `H0..H7` × 40 tasks: fact = `T_FACT_POSS` (TEST name/obj), query = held-out `H_h`, candidates gold + 3 absent places. Template/disjointness audited (exact strings). |
| `axis2` | 800 | `K ∈ {1,2,4,8}` × 200: `K` distinct `(TEST name, TEST obj)` pairs sampled without replacement from the 30 test pairs (names/objects may repeat across facts; pairs distinct), `K` distinct place values from the absent list of a 256-token window, `K` `T_FACT_POSS` sentences joined by a single space, random target index `t`, query = `T_QUERY_POSS` for the target pair. Candidates = gold + `min(3, K−1)` other-fact values + random absent places not among the fact values, permuted; `collision_idxs` = candidate indices of the other-fact values. `stale_w_ids` = the fact sentence of the first non-target pair sharing name or object with the target (else the first non-target fact). |
| `axis3_gap` | 600 | gap `g ∈ {0, 64, 192, 448, 704}` × 120: fact = `T_FACT_POSS` (TEST name/obj); writer input = A + first `g` tokens of a 704-token candidate-free window (g=0 → A only); candidates gold + 3 from the absent list of the whole 704-token window; query `T_QUERY_POSS`; writer length ≤ 768 asserted. Trained gaps: 0 (single-fact slots), 64/192/448 (slot 4); **704 is held-out extrapolation** inside the 768-token writer span. |
| `axis3_distract` | 400 | kind `distract_entity` (2 facts, same TEST name, 2 different TEST objects) and `distract_object` (2 facts, same TEST obj, 2 different TEST names) × 200: two distinct place values from the absent list, two `T_FACT_POSS` sentences, random target index; candidates = gold + the other fact's value + 2 random absent places, permuted; `collision_idxs` = the other-fact value index; `stale_w_ids` = the other fact sentence. |
| `axis4` | 200 | natural prose query: a real sentence (40–240 chars, 8–32 words, starting uppercase/quote, ending sentence punctuation, 6–60 tokens, no digits) decoded from `val.bin` that contains **exactly one** standalone **case-sensitive** name word (TRAIN_NAMES ∪ TEST_NAMES), contains **no** place-pool word; fact = `T_FACT_POSS` with that name and a TEST_OBJECTS object, gold + 3 absent candidates; query = `"<prose sentence> The place mentioned in the earlier passage was"` (frozen E10b natural query cue appended as the retrieval suffix). If no qualifying prose sentence exists in the frozen val stream this axis would be documented as infeasible and the frozen E10b natural split used as the anchor (feasible: 200 tasks built; audited). |

E11 is a **new taskbed**: no E10b/E10c task, plan or suite is modified; the frozen E10b test
suite is evaluated read-only as the anchor.

## 6. Endpoints, pre-registered statistics, thresholds and readings

All fact-suite statistics are **in-bundle paired** tests (same tasks, same seed): exact
two-sided McNemar on discordant pairs (b = a-right-only, c = b-right-only) + paired task
bootstrap 95% CI + paired book-cluster bootstrap 95% CI (29-book convention where clusters
exist; `n_boot = 4000`, seed 1234, `stats_conventions.paired_primary_test` with
`cluster_key="book"`), and paired continuous `nll_cand` (`p8.cont_pair_test`). Holm within each
pre-registered family. Chance = 25% (4-way candidates); **informative floor ≥ 30%** for every
gain; a gain is **cleared** iff diff > 0, both CIs exclude 0, Holm p < .05 and candidate acc
≥ 30%.

### 6.1 Anchor family (Holm m = 5)
`e11-cond-mem[memory]` vs: F-A `e11-cond-mem-shuffled[learned]`; F-B read-only
`e10-param-plain[truncated]`; F-C read-only `e10-plain[truncated]`; F-D read-only
`e10-plain[note]`; F-E own `memoff`. Fast: E10 fast per-task rows exist → paired tests; full:
read-only E10 full results expose per-book aggregates only → per-book cluster bootstrap CI on
the pooled diff + exact two-sided Fisher (E10 convention). **Anchor cleared** = F-A..F-D
cleared **and** pooled anchor top-1 ≥ **90%** (540/600).

### 6.2 Axis families (each: Holm m = 4; controls = vs `e11-cond-mem-shuffled[learned]`,
`e11-plain[truncated]`, own `memoff`, `e11-plain[note]`)

All controls must be cleared (diff > 0, both CIs exclude 0, Holm p < .05, acc ≥ 30%) AND the
primary's absolute top-1 must meet the pre-registered per-suite threshold:

| suite / subset | n | primary top-1 threshold |
|---|---|---|
| `axis1` pooled (8 held-out templates) | 320 | **≥ 0.60** |
| `axis2` K=1 / K=2 / K=4 / K=8 | 200 each | **≥ 0.90 / 0.80 / 0.60 / 0.40** (capacity curve) |
| `axis3_gap` g=0 / 64 / 192 / 448 / 704 | 120 each | **≥ 0.90 / 0.80 / 0.80 / 0.80 / 0.60** |
| `axis3_distract` `distract_entity` / `distract_object` | 200 each | **≥ 0.70 / 0.70** |
| `axis4` natural prose query | 200 | **≥ 0.60** |

Collision bars (part of the axis pass criteria): `axis2` K=8 primary `collision_rate` (fraction
of tasks whose predicted candidate is a value bound to a non-target fact in the same context)
**≤ 0.20**; `axis3_distract` primary `collision_rate` **≤ 0.15**. `collision_share_of_errors`
reported for all suites/K. `axis3_gap` notes: g=0/64/192/448 are trained gaps; g=704 is held-out
extrapolation. Attention selectivity (mean attention mass on the K memory token positions at
the last query token, per layer, and over query positions) and memory norms/pair cosine are
reported per suite/arm/mode as diagnostics. Per-template `axis1` accuracies, per-mode tables
(memory / memoff / shuffled / stale / learned / truncated / note) and `stale_eval` accuracies
are reported; descriptive only except the pre-registered families above.

### 6.3 Mandatory language-health guard (all 3 arms; standard plain path; Holm m = 4)
- `lm_block` BPB family: L-A `e11-cond-mem` vs read-only `e10-plain`; L-B `e11-cond-mem` vs
  read-only `e10-param-plain`; L-C `e11-cond-mem-shuffled` vs `e10-plain`; L-D `e11-plain` vs
  `e10-plain`. Non-inferior iff diff ≤ **+0.02 BPB** (fast: point diff AND paired 29-book block
  bootstrap CI upper ≤ +0.02 using E10 fast eval rows; full: E10 protocol point-only
  convention, diff ≤ +0.02). Harm iff diff > +0.02 (fast: CI lower > 0).
- No-harm families vs read-only `e10-plain` (Holm m = 3 per family, arms = 3): `cloze_open`,
  `cloze_mc`, `recall_near` top-1. Harm iff arm acc < plain acc and Holm p < .05 (fast: paired
  exact McNemar + cluster CI using E10 fast rows; full: exact two-sided Fisher on pooled counts).
- Retention guard (per arm; healthy required): no `lm_block` harm vs `e10-plain` AND no harm in
  any no-harm family.
- `@memoff` parity (primary): `@memoff` `lm_block` BPB ≤ `e10-plain` + 0.02 and identical to
  the standard evaluation (plain forward; asserted equal).
- Forced-memory stress diagnostic (`e11-cond-mem@forced_mem`, descriptive): paired
  forced-vs-standard `lm_block` BPB (29-book paired block bootstrap; `forced_harm` iff diff
  > +0.02 and CI lower > 0) and no-harm families (paired exact McNemar, Holm m = 3).
  `forced_memory_stress_harms_language` = lm_block harm OR any no-harm family harm. Reported
  honestly.
- **Any target memory gain that trades language health fails.**

### 6.4 Secondary `recall_far` (Holm m = 3; floor ≥ 5%)
R-A `e11-cond-mem` vs `e10-plain`; R-B vs `e10-param-plain`; R-C vs read-only E8
`e8-p0-obj001` (point only). Not a verdict input (the E10b/E10c results showed only 8k ruler
near-recall and no far-recall gain; E11 does not claim broad language memory).

### 6.5 Pre-registered E11 readings (full budget; fast applies the same rule mechanically and is NON-EVIDENTIAL)

Cascade (precedence fixed): `language_harm` > `anchor` > `template_only` > `multifact` >
`gap` > `distractor` > `natquery`; all failing axes are recorded in `failed_axes`.

- `SELECTIVE_MEMTOKEN_GENERALIZES_CANDIDATE` — audit ok AND anchor cleared (F-A..F-D cleared,
  anchor top-1 ≥ 90%) AND every axis threshold met AND every axis control cleared (incl. both
  collision bars) AND language health fully clean (L-A and L-B non-inferior, no harm for any
  arm in `lm_block` or in `cloze_open`/`cloze_mc`/`recall_near`, retention guard healthy for all
  arms, `@memoff` parity). Single-seed `PILOT_POSITIVE`: replication required before any
  16k/6L decision; **still no 6L here**.
- `MEMTOKEN_LANGUAGE_HARM` — language-health guard fails (any arm) regardless of memory gains.
- `MEMTOKEN_ANCHOR_FAILED` — the frozen E10b anchor is not replicated under the E11 mix.
- `MEMTOKEN_TEMPLATE_ONLY` — anchor cleared, but the held-out-template axis fails its threshold
  (in-distribution templates hold, novel query phrasing does not).
- `MEMTOKEN_MULTIFACT_FAILED` — anchor + held-out templates pass, but the multi-fact capacity
  curve fails (record which K; includes the K=8 collision bar).
- `MEMTOKEN_GAP_FAILED` — earlier axes pass, but a writer-gap bucket fails.
- `MEMTOKEN_DISTRACTOR_FAILED` — earlier axes pass, but the same-entity/same-object distractor
  suites fail (includes the distractor collision bar).
- `MEMTOKEN_NATQUERY_FAILED` — earlier axes pass, but the natural-prose-query axis fails.
- `MEMTOKEN_GENERALIZATION_UNCLEARED` — no hard failure but at least one required control /
  anchor / collision bar is not established.
- suffix `_AUDIT_NOT_OK` if the audit did not pass.
- fast-only verdicts: `FAST_GATE_PASSED_RUN_FULL_ON_RENTAL` / `TASK_NOT_LEARNED_AT_FAST_OR_GATE_FAILED`
  (with the mechanical full-rule label recorded separately as non-evidential).
- **No rescue, no post-hoc arm/template/threshold changes**: an honest negative is recorded
  as-is; one pre-registered-fix follow-up may be considered only in a new card.

## 7. Budgets, isolation, chunking, heat

- **fast** (pre-registered local gate): 300 steps × 4,096 = 1,228,800 tokens/arm, warmup 30,
  log_every 25; 3 arms trained, val'd, ruler-eval'd (standard + plugs) and suite-eval'd locally
  on the RTX 3050 in slices ≤ 150 s with `--resume` and ≥ 25 s cooling
  (`local_plastic_8k_2l_e11_run.sh`). Label `FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE`.
- **full** (pre-registered stress test; **NOT run locally** by the worker): 34,179 steps ×
  4,096 = **139,997,184 tokens/arm** (first 34,179 steps of the frozen NTP window plan + the
  34,179-step frozen E11 plan), warmup 500, val every 2,000, resumable 250-step checkpoints.
  Full training refuses to start unless `runs/plastic_8k_2l_e11/full_snapshot/snapshot_manifest.json`
  exists (written by `snapshot-full`; module/protocol/config/plan/suite sha256 + parent/frozen
  checks + seed constants) and matches the current module sha. Full runs ONLY on the operator's
  rented GPU (8 GB VRAM ample; 3 arms) via `rental_e11_run.sh` + `dist/e11_rental_bundle.tgz`;
  the worker never rents.
- **Fast gate (pre-registered; E8/E10/E10b/E10c gate convention, 4 criteria)**:
  (i) all 3 arms complete 300 steps with finite loss and tail train `ce_ntp` < step-1 `ce_ntp`;
  (ii) mechanism engaged: primary tail (last 25% of logged steps) `mem_norm` > 0.01,
  `mem_task_diff` > 0.01, mean over blocks of `attn_mass_mem_last_L*` > 0.02; shuffled tail
  `mem_norm` > 0.01; (iii) objective language sanity: primary standard (plain-path) `lm_block`
  BPB ≤ E8 fast plain ref 2.27627 + 0.03 **and** ≤ E10 fast `e10-plain` 2.27801 + 0.03;
  (iv) audit `all_ok`; and λ_fact = 0.01 recorded in all arms' train JSONs. Early-fact learning
  is NOT expected at 300 steps; suites are descriptive at fast.

## 8. Audit (`plastic_8k_2l_e11.py audit`) and leakage (`leakage`)

- **Audit asserts**: constants + thresholds/families; frozen assets 7/7 (train.bin, val.bin,
  windows.json, episodes.npz, dev ruler tasks/meta sha `013f9f75d411f01f`, parent leakage);
  read-only parent hashes (E8/E8b/E10/E10b/E10c modules, protocols, configs, results, tests,
  frozen E10 plan/suites/plan_meta, E10 fast eval/fact-eval rows); E10 anchor suite integrity
  (sha vs plan_meta, 600 tasks, 256-token fillers); E11 plan + five suites sha pinned vs
  `plan_meta.json`; suite structural checks (counts, kinds, K/gap/template distributions,
  distinct pairs/values, candidate distinctness, gold == cand_words[answer], writer length ≤ 768,
  collision indices valid and ≠ answer index, candidate-free b_ids); entity disjointness
  (TEST names/objects never in TRAIN sets); eval tasks never use the train-varied template
  strings; held-out query templates disjoint from training templates; leakage JSON clean;
  sanity JSON all ok; the full interface check set (constants, analytic == built params, init
  digests: cond arms equal, backbone == m2 plain at seed, E11 at 20261225 == E10c digest,
  pins; position-fix invariants [blocks[0] query slice == tok_emb + pos_emb(0..T−1) at 0.0,
  memory slice == mem + mem_pos at 0.0, no query token dropped, T=256 forward length 264,
  pos_emb rows 0..K−1 do not touch the memory slice, mem_pos does not touch the query slice or
  the plain path]; routing `CE_ntp` == `e10.e10_step_loss(kind='plain')` `CE_ntp` at **abs diff
  0.0**; NTP-only step ⇒ bank/`mem_pos` grads exactly 0 and backbone grads nonzero; fact-only
  step ⇒ bank + `mem_pos` + backbone grads nonzero and `tok_emb.weight` rows outside the query/
  candidate tokens exactly 0.0 (detached writer input); shuffled arm == PRIMARY on the
  w-rotated batch and differs from PRIMARY on the original batch; eval-mode consistency
  [`memoff` == plain query logits, `shuffled_eval` == `learned` rows, `stale_eval` uses the
  in-context stale segment when present, collision flags, rows complete]; reading-rule unit
  checks); informational sha snapshot of E11 own files.
- **Leakage audit** (`runs/plastic_8k_2l_e11/leakage_e11.json`): scans every E11 training
  stream (34,179 steps × 5 slots) against the held-out 8k-dev 16-shingle array → **0 hits**,
  0 tail-256 candidate hits, 0 gap violations, 0 writer-span violations, 0 candidates in
  filler, 0 multi-fact structure violations; scans every E11 suite task (`w_ids + q_ids`)
  against train.bin 16-shingles → **0 matching shingles / 0 tasks touched / 0 tasks ≥ 50%
  covered** (suite text is built train.bin-shingle-disjoint, see §5); reports dev-ruler
  boilerplate overlap (eval-vs-eval); records entity and template disjointness tables and the
  suite structural checks.

## 9. Deliverables, commands, rental policy, no-harm boundaries

`plastic_8k_2l_e11.py` (`layout`, `sanity`, `build-plan`, `leakage`, `audit`, `snapshot-full`,
`smoke`, `train`, `val`, `eval`, `eval-fact`, `summarize`, `dump-config`),
`configs/plastic_8k_2l_e11.json`, `tests/test_plastic_8k_2l_e11.py`,
`local_plastic_8k_2l_e11_run.sh`, `rental_e11_run.sh`, `build_e11_rental_bundle.sh`,
`dist/e11_rental_bundle.tgz` + `.sha256` (if the fast gate passes), this protocol, results
`plastic_8k_2l_e11_results_fast.{json,md}` (and `..._full.{json,md}` only after the operator's
rental run), artifacts under `runs/plastic_8k_2l_e11/` (plan, suites, plan_meta, leakage,
sanity, audit, smoke, fast/), README / readme_copy / PROJECT_INDEX sync, local commit of only
E11 files. No push, no rent by the worker, no local full run, no subagents, no website/docs
edits, **no 6L/8k port work**; E10c/E10b/E10/E8/E8b parents, parent checkpoints/results and
frozen suites/checkpoints untouched; E9 stays parked.

## 10. Post-run notes (added AFTER runs; NOT part of the pre-registration)

### 10.1 Plan / suites / audit build (no training yet)

- `build-plan` built the frozen E11 plan (34,179 steps × 5 slots = 170,895 training task
  streams) in ~10 min and the five suites in ~10 s; `e11_plan_train.npz` sha
  `37eaa2e0db55d3b80b6cd4fbc5472c20d258e14c74701504537b2fd0a03426b3`; suite shas (after the
  train.bin-clean rebuild of axis3_gap): axis1 `4c87eca5…`, axis2 `ebb4a8c6…`, axis3_gap
  `77cdb391…`, axis3_distract `5ab5b614…`, axis4 `3dd86395…`. Suite sizes 320 / 800 / 600 /
  400 / 200 (+ frozen E10b anchor 600). Suites are 16-shingle disjoint from train.bin
  (`_train_bin_shingles` filter); see §5 for the frozen-corpus duplicate-edition finding.
- `sanity`: **44/44 checks ok** (interface checks + suite structural checks); `audit`: `all_ok`
  (frozen 7/7, parents incl. E10c files, E10 anchor suites intact, plan+suite shas pinned,
  leakage clean, suite checks, sanity ok, interface checks). `leakage`: train streams
  **0/170,895** held-out-shingle hits, 0 tail, 0 gap, 0 writer-span, 0 candidate-in-filler,
  0 multi-structure; suites 2,920 tasks **0 matching train.bin shingles / 0 tasks touched**;
  dev-ruler boilerplate overlap 16,797 shingles (eval-vs-eval, expected for real prose).
- **28 CPU tests pass** (`tests/test_plastic_8k_2l_e11.py`).

### 10.2 Fast run (300 steps, 1,228,800 tokens/arm; local RTX 3050; FAST_SMOKE_ONLY)

- All 3 arms completed 300 steps at seed 20261226 with finite loss and `ce_ntp` 9.078 →
  5.820 (cond-mem 21.71 s, cond-shuffled 21.29 s, plain 16.83 s; steady ~0.06–0.07 s/step;
  peak VRAM 386.9–390.4 MiB; 8 GB GPU ample). `ce_fact` per slot stayed near ln 4 ≈ 1.39
  (**no early-fact learning at 300 steps**, expected; the full budget is the object of study).
- **Fast gate (pre-registered 4 criteria): (i) complete/finite/ce_ntp↓ True; (ii) mechanism
  engaged True (primary tail-25 % `mem_norm` 0.275, `mem_task_diff` 0.033, attn mass on
  memory last-token L0 0.537 / L1 0.404 (mean 0.470); shuffled tail `mem_norm` 0.273);
  (iii) objective language sanity True (primary plain-path `lm_block` BPB 2.28030 ≤ E8 fast
  2.27627+0.03 and ≤ E10 fast plain 2.27801+0.03); (iv) audit ok True; λ_fact = 0.01 in all
  arms → `FAST_GATE_PASSED_RUN_FULL_ON_RENTAL`.**
- Frozen ruler (standard plain path for all 3 arms): `lm_block` BPB cond-mem **2.28030** /
  cond-shuffled 2.28032 / plain 2.28071 vs read-only E10 fast `e10-plain` 2.27801 /
  `e10-param-plain` 2.27735 → L-A +0.00229 (CI [0.000905, 0.003759]), L-B +0.00295 (CI
  [0.001880, 0.004057]), L-C +0.00231, L-D +0.00271 → all NI at +0.02, harm False; no
  `cloze_open`/`cloze_mc`/`recall_near` harm (cloze_mc 0.3333 vs 0.3161, recall_near 0.0345
  = plain, cloze_open 0.0 = plain); `recall_far` 7/232 in all three arms;
  `@memoff` parity: cond-mem standard == memoff exactly (diff 0.0), ≤ plain + 0.02; retention
  guard healthy for all 3 arms; forced-memory stress (descriptive) `lm_block` 2.31076 vs
  standard 2.28030 (**+0.03047 BPB**, CI [0.028693, 0.032147]) → `forced_memory_stress_harms_language`
  **True** at fast (same qualitative finding as E10b/E10c: the interface is safe only when
  query-gated). Val BPB 2.25827 / 2.25829 / 2.25883.
- Suites (descriptive at fast; 300 steps cannot learn the fact tasks): anchor 35.17 %
  (211/600, natural-split prior); axis1 22.81 % (per-template 10–30 %); axis2 K=1 21.5 % /
  K=2 22.0 % / K=4 22.5 % / K=8 22.5 %; axis3_gap g=0 27.5 % / 64 24.2 % / 192 20.0 % /
  448 19.2 % / 704 25.0 %; axis3_distract entity 25.0 % / object 23.0 %; axis4 26.0 % — all at
  chance (25 %) with no control cleared; collision rate at K=4/K=8 = 0.775 ≈ 3/4 candidate
  chance (all 3 non-gold candidates are other-fact values), confirming the collision metric.
  Mechanical non-evidential full-rule label: `MEMTOKEN_ANCHOR_FAILED` (expected at 300 steps).
- Rental bundle `dist/e11_rental_bundle.tgz` (sha256
  `b6d734b159b00a3b9c732158d459f2fd1567da6237e589f3042ca34e4db9e7c8`, 8,232,235 bytes; final
  build after the config re-dump + audit refresh; the shipped protocol copy is the one from
  immediately before this bundle-sha sentence was added, and the audit inside the tgz records
  `own_files_sha256` for the files as packed) built from this tree and validated in an
  unpacked copy with the frozen assets staged from `dist/plastic_8k_2l.tgz`
  (`--strip-components=1`): sanity all_ok 44/44, audit all_ok, 28 tests OK, `snapshot-full`
  written, smoke 0.065–0.082 s/step, peak VRAM 386–393 MiB, est. full 0.61–0.78 h/arm on the
  laptop 3050 → 8 GB GPU ample. Operator runs `bash rental_e11_run.sh --device cuda` on a
  rented GPU (full budget 3 arms × 139,997,184 tokens; worker never rents). Full results
  `plastic_8k_2l_e11_results_full.{json,md}` are produced only by that operator run; the
  pre-registered reading cascade of §6.5 applies unchanged.

