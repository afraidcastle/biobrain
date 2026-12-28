# E12 — Multi-fact binding/capacity repair for the selective memory-token interface at 2L/8k (card `t_6924547d`): pre-registered protocol

Parents (READ-ONLY, hash-pinned in the audit; never modified):
- E11 card `t_16d3eebf`, commit `97fe537` (module) / `53299bc` (full results):
  `MEMTOKEN_MULTIFACT_FAILED` at seed 20261226 (3 arms × 140M local, $0). E11 full:
  `e11-cond-mem` anchor 99.83 % (599/600), held-out query templates 1.0000 (320/320),
  writer gaps g=0/64/192/448/704 = 1.0000/0.9917/0.9667/0.8667/0.7250, natural-prose query
  1.0000 (200/200), language health clean (`lm_block` BPB 1.56448 vs `e10-plain` 1.56778 /
  `e10-param-plain` 1.56431), but **multi-fact and distractor collision failure**:
  axis2 K=1 1.0000 → K=2 0.4700 (collision 0.465, 87.7 % of errors are another fact's value)
  → K=4 0.2500 (collision 0.75, share 1.0) → K=8 0.2200 (collision 0.78, share 1.0);
  axis3_distract same-entity 0.4400 (collision 0.535) and same-object 0.4250 (collision 0.52).
  The single pooled writer superposes all facts into the same K=8 memory vectors.
- E10c card `t_1609c630`, commit `53232cf` / `04fd6cc`:
  `SELECTIVE_MEMTOKEN_LANGUAGE_CANDIDATE_REPLICATED` (seed 20261225) of E10b card `t_93285871`
  (commit `8304b96` / `4d55f31`): `SELECTIVE_MEMTOKEN_LANGUAGE_CANDIDATE` (seed 20261224).
- Read-only reference artifacts: E10 (`plastic_8k_2l_e10*.{py,md,json}`; E10 full results JSON
  + E10 fast eval / fact-eval rows), E8 full results, frozen early-fact plan/suites
  (`runs/plastic_8k_2l_e10/`), frozen 8k ruler v1 (`013f9f75d411f01f`, 696 tasks),
  `plastic_8k.py`, `plastic_8k_2l.py`, `plastic_8k_2l_e10.py`, `plastic_8k_2l_e10b.py`,
  `plastic_8k_2l_e10c.py`, `plastic_8k_2l_e11.py`, `memory_tokens.py`,
  `stats_conventions.py`, frozen E11 plan/suites (`runs/plastic_8k_2l_e11/`).

Status: every constant, template string, slot definition, suite construction (read-only frozen
E11 suites), threshold, comparison family, Holm family, gate and reading rule below is fixed
in `plastic_8k_2l_e12.py` + `configs/plastic_8k_2l_e12.json` **before any fast or full training
or evaluation of E12**. Fast work is local only (CPU tests + 300-step fast gate, slices ≤ 150 s,
no local full/mid run by this worker); no rental spend by the worker, no push, no subagents, no
docs/website edits outside README/readme_copy/PROJECT_INDEX sync; **no 6L/8k port work**.
Frozen assets and all parent checkpoints/plan/suites are untouched (parent + frozen hashes
verified in audit). E9 stays parked. The operator's pre-registered full run is planned as
**local chunked on the Windows RTX 3050 4 GB** (slices ≤ 150 s, cooling ~25 s, resumable,
$0) because the init-digest pins are Windows-torch specific (see §2); a validated bundle +
rental runner are shipped as well, but a Linux rental must not re-pin the digests (§7).

## 1. Role and scope

E10b/E10c established a replicated **controlled early-fact / carry** interface: dedicated learned
memory positions + attention-read K=8 memory-token bank + conditional on-demand routing (memory
only on the retrieval-query path) at zero measured language harm. E11 showed this interface
generalizes cleanly on single-fact axes but fails when multiple facts / same-key distractors
must be distinguished: one pooled writer superposes all facts into the same K=8 memory tokens
and query attention then picks another fact's value.

E12 is the **pre-registered multi-fact binding/capacity repair**: replace the single pooled
write with a **fact-slot-resolved writer** (fact j → dedicated memory slot j, E11 pooled write
unchanged for single-fact inputs) and compare it against (a) the same writer with shuffled
memory content, (b) the E11 pooled writer widened to K=16 memory tokens (raw capacity vs
binding/segmentation), and (c) a matched plain control under the E12 training mix. Training
adds a multi-fact / same-entity / same-object distractor curriculum drawn from the frozen train
stream. Evaluation re-uses the **frozen E11 suites read-only** (same anchor/axis1/axis2/axis3/
axis4) plus the mandatory language-health guard.

E12 is an isolated add-on over read-only E11/E10c/E10b/frozen parents: artifacts live under
`runs/plastic_8k_2l_e12/`; it does not alter E11/E10c/E10b/E10/E8/E8b code, plans, suites,
rulers or results. Single-seed PILOT: any positive is `..._CANDIDATE` and needs independent-seed
replication before any 16k/6L port decision; **no 6L port here**.

## 2. Seeds and init-digest pins (Windows-torch specific)

- `SEED = 20261227` (model init for all 4 arms; `p8.seed_all(SEED)` before construction, bank
  created after the model); `DATA_SEED = 20261224` (frozen windows/train.bin/val.bin unchanged);
  `PLAN_SEED = 20261228` (E12 train-plan build RNG); `SUITE_SEED = 20261229` (reserved; the
  evaluation suites are the frozen E11 suites and are not rebuilt).
  `assert SEED == 20261227 and DATA_SEED == 20261224 and PLAN_SEED == 20261228 and
  SUITE_SEED == 20261229`.
- Pinned init digests (sha256 over sorted state_dict tensors; verified by `sanity`/`audit`/
  tests):
  - `E12_INIT_DIGEST_20261227 = 5f32883dbbad114fa1158d0b6ab70cda3a70e9e23b9b55fcdf2c3f2446e56acd`
    (e12-slot-mem and e12-slot-mem-shuffled identical),
  - `E12_WIDE_INIT_DIGEST_20261227 = ac6eed0bf2cac18b74b6a7e0758fe8d492aea98beb8705c81b72e30c7257cacc`
    (e12-cond-mem-k16),
  - `M2_PLAIN_INIT_DIGEST_20261227 = 3fbb43b847864d60bd8d4f1a5698710b0550f8c638baedee9aed39f4ba2fa3de`
    (plain `m2.build_model('2l-p0', seed=20261227)` == e12-plain == backbone digest of every arm).
  - Interface-unchanged proofs: `build_model(PRIMARY, seed=20261226)` digest == pinned E11
    `E11_INIT_DIGEST_20261226 = 5a28d19814e4dd06175ca1dd05b19137b8989519141dc6478b4ce31bcc326563`;
    `plastic_8k_2l_e11.build_model(e11-cond-mem, seed=20261227)` digest == E12 primary digest;
    `e10c.MemPosTwoLLM`/`forward_with_memory` bitwise equality (K=8 path).
- **Platform warning (E10c/E11 finding):** these init-digest pins are Windows-torch specific.
  A Linux host reproduces every internal equality but at 1–4 float32 ULP (max abs diff ~1e-8),
  so `sanity` reports `init_*` problems and the runner refuses to train. Do not edit pins; run
  the full arms locally on the Windows RTX 3050 (chunked 150 s slices, 25 s cooling,
  resumable, $0), which reproduces the pins bitwise.

## 3. Interface, arms, objective

### 3.1 Interface (2L/8k skeleton unchanged; new write rule for multi-fact inputs)

`m2.TwoLLM` plain 2L/8k skeleton: d_model 384, 2 blocks, 6 heads, d_ff 1536, ctx 256, vocab
8192, learned absolute positions `pos_emb` [256,384], tied embeddings, from scratch.
- K=8 conditional arms (`e12-slot-mem`, `e12-slot-mem-shuffled`): `e10c.MemPosTwoLLM`
  (imported read-only; dedicated learned `mem_pos` [8,384], 3,072 params, N(0, 0.02²)) +
  frozen `memory_tokens.MemoryTokenBank(384, K=8, rank=64, max_pos=64)` (227,840 params).
  Params 7,017,728 = 6,786,816 + 230,912.
- K=16 wide control (`e12-cond-mem-k16`): `MemPosKTwoLLM(cfg, k_tokens=16)` (plain 2L/8k
  init stream identical; `mem_pos` [16,384], 6,144 params) +
  `MemoryTokenBank(384, n_tokens=16, rank=64, max_pos=64)` (430,592 params). Params 7,223,552
  = 6,786,816 + 436,736 (+205,824 vs K=8 arms, 1.0293×); read-only `e10-param-plain`
  (7,014,144, 0.99949× E12 K=8) remains the parameter-matched language comparator.
- Plain control (`e12-plain`): `m2.TwoLLM`, 6,786,816 params (no bank, no `mem_pos`).

**Writer rules**:
- *Single-fact inputs* (one segment, m=1: syn_poss, nat, varied, gap slots; anchor, axis1,
  axis3_gap, axis4, axis2 K=1): **E11 pooled write unchanged** —
  `mem = bank.write(tok_emb(w_ids).detach(), mask)` → K=8 memory tokens (bitwise E11 path).
- *Multi-fact / distractor inputs* (m≥2 fact sentences: train slot 2 multi k2/k4/k8 +
  distract_entity/distract_object; frozen E11 axis2 K=2/4/8 and axis3_distract): slot-resolved
  write — for each fact j in 0..m−1 call the same frozen bank on the detached fact-sentence
  embeddings and take the j-th output token `bank.write(emb(seg_j))[:, j, :]` as memory slot j;
  slots j ≥ m are exact zero vectors (absent facts); m ≤ K=8 asserted. No new parameters: the
  bank's per-output-token slices (`token_gain[j]`, `token_bias[j]`, up rows of token j) act as
  per-slot token parameters; all slot-0..7 slices are trained by the single-fact pooled write
  and by the slot-resolved multi writes. **Segment definition**: explicit fact boundaries from
  the task construction (train plan / frozen E11 suite meta pairs+values); a multi-fact writer
  input is split into its exact `T_FACT_POSS` fact sentences, each independently BPE-encoded
  with the frozen bpe_8k (`seg_ids`), verified equal to `notes_text`; single-fact inputs are
  ONE segment equal to the canonical E11 `w_ids`. Only train-split task structures are used
  for training segments; no held-out text enters training.
- *Wide K=16 control*: the whole writer input is pooled into 16 memory tokens
  (`bank.write(emb(w_ids).detach())`), NO fact segmentation (tests raw K capacity vs
  binding/segmentation); E11 pooled single-segment write for all its inputs.

**Reader** unchanged: memory slot j enters as `x_mem[j] = mem[j] + mem_pos[j]` at the dedicated
learned memory positions; query tokens use `tok_emb(q_t) + pos_emb[t]` at exact plain positions
t = 0..T−1; forward `x = [x_mem, x_q]` length K+T ≤ 264 (K=8) or ≤ 272 (K=16); query logits =
`logits[K:K+T]`; causal attention; no additive residual path, no readout head, no logits bias.
**Content addressing**: in every multi-fact training task the target fact index is random and
facts are listed in random order, so slot position is uncorrelated with the answer and the read
must be content-addressed (query attends over all K slots). Shuffled control writes from another
example (fact-batch roll by 1 in training; next task at eval).

### 3.2 Conditional routing

NTP path: plain forward (`model.forward_chunk`, no memory tokens) for **all 4 arms** — trained,
not wrapped (`CE_ntp` bitwise equal to `e10.e10_step_loss(kind='plain')` on the same weights/
windows; audited). Retrieval path: memory written per the arm's writer rule and prepended at the
dedicated memory positions. Standard frozen-ruler eval: **plain** mode (no memory tokens) for
all 4 arms; `@memoff` plug = same plain forward (asserted identical); `@forced_mem` stress plug
(primary only, descriptive) = forced pooled K=8 memory from `ids[max(0,a−768):a]` on every ruler
chunk a>0.

### 3.3 Arms (4 new; ≤ 4 allowed)

| arm | role | kind | writer | K | NTP path | retrieval path | standard ruler eval | ruler plugs |
|---|---|---|---|---|---|---|---|---|
| `e12-slot-mem` | **PRIMARY** slot-resolved multi-fact memory | cond | slot (m=1 pooled) | 8 | plain | memory (slots) | plain | `memoff`, `forced_mem` |
| `e12-slot-mem-shuffled` | CONTROL (memory-content): same slot writer/params/compute, memory from another example (roll by 1 training / next task eval) | cond | slot (m=1 pooled) | 8 | plain | memory from another example | plain | `memoff` |
| `e12-cond-mem-k16` | CONTROL (widened E11 pooled writer K=16, no segmentation): raw K capacity vs binding/segmentation | cond | pooled K=16 | 16 | plain | memory (pooled K=16) | plain | `memoff` |
| `e12-plain` | CONTROL (matched plain LM under the E12 mix): no bank, no mem_pos | plain | none | 0 | plain | plain query logits | plain | `memoff` |

Read-only references (descriptive, not retrained): E11 `e11-cond-mem` / `e11-cond-mem-shuffled`
/ `e11-plain` full results (the E11 pooled-memory failure: `MEMTOKEN_MULTIFACT_FAILED`); E10
`e10-plain` / `e10-param-plain` (language-health comparators, same frozen ruler, same plain
path; anchor comparators) and E8 `e8-p0-obj001` (recall_far point reference).

Retrieval-path eval modes: `e12-slot-mem` {`memory`, `memoff`, `shuffled_eval`, `stale_eval`};
`e12-slot-mem-shuffled` {`learned` (= next task's writer input), `memoff`}; `e12-cond-mem-k16`
{`memory`, `memoff`, `shuffled_eval`, `stale_eval`}; `e12-plain` {`truncated`, `note`}.
`stale_eval`: memory written from the task's in-context stale / distractor fact segment when one
exists (axis2 K≥2: a non-target fact sentence; axis3_distract: the other fact sentence) —
single segment → pooled write — otherwise the NEXT task's writer input (rows record `stale_kind`
∈ {`in_context_stale_fact`, `next_task`}). `truncated`: plain LM over the last 256 tokens of
`writer_input + b_ids + query` (E11/E10 rule). `note`: plain LM on
`"Earlier passage: " + notes_text + "\n" + query_text` (last 256 tokens; E11/E10 rule).

### 3.4 Objective

`loss = CE_ntp + 0.01 · mean_{5 slots} CE_fact(slot)`, where `CE_ntp` = mean next-token CE over
the 8 frozen NTP windows (2,048 targets, plain forward) and `CE_fact` = mean over the 5
pre-registered fact slots of the step of the 4-way candidate CE at the last query token
(`lam_fact = 0.01` on the slot mean; identical convention to E10/E10b/E10c/E11). Cond arms: the
writer + `mem_pos` receive CE_fact gradient only; the backbone receives plain `CE_ntp` +
`0.01·CE_fact` (memory path) gradient; the writer input is detached (`tok_emb(w).detach()`).
`e12-plain`: `CE_fact` uses plain query logits (no memory) → floor control. Frozen
`episodes.npz` NOT used. Identical optimizer (AdamW lr 5e-4, wd 0.1, betas (0.9, 0.95), grad
clip 1.0, cosine to 5e-5, bf16 autocast on CUDA), budget, seed for all arms.

## 4. E12 pre-registered training mix (frozen plan `runs/plastic_8k_2l_e12/e12_plan_train.npz`)

`PLAN_STEPS = 34,179`; **5 fact slots per step**, one task per slot, deterministic per
(step, slot) with `numpy.random.default_rng([PLAN_SEED, step, slot])`:

| slot | name | construction (frozen train.bin stream / TRAIN names & objects only) |
|---|---|---|
| 0 | `syn_poss` | single synthetic fact `T_FACT_POSS` (`{name}'s {obj} is kept in the {gold}.`), name ∈ TRAIN_NAMES (10), obj ∈ TRAIN_OBJECTS (9), query `T_QUERY_POSS`; writer input = A only; gold + 3 distractors drawn from the places absent from a candidate-free 256-token train filler window (`b_ids`). |
| 1 | `nat` | E10b natural early-fact sentence: real sentence (40–240 chars, ≤ 32 words, exactly one place-pool word as a standalone word, 4–60 tokens) from the frozen train stream (`e10.find_natural_sentence` rule with held-out-shingle rejection), query = frozen `NAT_QUERY`; writer input = the sentence only (≤ 64 tokens). |
| 2 | `multi` | 5-way cycle `kind = step % 5`: **`multi_k2` / `multi_k4` / `multi_k8`**: `k_f ∈ {2,4,8}` distinct `(name, obj)` pairs sampled without replacement from the 90 TRAIN_NAMES×TRAIN_OBJECTS pairs, `k_f` distinct place values sampled from the absent list of a candidate-free 256-token train filler window, `k_f` `T_FACT_POSS` sentences joined by a single space, random target index `t`; query `T_QUERY_POSS` for the target pair; candidates = gold + `min(3, k_f−1)` other-fact values + random absent places not among the fact values, permuted. **`distract_entity`**: 2 facts same TRAIN name, 2 different TRAIN objects; **`distract_object`**: 2 facts same TRAIN object, 2 different TRAIN names; two distinct absent place values, random target; candidates = gold + other fact's value + 2 random absent places, permuted. `seg_ids` = the `k_f` exact fact sentences independently BPE-encoded. |
| 3 | `varied` | single synthetic fact with one of the **4 training-only varied (fact, query) template pairs** `TRAIN_VARIED[i]`, `i = step % 4`; TRAIN names/objects; writer input = A only; candidates gold + 3 from the absent list of a 256-token window. |
| 4 | `gap` | single synthetic `T_FACT_POSS` (TRAIN names/objects); **writer input = A + the first g tokens of a 704-token candidate-free train filler window**, `g = (64, 192, 448)[step % 3]`; candidates = gold + 3 from the absent list of the whole 704-token window; query `T_QUERY_POSS`; writer length `|A| + g ≤ 768` (writer span `MEM_CTX = 768`). |

Every training stream (`A + filler + Q`; for slot 4: `A + 704-token window + Q`) is rejected
and redrawn if it contains any held-out 8k-dev 16-token shingle (same rule as E10/E11). The
candidate-free rule (no candidate place token in the filler/window) is enforced for all slots.
The `b_ids` 256-token filler is never model input; it exists for the E10 tail-256 convention
and the leakage audit. The multi/distract slot curriculum is built only from frozen TRAIN names/
objects/streams — no held-out suite text or TEST entity is trained on.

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

## 5. E12 evaluation suites = frozen E11 suites (READ-ONLY, never rebuilt)

All suites are the frozen E11 suites under `runs/plastic_8k_2l_e11/` (built from the frozen
val.bin stream only; TEST entities only; suite text 16-shingle disjoint from train.bin),
sha-pinned in E12:
- `anchor` (600) = frozen E10b/E10 test suite (400 synthetic `for` + 200 natural), read-only;
- `axis1` (320 = 8 held-out query templates × 40), sha `4c87eca5…`;
- `axis2` (800 = K ∈ {1,2,4,8} × 200), sha `ebb4a8c6…`;
- `axis3_gap` (600 = g ∈ {0,64,192,448,704} × 120), sha `77cdb391…`;
- `axis3_distract` (400 = distract_entity / distract_object × 200), sha `5ab5b614…`;
- `axis4` (200 natural prose query), sha `3dd86395…`.
Construction/details are exactly the E11 protocol §5 (read-only); no E12 suite is rebuilt.
**E12 segment contract**: axis2 K≥2 tasks (600) and axis3_distract tasks (400) — 1,000
multi-fact tasks — are split into their exact `T_FACT_POSS` fact sentences from `meta` pairs+
values, each independently BPE-encoded and verified to reconstruct `notes_text`; each segment
≤ 64 tokens (audited). K=1/axis1/axis3_gap/axis4/anchor are single-segment (`seg_ids =
[w_ids]`). The canonical E11 `w_ids` are never modified. E11 `e11_suite_*` files, E11 plan and
E10 anchor are hash-pinned and untouched by E12.

## 6. Endpoints, pre-registered statistics, thresholds and readings

All fact-suite statistics are **in-bundle paired** tests (same tasks, same seed): exact
two-sided McNemar on discordant pairs + paired task bootstrap 95% CI + paired book-cluster
bootstrap 95% CI (`n_boot = 4000`, seed 1234, `stats_conventions.paired_primary_test` with
`cluster_key="book"`), and paired continuous `nll_cand` (`p8.cont_pair_test`). Holm within each
pre-registered family. Chance = 25% (4-way candidates); **informative floor ≥ 30%** for every
gain; a gain is **cleared** iff diff > 0, both CIs exclude 0, Holm p < .05 and candidate acc
≥ 30%.

### 6.1 Anchor family (Holm m = 5)
`e12-slot-mem[memory]` vs: F-A `e12-slot-mem-shuffled[learned]`; F-B read-only
`e10-param-plain[truncated]`; F-C read-only `e10-plain[truncated]`; F-D read-only
`e10-plain[note]`; F-E own `memoff`. Fast: paired E10 fast per-task rows; full: read-only E10
full results per-book aggregates → cluster bootstrap CI + exact two-sided Fisher (E10
convention). **Anchor cleared** = F-A..F-D cleared **and** pooled anchor top-1 ≥ **90%**
(540/600).

### 6.2 Axis families (each: Holm m = 4; controls = vs `e12-slot-mem-shuffled[learned]`,
`e12-plain[truncated]`, own `memoff`, `e12-plain[note]`)

All controls must be cleared (diff > 0, both CIs exclude 0, Holm p < .05, acc ≥ 30%) AND the
primary's absolute top-1 must meet the pre-registered per-suite threshold (UNCHANGED from E11;
the task requirement ≥0.90/0.80/0.60/0.40 for K=1/2/4/8 is exactly this curve):

| suite / subset | n | primary top-1 threshold |
|---|---|---|
| `axis1` pooled (8 held-out templates) | 320 | **≥ 0.60** |
| `axis2` K=1 / K=2 / K=4 / K=8 | 200 each | **≥ 0.90 / 0.80 / 0.60 / 0.40** (capacity curve) |
| `axis3_gap` g=0 / 64 / 192 / 448 / 704 | 120 each | **≥ 0.90 / 0.80 / 0.80 / 0.80 / 0.60** |
| `axis3_distract` `distract_entity` / `distract_object` | 200 each | **≥ 0.70 / 0.70** |
| `axis4` natural prose query | 200 | **≥ 0.60** |

Collision bars (part of the axis pass criteria): `axis2` K=8 primary `collision_rate` **≤ 0.20**;
`axis3_distract` primary `collision_rate` **≤ 0.15** (applied to both kinds' blocks).
`collision_share_of_errors` and per-mode tables (memory / memoff / shuffled / stale / learned /
truncated / note) and `stale_eval` accuracies are reported per K/kind; descriptive only except
the pre-registered families. Attention selectivity (mean attention mass on the K memory token
positions at the last query token, per layer, and over query positions) and memory norms/pair
cosine are reported per suite/arm/mode as diagnostics.
**Wide K=16 control**: evaluated on the same suites with its own pre-registered 4-control family
(`vs_shuffled_next` = own `shuffled_eval`; `vs_plain_truncated`; `vs_own_memoff`;
`vs_plain_note`), the same thresholds and collision bars, plus its own language cleanliness
(L-D/L-E non-inferior + no-harm families clean); used only for the `MULTIFACT_K16_ONLY`
reading (did widening the pooled writer K=8→16 suffice where segmentation did not?).

### 6.3 Mandatory language-health guard (all 4 arms; standard plain path; Holm m = 6)
- `lm_block` BPB family: L-A `e12-slot-mem` vs read-only `e10-plain` (1.56778); L-B
  `e12-slot-mem` vs read-only `e10-param-plain` (1.56431); L-C `e12-slot-mem-shuffled` vs
  `e10-plain`; L-D `e12-cond-mem-k16` vs `e10-plain`; L-E `e12-cond-mem-k16` vs
  `e10-param-plain`; L-F `e12-plain` vs `e10-plain`. Non-inferior iff diff ≤ **+0.02 BPB**
  (fast: point diff AND paired 29-book block bootstrap CI upper ≤ +0.02 using E10 fast eval
  rows; full: E10 protocol point-only convention, diff ≤ +0.02). Harm iff diff > +0.02 (fast:
  CI lower > 0).
- No-harm families vs read-only `e10-plain` (Holm m = 4 per family, arms = 4): `cloze_open`,
  `cloze_mc`, `recall_near` top-1. Harm iff arm acc < plain acc and Holm p < .05 (fast: paired
  exact McNemar + cluster CI using E10 fast rows; full: exact two-sided Fisher on pooled counts).
- Retention guard (per arm; healthy required): no `lm_block` harm vs `e10-plain` AND no harm in
  any no-harm family.
- `@memoff` parity (primary): `@memoff` `lm_block` BPB ≤ `e10-plain` + 0.02 and identical to
  the standard evaluation (plain forward; asserted equal).
- Forced-memory stress diagnostic (`e12-slot-mem@forced_mem`, descriptive): paired
  forced-vs-standard `lm_block` BPB (29-book paired block bootstrap; `forced_harm` iff diff
  > +0.02 and CI lower > 0) and no-harm families (paired exact McNemar, Holm m = 3).
  `forced_memory_stress_harms_language` = lm_block harm OR any no-harm family harm. Reported
  honestly.
- **Any target memory gain that trades language health fails.**

### 6.4 Secondary `recall_far` (Holm m = 3; floor ≥ 5%)
R-A `e12-slot-mem` vs `e10-plain`; R-B vs `e10-param-plain`; R-C vs read-only E8
`e8-p0-obj001` (point only). Not a verdict input (E10b/E10c/E11 showed no far-recall gain; E12
does not claim broad language memory).

### 6.5 Pre-registered E12 readings (full budget; fast applies the same rule mechanically and is NON-EVIDENTIAL)

Cascade (precedence fixed): `language_harm` > `anchor` > `single_fact_regression` >
`binding_failed` > `k16_only` > `slot_mem_failed` > `controls_uncleared`; all failing axes are
recorded in `failed_axes`.

- `MULTIFACT_MEMTOKEN_GENERALIZES_CANDIDATE` — audit ok AND anchor cleared (F-A..F-D cleared,
  anchor top-1 ≥ 90%) AND single-fact retention ok (axis1, all axis3_gap buckets, axis4
  thresholds + controls) AND capacity ok (axis2 K=1/2/4/8 thresholds) AND binding ok
  (axis2 K=8 collision bar ≤ 0.20, both axis3_distract thresholds ≥ 0.70, distract collision
  bar ≤ 0.15) AND every axis control cleared AND language health fully clean (L-A..L-F
  non-inferior, no harm for any arm in `lm_block` or `cloze_open`/`cloze_mc`/`recall_near`,
  retention guard healthy for all arms, `@memoff` parity). Single-seed `PILOT_POSITIVE`:
  replication required before any 16k/6L decision; **still no 6L here**.
- `MULTIFACT_LANGUAGE_HARM` — language-health guard fails (any arm) regardless of memory gains.
- `MULTIFACT_ANCHOR_FAILED` — the frozen E10b anchor is not replicated under the E12 mix.
- `MULTIFACT_SINGLEFACT_REGRESSION` — multi-fact may hold, but axis1, a gap bucket or axis4
  fails its threshold/controls (multi-fact success must not buy single-fact regression).
- `MULTIFACT_BINDING_FAILED` — capacity curve passes (axis2 K thresholds), but the K=8
  collision bar or a distractor suite/collision bar fails (size solved, binding not).
- `MULTIFACT_K16_ONLY` — primary capacity fails, but the widened K=16 pooled control passes the
  multi-fact/distractor thresholds + collision bars + its own controls + language clean
  (raw K capacity, not segmentation, was the bottleneck).
- `MULTIFACT_SLOT_MEM_FAILED` — primary capacity fails and the K=16 control does not repair it
  (slot-resolved writer / capacity repair did not work).
- `MULTIFACT_CONTROLS_UNCLEARED` — no hard failure but at least one required control / anchor /
  collision bar is not established.
- suffix `_AUDIT_NOT_OK` if the audit did not pass.
- fast-only verdicts: `FAST_GATE_PASSED_RUN_FULL_ON_RENTAL` / `TASK_NOT_LEARNED_AT_FAST_OR_GATE_FAILED`
  (with the mechanical full-rule label recorded separately as non-evidential).
- **No rescue, no post-hoc arm/template/threshold changes**: an honest negative is recorded
  as-is; one pre-registered-fix follow-up may be considered only in a new card.

## 7. Budgets, isolation, chunking, heat

- **fast** (pre-registered local gate): 300 steps × 4,096 = 1,228,800 tokens/arm, warmup 30,
  log_every 25; 4 arms trained, val'd, ruler-eval'd (standard + plugs) and suite-eval'd locally
  on the RTX 3050 in slices ≤ 150 s with `--resume` and ≥ 25 s cooling
  (`local_plastic_8k_2l_e12_run.sh`). Label `FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE`.
- **full** (pre-registered stress test; **NOT run locally by the worker**): 34,179 steps ×
  4,096 = **139,997,184 tokens/arm** (first 34,179 steps of the frozen NTP window plan + the
  34,179-step frozen E12 plan), warmup 500, val every 2,000, resumable 250-step checkpoints.
  Full training refuses to start unless `runs/plastic_8k_2l_e12/full_snapshot/snapshot_manifest.json`
  exists (written by `snapshot-full`; module/protocol/config/plan/suite sha256 + parent/frozen
  checks + seed constants) and matches the current module sha.
- **Operator full run (this round): local chunked on the Windows RTX 3050 4 GB** —
  `bash local_plastic_8k_2l_e12_run.sh --budget full --device cuda` (150 s slices + 25 s
  cooling, resumable from 250-step checkpoints, $0; see the operator card). No rental is
  required or planned; `rental_e12_run.sh` + `dist/e12_rental_bundle.tgz` are provided and
  validated as an optional bundle for a rental GPU, but the Windows-specific init-digest pins
  mean a Linux host will fail `sanity` before training (do not re-pin; use the local chunked
  run). The worker never rents.
- **Fast gate (pre-registered; E8/E10/E10b/E10c/E11 gate convention, 4 criteria)**:
  (i) all 4 arms complete 300 steps with finite loss and tail train `ce_ntp` < step-1 `ce_ntp`;
  (ii) mechanism engaged: primary tail (last 25% of logged steps) `mem_norm` > 0.01,
  `mem_task_diff` > 0.01, mean over blocks of `attn_mass_mem_last_L*` > 0.02; shuffled and
  wide tail `mem_norm` > 0.01; (iii) objective language sanity: primary standard (plain-path)
  `lm_block` BPB ≤ E8 fast plain ref 2.27627 + 0.03 **and** ≤ E10 fast `e10-plain` 2.27801 +
  0.03 and all arms ≤ E10 fast plain + 0.03; (iv) audit `all_ok`; and λ_fact = 0.01 recorded
  in all arms' train JSONs. Early-fact learning is NOT expected at 300 steps; suites are
  descriptive at fast.

## 8. Audit (`plastic_8k_2l_e12.py audit`) and leakage (`leakage`)

- **Audit asserts**: constants + thresholds/families; frozen assets 7/7 (train.bin, val.bin,
  windows.json, episodes.npz, dev ruler tasks/meta sha `013f9f75d411f01f`, parent leakage);
  read-only parent hashes (E8/E8b/E10/E10b/E10c/E11 modules, protocols, configs, results,
  tests, frozen E10 plan/suites/plan_meta, E10 fast eval/fact-eval rows, E11 plan/suites/
  results/plan_meta); E10 anchor suite integrity (sha vs plan_meta, 600 tasks, 256-token
  fillers); E11 frozen suites sha pinned vs `plan_meta.json` + E11 plan/meta pinned; E12 plan
  pinned (sha in `plan_meta.json`, steps 34,179, seeds, slot2 kinds); suite structural checks
  (counts, kinds, K/gap/template distributions, distinct pairs/values, candidate distinctness,
  gold == cand_words[answer], writer length ≤ 768, collision indices valid and ≠ answer index,
  candidate-free b_ids); **E12 segment checks** (1,000 multi-fact suite tasks: exact fact
  sentence reconstruction == notes_text, independently re-encoded segments equal, each ≤ 64
  tokens; single-fact tasks one segment == w_ids); entity disjointness (TEST names/objects
  never in TRAIN sets); eval tasks never use the train-varied template strings; held-out query
  templates disjoint from training templates; leakage JSON clean; sanity JSON all ok; the full
  interface check set (constants; analytic == built params; init digests: slot arms equal,
  backbone == m2 plain at seed 20261227, E12 at 20261226 == E11 digest, E11 module at
  20261227 == E12 digest, pins; position-fix invariants for K=8 and K=16; slot-writer contract
  [m=1 == pooled bitwise; m≥2 fact j into slot j, absent slots exact zero, K=8 fills all 8
  slots; bank grad nonzero]; wide pooled K=16 writer shape; routing `CE_ntp` ==
  `e10.e10_step_loss(kind='plain')` `CE_ntp` at abs diff 0.0; NTP-only step ⇒ bank/`mem_pos`
  grads exactly 0 and backbone grads nonzero; fact-only step ⇒ bank + `mem_pos` + backbone
  grads nonzero and `tok_emb.weight` rows outside the query/candidate tokens exactly 0.0
  (detached writer input); shuffled arm == PRIMARY on the w-rotated batch and differs from
  PRIMARY on the original batch; wide step finite; eval-mode consistency [`memoff` == plain
  query logits, `shuffled_eval` == `learned` rows, `stale_eval` uses the in-context stale
  segment when present, collision flags, rows complete, slot writer engages on multi-fact
  suites]; reading-rule unit checks); informational sha snapshot of E12 own files.
- **Leakage audit** (`runs/plastic_8k_2l_e12/leakage_e12.json`): scans every E12 training
  stream (34,179 steps × 5 slots = 170,895 streams) against the held-out 8k-dev 16-shingle
  array → **0 hits**, 0 tail-256 candidate hits, 0 gap violations, 0 writer-span violations,
  0 candidates in filler, 0 multi-fact structure violations, 0 segment violations; scans every
  frozen E11 suite task (`w_ids + q_ids`, plus multi-fact segment encodings) against train.bin
  16-shingles → 0 tasks ≥ 50 % covered (suites were built train.bin-shingle-disjoint in E11);
  reports dev-ruler boilerplate overlap (eval-vs-eval); records entity and template
  disjointness tables and the suite structural checks.

## 9. Deliverables, commands, policy, no-harm boundaries

`plastic_8k_2l_e12.py` (`layout`, `sanity`, `build-plan`, `leakage`, `audit`, `snapshot-full`,
`smoke`, `train`, `val`, `eval`, `eval-fact`, `summarize`, `dump-config`),
`configs/plastic_8k_2l_e12.json`, `tests/test_plastic_8k_2l_e12.py`,
`local_plastic_8k_2l_e12_run.sh` (fast gate + local chunked full operator runner),
`rental_e12_run.sh`, `build_e12_rental_bundle.sh`, `dist/e12_rental_bundle.tgz` + `.sha256`
(if the fast gate passes), this protocol, results
`plastic_8k_2l_e12_results_fast.{json,md}` (and `..._full.{json,md}` only after the operator's
full run), artifacts under `runs/plastic_8k_2l_e12/` (plan, plan_meta, leakage, sanity, audit,
smoke, full_snapshot, fast/), README / readme_copy / PROJECT_INDEX sync, local commit of only
E12 files. No push, no rent by the worker, no local full run by the worker, no subagents, no
website/docs edits, **no 6L/8k port work**; E11/E10c/E10b/E10/E8/E8b parents, parent
checkpoints/results and frozen suites/checkpoints untouched; E9 stays parked.

## 10. Post-run notes (added AFTER runs; NOT part of the pre-registration)

### 10.1 Plan / leakage / audit / sanity build (no training yet)

- `build-plan`: frozen E12 plan (34,179 steps × 5 slots = 170,895 training task streams) built
  in ~9.5 min; `runs/plastic_8k_2l_e12/e12_plan_train.npz` sha
  `fe710200df27b84e3289a4455cf73718b9e1401e37354af82a40309923132eda`; `plan_meta.json` written
  (seeds 20261227 / 20261224 / 20261228 / 20261229, slots, slot2 kinds, template strings,
  frozen E11 suite shas verified pinned: axis1 `4c87eca5…`, axis2 `ebb4a8c6…`, axis3_gap
  `77cdb391…`, axis3_distract `5ab5b614…`, axis4 `3dd86395…`).
- `sanity`: **59/59 checks ok**, `all_ok=True`; init digests verified bitwise on this Windows
  box: `e12-slot-mem`/`e12-slot-mem-shuffled` `5f32883d…` (== pinned), `e12-cond-mem-k16`
  `ac6eed0b…`, plain backbone `3fbb43b8…`, E12 at seed 20261226 == E11 `5a28d198…`, read-only
  `plastic_8k_2l_e11.build_model(PRIMARY, seed=20261227)` == E12 primary digest.
- `leakage` (259.9 s): train streams **0/170,895** with a held-out shingle, 0 tail-candidate
  hits, 0 gap violations, 0 writer-span violations, 0 candidates-in-filler, 0 multi-fact
  structure violations, 0 segment violations; frozen E11 suites (2,920 tasks, incl. per-fact
  segment encodings): 0 train.bin matching shingles, 0 tasks touched, max match fraction 0.0,
  0 tasks ≥ 50 % covered; suite/segment structural problems `[]`; 1,000 multi-fact suite tasks
  → 3,600 segments, max segment length 11 tokens; suite-vs-dev overlap 666 streams and
  dev-ruler boilerplate overlap 16,797 shingles (eval-vs-eval, identical to E11).
- `audit`: `all_ok=True`, problems `[]` (constants, thresholds/families, parents incl. E11,
  frozen 7/7, E10 anchor intact, E11 suites+plan pinned, E12 plan pinned, segment/suite checks,
  leakage clean, sanity ok, full interface checks incl. slot-writer contract, K=16 forward,
  routing/gradient/eval-mode/reading-rule units).
- **31 CPU tests pass** (`tests/test_plastic_8k_2l_e12.py`, ~23 s). Build fixes found and
  corrected before any training (none touch the pre-registered constants/arms/suites/
  thresholds): (a) `e12_tasks_for_step` slot-2 `meta["values"]` now stores place ids (ints) so
  it matches the frozen E11 suite meta format and the leakage audit; (b) the plan-task test
  applies `MAX_SEG_TOKENS=64` only to per-fact segments of multi-fact tasks (single-segment
  pooled writes including the gap slot are bounded by `WRITER_SPAN=768`) and hashes segment
  lists as tuples; (c) cosmetic e11→e12 strings in snapshot/check messages.
- `full_snapshot/` written before any training: `snapshot_manifest.json` module sha
  `2dc46821…` (module unchanged since), protocol sha `fb34151a…` (pre-§10 text), config sha
  `cc406aec…`, plan sha `fe710200…`, parents_ok/frozen_ok `True`; code copies of module /
  protocol / config stored alongside.

### 10.2 Fast run (300 steps, 1,228,800 tokens/arm; local RTX 3050; FAST_SMOKE_ONLY)

- All 4 arms completed 300 steps at seed 20261227 with finite loss and `ce_ntp` **9.0529 →
  5.8210 / 5.8206 / 5.8207 / 5.8224** (slot-mem / shuffled / k16 / plain; train 29.86 / 30.21
  / 21.04 / 17.13 s; 41.1k / 40.7k / 58.4k / 71.7k tok/s; peak VRAM 391.4 / 391.4 / 392.8 /
  386.9 MiB). `ce_fact` per-slot tails 1.19–1.23 ≈ ln 4 (**no early-fact learning at 300
  steps**, expected; the full budget is the object of study).
- **Fast gate (pre-registered 4 criteria): PASSED → `FAST_GATE_PASSED_RUN_FULL_ON_RENTAL`.**
  (i) all 4 arms complete/finite/`ce_ntp` decreased True; (ii) mechanism engaged True — primary
  tail-25 % `mem_norm` 0.196, `mem_task_diff` 0.096, last-token attention mass on memory L0
  0.511 / L1 0.409 (mean 0.460); shuffled `mem_norm` 0.225, diff 0.114, attn 0.554 / 0.441;
  wide `mem_norm` 0.221, diff 0.026, attn 0.679 / 0.599; (iii) objective language sanity True —
  primary plain-path `lm_block` BPB 2.28054 ≤ E8 fast 2.27627 + 0.03 and ≤ E10 fast plain
  2.27801 + 0.03, all arms ≤ 2.27801 + 0.03; (iv) audit `all_ok` True; λ_fact = 0.01 in all
  arms.
- **Language health (frozen 8k ruler v1, standard plain path; FAST_SMOKE_ONLY)**:
  `lm_block` BPB slot-mem **2.28054** / shuffled 2.28025 / wide 2.27973 / plain 2.27959 vs
  read-only E10 fast `e10-plain` 2.27801 / `e10-param-plain` 2.27735 → L-A **+0.00253**
  (CI [0.001142, 0.003942]), L-B **+0.00319** (CI [0.002293, 0.004115]), L-C +0.00224 (CI
  [0.000856, 0.003638]), L-D +0.00172 (CI [0.000319, 0.003136]), L-E +0.00237 (CI [0.001531,
  0.003261]), L-F +0.00158 (CI [0.00021, 0.002982]) → all 6 NI at +0.02, harm False, harm arms
  `[]`; no `cloze_open`/`cloze_mc`/`recall_near` harm for any arm (cloze_open 0.0 = plain;
  cloze_mc 0.3391 / 0.3448 / 0.3448 / 0.3391 vs 0.3161; recall_near 0.0345 all = plain);
  retention guard healthy for all 4 arms; `@memoff` parity exact 0.0 (row identical to
  standard); `recall_far` 9/232 = 0.0388 all four arms vs E10 fast plain 0.0345 (not cleared;
  CI [0.0, 1.293], p_H 1.0; no harm; vs E8 point 0.0819); forced-memory stress (descriptive)
  `e12-slot-mem@forced_mem` `lm_block` 2.30717 vs standard 2.28054 → **+0.02663 BPB**, CI
  [0.025784, 0.027423] → forced_harm **True** (safe only when query-gated, as E10b/E10c/E11).
- Suites (descriptive at fast; 300 steps cannot learn the fact tasks): anchor 35.00 %
  (210/600, natural-split prior); axis1 25.62 % (8 templates 15.0–35.0 %); axis2 K=1 28.5 % /
  K=2 20.5 % / K=4 22.5 % / K=8 25.5 % (collision 0.23 / 0.775 / 0.745, K=4/K=8 ≈ candidate
  chance); axis3_gap g=0 23.33 % / 64 25.00 % / 192 27.50 % / 448 22.50 % / 704 23.33 %;
  axis3_distract entity 23.5 % (collision 0.22) / object 29.5 % (0.25); axis4 24.5 % — all at
  chance with no control cleared. Wide K=16 also at chance (anchor 33.83 %, axis1 27.5 %,
  axis2 K=1 29.0 % / K=2 19.0 % / K=4 24.0 % / K=8 26.5 %, collision 0.735; distract 25.0 % /
  28.5 %, collision 0.20 / 0.245; wide language clean). Mechanical non-evidential full-rule
  label: `MULTIFACT_ANCHOR_FAILED` (expected at 300 steps). Val BPB 2.25903 / 2.25877 /
  2.25820 / 2.25809 (with-memory val diagnostic 2.28602 / 2.29542 / 2.33512; unused memory
  hurts, expected at 300 steps).
- **Fast results are smoke only** (`FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE`): no semantic claim
  about the slot-resolved repair is made from 300 steps. Full-budget pre-registered readings
  of §6.5 apply unchanged to the operator's full run.
- Local validation of the operator workflow: `audit` + `sanity` + `snapshot-full` + 4-step
  smoke (0.071–0.112 s/step, peak VRAM 386.9–396.3 MiB, full-run estimate 0.68–1.06 h/arm on
  the laptop 3050 → ~4–5 h for 4 arms + evals). Operator full run is **local chunked on the
  Windows RTX 3050** (`bash local_plastic_8k_2l_e12_run.sh --budget full --device cuda`;
  150 s slices + 25 s cooling, resumable from 250-step checkpoints, $0), because the
  init-digest pins are Windows-torch specific; `rental_e12_run.sh` +
  `dist/e12_rental_bundle.tgz` are also provided/validated (bundle validation numbers in the
  operator card and commit message; the bundle ships this protocol including §10).
- No rental, no push, no subagents, no 6L/8k port; E11/E10c/E10b/frozen parents untouched;
  E9 parked.
