# Meta-learning pilot protocol — episodic first-order MAML readout head (pre-registered)

Card: `t_ee4b5ba4`. Status: pre-registered before any frozen-suite v1 evaluation of this
mechanism. Frozen suite v1 (`general_semantics_tasks.jsonl`) sha256
`d427378d7d3525d5145d4fb91984acab7837e7a4a6f578b94b44c7b19ce0195c` is immutable and is
verified before and after every run. Suite v2 (`general_semantics_v2_tasks.jsonl`, sha
`f90ccbea…`, commit 686205c) is a blind pre-registered replication ruler: it is not used
for training, tuning, or development; it is not evaluated unless the v1 bar below is
cleared (and its targets are never inspected).

## Question

Can a formal episodic outer loop over train-only episodes learn a small readout
("fast head") initialization such that a few inner-loop gradient steps on an episode's
support evidence adapt the readout and improve cloze prediction on the query? This tests
the diagnosed bottleneck #1 (readout / memory-to-logits interface) with an actual
learning-to-learn loop, which the project has not tested before.

## Arm A (implemented): episodic first-order MAML readout head

### Data (train-only)

- Source: `corpus_v2/v2_16k/train.bin` ONLY (45,721,156 BPE-16k tokens from the 232
  `corpus_v2` train books). The six frozen v1 books (pg24, pg82, pg121, pg144, pg62,
  pg165) and the twelve v2 books (pg77, pg222, pg269, pg166, pg95, pg326, pg130, pg168,
  pg365, pg1122, pg383, pg790) never enter episodes, caches, heads, or stores.
- Train-book boundaries are recomputed once from `corpus_v2/meta.json` book char lengths
  and `bpe_16k.json` tokenisation of the train stream; an approximate boundary list is
  cached under `runs/metal_16k/meta_learning/` (gitignored). Episodes are sampled at least
  2,000 tokens away from any recomputed book boundary so book assignment is unambiguous.
- Meta-episodes: natural cloze items mined from train.bin by the same target rules as the
  frozen suite (lowercase ASCII content word >= 5 chars, not a stop-word, answer 1 BPE
  token for the meta objective, prompt 20-180 tokens, prompt+answer <= 253 tokens, gold
  word absent from the prompt token set), arbitrary answer spans and no shared answer
  pool. Target: ~1,400 train-book episodes + ~140 internal-validation episodes.
- Leave-one-book-out structure: 20 train books are held out as an internal validation
  split (book-disjoint from meta-training episodes) and used only for train-only
  diagnostics / hyperparameter selection; v1's six books are entirely unseen.
- Leakage checks: (a) v1/v2 book ids must be absent from `corpus_v2` train/val/stream ids;
  (b) 16-token shingle 64-bit hash overlap of all episode token sequences (prompt+answer)
  against v1 and v2 book token streams must be ~0 (report count). Documented in results.

### Episode construction

For an episode with prompt token ids `p_1..p_T` and one-token gold answer `y`:

- **Support** = last `K = 32` causal next-token positions of the prompt:
  hidden states `h_t` (post-final-LN, d=512, frozen 16k GELU cortex
  `runs/abl_16k_fullkv_gelu_full/best.pt` with its default `sleep_lora.pt` loaded, exactly
  the published baseline state) paired with targets `p_{t+1}`.
- **Query** = the last prompt hidden state `h_T` and base logits at position `T`; loss is
  CE against the answer token `y`. (Multi-token answers are handled at evaluation by
  teacher forcing with `h` and base logits at positions `T, T+1, …`.)

### Learned readout head (262,656 trainable params < 1M)

With frozen tied embedding matrix `E` (`model.tok_emb.weight`, 16384 x 512):

```
head_logits(h) = ((h @ (I + dA)) + b) @ E^T  =  base_logits(h) + (h @ dA + b) @ E^T
```

`dA` is 512x512, `b` is 512 (262,656 params). Meta initialization before outer-loop
training is `dA = 0`, `b = 0`, i.e. exactly the frozen base LM predictor. No cortex weight
is modified; there is no optimizer state on the cortex; the head is query-time only.

### Inner loop

At each episode: `dA_e, b_e = (dA_meta, b_meta)`; for `k = 3` steps of SGD with learning
rate `lr_inner`, update `(dA_e, b_e)` by the gradient of the mean CE of
`head_logits(h_t)` against support targets `p_{t+1}` over the episode's `K` support
positions. `lr_inner` is selected on the train-only internal-validation books from the
pre-registered grid `{0.02, 0.05, 0.2, 1.0}` by the rule: pick the largest learning rate
whose mean 3-step support-NLL reduction on internal-val episodes lies in `[0.05, 0.50]`
nats; if none, the closest. No v1 data participates in this choice.

### Outer loop (first-order MAML)

Outer batch = 16 train episodes. After inner adaptation on each episode's support,
compute each episode's query CE on its gold answer token using the adapted `(dA_e, b_e)`.
The first-order meta-gradient is `g_meta = mean_e grad_{(dA_e,b_e)} L_query^e` (inner
steps are not differentiated through). Meta parameters are updated with Adam
(`lr_outer = 3e-4`, weight decay 0) for 3 epochs over the train episodes, checkpointed
and resumable; runtime capped at ~150 s per GPU run. Hyperparameter choices (lr_inner,
outer lr, epochs) are fixed from train-only internal validation / diagnostics before
evaluating v1.

### Baselines and controls (all evaluated identically on frozen v1)

1. **base LM** — frozen cortex + default sleep LoRA (ΔA=0, b=0); reproduce published v1
   numbers from the same cached forwards.
2. **meta (primary)** — meta head + inner loop on each task's own prompt support.
3. **static** — same head architecture and optimizer/epochs trained directly on
   train-episode query CE (no inner loop, no support); evaluated at its final parameters.
4. **random_init_adapt** — same head with random initialization (dA ~ N(0, 0.02^2), b=0),
   inner loop on own support, no meta-training.
5. **blank_support** — meta head with zero inner steps (meta initialization alone).
6. **shuffled_support** — meta head, inner loop on the same prompt hidden states with the
   support target tokens permuted within the episode (same token multiset / frequency
   prior, destroyed hidden->target correspondence; deterministic per-task permutation).
7. **wrong_support** — meta head, inner loop on another task's support from a different
   v1 book (deterministic cross-book mapping; content-mismatched support).

Cortex weights are unchanged by every condition, so the retained val.bin ΔNLL is exactly
0 and the retention guard (≤ +0.02) is satisfied by construction; checkpoint and frozen
task shas are verified before/after.

### Frozen-suite v1 evaluation

Families evaluated with the head: `cloze_open` (144), `cloze_mc` (144), `paraphrase`
(144). `lm_block` BPB is unchanged by construction (head is query-last only, cortex weights
frozen; published base 1.3507 / top-1 32.95% reported for reference and not re-attributed).
Metrics per family and condition: top-1 accuracy (open span-exact + first-token, MC
accuracy), NLL per token, Wilson CI, 2,000-resample book-cluster bootstrap CI on accuracy
difference and NLL/token delta vs base, exact McNemar vs base, approximate MDE, per-stratum
splits for cloze_open (answer length 1 vs 2-3; gold first-token train-frequency quartile).
For every mechanism-vs-control comparison: paired book-cluster bootstrap CI for
accuracy difference and NLL/token delta (meta − control) and exact McNemar.

### Pre-registered success bar

The pilot **clears the bar** only if all hold on frozen v1 (primary = `cloze_open`):
(a) meta span-exact top-1 difference vs base has book-bootstrap CI lower bound > 0;
(b) meta NLL/token delta vs base has CI upper bound < 0;
(c) content-specific: meta NLL/token difference vs each of shuffled_support,
    wrong_support, and blank_support has CI upper bound < 0;
(d) retention val.bin ΔNLL <= +0.02 (0.0 here).
`cloze_mc` and `paraphrase` are reported as secondary; any material MC regression is
reported. If the bar is not met the result is an honest negative: no v2 evaluation, no
tuning on v1. A generic NLL/prefix calibration shift that controls also match is not a
semantic gain.

## Arm B (learned consolidation rule)

Not implemented in this pilot card: Arm A is implemented and evaluated first; the
consolidation-rule Reptile/MAML-LoRA arm is recorded as untested follow-up rather than
reported without results.

## Reproduce

```
python3.13 meta_learning_pilot.py boundaries      # train-book token boundaries (CPU, cached)
python3.13 meta_learning_pilot.py prepare         # mine episodes, leakage check, hidden/logit caches (GPU)
python3.13 meta_learning_pilot.py probe-lr        # train-only lr_inner diagnostics (GPU)
python3.13 meta_learning_pilot.py train --mode meta   [--max-seconds 150] [--resume]
python3.13 meta_learning_pilot.py train --mode static [--max-seconds 150] [--resume]
python3.13 meta_learning_pilot.py cache-eval      # frozen v1 forwards cache + base rows (GPU)
python3.13 meta_learning_pilot.py eval --condition <c> [--families ...] [--tag ...]
python3.13 meta_learning_pilot.py summarize       # stats + verdict + results JSON/MD
python3.13 -m unittest tests.test_meta_learning_pilot -v
```

Artifacts: `runs/metal_16k/meta_learning/` (gitignored checkpoints/caches),
`meta_learning_pilot_results.json`, `meta_learning_pilot_results.md`.
