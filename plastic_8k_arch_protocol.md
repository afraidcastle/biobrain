# 8k plastic pilot extension — architecture-reform variants: pre-registered protocol (card `t_aba6bdfd`)

Status: **pre-registered before any arch arm was trained or evaluated.** At the time of
writing, the parent pilot's frozen assets are unchanged (frozen 8k development ruler tasks
sha256 `013f9f75d411f01fb5218759ef5675bc351937d7bbd8359751aa841fc98c408c`, 696 tasks; frozen
`windows.json` / `episodes.npz` / `leakage.json` untouched; parent module `plastic_8k.py` not
modified), and only unit tests / a tiny-model sanity check (d=64, 6 layers) and 2-step GPU
smoke tests have run. No arm has been trained for the budget or evaluated on the development
ruler; no arm-selection or tuning on the ruler has occurred. Nothing here is edited after
seeing arm results.

Parent: card `t_b68d52d0` (`plastic_8k_protocol.md`, `plastic_8k.py`, comparators p0/p0b/p1/p2).
This card is the split-out **architecture-reform** question: does the transformer backbone
itself need reforming so that the plastic pathway is a core channel rather than a residual
side-path? Local build/tests/smoke/bundle only — no rent/spend, no remote push, no subagents,
no docs/website edits, no full 280M-token local training.

## Question and hypotheses (pre-registered)

The parent pilot adds the plastic pathway as **side-paths** after blocks 1 and 4 while every
block keeps full causal attention (p1 bio, p2 generic), and compares against p0 (plain
13.87M) and p0b (param-matched plain d_ff 1704, 14.64M). This extension keeps every data /
dose / seed / ruler / statistics rule fixed and changes only the **backbone allocation** at
the same parameter envelope (14,658,832 = parent p1/p2 budget, ±0.02 %).

- **H1 — attention→plastic replacement (`V1 = p1_hybrid_replace`).** If the plastic pathway
  is a *core* channel, replacing the attention sublayer itself with the bio fast-weight block
  in the two blocks that carry the parent's side-paths (blocks 1 and 4, 0-based) should beat
  (a) the parameter-matched plain baseline **p0b**, (b) its own **generic** fast-weight
  replacement (`p2_hybrid_replace`), and — descriptively — the parent's side-path arm p1,
  on `recall_far` top-1 without harming other families, at iso-parameter budget.
- **H2 — attention minimised to a local window (`V2 = p1_attn_min`).** If the plastic state
  can carry long-range information, a backbone whose attention is **local-window-only**
  (W = 32 tokens in all 6 blocks) with a bio fast-weight layer after **every** block should
  still clear **p0b** and its generic counterpart (`p2_attn_min`) on `recall_far` top-1 with
  no harm, even though attention never sees beyond 32 tokens and even though `recall_near`
  (distance 120–220) is no longer attention-reachable so mid-range recall must also come from
  the plastic state.
- **H3 — generic fast-weight ablation (`V3 = p2_hybrid_replace`, `p2_attn_min`).** Identical
  layouts / dimensions / parameter counts as V1/V2 but with the parent p2 generic
  linear-attention fast-weight block instead of the excitatory glutamatergic block. If bio
  > generic on `recall_far`, the biological details matter in the reformed architecture; if
  bio ≈ generic > p0b, the gain is architectural (fast weights in the core channel), not
  biology. Both directions are publishable and an honest negative is accepted.

Only these 3 structural variants (4 new runs) are pre-registered. No further layout, width,
window or placement search is allowed on this card; a follow-up needs its own card.

## Model and arms (from scratch; 8k tokenizer; ctx 256; vocab 8192)

Skeleton for every arm is the exact 8k CortexLM architecture of the parent
(`train_cortex.CortexLM`: pre-LN, learned absolute positions, LayerNorm, GELU MLP, causal
SDPA, tied embeddings, GPT-style init 0.02 and residual-projection re-init 0.02/√(2L),
`d_model` 384, 6 layers, 6 heads, ctx 256, vocab 8192, `d_ff` solved per layout below). No
existing checkpoint is loaded; the model is constructed from random init after
`seed_all(20261224)`.

**Init-order rule (asserted in `tests/test_plastic_8k_arch.py`).** The skeleton is built
first exactly like `CortexLM(cfg)` with the arm's `d_ff` (identical RNG stream); the reform is
applied *after* skeleton init: (i) blocks removed from attention keep their skeleton
`ln2/fc1/fc2`; (ii) `WindowedBlock` copies the skeleton block state; (iii) the bio and
generic counterpart of the same layout therefore share **identical** non-plastic weights and
identical initial `w_q/w_k/w_v/w_o` values — only the fast-weight parameterization differs.
Plastic layers use the parent's `plastic_8k.FastWeightLayer` unchanged (`o_init_std =
0.02/√(2·6)`, silent at init, state exactly zero).

| arm | variant | layout | attention | plastic layers | d_ff | params | Δ vs 14,658,832 |
|---|---|---|---|---|---|---|---|
| p0 (parent) | — | plain 6 blocks | 6 full causal | 0 | 1536 | 13,870,848 | −5.37 % |
| p0b (parent) | — | plain 6 blocks | 6 full causal | 0 | 1704 | 14,644,992 | −0.094 % |
| p1 (parent) | — | 6 blocks + side-paths | 6 full causal | bio ×2 (after blocks 1,4) | 1536 | 14,658,832 | 0 |
| p2 (parent) | — | 6 blocks + side-paths | 6 full causal | generic ×2 (after blocks 1,4) | 1536 | 14,658,832 | 0 |
| **p1_hybrid_replace** | V1 | attention→plastic in blocks 1,4 | **4 full causal** | bio ×2 (in blocks 1,4, attention slot) | 1792 | 14,657,296 | −1,536 (−0.010 %) |
| **p1_attn_min** | V2 | window-32 attention everywhere | **6 × local window 32** | bio ×6 (after every block) | 1194 | 14,658,864 | +32 (+0.0002 %) |
| **p2_hybrid_replace** | V3 | same layout as V1 | 4 full causal | generic ×2 (in blocks 1,4) | 1792 | 14,657,296 | −1,536 |
| **p2_attn_min** | V3 | same layout as V2 | 6 × local window 32 | generic ×6 (after every block) | 1194 | 14,658,864 | +32 |

`d_ff` is solved analytically per layout so the total parameter count is closest to the
parent p1/p2 budget (`HYB_D_FF = 1792`, `AMIN_D_FF = 1194`; exact breakdowns in
`configs/plastic_8k_arch.json` and `plastic_8k_arch.py::analytic_param_breakdown`). All
comparisons are therefore **iso-parameter**, not iso-width: replacing attention frees
parameter budget that is re-allocated to the plastic block and/or MLP width. Param
breakdown (embedding incl. pos + ln_f = 3,244,800 in every arm):

| arm | attention | MLP | plastic | total |
|---|---|---|---|---|
| p0 | 3,543,552 | 7,082,496 | 0 | 13,870,848 |
| p0b | 3,543,552 | 7,856,640 | 0 | 14,644,992 |
| p1 / p2 | 3,543,552 | 7,082,496 | 787,984 | 14,658,832 |
| p1/p2_hybrid_replace | 2,362,368 (−33.3 %) | 8,262,144 | 787,984 | 14,657,296 |
| p1/p2_attn_min | 3,543,552 (window-32 mask) | 5,506,560 | 2,363,952 | 14,658,864 |

### V1 — `p1_hybrid_replace` (bio: attention sublayer → fast-weight block, blocks 1 & 4)

- Blocks **1 and 4 (0-based)** — the same placement as the parent p1 side-paths — lose the
  attention sublayer entirely (`ln1`, `qkv` 384→1152, `proj` 384→384 and its residual add;
  −1,181,184 params) and get a `HybridBlock` whose first sublayer is the **unchanged** parent
  `FastWeightLayer` (bio): `ln` + `w_q/w_k/w_v` (384→4·64) + `w_o` (256→384), 4 heads,
  `d_k = d_v = 64`, non-negative softplus values, k-WTA 32/64 sparse non-negative keys,
  NMDA coincidence gate η = σ(a·q·k + b) (a init 1, b init −1), dual timescales λ_f 0.9 /
  λ_s 0.99 with CaMKII tag λ_tag 0.995, divisive per-head write-mass normaliser, silent zero
  state, float32 plastic math, residual add inside `FastWeightLayer` (exactly as in p1).
  The block's MLP sublayer (`ln2/fc1/fc2` + residual, skeleton weights) follows unchanged.
  Block order is the CortexBlock order (first sublayer → MLP); the plastic layer occupies the
  attention slot.
- Blocks 0, 2, 3, 5: exact `CortexBlock` (full causal attention + MLP).
- **Attention budget:** 4/6 full-attention layers; attention params −33.3 % (−1,181,184);
  attention bilinear FLOPs/token 0.79M vs 1.18M (−33 %). Plastic params identical to parent
  p1 (787,984, 2 layers). MLP widened d_ff 1536 → 1792.
- Mechanism controls (eval-time, no retraining): `gateoff` (η ≡ 0 ⇒ the two hybrid blocks
  become MLP-only: a "core channel removed" ablation), `gate1` (η ≡ 1), `stateoff` (state
  reset at every 256-token chunk), `randomwrite` (v permuted within chunk, seed 777+chunk).

### V2 — `p1_attn_min` (bio: local-window-32 attention only + fast-weight after every block)

- All 6 blocks keep the exact CortexBlock parameter shapes (`ln1/qkv/proj/ln2/fc1/fc2`,
  identical init); the **only** change inside the block is the attention mask: causal **local
  window W = 32** (`0 ≤ i − j < 32`), i.e. a query attends to at most 32 tokens; no long-range
  attention anywhere. Learned absolute positions (ctx 256) and everything else unchanged.
- Bio `FastWeightLayer` side-path **after every block** (6 layers = 2,363,952 params, same
  post-block residual placement convention as the parent p1 side-paths, unchanged math).
  The streaming plastic state is the **only long-range channel**; it is carried across
  256-token chunks in training (episodes: BPTT across 4 chunks) and in evaluation.
- **Attention budget:** 6 layers, all window-32; attention params unchanged (3,543,552);
  attention bilinear FLOPs/token 0.28M vs 1.18M (−76 %); keys attended per query 30.06 vs
  128.5. d_ff 1194 (MLPs −22 %).
- **FLOPs honesty:** total analytic FLOPs/token at T = 256 is **32.12M for V2** vs 30.26M
  (p0b), 31.20M (p1), 30.80M (V1): the 6 plastic layers add projection + chunk-read FLOPs
  (~7.47M) that outweigh the attention-bilinear saving (~0.9M). V2 is therefore
  **iso-parameter and attention-light, not total-FLOP-light**; measured tokens/s and peak
  VRAM from the 2-step GPU smoke are reported alongside.
- Mechanism controls: `gateoff`, `gate1`, `stateoff`, `randomwrite`. `stateoff` reduces V2 to
  a purely local (≤32-token) language model — the strongest test of whether the plastic
  state carries long-range recall.
- **Note on `recall_near`:** the ruler's `recall_near` (distance 120–220) is attention-
  reachable for p0/p1 but *not* for V2 (window 32). For V2, `recall_near` therefore also
  requires the plastic state; the no-harm check is unchanged.

### V3 — generic fast-weight ablations (`p2_hybrid_replace`, `p2_attn_min`)

**Identical** layouts, block placement, `d_ff`, head count (4), `d_k = d_v = 64`, projections
`w_q/w_k/w_v/w_o`, LayerNorm, parameter counts and initial weights as V1 / V2 respectively;
only the fast-weight block changes to the parent p2 `generic` mode: dense L2-normalised
signed keys (`k_t = L2norm(W_k h_t)`), signed linear values `v_t = W_v h_t`, single learnable
per-head decay `λ_h = σ(lam_logit)` (init 0.95), learnable per-head write strength
`β_h = σ(step_logit)` (init 0.5), count normaliser `y_t = S_t q_t / (n_t + 1e-5)`, no gate,
no sparsity, no dual timescale, no tag, no excitatory constraint. Plugs: `stateoff`,
`randomwrite`.

## Training data, mixture and optimisation (identical to the parent pilot; nothing new)

- **Data**: `corpus_v2/v2_8k/train.bin` ONLY; parent frozen deterministic assets: 232
  train-book boundaries, `windows.json` (68,359 steps × [8 NTP 256-token windows + 2 episode
  anchors]), `episodes.npz` (136,718 masked-recall episodes: slot 0 long-range 300–1000,
  slot 1 short-range 8–186, gold span masked with train-only sentinel id 93, fallbacks 859),
  16-token shingle leakage audit vs the 29 dev books 0/546,872 NTP + 0/136,718 episodes, 0
  boundary violations. No new windows/episodes are generated by this card; the frozen asset
  shas are re-verified before training (`rental_plastic_arch_run.sh`).
- **Dose / optimisation / schedule / seed**: 68,359 steps × 4,096 tokens = 279,998,464 tokens
  (280.0M) per arm; AdamW lr 5e-4 (500-step warmup, cosine to 5e-5), betas (0.9, 0.95), wd
  0.1, clip 1.0, bf16 autocast, float32 plastic math; seed 20261224 for init and data; final-
  step checkpoint evaluated (no early stopping / no selection); trainer-val NLL on
  `v2_8k/val.bin` (fixed 960-window grid) every 2,000 steps. Loss `CE_ntp + 1.0·CE_episodes`
  via the parent's `train_step_loss` (same step data for every arm).
- **Checkpoints**: every 1,000 steps to `runs/plastic_8k_arch/<arm>/ckpt.pt` (resumable);
  parent arms keep their own `runs/plastic_8k/` layout.

## 8k development ruler and evaluation protocol (frozen; unchanged)

The frozen 8k development ruler v1 (`general_semantics_8k_dev_tasks.jsonl`, 696 tasks from
29 held-out v2_8k books: 174 `cloze_open`, 174 `cloze_mc`, **232 `recall_far` primary**,
87 `recall_near`, 29 `lm_block`; `build_gs_8k_dev.py --check` verifies the sha) is scored
with the parent's `StreamScorer` unchanged: end-aligned ≤256-token chunks, plastic state
carried across chunks; `recall_far`/`recall_near` scored span-exact top-1 teacher-forced
over streams ≤1024 tokens; `cloze_mc` picks the candidate with the lowest per-token NLL;
`lm_block` streams a 8,193-token mid-book block with carried state and reports BPB
(bytes/token 3.705). Frozen 16k suites v1/v2 are never opened (v2 task file never touched).
**No new family is needed or added**: the existing `recall_far` / `recall_near` / `lm_block`
families are mechanism-sensitive for both reforms (a window-32 backbone is scored on the
same streams; the plastic state carry is exercised identically).

## Statistics convention and pre-registered bar

Per `stats_conventions.py`: (1) paired **book-cluster bootstrap** 95 % CI (29 books,
4,000 resamples, seed 1234, pooled accuracy difference in pp), (2) task-level paired
bootstrap CI, (3) exact two-sided **McNemar** p on discordant counts, (4) Holm-Bonferroni
within each comparison family, (5) per-book counts, (6) MDE at the observed base rates.
Continuous endpoints (NLL/token, BPB) use paired mean differences with task and
book-cluster bootstrap CIs.

**Primary endpoint**: `recall_far` span-exact top-1.
**Primary comparison family (Holm m = 4)**: `p1_hybrid_replace − p0b`,
`p1_hybrid_replace − p2_hybrid_replace`, `p1_attn_min − p0b`, `p1_attn_min − p2_attn_min`.

A bio reform arm **X** (with generic counterpart G_X) **clears the pre-registered bar** iff:

1. **Gain vs param-matched plain**: X − p0b on `recall_far` top-1 has diff > 0 with
   book-cluster CI excluding 0 **and** task-level CI excluding 0 **and** Holm-adjusted
   (m = 4 above) exact McNemar p < .05;
2. **Gain vs generic fast-weight counterpart**: X − G_X the same way (same Holm family);
3. **No harm vs p0b**: on each of `cloze_open`, `cloze_mc`, `recall_near` top-1, X vs p0b
   must NOT have a book-cluster CI entirely below 0 with Holm-adjusted (m = 4 across the 4
   arch arms, per family) exact McNemar p < .05; on `lm_block`, the block-bootstrap CI lower
   bound of `BPB(X) − BPB(p0b)` must not be > 0;
4. **Mechanism**: on `recall_far`, X learned beats BOTH `X@stateoff` and `X@gateoff`
   (top-1 diff > 0 with book-cluster CI excluding 0, or NLL/token diff < 0 with cluster CI
   upper bound < 0).

**Supporting**: `recall_far` NLL/token gain vs p0b and vs G_X (cluster CI upper < 0).
**Secondary / descriptive (not gating)**: every arch arm vs p0, p1, p2 on `recall_far`
(Holm m = 3 per arm), all other families vs p0b and vs p0, all plug-in controls, generic
arms vs bio counterparts, FLOPs/token, smoke tokens/s and peak VRAM.

**Verdict**: `ARCH_POSITIVE_PENDING_REPLICATION` if at least one bio arm clears its bar
(report which); `HARM` if a bio arm fails no-harm and none clears; `NULL` otherwise.
Single seed 20261224 → any positive is labelled `ARCH_POSITIVE_PENDING_REPLICATION` and
requires replication at seed 20261225 with this frozen protocol/code before any claim or
scale-up (frozen 16k v1 remains the later confirmation ruler; suite v2 stays blind).
Falsification is the honest default: if neither reform clears the bar or a reform harms
another family, the extension is reported NULL/HARM and no scale-up is justified.

## Eval-time plug-in controls (same trained checkpoints, no retraining)

| arm | plugs |
|---|---|
| p1_hybrid_replace | `gateoff`, `gate1`, `stateoff`, `randomwrite` |
| p1_attn_min | `gateoff`, `gate1`, `stateoff`, `randomwrite` |
| p2_hybrid_replace | `stateoff`, `randomwrite` |
| p2_attn_min | `stateoff`, `randomwrite` |

`gateoff` = coincidence gate η ≡ 0 (no writes from a zero state ⇒ for V1 the two hybrid
blocks are MLP-only, for V2 a pure window-32 backbone); `gate1` = η ≡ 1; `stateoff` = state
reset at every 256-token chunk boundary (V1: no cross-chunk memory and no within-chunk
long-range attention in the hybrid blocks; V2: ≤32-token local model only); `randomwrite` =
learned gates, value vectors `v` permuted within each chunk (seed 777 + chunk index).

## Local verification (this card; no full-budget training)

- `tests/test_plastic_8k_arch.py` (CPU): analytic param budgets == built models and inside
  ±0.02 % of 14,658,832; exact CortexLM skeleton-init identity for every arm; bio/generic
  counterpart init identity; WindowedBlock param identity + mask semantics (token i cannot
  see positions < i−W+1); hybrid block structure, gateoff == MLP-only reference; arch
  forward == `plastic_8k.PlasticLM` when the reform is switched off; cfg/checkpoint
  round-trip; tiny training step (loss finite, gate gradients non-zero) for all 4 arms;
  tiny streaming eval on all 5 families; tiny sanity loss decrease; synthetic summarize
  wiring (POSITIVE / NULL / HARM); parent module untouched; config mirror.
- `plastic_8k_arch.py sanity` (tiny d=64, 6 layers): loss decreases for all 4 arch arms with
  non-zero gate/scale gradients.
- `plastic_8k_arch.py smoke` (2 steps per arch arm, RTX 3050 4 GB, ≤3 min per arm): finite
  losses, peak VRAM, steady step time, measured tokens/s and FLOPs/token table.
- Rental bundle `dist/plastic_8k_arch.tgz` (self-contained: parent module + assets + ruler +
  arch module + runbook + runner; the parent bundle `dist/plastic_8k.tgz` is left intact) and
  `PLASTIC_ARCH_RUNBOOK.md` with runtimes / cost / cap.
