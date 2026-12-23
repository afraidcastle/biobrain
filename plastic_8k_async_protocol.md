# 8k plastic pilot addendum — asynchronous / delayed plasticity variant + chunkwise & VRAM validation (card `t_cd6b1204`)

Status: **pre-registered before any arm was trained, evaluated, or rented.** At the time of
writing only unit tests, a tiny-model sanity check (d=64, 2 layers), a 2-step GPU smoke per
arm (RTX 3050 4 GB), the chunkwise-vs-sequential benchmark and the VRAM/CUDA-async audit have
run locally. No arm has been trained for the 280M-token budget or evaluated on the frozen 8k
development ruler; nothing here is edited after seeing arm results. This addendum extends the
parent protocol `plastic_8k_protocol.md` (card `t_b68d52d0`, immutable) and only adds the
async arm, its exact sync control, and the engineering validation of the chunkwise-parallel
implementation; parent arms `p0/p0b/p1/p2`, data, dose, seed, statistics and the frozen 8k
development ruler (sha256 `013f9f75d411f01fb5218759ef5675bc351937d7bbd8359751aa841fc98c408c`,
696 tasks) are unchanged and must not be edited.

## Question

The parent p1 plastic pathway writes a fast-weight outer product and a slowly-consolidated
(CaMKII-tagged) outer product at **every token**, and the read at token t immediately sees the
write made at token t (sync). Biology is not that: synaptic tags are slowly consolidated, and
an asynchronous / delayed write rule is one of the plausible ways a plastic pathway could be
made more stable and less interference-prone. This addendum asks: **does a chunk-commit
(asynchronous / delayed) plasticity rule beat or at least match the exact sync control on
`recall_far`, without hurting cloze or lm_block?** Honest negative accepted.

## Arms (same 8k backbone, data, dose, seed, ruler as the parent)

Both arms use the parent p1 architecture, parameter count (14,658,832; +787,984 added over the
13.9M backbone), init stream (identical to parent `p1` at seed 20261224, asserted in tests),
projections, gates, tag and loss. The only change is the **read/write timing** of the two
plastic traces.

| arm | `plastic_async` | description |
|---|---|---|
| **p1_sync** | `sync` | exact sync control = parent `p1`: every token's write is readable at that same token; implemented through the parent chunkwise-parallel form (`dual_trace_read`). Verified bit-identical to `plastic_8k.FastWeightLayer.forward` / `PlasticLM.forward_chunk` (outputs, states, stats). Mathematically the same arm as the parent `p1`, so a parent `p1` checkpoint/eval may be reused as `p1_sync`. |
| **p1_async** | `chunk_commit`, C = 64 | same projections, NMDA coincidence gate η_t, CaMKII tag, slow gate η^s_t and per-token write vectors; the readable fast and slow weight matrices S^f, S^s and normalisers n^f, n^s are **frozen inside each C = 64-token sub-chunk** (reads at every token use the state committed at the previous sub-chunk boundary) and the sub-chunk's writes **commit at its boundary** with the same λ-decay recurrence as sync. |

Formal definition for a 256-token chunk split into sub-chunks [a, b) of length c = b − a
(b = min(a + 64, T)):

- per token t (identical to p1): `h_t = LayerNorm(x_t)`, `q_t = L2norm(W_q h_t)`,
  `k_t = L2norm(k-WTA_top32(softplus(W_k h_t)))`, `v_t = softplus(W_v h_t)`,
  `c_t = q_t·k_t`, `η_t = σ(a_h c_t + b_h)`, `tag_t = λ_tag tag_{t-1} + η_t`,
  `η^s_t = η_t · tag_t/(tag_t + 1)`, `s^t_k = Σ k_t`;
- read at every token t ∈ [a, b): `y^f_t = 0.5 · S^f_vis q_t / (n^f_vis + 1e-5)`,
  `y^s_t = 0.5 · S^s_vis q_t / (n^s_vis + 1e-5)`, with `S_vis, n_vis` the state committed at
  boundary a (zero at the start of a stream);
- commit at boundary b:
  `S^f_new = λ_f^c S^f_vis + Σ_{s=a}^{b-1} λ_f^{b-1-s} η_s v_s k_s^T`, `n^f_new` likewise with
  `η_s s^k_s`; same for the slow trace with `λ_s, η^s_s`;
- output `x ← x + W_o(y^f + y^s)`.

Consequences (pre-registered, not bugs):
- **Staleness / lag**: a write is readable only from the next sub-chunk boundary; read
  staleness is `t mod C + 1` tokens (mean 32.5, max 64 for full sub-chunks; the exact per-chunk
  mean is logged). The state committed at every boundary equals the sync state at that token
  to float32 rounding (< 1e-5), so the two arms share the same boundary states and differ only
  in intra-sub-chunk read timing.
- **Short sequences**: a stream shorter than C tokens with zero start state produces a zero
  plastic read (nothing has committed yet); sequences of length ≥ C see the same committed
  states as sync. This is the pre-registered behaviour of the C = 64 commit rule and applies
  uniformly in training and eval.
- **Determinism**: a single fixed sub-chunk grid; no atomics, no thread races, no dependence on
  wall-clock or scheduling. Chunk-commit is implemented in chunkwise-parallel form (masked
  decay-weighted matmuls per sub-chunk + inter-sub-chunk state carry), not as a token loop.
- A one-chunk-lag variant (writes become readable only after the next chunk) was considered
  and deliberately **not** registered, to keep a single pre-registered async variant.

### Logging from step 0

Every log record (step 1, then every 25 steps) contains per-layer means of gate η / std,
slow gate η^s, tag, `‖S^f‖_F`, `‖S^s‖_F`, `n^f`, `n^s`, key mass, `v` mean, readout RMS, plus
(for `p1_async`) `commit_delay_tokens = 64`, `read_staleness_mean`, `read_staleness_max`, and the
learned `a_h, b_h` remain parameters. The training inner loop is stats-free and performs no
host synchronisation inside the chunk/sequence loop (stats are computed on log steps only; the
detached statistics do not change losses or weights).

## Training data, dose, optimisation, eval (identical to the parent)

- Data: `corpus_v2/v2_8k/train.bin` only (232 train books), deterministic `windows.json` +
  `episodes.npz` (68,359 steps × 4,096 tokens = **279,998,464 tokens**; 8 NTP × 256 + 2 ×
  1,024-token masked-recall episodes with state carried over 4 chunks and BPTT; seed 20261224);
  identical optimiser (AdamW lr 5e-4, 500-step warmup, cosine to 5e-5, betas .9/.95, wd 0.1,
  clip 1.0, bf16 autocast, fp32 plastic math). Final-step checkpoint evaluated; no selection.
- Eval: frozen 8k development ruler, same scoring (`StreamScorer`, end-aligned 256-token
  chunks with state carry), same families; `p1_async` plug-ins `gateoff, gate1, stateoff,
  randomwrite` as diagnostics. Never v1/v2 books/tasks/templates in training; the v2 suite
  file is never opened; the frozen 16k v1/v2 suites are untouched.

## Primary endpoint and pre-registered bar

- **Primary endpoint**: `recall_far` span-exact top-1 on the frozen 8k development ruler.
- **Primary comparison family (Holm m = 2)**: `p1_async − p1_sync` and `p1_async − p0`.
  Paired tests per `stats_conventions.py`: book-cluster bootstrap 95 % CI (29 books, 4,000
  resamples, seed 1234), task-level paired bootstrap CI, exact two-sided McNemar p on
  discordant counts, Holm adjustment over m = 2; continuous NLL/token with the same CIs.
- **Justification bar (`p1_async` is justified iff all of):**
  1. `p1_async` beats or equals `p1_sync` on `recall_far` top-1, defined as **either**
     (a) *superiority*: positive diff with book-cluster CI excluding 0 **and** task-bootstrap
     CI excluding 0 **and** Holm-adjusted exact McNemar p < .05; **or**
     (b) *non-inferiority*: book-cluster CI lower bound of the diff > **−5.0 pp** **and**
     recall_far NLL/token diff cluster-CI upper bound < **+0.10** (pre-registered margins);
  2. **no harm vs sync** on each of `cloze_open`, `cloze_mc`, `recall_near` top-1 (no
     book-cluster CI entirely below 0 with Holm m = 3 McNemar p < .05) and on `lm_block` BPB
     (block-bootstrap CI lower bound of `BPB(async) − BPB(sync)` not > 0).
- **Verdicts**: `ASYNC_JUSTIFIED_SUPERIOR` (1a + 2), `ASYNC_JUSTIFIED_NONINFERIOR` (1b + 2),
  otherwise `ASYNC_NULL_OR_WORSE` — an honest negative. Because no compute advantage of the
  delayed rule was measured locally (chunk-commit is *slower* per step: 0.78–0.82 s vs 0.47 s
  on the RTX 3050 full 8k step; isolated layer fwd+bwd 1.0× at B=8/T=256), a non-inferior
  result does **not** make async the preferred default: sync stays the default implementation
  unless async is superior on `recall_far` with the supporting NLL gain.
- **Supporting / diagnostics** (reported, not gating): `p1_async` vs `p0` with the parent
  p1-style bar; `p1_sync` vs `p0` as a consistency check that sync reproduces the parent `p1`
  arm; `p1_async` plug-in controls (learned vs `gateoff/gate1/stateoff/randomwrite`); MDE at
  observed p0/sync rates; per-book counts.
- **Single seed** (20261224): any positive is `PILOT_POSITIVE_PENDING_REPLICATION` and needs
  seed 20261225 replication with the frozen ruler and code before any claim or 16k scale-up.

## Engineering validation (card scope items 2–3; verified locally, re-runnable)

**Chunkwise-parallel form.** The parent implementation already has a chunkwise-parallel path
(`linear_memory` / `dual_trace_read`: inter-chunk state carry + intra-chunk masked
decay-weighted matmuls, per-token gates/decays included); it is verified here rather than
duplicated. `dual_trace_chunk_commit` is written in the same chunkwise form. Acceptance
(pre-registered): against slow token-by-token float64 references, **max abs diff < 1e-5** on
reads `y^f, y^s` and weight matrices `S^f, S^s` for p1 sync, p1 async and p2 generic at the
real 8k layer dims (4 heads, d_k = d_v = 64, T = 256; partial final sub-chunk T = 100; state
carry across chunks); normaliser traces `n^f, n^s` (values O(10–70)) to < 1e-5 **relative**;
autograd gradients through the parallel vs sequential forms < 1e-4. Reported: step time and
tokens/s parallel vs sequential for fwd and fwd+bwd (`runs/plastic_8k_async/bench.json`).

**VRAM / CUDA-async audit.** `plastic_8k_audit.py` (run locally on the RTX 3050, JSON
`runs/plastic_8k_async/audit.json`) checks:
- host synchronisations: forward+backward of a full training step with stats off = **0**
  `.item()/.tolist()/.numpy()/.cpu()/float()/int()/bool()`, no device→host `.to()`, no
  `torch.cuda.synchronize()`, independent of T (64/128/256) and chunk index; stats-on adds
  26 float() per chunk (= 13 per bio layer); backward 0; clip 0; AdamW 136 `.item()` from
  PyTorch's own per-parameter step counter (constant per step);
- device/dtype (`TorchDispatchMode`): every tensor produced in a forward is on the GPU, fp32
  plastic math, 0 float64, largest tensor = tied-head logits (B·T·V), no tensor > logits, no
  V×V matrix;
- state (fp32) and AdamW moment states stay on GPU for the whole chunk/sequence loop;
  preallocated decay buffers (`_DECAY_CACHE` size constant across chunks);
- no non_blocking copies from unpinned host memory (source scan + `is_pinned()` check); the
  only non_blocking copies are pinned→device in `PinnedBatchPrefetcher`, verified
  bit-identical to the synchronous `.to(device)` copy and 2-step training-equivalent;
- `torch.cuda.max_memory_allocated` (≈1.04 GB peak on the 4 GB RTX 3050 for a full step) and
  streaming state bytes (B=1: 262,240 B; B=8: 2,097,920 B; 1,048,960 B per layer);
- checkpoint/resume exact (save via parent `save_ckpt`, reload with `map_location="cpu"` like
  `train_cmd` → identical continuation loss and parameters; config round-trips
  `plastic_async`/`plastic_async_chunk`).

## Rental plan (no spend on this card)

Bundle `dist/plastic_8k_async.tgz` (parent bundle `dist/plastic_8k.tgz` untouched) +
`PLASTIC_ASYNC_RUNBOOK.md` + `rental_plastic_async_run.sh`. Runs on a rented ≥ 24 GB RTX 4090
class GPU; no spend is made by this card. Expected wall time when the parent run's `p0` and
`p1` checkpoints/evals are present (reused as `p0` reference and `p1_sync` control):
**≈ 1.3–2 h** (p1_async train ≈ 70–110 min at ≈ 1.5–1.7× the sync step time + evals +
summarize) → ≈ US$0.7–1.8 at US$0.50–0.90/h, suggested cap **2.25 h ≈ US$2**. Standalone
(parent not run: trains `p0`, `p1_sync`, `p1_async`): **≈ 2.5–3.5 h** → cap **4 h ≈ US$3.6**.
Fully resumable (checkpoint every 1,000 steps; completed arms/evals skipped).
