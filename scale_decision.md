# Scale / context decision — card `t_a1f7848d`

Frozen rulers: suite v1 sha256 `d427378d7d3525d5…` (444 tasks), suite v2 sha256 `f90ccbeafe84a0bc…` (1,176 tasks); both verified unchanged.
Machine-readable: `scale_decision_results.json` (schema `scale_decision_gs_v12`), script `scale_decision.py` (CPU-only, deterministic; `--stage analyze|report|check`).

## 1. Decision

**DO NOT SCALE.** No context-length extension, larger cortex, longer training, new-data pretraining spend or GPU rental is justified on the current evidence. The delivered scale budget stays at the existing 33.69M 16k cortex (`runs/abl_16k_fullkv_gelu_full/best.pt`, ctx 256, 373.6M train tokens).

Decision rule (both conditions required for an axis):

1. **Gate** — at least one mechanism card clears the frozen GS v1 pre-registered bar (CI-excluding-0 paired top-1 gain, CI-excluding-0 NLL gain, content-specific vs matched controls, retention ≤ +0.02).
2. **Axis-matched headroom** — that mechanism's error analysis attributes the binding residual bottleneck to the axis the spend would buy (prompts > 256 tokens for context length; oracle-context-wrong residue for capacity; unique-data slope for data tokens; a non-noise val BPB decline for longer training).

## 2. Gate ledger (five parent mechanism cards)

| card | mechanism | v1 bar | primary readout | why / scale signal |
|---|---|---|---|---|
| `t_60cbbe85` | retrieval-conditioned kNN readout (1.5M train-only rows) | **not cleared** | open 4/144 (2.78%), MC 104/144 (72.22%), NLL 6.4178→6.3620 (CI -0.1111,-0.0021) | no unseen-context top-1 gain; content-specificity fails; in-store MC ceiling 99.31% vs LOBO 74.31% ≈ base |
| `t_b8f3e58b` | paraphrase/instruction robustness (LoRA, gated head, few-shot, wrapper-strip) | **not cleared** | paraphrase span 0/144 → 0/144; NLL 11.5577→9.1013 | NLL drop matched by wrong-wrapper (9.0994) and shuffled (9.7137) LoRAs → generic format calibration, not instruction-selective |
| `t_193af5d9` | open-vocab copy-and-verify reranker (MLP 3,649 params, cortex frozen) | **cleared narrowly** | open 4/144 → 11/144 (+4.86pp CI [2.78, 6.94]); NLL Δ -0.6764 (CI -0.8198,-0.5214); McNemar p=0.092 | controls shuffled 0/144, null 0/144, wrong-book 8/144 (top-1 separation NS); 1-token only (multi-token span ceiling 0/30); ablations lm_only 4, type_only 1, lm_type 16 → LM × word-type calibration; MC secondary 104→92; untuned v2 replication +1.16pp (CI [0.23, 2.09]) |
| `t_ee4b5ba4` | episodic first-order MAML readout head (262,656 params) | **not cleared** | open 4/144 → 8/144 (NLL 6.4178→6.2797) | matched by shuffled-support 9/144 and beaten by static same-head 11/144; MC 104→95; paraphrase 0/144 everywhere |
| `t_a61c83cc` | data/supervision: (A) next-2/next-4 MTP heads, (B) GPT-2-124M top-32 distillation, 4.096M train tokens | **not cleared** (both arms) | open 4/144 → MTP 2/144 (NLL 6.3814), distill 2/144 (NLL 6.3004); NTP control 2/144 (6.4334) | NLL CI vs base includes 0 for both arms; retention ≤ +0.02 held; cheap budget only (1.1% of base), no v2 run |

Gate outcome: **1/5 cleared** (`t_193af5d9`); the cleared card's own mechanism signal is *readout calibration*, and **no cleared card unlocks a scale axis** (`cleared_cards_unlocking_a_scale_axis = []`).

## 3. Axis-matched headroom

### 3.1 Context length — zero frozen-suite headroom

| suite | family | n | min | median | p95 | max | > ctx 256 |
|---|---|---|---|---|---|---|---|
| v1 | cloze_open | 144 | 20 | 27 | 124 | 169 | 0 |
| v1 | cloze_mc | 144 | 20 | 27 | 124 | 169 | 0 |
| v1 | paraphrase | 144 | 48 | 57 | 160 | 176 | 0 |
| v2 | cloze_open | 432 | 20 | 28 | 84 | 162 | 0 |
| v2 | cloze_mc | 432 | 20 | 28 | 84 | 162 | 0 |
| v2 | paraphrase | 288 | 43 | 54 | 114 | 155 | 0 |

- Longest prompt: **176** tokens (v1), **162** tokens (v2) vs cortex ctx **256**.
- Prompt tasks over ctx: **0** (v1), **0** (v2) of 1,584 → **0** frozen prompt tasks would receive a different logit from ctx 512+.
- Only the `lm_block` family (12 v1 + 24 v2 tasks, each 1024 tokens scored as 4×256 windows) would be re-segmented; it is the BPB/retention metric, already plateaued.
- Context length is therefore **not** a binding axis on these rulers; a ctx-512 experiment would buy nothing measurable.

### 3.2 Capacity / representation — bounded residue, smaller than the readout gap

- 33.69M cortex: d_model 512, 8 layers, 8 heads, ctx 256, vocab 16384, checkpoint sha `9ccb5a81e3145821…`.

| suite | open top-1 | open NLL | MC top-1 | oracle-context MC | oracle headroom | residue (oracle-context wrong) | paraphrase | lm_block BPB |
|---|---|---|---|---|---|---|---|---|
| v1 | 4/144 (2.78%) | 6.4178 | 104/144 (72.22%) | 124/144 (86.11%) | +13.89pp | 18/144 (12.50%) | 0/144 | 1.3507 |
| v2 | 13/432 (3.01%) | 6.2114 | 290/432 (67.13%) | 346/430 (80.47%) | +13.34pp | 71/432 (16.44%) | 0/288 | 1.4915 |

- Diagnosis (v1): readout/conditioning is bottleneck #1, representation/capacity #2, retrieval #3. MC failure taxonomy: base-correct 104, context-supply gap 22 (fixed by oracle right context), representation/ambiguity 18 (12.50% of all tasks).
- Readout ceilings: exact-copy in-store MC **99.31%**; in-store kNN readout MC **99.31%**, LOBO MC **74.31%** (≈ base); 37/40 base-wrong MC tasks had the exact target row in top-16 and were not fixed by mixing.
- Open-vocab: gold first-token median rank **91**, rank ≤500 for 74.31% of tasks; multi-token spans 0/30 exact at base; candidate-set span ceiling 110/144 (76.39%) vs 11/144 achieved by the cleared reranker.
- Reading: With oracle right context (not capacity) MC rises 72.22% -> 86.11% (+13.89pp, 22 tasks fixed; 18/144 = 12.5% still wrong; v2: +13.34pp, 71/432 = 16.4% residue, 2 skipped no_right_context items). That residue bounds the representation/ambiguity errors, while the measured readout gap is larger: in-store exact-copy ceiling 99.31% MC (LOBO = base: 74.31% in the retrieval parent, +3 flips p=0.25; 72.22% in the diagnosis SDR store) and open-vocab candidate-set span ceiling 110/144 (76.39%) vs 4/144 base / 11/144 reranker. 37/40 base-wrong MC tasks already had the exact target row in top-16 and were not fixed by additive mixing (readout, not retrieval).

### 3.3 Data tokens and longer training — data-bound, BPB plateaued

- Unique train tokens **45,721,156**; val 2,184,881; stream 3,734,124; vocab 16384; 4.036 bytes/token.
- Base run: **373,555,200** tokens seen = **8.17 epochs** over the unique train set; Chinchilla 20× for 33,694,208 params = **673,884,160** tokens — unique/Chinchilla = 0.0678, seen/Chinchilla = 0.5543.
- Val BPB: first 1.6254 @ step 400; best **1.2899** @ step 6800; final **1.2913** @ step 7600; last-400-step Δ **+0.00044**, last-1600-step Δ -0.00105 → plateau.
- Reading: The base is data-bound, not step-starved: 45.72M unique train tokens seen for 8.17 epochs, while Chinchilla 20x for 33.69M params (673.9M) would need 14.7 epochs of the same unique data. Val BPB plateaued - best 1.2899 at step 6800, final 1.2913 at 7600, last-400-step delta +0.00044. More steps on the same corpus have no measured LM headroom; more unique tokens or new supervision would be a new data axis, and the 4.096M-token data/supervision pilots (MTP heads, GPT-2-124M distillation) were null.

## 4. Compute and cost envelope (projections only; no GPU run in this card)

- Local RTX 3050 4 GB, 33.69M fine-tunes (measured): 18.1–26.4k tok/s; 4.096M tokens in 136–226 s (single ≤3-min runs).
- Base pretraining run (rental-class GPU, measured): 373,555,200 tokens in 1344 s (22.4 min) at 277.9k tok/s.
- Local full-base-budget time (same 373.6M tokens at the measured local fine-tune rate): 3.9–5.7 h (chunked; 60M rungs not tested on 4 GB VRAM).
- Rental projections (GPU time proportional to params x tokens, calibrated on the single measured base run; no rental price quoted and no GPU run performed for this card): 60M same-token rung ≈ **2387 s (40 min)**; 32k/60M config (638,976,000 tokens) ≈ **4127 s (69 min)**.
- None of these runs is triggered; they are listed only so that a future T1–T4 trigger can be costed without new measurement.

## 5. Options considered

| option | verdict | axis | measured axis headroom | rationale |
|---|---|---|---|---|
| longer context (RoPE/ALiBi ctx 512+) | **rejected_on_evidence** | context length > 256 tokens | 0 frozen prompt tasks over ctx; max prompt 176 v1 / 162 v2 vs ctx 256; only 36 lm_block tasks re-segment | A ctx-512 run would change zero logits on 1,584 frozen cloze/paraphrase tasks and cannot move the primary semantic bar; lm_block BPB is the retention metric and is already plateaued. |
| larger cortex (60M / 32k pre-existing configs) | **deferred_no_headroom** | representation capacity | oracle-context wrong residue 12.5% MC v1 / 16.4% MC v2; readout gap 99.31% in-store ceiling vs 72.22% base | The measured binding bottleneck is readout/conditioning (rank 1), not capacity (rank 2, 12.5% v1 / 16.4% v2 MC residue even with oracle right context). The one cleared mechanism (reranker) is a readout reranker with 1-token-only gains; a bigger cortex does not change its mechanism. No cleared mechanism attributes residual error to capacity. |
| longer training (more epochs on the same 45.72M unique tokens) | **deferred_no_headroom** | data tokens / optimization steps | val BPB best 1.2899 @ 6800 -> final 1.2913 @ 7600; last-400 delta +0.00044 | The run is at 8.17 epochs and its val BPB has plateaued; the corpus (45.72M unique tokens) is the binding data limit (unique/Chinchilla = 0.068), so extra steps on the same data have no measured headroom. |
| new data tokens / supervision (extend pretraining data, larger teacher) | **deferred_no_slope** | unique data tokens | 0 of 2 data/supervision arms cleared the v1 bar at 4.096M tokens (1.1% of base budget) | The only data-axis measurement is a cheap 4.096M-token pilot that was null on both arms; a full-budget new-data axis remains untested but cannot be justified without a data-side pilot that clears the bar. |
| rent a GPU now for any of the above | **rejected_cost_local_first** | compute | not applicable - no axis has measured headroom | User prefers local-first and cost restraint; with no hypothesis that clears the gate, rental spend is unjustified. If a trigger fires, the pre-existing rental_16k_60m / rental_32k_60m configs project to 40 min (60M, same tokens) and 69 min (32k/60M config tokens) on the measured GPU class. |

## 6. Reopen triggers (falsifiable, axis-matched)

- **T1-context** — A mechanism card clears the GS v1 bar AND most of its remaining primary-family errors are attributable to context beyond 256 tokens (long-range copy/co-reference probes), or a new frozen suite has prompts > 256 tokens where base truncation demonstrably loses gold context. → Run an equal-token ctx-512 (RoPE) control at fixed 33.69M params, 373.6M tokens, retention <= +0.02, scored on frozen v1 (and blind v2 replication).
- **T2-capacity** — A mechanism card clears the GS v1 bar AND the residual base-wrong set is dominated by oracle-context-wrong (representation/ambiguity) tasks - i.e. the capacity residue, not the readout gap, is the binding share. → Train a 60M rung (rental_16k_60m) at equal tokens with the 33.69M run as the equal-token control and a same-GPU-seconds control; score frozen v1/v2 and retention.
- **T3-data** — A data/supervision pilot at >= 10% of the base budget (>= 37M tokens) with new unique tokens or a stronger teacher with generation clears the GS v1 bar without breaking retention (+0.02). → Justify a new-data pretraining chunk with an equal-token, equal-compute control and the same frozen rulers.
- **T4-longer-training** — Val BPB resumes a non-noise decline (>= 0.005 BPB per 400 steps sustained) or a new unique-data corpus raises the unique/Chinchilla ratio materially. → Test a longer-training / new-token budget at fixed 33.69M params before buying any scale.

Explicitly **not** sufficient to reopen:
- val BPB still falling - it has plateaued (best 1.2899 @6800, final 1.2913, last-400 delta +0.00044)
- Chinchilla token deficit alone - 673.9M optimal tokens vs only 45.72M unique tokens available (data-bound at 8.17 epochs already)
- oracle-context MC headroom alone - it is readout/conditioning-bound (in-store exact-copy ceiling 99.31% vs base 72.22%; LOBO = base: 74.31% retrieval parent +3 flips p=0.25, 72.22% diagnosis store)
- disagreement on the frozen suite - the one narrowly cleared card (t_193af5d9 reranker) is a readout calibration gain, not a scale signal

## 7. Limitations

- Scoped to frozen GS v1/v2 (next-word cloze in held-out prose, 4-way MC, template paraphrase, lm_block) and the 33.69M 16k cortex; long-document QA / multi-hop / code regimes are untested here.
- No GPU run for this card: every number is re-derived from existing artifacts. The conditional scale tests (ctx 512+, 60M rung, more tokens) were not executed because the gate plus axis-matched headroom precondition is not met.
- The data/supervision pilot covered 4.096M tokens (1.1% of base) at lr capped by the retention guard, so a full-budget new-data axis is untested rather than ruled out.
- Compute projections assume time proportional to params x tokens calibrated on one rental run; no rental price is quoted and local 60M feasibility on 4 GB VRAM was not tested.
- The gate ledger is derived from each parent's own pre-registered bar and artifacts; no parent was re-evaluated on new data here.

## 8. Reproduce

```bash
cd "C:/Users/user/OneDrive/Desktop/Experiment"
python3.13 scale_decision.py --stage analyze   # rewrite scale_decision_results.json (CPU, <1 s)
python3.13 scale_decision.py --stage report    # rewrite scale_decision.md
python3.13 scale_decision.py --stage check     # frozen shas + decision-rule invariants
python3.13 -m unittest tests.test_scale_decision -v
```

## Inputs (sha256)

| file | sha256 |
|---|---|
| `general_semantics_tasks.jsonl` | `d427378d7d3525d5…` |
| `general_semantics_tasks.meta.json` | `0ccb720b4228de60…` |
| `general_semantics_v2_tasks.jsonl` | `f90ccbeafe84a0bc…` |
| `general_semantics_v2_tasks.meta.json` | `cb9ab604932dd250…` |
| `general_semantics_baseline_results.json` | `45856e758898c01f…` |
| `general_semantics_v2_baseline_results.json` | `7b80e8fd644d01e1…` |
| `general_semantics_diagnosis.json` | `045f2425f798de50…` |
| `configs/general_semantics_suite.json` | `f784d77c5f83dc36…` |
| `configs/general_semantics_suite_v2.json` | `3fd848157e778d20…` |
| `retrieval_readout_results.json` | `326677dce15b8fc7…` |
| `instruction_robustness_results.json` | `017b38d1c5e6008c…` |
| `open_vocab_reranker_results.json` | `e6af2bbb821d02fa…` |
| `open_vocab_reranker_v2_results.json` | `577cf4cfd4c4250b…` |
| `meta_learning_pilot_results.json` | `c07260d286ec7247…` |
| `data_supervision_pilots_results.json` | `742d27d26bd0b006…` |
| `runs/abl_16k_fullkv_gelu_full/run_meta.json` | `91c2384f2de9caff…` |
| `runs/abl_16k_fullkv_gelu_full/train_log.jsonl` | `e6714514adea2aeb…` |
| `corpus_v2/v2_16k/meta.json` | `917245626ae45403…` |
| `configs/rental_16k_60m.json` | `ded15f882896b5fb…` |
| `configs/rental_32k_60m.json` | `c188d6650885af98…` |

