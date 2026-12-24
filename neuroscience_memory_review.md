# Neuroscience scoping review — how biological memory generalises, and what BioBrain is missing

_2026-12-24 · scoping review for the 8k plastic-pathway / 2L work · sources read via PubMed/DOI abstracts (full texts not read); claims are limited to what those abstracts state plus clearly-labelled synthesis._

## Bottom line

The biology does **not** say that a single-pass fast-weight gate should generalise by itself. Across the classic and modern literature, biological memory generalisation is a **systems-level process**: a fast, sparse, pattern-separated episodic system writes one-shot; a slower distributed system learns from **replay and interleaved reinstatement**; systems consolidation is accelerated by **schemas/prior structure**; and working memory is a separate, **state-like/synaptic** mechanism with neuromodulatory control.[1][2][15]

Our current 2L/8k plastic block is much closer to a **short-term synaptic working-memory buffer** than to a hippocampal episodic system plus neocortical consolidation loop.[11][12] That reframes the null results: we are asking a token-level fast-weight side-path to do a job biology assigns to hippocampus + sleep replay + neocortex (and partially to working-memory state), with no separate slow learner, no replay loop, no supervised separation signal, and no schema structure.

## 1. Complementary learning systems (CLS) and replay

- The original CLS model proposed that memories are first stored by rapid synaptic changes in the hippocampal system, that these changes reinstantiate recent memories in neocortex, and that neocortical synapses change a little on each reinstatement; gradual, interleaved learning lets neocortex discover structure across experiences, while the hippocampus permits rapid learning of new items without disrupting that structure.[1]
- The updated CLS account keeps the two-system division (slow structured neocortex / fast episodic hippocampus), broadens the role of **replay** so that it allows goal-dependent weighting of experience statistics, notes that recurrent activation of hippocampal traces can support some forms of generalisation, and notes that neocortical learning can be rapid for information consistent with known structure.[2]
- Direct physiology: hippocampal place-cell ensembles that fired together during behaviour show increased co-firing during subsequent slow-wave sleep, suggesting waking experience is re-expressed in hippocampal circuits during sleep.[6]
- Sharp-wave ripples (SPW-Rs) occur mainly in off-line states / non-REM sleep; their spike content replays compressed fragments of waking sequences, their output reaches wide cortical areas, and they are proposed to support transfer of compressed hippocampal representations to distributed circuits for consolidation; new and pre-existing information are combined during replay.[7]
- Sleep optimises consolidation depending on learning conditions and timing; slow-wave sleep and REM sleep are proposed to support systems consolidation and synaptic consolidation respectively, with slow oscillations, spindles and ripples coordinating reactivation and redistribution of hippocampus-dependent memories to neocortical sites.[8]
- A normative account predicts which memories should be accessed at each moment to optimise future decisions; hippocampal replay can be modelled as ordered by **utility** (how much extra reward better choices would earn), balancing evaluation of imminent choices against propagating new information backwards.[10]

**Implication for BioBrain.** Our from-scratch 8k/2L pipelines have no separate non-gradient episodic store, no slow learner trained on reinstated memories, and no replay/consolidation loop during pretraining. The earlier sleep/LoRA work only adapted a frozen cortex, and its retention-safe gains were small.[1][2][8] Fast weights changing during a single online pass are not the biological mechanism that turns episodes into generalising cortex.

## 2. Pattern separation and pattern completion

- In rats, minimal changes in environment shape substantially alter correlated activity among dentate gyrus granule cells; when environments are made more different, new non-overlapping cell populations are recruited in CA3, implying dual decorrelation mechanisms (dentate coincidence patterns + CA3 assembly recruitment).[5]
- A computational synthesis describes CA3 as a single autoassociation/attractor network for rapid one-trial associations and recall from partial cues; completion depends on sparse distributed representations, randomised mossy-fibre inputs, LTP and heterosynaptic LTD, and diluted connectivity; dentate granule cells perform pattern separation via competitive learning; recall to neocortex uses reverse-hierarchical pattern-association backprojections, which allow some generalisation.[4]

**Implication for BioBrain.** A gate cannot be content-selective if similar-but-different contexts (true vs wrong-book/shuffled) produce similar keys/features. We have k-WTA keys, but never chose or measured their **pairwise orthogonality/separation**; and the gate diagnostic showed true vs wrong-book gates differ by ≤0.0013 per head (29-book CIs include 0), consistent with missing separation and/or no separation pressure. The 2L rerun's auxiliary gate BCE/InfoNCE stayed at chance, so merely adding a feature and 5–10× gate LR did not create separation. Separation and completion should be tested and measured as their own variables before another gate-LR change.[4][5]

## 3. Multi-timescale synaptic consolidation and the tag/capture gap

- The synaptic tagging and capture hypothesis states that LTP induction creates only the **potential** for a lasting change, not the commitment to it; local synapse-specific tagging and LTP expression are dissociable, and activity before or after induction can determine whether the change persists; behavioural studies now link this to consolidation of new memories.[14]
- Cascade models store memories initially in fast synaptic variables and progressively transfer them to slower variables; interactions between fast and slow variables are bidirectional; this class yields memory capacity scaling almost linearly with synapse count (versus square-root scaling in earlier models) and explains delayed expression, metaplasticity and spacing effects.[15]

**Implication for BioBrain.** We implemented Cauchy/NMDA-like gates, dual timescales, a tag and synaptic scaling, but the tag/slow trace decays algebraically inside one forward pass; there is no explicit **capture/stabilisation event** (e.g., replay-triggered or neuromodulator-gated transfer from fast to slow variables) and no measured consolidation gain in the 8k/2L pipelines. The current design has the "fast variables" of a cascade model but not a working slow-transfer/capture mechanism.[14][15]

## 4. Working memory is a state, not the same thing as episodic generalisation

- A synaptic theory of working memory proposes that short-term memory can be sustained by calcium-mediated synaptic facilitation in recurrent neocortical connections, with presynaptic residual calcium acting as a buffer loaded, refreshed and read out by spiking; long calcium time constants allow low refresh rates and a metabolically efficient, robust mechanism.[11]
- Reviews of prefrontal working memory note that persistent delay activity does not always accompany maintenance; activity states are highly dynamic and evidence implicates activity-silent states / functional-connectivity patterns as the substrate of working memory.[12]
- Acetylcholine has a role in encoding new memories: its cellular effects include increasing afferent input relative to feedback, contributing to theta oscillations, activating persistent spiking, and increasing synaptic modification, which may enhance different types of encoding in different cortical structures, including episodic encoding in entorhinal/perirhinal cortex and hippocampus.[13]
- Engram work reviews memory as offline, persistent chemical/physical changes in a subset of activated cells, with intrinsic excitability and synaptic plasticity as important features, and with lifetime/retrieval properties distinct from the initial experience.[17]

**Implication for BioBrain.** A 4-head × 64×64 fast-weight state carried for 256–1,024 tokens is a plausible **synaptic working-memory** mechanism, not an episodic-semantic generalisation system. It should first be judged on near-term recall and state-use (where the mid 2L `p1-replace` got 1/232 and generic `p2-replace` got 8/232 at 20M tokens — both essentially floor), and we should stop expecting that one side-path alone to produce schema-like generalisation. Encoding also needs a modulatory/context mode, not just a learned scalar sigmoid on q·k.[11][12][13]

## 5. Schemas accelerate consolidation and define what "generalisation" means

- Systems consolidation can occur extremely quickly if an associative "schema" into which new information fits has previously been created; in rats, one-trial flavour–place traces became rapidly hippocampal-independent once a neocortical schema developed.[9]
- Simulations extending CLS theory found that new information **consistent** with previously acquired structured knowledge can be learned rapidly without interference, while inconsistent information must be learned slowly with interleaving; the rate of cortical change is prior-knowledge-dependent.[3]

**Implication for BioBrain.** At 13–34M parameters, trained on raw Gutenberg prose with a BPE vocabulary, there is little reason to expect robust schemas for the concepts being tested. Even a perfect fast-memory gate would have to extract generalisable structure from a small, undirected text stream. This argues for (a) schema-like curricula/structures and (b) prioritising replay of useful/consistent experiences rather than random experience.[2][3][10]

## 6. What is missing in BioBrain, mapped

| Biology mechanism | What BioBrain has today | Missing / consequence |
|---|---|---|
| Fast episodic system + slow neocortical learner[1][2] | In-layer fast weights trained by backprop; separate episodic kNN stores exist in earlier hand-written code, but not in the 8k/2L from-scratch chain | No separate slow learner fed by reinstatement; fast weights have no consolidation path into weights |
| Sleep replay (SWS/REM, SPW-R)[6][7][8] | Frozen-cortex sleep/LoRA and guarded consolidation experiments; small or rejected gains | No replay loop in from-scratch pretraining; no prioritised/utility-driven replay |
| Pattern separation / completion[4][5] | k-WTA sparse keys (k=32 of 64), dual-trace state, tag | Separation not measured/optimised; gate probes show no true-vs-wrong-book selectivity; no attractor-style completion evaluated separately |
| Multi-timescale cascade / tag-and-capture[14][15] | Gate + slow trace + tag + synaptic scaling inside one forward pass | No capture/stabilisation event, no fast→slow variable transfer, no delayed-consolidation test |
| Synaptic/activity-silent working memory[11][12] | Streaming low-rank fast-weight state; external buffer + KV cache | Plausibly a working-memory mechanism, but not separated or evaluated as such; no state-dependent mode/gain |
| Neuromodulatory encoding control[13] | Scalar learned sigmoid gate per head; reward/neuromod modules in older hand-written memory paths only | Gate has no surprise/prediction-error/utility/reward signal; auxiliary BCE/InfoNCE stayed at chance |
| Schema-based rapid assimilation[3][9] | Raw prose pretraining, no schema curriculum | Little prior structure for new information to assimilate; expect slow/no generalisation at this scale |

## 7. Three minimal experiments I would run next (in order)

### E1 — Oracle-memory ceiling (cheap, decisive diagnostic; no new biology yet)
Give the same 2L/8k model the target span directly as oracle context (plus wrong-book and shuffled oracle controls), alongside its normal stream, and evaluate on the frozen 8k dev `recall_far`/cloze families. If the model cannot exploit oracle memory, the bottleneck is the objective/backbone, not the gate or retrieval; if it can, the work is to build separation/retrieval/consolidation that delivers such memory. This separates "memory can't be used" from "memory isn't selective" and costs a fast run plus, at most, a mid-budget run locally. Falsification: oracle vs no-memory CI includes 0 on target recall/copy → stop gate engineering and fix the training task/backbone.

### E2 — Pattern separation/completion testbed (controlled, then language)
On synthetic associative recall with controlled overlap, measure pairwise key cosine/overlap and completion accuracy for current k-WTA (k=32/64) vs sparser/higher-dimensional decorrelated codes (e.g., 128–512 dims, k=8–32, random projections/orthogonalisation) and an attractor readout.[4][5] Only port a winner to 8k `recall_far`. Falsification: separation (pairwise overlap) does not improve and completion stays at generic-fast-weight level. This directly tests the mechanism the gate diagnostic says is missing.

### E3 — Two-system replay-consolidation loop from scratch (the main architectural bet)
Keep a fast episodic buffer (one-shot key/value spans written by surprise or utility) separate from a slow 2L/6L cortex; train the slow cortex on the stream **plus prioritised replay** of buffered episodes (uniform vs surprise/utility/recent mixes), with a matched-extra-token control (same total tokens, no replay) and a retention guard.[1][2][7] Measure held-out dev families, retention, and whether gains are schema-dependent (consistent vs inconsistent episodes).[3] This is the smallest experiment that contains the biological ingredients CLS/sleep-replay theory says are necessary; if it fails against matched extra tokens, that is a strong signal that the bottleneck is data/scale or the task rather than replay.

Optional E4 (after E2/E3): replace the current dual-trace arithmetic with a genuine cascade variable pair (fast/slow synaptic states with bidirectional transfer and capture-on-replay) and test delayed consolidation/metaplasticity.[14][15]

## 8. What not to import literally

Spiking neurons, theta/gamma oscillations, literal STDP windows and named neuromodulators are biological implementation details; the transferable principles here are **two-timescale systems, pattern separation/completion, replay/consolidation, schema-dependent learning rates, and modulatory gating**.[2][16] Neuroscience-inspired AI has succeeded by taking such algorithmic lessons rather than simulating every biological detail.[16] Likewise, letter-shape/orthographic features are a cheap data-axis probe for shared token structure, not a substitute for replay or separation.

## 9. Recommended immediate decision

1. **Pause new fast gate-LR/feature tweaks** — 5×/10× gate LR, explicit cos/L2 features, and in-batch negatives all produced `NON_SELECTIVE_DELTA_APPROX_0`, with gate BCE/InfoNCE at chance on the 300-step fast run.
2. **Run E1 (oracle-memory ceiling)** locally first; it is the cheapest way to identify whether the bottleneck is memory delivery/selectivity or the model's ability to use supplied memory.
3. If E1 is positive, **run E2** (separation/completion) before any full 140M/280M training; if E1 is negative, fix the objective/backbone before spending on replay or scale.
4. Keep frozen 8k dev v1/v2 and the two-test stats convention; no rental until a positive mechanism result justifies it.

## Sources

[1] https://pubmed.ncbi.nlm.nih.gov/7624455 — McClelland, McNaughton & O'Reilly (1995) Why there are complementary learning systems in the hippocampus and neocortex
[2] https://pubmed.ncbi.nlm.nih.gov/27315762 — Kumaran, Hassabis & McClelland (2016) What learning systems do intelligent agents need? Complementary learning systems theory updated
[3] https://doi.org/10.1037/a0033812 — McClelland (2013) Incorporating rapid neocortical learning of new schema-consistent information into CLS theory
[4] https://pubmed.ncbi.nlm.nih.gov/24198767 — Rolls (2013) The mechanisms for pattern completion and pattern separation in the hippocampus
[5] https://pubmed.ncbi.nlm.nih.gov/17303747 — Leutgeb et al. (2007) Pattern separation in the dentate gyrus and CA3 of the hippocampus
[6] https://pubmed.ncbi.nlm.nih.gov/8036517 — Wilson & McNaughton (1994) Reactivation of hippocampal ensemble memories during sleep
[7] https://pubmed.ncbi.nlm.nih.gov/26135716 — Buzsaki (2015) Hippocampal sharp wave-ripple: a cognitive biomarker for episodic memory and planning
[8] https://pubmed.ncbi.nlm.nih.gov/20046194 — Diekelmann & Born (2010) The memory function of sleep
[9] https://pubmed.ncbi.nlm.nih.gov/17412951 — Tse et al. (2007) Schemas and memory consolidation
[10] https://pubmed.ncbi.nlm.nih.gov/30349103 — Mattar & Daw (2018) Prioritized memory access explains planning and hippocampal replay
[11] https://pubmed.ncbi.nlm.nih.gov/18339943 — Mongillo, Barak & Tsodyks (2008) Synaptic theory of working memory
[12] https://pubmed.ncbi.nlm.nih.gov/26051384 — Stokes (2015) Activity-silent working memory in prefrontal cortex: a dynamic coding framework
[13] https://pubmed.ncbi.nlm.nih.gov/17011181 — Hasselmo (2006) The role of acetylcholine in learning and memory
[14] https://pubmed.ncbi.nlm.nih.gov/21170072 — Redondo & Morris (2011) Making memories last: the synaptic tagging and capture hypothesis
[15] https://pubmed.ncbi.nlm.nih.gov/27694992 — Benna & Fusi (2016) Computational principles of synaptic memory consolidation
[16] https://pubmed.ncbi.nlm.nih.gov/28728020 — Hassabis et al. (2017) Neuroscience-Inspired Artificial Intelligence
[17] https://pubmed.ncbi.nlm.nih.gov/31896692 — Josselyn & Tonegawa (2020) Memory engrams: recalling the past and imagining the future
