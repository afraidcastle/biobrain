# Bridge build — learned biology -> metal memory readout

## What was added
- `bridge_readout.py`: 18-feature bridge vector at the prompt boundary from both halves —
  gate-v2 score/margin, SDR gist max-sim/margin/entropy/agreement, exact-hit/sim,
  span-hit/ambiguity/match-fraction, base entropy/margin/top-1, router task prob.
  `BridgeGate` (18->24->1 MLP) predicts whether gist memory helps; `bridge_decide`
  policy = **bridge probability ≥ threshold AND gate-v2 fire**, with adaptive
  `alpha = 0.8 * prob`; helper `mix_probs`/`nll_of`.
- `train_memory_bridge.py`: builds 360 examples from real 10x store (160 stored-aligned,
  80 stored-midblock, 120 unseen-val), computes base/gist NLL labels, trains/evaluates
  bridge gate, saves `runs/metal_16k/bridge_gate.pt` (5.6 KB) + `memory_bridge_results.json`.
- `metal_stack.py`: loads the bridge gate; `MetalStack.generate()` uses the learned bridge
  policy (`use_bridge=True` default; task expert path disables gist memory; span/exact
  still take precedence) and returns the bridge decision in its route info.

## Results (heldout 20% split, 72 examples; 360 total)
| Policy | NLL | ΔNLL vs base | Top-1 acc | Used rate | Unseen-val ΔNLL / used |
|---|---:|---:|---:|---:|---:|
| base | 3.8023 | 0.0000 | .3194 | 0.0% | 0 / 0% |
| fixed alpha .4 | 2.4265 | −1.3758 | .6250 | 100% | **+0.3562** / 100% |
| gate v2 + alpha .4 | 2.3077 | −1.4946 | .6389 | 66.7% | 0 / 0% |
| **bridge ∧ gate v2 (adaptive)** | **1.9628** | **−1.8395** | **.6528** | 38.9% | **0 / 0%** |

- Bridge classifier: test accuracy **.8889**, AUC **.9237**, threshold .45, alpha_max .8.
- Stored aligned under bridge∧gate: ΔNLL **−3.2689**, acc .9062, used .6875;
  stored midblock: ΔNLL −1.7403, used .375; unseen val: **0 harm** (gate veto).
- Compared with gate v2 alone: better NLL (−1.84 vs −1.49), accuracy .653 vs .639,
  and same zero unseen-val harm.

## Honest notes
- Training/heldout examples come from stored 10x prefixes + val; the bridge improves
  memory readout on stored/in-prefix prompts, **not** the corrected 10× cloze null result
  (which remains null: no general semantic gain yet).
- Bridge gate artifact is gitignored (`runs/metal_16k/`), regenerate with
  `python3.13 train_memory_bridge.py` (~30 s).
- Default `chat.py` does not yet instantiate `MetalStack`; wiring the metal stack + bridge
  into chat is the next integration step.
