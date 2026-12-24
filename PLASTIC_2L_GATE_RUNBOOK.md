# PLASTIC 2L GATE RUNBOOK — gate-selectivity fast rerun on the 2L p1 arm (card `t_a1582744`)

Extends the frozen 2-layer minimal-cortex 8k pilot (`plastic_8k_2l.py`, card `t_247094ac`)
**without modifying any old arm**. Pre-registered protocol: `plastic_8k_2l_gate_protocol.md`
(+ `plastic_8k_2l_protocol.md`, `plastic_8k_protocol.md`). Config mirror:
`configs/plastic_8k_2l_gate.json`. Local build / tests / smoke / fast-budget runs only — no
rental, no full/mid runs, no push, frozen 8k dev ruler v1 unchanged.

## What is new

| module | role |
|---|---|
| `plastic_8k_2l_gate.py` | `GateFeatureLayer` (key-memory cos/L2/cos gate features, boosted gate group), `TwoLLMGate` (same skeleton/init stream as `2l-p1`), negatives + auxiliary gate BCE / InfoNCE, train/val/eval/smoke/leakage/summarize/layout |
| `posthoc_gate_selectivity_2l_gate.py` | post-hoc gate selectivity on `recall_far` (true / wrong_book / shuffled / random_ids) for the parent `2l-p1` and the 3 new arms, 29-book cluster bootstrap CIs |
| `local_2l_gate_fast_run.sh` | local chunked fast-budget runner (waits for the live mid job, ≤150 s chunks with `--resume`, val/eval/plugs/summarize/gate-selectivity) |
| `tests/test_plastic_8k_2l_gate.py` | 23 CPU tests |

## Arms (fast budget 300 × 4,096 = 1,228,800 tokens, seed 20261224, identical data/order)

| arm | gate features | wrong-book/shuffled negatives + aux loss | gate group lr | params | FLOPs/token |
|---|---|---|---|---|---|
| `2l-p1` (baseline, parent, unchanged) | no | no | 1× | 7,574,800 | 16.25M |
| `p1_gate5x` | yes | yes (λ_bce 1.0, λ_nce 0.5, τ 1.0) | 5× (wd 0, warmup 0) | 7,574,816 | 16.58M (+2.0 %) |
| `p1_gate10x` | yes | yes | 10× (wd 0, warmup 0) | 7,574,816 | 16.58M |
| `p1_gate5x_noneg` | yes | **no** | 5× (wd 0, warmup 0) | 7,574,816 | 16.58M |

Gate group = ONLY `gate_w` (H,3) and `gate_b` (H,) of every gate-feature layer; rest of the
model keeps base lr 5e-4, wd 0.1, warmup 30, global grad clip 1.0.

## Commands (local, RTX 3050 4 GB)

```
# 0) CPU: tests + negative-stream leakage audit (fast + full prefixes, 16-token shingles vs 29 dev books)
python3.13 -m unittest tests.test_plastic_8k_2l_gate -q
python3.13 plastic_8k_2l_gate.py leakage            # -> runs/plastic_8k_2l_gate/leakage_gate_negatives.json
python3.13 plastic_8k_2l_gate.py layout

# 1) GPU: 2-step smoke (params/VRAM/steady step s)
python3.13 plastic_8k_2l_gate.py smoke --steps 2    # -> runs/plastic_8k_2l_gate/smoke/smoke_*.json

# 2) GPU: chunked fast-budget runs (waits for the live mid job first; resumable)
bash local_2l_gate_fast_run.sh
#   or one arm at a time, repeat until train.json says "completed": true
python3.13 plastic_8k_2l_gate.py train --arm p1_gate5x --budget fast --resume --max-seconds 150

# 3) manual stages after training
python3.13 plastic_8k_2l_gate.py val --arm p1_gate5x --budget fast
python3.13 plastic_8k_2l_gate.py eval --arm p1_gate5x --budget fast
for plug in stateoff gateoff gate1 randomwrite; do
  python3.13 plastic_8k_2l_gate.py eval --arm p1_gate5x --budget fast --plug $plug
done
python3.13 plastic_8k_2l_gate.py summarize --budget fast   # -> plastic_8k_2l_gate_results_fast.{json,md}
python3.13 posthoc_gate_selectivity_2l_gate.py --budget fast --arms 2l-p1 p1_gate5x p1_gate10x p1_gate5x_noneg
```

Artifacts (gitignored) under `runs/plastic_8k_2l_gate/`: `fast/<arm>/{ckpt.pt,train.json,
train_log.jsonl,run_meta.json}`, `fast/val/val_<arm>.json`, `fast/evals/eval_<arm>[_plug_*].json`,
`smoke/`, `gate_selectivity/gate_selectivity_2l_gate_fast_<arm>.json`, `leakage_gate_negatives.json`,
`fast_run.log`.

## Resume / chunking note

`train` writes `ckpt.pt` at every chunk exit (even when incomplete) with model + optimizer +
state (including the history). `--resume` restores all of it; data order is a pure function of
the step index and the shuffle RNG is seeded per (step, slot), so a resumed run is **bitwise
equivalent** to an uninterrupted one (covered by a CPU unit test). The runner loops
`--max-seconds 150 --resume` until `train.json` reports `"completed": true`.

## Results and success criterion

See `plastic_8k_2l_gate_results_fast.md` (tables: mechanism-only verdict, gate-selectivity
η per layer/head with Δ and 29-book CIs, params/FLOPs/timings/VRAM, frozen-ruler summaries,
plugs, training gate curves) and the gate-selectivity JSONs. Success is **mechanism-only**:
non-saturated gates AND per-head η(true) > η(wrong_book) and η(true) > η(shuffled) with 95 %
book-cluster CI lower bound > 0. Accuracy at the fast budget is expected at floor — **not
semantic evidence** (`FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE`); an honest negative is accepted.

## What was NOT done (this card)

No old-arm math or parent module change; no full/mid-budget training; no rental; no push of
these commits; no docs/website edits; frozen v1/v2 suites and the v2 task file untouched;
subagents not used.
