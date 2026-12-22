# Metal-stack build — 16k modern inference layer

## Architecture added
- **`metal_stack.py`**
  - `MetalCortex`: OwnCortex-compatible view over **one frozen 16k backbone** hosting a
    LoRA expert bank (`base`, `sleep`, `task`) — no second 33.7M model copy.
  - `MetalRouter`: MLP over 12 prompt features + optional normalized cortex state vector
    (`state_vector`), save/load, `route(prompt) -> {kind, expert, task_prob}`.
  - `MetalStack`: loads the merged 10× root (gist + exact + span + v2 gate), routes each
    prompt to task/prose expert, and runs `generate()` with span/gated memory.
- **`lora_bank.py`** — fixed v2 module resolution: adapters targeting
  `qkv`, `o_proj`, `mlp.fc1`, `mlp.fc2` are now all wrapped (previously v2 blocks only got
  `qkv`, which silently crippled the task expert). Supports arbitrary adapter target names.
- **`train_metal_router.py`** — trains feature-only vs hybrid (features + cortex state) router
  on task prompts + val prose (including digit-bearing hard negatives); saves `runs/metal_16k/router.pt`
  (74.5 KB) and `metal_router_results.json`.
- **`eval_metal_stack.py`** — real end-to-end eval: routing accuracy, expert switch, task suite
  (MCQ + arith_open), span recall, generation, VRAM; writes `metal_stack_results.json`.
- **`tests/test_metal_stack.py`** — router fit/save/load/route + v2 nested LoRA wrapping tests.

## Results
| Metric | Result |
|---|---|
| Router heldout accuracy (302 prompts) | **1.000** (hard-negative subset **1.000**); feature-only 0.9967, hard 0.50 |
| Router size / latency | 74.5 KB; ~26 ms/route including cortex-state extraction (~0.29 ms MLP only) |
| Stack load | 4.86 s total (cortex bank ~; brain load 1.81 s) |
| Memory channels | 160,864 gist eps / 40 docs; 318,680 exact rows; span 40 docs/318,720 tok; gate v2 margin38 |
| Task suite (task expert vs base) | sort_numbers MCQ **.8667 vs .7333**; arith_mcq **.2667 vs .20**; arith_open (n=8) greedy **.50**, pass@4 **.50** |
| Span path | 80/80 exact, 0 ambiguous, ~18 qps |
| Generation | 11/11 OK, 0 errors; stored prose span hits p50 0.026 s, full generation max 0.796 s |
| VRAM peak | 697.4 MB allocated / 1101.0 MB reserved (4 GB card) |
| Tests | 77/77 passing (`test_phase0*`, `test_span_store`, `test_metal_stack`) |

## Known limits / next
- Router is trained on synthetic task vs val prose; broader domain/ambiguous prompts need
  more data (and the hard subset is small).
- Metal stack is a standalone module + eval; default `chat.py` still loads sleep cortex and
  a separate task cortex. Wiring chat to `MetalStack` would remove the second backbone load
  and use the learned router (next integration step).
- Task expert improvements are modest for arith_mcq; retention-SFT issues remain separate.
- The router artifact `runs/metal_16k/router.pt` is gitignored; regenerate with
  `python3.13 train_metal_router.py` (51 s).
