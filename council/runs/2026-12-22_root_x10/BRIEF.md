# Council Brief — 10× Memory Root Upgrade

**Repo:** `C:\Users\User\OneDrive\Desktop\Experiment` (Windows, bash tools, use `python3.13`, keep local GPU work under 3 minutes; 4 GB RTX 3050).

**Current root state (P47–P49):**
- Active 1× root: GELU 16k cortex (`runs/abl_16k_fullkv_gelu_full/best.pt` + `sleep_lora.pt`), SDR episodic stores in `cortex_v2/`.
- 1×: raw `episodic_memory_16k_sleepraw.pt` 31,868 eps / 2.23 MB; surprise-50 gist `episodic_memory_16k_compressed.pt` 15,936 eps / 1.136 MB; gate `memory_gate_16k_compressed.json` threshold .5208 (top1 feature, TPR85: pos_med .578 vs neg .522, AUC .784, val_use .55).
- 10×: 40 books (`configs/memory_x10_books.json`), raw `episodic_memory_16k_x10_raw.pt` 318,680 eps / 22.32 MB; compressed `episodic_memory_16k_x10_compressed.11.44 MB` 160,864 eps; gate .5607 (pos .631 vs neg .591, AUC .630, val_use .895 at TPR85). `scale_memory_x10.py` builds in chunks.
- Dual-channel `OwnBrain`: primary gist + optional `exact_memory_path` raw exact channel; exact sharp recall fixed (16/16 exact on stored prefix, random exact 1/64→16/64 at 1×; 10× dual exact works). Gated cloze: 1× 36.5%, 10× 35.4%.
- Known root gaps: gate saturation with store size; recall beyond 256-token context truncates/misaligns RoPE; `OwnBrain.save()` persists only primary channel; raw reads write both channels but exact channel isn't saved; 4 GB CUDA OOM warning at 10×; margin gate (top1 − mean(top3..8)) gives x10 AUC .678, val_use .60 at TPR85; threshold .08 cuts memory use 95→58 with same cloze 35.4%.

**Goal for this council:** produce a concrete, low-risk upgrade plan (and implementation-ready design)for the next root upgrade: scale-aware gating, context-stable recall/span semantics, dual-channel persistence, and adversarial edge-case tests. Build on each other's proposals and score them honestly.

**Constraints:** do not edit code in round 1 (proposal round). Use read-only inspection/commands; write your proposal to `council/runs/2026-12-22_root_x10/round1_<role>.md`. Keep claims evidence-backed (file/line or command output). Preserve 1× QA/lexical benchmarks and chat behavior.

**Required in each round 1 proposal:**
1. Proposal summary + exact API/behavior changes.
2. Invariants and compatibility constraints.
3. At least 8 edge cases with concrete test approach.
4. Risks/unknowns and what evidence would change your mind.
