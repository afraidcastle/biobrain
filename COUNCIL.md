# BioBrain Engineering Council

A structured multi-agent review-and-build loop. Agents propose, **build on each other's
proposals**, and **score each other's work** against a shared rubric to expose edge cases
before code is merged.

## When to use
Use for root/architecture upgrades, risky changes to memory readout/gates, or any task
where hidden edge cases matter more than speed.

## Council roles
1. **Systems Architect** — owns the plan, interfaces, invariants, compatibility.
2. **Domain Scientist** — gate calibration, retrieval/recall math, statistical validity.
3. **Memory/Runtime Engineer** — storage format, scale, save/load, GPU/CPU limits.
4. **Adversarial Reviewer** — tries to break proposals and code; hunts edge cases and
   regression vectors.
5. **Integrator/Chair (Hermes parent)** — passes artifacts between agents, verifies claims
   with real commands, commits only after tests pass.

Small councils may combine roles; keep at least three distinct agents so proposals and
reviews are independent.

## Protocol (repeat per round)
1. **Brief** — write a self-contained `BRIEF.md`: repo path, goal, constraints, current
   results, required artifacts, rubric.
2. **Round 1 — Proposals (parallel):** each agent reads the repo and writes
   `round1_<role>.md` with proposal, API/invariants, edge cases, test plan.
3. **Round 2 — Cross-review & scores:** pass all Round 1 proposals to each agent (use
   `delegate_task` `action=continue` when resuming the same agent). Each agent must:
   - summarize what it builds on from the other proposals
   - critique/score every proposal (including its own) with evidence
   - add at least 3 edge cases the others missed
   Write `round2_<role>.md` and a machine-readable score table.
4. **Consensus** — Chair merges the highest-scoring compatible proposals, records rejected
   ideas and blockers, writes `DECISIONS.md`.
5. **Build** — one **builder** agent at a time edits code (never parallel edits to the same
   files). Builder writes `BUILD.md` with files changed, commands run, raw outputs.
6. **Adversarial verification** — a different reviewer agent runs independent probes,
   tries to falsify builder claims, writes `VERIFY.md` with pass/fail per test and score.
7. **Score & gate** — all reviewers score the built artifact. Any correctness blocker or
   failed invariant blocks merge; Chair fixes or sends back to builder, then re-scores.

## Scoring rubric (0–5 each)
| Dimension | What earns a high score |
|---|---|
| Correctness | Invariants hold on real commands; no hand-waving |
| Edge-case coverage | Explicit tests for boundaries, empty/1-item stores, scale, save/load, CPU/GPU |
| Regression safety | Existing evals/benchmarks still pass; old stores/checkpoints compatible |
| Performance & footprint | Measured time/memory; stays within 3-min local GPU cap and byte budget |
| Maintainability | Small clear API, docs, reversible changes, reproducible scripts |

Record: `{"role": "...", "scores": {"<proposal>": {dim: 0-5}}, "vetoes": [...], "evidence": [...]}`.
Pass threshold: weighted average ≥ 4.0 and zero unresolved vetoes.

## Evidence rules
- Agent summaries are self-reports. The Chair must verify external effects and tests with
  its own tool calls before claiming success.
- Every claim cites a file path + line or a command and its output.
- Prefer read-only probes in proposal rounds; only the designated builder writes code.
- Never trust credentials; redact endpoints/keys.

## Edge-case checklist for memory-root work
- Store sizes: 0, 1, small, 1×, 10×; gate ROC/false-use vs N; threshold saturation.
- Exact recall: prefix lengths at boundaries, >256 context truncation, gap blocks.
- Save/load: primary + exact channels persisted, docs metadata aligned, key_mode/sdr_k.
- Pruning: per-doc rounding, last short block, class/document imbalance.
- Device: CPU fallback, 4 GB CUDA OOM, tensor dtype/device, empty store.
- Integration: chat smoke, `/own` commands, QA sets and lexical baseline unchanged.
- Reproducibility: deterministic seeds, config path, chunk resume, old artifacts untouched.

## Artifacts
`council/runs/<run_id>/BRIEF.md`, `round1_*.md`, `round2_*.md`, `DECISIONS.md`,
`BUILD.md`, `VERIFY.md`, `SCORES.json`.
