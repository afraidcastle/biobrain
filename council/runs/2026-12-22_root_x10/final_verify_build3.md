# BUILD3 Final Verification (lean verifier, 2026-12-22)

Method: read allowed docs + targeted source, py3.13 CPU probes, reran artifact check/tests. No source edits.

## PASS/FAIL

### V1 Storage — PASS (4.5/5)
- `protected_artifact_reason`: root legacy `episodic_memory*.pt` -> None; `cortex_v2/episodic_memory_*.pt`/manifest/gate -> protected; `cortex_v2/user_memory|session` -> None; configs/qa_set/*_results.json protected.
- Dense->SDR same-path refusal (`_migrated_from_dense`, `_source_path`, `allow_migration_overwrite`) in `OwnBrain.save`/`EpisodicMemory.save`; test passes.
- `exact_overlap_min` recomputed after effective `sdr_k` (k=8 over stored k=4 -> 4). `PrototypeMemory.load` via kind dispatch; `vals` guarded by `hasattr`; test passes.

### V2 Gate — PASS (4.4/5)
- Live `validate_gate_artifact` on v2 json vs recomputed store digest: valid, `problems=[]`, digest match, `validated`, `length_conditioned`, `margin38`, float64, bin budgets `{<8:.15, 8-16:.20, others:.25}`; 10/10 acceptance true.
- Real bins: `<8` 157/.2994, `8-16` 346/.6214, `16-32` 259/.9189, `32-64` 34/1.0, `64+` 4/1.0. Independent FPR 360 prompts/9 books .2167, `<8` .2159, max book .30. Fixed-64: 40/40, TPR 1.0, FPR .025.
- Validator rejects book-keyed bins (`pg12`) and field skeleton; residual: empty `{}` bin maps accepted.
- `eval_x10.load_gate` refuses both legacy gates by default; default `--gate` is v2; `--allow-legacy-gate` explicit. `chat.py` reads v2 schema/feature/thresholds, legacy stale label. `verifier.py`: shared `prompt_ids`, prompt-length gate, exact one-hot + `exact_used`.
- Raw exact aligned: on=39/48 exact_used, off=0, same 48/48; aligned base 42/48 (.875).

### V3 Eval Honesty — PASS (4.3/5)
- Tasks 608: stream_clean 280, unseen 180, lora_trained 40, train_flag 60, aligned 48; memory_book only stream_clean+aligned.
- Non-aligned: answer-word-in-prompt 0; candidates lowercase/no caps/gold present/4-way; index balanced 140 each. Aligned: whole-word gold, token-exact, gold in candidates all 48/48.
- Recompute vs `think_tasks_v1.jsonl` (185 prompts, 1043 8-gram shingles): near 0, exact 0. Token-exact stream_clean 53/280, target-follows 35/280 (all 112/93). 560 unique sentence clusters. Mean gold/distractor len diff 0.0.
- 12 raw answer-in-prompt hits are aligned next-token common words; zero in cloze-MC.
- QA 10x in scratch `build2/`: 207 items (167 pos/40 neg, 9 unseen neg books); lexical 200/207 96.6%, pos 161/167, doc_id_ok 161/167, neg abstain 39/40, provenance present. Eval JSONs: mem base=gated 158/280 .5643 (used 198, changed 11, flips 3/3), unseen 92->93 (used 37, flip +1), ungated 158, LOBO 156 .5571, 1x 158; 1x cloze 31->35/96 (used 73 changed 10), ungated 34. Matches BUILD3.

### V4 Integration — PASS (4.4/5)
- Reran `_v4_artifact_check.py`: non-source changed `[]`, stray sidecars `[]`, 8 source files changed. QA baselines untouched.
- R1: `scale_memory_x10.do_read` (`replace_doc=repairing`, `accept_mixed_generation=not manifest_trusted`); tests pass.
- `X10_FLIP_CHECKLIST.md` present (2,584 B, 8 gates incl. feature/thresholds, digest, rollback).

## Tests
`python3.13 -m unittest discover -s tests -p 'test_phase0*.py' -q` -> 59 OK (1.69s). Use `%LOCALAPPDATA%/Python/bin/python3.13` (plain `python` is 3.14, no numpy).

## New blockers
None. Residuals (non-blocking):
1. Strict validator accepts `{}` bin maps; real artifact populated.
2. QA 10x outputs only in scratch `build2/`, not copied to council dir.
3. Declared open: aligned base .875 > target; raw exact 39/48; 1x gate bytes stale (docs 14/15); v2 gate unwired (chat .5208, x10 .5607); 2nd holdout seed not run; QA 10x lexical-only; token-exact 53/280; real `do_read` chunk not rerun; no memory benefit (mem p=1.0, unseen +1 p=1.0).
## COUNCIL score (0-5)
V1 4.5 | V2 4.4 | V3 4.3 | V4 4.4 | **Mean 4.40**. Veto list: **none open** (prior vetoes closed; residuals non-veto).

## Verdict
**Merge-ready: YES** for BUILD3 code/tasks/gate-v2 artifact/checklist — claims real, 59/59 tests, artifacts immutable. No memory-benefit claim or chat/store flip yet.
