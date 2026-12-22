# BUILD3 — Council FIX BUILD 3 (working tree only; no commit/push)

## Files changed (uncommitted)
- **V1**: `live.py` root legacy `episodic_memory*.pt` allowed (cortex_v2/ benchmark still protected); `cortex_v2.py` dense→SDR same-path save refused (`allow_migration_overwrite`), `exact_overlap_min` recomputed after effective `sdr_k`/exact load, PrototypeMemory load guarded, `sdr_k=None` sentinel, docs `rows`, cap-origin preserved; `scale_memory_x10.py` stale-manifest repair save re-bless (R1).
- **V2**: `gate_v2.py` length bins, budget-0 non-degenerate, strict validator rejects skeleton/book-keyed `tpr_by_len_bin`; `eval_x10_gate.py` length-conditioned bin budgets (`<8 .15, 8-16 .20, others .25`), real `tpr_by_len_bin`, 9-book independent FPR, fixed-64 stress, acceptance; `eval_x10.py` default v2 gate/refuses legacy, `--exact-store`, `verdict` + budget/status/digest/CI/MDE/provenance; `chat.py` v2 gate loader (feature/thresholds/digest, legacy stale label); `verifier.py` exact one-hot + `exact_used`, prompt_len gate, `propose_verify` shared `prompt_ids` (R2); README horizon/collision docs + tests.
- **V3**: `build_eval_x10.py` rejects answer-in-prompt, near-legacy, case cues, token-length mismatch; one target/sentence; token-exact reporting; aligned whole-word/word-boundary control; `eval_qa_set.py` doc_id check+provenance; `build_qa_set.py` `--store/--all-store-docs/--neg-books`; `eval_x10.py` verdict/provenance; `provenance.py` R3 content-digest key; `X10_FLIP_CHECKLIST.md` (R5); README/PROJECT_INDEX labels (R4); 9 new tests (59 total).

## Key results
```text
unittest: Ran 59 tests OK (1.6s)
_v4_artifact_check: changed non-source artifacts [] ; stray sidecars []
_v4_docs_check: 14/15 (only frozen 1x gate bytes 1,135,555 vs 1,135,491; untouched)
QA/retrieval: 30/30, 163/163, 164/164, paraphrase 10/16
1x cloze: base 31/96 .3229 | gated 35/96 .3646 used 73 changed 10 | ungated 34/96
Gate v2: validate True/ok; budget_status=validated; length_conditioned
  holdout FPR .1633, TPR .6725, AUC .80087; independent 9-book FPR .2167;
  independent <8 .2159; fixed-64 stress 40/40 TPR 1.0 FPR .025;
  tpr bins {'<8':157/.2994,'8-16':346/.6214,'16-32':259/.9189,'32-64':34/1.0,'64+':4/1.0};
  1x active gate still stale; x10 active gate .5607 untouched
Tasks v3: 280/180/48/40/60; text in-prefix 280/280; token-exact 53/280;
  target follows 35/280; legacy exact 0; near 0; answer-in-prompt 0;
  case-cue 0; sentence clusters 560; gold token-len diff 0.0; aligned whole-word 48/48
Eval (v2 gate): mem 280 base 158/280 .5643 | gated 158/280 .5643 used 198
  changed 11 flips +3/-3 p=1.0 CI [-.0143,.0143]; ungated 158; LOBO 156 .5571 p=.5; 1x 158
  unseen 180 base 92/180 .5111 | gated 93/180 .5167 used 37 flips +1/-0 p=1.0 CI [0,.0167]
  aligned 48 base 42/48 .875 | gated 48/48 | exact raw on 39/48, off 0; same accuracy
QA 10x small (40 docs, entity/cloze 1/doc, 9 unseen neg books): 200/207 96.6%,
  pos 161/167, doc_id matched, lexical only, provenance present
```
**No memory-benefit claim**: gated−base CI includes 0, p=1.0 (mem); unseen +1 task p=1.0.

## Resolved / remaining
- Resolved: V1 N1–N4 (+N5–N7); V2 length-bin validated artifact, true TPR-by-bin, 9-book FPR, fixed-64 stress, raw exact aligned, eval budget/digest, skeleton rejection, chat v2 loader, horizon tests/docs; V3 task validity fixes, QA 10× doc_id, honest default gate, provenance/verdict; V4 R1–R5.
- Remaining: aligned base .875 still >V3 .25–.40 target; raw exact 39/48 (SDR collisions); active 1× gate bytes stale (frozen, docs 14/15); v2 gate validated but not wired (chat remains legacy .5208, x10 .5607 untouched); second holdout seed not run; QA 10× small lexical only; token-exact prefix 53/280; real raw `do_read` chunk not rerun (mock repair/stale tests pass); SpanStore absent.
