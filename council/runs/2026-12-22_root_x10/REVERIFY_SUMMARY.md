# BUILD2 Re-verification Summary (Chair)

## Scores
| Verifier | Score | Veto status |
|---|---:|---|
| V4 Integration/UX/Runtime | **4.30** | 8 resolved, 1 partial (frozen 1× gate bytes), 0 open |
| V1 Storage/Serialization | **4.10** | all 8 prior vetoes lifted; 1 new conditional veto N1 |
| V2 Gate/Recall/Math | **3.88** | 4/6 lifted; V2-V2, V2-V4 open |
| V3 Eval Honesty/Statistics | **3.40** | 1 resolved, V3-V1–V6 open/partial |
| **Consensus mean** | **3.92** | **not merge-ready** |

## Confirmed resolved
- Capacity/no silent truncation; atomic multi-channel save/load; manifest-first validation; empty SDR; sdr_k authority; cache/legacy migration; prune exact budget; keys_shape; session isolation/protected benchmark; 8k fallback exact; optimizer released; VRAM 1,289 MB.
- Gate quantile tie safety, provenance digest, exact_thresh/tie rules, freeze-once gate, verifier symmetry (1× cloze .3646 / used 73 unchanged).
- Tests 50/50, QA baselines unchanged (30/30, 163/163, holdout/unseen 163/164, paraphrase 10/16).

## Corrected 10× eval (V3 ran full slices in ~30–40s each)
- `stream_clean` 280: base **77/280 (27.5%)**, gated **81/280 (28.9%)** (+1.4pp, McNemar p=.289, CI [−0.36,+3.21]pp; fired 212, changed 13).
- Ungated 80/280; LOBO 74/280; 1× gated 79/280. **No measurable memory benefit yet** — fails +8pp bar.
- Aligned positive control invalid: golds punctuation/subword fragments, prompts cut mid-word (base 44/48=91.7%).
- Task defects: answer word in 10 prompts; 24 near-duplicate legacy prompts; 57 capitalization cues; all 280 mem tasks multi-token options; token-exact in-prefix only 53/280.

## Gate v2 (provisional)
- Point holdout FPR .27, TPR .7475, AUC .801 pass; but independent 9-val-book FPR .306 [.260,.355], 95% upper .314 > .30; `<8`-token FPR .4205 > .35; `tpr_by_len_bin` mislabeled as book ids.
- Not wired; default eval still legacy v1 .5607 (provenance flags stale).

## Remaining blockers for BUILD3
1. **V1:** N1 protected-path blocks legacy root user stores `episodic_memory.pt`/`episodic_memory_gpt2.pt`; N2 dense same-path overwrite; N3 `exact_overlap_min` pre-load default; N4 PrototypeMemory `vals` regression; docs rows partial.
2. **V2:** length-bin/independent-FPR gate acceptance + fixed-64 stress set; horizon/collision formulas & tests; attach raw exact channel to aligned eval (raw 48/48 vs gist 18/48); eval outputs budget/digest; validator skeleton; chat gate loader v2.
3. **V3:** fix aligned-control task fabrication; remove answer-in-prompt; dedupe near-duplicate legacy; neutralize case cues; token-exact in-prefix; QA 10×/doc_id; honest eval gate default; provenance; six open V3 vetoes.
4. **V4:** R1 stale manifest blocks `do_read` repair save; R2 `propose_verify` lacks shared `prompt_ids`; R3 file-sha vs content-digest provenance key; R4 label frozen gate bytes/legacy JSON; R5 x10 flip checklist.

## Honest read
Root is much safer and evaluations are now honest, but **the model is not measurably smarter yet**: corrected eval shows no significant memory gain, and the gate/span improvements are not wired. BUILD3 must close vetoes; only then consider switching chat/store or claiming gains.
