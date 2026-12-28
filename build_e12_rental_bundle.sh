#!/usr/bin/env bash
# build_e12_rental_bundle.sh — pack dist/e12_rental_bundle.tgz for rental_e12_run.sh
# (card t_6924547d; multi-fact binding/capacity repair for the selective memory-token
# interface at 2L/8k).  The bundle is self-contained for CODE + the frozen E12 plan + the
# frozen read-only E11 suites (the E12 evaluation taskbed) + the frozen E10 anchor plans/
# suites + the read-only E10/E10b/E10c/E11 reference artifacts: the E12 module + config +
# protocol + tests, the read-only parent files (p8, 2L, E8, E8b, E10, E10b, E10c, E11,
# memory_tokens, working_memory_memory_token_bank, general_semantics, train_cortex,
# stats_conventions + their configs/protocols/tests for the parent hash audit), frozen meta,
# the frozen E10 anchor plan/suites + plan_meta + leakage, the frozen E11 plan/suites +
# plan_meta + leakage, the E12 plan + plan_meta + leakage/audit/sanity, the read-only E10
# full/fast results JSONs + E10 fast reference evals/fact-evals (for paired fast refs), the
# read-only E8/E10b/E10c/E11 parent results, and the runners.
# The frozen text/ruler binaries (train.bin, val.bin, windows.json, episodes.npz,
# train_boundaries.json, general_semantics_8k_dev_tasks.jsonl) are NOT in this tgz: stage them
# from the read-only parent bundle dist/plastic_8k_2l.tgz (unpack it into the same root).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
OUT="dist/e12_rental_bundle.tgz"
mkdir -p dist
FILES=(
  plastic_8k.py plastic_8k_2l.py plastic_8k_2l_e8.py plastic_8k_2l_e8b.py plastic_8k_2l_e10.py
  plastic_8k_2l_e10b.py plastic_8k_2l_e10c.py plastic_8k_2l_e11.py plastic_8k_2l_e12.py
  memory_tokens.py working_memory_memory_token_bank.py general_semantics.py train_cortex.py
  stats_conventions.py
  configs/plastic_8k_2l.json configs/plastic_8k_2l_e8.json configs/plastic_8k_2l_e10.json
  configs/plastic_8k_2l_e10b.json configs/plastic_8k_2l_e10c.json configs/plastic_8k_2l_e11.json
  configs/plastic_8k_2l_e12.json
  plastic_8k_2l_protocol.md plastic_8k_2l_e8_protocol.md plastic_8k_2l_e8b_protocol.md
  plastic_8k_2l_e10_protocol.md plastic_8k_2l_e10b_protocol.md plastic_8k_2l_e10c_protocol.md
  plastic_8k_2l_e11_protocol.md plastic_8k_2l_e12_protocol.md
  tests/test_plastic_8k_2l_e10b.py tests/test_plastic_8k_2l_e10c.py tests/test_plastic_8k_2l_e11.py
  tests/test_plastic_8k_2l_e12.py
  local_plastic_8k_2l_e12_run.sh rental_e12_run.sh requirements-rental.txt
  local_plastic_8k_2l_e11_run.sh rental_e11_run.sh build_e11_rental_bundle.sh
  general_semantics_8k_dev_tasks.meta.json
  runs/plastic_8k_2l/leakage_2l.json
  plastic_8k_2l_e8_results_full.json
  plastic_8k_2l_e10_results_full.json plastic_8k_2l_e10_results_full.md plastic_8k_2l_e10_results_fast.json
  plastic_8k_2l_e10b_results_full.json plastic_8k_2l_e10b_results_full.md
  plastic_8k_2l_e10c_results_full.json plastic_8k_2l_e10c_results_full.md
  plastic_8k_2l_e10c_results_fast.json
  plastic_8k_2l_e11_results_full.json plastic_8k_2l_e11_results_full.md
  plastic_8k_2l_e11_results_fast.json plastic_8k_2l_e11_results_fast.md
  runs/plastic_8k_2l_e10/fast/evals/eval_e10-plain.json
  runs/plastic_8k_2l_e10/fast/evals/eval_e10-param-plain.json
  runs/plastic_8k_2l_e10/fast/fact_evals/fact_e10-plain_truncated.json
  runs/plastic_8k_2l_e10/fast/fact_evals/fact_e10-plain_note.json
  runs/plastic_8k_2l_e10/fast/fact_evals/fact_e10-param-plain_truncated.json
  runs/plastic_8k_2l_e10/earlyfact_plan_train.npz
  runs/plastic_8k_2l_e10/earlyfact_suite_val.jsonl
  runs/plastic_8k_2l_e10/earlyfact_suite_test.jsonl
  runs/plastic_8k_2l_e10/plan_meta.json
  runs/plastic_8k_2l_e10/leakage_e10.json
  runs/plastic_8k_2l_e11/e11_plan_train.npz
  runs/plastic_8k_2l_e11/e11_suite_axis1.jsonl
  runs/plastic_8k_2l_e11/e11_suite_axis2.jsonl
  runs/plastic_8k_2l_e11/e11_suite_axis3_gap.jsonl
  runs/plastic_8k_2l_e11/e11_suite_axis3_distract.jsonl
  runs/plastic_8k_2l_e11/e11_suite_axis4.jsonl
  runs/plastic_8k_2l_e11/plan_meta.json
  runs/plastic_8k_2l_e11/leakage_e11.json
  runs/plastic_8k_2l_e11/audit_2l_e11.json
  runs/plastic_8k_2l_e11/sanity.json
  runs/plastic_8k_2l_e12/e12_plan_train.npz
  runs/plastic_8k_2l_e12/plan_meta.json
  runs/plastic_8k_2l_e12/leakage_e12.json
  runs/plastic_8k_2l_e12/audit_2l_e12.json
  runs/plastic_8k_2l_e12/sanity.json
)
tar czf "$OUT" "${FILES[@]}"
ls -la "$OUT"
sha256sum "$OUT" | tee dist/e12_rental_bundle.sha256
