#!/usr/bin/env bash
# build_e10_rental_bundle.sh — pack dist/e10_rental_bundle.tgz for rental_e10_run.sh
# (card t_5651a6d6). The bundle is self-contained for CODE + frozen E10 plan/suites +
# read-only reference artifacts: the E10 module + config + protocol + tests, the read-only
# parent files (p8, 2L, E8, E8b, memory_tokens, working_memory_memory_token_bank,
# general_semantics, train_cortex, stats_conventions + their configs/protocols for the parent
# hash audit), frozen meta, the E10 plan/suites + audit/leakage/sanity artifacts, the read-only
# E8 reference evals/results (fast e8-p0-obj001 eval rows + E8 fast/full results JSONs), the
# parent leakage audit, and the rental/local runners.
# The frozen text/ruler binaries (train.bin, val.bin, windows.json, episodes.npz,
# train_boundaries.json, general_semantics_8k_dev_tasks.jsonl) are NOT in this tgz: stage them
# from the read-only parent bundle dist/plastic_8k_2l.tgz (unpack it into the same root).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
OUT="dist/e10_rental_bundle.tgz"
mkdir -p dist
FILES=(
  plastic_8k.py plastic_8k_2l.py plastic_8k_2l_e8.py plastic_8k_2l_e8b.py
  memory_tokens.py working_memory_memory_token_bank.py plastic_8k_2l_e10.py
  general_semantics.py train_cortex.py stats_conventions.py
  configs/plastic_8k_2l.json configs/plastic_8k_2l_e8.json configs/plastic_8k_2l_e10.json
  plastic_8k_2l_protocol.md plastic_8k_2l_e8_protocol.md plastic_8k_2l_e8b_protocol.md
  plastic_8k_2l_e10_protocol.md
  tests/test_plastic_8k_2l_e10.py
  rental_e10_run.sh local_plastic_8k_2l_e10_run.sh requirements-rental.txt
  general_semantics_8k_dev_tasks.meta.json
  runs/plastic_8k_2l/leakage_2l.json
  runs/plastic_8k_2l_e8/fast/evals/eval_e8-p0-obj001.json
  plastic_8k_2l_e8_results_fast.json plastic_8k_2l_e8_results_full.json
  runs/plastic_8k_2l_e10/earlyfact_plan_train.npz
  runs/plastic_8k_2l_e10/earlyfact_suite_val.jsonl
  runs/plastic_8k_2l_e10/earlyfact_suite_test.jsonl
  runs/plastic_8k_2l_e10/plan_meta.json
  runs/plastic_8k_2l_e10/leakage_e10.json
  runs/plastic_8k_2l_e10/audit_2l_e10.json
  runs/plastic_8k_2l_e10/sanity.json
)
tar czf "$OUT" "${FILES[@]}"
ls -la "$OUT"
sha256sum "$OUT" | tee dist/e10_rental_bundle.sha256
