#!/usr/bin/env bash
# build_e10c_rental_bundle.sh — pack dist/e10c_rental_bundle.tgz for rental_e10c_run.sh
# (card t_1609c630; independent-seed replication at seed 20261225 of E10b card t_93285871).
# The bundle is self-contained for CODE + the frozen E10 early-fact plan/suites + the
# read-only E10/E8/E10b reference artifacts: the E10c module + config + protocol + tests,
# the read-only parent files (p8, 2L, E8, E8b, E10, E10b, memory_tokens,
# working_memory_memory_token_bank, general_semantics, train_cortex, stats_conventions +
# their configs/protocols/tests for the parent hash audit), frozen meta, the E10 plan/suites
# + audit/leakage/sanity artifacts, the read-only E10 full/fast results JSONs + E10 fast
# reference evals/fact-evals (for paired fast refs), the read-only E8 full results, the
# read-only E10b parent results/artifacts (replication parent, hash-pinned), the E10c
# leakage/audit/sanity artifacts, and the rental/local runners.
# The frozen text/ruler binaries (train.bin, val.bin, windows.json, episodes.npz,
# train_boundaries.json, general_semantics_8k_dev_tasks.jsonl) are NOT in this tgz: stage them
# from the read-only parent bundle dist/plastic_8k_2l.tgz (unpack it into the same root).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
OUT="dist/e10c_rental_bundle.tgz"
mkdir -p dist
FILES=(
  plastic_8k.py plastic_8k_2l.py plastic_8k_2l_e8.py plastic_8k_2l_e8b.py plastic_8k_2l_e10.py
  plastic_8k_2l_e10b.py plastic_8k_2l_e10c.py memory_tokens.py working_memory_memory_token_bank.py
  general_semantics.py train_cortex.py stats_conventions.py
  configs/plastic_8k_2l.json configs/plastic_8k_2l_e8.json configs/plastic_8k_2l_e10.json
  configs/plastic_8k_2l_e10b.json configs/plastic_8k_2l_e10c.json
  plastic_8k_2l_protocol.md plastic_8k_2l_e8_protocol.md plastic_8k_2l_e8b_protocol.md
  plastic_8k_2l_e10_protocol.md plastic_8k_2l_e10b_protocol.md plastic_8k_2l_e10c_protocol.md
  tests/test_plastic_8k_2l_e10b.py tests/test_plastic_8k_2l_e10c.py
  rental_e10c_run.sh local_plastic_8k_2l_e10c_run.sh requirements-rental.txt
  local_plastic_8k_2l_e10b_run.sh rental_e10b_run.sh build_e10b_rental_bundle.sh
  general_semantics_8k_dev_tasks.meta.json
  runs/plastic_8k_2l/leakage_2l.json
  plastic_8k_2l_e8_results_full.json
  plastic_8k_2l_e10_results_full.json plastic_8k_2l_e10_results_full.md plastic_8k_2l_e10_results_fast.json
  plastic_8k_2l_e10b_results_full.json plastic_8k_2l_e10b_results_full.md
  plastic_8k_2l_e10b_results_fast.json plastic_8k_2l_e10b_results_fast.md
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
  runs/plastic_8k_2l_e10b/leakage_e10b.json
  runs/plastic_8k_2l_e10b/audit_2l_e10b.json
  runs/plastic_8k_2l_e10b/sanity.json
  runs/plastic_8k_2l_e10c/leakage_e10c.json
  runs/plastic_8k_2l_e10c/audit_2l_e10c.json
  runs/plastic_8k_2l_e10c/sanity.json
)
tar czf "$OUT" "${FILES[@]}"
ls -la "$OUT"
sha256sum "$OUT" | tee dist/e10c_rental_bundle.sha256
