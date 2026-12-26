#!/usr/bin/env bash
# build_e8_rental_bundle.sh — pack dist/e8_rental_bundle.tgz for rental_e8_run.sh
# (card t_9baf70e6). The bundle is self-contained for CODE + read-only reference artifacts:
# the E8 module + config + protocol + tests, the 23 read-only parent files (p8, 2L, E2, E2c,
# E3, E3b, E3c, E3d, E4, E5, E6, E7, general_semantics.py, train_cortex.py, stats_conventions.py
# + their configs/protocols for the parent hash audit), frozen meta, the E8 audit/probe/sanity
# artifacts, the read-only old 2L lambda_ep=1.0 fast reference evals/vals + results (for the
# old-ref sha/value audit), the parent full-prefix leakage audit, and the rental runner.
# The frozen text/ruler binaries (train.bin, val.bin, windows.json, episodes.npz,
# general_semantics_8k_dev_tasks.jsonl) are NOT in this tgz: stage them from the read-only
# parent bundle dist/plastic_8k_2l.tgz (unpack it into the same root).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
OUT="dist/e8_rental_bundle.tgz"
mkdir -p dist
tar czf "$OUT" \
  plastic_8k.py plastic_8k_2l.py plastic_8k_2l_e2.py plastic_8k_2l_e2c.py \
  plastic_8k_2l_e3.py plastic_8k_2l_e3b.py plastic_8k_2l_e3c.py plastic_8k_2l_e3d.py \
  plastic_8k_2l_e4.py plastic_8k_2l_e5.py plastic_8k_2l_e6.py plastic_8k_2l_e7.py \
  plastic_8k_2l_e8.py pattern_separation_completion.py \
  general_semantics.py train_cortex.py stats_conventions.py \
  configs/plastic_8k_2l.json configs/plastic_8k_2l_e3.json configs/plastic_8k_2l_e3b.json \
  configs/plastic_8k_2l_e3c.json configs/plastic_8k_2l_e7.json configs/plastic_8k_2l_e8.json \
  plastic_8k_2l_protocol.md plastic_8k_2l_e3c_protocol.md plastic_8k_2l_e7_protocol.md \
  plastic_8k_2l_e8_protocol.md \
  tests/test_plastic_8k_2l_e8.py \
  rental_e8_run.sh requirements-rental.txt \
  general_semantics_8k_dev_tasks.meta.json \
  runs/plastic_8k_2l_e8/audit_2l_e8.json runs/plastic_8k_2l_e8/probe_e8.json \
  runs/plastic_8k_2l_e8/sanity.json \
  runs/plastic_8k_2l/leakage_2l.json \
  runs/plastic_8k_2l/fast/evals/eval_2l-p0.json runs/plastic_8k_2l/fast/evals/eval_2l-p1.json \
  runs/plastic_8k_2l/fast/val/val_2l-p0.json runs/plastic_8k_2l/fast/val/val_2l-p1.json \
  plastic_8k_2l_results_fast.json
ls -la "$OUT"
sha256sum "$OUT" | tee dist/e8_rental_bundle.sha256
