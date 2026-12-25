#!/usr/bin/env bash
# build_e7_rental_bundle.sh — pack dist/e7_rental_bundle.tgz for rental_e7_run.sh
# (card t_ddb5987a). Bundle is self-contained: E7 module + read-only parents (p8, 2L, E2, E2c,
# E3, E3b, E3c, E3d, E4, E5, E6) + their configs/protocols (for the parent hash audit) + config /
# protocol / tests of E7 + audit artifacts + frozen meta (read-only sha check) + runner.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
OUT="dist/e7_rental_bundle.tgz"
mkdir -p dist
tar czf "$OUT" \
  plastic_8k.py plastic_8k_2l.py plastic_8k_2l_e2.py plastic_8k_2l_e2c.py \
  plastic_8k_2l_e3.py plastic_8k_2l_e3b.py plastic_8k_2l_e3c.py plastic_8k_2l_e3d.py \
  plastic_8k_2l_e4.py plastic_8k_2l_e5.py plastic_8k_2l_e6.py plastic_8k_2l_e7.py \
  general_semantics.py train_cortex.py pattern_separation_completion.py stats_conventions.py \
  configs/plastic_8k_2l_e7.json configs/plastic_8k_2l_e6.json configs/plastic_8k_2l_e5.json \
  configs/plastic_8k_2l_e4.json configs/plastic_8k_2l_e3d.json configs/plastic_8k_2l_e3c.json \
  configs/plastic_8k_2l_e3b.json configs/plastic_8k_2l_e3.json \
  plastic_8k_2l_e7_protocol.md plastic_8k_2l_e6_protocol.md plastic_8k_2l_e5_protocol.md \
  plastic_8k_2l_e3d_protocol.md plastic_8k_2l_e3c_protocol.md plastic_8k_2l_e3b_protocol.md \
  engram_replay_consolidation_protocol.md \
  tests/test_plastic_8k_2l_e7.py \
  rental_e7_run.sh requirements-rental.txt \
  general_semantics_8k_dev_tasks.meta.json \
  runs/plastic_8k_2l_e7/audit_2l_e7.json runs/plastic_8k_2l_e7/probe_e7.json \
  runs/plastic_8k_2l_e7/sanity.json
ls -la "$OUT"
sha256sum "$OUT" | tee dist/e7_rental_bundle.sha256
