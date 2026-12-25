#!/usr/bin/env bash
# build_e3b_rental_bundle.sh — pack dist/e3b_rental_bundle.tgz for rental_e3b_run.sh
# (card t_ec1f5139). Bundle is self-contained: E3b module + read-only parents + the 8 E3
# reference eval JSONs + E3 train.jsons + frozen meta (for the audit sha check).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
OUT="dist/e3b_rental_bundle.tgz"
mkdir -p dist
tar czf "$OUT" \
  plastic_8k.py plastic_8k_2l.py plastic_8k_2l_e2.py plastic_8k_2l_e2c.py \
  plastic_8k_2l_e3.py plastic_8k_2l_e3b.py \
  general_semantics.py train_cortex.py pattern_separation_completion.py stats_conventions.py \
  configs/plastic_8k_2l_e3b.json plastic_8k_2l_e3b_protocol.md \
  configs/plastic_8k_2l_e3.json engram_replay_consolidation_protocol.md \
  tests/test_plastic_8k_2l_e3b.py \
  rental_e3b_run.sh requirements-rental.txt \
  general_semantics_8k_dev_tasks.meta.json \
  runs/plastic_8k_2l_e3/fast/evals \
  runs/plastic_8k_2l_e3/fast/2l-p0/train.json \
  runs/plastic_8k_2l_e3/fast/2l-p1/train.json \
  runs/plastic_8k_2l_e3/fast/e3-engram-replay/train.json \
  runs/plastic_8k_2l_e3/fast/e3-engram-matched/train.json \
  runs/plastic_8k_2l_e3/exploratory_mid_snapshot/evals \
  runs/plastic_8k_2l_e3/exploratory_mid_snapshot/2l-p0/train.json \
  runs/plastic_8k_2l_e3/exploratory_mid_snapshot/2l-p1/train.json \
  runs/plastic_8k_2l_e3/exploratory_mid_snapshot/e3-engram-replay/train.json \
  runs/plastic_8k_2l_e3/exploratory_mid_snapshot/e3-engram-matched/train.json
ls -la "$OUT"
sha256sum "$OUT"
