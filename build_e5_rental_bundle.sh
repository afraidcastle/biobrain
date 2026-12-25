#!/usr/bin/env bash
# build_e5_rental_bundle.sh — pack dist/e5_rental_bundle.tgz for rental_e5_run.sh
# (card t_16687479). Bundle is self-contained: E5 module + read-only parents (E3/E3b/E3c/E3d) +
# read-only reference evals/train jsons for E3 (8+8), E3b (6+6), E3c (6+6: fast under
# runs/plastic_8k_2l_e3c/fast/, mid under _archive/remote_e3c_20261225/...) + frozen meta (for
# the audit sha check) + configs/protocols/tests for the parent hash checks + E5 artifacts.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
OUT="dist/e5_rental_bundle.tgz"
mkdir -p dist
tar czf "$OUT" \
  plastic_8k.py plastic_8k_2l.py plastic_8k_2l_e2.py plastic_8k_2l_e2c.py \
  plastic_8k_2l_e3.py plastic_8k_2l_e3b.py plastic_8k_2l_e3c.py plastic_8k_2l_e3d.py \
  plastic_8k_2l_e5.py \
  general_semantics.py train_cortex.py pattern_separation_completion.py stats_conventions.py \
  configs/plastic_8k_2l_e3.json configs/plastic_8k_2l_e3b.json configs/plastic_8k_2l_e3c.json \
  configs/plastic_8k_2l_e3d.json configs/plastic_8k_2l_e5.json \
  engram_replay_consolidation_protocol.md plastic_8k_2l_e3b_protocol.md \
  plastic_8k_2l_e3c_protocol.md plastic_8k_2l_e3d_protocol.md plastic_8k_2l_e5_protocol.md \
  tests/test_plastic_8k_2l_e5.py tests/test_plastic_8k_2l_e3c.py tests/test_plastic_8k_2l_e3b.py \
  tests/test_plastic_8k_2l_e3d.py \
  rental_e5_run.sh requirements-rental.txt \
  general_semantics_8k_dev_tasks.meta.json \
  runs/plastic_8k_2l_e5/audit_2l_e5.json runs/plastic_8k_2l_e5/probe_e5.json \
  runs/plastic_8k_2l_e5/gradprobe.json runs/plastic_8k_2l_e5/refs_check.json \
  runs/plastic_8k_2l_e5/sanity.json \
  runs/plastic_8k_2l_e3/fast/evals runs/plastic_8k_2l_e3/fast/2l-p0/train.json \
  runs/plastic_8k_2l_e3/fast/2l-p1/train.json runs/plastic_8k_2l_e3/fast/e3-engram-replay/train.json \
  runs/plastic_8k_2l_e3/fast/e3-engram-matched/train.json \
  runs/plastic_8k_2l_e3/exploratory_mid_snapshot/evals \
  runs/plastic_8k_2l_e3/exploratory_mid_snapshot/2l-p0/train.json \
  runs/plastic_8k_2l_e3/exploratory_mid_snapshot/2l-p1/train.json \
  runs/plastic_8k_2l_e3/exploratory_mid_snapshot/e3-engram-replay/train.json \
  runs/plastic_8k_2l_e3/exploratory_mid_snapshot/e3-engram-matched/train.json \
  runs/plastic_8k_2l_e3b/fast/evals runs/plastic_8k_2l_e3b/fast/e3b-replay-detach/train.json \
  runs/plastic_8k_2l_e3b/fast/e3b-replay-frozen-fast/train.json \
  runs/plastic_8k_2l_e3b/fast/e3b-replay-signal/train.json \
  runs/plastic_8k_2l_e3b/exploratory_mid_snapshot/evals \
  runs/plastic_8k_2l_e3b/exploratory_mid_snapshot/e3b-replay-detach/train.json \
  runs/plastic_8k_2l_e3b/exploratory_mid_snapshot/e3b-replay-frozen-fast/train.json \
  runs/plastic_8k_2l_e3b/exploratory_mid_snapshot/e3b-replay-signal/train.json \
  runs/plastic_8k_2l_e3c/fast/evals runs/plastic_8k_2l_e3c/fast/e3c-capture-slow/train.json \
  runs/plastic_8k_2l_e3c/fast/e3c-capture-learned/train.json \
  runs/plastic_8k_2l_e3c/fast/e3c-capture-off/train.json \
  _archive/remote_e3c_20261225/runs/plastic_8k_2l_e3c/exploratory_mid_snapshot/evals \
  _archive/remote_e3c_20261225/runs/plastic_8k_2l_e3c/exploratory_mid_snapshot/e3c-capture-slow/train.json \
  _archive/remote_e3c_20261225/runs/plastic_8k_2l_e3c/exploratory_mid_snapshot/e3c-capture-learned/train.json \
  _archive/remote_e3c_20261225/runs/plastic_8k_2l_e3c/exploratory_mid_snapshot/e3c-capture-off/train.json
ls -la "$OUT"
sha256sum "$OUT" | tee dist/e5_rental_bundle.sha256
