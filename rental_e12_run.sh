#!/usr/bin/env bash
# rental_e12_run.sh — one-shot GPU-host (rental / local operator) runner for E12 —
# multi-fact binding/capacity repair for the selective memory-token interface on 2L/8k
# language (card t_6924547d).  Trains the 4 E12 arms from scratch at seed 20261227
# (e12-slot-mem, e12-slot-mem-shuffled, e12-cond-mem-k16, e12-plain) on the frozen 2L 8k
# language stream + the frozen E12 5-slot train plan (objective CE_ntp + 0.01 * mean_5slots
# CE_fact), evaluates the frozen 8k dev ruler v1 (696 tasks, sha 013f9f75d411f01f) and the
# frozen E10b anchor suite (600) + the frozen E11 generalization suites (axis1 320 / axis2 800
# / axis3_gap 600 / axis3_distract 400 / axis4 200) for every arm + registered plugs (memoff
# for all; forced_mem stress for e12-slot-mem), and summarizes the pre-registered families.
# No rental spend by the worker.  Default budget "full" = 34,179 steps x 4,096 =
# 139,997,184 tokens per arm, warmup 500, val every 2,000 steps, resumable 250-step
# checkpoints, isolated snapshot written BEFORE any full training.  --budget fast = 300 steps.
#
# PLATFORM NOTE: the E12 init-digest pins are Windows-torch specific (see protocol §2).  The
# pre-registered operator full run is therefore the LOCAL chunked run on the Windows RTX 3050
# (bash local_plastic_8k_2l_e12_run.sh --budget full --device cuda).  A Linux rental will
# reproduce internal equalities at 1-4 float32 ULP and FAIL `sanity`; do NOT edit pins.
#
# Data: this bundle does NOT ship the frozen text/ruler binaries. Unpack the read-only parent
# bundle dist/plastic_8k_2l.tgz into the same root first so that the frozen assets exist at
#   corpus_v2/v2_8k/train.bin, corpus_v2/v2_8k/val.bin, runs/gs8k_dev/windows.json,
#   runs/gs8k_dev/episodes.npz, runs/gs8k_dev/train_boundaries.json,
#   general_semantics_8k_dev_tasks.jsonl (+ .meta.json), runs/plastic_8k_2l/leakage_2l.json
# `sanity` / `leakage` / `audit` verify all frozen sha256 hashes, the read-only parent hashes
# (E8/E8b/E10/E10b/E10c/E11) and the E12 plan + frozen E11 suite shas before any training.
#
# Usage (from the unpacked bundle root):
#   bash rental_e12_run.sh                        # full, cuda, all stages, resumable
#   bash rental_e12_run.sh --budget fast          # fast smoke on the GPU host
#   bash rental_e12_run.sh --device cuda --force  # re-run evals/summary even if present
#   bash rental_e12_run.sh --chunked              # chunked training (MAX_SECONDS slices)
#   bash rental_e12_run.sh --skip-audit           # reuse existing audit json
# Env: PYTHON (default /venv/main/bin/python if present, else python3),
#      MAX_SECONDS=150 COOL_SECONDS=25 (only with --chunked),
#      ARMS="e12-slot-mem e12-slot-mem-shuffled e12-cond-mem-k16 e12-plain"
# Fully resumable: completed training (`train.json` with "completed": true) and existing
# evals/val/fact-evals/summary JSONs are skipped; checkpoints are saved every 250 steps (full).
set -uo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-}"
if [ -z "$PY" ]; then
  if [ -x /venv/main/bin/python ]; then
    PY=/venv/main/bin/python
  elif command -v python3 >/dev/null 2>&1; then
    PY=python3
  else
    PY=python
  fi
fi

BUDGET="full"
DEVICE="cuda"
FORCE=""
CHUNKED=0
SKIP_AUDIT=0
while [ $# -gt 0 ]; do
  case "$1" in
    --budget) BUDGET="${2:-}"; shift 2 ;;
    --budget=*) BUDGET="${1#--budget=}"; shift ;;
    --device) DEVICE="${2:-}"; shift 2 ;;
    --device=*) DEVICE="${1#--device=}"; shift ;;
    --force) FORCE="--force"; shift ;;
    --chunked) CHUNKED=1; shift ;;
    --skip-audit) SKIP_AUDIT=1; shift ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
done
case "$BUDGET" in fast|full) ;; *) echo "unknown budget $BUDGET (use fast|full)"; exit 2 ;; esac

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
ARMS="${ARMS:-e12-slot-mem e12-slot-mem-shuffled e12-cond-mem-k16 e12-plain}"
if [ "$BUDGET" = "full" ]; then
  OUT="runs/plastic_8k_2l_e12/full"
else
  OUT="runs/plastic_8k_2l_e12/fast"
fi
mkdir -p "$OUT"
LOG="$OUT/run.log"
say() { echo "[e12-rental] $*" | tee -a "$LOG"; }
run() { echo "\$ $*" >> "$LOG"; "$@" 2>&1 | tee -a "$LOG"; }

is_done() {
  [ -f "$OUT/$1/train.json" ] && grep -q '"completed": true' "$OUT/$1/train.json"
}

plugs_for() {
  case "$1" in
    e12-slot-mem) echo "memoff forced_mem" ;;
    *) echo "memoff" ;;
  esac
}

say "python: $($PY --version 2>&1) ($PY)"
$PY -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')" >> "$LOG" 2>&1 || { say "torch/cuda check failed"; cat "$LOG"; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>> "$LOG" | tee -a "$LOG" || true
say "budget=$BUDGET device=$DEVICE arms=[$ARMS] chunked=$CHUNKED"

# ------------------------------------------------------------------ 0) sanity + leakage + audit (CPU)
say "=== sanity (tiny CPU) + leakage + audit: frozen sha (7), parent hashes (E8/E8b/E10/E10b/E10c/E11), plan/suite shas, leakage 0, init dirs, position-fix/routing/slot-writer/gradient checks ==="
if [ "$SKIP_AUDIT" != "1" ]; then
  run $PY plastic_8k_2l_e12.py sanity || { say "sanity FAILED (on Linux this is expected: Windows-torch specific init-digest pins; do NOT edit pins, use the Windows local chunked run)"; exit 1; }
  if [ ! -f runs/plastic_8k_2l_e12/leakage_e12.json ]; then
    run $PY plastic_8k_2l_e12.py leakage || { say "leakage FAILED"; exit 1; }
  else
    say "leakage_e12.json present, skipping re-run"
  fi
  run $PY plastic_8k_2l_e12.py audit || { say "audit FAILED"; exit 1; }
else
  say "sanity/leakage/audit skipped (--skip-audit)"
fi

# ------------------------------------------------------------------ 1) full snapshot
if [ "$BUDGET" = "full" ]; then
  say "=== full snapshot (isolated: hashes + code copy written BEFORE any full training) ==="
  run $PY plastic_8k_2l_e12.py snapshot-full || { say "snapshot-full FAILED"; exit 1; }
fi

# ------------------------------------------------------------------ 2) smoke (step time / VRAM, GPU)
say "=== smoke [$DEVICE]: 4 steps x 4 arms -> step time, tok/s, peak VRAM, full-run wall estimate ==="
$PY plastic_8k_2l_e12.py smoke --device "$DEVICE" 2>&1 | tee -a "$LOG" || say "smoke failed (non-fatal)"

# ------------------------------------------------------------------ 3) train (GPU)
for arm in $ARMS; do
  say "=== TRAIN $arm [$BUDGET $DEVICE] ==="
  if is_done "$arm"; then say "$arm already complete, skipping"; continue; fi
  if [ "$CHUNKED" = "1" ]; then
    while true; do
      $PY plastic_8k_2l_e12.py train --arm "$arm" --budget "$BUDGET" --device "$DEVICE" --resume --max-seconds "${MAX_SECONDS:-150}" >> "$LOG" 2>&1
      rc=$?
      if is_done "$arm"; then break; fi
      if [ "$rc" != "0" ]; then say "train FAILED $arm rc=$rc"; exit 1; fi
      sleep "${COOL_SECONDS:-25}"
    done
  else
    run $PY plastic_8k_2l_e12.py train --arm "$arm" --budget "$BUDGET" --device "$DEVICE" --resume || { say "train FAILED $arm"; exit 1; }
  fi
  say "$arm train complete: $(tail -1 "$OUT/$arm/train_log.jsonl" 2>/dev/null | head -c 200)"
done

# ------------------------------------------------------------------ 4) val (GPU)
for arm in $ARMS; do
  say "=== VAL $arm [$BUDGET $DEVICE] (fixed 960-window val grid; trunk-only + with-memory diagnostic) ==="
  run $PY plastic_8k_2l_e12.py val --arm "$arm" --budget "$BUDGET" --device "$DEVICE" $FORCE || { say "val FAILED $arm"; exit 1; }
done

# ------------------------------------------------------------------ 5) eval (GPU): frozen ruler
for arm in $ARMS; do
  say "=== EVAL $arm [$BUDGET $DEVICE] (frozen 8k dev ruler v1, 696 tasks; standard = plain path for every E12 arm) ==="
  run $PY plastic_8k_2l_e12.py eval --arm "$arm" --budget "$BUDGET" --device "$DEVICE" $FORCE || { say "eval FAILED $arm"; exit 1; }
  for plug in $(plugs_for "$arm"); do
    say "=== EVAL $arm @ $plug [$BUDGET $DEVICE] ==="
    run $PY plastic_8k_2l_e12.py eval --arm "$arm" --plug "$plug" --budget "$BUDGET" --device "$DEVICE" $FORCE || { say "eval FAILED $arm@$plug"; exit 1; }
  done
done

# ------------------------------------------------------------------ 6) anchor + frozen E11 suite evals (GPU)
for arm in $ARMS; do
  say "=== EVAL-FACT $arm [$BUDGET $DEVICE] (frozen E10b anchor 600 + axis1 320 / axis2 800 / axis3_gap 600 / axis3_distract 400 / axis4 200; all registered modes) ==="
  run $PY plastic_8k_2l_e12.py eval-fact --arm "$arm" --budget "$BUDGET" --device "$DEVICE" $FORCE || { say "eval-fact FAILED $arm"; exit 1; }
done

# ------------------------------------------------------------------ 7) summarize
say "=== SUMMARIZE $BUDGET (4 arms; anchor Holm m=5; axis families Holm m=4 each; lm_block BPB Holm m=6; wide K=16 control family; forced-memory stress; no-harm families; retention guard; @memoff parity) ==="
run $PY plastic_8k_2l_e12.py summarize --budget "$BUDGET" || { say "summarize FAILED"; exit 1; }

say "=== DONE [$BUDGET] ==="
say "results: plastic_8k_2l_e12_results_${BUDGET}.json + plastic_8k_2l_e12_results_${BUDGET}.md"
if [ "$BUDGET" = "full" ]; then
  say "artifacts: $OUT/{snapshot_manifest.json, code_snapshot_plastic_8k_2l_e12.py, */train_log.jsonl, */train.json, */run_meta.json, val/val_*.json, evals/*.json, fact_evals/*.json}; audit: runs/plastic_8k_2l_e12/audit_2l_e12.json"
  say "copy back to the local repo: the two results files + $OUT/snapshot_manifest.json + $OUT/evals/*.json + $OUT/val/*.json + $OUT/fact_evals/*.json + $OUT/*/train.json + $OUT/*/train_log.jsonl"
else
  say "artifacts: $OUT/{*/train_log.jsonl, */train.json, */run_meta.json, val/val_*.json, evals/*.json, fact_evals/*.json}; audit: runs/plastic_8k_2l_e12/audit_2l_e12.json"
  say "copy back to the local repo: the two results files + $OUT/evals/*.json + $OUT/val/*.json + $OUT/fact_evals/*.json + $OUT/*/train.json"
fi
