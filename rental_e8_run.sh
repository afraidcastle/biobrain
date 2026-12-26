#!/usr/bin/env bash
# rental_e8_run.sh — one-shot GPU-host (rental) runner for E8 — 2L/8k LANGUAGE test of the E3c
# capture-gated engram under the repaired objective lambda_ep = 0.01 (card t_9baf70e6).
# Trains the 4 new E8 arms from scratch on the frozen 2L 8k language stream (e8-capture,
# e8-capture-off, e8-p0-obj001, e8-p1-obj001), evaluates the frozen 8k dev ruler v1
# (696 tasks, sha 013f9f75d411f01f) for every arm + registered plug (slow_off / fast_off /
# gateoff / gate1 / stateoff / randomwrite), and summarizes the pre-registered recall_far
# family (Holm m=4), lm_block BPB language-health family (Holm m=3, NI margin +0.02 BPB),
# no-harm families vs plain and the retention guard. No rental spend by the worker.
#
# Default budget is "full" (PRE-REGISTERED single-seed pilot: 34,179 steps x 4,096 =
# 139,997,184 tokens per arm, warmup 500, val every 2,000 steps, resumable 250-step
# checkpoints, isolated snapshot written BEFORE any full training). Pass --budget fast for the
# 300-step smoke. Runs on --device cuda by default. A cheaper 8 GB GPU is sufficient
# (fast-gate peak VRAM: 388-651 MB across the 4 arms).
#
# Data: this bundle does NOT ship the frozen text/ruler binaries. Unpack the read-only parent
# bundle dist/plastic_8k_2l.tgz into the same root first so that the frozen assets exist at
#   corpus_v2/v2_8k/train.bin, corpus_v2/v2_8k/val.bin, runs/gs8k_dev/windows.json,
#   runs/gs8k_dev/episodes.npz, general_semantics_8k_dev_tasks.jsonl (+ .meta.json),
#   runs/plastic_8k_2l/leakage_2l.json
# `sanity` / `audit` verify all seven frozen sha256 hashes (FROZEN_SHA256) and the 23
# read-only parent hashes before any training.
#
# Usage (from the unpacked bundle root, e.g. on a Vast.ai 8 GB GPU):
#   bash rental_e8_run.sh                        # full, cuda, all stages, resumable
#   bash rental_e8_run.sh --budget fast          # fast smoke on the GPU host
#   bash rental_e8_run.sh --device cuda --force  # re-run evals/summary even if present
#   bash rental_e8_run.sh --chunked              # chunked training (MAX_SECONDS slices)
#   bash rental_e8_run.sh --skip-audit           # reuse existing audit json
# Env: PYTHON (default /venv/main/bin/python if present, else python3),
#      MAX_SECONDS=150 COOL_SECONDS=25 (only with --chunked),
#      ARMS="e8-capture e8-capture-off e8-p0-obj001 e8-p1-obj001"
#
# Fully resumable: completed training (`train.json` with "completed": true) and existing
# evals/val/summary JSONs are skipped; checkpoints are saved every 250 steps (full).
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
ARMS="${ARMS:-e8-capture e8-capture-off e8-p0-obj001 e8-p1-obj001}"
if [ "$BUDGET" = "full" ]; then
  OUT="runs/plastic_8k_2l_e8/full"
else
  OUT="runs/plastic_8k_2l_e8/fast"
fi
mkdir -p "$OUT"
LOG="$OUT/run.log"
say() { echo "[e8-rental] $*" | tee -a "$LOG"; }
run() { echo "\$ $*" >> "$LOG"; "$@" 2>&1 | tee -a "$LOG"; }

is_done() {
  [ -f "$OUT/$1/train.json" ] && grep -q '"completed": true' "$OUT/$1/train.json"
}

plugs_for() {
  case "$1" in
    e8-capture) echo "slow_off fast_off gateoff stateoff" ;;
    e8-capture-off) echo "fast_off gateoff stateoff" ;;
    e8-p1-obj001) echo "gateoff gate1 stateoff randomwrite" ;;
    *) echo "" ;;
  esac
}

say "python: $($PY --version 2>&1) ($PY)"
$PY -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')" >> "$LOG" 2>&1 || { say "torch/cuda check failed"; cat "$LOG"; exit 1; }
tail -1 "$LOG" | tee -a "$LOG" >/dev/null
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>> "$LOG" | tee -a "$LOG" || true
say "budget=$BUDGET device=$DEVICE arms=[$ARMS] chunked=$CHUNKED"

# ------------------------------------------------------------------ 0) sanity + probe + audit (CPU)
say "=== sanity (tiny CPU) + probe + audit: frozen sha (7), parent hashes (23), leakage 0, probe overlap 0, gradient-path, language mechanism, objective, fast-path, trajectory, efficiency ==="
if [ "$SKIP_AUDIT" != "1" ]; then
  run $PY plastic_8k_2l_e8.py sanity || { say "sanity FAILED"; exit 1; }
  run $PY plastic_8k_2l_e8.py probe || { say "probe FAILED"; exit 1; }
  run $PY plastic_8k_2l_e8.py audit || { say "audit FAILED"; exit 1; }
else
  say "sanity/probe/audit skipped (--skip-audit)"
fi

# ------------------------------------------------------------------ 1) full snapshot
if [ "$BUDGET" = "full" ]; then
  say "=== full snapshot (isolated: hashes + code copy written BEFORE any full training) ==="
  run $PY plastic_8k_2l_e8.py snapshot-full || { say "snapshot-full FAILED"; exit 1; }
fi

# ------------------------------------------------------------------ 2) smoke (step time / VRAM, GPU)
say "=== smoke [$DEVICE]: 4 steps x 4 arms -> step time, tok/s, peak VRAM, full-run wall estimate ==="
$PY plastic_8k_2l_e8.py smoke --device "$DEVICE" 2>&1 | tee -a "$LOG" || say "smoke failed (non-fatal)"

# ------------------------------------------------------------------ 3) train (GPU)
for arm in $ARMS; do
  say "=== TRAIN $arm [$BUDGET $DEVICE] ==="
  if is_done "$arm"; then say "$arm already complete, skipping"; continue; fi
  if [ "$CHUNKED" = "1" ]; then
    while true; do
      $PY plastic_8k_2l_e8.py train --arm "$arm" --budget "$BUDGET" --device "$DEVICE" --resume --max-seconds "${MAX_SECONDS:-150}" >> "$LOG" 2>&1
      rc=$?
      if is_done "$arm"; then break; fi
      if [ "$rc" != "0" ]; then say "train FAILED $arm rc=$rc"; exit 1; fi
      sleep "${COOL_SECONDS:-25}"
    done
  else
    run $PY plastic_8k_2l_e8.py train --arm "$arm" --budget "$BUDGET" --device "$DEVICE" --resume || { say "train FAILED $arm"; exit 1; }
  fi
  say "$arm train complete: $(tail -1 "$OUT/$arm/train_log.jsonl" 2>/dev/null | head -c 200)"
done

# ------------------------------------------------------------------ 4) val (GPU)
for arm in $ARMS; do
  say "=== VAL $arm [$BUDGET $DEVICE] (fixed 960-window val grid) ==="
  run $PY plastic_8k_2l_e8.py val --arm "$arm" --budget "$BUDGET" --device "$DEVICE" $FORCE || { say "val FAILED $arm"; exit 1; }
done

# ------------------------------------------------------------------ 5) eval (GPU)
for arm in $ARMS; do
  say "=== EVAL $arm [$BUDGET $DEVICE] (frozen 8k dev ruler v1, 696 tasks) ==="
  run $PY plastic_8k_2l_e8.py eval --arm "$arm" --budget "$BUDGET" --device "$DEVICE" $FORCE || { say "eval FAILED $arm"; exit 1; }
  for plug in $(plugs_for "$arm"); do
    say "=== EVAL $arm @ $plug [$BUDGET $DEVICE] ==="
    run $PY plastic_8k_2l_e8.py eval --arm "$arm" --plug "$plug" --budget "$BUDGET" --device "$DEVICE" $FORCE || { say "eval FAILED $arm@$plug"; exit 1; }
  done
done

# ------------------------------------------------------------------ 6) summarize
say "=== SUMMARIZE $BUDGET (4 arms; recall_far Holm m=4; lm_block BPB Holm m=3; no-harm families; retention guard) ==="
run $PY plastic_8k_2l_e8.py summarize --budget "$BUDGET" || { say "summarize FAILED"; exit 1; }

say "=== DONE [$BUDGET] ==="
say "results: plastic_8k_2l_e8_results_${BUDGET}.json + plastic_8k_2l_e8_results_${BUDGET}.md"
if [ "$BUDGET" = "full" ]; then
  say "artifacts: $OUT/{snapshot_manifest.json, code_snapshot_plastic_8k_2l_e8.py, */train_log.jsonl, */train.json, */run_meta.json, val/val_*.json, evals/*.json}; audit: runs/plastic_8k_2l_e8/audit_2l_e8.json"
  say "copy back to the local repo: the two results files + $OUT/snapshot_manifest.json + $OUT/evals/*.json + $OUT/val/*.json + $OUT/*/train.json + $OUT/*/train_log.jsonl"
else
  say "artifacts: $OUT/{*/train_log.jsonl, */train.json, */run_meta.json, val/val_*.json, evals/*.json}; audit: runs/plastic_8k_2l_e8/audit_2l_e8.json"
  say "copy back to the local repo: the two results files + $OUT/evals/*.json + $OUT/val/*.json + $OUT/*/train.json"
fi
