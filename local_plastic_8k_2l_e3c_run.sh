#!/usr/bin/env bash
# Local chunked runner for E3c: capture-gated engram consolidation (card t_c4f1e540).
# Local only: no rent, no push. Fast gate only on the laptop (NO local mid: heat policy).
# - fast = pre-registered smoke (300 steps, 1,228,800 tokens, 3 new arms, label
#          FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE; contains the learnability gate)
# E3/E3b reference arms are read-only artifacts under runs/plastic_8k_2l_e3/ and
# runs/plastic_8k_2l_e3b/ (verified via `refs`); they are never trained here.
# Training slices <= 150 s with --resume and >= 20-30 s cooling; eval/summarize separate.
# Usage:
#   bash local_plastic_8k_2l_e3c_run.sh                    # fast, all stages
#   STAGES="refs audit probe" bash local_plastic_8k_2l_e3c_run.sh
#   STAGES="train" bash local_plastic_8k_2l_e3c_run.sh
#   STAGES="eval summarize" bash local_plastic_8k_2l_e3c_run.sh
set -uo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT" || exit 1
PY="${PY:-python3.13}"
BUDGET="${BUDGET:-fast}"
CHUNK="${CHUNK_SECONDS:-150}"
COOL="${COOL_SECONDS:-25}"
STAGES="${STAGES:-refs audit probe train eval summarize}"
FORCE_FLAG=""
if [ "${FORCE:-0}" = "1" ]; then FORCE_FLAG="--force"; fi

ARMS="${ARMS:-e3c-capture-slow e3c-capture-learned e3c-capture-off}"

if [ "$BUDGET" = "mid" ]; then
  echo "E3c: local mid is NOT allowed (heat policy); use rental_e3c_run.sh on a rented GPU." >&2
  exit 2
fi
OUT="$ROOT/runs/plastic_8k_2l_e3c/fast"
mkdir -p "$OUT"
LOG="$OUT/run.log"
echo "[$(date '+%F %T')] ==== E3c START budget=$BUDGET chunk=${CHUNK}s cool=${COOL}s arms=[$ARMS] stages=[$STAGES] ====" >> "$LOG"

is_done() {
  [ -f "$OUT/$1/train.json" ] && grep -q '"completed": true' "$OUT/$1/train.json"
}

if echo "$STAGES" | grep -qw refs; then
  echo "[$(date '+%F %T')] ===== REFS (read-only E3/E3b references) =====" >> "$LOG"
  $PY plastic_8k_2l_e3c.py refs >> "$LOG" 2>&1 || { echo "refs FAILED" >> "$LOG"; exit 1; }
fi

if echo "$STAGES" | grep -qw audit; then
  if [ -f "$ROOT/runs/plastic_8k_2l_e3c/audit_2l_e3c.json" ] && [ "${FORCE:-0}" != "1" ]; then
    echo "[$(date '+%F %T')] audit exists, skipping" >> "$LOG"
  else
    echo "[$(date '+%F %T')] ===== AUDIT ===== (train/dev overlap 0, probe, grad-path, capture)" >> "$LOG"
    $PY plastic_8k_2l_e3c.py audit >> "$LOG" 2>&1 || { echo "audit FAILED" >> "$LOG"; exit 1; }
  fi
fi

if echo "$STAGES" | grep -qw probe; then
  if [ -f "$ROOT/runs/plastic_8k_2l_e3c/probe_e3c.json" ] && [ "${FORCE:-0}" != "1" ]; then
    echo "[$(date '+%F %T')] probe exists, skipping" >> "$LOG"
  else
    echo "[$(date '+%F %T')] ===== PROBE ======" >> "$LOG"
    $PY plastic_8k_2l_e3c.py probe >> "$LOG" 2>&1 || { echo "probe FAILED" >> "$LOG"; exit 1; }
  fi
fi

if echo "$STAGES" | grep -qw train; then
  for arm in $ARMS; do
    echo "[$(date '+%F %T')] ===== TRAIN $arm [$BUDGET] ======" >> "$LOG"
    if ! is_done "$arm"; then
      while true; do
        if is_done "$arm"; then break; fi
        echo "[$(date '+%F %T')] chunk start $arm" >> "$LOG"
        $PY plastic_8k_2l_e3c.py train --arm "$arm" --budget "$BUDGET" --device cuda --resume --max-seconds "$CHUNK" >> "$LOG" 2>&1
        rc=$?
        echo "[$(date '+%F %T')] chunk end $arm rc=$rc" >> "$LOG"
        if is_done "$arm"; then break; fi
        if [ "$rc" != "0" ]; then echo "[$(date '+%F %T')] chunk FAILED $arm rc=$rc" >> "$LOG"; exit 1; fi
        sleep "$COOL"
      done
    fi
    echo "[$(date '+%F %T')] $arm train complete (or already done)" >> "$LOG"
    sleep 5
  done
fi

if echo "$STAGES" | grep -qw eval; then
  for arm in $ARMS; do
    echo "[$(date '+%F %T')] ===== EVAL $arm [$BUDGET] ======" >> "$LOG"
    $PY plastic_8k_2l_e3c.py eval --arm "$arm" --budget "$BUDGET" --device cuda $FORCE_FLAG >> "$LOG" 2>&1
    rc=$?
    echo "[$(date '+%F %T')] eval $arm rc=$rc" >> "$LOG"
    if [ "$rc" != "0" ]; then echo "[$(date '+%F %T')] eval FAILED $arm rc=$rc" >> "$LOG"; exit 1; fi
    sleep 5
  done
fi

if echo "$STAGES" | grep -qw summarize; then
  echo "[$(date '+%F %T')] ===== SUMMARIZE $BUDGET =====" >> "$LOG"
  $PY plastic_8k_2l_e3c.py summarize --budget "$BUDGET" >> "$LOG" 2>&1
  echo "[$(date '+%F %T')] summarize rc=$?" >> "$LOG"
fi

echo "[$(date '+%F %T')] ==== E3c DONE budget=$BUDGET ====" >> "$LOG"
