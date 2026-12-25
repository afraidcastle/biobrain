#!/usr/bin/env bash
# Local chunked runner for E7 learned working-memory state vs long-gap episodic consolidation
# (card t_ddb5987a). Local only: no rent, no push. Fast gate only on the laptop (NO local mid:
# heat policy). Fast = pre-registered smoke (300 steps, 1,228,800 tokens, 5 arms: 3 new + the 2
# reused-definition parents, label FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE; contains the
# learnability gate). Training slices <= 150 s with --resume and >= 25 s cooling.
# Usage:
#   bash local_plastic_8k_2l_e7_run.sh                    # fast, all stages
#   STAGES="audit probe" bash local_plastic_8k_2l_e7_run.sh
#   STAGES="train" bash local_plastic_8k_2l_e7_run.sh
#   STAGES="eval summarize" bash local_plastic_8k_2l_e7_run.sh
set -uo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT" || exit 1
PY="${PY:-python3.13}"
BUDGET="${BUDGET:-fast}"
CHUNK="${CHUNK_SECONDS:-150}"
COOL="${COOL_SECONDS:-25}"
STAGES="${STAGES:-sanity probe audit train eval summarize}"
FORCE_FLAG=""
if [ "${FORCE:-0}" = "1" ]; then FORCE_FLAG="--force"; fi

ARMS="${ARMS:-2l-p0 2l-p1 e7-wm-state e7-wm-state-wide e7-wm-state-zero}"

if [ "$BUDGET" = "mid" ]; then
  echo "E7: local mid is NOT allowed (heat policy); use rental_e7_run.sh on a rented GPU." >&2
  exit 2
fi
OUT="$ROOT/runs/plastic_8k_2l_e7/fast"
mkdir -p "$OUT"
LOG="$OUT/run.log"
echo "[$(date '+%F %T')] ==== E7 START budget=$BUDGET chunk=${CHUNK}s cool=${COOL}s arms=[$ARMS] stages=[$STAGES] ====" >> "$LOG"

is_done() {
  [ -f "$OUT/$1/train.json" ] && grep -q '"completed": true' "$OUT/$1/train.json"
}

if echo "$STAGES" | grep -qw sanity; then
  echo "[$(date '+%F %T')] ===== SANITY (tiny CPU) ======" >> "$LOG"
  $PY plastic_8k_2l_e7.py sanity >> "$LOG" 2>&1 || { echo "sanity FAILED" >> "$LOG"; exit 1; }
fi

if echo "$STAGES" | grep -qw probe; then
  if [ -f "$ROOT/runs/plastic_8k_2l_e7/probe_e7.json" ] && [ "${FORCE:-0}" != "1" ]; then
    echo "[$(date '+%F %T')] probe exists, skipping" >> "$LOG"
  else
    echo "[$(date '+%F %T')] ===== PROBE ======" >> "$LOG"
    $PY plastic_8k_2l_e7.py probe >> "$LOG" 2>&1 || { echo "probe FAILED" >> "$LOG"; exit 1; }
  fi
fi

if echo "$STAGES" | grep -qw audit; then
  if [ -f "$ROOT/runs/plastic_8k_2l_e7/audit_2l_e7.json" ] && [ "${FORCE:-0}" != "1" ]; then
    echo "[$(date '+%F %T')] audit exists, skipping (FORCE=1 to recompute)" >> "$LOG"
  else
    echo "[$(date '+%F %T')] ===== AUDIT ===== (layout, overlap 0, probe, parents, grad/state/traj)" >> "$LOG"
    $PY plastic_8k_2l_e7.py audit >> "$LOG" 2>&1 || { echo "audit FAILED" >> "$LOG"; exit 1; }
  fi
fi

if echo "$STAGES" | grep -qw train; then
  for arm in $ARMS; do
    echo "[$(date '+%F %T')] ===== TRAIN $arm [$BUDGET] ======" >> "$LOG"
    if ! is_done "$arm"; then
      while true; do
        if is_done "$arm"; then break; fi
        echo "[$(date '+%F %T')] chunk start $arm" >> "$LOG"
        $PY plastic_8k_2l_e7.py train --arm "$arm" --budget "$BUDGET" --device cuda --resume --max-seconds "$CHUNK" >> "$LOG" 2>&1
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
    $PY plastic_8k_2l_e7.py eval --arm "$arm" --budget "$BUDGET" --device cuda $FORCE_FLAG >> "$LOG" 2>&1
    rc=$?
    echo "[$(date '+%F %T')] eval $arm rc=$rc" >> "$LOG"
    if [ "$rc" != "0" ]; then echo "[$(date '+%F %T')] eval FAILED $arm rc=$rc" >> "$LOG"; exit 1; fi
    sleep 5
  done
fi

if echo "$STAGES" | grep -qw summarize; then
  echo "[$(date '+%F %T')] ===== SUMMARIZE $BUDGET ======" >> "$LOG"
  $PY plastic_8k_2l_e7.py summarize --budget "$BUDGET" >> "$LOG" 2>&1
  echo "[$(date '+%F %T')] summarize rc=$?" >> "$LOG"
fi

echo "[$(date '+%F %T')] ==== E7 DONE budget=$BUDGET ====" >> "$LOG"
