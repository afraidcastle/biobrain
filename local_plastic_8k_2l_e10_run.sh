#!/usr/bin/env bash
# Local chunked runner for E10 — attention-read memory-token bank on 2L/8k language
# (card t_5651a6d6). Local only: no rent, no push.
# Fast gate only on the laptop (NO local full run: heat policy). Fast = pre-registered smoke
# (300 steps, 1,228,800 tokens, 4 arms; label FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE; contains
# the learnability/mechanism gate). Training slices <= 150 s with --resume and >= 25 s cooling.
# Usage:
#   bash local_plastic_8k_2l_e10_run.sh                    # fast, all stages
#   STAGES="sanity leakage audit" bash local_plastic_8k_2l_e10_run.sh
#   STAGES="train" bash local_plastic_8k_2l_e10_run.sh
#   STAGES="val eval eval-fact summarize" bash local_plastic_8k_2l_e10_run.sh
set -uo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT" || exit 1
PY="${PY:-python3.13}"
BUDGET="${BUDGET:-fast}"
CHUNK="${CHUNK_SECONDS:-150}"
COOL="${COOL_SECONDS:-25}"
DEVICE="${DEVICE:-cuda}"
STAGES="${STAGES:-sanity leakage audit train val eval eval-fact summarize}"
FORCE_FLAG=""
if [ "${FORCE:-0}" = "1" ]; then FORCE_FLAG="--force"; fi

ARMS="${ARMS:-e10-memtoken e10-memtoken-shuffled e10-param-plain e10-plain}"

if [ "$BUDGET" != "fast" ]; then
  echo "E10: local $BUDGET is NOT allowed (heat policy); use rental_e10_run.sh on a rented GPU." >&2
  exit 2
fi
OUT="$ROOT/runs/plastic_8k_2l_e10/fast"
mkdir -p "$OUT"
LOG="$OUT/run.log"
echo "[$(date '+%F %T')] ==== E10 START budget=$BUDGET chunk=${CHUNK}s cool=${COOL}s arms=[$ARMS] stages=[$STAGES] ====" >> "$LOG"

is_done() {
  [ -f "$OUT/$1/train.json" ] && grep -q '"completed": true' "$OUT/$1/train.json"
}

if echo "$STAGES" | grep -qw sanity; then
  echo "[$(date '+%F %T')] ===== SANITY (tiny CPU) ======" >> "$LOG"
  $PY plastic_8k_2l_e10.py sanity >> "$LOG" 2>&1 || { echo "sanity FAILED" >> "$LOG"; exit 1; }
fi

if echo "$STAGES" | grep -qw leakage; then
  if [ -f "$ROOT/runs/plastic_8k_2l_e10/leakage_e10.json" ] && [ "${FORCE:-0}" != "1" ]; then
    echo "[$(date '+%F %T')] leakage exists, skipping" >> "$LOG"
  else
    echo "[$(date '+%F %T')] ===== LEAKAGE =====" >> "$LOG"
    $PY plastic_8k_2l_e10.py leakage >> "$LOG" 2>&1 || { echo "leakage FAILED" >> "$LOG"; exit 1; }
  fi
fi

if echo "$STAGES" | grep -qw audit; then
  if [ -f "$ROOT/runs/plastic_8k_2l_e10/audit_2l_e10.json" ] && [ "${FORCE:-0}" != "1" ]; then
    echo "[$(date '+%F %T')] audit exists, skipping (FORCE=1 to recompute)" >> "$LOG"
  else
    echo "[$(date '+%F %T')] ===== AUDIT =====" >> "$LOG"
    $PY plastic_8k_2l_e10.py audit >> "$LOG" 2>&1 || { echo "audit FAILED" >> "$LOG"; exit 1; }
  fi
fi

if echo "$STAGES" | grep -qw train; then
  for arm in $ARMS; do
    echo "[$(date '+%F %T')] ===== TRAIN $arm [$BUDGET] ======" >> "$LOG"
    if ! is_done "$arm"; then
      while true; do
        if is_done "$arm"; then break; fi
        echo "[$(date '+%F %T')] chunk start $arm" >> "$LOG"
        $PY plastic_8k_2l_e10.py train --arm "$arm" --budget "$BUDGET" --device "$DEVICE" --resume --max-seconds "$CHUNK" >> "$LOG" 2>&1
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

if echo "$STAGES" | grep -qw val; then
  for arm in $ARMS; do
    echo "[$(date '+%F %T')] ===== VAL $arm [$BUDGET] ======" >> "$LOG"
    $PY plastic_8k_2l_e10.py val --arm "$arm" --budget "$BUDGET" --device "$DEVICE" $FORCE_FLAG >> "$LOG" 2>&1
    rc=$?
    echo "[$(date '+%F %T')] val $arm rc=$rc" >> "$LOG"
    if [ "$rc" != "0" ]; then echo "[$(date '+%F %T')] val FAILED $arm rc=$rc" >> "$LOG"; exit 1; fi
    sleep 5
  done
fi

if echo "$STAGES" | grep -qw eval; then
  for arm in $ARMS; do
    echo "[$(date '+%F %T')] ===== EVAL $arm [$BUDGET] ======" >> "$LOG"
    $PY plastic_8k_2l_e10.py eval --arm "$arm" --budget "$BUDGET" --device "$DEVICE" $FORCE_FLAG >> "$LOG" 2>&1
    rc=$?
    echo "[$(date '+%F %T')] eval $arm rc=$rc" >> "$LOG"
    if [ "$rc" != "0" ]; then echo "[$(date '+%F %T')] eval FAILED $arm rc=$rc" >> "$LOG"; exit 1; fi
    for plug in $(case "$arm" in
        e10-memtoken) echo "memoff shuffled_mem" ;;
        e10-memtoken-shuffled) echo "memoff" ;;
        *) echo "" ;;
      esac); do
      echo "[$(date '+%F %T')] ===== EVAL $arm @ $plug [$BUDGET] ======" >> "$LOG"
      $PY plastic_8k_2l_e10.py eval --arm "$arm" --plug "$plug" --budget "$BUDGET" --device "$DEVICE" $FORCE_FLAG >> "$LOG" 2>&1
      rc=$?
      echo "[$(date '+%F %T')] eval $arm@$plug rc=$rc" >> "$LOG"
      if [ "$rc" != "0" ]; then echo "[$(date '+%F %T')] eval FAILED $arm@$plug rc=$rc" >> "$LOG"; exit 1; fi
    done
    sleep 5
  done
fi

if echo "$STAGES" | grep -qw eval-fact; then
  for arm in $ARMS; do
    echo "[$(date '+%F %T')] ===== EVAL-FACT $arm [$BUDGET] ======" >> "$LOG"
    $PY plastic_8k_2l_e10.py eval-fact --arm "$arm" --budget "$BUDGET" --device "$DEVICE" $FORCE_FLAG >> "$LOG" 2>&1
    rc=$?
    echo "[$(date '+%F %T')] eval-fact $arm rc=$rc" >> "$LOG"
    if [ "$rc" != "0" ]; then echo "[$(date '+%F %T')] eval-fact FAILED $arm rc=$rc" >> "$LOG"; exit 1; fi
    sleep 5
  done
fi

if echo "$STAGES" | grep -qw summarize; then
  echo "[$(date '+%F %T')] ===== SUMMARIZE $BUDGET ======" >> "$LOG"
  $PY plastic_8k_2l_e10.py summarize --budget "$BUDGET" >> "$LOG" 2>&1
  rc=$?
  echo "[$(date '+%F %T')] summarize rc=$rc" >> "$LOG"
  if [ "$rc" != "0" ]; then echo "[$(date '+%F %T')] summarize FAILED rc=$rc" >> "$LOG"; exit 1; fi
fi

echo "[$(date '+%F %T')] ==== E10 DONE budget=$BUDGET ====" >> "$LOG"
