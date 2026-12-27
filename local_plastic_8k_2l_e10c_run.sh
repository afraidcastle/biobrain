#!/usr/bin/env bash
# Local chunked runner for E10c — selective, position-safe attention-read memory-token
# interface on 2L/8k language (card t_1609c630; independent-seed replication (seed 20261225) of E10b card t_93285871). Local only: no rent, no push.
# Fast gate only on the laptop (NO local full run: heat policy). Fast = pre-registered smoke
# (300 steps, 1,228,800 tokens, 4 arms; label FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE; contains
# the mechanism / objective-language / audit gate). Training slices <= 150 s with --resume and
# >= 25 s cooling.
# Usage:
#   bash local_plastic_8k_2l_e10c_run.sh                    # fast, all stages
#   STAGES="sanity leakage audit" bash local_plastic_8k_2l_e10c_run.sh
#   STAGES="train" bash local_plastic_8k_2l_e10c_run.sh
#   STAGES="val eval eval-fact summarize" bash local_plastic_8k_2l_e10c_run.sh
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

ARMS="${ARMS:-e10b-cond-mem e10b-cond-mem-shuffled e10b-dropout e10b-posfix}"

if [ "$BUDGET" != "fast" ]; then
  echo "E10c: local $BUDGET is NOT allowed (heat policy); use rental_e10c_run.sh on a rented GPU." >&2
  exit 2
fi
OUT="$ROOT/runs/plastic_8k_2l_e10c/fast"
mkdir -p "$OUT"
LOG="$OUT/run.log"
echo "[$(date '+%F %T')] ==== E10c START budget=$BUDGET chunk=${CHUNK}s cool=${COOL}s arms=[$ARMS] stages=[$STAGES] ====" >> "$LOG"

is_done() {
  [ -f "$OUT/$1/train.json" ] && grep -q '"completed": true' "$OUT/$1/train.json"
}

plugs_for() {
  case "$1" in
    e10b-cond-mem) echo "memoff forced_mem" ;;
    *) echo "memoff" ;;
  esac
}

if echo "$STAGES" | grep -qw sanity; then
  echo "[$(date '+%F %T')] ===== SANITY (tiny CPU) ======" >> "$LOG"
  $PY plastic_8k_2l_e10c.py sanity >> "$LOG" 2>&1 || { echo "sanity FAILED" >> "$LOG"; exit 1; }
fi

if echo "$STAGES" | grep -qw leakage; then
  if [ -f "$ROOT/runs/plastic_8k_2l_e10c/leakage_e10c.json" ] && [ "${FORCE:-0}" != "1" ]; then
    echo "[$(date '+%F %T')] leakage exists, skipping" >> "$LOG"
  else
    echo "[$(date '+%F %T')] ===== LEAKAGE ======" >> "$LOG"
    $PY plastic_8k_2l_e10c.py leakage >> "$LOG" 2>&1 || { echo "leakage FAILED" >> "$LOG"; exit 1; }
  fi
fi

if echo "$STAGES" | grep -qw audit; then
  if [ -f "$ROOT/runs/plastic_8k_2l_e10c/audit_2l_e10c.json" ] && [ "${FORCE:-0}" != "1" ]; then
    echo "[$(date '+%F %T')] audit exists, skipping (FORCE=1 to recompute)" >> "$LOG"
  else
    echo "[$(date '+%F %T')] ===== AUDIT ======" >> "$LOG"
    $PY plastic_8k_2l_e10c.py audit >> "$LOG" 2>&1 || { echo "audit FAILED" >> "$LOG"; exit 1; }
  fi
fi

if echo "$STAGES" | grep -qw train; then
  for arm in $ARMS; do
    echo "[$(date '+%F %T')] ===== TRAIN $arm [$BUDGET] ======" >> "$LOG"
    if ! is_done "$arm"; then
      while true; do
        if is_done "$arm"; then break; fi
        echo "[$(date '+%F %T')] chunk start $arm" >> "$LOG"
        $PY plastic_8k_2l_e10c.py train --arm "$arm" --budget "$BUDGET" --device "$DEVICE" --resume --max-seconds "$CHUNK" >> "$LOG" 2>&1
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
    $PY plastic_8k_2l_e10c.py val --arm "$arm" --budget "$BUDGET" --device "$DEVICE" $FORCE_FLAG >> "$LOG" 2>&1
    rc=$?
    echo "[$(date '+%F %T')] val $arm rc=$rc" >> "$LOG"
    if [ "$rc" != "0" ]; then echo "[$(date '+%F %T')] val FAILED $arm rc=$rc" >> "$LOG"; exit 1; fi
    sleep 5
  done
fi

if echo "$STAGES" | grep -qw eval; then
  for arm in $ARMS; do
    echo "[$(date '+%F %T')] ===== EVAL $arm [$BUDGET] ======" >> "$LOG"
    $PY plastic_8k_2l_e10c.py eval --arm "$arm" --budget "$BUDGET" --device "$DEVICE" $FORCE_FLAG >> "$LOG" 2>&1
    rc=$?
    echo "[$(date '+%F %T')] eval $arm rc=$rc" >> "$LOG"
    if [ "$rc" != "0" ]; then echo "[$(date '+%F %T')] eval FAILED $arm rc=$rc" >> "$LOG"; exit 1; fi
    for plug in $(plugs_for "$arm"); do
      echo "[$(date '+%F %T')] ===== EVAL $arm @ $plug [$BUDGET] ======" >> "$LOG"
      $PY plastic_8k_2l_e10c.py eval --arm "$arm" --plug "$plug" --budget "$BUDGET" --device "$DEVICE" $FORCE_FLAG >> "$LOG" 2>&1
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
    $PY plastic_8k_2l_e10c.py eval-fact --arm "$arm" --budget "$BUDGET" --device "$DEVICE" $FORCE_FLAG >> "$LOG" 2>&1
    rc=$?
    echo "[$(date '+%F %T')] eval-fact $arm rc=$rc" >> "$LOG"
    if [ "$rc" != "0" ]; then echo "[$(date '+%F %T')] eval-fact FAILED $arm rc=$rc" >> "$LOG"; exit 1; fi
    sleep 5
  done
fi

if echo "$STAGES" | grep -qw summarize; then
  echo "[$(date '+%F %T')] ===== SUMMARIZE $BUDGET ======" >> "$LOG"
  $PY plastic_8k_2l_e10c.py summarize --budget "$BUDGET" >> "$LOG" 2>&1
  rc=$?
  echo "[$(date '+%F %T')] summarize rc=$rc" >> "$LOG"
  if [ "$rc" != "0" ]; then echo "[$(date '+%F %T')] summarize FAILED rc=$rc" >> "$LOG"; exit 1; fi
fi

echo "[$(date '+%F %T')] ==== E10c DONE budget=$BUDGET ====" >> "$LOG"
