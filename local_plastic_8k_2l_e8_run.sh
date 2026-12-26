#!/usr/bin/env bash
# Local chunked runner for E8 — 2L/8k language test of the E3c capture-gated engram under the
# repaired objective lambda_ep = 0.01 (card t_9baf70e6). Local only: no rent, no push.
# Fast gate only on the laptop (NO local full run: heat policy). Fast = pre-registered smoke
# (300 steps, 1,228,800 tokens, 4 arms; label FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE; contains
# the learnability/mechanism gate). Training slices <= 150 s with --resume and >= 25 s cooling.
# Usage:
#   bash local_plastic_8k_2l_e8_run.sh                    # fast, all stages
#   STAGES="audit probe" bash local_plastic_8k_2l_e8_run.sh
#   STAGES="train" bash local_plastic_8k_2l_e8_run.sh
#   STAGES="val eval summarize" bash local_plastic_8k_2l_e8_run.sh
set -uo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT" || exit 1
PY="${PY:-python3.13}"
BUDGET="${BUDGET:-fast}"
CHUNK="${CHUNK_SECONDS:-150}"
COOL="${COOL_SECONDS:-25}"
DEVICE="${DEVICE:-cuda}"
STAGES="${STAGES:-sanity probe audit train val eval summarize}"
FORCE_FLAG=""
if [ "${FORCE:-0}" = "1" ]; then FORCE_FLAG="--force"; fi

ARMS="${ARMS:-e8-capture e8-capture-off e8-p0-obj001 e8-p1-obj001}"

if [ "$BUDGET" != "fast" ]; then
  echo "E8: local $BUDGET is NOT allowed (heat policy); use rental_e8_run.sh on a rented GPU." >&2
  exit 2
fi
OUT="$ROOT/runs/plastic_8k_2l_e8/fast"
mkdir -p "$OUT"
LOG="$OUT/run.log"
echo "[$(date '+%F %T')] ==== E8 START budget=$BUDGET chunk=${CHUNK}s cool=${COOL}s arms=[$ARMS] stages=[$STAGES] ====" >> "$LOG"

is_done() {
  [ -f "$OUT/$1/train.json" ] && grep -q '"completed": true' "$OUT/$1/train.json"
}

if echo "$STAGES" | grep -qw sanity; then
  echo "[$(date '+%F %T')] ===== SANITY (tiny CPU) ======" >> "$LOG"
  $PY plastic_8k_2l_e8.py sanity >> "$LOG" 2>&1 || { echo "sanity FAILED" >> "$LOG"; exit 1; }
fi

if echo "$STAGES" | grep -qw probe; then
  if [ -f "$ROOT/runs/plastic_8k_2l_e8/probe_e8.json" ] && [ "${FORCE:-0}" != "1" ]; then
    echo "[$(date '+%F %T')] probe exists, skipping" >> "$LOG"
  else
    echo "[$(date '+%F %T')] ===== PROBE ======" >> "$LOG"
    $PY plastic_8k_2l_e8.py probe >> "$LOG" 2>&1 || { echo "probe FAILED" >> "$LOG"; exit 1; }
  fi
fi

if echo "$STAGES" | grep -qw audit; then
  if [ -f "$ROOT/runs/plastic_8k_2l_e8/audit_2l_e8.json" ] && [ "${FORCE:-0}" != "1" ]; then
    echo "[$(date '+%F %T')] audit exists, skipping (FORCE=1 to recompute)" >> "$LOG"
  else
    echo "[$(date '+%F %T')] ===== AUDIT =====" >> "$LOG"
    $PY plastic_8k_2l_e8.py audit >> "$LOG" 2>&1 || { echo "audit FAILED" >> "$LOG"; exit 1; }
  fi
fi

if echo "$STAGES" | grep -qw train; then
  for arm in $ARMS; do
    echo "[$(date '+%F %T')] ===== TRAIN $arm [$BUDGET] ======" >> "$LOG"
    if ! is_done "$arm"; then
      while true; do
        if is_done "$arm"; then break; fi
        echo "[$(date '+%F %T')] chunk start $arm" >> "$LOG"
        $PY plastic_8k_2l_e8.py train --arm "$arm" --budget "$BUDGET" --device "$DEVICE" --resume --max-seconds "$CHUNK" >> "$LOG" 2>&1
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
    $PY plastic_8k_2l_e8.py val --arm "$arm" --budget "$BUDGET" --device "$DEVICE" $FORCE_FLAG >> "$LOG" 2>&1
    rc=$?
    echo "[$(date '+%F %T')] val $arm rc=$rc" >> "$LOG"
    if [ "$rc" != "0" ]; then echo "[$(date '+%F %T')] val FAILED $arm rc=$rc" >> "$LOG"; exit 1; fi
    sleep 5
  done
fi

if echo "$STAGES" | grep -qw eval; then
  for arm in $ARMS; do
    echo "[$(date '+%F %T')] ===== EVAL $arm [$BUDGET] ======" >> "$LOG"
    $PY plastic_8k_2l_e8.py eval --arm "$arm" --budget "$BUDGET" --device "$DEVICE" $FORCE_FLAG >> "$LOG" 2>&1
    rc=$?
    echo "[$(date '+%F %T')] eval $arm rc=$rc" >> "$LOG"
    if [ "$rc" != "0" ]; then echo "[$(date '+%F %T')] eval FAILED $arm rc=$rc" >> "$LOG"; exit 1; fi
    for plug in $(case "$arm" in
        e8-capture) echo "slow_off fast_off gateoff stateoff" ;;
        e8-capture-off) echo "fast_off gateoff stateoff" ;;
        e8-p1-obj001) echo "gateoff gate1 stateoff randomwrite" ;;
        *) echo "" ;;
      esac); do
      echo "[$(date '+%F %T')] ===== EVAL $arm @ $plug [$BUDGET] ======" >> "$LOG"
      $PY plastic_8k_2l_e8.py eval --arm "$arm" --plug "$plug" --budget "$BUDGET" --device "$DEVICE" $FORCE_FLAG >> "$LOG" 2>&1
      rc=$?
      echo "[$(date '+%F %T')] eval $arm@$plug rc=$rc" >> "$LOG"
      if [ "$rc" != "0" ]; then echo "[$(date '+%F %T')] eval FAILED $arm@$plug rc=$rc" >> "$LOG"; exit 1; fi
    done
    sleep 5
  done
fi

if echo "$STAGES" | grep -qw summarize; then
  echo "[$(date '+%F %T')] ===== SUMMARIZE $BUDGET ======" >> "$LOG"
  $PY plastic_8k_2l_e8.py summarize --budget "$BUDGET" >> "$LOG" 2>&1
  echo "[$(date '+%F %T')] summarize rc=$?" >> "$LOG"
fi

echo "[$(date '+%F %T')] ==== E8 DONE budget=$BUDGET ====" >> "$LOG"
