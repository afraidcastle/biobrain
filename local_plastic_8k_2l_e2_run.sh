#!/usr/bin/env bash
# Local chunked runner for E2b: sparse key geometry (d512/k16) in the 2L/8k plastic
# language pilot (card t_f70a94e0). Local only: no rent, no push.
# - fast  = pre-registered smoke (300 steps, 1,228,800 tokens): new arms trained, parent
#           2l-p0 / 2l-p0b / 2l-p1 fast evals reused read-only from runs/plastic_8k_2l/fast/
# - mid   = EXPLORATORY, NOT pre-registered: isolated snapshot + 4,883 steps (20,000,768 tokens)
#           for 2l-p1 (matched parent), 2l-p0-wide (param-matched plain) and
#           2l-p1-e2-d512k16 (primary new arm); optional d256/p0b via ARMS=...
# - trains in <=150 s slices with --resume; separate val/eval stages; summarizes to
#   plastic_8k_2l_e2_results_<budget>.{json,md}. Resumable (skips completed/existing files).
#
# Usage:
#   bash local_plastic_8k_2l_e2_run.sh                 # fast, all stages
#   BUDGET=mid bash local_plastic_8k_2l_e2_run.sh      # exploratory mid snapshot
#   STAGES="eval summarize" bash local_plastic_8k_2l_e2_run.sh
#   FORCE=1 ...                                        # re-run existing evals
set -uo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT" || exit 1
PY="${PY:-python3.13}"
BUDGET="${BUDGET:-fast}"
CHUNK="${CHUNK_SECONDS:-150}"
COOL="${COOL_SECONDS:-5}"
STAGES="${STAGES:-leakage train val eval summarize}"
FORCE_FLAG=""
if [ "${FORCE:-0}" = "1" ]; then FORCE_FLAG="--force"; fi

if [ "$BUDGET" = "mid" ]; then
  ARMS="${ARMS:-2l-p1 2l-p0-wide 2l-p1-e2-d512k16}"
  OUT="$ROOT/runs/plastic_8k_2l_e2/exploratory_mid_snapshot"
  STAGES="${STAGES/snapshot/}"; STAGES="snapshot $STAGES"
else
  ARMS="${ARMS:-2l-p1-e2-d512k16 2l-p1-e2-d256k16 2l-p0-wide}"
  OUT="$ROOT/runs/plastic_8k_2l_e2/fast"
fi
mkdir -p "$OUT"
LOG="$OUT/run.log"
echo "[$(date '+%F %T')] ==== E2b START budget=$BUDGET chunk=${CHUNK}s arms=[$ARMS] stages=[$STAGES] ====" >> "$LOG"

is_done() {
  local arm="$1"
  [ -f "$OUT/$arm/train.json" ] && grep -q '"completed": true' "$OUT/$arm/train.json"
}
is_bio() {
  case "$1" in
    2l-p1|2l-p1-e2-d512k16|2l-p1-e2-d256k16) return 0 ;;
    *) return 1 ;;
  esac
}
is_new_arm() {
  case "$1" in
    2l-p1-e2-d512k16|2l-p1-e2-d256k16|2l-p0-wide) return 0 ;;
    *) return 1 ;;
  esac
}
plugs_for() {
  # fast smoke: d512 plugs only (plumbing); mid: all bio arms get the full plug set
  if [ "$BUDGET" = "mid" ]; then
    echo "${PLUGS:-gateoff gate1 stateoff randomwrite}"
  else
    case "$1" in
      2l-p1-e2-d512k16) echo "${PLUGS:-gateoff stateoff randomwrite}" ;;
      *) echo "" ;;
    esac
  fi
}

if echo "$STAGES" | grep -qw leakage; then
  if [ -f "$ROOT/runs/plastic_8k_2l_e2/leakage_2l_e2.json" ] && [ "${FORCE:-0}" != "1" ]; then
    echo "[$(date '+%F %T')] leakage exists, skipping" >> "$LOG"
  else
    $PY plastic_8k_2l_e2.py leakage >> "$LOG" 2>&1 || { echo "leakage FAILED" >> "$LOG"; exit 1; }
  fi
fi

if echo "$STAGES" | grep -qw snapshot && [ "$BUDGET" = "mid" ]; then
  echo "[$(date '+%F %T')] ===== SNAPSHOT mid =====" >> "$LOG"
  $PY plastic_8k_2l_e2.py snapshot-mid $FORCE_FLAG >> "$LOG" 2>&1
  rc=$?
  echo "[$(date '+%F %T')] snapshot rc=$rc" >> "$LOG"
  if [ "$rc" != "0" ]; then exit 1; fi
fi

if echo "$STAGES" | grep -qw train; then
  for arm in $ARMS; do
    # fast: parent reference arms are reused read-only, never retrained
    if [ "$BUDGET" = "fast" ] && ! is_new_arm "$arm"; then
      echo "[$(date '+%F %T')] fast: reusing parent reference $arm (not trained)" >> "$LOG"
      continue
    fi
    echo "[$(date '+%F %T')] ===== TRAIN $arm [$BUDGET] =====" >> "$LOG"
    if ! is_done "$arm"; then
      while true; do
        if is_done "$arm"; then break; fi
        echo "[$(date '+%F %T')] chunk start $arm" >> "$LOG"
        $PY plastic_8k_2l_e2.py train --arm "$arm" --budget "$BUDGET" --resume --max-seconds "$CHUNK" >> "$LOG" 2>&1
        rc=$?
        echo "[$(date '+%F %T')] chunk end $arm rc=$rc" >> "$LOG"
        if is_done "$arm"; then break; fi
        if [ "$rc" != "0" ]; then echo "[$(date '+%F %T')] chunk FAILED $arm rc=$rc" >> "$LOG"; exit 1; fi
        sleep "$COOL"
      done
    fi
    echo "[$(date '+%F %T')] $arm train complete (or already done)" >> "$LOG"
  done
fi

if echo "$STAGES" | grep -qw val; then
  for arm in $ARMS; do
    if [ "$BUDGET" = "fast" ] && ! is_new_arm "$arm"; then continue; fi
    $PY plastic_8k_2l_e2.py val --arm "$arm" --budget "$BUDGET" >> "$LOG" 2>&1
    echo "[$(date '+%F %T')] val $arm rc=$?" >> "$LOG"
  done
fi

if echo "$STAGES" | grep -qw eval; then
  for arm in $ARMS; do
    if [ "$BUDGET" = "fast" ] && ! is_new_arm "$arm"; then
      echo "[$(date '+%F %T')] fast: parent reference $arm eval reused read-only" >> "$LOG"
      continue
    fi
    echo "[$(date '+%F %T')] ===== EVAL $arm [$BUDGET] =====" >> "$LOG"
    $PY plastic_8k_2l_e2.py eval --arm "$arm" --budget "$BUDGET" $FORCE_FLAG >> "$LOG" 2>&1
    rc=$?
    echo "[$(date '+%F %T')] eval $arm rc=$rc" >> "$LOG"
    if [ "$rc" != "0" ]; then echo "[$(date '+%F %T')] eval FAILED $arm rc=$rc" >> "$LOG"; exit 1; fi
    if is_bio "$arm"; then
      for plug in $(plugs_for "$arm"); do
        $PY plastic_8k_2l_e2.py eval --arm "$arm" --budget "$BUDGET" --plug "$plug" $FORCE_FLAG >> "$LOG" 2>&1
        rc=$?
        echo "[$(date '+%F %T')] eval $arm@$plug rc=$rc" >> "$LOG"
        if [ "$rc" != "0" ]; then echo "[$(date '+%F %T')] eval plug FAILED $arm@$plug rc=$rc" >> "$LOG"; exit 1; fi
      done
    fi
    echo "[$(date '+%F %T')] $arm eval (+plugs) done" >> "$LOG"
  done
fi

if echo "$STAGES" | grep -qw summarize; then
  echo "[$(date '+%F %T')] ===== SUMMARIZE $BUDGET =====" >> "$LOG"
  if [ "$BUDGET" = "mid" ]; then
    $PY plastic_8k_2l_e2.py summarize --budget "$BUDGET" --arms "$ARMS" >> "$LOG" 2>&1
  else
    $PY plastic_8k_2l_e2.py summarize --budget "$BUDGET" >> "$LOG" 2>&1
  fi
  echo "[$(date '+%F %T')] summarize rc=$?" >> "$LOG"
fi

echo "[$(date '+%F %T')] ==== E2b DONE budget=$BUDGET ====" >> "$LOG"
