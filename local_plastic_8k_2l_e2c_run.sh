#!/usr/bin/env bash
# Local chunked runner for E2c: in-model associative recall bridge (card t_7da4e6d9).
# Local only: no rent, no push.
# - fast = pre-registered smoke (300 steps, 1,228,800 tokens, all 5 arms, label
#          FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE)
# - mid  = EXPLORATORY, NOT pre-registered (4,883 steps, 20,000,768 tokens, isolated
#          snapshot); run ONLY if the pre-registered fast learnability gate passed
# Training slices <= 150 s with --resume and >= 20 s cooling; eval/summarize separate.
# Usage:
#   bash local_plastic_8k_2l_e2c_run.sh                    # fast, all stages
#   STAGES="train" bash local_plastic_8k_2l_e2c_run.sh
#   STAGES="eval summarize" bash local_plastic_8k_2l_e2c_run.sh
#   BUDGET=mid ARMS="2l-p1 2l-p0-wide 2l-p1-e2-d512k16" bash local_plastic_8k_2l_e2c_run.sh
set -uo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT" || exit 1
PY="${PY:-python3.13}"
BUDGET="${BUDGET:-fast}"
CHUNK="${CHUNK_SECONDS:-150}"
COOL="${COOL_SECONDS:-25}"
STAGES="${STAGES:-audit probe train eval summarize}"
FORCE_FLAG=""
if [ "${FORCE:-0}" = "1" ]; then FORCE_FLAG="--force"; fi

if [ "$BUDGET" = "mid" ]; then
  ARMS="${ARMS:-2l-p1 2l-p0-wide 2l-p1-e2-d512k16}"
  OUT="$ROOT/runs/plastic_8k_2l_e2c/exploratory_mid_snapshot"
  STAGES="snapshot $STAGES"
else
  ARMS="${ARMS:-2l-p0 2l-p0-wide 2l-p1 2l-p1-e2-d256k16 2l-p1-e2-d512k16}"
  OUT="$ROOT/runs/plastic_8k_2l_e2c/fast"
fi
mkdir -p "$OUT"
LOG="$OUT/run.log"
echo "[$(date '+%F %T')] ==== E2c START budget=$BUDGET chunk=${CHUNK}s cool=${COOL}s arms=[$ARMS] stages=[$STAGES] ====" >> "$LOG"

is_done() {
  [ -f "$OUT/$1/train.json" ] && grep -q '"completed": true' "$OUT/$1/train.json"
}
is_bio() {
  case "$1" in
    2l-p1|2l-p1-e2-d512k16|2l-p1-e2-d256k16) return 0 ;;
    *) return 1 ;;
  esac
}

if echo "$STAGES" | grep -qw audit; then
  if [ -f "$ROOT/runs/plastic_8k_2l_e2c/audit_2l_e2c.json" ] && [ "${FORCE:-0}" != "1" ]; then
    echo "[$(date '+%F %T')] audit exists, skipping" >> "$LOG"
  else
    echo "[$(date '+%F %T')] ===== AUDIT =====" >> "$LOG"
    $PY plastic_8k_2l_e2c.py audit >> "$LOG" 2>&1 || { echo "audit FAILED" >> "$LOG"; exit 1; }
  fi
fi

if echo "$STAGES" | grep -qw probe; then
  if [ -f "$ROOT/runs/plastic_8k_2l_e2c/probe_e2c.json" ] && [ "${FORCE:-0}" != "1" ]; then
    echo "[$(date '+%F %T')] probe exists, skipping" >> "$LOG"
  else
    echo "[$(date '+%F %T')] ===== PROBE =====" >> "$LOG"
    $PY plastic_8k_2l_e2c.py probe >> "$LOG" 2>&1 || { echo "probe FAILED" >> "$LOG"; exit 1; }
  fi
fi

if echo "$STAGES" | grep -qw snapshot && [ "$BUDGET" = "mid" ]; then
  echo "[$(date '+%F %T')] ===== SNAPSHOT mid =====" >> "$LOG"
  $PY plastic_8k_2l_e2c.py snapshot-mid >> "$LOG" 2>&1
  rc=$?
  echo "[$(date '+%F %T')] snapshot rc=$rc" >> "$LOG"
  if [ "$rc" != "0" ]; then exit 1; fi
fi

if echo "$STAGES" | grep -qw train; then
  for arm in $ARMS; do
    echo "[$(date '+%F %T')] ===== TRAIN $arm [$BUDGET] =====" >> "$LOG"
    if ! is_done "$arm"; then
      while true; do
        if is_done "$arm"; then break; fi
        echo "[$(date '+%F %T')] chunk start $arm" >> "$LOG"
        $PY plastic_8k_2l_e2c.py train --arm "$arm" --budget "$BUDGET" --resume --max-seconds "$CHUNK" >> "$LOG" 2>&1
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
    echo "[$(date '+%F %T')] ===== EVAL $arm [$BUDGET] =====" >> "$LOG"
    $PY plastic_8k_2l_e2c.py eval --arm "$arm" --budget "$BUDGET" $FORCE_FLAG >> "$LOG" 2>&1
    rc=$?
    echo "[$(date '+%F %T')] eval $arm rc=$rc" >> "$LOG"
    if [ "$rc" != "0" ]; then echo "[$(date '+%F %T')] eval FAILED $arm rc=$rc" >> "$LOG"; exit 1; fi
    if is_bio "$arm"; then
      for plug in ${PLUGS:-stateoff gateoff gate1 randomwrite}; do
        $PY plastic_8k_2l_e2c.py eval --arm "$arm" --budget "$BUDGET" --plug "$plug" $FORCE_FLAG >> "$LOG" 2>&1
        rc=$?
        echo "[$(date '+%F %T')] eval $arm@$plug rc=$rc" >> "$LOG"
        if [ "$rc" != "0" ]; then echo "[$(date '+%F %T')] eval plug FAILED $arm@$plug rc=$rc" >> "$LOG"; exit 1; fi
        sleep 5
      done
    fi
    sleep 10
  done
fi

if echo "$STAGES" | grep -qw summarize; then
  echo "[$(date '+%F %T')] ===== SUMMARIZE $BUDGET =====" >> "$LOG"
  $PY plastic_8k_2l_e2c.py summarize --budget "$BUDGET" --arms "$ARMS" >> "$LOG" 2>&1
  echo "[$(date '+%F %T')] summarize rc=$?" >> "$LOG"
fi

echo "[$(date '+%F %T')] ==== E2c DONE budget=$BUDGET ====" >> "$LOG"
