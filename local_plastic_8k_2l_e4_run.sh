#!/usr/bin/env bash
# Local chunked runner for E4: tag-and-capture synaptic cascade (card t_9ed5e777).
# Local only: no rent, no push.
# - fast = pre-registered smoke (300 steps, 1,843,200 tokens, 5 arms, label
#          FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE; contains the learnability gate)
# - mid  = EXPLORATORY, NOT pre-registered (3,255 steps, 19,998,720 tokens, isolated
#          snapshot); run ONLY if the pre-registered fast learnability gate passed.
# Training slices <= 150 s with --resume and >= 20-30 s cooling; eval/diag/summarize separate.
# Usage:
#   bash local_plastic_8k_2l_e4_run.sh                    # fast, all stages
#   STAGES="audit probe" bash local_plastic_8k_2l_e4_run.sh
#   STAGES="train" bash local_plastic_8k_2l_e4_run.sh
#   STAGES="eval diag summarize" bash local_plastic_8k_2l_e4_run.sh
#   BUDGET=mid STAGES="snapshot train eval diag summarize" bash local_plastic_8k_2l_e4_run.sh
set -uo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT" || exit 1
PY="${PY:-python3.13}"
BUDGET="${BUDGET:-fast}"
CHUNK="${CHUNK_SECONDS:-150}"
COOL="${COOL_SECONDS:-25}"
STAGES="${STAGES:-audit probe train eval diag summarize}"
FORCE_FLAG=""
if [ "${FORCE:-0}" = "1" ]; then FORCE_FLAG="--force"; fi

ARMS="${ARMS:-2l-p0 2l-p1 e4-cascade e4-tag-only e4-single}"
DIAG_ARMS="${DIAG_ARMS:-e4-cascade e4-tag-only e4-single}"

if [ "$BUDGET" = "mid" ]; then
  OUT="$ROOT/runs/plastic_8k_2l_e4/exploratory_mid_snapshot"
  STAGES="snapshot $STAGES"
else
  OUT="$ROOT/runs/plastic_8k_2l_e4/fast"
fi
mkdir -p "$OUT"
LOG="$OUT/run.log"
echo "[$(date '+%F %T')] ==== E4 START budget=$BUDGET chunk=${CHUNK}s cool=${COOL}s arms=[$ARMS] stages=[$STAGES] ====" >> "$LOG"

is_done() {
  [ -f "$OUT/$1/train.json" ] && grep -q '"completed": true' "$OUT/$1/train.json"
}

if echo "$STAGES" | grep -qw audit; then
  if [ -f "$ROOT/runs/plastic_8k_2l_e4/audit_2l_e4.json" ] && [ "${FORCE:-0}" != "1" ]; then
    echo "[$(date '+%F %T')] audit exists, skipping" >> "$LOG"
  else
    echo "[$(date '+%F %T')] ===== AUDIT =====" >> "$LOG"
    $PY plastic_8k_2l_e4.py audit >> "$LOG" 2>&1 || { echo "audit FAILED" >> "$LOG"; exit 1; }
  fi
fi

if echo "$STAGES" | grep -qw probe; then
  if [ -f "$ROOT/runs/plastic_8k_2l_e4/probe_e4.json" ] && [ "${FORCE:-0}" != "1" ]; then
    echo "[$(date '+%F %T')] probe exists, skipping" >> "$LOG"
  else
    echo "[$(date '+%F %T')] ===== PROBE =====" >> "$LOG"
    $PY plastic_8k_2l_e4.py probe >> "$LOG" 2>&1 || { echo "probe FAILED" >> "$LOG"; exit 1; }
  fi
fi

if echo "$STAGES" | grep -qw snapshot && [ "$BUDGET" = "mid" ]; then
  echo "[$(date '+%F %T')] ===== SNAPSHOT mid =====" >> "$LOG"
  $PY plastic_8k_2l_e4.py snapshot-mid >> "$LOG" 2>&1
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
        $PY plastic_8k_2l_e4.py train --arm "$arm" --budget "$BUDGET" --resume --max-seconds "$CHUNK" >> "$LOG" 2>&1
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
    $PY plastic_8k_2l_e4.py eval --arm "$arm" --budget "$BUDGET" $FORCE_FLAG >> "$LOG" 2>&1
    rc=$?
    echo "[$(date '+%F %T')] eval $arm rc=$rc" >> "$LOG"
    if [ "$rc" != "0" ]; then echo "[$(date '+%F %T')] eval FAILED $arm rc=$rc" >> "$LOG"; exit 1; fi
    sleep 5
  done
fi

if echo "$STAGES" | grep -qw diag; then
  echo "[$(date '+%F %T')] ===== DIAG lag_curve [$BUDGET] arms=[$DIAG_ARMS] =====" >> "$LOG"
  $PY plastic_8k_2l_e4.py diag --budget "$BUDGET" --arms "$DIAG_ARMS" $FORCE_FLAG >> "$LOG" 2>&1
  rc=$?
  echo "[$(date '+%F %T')] diag rc=$rc" >> "$LOG"
  if [ "$rc" != "0" ]; then echo "[$(date '+%F %T')] diag FAILED rc=$rc" >> "$LOG"; exit 1; fi
fi

if echo "$STAGES" | grep -qw summarize; then
  echo "[$(date '+%F %T')] ===== SUMMARIZE $BUDGET =====" >> "$LOG"
  $PY plastic_8k_2l_e4.py summarize --budget "$BUDGET" --arms "$ARMS" >> "$LOG" 2>&1
  echo "[$(date '+%F %T')] summarize rc=$?" >> "$LOG"
fi

echo "[$(date '+%F %T')] ==== E4 DONE budget=$BUDGET ====" >> "$LOG"
