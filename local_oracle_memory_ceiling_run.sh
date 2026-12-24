#!/usr/bin/env bash
# Local chunked runner for E1 oracle-memory ceiling (card t_d0b7cb05).
# - trains each arm in <=150 s chunks with --resume until completed (fast = pre-registered
#   smoke; mid = exploratory isolated snapshot, NOT pre-registered)
# - evaluates held-out dev oracle examples (4 conditions) + frozen 8k dev ruler v1
# - evaluates plug-ins for plastic arms (gateoff gate1 stateoff randomwrite)
# - summarizes to oracle_memory_ceiling_results_<budget>.{json,md}
# Resumable (skips completed stages / existing eval files). No rental, no push. RTX 3050 4 GB.
#
# Usage:
#   bash local_oracle_memory_ceiling_run.sh                 # fast, all stages
#   BUDGET=mid bash local_oracle_memory_ceiling_run.sh      # exploratory mid snapshot
#   STAGES="eval summarize" bash local_oracle_memory_ceiling_run.sh
#   FORCE=1 ...                                             # re-run existing evals
set -uo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT" || exit 1
PY="${PY:-python3.13}"
BUDGET="${BUDGET:-fast}"
CHUNK="${CHUNK_SECONDS:-150}"
COOL="${COOL_SECONDS:-5}"
STAGES="${STAGES:-train eval summarize}"
FORCE_FLAG=""
if [ "${FORCE:-0}" = "1" ]; then FORCE_FLAG="--force"; fi
if [ "$BUDGET" = "mid" ]; then
  ARMS="${ARMS:-oracle-2l-p0 oracle-2l-p1}"
  OUT="$ROOT/runs/oracle_memory_ceiling/exploratory_mid_snapshot"
else
  ARMS="${ARMS:-oracle-2l-p0 oracle-2l-p1 oracle-2l-p1-replace}"
  OUT="$ROOT/runs/oracle_memory_ceiling/fast"
fi
PLUGS="${PLUGS:-gateoff gate1 stateoff randomwrite}"
mkdir -p "$OUT"
LOG="$OUT/run.log"
echo "[$(date '+%F %T')] ==== E1 oracle-memory ceiling START budget=$BUDGET chunk=${CHUNK}s arms=[$ARMS] stages=[$STAGES] ====" >> "$LOG"

is_done() {
  local arm="$1"
  [ -f "$OUT/$arm/train.json" ] && grep -q '\"completed\": true' "$OUT/$arm/train.json"
}
is_plastic() {
  case "$1" in
    oracle-2l-p1|oracle-2l-p1-replace) return 0 ;;
    *) return 1 ;;
  esac
}

if echo "$STAGES" | grep -qw train; then
  for arm in $ARMS; do
    echo "[$(date '+%F %T')] ===== TRAIN $arm [$BUDGET] =====" >> "$LOG"
    if ! is_done "$arm"; then
      while true; do
        if is_done "$arm"; then break; fi
        echo "[$(date '+%F %T')] chunk start $arm" >> "$LOG"
        $PY oracle_memory_ceiling.py train --arm "$arm" --budget "$BUDGET" --resume --max-seconds "$CHUNK" >> "$LOG" 2>&1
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

if echo "$STAGES" | grep -qw eval; then
  for arm in $ARMS; do
    echo "[$(date '+%F %T')] ===== EVAL $arm [$BUDGET] =====" >> "$LOG"
    $PY oracle_memory_ceiling.py eval --arm "$arm" --budget "$BUDGET" $FORCE_FLAG >> "$LOG" 2>&1
    rc=$?
    echo "[$(date '+%F %T')] eval $arm rc=$rc" >> "$LOG"
    if [ "$rc" != "0" ]; then echo "[$(date '+%F %T')] eval FAILED $arm rc=$rc" >> "$LOG"; exit 1; fi
    if is_plastic "$arm"; then
      for plug in $PLUGS; do
        $PY oracle_memory_ceiling.py eval --arm "$arm" --budget "$BUDGET" --plug "$plug" $FORCE_FLAG >> "$LOG" 2>&1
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
  $PY oracle_memory_ceiling.py summarize --budget "$BUDGET" >> "$LOG" 2>&1
  rc=$?
  echo "[$(date '+%F %T')] summarize rc=$rc" >> "$LOG"
fi

echo "[$(date '+%F %T')] ==== E1 oracle-memory ceiling DONE budget=$BUDGET ====" >> "$LOG"
