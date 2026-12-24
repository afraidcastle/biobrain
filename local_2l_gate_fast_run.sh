#!/usr/bin/env bash
# Local chunked fast-budget runner for the 2L gate-selectivity rerun (card t_a1582744).
# - waits for the live mid-budget 2L job (isolated snapshot) to finish before touching the GPU
# - trains each new arm in <=150 s chunks with --resume until completed
# - then val, frozen-ruler eval (learned + plugs), summarize, post-hoc gate selectivity
# No rental, no push. Local RTX 3050 (4 GB). Resumable: skips completed stages.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT" || exit 1
PY="${PY:-python3.13}"
BUDGET="${BUDGET:-fast}"
CHUNK="${CHUNK_SECONDS:-150}"
COOL="${COOL_SECONDS:-10}"
ARMS="${ARMS:-p1_gate5x p1_gate10x p1_gate5x_noneg}"
GATE_ARMS_ALL="${GATE_ARMS_ALL:-2l-p1 p1_gate5x p1_gate10x p1_gate5x_noneg}"
MID_LOG="${MID_LOG:-$ROOT/_plastic_8k_2l_local/plastic_8k_2l/runs/plastic_8k_2l/mid_chunked.log}"
WAIT_MID="${WAIT_MID:-1}"
WAIT_MAX_S="${WAIT_MAX_S:-9000}"
OUT="$ROOT/runs/plastic_8k_2l_gate"
LOG="$OUT/fast_run.log"
mkdir -p "$OUT"
echo "[$(date '+%F %T')] ==== 2L GATE fast run START (budget=$BUDGET chunk=${CHUNK}s arms=$ARMS) ====" >> "$LOG"

if [ "$WAIT_MID" = "1" ]; then
  waited=0
  while [ -f "$MID_LOG" ] && ! grep -q "ALL 2L MID ARMS DONE" "$MID_LOG"; do
    if [ "$waited" -ge "$WAIT_MAX_S" ]; then
      echo "[$(date '+%F %T')] waited ${waited}s for mid job; proceeding anyway" >> "$LOG"
      break
    fi
    echo "[$(date '+%F %T')] waiting for live mid 2L job (waited ${waited}s)" >> "$LOG"
    sleep 60
    waited=$((waited + 60))
  done
  echo "[$(date '+%F %T')] mid job done/absent (waited ${waited}s) -> GPU free for gate arms" >> "$LOG"
fi

is_done() {
  local arm="$1"
  [ -f "$OUT/$BUDGET/$arm/train.json" ] && grep -q '"completed": true' "$OUT/$BUDGET/$arm/train.json"
}

for arm in $ARMS; do
  echo "[$(date '+%F %T')] ===== ARM $arm =====" >> "$LOG"
  if ! is_done "$arm"; then
    while true; do
      if is_done "$arm"; then break; fi
      echo "[$(date '+%F %T')] chunk start $arm" >> "$LOG"
      $PY plastic_8k_2l_gate.py train --arm "$arm" --budget "$BUDGET" --resume --max-seconds "$CHUNK" >> "$LOG" 2>&1
      rc=$?
      echo "[$(date '+%F %T')] chunk end $arm rc=$rc" >> "$LOG"
      if is_done "$arm"; then break; fi
      if [ "$rc" != "0" ]; then echo "[$(date '+%F %T')] chunk FAILED $arm rc=$rc" >> "$LOG"; exit 1; fi
      sleep "$COOL"
    done
  fi
  echo "[$(date '+%F %T')] $arm train complete; val+eval+plugs" >> "$LOG"
  $PY plastic_8k_2l_gate.py val --arm "$arm" --budget "$BUDGET" >> "$LOG" 2>&1
  $PY plastic_8k_2l_gate.py eval --arm "$arm" --budget "$BUDGET" >> "$LOG" 2>&1
  for plug in stateoff gateoff gate1 randomwrite; do
    $PY plastic_8k_2l_gate.py eval --arm "$arm" --budget "$BUDGET" --plug "$plug" >> "$LOG" 2>&1
  done
  echo "[$(date '+%F %T')] $arm val+eval+plugs done" >> "$LOG"
done

echo "[$(date '+%F %T')] summarize $BUDGET" >> "$LOG"
$PY plastic_8k_2l_gate.py summarize --budget "$BUDGET" >> "$LOG" 2>&1

echo "[$(date '+%F %T')] post-hoc gate selectivity ($GATE_ARMS_ALL)" >> "$LOG"
$PY posthoc_gate_selectivity_2l_gate.py --budget "$BUDGET" --arms $GATE_ARMS_ALL >> "$LOG" 2>&1

echo "[$(date '+%F %T')] ALL 2L GATE ARMS DONE" >> "$LOG"
