#!/usr/bin/env bash
# Local runner for E12 — multi-fact binding/capacity repair for the selective memory-token
# interface on 2L/8k language (card t_6924547d). Local only: no rent, no push.
#   * fast gate on the laptop (worker): 300 steps x 4 arms = 1,228,800 tokens/arm,
#     label FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE.
#   * operator full run on the Windows RTX 3050 4 GB: 34,179 steps x 4 arms = 139,997,184
#     tokens/arm, chunked 150 s slices + ~25 s cooling, resumable from 250-step checkpoints
#     ($0; the init-digest pins are Windows-torch specific, so no rental is needed).
# Usage:
#   bash local_plastic_8k_2l_e12_run.sh                              # fast, all stages
#   BUDGET=full bash local_plastic_8k_2l_e12_run.sh --device cuda    # operator full (chunked)
#   STAGES="sanity leakage audit" bash local_plastic_8k_2l_e12_run.sh
#   STAGES="train" BUDGET=full bash local_plastic_8k_2l_e12_run.sh
#   STAGES="val eval eval-fact summarize" BUDGET=full bash local_plastic_8k_2l_e12_run.sh
set -uo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT" || exit 1

PY="${PY:-python3.13}"
BUDGET="${BUDGET:-fast}"
CHUNK="${CHUNK_SECONDS:-150}"
COOL="${COOL_SECONDS:-25}"
DEVICE="${DEVICE:-cuda}"
STAGES="${STAGES:-sanity leakage audit snapshot smoke train val eval eval-fact summarize}"
FORCE_FLAG=""
if [ "${FORCE:-0}" = "1" ]; then FORCE_FLAG="--force"; fi

# optional --budget / --device CLI flags
while [ $# -gt 0 ]; do
  case "$1" in
    --budget) BUDGET="${2:-}"; shift 2 ;;
    --budget=*) BUDGET="${1#--budget=}"; shift ;;
    --device) DEVICE="${2:-}"; shift 2 ;;
    --device=*) DEVICE="${1#--device=}"; shift ;;
    --chunk-seconds) CHUNK="${2:-}"; shift 2 ;;
    --cool-seconds) COOL="${2:-}"; shift 2 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done
case "$BUDGET" in fast|full) ;; *) echo "unknown budget $BUDGET (use fast|full)" >&2; exit 2 ;; esac

ARMS="${ARMS:-e12-slot-mem e12-slot-mem-shuffled e12-cond-mem-k16 e12-plain}"

OUT="$ROOT/runs/plastic_8k_2l_e12/$BUDGET"
mkdir -p "$OUT"
LOG="$OUT/run.log"
say() { echo "[$(date '+%F %T')] [e12-local] $*" | tee -a "$LOG"; }

is_done() {
  [ -f "$OUT/$1/train.json" ] && grep -q '"completed": true' "$OUT/$1/train.json"
}

plugs_for() {
  case "$1" in
    e12-slot-mem) echo "memoff forced_mem" ;;
    *) echo "memoff" ;;
  esac
}

say "==== E12 START budget=$BUDGET device=$DEVICE chunk=${CHUNK}s cool=${COOL}s arms=[$ARMS] stages=[$STAGES] ===="

if echo "$STAGES" | grep -qw sanity; then
  say "===== SANITY (tiny CPU) ======"
  $PY plastic_8k_2l_e12.py sanity >> "$LOG" 2>&1 || { say "sanity FAILED"; exit 1; }
fi

if echo "$STAGES" | grep -qw leakage; then
  if [ -f "$ROOT/runs/plastic_8k_2l_e12/leakage_e12.json" ] && [ "${FORCE:-0}" != "1" ]; then
    say "leakage_e12.json exists, skipping"
  else
    say "===== LEAKAGE ======"
    $PY plastic_8k_2l_e12.py leakage >> "$LOG" 2>&1 || { say "leakage FAILED"; exit 1; }
  fi
fi

if echo "$STAGES" | grep -qw audit; then
  if [ -f "$ROOT/runs/plastic_8k_2l_e12/audit_2l_e12.json" ] && [ "${FORCE:-0}" != "1" ]; then
    say "audit exists, skipping (FORCE=1 to recompute)"
  else
    say "===== AUDIT ======"
    $PY plastic_8k_2l_e12.py audit >> "$LOG" 2>&1 || { say "audit FAILED"; exit 1; }
  fi
fi

if [ "$BUDGET" = "full" ] && echo "$STAGES" | grep -qw snapshot; then
  say "===== FULL SNAPSHOT ====="
  $PY plastic_8k_2l_e12.py snapshot-full >> "$LOG" 2>&1 || { say "snapshot-full FAILED"; exit 1; }
fi

if echo "$STAGES" | grep -qw smoke; then
  say "===== SMOKE [$DEVICE] (4 steps x 4 arms) ====="
  $PY plastic_8k_2l_e12.py smoke --device "$DEVICE" >> "$LOG" 2>&1 || say "smoke failed (non-fatal)"
fi

if echo "$STAGES" | grep -qw train; then
  for arm in $ARMS; do
    say "===== TRAIN $arm [$BUDGET] ====="
    if ! is_done "$arm"; then
      while true; do
        if is_done "$arm"; then break; fi
        say "chunk start $arm"
        $PY plastic_8k_2l_e12.py train --arm "$arm" --budget "$BUDGET" --device "$DEVICE" --resume --max-seconds "$CHUNK" >> "$LOG" 2>&1
        rc=$?
        say "chunk end $arm rc=$rc"
        if is_done "$arm"; then break; fi
        if [ "$rc" != "0" ]; then say "chunk FAILED $arm rc=$rc"; exit 1; fi
        sleep "$COOL"
      done
    fi
    say "$arm train complete (or already done)"
    sleep 5
  done
fi

if echo "$STAGES" | grep -qw val; then
  for arm in $ARMS; do
    say "===== VAL $arm [$BUDGET] ====="
    $PY plastic_8k_2l_e12.py val --arm "$arm" --budget "$BUDGET" --device "$DEVICE" $FORCE_FLAG >> "$LOG" 2>&1
    rc=$?
    say "val $arm rc=$rc"
    if [ "$rc" != "0" ]; then say "val FAILED $arm rc=$rc"; exit 1; fi
    sleep 5
  done
fi

if echo "$STAGES" | grep -qw eval; then
  for arm in $ARMS; do
    say "===== EVAL $arm [$BUDGET] ====="
    $PY plastic_8k_2l_e12.py eval --arm "$arm" --budget "$BUDGET" --device "$DEVICE" $FORCE_FLAG >> "$LOG" 2>&1
    rc=$?
    say "eval $arm rc=$rc"
    if [ "$rc" != "0" ]; then say "eval FAILED $arm rc=$rc"; exit 1; fi
    for plug in $(plugs_for "$arm"); do
      say "===== EVAL $arm @ $plug [$BUDGET] ====="
      $PY plastic_8k_2l_e12.py eval --arm "$arm" --plug "$plug" --budget "$BUDGET" --device "$DEVICE" $FORCE_FLAG >> "$LOG" 2>&1
      rc=$?
      say "eval $arm@$plug rc=$rc"
      if [ "$rc" != "0" ]; then say "eval FAILED $arm@$plug rc=$rc"; exit 1; fi
    done
    sleep 5
  done
fi

if echo "$STAGES" | grep -qw eval-fact; then
  for arm in $ARMS; do
    say "===== EVAL-FACT $arm [$BUDGET] ====="
    $PY plastic_8k_2l_e12.py eval-fact --arm "$arm" --budget "$BUDGET" --device "$DEVICE" $FORCE_FLAG >> "$LOG" 2>&1
    rc=$?
    say "eval-fact $arm rc=$rc"
    if [ "$rc" != "0" ]; then say "eval-fact FAILED $arm rc=$rc"; exit 1; fi
    sleep 5
  done
fi

if echo "$STAGES" | grep -qw summarize; then
  say "===== SUMMARIZE $BUDGET ====="
  $PY plastic_8k_2l_e12.py summarize --budget "$BUDGET" >> "$LOG" 2>&1
  rc=$?
  say "summarize rc=$rc"
  if [ "$rc" != "0" ]; then say "summarize FAILED"; exit 1; fi
fi

say "==== E12 DONE ($STAGES) ===="
tail -n 25 "$LOG"
