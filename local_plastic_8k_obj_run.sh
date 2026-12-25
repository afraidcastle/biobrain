#!/usr/bin/env bash
# Local runner for 6L/8k objective repair (card t_14581379). LOCAL ONLY: no rent, no push.
# Local stages only: config mirror, refs check, episode-probe build, audit/leakage (leakage 0),
# CPU tiny sanity/objective-gradient checks, and a SHORT non-evidential GPU smoke
# (default 60 steps x 4 arms; constant lr 5e-4). The pre-registered 280M-token arms are NOT
# trained locally — use rental_obj_run.sh on a rented RTX 4090.
# Usage:
#   bash local_plastic_8k_obj_run.sh                     # all local stages
#   STAGES="audit" bash local_plastic_8k_obj_run.sh
#   STAGES="smoke" SMOKE_STEPS=40 bash local_plastic_8k_obj_run.sh
set -uo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT" || exit 1
PY="${PY:-python3.13}"
STAGES="${STAGES:-config refs probe-build audit sanity smoke}"
SMOKE_STEPS="${SMOKE_STEPS:-60}"
DEVICE="${DEVICE:-cuda}"
ART="runs/plastic_8k_obj"
mkdir -p "$ART"
LOG="$ART/local_run.log"
say() { echo "[$(date '+%F %T')] [p8-obj-local] $*" | tee -a "$LOG"; }
run() { echo "\$ $*" >> "$LOG"; "$@" 2>&1 | tee -a "$LOG"; }

if echo "$STAGES" | grep -qw config; then
  say "===== CONFIG MIRROR ====="
  run $PY plastic_8k_obj.py config || { say "config FAILED"; exit 1; }
fi
if echo "$STAGES" | grep -qw refs; then
  say "===== REFS (frozen shas + parent p0 reference) ====="
  run $PY plastic_8k_obj.py refs || { say "refs FAILED"; exit 1; }
fi
if echo "$STAGES" | grep -qw probe-build; then
  say "===== EPISODE PROBE BUILD ====="
  run $PY plastic_8k_obj.py probe-build || { say "probe-build FAILED"; exit 1; }
fi
if echo "$STAGES" | grep -qw audit; then
  say "===== AUDIT / LEAKAGE 0 ====="
  run $PY plastic_8k_obj.py audit || { say "audit FAILED"; exit 1; }
fi
if echo "$STAGES" | grep -qw sanity; then
  say "===== CPU TINY SANITY + OBJECTIVE CHECKS ====="
  run $PY plastic_8k_obj.py sanity || { say "sanity FAILED"; exit 1; }
fi
if echo "$STAGES" | grep -qw smoke; then
  say "===== SHORT NON-EVIDENTIAL GPU SMOKE (${SMOKE_STEPS} steps x 4 arms, device=$DEVICE) ====="
  run $PY plastic_8k_obj.py smoke --steps "$SMOKE_STEPS" --device "$DEVICE" || { say "smoke FAILED"; exit 1; }
fi
say "DONE (local stages only; full 280M-token arms -> rental_obj_run.sh on a rented RTX 4090)"
