#!/usr/bin/env bash
# rental_e6_run.sh — one-shot GPU-host (rental) runner for E6 bidirectional consolidation +
# capture-on-replay + metaplasticity (card t_b8deb988). Trains the 4 new E6 arms, evaluates
# every standard condition/plug plus the arm-specific mechanism control conditions, and
# summarizes against the 10 read-only reference arms (E3: 2l-p0, 2l-p1, e3-engram-replay,
# e3-engram-matched; E3b: e3b-replay-detach, e3b-replay-frozen-fast, e3b-replay-signal; E3c:
# e3c-capture-slow, e3c-capture-learned, e3c-capture-off; their eval JSONs + train.json are
# bundled under runs/... and _archive/remote_e3c_20261225/... and sha256-verified before any
# work starts). No rental spend by the worker.
#
# Default budget is "mid" (exploratory mid: 4,883 steps x 4,096 = 20,000,768 tokens per arm,
# isolated snapshot, NOT pre-registered evidence). Pass --budget fast for the 300-step smoke.
# Runs on --device cuda by default.
#
# Usage (from the unpacked bundle root, e.g. on a Vast.ai RTX 4090):
#   bash rental_e6_run.sh                        # mid, cuda, all stages, resumable
#   bash rental_e6_run.sh --budget fast          # fast smoke on the GPU host
#   bash rental_e6_run.sh --device cuda --force  # re-run evals/summary even if present
#   bash rental_e6_run.sh --chunked              # chunked training (MAX_SECONDS slices)
#   bash rental_e6_run.sh --skip-audit           # reuse existing audit json
# Env: PYTHON (default /venv/main/bin/python if present, else python3),
#      MAX_SECONDS=150 COOL_SECONDS=25 (only with --chunked),
#      ARMS="e6-bidir e6-bidir-off e6-capture-on-replay e6-metaplastic"
#
# Fully resumable: completed training (`train.json` with "completed": true) and existing
# evals/summary JSONs are skipped; checkpoints are saved every 250 steps (mid).
set -uo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-}"
if [ -z "$PY" ]; then
  if [ -x /venv/main/bin/python ]; then
    PY=/venv/main/bin/python
  elif command -v python3 >/dev/null 2>&1; then
    PY=python3
  else
    PY=python
  fi
fi

BUDGET="mid"
DEVICE="cuda"
FORCE=""
CHUNKED=0
SKIP_AUDIT=0
while [ $# -gt 0 ]; do
  case "$1" in
    --budget) BUDGET="${2:-}"; shift 2 ;;
    --budget=*) BUDGET="${1#--budget=}"; shift ;;
    --device) DEVICE="${2:-}"; shift 2 ;;
    --device=*) DEVICE="${1#--device=}"; shift ;;
    --force) FORCE="--force"; shift ;;
    --chunked) CHUNKED=1; shift ;;
    --skip-audit) SKIP_AUDIT=1; shift ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
done
case "$BUDGET" in fast|mid) ;; *) echo "unknown budget $BUDGET (use fast|mid)"; exit 2 ;; esac

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
ARMS="${ARMS:-e6-bidir e6-bidir-off e6-capture-on-replay e6-metaplastic}"
if [ "$BUDGET" = "mid" ]; then
  OUT="runs/plastic_8k_2l_e6/exploratory_mid_snapshot"
else
  OUT="runs/plastic_8k_2l_e6/fast"
fi
mkdir -p "$OUT"
LOG="$OUT/run.log"
say() { echo "[e6-rental] $*" | tee -a "$LOG"; }
run() { echo "\$ $*" >> "$LOG"; "$@" 2>&1 | tee -a "$LOG"; }

is_done() {
  [ -f "$OUT/$1/train.json" ] && grep -q '"completed": true' "$OUT/$1/train.json"
}

say "python: $($PY --version 2>&1) ($PY)"
run $PY -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')" || { say "torch/cuda check failed"; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | tee -a "$LOG" || true
say "budget=$BUDGET device=$DEVICE arms=[$ARMS] chunked=$CHUNKED"

# ------------------------------------------------------------------ 0) references
say "=== verify read-only E3/E3b/E3c references (20 eval JSONs sha256 + expected accuracies) and parent hashes (E3/E3b/E3c/E3d/E4) ==="
run $PY plastic_8k_2l_e6.py refs || { say "refs check FAILED"; exit 1; }

# ------------------------------------------------------------------ 1) audit (CPU)
if [ "$SKIP_AUDIT" != "1" ]; then
  say "=== audit: layout, train/dev overlap 0, probe, frozen v1 sha, gradient-path + capture + mechanism (bidir/replay/meta) + trajectory audits ==="
  run $PY plastic_8k_2l_e6.py audit || { say "audit FAILED"; exit 1; }
else
  say "audit skipped (--skip-audit)"
fi

# ------------------------------------------------------------------ 2) mid snapshot
if [ "$BUDGET" = "mid" ]; then
  say "=== mid snapshot (isolated: hashes + code copy written before any mid training) ==="
  run $PY plastic_8k_2l_e6.py snapshot-mid || { say "snapshot-mid FAILED"; exit 1; }
fi

# ------------------------------------------------------------------ 3) train (GPU)
for arm in $ARMS; do
  say "=== TRAIN $arm [$BUDGET $DEVICE] ==="
  if is_done "$arm"; then say "$arm already complete, skipping"; continue; fi
  if [ "$CHUNKED" = "1" ]; then
    while true; do
      $PY plastic_8k_2l_e6.py train --arm "$arm" --budget "$BUDGET" --device "$DEVICE" --resume --max-seconds "${MAX_SECONDS:-150}" >> "$LOG" 2>&1
      rc=$?
      if is_done "$arm"; then break; fi
      if [ "$rc" != "0" ]; then say "train FAILED $arm rc=$rc"; exit 1; fi
      sleep "${COOL_SECONDS:-25}"
    done
  else
    run $PY plastic_8k_2l_e6.py train --arm "$arm" --budget "$BUDGET" --device "$DEVICE" --resume || { say "train FAILED $arm"; exit 1; }
  fi
  say "$arm train complete: $(tail -1 "$OUT/$arm/train_log.jsonl" 2>/dev/null | head -c 200)"
done

# ------------------------------------------------------------------ 4) eval (GPU)
for arm in $ARMS; do
  say "=== EVAL $arm [$BUDGET $DEVICE] (all conditions + plugs + arm-specific controls) ==="
  run $PY plastic_8k_2l_e6.py eval --arm "$arm" --budget "$BUDGET" --device "$DEVICE" $FORCE || { say "eval FAILED $arm"; exit 1; }
done

# ------------------------------------------------------------------ 5) summarize
say "=== SUMMARIZE $BUDGET (4 new arms + 10 read-only E3/E3b/E3c refs, Holm m=2 co-primary + mechanism m=3) ==="
run $PY plastic_8k_2l_e6.py summarize --budget "$BUDGET" || { say "summarize FAILED"; exit 1; }

say "=== DONE [$BUDGET] ==="
say "results: plastic_8k_2l_e6_results_${BUDGET}.json + plastic_8k_2l_e6_results_${BUDGET}.md"
if [ "$BUDGET" = "mid" ]; then
  say "artifacts: $OUT/{snapshot_manifest.json, code_snapshot_plastic_8k_2l_e6.py, */train_log.jsonl, */train.json, */run_meta.json, evals/*.json}; audit: runs/plastic_8k_2l_e6/audit_2l_e6.json"
  say "copy back to the local repo: the two results files + $OUT/snapshot_manifest.json + $OUT/evals/eval_e6-*.json + $OUT/e6-*/train.json + $OUT/e6-*/train_log.jsonl"
else
  say "artifacts: $OUT/{*/train_log.jsonl, */train.json, */run_meta.json, evals/*.json}; audit: runs/plastic_8k_2l_e6/audit_2l_e6.json"
  say "copy back to the local repo: the two results files + $OUT/evals/eval_e6-*.json + $OUT/e6-*/train.json"
fi
