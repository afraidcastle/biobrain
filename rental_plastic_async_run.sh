#!/usr/bin/env bash
# rental_plastic_async_run.sh — one-shot rental run for the 8k plastic-pilot async/delayed
# plasticity extension (card t_cd6b1204; parent card t_b68d52d0).
#
# Trains/evaluates p1_async (chunk-commit C=64 delayed plasticity) against its exact
# sync control p1_sync (parent p1: immediate per-token writes) on the frozen 8k development
# ruler, with p0 as the supporting reference, plug-in diagnostics and paired statistics.
# Resumable: completed training (--resume) and existing val/eval JSONs are skipped.
#
# Reuse: if the parent plastic_8k run has already finished, its p0 eval/val and its p1
# checkpoint are reused (p1_sync is mathematically the parent p1 arm; verified bit-identical).
# Otherwise p0 and p1_sync are trained here as well (standalone mode, longer).
#
# Usage (from the unpacked bundle root):
#   bash rental_plastic_async_run.sh              # normal one-shot run
#   bash rental_plastic_async_run.sh --force      # re-run evals even if JSONs exist
#   bash rental_plastic_async_run.sh --rebuild-assets
#
# Budget: ~1.3-2 h (~US$0.7-1.8) when the parent p0/p1 results are present; ~2.5-3.5 h
# (~US$1.3-3.2) standalone; suggested hard cap 4 h (~US$3.6). Stop any time: re-running resumes.
set -uo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-}"
if [ -z "$PY" ]; then
  if command -v python3 >/dev/null 2>&1; then PY=python3; else PY=python; fi
fi
FORCE=""
REBUILD=0
for arg in "$@"; do
  case "$arg" in
    --force) FORCE="--force" ;;
    --rebuild-assets) REBUILD=1 ;;
    *) echo "unknown option $arg"; exit 2 ;;
  esac
done

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
ART="runs/plastic_8k_async"
P_ART="runs/plastic_8k"
DEV="runs/gs8k_dev"
mkdir -p "$ART" "$ART/evals" "$ART/val" "$DEV"
LOG="$ART/plastic_async_run.log"
: > "$LOG"
say() { echo "[plastic-async] $*" | tee -a "$LOG"; }
run() { echo "\$ $*" >> "$LOG"; "$@" 2>&1 | tee -a "$LOG"; }

say "python: $($PY --version 2>&1) ($PY)"
run $PY -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')" || { say "torch/cuda check failed"; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | tee -a "$LOG" || true

# ------------------------------------------------------------------ 0) inputs
for f in corpus_v2/v2_8k/train.bin corpus_v2/v2_8k/val.bin corpus_v2/v2_8k/meta.json \
         corpus_v2/bpe_8k.json general_semantics_8k_dev_tasks.jsonl general_semantics_8k_dev_tasks.meta.json \
         "$DEV/heldout_books.npz" plastic_8k.py plastic_8k_async.py; do
  [ -f "$f" ] || { say "missing required input $f"; exit 1; }
done
say "=== verify frozen 8k dev ruler (sha + boundaries) ==="
run $PY build_gs_8k_dev.py --check || { say "dev ruler check failed"; exit 1; }
if [ "$REBUILD" = "1" ] || [ ! -f "$DEV/train_boundaries.json" ] || [ ! -f "$DEV/windows.json" ] || \
   [ ! -f "$DEV/episodes.npz" ] || [ ! -f "$DEV/leakage.json" ]; then
  say "=== assets: boundaries / windows / episodes / leakage (bundled normally; recomputing) ==="
  run $PY plastic_8k.py boundaries || { say "boundaries failed"; exit 1; }
  run $PY plastic_8k.py windows || { say "windows failed"; exit 1; }
  run $PY plastic_8k.py episodes || { say "episodes failed"; exit 1; }
  run $PY plastic_8k.py leakage || { say "leakage failed"; exit 1; }
else
  say "=== assets present; verifying leakage audit (train/eval isolation) ==="
  run $PY plastic_8k.py leakage || { say "leakage audit failed"; exit 1; }
fi

# ------------------------------------------- 1) parent p0 reference (reuse or train)
if [ -f "$P_ART/evals/eval_p0.json" ] && [ -f "$P_ART/val/val_p0.json" ]; then
  say "=== parent p0 eval/val found - reusing as supporting reference ==="
else
  say "=== p0 (plain baseline) not present: training + evaluating parent p0 (280.0M tokens) ==="
  run $PY plastic_8k.py train --arm p0 --resume || { say "p0 train failed"; exit 1; }
  run $PY plastic_8k.py val --arm p0 $FORCE || say "p0 val failed"
  run $PY plastic_8k.py eval --arm p0 $FORCE || { say "p0 eval failed"; exit 1; }
fi

# ------------------------------------------- 2) p1_sync control (reuse parent p1 or train)
if [ -f "$P_ART/p1/ckpt.pt" ] && [ -f "$P_ART/p1/train.json" ] && grep -q '"completed": true' "$P_ART/p1/train.json"; then
  say "=== parent p1 checkpoint found - reusing it as the exact sync control p1_sync ==="
  run $PY plastic_8k_async.py val  --arm p1_sync --ckpt "$P_ART/p1/ckpt.pt" $FORCE || say "p1_sync val failed"
  run $PY plastic_8k_async.py eval --arm p1_sync --ckpt "$P_ART/p1/ckpt.pt" $FORCE || { say "p1_sync eval failed"; exit 1; }
else
  say "=== p1_sync (exact sync control = parent p1) train + val + eval (280.0M tokens) ==="
  run $PY plastic_8k_async.py train --arm p1_sync --resume || { say "p1_sync train failed"; exit 1; }
  run $PY plastic_8k_async.py val   --arm p1_sync $FORCE || say "p1_sync val failed"
  run $PY plastic_8k_async.py eval  --arm p1_sync $FORCE || { say "p1_sync eval failed"; exit 1; }
fi

# ------------------------------------------- 3) p1_async (chunk-commit C=64) train + val + evals
say "=== p1_async (chunk-commit C=64) train (280.0M tokens; resumable) ==="
run $PY plastic_8k_async.py train --arm p1_async --resume || { say "p1_async train failed"; exit 1; }
say "=== p1_async trainer-val NLL/BPB ==="
run $PY plastic_8k_async.py val --arm p1_async $FORCE || say "p1_async val failed"
say "=== p1_async 8k development ruler eval ==="
run $PY plastic_8k_async.py eval --arm p1_async $FORCE || { say "p1_async eval failed"; exit 1; }

# ------------------------------------------- 4) plug-in diagnostics on p1_async
say "=== p1_async plug-in diagnostics (same checkpoint) ==="
run $PY plastic_8k_async.py eval --arm p1_async --plug gateoff $FORCE || say "p1_async@gateoff failed"
run $PY plastic_8k_async.py eval --arm p1_async --plug gate1 $FORCE || say "p1_async@gate1 failed"
run $PY plastic_8k_async.py eval --arm p1_async --plug stateoff $FORCE || say "p1_async@stateoff failed"
run $PY plastic_8k_async.py eval --arm p1_async --plug randomwrite $FORCE || say "p1_async@randomwrite failed"

# ------------------------------------------- 5) summarize (paired stats, bars, results JSON/MD)
say "=== summarize ==="
run $PY plastic_8k_async.py summarize || { say "summarize failed"; exit 1; }

say "=== DONE ==="
say "results: plastic_8k_async_results.json , plastic_8k_async_results.md"
ls -la plastic_8k_async_results.json plastic_8k_async_results.md 2>/dev/null | tee -a "$LOG"
say "download: plastic_8k_async_results.json plastic_8k_async_results.md runs/plastic_8k_async/evals runs/plastic_8k_async/val runs/plastic_8k_async/p1_async/train.json runs/plastic_8k_async/p1_async/train_log.jsonl runs/plastic_8k_async/plastic_async_run.log"
say "optional checkpoints: runs/plastic_8k_async/p1_async/ckpt.pt (~60 MB)"
