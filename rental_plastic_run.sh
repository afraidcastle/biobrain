#!/usr/bin/env bash
# rental_plastic_run.sh — one-shot rental run for the 8k from-scratch plastic-pathway pilot
# (card t_b68d52d0).
#
# Trains 4 matched from-scratch 8k models (p0 plain, p0b param-matched plain, p1 excitatory
# glutamatergic plastic pathway, p2 generic fast-weight ablation) for 280.0M tokens each,
# evaluates all on the frozen 8k development ruler, runs the eval-time plug-in controls and
# the summarize step (paired stats, abation, verdict). Resumable: re-running skips completed
# training (--resume) and existing eval/val JSONs (unless --force).
#
# Usage (from the unpacked bundle root):
#   bash rental_plastic_run.sh              # normal one-shot run
#   bash rental_plastic_run.sh --force      # re-run evals even if JSONs exist
#   bash rental_plastic_run.sh --rebuild-assets   # recompute boundaries/windows/episodes/leakage
#
# Budget note: ~1.5–2.5 h on a 24 GB RTX 4090 (≈ US$1–2 at $0.5–0.9/h); suggested hard cap 3 h
# ≈ $3. Stop the instance any time: re-running resumes from checkpoints.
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
ART="runs/plastic_8k"
DEV="runs/gs8k_dev"
mkdir -p "$ART" "$ART/evals" "$ART/val" "$DEV"
LOG="$ART/plastic_run.log"
: > "$LOG"
say() { echo "[plastic] $*" | tee -a "$LOG"; }
run() { echo "\$ $*" >> "$LOG"; "$@" 2>&1 | tee -a "$LOG"; }

say "python: $($PY --version 2>&1) ($PY)"
run $PY -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')" || { say "torch/cuda check failed"; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | tee -a "$LOG" || true

# ------------------------------------------------------------------ 0) inputs
for f in corpus_v2/v2_8k/train.bin corpus_v2/v2_8k/val.bin corpus_v2/v2_8k/meta.json \
         corpus_v2/bpe_8k.json general_semantics_8k_dev_tasks.jsonl general_semantics_8k_dev_tasks.meta.json \
         "$DEV/heldout_books.npz"; do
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
  say "=== assets present (boundaries/windows/episodes/leakage); verifying leakage audit ==="
  run $PY plastic_8k.py leakage || { say "leakage audit failed"; exit 1; }
fi

# ------------------------------------------- 1) train -> val -> eval for every arm
for arm in p0 p0b p1 p2; do
  say "=== $arm: from-scratch train (280.0M tokens; resumable) ==="
  run $PY plastic_8k.py train --arm "$arm" --resume || { say "$arm train failed"; exit 1; }
  say "=== $arm: trainer-val NLL/BPB (v2_8k/val.bin) ==="
  run $PY plastic_8k.py val --arm "$arm" $FORCE || say "$arm val failed"
  say "=== $arm: 8k development ruler eval ==="
  run $PY plastic_8k.py eval --arm "$arm" $FORCE || { say "$arm eval failed"; exit 1; }
done

# ------------------------------------------- 2) eval-time plug-in controls (same checkpoints)
say "=== eval-time plug-in controls ==="
run $PY plastic_8k.py eval --arm p1 --plug gateoff $FORCE || say "plug p1@gateoff failed"
run $PY plastic_8k.py eval --arm p1 --plug gate1 $FORCE || say "plug p1@gate1 failed"
run $PY plastic_8k.py eval --arm p1 --plug stateoff $FORCE || say "plug p1@stateoff failed"
run $PY plastic_8k.py eval --arm p1 --plug randomwrite $FORCE || say "plug p1@randomwrite failed"
run $PY plastic_8k.py eval --arm p2 --plug stateoff $FORCE || say "plug p2@stateoff failed"
run $PY plastic_8k.py eval --arm p2 --plug randomwrite $FORCE || say "plug p2@randomwrite failed"

# ------------------------------------------- 3) summarize (paired stats, bars, results JSON/MD)
say "=== summarize ==="
run $PY plastic_8k.py summarize || { say "summarize failed"; exit 1; }

say "=== DONE ==="
say "results: plastic_8k_results.json , plastic_8k_results.md"
ls -la plastic_8k_results.json plastic_8k_results.md 2>/dev/null | tee -a "$LOG"
say "download: plastic_8k_results.json plastic_8k_results.md runs/plastic_8k/evals runs/plastic_8k/val runs/plastic_8k/*/train.json runs/plastic_8k/*/train_log.jsonl runs/plastic_8k/plastic_run.log"
say "optional checkpoints: runs/plastic_8k/<arm>/ckpt.pt (~60 MB each)"
