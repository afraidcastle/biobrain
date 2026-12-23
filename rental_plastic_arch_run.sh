#!/usr/bin/env bash
# rental_plastic_arch_run.sh — one-shot rental run for the 8k plastic pilot architecture-reform
# extension (card t_aba6bdfd).
#
# Trains/evaluates the frozen parent comparators (p0 plain, p0b param-matched plain, p1 bio
# side-path, p2 generic side-path; skipped when already complete) and the 4 architecture-reform
# arms (p1_hybrid_replace, p1_attn_min, p2_hybrid_replace, p2_attn_min) for 280.0M tokens each,
# on the frozen parent assets, then evaluates on the frozen 8k development ruler, runs the
# eval-time plug-in controls and writes both the parent results and the arch results
# (plastic_8k_arch_results.json/.md: paired stats, Holm m=4 primary bar, no-harm, mechanism,
# generic ablations, verdict). Fully resumable: re-running skips completed training (--resume)
# and existing eval/val JSONs (unless --force).
#
# Usage (from the unpacked bundle root):
#   bash rental_plastic_arch_run.sh                 # normal one-shot run
#   bash rental_plastic_arch_run.sh --force         # re-run evals even if JSONs exist
#   bash rental_plastic_arch_run.sh --rebuild-assets  # recompute boundaries/windows/episodes/leakage
#   bash rental_plastic_arch_run.sh --skip-parent   # only the 4 arch arms (parent results must exist)
#
# Budget note: see PLASTIC_ARCH_RUNBOOK.md. Parent arms ≈ 2–3.5 h + arch arms ≈ 3–6 h on a
# 24 GB RTX 4090 (≈ US$3–8 at $0.5–0.9/h). Suggested hard cap: 7 h. Stop the instance any time;
# re-running resumes from checkpoints (every 1,000 steps) and skips completed stages.
set -uo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-}"
if [ -z "$PY" ]; then
  if command -v python3 >/dev/null 2>&1; then PY=python3; else PY=python; fi
fi
FORCE=""
REBUILD=0
SKIP_PARENT=0
for arg in "$@"; do
  case "$arg" in
    --force) FORCE="--force" ;;
    --rebuild-assets) REBUILD=1 ;;
    --skip-parent) SKIP_PARENT=1 ;;
    *) echo "unknown option $arg"; exit 2 ;;
  esac
done

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
ART="runs/plastic_8k"
AART="runs/plastic_8k_arch"
DEV="runs/gs8k_dev"
mkdir -p "$ART" "$ART/evals" "$ART/val" "$AART" "$AART/evals" "$AART/val" "$DEV"
LOG="$AART/plastic_arch_run.log"
: > "$LOG"
say() { echo "[plastic-arch] $*" | tee -a "$LOG"; }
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

# --------------------------- 1) frozen parent comparators p0 / p0b / p1 / p2 (skipped if done)
if [ "$SKIP_PARENT" = "0" ]; then
  for arm in p0 p0b p1 p2; do
    say "=== parent $arm: from-scratch train (280.0M tokens; resumable) ==="
    run $PY plastic_8k.py train --arm "$arm" --resume || { say "parent $arm train failed"; exit 1; }
    say "=== parent $arm: trainer-val NLL/BPB (v2_8k/val.bin) ==="
    run $PY plastic_8k.py val --arm "$arm" $FORCE || say "parent $arm val failed"
    say "=== parent $arm: 8k development ruler eval ==="
    run $PY plastic_8k.py eval --arm "$arm" $FORCE || { say "parent $arm eval failed"; exit 1; }
  done
  say "=== parent eval-time plug-in controls ==="
  run $PY plastic_8k.py eval --arm p1 --plug gateoff $FORCE || say "plug p1@gateoff failed"
  run $PY plastic_8k.py eval --arm p1 --plug gate1 $FORCE || say "plug p1@gate1 failed"
  run $PY plastic_8k.py eval --arm p1 --plug stateoff $FORCE || say "plug p1@stateoff failed"
  run $PY plastic_8k.py eval --arm p1 --plug randomwrite $FORCE || say "plug p1@randomwrite failed"
  run $PY plastic_8k.py eval --arm p2 --plug stateoff $FORCE || say "plug p2@stateoff failed"
  run $PY plastic_8k.py eval --arm p2 --plug randomwrite $FORCE || say "plug p2@randomwrite failed"
  say "=== parent summarize (plastic_8k_results.json/.md) ==="
  run $PY plastic_8k.py summarize || say "parent summarize failed (arch summarize needs only the parent evals)"
fi

# ------------------------------------------- 2) architecture-reform arms (4 new runs)
for arm in p1_hybrid_replace p2_hybrid_replace p1_attn_min p2_attn_min; do
  say "=== arch $arm: from-scratch train (280.0M tokens; resumable) ==="
  run $PY plastic_8k_arch.py train --arm "$arm" --resume || { say "$arm train failed"; exit 1; }
  say "=== arch $arm: trainer-val NLL/BPB (v2_8k/val.bin) ==="
  run $PY plastic_8k_arch.py val --arm "$arm" $FORCE || say "$arm val failed"
  say "=== arch $arm: 8k development ruler eval ==="
  run $PY plastic_8k_arch.py eval --arm "$arm" $FORCE || { say "$arm eval failed"; exit 1; }
done

say "=== arch eval-time plug-in controls ==="
for plug in gateoff gate1 stateoff randomwrite; do
  run $PY plastic_8k_arch.py eval --arm p1_hybrid_replace --plug "$plug" $FORCE || say "plug p1_hybrid_replace@$plug failed"
  run $PY plastic_8k_arch.py eval --arm p1_attn_min --plug "$plug" $FORCE || say "plug p1_attn_min@$plug failed"
done
for arm in p2_hybrid_replace p2_attn_min; do
  for plug in stateoff randomwrite; do
    run $PY plastic_8k_arch.py eval --arm "$arm" --plug "$plug" $FORCE || say "plug $arm@$plug failed"
  done
done

# ------------------------------------------- 3) summarize (paired stats, bars, verdict)
say "=== arch summarize (plastic_8k_arch_results.json/.md) ==="
run $PY plastic_8k_arch.py summarize || { say "arch summarize failed"; exit 1; }

say "=== DONE ==="
say "results: plastic_8k_arch_results.json , plastic_8k_arch_results.md , plastic_8k_results.json , plastic_8k_results.md"
ls -la plastic_8k_arch_results.json plastic_8k_arch_results.md plastic_8k_results.json plastic_8k_results.md 2>/dev/null | tee -a "$LOG"
say "download: plastic_8k_arch_results.json plastic_8k_arch_results.md plastic_8k_results.json plastic_8k_results.md runs/plastic_8k_arch/plastic_arch_run.log runs/plastic_8k_arch/evals runs/plastic_8k_arch/val runs/plastic_8k_arch/*/train.json runs/plastic_8k_arch/*/train_log.jsonl runs/plastic_8k/evals runs/plastic_8k/val runs/plastic_8k/*/train.json runs/plastic_8k/*/train_log.jsonl"
say "optional checkpoints: runs/plastic_8k_arch/<arm>/ckpt.pt and runs/plastic_8k/<arm>/ckpt.pt (~60 MB each)"
