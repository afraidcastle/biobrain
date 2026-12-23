#!/usr/bin/env bash
# rental_plastic_ext_run.sh — one-shot rental run for the 8k plastic pilot EXTENSION
# (card t_b6002d79): paraphrased / abstract (role-binding) episodes, p1_mixed vs
# p1_literal_only, 8k development ruler v2 (recall_para + recall_role).
#
# Prerequisite: the parent bundle (dist/plastic_8k.tgz) has been run in this same directory
# (it produces runs/plastic_8k/p1/ckpt.pt = p1_literal_only, plus optional p0/p0b/p2
# checkpoints that are evaluated on ruler v2 if present). The parent training is NOT repeated
# here. Resumable: re-running skips completed training (--resume) and existing eval JSONs.
#
# Usage (from the unpacked extension bundle root):
#   bash rental_plastic_ext_run.sh                 # p1_mixed + p1_random_episodes + evals + summarize
#   bash rental_plastic_ext_run.sh --with-p2-mixed # also train/evaluate the optional p2_mixed arm
#   bash rental_plastic_ext_run.sh --force         # re-run evals even if JSONs exist
#   bash rental_plastic_ext_run.sh --skip-leakage  # trust the bundled leakage_ext.json
#
# Budget note: ~2.5-3.7 h on a 24 GB RTX 4090 (~US$1.3-3.3 at $0.5-0.9/h) for the core run;
# ~3.5-5 h with p2_mixed. Suggested hard cap 4 h (core) / 5.5 h (with p2_mixed). Stop the
# instance any time: re-running resumes from checkpoints.
set -uo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-}"
if [ -z "$PY" ]; then
  if command -v python3 >/dev/null 2>&1; then PY=python3; else PY=python; fi
fi
FORCE=""
REBUILD=0
WITH_P2=0
SKIP_LEAK=0
for arg in "$@"; do
  case "$arg" in
    --force) FORCE="--force" ;;
    --rebuild-assets) REBUILD=1 ;;
    --with-p2-mixed) WITH_P2=1 ;;
    --skip-leakage) SKIP_LEAK=1 ;;
    *) echo "unknown option $arg"; exit 2 ;;
  esac
done

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
ART="runs/plastic_8k_ext"
PARENT="runs/plastic_8k"
DEV="runs/gs8k_dev"
mkdir -p "$ART" "$ART/evals" "$ART/val" "$DEV/ext"
LOG="$ART/plastic_ext_run.log"
: > "$LOG"
say() { echo "[plastic-ext] $*" | tee -a "$LOG"; }
run() { echo "\$ $*" >> "$LOG"; "$@" 2>&1 | tee -a "$LOG"; }

say "python: $($PY --version 2>&1) ($PY)"
run $PY -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')" || { say "torch/cuda check failed"; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | tee -a "$LOG" || true

# ------------------------------------------------------------------ 0) inputs
for f in corpus_v2/v2_8k/train.bin corpus_v2/v2_8k/val.bin corpus_v2/v2_8k/meta.json \
         corpus_v2/bpe_8k.json general_semantics_8k_dev_tasks.jsonl general_semantics_8k_dev_tasks.meta.json \
         general_semantics_8k_dev_v2_tasks.jsonl general_semantics_8k_dev_v2_tasks.meta.json \
         "$DEV/heldout_books.npz" "$DEV/windows.json" "$DEV/episodes.npz" \
         "$DEV/ext/episodes_ext.npz" "$DEV/ext/episodes_ext_random.npz"; do
  [ -f "$f" ] || { say "missing required input $f"; exit 1; }
done
P1_CKPT=""
for c in "$PARENT/p1/ckpt.pt" "../plastic_8k/runs/plastic_8k/p1/ckpt.pt" "../runs/plastic_8k/p1/ckpt.pt"; do
  if [ -f "$c" ]; then P1_CKPT="$c"; break; fi
done
if [ -z "$P1_CKPT" ]; then
  say "ERROR: parent p1 checkpoint not found (looked at $PARENT/p1/ckpt.pt, ../plastic_8k/runs/plastic_8k/p1/ckpt.pt) — run the parent bundle (dist/plastic_8k.tgz) first; its p1 run is p1_literal_only"
  exit 1
fi
say "parent p1 (p1_literal_only) checkpoint: $P1_CKPT"
say "=== verify frozen 8k dev ruler v1 (unchanged) + v2 (recall_para/recall_role) ==="
run $PY build_gs_8k_dev.py --check || { say "dev ruler v1 check failed"; exit 1; }
run $PY build_gs_8k_dev_v2.py --check || { say "dev ruler v2 check failed"; exit 1; }
if [ "$REBUILD" = "1" ] || [ ! -f "$DEV/ext/leakage_ext.json" ]; then
  say "=== ext episodes: rebuild plans + leakage audit ==="
  run $PY episodes_8k_ext.py episodes || { say "ext episodes build failed"; exit 1; }
  run $PY episodes_8k_ext.py episodes-random || { say "ext random episodes build failed"; exit 1; }
  run $PY episodes_8k_ext.py leakage || { say "ext leakage audit failed"; exit 1; }
elif [ "$SKIP_LEAK" = "1" ]; then
  say "=== ext leakage audit skipped (--skip-leakage); bundled leakage_ext.json trusted ==="
else
  say "=== ext episodes: re-audit leakage/integrity (bundled plans) ==="
  run $PY episodes_8k_ext.py leakage || { say "ext leakage audit failed"; exit 1; }
fi

# ------------------------------------------- 1) train the extension arms
ARMS="p1_mixed p1_random_episodes"
if [ "$WITH_P2" = "1" ]; then ARMS="$ARMS p2_mixed"; fi
for arm in $ARMS; do
  say "=== $arm: from-scratch train (280.0M tokens; resumable) ==="
  run $PY plastic_8k_ext.py train --arm "$arm" --resume || { say "$arm train failed"; exit 1; }
  say "=== $arm: trainer-val NLL/BPB (v2_8k/val.bin) ==="
  run $PY plastic_8k_ext.py val --arm "$arm" $FORCE || say "$arm val failed"
done

# ------------------------------------------- 2) eval on 8k development ruler v2
say "=== eval on 8k development ruler v2 (7 families incl. recall_para, recall_role) ==="
for name in p1_literal_only p1_mixed p1_random_episodes; do
  run $PY plastic_8k_ext.py eval --arm "$name" $FORCE || { say "$name eval failed"; exit 1; }
done
# optional parent checkpoints evaluated on v2 if present (p0 = no-memory baseline for recall_para)
if [ "$WITH_P2" = "1" ] && [ -f "$ART/p2_mixed/ckpt.pt" ]; then
  run $PY plastic_8k_ext.py eval --arm p2_mixed $FORCE || say "p2_mixed eval failed"
fi
for name in p0 p0b p2; do
  if [ -f "$PARENT/$name/ckpt.pt" ]; then
    run $PY plastic_8k_ext.py eval --arm "$name" $FORCE || say "$name eval failed"
  else
    say "note: parent $name checkpoint not found ($PARENT/$name/ckpt.pt) — skipped (optional)"
  fi
done

# ------------------------------------------- 3) eval-time plug-in controls for p1_mixed
say "=== eval-time plug-in controls (p1_mixed) ==="
run $PY plastic_8k_ext.py eval --arm p1_mixed --plug gateoff $FORCE || say "plug p1_mixed@gateoff failed"
run $PY plastic_8k_ext.py eval --arm p1_mixed --plug gate1 $FORCE || say "plug p1_mixed@gate1 failed"
run $PY plastic_8k_ext.py eval --arm p1_mixed --plug stateoff $FORCE || say "plug p1_mixed@stateoff failed"
run $PY plastic_8k_ext.py eval --arm p1_mixed --plug randomwrite $FORCE || say "plug p1_mixed@randomwrite failed"
if [ "$WITH_P2" = "1" ] && [ -f "$ART/p2_mixed/ckpt.pt" ]; then
  run $PY plastic_8k_ext.py eval --arm p2_mixed --plug stateoff $FORCE || say "plug p2_mixed@stateoff failed"
  run $PY plastic_8k_ext.py eval --arm p2_mixed --plug randomwrite $FORCE || say "plug p2_mixed@randomwrite failed"
fi

# ------------------------------------------- 4) summarize (paired stats, bars, results JSON/MD)
say "=== summarize ==="
run $PY plastic_8k_ext.py summarize || { say "summarize failed"; exit 1; }

say "=== DONE ==="
say "results: plastic_8k_ext_results.json , plastic_8k_ext_results.md"
ls -la plastic_8k_ext_results.json plastic_8k_ext_results.md 2>/dev/null | tee -a "$LOG"
say "download: plastic_8k_ext_results.json plastic_8k_ext_results.md runs/plastic_8k_ext/evals runs/plastic_8k_ext/val runs/plastic_8k_ext/*/train.json runs/plastic_8k_ext/*/train_log.jsonl runs/plastic_8k_ext/plastic_ext_run.log"
say "optional checkpoints: runs/plastic_8k_ext/<arm>/ckpt.pt (~60 MB each)"
