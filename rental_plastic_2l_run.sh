#!/usr/bin/env bash
# rental_plastic_2l_run.sh — one-shot resumable runner for the 2-layer minimal-cortex 8k
# plastic pilot (card t_247094ac).
#
# Trains the 6 pre-registered 2L arms (2l-p0, 2l-p0b, 2l-p1, 2l-p2, 2l-p1-replace,
# 2l-p2-replace) on the frozen parent deterministic stream (prefix of windows.json /
# literal episodes.npz), evaluates each on the frozen 8k development ruler v1 (696 tasks),
# runs the eval-time plug-in controls (gateoff/gate1/stateoff/randomwrite; stateoff/randomwrite
# for generic arms) and writes plastic_8k_2l_results_<budget>.json/.md with paired stats,
# Holm m=6 primary bar, no-harm checks, gate/openness diagnostics and verdict.
#
# Default budget is "full" (34,179 x 4,096 = 139,997,184 tokens per arm). Pass
# --budget fast for the 300-step 2-min-mode config (plumbing smoke only, not evidence).
# Fully resumable: re-running skips completed training (--resume) and existing val/eval JSONs
# (unless --force). Checkpoints are saved every 1,000 steps (full); use --max-seconds N with
# --resume for chunked local runs (<= 3 min slices on a 4 GB RTX 3050).
#
# Usage (from the unpacked bundle root):
#   bash rental_plastic_2l_run.sh                    # full budget one-shot (rental)
#   bash rental_plastic_2l_run.sh --budget fast      # 2-min smoke mode (local-friendly)
#   bash rental_plastic_2l_run.sh --force            # re-run evals even if JSONs exist
#   bash rental_plastic_2l_run.sh --rebuild-assets   # recompute parent assets/leakage
#   MAX_SECONDS=150 bash rental_plastic_2l_run.sh --budget full --chunked   # chunked local
set -uo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-}"
if [ -z "$PY" ]; then
  if command -v python3 >/dev/null 2>&1; then PY=python3; else PY=python; fi
fi
BUDGET="full"
FORCE=""
REBUILD=0
CHUNKED=0
while [ $# -gt 0 ]; do
  case "$1" in
    --budget) BUDGET="${2:-}"; shift 2 ;;
    --budget=*) BUDGET="${1#--budget=}"; shift ;;
    --force) FORCE="--force"; shift ;;
    --rebuild-assets) REBUILD=1; shift ;;
    --chunked) CHUNKED=1; shift ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
done
case "$BUDGET" in fast|full) ;; *) echo "unknown budget $BUDGET (use fast|full)"; exit 2 ;; esac

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
ART="runs/plastic_8k_2l"
DEV="runs/gs8k_dev"
mkdir -p "$ART" "$DEV"
LOG="$ART/plastic_2l_${BUDGET}_run.log"
: > "$LOG"
say() { echo "[plastic-2l] $*" | tee -a "$LOG"; }
run() { echo "\$ $*" >> "$LOG"; "$@" 2>&1 | tee -a "$LOG"; }

ARMS="2l-p0 2l-p0b 2l-p1 2l-p2 2l-p1-replace 2l-p2-replace"
MAXSEC_ARGS=""
if [ "$CHUNKED" = "1" ]; then
  MAXSEC_ARGS="--max-seconds ${MAX_SECONDS:-150}"
fi

say "python: $($PY --version 2>&1) ($PY)"
run $PY -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')" || { say "torch/cuda check failed"; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | tee -a "$LOG" || true
say "budget=$BUDGET chunked=$CHUNKED"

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
fi
if [ "$REBUILD" = "1" ] || [ ! -f "$ART/leakage_2l.json" ]; then
  say "=== 2L prefix leakage audit (16-token shingles vs the 29 dev books; expect 0) ==="
  run $PY plastic_8k_2l.py leakage || { say "2L leakage audit failed"; exit 1; }
else
  say "=== 2L prefix leakage audit present: $ART/leakage_2l.json ==="
fi

# ------------------------------------------------------------------ 1) arms
for arm in $ARMS; do
  say "=== 2L $arm [$BUDGET]: from-scratch train (resumable) ==="
  run $PY plastic_8k_2l.py train --arm "$arm" --budget "$BUDGET" --resume $MAXSEC_ARGS || { say "$arm train failed"; exit 1; }
  if [ "$CHUNKED" = "1" ]; then
    ck_status=$($PY -c "import json,sys;print(json.load(open('$ART/$BUDGET/$arm/train.json'))['completed'])" 2>/dev/null || echo False)
    if [ "$ck_status" != "True" ]; then
      say "chunked mode: $arm not complete yet (re-run the same command with --resume)"
    fi
  fi
  say "=== 2L $arm [$BUDGET]: trainer-val NLL/BPB (v2_8k/val.bin) ==="
  run $PY plastic_8k_2l.py val --arm "$arm" --budget "$BUDGET" $FORCE || say "$arm val failed"
  say "=== 2L $arm [$BUDGET]: 8k development ruler eval (696 tasks) ==="
  run $PY plastic_8k_2l.py eval --arm "$arm" --budget "$BUDGET" $FORCE || { say "$arm eval failed"; exit 1; }
done

# ------------------------------------------------------------------ 2) plug-ins
say "=== 2L eval-time plug-in controls ==="
for arm in 2l-p1 2l-p1-replace; do
  for plug in gateoff gate1 stateoff randomwrite; do
    run $PY plastic_8k_2l.py eval --arm "$arm" --budget "$BUDGET" --plug "$plug" $FORCE || say "plug $arm@$plug failed"
  done
done
for arm in 2l-p2 2l-p2-replace; do
  for plug in stateoff randomwrite; do
    run $PY plastic_8k_2l.py eval --arm "$arm" --budget "$BUDGET" --plug "$plug" $FORCE || say "plug $arm@$plug failed"
  done
done

# ------------------------------------------------------------------ 3) summarize
say "=== 2L summarize (plastic_8k_2l_results_${BUDGET}.json/.md) ==="
run $PY plastic_8k_2l.py summarize --budget "$BUDGET" || { say "2L summarize failed"; exit 1; }

say "=== DONE ==="
say "results: plastic_8k_2l_results_${BUDGET}.json , plastic_8k_2l_results_${BUDGET}.md"
ls -la "plastic_8k_2l_results_${BUDGET}.json" "plastic_8k_2l_results_${BUDGET}.md" 2>/dev/null | tee -a "$LOG"
say "download: plastic_8k_2l_results_${BUDGET}.json plastic_8k_2l_results_${BUDGET}.md runs/plastic_8k_2l/plastic_2l_${BUDGET}_run.log runs/plastic_8k_2l/${BUDGET}/evals runs/plastic_8k_2l/${BUDGET}/val runs/plastic_8k_2l/${BUDGET}/*/train.json runs/plastic_8k_2l/${BUDGET}/*/train_log.jsonl"
say "optional checkpoints: runs/plastic_8k_2l/${BUDGET}/<arm>/ckpt.pt (~30 MB each)"
