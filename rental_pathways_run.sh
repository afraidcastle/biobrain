#!/usr/bin/env bash
# rental_pathways_run.sh — one-shot rental run for the integrated pathways pilot (card t_d4b2ea2b).
#
# Runs all 9 training conditions (4 primaries + 5 content-specific controls), retention guards,
# frozen-v1 evals, 5 eval-time plug-in controls and the summarize step.  Resumable: re-running
# skips completed conditions/evals (train --resume; eval skips existing JSONs unless --force).
#
# Usage (from the unpacked bundle root):
#   bash rental_pathways_run.sh                 # normal one-shot run
#   bash rental_pathways_run.sh --force         # re-run evals even if JSONs exist
#   bash rental_pathways_run.sh --skip-store    # reuse an existing runs/pathways_16k/retro_store.npz
#
# Budget note: ~60–90 min on a 24 GB RTX 4090 (≈ US$0.5–1.5 at $0.5–0.9/h); suggested hard cap
# 2.5 h ≈ $2.  Stop the instance any time: re-running this script resumes from checkpoints.
set -uo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-}"
if [ -z "$PY" ]; then
  if command -v python3 >/dev/null 2>&1; then PY=python3; else PY=python; fi
fi
FORCE=""
SKIP_STORE=0
for arg in "$@"; do
  case "$arg" in
    --force) FORCE="--force" ;;
    --skip-store) SKIP_STORE=1 ;;
    *) echo "unknown option $arg"; exit 2 ;;
  esac
done

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
ART="runs/pathways_16k"
mkdir -p "$ART" "$ART/evals" "$ART/guards"
LOG="$ART/pathways_run.log"
: > "$LOG"
say() { echo "[pathways] $*" | tee -a "$LOG"; }
run() { echo "\$ $*" >> "$LOG"; "$@" 2>&1 | tee -a "$LOG"; }

say "python: $($PY --version 2>&1) ($PY)"
run $PY -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')" || { say "torch/cuda check failed"; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | tee -a "$LOG" || true

# ------------------------------------------------------------------ 0) inputs
if [ ! -f "$ART/merged_base.pt" ]; then
  say "missing $ART/merged_base.pt (bundle should ship it); trying merge-base from best.pt + sleep_lora.pt"
  run $PY pathways_16k.py merge-base || { say "merge-base failed: merged base checkpoint missing"; exit 1; }
fi
for f in "$ART/windows.json" "$ART/episodes.npz" "corpus_v2/v2_16k/train.bin" "corpus_v2/v2_16k/val.bin" \
         "corpus_v2/bpe_16k.json" "general_semantics_tasks.jsonl" "general_semantics_tasks.meta.json"; do
  [ -f "$f" ] || { say "missing required input $f"; exit 1; }
done

# ------------------------------------------- 1) train-only retrieval store (CPU/GPU ~10 s)
if [ "$SKIP_STORE" = "1" ] && [ -f "$ART/retro_store.npz" ]; then
  say "store: reusing existing $ART/retro_store.npz"
else
  say "=== store: building train-only RETRO chunk store ==="
  run $PY pathways_16k.py store || { say "store build failed"; exit 1; }
fi

# ------------------------------------------- 2) merged-base frozen-v1 reproduction + retention
say "=== base: frozen-v1 eval (must reproduce open 4/144, MC 104/144, BPB 1.3507) ==="
run $PY pathways_16k.py eval --condition base --require-base || { say "BASE REPRODUCTION FAILED — stopping before any training"; exit 1; }
say "=== base: trainer-val retention reference ==="
run $PY pathways_16k.py guard --condition base || { say "base guard failed"; exit 1; }

# ------------------------------------------- 3) train -> guard -> eval for every condition
for cond in c0_ntp c1_objective c1_randomspan c2_copy c2_shuffled c3_retro c3_random c3_wrongbook c3_noretrieval; do
  say "=== $cond: train (37,355,520 tokens; resumable) ==="
  run $PY pathways_16k.py train --condition "$cond" --resume || { say "$cond train failed"; exit 1; }
  say "=== $cond: retention guard (val dNLL <= +0.02, rollback on failure) ==="
  run $PY pathways_16k.py guard --condition "$cond" || { say "$cond guard failed"; exit 1; }
  say "=== $cond: frozen-v1 eval ==="
  run $PY pathways_16k.py eval --condition "$cond" $FORCE || { say "$cond eval failed"; exit 1; }
done

# ------------------------------------------- 4) eval-time plug-in controls (same checkpoints)
say "=== eval-time plug-in controls ==="
run $PY pathways_16k.py eval --condition c2_copy --plug gateoff $FORCE || say "plug c2_copy@gateoff failed"
run $PY pathways_16k.py eval --condition c2_copy --plug gate1 $FORCE || say "plug c2_copy@gate1 failed"
run $PY pathways_16k.py eval --condition c3_retro --plug random $FORCE || say "plug c3_retro@random failed"
run $PY pathways_16k.py eval --condition c3_retro --plug wrongbook $FORCE || say "plug c3_retro@wrongbook failed"
run $PY pathways_16k.py eval --condition c3_retro --plug none $FORCE || say "plug c3_retro@none failed"

# ------------------------------------------- 5) summarize (paired stats, bars, results JSON/MD)
say "=== summarize ==="
run $PY pathways_16k.py summarize || { say "summarize failed"; exit 1; }

say "=== DONE ==="
say "results: pathways_16k_results.json , pathways_16k_results.md"
ls -la pathways_16k_results.json pathways_16k_results.md 2>/dev/null | tee -a "$LOG"
say "download: pathways_16k_results.json pathways_16k_results.md runs/pathways_16k/evals runs/pathways_16k/guards runs/pathways_16k/*/train.json runs/pathways_16k/*/train_log.jsonl runs/pathways_16k/pathways_run.log"
say "optional checkpoints: runs/pathways_16k/<cond>/ckpt.pt (~135 MB each)"
