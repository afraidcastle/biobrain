#!/usr/bin/env bash
# rental_obj_run.sh — one-shot GPU-host (rental) runner for the 6L/8k objective repair
# (card t_14581379). Pre-registered 4-arm ablation, 280.0M tokens/arm, matched
# 68,359 steps x 4,096 tokens/step on the unchanged plain 6L p0 skeleton (13,870,848 params):
#   obj-ntp-only   pure NTP, 4,096 NTP targets/step (280M NTP tokens)
#   obj-ep-0.0     parent 50/50 mix, loss = CE_ntp + 0.0  * CE_ep
#   obj-ep-0.01    parent 50/50 mix, loss = CE_ntp + 0.01 * CE_ep
#   obj-ep-0.1     parent 50/50 mix, loss = CE_ntp + 0.1  * CE_ep
# Parent p0 (lambda_ep = 1.0) is a read-only archived reference (eval + val JSONs bundled and
# sha256-verified before any work starts). Summarize reports language health (frozen ruler
# lm_block BPB + val NLL/BPB) vs parent p0, ruler families (cloze_open/cloze_mc/recall_far/
# recall_near) with paired CIs + exact McNemar Holm m=4, episode probe diagnostics
# (train.bin-only 128-episode eval probe), efficiency, and the pre-registered decision rule.
#
# Usage (from the unpacked bundle root, e.g. on a Vast.ai RTX 4090):
#   bash rental_obj_run.sh                 # all stages, cuda, resumable
#   bash rental_obj_run.sh --force         # re-run evals/val/probe/summary even if present
#   bash rental_obj_run.sh --skip-audit    # reuse existing audit json
#   bash rental_obj_run.sh --device cpu    # override device (slow; not recommended)
#   ARMS="obj-ep-0.1 obj-ntp-only" bash rental_obj_run.sh
# Fully resumable: completed training (train.json "completed": true + 68,359 steps) and existing
# val/eval/probe/summary JSONs are skipped; checkpoints every 1,000 steps (overwritten
# ckpt.pt); trainer-val every 2,000 steps.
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

DEVICE="cuda"
FORCE=""
SKIP_AUDIT=0
while [ $# -gt 0 ]; do
  case "$1" in
    --device) DEVICE="${2:-}"; shift 2 ;;
    --device=*) DEVICE="${1#--device=}"; shift ;;
    --force) FORCE="--force"; shift ;;
    --skip-audit) SKIP_AUDIT=1; shift ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
done

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
ARMS="${ARMS:-obj-ntp-only obj-ep-0.0 obj-ep-0.01 obj-ep-0.1}"
OUT="runs/plastic_8k_obj/full"
mkdir -p "$OUT" "$OUT/evals" "$OUT/val" "$OUT/probes"
LOG="$OUT/run.log"
say() { echo "[p8-obj-rental] $*" | tee -a "$LOG"; }
run() { echo "\$ $*" >> "$LOG"; "$@" 2>&1 | tee -a "$LOG"; }

is_done() {
  [ -f "$OUT/$1/train.json" ] && grep -q '"completed": true' "$OUT/$1/train.json" && \
    grep -q '"preregistered": true' "$OUT/$1/train.json" && grep -q '"step": 68359' "$OUT/$1/train.json"
}

say "python: $($PY --version 2>&1) ($PY)"
run $PY -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')" || { say "torch/cuda check failed"; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | tee -a "$LOG" || true
say "device=$DEVICE arms=[$ARMS]"

# ------------------------------------------------------------------ 0) refs (frozen ruler sha + parent p0 reference)
say "=== verify frozen assets, frozen 8k dev ruler sha (013f9f75d411f01f) and read-only parent p0 reference ==="
run $PY plastic_8k_obj.py refs || { say "refs FAILED"; exit 1; }

# ------------------------------------------------------------------ 1) audit / leakage 0
if [ "$SKIP_AUDIT" != "1" ]; then
  say "=== audit: leakage 0 (546,872 NTP windows + 136,718 episode anchors), probe checks, frozen v1 sha ==="
  if [ -f runs/plastic_8k_obj/audit_obj.json ] && [ -z "$FORCE" ]; then
    say "audit exists, skipping (use --force to recompute)"
  else
    run $PY plastic_8k_obj.py audit || { say "audit FAILED"; exit 1; }
  fi
fi

# ------------------------------------------------------------------ 2) train + val (GPU)
for arm in $ARMS; do
  say "=== TRAIN $arm (280.0M tokens = 68,359 steps x 4,096; objective: see configs/plastic_8k_obj.json) ==="
  if is_done "$arm"; then
    say "$arm already complete, skipping training"
  else
    run $PY plastic_8k_obj.py train --arm "$arm" --budget full --device "$DEVICE" --resume || { say "train FAILED $arm"; exit 1; }
  fi
  say "=== VAL $arm (trainer-val NLL/BPB, fixed 960-window grid) ==="
  run $PY plastic_8k_obj.py val --arm "$arm" --device "$DEVICE" $FORCE || { say "val FAILED $arm"; exit 1; }
  say "$arm train tail: $(tail -n 3 "$OUT/$arm/train_log.jsonl" 2>/dev/null | tr '\n' ' ' | head -c 400)"
done

# ------------------------------------------------------------------ 3) eval (frozen 8k dev ruler) + episode probe
for arm in $ARMS; do
  say "=== EVAL $arm (frozen 8k dev ruler: cloze_open / cloze_mc / recall_far / recall_near / lm_block) ==="
  run $PY plastic_8k_obj.py eval --arm "$arm" --device "$DEVICE" $FORCE || { say "eval FAILED $arm"; exit 1; }
  say "=== PROBE-EVAL $arm (eval-only 128-episode masked-recall probe: 64 long + 64 short) ==="
  run $PY plastic_8k_obj.py probe-eval --arm "$arm" --device "$DEVICE" $FORCE || { say "probe-eval FAILED $arm"; exit 1; }
done

# ------------------------------------------------------------------ 4) summarize (paired stats + decision rule)
say "=== SUMMARIZE full (4 arms vs read-only parent p0; Holm m=4 per ruler family) ==="
run $PY plastic_8k_obj.py summarize --budget full || { say "summarize FAILED"; exit 1; }

say "=== DONE ==="
say "results: plastic_8k_obj_results_full.json + plastic_8k_obj_results_full.md"
ls -la plastic_8k_obj_results_full.json plastic_8k_obj_results_full.md 2>/dev/null | tee -a "$LOG"
say "copy back to the local repo: plastic_8k_obj_results_full.{json,md}, $OUT/run.log, $OUT/evals/eval_obj-*.json, $OUT/val/val_obj-*.json, $OUT/probes/probe_obj-*.json, $OUT/obj-*/train.json, $OUT/obj-*/train_log.jsonl, $OUT/obj-*/run_meta.json, runs/plastic_8k_obj/audit_obj.json, runs/plastic_8k_obj/leakage_obj.json, runs/plastic_8k_obj/refs_obj.json"
say "optional checkpoints: $OUT/obj-*/ckpt.pt (~166 MB each incl. AdamW state)"
