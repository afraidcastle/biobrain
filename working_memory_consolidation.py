"""working_memory_consolidation.py — pointer-head teacher → LoRA consolidation.

Closes part of the loop:
  - pointer head successes on train tasks become teacher traces (prompt +
    gold candidate token(s));
  - train a small last-2-layer LoRA (rank 16) on those traces with replay of
    old corpus tokens and an L2 anchor;
  - accept only if val retention NLL delta is <= tol (rollback to zero LoRA
    otherwise);
  - evaluate base vs LoRA on held-out test hard tasks (candidate top-1 and gold
    target mean log-prob) before/after.

GPU work is bounded with a wall-clock cap (<180s).  No test task is used for
training or checkpoint selection.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
import sys
sys.path.insert(0, str(ROOT))

from train_cortex import load_checkpoint
from sleep_cortex import (
    LoRALinear,
    eval_ids_own,
    lora_modules,
    restore_lora,
    save_lora_own,
    snapshot_lora,
    _get_submodule,
    _set_submodule,
    zero_lora,
)
from copy_pointer_head import load_pointer_head, predict_with_head
from working_memory import make_memory_prompt
from working_memory_lm_eval import lm_candidate_scores, load_split

CKPT = ROOT / "runs/abl_16k_fullkv_gelu_full/best.pt"
TOK_PATH = ROOT / "corpus_v2/bpe_16k.json"
HEAD_PATH = ROOT / "runs/metal_16k/copy_pointer_head.pt"
ADAPTER_PATH = ROOT / "runs/metal_16k/pointer_teacher_lora.pt"
OUT_PATH = ROOT / "working_memory_consolidation_results.json"
VAL_BIN = ROOT / "corpus_v2/v2_16k/val.bin"
TRAIN_BIN = ROOT / "corpus_v2/v2_16k/train.bin"


def add_lora_last_layers(model, layers=2, rank=16, alpha=32.0):
    model.requires_grad_(False)
    count = 0
    targets = ("qkv", "o_proj", "proj", "fc1", "fc2")
    for blk in list(model.blocks)[-int(layers):]:
        for name in targets:
            lin = _get_submodule(blk, name)
            if isinstance(lin, torch.nn.Linear):
                _set_submodule(blk, name, LoRALinear(lin, rank=rank, alpha=alpha))
                count += 1
    return count


def build_traces(tasks, tok):
    out = []
    for t in tasks:
        prompt = make_memory_prompt(t["note"], t["query"], "D")
        pids = tok.encode(prompt, add_special_tokens=False).ids
        gold = t["candidates"][int(t["answer"])]
        tids = tok.encode(" " + gold, add_special_tokens=False).ids
        if not tids:
            continue
        max_prompt = 256 - len(tids) - 2
        pids = pids[-max_prompt:]
        ids = pids + tids
        labels = [-100] * len(pids) + list(tids)
        out.append({"id": t["id"], "kind": t["kind"], "ids": ids,
                    "labels": labels, "gold": gold,
                    "prompt_ids": pids, "target_ids": tids})
    return out


@torch.no_grad()
def eval_student(model, tok, tasks, dev, bf16=True):
    """Candidate top-1 and gold mean log-prob at prompt completion."""
    ok = 0
    gold_lp = 0.0
    for t in tasks:
        prompt = make_memory_prompt(t["note"], t["query"], "D")
        scores, _ = lm_candidate_scores(model, tok, prompt, t["candidates"], dev, bf16=bf16)
        pred = int(max(range(len(scores)), key=lambda i: scores[i]))
        ok += int(pred == int(t["answer"]))
        gold_lp += float(scores[int(t["answer"])])
    n = max(len(tasks), 1)
    return {"n": len(tasks), "top1": round(ok / n, 4),
            "gold_mean_logprob": round(gold_lp / n, 4)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--batch-trace", type=int, default=3)
    ap.add_argument("--batch-replay", type=int, default=1)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--anchor", type=float, default=1e-3)
    ap.add_argument("--ret-tol", type=float, default=0.01)
    ap.add_argument("--time-cap", type=float, default=150.0)
    ap.add_argument("--out", default=str(OUT_PATH))
    ap.add_argument("--adapter-out", default=str(ADAPTER_PATH))
    args = ap.parse_args()
    t0 = time.time()
    tok = Tokenizer.from_file(str(TOK_PATH))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Teacher traces: pointer-head successes on hard TRAIN split only.
    head, mean, std, _ = load_pointer_head(HEAD_PATH)
    train_tasks = load_split("train")
    selected = []
    for t in train_tasks:
        pred, _, _ = predict_with_head(head, mean, std, t["query"], t["note"], t["candidates"])
        if pred == int(t["answer"]):
            selected.append(t)
    traces = build_traces(selected, tok)

    # Heldout TEST subset for evaluation only (evenly per kind).
    test_all = load_split("test")
    by_kind = {}
    for t in test_all:
        by_kind.setdefault(t["kind"], []).append(t)
    test_eval_tasks = []
    for k in sorted(by_kind):
        test_eval_tasks.extend(by_kind[k][:12])
    test_eval_tasks = test_eval_tasks[:72]

    model, ck = load_checkpoint(str(CKPT), device=dev)
    model.eval()
    n_lora = add_lora_last_layers(model, layers=int(args.layers),
                                  rank=int(args.rank), alpha=2.0 * int(args.rank))
    lora_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    zero_snap = snapshot_lora(model)
    print(f"[cons] teacher_traces={len(traces)} test_eval={len(test_eval_tasks)} "
          f"lora_modules={n_lora} lora_params={lora_params}", flush=True)

    # Base evaluations with zero LoRA (identity).
    base_test = eval_student(model, tok, test_eval_tasks, dev)
    val_ids = [int(x) for x in np.memmap(VAL_BIN, dtype=np.uint16, mode="r")[:2048]]
    base_ret = eval_ids_own(model, val_ids, device=dev)
    print(f"[cons] base test={base_test} retention_nll={base_ret['nll']:.4f}", flush=True)

    train_arr = np.memmap(TRAIN_BIN, dtype=np.uint16, mode="r")
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=float(args.lr), weight_decay=0.0)
    rng = random.Random(20261223)
    torch.manual_seed(20261223)
    losses = []
    stopped = False
    for step in range(int(args.steps)):
        model.eval()  # frozen base + dropout 0
        # Teacher trace batch (right-padded; labels -100 outside gold tokens)
        traces_b = []
        for _ in range(int(args.batch_trace)):
            tr = rng.choice(traces)
            ids = tr["ids"][-model.ctx:]
            labels = tr["labels"][-model.ctx:]
            traces_b.append((ids, labels))
        maxlen = max(len(x) for x, _ in traces_b)
        x_t = torch.zeros((len(traces_b), maxlen), dtype=torch.long)
        y_t = torch.full((len(traces_b), maxlen), -100, dtype=torch.long)
        for i, (ids, labels) in enumerate(traces_b):
            x_t[i, :len(ids)] = torch.tensor(ids, dtype=torch.long)
            y_t[i, :len(labels)] = torch.tensor(labels, dtype=torch.long)
        x_t = x_t.to(dev)
        y_t = y_t.to(dev)
        # Replay batch from old train corpus
        xs, ys = [], []
        for _ in range(int(args.batch_replay)):
            s = int(torch.randint(0, len(train_arr) - model.ctx - 2, (1,))[0])
            seg = torch.tensor([int(v) for v in train_arr[s:s + model.ctx + 1]], dtype=torch.long)
            xs.append(seg[:-1])
            ys.append(seg[1:])
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16,
                            enabled=dev.type == "cuda"):
            logits_t, _, _ = model(x_t)
            loss_t = F.cross_entropy(logits_t.reshape(-1, logits_t.size(-1)),
                                     y_t.reshape(-1), ignore_index=-100)
            loss_r = torch.tensor(0.0, device=dev)
            if xs:
                xr = torch.stack(xs).to(dev)
                yr = torch.stack(ys).to(dev)
                _, loss_r, _ = model(xr, yr)
            reg = float(args.anchor) * sum(p.float().pow(2).mean() for p in params)
            loss = loss_t + 0.5 * loss_r + reg
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        losses.append(float(loss_t.detach()))
        if (step + 1) % 10 == 0 or step == 0:
            print(f"[cons] step {step+1}/{args.steps} trace_loss={sum(losses[-10:])/len(losses[-10:]):.4f} "
                  f"elapsed={time.time()-t0:.1f}s", flush=True)
        if time.time() - t0 > float(args.time_cap):
            stopped = True
            print("[cons] time cap hit; stopping training", flush=True)
            break

    # Retention guard
    after_ret = eval_ids_own(model, val_ids, device=dev)
    ret_delta = float(after_ret["nll"] - base_ret["nll"])
    accepted = ret_delta <= float(args.ret_tol)
    after_test_raw = eval_student(model, tok, test_eval_tasks, dev)
    if not accepted:
        restore_lora(model, zero_snap)
        after_test = eval_student(model, tok, test_eval_tasks, dev)
        adapter_path = None
    else:
        meta = {
            "teacher_traces": len(traces), "steps_run": len(losses),
            "rank": int(args.rank), "layers": int(args.layers),
            "retention_nll_delta": round(ret_delta, 4),
            "test_top1": after_test_raw["top1"],
        }
        adapter_path = save_lora_own(model, args.adapter_out, meta=meta)
        after_test = after_test_raw

    res = {
        "schema": "working_memory_consolidation_v1",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_seconds": round(time.time() - t0, 2),
        "device": str(dev),
        "base_checkpoint": str(CKPT.relative_to(ROOT)),
        "teacher_pointer_head": str(HEAD_PATH.relative_to(ROOT)),
        "teacher_traces": len(traces),
        "lora": {"layers": int(args.layers), "rank": int(args.rank),
                 "modules": int(n_lora), "params": int(lora_params),
                 "steps": int(args.steps), "steps_run": len(losses),
                 "lr": float(args.lr), "anchor": float(args.anchor),
                 "batch_trace": int(args.batch_trace),
                 "batch_replay": int(args.batch_replay),
                 "stopped_early_time_cap": bool(stopped)},
        "retention_guard": {
            "val_tokens": len(val_ids),
            "before_nll": round(float(base_ret["nll"]), 4),
            "after_nll": round(float(after_ret["nll"]), 4),
            "delta_nll": round(ret_delta, 4),
            "tolerance": float(args.ret_tol),
            "accepted": bool(accepted),
            "rolled_back": not bool(accepted),
        },
        "test_eval": {
            "n": len(test_eval_tasks),
            "before": base_test,
            "after": after_test,
            "after_raw_before_rollback": after_test_raw if not accepted else None,
            "top1_delta": round(after_test["top1"] - base_test["top1"], 4),
            "gold_logprob_delta": round(after_test["gold_mean_logprob"] - base_test["gold_mean_logprob"], 4),
        },
        "adapter_path": (str(Path(adapter_path).relative_to(ROOT))
                         if adapter_path else None),
        "adapter_sha256": (hashlib.sha256(Path(adapter_path).read_bytes()).hexdigest()
                           if adapter_path else None),
        "trace_loss_first": losses[0] if losses else None,
        "trace_loss_last10": (round(sum(losses[-10:]) / len(losses[-10:]), 4) if losses else None),
        "notes": [
            "Teacher traces are pointer-head successes on hard TRAIN tasks only; test tasks are never trained on.",
            "Last-2-layer rank-16 LoRA; frozen base cortex; pointer head itself is unchanged.",
            "Retention guard: val NLL delta must be <= tolerance; otherwise adapters roll back to zero (identity).",
            "This tests whether readout-level pointer traces transfer into frozen-cortex LM weights; a modest or null result is an honest finding.",
        ],
    }
    Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[cons] accepted={accepted} ret_delta={ret_delta:.4f} "
          f"test {base_test['top1']:.4f}->{after_test['top1']:.4f} "
          f"gold_lp {base_test['gold_mean_logprob']:.4f}->{after_test['gold_mean_logprob']:.4f} "
          f"elapsed={res['elapsed_seconds']}s adapter={adapter_path}")


if __name__ == "__main__":
    main()
