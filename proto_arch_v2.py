"""proto_arch_v2.py — paired short LM training: baseline CortexLM vs CortexLMv2.

Both models are randomly initialized and trained with identical data order,
batch/steps, optimizer, LR schedule and eval windows on corpus_v2/v2_8k so we
can compare parameter count, throughput, train loss and validation BPB under a
short (<3 min local) budget. This is an early architectural signal, not a final
quality claim; long runs need rented GPUs.

Usage:
    python3.13 proto_arch_v2.py --steps 400 --out arch_v2_proto_results.json
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from arch_v2 import CortexLMv2, v2_cfg_from_base
from train_cortex import CortexLM

ROOT = Path(__file__).resolve().parent


def eval_windows(model, arr, starts, ctx, device):
    model.eval()
    n = ok = 0
    nll = 0.0
    with torch.inference_mode():
        for s in starts:
            seg = arr[s:s + ctx + 1].astype(np.int64)
            x = torch.tensor(seg[:-1], dtype=torch.long, device=device)[None, :]
            y = torch.tensor(seg[1:], dtype=torch.long, device=device)[None, :]
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                enabled=device.type == "cuda"):
                logits, loss, _ = model(x, y)
            nll += float(loss.float()) * y.numel()
            ok += int((logits.argmax(-1) == y).sum())
            n += int(y.numel())
    return {"n": n, "nll": nll / max(n, 1), "top1": ok / max(n, 1)}


def train_one(model, train_arr, val_arr, steps, batch, ctx, lr, warmup, seed,
              device, bpt, log_every=100):
    rng = np.random.default_rng(seed)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.1, betas=(0.9, 0.95))
    t0 = time.time()
    tok_seen = 0
    losses = []
    curve = []
    for step in range(int(steps)):
        cur_lr = lr * (step + 1) / max(warmup, 1) if step < warmup else \
            lr * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(steps - warmup, 1)))
        for g in opt.param_groups:
            g["lr"] = cur_lr
        starts = rng.integers(0, len(train_arr) - ctx - 2, size=batch)
        xs = np.stack([train_arr[s:s + ctx] for s in starts]).astype(np.int64)
        ys = np.stack([train_arr[s + 1:s + ctx + 1] for s in starts]).astype(np.int64)
        x = torch.from_numpy(xs).to(device)
        y = torch.from_numpy(ys).to(device)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                            enabled=device.type == "cuda"):
            logits, loss, _ = model(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.detach()))
        tok_seen += x.numel()
        if log_every and (step + 1) % log_every == 0:
            el = time.time() - t0
            print(f"  step {step+1}/{steps} loss {sum(losses[-log_every:])/log_every:.4f} "
                  f"lr {cur_lr:.2e} tok/s {tok_seen/max(el,1e-6):.0f} ({el:.1f}s)", flush=True)
    el = time.time() - t0
    return {"sec": round(el, 2), "tok_per_s": round(tok_seen / max(el, 1e-6), 0),
            "tokens": int(tok_seen),
            "first_loss": losses[0], "last_loss": sum(losses[-50:]) / max(len(losses[-50:]), 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", type=str, default="8k")
    ap.add_argument("--config", type=str, default="configs/rental_8k.json")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--ctx", type=int, default=256)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--warmup", type=int, default=40)
    ap.add_argument("--eval-windows", type=int, default=32)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--out", type=str, default="arch_v2_proto_results.json")
    args = ap.parse_args()
    dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    data_dir = ROOT / "corpus_v2" / f"v2_{args.tag}"
    train_arr = np.memmap(data_dir / "train.bin", dtype=np.uint16, mode="r")
    val_arr = np.memmap(data_dir / "val.bin", dtype=np.uint16, mode="r")
    stats = json.loads((ROOT / "corpus_v2" / "tokenizer_stats.json").read_text())
    bpt = float(stats[args.tag]["bytes_per_token"])
    vrng = np.random.default_rng(999)
    val_starts = np.sort(vrng.integers(0, len(val_arr) - args.ctx - 2, size=args.eval_windows))

    base_cfg = json.loads((ROOT / args.config).read_text())
    base_cfg["ctx"] = args.ctx
    base_model = CortexLM(base_cfg).to(dev)
    v2_cfg = v2_cfg_from_base(base_cfg, d_ff=1168, n_kv_heads=3)
    v2_model = CortexLMv2(v2_cfg).to(dev)
    print(f"[proto] baseline CortexLM {base_model.num_params()/1e6:.2f}M | "
          f"v2 RoPE+RMSNorm+SwiGLU+GQA {v2_model.num_params()/1e6:.2f}M | dev {dev}", flush=True)

    res = {"protocol": {"name": "arch_v2_proto_v1", "tag": args.tag, "steps": args.steps,
                        "batch": args.batch, "ctx": args.ctx, "lr": args.lr,
                        "warmup": args.warmup, "seed": args.seed,
                        "eval_windows": args.eval_windows, "bpt": bpt,
                        "built": time.strftime("%Y-%m-%dT%H:%M:%S")},
           "models": {}}
    for name, model in (("baseline", base_model), ("v2_rope_swiglu_gqa", v2_model)):
        t0 = time.time()
        # fresh identical data order for both models
        stats_tr = train_one(model, train_arr, val_arr, args.steps, args.batch, args.ctx,
                             args.lr, args.warmup, args.seed, dev, bpt)
        ev = eval_windows(model, val_arr, val_starts, args.ctx, dev)
        ev["bpb"] = ev["nll"] / bpt / math.log(2)
        res["models"][name] = {
            "params": int(model.num_params()), "train": stats_tr, "val": ev,
            "seconds_total": round(time.time() - t0, 1),
        }
        print(f"[{name}] params {model.num_params()/1e6:.2f}M | train {stats_tr['sec']}s "
              f"({stats_tr['tok_per_s']} tok/s) last_loss {stats_tr['last_loss']:.4f} | "
              f"val nll {ev['nll']:.4f} top1 {ev['top1']*100:.2f}% bpb {ev['bpb']:.3f}",
              flush=True)
    out_p = ROOT / args.out
    out_p.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"[saved] {out_p}", flush=True)


if __name__ == "__main__":
    main()
