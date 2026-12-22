"""verify_arch_v2.py — multi-seed / longer paired verification of CortexLMv2 vs baseline.

Both models: same parameter budget, from random init, identical data order per
seed, same batch/steps/optimizer/LR schedule, identical fixed validation windows
(64 x 256 = 16,384 tokens), BF16 autocast, CUDA. Keeps each invocation under the
3-minute local GPU budget.

Usage:
  python3.13 verify_arch_v2.py --seeds 0 1 2 --steps 300 --out verify_arch_v2_ms.json
  python3.13 verify_arch_v2.py --seeds 1337 --steps 1000 --eval-every 200 --out verify_arch_v2_long.json
"""
import argparse
import gc
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from arch_v2 import CortexLMv2, v2_cfg_from_base
from proto_arch_v2 import eval_windows
from train_cortex import CortexLM

ROOT = Path(__file__).resolve().parent


def train_curve(model, train_arr, val_arr, val_starts, steps, batch, ctx, lr, warmup,
                seed, dev, bpt, eval_at):
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.1, betas=(0.9, 0.95))
    rng = np.random.default_rng(seed)
    t0 = time.time()
    tok = 0
    losses = []
    curve = []
    for step in range(1, int(steps) + 1):
        cur_lr = lr * step / max(warmup, 1) if step <= warmup else \
            lr * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(steps - warmup, 1)))
        for g in opt.param_groups:
            g["lr"] = cur_lr
        starts = rng.integers(0, len(train_arr) - ctx - 2, size=batch)
        xs = np.stack([train_arr[s:s + ctx] for s in starts]).astype(np.int64)
        ys = np.stack([train_arr[s + 1:s + ctx + 1] for s in starts]).astype(np.int64)
        x = torch.from_numpy(xs).to(dev)
        y = torch.from_numpy(ys).to(dev)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16,
                            enabled=dev.type == "cuda"):
            logits, loss, _ = model(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.detach()))
        tok += x.numel()
        if step in eval_at:
            ev = eval_windows(model, val_arr, val_starts, ctx, dev)
            ev["bpb"] = ev["nll"] / bpt / math.log(2)
            ev["step"] = step
            ev["train_loss_avg"] = round(float(np.mean(losses[-100:])), 4)
            ev["elapsed_s"] = round(time.time() - t0, 1)
            curve.append({k: (round(v, 4) if isinstance(v, float) else v) for k, v in ev.items()})
            model.train()
    el = time.time() - t0
    return {"sec": round(el, 2), "tok_per_s": round(tok / max(el, 1e-6), 0),
            "tokens": int(tok), "train_tokens": tok,
            "last_train_loss": round(float(np.mean(losses[-50:])), 4)}, curve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", type=str, default="8k")
    ap.add_argument("--config", type=str, default="configs/rental_8k.json")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--eval-every", type=int, default=0, help="extra eval interval (0 = final only)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--ctx", type=int, default=256)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--warmup", type=int, default=40)
    ap.add_argument("--eval-windows", type=int, default=64)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--out", type=str, default="verify_arch_v2_results.json")
    ap.add_argument("--save-final", action="store_true")
    ap.add_argument("--out-dir", type=str, default="runs/proto_arch_v2")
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
    v2_cfg = v2_cfg_from_base(base_cfg, d_ff=1168, n_kv_heads=3)
    eval_at = set()
    if args.eval_every:
        eval_at = set(range(args.eval_every, args.steps + 1, args.eval_every))
    eval_at.add(args.steps)

    res = {"protocol": {"name": "verify_arch_v2_v1", "tag": args.tag, "steps": args.steps,
                        "seeds": args.seeds, "batch": args.batch, "ctx": args.ctx,
                        "lr": args.lr, "warmup": args.warmup,
                        "eval_windows": args.eval_windows, "bpt": bpt,
                        "built": time.strftime("%Y-%m-%dT%H:%M:%S")},
           "runs": []}
    for seed in args.seeds:
        seed_rec = {"seed": int(seed), "models": {}}
        for name in ("baseline", "v2"):
            if dev.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            torch.manual_seed(1000 + int(seed))
            if name == "baseline":
                model = CortexLM(base_cfg).to(dev)
            else:
                model = CortexLMv2(v2_cfg).to(dev)
            npar = int(model.num_params())
            tr, curve = train_curve(model, train_arr, val_arr, val_starts, args.steps,
                                    args.batch, args.ctx, args.lr, args.warmup,
                                    int(seed), dev, bpt, eval_at)
            peak = float(torch.cuda.max_memory_allocated(dev) / 1e6) if dev.type == "cuda" else 0.0
            final = curve[-1]
            seed_rec["models"][name] = {"params": npar, "train": tr, "curve": curve,
                                        "final": final, "peak_vram_MB": round(peak, 1)}
            print(f"[seed {seed} {name}] params {npar/1e6:.2f}M | {tr['sec']}s {tr['tok_per_s']} tok/s | "
                  f"curve " + " ".join(f"@{c['step']}:{c['bpb']:.4f}" for c in curve) +
                  f" | final nll {final['nll']:.4f} top1 {final['top1']*100:.2f}% bpb {final['bpb']:.4f}",
                  flush=True)
            if args.save_final:
                d = ROOT / args.out_dir
                d.mkdir(parents=True, exist_ok=True)
                torch.save({"config": v2_cfg if name == "v2" else base_cfg,
                            "model": model.state_dict(), "seed": int(seed),
                            "steps": args.steps}, d / f"{name}_s{seed}.pt")
            del model
            gc.collect()
        b = seed_rec["models"]["baseline"]["final"]
        v = seed_rec["models"]["v2"]["final"]
        seed_rec["delta_v2_minus_baseline"] = {
            "bpb": round(v["bpb"] - b["bpb"], 4),
            "nll": round(v["nll"] - b["nll"], 4),
            "top1_pt": round((v["top1"] - b["top1"]) * 100, 2),
            "bpb_rel_pct": round((v["bpb"] - b["bpb"]) / b["bpb"] * 100, 2),
        }
        print(f"[seed {seed} delta v2-baseline] " + json.dumps(seed_rec["delta_v2_minus_baseline"]),
              flush=True)
        res["runs"].append(seed_rec)

    # aggregate
    deltas = [r["delta_v2_minus_baseline"] for r in res["runs"]]
    agg = {}
    for key in ("bpb", "nll", "top1_pt", "bpb_rel_pct"):
        vals = [d[key] for d in deltas]
        agg[key] = {"mean": round(float(np.mean(vals)), 4),
                    "sd": round(float(np.std(vals, ddof=1)), 4) if len(vals) > 1 else 0.0,
                    "min": round(float(np.min(vals)), 4), "max": round(float(np.max(vals)), 4)}
    agg["wins_bpb"] = int(sum(1 for d in deltas if d["bpb"] < 0))
    agg["n_seeds"] = len(deltas)
    res["aggregate_delta_v2_minus_baseline"] = agg
    print(f"[aggregate] {json.dumps(agg)}", flush=True)
    out_p = ROOT / args.out
    out_p.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"[saved] {out_p}", flush=True)


if __name__ == "__main__":
    main()
