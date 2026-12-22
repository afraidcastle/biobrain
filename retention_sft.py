"""retention_sft.py — task SFT + STaR with general-language retention mechanisms.

Modes:
  full   full fine-tune of the base cortex copy (like task_sft.py)
  lora   freeze base weights, train LoRA adapters only

Retention knobs:
  --replay-frac F   fraction of each batch drawn as corpus LM windows (ctx --replay-ctx)
  --replay-weight W loss weight for replay LM loss (default 1.0)
  --kl-weight K     KL(finetuned || frozen base) on task response positions
  --anchor L        L2-SP weight pulling trainable params toward initial values

Evaluates frozen think_tasks_v1 + val retention NLL, then runs a STaR round
with the same retention settings.

Usage:
  python3.13 retention_sft.py --mode lora --steps 300 --star-steps 120 \
      --out retention_lora_8k.json --out-dir runs/ret_lora_8k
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

from cortex_v2 import OwnBrain, OwnCortex
from sleep_cortex import add_lora_own, lora_modules, load_lora_own, save_lora_own
from task_sft import (collate_cortex, encode_example, eval_suite, gen_arith,
                      make_example, save_ckpt)
from tasks_v1 import load_tasks
from train_cortex import load_checkpoint
from verifier import extract_last_number

ROOT = Path(__file__).resolve().parent


def train_retention(model, base_model, cortex, data_fn, corpus_arr, steps, batch, ctx,
                    lr, dev, mode="full", replay_frac=0.0, replay_ctx=128,
                    replay_weight=1.0, kl_weight=0.0, anchor=0.0, seed=0,
                    weight_decay=0.01, warmup=20, bf16=True, tag="sft", log_every=50):
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=weight_decay, betas=(0.9, 0.95))
    rng = random.Random(seed)
    losses = []
    t0 = time.time()
    p0 = [p.detach().clone() for p in trainable] if anchor > 0 else None
    if base_model is not None:
        base_model.eval()
        for p in base_model.parameters():
            p.requires_grad_(False)
    n_rep = int(round(batch * replay_frac))
    n_task = max(1, batch - n_rep)
    for step in range(int(steps)):
        cur_lr = lr * (step + 1) / max(warmup, 1) if step < warmup else \
            lr * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(steps - warmup, 1)))
        for g in opt.param_groups:
            g["lr"] = cur_lr
        batch_ex = data_fn(rng, n_task)
        ex = [encode_example(cortex, p, a) for p, a in batch_ex]
        x, y = collate_cortex(ex, ctx)
        x, y = x.to(dev), y.to(dev)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16,
                            enabled=bf16 and dev.type == "cuda"):
            logits, _, _ = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1),
                               ignore_index=-100)
        if kl_weight > 0 and base_model is not None:
            mask = y.reshape(-1) != -100
            with torch.no_grad():
                with torch.autocast(device_type=dev.type, dtype=torch.bfloat16,
                                    enabled=bf16 and dev.type == "cuda"):
                    base_logits, _, _ = base_model(x)
            lf = torch.log_softmax(logits.reshape(-1, logits.size(-1))[mask].float(), dim=-1)
            bf = torch.softmax(base_logits.reshape(-1, base_logits.size(-1))[mask].float(), dim=-1)
            loss = loss + float(kl_weight) * F.kl_div(lf, bf, reduction="batchmean")
        if n_rep > 0 and corpus_arr is not None:
            rx, ry = [], []
            for _ in range(n_rep):
                s = rng.randint(0, max(len(corpus_arr) - replay_ctx - 2, 0))
                seg = corpus_arr[s:s + replay_ctx + 1].astype(np.int64)
                rx.append(seg[:-1])
                ry.append(seg[1:])
            xr = torch.tensor(np.stack(rx), dtype=torch.long, device=dev)
            yr = torch.tensor(np.stack(ry), dtype=torch.long, device=dev)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16,
                                enabled=bf16 and dev.type == "cuda"):
                logits_r, _, _ = model(xr)
            loss_r = F.cross_entropy(logits_r.reshape(-1, logits_r.size(-1)),
                                     yr.reshape(-1))
            loss = loss + float(replay_weight) * loss_r
            if kl_weight > 0 and base_model is not None:
                with torch.no_grad():
                    with torch.autocast(device_type=dev.type, dtype=torch.bfloat16,
                                        enabled=bf16 and dev.type == "cuda"):
                        bl, _, _ = base_model(xr)
                lr_ = torch.log_softmax(logits_r.reshape(-1, logits_r.size(-1)).float(), dim=-1)
                br_ = torch.softmax(bl.reshape(-1, bl.size(-1)).float(), dim=-1)
                loss = loss + float(kl_weight) * F.kl_div(lr_, br_, reduction="batchmean")
        if anchor > 0 and p0 is not None:
            reg = sum((p.float() - q.float()).pow(2).mean() for p, q in zip(trainable, p0))
            loss = loss + float(anchor) * reg
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        losses.append(float(loss.detach()))
        if log_every and (step + 1) % log_every == 0:
            print(f"  [{tag}] step {step+1}/{steps} loss {sum(losses[-log_every:])/min(log_every,len(losses)):.4f} "
                  f"lr {cur_lr:.2e} ({time.time()-t0:.1f}s)", flush=True)
    model.eval()
    return {"first_loss": losses[0] if losses else None,
            "last_loss": sum(losses[-50:]) / max(len(losses[-50:]), 1),
            "sec": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=str, default="runs/rental_8k/best.pt")
    ap.add_argument("--tag", type=str, default="8k")
    ap.add_argument("--mode", type=str, default="full", choices=["full", "lora"])
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--lora-alpha", type=float, default=32.0)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--sort-prob", type=float, default=0.2)
    ap.add_argument("--replay-frac", type=float, default=0.0)
    ap.add_argument("--replay-ctx", type=int, default=128)
    ap.add_argument("--replay-weight", type=float, default=1.0)
    ap.add_argument("--kl-weight", type=float, default=0.0)
    ap.add_argument("--anchor", type=float, default=0.0)
    ap.add_argument("--star-steps", type=int, default=120)
    ap.add_argument("--star-lr", type=float, default=5e-5)
    ap.add_argument("--star-pool", type=int, default=200)
    ap.add_argument("--star-k", type=int, default=8)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--out-dir", type=str, default="runs/ret_sft")
    ap.add_argument("--out", type=str, default="retention_sft_results.json")
    args = ap.parse_args()
    t0 = time.time()
    dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    tasks = load_tasks()
    data_dir = ROOT / "corpus_v2" / f"v2_{args.tag}"
    val_arr = np.memmap(data_dir / "val.bin", dtype=np.uint16, mode="r")
    train_arr = np.memmap(data_dir / "train.bin", dtype=np.uint16, mode="r")
    val_ids = [int(x) for x in val_arr[:2048]]
    out_dir = ROOT / args.out_dir

    base_cortex = OwnCortex(ROOT / args.checkpoint, device=args.device, auto_lora=False)
    base_eval = eval_suite(base_cortex, base_cortex.model, tasks, val_ids, dev)
    print(f"[base] {json.dumps(base_eval)}", flush=True)

    model, ck = load_checkpoint(ROOT / args.checkpoint, device=str(dev))
    cfg = ck["config"]
    if args.mode == "lora":
        add_lora_own(model, rank=args.lora_rank, alpha=args.lora_alpha)
        for p in model.parameters():
            p.requires_grad_(False)
        for _, _, m in lora_modules(model):
            m.A.requires_grad_(True)
            m.B.requires_grad_(True)
    base_model = None
    if args.kl_weight > 0:
        base_model, _ = load_checkpoint(ROOT / args.checkpoint, device=str(dev))
        base_model.eval()

    def data_fn(rng, n):
        return [make_example(rng, args.sort_prob) for _ in range(n)]

    ctx = base_cortex.ctx
    trainable_n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[{args.mode}] params {model.num_params()/1e6:.2f}M trainable {trainable_n} "
          f"steps {args.steps} batch {args.batch} lr {args.lr} replay_frac {args.replay_frac} "
          f"replay_ctx {args.replay_ctx} replay_w {args.replay_weight} kl {args.kl_weight} "
          f"anchor {args.anchor}", flush=True)
    sft_stats = train_retention(model, base_model, base_cortex, data_fn, train_arr,
                                args.steps, args.batch, ctx, args.lr, dev, mode=args.mode,
                                replay_frac=args.replay_frac, replay_ctx=args.replay_ctx,
                                replay_weight=args.replay_weight, kl_weight=args.kl_weight,
                                anchor=args.anchor, seed=args.seed, tag="sft")
    meta = {"stage": "sft", "mode": args.mode, "steps": args.steps, "lr": args.lr,
            "replay_frac": args.replay_frac, "replay_ctx": args.replay_ctx,
            "replay_weight": args.replay_weight, "kl_weight": args.kl_weight,
            "anchor": args.anchor, "tag": args.tag}
    if args.mode == "lora":
        sft_path = out_dir / "sft_lora.pt"
        save_lora_own(model, sft_path, meta=meta)
        sft_cortex = OwnCortex(ROOT / args.checkpoint, device=args.device,
                               lora_path=str(sft_path), auto_lora=False)
    else:
        sft_path = out_dir / "sft.pt"
        save_ckpt(model, sft_path, cfg, meta)
        sft_cortex = OwnCortex(sft_path, device=args.device, auto_lora=False)
    sft_eval = eval_suite(sft_cortex, sft_cortex.model, tasks, val_ids, dev)
    print(f"[sft] {json.dumps(sft_eval)}", flush=True)

    # STaR from SFT model
    brain = OwnBrain(sft_cortex, memory_path=None)
    rng_pool = random.Random(args.seed + 1000)
    accepted = []
    n_gen = 0
    for _ in range(args.star_pool):
        prompt, gold = gen_arith(rng_pool)
        for _ in range(args.star_k):
            n_gen += 1
            ans = brain.generate_text(prompt, tokens=4, temperature=0.8, top_k=40,
                                      use_memory=False, alpha=0.0, repetition_penalty=1.0)
            if str(extract_last_number(ans)) == str(gold):
                accepted.append((prompt, ans.strip()))
    star_info = {"pool": args.star_pool, "k": args.star_k, "generated": n_gen,
                 "accepted": len(accepted),
                 "accept_rate": round(len(accepted) / max(n_gen, 1), 4)}
    print(f"[star] accepted {len(accepted)}/{n_gen} ({star_info['accept_rate']*100:.1f}%)", flush=True)
    star_path = None
    star_eval = None
    star_stats = None
    if len(accepted) >= 20:
        def star_data_fn(rng, n):
            batch_ex = []
            for _ in range(n):
                if rng.random() < 0.4:
                    batch_ex.append(rng.choice(accepted))
                else:
                    batch_ex.append(make_example(rng, args.sort_prob))
            return batch_ex

        # ensure trainable requires_grad still set (reload state not needed; same model object)
        for p in model.parameters():
            if args.mode == "lora":
                p.requires_grad_(False)
        if args.mode == "lora":
            for _, _, m in lora_modules(model):
                m.A.requires_grad_(True)
                m.B.requires_grad_(True)
        else:
            for p in model.parameters():
                p.requires_grad_(True)
        star_stats = train_retention(model, base_model, base_cortex, star_data_fn, train_arr,
                                     args.star_steps, args.batch, ctx, args.star_lr, dev,
                                     mode=args.mode, replay_frac=args.replay_frac,
                                     replay_ctx=args.replay_ctx,
                                     replay_weight=args.replay_weight,
                                     kl_weight=args.kl_weight, anchor=args.anchor,
                                     seed=args.seed + 2000, tag="star")
        if args.mode == "lora":
            star_path = out_dir / "star_lora.pt"
            save_lora_own(model, star_path, meta={**meta, "stage": "star", "star": star_info})
            star_cortex = OwnCortex(ROOT / args.checkpoint, device=args.device,
                                    lora_path=str(star_path), auto_lora=False)
        else:
            star_path = out_dir / "star.pt"
            save_ckpt(model, star_path, cfg, {**meta, "stage": "star", "star": star_info})
            star_cortex = OwnCortex(star_path, device=args.device, auto_lora=False)
        star_eval = eval_suite(star_cortex, star_cortex.model, tasks, val_ids, dev)
        print(f"[star] {json.dumps(star_eval)}", flush=True)
    else:
        print("[star] skipped (>20 accepted required)", flush=True)

    res = {
        "protocol": {"name": "retention_sft_v1", "checkpoint": args.checkpoint, "tag": args.tag,
                     "mode": args.mode, "steps": args.steps, "batch": args.batch, "lr": args.lr,
                     "sort_prob": args.sort_prob, "replay_frac": args.replay_frac,
                     "replay_ctx": args.replay_ctx, "replay_weight": args.replay_weight,
                     "kl_weight": args.kl_weight, "anchor": args.anchor,
                     "star_steps": args.star_steps, "star_lr": args.star_lr,
                     "star_pool": args.star_pool, "star_k": args.star_k,
                     "seed": args.seed, "lora_rank": args.lora_rank,
                     "lora_alpha": args.lora_alpha, "trainable_params": int(trainable_n),
                     "built": time.strftime("%Y-%m-%dT%H:%M:%S")},
        "base": base_eval, "sft": sft_eval, "star": star_eval,
        "sft_stats": sft_stats, "star_info": star_info, "star_stats": star_stats,
        "artifacts": {"sft": str(sft_path), "star": str(star_path) if star_path else None},
        "seconds": round(time.time() - t0, 1),
    }
    out_p = ROOT / args.out
    out_p.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"[saved] {out_p} ({res['seconds']}s)")


if __name__ == "__main__":
    main()
