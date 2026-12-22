"""task_sft.py — task supervised fine-tuning + STaR rejection sampling on own cortex.

Fine-tunes a copy of the base own cortex on synthetic verifiable tasks
(word arithmetic + number sorting, fresh items) with loss on the answer tokens
only, evaluates on the frozen think_tasks_v1 held-out suite, then runs one
STaR round: sample K answers on fresh training prompts, keep verifier-correct
ones, fine-tune on those + replay, and re-evaluate.

Checkpoints saved under runs/task_sft/ (sft.pt, star.pt); results in
task_sft_results.json. Base weights are never overwritten; evaluation uses
auto_lora=False so this measures task SFT in isolation.

Usage
    python3.13 task_sft.py --steps 300 --star-steps 120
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
from sleep_cortex import eval_ids_own
from tasks_v1 import load_tasks
from train_cortex import load_checkpoint
from verifier import Verifier, candidate_scores, extract_last_number, propose_verify

ROOT = Path(__file__).resolve().parent
NAMES = ["Tom", "Maya", "Sam", "Ali", "Nora", "Ben", "Ivy", "Leo"]


def gen_arith(rng):
    name = rng.choice(NAMES)
    a = rng.randint(4, 19)
    kind = rng.randrange(4)
    if kind == 0:
        b = rng.randint(1, a - 1)
        c = a - b
        prompt = f"{name} has {a} apples. {name} eats {b} of them. How many apples are left? Answer: "
    elif kind == 1:
        b = rng.randint(1, 9)
        c = a + b
        prompt = f"{name} has {a} coins and finds {b} more. How many coins does {name} have now? Answer: "
    elif kind == 2:
        r, bl = rng.randint(1, 12), rng.randint(1, 12)
        c = r + bl
        prompt = f"A box has {r} red balls and {bl} blue balls. How many balls are in the box? Answer: "
    else:
        b = rng.randint(2, 8)
        c = a + b - 3
        prompt = f"{name} has {a} stickers, gets {b} more, then gives 3 away. How many stickers now? Answer: "
    return prompt, str(c)


def gen_sort(rng):
    nums = rng.sample(range(1, 100), 4)
    prompt = "Sort these numbers from smallest to largest: " + ", ".join(map(str, nums)) + " -> "
    return prompt, ", ".join(map(str, sorted(nums)))


def make_example(rng, sort_prob=0.2):
    if rng.random() < sort_prob:
        return gen_sort(rng)
    return gen_arith(rng)


def encode_example(cortex, prompt, answer):
    pids = cortex.encode(prompt)
    full = cortex.encode(prompt + answer)
    # longest common prefix (byte-level BPE may merge the prompt boundary)
    p = min(len(pids), len(full))
    while p > 0 and pids[:p] != full[:p]:
        p -= 1
    p = min(p, len(full) - 1)
    if p <= 0:
        p = len(pids)
    return [int(x) for x in full], int(p)


def collate_cortex(examples, ctx, pad_id=0):
    """examples: list of (full_ids, response_start p). Returns x, labels (targets for positions 1..)."""
    xb, yb = [], []
    maxlen = max(len(seq) for seq, _ in examples)
    maxlen = min(maxlen, ctx + 1)
    for seq, p in examples:
        seq = seq[:maxlen]
        x = seq[:-1]
        y = [-100] * len(x)
        for t in range(max(1, p), len(seq)):
            y[t - 1] = seq[t]
        pad = maxlen - 1 - len(x)
        xb.append(x + [pad_id] * pad)
        yb.append(y + [-100] * pad)
    return (torch.tensor(xb, dtype=torch.long), torch.tensor(yb, dtype=torch.long))


def train_steps(model, cortex, data_fn, steps, batch, ctx, lr, dev, seed=0,
                weight_decay=0.01, warmup=20, bf16=True, tag="sft", log_every=50):
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, betas=(0.9, 0.95))
    rng = random.Random(seed)
    losses = []
    t0 = time.time()
    for step in range(int(steps)):
        cur_lr = lr * (step + 1) / max(warmup, 1) if step < warmup else \
            lr * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(steps - warmup, 1)))
        for g in opt.param_groups:
            g["lr"] = cur_lr
        batch_ex = data_fn(rng, batch)
        ex = [encode_example(cortex, p, a) for p, a in batch_ex]
        x, y = collate_cortex(ex, ctx)
        x, y = x.to(dev), y.to(dev)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=bf16 and dev.type == "cuda"):
            logits, _, _ = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.detach()))
        if log_every and (step + 1) % log_every == 0:
            print(f"  [{tag}] step {step+1}/{steps} loss {sum(losses[-log_every:])/min(log_every,len(losses)):.4f} "
                  f"lr {cur_lr:.2e} ({time.time()-t0:.1f}s)", flush=True)
    model.eval()
    return {"first_loss": losses[0] if losses else None,
            "last_loss": sum(losses[-50:]) / max(len(losses[-50:]), 1),
            "sec": round(time.time() - t0, 1)}


def eval_suite(cortex, model, tasks, val_ids, dev):
    out = {}
    # candidate-scoring tasks
    for kind in ("arith_mcq", "sort_numbers"):
        ts = [t for t in tasks if t["kind"] == kind]
        ok = 0
        for t in ts:
            _, best = candidate_scores(cortex, t["prompt"], t["candidates"], brain=None, normalize=True)
            ok += int(best == int(t["answer"]))
        out[kind] = {"n": len(ts), "acc": round(ok / max(len(ts), 1), 4)}
    # generative arithmetic (held-out prompts)
    ts = [t for t in tasks if t["kind"] == "arith_open"]
    brain = OwnBrain(cortex, memory_path=None)
    greedy = passk = samp = 0.0
    for t in ts:
        res = propose_verify(brain, t["prompt"], n_samples=4, max_new_tokens=4, temperature=0.8,
                             top_k=40, parse_fn=extract_last_number,
                             verify_fn=lambda ans, tt=t: Verifier.check(tt, ans))
        greedy += int(res["greedy_ok"])
        passk += int(res["pass_at_k"])
        samp += float(res["sample_acc"])
    out["arith_open"] = {"n": len(ts),
                         "greedy": round(greedy / max(len(ts), 1), 4),
                         "pass_at_4": round(passk / max(len(ts), 1), 4),
                         "sample_acc": round(samp / max(len(ts), 1), 4)}
    # retention NLL on val slice
    ev = eval_ids_own(model, val_ids, device=dev)
    out["val_retention"] = {"n": ev["n"], "nll": round(ev["nll"], 4), "top1": round(ev["top1"], 4)}
    return out


def save_ckpt(model, path, cfg, meta):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": cfg, "model": model.state_dict(), "meta": meta,
                "saved": time.strftime("%Y-%m-%dT%H:%M:%S")}, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=str, default="runs/rental_8k/best.pt")
    ap.add_argument("--tag", type=str, default="8k")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--sort-prob", type=float, default=0.2)
    ap.add_argument("--star-steps", type=int, default=120)
    ap.add_argument("--star-lr", type=float, default=5e-5)
    ap.add_argument("--star-pool", type=int, default=200)
    ap.add_argument("--star-k", type=int, default=8)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--out-dir", type=str, default="runs/task_sft")
    ap.add_argument("--out", type=str, default="task_sft_results.json")
    args = ap.parse_args()
    t0 = time.time()
    dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    tasks = load_tasks()
    val_arr = np.memmap(ROOT / "corpus_v2" / f"v2_{args.tag}" / "val.bin", dtype=np.uint16, mode="r")
    val_ids = [int(x) for x in val_arr[:2048]]
    out_dir = ROOT / args.out_dir

    # ---- base evaluation (no sleep adapter) ----
    base_cortex = OwnCortex(ROOT / args.checkpoint, device=args.device, auto_lora=False)
    base_eval = eval_suite(base_cortex, base_cortex.model, tasks, val_ids, dev)
    print(f"[base] " + json.dumps(base_eval), flush=True)

    # ---- SFT ----
    model, ck = load_checkpoint(ROOT / args.checkpoint, device=str(dev))
    cfg = ck["config"]
    rng_data = random.Random(args.seed)

    def data_fn(rng, n):
        return [make_example(rng, args.sort_prob) for _ in range(n)]

    print(f"[sft] training {args.steps} steps batch {args.batch} lr {args.lr} on synthetic arith/sort ...",
          flush=True)
    sft_stats = train_steps(model, base_cortex, data_fn, args.steps, args.batch, base_cortex.ctx,
                            args.lr, dev, seed=args.seed, tag="sft")
    sft_path = out_dir / "sft.pt"
    save_ckpt(model, sft_path, cfg, {"stage": "sft", "steps": args.steps, "lr": args.lr,
                                     "stats": sft_stats})
    sft_cortex = OwnCortex(sft_path, device=args.device, auto_lora=False)
    sft_eval = eval_suite(sft_cortex, sft_cortex.model, tasks, val_ids, dev)
    print(f"[sft] {json.dumps(sft_eval)}", flush=True)

    # ---- STaR rejection sampling round from SFT ----
    brain = OwnBrain(sft_cortex, memory_path=None)
    rng_pool = random.Random(args.seed + 1000)
    accepted = []
    n_prompts, n_gen = args.star_pool, 0
    for _ in range(n_prompts):
        prompt, gold = gen_arith(rng_pool)
        for _ in range(args.star_k):
            n_gen += 1
            ans = brain.generate_text(prompt, tokens=4, temperature=0.8, top_k=40,
                                      use_memory=False, alpha=0.0, repetition_penalty=1.0)
            if str(extract_last_number(ans)) == str(gold):
                accepted.append((prompt, ans.strip()))
    star_info = {"pool": n_prompts, "k": args.star_k, "generated": n_gen,
                 "accepted": len(accepted),
                 "accept_rate": round(len(accepted) / max(n_gen, 1), 4)}
    print(f"[star] verifier-correct samples {len(accepted)}/{n_gen} "
          f"({star_info['accept_rate']*100:.2f}%)", flush=True)

    star_path = out_dir / "star.pt"
    star_eval = None
    star_stats = None
    if len(accepted) >= 20:
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=args.star_lr, weight_decay=0.01,
                                betas=(0.9, 0.95))
        rng_s = random.Random(args.seed + 2000)
        losses = []
        ts = time.time()
        for step in range(int(args.star_steps)):
            batch = []
            for _ in range(args.batch):
                if rng_s.random() < 0.4:
                    batch.append(rng_s.choice(accepted))
                else:
                    batch.append(make_example(rng_s, args.sort_prob))
            ex = [encode_example(sft_cortex, p, a) for p, a in batch]
            x, y = collate_cortex(ex, sft_cortex.ctx)
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                logits, _, _ = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1),
                                   ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.detach()))
            if (step + 1) % 40 == 0:
                print(f"  [star] step {step+1}/{args.star_steps} loss "
                      f"{sum(losses[-40:])/len(losses[-40:]):.4f}", flush=True)
        model.eval()
        star_stats = {"steps": args.star_steps, "lr": args.star_lr,
                      "first_loss": losses[0], "last_loss": sum(losses[-20:]) / len(losses[-20:]),
                      "sec": round(time.time() - ts, 1)}
        save_ckpt(model, star_path, cfg, {"stage": "star", "star": star_info, "stats": star_stats})
        star_cortex = OwnCortex(star_path, device=args.device, auto_lora=False)
        star_eval = eval_suite(star_cortex, star_cortex.model, tasks, val_ids, dev)
        print(f"[star] {json.dumps(star_eval)}", flush=True)
    else:
        print("[star] fewer than 20 accepted samples -> STaR round skipped (negative)", flush=True)

    res = {
        "protocol": {"name": "task_sft_star_v1", "checkpoint": args.checkpoint, "tag": args.tag,
                     "steps": args.steps, "batch": args.batch, "lr": args.lr,
                     "sort_prob": args.sort_prob, "star_steps": args.star_steps,
                     "star_lr": args.star_lr, "star_pool": args.star_pool, "star_k": args.star_k,
                     "seed": args.seed, "built": time.strftime("%Y-%m-%dT%H:%M:%S")},
        "base": base_eval, "sft": sft_eval, "star": star_eval,
        "sft_stats": sft_stats, "star_info": star_info, "star_stats": star_stats,
        "artifacts": {"sft": str(sft_path), "star": str(star_path) if star_eval else None},
        "seconds": round(time.time() - t0, 1),
    }
    (ROOT / args.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"[saved] {args.out} ({res['seconds']}s)")


if __name__ == "__main__":
    main()
