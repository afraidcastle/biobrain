"""proto_mem_attn_v2.py — memory readout v2: supervised hard similarity gate.

Fixes two v1 issues:
  * gate failed to suppress on unseen text -> use explicit max-sim gate
    (sigmoid((top_sim - 0.80)/0.05)), trained on in-store blocks only (sim=1),
    so unseen blocks (sim~0.6) close the memory path exactly.
  * compare: base, old fixed-alpha logit mix, old mix with same per-token gate,
    and gated memory cross-attention.

Usage: python3.13 proto_mem_attn_v2.py --steps 400
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cortex_v2 import OwnCortex
from live import EpisodicMemory
from proto_mem_attn import MemCrossAttention, collect_split

ROOT = Path(__file__).resolve().parent


class MemCrossAttentionV2(MemCrossAttention):
    def forward(self, h, mkeys, mvals, sims, tok_emb, thresh=0.80, gate_temp=0.05):
        q = self.q_proj(h)
        mk = self.k_proj(mkeys.float())
        mv = self.v_proj(tok_emb(mvals))
        att = (q[:, None, :] * mk).sum(-1) / math.sqrt(self.d) + self.sim_bias * sims
        w = torch.softmax(att, dim=-1)
        ctx = (w[..., None] * mv).sum(1)
        out = self.o_proj(ctx)
        gate = torch.sigmoid((sims[:, 0] - thresh) / gate_temp)   # explicit similarity gate
        return h + gate[:, None] * out, gate, w


@torch.inference_mode()
def eval_all(cortex, module, data, gate_thresh=0.80, gate_temp=0.05,
             alpha=0.2, mem_temp=0.08, bs=512):
    model = cortex.model
    head = model.head
    emb = model.tok_emb
    dev = cortex.device
    n = len(data["y"])
    sums = {k: 0.0 for k in ("base_nll", "mix_nll", "gated_mix_nll", "attn_nll")}
    oks = {k: 0 for k in ("base", "mix", "gated_mix", "attn")}
    gates = []
    sims_mean = []
    for i in range(0, n, bs):
        h = data["h"][i:i + bs].to(dev)
        y = data["y"][i:i + bs].to(dev)
        mk = data["mkeys"][i:i + bs].to(dev)
        mv = data["mvals"][i:i + bs].long().to(dev)
        sims = data["sims"][i:i + bs].to(dev)
        sims_mean.append(float(sims[:, 0].mean()))
        base_logits = head(h)
        base_logp = torch.log_softmax(base_logits, dim=-1)
        sums["base_nll"] += float(F.nll_loss(base_logp, y, reduction="sum"))
        oks["base"] += int((base_logits.argmax(-1) == y).sum())
        # old fixed alpha mix
        w = torch.softmax(sims / mem_temp, dim=-1)
        pm = torch.zeros_like(base_logp)
        pm.scatter_add_(1, mv, w)
        p_mix = (1.0 - alpha) * torch.softmax(base_logits, dim=-1) + alpha * pm
        sums["mix_nll"] += float(F.nll_loss(torch.log(p_mix.clamp_min(1e-12)), y, reduction="sum"))
        oks["mix"] += int((p_mix.argmax(-1) == y).sum())
        # per-token similarity-gated mix
        g = torch.sigmoid((sims[:, 0] - gate_thresh) / gate_temp)[:, None]
        p_gmix = (1.0 - g) * torch.softmax(base_logits, dim=-1) + g * ((1.0 - alpha) * torch.softmax(base_logits, dim=-1) + alpha * pm)
        sums["gated_mix_nll"] += float(F.nll_loss(torch.log(p_gmix.clamp_min(1e-12)), y, reduction="sum"))
        oks["gated_mix"] += int((p_gmix.argmax(-1) == y).sum())
        # gated cross-attention
        h2, gate, _ = module(h, mk, mv, sims, emb, thresh=gate_thresh, gate_temp=gate_temp)
        logits2 = head(h2)
        sums["attn_nll"] += float(F.nll_loss(torch.log_softmax(logits2, dim=-1), y, reduction="sum"))
        oks["attn"] += int((logits2.argmax(-1) == y).sum())
        gates.append(float(gate.mean()))
    return {
        "n": n,
        "base": {"nll": round(sums["base_nll"] / n, 4), "top1": round(oks["base"] / n, 4)},
        "old_mix": {"nll": round(sums["mix_nll"] / n, 4), "top1": round(oks["mix"] / n, 4)},
        "old_mix_per_token_gated": {"nll": round(sums["gated_mix_nll"] / n, 4),
                                    "top1": round(oks["gated_mix"] / n, 4)},
        "cross_attn_v2_gated": {"nll": round(sums["attn_nll"] / n, 4), "top1": round(oks["attn"] / n, 4)},
        "gate_mean": round(float(np.mean(gates)), 4),
        "max_sim_mean": round(float(np.mean(sims_mean)), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=str, default="runs/rental_8k/best.pt")
    ap.add_argument("--store", type=str, default="cortex_v2/episodic_memory_8k.pt")
    ap.add_argument("--tag", type=str, default="8k")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--train-n", type=int, default=4500)
    ap.add_argument("--eval-n", type=int, default=1500)
    ap.add_argument("--blocks-per-book", type=int, default=8)
    ap.add_argument("--gate-thresh", type=float, default=0.80)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--out", type=str, default="mem_attn_v2_proto_results.json")
    args = ap.parse_args()
    t0 = time.time()
    dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    cortex = OwnCortex(ROOT / args.checkpoint, device=args.device, auto_lora=False)
    for p in cortex.model.parameters():
        p.requires_grad_(False)
    cortex.model.eval()
    mem = EpisodicMemory.load(ROOT / args.store, dev, key_mode="sdr", sdr_k=64)
    cortex._proto_mem = mem
    stream_files = sorted((ROOT / "corpus_v2" / f"v2_{args.tag}" / "stream").glob("*.bin"))
    arrs = {i: np.memmap(stream_files[i], dtype=np.uint16, mode="r") for i in range(4)}
    arrs["val"] = np.memmap(ROOT / "corpus_v2" / f"v2_{args.tag}" / "val.bin",
                           dtype=np.uint16, mode="r")
    rng = np.random.default_rng(args.seed)

    def pick_blocks(key, n, exclude=()):
        arr = arrs[key]
        n_blocks = min(len(arr) // 256, 31)
        cand = [i for i in range(n_blocks) if (key, i * 256) not in exclude]
        sel = rng.choice(len(cand), size=min(n, len(cand)), replace=False)
        return [(key, int(cand[int(i)]) * 256) for i in sel]

    train_blocks = []
    for b in range(3):
        train_blocks += pick_blocks(b, args.blocks_per_book)
    eval_blocks = pick_blocks(3, args.blocks_per_book)
    val_blocks = pick_blocks("val", args.blocks_per_book)

    tr = collect_split(cortex, stream_files, arrs, train_blocks, k=args.k,
                       sample_n=args.train_n, seed=1)                 # in-store only
    ev = collect_split(cortex, stream_files, arrs, eval_blocks, k=args.k,
                       sample_n=args.eval_n, seed=2)
    vu = collect_split(cortex, stream_files, arrs, val_blocks, k=args.k,
                       sample_n=args.eval_n, seed=3)
    print(f"[v2 data] train-mem {tr['n']} | eval-mem {ev['n']} | unseen-val {vu['n']} | "
          f"retrieval {time.time()-t0:.1f}s", flush=True)

    module = MemCrossAttentionV2(cortex.d, k=args.k).to(dev)
    npar = sum(p.numel() for p in module.parameters())
    opt = torch.optim.AdamW(module.parameters(), lr=args.lr, weight_decay=0.0)
    rng_t = random.Random(args.seed)
    losses = []
    tt = time.time()
    for step in range(args.steps):
        idx = [rng_t.randrange(tr["n"]) for _ in range(args.batch)]
        h = tr["h"][idx].to(dev)
        y = tr["y"][idx].to(dev)
        mk = tr["mkeys"][idx].to(dev)
        mv = tr["mvals"][idx].long().to(dev)
        sims = tr["sims"][idx].to(dev)
        opt.zero_grad(set_to_none=True)
        h2, gate, _ = module(h, mk, mv, sims, cortex.model.tok_emb,
                             thresh=args.gate_thresh)
        logits = cortex.model.head(h2)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(module.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.detach()))
        if (step + 1) % 100 == 0:
            print(f"  step {step+1}/{args.steps} loss {sum(losses[-100:])/100:.4f} "
                  f"({time.time()-tt:.1f}s)", flush=True)
    print(f"[train] {time.time()-tt:.1f}s last loss {sum(losses[-50:])/len(losses[-50:]):.4f}",
          flush=True)
    res = {
        "protocol": {"name": "mem_cross_attn_v2", "checkpoint": args.checkpoint,
                     "store": args.store, "k": args.k, "steps": args.steps,
                     "batch": args.batch, "lr": args.lr, "gate_thresh": args.gate_thresh,
                     "gate_temp": 0.05, "module_params": int(npar),
                     "train_mem_only": tr["n"], "eval_n": ev["n"],
                     "built": time.strftime("%Y-%m-%dT%H:%M:%S")},
        "train": {"sec": round(time.time() - tt, 1),
                  "first_loss": losses[0], "last_loss": sum(losses[-50:]) / len(losses[-50:])},
        "eval_mem_book": eval_all(cortex, module, ev, gate_thresh=args.gate_thresh),
        "unseen_val": eval_all(cortex, module, vu, gate_thresh=args.gate_thresh),
        "seconds": round(time.time() - t0, 1),
    }
    print(f"[eval_mem_book] {json.dumps(res['eval_mem_book'])}", flush=True)
    print(f"[unseen_val]    {json.dumps(res['unseen_val'])}", flush=True)
    out_p = ROOT / args.out
    out_p.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"[saved] {out_p} ({res['seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
