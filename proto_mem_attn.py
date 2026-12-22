"""proto_mem_attn.py — memory cross-attention readout prototype (8k cortex).

Compares, on held-out token positions of a memory book vs unseen val text:
  * base cortex NLL
  * old-style logit mixture with SDR memory probs (k=8, temp .08, alpha .2)
  * trainable gated memory cross-attention readout over retrieved episodes
    (query=h, keys=retrieved SDR episode keys, values=tok_emb(stored target
    token), learned gate on max-sim/margin/mean-sim, residual to lm_head).

Base cortex is frozen; only the small cross-attention module trains.
Usage: python3.13 proto_mem_attn.py --steps 400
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

ROOT = Path(__file__).resolve().parent


class MemCrossAttention(nn.Module):
    def __init__(self, d, k=8):
        super().__init__()
        self.d = int(d)
        self.k = int(k)
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        nn.init.zeros_(self.o_proj.weight)          # start at base output
        self.sim_bias = nn.Parameter(torch.tensor(0.0))
        self.gate_net = nn.Sequential(nn.Linear(3, 16), nn.SiLU(), nn.Linear(16, 1))
        nn.init.zeros_(self.gate_net[-1].weight)
        nn.init.zeros_(self.gate_net[-1].bias)

    def forward(self, h, mkeys, mvals, sims, tok_emb):
        # h (B,d); mkeys (B,k,d); mvals (B,k); sims (B,k)
        q = self.q_proj(h)                                      # (B,d)
        mk = self.k_proj(mkeys.float())                         # (B,k,d)
        mv = self.v_proj(tok_emb(mvals))                        # (B,k,d)
        att = (q[:, None, :] * mk).sum(-1) / math.sqrt(self.d) + self.sim_bias * sims
        w = torch.softmax(att, dim=-1)                          # (B,k)
        ctx = (w[..., None] * mv).sum(1)                        # (B,d)
        out = self.o_proj(ctx)
        top = sims[:, 0]
        margin = top - sims[:, 1] if self.k > 1 else torch.zeros_like(top)
        mean = sims.mean(-1)
        feats = torch.stack([top, margin, mean], -1)            # (B,3)
        gate = torch.sigmoid(self.gate_net(feats)).squeeze(-1)  # (B,)
        return h + gate[:, None] * out, gate, w


@torch.inference_mode()
def collect_split(cortex, stream_files, arrs, blocks, k=8, sample_n=None, seed=0):
    """blocks: list of (book_key, start_idx). Returns dict of tensors on CPU."""
    mem = cortex._proto_mem
    dev = cortex.device
    hs, ys, book_ids = [], [], []
    for bi, start in blocks:
        arr = arrs[bi]
        seg = [int(x) for x in arr[start:start + 256]]   # align with store's 256-token read blocks
        if len(seg) < 4:
            continue
        h, logits = cortex.hidden_logits(seg[:-1])
        tgt = torch.tensor(seg[1:], dtype=torch.long)
        hs.append(h.float().cpu())
        ys.append(tgt)
        book_ids.extend([str(bi)] * len(tgt))
    h = torch.cat(hs, 0)
    y = torch.cat(ys, 0)
    if sample_n is not None and len(y) > sample_n:
        rng = random.Random(seed)
        idx = sorted(rng.sample(range(len(y)), sample_n))
        h = h[idx]; y = y[idx]
    # retrieval in chunks
    idxs, sims_all = [], []
    chunk = 256
    for i in range(0, len(h), chunk):
        q = h[i:i + chunk].to(dev)
        qp = mem._prep_query(q)
        sims = mem._sim_chunk(qp, mem.keys)
        v, ix = sims.topk(min(k, sims.shape[1]), dim=1)
        idxs.append(ix.cpu())
        sims_all.append(v.cpu())
    idx = torch.cat(idxs, 0)
    sims = torch.cat(sims_all, 0)
    mkeys = mem.keys[idx.to(mem.keys.device)].to(torch.float16).cpu()
    mvals = mem.vals[idx.to(mem.vals.device)].to(torch.int16).cpu()
    return {"h": h, "y": y, "mkeys": mkeys, "mvals": mvals, "sims": sims,
            "n": len(y), "n_books": len(set(book_ids))}


@torch.inference_mode()
def eval_module(cortex, module, data, alpha=0.2, temp=0.08, bs=512):
    model = cortex.model
    head_emb = model.tok_emb
    head = model.head
    dev = cortex.device
    n = len(data["y"])
    base_nll = mix_nll = attn_nll = 0.0
    base_ok = mix_ok = attn_ok = 0
    gates = []
    sim_max = []
    for i in range(0, n, bs):
        h = data["h"][i:i + bs].to(dev)
        y = data["y"][i:i + bs].to(dev)
        mk = data["mkeys"][i:i + bs].to(dev)
        mv = data["mvals"][i:i + bs].long().to(dev)
        sims = data["sims"][i:i + bs].to(dev)
        sim_max.append(float(sims[:, 0].mean()))
        base_logits = head(h)
        base_logp = torch.log_softmax(base_logits, dim=-1)
        base_nll += float(F.nll_loss(base_logp, y, reduction="sum"))
        base_ok += int((base_logits.argmax(-1) == y).sum())
        # old-style memory logit mix
        kk = mv.shape[1]
        w = torch.softmax(sims / temp, dim=-1)
        pm = torch.zeros_like(base_logp)
        pm.scatter_add_(1, mv, w)
        p_mix = (1.0 - alpha) * torch.softmax(base_logits, dim=-1) + alpha * pm
        log_mix = torch.log(p_mix.clamp_min(1e-12))
        mix_nll += float(F.nll_loss(log_mix, y, reduction="sum"))
        mix_ok += int((p_mix.argmax(-1) == y).sum())
    # cross-attention readout (separate clean pass)
    attn_nll = 0.0
    attn_ok = 0
    gates = []
    for i in range(0, n, bs):
        h = data["h"][i:i + bs].to(dev)
        y = data["y"][i:i + bs].to(dev)
        mk = data["mkeys"][i:i + bs].to(dev)
        mv = data["mvals"][i:i + bs].long().to(dev)
        sims = data["sims"][i:i + bs].to(dev)
        h2, gate, _ = module(h, mk, mv, sims, head_emb)
        logits2 = head(h2)
        logp2 = torch.log_softmax(logits2, dim=-1)
        attn_nll += float(F.nll_loss(logp2, y, reduction="sum"))
        attn_ok += int((logits2.argmax(-1) == y).sum())
        gates.append(float(gate.mean()))
    return {
        "n": n,
        "base": {"nll": round(float(base_nll) / n, 4), "top1": round(base_ok / n, 4)},
        "old_logit_mix": {"nll": round(float(mix_nll) / n, 4), "top1": round(mix_ok / n, 4)},
        "mem_cross_attn": {"nll": round(float(attn_nll) / n, 4), "top1": round(attn_ok / n, 4)},
        "gate_mean": round(float(np.mean(gates)), 4),
        "max_sim_mean": round(float(np.mean(sim_max)), 4),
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
    ap.add_argument("--train-n", type=int, default=6000)
    ap.add_argument("--eval-n", type=int, default=1500)
    ap.add_argument("--blocks-per-book", type=int, default=8)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--out", type=str, default="mem_attn_proto_results.json")
    args = ap.parse_args()
    t0 = time.time()
    dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    cortex = OwnCortex(ROOT / args.checkpoint, device=args.device, auto_lora=False)
    for p in cortex.model.parameters():
        p.requires_grad_(False)
    cortex.model.eval()
    mem = EpisodicMemory.load(ROOT / args.store, dev, key_mode="sdr", sdr_k=64)
    cortex._proto_mem = mem
    print(f"[mem_attn] cortex {cortex.name} d={cortex.d} V={cortex.V} | store {len(mem)} eps "
          f"keys {tuple(mem.keys.shape)} | dev {dev}", flush=True)

    stream_dir = ROOT / "corpus_v2" / f"v2_{args.tag}" / "stream"
    stream_files = sorted(stream_dir.glob("*.bin"))
    rng = np.random.default_rng(args.seed)
    arrs = {i: np.memmap(stream_files[i], dtype=np.uint16, mode="r") for i in range(4)}
    val_arr = np.memmap(ROOT / "corpus_v2" / f"v2_{args.tag}" / "val.bin", dtype=np.uint16, mode="r")
    arrs["val"] = val_arr

    def pick_blocks(key, n, exclude=()):
        arr = arrs[key]
        # the migrated store covers the first 31 aligned 256-token blocks (~8k tokens) per book
        n_blocks = min(len(arr) // 256, 31)
        cand = [i for i in range(n_blocks) if (key, i * 256) not in exclude]
        sel = rng.choice(len(cand), size=min(n, len(cand)), replace=False)
        return [(key, int(cand[int(i)]) * 256) for i in sel]

    train_blocks = []
    for b in range(3):
        train_blocks += pick_blocks(b, args.blocks_per_book)
    val_train_blocks = pick_blocks("val", max(2, args.blocks_per_book // 2))
    eval_blocks = pick_blocks(3, args.blocks_per_book)
    val_blocks = pick_blocks("val", args.blocks_per_book,
                             exclude=set(val_train_blocks))
    print(f"[data] retrieving train-mem {len(train_blocks)} + train-val {len(val_train_blocks)} blocks, "
          f"eval-mem {len(eval_blocks)}, unseen-val {len(val_blocks)} ...", flush=True)
    n_mem = int(args.train_n * 0.75)
    tr_mem = collect_split(cortex, stream_files, arrs, train_blocks, k=args.k,
                           sample_n=n_mem, seed=1)
    tr_val = collect_split(cortex, stream_files, arrs, val_train_blocks, k=args.k,
                           sample_n=args.train_n - n_mem, seed=11)
    ev = collect_split(cortex, stream_files, arrs, eval_blocks, k=args.k,
                       sample_n=args.eval_n, seed=2)
    vu = collect_split(cortex, stream_files, arrs, val_blocks, k=args.k,
                       sample_n=args.eval_n, seed=3)
    tr = {key: torch.cat([tr_mem[key], tr_val[key]], 0)
          for key in ("h", "y", "mkeys", "mvals", "sims")}
    tr["n"] = len(tr["y"])
    print(f"[data] train {tr['n']} (mem {tr_mem['n']} + unseen {tr_val['n']}) | "
          f"eval_mem {ev['n']} | unseen_val {vu['n']} | retrieval {time.time()-t0:.1f}s",
          flush=True)

    module = MemCrossAttention(cortex.d, k=args.k).to(dev)
    n_par = sum(p.numel() for p in module.parameters())
    print(f"[module] MemCrossAttention params {n_par} (base frozen)", flush=True)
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
        h2, gate, _ = module(h, mk, mv, sims, cortex.model.tok_emb)
        logits = cortex.model.head(h2)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(module.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.detach()))
        if (step + 1) % 100 == 0:
            print(f"  step {step+1}/{args.steps} loss {sum(losses[-100:])/100:.4f} "
                  f"({time.time()-tt:.1f}s)", flush=True)
    print(f"[train] done {time.time()-tt:.1f}s last loss {sum(losses[-50:])/len(losses[-50:]):.4f}",
          flush=True)

    res = {
        "protocol": {"name": "mem_cross_attn_proto_v1", "checkpoint": args.checkpoint,
                     "store": args.store, "k": args.k, "steps": args.steps,
                     "batch": args.batch, "lr": args.lr, "train_n": tr["n"],
                     "eval_n": ev["n"], "module_params": int(n_par),
                     "old_mix_alpha": 0.2, "old_mix_temp": 0.08,
                     "train_blocks": len(train_blocks), "eval_blocks": len(eval_blocks),
                     "built": time.strftime("%Y-%m-%dT%H:%M:%S")},
        "train": {"sec": round(time.time() - tt, 1),
                  "first_loss": losses[0], "last_loss": sum(losses[-50:]) / len(losses[-50:])},
        "eval_mem_book": eval_module(cortex, module, ev),
        "unseen_val": eval_module(cortex, module, vu),
        "seconds": round(time.time() - t0, 1),
    }
    print(f"[eval_mem_book] {json.dumps(res['eval_mem_book'])}", flush=True)
    print(f"[unseen_val]    {json.dumps(res['unseen_val'])}", flush=True)
    out_p = ROOT / args.out
    out_p.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"[saved] {out_p} ({res['seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
