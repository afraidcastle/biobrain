"""train_cortex.py — config-driven decoder-only transformer for the own corpus.

Rental-ready training script for corpus_v2 BPE token streams:
  * model: pre-LN decoder-only transformer, tied embeddings, causal SDPA,
    learned positions, LayerNorm, GELU MLP (GPT-style init std 0.02)
  * training: AdamW, bf16 autocast on CUDA, gradient accumulation, cosine LR
    with linear warmup, grad clip, JSONL logging, throughput reporting
  * checkpoints: `latest.pt` every eval (model+optimizer+step, resume with
    `--resume`) and `best.pt` on best val BPB; run_meta.json with full config
  * eval: fixed deterministic windows of val.bin -> NLL, top-1, BPB
  * data: uint16 memmap token files built by tokenize_v2.py
  * inference helpers: CortexLM.hidden_logits(ids) -> (last hidden, logits)
    used by benchmark_v2.py streaming episodic evaluation

Usage
    python3.13 train_cortex.py --config configs/tiny_local.json
    python3.13 train_cortex.py --config configs/rental_8k.json --resume
    python3.13 train_cortex.py --config configs/rental_8k.json --max-steps 50 --out runs/debug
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

ROOT = Path(__file__).resolve().parent


# --------------------------------------------------------------------- model -
class Block(nn.Module):
    def __init__(self, d, n_heads, d_ff, dropout=0.0):
        super().__init__()
        self.n_heads = n_heads
        self.hd = d // n_heads
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.ln2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, d_ff, bias=False)
        self.fc2 = nn.Linear(d_ff, d, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        h = self.ln1(x)
        q, k, v = self.qkv(h).split(C, dim=2)
        q = q.view(B, T, self.n_heads, self.hd).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.hd).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.hd).transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        a = a.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.drop(self.proj(a))
        h = self.ln2(x)
        x = x + self.drop(self.fc2(F.gelu(self.fc1(h))))
        return x


class CortexLM(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = dict(cfg)
        V = int(cfg["vocab_size"])
        d = int(cfg["d_model"])
        self.ctx = int(cfg["ctx"])
        self.tok_emb = nn.Embedding(V, d)
        self.pos_emb = nn.Embedding(self.ctx, d)
        self.drop = nn.Dropout(float(cfg.get("dropout", 0.0)))
        self.blocks = nn.ModuleList([
            Block(d, int(cfg["n_heads"]), int(cfg.get("d_ff", 4 * d)), float(cfg.get("dropout", 0.0)))
            for _ in range(int(cfg["n_layers"]))
        ])
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, V, bias=False)
        self.head.weight = self.tok_emb.weight          # weight tying
        self.apply(self._init)
        n = int(cfg["n_layers"])
        for name, p in self.named_parameters():
            if name.endswith("proj.weight") or name.endswith("fc2.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * n))

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, ids, targets=None):
        B, T = ids.shape
        pos = torch.arange(T, device=ids.device)
        x = self.drop(self.tok_emb(ids) + self.pos_emb(pos)[None, :, :])
        for blk in self.blocks:
            x = blk(x)
        h = self.ln_f(x)
        logits = self.head(h)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss, h

    @torch.inference_mode()
    def hidden_logits(self, ids):
        """ids: (T,) long/list -> (last hidden after ln_f (T,d), logits (T,V)) float32."""
        if not torch.is_tensor(ids):
            ids = torch.tensor(ids, dtype=torch.long)
        dev = next(self.parameters()).device
        x = ids.to(dev).long().unsqueeze(0)
        orig_ctx = self.pos_emb.num_embeddings
        T = x.shape[1]
        if T > orig_ctx:
            x = x[:, -orig_ctx:]
            T = orig_ctx
        logits, _, h = self(x)
        return h[0].float(), logits[0].float()

    def num_params(self):
        return sum(p.numel() for p in self.parameters())


def build_model(cfg):
    """Instantiate CortexLM or arch_v2.CortexLMv2 based on cfg['arch']."""
    if str(cfg.get("arch", "")).lower() == "v2":
        from arch_v2 import CortexLMv2
        return CortexLMv2(cfg)
    return CortexLM(cfg)


def load_checkpoint(path, device=None):
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    ck = torch.load(path, map_location=dev, weights_only=False)
    cfg = ck["config"]
    model = build_model(cfg).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, ck


# ------------------------------------------------------------------- training -
def load_config(path, args):
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    if args.max_steps:
        cfg["train"]["max_steps"] = int(args.max_steps)
    if args.batch_size:
        cfg["train"]["batch_size"] = int(args.batch_size)
    if args.grad_accum:
        cfg["train"]["grad_accum"] = int(args.grad_accum)
    if args.lr:
        cfg["train"]["lr"] = float(args.lr)
    if args.out:
        cfg["out_dir"] = args.out
    if args.data_dir:
        cfg["data_dir"] = args.data_dir
    return cfg


def resolve(p):
    p = Path(p)
    return p if p.is_absolute() else (ROOT / p)


class BinData:
    def __init__(self, data_dir, split, dtype=np.uint16):
        p = resolve(data_dir) / f"{split}.bin"
        self.arr = np.memmap(p, dtype=dtype, mode="r")
        self.n = len(self.arr)

    def batch(self, rng, batch_size, ctx, device):
        starts = rng.integers(0, self.n - ctx - 2, size=batch_size)
        xs = np.stack([self.arr[s:s + ctx] for s in starts]).astype(np.int64)
        ys = np.stack([self.arr[s + 1:s + ctx + 1] for s in starts]).astype(np.int64)
        return (torch.from_numpy(xs).to(device),
                torch.from_numpy(ys).to(device))


@torch.inference_mode()
def evaluate(model, val, starts, batch_size, ctx, device, use_amp):
    model.eval()
    n = ok = 0
    nll = 0.0
    x_all = np.stack([val.arr[s:s + ctx] for s in starts[:batch_size]]).astype(np.int64)
    y_all = np.stack([val.arr[s + 1:s + ctx + 1] for s in starts[:batch_size]]).astype(np.int64)
    for i in range(0, len(starts), batch_size):
        xs = np.stack([val.arr[s:s + ctx] for s in starts[i:i + batch_size]]).astype(np.int64)
        ys = np.stack([val.arr[s + 1:s + ctx + 1] for s in starts[i:i + batch_size]]).astype(np.int64)
        x = torch.from_numpy(xs).to(device)
        y = torch.from_numpy(ys).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                            enabled=use_amp and device.type == "cuda"):
            logits, loss, _ = model(x, y)
        nll += float(loss.float()) * y.numel()
        ok += int((logits.argmax(-1) == y).sum())
        n += int(y.numel())
    model.train()
    return {"n_tokens": n, "nll": nll / max(n, 1), "top1": ok / max(n, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--grad-accum", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--data-dir", type=str, default=None)
    ap.add_argument("--resume", action="store_true", help="resume from out_dir/latest.pt")
    ap.add_argument("--device", type=str, default=None)
    args = ap.parse_args()

    cfg = load_config(args.config, args)
    tcfg = cfg["train"]
    dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(int(tcfg.get("seed", 1337)))
    random.seed(int(tcfg.get("seed", 1337)))
    np.random.seed(int(tcfg.get("seed", 1337)))
    rng = np.random.default_rng(int(tcfg.get("seed", 1337)))

    data_dir = resolve(cfg["data_dir"])
    meta = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
    if int(meta["vocab_size"]) != int(cfg["vocab_size"]):
        raise SystemExit(f"vocab mismatch: config {cfg['vocab_size']} vs data {meta['vocab_size']}")
    train = BinData(data_dir, "train")
    val = BinData(data_dir, "val")
    ctx = int(cfg["ctx"])
    B = int(tcfg["batch_size"])
    accum = int(tcfg.get("grad_accum", 1))
    steps = int(tcfg["max_steps"])
    eval_every = int(tcfg.get("eval_interval", 250))
    eval_batches = int(tcfg.get("eval_batches", 16))
    log_every = int(tcfg.get("log_interval", 25))
    lr_max = float(tcfg["lr"])
    lr_min = float(tcfg.get("min_lr", lr_max * 0.1))
    warm = max(1, int(steps * float(tcfg.get("warmup_frac", 0.05))))
    wd = float(tcfg.get("weight_decay", 0.1))
    use_amp = bool(tcfg.get("bf16", True)) and dev.type == "cuda"
    bpt = float(meta.get("bytes_per_token", meta.get("chars_per_token", 3.7)))
    ln2 = math.log(2)

    out_dir = resolve(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    model = build_model(cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr_max,
                            betas=(float(tcfg.get("beta1", 0.9)), float(tcfg.get("beta2", 0.95))),
                            weight_decay=wd)
    start_step = 0
    best_val = float("inf")
    log_path = out_dir / "train_log.jsonl"
    if args.resume and (out_dir / "latest.pt").exists():
        ck = torch.load(out_dir / "latest.pt", map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        start_step = int(ck["step"]) + 1
        best_val = float(ck.get("best_val", best_val))
        rng = np.random.default_rng(int(tcfg.get("seed", 1337)) + start_step)
        print(f"[resume] {out_dir/'latest.pt'} at step {start_step} (best_val {best_val:.4f})", flush=True)

    val_starts = np.linspace(0, max(1, val.n - ctx - 2), eval_batches * B, dtype=np.int64)
    val_starts = np.clip(val_starts, 0, max(1, val.n - ctx - 2))

    meta_run = {
        "config": cfg, "params": model.num_params(), "device": str(dev),
        "data": {k: meta.get(k) for k in ("vocab_size", "train_tokens", "val_tokens",
                                          "bytes_per_token", "chars_per_token")},
        "tokens_per_step": B * accum * ctx,
        "total_tokens": steps * B * accum * ctx,
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    (out_dir / "run_meta.json").write_text(json.dumps(meta_run, indent=1), encoding="utf-8")
    print(f"[run] {cfg.get('name', '')} | params {model.num_params()/1e6:.2f}M | dev {dev} "
          f"| ctx {ctx} batch {B}x{accum} | steps {steps} | tokens "
          f"{meta_run['total_tokens']/1e6:.1f}M | amp {use_amp}", flush=True)

    t0 = time.time()
    tok_seen = 0
    model.train()
    for step in range(start_step, steps):
        # cosine lr with linear warmup
        if step < warm:
            lr = lr_max * (step + 1) / warm
        else:
            prog = (step - warm) / max(1, steps - warm)
            lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        total_loss = 0.0
        for _ in range(accum):
            x, y = train.batch(rng, B, ctx, dev)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_amp):
                logits, loss, _ = model(x, y)
            (loss / accum).backward()
            total_loss += float(loss.detach()) / accum
            tok_seen += int(y.numel())
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(tcfg.get("grad_clip", 1.0)))
        opt.step()

        if (step + 1) % log_every == 0 or step == start_step:
            el = time.time() - t0
            rec = {"step": step + 1, "loss": round(total_loss, 4), "lr": round(lr, 6),
                   "tokens": tok_seen, "tok_per_s": round(tok_seen / max(el, 1e-6), 1),
                   "elapsed_s": round(el, 1)}
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[train] step {step+1}/{steps} loss {total_loss:.4f} lr {lr:.2e} "
                  f"tok/s {rec['tok_per_s']:.0f} ({el:.0f}s)", flush=True)

        if (step + 1) % eval_every == 0 or step + 1 == steps:
            ev = evaluate(model, val, val_starts, B, ctx, dev, use_amp)
            ev["bpb"] = ev["nll"] / bpt / ln2
            ev["step"] = step + 1
            rec = {"type": "eval", **ev, "elapsed_s": round(time.time() - t0, 1)}
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[eval] step {step+1} nll {ev['nll']:.4f} top1 {ev['top1']*100:.2f}% "
                  f"bpb {ev['bpb']:.3f}", flush=True)
            ck = {"config": cfg, "model": model.state_dict(), "optimizer": opt.state_dict(),
                  "step": step, "best_val": best_val, "eval": ev,
                  "saved": time.strftime("%Y-%m-%dT%H:%M:%S")}
            torch.save(ck, out_dir / "latest.pt")
            if ev["nll"] < best_val:
                best_val = ev["nll"]
                ck["best_val"] = best_val
                torch.save(ck, out_dir / "best.pt")
                print(f"[best] saved {out_dir/'best.pt'} (val nll {best_val:.4f})", flush=True)

    el = time.time() - t0
    print(f"[done] steps {start_step}->{steps} | {tok_seen} tokens in {el:.1f}s "
          f"({tok_seen/max(el,1e-6):.0f} tok/s) | out {out_dir}", flush=True)


if __name__ == "__main__":
    main()
