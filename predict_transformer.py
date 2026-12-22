"""predict_transformer.py — small decoder-only transformer language model.

The gradient-trained big sibling of predict_gru.py / predict_plastic.py on the
same split and vocabulary: V=500 (top words, EOS between sentences), 19-book
corpus.txt, held-out = last 10% of each book.

Architecture
    token embedding (V+1, d) + learned positional embedding (ctx, d), tied output head
    n_layers pre-LN TransformerEncoder blocks, causal mask, GELU FFN, dropout
    cross-entropy on every position; AdamW + cosine LR with warmup; optional bf16 autocast

Usage
    python3.13 predict_transformer.py --train --epochs 20
    python3.13 predict_transformer.py --eval
    python3.13 predict_transformer.py --think "the fox"

GPU: auto-selects cuda; RTX 3050 4 GB fits d=256/4 layers/ctx=128/batch 64.
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from predict import load_sentences, ngram_baselines

CKPT = Path("predict_transformer.pt")
HIST = Path("transformer_history.json")

CFG = dict(
    d_model=256,
    n_layers=4,
    n_heads=4,
    d_ff=1024,
    dropout=0.1,
    ctx=128,
    batch=64,
    lr=3e-4,
    weight_decay=0.01,
    warmup_frac=0.05,
    grad_clip=1.0,
    amp=True,
)


class TransformerLM(nn.Module):
    def __init__(self, vocab_size, cfg):
        super().__init__()
        self.cfg = dict(cfg)
        d = cfg["d_model"]
        self.vocab_size = vocab_size
        self.tok = nn.Embedding(vocab_size + 1, d)
        self.pos = nn.Embedding(cfg["ctx"], d)
        self.drop = nn.Dropout(cfg["dropout"])
        layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=cfg["n_heads"], dim_feedforward=cfg["d_ff"],
            dropout=cfg["dropout"], activation="gelu",
            batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, num_layers=cfg["n_layers"],
                                            enable_nested_tensor=False)
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab_size + 1, bias=False)
        self.head.weight = self.tok.weight           # weight tying
        # GPT-style init: small weights, LayerNorm at 1/0
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def hidden(self, idx):
        B, T = idx.shape
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))[None]
        x = self.drop(x)
        mask = torch.triu(torch.full((T, T), float("-inf"), device=idx.device), 1)
        x = self.blocks(x, mask=mask)
        return self.ln_f(x)

    def forward(self, idx):
        return self.head(self.hidden(idx))


def make_blocks(train_s, V, ctx):
    stream = []
    for s in train_s:
        stream.extend(s)
        stream.append(V)                              # EOS = V
    stream = torch.tensor(stream, dtype=torch.long)
    return stream.unfold(0, ctx + 1, ctx).contiguous()


@torch.no_grad()
def evaluate(model, val_s, V, ctx, device, bs=128):
    """Teacher-forced top-1 / top-5 on held-out sentences (EOS excluded from scoring)."""
    model.eval()
    ok1 = ok5 = tot = 0
    for i in range(0, len(val_s), bs):
        chunk = val_s[i:i + bs]
        Tm = min(max(len(s) for s in chunk) - 1, ctx)
        ids = torch.zeros(len(chunk), Tm + 1, dtype=torch.long, device=device)
        lens = torch.tensor([len(s) for s in chunk])
        for j, s in enumerate(chunk):
            n = min(len(s), Tm + 1)
            ids[j, :n] = torch.tensor(s[:n], device=device)
        logits = model(ids[:, :-1])[:, :, :V]
        pred1 = logits.argmax(-1)
        top5 = logits.topk(5, dim=-1).indices
        for j in range(len(chunk)):
            n = min(int(lens[j]) - 1, Tm)
            tgt = ids[j, 1:n + 1]
            ok1 += int((pred1[j, :n] == tgt).sum())
            ok5 += int((top5[j, :n] == tgt[:, None]).any(-1).sum())
            tot += n
    model.train()
    return ok1 / max(tot, 1), ok5 / max(tot, 1)


@torch.no_grad()
def think(model, vocab, V, cfg, prompt_words, steps=60, temperature=0.8,
          top_k=30, repetition_penalty=1.5, rng=None):
    rng = rng or random.Random()
    device = next(model.parameters()).device
    ctx = cfg["ctx"]
    w2i = {w: i for i, w in enumerate(vocab)}
    ids = [w2i[w] for w in prompt_words if w in w2i] or [0]
    gen = []
    for _ in range(steps):
        window = (ids + gen)[-ctx:]
        x = torch.tensor([window], device=device)
        logits = model(x)[0, -1, :V].detach().cpu().clone()
        for r in gen[-4:]:
            logits[r] -= repetition_penalty
        kth = torch.topk(logits, min(top_k, V)).values[-1]
        logits[logits < kth] = -1e9
        p = torch.softmax(logits / max(temperature, 1e-3), 0)
        nxt = int(torch.multinomial(p, 1, generator=torch.Generator().manual_seed(rng.randrange(10 ** 9))))
        gen.append(nxt)
    return " ".join(prompt_words + [vocab[i] for i in gen])


def train(epochs=20, corpus=None, device=None, overrides=None, resume=False):
    cfg = dict(CFG)
    if overrides:
        cfg.update({k: v for k, v in overrides.items() if v is not None})
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    torch.manual_seed(0); random.seed(0)
    t0 = time.time()

    vocab, train_s, val_s, ndocs = load_sentences(corpus) if corpus else load_sentences()
    V = len(vocab)
    base = ngram_baselines(train_s, val_s, V)
    print(f"[device] {device} | docs {ndocs} | vocab {V} | train {sum(map(len, train_s))} | "
          f"val {sum(map(len, val_s))} tokens")
    print(f"[baselines] bigram {base['bigram']*100:.1f}%  trigram {base['trigram']*100:.1f}%")

    blocks = make_blocks(train_s, V, cfg["ctx"]).to(device)
    n_blocks = blocks.shape[0]

    resume_state = None
    start_epoch = 0
    history = []
    if resume and CKPT.exists():
        ck = torch.load(CKPT, map_location="cpu", weights_only=False)
        cfg_ck = dict(CFG); cfg_ck.update(ck.get("cfg", {}))
        if len(ck.get("vocab", [])) == V:
            cfg = cfg_ck
            model = TransformerLM(V, cfg).to(device)
            model.load_state_dict(ck["state"])
            resume_state = ck
            history = list(ck.get("history", []))
            start_epoch = int(ck.get("epochs_done", len(history)))
            print(f"[resume] continuing from epoch {start_epoch} "
                  f"(best val {ck.get('metrics', {}).get('val_top1', 0)*100:.1f}%)")
        else:
            print("[resume] checkpoint vocab differs from corpus — starting fresh")
    if resume_state is None:
        model = TransformerLM(V, cfg).to(device)

    nparams = sum(p.numel() for p in model.parameters())
    print(f"[model] d={cfg['d_model']} layers={cfg['n_layers']} heads={cfg['n_heads']} "
          f"ctx={cfg['ctx']} params={nparams/1e6:.2f}M blocks={n_blocks}")

    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                            weight_decay=cfg["weight_decay"], betas=(0.9, 0.95))
    steps_per_epoch = math.ceil(n_blocks / cfg["batch"])
    total_epochs = start_epoch + epochs
    total_steps = max(1, total_epochs * steps_per_epoch)
    warmup = max(1, int(cfg["warmup_frac"] * total_steps))
    if resume_state is not None and resume_state.get("opt"):
        try:
            opt.load_state_dict(resume_state["opt"])
        except Exception:
            pass

    def lr_at(step):
        if step < warmup:
            return cfg["lr"] * (step + 1) / warmup
        p = (step - warmup) / max(1, total_steps - warmup)
        return cfg["lr"] * 0.5 * (1 + math.cos(math.pi * min(1.0, p)))

    use_amp = cfg["amp"] and device.type == "cuda"
    best = float((resume_state or {}).get("metrics", {}).get("val_top1", 0.0))
    step = start_epoch * steps_per_epoch
    for ep in range(start_epoch, total_epochs):
        perm = torch.randperm(n_blocks, device=device)
        loss_sum = 0.0
        nb = 0
        for i in range(0, n_blocks, cfg["batch"]):
            idx = perm[i:i + cfg["batch"]]
            xb, yb = blocks[idx, :-1], blocks[idx, 1:]
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            if use_amp:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    logits = model(xb)
                    loss = F.cross_entropy(logits.reshape(-1, V + 1), yb.reshape(-1))
            else:
                logits = model(xb)
                loss = F.cross_entropy(logits.reshape(-1, V + 1), yb.reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            opt.step()
            loss_sum += loss.item(); nb += 1; step += 1
            if nb % 50 == 0:
                print(f"  ep{ep+1} step {nb}/{steps_per_epoch} loss {loss_sum/nb:.3f} "
                      f"lr {lr_at(step):.2e} t={time.time()-t0:.0f}s", flush=True)
        acc1, acc5 = evaluate(model, val_s, V, cfg["ctx"], device)
        history.append({"epoch": ep + 1, "loss": round(loss_sum / max(nb, 1), 4),
                        "val_top1": round(acc1, 4), "val_top5": round(acc5, 4),
                        "t": round(time.time() - t0, 1)})
        print(f"epoch {ep+1}: loss {loss_sum/max(nb,1):.3f}  val top-1 {acc1*100:.1f}%  "
              f"top-5 {acc5*100:.1f}%  t={time.time()-t0:.0f}s", flush=True)
        # always keep the latest checkpoint so a pre-empted rented GPU loses <=1 epoch
        torch.save({"cfg": cfg, "vocab": vocab,
                    "state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "opt": opt.state_dict(), "history": history,
                    "epochs_done": ep + 1,
                    "metrics": {"val_top1": max(best, acc1),
                                "val_top5": acc5 if acc1 >= best else history[-1]["val_top5"],
                                "baselines": base}},
                   CKPT)
        best = max(best, acc1)
        HIST.write_text(json.dumps(history, indent=1))
    print(f"[saved] {CKPT} (best val top-1 {best*100:.1f}%)")
    return model


def load(device=None, path=CKPT):
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    data = torch.load(path, map_location="cpu", weights_only=False)
    cfg = dict(CFG); cfg.update(data.get("cfg", {}))
    model = TransformerLM(len(data["vocab"]), cfg)
    model.load_state_dict(data["state"])
    model = model.to(device)
    model.eval()
    return model, data["vocab"], cfg, data.get("metrics", {})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--resume", action="store_true", help="continue from predict_transformer.pt")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--think", type=str, default=None)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--corpus", type=str, default=None)
    ap.add_argument("--d_model", type=int, default=None)
    ap.add_argument("--layers", type=int, default=None)
    ap.add_argument("--heads", type=int, default=None)
    ap.add_argument("--ctx", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--no-amp", action="store_true")
    args = ap.parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    overrides = dict(d_model=args.d_model, n_layers=args.layers, n_heads=args.heads,
                     ctx=args.ctx, batch=args.batch, lr=args.lr)
    if args.no_amp:
        overrides["amp"] = False

    if args.train:
        train(args.epochs, corpus=args.corpus, device=device, overrides=overrides,
              resume=args.resume)
    if args.eval:
        model, vocab, cfg, metrics = load(device=device)
        _, _, val_s, _ = load_sentences(Path(args.corpus)) if args.corpus else load_sentences()
        a1, a5 = evaluate(model, val_s, len(vocab), cfg["ctx"], torch.device(device))
        print(f"[eval] device {device} | val top-1 {a1*100:.1f}%  top-5 {a5*100:.1f}%  "
              f"saved: { {'val_top1': round(metrics.get('val_top1', 0), 3)} }")
    if args.think:
        model, vocab, cfg, _ = load(device=device)
        print("  " + think(model, vocab, len(vocab), cfg, args.think.split(), steps=args.steps))


if __name__ == "__main__":
    main()
