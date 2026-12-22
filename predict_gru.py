"""predict_gru.py — gradient-trained recurrent baseline on the same split.

predict.py keeps the recurrent wiring fixed (reservoir) + linear readout and
tops out at ~15% held-out top-1. Letting the recurrent weights themselves be
learned with backprop through time (1-layer GRU, 256 units, emb 96) reaches
16.3% top-1 / 29.8% top-3 / 37.3% top-5 on the same 19-book split.
Still not 30% top-1 at V=500 — that needs the model/data ladder in the notes.

Usage
    python3.13 predict_gru.py --train --epochs 12   # ~4 min on CPU, saves predict_gru.pt
    python3.13 predict_gru.py --eval
    python3.13 predict_gru.py --think "the fox"
"""
import argparse
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from predict import load_sentences, ngram_baselines

CKPT = Path("predict_gru.pt")
SEQ = 64
BS = 256
EMB = 96
HID = 256


class GRULM(nn.Module):
    def __init__(self, vocab_size, emb=EMB, hid=HID):
        super().__init__()
        self.emb = nn.Embedding(vocab_size + 1, emb, padding_idx=0)
        self.gru = nn.GRU(emb, hid, batch_first=True)
        self.out = nn.Linear(hid, vocab_size + 1)

    def forward(self, x, h=None):
        o, h = self.gru(self.emb(x), h)
        return self.out(o), h


def make_blocks(train_s, V):
    EOS = V
    stream = []
    for s in train_s:
        stream.extend(s)
        stream.append(EOS)
    stream = torch.tensor(stream, dtype=torch.long)
    return stream.unfold(0, SEQ + 1, SEQ).contiguous()


@torch.no_grad()
def evaluate(model, val_s, V, bs=128, device=None):
    device = device or next(model.parameters()).device
    model.eval()
    ok = tot = 0
    for i in range(0, len(val_s), bs):
        chunk = val_s[i:i + bs]
        Tm = max(len(s) for s in chunk)
        ids = torch.zeros(len(chunk), Tm, dtype=torch.long, device=device)
        lens = torch.tensor([len(s) for s in chunk])
        for b, s in enumerate(chunk):
            ids[b, :len(s)] = torch.tensor(s, device=device)
        logits, _ = model(ids[:, :-1])
        logits = logits[:, :, :V]           # EOS cannot be predicted at eval
        pred = logits.argmax(-1)
        for b in range(len(chunk)):
            n = int(lens[b]) - 1
            ok += int((pred[b, :n] == ids[b, 1:int(lens[b])]).sum())
            tot += n
    model.train()
    return ok / max(tot, 1)


def train(epochs=12, device=None):
    torch.manual_seed(0)
    random.seed(0)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    t0 = time.time()
    vocab, train_s, val_s, _ = load_sentences()
    V = len(vocab)
    base = ngram_baselines(train_s, val_s, V)
    print(f"[device] {device} | vocab {V} | train {sum(map(len, train_s))} | val {sum(map(len, val_s))} tokens")
    print(f"[baselines] bigram {base['bigram']*100:.1f}% trigram {base['trigram']*100:.1f}%")

    blocks = make_blocks(train_s, V).to(device)
    n_blocks = blocks.shape[0]
    model = GRULM(V).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=3e-4)
    best = 0.0
    for ep in range(epochs):
        perm = torch.randperm(n_blocks)
        loss_sum = 0.0
        nsteps = 0
        for i in range(0, n_blocks, BS):
            idx = perm[i:i + BS]
            xb, yb = blocks[idx, :-1], blocks[idx, 1:]
            logits, _ = model(xb)
            loss = F.cross_entropy(logits.reshape(-1, V + 1), yb.reshape(-1))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            loss_sum += loss.item()
            nsteps += 1
        sched.step()
        acc = evaluate(model, val_s, V, device=device)
        print(f"epoch {ep+1}: loss {loss_sum/nsteps:.3f}  val top-1 {acc*100:.1f}%  "
              f"t={time.time()-t0:.0f}s")
        if acc > best:
            best = acc
            state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            torch.save({"state": state, "vocab": vocab, "V": V,
                        "metrics": {"val_top1": acc, "baselines": base}}, CKPT)
    print(f"[saved] {CKPT} (best val {best*100:.1f}%)")
    return model


def load(device=None):
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    data = torch.load(CKPT, map_location="cpu", weights_only=False)
    model = GRULM(data["V"])
    model.load_state_dict(data["state"])
    model = model.to(device)
    model.eval()
    return model, data["vocab"], data["V"], data.get("metrics", {})


@torch.no_grad()
def think(model, vocab, V, prompt_words, steps=40, temperature=0.8, top_k=30,
          repetition_penalty=1.5, rng=None):
    rng = rng or random.Random()
    device = next(model.parameters()).device
    w2i = {w: i for i, w in enumerate(vocab)}
    ids = [w2i[w] for w in prompt_words if w in w2i]
    out = list(ids)
    if not out:
        out = [0]
    x = torch.tensor([out], device=device)
    h = None
    gen = []
    for _ in range(steps):
        logits, h = model(x[:, -1:], h)
        lg = logits[0, 0, :V].detach().cpu().clone()
        for r in gen[-4:]:
            lg[r] -= repetition_penalty
        kth = torch.topk(lg, top_k).values[-1]
        lg[lg < kth] = -1e9
        p = torch.softmax(lg / max(temperature, 1e-3), 0)
        nxt = int(torch.multinomial(p, 1, generator=torch.Generator().manual_seed(rng.randrange(10**9))))
        gen.append(nxt)
    return " ".join(prompt_words + [vocab[i] for i in gen])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--think", type=str, default=None)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--device", type=str, default=None, help="cpu | cuda | auto")
    args = ap.parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    if args.train:
        train(args.epochs, device=device)
    if args.eval:
        model, vocab, V, metrics = load(device=device)
        _, _, val_s, _ = load_sentences()
        print(f"[eval] device {device} | val top-1 {evaluate(model, val_s, V, device=device)*100:.1f}%  "
              f"saved: { {k: round(v, 3) for k, v in metrics.items() if isinstance(v, float)} }")
    if args.think:
        model, vocab, V, _ = load(device=device)
        print("  " + " ".join(think(model, vocab, V, args.think.split(), steps=args.steps).split()))


if __name__ == "__main__":
    main()
