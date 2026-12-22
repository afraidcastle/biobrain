"""predict.py — recurrent predictive cortex (reservoir computing).

The missing organ: a recurrent state that predicts what comes next in an
experience stream, and can run on its own (feed its predictions back) to
produce thought.

Architecture
    word code (learned co-occurrence SDR, 256 bits)
        -> fixed random recurrent pool x_t (N=600 leaky tanh units)
        -> plastic readout W (V=500 word logits)

        x_t      = (1-a) x_{t-1} + a * tanh(W_rec x_{t-1} + W_in code(w_t) + b)
        logits_t = [code(w_t), x_t, 1] @ W

Learning
    W_rec / W_in / b are fixed (random cortical recurrent wiring, like a
    reservoir / pre-wired cortical sheet). Only the readout W is plastic and is
    trained by least squares — the fixed point of the local error-gated delta
    rule  dW = lr * outer(target - predicted, pre).  No backprop through time.

Experience is plain text: corpus.txt (public-domain books, ~1.7M words),
split 90/10 per book. Everything is compared against n-gram baselines.

Usage
    python3.13 predict.py --train              # learn codes, fit readout, evaluate, save
    python3.13 predict.py --eval               # reload predict.pt and re-evaluate
    python3.13 predict.py --think "the fox"    # free-running thought (own predictions fed back)
"""
import argparse
import random
import re
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

CORPUS = Path("corpus.txt")
CKPT = Path("predict.pt")

CFG = dict(
    vocab_size=500,
    code_size=256,
    code_k=12,
    emb_dim=48,
    n_units=600,
    rho=0.95,
    leak=0.3,
    in_scale=0.5,
    seed=1,
    ridge=1e-4,
)


# ---------------------------------------------------------------- experience
def load_sentences(path=CORPUS):
    """Split a corpus of concatenated Gutenberg books into word-id sentences per doc."""
    raw = Path(path).read_text(encoding="utf-8", errors="ignore")
    chunks = raw.split("*** START")
    docs = []
    if len(chunks) > 1:
        for ch in chunks[1:]:
            end = ch.rfind("*** END")
            docs.append(ch[:end] if end > 0 else ch)
    else:
        if "FABLES" in raw:
            raw = raw[raw.find("FABLES"):]
        docs.append(raw)

    train_sents, val_sents = [], []
    for doc in docs:
        sents = []
        for s in re.split(r'(?<=[.!?])\s+', doc.lower()):
            ws = re.findall(r"[a-z']+", s)
            if 3 <= len(ws) <= 40:
                sents.append(ws)
        k = int(len(sents) * 0.9)
        train_sents += sents[:k]
        val_sents += sents[k:]

    cnt = Counter(w for s in train_sents for w in s)
    vocab = [w for w, _ in cnt.most_common(CFG["vocab_size"])]
    w2i = {w: i for i, w in enumerate(vocab)}

    def enc(S):
        return [s for s in ([[w2i[w] for w in sent if w in w2i] for sent in S]) if len(s) >= 2]

    return vocab, enc(train_sents), enc(val_sents), len(docs)


# ------------------------------------------------------------- word features
def build_codes(train, V, code_size=256, code_k=12, emb_dim=48, seed=0):
    """Learned sparse word codes from co-occurrence (PPMI -> SVD -> random projection -> k-WTA)."""
    torch.manual_seed(seed)
    T = torch.tensor([x for s in train for x in s])
    C = torch.zeros(V * V)
    for d in (1, 2, 3):
        w = 1.0 / d
        for flat in (T[:-d] * V + T[d:], T[d:] * V + T[:-d]):
            C.index_add_(0, flat, torch.full((len(flat),), w))
    C = C.view(V, V)
    row = C.sum(1, keepdim=True) + 1e-6
    col = C.sum(0, keepdim=True) + 1e-6
    pmi = torch.log((C * C.sum()) / (row * col) + 1e-9).clamp(min=0)
    U, S, _ = torch.linalg.svd(pmi, full_matrices=False)
    d = min(emb_dim, U.shape[1])
    E = U[:, :d] * S[:d].sqrt()
    E = E / (E.norm(dim=1, keepdim=True) + 1e-6)
    proj = torch.randn(d, code_size)
    codes = torch.zeros(V, code_size)
    codes.scatter_(1, torch.topk(E @ proj, min(code_k, code_size), dim=1).indices, 1.0)
    return codes


# ------------------------------------------------------------------- model
class PredictiveCortex:
    def __init__(self, vocab, codes, cfg=None):
        self.cfg = dict(CFG)
        if cfg:
            self.cfg.update(cfg)
        self.vocab = list(vocab)
        self.w2i = {w: i for i, w in enumerate(self.vocab)}
        self.codes = codes
        V = len(self.vocab)
        self.V = V
        C = codes.shape[1]
        N = self.cfg["n_units"]
        torch.manual_seed(self.cfg["seed"])
        Wr = torch.randn(N, N) / (N ** 0.5)
        Wr *= self.cfg["rho"] / torch.linalg.eigvals(Wr).abs().max().item()
        self.Wr = Wr
        self.Win = torch.randn(C, N) * self.cfg["in_scale"]
        self.bias = torch.randn(N) * 0.1
        self.W = torch.zeros(C + N + 1, V)
        self.dim = C + N + 1
        self.device = torch.device("cpu")
        self.metrics = {}

    def to(self, device):
        self.device = torch.device(device)
        self.codes = self.codes.to(self.device)
        self.Wr = self.Wr.to(self.device)
        self.Win = self.Win.to(self.device)
        self.bias = self.bias.to(self.device)
        self.W = self.W.to(self.device)
        return self

    # -- readout (least-squares = converged local delta rule) --
    def fit_readout(self, train, batch=128):
        N = self.cfg["n_units"]
        dev = self.device
        G = torch.zeros(self.dim, self.dim, device=dev)
        Bm = torch.zeros(self.dim, self.V, device=dev)
        for i in range(0, len(train), batch):
            chunk = train[i:i + batch]
            Tmax = max(len(s) for s in chunk)
            ids = torch.zeros(len(chunk), Tmax, dtype=torch.long, device=dev)
            lens = torch.tensor([len(s) for s in chunk], device=dev)
            for b, s in enumerate(chunk):
                ids[b, :len(s)] = torch.tensor(s, device=dev)
            x = torch.zeros(len(chunk), N, device=dev)
            for t in range(Tmax - 1):
                x = (1 - self.cfg["leak"]) * x + self.cfg["leak"] * torch.tanh(
                    x @ self.Wr.T + self.codes[ids[:, t]] @ self.Win + self.bias)
                valid = t < (lens - 1)
                if not valid.any():
                    continue
                f = torch.cat([self.codes[ids[valid, t]], x[valid],
                               torch.ones(int(valid.sum()), 1, device=dev)], 1)
                y = ids[valid, t + 1]
                G.add_(f.T @ f)
                Bm.add_(f.T @ F.one_hot(y, self.V).float())
        lam = self.cfg["ridge"] * float(torch.trace(G)) / self.dim
        self.W = torch.linalg.solve(G + lam * torch.eye(self.dim, device=dev), Bm)
        return self

    def _features(self, x, word_id):
        return torch.cat([self.codes[word_id], x, torch.ones(1, device=x.device)])

    @torch.no_grad()
    def evaluate(self, seqs, batch=128, limit=None):
        """Teacher-forced next-word top-1 accuracy."""
        if limit:
            seqs = seqs[:limit]
        N = self.cfg["n_units"]
        dev = self.device
        ok = tot = 0
        for i in range(0, len(seqs), batch):
            chunk = seqs[i:i + batch]
            Tmax = max(len(s) for s in chunk)
            ids = torch.zeros(len(chunk), Tmax, dtype=torch.long, device=dev)
            lens = torch.tensor([len(s) for s in chunk], device=dev)
            for b, s in enumerate(chunk):
                ids[b, :len(s)] = torch.tensor(s, device=dev)
            x = torch.zeros(len(chunk), N, device=dev)
            for t in range(Tmax - 1):
                x = (1 - self.cfg["leak"]) * x + self.cfg["leak"] * torch.tanh(
                    x @ self.Wr.T + self.codes[ids[:, t]] @ self.Win + self.bias)
                valid = t < (lens - 1)
                if not valid.any():
                    continue
                f = torch.cat([self.codes[ids[valid, t]], x[valid],
                               torch.ones(int(valid.sum()), 1, device=dev)], 1)
                pred = (f @ self.W).argmax(1)
                ok += int((pred == ids[valid, t + 1]).sum())
                tot += int(valid.sum())
        return ok / max(tot, 1)

    # -- generation: the network's own predictions become its next input --
    @torch.no_grad()
    def think(self, prompt_words, steps=40, temperature=0.7, top_k=25,
              repetition_penalty=1.5, rng=None):
        rng = rng or random.Random()
        N = self.cfg["n_units"]
        dev = self.device
        x = torch.zeros(N, device=dev)
        out = []
        for w in prompt_words:
            w = w.lower()
            if w in self.w2i:
                x = (1 - self.cfg["leak"]) * x + self.cfg["leak"] * torch.tanh(
                    x @ self.Wr.T + self.codes[self.w2i[w]] @ self.Win + self.bias)
                out.append(w)
        recent = [self.w2i[w] for w in out[-6:]]
        cur = recent[-1] if recent else 0
        for _ in range(steps):
            logits = (self._features(x, cur) @ self.W).detach().cpu().clone()
            for r in recent:
                logits[r] -= repetition_penalty
            if top_k:
                kth = torch.topk(logits, min(top_k, self.V)).values[-1]
                logits[logits < kth] = -1e9
            probs = torch.softmax(logits / max(temperature, 1e-3), dim=0)
            g = torch.Generator().manual_seed(rng.randrange(10 ** 9))
            nxt = int(torch.multinomial(probs, 1, generator=g))
            w = self.vocab[nxt]
            out.append(w)
            recent = (recent + [nxt])[-6:]
            x = (1 - self.cfg["leak"]) * x + self.cfg["leak"] * torch.tanh(
                x @ self.Wr.T + self.codes[nxt] @ self.Win + self.bias)
            cur = nxt
        return out

    # -- persistence --
    def save(self, path=CKPT):
        torch.save({
            "cfg": self.cfg,
            "vocab": self.vocab,
            "codes": self.codes.cpu(),
            "Wr": self.Wr.cpu(),
            "Win": self.Win.cpu(),
            "bias": self.bias.cpu(),
            "W": self.W.cpu(),
            "metrics": self.metrics,
        }, path)
        return path

    @classmethod
    def load(cls, path=CKPT, device=None):
        data = torch.load(path, map_location="cpu", weights_only=False)
        m = cls(data["vocab"], data["codes"], data.get("cfg"))
        m.Wr = data["Wr"]; m.Win = data["Win"]; m.bias = data["bias"]; m.W = data["W"]
        m.metrics = data.get("metrics", {})
        if device is not None:
            m.to(device)
        return m


# ---------------------------------------------------------------- baselines
def ngram_baselines(train, val, V):
    uni = Counter(x for s in train for x in s)
    uni_w = uni.most_common(1)[0][0] if uni else 0
    bi, tri = {}, {}
    for s in train:
        for t in range(len(s) - 1):
            bi.setdefault(s[t], Counter())[s[t + 1]] += 1
            if t >= 1:
                tri.setdefault((s[t - 1], s[t]), Counter())[s[t + 1]] += 1

    def p_bi(s, t):
        c = bi.get(s[t])
        return c.most_common(1)[0][0] if c else uni_w

    def p_tri(s, t):
        if t >= 1:
            c = tri.get((s[t - 1], s[t]))
            if c:
                return c.most_common(1)[0][0]
        return p_bi(s, t)

    tot = ok_u = ok_b = ok_t = 0
    for s in val:
        for t in range(len(s) - 1):
            tot += 1
            ok_u += int(uni_w == s[t + 1])
            ok_b += int(p_bi(s, t) == s[t + 1])
            ok_t += int(p_tri(s, t) == s[t + 1])
    return {"unigram": ok_u / tot, "bigram": ok_b / tot, "trigram": ok_t / tot, "n": tot}


# --------------------------------------------------------------------- main
def train(corpus=CORPUS, save=True, device=None):
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    t0 = time.time()
    vocab, train_s, val_s, ndocs = load_sentences(corpus)
    ntr = sum(map(len, train_s)); nva = sum(map(len, val_s))
    print(f"[device] {device} | corpus {ndocs} documents | vocab {len(vocab)} | "
          f"train {ntr} tokens | val {nva} tokens")

    base = ngram_baselines(train_s, val_s, len(vocab))
    print(f"[baselines] unigram {base['unigram']*100:.1f}%  bigram {base['bigram']*100:.1f}%  "
          f"trigram {base['trigram']*100:.1f}%  (n={base['n']})")

    codes = build_codes(train_s, len(vocab), CFG["code_size"], CFG["code_k"],
                        CFG["emb_dim"], seed=0)
    print(f"[codes] {len(vocab)} learned word codes ({CFG['code_size']} bits, k={CFG['code_k']})  "
          f"t={time.time()-t0:.0f}s")

    m = PredictiveCortex(vocab, codes).to(device)
    m.fit_readout(train_s)
    val_acc = m.evaluate(val_s)
    tr_acc = m.evaluate(train_s, limit=40)
    m.metrics = {"val_top1": val_acc, "train_top1": tr_acc, "baselines": base,
                 "tokens_train": ntr, "tokens_val": nva}
    print(f"[reservoir N={CFG['n_units']}] val top-1 {val_acc*100:.1f}%   "
          f"train top-1 {tr_acc*100:.1f}%   t={time.time()-t0:.0f}s")
    print(f"  (vs bigram {base['bigram']*100:.1f}%, trigram {base['trigram']*100:.1f}%)")

    rng = random.Random(0)
    for prompt in (["the", "fox"], ["the", "lion"], ["he", "was"]):
        print(f"[think] {' '.join(prompt)} -> {' '.join(m.think(prompt, steps=24, rng=rng))}")

    if save:
        p = m.save()
        print(f"[saved] {p} ({p.stat().st_size/1e6:.1f} MB)")
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--think", type=str, default=None,
                    help="prompt words, e.g. --think 'the fox'")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-k", type=int, default=25)
    ap.add_argument("--corpus", type=str, default=str(CORPUS))
    ap.add_argument("--device", type=str, default=None, help="cpu | cuda | auto")
    args = ap.parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    if args.train:
        train(Path(args.corpus), device=device)
    if args.eval:
        m = PredictiveCortex.load(device=device)
        vocab, train_s, val_s, _ = load_sentences(Path(args.corpus))
        print(f"[eval] device {device} | val top-1 {m.evaluate(val_s)*100:.1f}%   saved metrics: "
              f"{ {k: round(v, 3) for k, v in m.metrics.items() if isinstance(v, float)} }")
    if args.think:
        m = PredictiveCortex.load(device=device)
        rng = random.Random()
        words = m.think(args.think.split(), steps=args.steps,
                        temperature=args.temperature, top_k=args.top_k, rng=rng)
        print("  " + " ".join(words))


if __name__ == "__main__":
    main()
