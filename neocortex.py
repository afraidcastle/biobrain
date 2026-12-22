"""neocortex.py — slow semantic memory and free-running thought.

The hippocampus (bio_brain.py + continual.py) stores arbitrary one-shot
associations between random word codes. The neocortex is its slow complement:
it learns from statistics of experience, so words used in similar contexts get
overlapping sparse codes (a distributed "meaning" space). Similar words share
bits, so activation can flow from one concept to related ones.

Built from a text corpus with three local/unsupervised steps:
  1. co-occurrence counts inside a +/-4 word window   -> PPMI matrix
  2. SVD (the mathematical equivalent of Hebbian PCA / Oja convergence) -> 48-d embedding
  3. random projection + top-k winner-take-all        -> 64-bit sparse code (k=6)

`SemanticCortex.think()` is a spreading-activation loop (Collins & Loftus style):
  - working memory: decaying activation vector over concepts
  - spreading: concepts activate their semantic neighbours
  - attention: softmax competition picks one concept at a time (the "spotlight")
  - adaptation: recently active concepts are refractory (prevents 2-cycles)
  - drives: curiosity boosts novel words, boredom raises temperature (wandering)

Run:
  python3.13 neocortex.py --build        # learn word_codes.json from corpus.txt
  python3.13 neocortex.py --think cat    # inspect a thought chain
"""
import argparse
import json
import random
import re
from collections import Counter, deque
from pathlib import Path

import torch

CORPUS_FILE = Path("corpus_fables.txt") if Path("corpus_fables.txt").exists() else Path("corpus.txt")
CODE_FILE = Path("word_codes.json")
SIZE, K, DIM = 64, 6, 48


def tokenize(text: str):
    return re.findall(r"[a-z']+", text.lower())


def brain_vocabulary():
    """Words the hippocampus knows (from brain_dataset)."""
    from brain_dataset import get_all_association_pairs
    return sorted({w for p in get_all_association_pairs() for w in p})


def experience_text(extra_text: str = "") -> str:
    """Aesop-style corpus file + the brain's own sentences and pairs as experience."""
    from brain_dataset import get_speech_dataset, get_all_association_pairs
    parts = []
    if CORPUS_FILE.exists():
        parts.append(CORPUS_FILE.read_text(encoding="utf-8", errors="ignore"))
    parts += [s for _, _, s in get_speech_dataset()]
    parts += [f"{x} {y}" for x, y in get_all_association_pairs()]
    if extra_text:
        parts.append(extra_text)
    return "\n".join(parts)


def build_codes(words=None, text=None, size=SIZE, k=K, dim=DIM, seed=0):
    """Learn sparse word codes from co-occurrence in raw experience."""
    torch.manual_seed(seed)
    words = list(words) if words is not None else brain_vocabulary()
    text = experience_text() if text is None else text
    wi = {w: i for i, w in enumerate(words)}
    V = len(words)
    toks = tokenize(text)

    C = torch.zeros(V, V)
    for pos, t in enumerate(toks):
        i = wi.get(t)
        if i is None:
            continue
        for d in range(1, 5):
            for jpos in (pos - d, pos + d):
                if 0 <= jpos < len(toks):
                    j = wi.get(toks[jpos])
                    if j is not None and j != i:
                        C[i, j] += 1.0 / d

    row = C.sum(1, keepdim=True) + 1e-6
    col = C.sum(0, keepdim=True) + 1e-6
    pmi = torch.log((C * C.sum()) / (row * col) + 1e-9).clamp(min=0)
    U, S, _ = torch.linalg.svd(pmi, full_matrices=False)
    d = min(dim, U.shape[1])
    E = U[:, :d] * S[:d].sqrt()
    E = E / (E.norm(dim=1, keepdim=True) + 1e-6)

    proj = E @ torch.randn(d, size)
    codes = torch.zeros(V, size)
    codes.scatter_(1, torch.topk(proj, min(k, size), dim=1).indices, 1.0)
    return {w: [int(i) for i in codes[wi[w]].nonzero(as_tuple=True)[0]] for w in words}


def save_codes(codes: dict, path=CODE_FILE):
    Path(path).write_text(json.dumps({
        "config": {"size": SIZE, "k": K, "dim": DIM},
        "codes": codes,
    }), encoding="utf-8")


def load_codes(path=CODE_FILE):
    p = Path(path)
    if not p.exists():
        return None
    data = json.loads(p.read_text(encoding="utf-8"))
    size = int(data.get("config", {}).get("size", SIZE))
    out = {}
    for w, idxs in data["codes"].items():
        v = torch.zeros(size)
        v[torch.tensor(idxs, dtype=torch.long)] = 1.0
        out[w] = v
    return out


class SemanticCortex:
    """Spreading-activation thought over learned semantic codes."""

    def __init__(self, codes: dict, n_neighbors: int = 10):
        self.words = sorted(codes)
        self.w2i = {w: i for i, w in enumerate(self.words)}
        self.codes = torch.stack([codes[w] for w in self.words])
        n = self.codes.norm(dim=1, keepdim=True) + 1e-6
        sim = (self.codes @ self.codes.T) / (n @ n.T)
        # sparse cortical graph: keep the strongest neighbours of each concept
        self.M = torch.zeros_like(sim)
        vals, idx = torch.topk(sim, min(n_neighbors + 1, len(self.words)), dim=1)
        self.M.scatter_(1, idx[:, 1:], vals[:, 1:].clamp(min=0))
        self.sim = sim

    def neighbours(self, word: str, n: int = 8):
        if word not in self.w2i:
            return []
        i = self.w2i[word]
        s = self.M[i]
        vals, idx = torch.topk(s, min(n, len(self.words)))
        return [(self.words[int(j)], round(float(v), 2)) for v, j in zip(vals, idx) if v > 0.05]

    def think(self, seed: str, steps: int = 10, drives: dict | None = None,
              rng: random.Random | None = None, temp: float = 0.18,
              decay: float = 0.6, refractory: float = 0.5) -> list[str]:
        """Free-running stream of associations from `seed`."""
        if seed not in self.w2i:
            return [seed]
        rng = rng or random.Random()
        drives = drives or {}
        curiosity = float(drives.get("curiosity", 0.5))
        boredom = float(drives.get("boredom", 0.0))
        temp = temp + 0.5 * boredom
        V = len(self.words)

        act = torch.zeros(V)
        act[self.w2i[seed]] = 1.0
        recent = deque([self.w2i[seed]], maxlen=4)
        seen = Counter({seed: 1})
        chain = [seed]

        for _ in range(steps):
            drive = self.M.T @ act
            if float(drive.max()) < 1e-4:
                break
            drive = drive / (float(drive.max()) + 1e-6)
            novelty = torch.tensor([1.0 / (1 + seen[w]) for w in self.words])
            score = drive * (1.0 + curiosity * novelty)   # multiplicative salience
            for r in recent:
                score[r] -= refractory * (1.0 if r != recent[-1] else 0.6)
            if float(score.max()) < 0.05:
                break
            p = torch.softmax(score / max(temp, 1e-3), dim=0)
            nxt = int(torch.multinomial(p, 1, generator=torch.Generator().manual_seed(rng.randrange(10**9))))
            w = self.words[nxt]
            if w == chain[-1]:
                break
            chain.append(w)
            seen[w] += 1
            recent.append(nxt)
            act = decay * act
            act[nxt] += 1.0
        return chain


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--think", type=str, default=None)
    ap.add_argument("--steps", type=int, default=10)
    args = ap.parse_args()

    if args.build:
        codes = build_codes()
        save_codes(codes)
        sem = SemanticCortex(load_codes())
        print(f"[neocortex] learned {len(codes)} semantic codes "
              f"from {CORPUS_FILE} -> {CODE_FILE}")
        for w in ["cat", "apple", "hello", "water", "book", "sleep", "eat"]:
            if w in sem.w2i:
                print(f"  {w}: {sem.neighbours(w, 5)}")
    if args.think:
        sem = SemanticCortex(load_codes())
        print("  " + " -> ".join(sem.think(args.think, steps=args.steps)))


if __name__ == "__main__":
    main()
