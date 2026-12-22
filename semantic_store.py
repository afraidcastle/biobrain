"""semantic_store.py — slow semantic memory distilled from selected episodes (item D).

Complementary learning systems, second half: `live.EpisodicMemory` keeps every
one-shot episode (fast, exact, no generalisation). `SemanticStore` is its slow
counterpart: it consumes only the *selected* episodes -- high-surprise
(novel / unexpected) and high-confidence (routine, the base was certain) -- and
distils them into

  1. a vocabulary co-occurrence matrix C over the selected positions,
  2. sparse semantic codes (PPMI -> SVD -> random projection -> top-k, the same
     recipe as neocortex.build_codes) for the live V=500 vocabulary,
  3. a directed transition table T (previous token -> next token) for the
     selected positions.

Prediction from the store: p(y | last token) = (1-lam) * T[last] normalised +
lam * (mass propagated over the semantic-code similarity graph), so a transition
seen for one word also transfers mass to its semantic neighbours (generalisation
the episodic store does not have).

The store is written by `LiveLearner.sleep(..., semantic=store)` and can be
saved/loaded (torch payload, ~2 MB for V=500).

    sem = SemanticStore(V=500)
    info = sem.consolidate(episode_vals, episode_surprises)   # selects extremes
    sem.evaluate(held_out_sents)   # {'top1_raw','top1_sem','n','lam'}
"""
from pathlib import Path

import torch


class SemanticStore:
    def __init__(self, V, code_size=64, k=8, dim=48, window=4, hi=0.75, lo=0.25,
                 seed=0, lam=0.25, select_q=0.25):
        self.V = int(V)
        self.code_size = int(code_size)
        self.k = int(k)
        self.dim = int(dim)
        self.window = int(window)
        self.hi = float(hi)          # fallback fixed thresholds (surprise scale)
        self.lo = float(lo)
        self.select_q = float(select_q)   # quantile selection: top/bottom select_q of surprise
        self.seed = int(seed)
        self.lam = float(lam)
        self.hi_used = self.hi
        self.lo_used = self.lo
        self.C = torch.zeros(self.V, self.V)
        self.T = torch.zeros(self.V, self.V)
        self.codes = None
        self.S = None
        self.n_positions = 0
        self.n_selected = 0
        self.n_transitions = 0

    # ------------------------------------------------------------ ingestion
    def consolidate(self, vals, surprises, hi=None, lo=None):
        """Distil selected positions of an episode stream into the store.

        vals      : (N,) target token ids in reading order (EpisodicMemory.vals)
        surprises : (N,) 1 - p_base(target) per position (EpisodicMemory.surprises)
        Selection: surprise >= hi (high-surprise, novel) OR surprise <= lo
        (high-confidence, routine). If hi/lo are not given, thresholds are the
        (1 - select_q) and select_q quantiles of this stream's surprises
        (default: top/bottom quartile; the fixed 0.75/0.25 thresholds select
        ~94% of positions because surprise sits near 0.9 almost everywhere).
        Rebuilds C, T and codes from scratch each call.
        """
        v = torch.as_tensor(vals).long().cpu()
        s = torch.as_tensor(surprises).float().cpu()
        if hi is None or lo is None:
            q = self.select_q
            hi = float(torch.quantile(s, 1.0 - q)) if hi is None else float(hi)
            lo = float(torch.quantile(s, q)) if lo is None else float(lo)
        self.hi_used, self.lo_used = float(hi), float(lo)
        N = int(len(v))
        self.C = torch.zeros(self.V, self.V)
        self.T = torch.zeros(self.V, self.V)
        self.n_transitions = 0
        sel = (s >= hi) | (s <= lo)
        idx = torch.nonzero(sel, as_tuple=False).squeeze(1).tolist()
        for i in idx:
            t = int(v[i])
            for d in range(1, self.window + 1):
                if i - d >= 0:
                    self.C[t, int(v[i - d])] += 1.0 / d
                if i + d < N:
                    self.C[t, int(v[i + d])] += 1.0 / d
            if i > 0:
                self.T[int(v[i - 1]), t] += 1.0
                self.n_transitions += 1
            if i + 1 < N:
                self.T[t, int(v[i + 1])] += 1.0
                self.n_transitions += 1
        self.n_positions = N
        self.n_selected = len(idx)
        self.C = 0.5 * (self.C + self.C.T)
        self._build_codes()
        return self.stats()

    def _build_codes(self):
        torch.manual_seed(self.seed)
        C = self.C
        row = C.sum(1, keepdim=True) + 1e-6
        col = C.sum(0, keepdim=True) + 1e-6
        pmi = torch.log((C * C.sum()) / (row * col) + 1e-9).clamp(min=0)
        U, S, _ = torch.linalg.svd(pmi, full_matrices=False)
        d = min(self.dim, U.shape[1])
        E = U[:, :d] * S[:d].sqrt()
        E = E / (E.norm(dim=1, keepdim=True) + 1e-6)
        proj = E @ torch.randn(d, self.code_size)
        codes = torch.zeros(self.V, self.code_size)
        codes.scatter_(1, torch.topk(proj, min(self.k, self.code_size), dim=1).indices, 1.0)
        self.codes = codes
        n = codes.norm(dim=1, keepdim=True) + 1e-6
        sim = (codes @ codes.T) / (n @ n.T)
        sim.fill_diagonal_(0.0)
        self.S = sim.clamp(min=0)
        return codes

    # ----------------------------------------------------------- prediction
    def probs(self, ctx, smooth=True, lam=None, mode="ctx", eps=1e-9):
        """Next-token distribution for last-token ids ctx (Q,): (Q, V).

        smooth with mode="ctx" (default) propagates the observed context to its
        semantic neighbours' transition rows: p ~= (1-lam)*T[ctx] + lam*K[ctx]@T
        where K is the row-normalised semantic-code similarity graph (a word
        whose exact transition was never consolidated inherits the transitions
        of semantically similar contexts). mode="out" instead smooths the output
        distribution over the code graph (measured: hurts, 12.0% -> 11.4%).
        """
        lam = self.lam if lam is None else float(lam)
        ctx = torch.as_tensor(ctx).long()
        T = self.T[ctx]
        out = T / T.sum(-1, keepdim=True).clamp_min(eps)
        if smooth and self.S is not None:
            if mode == "ctx":
                Sc = self.S[ctx].clamp(min=0)
                Sc = Sc / (Sc.sum(1, keepdim=True) + eps)
                prop = Sc @ self.T
                prop = prop / prop.sum(-1, keepdim=True).clamp_min(eps)
            else:
                Sm = self.S.clamp(min=0)
                Sm = Sm / (Sm.sum(1, keepdim=True) + eps)
                prop = out @ Sm.T
            out = (1.0 - lam) * out + lam * prop
        return out

    def evaluate(self, sents, lam=None, sweep=None, mode="ctx", chunk=4096):
        """Teacher-forced top-1 on held-out sentences (context = previous token).

        Returns top1_raw (transition table only) and top1_sem (transition table
        smoothed over the semantic code graph). `sweep` (list of lam) adds
        top1_sem_sweep = {lam: top-1}.
        """
        ctxs, tgts = [], []
        for s in sents:
            for a, b in zip(s[:-1], s[1:]):
                ctxs.append(int(a)); tgts.append(int(b))
        n = len(ctxs)
        if n == 0:
            return {"n": 0, "top1_raw": None, "top1_sem": None, "lam": self.lam}
        ctx = torch.tensor(ctxs); tgt = torch.tensor(tgts)
        res = {"n": n, "lam": self.lam if lam is None else float(lam), "mode": mode}
        for name, smooth in (("top1_raw", False), ("top1_sem", True)):
            ok = 0
            for i in range(0, n, chunk):
                p = self.probs(ctx[i:i + chunk], smooth=smooth, lam=lam, mode=mode)
                ok += int((p.argmax(-1) == tgt[i:i + chunk]).sum())
            res[name] = round(ok / n, 5)
        if sweep:
            sw = {}
            for l in sweep:
                ok = 0
                for i in range(0, n, chunk):
                    p = self.probs(ctx[i:i + chunk], smooth=True, lam=float(l), mode=mode)
                    ok += int((p.argmax(-1) == tgt[i:i + chunk]).sum())
                sw[str(l)] = round(ok / n, 5)
            res["top1_sem_sweep"] = sw
        return res

    # ---------------------------------------------------------------- misc
    def stats(self):
        return {"n_positions": self.n_positions, "n_selected": self.n_selected,
                "select_frac": round(self.n_selected / max(self.n_positions, 1), 4),
                "n_transitions": self.n_transitions,
                "hi": self.hi_used, "lo": self.lo_used, "select_q": self.select_q,
                "code_size": self.code_size, "k": self.k, "dim": self.dim,
                "lam": self.lam, "window": self.window}

    def save(self, path, extra=None):
        payload = {"version": 1, "V": self.V, "code_size": self.code_size, "k": self.k,
                   "dim": self.dim, "window": self.window, "hi": self.hi, "lo": self.lo,
                   "select_q": self.select_q,
                   "seed": self.seed, "lam": self.lam, "C": self.C, "T": self.T,
                   "codes": self.codes, "S": self.S,
                   "stats": self.stats()}
        if extra:
            payload["extra"] = extra
        torch.save(payload, Path(path))
        return str(path)

    @classmethod
    def load(cls, path):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        sem = cls(ck["V"], code_size=ck["code_size"], k=ck["k"], dim=ck["dim"],
                  window=ck["window"], hi=ck["hi"], lo=ck["lo"], seed=ck["seed"], lam=ck["lam"],
                  select_q=ck.get("select_q", 0.25))
        sem.C = ck["C"]; sem.T = ck["T"]; sem.codes = ck.get("codes"); sem.S = ck.get("S")
        st = ck.get("stats", {})
        sem.n_positions = int(st.get("n_positions", 0))
        sem.n_selected = int(st.get("n_selected", 0))
        sem.n_transitions = int(st.get("n_transitions", 0))
        return sem
