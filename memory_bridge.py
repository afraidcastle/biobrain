"""memory_bridge.py — bring episodic/semantic memory into the cognitive workspace.

The Mind (mind.py) thinks over the fables semantic codes (`word_codes.json`,
178 words). This bridge connects it to what the live learner actually read
(`live_vocab.json` 500 words, `episodic_memory.pt` episodes, `semantic_store.pt`
from sleep consolidation), so that when a concept is recognised the memory can
propose what usually followed it — as "recall" items entering the global
workspace.

Two sources of next-word proposals, both indexed by the 500-word live vocab:
  - semantic_store.SemanticStore.probs(ctx, smooth=True) — transitions distilled
    from selected episodes + semantic-code smoothing (the slow store)
  - episodic_memory.pt (live.EpisodicMemory) — bigram transition counts over the
    raw episode stream (the fast store)

    bridge = MemoryBridge.load_default()
    bridge.recall("cat", k=5) -> [("little", 0.12), ...]
"""
from pathlib import Path

import torch

from semantic_store import SemanticStore

VOCAB_PATH = Path("live_vocab.json")
SEM_PATH = Path("semantic_store_mb.pt")     # multi-book store (preferred if present)
SEM_PATH_LEGACY = Path("semantic_store.pt")  # single-book store (kept intact)
EP_PATH = Path("episodic_memory.pt")


def _default_sem_path():
    """Prefer the multi-book semantic store; fall back to the single-book one."""
    if SEM_PATH.exists():
        return SEM_PATH
    return SEM_PATH_LEGACY


class MemoryBridge:
    def __init__(self, vocab, sem=None, ep_T=None, lam=0.25):
        self.vocab = list(vocab)
        self.w2i = {w: i for i, w in enumerate(self.vocab)}
        self.V = len(self.vocab)
        self.sem = sem
        self.ep_T = ep_T
        self.lam = float(lam)

    @classmethod
    def load_default(cls, vocab_path=VOCAB_PATH, sem_path=None, ep_path=EP_PATH,
                     lam=0.25):
        sem_path = _default_sem_path() if sem_path is None else sem_path
        vocab = None
        if Path(vocab_path).exists():
            import json
            d = json.loads(Path(vocab_path).read_text(encoding="utf-8"))
            vocab = d["vocab"] if isinstance(d, dict) else d
        if not vocab:
            return None
        sem = None
        if Path(sem_path).exists():
            try:
                sem = SemanticStore.load(sem_path)
            except Exception:
                sem = None
        extra = {}
        if sem is not None:
            try:
                ck = torch.load(sem_path, map_location="cpu", weights_only=False)
                extra = dict(ck.get("extra") or {})
            except Exception:
                extra = {}
        ep_T = None
        if Path(ep_path).exists():
            try:
                from live import EpisodicMemory
                mem = EpisodicMemory.load(ep_path, "cpu")
                vals = mem.vals.long().cpu()
                if len(vals) > 1:
                    V = len(vocab)
                    T = torch.zeros(V, V)
                    a, b = vals[:-1], vals[1:]
                    m = (a < V) & (b < V)
                    T.index_put_((a[m], b[m]), torch.ones(int(m.sum())), accumulate=True)
                    rs = T.sum(1, keepdim=True).clamp_min(1e-6)
                    ep_T = T / rs
            except Exception:
                ep_T = None
        bridge = cls(vocab, sem=sem, ep_T=ep_T, lam=lam)
        bridge.sem_path = str(sem_path) if sem is not None else None
        bridge.sem_meta = extra
        return bridge

    def has(self, word):
        return word in self.w2i

    @torch.no_grad()
    def recall(self, word, k=5, min_p=0.005):
        """Next-word proposals from memory for a recognised concept."""
        i = self.w2i.get(word)
        if i is None:
            return []
        p = torch.zeros(self.V)
        if self.sem is not None:
            try:
                p = p + self.sem.probs(torch.tensor([i]), smooth=True, lam=self.lam)[0].cpu()
            except Exception:
                pass
        if self.ep_T is not None:
            p = p + self.ep_T[i]
        p[i] = 0.0
        vals, idx = torch.topk(p, min(k, self.V))
        return [(self.vocab[int(j)], float(v)) for v, j in zip(vals, idx) if float(v) >= min_p]

    def info(self):
        return {"vocab": self.V, "semantic_store": self.sem is not None,
                "sem_path": getattr(self, "sem_path", None),
                "sem_books": getattr(self, "sem_meta", {}).get("books"),
                "episodic_transitions": self.ep_T is not None}
