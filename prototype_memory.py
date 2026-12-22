"""prototype_memory.py — compressed prototype episodic memory.

Clusters SDR episodic keys into K prototypes (k-means in SDR space), each
prototype storing a sparse distribution over up to `top_values` target tokens
plus provenance (salient doc) and mean surprise. Much smaller than storing one
episode per token; supports the OwnBrain memory interface:
  __len__, topk_neighbors(q,k), query_probs(q,V,k,temp,exact_thresh,...), save/load
"""
from pathlib import Path

import torch

from live import _pack_bits, _unpack_bits, _sdr_binary


class PrototypeMemory:
    def __init__(self, dim, device, sdr_k=64, top_values=4):
        self.dim = int(dim)
        self.device = torch.device(device) if not isinstance(device, torch.device) else device
        self.key_mode = "sdr"
        self.sdr_k = int(sdr_k)
        self.sdr_dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.top_values = int(top_values)
        self.keys = torch.empty(0, self.dim, device=self.device, dtype=self.sdr_dtype)
        self.top_vals = torch.empty(0, self.top_values, device=self.device, dtype=torch.long)
        self.top_probs = torch.empty(0, self.top_values, device=self.device, dtype=torch.float32)
        self.doc_ids = torch.empty(0, device=self.device, dtype=torch.long)
        self.surprises = torch.empty(0, device=self.device, dtype=torch.float32)
        self.counts = torch.empty(0, device=self.device, dtype=torch.float32)
        self.meta = {}

    def __len__(self):
        return int(self.keys.shape[0])

    def _prep_query(self, q):
        return _sdr_binary(q.detach().float(), self.sdr_k, dtype=self.sdr_dtype)

    def _sims(self, q):
        qp = self._prep_query(q)
        s = qp @ self.keys.T
        return s.float() / float(self.sdr_k)

    @torch.no_grad()
    def topk_neighbors(self, q, k=8, max_elems=8_000_000):
        Q = q.shape[0]
        N = len(self)
        if N == 0:
            return (torch.zeros(Q, 0, dtype=torch.long, device=q.device),
                    torch.zeros(Q, 0, device=q.device))
        kk = min(int(k), N)
        idx = torch.zeros(Q, kk, dtype=torch.long, device=q.device)
        sims = torch.zeros(Q, kk, device=q.device)
        chunk = max(1, min(Q, max_elems // max(1, N)))
        for i in range(0, Q, chunk):
            s = self._sims(q[i:i + chunk])
            v, ix = s.topk(kk, dim=1)
            idx[i:i + chunk] = ix
            sims[i:i + chunk] = v
        return idx, sims

    @torch.no_grad()
    def query_probs(self, q, V, k=16, temp=0.08, exact_thresh=0.97,
                    exact_alpha=0.8, max_elems=8_000_000, return_maxsim=False):
        Q = q.shape[0]
        out = torch.zeros(Q, int(V), device=q.device)
        exact = torch.zeros(Q, dtype=torch.bool, device=q.device)
        maxsim_all = torch.zeros(Q, device=q.device)
        margin_all = torch.zeros(Q, device=q.device)
        if len(self) == 0:
            if return_maxsim:
                return out, exact, {"max_sim": maxsim_all, "sim_margin": margin_all}
            return out, exact
        kk = min(int(k), len(self))
        N = len(self)
        chunk = max(1, min(Q, max_elems // max(1, N)))
        for i in range(0, Q, chunk):
            sims = self._sims(q[i:i + chunk])              # (c, N)
            mx, _ = sims.max(dim=1)
            maxsim_all[i:i + chunk] = mx
            vals, idx = sims.topk(kk, dim=1)
            if kk >= 2:
                margin_all[i:i + chunk] = vals[:, 0] - vals[:, 1]
            w = torch.softmax(vals / float(temp), dim=1)    # (c, kk)
            for j in range(kk):
                proto = idx[:, j]
                wj = w[:, j:j + 1]
                out[i:i + chunk].scatter_add_(1, self.top_vals[proto],
                                              wj * self.top_probs[proto])
        if return_maxsim:
            return out, exact, {"max_sim": maxsim_all, "sim_margin": margin_all}
        return out, exact

    # ------------------------------------------------------------- persistence
    def save(self, path, meta=None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1, "kind": "prototype_memory",
            "dim": self.dim, "sdr_k": self.sdr_k, "top_values": self.top_values,
            "n_proto": len(self), "keys_shape": [len(self), self.dim],
            "keys": _pack_bits(self.keys.detach().cpu()),
            "top_vals": self.top_vals.detach().cpu().to(torch.int16),
            "top_probs": self.top_probs.detach().cpu().to(torch.float16),
            "doc_ids": self.doc_ids.detach().cpu().to(torch.int16),
            "surprises": self.surprises.detach().cpu().to(torch.float16),
            "counts": self.counts.detach().cpu().to(torch.int32),
            "meta": dict(meta if meta is not None else self.meta),
        }
        torch.save(payload, path)
        return str(path)

    @classmethod
    def load(cls, path, device="cpu"):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        dev = torch.device(device) if not isinstance(device, torch.device) else device
        m = cls(int(ck["dim"]), dev, sdr_k=int(ck["sdr_k"]),
                top_values=int(ck.get("top_values", 4)))
        m.keys = _unpack_bits(ck["keys"], m.dim, m.sdr_dtype).to(dev)
        m.top_vals = ck["top_vals"].long().to(dev)
        m.top_probs = ck["top_probs"].float().to(dev)
        m.doc_ids = ck["doc_ids"].long().to(dev)
        m.surprises = ck["surprises"].float().to(dev)
        m.counts = ck["counts"].float().to(dev)
        m.meta = dict(ck.get("meta") or {})
        return m


@torch.no_grad()
def build_prototypes(mem, n_proto=1024, top_values=4, iters=4, seed=0, V=None,
                     verbose=True):
    """K-means prototypes over mem.keys (SDR binary); returns PrototypeMemory."""
    dev = mem.keys.device
    N, dim = mem.keys.shape
    K = min(int(n_proto), N)
    V = int(V or (int(mem.vals.max().item()) + 1 if len(mem.vals) else 1))
    keys = mem.keys.detach().float()
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    init_idx = torch.randperm(N, generator=gen)[:K].to(dev)
    centroids = keys[init_idx].clone()                       # (K,d) binary
    assign = torch.zeros(N, dtype=torch.long, device=dev)
    for it in range(max(1, int(iters))):
        chunk = 4096
        for i in range(0, N, chunk):
            s = keys[i:i + chunk] @ centroids.T / float(mem.sdr_k)
            assign[i:i + chunk] = s.argmax(dim=1)
        counts = torch.bincount(assign, minlength=K).float()
        sums = torch.zeros(K, dim, device=dev)
        for i in range(0, N, chunk):
            sums.index_add_(0, assign[i:i + chunk], keys[i:i + chunk])
        mean = sums / counts.clamp_min(1.0).unsqueeze(1)
        top_idx = torch.topk(mean, k=min(mem.sdr_k, dim), dim=1).indices
        bin_c = torch.zeros_like(mean)
        bin_c.scatter_(1, top_idx, 1.0)
        centroids = torch.where((counts > 0).unsqueeze(1), bin_c, centroids)
    # final assignment & value distributions
    for i in range(0, N, chunk):
        s = keys[i:i + chunk] @ centroids.T / float(mem.sdr_k)
        assign[i:i + chunk] = s.argmax(dim=1)
    counts = torch.bincount(assign, minlength=K).float()
    # value counts [K, V] int32 (keep only top_values)
    flat = assign * V + mem.vals.long()
    vc_flat = torch.zeros(K * V, dtype=torch.int32, device=dev)
    vc_flat.index_add_(0, flat, torch.ones(N, dtype=torch.int32, device=dev))
    vc = vc_flat.view(K, V).float()
    tv, ti = torch.topk(vc, k=min(int(top_values), V), dim=1)
    tp = tv / tv.sum(dim=1, keepdim=True).clamp_min(1.0)
    # provenance: doc id of the highest-surprise member per prototype
    proto_doc = torch.full((K,), -1, dtype=torch.long, device=dev)
    best_s = torch.full((K,), -1.0, device=dev)
    # iterate over sorted by surprise ascending so higher overwrites
    order = torch.argsort(mem.surprises.to(dev) if mem.surprises.device != dev else mem.surprises)
    a_cpu = assign.cpu().tolist()
    d_cpu = mem.doc_ids.to(dev).cpu().tolist()
    for idx in order.cpu().tolist():
        c = a_cpu[idx]
        proto_doc[c] = d_cpu[idx]
    # mean surprise per proto
    surp = torch.zeros(K, device=dev)
    surp.index_add_(0, assign, mem.surprises.to(dev).float())
    surp = surp / counts.clamp_min(1.0)
    keep = counts > 0
    out = PrototypeMemory(dim, dev, sdr_k=mem.sdr_k, top_values=top_values)
    out.keys = centroids[keep].to(out.sdr_dtype)
    out.top_vals = ti[keep]
    out.top_probs = tp[keep]
    out.doc_ids = proto_doc[keep]
    out.surprises = surp[keep]
    out.counts = counts[keep]
    out.meta = {"n_proto": int(keep.sum()), "n_sources": int(N), "V": V,
                "top_values": int(top_values), "iters": int(iters),
                "compression_ratio": round(N / max(int(keep.sum()), 1), 2)}
    if verbose:
        print(f"[prototypes] {N} episodes -> {int(keep.sum())} prototypes "
              f"({N / max(int(keep.sum()), 1):.1f}x), V={V}, top{top_values}, "
              f"iters {iters}", flush=True)
    return out
