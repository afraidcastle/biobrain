"""bridge_readout.py — learned bridge between biological memory and metal cortex.

Computes a compact feature vector from both halves at a prompt boundary
(gate-v2 score, SDR gist similarity/entropy/agreement, exact/span hits, base
entropy/margin), then a small MLP predicts whether injecting gist memory will
improve the next-token likelihood.  At inference the bridge replaces the binary
prompt gate with a calibrated use-probability and a proportional alpha.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

FEATURE_NAMES = [
    "gate_score", "gate_fire", "gate_margin", "prompt_len_log",
    "base_entropy", "base_margin", "base_top1_prob",
    "mem_max_sim", "mem_sim_margin", "mem_entropy", "mem_top1_prob", "agree_top1",
    "exact_hit", "exact_sim", "span_hit", "span_ambiguous", "span_match_frac",
    "router_task_prob",
]


def _entropy(p):
    p = p.clamp_min(1e-12)
    return float(-(p * p.log()).sum())


@torch.inference_mode()
def extract_bridge_features(cortex, brain, ids, h=None, logits=None,
                            router_task_prob=0.0, span_min_suffix=None,
                            return_payload=False):
    """Return feature vector (and optionally base/mem distributions) for a prompt."""
    ids = [int(x) for x in ids]
    n = len(ids)
    V = int(cortex.V)
    if n == 0:
        f = np.zeros(len(FEATURE_NAMES), dtype=np.float32)
        return (f, {}) if return_payload else f
    if h is None or logits is None:
        cur = ids[-int(cortex.max_ctx):]
        h, logits = cortex.hidden_logits(cur)
    h = h.float()
    logits = logits.float()
    base_logits = logits[-1]
    base_p = torch.softmax(base_logits, dim=-1)
    top2 = torch.topk(base_p, 2)
    base_ent = _entropy(base_p)
    base_margin = float(top2.values[0] - top2.values[1]) if top2.values.numel() > 1 else float(top2.values[0])
    base_top1_prob = float(top2.values[0])
    base_top1 = int(top2.indices[0])

    score = float(brain.memory_gate_score(h, feature=brain.gate_feature))
    thr = None
    try:
        thr = brain._threshold_for_len(n)
    except Exception:
        thr = brain.gate_threshold
    gate_fire = 1.0 if (thr is None and score is not None) else 0.0
    if thr is not None:
        gate_fire = 1.0 if score >= float(thr) else 0.0
    gate_margin = float(score - float(thr)) if thr is not None else float(score)

    mem_max_sim = mem_sim_margin = mem_ent = mem_top1_prob = agree = 0.0
    mp0 = torch.zeros(V, device=base_p.device)
    if len(brain.memory) > 0:
        try:
            mp, ex, stats = brain.memory.query_probs(
                h[-1:], V, k=brain.k, temp=brain.temp, exact_thresh=None,
                return_maxsim=True)
            mp0 = mp[0].float()
            mem_max_sim = float(stats["max_sim"][0])
            mem_sim_margin = float(stats["sim_margin"][0])
            mem_ent = _entropy(mp0)
            mem_top1_prob = float(mp0.max())
            agree = 1.0 if int(mp0.argmax()) == base_top1 else 0.0
        except Exception:
            pass

    exact_hit = 0.0
    exact_sim = 0.0
    em = getattr(brain, "exact_memory", None)
    if em is not None and len(em) > 0:
        try:
            _, ex_bool, est = em.query_probs(
                h[-1:], V, k=brain.k, temp=brain.temp,
                exact_thresh=brain.exact_sim_thresh, return_maxsim=True)
            exact_hit = 1.0 if bool(ex_bool[0]) else 0.0
            exact_sim = float(est["max_sim"][0])
        except Exception:
            pass

    span_hit = span_amb = span_frac = 0.0
    sp = getattr(brain, "span_memory", None)
    if sp is not None:
        try:
            ms = brain.span_min_suffix if span_min_suffix is None else int(span_min_suffix)
            r = sp.recall(ids, max_tokens=1, min_suffix=ms)
            span_hit = 1.0 if r.get("reason") == "span" else 0.0
            span_amb = 1.0 if r.get("reason") == "ambiguous" else 0.0
            span_frac = float(r.get("matched_suffix", 0)) / max(n, 1)
        except Exception:
            pass

    f = np.array([
        score, gate_fire, gate_margin, float(np.log1p(n)),
        base_ent, base_margin, base_top1_prob,
        mem_max_sim, mem_sim_margin, mem_ent, mem_top1_prob, agree,
        exact_hit, exact_sim, span_hit, span_amb, span_frac,
        float(router_task_prob),
    ], dtype=np.float32)
    if return_payload:
        return f, {"base_p": base_p.cpu(), "mem_p": mp0.cpu(), "base_logits": base_logits.cpu(),
                   "gate_ok": bool(gate_fire), "gate_score": score, "base_top1": base_top1,
                   "mem_top1": int(mp0.argmax()) if len(brain.memory) else None}
    return f


def mix_probs(base_p, mem_p, alpha):
    return (1.0 - float(alpha)) * base_p + float(alpha) * mem_p


def nll_of(p, gold):
    return float(-torch.log(p[int(gold)].clamp_min(1e-12)))


class BridgeGate:
    """MLP deciding whether/how strongly to inject gist memory."""

    def __init__(self, input_dim=len(FEATURE_NAMES), hidden=24, threshold=0.5,
                 alpha_max=0.8, meta=None):
        self.input_dim = int(input_dim)
        self.hidden = int(hidden)
        self.threshold = float(threshold)
        self.alpha_max = float(alpha_max)
        self.meta = dict(meta or {})
        self.net = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden), nn.SiLU(),
            nn.Linear(self.hidden, 1))
        self.x_mean = torch.zeros(self.input_dim)
        self.x_std = torch.ones(self.input_dim)

    def _t(self, X):
        t = torch.tensor(np.asarray(X, dtype=np.float32))
        return t.unsqueeze(0) if t.dim() == 1 else t

    def fit(self, X, y, steps=400, lr=5e-3, weight_decay=1e-4, seed=0):
        torch.manual_seed(int(seed))
        Xt = self._t(X)
        self.x_mean = Xt.mean(0)
        self.x_std = Xt.std(0).clamp_min(1e-6)
        Xz = (Xt - self.x_mean) / self.x_std
        Y = torch.tensor(np.asarray(y, dtype=np.float32).reshape(-1))
        opt = torch.optim.Adam(self.net.parameters(), lr=lr, weight_decay=weight_decay)
        self.net.train()
        for _ in range(int(steps)):
            opt.zero_grad()
            loss = nn.functional.binary_cross_entropy_with_logits(self.net(Xz).squeeze(-1), Y)
            loss.backward()
            opt.step()
        self.net.eval()
        return self

    def predict_proba(self, X):
        self.net.eval()
        with torch.inference_mode():
            Xt = self._t(X)
            Xz = (Xt - self.x_mean) / self.x_std
            p = torch.sigmoid(self.net(Xz).squeeze(-1))
        p = p.cpu().numpy()
        return p

    def decide(self, X):
        p = float(self.predict_proba(X)[0])
        use = p >= self.threshold
        alpha = (self.alpha_max * p) if use else 0.0
        return {"use": bool(use), "prob": p, "alpha": float(alpha)}

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "kind": "bridge_gate_v1", "input_dim": self.input_dim,
            "hidden": self.hidden, "threshold": self.threshold,
            "alpha_max": self.alpha_max, "feature_names": FEATURE_NAMES,
            "meta": self.meta, "state_dict": self.net.state_dict(),
            "x_mean": self.x_mean, "x_std": self.x_std,
        }, path)
        return str(path)

    @classmethod
    def load(cls, path):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if ck.get("kind") != "bridge_gate_v1":
            raise ValueError(f"not a bridge gate: {path}")
        g = cls(input_dim=ck["input_dim"], hidden=ck["hidden"],
                threshold=ck.get("threshold", 0.5), alpha_max=ck.get("alpha_max", 0.8),
                meta=ck.get("meta"))
        g.net.load_state_dict(ck["state_dict"])
        g.x_mean = ck["x_mean"]
        g.x_std = ck["x_std"]
        g.net.eval()
        return g
