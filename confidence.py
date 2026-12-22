"""confidence.py — confidence / self-monitor + abstention for the BioBrain.

The brain should know when it does not know. Two levels are provided:

1. Distribution-level confidence (works on any probability vector, e.g. the
   Mind's candidate softmax):
       normalized entropy  H(p) / log(V)          (1.0 = uniform = clueless)
       relative margin     (p1 - p2) / p1         (0..1, decisiveness)
       distribution_confidence(p) = 1 - normalized_entropy  (peakedness score)

2. Calibrated self-monitor for the live two-speed learner (transformer base +
   episodic memory): a small logistic model mapping cheap prediction-time
   diagnostics to the probability that the top-1 prediction is correct:
       P(correct | feats) = sigmoid(w . z(feats) + b)
   with standardized features
       base_entropy  normalized entropy of the cortical softmax
       base_margin   cortical top-1 minus top-2 probability
       mix_entropy   normalized entropy of the blended (base + episodic) mix
       mix_margin    top-1 minus top-2 of the blended mix
       agree         argmax(episodic) == argmax(cortex)
       max_sim       top-1 cosine similarity to the episodic neighbours
       sim_margin    top-1 minus top-2 neighbour similarity
   It is fit on labelled positions with BCE (correct = argmax(mix) == target),
   saved to JSON (confidence_model.json) and evaluated with ECE / Brier / AUROC
   in confidence_eval.py. `abstain(feats, threshold)` flags positions where the
   prediction should be withheld ("I don't know") instead of asserted.

Everything here is CPU, torch-only and side-effect free (save/load explicit).
"""
import json
import math
from pathlib import Path

import torch

CONF_FEATURES = ("base_entropy", "base_margin", "mix_entropy", "mix_margin",
                 "agree", "max_sim", "sim_margin")
MODEL_PATH = Path("confidence_model.json")


def norm_entropy(p, eps=1e-9):
    """Normalised entropy in [0,1] (1 = uniform over the vocabulary)."""
    p = torch.as_tensor(p).float()
    V = p.shape[-1]
    return -(p * (p + eps).log()).sum(-1) / math.log(max(V, 2))


def top2_margin(p):
    """Top-1 minus top-2 probability (>= 0)."""
    p = torch.as_tensor(p).float()
    v = p.topk(2, dim=-1).values
    return v[..., 0] - v[..., 1]


def distribution_confidence(probs, eps=1e-9):
    """Heuristic confidence in [0,1] for any distribution(s): 1 - H/log(V).

    Works on (V,) or (Q,V). A uniform distribution scores 0, a one-hot scores 1.
    """
    p = torch.as_tensor(probs).float()
    squeeze = p.dim() == 1
    if squeeze:
        p = p.unsqueeze(0)
    c = (1.0 - norm_entropy(p, eps=eps)).clamp(0.0, 1.0)
    return c[0] if squeeze else c


def decision_margin(probs, eps=1e-9):
    """Relative top-1 vs top-2 margin (p1 - p2) / p1 in [0,1]."""
    p = torch.as_tensor(probs).float()
    squeeze = p.dim() == 1
    if squeeze:
        p = p.unsqueeze(0)
    m = top2_margin(p) / p.max(-1).values.clamp_min(eps)
    return m[0] if squeeze else m


class ConfidenceMonitor:
    """Calibrated P(top-1 correct | features) logistic self-monitor."""

    F = len(CONF_FEATURES)

    def __init__(self, w=None, b=0.0, mean=None, std=None, threshold=0.5,
                 names=CONF_FEATURES):
        self.names = list(names)
        self.w = torch.zeros(len(self.names)) if w is None else torch.as_tensor(w, dtype=torch.float).reshape(-1)
        self.b = float(b)
        self.mean = torch.zeros(len(self.names)) if mean is None else torch.as_tensor(mean, dtype=torch.float).reshape(-1)
        self.std = torch.ones(len(self.names)) if std is None else torch.as_tensor(std, dtype=torch.float).reshape(-1)
        self.threshold = float(threshold)

    # ------------------------------------------------------------ features
    @staticmethod
    @torch.no_grad()
    def features(p_base, p_mem=None, max_sim=None, sim_margin=None, alpha=0.2, eps=1e-9):
        """(Q, 7) diagnostics: entropies/margins of base and mixed prediction + memory support."""
        pb = torch.as_tensor(p_base).float()
        Q = pb.shape[0]
        if pb.dim() == 1:
            pb = pb.unsqueeze(0)
            Q = 1
        pb = pb / pb.sum(-1, keepdim=True).clamp_min(eps)
        if p_mem is None:
            pm = torch.zeros_like(pb)
            has_mem = False
        else:
            pm = torch.as_tensor(p_mem).float()
            if pm.dim() == 1:
                pm = pm.unsqueeze(0)
            pm = pm / pm.sum(-1, keepdim=True).clamp_min(eps)
            has_mem = True
        a = float(alpha)
        mix = (1.0 - a) * pb + a * pm if has_mem else pb
        base_ent = norm_entropy(pb, eps)
        base_mar = top2_margin(pb)
        mix_ent = norm_entropy(mix, eps)
        mix_mar = top2_margin(mix)
        if has_mem:
            agree = (pm.argmax(-1) == pb.argmax(-1)).float()
        else:
            agree = torch.zeros(Q)
        ms = torch.zeros(Q) if max_sim is None else torch.as_tensor(max_sim).float().reshape(-1)
        sm = torch.zeros(Q) if sim_margin is None else torch.as_tensor(sim_margin).float().reshape(-1)
        return torch.stack([base_ent, base_mar, mix_ent, mix_mar, agree, ms, sm], dim=-1)

    # -------------------------------------------------------------- predict
    def z(self, feats):
        f = torch.as_tensor(feats).float()
        if f.dim() == 1:
            f = f.unsqueeze(0)
        fn = (f - self.mean) / (self.std + 1e-6)
        return fn @ self.w + self.b

    def predict(self, feats):
        """Calibrated probability that the top-1 prediction is correct."""
        return torch.sigmoid(self.z(feats))

    def abstain(self, feats, threshold=None):
        thr = self.threshold if threshold is None else float(threshold)
        return self.predict(feats) < thr

    def verdict(self, feats, threshold=None, unsure_text="I don't know."):
        """Return 'answer' or unsure_text for a single position/feature row."""
        c = self.predict(feats).reshape(-1)
        out = []
        for v in c.tolist():
            thr = self.threshold if threshold is None else float(threshold)
            out.append(unsure_text if v < thr else "answer")
        return out[0] if len(out) == 1 else out

    # ------------------------------------------------------------------ fit
    @classmethod
    def fit(cls, feats, correct, l2=1e-2, steps=500, lr=0.2, threshold=0.5):
        """Fit P(correct | features) with BCE (Adam, L2 on weights)."""
        f = torch.as_tensor(feats).detach().float().cpu()
        y = torch.as_tensor(correct).detach().float().cpu().reshape(-1)
        mean = f.mean(0)
        std = f.std(0).clamp_min(1e-6)
        fn = (f - mean) / std
        w = torch.zeros(f.shape[1], requires_grad=True)
        b = torch.zeros((), requires_grad=True)
        opt = torch.optim.Adam([w, b], lr=lr)
        for _ in range(steps):
            logits = fn @ w + b
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y) \
                + l2 * (w * w).sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        return cls(w=w.detach(), b=float(b.detach()), mean=mean, std=std,
                   threshold=threshold)

    # ----------------------------------------------------------- persistence
    def state(self):
        return {"features": self.names, "w": [round(float(v), 6) for v in self.w],
                "b": round(self.b, 6),
                "mean": [round(float(v), 6) for v in self.mean],
                "std": [round(float(v), 6) for v in self.std],
                "threshold": self.threshold}

    def save(self, path=MODEL_PATH, extra=None):
        payload = self.state()
        if extra:
            payload["metrics"] = extra
        Path(path).write_text(json.dumps(payload, indent=1), encoding="utf-8")
        return str(path)

    @classmethod
    def load(cls, path=MODEL_PATH):
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(w=d["w"], b=d["b"], mean=d["mean"], std=d["std"],
                   threshold=d.get("threshold", 0.5),
                   names=d.get("features", CONF_FEATURES))


# ------------------------------------------------------------ shared metrics
def ece(conf, correct, bins=15):
    """Expected calibration error over equal-width confidence bins + table."""
    c = torch.as_tensor(conf).float().reshape(-1).clamp(0.0, 1.0)
    y = torch.as_tensor(correct).float().reshape(-1)
    n = len(c)
    rows = []
    tot = 0.0
    edges = torch.linspace(0.0, 1.0, bins + 1)
    for i in range(bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        m = (c >= lo) & (c < hi) if i < bins - 1 else (c >= lo) & (c <= hi)
        k = int(m.sum())
        if k == 0:
            continue
        cb = float(c[m].mean())
        ab = float(y[m].mean())
        tot += (k / n) * abs(ab - cb)
        rows.append({"lo": round(lo, 3), "hi": round(hi, 3), "n": k,
                     "conf_mean": round(cb, 4), "acc": round(ab, 4),
                     "gap": round(ab - cb, 4)})
    return float(tot), rows


def brier(conf, correct):
    c = torch.as_tensor(conf).float().reshape(-1)
    y = torch.as_tensor(correct).float().reshape(-1)
    return float(((c - y) ** 2).mean())


def auroc(scores, correct):
    """Rank-based AUROC (Mann-Whitney U) for correctness detection."""
    s = torch.as_tensor(scores).float().reshape(-1)
    y = torch.as_tensor(correct).float().reshape(-1).bool()
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = torch.argsort(s, stable=True)
    ranks = torch.empty(len(s), dtype=torch.float)
    ranks[order] = torch.arange(1, len(s) + 1, dtype=torch.float)
    # average ties
    uniq = torch.unique(s)
    if len(uniq) < len(s):
        for u in uniq.tolist():
            m = s == u
            if int(m.sum()) > 1:
                ranks[m] = ranks[m].mean()
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def abstention_curve(conf, correct, thresholds=(0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5)):
    """Coverage / accuracy of the answered subset at each confidence threshold."""
    c = torch.as_tensor(conf).float().reshape(-1)
    y = torch.as_tensor(correct).float().reshape(-1)
    n = len(c)
    out = []
    for t in thresholds:
        m = c >= t
        k = int(m.sum())
        out.append({"thr": float(t), "coverage": round(k / max(n, 1), 4),
                    "n": k, "acc_answered": round(float(y[m].mean()), 4) if k else None})
    return out
