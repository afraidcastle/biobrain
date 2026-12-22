"""divided_attention.py — shared subject-relevance head over multiple subjects."""
from __future__ import annotations

import torch
import torch.nn.functional as F


class DividedAttention:
    def __init__(self, head, subject_vecs, threshold=0.5, pivot_rate=0.02):
        self.head = head
        self.subject_vecs = [v.float().detach().clone() for v in subject_vecs]
        self.threshold = float(threshold)
        self.pivot_rate = float(pivot_rate)
        self.pivots = [0] * len(self.subject_vecs)

    @torch.inference_mode()
    def score(self, h):
        """h: (D,) or (T,D) -> scores (K,) or (T,K)."""
        if h.dim() == 1:
            scores = [float(self.head.probability(h.unsqueeze(0), s.to(h.device).unsqueeze(0))[0])
                      for s in self.subject_vecs]
            return torch.tensor(scores)
        cols = []
        for s in self.subject_vecs:
            s_exp = s.to(h.device).unsqueeze(0).expand_as(h)
            cols.append(self.head.probability(h, s_exp))
        return torch.stack(cols, dim=-1)

    @torch.inference_mode()
    def assign(self, h):
        sc = self.score(h)
        if sc.numel() == 0:
            return -1, sc
        idx = int(sc.argmax()); val = float(sc[idx])
        return (idx if val >= self.threshold else -1), sc

    def pivot(self, idx, h):
        if idx < 0 or idx >= len(self.subject_vecs) or self.pivot_rate <= 0:
            return
        hn = F.normalize(h.float().reshape(1, -1), dim=-1)[0]
        s = F.normalize(self.subject_vecs[idx].reshape(1, -1), dim=-1)[0]
        r = self.pivot_rate
        self.subject_vecs[idx] = F.normalize(((1 - r) * s + r * hn).reshape(1, -1), dim=-1)[0]
        self.pivots[idx] += 1
