"""subject_head.py — learned subject-relevance head.

Scores how strongly a contextual token/hidden state belongs to a subject vector.
Features: normalized h, normalized s, elementwise product, difference, cosine.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SubjectRelevanceHead(nn.Module):
    def __init__(self, d_model: int = 512, hidden: int = 128):
        super().__init__()
        self.d_model = int(d_model)
        self.hidden = int(hidden)
        self.net = nn.Sequential(
            nn.Linear(4 * d_model + 1, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def features(self, h, s):
        """h: (...,D) token states; s: (...,D) or (D,) subject vector."""
        h = h.float()
        s = s.float().to(h.device)
        if s.dim() == 1:
            s = s.unsqueeze(0).expand_as(h)
        hn = F.normalize(h, dim=-1)
        sn = F.normalize(s, dim=-1)
        prod = hn * sn
        diff = hn - sn
        cos = (hn * sn).sum(dim=-1, keepdim=True)
        return torch.cat([hn, sn, prod, diff, cos], dim=-1)

    def forward(self, h, s):
        return self.net(self.features(h, s)).squeeze(-1)

    def probability(self, h, s):
        return torch.sigmoid(self.forward(h, s))


class LocalSubjectRelevanceHead(nn.Module):
    """Small learned head on cosine + local-window cosine pooling (generalizes better)."""

    def __init__(self, kernel: int = 16):
        super().__init__()
        self.kernel = int(kernel)
        self.fc = nn.Linear(3, 1, bias=True)

    @staticmethod
    def _local(x, k):
        # x (T,) -> moving average over k with edge padding
        T = x.shape[0]
        if T <= 1:
            return x
        pad = k // 2
        return F.avg_pool1d(x.reshape(1, 1, T), k, stride=1, padding=pad).reshape(-1)[:T]

    def features(self, h, s):
        h = h.float()
        s = s.float().to(h.device)
        if s.dim() == 1:
            s = s.unsqueeze(0).expand_as(h)
        hn = F.normalize(h, dim=-1)
        sn = F.normalize(s, dim=-1)
        cos = (hn * sn).sum(dim=-1)
        if cos.dim() == 0:
            cos = cos.reshape(1)
        l8 = self._local(cos, 8)
        l16 = self._local(cos, self.kernel)
        return torch.stack([cos, l8, l16], dim=-1)

    def forward(self, h, s):
        f = self.features(h, s)
        return self.fc(f).squeeze(-1)

    def probability(self, h, s):
        return torch.sigmoid(self.forward(h, s))
