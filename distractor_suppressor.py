"""distractor_suppressor.py — selective attention gate for memory-note tokens.

Query-conditioned per-token keep gate:
  tokens outside note_mask -> gate = 1 (untouched)
  tokens inside memory notes -> gate = 1 - sigmoid(score), where score uses
  token-overlap with the query (max/mean cosine similarity to non-note tokens,
  locally smoothed) + learned q/k salience.  The gate scales attention keys
  and values in every BlockV2 layer.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class DistractorSuppressor(nn.Module):
    N_FEATS = 5

    def __init__(self, d_model: int, hidden: int = 32, init_bias: float = -2.0,
                 kernel: int = 7):
        super().__init__()
        self.d_model = int(d_model)
        self.kernel = int(kernel)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        for m in (self.q_proj, self.k_proj):
            nn.init.normal_(m.weight, std=0.02)
        # scalar features -> suppression logit; heuristic init: low local overlap
        # => higher suppression logit (more suppression), then trainable.
        self.head = nn.Linear(self.N_FEATS, 1, bias=True)
        self.focus_gain = 1.0
        with torch.no_grad():
            self.head.weight.zero_()
            # features: [sim_max, sim_mean, sim_max_local, sim_mean_local, sal]
            self.head.weight[0, 2] = -8.0
            self.head.weight[0, 3] = -4.0
            self.head.bias.fill_(4.0)

    def forward(self, x, note_mask, focus_gain=None):
        """x: (B,T,C) embeddings; note_mask: (B,T) bool (True=memory note token).
        Returns keep gate (B,T) in [0,1].
        focus_gain > 1 stronger suppression (low dopamine); < 1 relaxes (novelty)."""
        B, T, C = x.shape
        nm = note_mask.to(dtype=torch.bool, device=x.device)
        nmf = nm.float()
        query = (~nm).float()                          # non-note tokens = query
        qden = query.sum(dim=1, keepdim=True).clamp_min(1.0)

        xn = F.normalize(x.float(), dim=-1)
        sim = torch.bmm(xn, xn.transpose(1, 2))        # (B,T,T)
        sim_q = sim * query.unsqueeze(1)               # only query tokens
        sim_max = sim_q.masked_fill(query.unsqueeze(1) <= 0, -1.0).max(dim=-1).values
        sim_mean = (sim_q * query.unsqueeze(1)).sum(dim=-1) / qden
        # local smoothing so the masked answer token inherits its neighborhood overlap
        k = max(1, self.kernel)
        pad = k // 2
        sim_max_local = F.avg_pool1d(sim_max.unsqueeze(1), k, stride=1,
                                     padding=pad).squeeze(1)[:, :T]
        sim_mean_local = F.avg_pool1d(sim_mean.unsqueeze(1), k, stride=1,
                                      padding=pad).squeeze(1)[:, :T]

        q_ctx = (x.float() * query.unsqueeze(-1)).sum(dim=1) / qden  # (B,C)
        q = self.q_proj(q_ctx).unsqueeze(1)
        kk = self.k_proj(x.float())
        sal = (kk * q).sum(dim=-1) / math.sqrt(max(C, 1))

        feats = torch.stack([sim_max, sim_mean, sim_max_local,
                             sim_mean_local, sal], dim=-1)
        score = self.head(feats.to(self.head.weight.dtype)).squeeze(-1)
        suppress = torch.sigmoid(score)
        gate = 1.0 - suppress * nmf
        fg = float(self.focus_gain if focus_gain is None else focus_gain)
        if fg != 1.0:
            gate = gate.clamp_min(1e-6) ** fg
        return gate.clamp(0.0, 1.0)

    def gate_stats(self, x, note_mask):
        gate = self.forward(x, note_mask)
        nm = note_mask.bool()
        g_note = gate[nm]
        return {
            "mean_gate_note": float(g_note.mean()) if g_note.numel() else None,
            "min_gate_note": float(g_note.min()) if g_note.numel() else None,
            "frac_suppressed": float((g_note < 0.5).float().mean()) if g_note.numel() else None,
        }
