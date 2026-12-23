"""memory_tokens.py — true memory-token bank prepended to the cortex context.

Writes K memory vectors from an early chunk's token embeddings and prepends
them as input embeddings before the query chunk, so the transformer's own
self-attention (not a low-rank logits readout) reads the stored memory.

No vocabulary readout head is trained; the frozen cortex's tied output head
produces candidate logits.  Only the writer/memory-token parameters train.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class MemoryTokenBank(nn.Module):
    def __init__(self, d_model, n_tokens=8, rank=64, max_pos=64):
        super().__init__()
        self.d_model = int(d_model)
        self.n_tokens = int(n_tokens)
        self.rank = int(rank)
        self.max_pos = int(max_pos)
        self.pool_query = nn.Linear(self.d_model, 1, bias=False)
        self.pool_pos = nn.Parameter(torch.zeros(int(max_pos)))
        self.down = nn.Linear(self.d_model, self.rank)
        self.up = nn.Linear(self.rank, self.n_tokens * self.d_model, bias=False)
        self.token_gain = nn.Parameter(torch.full((self.n_tokens, self.d_model), 0.1))
        self.token_bias = nn.Parameter(torch.zeros(self.n_tokens, self.d_model))
        nn.init.normal_(self.up.weight, std=0.02)

    def pool(self, token_emb, mask=None):
        """Learned attention pool over token embeddings: [B,T,d] -> [B,d]."""
        if token_emb.dim() == 2:
            token_emb = token_emb.unsqueeze(0)
        B, T, _ = token_emb.shape
        scores = self.pool_query(token_emb).squeeze(-1)
        if T <= self.pool_pos.numel():
            scores = scores + self.pool_pos[:T].unsqueeze(0)
        if mask is not None:
            scores = scores.masked_fill(~mask.bool(), -1e9)
        w = torch.softmax(scores, dim=1)
        return (w.unsqueeze(-1) * token_emb).sum(dim=1)

    def write(self, token_emb, mask=None):
        """Return K memory-token embeddings [B,K,d] from early-chunk tokens."""
        if token_emb.dim() == 2:
            token_emb = token_emb.unsqueeze(0)
        summary = self.pool(token_emb, mask=mask)
        B = summary.shape[0]
        proj = self.up(torch.tanh(self.down(summary))).view(B, self.n_tokens, self.d_model)
        base = (summary.unsqueeze(1) * self.token_gain.unsqueeze(0)
                + self.token_bias.unsqueeze(0))
        return base + proj

    def num_params(self):
        return sum(p.numel() for p in self.parameters())


def forward_query_with_memory(model, query_ids, mem_tokens):
    """Run frozen cortex on [memory tokens, query ids]; return logits [B,K+T,V].

    Supports CortexLMv2 (RoPE or learned pos) and old CortexLM (learned pos).
    query_ids: [B,T] long; mem_tokens: [B,K,d].
    """
    if mem_tokens is None:
        # No-prefix forward (baseline-equivalent; used only by tests/helpers).
        if hasattr(model, "hidden_logits"):
            _, logits = model.hidden_logits(query_ids[0])
            return logits.unsqueeze(0)
    B, T = query_ids.shape
    K = int(mem_tokens.shape[1])
    dev = next(model.parameters()).device
    q = query_ids.to(dev).long()
    m = mem_tokens.to(dev)
    if T + K > int(model.ctx):
        # keep memory tokens, truncate oldest query tokens on the left
        keep = max(1, int(model.ctx) - K)
        q = q[:, -keep:]
        T = q.shape[1]
    x = torch.cat([m, model.tok_emb(q)], dim=1)
    if hasattr(model, "use_rope"):
        if model.use_rope:
            cos, sin = model.rope_cos[:K + T], model.rope_sin[:K + T]
        else:
            pos = torch.arange(K + T, device=dev)
            x = x + model.pos_emb(pos)[None, :, :]
            cos = sin = None
        for blk in model.blocks:
            x = blk(x, cos, sin)
    else:
        pos = torch.arange(K + T, device=dev)
        x = x + model.pos_emb(pos)[None, :, :]
        for blk in model.blocks:
            x = blk(x)
    h = model.ln_f(x)
    return model.head(h)


def query_decision_logits(model, query_ids, lengths, mem_tokens):
    """Return next-token logits at each sequence's last real query token [B,V]."""
    logits = forward_query_with_memory(model, query_ids, mem_tokens)
    K = int(mem_tokens.shape[1])
    B = query_ids.shape[0]
    idx = torch.tensor([K + int(L) - 1 for L in lengths], dtype=torch.long,
                       device=logits.device)
    return logits[torch.arange(B, device=logits.device), idx]


def save_memory_token_bank(path, bank, meta=None):
    from pathlib import Path
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "kind": "memory_token_bank_v1",
        "d_model": int(bank.d_model), "n_tokens": int(bank.n_tokens),
        "rank": int(bank.rank), "max_pos": int(getattr(bank, "max_pos", 64)),
        "state_dict": {k: v.detach().cpu().clone() for k, v in bank.state_dict().items()},
        "params": int(bank.num_params()),
        "meta": dict(meta or {}),
    }, str(path))
    return str(path)


def load_memory_token_bank(path, device="cpu"):
    payload = torch.load(str(path), map_location=device, weights_only=False)
    if payload.get("kind") != "memory_token_bank_v1":
        raise ValueError(f"unexpected memory token bank kind: {payload.get('kind')}")
    bank = MemoryTokenBank(int(payload["d_model"]), int(payload["n_tokens"]),
                           int(payload["rank"]), max_pos=int(payload.get("max_pos", 64)))
    bank.load_state_dict(payload["state_dict"])
    bank.to(device)
    bank.eval()
    return bank, dict(payload.get("meta") or {})
