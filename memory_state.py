"""memory_state.py — small learned gated memory-token bank over a frozen cortex.

Carries a compact recurrent state across chunks of a long stream.  The base
cortex (8k, 13.87M) stays frozen; only the state module is trained
(~628k params total including low-rank vocab readout):

  summary     = learned attention pool over frozen token embeddings
                (per-token query score + learned position bias)
  candidate   = summary broadcast through per-slot gain/bias
  write_gate  = sigmoid(linear(summary))
  state       = write_gate * state + (1 - write_gate) * candidate
  logits     += low_rank_readout(mean(state))   # 384 -> 32 -> vocab

The module also keeps legacy optional hidden-summary projector / input-bias
parameters (unused in the trained 8k run, kept for API/checkpoint compatibility).
``MemoryStateCortex.forward_chunks`` runs chunks sequentially and writes state
according to ``write_mask``.  Zero state + zero LoRA/readout bias is exactly the
baseline cortex.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn


class GatedMemoryTokenBank(nn.Module):
    def __init__(self, d_model, n_slots=8, rank=96, vocab_size=None, head_rank=32,
                 use_input_bias=True):
        super().__init__()
        self.d_model = int(d_model)
        self.n_slots = int(n_slots)
        self.rank = int(rank)
        self.vocab_size = int(vocab_size) if vocab_size is not None else None
        self.head_rank = int(head_rank)
        self.use_input_bias = bool(use_input_bias)
        self.down = nn.Linear(self.d_model, self.rank)
        self.up = nn.Linear(self.rank, self.n_slots * self.d_model)
        self.gate = nn.Linear(self.rank, self.n_slots)
        self.pool_query = nn.Linear(self.d_model, 1, bias=False)
        self.pool_pos = nn.Parameter(torch.zeros(64))
        self.slot_gain = nn.Parameter(torch.ones(self.n_slots, self.d_model))
        self.slot_bias = nn.Parameter(torch.zeros(self.n_slots, self.d_model))
        self.write_gate = nn.Linear(self.d_model, self.n_slots)
        if self.use_input_bias:
            self.inject_down = nn.Linear(self.d_model, self.rank)
            self.inject_up = nn.Linear(self.rank, self.d_model)
        else:
            self.inject_down = None
            self.inject_up = None
        if self.vocab_size is not None:
            self.readout_down = nn.Linear(self.d_model, self.head_rank)
            self.readout_up = nn.Linear(self.head_rank, self.vocab_size)
        else:
            self.readout_down = None
            self.readout_up = None
        # Gate bias slightly negative at init so a fresh write passes through.
        nn.init.constant_(self.gate.bias, -1.0)
        nn.init.constant_(self.write_gate.bias, -1.0)
        if self.inject_up is not None:
            nn.init.zeros_(self.inject_up.bias)
            nn.init.normal_(self.inject_up.weight, std=0.01)
        if self.readout_up is not None:
            nn.init.zeros_(self.readout_up.bias)
            nn.init.normal_(self.readout_up.weight, std=0.01)

    def init_state(self, batch=1, device=None):
        dev = device or next(self.parameters()).device
        return torch.zeros(batch, self.n_slots, self.d_model, device=dev)

    def update(self, state, hidden):
        """hidden: (T, d) or (B, T, d) -> updated state (hidden summary)."""
        if hidden.dim() == 2:
            summary = hidden.mean(dim=0, keepdim=False).unsqueeze(0)
        elif hidden.dim() == 3:
            summary = hidden.mean(dim=1)
        else:
            raise ValueError("hidden must be (T,d) or (B,T,d)")
        if state.dim() == 2:
            state = state.unsqueeze(0).expand(summary.shape[0], -1, -1)
        r = torch.tanh(self.down(summary))
        cand = self.up(r).view(summary.shape[0], self.n_slots, self.d_model)
        g = torch.sigmoid(self.gate(r)).unsqueeze(-1)
        return g * state + (1.0 - g) * cand

    def pool_tokens(self, token_emb, mask=None):
        """Learned attention pooling over token embeddings: (B,T,d) -> (B,d)."""
        if token_emb.dim() == 2:
            token_emb = token_emb.unsqueeze(0)
        T = token_emb.shape[1]
        scores = self.pool_query(token_emb).squeeze(-1)
        if T <= self.pool_pos.numel():
            scores = scores + self.pool_pos[:T].unsqueeze(0)
        if mask is not None:
            scores = scores.masked_fill(~mask.bool(), -1e9)
        w = torch.softmax(scores, dim=1)
        return (w.unsqueeze(-1) * token_emb).sum(dim=1)

    def update_tokens(self, state, token_emb, mask=None):
        """Write token embeddings (B,T,d) or (T,d) into gated state.

        Direct content path: pooled embedding -> per-slot gain/bias, mixed by
        learned write gates.  This avoids an optimization bottleneck in the
        down/tanh/up path while keeping the bank gated and tiny.
        """
        if token_emb.dim() == 2:
            token_emb = token_emb.unsqueeze(0)
        if state.dim() == 2:
            state = state.unsqueeze(0)
        summary = self.pool_tokens(token_emb, mask=mask)
        cand = summary.unsqueeze(1) * self.slot_gain.unsqueeze(0) + self.slot_bias.unsqueeze(0)
        g = torch.sigmoid(self.write_gate(summary)).unsqueeze(-1)
        return g * state + (1.0 - g) * cand

    def input_bias(self, state):
        """state: (B,M,d) -> (B,d) bias added to input embeddings, or None."""
        if self.inject_down is None or self.inject_up is None:
            return None
        if state.dim() == 2:
            state = state.unsqueeze(0)
        m = state.mean(dim=1)
        return self.inject_up(torch.tanh(self.inject_down(m)))

    def logits_bias(self, state):
        """Low-rank readout from state mean to vocabulary logits, or None."""
        if self.readout_down is None:
            return None
        if state.dim() == 2:
            state = state.unsqueeze(0)
        m = state.mean(dim=1)
        return self.readout_up(torch.tanh(self.readout_down(m)))

    def num_params(self):
        return sum(p.numel() for p in self.parameters())


class MemoryStateCortex(nn.Module):
    """Frozen cortex + trainable gated memory state; supports old CortexLM and v2."""

    def __init__(self, model, n_slots=8, rank=96, vocab_size=None, head_rank=32,
                 use_input_bias=True):
        super().__init__()
        self.model = model
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.model.eval()
        self.d = int(getattr(model, "tok_emb", None).embedding_dim) if hasattr(model, "tok_emb") else int(model.cfg["d_model"])
        if vocab_size is None:
            try:
                vocab_size = int(model.tok_emb.num_embeddings)
            except Exception:
                vocab_size = None
        self.memory = GatedMemoryTokenBank(self.d, n_slots=n_slots, rank=rank,
                                           vocab_size=vocab_size,
                                           head_rank=head_rank,
                                           use_input_bias=use_input_bias)

    def trainable_parameters(self):
        return list(self.memory.parameters())

    @torch.no_grad()
    def frozen_hidden_logits(self, ids):
        return self.model.hidden_logits(ids)

    def _run_chunk(self, ids, bias):
        """Run either old CortexLM (learned pos) or v2 (RoPE) with input bias."""
        model = self.model
        if not torch.is_tensor(ids):
            ids = torch.tensor(ids, dtype=torch.long)
        dev = next(model.parameters()).device
        x_ids = ids.to(dev).long()
        if x_ids.dim() == 1:
            x_ids = x_ids.unsqueeze(0)
        B, T = x_ids.shape
        if hasattr(model, "use_rope"):
            if T > model.ctx:
                x_ids = x_ids[:, -model.ctx:]
                T = x_ids.shape[1]
            x = model.tok_emb(x_ids)
            if model.use_rope:
                cos = model.rope_cos[:T]
                sin = model.rope_sin[:T]
            else:
                pos = torch.arange(T, device=dev)
                x = x + model.pos_emb(pos)[None, :, :]
                cos = sin = None
            if bias is not None:
                x = x + bias[:, None, :].to(x.dtype)
            for blk in model.blocks:
                x = blk(x, cos, sin)
            h = model.ln_f(x)
            logits = model.head(h)
            return logits, h
        # Old CortexLM: learned positional embeddings.
        if T > model.ctx:
            x_ids = x_ids[:, -model.ctx:]
            T = x_ids.shape[1]
        pos = torch.arange(T, device=dev)
        x = model.tok_emb(x_ids) + model.pos_emb(pos)[None, :, :]
        if bias is not None:
            x = x + bias[:, None, :].to(x.dtype)
        for blk in model.blocks:
            x = blk(x)
        h = model.ln_f(x)
        logits = model.head(h)
        return logits, h

    def forward_chunks(self, chunks, state=None, detach_state=False, write_mask=None):
        """Process chunk ids sequentially; returns (logits_by_chunk, last_h, state).

        chunks: list of 1D id tensors/lists (each length <= ctx)
        write_mask: optional list[bool] controlling which chunks update state;
            default writes on every chunk.  Chunks are still run sequentially
            with the current state's input bias/readout applied.
        """
        if state is None:
            state = self.memory.init_state(1, next(self.memory.parameters()).device)
        if write_mask is None:
            write_mask = [True] * len(chunks)
        logits_list, h_last = [], None
        for idx, ids in enumerate(chunks):
            bias = self.memory.input_bias(state)
            logits, h = self._run_chunk(ids, bias)
            lb = self.memory.logits_bias(state)
            if lb is not None:
                logits = logits + lb[:, None, :].to(logits.dtype)
            logits_list.append(logits)
            h_last = h
            if idx < len(write_mask) and write_mask[idx]:
                if torch.is_tensor(ids):
                    ids_t = ids
                else:
                    ids_t = torch.tensor(ids, dtype=torch.long)
                dev = next(self.model.parameters()).device
                emb = self.model.tok_emb(ids_t.to(dev).long())
                if detach_state:
                    emb = emb.detach()
                # State is written from a learned attention pool over frozen
                # token embeddings (hidden means did not generalize here).
                state = self.memory.update_tokens(state, emb)
        return logits_list, h_last, state

    def forward(self, ids, targets=None):  # convenience single-chunk
        logits, h = self._run_chunk(ids, None)
        loss = None
        if targets is not None:
            loss = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss, h


def save_memory_state(path, wrapper, meta=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    m = wrapper.memory
    torch.save({
        "kind": "gated_memory_token_bank_v4",
        "d_model": int(m.d_model), "n_slots": int(m.n_slots), "rank": int(m.rank),
        "vocab_size": m.vocab_size, "head_rank": int(m.head_rank),
        "use_input_bias": bool(m.use_input_bias),
        "state_dict": {k: v.detach().cpu().clone() for k, v in m.state_dict().items()},
        "params": int(m.num_params()),
        "meta": dict(meta or {}),
    }, str(path))
    return str(path)


def load_memory_state(path, model, device="cpu"):
    payload = torch.load(str(path), map_location=device, weights_only=False)
    if payload.get("kind") not in ("gated_memory_token_bank_v1",
                                   "gated_memory_token_bank_v2",
                                   "gated_memory_token_bank_v3",
                                   "gated_memory_token_bank_v4"):
        raise ValueError(f"unexpected memory state kind: {payload.get('kind')}")
    wrapper = MemoryStateCortex(
        model, n_slots=int(payload["n_slots"]), rank=int(payload["rank"]),
        vocab_size=payload.get("vocab_size"),
        head_rank=int(payload.get("head_rank", 32)),
        use_input_bias=bool(payload.get("use_input_bias", True)))
    wrapper.memory.load_state_dict(payload["state_dict"])
    wrapper.memory.to(device)
    wrapper.memory.eval()
    return wrapper, dict(payload.get("meta") or {})
