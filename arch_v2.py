"""arch_v2.py — GPU-aligned modern backbone for the own BPE cortex.

Modern "metal" block: RMSNorm, RoPE (no learned absolute positions, context
extensible), grouped-query attention (GQA), SwiGLU FFN, tied embeddings, causal
SDPA. Same forward/hidden_logits interface as train_cortex.CortexLM.

Config keys: vocab_size, d_model, n_layers, n_heads, n_kv_heads, d_ff, ctx,
dropout, theta (RoPE base), pos_emb ("rope" default or "learned" for
positional-embedding ablation), mlp ("swiglu" default or "gelu"), norm
("rmsnorm" default or "layernorm").
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def precompute_rope(head_dim, max_len, theta=10000.0, device=None, dtype=torch.float32):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(max_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)              # (T, hd/2)
    return torch.cos(freqs).to(dtype), torch.sin(freqs).to(dtype)


def apply_rope(x, cos, sin):
    """x: (B, H, T, hd); cos/sin: (T, hd/2) -> rotated x (adjacent pairs)."""
    T = x.shape[2]
    c = cos[:T][None, None, :, :].to(x.dtype)
    s = sin[:T][None, None, :, :].to(x.dtype)
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    o1 = x1 * c - x2 * s
    o2 = x1 * s + x2 * c
    return torch.stack((o1, o2), dim=-1).flatten(-2)


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = float(eps)

    def forward(self, x):
        w = self.weight if self.weight.dtype == x.dtype else self.weight.to(x.dtype)
        return F.rms_norm(x, (w.numel(),), w, self.eps)


class SwiGLU(nn.Module):
    def __init__(self, d, d_ff):
        super().__init__()
        self.w12 = nn.Linear(d, 2 * d_ff, bias=False)   # fused gate+up GEMM
        self.w_down = nn.Linear(d_ff, d, bias=False)

    def forward(self, x):
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w_down(F.silu(a) * b)


class GELUMLP(nn.Module):
    def __init__(self, d, d_ff):
        super().__init__()
        self.fc1 = nn.Linear(d, d_ff, bias=False)
        self.fc2 = nn.Linear(d_ff, d, bias=False)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


def make_norm(kind, d):
    return nn.LayerNorm(d) if str(kind).lower() == "layernorm" else RMSNorm(d)


class BlockV2(nn.Module):
    def __init__(self, d, n_heads, n_kv_heads, d_ff, dropout=0.0, use_rope=True,
                 norm="rmsnorm", mlp="swiglu"):
        super().__init__()
        self.n_heads = int(n_heads)
        self.n_kv_heads = int(n_kv_heads)
        self.hd = d // self.n_heads
        self.use_rope = bool(use_rope)
        self.drop = nn.Dropout(dropout)
        self.ln1 = make_norm(norm, d)
        self.d_kv = self.n_kv_heads * self.hd
        self.qkv = nn.Linear(d, self.n_heads * self.hd + 2 * self.d_kv, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.ln2 = make_norm(norm, d)
        self.mlp = GELUMLP(d, d_ff) if str(mlp).lower() == "gelu" else SwiGLU(d, d_ff)

    def forward(self, x, cos, sin, token_gate=None):
        B, T, C = x.shape
        h = self.ln1(x)
        q, k, v = self.qkv(h).split([C, self.d_kv, self.d_kv], dim=2)
        q = q.view(B, T, self.n_heads, self.hd).transpose(1, 2)
        k = k.view(B, T, self.n_kv_heads, self.hd).transpose(1, 2)
        v = v.view(B, T, self.n_kv_heads, self.hd).transpose(1, 2)
        if self.use_rope:
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)
        if token_gate is not None:
            g = token_gate.to(k.dtype)
            if g.dim() == 2:
                g = g[:, None, :, None]
            elif g.dim() == 3:
                g = g[:, :, :, None]
            k = k * g
            v = v * g
        if self.n_kv_heads != self.n_heads:
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        else:
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        a = a.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.drop(self.o_proj(a))
        x = x + self.drop(self.mlp(self.ln2(x)))
        return x


class CortexLMv2(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = dict(cfg)
        V = int(cfg["vocab_size"])
        d = int(cfg["d_model"])
        self.ctx = int(cfg["ctx"])
        self.theta = float(cfg.get("theta", 10000.0))
        self.use_rope = str(cfg.get("pos_emb", "rope")).lower() != "learned"
        norm_kind = str(cfg.get("norm", "rmsnorm")).lower()
        mlp_kind = str(cfg.get("mlp", "swiglu")).lower()
        self.tok_emb = nn.Embedding(V, d)
        if not self.use_rope:
            self.pos_emb = nn.Embedding(self.ctx, d)
        self.drop = nn.Dropout(float(cfg.get("dropout", 0.0)))
        n_kv = int(cfg.get("n_kv_heads", cfg["n_heads"]))
        self.blocks = nn.ModuleList([
            BlockV2(d, int(cfg["n_heads"]), n_kv, int(cfg["d_ff"]),
                    float(cfg.get("dropout", 0.0)), use_rope=self.use_rope,
                    norm=norm_kind, mlp=mlp_kind)
            for _ in range(int(cfg["n_layers"]))
        ])
        self.ln_f = make_norm(norm_kind, d)
        self.head = nn.Linear(d, V, bias=False)
        self.head.weight = self.tok_emb.weight
        self.apply(self._init)
        n = int(cfg["n_layers"])
        for name, p in self.named_parameters():
            if name.endswith("o_proj.weight") or name.endswith("w_down.weight") or name.endswith("fc2.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * n))
        hd = d // int(cfg["n_heads"])
        cos, sin = precompute_rope(hd, self.ctx, theta=self.theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, ids, targets=None, note_mask=None):
        B, T = ids.shape
        if T > self.ctx:
            ids = ids[:, -self.ctx:]
            if targets is not None:
                targets = targets[:, -self.ctx:]
            if note_mask is not None:
                note_mask = note_mask[:, -self.ctx:]
            T = self.ctx
        x = self.tok_emb(ids)
        token_gate = None
        supp = getattr(self, "suppressor", None)
        if supp is not None and note_mask is not None:
            token_gate = supp(x, note_mask)
        if self.use_rope:
            x = self.drop(x)
            cos, sin = self.rope_cos, self.rope_sin
        else:
            pos = torch.arange(T, device=ids.device)
            x = self.drop(x + self.pos_emb(pos)[None, :, :])
            cos = sin = None
        for blk in self.blocks:
            x = blk(x, cos, sin, token_gate=token_gate)
        h = self.ln_f(x)
        logits = self.head(h)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss, h

    @torch.inference_mode()
    def hidden_logits(self, ids):
        if not torch.is_tensor(ids):
            ids = torch.tensor(ids, dtype=torch.long)
        dev = next(self.parameters()).device
        x = ids.to(dev).long().unsqueeze(0)
        if x.shape[1] > self.ctx:
            x = x[:, -self.ctx:]
        logits, _, h = self(x)
        return h[0].float(), logits[0].float()

    def num_params(self):
        return sum(p.numel() for p in self.parameters())


def v2_cfg_from_base(base_cfg, d_ff=None, n_kv_heads=3, theta=10000.0):
    cfg = dict(base_cfg)
    cfg["arch"] = "v2"
    cfg["n_kv_heads"] = int(n_kv_heads)
    if d_ff is not None:
        cfg["d_ff"] = int(d_ff)
    cfg["theta"] = float(theta)
    return cfg
