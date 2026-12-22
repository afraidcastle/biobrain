"""lora_sleep.py — LoRA adapters + sleep training helper for the pretrained GPT-2 cortex.

Used by `PersistentPretrainedBrain.sleep_lora()` (chat `/cortex sleep`) and
importable on its own. LoRA adapters are attached to all GPT-2 attention
`c_attn` (qkv) projections, trained in float32 during sleep (fp16 forward with
fp32 adapters diverges), saved to `lora_gpt2.pt`, and reloaded in later sessions.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path


class LoRAConv1D(nn.Module):
    """Low-rank adapter around a GPT-2 Conv1D (weight [in, out])."""

    def __init__(self, base, rank=8, alpha=16.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        in_f, out_f = base.weight.shape[0], base.weight.shape[1]
        dev = base.weight.device
        self.A = nn.Parameter(torch.empty(in_f, rank, dtype=torch.float32, device=dev))
        self.B = nn.Parameter(torch.zeros(rank, out_f, dtype=torch.float32, device=dev))
        nn.init.normal_(self.A, std=0.02)
        self.scale = float(alpha) / float(rank)

    def forward(self, x):
        y = self.base(x)
        delta = (x.float() @ self.A.float()) @ self.B.float()
        return y + (delta * self.scale).to(y.dtype)


def lora_modules(model):
    """[(layer_index, LoRAConv1D), ...] for all adapted GPT-2 attention modules."""
    return [(i, b.attn.c_attn) for i, b in enumerate(model.transformer.h)
            if isinstance(b.attn.c_attn, LoRAConv1D)]


def add_lora(model, rank=8, alpha=16.0):
    """Attach a LoRAConv1D to every attention c_attn lacking one; returns count added."""
    n = 0
    for block in model.transformer.h:
        if not isinstance(block.attn.c_attn, LoRAConv1D):
            block.attn.c_attn = LoRAConv1D(block.attn.c_attn, rank=rank, alpha=alpha)
            n += 1
    return n


def remove_lora(model):
    for block in model.transformer.h:
        if isinstance(block.attn.c_attn, LoRAConv1D):
            block.attn.c_attn = block.attn.c_attn.base


def save_lora(model, path, meta=None):
    """Save adapters (A, B float32, cpu) + rank/alpha; returns path or None."""
    mods = lora_modules(model)
    if not mods:
        return None
    a0 = mods[0][1]
    rank = int(a0.A.shape[1])
    payload = {
        "rank": rank, "alpha": float(a0.scale * rank),
        "layers": [{"layer": int(i), "A": m.A.detach().to("cpu", torch.float32),
                    "B": m.B.detach().to("cpu", torch.float32)} for i, m in mods],
        "meta": dict(meta or {}),
    }
    path = Path(path)
    if str(path.parent):
        path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    return str(path)


def load_lora(model, path):
    """Attach adapters (creating them if needed) and copy saved weights; returns meta."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    add_lora(model, rank=int(ck["rank"]), alpha=float(ck["alpha"]))
    mods = dict(lora_modules(model))
    for rec in ck.get("layers", []):
        m = mods.get(int(rec["layer"]))
        if m is None:
            continue
        with torch.no_grad():
            m.A.copy_(rec["A"].to(device=m.A.device, dtype=torch.float32))
            m.B.copy_(rec["B"].to(device=m.B.device, dtype=torch.float32))
        m.A.requires_grad_(False)
        m.B.requires_grad_(False)
    return dict(ck.get("meta") or {})


def snapshot_lora(model):
    return {i: (m.A.detach().clone(), m.B.detach().clone()) for i, m in lora_modules(model)}


def restore_lora(model, snap):
    with torch.no_grad():
        mods = dict(lora_modules(model))
        for i, (a, b) in snap.items():
            if i in mods:
                mods[i].A.copy_(a.to(device=mods[i].A.device))
                mods[i].B.copy_(b.to(device=mods[i].B.device))


@torch.inference_mode()
def eval_ids_nll(model, ids, block=256, device="cuda"):
    """Token-level top-1 / NLL on a token list (block-aligned, no cross-block context)."""
    model.eval()
    n = ok = 0
    nll = 0.0
    for i in range(0, max(len(ids) - 1, 0), block):
        blk = ids[i:i + block]
        if len(blk) < 2:
            break
        x = torch.tensor(blk[:-1], dtype=torch.long, device=device).unsqueeze(0)
        tgt = torch.tensor(blk[1:], dtype=torch.long, device=device)
        out = model(input_ids=x, use_cache=False)
        logits = out.logits[0].float()
        lse = torch.logsumexp(logits, dim=-1)
        lp = logits.gather(1, tgt[:, None]).squeeze(1) - lse
        nll += float(-lp.sum())
        ok += int((logits.argmax(-1) == tgt).sum())
        n += int(tgt.numel())
    return {"n": n, "top1": ok / max(n, 1), "nll": nll / max(n, 1)}


def train_lora(model, new_ids, old_ids=None, steps=60, batch=4, ctx=256, lr=2e-4,
               old_ratio=0.25, anchor=1e-3, seed=0):
    """Sleep training: AdamW on trainable (LoRA) params only, manual next-token CE,
    L2 anchor toward zero, optional old-book rehearsal."""
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        return {"lora_params": 0, "first_loss": 0.0, "last_loss": 0.0}
    dev = next(model.parameters()).device
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    model.eval()
    g = torch.Generator().manual_seed(seed)
    losses = []
    for _ in range(int(steps)):
        xs, ys = [], []
        for _ in range(int(batch)):
            src = list(new_ids)
            if old_ids is not None and old_ratio > 0 and float(torch.rand(1, generator=g)) < old_ratio:
                src = list(old_ids)
            L = min(int(ctx), len(src) - 2)
            if L < 8:
                continue
            start = int(torch.randint(0, max(len(src) - L - 1, 1), (1,), generator=g))
            xs.append(src[start:start + L])
            ys.append(src[start + 1:start + L + 1])
        if not xs:
            continue
        T = min(len(x) for x in xs)
        xs = [x[:T] for x in xs]
        ys = [y[:T] for y in ys]
        x = torch.tensor(xs, dtype=torch.long, device=dev)
        y = torch.tensor(ys, dtype=torch.long, device=dev)
        out = model(input_ids=x, use_cache=False)
        logits = out.logits.float()
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        reg = anchor * sum(p.float().pow(2).mean() for p in params)
        opt.zero_grad(set_to_none=True)
        (loss + reg).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        losses.append(float(loss.detach()))
    return {"lora_params": int(sum(p.numel() for p in params)),
            "first_loss": losses[0] if losses else 0.0,
            "last_loss": (sum(losses[-10:]) / len(losses[-10:])) if losses else 0.0}
