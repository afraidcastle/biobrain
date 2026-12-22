"""sleep_pretrained.py — sleep consolidation on the pretrained GPT-2 arm.

Protocol (streaming two-speed brain):
  1. 'old' book B and 'new' book A: 12k tokens each are experience; held-out
     continuation tokens (next 1.2k) measure old / new retention.
  2. measure base top-1 / NLL on both held-out slices before sleep.
  3. SLEEP (LoRA): freeze GPT-2, add low-rank adapters to each attention
     c_attn (qkv) projection, train only those (~0.3M params) on the new book's
     read tokens (optionally mixing old-book rehearsal at `--old-ratio`), with
     an L2 pull toward zero (`--anchor`) so updates stay small.
  4. measure both slices again. Accept only if new NLL improves by >= `--min-gain`
     and old NLL worsens by <= `--tol`; otherwise roll back the adapters (zero B).
  5. GRADIENT-FREE alternative: episodic -> prototype consolidation. Collapse
     the read episodes (hidden state -> next token) into one mean prototype key
     per target token; evaluate a soft kNN over this tiny table mixed with the
     base (alpha) on the new held-out slice; report compression + gain.

Writes sleep_pretrained_results.json. GPU ~1-2 min on the RTX 3050.
"""
import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn

from pretrained_brain import raw_documents

RESULTS = Path("sleep_pretrained_results.json")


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
        delta = (x.float() @ self.A) @ self.B
        return y + (delta * self.scale).to(y.dtype)


def add_lora(model, rank=8, alpha=16.0):
    import types
    n = 0
    for block in model.transformer.h:
        attn = block.attn
        if not isinstance(attn.c_attn, LoRAConv1D):
            attn.c_attn = LoRAConv1D(attn.c_attn, rank=rank, alpha=alpha)
            n += 1
    return n


@torch.inference_mode()
def eval_slice(model, ids, block=256):
    model.eval()
    n = ok = 0
    nll = 0.0
    for i in range(0, max(len(ids) - 1, 0), block):
        blk = ids[i:i + block]
        if len(blk) < 2:
            break
        x = torch.tensor(blk[:-1], dtype=torch.long, device="cuda").unsqueeze(0)
        tgt = torch.tensor(blk[1:], dtype=torch.long, device="cuda")
        out = model(input_ids=x, use_cache=False)
        logits = out.logits[0].float()
        lse = torch.logsumexp(logits, dim=-1)
        lp = logits.gather(1, tgt[:, None]).squeeze(1) - lse
        nll += float(-lp.sum())
        ok += int((logits.argmax(-1) == tgt).sum())
        n += int(tgt.numel())
    return {"n": n, "top1": ok / max(n, 1), "nll": nll / max(n, 1)}


def train_sleep(model, new_ids, old_ids, args):
    params = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in params)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    model.eval()                      # frozen base: no dropout noise, stable half-precision forward
    dev = "cuda"
    g = torch.Generator().manual_seed(args.seed)
    losses = []
    for step in range(args.steps):
        xs, ys = [], []
        for _ in range(args.batch):
            src = new_ids
            if old_ids and args.old_ratio > 0 and float(torch.rand(1, generator=g)) < args.old_ratio:
                src = old_ids
            start = int(torch.randint(0, max(len(src) - args.ctx - 2, 1), (1,), generator=g))
            xs.append(src[start:start + args.ctx])
            ys.append(src[start + 1:start + args.ctx + 1])
        x = torch.tensor(xs, dtype=torch.long, device=dev)
        y = torch.tensor(ys, dtype=torch.long, device=dev)
        out = model(input_ids=x, use_cache=False)
        logits = out.logits.float()
        loss = nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        reg = args.anchor * sum(p.float().pow(2).mean() for p in params)
        opt.zero_grad(set_to_none=True)
        (loss + reg).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        losses.append(float(loss.detach()))
        if (step + 1) % max(args.steps // 4, 1) == 0:
            print(f"  [sleep] step {step+1}/{args.steps} loss {sum(losses[-20:])/len(losses[-20:]):.4f}")
    model.eval()
    return {"lora_params": int(n_train), "first_loss": losses[0], "last_loss": sum(losses[-20:]) / len(losses[-20:])}


def rollback_lora(model):
    with torch.no_grad():
        for block in model.transformer.h:
            if isinstance(block.attn.c_attn, LoRAConv1D):
                block.attn.c_attn.B.zero_()
                block.attn.c_attn.A.mul_(0.0)


@torch.inference_mode()
def hidden_targets(model, ids, block=256):
    model.eval()
    hs, ts = [], []
    for i in range(0, max(len(ids) - 1, 0), block):
        blk = ids[i:i + block]
        if len(blk) < 2:
            break
        x = torch.tensor(blk[:-1], dtype=torch.long, device="cuda").unsqueeze(0)
        out = model(input_ids=x, use_cache=False, output_hidden_states=True)
        h = out.hidden_states[-1][0].float()
        t = torch.tensor(blk[1:], dtype=torch.long, device="cuda")
        hs.append(h)
        ts.append(t)
    if not hs:
        return torch.zeros(0, 768, device="cuda"), torch.zeros(0, dtype=torch.long, device="cuda")
    return torch.cat(hs), torch.cat(ts)


def prototypes_from_episodes(h, targets, min_count=3):
    """Collapse episodes into one mean hidden prototype key per target token."""
    hn = h / (h.norm(dim=1, keepdim=True) + 1e-6)
    uniq = torch.unique(targets)
    keys, toks = [], []
    for t in uniq.tolist():
        m = targets == t
        if int(m.sum()) < min_count:
            continue
        k = hn[m].mean(0)
        k = k / (k.norm() + 1e-6)
        keys.append(k)
        toks.append(t)
    if not keys:
        return hn[:0], torch.zeros(0, dtype=torch.long, device=h.device)
    return torch.stack(keys), torch.tensor(toks, dtype=torch.long, device=h.device)


@torch.inference_mode()
def prototype_eval(model, ids, proto_keys, proto_toks, V=50257, alpha=0.15, temp=0.02,
                   block=256, topk=12):
    """Base+prototype-memory NLL/top-1 on held-out ids using top-k soft kNN over prototypes."""
    model.eval()
    n = ok_b = ok_m = 0
    nll_b = nll_m = 0.0
    for i in range(0, max(len(ids) - 1, 0), block):
        blk = ids[i:i + block]
        if len(blk) < 2:
            break
        x = torch.tensor(blk[:-1], dtype=torch.long, device="cuda").unsqueeze(0)
        tgt = torch.tensor(blk[1:], dtype=torch.long, device="cuda")
        out = model(input_ids=x, use_cache=False, output_hidden_states=True)
        logits = out.logits[0].float()
        h = out.hidden_states[-1][0].float()
        p_b = torch.softmax(logits, dim=-1)
        lt = p_b.gather(1, tgt[:, None]).squeeze(1).clamp_min(1e-12)
        nll_b += float(-lt.log().sum())
        ok_b += int((p_b.argmax(-1) == tgt).sum())
        q = h / (h.norm(dim=1, keepdim=True) + 1e-6)
        sims = q @ proto_keys.T                       # (T, P)
        kk = min(int(topk), sims.shape[1])
        tv, ti = torch.topk(sims, kk, dim=-1)
        w = torch.softmax(tv / temp, dim=-1)          # (T, k)
        p_mem = torch.zeros_like(p_b)
        toks_k = proto_toks[ti]                       # (T, k)
        p_mem.scatter_add_(1, toks_k, w)
        p_mix = (1.0 - alpha) * p_b + alpha * p_mem
        mt = p_mix.gather(1, tgt[:, None]).squeeze(1).clamp_min(1e-12)
        nll_m += float(-mt.log().sum())
        ok_m += int((p_mix.argmax(-1) == tgt).sum())
        n += int(tgt.numel())
    return {"n": n, "base_top1": ok_b / max(n, 1), "base_nll": nll_b / max(n, 1),
            "proto_top1": ok_m / max(n, 1), "proto_nll": nll_m / max(n, 1),
            "gain_pt": (ok_m - ok_b) / max(n, 1) * 100,
            "nll_delta": (nll_m - nll_b) / max(n, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new-book", type=int, default=102)
    ap.add_argument("--old-book", type=int, default=101)
    ap.add_argument("--read-tokens", type=int, default=12000)
    ap.add_argument("--test-tokens", type=int, default=1200)
    ap.add_argument("--block", type=int, default=256)
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--ctx", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=16.0)
    ap.add_argument("--anchor", type=float, default=1e-3)
    ap.add_argument("--old-ratio", type=float, default=0.25)
    ap.add_argument("--min-gain", type=float, default=0.005, help="min new NLL improvement to accept")
    ap.add_argument("--tol", type=float, default=0.02, help="max old NLL worsening to accept")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--proto", action="store_true", default=True)
    ap.add_argument("--no-proto", dest="proto", action="store_false")
    ap.add_argument("--out", type=str, default=str(RESULTS))
    args = ap.parse_args()
    t0 = time.time()
    torch.manual_seed(args.seed)

    from transformers import GPT2LMHeadModel, GPT2TokenizerFast
    try:
        from transformers.utils import logging as hfl
        hfl.set_verbosity_error(); hfl.disable_progress_bar()
    except Exception:
        pass
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    model = GPT2LMHeadModel.from_pretrained("gpt2").cuda().float().eval()
    for p in model.parameters():
        p.requires_grad = False
    docs = raw_documents()
    new_ids = tok.encode(docs[args.new_book], add_special_tokens=False)
    old_ids = tok.encode(docs[args.old_book], add_special_tokens=False)
    new_read = new_ids[:args.read_tokens]
    new_test = new_ids[args.read_tokens:args.read_tokens + args.test_tokens]
    old_read = old_ids[:args.read_tokens]
    old_test = old_ids[args.read_tokens:args.read_tokens + args.test_tokens]
    print(f"[setup] new book {args.new_book} ({len(new_read)} read, {len(new_test)} test) | "
          f"old book {args.old_book} ({len(old_read)} read, {len(old_test)} test)")

    b_new = eval_slice(model, new_test, args.block)
    b_old = eval_slice(model, old_test, args.block)
    print(f"[before sleep] new top1 {b_new['top1']*100:.2f}% nll {b_new['nll']:.4f} | "
          f"old top1 {b_old['top1']*100:.2f}% nll {b_old['nll']:.4f}")

    n_lora = add_lora(model, rank=args.rank, alpha=args.alpha)
    st = train_sleep(model, new_read, old_read, args)
    a_new = eval_slice(model, new_test, args.block)
    a_old = eval_slice(model, old_test, args.block)
    d_new = a_new["nll"] - b_new["nll"]
    d_old = a_old["nll"] - b_old["nll"]
    accepted = (d_new <= -args.min_gain) and (d_old <= args.tol)
    print(f"[after sleep]  new top1 {a_new['top1']*100:.2f}% nll {a_new['nll']:.4f} (dNLL {d_new:+.4f}) | "
          f"old top1 {a_old['top1']*100:.2f}% nll {a_old['nll']:.4f} (dNLL {d_old:+.4f})")
    print(f"[sleep] LoRA layers {n_lora}, params {st['lora_params']}, loss {st['first_loss']:.3f}->{st['last_loss']:.3f} "
          f"| accepted={accepted} (need dNew<=-{args.min_gain}, dOld<={args.tol})")
    if not accepted:
        rollback_lora(model)
        print("[sleep] ROLLED BACK adapters (retention guard)")

    out = {
        "args": vars(args), "before": {"new": b_new, "old": b_old},
        "after": {"new": a_new, "old": a_old},
        "deltas": {"new_nll": d_new, "old_nll": d_old,
                   "new_top1_pt": (a_new["top1"] - b_new["top1"]) * 100,
                   "old_top1_pt": (a_old["top1"] - b_old["top1"]) * 100},
        "accepted": bool(accepted), "sleep": st, "lora_layers": n_lora,
    }

    if args.proto:
        h, t = hidden_targets(model, new_read, args.block)
        pk, pt = prototypes_from_episodes(h, t)
        pe = prototype_eval(model, new_test, pk, pt, alpha=0.15)
        print(f"[prototypes] {len(new_read)} episodes -> {pk.shape[0]} prototype keys "
              f"({pk.numel()*4/1024:.0f} KB) | base top1 {pe['base_top1']*100:.2f}% nll {pe['base_nll']:.4f} "
              f"-> proto top1 {pe['proto_top1']*100:.2f}% nll {pe['proto_nll']:.4f} "
              f"| gain {pe['gain_pt']:+.2f} pt, dNLL {pe['nll_delta']:+.4f}")
        out["proto"] = {"episodes": int(len(new_read)), "n_proto": int(pk.shape[0]),
                        "kb": round(pk.numel() * 4 / 1024, 1), **pe}

    out["seconds"] = round(time.time() - t0, 1)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"[done] {args.out} ({out['seconds']}s)")


if __name__ == "__main__":
    main()
