"""sleep_cortex.py — LoRA sleep consolidation for the own BPE cortex.

Attaches rank-8 LoRA adapters to every Block linear projection (qkv, proj, fc1, fc2)
of a train_cortex.CortexLM (base weights frozen), trains them on a new held-out
book with optional replay of old text + L2 anchor toward zero, and guards
acceptance with held-out new-book and old-retention NLL deltas (rollback to the
pre-sleep adapters on rejection).

Experiment (sequential reading A -> B):
  A_no_replay               base -> sleep on book A (no replay; guard on)
  seq_no_replay_unguarded   base -> A -> sleep on book B with no replay, guard OFF
                            (measures catastrophic forgetting of A / val)
  seq_replay_guarded        base -> A -> sleep on B with replay (A_train + val)
                            and retention guard on

Saves `runs/rental_8k/sleep_lora.pt` for the accepted replay mode and
`sleep_cortex_results.json`.

Usage
    python3.13 sleep_cortex.py --tag 8k --steps 120 --lr 3e-4
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train_cortex import CortexLM, load_checkpoint

ROOT = Path(__file__).resolve().parent


# ------------------------------------------------------------------ LoRA ----
LORA_TARGET_NAMES = (
    "qkv", "proj", "o_proj", "fc1", "fc2",
    "mlp.fc1", "mlp.fc2", "mlp.w12", "mlp.w_down",
)


def _get_submodule(blk, name):
    if "." in name:
        parent_name, attr = name.split(".", 1)
        parent = getattr(blk, parent_name, None)
        return getattr(parent, attr, None) if parent is not None else None
    return getattr(blk, name, None)


def _set_submodule(blk, name, value):
    if "." in name:
        parent_name, attr = name.split(".", 1)
        setattr(getattr(blk, parent_name), attr, value)
    else:
        setattr(blk, name, value)


class LoRALinear(nn.Module):
    def __init__(self, base, rank=8, alpha=16.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        in_f, out_f = base.in_features, base.out_features
        dev = base.weight.device
        self.A = nn.Parameter(torch.empty(in_f, rank, dtype=torch.float32, device=dev))
        self.B = nn.Parameter(torch.zeros(rank, out_f, dtype=torch.float32, device=dev))
        nn.init.normal_(self.A, std=0.02)
        self.scale = float(alpha) / float(rank)

    def forward(self, x):
        y = self.base(x)
        delta = (x.float() @ self.A) @ self.B
        return y + (delta * self.scale).to(y.dtype)


def lora_modules(model):
    out = []
    for i, blk in enumerate(model.blocks):
        for name in LORA_TARGET_NAMES:
            m = _get_submodule(blk, name)
            if isinstance(m, LoRALinear):
                out.append((i, name, m))
    return out


def add_lora_own(model, rank=8, alpha=16.0, targets=None):
    model.requires_grad_(False)
    names = tuple(targets) if targets is not None else LORA_TARGET_NAMES
    n = 0
    for blk in model.blocks:
        for name in names:
            lin = _get_submodule(blk, name)
            if isinstance(lin, nn.Linear):
                _set_submodule(blk, name, LoRALinear(lin, rank=rank, alpha=alpha))
                n += 1
    return n


def zero_lora(model):
    """Return adapters to identity (B=0) without changing A."""
    with torch.no_grad():
        for _, _, m in lora_modules(model):
            m.B.zero_()


def snapshot_lora(model):
    return {(i, name): (m.A.detach().clone(), m.B.detach().clone())
            for i, name, m in lora_modules(model)}


def restore_lora(model, snap):
    with torch.no_grad():
        mods = {(i, name): m for i, name, m in lora_modules(model)}
        for key, (a, b) in snap.items():
            if key in mods:
                mods[key].A.copy_(a.to(device=mods[key].A.device))
                mods[key].B.copy_(b.to(device=mods[key].B.device))


def save_lora_own(model, path, meta=None):
    mods = lora_modules(model)
    if not mods:
        return None
    a0 = mods[0][2]
    rank = int(a0.A.shape[1])
    payload = {
        "kind": "own_cortex_lora", "rank": rank, "alpha": float(a0.scale * rank),
        "layers": [{"layer": int(i), "name": name,
                    "A": m.A.detach().to("cpu", torch.float32),
                    "B": m.B.detach().to("cpu", torch.float32)}
                   for i, name, m in mods],
        "meta": dict(meta or {}),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    return str(path)


def load_lora_own(model, path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if not lora_modules(model):
        add_lora_own(model, rank=int(ck["rank"]), alpha=float(ck["alpha"]))
    mods = {(i, name): m for i, name, m in lora_modules(model)}
    for rec in ck.get("layers", []):
        m = mods.get((int(rec["layer"]), str(rec["name"])))
        if m is None:
            continue
        with torch.no_grad():
            m.A.copy_(rec["A"].to(device=m.A.device, dtype=torch.float32))
            m.B.copy_(rec["B"].to(device=m.B.device, dtype=torch.float32))
    return dict(ck.get("meta") or {})


# --------------------------------------------------------------- training ----
@torch.inference_mode()
def eval_ids_own(model, ids, block=None, device=None, bf16=True):
    model.eval()
    dev = device or next(model.parameters()).device
    block = int(block or model.ctx)
    n = ok = 0
    nll = 0.0
    for i in range(0, max(len(ids) - 1, 0), block):
        blk = ids[i:i + block]
        if len(blk) < 2:
            break
        x = torch.tensor(blk[:-1], dtype=torch.long, device=dev).unsqueeze(0)
        y = torch.tensor(blk[1:], dtype=torch.long, device=dev).unsqueeze(0)
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16,
                            enabled=bf16 and dev.type == "cuda"):
            logits, loss, _ = model(x, y)
        nll += float(loss.float()) * y.numel()
        ok += int((logits.argmax(-1) == y).sum())
        n += int(y.numel())
    return {"n": n, "nll": nll / max(n, 1), "top1": ok / max(n, 1)}


def train_lora_own(model, new_ids, old_ids=None, steps=120, batch=4, ctx=256, lr=3e-4,
                   old_ratio=0.0, anchor=1e-3, grad_clip=1.0, seed=0, bf16=True,
                   log_every=40):
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        return {"lora_params": 0, "first_loss": 0.0, "last_loss": 0.0, "sec": 0.0}
    dev = next(model.parameters()).device
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    new_t = torch.tensor(list(new_ids), dtype=torch.long)
    old_t = None
    if old_ids is not None and old_ratio > 0 and len(old_ids) > ctx + 2:
        old_t = torch.tensor(list(old_ids), dtype=torch.long)
    gen = torch.Generator().manual_seed(int(seed))
    ctx = int(min(ctx, model.ctx, len(new_t) - 2))
    model.eval()
    losses = []
    t0 = time.time()
    for step in range(int(steps)):
        xs, ys = [], []
        for _ in range(int(batch)):
            use_old = old_t is not None and old_ratio > 0 and float(torch.rand(1, generator=gen)) < old_ratio
            arr = old_t if use_old else new_t
            s = int(torch.randint(0, max(len(arr) - ctx - 1, 1), (1,), generator=gen))
            xs.append(arr[s:s + ctx])
            ys.append(arr[s + 1:s + ctx + 1])
        x = torch.stack(xs).to(dev)
        y = torch.stack(ys).to(dev)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16,
                            enabled=bf16 and dev.type == "cuda"):
            logits, loss, _ = model(x, y)
        reg = float(anchor) * sum(p.float().pow(2).mean() for p in params)
        (loss + reg).backward()
        torch.nn.utils.clip_grad_norm_(params, float(grad_clip))
        opt.step()
        losses.append(float(loss.detach()))
        if log_every and (step + 1) % log_every == 0:
            print(f"    step {step+1}/{steps} loss {sum(losses[-log_every:])/len(losses[-log_every:]):.4f}",
                  flush=True)
    return {"lora_params": int(sum(p.numel() for p in params)),
            "first_loss": losses[0] if losses else 0.0,
            "last_loss": float(sum(losses[-20:]) / len(losses[-20:])) if losses else 0.0,
            "sec": round(time.time() - t0, 2)}


def slice_to_list(arr, start, n):
    return [int(x) for x in arr[start:start + n]]


def eval_all(model, slices, device, bf16=True):
    out = {}
    for k, ids in slices.items():
        r = eval_ids_own(model, ids, device=device, bf16=bf16)
        out[k] = {"n": r["n"], "nll": round(r["nll"], 4), "top1": round(r["top1"], 4)}
    return out


def delta(before, after, keys):
    return {k: {"nll": round(after[k]["nll"] - before[k]["nll"], 4),
                "top1_pt": round((after[k]["top1"] - before[k]["top1"]) * 100, 2)} for k in keys}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", type=str, default="8k")
    ap.add_argument("--checkpoint", type=str, default="runs/rental_8k/best.pt")
    ap.add_argument("--book-a", type=int, default=4, help="0-based index into sorted stream .bin files")
    ap.add_argument("--book-b", type=int, default=5)
    ap.add_argument("--train-tokens", type=int, default=6000)
    ap.add_argument("--eval-tokens", type=int, default=1024)
    ap.add_argument("--val-tokens", type=int, default=2048)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=16.0)
    ap.add_argument("--old-ratio", type=float, default=0.25)
    ap.add_argument("--anchor", type=float, default=1e-3)
    ap.add_argument("--min-gain", type=float, default=0.01)
    ap.add_argument("--tol", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=str, default=str(ROOT / "sleep_cortex_results.json"))
    ap.add_argument("--adapter-out", type=str, default=str(ROOT / "runs/rental_8k/sleep_lora.pt"))
    args = ap.parse_args()

    t_start = time.time()
    model, ck = load_checkpoint(ROOT / args.checkpoint if not Path(args.checkpoint).is_absolute()
                                else args.checkpoint)
    dev = next(model.parameters()).device
    add_lora_own(model, rank=args.rank, alpha=args.alpha)
    lparams = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[sleep_cortex] {args.checkpoint} | base params {model.num_params()/1e6:.2f}M | "
          f"LoRA params {lparams} rank {args.rank} alpha {args.alpha} | dev {dev}", flush=True)

    data_dir = ROOT / "corpus_v2" / f"v2_{args.tag}"
    stream_files = sorted((data_dir / "stream").glob("*.bin"))
    if max(args.book_a, args.book_b) >= len(stream_files):
        raise SystemExit(f"stream index out of range ({len(stream_files)} books)")
    A = np.memmap(stream_files[args.book_a], dtype=np.uint16, mode="r")
    B = np.memmap(stream_files[args.book_b], dtype=np.uint16, mode="r")
    val = np.memmap(data_dir / "val.bin", dtype=np.uint16, mode="r")
    A_train = slice_to_list(A, 0, args.train_tokens)
    B_train = slice_to_list(B, 0, args.train_tokens)
    slices = {
        "book_a_tail": slice_to_list(A, args.train_tokens, args.eval_tokens),
        "book_b_tail": slice_to_list(B, args.train_tokens, args.eval_tokens),
        "val": slice_to_list(val, 0, args.val_tokens),
    }
    print(f"[books] A={stream_files[args.book_a].stem} B={stream_files[args.book_b].stem} | "
          f"train {len(A_train)}/{len(B_train)} tok, eval { {k: len(v) for k, v in slices.items()} }",
          flush=True)

    zero_snap = snapshot_lora(model)
    base_eval = eval_all(model, slices, dev)
    print(f"[base] " + " | ".join(f"{k}: nll {v['nll']:.4f} top1 {v['top1']*100:.2f}%"
                                  for k, v in base_eval.items()), flush=True)

    def reset():
        restore_lora(model, zero_snap)

    def sleep(name, new_train, replay=None, old_ratio=0.0, guard=True, old_keys=("val",),
              new_key="book_a_tail"):
        snap = snapshot_lora(model)
        before = eval_all(model, slices, dev)
        stats = train_lora_own(model, new_train, old_ids=replay, steps=args.steps,
                               batch=args.batch, ctx=model.ctx, lr=args.lr,
                               old_ratio=old_ratio, anchor=args.anchor, seed=args.seed)
        raw_after = eval_all(model, slices, dev)
        raw_d = delta(before, raw_after, tuple(slices.keys()))
        ok_new = raw_d[new_key]["nll"] <= -args.min_gain
        ok_old = all(raw_d[k]["nll"] <= args.tol for k in old_keys)
        accepted = bool(ok_new and ok_old)
        rolled_back = False
        if guard and not accepted:
            restore_lora(model, snap)
            after = before
            d = {k: {"nll": 0.0, "top1_pt": 0.0} for k in slices}
            rolled_back = True
        else:
            after = raw_after
            d = raw_d
        rec = {"before": before, "raw_after": raw_after, "raw_delta": raw_d,
               "after": after, "delta": d, "stats": stats,
               "guard": bool(guard), "accepted": accepted, "rolled_back": rolled_back,
               "old_keys": list(old_keys), "new_key": new_key}
        print(f"[{name}] new {new_key} raw dNLL {raw_d[new_key]['nll']:+.4f} "
              f"dtop1 {raw_d[new_key]['top1_pt']:+.2f} pt | "
              + " ".join(f"{k} dNLL {raw_d[k]['nll']:+.4f}" for k in old_keys)
              + f" | accepted={accepted} rolled_back={rolled_back} ({stats['sec']}s)", flush=True)
        return rec

    results = {"protocol": {
        "name": "sleep_cortex_v1", "checkpoint": args.checkpoint, "tag": args.tag,
        "book_a": stream_files[args.book_a].stem, "book_b": stream_files[args.book_b].stem,
        "train_tokens": len(A_train), "eval_tokens": args.eval_tokens,
        "steps": args.steps, "batch": args.batch, "lr": args.lr, "rank": args.rank,
        "alpha": args.alpha, "old_ratio": args.old_ratio, "anchor": args.anchor,
        "min_gain": args.min_gain, "tol": args.tol, "lora_params": lparams,
        "base_eval": base_eval, "built": time.strftime("%Y-%m-%dT%H:%M:%S")},
        "modes": {}}

    # Mode 1: sleep on A only (no replay, guard on)
    reset()
    m_a = sleep("A_no_replay", A_train, replay=None, old_ratio=0.0, guard=True,
                old_keys=("val",), new_key="book_a_tail")
    results["modes"]["A_no_replay"] = m_a

    # Mode 2: A -> B with no replay, guard OFF (observe forgetting)
    reset()
    m2_a = sleep("seq2_A", A_train, replay=None, old_ratio=0.0, guard=True,
                 old_keys=("val",), new_key="book_a_tail")
    m2_b = sleep("seq2_B_noreplay_unguarded", B_train, replay=None, old_ratio=0.0,
                 guard=False, old_keys=("book_a_tail", "val"), new_key="book_b_tail")
    results["modes"]["seq_no_replay_unguarded"] = {"A": m2_a, "B": m2_b}

    # Mode 4: A -> B with no replay, guard ON (should reject B and roll back)
    reset()
    m4_a = sleep("seq4_A", A_train, replay=None, old_ratio=0.0, guard=True,
                 old_keys=("val",), new_key="book_a_tail")
    m4_b = sleep("seq4_B_noreplay_guarded", B_train, replay=None, old_ratio=0.0,
                 guard=True, old_keys=("book_a_tail", "val"), new_key="book_b_tail")
    results["modes"]["seq_no_replay_guarded"] = {"A": m4_a, "B": m4_b}

    # Mode 3: A -> B with replay (A_train + val) and guard ON
    reset()
    m3_a = sleep("seq3_A", A_train, replay=None, old_ratio=0.0, guard=True,
                 old_keys=("val",), new_key="book_a_tail")
    replay = A_train + slice_to_list(val, 0, args.val_tokens * 4)
    m3_b = sleep("seq3_B_replay_guarded", B_train, replay=replay, old_ratio=args.old_ratio,
                 guard=True, old_keys=("book_a_tail", "val"), new_key="book_b_tail")
    results["modes"]["seq_replay_guarded"] = {"A": m3_a, "B": m3_b}

    # Save accepted adapter from best replay mode if accepted; otherwise from A-only if accepted
    saved = None
    candidate = None
    if m3_b.get("accepted") and not m3_b.get("rolled_back"):
        candidate = (m3_b, "seq_replay_guarded: A then B replay")
    elif m_a.get("accepted") and not m_a.get("rolled_back"):
        # reset and reproduce A-only adapter state: need snapshot? We are currently after seq3 (unless rejected)
        candidate = None  # already moved past A-only state; skip auto save
    if candidate is not None:
        meta = {"mode": candidate[1], "book_a": stream_files[args.book_a].stem,
                "book_b": stream_files[args.book_b].stem, "tag": args.tag,
                "steps": args.steps, "rank": args.rank, "alpha": args.alpha}
        saved = save_lora_own(model, args.adapter_out, meta=meta)
        print(f"[saved adapter] {saved}", flush=True)
    results["saved_adapter"] = saved
    results["seconds"] = round(time.time() - t_start, 1)
    out_p = Path(args.out)
    if not out_p.is_absolute():
        out_p = ROOT / out_p
    out_p.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(f"[saved] {out_p} ({results['seconds']}s)")


if __name__ == "__main__":
    main()
