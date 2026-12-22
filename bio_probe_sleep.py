"""bio_probe_sleep.py — tests #3 surprise-prioritised replay and #4 affect/drive gating.

Setup: GPT-2 124M fp32 on GPU; new book 102 (12k read / 1.2k held-out), old book 101.
Sleep = LoRA (294,912 params on c_attn) for 80 steps, batch 4, ctx 256, manual CE + L2 anchor.
Runs (all from identical zero-delta adapters):
  A  uniform crops, old_ratio=0.25, lr=2e-4 (reference)
  B  surprise-prioritised new-book crops (top-quartile crop surprise), same settings  [test #3]
  C  affect-gated: Affect state (calm: v+.2/a.3 vs uneasy: v-.2/a.7) maps to
       lr' = lr * (0.5 + arousal) and old_ratio' = base + 0.4*max(0, 0.2 - valence)  [test #4]
  plus a drive-gated reading-choice simulation over candidate books (curiosity/boredom).
Writes bio_probe_sleep.json.
"""
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from pretrained_brain import raw_documents
from lora_sleep import (add_lora, lora_modules, restore_lora, snapshot_lora,
                        eval_ids_nll, LoRAConv1D)

OUT = Path("bio_probe_sleep.json")


def crop_surprise_scores(model, ids, ctx=256, block=256):
    """Mean surprise of predicting tokens ids[s+1:s+1+ctx] for every crop start s."""
    dev = next(model.parameters()).device
    surp = torch.zeros(len(ids), device=dev)
    with torch.inference_mode():
        model.eval()
        for i in range(0, len(ids) - 1, block):
            blk = ids[i:i + block]
            if len(blk) < 2:
                break
            x = torch.tensor(blk[:-1], dtype=torch.long, device=dev).unsqueeze(0)
            tgt = torch.tensor(blk[1:], dtype=torch.long, device=dev)
            logits = model(input_ids=x, use_cache=False).logits[0].float()
            p = torch.softmax(logits, dim=-1).gather(1, tgt[:, None]).squeeze(1).clamp(0, 1)
            surp[i + 1:i + 1 + len(blk) - 1] = 1.0 - p
    s = surp[:len(ids)].cpu()
    pre = torch.cumsum(torch.cat([torch.zeros(1), s]), 0)
    starts = max(len(ids) - ctx - 2, 1)
    sc = torch.tensor([(pre[min(x + 1 + ctx, len(ids))] - pre[x + 1]) / ctx
                       for x in range(starts)])
    return sc


def make_train(model, new_ids, old_ids, new_starts, args, lr, old_ratio, seed):
    dev = next(model.parameters()).device
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    g = torch.Generator().manual_seed(seed)
    losses = []
    new_ids = list(new_ids); old_ids = list(old_ids) if old_ids else None
    for step in range(args["steps"]):
        xs, ys = [], []
        for _ in range(args["batch"]):
            use_old = old_ids is not None and old_ratio > 0 and float(torch.rand(1, generator=g)) < old_ratio
            if use_old:
                start = int(torch.randint(0, max(len(old_ids) - args["ctx"] - 1, 1), (1,), generator=g))
                src = old_ids
            else:
                start = int(new_starts[torch.randint(0, len(new_starts), (1,), generator=g)])
                src = new_ids
            xs.append(src[start:start + args["ctx"]])
            ys.append(src[start + 1:start + args["ctx"] + 1])
        T = min(len(x) for x in xs)
        x = torch.tensor([v[:T] for v in xs], dtype=torch.long, device=dev)
        y = torch.tensor([v[:T] for v in ys], dtype=torch.long, device=dev)
        logits = model(input_ids=x, use_cache=False).logits.float()
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        reg = args["anchor"] * sum(p.float().pow(2).mean() for p in params)
        opt.zero_grad(set_to_none=True)
        (loss + reg).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        losses.append(float(loss.detach()))
    return {"first_loss": losses[0], "last_loss": sum(losses[-10:]) / len(losses[-10:]),
            "lora_params": int(sum(p.numel() for p in params))}


def drive_reading_sim(docs, n_steps=8, seed=0):
    """Curiosity/boredom-gated reading-choice simulation over candidate books."""
    from live import DriveSystem
    cands = list(range(101, 109))
    vocab = {}
    for i in cands:
        toks = [w for w in docs[i].lower().split()[:4000] if w.isalpha()]
        vocab[i] = set(toks)
    d = DriveSystem("explorer")
    rng = random.Random(seed)
    read_vocab = set()
    history = []
    gated_order, gated_nov = [], []
    for step in range(n_steps):
        nov = {i: 1.0 - len(vocab[i] & read_vocab) / max(len(vocab[i]), 1) for i in cands}
        # curiosity seeks novelty, boredom pushes exploration; pick argmax + tiny noise
        pick = max(cands, key=lambda i: d.curiosity * nov[i] + 0.2 * d.boredom * rng.random())
        gated_order.append(pick)
        gated_nov.append(round(nov[pick], 3))
        read_vocab |= set(list(vocab[pick])[:2000])
        n = nov[pick]
        d.curiosity = max(0.05, min(1.0, d.curiosity + 0.035 + 0.03 * d.boredom - 0.12 * n))
        d.boredom = max(0.0, min(1.0, d.boredom + 0.02 * (1.0 - n) - 0.07 * n))
        d.knowledge = max(0.05, min(1.0, d.knowledge + 0.06 * n - 0.02))
        history.append({"pick": pick, "novelty": round(n, 3),
                        "drives": d.get_state()})
    rand_order, rand_nov = [], []
    read_vocab = set()
    for step in range(n_steps):
        nov = {i: 1.0 - len(vocab[i] & read_vocab) / max(len(vocab[i]), 1) for i in cands}
        pick = rng.choice(cands)
        rand_order.append(pick)
        rand_nov.append(round(nov[pick], 3))
        read_vocab |= set(list(vocab[pick])[:2000])
    return {"gated_order": gated_order, "gated_novelty": gated_nov,
            "gated_mean_novelty": round(sum(gated_nov) / len(gated_nov), 3),
            "random_order": rand_order, "random_novelty": rand_nov,
            "random_mean_novelty": round(sum(rand_nov) / len(rand_nov), 3),
            "trace": history}


def main():
    t0 = time.time()
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast
    from transformers.utils import logging as hfl
    hfl.set_verbosity_error(); hfl.disable_progress_bar()
    torch.manual_seed(0)
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    model = GPT2LMHeadModel.from_pretrained("gpt2").cuda().float().eval()
    for p in model.parameters():
        p.requires_grad_(False)
    docs = raw_documents()
    new_read = tok.encode(docs[102], add_special_tokens=False)[:12000]
    old_read = tok.encode(docs[101], add_special_tokens=False)[:12000]
    new_test = tok.encode(docs[102], add_special_tokens=False)[12000:13200]
    old_test = tok.encode(docs[101], add_special_tokens=False)[12000:13200]
    base_new = eval_ids_nll(model, new_test, device="cuda")
    base_old = eval_ids_nll(model, old_test, device="cuda")
    print(f"[base] new {base_new['top1']*100:.2f}% nll {base_new['nll']:.4f} | "
          f"old {base_old['top1']*100:.2f}% nll {base_old['nll']:.4f}")

    add_lora(model, rank=8, alpha=16.0)
    for p in model.parameters():
        p.requires_grad_(False)
    for _, m in lora_modules(model):
        m.A.requires_grad_(True); m.B.requires_grad_(True)
    snap = snapshot_lora(model)

    args = {"steps": 80, "batch": 4, "ctx": 256, "anchor": 1e-3}
    N = len(new_read)
    valid_starts = list(range(0, N - args["ctx"] - 1))
    print("[surprise] scoring new-book crops ...")
    with torch.no_grad():
        sc = crop_surprise_scores(model, new_read, ctx=args["ctx"])
    thr = float(torch.quantile(sc, 0.75))
    valid_starts = list(range(int(sc.numel())))
    high_starts = [s for s in valid_starts if float(sc[s]) >= thr]
    print(f"[surprise] top-quartile starts {len(high_starts)}/{len(valid_starts)} "
          f"(threshold {thr:.3f}, mean crop surprise {float(sc.mean()):.3f})")
    out = {"base": {"new": base_new, "old": base_old},
           "surprise_stats": {"threshold": thr, "mean_crop_surprise": float(sc.mean()),
                              "high_starts": len(high_starts), "starts": len(valid_starts)}}

    def run(name, starts, lr, old_ratio, seed):
        restore_lora(model, snap)
        st = make_train(model, new_read, old_read, starts, args, lr, old_ratio, seed)
        an = eval_ids_nll(model, new_test, device="cuda")
        ao = eval_ids_nll(model, old_test, device="cuda")
        r = {"name": name, "lr": lr, "old_ratio": old_ratio,
             "before_new": base_new, "after_new": an, "before_old": base_old, "after_old": ao,
             "d_new_nll": an["nll"] - base_new["nll"], "d_old_nll": ao["nll"] - base_old["nll"],
             "new_top1_pt": (an["top1"] - base_new["top1"]) * 100,
             "old_top1_pt": (ao["top1"] - base_old["top1"]) * 100,
             "loss_first": st["first_loss"], "loss_last": st["last_loss"]}
        out[name] = r
        print(f"[{name}] dNew {r['d_new_nll']:+.4f} (top1 {r['new_top1_pt']:+.2f} pt) | "
              f"dOld {r['d_old_nll']:+.4f} (top1 {r['old_top1_pt']:+.2f} pt) | "
              f"loss {st['first_loss']:.3f}->{st['last_loss']:.3f}")
        return r

    # A: uniform reference
    run("uniform", valid_starts, 2e-4, 0.25, 0)
    # B: surprise-prioritised new crops (test 3)
    run("surprise_priority", high_starts, 2e-4, 0.25, 0)

    # C: affect-gated lr / rehearsal (test 4)
    from affect import Affect
    gates = {}
    for label, val, aro in (("calm", 0.2, 0.3), ("uneasy", -0.2, 0.7)):
        af = Affect()
        af.valence, af.arousal = val, aro
        lr_g = 2e-4 * (0.5 + aro)
        old_g = min(0.6, 0.25 + 0.4 * max(0.0, 0.2 - val))
        gates[label] = {"valence": val, "arousal": aro, "lr": lr_g, "old_ratio": old_g,
                        "mood": af.mood()}
        run(f"affect_{label}", valid_starts, lr_g, old_g, 0)
    out["affect_gates"] = gates

    # reading choice gating simulation (test 4b)
    out["drive_reading"] = drive_reading_sim(docs, n_steps=8, seed=0)
    dr = out["drive_reading"]
    print(f"[drive reading] gated order {dr['gated_order']} mean novelty {dr['gated_mean_novelty']} "
          f"| random order {dr['random_order']} mean novelty {dr['random_mean_novelty']}")

    out["seconds"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(out, indent=1))
    print(f"[done] {OUT} ({out['seconds']}s)")


if __name__ == "__main__":
    main()
