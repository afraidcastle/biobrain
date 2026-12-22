"""selective_attention_eval.py — multi-note distractor suppression experiment.

Each task has 4 memory notes: one gold note + 3 distractor notes.  All 4 candidate
answers occur in the notes (gold in gold note; distractors in distractor notes),
so only selective attention to the relevant note solves the task.
--suppressor on trains a query-conditioned DistractorSuppressor jointly with
last-2-layer rank64 LoRA; off is the identical LoRA baseline.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

ROOT = Path(r"C:\Users\User\OneDrive\Desktop\Experiment")
sys.path.insert(0, str(ROOT))

from span_store import SpanStore
from train_cortex import load_checkpoint
from sleep_cortex import (add_lora_own, save_lora_own, eval_ids_own,
                          lora_modules, snapshot_lora, restore_lora)
from distractor_suppressor import DistractorSuppressor
from dopamine import DopamineSystem

SPAN = ROOT / "cortex_v2/span_memory_16k_x10.pt"
TOK = Tokenizer.from_file(str(ROOT / "corpus_v2/bpe_16k.json"))
MASK_ID = 30


def enc(s):
    return list(TOK.encode(s, add_special_tokens=False).ids)


TEMPLATES = {
    "A": ("Memory notes:\n", "\nQuestion: Replace the ? with the missing word:\n", "\nAnswer:"),
    "B": ("Reference passages:\n", "\nFill in the blank: ", "\n->"),
    "C": ("Recall these lines:\n", "\nWhat word belongs at ?? ", "\nThe missing word is:"),
}


def make_example(gold_window, pos, distractor_windows, template, rng):
    masked = list(gold_window)
    masked[pos] = MASK_ID
    gold = int(gold_window[pos])
    notes = [list(gold_window)] + [list(w) for w in distractor_windows]
    is_gold_note = [True, False, False, False][:len(notes)]
    order = list(range(len(notes)))
    rng.shuffle(order)
    notes = [notes[i] for i in order]
    is_gold_note = [is_gold_note[i] for i in order]
    gold_idx = is_gold_note.index(True)

    pre, mid, suf = TEMPLATES[template]
    ids = enc(pre)
    note_mask = [False] * len(ids)
    gold_mask = [False] * len(ids)
    dist_mask = [False] * len(ids)
    for j, note in enumerate(notes):
        if j > 0:
            sep = enc("\n")
            ids += sep; note_mask += [False] * len(sep); gold_mask += [False] * len(sep); dist_mask += [False] * len(sep)
        ids += note
        note_mask += [True] * len(note)
        gold_mask += [j == gold_idx] * len(note)
        dist_mask += [j != gold_idx] * len(note)
    mid_ids = enc(mid) + masked + enc(suf)
    ids += mid_ids
    note_mask += [False] * len(mid_ids)
    gold_mask += [False] * len(mid_ids)
    dist_mask += [False] * len(mid_ids)

    # no-note prompt (template + masked query only)
    no_note = enc(pre) + enc(mid) + masked + enc(suf)
    no_note_mask = [False] * len(no_note)

    # candidates: gold + one token from each distractor note (absent from gold note)
    gold_set = set(int(t) for t in gold_window)
    cand_d = []
    for w, isg in zip(notes, is_gold_note):
        if isg:
            continue
        picks = [int(t) for t in w if int(t) != MASK_ID and int(t) not in gold_set]
        if picks:
            cand_d.append(rng.choice(picks))
    while len(cand_d) < 3:
        t = rng.randrange(1, 16000)
        if t not in cand_d and t != gold and t not in gold_set:
            cand_d.append(t)
    cands = [gold] + cand_d[:3]
    rng.shuffle(cands)
    return {"ids": ids, "note_mask": note_mask,
            "gold_mask": gold_mask, "dist_mask": dist_mask,
            "no_note": no_note, "no_note_mask": no_note_mask,
            "candidates": cands, "answer": cands.index(gold),
            "template": template, "gold": gold}


def build_dataset(span):
    rng = random.Random(20261226)
    docs = list(span.doc_ids)
    rng.shuffle(docs)
    train_docs, test_docs = docs[:32], docs[32:]
    lens = {d: len(span.tokens[d]) for d in docs}

    def sample_windows(docs_, n, templates):
        out = []
        tries = 0
        while len(out) < n and tries < n * 60:
            tries += 1
            d = rng.choice(docs_)
            arr = span.tokens[d]
            L = rng.choice([18, 22, 26, 30])
            if L >= len(arr) - 4:
                continue
            s = rng.randrange(0, len(arr) - L)
            gold_w = [int(x) for x in arr[s:s + L]]
            pos = rng.randrange(3, L - 3)
            dist_ws = []
            for _ in range(3):
                dd = rng.choice(docs)
                a2 = span.tokens[dd]
                L2 = rng.choice([16, 20, 24])
                if L2 >= len(a2) - 2:
                    continue
                s2 = rng.randrange(0, len(a2) - L2)
                dist_ws.append([int(x) for x in a2[s2:s2 + L2]])
            if len(dist_ws) < 3:
                continue
            out.append(make_example(gold_w, pos, dist_ws, rng.choice(templates), rng))
        return out

    train = sample_windows(train_docs, 280, ["A", "B"])
    test_ind = sample_windows(test_docs, 96, ["A", "B"])
    test_para = sample_windows(test_docs, 96, ["C"])
    return train, test_ind, test_para


def score(model, rows, dev, key="ids", mask_key="note_mask"):
    ok = 0
    nll = 0.0
    n = 0
    has_mask = getattr(model, "suppressor", None) is not None
    for r in rows:
        ids = r[key]
        with torch.inference_mode():
            x = torch.tensor(ids, dtype=torch.long, device=dev).unsqueeze(0)
            nm = torch.tensor(r[mask_key], dtype=torch.bool, device=dev).unsqueeze(0) if has_mask else None
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16,
                                enabled=(dev.type == "cuda")):
                lg, _, _ = model(x, note_mask=nm) if nm is not None else model(x)
            logits = lg[0, -1].float()
            cand = logits[torch.tensor(r["candidates"], dtype=torch.long, device=dev)]
            p = int(cand.argmax())
            nll += float(F.cross_entropy(cand.unsqueeze(0),
                                         torch.tensor([r["answer"]], device=dev)))
        ok += int(p == r["answer"]); n += 1
    return {"n": n, "top1": round(ok / max(n, 1), 4), "nll": round(nll / max(n, 1), 4)}


def gate_report(model, rows, dev):
    sup = getattr(model, "suppressor", None)
    if sup is None:
        return None
    g_gold, g_dist = [], []
    for r in rows[:40]:
        with torch.inference_mode():
            x = torch.tensor(r["ids"], dtype=torch.long, device=dev).unsqueeze(0)
            nm = torch.tensor(r["note_mask"], dtype=torch.bool, device=dev).unsqueeze(0)
            gm = torch.tensor(r["gold_mask"], dtype=torch.bool, device=dev).unsqueeze(0)
            dm = torch.tensor(r["dist_mask"], dtype=torch.bool, device=dev).unsqueeze(0)
            emb = model.tok_emb(x)
            gate = sup(emb, nm)[0]
            if gm.any():
                g_gold.append(float(gate[gm[0]].mean()))
            if dm.any():
                g_dist.append(float(gate[dm[0]].mean()))
    return {"mean_gate_gold_note": round(float(np.mean(g_gold)), 4) if g_gold else None,
            "mean_gate_distractor_notes": round(float(np.mean(g_dist)), 4) if g_dist else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suppressor", choices=["on", "off"], default="on")
    ap.add_argument("--dopamine", choices=["on", "off"], default="off")
    ap.add_argument("--tag", default="")
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--monitor", type=int, default=20)
    args = ap.parse_args()
    tag = args.tag or (f"supp_{args.suppressor}" + ("_dop" if args.dopamine == "on" else ""))
    t0 = time.time()
    span = SpanStore.load(SPAN)
    train, test_ind, test_para = build_dataset(span)
    print(f"[selattn:{tag}] train={len(train)} ind={len(test_ind)} para={len(test_para)} "
          f"suppressor={args.suppressor}", flush=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ck = load_checkpoint(str(ROOT / "runs/abl_16k_fullkv_gelu_full/best.pt"), device=dev)
    ck.pop("optimizer", None); ck.pop("eval", None); ck.clear(); gc.collect()
    model.eval()
    val_ids = np.fromfile(ROOT / "corpus_v2/v2_16k/val.bin", dtype=np.uint16)[:5000].astype(np.int64).tolist()
    val_before = eval_ids_own(model, val_ids, device=dev)
    base = {"indist_with_note": score(model, test_ind, dev, "ids", "note_mask"),
            "indist_no_note": score(model, test_ind, dev, "no_note", "no_note_mask"),
            "paraphrase_with_note": score(model, test_para, dev, "ids", "note_mask"),
            "paraphrase_no_note": score(model, test_para, dev, "no_note", "no_note_mask")}
    print(f"[selattn:{tag}] base {json.dumps(base)} elapsed={time.time()-t0:.1f}s", flush=True)

    add_lora_own(model, rank=64, alpha=128.0)
    for p in model.parameters():
        p.requires_grad_(False)
    trainable = []
    for i, name, m in lora_modules(model):
        if int(i) not in (6, 7):
            continue
        for n, p in m.named_parameters():
            if n in ("A", "B"):
                p.requires_grad_(True); trainable.append(p)
    sup = None
    dop = None
    if args.suppressor == "on":
        sup = DistractorSuppressor(model.cfg["d_model"]).to(
            next(model.parameters()).device)
        model.suppressor = sup
        for p in sup.parameters():
            p.requires_grad_(True)
            trainable.append(p)
        if args.dopamine == "on":
            dop = DopamineSystem(tonic=0.25)
            sup.focus_gain = dop.baseline_focus_gain()
    print(f"[selattn:{tag}] trainable={sum(p.numel() for p in trainable)}", flush=True)

    train_tok = np.memmap(ROOT / "corpus_v2/v2_16k/train.bin", dtype=np.uint16, mode="r")
    rr = random.Random(55)
    replay = []
    for _ in range(200):
        L = rr.choice([64, 96, 128])
        s = rr.randrange(0, len(train_tok) - L - 2) | 1
        replay.append([int(x) for x in train_tok[s:s + L + 1]])
    opt = torch.optim.AdamW(trainable, lr=2e-4, weight_decay=0.0)
    rng_t = random.Random(13)
    zero_snap = snapshot_lora(model)
    if sup is not None:
        zero_sup = {k: v.detach().clone() for k, v in sup.state_dict().items()}
    best = None
    hist = []
    losses_m, losses_r = [], []
    steps, monitor = args.steps, args.monitor
    for step in range(1, steps + 1):
        batch = [rng_t.choice(train) for _ in range(2)]
        rep_batch = [rng_t.choice(replay) for _ in range(2)]
        maxlen = max(len(r["ids"]) for r in batch)
        xm = torch.zeros(len(batch), maxlen, dtype=torch.long)
        nm = torch.zeros(len(batch), maxlen, dtype=torch.bool)
        last_idx, golds, cand_lists = [], [], []
        for i, r in enumerate(batch):
            ids = r["ids"]
            xm[i, :len(ids)] = torch.tensor(ids, dtype=torch.long)
            nm[i, :len(ids)] = torch.tensor(r["note_mask"], dtype=torch.bool)
            last_idx.append(len(ids) - 1); golds.append(int(r["answer"])); cand_lists.append(r["candidates"])
        xm, nm = xm.to(dev), nm.to(dev)
        g = torch.tensor(golds, dtype=torch.long, device=dev)
        Lr = max(len(s) for s in rep_batch) - 1
        xr = torch.zeros(len(rep_batch), Lr, dtype=torch.long)
        yr = torch.zeros(len(rep_batch), Lr, dtype=torch.long)
        for i, s in enumerate(rep_batch):
            xr[i, :len(s) - 1] = torch.tensor(s[:-1], dtype=torch.long)
            yr[i, :len(s) - 1] = torch.tensor(s[1:], dtype=torch.long)
        xr, yr = xr.to(dev), yr.to(dev)
        if dop is not None:
            nov = dop.observe_tokens([r["ids"] for r in batch])
            dop.observe(novelty=nov)
            sup.focus_gain = dop.focus_gain()
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16,
                            enabled=(dev.type == "cuda")):
            lm, _, _ = model(xm, note_mask=nm) if sup is not None else model(xm)
            lr_, _, _ = model(xr)
        last = torch.stack([lm[i, last_idx[i]].float() for i in range(len(batch))])
        last4 = torch.stack([last[i, torch.tensor(cand_lists[i], dtype=torch.long, device=dev)]
                             for i in range(len(batch))])
        loss_m = F.cross_entropy(last4, g)
        if dop is not None:
            batch_acc = float((last4.argmax(dim=-1) == g).float().mean().item())
            dop.observe(accuracy=batch_acc)
        loss_r = F.cross_entropy(lr_.reshape(-1, lr_.size(-1)), yr.reshape(-1), ignore_index=0)
        anchor = sum((p.float() ** 2).mean() for p in trainable)
        loss = loss_m + loss_r + 1e-2 * anchor
        loss.backward()
        if dop is not None:
            pg = dop.plasticity_gain()
            for p in sup.parameters():
                if p.grad is not None:
                    p.grad.mul_(pg)
        torch.nn.utils.clip_grad_norm_(trainable, 1.0); opt.step()
        losses_m.append(float(loss_m.detach())); losses_r.append(float(loss_r.detach()))
        if step % monitor == 0 or step == steps:
            val_now = eval_ids_own(model, val_ids, device=dev)
            vd = val_now["nll"] - val_before["nll"]
            sc = score(model, test_ind, dev, "ids", "note_mask")
            rec = {"step": step, "val_delta": round(vd, 4), "indist_with_note": sc["top1"],
                   "loss_m": round(float(np.mean(losses_m[-monitor:])), 3),
                   "loss_r": round(float(np.mean(losses_r[-monitor:])), 3)}
            hist.append(rec)
            print(f"[selattn:{tag}] ckpt {json.dumps(rec)} elapsed={time.time()-t0:.1f}s", flush=True)
            if vd <= 0.015:
                key = (sc["top1"], -abs(vd))
                if best is None or key > (best[0], -abs(best[1])):
                    best = (sc["top1"], vd, step, snapshot_lora(model),
                            None if sup is None else {k: v.detach().clone() for k, v in sup.state_dict().items()})

    if best is not None:
        restore_lora(model, best[3]); accepted = True
        if sup is not None and best[4] is not None:
            sup.load_state_dict(best[4])
        print(f"[selattn:{tag}] keeping step {best[2]} indist={best[0]:.4f} val={best[1]:.4f}", flush=True)
    else:
        restore_lora(model, zero_snap); accepted = False
        if sup is not None:
            sup.load_state_dict(zero_sup)
        print(f"[selattn:{tag}] no accepted checkpoint; reverted", flush=True)

    if sup is not None and dop is not None:
        dop.reset_phasic()
        sup.focus_gain = dop.baseline_focus_gain()
    val_full_ids = np.fromfile(ROOT / "corpus_v2/v2_16k/val.bin", dtype=np.uint16)[:20000].astype(np.int64).tolist()
    snap_kept = snapshot_lora(model)
    sup_kept = None if sup is None else {k: v.detach().clone() for k, v in sup.state_dict().items()}
    restore_lora(model, zero_snap)
    if sup is not None:
        sup.load_state_dict(zero_sup)
    val_full_before = eval_ids_own(model, val_full_ids, device=dev)
    restore_lora(model, snap_kept)
    if sup is not None:
        sup.load_state_dict(sup_kept)
    val_full_after = eval_ids_own(model, val_full_ids, device=dev)

    after = {"indist_with_note": score(model, test_ind, dev, "ids", "note_mask"),
             "indist_no_note": score(model, test_ind, dev, "no_note", "no_note_mask"),
             "paraphrase_with_note": score(model, test_para, dev, "ids", "note_mask"),
             "paraphrase_no_note": score(model, test_para, dev, "no_note", "no_note_mask")}
    out_json = ROOT / "council/runs/2026-12-22_root_x10" / f"selective_attention_{tag}_results.json"
    res = {
        "tag": tag, "suppressor": args.suppressor, "train_n": len(train),
        "test_ind_n": len(test_ind), "test_para_n": len(test_para),
        "rank": 64, "layers": [6, 7], "steps": steps, "monitor": monitor,
        "trainable_params": int(sum(p.numel() for p in trainable)),
        "suppressor_params": 0 if sup is None else int(sum(p.numel() for p in sup.parameters())),
        "checkpoints": hist, "accepted": accepted,
        "best_step": None if best is None else best[2],
        "val_full_delta": round(val_full_after["nll"] - val_full_before["nll"], 4),
        "base": base, "after": after,
        "gate_report": gate_report(model, test_ind, dev),
        "dopamine": args.dopamine,
        "dopamine_state": None if dop is None else dop.state(),
        "elapsed_s": round(time.time() - t0, 1), "errors": [],
    }
    res["lora_saved"] = None
    res["suppressor_saved"] = None
    if accepted:
        res["lora_saved"] = save_lora_own(model, str(ROOT / "runs/metal_16k" / f"selective_attention_{tag}_lora.pt"), meta={
            "stage": tag, "rank": 64, "layers": [6, 7], "suppressor": args.suppressor,
            "best_step": res["best_step"], "val_full_delta": res["val_full_delta"]})
        if sup is not None:
            sp = ROOT / "runs/metal_16k" / f"selective_attention_{tag}_suppressor.pt"
            torch.save({"state_dict": sup.state_dict(), "d_model": sup.d_model,
                        "hidden": 32, "tag": tag, "best_step": res["best_step"]}, sp)
            res["suppressor_saved"] = str(sp)
    out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[selattn:{tag}] final {json.dumps({k: res[k] for k in ('accepted','best_step','val_full_delta','base','after','gate_report','lora_saved','suppressor_saved','elapsed_s')})}", flush=True)


if __name__ == "__main__":
    main()
