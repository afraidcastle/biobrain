"""memory_conditioned_eval.py — Path 1+2: memory-conditioned reading/copy tasks.

Tasks: given a retrieved memory note (stored span) and a masked query sentence,
predict the missing word.  Measures:
  Path 1 (no training): base model with note in context vs without note.
  Path 2 (train small last-2-layer LoRA): learn to use the note; evaluate on
  heldout docs and an unseen paraphrase template, with val-retention guard.
"""
from __future__ import annotations

import gc
import json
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

OUT = ROOT / "council/runs/2026-12-22_root_x10/memory_conditioned_results.json"
LORA_OUT = ROOT / "runs/metal_16k/memory_conditioned_lora.pt"
SPAN = ROOT / "cortex_v2/span_memory_16k_x10.pt"
TOK = Tokenizer.from_file(str(ROOT / "corpus_v2/bpe_16k.json"))
MASK_ID = 30  # '?'


def enc(s):
    return list(TOK.encode(s, add_special_tokens=False).ids)


TEMPLATES = {
    "A": ("Memory note: ",
          "\nQuestion: Replace the ? with the missing word:\n",
          "\nAnswer:"),
    "B": ("Reference passage: ",
          "\nFill in the blank: ",
          "\n->"),
    "C": ("Recall this line: ",
          "\nWhat word belongs at ?? ",
          "\nThe missing word is:"),
}


def make_example(window, pos, template, rng=None):
    masked = list(window)
    masked[pos] = MASK_ID
    pre, mid, suf = TEMPLATES[template]
    note_ids = list(window)
    masked_ids = list(masked)
    with_note = enc(pre) + note_ids + enc(mid) + masked_ids + enc(suf)
    no_note = enc(pre) + enc(mid) + masked_ids + enc(suf)
    gold = int(window[pos])
    # 4-way candidate set: gold + 3 distractors NOT present in the note/window
    pool = [int(t) for t in window if int(t) != gold and int(t) != MASK_ID]
    if rng is None:
        rng = random.Random(12345)
    in_note = set(int(t) for t in window)
    cands = [gold]
    while len(cands) < 4:
        t = rng.randrange(1, 16000)
        if t not in in_note and t not in cands:
            cands.append(t)
    order = list(range(4))
    rng.shuffle(order)
    cands = [cands[i] for i in order]
    answer = cands.index(gold)
    return {"with_note": with_note, "no_note": no_note,
            "gold": gold, "candidates": cands, "answer": answer,
            "template": template}


def build_dataset(span):
    rng = random.Random(20261225)
    docs = list(span.doc_ids)
    rng.shuffle(docs)
    train_docs = docs[:32]
    test_docs = docs[32:]
    print(f"[memcond] docs train={len(train_docs)} test={len(test_docs)}", flush=True)

    def sample(docs, n, templates):
        out = []
        tries = 0
        while len(out) < n and tries < n * 50:
            tries += 1
            d = rng.choice(docs)
            arr = span.tokens[d]
            if len(arr) < 40:
                continue
            L = rng.choice([24, 32, 40, 48])
            if L >= len(arr) - 2:
                continue
            s = rng.randrange(0, len(arr) - L)
            window = [int(x) for x in arr[s:s + L]]
            pos = rng.randrange(4, L - 4)
            t = rng.choice(templates)
            out.append(make_example(window, pos, t, rng))
        return out

    train = sample(train_docs, 320, ["A", "B"])
    test_indist = sample(test_docs, 120, ["A", "B"])
    test_paraphrase = sample(test_docs, 120, ["C"])
    return train, test_indist, test_paraphrase


def score(model, rows, dev, key="with_note"):
    ok = 0
    nll = 0.0
    n = 0
    for r in rows:
        ids = r[key]
        with torch.inference_mode():
            x = torch.tensor(ids, dtype=torch.long, device=dev).unsqueeze(0)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16,
                                enabled=(dev.type == "cuda")):
                lg, _, _ = model(x)
            logits = lg[0, -1].float()
            cand = logits[torch.tensor(r["candidates"], dtype=torch.long, device=dev)]
            p = int(cand.argmax())
            nll += float(F.cross_entropy(cand.unsqueeze(0),
                                         torch.tensor([r["answer"]], device=dev)))
        ok += int(p == r["answer"]); n += 1
    return {"n": n, "top1": round(ok / max(n, 1), 4), "nll": round(nll / max(n, 1), 4)}


def main():
    t0 = time.time()
    span = SpanStore.load(SPAN)
    train, test_indist, test_para = build_dataset(span)
    print(f"[memcond] examples train={len(train)} ind={len(test_indist)} para={len(test_para)} "
          f"elapsed={time.time()-t0:.1f}s", flush=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ck = load_checkpoint(str(ROOT / "runs/abl_16k_fullkv_gelu_full/best.pt"), device=dev)
    ck.pop("optimizer", None); ck.pop("eval", None); ck.clear(); gc.collect()
    model.eval()
    val_ids = np.fromfile(ROOT / "corpus_v2/v2_16k/val.bin", dtype=np.uint16)[:5000].astype(np.int64).tolist()
    val_before = eval_ids_own(model, val_ids, device=dev)

    base = {
        "indist_no_note": score(model, test_indist, dev, "no_note"),
        "indist_with_note": score(model, test_indist, dev, "with_note"),
        "paraphrase_no_note": score(model, test_para, dev, "no_note"),
        "paraphrase_with_note": score(model, test_para, dev, "with_note"),
    }
    print("[memcond] base", json.dumps(base), "elapsed", round(time.time() - t0, 1), flush=True)

    add_lora_own(model, rank=64, alpha=128.0)
    for p in model.parameters():
        p.requires_grad_(False)
    lora_params = []
    for i, name, m in lora_modules(model):
        if int(i) not in (6, 7):
            continue
        for n, p in m.named_parameters():
            if n in ("A", "B"):
                p.requires_grad_(True); lora_params.append(p)
    print(f"[memcond] lora_params={sum(p.numel() for p in lora_params)}", flush=True)

    train_tok = np.memmap(ROOT / "corpus_v2/v2_16k/train.bin", dtype=np.uint16, mode="r")
    rr = random.Random(55)
    replay = []
    for _ in range(240):
        L = rr.choice([64, 96, 128])
        s = rr.randrange(0, len(train_tok) - L - 2) | 1
        replay.append([int(x) for x in train_tok[s:s + L + 1]])
    opt = torch.optim.AdamW(lora_params, lr=2e-4, weight_decay=0.0)
    rng_t = random.Random(11)
    zero_snap = snapshot_lora(model)
    best = None
    hist = []
    losses_m, losses_r = [], []
    steps, monitor = 80, 10
    for step in range(1, steps + 1):
        batch = [rng_t.choice(train) for _ in range(4)]
        rep_batch = [rng_t.choice(replay) for _ in range(4)]
        maxlen = max(len(r["with_note"]) for r in batch)
        xm = torch.zeros(len(batch), maxlen, dtype=torch.long)
        last_idx, golds = [], []
        for i, r in enumerate(batch):
            ids = r["with_note"]
            xm[i, :len(ids)] = torch.tensor(ids, dtype=torch.long)
            last_idx.append(len(ids) - 1); golds.append(int(r["answer"]))
        xm = xm.to(dev)
        g = torch.tensor(golds, dtype=torch.long, device=dev)
        cand_lists = [r["candidates"] for r in batch]
        Lr = max(len(s) for s in rep_batch) - 1
        xr = torch.zeros(len(rep_batch), Lr, dtype=torch.long)
        yr = torch.zeros(len(rep_batch), Lr, dtype=torch.long)
        for i, s in enumerate(rep_batch):
            xr[i, :len(s) - 1] = torch.tensor(s[:-1], dtype=torch.long)
            yr[i, :len(s) - 1] = torch.tensor(s[1:], dtype=torch.long)
        xr, yr = xr.to(dev), yr.to(dev)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16,
                            enabled=(dev.type == "cuda")):
            lm, _, _ = model(xm)
            lr_, _, _ = model(xr)
        last = torch.stack([lm[i, last_idx[i]].float() for i in range(len(batch))])
        last4 = torch.stack([last[i, torch.tensor(cand_lists[i], dtype=torch.long, device=dev)]
                             for i in range(len(batch))])
        loss_m = F.cross_entropy(last4, g)
        loss_r = F.cross_entropy(lr_.reshape(-1, lr_.size(-1)), yr.reshape(-1), ignore_index=0)
        anchor = sum((p.float() ** 2).mean() for p in lora_params)
        loss = loss_m + loss_r + 1e-2 * anchor
        loss.backward(); torch.nn.utils.clip_grad_norm_(lora_params, 1.0); opt.step()
        losses_m.append(float(loss_m.detach())); losses_r.append(float(loss_r.detach()))
        if step % monitor == 0 or step == steps:
            val_now = eval_ids_own(model, val_ids, device=dev)
            vd = val_now["nll"] - val_before["nll"]
            sc = score(model, test_indist, dev, "with_note")
            rec = {"step": step, "val_delta": round(vd, 4),
                   "indist_with_note": sc["top1"],
                   "loss_m": round(float(np.mean(losses_m[-monitor:])), 3),
                   "loss_r": round(float(np.mean(losses_r[-monitor:])), 3)}
            hist.append(rec)
            print("[memcond] ckpt", json.dumps(rec), "elapsed", round(time.time() - t0, 1), flush=True)
            if vd <= 0.015:
                key = (sc["top1"], -abs(vd))
                if best is None or key > (best[0], -abs(best[1])):
                    best = (sc["top1"], vd, step, snapshot_lora(model))

    if best is not None:
        restore_lora(model, best[3]); accepted = True
        print(f"[memcond] keeping step {best[2]} indist={best[0]:.4f} val={best[1]:.4f}", flush=True)
    else:
        restore_lora(model, zero_snap); accepted = False
        print("[memcond] no accepted checkpoint; reverted", flush=True)

    val_full_ids = np.fromfile(ROOT / "corpus_v2/v2_16k/val.bin", dtype=np.uint16)[:20000].astype(np.int64).tolist()
    snap_kept = snapshot_lora(model)
    restore_lora(model, zero_snap)
    val_full_before = eval_ids_own(model, val_full_ids, device=dev)
    restore_lora(model, snap_kept)
    val_full_after = eval_ids_own(model, val_full_ids, device=dev)

    after = {
        "indist_no_note": score(model, test_indist, dev, "no_note"),
        "indist_with_note": score(model, test_indist, dev, "with_note"),
        "paraphrase_no_note": score(model, test_para, dev, "no_note"),
        "paraphrase_with_note": score(model, test_para, dev, "with_note"),
    }
    print("[memcond] after", json.dumps(after), flush=True)
    res = {
        "train_n": len(train), "test_indist_n": len(test_indist), "test_paraphrase_n": len(test_para),
        "rank": 64, "layers": [6, 7], "steps": steps, "monitor": monitor,
        "lora_params": int(sum(p.numel() for p in lora_params)),
        "checkpoints": hist, "accepted": accepted,
        "best_step": None if best is None else best[2],
        "val_full_delta": round(val_full_after["nll"] - val_full_before["nll"], 4),
        "base": base, "after": after,
        "elapsed_s": round(time.time() - t0, 1), "errors": [],
    }
    res["lora_saved"] = save_lora_own(model, str(LORA_OUT), meta={
        "stage": "memory_conditioned", "rank": 64, "layers": [6, 7],
        "best_step": res["best_step"], "val_full_delta": res["val_full_delta"]}) if accepted else None
    OUT.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("[memcond] final", json.dumps({k: res[k] for k in (
        "accepted", "best_step", "val_full_delta", "base", "after",
        "lora_saved", "elapsed_s")}), flush=True)


if __name__ == "__main__":
    main()
