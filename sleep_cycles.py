"""sleep_cycles.py — multi-book / multi-cycle LoRA sleep on the own cortex.

Runs a sequential reading experiment over K held-out stream books from a fresh
base model + zero LoRA:
  * guarded_replay: each cycle trains on a new book with replay (25%) from a
    buffer of previous books' train tokens + val, and a guard that checks the
    new-book held-out tail improves while every previously slept book's tail and
    val do not degrade beyond tol (rollback otherwise). Final adapter saved to
    runs/rental_8k/sleep_lora_multicycle.pt.
  * unguarded_noreplay: ablation, same books in order, no replay, no guard,
    measuring forgetting across cycles.

Usage
    python3.13 sleep_cycles.py --tag 8k --books 6 7 8
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from sleep_cortex import (add_lora_own, eval_ids_own, restore_lora, save_lora_own,
                          snapshot_lora, train_lora_own)
from train_cortex import load_checkpoint

ROOT = Path(__file__).resolve().parent


def load_book(data_dir, idx, train_tokens, eval_tokens):
    sf = sorted((data_dir / "stream").glob("*.bin"))
    arr = np.memmap(sf[idx], dtype=np.uint16, mode="r")
    total = min(len(arr), train_tokens + eval_tokens)
    ids = [int(x) for x in arr[:total]]
    return sf[idx].stem, ids[:train_tokens], ids[train_tokens:train_tokens + eval_tokens]


def eval_slices(model, slices, dev):
    return {k: eval_ids_own(model, ids, device=dev) for k, ids in slices.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", type=str, default="8k")
    ap.add_argument("--checkpoint", type=str, default="runs/rental_8k/best.pt")
    ap.add_argument("--books", type=int, nargs="+", default=[6, 7, 8])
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
    ap.add_argument("--adapter-out", type=str, default="runs/rental_8k/sleep_lora_multicycle.pt")
    ap.add_argument("--out", type=str, default="sleep_cycles_results.json")
    args = ap.parse_args()
    t0 = time.time()
    data_dir = ROOT / "corpus_v2" / f"v2_{args.tag}"
    val_arr = np.memmap(data_dir / "val.bin", dtype=np.uint16, mode="r")
    val_ids = [int(x) for x in val_arr[:args.val_tokens]]
    val_replay = [int(x) for x in val_arr[:8192]]

    books = []
    slices = {"val": val_ids}
    for idx in args.books:
        name, tr, ev = load_book(data_dir, idx, args.train_tokens, args.eval_tokens)
        books.append({"idx": idx, "name": name, "train": tr, "eval": ev})
        slices[f"{name}_tail"] = ev
    print(f"[sleep_cycles] books {[b['name'] for b in books]} | train {len(books[0]['train'])} tok each "
          f"| eval {args.eval_tokens} tail each + val {args.val_tokens}", flush=True)

    def fresh_model():
        m, _ = load_checkpoint(ROOT / args.checkpoint)
        add_lora_own(m, rank=args.rank, alpha=args.alpha)
        return m, next(m.parameters()).device

    results = {
        "protocol": {
            "name": "sleep_cycles_v1", "checkpoint": args.checkpoint, "tag": args.tag,
            "books": [b["name"] for b in books], "book_indices": args.books,
            "steps": args.steps, "batch": args.batch, "lr": args.lr, "rank": args.rank,
            "alpha": args.alpha, "old_ratio": args.old_ratio, "anchor": args.anchor,
            "min_gain": args.min_gain, "tol": args.tol,
            "built": time.strftime("%Y-%m-%dT%H:%M:%S"),
        },
        "modes": {},
    }

    # ---------------- guarded replay mode ----------------
    model, dev = fresh_model()
    base_eval = eval_slices(model, slices, dev)
    print("[base] " + " | ".join(f"{k}: {v['nll']:.4f}/{v['top1']*100:.1f}%"
                                 for k, v in base_eval.items()), flush=True)
    replay_pool = list(val_replay)
    cycles = []
    for ci, b in enumerate(books):
        snap = snapshot_lora(model)
        before = eval_slices(model, slices, dev)
        old_keys = ["val"] + [f"{pb['name']}_tail" for pb in books[:ci]]
        new_key = f"{b['name']}_tail"
        tr = train_lora_own(model, b["train"], old_ids=replay_pool, steps=args.steps,
                            batch=args.batch, ctx=model.ctx, lr=args.lr,
                            old_ratio=args.old_ratio, anchor=args.anchor, seed=args.seed,
                            log_every=0)
        raw_after = eval_slices(model, slices, dev)
        d_new = raw_after[new_key]["nll"] - before[new_key]["nll"]
        d_old = {k: raw_after[k]["nll"] - before[k]["nll"] for k in old_keys}
        accepted = bool(d_new <= -args.min_gain and all(v <= args.tol for v in d_old.values()))
        if not accepted:
            restore_lora(model, snap)
            after = before
            delta_new = 0.0
            delta_old = {k: 0.0 for k in old_keys}
        else:
            after = raw_after
            delta_new = d_new
            delta_old = d_old
            replay_pool = replay_pool + list(b["train"])
        rec = {
            "cycle": ci + 1, "book": b["name"], "new_key": new_key, "old_keys": old_keys,
            "before": before, "raw_after": raw_after, "after": after,
            "raw_dnew": round(d_new, 4), "raw_dold": {k: round(v, 4) for k, v in d_old.items()},
            "accepted": accepted, "rolled_back": (not accepted),
            "adapter_dnew": round(delta_new, 4),
            "adapter_dold": {k: round(v, 4) for k, v in delta_old.items()},
            "train": tr,
        }
        cycles.append(rec)
        print(f"[cycle {ci+1} {b['name']}] raw new dNLL {d_new:+.4f} | "
              + " ".join(f"{k} {v:+.4f}" for k, v in d_old.items())
              + f" | accepted={accepted}" + (" ROLLBACK" if not accepted else "")
              + f" ({tr['sec']}s)", flush=True)
    final_eval = eval_slices(model, slices, dev)
    adapter_path = ROOT / args.adapter_out
    meta = {"mode": "multicycle_guarded_replay", "books": [b["name"] for b in books],
            "tag": args.tag, "steps": args.steps, "rank": args.rank, "alpha": args.alpha}
    saved = save_lora_own(model, adapter_path, meta=meta)
    print(f"[guarded_replay] final " + " | ".join(
        f"{k}: {final_eval[k]['nll']:.4f} (d {final_eval[k]['nll']-base_eval[k]['nll']:+.4f})"
        for k in slices) + f" | saved {saved}", flush=True)
    results["modes"]["guarded_replay"] = {
        "base": base_eval, "cycles": cycles, "final": final_eval,
        "final_vs_base": {k: {"nll": round(final_eval[k]["nll"] - base_eval[k]["nll"], 4),
                              "top1_pt": round((final_eval[k]["top1"] - base_eval[k]["top1"]) * 100, 2)}
                          for k in slices},
        "saved_adapter": saved,
    }

    # ---------------- unguarded no-replay ablation ----------------
    model2, dev2 = fresh_model()
    base2 = eval_slices(model2, slices, dev2)
    cycles2 = []
    for ci, b in enumerate(books):
        before = eval_slices(model2, slices, dev2)
        old_keys = ["val"] + [f"{pb['name']}_tail" for pb in books[:ci]]
        new_key = f"{b['name']}_tail"
        tr = train_lora_own(model2, b["train"], old_ids=None, steps=args.steps,
                            batch=args.batch, ctx=model2.ctx, lr=args.lr,
                            old_ratio=0.0, anchor=args.anchor, seed=args.seed, log_every=0)
        after = eval_slices(model2, slices, dev2)
        d_new = after[new_key]["nll"] - before[new_key]["nll"]
        d_old = {k: after[k]["nll"] - before[k]["nll"] for k in old_keys}
        rec = {"cycle": ci + 1, "book": b["name"], "before": before, "after": after,
               "dnew": round(d_new, 4), "dold": {k: round(v, 4) for k, v in d_old.items()},
               "train": tr}
        cycles2.append(rec)
        print(f"[unguarded cycle {ci+1} {b['name']}] new dNLL {d_new:+.4f} | "
              + " ".join(f"{k} {v:+.4f}" for k, v in d_old.items()) + f" ({tr['sec']}s)", flush=True)
    final2 = eval_slices(model2, slices, dev2)
    results["modes"]["unguarded_noreplay"] = {
        "base": base2, "cycles": cycles2, "final": final2,
        "final_vs_base": {k: {"nll": round(final2[k]["nll"] - base2[k]["nll"], 4),
                              "top1_pt": round((final2[k]["top1"] - base2[k]["top1"]) * 100, 2)}
                          for k in slices},
    }

    # verify saved adapter reloads and reproduces the guarded final evaluation
    from sleep_cortex import load_lora_own
    model3, dev3 = fresh_model()
    load_lora_own(model3, str(adapter_path))
    reload_eval = eval_slices(model3, slices, dev3)
    results["reload_check"] = {k: {"nll": round(reload_eval[k]["nll"], 4),
                                   "top1": round(reload_eval[k]["top1"], 4)} for k in slices}
    print("[reload] " + " | ".join(f"{k}: {v['nll']:.4f}/{v['top1']*100:.1f}%"
                                   for k, v in results["reload_check"].items()), flush=True)

    results["seconds"] = round(time.time() - t0, 1)
    out_p = ROOT / args.out
    out_p.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(f"[saved] {out_p} ({results['seconds']}s)")


if __name__ == "__main__":
    main()
