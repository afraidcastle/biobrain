"""tune_memory_distill.py — parameterized distillation tuner (last-N layers etc.)."""
from __future__ import annotations

import argparse
import gc
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(r"C:\Users\User\OneDrive\Desktop\Experiment")
sys.path.insert(0, str(ROOT))

from train_cortex import load_checkpoint
from sleep_cortex import (add_lora_own, save_lora_own, eval_ids_own,
                          lora_modules, snapshot_lora, restore_lora)

CACHE = ROOT / "council/runs/2026-12-22_root_x10/_distill_teacher_cache.pt"
RUN = ROOT / "council/runs/2026-12-22_root_x10"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="tune")
    ap.add_argument("--layers", default="6,7")
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--monitor", type=int, default=5)
    ap.add_argument("--replay-w", type=float, default=1.0)
    ap.add_argument("--anchor", type=float, default=1e-2)
    ap.add_argument("--targets", default="all")   # all | attn | mlp
    ap.add_argument("--val-guard", type=float, default=0.015)
    args = ap.parse_args()
    layers = tuple(int(x) for x in args.layers.split(",") if x.strip() != "")
    t0 = time.time()
    ck0 = torch.load(CACHE, map_location="cpu", weights_only=False)
    train_all, eval_rows = ck0["train_all"], ck0["eval_rows"]
    train_rows = [r for r in train_all if r["alpha"] > 0]
    mem_eval = [r for r in eval_rows if r["alpha"] > 0]
    print(f"[tune:{args.tag}] rows={len(train_rows)} mem_eval={len(mem_eval)} layers={layers} "
          f"rank={args.rank} targets={args.targets} lr={args.lr} steps={args.steps}", flush=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    student, ck = load_checkpoint(str(ROOT / "runs/abl_16k_fullkv_gelu_full/best.pt"), device=dev)
    ck.pop("optimizer", None)
    ck.pop("eval", None)
    ck.clear()
    gc.collect()
    add_lora_own(student, rank=args.rank, alpha=float(args.rank * 2))
    student.eval()
    for p in student.parameters():
        p.requires_grad_(False)
    lora_params = []
    for i, name, m in lora_modules(student):
        if layers and int(i) not in layers:
            continue
        if args.targets == "attn" and name not in ("qkv", "o_proj", "proj"):
            continue
        if args.targets == "mlp" and name not in ("fc1", "fc2", "mlp.fc1", "mlp.fc2"):
            continue
        for n, p in m.named_parameters():
            if n in ("A", "B"):
                p.requires_grad_(True)
                lora_params.append(p)
    print(f"[tune:{args.tag}] lora_params={sum(p.numel() for p in lora_params)}", flush=True)

    val_ids = np.fromfile(ROOT / "corpus_v2/v2_16k/val.bin", dtype=np.uint16)[:5000].astype(np.int64).tolist()
    val_before = eval_ids_own(student, val_ids, device=dev)
    train_tok = np.memmap(ROOT / "corpus_v2/v2_16k/train.bin", dtype=np.uint16, mode="r")
    rr = random.Random(55)
    replay = []
    for _ in range(240):
        L = rr.choice([64, 96, 128, 160])
        s = rr.randrange(0, len(train_tok) - L - 2) | 1
        replay.append([int(x) for x in train_tok[s:s + L + 1]])

    def score_rows(rows):
        n = base_ok = tch_ok = stu_ok = 0
        for r in rows:
            with torch.inference_mode():
                x = torch.tensor(r["ids"], dtype=torch.long, device=dev).unsqueeze(0)
                with torch.autocast(device_type=dev.type, dtype=torch.bfloat16,
                                    enabled=(dev.type == "cuda")):
                    lg, _, _ = student(x)
                pred = int(lg[0, -1].float().argmax())
            n += 1
            base_ok += int(r["base_top1"] == r["gold"])
            tch_ok += int(r["teacher_top1"] == r["gold"])
            stu_ok += int(pred == r["gold"])
        return {"n": n, "base_top1": round(base_ok / max(n, 1), 4),
                "teacher_memory_top1": round(tch_ok / max(n, 1), 4),
                "distilled_no_memory_top1": round(stu_ok / max(n, 1), 4)}

    opt = torch.optim.AdamW(lora_params, lr=args.lr, weight_decay=0.0)
    n_mem, n_rep = 4, 4
    losses_m, losses_r = [], []
    rng_t = random.Random(9)
    best = None
    hist = []
    zero_snap = snapshot_lora(student)
    for step in range(1, args.steps + 1):
        mem_batch = [rng_t.choice(train_rows) for _ in range(n_mem)]
        rep_batch = [rng_t.choice(replay) for _ in range(n_rep)]
        maxlen = max(len(r["ids"]) for r in mem_batch)
        xm = torch.zeros(len(mem_batch), maxlen, dtype=torch.long)
        lens, golds = [], []
        for i, r in enumerate(mem_batch):
            ids = r["ids"]
            xm[i, :len(ids)] = torch.tensor(ids, dtype=torch.long)
            lens.append(len(ids)); golds.append(int(r["gold"]))
        xm = xm.to(dev)
        gold_t = torch.tensor(golds, dtype=torch.long, device=dev)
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
            lm, _, _ = student(xm)
            lr_, _, _ = student(xr)
        last = torch.stack([lm[i, lens[i] - 1].float() for i in range(len(mem_batch))])
        loss_m = F.cross_entropy(last, gold_t)
        loss_r = F.cross_entropy(lr_.reshape(-1, lr_.size(-1)), yr.reshape(-1), ignore_index=0)
        anchor = sum((p.float() ** 2).mean() for p in lora_params)
        loss = loss_m + args.replay_w * loss_r + args.anchor * anchor
        loss.backward()
        torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
        opt.step()
        losses_m.append(float(loss_m.detach())); losses_r.append(float(loss_r.detach()))
        if step % args.monitor == 0 or step == args.steps:
            val_now = eval_ids_own(student, val_ids, device=dev)
            vd = val_now["nll"] - val_before["nll"]
            mem_now = score_rows(mem_eval)
            rec = {"step": step, "val_delta": round(vd, 4),
                   "mem_active": mem_now["distilled_no_memory_top1"],
                   "loss_m": round(float(np.mean(losses_m[-args.monitor:])), 3),
                   "loss_r": round(float(np.mean(losses_r[-args.monitor:])), 3)}
            hist.append(rec)
            print(f"[tune:{args.tag}] ckpt", json.dumps(rec), "elapsed", round(time.time() - t0, 1), flush=True)
            if vd <= args.val_guard:
                key = (mem_now["distilled_no_memory_top1"], -abs(vd))
                if best is None or key > (best[0], -abs(best[1])):
                    best = (mem_now["distilled_no_memory_top1"], vd, step, snapshot_lora(student))

    if best is not None:
        restore_lora(student, best[3]); accepted = True
        print(f"[tune:{args.tag}] best accepted step={best[2]} mem={best[0]:.4f} val={best[1]:.4f}", flush=True)
    else:
        restore_lora(student, zero_snap); accepted = False
        print(f"[tune:{args.tag}] no accepted checkpoint", flush=True)

    val_full_ids = np.fromfile(ROOT / "corpus_v2/v2_16k/val.bin", dtype=np.uint16)[:20000].astype(np.int64).tolist()
    snap_kept = snapshot_lora(student)
    restore_lora(student, zero_snap)
    val_full_before = eval_ids_own(student, val_full_ids, device=dev)
    restore_lora(student, snap_kept)
    val_full_after = eval_ids_own(student, val_full_ids, device=dev)
    res = {
        "tag": args.tag, "layers": list(layers), "rank": args.rank, "targets": args.targets,
        "lr": args.lr, "steps": args.steps, "monitor": args.monitor,
        "replay_weight": args.replay_w, "anchor_weight": args.anchor,
        "lora_params": int(sum(p.numel() for p in lora_params)),
        "checkpoints": hist, "accepted": accepted,
        "best_step": None if best is None else best[2],
        "val_full_delta": round(val_full_after["nll"] - val_full_before["nll"], 4),
        "eval_heldout": score_rows(eval_rows),
        "eval_teacher_active": score_rows(mem_eval),
        "eval_train_rows": score_rows(train_rows[:150]),
        "elapsed_s": round(time.time() - t0, 1), "errors": [],
    }
    out_json = RUN / f"tune_{args.tag}_results.json"
    res["lora_saved"] = None
    if accepted:
        lora_path = ROOT / "runs/metal_16k" / f"tune_lora_{args.tag}.pt"
        res["lora_saved"] = save_lora_own(student, str(lora_path), meta={
            "stage": f"tune_{args.tag}", "rank": args.rank, "alpha": float(args.rank * 2),
            "layers": list(layers), "targets": args.targets, "best_step": res["best_step"],
            "val_full_delta": res["val_full_delta"]})
    out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[tune:{args.tag}] final", json.dumps({k: res[k] for k in (
        "accepted", "best_step", "val_full_delta", "eval_heldout",
        "eval_teacher_active", "lora_saved", "elapsed_s")}), flush=True)


if __name__ == "__main__":
    main()
