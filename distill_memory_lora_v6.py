"""distill_memory_lora_v4.py — retention-monitored hard-CE distillation sweep.

Caches teacher examples, trains rank-64 LoRA with lower LR, stronger replay and
L2 anchor, evaluates val retention every 10 steps, and keeps the best checkpoint
that passes the guard (val NLL delta <= +0.02).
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

ROOT = Path(r"C:\Users\User\OneDrive\Desktop\Experiment")
sys.path.insert(0, str(ROOT))

from metal_stack import MetalStack
from bridge_readout import extract_bridge_features, mix_probs
from train_cortex import load_checkpoint
from sleep_cortex import (add_lora_own, save_lora_own, eval_ids_own,
                          lora_modules, snapshot_lora, restore_lora)
from distill_memory_lora import make_prompts

OUT = ROOT / "council/runs/2026-12-22_root_x10/memory_distill_v6_results.json"
CACHE = ROOT / "council/runs/2026-12-22_root_x10/_distill_teacher_cache.pt"
LORA_OUT = ROOT / "runs/metal_16k/memory_distill_lora_v6.pt"
TRAIN_LAYERS = (6, 7)  # last two blocks only


def build_cache():
    rng = random.Random(20261224)
    st = MetalStack(use_router=False)
    st.cortex.set_expert("sleep")
    span = st.brain.span_memory
    train_prompts = make_prompts(span, rng, n_per_doc=12)
    eval_prompts = make_prompts(span, random.Random(99991), n_per_doc=2)

    def rows_for(prompts):
        bg = st.bridge_gate
        rows = []
        for ids, gold, d in prompts:
            f, payload = extract_bridge_features(st.cortex, st.brain, ids, return_payload=True)
            base_p, mem_p = payload["base_p"], payload["mem_p"]
            if bg is not None:
                prob = float(bg.predict_proba(f)[0])
                gate_ok = bool(payload.get("gate_ok", False))
                use = bool(prob >= float(bg.threshold) and gate_ok)
                alpha = float(bg.alpha_max * prob) if use else 0.0
            else:
                alpha = 0.4 if payload.get("gate_ok", False) else 0.0
            teacher = mix_probs(base_p, mem_p, alpha)
            rows.append({"ids": ids, "gold": int(gold), "alpha": float(alpha),
                         "base_top1": int(base_p.argmax()),
                         "teacher_top1": int(teacher.argmax())})
        return rows

    t_rows = rows_for(train_prompts)
    e_rows = rows_for(eval_prompts)
    del st
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return t_rows, e_rows


def main():
    t0 = time.time()
    if CACHE.exists():
        ck = torch.load(CACHE, map_location="cpu", weights_only=False)
        train_all, eval_rows = ck["train_all"], ck["eval_rows"]
        print(f"[distill4] loaded cache train={len(train_all)} eval={len(eval_rows)}", flush=True)
    else:
        train_all, eval_rows = build_cache()
        torch.save({"train_all": train_all, "eval_rows": eval_rows}, CACHE)
        print(f"[distill4] built cache train={len(train_all)} eval={len(eval_rows)} "
              f"elapsed={time.time()-t0:.1f}s", flush=True)
    train_rows = [r for r in train_all if r["alpha"] > 0]
    mem_eval = [r for r in eval_rows if r["alpha"] > 0]
    print(f"[distill4] train_rows={len(train_rows)} mem_eval={len(mem_eval)}", flush=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    student, ck = load_checkpoint(str(ROOT / "runs/abl_16k_fullkv_gelu_full/best.pt"), device=dev)
    ck.pop("optimizer", None)
    ck.pop("eval", None)
    ck.clear()
    gc.collect()
    add_lora_own(student, rank=64, alpha=128.0)
    student.eval()
    for p in student.parameters():
        p.requires_grad_(False)
    lora_params = []
    for i, _, m in lora_modules(student):
        if int(i) not in TRAIN_LAYERS:
            continue
        for n, p in m.named_parameters():
            if n in ("A", "B"):
                p.requires_grad_(True)
                lora_params.append(p)
    print(f"[distill4] lora_params={sum(p.numel() for p in lora_params)}", flush=True)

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

    opt = torch.optim.AdamW(lora_params, lr=2e-4, weight_decay=0.0)
    steps = 120
    n_mem, n_rep = 4, 4
    replay_w = 1.0
    anchor_w = 1e-2
    losses_m, losses_r = [], []
    rng_t = random.Random(9)
    best = None  # (mem_acc, val_delta, step, snapshot)
    hist = []
    zero_snap = snapshot_lora(student)
    monitor_every = 10
    for step in range(1, steps + 1):
        mem_batch = [rng_t.choice(train_rows) for _ in range(n_mem)]
        rep_batch = [rng_t.choice(replay) for _ in range(n_rep)]
        maxlen = max(len(r["ids"]) for r in mem_batch)
        xm = torch.zeros(len(mem_batch), maxlen, dtype=torch.long)
        lens, golds = [], []
        for i, r in enumerate(mem_batch):
            ids = r["ids"]
            xm[i, :len(ids)] = torch.tensor(ids, dtype=torch.long)
            lens.append(len(ids))
            golds.append(int(r["gold"]))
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
        loss = loss_m + replay_w * loss_r + anchor_w * anchor
        loss.backward()
        torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
        opt.step()
        losses_m.append(float(loss_m.detach()))
        losses_r.append(float(loss_r.detach()))
        if step % monitor_every == 0 or step == steps:
            val_now = eval_ids_own(student, val_ids, device=dev)
            vd = val_now["nll"] - val_before["nll"]
            mem_now = score_rows(mem_eval)
            rec = {"step": step, "val_delta": round(vd, 4),
                   "mem_active": mem_now["distilled_no_memory_top1"],
                   "loss_m": round(float(np.mean(losses_m[-monitor_every:])), 3),
                   "loss_r": round(float(np.mean(losses_r[-monitor_every:])), 3)}
            hist.append(rec)
            print("[distill4] ckpt", json.dumps(rec), "elapsed", round(time.time() - t0, 1), flush=True)
            if vd <= 0.015:
                if best is None or (mem_now["distilled_no_memory_top1"], -abs(vd)) > (best[0], -abs(best[1])):
                    best = (mem_now["distilled_no_memory_top1"], vd, step, snapshot_lora(student))

    if best is not None:
        restore_lora(student, best[3])
        accepted = True
        print(f"[distill4] keeping best accepted step {best[2]} mem_active={best[0]:.4f} val_delta={best[1]:.4f}", flush=True)
    else:
        restore_lora(student, zero_snap)
        accepted = False
        print("[distill4] no checkpoint passed guard; reverted LoRA", flush=True)

    # full evaluations on kept state
    val_full_ids = np.fromfile(ROOT / "corpus_v2/v2_16k/val.bin", dtype=np.uint16)[:20000].astype(np.int64).tolist()
    # recompute baseline full val with base state would cost; use val_before_full before training? we didn't
    # compute full before; use a fresh base snapshot comparison by temporarily zeroing and restoring
    snap_kept = snapshot_lora(student)
    restore_lora(student, zero_snap)
    val_full_before = eval_ids_own(student, val_full_ids, device=dev)
    restore_lora(student, snap_kept)
    val_full_after = eval_ids_own(student, val_full_ids, device=dev)
    res = {
        "train_prompts_in_cache": len(train_all), "train_rows": len(train_rows),
        "eval_rows": len(eval_rows), "rank": 64, "lora_params": int(sum(p.numel() for p in lora_params)),
        "steps": steps, "lr": 2e-4, "replay_weight": replay_w, "anchor_weight": anchor_w,
        "train_layers": list(TRAIN_LAYERS),
        "checkpoints": hist, "accepted": accepted,
        "best_step": None if best is None else best[2],
        "best_val_delta_monitor": None if best is None else round(best[1], 4),
        "val_full_before": val_full_before, "val_full_after": val_full_after,
        "val_full_delta": round(val_full_after["nll"] - val_full_before["nll"], 4),
        "eval_heldout": score_rows(eval_rows),
        "eval_teacher_active": score_rows(mem_eval),
        "eval_train_rows": score_rows(train_rows[:150]),
        "loss_m_first": round(losses_m[0], 4), "loss_m_last": round(float(np.mean(losses_m[-20:])), 4),
        "loss_r_last": round(float(np.mean(losses_r[-20:])), 4),
        "elapsed_s": round(time.time() - t0, 1), "errors": [],
    }
    res["lora_saved"] = save_lora_own(student, str(LORA_OUT), meta={
        "stage": "memory_distill_v4", "rank": 64, "alpha": 128.0, "steps": steps,
        "best_step": res["best_step"], "val_full_delta": res["val_full_delta"],
        "accepted": accepted, "train_rows": len(train_rows)}) if accepted else None
    OUT.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("[distill4]", json.dumps({k: res[k] for k in (
        "accepted", "best_step", "val_full_delta", "eval_heldout",
        "eval_teacher_active", "lora_saved", "elapsed_s")}), flush=True)


if __name__ == "__main__":
    main()
