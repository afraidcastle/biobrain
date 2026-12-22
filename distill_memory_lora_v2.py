"""distill_memory_lora_v2.py — improved episodic->cortical distillation.

Fixes vs v1: larger teacher prompt pool, lower LR + L2 anchor, 50% replay from
non-val train.bin, fuller evaluation (teacher vs base vs distilled).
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
from sleep_cortex import add_lora_own, save_lora_own, eval_ids_own, lora_modules
from distill_memory_lora import make_prompts, teacher_examples

OUT = ROOT / "council/runs/2026-12-22_root_x10/memory_distill_v2_results.json"
LORA_OUT = ROOT / "runs/metal_16k/memory_distill_lora_v2.pt"


def main():
    t0 = time.time()
    rng = random.Random(20261223)
    st = MetalStack(use_router=False)
    st.cortex.set_expert("sleep")
    span = st.brain.span_memory
    train_prompts = make_prompts(span, rng, n_per_doc=8)
    eval_prompts = make_prompts(span, random.Random(99991), n_per_doc=2)
    print(f"[distill2] prompts train={len(train_prompts)} eval={len(eval_prompts)}", flush=True)
    all_rows = teacher_examples(st, train_prompts)
    train_rows = [r for r in all_rows if r["alpha"] > 0]
    eval_rows = teacher_examples(st, eval_prompts)
    print(f"[distill2] teacher train_rows={len(train_rows)}/{len(all_rows)} "
          f"eval={len(eval_rows)} elapsed={time.time()-t0:.1f}s", flush=True)
    del st
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    student, ck = load_checkpoint(str(ROOT / "runs/abl_16k_fullkv_gelu_full/best.pt"), device=dev)
    ck.pop("optimizer", None)
    ck.pop("eval", None)
    ck.clear()
    gc.collect()
    add_lora_own(student, rank=8, alpha=16.0)
    student.eval()
    for p in student.parameters():
        p.requires_grad_(False)
    lora_params = []
    for _, _, m in lora_modules(student):
        for n, p in m.named_parameters():
            if n in ("A", "B"):
                p.requires_grad_(True)
                lora_params.append(p)

    # val retention slice from val.bin (untouched training text)
    val_ids = np.fromfile(ROOT / "corpus_v2/v2_16k/val.bin", dtype=np.uint16)[:20000].astype(np.int64).tolist()
    val_before = eval_ids_own(student, val_ids, device=dev)
    print(f"[distill2] lora={sum(p.numel() for p in lora_params)} val_before={val_before['nll']:.4f}", flush=True)

    # replay stream from train.bin (excluding val entirely)
    train_tok = np.memmap(ROOT / "corpus_v2/v2_16k/train.bin", dtype=np.uint16, mode="r")
    rng_r = random.Random(55)
    replay = []
    for _ in range(200):
        L = rng_r.choice([64, 96, 128, 160])
        s = rng_r.randrange(0, len(train_tok) - L - 2) | 1
        replay.append([int(x) for x in train_tok[s:s + L + 1]])

    opt = torch.optim.AdamW(lora_params, lr=1e-4, weight_decay=0.0)
    steps = 80
    n_mem = 4
    n_rep = 4
    losses_m, losses_r = [], []
    rng_t = random.Random(7)
    for step in range(steps):
        mem_batch = [rng_t.choice(train_rows) for _ in range(n_mem)]
        rep_batch = [rng_t.choice(replay) for _ in range(n_rep)]
        # memory teacher batch (last token KL)
        maxlen = max(len(r["ids"]) for r in mem_batch)
        xm = torch.zeros(len(mem_batch), maxlen, dtype=torch.long)
        lens = []
        te = []
        for i, r in enumerate(mem_batch):
            ids = r["ids"]
            xm[i, :len(ids)] = torch.tensor(ids, dtype=torch.long)
            lens.append(len(ids))
            te.append(r["teacher"])
        xm = xm.to(dev)
        # replay batch (full-sequence LM CE)
        Lr = max(len(s) for s in rep_batch) - 1
        xr = torch.zeros(len(rep_batch), Lr, dtype=torch.long)
        yr = torch.zeros(len(rep_batch), Lr, dtype=torch.long)
        for i, s in enumerate(rep_batch):
            xr[i, :len(s) - 1] = torch.tensor(s[:-1], dtype=torch.long)
            yr[i, :len(s) - 1] = torch.tensor(s[1:], dtype=torch.long)
        xr = xr.to(dev)
        yr = yr.to(dev)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16,
                            enabled=(dev.type == "cuda")):
            lm, _, _ = student(xm)
            lr_, _, _ = student(xr)
        last = torch.stack([lm[i, lens[i] - 1].float() for i in range(len(mem_batch))])
        logp = F.log_softmax(last, dim=-1)
        teacher = torch.stack(te).to(dev).float()
        loss_m = F.kl_div(logp, teacher, reduction="batchmean")
        loss_r = F.cross_entropy(lr_.reshape(-1, lr_.size(-1)), yr.reshape(-1),
                                 ignore_index=0)
        anchor = sum((p.float() ** 2).mean() for p in lora_params)
        loss = loss_m + loss_r + 1e-3 * anchor
        loss.backward()
        torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
        opt.step()
        losses_m.append(float(loss_m.detach()))
        losses_r.append(float(loss_r.detach()))
        if (step + 1) % 20 == 0:
            print(f"[distill2] step {step+1}/{steps} kl={np.mean(losses_m[-20:]):.3f} "
                  f"replay={np.mean(losses_r[-20:]):.3f} elapsed={time.time()-t0:.1f}s", flush=True)

    val_after = eval_ids_own(student, val_ids, device=dev)
    val_delta = val_after["nll"] - val_before["nll"]
    accepted = bool(val_delta <= 0.02)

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

    mem_eval = [r for r in eval_rows if r["alpha"] > 0]
    ev_held = score_rows(eval_rows)
    ev_mem = score_rows(mem_eval)
    ev_train = score_rows(train_rows[:150])

    meta = {"stage": "memory_distill_v2", "rank": 8, "alpha": 16.0, "steps": steps,
            "lr": 1e-4, "replay_frac": 0.5, "val_delta_nll": float(val_delta),
            "accepted": accepted, "train_rows": len(train_rows)}
    saved = None
    if accepted:
        saved = save_lora_own(student, str(LORA_OUT), meta=meta)
    res = {
        "train_prompts": len(train_prompts), "teacher_rows": len(train_rows),
        "eval_prompts": len(eval_prompts), "steps": steps, "batch": n_mem + n_rep,
        "lora_params": int(sum(p.numel() for p in lora_params)),
        "val_before": val_before, "val_after": val_after,
        "val_delta_nll": round(float(val_delta), 4), "accepted": accepted,
        "kl_first": round(losses_m[0], 4), "kl_last": round(float(np.mean(losses_m[-20:])), 4),
        "replay_first": round(losses_r[0], 4), "replay_last": round(float(np.mean(losses_r[-20:])), 4),
        "eval_heldout": ev_held, "eval_teacher_active": ev_mem,
        "eval_train_rows": ev_train, "lora_saved": saved,
        "elapsed_s": round(time.time() - t0, 1), "errors": [],
    }
    OUT.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("[distill2]", json.dumps({k: res[k] for k in (
        "val_delta_nll", "accepted", "kl_last", "replay_last",
        "eval_heldout", "eval_teacher_active", "elapsed_s")}), flush=True)


if __name__ == "__main__":
    main()
