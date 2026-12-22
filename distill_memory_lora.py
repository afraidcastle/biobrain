"""distill_memory_lora.py — episodic->cortical consolidation prototype.

Teacher = current cortex + learned bridge + 10x biological memory (memory-augmented
next-token distribution).  Student = same cortex with a fresh rank-8 LoRA adapter
(NO memory at inference).  Trains the adapter to mimic the memory-augmented teacher
on stored prompts, with a held-out val retention guard.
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

from metal_stack import MetalStack
from bridge_readout import extract_bridge_features, mix_probs, nll_of
from train_cortex import load_checkpoint
from sleep_cortex import add_lora_own, save_lora_own, eval_ids_own, lora_modules

OUT = ROOT / "council/runs/2026-12-22_root_x10/memory_distill_results.json"
LORA_OUT = ROOT / "runs/metal_16k/memory_distill_lora.pt"
TOK = ROOT / "corpus_v2/bpe_16k.json"


def make_prompts(span, rng, n_per_doc=4, seed_offset=0):
    out = []
    for d in span.doc_ids:
        arr = span.tokens[d]
        blocks = list(range(0, len(arr) - 256, 256))
        rng.shuffle(blocks)
        for s in blocks[:n_per_doc]:
            L = rng.choice([32, 64, 96, 128, 160])
            if s + L + 1 >= len(arr):
                continue
            out.append(([int(x) for x in arr[s:s + L]], int(arr[s + L]), d))
        for _ in range(1):
            p = rng.randrange(100, len(arr) - 200) | 1
            L = rng.choice([48, 64, 96])
            out.append(([int(x) for x in arr[p - L:p]], int(arr[p]), d))
    return out


def teacher_examples(st, prompts):
    rows = []
    bg = st.bridge_gate
    for ids, gold, d in prompts:
        f, payload = extract_bridge_features(st.cortex, st.brain, ids, return_payload=True)
        base_p = payload["base_p"]
        mem_p = payload["mem_p"]
        if bg is not None:
            prob = float(bg.predict_proba(f)[0])
            gate_ok = bool(payload.get("gate_ok", False))
            use = bool(prob >= float(bg.threshold) and gate_ok)
            alpha = float(bg.alpha_max * prob) if use else 0.0
        else:
            alpha = 0.4 if payload.get("gate_ok", False) else 0.0
        teacher = mix_probs(base_p, mem_p, alpha)
        rows.append({
            "ids": ids, "gold": int(gold), "doc": int(d), "alpha": float(alpha),
            "teacher": teacher.clamp_min(1e-12), "base_top1": int(base_p.argmax()),
            "mem_top1": int(mem_p.argmax()), "teacher_top1": int(teacher.argmax()),
        })
    return rows


def main():
    t0 = time.time()
    rng = random.Random(424242)
    st = MetalStack(use_router=False)
    st.cortex.set_expert("sleep")
    span = st.brain.span_memory
    train_prompts = make_prompts(span, rng, n_per_doc=4)
    eval_prompts = make_prompts(span, random.Random(99991), n_per_doc=2)
    print(f"[distill] prompts train={len(train_prompts)} eval={len(eval_prompts)}", flush=True)
    train_rows = [r for r in teacher_examples(st, train_prompts) if r["alpha"] > 0]
    eval_rows = teacher_examples(st, eval_prompts)
    print(f"[distill] teacher rows train={len(train_rows)} eval={len(eval_rows)} "
          f"train_used_frac={len(train_rows)/max(len(train_prompts),1):.3f} elapsed={time.time()-t0:.1f}s", flush=True)
    val_txt = (ROOT / "corpus_v2/val.txt").read_text(encoding="utf-8", errors="ignore")[:120000]
    tok = st.cortex.tok
    val_ids = tok.encode(val_txt, add_special_tokens=False).ids[:20000]
    del st
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # student model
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
    print(f"[distill] student lora params={sum(p.numel() for p in lora_params)}", flush=True)
    val_before = eval_ids_own(student, val_ids, device=dev)
    print(f"[distill] val_before nll={val_before['nll']:.4f} top1={val_before['top1']:.4f}", flush=True)

    opt = torch.optim.AdamW(lora_params, lr=3e-4, weight_decay=0.0)
    rng_t = random.Random(7)
    steps = 40
    batch_size = 4
    losses = []
    for step in range(steps):
        batch = [rng_t.choice(train_rows) for _ in range(batch_size)]
        maxlen = max(len(r["ids"]) for r in batch)
        x = torch.zeros(len(batch), maxlen, dtype=torch.long)
        lens = []
        te = []
        for i, r in enumerate(batch):
            ids = r["ids"]
            x[i, :len(ids)] = torch.tensor(ids, dtype=torch.long)
            lens.append(len(ids))
            te.append(r["teacher"])
        x = x.to(dev)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=dev.type,
                            dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            logits, _, _ = student(x)
        last = torch.stack([logits[i, lens[i] - 1].float() for i in range(len(batch))])
        logp = F.log_softmax(last, dim=-1)
        teacher = torch.stack(te).to(dev).float()
        loss = F.kl_div(logp, teacher, reduction="batchmean")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
        opt.step()
        losses.append(float(loss.detach()))
        if (step + 1) % 10 == 0:
            print(f"[distill] step {step+1}/{steps} loss={np.mean(losses[-10:]):.4f} elapsed={time.time()-t0:.1f}s", flush=True)

    val_after = eval_ids_own(student, val_ids, device=dev)
    val_delta = val_after["nll"] - val_before["nll"]
    accepted = bool(val_delta <= 0.02)

    # evaluation on heldout stored prompts
    def eval_rows_student(rows):
        c = base_ok = tch_ok = stu_ok = 0
        for r in rows:
            ids = r["ids"]
            with torch.inference_mode():
                x = torch.tensor(ids, dtype=torch.long, device=dev).unsqueeze(0)
                with torch.autocast(device_type=dev.type,
                                    dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                    lg, _, _ = student(x)
                pred = int(lg[0, -1].float().argmax())
            c += 1
            base_ok += int(r["base_top1"] == r["gold"])
            tch_ok += int(r["teacher_top1"] == r["gold"])
            stu_ok += int(pred == r["gold"])
        return {"n": c, "base_top1": base_ok / max(c, 1),
                "teacher_memory_top1": tch_ok / max(c, 1),
                "distilled_no_memory_top1": stu_ok / max(c, 1)}

    ev_train = eval_rows_student(train_rows[:120])
    ev_held = eval_rows_student(eval_rows)

    meta = {"stage": "memory_distill", "rank": 8, "alpha": 16.0,
            "steps": steps, "batch": batch_size, "lr": 3e-4,
            "val_delta_nll": float(val_delta), "accepted": accepted,
            "train_rows": len(train_rows), "eval_rows": len(eval_rows),
            "elapsed_s": round(time.time() - t0, 1)}
    saved = None
    if accepted:
        saved = save_lora_own(student, str(LORA_OUT), meta=meta)
    res = {
        "train_prompts": len(train_prompts), "train_rows_used": len(train_rows),
        "eval_prompts": len(eval_prompts), "steps": steps, "batch": batch_size,
        "lora_params": int(sum(p.numel() for p in lora_params)),
        "val_before": val_before, "val_after": val_after,
        "val_delta_nll": round(float(val_delta), 4), "accepted": accepted,
        "loss_first": round(losses[0], 4), "loss_last": round(float(np.mean(losses[-10:])), 4),
        "eval_train_prompts": ev_train, "eval_heldout_prompts": ev_held,
        "lora_saved": saved, "elapsed_s": round(time.time() - t0, 1),
        "errors": [],
    }
    OUT.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("[distill]", json.dumps({k: res[k] for k in (
        "val_delta_nll", "accepted", "loss_first", "loss_last",
        "eval_heldout_prompts", "elapsed_s")}), flush=True)
    print("[distill] wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
