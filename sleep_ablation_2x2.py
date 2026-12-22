"""sleep_ablation_2x2.py — isolate the affect-gating gain: lr x old_ratio grid.

From P7: 'uneasy' gate (lr 2.4e-4, old_ratio .41) beat 'calm' (1.6e-4, .25).
Here a full 2x2 on books 102 (new) / 101 (old), 80 LoRA steps, uniform crops, seed 0:
  lr in {1.6e-4, 2.4e-4}  x  old_ratio in {0.25, 0.41}
Reports new/old NLL deltas, top-1 pt, main effects and interaction.
"""
import json
import time
from pathlib import Path

import torch

from pretrained_brain import raw_documents
from lora_sleep import add_lora, lora_modules, snapshot_lora, restore_lora, eval_ids_nll
from bio_probe_sleep import make_train

OUT = Path("sleep_ablation_2x2.json")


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
    print(f"[base] new {base_new['top1']*100:.2f}% nll {base_new['nll']:.4f} | old {base_old['top1']*100:.2f}% nll {base_old['nll']:.4f}")

    add_lora(model, rank=8, alpha=16.0)
    for p in model.parameters():
        p.requires_grad_(False)
    for _, m in lora_modules(model):
        m.A.requires_grad_(True); m.B.requires_grad_(True)
    snap = snapshot_lora(model)

    args = {"steps": 80, "batch": 4, "ctx": 256, "anchor": 1e-3}
    starts = list(range(0, len(new_read) - args["ctx"] - 2))
    out = {"base": {"new": base_new, "old": base_old},
           "grid": {}, "previous_uniform_2e-4_0.25": {"d_new_nll": -0.2574, "d_old_nll": -0.4271,
                                                     "new_top1_pt": 2.59, "old_top1_pt": 1.00}}
    lrs = [1.6e-4, 2.4e-4]
    olds = [0.25, 0.41]
    for lr in lrs:
        for old in olds:
            restore_lora(model, snap)
            st = make_train(model, new_read, old_read, starts, args, lr, old, 0)
            an = eval_ids_nll(model, new_test, device="cuda")
            ao = eval_ids_nll(model, old_test, device="cuda")
            key = f"lr{lr:.1e}_old{old}"
            rec = {"lr": lr, "old_ratio": old,
                   "d_new_nll": an["nll"] - base_new["nll"], "d_old_nll": ao["nll"] - base_old["nll"],
                   "new_top1_pt": (an["top1"] - base_new["top1"]) * 100,
                   "old_top1_pt": (ao["top1"] - base_old["top1"]) * 100,
                   "loss_first": st["first_loss"], "loss_last": st["last_loss"]}
            out["grid"][key] = rec
            print(f"[{key}] dNew {rec['d_new_nll']:+.4f} ({rec['new_top1_pt']:+.2f} pt) | "
                  f"dOld {rec['d_old_nll']:+.4f} ({rec['old_top1_pt']:+.2f} pt) | "
                  f"loss {st['first_loss']:.3f}->{st['last_loss']:.3f}")

    g = out["grid"]
    def col(lr, old, f):
        return g[f"lr{lr:.1e}_old{old}"][f]
    out["effects"] = {
        "lr_main_d_new": ((col(2.4e-4, .25, "d_new_nll") + col(2.4e-4, .41, "d_new_nll")) / 2
                          - (col(1.6e-4, .25, "d_new_nll") + col(1.6e-4, .41, "d_new_nll")) / 2),
        "lr_main_d_old": ((col(2.4e-4, .25, "d_old_nll") + col(2.4e-4, .41, "d_old_nll")) / 2
                          - (col(1.6e-4, .25, "d_old_nll") + col(1.6e-4, .41, "d_old_nll")) / 2),
        "old_main_d_new": ((col(1.6e-4, .41, "d_new_nll") + col(2.4e-4, .41, "d_new_nll")) / 2
                           - (col(1.6e-4, .25, "d_new_nll") + col(2.4e-4, .25, "d_new_nll")) / 2),
        "old_main_d_old": ((col(1.6e-4, .41, "d_old_nll") + col(2.4e-4, .41, "d_old_nll")) / 2
                           - (col(1.6e-4, .25, "d_old_nll") + col(2.4e-4, .25, "d_old_nll")) / 2),
    }
    out["effects"]["interaction_d_new"] = (
        col(2.4e-4, .41, "d_new_nll") - col(2.4e-4, .25, "d_new_nll")
        - col(1.6e-4, .41, "d_new_nll") + col(1.6e-4, .25, "d_new_nll"))
    out["seconds"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(out, indent=1))
    print("[effects] " + " ".join(f"{k}={v:+.4f}" for k, v in out["effects"].items()))
    print(f"[done] {OUT} ({out['seconds']}s)")


if __name__ == "__main__":
    main()
