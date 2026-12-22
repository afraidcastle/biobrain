"""cortisol_heldout_eval.py — cortisol/daydream controller on heldout multi-note task.

Loads the trained selective-attention suppressor + LoRA checkpoint and runs
the heldout 4-note tasks under:
  baseline: fixed suppressor focus_gain = 1.0
  cortisol: stress from rolling accuracy boosts daydream (focus_gain=.55);
            high-association examples snap back (focus_gain=1.6)
The example-level focus gain changes real model predictions.
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(r"C:\Users\User\OneDrive\Desktop\Experiment")
sys.path.insert(0, str(ROOT))

from span_store import SpanStore
from train_cortex import load_checkpoint
from sleep_cortex import load_lora_own
from distractor_suppressor import DistractorSuppressor
from cortisol import CortisolSystem
from hypnagogic import HypnagogicPivot
from selective_attention_eval import build_dataset

OUT = ROOT / "council/runs/2026-12-22_root_x10/cortisol_heldout_results.json"
SPAN = ROOT / "cortex_v2/span_memory_16k_x10.pt"
LORA = ROOT / "runs/metal_16k/selective_attention_supp_lora.pt"
SUPP = ROOT / "runs/metal_16k/selective_attention_supp_suppressor.pt"


def example_assoc(row, emb_norm):
    ids = torch.tensor(row["ids"], dtype=torch.long)
    nm = torch.tensor(row["note_mask"], dtype=torch.bool)
    note_idx = ids[nm]
    q_idx = ids[~nm]
    if note_idx.numel() == 0 or q_idx.numel() == 0:
        return 0.0
    ne = emb_norm[note_idx]
    qe = emb_norm[q_idx]
    sim = (ne @ qe.T).max(dim=1).values
    return float(sim.mean())


def run(rows, baseline_fixed, emb_norm, model, sup, dev, max_n=None):
    if max_n is not None:
        rows = rows[:max_n]
    cortisol = CortisolSystem(baseline=0.15, accuracy_threshold=0.60, window=20)
    hp = HypnagogicPivot([1.0] + [0.0] * 511, low_focus=0.30, snap_threshold=0.80,
                         max_daydream=10, daydream_relax=0.55,
                         snap_focus_gain=1.6, min_focus_steps=3)
    accs, nlls, gains, states, snaps, stresses, assocs = [], [], [], [], [], [], []
    preds = []
    for r in rows:
        assoc = example_assoc(r, emb_norm)
        assocs.append(assoc)
        stress = 0.0 if baseline_fixed else cortisol.level
        rec = hp.step(0.32, token_vec=None, association=assoc, stress=stress)
        gain = 1.0 if baseline_fixed else rec["focus_gain"]
        sup.focus_gain = float(gain)
        x = torch.tensor(r["ids"], dtype=torch.long, device=dev).unsqueeze(0)
        nm = torch.tensor(r["note_mask"], dtype=torch.bool, device=dev).unsqueeze(0)
        with torch.inference_mode(), torch.autocast(
                device_type=dev.type, dtype=torch.bfloat16,
                enabled=(dev.type == "cuda")):
            lg, _, _ = model(x, note_mask=nm)
            logits = lg[0, -1].float()
            cand = logits[torch.tensor(r["candidates"], dtype=torch.long, device=dev)]
            p = int(cand.argmax())
            nll = float(F.cross_entropy(cand.unsqueeze(0),
                                        torch.tensor([r["answer"]], device=dev)))
        ok = int(p == r["answer"])
        accs.append(ok); nlls.append(nll); gains.append(gain)
        states.append(rec["state"]); snaps.append(int(rec["snap"]))
        stresses.append(float(stress)); preds.append(p)
        if not baseline_fixed:
            cortisol.observe(float(ok))
    n = max(len(rows), 1)
    res = {
        "n": len(rows),
        "accuracy": round(sum(accs) / n, 4),
        "nll": round(float(np.mean(nlls)), 4),
        "mean_focus_gain": round(float(np.mean(gains)), 4),
        "daydream_frac": round(sum(1 for s in states if s == "daydream") / n, 4),
        "snaps": int(sum(snaps)),
        "mean_stress": round(float(np.mean(stresses)), 4),
        "max_stress": round(float(np.max(stresses)), 4),
        "end_stress": round(float(stresses[-1]), 4),
        "mean_assoc": round(float(np.mean(assocs)), 4),
        "first_half_acc": round(sum(accs[:n // 2]) / max(n // 2, 1), 4),
        "second_half_acc": round(sum(accs[n // 2:]) / max(n - n // 2, 1), 4),
        "hp_state": hp.state_dict(),
    }
    return res


def main():
    t0 = time.time()
    span = SpanStore.load(SPAN)
    train, test_ind, test_para = build_dataset(span)
    print(f"[cort-held] test_ind={len(test_ind)} test_para={len(test_para)}", flush=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ck = load_checkpoint(str(ROOT / "runs/abl_16k_fullkv_gelu_full/best.pt"), device=dev)
    ck.pop("optimizer", None); ck.pop("eval", None); ck.clear(); gc.collect()
    model.eval()
    lora_meta = load_lora_own(model, str(LORA))
    sup = DistractorSuppressor(model.cfg["d_model"]).to(dev)
    sck = torch.load(str(SUPP), map_location=dev, weights_only=False)
    sup.load_state_dict(sck["state_dict"])
    model.suppressor = sup
    with torch.inference_mode():
        emb_norm = F.normalize(model.tok_emb.weight.detach().float().cpu(), dim=-1)
    print(f"[cort-held] loaded lora={str(lora_meta)[:120]} elapsed={time.time()-t0:.1f}s", flush=True)

    out = {}
    for name, rows in (("indist", test_ind), ("paraphrase", test_para)):
        base_fixed = run(rows, True, emb_norm, model, sup, dev)
        print(f"[cort-held] {name} baseline {json.dumps(base_fixed)}", flush=True)
        cort = run(rows, False, emb_norm, model, sup, dev)
        print(f"[cort-held] {name} cortisol {json.dumps(cort)}", flush=True)
        out[name] = {"baseline_fixed": base_fixed, "cortisol_daydream": cort}
    res = {"results": out, "elapsed_s": round(time.time() - t0, 1),
           "note": "real heldout multi-note 4-way task with trained suppressor+LoRA; example-level cortisol/daydream controller"}
    OUT.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("[cort-held] wrote", OUT, "elapsed", res["elapsed_s"], flush=True)


if __name__ == "__main__":
    main()
