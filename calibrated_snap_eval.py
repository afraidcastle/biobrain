"""calibrated_snap_eval.py — heldout test with calibrated snap threshold.

Association threshold is calibrated as a percentile of the association scores
on the training split (label-free w.r.t. heldout docs), so snaps can fire.
Runs cortisol-only and mixed cortisol+dopamine controllers on heldout tasks.
"""
from __future__ import annotations

import argparse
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
from dopamine import DopamineSystem
from cortisol import CortisolSystem
from mixed_neuromod import MixedNeuromod
from hypnagogic import HypnagogicPivot
from selective_attention_eval import build_dataset
from cortisol_heldout_eval import example_assoc

OUT = ROOT / "council/runs/2026-12-22_root_x10/calibrated_snap_results.json"
SPAN = ROOT / "cortex_v2/span_memory_16k_x10.pt"
LORA = ROOT / "runs/metal_16k/selective_attention_supp_lora.pt"
SUPP = ROOT / "runs/metal_16k/selective_attention_supp_suppressor.pt"


def run(rows, mode, snap_thr, emb_norm, model, sup, dev):
    cortisol = CortisolSystem(baseline=0.15, accuracy_threshold=0.60, window=20)
    mm = MixedNeuromod(dopamine=DopamineSystem(tonic=0.55), cortisol=cortisol) \
        if mode == "mixed" else None
    hp = HypnagogicPivot([1.0] + [0.0] * 511, low_focus=0.30,
                         snap_threshold=float(snap_thr), max_daydream=10,
                         daydream_relax=0.55, snap_focus_gain=1.6,
                         min_focus_steps=3)
    accs, nlls, gains, states, snaps, stresses = [], [], [], [], [], []
    snap_accs, nonsnap_accs = [], []
    for r in rows:
        assoc = example_assoc(r, emb_norm)
        if mode == "mixed":
            st = mm.state()
            rec = hp.step(st["effective_dopamine"], token_vec=None,
                          association=assoc, stress=st["daydream_stress"])
            stress = st["daydream_stress"]
        else:
            stress = cortisol.level
            rec = hp.step(0.32, token_vec=None, association=assoc, stress=stress)
        gain = rec["focus_gain"]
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
        stresses.append(float(stress))
        if rec["snap"]:
            snap_accs.append(ok)
        else:
            nonsnap_accs.append(ok)
        if mode == "mixed":
            mm.observe(accuracy=float(ok))
        else:
            cortisol.observe(float(ok))
    n = max(len(rows), 1)
    return {
        "n": len(rows), "mode": mode, "snap_threshold": round(float(snap_thr), 4),
        "accuracy": round(sum(accs) / n, 4),
        "nll": round(float(np.mean(nlls)), 4),
        "mean_focus_gain": round(float(np.mean(gains)), 4),
        "daydream_frac": round(sum(1 for s in states if s == "daydream") / n, 4),
        "snaps": int(sum(snaps)),
        "snap_accuracy": round(sum(snap_accs) / max(len(snap_accs), 1), 4) if snap_accs else None,
        "nonsnap_accuracy": round(sum(nonsnap_accs) / max(len(nonsnap_accs), 1), 4) if nonsnap_accs else None,
        "mean_stress": round(float(np.mean(stresses)), 4),
        "max_stress": round(float(np.max(stresses)), 4),
        "end_stress": round(float(stresses[-1]), 4),
        "first_half_acc": round(sum(accs[:n // 2]) / max(n // 2, 1), 4),
        "second_half_acc": round(sum(accs[n // 2:]) / max(n - n // 2, 1), 4),
        "hp_state": hp.state_dict(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pct", type=float, default=85.0)
    args = ap.parse_args()
    t0 = time.time()
    span = SpanStore.load(SPAN)
    train, test_ind, test_para = build_dataset(span)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ck = load_checkpoint(str(ROOT / "runs/abl_16k_fullkv_gelu_full/best.pt"), device=dev)
    ck.pop("optimizer", None); ck.pop("eval", None); ck.clear(); gc.collect()
    model.eval()
    load_lora_own(model, str(LORA))
    sup = DistractorSuppressor(model.cfg["d_model"]).to(dev)
    sck = torch.load(str(SUPP), map_location=dev, weights_only=False)
    sup.load_state_dict(sck["state_dict"])
    model.suppressor = sup
    with torch.inference_mode():
        emb_norm = F.normalize(model.tok_emb.weight.detach().float().cpu(), dim=-1)
    assoc_train = [example_assoc(r, emb_norm) for r in train]
    snap_thr = float(np.percentile(assoc_train, args.pct))
    qs = {str(q): round(float(np.percentile(assoc_train, q)), 4) for q in (50, 75, 85, 90, 95)}
    print(f"[cal-snap] train assoc quantiles={qs} pct={args.pct} -> snap_thr={snap_thr:.4f}", flush=True)
    out = {"pct": args.pct, "snap_threshold": round(snap_thr, 4),
           "train_assoc_quantiles": qs, "results": {}}
    for name, rows in (("indist", test_ind), ("paraphrase", test_para)):
        out["results"][name] = {}
        for mode in ("cortisol", "mixed"):
            res = run(rows, mode, snap_thr, emb_norm, model, sup, dev)
            out["results"][name][mode] = res
            print(f"[cal-snap] {name} {mode} {json.dumps({k: res[k] for k in ('accuracy','nll','daydream_frac','mean_focus_gain','snaps','snap_accuracy','mean_stress','end_stress')})}", flush=True)
    out["elapsed_s"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("[cal-snap] wrote", OUT, "elapsed", out["elapsed_s"], flush=True)


if __name__ == "__main__":
    main()
