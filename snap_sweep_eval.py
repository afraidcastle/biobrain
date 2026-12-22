"""snap_sweep_eval.py — sweep calibrated snap-threshold percentiles (mixed)."""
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
from selective_attention_eval import build_dataset
from cortisol_heldout_eval import example_assoc
from calibrated_snap_eval import run

OUT = ROOT / "council/runs/2026-12-22_root_x10/snap_sweep_results.json"
SPAN = ROOT / "cortex_v2/span_memory_16k_x10.pt"
LORA = ROOT / "runs/metal_16k/selective_attention_supp_lora.pt"
SUPP = ROOT / "runs/metal_16k/selective_attention_supp_suppressor.pt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pcts", default="50,70,75")
    ap.add_argument("--mode", default="mixed")
    args = ap.parse_args()
    pcts = [float(x) for x in args.pcts.split(",") if x.strip()]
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
    if OUT.exists():
        try:
            out = json.loads(OUT.read_text(encoding="utf-8"))
        except Exception:
            out = {}
    for pct in pcts:
        thr = float(np.percentile(assoc_train, pct))
        out[str(int(pct))] = {"threshold": round(thr, 4)}
        for name, rows in (("indist", test_ind), ("paraphrase", test_para)):
            res = run(rows, args.mode, thr, emb_norm, model, sup, dev)
            out[str(int(pct))][name] = {k: res[k] for k in (
                "accuracy", "nll", "daydream_frac", "mean_focus_gain", "snaps",
                "snap_accuracy", "mean_stress", "end_stress")}
            print(f"[sweep pct={pct:.0f} thr={thr:.4f}] {name} "
                  f"acc={res['accuracy']} nll={res['nll']} daydream={res['daydream_frac']} "
                  f"snaps={res['snaps']} snap_acc={res['snap_accuracy']} "
                  f"mean_gain={res['mean_focus_gain']} stress_end={res['end_stress']}", flush=True)
    out["meta"] = {"mode": args.mode, "pcts": pcts,
                   "baseline_fixed": {"indist": {"accuracy": 0.4583, "nll": 2.3194},
                                      "paraphrase": {"accuracy": 0.3021, "nll": 3.7300}},
                   "elapsed_s": round(time.time() - t0, 1)}
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("[sweep] wrote", OUT, "elapsed", out["meta"]["elapsed_s"], flush=True)


if __name__ == "__main__":
    main()
