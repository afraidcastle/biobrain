"""hysteresis_eval.py — test reorienting-cost hysteresis on heldout task + cue diagnostic."""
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

OUT = ROOT / "council/runs/2026-12-22_root_x10/hysteresis_results.json"
SPAN = ROOT / "cortex_v2/span_memory_16k_x10.pt"
LORA = ROOT / "runs/metal_16k/selective_attention_supp_lora.pt"
SUPP = ROOT / "runs/metal_16k/selective_attention_supp_suppressor.pt"


def run_h(rows, snap_thr, reorient_cost, reorient_required, emb_norm, model, sup, dev,
          hysteresis_stress_threshold=0.0, hysteresis_dopamine_threshold=10.0):
    mm = MixedNeuromod(dopamine=DopamineSystem(tonic=0.55),
                       cortisol=CortisolSystem(baseline=0.15, accuracy_threshold=0.60, window=20))
    hp = HypnagogicPivot([1.0] + [0.0] * 511, low_focus=0.30,
                         snap_threshold=float(snap_thr), max_daydream=10,
                         daydream_relax=0.55, snap_focus_gain=1.6,
                         min_focus_steps=3, reorient_cost=reorient_cost,
                         reorient_required=reorient_required,
                         hysteresis_stress_threshold=hysteresis_stress_threshold,
                         hysteresis_dopamine_threshold=hysteresis_dopamine_threshold)
    accs, nlls, gains, states, snaps, snap_acc = [], [], [], [], 0, []
    for r in rows:
        assoc = example_assoc(r, emb_norm)
        st = mm.state()
        rec = hp.step(st["effective_dopamine"], token_vec=None,
                      association=assoc, stress=st["daydream_stress"])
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
        states.append(rec["state"]); snaps += int(rec["snap"])
        if rec["snap"]:
            snap_acc.append(ok)
        mm.observe(accuracy=float(ok))
    n = max(len(rows), 1)
    return {
        "n": len(rows), "accuracy": round(sum(accs) / n, 4),
        "nll": round(float(np.mean(nlls)), 4),
        "mean_focus_gain": round(float(np.mean(gains)), 4),
        "daydream_frac": round(sum(1 for s in states if s == "daydream") / n, 4),
        "snaps": int(snaps),
        "snap_accuracy": round(sum(snap_acc) / len(snap_acc), 4) if snap_acc else None,
        "reorient_debt_end": hp.state_dict()["reorient_debt"],
    }


def cue_diagnostic(n_episodes=300, cue_len_values=(1, 2, 3), noise=0.25):
    rng = random.Random(123)
    out = {}
    for name, cost, req in (("no_hysteresis", 0.0, 1), ("hysteresis", 0.5, 2)):
        out[name] = {}
        for L in cue_len_values:
            snapped = 0; lat = []
            for _ in range(n_episodes):
                hp = HypnagogicPivot([1.0, 0.0, 0.0], low_focus=0.30, snap_threshold=0.65,
                                     max_daydream=20, daydream_relax=0.55,
                                     reorient_cost=cost, reorient_required=req)
                hp.step(0.1, [0.0, 1.0, 0.0],
                        association=noise)  # enter daydream
                for t in range(20):
                    a = 0.9 if t < L else noise
                    rec = hp.step(0.1, token_vec=None, association=a)
                    if rec["snap"]:
                        snapped += 1; lat.append(t + 1); break
            out[name][str(L)] = {
                "snap_rate": round(snapped / n_episodes, 4),
                "mean_latency": round(float(np.mean(lat)), 2) if lat else None,
            }
    return out


def main():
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
    snap_thr = float(np.percentile(assoc_train, 50))
    out = {"snap_threshold_pct50": round(snap_thr, 4),
           "cue_diagnostic": cue_diagnostic(), "heldout": {}}
    for cname, cost, req, sthr, dthr in (
            ("no_hysteresis", 0.0, 1, 0.0, 10.0),
            ("hysteresis", 0.5, 2, 0.0, 10.0),
            ("gated_hysteresis", 0.5, 2, 0.5, 0.35)):
        out["heldout"][cname] = {}
        for name, rows in (("indist", test_ind), ("paraphrase", test_para)):
            res = run_h(rows, snap_thr, cost, req, emb_norm, model, sup, dev,
                        hysteresis_stress_threshold=sthr,
                        hysteresis_dopamine_threshold=dthr)
            out["heldout"][cname][name] = res
            print(f"[hyst] {cname} {name} {json.dumps(res)}", flush=True)
    out["elapsed_s"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("[hyst] cue", json.dumps(out["cue_diagnostic"]), flush=True)
    print("[hyst] wrote", OUT, "elapsed", out["elapsed_s"], flush=True)


if __name__ == "__main__":
    main()
