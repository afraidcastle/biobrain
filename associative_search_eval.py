"""associative_search_eval.py — associative memory search on heldout docs.

Longer 100-token note windows; score aggregation chosen on train-doc
calibration episodes; snap threshold calibrated from calibration negative
scores; then heldout transient vs sustained search under no-hysteresis vs
reorienting-cost hysteresis.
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

from span_store import SpanStore
from train_cortex import load_checkpoint
from subject_head import LocalSubjectRelevanceHead
from hypnagogic import HypnagogicPivot

OUT = ROOT / "council/runs/2026-12-22_root_x10/associative_search_results.json"
SPAN = ROOT / "cortex_v2/span_memory_16k_x10.pt"
HEAD = ROOT / "runs/metal_16k/subject_relevance_head.pt"
WIN = 100


def auc_score(scores, labels):
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return None
    wins = sum(1.0 if a > b else (0.5 if a == b else 0.0) for a in pos for b in neg)
    return wins / (len(pos) * len(neg))


def main():
    t0 = time.time()
    span = SpanStore.load(SPAN)
    rng = random.Random(20261229)
    docs = list(span.doc_ids); rng.shuffle(docs)
    heldout = docs[32:]
    calib_docs = docs[:12]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ck = load_checkpoint(str(ROOT / "runs/abl_16k_fullkv_gelu_full/best.pt"), device=dev)
    ck.pop("optimizer", None); ck.pop("eval", None); ck.clear(); gc.collect()
    model.eval()
    hck = torch.load(str(HEAD), map_location=dev, weights_only=False)
    head = LocalSubjectRelevanceHead(kernel=int(hck.get("kernel", 16))).to(dev)
    head.load_state_dict(hck["state_dict"])
    head.eval()

    with torch.inference_mode():
        def hidden(tokens):
            h, _ = model.hidden_logits(tokens)
            return F.normalize(h.float().cpu(), dim=-1)

    def build_episodes(dlist, eps_per_doc):
        eps = []
        for d in dlist:
            arr = [int(x) for x in span.tokens[d]]
            for _ in range(eps_per_doc):
                s0 = rng.randrange(0, max(1, len(arr) - 40))
                hs = hidden(arr[s0:s0 + 32])
                s_vec = F.normalize(hs.mean(0, keepdim=True), dim=-1)[0]
                pos_ws = []
                for _p in range(2):
                    s1 = rng.randrange(0, max(1, len(arr) - WIN - 5))
                    pos_ws.append(arr[s1:s1 + WIN])
                neg_ws = []
                while len(neg_ws) < 8:
                    other = rng.choice([x for x in span.doc_ids if x != d])
                    oa = [int(x) for x in span.tokens[other]]
                    o0 = rng.randrange(0, max(1, len(oa) - WIN - 5))
                    neg_ws.append(oa[o0:o0 + WIN])
                items = []
                for w, y in [(w, 1) for w in pos_ws] + [(w, 0) for w in neg_ws]:
                    hw = hidden(w)
                    with torch.inference_mode():
                        probs = head.probability(hw.to(dev), s_vec.to(dev)).cpu()
                    probs_s, _ = torch.sort(probs, descending=True)
                    topn = max(1, int(0.10 * len(probs)))
                    items.append({
                        "label": y,
                        "mean": float(probs.mean()),
                        "top10": float(probs_s[:topn].mean()),
                        "max": float(probs_s[0]),
                    })
                eps.append({"doc": int(d), "items": items})
        return eps

    calib_eps = build_episodes(calib_docs, 1)
    test_eps = build_episodes(heldout, 3)
    print(f"[assoc] episodes calib={len(calib_eps)} test={len(test_eps)} built elapsed={time.time()-t0:.1f}s", flush=True)
    variants = ("mean", "top10", "max")
    calib_labels = [it["label"] for ep in calib_eps for it in ep["items"]]
    test_labels = [it["label"] for ep in test_eps for it in ep["items"]]
    aucs = {}
    for v in variants:
        cal_s = [it[v] for ep in calib_eps for it in ep["items"]]
        test_s = [it[v] for ep in test_eps for it in ep["items"]]
        aucs[v] = {"calib_auc": round(auc_score(cal_s, calib_labels), 4),
                   "test_auc": round(auc_score(test_s, test_labels), 4),
                   "calib_pos_mean": round(float(np.mean([it[v] for ep in calib_eps for it in ep["items"] if it["label"] == 1])), 4),
                   "calib_neg_mean": round(float(np.mean([it[v] for ep in calib_eps for it in ep["items"] if it["label"] == 0])), 4)}
    best_v = max(variants, key=lambda v: aucs[v]["calib_auc"])
    neg_scores = [it[best_v] for ep in calib_eps for it in ep["items"] if it["label"] == 0]
    snap_thr = float(np.percentile(neg_scores, 85))
    print(f"[assoc] variants={json.dumps(aucs)} best={best_v} snap_thr={snap_thr:.4f}", flush=True)

    def simulate(arrangement, cost, required, stress_val=0.0, sthr=0.0, dthr=10.0):
        results = []
        for ep in test_eps:
            items = [{"score": it[best_v], "label": it["label"]} for it in ep["items"]]
            pos = [it for it in items if it["label"] == 1]
            neg = [it for it in items if it["label"] == 0]
            if arrangement == "sustained":
                seq = neg[:4] + pos + neg[4:]
            else:
                seq = neg[:2] + [pos[0]] + neg[2:5] + [pos[1]] + neg[5:]
            hp = HypnagogicPivot([1.0] + [0.0] * 31, low_focus=0.30,
                                 snap_threshold=snap_thr, max_daydream=20,
                                 daydream_relax=0.55, snap_focus_gain=1.6,
                                 min_focus_steps=3, reorient_cost=cost,
                                 reorient_required=required,
                                 hysteresis_stress_threshold=sthr,
                                 hysteresis_dopamine_threshold=dthr)
            hp.step(0.1, token_vec=None, association=0.01, stress=stress_val)
            first = None
            for i, it in enumerate(seq):
                rec = hp.step(0.1, token_vec=None, association=it["score"],
                              stress=stress_val)
                if rec["snap"]:
                    first = {"index": i + 1, "label": it["label"]}
                    break
            results.append({"doc": ep["doc"], "first_snap": first, "n_items": len(seq)})
        snapped = [r for r in results if r["first_snap"]]
        hits = [r for r in snapped if r["first_snap"]["label"] == 1]
        misses = [r for r in snapped if r["first_snap"]["label"] == 0]
        return {
            "episodes": len(results),
            "snap_rate": round(len(snapped) / max(len(results), 1), 4),
            "first_snap_success": round(len(hits) / max(len(results), 1), 4),
            "false_alert_rate": round(len(misses) / max(len(results), 1), 4),
            "no_snap_rate": round((len(results) - len(snapped)) / max(len(results), 1), 4),
            "precision": round(len(hits) / max(len(snapped), 1), 4),
            "mean_latency": round(float(np.mean([r["first_snap"]["index"] for r in snapped])), 2)
            if snapped else None,
        }

    out = {"heldout_docs": [int(x) for x in heldout],
           "calib_docs": [int(x) for x in calib_docs],
           "window": WIN, "aucs": aucs, "best_variant": best_v,
           "snap_threshold": round(snap_thr, 4), "results": {}}
    configs = (("no_hysteresis", 0.0, 1, 0.0, 0.0, 10.0),
               ("req2_only", 0.0, 2, 0.0, 0.0, 10.0),
               ("gated_normal", 0.0, 2, 0.1, 0.5, 0.35),
               ("gated_stressed", 0.0, 2, 0.9, 0.5, 0.35),
               ("hysteresis_soft2", 0.03, 2, 0.0, 0.0, 10.0),
               ("hysteresis_cost_soft", 0.05, 1, 0.0, 0.0, 10.0),
               ("hysteresis_mild", 0.10, 2, 0.0, 0.0, 10.0),
               ("hysteresis_full", 0.25, 2, 0.0, 0.0, 10.0))
    for arr in ("transient", "sustained"):
        out["results"][arr] = {}
        for cname, cost, req, stress_val, sthr, dthr in configs:
            res = simulate(arr, cost, req, stress_val, sthr, dthr)
            out["results"][arr][cname] = res
            print(f"[assoc] {arr} {cname} {json.dumps(res)}", flush=True)
    out["elapsed_s"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("[assoc] wrote", OUT, "elapsed", out["elapsed_s"], flush=True)


if __name__ == "__main__":
    main()
