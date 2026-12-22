"""Train and evaluate the memory bridge gate on real 10x biological memory."""
from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(r"C:\Users\User\OneDrive\Desktop\Experiment")
sys.path.insert(0, str(ROOT))

from metal_stack import MetalStack
from bridge_readout import (BridgeGate, FEATURE_NAMES, extract_bridge_features,
                            mix_probs, nll_of)

OUT = ROOT / "council/runs/2026-12-22_root_x10/memory_bridge_results.json"
GATE_OUT = ROOT / "runs/metal_16k/bridge_gate.pt"


def auc(scores, labels):
    pos = [s for s, y in zip(scores, labels) if y >= 0.5]
    neg = [s for s, y in zip(scores, labels) if y < 0.5]
    if not pos or not neg:
        return None
    return float(sum((a > b) + 0.5 * (a == b) for a in pos for b in neg) / (len(pos) * len(neg)))


def eval_policy(rows, decide_fn):
    out = {"n": len(rows), "nll": 0.0, "base_nll": 0.0, "acc": 0, "used": 0, "by_src": {}}
    for r in rows:
        alpha = float(decide_fn(r))
        p = mix_probs(r["base_p"], r["mem_p"], alpha)
        nll = nll_of(p, r["gold"])
        acc = int(int(p.argmax()) == r["gold"])
        used = alpha > 0
        out["nll"] += nll
        out["base_nll"] += r["base_nll"]
        out["acc"] += acc
        out["used"] += int(used)
        d = out["by_src"].setdefault(r["src"], {"n": 0, "nll": 0.0, "base_nll": 0.0,
                                                "acc": 0, "used": 0})
        d["n"] += 1
        d["nll"] += nll
        d["base_nll"] += r["base_nll"]
        d["acc"] += acc
        d["used"] += int(used)
    n = max(out["n"], 1)
    out["nll"] = round(out["nll"] / n, 4)
    out["base_nll"] = round(out["base_nll"] / n, 4)
    out["delta_nll"] = round(out["nll"] - out["base_nll"], 4)
    out["acc"] = round(out["acc"] / n, 4)
    out["used_rate"] = round(out["used"] / n, 4)
    for s, d in out["by_src"].items():
        dn = max(d["n"], 1)
        d["nll"] = round(d["nll"] / dn, 4)
        d["base_nll"] = round(d["base_nll"] / dn, 4)
        d["delta_nll"] = round(d["nll"] - d["base_nll"], 4)
        d["acc"] = round(d["acc"] / dn, 4)
        d["used_rate"] = round(d["used"] / dn, 4)
    return out


def main():
    t0 = time.time()
    st = MetalStack(use_router=False)
    st.cortex.set_expert("sleep")
    span = st.brain.span_memory
    rng = random.Random(20261222)
    examples = []
    if span is not None:
        for d in span.doc_ids:
            arr = span.tokens[d]
            blocks = list(range(0, len(arr) - 256, 256))
            rng.shuffle(blocks)
            for s in blocks[:4]:
                L = rng.choice([32, 64, 96, 128, 192, 240])
                if s + L + 1 >= len(arr):
                    continue
                examples.append(([int(x) for x in arr[s:s + L]], int(arr[s + L]), "stored_aligned"))
        for d in span.doc_ids:
            arr = span.tokens[d]
            for _ in range(2):
                s = rng.randrange(100, len(arr) - 300) | 1
                L = rng.choice([48, 64, 96])
                examples.append(([int(x) for x in arr[s - L:s]], int(arr[s]), "stored_midblock"))
    vp = ROOT / "corpus_v2/val.txt"
    if vp.exists():
        tok = st.cortex.tok
        vt = tok.encode(vp.read_text(encoding="utf-8", errors="ignore")[:250000],
                        add_special_tokens=False).ids
        for _ in range(120):
            p = rng.randrange(64, len(vt) - 2)
            L = rng.choice([48, 64, 96])
            examples.append(([int(x) for x in vt[p - L:p]], int(vt[p]), "val_unseen"))
    rng.shuffle(examples)

    rows = []
    for i, (ids, gold, src) in enumerate(examples):
        f, payload = extract_bridge_features(st.cortex, st.brain, ids, return_payload=True)
        base_p = payload["base_p"]
        mem_p = payload["mem_p"]
        bn = nll_of(base_p, gold)
        mem_nlls = {a: nll_of(mix_probs(base_p, mem_p, a), gold) for a in (0.2, 0.4, 0.6, 0.8)}
        best_a = min(mem_nlls, key=mem_nlls.get)
        best_nll = mem_nlls[best_a]
        helpful = 1.0 if (bn - best_nll) > 0.02 else 0.0
        rows.append({
            "features": f.tolist(), "src": src, "helpful": helpful,
            "base_nll": bn, "base_p": base_p, "mem_p": mem_p, "gold": int(gold),
            "gate_fire": bool(payload["gate_ok"]),
        })
        if (i + 1) % 60 == 0:
            print(f"[bridge] examples {i+1}/{len(examples)} elapsed={time.time()-t0:.1f}s", flush=True)

    by_src = {}
    for r in rows:
        by_src.setdefault(r["src"], []).append(r)
    train, test = [], []
    for src, rs in by_src.items():
        rng.shuffle(rs)
        n_tr = int(round(0.8 * len(rs)))
        train += rs[:n_tr]
        test += rs[n_tr:]
    rng.shuffle(train)
    rng.shuffle(test)
    Xtr = np.asarray([r["features"] for r in train], dtype=np.float32)
    ytr = np.asarray([r["helpful"] for r in train], dtype=np.float32)
    Xte = np.asarray([r["features"] for r in test], dtype=np.float32)
    yte = np.asarray([r["helpful"] for r in test], dtype=np.float32)
    gate = BridgeGate(input_dim=len(FEATURE_NAMES), hidden=24, threshold=0.5, alpha_max=0.8)
    gate.fit(Xtr, ytr, steps=400, lr=5e-3, seed=0)
    p_tr = gate.predict_proba(Xtr)
    best_thr, best_acc = 0.5, -1.0
    for thr in (0.25, 0.35, 0.45, 0.5, 0.6, 0.7):
        acc = float(np.mean((p_tr >= thr) == (ytr >= 0.5)))
        if acc > best_acc:
            best_acc, best_thr = acc, thr
    gate.threshold = float(best_thr)
    gate.meta = {"train_n": len(train), "test_n": len(test), "threshold": best_thr,
                 "alpha_max": gate.alpha_max}
    gate.save(GATE_OUT)
    p_te = gate.predict_proba(Xte)
    prob_by_row = {id(r): float(p) for r, p in zip(test, p_te)}

    policies = {
        "base": eval_policy(test, lambda r: 0.0),
        "fixed_alpha_0.4": eval_policy(test, lambda r: 0.4),
        "gate_v2_alpha_0.4": eval_policy(test, lambda r: 0.4 if r["gate_fire"] else 0.0),
        "bridge_adaptive": eval_policy(
            test, lambda r: (gate.alpha_max * prob_by_row[id(r)]
                             if prob_by_row[id(r)] >= gate.threshold else 0.0)),
        "bridge_0.4": eval_policy(
            test, lambda r: 0.4 if prob_by_row[id(r)] >= gate.threshold else 0.0),
        "bridge_and_gate_v2": eval_policy(
            test, lambda r: (gate.alpha_max * prob_by_row[id(r)]
                             if (prob_by_row[id(r)] >= gate.threshold and r["gate_fire"]) else 0.0)),
    }
    res = {
        "examples": len(rows), "train_n": len(train), "test_n": len(test),
        "by_src_count": {s: len(v) for s, v in by_src.items()},
        "helpful_rate": round(float(np.mean([r["helpful"] for r in rows])), 4),
        "bridge": {
            "feature_names": FEATURE_NAMES, "input_dim": len(FEATURE_NAMES),
            "hidden": gate.hidden, "threshold": gate.threshold, "alpha_max": gate.alpha_max,
            "train_acc": round(float(np.mean((p_tr >= gate.threshold) == (ytr >= 0.5))), 4),
            "test_acc": round(float(np.mean((p_te >= gate.threshold) == (yte >= 0.5))), 4),
            "test_auc": auc(list(p_te), list(yte)),
            "test_positive_rate": round(float(np.mean(p_te >= gate.threshold)), 4),
            "path": str(GATE_OUT.relative_to(ROOT)), "bytes": GATE_OUT.stat().st_size,
        },
        "policies": policies,
        "elapsed_s": round(time.time() - t0, 1),
        "errors": [],
    }
    OUT.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("[bridge] bridge", json.dumps(res["bridge"]), flush=True)
    for name, m in policies.items():
        print("[bridge] policy", name, {k: m[k] for k in ("nll", "delta_nll", "acc", "used_rate")},
              {s: (d["delta_nll"], d["acc"], d["used_rate"]) for s, d in m["by_src"].items()}, flush=True)
    print("[bridge] elapsed", res["elapsed_s"], flush=True)


if __name__ == "__main__":
    main()
