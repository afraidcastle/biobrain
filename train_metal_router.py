"""Train the metal router (feature-only vs cortex-state hybrid) and save it."""
from __future__ import annotations

import json
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(r"C:\Users\User\OneDrive\Desktop\Experiment")
sys.path.insert(0, str(ROOT))

from metal_stack import MetalCortex, MetalRouter, numeric_features, FEATURE_DIM
from task_sft import make_example
from span_store import cortex_fingerprint

OUT = ROOT / "council/runs/2026-12-22_root_x10/metal_router_results.json"
ROUTER = ROOT / "runs/metal_16k/router.pt"


def build_data(n_train=500, n_test=150, seed=20261222):
    rng = random.Random(seed)
    train, test = [], []
    # tasks
    for _ in range(n_train):
        p, _ = make_example(rng, 0.2)
        train.append((p, 1))
    for _ in range(n_test):
        p, _ = make_example(rng, 0.2)
        test.append((p, 1))
    # prose sentences from val; include digit-bearing sentences as hard negatives
    val = (ROOT / "corpus_v2/val.txt").read_text(encoding="utf-8", errors="ignore")[:400000]
    sents = [re.sub(r"\s+", " ", s).strip()
             for s in re.split(r"(?<=[.!?])\s+", val.replace("\n", " "))]
    sents = [s for s in sents if 20 <= len(s) <= 240]
    rng.shuffle(sents)
    digit = [s for s in sents if re.search(r"\d", s)]
    normal = [s for s in sents if not re.search(r"\d", s)]
    half_tr = n_train // 2
    half_te = n_test // 2
    n_d_tr = min(half_tr, len(digit))
    train += [(s, 0) for s in digit[:n_d_tr]]
    train += [(s, 0) for s in normal[:n_train - n_d_tr]]
    n_d_te = min(half_te, len(digit[n_d_tr:]))
    test += [(s, 0) for s in digit[n_d_tr:n_d_tr + n_d_te]]
    test += [(s, 0) for s in normal[:n_test - n_d_te]]
    rng.shuffle(train)
    rng.shuffle(test)
    # a few hand-written hard prose/ambiguous prompts
    hard = [
        ("The bill was 12 dollars and the change was 3 dollars.", 0),
        ("In 1842, the committee met 7 times and produced 2 reports.", 0),
        ("The sort of thing that happens in a small town.", 0),
        ("What is the answer to the question on page 4?", 0),
        ("A box has 5 red balls and 7 blue balls. Answer:", 1),
        ("Sort these numbers from smallest to largest: 9, 2, 5", 1),
    ]
    train += hard[:4]
    test += hard[4:]
    return train, test


def main():
    t0 = time.time()
    train, test = build_data()
    cortex = MetalCortex(
        str(ROOT / "runs/abl_16k_fullkv_gelu_full/best.pt"),
        {"base": None,
         "sleep": str(ROOT / "runs/abl_16k_fullkv_gelu_full/sleep_lora.pt"),
         "task": str(ROOT / "runs/ret_lora64_replay_16k_gelu/star_lora.pt")})
    cortex.set_expert("base")

    def xfeat(prompts, with_hidden):
        rows = []
        for p in prompts:
            base = numeric_features(p)
            if with_hidden:
                ids = cortex.encode(str(p))
                hv = cortex.state_vector(ids)
                base = np.concatenate([base, hv]).astype(np.float32)
            rows.append(base)
        return np.stack(rows)

    tr_p = [p for p, _ in train]
    tr_y = [y for _, y in train]
    te_p = [p for p, _ in test]
    te_y = [y for _, y in test]
    Xtr_f = xfeat(tr_p, False)
    Xte_f = xfeat(te_p, False)
    t1 = time.time()
    Xtr_h = xfeat(tr_p, True)
    Xte_h = xfeat(te_p, True)
    feat_s = time.time() - t1

    rf = MetalRouter(input_dim=FEATURE_DIM, hidden=24).fit(Xtr_f, tr_y, steps=300, seed=0)
    pf = rf.predict_proba(Xte_f)
    acc_f = float(np.mean((pf >= 0.5).astype(int) == np.asarray(te_y)))
    rh = MetalRouter(input_dim=FEATURE_DIM + len(cortex.state_vector(cortex.encode("x"))),
                     hidden=32).fit(Xtr_h, tr_y, steps=300, seed=0)
    ph = rh.predict_proba(Xte_h)
    acc_h = float(np.mean((ph >= 0.5).astype(int) == np.asarray(te_y)))

    chosen = "hybrid" if acc_h >= acc_f else "feature"
    router = rh if chosen == "hybrid" else rf
    router.meta = {
        "chosen": chosen, "feature_acc": acc_f, "hybrid_acc": acc_h,
        "train_n": len(train), "test_n": len(test), "seed": 20261222,
    }
    router.save(ROUTER)

    # latency single prompt
    t2 = time.time()
    for _ in range(20):
        router.route(Xte_h[0] if chosen == "hybrid" else Xte_f[0])
    route_ms = (time.time() - t2) / 20 * 1000
    res = {
        "chosen": chosen, "feature_acc": acc_f, "hybrid_acc": acc_h,
        "feature_acc_hard": float(np.mean((pf[-2:] >= 0.5).astype(int) == np.asarray(te_y[-2:]))),
        "hybrid_acc_hard": float(np.mean((ph[-2:] >= 0.5).astype(int) == np.asarray(te_y[-2:]))),
        "train_n": len(train), "test_n": len(test),
        "feature_dim": int(router.input_dim), "hidden_dim": int(router.hidden),
        "hidden_extract_s": round(feat_s, 2),
        "route_ms": round(route_ms, 3),
        "router_path": str(ROUTER.relative_to(ROOT)),
        "router_bytes": ROUTER.stat().st_size,
        "elapsed_s": round(time.time() - t0, 1),
        "cortex_fingerprint": cortex_fingerprint(ROOT / "runs/abl_16k_fullkv_gelu_full/best.pt",
                                                 ROOT / "corpus_v2/bpe_16k.json"),
        "errors": [],
    }
    OUT.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("[metal_router]", json.dumps({k: res[k] for k in (
        "chosen", "feature_acc", "hybrid_acc", "feature_acc_hard", "hybrid_acc_hard",
        "feature_dim", "hidden_dim", "route_ms", "router_bytes", "elapsed_s")}), flush=True)


if __name__ == "__main__":
    main()
