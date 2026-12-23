"""working_memory_reward_pointer_eval.py — reward/utility-weighted pointer head.

Simulates the loop:
  1. train pointer head on mixed clean + noisy-label hard tasks (unweighted)
  2. score each training task (correct=+1, wrong=-1) as feedback utility;
     noisy tasks receive negative reward
  3. retrain with sample_weights derived from utility (negative utilities
     downweighted) and compare held-out clean test accuracy

This is a small, synthetic test of feeding reward/utility signals back into
pointer-head training; no test tasks are used for training or weighting.
"""
from __future__ import annotations

import copy
import json
import hashlib
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
import sys
sys.path.insert(0, str(ROOT))

from copy_pointer_head import (
    extract_task_features,
    load_pointer_head,
    predict_with_head,
    save_pointer_head,
    train_pointer_head,
)
from working_memory_hard_eval import (
    build_tasks,
    evaluate_tasks,
    summarize_rows,
)

OUT_PATH = ROOT / "working_memory_reward_pointer_results.json"
HEAD_PATH = ROOT / "runs/metal_16k/copy_pointer_head_reward.pt"


def build_mixed_train(clean_train, n_noisy=96, seed=20261223):
    rng = __import__("random").Random(int(seed))
    noisy = []
    pool = list(clean_train)
    rng.shuffle(pool)
    for i in range(int(n_noisy)):
        t = copy.deepcopy(pool[i % len(pool)])
        t["id"] = t["id"] + f"-noisy{i}"
        t["answer"] = (int(t["answer"]) + 1 + rng.randrange(3)) % len(t["candidates"])
        t["noisy_label"] = True
        noisy.append(t)
    return clean_train, noisy


def eval_per_task(head, mean, std, tasks):
    rows = []
    for t in tasks:
        pred, scores, _ = predict_with_head(
            head, mean, std, t["query"], t["note"], t["candidates"])
        rows.append({"id": t["id"], "kind": t["kind"],
                     "correct": int(pred == int(t["answer"]))})
    return rows


def main():
    t0 = time.time()
    tasks = build_tasks(per_kind=6)
    train_clean = [t for t in tasks if t["split"] == "train"]
    val = [t for t in tasks if t["split"] == "val"]
    test = [t for t in tasks if t["split"] == "test"]
    clean, noisy = build_mixed_train(train_clean, n_noisy=96)
    for t in clean + noisy + val + test:
        t["features"] = extract_task_features(t)
    mixed = clean + noisy
    labels = [{"id": t["id"], "noisy": bool(t.get("noisy_label"))} for t in mixed]

    # Round 1: unweighted on mixed clean + noisy labels.
    head0, mean0, std0, stats0 = train_pointer_head(
        mixed, val, hidden=24, epochs=300, lr=0.02, weight_decay=0.01, seed=7)
    per_train0 = eval_per_task(head0, mean0, std0, mixed)
    # Reward feedback: +1 correct, -1 wrong; utilities are per training-task.
    utilities = [1.0 if r["correct"] else -1.0 for r in per_train0]
    clean_util = [u for u, t in zip(utilities, mixed) if not t.get("noisy_label")]
    noisy_util = [u for u, t in zip(utilities, mixed) if t.get("noisy_label")]
    # Sample weights: negative utility gets strongly downweighted.
    weights = [1.0 if u >= 0 else 0.05 for u in utilities]

    # Round 2: reward-weighted training on the same mixed set.
    head1, mean1, std1, stats1 = train_pointer_head(
        mixed, val, hidden=24, epochs=300, lr=0.02, weight_decay=0.01, seed=7,
        sample_weights=weights)
    head_path = save_pointer_head(HEAD_PATH, head1, mean1, std1, meta={
        "trained_with": "reward_utility_sample_weights",
        "clean_utility_mean": (sum(clean_util) / len(clean_util)) if clean_util else None,
        "noisy_utility_mean": (sum(noisy_util) / len(noisy_util)) if noisy_util else None,
        "n_clean": len(clean), "n_noisy": len(noisy),
    })
    h2, m2, s2, meta2 = load_pointer_head(head_path)

    ev0 = evaluate_tasks(test, head0, mean0, std0)
    ev1 = evaluate_tasks(test, h2, m2, s2)
    ev0_val = evaluate_tasks(val, head0, mean0, std0)
    ev1_val = evaluate_tasks(val, h2, m2, s2)
    train_rows0 = summarize_rows(per_train0)
    per_train1 = eval_per_task(h2, m2, s2, mixed)
    train_rows1 = summarize_rows(per_train1)
    def _clean_noisy(rows):
        ok_c = sum(r["correct"] for r, t in zip(rows, mixed) if not t.get("noisy_label"))
        ok_n = sum(r["correct"] for r, t in zip(rows, mixed) if t.get("noisy_label"))
        nc = max(sum(1 for t in mixed if not t.get("noisy_label")), 1)
        nn = max(sum(1 for t in mixed if t.get("noisy_label")), 1)
        return round(ok_c / nc, 4), round(ok_n / nn, 4)
    c0, n0 = _clean_noisy(per_train0)
    c1, n1 = _clean_noisy(per_train1)

    res = {
        "schema": "working_memory_reward_pointer_eval_v1",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_seconds": round(time.time() - t0, 2),
        "pointer_head_path": str(HEAD_PATH.relative_to(ROOT)),
        "pointer_head_sha256": hashlib.sha256(Path(head_path).read_bytes()).hexdigest(),
        "head_meta": meta2,
        "data": {"clean_train": len(clean), "noisy_train": len(noisy),
                 "val": len(val), "test": len(test)},
        "round1_unweighted": {
            "train": train_rows0, "val": ev0_val,
            "clean_train_top1": c0, "noisy_train_top1": n0,
            "test": {"pointer": ev0["learned_pointer"]},
        },
        "reward_utilities": {
            "clean_mean": round(sum(clean_util) / max(len(clean_util), 1), 4),
            "clean_positive_rate": round(sum(1 for u in clean_util if u > 0) / max(len(clean_util), 1), 4),
            "noisy_mean": round(sum(noisy_util) / max(len(noisy_util), 1), 4),
            "noisy_positive_rate": round(sum(1 for u in noisy_util if u > 0) / max(len(noisy_util), 1), 4),
            "sample_weight_rule": "1.0 if utility>=0 else 0.05",
        },
        "round2_reward_weighted": {
            "train": train_rows1, "val": ev1_val,
            "clean_train_top1": c1, "noisy_train_top1": n1,
            "test": {"pointer": ev1["learned_pointer"]},
            "train_stats": stats1,
        },
        "test_gain_round2_minus_round1": round(
            ev1["learned_pointer"]["top1"] - ev0["learned_pointer"]["top1"], 4),
        "notes": [
            "Synthetic noisy-label experiment (96 of 240 train tasks have flipped labels marked negative by reward feedback).",
            "No test tasks are used for training, weighting or checkpoint selection.",
            "Reward feedback is simulated from training-task correctness; real chat feedback plugs into WorkingMemoryBuffer.feedback -> utility trace.",
            "Feature-based pointer head only; no cortex weights changed.",
        ],
    }
    Path(OUT_PATH).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[reward-ptr] unweighted clean_train={c0:.4f} noisy_train={n0:.4f} test={ev0['learned_pointer']['top1']:.4f} | "
          f"weighted clean_train={c1:.4f} noisy_train={n1:.4f} test={ev1['learned_pointer']['top1']:.4f} | "
          f"clean_util={res['reward_utilities']['clean_mean']} "
          f"noisy_util={res['reward_utilities']['noisy_mean']} "
          f"elapsed={res['elapsed_seconds']}s")


if __name__ == "__main__":
    main()
