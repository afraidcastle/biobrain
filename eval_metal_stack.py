"""Evaluate the merged metal stack: router, LoRA bank switch, task verify, span, gen."""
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

from metal_stack import MetalStack
from cortex_v2 import OwnBrain
from train_metal_router import build_data
from task_sft import make_example
from verifier import propose_verify, extract_last_number, normalize_answer

OUT = ROOT / "council/runs/2026-12-22_root_x10/metal_stack_results.json"


def main():
    t_all = time.time()
    res = {"errors": []}
    t0 = time.time()
    st = MetalStack()
    res["load_s"] = round(time.time() - t0, 2)
    res["brain_load_s"] = round(st.brain_load_s, 2)
    res["startup"] = {
        "episodes": len(st.brain.memory), "docs": len(st.brain.docs),
        "exact_rows": None if st.brain.exact_memory is None else len(st.brain.exact_memory),
        "span": st.brain.channel_status.get("span"),
        "gate_feature": st.brain.gate_feature, "gate_threshold": st.brain.gate_threshold,
        "experts": st.cortex.adapters, "active_expert": st.cortex.active_expert,
        "router": st.router.meta if st.router else None,
        "vram_alloc_MB": round(torch.cuda.memory_allocated() / 1e6, 1) if torch.cuda.is_available() else None,
        "vram_reserved_MB": round(torch.cuda.memory_reserved() / 1e6, 1) if torch.cuda.is_available() else None,
    }
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    # ---- router heldout accuracy on freshly rebuilt test split
    _, test = build_data()
    te_p = [p for p, _ in test]
    te_y = [y for _, y in test]
    t0 = time.time()
    preds = []
    probs = []
    for p in te_p:
        r = st.route(p)
        preds.append(1 if r["kind"] == "task" else 0)
        probs.append(r["task_prob"])
    acc = float(np.mean(np.asarray(preds) == np.asarray(te_y)))
    hard_idx = list(range(len(te_p) - 2, len(te_p)))
    hard_acc = float(np.mean(np.asarray(preds)[hard_idx] == np.asarray(te_y)[hard_idx]))
    res["router_eval"] = {
        "n": len(te_p), "acc": round(acc, 4), "hard_acc": round(hard_acc, 4),
        "mean_route_ms": round((time.time() - t0) / max(len(te_p), 1) * 1000, 2),
    }
    # expert switch sanity
    sw = []
    for p in ("A box has 5 red balls and 7 blue balls. Answer:", "It was a quiet morning in the old town."):
        r = st.prepare(p)
        sw.append({"prompt": p[:45], "kind": r["kind"], "expert": st.cortex.active_expert,
                   "task_prob": round(r["task_prob"], 3)})
    res["routing_examples"] = sw

    # ---- task path: task expert on the real task suite (MCQ + arith_open)
    from tasks_v1 import load_tasks
    from verifier import candidate_scores, Verifier
    tasks = load_tasks()
    tb = OwnBrain(st.cortex, memory_path=None, gate_threshold=None)
    task_res = {"sort_numbers": {}, "arith_mcq": {}, "arith_open": {}}
    for kind in ("sort_numbers", "arith_mcq"):
        ts = [t for t in tasks if t["kind"] == kind][:15]
        for expert in ("base", "task"):
            st.cortex.set_expert(expert)
            ok = 0
            for t in ts:
                _, best = candidate_scores(st.cortex, t["prompt"], t["candidates"],
                                           brain=None, normalize=True)
                ok += int(best == int(t["answer"]))
            task_res[kind][expert] = {"n": len(ts), "acc": round(ok / max(len(ts), 1), 4)}
    ts_open = [t for t in tasks if t["kind"] == "arith_open"][:8]
    st.cortex.set_expert("task")
    greedy = passk = 0
    for t in ts_open:
        pv = propose_verify(tb, t["prompt"], n_samples=4, max_new_tokens=4,
                            temperature=0.8, top_k=40, parse_fn=extract_last_number,
                            verify_fn=lambda ans, tt=t: Verifier.check(tt, ans))
        greedy += int(pv.get("greedy_ok", False))
        passk += int(pv.get("pass_at_k", False))
    task_res["arith_open"] = {"n": len(ts_open),
                              "greedy": round(greedy / max(len(ts_open), 1), 4),
                              "pass_at_4": round(passk / max(len(ts_open), 1), 4)}
    res["task_path"] = task_res

    # ---- span recall via stack + generate on stored prose
    span_res = {}
    span = st.brain.span_memory
    if span is not None:
        rng2 = random.Random(4242)
        n = ok = amb = 0
        t0 = time.time()
        for _ in range(80):
            d = rng2.choice(span.doc_ids)
            arr = span.tokens[d]
            p = rng2.randrange(60, len(arr) - 30)
            ids = [int(x) for x in arr[p - 32:p]]
            exp = [int(x) for x in arr[p:p + 12]]
            # route prose then ask exact/span
            st.cortex.set_expert("sleep")
            rr = st.brain.exact_recall(ids, max_tokens=12, use_span=True)
            n += 1
            if rr["reason"] == "span" and rr["tokens"][:12] == exp:
                ok += 1
            elif rr["reason"] == "ambiguous":
                amb += 1
        span_res = {"n": n, "span_exact": ok, "ambiguous": amb,
                    "qps": round(n / max(time.time() - t0, 1e-6), 1)}
    res["span_path"] = span_res

    # ---- generation batch through router
    gen = {"n": 0, "ok": 0, "lat": [], "routes": {"task": 0, "prose": 0}, "errors": []}
    rng3 = random.Random(99)
    prompts = ["It was a bright cold day in April, and the clocks were striking thirteen.",
               "A box has 5 red balls and 7 blue balls. Answer:",
               "Sort these numbers from smallest to largest: 9, 2, 5"]
    if span is not None:
        for d in span.doc_ids[:8]:
            arr = span.tokens[d]
            p = rng3.randrange(50, len(arr) - 30)
            prompts.append(st.cortex.decode([int(x) for x in arr[p - 48:p]]))
    for p in prompts:
        gen["n"] += 1
        t0 = time.perf_counter()
        try:
            out, r = st.generate(p, tokens=16, temperature=0.0, use_memory=True, use_span=True)
            gen["lat"].append(time.perf_counter() - t0)
            gen["routes"][r["kind"]] += 1
            if isinstance(out, str):
                gen["ok"] += 1
            else:
                gen["errors"].append("non-str")
        except Exception as e:
            gen["errors"].append(f"{type(e).__name__}: {e}")
            res["errors"].append(f"gen: {type(e).__name__}: {e}")
    gen["lat"] = [round(x, 3) for x in gen["lat"]]
    if gen["lat"]:
        gen["p50_s"] = round(sorted(gen["lat"])[len(gen["lat"]) // 2], 3)
        gen["max_s"] = round(max(gen["lat"]), 3)
    res["generation"] = gen

    if torch.cuda.is_available():
        res["peak"] = {
            "vram_peak_alloc_MB": round(torch.cuda.max_memory_allocated() / 1e6, 1),
            "vram_peak_reserved_MB": round(torch.cuda.max_memory_reserved() / 1e6, 1),
        }
    res["elapsed_s"] = round(time.time() - t_all, 1)
    OUT.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[metal_eval]", json.dumps({k: res[k] for k in (
        "load_s", "brain_load_s", "router_eval", "task_path", "span_path",
        "generation", "peak", "elapsed_s")}, default=str)[:1800], flush=True)
    print("[metal_eval] wrote", OUT, "errors", len(res["errors"]), flush=True)


if __name__ == "__main__":
    main()
