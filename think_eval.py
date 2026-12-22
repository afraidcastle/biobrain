"""think_eval.py — measure thinking-ish use of data beyond next-token loss.

Evaluates the current own cortex + migrated SDR episodic memory on tasks_v1:
  * candidate scoring tasks (cloze_mc, order_perm, sort_numbers, arith_mcq):
      base model vs +SDR episodic memory mixture on candidate log-prob
  * generative tasks (cloze_open, arith_open):
      greedy, sampled pass@1, pass@K (oracle verifier), majority vote,
      best-by-score rerank using verifier.propose_verify
Writes think_results.json.

Usage
    python3.13 think_eval.py --tag 8k --samples 8
"""
import argparse
import json
import time
from pathlib import Path

import torch

from cortex_v2 import OwnBrain, OwnCortex
from tasks_v1 import generate_all, load_tasks
from verifier import (Verifier, candidate_scores, extract_first_word,
                      extract_last_number, propose_verify)

ROOT = Path(__file__).resolve().parent


def chance(task_kind, tasks):
    if task_kind in ("cloze_mc", "sort_numbers", "arith_mcq"):
        return sum(1.0 / max(1, len(t.get("candidates", []))) for t in tasks) / max(1, len(tasks))
    if task_kind == "order_perm":
        return sum(1.0 / max(1, len(t.get("candidates", []))) for t in tasks) / max(1, len(tasks))
    return 0.0


def eval_scored(cortex, brain, tasks, kind, alpha, use_memory=False, verbose=True):
    ts = [t for t in tasks if t["kind"] == kind]
    if not ts:
        return None
    correct = 0
    rows_by_task = []
    used_tasks = 0
    gates = []
    t0 = time.time()
    for t in ts:
        b = brain if use_memory else None
        rows, best = candidate_scores(cortex, t["prompt"], t["candidates"], brain=b,
                                      alpha=alpha, normalize=True)
        ok = int(best == int(t["answer"]))
        correct += ok
        gold_row = rows[int(t["answer"])]
        if rows and float(rows[0].get("alpha_eff", 0.0)) > 0:
            used_tasks += 1
        if rows:
            gates.append(float(rows[0].get("gate", 0.0)))
        rows_by_task.append({"id": t["id"], "ok": ok, "best": best,
                             "answer": int(t["answer"]),
                             "gold_score": round(gold_row["score"], 4),
                             "gate": rows[0].get("gate") if rows else None,
                             "meta": t.get("meta", {})})
    n = len(ts)
    res = {"n": n, "accuracy": correct / n, "chance": chance(kind, ts),
           "seconds": round(time.time() - t0, 2)}
    if use_memory:
        res["memory_used_tasks"] = used_tasks
        res["gate_threshold"] = getattr(brain, "gate_threshold", None)
    if kind == "cloze_mc":
        for flag in (True, False):
            sub = [r for r in rows_by_task if bool(r["meta"].get("memory_book")) == flag]
            if sub:
                res[f"acc_{'memory_book' if flag else 'unseen_book'}"] = \
                    sum(r["ok"] for r in sub) / len(sub)
                res[f"n_{'memory_book' if flag else 'unseen_book'}"] = len(sub)
    if verbose:
        extra = ""
        if kind == "cloze_mc":
            extra = (f" | memory_books {res.get('acc_memory_book', 0)*100:.1f}% "
                     f"unseen {res.get('acc_unseen_book', 0)*100:.1f}%")
        label = " +mem(gated)" if use_memory else " base"
        extra_m = f" | memory used {res.get('memory_used_tasks', 0)}/{n}" if use_memory else ""
        print(f"  [score {kind}{label}] acc {res['accuracy']*100:.1f}% "
              f"(chance {res['chance']*100:.1f}%, n={n}){extra}{extra_m} [{res['seconds']}s]", flush=True)
    res["tasks"] = rows_by_task[:60]
    return res


def eval_generative(cortex, brain, tasks, kind, n_samples, args):
    ts = [t for t in tasks if t["kind"] == kind]
    if not ts:
        return None
    parse_fn = extract_first_word if kind == "cloze_open" else extract_last_number
    max_new = 4 if kind == "cloze_open" else 4
    agg = {"n": len(ts), "greedy_ok": 0, "pass_at_k": 0, "sample_acc": 0.0,
           "majority_ok": 0, "best_score_ok": 0}
    t0 = time.time()
    examples = []
    for t in ts:
        def verify_fn(ans, tt=t):
            return Verifier.check(tt, ans)
        res = propose_verify(brain, t["prompt"], n_samples=n_samples,
                             max_new_tokens=max_new, temperature=0.8, top_k=40,
                             parse_fn=parse_fn, verify_fn=verify_fn)
        agg["greedy_ok"] += int(res.get("greedy_ok", False))
        agg["pass_at_k"] += int(res.get("pass_at_k", False))
        agg["sample_acc"] += float(res.get("sample_acc", 0.0))
        agg["majority_ok"] += int(res.get("majority_ok", False))
        agg["best_score_ok"] += int(res.get("best_score_ok", False))
        if len(examples) < 5:
            examples.append({
                "id": t["id"], "prompt": t["prompt"][-140:], "answer_text": t.get("answer_text"),
                "greedy": res.get("greedy"), "greedy_ok": res.get("greedy_ok"),
                "majority": res.get("majority"), "majority_ok": res.get("majority_ok"),
                "pass_at_k": res.get("pass_at_k"), "best_by_score": res.get("best_by_score"),
                "best_score_ok": res.get("best_score_ok"),
                "samples": res.get("samples", [])[:n_samples],
            })
    n = len(ts)
    out = {
        "n": n,
        "greedy_acc": agg["greedy_ok"] / n,
        "sample_pass1": agg["sample_acc"] / n,
        "pass_at_k": agg["pass_at_k"] / n,
        "majority_acc": agg["majority_ok"] / n,
        "best_by_score_acc": agg["best_score_ok"] / n,
        "k": n_samples,
        "seconds": round(time.time() - t0, 2),
        "examples": examples,
    }
    print(f"  [gen {kind}] greedy {out['greedy_acc']*100:.1f}% | sample pass@1 "
          f"{out['sample_pass1']*100:.1f}% | pass@{n_samples} {out['pass_at_k']*100:.1f}% | "
          f"majority {out['majority_acc']*100:.1f}% | best-by-score "
          f"{out['best_by_score_acc']*100:.1f}% (n={n}) [{out['seconds']}s]", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=str, default="runs/rental_8k/best.pt")
    ap.add_argument("--tag", type=str, default="8k")
    ap.add_argument("--tasks", type=str, default=str(ROOT / "think_tasks_v1.jsonl"))
    ap.add_argument("--memory", type=str, default=None, help="episodic store path (default: compressed if present else raw)")
    ap.add_argument("--gate", type=str, default=None, help="memory gate JSON (default: matching compressed/raw)")
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--alpha", type=float, default=0.2)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--regen-tasks", action="store_true")
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--no-lora", action="store_true", help="do not auto-load sibling sleep_lora.pt")
    args = ap.parse_args()

    tasks_path = Path(args.tasks)
    if args.regen_tasks or not tasks_path.exists():
        tasks = generate_all(seed=42, out_path=tasks_path)
    else:
        tasks = load_tasks(tasks_path)

    t0 = time.time()
    cortex = OwnCortex(args.checkpoint, device=args.device, auto_lora=not args.no_lora)
    comp_mem = ROOT / "cortex_v2" / f"episodic_memory_{args.tag}_compressed.pt"
    raw_mem = ROOT / "cortex_v2" / f"episodic_memory_{args.tag}.pt"
    mem_path = Path(args.memory) if args.memory else (comp_mem if comp_mem.exists() else raw_mem)
    sem_path = ROOT / "cortex_v2" / f"semantic_store_{args.tag}.pt"
    comp_gate = ROOT / "cortex_v2" / f"memory_gate_{args.tag}_compressed.json"
    raw_gate = ROOT / "cortex_v2" / f"memory_gate_{args.tag}.json"
    gate_path = Path(args.gate) if args.gate else (comp_gate if (mem_path == comp_mem and comp_gate.exists())
                                                   else raw_gate if mem_path == raw_mem else comp_gate)
    gate_thr = 0.65
    if gate_path.exists():
        try:
            gate_thr = float(json.loads(gate_path.read_text(encoding="utf-8")).get("threshold", gate_thr))
        except Exception:
            pass
    brain = OwnBrain(cortex, memory_path=mem_path, semantic_path=sem_path,
                     gate_threshold=gate_thr)
    print(f"[think_eval] {cortex.name} params {cortex.model.num_params()/1e6:.2f}M | "
          f"tasks {len(tasks)} | episodes {brain.episodes} docs {len(brain.docs)} "
          f"({mem_path.name}) | alpha {args.alpha} | gate {brain.gate_threshold} "
          f"({gate_path.name}) | load {time.time()-t0:.1f}s", flush=True)

    counts = {}
    for t in tasks:
        counts[t["kind"]] = counts.get(t["kind"], 0) + 1
    res = {
        "protocol": {"name": "think_eval_v1", "tasks_file": tasks_path.name,
                     "checkpoint": args.checkpoint, "tag": args.tag,
                     "alpha": args.alpha, "k": brain.k, "temp": brain.temp,
                     "samples": args.samples, "temperature": 0.8, "top_k": 40,
                     "task_counts": counts,
                     "built": time.strftime("%Y-%m-%dT%H:%M:%S")},
        "scoring": {}, "generative": {},
    }

    print("[scoring tasks]", flush=True)
    for kind in ("cloze_mc", "order_perm", "sort_numbers", "arith_mcq"):
        res["scoring"][kind] = {"base": eval_scored(cortex, brain, tasks, kind, args.alpha,
                                                    use_memory=False)}
        if kind == "cloze_mc":
            res["scoring"][kind]["memory"] = eval_scored(cortex, brain, tasks, kind,
                                                         args.alpha, use_memory=True)
            res["scoring"][kind]["memory"]["memory_book_only"] = eval_scored(
                cortex, brain, [t for t in tasks if t["kind"] == "cloze_mc"
                                and t["meta"].get("memory_book")], kind,
                args.alpha, use_memory=True)

    print("[generative tasks: propose -> score -> verify]", flush=True)
    res["generative"]["cloze_open"] = eval_generative(cortex, brain, tasks, "cloze_open",
                                                      args.samples, args)
    res["generative"]["arith_open"] = eval_generative(cortex, brain, tasks, "arith_open",
                                                      args.samples, args)

    res["seconds"] = round(time.time() - t0, 1)
    out_p = Path(args.out) if args.out else (
        ROOT / ("think_results.json" if args.tag == "8k" else f"think_results_{args.tag}.json"))
    out_p.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"[saved] {out_p} ({res['seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
