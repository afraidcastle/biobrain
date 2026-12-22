"""compress_memory.py — evaluate episodic-memory compression variants by accuracy per MB.

Variants
  raw                  existing cortex_v2/episodic_memory_{tag}.pt (v2 format, 2.14 MB)
  compact              same episodes re-saved with v3 compact dtypes (int16 vals/doc, uint8 surprise)
  surprise_{q}         per-doc top-q fraction of episodes by surprise, compact-saved
  proto_{K}            k-means prototype store (K prototypes, top-4 token distribution each)

Evaluation on think_tasks_v1 cloze_mc (gated with memory_gate_{tag}.json threshold and
ungated), plus self-recall fidelity on a sample of original episodes (nearest stored
memory token matches the original episode token) and probability mass on the original token.

Usage
    python3.13 compress_memory.py --tag 8k
Writes cortex_v2/compressed/*.pt and memory_compression_results.json
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from cortex_v2 import OwnBrain, OwnCortex
from live import EpisodicMemory
from prototype_memory import PrototypeMemory, build_prototypes
from tasks_v1 import load_tasks
from verifier import candidate_scores

ROOT = Path(__file__).resolve().parent


def prune_by_surprise(mem, frac, max_items=None):
    """Keep an exact per-doc surprise budget.

    k = min(n, max(0, floor(frac*n + 0.5))) (half-up) per doc; ties broken by
    (surprise desc, global index asc) via stable argsort; frac must be in [0,1].
    Capacity is never lowered; empty input returns a NEW copy with accounting.
    """
    frac = float(frac)
    if not (0.0 <= frac <= 1.0) or frac != frac:
        raise ValueError(f"prune frac must be in [0,1], got {frac!r}")
    N = len(mem.vals)
    src_cap = getattr(mem, "max_items", None)
    if src_cap is None:
        cap = None
    elif max_items is None:
        cap = int(src_cap)
    else:
        cap = max(int(src_cap), int(max_items))
    new = EpisodicMemory(mem.dim, mem.device, max_items=cap,
                         key_mode=mem.key_mode, sdr_k=mem.sdr_k,
                         overflow=getattr(mem, "overflow", "raise"))
    new.cap_saved = getattr(mem, "cap_saved", src_cap)
    new.cap_origin = "pruned"
    new.meta = dict(mem.meta)
    if N == 0:
        new.meta["pruning"] = {
            "mode": "surprise_budget", "frac": frac, "budget_mode": "half_up",
            "rows_before": 0, "rows_after": 0, "per_doc": {},
        }
        return new
    keep = torch.zeros(N, dtype=torch.bool, device=mem.device)
    docs = mem.doc_ids
    per_doc = {}
    for d in torch.unique(docs).tolist():
        idx = torch.nonzero(docs == d, as_tuple=False).squeeze(1)
        n = int(idx.numel())
        if n == 0:
            continue
        k = min(n, max(0, int(math.floor(frac * n + 0.5))))
        if k <= 0:
            per_doc[str(int(d))] = {"rows_before": n, "rows_after": 0, "k": 0}
            continue
        if k >= n:
            keep[idx] = True
            per_doc[str(int(d))] = {"rows_before": n, "rows_after": n, "k": n}
            continue
        s = mem.surprises[idx]
        order = torch.argsort(-s, stable=True)
        chosen = idx[order[:k]]
        keep[chosen] = True
        per_doc[str(int(d))] = {"rows_before": n, "rows_after": int(k), "k": int(k)}
    new.keys = mem.keys[keep].clone()
    new.vals = mem.vals[keep].clone()
    new.surprises = mem.surprises[keep].clone()
    new.doc_ids = mem.doc_ids[keep].clone()
    new.meta["pruning"] = {
        "mode": "surprise_budget", "frac": frac, "budget_mode": "half_up",
        "rows_before": int(N), "rows_after": int(keep.sum().item()),
        "per_doc": per_doc,
    }
    return new


def _sentence_prefixes(text, rng, n=300):
    import re
    words = re.compile(r"[A-Za-z][A-Za-z'-]*")
    sents = [re.sub(r"\s+", " ", s).strip()
             for s in re.split(r"(?<=[.!?])\s+", text.replace("\n", " "))]
    sents = [s for s in sents if 6 <= len(words.findall(s)) <= 32]
    out = []
    for _ in range(n):
        if not sents:
            break
        s = rng.choice(sents)
        ms = [m for m in words.finditer(s) if m.start() > 8]
        if ms:
            out.append(s[:rng.choice(ms).start()])
    return out


def calibrate_gate_for(mem, cortex, target_tpr=0.85, n_prompts=300, max_tokens=64,
                       seed_pos=11, seed_neg=13):
    """Calibrate memory_gate threshold on sentence-prefix prompts (stream vs val).

    Threshold is the (1 - target_tpr) percentile of in-store prompt gate scores:
    memory reads should fire for the vast majority of prompts drawn from stored
    books (recall-oriented), while val prompts give the false-use rate.
    """
    import random
    stream_files = sorted((ROOT / "corpus_v2" / "stream").glob("*.txt"))
    doc_infos = dict((getattr(mem, "meta", {}) or {}).get("docs") or {})
    texts = []
    if doc_infos:
        for _did, info in doc_infos.items():
            if not isinstance(info, dict):
                continue
            bid = str(info.get("id") or "").replace("pg", "")
            p = (ROOT / "corpus_v2" / "stream" / f"pg{bid}.txt") if bid else None
            if p is not None and p.exists():
                texts.append(p.read_text(encoding="utf-8", errors="ignore")[:30000])
                continue
            rp = (ROOT / "data" / "gutenberg_raw" / f"pg{bid}.txt") if bid else None
            if rp is not None and rp.exists():
                try:
                    from corpus_v2 import clean_book
                    t, _ti, _ma = clean_book(rp.read_text(encoding="utf-8", errors="ignore"))
                    texts.append(t[:30000])
                    continue
                except Exception:
                    pass
            texts.append(str(info.get("text") or "")[:30000])
    if not texts:
        texts = [p.read_text(encoding="utf-8", errors="ignore")[:30000]
                 for p in stream_files if p.exists()]
    mem_text = "\n".join(texts)
    val_text = (ROOT / "corpus_v2" / "val.txt").read_text(encoding="utf-8", errors="ignore")[:400000]
    brain = OwnBrain(cortex, memory_path=None, gate_threshold=None,
                     gate_feature="top1_mean")
    brain.memory = mem
    pos_texts = _sentence_prefixes(mem_text, random.Random(seed_pos), n_prompts)
    neg_texts = _sentence_prefixes(val_text, random.Random(seed_neg), n_prompts)

    def score_many(texts):
        out = []
        for t in texts:
            ids = cortex.encode(t)[:max_tokens]
            if len(ids) < 2:
                continue
            h, _ = cortex.hidden_logits(ids)
            out.append(brain.memory_gate_value(h, max_positions=64, feature="top1_mean"))
        return sorted(out)

    pos = score_many(pos_texts)
    neg = score_many(neg_texts)
    if not pos:
        return {"threshold": 0.65, "target_tpr": float(target_tpr), "method": "fallback"}
    idx = max(0, min(len(pos) - 1, int(round((1.0 - float(target_tpr)) * (len(pos) - 1)))))
    thr = round(float(pos[idx]), 4)
    return {
        "threshold": thr, "target_tpr": float(target_tpr),
        "mem_use_rate": round(sum(x >= thr for x in pos) / len(pos), 3),
        "val_use_rate": round(sum(x >= thr for x in neg) / max(len(neg), 1), 3),
        "stream_median": round(float(pos[len(pos) // 2]), 4),
        "val_median": round(float(neg[len(neg) // 2]), 4) if neg else None,
        "method": f"sentence_prefix_tpr{target_tpr:.2f}",
    }


def eval_on_cloze(cortex, mem, tasks, base_best, gate_thr, alpha=0.2,
                  gate_feature="top1_mean", exact_thresh=None):
    """Gated/ungated/base memory accuracy on cloze_mc with per-task used/changed."""
    out = {}
    # base predictions (same scoring path, no memory)
    base_pred = {}
    for t in tasks:
        rows, best = candidate_scores(cortex, t["prompt"], t["candidates"], brain=None,
                                      alpha=alpha, normalize=True)
        base_pred[id(t)] = best
    for mode in ("base", "gated", "ungated"):
        if mode == "base":
            brain = None
        else:
            brain = OwnBrain(cortex, memory_path=None,
                             gate_threshold=gate_thr if mode == "gated" else None,
                             gate_feature=gate_feature)
            brain.memory = mem
        ok = {True: 0, False: 0}
        n = {True: 0, False: 0}
        used = 0
        changed = 0
        for t in tasks:
            if brain is None:
                rows, best = None, base_pred.get(id(t))
            else:
                rows, best = candidate_scores(cortex, t["prompt"], t["candidates"], brain=brain,
                                              alpha=alpha, normalize=True,
                                              exact_thresh=exact_thresh)
            flag = bool(t["meta"].get("memory_book"))
            good = int(best == int(t["answer"]))
            ok[flag] += good
            n[flag] += 1
            if rows and any(float(r.get("alpha_eff", 0.0)) > 0 for r in rows):
                used += 1
            if best is not None and base_pred.get(id(t)) is not None and best != base_pred[id(t)]:
                changed += 1
        tot_n = n[True] + n[False]
        tot = (ok[True] + ok[False]) / max(tot_n, 1)
        out[mode] = {
            "acc": tot,
            "acc_mem_books": ok[True] / max(n[True], 1),
            "acc_unseen": ok[False] / max(n[False], 1),
            "used": used,
            "changed": changed,
            "n_total": tot_n,
            "n_mem_books": n[True],
            "n_unseen": n[False],
        }
    return out


@torch.inference_mode()
def fidelity(mem, query_keys, target_vals, V):
    """Self-recall: nearest stored memory token vs original episode token."""
    Q = query_keys.shape[0]
    if len(mem) == 0:
        return {"self_top1": 0.0, "self_mass": 0.0}
    if isinstance(mem, PrototypeMemory):
        mp, _ = mem.query_probs(query_keys, V, k=1, temp=0.01, exact_thresh=2.0)
        pred = mp.argmax(dim=1)
        mass = mp.gather(1, target_vals[:, None]).squeeze(1)
        return {"self_top1": float((pred == target_vals).float().mean()),
                "self_mass": float(mass.mean())}
    # EpisodicMemory
    vals, sims = mem.nearest(query_keys)
    return {"self_top1": float((vals == target_vals).float().mean()), "self_mass": 1.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", type=str, default="8k")
    ap.add_argument("--checkpoint", type=str, default="runs/rental_8k/best.pt")
    ap.add_argument("--out-dir", type=str, default="cortex_v2/compressed")
    ap.add_argument("--protos", type=int, nargs="+", default=[512, 1024, 2048, 4096])
    ap.add_argument("--drop-fractions", type=float, nargs="+", default=[0.5, 0.25, 0.1, 0.05])
    ap.add_argument("--device", type=str, default=None)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cortex = OwnCortex(args.checkpoint, device=args.device)
    V = cortex.V
    raw_path = ROOT / "cortex_v2" / f"episodic_memory_{args.tag}.pt"
    raw_bytes = raw_path.stat().st_size
    mem = EpisodicMemory.load(raw_path, cortex.device, key_mode="sdr", sdr_k=64)
    gate_path = ROOT / "cortex_v2" / f"memory_gate_{args.tag}.json"
    gate_thr = 0.662
    if gate_path.exists():
        gate_thr = float(json.loads(gate_path.read_text()).get("threshold", gate_thr))

    tasks = [t for t in load_tasks() if t["kind"] == "cloze_mc"]
    base_ok = {True: 0, False: 0}
    n_ok = {True: 0, False: 0}
    for t in tasks:
        _, best = candidate_scores(cortex, t["prompt"], t["candidates"], brain=None, normalize=True)
        flag = bool(t["meta"].get("memory_book"))
        base_ok[flag] += int(best == int(t["answer"]))
        n_ok[flag] += 1
    base_acc = (base_ok[True] + base_ok[False]) / len(tasks)
    print(f"[base] cloze_mc {base_acc*100:.1f}% (mem_books {base_ok[True]/n_ok[True]*100:.1f}%, "
          f"unseen {base_ok[False]/n_ok[False]*100:.1f}%) | raw store {raw_bytes/1e6:.2f} MB, "
          f"{len(mem)} episodes", flush=True)

    # fidelity sample: random original episodes
    rng = np.random.default_rng(0)
    n_samp = min(512, len(mem))
    samp = torch.from_numpy(rng.choice(len(mem), size=n_samp, replace=False)).to(cortex.device)
    q_keys = mem.keys[samp]
    t_vals = mem.vals[samp]

    results = {
        "protocol": {"name": "memory_compression_v1", "tag": args.tag,
                     "checkpoint": args.checkpoint, "gate_threshold": gate_thr,
                     "alpha": 0.2, "n_tasks": len(tasks), "raw_bytes": raw_bytes,
                     "base_acc": base_acc, "base_mem_books": base_ok[True] / n_ok[True],
                     "base_unseen": base_ok[False] / n_ok[False],
                     "built": time.strftime("%Y-%m-%dT%H:%M:%S")},
        "variants": [],
    }

    def add(name, store, save=True, build_s=0.0, note="", gate_info=None):
        t1 = time.time()
        if save:
            p = out_dir / f"{name}.pt"
            if isinstance(store, EpisodicMemory):
                save_meta = mem.meta
            else:
                save_meta = dict(mem.meta)
                save_meta.update(store.meta or {})
            store.save(p, meta=save_meta)
            size = p.stat().st_size
        else:
            size = raw_bytes
        if gate_info is None:
            gate_info = calibrate_gate_for(store, cortex)
        ev = eval_on_cloze(cortex, store, tasks, None, gate_info["threshold"])
        fid = fidelity(store, q_keys, t_vals, V)
        rec = {
            "name": name, "units": int(len(store)), "bytes": int(size),
            "MB": round(size / 1e6, 3), "bytes_per_unit": round(size / max(len(store), 1), 1),
            "compression_vs_raw": round(raw_bytes / max(size, 1), 2),
            "gate_threshold": gate_info["threshold"],
            "gate_mem_use_rate": gate_info.get("mem_use_rate"),
            "gate_val_use_rate": gate_info.get("val_use_rate"),
            "gated_acc": round(ev["gated"]["acc"], 4),
            "gated_mem_books": round(ev["gated"]["acc_mem_books"], 4),
            "gated_unseen": round(ev["gated"]["acc_unseen"], 4),
            "gated_used": ev["gated"]["used"],
            "ungated_acc": round(ev["ungated"]["acc"], 4),
            "ungated_mem_books": round(ev["ungated"]["acc_mem_books"], 4),
            "ungated_unseen": round(ev["ungated"]["acc_unseen"], 4),
            "self_top1": round(fid["self_top1"], 4), "self_mass": round(fid["self_mass"], 4),
            "build_seconds": round(build_s, 2),
            "eval_seconds": round(time.time() - t1, 2),
            "note": note,
        }
        rec["gain_pt_per_MB"] = round((rec["gated_acc"] - base_acc) * 100 / max(rec["MB"], 1e-6), 2)
        results["variants"].append(rec)
        print(f"[{name:14s}] {rec['units']:6d} units | {rec['MB']:5.2f} MB ({rec['compression_vs_raw']:4.1f}x) "
              f"| gate {rec['gate_threshold']} | gated {rec['gated_acc']*100:5.1f}% (mem {rec['gated_mem_books']*100:4.1f}, "
              f"unseen {rec['gated_unseen']*100:4.1f}, used {rec['gated_used']}) | "
              f"ungated {rec['ungated_acc']*100:5.1f}% | self-top1 {rec['self_top1']*100:5.1f}% "
              f"| gain/MB {rec['gain_pt_per_MB']:+6.2f}", flush=True)
        return rec

    # 1) raw (existing saved file) and compact
    add("raw", mem, save=False)
    add("compact", mem, save=True, note="v3 compact dtypes")

    # 2) surprise pruning per doc
    for frac in args.drop_fractions:
        t1 = time.time()
        pruned = prune_by_surprise(mem, frac)
        add(f"surprise_{int(round(frac*100))}", pruned, save=True,
            build_s=time.time() - t1, note=f"keep top {frac:.0%} surprise per doc")

    # 3) prototypes
    for K in args.protos:
        t1 = time.time()
        pm = build_prototypes(mem, n_proto=K, top_values=4, iters=4, seed=0, V=V)
        add(f"proto_{K}", pm, save=True, build_s=time.time() - t1,
            note="k-means top-4 value distribution")

    results["seconds"] = round(time.time() - t0, 1)
    out_p = ROOT / ("memory_compression_results.json" if args.tag == "8k"
                    else f"memory_compression_results_{args.tag}.json")
    out_p.write_text(json.dumps(results, indent=1), encoding="utf-8")
    # choose the smallest variant within 0.5 pt of the best gated accuracy; wire as active
    best_acc = max(v["gated_acc"] for v in results["variants"])
    eligible = [v for v in results["variants"] if v["gated_acc"] >= best_acc - 0.005]
    chosen = min(eligible, key=lambda v: v["bytes"])
    import shutil
    src = out_dir / f"{chosen['name']}.pt"
    dst = ROOT / "cortex_v2" / f"episodic_memory_{args.tag}_compressed.pt"
    if src.exists() and chosen["name"] not in ("raw",):
        shutil.copy2(src, dst)
        gate_out = {
            "tag": args.tag, "store": chosen["name"], "threshold": chosen["gate_threshold"],
            "method": "sentence_prefix_tpr0.85", "bytes": chosen["bytes"],
            "MB": chosen["MB"], "compression_vs_raw": chosen["compression_vs_raw"],
            "gated_acc": chosen["gated_acc"], "gated_mem_books": chosen["gated_mem_books"],
            "gated_unseen": chosen["gated_unseen"],
            "built": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        (ROOT / "cortex_v2" / f"memory_gate_{args.tag}_compressed.json").write_text(
            json.dumps(gate_out, indent=1), encoding="utf-8")
        # refresh the raw-store gate under the same sentence-prefix TPR method
        raw_gate = calibrate_gate_for(mem, cortex)
        raw_gate.update({"tag": args.tag, "store": "raw", "built": time.strftime("%Y-%m-%dT%H:%M:%S")})
        (ROOT / "cortex_v2" / f"memory_gate_{args.tag}.json").write_text(
            json.dumps(raw_gate, indent=1), encoding="utf-8")
        results["chosen"] = {"name": chosen["name"], "bytes": chosen["bytes"],
                             "MB": chosen["MB"], "compressed_store": str(dst),
                             "gate_threshold": chosen["gate_threshold"]}
        out_p.write_text(json.dumps(results, indent=1), encoding="utf-8")
        print(f"[chosen] {chosen['name']} -> {dst.name} ({chosen['MB']} MB, "
              f"{chosen['compression_vs_raw']}x, gated {chosen['gated_acc']*100:.1f}%) | "
              f"gate {chosen['gate_threshold']}", flush=True)
    print(f"[saved] {out_p} ({results['seconds']}s)")


if __name__ == "__main__":
    main()
