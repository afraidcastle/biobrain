"""eval_x10.py — corrected x10 held-out evaluation harness (Batch B/BUILD3).

Modes: base, ungated, gated (v2 length-conditioned or explicit legacy gate),
lobo (guard: unseen books have no store doc -> skipped), 1x_gated (explicit
legacy 1x gate), aligned exact_off/exact_on with optional raw exact channel.
Every row reports gate/used/changed/exact_used; metrics include macro/micro,
Wilson CIs, book-cluster bootstrap CIs, exact McNemar, MDE note, gate fire by
prompt-length bin, and full provenance (content digest, gate budget_status,
artifact sha, code hashes).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
import sys
sys.path.insert(0, str(ROOT))

from cortex_v2 import OwnCortex, OwnBrain, _atomic_write_json
from live import EpisodicMemory, store_content_sha256
from verifier import candidate_scores
from provenance import file_sha256, store_block, gate_block, build_provenance

CODE_FILES = ("cortex_v2.py", "live.py", "verifier.py", "gate_v2.py", "provenance.py",
              "eval_x10.py", "build_eval_x10.py", "retrieval_qa.py", "compress_memory.py")


def load_tasks(path, split=None, limit=None):
    tasks = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        t = json.loads(line)
        if split and t.get("group") != split:
            continue
        tasks.append(t)
    if limit:
        tasks = tasks[:int(limit)]
    return tasks


def load_gate(path, mem, strict=True, allow_legacy=False):
    art = json.loads(Path(path).read_text(encoding="utf-8"))
    p = Path(path)
    if art.get("schema") == "gate_v2":
        from gate_v2 import validate_gate_artifact
        v = validate_gate_artifact(art, store_content_sha256=store_content_sha256(mem),
                                   key_mode=mem.key_mode, sdr_k=int(mem.sdr_k), dim=int(mem.dim),
                                   strict=strict)
        if not v["valid"]:
            raise RuntimeError(f"gate artifact invalid/stale: {v['problems']}")
        return {"schema": "gate_v2", "feature": art["feature"],
                "threshold": float(art["threshold"]),
                "thresholds_by_len": art.get("thresholds_by_len") or {},
                "threshold_policy": art.get("threshold_policy", "global"),
                "budget_status": art.get("budget_status"),
                "acceptance_status": (art.get("acceptance") or {}).get("accepted"),
                "store_content_sha256": art.get("store_content_sha256"),
                "artifact_sha256": file_sha256(p),
                "artifact_file_sha256": file_sha256(p),
                "artifact_bytes": p.stat().st_size,
                "exact_thresh": None}
    if art.get("threshold") is None:
        raise ValueError("v1 gate has no threshold")
    if not allow_legacy:
        raise ValueError(
            f"refusing legacy v1 gate {path} by default (threshold-only, no feature/digest); "
            f"use a gate_v2 artifact or pass --allow-legacy-gate explicitly")
    from provenance import check_gate_artifact
    chk = check_gate_artifact(path, getattr(mem, "_source_path", "") or "", mem=mem)
    return {"schema": "v1_legacy", "feature": "top1_mean",
            "threshold": float(art["threshold"]), "thresholds_by_len": {},
            "threshold_policy": "global", "budget_status": "legacy",
            "acceptance_status": None, "store_content_sha256": None,
            "artifact_sha256": file_sha256(p), "artifact_file_sha256": file_sha256(p),
            "artifact_bytes": p.stat().st_size,
            "legacy_gate_status": "ok" if chk.get("ok") else "stale",
            "legacy_gate_reasons": chk.get("reasons", []),
            "exact_thresh": None}


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    den = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)
    return [round(max(0.0, (c - h) / den), 4), round(min(1.0, (c + h) / den), 4)]


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n) * 2
    return min(1.0, p)


def _bin(n):
    n = int(n)
    if n < 8: return "<8"
    if n < 16: return "8-16"
    if n < 32: return "16-32"
    if n < 64: return "32-64"
    return "64+"


def book_bootstrap_ci(rows, base_rows=None, n_boot=2000, seed=1234):
    books = sorted({str(r["book"]) for r in rows if r.get("book") is not None})
    if not books:
        return None, None
    by = {b: [r for r in rows if str(r["book"]) == b] for b in books}
    rng = random.Random(seed)
    diffs, macros = [], []
    for _ in range(int(n_boot)):
        sample = [rng.choice(books) for _ in books]
        if base_rows is not None:
            d = 0.0
            for b in sample:
                for r in by[b]:
                    br = base_rows.get(r["id"])
                    if br is not None:
                        d += (r["correct"] - br["correct"]) / max(len(rows), 1)
            diffs.append(d)
        ms = []
        for b in sample:
            rs = by[b]
            ms.append(sum(x["correct"] for x in rs) / max(len(rs), 1))
        macros.append(float(np.mean(ms)))
    out = {"macro_ci": [round(float(np.quantile(macros, 0.025)), 4),
                        round(float(np.quantile(macros, 0.975)), 4)]}
    if base_rows is not None:
        out["paired_diff_ci"] = [round(float(np.quantile(diffs, 0.025)), 4),
                                 round(float(np.quantile(diffs, 0.975)), 4)]
    return out, books


def evaluate_brain(cortex, mem, tasks, gate, alpha=0.2, exact_thresh=None,
                   exact_store=None, label=""):
    t0 = time.time()
    brain = OwnBrain(cortex, memory_path=None, gate_threshold=gate.get("threshold"),
                     gate_feature=gate.get("feature", "margin38"),
                     gate_thresholds_by_len=gate.get("thresholds_by_len") or None)
    brain.memory = mem
    if exact_store:
        ex = EpisodicMemory.load(exact_store, cortex.device)
        brain.exact_memory = ex
        brain.exact_memory_path = str(exact_store)
        brain._recompute_exact_overlap_min()
    rows = []
    for t in tasks:
        st_rows, best = candidate_scores(cortex, t["prompt"], t["candidates"], brain=brain,
                                         alpha=alpha, normalize=True, exact_thresh=exact_thresh)
        gate_vals = [float(r.get("gate", 0.0)) for r in st_rows]
        used = bool(st_rows and any(float(r.get("alpha_eff", 0.0)) > 0 for r in st_rows))
        exact_used = bool(st_rows and any(bool(r.get("exact_used", False)) for r in st_rows))
        ptok = t.get("meta", {}).get("prompt_token_len")
        if ptok is None:
            ptok = len(cortex.encode(t["prompt"]))
        rows.append({"id": t["id"], "book": t.get("meta", {}).get("book"),
                     "group": t.get("group"), "answer": int(t["answer"]),
                     "pred": best, "correct": int(best == int(t["answer"])),
                     "prompt_len": int(ptok), "len_bin": _bin(ptok),
                     "gate": round(float(np.mean(gate_vals)), 4) if gate_vals else 0.0,
                     "used": used, "exact_used": exact_used,
                     "changed": False, "delta_correct": 0,
                     "exact_policy": "off" if exact_thresh is None else "on",
                     "exact_thresh": exact_thresh,
                     "scores": [round(float(r["score"]), 4) for r in st_rows]})
    return {"label": label, "rows": rows, "elapsed_s": round(time.time() - t0, 2)}


def summarize(rows, base_rows=None):
    by_book = {}
    for r in rows:
        b = by_book.setdefault(str(r["book"]), {"k": 0, "n": 0, "used": 0, "changed": 0})
        b["n"] += 1; b["k"] += r["correct"]; b["used"] += int(r.get("used", False))
        b["changed"] += int(r.get("changed", False))
    for b, v in by_book.items():
        v["acc"] = round(v["k"] / v["n"], 4) if v["n"] else 0.0
        v["wilson"] = wilson(v["k"], v["n"])
    bk = [v["acc"] for v in by_book.values() if v["n"]]
    macro = float(np.mean(bk)) if bk else 0.0
    micro = sum(r["correct"] for r in rows) / max(len(rows), 1)
    flips_up = flips_dn = 0
    if base_rows is not None:
        for r in rows:
            br = base_rows.get(r["id"])
            if br is not None:
                if r["correct"] > br["correct"]: flips_up += 1
                if r["correct"] < br["correct"]: flips_dn += 1
    by_len = {}
    for r in rows:
        lb = r.get("len_bin", _bin(r.get("prompt_len", 0)))
        x = by_len.setdefault(lb, {"n": 0, "used": 0, "exact_used": 0, "correct": 0})
        x["n"] += 1; x["correct"] += r["correct"]
        x["used"] += int(r.get("used", False)); x["exact_used"] += int(r.get("exact_used", False))
    for v in by_len.values():
        v["fire_rate"] = round(v["used"] / v["n"], 4) if v["n"] else 0.0
        v["exact_rate"] = round(v["exact_used"] / v["n"], 4) if v["n"] else 0.0
    boot, books = book_bootstrap_ci(rows, base_rows) if len(by_book) > 1 else (None, None)
    n = len(rows)
    p_obs = micro
    mde_pp = round(2.8 * math.sqrt(2 * max(p_obs * (1 - p_obs), 0.01) / max(n, 1)) * 100, 2)
    out = {
        "n": n, "micro": round(micro, 4), "micro_k": sum(r["correct"] for r in rows),
        "micro_wilson": wilson(sum(r["correct"] for r in rows), n),
        "macro_per_book": round(macro, 4), "per_book": by_book,
        "used": sum(int(r.get("used", False)) for r in rows),
        "used_rate": round(sum(int(r.get("used", False)) for r in rows) / max(n, 1), 4),
        "exact_used": sum(int(r.get("exact_used", False)) for r in rows),
        "changed_vs_base": sum(int(r.get("changed", False)) for r in rows) if base_rows is not None else None,
        "flips_up": flips_up, "flips_down": flips_dn,
        "mcnemar_p": mcnemar_exact(flips_up, flips_dn) if base_rows is not None else None,
        "mde_pp_approx": mde_pp,
        "by_len_bin": by_len,
    }
    if boot:
        out.update(boot)
    return out


def filter_mem(mem, exclude_doc=None):
    if exclude_doc is None:
        return mem
    keep = mem.doc_ids != int(exclude_doc)
    if bool(keep.all()):
        return mem
    new = EpisodicMemory(mem.dim, mem.device, max_items=mem.max_items,
                         key_mode=mem.key_mode, sdr_k=mem.sdr_k, overflow=mem.overflow)
    new.keys = mem.keys[keep].clone()
    new.vals = mem.vals[keep].clone()
    new.surprises = mem.surprises[keep].clone()
    new.doc_ids = mem.doc_ids[keep].clone()
    new.meta = dict(mem.meta)
    new.cap_saved = getattr(mem, "cap_saved", mem.max_items)
    new.cap_origin = getattr(mem, "cap_origin", "saved")
    return new


def annotate_changed(rows, base_rows):
    out = []
    for r in rows:
        r = dict(r)
        br = base_rows.get(r["id"])
        if br is not None:
            r["changed"] = bool(br["pred"] != r["pred"])
            r["delta_correct"] = int(r["correct"]) - int(br["correct"])
        out.append(r)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default=str(ROOT / "eval_x10_tasks.jsonl"))
    ap.add_argument("--splits", default=str(ROOT / "configs/x10_eval_splits.json"))
    ap.add_argument("--store", default=str(ROOT / "cortex_v2/episodic_memory_16k_x10_compressed.pt"))
    ap.add_argument("--gate", default=str(ROOT / "cortex_v2/memory_gate_16k_x10_compressed_v2.json"))
    ap.add_argument("--allow-legacy-gate", action="store_true",
                    help="explicitly allow a v1 threshold-only gate (default: refuse)")
    ap.add_argument("--store-1x", default=str(ROOT / "cortex_v2/episodic_memory_16k_compressed.pt"))
    ap.add_argument("--gate-1x", default=str(ROOT / "cortex_v2/memory_gate_16k_compressed.json"))
    ap.add_argument("--exact-store", default=None,
                    help="optional raw exact channel store for dual-channel exact eval")
    ap.add_argument("--modes", default="base,gated")
    ap.add_argument("--split", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--exact-policy", choices=("off", "on"), default="off")
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    t0 = time.time()
    splits_path = Path(args.splits)
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    tasks = load_tasks(args.tasks, split=args.split, limit=args.limit)
    tasks_sha = file_sha256(args.tasks)
    meta_path = Path(args.tasks).with_suffix(".meta.json")
    tm = {}
    if meta_path.exists():
        tm = json.loads(meta_path.read_text(encoding="utf-8"))
        if tm.get("task_sha256") and tm["task_sha256"] != tasks_sha:
            raise RuntimeError("task file sha mismatch vs meta sidecar")
        if tm.get("split_sha256") and tm["split_sha256"] != file_sha256(splits_path):
            raise RuntimeError("task meta split sha mismatch vs splits config")
    cortex = OwnCortex(ROOT / "runs/abl_16k_fullkv_gelu_full/best.pt", device=args.device)
    mem = EpisodicMemory.load(args.store, cortex.device)
    gate = load_gate(args.gate, mem, strict=True, allow_legacy=args.allow_legacy_gate)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    brain_probe = OwnBrain(cortex, memory_path=None, gate_threshold=None)
    exact_thresh = brain_probe.exact_sim_thresh if args.exact_policy == "on" else None
    base = evaluate_brain(cortex, mem, tasks, {**gate, "threshold": None},
                          alpha=0.0, exact_thresh=None, label="base")
    base_rows = {r["id"]: r for r in base["rows"]}
    results = {"base": {"rows": base["rows"], "metrics": summarize(base["rows"]),
                        "elapsed_s": base["elapsed_s"]}}
    mode_specs = {"gated": (mem, gate, 0.2, args.exact_store),
                  "ungated": (mem, {**gate, "threshold": None, "thresholds_by_len": {}},
                              0.2, args.exact_store)}
    for m in modes:
        if m not in mode_specs:
            continue
        mm, gg, aa, exs = mode_specs[m]
        r = evaluate_brain(cortex, mm, tasks, gg, alpha=aa, exact_thresh=exact_thresh,
                           exact_store=exs, label=m)
        r["rows"] = annotate_changed(r["rows"], base_rows)
        results[m] = {"rows": r["rows"], "metrics": summarize(r["rows"], base_rows),
                      "elapsed_s": r["elapsed_s"]}
    if "lobo" in modes:
        t1 = time.time()
        docs = dict(mem.meta.get("docs") or {})
        book_to_doc = {str(info.get("id")): int(did) for did, info in docs.items()}
        lobo_rows, skipped = [], 0
        cache_did, cache_mem, lobo_brain = object(), None, None
        t1 = time.time()
        for t in tasks:
            bid = str(t.get("meta", {}).get("book", "")).replace("pg", "")
            did = book_to_doc.get(bid)
            if did is None:
                skipped += 1
                continue
            if did != cache_did:
                cache_did, cache_mem = did, filter_mem(mem, did)
                lobo_brain = OwnBrain(cortex, memory_path=None,
                                      gate_threshold=gate.get("threshold"),
                                      gate_feature=gate.get("feature", "margin38"),
                                      gate_thresholds_by_len=gate.get("thresholds_by_len") or None)
                lobo_brain.memory = cache_mem
            st_rows, best = candidate_scores(cortex, t["prompt"], t["candidates"],
                                             brain=lobo_brain, alpha=0.2, normalize=True,
                                             exact_thresh=exact_thresh)
            ptok = t.get("meta", {}).get("prompt_token_len") or len(cortex.encode(t["prompt"]))
            used = bool(st_rows and any(float(r.get("alpha_eff", 0.0)) > 0 for r in st_rows))
            eused = bool(st_rows and any(bool(r.get("exact_used", False)) for r in st_rows))
            lobo_rows.append({
                "id": t["id"], "book": t.get("meta", {}).get("book"),
                "group": t.get("group"), "answer": int(t["answer"]),
                "pred": best, "correct": int(best == int(t["answer"])),
                "prompt_len": int(ptok), "len_bin": _bin(ptok),
                "gate": round(float(np.mean([r.get("gate", 0.0) for r in st_rows])), 4),
                "used": used, "exact_used": eused, "changed": False, "delta_correct": 0,
                "exact_policy": "off" if exact_thresh is None else "on",
                "exact_thresh": exact_thresh,
                "scores": [round(float(r["score"]), 4) for r in st_rows]})
        lobo_rows = annotate_changed(lobo_rows, base_rows)
        results["lobo"] = {"rows": lobo_rows, "metrics": summarize(lobo_rows, base_rows),
                           "skipped_no_store_doc": skipped,
                           "elapsed_s": round(time.time() - t1, 2)}
    if "1x_gated" in modes:
        mem1 = EpisodicMemory.load(args.store_1x, cortex.device)
        gate1 = load_gate(args.gate_1x, mem1, strict=False, allow_legacy=True)
        r = evaluate_brain(cortex, mem1, tasks, gate1, alpha=0.2,
                           exact_thresh=exact_thresh, label="1x_gated")
        r["rows"] = annotate_changed(r["rows"], base_rows)
        results["1x_gated"] = {"rows": r["rows"], "metrics": summarize(r["rows"], base_rows),
                               "gate": gate1, "elapsed_s": r["elapsed_s"]}
    gate_blk = dict(gate)
    gate_blk["file"] = str(args.gate)
    if args.exact_store:
        gate_blk["exact_store"] = str(args.exact_store)
        gate_blk["exact_store_sha256"] = file_sha256(args.exact_store)
    code_hashes = {f: file_sha256(ROOT / f) for f in CODE_FILES}
    verdicts = {}
    for m, v in results.items():
        if m == "base":
            continue
        met = v["metrics"]
        ci = met.get("paired_diff_ci")
        p = met.get("mcnemar_p")
        sig = bool(ci is not None and p is not None and ci[0] > 0 and p < 0.05)
        claim8 = bool(ci is not None and p is not None and ci[0] >= 0.08 and p < 0.05)
        verdicts[m] = {
            "paired_diff_ci": ci, "mcnemar_p": p,
            "significant_positive": sig,
            "meets_8pp_gain_claim": claim8,
            "claim": ("memory benefit (>=+8pp, CI lower>=8pp, p<.05)" if claim8 else
                      ("statistically positive but below +8pp bar" if sig else
                       "no measurable memory benefit / not significant")),
        }
    out = {
        "protocol": "x10_eval_v3",
        "split": args.split, "limit": args.limit, "modes": modes,
        "exact_policy": args.exact_policy,
        "gate": gate_blk,
        "code_hashes": code_hashes,
        "verdict": {"basis": "paired book-cluster bootstrap CI + exact McNemar; +8pp pre-registered bar",
                    "modes": verdicts},
        "results": results,
        "provenance": build_provenance(
            store=store_block(mem, args.store),
            gate=gate_blk,
            tasks={"path": str(args.tasks), "sha256": tasks_sha,
                   "counts": {g: sum(1 for t in tasks if t.get("group") == g)
                              for g in sorted(set(t.get("group") for t in tasks))},
                   "meta": tm},
            splits={"path": str(args.splits), "sha256": file_sha256(args.splits),
                    "config": splits},
            cortex={"checkpoint": str(cortex.checkpoint_path),
                    "checkpoint_sha256": file_sha256(cortex.checkpoint_path),
                    "lora_path": getattr(cortex, "lora_path", None),
                    "lora_sha256": file_sha256(getattr(cortex, "lora_path", "") or ""),
                    "lora_loaded": bool(getattr(cortex, "lora_loaded", False)),
                    "tokenizer_sha256": file_sha256(cortex.tok_path)},
            pools={"task_sha256": tasks_sha, "split_sha256": file_sha256(args.splits),
                   "gate_pools": (json.loads(Path(args.gate).read_text(encoding="utf-8")).get("pools")
                                  if Path(args.gate).exists() else None)},
            metrics={m: v["metrics"] for m, v in results.items()},
            command="python3.13 eval_x10.py " + " ".join(sys.argv[1:])),
        "elapsed_s": round(time.time() - t0, 1),
    }
    if args.out:
        _atomic_write_json(out, Path(args.out), allow_protected_write=True)
        print(f"[eval_x10] wrote {args.out} modes={list(results)} tasks={len(tasks)} "
              f"gate_schema={gate.get('schema')} budget_status={gate.get('budget_status')} "
              f"elapsed={out['elapsed_s']}s")
    for m, v in results.items():
        met = v["metrics"]
        print(f"[{m}] n={met['n']} micro={met['micro_k']}/{met['n']}={met['micro']:.4f} "
              f"wilson={met['micro_wilson']} macro={met['macro_per_book']:.4f} "
              f"macro_ci={met.get('macro_ci')} used={met['used']} "
              f"changed={met['changed_vs_base']} flips=+{met['flips_up']}/-{met['flips_down']} "
              f"p={met['mcnemar_p']} diff_ci={met.get('paired_diff_ci')} mde≈{met['mde_pp_approx']}pp")


if __name__ == "__main__":
    main()
