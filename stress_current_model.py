"""Stress test the current BioBrain chat model (direct, under 3 min GPU).

Exercises the active runtime used by chat.py:
  cortex runs/abl_16k_fullkv_gelu_full/best.pt (+sleep_lora)
  memory cortex_v2/episodic_memory_16k_compressed.pt
  exact  cortex_v2/episodic_memory_16k_sleepraw.pt
  gate   cortex_v2/memory_gate_16k_compressed.json (v1 top1_mean, .5208)
"""
from __future__ import annotations

import json
import math
import random
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path

import torch

ROOT = Path(r"C:\Users\User\OneDrive\Desktop\Experiment")
sys.path.insert(0, str(ROOT))
from cortex_v2 import OwnCortex, OwnBrain
from span_store import SpanStore, cortex_fingerprint

OUT = ROOT / "council/runs/2026-12-22_root_x10/stress_results.json"
CKPT = ROOT / "runs/abl_16k_fullkv_gelu_full/best.pt"
MEM = ROOT / "cortex_v2/episodic_memory_16k_compressed.pt"
EXACT = ROOT / "cortex_v2/episodic_memory_16k_sleepraw.pt"
GATE = ROOT / "cortex_v2/memory_gate_16k_compressed.json"
SPAN1 = ROOT / "cortex_v2/span_memory_16k.pt"

results = {"started": time.strftime("%Y-%m-%dT%H:%M:%S"), "errors": []}


def pct(vals, p):
    if not vals:
        return None
    s = sorted(vals)
    return float(s[min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1))))) ])


def timeit(fn):
    t0 = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - t0


def main():
    t_all = time.time()
    # ---------- 1. startup ----------
    t0 = time.perf_counter()
    cortex = OwnCortex(CKPT)
    load_cortex = time.perf_counter() - t0
    t0 = time.perf_counter()
    gate_art = json.loads(GATE.read_text())
    brain = OwnBrain(cortex, memory_path=MEM, exact_memory_path=EXACT,
                     gate_threshold=float(gate_art["threshold"]),
                     gate_feature="top1_mean", allow_protected_write=False)
    load_brain = time.perf_counter() - t0
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        alloc = torch.cuda.memory_allocated() / 1e6
        reserved = torch.cuda.memory_reserved() / 1e6
    else:
        alloc = reserved = 0.0
    results["startup"] = {
        "cortex_load_s": round(load_cortex, 2), "brain_load_s": round(load_brain, 2),
        "ctx": int(cortex.max_ctx), "V": int(cortex.V), "d": int(cortex.d),
        "lora_loaded": bool(cortex.lora_loaded),
        "episodes": len(brain.memory), "docs": len(brain.docs),
        "exact_rows": None if brain.exact_memory is None else len(brain.exact_memory),
        "gate_feature": brain.gate_feature, "gate_threshold": brain.gate_threshold,
        "channel_status": dict(brain.channel_status),
        "warnings": list(brain.load_warnings),
        "vram_alloc_MB": round(alloc, 1), "vram_reserved_MB": round(reserved, 1),
    }
    print("[stress] startup", json.dumps(results["startup"], default=str), flush=True)

    # load span opt-in channel separately for recall stress
    span = None
    try:
        fp = cortex_fingerprint(CKPT, ROOT / "corpus_v2/bpe_16k.json")
        span = SpanStore.load(SPAN1, expected_fingerprint=fp)
    except Exception as e:
        results["errors"].append(f"span load: {type(e).__name__}: {e}")

    tokenizer = cortex.tok
    docs_tokens = {d: span.tokens[d] for d in span.doc_ids} if span is not None else {}

    # ---------- 2. generation stress ----------
    gen = {"n": 0, "ok": 0, "latencies": [], "outputs_empty": 0, "errors": []}
    rng = random.Random(123)
    prompts = []
    if docs_tokens:
        for d in span.doc_ids:
            arr = docs_tokens[d]
            for _ in range(4):
                p = rng.randrange(40, len(arr) - 30)
                prompts.append(tokenizer.decode([int(x) for x in arr[p - 64:p]]))
    val_path = ROOT / "corpus_v2/val.txt"
    if val_path.exists():
        txt = val_path.read_text(encoding="utf-8", errors="ignore")
        for s in txt.split(". ")[:20]:
            if len(s.strip()) > 80:
                prompts.append(s.strip()[:400] + ".")
    edge_prompts = ["", " ", "\n", "éñ漢字🙂", "a" * 5000,
                    ("The quick brown fox. " * 200),
                    tokenizer.decode([int(x) for x in list(range(100, 1100))])]  # >256 ctx
    prompts.extend(edge_prompts)
    for pi, p in enumerate(prompts):
        gen["n"] += 1
        try:
            out, dt = timeit(lambda: brain.generate_text(
                p, tokens=16, temperature=0.0, use_memory=True))
            gen["latencies"].append(dt)
            if isinstance(out, str):
                gen["ok"] += 1
                if len(out.strip()) == 0:
                    gen["outputs_empty"] += 1
            else:
                gen["errors"].append(f"prompt {pi}: non-str output")
        except Exception as e:
            gen["errors"].append(f"prompt {pi}: {type(e).__name__}: {e}")
    # determinism (same stored prompt greedy twice)
    det = None
    if prompts:
        try:
            a = brain.generate_text(prompts[0], tokens=32, temperature=0.0, use_memory=True)
            b = brain.generate_text(prompts[0], tokens=32, temperature=0.0, use_memory=True)
            det = (a == b)
            gen["deterministic_greedy"] = det
        except Exception as e:
            gen["errors"].append(f"determinism: {e}")
    # throughput: 5 runs, 64 new tokens, 128-token prompt (greedy)
    thr = {}
    if docs_tokens:
        arr = docs_tokens[0]
        pr = tokenizer.decode([int(x) for x in arr[256:384]])
        try:
            lats = []
            for _ in range(5):
                _, dt = timeit(lambda: brain.generate_text(pr, tokens=64, temperature=0.0, use_memory=True))
                lats.append(dt)
            med = statistics.median(lats)
            thr = {"runs": 5, "new_tokens": 64, "median_s": round(med, 3),
                   "tokens_per_s": round(64 / med, 1) if med > 0 else None}
        except Exception as e:
            gen["errors"].append(f"throughput: {type(e).__name__}: {e}")
    # extreme parameters
    param_ok = 0
    for kwargs in ({"tokens": 1, "temperature": 0.0}, {"tokens": 0, "temperature": 0.0},
                   {"tokens": 8, "temperature": 0.0, "top_k": 1},
                   {"tokens": 8, "temperature": 1.2, "top_k": 5, "repetition_penalty": 5.0}):
        try:
            out = brain.generate_text(prompts[0] if prompts else "test", use_memory=True, **kwargs)
            if isinstance(out, str):
                param_ok += 1
        except Exception as e:
            gen["errors"].append(f"params {kwargs}: {type(e).__name__}: {e}")
    gen["param_variants_ok"] = f"{param_ok}/4"
    gen["p50_s"] = round(pct(gen["latencies"], 50) or 0, 3)
    gen["p95_s"] = round(pct(gen["latencies"], 95) or 0, 3)
    gen["max_s"] = round(max(gen["latencies"]) if gen["latencies"] else 0, 3)
    gen["total_s"] = round(sum(gen["latencies"]), 2)
    gen["throughput"] = thr
    gen["latencies"] = [round(x, 3) for x in gen["latencies"]]
    results["generation"] = gen
    print("[stress] generation", {k: gen[k] for k in ("n", "ok", "errors", "p50_s", "p95_s",
                                                       "max_s", "throughput", "param_variants_ok")}, flush=True)

    # ---------- 3. context-length stress ----------
    ctx_res = []
    if docs_tokens:
        arr = docs_tokens[0]
        for n in (1, 8, 64, 128, 255, 256, 257, 512, 1024, 2048):
            if n > len(arr):
                continue
            text = tokenizer.decode([int(x) for x in arr[100:100 + n]])
            enc_len = len(cortex.encode(text))
            try:
                out, dt = timeit(lambda: brain.generate_text(text, tokens=8, temperature=0.0, use_memory=True))
                ctx_res.append({"req_tokens": n, "encoded_len": enc_len,
                                "sec": round(dt, 3), "out_len": len(out), "ok": True})
            except Exception as e:
                ctx_res.append({"req_tokens": n, "encoded_len": enc_len, "ok": False,
                                "error": f"{type(e).__name__}: {e}"})
                results["errors"].append(f"ctx {n}: {type(e).__name__}: {e}")
    results["context"] = ctx_res
    print("[stress] context", [(c["req_tokens"], c["encoded_len"], c["sec"], c["ok"]) for c in ctx_res], flush=True)

    # ---------- 4. gate stress ----------
    gate_res = {"n": 0, "fired": 0, "errors": [], "latencies": []}
    try:
        gate_inputs = []
        for d in (span.doc_ids if span is not None else []):
            arr = docs_tokens[d]
            for _ in range(12):
                p = rng.randrange(20, len(arr) - 5)
                gate_inputs.append(tokenizer.decode([int(x) for x in arr[p - 12:p]]))
        gate_inputs += ["", "a", "short", "\n", " ".join(["word"] * 400)]
        for gi, g in enumerate(gate_inputs):
            try:
                ids = cortex.encode(g)
                cur = ids[-cortex.max_ctx:] if ids else [0]
                h, _ = cortex.hidden_logits(cur)
                ok, score = brain.gate_use(h, prompt_len=len(ids))
                gate_res["n"] += 1
                if ok:
                    gate_res["fired"] += 1
            except Exception as e:
                gate_res["errors"].append(f"gate {gi}: {type(e).__name__}: {e}")
    except Exception as e:
        gate_res["errors"].append(f"gate setup: {type(e).__name__}: {e}")
    gate_res["fire_rate"] = round(gate_res["fired"] / max(gate_res["n"], 1), 3)
    results["gate"] = gate_res
    print("[stress] gate", {k: gate_res[k] for k in ("n", "fired", "fire_rate", "errors")}, flush=True)

    # ---------- 5. exact vs span recall stress ----------
    rec = {}
    if span is not None:
        for label, plen, lo, hi in (("midblock_32", 32, 48, 7800), ("long_300", 300, 300, 7800)):
            res = {"n": 0, "span_ok": 0, "span_amb": 0, "hidden_ok": 0, "errors": []}
            t0 = time.perf_counter()
            for _ in range(120):
                d = rng.choice(span.doc_ids)
                arr = docs_tokens[d]
                p = rng.randrange(lo, min(hi, len(arr) - 20))
                ids = [int(x) for x in arr[p - plen:p]]
                exp = [int(x) for x in arr[p:p + 12]]
                res["n"] += 1
                try:
                    sr = span.recall(ids, max_tokens=12, min_suffix=12, prefer_doc=d)
                    if sr["reason"] == "span" and sr["tokens"] == exp:
                        res["span_ok"] += 1
                    elif sr["reason"] == "ambiguous":
                        res["span_amb"] += 1
                    hk = brain._exact_hidden_token(ids)
                    if hk == exp[0]:
                        res["hidden_ok"] += 1
                except Exception as e:
                    res["errors"].append(f"{type(e).__name__}: {e}")
            res["sec"] = round(time.perf_counter() - t0, 3)
            res["qps"] = round(res["n"] / res["sec"], 1) if res["sec"] > 0 else None
            rec[label] = res
    results["recall"] = rec
    print("[stress] recall", json.dumps(rec), flush=True)

    # ---------- 6. scratch write/save/load stress ----------
    wres = {}
    tmpdir = Path(tempfile.mkdtemp(prefix="bb_stress_"))
    try:
        from live import store_content_sha256
        sb = OwnBrain(cortex, memory_path=None, gate_threshold=None, allow_protected_write=True)
        t0 = time.perf_counter()
        read_stats = []
        if span is not None:
            for d in span.doc_ids[:2]:
                toks = [int(x) for x in docs_tokens[d][:4096]]
                st = sb.read_tokens(toks, doc_id=d, provenance={"source": "stress", "id": str(d)})
                read_stats.append({"doc": d, "n": st["n"], "eps": len(sb.memory)})
        read_s = time.perf_counter() - t0
        p = tmpdir / "scratch_stress.pt"
        t0 = time.perf_counter()
        sb.save(p, allow_protected_write=True)
        save_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        rb = OwnBrain(cortex, memory_path=p, gate_threshold=None)
        load_s = time.perf_counter() - t0
        wres = {"read": read_stats, "read_s": round(read_s, 2),
                "episodes": len(sb.memory), "docs": len(sb.docs),
                "save_s": round(save_s, 2), "load_s": round(load_s, 2),
                "size_bytes": p.stat().st_size,
                "reload_episodes": len(rb.memory), "reload_docs": len(rb.docs),
                "content_sha_match": store_content_sha256(sb.memory) == store_content_sha256(rb.memory),
                "manifest_loaded": rb.channel_status.get("manifest")}
    except Exception as e:
        wres = {"error": f"{type(e).__name__}: {e}"}
        results["errors"].append(f"scratch write/save: {type(e).__name__}: {e}")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    results["scratch_write_save"] = wres
    print("[stress] scratch", json.dumps(wres, default=str), flush=True)

    # ---------- 7. final resources ----------
    if torch.cuda.is_available():
        results["peak"] = {
            "vram_peak_alloc_MB": round(torch.cuda.max_memory_allocated() / 1e6, 1),
            "vram_peak_reserved_MB": round(torch.cuda.max_memory_reserved() / 1e6, 1),
        }
    results["elapsed_s"] = round(time.time() - t_all, 1)
    results["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[stress] elapsed", results["elapsed_s"], "peak", results.get("peak"), "errors", len(results["errors"]), flush=True)


if __name__ == "__main__":
    main()
