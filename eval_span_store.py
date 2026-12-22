"""Evaluate SpanStore v4 on the real 1x and 10x span artifacts.

Checks: mid-block recall, >256-token prompt recall, 420-token chained recall,
held-out val false-trigger at L=12/L=8, save/load roundtrip, speed/size, and
(optionally) a 1x comparison against hidden-state exact recall.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
import sys
sys.path.insert(0, str(ROOT))

from span_store import SpanStore, cortex_fingerprint, VERSION

RUN = ROOT / "council/runs/2026-12-22_root_x10"


def _match_cont(arr, prompt_start, p, use_tokens=16):
    return [int(x) for x in arr[p:p + use_tokens]]


def eval_artifact(label, path, tok, val_tokens, rng):
    t0 = time.time()
    fp = cortex_fingerprint(ROOT / "runs/abl_16k_fullkv_gelu_full/best.pt",
                            ROOT / "corpus_v2/bpe_16k.json")
    ss = SpanStore.load(path, expected_fingerprint=fp)
    load_s = time.time() - t0
    idx = ss._ensure_index()
    idx_s = ss._index_time or 0.0
    out = {"path": str(path.relative_to(ROOT)), "bytes": path.stat().st_size,
           "docs": ss.n_docs, "tokens": len(ss), "content_sha256": ss.content_sha256(),
           "load_s": round(load_s, 3), "index_s": round(idx_s, 3),
           "index_keys": len(idx), "version": VERSION}

    # 1) mid-block prompts (random offsets, prompt len 32)
    n_mid = ok_mid = ok_mid_pref = amb_mid = 0
    for d in ss.doc_ids:
        arr = ss.tokens[d]
        for _ in range(15):
            p = rng.randrange(48, len(arr) - 24)
            prompt = arr[p - 32:p].tolist()
            exp = _match_cont(arr, p - 32, p, 16)
            r = ss.recall(prompt, max_tokens=16, min_suffix=12)
            n_mid += 1
            if r["reason"] == "ambiguous":
                amb_mid += 1
            if r["reason"] == "span" and r["tokens"] == exp:
                ok_mid += 1
            r2 = ss.recall(prompt, max_tokens=16, min_suffix=12, prefer_doc=d)
            if r2["reason"] == "span" and r2["tokens"] == exp:
                ok_mid_pref += 1
    out["midblock_32"] = {"n": n_mid, "exact": ok_mid,
                          "rate": round(ok_mid / max(n_mid, 1), 4),
                          "ambiguous": amb_mid,
                          "exact_with_prefer_doc": ok_mid_pref,
                          "rate_with_prefer_doc": round(ok_mid_pref / max(n_mid, 1), 4)}

    # 2) long >256-token prompt
    n_long = ok_long = 0
    for d in ss.doc_ids:
        arr = ss.tokens[d]
        for _ in range(8):
            p = rng.randrange(300, len(arr) - 24)
            prompt = arr[p - 300:p].tolist()
            r = ss.recall(prompt, max_tokens=16, min_suffix=12)
            n_long += 1
            if r["reason"] == "span" and r["tokens"] == _match_cont(arr, p, p, 16):
                ok_long += 1
    out["long_300_prompt"] = {"n": n_long, "exact": ok_long,
                              "rate": round(ok_long / max(n_long, 1), 4)}

    # 3) chained continuation: 420 tokens in 48-token steps, growing prompt
    n_chain = ok_chain = amb_chain = 0
    chain_lens = []
    for d in ss.doc_ids:
        arr = ss.tokens[d]
        start = rng.randrange(300, 600)
        p = start
        prompt = arr[p - 120:p].tolist()
        got = []
        while len(got) < 420 and p < len(arr):
            r = ss.recall(prompt, max_tokens=min(48, 420 - len(got)), min_suffix=12,
                          prefer_doc=d)
            if r["reason"] == "ambiguous":
                amb_chain += 1
                break
            if r["reason"] != "span" or not r["tokens"]:
                break
            got.extend(r["tokens"])
            prompt = (prompt + r["tokens"])[-700:]
            p += len(r["tokens"])
        exp = arr[start:start + 420].tolist()
        n_chain += 1
        chain_lens.append(len(got))
        if got == exp:
            ok_chain += 1
    out["chained_420"] = {"n": n_chain, "exact": ok_chain,
                          "rate": round(ok_chain / max(n_chain, 1), 4),
                          "ambiguous_steps": amb_chain,
                          "prompt_len": 120,
                          "min_len": min(chain_lens) if chain_lens else 0,
                          "prefer_doc": True}

    # 4) held-out val false-trigger (first 4000 prompt positions in val stream)
    trig = {}
    if val_tokens is not None and len(val_tokens) > 5000:
        starts = [random.Random(7).randrange(40, len(val_tokens) - 8) for _ in range(1)]
        # deterministic evenly spaced sample of 2000 positions
        step = max(1, (len(val_tokens) - 40) // 2000)
        positions = list(range(40, len(val_tokens) - 8, step))[:2000]
        for ms in (12, 8):
            hits = 0
            t1 = time.time()
            for p in positions:
                prompt = val_tokens[p - ms:p]
                r = ss.recall(prompt, max_tokens=8, min_suffix=ms)
                if r["reason"] != "none":
                    hits += 1
            trig[f"L{ms}"] = {"n": len(positions), "hits": hits,
                              "rate": round(hits / max(len(positions), 1), 5),
                              "seconds": round(time.time() - t1, 3)}
        out["val_false_trigger"] = trig
    return ss, out


def eval_1x_cortex_compare(ss1, tok):
    """Compare hidden-exact-only vs span on mid-block and >256-token prompts."""
    try:
        from cortex_v2 import OwnCortex, OwnBrain
        cortex = OwnCortex(ROOT / "runs/abl_16k_fullkv_gelu_full/best.pt")
        b = OwnBrain(cortex,
                     memory_path=ROOT / "cortex_v2/episodic_memory_16k_compressed.pt",
                     exact_memory_path=ROOT / "cortex_v2/episodic_memory_16k_sleepraw.pt",
                     gate_threshold=0.5208,
                     span_memory_path=ROOT / "cortex_v2/span_memory_16k.pt")
        rng = random.Random(99)
        res = {"cortex": "runs/abl_16k_fullkv_gelu_full/best.pt", "channel_status": dict(b.channel_status)}
        for label, plen, lo, hi in (("midblock_32", 32, 48, 7000), ("long_300", 300, 300, 7000)):
            n = hit_hidden = hit_span = ok_span = 0
            for d in ss1.doc_ids:
                arr = ss1.tokens[d]
                for _ in range(6):
                    p = rng.randrange(lo, min(hi, len(arr) - 20))
                    prompt = arr[p - plen:p].tolist()
                    exp = arr[p:p + 12].tolist()
                    n += 1
                    r_no = b.exact_recall(prompt, max_tokens=12, use_span=False)
                    if r_no["reason"] == "hidden_exact":
                        hit_hidden += 1
                    r_sp = b.exact_recall(prompt, max_tokens=12, use_span=True)
                    if r_sp["reason"] == "span":
                        hit_span += 1
                        if r_sp["tokens"][:12] == exp:
                            ok_span += 1
            res[label] = {"n": n, "hidden_exact": hit_hidden, "span": hit_span,
                          "span_exact": ok_span}
        return res
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--span-1x", default=str(ROOT / "cortex_v2/span_memory_16k.pt"))
    ap.add_argument("--span-x10", default=str(ROOT / "cortex_v2/span_memory_16k_x10.pt"))
    ap.add_argument("--out", default=str(RUN / "span_eval_results.json"))
    ap.add_argument("--cortex-compare", action="store_true", default=True)
    args = ap.parse_args()
    tok = Tokenizer.from_file(str(ROOT / "corpus_v2/bpe_16k.json"))
    val_tokens = None
    vp = ROOT / "corpus_v2/val.txt"
    if vp.exists():
        val_tokens = tok.encode(vp.read_text(encoding="utf-8", errors="ignore")[:600000],
                                add_special_tokens=False).ids
    rng = random.Random(20261222)
    results = {"version": 4, "val_tokens": len(val_tokens or [])}
    ss1, r1 = eval_artifact("1x", Path(args.span_1x), tok, val_tokens, rng)
    printf = lambda k, v: print(f"[span_eval] {k}: {json.dumps(v)}", flush=True)
    printf("1x", {k: r1[k] for k in ("docs", "tokens", "bytes", "load_s", "index_s",
                                     "midblock_32", "long_300_prompt", "chained_420",
                                     "val_false_trigger") if k in r1})
    results["1x"] = r1
    if Path(args.span_x10).exists():
        ss10, r10 = eval_artifact("10x", Path(args.span_x10), tok, val_tokens, rng)
        printf("10x", {k: r10[k] for k in ("docs", "tokens", "bytes", "load_s", "index_s",
                                          "midblock_32", "long_300_prompt", "chained_420",
                                          "val_false_trigger") if k in r10})
        results["10x"] = r10
    # save/load roundtrip on 1x (scratch)
    tmp = ROOT / "cortex_v2/_span_roundtrip_test.pt"
    try:
        ss1.save(tmp)
        ssr = SpanStore.load(tmp)
        results["roundtrip"] = {"content_sha_equal": ssr.content_sha256() == ss1.content_sha256(),
                                "tokens_equal": len(ssr) == len(ss1)}
    finally:
        if tmp.exists():
            tmp.unlink()
    if args.cortex_compare:
        results["cortex_compare_1x"] = eval_1x_cortex_compare(ss1, tok)
        printf("cortex_compare_1x", results["cortex_compare_1x"])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[span_eval] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
