"""benchmark_v2.py — frozen benchmark protocol v2 for the own-cortex line.

Protocol v2 (frozen 2026-12)
  * data: corpus_v2 (261 clean Gutenberg books; train 232 / val 13 / stream 16),
    byte-level BPE tokenizers 4k/8k (tokenize_v2.py), token streams .bin.
  * primary metric: BPB = bits per byte (nats/token / (bytes per token) / ln 2);
    cross-tokenizer comparable.
  * secondary: next-token top-1 on val tokens.
  * baselines: token unigram / bigram (fit on first `--baseline-tokens` train
    tokens) -> NLL / top-1 / BPB.
  * reference: GPT-2 (124M, zero-shot) BPB on raw corpus_v2/val.txt text.
  * streaming episodic protocol: read first `--stream-read` tokens of a held-out
    stream book into SDR episodic memory (k=64, key_mode=sdr), then evaluate the
    next `--stream-test` tokens: base top-1/NLL vs base+episodic (alpha .2,
    k=16, temp .08) and sharp verbatim recall; latency reported.
  * own model: `--checkpoint` of train_cortex.py (config stored in ckpt).

Usage
    python3.13 benchmark_v2.py --tag 8k --baselines --gpt2
    python3.13 benchmark_v2.py --tag 4k --checkpoint runs/tiny_local_4k/best.pt
Results merge into benchmark_v2_results.json.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
C2 = ROOT / "corpus_v2"
OUT = ROOT / "benchmark_v2_results.json"
PROTOCOL = {
    "version": 2,
    "seed": 42,
    "val_tokens": 200000,
    "baseline_tokens": 5_000_000,
    "gpt2_bytes": 300000,
    "stream_read": 12000,
    "stream_test": 1500,
    "sdr_k": 64,
    "alpha": 0.2,
    "k": 16,
    "temp": 0.08,
    "metrics": ["bpb", "nll", "top1", "episodic_gain_pt", "recall_top1"],
}


def load_json(p, default=None):
    p = Path(p)
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return default if default is not None else {}


def run_baselines(tag, val_tokens, fit_tokens):
    d = C2 / f"v2_{tag}"
    meta = json.loads((d / "meta.json").read_text())
    V = int(meta["vocab_size"])
    bpt = float(meta.get("bytes_per_token", meta.get("chars_per_token", 3.7)))
    ln2 = math.log(2)
    train = np.memmap(d / "train.bin", dtype=np.uint16, mode="r")
    val = np.memmap(d / "val.bin", dtype=np.uint16, mode="r")
    val_tokens = min(int(val_tokens), len(val) - 1)
    fit = min(int(fit_tokens), len(train))
    t0 = time.time()
    counts_u = np.bincount(train[:fit], minlength=V).astype(np.float64)
    p_u = (counts_u + 1.0) / (fit + V)
    val_ids = val[:val_tokens + 1].astype(np.int64)
    cur = val_ids[1:]
    prev = val_ids[:-1]
    # unigram
    p_uni = p_u[cur]
    nll_uni = float(-np.log(p_uni).mean())
    top_uni = float((cur == int(np.argmax(p_u))).mean())
    out = {
        "vocab_size": V, "bytes_per_token": bpt, "fit_tokens": fit, "val_tokens": val_tokens,
        "unigram": {"nll": nll_uni, "top1": top_uni, "bpb": nll_uni / bpt / ln2},
    }
    print(f"[unigram {tag}] nll {nll_uni:.4f} top1 {top_uni*100:.2f}% bpb {nll_uni/bpt/ln2:.3f}", flush=True)
    # bigram dense table (fit subset)
    big = np.zeros(V * V, dtype=np.uint32)
    step = 1_000_000
    for i in range(0, fit - 1, step):
        seg = train[i:min(i + step + 1, fit)].astype(np.int64)
        pairs = seg[:-1] * V + seg[1:]
        np.add.at(big, pairs, 1)
    big_mat = big.reshape(V, V)
    row_sum = big_mat.sum(axis=1, dtype=np.int64).astype(np.float64)
    bi_c = big_mat[prev, cur].astype(np.float64)
    p_bi = (bi_c + 0.5) / (row_sum[prev] + 0.5 * V)
    p_mix = 0.8 * p_bi + 0.2 * p_u[cur]
    nll_bi = float(-np.log(p_mix).mean())
    # bigram top-1 via interpolated row argmax per unique previous token
    preds = np.zeros(val_tokens, dtype=np.int64)
    for pv in np.unique(prev):
        lp = 0.8 * ((big_mat[pv].astype(np.float64) + 0.5) / (row_sum[pv] + 0.5 * V)) + 0.2 * p_u
        pred = int(np.argmax(lp))
        preds[prev == pv] = pred
    top_bi = float((preds == cur).mean())
    out["bigram"] = {"nll": nll_bi, "top1": top_bi, "bpb": nll_bi / bpt / ln2,
                     "seconds": round(time.time() - t0, 1)}
    print(f"[bigram {tag}] nll {nll_bi:.4f} top1 {top_bi*100:.2f}% bpb {nll_bi/bpt/ln2:.3f} "
          f"({time.time()-t0:.0f}s)", flush=True)
    return out


def run_gpt2_reference(limit_bytes=300000):
    from pretrained_brain import PretrainedCortex
    c = PretrainedCortex("gpt2")
    text = (C2 / "val.txt").read_text(encoding="utf-8", errors="ignore")[:int(limit_bytes)]
    ids = c.encode(text)
    nll = 0.0
    n = ok = 0
    block = 256
    for i in range(0, len(ids) - 1, block):
        blk = ids[i:i + block]
        if len(blk) < 2:
            break
        h, logits = c.hidden_logits(blk[:-1])
        tgt = torch.tensor(blk[1:], dtype=torch.long, device=c.device)
        lse = torch.logsumexp(logits, dim=-1)
        lp = logits.gather(1, tgt[:, None]).squeeze(1) - lse
        nll += float(-lp.sum())
        ok += int((logits.argmax(-1) == tgt).sum())
        n += int(tgt.numel())
    nbytes = len(text.encode("utf-8"))
    mean_nll = nll / max(n, 1)
    bpb = mean_nll / (nbytes / max(n, 1)) / math.log(2)
    out = {"model": "gpt2", "chars": len(text), "bytes": nbytes, "tokens": n,
           "nll": mean_nll, "top1": ok / max(n, 1), "bpb": bpb,
           "bytes_per_token": nbytes / max(n, 1)}
    print(f"[gpt2 ref] bpb {bpb:.3f} nll {mean_nll:.4f} top1 {out['top1']*100:.2f}% "
          f"({n} tokens / {nbytes} bytes)", flush=True)
    return out


@torch.inference_mode()
def run_own_model(tag, checkpoint, stream_read, stream_test, seed=42):
    from train_cortex import load_checkpoint
    from live import EpisodicMemory
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ck = load_checkpoint(checkpoint, device=dev)
    cfg = model.cfg
    V = int(cfg["vocab_size"])
    ctx = int(cfg["ctx"])
    d = C2 / f"v2_{tag}"
    meta = json.loads((d / "meta.json").read_text())
    bpt = float(meta.get("bytes_per_token", 3.7))
    ln2 = math.log(2)
    val = np.memmap(d / "val.bin", dtype=np.uint16, mode="r")
    val_tokens = min(200000, len(val) - 1)
    nll = 0.0
    n = ok = 0
    t0 = time.time()
    for i in range(0, val_tokens, ctx):
        seg = val[i:i + ctx + 1].astype(np.int64)
        if len(seg) < 2:
            break
        x = torch.tensor(seg[:-1], dtype=torch.long, device=dev).unsqueeze(0)
        y = torch.tensor(seg[1:], dtype=torch.long, device=dev).unsqueeze(0)
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            logits, loss, _ = model(x, y)
        nll += float(loss.float()) * y.numel()
        ok += int((logits.argmax(-1) == y).sum())
        n += int(y.numel())
    val_res = {"n_tokens": n, "nll": nll / max(n, 1), "top1": ok / max(n, 1),
               "bpb": (nll / max(n, 1)) / bpt / ln2}
    print(f"[own {tag}] val bpb {val_res['bpb']:.3f} nll {val_res['nll']:.4f} "
          f"top1 {val_res['top1']*100:.2f}% ({n} tokens, {time.time()-t0:.1f}s)", flush=True)

    # streaming episodic read/test on a held-out stream book
    stream_files = sorted((d / "stream").glob("*.bin"))
    if not stream_files:
        return {"checkpoint": str(checkpoint), "params": model.num_params(), "val": val_res}
    sf = stream_files[int(meta.get("stream_books", len(stream_files)) > 0) * 0 % len(stream_files)]
    ids = np.memmap(sf, dtype=np.uint16, mode="r")
    read_ids = ids[:min(int(stream_read), max(0, len(ids) - 10))].astype(np.int64)
    test_ids = ids[len(read_ids):len(read_ids) + int(stream_test)].astype(np.int64)
    mem = EpisodicMemory(int(cfg["d_model"]), dev, max_items=50000, key_mode="sdr", sdr_k=64)
    t1 = time.time()
    read_n = 0
    for i in range(0, len(read_ids) - 1, ctx):
        blk = read_ids[i:i + ctx]
        if len(blk) < 2:
            break
        h, logits = model.hidden_logits(blk[:-1])
        tgt = torch.tensor(blk[1:], dtype=torch.long, device=dev)
        lse = torch.logsumexp(logits, dim=-1)
        lp = logits.gather(1, tgt[:, None]).squeeze(1) - lse
        p = torch.exp(lp).clamp(0, 1)
        mem.write(h, tgt, 1.0 - p, doc_ids=torch.zeros(tgt.numel(), dtype=torch.long, device=dev))
        read_n += int(tgt.numel())
    read_s = time.time() - t1
    alpha, kk, temp = 0.2, 16, 0.08
    base = {"n": 0, "ok": 0, "nll": 0.0}
    epi = {"n": 0, "ok": 0, "nll": 0.0}
    t2 = time.time()
    for i in range(0, len(test_ids) - 1, ctx):
        blk = test_ids[i:i + ctx]
        if len(blk) < 2:
            break
        h, logits = model.hidden_logits(blk[:-1])
        tgt = torch.tensor(blk[1:], dtype=torch.long, device=dev)
        p_b = torch.softmax(logits, dim=-1)
        lp_b = p_b.gather(1, tgt[:, None]).squeeze(1).clamp_min(1e-12).log()
        mp, _ = mem.query_probs(h, V, k=kk, temp=temp, exact_thresh=2.0)
        p_m = (1 - alpha) * p_b + alpha * mp
        lp_m = p_m.gather(1, tgt[:, None]).squeeze(1).clamp_min(1e-12).log()
        base["nll"] += float(-lp_b.sum()); epi["nll"] += float(-lp_m.sum())
        base["ok"] += int((p_b.argmax(-1) == tgt).sum())
        epi["ok"] += int((p_m.argmax(-1) == tgt).sum())
        base["n"] += int(tgt.numel()); epi["n"] += int(tgt.numel())
    n = max(base["n"], 1)
    stream = {
        "book": sf.stem, "read_tokens": read_n, "episodes": len(mem),
        "test_tokens": base["n"],
        "base_top1": base["ok"] / n, "base_nll": base["nll"] / n,
        "episodic_top1": epi["ok"] / n, "episodic_nll": epi["nll"] / n,
        "episodic_gain_pt": (epi["ok"] - base["ok"]) / n * 100,
        "nll_delta": (epi["nll"] - base["nll"]) / n,
        "read_seconds": round(read_s, 2), "test_seconds": round(time.time() - t2, 2),
    }
    # sharp recall on the first 4 read blocks
    ok_r = n_r = 0
    t3 = time.time()
    for i in range(0, min(len(read_ids) - 1, 4 * ctx), ctx):
        blk = read_ids[i:i + ctx]
        if len(blk) < 2:
            break
        h, logits = model.hidden_logits(blk[:-1])
        tgt = torch.tensor(blk[1:], dtype=torch.long, device=dev)
        p_b = torch.softmax(logits, dim=-1)
        mp, _ = mem.query_probs(h, V, k=1, temp=0.01, exact_thresh=2.0)
        p_m = 0.2 * p_b + 0.8 * mp
        ok_r += int((p_m.argmax(-1) == tgt).sum())
        n_r += int(tgt.numel())
    stream["recall_top1"] = ok_r / max(n_r, 1)
    stream["recall_seconds"] = round(time.time() - t3, 2)
    print(f"[stream {tag}] {sf.stem}: {read_n} read -> {len(mem)} eps | test base "
          f"{stream['base_top1']*100:.2f}%/{stream['base_nll']:.4f} -> episodic "
          f"{stream['episodic_top1']*100:.2f}%/{stream['episodic_nll']:.4f} "
          f"(gain {stream['episodic_gain_pt']:+.2f} pt, dNLL {stream['nll_delta']:+.4f}) "
          f"| recall {stream['recall_top1']*100:.1f}% | read {read_s:.1f}s", flush=True)
    return {"checkpoint": str(checkpoint), "params": model.num_params(), "val": val_res,
            "stream": stream}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", type=str, default="8k")
    ap.add_argument("--val-tokens", type=int, default=PROTOCOL["val_tokens"])
    ap.add_argument("--baseline-tokens", type=int, default=PROTOCOL["baseline_tokens"])
    ap.add_argument("--baselines", action="store_true")
    ap.add_argument("--gpt2", action="store_true")
    ap.add_argument("--checkpoint", type=str, default=None)
    ap.add_argument("--stream-read", type=int, default=PROTOCOL["stream_read"])
    ap.add_argument("--stream-test", type=int, default=PROTOCOL["stream_test"])
    ap.add_argument("--out", type=str, default=str(OUT))
    args = ap.parse_args()

    res = load_json(args.out, {})
    res.setdefault("protocol", PROTOCOL)
    res.setdefault("built", time.strftime("%Y-%m-%dT%H:%M:%S"))
    meta = json.loads((C2 / "meta.json").read_text())
    res.setdefault("corpus", {"version": meta.get("version"), "split": meta.get("split"),
                              "chars": meta.get("chars"), "cleaning": meta.get("cleaning")})

    if args.baselines:
        res.setdefault("baselines", {})[args.tag] = run_baselines(args.tag, args.val_tokens,
                                                                 args.baseline_tokens)
    if args.gpt2:
        res["gpt2_reference"] = run_gpt2_reference(PROTOCOL["gpt2_bytes"])
    if args.checkpoint:
        res.setdefault("models", {}).setdefault(args.tag, {})[Path(args.checkpoint).name] = \
            run_own_model(args.tag, args.checkpoint, args.stream_read, args.stream_test)
    res["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    Path(args.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"[saved] {args.out}")


if __name__ == "__main__":
    main()
