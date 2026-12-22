"""memory_scale_eval.py — F2 probe: alpha sweep, similarity-gated alpha, key quantization.

Reads 12k tokens of book 100 into a GPT-2 episodic store, evaluates 1.5k held-out
tokens with fixed alpha, adaptive alpha (high when nearest-neighbour cos >= thr),
and fp16/int8 quantized keys (storage size vs NLL/top-1/verbatim recall).
"""
import json
import time
from pathlib import Path

import torch

from pretrained_brain import PretrainedCortex, TokenEpisodicBrain, raw_documents, chunk_ids

OUT = Path("memory_scale_results.json")


@torch.inference_mode()
def evaluate(c, mem, test_ids, alpha=0.2, adaptive=None, block=256, k=16, temp=0.08, V=50257):
    n = ok_b = ok_m = 0
    nll_b = nll_m = 0.0
    for blk in chunk_ids(test_ids, block):
        x = blk[:-1]
        tgt = torch.tensor(blk[1:], dtype=torch.long, device=c.device)
        h, logits = c.hidden_logits(x)
        p_b = torch.softmax(logits, dim=-1)
        lt = p_b.gather(1, tgt[:, None]).squeeze(1).clamp_min(1e-12)
        nll_b += float(-lt.log().sum())
        ok_b += int((p_b.argmax(-1) == tgt).sum())
        mp, _ = mem.query_probs(h, V, k=k, temp=temp, exact_thresh=2.0)
        if adaptive:
            _, sims = mem.nearest(h)
            a = torch.where(sims >= adaptive["thresh"], adaptive["hi"], adaptive["lo"]).unsqueeze(1)
        else:
            a = torch.full((h.shape[0], 1), float(alpha), device=c.device)
        p_m = (1.0 - a) * p_b + a * mp
        mt = p_m.gather(1, tgt[:, None]).squeeze(1).clamp_min(1e-12)
        nll_m += float(-mt.log().sum())
        ok_m += int((p_m.argmax(-1) == tgt).sum())
        n += int(tgt.numel())
    return {"n": n, "base_top1": ok_b / max(n, 1), "base_nll": nll_b / max(n, 1),
            "mem_top1": ok_m / max(n, 1), "mem_nll": nll_m / max(n, 1),
            "gain_pt": (ok_m - ok_b) / max(n, 1) * 100,
            "nll_delta": (nll_m - nll_b) / max(n, 1)}


def quantize(keys, mode):
    if mode == "fp32":
        return keys.clone()
    if mode == "fp16":
        return keys.half().float()
    scale = keys.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 127.0
    return torch.round(keys / scale).clamp(-127, 127) * scale


def main():
    t0 = time.time()
    c = PretrainedCortex("gpt2")
    docs = raw_documents()
    ids = c.encode(docs[100])[: 12000 + 1500]
    read_ids, test_ids = ids[:12000], ids[12000:13500]
    b = TokenEpisodicBrain(c, alpha=0.2, k=16, temp=0.08, max_items=50000)
    rr = b.read_ids(read_ids)
    mem = b.memory
    N, d = int(mem.keys.shape[0]), int(mem.keys.shape[1])
    print(f"[store] {N} episodes, d={d} | read base top1 {rr['base_top1']*100:.2f}% nll {rr['base_nll']:.4f}")

    _, sims = mem.nearest(torch.zeros(1, d, device=c.device))  # warm shape only (won't be used)
    out = {"episodes": N, "d": d, "read": rr}
    # similarity distribution on held-out queries
    sim_list = []
    with torch.inference_mode():
        for blk in chunk_ids(test_ids, 256):
            h, _ = c.hidden_logits(blk[:-1])
            _, s = mem.nearest(h)
            sim_list.append(s)
    sims = torch.cat(sim_list)
    q = torch.quantile(sims, torch.tensor([0.01, 0.5, 0.9, 0.99], device=c.device))
    out["sim_quantiles"] = {"p01": float(q[0]), "p50": float(q[1]), "p90": float(q[2]), "p99": float(q[3]), "max": float(sims.max())}
    print("[sims] " + " ".join(f"{k}={v:.5f}" for k, v in out["sim_quantiles"].items()))

    out["alpha_sweep"] = {}
    for a in (0.0, 0.05, 0.1, 0.2, 0.3, 0.5):
        r = evaluate(c, mem, test_ids, alpha=a)
        out["alpha_sweep"][str(a)] = r
        print(f"[alpha {a:>4}] top1 {r['mem_top1']*100:.2f}% nll {r['mem_nll']:.4f} "
              f"| gain {r['gain_pt']:+.2f} pt, dNLL {r['nll_delta']:+.4f}")

    thr = float(q[3])
    out["adaptive"] = {}
    for hi, lo in ((0.5, 0.05), (0.5, 0.1), (0.4, 0.05)):
        r = evaluate(c, mem, test_ids, adaptive={"thresh": thr, "hi": hi, "lo": lo})
        out["adaptive"][f"hi{hi}_lo{lo}_thr{thr:.4f}"] = r
        print(f"[adaptive hi {hi} lo {lo} thr p99] top1 {r['mem_top1']*100:.2f}% nll {r['mem_nll']:.4f} "
              f"| gain {r['gain_pt']:+.2f} pt, dNLL {r['nll_delta']:+.4f}")

    base_keys = mem.keys.clone()
    out["quantization"] = {}
    for mode, bits in (("fp32", 32), ("fp16", 16), ("int8", 8)):
        mem.keys = quantize(base_keys, mode)
        r = evaluate(c, mem, test_ids, alpha=0.2)
        rec = b.recall_read(read_ids, block=256, max_blocks=4)
        mb = N * d * bits / 8 / 1e6
        out["quantization"][mode] = {**r, "recall_top1": rec["recall_top1"], "mb": round(mb, 2)}
        print(f"[keys {mode}] {mb:.2f} MB | top1 {r['mem_top1']*100:.2f}% nll {r['mem_nll']:.4f} "
              f"| gain {r['gain_pt']:+.2f} pt | recall {rec['recall_top1']*100:.1f}%")
    mem.keys = base_keys
    out["seconds"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(out, indent=1))
    print(f"[done] {OUT} ({out['seconds']}s)")


if __name__ == "__main__":
    main()
