"""bio_probe_keys.py — tests #1 sparse distributed codes and #2 temporal context keys.

Setup: GPT-2 cortex, book 100 read 12,000 tokens -> 11,953 episodes, held-out next 1,500 tokens.
Compares episodic re-ranking (alpha=0.2, k=16) with:
  * dense keys (normalized hidden state, fp32/fp16 reference)
  * SDR keys: k-WTA binary codes (top-k dimensions set to 1), overlap similarity = dot/k;
    packed size = 768 bits = 96 bytes/key (vs 1536 B fp16 dense)
  * TCM-style temporal context keys: running context c <- rho*c + (1-rho)*h, key = norm(h + beta*c)
    (temporal context tagging; a stepping stone toward successor representations)
Reports NLL/top-1 gains, verbatim recall top-1, sim margin (pattern separation).
"""
import json
import time
from pathlib import Path

import torch

from pretrained_brain import PretrainedCortex, raw_documents, chunk_ids

OUT = Path("bio_probe_keys.json")


def collect(c, ids, block=256):
    out = []
    for blk in chunk_ids(ids, block):
        h, logits = c.hidden_logits(blk[:-1])
        tgt = torch.tensor(blk[1:], dtype=torch.long, device=c.device)
        out.append({"h": h, "logits": logits, "tgt": tgt})
    return out


def dense_keys(h):
    return h / (h.norm(dim=1, keepdim=True) + 1e-6)


def sdr_keys(h, k=64):
    idx = h.topk(k, dim=1).indices
    out = torch.zeros_like(h)
    out.scatter_(1, idx, 1.0)
    return out


def tcm_keys(h_list, beta, rho=0.9):
    keys = []
    for h in h_list:
        c = torch.zeros(h.shape[1], device=h.device)
        ks = []
        for t in range(h.shape[0]):
            c = rho * c + (1 - rho) * h[t]
            k = h[t] + beta * c
            ks.append(k / (k.norm() + 1e-6))
        keys.append(torch.stack(ks))
    return keys


@torch.inference_mode()
def eval_variant(name, test_keys, test_blocks, read_keys, read_vals, alpha=0.2, k=16,
                 temp=0.08, binary_denom=None):
    all_keys = torch.cat(read_keys, 0)
    all_vals = torch.cat(read_vals, 0)
    n = ok_b = ok_m = 0
    nll_b = nll_m = 0.0
    margins = []
    for i, blk in enumerate(test_blocks):
        logits, tgt = blk["logits"], blk["tgt"]
        p_b = torch.softmax(logits, dim=-1)
        lt = p_b.gather(1, tgt[:, None]).squeeze(1).clamp_min(1e-12)
        nll_b += float(-lt.log().sum())
        ok_b += int((p_b.argmax(-1) == tgt).sum())
        q = test_keys[i]
        sims = q @ all_keys.T
        if binary_denom:
            sims = sims / binary_denom
        kk = min(k, sims.shape[1])
        v, idx = sims.topk(kk, dim=-1)
        if kk >= 2:
            margins.append(float((v[:, 0] - v[:, 1]).mean()))
        w = torch.softmax(v / temp, dim=-1)
        p_mem = torch.zeros_like(p_b)
        p_mem.scatter_add_(1, all_vals[idx], w)
        p_m = (1 - alpha) * p_b + alpha * p_mem
        mt = p_m.gather(1, tgt[:, None]).squeeze(1).clamp_min(1e-12)
        nll_m += float(-mt.log().sum())
        ok_m += int((p_m.argmax(-1) == tgt).sum())
        n += int(tgt.numel())
    return {"name": name, "n": n,
            "base_top1": ok_b / max(n, 1), "base_nll": nll_b / max(n, 1),
            "mem_top1": ok_m / max(n, 1), "mem_nll": nll_m / max(n, 1),
            "gain_pt": (ok_m - ok_b) / max(n, 1) * 100,
            "nll_delta": (nll_m - nll_b) / max(n, 1),
            "sim_margin": (sum(margins) / len(margins)) if margins else None}


@torch.inference_mode()
def recall_top1(query_keys, read_keys, read_vals, binary_denom=None, n_blocks=4):
    all_keys = torch.cat(read_keys, 0)
    all_vals = torch.cat(read_vals, 0)
    ok = n = 0
    for i in range(min(n_blocks, len(query_keys), len(read_vals))):
        q = query_keys[i]
        sims = q @ all_keys.T
        if binary_denom:
            sims = sims / binary_denom
        best = all_vals[sims.argmax(1)]
        ok += int((best == read_vals[i]).sum())
        n += int(read_vals[i].numel())
    return ok / max(n, 1)


def main():
    t0 = time.time()
    c = PretrainedCortex("gpt2")
    docs = raw_documents()
    ids = c.encode(docs[100])[: 12000 + 1500]
    read_ids, test_ids = ids[:12000], ids[12000:13500]
    print("[collect] forwarding read/test tokens ...")
    with torch.inference_mode():
        read_blocks = []
        for blk in chunk_ids(read_ids, 256):
            h, _ = c.hidden_logits(blk[:-1])
            tgt = torch.tensor(blk[1:], dtype=torch.long, device=c.device)
            read_blocks.append({"h": h, "tgt": tgt})
        test_blocks = collect(c, test_ids, 256)
    read_vals = [b["tgt"] for b in read_blocks]
    read_h = [b["h"] for b in read_blocks]
    test_h = [b["h"] for b in test_blocks]
    N = sum(int(v.numel()) for v in read_vals)
    d = int(read_h[0].shape[1])
    print(f"[data] {N} episodes, d={d}, test {sum(int(b['tgt'].numel()) for b in test_blocks)} tokens")

    out = {"episodes": N, "d": d, "book": 100,
           "bytes": {"dense_fp32_per_key": d * 4, "dense_fp16_per_key": d * 2,
                     "sdr_k64_packed_bits": d // 8, "sdr_k64_float": d * 4,
                     "sdr_k64_index_u16": 64 * 2}}

    # dense reference
    rd = [dense_keys(h) for h in read_h]
    td = [dense_keys(h) for h in test_h]
    r = eval_variant("dense", td, test_blocks, rd, read_vals)
    r["recall_top1"] = recall_top1(rd, rd, read_vals)
    out["dense"] = r
    print(f"[dense] gain {r['gain_pt']:+.2f} pt, dNLL {r['nll_delta']:+.4f}, recall {r['recall_top1']*100:.1f}%, "
          f"margin {r['sim_margin']:.4f}")

    # ---- test 1: SDR k-WTA binary keys ----
    out["sdr"] = {}
    for kk in (64, 128):
        rs = [sdr_keys(h, kk) for h in read_h]
        ts = [sdr_keys(h, kk) for h in test_h]
        rec = recall_top1(rs, rs, read_vals, binary_denom=kk)
        best = None
        for temp in (0.02, 0.05, 0.1):
            r = eval_variant(f"sdr{kk}_t{temp}", ts, test_blocks, rs, read_vals,
                             temp=temp, binary_denom=kk)
            r["recall_top1"] = rec
            out["sdr"][f"k{kk}_temp{temp}"] = r
            print(f"[sdr k={kk} temp={temp}] gain {r['gain_pt']:+.2f} pt, dNLL {r['nll_delta']:+.4f}, "
                  f"recall {rec*100:.1f}%, margin {r['sim_margin']:.4f}")
        # overlap stats
        with torch.inference_mode():
            sims = ts[0] @ torch.cat(rs, 0).T / kk
            out["sdr"][f"k{kk}_sim_stats"] = {"p50": float(sims.median()),
                                               "p99": float(torch.quantile(sims.flatten(), 0.99)),
                                               "max": float(sims.max())}

    # ---- test 2: temporal context (TCM drift) keys ----
    out["tcm"] = {}
    for beta in (0.25, 0.5, 1.0):
        rt = tcm_keys(read_h, beta)
        tt = tcm_keys(test_h, beta)
        r = eval_variant(f"tcm_b{beta}", tt, test_blocks, rt, read_vals, temp=0.08)
        r["recall_top1"] = recall_top1(rt, rt, read_vals)
        out["tcm"][f"beta{beta}"] = r
        print(f"[tcm beta={beta}] gain {r['gain_pt']:+.2f} pt, dNLL {r['nll_delta']:+.4f}, "
              f"recall {r['recall_top1']*100:.1f}%, margin {r['sim_margin']:.4f}")

    out["seconds"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(out, indent=1))
    print(f"[done] {OUT} ({out['seconds']}s)")


if __name__ == "__main__":
    main()
