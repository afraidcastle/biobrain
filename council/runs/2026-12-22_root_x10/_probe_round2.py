"""Round-2 new-edge-case probes: cross-device determinism, zmean fp32 vs fp64, UTF-8 span boundaries."""
import json, sys, time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(r"C:\Users\User\OneDrive\Desktop\Experiment")
sys.path.insert(0, str(ROOT))
from cortex_v2 import OwnCortex
from live import EpisodicMemory, _sdr_binary

OUT = {}
books = json.loads((ROOT / "configs/memory_x10_books.json").read_text(encoding="utf-8"))["books"]
arr = np.memmap(ROOT / "corpus_v2/v2_16k/stream" / f"pg{books[0]['id']}.bin", dtype=np.uint16, mode="r")
ids = [int(x) for x in np.array(arr[:7968])]

with torch.inference_mode():
    ckpt = ROOT / "runs/abl_16k_fullkv_gelu_full/best.pt"
    cg = OwnCortex(ckpt)
    cc = OwnCortex(ckpt, device="cpu")
    # ---- N1: GPU run-to-run and GPU-vs-CPU hidden / SDR code stability ----
    rows = []
    for L in [32, 64, 128, 200, 255, 256]:
        seg = ids[:L]
        t0 = time.time(); hg1, _ = cg.hidden_logits(seg); g1 = hg1[-1].clone(); t_g = time.time() - t0
        hg2, _ = cg.hidden_logits(seg); g2 = hg2[-1].clone()
        t0 = time.time(); hc, _ = cc.hidden_logits(seg); c1 = hc[-1].float(); t_c = time.time() - t0
        diff_run = float((g1 - g2).abs().max())
        diff_dev = float((g1.cpu() - c1.cpu()).abs().max())
        codes = []
        for v in (g1.cpu(), g2.cpu(), c1.cpu()):
            vv = v.double()
            codes.append(set(torch.topk(vv, 64).indices.tolist()))
        rows.append({"L": L, "gpu_run2run_maxdiff": diff_run, "gpu_cpu_maxdiff": round(diff_dev, 5),
                     "gpu_vs_cpu_top64_overlap": len(codes[0] & codes[2]),
                     "gpu_run2run_top64_overlap": len(codes[0] & codes[1]),
                     "t_gpu_s": round(t_g, 3), "t_cpu_s": round(t_c, 3)})
    OUT["N1_cross_device"] = rows
    del cc
    torch.cuda.empty_cache()

    # ---- N2: zmean fp32 (sum/sumsq) vs fp64 reference on real 10x gist store ----
    COMP = ROOT / "cortex_v2/episodic_memory_16k_x10_compressed.pt"
    mem = EpisodicMemory.load(COMP, "cuda")
    import random, re
    val_text = (ROOT / "corpus_v2/val.txt").read_text(encoding="utf-8", errors="ignore")[:400000]
    sents = [re.sub(r"\s+", " ", s).strip() for s in re.split(r"(?<=[.!?])\s+", val_text.replace("\n", " "))]
    sents = [s for s in sents if 40 <= len(s) <= 200][:3]
    z_rows = []
    for s in sents:
        q = cg.encode(s)[:64]
        h, _ = cg.hidden_logits(q)
        hw = h[-min(len(h), 64):]
        qp = mem._prep_query(hw)
        sims = mem._sim_chunk(qp, mem.keys)          # [T, N] float32
        s1 = sims.max(dim=1).values
        N = sims.shape[1]
        # fp32 sum/sumsq
        su32 = (sims.sum(dim=1) - s1) / (N - 1)
        sq32 = (sims * sims).sum(dim=1) - s1 * s1
        var32 = (sq32 / (N - 1) - su32 * su32).clamp_min(1e-12)
        z32 = (s1 - su32) / torch.sqrt(var32)
        # fp64 reference
        s64 = sims.double()
        s164 = s64.max(dim=1).values
        mu64 = (s64.sum(dim=1) - s164) / (N - 1)
        var64 = ((s64 * s64).sum(dim=1) - s164 * s164) / (N - 1) - mu64 * mu64
        z64 = (s164 - mu64) / torch.sqrt(var64.clamp_min(1e-12))
        d = (z32.double() - z64).abs()
        z_rows.append({"T": int(sims.shape[0]), "N": int(N),
                       "z32_mean": round(float(z32.mean()), 4), "z64_mean": round(float(z64.mean()), 4),
                       "max_abs_z_diff": round(float(d.max()), 5),
                       "min_var32": float(var32.min()), "min_var64": float(var64.min()),
                       "frac_rows_z_diff_gt_1e-3": round(float((d > 1e-3).float().mean()), 4)})
    OUT["N2_zmean_precision"] = z_rows
    OUT["N2_sims_grid_step"] = round(1.0 / mem.sdr_k, 5)
    del mem
    torch.cuda.empty_cache()

# ---- N3: UTF-8 boundary check on span token slices ----
from tokenizers import Tokenizer
tok = Tokenizer.from_file(str(ROOT / "corpus_v2/bpe_16k.json"))
rng = np.random.default_rng(7)
sample_pos = rng.choice(np.arange(20, 7900), 3000, replace=False)
partial_single = 0
bad_span = 0
for p in sample_pos:
    d1 = tok.decode([int(ids[p])])
    if "\ufffd" in d1:
        partial_single += 1
    if p + 16 < len(ids):
        d16 = tok.decode([int(x) for x in ids[p:p + 16]])
        if "\ufffd" in d16:
            bad_span += 1
OUT["N3_utf8"] = {"sampled_positions": len(sample_pos),
                  "single_tokens_decoding_to_replacement_char": int(partial_single),
                  "frac_single_partial": round(partial_single / len(sample_pos), 4),
                  "16tok_spans_with_replacement_char": int(bad_span),
                  "frac_16tok_spans_partial": round(bad_span / len(sample_pos), 4)}
print(json.dumps(OUT, indent=1))
(ROOT / "council/runs/2026-12-22_root_x10/_probe_round2_out.json").write_text(json.dumps(OUT, indent=1), encoding="utf-8")
