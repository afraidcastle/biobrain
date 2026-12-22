"""Read-only Round-1 diagnostic probes for Memory Representation Engineer."""
import json, sys, time, os
from pathlib import Path
import numpy as np
import torch

ROOT = Path(r"C:\Users\User\OneDrive\Desktop\Experiment")
sys.path.insert(0, str(ROOT))
from cortex_v2 import OwnCortex, OwnBrain
from live import EpisodicMemory

COMP = ROOT / "cortex_v2/episodic_memory_16k_x10_compressed.pt"
RAW = ROOT / "cortex_v2/episodic_memory_16k_x10_raw.pt"
OUT = {}

def gpu_mem(tag=""):
    return {"alloc_MB": round(torch.cuda.memory_allocated() / 1e6, 1),
            "peak_MB": round(torch.cuda.max_memory_allocated() / 1e6, 1),
            "reserved_MB": round(torch.cuda.memory_reserved() / 1e6, 1)}

# ---------- probe 1: dual-channel load on GPU ----------
torch.cuda.reset_peak_memory_stats()
t0 = time.time()
cortex = OwnCortex(ROOT / "runs/abl_16k_fullkv_gelu_full/best.pt")
OUT["cortex_load_s"] = round(time.time() - t0, 2)
OUT["cortex_loaded_mem_after"] = gpu_mem()
OUT["ctx"] = cortex.max_ctx; OUT["d"] = cortex.d; OUT["V"] = cortex.V

t0 = time.time()
brain = OwnBrain(cortex, memory_path=COMP, gate_threshold=0.5607,
                 exact_memory_path=RAW)
OUT["dual_load_s"] = round(time.time() - t0, 2)
OUT["dual_mem_after_load"] = gpu_mem()
OUT["primary_len"] = len(brain.memory); OUT["exact_len"] = len(brain.exact_memory)
OUT["primary_max_items_attr"] = brain.memory.max_items
OUT["exact_max_items_attr"] = brain.exact_memory.max_items
OUT["primary_sdr_k"] = brain.memory.sdr_k; OUT["exact_sdr_k"] = brain.exact_memory.sdr_k

# ---------- probe 2: forward / gate / exact-match timing ----------
books = json.loads((ROOT / "configs/memory_x10_books.json").read_text(encoding="utf-8"))["books"]
b0 = books[0]
arr = np.memmap(ROOT / "corpus_v2/v2_16k/stream" / f"pg{b0['id']}.bin", dtype=np.uint16, mode="r")
ids = [int(x) for x in np.array(arr[:7968])]
OUT["book0"] = {"id": b0["id"], "title": b0["title"], "ntok": len(ids)}

with torch.inference_mode():
    t0 = time.time()
    h, logits = cortex.hidden_logits(ids[:256])
    torch.cuda.synchronize()
    OUT["fwd_256_s"] = round(time.time() - t0, 3)
    OUT["mem_after_fwd256"] = gpu_mem()

    t0 = time.time()
    g = brain.memory_gate_value(h)
    torch.cuda.synchronize()
    OUT["gate_s"] = round(time.time() - t0, 3)
    OUT["gate_val_aligned256"] = round(g, 4)

    t0 = time.time()
    ex = brain._exact_memory_match(h)
    torch.cuda.synchronize()
    OUT["exact_match_s"] = round(time.time() - t0, 3)
    OUT["exact_aligned256"] = bool(ex is not None)
    if ex is not None:
        OUT["exact_aligned256_argmax"] = int(ex.argmax()); OUT["gold_next"] = ids[256]

    # detailed sims for alignment scan using raw exact channel
    def exact_sim(hv):
        _, sims = brain.exact_memory.nearest(hv[-1:])
        return float(sims[0])

    scans = {}
    for name, seg, start in [
        ("aligned_len128_block0", ids[0:128], 0),
        ("aligned_len256_block0", ids[0:256], 0),
        ("shift1_len256(doc 1..257)", ids[1:257], 1),
        ("mid_len256(doc 128..384)", ids[128:384], 128),
        ("aligned_start256_len128", ids[256:384], 256),
        ("aligned_start256_len144", ids[256:400], 256),
    ]:
        hh, _ = cortex.hidden_logits(seg)
        s = exact_sim(hh)
        # nearest stored val for the re-anchored query
        v, ss = brain.exact_memory.nearest(hh[-1:])
        scans[name] = {"sim": round(s, 4), "nearest_val": int(v[0]),
                       "gold_next": int(ids[start + len(seg)]) if (start + len(seg)) < len(ids) else None}
    OUT["alignment_scan_raw_x10"] = scans

    # re-anchoring demo: long prompt ids[0:400] -> tail window is ids[144:400]; re-anchor to block1 start 256
    long_prompt = ids[:400]
    tail = long_prompt[-256:]
    h_tail, _ = cortex.hidden_logits(tail)
    OUT["long_prompt_naive_tail_sim"] = round(exact_sim(h_tail), 4)
    OUT["long_prompt_naive_tail_exact"] = bool(brain._exact_memory_match(h_tail) is not None)
    aligned = ids[256:400]  # block1 prefix of length 144
    h_al, _ = cortex.hidden_logits(aligned)
    OUT["long_prompt_reanchored_sim"] = round(exact_sim(h_al), 4)
    OUT["long_prompt_reanchored_exact"] = bool(brain._exact_memory_match(h_al) is not None)
    v, ss = brain.exact_memory.nearest(h_al[-1:])
    OUT["long_prompt_reanchor_val"] = int(v[0]); OUT["long_prompt_gold"] = int(ids[400])

    # generate_text timing (3 tokens, greedy)
    t0 = time.time()
    txt = brain.generate_text("Once upon a time", tokens=4, temperature=0.0)
    torch.cuda.synchronize()
    OUT["generate4_s"] = round(time.time() - t0, 2)
    OUT["generate4_txt"] = txt[:80]

OUT["final_mem"] = gpu_mem()
print(json.dumps(OUT, indent=1))
(ROOT / "council/runs/2026-12-22_root_x10/_probe_mem_out.json").write_text(json.dumps(OUT, indent=1), encoding="utf-8")
