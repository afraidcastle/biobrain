"""Round-2 probe: zmean shift when store rows change by <5% (gate episode-tolerance check)."""
import json, sys, re
from pathlib import Path
import numpy as np, torch
ROOT = Path(r"C:\Users\User\OneDrive\Desktop\Experiment")
sys.path.insert(0, str(ROOT))
from cortex_v2 import OwnCortex
from live import EpisodicMemory

cg = OwnCortex(ROOT / "runs/abl_16k_fullkv_gelu_full/best.pt")
mem = EpisodicMemory.load(ROOT / "cortex_v2/episodic_memory_16k_x10_compressed.pt", "cuda")

def zmean(mem, h):
    hw = h[-min(len(h), 64):]
    qp = mem._prep_query(hw)
    sims = mem._sim_chunk(qp, mem.keys)
    s1 = sims.max(dim=1).values
    N = sims.shape[1]
    mu = (sims.sum(1) - s1) / (N - 1)
    var = ((sims * sims).sum(1) - s1 * s1) / (N - 1) - mu * mu
    return float(((s1 - mu) / torch.sqrt(var.clamp_min(1e-12))).mean())

val = (ROOT / "corpus_v2/val.txt").read_text(encoding="utf-8", errors="ignore")[:200000]
sents = [re.sub(r"\s+", " ", s).strip() for s in re.split(r"(?<=[.!?])\s+", val.replace("\n", " "))]
sents = [s for s in sents if 40 <= len(s) <= 200][:3]
OUT = {}
with torch.inference_mode():
    hs = []
    for s in sents:
        q = cg.encode(s)[:64]
        h, _ = cg.hidden_logits(q)
        hs.append(h.cpu())
    base_keys, base_vals, base_surp, base_dids = mem.keys, mem.vals, mem.surprises, mem.doc_ids
    OUT["full"] = {"N": int(len(mem)), "z": [round(zmean(mem, h.cuda()), 4) for h in hs]}
    rng = np.random.default_rng(0)
    for frac in (0.99, 0.95):
        keep_n = int(round(len(mem) * frac))
        idx = torch.from_numpy(np.sort(rng.choice(len(mem), keep_n, replace=False))).to("cuda")
        mem.keys = base_keys[idx].contiguous(); mem.vals = base_vals[idx].contiguous()
        mem.surprises = base_surp[idx].contiguous(); mem.doc_ids = base_dids[idx].contiguous()
        z = [round(zmean(mem, h.cuda()), 4) for h in hs]
        OUT[f"subset_{frac}"] = {"N": int(keep_n), "z": z,
                                 "z_diff_vs_full": [round(a - b, 4) for a, b in zip(z, OUT["full"]["z"])],
                                 "episode_delta_frac": round((keep_n - int(len(base_vals))) / int(len(base_vals)), 4)}
        del idx
        torch.cuda.empty_cache()
print(json.dumps(OUT, indent=1))
(ROOT / "council/runs/2026-12-22_root_x10/_probe_round2_b_out.json").write_text(json.dumps(OUT, indent=1), encoding="utf-8")
