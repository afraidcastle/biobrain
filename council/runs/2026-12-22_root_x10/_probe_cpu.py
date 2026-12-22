"""Read-only (in-RAM) CPU probes: store invariants, save/load, sdr_k, max_items."""
import json, sys, tempfile, os
from pathlib import Path
import numpy as np
import torch

ROOT = Path(r"C:\Users\User\OneDrive\Desktop\Experiment")
sys.path.insert(0, str(ROOT))
from live import EpisodicMemory, _unpack_bits, _sdr_binary
from cortex_v2 import OwnBrain, OwnCortex

COMP = ROOT / "cortex_v2/episodic_memory_16k_x10_compressed.pt"
RAW = ROOT / "cortex_v2/episodic_memory_16k_x10_raw.pt"
OUT = {}

# ---- A. sdr_k authority bug ----
mem_bad = EpisodicMemory.load(COMP, "cpu", sdr_k=32)
OUT["A_sdr_k_requested32_loaded_attr"] = mem_bad.sdr_k
keys = mem_bad.keys.float()  # unpacked, each row has 64 ones
row_ones = float(keys.sum(1).mean())
rng = np.random.default_rng(0)
picks = rng.choice(len(keys), 64, replace=False)
q = _sdr_binary(keys[picks], mem_bad.sdr_k, dtype=torch.float32)
sims = (q @ keys.T) / float(mem_bad.sdr_k)  # chunked to limit RAM
top = sims.max(dim=1)
# exclude self
sims[torch.arange(len(picks)), torch.tensor(picks)] = -1
mx, mi = sims.max(dim=1)
OUT["A_row_ones_mean"] = round(row_ones, 2)
OUT["A_self_maxsim"] = None
OUT["A_false_exact_ge_097"] = int((mx >= 0.97).sum())
OUT["A_false_exact_top1_mismatch"] = int(((mx >= 0.97) & (mi != torch.tensor(picks))).sum())
OUT["A_maxsim_stats"] = {"mean": round(float(mx.mean()), 4), "max": round(float(mx.max()), 4)}
del keys, q, sims, mem_bad

# control: correct k
mem_ok = EpisodicMemory.load(COMP, "cpu")
OUT["A_control_attr"] = mem_ok.sdr_k
k_ok = mem_ok.keys
q2 = _sdr_binary(k_ok[picks], 64, dtype=torch.float32)
mx2 = torch.zeros(len(picks)); mi2 = torch.zeros(len(picks), dtype=torch.long)
for i in range(len(picks)):
    s = (q2[i:i+1] @ k_ok.T) / 64.0
    s[0, int(picks[i])] = -1
    v, j = s.max(dim=1)
    mx2[i] = v; mi2[i] = j
OUT["A_control_false_exact_ge_097"] = int((mx2 >= 0.97).sum())
OUT["A_control_maxsim_mean"] = round(float(mx2.mean()), 4)
OUT["A_control_nn_top1_matches_gold_rate"] = round(float((mi2 == torch.tensor(picks)).float().mean()), 4)
del mem_ok, k_ok, q2

# ---- B. max_items silent drop on first write ----
m = EpisodicMemory.load(COMP, "cpu")
n0 = len(m)
m.max_items = 50000  # what OwnBrain.__init__ does (default max_items=50000)
k = m.keys[:3].clone(); v = m.vals[:3].clone(); s = m.surprises[:3].clone(); d = m.doc_ids[:3].clone()
m.write(k, v, s, doc_ids=d)
OUT["B_len_before"] = n0; OUT["B_len_after_3row_write"] = len(m); OUT["B_max_items_after"] = m.max_items
docs_meta = m.meta.get("docs", {})
OUT["B_docs_meta_count_after_drop"] = len(docs_meta)
# how many rows still have valid doc ids vs docs meta
present = set(int(x) for x in torch.unique(m.doc_ids).tolist())
OUT["B_doc_ids_present_after_drop"] = sorted(present)[:10]
OUT["B_doc_ids_present_count"] = len(present)
del m

# ---- C. span50 stale keys_shape / save-load ----
sp = torch.load(ROOT / "cortex_v2/episodic_memory_16k_span50.pt", map_location="cpu", weights_only=False)
OUT["C_span50_keys_shape_field"] = sp["keys_shape"]
OUT["C_span50_keys_actual"] = list(sp["keys"].shape)
OUT["C_span50_vals"] = sp["vals"].numel()
OUT["C_span50_meta_pruning"] = sp["meta"].get("pruning")
sp64 = torch.load(ROOT / "cortex_v2/episodic_memory_16k_span64.pt", map_location="cpu", weights_only=False)
OUT["C_span64_meta_pruning"] = sp64["meta"].get("pruning")
OUT["C_span64_keys_shape_field"] = sp64["keys_shape"]; OUT["C_span64_keys_actual"] = list(sp64["keys"].shape)
m_sp = EpisodicMemory.load(ROOT / "cortex_v2/episodic_memory_16k_span50.pt", "cpu")
OUT["C_span50_load_ok_len"] = len(m_sp)
del sp, sp64, m_sp

# ---- D. v3 roundtrip of a small slice: fields preserved? ----
tmp = Path(tempfile.gettempdir()) / "_probe_roundtrip.pt"
m2 = EpisodicMemory.load(COMP, "cpu")
small = EpisodicMemory(m2.dim, "cpu", max_items=1000, key_mode=m2.key_mode, sdr_k=m2.sdr_k)
idx = torch.arange(0, len(m2), 1000)
small.keys = m2.keys[idx].clone(); small.vals = m2.vals[idx].clone()
small.surprises = m2.surprises[idx].clone(); small.doc_ids = m2.doc_ids[idx].clone()
small.meta = dict(m2.meta)
small.save(tmp, meta=small.meta)
if torch.cuda.is_available():
    pass
r = torch.load(tmp, map_location="cpu", weights_only=False)
OUT["D_roundtrip"] = {"N": int(r["keys"].shape[0]), "keys_shape_field": r["keys_shape"],
                     "keys_packed": r["keys_packed"], "key_mode": r["key_mode"], "sdr_k": r["sdr_k"],
                     "surp_u8": r.get("surprises_u8"), "meta_docs": len(r["meta"].get("docs", {})),
                     "bytes": os.path.getsize(tmp)}
m3 = EpisodicMemory.load(tmp, "cpu")
OUT["D_roundtrip_reload"] = {"len": len(m3), "key_mode": m3.key_mode, "sdr_k": m3.sdr_k,
                             "keys_equal": bool(torch.equal(m3.keys.to(torch.float16).cpu(), small.keys.to(torch.float16).cpu())),
                             "surp_maxdiff": round(float((m3.surprises - small.surprises).abs().max()), 5)}
os.remove(tmp)
OUT["D_read_key_shape_usage"] = "keys_shape is written but not read by load()"

# ---- E. dense store loaded with key_mode='sdr', sdr_k stored? ----
# synthetic dense store
dense = EpisodicMemory(512, "cpu", max_items=100, key_mode="dense")
k3 = torch.randn(5, 512)
dense.write(k3, torch.tensor([1,2,3,4,5]), torch.tensor([.1,.2,.3,.4,.5]), doc_ids=torch.tensor([0,0,1,1,1]))
tmp2 = Path(tempfile.gettempdir()) / "_probe_dense.pt"
dense.save(tmp2, meta={"docs": {}})
ms = EpisodicMemory.load(tmp2, "cpu", key_mode="sdr", sdr_k=32)
OUT["E_dense_to_sdr_attr"] = {"key_mode": ms.key_mode, "sdr_k": ms.sdr_k, "row_ones": [int(x) for x in ms.keys.sum(1).tolist()]}
os.remove(tmp2)
print(json.dumps(OUT, indent=1))
(ROOT / "council/runs/2026-12-22_root_x10/_probe_cpu_out.json").write_text(json.dumps(OUT, indent=1), encoding="utf-8")
