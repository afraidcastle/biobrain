"""Probe: OwnBrain.save() dual-channel persistence, duplicate SDR keys, append cost."""
import json, sys, time, tempfile, os
from pathlib import Path
import numpy as np
import torch

ROOT = Path(r"C:\Users\User\OneDrive\Desktop\Experiment")
sys.path.insert(0, str(ROOT))
from cortex_v2 import OwnCortex, OwnBrain
from live import EpisodicMemory

OUT = {}
SCR = Path(r"C:\Users\User\AppData\Local\hermes\cache\scratch")
SCR.mkdir(parents=True, exist_ok=True)

# ---- F. dual-channel save/load consistency on a scratch-only brain ----
cortex = OwnCortex(ROOT / "runs/abl_16k_fullkv_gelu_full/best.pt")
b = OwnBrain(cortex, memory_path=None, gate_threshold=None)
b.exact_memory = EpisodicMemory(cortex.d, cortex.device, max_items=10000, key_mode="sdr", sdr_k=64)
b.exact_memory_path = "IN_MEMORY_EXACT"
t0 = time.time()
res = b.read_text("The quick brown fox jumps over the lazy dog. " * 12, max_tokens=120)
OUT["F_read"] = {"n": res["n"], "primary_len": len(b.memory), "exact_len": len(b.exact_memory),
                 "secs": round(time.time() - t0, 2)}
p_save = SCR / "_probe_own_save.pt"
b.save(p_save)
OUT["F_files_after_save"] = [x.name for x in SCR.glob("_probe_own_save*")]
r = torch.load(p_save, map_location="cpu", weights_only=False)
OUT["F_saved_primary_N"] = int(r["keys"].shape[0]); OUT["F_saved_meta_keys"] = list(r["meta"].keys())
OUT["F_saved_docs"] = len(r["meta"].get("docs", {}))
# reload exactly like chat.py does: primary path + exact path (the exact path never written)
b2 = OwnBrain(cortex, memory_path=p_save, gate_threshold=None)
OUT["F_reload_primary_len"] = len(b2.memory)
OUT["F_reload_exact_len"] = None if b2.exact_memory is None else len(b2.exact_memory)
OUT["F_exact_path_after_reload"] = b2.exact_memory_path
# exact channel docs meta before reload before save
OUT["F_exact_meta_docs_before_save"] = len(b.exact_memory.meta.get("docs", {}) or {})
OUT["F_exact_meta_has_docs_after_write"] = bool(b.exact_memory.meta.get("docs"))
os.remove(p_save)
del b2

# ---- G. duplicate / near-duplicate SDR keys in x10 store ----
COMP = ROOT / "cortex_v2/episodic_memory_16k_x10_compressed.pt"
ck = torch.load(COMP, map_location="cpu", weights_only=False)
kp = ck["keys"]  # [N,64] uint8 packed
N = kp.shape[0]
OUT["G_N"] = int(N)
# exact duplicate rows via numpy view
arr = kp.numpy()
uniq = np.unique(arr, axis=0)
OUT["G_unique_keys"] = int(len(uniq)); OUT["G_duplicate_rows"] = int(N - len(uniq))
del ck, kp, arr, uniq

# ---- H. append cost (torch.cat) at 10x on GPU ----
comp = EpisodicMemory.load(COMP, cortex.device)
m = EpisodicMemory(comp.dim, cortex.device, max_items=500000, key_mode="sdr", sdr_k=64)
m.keys = comp.keys.clone(); m.vals = comp.vals.clone(); m.surprises = comp.surprises.clone(); m.doc_ids = comp.doc_ids.clone()
pad_k = torch.zeros(256, comp.dim, dtype=m.keys.dtype, device=m.keys.device)
pad_v = torch.zeros(256, dtype=torch.long, device=m.keys.device)
pad_s = torch.zeros(256, device=m.keys.device)
pad_d = torch.zeros(256, dtype=torch.long, device=m.keys.device)
torch.cuda.synchronize(); t0 = time.time()
for _ in range(31):
    m.write(pad_k, pad_v, pad_s, doc_ids=pad_d)
torch.cuda.synchronize()
OUT["H_append_31x256_to_160k_gpu_s"] = round(time.time() - t0, 2)
OUT["H_final_len"] = len(m); OUT["H_new_store_MB"] = round(N * 0 + m.keys.numel() * m.keys.element_size() / 1e6, 1)
OUT["H_gpu_alloc_MB"] = round(torch.cuda.memory_allocated() / 1e6, 1)
del m, comp, pad_k, pad_v, pad_s, pad_d
torch.cuda.empty_cache()

# ---- I. CPU-mode load footprint for 10x raw (device='cpu' float32 keys) ----
t0 = time.time()
rc = EpisodicMemory.load(ROOT / "cortex_v2/episodic_memory_16k_x10_raw.pt", "cpu")
OUT["I_cpu_load_x10raw_s"] = round(time.time() - t0, 2)
OUT["I_cpu_keys_dtype"] = str(rc.keys.dtype)
OUT["I_cpu_keys_MB"] = round(rc.keys.numel() * rc.keys.element_size() / 1e6, 1)
t0 = time.time()
q = rc.keys[:1].float()
for _ in range(3):
    v, s = rc.nearest(q)
torch.set_num_threads(1) if False else None
OUT["I_cpu_nearest_1q_s_avg"] = round((time.time() - t0) / 3, 3)
del rc
print(json.dumps(OUT, indent=1))
(ROOT / "council/runs/2026-12-22_root_x10/_probe_save_out.json").write_text(json.dumps(OUT, indent=1), encoding="utf-8")
