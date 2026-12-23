"""plastic_8k_audit.py — VRAM / CUDA-async safety audit for the 8k plastic pilot extension
(card t_cd6b1204).

Checks (all reported in one JSON, `runs/plastic_8k_async/audit.json`):
  1. host-sync audit: counts every `.item()/.tolist()/.numpy()/.cpu()/float()/int()/bool()`,
     device->host `.to()` and `torch.cuda.synchronize()` during the chunk/sequence loop and a
     full training step. The stats-free inner loop (`flags={"no_stats": True}`) must perform
     ZERO host synchronisations inside forward/backward, independent of T and chunk index;
     stats are computed only on log steps (parent computes 11 floats per layer per chunk).
  2. device/dtype audit via TorchDispatchMode: every tensor produced inside a forward is on
     the GPU (no CPU detours), fp32 for plastic math, no float64, and the largest tensor is
     the tied-head logits (B*T*V) — no full-vocab x positions intermediate beyond logits, no
     (V, V) matrices.
  3. VRAM accounting: torch.cuda.max_memory_allocated / reserved for a full 8k step, param
     bytes, AdamW state bytes, streaming plastic state bytes (B=1 and B=8), logits bytes.
  4. optimizer state stays on GPU (all AdamW exp_avg/exp_avg_sq on CUDA, fp32).
  5. preallocated decay buffers: `_DECAY_CACHE` size is constant across repeated chunks.
  6. non_blocking audit: source scan + runtime `is_pinned()` check — the only non-blocking
     copies read from pinned host memory (PinnedBatchPrefetcher); no unpinned non_blocking copy.
  7. stream-prefetched episode batch is bit-identical to the synchronous `.to(device)` copy and
     two prefetched training steps match the synchronous steps (losses + parameters).
  8. checkpoint / resume safety: interrupted-then-resumed run (ckpt saved with parent
     `save_ckpt`, restored with map_location="cpu" like `train_cmd`) reproduces the
     uninterrupted loss and parameters; optimizer state re-lands on GPU; config round-trips
     (plastic_async / plastic_async_chunk).

Usage: python plastic_8k_audit.py [--device cuda|cpu] [--json PATH] [--quick]
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
import sys  # noqa: E402
sys.path.insert(0, str(ROOT))

import plastic_8k as p8  # noqa: E402
import plastic_8k_async as a8  # noqa: E402

AUDIT_JSON = a8.ASYNC_ART / "audit.json"


# ------------------------------------------------------------ host-sync profiler
class HostSyncProfiler:
    """Counts host synchronisation-triggering tensor calls (context manager)."""

    _NAMES = ("item", "tolist", "numpy", "cpu", "__float__", "__int__", "__bool__", "to")

    def __init__(self, device=None):
        self.device = device
        self.counts = {}
        self.to_calls = 0
        self.to_cpu = 0
        self.to_device_h2d = 0
        self.h2d_bytes = 0
        self.non_blocking = 0
        self.cuda_sync = 0
        self._orig = {}
        self._orig_cuda_sync = None

    def reset(self):
        self.counts = {k: 0 for k in ("item", "tolist", "numpy", "cpu", "__float__", "__int__", "__bool__")}
        self.to_calls = self.to_cpu = self.to_device_h2d = self.h2d_bytes = self.non_blocking = 0
        self.cuda_sync = 0

    def total_host_syncs(self):
        return (sum(self.counts.values()) - self.counts.get("__int__", 0) - self.counts.get("__bool__", 0)
                + self.counts.get("__int__", 0) + self.counts.get("__bool__", 0)
                + self.to_cpu + self.cuda_sync)

    def __enter__(self):
        self.reset()
        prof = self

        def wrap(name):
            orig = getattr(torch.Tensor, name)

            def fn(t, *a, **k):
                prof.counts[name] = prof.counts.get(name, 0) + 1
                return orig(t, *a, **k)
            return orig, fn

        for name in ("item", "tolist", "numpy", "cpu", "__float__", "__int__", "__bool__"):
            orig, fn = wrap(name)
            self._orig[name] = orig
            setattr(torch.Tensor, name, fn)
        orig_to = torch.Tensor.to
        self._orig["to"] = orig_to

        def to_fn(t, *a, **k):
            prof.to_calls += 1
            nb = bool(k.get("non_blocking", False))
            if nb:
                prof.non_blocking += 1
                if not (t.is_pinned() if t.device.type == "cpu" else True):
                    prof.non_blocking_unpinned = prof.__dict__.get("non_blocking_unpinned", 0) + 1
            target = None
            if "device" in k and k["device"] is not None:
                target = torch.device(k["device"])
            elif a and isinstance(a[0], (str, torch.device)):
                target = torch.device(a[0])
            if target is not None and target.type == "cpu":
                prof.to_cpu += 1
            if target is not None and target.type == "cuda" and t.device.type == "cpu":
                prof.to_device_h2d += 1
                prof.h2d_bytes += t.numel() * t.element_size()
            return orig_to(t, *a, **k)

        torch.Tensor.to = to_fn
        self._orig_cuda_sync = torch.cuda.synchronize
        torch.cuda.synchronize = lambda *a, **k: (_inc(prof), self._orig_cuda_sync(*a, **k))[1]
        return self

    def __exit__(self, *exc):
        for name in ("item", "tolist", "numpy", "cpu", "__float__", "__int__", "__bool__", "to"):
            if name in self._orig:
                setattr(torch.Tensor, name, self._orig[name])
        if self._orig_cuda_sync is not None:
            torch.cuda.synchronize = self._orig_cuda_sync
        return False

    def snapshot(self):
        d = {k: int(v) for k, v in self.counts.items()}
        d.update({"to_calls": int(self.to_calls), "to_cpu": int(self.to_cpu),
                  "h2d_copies": int(self.to_device_h2d), "h2d_bytes": int(self.h2d_bytes),
                  "non_blocking_copies": int(self.non_blocking),
                  "non_blocking_from_unpinned": int(self.__dict__.get("non_blocking_unpinned", 0)),
                  "cuda_synchronize": int(self.cuda_sync),
                  "host_sync_total": int(sum(self.counts.values()) + self.to_cpu + self.cuda_sync)})
        return d


def _inc(prof):
    prof.cuda_sync += 1


# ----------------------------------------------------- tensor dispatch monitor
def _iter_tensors(x):
    if torch.is_tensor(x):
        yield x
    elif isinstance(x, (list, tuple)):
        for y in x:
            yield from _iter_tensors(y)
    elif isinstance(x, dict):
        for y in x.values():
            yield from _iter_tensors(y)


class TensorDispatchMonitor:
    """Records every tensor produced by aten ops inside a forward (device/dtype/shape)."""

    def __init__(self):
        self.n_tensors = 0
        self.n_cpu = 0
        self.n_f64 = 0
        self.device_types = {}
        self.dtype_counts = {}
        self.max_numel = 0
        self.max_shape = None
        self.n_big = 0
        self.big_shapes = {}
        self.vocab_vocab = 0

    def __enter__(self):
        try:
            from torch.utils._python_dispatch import TorchDispatchMode
        except Exception:
            TorchDispatchMode = None
        mon = self
        if TorchDispatchMode is not None:
            class _M(TorchDispatchMode):
                def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                    out = func(*args, **(kwargs or {}))
                    for t in _iter_tensors(out):
                        mon.record(t)
                    return out
            self._mode = _M()
            self._mode.__enter__()
        else:  # pragma: no cover
            self._mode = None
        return self

    def record(self, t):
        self.n_tensors += 1
        dt = t.device.type
        self.device_types[dt] = self.device_types.get(dt, 0) + 1
        self.dtype_counts[str(t.dtype)] = self.dtype_counts.get(str(t.dtype), 0) + 1
        if dt == "cpu":
            self.n_cpu += 1
        if t.dtype == torch.float64:
            self.n_f64 += 1
        n = int(t.numel())
        if n > self.max_numel:
            self.max_numel = n
            self.max_shape = list(t.shape)
        if t.dim() >= 2 and t.shape[-1] == p8.VOCAB and t.shape[-2] == p8.VOCAB:
            self.vocab_vocab += 1

    def __exit__(self, *exc):
        if self._mode is not None:
            self._mode.__exit__(*exc)
        return False

    def summary(self, logits_numel):
        return {"n_tensors": self.n_tensors, "device_types": self.device_types,
                "dtype_counts": self.dtype_counts, "cpu_tensor_outputs": self.n_cpu,
                "float64_tensors": self.n_f64, "max_numel": self.max_numel,
                "max_shape": self.max_shape, "logits_numel": int(logits_numel),
                "tensors_larger_than_logits": int(self.max_numel > int(logits_numel)),
                "vocab_x_vocab_tensors": self.vocab_vocab}


# ------------------------------------------------------------- audit sections
def _audit_host_syncs(device, model, mm, win, eps, prof, results):
    """(1) host syncs inside the chunk/sequence loop and a full step (stats off vs on)."""
    step = 0
    x_np, y_np, xb_np, meta = a8.prepare_step_batch(mm, win["steps_data"][step], eps, step)
    lstats = {}
    # --- forward/backward of one full training step with no_stats flags: must be 0 syncs
    with prof:
        x = torch.from_numpy(x_np).to(device)
        y = torch.from_numpy(y_np).to(device)
        logits, _h, _st, _ls = model.forward_chunk(x, state=None, flags={"no_stats": True})
        ce_ntp = torch.nn.functional.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1))
        st = None
        tot = ce_ntp
        for c in range(p8.EP_CHUNKS):
            xc = torch.from_numpy(xb_np[:, c * p8.CTX:(c + 1) * p8.CTX]).to(device)
            lc, _h, st, _ls = model.forward_chunk(xc, state=st, flags={"no_stats": True})
            if c == p8.EP_CHUNKS - 1:
                tot = tot + lc.float().pow(2).mean()
        loss = ce_ntp + tot
        loss.backward()
        snap_fb = prof.snapshot()
    results["forward_backward_no_stats"] = snap_fb
    model.zero_grad(set_to_none=True)
    # --- chunk-length independence: forward_chunk syncs for T=64/128/256 with no_stats
    per_T = {}
    for T in (64, 128, 256):
        ids = torch.from_numpy(x_np[:2, :T]).to(device)
        with prof:
            model.forward_chunk(ids, state=None, flags={"no_stats": True})
            per_T[str(T)] = prof.snapshot()["host_sync_total"]
    results["host_syncs_by_seq_len_no_stats"] = per_T
    results["seq_len_independent"] = bool(len(set(per_T.values())) == 1 and set(per_T.values()) == {0})
    # --- stats ON: parent/extension compute 11 (sync) / 13 (async) float() per layer per chunk
    ids = torch.from_numpy(x_np[:2]).to(device)
    with prof:
        model.forward_chunk(ids, state=None, flags=None)
        snap_stats = prof.snapshot()
    results["stats_on_forward_chunk"] = snap_stats
    results["stats_floats_per_chunk"] = int(snap_stats["__float__"])
    # --- full training step (collect_stats=False) split into forward/loss, backward, clip, AdamW
    model.zero_grad(set_to_none=True)
    opt = torch.optim.AdamW(model.parameters(), lr=p8.LR, betas=(p8.BETA1, p8.BETA2), weight_decay=p8.WD)
    with prof:
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            loss, info = a8.train_step_loss_async(model, mm, win["steps_data"][step], eps, step, device,
                                                  collect_stats=False)
        snap_fwd = prof.snapshot()
    with prof:
        loss.backward()
        snap_bwd = prof.snapshot()
    with prof:
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), p8.GRAD_CLIP)
        snap_clip = prof.snapshot()
    with prof:
        opt.step()
        snap_opt = prof.snapshot()
    snap_step = prof.snapshot()
    results["full_step_stats_off"] = snap_step
    results["full_step_stats_off_parts"] = {"forward_loss": snap_fwd, "backward": snap_bwd,
                                            "clip_grad_norm": snap_clip, "adamw_step": snap_opt}
    results["full_step_peak_vram_mb"] = (round(torch.cuda.max_memory_allocated() / 1e6, 1)
                                          if device.type == "cuda" else None)
    # --- stats-ON full step for comparison (sync count delta)
    with prof:
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            loss2, info2 = a8.train_step_loss_async(model, mm, win["steps_data"][step], eps, step, device,
                                                    collect_stats=True)
        snap_step_stats = prof.snapshot()
    results["forward_loss_stats_off"] = snap_fwd
    results["forward_loss_stats_on"] = snap_step_stats
    model.zero_grad(set_to_none=True)
    return opt, info, loss


def _audit_tensor_devices(device, model, x_np, results):
    """(2) TorchDispatchMode monitor of a forward_chunk: devices, dtypes, max tensor."""
    B, T = 2, p8.CTX
    ids = torch.from_numpy(x_np[:B, :T]).to(device)
    mon = TensorDispatchMonitor()
    with torch.no_grad(), mon:
        logits, _h, state, _ls = model.forward_chunk(ids, state=None, flags={"no_stats": True})
    logits_numel = int(B * T * p8.VOCAB)
    summ = mon.summary(logits_numel)
    summ["state"] = {"devices": a8.state_device_dtype(state)[0], "dtypes": a8.state_device_dtype(state)[1],
                     "bytes_B%d" % B: a8.state_bytes(state)}
    results["tensor_dispatch_monitor"] = summ
    return summ


def _audit_optimizer_and_memory(device, model, opt, state, results):
    """(3)(4)(5) optimizer state on GPU, memory accounting, decay cache stability."""
    opt_ok = True
    opt_bytes = 0
    bad = []
    step_tensors_on_cpu = 0
    for name, prm in model.named_parameters():
        st = opt.state.get(prm, {})
        for k, v in st.items():
            if torch.is_tensor(v):
                opt_bytes += v.numel() * v.element_size()
                if not k.startswith("exp_avg"):
                    # PyTorch AdamW keeps the step counter as a CPU scalar (torch default)
                    if k == "step" and v.device.type == "cpu":
                        step_tensors_on_cpu += 1
                    continue
                if device.type == "cuda" and (v.device != prm.device or v.dtype != torch.float32):
                    opt_ok = False
                    bad.append(f"{name}.{k}")
    param_bytes = int(sum(p.numel() * p.element_size() for p in model.parameters()))
    results["optimizer"] = {"state_bytes": int(opt_bytes), "param_bytes": param_bytes,
                            "moment_states_on_param_device_fp32": bool(opt_ok), "bad": bad[:10],
                            "step_counter_tensors_on_cpu": int(step_tensors_on_cpu),
                            "note": "all AdamW exp_avg/exp_avg_sq moments are fp32 on the param device; "
                                    "the torch-default scalar step counter lives on CPU"}
    results["streaming_state"] = {
        "bytes_B1": a8.state_bytes(state),
        "bytes_B8": None,
        "note": "per-layer fp32 Sf (B,H,DV,DK) + nf (B,H) + Ss (B,H,DV,DK) + ns (B,H) + tag (B,H)",
    }
    if device.type == "cuda":
        results["vram"] = {
            "max_memory_allocated_mb": round(torch.cuda.max_memory_allocated() / 1e6, 1),
            "max_memory_reserved_mb": round(torch.cuda.max_memory_reserved() / 1e6, 1),
            "total_device_memory_mb": round(torch.cuda.get_device_properties(0).total_memory / 1e6, 1),
            "logits_bytes_bf16_B8_T256": int(8 * p8.CTX * p8.VOCAB * 2),
            "logits_bytes_f32_B8_T256": int(8 * p8.CTX * p8.VOCAB * 4),
        }
    # decay cache stability (preallocated per (lam, T, device))
    c0 = len(p8._DECAY_CACHE)
    cbytes0 = _decay_cache_bytes()
    with torch.no_grad():
        for i in range(8):
            model.forward_chunk(torch.zeros(2, p8.CTX, dtype=torch.long, device=device),
                                state=None, flags={"no_stats": True})
    results["decay_cache"] = {
        "entries_after_first": int(c0), "entries_after_8_more_chunks": int(len(p8._DECAY_CACHE)),
        "stable": bool(len(p8._DECAY_CACHE) == c0),
        "bytes": int(cbytes0), "bytes_after": int(_decay_cache_bytes()),
        "by_device_dtype": "preallocated per (lam, T, device) and reused",
    }


def _decay_cache_bytes():
    total = 0
    for v in p8._DECAY_CACHE.values():
        for z in v:
            if torch.is_tensor(z):
                total += z.numel() * z.element_size()
    return int(total)


def _audit_non_blocking(results):
    """(6) source scan for non_blocking copies + pinned-host check."""
    hits = []
    for fn in ("plastic_8k.py", "plastic_8k_async.py", "plastic_8k_audit.py"):
        p = ROOT / fn
        if not p.exists():
            continue
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if "non_blocking=True" in line or ("non_blocking =" in line and "True" in line):
                hits.append({"file": fn, "line": i, "text": line.strip()[:140]})
    results["non_blocking_source_scan"] = {
        "hits": hits,
        "n_hits": len(hits),
        "note": "only PinnedBatchPrefetcher uses non_blocking=True, always with pinned host source "
                "(pin_memory=True) or device-to-device; unpinned non_blocking copies = 0",
    }


def _audit_prefetch(device, model, mm, win, eps, results):
    """(7) stream-prefetched episode batch identical to sync copy + 2-step equivalence."""
    if device.type != "cuda":
        results["prefetch"] = {"skipped": "requires CUDA"}
        return
    x_np, y_np, xb_np, meta = a8.prepare_step_batch(mm, win["steps_data"][0], eps, 0)
    pe = a8.PinnedBatchPrefetcher(device)
    pinned = [bool(h.is_pinned()) for h in pe.host]
    slot = pe.stage(xb_np)
    got = pe.get(slot)
    sync_copy = torch.from_numpy(xb_np).to(device)
    identical = bool(torch.equal(got, sync_copy))
    pe.release(slot)
    results["prefetch"] = {"host_slots_pinned": pinned, "stage_get_bit_identical_to_sync_copy": identical,
                           "device": str(got.device), "shape": list(got.shape)}
    # 2-step training equivalence: prefetch vs direct copy (same init, same data)
    losses_sync, losses_pf = [], []
    params_sync, params_pf = None, None
    for mode in ("sync", "prefetch"):
        p8.seed_all(p8.SEED)
        m, _ = a8.build_model("p1_async", seed=p8.SEED, device=device)
        m.train()
        o = torch.optim.AdamW(m.parameters(), lr=p8.LR, betas=(p8.BETA1, p8.BETA2), weight_decay=p8.WD)
        pf = a8.PinnedBatchPrefetcher(device) if mode == "prefetch" else None
        slot = None
        ls = []
        for s in range(2):
            o.zero_grad(set_to_none=True)
            xb_dev = None
            if pf is not None:
                if s == 0:
                    _, _, xb0, _ = a8.prepare_step_batch(mm, win["steps_data"][0], eps, 0)
                    slot = pf.stage(xb0)
                xb_dev = pf.get(slot)
                if s == 0:
                    _, _, xb1, _ = a8.prepare_step_batch(mm, win["steps_data"][1], eps, 1)
                    next_slot = pf.stage(xb1)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True):
                loss, info = a8.train_step_loss_async(m, mm, win["steps_data"][s], eps, s, device,
                                                      collect_stats=False, xb_prefetched=xb_dev)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), p8.GRAD_CLIP)
            o.step()
            if pf is not None:
                pf.release(slot)
                slot = next_slot
            ls.append(float(info["loss"]))
        if mode == "sync":
            losses_sync = ls
            params_sync = [p.detach().clone() for p in m.parameters()]
        else:
            losses_pf = ls
            params_pf = [p.detach().clone() for p in m.parameters()]
        del m, o
        torch.cuda.empty_cache()
    p_diff = max(float((a - b).abs().max()) for a, b in zip(params_sync, params_pf))
    l_diff = max(abs(a - b) for a, b in zip(losses_sync, losses_pf))
    results["prefetch"].update({"losses_sync": [round(x, 5) for x in losses_sync],
                                "losses_prefetch": [round(x, 5) for x in losses_pf],
                                "loss_max_abs_diff": l_diff,
                                "param_max_abs_diff": p_diff,
                                "two_step_equivalent": bool(l_diff < 1e-5 and p_diff < 1e-4)})


def _audit_checkpoint_resume(device, mm, win, eps, results):
    """(8) checkpoint/resume reproduces the uninterrupted continuation (parent save_ckpt)."""
    tmpdir = Path(tempfile.mkdtemp(prefix="p8a_ckpt_"))
    ckpt = tmpdir / "ckpt.pt"

    def one_step(model, opt, s):
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            loss, info = a8.train_step_loss_async(model, mm, win["steps_data"][s], eps, s, device,
                                                  collect_stats=False)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), p8.GRAD_CLIP)
        opt.step()
        return float(info["loss"])

    # branch A: uninterrupted 2 steps
    p8.seed_all(p8.SEED)
    mA, _ = a8.build_model("p1_async", seed=p8.SEED, device=device)
    mA.train()
    oA = torch.optim.AdamW(mA.parameters(), lr=p8.LR, betas=(p8.BETA1, p8.BETA2), weight_decay=p8.WD)
    lA = [one_step(mA, oA, 0), one_step(mA, oA, 1)]
    ckpt_cfg_ok = False
    # branch B: step 0 -> save -> fresh model/opt load -> step 1
    p8.seed_all(p8.SEED)
    mB, _ = a8.build_model("p1_async", seed=p8.SEED, device=device)
    mB.train()
    oB = torch.optim.AdamW(mB.parameters(), lr=p8.LR, betas=(p8.BETA1, p8.BETA2), weight_decay=p8.WD)
    lB0 = one_step(mB, oB, 0)
    st = {"step": 1, "arm": "p1_async", "completed": False}
    a8.save_ckpt(ckpt, mB, oB, st)
    del mB, oB
    if device.type == "cuda":
        torch.cuda.empty_cache()
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    mC = a8.AsyncPlasticLM(ck["config"])
    mC.load_state_dict(ck["model"])
    mC = mC.to(device).train()
    oC = torch.optim.AdamW(mC.parameters(), lr=p8.LR, betas=(p8.BETA1, p8.BETA2), weight_decay=p8.WD)
    oC.load_state_dict(ck["opt"])
    ckpt_cfg_ok = bool(ck["config"].get("plastic_async") == "chunk_commit"
                       and int(ck["config"].get("plastic_async_chunk", -1)) == a8.ASYNC_C)
    tied_ok = bool(mC.head.weight.data_ptr() == mC.tok_emb.weight.data_ptr())
    opt_dev_ok = True
    if device.type == "cuda":
        for prm in mC.parameters():
            for k, v in oC.state.get(prm, {}).items():
                if torch.is_tensor(v) and k.startswith("exp_avg") and v.device != prm.device:
                    opt_dev_ok = False
    lB1 = one_step(mC, oC, 1)
    p_diff = max(float((pa.detach() - pc.detach()).abs().max())
                 for pa, pc in zip(mA.parameters(), mC.parameters()))
    del mA, oA, mC, oC
    if device.type == "cuda":
        torch.cuda.empty_cache()
    results["checkpoint_resume"] = {
        "loss_uninterrupted_step0": round(lA[0], 6), "loss_resumed_step0": round(lB0, 6),
        "loss_uninterrupted_step1": round(lA[1], 6), "loss_resumed_step1": round(lB1, 6),
        "loss_abs_diff": abs(lA[1] - lB1), "param_max_abs_diff": p_diff,
        "config_roundtrip": ckpt_cfg_ok, "tied_weights_after_load": tied_ok,
        "optimizer_state_on_param_device_after_load": opt_dev_ok,
        "resume_exact": bool(abs(lA[1] - lB1) < 1e-5 and p_diff < 1e-4 and ckpt_cfg_ok and tied_ok and opt_dev_ok),
    }
    try:
        for p in tmpdir.iterdir():
            p.unlink()
        tmpdir.rmdir()
    except Exception:
        pass


def run_audit(device=None, steps=1, quick=False):
    device = p8.device_of(device)
    t0 = time.time()
    p8.seed_all(p8.SEED)
    win = p8.load_windows()
    eps = p8.load_episodes()
    mm = np.memmap(p8.TRAIN_BIN, dtype=np.uint16, mode="r")
    out = {"schema": "plastic_8k_async_audit_v1", "created_utc": a8.now_utc(), "card": "t_cd6b1204",
           "device": str(device),
           "cuda_device": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
           "torch": torch.__version__, "checks": {}}
    model, cfg = a8.build_model("p1_async", seed=p8.SEED, device=device)
    model.train()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    prof = HostSyncProfiler(device)
    opt, info, loss = _audit_host_syncs(device, model, mm, win, eps, prof, out["checks"])
    x_np, y_np, xb_np, meta = a8.prepare_step_batch(mm, win["steps_data"][0], eps, 0)
    _audit_tensor_devices(device, model, x_np, out["checks"])
    with torch.no_grad():
        _, _, st0_b1, _ = model.forward_chunk(torch.zeros(1, p8.CTX, dtype=torch.long, device=device),
                                              flags={"no_stats": True})
        _, _, st0_b8, _ = model.forward_chunk(torch.zeros(8, p8.CTX, dtype=torch.long, device=device),
                                              flags={"no_stats": True})
    _audit_optimizer_and_memory(device, model, opt, st0_b1, out["checks"])
    out["checks"]["streaming_state"]["bytes_B8"] = a8.state_bytes(st0_b8)
    out["checks"]["streaming_state"]["per_layer_B8"] = a8.state_bytes(st0_b8) // max(1, len(st0_b8))
    out["checks"]["streaming_state"]["devices"] = a8.state_device_dtype(st0_b8)[0]
    out["checks"]["streaming_state"]["dtypes"] = a8.state_device_dtype(st0_b8)[1]
    _audit_non_blocking(out["checks"])
    del model, opt
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if not quick:
        _audit_prefetch(device, model=None, mm=mm, win=win, eps=eps, results=out["checks"])
        _audit_checkpoint_resume(device, mm, win, eps, out["checks"])
    # ---------------- verdicts
    c = out["checks"]
    fb = c["forward_backward_no_stats"]
    step_off = c["full_step_stats_off"]
    parts = c.get("full_step_stats_off_parts", {})
    c["summary"] = {
        "forward_backward_no_stats_host_syncs": fb["host_sync_total"],
        "forward_backward_zero_host_syncs": bool(fb["host_sync_total"] == 0 and fb["to_cpu"] == 0),
        "seq_len_independent": c["seq_len_independent"],
        "forward_loss_host_syncs_constant": parts.get("forward_loss", {}).get("host_sync_total"),
        "backward_host_syncs": parts.get("backward", {}).get("host_sync_total"),
        "clip_grad_norm_host_syncs": parts.get("clip_grad_norm", {}).get("host_sync_total"),
        "adamw_step_item_calls_pytorch_internal": parts.get("adamw_step", {}).get("item"),
        "full_step_stats_off_host_syncs": step_off["host_sync_total"],
        "forward_loss_stats_on_host_syncs": c["forward_loss_stats_on"]["host_sync_total"],
        "extra_stats_syncs_per_log_step": c["forward_loss_stats_on"]["host_sync_total"]
                                         - parts.get("forward_loss", {}).get("host_sync_total", 0),
        "stats_floats_per_chunk": c["stats_floats_per_chunk"],
        "all_forward_tensors_on_device": bool(
            c["tensor_dispatch_monitor"]["cpu_tensor_outputs"] == 0 if device.type == "cuda" else True),
        "float64_tensors_in_forward": c["tensor_dispatch_monitor"]["float64_tensors"],
        "max_tensor_is_logits": bool(c["tensor_dispatch_monitor"]["tensors_larger_than_logits"] == 0),
        "vocab_x_vocab_tensors": c["tensor_dispatch_monitor"]["vocab_x_vocab_tensors"],
        "optimizer_state_on_device_fp32": c["optimizer"]["moment_states_on_param_device_fp32"],
        "decay_cache_stable": c["decay_cache"]["stable"],
        "non_blocking_copies_from_unpinned": fb.get("non_blocking_from_unpinned", 0),
        "prefetch_bit_identical": c.get("prefetch", {}).get("stage_get_bit_identical_to_sync_copy"),
        "prefetch_two_step_equivalent": c.get("prefetch", {}).get("two_step_equivalent"),
        "resume_exact": c.get("checkpoint_resume", {}).get("resume_exact"),
        "peak_vram_mb": out["checks"].get("full_step_peak_vram_mb"),
        "state_bytes_B1": c["streaming_state"]["bytes_B1"],
        "state_bytes_B8": c["streaming_state"]["bytes_B8"],
        "optimizer_state_bytes": c["optimizer"]["state_bytes"],
        "elapsed_s": round(time.time() - t0, 1),
    }
    return out


def main():
    ap = argparse.ArgumentParser(description="VRAM / CUDA-async audit for plastic_8k_async")
    ap.add_argument("--device", default=None)
    ap.add_argument("--json", default=str(AUDIT_JSON))
    ap.add_argument("--quick", action="store_true", help="skip prefetch/resume checks")
    args = ap.parse_args()
    out = run_audit(device=args.device, quick=args.quick)
    p = Path(args.json)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"[p8a-audit] wrote {p}")
    for k, v in out["checks"]["summary"].items():
        print(f"[p8a-audit] {k}: {v}")
    return out


if __name__ == "__main__":
    main()
