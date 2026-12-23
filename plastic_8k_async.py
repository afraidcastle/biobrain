"""plastic_8k_async.py — asynchronous/delayed plasticity extension of the 8k plastic pilot
(card t_cd6b1204, builds on parent card t_b68d52d0 / `plastic_8k.py`).

Question (pre-registered in `plastic_8k_async_protocol.md`): does a **chunk-commit**
(asynchronous / delayed) plasticity rule — reads at every token, plastic fast-weight state
updated only at sub-chunk boundaries (C = 64 tokens), so a write only becomes readable at the
end of the sub-chunk in which it was made — beat or match the exact **sync** control
(immediate per-token writes, parent p1) on `recall_far` without hurting cloze / lm_block?

Arms (both use the parent p1 architecture/parameters/init exactly; only the read/write
timing differs):
  p1_sync   parent p1: S_t = lam S_{t-1} + w_t v_t k_t^T, read at t uses S_t (same token);
            implemented by the parent `dual_trace_read` chunkwise-parallel form (exact
            sync control; bit-identical outputs/stats to `FastWeightLayer.forward`).
  p1_async  chunk-commit: identical projections, gates eta, CaMKII tag and slow gate eta_s;
            the readable fast/slow weight matrices + normalisers are frozen inside each
            C = 64-token sub-chunk (reads at every token use the state committed at the
            previous boundary; read staleness = t % C + 1 tokens, mean 32.5, max 64) and the
            sub-chunk's writes commit at its boundary with the exact same lam-decay
            recurrence as sync (so boundary states equal sync boundary states). Deterministic:
            no thread races, no atomics; a single fixed sub-chunk grid.

Also implemented here (card scope items 2-3):
  * slow sequential token-by-token reference implementations (float64) of the sync dual-trace
    recurrence, the chunk-commit recurrence and the generic p2 linear memory, used to
    unit-test the chunkwise-parallel forms (max abs diff < 1e-5);
  * `bench_cmd`: chunkwise-parallel vs sequential forward(+backward) timing / tokens-per-s
    for the p1 bio layer and p2 generic layer at the real 8k layer dims;
  * optional stats-free inner loop (`flags={"no_stats": True}`) so the training step performs
    zero host synchronisations inside the chunk/sequence loop (stats only on log steps);
  * double-buffered pinned-host -> CUDA-stream episode-batch prefetcher, verified
    bit-identical to the synchronous copy path;
  * train / val / eval / summarize for p1_sync + p1_async on the frozen 8k dev ruler;
  * `plastic_8k_audit.py` holds the VRAM / CUDA-async audit check script.

Subcommands
  smoke     2-step GPU smoke per async arm (<= 3 min) -> runs/plastic_8k_async/smoke/
  sanity    tiny-model loss-decrease + gate gradient-flow check (sync + async)
  bench     chunkwise-parallel vs slow sequential reference (fwd / fwd+bwd tok/s)
  train     --arm {p1_sync,p1_async} [--resume] [--max-steps N] [--max-seconds S] [--prefetch]
  val       --arm ...   trainer-val NLL/BPB on v2_8k/val.bin (fixed grid)
  eval      --arm ... [--plug gateoff|gate1|stateoff|randomwrite] [--ckpt PATH] 8k dev ruler
  summarize paired stats vs sync control + optional p0 -> plastic_8k_async_results.json/.md
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
import sys  # noqa: E402
sys.path.insert(0, str(ROOT))

import plastic_8k as p8  # noqa: E402
import stats_conventions as sc  # noqa: E402

# --------------------------------------------------------------------- constants
ASYNC_C = 64                       # pre-registered sub-chunk (commit granularity) in tokens
ASYNC_MARGIN_TOP1_PP = 5.0         # pre-registered non-inferiority margin on recall_far top-1
ASYNC_MARGIN_NLL = 0.10            # pre-registered non-inferiority margin on recall_far NLL/token
ASYNC_ARMS = ("p1_sync", "p1_async")
ASYNC_MODES = {"p1_sync": "sync", "p1_async": "chunk_commit"}
ASYNC_ART = ROOT / "runs" / "plastic_8k_async"
ASYNC_EVALS = ASYNC_ART / "evals"
ASYNC_SMOKE = ASYNC_ART / "smoke"
ASYNC_VAL = ASYNC_ART / "val"
ASYNC_OUT_JSON = ROOT / "plastic_8k_async_results.json"
ASYNC_OUT_MD = ROOT / "plastic_8k_async_results.md"
ASYNC_CONFIG_MIRROR = ROOT / "configs" / "plastic_8k_async.json"
ASYNC_PRIMARY_COMPARISONS = (("p1_async", "p1_sync"), ("p1_async", "p0"))
ASYNC_PLUGS = {"p1_async": ("gateoff", "gate1", "stateoff", "randomwrite")}
ASYNC_PARAMS_EXPECTED = p8.P1_PARAMS_EXPECTED
RW_BASE_SEED = p8.RW_BASE_SEED


def now_utc() -> str:
    return p8.now_utc()


# ====================================================================== config
def cfg_for_arm(arm: str, tiny: bool = False, seed: int = p8.SEED):
    """Parent p1 config + the async/delay fields; identical RNG stream => identical init."""
    if arm not in ASYNC_MODES:
        raise ValueError(f"unknown async arm {arm}")
    cfg = p8.cfg_for_arm("p1", tiny=tiny, seed=seed)
    cfg["arm"] = arm
    cfg["plastic_async"] = ASYNC_MODES[arm]
    cfg["plastic_async_chunk"] = int(ASYNC_C)
    return cfg


def build_model(arm: str, tiny: bool = False, seed: int = p8.SEED, device=None):
    cfg = cfg_for_arm(arm, tiny=tiny, seed=seed)
    p8.seed_all(seed)
    model = AsyncPlasticLM(cfg)
    if device is not None:
        model = model.to(device)
    return model, cfg


# ==================================================== async plastic layer math
def project_bio(layer, x, state=None, flags=None):
    """Exact copy of the parent p1 projection/gate/tag math (verified bit-identical by tests)."""
    B, T, _ = x.shape
    H, dk, dv = layer.H, layer.dk, layer.dv
    h = layer.ln(x.float())
    q = layer.w_q(h).view(B, T, H, dk).transpose(1, 2)
    kp = layer.w_k(h).view(B, T, H, dk).transpose(1, 2)
    vp = layer.w_v(h).view(B, T, H, dv).transpose(1, 2)
    q = F.normalize(q, dim=-1, eps=1e-6)
    perm = layer._rw_perm(T, x.device, flags)
    kk = F.softplus(kp)
    if layer.kwta < dk:
        topv, topi = kk.topk(layer.kwta, dim=-1)
        kk = torch.zeros_like(kk).scatter_(-1, topi, topv)
    k = kk / (kk.norm(dim=-1, keepdim=True) + 1e-6)
    v = F.softplus(vp)
    if perm is not None:
        v = v.index_select(2, perm)
    c = (q * k).sum(-1)
    eta = torch.sigmoid(layer.gate_a.view(1, H, 1) * c + layer.gate_b.view(1, H, 1))
    if flags:
        if flags.get("gate") == "off":
            eta = torch.zeros_like(eta)
        elif flags.get("gate") == "one":
            eta = torch.ones_like(eta)
    Dtag, pwtag, _ = p8._cached_decay_scalar(p8.LAM_TAG, T, x.device)
    tag = torch.matmul(eta.unsqueeze(-2), Dtag.transpose(-1, -2)).squeeze(-2)
    if state is not None and state.get("tag") is not None:
        tag = tag + pwtag.view(1, 1, T) * state["tag"][:, :, None]
    etas = eta * (tag / (tag + 1.0))
    s_k = k.sum(-1)
    return q, k, v, eta, etas, tag, s_k


def dual_trace_chunk_commit(q, k, v, w_f, w_s, lam_f, lam_s, s_k, state_f=None, state_s=None,
                            eps=p8.NORM_EPS, chunk=ASYNC_C):
    """Chunk-commit (delayed) dual-timescale read in chunkwise-parallel form (float32).

    For each sub-chunk [a, b) of length c = b - a (b = min(a + C, T)):
      read at every token t in [a, b):  y_t = 0.5 * S_vis @ q_t / (n_vis + eps)   (state frozen)
      commit at boundary b:
        S_new = lam^c S_vis + sum_{s in [a,b)} lam^(b-1-s) w_s v_s k_s^T
        n_new = lam^c n_vis + sum_{s in [a,b)} lam^(b-1-s) w_norm_s s_k_s
    The boundary state equals the sync state at token b-1 exactly; only intra-sub-chunk reads
    are stale (staleness t % C + 1 tokens). Deterministic, no per-token loop, no atomics.
    Returns (y_f, y_s, Sf, nf, Ss, ns) with the same shapes as `dual_trace_read`.
    """
    B, H, T, _ = q.shape
    dev, dt = q.device, q.dtype
    C = int(chunk)
    dv = v.shape[-1]
    Sf = nf = Ss = ns = None
    if state_f is not None:
        Sf, nf = state_f
    if state_s is not None:
        Ss, ns = state_s
    yf_parts, ys_parts = [], []
    for a in range(0, T, C):
        b = min(a + C, T)
        c = b - a
        qc = q[:, :, a:b]
        if Sf is None:
            yf_c = torch.zeros(B, H, c, dv, device=dev, dtype=dt)
            nf_c = nf
        else:
            yf_c = 0.5 * torch.matmul(qc, Sf.transpose(-1, -2)) / (nf[:, :, None, None] + eps)
        if Ss is None:
            ys_c = torch.zeros(B, H, c, dv, device=dev, dtype=dt)
        else:
            ys_c = 0.5 * torch.matmul(qc, Ss.transpose(-1, -2)) / (ns[:, :, None, None] + eps)
        yf_parts.append(yf_c)
        ys_parts.append(ys_c)
        t = torch.arange(c, device=dev)
        dec_f = (float(lam_f) ** (c - 1 - t)).to(dt)
        dec_s = (float(lam_s) ** (c - 1 - t)).to(dt)
        kc = k[:, :, a:b]
        vc = v[:, :, a:b]
        Sf_new = torch.matmul(((w_f[:, :, a:b] * dec_f.view(1, 1, c))[:, :, :, None] * vc).transpose(-1, -2), kc)
        Ss_new = torch.matmul(((w_s[:, :, a:b] * dec_s.view(1, 1, c))[:, :, :, None] * vc).transpose(-1, -2), kc)
        nf_new = (w_f[:, :, a:b] * s_k[:, :, a:b] * dec_f.view(1, 1, c)).sum(-1)
        ns_new = (w_s[:, :, a:b] * s_k[:, :, a:b] * dec_s.view(1, 1, c)).sum(-1)
        if Sf is not None:
            pwf = float(lam_f) ** c
            Sf_new = Sf_new + pwf * Sf
            nf_new = nf_new + pwf * nf
        if Ss is not None:
            pws = float(lam_s) ** c
            Ss_new = Ss_new + pws * Ss
            ns_new = ns_new + pws * ns
        Sf, nf, Ss, ns = Sf_new, nf_new, Ss_new, ns_new
    yf = yf_parts[0] if len(yf_parts) == 1 else torch.cat(yf_parts, dim=2)
    ys = ys_parts[0] if len(ys_parts) == 1 else torch.cat(ys_parts, dim=2)
    return yf, ys, Sf, nf, Ss, ns


def plastic_forward(layer, x, state=None, flags=None, mode="sync", chunk=ASYNC_C):
    """Bio plastic layer forward for sync (parent p1) or chunk-commit (async) timing."""
    if layer.mode != "bio":
        if mode != "sync":
            raise ValueError("async chunk-commit mode is registered for the bio (p1) pathway only")
        return layer.forward(x, state=state, flags=flags)
    if mode not in ("sync", "chunk_commit"):
        raise ValueError(f"unknown plastic mode {mode}")
    B, T, _ = x.shape
    H, dk, dv = layer.H, layer.dk, layer.dv
    q, k, v, eta, etas, tag, s_k = project_bio(layer, x, state=state, flags=flags)
    st_f = (state["sf"], state["nf"]) if state is not None else None
    st_s = (state["ss"], state["ns"]) if state is not None else None
    if mode == "sync":
        y_f, y_s, Sf, nf, Ss, ns = p8.dual_trace_read(
            q, k, v, eta, etas, p8.LAM_F, p8.LAM_S, s_k, state_f=st_f, state_s=st_s)
    else:
        y_f, y_s, Sf, nf, Ss, ns = dual_trace_chunk_commit(
            q, k, v, eta, etas, p8.LAM_F, p8.LAM_S, s_k, state_f=st_f, state_s=st_s, chunk=chunk)
    y = y_f + y_s
    out = layer.w_o(y.transpose(1, 2).reshape(B, T, H * dv))
    new_state = {"sf": Sf, "nf": nf, "ss": Ss, "ns": ns, "tag": tag[:, :, -1]}
    stats = {}
    if not (flags and flags.get("no_stats")):
        stats = {
            "gate_mean": float(eta.mean().detach()), "gate_std": float(eta.std().detach()),
            "gate_slow_mean": float(etas.mean().detach()),
            "tag_mean": float(tag.mean().detach()),
            "sf_norm": float(Sf.norm(dim=(-1, -2)).mean().detach()),
            "ss_norm": float(Ss.norm(dim=(-1, -2)).mean().detach()),
            "nf_mean": float(nf.mean().detach()), "ns_mean": float(ns.mean().detach()),
            "snorm": float(s_k.mean().detach()), "v_mean": float(v.mean().detach()),
            "out_rms": float(out.pow(2).mean().sqrt().detach()),
        }
        if mode == "chunk_commit":
            tt = torch.arange(T, device=x.device)
            stale = (tt % int(chunk) + 1).to(torch.float32)
            stats.update({"commit_delay_tokens": float(chunk),
                          "read_staleness_mean": float(stale.mean()),
                          "read_staleness_max": float(stale.max())})
    return x + out.to(x.dtype), new_state, stats


class AsyncPlasticLM(p8.PlasticLM):
    """8k CortexLM backbone + bio plastic layers with sync or chunk-commit read/write timing."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.plastic_async = str(cfg.get("plastic_async", "sync"))
        self.plastic_async_chunk = int(cfg.get("plastic_async_chunk", ASYNC_C))
        if self.plastic_async not in ("sync", "chunk_commit"):
            raise ValueError(f"unknown plastic_async mode {self.plastic_async}")

    def forward_chunk(self, ids, state=None, flags=None):
        """One chunk ids (B,T<=ctx) -> logits, h, new_state, layer_stats."""
        B, T = ids.shape
        if T > self.ctx:
            ids = ids[:, -self.ctx:]
            T = self.ctx
        pos = torch.arange(T, device=ids.device)
        x = self.drop(self.tok_emb(ids) + self.pos_emb(pos)[None, :, :])
        new_state = {}
        layer_stats = {}
        for bi, blk in enumerate(self.blocks):
            x = blk(x)
            key = str(bi)
            if key in self.plastic:
                st = state.get(key) if state is not None else None
                with torch.autocast(device_type=x.device.type, enabled=False):
                    x, st_new, stats = plastic_forward(
                        self.plastic[key], x.float() if x.dtype != torch.float32 else x, st, flags,
                        mode=self.plastic_async, chunk=self.plastic_async_chunk)
                new_state[key] = st_new
                layer_stats[key] = stats
        h = self.ln_f(x)
        logits = self.head(h)
        return logits, h, new_state, layer_stats


def state_bytes(state) -> int:
    return int(sum(v.numel() * v.element_size() for d in state.values() for v in d.values()
                   if torch.is_tensor(v)))


def state_device_dtype(state):
    devs, dts = set(), set()
    for d in state.values():
        for v in d.values():
            if torch.is_tensor(v):
                devs.add(str(v.device))
                dts.add(str(v.dtype))
    return sorted(devs), sorted(dts)


# ============================================== slow sequential references (tests)
def dual_trace_read_sequential(q, k, v, w_f, w_s, lam_f, lam_s, s_k, state_f=None, state_s=None,
                               eps=p8.NORM_EPS, dtype=torch.float64):
    """Slow token-by-token reference of the *sync* recurrence: read at t includes write t."""
    qd, kd, vd, wfd, wsd, skd = [z.to(dtype) for z in (q, k, v, w_f, w_s, s_k)]
    B, H, T, dk = qd.shape
    dv = vd.shape[-1]
    Sf = torch.zeros(B, H, dv, dk, dtype=dtype, device=q.device)
    nf = torch.zeros(B, H, dtype=dtype, device=q.device)
    Ss = torch.zeros(B, H, dv, dk, dtype=dtype, device=q.device)
    ns = torch.zeros(B, H, dtype=dtype, device=q.device)
    if state_f is not None:
        Sf = state_f[0].to(dtype).clone()
        nf = state_f[1].to(dtype).clone()
    if state_s is not None:
        Ss = state_s[0].to(dtype).clone()
        ns = state_s[1].to(dtype).clone()
    yf = torch.zeros(B, H, T, dv, dtype=dtype, device=q.device)
    ys = torch.zeros(B, H, T, dv, dtype=dtype, device=q.device)
    lf, ls = float(lam_f), float(lam_s)
    for t in range(T):
        vt, kt, qt = vd[:, :, t], kd[:, :, t], qd[:, :, t]
        outer = vt.unsqueeze(-1) * kt.unsqueeze(-2)
        Sf = lf * Sf + wfd[:, :, t].view(B, H, 1, 1) * outer
        nf = lf * nf + wfd[:, :, t] * skd[:, :, t]
        Ss = ls * Ss + wsd[:, :, t].view(B, H, 1, 1) * outer
        ns = ls * ns + wsd[:, :, t] * skd[:, :, t]
        yf[:, :, t] = 0.5 * torch.einsum("bhok,bhk->bho", Sf, qt) / (nf.unsqueeze(-1) + eps)
        ys[:, :, t] = 0.5 * torch.einsum("bhok,bhk->bho", Ss, qt) / (ns.unsqueeze(-1) + eps)
    return yf, ys, Sf, nf, Ss, ns


def dual_trace_chunk_commit_sequential(q, k, v, w_f, w_s, lam_f, lam_s, s_k, state_f=None,
                                       state_s=None, eps=p8.NORM_EPS, chunk=ASYNC_C,
                                       dtype=torch.float64):
    """Slow token-by-token reference of the chunk-commit recurrence.

    Maintains a visible state (frozen inside each sub-chunk, used for every read) and a work
    state evolving with the per-token sync recurrence; at each sub-chunk boundary (t % C ==
    C-1, and at the last token T-1) the work state becomes visible.
    """
    qd, kd, vd, wfd, wsd, skd = [z.to(dtype) for z in (q, k, v, w_f, w_s, s_k)]
    B, H, T, dk = qd.shape
    dv = vd.shape[-1]
    zS = torch.zeros(B, H, dv, dk, dtype=dtype, device=q.device)
    zn = torch.zeros(B, H, dtype=dtype, device=q.device)
    Svf, nvf, Svs, nvs = zS.clone(), zn.clone(), zS.clone(), zn.clone()
    Swf, nwf, Sws, nws = zS.clone(), zn.clone(), zS.clone(), zn.clone()
    if state_f is not None:
        Svf = state_f[0].to(dtype).clone(); nvf = state_f[1].to(dtype).clone()
        Swf = Svf.clone(); nwf = nvf.clone()
    if state_s is not None:
        Svs = state_s[0].to(dtype).clone(); nvs = state_s[1].to(dtype).clone()
        Sws = Svs.clone(); nws = nvs.clone()
    yf = torch.zeros(B, H, T, dv, dtype=dtype, device=q.device)
    ys = torch.zeros(B, H, T, dv, dtype=dtype, device=q.device)
    lf, ls = float(lam_f), float(lam_s)
    C = int(chunk)
    for t in range(T):
        qt = qd[:, :, t]
        yf[:, :, t] = 0.5 * torch.einsum("bhok,bhk->bho", Svf, qt) / (nvf.unsqueeze(-1) + eps)
        ys[:, :, t] = 0.5 * torch.einsum("bhok,bhk->bho", Svs, qt) / (nvs.unsqueeze(-1) + eps)
        vt, kt = vd[:, :, t], kd[:, :, t]
        outer = vt.unsqueeze(-1) * kt.unsqueeze(-2)
        Swf = lf * Swf + wfd[:, :, t].view(B, H, 1, 1) * outer
        nwf = lf * nwf + wfd[:, :, t] * skd[:, :, t]
        Sws = ls * Sws + wsd[:, :, t].view(B, H, 1, 1) * outer
        nws = ls * nws + wsd[:, :, t] * skd[:, :, t]
        if (t % C == C - 1) or (t == T - 1):
            Svf, nvf, Svs, nvs = Swf, nwf, Sws, nws
    return yf, ys, Svf, nvf, Svs, nvs


def linear_memory_sequential(q, k, v, w, lam_h, s_k, state=None, eps=p8.NORM_EPS,
                             w_norm=None, dtype=torch.float64):
    """Slow token-by-token reference of the generic (p2) decaying linear memory."""
    qd, kd, vd, wd, skd = [z.to(dtype) for z in (q, k, v, w, s_k)]
    B, H, T, dk = qd.shape
    dv = vd.shape[-1]
    S = torch.zeros(B, H, dv, dk, dtype=dtype, device=q.device)
    n = torch.zeros(B, H, dtype=dtype, device=q.device)
    if state is not None:
        S = state[0].to(dtype).clone()
        n = state[1].to(dtype).clone()
    wn = wd if w_norm is None else w_norm.to(dtype)
    y = torch.zeros(B, H, T, dv, dtype=dtype, device=q.device)
    lam = lam_h.to(dtype).view(1, H, 1, 1)
    lam1 = lam_h.to(dtype).view(1, H)
    for t in range(T):
        vt, kt, qt = vd[:, :, t], kd[:, :, t], qd[:, :, t]
        S = lam * S + wd[:, :, t].view(B, H, 1, 1) * (vt.unsqueeze(-1) * kt.unsqueeze(-2))
        n = lam1 * n + wn[:, :, t] * skd[:, :, t]
        y[:, :, t] = torch.einsum("bhok,bhk->bho", S, qt) / (n.unsqueeze(-1) + eps)
    return y, S, n


# ==================================================== stats / logging / losses
def _merge_stats(acc, st):
    for k, v in st.items():
        acc.setdefault(k, []).append(float(v))


def _mean_stats(acc):
    return {k: round(float(np.mean(v)), 6) for k, v in acc.items()}


def prepare_step_batch(mm, win_row, eps, step):
    """CPU batch for one optimisation step: NTP windows (8 x 256) + 2 episode streams (2 x 1024)."""
    xs, ys = [], []
    for j in range(p8.NTP_SLOTS):
        off = int(win_row[j][0])
        xs.append(np.asarray(mm[off:off + p8.CTX], dtype=np.int64))
        ys.append(np.asarray(mm[off + 1:off + p8.CTX + 1], dtype=np.int64))
    x = np.stack(xs)
    y = np.stack(ys)
    streams = []
    for slot in range(p8.EP_SLOTS):
        idx = step * p8.EP_SLOTS + slot
        sx, lpos, sgold = p8.make_episode_stream(mm, eps, idx)
        streams.append((sx, lpos, sgold, int(eps["kind"][idx])))
    xb = np.stack([s[0] for s in streams])
    meta = [(s[1], s[2], s[3]) for s in streams]
    return x, y, xb, meta


def train_step_loss_async(model, mm, win_row, eps, step, device, flags=None, collect_stats=True,
                          batch=None, xb_prefetched=None):
    """One optimisation step (identical data/mixture to parent) with stats optional.

    collect_stats=False adds flags {"no_stats": True} so the chunk/sequence loop performs no
    host synchronisation (float()/.item()/numpy conversions only happen when stats are on).
    `batch` optionally supplies a precomputed CPU batch (x, y, xb, meta); `xb_prefetched`
    optionally supplies the pinned-prefetched episode tensor (2, 1024) already on device.
    """
    fl = dict(flags or {})
    if not collect_stats:
        fl["no_stats"] = True
    if batch is None:
        x_np, y_np, xb_np, meta = prepare_step_batch(mm, win_row, eps, step)
    else:
        x_np, y_np, xb_np, meta = batch
    # 1) 8 NTP windows
    x = torch.from_numpy(x_np).to(device)
    y = torch.from_numpy(y_np).to(device)
    logits, _h, _st, lstats = model.forward_chunk(x, state=None, flags=fl)
    ce_ntp = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1))
    info = {"ce_ntp": float(ce_ntp.detach())}
    st_acc = {}
    for lk, st in lstats.items():
        _merge_stats(st_acc, {f"L{lk}.{k}": v for k, v in st.items()})
    # 2) 2 episodes x 4 chunks (state carried with grad through the full 1024-token stream)
    if xb_prefetched is not None:
        xb = xb_prefetched
    else:
        xb = torch.from_numpy(xb_np).to(device)
    state = None
    ep_logits_last = None
    for c in range(p8.EP_CHUNKS):
        xc = xb[:, c * p8.CTX:(c + 1) * p8.CTX]
        logits_c, _h, state, lstats_c = model.forward_chunk(xc, state=state, flags=fl)
        if c == p8.EP_CHUNKS - 1:
            ep_logits_last = logits_c.float()
        for lk, st in lstats_c.items():
            _merge_stats(st_acc, {f"L{lk}.{k}": v for k, v in st.items()})
    tot = 0.0
    n_sc = 0
    per_kind = {0: [0.0, 0], 1: [0.0, 0]}
    ep_types = []
    for b, (lpos, sgold, kind_b) in enumerate(meta):
        for i, p in enumerate(lpos):
            local = p - (p8.EP_CHUNKS - 1) * p8.CTX
            if not (0 <= local < p8.CTX):
                raise RuntimeError(f"episode loss position {p} outside final chunk")
            lp = ep_logits_last[b, local]
            ce = F.cross_entropy(lp.unsqueeze(0), torch.tensor([sgold[i]], device=device))
            tot = tot + ce
            per_kind[int(kind_b)][0] += float(ce.detach())
            per_kind[int(kind_b)][1] += 1
            n_sc += 1
        ep_types.append(kind_b)
    ce_ep = tot / max(n_sc, 1)
    info["ce_ep"] = float(ce_ep.detach())
    info["ep_n_scored"] = int(n_sc)
    info["ep_types"] = ep_types
    info["ce_long"] = (per_kind[0][0] / per_kind[0][1]) if per_kind[0][1] else None
    info["ce_short"] = (per_kind[1][0] / per_kind[1][1]) if per_kind[1][1] else None
    loss = ce_ntp + p8.EP_BETA * ce_ep
    info["loss"] = float(loss.detach())
    info["stats"] = _mean_stats(st_acc)
    return loss, info


# ====================================== pinned-stream input prefetch (optional)
class PinnedBatchPrefetcher:
    """Double-buffered pinned-host -> CUDA-stream prefetch for the episode batch.

    Non-blocking H2D copies only ever read from pinned host memory (`pin_memory=True`).
    `stage` copies a CPU batch into a pinned slot and enqueues the async copy on a side
    stream; `get` makes the current stream wait on that slot's event and returns the device
    tensor (bit-identical to a synchronous `.to(device)` copy); `release` records the compute
    stream's completion so the slot can be reused safely.
    """

    def __init__(self, device, shape=(p8.EP_SLOTS, p8.EP_LEN), dtype=torch.int64, n_slots=2):
        if device.type != "cuda":
            raise ValueError("PinnedBatchPrefetcher requires a CUDA device")
        self.device = device
        self.dtype = dtype
        self.n = int(n_slots)
        self.stream = torch.cuda.Stream(device=device)
        self.host = [torch.empty(shape, dtype=dtype, pin_memory=True) for _ in range(self.n)]
        self.dev = [torch.empty(shape, dtype=dtype, device=device) for _ in range(self.n)]
        self.ready = [torch.cuda.Event() for _ in range(self.n)]
        self.done = [torch.cuda.Event() for _ in range(self.n)]
        self.armed = [False] * self.n
        self.used = [False] * self.n
        self.next_slot = 0

    def stage(self, cpu_arr) -> int:
        i = self.next_slot
        self.next_slot = (self.next_slot + 1) % self.n
        if self.used[i]:
            self.stream.wait_event(self.done[i])
        src = cpu_arr if torch.is_tensor(cpu_arr) else torch.from_numpy(np.ascontiguousarray(cpu_arr))
        self.host[i].copy_(src.to(self.dtype), non_blocking=True)   # host->pinned (pinned dst)
        with torch.cuda.stream(self.stream):
            self.dev[i].copy_(self.host[i], non_blocking=True)      # pinned->device on side stream
            self.ready[i].record(self.stream)
        self.armed[i] = True
        return i

    def get(self, slot: int):
        if not self.armed[slot]:
            raise RuntimeError(f"slot {slot} was not staged")
        cur = torch.cuda.current_stream(self.device)
        cur.wait_event(self.ready[slot])
        cur.wait_stream(self.stream)
        self.armed[slot] = False
        self.used[slot] = True
        return self.dev[slot]

    def release(self, slot: int):
        self.done[slot].record(torch.cuda.current_stream(self.device))


# ===================================================================== benchmark
def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _time_fn(fn, warmup=1, rep=3):
    for _ in range(warmup):
        fn()
    _sync()
    ts = []
    for _ in range(rep):
        t0 = time.perf_counter()
        fn()
        _sync()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def bench_cmd(args):
    """Chunkwise-parallel vs slow sequential timing at the real 8k plastic-layer dims."""
    device = p8.device_of(args.device)
    B = int(args.batch)
    T = int(args.seq)
    d, H, dk, dv = p8.D_MODEL, p8.PLASTIC_H, p8.DK, p8.DV
    torch.manual_seed(0)
    out = {"schema": "plastic_8k_async_bench_v1", "created_utc": now_utc(), "device": str(device),
           "cuda_device": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
           "batch": B, "seq": T, "heads": H, "dk": dk, "dv": dv, "d_model": d,
           "chunk": ASYNC_C, "tokens": B * T}
    # ---------------- p1 bio layer
    layer = p8.FastWeightLayer(d, n_heads=H, dk=dk, dv=dv, mode="bio", kwta=p8.KWTA,
                               o_init_std=0.02 / math.sqrt(2 * p8.N_LAYERS)).to(device)
    layer.train()
    x = torch.randn(B, T, d, device=device)

    def fwd_bwd(fn):
        def run():
            xr = x.clone().requires_grad_(True)
            out_x, st, stats = fn(xr)
            loss = out_x.float().pow(2).mean() + sum(v.float().abs().mean() for v in st.values())
            loss.backward()
            layer.zero_grad(set_to_none=True)
        return run

    fwd_sync = lambda xr: plastic_forward(layer, xr, None, {"no_stats": True}, mode="sync")
    fwd_async = lambda xr: plastic_forward(layer, xr, None, {"no_stats": True}, mode="chunk_commit",
                                           chunk=int(args.chunk))
    # slow sequential reference (differentiable torch token loop) on the same projections
    def fwd_seq(xr):
        q, k, v, eta, etas, tag, s_k = project_bio(layer, xr.float(), None, {"no_stats": True})
        yf, ys, Sf, nf, Ss, ns = dual_trace_read_sequential(
            q, k, v, eta, etas, p8.LAM_F, p8.LAM_S, s_k, dtype=torch.float32)
        y = yf + ys
        out = layer.w_o(y.transpose(1, 2).reshape(B, T, H * dv))
        return xr + out.to(xr.dtype), {"sf": Sf, "nf": nf, "ss": Ss, "ns": ns}, {}

    with torch.no_grad():
        t_parallel_f = _time_fn(lambda: fwd_sync(x), rep=1)
        t_seq_f = _time_fn(lambda: fwd_seq(x), rep=1)
    # forward+backward needs grad; timing helper with no_grad off
    def timed_bwd(fn, rep=None):
        rep = int(args.rep) if rep is None else rep
        for _ in range(1):
            fwd_bwd(fn)()
        _sync()
        ts = []
        for _ in range(rep):
            t0 = time.perf_counter()
            fwd_bwd(fn)()
            _sync()
            ts.append(time.perf_counter() - t0)
        return float(np.median(ts))

    t_parallel_fb = timed_bwd(fwd_sync)
    t_async_fb = timed_bwd(fwd_async)
    t_seq_fb = timed_bwd(fwd_seq, rep=max(1, int(args.rep) // 2))
    rec_p1 = {
        "parallel_sync_fwd_s": round(t_parallel_f, 5), "sequential_sync_fwd_s": round(t_seq_f, 5),
        "parallel_sync_fwd_tok_per_s": round(B * T / max(t_parallel_f, 1e-9), 1),
        "sequential_sync_fwd_tok_per_s": round(B * T / max(t_seq_f, 1e-9), 1),
        "parallel_vs_sequential_fwd_speedup": round(t_seq_f / max(t_parallel_f, 1e-9), 2),
        "parallel_sync_fwd_bwd_s": round(t_parallel_fb, 5), "sequential_sync_fwd_bwd_s": round(t_seq_fb, 5),
        "parallel_vs_sequential_fwd_bwd_speedup": round(t_seq_fb / max(t_parallel_fb, 1e-9), 2),
        "async_chunk_commit_fwd_bwd_s": round(t_async_fb, 5),
        "async_vs_sync_fwd_bwd_ratio": round(t_async_fb / max(t_parallel_fb, 1e-9), 2),
    }
    # ---------------- p2 generic layer
    gl = p8.FastWeightLayer(d, n_heads=H, dk=dk, dv=dv, mode="generic", kwta=p8.KWTA,
                            o_init_std=0.02 / math.sqrt(2 * p8.N_LAYERS)).to(device)
    gl.train()

    def g_seq(xr):
        h = gl.ln(xr.float())
        q = F.normalize(gl.w_q(h).view(B, T, H, dk).transpose(1, 2), dim=-1, eps=1e-6)
        k = F.normalize(gl.w_k(h).view(B, T, H, dk).transpose(1, 2), dim=-1, eps=1e-6)
        v = gl.w_v(h).view(B, T, H, dv).transpose(1, 2)
        lam_h = torch.sigmoid(gl.lam_logit)
        beta = torch.sigmoid(gl.step_logit).view(1, H, 1).expand(B, H, T)
        s_k = torch.ones(B, H, T, device=xr.device, dtype=torch.float32)
        y, S, n = linear_memory_sequential(q, k, v, beta, lam_h, s_k, w_norm=torch.ones_like(beta),
                                           dtype=torch.float32)
        out = gl.w_o(y.transpose(1, 2).reshape(B, T, H * dv))
        return xr + out.to(xr.dtype), {"s": S, "n": n}, {}

    with torch.no_grad():
        t_g_par_f = _time_fn(lambda: plastic_forward(gl, x, None, {"no_stats": True}, mode="sync"), rep=1)
        t_g_seq_f = _time_fn(lambda: g_seq(x), rep=1)
    fwd_g = lambda xr: plastic_forward(gl, xr, None, {"no_stats": True}, mode="sync")

    def timed_bwd_g(fn, rep=None):
        rep = int(args.rep) if rep is None else rep
        def run():
            xr = x.clone().requires_grad_(True)
            out_x, st, stats = fn(xr)
            loss = out_x.float().pow(2).mean() + sum(v.float().abs().mean() for v in st.values())
            loss.backward()
            gl.zero_grad(set_to_none=True)
        run()
        _sync()
        ts = []
        for _ in range(rep):
            t0 = time.perf_counter()
            run()
            _sync()
            ts.append(time.perf_counter() - t0)
        return float(np.median(ts))

    t_g_par_fb = timed_bwd_g(fwd_g)
    t_g_seq_fb = timed_bwd_g(g_seq, rep=max(1, int(args.rep) // 2))
    rec_p2 = {
        "parallel_sync_fwd_s": round(t_g_par_f, 5), "sequential_sync_fwd_s": round(t_g_seq_f, 5),
        "parallel_sync_fwd_tok_per_s": round(B * T / max(t_g_par_f, 1e-9), 1),
        "sequential_sync_fwd_tok_per_s": round(B * T / max(t_g_seq_f, 1e-9), 1),
        "parallel_vs_sequential_fwd_speedup": round(t_g_seq_f / max(t_g_par_f, 1e-9), 2),
        "parallel_sync_fwd_bwd_s": round(t_g_par_fb, 5), "sequential_sync_fwd_bwd_s": round(t_g_seq_fb, 5),
        "parallel_vs_sequential_fwd_bwd_speedup": round(t_g_seq_fb / max(t_g_par_fb, 1e-9), 2),
    }
    out["p1_bio"] = rec_p1
    out["p2_generic"] = rec_p2
    ASYNC_ART.mkdir(parents=True, exist_ok=True)
    (ASYNC_ART / ("bench.json" if device.type == "cuda" or not args.out else args.out)).write_text(
        json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"[p8a-bench] {device} p1 fwd speedup={rec_p1['parallel_vs_sequential_fwd_speedup']}x "
          f"fwd+bwd speedup={rec_p1['parallel_vs_sequential_fwd_bwd_speedup']}x | "
          f"async/sync fwd+bwd={rec_p1['async_vs_sync_fwd_bwd_ratio']}x | "
          f"p2 fwd speedup={rec_p2['parallel_vs_sequential_fwd_speedup']}x", flush=True)
    return out


# ======================================================================== train
def save_ckpt(path, model, opt, state):
    ck = {"config": model.cfg, "model": model.state_dict(),
          "opt": opt.state_dict() if opt is not None else None, "state": state,
          "saved": now_utc()}
    tmp = Path(str(path) + ".tmp")
    torch.save(ck, tmp)
    tmp.replace(path)


def train_cmd(args):
    arm = args.arm
    if arm not in ASYNC_MODES:
        raise ValueError(arm)
    ART = ASYNC_ART
    ART.mkdir(parents=True, exist_ok=True)
    out_dir = Path(args.out_dir) if args.out_dir else (ART / arm)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = p8.device_of(args.device)
    p8.seed_all(p8.SEED)
    win = p8.load_windows()
    eps = p8.load_episodes()
    mm = np.memmap(p8.TRAIN_BIN, dtype=np.uint16, mode="r")
    model, cfg = build_model(arm, tiny=bool(args.tiny), seed=p8.SEED, device=device)
    if model.head.weight.data_ptr() != model.tok_emb.weight.data_ptr():
        raise RuntimeError("tied embedding/head weights expected")
    opt = torch.optim.AdamW(model.parameters(), lr=p8.LR, betas=(p8.BETA1, p8.BETA2), weight_decay=p8.WD)
    target_steps = int(args.max_steps) if args.max_steps else int(p8.STEPS)
    state = {"arm": arm, "step": 0, "target_steps": target_steps, "completed": False, "history": [],
             "train_seconds": 0.0, "tokens_seen": 0, "seed": p8.SEED, "tokens_per_step": p8.TOKENS_PER_STEP,
             "n_params": model.num_params(), "n_added_params": model.n_added_params(),
             "plastic_async": cfg["plastic_async"], "plastic_async_chunk": cfg["plastic_async_chunk"],
             "from_scratch": True, "init": "random (seed_all(SEED) before AsyncPlasticLM construction)"}
    ckpt_path = out_dir / "ckpt.pt"
    log_path = out_dir / "train_log.jsonl"
    if args.resume and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        if ck.get("opt") is not None:
            opt.load_state_dict(ck["opt"])
        state = ck["state"]
        print(f"[p8a-train] resumed {arm} step={state['step']}/{state['target_steps']}", flush=True)
    if model.head.weight.data_ptr() != model.tok_emb.weight.data_ptr():
        raise RuntimeError("tied weights broken after load_state_dict")
    (out_dir / "run_meta.json").write_text(json.dumps({
        "arm": arm, "config": cfg, "params": model.num_params(), "added_params": model.n_added_params(),
        "seed": p8.SEED, "steps": target_steps, "tokens_per_step": p8.TOKENS_PER_STEP,
        "tokens_total": target_steps * p8.TOKENS_PER_STEP, "lr": p8.LR, "warmup": p8.WARMUP, "wd": p8.WD,
        "episode_beta": p8.EP_BETA, "from_scratch": True, "device": str(device),
        "plastic_async": cfg["plastic_async"], "plastic_async_chunk": cfg["plastic_async_chunk"],
        "prefetch": bool(getattr(args, "prefetch", False)), "started": now_utc()}, indent=1), encoding="utf-8")
    print(f"[p8a-train] arm={arm} mode={cfg['plastic_async']} chunk={cfg['plastic_async_chunk']} "
          f"params={model.num_params()} added={model.n_added_params()} steps={state['target_steps']} "
          f"tokens/step={p8.TOKENS_PER_STEP} device={device} max_seconds={args.max_seconds} "
          f"prefetch={bool(getattr(args, 'prefetch', False))}", flush=True)
    val_mm = np.memmap(p8.VAL_BIN, dtype=np.uint16, mode="r")
    val_starts = p8.val_starts_grid(len(val_mm))
    steps_data = win["steps_data"]
    use_prefetch = bool(getattr(args, "prefetch", False)) and device.type == "cuda" and not args.tiny
    prefetcher = PinnedBatchPrefetcher(device) if use_prefetch else None
    log_every = int(args.log_every)
    val_every = int(args.val_every)
    t0 = time.time()
    run_t0 = t0
    cur_slot = None
    next_slot = None
    if prefetcher is not None:
        _, _, xb0, _ = prepare_step_batch(mm, steps_data[int(state["step"]) % len(steps_data)], eps,
                                         int(state["step"]))
        cur_slot = prefetcher.stage(xb0)
    while state["step"] < state["target_steps"]:
        if args.max_seconds and (time.time() - run_t0) >= float(args.max_seconds):
            break
        s = int(state["step"])
        lr = p8.lr_at_step(s) if not args.tiny else p8.LR
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        do_log = (s == 0) or ((s + 1) % log_every == 0) or (s + 1 == state["target_steps"])
        xb_dev = None
        if prefetcher is not None:
            xb_dev = prefetcher.get(cur_slot)
            # stage the next step's episode batch on the side stream while this step computes
            if s + 1 < state["target_steps"]:
                _, _, xb_next, _ = prepare_step_batch(mm, steps_data[(s + 1) % len(steps_data)], eps, s + 1)
                next_slot = prefetcher.stage(xb_next)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            loss, info = train_step_loss_async(model, mm, steps_data[s % len(steps_data)], eps, s, device,
                                               collect_stats=do_log, xb_prefetched=xb_dev)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), p8.GRAD_CLIP)
        opt.step()
        if prefetcher is not None:
            prefetcher.release(cur_slot)
            cur_slot, next_slot = next_slot, None
        state["step"] = s + 1
        state["tokens_seen"] = int(state["step"]) * p8.TOKENS_PER_STEP
        if not math.isfinite(float(info["loss"])):
            (out_dir / "train.json").write_text(json.dumps({**state, "diverged_at": state["step"]}), encoding="utf-8")
            raise RuntimeError(f"non-finite loss at step {state['step']}")
        if do_log:
            rec = {"step": state["step"], "lr": round(lr, 7), "elapsed_s": round(time.time() - t0, 1),
                   "tok_per_s": round(state["tokens_seen"] / max(time.time() - run_t0, 1e-6), 1), **info}
            state["history"].append(rec)
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            st = info.get("stats", {})
            gm = st.get("L1.gate_mean", float("nan"))
            print(f"[p8a-train] {arm} step={state['step']}/{state['target_steps']} loss={info['loss']:.4f} "
                  f"ntp={info['ce_ntp']:.4f} ep={info['ce_ep']:.4f} gate_mean={gm:.4f} ({rec['elapsed_s']}s)",
                  flush=True)
        if val_every > 0 and state["step"] % val_every == 0 and state["step"] < state["target_steps"]:
            ev = p8.eval_val_nll(model, val_mm, val_starts, device)
            rec = {"type": "val", "step": state["step"], **ev, "elapsed_s": round(time.time() - t0, 1)}
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[p8a-val] {arm} step={state['step']} val_nll={ev['val_nll']:.4f} top1={ev['val_top1']:.4f}",
                  flush=True)
        if state["step"] % p8.CKPT_EVERY == 0 and state["step"] < state["target_steps"]:
            state["train_seconds"] = float(state.get("train_seconds", 0.0)) + (time.time() - t0)
            save_ckpt(ckpt_path, model, opt, state)
            t0 = time.time()
            print(f"[p8a-train] saved resume checkpoint at step {state['step']}", flush=True)
    if state["step"] >= state["target_steps"]:
        state["completed"] = True
    state["train_seconds"] = float(state.get("train_seconds", 0.0)) + (time.time() - t0)
    save_ckpt(ckpt_path, model, opt, state if not state["completed"] else {**state, "opt_saved": False})
    out = {
        "created_utc": now_utc(), "arm": arm, "config": cfg, "completed": bool(state["completed"]),
        "step": int(state["step"]), "target_steps": int(state["target_steps"]),
        "tokens_seen": int(state["tokens_seen"]), "tokens_target": int(state["target_steps"]) * p8.TOKENS_PER_STEP,
        "train_seconds": round(float(state["train_seconds"]), 2),
        "tok_per_s": round(float(state["tokens_seen"]) / max(float(state["train_seconds"]), 1e-9), 1),
        "n_params": model.num_params(), "n_added_params": model.n_added_params(),
        "seed": p8.SEED, "lr": p8.LR, "warmup": p8.WARMUP, "episode_beta": p8.EP_BETA, "from_scratch": True,
        "plastic_async": cfg["plastic_async"], "plastic_async_chunk": cfg["plastic_async_chunk"],
        "history": state["history"], "ckpt_sha256": p8.sha_or_none(ckpt_path),
        "train_bin_sha256": p8.sha_or_none(p8.TRAIN_BIN), "windows_sha256": p8.sha_or_none(p8.WINDOWS_PATH),
        "episodes_sha256": p8.sha_or_none(p8.EPISODES_PATH),
    }
    (out_dir / "train.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[p8a-train] {arm} step={state['step']}/{state['target_steps']} completed={out['completed']} "
          f"tok/s={out['tok_per_s']} wrote {out_dir / 'train.json'}", flush=True)
    del model, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


# ============================================================ val / eval / sums
def val_cmd(args):
    arm = args.arm
    ASYNC_VAL.mkdir(parents=True, exist_ok=True)
    out_path = ASYNC_VAL / f"val_{arm}.json"
    if out_path.exists() and not args.force:
        print(f"[p8a-val] exists, skipping {out_path}", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))
    ckpt_path = Path(args.ckpt) if getattr(args, "ckpt", None) else (ASYNC_ART / arm / "ckpt.pt")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"missing checkpoint {ckpt_path}")
    device = p8.device_of(args.device)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not ck["state"].get("completed", False):
        raise RuntimeError(f"{arm} training not completed at step {ck['state'].get('step')}")
    model = AsyncPlasticLM(ck["config"])
    model.load_state_dict(ck["model"])
    model = model.to(device).eval()
    val_mm = np.memmap(p8.VAL_BIN, dtype=np.uint16, mode="r")
    starts = p8.val_starts_grid(len(val_mm))
    t0 = time.time()
    ev = p8.eval_val_nll(model, val_mm, starts, device)
    bpt = float(json.loads(p8.CORPUS_META.read_text(encoding="utf-8")).get("bytes_per_token", 3.705))
    out = {"schema": "plastic_8k_async_val_v1", "created_utc": now_utc(), "arm": arm,
           "ckpt_arm": ck["config"].get("arm"), "plastic_async": getattr(model, "plastic_async", "sync"),
           "plastic_async_chunk": getattr(model, "plastic_async_chunk", None),
           "step": int(ck["state"].get("step", -1)), "checkpoint_sha256": p8.sha_or_none(ckpt_path),
           "val_nll": round(ev["val_nll"], 6), "val_top1": round(ev["val_top1"], 5),
           "val_bpb": round(ev["val_nll"] / math.log(2) / bpt, 5), "n_tokens": ev["n_tokens"],
           "val_bin_sha256": p8.sha_or_none(p8.VAL_BIN), "elapsed_s": round(time.time() - t0, 1)}
    out_path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[p8a-val] {arm} val_nll={out['val_nll']:.5f} bpb={out['val_bpb']:.4f} ({out['elapsed_s']}s)", flush=True)
    return out


def eval_tag(arm, plug=None):
    return f"eval_{arm}" + (f"_plug_{plug}" if plug else "")


def eval_cmd(args):
    arm = args.arm
    if arm not in ASYNC_MODES:
        raise ValueError(arm)
    plug = args.plug
    if plug is not None and plug not in ("gateoff", "gate1", "stateoff", "randomwrite"):
        raise ValueError(f"unknown plug {plug}")
    ASYNC_EVALS.mkdir(parents=True, exist_ok=True)
    out_path = ASYNC_EVALS / f"{eval_tag(arm, plug)}.json"
    if out_path.exists() and not args.force:
        print(f"[p8a-eval] exists, skipping {out_path}", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))
    ckpt_path = Path(args.ckpt) if args.ckpt else (ASYNC_ART / arm / "ckpt.pt")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"missing checkpoint {ckpt_path}")
    device = p8.device_of(args.device)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not ck["state"].get("completed", False):
        raise RuntimeError(f"{arm} training not completed at step {ck['state'].get('step')}")
    cfg = ck["config"]
    model = AsyncPlasticLM(cfg)
    model.load_state_dict(ck["model"])
    if model.head.weight.data_ptr() != model.tok_emb.weight.data_ptr():
        raise RuntimeError("tied weights broken after load_state_dict")
    model = model.to(device).eval()
    tasks, meta, by_fam, tsha = p8.load_dev_tasks()
    scorer = p8.StreamScorer(model, device, plug=plug, use_amp=not bool(args.no_amp))
    t0 = time.time()
    fams = {}
    for fam in p8.FAMILIES:
        fams[fam] = p8.eval_family(scorer, by_fam[fam], fam)
        print(f"[p8a-eval] {arm}{'@' + plug if plug else ''} {fam}: {fams[fam]['summary']} "
              f"({fams[fam]['elapsed_s']}s)", flush=True)
    out = {
        "schema": "plastic_8k_async_eval_v1", "created_utc": now_utc(), "arm": arm, "plug": plug,
        "config": cfg, "params": model.num_params(), "added_params": model.n_added_params(),
        "plastic_async": getattr(model, "plastic_async", "sync"),
        "plastic_async_chunk": getattr(model, "plastic_async_chunk", None),
        "checkpoint": str(ckpt_path.relative_to(ROOT)).replace("\\", "/") if ckpt_path.is_relative_to(ROOT) else str(ckpt_path),
        "checkpoint_sha256": p8.sha_or_none(ckpt_path),
        "train_step": int(ck["state"].get("step", -1)),
        "tasks_sha256": tsha, "dev_meta_schema": meta["schema"],
        "families": fams, "elapsed_s": round(time.time() - t0, 1),
        "device": str(device), "amp": not bool(args.no_amp) and device.type == "cuda",
        "plug_description": {"gateoff": "coincidence gate eta := 0 (no writes, state stays zero)",
                             "gate1": "coincidence gate eta := 1 (writes always on)",
                             "stateoff": "streaming state reset to zero at every 256-token chunk boundary",
                             "randomwrite": "learned gates, v vectors permuted within each chunk (rw seed 777+chunk)",
                             }.get(plug, "learned"),
    }
    out_path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[p8a-eval] wrote {out_path} ({out['elapsed_s']}s)", flush=True)
    return out


def _fams_rows(ev, fam):
    return ev["families"][fam]["rows"]


def _load_parent_p0():
    p = p8.EVALS / "eval_p0.json"
    if not p.exists():
        raise FileNotFoundError(f"missing parent p0 eval {p} (train/eval p0 via plastic_8k.py first)")
    return json.loads(p.read_text(encoding="utf-8"))


def summarize_cmd(args=None):
    """Paired statistics for p1_async vs p1_sync (primary) and vs p0 (supporting)."""
    evs = {}
    for arm in ASYNC_ARMS:
        p = ASYNC_EVALS / f"{eval_tag(arm)}.json"
        if not p.exists():
            raise FileNotFoundError(f"missing eval {p}")
        evs[arm] = json.loads(p.read_text(encoding="utf-8"))
    evs["p0"] = _load_parent_p0()
    plug_evs = {}
    for arm, plugs in ASYNC_PLUGS.items():
        for plug in plugs:
            p = ASYNC_EVALS / f"{eval_tag(arm, plug)}.json"
            if p.exists():
                plug_evs[(arm, plug)] = json.loads(p.read_text(encoding="utf-8"))
    meta = json.loads(p8.DEV_META.read_text(encoding="utf-8"))
    comps = ASYNC_PRIMARY_COMPARISONS
    res = {"schema": "plastic_8k_async_results_v1", "created_utc": now_utc(), "card": "t_cd6b1204",
           "parent_card": "t_b68d52d0", "seed": p8.SEED, "single_seed_pilot": True,
           "dev_tasks_sha256": meta["tasks_sha256"], "dev_meta_schema": meta["schema"],
           "protocol": "plastic_8k_async_protocol.md", "async_chunk": ASYNC_C,
           "margins": {"top1_pp": ASYNC_MARGIN_TOP1_PP, "nll_per_token": ASYNC_MARGIN_NLL},
           "arms": {}}
    for arm in ("p1_sync", "p1_async", "p0"):
        ev = evs[arm]
        vp = ASYNC_VAL / f"val_{arm}.json"
        if arm == "p0":
            vp = p8.VAL_DIR / "val_p0.json"
        res["arms"][arm] = {
            "config_plastic_async": ev.get("plastic_async") if arm != "p0" else None,
            "params": ev["params"], "added_params": ev["added_params"],
            "checkpoint_sha256": ev.get("checkpoint_sha256"),
            "train_step": ev.get("train_step"),
            "val": (json.loads(vp.read_text(encoding="utf-8")) if vp.exists() else None),
            "summaries": {fam: ev["families"][fam]["summary"] for fam in p8.FAMILIES},
        }
    prim = {}
    for a, b in comps:
        pt = sc.paired_primary_test(_fams_rows(evs[a], p8.PRIMARY_FAMILY), _fams_rows(evs[b], p8.PRIMARY_FAMILY),
                                    field="correct", cluster_key="book", n_boot=4000, seed=1234)
        ct = p8.cont_pair_test(_fams_rows(evs[a], p8.PRIMARY_FAMILY), _fams_rows(evs[b], p8.PRIMARY_FAMILY),
                               field="nll_per_token")
        prim[f"{a}_vs_{b}"] = {"top1": pt, "nll": ct}
    raw_ps = [prim[f"{a}_vs_{b}"]["top1"]["mcnemar_exact_p"] for a, b in comps]
    adj = sc.holm(raw_ps)
    for (a, b), p_adj in zip(comps, adj):
        rec = prim[f"{a}_vs_{b}"]
        pt = rec["top1"]
        ci_cl = pt["cluster_bootstrap_pooled_ci_pp"]
        ci_task = pt["task_bootstrap_ci_pp"]
        improving = pt["diff_pp"] > 0
        ci_cl_excl = (ci_cl[0] > 0) if improving else (ci_cl[1] < 0)
        ci_task_excl = (ci_task[0] > 0) if improving else (ci_task[1] < 0)
        rec["holm_adjusted_p"] = round(float(p_adj), 6)
        rec["ci_cluster_excludes_zero"] = bool(ci_cl_excl)
        rec["ci_task_excludes_zero"] = bool(ci_task_excl)
        rec["cleared_gain"] = bool(improving and ci_cl_excl and ci_task_excl and p_adj < 0.05)
        rec["direction"] = "gain" if improving else ("loss" if pt["diff_pp"] < 0 else "tie")
    res["primary_recall_far"] = {"comparisons": prim, "holm_m": len(comps),
                                 "endpoint": "recall_far span-exact top-1 (paired, book-cluster bootstrap + exact McNemar)"}
    # other families: async vs sync (harm checks) and async vs p0 (reported)
    other = {}
    for fam in ("cloze_open", "cloze_mc", "recall_near", "lm_block"):
        fr = {}
        for b in ("p1_sync", "p0"):
            a = "p1_async"
            if fam == "lm_block":
                fa, fb = _fams_rows(evs[a], fam), _fams_rows(evs[b], fam)
                ct = p8.cont_pair_test(fa, fb, field="bpb")
                ma = {r["id"]: r for r in fa}
                mb = {r["id"]: r for r in fb}
                ids = sorted(i for i in ma if i in mb)
                nt = sum(ma[i]["n_tokens"] for i in ids)
                pooled = sum(ma[i]["nll"] - mb[i]["nll"] for i in ids) / max(nt, 1)
                ci = ct["cluster_bootstrap_ci"]
                fr[b] = {"bpb_diff_mean_block": ct["mean_diff"],
                         "bpb_diff_pooled": round(pooled / math.log(2) / meta["bytes_per_token"], 6),
                         "ci_block_bootstrap": ci, "n_blocks": ct["n"], "per_book": ct["per_book"],
                         "harm": bool(ci[0] > 0), "gain": bool(ci[1] < 0)}
            else:
                pt = sc.paired_primary_test(_fams_rows(evs[a], fam), _fams_rows(evs[b], fam),
                                            field="correct", cluster_key="book", n_boot=4000, seed=1234)
                ct = p8.cont_pair_test(_fams_rows(evs[a], fam), _fams_rows(evs[b], fam), field="nll_per_token")
                ci = pt["cluster_bootstrap_pooled_ci_pp"]
                fr[b] = {"top1": pt, "nll": ct, "harm_top1_ci": bool(ci[1] < 0), "gain_top1_ci": bool(ci[0] > 0)}
        other[fam] = fr
    # Holm m=3 for async-vs-sync harm across cloze_open / cloze_mc / recall_near
    harm_fams = ("cloze_open", "cloze_mc", "recall_near")
    for b in ("p1_sync", "p0"):
        ps = [other[fam][b]["top1"]["mcnemar_exact_p"] for fam in harm_fams]
        adjs = sc.holm(ps)
        for fam, pa in zip(harm_fams, adjs):
            other[fam][b]["holm_mcnemar_p"] = round(float(pa), 6)
            ci = other[fam][b]["top1"]["cluster_bootstrap_pooled_ci_pp"]
            other[fam][b]["harm"] = bool(ci[1] < 0 and pa < 0.05)
            other[fam][b]["gain"] = bool(ci[0] > 0 and pa < 0.05)
    res["other_families_p1_async"] = other

    # MDE at observed p0 / sync rates
    mde_obs = {}
    for fam in ("cloze_open", "cloze_mc", "recall_far", "recall_near"):
        for ref in ("p0", "p1_sync"):
            sm = evs[ref]["families"][fam]["summary"]
            p = sm.get("acc", 0.0)
            mde_obs[f"{fam}@{ref}"] = {"acc": p, "n": sm["n"], "mde_pp": sc.mde_pp(p, sm["n"])}
    res["mde_observed"] = mde_obs

    # plug-in controls on p1_async (diagnostics)
    plugs_out = {}
    for (arm, plug), pev in plug_evs.items():
        key = f"{arm}@{plug}"
        rec = {"summaries": {fam: pev["families"][fam]["summary"] for fam in p8.FAMILIES}}
        for fam in ("recall_far", "cloze_open", "cloze_mc", "recall_near"):
            pt = sc.paired_primary_test(_fams_rows(evs[arm], fam), _fams_rows(pev, fam),
                                        field="correct", cluster_key="book", n_boot=4000, seed=1234)
            ct = p8.cont_pair_test(_fams_rows(evs[arm], fam), _fams_rows(pev, fam), field="nll_per_token")
            rec[f"{fam}_learned_vs_plug"] = {"top1": pt, "nll": ct}
        rec["lm_block_learned_vs_plug"] = p8.cont_pair_test(
            _fams_rows(evs[arm], "lm_block"), _fams_rows(pev, "lm_block"), field="bpb")
        plugs_out[key] = rec
    res["plugs"] = plugs_out

    # bars / verdict
    asyn = prim["p1_async_vs_p1_sync"]
    pt, nt = asyn["top1"], asyn["nll"]
    ci_cl = pt["cluster_bootstrap_pooled_ci_pp"]
    ci_task = pt["task_bootstrap_ci_pp"]
    superior = bool(asyn["cleared_gain"])
    non_inf_top1 = bool(ci_cl[0] > -ASYNC_MARGIN_TOP1_PP)
    non_inf_nll = bool(nt["cluster_bootstrap_ci"][1] < ASYNC_MARGIN_NLL)
    non_inf = bool(non_inf_top1 and non_inf_nll)
    harm = [fam for fam in harm_fams if other[fam]["p1_sync"]["harm"]]
    lm = other["lm_block"]["p1_sync"]
    harm_lm = bool(lm["harm"]) or (lm["ci_block_bootstrap"][0] > 0.0)
    no_harm = bool(not harm and not harm_lm)
    justified = bool((superior or non_inf) and no_harm)
    if justified and superior:
        verdict = "ASYNC_JUSTIFIED_SUPERIOR"
    elif justified:
        verdict = "ASYNC_JUSTIFIED_NONINFERIOR"
    else:
        verdict = "ASYNC_NULL_OR_WORSE"
    ap0 = prim["p1_async_vs_p0"]
    bars = {
        "primary_family": p8.PRIMARY_FAMILY,
        "async_vs_sync_top1_diff_pp": pt["diff_pp"],
        "async_vs_sync_cleared_superiority": superior,
        "async_vs_sync_non_inferior_top1": non_inf_top1,
        "async_vs_sync_non_inferior_nll": non_inf_nll,
        "async_vs_sync_non_inferior": non_inf,
        "async_vs_p0_top1_cleared_supporting": bool(ap0["cleared_gain"]),
        "async_no_harm_vs_sync": no_harm,
        "async_harm_families_vs_sync": harm + (["lm_block"] if harm_lm else []),
        "async_justified": justified,
        "verdict": verdict,
        "verdict_note": ("single-seed pilot (seed 20261224): async must beat or be non-inferior to the exact "
                         "sync control on recall_far without harming cloze/lm_block; otherwise honest negative. "
                         "A positive requires seed 20261225 replication before any claim."),
    }
    res["bars"] = bars

    ASYNC_OUT_JSON.write_text(json.dumps(res, indent=1), encoding="utf-8")
    ASYNC_OUT_MD.write_text(render_results_md(res, evs, meta), encoding="utf-8")
    print(f"[p8a-sum] verdict={verdict} async-vs-sync={pt['diff_pp']}pp CI={ci_cl} holm_p={asyn['holm_adjusted_p']} "
          f"wrote {ASYNC_OUT_JSON.name}", flush=True)
    return res


def render_results_md(res, evs, meta):
    L = []
    L.append("# Plastic 8k async/delayed-plasticity extension results (card t_cd6b1204)\n")
    L.append(f"_created {res['created_utc']} · single seed {res['seed']} · 8k development ruler "
             f"({meta['n_tasks']} tasks, sha `{meta['tasks_sha256'][:16]}`) — NOT the frozen 16k suite_\n")
    b = res["bars"]
    L.append("## Verdict\n")
    L.append(f"- verdict: **{b['verdict']}** — {b['verdict_note']}")
    L.append(f"- p1_async vs p1_sync on `{p8.PRIMARY_FAMILY}` top-1: {b['async_vs_sync_top1_diff_pp']:+.2f} pp "
             f"(superior={b['async_vs_sync_cleared_superiority']}, non-inferior={b['async_vs_sync_non_inferior']} "
             f"[top1 CI>−{ASYNC_MARGIN_TOP1_PP}pp: {b['async_vs_sync_non_inferior_top1']}, "
             f"NLL CI<+{ASYNC_MARGIN_NLL}: {b['async_vs_sync_non_inferior_nll']}])")
    L.append(f"- no-harm vs sync: {b['async_no_harm_vs_sync']} (harm families: {b['async_harm_families_vs_sync']}); "
             f"async vs p0 supporting gain: {b['async_vs_p0_top1_cleared_supporting']}\n")
    L.append("## Arm summaries\n")
    L.append("| arm | mode | params | cloze_open | cloze_mc | recall_far | recall_near | lm_block BPB | val NLL |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for arm in ("p1_sync", "p1_async", "p0"):
        s = res["arms"][arm]["summaries"]
        v = res["arms"][arm]["val"]
        L.append(f"| {arm} | {res['arms'][arm]['config_plastic_async'] or 'plain'} | {res['arms'][arm]['params']:,} | "
                 f"{s['cloze_open']['correct']}/{s['cloze_open']['n']} (nll {s['cloze_open']['mean_nll_per_token']}) | "
                 f"{s['cloze_mc']['correct']}/{s['cloze_mc']['n']} | "
                 f"{s['recall_far']['correct']}/{s['recall_far']['n']} (nll {s['recall_far']['mean_nll_per_token']}) | "
                 f"{s['recall_near']['correct']}/{s['recall_near']['n']} | {s['lm_block']['bpb']:.4f} | "
                 f"{('%.4f' % v['val_nll']) if v else 'n/a'} |")
    L.append("\n## Primary endpoint comparison on `recall_far` (top-1, Holm m=2)\n")
    L.append("| comparison | a | b | diff pp | cluster CI pp | task CI pp | McNemar p | Holm p | cleared gain | NLL diff | NLL cluster CI |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for a, bb in ASYNC_PRIMARY_COMPARISONS:
        r = res["primary_recall_far"]["comparisons"][f"{a}_vs_{bb}"]
        pt, nt = r["top1"], r["nll"]
        L.append(f"| {a} vs {bb} | {pt['a_acc']*100:.1f}% | {pt['b_acc']*100:.1f}% | {pt['diff_pp']:+.2f} | "
                 f"{pt['cluster_bootstrap_pooled_ci_pp']} | {pt['task_bootstrap_ci_pp']} | "
                 f"{pt['mcnemar_exact_p']:.4g} | {r['holm_adjusted_p']:.4g} | {r['cleared_gain']} | "
                 f"{nt['mean_diff']:+.4f} | {nt['cluster_bootstrap_ci']} |")
    L.append("\n## Other families: p1_async vs p1_sync and vs p0\n")
    L.append("| family | vs | a | b | diff pp | cluster CI pp | Holm p | harm |")
    L.append("|---|---|---|---|---|---|---|---|")
    for fam in ("cloze_open", "cloze_mc", "recall_near"):
        for bb in ("p1_sync", "p0"):
            r = res["other_families_p1_async"][fam][bb]
            pt = r["top1"]
            L.append(f"| {fam} | {bb} | {pt['a_acc']*100:.1f}% | {pt['b_acc']*100:.1f}% | {pt['diff_pp']:+.2f} | "
                     f"{pt['cluster_bootstrap_pooled_ci_pp']} | {r.get('holm_mcnemar_p')} | {r['harm']} |")
    for bb in ("p1_sync", "p0"):
        r = res["other_families_p1_async"]["lm_block"][bb]
        L.append(f"| lm_block BPB | {bb} | — | — | {r['bpb_diff_mean_block']:+.4f} | {r['ci_block_bootstrap']} | — | {r['harm']} |")
    if res.get("plugs"):
        L.append("\n## Plug-in controls on p1_async (learned minus plug; positive diff pp = learned better)\n")
        L.append("| arm@plug | recall_far diff pp | cluster CI | lm_block BPB diff (learned-plug) | CI |")
        L.append("|---|---|---|---|---|")
        for key, pr in res["plugs"].items():
            pt = pr[f"{p8.PRIMARY_FAMILY}_learned_vs_plug"]["top1"]
            lb = pr["lm_block_learned_vs_plug"]
            L.append(f"| {key} | {pt['diff_pp']:+.2f} | {pt['cluster_bootstrap_pooled_ci_pp']} | "
                     f"{lb['mean_diff']:+.4f} | {lb['cluster_bootstrap_ci']} |")
    L.append("\n## MDE at observed rates\n")
    for k, r in res["mde_observed"].items():
        L.append(f"- {k}: {r['acc']:.3f} (n={r['n']}), MDE ~{r['mde_pp']} pp")
    L.append("\nHonest negative accepted; see `plastic_8k_async_protocol.md` for the pre-registered bars.")
    return "\n".join(L) + "\n"


# ================================================================= smoke / sanity
def smoke_cmd(args):
    ASYNC_SMOKE.mkdir(parents=True, exist_ok=True)
    win = p8.load_windows()
    eps = p8.load_episodes()
    mm = np.memmap(p8.TRAIN_BIN, dtype=np.uint16, mode="r")
    device = p8.device_of(args.device)
    out = {}
    arms = [args.arm] if getattr(args, "arm", None) else list(ASYNC_ARMS)
    for arm in arms:
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        p8.seed_all(p8.SEED)
        model, cfg = build_model(arm, tiny=False, seed=p8.SEED, device=device)
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=p8.LR, betas=(p8.BETA1, p8.BETA2), weight_decay=p8.WD)
        peak_mb = 0.0
        step_times = []
        losses = []
        grad_stat = {}
        state_bytes_seen = 0
        info = {}
        for s in range(int(args.steps)):
            ts = time.time()
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss, info = train_step_loss_async(model, mm, win["steps_data"][s], eps, s, device,
                                                   collect_stats=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), p8.GRAD_CLIP)
            opt.step()
            if device.type == "cuda":
                peak_mb = max(peak_mb, torch.cuda.max_memory_allocated() / 1e6)
            step_times.append(time.time() - ts)
            losses.append(info["loss"])
            if s == 0:
                grad_stat = {"grad_norm_total": float(gn)}
                for name, prm in model.named_parameters():
                    if prm.grad is not None and any(k in name for k in
                                                    ("gate_a", "gate_b", "w_q", "w_k", "w_v", "w_o")):
                        grad_stat[name] = float(prm.grad.abs().max())
        # state bytes for one streaming state at B=1 and B=EP_SLOTS
        with torch.inference_mode():
            _, _, st_b1, _ = model.forward_chunk(torch.zeros(1, p8.CTX, dtype=torch.long, device=device),
                                                 flags={"no_stats": True})
            _, _, st_b2, _ = model.forward_chunk(torch.zeros(p8.EP_SLOTS, p8.CTX, dtype=torch.long, device=device),
                                                 flags={"no_stats": True})
        state_bytes_seen = state_bytes(st_b1)
        devs, dts = state_device_dtype(st_b1)
        rec = {"schema": "plastic_8k_async_smoke_v1", "created_utc": now_utc(), "arm": arm, "config": cfg,
               "params": model.num_params(), "added_params": model.n_added_params(),
               "device": str(device), "cuda_device": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
               "steps": int(args.steps), "losses": [round(x, 5) for x in losses],
               "step_seconds": [round(x, 3) for x in step_times],
               "peak_vram_mb": round(peak_mb, 1), "elapsed_s": round(time.time() - t0, 2),
               "state_bytes_B1": state_bytes_seen, "state_bytes_B2": state_bytes(st_b2),
               "state_devices": devs, "state_dtypes": dts,
               "first_step_stats": info.get("stats", {}), "grad_stats_step0": grad_stat,
               "from_scratch": True, "loaded_existing_checkpoint": False,
               "tokens_per_step": p8.TOKENS_PER_STEP}
        (ASYNC_SMOKE / f"smoke_{arm}.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
        out[arm] = rec
        print(f"[p8a-smoke] {arm} mode={cfg['plastic_async']} params={rec['params']} losses={rec['losses']} "
              f"step_s={rec['step_seconds']} peak_vram={rec['peak_vram_mb']}MB state={state_bytes_seen}B "
              f"({rec['elapsed_s']}s)", flush=True)
        del model, opt
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return out


def sanity_cmd(args):
    """Tiny-model sanity: loss decreases for p1_sync and p1_async + gate gradient flow."""
    ASYNC_ART.mkdir(parents=True, exist_ok=True)
    device = p8.device_of(args.device)
    rng = np.random.default_rng(1234)
    base = rng.integers(0, p8.VOCAB, size=1024, dtype=np.int64)
    seq = np.concatenate([base, base]).astype(np.int64)
    out = {}
    for arm in ASYNC_ARMS:
        p8.seed_all(p8.SEED)
        model, cfg = build_model(arm, tiny=True, seed=p8.SEED, device=device)
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.95), weight_decay=0.0)
        losses = []
        gate_grads = {}
        lstats = {}
        for step in range(int(args.steps)):
            a = (step * 37) % (len(seq) - cfg["ctx"] - 1)
            x = torch.from_numpy(seq[a:a + cfg["ctx"]]).unsqueeze(0).to(device)
            y = torch.from_numpy(seq[a + 1:a + cfg["ctx"] + 1]).unsqueeze(0).to(device)
            opt.zero_grad(set_to_none=True)
            logits, _h, st, lstats = model.forward_chunk(x)
            loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1))
            loss.backward()
            if step == 0:
                for name, prm in model.named_parameters():
                    if prm.grad is not None and any(k in name for k in ("gate_a", "gate_b")):
                        gate_grads[name] = float(prm.grad.abs().max())
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.detach()))
        rec = {"schema": "plastic_8k_async_sanity_v1", "created_utc": now_utc(), "arm": arm,
               "plastic_async": cfg["plastic_async"], "plastic_async_chunk": cfg["plastic_async_chunk"],
               "tiny_cfg": cfg, "params": model.num_params(), "added_params": model.n_added_params(),
               "steps": int(args.steps), "loss_start": round(losses[0], 5), "loss_end": round(losses[-1], 5),
               "loss_min": round(min(losses), 5),
               "losses": [round(x, 5) for x in losses[:5]] + ["..."] + [round(x, 5) for x in losses[-3:]],
               "decreased": bool(losses[-1] < losses[0]), "gate_grads_step0": gate_grads,
               "final_stats": lstats, "device": str(device)}
        for name, g in gate_grads.items():
            if g <= 0:
                raise RuntimeError(f"zero gate gradient for {arm} {name}")
        if not rec["decreased"]:
            raise RuntimeError(f"tiny sanity loss did not decrease for {arm}: {losses[0]} -> {losses[-1]}")
        out[arm] = rec
        print(f"[p8a-sanity] {arm} mode={cfg['plastic_async']} loss {rec['loss_start']} -> {rec['loss_end']} "
              f"gate_grads={ {k: round(v, 6) for k, v in gate_grads.items()} }", flush=True)
        del model, opt
    (ASYNC_ART / "sanity.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


# ======================================================================== CLI
def main():
    ap = argparse.ArgumentParser(description="8k plastic pilot: async/delayed plasticity extension")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("smoke")
    p.add_argument("--arm", default=None, choices=ASYNC_ARMS)
    p.add_argument("--steps", type=int, default=2)
    p.add_argument("--device", default=None)
    p = sub.add_parser("sanity")
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--device", default=None)
    p = sub.add_parser("bench")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--seq", type=int, default=256)
    p.add_argument("--chunk", type=int, default=ASYNC_C)
    p.add_argument("--rep", type=int, default=3)
    p.add_argument("--device", default=None)
    p.add_argument("--out", default=None)
    p = sub.add_parser("train")
    p.add_argument("--arm", required=True, choices=ASYNC_ARMS)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--max-seconds", type=float, default=None)
    p.add_argument("--log-every", type=int, default=p8.LOG_EVERY_DEFAULT)
    p.add_argument("--val-every", type=int, default=p8.VAL_EVERY_DEFAULT)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--tiny", action="store_true")
    p.add_argument("--prefetch", action="store_true")
    p = sub.add_parser("val")
    p.add_argument("--arm", required=True, choices=ASYNC_ARMS)
    p.add_argument("--ckpt", default=None)
    p.add_argument("--force", action="store_true")
    p.add_argument("--device", default=None)
    p = sub.add_parser("eval")
    p.add_argument("--arm", required=True, choices=ASYNC_ARMS)
    p.add_argument("--plug", default=None)
    p.add_argument("--ckpt", default=None)
    p.add_argument("--force", action="store_true")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--device", default=None)
    sub.add_parser("summarize")
    args = ap.parse_args()
    if args.cmd == "smoke":
        smoke_cmd(args)
    elif args.cmd == "sanity":
        sanity_cmd(args)
    elif args.cmd == "bench":
        bench_cmd(args)
    elif args.cmd == "train":
        train_cmd(args)
    elif args.cmd == "val":
        val_cmd(args)
    elif args.cmd == "eval":
        eval_cmd(args)
    elif args.cmd == "summarize":
        summarize_cmd(args)


if __name__ == "__main__":
    main()
