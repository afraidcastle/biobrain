"""pattern_separation_completion_e2d.py — E2d attractor-style pattern completion readout (card t_9d002c05).

Isolated add-on over the read-only E2 synthetic testbed (`pattern_separation_completion.py`,
card `t_dfc29030`). E2 evaluated only a one-shot sparse readout (`raw`) and a K=3 cleanup readout
(`completion_iter3`). E2d evaluates a CA3-style recurrent autoassociator over the stored sparse
keys with winner-take-all lateral inhibition (`e2d-attractor-iter`), its matched no-inhibition
ablation (`e2d-attractor-iter-no-inhib`), and a classic +/-1 Hopfield control (`e2d-hopping`)
against the E2 one-shot and K=3 cleanup references on the SAME deterministic pattern set, with
controlled overlap rho, cue masking, additive cue noise and load sweeps.

Pre-registered in `pattern_separation_completion_e2d_protocol.md` and
`configs/pattern_separation_completion_e2d.json` BEFORE any run. No text / dev / frozen-suite /
task files are read. No training; no readout has trainable parameters. CPU only.

Subcommands
  run        run the full pre-registered synthetic grid -> results json/md
  selftest   tiny sanity run printing a few numbers (not used for tuning)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import pattern_separation_completion as psc  # noqa: E402  (read-only parent)
import stats_conventions as sc  # noqa: E402

CARD = "t_9d002c05"
SEED = psc.SEED
D_RAW = psc.D_RAW
A_RAW = psc.A_RAW
RHOS = psc.RHOS
CUE_MASKS = psc.CUE_MASKS
CUE_NOISES = (0.0, 0.25)
CAPACITIES = psc.CAPACITIES
WORLDS = psc.WORLDS
SEP_N = psc.SEP_N
NLL_TAU = psc.NLL_TAU
K3_ITERS = psc.K_ITERS
EPS = psc.EPS
TAG_NOISE = 11
OPE_RHO = 0.4
OPE_MASK = 0.25
OPE_NOISE = 0.0
OPE_N = 32
HIGH_RHO = 0.4
T_ATTR = 8
T_HOP = 8
HOPPING_CENTERED_POSTHOC = True
HOPPING_CENTERED_POSTHOC_NOTE = (
    "POST_HOC_NOT_PREREGISTERED (exploratory generic associative control added after the first "
    "pre-registered run): the pre-registered naive +/-1 Hopfield (e2d-hopping) collapsed to the "
    "all-(-1) state in 2 synchronous steps at every cell because sparse 32-of-1024 patterns have "
    "large positive pairwise overlap (xi_i.xi_j ~ 896) so the field is dominated by the negative "
    "mean. The centered covariance sparse Hopfield below (patterns x - p with p = A_RAW/D_RAW, "
    "binary 0/1 state, s <- 1[h > 0]) is reported separately as a post-hoc diagnostic only; it "
    "does NOT enter the pre-registered verdict, F1/F2 contrasts, or the win rule.")
CONV_TOL = 1e-6
BOOT_SEED = 1234
N_BOOT = psc.N_BOOT
NLL_BOOT_SEED = 2026
CAPACITY_THRESHOLD = 0.5

GEOMS = ("current_kwta64", "sparse_highd_256_16", "sparse_highd_512_16")
PRIMARY_GEOM = "sparse_highd_512_16"
READOUTS = ("oneshot", "k3", "attractor", "attractor_no_inhib")
ALL_READOUTS = READOUTS + ("hopping",)
PRIMARY_CONTRASTS = ("oneshot", "k3", "attractor_no_inhib")
LABELS = {
    "oneshot": "e2d-oneshot",
    "k3": "e2d-k3-cleanup",
    "attractor": "e2d-attractor-iter",
    "attractor_no_inhib": "e2d-attractor-iter-no-inhib",
    "hopping": "e2d-hopping",
}
HIGH_CONDS = (
    {"id": "H0_OP_mask25_N32", "rho": 0.4, "mask": 0.25, "noise": 0.0, "N": 32,
     "role": "operating_point"},
    {"id": "H1_mask50_N32", "rho": 0.4, "mask": 0.5, "noise": 0.0, "N": 32,
     "role": "severe_masking"},
    {"id": "H2_mask25_noise25_N32", "rho": 0.4, "mask": 0.25, "noise": 0.25, "N": 32,
     "role": "mask_plus_noise"},
    {"id": "H3_mask50_noise25_N32", "rho": 0.4, "mask": 0.5, "noise": 0.25, "N": 32,
     "role": "severe_mask_plus_noise"},
    {"id": "H4_noise25_N32", "rho": 0.4, "mask": 0.0, "noise": 0.25, "N": 32,
     "role": "noise_only"},
    {"id": "H5_mask25_N64", "rho": 0.4, "mask": 0.25, "noise": 0.0, "N": 64,
     "role": "high_load"},
)

CUE_LEVELS = tuple((m, n) for m in CUE_MASKS for n in CUE_NOISES)
CUE_KEYS = tuple(f"m{m:g}_n{n:g}" for m, n in CUE_LEVELS)
RHO_KEYS = tuple(f"{r:g}" for r in RHOS)

CONFIG_PATH = ROOT / "configs" / "pattern_separation_completion_e2d.json"
PROTOCOL_PATH = ROOT / "pattern_separation_completion_e2d_protocol.md"
OUT_JSON = ROOT / "pattern_separation_completion_e2d_results.json"
OUT_MD = ROOT / "pattern_separation_completion_e2d_results.md"


def cue_key(m: float, n: float) -> str:
    return f"m{float(m):g}_n{float(n):g}"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _r(x, nd: int = 5):
    if x is None:
        return None
    return round(float(x), nd)


# --------------------------------------------------------------------- cues (mask + additive noise)
def make_noisy_cues(world: int, rho_idx: int, mask_idx: int, noise_idx: int,
                    raw: np.ndarray) -> np.ndarray:
    """E2 masked cue (`psc.make_cues`) plus round(n*A_RAW) additive false-positive dims.

    Noise dims are sampled (own tag-11 stream, disjoint from E2 streams) from the complement of
    the item's stored support, so a masked true dim is never re-added and n=0 is bitwise E2's cue.
    """
    cue = np.asarray(psc.make_cues(world, rho_idx, mask_idx, raw), dtype=np.float32)
    noise = float(CUE_NOISES[noise_idx])
    add = int(round(noise * A_RAW))
    if add <= 0:
        return cue
    rng = psc.stream(SEED, TAG_NOISE, world, rho_idx, mask_idx, noise_idx)
    out = cue.copy()
    for i in range(len(raw)):
        supp = np.flatnonzero(raw[i] > 0.5)
        pool = np.setdiff1d(np.arange(D_RAW), supp)
        sel = rng.choice(pool, size=add, replace=False)
        out[i, sel] = 1.0
    return out


# --------------------------------------------------------------------- metrics helpers
def readout_margin(r: np.ndarray, values: np.ndarray) -> np.ndarray:
    """cos(r, v_true) - max_{i != true} cos(r, v_i); 0 for single-item batches."""
    r = np.asarray(r, dtype=np.float32)
    v = np.asarray(values, dtype=np.float32)
    n = len(r)
    if n <= 1:
        return np.zeros(n, dtype=np.float64)
    rn = r / np.maximum(np.linalg.norm(r, axis=1, keepdims=True), 1e-12)
    vn = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
    cos = rn @ vn.T
    true = np.arange(n)
    ct = cos[true, true]
    c_other = cos.copy()
    c_other[true, true] = -np.inf
    return (ct - c_other.max(axis=1)).astype(np.float64)


def _metrics(r: np.ndarray, values: np.ndarray):
    met = psc.decode_metrics(r, values)
    margin = readout_margin(r, values)
    return met, margin


def _ci_excludes_zero(ci, positive: bool = True) -> bool:
    lo, hi = float(ci[0]), float(ci[1])
    return (lo > 0.0) if positive else (hi < 0.0)


def _topk_mask(a: np.ndarray, k: int) -> np.ndarray:
    a = np.asarray(a)
    k = int(min(k, a.shape[1]))
    idx = np.argpartition(a, -k, axis=1)[:, -k:]
    mask = np.zeros(a.shape, dtype=bool)
    np.put_along_axis(mask, idx, True, axis=1)
    return mask


# --------------------------------------------------------------------- attractor dynamics
def _wta_normalize(u: np.ndarray, k: int):
    """Winner-take-all top-k sparsity + L2 normalize per row; returns (out, zero_rows)."""
    mask = _topk_mask(u, k)
    w = u * mask
    nrm = np.linalg.norm(w, axis=1, keepdims=True)
    zero = nrm[:, 0] < EPS
    out = w / np.maximum(nrm, EPS)
    return out, zero


def attractor_dynamics(K: np.ndarray, c0: np.ndarray, k: int, iters: int = T_ATTR,
                       inhibit: bool = True, tol: float = CONV_TOL,
                       snapshot: bool = False) -> dict:
    """CA3-style code-space autoassociator dynamics over stored sparse keys K (N x d).

    inhibit=True  : s = c K^T; u = s K; c <- WTA_k(u)/||WTA_k(u)|| (lateral inhibition/WTA).
    inhibit=False : c <- u/||u|| (no competition; same iterations).
    Convergence: sup-norm state change <= tol; converged probes are frozen.
    """
    Kf = np.asarray(K, dtype=np.float64)
    c = np.asarray(c0, dtype=np.float64).copy()
    n = len(c)
    active = np.ones(n, dtype=bool)
    iters_used = np.full(n, int(iters), dtype=np.int32)
    converged = np.zeros(n, dtype=bool)
    final_change = np.zeros(n, dtype=np.float64)
    trace = [c.copy()] if snapshot else None
    last_ch = np.zeros(n, dtype=np.float64)
    for t in range(1, int(iters) + 1):
        s = c @ Kf.T                       # (n, N) overlap scores (nonneg)
        u = s @ Kf                         # (n, d) Hebbian recurrent field (= (K^T K) c)
        if inhibit:
            c_new, zero = _wta_normalize(u, k)
        else:
            nrm = np.linalg.norm(u, axis=1, keepdims=True)
            zero = nrm[:, 0] < EPS
            c_new = u / np.maximum(nrm, EPS)
        if zero.any():
            c_new[zero] = c[zero]
        ch = np.abs(c_new - c).max(axis=1)
        last_ch = ch
        newly = active & (ch <= tol)
        if newly.any():
            converged[newly] = True
            iters_used[newly] = t
            final_change[newly] = ch[newly]
        c_next = np.where(active[:, None], c_new, c)
        c = c_next
        active &= ~newly
        if snapshot:
            trace.append(c.copy())
        if not active.any():
            break
    if active.any():
        final_change[active] = last_ch[active]
    if snapshot:
        while len(trace) < int(iters) + 1:
            trace.append(trace[-1].copy())
    return {"c": c, "iters_used": iters_used, "converged": converged,
            "final_change": final_change, "trace": trace}


# --------------------------------------------------------------------- classic Hopfield control
def hopping_dynamics(raw_mem: np.ndarray, cue_raw: np.ndarray, iters: int = T_HOP,
                     snapshot: bool = False, zero_memory: bool = False) -> dict:
    """Classic +/-1 synchronous Hopfield over stored raw binary patterns (W = xi^T xi implicit)."""
    if zero_memory:
        xi = np.zeros_like(np.asarray(raw_mem, dtype=np.float64))  # no stored memories
    else:
        xi = 2.0 * np.asarray(raw_mem, dtype=np.float64) - 1.0    # (N, D) +/-1
    s = 2.0 * np.asarray(cue_raw, dtype=np.float64) - 1.0         # (n, D) +/-1
    n = len(s)
    active = np.ones(n, dtype=bool)
    iters_used = np.full(n, int(iters), dtype=np.int32)
    converged = np.zeros(n, dtype=bool)
    trace = [s.copy()] if snapshot else None
    for t in range(1, int(iters) + 1):
        h = (s @ xi.T) @ xi                                       # = s @ (xi^T xi)
        s_new = np.where(h > 0.0, 1.0, np.where(h < 0.0, -1.0, 1.0))  # tie rule sign(0)=+1
        same = np.all(s_new == s, axis=1)
        newly = active & same
        if newly.any():
            converged[newly] = True
            iters_used[newly] = t
        s = np.where(active[:, None], s_new, s)
        active &= ~newly
        if snapshot:
            trace.append(s.copy())
        if not active.any():
            break
    if snapshot:
        while len(trace) < int(iters) + 1:
            trace.append(trace[-1].copy())
    return {"s": s, "r": ((s + 1.0) / 2.0).astype(np.float32), "iters_used": iters_used,
            "converged": converged, "trace": trace}


# --------------------------------------------------------------------- per-cell evaluation
def eval_geom_cell(geom: str, R: np.ndarray, K: np.ndarray, V: np.ndarray, state: dict,
                   cue_codes: np.ndarray, k_geom: int, values_decode: np.ndarray = None,
                   detail: bool = False, want_iter: bool = False,
                   want_attr_diag: bool = False) -> dict:
    """Run the 4 geometry-dependent readouts (2 E2 refs + attractor + no-inhib) for one cell."""
    Vf = np.asarray(values_decode if values_decode is not None else V, dtype=np.float32)
    res = {"summary": {}, "rows": {}, "iter": {}, "attr_diag": None}

    def record(name, r):
        met, margin = _metrics(r, Vf)
        res["summary"][name] = {"top1": float(met["top1"].mean()),
                                "full": float(met["full"].mean()),
                                "nll": float(met["nll"].mean()),
                                "margin": float(margin.mean())}
        if detail:
            res["rows"][name] = {"full": met["full"].astype(np.float64),
                                 "top1": met["top1"].astype(np.float64),
                                 "nll": met["nll"].astype(np.float64),
                                 "margin": np.asarray(margin, dtype=np.float64)}

    # 1) read-only E2 one-shot reference
    record("oneshot", psc.read_state(state, cue_codes))
    # 2) read-only E2 K=3 cleanup reference (psc.completion_readout, default iters=psc.K_ITERS)
    record("k3", psc.completion_readout(geom, R, state, cue_codes, iters=K3_ITERS))

    # 3) e2d-attractor-iter (WTA lateral inhibition)
    dyn = attractor_dynamics(K, cue_codes, k_geom, iters=T_ATTR, inhibit=True, snapshot=want_iter)
    record("attractor", psc.read_state(state, dyn["c"].astype(np.float32)))
    res["summary"]["attractor"].update({"conv_frac": float(dyn["converged"].mean()),
                                        "mean_iters": float(dyn["iters_used"].mean()),
                                        "mean_final_change": float(dyn["final_change"].mean())})
    if want_iter:
        curve = {"full": [], "top1": [], "nll": []}
        for t in range(1, T_ATTR + 1):
            met, _ = _metrics(psc.read_state(state, dyn["trace"][t].astype(np.float32)), Vf)
            curve["full"].append(float(met["full"].mean()))
            curve["top1"].append(float(met["top1"].mean()))
            curve["nll"].append(float(met["nll"].mean()))
        res["iter"]["attractor"] = curve
    if want_attr_diag:
        cf = dyn["c"].astype(np.float64)
        Kf = np.asarray(K, dtype=np.float64)
        s = cf @ Kf.T
        true_idx = np.arange(len(cf))
        key_top1 = np.argmax(s, axis=1)
        k_eff = int(min(k_geom, Kf.shape[1]))
        supp_c = _topk_mask(cf, k_eff)
        supp_k = (np.asarray(K) > 0)
        eq_true = np.all(supp_c == supp_k[:len(cf)], axis=1)
        inter = supp_c.astype(np.int32) @ supp_k.T.astype(np.int32)
        exact_any = np.any(inter == k_eff, axis=1)
        res["attr_diag"] = {"key_top1": float((key_top1 == true_idx).mean()),
                            "support_eq_true": float(eq_true.mean()),
                            "support_eq_any": float(exact_any.mean()),
                            "mean_self_overlap": float(s[true_idx, true_idx].mean())}

    # 4) e2d-attractor-iter-no-inhib (same T, no WTA)
    dyn_ni = attractor_dynamics(K, cue_codes, k_geom, iters=T_ATTR, inhibit=False,
                                snapshot=want_iter)
    record("attractor_no_inhib", psc.read_state(state, dyn_ni["c"].astype(np.float32)))
    res["summary"]["attractor_no_inhib"].update(
        {"conv_frac": float(dyn_ni["converged"].mean()),
         "mean_iters": float(dyn_ni["iters_used"].mean()),
         "mean_final_change": float(dyn_ni["final_change"].mean())})
    if want_iter:
        curve = {"full": [], "top1": [], "nll": []}
        for t in range(1, T_ATTR + 1):
            met, _ = _metrics(psc.read_state(state, dyn_ni["trace"][t].astype(np.float32)), Vf)
            curve["full"].append(float(met["full"].mean()))
            curve["top1"].append(float(met["top1"].mean()))
            curve["nll"].append(float(met["nll"].mean()))
        res["iter"]["attractor_no_inhib"] = curve
    return res


def eval_hop_cell(raw_mem: np.ndarray, cue_raw: np.ndarray, values_decode: np.ndarray = None,
                  detail: bool = False, want_iter: bool = False,
                  zero_memory: bool = False) -> dict:
    """Classic +/-1 Hopfield control for one cell (geometry-independent)."""
    Vf = np.asarray(values_decode if values_decode is not None else raw_mem, dtype=np.float32)
    dyn = hopping_dynamics(raw_mem, cue_raw, iters=T_HOP, snapshot=want_iter,
                           zero_memory=zero_memory)
    r = dyn["r"]
    met, margin = _metrics(r, Vf)
    res = {"summary": {"hopping": {"top1": float(met["top1"].mean()),
                                   "full": float(met["full"].mean()),
                                   "nll": float(met["nll"].mean()),
                                   "margin": float(margin.mean()),
                                   "conv_frac": float(dyn["converged"].mean()),
                                   "mean_iters": float(dyn["iters_used"].mean())}},
           "rows": {}, "iter": {}, "attr_diag": None}
    if detail:
        res["rows"]["hopping"] = {"full": met["full"].astype(np.float64),
                                  "top1": met["top1"].astype(np.float64),
                                  "nll": met["nll"].astype(np.float64),
                                  "margin": np.asarray(margin, dtype=np.float64)}
    if want_iter:
        curve = {"full": [], "top1": [], "nll": []}
        for t in range(1, T_HOP + 1):
            met_t, _ = _metrics(((dyn["trace"][t] + 1.0) / 2.0).astype(np.float32), Vf)
            curve["full"].append(float(met_t["full"].mean()))
            curve["top1"].append(float(met_t["top1"].mean()))
            curve["nll"].append(float(met_t["nll"].mean()))
        res["iter"]["hopping"] = curve
    return res


# --------------------------------------------------------------------- post-hoc centered Hopfield
def hopping_centered_dynamics(raw_mem: np.ndarray, cue_raw: np.ndarray, iters: int = T_HOP,
                              snapshot: bool = False, zero_memory: bool = False) -> dict:
    """POST-HOC centered covariance sparse Hopfield (0/1 state): xc = x - p, p = A_RAW/D_RAW.

    h = ((s - p) @ xc^T) @ xc ; s <- 1[h > 0] ; synchronous, exact-stability convergence.
    Not pre-registered (see HOPPING_CENTERED_POSTHOC_NOTE).
    """
    p = float(A_RAW) / float(D_RAW)
    x = np.asarray(raw_mem, dtype=np.float64)
    xc = np.zeros_like(x) if zero_memory else (x - p)
    s = np.asarray(cue_raw, dtype=np.float64).copy()
    n = len(s)
    active = np.ones(n, dtype=bool)
    iters_used = np.full(n, int(iters), dtype=np.int32)
    converged = np.zeros(n, dtype=bool)
    trace = [s.copy()] if snapshot else None
    for t in range(1, int(iters) + 1):
        h = ((s - p) @ xc.T) @ xc
        s_new = (h > 0.0).astype(np.float64)
        same = np.all(s_new == s, axis=1)
        newly = active & same
        if newly.any():
            converged[newly] = True
            iters_used[newly] = t
        s = np.where(active[:, None], s_new, s)
        active &= ~newly
        if snapshot:
            trace.append(s.copy())
        if not active.any():
            break
    if snapshot:
        while len(trace) < int(iters) + 1:
            trace.append(trace[-1].copy())
    return {"s": s, "r": s.astype(np.float32), "iters_used": iters_used,
            "converged": converged, "trace": trace}


def eval_hop_centered_cell(raw_mem: np.ndarray, cue_raw: np.ndarray,
                           values_decode: np.ndarray = None, detail: bool = False,
                           want_iter: bool = False, zero_memory: bool = False) -> dict:
    """Post-hoc centered sparse Hopfield control for one cell (geometry-independent)."""
    Vf = np.asarray(values_decode if values_decode is not None else raw_mem, dtype=np.float32)
    dyn = hopping_centered_dynamics(raw_mem, cue_raw, iters=T_HOP, snapshot=want_iter,
                                    zero_memory=zero_memory)
    r = dyn["r"]
    met, margin = _metrics(r, Vf)
    res = {"summary": {"hopping_centered": {
        "top1": float(met["top1"].mean()), "full": float(met["full"].mean()),
        "nll": float(met["nll"].mean()), "margin": float(margin.mean()),
        "conv_frac": float(dyn["converged"].mean()),
        "mean_iters": float(dyn["iters_used"].mean())}},
        "rows": {}, "iter": {}, "attr_diag": None}
    if detail:
        res["rows"]["hopping_centered"] = {"full": met["full"].astype(np.float64),
                                           "top1": met["top1"].astype(np.float64),
                                           "nll": met["nll"].astype(np.float64),
                                           "margin": np.asarray(margin, dtype=np.float64)}
    if want_iter:
        curve = {"full": [], "top1": [], "nll": []}
        for t in range(1, T_HOP + 1):
            met_t, _ = _metrics(dyn["trace"][t].astype(np.float32), Vf)
            curve["full"].append(float(met_t["full"].mean()))
            curve["top1"].append(float(met_t["top1"].mean()))
            curve["nll"].append(float(met_t["nll"].mean()))
        res["iter"]["hopping_centered"] = curve
    return res


# --------------------------------------------------------------------- grid
def _high_lookup():
    return {(round(float(h["mask"]), 4), round(float(h["noise"]), 4), int(h["N"])): h["id"]
            for h in HIGH_CONDS}


def run_grid(geoms=GEOMS, worlds=WORLDS, progress=None) -> dict:
    """Full pre-registered synthetic grid: separation, capacity curves, high-condition rows."""
    t0 = time.time()
    ph = {"build": 0.0, "read": 0.0}
    n_cells = 0
    n_probes = 0
    hlook = _high_lookup()
    sep_world = {g: {rk: {"cos": [], "support": [], "input": []} for rk in RHO_KEYS}
                 for g in geoms}
    grid_acc = {g: {rk: {ck: {N: [] for N in CAPACITIES} for ck in CUE_KEYS}
                    for rk in RHO_KEYS} for g in geoms}
    hop_acc = {rk: {ck: {N: [] for N in CAPACITIES} for ck in CUE_KEYS} for rk in RHO_KEYS}
    hopc_acc = {rk: {ck: {N: [] for N in CAPACITIES} for ck in CUE_KEYS} for rk in RHO_KEYS}
    high_rows = {g: {h["id"]: {r: {} for r in ALL_READOUTS} for h in HIGH_CONDS} for g in geoms}
    high_rows_centered = {h["id"]: {} for h in HIGH_CONDS}
    conv_centered = {h["id"]: [] for h in HIGH_CONDS}
    iter_centered = {h["id"]: [] for h in HIGH_CONDS}
    conv_acc = {g: {h["id"]: {r: [] for r in ALL_READOUTS} for h in HIGH_CONDS} for g in geoms}
    iter_acc = {g: {h["id"]: {r: [] for r in ("attractor", "attractor_no_inhib", "hopping")}
                    for h in HIGH_CONDS} for g in geoms}
    attr_diag_acc = {g: {h["id"]: [] for h in HIGH_CONDS} for g in geoms}

    def store_rows(dst, world, N, rows_arrays, tag=""):
        for i in range(N):
            rid = f"w{world}i{i}"
            dst[rid] = {"id": rid, "world": f"w{world}", "cluster": f"w{world}",
                        "full": float(rows_arrays["full"][i]),
                        "top1": float(rows_arrays["top1"][i]),
                        "nll": float(rows_arrays["nll"][i]),
                        "margin": float(rows_arrays["margin"][i])}

    for world in range(worlds):
        proj = {g: psc.make_projection(g, world) for g in geoms}
        for ri, rho in enumerate(RHOS):
            rk = f"{rho:g}"
            raw = psc.make_store(world, ri)
            keys = {g: psc.encode_keys(g, proj[g], raw) for g in geoms}
            for g in geoms:
                spec = psc.CONDITIONS[g]
                stt = psc.separation_stats(keys[g][:SEP_N], raw[:SEP_N], spec.get("k"),
                                           dense=False)
                for kk in ("cos", "support", "input"):
                    sep_world[g][rk][kk].append(stt[kk])
            for mi, m in enumerate(CUE_MASKS):
                for ni, nlev in enumerate(CUE_NOISES):
                    ck = cue_key(m, nlev)
                    cue_raw = make_noisy_cues(world, ri, mi, ni, raw)
                    cue_codes = {g: psc.encode_keys(g, proj[g], cue_raw) for g in geoms}
                    for N in CAPACITIES:
                        hid = None
                        if abs(float(rho) - HIGH_RHO) < 1e-12:
                            hid = hlook.get((round(float(m), 4), round(float(nlev), 4), int(N)))
                        # ---- hopping control (geometry-independent, once per cell)
                        ta = time.time()
                        hop = eval_hop_cell(raw[:N], cue_raw[:N], detail=(hid is not None),
                                            want_iter=(hid is not None))
                        ph["read"] += time.time() - ta
                        hop_acc[rk][ck][N].append(hop["summary"])
                        if hid is not None:
                            for g in geoms:
                                store_rows(high_rows[g][hid]["hopping"], world, N,
                                           hop["rows"]["hopping"])
                                conv_acc[g][hid]["hopping"].append(
                                    {"conv_frac": hop["summary"]["hopping"]["conv_frac"],
                                     "mean_iters": hop["summary"]["hopping"]["mean_iters"]})
                                iter_acc[g][hid]["hopping"].append(hop["iter"]["hopping"])
                        # ---- post-hoc centered sparse Hopfield control (not pre-registered)
                        if HOPPING_CENTERED_POSTHOC:
                            ta = time.time()
                            hopc = eval_hop_centered_cell(raw[:N], cue_raw[:N],
                                                           detail=(hid is not None),
                                                           want_iter=(hid is not None))
                            ph["read"] += time.time() - ta
                            hopc_acc[rk][ck][N].append(hopc["summary"])
                            if hid is not None:
                                store_rows(high_rows_centered[hid], world, N,
                                           hopc["rows"]["hopping_centered"])
                                s_c = hopc["summary"]["hopping_centered"]
                                conv_centered[hid].append(
                                    {"conv_frac": s_c["conv_frac"],
                                     "mean_iters": s_c["mean_iters"]})
                                iter_centered[hid].append(hopc["iter"]["hopping_centered"])
                        # ---- geometry-dependent readouts
                        for g in geoms:
                            spec = psc.CONDITIONS[g]
                            k_geom = int(spec["k"])
                            ta = time.time()
                            state = psc.build_state(g, keys[g][:N], raw[:N])
                            ph["build"] += time.time() - ta
                            ta = time.time()
                            ev = eval_geom_cell(g, proj[g], keys[g][:N], raw[:N], state,
                                                cue_codes[g][:N], k_geom,
                                                detail=(hid is not None),
                                                want_iter=(hid is not None),
                                                want_attr_diag=(hid is not None))
                            ph["read"] += time.time() - ta
                            n_cells += 1
                            n_probes += N
                            grid_acc[g][rk][ck][N].append(ev["summary"])
                            if hid is not None:
                                for r in READOUTS:
                                    store_rows(high_rows[g][hid][r], world, N, ev["rows"][r])
                                    sm = ev["summary"][r]
                                    conv_acc[g][hid][r].append(
                                        {"conv_frac": sm.get("conv_frac"),
                                         "mean_iters": sm.get("mean_iters"),
                                         "mean_final_change": sm.get("mean_final_change")})
                                for r in ("attractor", "attractor_no_inhib"):
                                    iter_acc[g][hid][r].append(ev["iter"][r])
                                attr_diag_acc[g][hid].append(ev["attr_diag"])
        if progress:
            progress(f"  world {world + 1}/{worlds} done ({time.time() - t0:.1f}s)")
    return {"sep_world": sep_world, "grid_acc": grid_acc, "hop_acc": hop_acc,
            "hopc_acc": hopc_acc, "high_rows": high_rows,
            "high_rows_centered": high_rows_centered, "conv_centered": conv_centered,
            "iter_centered": iter_centered,
            "conv_acc": conv_acc, "iter_acc": iter_acc,
            "attr_diag_acc": attr_diag_acc, "cells": n_cells, "probes": n_probes,
            "seconds": {"total": round(time.time() - t0, 3),
                        "build": round(ph["build"], 3), "read": round(ph["read"], 3)}}


# --------------------------------------------------------------------- controls
def run_controls(geoms=GEOMS, worlds=WORLDS) -> dict:
    """Readout controls at the operating point (H0): shuffled cue, wrong memory, no memory."""
    ri = psc.RHOS.index(OPE_RHO)
    mi = psc.CUE_MASKS.index(OPE_MASK)
    ni = CUE_NOISES.index(OPE_NOISE)
    N = OPE_N
    acc = {g: {c: {r: {"top1": [], "full": [], "nll": []} for r in ALL_READOUTS}
               for c in ("shuffled_cue", "wrong_memory", "no_memory")} for g in geoms}
    acc_centered = {g: {c: {"top1": [], "full": [], "nll": []}
                        for c in ("shuffled_cue", "wrong_memory", "no_memory")}
                    for g in geoms}
    for world in range(worlds):
        raw = psc.make_store(world, ri)
        cue_raw = make_noisy_cues(world, ri, mi, ni, raw)
        raw_w = psc.make_store((world + 1) % worlds, ri)
        shuf = psc.make_shuffled_raw(world, ri)
        psc._assert_disjoint(shuf[:N], raw[:N])
        V = raw[:N]
        # hopping controls (geometry-independent)
        hop_ctrl = {
            "shuffled_cue": eval_hop_cell(raw[:N], shuf[:N], values_decode=V),
            "wrong_memory": eval_hop_cell(raw_w[:N], cue_raw[:N], values_decode=V),
            "no_memory": eval_hop_cell(raw[:N], cue_raw[:N], values_decode=V,
                                       zero_memory=True),
        }
        hopc_ctrl = {
            "shuffled_cue": eval_hop_centered_cell(raw[:N], shuf[:N], values_decode=V),
            "wrong_memory": eval_hop_centered_cell(raw_w[:N], cue_raw[:N], values_decode=V),
            "no_memory": eval_hop_centered_cell(raw[:N], cue_raw[:N], values_decode=V,
                                                zero_memory=True),
        }
        for g in geoms:
            k_geom = int(psc.CONDITIONS[g]["k"])
            R = psc.make_projection(g, world)
            R_w = psc.make_projection(g, (world + 1) % worlds)
            K = psc.encode_keys(g, R, raw[:N])
            K_w = psc.encode_keys(g, R_w, raw_w[:N])
            cue = psc.encode_keys(g, R, cue_raw[:N])
            cue_shuf = psc.encode_keys(g, R, shuf[:N])
            st = psc.build_state(g, K, V)
            st_w = psc.build_state(g, K_w, raw_w[:N])
            K_zero = np.zeros_like(K)
            st_zero = psc.build_state(g, K_zero, V, zero=True)
            evs = {
                "shuffled_cue": eval_geom_cell(g, R, K, V, st, cue_shuf, k_geom,
                                               values_decode=V),
                "wrong_memory": eval_geom_cell(g, R, K_w, raw_w[:N], st_w, cue, k_geom,
                                               values_decode=V),
                "no_memory": eval_geom_cell(g, R, K_zero, V, st_zero, cue, k_geom,
                                            values_decode=V),
            }
            for cname in ("shuffled_cue", "wrong_memory", "no_memory"):
                for r in READOUTS:
                    sm = evs[cname]["summary"][r]
                    for kk in ("top1", "full", "nll"):
                        acc[g][cname][r][kk].append(float(sm[kk]))
                sm = hop_ctrl[cname]["summary"]["hopping"]
                for kk in ("top1", "full", "nll"):
                    acc[g][cname]["hopping"][kk].append(float(sm[kk]))
                smc = hopc_ctrl[cname]["summary"]["hopping_centered"]
                for kk in ("top1", "full", "nll"):
                    acc_centered[g][cname][kk].append(float(smc[kk]))
    out = {g: {c: {r: {kk: _r(np.mean(v[kk]), 5) for kk in ("top1", "full", "nll")}
                   for r, v in acc[g][c].items()}
               for c in acc[g]} for g in geoms}
    out_cent = {g: {c: {kk: _r(np.mean(v[kk]), 5) for kk in ("top1", "full", "nll")}
                    for c, v in acc_centered[g].items()} for g in geoms}
    return {"geometry": out, "post_hoc_hopping_centered": out_cent}


# --------------------------------------------------------------------- accounting
def accounting(geom: str, N: int = OPE_N) -> dict:
    """Fixed parameter/state + leading-order FLOP accounting for readouts at (geom, N)."""
    spec = psc.CONDITIONS[geom]
    d = int(spec["d"])
    k = int(spec["k"])
    D = D_RAW
    enc = D * d
    read = N * d + N * D
    dec = 2 * N * D
    k3 = enc + (1 + K3_ITERS) * read + K3_ITERS * enc + dec
    attr = enc + T_ATTR * (2 * N * d) + read + dec
    hop_fac = T_HOP * (2 * N * D) + dec
    return {
        "geom": geom, "d": d, "k": k, "N": int(N),
        "stored_key_floats": N * d,
        "stored_value_floats": N * D,
        "e2_state_floats": D * d,
        "attractor_extra_params": 0,
        "attractor_extra_floats": 0,
        "hopping_stored_floats_factored": N * D,
        "hopping_dense_W_floats": D * D,
        "leading_flops_per_probe": {
            "oneshot": enc + read + dec,
            "k3": k3,
            "attractor": attr,
            "attractor_no_inhib": attr,
            "hopping_factored": hop_fac,
            "hopping_dense": T_HOP * (D * D) + dec,
        },
        "note": ("leading-order matmul FLOPs only; top-k/normalization/decode-top-a omitted; "
                 "attractor FLOPs use T upper bound (early stopping lowers actual); hopping is "
                 "geometry-independent and NOT parameter/compute matched to the attractor"),
    }


# --------------------------------------------------------------------- aggregation / verdict
def _q(v):
    v = np.asarray(v, dtype=np.float64)
    if v.size == 0:
        return None
    return {"mean": _r(v.mean()), "std": _r(v.std()),
            "q05": _r(np.quantile(v, 0.05)), "q50": _r(np.quantile(v, 0.50)),
            "q95": _r(np.quantile(v, 0.95))}


def _avg_summaries(lst, readouts):
    """Average per-world summary dicts for one grid cell."""
    out = {}
    for r in readouts:
        if r not in lst[0]:
            continue
        e = {}
        for kk in ("top1", "full", "nll", "margin"):
            e[kk] = _r(np.mean([float(s[r][kk]) for s in lst]), 5)
        for kk in ("conv_frac", "mean_iters"):
            if kk in lst[0][r] and lst[0][r][kk] is not None:
                e[kk] = _r(np.mean([float(s[r][kk]) for s in lst]), 5)
        out[r] = e
    return out


def _compact_test(t):
    return {"n": t["n"], "n_clusters": t["n_clusters"], "a_k": t["a_k"], "a_acc": t["a_acc"],
            "b_k": t["b_k"], "b_acc": t["b_acc"], "diff_k": t["diff_k"],
            "diff_pp": t["diff_pp"], "discordant_b_a_only": t["discordant_b_a_only"],
            "discordant_c_b_only": t["discordant_c_b_only"],
            "mcnemar_exact_p": t["mcnemar_exact_p"],
            "task_bootstrap_ci_pp": t["task_bootstrap_ci_pp"],
            "cluster_bootstrap_pooled_ci_pp": t["cluster_bootstrap_pooled_ci_pp"],
            "cluster_signflip_exact_p": t["cluster_signflip_exact_p"],
            "warnings": t["warnings"]}


def aggregate(raw_res: dict, ctrl: dict, module_sha: str, config_sha: str,
              protocol_sha: str) -> dict:
    sw = raw_res["sep_world"]
    ctrl_geo = ctrl["geometry"]
    ctrl_cent = ctrl["post_hoc_hopping_centered"]
    # ---- separation table (E2 definitions)
    sep = {}
    for g in GEOMS:
        spec = psc.CONDITIONS[g]
        sep[g] = {}
        for ri, rho in enumerate(RHOS):
            rk = f"{rho:g}"
            d = {k: np.concatenate(sw[g][rk][k]) for k in ("cos", "support", "input")}
            e = {"code_cos": _q(d["cos"]), "input_overlap": _q(d["input"]),
                 "code_support_overlap": _q(d["support"]),
                 "pigeonhole_bound": _r(psc.pigeonhole_bound(SEP_N, int(spec["k"]),
                                                              int(spec["d"])), 5),
                 "n_pairs": int(len(d["cos"]))}
            sep[g][rk] = e
        c0 = np.concatenate(sw[g]["0"]["cos"])
        for rk in RHO_KEYS:
            c = np.concatenate(sw[g][rk]["cos"])
            e = sep[g][rk]
            e["separation_margin_vs_rho0"] = _r(c.mean() - c0.mean(), 5)
            if rk != "0":
                pooled = math.sqrt(max(0.5 * (c.var() + c0.var()), 1e-12))
                e["separation_dprime_vs_rho0"] = round(float((c.mean() - c0.mean()) / pooled), 4)
            else:
                e["separation_dprime_vs_rho0"] = 0.0

    # ---- capacity grid (mean over worlds per cell)
    grid = {g: {rk: {ck: {str(N): _avg_summaries(raw_res["grid_acc"][g][rk][ck][N], READOUTS)
                          for N in CAPACITIES} for ck in CUE_KEYS} for rk in RHO_KEYS}
            for g in GEOMS}
    hop_grid = {rk: {ck: {str(N): _avg_summaries(raw_res["hop_acc"][rk][ck][N], ("hopping",))
                          for N in CAPACITIES} for ck in CUE_KEYS} for rk in RHO_KEYS}
    hopc_grid = {rk: {ck: {str(N): _avg_summaries(raw_res["hopc_acc"][rk][ck][N],
                                                   ("hopping_centered",))
                           for N in CAPACITIES} for ck in CUE_KEYS} for rk in RHO_KEYS}

    # ---- high-condition summaries from pooled rows
    high_rows = raw_res["high_rows"]
    high_summary = {}
    for g in GEOMS:
        high_summary[g] = {}
        for h in HIGH_CONDS:
            hid = h["id"]
            high_summary[g][hid] = {}
            for r in ALL_READOUTS:
                rows = list(high_rows[g][hid][r].values())
                n = len(rows)
                k_full = int(sum(1 for x in rows if x["full"] > 0.5))
                k_top1 = int(sum(1 for x in rows if x["top1"] > 0.5))
                e = {"n": n,
                     "top1": _r(np.mean([x["top1"] for x in rows]), 5),
                     "top1_k": k_top1,
                     "full_pattern_exact": _r(np.mean([x["full"] for x in rows]), 5),
                     "full_k": k_full,
                     "nll": _r(np.mean([x["nll"] for x in rows]), 5),
                     "margin": _r(np.mean([x["margin"] for x in rows]), 5),
                     "wilson_full": [round(x, 4) for x in sc.wilson(k_full, n)]}
                con = raw_res["conv_acc"][g][hid][r]
                if con and con[0].get("conv_frac") is not None:
                    e["conv_frac"] = _r(np.mean([c["conv_frac"] for c in con]), 5)
                    e["mean_iters"] = _r(np.mean([c["mean_iters"] for c in con]), 5)
                    if con[0].get("mean_final_change") is not None:
                        e["mean_final_change"] = _r(
                            np.mean([c["mean_final_change"] for c in con]), 8)
                high_summary[g][hid][r] = e

    # ---- post-hoc centered sparse Hopfield summaries (NOT pre-registered; exploratory only)
    hrc = raw_res["high_rows_centered"]
    hopc_summary = {}
    for h in HIGH_CONDS:
        hid = h["id"]
        rows = list(hrc[hid].values())
        n = len(rows)
        k_full = int(sum(1 for x in rows if x["full"] > 0.5))
        k_top1 = int(sum(1 for x in rows if x["top1"] > 0.5))
        con = raw_res["conv_centered"][hid]
        hopc_summary[hid] = {
            "n": n, "top1": _r(np.mean([x["top1"] for x in rows]), 5), "top1_k": k_top1,
            "full_pattern_exact": _r(np.mean([x["full"] for x in rows]), 5),
            "full_k": k_full, "nll": _r(np.mean([x["nll"] for x in rows]), 5),
            "margin": _r(np.mean([x["margin"] for x in rows]), 5),
            "wilson_full": [round(x, 4) for x in sc.wilson(k_full, n)],
            "conv_frac": _r(np.mean([c["conv_frac"] for c in con]), 5),
            "mean_iters": _r(np.mean([c["mean_iters"] for c in con]), 5)}

    # ---- contrasts F1 (per geom x condition; Holm m=3) + control contrast attr - hopping
    contrasts = {g: {} for g in GEOMS}
    for g in GEOMS:
        for h in HIGH_CONDS:
            hid = h["id"]
            recs = []
            pvals = []
            for ref in PRIMARY_CONTRASTS:
                t = sc.paired_primary_test(high_rows[g][hid]["attractor"],
                                           high_rows[g][hid][ref],
                                           field="full", cluster_key="cluster",
                                           n_boot=N_BOOT, seed=BOOT_SEED)
                recs.append({"ref": ref, "family": "F1_m3", "test": t})
                pvals.append(t["mcnemar_exact_p"])
            adj = sc.holm(pvals)
            for rec, p in zip(recs, adj):
                t = rec["test"]
                rec["holm_p"] = _r(p, 6)
                rec["cleared"] = bool(t["diff_pp"] > 0
                                      and _ci_excludes_zero(t["task_bootstrap_ci_pp"], True)
                                      and _ci_excludes_zero(
                                          t["cluster_bootstrap_pooled_ci_pp"], True)
                                      and p < 0.05)
                rec["test"] = _compact_test(t)
            # control contrast: attr - hopping (Holm m=1)
            t = sc.paired_primary_test(high_rows[g][hid]["attractor"],
                                       high_rows[g][hid]["hopping"],
                                       field="full", cluster_key="cluster",
                                       n_boot=N_BOOT, seed=BOOT_SEED)
            recs.append({"ref": "hopping", "family": "control_m1",
                         "holm_p": _r(t["mcnemar_exact_p"], 6),
                         "cleared": bool(t["diff_pp"] > 0
                                         and _ci_excludes_zero(t["task_bootstrap_ci_pp"],
                                                                   True)
                                         and _ci_excludes_zero(
                                             t["cluster_bootstrap_pooled_ci_pp"], True)
                                         and t["mcnemar_exact_p"] < 0.05),
                         "test": _compact_test(t)})
            contrasts[g][hid] = recs

    # ---- NLL contrasts (paired mean diff, item + world-cluster bootstrap CIs)
    nll_contrasts = {g: {} for g in GEOMS}
    for g in GEOMS:
        for h in HIGH_CONDS:
            hid = h["id"]
            ids = sorted(high_rows[g][hid]["attractor"])
            ra = [high_rows[g][hid]["attractor"][i] for i in ids]
            a = np.array([x["nll"] for x in ra], dtype=np.float64)
            cl = np.array([x["world"] for x in ra])
            lst = []
            for ref in ("oneshot", "k3", "attractor_no_inhib", "hopping"):
                rb = [high_rows[g][hid][ref][i] for i in ids]
                b = np.array([x["nll"] for x in rb], dtype=np.float64)
                c = psc.paired_mean_diff_ci(a, b, cl, n_boot=N_BOOT, seed=NLL_BOOT_SEED)
                lst.append({"ref": ref, "diff": c["diff"],
                            "item_bootstrap_ci": c["item_bootstrap_ci"],
                            "cluster_bootstrap_ci": c["cluster_bootstrap_ci"],
                            "n_pairs": c["n_pairs"]})
            nll_contrasts[g][hid] = lst

    # ---- secondary family F2 at H0 primary geom (k3 - oneshot, no_inhib - oneshot; Holm m=2)
    h0 = HIGH_CONDS[0]["id"]
    f2 = []
    pvals = []
    for ref in ("k3", "attractor_no_inhib"):
        t = sc.paired_primary_test(high_rows[PRIMARY_GEOM][h0][ref],
                                   high_rows[PRIMARY_GEOM][h0]["oneshot"],
                                   field="full", cluster_key="cluster",
                                   n_boot=N_BOOT, seed=BOOT_SEED)
        f2.append({"ref": ref, "contrast": f"{ref} - oneshot", "test": t})
        pvals.append(t["mcnemar_exact_p"])
    adj = sc.holm(pvals)
    for rec, p in zip(f2, adj):
        t = rec["test"]
        rec["holm_p"] = _r(p, 6)
        rec["cleared"] = bool(t["diff_pp"] > 0
                              and _ci_excludes_zero(t["task_bootstrap_ci_pp"], True)
                              and _ci_excludes_zero(t["cluster_bootstrap_pooled_ci_pp"], True)
                              and p < 0.05)
        rec["test"] = _compact_test(t)

    # ---- iteration / convergence diagnostics at high conditions
    iter_diag = {}
    for g in GEOMS:
        iter_diag[g] = {}
        for h in HIGH_CONDS:
            hid = h["id"]
            curves = {}
            for r in ("attractor", "attractor_no_inhib", "hopping"):
                lst = raw_res["iter_acc"][g][hid][r]
                curves[r] = {"full": [_r(np.mean([c["full"][t] for c in lst]), 5)
                                      for t in range(T_ATTR)],
                             "top1": [_r(np.mean([c["top1"][t] for c in lst]), 5)
                                      for t in range(T_ATTR)],
                             "nll": [_r(np.mean([c["nll"][t] for c in lst]), 5)
                                     for t in range(T_ATTR)]}
            ad = raw_res["attr_diag_acc"][g][hid]
            adg = {kk: _r(np.mean([float(x[kk]) for x in ad]), 5)
                   for kk in ("key_top1", "support_eq_true", "support_eq_any",
                              "mean_self_overlap")}
            iter_diag[g][hid] = {"iter_curve_full_pattern_exact": curves, "attractor_diag": adg}

    # ---- capacity summary (rho=0.4)
    cap_summary = {}
    for g in GEOMS:
        cap_summary[g] = {}
        for ck in CUE_KEYS:
            cap_summary[g][ck] = {}
            for r in ALL_READOUTS:
                if r == "hopping":
                    byN = [hop_grid["0.4"][ck][str(N)]["hopping"]["full"] for N in CAPACITIES]
                else:
                    byN = [grid[g]["0.4"][ck][str(N)][r]["full"] for N in CAPACITIES]
                n50 = 0
                for N, v in zip(CAPACITIES, byN):
                    if v >= CAPACITY_THRESHOLD:
                        n50 = N
                cap_summary[g][ck][r] = {"full_by_N": byN, "capacity_50": n50}

    # ---- post-hoc centered Hopfield contrasts (NOT pre-registered; exploratory only)
    post_contrasts = {}
    for g in GEOMS:
        post_contrasts[g] = {}
        for h in HIGH_CONDS:
            hid = h["id"]
            recs = []
            pvals = []
            for r_a, r_b in (("hopping_centered", "oneshot"), ("hopping_centered", "k3"),
                             ("attractor", "hopping_centered")):
                ra = hrc[hid] if r_a == "hopping_centered" else high_rows[g][hid][r_a]
                rb = hrc[hid] if r_b == "hopping_centered" else high_rows[g][hid][r_b]
                t = sc.paired_primary_test(ra, rb, field="full", cluster_key="cluster",
                                           n_boot=N_BOOT, seed=BOOT_SEED)
                recs.append({"contrast": f"{r_a} - {r_b}", "test": t})
                pvals.append(t["mcnemar_exact_p"])
            adj = sc.holm(pvals)
            for rec, p in zip(recs, adj):
                t = rec["test"]
                rec["holm_p"] = _r(p, 6)
                rec["cleared"] = bool(t["diff_pp"] > 0
                                      and _ci_excludes_zero(t["task_bootstrap_ci_pp"], True)
                                      and _ci_excludes_zero(
                                          t["cluster_bootstrap_pooled_ci_pp"], True)
                                      and p < 0.05)
                rec["test"] = _compact_test(t)
            post_contrasts[g][hid] = recs

    # ---- pre-registered grid regime note (diagnostic only, outside high-interference test)
    regime = {}
    for g in GEOMS:
        cells = {}
        for rk in RHO_KEYS:
            cell = grid[g][rk]["m0.25_n0"]["32"]
            cells[rk] = {r: cell[r]["full"] for r in READOUTS}
            cells[rk]["hopping"] = hop_grid[rk]["m0.25_n0"]["32"]["hopping"]["full"]
        regime[g] = {"cue": "m0.25_n0", "N": 32,
                     "full_pattern_exact_mean_over_worlds": cells}

    post_iter = {}
    for h in HIGH_CONDS:
        hid = h["id"]
        lst = raw_res["iter_centered"][hid]
        post_iter[hid] = {
            "full": [_r(np.mean([c["full"][t] for c in lst]), 5) for t in range(T_HOP)],
            "top1": [_r(np.mean([c["top1"][t] for c in lst]), 5) for t in range(T_HOP)],
            "nll": [_r(np.mean([c["nll"][t] for c in lst]), 5) for t in range(T_HOP)]}
    post_hoc = {
        "status": "POST_HOC_NOT_PREREGISTERED_EXPLORATORY",
        "note": HOPPING_CENTERED_POSTHOC_NOTE,
        "definition": ("centered covariance sparse Hopfield (0/1 state): xc = x - p with "
                       "p = A_RAW/D_RAW = 0.03125; h = ((s - p) @ xc^T) @ xc; s <- 1[h > 0]; "
                       "T=8 synchronous; converged on exact stability; r = s_T; "
                       "geometry-independent"),
        "high_condition_summary": hopc_summary,
        "contrasts": post_contrasts,
        "controls": ctrl_cent,
        "capacity_curve": hopc_grid,
        "iter_curve_high": post_iter,
        "accounting": {"stored_floats_factored": OPE_N * D_RAW,
                       "dense_W_floats": D_RAW * D_RAW,
                       "leading_flops_per_probe": T_HOP * (2 * OPE_N * D_RAW)
                       + 2 * OPE_N * D_RAW},
    }

    # ---- verdict
    diag = {}
    for g in GEOMS:
        diag[g] = {}
        for h in HIGH_CONDS:
            hid = h["id"]
            rec = {c["ref"]: c for c in contrasts[g][hid]}
            diag[g][hid] = {
                "attr_vs_oneshot_cleared": bool(rec["oneshot"]["cleared"]),
                "attr_vs_k3_cleared": bool(rec["k3"]["cleared"]),
                "attr_vs_no_inhib_cleared": bool(rec["attractor_no_inhib"]["cleared"]),
                "attr_vs_hopping_cleared": bool(rec["hopping"]["cleared"]),
                "win_both": bool(rec["oneshot"]["cleared"] and rec["k3"]["cleared"]),
            }
    primary_wins = [h["id"] for h in HIGH_CONDS if diag[PRIMARY_GEOM][h["id"]]["win_both"]]
    secondary_geom_wins = {g: [h["id"] for h in HIGH_CONDS if diag[g][h["id"]]["win_both"]]
                           for g in GEOMS if g != PRIMARY_GEOM}
    verification = "ATTRACTOR_WINS" if primary_wins else "ATTRACTOR_NO_WIN_NEGATIVE"
    inhibition_contributes = bool(primary_wins) and any(
        diag[PRIMARY_GEOM][hid]["attr_vs_no_inhib_cleared"] for hid in primary_wins)
    cond_by_id = {h["id"]: h for h in HIGH_CONDS}
    win_details = []
    for hid in primary_wins:
        h = cond_by_id[hid]
        win_details.append({
            "condition": hid, "rho": h["rho"], "mask": h["mask"], "noise": h["noise"],
            "N": h["N"],
            "attr_vs_no_inhib_cleared": diag[PRIMARY_GEOM][hid]["attr_vs_no_inhib_cleared"],
            "attr_vs_hopping_cleared": diag[PRIMARY_GEOM][hid]["attr_vs_hopping_cleared"],
            "full_pattern_exact": {r: high_summary[PRIMARY_GEOM][hid][r]["full_pattern_exact"]
                                   for r in ALL_READOUTS},
        })
    port = "PROPOSE_2L_TEST" if primary_wins else "NO_PORT_NEGATIVE"
    proposal = None
    if primary_wins:
        proposal = {
            "status": "PROPOSED_ONLY_NOT_RUN",
            "scope": "later 2L/8k test (new card); NOT a 6L port, NOT a language port",
            "sketch": ("add the pre-registered e2d-attractor-iter readout (code-space recurrence "
                       "s=cK^T; u=sK; c<-WTA_k(u)/||WTA_k(u)||, T=8, deterministic) as an isolated "
                       "add-on readout option over the 2L/8k E2b associative-bridge / E3 engram "
                       "bank in a new card: same seed 20261224, same train/dev plans and frozen "
                       "8k ruler, matched budget, compare attractor readout vs one-shot/K=3 "
                       "readouts on the same checkpoint; read-only parents, no 6L/language work."),
            "winning_regime": win_details,
        }

    # ---- constants block
    constants = {
        "seed": SEED, "worlds": WORLDS, "D_raw": D_RAW, "A_raw": A_RAW,
        "rhos": list(RHOS), "cue_masks": list(CUE_MASKS), "cue_noises": list(CUE_NOISES),
        "cue_levels": list(CUE_KEYS), "capacities": list(CAPACITIES),
        "separation_store_n": SEP_N, "nll_tau": NLL_TAU, "k3_iters": K3_ITERS,
        "attractor_iters": T_ATTR, "hopping_iters": T_HOP, "conv_tol": CONV_TOL,
        "noise_stream_tag": TAG_NOISE,
        "geometries": [{"name": g, "d": int(psc.CONDITIONS[g]["d"]),
                        "k": int(psc.CONDITIONS[g]["k"]),
                        "role": ("primary" if g == PRIMARY_GEOM else "secondary")}
                       for g in GEOMS],
        "primary_geometry": PRIMARY_GEOM,
        "readouts": {r: {"label": LABELS[r]} for r in ALL_READOUTS},
        "primary_readouts": list(READOUTS),
        "control_readout": "hopping",
        "high_interference_conditions": [dict(h) for h in HIGH_CONDS],
        "operating_point": {"rho": OPE_RHO, "cue_mask": OPE_MASK, "cue_noise": OPE_NOISE,
                            "capacity": OPE_N, "geometry": PRIMARY_GEOM},
        "capacity_threshold": CAPACITY_THRESHOLD,
        "boot_seed": BOOT_SEED, "n_boot": N_BOOT, "nll_boot_seed": NLL_BOOT_SEED,
        "accounting": {g: accounting(g, OPE_N) for g in GEOMS},
    }

    return {
        "schema": "pattern_separation_completion_e2d_results_v1",
        "card": CARD,
        "created": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "evidence_class": ("PRE_REGISTERED_SYNTHETIC_TESTBED (deterministic seeds, CPU, no "
                           "training; 5 worlds; read-only E2 generator/geometry)"),
        "module_sha256": module_sha,
        "config_sha256": config_sha,
        "protocol_sha256": protocol_sha,
        "constants": constants,
        "separation": sep,
        "high_condition_summary": high_summary,
        "high_condition_contrasts": contrasts,
        "nll_contrasts": nll_contrasts,
        "secondary_f2_op": f2,
        "iteration_diagnostics": iter_diag,
        "controls": ctrl_geo,
        "capacity_curve": grid,
        "hopping_capacity_curve": hop_grid,
        "capacity_summary": cap_summary,
        "post_hoc_diagnostic": post_hoc,
        "verdict": {
            "verdict": verification,
            "primary_geometry": PRIMARY_GEOM,
            "win_rule": ("attr beats one-shot AND K=3 cleanup (cleared: diff>0, task CI and "
                         "world-cluster CI exclude 0, Holm p<0.05 within condition, m=3) in >=1 "
                         "pre-registered high-interference condition"),
            "primary_wins": win_details,
            "inhibition_contributes": inhibition_contributes,
            "primary_condition_diagnostics": diag[PRIMARY_GEOM],
            "secondary_geometry_wins": secondary_geom_wins,
            "port": port,
            "proposal_2l": proposal,
            "regime_notes": regime,
            "post_hoc_note": ("post-hoc centered sparse Hopfield diagnostic "
                              "(`e2d-hopping-centered`) is exploratory and NOT part of the "
                              "pre-registered verdict, F1/F2 contrasts, or win rule"),
        },
        "timing": {"grid_seconds": raw_res["seconds"], "cells": raw_res["cells"],
                   "probes": raw_res["probes"], "device": "cpu"},
    }


def run_all(geoms=GEOMS, worlds=WORLDS, progress=print) -> dict:
    t0 = time.time()
    if progress:
        progress(f"E2d grid: {len(geoms)} geometries x {worlds} worlds x {len(RHOS)} rho x "
                 f"{len(CUE_LEVELS)} cue levels x {len(CAPACITIES)} capacities")
    raw_res = run_grid(geoms, worlds, progress=progress)
    if progress:
        progress(f"controls ({time.time() - t0:.1f}s)")
    ctrl = run_controls(geoms, worlds)
    res = aggregate(raw_res, ctrl, _sha(Path(__file__).resolve()), _sha(CONFIG_PATH),
                    _sha(PROTOCOL_PATH))
    res["timing"]["total_seconds"] = round(time.time() - t0, 3)
    if progress:
        progress(f"done in {res['timing']['total_seconds']}s "
                 f"(verdict {res['verdict']['verdict']}, {res['verdict']['port']})")
    return res


# --------------------------------------------------------------------- markdown
def _pct(x):
    return f"{100.0 * float(x):.1f}%"


def render_md(res: dict) -> str:
    v = res["verdict"]
    c = res["constants"]
    L = []
    A = L.append
    A(f"# E2d — Attractor-style pattern completion vs one-shot and K=3 cleanup results "
      f"(card `{res['card']}`)")
    A("")
    A(f"_created {res['created']} · {res['evidence_class']} · seeds: master {c['seed']}, "
      f"{c['worlds']} worlds · device {res['timing']['device']} · "
      f"module sha `{res['module_sha256'][:12]}` · config sha `{res['config_sha256'][:12]}` · "
      f"protocol sha `{res['protocol_sha256'][:12]}`_")
    A("")
    A("Pre-registered in `pattern_separation_completion_e2d_protocol.md` + "
      "`configs/pattern_separation_completion_e2d.json` before any run. Read-only E2 parent "
      "(`pattern_separation_completion.py`, results untouched); no text/dev/frozen-suite files "
      "read; no training; codes are fixed random E2 projections; no readout has trainable "
      "parameters; local CPU only (no rent, no push, no subagents).")
    A("")

    # verdict
    A("## Verdict")
    A("")
    A(f"- **verdict**: `{v['verdict']}`")
    A(f"- primary geometry: `{v['primary_geometry']}` (E2 winner); primary readout family = 4 "
      "(`e2d-oneshot`, `e2d-k3-cleanup`, `e2d-attractor-iter`, `e2d-attractor-iter-no-inhib`) "
      "+ 1 geometry-independent control (`e2d-hopping`)")
    if v["primary_wins"]:
        for w in v["primary_wins"]:
            A(f"- **win** in `{w['condition']}` (ρ={w['rho']}, mask={w['mask']}, "
              f"noise={w['noise']}, N={w['N']}): full-pattern exact " +
              ", ".join(f"`{LABELS[r]}` {_pct(w['full_pattern_exact'][r])}"
                        for r in ALL_READOUTS) +
              f" · attr−no_inhib cleared={w['attr_vs_no_inhib_cleared']} · "
              f"attr−hopping cleared={w['attr_vs_hopping_cleared']}")
        A(f"- lateral inhibition contributes (attr−no_inhib cleared in a winning condition): "
          f"**{v['inhibition_contributes']}**")
    else:
        A("- **no pre-registered high-interference condition satisfied the win rule** "
          "(attr must clear vs both one-shot and K=3 cleanup, Holm m=3, task+cluster CIs "
          "exclude 0) → honest negative; **no port to 6L/language, no 2L test proposed**")
    sw = v["secondary_geometry_wins"]
    if any(sw.values()):
        A(f"- secondary-geometry wins (diagnostic only, not the verdict): {sw}")
    A(f"- port: **`{v['port']}`** (no 6L port, no language port, no rental in this card)")
    rn = v.get("regime_notes", {})
    pgc = rn.get(v["primary_geometry"], {}).get("full_pattern_exact_mean_over_worlds", {})
    if pgc:
        A("- regime note (pre-registered grid, cue `m0.25_n0`, N=32, mean over worlds, diagnostic "
          "only — NOT part of the win rule): " +
          "; ".join(f"ρ={rk}: attr {_pct(pgc[rk]['attractor'])} vs oneshot "
                    f"{_pct(pgc[rk]['oneshot'])} / k3 {_pct(pgc[rk]['k3'])}" for rk in pgc))
    A("- the pre-registered naive ±1 Hopfield control (`e2d-hopping`) collapses to the all-(−1) "
      "state in 2 synchronous steps at every cell (sparse-pattern mean issue; see the post-hoc "
      "section) → a centered sparse Hopfield diagnostic (`e2d-hopping-centered`) is reported "
      "post-hoc only and is NOT in the verdict")
    A("")

    # readouts
    A("## Readouts (fixed, parameter-free)")
    A("")
    A("| key | label | definition |")
    A("|---|---|---|")
    A("| `oneshot` | `e2d-oneshot` | read-only E2 `raw`: `r = read_state(state, c0)` (normalized coincidence read) |")
    A(f"| `k3` | `e2d-k3-cleanup` | read-only E2 `completion_iter3`: `psc.completion_readout(geom, R, state, c0, iters={c['k3_iters']})` |")
    A(f"| `attractor` | `e2d-attractor-iter` | `s=cKᵀ; u=sK; c←WTA_k(u)/‖WTA_k(u)‖₂` (k = geometry k), T={c['attractor_iters']}, early stop sup-norm ≤ {c['conv_tol']:g}; `r=read_state(state,c_T)` |")
    A(f"| `attractor_no_inhib` | `e2d-attractor-iter-no-inhib` | same recurrence without WTA: `c←u/‖u‖₂`, T={c['attractor_iters']}; `r=read_state(state,c_T)` |")
    A(f"| `hopping` | `e2d-hopping` | classic ±1 Hopfield over raw patterns: ξ=2x−1, W=ξᵀξ (implicit), s₀=2·cue−1, h=W s, s←sign(h) (sign(0)=+1), T={c['hopping_iters']} synchronous; r=(s_T+1)/2 → decode |")
    A("")
    A("Stored state / parameter accounting (leading-order matmul FLOPs per probe; N=32):")
    A("")
    A("| geometry | d | k | stored K/V/S floats | attractor extra params | oneshot FLOPs | k3 FLOPs | attractor FLOPs | hopping factored / dense FLOPs |")
    A("|---|---|---|---|---|---|---|---|---|")
    for g in GEOMS:
        a = c["accounting"][g]
        fl = a["leading_flops_per_probe"]
        A(f"| `{g}` | {a['d']} | {a['k']} | {a['stored_key_floats']}+{a['stored_value_floats']}"
          f"+{a['e2_state_floats']} | {a['attractor_extra_params']} | "
          f"{fl['oneshot']:,} | {fl['k3']:,} | {fl['attractor']:,} | "
          f"{fl['hopping_factored']:,} / {fl['hopping_dense']:,} |")
    A("")
    A(f"Hopping stores ξ = N·D = {c['accounting'][PRIMARY_GEOM]['hopping_stored_floats_factored']:,} "
      f"floats factored (≡ dense W = D² = {c['accounting'][PRIMARY_GEOM]['hopping_dense_W_floats']:,} "
      "floats) and is **not** parameter/compute matched; reported honestly.")
    A("")

    # separation
    A(f"## Separation diagnostics (N={c['separation_store_n']} stored patterns, all 496 pairs; "
      "mean over 5 worlds; read-only E2 geometry)")
    A("")
    A("| geometry | ρ | input overlap | code cosine | support overlap | pigeonhole bound | margin vs ρ=0 | d′ vs ρ=0 |")
    A("|---|---|---|---|---|---|---|---|")
    for g in GEOMS:
        for rk in RHO_KEYS:
            e = res["separation"][g][rk]
            A(f"| `{g}` | {rk} | {e['input_overlap']['mean']:.3f} | "
              f"**{e['code_cos']['mean']:.3f}** ± {e['code_cos']['std']:.3f} | "
              f"{e['code_support_overlap']['mean']:.3f} | {e['pigeonhole_bound']:.3f} | "
              f"{e['separation_margin_vs_rho0']:+.3f} | {e['separation_dprime_vs_rho0']:+.2f} |")
    A("")

    # high conditions
    A("## Pre-registered high-interference conditions (all ρ=0.4)")
    A("")
    A("| id | role | mask | noise | N | probes |")
    A("|---|---|---|---|---|---|")
    for h in c["high_interference_conditions"]:
        A(f"| `{h['id']}` | {h.get('role', '')} | {h['mask']} | {h['noise']} | {h['N']} | "
          f"{5 * h['N']} |")
    A("")

    # per-geometry high condition tables + contrasts
    for g in GEOMS:
        A(f"### `{g}` — high-interference summaries and paired contrasts")
        A("")
        for h in c["high_interference_conditions"]:
            hid = h["id"]
            A(f"**`{hid}`** (mask {h['mask']}, noise {h['noise']}, N={h['N']}, n={5 * h['N']})")
            A("")
            A("| readout | top-1 | full-pattern exact | Wilson 95% | NLL | margin | conv frac | mean iters |")
            A("|---|---|---|---|---|---|---|---|")
            for r in ALL_READOUTS:
                e = res["high_condition_summary"][g][hid][r]
                cf = f"{e['conv_frac']:.3f}" if "conv_frac" in e else "—"
                mi = f"{e['mean_iters']:.2f}" if "mean_iters" in e else "—"
                A(f"| `{LABELS[r]}` | {_pct(e['top1'])} | **{_pct(e['full_pattern_exact'])}** "
                  f"| [{e['wilson_full'][0]:.3f}, {e['wilson_full'][1]:.3f}] | {e['nll']:.3f} "
                  f"| {e['margin']:.3f} | {cf} | {mi} |")
            A("")
            A("| contrast (attr − ref) | attr | ref | diff pp | task CI pp | world-cluster CI pp | McNemar p | Holm p | cleared |")
            A("|---|---|---|---|---|---|---|---|---|")
            for rec in res["high_condition_contrasts"][g][hid]:
                t = rec["test"]
                ref = rec["ref"]
                A(f"| attractor − {LABELS[ref]} | {_pct(t['a_acc'])} | {_pct(t['b_acc'])} | "
                  f"{t['diff_pp']:+.2f} | {t['task_bootstrap_ci_pp']} | "
                  f"{t['cluster_bootstrap_pooled_ci_pp']} | {t['mcnemar_exact_p']:.3g} | "
                  f"{rec['holm_p']:.3g} | **{rec['cleared']}** |")
            A("")

    # NLL contrasts primary geometry
    A(f"## NLL contrasts (paired mean difference attr − ref; negative = attractor better; "
      f"primary geometry `{PRIMARY_GEOM}`)")
    A("")
    A("| condition | ref | diff | item CI | world-cluster CI |")
    A("|---|---|---|---|---|")
    for h in c["high_interference_conditions"]:
        hid = h["id"]
        for e in res["nll_contrasts"][PRIMARY_GEOM][hid]:
            A(f"| `{hid}` | {LABELS[e['ref']]} | {e['diff']:+.3f} | {e['item_bootstrap_ci']} | "
              f"{e['cluster_bootstrap_ci']} |")
    A("")

    # F2 at OP
    A(f"## Secondary family F2 at operating point (primary geometry `{PRIMARY_GEOM}`, Holm m=2)")
    A("")
    A("| contrast | contrast acc | oneshot acc | diff pp | task CI pp | world-cluster CI pp | McNemar p | Holm p | cleared |")
    A("|---|---|---|---|---|---|---|---|---|")
    for rec in res["secondary_f2_op"]:
        t = rec["test"]
        A(f"| {rec['contrast']} | {_pct(t['a_acc'])} | {_pct(t['b_acc'])} | "
          f"{t['diff_pp']:+.2f} | {t['task_bootstrap_ci_pp']} | "
          f"{t['cluster_bootstrap_pooled_ci_pp']} | {t['mcnemar_exact_p']:.3g} | "
          f"{rec['holm_p']:.3g} | **{rec['cleared']}** |")
    A("")

    # iteration diagnostics
    A("## Iteration / convergence diagnostics at high-interference conditions")
    A("")
    A(f"Per-iteration full-pattern exact (t=1..{T_ATTR}):")
    A("")
    for g in GEOMS:
        A(f"### `{g}`")
        A("")
        A("| condition | readout | " + " | ".join(f"t={t}" for t in range(1, T_ATTR + 1)) + " |")
        A("|---|---|" + "---|" * T_ATTR)
        for h in c["high_interference_conditions"]:
            hid = h["id"]
            cv = res["iteration_diagnostics"][g][hid]["iter_curve_full_pattern_exact"]
            for r in ("attractor", "attractor_no_inhib", "hopping"):
                A(f"| `{hid}` | `{LABELS[r]}` | " +
                  " | ".join(f"{100.0 * x:.1f}%" for x in cv[r]["full"]) + " |")
        A("")
        A("Attractor fixed-point diagnostics (mean over probes/worlds; `support_eq_any` = "
          "fixed-point support equals some stored key's support):")
        A("")
        A("| condition | conv frac attr | mean iters attr | conv frac no-inhib | mean iters no-inhib | conv frac hop | mean iters hop | key_top1 | support_eq_true | support_eq_any | mean self-overlap |")
        A("|---|---|---|---|---|---|---|---|---|---|---|")
        for h in c["high_interference_conditions"]:
            hid = h["id"]
            hs = res["high_condition_summary"][g][hid]
            ad = res["iteration_diagnostics"][g][hid]["attractor_diag"]
            A(f"| `{hid}` | {hs['attractor'].get('conv_frac', 0):.3f} | "
              f"{hs['attractor'].get('mean_iters', 0):.2f} | "
              f"{hs['attractor_no_inhib'].get('conv_frac', 0):.3f} | "
              f"{hs['attractor_no_inhib'].get('mean_iters', 0):.2f} | "
              f"{hs['hopping'].get('conv_frac', 0):.3f} | "
              f"{hs['hopping'].get('mean_iters', 0):.2f} | "
              f"{ad['key_top1']:.3f} | {ad['support_eq_true']:.3f} | "
              f"{ad['support_eq_any']:.3f} | {ad['mean_self_overlap']:.3f} |")
        A("")

    # controls
    A("## Controls at the operating point (H0; mean over worlds and probes)")
    A("")
    A("| geometry | control | readout | top-1 | full-pattern exact | NLL |")
    A("|---|---|---|---|---|---|")
    for g in GEOMS:
        for cn in ("shuffled_cue", "wrong_memory", "no_memory"):
            for r in ALL_READOUTS:
                e = res["controls"][g][cn][r]
                A(f"| `{g}` | {cn} | `{LABELS[r]}` | {_pct(e['top1'])} | {_pct(e['full'])} | "
                  f"{e['nll']:.3f} |")
    A("")

    # capacity summary and curves
    A("## Capacity summary at ρ=0.4 (full-pattern exact ≥ 0.5 → capacity_50; mean over 5 worlds)")
    A("")
    A("| geometry | cue level | readout | capacity_50 | full exact by N (" +
      ", ".join(str(N) for N in c["capacities"]) + ") |")
    A("|---|---|---|---|---|")
    for g in GEOMS:
        for ck in c["cue_levels"]:
            for r in ALL_READOUTS:
                e = res["capacity_summary"][g][ck][r]
                A(f"| `{g}` | `{ck}` | `{LABELS[r]}` | {e['capacity_50']} | " +
                  " ".join(f"{x:.2f}" for x in e["full_by_N"]) + " |")
    A("")

    A("## Capacity curves — full grid (mean full-pattern exact over 5 worlds)")
    A("")
    for g in GEOMS:
        A(f"### `{g}`")
        A("")
        hdr = " | ".join(f"N={N}" for N in c["capacities"])
        A(f"| ρ | cue | readout | {hdr} |")
        A("|---|---|---|" + "---|" * len(c["capacities"]))
        for rk in RHO_KEYS:
            for ck in c["cue_levels"]:
                for r in ALL_READOUTS:
                    cells = []
                    for N in c["capacities"]:
                        if r == "hopping":
                            d = res["hopping_capacity_curve"][rk][ck][str(N)]["hopping"]
                        else:
                            d = res["capacity_curve"][g][rk][ck][str(N)][r]
                        cells.append(f"{d['full']:.3f}")
                    A(f"| {rk} | `{ck}` | `{LABELS[r]}` | " + " | ".join(cells) + " |")
        A("")

    # proposal / limitations / cost
    if res["verdict"]["proposal_2l"] is not None:
        p = res["verdict"]["proposal_2l"]
        A("## Proposed later 2L test (conditional on ATTRACTOR_WINS; not run here)")
        A("")
        A(f"- status: `{p['status']}` · scope: {p['scope']}")
        A(f"- sketch: {p['sketch']}")
        A("")
    else:
        A("## No port / no 2L proposal (honest negative)")
        A("")
        A("The attractor readout did not beat one-shot AND K=3 cleanup in any pre-registered "
          "high-interference condition on the primary geometry. Per the pre-registered "
          "falsification rule this is recorded as a negative result; no 6L/language port and "
          "no 2L test are proposed.")
        A("")

    # regime note table (pre-registered grid; diagnostic only)
    A("## Regime note (pre-registered grid; cue `m0.25_n0`, N=32; mean over 5 worlds; diagnostic)")
    A("")
    A("| geometry | ρ | " + " | ".join(f"`{LABELS[r]}`" for r in ALL_READOUTS) + " |")
    A("|---|---|" + "---|" * len(ALL_READOUTS))
    for g in GEOMS:
        for rk in RHO_KEYS:
            cells = v["regime_notes"][g]["full_pattern_exact_mean_over_worlds"][rk]
            A(f"| `{g}` | {rk} | " + " | ".join(f"{_pct(cells[r])}" for r in ALL_READOUTS) + " |")
    A("")
    A("The WTA attractor works at low interference (ρ=0: 100.0% full-pattern exact at N=32 for "
      "`sparse_highd_512_16`) but collapses at ρ≥0.2; all pre-registered high-interference "
      "conditions are at ρ=0.4, so this is diagnostic only and not a win.")
    A("")

    # post-hoc diagnostic (NOT pre-registered)
    ph_ = res.get("post_hoc_diagnostic")
    if ph_:
        A("## Post-hoc diagnostic (NOT pre-registered): centered covariance sparse Hopfield "
          "control (`e2d-hopping-centered`)")
        A("")
        A(f"- status: `{ph_['status']}`")
        A(f"- note: {ph_['note']}")
        A(f"- definition: {ph_['definition']}")
        A("")
        A("| condition | top-1 | full-pattern exact | Wilson 95% | NLL | margin | conv frac | mean iters |")
        A("|---|---|---|---|---|---|---|---|")
        for h in c["high_interference_conditions"]:
            hid = h["id"]
            e = ph_["high_condition_summary"][hid]
            A(f"| `{hid}` | {_pct(e['top1'])} | **{_pct(e['full_pattern_exact'])}** "
              f"| [{e['wilson_full'][0]:.3f}, {e['wilson_full'][1]:.3f}] | {e['nll']:.3f} "
              f"| {e['margin']:.3f} | {e['conv_frac']:.3f} | {e['mean_iters']:.2f} |")
        A("")
        A("Post-hoc paired contrasts (Holm m=3 within geometry×condition; cleared = diff>0, both "
          "CIs exclude 0, Holm p<0.05 — exploratory only):")
        A("")
        A("| geometry | condition | contrast | a | b | diff pp | task CI pp | world-cluster CI pp | McNemar p | Holm p | cleared |")
        A("|---|---|---|---|---|---|---|---|---|---|---|")
        for g in GEOMS:
            for h in c["high_interference_conditions"]:
                hid = h["id"]
                for rec in ph_["contrasts"][g][hid]:
                    t = rec["test"]
                    A(f"| `{g}` | `{hid}` | {rec['contrast']} | {_pct(t['a_acc'])} | "
                      f"{_pct(t['b_acc'])} | {t['diff_pp']:+.2f} | {t['task_bootstrap_ci_pp']} | "
                      f"{t['cluster_bootstrap_pooled_ci_pp']} | {t['mcnemar_exact_p']:.3g} | "
                      f"{rec['holm_p']:.3g} | {rec['cleared']} |")
        A("")
        A("Post-hoc centered-Hopfield controls at H0 (mean over worlds and probes):")
        A("")
        A("| geometry | control | top-1 | full-pattern exact | NLL |")
        A("|---|---|---|---|---|")
        for g in GEOMS:
            for cn in ("shuffled_cue", "wrong_memory", "no_memory"):
                e = ph_["controls"][g][cn]
                A(f"| `{g}` | {cn} | {_pct(e['top1'])} | {_pct(e['full'])} | {e['nll']:.3f} |")
        A("")
        A("Post-hoc centered-Hopfield capacity (full-pattern exact; ρ ∈ {0, 0.2, 0.4}; mean over "
          "5 worlds):")
        A("")
        hdr = " | ".join(f"N={N}" for N in c["capacities"])
        A(f"| ρ | cue | {hdr} |")
        A("|---|---|" + "---|" * len(c["capacities"]))
        for rk in [x for x in ("0", "0.2", "0.4") if x in ph_["capacity_curve"]]:
            for ck in c["cue_levels"]:
                cells = [f"{ph_['capacity_curve'][rk][ck][str(N)]['hopping_centered']['full']:.3f}"
                         for N in c["capacities"]]
                A(f"| {rk} | `{ck}` | " + " | ".join(cells) + " |")
        A("")

    A("## Limitations / non-goals")
    A("")
    A("- Synthetic binary patterns; fixed random projections (no training); auto-associative "
      "values; top-a decode with known active count; 5 worlds (world-cluster CIs fragile); readouts "
      "parameter-free, deterministic, fixed before the run; no tuning on test.")
    A("- Attractor operates in the code space of stored keys (E2 geometry); ±1 Hopfield control "
      "operates on raw stored patterns and is not parameter/compute matched. The pre-registered "
      "naive ±1 Hopfield is degenerate on sparse 32-of-1024 patterns (all-−1 fixed point); the "
      "post-hoc centered sparse Hopfield is exploratory and not part of the verdict.")
    A("- Local CPU only; no text/dev/frozen-suite files read; no rent, no push, no subagents, no "
      "6L/8k work, no docs/website edits.")
    A("- Read-only note: E2's `capacity_curve` grid cells hold the last world's value (E2's "
      "run_grid overwrote each cell per world); E2d aggregates the mean over all 5 worlds. E2's "
      "pooled operating-point/contrast tables are unaffected; E2 files/results were not modified.")
    A("")
    t = res["timing"]
    A("## Cost / timing (CPU)")
    A("")
    A(f"- total {t['total_seconds']} s; grid {t['grid_seconds']['total']} s "
      f"(state build {t['grid_seconds']['build']} s, reads {t['grid_seconds']['read']} s); "
      f"{t['cells']} geometry-cells, {t['probes']} geometry-probes (+ shared hopping cells); "
      "device CPU (no GPU used).")
    A("")
    return "\n".join(L) + "\n"


# --------------------------------------------------------------------- CLI
def selftest_cmd(args):
    t0 = time.time()
    ri = psc.RHOS.index(OPE_RHO)
    mi = psc.CUE_MASKS.index(OPE_MASK)
    ni = CUE_NOISES.index(OPE_NOISE)
    N = OPE_N
    raw = psc.make_store(0, ri)[:N]
    cue_raw = make_noisy_cues(0, ri, mi, ni, raw)
    V = raw[:N]
    for g in GEOMS:
        R = psc.make_projection(g, 0)
        K = psc.encode_keys(g, R, raw)
        cue = psc.encode_keys(g, R, cue_raw)
        st = psc.build_state(g, K, V)
        ev = eval_geom_cell(g, R, K, V, st, cue, int(psc.CONDITIONS[g]["k"]), detail=False)
        print(g, {k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in ev["summary"].items()})
    hop = eval_hop_cell(raw, cue_raw, detail=False)
    print("hopping", offer_round(hop["summary"]["hopping"]))
    print(f"selftest {time.time() - t0:.2f}s")


def offer_round(d):
    return {k: round(float(v), 4) for k, v in d.items()}


def run_cmd(args):
    res = run_all(progress=lambda s: print(s, flush=True))
    out_json = Path(args.out_json) if args.out_json else OUT_JSON
    out_md = Path(args.out_md) if args.out_md else OUT_MD
    out_json.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    out_md.write_text(render_md(res), encoding="utf-8")
    print(f"wrote {out_json} ({out_json.stat().st_size} bytes)")
    print(f"wrote {out_md} ({out_md.stat().st_size} bytes)")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--out-json", default=None)
    p.add_argument("--out-md", default=None)
    p.set_defaults(fn=run_cmd)
    p = sub.add_parser("selftest")
    p.set_defaults(fn=selftest_cmd)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
