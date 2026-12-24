"""pattern_separation_completion.py — E2 pattern separation / completion testbed (card t_dfc29030).

Synthetic, deterministic, CPU-only associative-memory testbed for the E2 question in
`neuroscience_memory_review.md`: do the parent bio plastic pathway's k-WTA(32/64) key
codes separate overlapping stored contexts and complete stored patterns from partial
cues; do sparser / higher-dimensional decorrelated codes and an iterative completion
readout fix it?

Pre-registered in `pattern_separation_completion_protocol.md` and
`configs/pattern_separation_completion.json` BEFORE any run. No text / dev / frozen-suite
/ task files are read. No training happens here: all projections are fixed random.

Subcommands
  run        run the full pre-registered synthetic grid -> results json/md
  selftest   tiny sanity run (1 world, small grid) printing a few numbers

Key concepts (see protocol for the full pre-registration)
  stored raw patterns   binary 0/1, D_RAW=1024 dims, A_RAW=32 active (3.125%)
  overlap rungs         rho in {0, 0.1, 0.2, 0.4}: shared core of round(rho*32) active dims
  encoder / code        fixed random projection -> (softplus -> top-k -> L2 norm) [bio k-WTA]
                        or L2-normalized dense signed [dense]; keys are never trained
  memory                Hebbian S = sum_i v_i k_i^T (normalized coincidence read for
                        non-negative sparse keys, plain S c for signed dense) or
                        generic Delta rule S <- S + eta (v_i - S k_i) k_i^T
  cue                   mask round(m*32) of the probed item's active raw dims (eval stream)
  readouts              raw linear state read; completion_iter3: 3x (top-a binarize ->
                        re-encode with the same encoder -> re-read), no dictionary lookup
  decode                top-1 = argmax_i cos(r, v_i); full-pattern exact = top-a support
                        equals the stored support; NLL = -log softmax(tau cos)_j, tau=10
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

import stats_conventions as sc  # noqa: E402

CARD = "t_dfc29030"
SEED = 20261224
D_RAW = 1024
A_RAW = 32
RHOS = (0.0, 0.1, 0.2, 0.4)
CUE_MASKS = (0.0, 0.25, 0.5)
CAPACITIES = (8, 16, 32, 64, 128, 256)
N_MAX = 256
WORLDS = 5
K_ITERS = 3
NLL_TAU = 10.0
OPE_RHO = 0.4
OPE_MASK = 0.25
OPE_N = 32
SEP_N = 32
PROJ_ZSTD = 0.4
EPS = 1e-8
LAM_F = 0.9
LAM_S = 0.99
MIN_SEP_REDUCTION = 0.20
CURRENT_OVERLAP_FLAG = 0.30
BOOT_SEED = 2026
N_BOOT = 4000

CONFIG_PATH = ROOT / "configs" / "pattern_separation_completion.json"
OUT_JSON = ROOT / "pattern_separation_completion_results.json"
OUT_MD = ROOT / "pattern_separation_completion_results.md"

# Ordered: role, encoder kind, dim d, active k, projection type, read rule.
CONDITIONS = {
    "current_kwta64": dict(role="condition", kind="bio_kwta", d=64, k=32,
                           proj="gaussian", read="norm"),
    "sparse_highd_256_16": dict(role="condition", kind="bio_kwta", d=256, k=16,
                                proj="gaussian", read="norm"),
    "sparse_highd_512_16": dict(role="condition", kind="bio_kwta", d=512, k=16,
                                proj="gaussian", read="norm"),
    "generic_delta": dict(role="condition", kind="dense_delta", d=64, k=None,
                          proj="gaussian", read="linear", eta=1.0),
    "random_projection_dense64": dict(role="control", kind="dense_hebb", d=64, k=None,
                                      proj="gaussian", read="linear"),
    "orthogonal_sparse_256_16": dict(role="control", kind="bio_kwta", d=256, k=16,
                                     proj="semi_orthogonal", read="norm"),
    "random_codes_256_16": dict(role="control", kind="random_sparse", d=256, k=16,
                                proj="none", read="norm"),
}
PRIMARY = ("current_kwta64", "sparse_highd_256_16", "sparse_highd_512_16", "generic_delta")
CONTRASTS = ("sparse_highd_256_16", "sparse_highd_512_16", "generic_delta")
CONTROLS = ("random_projection_dense64", "orthogonal_sparse_256_16", "random_codes_256_16")
READOUT_CONTROLS = ("shuffled_cue", "wrong_memory", "no_memory")
COND_NAMES = tuple(CONDITIONS)
RHO_KEYS = tuple(f"{r:g}" for r in RHOS)
MASK_KEYS = tuple(f"{m:g}" for m in CUE_MASKS)


# --------------------------------------------------------------------- seeds / streams
def stream(*seed_ints) -> np.random.Generator:
    """Deterministic Generator from a SeedSequence of ints (master seed 20261224)."""
    return np.random.default_rng(np.random.SeedSequence([int(s) for s in seed_ints]))


def _cond_index(name: str) -> int:
    return list(CONDITIONS).index(name)


def _stream_tag(tag: str) -> int:
    return {"store": 1, "cue": 2, "shuffled": 3, "encoder": 4, "rc_store": 5,
            "rc_cue": 6, "rc_shuffled": 7, "geom_store": 9, "geom_cue": 10}[tag]


# --------------------------------------------------------------------- pattern sets
def make_store(world: int, rho_idx: int, n_max: int = N_MAX) -> np.ndarray:
    """Stored raw patterns (n_max, D_RAW) binary, overlap rung rho_idx, shared core."""
    rho = RHOS[rho_idx]
    rng = stream(SEED, _stream_tag("store"), world, rho_idx)
    c = int(round(rho * A_RAW))
    raw = np.zeros((n_max, D_RAW), dtype=np.float32)
    core = np.sort(rng.choice(D_RAW, size=c, replace=False)) if c > 0 else np.zeros(0, np.int64)
    pool = np.setdiff1d(np.arange(D_RAW), core)
    seen = set()
    for i in range(n_max):
        pick = rng.choice(pool, size=A_RAW - c, replace=False)
        supp = tuple(sorted(np.concatenate([core, pick]).astype(int).tolist()))
        if supp in seen:  # pragma: no cover - probability ~ 0
            raise RuntimeError("duplicate stored support")
        seen.add(supp)
        raw[i, list(supp)] = 1.0
    return raw


def make_cues(world: int, rho_idx: int, mask_idx: int, raw: np.ndarray) -> np.ndarray:
    """Partial cue: mask round(m*A_RAW) of each probed pattern's active dims (eval stream)."""
    m = CUE_MASKS[mask_idx]
    rng = stream(SEED, _stream_tag("cue"), world, rho_idx, mask_idx)
    cues = raw.copy()
    drop = int(round(m * A_RAW))
    for i in range(len(raw)):
        if drop == 0:
            continue
        act = np.flatnonzero(raw[i] > 0.5)
        sel = rng.choice(act, size=drop, replace=False)
        cues[i, sel] = 0.0
    return cues


def make_shuffled_raw(world: int, rho_idx: int, n_max: int = N_MAX) -> np.ndarray:
    """Random raw patterns not in the store (eval stream) for the shuffled-cue control."""
    rng = stream(SEED, _stream_tag("shuffled"), world, rho_idx)
    raw = np.zeros((n_max, D_RAW), dtype=np.float32)
    for i in range(n_max):
        idx = rng.choice(D_RAW, size=A_RAW, replace=False)
        raw[i, idx] = 1.0
    return raw


def _assert_disjoint(a: np.ndarray, b: np.ndarray) -> None:
    sa = {tuple(np.flatnonzero(r > 0.5).tolist()) for r in a}
    sb = {tuple(np.flatnonzero(r > 0.5).tolist()) for r in b}
    if sa & sb:
        raise RuntimeError("shuffled pattern collides with a stored pattern")


# --------------------------------------------------------------------- projections / encoders
def make_projection(name: str, world: int):
    """Fixed random projection R (d, D_RAW) for (condition, world); None for random_codes."""
    spec = CONDITIONS[name]
    if spec["proj"] == "none":
        return None
    rng = stream(SEED, _stream_tag("encoder"), world, _cond_index(name))
    d, D = spec["d"], D_RAW
    if spec["proj"] == "gaussian":
        R = rng.standard_normal((d, D)) * (PROJ_ZSTD / math.sqrt(A_RAW))
    elif spec["proj"] == "semi_orthogonal":
        B = rng.standard_normal((D, d))
        Q, _ = np.linalg.qr(B)
        R = Q.T * (PROJ_ZSTD / math.sqrt(A_RAW / D_RAW))
    else:
        raise ValueError(f"unknown proj {spec['proj']}")
    return np.ascontiguousarray(R, dtype=np.float32)


def softplus_np(z: np.ndarray) -> np.ndarray:
    return np.log1p(np.exp(-np.abs(z))) + np.maximum(z, 0.0)


def topk_mask(scores: np.ndarray, k: int) -> np.ndarray:
    """Boolean (n, d) mask of the k largest entries per row."""
    idx = np.argpartition(scores, -k, axis=1)[:, -k:]
    out = np.zeros(scores.shape, dtype=bool)
    np.put_along_axis(out, idx, True, axis=1)
    return out


def encode_keys(name: str, R: np.ndarray, raw: np.ndarray) -> np.ndarray:
    """Encode raw patterns -> keys (n, d) with the condition's fixed ops (no training).

    bio_kwta       z = raw R^T -> softplus -> top-k -> L2 normalize (parent FastWeightLayer
                   bio key ops, LayerNorm omitted, see protocol)
    dense_*        z = raw R^T -> L2 normalize (signed dense)
    """
    spec = CONDITIONS[name]
    raw = np.asarray(raw, dtype=np.float32)
    z = raw @ R.T
    if spec["kind"] == "bio_kwta":
        kk = softplus_np(z)
        mask = topk_mask(kk, int(spec["k"]))
        kk = kk * mask
        nrm = np.linalg.norm(kk, axis=1, keepdims=True)
        return (kk / np.maximum(nrm, 1e-6)).astype(np.float32)
    if spec["kind"] in ("dense_hebb", "dense_delta"):
        nrm = np.linalg.norm(z, axis=1, keepdims=True)
        return (z / np.maximum(nrm, 1e-6)).astype(np.float32)
    raise ValueError(f"encode_keys not defined for kind {spec['kind']}")


def make_random_codes(world: int, rho_idx: int, name: str, tag: str, n_max: int = N_MAX):
    """Random k-of-d binary unit-norm codes independent of any input (floor control)."""
    spec = CONDITIONS[name]
    rng = stream(SEED, _stream_tag(tag), world, rho_idx)
    codes = np.zeros((n_max, spec["d"]), dtype=np.float32)
    for i in range(n_max):
        idx = rng.choice(spec["d"], size=int(spec["k"]), replace=False)
        codes[i, idx] = 1.0
    codes /= np.sqrt(float(spec["k"]))
    return codes


# --------------------------------------------------------------------- memory / readout
def build_state(name: str, keys: np.ndarray, values: np.ndarray, zero: bool = False) -> dict:
    """Fast-weight associative state over the N stored items (fixed order 0..N-1)."""
    spec = CONDITIONS[name]
    K = np.asarray(keys, dtype=np.float32)
    V = np.asarray(values, dtype=np.float32)
    if zero:
        return {"name": name, "read": spec["read"], "K": K, "V": V,
                "S": np.zeros((D_RAW, spec["d"]), np.float32), "zero": True}
    if spec["kind"] == "dense_delta":
        eta = float(spec.get("eta", 1.0))
        S = np.zeros((D_RAW, spec["d"]), np.float32)
        for i in range(len(K)):
            k = K[i]
            S += eta * np.outer(V[i] - S @ k, k)
        return {"name": name, "read": spec["read"], "K": K, "V": V, "S": S, "zero": False}
    return {"name": name, "read": spec["read"], "K": K, "V": V, "S": V.T @ K, "zero": False}


def read_state(state: dict, cues: np.ndarray) -> np.ndarray:
    """Raw linear state read (parent normalized coincidence read for nonneg sparse keys)."""
    cues = np.asarray(cues, dtype=np.float32)
    if state.get("zero"):
        return np.zeros((len(cues), D_RAW), dtype=np.float32)
    if state["read"] == "norm":
        scores = cues @ state["K"].T                    # (n, N) >= 0 for nonneg keys
        r = scores @ state["V"]
        r = r / (scores.sum(axis=1, keepdims=True) + EPS)
        return r.astype(np.float32)
    return (cues @ state["S"].T).astype(np.float32)     # signed dense / delta: plain S c


def dual_trace_read(state: dict, cues: np.ndarray, lam_f: float = LAM_F,
                    lam_s: float = LAM_S) -> np.ndarray:
    """Diagnostic: parent dual_trace_read weighting over storage order, zero state.

    r_f = sum_t 0.5 lam_f^(N-1-t) (c.k_t) v_t / sum_t 0.5 lam_f^(N-1-t) s_k(t), same for
    lam_s; returns r_f + r_s (each term is already half-weighted).
    """
    K, V = state["K"], state["V"]
    N = len(K)
    pos = np.arange(N)
    scores = cues @ K.T
    s_k = K.sum(axis=1)
    out = np.zeros((len(cues), D_RAW), dtype=np.float32)
    for lam in (lam_f, lam_s):
        w = 0.5 * (float(lam) ** (N - 1 - pos))
        den = float((w * s_k).sum()) + EPS
        out += ((scores * w) @ V / den).astype(np.float32)
    return out


def decode_metrics(r: np.ndarray, values: np.ndarray, a: int = A_RAW,
                   tau: float = NLL_TAU) -> dict:
    """top-1 item id, full-pattern exact, NLL of read vector r against stored values."""
    r = np.asarray(r, dtype=np.float32)
    v = np.asarray(values, dtype=np.float32)
    n, N = len(r), len(v)
    rn = r / np.maximum(np.linalg.norm(r, axis=1, keepdims=True), 1e-12)
    vn = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
    cos = rn @ vn.T
    true = np.arange(N)
    top1 = np.argmax(cos, axis=1)
    logits = tau * cos
    logits = logits - logits.max(axis=1, keepdims=True)
    lse = np.log(np.exp(logits).sum(axis=1))
    nll = -(logits[np.arange(n), true] - lse)
    idx = np.argpartition(r, -a, axis=1)[:, -a:]
    dec = np.zeros(r.shape, dtype=bool)
    np.put_along_axis(dec, idx, True, axis=1)
    full = np.all(dec == (v > 0.5), axis=1)
    return {"top1": (top1 == true).astype(np.float32), "full": full.astype(np.float32),
            "nll": nll.astype(np.float32), "top1_ids": top1.astype(np.int32)}


def completion_readout(name: str, R, state: dict, cues: np.ndarray, iters: int = K_ITERS,
                       a: int = A_RAW) -> np.ndarray:
    """K-iteration cleanup: top-a binarize -> re-encode with the same encoder -> re-read."""
    spec = CONDITIONS[name]
    if spec["kind"] == "random_sparse":
        raise ValueError("completion readout is not defined for random_codes")
    r = read_state(state, cues)
    for _ in range(int(iters)):
        idx = np.argpartition(r, -a, axis=1)[:, -a:]
        p = np.zeros(r.shape, dtype=np.float32)
        np.put_along_axis(p, idx, 1.0, axis=1)
        c = encode_keys(name, R, p)
        r = read_state(state, c)
    return r


# --------------------------------------------------------------------- separation / theory
def pair_vectors(mat: np.ndarray) -> np.ndarray:
    """Upper-triangle pairwise dot products of rows (i<j) as a 1-D vector."""
    n = len(mat)
    iu = np.triu_indices(n, k=1)
    return (mat @ mat.T)[iu].astype(np.float32)


def separation_stats(keys: np.ndarray, raw: np.ndarray, k, dense: bool) -> dict:
    """Pairwise code cosine / support overlap / input overlap vectors (i<j)."""
    k_n = keys / np.maximum(np.linalg.norm(keys, axis=1, keepdims=True), 1e-12)
    cos = pair_vectors(k_n)
    inp = pair_vectors(raw) / float(A_RAW)
    if dense or k is None:
        sup = np.full_like(cos, np.nan)
    else:
        supp = (keys > 0).astype(np.float32)
        inter = pair_vectors(supp)  # sum of supp_i*supp_j = |intersection|
        sup = (inter / float(k)).astype(np.float32)
    return {"cos": cos, "support": sup, "input": inp}


def pigeonhole_bound(N: int, k: int, d: int) -> float:
    """Lower bound on mean pairwise support overlap/k for ANY N k-subsets of d dims.

    Balanced loads m_j = Nk/d over d dims minimise sum_j C(m_j, 2); the resulting mean
    intersection per pair is >= k*(Nk/d - 1)/(N - 1) (clipped at 0). Holds for every
    encoder (learned or random); rho-independent -- it is a geometric floor of k-of-d codes.
    """
    if d <= 0 or k <= 0 or N <= 1:
        return 0.0
    return float(max(0.0, (N * k / d - 1.0) / (N - 1)))


def _q(v: np.ndarray):
    v = np.asarray(v, dtype=np.float64)
    if v.size == 0:
        return None
    return {"mean": round(float(v.mean()), 5), "std": round(float(v.std()), 5),
            "q05": round(float(np.quantile(v, 0.05)), 5),
            "q50": round(float(np.quantile(v, 0.50)), 5),
            "q95": round(float(np.quantile(v, 0.95)), 5)}


def paired_mean_diff_ci(a: np.ndarray, b: np.ndarray, clusters: np.ndarray,
                        n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict:
    """Paired mean difference a-b with item bootstrap and cluster bootstrap 95% CIs."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    d = a - b
    rng = np.random.default_rng(seed)
    n = len(d)
    ib = np.array([d[rng.integers(0, n, n)].mean() for _ in range(n_boot)])
    cl = np.unique(clusters)
    cb = []
    for _ in range(n_boot):
        pick = rng.choice(cl, size=len(cl), replace=True)
        m = np.concatenate([d[clusters == c] for c in pick])
        cb.append(m.mean())
    cb = np.asarray(cb)
    return {"diff": round(float(d.mean()), 5),
            "item_bootstrap_ci": [round(float(np.quantile(ib, .025)), 5),
                                  round(float(np.quantile(ib, .975)), 5)],
            "cluster_bootstrap_ci": [round(float(np.quantile(cb, .025)), 5),
                                     round(float(np.quantile(cb, .975)), 5)],
            "n_pairs": int(n), "n_clusters": int(len(cl))}


def _ci_excludes_zero(ci, positive=True) -> bool:
    lo, hi = float(ci[0]), float(ci[1])
    return (lo > 0.0) if positive else (hi < 0.0)


# --------------------------------------------------------------------- grid
def _empty_grid(names):
    return {n: {rk: {mk: {N: {"raw": None, "comp": None} for N in CAPACITIES}
                     for mk in MASK_KEYS} for rk in RHO_KEYS} for n in names}


def run_grid(names=COND_NAMES, worlds=WORLDS, progress=None) -> dict:
    """Full pre-registered grid: separation stats, capacity curves, operating-point probes."""
    t0 = time.time()
    ph = {"build": 0.0, "read": 0.0}
    n_cells = 0
    n_probes = 0
    sep_world = {n: {rk: {"cos": [], "support": [], "input": []} for rk in RHO_KEYS}
                 for n in names}
    grid = _empty_grid(names)
    op_rows = {n: {"id": [], "world": [], "has_comp": False,
                   "top1": [], "full": [], "nll": [],
                   "top1_raw": [], "full_raw": [], "nll_raw": []} for n in names}
    ri_ope = RHOS.index(OPE_RHO)
    mi_ope = CUE_MASKS.index(OPE_MASK)

    for world in range(worlds):
        proj = {n: make_projection(n, world) for n in names}
        for ri, rho in enumerate(RHOS):
            rk = f"{rho:g}"
            raw = make_store(world, ri)
            keys = {}
            for n in names:
                if CONDITIONS[n]["kind"] == "random_sparse":
                    keys[n] = make_random_codes(world, ri, n, "rc_store")
                else:
                    keys[n] = encode_keys(n, proj[n], raw)
            for n in names:
                spec = CONDITIONS[n]
                st = separation_stats(keys[n][:SEP_N], raw[:SEP_N], spec.get("k"),
                                      dense=(spec["kind"] != "bio_kwta"))
                for kk in ("cos", "support", "input"):
                    sep_world[n][rk][kk].append(st[kk])
            for mi, m in enumerate(CUE_MASKS):
                mk = f"{m:g}"
                cue_raw = make_cues(world, ri, mi, raw)
                cues = {}
                for n in names:
                    if CONDITIONS[n]["kind"] == "random_sparse":
                        cues[n] = make_random_codes(world, ri, n, "rc_cue")
                    else:
                        cues[n] = encode_keys(n, proj[n], cue_raw)
                for n in names:
                    spec = CONDITIONS[n]
                    for N in CAPACITIES:
                        if spec["kind"] == "random_sparse" and not (
                                ri == ri_ope and mi == mi_ope and N == OPE_N):
                            continue  # cue is input-independent -> operating point only
                        ta = time.time()
                        state = build_state(n, keys[n][:N], raw[:N])
                        ph["build"] += time.time() - ta
                        ta = time.time()
                        r_raw = read_state(state, cues[n][:N])
                        met_raw = decode_metrics(r_raw, raw[:N])
                        if spec["kind"] == "random_sparse":
                            r_comp = None
                            met_comp = None
                        else:
                            r_comp = completion_readout(n, proj[n], state, cues[n][:N])
                            met_comp = decode_metrics(r_comp, raw[:N])
                        ph["read"] += time.time() - ta
                        n_cells += 1
                        n_probes += N
                        cell = grid[n][rk][mk][N]
                        cell["raw"] = {"top1": round(float(met_raw["top1"].mean()), 5),
                                       "full": round(float(met_raw["full"].mean()), 5),
                                       "nll": round(float(met_raw["nll"].mean()), 5)}
                        if met_comp is not None:
                            cell["comp"] = {"top1": round(float(met_comp["top1"].mean()), 5),
                                            "full": round(float(met_comp["full"].mean()), 5),
                                            "nll": round(float(met_comp["nll"].mean()), 5)}
                        if ri == ri_ope and mi == mi_ope and N == OPE_N:
                            row = op_rows[n]
                            row["id"] += [f"w{world}i{i}" for i in range(N)]
                            row["world"] += [f"w{world}"] * N
                            row["top1_raw"] += met_raw["top1"].tolist()
                            row["full_raw"] += met_raw["full"].tolist()
                            row["nll_raw"] += met_raw["nll"].tolist()
                            if met_comp is not None:
                                row["has_comp"] = True
                                row["top1"] += met_comp["top1"].tolist()
                                row["full"] += met_comp["full"].tolist()
                                row["nll"] += met_comp["nll"].tolist()
        if progress:
            progress(f"  world {world + 1}/{worlds} done ({time.time() - t0:.1f}s)")
    return {"sep_world": sep_world, "grid": grid, "op_rows": op_rows,
            "cells": n_cells, "probes": n_probes,
            "seconds": {"total": round(time.time() - t0, 3),
                        "build": round(ph["build"], 3), "read": round(ph["read"], 3)}}


def run_controls(names=COND_NAMES, worlds=WORLDS) -> dict:
    """Readout controls at the operating point: shuffled cue, wrong memory, no memory."""
    ri, mi = RHOS.index(OPE_RHO), CUE_MASKS.index(OPE_MASK)
    N = OPE_N
    out = {n: {c: {"top1": [], "full": [], "nll": []} for c in READOUT_CONTROLS}
           for n in names}
    stores, projections, ckeys, states = {}, {}, {}, {}
    for world in range(worlds):
        raw = make_store(world, ri)
        cue_raw = make_cues(world, ri, mi, raw)
        raw_w = make_store((world + 1) % worlds, ri)
        cue_raw_w = make_cues((world + 1) % worlds, ri, mi, raw_w)
        shuf = make_shuffled_raw(world, ri)
        _assert_disjoint(shuf[:N], raw[:N])
        for n in names:
            spec = CONDITIONS[n]
            R = make_projection(n, world)
            R_w = make_projection(n, (world + 1) % worlds)
            if spec["kind"] == "random_sparse":
                K = make_random_codes(world, ri, n, "rc_store")[:N]
                K_w = make_random_codes((world + 1) % worlds, ri, n, "rc_store")[:N]
                cue = make_random_codes(world, ri, n, "rc_cue")[:N]
                cue_shuf = make_random_codes(world, ri, n, "rc_shuffled")[:N]
            else:
                K = encode_keys(n, R, raw[:N])
                K_w = encode_keys(n, R_w, raw_w[:N])
                cue = encode_keys(n, R, cue_raw[:N])
                cue_shuf = encode_keys(n, R, shuf[:N])
            st = build_state(n, K, raw[:N])
            st_wrong = build_state(n, K_w, raw_w[:N])
            st_zero = build_state(n, K, raw[:N], zero=True)
            for cname, stt, cq in (("shuffled_cue", st, cue_shuf),
                                   ("wrong_memory", st_wrong, cue),
                                   ("no_memory", st_zero, cue)):
                met = decode_metrics(read_state(stt, cq), raw[:N])
                out[n][cname]["top1"].append(float(met["top1"].mean()))
                out[n][cname]["full"].append(float(met["full"].mean()))
                out[n][cname]["nll"].append(float(met["nll"].mean()))
    return {n: {c: {k: round(float(np.mean(v)), 5) for k, v in d.items()}
                for c, d in cd.items()} for n, cd in out.items()}


def run_dual_trace(worlds=WORLDS) -> dict:
    """Diagnostic: parent dual-trace decay vs static read, full-pattern exact by quartile."""
    ri = RHOS.index(OPE_RHO)
    names = ("current_kwta64", "sparse_highd_256_16")
    out = {n: {"static_quartile": None, "dual_trace_quartile": None,
               "static_mean": None, "dual_trace_mean": None} for n in names}
    for n in names:
        stat = np.zeros((worlds, SEP_N), np.float32)
        dt = np.zeros((worlds, SEP_N), np.float32)
        for world in range(worlds):
            raw = make_store(world, ri)[:SEP_N]
            R = make_projection(n, world)
            K = encode_keys(n, R, raw)
            st = build_state(n, K, raw)
            met_s = decode_metrics(read_state(st, K), raw)
            met_d = decode_metrics(dual_trace_read(st, K), raw)
            stat[world] = met_s["full"]
            dt[world] = met_d["full"]
        out[n]["static_mean"] = round(float(stat.mean()), 5)
        out[n]["dual_trace_mean"] = round(float(dt.mean()), 5)
        # position quartiles of the 32-item store (oldest -> newest)
        q = np.arange(SEP_N) // (SEP_N // 4)
        out[n]["static_quartile"] = [round(float(stat[:, q == j].mean()), 5) for j in range(4)]
        out[n]["dual_trace_quartile"] = [round(float(dt[:, q == j].mean()), 5) for j in range(4)]
    return {"rho": OPE_RHO, "mask": 0.0, "N": SEP_N, "lam_f": LAM_F, "lam_s": LAM_S,
            "quartile_order": "Q1 oldest (positions 0-7) .. Q4 newest (24-31)",
            "result": out}


def _random_binary_codes(rng, n: int, d: int, k: int) -> np.ndarray:
    """Random k-of-d binary unit-norm codes (rows)."""
    codes = np.zeros((n, d), dtype=np.float32)
    for i in range(n):
        idx = rng.choice(d, size=int(k), replace=False)
        codes[i, idx] = 1.0
    return codes / math.sqrt(float(k))


def run_geometry(worlds=WORLDS) -> dict:
    """Diagnostic: pure k=16-of-d=256 code geometry (random codebook, masked code cue)."""
    d, k = 256, 16
    ri_list = [RHOS.index(0.0), RHOS.index(OPE_RHO)]
    out = {"d": d, "k": k, "note": "random codebook; cue = stored code with round(m*k) active dims masked",
           "op": {"rho": OPE_RHO, "mask": OPE_MASK, "N": OPE_N}, "grid": {}}
    for ri in ri_list:
        rk = f"{RHOS[ri]:g}"
        out["grid"][rk] = {}
        for mi, m in enumerate(CUE_MASKS):
            mk = f"{m:g}"
            out["grid"][rk][mk] = {str(N): {"raw": {"top1": 0.0}} for N in CAPACITIES}
            acc = {N: [] for N in CAPACITIES}
            for world in range(worlds):
                codes = _random_binary_codes(stream(SEED, _stream_tag("geom_store"), world, ri),
                                             N_MAX, d, k)
                raw = make_store(world, ri)
                rng = stream(SEED, _stream_tag("geom_cue"), world, ri, mi)
                cq = codes.copy()
                drop = int(round(m * k))
                for i in range(N_MAX):
                    if drop == 0:
                        continue
                    act = np.flatnonzero(cq[i] > 0)
                    sel = rng.choice(act, size=drop, replace=False)
                    cq[i, sel] = 0.0
                cq /= np.maximum(np.linalg.norm(cq, axis=1, keepdims=True), 1e-12)
                for N in CAPACITIES:
                    st = build_state("random_codes_256_16", codes[:N], raw[:N])
                    r = read_state(st, cq[:N])
                    met = decode_metrics(r, raw[:N])
                    acc[N].append(float(met["top1"].mean()))
            for N in CAPACITIES:
                out["grid"][rk][mk][str(N)] = {"raw": {"top1": round(float(np.mean(acc[N])), 5)}}
    return out


# --------------------------------------------------------------------- aggregation / verdict
def _mean_per_world(sep_world, n, rk, key):
    return np.array([float(v.mean()) for v in sep_world[n][rk][key]], dtype=np.float64)


def aggregate(raw_res: dict, ctrl: dict, dual: dict, geom: dict, module_sha: str,
              config_sha: str) -> dict:
    sw, grid, op_rows = raw_res["sep_world"], raw_res["grid"], raw_res["op_rows"]

    # ---- separation table
    sep = {}
    for n in COND_NAMES:
        spec = CONDITIONS[n]
        sep[n] = {}
        for ri, rho in enumerate(RHOS):
            rk = f"{rho:g}"
            d = {k: np.concatenate(sw[n][rk][k]) for k in ("cos", "support", "input")}
            e = {"code_cos": _q(d["cos"]), "input_overlap": _q(d["input"]),
                 "n_pairs": int(len(d["cos"]))}
            if spec["kind"] == "bio_kwta":
                e["code_support_overlap"] = _q(d["support"])
                e["pigeonhole_bound"] = round(pigeonhole_bound(SEP_N, int(spec["k"]),
                                                               int(spec["d"])), 5)
            sep[n][rk] = e
        c0 = np.concatenate(sw[n]["0"]["cos"])
        for ri, rho in enumerate(RHOS):
            rk = f"{rho:g}"
            c = np.concatenate(sw[n][rk]["cos"])
            e = sep[n][rk]
            e["separation_margin_vs_rho0"] = round(float(c.mean() - c0.mean()), 5)
            if rho > 0:
                pooled = math.sqrt(max(0.5 * (c.var() + c0.var()), 1e-12))
                e["separation_dprime_vs_rho0"] = round(float((c.mean() - c0.mean()) / pooled), 4)
            else:
                e["separation_dprime_vs_rho0"] = 0.0
    # world-level means for stats
    sep_wm = {n: {rk: {k: _mean_per_world(sw, n, rk, k) for k in ("cos", "support", "input")}
                  for rk in RHO_KEYS} for n in COND_NAMES}

    # ---- separation contrasts at rho=OPE (pair-level paired bootstrap clustered by world)
    sep_contrasts = []
    for n in CONTRASTS:
        for rk in (f"{OPE_RHO:g}", "0"):
            a = np.concatenate(sw["current_kwta64"][rk]["cos"])
            b = np.concatenate(sw[n][rk]["cos"])
            clusters = np.concatenate([np.full(len(v), w) for w, v in
                                       enumerate(sw["current_kwta64"][rk]["cos"])])
            st = paired_mean_diff_ci(a, b, clusters)
            red = float(a.mean() - b.mean())
            cleared = (_ci_excludes_zero(st["item_bootstrap_ci"], True)
                       and _ci_excludes_zero(st["cluster_bootstrap_ci"], True)
                       and red >= MIN_SEP_REDUCTION)
            sep_contrasts.append({"contrast": f"{n} vs current_kwta64", "rho": rk,
                                  "current_code_cos": round(float(a.mean()), 5),
                                  "contrast_code_cos": round(float(b.mean()), 5),
                                  "reduction": round(red, 5),
                                  "item_bootstrap_ci": st["item_bootstrap_ci"],
                                  "cluster_bootstrap_ci": st["cluster_bootstrap_ci"],
                                  "n_pairs": st["n_pairs"], "min_reduction": MIN_SEP_REDUCTION,
                                  "cleared": bool(cleared)})

    # ---- operating-point completion table + primary contrasts
    op = {}
    for n in COND_NAMES:
        r = op_rows[n]
        e = {}
        for lab, sfx in (("completion_iter3", ""), ("raw", "_raw")):
            if lab == "completion_iter3" and not r["has_comp"]:
                e[lab] = None
                continue
            full = np.array(r["full" + sfx]); top1 = np.array(r["top1" + sfx])
            nll = np.array(r["nll" + sfx])
            e[lab] = {"n": int(len(full)),
                      "top1": round(float(top1.mean()), 5),
                      "full_pattern_exact": round(float(full.mean()), 5),
                      "nll": round(float(nll.mean()), 5),
                      "wilson_full": [round(x, 4) for x in sc.wilson(int(full.sum()), len(full))]}
        op[n] = e

    def rows_of(name, field):
        r = op_rows[name]
        return {r["id"][i]: {"id": r["id"][i], "world": r["world"][i], "cluster": r["world"][i],
                             field: r[field][i]}
                for i in range(len(r["id"]))}

    comp_contrasts = []
    for field, label in (("full", "completion_iter3 full-pattern exact"),
                         ("top1", "completion_iter3 top-1"),
                         ("full_raw", "raw full-pattern exact"),
                         ("top1_raw", "raw top-1")):
        for n in CONTRASTS:
            a = rows_of(n, field); b = rows_of("current_kwta64", field)
            t = sc.paired_primary_test(a, b, field=field, cluster_key="cluster",
                                       n_boot=N_BOOT, seed=1234)
            comp_contrasts.append({"endpoint": label, "contrast": f"{n} - current_kwta64",
                                   "field": field, "test": t})
    # Holm over the 3 primary completion contrasts (m=3), per endpoint family
    for ep in ("completion_iter3 full-pattern exact", "completion_iter3 top-1",
               "raw full-pattern exact", "raw top-1"):
        fam = [c for c in comp_contrasts if c["endpoint"] == ep]
        ps = [c["test"]["mcnemar_exact_p"] for c in fam]
        adj = sc.holm(ps)
        for c, p in zip(fam, adj):
            t = c["test"]
            c["holm_p"] = round(float(p), 6)
            cleared = (t["diff_pp"] > 0 and _ci_excludes_zero(t["task_bootstrap_ci_pp"], True)
                       and _ci_excludes_zero(t["cluster_bootstrap_pooled_ci_pp"], True)
                       and p < 0.05)
            c["cleared"] = bool(cleared)

    # ---- NLL contrasts (continuous): paired mean diff CI
    nll_contrasts = []
    for field, label in (("nll", "completion_iter3 NLL"), ("nll_raw", "raw NLL")):
        for n in CONTRASTS:
            r = op_rows[n]; b = op_rows["current_kwta64"]
            c = paired_mean_diff_ci(np.array(r[field]), np.array(b[field]),
                                    np.array(r["world"]))
            nll_contrasts.append({"endpoint": label, "contrast": f"{n} - current_kwta64",
                                  **c})

    # ---- readout gain (completion vs raw) within each primary condition
    def rows_named(name, src_field, out_field="correct"):
        r = op_rows[name]
        return {r["id"][i]: {"id": r["id"][i], "world": r["world"][i], "cluster": r["world"][i],
                             out_field: r[src_field][i]}
                for i in range(len(r["id"]))}

    gain = []
    for n in PRIMARY:
        t = sc.paired_primary_test(rows_named(n, "full"), rows_named(n, "full_raw"),
                                   field="correct", cluster_key="cluster",
                                   n_boot=N_BOOT, seed=1234)
        gain.append({"condition": n, "endpoint": "full-pattern exact",
                     "completion": round(float(np.mean(op_rows[n]["full"])), 5),
                     "raw": round(float(np.mean(op_rows[n]["full_raw"])), 5),
                     "a_k": t["a_k"], "b_k": t["b_k"], "n": t["n"],
                     "discordant_completion_only": t["discordant_b_a_only"],
                     "discordant_raw_only": t["discordant_c_b_only"],
                     "test": t})
    adj = sc.holm([g["test"]["mcnemar_exact_p"] for g in gain])
    for g, p in zip(gain, adj):
        g["holm_p"] = round(float(p), 6)
        g["helps"] = bool(g["test"]["diff_pp"] > 0
                          and _ci_excludes_zero(g["test"]["task_bootstrap_ci_pp"], True)
                          and _ci_excludes_zero(g["test"]["cluster_bootstrap_pooled_ci_pp"], True)
                          and p < 0.05)
        g["hurts"] = bool(g["test"]["diff_pp"] < 0
                          and _ci_excludes_zero(g["test"]["task_bootstrap_ci_pp"], False)
                          and _ci_excludes_zero(g["test"]["cluster_bootstrap_pooled_ci_pp"], False))

    # ---- verdict
    cur_cos0 = sep["current_kwta64"]["0"]["code_cos"]["mean"]
    high_overlap = bool(cur_cos0 >= CURRENT_OVERLAP_FLAG)
    sep_cleared_names = sorted({c["contrast"].split(" vs ")[0] for c in sep_contrasts
                                if c["cleared"] and c["rho"] == f"{OPE_RHO:g}"})
    comp_cleared_names = sorted({c["contrast"].split(" - ")[0] for c in comp_contrasts
                                 if c["endpoint"] == "completion_iter3 full-pattern exact"
                                 and c["cleared"]})
    any_sep = len(sep_cleared_names) > 0
    any_comp = len(comp_cleared_names) > 0
    if high_overlap and any_sep and any_comp:
        verdict = "SUPPORTED_CURRENT_CODES_HIGH_OVERLAP_SPARSE_HIGHD_WINS"
    elif not any_sep:
        verdict = "FALSIFIED_NO_SEPARATION_ADVANTAGE"
    elif not any_comp:
        verdict = "FALSIFIED_NO_COMPLETION_ADVANTAGE"
    else:
        verdict = "FALSIFIED_CURRENT_CODES_SEPARATE_WELL"

    # winner among primary conditions: highest completion full exact, must clear both
    cands = []
    for n in PRIMARY:
        if n == "current_kwta64":
            continue
        if n in sep_cleared_names and n in comp_cleared_names:
            e = op[n]["completion_iter3"]
            cands.append((e["full_pattern_exact"], -sep[n][f"{OPE_RHO:g}"]["code_cos"]["mean"],
                          -e["nll"], n))
    winner = None
    if cands:
        cands.sort(reverse=True)
        winner = {"condition": cands[0][3],
                  "full_pattern_exact": cands[0][0],
                  "spec": {k: CONDITIONS[cands[0][3]].get(k) for k in ("kind", "d", "k", "proj", "read")},
                  "ranking": [{"condition": c[3], "full_pattern_exact": c[0],
                               "code_cos_ope": -c[1], "nll": -c[2]} for c in cands]}

    # completion readout verdict
    helps = [g["condition"] for g in gain if g["helps"]]
    hurts = [g["condition"] for g in gain if g["hurts"]]
    if helps:
        readout_verdict = "HELPS"
    elif hurts:
        readout_verdict = "HURTS"
    else:
        readout_verdict = "NEUTRAL"

    port = ("PORT_RECOMMENDED" if (verdict.startswith("SUPPORTED") and winner is not None)
            else "NO_PORT")

    # ---- capacity curve summary (means over worlds are already aggregated per cell)
    return {
        "schema": "pattern_separation_completion_results_v1",
        "card": CARD,
        "created": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "evidence_class": "PRE_REGISTERED_SYNTHETIC_TESTBED (deterministic seeds, CPU, no training; 5 worlds)",
        "module_sha256": module_sha,
        "config_sha256": config_sha,
        "constants": {"seed": SEED, "worlds": WORLDS, "D_raw": D_RAW, "A_raw": A_RAW,
                      "rhos": list(RHOS), "cue_masks": list(CUE_MASKS),
                      "capacities": list(CAPACITIES), "completion_iters": K_ITERS,
                      "nll_tau": NLL_TAU, "operating_point": {"rho": OPE_RHO, "mask": OPE_MASK, "N": OPE_N},
                      "separation_store_n": SEP_N, "proj_zstd": PROJ_ZSTD,
                      "conditions": {n: {k: CONDITIONS[n].get(k) for k in
                                         ("role", "kind", "d", "k", "proj", "read")}
                                     for n in COND_NAMES}},
        "separation": sep,
        "separation_world_means": {n: {rk: {k: [round(float(x), 5) for x in v]
                                           for k, v in sep_wm[n][rk].items()}
                                       for rk in RHO_KEYS} for n in COND_NAMES},
        "separation_contrasts": sep_contrasts,
        "operating_point": op,
        "completion_contrasts": comp_contrasts,
        "nll_contrasts": nll_contrasts,
        "readout_gain": gain,
        "controls": ctrl,
        "capacity_curve": grid,
        "dual_trace_diagnostic": dual,
        "geometry_diagnostic": geom,
        "verdict": {
            "current_code_cos_rho0": cur_cos0,
            "current_codes_high_overlap": high_overlap,
            "current_codes_high_overlap_threshold": CURRENT_OVERLAP_FLAG,
            "separation_cleared_contrasts": sep_cleared_names,
            "completion_cleared_contrasts": comp_cleared_names,
            "verdict": verdict,
            "winner": winner,
            "completion_readout": {"verdict": readout_verdict, "helps": helps, "hurts": hurts},
            "port_gate": port,
        },
        "timing": {"grid_seconds": raw_res["seconds"], "cells": raw_res["cells"],
                   "probes": raw_res["probes"], "device": "cpu"},
    }


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_all(names=COND_NAMES, worlds=WORLDS, progress=print) -> dict:
    t0 = time.time()
    if progress:
        progress(f"E2 grid: {len(names)} configs x {worlds} worlds x {len(RHOS)} rho x "
                 f"{len(CUE_MASKS)} masks x {len(CAPACITIES)} capacities")
    raw_res = run_grid(names, worlds, progress=progress)
    if progress:
        progress(f"controls ({time.time() - t0:.1f}s)")
    ctrl = run_controls(names, worlds)
    if progress:
        progress(f"dual-trace diagnostic ({time.time() - t0:.1f}s)")
    dual = run_dual_trace(worlds)
    if progress:
        progress(f"geometry diagnostic ({time.time() - t0:.1f}s)")
    geom = run_geometry(worlds)
    res = aggregate(raw_res, ctrl, dual, geom, _sha(Path(__file__)), _sha(CONFIG_PATH))
    res["timing"]["total_seconds"] = round(time.time() - t0, 3)
    if progress:
        progress(f"done in {res['timing']['total_seconds']}s "
                 f"(verdict {res['verdict']['verdict']}, {res['verdict']['port_gate']})")
    return res


# --------------------------------------------------------------------- markdown
def _pct(x):
    return f"{100.0 * float(x):.1f}%"


def render_md(res: dict) -> str:
    v = res["verdict"]
    c = res["constants"]
    L = []
    A = L.append
    A(f"# E2 — Pattern separation / completion testbed results (card `{res['card']}`)")
    A("")
    A(f"_created {res['created']} · {res['evidence_class']} · seeds: master {c['seed']}, "
      f"{c['worlds']} worlds · device {res['timing']['device']} · "
      f"module sha `{res['module_sha256'][:12]}` · config sha `{res['config_sha256'][:12]}`_")
    A("")
    A("Pre-registered in `pattern_separation_completion_protocol.md` + "
      "`configs/pattern_separation_completion.json` before any run. No text/dev/frozen-suite "
      "files read; no training; codes are fixed random projections.")
    A("")
    A("## Verdict")
    A("")
    A(f"- **verdict**: `{v['verdict']}`")
    A(f"- current k-WTA(32/64) code cosine at ρ=0 (distinct contexts): **{v['current_code_cos_rho0']:.3f}** "
      f"(high-overlap threshold {v['current_codes_high_overlap_threshold']:.2f} → high_overlap={v['current_codes_high_overlap']})")
    A(f"- separation contrasts cleared (code cosine at ρ=0.4 reduced ≥ {MIN_SEP_REDUCTION:.2f}): "
      f"**{v['separation_cleared_contrasts'] or 'none'}**")
    A(f"- completion contrasts cleared (completion full-pattern exact at operating point): "
      f"**{v['completion_cleared_contrasts'] or 'none'}**")
    w = v["winner"]
    if w:
        A(f"- winner (primary conditions): **`{w['condition']}`** — completion full-pattern exact "
          f"{_pct(w['full_pattern_exact'])}; spec {w['spec']}")
    else:
        A("- winner: **none** (no primary condition cleared both separation and completion)")
    A(f"- completion readout (K={c['completion_iters']}) vs raw: **{v['completion_readout']['verdict']}** "
      f"(helps {v['completion_readout']['helps'] or '[]'}, hurts {v['completion_readout']['hurts'] or '[]'})")
    A(f"- port gate: **`{v['port_gate']}`**")
    A("")

    # conditions table
    A("## Conditions / encoders (fixed random, no training)")
    A("")
    A("| config | role | kind | d | k | k/d | proj | read |")
    A("|---|---|---|---|---|---|---|---|")
    for n in COND_NAMES:
        q = c["conditions"][n]
        kd = (q["k"] / q["d"]) if q.get("k") else None
        A(f"| `{n}` | {q['role']} | {q['kind']} | {q['d']} | {q['k'] if q['k'] else 'dense'} | "
          f"{kd if kd is None else f'{kd:.3f}'} | {q['proj']} | {q['read']} |")
    A("")

    # separation table
    A(f"## Separation index (N={c['separation_store_n']} stored patterns, pairwise code cosine; mean over {c['worlds']} worlds)")
    A("")
    A("| config | ρ | input overlap | code cosine | support overlap | pigeonhole bound | margin vs ρ=0 | d′ vs ρ=0 |")
    A("|---|---|---|---|---|---|---|---|")
    for n in COND_NAMES:
        for rk in RHO_KEYS:
            e = res["separation"][n][rk]
            sup = e.get("code_support_overlap")
            pb = e.get("pigeonhole_bound")
            sup_s = f"{sup['mean']:.3f}" if sup else "—"
            pb_s = f"{pb:.3f}" if pb is not None else "—"
            A(f"| `{n}` | {rk} | {e['input_overlap']['mean']:.3f} | **{e['code_cos']['mean']:.3f}** "
              f"± {e['code_cos']['std']:.3f} | {sup_s} | {pb_s} | "
              f"{e['separation_margin_vs_rho0']:+.3f} | {e['separation_dprime_vs_rho0']:+.2f} |")
    A("")
    A("Code cosine per-pair distributions (q05/q50/q95) at ρ=0.4:")
    A("")
    A("| config | q05 | q50 | q95 |")
    A("|---|---|---|---|")
    for n in COND_NAMES:
        q = res["separation"][n][f"{OPE_RHO:g}"]["code_cos"]
        A(f"| `{n}` | {q['q05']:.3f} | {q['q50']:.3f} | {q['q95']:.3f} |")
    A("")
    A("Separation contrasts at ρ=0.4 (pair-level paired bootstrap; reduction = current − contrast):")
    A("")
    A("| contrast | current cos | contrast cos | reduction | item CI | world-cluster CI | cleared |")
    A("|---|---|---|---|---|---|---|")
    for e in res["separation_contrasts"]:
        if e["rho"] != f"{OPE_RHO:g}":
            continue
        A(f"| {e['contrast']} | {e['current_code_cos']:.3f} | {e['contrast_code_cos']:.3f} | "
          f"{e['reduction']:+.3f} | {e['item_bootstrap_ci']} | {e['cluster_bootstrap_ci']} | "
          f"**{e['cleared']}** |")
    A("")
    A("At ρ=0 (distinct contexts), reduction = current − contrast:")
    A("")
    A("| contrast | current cos | contrast cos | reduction | item CI | world-cluster CI | cleared |")
    A("|---|---|---|---|---|---|---|")
    for e in res["separation_contrasts"]:
        if e["rho"] != "0":
            continue
        A(f"| {e['contrast']} | {e['current_code_cos']:.3f} | {e['contrast_code_cos']:.3f} | "
          f"{e['reduction']:+.3f} | {e['item_bootstrap_ci']} | {e['cluster_bootstrap_ci']} | "
          f"**{e['cleared']}** |")
    A("")

    # operating point table
    op = res["operating_point"]
    A(f"## Operating point: ρ={c['operating_point']['rho']}, cue mask={c['operating_point']['mask']}, "
      f"N={c['operating_point']['N']} (n={c['worlds']}×{c['operating_point']['N']} paired probes)")
    A("")
    A("| config | readout | top-1 | full-pattern exact | Wilson 95% | NLL |")
    A("|---|---|---|---|---|---|")
    for n in COND_NAMES:
        for lab in ("raw", "completion_iter3"):
            e = op[n][lab]
            if e is None:
                A(f"| `{n}` | {lab} | n/a | n/a (not defined for random codebook) | — | — |")
                continue
            wl = e.get("wilson_full")
            wl_s = f"[{wl[0]:.3f}, {wl[1]:.3f}]" if wl else "—"
            A(f"| `{n}` | {lab} | {_pct(e['top1'])} | **{_pct(e['full_pattern_exact'])}** | "
              f"{wl_s} | {e['nll']:.3f} |")
    A("")

    A("### Primary completion contrasts vs `current_kwta64` (completion_iter3 full-pattern exact; Holm m=3)")
    A("")
    A("| contrast | n | contrast | current | diff pp | task CI pp | world-cluster CI pp | McNemar p | Holm p | cleared |")
    A("|---|---|---|---|---|---|---|---|---|---|")
    for e in res["completion_contrasts"]:
        if e["endpoint"] != "completion_iter3 full-pattern exact":
            continue
        t = e["test"]
        A(f"| {e['contrast']} | {t['n']} | {t['a_k']}/{t['n']} ({_pct(t['a_acc'])}) | "
          f"{t['b_k']}/{t['n']} ({_pct(t['b_acc'])}) | {t['diff_pp']:+.2f} | "
          f"{t['task_bootstrap_ci_pp']} | {t['cluster_bootstrap_pooled_ci_pp']} | "
          f"{t['mcnemar_exact_p']:.3g} | {e['holm_p']:.3g} | **{e['cleared']}** |")
    A("")
    A("### Secondary contrasts at the operating point")
    A("")
    A("| endpoint | contrast | contrast acc | current acc | diff pp | task CI pp | world-cluster CI pp | McNemar p | Holm p | cleared |")
    A("|---|---|---|---|---|---|---|---|---|---|")
    for e in res["completion_contrasts"]:
        if e["endpoint"] == "completion_iter3 full-pattern exact":
            continue
        t = e["test"]
        A(f"| {e['endpoint']} | {e['contrast']} | {_pct(t['a_acc'])} | {_pct(t['b_acc'])} | "
          f"{t['diff_pp']:+.2f} | {t['task_bootstrap_ci_pp']} | {t['cluster_bootstrap_pooled_ci_pp']} | "
          f"{t['mcnemar_exact_p']:.3g} | {e['holm_p']:.3g} | {e['cleared']} |")
    A("")
    A("NLL contrasts (paired mean difference, negative = contrast better):")
    A("")
    A("| endpoint | contrast | diff | item CI | world-cluster CI |")
    A("|---|---|---|---|---|")
    for e in res["nll_contrasts"]:
        A(f"| {e['endpoint']} | {e['contrast']} | {e['diff']:+.3f} | {e['item_bootstrap_ci']} | "
          f"{e['cluster_bootstrap_ci']} |")
    A("")

    # readout gain
    A("### Readout gain: completion_iter3 vs raw (full-pattern exact, within condition; Holm m=4)")
    A("")
    A("| condition | raw | completion | diff pp | task CI pp | world-cluster CI pp | McNemar p | Holm p | verdict |")
    A("|---|---|---|---|---|---|---|---|---|")
    for g in res["readout_gain"]:
        t = g["test"]
        vd = "HELPS" if g["helps"] else ("HURTS" if g["hurts"] else "neutral")
        A(f"| `{g['condition']}` | {_pct(g['raw'])} | {_pct(g['completion'])} | {t['diff_pp']:+.2f} | "
          f"{t['task_bootstrap_ci_pp']} | {t['cluster_bootstrap_pooled_ci_pp']} | "
          f"{t['mcnemar_exact_p']:.3g} | {g['holm_p']:.3g} | {vd} |")
    A("")

    # controls
    A("## Controls at the operating point (raw linear read)")
    A("")
    A("| config | condition | top-1 | full-pattern exact | NLL |")
    A("|---|---|---|---|---|")
    for n in COND_NAMES:
        A(f"| `{n}` | main (completion table above) | — | — | — |")
        for cn in READOUT_CONTROLS:
            e = res["controls"][n][cn]
            A(f"| `{n}` | {cn} | {_pct(e['top1'])} | {_pct(e['full'])} | {e['nll']:.3f} |")
    A("")

    # capacity curve
    A("## Capacity curve (full grid; mean full-pattern exact over worlds)")
    A("")
    for n in COND_NAMES:
        A(f"### `{n}`")
        A("")
        hdr = " | ".join(f"N={N}" for N in c["capacities"])
        A(f"| ρ | mask | readout | {hdr} |")
        A("|---|---|---|" + "---|" * len(c["capacities"]))
        for rk in RHO_KEYS:
            for mk in MASK_KEYS:
                for lab in ("raw", "completion_iter3"):
                    cells = []
                    for N in c["capacities"]:
                        cg = res["capacity_curve"][n][rk][mk]
                        cell = cg[N] if N in cg else cg.get(str(N))
                        d = cell["raw"] if lab == "raw" else cell["comp"]
                        cells.append("—" if d is None else f"{d['full']:.3f}")
                    A(f"| {rk} | {mk} | {lab} | " + " | ".join(cells) + " |")
        A("")

    # dual trace
    A("## Dual-trace diagnostic (parent λ_f=0.9, λ_s=0.99 weighting, ρ=0.4, mask=0, N=32)")
    A("")
    A("| config | read | mean full | Q1 oldest | Q2 | Q3 | Q4 newest |")
    A("|---|---|---|---|---|---|---|")
    for n, e in res["dual_trace_diagnostic"]["result"].items():
        A(f"| `{n}` | static | **{e['static_mean']:.3f}** | " + " | ".join(f"{x:.3f}" for x in e["static_quartile"]) + " |")
        A(f"| `{n}` | dual-trace | **{e['dual_trace_mean']:.3f}** | " + " | ".join(f"{x:.3f}" for x in e["dual_trace_quartile"]) + " |")
    A("")

    # geometry diagnostic
    g = res["geometry_diagnostic"]
    A("## Geometry-only diagnostic (random k=16-of-256 codebook, cue = masked code copy)")
    A("")
    A("| ρ | mask | top-1 at N=32 |")
    A("|---|---|---|")
    for rk in g["grid"]:
        for mk in MASK_KEYS:
            e = g["grid"][rk][mk][str(OPE_N)]
            A(f"| {rk} | {mk} | {_pct(e['raw']['top1'])} |")
    A("")
    A("Full-pattern exact is not defined for a random codebook (the stored value is the raw "
      "32-of-1024 pattern, which a random code does not encode); top-1 is the geometry-only "
      "reference for k=16-of-256 codes with a masked-code cue.")
    A("")

    # cost
    t = res["timing"]
    A("## Cost / timing (CPU)")
    A("")
    A(f"- total {t['total_seconds']} s; grid {t['grid_seconds']['total']} s "
      f"(state build {t['grid_seconds']['build']} s, reads {t['grid_seconds']['read']} s); "
      f"{t['cells']} cells, {t['probes']} probes; device CPU (no GPU used).")
    A("")
    return "\n".join(L) + "\n"


# --------------------------------------------------------------------- CLI
def selftest_cmd(args):
    t0 = time.time()
    ri, mi = RHOS.index(OPE_RHO), CUE_MASKS.index(OPE_MASK)
    raw = make_store(0, ri)[:OPE_N]
    R = make_projection("current_kwta64", 0)
    K = encode_keys("current_kwta64", R, raw)
    st = build_state("current_kwta64", K, raw)
    cq = encode_keys("current_kwta64", R, make_cues(0, ri, mi, raw)[:OPE_N])
    r = read_state(st, cq)
    rc = completion_readout("current_kwta64", R, st, cq)
    print("current_kwta64 rho=0.4 mask=0.25 N=32 raw:", decode_metrics(r, raw))
    print("current_kwta64 completion:", decode_metrics(rc, raw))
    R2 = make_projection("sparse_highd_256_16", 0)
    K2 = encode_keys("sparse_highd_256_16", R2, raw)
    st2 = build_state("sparse_highd_256_16", K2, raw)
    cq2 = encode_keys("sparse_highd_256_16", R2, make_cues(0, ri, mi, raw)[:OPE_N])
    print("sparse_256_16 raw:", decode_metrics(read_state(st2, cq2), raw))
    print("sparse_256_16 completion:", decode_metrics(completion_readout("sparse_highd_256_16", R2, st2, cq2), raw))
    print(f"selftest {time.time() - t0:.2f}s")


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
