"""gate_v2.py — tie-safe gate calibration and feature math (CPU, pure functions).

Consensus rules (V2/V3):
  * features: margin38 = top1 - mean(ranks 3..8) (s1-s2 for N=2, 0 N<=1);
    m28 = top1 - mean(ranks 2..8); zmean = (top1-mu_rest)/sqrt(var_rest)
    (population variance, float64; 0 if N<=1); top1_mean alias top1.
  * score = mean over the query's last min(T,64) rows.
  * negative-quantile: sort negatives descending s; m=floor(budget*n);
    threshold = nextafter(s[m], +inf) for m<n; budget>=1 -> min(neg);
    gate uses score >= threshold; record achieved val use, tie count, grid,
    full precision threshold and degenerate flag.
  * no threshold is rounded down; thresholds are per-store (N-dependent for
    zmean) and must carry feature/window/key_mode/sdr_k/store digest.
"""
from __future__ import annotations

import math
from typing import Iterable, Mapping

import numpy as np

FEATURES = ("margin38", "m28", "zmean", "top1_mean", "top1")
BUDGETS_DEFAULT = (0.25, 0.30, 0.40, 0.15, 0.10)
LEN_BINS = ("<8", "8-16", "16-32", "32-64", "64+")


def length_bin(n) -> str:
    """Prompt-length bin used by gate v2 length-conditioned thresholds."""
    n = int(n)
    if n < 8:
        return "<8"
    if n < 16:
        return "8-16"
    if n < 32:
        return "16-32"
    if n < 64:
        return "32-64"
    return "64+"


def _validate_feature(feature):
    f = str(feature or "margin38").lower()
    if f not in FEATURES:
        raise ValueError(f"unknown gate feature {feature!r}; expected one of {FEATURES}")
    return f


def feature_rows(sims: np.ndarray, feature: str = "margin38") -> np.ndarray:
    """Per-query-row gate feature from a [T,N] similarity matrix (float64)."""
    f = _validate_feature(feature)
    s = np.asarray(sims, dtype=np.float64)
    if s.ndim == 1:
        s = s[None, :]
    if s.ndim != 2:
        raise ValueError(f"sims must be [T,N], got shape {s.shape}")
    T, N = s.shape
    if T == 0:
        return np.zeros(0, dtype=np.float64)
    if N == 0:
        return np.zeros(T, dtype=np.float64)
    if N <= 1:
        return np.zeros(T, dtype=np.float64) if f != "top1_mean" and f != "top1" else s[:, 0].copy()
    order = np.sort(s, axis=1)[:, ::-1]
    top1 = order[:, 0]
    if f in ("top1_mean", "top1"):
        return top1
    if f in ("margin38", "m28"):
        kk = min(8, N)
        if kk == 2:
            return top1 - order[:, 1]
        if f == "margin38":
            return top1 - order[:, 2:kk].mean(axis=1)
        return top1 - order[:, 1:kk].mean(axis=1)
    # zmean is 0 for N<=2 (rest set has <=1 value -> zero variance); use
    # margin38/m28 for tiny stores.
    rest = order[:, 1:]
    mu = rest.mean(axis=1)
    var = ((rest - mu[:, None]) ** 2).mean(axis=1)
    z = (top1 - mu) / np.sqrt(np.maximum(var, 1e-12))
    z = np.where(var < 1e-12, 0.0, z)
    return z


def feature_score(sims: np.ndarray, feature: str = "margin38", max_positions: int = 64) -> float:
    """Prompt score: mean feature over the last <=max_positions query rows."""
    s = np.asarray(sims, dtype=np.float64)
    if s.ndim == 1:
        s = s[None, :]
    if s.shape[0] == 0 or s.shape[1] == 0:
        return 0.0
    tail = s[-min(int(max_positions), int(s.shape[0])):]
    rows = feature_rows(tail, feature)
    if rows.size == 0:
        return 0.0
    return float(np.mean(rows))


def negative_quantile_threshold(neg_scores: Iterable[float], budget: float,
                                comparison: str = ">=", dtype=np.float64,
                                threshold_dtype: str | None = None) -> dict:
    """Tie-safe negative-quantile gate threshold per V2-01.

    Returns a dict with full-precision threshold, m, achieved calib use rate,
    tie count at the boundary and degenerate flag.  Does not round threshold.
    """
    if comparison != ">=":
        raise ValueError("gate_v2 supports comparison='>=' only (gate_use uses >=)")
    try:
        b = float(budget)
    except Exception:
        raise ValueError(f"budget must be a finite float in [0,1], got {budget!r}")
    if not np.isfinite(b) or b < 0.0 or b > 1.0:
        raise ValueError(f"budget must be in [0,1], got {budget!r}")
    neg = np.asarray(list(neg_scores), dtype=dtype).reshape(-1)
    n = int(neg.size)
    if n == 0:
        raise ValueError("cannot calibrate a quantile on an empty negative pool")
    if not np.all(np.isfinite(neg)):
        raise ValueError("negative scores must be finite")
    s = np.sort(neg)[::-1]
    m = int(math.floor(b * n))
    if m >= n:
        thr = dtype(min(neg)) if dtype is not None else float(np.min(neg))
        boundary = float(np.min(neg))
    else:
        boundary = float(s[m])
        if dtype is np.float32:
            thr = np.nextafter(np.float32(boundary), np.float32(np.inf), dtype=np.float32)
        else:
            thr = np.nextafter(float(boundary), float(np.inf), dtype=np.float64)
    thr_f = float(thr)
    achieved = int(np.sum(neg >= thr_f))
    all_equal = (m < n and len(set(map(float, neg.tolist()))) == 1)
    degenerate = bool((m > 0 and achieved == 0) or (0 < m < n and all_equal))
    return {
        "threshold": thr_f,
        "threshold_full": thr_f,
        "threshold_dtype": threshold_dtype or ("float32" if dtype is np.float32 else "float64"),
        "comparison": comparison,
        "budget": b,
        "n_neg": n,
        "m": m,
        "tie_count_at_threshold": int(np.sum(neg == boundary)),
        "ties_at_boundary": int(np.sum(neg == boundary)),
        "achieved_val_use_calib": achieved / n,
        "achieved_count": achieved,
        "degenerate": degenerate,
    }


def apply_threshold(scores: Iterable[float], threshold: float | None,
                    comparison: str = ">=") -> dict:
    """Recompute use/fire counts using the exact inference comparison."""
    arr = np.asarray(list(scores), dtype=np.float64).reshape(-1)
    if threshold is None:
        raise ValueError("threshold is None; a v2 artifact must carry a finite threshold")
    thr = float(threshold)
    if not np.isfinite(thr):
        raise ValueError(f"threshold must be finite, got {threshold!r}")
    if comparison != ">=":
        raise ValueError("comparison must be '>='")
    fired = arr >= thr
    return {"n": int(arr.size), "fire": int(fired.sum()),
            "use_rate": float(fired.mean()) if arr.size else 0.0,
            "threshold": thr, "comparison": comparison}


def select_budget(neg_calib: Iterable[float], pos_scores: Iterable[float],
                  budgets: Iterable[float] = BUDGETS_DEFAULT,
                  min_tpr: float = 0.62, min_book_floor: float = 0.10,
                  max_book_fpr: float = 0.45,
                  pos_by_book: Mapping[str, Iterable[float]] | None = None,
                  neg_by_book: Mapping[str, Iterable[float]] | None = None) -> dict:
    """Pre-registered calibration-half budget selection (no holdout use).

    Tries budgets in fixed order; returns the first meeting TPR/floor/FPR
    criteria on calibration data, plus the full candidate table.  If none
    qualifies, selected is None (ship no gate change).
    """
    pos = np.asarray(list(pos_scores), dtype=np.float64).reshape(-1)
    rows = []
    selected = None
    for b in budgets:
        q = negative_quantile_threshold(neg_calib, b)
        thr = q["threshold"]
        tpr = float(np.mean(pos >= thr)) if pos.size else 0.0
        fpr = float(q["achieved_val_use_calib"])
        floor = None
        if pos_by_book:
            rates = [float(np.mean(np.asarray(list(v), dtype=np.float64) >= thr))
                     for v in pos_by_book.values() if len(list(v))]
            floor = min(rates) if rates else 0.0
        book_max = None
        if neg_by_book:
            rates = [float(np.mean(np.asarray(list(v), dtype=np.float64) >= thr))
                     for v in neg_by_book.values() if len(list(v))]
            book_max = max(rates) if rates else 0.0
        ok = (fpr <= b + 1e-12 and tpr >= min_tpr and
              (floor is None or floor >= min_book_floor) and
              (book_max is None or book_max <= max_book_fpr) and
              not q["degenerate"])
        row = {"budget": float(b), **q, "calib_tpr": tpr,
               "calib_fpr": fpr, "calib_pos_book_floor": floor,
               "calib_neg_book_fpr_max": book_max, "qualifies": bool(ok)}
        rows.append(row)
        if selected is None and ok:
            selected = row
    return {"selected": selected, "candidates": rows,
            "min_tpr": float(min_tpr), "min_book_floor": float(min_book_floor),
            "max_book_fpr": float(max_book_fpr)}


def make_gate_artifact(*, feature: str, threshold: float, comparison: str,
                       budget: float, n_calib: int, n_holdout: int,
                       m: int, achieved_val_use_calib: float,
                       achieved_val_use_holdout: float | None,
                       tie_count_at_threshold: int, tpr_at_budget: float,
                       store_content_sha256: str, key_mode: str, sdr_k: int,
                       dim: int, vocab: int, n_rows: int, n_docs: int,
                       cortex: Mapping | None = None, pools: Mapping | None = None,
                       thresholds_by_len: Mapping | None = None,
                       fpr_by_len_bin: Mapping | None = None,
                       tpr_by_len_bin: Mapping | None = None,
                       per_book: Mapping | None = None,
                       degenerate: bool = False,
                       budget_status: str = "provisional",
                       window_policy: str = "freeze_prompt_last_min64",
                       threshold_dtype: str = "float64",
                       **extra) -> dict:
    """Build a schema-v2 gate artifact dict with required provenance fields."""
    if feature not in FEATURES:
        raise ValueError(f"unknown feature {feature!r}")
    if threshold is None or not np.isfinite(float(threshold)) or float(threshold) < 0:
        raise ValueError("v2 gate artifact requires a finite non-negative threshold")
    if float(threshold) == 0.0:
        extra.setdefault("warnings", []).append("threshold is 0 (always-open)")
    out = {
        "schema": "gate_v2",
        "scorer_version": 2,
        "feature": feature,
        "threshold": float(threshold),
        "threshold_dtype": threshold_dtype,
        "comparison": comparison,
        "window_positions": 64,
        "window_policy": window_policy,
        "val_false_use_budget": float(budget),
        "n_calib": int(n_calib), "n_holdout": int(n_holdout), "m": int(m),
        "achieved_val_use_calib": float(achieved_val_use_calib),
        "achieved_val_use_holdout": achieved_val_use_holdout,
        "tie_count_at_threshold": int(tie_count_at_threshold),
        "tpr_at_budget": float(tpr_at_budget),
        "thresholds_by_len": thresholds_by_len or {},
        "fpr_by_len_bin": fpr_by_len_bin or {},
        "tpr_by_len_bin": tpr_by_len_bin or {},
        "per_book": per_book or {},
        "degenerate": bool(degenerate),
        "budget_status": budget_status,
        "store_content_sha256": store_content_sha256,
        "key_mode": key_mode, "sdr_k": int(sdr_k), "dim": int(dim), "vocab": int(vocab),
        "n_rows": int(n_rows), "n_docs": int(n_docs),
        "cortex": dict(cortex or {}),
        "pools": dict(pools or {}),
    }
    out.update(extra)
    return out


def validate_gate_artifact(art: Mapping, *, store_content_sha256: str | None = None,
                           key_mode: str | None = None, sdr_k: int | None = None,
                           dim: int | None = None, strict: bool = True) -> dict:
    """Validate a schema-v2 artifact; strict raises, lenient returns stale status."""
    if not isinstance(art, Mapping):
        raise ValueError("gate artifact must be a dict")
    problems = []
    if art.get("schema") != "gate_v2":
        problems.append(f"schema mismatch: {art.get('schema')!r}")
    feat = art.get("feature")
    if feat not in FEATURES:
        problems.append(f"unknown feature: {feat!r}")
    thr = art.get("threshold")
    if thr is None:
        problems.append("threshold missing/null")
    else:
        try:
            tf = float(thr)
            if not np.isfinite(tf) or tf < 0:
                problems.append(f"threshold not finite/non-negative: {thr!r}")
        except Exception:
            problems.append(f"threshold not numeric: {thr!r}")
    if art.get("comparison") != ">=":
        problems.append(f"comparison must be '>='; got {art.get('comparison')!r}")
    if int(art.get("window_positions", 0)) != 64:
        problems.append("window_positions must be 64")
    required = ("schema", "feature", "threshold", "comparison", "window_positions",
                "window_policy", "val_false_use_budget", "n_calib", "n_holdout", "m",
                "achieved_val_use_calib", "achieved_val_use_holdout",
                "tie_count_at_threshold", "tpr_at_budget", "thresholds_by_len",
                "fpr_by_len_bin", "tpr_by_len_bin", "per_book", "degenerate",
                "budget_status", "store_content_sha256", "key_mode", "sdr_k", "dim",
                "vocab", "n_rows", "n_docs", "pools", "threshold_dtype")
    for f in required:
        if f not in art or art.get(f) is None:
            problems.append(f"missing required field: {f}")
    if art.get("budget_status") not in ("provisional", "validated"):
        problems.append(f"invalid budget_status: {art.get('budget_status')!r}")
    if not str(art.get("window_policy") or "").strip():
        problems.append("window_policy must be non-empty")
    if art.get("threshold_dtype") not in ("float32", "float64"):
        problems.append(f"threshold_dtype must be float32/float64; got {art.get('threshold_dtype')!r}")
    for f in ("n_calib", "n_holdout", "m", "n_rows", "n_docs", "vocab"):
        try:
            if int(art.get(f, 0)) <= 0:
                problems.append(f"{f} must be > 0")
        except Exception:
            problems.append(f"{f} must be an integer")
    try:
        if not (0.0 <= float(art.get("val_false_use_budget")) <= 1.0):
            problems.append("val_false_use_budget outside [0,1]")
        if float(art.get("tpr_at_budget", -1)) < 0:
            problems.append("tpr_at_budget must be >= 0")
        if not (0.0 <= float(art.get("achieved_val_use_calib")) <= 1.0):
            problems.append("achieved_val_use_calib outside [0,1]")
        if art.get("achieved_val_use_holdout") is not None and not (0.0 <= float(art.get("achieved_val_use_holdout")) <= 1.0):
            problems.append("achieved_val_use_holdout outside [0,1]")
    except Exception as e:
        problems.append(f"numeric field invalid: {type(e).__name__}: {e}")
    for f in ("fpr_by_len_bin", "tpr_by_len_bin"):
        blk = art.get(f)
        if not isinstance(blk, Mapping):
            problems.append(f"{f} must be a mapping")
        else:
            for k, v in blk.items():
                if str(k) not in LEN_BINS:
                    problems.append(f"{f} has non-length key {k!r} (must be in {LEN_BINS})")
                if not isinstance(v, Mapping) or "n" not in v:
                    problems.append(f"{f}[{k!r}] must contain n")
    tby = art.get("thresholds_by_len")
    if not isinstance(tby, Mapping):
        problems.append("thresholds_by_len must be a mapping")
    elif tby:
        for k, v in tby.items():
            if str(k) not in LEN_BINS:
                problems.append(f"thresholds_by_len has invalid bin {k!r}")
            tv = v.get("threshold") if isinstance(v, Mapping) else v
            try:
                if tv is None or not np.isfinite(float(tv)) or float(tv) < 0:
                    problems.append(f"thresholds_by_len[{k!r}] invalid threshold {tv!r}")
            except Exception:
                problems.append(f"thresholds_by_len[{k!r}] non-numeric threshold {tv!r}")
    pb = art.get("per_book")
    if not isinstance(pb, Mapping):
        problems.append("per_book must be a mapping")
    pools = art.get("pools")
    if not isinstance(pools, Mapping):
        problems.append("pools must be a mapping")
    for field, want in (("store_content_sha256", store_content_sha256),
                        ("key_mode", key_mode), ("sdr_k", sdr_k), ("dim", dim)):
        if want is not None and art.get(field) != want:
            problems.append(f"{field} mismatch: artifact={art.get(field)!r} store={want!r}")
    if strict and problems:
        raise ValueError("gate artifact invalid: " + "; ".join(problems))
    return {"valid": not problems, "problems": problems,
            "gate_status": "ok" if not problems else "stale"}
