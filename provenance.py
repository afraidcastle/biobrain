"""provenance.py — shared content-digest provenance for eval/gate/QA artifacts."""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path

import torch

from live import store_content_sha256


def file_sha256(path, chunk=1 << 20):
    p = Path(path)
    if not p.exists():
        return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def file_bytes(path):
    p = Path(path)
    return int(p.stat().st_size) if p.exists() else None


def git_rev(root=None):
    root = Path(root) if root else Path(__file__).resolve().parent
    try:
        rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(root),
                                      stderr=subprocess.DEVNULL, text=True).strip()
        st = subprocess.check_output(["git", "status", "--porcelain"], cwd=str(root),
                                     stderr=subprocess.DEVNULL, text=True)
        return {"git_rev": rev, "dirty": bool(st.strip())}
    except Exception:
        return {"git_rev": None, "dirty": None}


def store_block(mem, path=None):
    # Provenance key = store_content_sha256 (header + keys + vals + doc_ids;
    # excludes surprises).  It is stable across re-saves; the file sha is not
    # (fresh `generation` token per save, V1-T31).  V4-R3 definition.
    p = Path(path) if path is not None else getattr(mem, "_source_path", None)
    n = int(len(mem))
    doc_ids = mem.doc_ids.detach().cpu().tolist() if n else []
    return {
        "path": str(p) if p is not None else None,
        "file_sha256": file_sha256(p) if p is not None and Path(p).exists() else None,
        "file_bytes": file_bytes(p) if p is not None and Path(p).exists() else None,
        "content_sha256": store_content_sha256(mem),
        "rows": n,
        "dim": int(mem.dim),
        "n_docs": int(len(set(int(x) for x in doc_ids))),
        "key_mode": mem.key_mode,
        "sdr_k": int(mem.sdr_k),
        "max_items": None if getattr(mem, "max_items", None) is None else int(mem.max_items),
        "overflow": getattr(mem, "overflow", "raise"),
    }


def gate_block(path=None, art=None):
    p = Path(path) if path is not None else None
    a = dict(art or {})
    if not a and p is not None and p.exists():
        try:
            a = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            a = {}
    return {
        "path": str(p) if p is not None else None,
        "file_sha256": file_sha256(p) if p is not None and p.exists() else None,
        "bytes": file_bytes(p) if p is not None and p.exists() else None,
        "schema": a.get("schema", "v1" if "threshold" in a else None),
        "feature": a.get("feature", "top1_mean" if "threshold" in a else None),
        "threshold": a.get("threshold"),
        "comparison": a.get("comparison", ">="),
        "budget": a.get("val_false_use_budget", a.get("budget")),
        "window_policy": a.get("window_policy"),
    }


def build_provenance(*, store, tasks=None, splits=None, gate=None, cortex=None,
                     pools=None, metrics=None, command=None, status="current",
                     extra=None):
    root = Path(__file__).resolve().parent
    out = {
        "schema": 1,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "command": command,
        **git_rev(root),
        "store": store,
        "gate": gate,
        "tasks": tasks,
        "splits": splits,
        "cortex": cortex,
        "pools": pools,
        "metrics": metrics,
        "status": status,
    }
    if extra:
        out.update(extra)
    return out


def check_gate_artifact(gate_path, store_path, mem=None, strict_digest=False):
    """Check gate artifact against store path/rows/bytes/content digest.

    Returns {ok, stale, reasons, artifact_schema, content_digest_checked}.
    Legacy v1 artifacts without content digest are accepted only when their
    recorded episodes/bytes match; otherwise stale=True.
    """
    gate_path, store_path = Path(gate_path), Path(store_path)
    reasons = []
    if not gate_path.exists():
        return {"ok": False, "stale": True, "reasons": ["gate artifact missing"],
                "artifact_schema": None, "content_digest_checked": False}
    if not store_path.exists():
        return {"ok": False, "stale": True, "reasons": ["store missing"],
                "artifact_schema": None, "content_digest_checked": False}
    try:
        art = json.loads(gate_path.read_text(encoding="utf-8"))
    except Exception as e:
        return {"ok": False, "stale": True, "reasons": [f"gate unreadable: {e}"],
                "artifact_schema": None, "content_digest_checked": False}
    if art.get("schema") == "gate_v2":
        digest_checked = True
        if mem is None:
            try:
                from live import EpisodicMemory
                mem = EpisodicMemory.load(store_path, "cpu")
            except Exception as e:
                reasons.append(f"could not load store for digest: {e}")
                mem = None
        if mem is not None:
            from gate_v2 import validate_gate_artifact
            v = validate_gate_artifact(
                art, store_content_sha256=store_content_sha256(mem),
                key_mode=mem.key_mode, sdr_k=int(mem.sdr_k), dim=int(mem.dim),
                strict=False)
            reasons.extend(v["problems"])
        elif strict_digest:
            reasons.append("store digest unavailable")
    else:
        digest_checked = False
        b = file_bytes(store_path)
        if art.get("bytes") is not None and b is not None and int(art["bytes"]) != int(b):
            reasons.append(f"v1 gate bytes mismatch: artifact={art['bytes']} store={b}")
        rows = None
        try:
            from live import EpisodicMemory
            m = mem if mem is not None else EpisodicMemory.load(store_path, "cpu")
            rows = len(m)
        except Exception:
            pass
        if art.get("episodes") is not None and rows is not None and int(art["episodes"]) != int(rows):
            reasons.append(f"v1 gate episodes mismatch: artifact={art['episodes']} store={rows}")
    return {"ok": not reasons, "stale": bool(reasons), "reasons": reasons,
            "artifact_schema": art.get("schema", "v1"),
            "content_digest_checked": digest_checked}


def require_artifacts(gate_path, store_path, mem=None, strict_digest=False):
    """Stale-artifact detector: returns (ok, report); callers fail on not ok."""
    rep = check_gate_artifact(gate_path, store_path, mem=mem, strict_digest=strict_digest)
    return rep["ok"], rep
