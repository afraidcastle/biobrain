"""SpanStore v4 — context-stable verbatim token-span channel.

Stores per-doc token streams (uint16) and builds a RAM-only suffix index on
demand.  Recall matches the *trailing tokens* of a prompt against stored streams,
so it is independent of the cortex 256-token context window and can return
chained continuations of arbitrary length from the exact stored text.

Deterministic tie rule: candidates matching the required suffix are ranked by
the longest matching prompt suffix; if several remain with divergent
continuations, recall returns reason="ambiguous" and abstains unless
`prefer_doc` selects one.  Identical continuations across ties return tokens
with `ambiguous=True` and the deterministic first (doc_id, end_pos).
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from pathlib import Path

import numpy as np
import torch

VERSION = 4
KIND = "span_store"


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def cortex_fingerprint(checkpoint_path=None, tokenizer_path=None):
    """File fingerprints for the cortex checkpoint/tokenizer when present."""
    out = {}
    for key, p in (("checkpoint_sha256", checkpoint_path),
                   ("tokenizer_sha256", tokenizer_path)):
        if p:
            pp = Path(p)
            if pp.exists() and pp.is_file():
                out[key] = sha256_file(pp)
    return out


def _fsync_parent(path):
    try:
        fd = os.open(str(Path(path).parent), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except Exception:
        pass


class SpanStore:
    """Per-doc token streams + lazy suffix index for exact span recall."""

    def __init__(self, suffix_len=8, min_suffix=12, meta=None):
        self.suffix_len = int(suffix_len)
        self.min_suffix = int(min_suffix)
        if self.suffix_len < 1 or self.min_suffix < 1:
            raise ValueError("suffix_len and min_suffix must be >= 1")
        self.tokens = {}          # doc_id(int) -> np.ndarray(uint16)
        self.docs = {}            # doc_id(str) -> metadata dict
        self.meta = dict(meta or {})
        self._index = None
        self._index_time = None
        self._index_suffix_len = None

    # ------------------------------------------------------------ basic ops
    def __len__(self):
        return int(sum(len(a) for a in self.tokens.values()))

    @property
    def n_docs(self):
        return len(self.tokens)

    @property
    def doc_ids(self):
        return sorted(int(k) for k in self.tokens)

    def per_doc_rows(self):
        return {str(int(k)): int(len(v)) for k, v in sorted(self.tokens.items())}

    def add_doc(self, doc_id, tokens, meta=None):
        doc_id = int(doc_id)
        arr = np.asarray(tokens, dtype=np.int64).reshape(-1)
        if arr.size and (int(arr.min()) < 0 or int(arr.max()) > 65535):
            raise ValueError(f"span token ids out of uint16 range for doc {doc_id}")
        self.tokens[doc_id] = arr.astype(np.uint16)
        if meta is not None:
            self.docs[str(doc_id)] = dict(meta)
        else:
            self.docs.setdefault(str(doc_id), {})
        self._index = None
        self._index_time = None
        return self

    def content_sha256(self):
        """Order-sensitive digest of the stored token streams (stable across save/load)."""
        h = hashlib.sha256()
        header = json.dumps({
            "version": VERSION, "kind": KIND, "suffix_len": self.suffix_len,
            "min_suffix": self.min_suffix, "n_docs": self.n_docs,
            "total_tokens": len(self),
        }, sort_keys=True, separators=(",", ":")).encode("utf-8")
        h.update(header)
        for doc_id in self.doc_ids:
            arr = self.tokens[doc_id].astype(np.uint16, copy=False)
            h.update(str(doc_id).encode("utf-8"))
            h.update(len(arr).to_bytes(8, "little", signed=False))
            h.update(arr.tobytes())
        return h.hexdigest()

    # -------------------------------------------------------------- indexing
    def _ensure_index(self):
        if self._index is not None and self._index_suffix_len == self.suffix_len:
            return self._index
        L = self.suffix_len
        t0 = time.time()
        index = {}
        for doc_id in self.doc_ids:
            arr = self.tokens[doc_id]
            n = len(arr)
            for end in range(L, n + 1):
                key = arr[end - L:end].tobytes()
                lst = index.get(key)
                if lst is None:
                    index[key] = [(doc_id, end)]
                else:
                    lst.append((doc_id, end))
        self._index = index
        self._index_suffix_len = L
        self._index_time = time.time() - t0
        return index

    def index_stats(self):
        idx = self._ensure_index()
        return {"suffix_len": self.suffix_len, "keys": len(idx),
                "positions": len(self), "build_seconds": round(self._index_time or 0.0, 3)}

    # ---------------------------------------------------------------- recall
    def recall(self, prompt_tokens, max_tokens=32, min_suffix=None, prefer_doc=None):
        """Return exact continuation tokens following the prompt's suffix.

        Result keys: reason (`span` | `ambiguous` | `none`), tokens, doc_id,
        end_pos, matched_suffix, n_matches, ambiguous, ties (first few).
        """
        ids = [int(x) for x in prompt_tokens]
        max_tokens = int(max_tokens)
        if max_tokens <= 0:
            raise ValueError("max_tokens must be > 0")
        ms = int(self.min_suffix if min_suffix is None else min_suffix)
        L = self.suffix_len
        base = {"reason": "none", "tokens": [], "doc_id": None, "end_pos": None,
                "matched_suffix": 0, "n_matches": 0, "ambiguous": False, "ties": []}
        need = max(L, ms)
        if not ids or len(ids) < need:
            return base
        idx = self._ensure_index()
        key = np.asarray(ids[-L:], dtype=np.uint16).tobytes()
        cands = idx.get(key) or []
        if not cands:
            return base
        tail = np.asarray(ids[-ms:], dtype=np.uint16).tobytes()
        matches = []
        # verify full required suffix and measure longest prompt-suffix agreement
        for doc_id, end in cands:
            arr = self.tokens[doc_id]
            if end < ms or len(arr) < end:
                continue
            if arr[end - ms:end].tobytes() != tail:
                continue
            k = ms
            maxk = min(len(ids), int(end))
            while k < maxk and int(ids[len(ids) - 1 - k]) == int(arr[end - 1 - k]):
                k += 1
            matches.append((k, int(doc_id), int(end)))
        if not matches:
            return base
        bestk = max(m[0] for m in matches)
        top = [m for m in matches if m[0] == bestk]
        if len(top) > 1 and prefer_doc is not None:
            pref = [m for m in top if m[1] == int(prefer_doc)]
            if pref:
                top = pref
        conts = {m: tuple(int(x) for x in self.tokens[m[1]][m[2]:m[2] + max_tokens])
                 for m in top}
        uniq = {v for v in conts.values() if len(v) > 0}
        ambiguous = len(top) > 1
        if len(top) > 1 and len(uniq) > 1:
            return {"reason": "ambiguous", "tokens": [], "doc_id": None, "end_pos": None,
                    "matched_suffix": int(bestk), "n_matches": len(matches),
                    "ambiguous": True,
                    "ties": [{"doc_id": d, "end_pos": e, "next": list(conts[(k, d, e)][:4])}
                             for k, d, e in sorted(top, key=lambda x: (x[1], x[2]))[:8]]}
        chosen = sorted(top, key=lambda x: (x[1], x[2]))[0]
        k, doc_id, end = chosen
        toks = list(conts[chosen])
        if not toks:
            return {"reason": "none", "tokens": [], "doc_id": int(doc_id),
                    "end_pos": int(end), "matched_suffix": int(k),
                    "n_matches": len(matches), "ambiguous": bool(ambiguous), "ties": []}
        return {"reason": "span", "tokens": toks, "doc_id": int(doc_id),
                "end_pos": int(end), "matched_suffix": int(bestk),
                "n_matches": len(matches), "ambiguous": bool(ambiguous),
                "ties": [{"doc_id": d, "end_pos": e} for k, d, e in
                         sorted(top, key=lambda x: (x[1], x[2]))[:8]]}

    # ------------------------------------------------------------- save/load
    def save(self, path, meta=None, allow_protected_write=False):
        path = Path(path)
        try:
            from live import _ensure_writable_target
            _ensure_writable_target(path, allow_protected_write=allow_protected_write)
        except ImportError:
            pass
        merged = dict(self.meta)
        if meta:
            merged.update(meta)
        payload = {
            "version": VERSION,
            "kind": KIND,
            "suffix_len": int(self.suffix_len),
            "min_suffix": int(self.min_suffix),
            "tokens": {str(k): v for k, v in sorted(self.tokens.items())},
            "docs": dict(self.docs),
            "meta": merged,
            "content_sha256": self.content_sha256(),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex}")
        try:
            with open(tmp, "wb") as f:
                torch.save(payload, f)
                f.flush()
                try:
                    os.fsync(f.fileno())
                except OSError:
                    pass
            os.replace(tmp, path)
            _fsync_parent(path)
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
        return str(path)

    @classmethod
    def load(cls, path, expected_fingerprint=None, strict_fingerprint=True):
        path = Path(path)
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(payload, dict) or payload.get("kind") != KIND:
            raise ValueError(f"not a SpanStore file: {path}")
        if int(payload.get("version", 0)) != VERSION:
            raise ValueError(f"unsupported SpanStore version: {payload.get('version')}")
        ss = cls(suffix_len=payload.get("suffix_len", 8),
                 min_suffix=payload.get("min_suffix", 12),
                 meta=payload.get("meta") or {})
        for k, v in (payload.get("tokens") or {}).items():
            arr = np.asarray(v, dtype=np.uint16).reshape(-1)
            ss.tokens[int(k)] = arr
        ss.docs = {str(k): dict(v) for k, v in (payload.get("docs") or {}).items()}
        want = payload.get("content_sha256")
        got = ss.content_sha256()
        if want and got != want:
            raise ValueError("SpanStore content_sha256 mismatch")
        if expected_fingerprint:
            stored = (ss.meta.get("cortex_fingerprint") or {})
            bad = []
            for key, val in expected_fingerprint.items():
                if val and stored.get(key) and stored[key] != val:
                    bad.append(key)
            if bad and strict_fingerprint:
                raise ValueError(f"SpanStore fingerprint mismatch: {bad}")
        return ss
