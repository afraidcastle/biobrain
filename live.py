"""live.py — two-speed live learner: frozen transformer cortex + episodic memory
+ sleep consolidation + drives.

Fast system (waking, no gradient)
    While reading a new book, every context hidden state h_t (from the frozen
    transformer) is written into an EpisodicMemory together with the next token
    that actually occurred and the surprise 1 - p(next|context). At inference
    the episodic memory does similarity-based pattern completion over the
    stored keys and its distribution is mixed with the transformer's logits:

        p = (1 - a) * p_cortex  +  a * p_episodic

Slow system (sleep, gradient with consolidation guard)
    Surprising episodes are replayed as blocks. Sleep samples the most
    surprising blocks (curiosity-gated) plus a matching amount of old
    experience (rehearsal), fine-tunes the transformer weights at a low lr, and
    rolls back if old-knowledge accuracy drops beyond tolerance.

Drives
    DriveSystem is updated from each book's statistics (mean surprise, novelty,
    accuracy) and modulates episodic weight, sampling temperature and how much
    of the day gets replayed.

Protocol (streaming benchmark on corpus_big.txt = 125 Gutenberg books)
    - books 0..99  : already lived (pretrained; last 10% of each book = old-knowledge val)
    - books 100..124 : new experiences streamed one at a time
      * read first 90% (episodes are written while reading)
      * test next-word top-1 on held-out last 10% with and without memory
      * sleep replay -> test again + old-knowledge check

Usage
    python3.13 live.py --pretrain 2 --books 4        # pretrain base if needed, stream 4 books
    python3.13 live.py --books 4 --no-sleep          # episodic memory only
"""
import argparse
import json
import math
import os
import random
import re
import time
import uuid
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
import numpy as np

from predict_transformer import TransformerLM, CFG as TCFG, make_blocks, evaluate
from drive_brain import DriveSystem

CORPUS = Path("corpus_big.txt")
BASE_CKPT = Path("live_base.pt")
REPORT = Path("live_report.json")
SEQ = 128
VOCAB_SIZE = 500
PRETRAIN_DOCS = 100


# --------------------------------------------------------------------- data
def parse_books(path=CORPUS):
    raw = Path(path).read_text(encoding="utf-8", errors="ignore")
    chunks = raw.split("*** START")
    docs = []
    if len(chunks) > 1:
        for ch in chunks[1:]:
            end = ch.rfind("*** END")
            docs.append(ch[:end] if end > 0 else ch)
    else:
        docs.append(raw)
    books = []
    for doc in docs:
        sents = []
        for s in re.split(r'(?<=[.!?])\s+', doc.lower()):
            ws = re.findall(r"[a-z']+", s)
            if 3 <= len(ws) <= 40:
                sents.append(ws)
        if sents:
            books.append(sents)
    return books


def build_vocab(books):
    cnt = Counter(w for b in books for s in b for w in s)
    vocab = [w for w, _ in cnt.most_common(VOCAB_SIZE)]
    return vocab, {w: i for i, w in enumerate(vocab)}


def encode_book(book, w2i):
    out = []
    for s in book:
        ids = [w2i[w] for w in s if w in w2i]
        if len(ids) >= 2:
            out.append(ids)
    return out


LIVE_VOCAB = Path("live_vocab.json")


def load_live_vocab(path=LIVE_VOCAB, corpus=CORPUS, save=True):
    """Top-500 vocab of the 100 pretrain books; cached in live_vocab.json.

    Parsing corpus_big.txt takes ~6 s, so the vocab (which only depends on
    books 0..99, deterministic) is cached once and reused by chat/benchmark.
    """
    path = Path(path)
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        vocab = data["vocab"] if isinstance(data, dict) else data   # accept both cache shapes
        return list(vocab), {w: i for i, w in enumerate(vocab)}
    books = parse_books(corpus)
    vocab, w2i = build_vocab(books[:PRETRAIN_DOCS])
    if save:
        path.write_text(json.dumps({"version": 1, "vocab": vocab}), encoding="utf-8")
    return vocab, w2i


def load_live_base(device, path=BASE_CKPT):
    """Load the frozen streaming transformer (live_base.pt) in eval mode."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    vocab_sz = len(ck["state"]["tok.weight"]) - 1
    model = TransformerLM(vocab_sz, ck["cfg"])
    model.load_state_dict(ck["state"])
    return model.eval().to(device)


# --------------------------------------------------------- episodic memory
def _fsync_parent_dir(path):
    """Best-effort directory fsync (POSIX); Windows dir handles often refuse."""
    try:
        p = str(Path(path).parent)
        fd = os.open(p, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except Exception:
        pass


def _replace_with_retry(src, dst, attempts=5, delay=0.05):
    last = None
    for i in range(int(attempts)):
        try:
            os.replace(src, dst)
            return
        except PermissionError as e:
            last = e
            time.sleep(delay * (i + 1))
    raise last


def _atomic_torch_save(payload, path):
    """Write a torch payload to `path` atomically (tmp in same dir + os.replace)."""
    path = Path(path)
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
        _replace_with_retry(tmp, path)
        _fsync_parent_dir(path)
        # opportunistic cleanup of orphan temps older than 24h in this directory
        try:
            cutoff = time.time() - 86400
            for cand in path.parent.glob(f".{path.name}.tmp.*"):
                try:
                    if cand.exists() and cand.stat().st_mtime < cutoff:
                        cand.unlink()
                except OSError:
                    pass
        except OSError:
            pass
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return str(path)


def _pack_bits(bin_keys):
    """[N,d] 0/1 -> [N,d//8] uint8 bitmap."""
    b = (bin_keys > 0.5).to(torch.uint8).cpu()
    N, d = b.shape
    if d % 8 != 0:
        b = torch.cat([b, torch.zeros(N, 8 - (d % 8), dtype=torch.uint8)], dim=1)
    b = b.view(N, b.shape[1] // 8, 8).to(torch.int16)
    shifts = torch.tensor([128, 64, 32, 16, 8, 4, 2, 1], dtype=torch.int16)
    return (b * shifts).sum(dim=-1).clamp(0, 255).to(torch.uint8)


# --------------------------------------------------------------- protection
_LIVE_ROOT = Path(__file__).resolve().parent


def protected_artifact_reason(path):
    """Return a reason string when `path` is a protected benchmark artifact.

    Session/user stores under cortex_v2/user_memory/ and cortex_v2/session/ are
    explicitly allowed. Paths outside the repository are never protected.
    Protected benchmark paths require allow_protected_write=True on save.
    """
    p = Path(path)
    try:
        p = p.resolve(strict=False)
    except Exception:
        p = Path(str(path))
    root = _LIVE_ROOT
    try:
        rel = p.relative_to(root)
    except ValueError:
        return None
    parts = rel.parts
    if not parts:
        return None
    if len(parts) >= 2 and parts[0] == "cortex_v2" and parts[1] in ("user_memory", "session"):
        return None
    name = parts[-1]
    low = name.lower()
    if len(parts) == 2 and parts[0] == "cortex_v2":
        if low.startswith("episodic_memory_") and low.endswith(".pt"):
            return "benchmark episodic store"
        if low.startswith("memory_gate_") and low.endswith(".json"):
            return "benchmark gate artifact"
        if ("episodic_memory_" in low or "memory_gate_" in low) and (
                low.endswith(".manifest.json") or low.endswith(".exact.pt") or low.endswith(".span.pt")):
            return "benchmark sidecar"
    if len(parts) == 2 and parts[0] == "configs":
        if low in ("memory_x10_books.json", "x10_eval_splits.json"):
            return "protected config"
    if len(parts) == 1:
        # Repo-root `episodic_memory*.pt` files are legacy *user* stores
        # (episodic_memory.pt / episodic_memory_gpt2.pt), not benchmark stores;
        # benchmark stores live under cortex_v2/ and are protected above.
        if low.endswith("_results.json") or low.startswith("qa_set") or low in (
                "think_tasks_v1.jsonl", "lab_state.json", "lab_log.jsonl", "paraphrase_qa.json"):
            return "protected result/dataset"
    return None


def _ensure_writable_target(path, allow_protected_write=False):
    reason = protected_artifact_reason(path)
    if reason and not allow_protected_write:
        raise ValueError(
            f"refusing to write protected {reason}: {path}; write to a session store "
            f"(cortex_v2/user_memory/ or cortex_v2/session/) or pass allow_protected_write=True"
        )


def _unpack_bits(packed, out_dim, dtype):
    if packed.shape[0] == 0:
        return packed.new_zeros((0, out_dim), dtype=dtype)
    shifts = torch.tensor([7, 6, 5, 4, 3, 2, 1, 0], dtype=torch.uint8)
    bits = ((packed.unsqueeze(-1) >> shifts) & 1).reshape(packed.shape[0], -1)[:, :out_dim]
    return bits.to(dtype)


def _sdr_binary(x, k, dtype=torch.float32):
    """Top-k WTA binary sparse distributed code (k largest dims set to 1)."""
    x = x.float()
    kk = min(int(k), x.shape[1])
    out = torch.zeros(x.shape[0], x.shape[1], device=x.device, dtype=dtype)
    out.scatter_(1, x.topk(kk, dim=1).indices, 1.0)
    return out


class EpisodicMemory:
    """Similarity-based pattern-completion memory over context hidden states.

    key_mode="dense": normalized float keys, cosine similarity (original).
    key_mode="sdr": k-WTA binary sparse distributed codes (top-k dims = 1),
    similarity = overlap / k in [0, 1]; keys are bit-packed to d/8 bytes per
    key on disk (16x smaller than fp16 dense for d=768).
    """

    def __init__(self, dim, device, max_items=200000, key_mode="dense", sdr_k=64,
                 overflow="raise"):
        self.dim = dim
        self.device = torch.device(device) if not isinstance(device, torch.device) else device
        self.key_mode = "sdr" if str(key_mode).lower() == "sdr" else "dense"
        self.sdr_k = int(sdr_k)
        self.sdr_dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.keys = torch.empty(0, dim, device=self.device,
                                dtype=self.sdr_dtype if self.key_mode == "sdr" else torch.float32)
        self.vals = torch.empty(0, dtype=torch.long, device=self.device)
        self.surprises = torch.empty(0, device=self.device)
        self.doc_ids = torch.empty(0, dtype=torch.long, device=self.device)
        # max_items=None means "never shrink": writes grow without an implicit cap.
        # Any finite cap uses an explicit overflow policy; the default is to raise
        # OverflowError instead of silently dropping old episodes.
        self.max_items = None if max_items is None else int(max_items)
        self.cap_saved = self.max_items
        self.cap_origin = "created_unbounded" if self.max_items is None else "created"
        self.ignored_requested_sdr_k = None
        self.load_warnings = []
        self._source_path = None
        self._migrated_from_dense = False
        overflow = str(overflow).lower()
        if overflow not in ("raise", "drop_oldest"):
            raise ValueError(f"overflow must be 'raise' or 'drop_oldest', got {overflow!r}")
        self.overflow = overflow
        self.meta = {}

    def _prep_query(self, q):
        if self.key_mode == "sdr":
            return _sdr_binary(q.detach().float(), self.sdr_k, dtype=self.sdr_dtype)
        q = q.detach().float()
        return q / (q.norm(dim=1, keepdim=True) + 1e-6)

    def _sim_chunk(self, qp, keys):
        s = qp @ keys.T
        if self.key_mode == "sdr":
            return (s.float() / float(self.sdr_k)).clamp(0.0, 1.0)
        return s.float().clamp(-1.0, 1.0)

    @staticmethod
    def resolve_exact_thresh(exact_thresh):
        """Canonical exact-match threshold semantics.

        None or legacy 2.0 => disabled. Finite 0 < thr <= 1 allowed.
        Raises ValueError for <=0, NaN/inf, or >1 other than legacy 2.0.
        """
        if exact_thresh is None:
            return None
        try:
            thr = float(exact_thresh)
        except Exception:
            raise ValueError(f"exact_thresh must be None or a float in (0,1], got {exact_thresh!r}")
        if thr == 2.0:
            return None  # legacy disable alias
        if not np.isfinite(thr):
            raise ValueError(f"exact_thresh must be finite, got {exact_thresh!r}")
        if thr <= 0.0 or thr > 1.0:
            raise ValueError(f"exact_thresh must satisfy 0 < thr <= 1 (or None/2.0 to disable), got {thr}")
        return thr

    @torch.no_grad()
    def write(self, keys, vals, surprises, doc_ids=None):
        if self.key_mode == "sdr":
            keys = _sdr_binary(keys, self.sdr_k, dtype=self.sdr_dtype)
        else:
            keys = keys.detach().float()
            keys = keys / (keys.norm(dim=1, keepdim=True) + 1e-6)
        if doc_ids is None:
            dids = torch.full((len(vals),), -1, dtype=torch.long, device=self.device)
        else:
            dids = torch.as_tensor(doc_ids, dtype=torch.long, device=self.device).reshape(-1)
            if dids.numel() != len(vals):
                dids = dids[:len(vals)] if dids.numel() > len(vals) else torch.cat(
                    [dids, torch.full((len(vals) - dids.numel(),), -1, dtype=torch.long, device=self.device)])
        n_new = int(keys.shape[0])
        new_len = len(self.vals) + n_new
        if self.max_items is not None and new_len > self.max_items:
            if self.overflow == "raise":
                raise OverflowError(
                    f"EpisodicMemory write would grow store to {new_len} rows, above "
                    f"max_items={self.max_items}; pass max_items=None or an explicit "
                    f"overflow='drop_oldest' policy"
                )
            # explicit FIFO policy (opt-in only)
            self.keys = torch.cat([self.keys, keys.to(self.device)])
            self.vals = torch.cat([self.vals, vals.to(self.device)])
            self.surprises = torch.cat([self.surprises, surprises.to(self.device)])
            self.doc_ids = torch.cat([self.doc_ids, dids])
            drop = len(self.vals) - self.max_items
            self.keys = self.keys[drop:]; self.vals = self.vals[drop:]
            self.surprises = self.surprises[drop:]; self.doc_ids = self.doc_ids[drop:]
            return
        self.keys = torch.cat([self.keys, keys.to(self.device)])
        self.vals = torch.cat([self.vals, vals.to(self.device)])
        self.surprises = torch.cat([self.surprises, surprises.to(self.device)])
        self.doc_ids = torch.cat([self.doc_ids, dids])

    @torch.no_grad()
    def query_probs(self, q, V, k=16, temp=0.08, exact_thresh=0.97,
                    exact_alpha=0.8, max_elems=8_000_000, return_maxsim=False,
                    exact_margin=0.0):
        """Return (Q, V) probability distribution from top-k neighbours.

        exact_thresh: None (or legacy 2.0) disables the one-hot exact override;
        otherwise must satisfy 0 < thr <= 1.  An exact override fires only when
        max_sim >= thr AND every stored row within `exact_margin` of max_sim
        agrees on one target token (full-row tie scan; conflicting ties leave
        exact=False and are flagged ambiguous in stats when return_maxsim=True).
        """
        thr = self.resolve_exact_thresh(exact_thresh)
        if exact_margin is None:
            exact_margin = 0.0
        exact_margin = float(exact_margin)
        if not np.isfinite(exact_margin) or exact_margin < 0:
            raise ValueError(f"exact_margin must be finite and >= 0, got {exact_margin!r}")
        Q = q.shape[0]
        out = torch.zeros(Q, V, device=q.device)
        exact = torch.zeros(Q, dtype=torch.bool, device=q.device)
        ambiguous = torch.zeros(Q, dtype=torch.bool, device=q.device)
        maxsim_all = torch.zeros(Q, device=q.device)
        margin_all = torch.zeros(Q, device=q.device)
        if len(self.vals) == 0:
            if return_maxsim:
                return out, exact, {"max_sim": maxsim_all, "sim_margin": margin_all,
                                    "exact_ambiguous": ambiguous}
            return out, exact
        qp = self._prep_query(q)
        N = self.keys.shape[0]
        kk = min(k, N)
        chunk = max(1, min(Q, max_elems // max(1, N)))
        for i in range(0, Q, chunk):
            sims = self._sim_chunk(qp[i:i + chunk], self.keys)   # (c, N)
            max_sim = sims.max(dim=1).values
            maxsim_all[i:i + chunk] = max_sim
            vals, idx = sims.topk(kk, dim=1)
            if kk >= 2:
                margin_all[i:i + chunk] = vals[:, 0] - vals[:, 1]
            w = torch.softmax(vals / temp, dim=1)
            tgt = self.vals[idx]
            out[i:i + chunk].scatter_add_(1, tgt, w)
            if thr is not None:
                ex = max_sim >= thr
                if ex.any():
                    # full-row tie scan: collect distinct targets among all rows
                    # within exact_margin of the row maximum; only a unique
                    # target may invoke the sharp exact override.
                    for local in torch.nonzero(ex, as_tuple=False).squeeze(1).tolist():
                        row_sims = sims[local]
                        band = row_sims >= (max_sim[local] - exact_margin)
                        tgt_set = torch.unique(self.vals[band])
                        if tgt_set.numel() == 1:
                            global_row = i + local
                            out[global_row] = 0.0
                            out[global_row, int(tgt_set[0])] = 1.0
                            exact[global_row] = True
                        else:
                            ambiguous[i + local] = True
        if return_maxsim:
            return out, exact, {"max_sim": maxsim_all, "sim_margin": margin_all,
                                "exact_ambiguous": ambiguous}
        return out, exact

    @torch.no_grad()
    def row_zmean(self, q, chunk=2048, max_elems=8_000_000):
        """Per-query zscore of top-1 vs rest (V2 zmean), float64 moments."""
        Q = q.shape[0]
        out = torch.zeros(Q, device=q.device)
        N = len(self.vals)
        if N <= 1 or Q == 0:
            return out
        qp = self._prep_query(q)
        chunk = max(1, min(Q, int(chunk), max_elems // max(1, N)))
        for i in range(0, Q, chunk):
            sims = self._sim_chunk(qp[i:i + chunk], self.keys).double()
            s1 = sims.max(dim=1).values
            total = sims.sum(dim=1)
            sumsq = (sims * sims).sum(dim=1)
            cnt = float(N - 1)
            mu = (total - s1) / cnt
            var = (sumsq - s1 * s1) / cnt - mu * mu
            var = torch.clamp(var, min=0.0)
            z = (s1 - mu) / torch.sqrt(torch.clamp(var, min=1e-12))
            z = torch.where(var < 1e-12, torch.zeros_like(z), z)
            out[i:i + chunk] = z.float()
        return out

    def __len__(self):
        return len(self.vals)

    # -------------------------------------------------------- persistence
    def save(self, path, meta=None, allow_protected_write=False,
             allow_migration_overwrite=False):
        """Serialize the store to disk (dense: fp16 keys; SDR: bit-packed uint8)."""
        path = Path(path)
        _ensure_writable_target(path, allow_protected_write=allow_protected_write)
        if self._migrated_from_dense and self._source_path is not None:
            try:
                same = Path(path).resolve() == Path(self._source_path).resolve()
            except Exception:
                same = False
            if same and not allow_migration_overwrite:
                raise ValueError(
                    f"refusing to overwrite dense source {path} with migrated SDR store; "
                    f"write to a new path or pass allow_migration_overwrite=True"
                )
        if path.parent and not path.parent.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
        vals = self.vals.detach().to("cpu").long()
        vals_out = vals.to(torch.int16) if (vals.numel() == 0 or
                                             (int(vals.min()) >= 0 and int(vals.max()) <= 32767)) else vals
        dids = self.doc_ids.detach().to("cpu").long()
        if dids.numel() == 0 or (int(dids.min()) >= -32768 and int(dids.max()) <= 32767):
            dids_out = dids.to(torch.int16)
        else:
            dids_out = dids
        surp = self.surprises.detach().to("cpu").float().clamp(0.0, 1.0)
        payload = {
            "version": 4,
            "dim": int(self.dim),
            "max_items": None if self.max_items is None else int(self.max_items),
            "max_items_origin": getattr(self, "cap_origin", "saved"),
            "max_items_saved": None if getattr(self, "cap_saved", self.max_items) is None
                                else int(getattr(self, "cap_saved", self.max_items)),
            "overflow": self.overflow,
            "key_mode": self.key_mode,
            "sdr_k": int(self.sdr_k),
            "vals": vals_out,
            "doc_ids": dids_out,
            "surprises": (surp * 255.0).round().to(torch.uint8),
            "surprises_u8": True,
            "meta": dict(meta or {}),
        }
        if self.key_mode == "sdr":
            payload["keys_packed"] = True
            payload["keys_shape"] = [int(self.keys.shape[0]), int(self.dim)]
            payload["keys"] = _pack_bits(self.keys.detach())
        else:
            payload["keys_packed"] = False
            payload["keys"] = self.keys.detach().to("cpu", torch.float16)
        _atomic_torch_save(payload, path)
        return str(path)

    @classmethod
    def load(cls, path, device="cpu", key_mode=None, sdr_k=None):
        """Rebuild an EpisodicMemory saved with save() (v2/v3/v4 payloads).

        Stored key_mode/sdr_k are authoritative for SDR stores; a conflicting
        requested sdr_k is recorded in `ignored_requested_sdr_k` and ignored.
        Loading dense with key_mode='sdr' migrates and sets `_migrated_from_dense`.
        """
        path = Path(path)
        try:
            ck = torch.load(path, map_location="cpu", weights_only=False)
        except Exception as e:
            raise RuntimeError(f"could not load episodic store {path}: {type(e).__name__}: {e}") from e
        dev = torch.device(device) if not isinstance(device, torch.device) else device
        if not isinstance(ck, dict) or "dim" not in ck or "vals" not in ck:
            raise ValueError(f"invalid episodic payload {path}: missing required fields")
        dim = int(ck["dim"])
        raw_cap = ck.get("max_items", 200000)
        max_items = None if raw_cap is None else int(raw_cap)
        cap_saved = ck.get("max_items_saved", max_items)
        cap_saved = None if cap_saved is None else int(cap_saved)
        cap_origin = str(ck.get("max_items_origin", "legacy"))
        overflow = str(ck.get("overflow", "raise")).lower()
        stored_mode = str(ck.get("key_mode", "dense")).lower()
        stored_k = int(ck.get("sdr_k", 64))
        warnings = []
        ignored_req_k = None
        if key_mode is not None:
            want_mode = str(key_mode).lower()
        else:
            want_mode = stored_mode
        if stored_mode == "sdr":
            want_mode = "sdr"
            if sdr_k is not None and int(sdr_k) != stored_k:
                ignored_req_k = int(sdr_k)
                warnings.append(f"requested sdr_k={int(sdr_k)} ignored; stored sdr_k={stored_k} is authoritative")
            want_k = stored_k
        else:
            want_k = int(sdr_k) if sdr_k else stored_k
        migrated_from_dense = (stored_mode != "sdr" and want_mode == "sdr")
        mem = cls(dim, dev, max_items=max_items, key_mode=want_mode, sdr_k=want_k,
                  overflow=overflow)
        mem.cap_saved = cap_saved
        mem.cap_origin = cap_origin
        mem.ignored_requested_sdr_k = ignored_req_k
        mem.load_warnings = list(warnings)
        mem._source_path = str(path.resolve())
        mem._migrated_from_dense = migrated_from_dense
        packed = bool(ck.get("keys_packed", False))
        if stored_mode == "sdr":
            if packed:
                keys = _unpack_bits(ck["keys"], dim, mem.sdr_dtype)
            else:
                keys = ck["keys"].to(mem.sdr_dtype)
        else:
            dense = ck["keys"].float()
            if dense.shape[0]:
                dense = dense / (dense.norm(dim=1, keepdim=True) + 1e-6)
            if want_mode == "sdr":
                keys = _sdr_binary(dense, want_k, dtype=mem.sdr_dtype)
            else:
                keys = dense
        mem.keys = keys.to(dev)
        mem.vals = ck["vals"].long().to(dev)
        mem.surprises = ck["surprises"].float().to(dev)
        if ck.get("surprises_u8", False):
            mem.surprises = mem.surprises / 255.0
        dids = ck.get("doc_ids")
        if dids is None:
            raise ValueError(f"invalid episodic payload {path}: missing doc_ids")
        dids = dids.long().to(dev)
        n = mem.vals.numel()
        if mem.keys.shape[0] != n or dids.numel() != n:
            raise ValueError(
                f"row-count mismatch in {path}: keys={mem.keys.shape[0]} vals={n} doc_ids={dids.numel()}"
            )
        if n and int(mem.vals.min()) < 0:
            raise ValueError(f"invalid episodic payload {path}: negative vals min={int(mem.vals.min())}")
        mem.doc_ids = dids
        ks_field = ck.get("keys_shape")
        if ks_field is not None:
            want_shape = [n, dim]
            if list(map(int, ks_field)) != want_shape:
                mem.load_warnings.append(f"keys_shape repaired: stored={ks_field} actual={want_shape}")
        mem.meta = dict(ck.get("meta") or {})
        return mem

    @torch.no_grad()
    def nearest(self, q, chunk=2048):
        """Best matching stored episode per query row: (stored vals, sims)."""
        Q = q.shape[0]
        if len(self.vals) == 0:
            return (torch.zeros(Q, dtype=torch.long, device=q.device),
                    torch.zeros(Q, device=q.device))
        qp = self._prep_query(q)
        best_sim = torch.full((Q,), -2.0, device=q.device)
        best_val = torch.zeros(Q, dtype=torch.long, device=q.device)
        for i in range(0, Q, chunk):
            sims = self._sim_chunk(qp[i:i + chunk], self.keys)
            s = sims.max(dim=1).values
            idx = (sims == s.unsqueeze(1)).to(torch.uint8).argmax(dim=1)
            best_sim[i:i + chunk] = s
            best_val[i:i + chunk] = self.vals[idx]
        return best_val, best_sim

    @torch.no_grad()
    def nearest_index(self, q, chunk=2048):
        """Like nearest(), but returns (episode index, stored val, sim) per query row."""
        Q = q.shape[0]
        if len(self.vals) == 0:
            z = torch.zeros(Q, dtype=torch.long, device=q.device)
            return z, z, torch.zeros(Q, device=q.device)
        qp = self._prep_query(q)
        best_idx = torch.zeros(Q, dtype=torch.long, device=q.device)
        best_val = torch.zeros(Q, dtype=torch.long, device=q.device)
        best_sim = torch.full((Q,), -2.0, device=q.device)
        for i in range(0, Q, chunk):
            sims = self._sim_chunk(qp[i:i + chunk], self.keys)
            s = sims.max(dim=1).values
            idx = (sims == s.unsqueeze(1)).to(torch.uint8).argmax(dim=1)
            best_sim[i:i + chunk] = s
            best_idx[i:i + chunk] = idx
            best_val[i:i + chunk] = self.vals[idx]
        return best_idx, best_val, best_sim

    @torch.no_grad()
    def topk_neighbors(self, q, k=8, max_elems=8_000_000):
        """Top-k episode indices and sims for each query row: (idx (Q,k), sims (Q,k))."""
        Q = q.shape[0]
        N = len(self.vals)
        if N == 0:
            return (torch.zeros(Q, 0, dtype=torch.long, device=q.device),
                    torch.zeros(Q, 0, device=q.device))
        qp = self._prep_query(q)
        kk = min(int(k), N)
        chunk = max(1, min(Q, max_elems // max(1, N)))
        idx_out = torch.zeros(Q, kk, dtype=torch.long, device=q.device)
        sim_out = torch.full((Q, kk), -2.0, device=q.device)
        for i in range(0, Q, chunk):
            sims = self._sim_chunk(qp[i:i + chunk], self.keys)
            v, idx = sims.topk(kk, dim=-1)
            idx_out[i:i + chunk] = idx
            sim_out[i:i + chunk] = v
        return idx_out, sim_out


def store_content_sha256(mem):
    """Canonical content digest of an EpisodicMemory (device/dtype independent).

    header = canonical JSON {dim,key_mode,sdr_k,n_rows,n_docs}
    body   = packed uint8 keys (SDR) or float32 dense keys, vals int64,
             doc_ids int64.  Order-sensitive; excludes surprises/meta.
    Stable across a load->save round-trip of unchanged content.
    """
    import hashlib
    import json as _json
    n = int(len(mem.vals))
    doc_ids = mem.doc_ids.detach().to("cpu").long().reshape(-1)
    vals = mem.vals.detach().to("cpu").long().reshape(-1)
    n_docs = int(torch.unique(doc_ids).numel()) if n else 0
    header = _json.dumps({
        "dim": int(mem.dim), "key_mode": str(mem.key_mode),
        "sdr_k": int(mem.sdr_k), "n_rows": n, "n_docs": n_docs,
    }, sort_keys=True, separators=(",", ":")).encode("utf-8")
    if mem.key_mode == "sdr":
        keys_bytes = _pack_bits(mem.keys.detach()).contiguous().numpy().tobytes()
    else:
        keys_bytes = mem.keys.detach().to("cpu", torch.float32).contiguous().numpy().tobytes()
    h = hashlib.sha256()
    h.update(header)
    h.update(keys_bytes)
    h.update(vals.numpy().tobytes())
    h.update(doc_ids.numpy().tobytes())
    return h.hexdigest()


def combine_probs(logits, mem_probs, alpha):
    """Mix cortical softmax with episodic distribution; alpha may be a scalar or (Q,) mask."""
    p_base = torch.softmax(logits, dim=-1)
    if torch.is_tensor(alpha) and alpha.dim() == 1:
        alpha = alpha.unsqueeze(1)
    return (1.0 - alpha) * p_base + alpha * mem_probs


# ------------------------------------------------------------- memory gate
GATE_FEATURES = ("max_sim", "sim_margin", "base_entropy", "base_margin",
                 "mem_top1", "mem_entropy", "agree")


class MemoryGate:
    """Learned per-position episodic gate: alpha_t = alpha_lo + (alpha_max - alpha_lo)*sigmoid(w·f_t + b).

    Replaces the fixed alpha=0.2 of LiveLearner._mix with a small logistic gate
    over cheap diagnostics of the two distributions at a position:
        max_sim      top-1 cosine similarity to the episodic neighbours
        sim_margin   top-1 minus top-2 neighbour similarity (match sharpness)
        base_entropy normalised entropy of the cortical softmax
        base_margin  cortical top-1 minus top-2 probability
        mem_top1     top-1 mass of the episodic distribution
        mem_entropy  normalised entropy of the episodic distribution
        agree        argmax(episodic) == argmax(cortex)
    Weights are fit on labelled positions (objective="margin" is a smooth
    surrogate of top-1; "ce" is the cross-entropy of the mixed distribution),
    with an L2 penalty on the standardised features. alpha_max keeps the blend
    below the sharp exact-recall path (exact_alpha=0.8), which is left untouched.
    """

    F = len(GATE_FEATURES)

    def __init__(self, w=None, b=-1.386, alpha_max=0.8, mean=None, std=None, alpha_lo=0.0):
        self.w = torch.zeros(self.F) if w is None else torch.as_tensor(w, dtype=torch.float).reshape(self.F)
        self.b = float(b)
        self.alpha_max = float(alpha_max)
        self.alpha_lo = float(alpha_lo)      # floor: alpha = lo + (max - lo) * sigmoid(z)
        self.mean = torch.zeros(self.F) if mean is None else torch.as_tensor(mean, dtype=torch.float).reshape(self.F)
        self.std = torch.ones(self.F) if std is None else torch.as_tensor(std, dtype=torch.float).reshape(self.F)

    @staticmethod
    @torch.no_grad()
    def features(logits, mem_probs, max_sim, sim_margin, eps=1e-9):
        """(Q, F) gate features from cortical logits and episodic probabilities."""
        p = torch.softmax(logits.float(), dim=-1)
        V = p.shape[-1]
        top2 = p.topk(2, dim=-1).values
        base_margin = top2[:, 0] - top2[:, 1]
        base_ent = -(p * (p + eps).log()).sum(-1) / math.log(V)
        m = mem_probs.float()
        m = m / m.sum(-1, keepdim=True).clamp_min(eps)   # empty rows stay uniform-zero
        mem_top1 = m.max(-1).values
        mem_ent = -(m * (m + eps).log()).sum(-1) / math.log(V)
        agree = (m.argmax(-1) == p.argmax(-1)).float()
        return torch.stack([max_sim.float(), sim_margin.float(), base_ent, base_margin,
                            mem_top1, mem_ent, agree], dim=-1)

    def z(self, feats):
        dev = feats.device
        fn = (feats.float() - self.mean.to(dev)) / (self.std.to(dev) + 1e-6)
        return fn @ self.w.to(dev) + self.b

    def alpha(self, feats):
        s = torch.sigmoid(self.z(feats))
        return self.alpha_lo + (self.alpha_max - self.alpha_lo) * s

    @classmethod
    def fit(cls, feats, p_base, p_mem, targets, alpha_max=0.8, alpha_init=0.2,
            l2=1e-3, steps=400, lr=0.1, alpha_lo=0.0, cols=None, objective="ce"):
        """Fit the gate on labelled positions.

        alpha = alpha_lo + (alpha_max - alpha_lo) * sigmoid(w·f + b); the floor
        keeps a minimum episodic blend where the gate is not confident enough to
        deviate from the fixed baseline. `cols` restricts the gate to a subset of
        gate features (others get w=0).
        objective="ce"     : cross-entropy of the mixed distribution (calibration)
        objective="margin" : softplus(max_other - p_target) of the mixed
                             distribution — a smooth surrogate of the 0-1 (top-1)
                             loss, which is what the blend is judged on.
        """
        f = feats.detach().float().cpu()
        pb = p_base.detach().float().cpu()
        pm = p_mem.detach().float().cpu()
        y = targets.detach().long().cpu()
        mean = f.mean(0); std = f.std(0).clamp_min(1e-6)
        fn = (f - mean) / std
        if cols is not None:
            keep = torch.zeros(f.shape[1], dtype=torch.bool)
            keep[list(cols)] = True
            fn = fn * keep.float()
        lo, hi = float(alpha_lo), float(alpha_max)
        a0 = min(max(float(alpha_init), lo + 1e-3), hi - 1e-3)
        s0 = (a0 - lo) / max(hi - lo, 1e-6)
        w = torch.zeros(f.shape[1], requires_grad=True)
        b = torch.tensor(math.log(s0 / (1.0 - s0)), dtype=torch.float, requires_grad=True)
        opt = torch.optim.Adam([w, b], lr=lr)
        rows = torch.arange(len(y))
        onehot = F.one_hot(y, num_classes=pb.shape[1]).bool()
        for _ in range(steps):
            a = lo + (hi - lo) * torch.sigmoid(fn @ w + b)
            mix = (1.0 - a).unsqueeze(1) * pb + a.unsqueeze(1) * pm
            if objective == "margin":
                p_y = mix[rows, y]
                other = mix.masked_fill(onehot, -1.0).max(-1).values
                loss = F.softplus(other - p_y).mean() + l2 * (w * w).sum()
            else:
                loss = -(mix.clamp_min(1e-12)[rows, y].log()).mean() + l2 * (w * w).sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        wd = w.detach()
        if cols is not None:
            wd = wd * keep.float()
        std = torch.where(keep.float() > 0, std, torch.ones_like(std)) if cols is not None else std
        mean = torch.where(keep.float() > 0, mean, torch.zeros_like(mean)) if cols is not None else mean
        return cls(w=wd, b=float(b.detach()), alpha_max=alpha_max,
                   mean=mean, std=std, alpha_lo=alpha_lo)

    def state(self):
        return {"features": list(GATE_FEATURES), "w": [round(float(v), 6) for v in self.w],
                "b": round(self.b, 6), "alpha_max": self.alpha_max, "alpha_lo": self.alpha_lo,
                "mean": [round(float(v), 6) for v in self.mean],
                "std": [round(float(v), 6) for v in self.std]}

    def save(self, path, extra=None):
        payload = dict(self.state())
        if extra:
            payload.update(extra)
        Path(path).write_text(json.dumps(payload, indent=1), encoding="utf-8")
        return str(path)

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(w=d["w"], b=d["b"], alpha_max=d["alpha_max"], mean=d["mean"], std=d["std"],
                   alpha_lo=d.get("alpha_lo", 0.0))


# ------------------------------------------------------------- live learner
class LiveLearner:
    def __init__(self, model, vocab, device, alpha=0.2, k=16, temp=0.08,
                 exact_thresh=2.0, exact_alpha=0.8, gate=None, sem_store=None, sem_beta=0.0):
        self.model = model
        self.vocab = vocab
        self.V = len(vocab)
        self.device = device
        self.memory = EpisodicMemory(TCFG["d_model"], device)
        self.drives = DriveSystem("balanced")
        self.alpha = alpha
        self.k = k
        self.temp = temp
        self.exact_thresh = exact_thresh
        self.exact_alpha = exact_alpha
        self.gate = gate           # optional MemoryGate; None -> fixed alpha
        self.sem_store = sem_store  # optional SemanticStore (slow semantic memory)
        self.sem_beta = float(sem_beta)   # third-term weight (0.0 = off)
        self.report = []
        self.replay = []          # (block_tensor_cpu, mean_surprise)

    def _mix(self, lg, h, ctx=None):
        """p = (1-a-b)*p_base + a*p_episodic + b*p_semantic.

        a is the fixed alpha, the learned gate, or the sharp exact-recall
        weight; b = self.sem_beta (opt-in third term, 0 by default) is applied
        only where the semantic store has a non-empty distribution for the
        context token `ctx` (last token id per position), and is clipped so
        a + b <= 1. With the default sem_store=None/sem_beta=0 the result is
        bit-identical to the original two-term mix.
        """
        if self.gate is not None:
            mp, exact, stats = self.memory.query_probs(
                h, self.V, k=self.k, temp=self.temp, exact_thresh=self.exact_thresh,
                return_maxsim=True)
            feats = MemoryGate.features(lg, mp, stats["max_sim"], stats["sim_margin"])
            alpha = torch.where(exact, torch.full_like(exact, self.exact_alpha, dtype=torch.float),
                                self.gate.alpha(feats))
        else:
            mp, exact = self.memory.query_probs(h, self.V, k=self.k, temp=self.temp,
                                               exact_thresh=self.exact_thresh)
            alpha = torch.where(exact, torch.full_like(exact, self.exact_alpha, dtype=torch.float),
                                torch.full_like(exact, self.alpha, dtype=torch.float))
        p_base = torch.softmax(lg, dim=-1)
        b = self.sem_beta
        if self.sem_store is not None and b > 0.0 and ctx is not None:
            p_sem = self.sem_store.probs(ctx.detach().cpu().long(), smooth=True)
            p_sem = p_sem.to(dtype=p_base.dtype, device=p_base.device)
            mass = p_sem.sum(-1, keepdim=True)
            has = (mass.squeeze(-1) > 0).to(dtype=p_base.dtype)
            p_sem = p_sem / mass.clamp_min(1e-9)
            b_row = torch.clamp(torch.minimum(torch.full_like(alpha, b),
                                              (1.0 - alpha).clamp_min(0.0)), min=0.0) * has
            a1 = alpha if alpha.dim() == 0 else alpha.unsqueeze(1)
            b1 = b_row if b_row.dim() == 0 else b_row.unsqueeze(1)
            return (1.0 - a1 - b1) * p_base + a1 * mp + b1 * p_sem
        if torch.is_tensor(alpha) and alpha.dim() == 1:
            alpha = alpha.unsqueeze(1)
        return (1.0 - alpha) * p_base + alpha * mp

    # ---- hidden states / probs for a batched list of sentences ----
    @torch.no_grad()
    def sentence_hidden(self, sents, bs=128, max_tokens=None, with_ctx=False):
        """Yield (hidden, next_token, logits_probs_of_next) flattened over sentences.

        with_ctx=True yields a 4th element: the context (previous) token id of
        each position, needed by the semantic third term in _mix.
        """
        self.model.eval()
        for i in range(0, len(sents), bs):
            chunk = sents[i:i + bs]
            Tm = max(len(s) for s in chunk) - 1
            ids = torch.zeros(len(chunk), Tm + 1, dtype=torch.long, device=self.device)
            lens = torch.tensor([len(s) for s in chunk])
            for j, s in enumerate(chunk):
                ids[j, :len(s)] = torch.tensor(s, device=self.device)
            h = self.model.hidden(ids[:, :-1])            # (B, T, d)
            logits = self.model.head(h)                   # (B, T, V+1)
            for j in range(len(chunk)):
                n = int(lens[j]) - 1
                if n <= 0:
                    continue
                if with_ctx:
                    yield h[j, :n], ids[j, 1:n + 1], logits[j, :n, :self.V], ids[j, :n]
                else:
                    yield h[j, :n], ids[j, 1:n + 1], logits[j, :n, :self.V]

    def read_book(self, sents, chunk_sents=64, write=True):
        """Stream sentences: predict with memory -> then write episodes.

        Returns batches of (hidden, target, base_logits) so caller can evaluate
        online accuracy and store episodes.
        """
        stats = {"n": 0, "ok_base": 0, "ok_mem": 0, "surprise_sum": 0.0}
        use_ctx = self.sem_store is not None and self.sem_beta > 0.0
        for i in range(0, len(sents), chunk_sents):
            chunk = sents[i:i + chunk_sents]
            hs, tgts, logits, ctxs = [], [], [], []
            for row in self.sentence_hidden(chunk, with_ctx=use_ctx):
                if use_ctx:
                    h, t, lg, ctx = row
                    ctxs.append(ctx)
                else:
                    h, t, lg = row
                hs.append(h); tgts.append(t); logits.append(lg)
            if not hs:
                continue
            h = torch.cat(hs, 0); tgt = torch.cat(tgts, 0); lg = torch.cat(logits, 0)
            ctx = torch.cat(ctxs, 0) if use_ctx else None
            n = tgt.shape[0]
            p_base = torch.softmax(lg, dim=-1)
            base_ok = (lg.argmax(-1) == tgt).sum().item()
            p_comb = self._mix(lg, h, ctx)
            mem_ok = (p_comb.argmax(-1) == tgt).sum().item()
            # surprise per position (from the base cortex)
            surprise = 1.0 - p_base[torch.arange(n, device=self.device), tgt]
            stats["n"] += n
            stats["ok_base"] += int(base_ok)
            stats["ok_mem"] += int(mem_ok)
            stats["surprise_sum"] += float(surprise.mean().item()) * n
            if write:
                self.memory.write(h, tgt, surprise)
                # store surprise-weighted replay blocks (128 tokens) from read text
                if n >= SEQ:
                    k = n // SEQ
                    blk = tgt[:k * SEQ].view(k, SEQ)
                    sur = surprise[:k * SEQ].view(k, SEQ).mean(1)
                    for b in range(k):
                        self.replay.append((blk[b].cpu(), float(sur[b])))
        return stats

    @torch.no_grad()
    def test_book(self, sents, use_memory=True, bs=128):
        """Teacher-forced top-1 on a book (usually its held-out 10%)."""
        self.model.eval()
        ok_base = ok_comb = n = 0
        use_ctx = use_memory and self.sem_store is not None and self.sem_beta > 0.0
        for row in self.sentence_hidden(sents, bs=bs, with_ctx=use_ctx):
            if use_ctx:
                h, t, lg, ctx = row
            else:
                h, t, lg = row
                ctx = None
            p_base = torch.softmax(lg, dim=-1)
            ok_base += int((lg.argmax(-1) == t).sum())
            if use_memory:
                pc = self._mix(lg, h, ctx)
                ok_comb += int((pc.argmax(-1) == t).sum())
            else:
                ok_comb += int((p_base.argmax(-1) == t).sum())
            n += t.shape[0]
        return (ok_base / max(n, 1), ok_comb / max(n, 1), n)

    @torch.no_grad()
    def recall(self, cue_ids, steps=24, sim_thresh=0.99):
        """Sharp episodic recall: continue a cue from the episodic store only.

        At each step the last hidden state of the current context is matched
        against the store; the stored next token of the nearest episode is
        emitted while the cosine similarity stays >= sim_thresh (i.e. while the
        context really was seen before). Stops at the end of the stored
        sentence / when memory no longer recognises the context.
        Returns (emitted token ids, per-step sims).
        """
        self.model.eval()
        ids = [int(i) for i in cue_ids if 0 <= int(i) < self.V]
        out, sims = [], []
        if not ids or len(self.memory) == 0:
            return out, sims
        max_ctx = int(TCFG["ctx"])
        for _ in range(steps):
            window = ids[-(max_ctx - 1):]
            x = torch.tensor([window], dtype=torch.long, device=self.device)
            h = self.model.hidden(x)[0, -1]
            val, sim = self.memory.nearest(h.unsqueeze(0))
            s = float(sim[0].item())
            if s < sim_thresh:
                break
            nxt = int(val[0].item())
            out.append(nxt); sims.append(s)
            ids.append(nxt)
        return out, sims

    # ------------------------------------------------------------- sleep
    def _set_trainable(self, adapt_blocks=None):
        """Select the parameters sleep may adapt; returns the trainable list.

        adapt_blocks=None     -> whole model (default, original behaviour).
        adapt_blocks=k        -> freeze lower transformer blocks, token/position
                                 embeddings; only the top k blocks, the final
                                 LayerNorm and the tied output head (tok.weight)
                                 stay plastic (layer-selective sleep).
        adapt_blocks="head"   -> only ln_f + the tied head/embedding (tok.weight).
        adapt_blocks="topK_nh"-> top K blocks + ln_f, embedding/head frozen
                                 (e.g. "top1_nh", "top2_nh").
        """
        model = self.model
        if adapt_blocks is None:
            for p in model.parameters():
                p.requires_grad_(True)
            return [p for p in model.parameters() if p.requires_grad]
        mode = str(adapt_blocks)
        head = True
        if mode.endswith("_nh"):
            head = False
            mode = mode[:-3]
        for p in model.parameters():
            p.requires_grad_(False)
        if mode == "head":
            for p in model.ln_f.parameters():
                p.requires_grad_(True)
            model.tok.weight.requires_grad_(True)
            return [p for p in model.parameters() if p.requires_grad]
        if mode.startswith("top"):
            mode = mode[3:]
        layers = list(model.blocks.layers)
        n_layers = len(layers)
        k = max(1, min(int(mode), n_layers))
        for layer in layers[n_layers - k:]:
            for p in layer.parameters():
                p.requires_grad_(True)
        for p in model.ln_f.parameters():
            p.requires_grad_(True)
        if head:
            model.tok.weight.requires_grad_(True)      # tied output head
        return [p for p in model.parameters() if p.requires_grad]

    def sleep(self, old_val_sents, new_test_sents, steps=120, lr=1e-4, batch=8,
              surprise_frac=0.4, old_ratio=2, tol=0.002, device=None,
              adapt_blocks=None, semantic=None, replay_priority=1.0, anchor=0.0,
              old_weight=None, select="high", diag_sents=None, early_stop=False,
              eval_every=10, rng_seed=None):
        """Consolidate the most surprising episodes + old replay into weights.

        adapt_blocks=None adapts the whole model (default). adapt_blocks=k keeps
        the lower transformer blocks frozen and adapts only the top k blocks,
        ln_f and the tied head (layer-selective sleep).
        semantic: optional SemanticStore; high-confidence/high-surprise episodes
        are distilled into it (slow semantic memory) during this sleep.
        replay_priority: affect/drive-driven replay quota multiplier (e.g.
        Affect.replay_priority(); 1.0 = neutral). It scales how much of the day's
        episode buffer is selected for replay (0.25..1.0 of the buffer).
        anchor: L2-SP penalty weight (opt-in, 0.0 = off): loss += anchor *
        ||theta - theta_before_sleep||^2 over the trainable params, which keeps
        consolidated weights close to the pretrained cortex (protects old
        knowledge more gently than rehearsal alone).
        old_weight: opt-in true rehearsal ratio (None = default alternating
        one-step-new / one-step-old loop, unchanged). When set in [0, 1], each
        step takes ONE update on the weighted loss
        (1-w)*CE(new blocks) + w*CE(old blocks), so w really is the old:new
        gradient weight (old_ratio only changes the number of old blocks
        averaged in the old batch). w=0.0 is pure new-book consolidation.
        select: which end of the surprise-sorted replay buffer is replayed;
        "high" (default, most surprising first), "low" (routine blocks first)
        or "random".
        diag_sents: optional list of sentences (e.g. a sample of the read text)
        for diagnostic train-set top-1 before/after the raw update (None = off).
        early_stop: opt-in (default off). Hold out every 10th new block as an
        internal validation slice; every `eval_every` steps measure its top-1
        (and CE) in eval mode and keep the best trainable-parameter snapshot,
        restoring it at the end. Stops consolidation at the generalisation peak
        of the read text instead of overfitting it.
        rng_seed: optional seed for the batch-sampling RNG (None = continue the
        caller's RNG state, the original behaviour).
        Guarded: if old-knowledge top-1 drops more than tol, rollback weights.
        """
        dev = self.device
        if rng_seed is not None:
            torch.manual_seed(int(rng_seed))
        before_old, _, _ = self.test_book(old_val_sents, use_memory=True)
        before_new = self.test_book(new_test_sents, use_memory=True)[1]

        if not self.replay:
            return {"skipped": True}
        if select == "random":
            torch.manual_seed(0)
            self.replay = [self.replay[i] for i in torch.randperm(len(self.replay)).tolist()]
        else:
            self.replay.sort(key=lambda x: x[1], reverse=(select != "low"))
        priority = max(0.25, float(replay_priority))
        eff_frac = max(0.05, min(1.0, surprise_frac * priority))
        n_new = max(1, int(len(self.replay) * eff_frac))
        new_blocks = torch.stack([b for b, s in self.replay[:n_new]])      # (n, SEQ)
        # opt-in internal validation slice for early stopping (every 10th block)
        val_blocks = None
        if early_stop and len(new_blocks) >= 10:
            vmask = torch.arange(len(new_blocks)) % 10 == 9
            val_blocks = new_blocks[vmask].to(dev)
            new_blocks = new_blocks[~vmask]
        old_stream = getattr(self, "old_stream", None)
        g = torch.Generator().manual_seed(0)
        if old_stream is not None and len(old_stream) > SEQ + 1:
            old_sel = None
        else:
            old_blocks = torch.stack(self.old_replay_blocks) if self.old_replay_blocks else new_blocks
            old_sel = old_blocks[torch.randperm(len(old_blocks))[:max(1, old_ratio * len(new_blocks))]]

        snap = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
        self.model.train()
        params = self._set_trainable(adapt_blocks)
        n_trainable = int(sum(p.numel() for p in params))
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
        anchor_w = float(anchor)
        anchors = [p.detach().clone() for p in params] if anchor_w > 0.0 else None

        old_base_before = self.test_book(old_val_sents, use_memory=False)[0]
        new_base_before = self.test_book(new_test_sents, use_memory=False)[0]
        diag_before = (self.test_book(diag_sents, use_memory=False)[0]
                       if diag_sents is not None else None)
        try:
            weighted = old_weight is not None
            w_old = float(old_weight) if weighted else 0.0
            best_val = (-1.0, -1e9)
            best_state = None
            n_val_evals = 0

            def _val_metrics():
                if val_blocks is None:
                    return None
                was_training = self.model.training
                self.model.eval()
                ok = tot = 0
                ce_sum = 0.0
                with torch.no_grad():
                    for vb in val_blocks:
                        lg = self.model(vb[:-1].unsqueeze(0))[0]
                        ok += int((lg.argmax(-1) == vb[1:]).sum())
                        tot += int(vb[1:].numel())
                        ce_sum += float(F.cross_entropy(lg, vb[1:]).item())
                if was_training:
                    self.model.train()
                return ok / max(tot, 1), ce_sum / max(len(val_blocks), 1)
            def _after_step(step):
                nonlocal best_val, best_state, n_val_evals
                if val_blocks is None:
                    return
                if (step + 1) % eval_every != 0 and step != steps - 1:
                    return
                top1, ce = _val_metrics()
                n_val_evals += 1
                key = (round(top1, 5), -round(ce, 5))
                if key > best_val:
                    best_val = key
                    best_state = [p.detach().clone() for p in params]
            n_train = len(new_blocks)
            for step in range(steps):
                idx = torch.randint(0, n_train, (batch,))
                xb = new_blocks[idx].to(dev)
                if old_sel is None:
                    starts = torch.randint(0, len(old_stream) - SEQ, (batch * old_ratio,), generator=g)
                    xb_old = torch.stack([old_stream[s:s + SEQ] for s in starts.tolist()]).to(dev)
                else:
                    xb_old = old_sel[torch.randint(0, len(old_sel), (batch * old_ratio,))].to(dev)
                if weighted:
                    loss = None
                    if w_old < 1.0:
                        logits = self.model(xb[:, :-1])
                        loss = (1.0 - w_old) * F.cross_entropy(
                            logits.reshape(-1, self.V + 1), xb[:, 1:].reshape(-1))
                    if w_old > 0.0:
                        logits_o = self.model(xb_old[:, :-1])
                        ce_o = F.cross_entropy(logits_o.reshape(-1, self.V + 1),
                                               xb_old[:, 1:].reshape(-1))
                        loss = w_old * ce_o if loss is None else loss + w_old * ce_o
                    if anchors is not None:
                        reg = sum(((p - p0) ** 2).sum() for p, p0 in zip(params, anchors))
                        loss = loss + anchor_w * reg
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step()
                else:
                    for blk in (xb, xb_old):
                        x_in = blk[:, :-1]
                        y = blk[:, 1:]
                        logits = self.model(x_in)
                        loss = F.cross_entropy(logits.reshape(-1, self.V + 1), y.reshape(-1))
                        if anchors is not None:
                            reg = sum(((p - p0) ** 2).sum() for p, p0 in zip(params, anchors))
                            loss = loss + anchor_w * reg
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(params, 1.0)
                        opt.step()
                _after_step(step)
            if best_state is not None:
                with torch.no_grad():
                    for p, s in zip(params, best_state):
                        p.copy_(s)
        finally:
            for p in self.model.parameters():          # never leave the model frozen
                p.requires_grad_(True)

        old_base_after = self.test_book(old_val_sents, use_memory=False)[0]
        new_base_after = self.test_book(new_test_sents, use_memory=False)[0]
        diag_after = (self.test_book(diag_sents, use_memory=False)[0]
                      if diag_sents is not None else None)
        raw_old, raw_new = old_base_after, new_base_after
        after_old = old_base_after
        accepted = True
        if after_old < old_base_before - tol:
            self.model.load_state_dict(snap)
            old_base_after, new_base_after = old_base_before, new_base_before
            accepted = False
        after_old, _, _ = self.test_book(old_val_sents, use_memory=True)
        after_new = self.test_book(new_test_sents, use_memory=True)[1]
        old_count = int(old_ratio * len(new_blocks))
        sem_info = None
        if semantic is not None:
            # semantic consolidation: selected episodes -> slow semantic store
            sem_info = dict(semantic.consolidate(self.memory.vals.detach().cpu(),
                                                 self.memory.surprises.detach().cpu()))
            sem_info["eval"] = semantic.evaluate(new_test_sents)
        return {"skipped": False, "steps": steps, "lr": lr,
                "replay_priority": priority, "surprise_frac": round(eff_frac, 4),
                "anchor": anchor_w, "old_weight": old_weight, "select": select,
                "early_stop": early_stop, "val_evals": n_val_evals,
                "val_best_top1": best_val[0] if n_val_evals else None,
                "val_best_ce": round(-best_val[1], 5) if n_val_evals else None,
                "new_blocks": int(n_new), "old_blocks": old_count,
                "adapt_blocks": adapt_blocks, "trainable_params": n_trainable,
                "old_base_before": old_base_before, "old_base_after": old_base_after,
                "new_base_before": new_base_before, "new_base_after": new_base_after,
                "raw_old_after": raw_old, "raw_new_after": raw_new,
                "diag_before": diag_before, "diag_after": diag_after,
                "new_with_memory": after_new, "accepted": accepted,
                "semantic": sem_info}

    def prepare_old_replay(self, pretrain_sents, n_blocks=512, seed=0):
        """Keep the full old-experience stream for unbiased rehearsal sampling."""
        stream = []
        for s in pretrain_sents:
            stream.extend(s)
        self.old_stream = torch.tensor(stream, dtype=torch.long)
        self.old_replay_blocks = None

    def update_drives(self, stats, accuracy, novelty=1.0, repetition=0.0):
        d = self.drives
        surprise = stats.get("surprise_sum", 0.0) / max(stats.get("n", 1), 1)
        d.curiosity = min(1.0, max(0.0, d.curiosity + 0.15 * surprise + 0.05 * novelty - 0.01))
        d.boredom = min(1.0, max(0.0, d.boredom + 0.05 * (1.0 - surprise) - 0.10 * novelty
                                  - 0.05 * surprise))
        d.knowledge = min(1.0, max(0.0, d.knowledge + 0.05 * accuracy - 0.005))
        return d.get_state()


# ------------------------------------------------------------------- main
def pretrain_base(train_sents, val_sents, epochs, device, path=BASE_CKPT):
    torch.manual_seed(0); random.seed(0)
    V = len(set(range(VOCAB_SIZE)))
    blocks = make_blocks(train_sents, VOCAB_SIZE, SEQ).to(device)
    n = blocks.shape[0]
    model = TransformerLM(VOCAB_SIZE, TCFG).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=TCFG["lr"], weight_decay=TCFG["weight_decay"])
    steps_per_epoch = math.ceil(n / TCFG["batch"])
    total = max(1, epochs * steps_per_epoch)
    warm = max(1, int(0.05 * total))
    step = 0
    print(f"[pretrain] {len(train_sents)} train sents -> {n} blocks, {epochs} epochs")
    for ep in range(epochs):
        perm = torch.randperm(n, device=device)
        ls = 0.0; nb = 0
        for i in range(0, n, TCFG["batch"]):
            idx = perm[i:i + TCFG["batch"]]
            xb, yb = blocks[idx, :-1], blocks[idx, 1:]
            lr = (TCFG["lr"] * (step + 1) / warm if step < warm
                  else TCFG["lr"] * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm))))
            for g in opt.param_groups:
                g["lr"] = lr
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(xb)
                loss = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE + 1), yb.reshape(-1))
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ls += loss.item(); nb += 1; step += 1
        acc1, acc5 = evaluate(model, val_sents, VOCAB_SIZE, TCFG["ctx"], device)
        print(f"  base epoch {ep+1}: loss {ls/nb:.3f} val top-1 {acc1*100:.1f}% top-5 {acc5*100:.1f}%")
    torch.save({"cfg": TCFG, "vocab": None, "state": {k: v.detach().cpu() for k, v in model.state_dict().items()}},
               path)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pretrain", type=int, default=0, help="epochs to pretrain base if live_base.pt missing")
    ap.add_argument("--books", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=25000)
    ap.add_argument("--alpha", type=float, default=0.2)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--temp", type=float, default=0.08)
    ap.add_argument("--sleep-steps", type=int, default=120)
    ap.add_argument("--replay-priority", type=float, default=1.0,
                    help="affect/drive replay quota multiplier for sleep (1.0 neutral)")
    ap.add_argument("--no-sleep", action="store_true")
    ap.add_argument("--device", type=str, default=None)
    args = ap.parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(0); random.seed(0)

    books = parse_books()
    pretrain_books, stream_books = books[:PRETRAIN_DOCS], books[PRETRAIN_DOCS:]
    vocab, w2i = build_vocab(pretrain_books)
    # encode: pretrain 90/10 per book; stream books capped
    pre_train, pre_val = [], []
    for b in pretrain_books:
        eb = encode_book(b, w2i)
        if len(eb) < 5: continue
        k = int(len(eb) * 0.9)
        pre_train += eb[:k]; pre_val += eb[k:]
    stream_enc = []
    for b in stream_books:
        eb = encode_book(b, w2i)
        tok = sum(map(len, b))
        kept = sum(len(s) for s in eb)
        if len(eb) >= 100 and kept >= 15000 and kept / max(tok, 1) >= 0.65:
            stream_enc.append(eb)
    print(f"[data] vocab {len(vocab)} | pretrain {len(pre_train)} sents ({sum(map(len,pre_train))} tok) | "
          f"old-val {len(pre_val)} sents | stream books {len(stream_enc)}")

    if BASE_CKPT.exists():
        ck = torch.load(BASE_CKPT, map_location="cpu", weights_only=False)
        model = TransformerLM(len(vocab), ck["cfg"]); model.load_state_dict(ck["state"])
        device_str = str(device)
        model = model.to(device)
        print(f"[base] loaded {BASE_CKPT}")
    else:
        if args.pretrain <= 0:
            print("no live_base.pt and --pretrain 0; use --pretrain 2 to train base first")
            return
        model = pretrain_base(pre_train, pre_val, args.pretrain, device)

    live = LiveLearner(model, vocab, device, alpha=args.alpha, k=args.k, temp=args.temp)
    print(f"[live] alpha={live.alpha} k={live.k} temp={live.temp} device={device}")
    live.prepare_old_replay(pre_train, n_blocks=512)
    all_test = []

    for bi, book in enumerate(stream_enc[:args.books]):
        # read first 90% (capped), test on the held-out last 10% of the book
        n = len(book)
        k = max(1, int(n * 0.9))
        test = book[k:k + max(20, (args.max_tokens // 10) // 15)]
        read, tot = [], 0
        for s in book[:k]:
            if tot >= int(args.max_tokens * 0.9):
                break
            read.append(s); tot += len(s)
        print(f"\n=== stream book {bi+1}: {len(read)} read sents, {len(test)} test sents, "
              f"{sum(map(len,read))} read tokens ===")
        base_before, comb_before, ntest = live.test_book(test, use_memory=True)
        # read with memory write
        t0 = time.time()
        st = live.read_book(read, write=True)
        read_acc = st["ok_mem"] / max(st["n"], 1)
        read_acc_base = st["ok_base"] / max(st["n"], 1)
        base_after, comb_after, _ = live.test_book(test, use_memory=True)
        print(f"  base top-1 on test: {base_before*100:.1f}% | with episodic: {comb_before*100:.1f}%"
              f"  (before reading; memory episodes={len(live.memory)})")
        print(f"  read-set: base {read_acc_base*100:.1f}% -> episodic {read_acc*100:.1f}%  "
              f"| mean surprise {st['surprise_sum']/max(st['n'],1):.3f}  ({time.time()-t0:.1f}s)")
        print(f"  base top-1 on test after reading: {base_after*100:.1f}% | "
              f"with episodic: {comb_after*100:.1f}%")
        # verbatim recall of text it just read (sharp k=1 recall mode)
        if len(read) >= 100:
            saved = (live.k, live.temp, live.alpha, live.exact_thresh)
            live.k, live.temp, live.alpha, live.exact_thresh = 1, 0.01, 0.8, 2.0
            rb, rc, _ = live.test_book(read[:400], use_memory=True)
            live.k, live.temp, live.alpha, live.exact_thresh = saved
            print(f"  verbatim recall on read text: base {rb*100:.1f}% -> episodic {rc*100:.1f}%")
        drives = live.update_drives(st, accuracy=comb_after, novelty=1.0, repetition=0.0)
        print(f"  drives: {drives}")
        live.report.append({
            "book": bi + 1, "read_tokens": int(tot), "test_tokens": int(ntest),
            "base_test": round(base_after, 4), "episodic_test": round(comb_after, 4),
            "recall_base": round(rb, 4) if len(read) >= 100 else None,
            "recall_episodic": round(rc, 4) if len(read) >= 100 else None,
            "mean_surprise": round(st["surprise_sum"] / max(st["n"], 1), 4),
            "drives": drives, "episodes": len(live.memory),
        })
        all_test.extend(test)

    # ---- sleep once after the day's reading (consolidate surprises + old rehearsal) ----
    if not args.no_sleep and all_test:
        frac = min(0.8, 0.4 + 0.3 * live.drives.curiosity)
        r = live.sleep(pre_val[:4000], all_test, steps=args.sleep_steps, lr=3e-5, batch=8,
                       old_ratio=4, surprise_frac=frac, tol=0.005, device=device,
                       replay_priority=args.replay_priority)
        live.report.append({"sleep": r})
        print(f"\n=== sleep after {min(args.books, len(stream_enc))} books ===")
        print(f"  replay: {r.get('new_blocks')} surprising new blocks + {r.get('old_blocks')} old blocks, "
              f"{r.get('steps')} steps lr {r.get('lr')}")
        print(f"  old-knowledge base top-1: {r['old_base_before']*100:.2f}% -> {r['old_base_after']*100:.2f}%"
              f" (raw {r['raw_old_after']*100:.2f}%)  accepted={r['accepted']}")
        print(f"  new-book base top-1:      {r['new_base_before']*100:.2f}% -> {r['new_base_after']*100:.2f}%"
              f" (raw {r['raw_new_after']*100:.2f}%) | with episodic {r['new_with_memory']*100:.2f}%")

    REPORT.write_text(json.dumps({"drives": live.drives.get_state(), "report": live.report}, indent=1))
    print("\n[done] report written to", REPORT)


if __name__ == "__main__":
    main()
