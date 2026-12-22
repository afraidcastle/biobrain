"""cortex_v2.py — runtime for the own BPE cortex (own-trained transformer).

Provides what the GPT-2 arm had in pretrained_brain.py, but for a checkpoint
trained by train_cortex.py on corpus_v2 BPE tokens:

  OwnCortex        model + BPE tokenizer (byte-level, vocab 4k/8k), hidden_logits
  OwnBrain         two-speed brain over OwnCortex: SDR EpisodicMemory with
                   per-episode doc provenance, read_tokens/read_text, recall_text,
                   generate_text, retrieve_sources, ask; save/load to
                   cortex_v2/episodic_memory_{tag}.pt
  TokenBridgeStore token-level slow/semantic bridge: top-k next-token
                   transitions per BPE token built from corpus train tokens
                   (the BPE successor of MemoryBridge/SemanticStore)

The migration script `migrate_cortex.py` builds the artifacts for a checkpoint.
"""
import hashlib
import json
import os
import time
import uuid
from pathlib import Path

import numpy as np
import torch

from live import (EpisodicMemory, _ensure_writable_target, _fsync_parent_dir,
                  _pack_bits, _replace_with_retry, protected_artifact_reason,
                  store_content_sha256)
from train_cortex import load_checkpoint

ROOT = Path(__file__).resolve().parent
C2 = ROOT / "corpus_v2"
_UNSET = object()


def _own_manifest_path(path):
    """Sidecar manifest for an OwnBrain save (never aliases the primary path)."""
    return Path(str(path) + ".manifest.json")


def _own_exact_path(path):
    """Companion sidecar for the exact verbatim channel of an OwnBrain save."""
    return Path(str(path) + ".exact.pt")


def _own_span_path(path):
    """Companion sidecar for an optional span channel (reserved for Phase 2)."""
    return Path(str(path) + ".span.pt")


def _sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _jsonable(obj):
    """Recursively coerce provenance metadata to JSON-safe values."""
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if torch.is_tensor(obj):
        return obj.detach().cpu().tolist()
    return str(obj)


def _canonical_docs_sha256(docs):
    blob = json.dumps(_jsonable(docs), sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _ensure_docs_text_provenance(docs):
    """Attach text length/digest/source to doc metadata that carries text."""
    for _d, info in (docs or {}).items():
        if not isinstance(info, dict) or "text" not in info:
            continue
        text = str(info.get("text") or "")
        info.setdefault("n_chars", len(text))
        info.setdefault("text_sha256", hashlib.sha256(text.encode("utf-8")).hexdigest())
        info.setdefault("text_source", "stored_prefix_only")
    return docs


def _per_doc_rows(mem):
    out = {}
    if mem is None or len(mem) == 0 or not hasattr(mem, "doc_ids"):
        return out
    dids = mem.doc_ids.detach().cpu().long()
    uniq, counts = torch.unique(dids, return_counts=True)
    for d, c in zip(uniq.tolist(), counts.tolist()):
        out[str(int(d))] = int(c)
    return out


def _atomic_write_json(payload, path, allow_protected_write=False):
    path = Path(path)
    _ensure_writable_target(path, allow_protected_write=allow_protected_write)
    path.parent.mkdir(parents=True, exist_ok=True)
    blob = json.dumps(payload, indent=1, ensure_ascii=False)
    # round-trip validation before touching the target
    json.loads(blob)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex}")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(blob)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
        _replace_with_retry(tmp, path)
        _fsync_parent_dir(path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return str(path)


def _channel_info(path, rows, kind, key_mode=None, sdr_k=None, max_items=None, dim=None,
                  content_sha256=None, generation=None, per_doc_rows=None,
                  max_items_origin=None):
    path = Path(path)
    return {
        "kind": kind,
        "file": path.name,
        "sha256": _sha256_file(path),
        "content_sha256": content_sha256,
        "generation": generation,
        "bytes": int(path.stat().st_size),
        "rows": int(rows),
        "key_mode": key_mode,
        "sdr_k": None if sdr_k is None else int(sdr_k),
        "max_items": None if max_items is None else int(max_items),
        "max_items_origin": max_items_origin,
        "dim": None if dim is None else int(dim),
        "per_doc_rows": per_doc_rows or {},
    }


def _respect_capacity(mem, requested, set_cap=False, truncate=False,
                      strict_capacity=False, warnings=None):
    """Capacity precedence for a loaded store (V1 Q1/Q2 consensus).

    - set_cap=False (default): ignore requested; keep saved cap exactly
      (None stays unbounded).  Optional warning / strict_capacity error.
    - set_cap=True, truncate=False: eff = None if requested is None else
      max(requested, len(mem)); origin='requested'.
    - set_cap=True, truncate=True: eff = requested (may be < len); drops oldest
      rows; origin='truncated'.
    Never silently lowers/wipes a saved cap.
    """
    saved = None if getattr(mem, "max_items", None) is None else int(mem.max_items)
    orig_origin = getattr(mem, "cap_origin", None)
    mem.cap_saved = saved
    if not set_cap:
        if requested is not None:
            msg = (f"capacity request max_items={requested} ignored on loaded store "
                   f"(saved max_items={saved}); pass set_cap=True to override")
            if warnings is not None:
                warnings.append(msg)
            if strict_capacity:
                raise ValueError(msg)
        mem.max_items = saved
        if orig_origin in ("pruned", "truncated", "session"):
            mem.cap_origin = orig_origin
        else:
            mem.cap_origin = "saved" if saved is not None else "unbounded"
        return mem.max_items
    if truncate:
        eff = None if requested is None else max(0, int(requested))
        if eff is not None and len(mem) > eff:
            drop = len(mem) - eff
            mem.keys = mem.keys[drop:].clone()
            mem.vals = mem.vals[drop:].clone()
            mem.surprises = mem.surprises[drop:].clone()
            mem.doc_ids = mem.doc_ids[drop:].clone()
            if warnings is not None:
                warnings.append(f"truncated {drop} oldest rows to max_items={eff}")
        mem.max_items = eff
        mem.cap_origin = "truncated"
        return eff
    if requested is None:
        eff = None
    else:
        req = int(requested)
        if req < 0:
            raise ValueError(f"max_items must be None or >= 0, got {req}")
        eff = max(req, len(mem))
    mem.max_items = eff
    mem.cap_origin = "requested"
    return eff


def find_tokenizer(cfg, tokenizer_path=None, root=ROOT):
    """Locate the tokenizer JSON for a checkpoint config (portable paths)."""
    cands = []
    if tokenizer_path:
        cands.append(Path(tokenizer_path))
    data_dir = cfg.get("data_dir")
    if data_dir:
        p = Path(data_dir)
        p = p if p.is_absolute() else (root / p)
        meta_p = p / "meta.json"
        if meta_p.exists():
            try:
                mt = json.loads(meta_p.read_text(encoding="utf-8"))
                tp = mt.get("tokenizer")
                if tp:
                    cands.append(Path(tp))
                    cands.append(root / "corpus_v2" / Path(str(tp)).name)
            except Exception:
                pass
    V = int(cfg.get("vocab_size", 0))
    for p in cands:
        if p.exists():
            return p
    for p in sorted((root / "corpus_v2").glob("bpe_*.json")):
        try:
            from tokenizers import Tokenizer
            if int(Tokenizer.from_file(str(p)).get_vocab_size()) == V:
                return p
        except Exception:
            continue
    if V == 4096 and (root / "corpus_v2" / "bpe_4k.json").exists():
        return root / "corpus_v2" / "bpe_4k.json"
    if V == 8192 and (root / "corpus_v2" / "bpe_8k.json").exists():
        return root / "corpus_v2" / "bpe_8k.json"
    raise FileNotFoundError(f"no tokenizer found for vocab {V}")


class OwnCortex:
    def __init__(self, checkpoint_path, tokenizer_path=None, device=None,
                 lora_path=None, auto_lora=True):
        self.checkpoint_path = str(checkpoint_path)
        self.model, self.ck = load_checkpoint(checkpoint_path, device=device)
        # Release dead training state retained by the checkpoint (optimizer ~270 MB)
        for _dead in ("optimizer", "eval"):
            self.ck.pop(_dead, None)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self.cfg = dict(self.model.cfg)
        self.device = next(self.model.parameters()).device
        self.d = int(self.cfg["d_model"])
        self.V = int(self.cfg["vocab_size"])
        self.ctx = int(self.cfg["ctx"])
        self.max_ctx = self.ctx
        self.tok_path = find_tokenizer(self.cfg, tokenizer_path)
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(str(self.tok_path))
        if int(self.tok.get_vocab_size()) != self.V:
            raise ValueError(f"tokenizer vocab {self.tok.get_vocab_size()} != model vocab {self.V}")
        self.name = self.cfg.get("name", Path(checkpoint_path).stem)
        # optional sleep-consolidated LoRA adapter (sibling sleep_lora.pt by default)
        self.lora_loaded = False
        self.lora_path = None
        self.lora_meta = {}
        self.lora_error = None
        try:
            cand = None
            if lora_path is not None:
                p = Path(lora_path)
                cand = p if p.exists() else None
            elif auto_lora:
                base = Path(checkpoint_path)
                for p in (base.parent / "sleep_lora.pt",
                          ROOT / base.parent / "sleep_lora.pt"):
                    if p.exists():
                        cand = p
                        break
            if cand is not None and cand.exists():
                from sleep_cortex import load_lora_own
                meta = load_lora_own(self.model, str(cand))
                for p in self.model.parameters():
                    p.requires_grad_(False)
                self.model.eval()
                self.lora_loaded = True
                self.lora_path = str(cand)
                self.lora_meta = dict(meta or {})
        except Exception as e:
            self.lora_error = f"{type(e).__name__}: {e}"

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids):
        return self.tok.decode([int(i) for i in ids])

    def hidden_logits(self, ids):
        return self.model.hidden_logits(ids)


class OwnBrain:
    """Two-speed brain (cortex + SDR episodic memory + provenance) for OwnCortex."""

    def __init__(self, cortex: OwnCortex, memory_path=None, max_items=None,
                 alpha=0.2, k=16, temp=0.08, key_mode="sdr", sdr_k=None,
                 semantic_path=None, gate_threshold=0.65,
                 exact_memory_path=None, exact_sim_thresh=0.97,
                 set_cap=False, truncate=False, strict_capacity=False,
                 allow_missing=False, strict_manifest=False,
                 gate_feature="margin38", allow_protected_write=False,
                 gate_thresholds_by_len=None,
                 span_memory_path=None, span_min_suffix=12):
        self.cortex = cortex
        self.allow_protected_write = bool(allow_protected_write)
        self.alpha = float(alpha)
        self.k = int(k)
        self.temp = float(temp)
        self.gate_threshold = None if gate_threshold is None else float(gate_threshold)
        feat = str(gate_feature or "margin38").lower()
        if feat not in ("margin38", "m28", "zmean", "top1_mean", "top1"):
            raise ValueError(f"unknown gate_feature {gate_feature!r}")
        self.gate_feature = feat
        self.gate_thresholds_by_len = dict(gate_thresholds_by_len or {})
        self.last_gate_error = None
        self.key_mode = "sdr" if str(key_mode).lower() == "sdr" else "dense"
        self.requested_sdr_k = sdr_k
        self.sdr_k = 64 if sdr_k is None else int(sdr_k)
        self.requested_max_items = max_items
        self.memory = EpisodicMemory(cortex.d, cortex.device, max_items=max_items,
                                     key_mode=self.key_mode, sdr_k=self.sdr_k,
                                     overflow="raise")
        self.memory.cap_origin = "created_unbounded" if max_items is None else "created"
        self.memory.cap_saved = self.memory.max_items
        self.docs = {}
        self.next_doc_id = 0
        self.bridge = None
        self.semantic_path = None
        if semantic_path and Path(semantic_path).exists():
            try:
                self.bridge = TokenBridgeStore.load(semantic_path)
                self.semantic_path = str(semantic_path)
            except Exception:
                self.bridge = None
        self.memory_path = Path(memory_path) if memory_path else None
        self.loaded_from_disk = False
        self.exact_memory = None
        self.exact_memory_path = None
        self.exact_sim_thresh = EpisodicMemory.resolve_exact_thresh(exact_sim_thresh)
        self.exact_overlap_min = (None if self.exact_sim_thresh is None
                                  else int(np.ceil(self.exact_sim_thresh * int(self.sdr_k))))
        self.manifest = None
        self.manifest_path = None
        self.manifest_trusted = True
        self.load_warnings = []
        self.span_memory = None
        self.span_memory_path = None
        self.span_min_suffix = int(span_min_suffix)
        self.span_requested_path = (None if span_memory_path is None
                                    else str(span_memory_path))
        self.channel_status = {"gist": None, "exact": None, "span": None,
                               "manifest": None}
        self.dirty = False
        self.generation = uuid.uuid4().hex
        self._load_failed_path = None
        self.last_recall_used_exact = 0
        self.last_recall_fallback = 0
        self.last_recall_mode = "gist"

        manifest = None
        if self.memory_path is not None:
            if not self.memory_path.exists():
                if not allow_missing:
                    raise FileNotFoundError(f"memory_path does not exist: {self.memory_path}")
                self.channel_status["gist"] = "failed:missing"
                self._load_failed_path = str(self.memory_path)
                self.load_warnings.append(f"memory_path missing: {self.memory_path}")
            else:
                mpath = _own_manifest_path(self.memory_path)
                if mpath.exists():
                    try:
                        manifest = json.loads(mpath.read_text(encoding="utf-8"))
                        if not isinstance(manifest, dict):
                            manifest = None
                    except Exception as e:
                        self.load_warnings.append(f"manifest unreadable: {type(e).__name__}: {e}")
                        self.channel_status["manifest"] = "unreadable"
                        self.manifest_trusted = False
                        manifest = None
                    if manifest is not None:
                        self.manifest = manifest
                        self.manifest_path = str(mpath)
                        p_ch = (manifest.get("channels") or {}).get("primary") or {}
                        want_sha = p_ch.get("sha256")
                        if want_sha and _sha256_file(self.memory_path) != want_sha:
                            msg = "manifest stale: primary sha256 mismatch"
                            self.load_warnings.append(msg)
                            self.channel_status["manifest"] = "stale"
                            self.manifest_trusted = False
                            if strict_manifest:
                                raise RuntimeError(f"{msg} for {self.memory_path}")
                        else:
                            self.channel_status["manifest"] = "ok"
                else:
                    self.channel_status["manifest"] = "absent"

                try:
                    _ck_peek = torch.load(self.memory_path, map_location="cpu", weights_only=False)
                    _kind = _ck_peek.get("kind") if isinstance(_ck_peek, dict) else None
                except Exception as e:
                    raise RuntimeError(
                        f"could not load primary store {self.memory_path}: {type(e).__name__}: {e}"
                    ) from e
                if _kind == "prototype_memory":
                    from prototype_memory import PrototypeMemory
                    mem = PrototypeMemory.load(self.memory_path, cortex.device)
                else:
                    mem = EpisodicMemory.load(self.memory_path, cortex.device,
                                          key_mode=self.key_mode,
                                          sdr_k=self.requested_sdr_k)
                if mem.keys.shape[1] != cortex.d:
                    raise ValueError(
                        f"store dim mismatch at {self.memory_path}: store d={mem.keys.shape[1]} "
                        f"vs cortex d={cortex.d}; refusing silent empty load"
                    )
                _respect_capacity(mem, max_items, set_cap=set_cap, truncate=truncate,
                                  strict_capacity=strict_capacity, warnings=self.load_warnings)
                if hasattr(mem, "vals") and hasattr(mem, "doc_ids") and len(mem.vals) > 0:
                    vmin, vmax = int(mem.vals.min()), int(mem.vals.max())
                    if vmin < 0 or vmax >= int(cortex.V):
                        raise ValueError(
                            f"store {self.memory_path} has target ids outside [0,{cortex.V}): "
                            f"min={vmin} max={vmax}"
                        )
                self.memory = mem
                self.key_mode = mem.key_mode
                self.sdr_k = int(getattr(mem, "sdr_k", self.sdr_k))
                self._recompute_exact_overlap_min()
                self.docs = dict(mem.meta.get("docs") or {})
                self.next_doc_id = int(mem.meta.get("next_doc_id", 0))
                self.loaded_from_disk = True
                self.load_warnings.extend(getattr(mem, "load_warnings", []) or [])
                _ensure_docs_text_provenance(self.docs)
                if manifest is not None and self.channel_status["manifest"] == "ok":
                    p_ch = (manifest.get("channels") or {}).get("primary") or {}
                    gen = manifest.get("generation")
                    if gen and str(mem.meta.get("generation") or "") != str(gen):
                        self.load_warnings.append("manifest stale: primary generation mismatch")
                        self.channel_status["manifest"] = "stale"
                        self.manifest_trusted = False
                    cwant = p_ch.get("content_sha256")
                    if cwant and store_content_sha256(mem) != cwant:
                        self.load_warnings.append("manifest stale: primary content_sha256 mismatch")
                        self.channel_status["manifest"] = "stale"
                        self.manifest_trusted = False
                    mdocs = manifest.get("docs")
                    if isinstance(mdocs, dict):
                        if not self.docs:
                            self.docs = dict(mdocs)
                        elif len(mdocs) != len(self.docs):
                            self.load_warnings.append(
                                f"manifest/docs mismatch: manifest={len(mdocs)} primary={len(self.docs)}")
                    mcount = manifest.get("docs_count")
                    if isinstance(mcount, int) and mcount != len(self.docs):
                        self.load_warnings.append(
                            f"manifest/docs_count mismatch: manifest={mcount} primary={len(self.docs)}")
                    if not self.next_doc_id:
                        try:
                            self.next_doc_id = int(manifest.get("next_doc_id", 0))
                        except Exception:
                            pass
                if self.next_doc_id <= 0 and self.docs:
                    try:
                        self.next_doc_id = max(int(x) for x in self.docs) + 1
                    except Exception:
                        self.next_doc_id = len(self.docs)
                present = set(int(x) for x in torch.unique(mem.doc_ids.detach().cpu()).tolist()) if hasattr(mem, "doc_ids") else set()
                doc_ids = set(int(x) for x in self.docs.keys() if str(x).lstrip("-").isdigit())
                extra_rows = sorted(present - doc_ids)
                if extra_rows:
                    self.load_warnings.append(f"docs missing for row doc_ids: {extra_rows}")
                if manifest is not None and self.channel_status["manifest"] == "ok":
                    p_rows = ((manifest.get("channels") or {}).get("primary") or {}).get("per_doc_rows")
                    if isinstance(p_rows, dict):
                        actual = {str(k): int(v) for k, v in _per_doc_rows(mem).items()}
                        if {str(k): int(v) for k, v in p_rows.items()} != actual:
                            self.load_warnings.append("manifest per_doc_rows mismatch for primary")
                    cm = manifest.get("channel_docs_mismatch") or {}
                    if cm:
                        self.load_warnings.append(f"manifest channel_docs_mismatch: {cm}")

        # Companion channels: only wire manifest companions when manifest is
        # trusted (status ok, primary generation/content checks passed).
        exact_source = None
        exact_manifest_ch = None
        if self.memory_path is not None and self.memory_path.exists() and self.manifest_trusted:
            if manifest is not None and self.channel_status["manifest"] == "ok":
                chans = manifest.get("channels") if isinstance(manifest.get("channels"), dict) else {}
                ex_ch = chans.get("exact") if chans else manifest.get("exact")
                if isinstance(ex_ch, dict) and ex_ch.get("file"):
                    exact_manifest_ch = ex_ch
                    ep = Path(ex_ch["file"])
                    if not ep.is_absolute():
                        ep = self.memory_path.parent / ep
                    if ep.exists():
                        want = ex_ch.get("sha256")
                        if want and _sha256_file(ep) != want:
                            self.load_warnings.append("manifest stale: exact sha256 mismatch; exact channel not loaded")
                        else:
                            exact_source = ep
                    else:
                        self.load_warnings.append(f"manifest exact channel missing: {ep}")
            elif manifest is None and exact_memory_path is not None:
                # legacy store without manifest: explicit exact path allowed
                ep = Path(exact_memory_path)
                if ep.exists():
                    exact_source = ep
        elif self.memory_path is None and exact_memory_path is not None:
            ep = Path(exact_memory_path)
            if ep.exists():
                exact_source = ep
        if exact_source is not None:
            try:
                em = EpisodicMemory.load(exact_source, cortex.device,
                                         key_mode=self.key_mode, sdr_k=self.sdr_k)
                if em.keys.shape[1] != cortex.d:
                    self.load_warnings.append(
                        f"exact channel dim mismatch ({em.keys.shape[1]} vs {cortex.d}); not loaded")
                    self.channel_status["exact"] = "failed:dim"
                elif len(em.vals) > 0 and (int(em.vals.min()) < 0 or int(em.vals.max()) >= int(cortex.V)):
                    self.load_warnings.append("exact channel target ids outside vocab; not loaded")
                    self.channel_status["exact"] = "failed:vocab"
                else:
                    # exact keeps its own saved cap; primary capacity request not applied
                    em.cap_saved = em.max_items
                    em.cap_origin = "saved"
                    gen_ok = True
                    if exact_manifest_ch is not None and manifest is not None:
                        gen = manifest.get("generation")
                        if gen and str(em.meta.get("generation") or "") != str(gen):
                            self.load_warnings.append("manifest stale: exact generation mismatch; exact channel not loaded")
                            gen_ok = False
                        cwant = exact_manifest_ch.get("content_sha256")
                        if gen_ok and cwant and store_content_sha256(em) != cwant:
                            self.load_warnings.append("manifest stale: exact content sha mismatch; exact channel not loaded")
                            gen_ok = False
                    if gen_ok:
                        self.exact_memory = em
                        self.exact_memory_path = str(exact_source)
                        self._recompute_exact_overlap_min()
                        self.load_warnings.extend(getattr(em, "load_warnings", []) or [])
                        self.channel_status["exact"] = "empty:0" if len(em) == 0 else f"loaded:{len(em)}"
                    else:
                        self.channel_status["exact"] = "stale:not_loaded"
            except Exception as e:
                self.load_warnings.append(f"exact channel load failed: {type(e).__name__}: {e}")
                self.exact_memory = None
                self.exact_memory_path = None
                self.channel_status["exact"] = "failed:load"
        if self.channel_status.get("exact") == "stale:not_loaded":
            self.manifest_trusted = False
        if self.channel_status["exact"] is None:
            self.channel_status["exact"] = "none"
        # Optional span channel (Phase 2): manifest companion when trusted, or
        # explicit span_memory_path opt-in.
        span_source = None
        span_manifest_ch = None
        if (manifest is not None and self.channel_status.get("manifest") == "ok"
                and self.memory_path is not None):
            chans = manifest.get("channels") if isinstance(manifest.get("channels"), dict) else {}
            sp_ch = chans.get("span") if chans else manifest.get("span")
            if isinstance(sp_ch, dict) and sp_ch.get("file"):
                sp = Path(sp_ch["file"])
                if not sp.is_absolute():
                    sp = self.memory_path.parent / sp
                if sp.exists():
                    want = sp_ch.get("sha256")
                    if want and _sha256_file(sp) != want:
                        self.load_warnings.append(
                            "manifest stale: span sha256 mismatch; span channel not loaded")
                    else:
                        span_source = sp
                        span_manifest_ch = sp_ch
                else:
                    self.load_warnings.append(f"manifest span channel missing: {sp}")
        if span_source is None and span_memory_path is not None:
            sp = Path(span_memory_path)
            if sp.exists():
                span_source = sp
            else:
                self.load_warnings.append(f"span channel missing: {sp}")
        if span_source is not None:
            try:
                from span_store import SpanStore, cortex_fingerprint
                expected = cortex_fingerprint(
                    getattr(self.cortex, "checkpoint_path", None),
                    getattr(self.cortex, "tok_path", None))
                ss = SpanStore.load(span_source, expected_fingerprint=expected or None)
                if len(ss) and int(max(int(a.max()) for a in ss.tokens.values())) >= int(self.cortex.V):
                    raise ValueError("span token ids outside cortex vocab")
                gen_ok = True
                if span_manifest_ch is not None and manifest is not None:
                    gen = manifest.get("generation")
                    if gen and str(ss.meta.get("generation") or "") != str(gen):
                        self.load_warnings.append(
                            "manifest stale: span generation mismatch; span channel not loaded")
                        gen_ok = False
                    cwant = span_manifest_ch.get("content_sha256")
                    if gen_ok and cwant and ss.content_sha256() != cwant:
                        self.load_warnings.append(
                            "manifest stale: span content sha mismatch; span channel not loaded")
                        gen_ok = False
                if gen_ok:
                    self.span_memory = ss
                    self.span_memory_path = str(span_source)
                    self.channel_status["span"] = (
                        "empty:0" if len(ss) == 0 else f"loaded:{ss.n_docs}docs/{len(ss)}tok")
                else:
                    self.channel_status["span"] = "stale:not_loaded"
            except Exception as e:
                self.load_warnings.append(f"span channel load failed: {type(e).__name__}: {e}")
                self.span_memory = None
                self.span_memory_path = None
                self.channel_status["span"] = "failed:load"
        if self.channel_status.get("span") is None:
            self.channel_status["span"] = "none"
        if self.channel_status["gist"] is None:
            self.channel_status["gist"] = f"loaded:{len(self.memory)}" if self.loaded_from_disk else "empty"
        if self.channel_status["manifest"] is None:
            self.channel_status["manifest"] = "none"

    def _recompute_exact_overlap_min(self):
        if self.exact_sim_thresh is None:
            self.exact_overlap_min = None
            return
        k = int(getattr(self.exact_memory, "sdr_k", self.sdr_k) or self.sdr_k)
        self.exact_overlap_min = int(np.ceil(float(self.exact_sim_thresh) * k))

    @staticmethod
    def _prompt_len_bin(n):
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

    def _threshold_for_len(self, prompt_len):
        if prompt_len is not None and getattr(self, "gate_thresholds_by_len", None):
            b = self._prompt_len_bin(prompt_len)
            ent = self.gate_thresholds_by_len.get(b)
            if isinstance(ent, dict):
                return ent.get("threshold", self.gate_threshold)
            if ent is not None:
                return ent
        return self.gate_threshold

    def store_stale(self):
        """True when the saved store's cortex/LoRA fingerprint differs from now."""
        if not self.manifest:
            return False
        cmeta = self.manifest.get("cortex") or {}
        lp = getattr(self.cortex, "lora_path", None) or cmeta.get("lora_path")
        try:
            if lp and Path(lp).exists() and cmeta.get("lora_sha256"):
                if _sha256_file(lp) != cmeta.get("lora_sha256"):
                    return True
        except Exception:
            return True
        return False

    # ------------------------------------------------------------ capacity
    def _row_count_for(self, n_ids, block):
        """Exact number of rows read_tokens will append for n_ids tokens."""
        total = 0
        for i in range(0, max(int(n_ids) - 1, 0), block):
            blk = min(block, int(n_ids) - i)
            if blk < 2:
                break
            total += blk if (i + blk) < int(n_ids) else blk - 1
        return total

    @staticmethod
    def _drop_doc_rows(mem, doc_id):
        if mem is None or len(mem) == 0 or not hasattr(mem, "doc_ids"):
            return 0
        keep = mem.doc_ids != int(doc_id)
        dropped = int((~keep).sum())
        if dropped:
            mem.keys = mem.keys[keep].clone()
            mem.vals = mem.vals[keep].clone()
            mem.surprises = mem.surprises[keep].clone()
            mem.doc_ids = mem.doc_ids[keep].clone()
        return dropped

    def _exact_memory_match(self, h):
        """Return one-hot exact episodic target if the exact channel confirms a match."""
        if self.exact_memory is None or len(self.exact_memory) == 0:
            return None
        try:
            mp, ex = self.exact_memory.query_probs(
                h[-1:], self.cortex.V, k=self.k, temp=self.temp,
                exact_thresh=self.exact_sim_thresh)
            if bool(ex[0]):
                return mp[0]
        except Exception:
            return None
        return None

    @torch.inference_mode()
    def _exact_hidden_token(self, ids):
        """Return one hidden-state exact token id, or None."""
        if self.exact_memory is None or len(self.exact_memory) == 0 or not ids:
            return None
        try:
            cur = list(ids)[-int(self.cortex.max_ctx):]
            h, _ = self.cortex.hidden_logits(cur)
            mp, ex = self.exact_memory.query_probs(
                h[-1:], self.cortex.V, k=self.k, temp=self.temp,
                exact_thresh=self.exact_sim_thresh)
            if bool(ex[0]):
                return int(torch.argmax(mp[0]).item())
        except Exception:
            return None
        return None

    @torch.inference_mode()
    def exact_recall(self, prompt, max_tokens=32, use_span=True,
                     min_suffix=None, prefer_doc=None):
        """Exact verbatim recall: hidden-exact first, then span channel.

        Returns reason in {hidden_exact, span, ambiguous, none}.
        """
        ids = (self.cortex.encode(prompt) if isinstance(prompt, str)
               else [int(x) for x in prompt])
        if not ids:
            return {"reason": "none", "tokens": [], "doc_id": None, "end_pos": None,
                    "matched_suffix": 0, "n_matches": 0, "ambiguous": False, "ties": []}
        tok = self._exact_hidden_token(ids)
        if tok is not None:
            return {"reason": "hidden_exact", "tokens": [tok], "doc_id": None,
                    "end_pos": None, "matched_suffix": 0, "n_matches": 1,
                    "ambiguous": False, "ties": []}
        if use_span and getattr(self, "span_memory", None) is not None:
            ms = self.span_min_suffix if min_suffix is None else int(min_suffix)
            r = self.span_memory.recall(ids, max_tokens=int(max_tokens),
                                        min_suffix=ms, prefer_doc=prefer_doc)
            if r.get("reason") in ("span", "ambiguous"):
                return r
        return {"reason": "none", "tokens": [], "doc_id": None, "end_pos": None,
                "matched_suffix": 0, "n_matches": 0, "ambiguous": False, "ties": []}

    def span_continue(self, prompt, tokens=32, min_suffix=None, prefer_doc=None):
        """Opt-in span-store continuation (chained beyond the 256-token ctx)."""
        return self.exact_recall(prompt, max_tokens=int(tokens), use_span=True,
                                 min_suffix=min_suffix, prefer_doc=prefer_doc)

    @property
    def episodes(self):
        return len(self.memory)

    @torch.inference_mode()
    def memory_gate_value(self, h, max_positions=64, feature=None):
        """Canonical memory-gate score over the last <=max_positions hidden states.

        Supported features: margin38 (default), m28, zmean, top1_mean/top1.
        margin38 = top1 - mean(ranks 3..8) (s1-s2 for N=2, 0 for N<=1);
        m28 = top1 - mean(ranks 2..8); zmean uses row_zmean.  Returns 0.0 only
        for documented empty cases; unexpected exceptions set last_gate_error.
        """
        feat = str(feature or self.gate_feature).lower()
        if len(self.memory) == 0 or h is None or h.shape[0] == 0:
            return 0.0
        hw = h[-min(int(h.shape[0]), int(max_positions)):]
        N = len(self.memory)
        try:
            if feat in ("top1_mean", "top1"):
                _, sims = self.memory.topk_neighbors(hw, k=1)
                return float(sims.float().mean())
            if feat in ("margin38", "m28"):
                if N <= 1:
                    return 0.0
                kk = min(8, N)
                _, sims = self.memory.topk_neighbors(hw, k=kk)
                vals = sims.float()
                if kk == 2:
                    row = vals[:, 0] - vals[:, 1]
                elif feat == "margin38":
                    row = vals[:, 0] - vals[:, 2:kk].mean(dim=1)
                else:
                    row = vals[:, 0] - vals[:, 1:kk].mean(dim=1)
                return float(row.mean())
            if feat == "zmean":
                return float(self.memory.row_zmean(hw).float().mean())
            raise ValueError(f"unknown gate feature {feat!r}")
        except Exception as e:
            self.last_gate_error = f"{type(e).__name__}: {e}"
            return 0.0

    def memory_gate_score(self, h, feature=None, max_positions=64):
        return self.memory_gate_value(h, max_positions=max_positions, feature=feature)

    def gate_use(self, h=None, score=None, threshold=_UNSET, feature=None, prompt_len=None):
        """Single gate decision path (V2 truth table).

        Empty store -> (False, 0.0) for any threshold including None.
        Empty h / non-finite score or threshold -> (False, 0.0) + last_gate_error.
        Non-empty + threshold None -> (True, score).
        Otherwise -> (score >= threshold, score).
        """
        feat = str(feature or self.gate_feature).lower()
        if len(self.memory) == 0:
            return False, 0.0
        if score is None:
            if h is None or h.shape[0] == 0:
                return False, 0.0
            self.last_gate_error = None
            score = self.memory_gate_value(h, feature=feat)
            if self.last_gate_error:
                return False, 0.0
        try:
            sc = float(score)
        except Exception:
            self.last_gate_error = f"non-finite gate score: {score!r}"
            return False, 0.0
        if not np.isfinite(sc):
            self.last_gate_error = f"non-finite gate score: {sc!r}"
            return False, 0.0
        if threshold is _UNSET:
            thr = self._threshold_for_len(prompt_len) if prompt_len is not None else self.gate_threshold
        else:
            thr = threshold
        if thr is None:
            return True, sc
        try:
            th = float(thr)
        except Exception:
            self.last_gate_error = f"non-finite gate threshold: {thr!r}"
            return False, 0.0
        if not np.isfinite(th):
            self.last_gate_error = f"non-finite gate threshold: {th!r}"
            return False, 0.0
        return bool(sc >= th), sc

    def effective_alpha(self, h, alpha=None, prompt_len=None):
        a = self.alpha if alpha is None else float(alpha)
        use, gate = self.gate_use(h, prompt_len=prompt_len)
        return (a if use else 0.0), gate

    def save(self, path=None, allow_protected_write=False, accept_mixed_generation=False,
             allow_migration_overwrite=False):
        """Transactionally persist primary + exact (+ optional span) + manifest.

        All channel payloads are written to temp files first, manifest JSON is
        built and validated, then channels are replaced and the manifest is
        written last.  Protected benchmark artifacts are refused unless
        allow_protected_write=True.  A stale/mixed-generation load refuses to
        be re-blessed unless accept_mixed_generation=True.
        """
        path = Path(path) if path else self.memory_path
        if path is None:
            return None
        path = Path(path)
        if path.name.endswith(".manifest.json"):
            raise ValueError(f"refusing to save a store onto a manifest path: {path}")
        if self._load_failed_path is not None and not accept_mixed_generation:
            raise RuntimeError(
                f"refusing to save after failed load of {self._load_failed_path}")
        if not getattr(self, "manifest_trusted", True) and not accept_mixed_generation:
            raise RuntimeError(
                "refusing to save a store loaded with a stale/untrusted manifest; "
                "pass accept_mixed_generation=True to override")
        if getattr(self.memory, "_migrated_from_dense", False) and not allow_migration_overwrite:
            src = getattr(self.memory, "_source_path", None)
            if src:
                try:
                    if Path(src).resolve() == path.resolve():
                        raise ValueError(
                            f"refusing to overwrite dense source in place with migrated SDR store: {path}; "
                            f"save to a new path or pass allow_migration_overwrite=True")
                except ValueError:
                    raise
                except Exception:
                    pass
        res = path.resolve()
        def _same_target(other):
            try:
                if Path(other).resolve() == res:
                    return True
                if Path(other).exists() and path.exists():
                    return os.path.samefile(other, path)
            except Exception:
                return False
            return False
        if self.exact_memory_path:
            if _same_target(self.exact_memory_path):
                raise ValueError(f"save path is the active exact channel artifact: {path}")
        if getattr(self, "span_memory_path", None):
            if _same_target(self.span_memory_path):
                raise ValueError(f"save path is the active span channel artifact: {path}")
        if path.name.lower().endswith((".exact.pt", ".span.pt")):
            raise ValueError(f"primary save path must not be a sidecar name: {path}")
        mpath = _own_manifest_path(path)
        epath = _own_exact_path(path)
        spath = _own_span_path(path)
        for target in (path, epath, spath, mpath):
            _ensure_writable_target(target, allow_protected_write=allow_protected_write)

        # Coerce/validate docs before touching any channel.
        self.docs = _jsonable(dict(self.docs or {}))
        _ensure_docs_text_provenance(self.docs)
        _prows_docs = _per_doc_rows(self.memory) if hasattr(self.memory, "doc_ids") else {}
        for _did, _info in self.docs.items():
            if isinstance(_info, dict):
                _info["rows"] = int(_prows_docs.get(_did, _prows_docs.get(str(_did), 0)))
        docs_blob = json.dumps(self.docs, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        json.loads(docs_blob)
        docs_sha = _canonical_docs_sha256(self.docs)

        path.parent.mkdir(parents=True, exist_ok=True)
        gen = uuid.uuid4().hex
        cortex_meta = {"vocab": int(self.cortex.V), "d": int(self.cortex.d),
                       "checkpoint": str(self.cortex.checkpoint_path),
                       "tokenizer": str(self.cortex.tok_path),
                       "lora_path": getattr(self.cortex, "lora_path", None),
                       "lora_loaded": bool(getattr(self.cortex, "lora_loaded", False))}
        try:
            _lp = getattr(self.cortex, "lora_path", None)
            if _lp and Path(_lp).exists():
                cortex_meta["lora_sha256"] = _sha256_file(_lp)
        except Exception:
            pass
        primary_meta = dict(getattr(self.memory, "meta", {}) or {})
        primary_meta.update({
            "docs": self.docs, "next_doc_id": int(self.next_doc_id),
            "cortex": cortex_meta,
            "key_mode": self.memory.key_mode, "sdr_k": int(self.memory.sdr_k),
            "role": "primary", "generation": gen,
        })
        primary_meta = _jsonable(primary_meta)
        json.loads(json.dumps(primary_meta, ensure_ascii=False))

        def _tmp(p):
            return p.with_name(f".{p.name}.tmp.{os.getpid()}.{uuid.uuid4().hex}")

        tmp_primary = _tmp(path)
        tmp_exact = _tmp(epath)
        tmp_span = _tmp(spath)
        created_tmp = [tmp_primary]
        try:
            self.memory.save(tmp_primary, meta=primary_meta, allow_protected_write=True)
            channels = {
                "primary": _channel_info(
                    tmp_primary, rows=len(self.memory), kind="primary",
                    key_mode=self.memory.key_mode, sdr_k=self.memory.sdr_k,
                    max_items=self.memory.max_items, dim=self.memory.dim,
                    content_sha256=store_content_sha256(self.memory),
                    generation=gen, per_doc_rows=_per_doc_rows(self.memory),
                    max_items_origin=getattr(self.memory, "cap_origin", "saved")),
                "exact": None,
                "span": None,
            }
            channels["primary"]["file"] = path.name

            exact_ids = set(int(x) for x in torch.unique(self.exact_memory.doc_ids.detach().cpu()).tolist()) \
                if self.exact_memory is not None and len(self.exact_memory) > 0 else set()
            doc_ids_meta = set(int(x) for x in self.docs.keys() if str(x).lstrip("-").isdigit())
            primary_ids = set(int(x) for x in torch.unique(self.memory.doc_ids.detach().cpu()).tolist()) \
                if len(self.memory) > 0 else set()
            exact_missing_docs = sorted(exact_ids - doc_ids_meta)
            exact_missing_primary = sorted(exact_ids - primary_ids)
            channel_docs_mismatch = {}
            if exact_missing_docs:
                channel_docs_mismatch["exact"] = exact_missing_docs
                self.load_warnings.append(
                    f"exact channel has rows for doc_ids absent from docs: {exact_missing_docs}")
            if exact_missing_primary:
                channel_docs_mismatch["exact_not_in_primary"] = exact_missing_primary
                self.load_warnings.append(
                    f"exact channel has rows for doc_ids absent from primary: {exact_missing_primary}")

            if self.exact_memory is not None:
                exact_meta = dict(getattr(self.exact_memory, "meta", {}) or {})
                exact_meta.update({
                    "docs": self.docs, "next_doc_id": int(self.next_doc_id),
                    "cortex": cortex_meta, "role": "exact", "generation": gen,
                    "key_mode": self.exact_memory.key_mode,
                    "sdr_k": int(self.exact_memory.sdr_k),
                })
                exact_meta = _jsonable(exact_meta)
                created_tmp.append(tmp_exact)
                self.exact_memory.save(tmp_exact, meta=exact_meta, allow_protected_write=True)
                channels["exact"] = _channel_info(
                    tmp_exact, rows=len(self.exact_memory), kind="exact",
                    key_mode=self.exact_memory.key_mode, sdr_k=self.exact_memory.sdr_k,
                    max_items=self.exact_memory.max_items, dim=self.exact_memory.dim,
                    content_sha256=store_content_sha256(self.exact_memory),
                    generation=gen, per_doc_rows=_per_doc_rows(self.exact_memory),
                    max_items_origin=getattr(self.exact_memory, "cap_origin", "saved"))
                channels["exact"]["file"] = epath.name
            else:
                if self.exact_memory_path and str(self.exact_memory_path) == str(epath):
                    self.exact_memory_path = None
            span_mem = getattr(self, "span_memory", None)
            if span_mem is not None:
                try:
                    span_meta = _jsonable({
                        "docs": self.docs, "next_doc_id": int(self.next_doc_id),
                        "cortex": cortex_meta, "role": "span", "generation": gen})
                    created_tmp.append(tmp_span)
                    span_mem.save(tmp_span, meta=span_meta, allow_protected_write=True)
                    chash = (span_mem.content_sha256() if hasattr(span_mem, "content_sha256")
                             else store_content_sha256(span_mem))
                    pdrows = (span_mem.per_doc_rows() if hasattr(span_mem, "per_doc_rows")
                              else _per_doc_rows(span_mem))
                    channels["span"] = _channel_info(
                        tmp_span, rows=len(span_mem), kind="span",
                        key_mode=getattr(span_mem, "key_mode", "span"),
                        sdr_k=getattr(span_mem, "sdr_k", None),
                        max_items=getattr(span_mem, "max_items", None),
                        dim=getattr(span_mem, "dim", None),
                        content_sha256=chash, generation=gen,
                        per_doc_rows=pdrows)
                    channels["span"]["file"] = spath.name
                except Exception as e:
                    self.load_warnings.append(f"span channel save failed: {type(e).__name__}: {e}")
                    channels["span"] = None
            manifest_meta_extras = {
                k: v for k, v in (getattr(self.memory, "meta", {}) or {}).items()
                if k not in ("docs", "next_doc_id", "cortex", "key_mode", "sdr_k", "role", "generation")
            }
            manifest = {
                "version": 2,
                "kind": "ownbrain_manifest",
                "format": 4,
                "payload_version": 4,
                "generation": gen,
                "store": path.name,
                "channels": channels,
                "primary": channels["primary"],
                "exact": channels["exact"],
                "span": channels["span"],
                "docs_count": len(self.docs),
                "docs_sha256": docs_sha,
                "doc_ids": sorted(doc_ids_meta),
                "next_doc_id": int(self.next_doc_id),
                "key_mode": self.memory.key_mode,
                "sdr_k": int(self.memory.sdr_k),
                "max_items": None if self.memory.max_items is None else int(self.memory.max_items),
                "max_items_origin": getattr(self.memory, "cap_origin", "saved"),
                "max_items_saved": None if getattr(self.memory, "cap_saved", self.memory.max_items) is None
                                    else int(getattr(self.memory, "cap_saved", self.memory.max_items)),
                "exact_thresh": self.exact_sim_thresh,
                "exact_overlap_min": self.exact_overlap_min,
                "gate_feature": self.gate_feature,
                "cortex": cortex_meta,
                "store_meta_extras": _jsonable(manifest_meta_extras),
                "channel_docs_mismatch": channel_docs_mismatch,
            }
            # serialization/round-trip validation BEFORE committing any channel
            manifest_blob = json.dumps(manifest, indent=1, ensure_ascii=False)
            json.loads(manifest_blob)

            os.replace(tmp_primary, path)
            if channels["exact"] is not None:
                os.replace(tmp_exact, epath)
                self.exact_memory_path = str(epath)
            if channels["span"] is not None:
                os.replace(tmp_span, spath)
                self.span_memory_path = str(spath)
            # manifest last (atomic tmp+replace; re-serialized identically)
            _atomic_write_json(json.loads(manifest_blob), mpath, allow_protected_write=True)
        finally:
            for tp in (tmp_primary, tmp_exact, tmp_span):
                if tp.exists():
                    try:
                        tp.unlink()
                    except OSError:
                        pass
        self.manifest = manifest
        self.manifest_path = str(mpath)
        self.memory_path = path
        self.memory._source_path = str(path.resolve())
        self.memory._migrated_from_dense = False
        self.generation = gen
        self.manifest_trusted = True
        self.channel_status["manifest"] = "ok"
        self.dirty = False
        return str(path)

    @torch.inference_mode()
    def read_tokens(self, ids, provenance=None, block=None, doc_id=None, replace_doc=False):
        c = self.cortex
        max_block = int(getattr(c, "max_ctx", 256))
        if block is None:
            block = min(256, max_block)
        try:
            block = int(block)
        except Exception:
            raise ValueError(f"block must be an integer in [2, {max_block}]")
        if block < 2 or block > max_block:
            raise ValueError(f"block must be in [2, {max_block}], got {block}")
        ids_list = [int(x) for x in ids]
        if doc_id is None:
            doc_id = self.next_doc_id
        try:
            doc_id = int(doc_id)
        except Exception:
            raise ValueError(f"doc_id must be a non-negative integer, got {doc_id!r}")
        if doc_id < 0:
            raise ValueError(f"doc_id must be >= 0, got {doc_id}")
        if len(ids_list) < 2:
            return {"n": 0, "base_nll": 0.0, "base_top1": 0.0,
                    "mean_surprise": 0.0, "doc_id": None}

        def _has_doc(mem):
            if mem is None or len(mem) == 0 or not hasattr(mem, "doc_ids"):
                return False
            return bool((mem.doc_ids == doc_id).any())

        dup = (str(doc_id) in self.docs) or _has_doc(self.memory) or _has_doc(self.exact_memory)
        if dup and not replace_doc:
            raise ValueError(
                f"doc_id {doc_id} already exists in the store; pass replace_doc=True "
                f"to replace it explicitly (refusing to append duplicate rows)"
            )
        est_rows = self._row_count_for(len(ids_list), block)
        for mem in (self.memory, self.exact_memory):
            if mem is None or getattr(mem, "max_items", None) is None:
                continue
            base_len = len(mem)
            if dup and replace_doc and _has_doc(mem):
                base_len -= int((mem.doc_ids == doc_id).sum())
            if base_len + est_rows > int(mem.max_items):
                raise OverflowError(
                    f"read_tokens would grow channel to {base_len + est_rows} rows above "
                    f"max_items={mem.max_items}; pass max_items=None or a larger cap"
                )

        # Stage every block in memory first; any mid-doc exception leaves zero
        # rows/docs changed. Row layout is identical to the previous per-block loop.
        h_parts, tgt_parts, surp_parts = [], [], []
        nll = 0.0
        ok = 0
        surp_sum = 0.0
        for i in range(0, max(len(ids_list) - 1, 0), block):
            blk = ids_list[i:i + block]
            if len(blk) < 2:
                break
            has_next = (i + len(blk)) < len(ids_list)
            h, logits = c.hidden_logits(blk)
            if has_next:
                tgt_list = blk[1:] + [ids_list[i + len(blk)]]
                tgt = torch.tensor(tgt_list, dtype=torch.long, device=c.device)
            else:
                h = h[:-1]
                logits = logits[:-1]
                tgt = torch.tensor(blk[1:], dtype=torch.long, device=c.device)
            lse = torch.logsumexp(logits, dim=-1)
            lp = logits.gather(1, tgt[:, None]).squeeze(1) - lse
            p = torch.exp(lp).clamp(0, 1)
            h_parts.append(h.detach())
            tgt_parts.append(tgt.detach())
            surp_parts.append((1.0 - p).detach())
            nll += float(-lp.sum())
            surp_sum += float((1.0 - p).sum())
            ok += int((logits.argmax(-1) == tgt).sum())
        n = int(sum(x.numel() for x in tgt_parts))
        if n == 0:
            return {"n": 0, "base_nll": 0.0, "base_top1": 0.0,
                    "mean_surprise": 0.0, "doc_id": None}
        h_all = torch.cat(h_parts, dim=0)
        tgt_all = torch.cat(tgt_parts, dim=0)
        surp_all = torch.cat(surp_parts, dim=0)
        batch_docs = torch.full((n,), int(doc_id), dtype=torch.long, device=c.device)
        # single commit (replace swaps only after all compute succeeds)
        if dup and replace_doc:
            self._drop_doc_rows(self.memory, doc_id)
            self._drop_doc_rows(self.exact_memory, doc_id)
            self.docs.pop(str(doc_id), None)
        self.memory.write(h_all, tgt_all, surp_all, doc_ids=batch_docs)
        if self.exact_memory is not None:
            self.exact_memory.write(h_all, tgt_all, surp_all, doc_ids=batch_docs)
        meta = dict(provenance or {})
        meta["doc_id"] = int(doc_id)
        meta["n_tokens"] = int(n)
        if "text" not in meta:
            meta["text"] = c.decode(ids_list[:min(len(ids_list), 2048)])[:8000]
            meta.setdefault("text_source", "decode_prefix")
        else:
            meta.setdefault("text_source", "provided_text")
        _t = str(meta.get("text") or "")
        meta["n_chars"] = len(_t)
        meta["text_sha256"] = hashlib.sha256(_t.encode("utf-8")).hexdigest()
        self.docs[str(doc_id)] = meta
        self.next_doc_id = max(self.next_doc_id, int(doc_id) + 1)
        self.dirty = True
        return {"n": n, "base_nll": nll / max(n, 1), "base_top1": ok / max(n, 1),
                "mean_surprise": surp_sum / max(n, 1),
                "doc_id": int(doc_id)}

    def read_text(self, text, max_tokens=3000, provenance=None, block=None):
        cap = max(2000, int(max_tokens) * 20)
        ids = self.cortex.encode(str(text)[:cap])[:max(2, int(max_tokens))]
        meta = dict(provenance or {})
        meta.setdefault("text", str(text)[:8000])
        return self.read_tokens(ids, provenance=meta, block=block)

    @torch.inference_mode()
    def retrieve_sources(self, query_text, k=5, max_rows=8):
        c = self.cortex
        if len(self.memory) == 0:
            return []
        ids = c.encode(query_text)
        if not ids:
            return []
        h, _ = c.hidden_logits(ids[-c.max_ctx:])
        h = h[-min(len(ids), int(max_rows)):]
        idx, sims = self.memory.topk_neighbors(h, k=min(int(k), 16))
        if idx.numel() == 0:
            return []
        dids = self.memory.doc_ids[idx]
        agg = {}
        for r in range(idx.shape[0]):
            for j in range(idx.shape[1]):
                d = int(dids[r, j])
                if d < 0:
                    continue
                s = float(sims[r, j])
                rec = agg.setdefault(d, {"hits": 0, "best_sim": -2.0})
                rec["hits"] += 1
                rec["best_sim"] = max(rec["best_sim"], s)
        out = []
        for d, rec in sorted(agg.items(), key=lambda kv: kv[1]["best_sim"], reverse=True)[:int(k)]:
            info = dict(self.docs.get(str(d), {}))
            out.append({"doc_id": d, "source": info.get("source"), "title": info.get("title"),
                        "url": info.get("url"), "license": info.get("license"),
                        "best_sim": round(rec["best_sim"], 4), "hits": rec["hits"]})
        return out

    @torch.inference_mode()
    def recall_text(self, cue, tokens=20, sim_thresh=0.9995):
        """Greedy recall continuation from gist memory; exact channel overrides
        when it confirms a match.  Labels are saved in last_recall_mode /
        last_recall_fallback (gist is always the base; exact is opt-in channel).
        """
        c = self.cortex
        ids = c.encode(cue)
        if not ids:
            return "", []
        cur = list(ids)[-c.max_ctx:]
        out_ids, sims_out = [], []
        exact_steps = 0
        fallback_steps = 0
        for _ in range(int(tokens)):
            h, logits = c.hidden_logits(cur[-c.max_ctx:])
            exact_p = self._exact_memory_match(h) if self.exact_memory is not None else None
            if exact_p is not None:
                tok = int(exact_p.argmax())
                sim = 1.0
                exact_steps += 1
            else:
                vals, sims = self.memory.nearest(h[-1:])
                sim = float(sims[0])
                if sim >= sim_thresh:
                    tok = int(vals[0])
                else:
                    tok = int(logits[-1].argmax())
                    fallback_steps += 1
            out_ids.append(tok)
            sims_out.append(sim)
            cur.append(tok)
        self.last_recall_used_exact = exact_steps
        self.last_recall_fallback = fallback_steps
        self.last_recall_mode = ("exact" if exact_steps else ("gist" if fallback_steps < len(out_ids) else "gist+fallback"))
        return c.decode(out_ids), sims_out

    @torch.inference_mode()
    def generate_text(self, prompt, tokens=32, temperature=0.8, top_k=40,
                      use_memory=True, alpha=0.2, repetition_penalty=1.0,
                      gate_decision=None, use_span=False,
                      span_min_suffix=None, span_prefer_doc=None):
        c = self.cortex
        ids = c.encode(prompt)
        if use_span and int(tokens) > 0 and getattr(self, "span_memory", None) is not None:
            ms = self.span_min_suffix if span_min_suffix is None else int(span_min_suffix)
            r = self.span_memory.recall(list(ids), max_tokens=int(tokens),
                                        min_suffix=ms, prefer_doc=span_prefer_doc)
            if r.get("reason") == "span" and r.get("tokens"):
                return c.decode(r["tokens"][:int(tokens)])
        cur = list(ids)[-c.max_ctx:] if ids else [0]
        # Canonical gate: evaluate once on prompt hidden states (last <=64)
        # and freeze the decision for the whole generation.
        if gate_decision is None:
            if use_memory and len(self.memory) > 0:
                h0, _ = c.hidden_logits(cur)
                gate_ok, gate_score = self.gate_use(h0, prompt_len=len(ids))
            else:
                gate_ok, gate_score = False, 0.0
        else:
            gate_ok, gate_score = bool(gate_decision[0]), float(gate_decision[1])
        out = []
        for _ in range(int(tokens)):
            h, logits = c.hidden_logits(cur[-c.max_ctx:])
            step_logits = logits[-1]
            exact_p = self._exact_memory_match(h) if (use_memory and self.exact_memory is not None) else None
            if exact_p is not None:
                step_logits = torch.log(exact_p.clamp_min(1e-12))
            elif use_memory and gate_ok and len(self.memory) > 0:
                p_b = torch.softmax(step_logits, dim=-1)
                mp, exact = self.memory.query_probs(h[-1:], c.V, k=self.k, temp=self.temp,
                                                    exact_thresh=self.exact_sim_thresh)
                if bool(exact[0]):
                    p_mix = mp[0]
                else:
                    p_mix = (1.0 - float(alpha)) * p_b + float(alpha) * mp[0]
                step_logits = torch.log(p_mix.clamp_min(1e-12))
            if repetition_penalty and repetition_penalty > 1.0 and out:
                step_logits = step_logits.clone()
                for tid in set(out):
                    step_logits[tid] = step_logits[tid] / float(repetition_penalty)
            if temperature <= 0:
                tok = int(step_logits.argmax())
            else:
                lg = step_logits / float(temperature)
                kk = min(int(top_k), lg.numel())
                tv, ti = torch.topk(lg, kk)
                p = torch.softmax(tv, dim=-1)
                j = int(torch.multinomial(p, 1))
                tok = int(ti[j])
            out.append(tok)
            cur.append(tok)
        return c.decode(out)

    @torch.inference_mode()
    def ask(self, question, tokens=40, alpha=0.2, temperature=0.7, top_k=40, monitor=None):
        c = self.cortex
        if len(self.memory) == 0 and (self.exact_memory is None or len(self.exact_memory) == 0):
            return {"answer": "I haven't read anything yet — run migrate_cortex.py first.",
                    "sources": [], "confidence": {}}
        sources = self.retrieve_sources(question, k=5)
        q_ids = c.encode(question)
        prompt = question
        if sources:
            passage = str(self.docs.get(str(sources[0]["doc_id"]), {}).get("text") or "")
            if passage:
                p_ids = c.encode(passage)
                # fit passage + question into the model context, leaving room for the answer
                room = max(16, c.max_ctx - len(q_ids) - 12)
                prompt = c.decode(p_ids[-room:]).strip() + f"\n\nQuestion: {question}\nAnswer:"
        # confidence at the last prompt token
        pids = c.encode(prompt) or [0]
        h, logits = c.hidden_logits(pids[-c.max_ctx:])
        p_b = torch.softmax(logits[-1:].float(), dim=-1)
        use_mem, gate_val = self.gate_use(h, prompt_len=len(pids)) if len(self.memory) > 0 else (False, 0.0)
        exact_used = False
        if use_mem:
            mp, exact, stats = self.memory.query_probs(h[-1:], c.V, k=self.k, temp=self.temp,
                                                       exact_thresh=self.exact_sim_thresh,
                                                       return_maxsim=True)
            if bool(exact[0]):
                p_mix = mp
                exact_used = True
            else:
                p_mix = (1.0 - float(alpha)) * p_b + float(alpha) * mp
        else:
            mp = None
            stats = {"max_sim": torch.zeros(1, device=p_b.device),
                     "sim_margin": torch.zeros(1, device=p_b.device)}
            p_mix = p_b
        if self.exact_memory is not None and self._exact_memory_match(h) is not None:
            exact_used = True
        top_p = float(p_mix.max())
        ent = float(-(p_mix.clamp_min(1e-12) * p_mix.clamp_min(1e-12).log()).sum())
        conf = {"top1_prob": round(top_p, 3), "entropy": round(ent, 2),
                "best_source_sim": sources[0]["best_sim"] if sources else None,
                "memory_gate": round(gate_val, 3), "used_memory": bool(use_mem),
                "gate_feature": self.gate_feature, "exact_used": bool(exact_used)}
        if monitor is not None:
            try:
                from confidence import ConfidenceMonitor
                if use_mem:
                    f = ConfidenceMonitor.features(p_b.cpu(), mp.cpu(),
                                                   stats["max_sim"].cpu(),
                                                   stats["sim_margin"].cpu(),
                                                   alpha=alpha).float()
                else:
                    f = ConfidenceMonitor.features(p_b.cpu(), None, None, None,
                                                   alpha=alpha).float()
                if f.dim() == 1:
                    f = f.unsqueeze(0)
                p_corr = monitor.predict(f)
                conf["calibrated_p"] = round(float(p_corr.reshape(-1)[0]), 3)
            except Exception:
                pass
        ans = self.generate_text(prompt, tokens=tokens, temperature=temperature,
                                 top_k=top_k, use_memory=True, alpha=alpha,
                                 gate_decision=(use_mem, gate_val))
        return {"answer": ans.strip(), "sources": sources,
                "grounded_on": sources[0]["doc_id"] if sources else None,
                "confidence": conf}


class TokenBridgeStore:
    """Token-level semantic/transition bridge: top-k next-token successors per token."""

    def __init__(self, V, k=16):
        self.V = int(V)
        self.k = int(k)
        self.next_idx = torch.zeros(self.V, self.k, dtype=torch.long)
        self.next_prob = torch.zeros(self.V, self.k, dtype=torch.float32)
        self.freq = torch.zeros(self.V, dtype=torch.float32)
        self.meta = {}

    @classmethod
    def build(cls, train_ids, V, k=16, max_tokens=5_000_000, verbose=True):
        V = int(V)
        arr = np.asarray(train_ids[:min(len(train_ids), int(max_tokens))], dtype=np.int64)
        store = cls(V, k)
        counts = np.bincount(arr, minlength=V).astype(np.float64)
        store.freq = torch.from_numpy(counts.astype(np.float32))
        big = np.zeros(V * V, dtype=np.uint32)
        step = 1_000_000
        for i in range(0, max(len(arr) - 1, 0), step):
            seg = arr[i:min(i + step + 1, len(arr))]
            pairs = seg[:-1] * V + seg[1:]
            np.add.at(big, pairs, 1)
        mat = big.reshape(V, V)
        row = mat.sum(axis=1, dtype=np.int64).astype(np.float64)
        # top-k successors for each token
        kk = min(int(k), V)
        idx_t = np.zeros((V, kk), dtype=np.int64)
        prob_t = np.zeros((V, kk), dtype=np.float32)
        for v in range(V):
            if row[v] <= 0:
                # no observed transitions: fall back to the top-k most frequent tokens
                top = np.argsort(-counts)[:kk]
                idx_t[v] = top
                prob_t[v] = (counts[top] + 1e-9) / (counts.sum() + 1e-9 * V)
                continue
            rowv = mat[v].astype(np.int64)
            cand = np.argpartition(rowv, -kk)[-kk:] if V > kk else np.arange(V)
            vals = rowv[cand].astype(np.float64)
            order = np.argsort(-vals)
            cand = cand[order]
            vals = vals[order]
            idx_t[v] = cand
            prob_t[v] = ((vals + 0.5 / kk) / (row[v] + 0.5)).astype(np.float32)
        store.next_idx = torch.from_numpy(idx_t)
        store.next_prob = torch.from_numpy(prob_t)
        store.meta = {"V": V, "k": int(k), "fit_tokens": int(len(arr))}
        if verbose:
            seen = int((row > 0).sum())
            print(f"[semantic bridge] {len(arr)/1e6:.1f}M tokens, V={V}, k={kk}, "
                  f"tokens with transitions {seen}/{V} ({seen/V*100:.1f}%)", flush=True)
        return store

    def recall(self, token_id, k=5):
        row = self.next_idx[int(token_id)][:int(k)]
        p = self.next_prob[int(token_id)][:int(k)]
        return [(int(i), float(w)) for i, w in zip(row.tolist(), p.tolist())]

    def predict_top1(self, prev_ids):
        """Vectorised bigram-bridge top-1 for a sequence of previous tokens."""
        prev = torch.as_tensor(prev_ids, dtype=torch.long)
        return self.next_idx[prev, 0].numpy()

    def save(self, path):
        torch.save({"V": self.V, "k": self.k, "next_idx": self.next_idx,
                    "next_prob": self.next_prob, "freq": self.freq, "meta": self.meta},
                   Path(path))
        return str(path)

    @classmethod
    def load(cls, path):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        s = cls(int(ck["V"]), int(ck["k"]))
        s.next_idx = ck["next_idx"].long()
        s.next_prob = ck["next_prob"].float()
        s.freq = ck["freq"].float()
        s.meta = dict(ck.get("meta") or {})
        return s
