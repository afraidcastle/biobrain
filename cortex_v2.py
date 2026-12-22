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
import json
from pathlib import Path

import numpy as np
import torch

from live import EpisodicMemory
from train_cortex import load_checkpoint

ROOT = Path(__file__).resolve().parent
C2 = ROOT / "corpus_v2"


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

    def __init__(self, cortex: OwnCortex, memory_path=None, max_items=50000,
                 alpha=0.2, k=16, temp=0.08, key_mode="sdr", sdr_k=64,
                 semantic_path=None, gate_threshold=0.65,
                 exact_memory_path=None, exact_sim_thresh=0.97):
        self.cortex = cortex
        self.alpha = float(alpha)
        self.k = int(k)
        self.temp = float(temp)
        self.gate_threshold = None if gate_threshold is None else float(gate_threshold)
        self.key_mode = "sdr" if str(key_mode).lower() == "sdr" else "dense"
        self.sdr_k = int(sdr_k)
        self.memory = EpisodicMemory(cortex.d, cortex.device, max_items=max_items,
                                     key_mode=self.key_mode, sdr_k=self.sdr_k)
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
        self.exact_sim_thresh = float(exact_sim_thresh)
        if self.memory_path and self.memory_path.exists():
            try:
                _kind = torch.load(self.memory_path, map_location="cpu", weights_only=False).get("kind")
            except Exception:
                _kind = None
            if _kind == "prototype_memory":
                from prototype_memory import PrototypeMemory
                mem = PrototypeMemory.load(self.memory_path, cortex.device)
            else:
                mem = EpisodicMemory.load(self.memory_path, cortex.device,
                                          key_mode=self.key_mode, sdr_k=self.sdr_k)
            if mem.keys.shape[1] == cortex.d:
                mem.max_items = max_items
                self.memory = mem
                self.key_mode = mem.key_mode
                self.sdr_k = int(mem.sdr_k)
                self.docs = dict(mem.meta.get("docs") or {})
                self.next_doc_id = int(mem.meta.get("next_doc_id", 0))
                if self.next_doc_id <= 0 and self.docs:
                    try:
                        self.next_doc_id = max(int(x) for x in self.docs) + 1
                    except Exception:
                        self.next_doc_id = len(self.docs)
                self.loaded_from_disk = True

        # Optional second episodic channel for verbatim / span recall
        # (e.g. raw or span-window store) while `self.memory` stays the
        # surprise-pruned gist channel used by gated mixed readout.
        if exact_memory_path is not None:
            ep = Path(exact_memory_path)
            if ep.exists():
                try:
                    em = EpisodicMemory.load(ep, cortex.device,
                                             key_mode=self.key_mode, sdr_k=self.sdr_k)
                    if em.keys.shape[1] == cortex.d and len(em) > 0:
                        self.exact_memory = em
                        self.exact_memory_path = str(ep)
                except Exception:
                    self.exact_memory = None
                    self.exact_memory_path = None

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

    @property
    def episodes(self):
        return len(self.memory)

    @torch.inference_mode()
    def memory_gate_value(self, h, max_positions=64):
        """Mean nearest-neighbour similarity over up to `max_positions` hidden states.

        Used as a read gate: only mix episodic memory when the current context
        actually matches something in the store (calibrated on held-out stream
        vs val prompts in migrate_cortex.calibrate_memory_gate).
        """
        if len(self.memory) == 0 or h is None or h.shape[0] == 0:
            return 0.0
        hw = h[-min(int(h.shape[0]), int(max_positions)):]
        try:
            _, sims = self.memory.topk_neighbors(hw, k=1)
            return float(sims.float().mean())
        except Exception:
            return 0.0

    def effective_alpha(self, h, alpha=None):
        a = self.alpha if alpha is None else float(alpha)
        gate = self.memory_gate_value(h)
        if self.gate_threshold is None or gate >= self.gate_threshold:
            return a, gate
        return 0.0, gate

    def save(self, path=None):
        path = Path(path) if path else self.memory_path
        if path is None:
            return None
        path.parent.mkdir(parents=True, exist_ok=True)
        self.memory.save(path, meta={
            "docs": self.docs, "next_doc_id": int(self.next_doc_id),
            "cortex": {"vocab": self.cortex.V, "d": self.cortex.d,
                       "checkpoint": self.cortex.checkpoint_path,
                       "tokenizer": str(self.cortex.tok_path)},
            "key_mode": self.memory.key_mode, "sdr_k": int(self.memory.sdr_k),
        })
        self.memory_path = path
        return str(path)

    @torch.inference_mode()
    def read_tokens(self, ids, provenance=None, block=None, doc_id=None):
        c = self.cortex
        block = int(block or min(256, c.max_ctx))
        ids_list = [int(x) for x in ids]
        if doc_id is None:
            doc_id = self.next_doc_id
        n = 0
        nll = 0.0
        ok = 0
        surp_sum = 0.0
        for i in range(0, max(len(ids_list) - 1, 0), block):
            blk = ids_list[i:i + block]
            if len(blk) < 2:
                break
            # Store a key for every prefix position of the block, including the
            # final position (which predicts the first token of the next block).
            # The old blk[:-1] version dropped one position per block, leaving
            # block boundaries with no memory key and capping recall at one token.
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
            batch_docs = torch.full((tgt.numel(),), int(doc_id), dtype=torch.long)
            self.memory.write(h, tgt, 1.0 - p, doc_ids=batch_docs)
            if self.exact_memory is not None:
                self.exact_memory.write(h, tgt, 1.0 - p, doc_ids=batch_docs)
            nll += float(-lp.sum())
            surp_sum += float((1.0 - p).sum())
            ok += int((logits.argmax(-1) == tgt).sum())
            n += int(tgt.numel())
        if n > 0:
            meta = dict(provenance or {})
            meta["doc_id"] = int(doc_id)
            meta["n_tokens"] = int(n)
            if "text" not in meta:
                meta["text"] = c.decode(ids_list[:min(len(ids_list), 2048)])[:8000]
            self.docs[str(doc_id)] = meta
            self.next_doc_id = max(self.next_doc_id, int(doc_id) + 1)
        return {"n": n, "base_nll": nll / max(n, 1), "base_top1": ok / max(n, 1),
                "mean_surprise": surp_sum / max(n, 1),
                "doc_id": int(doc_id) if n > 0 else None}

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
        c = self.cortex
        ids = c.encode(cue)
        if not ids:
            return "", []
        cur = list(ids)[-c.max_ctx:]
        out_ids, sims_out = [], []
        for _ in range(int(tokens)):
            h, logits = c.hidden_logits(cur[-c.max_ctx:])
            vals, sims = self.memory.nearest(h[-1:])
            sim = float(sims[0])
            tok = int(vals[0]) if sim >= sim_thresh else int(logits[-1].argmax())
            out_ids.append(tok)
            sims_out.append(sim)
            cur.append(tok)
        return c.decode(out_ids), sims_out

    @torch.inference_mode()
    def generate_text(self, prompt, tokens=32, temperature=0.8, top_k=40,
                      use_memory=True, alpha=0.2, repetition_penalty=1.0):
        c = self.cortex
        ids = c.encode(prompt)
        cur = list(ids)[-c.max_ctx:] if ids else [0]
        out = []
        for _ in range(int(tokens)):
            h, logits = c.hidden_logits(cur[-c.max_ctx:])
            step_logits = logits[-1]
            exact_p = self._exact_memory_match(h) if (use_memory and self.exact_memory is not None) else None
            if exact_p is not None:
                # verbatim span channel overrides cortical guess
                step_logits = torch.log(exact_p.clamp_min(1e-12))
            elif use_memory and len(self.memory) > 0:
                gate_val = self.memory_gate_value(h)
                if self.gate_threshold is None or gate_val >= self.gate_threshold:
                    p_b = torch.softmax(step_logits, dim=-1)
                    mp, exact = self.memory.query_probs(h[-1:], c.V, k=self.k, temp=self.temp,
                                                        exact_thresh=0.97)
                    if bool(exact[0]):
                        # exact episodic recall overrides the cortical guess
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
        if len(self.memory) == 0:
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
        gate_val = self.memory_gate_value(h) if len(self.memory) > 0 else 0.0
        use_mem = (len(self.memory) > 0 and
                   (self.gate_threshold is None or gate_val >= self.gate_threshold))
        if use_mem:
            mp, exact, stats = self.memory.query_probs(h[-1:], c.V, k=self.k, temp=self.temp,
                                                       exact_thresh=0.97, return_maxsim=True)
            if bool(exact[0]):
                p_mix = mp
            else:
                p_mix = (1.0 - float(alpha)) * p_b + float(alpha) * mp
        else:
            mp = None
            stats = {"max_sim": torch.zeros(1, device=p_b.device),
                     "sim_margin": torch.zeros(1, device=p_b.device)}
            p_mix = p_b
        top_p = float(p_mix.max())
        ent = float(-(p_mix.clamp_min(1e-12) * p_mix.clamp_min(1e-12).log()).sum())
        conf = {"top1_prob": round(top_p, 3), "entropy": round(ent, 2),
                "best_source_sim": sources[0]["best_sim"] if sources else None,
                "memory_gate": round(gate_val, 3), "used_memory": bool(use_mem)}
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
                                 top_k=top_k, use_memory=True, alpha=alpha)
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
