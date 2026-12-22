"""pretrained_brain.py — the BioBrain two-speed layer on an open PRETRAINED cortex.

The tiny word-level `live_base.pt` cortex can be swapped for a real pretrained
language model (GPT-2 family via `transformers`, already cached locally). The
brain layer is unchanged in spirit:

  * cortex  : frozen pretrained CausalLM (GPT-2 124M by default, fp16 on GPU)
              -> last hidden state (after ln_f) = episodic key, logits = prediction
  * episodic: `live.EpisodicMemory` (kNN over hidden states, one-shot writes,
              no gradient) written with (hidden state, next BPE token, surprise)
  * waking  : prediction p = (1-alpha) * p_cortex + alpha * p_episodic
  * recall  : sharp k=1 pattern completion (verbatim memory of text just read)
  * measure : held-out continuity of a streamed book — base NLL/top-1 vs
              base+episodic NLL/top-1 (token-level, GPT-2 BPE vocabulary 50257)
              plus verbatim recall on the read text.

This is the "borrow a real cortex" arm: same brain layer, a much stronger and
broader base model, to test whether the episodic/consolidation thesis holds on a
competent cortex while our own cortex is being retrained.

Usage
    python3.13 pretrained_brain.py --model gpt2 --book 100 --read-tokens 12000 --test-tokens 1500
    python3.13 pretrained_brain.py --model gpt2 --book 101 --alpha 0.15 --k 16 --temp 0.05
Outputs `pretrained_episodic_results.json`.
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from live import EpisodicMemory, parse_books

RESULTS = Path("pretrained_episodic_results.json")
CORPUS = Path("corpus_big.txt")


# ------------------------------------------------------------ raw documents --
def raw_documents(path=CORPUS):
    """The original (punctuated, cased) Gutenberg documents in corpus order."""
    raw = Path(path).read_text(encoding="utf-8", errors="ignore")
    chunks = raw.split("*** START")
    docs = []
    if len(chunks) > 1:
        for ch in chunks[1:]:
            end = ch.rfind("*** END")
            docs.append(ch[:end] if end > 0 else ch)
    else:
        docs.append(raw)
    return docs


class PretrainedCortex:
    """Frozen pretrained causal LM exposed like our TransformerLM: hidden(ids), head."""

    def __init__(self, model_name="gpt2", device=None):
        from transformers import GPT2LMHeadModel, GPT2TokenizerFast
        try:
            from transformers.utils import logging as _hfl
            _hfl.set_verbosity_error()
            _hfl.disable_progress_bar()
        except Exception:
            pass
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tok = GPT2TokenizerFast.from_pretrained(model_name)
        self.model = GPT2LMHeadModel.from_pretrained(model_name)
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.model = self.model.to(self.device).eval()
        if self.device.type == "cuda":
            self.model = self.model.half()
        self.d = int(self.model.config.n_embd)
        self.V = int(self.model.config.vocab_size)
        self.max_ctx = min(1024, int(self.model.config.n_positions))
        self.model_name = model_name

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False)

    def decode(self, ids):
        return self.tok.decode(list(ids))

    @torch.inference_mode()
    def hidden_logits(self, ids):
        """ids: (T,) long/list -> (h (T,d) float32, logits (T,V) float32), teacher-forced."""
        if not torch.is_tensor(ids):
            ids = torch.tensor(ids, dtype=torch.long)
        x = ids.to(self.device).long().unsqueeze(0)
        out = self.model(input_ids=x, use_cache=False, output_hidden_states=True)
        h = out.hidden_states[-1][0].float()
        logits = out.logits[0].float()
        return h, logits


def chunk_ids(ids, block):
    return [ids[i:i + block] for i in range(0, max(len(ids) - 1, 0), block) if len(ids[i:i + block]) >= 2]


# -------------------------------------------------------------- brain layer -
class TokenEpisodicBrain:
    """Episodic memory + surprise over token-level hidden states of a pretrained cortex."""

    def __init__(self, cortex, alpha=0.2, k=16, temp=0.08, max_items=100000,
                 exact_thresh=2.0, exact_alpha=0.8, key_mode="sdr", sdr_k=64):
        self.cortex = cortex
        self.device = cortex.device
        self.V = cortex.V
        self.alpha = float(alpha)
        self.k = int(k)
        self.temp = float(temp)
        self.exact_thresh = float(exact_thresh)
        self.exact_alpha = float(exact_alpha)
        self.key_mode = "sdr" if str(key_mode).lower() == "sdr" else "dense"
        self.sdr_k = int(sdr_k)
        self.memory = EpisodicMemory(cortex.d, self.device, max_items=max_items,
                                     key_mode=self.key_mode, sdr_k=self.sdr_k)

    def _mix(self, logits, h):
        p_base = torch.softmax(logits, dim=-1)
        mp, exact = self.memory.query_probs(h, self.V, k=self.k, temp=self.temp,
                                           exact_thresh=self.exact_thresh)
        a = torch.where(exact, torch.full_like(exact, self.exact_alpha, dtype=torch.float),
                        torch.full_like(exact, self.alpha, dtype=torch.float))
        a = a.unsqueeze(1)
        return (1.0 - a) * p_base + a * mp

    @torch.inference_mode()
    def read_ids(self, ids, block=256, doc_id=None):
        """Stream text through the cortex, write episodes; returns base stats."""
        n = ok = 0
        nll = 0.0
        surp = 0.0
        for blk in chunk_ids(ids, block):
            x = blk[:-1]
            tgt = torch.tensor(blk[1:], dtype=torch.long, device=self.device)
            h, logits = self.cortex.hidden_logits(x)
            lse = torch.logsumexp(logits, dim=-1)
            logp = logits.gather(1, tgt[:, None]).squeeze(1) - lse
            p = torch.exp(logp).clamp(0, 1)
            nll += float(-logp.sum())
            surp += float((1.0 - p).sum())
            ok += int((logits.argmax(-1) == tgt).sum())
            n += int(tgt.numel())
            dids = None if doc_id is None else torch.full((tgt.numel(),), int(doc_id), dtype=torch.long)
            self.memory.write(h, tgt, 1.0 - p, doc_ids=dids)
        return {"n": n, "base_top1": ok / max(n, 1), "base_nll": nll / max(n, 1),
                "mean_surprise": surp / max(n, 1), "episodes": len(self.memory)}

    @torch.inference_mode()
    def test_ids(self, ids, block=256, use_memory=True):
        """Evaluate base and base+episodic (NLL, top-1) on the same blocks."""
        n = ok_b = ok_m = 0
        nll_b = nll_m = 0.0
        for blk in chunk_ids(ids, block):
            x = blk[:-1]
            tgt = torch.tensor(blk[1:], dtype=torch.long, device=self.device)
            h, logits = self.cortex.hidden_logits(x)
            lse = torch.logsumexp(logits, dim=-1)
            p_b = torch.softmax(logits, dim=-1)
            lt = p_b.gather(1, tgt[:, None]).squeeze(1).clamp_min(1e-12)
            nll_b += float(-lt.log().sum())
            ok_b += int((p_b.argmax(-1) == tgt).sum())
            if use_memory:
                p_mix = self._mix(logits, h)
                mt = p_mix.gather(1, tgt[:, None]).squeeze(1).clamp_min(1e-12)
                nll_m += float(-mt.log().sum())
                ok_m += int((p_mix.argmax(-1) == tgt).sum())
            n += int(tgt.numel())
        out = {"n": n, "base_top1": ok_b / max(n, 1), "base_nll": nll_b / max(n, 1)}
        if use_memory:
            out.update({"episodic_top1": ok_m / max(n, 1), "episodic_nll": nll_m / max(n, 1)})
        return out

    @torch.inference_mode()
    def recall_read(self, ids, block=256, max_blocks=4):
        """Sharp k=1 verbatim recall on the first blocks of text just read."""
        saved = (self.k, self.temp, self.alpha, self.exact_thresh)
        self.k, self.temp, self.alpha, self.exact_thresh = 1, 0.01, 0.8, 2.0
        ok = n = 0
        try:
            for blk in chunk_ids(ids, block)[:max_blocks]:
                x = blk[:-1]
                tgt = torch.tensor(blk[1:], dtype=torch.long, device=self.device)
                h, logits = self.cortex.hidden_logits(x)
                p_mix = self._mix(logits, h)
                ok += int((p_mix.argmax(-1) == tgt).sum())
                n += int(tgt.numel())
        finally:
            self.k, self.temp, self.alpha, self.exact_thresh = saved
        return {"n": n, "recall_top1": ok / max(n, 1)}


class PersistentPretrainedBrain:
    """Chat/brain-facing façade: GPT-2 cortex + persistent GPT-2-token episodic store.

    Episodes are (hidden state, next BPE token, surprise) saved to
    `episodic_memory_gpt2.pt` (separate from the word-500 `episodic_memory.pt`).
    """

    def __init__(self, model_name="gpt2", checkpoint="episodic_memory_gpt2.pt",
                 device=None, max_items=50000, alpha=0.2, k=16, temp=0.08,
                 lora_path="lora_gpt2.pt", key_mode="sdr", sdr_k=64):
        self.model_name = model_name
        self.checkpoint = Path(checkpoint)
        self._device = device
        self.max_items = int(max_items)
        self.alpha = float(alpha)
        self.k = int(k)
        self.temp = float(temp)
        self.key_mode = "sdr" if str(key_mode).lower() == "sdr" else "dense"
        self.sdr_k = int(sdr_k)
        self.cortex = None
        self.brain = None
        self.loaded_from_disk = False
        self.episodes_loaded = 0
        self.lora_path = Path(lora_path) if lora_path else None
        self.lora_loaded = False
        self.lora_meta = {}
        self.docs = {}
        self.next_doc_id = 0

    @property
    def episodes(self):
        return len(self.brain.memory) if self.brain is not None else 0

    def ensure_cortex(self):
        if self.cortex is None:
            self.cortex = PretrainedCortex(self.model_name, device=self._device)
            self._device = self.cortex.device
            if self.lora_path is not None and Path(self.lora_path).exists():
                try:
                    from lora_sleep import load_lora
                    self.lora_meta = load_lora(self.cortex.model, self.lora_path)
                    self.lora_loaded = True
                except Exception as e:
                    print(f"[pretrained] could not load LoRA {self.lora_path}: {e}")
        return self.cortex

    def ensure(self):
        if self.brain is not None:
            return self.brain
        c = self.ensure_cortex()
        self.brain = TokenEpisodicBrain(c, alpha=self.alpha, k=self.k, temp=self.temp,
                                        max_items=self.max_items,
                                        key_mode=self.key_mode, sdr_k=self.sdr_k)
        if self.brain.memory.key_mode == "sdr" and self.brain.memory.sdr_k != self.sdr_k:
            self.sdr_k = self.brain.memory.sdr_k
        if self.checkpoint.exists():
            try:
                mem = EpisodicMemory.load(self.checkpoint, c.device,
                                          key_mode=self.key_mode, sdr_k=self.sdr_k)
                if int(mem.keys.shape[1]) != c.d:
                    print(f"[pretrained] {self.checkpoint} dim {int(mem.keys.shape[1])} "
                          f"!= cortex {c.d}; ignoring store")
                else:
                    from cortex_v2 import _respect_capacity
                    _respect_capacity(mem, self.max_items, set_cap=False)
                    self.brain.memory = mem
                    self.brain.key_mode = mem.key_mode
                    self.key_mode = mem.key_mode
                    self.sdr_k = int(mem.sdr_k)
                    self.loaded_from_disk = True
                    self.episodes_loaded = len(mem)
            except Exception as e:
                print(f"[pretrained] could not load {self.checkpoint}: {e}")
        self.docs = dict(self.brain.memory.meta.get("docs") or {})
        self.next_doc_id = int(self.brain.memory.meta.get("next_doc_id", 0))
        if self.next_doc_id <= 0 and self.docs:
            try:
                self.next_doc_id = max(int(k) for k in self.docs) + 1
            except Exception:
                self.next_doc_id = len(self.docs)
        return self.brain

    def save(self):
        if self.brain is None:
            return None
        self.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        self.brain.memory.save(self.checkpoint, meta={
            "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "n_episodes": len(self.brain.memory), "model": self.model_name,
            "cortex_dim": self.cortex.d, "vocab": self.cortex.V,
            "key_mode": self.brain.memory.key_mode, "sdr_k": int(self.brain.memory.sdr_k),
            "source": "pretrained_brain.py",
            "docs": self.docs, "next_doc_id": self.next_doc_id})
        return str(self.checkpoint)

    def read_text(self, text, max_tokens=3000, block=256, provenance=None):
        b = self.ensure()
        ids = self.cortex.encode(text)[: max(2, int(max_tokens))]
        before = self.episodes
        doc_id = int(self.next_doc_id)
        rr = b.read_ids(ids, block=block, doc_id=doc_id)
        if rr["n"] > 0:
            meta = dict(provenance or {})
            meta["doc_id"] = doc_id
            meta["n_tokens"] = int(rr["n"])
            meta["text"] = str(text)[:8000]
            self.docs[str(doc_id)] = meta
            self.next_doc_id = doc_id + 1
        rr["episodes_before"] = before
        rr["episodes_after"] = self.episodes
        rr["doc_id"] = doc_id if rr["n"] > 0 else None
        self.save()
        return rr

    @torch.inference_mode()
    def retrieve_sources(self, query_text, k=5, max_rows=8):
        """Rank the documents backing the episodes nearest to the query hidden states."""
        b = self.ensure()
        c = self.cortex
        if len(b.memory) == 0 or b.memory.doc_ids.numel() == 0:
            return []
        ids = c.encode(query_text)
        if not ids:
            return []
        ids = ids[-c.max_ctx:]
        h, _ = c.hidden_logits(ids)
        h = h[-min(len(ids), int(max_rows)):]
        idx, sims = b.memory.topk_neighbors(h, k=min(int(k), 16))
        if idx.numel() == 0:
            return []
        dids = b.memory.doc_ids[idx]
        agg = {}
        for r in range(idx.shape[0]):
            for j in range(idx.shape[1]):
                d = int(dids[r, j])
                if d < 0:
                    continue
                s = float(sims[r, j])
                rec = agg.setdefault(d, {"hits": 0, "best_sim": -2.0, "score": 0.0})
                rec["hits"] += 1
                rec["score"] += max(0.0, s)
                rec["best_sim"] = max(rec["best_sim"], s)
        out = []
        for d, rec in sorted(agg.items(), key=lambda kv: (kv[1]["best_sim"], kv[1]["score"]),
                             reverse=True)[:int(k)]:
            info = dict(self.docs.get(str(d), {}))
            out.append({
                "doc_id": d, "source": info.get("source"), "title": info.get("title"),
                "url": info.get("url"), "license": info.get("license"),
                "year": info.get("year"), "authors": info.get("authors"),
                "best_sim": round(rec["best_sim"], 4), "hits": rec["hits"],
            })
        return out

    @torch.inference_mode()
    def ask(self, question, tokens=40, alpha=0.2, temperature=0.7, top_k=40):
        """Grounded answer: cite nearest memory docs + GPT-2 + episodic continuation."""
        b = self.ensure()
        c = self.cortex
        if len(b.memory) == 0:
            return {"answer": "I haven't read anything yet — use /cortex read or roam.py first.",
                    "sources": [], "confidence": {}}
        sources = self.retrieve_sources(question, k=5)
        ids = c.encode(question) or [c.tok.eos_token_id]
        h, logits = c.hidden_logits(ids[-c.max_ctx:])
        p_b = torch.softmax(logits[-1].float(), dim=-1)
        mp, _ = b.memory.query_probs(h[-1:], c.V, k=b.k, temp=b.temp, exact_thresh=2.0)
        p_mix = (1.0 - float(alpha)) * p_b + float(alpha) * mp[0]
        top_p = float(p_mix.max())
        ent = float(-(p_mix.clamp_min(1e-12) * p_mix.clamp_min(1e-12).log()).sum())
        # retrieval-grounded prompt: give the top source passage, then the question
        passage = ""
        if sources:
            passage = str(self.docs.get(str(sources[0]["doc_id"]), {}).get("text") or "")
        if passage:
            prompt = (passage[:1100].strip() +
                      f"\n\nQuestion: {question}\nAnswer:")
        else:
            prompt = question
        text = self.generate_text(prompt, tokens=tokens, temperature=temperature,
                                  top_k=top_k, use_memory=True, alpha=alpha)
        return {"answer": text.strip(), "sources": sources, "grounded_on": (sources[0]["doc_id"] if sources else None),
                "confidence": {"top1_prob": round(top_p, 3), "entropy": round(ent, 2),
                               "best_source_sim": sources[0]["best_sim"] if sources else None}}

    def sleep_lora(self, steps=60, old_ratio=0.25, lr=2e-4, rank=8, alpha=16.0,
                   anchor=1e-3, min_gain=0.002, tol=0.02, holdout_frac=0.15,
                   max_tokens=1024, seed=0):
        """Sleep on the most recently read document's stored text (rehearsal from the
        previous doc). Trains LoRA adapters in fp32 with held-out new/old NLL guard;
        rollback on reject; saves `lora_gpt2.pt` on accept."""
        from lora_sleep import (add_lora, lora_modules, save_lora, snapshot_lora,
                                restore_lora, train_lora, eval_ids_nll)
        b = self.ensure()
        c = self.cortex
        with_text = [k for k in sorted(self.docs, key=lambda x: int(x))
                     if self.docs[k].get("text")]
        if not with_text:
            return {"ok": False,
                    "reason": "no stored document text — read with /cortex read or roam.py --backend gpt2"}
        tok = c.tok
        newest_id = with_text[-1]
        new_all = tok.encode(self.docs[newest_id]["text"], add_special_tokens=False)[:int(max_tokens)]
        n_hold = max(48, int(len(new_all) * holdout_frac))
        if len(new_all) < n_hold + 48:
            return {"ok": False, "reason": f"stored text too short for sleep ({len(new_all)} tokens)"}
        new_train, new_val = new_all[:-n_hold], new_all[-n_hold:]
        old_train = old_val = None
        if len(with_text) >= 2:
            prev = with_text[-2]
            old_all = tok.encode(self.docs[prev]["text"], add_special_tokens=False)[:int(max_tokens)]
            if len(old_all) >= 96:
                oh = max(48, int(len(old_all) * holdout_frac))
                old_train, old_val = old_all[:-oh], old_all[-oh:]
        dev = next(c.model.parameters()).device
        was_half = (next(c.model.parameters()).dtype != torch.float32)
        if was_half:
            c.model.float()
        add_lora(c.model, rank=rank, alpha=alpha)
        for p in c.model.parameters():
            p.requires_grad_(False)
        for _, m in lora_modules(c.model):
            m.A.requires_grad_(True)
            m.B.requires_grad_(True)
        snap = snapshot_lora(c.model)
        before_new = eval_ids_nll(c.model, new_val, device=dev)
        before_old = eval_ids_nll(c.model, old_val, device=dev) if old_val else None
        st = train_lora(c.model, new_train, old_train, steps=steps, lr=lr,
                        old_ratio=old_ratio, anchor=anchor, seed=seed)
        after_new = eval_ids_nll(c.model, new_val, device=dev)
        after_old = eval_ids_nll(c.model, old_val, device=dev) if old_val else None
        d_new = after_new["nll"] - before_new["nll"]
        d_old = (after_old["nll"] - before_old["nll"]) if old_val else 0.0
        accepted = (d_new <= -float(min_gain)) and (d_old <= float(tol))
        c.model.eval()
        if not accepted:
            restore_lora(c.model, snap)
        for p in c.model.parameters():
            p.requires_grad_(False)
        if was_half:
            c.model.half()
            for _, m in lora_modules(c.model):
                m.A = torch.nn.Parameter(m.A.detach().float(), requires_grad=False)
                m.B = torch.nn.Parameter(m.B.detach().float(), requires_grad=False)
        saved = None
        if accepted and self.lora_path is not None:
            saved = save_lora(c.model, self.lora_path, meta={
                "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "doc_id": int(newest_id), "d_new_nll": round(d_new, 4),
                "d_old_nll": round(d_old, 4), "steps": int(steps)})
            self.lora_loaded = True
        return {"ok": True, "accepted": bool(accepted), "doc_id": int(newest_id),
                "doc_title": self.docs[newest_id].get("title"),
                "steps": int(steps), "lora_params": st["lora_params"],
                "loss_first": st["first_loss"], "loss_last": st["last_loss"],
                "before_new": before_new, "after_new": after_new,
                "before_old": before_old, "after_old": after_old,
                "d_new_nll": d_new, "d_old_nll": d_old,
                "saved": saved}

    @torch.inference_mode()
    def recall_text(self, cue, tokens=20, sim_thresh=0.9995):
        """Pattern completion from the cue: memory target when the match is close,
        else the cortex's own argmax.  Returns (continuation_text, per-token sims)."""
        b = self.ensure()
        c = self.cortex
        ids = c.encode(cue)
        if not ids:
            return "", []
        cur = list(ids)[-c.max_ctx:]
        out_ids, sims_out = [], []
        saved = (b.k, b.temp, b.alpha, b.exact_thresh)
        b.k, b.temp, b.alpha, b.exact_thresh = 1, 0.01, 0.8, 2.0
        try:
            for _ in range(int(tokens)):
                h, logits = c.hidden_logits(cur[-c.max_ctx:])
                out, sims = b.memory.nearest(h[-1:])
                sim = float(sims[0])
                tok = int(out[0]) if sim >= sim_thresh else int(logits[-1].argmax())
                out_ids.append(tok)
                sims_out.append(sim)
                cur.append(tok)
                if tok == c.tok.eos_token_id:
                    break
        finally:
            b.k, b.temp, b.alpha, b.exact_thresh = saved
        return c.decode(out_ids), sims_out

    @torch.inference_mode()
    def generate_text(self, prompt, tokens=32, temperature=0.8, top_k=40,
                      use_memory=True, alpha=0.2, suppress_eos=True):
        """GPT-2 continuation; with `use_memory` the next-token distribution is
        re-ranked by its episodic memory (alpha) at every step."""
        b = self.ensure()
        c = self.cortex
        ids = c.encode(prompt)
        if not ids:
            ids = [c.tok.eos_token_id]
        cur = list(ids)[-c.max_ctx:]
        out = []
        old_alpha = b.alpha
        b.alpha = float(alpha)
        try:
            for _ in range(int(tokens)):
                h, logits = c.hidden_logits(cur[-c.max_ctx:])
                step_logits = logits[-1]
                if use_memory and len(b.memory) > 0:
                    p_mix = b._mix(step_logits.unsqueeze(0), h[-1:])[0]
                    step_logits = torch.log(p_mix.clamp_min(1e-12))
                if suppress_eos:
                    step_logits = step_logits.clone()
                    step_logits[c.tok.eos_token_id] = -1e9
                if temperature <= 0:
                    tok = int(step_logits.argmax())
                else:
                    lg = step_logits / float(temperature)
                    k = min(int(top_k), lg.numel())
                    topv, topi = torch.topk(lg, k)
                    p = torch.softmax(topv, dim=-1)
                    j = int(torch.multinomial(p, 1))
                    tok = int(topi[j])
                out.append(tok)
                cur.append(tok)
                if tok == c.tok.eos_token_id:
                    break
        finally:
            b.alpha = old_alpha
        return c.decode(out)


class WordPrior:
    """GPT-2 next-word probabilities over a fixed word vocabulary.

    Words are scored via their single-token continuation form (" word"), which
    is how GPT-2 predicts a following word.  Multi-token words are excluded and
    reported in `coverage`.
    """

    def __init__(self, cortex, vocab):
        self.cortex = cortex
        self.vocab = list(vocab)
        idx, tids, words = [], [], []
        for i, w in enumerate(self.vocab):
            t = cortex.tok.encode(" " + w, add_special_tokens=False)
            if len(t) == 1 and 0 <= t[0] < cortex.V:
                idx.append(i)
                tids.append(int(t[0]))
                words.append(w)
        self.words = words
        self.coverage = len(words) / max(len(self.vocab), 1)
        self._idx = torch.tensor(idx, dtype=torch.long, device=cortex.device)
        self._tids = torch.tensor(tids, dtype=torch.long, device=cortex.device)

    @torch.inference_mode()
    def distribution(self, context_text):
        """dict word -> prob (normalised over the covered subset)."""
        c = self.cortex
        ids = c.encode(context_text) if context_text.strip() else [c.tok.eos_token_id]
        ids = ids[-c.max_ctx:]
        x = torch.tensor(ids, dtype=torch.long, device=c.device).unsqueeze(0)
        out = c.model(input_ids=x, use_cache=False)
        logp = torch.log_softmax(out.logits[0, -1].float(), dim=-1)
        probs = torch.zeros(len(self.vocab), device=c.device)
        if self._idx.numel() > 0:
            probs[self._idx] = logp[self._tids].exp()
        s = float(probs.sum())
        if s > 0:
            probs = probs / s
        return {w: float(probs[i]) for i, w in enumerate(self.vocab)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="gpt2", help="HF causal LM name (gpt2 cached)")
    ap.add_argument("--book", type=int, default=100, help="corpus_big document index (0..124)")
    ap.add_argument("--read-tokens", type=int, default=12000)
    ap.add_argument("--test-tokens", type=int, default=1500)
    ap.add_argument("--block", type=int, default=256)
    ap.add_argument("--alpha", type=float, default=0.2)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--temp", type=float, default=0.08)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--out", type=str, default=str(RESULTS))
    args = ap.parse_args()
    t0 = time.time()
    torch.manual_seed(0); random.seed(0)

    books = parse_books()
    docs = raw_documents()
    if len(docs) != len(books):
        print(f"[warn] raw docs {len(docs)} != parsed books {len(books)}; using index clamp")
    idx = max(0, min(args.book, len(docs) - 1))
    text = docs[idx]

    cortex = PretrainedCortex(args.model, device=args.device)
    ids = cortex.encode(text)[: args.read_tokens + args.test_tokens]
    read_ids = ids[: args.read_tokens]
    test_ids = ids[args.read_tokens: args.read_tokens + args.test_tokens]
    print(f"[cortex] {args.model} d={cortex.d} V={cortex.V} device={cortex.device} | book {idx} "
          f"| read {len(read_ids)} tok | test {len(test_ids)} tok | block {args.block}")

    brain = TokenEpisodicBrain(cortex, alpha=args.alpha, k=args.k, temp=args.temp)
    r0 = brain.test_ids(test_ids, block=args.block, use_memory=False)
    print(f"[test before reading] base top1 {r0['base_top1']*100:.1f}%  nll {r0['base_nll']:.3f}  (n={r0['n']})")

    rr = brain.read_ids(read_ids, block=args.block)
    print(f"[read] {rr['n']} tok | base top1 {rr['base_top1']*100:.1f}% nll {rr['base_nll']:.3f} "
          f"| mean surprise {rr['mean_surprise']:.3f} | episodes {rr['episodes']} ({time.time()-t0:.1f}s)")

    r1 = brain.test_ids(test_ids, block=args.block, use_memory=True)
    d_top = (r1["episodic_top1"] - r1["base_top1"]) * 100
    d_nll = r1["episodic_nll"] - r1["base_nll"]
    print(f"[test after reading]  base top1 {r1['base_top1']*100:.1f}% nll {r1['base_nll']:.3f} | "
          f"episodic top1 {r1['episodic_top1']*100:.1f}% nll {r1['episodic_nll']:.3f} "
          f"| gain {d_top:+.2f} pt, nll {d_nll:+.3f}")
    rec = brain.recall_read(read_ids, block=args.block)
    print(f"[verbatim recall of read text] top1 {rec['recall_top1']*100:.1f}% (n={rec['n']})")
    print(f"[llm] effective context: {cortex.max_ctx} tokens; {args.model} zero-shot, no fine-tuning")

    out = {
        "model": args.model, "cortex_dim": cortex.d, "vocab": cortex.V,
        "book_index": idx, "read_tokens": len(read_ids), "test_tokens": len(test_ids),
        "block": args.block, "alpha": args.alpha, "k": args.k, "temp": args.temp,
        "before_reading": r0, "read": rr,
        "after_reading": {**r1, "top1_gain_pt": round(d_top, 3), "nll_delta": round(d_nll, 4)},
        "recall": rec, "seconds": round(time.time() - t0, 1),
    }
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"[done] wrote {args.out} ({out['seconds']}s)")


if __name__ == "__main__":
    main()
