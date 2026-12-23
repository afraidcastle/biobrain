"""Parameter-free working memory for the BioBrain metal cortex.

Two pieces, no new model parameters:

1. ``KVCache`` / ``cached_hidden_logits`` / ``cached_generate`` — standard
   decoder KV-cache for ``arch_v2.CortexLMv2`` (RoPE/GQA-aware).  This removes
   prompt recomputation during generation but does *not* extend the model's
   256-token attention window; context beyond ``model.ctx`` still needs the
   working-memory buffer below.

2. ``WorkingMemoryBuffer`` — a bounded active buffer of text notes.  Text is
   observed in sentences (optionally streamed in chunks); at query time the
   buffer selects a small set of notes under a token budget:
     - ``bm25``    query-conditioned retrieval into the active buffer (default)
     - ``salient`` query-independent static-salience selection (online buffer)
     - ``recent``  recency-only rolling buffer
     - ``decoy``   same mechanism over an unrelated archive (evaluation control)
     - ``none``    empty note
   ``make_memory_prompt`` assembles the active notes + masked query inside the
   existing context window.

This is an explicit, inspectable working memory — not a learned recurrent
state.  It stores selection metadata + text, uses no gradients, and makes no
claim beyond what the benchmark measures.
"""
from __future__ import annotations

import math
import re
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

from arch_v2 import apply_rope


# ============================================================================
# KV cache
# ============================================================================
class KVCache:
    """Per-layer key/value cache for a CortexLMv2 model."""

    def __init__(self, model, max_seq=None):
        if not hasattr(model, "blocks") or not hasattr(model, "tok_emb"):
            raise TypeError("KVCache expects an arch_v2.CortexLMv2-like model")
        self.model = model
        self.max_seq = int(max_seq if max_seq is not None else model.ctx)
        self.length = 0
        self.keys = [None] * len(model.blocks)
        self.values = [None] * len(model.blocks)

    def reset(self):
        self.length = 0
        self.keys = [None] * len(self.model.blocks)
        self.values = [None] * len(self.model.blocks)
        return self

    @property
    def cached_tokens(self):
        return int(self.length)

    def nbytes(self):
        total = 0
        for t in self.keys + self.values:
            if t is not None:
                total += t.numel() * t.element_size()
        return int(total)


def _as_ids_tensor(ids, device):
    if torch.is_tensor(ids):
        x = ids.to(device=device, dtype=torch.long)
        if x.dim() == 1:
            x = x.unsqueeze(0)
        if x.dim() != 2 or x.shape[0] != 1:
            raise ValueError(f"expected a single sequence of ids, got shape {tuple(x.shape)}")
        return x
    x = torch.tensor([int(i) for i in ids], dtype=torch.long, device=device)
    return x.unsqueeze(0)


@torch.inference_mode()
def cached_hidden_logits(model, ids, cache: KVCache | None = None,
                         return_cache: bool = False):
    """Run new tokens through ``model`` using an optional KV cache.

    ``ids`` are *new* tokens (prefill tokens on the first call, one token per
    step afterwards).  Returns ``(hidden, logits)`` for the new positions as
    float32 tensors shaped (T, d) and (T, V), matching ``hidden_logits`` for
    the same full sequence.  The model's 256-token window is enforced through
    ``cache.max_seq``; this function does not implement sliding-window
    truncation silently.
    """
    if cache is None:
        cache = KVCache(model)
    dev = next(model.parameters()).device
    x_ids = _as_ids_tensor(ids, dev)
    T = int(x_ids.shape[1])
    if T <= 0:
        raise ValueError("ids must contain at least one token")
    if cache.model is not model:
        raise ValueError("cache belongs to a different model")
    past = int(cache.length)
    if past + T > cache.max_seq:
        raise ValueError(
            f"KV cache capacity exceeded: past={past} new={T} max_seq={cache.max_seq} "
            f"(context extension is not part of this parameter-free prototype)")
    if getattr(model, "suppressor", None) is not None:
        raise NotImplementedError("cached forward does not apply a distractor suppressor; "
                                  "use the uncached model for suppressor evaluation")

    x = model.tok_emb(x_ids)
    if model.use_rope:
        # apply_rope slices cos[:T]; slice the cache buffers to the new positions.
        cos = model.rope_cos[past:past + T]
        sin = model.rope_sin[past:past + T]
    else:
        pos = torch.arange(past, past + T, device=dev)
        if past + T > model.pos_emb.num_embeddings:
            raise ValueError("positions exceed learned positional embedding table")
        x = x + model.pos_emb(pos)[None, :, :]
        cos = sin = None

    for i, blk in enumerate(model.blocks):
        B, Tn, C = x.shape
        h = blk.ln1(x)
        q, k, v = blk.qkv(h).split([C, blk.d_kv, blk.d_kv], dim=2)
        q = q.view(B, Tn, blk.n_heads, blk.hd).transpose(1, 2)
        k = k.view(B, Tn, blk.n_kv_heads, blk.hd).transpose(1, 2)
        v = v.view(B, Tn, blk.n_kv_heads, blk.hd).transpose(1, 2)
        if blk.use_rope:
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)
        if cache.keys[i] is None:
            k_all, v_all = k, v
        else:
            k_all = torch.cat([cache.keys[i], k], dim=2)
            v_all = torch.cat([cache.values[i], v], dim=2)
        cache.keys[i] = k_all
        cache.values[i] = v_all

        gqa = (blk.n_kv_heads != blk.n_heads)
        if Tn == 1:
            # A single new query attends to every cached key (including itself).
            attn = F.scaled_dot_product_attention(
                q, k_all, v_all, is_causal=False, enable_gqa=gqa)
        else:
            kv_len = int(k_all.shape[2])
            # Bool mask: True = participate. Query row r may attend to
            # kv positions <= past + r; future positions are masked out.
            allowed = torch.ones((Tn, kv_len), dtype=torch.bool, device=dev)
            if past == 0 and Tn == kv_len:
                # Standard causal lower-triangular mask.
                allowed = torch.ones((Tn, Tn), dtype=torch.bool, device=dev).tril()
            else:
                for r in range(Tn):
                    allowed[r, past + r + 1:] = False
            attn = F.scaled_dot_product_attention(
                q, k_all, v_all, attn_mask=allowed,
                is_causal=False, enable_gqa=gqa)
        a = attn.transpose(1, 2).contiguous().view(B, Tn, C)
        x = x + blk.drop(blk.o_proj(a))
        x = x + blk.drop(blk.mlp(blk.ln2(x)))

    h = model.ln_f(x)
    logits = model.head(h)
    cache.length = past + T
    out_h = h[0].float()
    out_logits = logits[0].float()
    if return_cache:
        return out_h, out_logits, cache
    return out_h, out_logits


@torch.inference_mode()
def cached_generate(model, prompt_ids, max_new_tokens=16, temperature=0.0,
                    top_k=None, eos_id=None, return_logits=False):
    """Greedy (temperature<=0) or sampled generation using ``KVCache``.

    Returns generated token ids (and optionally per-step logits).  The total
    sequence length must stay within ``model.ctx``.
    """
    prompt = [int(x) for x in prompt_ids]
    if not prompt:
        raise ValueError("prompt_ids must be non-empty")
    cache = KVCache(model)
    h, logits = cached_hidden_logits(model, prompt, cache)
    generated, step_logits = [], []
    cur_logits = logits[-1]
    for _ in range(int(max_new_tokens)):
        if return_logits:
            step_logits.append(cur_logits.detach().cpu())
        if temperature and float(temperature) > 0:
            lg = cur_logits / float(temperature)
            kk = min(int(top_k or lg.numel()), lg.numel())
            tv, ti = torch.topk(lg, kk)
            tok = int(ti[int(torch.multinomial(torch.softmax(tv, -1), 1))])
        else:
            tok = int(cur_logits.argmax())
        generated.append(tok)
        if eos_id is not None and tok == int(eos_id):
            break
        if cache.length >= cache.max_seq:
            break
        _, logits_t = cached_hidden_logits(model, [tok], cache)
        cur_logits = logits_t[-1]
    if return_logits:
        return generated, step_logits
    return generated


# ============================================================================
# Text working-memory buffer
# ============================================================================
_WORD_RE = re.compile(r"[a-z0-9][a-z0-9']*")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_CAP_RE = re.compile(r"\b[A-Z][a-z]+\b")
_NUM_RE = re.compile(r"\b\d+\b")

STOPWORDS = frozenset("""
a an the and or but if then than that this these those of to in on at by for
with from as is are was were be been being it its he she they them his her
their we you i not no so do does did have has had will would can could may
might into over under about after before between while when where what which
who whom whose there here also very just more most some any each all both
""".split())

def _clamp(x, lo, hi):
    return max(lo, min(hi, x))


TEMPLATES = {
    # Masked-word wrappers (used by earlier memory-conditioned probes).
    "A": ("Memory note: ",
          "\nQuestion: Replace the ? with the missing word:\n",
          "\nAnswer:"),
    "B": ("Reference passage: ",
          "\nFill in the blank: ",
          "\n->"),
    "C": ("Recall this line: ",
          "\nWhat word belongs at ?? ",
          "\nThe missing word is:"),
    # Direct sentence-prefix continuation: closest to the cortex's native
    # language-modeling format.  Pass a prefix (no '?') as masked_query.
    "D": ("Memory note: ", "\n", ""),
    "E": ("Reference passage: ", "\n", ""),
}


def split_sentences(text):
    """Lightweight sentence splitter; collapses whitespace and splits . ! ?."""
    s = re.sub(r"\s+", " ", str(text or "")).strip()
    if not s:
        return []
    parts = [p.strip() for p in _SENT_SPLIT_RE.split(s) if p.strip()]
    return parts


def word_tokens(text):
    ws = re.findall(r"[a-z0-9]+(?:'[a-z]+)?", str(text or "").lower())
    return [w[:-2] if w.endswith("'s") else w for w in ws]


def content_words(text):
    return [w for w in word_tokens(text) if w not in STOPWORDS]


def static_salience(sentence):
    """Query-independent salience: names, numbers, rare-ish long words.

    Deliberately simple and deterministic — this is the online 'keep what
    stands out' baseline, not a learned importance model.
    """
    words = content_words(sentence)
    if not words:
        return 0.0
    capitals = len(_CAP_RE.findall(sentence))
    numbers = len(_NUM_RE.findall(sentence))
    rare = sum(1 for w in words if len(w) >= 6)
    density = (1.6 * capitals + 2.4 * numbers + 0.45 * rare) / math.sqrt(len(words) + 1.0)
    # Very long sentences are slightly penalized so a giant paragraph does not
    # monopolize a small active buffer.
    len_pen = 1.0 / (1.0 + max(0, len(words) - 24) / 32.0)
    return float(density * len_pen)


class WorkingMemoryBuffer:
    """Bounded active text buffer fed by streaming sentences + an archive.

    Parameters
    ----------
    encode : callable(str) -> list[int]
        Tokenizer encode function used for budget accounting.
    decode : callable(list[int]) -> str
        Tokenizer decode function used only when a note must be truncated.
    budget_tokens : int
        Maximum tokens of notes returned in one retrieval (the active capacity).
    max_notes : int
        Maximum number of sentences placed in the active buffer at once.
    max_archive_sentences : int
        Safety cap for streamed observations (oldest sentences are dropped only
        when this is exceeded).
    """

    def __init__(self, encode, decode, budget_tokens=56, max_notes=3,
                 max_archive_sentences=8192, min_relative_score=0.8,
                 reward_weight=0.35, utility_lr=0.5, neuromod=None):
        if not callable(encode) or not callable(decode):
            raise TypeError("WorkingMemoryBuffer needs callable encode/decode")
        self.encode = encode
        self.decode = decode
        self.budget_tokens = int(budget_tokens)
        self.max_notes = int(max_notes)
        self.max_archive_sentences = int(max_archive_sentences)
        self.min_relative_score = float(min_relative_score)
        self.reward_weight = float(reward_weight)
        self.utility_lr = float(utility_lr)
        self.neuromod = neuromod              # MixedNeuromod / compatible controller
        self.neuromod_active = False          # activates on first feedback event
        if self.budget_tokens < 1 or self.max_notes < 1:
            raise ValueError("budget_tokens and max_notes must be >= 1")
        if not (0.0 <= self.min_relative_score <= 1.0):
            raise ValueError("min_relative_score must be in [0, 1]")
        if self.reward_weight < 0.0:
            raise ValueError("reward_weight must be >= 0")
        if self.utility_lr < 0.0:
            raise ValueError("utility_lr must be >= 0")
        self.archive = []          # list of dicts: order, text, n_tokens, norm, utility...
        self._seen = set()
        self._carry = ""
        self.ingested_tokens = 0
        self.observed_sentences = 0
        self.feedback_events = 0
        self.last_retrieved_orders = []

    # ------------------------------------------------------------ ingestion
    def reset(self):
        self.archive = []
        self._seen = set()
        self._carry = ""
        self.ingested_tokens = 0
        self.observed_sentences = 0
        self.feedback_events = 0
        self.last_retrieved_orders = []
        return self

    def _add_sentence(self, sentence):
        text = re.sub(r"\s+", " ", str(sentence)).strip()
        if len(text) < 2 or not any(ch.isalnum() for ch in text):
            return False
        norm = re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()
        if not norm or norm in self._seen:
            return False
        try:
            ids = [int(x) for x in self.encode(text)]
        except Exception:
            return False
        if not ids:
            return False
        self._seen.add(norm)
        rec = {"order": len(self.archive), "text": text,
               "n_tokens": len(ids), "norm": norm,
               "utility": 0.0, "uses": 0, "wins": 0, "expected_value": 0.0}
        self.archive.append(rec)
        self.ingested_tokens += len(ids)
        self.observed_sentences += 1
        if len(self.archive) > self.max_archive_sentences:
            drop = len(self.archive) - self.max_archive_sentences
            self.archive = self.archive[drop:]
            self._seen = {r["norm"] for r in self.archive}
            for i, r in enumerate(self.archive):
                r["order"] = i
        return True

    def observe_chunk(self, text):
        """Feed a text chunk; sentence fragments wait in ``_carry``."""
        self._carry += str(text or "")
        pieces = _SENT_SPLIT_RE.split(self._carry)
        if pieces:
            complete, self._carry = pieces[:-1], pieces[-1]
            for p in complete:
                self._add_sentence(p)
        # Bound pathological input with no sentence punctuation.
        if len(self._carry) > 4000:
            head, self._carry = self._carry[:4000], self._carry[4000:]
            self._add_sentence(head)
        return self

    def flush(self):
        if self._carry.strip():
            self._add_sentence(self._carry)
        self._carry = ""
        return self

    def observe(self, text):
        """Observe a full text block (chunks internally for streaming parity)."""
        self.observe_chunk(text)
        self.flush()
        return self

    def observe_stream(self, text, chunk_chars=240):
        """Observe text in small chunks; equivalent to ``observe`` after flush."""
        s = str(text or "")
        for i in range(0, len(s), max(1, int(chunk_chars))):
            self.observe_chunk(s[i:i + int(chunk_chars)])
        self.flush()
        return self

    # -------------------------------------------------------------- ranking
    @staticmethod
    def _bm25_scores(query, archive):
        N = len(archive)
        if N == 0:
            return []
        q_words = list(dict.fromkeys(content_words(query)))
        if not q_words:
            return []
        docs = [content_words(r["text"]) for r in archive]
        df = Counter()
        for ws in docs:
            for w in set(ws):
                df[w] += 1
        avgdl = sum(len(ws) for ws in docs) / max(N, 1)
        k1, b = 1.5, 0.75
        scored = []
        for i, (rec, ws) in enumerate(zip(archive, docs)):
            if not ws:
                continue
            tf = Counter(ws)
            dl = len(ws)
            score = 0.0
            for w in q_words:
                f = tf.get(w, 0)
                if not f:
                    continue
                idf = math.log(1.0 + (N - df.get(w, 0) + 0.5) / (df.get(w, 0) + 0.5))
                score += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / max(avgdl, 1e-9)))
            if score > 0.0:
                scored.append((score, rec["order"], rec))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [(s, r) for s, _, r in scored]

    @staticmethod
    def _bm25_rank(query, archive, limit=None):
        out = [r for _, r in WorkingMemoryBuffer._bm25_scores(query, archive)]
        return out[:limit] if limit is not None else out

    def _select_sentences(self, ranked, budget_tokens, max_notes):
        """Greedily fit ranked sentences into the token budget, then reorder."""
        chosen = []
        used = 0
        for rec in ranked:
            if len(chosen) >= max_notes:
                break
            n = int(rec["n_tokens"])
            if used + n <= budget_tokens:
                chosen.append(rec)
                used += n
        if not chosen and ranked:
            rec = ranked[0]
            ids = [int(x) for x in self.encode(rec["text"])][:budget_tokens]
            if ids:
                txt = self.decode(ids)
                chosen = [{"order": rec["order"], "text": txt,
                           "n_tokens": len(ids), "norm": rec.get("norm", "")}]
        chosen.sort(key=lambda r: int(r["order"]))
        note = " ".join(r["text"] for r in chosen).strip()
        if note:
            ids = [int(x) for x in self.encode(note)]
            if len(ids) > budget_tokens:
                note = self.decode(ids[:budget_tokens]).strip()
        return note, chosen

    def _effective_controls(self):
        """Base cutoff/max_notes, narrowed after feedback if a neuromodulator is active."""
        cutoff = float(self.min_relative_score)
        max_n = int(self.max_notes)
        if self.neuromod_active and self.neuromod is not None:
            try:
                st = self.neuromod.state()
            except Exception:
                st = {}
            cortisol = float(st.get("daydream_stress", st.get("cortisol", 0.0)) or 0.0)
            focus = float(st.get("focus_gain", 1.0) or 1.0)
            # Low effective dopamine -> higher focus_gain -> stricter relevance cutoff.
            # High cortisol/stress -> even stricter cutoff and fewer active notes.
            cutoff = _clamp(cutoff + 0.12 * max(0.0, focus - 1.0) + 0.10 * cortisol, 0.0, 0.98)
            max_n = max(1, int(round(self.max_notes * (1.0 - 0.35 * cortisol))))
        return cutoff, max_n

    def feedback(self, reward=None, accuracy=None, novelty=0.0, note_orders=None):
        """Credit/debit the last retrieved notes and update the neuromod controllers.

        ``reward`` is a signed outcome (e.g. +1 good / -1 bad) used for the
        per-note utility trace.  ``accuracy`` feeds dopamine RPE and cortisol
        (when provided).  Passing ``note_orders`` overrides the notes credited
        (default: the notes from the most recent retrieve call).  Notes are
        updated with a simple eligibility trace: utility += lr * outcome,
        clipped to [-1, 1].  Utility only affects ranking after feedback.
        """
        if reward is not None:
            outcome = float(reward)
        elif accuracy is not None:
            outcome = float(accuracy) - 0.5
        else:
            outcome = 0.0
        if self.neuromod is None:
            from mixed_neuromod import MixedNeuromod
            self.neuromod = MixedNeuromod()
        neuro_reward = 0.0 if reward is None else float(reward)
        neuro_state = self.neuromod.observe(accuracy=accuracy, novelty=novelty,
                                             reward=neuro_reward)
        self.neuromod_active = True
        if note_orders is None:
            targets = list(self.last_retrieved_orders)
        else:
            targets = [int(x) for x in note_orders]
        targets = [o for o in targets if 0 <= o < len(self.archive)]
        updated = []
        for o in targets:
            rec = self.archive[o]
            rec["utility"] = _clamp(float(rec.get("utility", 0.0)) + self.utility_lr * outcome,
                                    -1.0, 1.0)
            rec["expected_value"] = 0.9 * float(rec.get("expected_value", 0.0)) + 0.1 * outcome
            rec["uses"] = int(rec.get("uses", 0)) + 1
            if outcome > 0:
                rec["wins"] = int(rec.get("wins", 0)) + 1
            updated.append(o)
        self.feedback_events += 1
        cutoff, max_n = self._effective_controls()
        return {"outcome": round(outcome, 4), "updated_orders": updated,
                "neuromod": neuro_state,
                "effective_cutoff": round(cutoff, 4),
                "effective_max_notes": int(max_n)}

    def state(self):
        cutoff, max_n = self._effective_controls()
        utils = [float(r.get("utility", 0.0)) for r in self.archive]
        st = {
            "sentences": len(self.archive),
            "ingested_tokens": int(self.ingested_tokens),
            "budget_tokens": int(self.budget_tokens),
            "max_notes": int(self.max_notes),
            "min_relative_score": round(float(self.min_relative_score), 4),
            "reward_weight": round(float(self.reward_weight), 4),
            "utility_lr": round(float(self.utility_lr), 4),
            "feedback_events": int(self.feedback_events),
            "neuromod_active": bool(self.neuromod_active),
            "effective_cutoff": round(float(cutoff), 4),
            "effective_max_notes": int(max_n),
            "utilities_nonzero": int(sum(1 for u in utils if abs(u) > 1e-9)),
            "utility_mean": round(sum(utils) / len(utils), 4) if utils else 0.0,
            "utility_max": round(max(utils), 4) if utils else 0.0,
            "utility_min": round(min(utils), 4) if utils else 0.0,
            "last_retrieved_orders": list(self.last_retrieved_orders),
        }
        if self.neuromod is not None:
            try:
                st["neuromod"] = self.neuromod.state()
            except Exception:
                st["neuromod"] = None
        return st

    def retrieve_details(self, query="", budget_tokens=None, policy="bm25",
                         max_notes=None, decoy_archive=None):
        """Select active notes and return a details dict.

        policies:
          - ``bm25`` / ``retrieve``: query-conditioned ranking over the archive
          - ``salient``: static query-independent salience over the archive
          - ``recent``: most recent archive sentences
          - ``decoy``: same BM25 mechanism over ``decoy_archive`` (or empty)
          - ``none``: no note
        After feedback, reward utilities weight BM25/salient ranking and the
        neuromod state narrows the effective cutoff / max_notes.
        """
        policy = str(policy or "bm25").lower()
        aliases = {"retrieve": "bm25", "bm25": "bm25", "salient": "salient",
                   "recent": "recent", "rolling": "recent",
                   "decoy": "decoy", "none": "none"}
        if policy not in aliases:
            raise ValueError(f"unknown working-memory policy {policy!r}")
        pol = aliases[policy]
        self.last_retrieved_orders = []
        budget = self.budget_tokens if budget_tokens is None else int(budget_tokens)
        max_n = self.max_notes if max_notes is None else int(max_notes)
        if budget < 1 or max_n < 1:
            raise ValueError("budget_tokens and max_notes must be >= 1")
        if pol == "none":
            return {"policy": pol, "note": "", "selected": [],
                    "used_tokens": 0, "archive_size": len(self.archive)}

        archive = self.archive
        if pol == "decoy":
            if decoy_archive is None:
                raise ValueError("policy='decoy' requires decoy_archive")
            archive = list(decoy_archive)
        if not archive:
            return {"policy": pol, "note": "", "selected": [],
                    "used_tokens": 0, "archive_size": 0}

        cutoff_eff, max_n_eff = self._effective_controls()
        if max_notes is None:
            max_n = max_n_eff

        if pol in ("bm25", "decoy"):
            scored = self._bm25_scores(query, archive)
            if scored:
                weighted = []
                for s, rec in scored:
                    util = float(rec.get("utility", 0.0)) if pol == "bm25" else 0.0
                    factor = max(0.05, 1.0 + self.reward_weight * util)
                    weighted.append((float(s) * factor, int(rec["order"]), rec))
                weighted.sort(key=lambda x: (-x[0], x[1]))
                top = float(weighted[0][0])
                cutoff = top * cutoff_eff if cutoff_eff > 0 else 0.0
                ranked = [rec for s, _, rec in weighted if s + 1e-12 >= cutoff]
            else:
                ranked = []
            if pol == "decoy" and not ranked:
                # Evaluation control: always fill the same active-buffer shape
                # with wrong-archive sentences, even when the query has no
                # lexical overlap with the decoy archive.
                ranked = sorted(archive, key=lambda r: (-static_salience(r["text"]),
                                                        int(r["order"])))
        elif pol == "salient":
            def _sal(r):
                util = float(r.get("utility", 0.0))
                return static_salience(r["text"]) * max(0.05, 1.0 + self.reward_weight * util)
            ranked = sorted(archive, key=lambda r: (-_sal(r), int(r["order"])))
        elif pol == "recent":
            ranked = sorted(archive, key=lambda r: -int(r["order"]))
        else:  # pragma: no cover
            ranked = []

        note, chosen = self._select_sentences(ranked, budget, max_n)
        if pol in ("bm25", "salient", "recent"):
            self.last_retrieved_orders = [int(r["order"]) for r in chosen]
        used = len([int(x) for x in self.encode(note)]) if note else 0
        return {"policy": pol, "note": note, "selected": chosen,
                "used_tokens": int(used), "archive_size": len(archive),
                "effective_cutoff": round(float(cutoff_eff), 4),
                "effective_max_notes": int(max_n)}

    def retrieve(self, query="", budget_tokens=None, policy="bm25",
                 max_notes=None, decoy_archive=None):
        return self.retrieve_details(query, budget_tokens=budget_tokens,
                                     policy=policy, max_notes=max_notes,
                                     decoy_archive=decoy_archive)["note"]

    def readout(self, query, candidates, head, mean, std, note=None, policy="bm25",
                lm_scores=None, alpha=0.5, max_notes=None):
        """Pick one candidate using the learned pointer head (optionally hybrid LM).

        If ``note`` is None, retrieves BM25 notes from the active buffer first
        (which also sets ``last_retrieved_orders`` for later feedback).
        Returns a details dict with index/candidate/scores/note.
        """
        if not candidates:
            raise ValueError("candidates must be non-empty")
        if note is None:
            det = self.retrieve_details(query, policy=policy, max_notes=max_notes)
            note = det["note"]
        else:
            det = {"note": note, "selected": [], "policy": "explicit"}
        from copy_pointer_head import readout_choice
        idx, info = readout_choice(head, mean, std, query, note, candidates,
                                   lm_scores=lm_scores, alpha=alpha)
        return {"index": int(idx), "candidate": candidates[int(idx)],
                "note": note, "selected": det.get("selected", []),
                "policy": det.get("policy", policy), **info}


def evidence_aligned_query(query, note, min_match_tokens=2):
    """Two-step scratchpad readout helper.

    Step 1: the buffer has already retrieved evidence sentences.  Find the
    evidence sentence sharing the longest trailing word sequence with the query
    prefix; this identifies the relation sentence that carries the blank.
    Step 2: rewrite the query to that evidence sentence's own prefix ending at
    the matched suffix, so the cortex completes from verbatim local context
    instead of an unseen paraphrase / possessive rewrite.

    Returns ``(aligned_query, info)``.  If no suffix of at least
    ``min_match_tokens`` words matches any note sentence, returns the original
    query unchanged.  This is a deterministic inference-time scaffold, not a
    learned model; it does not verify semantic entailment.
    """
    query = str(query or "").strip()
    note = str(note or "").strip()
    q_tokens = word_tokens(query)
    base = {"changed": False, "matched_tokens": 0, "source_sentence": None}
    if not q_tokens or not note:
        return query, base
    sents = split_sentences(note)
    if not sents:
        return query, base
    token_re = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?")
    best = None  # (score tuple, aligned, sentence, matched_len, continuation)
    for idx, sent in enumerate(sents):
        toks = []
        for m in token_re.finditer(sent):
            w = m.group(0).lower()
            if w.endswith("'s"):
                w = w[:-2]
            toks.append((w, m.start(), m.end()))
        if not toks:
            continue
        max_l = min(len(q_tokens), len(toks))
        for L in range(max_l, min_match_tokens - 1, -1):
            suffix = q_tokens[-L:]
            found = False
            for start in range(0, len(toks) - L + 1):
                if [t[0] for t in toks[start:start + L]] != suffix:
                    continue
                end_char = toks[start + L - 1][2]
                aligned = sent[:end_char].strip()
                rest = sent[end_char:].lstrip(" .,;:!?\"'")
                cont_words = token_re.findall(rest)
                continuation = cont_words[0].lower() if cont_words else ""
                content_matched = sum(1 for w in suffix if w not in STOPWORDS)
                score = (L, content_matched, -idx)
                if best is None or score > best[0]:
                    best = (score, aligned, sent, L, continuation)
                found = True
            if found:
                break
    if best is None:
        return query, {**base, "reason": "no_match"}
    _, aligned, sentence, matched, continuation = best
    changed = re.sub(r"\W+", " ", aligned.lower()).strip() != re.sub(
        r"\W+", " ", query.lower()).strip()
    return aligned, {"changed": bool(changed), "matched_tokens": int(matched),
                     "source_sentence": sentence,
                     "continuation": continuation}


def evidence_copy_index(query, note, candidates):
    """Return candidate index matching the evidence continuation word, if any.

    This is the parameter-free extractive copy/pointer part of the two-step
    readout: align query to evidence, then look at the word immediately after
    the aligned evidence prefix.  Returns ``(index_or_None, aligned, info)``.
    """
    aligned, info = evidence_aligned_query(query, note)
    cont = re.sub(r"\W+", " ", str(info.get("continuation", "")).lower()).strip()
    if not cont:
        return None, aligned, info
    for i, c in enumerate(candidates or []):
        if re.sub(r"\W+", " ", str(c).lower()).strip() == cont:
            return i, aligned, info
    return None, aligned, info


def make_memory_prompt(note, masked_query, template="A"):
    """Assemble the note + masked query using one of the fixed templates."""
    t = str(template).upper()
    if t not in TEMPLATES:
        raise ValueError(f"unknown template {template!r}; choose {sorted(TEMPLATES)}")
    pre, mid, suf = TEMPLATES[t]
    note = str(note or "").strip()
    return pre + (note + " " if note else "") + mid + str(masked_query).strip() + suf


def build_memory_prompt(note, masked_query, template="A", encode=None, decode=None,
                        max_tokens=None):
    """``make_memory_prompt`` plus optional token-budget trimming of the note.

    If ``max_tokens`` and ``encode`` are provided, the note is token-trimmed so
    the entire prompt fits within ``max_tokens`` while the question/suffix stays
    intact.  Pass ``decode`` for exact token-level trimming; without it a
    conservative character trim is used.  A short note from
    ``WorkingMemoryBuffer.retrieve`` normally fits the 256-token cortex already.
    """
    prompt = make_memory_prompt(note, masked_query, template)
    if encode is None or max_tokens is None:
        return prompt
    max_tokens = int(max_tokens)
    if len([int(x) for x in encode(prompt)]) <= max_tokens:
        return prompt
    t = str(template).upper()
    pre, mid, suf = TEMPLATES[t]
    core = mid + str(masked_query).strip() + suf
    note = str(note or "")
    overhead = len([int(x) for x in encode(pre)]) + len([int(x) for x in encode(core)]) + 1
    room = max(0, max_tokens - overhead)
    if room <= 0 or not note:
        return make_memory_prompt("", masked_query, template)
    note_ids = [int(x) for x in encode(note)]
    if decode is None:
        # Conservative character fallback; callers wanting exactness pass decode.
        chars = max(1, int(len(note) * room / max(1, len(note_ids))))
        trial = note[:chars]
    else:
        trial = decode(note_ids[:room])
    # Tokenization of the joined prompt can differ by a token or two at boundaries.
    for _ in range(4):
        candidate = make_memory_prompt(trial, masked_query, template)
        excess = len([int(x) for x in encode(candidate)]) - max_tokens
        if excess <= 0:
            return candidate
        ids = [int(x) for x in encode(trial)]
        if len(ids) <= max(1, excess):
            return make_memory_prompt("", masked_query, template)
        trial = decode(ids[:-excess]) if decode is not None else trial[:max(1, len(trial) - excess * 2)]
    return make_memory_prompt("", masked_query, template)

