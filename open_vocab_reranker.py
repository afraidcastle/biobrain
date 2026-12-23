"""open_vocab_reranker.py — learned copy-and-verify candidate/span reranker for open-vocabulary cloze.

Card t_193af5d9. Frozen general-semantics suite v1 (task file sha256 d427378d… verified
read-only; six frozen books pg24/82/121/144/62/165 never enter any training data or
memory store).

Pipeline
--------
1. Train items: natural cloze items (context -> arbitrary 1-3 token word span gold)
   mined ONLY from corpus_v2/v2_16k/train.bin (raw decode, token-aligned, same left
   sentence / previous-sentence prompt construction as the frozen builder).
2. Candidate generation (identical for train items and frozen eval items):
   * LM top-K tokens at the answer position from the frozen 16k cortex logits
   * context/prompt token copies + prompt word spans (2-3 tokens)
   * train-corpus token n-gram candidates (bigram/trigram conditional top-k, and
     n-gram greedy continuations for multi-token word spans)
   * hidden-state nearest-neighbour retrieval from a train-only datastore of frozen
     cortex hidden states (1.5M rows, cosine kNN): retrieved next tokens and retrieved
     2-3 token continuations (from train.bin at the retrieved positions)
   * LM continuation-guided multi-token word spans (valid single-word BPE spans)
3. Features per candidate span (see FEATURES): LM logprob/rank/margin/entropy/greedy,
   train unigram/bigram/trigram log-prob + counts, kNN mass/count/max-sim/rank/span
   vote/frame mass, context copy counts/distance/word match, type/suffix/length.
4. Reranker: small MLP (F -> 64 -> 1, ~3.5k params) and logistic ablation (~56
   params), cortex frozen, listwise cross-entropy over train candidate sets,
   deterministic CPU training, selected on a held-out split of train items.
5. Evaluation on frozen suite v1 cloze_open (span-exact top-1, first-token top-1,
   NLL/token) + secondary cloze_mc accuracy; controls: shuffled features, untrained
   null reranker, base-LM-within-candidate-set, wrong-book / LOBO / in-store kNN
   feature swaps (frozen episodic store, ceiling/controls only), oracle candidate
   coverage ceiling; Wilson CI, book-cluster bootstrap CI, exact McNemar, MDE; splits
   by 1-token vs 2-3-token spans and train-frequency quartile.

Stages (GPU stages stay under the 3-minute laptop cap; caches are gitignored under
runs/metal_16k/open_vocab_reranker/):
  python3.13 open_vocab_reranker.py --stage items                # CPU build train items
  python3.13 open_vocab_reranker.py --stage feat-eval            # GPU ~1-2 min
  python3.13 open_vocab_reranker.py --stage retrieval-controls   # GPU/CPU ~20 s
  python3.13 open_vocab_reranker.py --stage feat-train --chunk 0/4  (chunk i of 4)
  python3.13 open_vocab_reranker.py --stage train                # CPU train reranker
  python3.13 open_vocab_reranker.py --stage eval                 # CPU metrics/results
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import general_semantics as gs  # noqa: E402

ART_DIR = ROOT / "runs" / "metal_16k" / "open_vocab_reranker"
OUT_PATH = ROOT / "open_vocab_reranker_results.json"
TRAIN_ITEMS_PATH = ART_DIR / "train_items.json"
EVAL_CACHE_PATH = ART_DIR / "eval_features.pt"
RET_CTRL_PATH = ART_DIR / "retrieval_controls.pt"
TRAIN_CHUNK_PREFIX = "train_feats_chunk_"
RERANKER_PATH = ART_DIR / "reranker.pt"

SEED = gs.SEED
V = gs.VOCAB_SIZE

# candidate-generation constants (also recorded in results meta)
LM_TOP = 3000                # 1-token LM candidates at eval/train
LM_TOP_TRAIN = 2000          # 1-token LM candidates for train items (faster)
CTX_TOPK = 200               # cap on unique prompt token copies
NG_TOP_BI = 20
NG_TOP_TRI = 48
KNN_K = 256                  # retrieved neighbours per prompt hidden state
KNN_TOK_TOPK = 96            # retrieved distinct next tokens added as candidates
KNN_CONT_TOP = 32            # retrieved continuation spans added as candidates
KNN_TEMP = 0.1
SEED1_EVAL = 26              # LM word-start first tokens forwarded for multi-token spans
SEED1_TRAIN = 16
CONT_TOP_EVAL = 4            # allowed continuation alternatives per seed
CONT_TOP_TRAIN = 3
GREEDY3_SEEDS = 8            # seeds extended greedily to 3 tokens
MULTI_CAP = 220
TRAIN_ROWS_CAP = 280
TRAIN_ITEMS_N = 1600

# --------------------------------------------------------------- feature schema
FEATURES = [
    # item-level (broadcast across candidates of an item)
    "lm_entropy_norm", "lm_top1_logp", "knn_top1_sim", "knn_sim_margin", "knn_weight_entropy",
    "log_prompt_tokens", "last_tok_log_uni", "last_tok_log_bi_deg",
    # LM candidate features
    "lm_first_logp", "lm_total_logp", "lm_mean_logp", "lm_min_logp", "lm_last_logp",
    "lm_first_rank_log1p", "lm_first_margin", "lm_min_margin", "lm_is_argmax", "lm_is_greedy",
    # train n-gram features
    "uni_logp_mean", "uni_logp_min", "bi_logp_first", "bi_logp_mean", "bi_count_first_log1p",
    "tri_logp_first", "tri_logp_mean", "tri_count_first_log1p", "ngram_max_logp",
    # train-store kNN features
    "knn_mass_first", "knn_count_first_log1p", "knn_maxsim_first", "knn_rank_first_log1p",
    "knn_span_mass", "knn_span_count_log1p", "knn_span_maxsim", "knn_frame_mass",
    "knn_frame_count_log1p", "knn_first_sim_gap",
    # context copy features
    "ctx_token_count_log1p", "ctx_first_dist_norm", "ctx_span_count_log1p",
    "ctx_frame_count_log1p", "ctx_word_match",
    # type / suffix / length features
    "n_tokens", "char_len", "starts_space", "is_alpha_lower", "is_content_target",
    "has_digit", "has_apostrophe", "has_punct",
    "suffix_ing", "suffix_ed", "suffix_ly", "suffix_s", "suffix_long",
]
NF = len(FEATURES)
FIDX = {n: i for i, n in enumerate(FEATURES)}
KNN_FEATURE_NAMES = [
    "knn_mass_first", "knn_count_first_log1p", "knn_maxsim_first", "knn_rank_first_log1p",
    "knn_span_mass", "knn_span_count_log1p", "knn_span_maxsim", "knn_frame_mass",
    "knn_frame_count_log1p", "knn_first_sim_gap",
]
LONG_SUFFIXES = ("tion", "sion", "ment", "ness", "able", "ible", "ive", "ous", "ical", "ally")


# --------------------------------------------------------------- piece tables
class PieceInfo:
    """BPE piece strings + word-span rules for the frozen 16k tokenizer."""

    def __init__(self):
        tok = gs.get_tokenizer()
        self.pieces = [gs.decode([i]) for i in range(V)]
        self.word_start_ids = np.asarray(
            [i for i, p in enumerate(self.pieces)
             if p.startswith(" ") and len(p) > 1 and p[1:].isalpha() and p[1:].islower()],
            dtype=np.int32)
        self.cont_ids = np.asarray(
            [i for i, p in enumerate(self.pieces)
             if p and not p.startswith(" ") and p.isalpha() and p.islower()],
            dtype=np.int32)
        self.is_word_start = np.zeros(V, dtype=bool)
        self.is_word_start[self.word_start_ids] = True
        self.is_cont = np.zeros(V, dtype=bool)
        self.is_cont[self.cont_ids] = True
        # per-token type table (columns match the type block of FEATURES)
        self.type_names = ["char_len", "starts_space", "is_alpha_lower", "is_content_target",
                           "has_digit", "has_apostrophe", "has_punct",
                           "suffix_ing", "suffix_ed", "suffix_ly", "suffix_s", "suffix_long"]
        T = np.zeros((V, len(self.type_names)), dtype=np.float32)
        for i, p in enumerate(self.pieces):
            s = p.strip()
            low = s.lower()
            T[i, 0] = len(s)
            T[i, 1] = 1.0 if p.startswith(" ") else 0.0
            T[i, 2] = 1.0 if (s and s.isalpha() and s.islower()) else 0.0
            T[i, 3] = 1.0 if (p.startswith(" ") and s and s.isalpha() and s.islower()
                              and len(s) >= gs.MIN_WORD_LEN and s not in gs.STOP) else 0.0
            T[i, 4] = 1.0 if any(c.isdigit() for c in s) else 0.0
            T[i, 5] = 1.0 if "'" in s or "\u2019" in s else 0.0
            T[i, 6] = 1.0 if any((not c.isalnum()) and c not in " '\u2019" for c in s) else 0.0
            T[i, 7] = 1.0 if low.endswith("ing") else 0.0
            T[i, 8] = 1.0 if low.endswith("ed") else 0.0
            T[i, 9] = 1.0 if low.endswith("ly") else 0.0
            T[i, 10] = 1.0 if low.endswith("s") else 0.0
            T[i, 11] = 1.0 if any(low.endswith(sfx) for sfx in LONG_SUFFIXES) else 0.0
        self.type_table = T

    def span_text(self, span) -> str:
        return "".join(self.pieces[int(t)] for t in span)

    def is_valid_word_span(self, span) -> bool:
        """Span of 1-3 tokens decoding to ' ' + lowercase alpha word (len>=3)."""
        if not (1 <= len(span) <= 3):
            return False
        s = self.span_text(span)
        if not s.startswith(" "):
            return False
        w = s[1:]
        return bool(w) and w.isalpha() and w.islower() and 3 <= len(w) <= 24

    def span_type_features(self, span) -> np.ndarray:
        s = self.span_text(span)
        w = s.strip()
        low = w.lower()
        return np.asarray([
            min(len(w), 40),
            1.0 if s.startswith(" ") else 0.0,
            1.0 if (w and w.isalpha() and w.islower()) else 0.0,
            1.0 if (s.startswith(" ") and w and w.isalpha() and w.islower()
                    and len(w) >= gs.MIN_WORD_LEN and w not in gs.STOP) else 0.0,
            1.0 if any(c.isdigit() for c in w) else 0.0,
            1.0 if "'" in w or "\u2019" in w else 0.0,
            1.0 if any((not c.isalnum()) and c not in " '\u2019" for c in w) else 0.0,
            1.0 if low.endswith("ing") else 0.0,
            1.0 if low.endswith("ed") else 0.0,
            1.0 if low.endswith("ly") else 0.0,
            1.0 if low.endswith("s") else 0.0,
            1.0 if any(low.endswith(sfx) for sfx in LONG_SUFFIXES) else 0.0,
        ], dtype=np.float32)


# --------------------------------------------------------------- n-gram view
class NGramView:
    """Vectorised read-only access to gs.TokenNGram (order 3) train counts."""

    def __init__(self, ng: gs.TokenNGram):
        if ng.order != 3:
            raise ValueError("NGramView needs order=3 TokenNGram")
        self.ng = ng
        self.V = int(ng.V)
        self.k2 = ng.k2.astype(np.int64)
        self.v2 = ng.v2.astype(np.float64)
        self.k3 = ng.k3.astype(np.int64)
        self.v3 = ng.v3.astype(np.float64)
        self.c1 = ng.c1.astype(np.float64)
        self.c1ctx = ng.c1ctx.astype(np.float64)
        self.p1 = ng.p1.astype(np.float64)
        self.cum2 = np.concatenate([[0.0], np.cumsum(self.v2)])
        self.cum3 = np.concatenate([[0.0], np.cumsum(self.v3)])
        self._V64 = np.int64(self.V)

    def bi_prob_arr(self, prev, cur):
        prev = np.asarray(prev, dtype=np.int64)
        cur = np.asarray(cur, dtype=np.int64)
        if len(cur) == 0:
            return np.zeros(0), np.zeros(0)
        key = prev * self._V64 + cur
        pos = np.searchsorted(self.k2, key)
        posc = np.clip(pos, 0, max(len(self.k2) - 1, 0))
        if len(self.k2) == 0:
            cnt = np.zeros(len(cur))
        else:
            cnt = np.where((pos < len(self.k2)) & (self.k2[posc] == key), self.v2[posc], 0.0)
        lo = np.searchsorted(self.k2, prev * self._V64)
        hi = np.searchsorted(self.k2, (prev + 1) * self._V64)
        Tb = (hi - lo).astype(np.float64)
        tot = self.c1ctx[prev]
        p = np.where(tot > 0, (cnt + Tb * self.p1[cur]) / np.maximum(tot + Tb, 1e-12), self.p1[cur])
        return p, cnt

    def tri_prob_arr(self, prev2, prev1, cur):
        prev2 = np.asarray(prev2, dtype=np.int64)
        prev1 = np.asarray(prev1, dtype=np.int64)
        cur = np.asarray(cur, dtype=np.int64)
        p2, c2 = self.bi_prob_arr(prev1, cur)
        ok = prev2 >= 0
        base = np.where(ok, (prev2 * self._V64 + prev1) * self._V64, -1)
        key = np.where(ok, base + cur, -1)
        if len(self.k3) == 0:
            return p2, c2
        pos = np.searchsorted(self.k3, key)
        posc = np.clip(pos, 0, len(self.k3) - 1)
        hit = ok & (pos < len(self.k3)) & (self.k3[posc] == key)
        cnt = np.where(hit, self.v3[posc], 0.0)
        lo = np.where(ok, np.searchsorted(self.k3, np.maximum(base, 0)), 0)
        hi = np.where(ok, np.searchsorted(self.k3, np.maximum(base, 0) + self._V64), 0)
        T3 = (hi - lo).astype(np.float64)
        tot = (self.cum3[hi] - self.cum3[lo]).astype(np.float64)
        p = np.where(tot > 0, (cnt + T3 * p2) / np.maximum(tot + T3, 1e-12), p2)
        return p, cnt

    def span_probs(self, ctx, t0, t1, t2, lens):
        """Per-token uni/bi/tri probabilities and counts for spans [3,C]."""
        toks = [t0.astype(np.int64), t1.astype(np.int64), t2.astype(np.int64)]
        C = len(t0)
        uni = np.zeros((C, 3), dtype=np.float64)
        bi = np.zeros((C, 3), dtype=np.float64)
        tri = np.zeros((C, 3), dtype=np.float64)
        bic = np.zeros((C, 3), dtype=np.float64)
        tric = np.zeros((C, 3), dtype=np.float64)
        ctx = [int(x) for x in ctx]
        for j in range(3):
            mask = lens > j
            if not mask.any():
                continue
            idx = np.flatnonzero(mask)
            cur = toks[j][idx]
            if j == 0:
                prev1 = np.full(len(idx), ctx[-1] if ctx else 0, dtype=np.int64)
                prev2 = np.full(len(idx), ctx[-2] if len(ctx) >= 2 else -1, dtype=np.int64)
            elif j == 1:
                prev1 = toks[0][idx]
                prev2 = np.full(len(idx), ctx[-1] if ctx else -1, dtype=np.int64)
            else:
                prev1 = toks[1][idx]
                prev2 = toks[0][idx]
            uni[idx, j] = self.p1[cur]
            pb, cb = self.bi_prob_arr(prev1, cur)
            if j == 0 and len(ctx) < 2:
                pt, ct = pb, cb
            else:
                pt, ct = self.tri_prob_arr(prev2, prev1, cur)
            bi[idx, j] = pb
            bic[idx, j] = cb
            tri[idx, j] = pt
            tric[idx, j] = ct
        return uni, bi, tri, bic, tric


# --------------------------------------------------------------- kNN source
class KnnSource:
    """Arrays aligned with a retrieval datastore (nxt/prev/nxt2/nxt3 per row)."""

    def __init__(self, nxt, prev, nxt2, nxt3, V_size: int = V):
        self.nxt = np.asarray(nxt, dtype=np.int64)
        self.prev = np.asarray(prev, dtype=np.int64)
        self.nxt2 = np.asarray(nxt2, dtype=np.int64)
        self.nxt3 = np.asarray(nxt3, dtype=np.int64)
        self.N = len(self.nxt)
        self.V = int(V_size)


def train_store_knn_source(store: dict, train_mm, log=print) -> KnnSource:
    """Continuation tokens (nxt, nxt2, nxt3) for each row of the train-only store."""
    import retrieval_readout as rr
    n = int(store["keys"].shape[0])
    nxt = store["nxt"].numpy().astype(np.int64)
    prev = store["prev"].numpy().astype(np.int64)
    rpb = int(rr.ROWS_PER_BLOCK)
    n_blocks = n // rpb
    offsets = rr.train_store_offsets(store["meta"]["n_blocks"], len(train_mm))
    if len(offsets) != n_blocks or n != n_blocks * rpb:
        raise RuntimeError(f"unexpected store layout n={n} n_blocks={n_blocks} offsets={len(offsets)}")
    blk = np.arange(n, dtype=np.int64) // rpb
    loc = np.arange(n, dtype=np.int64) % rpb
    pos = offsets[blk] + rr.MIN_POS + loc
    # verify alignment on a sample before trusting continuation arrays
    chk = np.linspace(0, n - 1, 64).astype(np.int64)
    for r in chk:
        if int(train_mm[pos[r] + 1]) != int(nxt[r]) or int(train_mm[pos[r]]) != int(prev[r]):
            raise RuntimeError(f"train store row alignment failed at row {r}")
    n2 = np.minimum(pos + 2, len(train_mm) - 1)
    n3 = np.minimum(pos + 3, len(train_mm) - 1)
    nxt2 = np.asarray(train_mm[n2]).astype(np.int64)
    nxt3 = np.asarray(train_mm[n3]).astype(np.int64)
    log(f"[ovr] train store kNN source rows={n} verified")
    return KnnSource(nxt, prev, nxt2, nxt3)


# --------------------------------------------------------------- statistics
def ngram_item_rows(ng_view: NGramView, ctx):
    """Bigram/trigram next-token rows (numpy) for the prompt tail."""
    ng = ng_view.ng
    ctx = [int(x) for x in ctx]
    r_tri = np.asarray(ng.row(ctx[-2:] if len(ctx) >= 2 else ctx), dtype=np.float64)
    r_bi = np.asarray(ng.row(ctx[-1:]), dtype=np.float64) if ctx else np.asarray(ng.p1, dtype=np.float64)
    return r_bi, r_tri


def topk_from_row(row: np.ndarray, k: int):
    k = int(min(k, len(row)))
    if k <= 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64)
    idx = np.argpartition(-row, k - 1)[:k]
    idx = idx[np.argsort(-row[idx], kind="stable")]
    return idx.astype(np.int64), row[idx].astype(np.float64)


def row_log_skew(ng_view: NGramView, prev_tok: int) -> float:
    """log1p(#distinct bigram successors of a token)."""
    k2 = ng_view.k2
    lo = np.searchsorted(k2, np.int64(prev_tok) * ng_view._V64)
    hi = np.searchsorted(k2, (np.int64(prev_tok) + 1) * ng_view._V64)
    return float(np.log1p(hi - lo))


# --------------------------------------------------------------- candidate planning
SOURCE_TAGS = ("lm", "ctx", "ngram", "knn", "knn_multi", "ctx_multi", "ng_multi", "lm_multi")


def add_cand(cand: dict, span, tag):
    span = tuple(int(x) for x in span)
    if span not in cand:
        cand[span] = {tag}
    else:
        cand[span].add(tag)


def knn_precompute(sims: np.ndarray, k_idx: np.ndarray, src: KnnSource) -> dict:
    """Aggregate top-K neighbours into per-token and per-span continuation statistics."""
    sims = np.asarray(sims, dtype=np.float32)
    k_idx = np.asarray(k_idx, dtype=np.int64)
    w = np.exp((sims - sims.max()) / KNN_TEMP)
    w = (w / max(float(w.sum()), 1e-12)).astype(np.float32)
    nxt_k = src.nxt[k_idx]
    prev_k = src.prev[k_idx]
    nxt2_k = src.nxt2[k_idx]
    nxt3_k = src.nxt3[k_idx]
    mass = np.bincount(nxt_k, weights=w.astype(np.float64), minlength=src.V).astype(np.float32)
    count = np.bincount(nxt_k, minlength=src.V).astype(np.int32)
    maxsim = np.full(src.V, -1.0, dtype=np.float32)
    np.maximum.at(maxsim, nxt_k, sims)
    order = np.argsort(-mass, kind="stable")
    rank = np.empty(src.V, dtype=np.int32)
    rank[order] = np.arange(src.V, dtype=np.int32)
    span2, span3 = {}, {}
    for j in range(len(k_idx)):
        a, b, c = int(nxt_k[j]), int(nxt2_k[j]), int(nxt3_k[j])
        key2 = (a, b)
        if key2 not in span2:
            span2[key2] = [0.0, 0, -1.0]
        rec = span2[key2]
        rec[0] += float(w[j]); rec[1] += 1
        if float(sims[j]) > rec[2]:
            rec[2] = float(sims[j])
        key3 = (a, b, c)
        if key3 not in span3:
            span3[key3] = [0.0, 0, -1.0]
        rec3 = span3[key3]
        rec3[0] += float(w[j]); rec3[1] += 1
        if float(sims[j]) > rec3[2]:
            rec3[2] = float(sims[j])
    ent = float(-(w.astype(np.float64) * np.log(np.maximum(w.astype(np.float64), 1e-12))).sum()
                / max(math.log(len(w)), 1.0))
    return {
        "sims": sims, "w": w, "nxt_k": nxt_k, "prev_k": prev_k,
        "nxt2_k": nxt2_k, "nxt3_k": nxt3_k,
        "mass": mass, "count": count, "maxsim": maxsim, "rank": rank,
        "span2": span2, "span3": span3,
        "top1_sim": float(sims[0]), "sim_margin": float(sims[0] - sims[1]) if len(sims) > 1 else 0.0,
        "weight_entropy": ent, "K": int(len(k_idx)),
    }


def plan_candidates(pid, logp0, ng_view, knn_stats, piece: PieceInfo, cfg: dict):
    """Plan candidate generation for one item (before cortex continuation forwards)."""
    ctx = [int(x) for x in pid]
    last = ctx[-1] if ctx else 0
    prev = ctx[-2] if len(ctx) >= 2 else None
    lm_top = int(cfg.get("lm_top", LM_TOP))
    cand = {}
    # (1) LM top-K 1-token candidates
    top_idx, _top_val = topk_from_row(logp0, lm_top)
    for t in top_idx:
        add_cand(cand, (int(t),), "lm")
    # (2) context token copies
    seen_ctx = []
    for t in ctx[::-1]:
        if t not in seen_ctx:
            seen_ctx.append(t)
        if len(seen_ctx) >= CTX_TOPK:
            break
    for t in seen_ctx:
        add_cand(cand, (int(t),), "ctx")
    # (3) train n-gram top tokens
    r_bi, r_tri = ngram_item_rows(ng_view, ctx)
    bi_idx, _ = topk_from_row(r_bi, NG_TOP_BI)
    tri_idx, _ = topk_from_row(r_tri, NG_TOP_TRI)
    for t in bi_idx:
        add_cand(cand, (int(t),), "ngram")
    for t in tri_idx:
        add_cand(cand, (int(t),), "ngram")
    # (4) kNN retrieved next tokens
    K = knn_stats["K"]
    for j in range(min(K, KNN_TOK_TOPK)):
        add_cand(cand, (int(knn_stats["nxt_k"][j]),), "knn")
    # (4b) kNN retrieved continuation spans (2-3 tokens, valid single words)
    n_cont = 0
    for j in range(min(K, 64)):
        a, b, c = int(knn_stats["nxt_k"][j]), int(knn_stats["nxt2_k"][j]), int(knn_stats["nxt3_k"][j])
        if piece.is_valid_word_span((a, b)) and (a, b) not in cand:
            add_cand(cand, (a, b), "knn_multi")
            n_cont += 1
            if n_cont >= KNN_CONT_TOP:
                break
    n_cont3 = 0
    for j in range(min(K, 64)):
        a, b, c = int(knn_stats["nxt_k"][j]), int(knn_stats["nxt2_k"][j]), int(knn_stats["nxt3_k"][j])
        if piece.is_valid_word_span((a, b, c)) and (a, b, c) not in cand:
            add_cand(cand, (a, b, c), "knn_multi")
            n_cont3 += 1
            if n_cont3 >= KNN_CONT_TOP:
                break
    # (5) context multi-token word spans (2-3 tokens in prompt)
    n_c2 = n_c3 = 0
    for j in range(len(ctx) - 1):
        sp = (ctx[j], ctx[j + 1])
        if piece.is_valid_word_span(sp) and sp not in cand:
            add_cand(cand, sp, "ctx_multi")
            n_c2 += 1
        if j + 2 < len(ctx):
            sp3 = (ctx[j], ctx[j + 1], ctx[j + 2])
            if piece.is_valid_word_span(sp3) and sp3 not in cand:
                add_cand(cand, sp3, "ctx_multi")
                n_c3 += 1
        if n_c2 >= 12 and n_c3 >= 8:
            break
    # (6) n-gram greedy multi-token word spans (no cortex forward needed)
    ws_tri = [int(t) for t in tri_idx if piece.is_word_start[int(t)]][:4]
    ws_bi = [int(t) for t in bi_idx if piece.is_word_start[int(t)] and int(t) not in ws_tri][:2]
    n_ngm = 0
    for t1 in ws_tri + ws_bi:
        row2 = np.asarray(ng_view.ng.row([last, t1]), dtype=np.float64)
        cont_scores = row2[piece.cont_ids]
        t2 = int(piece.cont_ids[int(np.argmax(cont_scores))])
        if piece.is_valid_word_span((t1, t2)):
            add_cand(cand, (t1, t2), "ng_multi")
            n_ngm += 1
            row3 = np.asarray(ng_view.ng.row([t1, t2]), dtype=np.float64)
            t3 = int(piece.cont_ids[int(np.argmax(row3[piece.cont_ids]))])
            if piece.is_valid_word_span((t1, t2, t3)):
                add_cand(cand, (t1, t2, t3), "ng_multi")
                n_ngm += 1
        if n_ngm >= 20:
            break
    # ---- stage-1 seeds (first tokens that need cortex prefix logits) ----
    m1 = int(cfg.get("seed1", SEED1_EVAL))
    lm_ws = [int(t) for t in top_idx if piece.is_word_start[int(t)]]
    # extra seeds from non-LM multi candidates, ranked by their LM first-token logp
    extra_t1 = []
    for sp in list(cand.keys()):
        if len(sp) >= 2 and sp[0] not in extra_t1:
            extra_t1.append(int(sp[0]))
    extra_t1.sort(key=lambda t: -float(logp0[t]))
    extra_t1 = extra_t1[:8]
    seeds = list(extra_t1)
    seed_set = set(seeds)
    for t in ws_tri + ws_bi:
        if t not in seed_set:
            seeds.append(int(t)); seed_set.add(int(t))
    for t in lm_ws:
        if len(seeds) >= m1 + len(extra_t1) + len(ws_tri) + len(ws_bi):
            break
        if t not in seed_set:
            seeds.append(t); seed_set.add(t)
    # keep only multi-token candidates whose first token is seeded (so LM features exist)
    for sp in [s for s in cand if len(s) >= 2 and s[0] not in seed_set]:
        cand.pop(sp, None)
    lm_seed_priority = [int(t) for t in lm_ws if int(t) in seed_set][:m1]
    plan = {
        "pid": ctx, "cand": cand, "seeds": seeds, "lm_seed_priority": lm_seed_priority,
        "logp0": logp0, "knn_stats": knn_stats, "cfg": dict(cfg),
        "last": last, "prev": prev,
    }
    # gold prefixes for training items are added by the caller via ensure_stage1_seed()
    return plan


def ensure_stage1_seed(plan, t1):
    if int(t1) not in plan["seeds"]:
        plan["seeds"].append(int(t1))


def extend_stage1(plan, rows1: dict, piece: PieceInfo, cfg: dict):
    """Add LM continuation 2-token candidates and plan stage-2 prefixes."""
    cand = plan["cand"]
    ctx = plan["pid"]
    lm_pri = list(plan["lm_seed_priority"])
    m1 = int(cfg.get("seed1", SEED1_EVAL))
    lm_distinct = []
    for s in plan["seeds"]:
        if s in lm_pri and s not in lm_distinct:
            lm_distinct.append(s)
    lm_distinct = lm_distinct[:m1]
    c2 = int(cfg.get("cont_top", CONT_TOP_EVAL))
    stage2 = []  # list of (t1,t2)
    stage2_set = set()
    cont_ids = piece.cont_ids
    for t1 in plan["seeds"]:
        row = rows1.get(int(t1))
        if row is None:
            continue
        is_lm_seed = int(t1) in lm_distinct
        lp_cont = row[cont_ids]
        kk = c2 if is_lm_seed else 1
        kk = min(kk, len(cont_ids))
        sel = cont_ids[np.argpartition(-lp_cont, kk - 1)[:kk]]
        sel = sel[np.argsort(-row[sel], kind="stable")]
        added = 0
        for t2 in sel:
            sp = (int(t1), int(t2))
            if piece.is_valid_word_span(sp):
                add_cand(cand, sp, "lm_multi" if is_lm_seed else "lm_cont")
                added += 1
        # greedy extension to 3 tokens for top seeds
        if is_lm_seed and len(lm_distinct) and lm_distinct.index(int(t1)) < GREEDY3_SEEDS:
            t2g = int(sel[0]) if len(sel) else None
            if t2g is not None and piece.is_valid_word_span((int(t1), t2g)):
                if (int(t1), t2g) not in stage2_set:
                    stage2.append((int(t1), t2g)); stage2_set.add((int(t1), t2g))
    # all 3-token candidates currently in cand need their (t1,t2) prefix row
    for sp in list(cand.keys()):
        if len(sp) == 3 and (sp[0], sp[1]) not in stage2_set:
            stage2.append((sp[0], sp[1])); stage2_set.add((sp[0], sp[1]))
    plan["stage2"] = stage2
    return plan


def extend_stage2(plan, rows2: dict, piece: PieceInfo, cfg: dict):
    """Add greedy 3-token LM word spans and finalize candidate list."""
    cand = plan["cand"]
    for (t1, t2) in plan.get("stage2", []):
        row = rows2.get((int(t1), int(t2)))
        if row is None:
            continue
        lp_cont = row[piece.cont_ids]
        t3 = int(piece.cont_ids[int(np.argmax(lp_cont))])
        sp3 = (int(t1), int(t2), t3)
        if piece.is_valid_word_span(sp3):
            add_cand(cand, sp3, "lm_multi")
    # Drop candidates whose LM prefix rows would be missing (should not happen) and
    # keep all 1-token candidates; cap multi-token candidates deterministically.
    multi = [sp for sp in cand if len(sp) >= 2]
    if len(multi) > MULTI_CAP:
        # keep order of insertion (LM-ranked seeds first, then non-LM)
        keep = set(multi[:MULTI_CAP])
        for sp in multi[MULTI_CAP:]:
            cand.pop(sp, None)
    # Remove invalid spans (type sanity): keep all 1-token (any token may be a pred)
    bad = [sp for sp in cand if len(sp) >= 2 and not piece.is_valid_word_span(sp)]
    for sp in bad:
        cand.pop(sp, None)
    plan["cand_list"] = list(cand.keys())
    return plan


def plan_prefix_needs(plan, gold_span=None, is_train=False):
    """Return stage1 seeds list and stage2 prefix list needed for this item."""
    if is_train and gold_span is not None and len(gold_span) >= 2:
        ensure_stage1_seed(plan, gold_span[0])
        if len(gold_span) == 3 and tuple(gold_span[:2]) not in plan.get("stage2_pre", []):
            pass
    return plan


def knn_features_for_span(knn_stats, span):
    t0 = int(span[0])
    mass0 = float(knn_stats["mass"][t0])
    cnt0 = int(knn_stats["count"][t0])
    ms0 = float(knn_stats["maxsim"][t0])
    rk0 = int(knn_stats["rank"][t0])
    if len(span) == 2:
        rec = knn_stats["span2"].get((t0, int(span[1])))
    elif len(span) == 3:
        rec = knn_stats["span3"].get((t0, int(span[1]), int(span[2])))
    else:
        rec = None
    if rec is None:
        sm, sc, sms = 0.0, 0, -1.0
    else:
        sm, sc, sms = float(rec[0]), int(rec[1]), float(rec[2])
    return [mass0, math.log1p(cnt0), ms0, math.log1p(rk0),
            sm, math.log1p(sc), sms,
            float(knn_stats.get("frame_mass", 0.0)),
            math.log1p(int(knn_stats.get("frame_count", 0))),
            ms0 - knn_stats["top1_sim"]]


def make_knn_stats_with_frame(knn_stats, ctx):
    """Add frame (neighbour prev == last prompt token) stats."""
    if "frame_mass" in knn_stats:
        return knn_stats
    last = int(ctx[-1]) if ctx else -1
    m = knn_stats["prev_k"] == last
    w = knn_stats["w"]
    knn_stats["frame_mass"] = float(w[m].sum()) if m.any() else 0.0
    knn_stats["frame_count"] = int(m.sum())
    return knn_stats


# --------------------------------------------------------------- feature matrix
def build_feature_matrix(plan, cand_order, rows1, rows2, ng_view: NGramView,
                         piece: PieceInfo, knn_stats: dict, ctx_features: dict | None = None):
    """Compute [C, NF] feature matrix for candidates in cand_order (list of tuples)."""
    C = len(cand_order)
    ctx = plan["pid"]
    last = int(ctx[-1]) if ctx else 0
    logp0 = plan["logp0"]
    order0 = np.argsort(-logp0, kind="stable")
    rank0 = np.empty(V, dtype=np.int32)
    rank0[order0] = np.arange(V, dtype=np.int32)
    # arrays
    t0 = np.zeros(C, dtype=np.int64)
    t1 = np.zeros(C, dtype=np.int64)
    t2 = np.zeros(C, dtype=np.int64)
    lens = np.zeros(C, dtype=np.int32)
    for i, sp in enumerate(cand_order):
        lens[i] = len(sp)
        t0[i] = sp[0]
        if len(sp) >= 2:
            t1[i] = sp[1]
        if len(sp) >= 3:
            t2[i] = sp[2]
    valid = np.arange(3)[None, :] < lens[:, None]  # [C,3]
    # ---- LM features
    lp = np.full((C, 3), -np.inf, dtype=np.float64)
    mgn = np.zeros((C, 3), dtype=np.float64)
    greedy = np.ones(C, dtype=bool)
    lp[:, 0] = logp0[t0]
    mgn[:, 0] = logp0[t0] - float(logp0.max())
    greedy &= (t0 == int(np.argmax(logp0)))
    idx2 = np.flatnonzero(lens >= 2)
    if len(idx2):
        u0 = np.unique(t0[idx2])
        for u in u0:
            row = rows1.get(int(u))
            if row is None:
                raise RuntimeError(f"missing stage1 logp row for seed {int(u)}")
            m = idx2[t0[idx2] == u]
            lp[m, 1] = row[t1[m]]
            mgn[m, 1] = lp[m, 1] - float(row.max())
            greedy[m] &= (t1[m] == int(np.argmax(row)))
    idx3 = np.flatnonzero(lens >= 3)
    if len(idx3):
        pairs = {}
        for i in idx3:
            pairs.setdefault((int(t0[i]), int(t1[i])), []).append(i)
        for (a, b), ii in pairs.items():
            row = rows2.get((a, b))
            if row is None:
                raise RuntimeError(f"missing stage2 logp row for prefix {(a, b)}")
            ii = np.asarray(ii, dtype=np.int64)
            lp[ii, 2] = row[t2[ii]]
            mgn[ii, 2] = lp[ii, 2] - float(row.max())
            greedy[ii] &= (t2[ii] == int(np.argmax(row)))
    lp_masked = np.where(valid, lp, 0.0)
    total_lp = lp_masked.sum(1)
    mean_lp = total_lp / lens
    min_lp = np.where(valid, lp, np.inf).min(1)
    last_col = np.maximum(lens - 1, 0)
    last_lp = lp[np.arange(C), last_col]
    min_mgn = np.where(valid, mgn, 0.0).min(1)
    # ---- n-gram features
    uni, bi, tri, bic, tric = ng_view.span_probs(ctx, t0, t1, t2, lens)
    with np.errstate(divide="ignore"):
        uni_lp = np.log(np.maximum(uni, 1e-300))
        bi_lp = np.log(np.maximum(bi, 1e-300))
        tri_lp = np.log(np.maximum(tri, 1e-300))
    uni_mean = np.where(valid, uni_lp, 0.0).sum(1) / lens
    uni_min = np.where(valid, uni_lp, np.inf).min(1)
    bi_mean = np.where(valid, bi_lp, 0.0).sum(1) / lens
    tri_mean = np.where(valid, tri_lp, 0.0).sum(1) / lens
    ng_max = np.where(valid, tri_lp, -np.inf).max(1)
    # ---- kNN features
    knn_list = [knn_features_for_span(knn_stats, sp) for sp in cand_order]
    knn_arr = np.asarray(knn_list, dtype=np.float32)
    if len(knn_arr) == 0:
        knn_arr = np.zeros((0, 10), dtype=np.float32)
    # ---- context features
    prompt_tok_counts = ctx_features["tok_counts"] if ctx_features else None
    if prompt_tok_counts is None:
        prompt_tok_counts = np.bincount(np.asarray(ctx, dtype=np.int64), minlength=V)
    lastpos = ctx_features["lastpos"] if ctx_features else {}
    d2 = ctx_features["d2"] if ctx_features else {}
    d3 = ctx_features["d3"] if ctx_features else {}
    prompt_words = ctx_features["words"] if ctx_features else set()
    ctx_tok_cnt = np.asarray([prompt_tok_counts[int(t)] for t in t0], dtype=np.float64)
    ctx_dist = np.asarray([(len(ctx) - lastpos.get(int(t), -10 ** 9)) / max(len(ctx), 1)
                           if int(t) in lastpos else 1.0 for t in t0], dtype=np.float64)
    ctx_span_cnt = np.zeros(C, dtype=np.float64)
    for i, sp in enumerate(cand_order):
        if len(sp) == 2:
            ctx_span_cnt[i] = d2.get((int(sp[0]), int(sp[1])), 0)
        elif len(sp) == 3:
            ctx_span_cnt[i] = d3.get((int(sp[0]), int(sp[1]), int(sp[2])), 0)
    ctx_frame_cnt = np.asarray([d2.get((last, int(t)), 0) for t in t0], dtype=np.float64)
    ctx_word_match = np.asarray(
        [1.0 if piece.span_text(sp).strip().lower() in prompt_words else 0.0 for sp in cand_order],
        dtype=np.float32)
    # ---- type features
    type_arr = np.zeros((C, len(piece.type_names)), dtype=np.float32)
    is1 = lens == 1
    if is1.any():
        type_arr[is1] = piece.type_table[t0[is1]]
    for i in np.flatnonzero(~is1):
        type_arr[i] = piece.span_type_features(cand_order[i])
    # ---- item-level features
    p0 = np.exp(logp0.astype(np.float64) - float(logp0.max()))
    p0 = p0 / max(float(p0.sum()), 1e-300)
    ent = float(-(p0 * np.log(np.maximum(p0, 1e-300))).sum() / math.log(V))
    item_feats = np.asarray([
        ent, float(logp0.max()), knn_stats["top1_sim"], knn_stats["sim_margin"],
        knn_stats["weight_entropy"], math.log(max(len(ctx), 1)),
        math.log(max(float(ng_view.p1[last]), 1e-300)), row_log_skew(ng_view, last),
    ], dtype=np.float32)
    # ---- assemble
    X = np.zeros((C, NF), dtype=np.float32)
    col = 0
    X[:, col] = item_feats[0]; col += 1
    X[:, col] = item_feats[1]; col += 1
    X[:, col] = item_feats[2]; col += 1
    X[:, col] = item_feats[3]; col += 1
    X[:, col] = item_feats[4]; col += 1
    X[:, col] = item_feats[5]; col += 1
    X[:, col] = item_feats[6]; col += 1
    X[:, col] = item_feats[7]; col += 1
    X[:, col] = lp[:, 0]; col += 1
    X[:, col] = total_lp; col += 1
    X[:, col] = mean_lp; col += 1
    X[:, col] = min_lp; col += 1
    X[:, col] = last_lp; col += 1
    X[:, col] = np.log1p(rank0[t0]); col += 1
    X[:, col] = mgn[:, 0]; col += 1
    X[:, col] = min_mgn; col += 1
    X[:, col] = (t0 == int(np.argmax(logp0))).astype(np.float32); col += 1
    X[:, col] = greedy.astype(np.float32); col += 1
    X[:, col] = uni_mean; col += 1
    X[:, col] = uni_min; col += 1
    X[:, col] = bi_lp[:, 0]; col += 1
    X[:, col] = bi_mean; col += 1
    X[:, col] = np.log1p(bic[:, 0]); col += 1
    X[:, col] = tri_lp[:, 0]; col += 1
    X[:, col] = tri_mean; col += 1
    X[:, col] = np.log1p(tric[:, 0]); col += 1
    X[:, col] = ng_max; col += 1
    for j in range(10):
        X[:, col] = knn_arr[:, j]; col += 1
    X[:, col] = np.log1p(ctx_tok_cnt); col += 1
    X[:, col] = ctx_dist; col += 1
    X[:, col] = np.log1p(ctx_span_cnt); col += 1
    X[:, col] = np.log1p(ctx_frame_cnt); col += 1
    X[:, col] = ctx_word_match; col += 1
    X[:, col] = lens; col += 1
    for j in range(len(piece.type_names)):
        X[:, col] = type_arr[:, j]; col += 1
    if col != NF:
        raise RuntimeError(f"feature column mismatch {col} != {NF}")
    X = np.nan_to_num(X, nan=0.0, posinf=50.0, neginf=-50.0)
    X = np.clip(X, -60.0, 60.0)
    return X


def ctx_feature_cache(pid):
    ctx = [int(x) for x in pid]
    counts = np.bincount(np.asarray(ctx, dtype=np.int64), minlength=V)
    lastpos = {}
    for i, t in enumerate(ctx):
        lastpos[int(t)] = i
    d2, d3 = {}, {}
    for j in range(len(ctx) - 1):
        k = (ctx[j], ctx[j + 1]); d2[k] = d2.get(k, 0) + 1
        if j + 2 < len(ctx):
            k3 = (ctx[j], ctx[j + 1], ctx[j + 2]); d3[k3] = d3.get(k3, 0) + 1
    words = set(w.lower() for w in gs.WORD_RE.findall(gs.decode(ctx)))
    return {"tok_counts": counts, "lastpos": lastpos, "d2": d2, "d3": d3, "words": words}


# --------------------------------------------------------------- model
def make_model(kind="mlp", nf=NF, hidden=64):
    import torch.nn as nn
    if kind == "mlp":
        class RerankerMLP(nn.Module):
            def __init__(self):
                super().__init__()
                self.lin1 = nn.Linear(nf, hidden)
                self.lin2 = nn.Linear(hidden, 1)

            def forward(self, x):
                return self.lin2(nn.functional.gelu(self.lin1(x))).squeeze(-1)
        return RerankerMLP()
    if kind == "logistic":
        class RerankerLogistic(nn.Module):
            def __init__(self):
                super().__init__()
                self.lin = nn.Linear(nf, 1)

            def forward(self, x):
                return self.lin(x).squeeze(-1)
        return RerankerLogistic()
    raise ValueError(kind)


def count_params(model) -> int:
    return int(sum(p.numel() for p in model.parameters()))


# --------------------------------------------------------------- train items
def build_train_items(n_items: int = TRAIN_ITEMS_N, seed: int = SEED, log=print):
    """Mine natural cloze items from corpus_v2/v2_16k/train.bin only (token-aligned)."""
    tok = gs.get_tokenizer()
    train = np.memmap(gs.TRAIN_BIN, dtype=np.uint16, mode="r")
    rng = random.Random(seed)
    n_total = len(train)
    # deterministic spread of windows across the train token stream
    n_windows = 260
    base_offsets = np.linspace(600, n_total - 2600, n_windows).astype(np.int64)
    pools = []
    used_gold = {}
    items = []
    for wi, off in enumerate(base_offsets):
        off = int(off + rng.randrange(0, 800))
        seg = np.asarray(train[off:off + 2048]).astype(np.int64)
        text = gs.decode(seg)
        ids2 = gs.encode(text)
        n_match = len(seg)
        if ids2 != seg.tolist():
            # trim to the common prefix (boundary-only mismatch expected)
            lim = min(len(seg), len(ids2))
            k = next((j for j in range(lim) if seg[j] != ids2[j]), lim)
            if k < 1200:
                continue
            # re-decode the matching token prefix
            seg = seg[:k]
            text = gs.decode(seg)
            ids2 = gs.encode(text)
            if ids2 != seg.tolist():
                continue
        enc = tok.encode(text, add_special_tokens=False)
        nids = np.asarray(enc.ids, dtype=np.int64)
        if len(nids) != len(seg):
            continue
        starts = np.asarray([o[0] for o in enc.offsets], dtype=np.int64)
        ends = np.asarray([o[1] for o in enc.offsets], dtype=np.int64)
        # sentence spans (same rules as the frozen builder, raw text offsets)
        seps = [m.end() for m in re.finditer(r"(?<=[.!?])\s+", text)]
        s_starts = [0] + seps
        s_ends = seps + [len(text)]
        spans = []
        for a, b in zip(s_starts, s_ends):
            s = text[a:b]
            ws_ = gs.WORD_RE.findall(s)
            if not (6 <= len(ws_) <= 32) or len(s) > 260:
                continue
            low = s.lower()
            if any(j in low for j in gs.JUNK):
                continue
            if sum(1 for w in ws_ if len(w) >= 3 and w[0].islower()) < 4:
                continue
            spans.append((a, b, s))
        for si, (sa, sb, s) in enumerate(spans):
            for m in gs.WORD_RE.finditer(s):
                w = m.group(0)
                if not (w.isascii() and w.isalpha()) or not w.islower():
                    continue
                g = w.lower()
                if not gs.content_target_ok(g):
                    continue
                if used_gold.get(g, 0) >= 3:
                    continue
                ws_c, we_c = sa + m.start(), sa + m.end()
                t_a = int(np.searchsorted(starts, ws_c, side="right") - 1)
                t_a = max(t_a, 0)
                if text[starts[t_a]:ws_c].strip() != "":
                    continue
                t_hi = t_a
                while t_hi < len(nids) - 1 and ends[t_hi] < we_c:
                    t_hi += 1
                if int(ends[t_hi]) != we_c:
                    continue
                if t_hi - t_a + 1 > gs.MAX_ANSWER_TOKENS:
                    continue
                sent_words_before = len(gs.WORD_RE.findall(s[:m.start()]))
                p_start_char = sa
                if sent_words_before < 6:
                    if si == 0:
                        continue
                    pa, pb, ps = spans[si - 1]
                    if len(gs.WORD_RE.findall(ps)) < 6:
                        continue
                    p_start_char = pa
                p_lo = int(np.searchsorted(starts, p_start_char, side="right") - 1)
                p_lo = max(p_lo, 0)
                pid = nids[p_lo:t_a]
                aid = nids[t_a:t_hi + 1]
                if len(pid) < gs.MIN_PROMPT_TOKENS or len(pid) > gs.PROMPT_MAX_TOKENS:
                    continue
                if len(pid) + len(aid) > gs.LM_CTX - 4:
                    continue
                prompt = gs.decode(pid)
                answer = gs.decode(aid)
                if answer.strip().lower() != g:
                    continue
                if not answer.startswith(" "):
                    continue
                if gs.encode(prompt) != pid.tolist() or gs.encode(answer) != aid.tolist():
                    continue
                if re.search(rf"\b{re.escape(g)}\b", prompt.lower()):
                    continue
                if not gs.contiguous_in_book(seg, list(pid) + list(aid)):
                    continue
                pools.append({
                    "window": wi, "offset": off, "pid": [int(x) for x in pid],
                    "aid": [int(x) for x in aid], "answer": answer, "gold": g,
                    "prompt": prompt, "n_answer_tokens": int(len(aid)),
                })
        if (wi + 1) % 20 == 0:
            log(f"[ovr] window {wi+1}/{len(base_offsets)} valid={len(pools)} ({time.time():.0f})")
    rng.shuffle(pools)
    per_window = {}
    for p in pools:
        if len(items) >= n_items:
            break
        if per_window.get(p["window"], 0) >= 12:
            continue
        if used_gold.get(p["gold"], 0) >= 3:
            continue
        used_gold[p["gold"]] = used_gold.get(p["gold"], 0) + 1
        per_window[p["window"]] = per_window.get(p["window"], 0) + 1
        p = dict(p)
        p["item_id"] = f"train:{len(items):04d}"
        items.append(p)
    if len(items) < 200:
        raise RuntimeError(f"only {len(items)} train items mined")
    log(f"[ovr] built {len(items)} train items from train.bin (unique golds {len(used_gold)})")
    return items


# --------------------------------------------------------------- cortex helpers
def forward_prompts_last(cortex, pids, device, batch_size=8):
    """Last-position log-prob rows [N,V] float32 numpy and h_last [N,d] numpy."""
    import torch
    model = cortex.model.eval()
    N = len(pids)
    order = sorted(range(N), key=lambda i: len(pids[i]))
    logp = np.zeros((N, V), dtype=np.float32)
    hlast = np.zeros((N, cortex.d), dtype=np.float32)
    with torch.inference_mode():
        for b0 in range(0, N, batch_size):
            idxs = order[b0:b0 + batch_size]
            lens = [len(pids[i]) for i in idxs]
            T = max(lens)
            xb = torch.full((len(idxs), T), 0, dtype=torch.long, device=device)
            for r, i in enumerate(idxs):
                xb[r, :lens[r]] = torch.as_tensor(pids[i], dtype=torch.long, device=device)
            logits, _loss, h = model(xb)
            ar = torch.arange(len(idxs), device=device)
            li = torch.as_tensor([l - 1 for l in lens], dtype=torch.long, device=device)
            lg = logits[ar, li].float()
            lp = torch.log_softmax(lg, dim=-1)
            lp_np = lp.cpu().numpy().astype(np.float32)
            h_np = h[ar, li].float().cpu().numpy().astype(np.float32)
            for r, i in enumerate(idxs):
                logp[i] = lp_np[r]
                hlast[i] = h_np[r]
    return logp, hlast


def forward_prefixes_last(cortex, prefixes, device, batch_size=32):
    """Last-position log-prob rows for a list of prefix id sequences."""
    import torch
    if not prefixes:
        return np.zeros((0, V), dtype=np.float32)
    model = cortex.model.eval()
    N = len(prefixes)
    order = sorted(range(N), key=lambda i: len(prefixes[i]))
    out = np.zeros((N, V), dtype=np.float32)
    with torch.inference_mode():
        for b0 in range(0, N, batch_size):
            idxs = order[b0:b0 + batch_size]
            lens = [len(prefixes[i]) for i in idxs]
            T = max(lens)
            xb = torch.zeros((len(idxs), T), dtype=torch.long, device=device)
            for r, i in enumerate(idxs):
                seq = prefixes[i]
                xb[r, :len(seq)] = torch.as_tensor(seq, dtype=torch.long, device=device)
            logits, _loss, _h = model(xb)
            li = torch.as_tensor([l - 1 for l in lens], dtype=torch.long, device=device)
            ar = torch.arange(len(idxs), device=device)
            lp = torch.log_softmax(logits[ar, li].float(), dim=-1)
            lp_np = lp.cpu().numpy().astype(np.float32)
            for r, i in enumerate(idxs):
                out[i] = lp_np[r]
    return out


def batch_retrieve(ret, h_last, device, k=KNN_K, chunk=16):
    import torch
    h = torch.as_tensor(h_last, dtype=torch.float32, device=device)
    sims, idx = ret.retrieve(h, k=k, chunk=chunk)
    return sims.cpu().numpy().astype(np.float32), idx.cpu().numpy().astype(np.int64)


def select_training_rows(X, cand_list, gold_span, rng, cap=TRAIN_ROWS_CAP):
    """Deterministic candidate subsample for the training cache (gold always kept)."""
    C = len(cand_list)
    gold_idx = None
    for i, sp in enumerate(cand_list):
        if sp == gold_span:
            gold_idx = i
            break
    sel = []
    if gold_idx is not None:
        sel.append(gold_idx)
    multi = [i for i, sp in enumerate(cand_list) if len(sp) >= 2]
    for i in multi:
        if i != gold_idx:
            sel.append(i)
    top_lm = [i for i in range(min(25, C)) if i != gold_idx]
    sel.extend(top_lm)
    beyond = [i for i in range(min(LM_TOP_TRAIN, C), C) if i != gold_idx and len(cand_list[i]) == 1]
    rng.shuffle(beyond)
    sel.extend(beyond[:60])
    chosen = set(sel)
    rest = [i for i in range(C) if i not in chosen]
    need = max(0, cap - len(sel))
    if rest and need > 0:
        sel.extend(rng.sample(rest, min(need, len(rest))))
    sel = sorted(set(sel))
    if gold_idx is not None and gold_idx not in sel:
        sel = [gold_idx] + sel
    return sel, gold_idx


def process_items(cortex, ret, ret_src: KnnSource, ng_view: NGramView, piece: PieceInfo,
                  items, device, cfg: dict, mode: str, log=print, rng_seed=SEED):
    """Run the full candidate-generation + feature pipeline over a list of items.

    items: list of dicts with 'pid' and for train also 'gold'/'aid', for eval
    'gold_span' etc. mode in {'train','eval_open','eval_mc'}.
    Returns list of per-item result dicts.
    """
    t0 = time.time()
    N = len(items)
    pids = [it["pid"] for it in items]
    logp0_all, h_last_all = forward_prompts_last(cortex, pids, device)
    knn_sims, knn_idx = batch_retrieve(ret, h_last_all, device)
    log(f"[ovr] {mode}: prompts {N}, retrieval done ({time.time()-t0:.1f}s)")
    results = []
    for bi in range(N):
        it = items[bi]
        pid = [int(x) for x in it["pid"]]
        logp0 = logp0_all[bi]
        kst = knn_precompute(knn_sims[bi], knn_idx[bi], ret_src)
        make_knn_stats_with_frame(kst, pid)
        cfeat = ctx_feature_cache(pid)
        if mode == "eval_mc":
            spans = [tuple(int(x) for x in c) for c in it["cand_ids"]]
            # dedupe preserving order
            uniq, seen = [], set()
            for sp in spans:
                if sp not in seen:
                    seen.add(sp); uniq.append(sp)
            cand_list = uniq
            seeds = sorted({sp[0] for sp in cand_list if len(sp) >= 2})
            pref1 = [pid + [int(s)] for s in seeds]
            rows1_np = forward_prefixes_last(cortex, pref1, device)
            rows1 = {int(s): rows1_np[j] for j, s in enumerate(seeds)}
            need2 = sorted({(int(sp[0]), int(sp[1])) for sp in cand_list if len(sp) == 3})
            pref2 = [pid + [a, b] for (a, b) in need2]
            rows2_np = forward_prefixes_last(cortex, pref2, device)
            rows2 = {pair: rows2_np[j] for j, pair in enumerate(need2)}
            X = build_feature_matrix(
                {"pid": pid, "logp0": logp0}, cand_list, rows1, rows2, ng_view, piece, kst, cfeat)
            gold_span = spans[int(it["gold_idx"])]
            gold_idx = cand_list.index(gold_span)
            res = {
                "id": it["id"], "book": it["book"], "features": X.astype(np.float16),
                "cand_ids": np.asarray(
                    [list(sp) + [-1] * (3 - len(sp)) for sp in cand_list], dtype=np.int16),
                "lens": np.asarray([len(sp) for sp in cand_list], dtype=np.int8),
                "gold_idx": int(gold_idx), "gold_span": [int(x) for x in gold_span],
                "gold_n_tokens": len(gold_span), "gold_answer": it["answer"],
            }
            results.append(res)
            continue
        # ---- open / train: generate candidate plan
        plan = plan_candidates(pid, logp0, ng_view, kst, piece, cfg)
        gold_span = None
        if mode == "train":
            gold_span = tuple(int(x) for x in it["aid"])
            if len(gold_span) >= 2:
                ensure_stage1_seed(plan, gold_span[0])
        # stage 1 prefixes
        seeds = list(plan["seeds"])
        pref1 = [pid + [int(s)] for s in seeds]
        rows1_np = forward_prefixes_last(cortex, pref1, device)
        rows1 = {int(s): rows1_np[j] for j, s in enumerate(seeds)}
        extend_stage1(plan, rows1, piece, cfg)
        if mode == "train" and gold_span is not None and len(gold_span) == 3:
            if tuple(gold_span[:2]) not in plan["stage2"]:
                plan["stage2"].append(tuple(gold_span[:2]))
        # stage 2 prefixes
        stage2 = list(plan["stage2"])
        pref2 = [pid + [int(a), int(b)] for (a, b) in stage2]
        rows2_np = forward_prefixes_last(cortex, pref2, device)
        rows2 = {(int(a), int(b)): rows2_np[j] for j, (a, b) in enumerate(stage2)}
        extend_stage2(plan, rows2, piece, cfg)
        if mode == "train":
            # gold always present as a candidate label for training
            add_cand(plan["cand"], gold_span, "gold")
            plan["cand_list"] = list(plan["cand"].keys())
        cand_list = plan["cand_list"]
        X = build_feature_matrix(plan, cand_list, rows1, rows2, ng_view, piece, kst, cfeat)
        if mode == "train":
            rng = random.Random(f"{rng_seed}:{it['item_id']}")
            sel, gold_idx = select_training_rows(X, cand_list, gold_span, rng)
            gold_first_idx = next((i for i, sp in enumerate(cand_list) if sp[0] == gold_span[0]), None)
            res = {
                "item_id": it["item_id"], "window": it.get("window"),
                "features": X[sel].astype(np.float16), "label": int(gold_idx in sel),
                "gold_local": int(sel.index(gold_idx)) if gold_idx in sel else -1,
                "ids": np.asarray(
                    [list(cand_list[i]) + [-1] * (3 - len(cand_list[i])) for i in sel], dtype=np.int16),
                "lens": np.asarray([len(cand_list[i]) for i in sel], dtype=np.int8),
                "gold_span": [int(x) for x in gold_span], "gold_n_tokens": len(gold_span),
                "answer": it["answer"],
                "gold_in_cand": int(gold_idx is not None),
                "gold_first_in_cand": int(gold_first_idx is not None),
                "n_candidates_full": len(cand_list),
            }
            results.append(res)
        else:
            gold_span = tuple(int(x) for x in it["gold_span"])
            gold_idx = next((i for i, sp in enumerate(cand_list) if sp == gold_span), None)
            first_idx = next((i for i, sp in enumerate(cand_list) if sp[0] == gold_span[0]), None)
            # source coverage bookkeeping (oracle ceiling by source)
            src_cov = {tag: 0 for tag in SOURCE_TAGS}
            for sp, tags in plan["cand"].items():
                if sp == gold_span:
                    for tg in tags:
                        if tg in src_cov:
                            src_cov[tg] = 1
            res = {
                "id": it["id"], "book": it["book"], "item_id": it["item_id"],
                "features": X.astype(np.float16),
                "cand_ids": np.asarray(
                    [list(sp) + [-1] * (3 - len(sp)) for sp in cand_list], dtype=np.int16),
                "lens": np.asarray([len(sp) for sp in cand_list], dtype=np.int8),
                "gold_span": [int(x) for x in gold_span], "gold_idx": int(gold_idx) if gold_idx is not None else -1,
                "gold_first_idx": int(first_idx) if first_idx is not None else -1,
                "gold_first_covered": int(first_idx is not None),
                "gold_covered": int(gold_idx is not None),
                "gold_n_tokens": len(gold_span), "gold_answer": it["answer"],
                "freq_first_tok": int(ng_view.ng.c1[int(gold_span[0])]),
                "source_cov": src_cov,
                "n_candidates": len(cand_list),
            }
            results.append(res)
        if (bi + 1) % 25 == 0 or bi + 1 == N:
            log(f"[ovr] {mode}: {bi+1}/{N} items ({time.time()-t0:.1f}s)")
    logf = {"logp0": logp0_all, "h_last": h_last_all}
    return results, logf


# --------------------------------------------------------------- stage: items
def stage_items(args):
    ART_DIR.mkdir(parents=True, exist_ok=True)
    items = build_train_items(n_items=int(args.n_items), seed=SEED)
    # provenance assertions: train items never from frozen books
    meta = json.loads((ROOT / "corpus_v2" / "meta.json").read_text(encoding="utf-8"))
    overlap = sorted(set(meta.get("train_ids", [])) & set(gs.BOOK_IDS))
    if overlap:
        raise RuntimeError(f"frozen books overlap train split: {overlap}")
    payload = {
        "meta": {
            "source": "corpus_v2/v2_16k/train.bin only",
            "train_bin_sha256": gs.sha256_file(gs.TRAIN_BIN),
            "frozen_book_ids": list(gs.BOOK_IDS),
            "train_split_overlap_with_frozen": overlap,
            "n_items": len(items),
            "seed": SEED,
            "built_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
        "items": items,
    }
    TRAIN_ITEMS_PATH.write_text(json.dumps(payload), encoding="utf-8")
    print(f"[ovr] wrote {TRAIN_ITEMS_PATH} items={len(items)}")


def load_train_items():
    p = json.loads(TRAIN_ITEMS_PATH.read_text(encoding="utf-8"))
    return p["items"], p["meta"]


def load_frozen_tasks():
    meta = json.loads(gs.TASKS_META_PATH.read_text(encoding="utf-8"))
    sha = gs.sha256_file(gs.TASKS_PATH)
    if sha != meta.get("tasks_sha256"):
        raise RuntimeError(f"frozen tasks sha mismatch {sha[:12]} != {meta.get('tasks_sha256','')[:12]}")
    tasks = [json.loads(l) for l in gs.TASKS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    return tasks, meta


def build_model_ctx(device=None):
    import torch
    import retrieval_readout as rr
    from cortex_v2 import OwnCortex
    from train_cortex import load_checkpoint  # noqa: F401
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    cortex = OwnCortex(gs.CHECKPOINT, device=dev)
    train_mm = np.memmap(gs.TRAIN_BIN, dtype=np.uint16, mode="r")
    n_fit = min(12_000_000, len(train_mm))
    t0 = time.time()
    ng = gs.TokenNGram(order=3).fit(np.asarray(train_mm[:n_fit]).astype(np.int64))
    print(f"[ovr] ngram fit {n_fit} tokens ({time.time()-t0:.1f}s)", flush=True)
    ng_view = NGramView(ng)
    store = rr.load_train_store(rr.STORE_PATH)
    ret = rr.Retriever(store, "cos", dev)
    ret_src = train_store_knn_source(store, train_mm)
    piece = PieceInfo()
    return cortex, dev, ng_view, ret, ret_src, piece


# --------------------------------------------------------------- stage: feat-eval
def stage_feat_eval(args):
    import torch
    import retrieval_readout as rr  # noqa: F401
    ART_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tasks, meta = load_frozen_tasks()
    sha_before = gs.sha256_file(gs.TASKS_PATH)
    ck_before = gs.sha256_file(gs.CHECKPOINT)
    open_tasks = [t for t in tasks if t["family"] == "cloze_open"]
    mc_tasks = [t for t in tasks if t["family"] == "cloze_mc"]
    # unique prompts shared across open/mc
    prompt_key = {}
    items = []
    for split, ts in (("open", open_tasks), ("mc", mc_tasks)):
        for t in ts:
            pid = gs.encode(t["prompt"])
            key = tuple(pid)
            if key not in prompt_key:
                prompt_key[key] = len(prompt_key)
            if split == "open":
                aid = gs.encode(t["answer"])
                items.append({
                    "mode": "open", "key": key, "pid": pid, "id": t["id"], "book": t["book"],
                    "item_id": t["item_id"], "gold_span": aid, "answer": t["answer_text"],
                    "n_tokens": t["answer_tokens"],
                })
            else:
                cids = [gs.encode(c) for c in t["candidates"]]
                items.append({
                    "mode": "mc", "key": key, "pid": pid, "id": t["id"], "book": t["book"],
                    "item_id": t["item_id"], "cand_ids": cids, "answer": t["answer_text"],
                    "gold_idx": int(t["answer"]), "n_tokens": t["answer_tokens"],
                })
    cortex, dev, ng_view, ret, ret_src, piece = build_model_ctx(args.device)
    cfg = {"lm_top": LM_TOP, "seed1": SEED1_EVAL, "cont_top": CONT_TOP_EVAL}
    # group items by mode (open first), share prompt cache via prompt_key
    open_items = [it for it in items if it["mode"] == "open"]
    mc_items = [it for it in items if it["mode"] == "mc"]
    open_res, lf = process_items(cortex, ret, ret_src, ng_view, piece, open_items, dev, cfg,
                                 "eval_open", log=print)
    # prompt key -> h_last for retrieval controls
    key_to_h = {}
    for it, idx in zip(open_items, range(len(open_items))):
        key_to_h[it["item_id"]] = lf["h_last"][idx]
    # MC: reuse prompt h_last/logp0 by mapping via prompt key (recompute if needed)
    mc_items2 = []
    for it in mc_items:
        mc_items2.append(it)
    # process MC using same cortex; prompt forwards recomputed (cheap, 144 short prompts)
    mc_res, lf_mc = process_items(cortex, ret, ret_src, ng_view, piece, mc_items2, dev, cfg,
                                  "eval_mc", log=print)
    assert gs.sha256_file(gs.TASKS_PATH) == sha_before, "frozen task file changed!"
    assert gs.sha256_file(gs.CHECKPOINT) == ck_before, "checkpoint changed!"
    payload = {
        "meta": {
            "tasks_sha256": sha_before,
            "cortex_sha256": ck_before,
            "train_store_rows": int(ret.N),
            "constants": {
                "LM_TOP": LM_TOP, "LM_TOP_TRAIN": LM_TOP_TRAIN, "KNN_K": KNN_K,
                "KNN_TEMP": KNN_TEMP, "SEED1_EVAL": SEED1_EVAL, "CONT_TOP_EVAL": CONT_TOP_EVAL,
                "GREEDY3_SEEDS": GREEDY3_SEEDS, "MULTI_CAP": MULTI_CAP,
                "features": FEATURES,
            },
            "seconds": round(time.time() - t0, 1),
            "built_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
        "open": open_res,
        "mc": mc_res,
        "open_h_last": np.stack([key_to_h[t["item_id"]] for t in open_items]).astype(np.float32),
        "open_item_ids": [t["id"] for t in open_items],
        "mc_h_last": lf_mc["h_last"].astype(np.float32),
        "mc_item_ids": [t["id"] for t in mc_items2],
    }
    torch.save(payload, str(EVAL_CACHE_PATH))
    print(f"[ovr] wrote {EVAL_CACHE_PATH} open={len(open_res)} mc={len(mc_res)} "
          f"({time.time()-t0:.1f}s)")


# --------------------------------------------------------------- stage: feat-train
def stage_feat_train(args):
    import torch
    ART_DIR.mkdir(parents=True, exist_ok=True)
    items, meta = load_train_items()
    ci, cn = _parse_chunk(args.chunk)
    n = len(items)
    lo = int(round(ci * n / cn))
    hi = int(round((ci + 1) * n / cn))
    sub = items[lo:hi]
    print(f"[ovr] feat-train chunk {ci+1}/{cn} items [{lo}:{hi}] n={len(sub)}", flush=True)
    t0 = time.time()
    cortex, dev, ng_view, ret, ret_src, piece = build_model_ctx(args.device)
    cfg = {"lm_top": LM_TOP_TRAIN, "seed1": SEED1_TRAIN, "cont_top": CONT_TOP_TRAIN}
    tres, _lf = process_items(cortex, ret, ret_src, ng_view, piece, sub, dev, cfg,
                              "train", log=print)
    out = ART_DIR / f"{TRAIN_CHUNK_PREFIX}{ci}.pt"
    torch.save({"meta": {"chunk": ci, "n_chunks": cn, "lo": lo, "hi": hi, "seconds": round(time.time() - t0, 1)},
                "items": tres}, str(out))
    cov = sum(r["gold_in_cand"] for r in tres) / max(len(tres), 1)
    first_cov = sum(r["gold_first_in_cand"] for r in tres) / max(len(tres), 1)
    print(f"[ovr] wrote {out} n={len(tres)} gold_in_cand={cov:.3f} first_cov={first_cov:.3f} "
          f"({time.time()-t0:.1f}s)")


def _parse_chunk(s):
    a, b = str(s).split("/")
    return int(a), int(b)


# --------------------------------------------------------------- stage: retrieval controls
def stage_retrieval_controls(args):
    """Compute kNN feature blocks under wrong-book / LOBO / in-store retrieval (frozen store)."""
    import torch
    ART_DIR.mkdir(parents=True, exist_ok=True)
    cache = torch.load(str(EVAL_CACHE_PATH), map_location="cpu", weights_only=False)
    tasks = {t["id"]: t for t in load_frozen_tasks()[0]}
    h_last = cache["open_h_last"]
    item_ids = cache["open_item_ids"]
    books = sorted({t["book"] for t in tasks.values() if t["family"] == "cloze_open"})
    # episodic store (frozen unseen books; ceiling/control only, never used for training)
    from live import EpisodicMemory
    dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    ep_path = ROOT / "cortex_v2" / "session" / "episodic_memory_gs_unseen.pt"
    mem = EpisodicMemory.load(str(ep_path), dev)
    smeta = json.loads((ep_path.with_suffix("")).with_suffix(".meta.json").read_text(encoding="utf-8"))
    docs = smeta["docs"]
    V_size = V
    N = mem.keys.shape[0]
    # per-row book doc id + prev/nxt/nxt2/nxt3 arrays from frozen book token ids
    vals = mem.vals.cpu().numpy().astype(np.int64)
    prev = np.zeros(N, dtype=np.int64)
    nxt2 = np.zeros(N, dtype=np.int64)
    nxt3 = np.zeros(N, dtype=np.int64)
    row_ranges = {}
    book_ids_cache = {}
    for d in docs:
        bid = int(d["bid"])
        text, _raw_ids = gs.load_book(bid)
        ids = np.asarray(gs.encode(re.sub(r"\s+", " ", text)), dtype=np.int64)
        book_ids_cache[d["book"]] = ids
        nrow = int(d["rows"]); rs = int(d["row_start"])
        pos = np.arange(nrow)
        prev[rs:rs + nrow] = ids[pos]
        if nrow > 1:
            nxt2[rs:rs + nrow] = ids[np.minimum(pos + 2, len(ids) - 1)]
            nxt3[rs:rs + nrow] = ids[np.minimum(pos + 3, len(ids) - 1)]
        row_ranges[d["book"]] = (rs, rs + nrow, int(d["doc_id"]))
        chk = np.linspace(rs, rs + nrow - 1, 8).astype(int)
        for r in chk:
            if int(vals[r]) != int(ids[r - rs + 1]):
                raise RuntimeError(f"episodic store alignment failed {d['book']} row {r}")
    src = KnnSource(vals, prev, nxt2, nxt3, V_size)
    # query SDR keys
    qh = torch.as_tensor(h_last, dtype=torch.float32, device=dev)
    qp = mem._prep_query(qh).to(dev)
    keys = mem.keys.to(dev)
    item_book = [tasks[i]["book"] for i in item_ids]
    K = 128
    T = KNN_TEMP
    out_blocks = {}
    sdr_k = float(mem.sdr_k)
    for cond in ("wrong_book", "lobo", "in_store"):
        blocks = []
        for idx, (iid, book) in enumerate(zip(item_ids, item_book)):
            qi = qp[idx:idx + 1]
            if cond == "in_store":
                lo, hi = row_ranges[book][0], row_ranges[book][1]
                s = (qi @ keys[lo:hi].T).float() / sdr_k
                s = s.clamp(0.0, 1.0)[0]
                kk = min(K, len(s))
                v, j = torch.topk(s, kk)
                k_idx = (torch.as_tensor(j, dtype=torch.long) + lo).cpu().numpy().astype(np.int64)
                sims = v.cpu().numpy().astype(np.float32)
            elif cond == "wrong_book":
                wrong = books[(books.index(book) + 1) % len(books)]
                lo, hi = row_ranges[wrong][0], row_ranges[wrong][1]
                s = (qi @ keys[lo:hi].T).float() / sdr_k
                s = s.clamp(0.0, 1.0)[0]
                kk = min(K, len(s))
                v, j = torch.topk(s, kk)
                k_idx = (torch.as_tensor(j, dtype=torch.long) + lo).cpu().numpy().astype(np.int64)
                sims = v.cpu().numpy().astype(np.float32)
            else:  # lobo: all books except own
                lo_own, hi_own = row_ranges[book][0], row_ranges[book][1]
                s = (qi @ keys.T).float() / sdr_k
                s = s.clamp(0.0, 1.0)[0]
                s[lo_own:hi_own] = -2.0
                kk = min(K, len(s))
                v, j = torch.topk(s, kk)
                k_idx = j.cpu().numpy().astype(np.int64)
                sims = v.cpu().numpy().astype(np.float32)
            kst = knn_precompute(sims, k_idx, src)
            blocks.append(kst)
        out_blocks[cond] = blocks
        print(f"[ovr] retrieval-controls {cond} done", flush=True)
    torch.save({
        "meta": {"source": "episodic_memory_gs_unseen.pt (frozen eval books; controls only)",
                 "episodic_rows": int(N), "K": K, "T": T, "books": books},
        "conditions": out_blocks,
    }, str(RET_CTRL_PATH))
    print(f"[ovr] wrote {RET_CTRL_PATH}")


# --------------------------------------------------------------- stage: train
def load_train_chunks():
    files = sorted(ART_DIR.glob(f"{TRAIN_CHUNK_PREFIX}*.pt"))
    items = []
    for f in files:
        d = torch_load(f)
        items.extend(d["items"])
    return items


def torch_load(path):
    import torch
    return torch.load(str(path), map_location="cpu", weights_only=False)


def fit_norm(items):
    X = np.concatenate([it["features"].astype(np.float32) for it in items], 0)
    mu = X.mean(0)
    sd = X.std(0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    return mu.astype(np.float32), sd.astype(np.float32)


def standardize(X, mu, sd):
    return np.clip((X.astype(np.float32) - mu) / sd, -8.0, 8.0)


def stage_train(args):
    import torch
    import torch.nn.functional as F
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    t0 = time.time()
    items = load_train_chunks()
    if not items:
        raise SystemExit("no train chunks found")
    # deterministic split by item_id hash -> 88/12 train/val
    def is_val(iid):
        return (hashlib_sha(iid) % 100) < 12
    tr = [it for it in items if not is_val(it["item_id"])]
    va = [it for it in items if is_val(it["item_id"])]
    mu, sd = fit_norm(tr)
    def prep(its):
        out = []
        for it in its:
            X = standardize(it["features"], mu, sd)
            out.append((torch.from_numpy(X), int(it["gold_local"])))
        return out
    tr_p = prep(tr)
    va_p = prep(va)
    print(f"[ovr] train items={len(tr)} val items={len(va)} rows={sum(len(x) for x,_ in tr_p)} "
          f"gold_multi={sum(1 for it in items if it['gold_n_tokens']>1)}", flush=True)

    def run_train(kind, epochs=45, lr=1e-3, wd=1e-4, batch_items=32):
        model = make_model(kind)
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
        g = torch.Generator().manual_seed(SEED)
        best = {"val_nll": float("inf"), "state": None, "epoch": -1, "val_top1": 0.0}
        for ep in range(epochs):
            model.train()
            perm = torch.randperm(len(tr_p), generator=g).tolist()
            for b0 in range(0, len(perm), batch_items):
                opt.zero_grad()
                loss = 0.0
                n = 0
                for j in perm[b0:b0 + batch_items]:
                    X, gi = tr_p[j]
                    s = model(X)
                    loss = loss + (torch.logsumexp(s, dim=0) - s[gi])
                    n += 1
                loss = loss / max(n, 1)
                loss.backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                nll, top1, cnt = 0.0, 0, 0
                for X, gi in va_p:
                    s = model(X)
                    nll += float(torch.logsumexp(s, dim=0) - s[gi])
                    top1 += int(int(torch.argmax(s)) == gi)
                    cnt += 1
            val_nll = nll / max(cnt, 1)
            if val_nll < best["val_nll"] - 1e-5:
                best = {"val_nll": val_nll, "state": {k: v.detach().clone() for k, v in model.state_dict().items()},
                        "epoch": ep, "val_top1": top1 / max(cnt, 1)}
        return best, count_params(model)

    best_mlp, n_mlp = run_train("mlp")
    best_log, n_log = run_train("logistic")
    print(f"[ovr] mlp params={n_mlp} best_ep={best_mlp['epoch']} val_nll={best_mlp['val_nll']:.4f} "
          f"val_top1={best_mlp['val_top1']:.3f}")
    print(f"[ovr] logistic params={n_log} best_ep={best_log['epoch']} val_nll={best_log['val_nll']:.4f} "
          f"val_top1={best_log['val_top1']:.3f}")
    payload = {
        "meta": {
            "features": FEATURES, "nf": NF, "seed": SEED,
            "n_train_items": len(tr), "n_val_items": len(va),
            "n_rows_train": int(sum(len(x) for x, _ in tr_p)),
            "n_rows_val": int(sum(len(x) for x, _ in va_p)),
            "mu": mu.tolist(), "sd": sd.tolist(),
            "mlp": {"hidden": 64, "params": n_mlp, "best_epoch": best_mlp["epoch"],
                    "val_nll": best_mlp["val_nll"], "val_top1": best_mlp["val_top1"],
                    "hidden_size_arch": "mlp64"},
            "logistic": {"params": n_log, "best_epoch": best_log["epoch"],
                         "val_nll": best_log["val_nll"], "val_top1": best_log["val_top1"]},
            "trained_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "seconds": round(time.time() - t0, 1),
        },
        "mlp64": best_mlp["state"],
        "logistic": best_log["state"],
    }
    torch.save(payload, str(RERANKER_PATH))
    print(f"[ovr] wrote {RERANKER_PATH} ({time.time()-t0:.1f}s)")


def hashlib_sha(s: str) -> int:
    import hashlib
    return int(hashlib.sha256(s.encode()).hexdigest()[:8], 16)


# --------------------------------------------------------------- stage: eval
def load_reranker():
    import torch
    p = torch.load(str(RERANKER_PATH), map_location="cpu", weights_only=False)
    meta = p["meta"]
    models = {}
    for kind, key in (("mlp", "mlp64"), ("logistic", "logistic")):
        m = make_model(kind)
        m.load_state_dict(p[key])
        m.eval()
        models[kind] = m
    return p, meta, models


def score_items(items, model, mu, sd, kind="reranker"):
    """Return per-item prediction rows given feature matrices (features already raw)."""
    import torch
    import torch.nn.functional as F
    with torch.no_grad():
        rows = []
        for it in items:
            X = standardize(it["features"], mu, sd)
            s = model(torch.from_numpy(X)).numpy().astype(np.float64)
            sp = softmax1(s)
            gi = int(it["gold_idx"])
            first_gold = int(it["gold_first_idx"]) if "gold_first_idx" in it else -1
            best = int(np.argmax(s))
            pred_span = tuple(it["cand_ids"][best].tolist())
            pred_span = tuple(x for x in pred_span if x >= 0)
            gold_span = tuple(int(x) for x in it["gold_span"])
            pred_first = pred_span[0] if pred_span else -1
            covered = gi >= 0
            n_tok = int(it["gold_n_tokens"])
            nll_cand = float(-math.log(max(sp[gi], 1e-300)) / n_tok) if covered else None
            n_first = int(pred_first == gold_span[0])
            rows.append({
                "id": it["id"], "book": it["book"], "gold_answer": it["gold_answer"],
                "pred_span": list(pred_span), "pred_text": None,
                "span_exact": int(covered and pred_span == gold_span),
                "first_token_top1": n_first,
                "nll_per_token": nll_cand, "covered": int(covered),
                "n_tokens": n_tok, "n_candidates": len(it["cand_ids"]),
                "gold_idx": gi,
            })
        return rows


def softmax1(s):
    s = np.asarray(s, dtype=np.float64)
    z = s - s.max()
    e = np.exp(z)
    return e / max(e.sum(), 1e-300)


def text_of_span(span, piece):
    return piece.span_text(span).strip()


def evaluate_condition(open_items, model, mu, sd, piece, base_rows_by_id):
    rows = score_items(open_items, model, mu, sd)
    for r in rows:
        r["pred_text"] = text_of_span(r["pred_span"], piece)
        br = base_rows_by_id.get(r["id"])
        b_nll = float(br["nll_per_token"]) if br is not None else 6.4178
        r["base_nll_per_token"] = b_nll
        r["nll_token_fallback"] = r["nll_per_token"] if r["nll_per_token"] is not None else b_nll
        if r["nll_per_token"] is not None:
            n_tok = r["n_tokens"]
            nll_mix = -math.log(0.5 * math.exp(-r["nll_per_token"] * n_tok)
                                + 0.5 * math.exp(-b_nll * n_tok)) / n_tok
        else:
            nll_mix = -math.log(0.5 * math.exp(-b_nll * r["n_tokens"])
                                + 0.5 * math.exp(-b_nll * r["n_tokens"])) / r["n_tokens"]
        r["nll_token_mix50"] = nll_mix
    return rows


def summarize_rows(rows, base_rows_by_id, acc_field="span_exact", nll_field="nll_token_fallback"):
    n = len(rows)
    k = sum(int(r[acc_field]) for r in rows)
    kf = sum(int(r["first_token_top1"]) for r in rows)
    nll_vals = [r[nll_field] for r in rows if r.get(nll_field) is not None]
    nll_mean = float(np.mean(nll_vals)) if nll_vals else None
    cov = float(np.mean([r["covered"] for r in rows])) if rows else 0.0
    cov_nll = [r[nll_field] for r in rows if r.get("covered") and r.get(nll_field) is not None]
    mix_nll = [r["nll_token_mix50"] for r in rows if r.get("nll_token_mix50") is not None]
    out = {
        "n": n, "k": k, "acc": round(k / n, 4) if n else 0.0,
        "acc_wilson": gs.wilson(k, n),
        "first_token_k": kf, "first_token_acc": round(kf / n, 4) if n else 0.0,
        "first_token_wilson": gs.wilson(kf, n),
        "coverage_span": round(cov, 4),
        "nll_per_token_mean": round(nll_mean, 4) if nll_mean is not None else None,
        "nll_per_token_covered_mean": round(float(np.mean(cov_nll)), 4) if cov_nll else None,
        "nll_per_token_mix50_mean": round(float(np.mean(mix_nll)), 4) if mix_nll else None,
        "mde_pp_approx": gs.mde_pp(k / n if n else 0.0, n),
    }
    # paired vs base
    b = base_rows_by_id
    up = dn = 0
    paired = []
    nll_d = []
    for r in rows:
        br = b.get(r["id"])
        if br is None:
            continue
        if r[acc_field] > int(br["correct"]):
            up += 1
        elif r[acc_field] < int(br["correct"]):
            dn += 1
        paired.append({"id": r["id"], "book": r["book"], acc_field: r[acc_field],
                       "first_token_top1": r["first_token_top1"],
                       "nll_per_token": r[nll_field]})
        if r.get(nll_field) is not None and br.get("nll_per_token") is not None:
            nll_d.append((r["nll_per_token"] if r[nll_field] is None else r[nll_field]) - float(br["nll_per_token"]))
    out["flips_up"] = up
    out["flips_down"] = dn
    out["mcnemar_p"] = round(gs.mcnemar_exact(up, dn), 4)
    if paired:
        boot = gs.book_bootstrap_paired(paired, b, field=acc_field)
        if boot:
            out["pair_diff_ci"] = boot.get("paired_diff_ci")
            out["macro_ci"] = boot.get("macro_ci")
            # custom nll delta CI (book cluster on paired nll deltas)
            out["nll_delta_vs_base"] = round(float(np.mean(nll_d)), 4) if nll_d else None
            out["nll_delta_ci"] = book_boot_nll(rows, b, nll_field)
    # per book
    by_book = {}
    for r in rows:
        bk = by_book.setdefault(str(r["book"]), {"n": 0, "k": 0, "kf": 0, "nll": [], "base_nll": []})
        bk["n"] += 1
        bk["k"] += int(r[acc_field])
        bk["kf"] += int(r["first_token_top1"])
        if r.get(nll_field) is not None:
            bk["nll"].append(r[nll_field])
        br = b.get(r["id"])
        if br is not None and br.get("nll_per_token") is not None:
            bk["base_nll"].append(float(br["nll_per_token"]))
    for bk, v in by_book.items():
        v["acc"] = round(v["k"] / max(v["n"], 1), 4)
        v["first_token_acc"] = round(v["kf"] / max(v["n"], 1), 4)
        v["nll_per_token"] = round(float(np.mean(v["nll"])), 4) if v["nll"] else None
        v["base_nll_per_token"] = round(float(np.mean(v["base_nll"])), 4) if v["base_nll"] else None
        v.pop("nll", None); v.pop("base_nll", None)
    out["per_book"] = by_book
    return out


def compare_conditions(rows_a, rows_b, acc_field="span_exact", nll_field="nll_token_fallback",
                       n_boot=2000, seed=1234):
    """Paired comparison of condition A (rows_a) vs condition B (rows_b) on same items."""
    bmap = {r["id"]: r for r in rows_b}
    up = dn = 0
    nll_d, pairs = [], {}
    for r in rows_a:
        br = bmap.get(r["id"])
        if br is None:
            continue
        if r[acc_field] > int(br[acc_field]):
            up += 1
        elif r[acc_field] < int(br[acc_field]):
            dn += 1
        if r.get(nll_field) is not None and br.get(nll_field) is not None:
            d = float(r[nll_field]) - float(br[nll_field])
            nll_d.append(d)
            pairs.setdefault(str(r["book"]), []).append(d)
    out = {
        "n": len(bmap), "flips_up": up, "flips_down": dn,
        "acc_diff": round((up - dn) / max(len(bmap), 1), 4),
        "mcnemar_p": round(gs.mcnemar_exact(up, dn), 4),
    }
    if nll_d:
        out["nll_delta"] = round(float(np.mean(nll_d)), 4)
        books = sorted(pairs)
        rng = random.Random(seed)
        boots = []
        for _ in range(n_boot):
            s = [rng.choice(books) for _ in books]
            vals = [x for b in s for x in pairs[b]]
            boots.append(float(np.mean(vals)))
        out["nll_delta_ci"] = [round(float(np.quantile(boots, 0.025)), 4),
                               round(float(np.quantile(boots, 0.975)), 4)]
    return out


def book_boot_nll(rows, base_by_id, field, n_boot=2000, seed=1234):
    books = sorted({str(r["book"]) for r in rows})
    by_book = {b: [r for r in rows if str(r["book"]) == b] for b in books}
    rng = random.Random(seed)
    deltas = []
    for _ in range(n_boot):
        sample = [rng.choice(books) for _ in books]
        d = []
        for b in sample:
            for r in by_book[b]:
                br = base_by_id.get(r["id"])
                if br is not None and r.get(field) is not None and br.get("nll_per_token") is not None:
                    d.append(float(r[field]) - float(br["nll_per_token"]))
        if d:
            deltas.append(float(np.mean(d)))
    if not deltas:
        return None
    return [round(float(np.quantile(deltas, 0.025)), 4), round(float(np.quantile(deltas, 0.975)), 4)]


def stage_eval(args):
    import torch
    t0 = time.time()
    cache = torch_load(EVAL_CACHE_PATH)
    open_items = cache["open"]
    mc_items = cache["mc"]
    p, rmeta, models = load_reranker()
    mu = np.asarray(rmeta["mu"], dtype=np.float32)
    sd = np.asarray(rmeta["sd"], dtype=np.float32)
    piece = PieceInfo()
    tasks, tmeta = load_frozen_tasks()
    sha_after = gs.sha256_file(gs.TASKS_PATH)
    ck_sha = gs.sha256_file(gs.CHECKPOINT)
    frozen = json.loads(gs.RESULTS_PATH.read_text(encoding="utf-8"))
    blo = frozen["baselines"]["cloze_open"]["baselines"]
    bmc = frozen["baselines"]["cloze_mc"]["baselines"]
    base_rows_by_id = {}
    for r in blo["base_lm"]["rows"]:
        rr_ = dict(r)
        rr_["span_exact"] = int(rr_.get("correct") or 0)
        base_rows_by_id[r["id"]] = rr_
    base_mc_rows = {r["id"]: r for r in bmc["base_lm"]["rows"]}
    # ---- base reference rows (from candidate base-LM features: first-token argmax and
    #      gold span NLL from frozen baseline; verify candidate LM top1 == base pred)
    base_ref = {}
    for it in open_items:
        fidx = FIDX["lm_first_logp"]
        fidx_rank = FIDX["lm_first_rank_log1p"]
        X = it["features"].astype(np.float32)
        best = int(np.argmax(X[:, fidx]))
        span = tuple(int(x) for x in it["cand_ids"][best].tolist())
        span = tuple(x for x in span if x >= 0)
        br = base_rows_by_id[it["id"]]
        base_ref[it["id"]] = {
            "pred_first_in_cand_ok": int(span[0] == int(br["pred_id"])) if br.get("pred_id") is not None else 0,
            "base_pred_text": text_of_span(span, piece),
        }
    # reranker / logistic / controls on open
    conds = {}
    all_rows = {}
    rows_rer = evaluate_condition(open_items, models["mlp"], mu, sd, piece, base_rows_by_id)
    rows_log = evaluate_condition(open_items, models["logistic"], mu, sd, piece, base_rows_by_id)
    all_rows["reranker_mlp64"] = rows_rer
    all_rows["logistic"] = rows_log
    conds["reranker_mlp64"] = summarize_rows(rows_rer, base_rows_by_id)
    conds["logistic"] = summarize_rows(rows_log, base_rows_by_id)
    # base-lm candidate control: score = lm_total_logp (softmax over candidate set)
    def base_cand_rows(open_items, field="lm_total_logp"):
        out = []
        fidx = FIDX[field]
        for it in open_items:
            X = it["features"].astype(np.float32)
            s = X[:, fidx].astype(np.float64)
            sp = softmax1(s)
            best = int(np.argmax(s))
            pred_span = tuple(int(x) for x in it["cand_ids"][best].tolist())
            pred_span = tuple(x for x in pred_span if x >= 0)
            gold_span = tuple(int(x) for x in it["gold_span"])
            gi = int(it["gold_idx"])
            br = base_rows_by_id[it["id"]]
            n_tok = int(it["gold_n_tokens"])
            nll = float(-math.log(max(sp[gi], 1e-300)) / n_tok) if gi >= 0 else float(br["nll_per_token"])
            out.append({
                "id": it["id"], "book": it["book"], "gold_answer": it["gold_answer"],
                "pred_span": list(pred_span),
                "span_exact": int(pred_span == gold_span),
                "first_token_top1": int(pred_span[0] == gold_span[0]),
                "nll_per_token": nll, "covered": int(gi >= 0), "n_tokens": n_tok,
                "n_candidates": len(it["cand_ids"]), "gold_idx": gi,
                "pred_text": text_of_span(pred_span, piece),
                "base_nll_per_token": float(br["nll_per_token"]),
            })
            out[-1]["nll_token_fallback"] = nll
            nll_mix = -math.log(0.5 * math.exp(-nll * n_tok)
                                + 0.5 * math.exp(-float(br["nll_per_token"]) * n_tok)) / n_tok
            out[-1]["nll_token_mix50"] = nll_mix
        return out
    rows_base_cand = base_cand_rows(open_items)
    all_rows["base_lm_within_cands"] = rows_base_cand
    conds["base_lm_within_cands"] = summarize_rows(rows_base_cand, base_rows_by_id)
    # shuffled features control
    def shuffled_rows(model):
        rng = random.Random(SEED + 101)
        sh_items = []
        for it in open_items:
            X = it["features"].astype(np.float32)
            # permute feature rows among candidates while keeping candidate identities/labels
            perm = np.asarray(rng.sample(range(len(X)), len(X)), dtype=np.int64)
            Xs = X[perm]
            sh_items.append({
                "id": it["id"], "book": it["book"], "features": Xs,
                "cand_ids": it["cand_ids"], "gold_idx": it["gold_idx"],
                "gold_first_idx": it["gold_first_idx"], "gold_span": it["gold_span"],
                "gold_n_tokens": it["gold_n_tokens"], "gold_answer": it["gold_answer"],
            })
        return evaluate_condition(sh_items, model, mu, sd, piece, base_rows_by_id)
    rows_shuf = shuffled_rows(models["mlp"])
    all_rows["shuffled_features_mlp"] = rows_shuf
    conds["shuffled_features_mlp"] = summarize_rows(rows_shuf, base_rows_by_id)
    rows_shuf_log = shuffled_rows(models["logistic"])
    all_rows["shuffled_features_logistic"] = rows_shuf_log
    conds["shuffled_features_logistic"] = summarize_rows(rows_shuf_log, base_rows_by_id)
    # untrained null MLP
    torch.manual_seed(SEED + 202)
    null_model = make_model("mlp")
    null_model.eval()
    rows_null = evaluate_condition(open_items, null_model, mu, sd, piece, base_rows_by_id)
    all_rows["null_untrained_mlp"] = rows_null
    conds["null_untrained_mlp"] = summarize_rows(rows_null, base_rows_by_id)
    # ---- retrieval controls (feature swap of kNN block)
    if RET_CTRL_PATH.exists():
        rc = torch_load(RET_CTRL_PATH)
        for cond_name in ("wrong_book", "lobo", "in_store"):
            blocks = rc["conditions"][cond_name]
            swap_items = []
            for it, kst in zip(open_items, blocks):
                X = it["features"].astype(np.float32).copy()
                # need frame stats + span features per candidate: recompute via knn_features_for_span
                ctx_pid = None
                cand_arr = it["cand_ids"]
                lens = it["lens"]
                # last prompt token for frame mass: not stored in cache; approximate frame mass from feature?
                # recompute frame mass needs ctx[-1]: look up from task prompt
                t = next(tt for tt in tasks if tt["id"] == it["id"])
                pid = gs.encode(t["prompt"])
                kst = dict(kst)
                make_knn_stats_with_frame(kst, pid)
                for ci in range(len(cand_arr)):
                    sp = tuple(int(x) for x in cand_arr[ci].tolist() if x >= 0)
                    vals = knn_features_for_span(kst, sp)
                    for j, nm in enumerate(KNN_FEATURE_NAMES):
                        X[ci, FIDX[nm]] = vals[j]
                swap_items.append({
                    "id": it["id"], "book": it["book"], "features": X,
                    "cand_ids": it["cand_ids"], "gold_idx": it["gold_idx"],
                    "gold_first_idx": it["gold_first_idx"], "gold_span": it["gold_span"],
                    "gold_n_tokens": it["gold_n_tokens"], "gold_answer": it["gold_answer"],
                })
            rows_swap = evaluate_condition(swap_items, models["mlp"], mu, sd, piece, base_rows_by_id)
            all_rows[f"knn_swap_{cond_name}"] = rows_swap
            conds[f"knn_swap_{cond_name}"] = summarize_rows(rows_swap, base_rows_by_id)
    # ---- oracle ceiling + source coverage
    n_open = len(open_items)
    cov_span = sum(int(it["gold_covered"]) for it in open_items)
    cov_first = sum(int(it["gold_first_covered"]) for it in open_items)
    multi_items = [it for it in open_items if int(it["gold_n_tokens"]) > 1]
    one_items = [it for it in open_items if int(it["gold_n_tokens"]) == 1]
    src_cov_counts = {}
    for tag in SOURCE_TAGS:
        src_cov_counts[tag] = sum(int(it["source_cov"].get(tag, 0)) for it in open_items)
    oracle = {
        "candidate_set_ceiling": {
            "n": n_open,
            "span_exact_covered": cov_span, "span_exact_ceiling_acc": round(cov_span / n_open, 4),
            "span_exact_ceiling_wilson": gs.wilson(cov_span, n_open),
            "first_token_covered": cov_first, "first_token_ceiling_acc": round(cov_first / n_open, 4),
            "first_token_ceiling_wilson": gs.wilson(cov_first, n_open),
            "mean_candidates": round(float(np.mean([it["n_candidates"] for it in open_items])), 1),
            "uniform_nll_per_token_ceiling": round(float(np.mean(
                [math.log(max(int(it["n_candidates"]), 2)) / int(it["gold_n_tokens"]) for it in open_items])), 4),
            "one_token": {
                "n": len(one_items),
                "span_covered": sum(int(it["gold_covered"]) for it in one_items),
                "first_covered": sum(int(it["gold_first_covered"]) for it in one_items),
            },
            "multi_token": {
                "n": len(multi_items),
                "span_covered": sum(int(it["gold_covered"]) for it in multi_items),
                "first_covered": sum(int(it["gold_first_covered"]) for it in multi_items),
            },
            "source_span_coverage": src_cov_counts,
        },
        "note": "ceiling = best achievable top-1 if an oracle picks the gold span from the same candidate set; "
                "uniform_nll = -log(1/|C|)/n_tokens chance-level NLL over the candidate set",
    }
    # ---- splits by train-frequency quartile (gold first-token train unigram count)
    train = np.memmap(gs.TRAIN_BIN, dtype=np.uint16, mode="r")
    counts = np.zeros(V, dtype=np.int64)
    for st in range(0, len(train), 5_000_000):
        seg = np.asarray(train[st:st + 5_000_000])
        counts += np.bincount(seg.astype(np.int64), minlength=V)
    freqs = sorted(int(it["freq_first_tok"]) for it in open_items)
    qs = [freqs[int(len(freqs) * q)] for q in (0.25, 0.5, 0.75)]
    def qidx(f):
        return 0 if f <= qs[0] else 1 if f <= qs[1] else 2 if f <= qs[2] else 3
    splits = {"one_token": [], "multi_token": [], "freq_quartile": {"1": [], "2": [], "3": [], "4": []}}
    rows_by_id = {r["id"]: r for r in rows_rer}
    for it in open_items:
        r = rows_by_id[it["id"]]
        br = base_rows_by_id[it["id"]]
        row = {"id": it["id"], "book": it["book"], "n_tokens": int(it["gold_n_tokens"]),
               "rerank_span": r["span_exact"], "rerank_first": r["first_token_top1"],
               "base_span": int(br["correct"]), "base_first": int(br["first_token_top1"]),
               "gold_covered": int(it["gold_covered"]), "first_covered": int(it["gold_first_covered"]),
               "rerank_nll": r["nll_token_fallback"], "base_nll": float(br["nll_per_token"]),
               "freq": int(it["freq_first_tok"])}
        (splits["multi_token"] if int(it["gold_n_tokens"]) > 1 else splits["one_token"]).append(row)
        splits["freq_quartile"][str(qidx(int(it["freq_first_tok"])) + 1)].append(row)
    def summ_slice(rs):
        if not rs:
            return {"n": 0}
        k = sum(x["rerank_span"] for x in rs)
        kf = sum(x["rerank_first"] for x in rs)
        bk = sum(x["base_span"] for x in rs)
        return {
            "n": len(rs), "rerank_span_k": k, "rerank_span_acc": round(k / len(rs), 4),
            "rerank_first_k": kf, "rerank_first_acc": round(kf / len(rs), 4),
            "base_span_k": bk, "base_span_acc": round(bk / len(rs), 4),
            "candidate_ceiling_k": sum(x["gold_covered"] for x in rs),
            "mean_rerank_nll": round(float(np.mean([x["rerank_nll"] for x in rs])), 4),
            "mean_base_nll": round(float(np.mean([x["base_nll"] for x in rs])), 4),
            "mcnemar_p": round(gs.mcnemar_exact(
                sum(1 for x in rs if x["rerank_span"] > x["base_span"]),
                sum(1 for x in rs if x["rerank_span"] < x["base_span"])), 4),
        }
    splits_out = {
        "one_token": summ_slice(splits["one_token"]),
        "multi_token": summ_slice(splits["multi_token"]),
        "freq_quartile_thresholds": qs,
        "freq_quartile": {k: summ_slice(v) for k, v in splits["freq_quartile"].items()},
    }
    # ---- secondary: cloze_mc reranking
    mc_scored = []
    def score_mc(model_or_rows):
        out = []
        for it in mc_items:
            if model_or_rows == "base":
                # use candidate base LM logprob (feature) pick
                X = it["features"].astype(np.float32)
                s = X[:, FIDX["lm_total_logp"]].astype(np.float64)
                pred = int(np.argmax(s))
            else:
                X = standardize(it["features"], mu, sd)
                with torch.no_grad():
                    s = model_or_rows(torch.from_numpy(X)).numpy()
                pred = int(np.argmax(s))
            br = base_mc_rows[it["id"]]
            out.append({"id": it["id"], "book": it["book"],
                        "pred": pred, "gold": int(it["gold_idx"]),
                        "correct": int(pred == int(it["gold_idx"])),
                        "base_correct": int(br["correct"])})
        return out
    mc_res = {
        "base_lm_frozen": {k: v for k, v in bmc["base_lm"].items() if k != "rows"},
        "reranker_mlp64": {},
        "logistic": {},
        "base_lm_within_cands": {},
        "shuffled_features_mlp": {},
    }
    for name, mdl in (("reranker_mlp64", models["mlp"]), ("logistic", models["logistic"])):
        rows = score_mc(mdl)
        k = sum(r["correct"] for r in rows)
        up = sum(1 for r in rows if r["correct"] > r["base_correct"])
        dn = sum(1 for r in rows if r["correct"] < r["base_correct"])
        mc_res[name] = {"n": len(rows), "k": k, "acc": round(k / len(rows), 4),
                        "acc_wilson": gs.wilson(k, len(rows)),
                        "flips_up": up, "flips_down": dn,
                        "mcnemar_p": round(gs.mcnemar_exact(up, dn), 4),
                        "mde_pp_approx": gs.mde_pp(k / len(rows), len(rows))}
    rows = score_mc("base")
    k = sum(r["correct"] for r in rows)
    mc_res["base_lm_within_cands"] = {"n": len(rows), "k": k, "acc": round(k / len(rows), 4),
                                      "note": "argmax lm_total_logp over the 4 given options (reproduces base_lm)"}
    # shuffled features MC control
    rng = random.Random(SEED + 303)
    mc_sh = []
    for it in mc_items:
        X = it["features"].astype(np.float32)
        perm = np.asarray(rng.sample(range(len(X)), len(X)), dtype=np.int64)
        mc_sh.append({**it, "features": X[perm]})
    old_mc = mc_items
    mc_items = mc_sh
    rows_sh = score_mc(models["mlp"])
    mc_items = old_mc
    k = sum(r["correct"] for r in rows_sh)
    mc_res["shuffled_features_mlp"] = {"n": len(rows_sh), "k": k, "acc": round(k / len(rows_sh), 4),
                                       "acc_wilson": gs.wilson(k, len(rows_sh))}
    # ---- success criterion / verdict
    s_rer = conds["reranker_mlp64"]
    s_base = {"acc": blo["base_lm"]["acc"], "k": blo["base_lm"]["k"],
              "nll_per_token_mean": blo["base_lm"]["nll_per_token_mean"]}
    top1_gain = s_rer["acc"] - float(blo["base_lm"]["acc"])
    nll_gain = (float(blo["base_lm"]["nll_per_token_mean"]) - float(s_rer["nll_per_token_mean"])) if s_rer["nll_per_token_mean"] is not None else None
    ci_top1 = s_rer.get("pair_diff_ci")
    ci_nll = s_rer.get("nll_delta_ci")
    top1_sig = bool(ci_top1 and ci_top1[0] > 0)
    nll_sig = bool(ci_nll and ci_nll[1] < 0)
    vs_controls = {}
    for cname in ("shuffled_features_mlp", "null_untrained_mlp", "knn_swap_wrong_book", "knn_swap_lobo", "knn_swap_in_store"):
        if cname in all_rows:
            vs_controls[cname] = compare_conditions(rows_rer, all_rows[cname])
    content_specific = bool(
        s_rer["acc"] > conds["shuffled_features_mlp"]["acc"]
        and s_rer["acc"] > conds["null_untrained_mlp"]["acc"]
        and s_rer["acc"] > conds.get("knn_swap_wrong_book", {}).get("acc", 0.0)
    )
    wb = vs_controls.get("knn_swap_wrong_book", {})
    success = bool(top1_sig and nll_sig and content_specific)
    verdict = {
        "success": success,
        "top1_gain_pp": round(100 * top1_gain, 2),
        "top1_gain_ci_pp": [round(100 * x, 2) for x in ci_top1] if ci_top1 else None,
        "top1_mcnemar_vs_base_p": s_rer.get("mcnemar_p"),
        "nll_gain_nats": round(nll_gain, 4) if nll_gain is not None else None,
        "nll_delta_vs_base": s_rer.get("nll_delta_vs_base"),
        "nll_delta_ci": ci_nll,
        "top1_ci_excludes_0": top1_sig,
        "nll_ci_excludes_0_improvement": nll_sig,
        "content_specific_vs_controls": content_specific,
        "vs_controls_pairwise": vs_controls,
        "separation_from_wrong_book_top1_sig": bool(wb.get("mcnemar_p", 1.0) < 0.05),
        "separation_from_wrong_book_nll_sig": bool(wb.get("nll_delta_ci") and wb["nll_delta_ci"][1] < 0),
        "base_reference_candidate_lm_top1_matches": int(sum(v["pred_first_in_cand_ok"] for v in base_ref.values())),
        "base_reference_n": len(base_ref),
        "caveats": [
            "open-vocab gain is 1-token only (11/114 vs base 4/114); candidate-set span coverage for 2-3 token words is 0/30 (first-token ceiling 28/30)",
            "top-1 exact McNemar vs base p=0.0923 (10 up / 3 down); book-cluster bootstrap CI excludes 0",
            "secondary cloze_mc reranking drops (92/144 vs base 104/144): reranker is tuned for open candidate pools with many invalid-type negatives",
            "in-store/wrong-book/LOBO kNN swaps are ceiling/control checks using the frozen eval-book episodic store; only the train-only store is used by the primary reranker",
        ],
        "note": "honest negative acceptable; in-store/wrong-book retrieval controls are ceiling checks only",
    }
    # sanity: candidate base LM argmax reproduces base_lm predictions
    payload = {
        "meta": {
            "suite": "general_semantics_v1",
            "tasks_sha256": sha_after,
            "tasks_unchanged": sha_after == tmeta.get("tasks_sha256"),
            "cortex_sha256": ck_sha,
            "features": FEATURES,
            "reranker": {
                "mlp64_params": rmeta["mlp"]["params"], "logistic_params": rmeta["logistic"]["params"],
                "n_train_items": rmeta["n_train_items"], "n_val_items": rmeta["n_val_items"],
                "cortex_frozen": True, "deterministic": True,
            },
            "candidate_constants": cache["meta"].get("constants", {}),
            "eval_seconds": round(time.time() - t0, 1),
            "built_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
        "frozen_baseline_reference": {
            "cloze_open": {k: {kk: vv for kk, vv in v.items() if kk != "rows"} for k, v in blo.items()},
            "cloze_mc": {k: {kk: vv for kk, vv in v.items() if kk != "rows"} for k, v in bmc.items()},
        },
        "open_conditions": conds,
        "open_oracle_ceiling": oracle,
        "open_splits": splits_out,
        "mc_conditions": mc_res,
        "verdict": verdict,
        "rows": all_rows,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"[ovr] wrote {OUT_PATH} ({time.time()-t0:.1f}s)")
    print(f"[ovr] verdict: {json.dumps({k: v for k, v in verdict.items() if k != 'note'})}")
    for k in ("reranker_mlp64", "logistic", "base_lm_within_cands", "shuffled_features_mlp", "null_untrained_mlp"):
        s = conds[k]
        print(f"[ovr] {k}: span {s['k']}/{s['n']} ({s['acc']}) first {s['first_token_k']} nll {s['nll_per_token_mean']} cov {s['coverage_span']}")
    for k in ("knn_swap_wrong_book", "knn_swap_lobo", "knn_swap_in_store"):
        if k in conds:
            s = conds[k]
            print(f"[ovr] {k}: span {s['k']}/{s['n']} ({s['acc']}) first {s['first_token_k']} nll {s['nll_per_token_mean']}")


# --------------------------------------------------------------- suite v2 (untuned replication)
V2_TASKS_PATH = ROOT / "general_semantics_v2_tasks.jsonl"
V2_META_PATH = ROOT / "general_semantics_v2_tasks.meta.json"
V2_RESULTS_PATH = ROOT / "general_semantics_v2_baseline_results.json"
V2_OUT_PATH = ROOT / "open_vocab_reranker_v2_results.json"
V2_SHARD_PREFIX = "v2_shard_"


def load_frozen_tasks_v2():
    meta = json.loads(V2_META_PATH.read_text(encoding="utf-8"))
    sha = gs.sha256_file(V2_TASKS_PATH)
    if sha != meta.get("tasks_sha256"):
        raise RuntimeError(f"frozen v2 tasks sha mismatch {sha[:12]}")
    tasks = [json.loads(l) for l in V2_TASKS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    return tasks, meta


def stage_feat_eval_v2(args):
    """Untuned replication feature pass on frozen suite v2 (sharded, same constants/reranker)."""
    import torch
    ART_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tasks, meta = load_frozen_tasks_v2()
    sha_before = gs.sha256_file(V2_TASKS_PATH)
    ck_before = gs.sha256_file(gs.CHECKPOINT)
    open_tasks = [t for t in tasks if t["family"] == "cloze_open"]
    mc_tasks = [t for t in tasks if t["family"] == "cloze_mc"]
    ci, cn = _parse_chunk(args.chunk)
    def shard(ts):
        a = int(round(ci * len(ts) / cn)); b = int(round((ci + 1) * len(ts) / cn))
        return ts[a:b]
    open_ts = shard(open_tasks)
    mc_ts = shard(mc_tasks)
    open_items = [{
        "mode": "open", "pid": gs.encode(t["prompt"]), "id": t["id"], "book": t["book"],
        "item_id": t["item_id"], "gold_span": gs.encode(t["answer"]),
        "answer": t["answer_text"], "n_tokens": t["answer_tokens"],
    } for t in open_ts]
    mc_items = [{
        "mode": "mc", "pid": gs.encode(t["prompt"]), "id": t["id"], "book": t["book"],
        "item_id": t["item_id"], "cand_ids": [gs.encode(c) for c in t["candidates"]],
        "answer": t["answer_text"], "gold_idx": int(t["answer"]), "n_tokens": t["answer_tokens"],
    } for t in mc_ts]
    cortex, dev, ng_view, ret, ret_src, piece = build_model_ctx(args.device)
    cfg = {"lm_top": LM_TOP, "seed1": SEED1_EVAL, "cont_top": CONT_TOP_EVAL}
    open_res, lf = process_items(cortex, ret, ret_src, ng_view, piece, open_items, dev, cfg,
                                 "eval_open", log=print)
    mc_res, lf_mc = process_items(cortex, ret, ret_src, ng_view, piece, mc_items, dev, cfg,
                                  "eval_mc", log=print)
    assert gs.sha256_file(V2_TASKS_PATH) == sha_before, "frozen v2 task file changed!"
    assert gs.sha256_file(gs.CHECKPOINT) == ck_before, "checkpoint changed!"
    payload = {
        "meta": {"suite": "general_semantics_v2", "tasks_sha256": sha_before,
                 "cortex_sha256": ck_before, "shard": ci, "n_chunks": cn,
                 "n_open": len(open_res), "n_mc": len(mc_res),
                 "seconds": round(time.time() - t0, 1)},
        "open": open_res, "mc": mc_res,
    }
    out = ART_DIR / f"{V2_SHARD_PREFIX}{ci}.pt"
    torch.save(payload, str(out))
    print(f"[ovr] v2 shard {ci+1}/{cn}: open={len(open_res)} mc={len(mc_res)} "
          f"open_cov={sum(it['gold_covered'] for it in open_res)}/{len(open_res)} "
          f"first_cov={sum(it['gold_first_covered'] for it in open_res)} ({time.time()-t0:.1f}s)")


def stage_eval_v2(args):
    import torch
    t0 = time.time()
    tasks, tmeta = load_frozen_tasks_v2()
    sha_after = gs.sha256_file(V2_TASKS_PATH)
    ck_sha = gs.sha256_file(gs.CHECKPOINT)
    files = sorted(ART_DIR.glob(f"{V2_SHARD_PREFIX}*.pt"))
    if not files:
        raise SystemExit("no v2 shard caches found")
    open_items, mc_items = [], []
    for f in files:
        d = torch_load(f)
        open_items.extend(d["open"]); mc_items.extend(d["mc"])
    print(f"[ovr] v2 merged shards={len(files)} open={len(open_items)} mc={len(mc_items)}", flush=True)
    p, rmeta, models = load_reranker()
    mu = np.asarray(rmeta["mu"], dtype=np.float32)
    sd = np.asarray(rmeta["sd"], dtype=np.float32)
    piece = PieceInfo()
    frozen = json.loads(V2_RESULTS_PATH.read_text(encoding="utf-8"))
    blo = frozen["baselines"]["cloze_open"]["baselines"]
    bmc = frozen["baselines"]["cloze_mc"]["baselines"]
    base_rows_by_id = {}
    for r in blo["base_lm"]["rows"]:
        rr_ = dict(r); rr_["span_exact"] = int(rr_.get("correct") or 0)
        base_rows_by_id[r["id"]] = rr_
    base_mc_rows = {r["id"]: r for r in bmc["base_lm"]["rows"]}
    # sanity: candidate LM top1 reproduces v2 base predictions
    fidx = FIDX["lm_first_logp"]
    match = 0
    for it in open_items:
        X = it["features"].astype(np.float32)
        best = int(np.argmax(X[:, fidx]))
        sp = tuple(int(x) for x in it["cand_ids"][best].tolist() if x >= 0)
        br = base_rows_by_id[it["id"]]
        match += int(br.get("pred_id") is not None and sp[0] == int(br["pred_id"]))
    conds = {}
    all_rows = {}
    rows_rer = evaluate_condition(open_items, models["mlp"], mu, sd, piece, base_rows_by_id)
    rows_log = evaluate_condition(open_items, models["logistic"], mu, sd, piece, base_rows_by_id)
    all_rows["reranker_mlp64"] = rows_rer; all_rows["logistic"] = rows_log
    conds["reranker_mlp64"] = summarize_rows(rows_rer, base_rows_by_id)
    conds["logistic"] = summarize_rows(rows_log, base_rows_by_id)
    # base lm within candidates
    rows_base = []
    for it in open_items:
        X = it["features"].astype(np.float32)
        s = X[:, FIDX["lm_total_logp"]].astype(np.float64)
        sp = softmax1(s)
        best = int(np.argmax(s))
        pred = tuple(int(x) for x in it["cand_ids"][best].tolist() if x >= 0)
        gold = tuple(int(x) for x in it["gold_span"])
        gi = int(it["gold_idx"]); n_tok = int(it["gold_n_tokens"])
        br = base_rows_by_id[it["id"]]
        nll = float(-math.log(max(sp[gi], 1e-300)) / n_tok) if gi >= 0 else float(br["nll_per_token"])
        row = {"id": it["id"], "book": it["book"], "gold_answer": it["gold_answer"],
               "pred_span": list(pred), "span_exact": int(pred == gold),
               "first_token_top1": int(pred[0] == gold[0]), "nll_per_token": nll,
               "nll_token_fallback": nll, "covered": int(gi >= 0), "n_tokens": n_tok,
               "n_candidates": len(it["cand_ids"]), "gold_idx": gi,
               "base_nll_per_token": float(br["nll_per_token"])}
        row["nll_token_mix50"] = -math.log(0.5 * math.exp(-nll * n_tok)
                                           + 0.5 * math.exp(-float(br["nll_per_token"]) * n_tok)) / n_tok
        rows_base.append(row)
    all_rows["base_lm_within_cands"] = rows_base
    conds["base_lm_within_cands"] = summarize_rows(rows_base, base_rows_by_id)
    # shuffled features control
    rng = random.Random(SEED + 101)
    sh_items = []
    for it in open_items:
        X = it["features"].astype(np.float32)
        perm = np.asarray(rng.sample(range(len(X)), len(X)), dtype=np.int64)
        sh_items.append({**it, "features": X[perm]})
    rows_sh = evaluate_condition(sh_items, models["mlp"], mu, sd, piece, base_rows_by_id)
    all_rows["shuffled_features_mlp"] = rows_sh
    conds["shuffled_features_mlp"] = summarize_rows(rows_sh, base_rows_by_id)
    torch.manual_seed(SEED + 202)
    null_model = make_model("mlp"); null_model.eval()
    rows_null = evaluate_condition(open_items, null_model, mu, sd, piece, base_rows_by_id)
    all_rows["null_untrained_mlp"] = rows_null
    conds["null_untrained_mlp"] = summarize_rows(rows_null, base_rows_by_id)
    # oracle / splits
    n = len(open_items)
    one = [it for it in open_items if int(it["gold_n_tokens"]) == 1]
    multi = [it for it in open_items if int(it["gold_n_tokens"]) > 1]
    oracle = {
        "n": n, "span_exact_covered": sum(int(it["gold_covered"]) for it in open_items),
        "first_token_covered": sum(int(it["gold_first_covered"]) for it in open_items),
        "mean_candidates": round(float(np.mean([it["n_candidates"] for it in open_items])), 1),
        "one_token": {"n": len(one), "span_covered": sum(int(it["gold_covered"]) for it in one),
                      "first_covered": sum(int(it["gold_first_covered"]) for it in one)},
        "multi_token": {"n": len(multi), "span_covered": sum(int(it["gold_covered"]) for it in multi),
                        "first_covered": sum(int(it["gold_first_covered"]) for it in multi)},
        "source_span_coverage": {tag: sum(int(it["source_cov"].get(tag, 0)) for it in open_items)
                                 for tag in SOURCE_TAGS},
    }
    def slice_summary(items_sub):
        if not items_sub:
            return {"n": 0}
        rmap = {r["id"]: r for r in rows_rer}
        rs = [rmap[it["id"]] for it in items_sub]
        k = sum(r["span_exact"] for r in rs)
        kf = sum(r["first_token_top1"] for r in rs)
        bk = sum(int(base_rows_by_id[it["id"]]["correct"]) for it in items_sub)
        return {"n": len(rs), "rerank_span_k": k, "rerank_span_acc": round(k / len(rs), 4),
                "rerank_first_k": kf, "rerank_first_acc": round(kf / len(rs), 4),
                "base_span_k": bk, "base_span_acc": round(bk / len(rs), 4),
                "ceiling_k": sum(int(it["gold_covered"]) for it in items_sub),
                "mean_rerank_nll": round(float(np.mean([r["nll_token_fallback"] for r in rs])), 4),
                "mean_base_nll": round(float(np.mean([base_rows_by_id[it["id"]]["nll_per_token"] for it in items_sub])), 4)}
    splits = {"one_token": slice_summary(one), "multi_token": slice_summary(multi)}
    # MC
    mc_res = {"base_lm_frozen": {k: v for k, v in bmc["base_lm"].items() if k != "rows"}}
    def score_mc(model):
        out = []
        for it in mc_items:
            X = standardize(it["features"], mu, sd)
            with torch.no_grad():
                s = model(torch.from_numpy(X)).numpy()
            pred = int(np.argmax(s))
            br = base_mc_rows[it["id"]]
            out.append({"correct": int(pred == int(it["gold_idx"])), "base_correct": int(br["correct"])})
        return out
    for name, mdl in (("reranker_mlp64", models["mlp"]), ("logistic", models["logistic"])):
        rs = score_mc(mdl)
        k = sum(r["correct"] for r in rs)
        up = sum(1 for r in rs if r["correct"] > r["base_correct"])
        dn = sum(1 for r in rs if r["correct"] < r["base_correct"])
        mc_res[name] = {"n": len(rs), "k": k, "acc": round(k / len(rs), 4),
                        "acc_wilson": gs.wilson(k, len(rs)), "flips_up": up, "flips_down": dn,
                        "mcnemar_p": round(gs.mcnemar_exact(up, dn), 4)}
    s_rer = conds["reranker_mlp64"]
    top1_ci = s_rer.get("pair_diff_ci")
    nll_ci = s_rer.get("nll_delta_ci")
    verdict = {
        "untuned_replication": True,
        "suite_v2_tasks_sha256": sha_after,
        "base_reference_lm_top1_matches": f"{match}/{len(open_items)}",
        "top1_gain_pp": round(100 * (s_rer["acc"] - float(blo["base_lm"]["acc"])), 2),
        "top1_gain_ci_pp": [round(100 * x, 2) for x in top1_ci] if top1_ci else None,
        "top1_mcnemar_vs_base_p": s_rer.get("mcnemar_p"),
        "nll_gain_nats": round(float(blo["base_lm"]["nll_per_token_mean"]) - float(s_rer["nll_per_token_mean"]), 4),
        "nll_delta_ci": nll_ci,
        "top1_ci_excludes_0": bool(top1_ci and top1_ci[0] > 0),
        "nll_ci_excludes_0_improvement": bool(nll_ci and nll_ci[1] < 0),
        "one_token_gain_pp": round(100 * (splits["one_token"]["rerank_span_acc"] - splits["one_token"]["base_span_acc"]), 2),
        "multi_token_span_ceiling": f"{splits['multi_token']['ceiling_k']}/{splits['multi_token']['n']}",
        "mc_base_k": bmc["base_lm"]["k"], "mc_reranker_k": mc_res["reranker_mlp64"]["k"],
        "mc_mcnemar_p": mc_res["reranker_mlp64"]["mcnemar_p"],
        "note": "untuned replication: reranker trained on suite-v1-time train items only; v2 never used for training or model selection",
    }
    payload = {
        "meta": {"suite": "general_semantics_v2", "tasks_sha256": sha_after,
                 "tasks_unchanged": sha_after == tmeta.get("tasks_sha256"), "cortex_sha256": ck_sha,
                 "features": FEATURES, "shards": len(files),
                 "eval_seconds": round(time.time() - t0, 1),
                 "built_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")},
        "frozen_baseline_reference": {
            "cloze_open": {k: {kk: vv for kk, vv in v.items() if kk != "rows"} for k, v in blo.items()},
            "cloze_mc": {k: {kk: vv for kk, vv in v.items() if kk != "rows"} for k, v in bmc.items()},
        },
        "open_conditions": conds, "open_oracle_ceiling": oracle, "open_splits": splits,
        "mc_conditions": mc_res, "verdict": verdict,
        "rows": all_rows,
    }
    V2_OUT_PATH.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"[ovr] wrote {V2_OUT_PATH} ({time.time()-t0:.1f}s)")
    print(f"[ovr] v2 verdict: {json.dumps(verdict)}")
    for k in ("reranker_mlp64", "logistic", "base_lm_within_cands", "shuffled_features_mlp", "null_untrained_mlp"):
        s = conds[k]
        print(f"[ovr] v2 {k}: span {s['k']}/{s['n']} ({s['acc']}) first {s['first_token_k']} "
              f"nll {s['nll_per_token_mean']} cov {s['coverage_span']}")


# --------------------------------------------------------------- stage: ablations
def stage_ablations(args):
    """Feature-group ablation rerankers (CPU): diagnose which feature families drive the result."""
    import torch
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    t0 = time.time()
    cache = torch_load(EVAL_CACHE_PATH)
    open_items = cache["open"]
    piece = PieceInfo()
    tasks, _ = load_frozen_tasks()
    frozen = json.loads(gs.RESULTS_PATH.read_text(encoding="utf-8"))
    blo = frozen["baselines"]["cloze_open"]["baselines"]
    base_rows_by_id = {}
    for r in blo["base_lm"]["rows"]:
        rr_ = dict(r); rr_["span_exact"] = int(rr_.get("correct") or 0)
        base_rows_by_id[r["id"]] = rr_
    items = load_train_chunks()
    tr = [it for it in items if (hashlib_sha(it["item_id"]) % 100) >= 12]
    va = [it for it in items if (hashlib_sha(it["item_id"]) % 100) < 12]
    lm_idx = [i for i, n in enumerate(FEATURES)
              if n.startswith("lm_") or n in ("log_prompt_tokens", "last_tok_log_uni", "last_tok_log_bi_deg")]
    ng_idx = [i for i, n in enumerate(FEATURES)
              if n.startswith("uni_") or n.startswith("bi_") or n.startswith("tri_") or n.startswith("ngram_")]
    type_names = {"n_tokens"} | set(piece.type_names)
    type_idx = [i for i, n in enumerate(FEATURES) if n in type_names]
    knn_idx = [FIDX[n] for n in KNN_FEATURE_NAMES] + [FIDX["knn_top1_sim"], FIDX["knn_sim_margin"],
                                                       FIDX["knn_weight_entropy"]]
    ctx_idx = [i for i, n in enumerate(FEATURES) if n.startswith("ctx_")]
    cohorts = {
        "lm_only": sorted(set(lm_idx)),
        "lm_type": sorted(set(lm_idx) | set(type_idx)),
        "lm_ngram": sorted(set(lm_idx) | set(ng_idx)),
        "no_type": [i for i in range(NF) if i not in set(type_idx)],
        "no_knn": [i for i in range(NF) if i not in set(knn_idx)],
        "type_only": sorted(set(type_idx)),
        "no_ctx": [i for i in range(NF) if i not in set(ctx_idx)],
    }
    out = {"meta": {"seed": SEED, "cohort_columns": {k: [FEATURES[i] for i in v] for k, v in cohorts.items()},
                    "trained_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")},
           "cohorts": {}}
    for name, cols in cohorts.items():
        cols = np.asarray(cols, dtype=np.int64)
        mu = np.concatenate([it["features"].astype(np.float32)[:, cols] for it in tr], 0).mean(0)
        sd = np.concatenate([it["features"].astype(np.float32)[:, cols] for it in tr], 0).std(0)
        sd = np.where(sd < 1e-6, 1.0, sd).astype(np.float32)
        mu = mu.astype(np.float32)
        tr_p = [(torch.from_numpy(np.clip((it["features"].astype(np.float32)[:, cols] - mu) / sd, -8, 8)),
                 int(it["gold_local"])) for it in tr]
        va_p = [(torch.from_numpy(np.clip((it["features"].astype(np.float32)[:, cols] - mu) / sd, -8, 8)),
                 int(it["gold_local"])) for it in va]
        model = make_model("mlp", nf=len(cols), hidden=48)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
        g = torch.Generator().manual_seed(SEED)
        best = {"val_nll": float("inf"), "state": None, "epoch": -1}
        for ep in range(26):
            model.train()
            perm = torch.randperm(len(tr_p), generator=g).tolist()
            for b0 in range(0, len(perm), 64):
                opt.zero_grad()
                loss, cnt = 0.0, 0
                for j in perm[b0:b0 + 64]:
                    X, gi = tr_p[j]
                    s = model(X)
                    loss = loss + (torch.logsumexp(s, dim=0) - s[gi])
                    cnt += 1
                (loss / max(cnt, 1)).backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                nll = float(np.mean([float(torch.logsumexp(model(X), 0) - model(X)[gi]) for X, gi in va_p]))
            if nll < best["val_nll"] - 1e-5:
                best = {"val_nll": nll, "state": {k: v.detach().clone() for k, v in model.state_dict().items()},
                        "epoch": ep}
        model.load_state_dict(best["state"])
        model.eval()
        masked_items = []
        for it in open_items:
            X = it["features"].astype(np.float32)[:, cols]
            masked_items.append({**it, "features": X})
        rows = evaluate_condition(masked_items, model, mu, sd, piece, base_rows_by_id)
        summary = summarize_rows(rows, base_rows_by_id)
        summary["val_nll"] = round(best["val_nll"], 4)
        summary["params"] = count_params(model)
        summary["best_epoch"] = best["epoch"]
        out["cohorts"][name] = summary
        print(f"[ovr] ablation {name}: cols={len(cols)} params={count_params(model)} "
              f"span {summary['k']}/{summary['n']} acc={summary['acc']} nll={summary['nll_per_token_mean']}", flush=True)
    # merge into main results file if it exists
    if OUT_PATH.exists():
        main_p = json.loads(OUT_PATH.read_text(encoding="utf-8"))
        main_p["open_ablations"] = out
        OUT_PATH.write_text(json.dumps(main_p, indent=1), encoding="utf-8")
        print(f"[ovr] merged ablations into {OUT_PATH} ({time.time()-t0:.1f}s)")
    else:
        (ART_DIR / "ablations.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


# --------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["items", "feat-eval", "feat-eval-v2", "eval-v2", "retrieval-controls",
                             "feat-train", "train", "eval", "ablations"])
    ap.add_argument("--chunk", default="0/1")
    ap.add_argument("--n-items", type=int, default=TRAIN_ITEMS_N)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    if args.stage == "items":
        stage_items(args)
    elif args.stage == "feat-eval":
        stage_feat_eval(args)
    elif args.stage == "feat-eval-v2":
        stage_feat_eval_v2(args)
    elif args.stage == "eval-v2":
        stage_eval_v2(args)
    elif args.stage == "retrieval-controls":
        stage_retrieval_controls(args)
    elif args.stage == "feat-train":
        stage_feat_train(args)
    elif args.stage == "train":
        stage_train(args)
    elif args.stage == "eval":
        stage_eval(args)
    elif args.stage == "ablations":
        stage_ablations(args)


if __name__ == "__main__":
    main()
