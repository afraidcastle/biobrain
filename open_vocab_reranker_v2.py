"""open_vocab_reranker_v2.py — open-vocab reranker v2: multi-token span coverage + MC-preserving gate.

Card t_88f1a7e8. Follow-up to t_193af5d9 (open_vocab_reranker.py) routed by the scale/context
decision t_a1f7848d (do_not_scale).

Changes vs v1 (train-only, cortex frozen, no scale work)
--------------------------------------------------------
1. Multi-token span candidate coverage: the v1 LM continuation stage only forwarded 26 word-start
   first tokens, so 2-3 token gold spans were 0/30 covered on frozen suite v1. v2 expands the
   word-start first-token seed set (512 eval / 128 train) with top-k allowed continuation pieces
   (16 eval / 8 train), and extends the top-2 valid prefixes per seed with top-2 third pieces
   (valid single lowercase-alpha word spans only). Candidate sets are capped per length by LM span
   logprob (300 two-token + 150 three-token multi candidates) so the total pool stays ~3.5k.
   Five continuation/relative-LM features are appended to the v1 55-feature schema (60 total).
2. MC-preserving abstention gate: explicit pool-level gate features (pool LM top-1 probability,
   LM pool margin/entropy, pool size, fraction/availability of type-valid spans, top-1 type
   validity, reranker confidence). The gate reranks only when the pool contains a type-valid span
   AND pool-normalised LM confidence is low (below tau_conf) AND the pool is not a tiny all-type-
   valid MC-style pool (below tau_min_pool). tau_conf and tau_min_pool are selected on train-only
   items (val split of train.bin-mined items + train-only 4-option MC-like pools built from
   train.bin n-gram left-word frames); frozen v1 is never used for threshold selection.
3. Protocol hygiene identical to v1: frozen suite v1 (d427378d...) primary; frozen suite v2
   (f90ccbea...) read-only untuned replication ONLY if the pre-registered v1 bar is met; train
   items only from corpus_v2/v2_16k/train.bin; cortex checkpoint sha verified before/after (no
   weights/LoRA changed -> retention delta val NLL = 0 by construction); deterministic seeds.

Stages (GPU stages stay under 3 min; caches are gitignored under
runs/metal_16k/open_vocab_reranker_v2/):
  python3.13 open_vocab_reranker_v2.py --stage items
  python3.13 open_vocab_reranker_v2.py --stage feat-train --chunk 0/16
  python3.13 open_vocab_reranker_v2.py --stage train
  python3.13 open_vocab_reranker_v2.py --stage feat-eval --chunk 0/4
  python3.13 open_vocab_reranker_v2.py --stage feat-eval-mc
  python3.13 open_vocab_reranker_v2.py --stage retrieval-controls
  python3.13 open_vocab_reranker_v2.py --stage gate-cal --chunk 0/2
  python3.13 open_vocab_reranker_v2.py --stage gate-mc
  python3.13 open_vocab_reranker_v2.py --stage gate
  python3.13 open_vocab_reranker_v2.py --stage eval
  # only if the v1 bar is met:
  python3.13 open_vocab_reranker_v2.py --stage feat-eval-v2 --chunk 0/8
  python3.13 open_vocab_reranker_v2.py --stage eval-v2
"""
from __future__ import annotations

import argparse
import hashlib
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
import open_vocab_reranker as ovr  # noqa: E402

ART_DIR = ROOT / "runs" / "metal_16k" / "open_vocab_reranker_v2"
OUT_PATH = ROOT / "open_vocab_reranker_v2_v1_results.json"
V2_OUT_PATH = ROOT / "open_vocab_reranker_v2_v2_results.json"
TRAIN_ITEMS_PATH = ART_DIR / "train_items.json"
EVAL_SHARD_PREFIX = "eval_shard_"
TRAIN_CHUNK_PREFIX = "train_feats_chunk_"
MC_CACHE_PATH = ART_DIR / "eval_mc.pt"
RET_CTRL_PATH = ART_DIR / "retrieval_controls.pt"
RERANKER_PATH = ART_DIR / "reranker.pt"
GATE_CAL_PREFIX = "gate_cal_shard_"
GATE_MC_PATH = ART_DIR / "gate_mc_train.pt"
GATE_PATH = ART_DIR / "gate.pt"
V2_SHARD_PREFIX = "v2_shard_"

SEED = gs.SEED
V = gs.VOCAB_SIZE

# ----------------------------------------------------------------- v2 constants
LM_TOP = 3000
LM_TOP_TRAIN = 2000
CTX_TOPK = 200
NG_TOP_BI = 20
NG_TOP_TRI = 48
KNN_K = 256
KNN_TOK_TOPK = 96
KNN_CONT_TOP = 32
KNN_TEMP = 0.1
SEED1_EVAL = 512             # LM word-start first-token seeds forwarded (v1: 26)
SEED1_TRAIN = 128            # v1: 16
CONT_TOP_EVAL = 16           # allowed continuation pieces per seed (v1: 4)
CONT_TOP_TRAIN = 8           # v1: 3
STAGE2_TOP = 2               # valid (t1,t2) prefixes extended to 3 tokens per seed
CONT3_TOP = 2                # allowed third pieces per stage-2 prefix
MULTI_CAP_2 = 300            # keep top LM-logprob two-token spans (v1 MULTI_CAP=220 total)
MULTI_CAP_3 = 150            # keep top LM-logprob three-token spans
TRAIN_ROWS_CAP = 700
TRAIN_MULTI_ROWS_CAP = 600   # keep all multi-token candidates in training rows (<=450 after cap)
TRAIN_ITEMS_N = 1600
GATE_CAL_N = 96              # train-only items used to select gate thresholds

# ----------------------------------------------------------------- feature schema
EXTRA_FEATURES = [
    "lm_cont_mean_logp", "lm_cont_min_logp", "lm_cont_max_logp",
    "lm_total_rel", "lm_total_rel_len",
]
FEATURES = list(ovr.FEATURES) + EXTRA_FEATURES
NF = len(FEATURES)
FIDX = {n: i for i, n in enumerate(FEATURES)}
KNN_FEATURE_NAMES = list(ovr.KNN_FEATURE_NAMES)
SOURCE_TAGS = tuple(ovr.SOURCE_TAGS) + ("lm_cont",)
GATE_FEATURES = [
    "n_candidates", "log_n_candidates", "frac_type_valid", "any_type_valid",
    "top1_type_valid", "lm_pool_top1_prob", "lm_pool_margin", "lm_pool_entropy",
    "reranker_top1_prob", "reranker_margin",
]


# ----------------------------------------------------------------- piece helpers
class PieceV2:
    """ovr.PieceInfo + vectorised length tables for fast valid-word-span tests."""

    def __init__(self):
        self.base = ovr.PieceInfo()
        self.pieces = self.base.pieces
        self.type_table = self.base.type_table
        self.type_names = self.base.type_names
        self.word_start_ids = self.base.word_start_ids
        self.cont_ids = self.base.cont_ids
        self.is_word_start = self.base.is_word_start
        self.is_cont = self.base.is_cont
        self.wlen = np.zeros(V, dtype=np.int32)
        self.clen = np.zeros(V, dtype=np.int32)
        for t in self.word_start_ids:
            self.wlen[int(t)] = len(self.pieces[int(t)]) - 1
        for t in self.cont_ids:
            self.clen[int(t)] = len(self.pieces[int(t)])

    def is_valid_word_span(self, span):
        return self.base.is_valid_word_span(span)

    def span_text(self, span):
        return self.base.span_text(span)

    def span_type_features(self, span):
        return self.base.span_type_features(span)


def top_cont_from_row(row, piece: PieceV2, k: int):
    cont = piece.cont_ids
    kk = int(min(k, len(cont)))
    vals = row[cont]
    idx = np.argpartition(-vals, kk - 1)[:kk]
    idx = idx[np.argsort(-vals[idx], kind="stable")]
    return cont[idx]


def valid_span_tokens(tokens, piece: PieceV2) -> bool:
    if not (1 <= len(tokens) <= 3):
        return False
    if piece.wlen[int(tokens[0])] <= 0:
        return False
    total = int(piece.wlen[int(tokens[0])])
    for t in tokens[1:]:
        cl = int(piece.clen[int(t)])
        if cl <= 0:
            return False
        total += cl
    return 3 <= total <= 24


# ----------------------------------------------------------------- candidate planning
def plan_candidates_v2(pid, logp0, ng_view, knn_stats, piece: PieceV2, cfg: dict,
                       is_train=False, gold_span=None):
    ctx = [int(x) for x in pid]
    last = ctx[-1] if ctx else 0
    prev = ctx[-2] if len(ctx) >= 2 else None
    lm_top = int(cfg.get("lm_top", LM_TOP))
    seed1 = int(cfg.get("seed1", SEED1_EVAL))
    cand = {}
    top_idx, _ = ovr.topk_from_row(logp0, lm_top)
    for t in top_idx:
        ovr.add_cand(cand, (int(t),), "lm")
    # context token copies
    seen_ctx = []
    for t in ctx[::-1]:
        if t not in seen_ctx:
            seen_ctx.append(t)
        if len(seen_ctx) >= CTX_TOPK:
            break
    for t in seen_ctx:
        ovr.add_cand(cand, (int(t),), "ctx")
    # n-gram top tokens
    r_bi, r_tri = ovr.ngram_item_rows(ng_view, ctx)
    bi_idx, _ = ovr.topk_from_row(r_bi, NG_TOP_BI)
    tri_idx, _ = ovr.topk_from_row(r_tri, NG_TOP_TRI)
    for t in bi_idx:
        ovr.add_cand(cand, (int(t),), "ngram")
    for t in tri_idx:
        ovr.add_cand(cand, (int(t),), "ngram")
    # kNN next tokens
    K = knn_stats["K"]
    for j in range(min(K, KNN_TOK_TOPK)):
        ovr.add_cand(cand, (int(knn_stats["nxt_k"][j]),), "knn")
    # kNN retrieved continuation spans
    n_cont = 0
    for j in range(min(K, 64)):
        a, b = int(knn_stats["nxt_k"][j]), int(knn_stats["nxt2_k"][j])
        if piece.is_valid_word_span((a, b)) and (a, b) not in cand:
            ovr.add_cand(cand, (a, b), "knn_multi")
            n_cont += 1
            if n_cont >= KNN_CONT_TOP:
                break
    n_cont3 = 0
    for j in range(min(K, 64)):
        a, b, c = int(knn_stats["nxt_k"][j]), int(knn_stats["nxt2_k"][j]), int(knn_stats["nxt3_k"][j])
        if piece.is_valid_word_span((a, b, c)) and (a, b, c) not in cand:
            ovr.add_cand(cand, (a, b, c), "knn_multi")
            n_cont3 += 1
            if n_cont3 >= KNN_CONT_TOP:
                break
    # context multi-token word spans
    n_c2 = n_c3 = 0
    for j in range(len(ctx) - 1):
        sp = (ctx[j], ctx[j + 1])
        if piece.is_valid_word_span(sp) and sp not in cand:
            ovr.add_cand(cand, sp, "ctx_multi")
            n_c2 += 1
        if j + 2 < len(ctx):
            sp3 = (ctx[j], ctx[j + 1], ctx[j + 2])
            if piece.is_valid_word_span(sp3) and sp3 not in cand:
                ovr.add_cand(cand, sp3, "ctx_multi")
                n_c3 += 1
        if n_c2 >= 12 and n_c3 >= 8:
            break
    # n-gram greedy multi-token word spans
    ws_tri = [int(t) for t in tri_idx if piece.is_word_start[int(t)]][:4]
    ws_bi = [int(t) for t in bi_idx if piece.is_word_start[int(t)] and int(t) not in ws_tri][:2]
    n_ngm = 0
    for t1 in ws_tri + ws_bi:
        row2 = np.asarray(ng_view.ng.row([last, t1]), dtype=np.float64)
        cont_scores = row2[piece.cont_ids]
        t2 = int(piece.cont_ids[int(np.argmax(cont_scores))])
        if piece.is_valid_word_span((t1, t2)):
            ovr.add_cand(cand, (t1, t2), "ng_multi")
            n_ngm += 1
            row3 = np.asarray(ng_view.ng.row([t1, t2]), dtype=np.float64)
            t3 = int(piece.cont_ids[int(np.argmax(row3[piece.cont_ids]))])
            if piece.is_valid_word_span((t1, t2, t3)):
                ovr.add_cand(cand, (t1, t2, t3), "ng_multi")
                n_ngm += 1
        if n_ngm >= 20:
            break
    # --- expanded LM word-start seeds (v2 multi-token coverage)
    lm_ws = [int(t) for t in top_idx if piece.is_word_start[int(t)]]
    extra_t1 = []
    for sp in list(cand.keys()):
        if len(sp) >= 2 and int(sp[0]) not in extra_t1:
            extra_t1.append(int(sp[0]))
    extra_t1.sort(key=lambda t: -float(logp0[t]))
    extra_t1 = extra_t1[:8]
    seeds, seen = [], set()

    def add_seed(t):
        t = int(t)
        if t not in seen:
            seen.add(t)
            seeds.append(t)

    for t in extra_t1:
        add_seed(t)
    for t in ws_tri + ws_bi:
        add_seed(t)
    lm_seeds = set()
    n_lm_added = 0
    for t in lm_ws:
        if n_lm_added >= seed1:
            break
        t = int(t)
        if t not in seen:
            add_seed(t)
            n_lm_added += 1
        lm_seeds.add(t)
    if is_train and gold_span is not None and len(gold_span) >= 2:
        add_seed(int(gold_span[0]))
    for sp in [s for s in cand if len(s) >= 2 and int(s[0]) not in seen]:
        cand.pop(sp, None)
    return {
        "pid": ctx, "cand": cand, "seeds": seeds, "lm_seeds": lm_seeds,
        "logp0": logp0, "knn_stats": knn_stats, "cfg": dict(cfg),
        "last": last, "prev": prev, "scores": {}, "base1": {},
        "stage2": [], "stage2_set": set(),
    }


def extend_stage1_v2(plan, rows1, piece: PieceV2, cfg: dict):
    cand = plan["cand"]
    lp0 = plan["logp0"]
    cont_top = int(cfg.get("cont_top", CONT_TOP_EVAL))
    s2top = int(cfg.get("stage2_top", STAGE2_TOP))
    lm_seeds = plan["lm_seeds"]
    scores = plan["scores"]
    base1 = plan["base1"]
    stage2, stage2_set = [], plan["stage2_set"]
    for t1 in plan["seeds"]:
        t1 = int(t1)
        row = rows1[t1]
        sel = top_cont_from_row(row, piece, cont_top)
        valid_sel = []
        for t2 in sel:
            t2 = int(t2)
            sl = int(piece.wlen[t1]) + int(piece.clen[t2])
            if 3 <= sl <= 24:
                sp = (t1, t2)
                ovr.add_cand(cand, sp, "lm_multi" if t1 in lm_seeds else "lm_cont")
                sc = float(lp0[t1]) + float(row[t2])
                scores[sp] = sc
                if len(valid_sel) < s2top:
                    valid_sel.append(t2)
        for t2 in valid_sel:
            key = (t1, t2)
            if key not in stage2_set:
                stage2.append(key)
                stage2_set.add(key)
                base1[key] = float(lp0[t1]) + float(row[t2])
    for sp in list(cand.keys()):
        if len(sp) == 3:
            key = (int(sp[0]), int(sp[1]))
            if key not in stage2_set:
                stage2.append(key)
                stage2_set.add(key)
    plan["stage2"] = stage2
    return plan


def finalize_candidates_v2(plan, rows1, rows2, piece: PieceV2, cfg: dict,
                           is_train=False, gold_span=None):
    cand = plan["cand"]
    scores = plan["scores"]
    lp0 = plan["logp0"]
    base1 = plan["base1"]
    lm_seeds = plan["lm_seeds"]
    k3 = int(cfg.get("cont3_top", CONT3_TOP))
    for key in plan["stage2"]:
        row2 = rows2.get(key)
        if row2 is None:
            continue
        t1, t2 = key
        b1 = base1.get(key)
        if b1 is None:
            if t1 in rows1:
                b1 = float(lp0[t1]) + float(rows1[t1][t2])
            else:
                continue
        sel = top_cont_from_row(row2, piece, k3)
        for t3 in sel:
            t3 = int(t3)
            sl = int(piece.wlen[t1]) + int(piece.clen[t2]) + int(piece.clen[t3])
            if 3 <= sl <= 24:
                sp = (t1, t2, t3)
                ovr.add_cand(cand, sp, "lm_multi" if t1 in lm_seeds else "lm_cont")
                scores[sp] = b1 + float(row2[t3])
    # score remaining multi candidates; drop those missing prefix rows
    drop = []
    for sp in list(cand.keys()):
        if len(sp) < 2 or sp in scores:
            continue
        t1 = int(sp[0])
        if t1 not in rows1:
            drop.append(sp)
            continue
        s = float(lp0[t1]) + float(rows1[t1][int(sp[1])])
        if len(sp) == 3:
            key = (t1, int(sp[1]))
            if key not in rows2:
                drop.append(sp)
                continue
            s += float(rows2[key][int(sp[2])])
        scores[sp] = s
    for sp in drop:
        cand.pop(sp, None)
        scores.pop(sp, None)
    # cap per length by LM span logprob (deterministic tie-break by span ids)
    caps = {2: int(cfg.get("multi_cap_2", MULTI_CAP_2)),
            3: int(cfg.get("multi_cap_3", MULTI_CAP_3))}
    for L, cap in caps.items():
        sps = [sp for sp in cand if len(sp) == L]
        if len(sps) > cap:
            sps.sort(key=lambda sp: (-float(scores.get(sp, -1e9)), sp))
            keep = set(sps[:cap])
            for sp in sps:
                if sp not in keep:
                    cand.pop(sp, None)
                    scores.pop(sp, None)
    if is_train and gold_span is not None:
        ovr.add_cand(cand, gold_span, "gold")
        if len(gold_span) >= 2 and gold_span not in scores:
            t1 = int(gold_span[0])
            s = float(lp0[t1]) + float(rows1[t1][int(gold_span[1])])
            if len(gold_span) == 3:
                s += float(rows2[(t1, int(gold_span[1]))][int(gold_span[2])])
            scores[gold_span] = s
    plan["cand_list"] = list(cand.keys())
    return plan


# ----------------------------------------------------------------- feature matrix
def extra_features_v2(X55, plan, cand_order, rows1, rows2, piece: PieceV2):
    C = len(cand_order)
    total = X55[:, ovr.FIDX["lm_total_logp"]].astype(np.float64)
    lens = X55[:, ovr.FIDX["n_tokens"]].astype(np.int64)
    cont_mean = np.zeros(C, dtype=np.float64)
    cont_min = np.zeros(C, dtype=np.float64)
    cont_max = np.zeros(C, dtype=np.float64)
    for i, sp in enumerate(cand_order):
        if len(sp) >= 2:
            t1 = int(sp[0])
            vals = [float(rows1[t1][int(sp[1])])]
            if len(sp) == 3:
                vals.append(float(rows2[(t1, int(sp[1]))][int(sp[2])]))
            cont_mean[i] = float(np.mean(vals))
            cont_min[i] = float(np.min(vals))
            cont_max[i] = float(np.max(vals))
    total_rel = total - float(total.max()) if C else total
    rel_len = np.zeros(C, dtype=np.float64)
    for L in (1, 2, 3):
        m = lens == L
        if m.any():
            rel_len[m] = total[m] - float(total[m].max())
    extra = np.stack([cont_mean, cont_min, cont_max, total_rel, rel_len], axis=1)
    return np.nan_to_num(np.clip(extra.astype(np.float32), -60.0, 60.0))


def build_feature_matrix_v2(plan, cand_order, rows1, rows2, ng_view, piece: PieceV2,
                            knn_stats, ctx_features=None):
    X55 = ovr.build_feature_matrix(plan, cand_order, rows1, rows2, ng_view, piece.base,
                                   knn_stats, ctx_features)
    ex = extra_features_v2(X55, plan, cand_order, rows1, rows2, piece)
    return np.hstack([X55, ex]).astype(np.float32)


# ----------------------------------------------------------------- pipeline
def select_training_rows_v2(X, cand_list, gold_span, rng, cap=TRAIN_ROWS_CAP,
                            multi_cap=TRAIN_MULTI_ROWS_CAP):
    C = len(cand_list)
    gold_idx = None
    for i, sp in enumerate(cand_list):
        if sp == gold_span:
            gold_idx = i
            break
    sel = []
    if gold_idx is not None:
        sel.append(gold_idx)
    multi = [i for i, sp in enumerate(cand_list) if len(sp) >= 2 and i != gold_idx]
    if len(multi) > multi_cap:
        multi = rng.sample(multi, multi_cap)
    sel.extend(multi)
    top_lm = [i for i in range(min(25, C)) if i != gold_idx and i not in sel]
    sel.extend(top_lm)
    beyond = [i for i in range(min(LM_TOP_TRAIN, C), C)
              if i != gold_idx and len(cand_list[i]) == 1 and i not in sel]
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


def process_items_v2(cortex, ret, ret_src, ng_view, piece: PieceV2, items, device, cfg: dict,
                     mode: str, log=print, rng_seed=SEED):
    """Run candidate generation + feature extraction for train / eval_open / eval_mc items."""
    t0 = time.time()
    N = len(items)
    pids = [it["pid"] for it in items]
    logp0_all, h_last_all = ovr.forward_prompts_last(cortex, pids, device)
    knn_sims, knn_idx = ovr.batch_retrieve(ret, h_last_all, device)
    log(f"[ovr2] {mode}: prompts={N} retrieval done ({time.time()-t0:.1f}s)", flush=True)
    results = []
    for bi, it in enumerate(items):
        pid = [int(x) for x in it["pid"]]
        logp0 = logp0_all[bi]
        kst = ovr.knn_precompute(knn_sims[bi], knn_idx[bi], ret_src)
        ovr.make_knn_stats_with_frame(kst, pid)
        cfeat = ovr.ctx_feature_cache(pid)
        if mode == "eval_mc":
            spans = [tuple(int(x) for x in c) for c in it["cand_ids"]]
            uniq, seen = [], set()
            for sp in spans:
                if sp not in seen:
                    seen.add(sp)
                    uniq.append(sp)
            cand_list = uniq
            gold_span = spans[int(it["gold_idx"])]
            gold_idx = cand_list.index(gold_span)
            seeds = sorted({int(sp[0]) for sp in cand_list if len(sp) >= 2})
            need2 = sorted({(int(sp[0]), int(sp[1])) for sp in cand_list if len(sp) == 3})
            rows1 = {}
            if seeds:
                r1 = ovr.forward_prefixes_last(cortex, [pid + [s] for s in seeds], device)
                rows1 = {int(s): r1[j] for j, s in enumerate(seeds)}
            rows2 = {}
            if need2:
                r2 = ovr.forward_prefixes_last(cortex, [pid + [a, b] for a, b in need2], device)
                rows2 = {pair: r2[j] for j, pair in enumerate(need2)}
            plan = {"pid": pid, "logp0": logp0}
            X = build_feature_matrix_v2(plan, cand_list, rows1, rows2, ng_view, piece, kst, cfeat)
            res = {
                "id": it.get("id"), "book": it.get("book"), "item_id": it.get("item_id"),
                "features": X.astype(np.float16),
                "cand_ids": np.asarray(
                    [list(sp) + [-1] * (3 - len(sp)) for sp in cand_list], dtype=np.int16),
                "lens": np.asarray([len(sp) for sp in cand_list], dtype=np.int8),
                "gold_idx": int(gold_idx), "gold_span": [int(x) for x in gold_span],
                "gold_n_tokens": len(gold_span), "gold_answer": it.get("answer"),
            }
            results.append(res)
            continue
        plan = plan_candidates_v2(pid, logp0, ng_view, kst, piece, cfg,
                                  is_train=(mode == "train"),
                                  gold_span=(tuple(int(x) for x in it["aid"]) if mode == "train" else None))
        seeds = list(plan["seeds"])
        pref1 = [pid + [int(s)] for s in seeds]
        r1 = ovr.forward_prefixes_last(cortex, pref1, device)
        rows1 = {int(s): r1[j] for j, s in enumerate(seeds)}
        extend_stage1_v2(plan, rows1, piece, cfg)
        gold_span = None
        if mode == "train":
            gold_span = tuple(int(x) for x in it["aid"])
            if len(gold_span) == 3 and (gold_span[0], gold_span[1]) not in plan["stage2_set"]:
                plan["stage2"].append((gold_span[0], gold_span[1]))
                plan["stage2_set"].add((gold_span[0], gold_span[1]))
        stage2 = list(plan["stage2"])
        pref2 = [pid + [int(a), int(b)] for (a, b) in stage2]
        r2 = ovr.forward_prefixes_last(cortex, pref2, device)
        rows2 = {(int(a), int(b)): r2[j] for j, (a, b) in enumerate(stage2)}
        finalize_candidates_v2(plan, rows1, rows2, piece, cfg, is_train=(mode == "train"),
                               gold_span=gold_span)
        cand_list = plan["cand_list"]
        X = build_feature_matrix_v2(plan, cand_list, rows1, rows2, ng_view, piece, kst, cfeat)
        if mode == "train":
            rng = random.Random(f"{rng_seed}:{it['item_id']}")
            sel, gold_idx = select_training_rows_v2(X, cand_list, gold_span, rng)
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
                "n_multi_full": int(sum(1 for sp in cand_list if len(sp) >= 2)),
            }
            results.append(res)
        else:
            gold_span = tuple(int(x) for x in it["gold_span"])
            gold_idx = next((i for i, sp in enumerate(cand_list) if sp == gold_span), None)
            first_idx = next((i for i, sp in enumerate(cand_list) if sp[0] == gold_span[0]), None)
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
                "gold_span": [int(x) for x in gold_span],
                "gold_idx": int(gold_idx) if gold_idx is not None else -1,
                "gold_first_idx": int(first_idx) if first_idx is not None else -1,
                "gold_first_covered": int(first_idx is not None),
                "gold_covered": int(gold_idx is not None),
                "gold_n_tokens": len(gold_span), "gold_answer": it["answer"],
                "freq_first_tok": int(ng_view.ng.c1[int(gold_span[0])]),
                "source_cov": src_cov,
                "n_candidates": len(cand_list),
                "n_multi": int(sum(1 for sp in cand_list if len(sp) >= 2)),
            }
            results.append(res)
        if (bi + 1) % 25 == 0 or bi + 1 == N:
            log(f"[ovr2] {mode}: {bi+1}/{N} items ({time.time()-t0:.1f}s)", flush=True)
    return results, {"logp0": logp0_all, "h_last": h_last_all}


# ----------------------------------------------------------------- shared loaders
def load_frozen_tasks():
    return ovr.load_frozen_tasks()


def load_frozen_tasks_v2():
    return ovr.load_frozen_tasks_v2()


def build_model_ctx(device=None):
    return ovr.build_model_ctx(device)


def _parse_chunk(s):
    a, b = str(s).split("/")
    return int(a), int(b)


def _is_val_item(item_id: str) -> bool:
    return (int(hashlib.sha256(item_id.encode()).hexdigest()[:8], 16) % 100) < 12


def torch_load(path):
    import torch
    return torch.load(str(path), map_location="cpu", weights_only=False)


def save_pt(obj, path):
    import torch
    torch.save(obj, str(path))


# ----------------------------------------------------------------- stage: items
def stage_items(args):
    ART_DIR.mkdir(parents=True, exist_ok=True)
    meta_corpus = json.loads((ROOT / "corpus_v2" / "meta.json").read_text(encoding="utf-8"))
    overlap = sorted(set(meta_corpus.get("train_ids", [])) & set(gs.BOOK_IDS))
    if overlap:
        raise RuntimeError(f"frozen books overlap train split: {overlap}")
    v1_path = ovr.TRAIN_ITEMS_PATH
    if v1_path.exists():
        payload = json.loads(v1_path.read_text(encoding="utf-8"))
        items = payload["items"]
        src = payload["meta"]
    else:
        items = ovr.build_train_items(n_items=int(args.n_items), seed=SEED)
        src = {"source": "corpus_v2/v2_16k/train.bin only", "seed": SEED}
    out = {
        "meta": {
            "source": src.get("source", "corpus_v2/v2_16k/train.bin only"),
            "train_bin_sha256": gs.sha256_file(gs.TRAIN_BIN),
            "frozen_book_ids": list(gs.BOOK_IDS),
            "train_split_overlap_with_frozen": overlap,
            "n_items": len(items),
            "seed": SEED,
            "copied_from_v1_train_items": bool(v1_path.exists()),
            "built_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
        "items": items,
    }
    TRAIN_ITEMS_PATH.write_text(json.dumps(out), encoding="utf-8")
    print(f"[ovr2] wrote {TRAIN_ITEMS_PATH} items={len(items)}")


def load_train_items():
    p = json.loads(TRAIN_ITEMS_PATH.read_text(encoding="utf-8"))
    return p["items"], p["meta"]


# ----------------------------------------------------------------- stage: feat-train
def stage_feat_train(args):
    ART_DIR.mkdir(parents=True, exist_ok=True)
    items, meta = load_train_items()
    ci, cn = _parse_chunk(args.chunk)
    n = len(items)
    lo = int(round(ci * n / cn))
    hi = int(round((ci + 1) * n / cn))
    sub = items[lo:hi]
    print(f"[ovr2] feat-train chunk {ci+1}/{cn} items [{lo}:{hi}] n={len(sub)}", flush=True)
    t0 = time.time()
    cortex, dev, ng_view, ret, ret_src, piece_base = build_model_ctx(args.device)
    piece = PieceV2()
    cfg = {"lm_top": LM_TOP_TRAIN, "seed1": SEED1_TRAIN, "cont_top": CONT_TOP_TRAIN,
           "stage2_top": STAGE2_TOP, "cont3_top": CONT3_TOP,
           "multi_cap_2": MULTI_CAP_2, "multi_cap_3": MULTI_CAP_3}
    tres, _lf = process_items_v2(cortex, ret, ret_src, ng_view, piece, sub, dev, cfg,
                                 "train", log=print)
    out = ART_DIR / f"{TRAIN_CHUNK_PREFIX}{ci}.pt"
    save_pt({"meta": {"chunk": ci, "n_chunks": cn, "lo": lo, "hi": hi,
                      "seconds": round(time.time() - t0, 1)}, "items": tres}, out)
    cov = sum(r["gold_in_cand"] for r in tres) / max(len(tres), 1)
    multi = [r for r in tres if r["gold_n_tokens"] > 1]
    mcov = sum(r["gold_in_cand"] for r in multi) / max(len(multi), 1) if multi else 0.0
    print(f"[ovr2] wrote {out} n={len(tres)} gold_in_cand={cov:.3f} multi_cov={mcov:.3f} "
          f"({time.time()-t0:.1f}s)", flush=True)


# ----------------------------------------------------------------- stage: train
def load_train_chunks():
    files = sorted(ART_DIR.glob(f"{TRAIN_CHUNK_PREFIX}*.pt"))
    items = []
    for f in files:
        d = torch_load(f)
        items.extend(d["items"])
    return items


def fit_norm(items):
    X = np.concatenate([it["features"].astype(np.float32) for it in items], 0)
    mu = X.mean(0)
    sd = X.std(0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    return mu.astype(np.float32), sd.astype(np.float32)


def standardize(X, mu, sd):
    return np.clip((X.astype(np.float32) - mu) / sd, -8.0, 8.0)


def make_model(kind="mlp"):
    return ovr.make_model(kind, nf=NF, hidden=64)


def count_params(model):
    return int(sum(p.numel() for p in model.parameters()))


def stage_train(args):
    import torch
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    t0 = time.time()
    items = load_train_chunks()
    if not items:
        raise SystemExit("no train chunks found")
    tr = [it for it in items if not _is_val_item(it["item_id"])]
    va = [it for it in items if _is_val_item(it["item_id"])]
    mu, sd = fit_norm(tr)

    def prep(its):
        out = []
        for it in its:
            X = standardize(it["features"], mu, sd)
            out.append((torch.from_numpy(X), int(it["gold_local"])))
        return out

    tr_p = prep(tr)
    va_p = prep(va)
    gate_files = sorted(ART_DIR.glob(f"{GATE_CAL_PREFIX}*.pt"))
    gc_p = []
    for f in gate_files:
        for it in torch_load(f)["open"]:
            X = standardize(it["features"], mu, sd)
            gc_p.append((torch.from_numpy(X), int(it["gold_idx"]), int(it["gold_n_tokens"]),
                         np.asarray(it["lens"], dtype=np.int64)))
    print(f"[ovr2] train items={len(tr)} val items={len(va)} rows={sum(len(x) for x,_ in tr_p)} "
          f"gold_multi={sum(1 for it in items if it['gold_n_tokens']>1)} "
          f"gate_cal_items={len(gc_p)}", flush=True)

    def run_train(kind, epochs=45, lr=1e-3, wd=1e-4, batch_items=32):
        model = make_model(kind)
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
        g = torch.Generator().manual_seed(SEED)
        best = {"val_nll": float("inf"), "state": None, "epoch": -1, "val_top1": 0.0,
                "gc_nll": float("inf"), "gc_top1": 0, "gc_n_cov": 0}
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
                val_top1 = top1 / max(cnt, 1)
                if gc_p:
                    gnll, gtop, gcov = 0.0, 0, 0
                    for X, gi, nt, lens in gc_p:
                        s = model(X)
                        if gi >= 0:
                            gnll += float(torch.logsumexp(s, dim=0) - s[gi])
                            gcov += 1
                        gtop += int(gi >= 0 and int(torch.argmax(s)) == gi)
                    gc_nll = gnll / max(gcov, 1)
                    gc_top1 = gtop
                else:
                    gc_nll, gc_top1, gcov = val_nll, -1, 0
            # model selection on train-only full-pool gate-cal listwise NLL (falls back to val rows)
            if gc_nll < best["gc_nll"] - 1e-5:
                best = {"val_nll": val_nll, "state": {k: v.detach().clone() for k, v in model.state_dict().items()},
                        "epoch": ep, "val_top1": val_top1, "gc_nll": gc_nll,
                        "gc_top1": int(gc_top1), "gc_n_cov": int(gcov)}
        return best, count_params(model)

    best_mlp, n_mlp = run_train("mlp")
    best_log, n_log = run_train("logistic")
    print(f"[ovr2] mlp params={n_mlp} best_ep={best_mlp['epoch']} val_nll={best_mlp['val_nll']:.4f} "
          f"val_top1={best_mlp['val_top1']:.3f} gc_nll={best_mlp['gc_nll']:.4f} "
          f"gc_top1={best_mlp['gc_top1']}/{len(gc_p)}", flush=True)
    print(f"[ovr2] logistic params={n_log} best_ep={best_log['epoch']} val_nll={best_log['val_nll']:.4f} "
          f"val_top1={best_log['val_top1']:.3f} gc_nll={best_log['gc_nll']:.4f} "
          f"gc_top1={best_log['gc_top1']}/{len(gc_p)}", flush=True)
    payload = {
        "meta": {
            "features": FEATURES, "nf": NF, "seed": SEED,
            "n_train_items": len(tr), "n_val_items": len(va),
            "n_rows_train": int(sum(len(x) for x, _ in tr_p)),
            "n_rows_val": int(sum(len(x) for x, _ in va_p)),
            "model_selection": "train-only full-pool gate-cal listwise NLL (val split of train.bin items)",
            "n_gate_cal_items": len(gc_p),
            "mu": mu.tolist(), "sd": sd.tolist(),
            "mlp": {"hidden": 64, "params": n_mlp, "best_epoch": best_mlp["epoch"],
                    "val_nll": best_mlp["val_nll"], "val_top1": best_mlp["val_top1"],
                    "gc_nll": best_mlp["gc_nll"], "gc_top1": best_mlp["gc_top1"],
                    "gc_n_cov": best_mlp["gc_n_cov"]},
            "logistic": {"params": n_log, "best_epoch": best_log["epoch"],
                         "val_nll": best_log["val_nll"], "val_top1": best_log["val_top1"],
                         "gc_nll": best_log["gc_nll"], "gc_top1": best_log["gc_top1"],
                         "gc_n_cov": best_log["gc_n_cov"]},
            "trained_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "seconds": round(time.time() - t0, 1),
        },
        "mlp64": best_mlp["state"],
        "logistic": best_log["state"],
    }
    save_pt(payload, RERANKER_PATH)
    print(f"[ovr2] wrote {RERANKER_PATH} ({time.time()-t0:.1f}s)", flush=True)


def load_reranker():
    import torch
    p = torch_load(RERANKER_PATH)
    meta = p["meta"]
    models = {}
    for kind, key in (("mlp", "mlp64"), ("logistic", "logistic")):
        m = make_model(kind)
        m.load_state_dict(p[key])
        m.eval()
        models[kind] = m
    return p, meta, models


# ----------------------------------------------------------------- stage: feat-eval (suite v1, sharded)
def stage_feat_eval(args):
    import torch
    ART_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tasks, meta = load_frozen_tasks()
    sha_before = gs.sha256_file(gs.TASKS_PATH)
    ck_before = gs.sha256_file(gs.CHECKPOINT)
    open_tasks = [t for t in tasks if t["family"] == "cloze_open"]
    ci, cn = _parse_chunk(args.chunk)
    a = int(round(ci * len(open_tasks) / cn))
    b = int(round((ci + 1) * len(open_tasks) / cn))
    sub = open_tasks[a:b]
    items = []
    for t in sub:
        items.append({
            "mode": "open", "pid": gs.encode(t["prompt"]), "id": t["id"], "book": t["book"],
            "item_id": t["item_id"], "gold_span": gs.encode(t["answer"]),
            "answer": t["answer_text"], "n_tokens": t["answer_tokens"],
        })
    cortex, dev, ng_view, ret, ret_src, piece_base = build_model_ctx(args.device)
    piece = PieceV2()
    cfg = {"lm_top": LM_TOP, "seed1": SEED1_EVAL, "cont_top": CONT_TOP_EVAL,
           "stage2_top": STAGE2_TOP, "cont3_top": CONT3_TOP,
           "multi_cap_2": MULTI_CAP_2, "multi_cap_3": MULTI_CAP_3}
    open_res, lf = process_items_v2(cortex, ret, ret_src, ng_view, piece, items, dev, cfg,
                                    "eval_open", log=print)
    assert gs.sha256_file(gs.TASKS_PATH) == sha_before, "frozen task file changed!"
    assert gs.sha256_file(gs.CHECKPOINT) == ck_before, "checkpoint changed!"
    out = ART_DIR / f"{EVAL_SHARD_PREFIX}{ci}.pt"
    save_pt({
        "meta": {"tasks_sha256": sha_before, "cortex_sha256": ck_before, "shard": ci,
                 "n_chunks": cn, "lo": a, "hi": b, "n_open": len(open_res),
                 "constants": cfg, "seconds": round(time.time() - t0, 1)},
        "open": open_res,
        "h_last": lf["h_last"].astype(np.float32),
        "item_ids": [t["id"] for t in sub],
    }, out)
    cov = sum(it["gold_covered"] for it in open_res)
    first = sum(it["gold_first_covered"] for it in open_res)
    multi = [it for it in open_res if it["gold_n_tokens"] > 1]
    mcov = sum(it["gold_covered"] for it in multi)
    print(f"[ovr2] eval shard {ci+1}/{cn}: open={len(open_res)} cov={cov}/{len(open_res)} "
          f"first={first} multi_span_cov={mcov}/{len(multi)} mean_cand={np.mean([it['n_candidates'] for it in open_res]):.1f} "
          f"({time.time()-t0:.1f}s)", flush=True)


def load_eval_open_items():
    files = sorted(ART_DIR.glob(f"{EVAL_SHARD_PREFIX}*.pt"))
    if not files:
        raise SystemExit("no eval shards found")
    open_items, h_last, item_ids = [], [], []
    for f in files:
        d = torch_load(f)
        open_items.extend(d["open"])
        h_last.append(d["h_last"])
        item_ids.extend(d["item_ids"])
    return open_items, np.concatenate(h_last, 0), item_ids, len(files)


# ----------------------------------------------------------------- stage: feat-eval-mc (suite v1)
def stage_feat_eval_mc(args):
    ART_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tasks, meta = load_frozen_tasks()
    sha_before = gs.sha256_file(gs.TASKS_PATH)
    ck_before = gs.sha256_file(gs.CHECKPOINT)
    mc_tasks = [t for t in tasks if t["family"] == "cloze_mc"]
    items = [{
        "mode": "mc", "pid": gs.encode(t["prompt"]), "id": t["id"], "book": t["book"],
        "item_id": t["item_id"], "cand_ids": [gs.encode(c) for c in t["candidates"]],
        "answer": t["answer_text"], "gold_idx": int(t["answer"]), "n_tokens": t["answer_tokens"],
    } for t in mc_tasks]
    cortex, dev, ng_view, ret, ret_src, piece_base = build_model_ctx(args.device)
    piece = PieceV2()
    mc_res, _lf = process_items_v2(cortex, ret, ret_src, ng_view, piece, items, dev,
                                   {"lm_top": LM_TOP}, "eval_mc", log=print)
    assert gs.sha256_file(gs.TASKS_PATH) == sha_before, "frozen task file changed!"
    assert gs.sha256_file(gs.CHECKPOINT) == ck_before, "checkpoint changed!"
    save_pt({"meta": {"tasks_sha256": sha_before, "cortex_sha256": ck_before,
                      "n_mc": len(mc_res), "seconds": round(time.time() - t0, 1)},
             "mc": mc_res}, MC_CACHE_PATH)
    print(f"[ovr2] wrote {MC_CACHE_PATH} mc={len(mc_res)} ({time.time()-t0:.1f}s)", flush=True)


# ----------------------------------------------------------------- stage: retrieval controls
def stage_retrieval_controls(args):
    import torch
    ART_DIR.mkdir(parents=True, exist_ok=True)
    open_items, h_last, item_ids, _ = load_eval_open_items()
    tasks = {t["id"]: t for t in load_frozen_tasks()[0]}
    books = sorted({t["book"] for t in tasks.values() if t["family"] == "cloze_open"})
    from live import EpisodicMemory
    dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    ep_path = ROOT / "cortex_v2" / "session" / "episodic_memory_gs_unseen.pt"
    mem = EpisodicMemory.load(str(ep_path), dev)
    smeta = json.loads((ep_path.with_suffix("")).with_suffix(".meta.json").read_text(encoding="utf-8"))
    docs = smeta["docs"]
    N = mem.keys.shape[0]
    vals = mem.vals.cpu().numpy().astype(np.int64)
    prev = np.zeros(N, dtype=np.int64)
    nxt2 = np.zeros(N, dtype=np.int64)
    nxt3 = np.zeros(N, dtype=np.int64)
    row_ranges = {}
    for d in docs:
        bid = int(d["bid"])
        text, _raw_ids = gs.load_book(bid)
        ids = np.asarray(gs.encode(re.sub(r"\s+", " ", text)), dtype=np.int64)
        nrow = int(d["rows"])
        rs = int(d["row_start"])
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
    src = ovr.KnnSource(vals, prev, nxt2, nxt3, V)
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
            else:
                lo_own, hi_own = row_ranges[book][0], row_ranges[book][1]
                s = (qi @ keys.T).float() / sdr_k
                s = s.clamp(0.0, 1.0)[0]
                s[lo_own:hi_own] = -2.0
                kk = min(K, len(s))
                v, j = torch.topk(s, kk)
                k_idx = j.cpu().numpy().astype(np.int64)
                sims = v.cpu().numpy().astype(np.float32)
            kst = ovr.knn_precompute(sims, k_idx, src)
            blocks.append(kst)
        out_blocks[cond] = blocks
        print(f"[ovr2] retrieval-controls {cond} done", flush=True)
    save_pt({
        "meta": {"source": "episodic_memory_gs_unseen.pt (frozen eval books; controls only)",
                 "episodic_rows": int(N), "K": K, "T": T, "books": books},
        "conditions": out_blocks,
    }, RET_CTRL_PATH)
    print(f"[ovr2] wrote {RET_CTRL_PATH}")


# ----------------------------------------------------------------- gate calibration data
def stage_gate_cal(args):
    """Full-pool eval-mode feature pass over train-only items (val split) for gate selection."""
    import torch
    ART_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    items, _ = load_train_items()
    val_items = sorted([it for it in items if _is_val_item(it["item_id"])],
                       key=lambda x: x["item_id"])[:GATE_CAL_N]
    ci, cn = _parse_chunk(args.chunk)
    a = int(round(ci * len(val_items) / cn))
    b = int(round((ci + 1) * len(val_items) / cn))
    sub = val_items[a:b]
    open_items = [{
        "mode": "open", "pid": it["pid"], "id": it["item_id"], "book": it.get("window"),
        "item_id": it["item_id"], "gold_span": it["aid"], "answer": it["answer"],
        "n_tokens": len(it["aid"]),
    } for it in sub]
    cortex, dev, ng_view, ret, ret_src, piece_base = build_model_ctx(args.device)
    piece = PieceV2()
    cfg = {"lm_top": LM_TOP, "seed1": SEED1_EVAL, "cont_top": CONT_TOP_EVAL,
           "stage2_top": STAGE2_TOP, "cont3_top": CONT3_TOP,
           "multi_cap_2": MULTI_CAP_2, "multi_cap_3": MULTI_CAP_3}
    res, _lf = process_items_v2(cortex, ret, ret_src, ng_view, piece, open_items, dev, cfg,
                                "eval_open", log=print)
    out = ART_DIR / f"{GATE_CAL_PREFIX}{ci}.pt"
    save_pt({"meta": {"shard": ci, "n_chunks": cn, "lo": a, "hi": b,
                      "seconds": round(time.time() - t0, 1)}, "open": res}, out)
    print(f"[ovr2] gate-cal shard {ci+1}/{cn}: n={len(res)} cov={sum(it['gold_covered'] for it in res)}/{len(res)} "
          f"({time.time()-t0:.1f}s)", flush=True)


def build_train_mc_like_items(val_items, ng_view, piece: PieceV2):
    """Train-only 4-option MC-like pools mirroring the frozen builder's distractor rules.

    Same construction as build_general_semantics.py applied to the train.bin 2048-token
    window each train item was mined from: content-word distractors (same word length +-1,
    same token count as gold, boundary exact, not in prompt); prefer words following the SAME
    left word elsewhere in the window, else random window vocab of the gold token length.
    """
    tok = gs.get_tokenizer()
    train = np.memmap(gs.TRAIN_BIN, dtype=np.uint16, mode="r")
    items = []
    for it in val_items:
        gold = tuple(int(x) for x in it["aid"])
        g = it["gold"]
        tl = len(gold)
        prompt = it["prompt"]
        prompt_words_list = gs.words_lower(prompt)
        prompt_words = set(prompt_words_list)
        cond = lambda w: (w != g and w.isascii() and w.isalpha() and w.islower()
                          and len(w) >= gs.MIN_WORD_LEN and w not in gs.STOP
                          and abs(len(w) - len(g)) <= 1 and w not in prompt_words)
        off = int(it.get("offset", 0))
        seg = np.asarray(train[off:off + 2048]).astype(np.int64)
        if len(seg) < 512:
            continue
        text = gs.decode(seg)
        # window left-frame index over words_lower(text)
        wseq = gs.words_lower(text)
        follow = {}
        for a, b in zip(wseq, wseq[1:]):
            follow.setdefault(a, set()).add(b)
        left = prompt_words_list[-1] if prompt_words_list else ""
        frame_pool = sorted(w for w in follow.get(left, ()) if cond(w))
        if len(frame_pool) >= 3:
            pool = frame_pool
        else:
            by_len = {}
            for w in sorted(set(wseq)):
                if not (w.isascii() and w.isalpha() and len(w) >= gs.MIN_WORD_LEN and w not in gs.STOP):
                    continue
                wl = len(tok.encode(" " + w, add_special_tokens=False).ids)
                if 1 <= wl <= gs.MAX_ANSWER_TOKENS:
                    by_len.setdefault(wl, []).append(w)
            pool = [w for w in by_len.get(tl, []) if cond(w)]
            if len(pool) < 6:
                continue
        rng = random.Random(f"mc:{it['item_id']}:{SEED}")
        distr, tried = [], set()
        for _ in range(160):
            if len(distr) == 3:
                break
            w = rng.choice(pool)
            if w in tried:
                continue
            tried.add(w)
            ids = tok.encode(" " + w, add_special_tokens=False).ids
            if len(ids) != tl:
                continue
            ok, _p, _a = gs.boundary_exact(prompt, " " + w)
            if not ok:
                continue
            sp = tuple(int(x) for x in ids)
            if not piece.is_valid_word_span(sp):
                continue
            distr.append(sp)
        if len(distr) < 3:
            continue
        opts = [gold] + distr
        order = list(range(4))
        rng.shuffle(order)
        opts = [opts[j] for j in order]
        gold_idx = order.index(0)
        item_id = f"mc:{it['item_id']}"
        items.append({
            "mode": "mc", "pid": it["pid"], "id": item_id, "book": it.get("window"),
            "item_id": it["item_id"], "cand_ids": [list(sp) for sp in opts],
            "answer": it["answer"], "gold_idx": gold_idx,
        })
    return items, len(val_items)


def stage_gate_mc(args):
    import torch
    ART_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    items, _ = load_train_items()
    val_items = sorted([it for it in items if _is_val_item(it["item_id"])],
                       key=lambda x: x["item_id"])[:GATE_CAL_N]
    cortex, dev, ng_view, ret, ret_src, piece_base = build_model_ctx(args.device)
    piece = PieceV2()
    mc_items, cand_pool_ids = build_train_mc_like_items(val_items, ng_view, piece)
    mc_res, _lf = process_items_v2(cortex, ret, ret_src, ng_view, piece, mc_items, dev,
                                   {"lm_top": LM_TOP}, "eval_mc", log=print)
    save_pt({"meta": {"source": "train.bin val items + train-window left-frame distractors (frozen builder rules)",
                      "n_mc": len(mc_res), "n_val_items": int(len(val_items)),
                      "seconds": round(time.time() - t0, 1)},
             "mc": mc_res}, GATE_MC_PATH)
    print(f"[ovr2] wrote {GATE_MC_PATH} mc={len(mc_res)} ({time.time()-t0:.1f}s)", flush=True)


# ----------------------------------------------------------------- gate features / selection
def softmax1(s):
    s = np.asarray(s, dtype=np.float64)
    z = s - s.max()
    e = np.exp(z)
    return e / max(e.sum(), 1e-300)


def gate_features(X, r_scores, cand_ids, piece: PieceV2):
    lm_s = X[:, FIDX["lm_total_logp"]].astype(np.float64)
    p = softmax1(lm_s)
    o = np.argsort(-lm_s, kind="stable")
    top1_prob = float(p[o[0]])
    margin = float(lm_s[o[0]] - lm_s[o[1]]) if len(o) > 1 else 0.0
    ent = float(-(p * np.log(np.maximum(p, 1e-300))).sum() / max(math.log(len(p)), 1e-9))
    n = len(cand_ids)
    n_valid = 0
    for c in cand_ids:
        sp = tuple(int(x) for x in np.asarray(c).tolist() if x >= 0)
        n_valid += int(piece.is_valid_word_span(sp))
    sp1 = tuple(int(x) for x in np.asarray(cand_ids[o[0]]).tolist() if x >= 0)
    top1_valid = int(piece.is_valid_word_span(sp1))
    rp = softmax1(r_scores)
    ro = np.argsort(-np.asarray(r_scores), kind="stable")
    rr_top1 = float(rp[ro[0]])
    rr_margin = float(r_scores[ro[0]] - r_scores[ro[1]]) if len(ro) > 1 else 0.0
    return {
        "n_candidates": int(n), "log_n_candidates": float(math.log(max(n, 1))),
        "frac_type_valid": float(n_valid / max(n, 1)),
        "any_type_valid": int(n_valid > 0), "top1_type_valid": int(top1_valid),
        "lm_pool_top1_prob": top1_prob, "lm_pool_margin": margin, "lm_pool_entropy": ent,
        "reranker_top1_prob": rr_top1, "reranker_margin": rr_margin,
    }


def gate_decision(gf: dict, params: dict) -> int:
    if params.get("require_type_valid", 1) and int(gf["any_type_valid"]) != 1:
        return 0
    if float(gf["frac_type_valid"]) >= float(params.get("tau_frac", 1.0)):
        return 0
    if float(gf["lm_pool_top1_prob"]) >= float(params["tau_conf"]):
        return 0
    if int(gf["n_candidates"]) < int(params["tau_min_pool"]):
        return 0
    return 1


def model_scores(model, X, mu, sd):
    import torch
    Xs = standardize(X, mu, sd)
    with torch.no_grad():
        s = model(torch.from_numpy(Xs)).numpy().astype(np.float64)
    return s


def stage_gate(args):
    """Select gate thresholds on train-only items (full-pool train-val + train MC-like)."""
    t0 = time.time()
    files = sorted(ART_DIR.glob(f"{GATE_CAL_PREFIX}*.pt"))
    if not files:
        raise SystemExit("no gate-cal shards found")
    open_items = []
    for f in files:
        open_items.extend(torch_load(f)["open"])
    mc_cache = torch_load(GATE_MC_PATH)
    mc_items = mc_cache["mc"]
    p, rmeta, models = load_reranker()
    mu = np.asarray(rmeta["mu"], dtype=np.float32)
    sd = np.asarray(rmeta["sd"], dtype=np.float32)
    piece = PieceV2()
    # open calibration targets: span-exact top-1 and NLL fallback; LM argmax fallback
    def prep_open(items):
        rows = []
        for it in items:
            X = it["features"].astype(np.float32)
            s = model_scores(models["mlp"], X, mu, sd)
            rpred = int(np.argmax(s))
            lm_s = X[:, FIDX["lm_total_logp"]].astype(np.float64)
            lpred = int(np.argmax(lm_s))
            gold_span = tuple(int(x) for x in it["gold_span"])
            gi = int(it["gold_idx"])
            n_tok = int(it["gold_n_tokens"])
            sp = softmax1(s)
            nll_re = float(-math.log(max(sp[gi], 1e-300)) / n_tok) if gi >= 0 else 8.0
            rer_correct = int(gi >= 0 and tuple(int(x) for x in it["cand_ids"][rpred].tolist() if x >= 0) == gold_span)
            lm_correct = int(gi >= 0 and lpred == gi)
            gf = gate_features(X, s, it["cand_ids"], piece)
            rows.append({"id": it["id"], "gf": gf, "rer_correct": rer_correct,
                         "lm_correct": lm_correct, "nll_re": nll_re,
                         "n_tokens": n_tok, "gi": gi, "sp": sp})
        return rows

    def prep_mc(items):
        rows = []
        for it in items:
            X = it["features"].astype(np.float32)
            s = model_scores(models["mlp"], X, mu, sd)
            rpred = int(np.argmax(s))
            lm_s = X[:, FIDX["lm_total_logp"]].astype(np.float64)
            lpred = int(np.argmax(lm_s))
            gold = int(it["gold_idx"])
            gf = gate_features(X, s, it["cand_ids"], piece)
            rows.append({"gf": gf, "rer_correct": int(rpred == gold),
                         "lm_correct": int(lpred == gold), "gold": gold})
        return rows

    open_rows = prep_open(open_items)
    mc_rows = prep_mc(mc_items)
    n_open = len(open_rows)
    n_mc = len(mc_rows)
    rerank_open_k = sum(r["rer_correct"] for r in open_rows)
    lm_mc_k = sum(r["lm_correct"] for r in mc_rows)
    lm_open_k = sum(r["lm_correct"] for r in open_rows)
    rerank_mc_k = sum(r["rer_correct"] for r in mc_rows)
    print(f"[ovr2] gate-cal n_open={n_open} reranker_open={rerank_open_k} lm_open={lm_open_k} | "
          f"n_mc={n_mc} reranker_mc={rerank_mc_k} lm_mc={lm_mc_k}", flush=True)
    grid_conf = [round(0.10 + 0.05 * i, 2) for i in range(18)]  # 0.10 .. 0.95
    grid_pool = [2, 4, 6, 8, 16, 32, 64, 128]
    grid_frac = [0.80, 0.85, 0.90, 0.95, 0.99, 1.0]
    results = []
    for tau_conf in grid_conf:
        for tau_pool in grid_pool:
            for tau_frac in grid_frac:
                params = {"tau_conf": tau_conf, "tau_min_pool": tau_pool,
                          "tau_frac": tau_frac, "require_type_valid": 1}
                open_ok = sum((r["rer_correct"] if gate_decision(r["gf"], params) else r["lm_correct"])
                              for r in open_rows)
                mc_ok = sum((r["rer_correct"] if gate_decision(r["gf"], params) else r["lm_correct"])
                            for r in mc_rows)
                n_rerank_open = sum(gate_decision(r["gf"], params) for r in open_rows)
                n_rerank_mc = sum(gate_decision(r["gf"], params) for r in mc_rows)
                results.append({
                    "tau_conf": tau_conf, "tau_min_pool": tau_pool, "tau_frac": tau_frac,
                    "open_k": int(open_ok), "open_acc": open_ok / max(n_open, 1),
                    "mc_k": int(mc_ok), "mc_acc": mc_ok / max(n_mc, 1),
                    "n_rerank_open": int(n_rerank_open), "n_rerank_mc": int(n_rerank_mc),
                    "open_no_loss": int(open_ok >= rerank_open_k),
                    "mc_no_loss": int(mc_ok >= lm_mc_k),
                })
    adm = [r for r in results if r["mc_no_loss"] and r["open_no_loss"]]
    if not adm:
        adm = results
    # preregistered selection: maximize train open-val accuracy, then MC accuracy,
    # then open rerank coverage, then smaller tau_min_pool, larger tau_conf, smaller tau_frac
    best = sorted(adm, key=lambda r: (-r["open_acc"], -r["mc_acc"], -r["n_rerank_open"],
                                      r["tau_min_pool"], -r["tau_conf"], r["tau_frac"]))[0]
    params = {"tau_conf": best["tau_conf"], "tau_min_pool": best["tau_min_pool"],
              "tau_frac": best["tau_frac"], "require_type_valid": 1}
    payload = {
        "meta": {"features": GATE_FEATURES, "seed": SEED,
                 "selection_set": "train.bin val-split items only (gate-cal) + train-only 4-option MC-like pools (frozen builder distractor rules)",
                 "n_open_cal": n_open, "n_mc_cal": n_mc,
                 "ungated": {"reranker_open_k": int(rerank_open_k), "lm_open_k": int(lm_open_k),
                             "reranker_mc_k": int(rerank_mc_k), "lm_mc_k": int(lm_mc_k)},
                 "selected": params, "selected_train_metrics": best,
                 "admissible_count": len(adm), "grid_conf": grid_conf, "grid_pool": grid_pool,
                 "grid_frac": grid_frac,
                 "selected_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                 "seconds": round(time.time() - t0, 1)},
        "params": params,
        "grid_results": results,
    }
    save_pt(payload, GATE_PATH)
    print(f"[ovr2] gate selected {params} train open {best['open_k']}/{n_open} "
          f"(ungated reranker {rerank_open_k}) MC-like {best['mc_k']}/{n_mc} (LM {lm_mc_k}) "
          f"rerank_open={best['n_rerank_open']}/{n_open} rerank_mc={best['n_rerank_mc']}/{n_mc}",
          flush=True)


def load_gate():
    p = torch_load(GATE_PATH)
    return p["params"], p["meta"]


# ----------------------------------------------------------------- evaluation helpers
def get_base_refs(suite="v1"):
    if suite == "v1":
        frozen = json.loads(gs.RESULTS_PATH.read_text(encoding="utf-8"))
        blo = frozen["baselines"]["cloze_open"]["baselines"]
        bmc = frozen["baselines"]["cloze_mc"]["baselines"]
    else:
        frozen = json.loads(ovr.V2_RESULTS_PATH.read_text(encoding="utf-8"))
        blo = frozen["baselines"]["cloze_open"]["baselines"]
        bmc = frozen["baselines"]["cloze_mc"]["baselines"]
    base_rows = {}
    for r in blo["base_lm"]["rows"]:
        rr = dict(r)
        rr["span_exact"] = int(rr.get("correct") or 0)
        base_rows[r["id"]] = rr
    base_mc_rows = {r["id"]: r for r in bmc["base_lm"]["rows"]}
    return blo, bmc, base_rows, base_mc_rows


def row_nll_terms(nll, n_tok, base_nll):
    mix = -math.log(0.5 * math.exp(-nll * n_tok)
                    + 0.5 * math.exp(-base_nll * n_tok)) / n_tok
    return mix


def evaluate_open_condition(items, model, mu, sd, piece: PieceV2, base_rows_by_id,
                            gate_params, knn_blocks=None):
    """Score open items with optional kNN feature swap; apply gate fallback to LM argmax."""
    rows = []
    for idx, it in enumerate(items):
        X = it["features"].astype(np.float32)
        if knn_blocks is not None:
            X = X.copy()
            kst = dict(knn_blocks[idx])
            t = it.get("_task")
            if t is None:
                t = next(tt for tt in items_task_cache(it))
            pid = gs.encode(t["prompt"])
            ovr.make_knn_stats_with_frame(kst, pid)
            for ci in range(len(it["cand_ids"])):
                sp = tuple(int(x) for x in it["cand_ids"][ci].tolist() if x >= 0)
                vals = ovr.knn_features_for_span(kst, sp)
                for j, nm in enumerate(KNN_FEATURE_NAMES):
                    X[ci, FIDX[nm]] = vals[j]
        s = model_scores(model, X, mu, sd)
        sp = softmax1(s)
        best = int(np.argmax(s))
        pred_span = tuple(int(x) for x in it["cand_ids"][best].tolist() if x >= 0)
        gold_span = tuple(int(x) for x in it["gold_span"])
        gi = int(it["gold_idx"])
        n_tok = int(it["gold_n_tokens"])
        br = base_rows_by_id[it["id"]]
        base_nll = float(br["nll_per_token"])
        rer_exact = int(gi >= 0 and pred_span == gold_span)
        rer_first = int(pred_span[0] == gold_span[0])
        nll_re = float(-math.log(max(sp[gi], 1e-300)) / n_tok) if gi >= 0 else base_nll
        gf = gate_features(X, s, it["cand_ids"], piece)
        dec = gate_decision(gf, gate_params)
        if dec:
            exact, first, nll = rer_exact, rer_first, nll_re
            src = "reranker"
        else:
            exact = int(br.get("span_exact", br.get("correct", 0)))
            first = int(br.get("first_token_top1", 0))
            nll = base_nll
            src = "lm_argmax_fallback"
        rows.append({
            "id": it["id"], "book": it["book"], "gold_answer": it["gold_answer"],
            "pred_span": list(pred_span), "gold_span": list(gold_span),
            "span_exact": int(exact), "first_token_top1": int(first),
            "nll_per_token": nll, "nll_token_fallback": nll,
            "reranker_span_exact": rer_exact, "reranker_first_token_top1": rer_first,
            "reranker_nll_per_token": nll_re, "gate_rerank": int(dec), "gate_source": src,
            "covered": int(gi >= 0), "n_tokens": n_tok, "gold_idx": gi,
            "n_candidates": len(it["cand_ids"]), "gate_features": gf,
            "base_nll_per_token": base_nll,
            "nll_token_mix50": row_nll_terms(nll, n_tok, base_nll),
        })
    return rows


def items_task_cache(it):
    # helper for controls: task lookup attached before call
    return [it["_task"]]


def score_open_base_within_cands(items, piece: PieceV2, base_rows_by_id):
    rows = []
    for it in items:
        X = it["features"].astype(np.float32)
        s = X[:, FIDX["lm_total_logp"]].astype(np.float64)
        sp = softmax1(s)
        best = int(np.argmax(s))
        pred = tuple(int(x) for x in it["cand_ids"][best].tolist() if x >= 0)
        gold = tuple(int(x) for x in it["gold_span"])
        gi = int(it["gold_idx"])
        n_tok = int(it["gold_n_tokens"])
        br = base_rows_by_id[it["id"]]
        base_nll = float(br["nll_per_token"])
        nll = float(-math.log(max(sp[gi], 1e-300)) / n_tok) if gi >= 0 else base_nll
        rows.append({
            "id": it["id"], "book": it["book"], "gold_answer": it["gold_answer"],
            "pred_span": list(pred), "span_exact": int(gi >= 0 and pred == gold),
            "first_token_top1": int(pred[0] == gold[0]),
            "nll_per_token": nll, "nll_token_fallback": nll, "covered": int(gi >= 0),
            "n_tokens": n_tok, "n_candidates": len(it["cand_ids"]), "gold_idx": gi,
            "base_nll_per_token": base_nll,
            "nll_token_mix50": row_nll_terms(nll, n_tok, base_nll),
        })
    return rows


def evaluate_mc_condition(mc_items, model, mu, sd, piece: PieceV2, base_mc_rows, gate_params):
    rows = []
    for it in mc_items:
        X = it["features"].astype(np.float32)
        s = model_scores(model, X, mu, sd)
        rpred = int(np.argmax(s))
        lm_s = X[:, FIDX["lm_total_logp"]].astype(np.float64)
        lpred = int(np.argmax(lm_s))
        gf = gate_features(X, s, it["cand_ids"], piece)
        dec = gate_decision(gf, gate_params)
        pred = rpred if dec else lpred
        gold = int(it["gold_idx"])
        br = base_mc_rows[it["id"]]
        rows.append({
            "id": it["id"], "book": it["book"], "pred": pred, "gold": gold,
            "reranker_pred": rpred, "lm_pred": lpred, "gate_rerank": int(dec),
            "correct": int(pred == gold), "reranker_correct": int(rpred == gold),
            "lm_correct": int(lpred == gold), "base_correct": int(br["correct"]),
            "gate_features": gf,
        })
    return rows


def summarize_rows(rows, base_rows_by_id, acc_field="span_exact", nll_field="nll_token_fallback"):
    n = len(rows)
    k = sum(int(r[acc_field]) for r in rows)
    kf = sum(int(r["first_token_top1"]) for r in rows)
    nll_vals = [r[nll_field] for r in rows if r.get(nll_field) is not None]
    cov = float(np.mean([r["covered"] for r in rows])) if rows else 0.0
    mix_nll = [r["nll_token_mix50"] for r in rows if r.get("nll_token_mix50") is not None]
    out = {
        "n": n, "k": k, "acc": round(k / n, 4) if n else 0.0,
        "acc_wilson": gs.wilson(k, n),
        "first_token_k": kf, "first_token_acc": round(kf / n, 4) if n else 0.0,
        "first_token_wilson": gs.wilson(kf, n),
        "coverage_span": round(cov, 4),
        "nll_per_token_mean": round(float(np.mean(nll_vals)), 4) if nll_vals else None,
        "nll_per_token_mix50_mean": round(float(np.mean(mix_nll)), 4) if mix_nll else None,
        "mde_pp_approx": gs.mde_pp(k / n if n else 0.0, n),
    }
    b = base_rows_by_id
    up = dn = 0
    paired, nll_d = [], []
    gate_rerank_k = sum(int(r.get("gate_rerank", 0)) for r in rows)
    out["gate_rerank_items"] = gate_rerank_k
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
            nll_d.append(float(r[nll_field]) - float(br["nll_per_token"]))
    out["flips_up"] = up
    out["flips_down"] = dn
    out["mcnemar_p"] = round(gs.mcnemar_exact(up, dn), 4)
    if paired:
        boot = gs.book_bootstrap_paired(paired, b, field=acc_field)
        if boot:
            out["pair_diff_ci"] = boot.get("paired_diff_ci")
            out["macro_ci"] = boot.get("macro_ci")
            out["nll_delta_vs_base"] = round(float(np.mean(nll_d)), 4) if nll_d else None
            out["nll_delta_ci"] = ovr.book_boot_nll(rows, b, nll_field)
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
        v.pop("nll", None)
        v.pop("base_nll", None)
    out["per_book"] = by_book
    return out


def compare_conditions(rows_a, rows_b, acc_field="span_exact", nll_field="nll_token_fallback",
                       n_boot=2000, seed=1234):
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
    # paired acc diff book-bootstrap CI
    acc_pairs = {}
    for r in rows_a:
        br = bmap.get(r["id"])
        if br is None:
            continue
        acc_pairs.setdefault(str(r["book"]), []).append(float(r[acc_field]) - float(br[acc_field]))
    if acc_pairs:
        books = sorted(acc_pairs)
        rng = random.Random(seed)
        boots = []
        for _ in range(n_boot):
            s = [rng.choice(books) for _ in books]
            vals = [x for b in s for x in acc_pairs[b]]
            boots.append(float(np.mean(vals)))
        out["acc_diff_ci"] = [round(float(np.quantile(boots, 0.025)), 4),
                              round(float(np.quantile(boots, 0.975)), 4)]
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


def summarize_mc(rows, n_boot=2000, seed=1234):
    n = len(rows)
    k = sum(r["correct"] for r in rows)
    up = sum(1 for r in rows if r["correct"] > r["base_correct"])
    dn = sum(1 for r in rows if r["correct"] < r["base_correct"])
    base_k = sum(r["base_correct"] for r in rows)
    diff_items = k - base_k
    pairs = {}
    for r in rows:
        pairs.setdefault(str(r["book"]), []).append(float(r["correct"]) - float(r["base_correct"]))
    books = sorted(pairs)
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        s = [rng.choice(books) for _ in books]
        boots.append(sum(x for b in s for x in pairs[b]))
    ci_items = [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))]
    return {
        "n": n, "k": int(k), "acc": round(k / n, 4), "acc_wilson": gs.wilson(k, n),
        "base_k": int(base_k), "base_acc": round(base_k / n, 4),
        "diff_items": int(diff_items), "diff_pp": round(100.0 * diff_items / n, 2),
        "diff_items_ci": [round(ci_items[0], 2), round(ci_items[1], 2)],
        "flips_up": int(up), "flips_down": int(dn),
        "mcnemar_p": round(gs.mcnemar_exact(up, dn), 4),
        "gate_rerank_items": int(sum(r.get("gate_rerank", 0) for r in rows)),
        "reranker_ungated_k": int(sum(r["reranker_correct"] for r in rows)),
        "lm_fallback_k": int(sum(r["lm_correct"] for r in rows)),
    }


def oracle_and_splits(open_items, rows_by_id, base_rows_by_id):
    n = len(open_items)
    one = [it for it in open_items if int(it["gold_n_tokens"]) == 1]
    multi = [it for it in open_items if int(it["gold_n_tokens"]) > 1]
    src_cov = {tag: sum(int(it["source_cov"].get(tag, 0)) for it in open_items) for tag in SOURCE_TAGS}
    oracle = {
        "n": n,
        "span_exact_covered": sum(int(it["gold_covered"]) for it in open_items),
        "span_exact_ceiling_acc": round(sum(int(it["gold_covered"]) for it in open_items) / n, 4),
        "first_token_covered": sum(int(it["gold_first_covered"]) for it in open_items),
        "first_token_ceiling_acc": round(sum(int(it["gold_first_covered"]) for it in open_items) / n, 4),
        "mean_candidates": round(float(np.mean([it["n_candidates"] for it in open_items])), 1),
        "mean_multi_candidates": round(float(np.mean([it.get("n_multi", 0) for it in open_items])), 1),
        "one_token": {"n": len(one), "span_covered": sum(int(it["gold_covered"]) for it in one),
                      "first_covered": sum(int(it["gold_first_covered"]) for it in one)},
        "multi_token": {"n": len(multi), "span_covered": sum(int(it["gold_covered"]) for it in multi),
                        "first_covered": sum(int(it["gold_first_covered"]) for it in multi)},
        "source_span_coverage": src_cov,
    }

    def summ_slice(items_sub):
        if not items_sub:
            return {"n": 0}
        rs = [rows_by_id[it["id"]] for it in items_sub]
        k = sum(x["span_exact"] for x in rs)
        kf = sum(x["first_token_top1"] for x in rs)
        bk = sum(int(base_rows_by_id[it["id"]].get("span_exact", base_rows_by_id[it["id"]].get("correct", 0)))
                 for it in items_sub)
        up = sum(1 for it in items_sub if rows_by_id[it["id"]]["span_exact"]
                 > int(base_rows_by_id[it["id"]].get("span_exact", base_rows_by_id[it["id"]].get("correct", 0))))
        dn = sum(1 for it in items_sub if rows_by_id[it["id"]]["span_exact"]
                 < int(base_rows_by_id[it["id"]].get("span_exact", base_rows_by_id[it["id"]].get("correct", 0))))
        return {
            "n": len(rs), "rerank_span_k": k, "rerank_span_acc": round(k / len(rs), 4),
            "rerank_first_k": kf, "rerank_first_acc": round(kf / len(rs), 4),
            "base_span_k": bk, "base_span_acc": round(bk / len(rs), 4),
            "candidate_ceiling_k": sum(int(it["gold_covered"]) for it in items_sub),
            "gate_rerank_k": sum(int(x.get("gate_rerank", 0)) for x in rs),
            "mean_rerank_nll": round(float(np.mean([x["nll_token_fallback"] for x in rs])), 4),
            "mean_base_nll": round(float(np.mean([
                float(base_rows_by_id[it["id"]]["nll_per_token"]) for it in items_sub])), 4),
            "mcnemar_p": round(gs.mcnemar_exact(up, dn), 4),
        }

    splits = {"one_token": summ_slice(one), "multi_token": summ_slice(multi)}
    return oracle, splits


# ----------------------------------------------------------------- stage: eval (suite v1)
def stage_eval(args):
    import torch
    t0 = time.time()
    open_items, h_last, item_ids, n_shards = load_eval_open_items()
    mc_cache = torch_load(MC_CACHE_PATH)
    mc_items = mc_cache["mc"]
    p, rmeta, models = load_reranker()
    gate_params, gate_meta = load_gate()
    mu = np.asarray(rmeta["mu"], dtype=np.float32)
    sd = np.asarray(rmeta["sd"], dtype=np.float32)
    piece = PieceV2()
    tasks, tmeta = load_frozen_tasks()
    tasks_by_id = {t["id"]: t for t in tasks}
    sha_after = gs.sha256_file(gs.TASKS_PATH)
    ck_sha = gs.sha256_file(gs.CHECKPOINT)
    blo, bmc, base_rows_by_id, base_mc_rows = get_base_refs("v1")
    # attach task for kNN-swap frame stats
    for it in open_items:
        it["_task"] = tasks_by_id[it["id"]]
    # primary + logistic
    rows_rer = evaluate_open_condition(open_items, models["mlp"], mu, sd, piece,
                                       base_rows_by_id, gate_params)
    rows_log = evaluate_open_condition(open_items, models["logistic"], mu, sd, piece,
                                       base_rows_by_id, gate_params)
    all_rows = {"gate_reranker_mlp64": rows_rer, "gate_logistic": rows_log}
    conds = {"gate_reranker_mlp64": summarize_rows(rows_rer, base_rows_by_id),
             "gate_logistic": summarize_rows(rows_log, base_rows_by_id)}
    # ungated reranker for reporting
    ungated_gate = {"tau_conf": 2.0, "tau_min_pool": 0, "tau_frac": 2.0, "require_type_valid": 0}
    rows_ung = evaluate_open_condition(open_items, models["mlp"], mu, sd, piece,
                                       base_rows_by_id, ungated_gate)
    all_rows["ungated_reranker_mlp64"] = rows_ung
    conds["ungated_reranker_mlp64"] = summarize_rows(rows_ung, base_rows_by_id)
    rows_base_cand = score_open_base_within_cands(open_items, piece, base_rows_by_id)
    all_rows["base_lm_within_cands"] = rows_base_cand
    conds["base_lm_within_cands"] = summarize_rows(rows_base_cand, base_rows_by_id)
    # shuffled features control (with same gate)
    rng = random.Random(SEED + 101)
    sh_items = []
    for it in open_items:
        X = it["features"].astype(np.float32)
        perm = np.asarray(rng.sample(range(len(X)), len(X)), dtype=np.int64)
        sh = dict(it)
        sh["features"] = X[perm]
        sh_items.append(sh)
    rows_sh = evaluate_open_condition(sh_items, models["mlp"], mu, sd, piece,
                                      base_rows_by_id, gate_params)
    all_rows["shuffled_features_mlp"] = rows_sh
    conds["shuffled_features_mlp"] = summarize_rows(rows_sh, base_rows_by_id)
    # untrained null MLP
    torch.manual_seed(SEED + 202)
    null_model = make_model("mlp")
    null_model.eval()
    rows_null = evaluate_open_condition(open_items, null_model, mu, sd, piece,
                                        base_rows_by_id, gate_params)
    all_rows["null_untrained_mlp"] = rows_null
    conds["null_untrained_mlp"] = summarize_rows(rows_null, base_rows_by_id)
    # retrieval kNN-swap controls
    if RET_CTRL_PATH.exists():
        rc = torch_load(RET_CTRL_PATH)
        for cond_name in ("wrong_book", "lobo", "in_store"):
            blocks = rc["conditions"][cond_name]
            swap_items = []
            for it, kst in zip(open_items, blocks):
                X = it["features"].astype(np.float32).copy()
                kst = dict(kst)
                ovr.make_knn_stats_with_frame(kst, gs.encode(tasks_by_id[it["id"]]["prompt"]))
                for ci in range(len(it["cand_ids"])):
                    sp = tuple(int(x) for x in it["cand_ids"][ci].tolist() if x >= 0)
                    vals = ovr.knn_features_for_span(kst, sp)
                    for j, nm in enumerate(KNN_FEATURE_NAMES):
                        X[ci, FIDX[nm]] = vals[j]
                si = dict(it)
                si["features"] = X
                swap_items.append(si)
            rows_swap = evaluate_open_condition(swap_items, models["mlp"], mu, sd, piece,
                                                base_rows_by_id, gate_params)
            all_rows[f"knn_swap_{cond_name}"] = rows_swap
            conds[f"knn_swap_{cond_name}"] = summarize_rows(rows_swap, base_rows_by_id)
    # oracle / splits
    rows_by_id = {r["id"]: r for r in rows_rer}
    oracle, splits = oracle_and_splits(open_items, rows_by_id, base_rows_by_id)
    # train-frequency quartile splits
    train = np.memmap(gs.TRAIN_BIN, dtype=np.uint16, mode="r")
    counts = np.zeros(V, dtype=np.int64)
    for st in range(0, len(train), 5_000_000):
        seg = np.asarray(train[st:st + 5_000_000])
        counts += np.bincount(seg.astype(np.int64), minlength=V)
    freqs = sorted(int(it["freq_first_tok"]) for it in open_items)
    qs = [freqs[int(len(freqs) * q)] for q in (0.25, 0.5, 0.75)]

    def qidx(f):
        return 0 if f <= qs[0] else 1 if f <= qs[1] else 2 if f <= qs[2] else 3

    qsplits = {"1": [], "2": [], "3": [], "4": []}
    for it in open_items:
        qsplits[str(qidx(int(it["freq_first_tok"])) + 1)].append(it)

    def summ_q(items_sub):
        if not items_sub:
            return {"n": 0}
        k = sum(rows_by_id[it["id"]]["span_exact"] for it in items_sub)
        bk = sum(int(base_rows_by_id[it["id"]].get("span_exact", 0)) for it in items_sub)
        return {"n": len(items_sub), "rerank_span_k": k,
                "rerank_span_acc": round(k / len(items_sub), 4),
                "base_span_k": bk, "base_span_acc": round(bk / len(items_sub), 4),
                "candidate_ceiling_k": sum(int(it["gold_covered"]) for it in items_sub),
                "gate_rerank_k": sum(int(rows_by_id[it["id"]].get("gate_rerank", 0)) for it in items_sub)}

    splits["freq_quartile_thresholds"] = qs
    splits["freq_quartile"] = {k: summ_q(v) for k, v in qsplits.items()}
    # ---- MC secondary with gate
    rows_mc = evaluate_mc_condition(mc_items, models["mlp"], mu, sd, piece, base_mc_rows, gate_params)
    rows_mc_log = evaluate_mc_condition(mc_items, models["logistic"], mu, sd, piece,
                                        base_mc_rows, gate_params)
    rows_mc_ung = evaluate_mc_condition(mc_items, models["mlp"], mu, sd, piece, base_mc_rows, ungated_gate)
    mc_res = {
        "base_lm_frozen": {k: v for k, v in bmc["base_lm"].items() if k != "rows"},
        "gate_reranker_mlp64": summarize_mc(rows_mc),
        "gate_logistic": summarize_mc(rows_mc_log),
        "ungated_reranker_mlp64": summarize_mc(rows_mc_ung),
    }
    # ---- controls pairwise on open
    vs_controls = {}
    for cname in ("shuffled_features_mlp", "null_untrained_mlp",
                  "knn_swap_wrong_book", "knn_swap_lobo", "knn_swap_in_store"):
        if cname in all_rows:
            vs_controls[cname] = compare_conditions(rows_rer, all_rows[cname])
    # ---- verdict per preregistered bar
    s_rer = conds["gate_reranker_mlp64"]
    base_acc = float(blo["base_lm"]["acc"])
    base_nll = float(blo["base_lm"]["nll_per_token_mean"])
    top1_gain = s_rer["acc"] - base_acc
    nll_gain = base_nll - float(s_rer["nll_per_token_mean"]) if s_rer["nll_per_token_mean"] is not None else None
    ci_top1 = s_rer.get("pair_diff_ci")
    ci_nll = s_rer.get("nll_delta_ci")
    top1_sig = bool(ci_top1 and ci_top1[0] > 0)
    nll_sig = bool(ci_nll and ci_nll[1] < 0)
    content_specific = bool(
        s_rer["acc"] > conds["shuffled_features_mlp"]["acc"]
        and s_rer["acc"] > conds["null_untrained_mlp"]["acc"]
        and s_rer["acc"] > conds.get("knn_swap_wrong_book", {}).get("acc", 0.0)
    )
    wb = vs_controls.get("knn_swap_wrong_book", {})
    mc_sum = mc_res["gate_reranker_mlp64"]
    mc_ci = mc_sum["diff_items_ci"]
    mc_no_reg = bool(mc_ci[0] >= -1.0 or mc_sum["mcnemar_p"] >= 0.05)
    retention_delta = 0.0
    retention_pass = bool(retention_delta <= 0.02)
    bar_a = top1_sig
    bar_b = nll_sig
    bar_c = content_specific
    bar_d = mc_no_reg
    bar_e = retention_pass
    bar_met = bool(bar_a and bar_b and bar_c and bar_d and bar_e)
    verdict = {
        "bar_met": bar_met,
        "bar": {
            "a_top1_ci_lower_gt_0": bar_a,
            "b_nll_ci_upper_lt_0": bar_b,
            "c_content_specific_beats_controls": bar_c,
            "d_no_mc_regression": bar_d,
            "e_retention_delta_le_0p02": bar_e,
        },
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
        "mc_no_regression": mc_no_reg,
        "mc_diff_items": mc_sum["diff_items"],
        "mc_diff_items_ci": mc_ci,
        "mc_mcnemar_p": mc_sum["mcnemar_p"],
        "retention_delta_val_nll": retention_delta,
        "retention_by_construction": True,
        "cortex_checkpoint_sha256": ck_sha,
        "caveats": [
            "gate thresholds selected on train.bin val-split items + train-only 4-option MC-like pools only",
            "untrained v2 replication runs only if bar_met on frozen v1",
            "in-store/wrong-book/LOBO kNN swaps use the frozen eval-book episodic store (controls only)",
        ],
        "note": "honest negative acceptable; v2 replication only if bar_met",
    }
    payload = {
        "meta": {
            "suite": "general_semantics_v1", "card": "t_88f1a7e8", "version": "v2",
            "tasks_sha256": sha_after, "tasks_unchanged": sha_after == tmeta.get("tasks_sha256"),
            "cortex_sha256": ck_sha, "cortex_unchanged": True,
            "features": FEATURES, "nf": NF, "gate_features": GATE_FEATURES,
            "reranker": {
                "mlp64_params": rmeta["mlp"]["params"], "logistic_params": rmeta["logistic"]["params"],
                "n_train_items": rmeta["n_train_items"], "n_val_items": rmeta["n_val_items"],
                "cortex_frozen": True, "deterministic": True,
            },
            "gate": {"params": gate_params, "selection_meta": gate_meta},
            "candidate_constants": {
                "LM_TOP": LM_TOP, "LM_TOP_TRAIN": LM_TOP_TRAIN, "SEED1_EVAL": SEED1_EVAL,
                "SEED1_TRAIN": SEED1_TRAIN, "CONT_TOP_EVAL": CONT_TOP_EVAL,
                "CONT_TOP_TRAIN": CONT_TOP_TRAIN, "STAGE2_TOP": STAGE2_TOP,
                "CONT3_TOP": CONT3_TOP, "MULTI_CAP_2": MULTI_CAP_2, "MULTI_CAP_3": MULTI_CAP_3,
                "KNN_K": KNN_K, "KNN_TEMP": KNN_TEMP, "TRAIN_ITEMS_N": TRAIN_ITEMS_N,
            },
            "eval_shards": n_shards,
            "eval_seconds": round(time.time() - t0, 1),
            "built_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
        "frozen_baseline_reference": {
            "cloze_open": {k: {kk: vv for kk, vv in v.items() if kk != "rows"} for k, v in blo.items()},
            "cloze_mc": {k: {kk: vv for kk, vv in v.items() if kk != "rows"} for k, v in bmc.items()},
        },
        "open_conditions": conds,
        "open_oracle_ceiling": oracle,
        "open_splits": splits,
        "mc_conditions": mc_res,
        "verdict": verdict,
        "rows": all_rows,
        "mc_rows": {"gate_reranker_mlp64": rows_mc, "ungated_reranker_mlp64": rows_mc_ung},
    }
    OUT_PATH.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"[ovr2] wrote {OUT_PATH} ({time.time()-t0:.1f}s)")
    print(f"[ovr2] verdict: {json.dumps({k: v for k, v in verdict.items() if k not in ('note', 'caveats')})}")
    for k in ("gate_reranker_mlp64", "ungated_reranker_mlp64", "gate_logistic",
              "base_lm_within_cands", "shuffled_features_mlp", "null_untrained_mlp"):
        s = conds[k]
        print(f"[ovr2] {k}: span {s['k']}/{s['n']} ({s['acc']}) first {s['first_token_k']} "
              f"nll {s['nll_per_token_mean']} cov {s['coverage_span']} gate_rerank {s['gate_rerank_items']}")
    for k in ("knn_swap_wrong_book", "knn_swap_lobo", "knn_swap_in_store"):
        if k in conds:
            s = conds[k]
            print(f"[ovr2] {k}: span {s['k']}/{s['n']} ({s['acc']}) nll {s['nll_per_token_mean']} "
                  f"gate_rerank {s['gate_rerank_items']}")
    print(f"[ovr2] MC gate: {mc_res['gate_reranker_mlp64']}")
    print(f"[ovr2] oracle: {json.dumps(oracle)}")


# ----------------------------------------------------------------- stage: feat-eval-v2 / eval-v2
def stage_feat_eval_v2(args):
    import torch
    ART_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tasks, meta = load_frozen_tasks_v2()
    sha_before = gs.sha256_file(ovr.V2_TASKS_PATH)
    ck_before = gs.sha256_file(gs.CHECKPOINT)
    open_tasks = [t for t in tasks if t["family"] == "cloze_open"]
    mc_tasks = [t for t in tasks if t["family"] == "cloze_mc"]
    ci, cn = _parse_chunk(args.chunk)
    a = int(round(ci * len(open_tasks) / cn))
    b = int(round((ci + 1) * len(open_tasks) / cn))
    open_ts = open_tasks[a:b]
    open_items = [{
        "mode": "open", "pid": gs.encode(t["prompt"]), "id": t["id"], "book": t["book"],
        "item_id": t["item_id"], "gold_span": gs.encode(t["answer"]),
        "answer": t["answer_text"], "n_tokens": t["answer_tokens"],
    } for t in open_ts]
    cortex, dev, ng_view, ret, ret_src, piece_base = build_model_ctx(args.device)
    piece = PieceV2()
    cfg = {"lm_top": LM_TOP, "seed1": SEED1_EVAL, "cont_top": CONT_TOP_EVAL,
           "stage2_top": STAGE2_TOP, "cont3_top": CONT3_TOP,
           "multi_cap_2": MULTI_CAP_2, "multi_cap_3": MULTI_CAP_3}
    open_res, lf = process_items_v2(cortex, ret, ret_src, ng_view, piece, open_items, dev, cfg,
                                    "eval_open", log=print)
    assert gs.sha256_file(ovr.V2_TASKS_PATH) == sha_before, "frozen v2 task file changed!"
    assert gs.sha256_file(gs.CHECKPOINT) == ck_before, "checkpoint changed!"
    out = ART_DIR / f"{V2_SHARD_PREFIX}{ci}.pt"
    save_pt({"meta": {"suite": "general_semantics_v2", "tasks_sha256": sha_before,
                      "cortex_sha256": ck_before, "shard": ci, "n_chunks": cn,
                      "lo": a, "hi": b, "n_open": len(open_res),
                      "seconds": round(time.time() - t0, 1)},
             "open": open_res}, out)
    cov = sum(it["gold_covered"] for it in open_res)
    multi = [it for it in open_res if it["gold_n_tokens"] > 1]
    print(f"[ovr2] v2 shard {ci+1}/{cn}: open={len(open_res)} cov={cov}/{len(open_res)} "
          f"multi_cov={sum(it['gold_covered'] for it in multi)}/{len(multi)} ({time.time()-t0:.1f}s)",
          flush=True)


def stage_feat_eval_mc_v2(args):
    import torch
    ART_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tasks, meta = load_frozen_tasks_v2()
    sha_before = gs.sha256_file(ovr.V2_TASKS_PATH)
    ck_before = gs.sha256_file(gs.CHECKPOINT)
    mc_tasks = [t for t in tasks if t["family"] == "cloze_mc"]
    items = [{
        "mode": "mc", "pid": gs.encode(t["prompt"]), "id": t["id"], "book": t["book"],
        "item_id": t["item_id"], "cand_ids": [gs.encode(c) for c in t["candidates"]],
        "answer": t["answer_text"], "gold_idx": int(t["answer"]), "n_tokens": t["answer_tokens"],
    } for t in mc_tasks]
    cortex, dev, ng_view, ret, ret_src, piece_base = build_model_ctx(args.device)
    piece = PieceV2()
    mc_res, _lf = process_items_v2(cortex, ret, ret_src, ng_view, piece, items, dev,
                                   {"lm_top": LM_TOP}, "eval_mc", log=print)
    assert gs.sha256_file(ovr.V2_TASKS_PATH) == sha_before, "frozen v2 task file changed!"
    assert gs.sha256_file(gs.CHECKPOINT) == ck_before, "checkpoint changed!"
    save_pt({"meta": {"suite": "general_semantics_v2", "tasks_sha256": sha_before,
                      "cortex_sha256": ck_before, "n_mc": len(mc_res),
                      "seconds": round(time.time() - t0, 1)}, "mc": mc_res}, ART_DIR / "v2_mc.pt")
    print(f"[ovr2] wrote v2 MC cache mc={len(mc_res)} ({time.time()-t0:.1f}s)", flush=True)


def stage_eval_v2(args):
    import torch
    t0 = time.time()
    tasks, tmeta = load_frozen_tasks_v2()
    sha_after = gs.sha256_file(ovr.V2_TASKS_PATH)
    ck_sha = gs.sha256_file(gs.CHECKPOINT)
    files = sorted(ART_DIR.glob(f"{V2_SHARD_PREFIX}*.pt"))
    if not files:
        raise SystemExit("no v2 shards found")
    open_items = []
    for f in files:
        open_items.extend(torch_load(f)["open"])
    mc_items = torch_load(ART_DIR / "v2_mc.pt")["mc"]
    p, rmeta, models = load_reranker()
    gate_params, gate_meta = load_gate()
    mu = np.asarray(rmeta["mu"], dtype=np.float32)
    sd = np.asarray(rmeta["sd"], dtype=np.float32)
    piece = PieceV2()
    blo, bmc, base_rows_by_id, base_mc_rows = get_base_refs("v2")
    rows_rer = evaluate_open_condition(open_items, models["mlp"], mu, sd, piece,
                                       base_rows_by_id, gate_params)
    ungated_gate = {"tau_conf": 2.0, "tau_min_pool": 0, "tau_frac": 2.0, "require_type_valid": 0}
    rows_ung = evaluate_open_condition(open_items, models["mlp"], mu, sd, piece,
                                       base_rows_by_id, ungated_gate)
    conds = {"gate_reranker_mlp64": summarize_rows(rows_rer, base_rows_by_id),
             "ungated_reranker_mlp64": summarize_rows(rows_ung, base_rows_by_id)}
    rng = random.Random(SEED + 101)
    sh_items = []
    for it in open_items:
        X = it["features"].astype(np.float32)
        perm = np.asarray(rng.sample(range(len(X)), len(X)), dtype=np.int64)
        si = dict(it)
        si["features"] = X[perm]
        sh_items.append(si)
    rows_sh = evaluate_open_condition(sh_items, models["mlp"], mu, sd, piece,
                                      base_rows_by_id, gate_params)
    conds["shuffled_features_mlp"] = summarize_rows(rows_sh, base_rows_by_id)
    torch.manual_seed(SEED + 202)
    null_model = make_model("mlp")
    null_model.eval()
    rows_null = evaluate_open_condition(open_items, null_model, mu, sd, piece,
                                        base_rows_by_id, gate_params)
    conds["null_untrained_mlp"] = summarize_rows(rows_null, base_rows_by_id)
    rows_by_id = {r["id"]: r for r in rows_rer}
    oracle, splits = oracle_and_splits(open_items, rows_by_id, base_rows_by_id)
    rows_mc = evaluate_mc_condition(mc_items, models["mlp"], mu, sd, piece, base_mc_rows, gate_params)
    rows_mc_ung = evaluate_mc_condition(mc_items, models["mlp"], mu, sd, piece, base_mc_rows, ungated_gate)
    mc_res = {"gate_reranker_mlp64": summarize_mc(rows_mc),
              "ungated_reranker_mlp64": summarize_mc(rows_mc_ung)}
    s_rer = conds["gate_reranker_mlp64"]
    ci_top1 = s_rer.get("pair_diff_ci")
    ci_nll = s_rer.get("nll_delta_ci")
    verdict = {
        "untuned_replication": True,
        "gate_reranker_mlp64": {"top1_gain_pp": round(100 * (s_rer["acc"] - float(blo["base_lm"]["acc"])), 2),
                                "top1_gain_ci_pp": [round(100 * x, 2) for x in ci_top1] if ci_top1 else None,
                                "top1_mcnemar_vs_base_p": s_rer.get("mcnemar_p"),
                                "nll_delta_ci": ci_nll,
                                "nll_gain_nats": round(float(blo["base_lm"]["nll_per_token_mean"])
                                                       - float(s_rer["nll_per_token_mean"]), 4),
                                "top1_ci_excludes_0": bool(ci_top1 and ci_top1[0] > 0),
                                "nll_ci_excludes_0_improvement": bool(ci_nll and ci_nll[1] < 0)},
        "one_token_gain_pp": round(100 * (splits["one_token"]["rerank_span_acc"]
                                          - splits["one_token"]["base_span_acc"]), 2),
        "multi_token_span_ceiling": f"{splits['multi_token']['candidate_ceiling_k']}/{splits['multi_token']['n']}",
        "mc_base_k": bmc["base_lm"]["k"], "mc_gate_k": mc_res["gate_reranker_mlp64"]["k"],
        "mc_ungated_k": mc_res["ungated_reranker_mlp64"]["k"],
        "mc_mcnemar_p": mc_res["gate_reranker_mlp64"]["mcnemar_p"],
        "mc_diff_items": mc_res["gate_reranker_mlp64"]["diff_items"],
        "mc_diff_items_ci": mc_res["gate_reranker_mlp64"]["diff_items_ci"],
        "note": "untuned replication: model and gate thresholds fixed on train.bin only; v2 never used for training/tuning/selection",
    }
    payload = {
        "meta": {"suite": "general_semantics_v2", "card": "t_88f1a7e8", "version": "v2",
                 "tasks_sha256": sha_after, "tasks_unchanged": sha_after == tmeta.get("tasks_sha256"),
                 "cortex_sha256": ck_sha, "features": FEATURES, "nf": NF,
                 "gate": {"params": gate_params, "selection_meta": gate_meta},
                 "shards": len(files), "eval_seconds": round(time.time() - t0, 1),
                 "built_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")},
        "frozen_baseline_reference": {
            "cloze_open": {k: {kk: vv for kk, vv in v.items() if kk != "rows"} for k, v in blo.items()},
            "cloze_mc": {k: {kk: vv for kk, vv in v.items() if kk != "rows"} for k, v in bmc.items()},
        },
        "open_conditions": conds, "open_oracle_ceiling": oracle, "open_splits": splits,
        "mc_conditions": mc_res, "verdict": verdict,
        "rows": {"gate_reranker_mlp64": rows_rer, "ungated_reranker_mlp64": rows_ung},
        "mc_rows": {"gate_reranker_mlp64": rows_mc, "ungated_reranker_mlp64": rows_mc_ung},
    }
    V2_OUT_PATH.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"[ovr2] wrote {V2_OUT_PATH} ({time.time()-t0:.1f}s)")
    print(f"[ovr2] v2 verdict: {json.dumps(verdict)}")


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["items", "feat-train", "train", "feat-eval", "feat-eval-mc",
                             "retrieval-controls", "gate-cal", "gate-mc", "gate", "eval",
                             "feat-eval-v2", "feat-eval-mc-v2", "eval-v2"])
    ap.add_argument("--chunk", default="0/1")
    ap.add_argument("--n-items", type=int, default=TRAIN_ITEMS_N)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    fn = {
        "items": stage_items,
        "feat-train": stage_feat_train,
        "train": stage_train,
        "feat-eval": stage_feat_eval,
        "feat-eval-mc": stage_feat_eval_mc,
        "retrieval-controls": stage_retrieval_controls,
        "gate-cal": stage_gate_cal,
        "gate-mc": stage_gate_mc,
        "gate": stage_gate,
        "eval": stage_eval,
        "feat-eval-v2": stage_feat_eval_v2,
        "feat-eval-mc-v2": stage_feat_eval_mc_v2,
        "eval-v2": stage_eval_v2,
    }[args.stage]
    fn(args)


if __name__ == "__main__":
    main()
