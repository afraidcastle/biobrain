"""semantic_memory_v2.py — context-conditioned, paraphrase-invariant semantic memory v2.

Prototype of a semantic memory that is NOT adjacent-token transition counting and
NOT additive hidden-state note mixing:

* Memory keys are *contextual hidden states* of the frozen 16k cortex:
  - tok : final-layer hidden state at a training-stream position (context-conditioned token prototype)
  - span: mean-pooled hidden state over the trailing 16 tokens (paragraph-span prototype)
  - rel : relation key = combine(tok, span) (token identity + its local context relation)
  Values are the next token observed at that training position (corpus_v2 train.bin only).
* Readout interface explicitly tested: probability-space kNN readout
      p_knn(y) = sum_i softmax(sim_i / T) * 1[value_i = y]
      p_mix    = (1 - lambda) * p_base + lambda * p_knn
  vs the old additive hidden-state mixing / memory-token prefix interfaces.
* Calibrated gate: lambda is either a static val-selected constant or a logistic
  gate lambda(f) = sigmoid(w . f + b) over retrieval/base features, fit on a
  held-out slice of corpus_v2/val.bin (never on the frozen suite).
* Controls: no memory, static mix, calibrated gate, shuffled memory (same keys,
  permuted values), null memory (uniform distribution), BM25 (frozen baseline),
  in-store episodic memory vs unseen-context train memory, LOBO, gold-leak free.
* Frozen suite: general_semantics_tasks.jsonl read-only (sha verified), cortex frozen.

Usage: python3.13 semantic_memory_v2.py [--n-blocks 256] [--out ...]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import general_semantics as gs
from cortex_v2 import OwnCortex
from eval_general_semantics import load_tasks as load_frozen_tasks, summarize_rows
from diagnose_general_semantics import (
    STORE_PATH as INSTORE_PATH,
    load_store,
    topk_retrieval,
)

OUT_PATH = ROOT / "semantic_memory_v2_results.json"
TOPK = 16
SPAN_W = 16
TEMPS = (0.03, 0.05, 0.1, 0.2, 0.4)
LAMBDAS = (0.02, 0.05, 0.1, 0.2, 0.3, 0.5)


# ----------------------------------------------------------------- primitives

def l2norm(x: torch.Tensor) -> torch.Tensor:
    return x / (x.norm(dim=-1, keepdim=True) + 1e-6)


def span_pool(h: torch.Tensor, w: int = SPAN_W) -> torch.Tensor:
    """Trailing mean-pool over last w hidden states: [T,d] -> [T,d]."""
    T, d = h.shape
    out = torch.empty_like(h)
    csum = torch.cumsum(h.float(), dim=0)
    for t in range(T):
        lo = max(0, t - int(w) + 1)
        s = csum[t] if lo == 0 else csum[t] - csum[lo - 1]
        out[t] = s / float(t - lo + 1)
    return out


def knn_topk(sims: torch.Tensor, k: int = TOPK):
    kk = min(int(k), sims.shape[-1])
    return sims.topk(kk, dim=-1)


def knn_distribution(vals: torch.Tensor, idx: torch.Tensor, target_vals: torch.Tensor,
                     V: int, temp: float) -> torch.Tensor:
    """Probability-space memory readout over vocabulary. vals/idx: [Q,k]."""
    w = torch.softmax(vals.float() / float(temp), dim=-1)
    tgt = target_vals.to(vals.device)[idx].long()
    out = torch.zeros(vals.shape[0], V, device=vals.device, dtype=torch.float32)
    out.scatter_add_(1, tgt, w)
    return out


def mixture_probs(p_base: torch.Tensor, p_knn: torch.Tensor, lam):
    """p_mix = (1-lam) p_base + lam p_knn. lam scalar or [Q] tensor."""
    if not torch.is_tensor(lam):
        lam = torch.tensor(float(lam), device=p_base.device)
    lam = lam.to(p_base.device).float()
    if lam.dim() == 1:
        lam = lam.unsqueeze(-1)
    return (1.0 - lam) * p_base + lam * p_knn


def gate_features(sims_top: torch.Tensor, p_knn: torch.Tensor,
                  p_base: torch.Tensor) -> torch.Tensor:
    """Relation-aware gate features per query. Inputs [Q,k], [Q,V], [Q,V]."""
    s = sims_top.float()
    top1 = s[:, 0]
    mean8 = s[:, :min(8, s.shape[1])].mean(dim=1)
    margin = top1 - (s[:, 1:min(8, s.shape[1])].mean(dim=1)
                     if s.shape[1] > 1 else torch.zeros_like(top1))
    ent_k = -(p_knn.clamp_min(1e-12) * p_knn.clamp_min(1e-12).log()).sum(-1) / math.log(p_knn.shape[-1])
    ent_b = -(p_base.clamp_min(1e-12) * p_base.clamp_min(1e-12).log()).sum(-1) / math.log(p_base.shape[-1])
    ptop_k = p_knn.max(dim=-1).values
    ptop_b = p_base.max(dim=-1).values
    agree = (p_knn.argmax(-1) == p_base.argmax(-1)).float()
    top2 = s[:, 1] if s.shape[1] > 1 else torch.zeros_like(top1)
    return torch.stack([top1, mean8, margin, top1 - top2, ent_k, p_knn.gather(
        1, p_knn.argmax(-1, keepdim=True)).squeeze(-1), ent_b, ptop_b, agree], dim=-1)


class CalibratedGate(torch.nn.Module):
    """Logistic gate producing lambda in [0, 0.9] from standardized features."""

    def __init__(self, d_feat: int):
        super().__init__()
        self.lin = torch.nn.Linear(int(d_feat), 1)
        self.register_buffer("mu", torch.zeros(int(d_feat)))
        self.register_buffer("sd", torch.ones(int(d_feat)))

    def set_norm(self, x: torch.Tensor):
        self.mu.copy_(x.mean(0))
        self.sd.copy_(x.std(0).clamp_min(1e-6))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = (x - self.mu) / self.sd
        return 0.9 * torch.sigmoid(self.lin(z).squeeze(-1))


# ------------------------------------------------------------ train store

def build_train_store(model, train_mm, device, d: int, n_blocks: int = 256,
                      block: int = 256, min_pos: int = 8, seed: int = gs.SEED):
    """Build contextual hidden-state key store from corpus_v2 train stream only."""
    t0 = time.time()
    rng = np.random.RandomState(int(seed))
    n_tok = len(train_mm)
    n_blocks = int(n_blocks)
    offsets = np.linspace(block, n_tok - block - 1, n_blocks).astype(np.int64)
    keys_tok, keys_span, vals = [], [], []
    with torch.inference_mode():
        for bi, off in enumerate(offsets):
            ids = torch.as_tensor(np.asarray(train_mm[off:off + block], dtype=np.int64),
                                  dtype=torch.long, device=device)
            h, _lg = model.hidden_logits(ids)
            h = h.float()
            lo = int(min_pos)
            hh = h[lo:block - 1]
            nxt = ids[lo + 1:block]
            pool = span_pool(h, SPAN_W)[lo:block - 1]
            keys_tok.append(l2norm(hh).cpu())
            keys_span.append(l2norm(pool).cpu())
            vals.append(nxt.cpu())
            if bi % 64 == 63:
                print(f"[smv2] store block {bi+1}/{n_blocks} rows={sum(len(v) for v in vals)} "
                      f"({time.time()-t0:.1f}s)", flush=True)
    K_tok = torch.cat(keys_tok, 0).to(device)
    K_span = torch.cat(keys_span, 0).to(device)
    Vals = torch.cat(vals, 0).to(device)
    return {"tok": K_tok, "span": K_span, "vals": Vals,
            "rows": int(len(Vals)), "blocks": n_blocks,
            "seconds": round(time.time() - t0, 2),
            "stream": "corpus_v2/v2_16k/train.bin"}


def query_keys(h_prompt: torch.Tensor):
    """Return normalized tok/span query keys [d] from a prompt hidden-state matrix."""
    q_tok = l2norm(h_prompt[-1].float())
    q_span = l2norm(span_pool(h_prompt.float())[-1])
    return {"tok": q_tok, "span": q_span}


def sims_for_mode(store, q_tok: torch.Tensor, q_span: torch.Tensor, mode: str,
                  center: bool = True):
    """Cosine similarity to all store rows for tok / span / rel key mode."""
    k = store["tok"] if mode == "tok" else store["span"]
    q = q_tok if mode == "tok" else q_span
    if mode == "rel":
        st = q_tok.float() @ store["tok"].float().T
        ss = q_span.float() @ store["span"].float().T
        return 0.5 * (st + ss)
    return (q.float() @ k.float().T)


def retrieve(store, h_prompt: torch.Tensor, mode: str, topk: int = TOPK):
    qk = query_keys(h_prompt)
    sims = sims_for_mode(store, qk["tok"], qk["span"], mode)
    return knn_topk(sims, k=topk)


# ----------------------------------------------------- base scoring helpers

def prompt_base(model, pid):
    h_p, lg_p = model.hidden_logits(pid)
    return h_p.float(), lg_p.float()


def span_base_logprobs(model, pid, aid):
    """Teacher-forced base logprobs for an open answer span (len>=1)."""
    if len(aid) == 1:
        return None
    seq = list(pid) + list(aid[:-1])
    _h, lg = model.hidden_logits(seq)
    lg = lg.float()
    st = len(pid)
    lps = torch.log_softmax(lg[st:st + len(aid) - 1], dim=-1)
    return [float(lps[j, aid[j + 1]]) for j in range(len(aid) - 1)]


def candidate_rest_logprobs(model, pid, cid):
    if len(cid) == 1:
        return []
    seq = list(pid) + list(cid[:-1])
    _h, lg = model.hidden_logits(seq)
    lg = lg.float()
    st = len(pid)
    lps = torch.log_softmax(lg[st:st + len(cid) - 1], dim=-1)
    return [float(lps[j, cid[j + 1]]) for j in range(len(cid) - 1)]


# ---------------------------------------------------------- val calibration

def build_val_queries(model, store, val_mm, device, n_blocks=2, block=256,
                      min_pos=32, max_pos=240, stride=2):
    """Held-out val-stream positions with true next token (for T/lambda/gate fit)."""
    n_tok = len(val_mm)
    offsets = np.linspace(block, n_tok - block - 1, int(n_blocks)).astype(np.int64)
    recs = []
    with torch.inference_mode():
        for off in offsets:
            ids = torch.as_tensor(np.asarray(val_mm[off:off + block], dtype=np.int64),
                                  dtype=torch.long, device=device)
            h, lg = model.hidden_logits(ids)
            h = h.float(); lg = lg.float()
            lp = torch.log_softmax(lg, dim=-1)
            pos = list(range(int(min_pos), min(int(max_pos), block - 1), int(stride)))
            hp = h[pos]
            q = {m: (l2norm(hp) if m == "tok" else l2norm(span_pool(h)[pos]))
                 for m in ("tok", "span")}
            y = ids[[p + 1 for p in pos]]
            base_lp = lp[pos].gather(1, y[:, None]).squeeze(1)
            base_p = torch.exp(lp[pos])
            for mode in ("tok", "span", "rel"):
                if mode == "rel":
                    s = 0.5 * (q["tok"].float() @ store["tok"].float().T
                               + q["span"].float() @ store["span"].float().T)
                elif mode == "tok":
                    s = q["tok"].float() @ store["tok"].float().T
                else:
                    s = q["span"].float() @ store["span"].float().T
                vals, idx = knn_topk(s, k=TOPK)
                recs.append({"mode": mode, "vals": vals.cpu(), "idx": idx.cpu(),
                             "y": y.cpu(), "base_lp": base_lp.cpu(),
                             "base_p": base_p.cpu()})
    return recs


def pick_temp_lambda(recs, store_vals, V, mode):
    rows = [r for r in recs if r["mode"] == mode]
    vals = torch.cat([r["vals"] for r in rows], 0)
    idx = torch.cat([r["idx"] for r in rows], 0)
    y = torch.cat([r["y"] for r in rows], 0)
    base_lp = torch.cat([r["base_lp"] for r in rows], 0)
    base_p = torch.cat([r["base_p"] for r in rows], 0)
    y_lp_base = base_lp  # [N]
    best = None
    zero_nll = None
    grid = {}
    vals_np = store_vals.cpu()
    for T in TEMPS:
        p_knn = knn_distribution(vals, idx, vals_np, V, T)
        pk_y = p_knn.gather(1, y[:, None]).squeeze(1)
        for lam in (0.0,) + LAMBDAS:
            p_mix_y = (1.0 - lam) * torch.exp(y_lp_base) + lam * pk_y
            nll = float(-torch.log(p_mix_y.clamp_min(1e-12)).mean())
            grid[(T, lam)] = round(nll, 5)
            if lam == 0.0:
                zero_nll = nll
                continue
            if best is None or nll < best[0]:
                best = (nll, T, lam)
    return {"best_T": best[1], "best_lambda": best[2], "best_val_nll": round(best[0], 5),
            "val_nll_lam0": round(float(zero_nll), 5),
            "grid": {f"{T}:{lam}": v for (T, lam), v in grid.items()},
            "n": int(len(y))}


def fit_gate(recs, store_vals, V, mode, T, seed=gs.SEED):
    """Fit logistic lambda gate on a calibration slice of val positions."""
    rows = [r for r in recs if r["mode"] == mode]
    vals = torch.cat([r["vals"] for r in rows], 0)
    idx = torch.cat([r["idx"] for r in rows], 0)
    y = torch.cat([r["y"] for r in rows], 0)
    base_lp = torch.cat([r["base_lp"] for r in rows], 0)
    base_p = torch.cat([r["base_p"] for r in rows], 0)
    p_knn = knn_distribution(vals, idx, store_vals.cpu(), V, T)
    feats = gate_features(vals, p_knn, base_p)
    n = len(y)
    half = n // 2
    gate = CalibratedGate(feats.shape[-1])
    gate.set_norm(feats[:half])
    with torch.no_grad():
        gate.lin.bias.fill_(-2.0)
    opt = torch.optim.Adam(gate.parameters(), lr=0.1)
    y_pb = torch.exp(base_lp[:half])
    pk_y = p_knn[:half].gather(1, y[:half, None]).squeeze(1)
    for _ in range(600):
        opt.zero_grad()
        lam = gate(feats[:half])
        p = (1 - lam) * y_pb + lam * pk_y
        loss = -torch.log(p.clamp_min(1e-12)).mean()
        loss.backward()
        opt.step()
    with torch.no_grad():
        lam_cal = gate(feats[:half])
        lam_chk = gate(feats[half:])
        def nll(lam, sl):
            p = (1 - lam) * torch.exp(base_lp[sl]) + lam * p_knn[sl].gather(
                1, y[sl, None]).squeeze(1)
            return float(-torch.log(p.clamp_min(1e-12)).mean())
        def auc_gain(lam, sl):
            mix_p = (1 - lam.unsqueeze(-1)) * base_p[sl] + lam.unsqueeze(-1) * p_knn[sl]
            nll_mix = -torch.log(mix_p.gather(1, y[sl, None]).squeeze(1).clamp_min(1e-12))
            nll_base = -base_lp[sl]
            gain = (nll_mix < nll_base).float()
            scores = lam.detach()
            return float(roc_auc(scores.numpy(), gain.numpy()))
        out = {
            "mode": mode, "T": T, "n_calib": int(half), "n_check": int(n - half),
            "lambda_calib_mean": round(float(lam_cal.mean()), 4),
            "lambda_check_mean": round(float(lam_chk.mean()), 4),
            "val_nll_gate_calib": round(nll(lam_cal, slice(0, half)), 5),
            "val_nll_gate_check": round(nll(lam_chk, slice(half, n)), 5),
            "val_nll_static_check": round(nll(torch.tensor(0.0), slice(half, n)), 5),
            "val_gate_auc_gain_check": round(auc_gain(lam_chk, slice(half, n)), 4),
            "val_gate_features": ["top1_sim", "mean8_sim", "margin_top1_mean8",
                                  "top1_top2_margin", "knn_entropy", "knn_top1_prob",
                                  "base_entropy", "base_top1_prob", "argmax_agree"],
        }
    return gate.eval(), out


def roc_auc(scores, labels):
    labels = np.asarray(labels).astype(bool)
    pos = scores[labels]; neg = scores[~labels]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    order = np.argsort(np.concatenate([pos, neg]))
    ranks = np.empty(len(order), dtype=float)
    ranks[order] = np.arange(1, len(order) + 1)
    rp = ranks[:len(pos)].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


# ------------------------------------------------------------ suite scoring

def score_family(model, store, tasks, family, base_cache, temp, lam,
                 key_mode="rel", gate=None, control="none", shuffle_perm=None):
    """Score frozen suite rows with probability-space kNN readout.

    control: none | shuffled | null
    gate: optional CalibratedGate (overrides scalar lam when set)
    """
    V = int(getattr(model, "V", None) or model.cfg["vocab_size"])
    store_vals = store["vals"]
    rows = []
    with torch.inference_mode():
        for t in tasks:
            pid = gs.encode(t["prompt"])
            aid = gs.encode(t["answer"]) if family != "cloze_mc" else None
            key = tuple(pid)
            if key not in base_cache:
                h_p, lg_p = prompt_base(model, pid)
                base_cache[key] = {"h_p": h_p.cpu(), "lg_last": lg_p[-1].cpu()}
            h_p = base_cache[key]["h_p"].to(device=store["tok"].device, dtype=torch.float32)
            lg_last = base_cache[key]["lg_last"].to(device=store["tok"].device, dtype=torch.float32)
            lp_last = torch.log_softmax(lg_last, dim=-1)
            base_p = torch.exp(lp_last).unsqueeze(0)

            vals, idx = retrieve(store, h_p, key_mode, TOPK)
            vals = vals.unsqueeze(0)
            idx = idx.unsqueeze(0)
            tv = store_vals.cpu()
            if shuffle_perm is not None:
                tv = tv[shuffle_perm]
            if control == "null":
                p_knn = torch.full((1, V), 1.0 / V, device=base_p.device)
                feats = None
            else:
                p_knn = knn_distribution(vals, idx, tv, V, temp)
                feats = gate_features(vals, p_knn, base_p)
            if gate is not None and feats is not None:
                lam_eff = gate(feats)
            else:
                lam_eff = torch.tensor([float(lam)])
            p_mix = mixture_probs(base_p, p_knn, lam_eff)[0]
            logp_mix = torch.log(p_mix.clamp_min(1e-12))
            memory_top1 = int(p_mix.argmax().item())

            if family == "cloze_mc":
                cids = [gs.encode(c) for c in t["candidates"]]
                c_nlls = []
                for cid in cids:
                    nll_c = float(-logp_mix[cid[0]])
                    ckey = ("mcrest", key, tuple(cid))
                    if ckey not in base_cache:
                        base_cache[ckey] = candidate_rest_logprobs(model, pid, cid)
                    nll_c += -sum(base_cache[ckey])
                    c_nlls.append(nll_c)
                pred = int(min(range(len(c_nlls)), key=lambda j: c_nlls[j] / max(len(cids[j]), 1)))
                ans = int(t["answer"])
                rows.append({
                    "id": t["id"], "book": t["book"], "family": family,
                    "correct": int(pred == ans), "first_token_top1": int(pred == ans),
                    "nll": c_nlls[ans], "n_tokens": len(cids[ans]),
                    "nll_per_token": c_nlls[ans] / max(len(cids[ans]), 1),
                    "pred_id": pred, "pred": t["candidates"][pred].strip(),
                    "gold": t["candidates"][ans].strip(),
                    "first_token_gold_logp": float(logp_mix[cids[ans][0]]),
                    "mem_top1_id": memory_top1,
                })
            else:
                ast = gs.decode([int(aid[0])])
                n_first = float(-logp_mix[aid[0]])
                rk = ("openrest", key, tuple(aid))
                if rk not in base_cache:
                    rest = span_base_logprobs(model, pid, aid)
                    pred_rest = None
                    if len(aid) > 1:
                        seq = list(pid) + list(aid[:-1])
                        _h, lg = model.hidden_logits(seq)
                        pred_rest = lg.float()[len(pid):len(pid) + len(aid) - 1].argmax(-1).tolist()
                    base_cache[rk] = {"rest": rest, "pred_rest": pred_rest}
                if base_cache[rk]["rest"] is None:
                    rest = []
                else:
                    rest = base_cache[rk]["rest"]
                nll = n_first + (-sum(rest))
                first_pred = int(p_mix.argmax().item())
                first_ok = int(first_pred == int(aid[0]))
                if len(aid) == 1:
                    span_ok = first_ok
                    pred_ids = [first_pred]
                else:
                    pred_rest = base_cache[rk]["pred_rest"] or []
                    pred_ids = [first_pred] + [int(x) for x in pred_rest]
                    span_ok = int(pred_ids == [int(x) for x in aid])
                row = {
                    "id": t["id"], "book": t["book"], "family": family,
                    "correct": span_ok, "first_token_top1": first_ok,
                    "nll": nll, "n_tokens": len(aid),
                    "nll_per_token": nll / max(len(aid), 1),
                    "pred_id": first_pred,
                    "pred": gs.decode(pred_ids),
                    "first_token_gold_logp": float(logp_mix[aid[0]]),
                    "mem_top1_id": memory_top1,
                }
                if family == "paraphrase":
                    row["variant"] = t["variant"]
                    row["item_id"] = t["item_id"]
                rows.append(row)
    return rows


def compare_rows(rows_a, rows_b, field="correct"):
    by = {r["id"]: r for r in rows_b}
    valid = [r for r in rows_a if r.get(field) is not None and r["id"] in by]
    up = sum(1 for r in valid if r[field] > by[r["id"]][field])
    dn = sum(1 for r in valid if r[field] < by[r["id"]][field])
    boot = gs.book_bootstrap_paired(rows_a, by, field=field, n_boot=800)
    nv = [r for r in rows_a if r.get("nll_per_token") is not None and r["id"] in by]
    nll_delta = (round(float(np.mean([r["nll_per_token"] for r in nv]) -
                             np.mean([by[r["id"]]["nll_per_token"] for r in nv])), 4)
                 if nv else None)
    return {"n": len(valid), "flips_up": up, "flips_down": dn,
            "mcnemar_p": round(gs.mcnemar_exact(up, dn), 4),
            "paired_diff_ci": (boot or {}).get("paired_diff_ci"),
            "nll_delta": nll_delta,
            "nll_delta_ci": (boot or {}).get("nll_delta_ci")}


# ------------------------------------------- in-store readout interface test

def instore_readout(cortex, model, tasks_open, base_cache, dev, V, mc_tasks=None):
    """Probability-space readout on existing in-store SDR episodic store."""
    mc_by_prompt = {}
    if mc_tasks:
        for t in mc_tasks:
            mc_by_prompt[tuple(gs.encode(t["prompt"]))] = t
    mem, meta = load_store(INSTORE_PATH, dev)
    docs = sorted(meta["docs"], key=lambda d: d["row_start"])
    book_to_doc = {d["book"]: int(d["doc_id"]) for d in docs}
    N = len(mem)
    gen = torch.Generator().manual_seed(gs.SEED)
    perm = torch.randperm(N, generator=gen).to(dev)
    shuffled_vals = mem.vals[perm]
    T_in = 0.05
    out = {"n_store_rows": int(N), "temp": T_in, "topk": TOPK, "conditions": {}}
    # precompute retrieval per task (cloze_open = cloze_mc prompts)
    per_task = {}
    with torch.inference_mode():
        for t in tasks_open:
            pid = gs.encode(t["prompt"])
            key = tuple(pid)
            if key in per_task:
                continue
            h_p = base_cache[key]["h_p"].to(dev)
            q = h_p[-1].unsqueeze(0)
            vals_is, idx_is = topk_retrieval(mem, q, k=TOPK, keep_mask=None)
            mask_lb = (mem.doc_ids != int(book_to_doc[t["book"]]))
            vals_lb, idx_lb = topk_retrieval(mem, q, k=TOPK, keep_mask=mask_lb)
            per_task[key] = {"vals_is": vals_is.cpu(), "idx_is": idx_is.cpu(),
                             "vals_lb": vals_lb.cpu(), "idx_lb": idx_lb.cpu(),
                             "vals_sh": vals_is.cpu(), "idx_sh": idx_is.cpu()}
    sv_cpu = mem.vals.cpu()
    sv_sh = shuffled_vals.cpu()

    def eval_cond(name, get_ret, use_shuffled=False):
        rows = []
        for t in tasks_open:
            pid = gs.encode(t["prompt"]); aid = gs.encode(t["answer"])
            key = tuple(pid)
            ret = per_task[key]
            vals = ret[get_ret].to(dev)
            idx = ret[get_ret.replace("vals", "idx")].to(dev)
            lg_last = base_cache[key]["lg_last"].to(torch.float32)
            base_p = torch.exp(torch.log_softmax(lg_last, dim=-1)).unsqueeze(0).to(dev)
            tv = sv_sh if use_shuffled else sv_cpu
            p_knn = knn_distribution(vals, idx, tv.to(dev), V, T_in)
            p_base_y = base_p[0, aid[0]].item()
            p_k_y = p_knn[0, aid[0]].item()
            entry = {"id": t["id"], "book": t["book"],
                     "base_p_gold0": p_base_y, "knn_p_gold0": p_k_y,
                     "top1_mem_id": int(tv[int(idx[0, 0])].item())}
            rk = ("openrest", key, tuple(aid))
            if rk not in base_cache:
                rest = span_base_logprobs(model, pid, aid)
                pred_rest = None
                if len(aid) > 1:
                    seq = list(pid) + list(aid[:-1])
                    _h, lg = model.hidden_logits(seq)
                    pred_rest = lg.float()[len(pid):len(pid) + len(aid) - 1].argmax(-1).tolist()
                base_cache[rk] = {"rest": rest, "pred_rest": pred_rest}
            rest = base_cache[rk]["rest"] or []
            pred_rest = base_cache[rk]["pred_rest"] or []
            mc_t = mc_by_prompt.get(key)
            mc_cands = None
            if mc_t is not None:
                mc_cands = []
                for cid in [gs.encode(c) for c in mc_t["candidates"]]:
                    ck = ("mcrest", key, tuple(cid))
                    if ck not in base_cache:
                        base_cache[ck] = candidate_rest_logprobs(model, pid, cid)
                    mc_cands.append((cid, base_cache[ck]))
            for lam in (0.2, 0.5, 0.8, 1.0):
                p_mix = mixture_probs(base_p, p_knn, lam)[0]
                lp_mix = torch.log(p_mix.clamp_min(1e-12))
                nll = float(-lp_mix[aid[0]]) - sum(rest)
                first_pred = int(p_mix.argmax().item())
                first_ok = int(first_pred == int(aid[0]))
                if len(aid) == 1:
                    span_ok = first_ok
                else:
                    span_ok = int([first_pred] + [int(x) for x in pred_rest] == [int(x) for x in aid])
                mc_ok = None
                if mc_cands is not None:
                    c_nlls = [float(-lp_mix[cid[0]]) - sum(crst) for cid, crst in mc_cands]
                    pred_c = min(range(len(c_nlls)),
                                 key=lambda j: c_nlls[j] / max(len(mc_cands[j][0]), 1))
                    mc_ok = int(pred_c == int(mc_t["answer"]))
                entry[f"lam{lam}"] = {
                    "first_tok_acc": first_ok, "span_acc": span_ok,
                    "nll": nll, "n_tokens": len(aid),
                    "nll_per_token": nll / max(len(aid), 1),
                    "mc_ok": mc_ok,
                }
            # top-1 memory copy (no base): accuracy if argmax of p_knn == gold
            copy_ok = int(int(p_knn[0].argmax().item()) == int(aid[0]))
            entry["copy_top1_first_acc"] = copy_ok
            entry["copy_top1_span_ok"] = int(copy_ok and len(aid) == 1)
            rows.append(entry)
        cond = {}
        base_rows = []
        for t in tasks_open:
            key = tuple(gs.encode(t["prompt"]))
            aid = gs.encode(t["answer"])
            base_p = float(base_cache[key]["lg_last"].softmax(-1)[aid[0]])
            rest = span_base_logprobs(model, gs.encode(t["prompt"]), aid) or []
            nll = -math.log(max(base_p, 1e-12)) - sum(rest)
            base_rows.append({"id": t["id"], "book": t["book"],
                              "nll": nll, "n_tokens": len(aid),
                              "nll_per_token": nll / max(len(aid), 1),
                              "first_tok_acc": int(int(base_cache[key]["lg_last"].argmax()) == int(aid[0]))})
        for lam in (0.2, 0.5, 0.8, 1.0):
            rs = [{"id": r["id"], "book": r["book"],
                   "first_tok_acc": r[f"lam{lam}"]["first_tok_acc"],
                   "span_acc": r[f"lam{lam}"]["span_acc"],
                   "nll": r[f"lam{lam}"]["nll"],
                   "n_tokens": r[f"lam{lam}"]["n_tokens"],
                   "nll_per_token": r[f"lam{lam}"]["nll_per_token"]} for r in rows]
            cond[f"lam{lam}"] = {
                "n": len(rs),
                "first_tok_acc": round(float(np.mean([r["first_tok_acc"] for r in rs])), 4),
                "span_acc": round(float(np.mean([r["span_acc"] for r in rs])), 4),
                "nll_per_token_mean": round(float(np.mean([r["nll_per_token"] for r in rs])), 4),
            }
            mcvals = [r[f"lam{lam}"]["mc_ok"] for r in rows if r[f"lam{lam}"]["mc_ok"] is not None]
            if mcvals:
                cond[f"lam{lam}"]["mc_acc"] = round(float(np.mean(mcvals)), 4)
                cond[f"lam{lam}"]["mc_n"] = len(mcvals)
        cond["copy_top1"] = {
            "first_tok_acc": round(float(np.mean([r["copy_top1_first_acc"] for r in rows])), 4),
            "span_acc": round(float(np.mean([r["copy_top1_span_ok"] for r in rows])), 4),
        }
        out["conditions"][name] = {
            "per_lam": cond,
            "base_first_tok_acc": round(float(np.mean([r["first_tok_acc"] for r in base_rows])), 4),
            "base_nll_per_token": round(float(np.mean([r["nll_per_token"] for r in base_rows])), 4),
        }
    eval_cond("in_store", "vals_is", use_shuffled=False)
    eval_cond("unseen_context_lobo", "vals_lb", use_shuffled=False)
    eval_cond("shuffled_targets", "vals_sh", use_shuffled=True)
    return out


# --------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-blocks", type=int, default=256)
    ap.add_argument("--val-blocks", type=int, default=2)
    ap.add_argument("--out", default=str(OUT_PATH))
    ap.add_argument("--skip-instore", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tasks, meta = load_frozen_tasks()
    tasks_sha_before = gs.sha256_file(gs.TASKS_PATH)
    baselines_json = json.loads(gs.RESULTS_PATH.read_text(encoding="utf-8"))
    cortex = OwnCortex(gs.CHECKPOINT, device=dev)
    model = cortex.model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    ck_sha_before = gs.sha256_file(gs.CHECKPOINT)
    V = int(cortex.V)
    print(f"[smv2] cortex={sum(p.numel() for p in model.parameters())} d={cortex.d} V={V} "
          f"lora={cortex.lora_loaded} dev={dev}", flush=True)

    train_mm = np.memmap(gs.TRAIN_BIN, dtype=np.uint16, mode="r")
    val_mm = np.memmap(gs.VAL_BIN, dtype=np.uint16, mode="r")
    store = build_train_store(model, train_mm, dev, cortex.d, n_blocks=int(args.n_blocks))
    print(f"[smv2] train store rows={store['rows']} in {store['seconds']}s", flush=True)

    recs = build_val_queries(model, store, val_mm, dev, n_blocks=int(args.val_blocks))
    calib = {"temp_lambda": {}, "gates": {}}
    gates = {}
    for mode in ("tok", "span", "rel"):
        tl = pick_temp_lambda(recs, store["vals"], V, mode)
        gate, grow = fit_gate(recs, store["vals"], V, mode, tl["best_T"])
        gates[mode] = gate.to(dev)
        calib["temp_lambda"][mode] = tl
        calib["gates"][mode] = grow
        print(f"[smv2] calib {mode}: T={tl['best_T']} lam={tl['best_lambda']} "
              f"val_nll={tl['best_val_nll']} gate_check_nll={grow['val_nll_gate_check']} "
              f"auc={grow['val_gate_auc_gain_check']} ({time.time()-t0:.1f}s)", flush=True)

    families = {f: [t for t in tasks if t["family"] == f]
                for f in ("cloze_open", "cloze_mc", "paraphrase")}
    base_cache = {}
    # recompute base rows for framework consistency
    base_rows = {}
    for fam, ftasks in families.items():
        base_rows[fam] = score_family(model, store, ftasks, fam, base_cache,
                                      temp=0.1, lam=0.0, key_mode="tok")

    frozen_base = {f: {r["id"]: r for r in
                       baselines_json["baselines"][f]["baselines"]["base_lm"]["rows"]}
                   for f in ("cloze_open", "cloze_mc", "paraphrase")}

    def base_check(fam):
        cur = {r["id"]: r for r in base_rows[fam]}
        diffs_acc = sum(abs(int(cur[i]["correct"]) - int(frozen_base[fam][i]["correct"]))
                        for i in cur if i in frozen_base[fam])
        diffs_nll = max((abs(float(cur[i]["nll_per_token"]) - float(frozen_base[fam][i]["nll_per_token"]))
                         for i in cur if i in frozen_base[fam] and
                         cur[i].get("nll_per_token") is not None and
                         frozen_base[fam][i].get("nll_per_token") is not None), default=0.0)
        return {"n_current": len(cur), "n_frozen": len(frozen_base[fam]),
                "acc_mismatches": int(diffs_acc), "max_abs_nll_per_token_diff": round(float(diffs_nll), 6)}

    results = {}
    base_by_id = {f: {r["id"]: r for r in base_rows[f]} for f in families}
    shuffle_perm = torch.randperm(store["rows"], generator=torch.Generator().manual_seed(gs.SEED))
    for fam, ftasks in families.items():
        fam_out = {}
        def add(name, rows):
            s = summarize_rows(rows, base_by_id[fam], acc_field="correct")
            s.pop("per_book", None)
            s["rows"] = rows
            fam_out[name] = s
        add("base_no_memory", base_rows[fam])
        for mode in ("tok", "span", "rel"):
            T = calib["temp_lambda"][mode]["best_T"]
            lam = calib["temp_lambda"][mode]["best_lambda"]
            add(f"static_mix_{mode}", score_family(
                model, store, ftasks, fam, base_cache, temp=T, lam=lam, key_mode=mode))
            add(f"calibrated_gate_{mode}", score_family(
                model, store, ftasks, fam, base_cache, temp=T, lam=lam,
                key_mode=mode, gate=gates[mode]))
            if mode == "rel":
                add("shuffled_memory_rel", score_family(
                    model, store, ftasks, fam, base_cache, temp=T, lam=lam,
                    key_mode=mode, shuffle_perm=shuffle_perm))
                add("null_memory_uniform", score_family(
                    model, store, ftasks, fam, base_cache, temp=T, lam=lam,
                    key_mode=mode, control="null"))
        for name in list(fam_out):
            if name == "base_no_memory":
                continue
            fam_out[name]["vs_base"] = compare_rows(fam_out[name]["rows"], base_rows[fam])
        fam_out["base_recompute_vs_frozen"] = base_check(fam)
        results[fam] = fam_out
        print(f"[smv2] {fam}: base acc={fam_out['base_no_memory']['acc']} "
              f"nll={fam_out['base_no_memory']['nll_per_token_mean']} "
              f"rel_static acc={fam_out['static_mix_rel']['acc']} "
              f"nll={fam_out['static_mix_rel']['nll_per_token_mean']} "
              f"rel_gate acc={fam_out['calibrated_gate_rel']['acc']} "
              f"nll={fam_out['calibrated_gate_rel']['nll_per_token_mean']} ({time.time()-t0:.1f}s)", flush=True)

    # content-specificity on key family (rel static + gate) vs controls
    content = {}
    for fam in families:
        fo = results[fam]
        content[fam] = {}
        for name in ("static_mix_rel", "calibrated_gate_rel"):
            content[fam][name] = {
                "vs_shuffled": compare_rows(fo[name]["rows"], fo["shuffled_memory_rel"]["rows"]),
                "vs_null": compare_rows(fo[name]["rows"], fo["null_memory_uniform"]["rows"]),
            }
        # paraphrase agreement for gate
        rows_pp = fo["calibrated_gate_rel"]["rows"]
        by_item = {}
        if fam == "paraphrase":
            for r in rows_pp:
                if r.get("pred_id") is not None and r.get("variant"):
                    by_item.setdefault(r["item_id"], {})[r["variant"]] = r["pred_id"]
        both = [d for d in by_item.values() if "A" in d and "B" in d]
        agree = sum(1 for d in both if d["A"] == d["B"])
        content[fam]["paraphrase_agreement"] = {
            "n_items_both": len(both),
            "agreement": round(agree / len(both), 4) if both else None}

    instore = None
    if not args.skip_instore and Path(INSTORE_PATH).exists():
        instore = instore_readout(cortex, model, families["cloze_open"], base_cache,
                                  dev, V, mc_tasks=families["cloze_mc"])
        print(f"[smv2] in-store readout done ({time.time()-t0:.1f}s)", flush=True)

    if gs.sha256_file(gs.TASKS_PATH) != tasks_sha_before:
        raise RuntimeError("frozen tasks file changed during run")
    if gs.sha256_file(gs.CHECKPOINT) != ck_sha_before:
        raise RuntimeError("frozen cortex checkpoint changed during run")

    # verdict: content-specific gain over base and controls on cloze_open/mc
    verdict = {}
    for fam in ("cloze_open", "cloze_mc"):
        fo = results[fam]
        for name in ("static_mix_rel", "calibrated_gate_rel"):
            vb = fo[name]["vs_base"]
            cs = content[fam][name]
            acc_sig = bool(vb.get("paired_diff_ci") and vb["paired_diff_ci"][0] > 0)
            nll_sig = bool(vb.get("nll_delta_ci") and vb["nll_delta_ci"][1] < 0)
            ctrl_acc = bool(all(cs[k].get("paired_diff_ci") and cs[k]["paired_diff_ci"][0] > 0
                                for k in ("vs_shuffled", "vs_null")))
            ctrl_nll = bool(all(cs[k].get("nll_delta_ci") and cs[k]["nll_delta_ci"][1] < 0
                                for k in ("vs_shuffled", "vs_null")))
            verdict[f"{fam}:{name}"] = {
                "acc_improved_ci": acc_sig, "nll_improved_ci": nll_sig,
                "content_specific_acc": bool(acc_sig and ctrl_acc),
                "content_specific_nll": bool(nll_sig and ctrl_nll),
            }
    any_content = any(v["content_specific_acc"] or v["content_specific_nll"]
                      for v in verdict.values())
    verdict["verdict"] = ("positive_content_specific" if any_content
                          else "null_or_negative_no_content_specific_gain")

    res = {
        "schema": "semantic_memory_v2_gs_v1",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_seconds": round(time.time() - t0, 2),
        "device": str(dev),
        "frozen_protocol": {
            "tasks_sha256": tasks_sha_before,
            "tasks_unchanged": True,
            "cortex_sha256": ck_sha_before,
            "cortex_unchanged": True,
            "cortex_params": int(sum(p.numel() for p in model.parameters())),
            "lora_loaded": bool(cortex.lora_loaded),
        },
        "memory_store": {
            "source": "corpus_v2/v2_16k/train.bin (train only; unseen eval books excluded)",
            "rows": store["rows"], "blocks": store["blocks"],
            "key_modes": ["tok", "span", "rel"],
            "span_window": SPAN_W, "topk": TOPK,
            "build_seconds": store["seconds"],
        },
        "calibration": calib,
        "results": results,
        "content_specificity": content,
        "instore_readout_interface": instore,
        "frozen_bm25_baseline": {
            f: {k: ((baselines_json["baselines"][f]["baselines"].get("bm25_note") or {}).get(k))
                for k in ("n", "acc", "nll_per_token_mean", "mcnemar_p", "paired_diff_ci")}
            for f in ("cloze_open", "cloze_mc")},
        "verdict": verdict,
        "notes": [
            "Memory store rows are contextual hidden states of the frozen 16k cortex over corpus_v2 TRAIN stream positions; values are the observed next token. Eval books never enter the memory store (unseen-context condition).",
            "Key modes: tok = final hidden state at position; span = trailing 16-token mean-pooled hidden state; rel = 0.5*cos_tok + 0.5*cos_span relation key.",
            "Readout interface: probability-space kNN distribution p_knn blended with base p_base, replacing additive hidden-state mixing / memory-token prefixes. Temperature and static lambda are val-selected on corpus_v2 val.bin; gate is a logistic gate on retrieval features fit on the first half of val positions and checked on the second half.",
            "Controls: shuffled memory permutes store values keeping keys; null memory substitutes a uniform distribution; BM25 is the frozen baseline; in-store/LOBO/shuffled readout uses the frozen diagnostic episodic store of the six eval books.",
            "Paraphrase wrappers remain OOD for the raw-text cortex (frozen floor 0/144); reported honestly.",
        ],
    }
    Path(args.out).write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[smv2] wrote {args.out} elapsed={res['elapsed_seconds']}s verdict={verdict['verdict']}", flush=True)
    for fam in ("cloze_open", "cloze_mc", "paraphrase"):
        fo = results[fam]
        print(f"[smv2] {fam}:")
        for name in ("base_no_memory", "static_mix_tok", "static_mix_span",
                     "static_mix_rel", "calibrated_gate_rel", "shuffled_memory_rel",
                     "null_memory_uniform"):
            s = fo[name]
            print(f"   {name:22s} acc={s.get('acc')} nll/tok={s.get('nll_per_token_mean')} "
                  f"vs_base_acc={s.get('paired_diff_ci')} vs_base_nll={s.get('nll_delta_ci')}", flush=True)
    if instore:
        for c, v in instore["conditions"].items():
            print(f"[smv2] instore {c}: base_first={v['base_first_tok_acc']} "
                  f"base_nll={v['base_nll_per_token']} lam0.5={v['per_lam']['lam0.5']} "
                  f"copy={v['per_lam']['copy_top1']}", flush=True)


if __name__ == "__main__":
    main()
