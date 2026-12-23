"""retrieval_readout.py — retrieval-conditioned readout over a train-only context datastore.

Card t_60cbbe85: readout / memory-to-logits interface that generalises across
UNSEEN contexts (frozen general-semantics suite v1, unseen Gutenberg books).

Mechanism under test
--------------------
* Datastore (train-only): final-layer hidden states of the frozen 16k GELU cortex
  at positions sampled from ``corpus_v2/v2_16k/train.bin`` ONLY (values = the
  next token observed at that position; provenance = block index; the six frozen
  eval books never enter the store or any training data).
  Keys are unnormalised fp32-in-fp16 hidden states; ``cos`` mode l2-normalises
  them, ``white`` mode l2-normalises per-dimension standardised states (mean/sd
  fitted on the store rows only).
* Readout: probability-space kNN
      p_knn(y | prompt) = sum_j softmax_j(sim_j / T) * 1[value_j = y]
      p_mix(y)          = (1 - lam) * p_base(y) + lam * p_knn(y)
  over the top-K neighbours (default K=1024, store ~1.5M rows) — a large-store
  upgrade of semantic-memory v2's 63k-row / top-16 readout.
* Learned readout head: a logistic gate lam(f) over retrieval/base features
  (similarities, p_knn mass/entropy, base entropy, agreement, lexical frame
  match) fitted on held-out ``corpus_v2/v2_16k/val.bin`` positions (never the
  frozen suite), with a temperature x static-lambda grid selected on the first
  val half and checked on the second half.
* Optional candidate-level learned readout head (``--stage head``): logistic
  reranker over per-candidate features (base logprob, kNN mass, max neighbour
  similarity, train n-gram and unigram priors) trained on train-stream cloze-MC
  items only.
* Controls: shuffled targets (values permuted, keys unchanged), null memory
  (uniform distribution), lexical-frame-restricted retrieval ablation, and
  in-store / leave-one-book-out (LOBO) ceiling from the frozen diagnostic SDR
  store of the six eval books (oracle access, ceiling comparison only).

Stages (each GPU stage stays inside the 3-minute laptop cap):
  python3.13 retrieval_readout.py --stage store      # build train datastore (~60 s)
  python3.13 retrieval_readout.py --stage valdiag    # high-power held-out val diagnostic
  python3.13 retrieval_readout.py --stage suite      # frozen suite conditions/controls
  python3.13 retrieval_readout.py --stage instore    # in-store/LOBO ceiling (frozen store)
  python3.13 retrieval_readout.py --stage report     # final JSON + markdown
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
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import general_semantics as gs  # noqa: E402
from cortex_v2 import OwnCortex  # noqa: E402

STORE_PATH = ROOT / "cortex_v2" / "session" / "retrieval_store_16k.pt"
INSTORE_PATH = ROOT / "cortex_v2" / "session" / "episodic_memory_gs_unseen.pt"
OUT_PATH = ROOT / "retrieval_readout_results.json"

BLOCK = 256
MIN_POS = 8
ROWS_PER_BLOCK = BLOCK - MIN_POS - 1           # 247 rows per 256-token block
DEFAULT_BLOCKS = 6144                          # 1,517,568 rows
MIN_POS_VAL = 32
TOPK = 1024
TEMPS = (0.02, 0.05, 0.1, 0.2, 0.5)
LAMBDAS = (0.02, 0.05, 0.1, 0.2, 0.3, 0.5)
KEY_MODES = ("cos", "white")
SEED = gs.SEED
EPS = 1e-12


# ------------------------------------------------------------------ primitives

def l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x / (x.norm(dim=-1, keepdim=True).clamp_min(eps))


def softmax_weights(sims: torch.Tensor, temp: float) -> torch.Tensor:
    """Numerically safe softmax over neighbour similarities (fp32)."""
    s = sims.float()
    return torch.softmax((s - s.max(dim=-1, keepdim=True).values) / float(temp), dim=-1)


def sparse_knn_probs(vals: torch.Tensor, w: torch.Tensor, V: int) -> torch.Tensor:
    """Aggregate neighbour weights into a dense vocabulary distribution [Q, V]."""
    out = torch.zeros(vals.shape[0], int(V), device=vals.device, dtype=torch.float32)
    out.scatter_add_(1, vals.long(), w.float())
    return out


def mixture_probs(p_base: torch.Tensor, p_knn: torch.Tensor, lam) -> torch.Tensor:
    if not torch.is_tensor(lam):
        lam = torch.tensor(float(lam), device=p_base.device)
    lam = lam.to(device=p_base.device, dtype=torch.float32)
    if lam.dim() == 0:
        lam = lam.unsqueeze(0)
    if lam.dim() == 1:
        lam = lam.unsqueeze(-1)
    return (1.0 - lam) * p_base + lam * p_knn


def entropy_norm(p: torch.Tensor) -> torch.Tensor:
    """Shannon entropy of rows of p, normalised by log(V)."""
    V = p.shape[-1]
    q = p.clamp_min(EPS)
    return -(q * q.log()).sum(-1) / math.log(V)


def store_keys_for_mode(raw_keys: torch.Tensor, mu: torch.Tensor, sd: torch.Tensor,
                        mode: str) -> torch.Tensor:
    """Return fp16 keys for a key mode from unnormalised fp32/fp16 raw hidden states."""
    if mode == "cos":
        return l2norm(raw_keys.float()).half()
    if mode == "white":
        sd2 = sd.clamp_min(1e-6)
        return l2norm((raw_keys.float() - mu) / sd2).half()
    raise ValueError(f"unknown key mode {mode!r}")


def query_keys_for_mode(h: torch.Tensor, mu: torch.Tensor, sd: torch.Tensor,
                        mode: str) -> torch.Tensor:
    if mode == "cos":
        return l2norm(h.float()).half()
    if mode == "white":
        return l2norm((h.float() - mu) / sd.clamp_min(1e-6)).half()
    raise ValueError(f"unknown key mode {mode!r}")


def retrieve_topk(q_keys: torch.Tensor, store_keys: torch.Tensor, k: int = TOPK,
                  chunk: int = 32):
    """Top-k cosine similarities between query keys [Q,d] and store keys [N,d].

    fp16 matmul with fp32 accumulation (torch CUDA default); results returned as
    fp32 similarities and int64 indices.
    """
    Q = q_keys.shape[0]
    N = store_keys.shape[0]
    kk = min(int(k), N)
    sims_out = torch.empty(Q, kk, device=q_keys.device, dtype=torch.float32)
    idx_out = torch.empty(Q, kk, device=q_keys.device, dtype=torch.long)
    for i in range(0, Q, int(chunk)):
        q = q_keys[i:i + int(chunk)]
        s = torch.matmul(q, store_keys.t())          # fp16 in / fp16 out, fp32 accum
        v, j = s.topk(kk, dim=-1)
        sims_out[i:i + int(chunk)] = v.float()
        idx_out[i:i + int(chunk)] = j
    return sims_out, idx_out


# ------------------------------------------------------------ train datastore

def train_store_offsets(n_blocks: int, n_tokens: int) -> np.ndarray:
    offs = np.linspace(BLOCK, n_tokens - BLOCK - 1, int(n_blocks)).astype(np.int64)
    return np.unique(offs)


def build_train_store(cortex: OwnCortex, train_mm, device, n_blocks: int = DEFAULT_BLOCKS,
                      batch: int = 16, chunk_start: int = 0, chunk_end: int | None = None,
                      append: bool = False, store_path: Path = STORE_PATH,
                      seed: int = SEED, log=print) -> dict:
    """Build (or append to) the train-only contextual hidden-state datastore."""
    t0 = time.time()
    model = cortex.model.eval()
    offsets = train_store_offsets(n_blocks, len(train_mm))
    lo = int(chunk_start)
    hi = len(offsets) if chunk_end is None else min(int(chunk_end), len(offsets))
    if hi <= lo:
        raise ValueError(f"empty chunk range {lo}:{hi}")
    keys_parts, nxt_parts, prev_parts, blk_parts = [], [], [], []
    with torch.inference_mode():
        for b0 in range(lo, hi, int(batch)):
            b1 = min(b0 + int(batch), hi)
            offs = offsets[b0:b1]
            ids = np.stack([np.asarray(train_mm[o:o + BLOCK], dtype=np.int64) for o in offs])
            xb = torch.as_tensor(ids, dtype=torch.long, device=device)
            _lg, _loss, h = model(xb)                    # h [B, 256, d] post final norm
            hf = h[:, MIN_POS:BLOCK - 1].float().cpu().half()
            keys_parts.append(hf)
            prev_parts.append(torch.as_tensor(ids[:, MIN_POS:BLOCK - 1], dtype=torch.int16))
            nxt_parts.append(torch.as_tensor(ids[:, MIN_POS + 1:BLOCK], dtype=torch.int16))
            blk_parts.append(torch.arange(b0, b1, dtype=torch.int32).repeat_interleave(ROWS_PER_BLOCK))
            if b0 == lo or (b0 - lo) % (16 * int(batch)) == 0:
                log(f"[rr] store blocks {b1 - lo}/{hi - lo} rows={sum(k.shape[0] * k.shape[1] for k in keys_parts)} "
                    f"({time.time() - t0:.1f}s)")
    keys = torch.cat(keys_parts, 0).reshape(-1, cortex.d)
    nxt = torch.cat(nxt_parts, 0).reshape(-1)
    prev = torch.cat(prev_parts, 0).reshape(-1)
    blk = torch.cat(blk_parts, 0).reshape(-1)

    if append and store_path.exists():
        old = load_train_store(store_path, device="cpu")
        keys = torch.cat([old["keys"], keys], 0)
        nxt = torch.cat([old["nxt"], nxt], 0)
        prev = torch.cat([old["prev"], prev], 0)
        blk = torch.cat([old["block"], blk], 0)
        chunk_start = int(old["meta"].get("chunk_start", 0))

    block_ids = torch.unique(blk)

    # store-row statistics (float32, chunked) for the whitened key mode + shift info
    d = keys.shape[1]
    n = keys.shape[0]
    s1 = torch.zeros(d, dtype=torch.float64)
    s2 = torch.zeros(d, dtype=torch.float64)
    for i in range(0, n, 200_000):
        x = keys[i:i + 200_000].float().double()
        s1 += x.sum(0)
        s2 += (x * x).sum(0)
    mu = (s1 / n).float()
    var = (s2 / n - (s1 / n) ** 2).clamp_min(1e-8)
    sd = var.sqrt().float()

    store = {
        "keys": keys, "nxt": nxt, "prev": prev, "block": blk,
        "mu": mu, "sd": sd,
        "meta": {
            "schema": "retrieval_store_16k_v1",
            "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "cortex_sha256": gs.sha256_file(gs.CHECKPOINT),
            "cortex_params": int(sum(p.numel() for p in model.parameters())),
            "train_bin": gs.TRAIN_BIN.relative_to(ROOT).as_posix(),
            "train_bin_sha256": gs.sha256_file(gs.TRAIN_BIN),
            "source": "corpus_v2/v2_16k/train.bin ONLY (train-only; eval books never enter)",
            "rows": int(n), "d": int(d), "block": int(BLOCK), "min_pos": int(MIN_POS),
            "rows_per_block": int(ROWS_PER_BLOCK), "n_blocks": int(len(block_ids)),
            "chunk_start": int(chunk_start), "chunk_end": int(hi),
            "seed": int(seed),
            "key_norm_mean": round(float(keys.float().norm(dim=-1).mean()), 3),
            "mean_row_l2": round(float(mu.norm()), 4),
            "sd_median": round(float(sd.median()), 4),
        },
    }
    store_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(store, str(store_path))
    log(f"[rr] wrote {store_path} rows={n} blocks={len(block_ids)} d={d} "
        f"size_mb={store_path.stat().st_size / 1e6:.1f} in {time.time() - t0:.1f}s")
    return store


def load_train_store(store_path: Path = STORE_PATH, device="cpu") -> dict:
    st = torch.load(str(store_path), map_location="cpu", weights_only=False)
    if not isinstance(st, dict) or "keys" not in st:
        raise RuntimeError(f"bad train store at {store_path}")
    if st["meta"].get("schema") != "retrieval_store_16k_v1":
        raise RuntimeError("unexpected train store schema")
    if str(st["meta"].get("train_bin")).replace("\\", "/") != gs.TRAIN_BIN.relative_to(ROOT).as_posix():
        raise RuntimeError("train store source is not corpus_v2/v2_16k/train.bin")
    st["meta"]["train_bin"] = gs.TRAIN_BIN.relative_to(ROOT).as_posix()
    st["meta"]["n_blocks"] = int(torch.unique(st["block"]).numel())
    st["meta"]["rows"] = int(st["keys"].shape[0])
    return st


class Retriever:
    """Holds one key mode of the train datastore on the GPU for fast kNN queries."""

    def __init__(self, store: dict, mode: str, device, shuffled: bool = False,
                 shuffle_seed: int = SEED):
        self.mode = str(mode)
        self.device = device
        self.keys = store_keys_for_mode(store["keys"], store["mu"], store["sd"],
                                        self.mode).to(device)
        nxt = store["nxt"].long()
        prev = store["prev"].long()
        if shuffled:
            g = torch.Generator().manual_seed(int(shuffle_seed) + 17)
            perm = torch.randperm(nxt.shape[0], generator=g)
            nxt = nxt[perm]
            prev = prev[perm]
        self.nxt = nxt.to(device)
        self.prev = prev.to(device)
        self.block = store["block"].to(device)
        self.mu = store["mu"].to(device)
        self.sd = store["sd"].to(device)
        self.N = int(self.keys.shape[0])
        self.V = gs.VOCAB_SIZE

    def query_keys(self, h: torch.Tensor) -> torch.Tensor:
        return query_keys_for_mode(h, self.mu, self.sd, self.mode)

    def retrieve(self, h: torch.Tensor, k: int = TOPK, chunk: int = 32):
        q = self.query_keys(h)
        sims, idx = retrieve_topk(q, self.keys, k=k, chunk=chunk)
        return sims, idx


# ----------------------------------------------------------- readout features

GATE_FEATURES = [
    "top1_sim", "mean64_sim", "sim_margin_top1_mean64", "top1_top2_margin",
    "knn_entropy", "knn_top1_prob", "knn_mass_on_base_argmax",
    "base_entropy", "base_top1_prob", "argmax_agree", "frame_mass",
    "top1_frame_match",
]


class LambdaGate(nn.Module):
    """Logistic gate producing lam in [0, lam_max] from standardised features."""

    def __init__(self, d_feat: int, lam_max: float = 0.9):
        super().__init__()
        self.lam_max = float(lam_max)
        self.lin = nn.Linear(int(d_feat), 1)
        self.register_buffer("mu", torch.zeros(int(d_feat)))
        self.register_buffer("sd", torch.ones(int(d_feat)))

    def set_norm(self, x: torch.Tensor):
        self.mu.copy_(x.mean(0))
        self.sd.copy_(x.std(0).clamp_min(1e-6))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = (x - self.mu) / self.sd
        return self.lam_max * torch.sigmoid(self.lin(z).squeeze(-1))


def gate_features(sims: torch.Tensor, w: torch.Tensor, idx: torch.Tensor,
                  p_knn: torch.Tensor, p_base: torch.Tensor,
                  nxt: torch.Tensor, prev: torch.Tensor,
                  last_tok: torch.Tensor) -> torch.Tensor:
    """Per-query retrieval/base diagnostics for the learned readout gate."""
    s = sims.float()
    k = s.shape[1]
    s1 = s[:, 0]
    s2 = s[:, 1] if k > 1 else torch.zeros_like(s1)
    m64 = s[:, :min(64, k)].mean(-1)
    vals = nxt[idx.long()]
    pv = prev[idx.long()]
    p_knn_t1 = p_knn.topk(1, dim=-1)
    p_base_t1 = p_base.topk(1, dim=-1)
    agree = (p_knn_t1.indices[:, 0] == p_base_t1.indices[:, 0]).float()
    mass_base = p_knn.gather(1, p_base_t1.indices).squeeze(1)
    frame_mask = (pv == last_tok[:, None]).float()
    frame_mass = (w.float() * frame_mask).sum(-1)
    top1_frame = (pv[:, 0] == last_tok).float()
    feats = torch.stack([
        s1, m64, s1 - m64, s1 - s2,
        entropy_norm(p_knn), p_knn_t1.values[:, 0], mass_base,
        entropy_norm(p_base), p_base_t1.values[:, 0], agree,
        frame_mass, top1_frame,
    ], dim=-1)
    return torch.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)


# ---------------------------------------------------------- val calibration data

def val_block_offsets(n_blocks: int, n_tokens: int, start_frac: float = 0.05) -> np.ndarray:
    lo = int(n_tokens * start_frac)
    hi = n_tokens - BLOCK - 1
    return np.linspace(lo, hi, int(n_blocks)).astype(np.int64)


def gather_val_positions(cortex: OwnCortex, val_mm, device, offsets, stride: int = 2,
                         max_pos: int = 240, batch: int = 16):
    """Forward held-out val.bin blocks; return per-position base probs + hidden states.

    Returns dict with: h [M,d] (fp32, unnormalised), p_base [M,V] fp16, y [M],
    last_tok [M], block_idx [M], base_nll [M], base_correct [M].
    """
    model = cortex.model.eval()
    h_list, p_list, y_list, tok_list, blk_list = [], [], [], [], []
    pos = list(range(MIN_POS_VAL, int(max_pos), int(stride)))
    with torch.inference_mode():
        for b0 in range(0, len(offsets), int(batch)):
            offs = offsets[b0:b0 + int(batch)]
            ids = np.stack([np.asarray(val_mm[o:o + BLOCK], dtype=np.int64) for o in offs])
            xb = torch.as_tensor(ids, dtype=torch.long, device=device)
            logits, _loss, h = model(xb)                    # [B,256,V], [B,256,d]
            lg = logits.float()[:, pos]                     # [B,P,V]
            lp = torch.log_softmax(lg, dim=-1)
            pr = torch.exp(lp)
            yb = torch.as_tensor(ids[:, [p + 1 for p in pos]], dtype=torch.long, device=device)
            for i in range(xb.shape[0]):
                h_list.append(h[i, pos].float().cpu())
                p_list.append(pr[i].cpu())
                y_list.append(yb[i].cpu())
                tok_list.append(torch.as_tensor(ids[i, pos], dtype=torch.long))
                blk_list.append(torch.full((len(pos),), b0 + i, dtype=torch.long))
    h = torch.cat(h_list, 0)
    p_base = torch.cat(p_list, 0)
    y = torch.cat(y_list, 0)
    last_tok = torch.cat(tok_list, 0)
    block_idx = torch.cat(blk_list, 0)
    lp_y = torch.log(p_base.float().gather(1, y[:, None]).squeeze(1).clamp_min(EPS))
    return {"h": h, "p_base": p_base, "y": y, "last_tok": last_tok,
            "block_idx": block_idx, "base_nll": -lp_y,
            "base_correct": (p_base.float().argmax(-1) == y).long()}


def cluster_bootstrap_ci(block_idx: np.ndarray, deltas: np.ndarray, n_boot: int = 2000,
                         seed: int = 1234):
    """Cluster bootstrap (resample blocks) CI for the mean of deltas."""
    blocks = np.unique(block_idx)
    if len(blocks) == 0:
        return [0.0, 0.0]
    sums, cnts = {}, {}
    for b in blocks:
        m = block_idx == b
        sums[b] = float(np.sum(deltas[m]))
        cnts[b] = int(np.sum(m))
    rng = np.random.RandomState(int(seed))
    vals = np.empty(int(n_boot), dtype=np.float64)
    bl = list(blocks)
    for i in range(int(n_boot)):
        pick = [bl[j] for j in rng.randint(0, len(bl), size=len(bl))]
        s = sum(sums[b] for b in pick)
        c = sum(cnts[b] for b in pick)
        vals[i] = s / max(c, 1)
    return [round(float(np.quantile(vals, 0.025)), 5), round(float(np.quantile(vals, 0.975)), 5)]


def eval_val_grid(sims, idx, nxt, p_base, y, V, temps=TEMPS, lambdas=LAMBDAS,
                  chunk: int = 512, block_idx=None):
    """Mean NLL/top-1 on val positions for a grid of (T, lam), plus base rows."""
    N = y.shape[0]
    p_base_y = p_base.gather(1, y[:, None]).squeeze(1).float()
    base_nll = -torch.log(p_base_y.clamp_min(EPS))
    base_correct = (p_base.argmax(-1) == y)
    out = {}
    for T in temps:
        nlls = {lam: torch.empty(N, dtype=torch.float32) for lam in (0.0,) + tuple(lambdas)}
        corr = {lam: torch.zeros(N, dtype=torch.float32) for lam in (0.0,) + tuple(lambdas)}
        for i in range(0, N, int(chunk)):
            sl = slice(i, min(i + int(chunk), N))
            w = softmax_weights(sims[sl], T)
            vals = nxt[idx[sl].long()]
            pk = sparse_knn_probs(vals, w, V)
            py = pk.gather(1, y[sl, None]).squeeze(1)
            nlls[0.0][sl] = base_nll[sl]
            corr[0.0][sl] = base_correct[sl].float()
            for lam in lambdas:
                pm = (1.0 - lam) * p_base[sl].float() + lam * pk
                nlls[lam][sl] = -torch.log(pm.gather(1, y[sl, None]).squeeze(1).clamp_min(EPS))
                corr[lam][sl] = (pm.argmax(-1) == y[sl]).float()
        entry = {"grid": {}}
        for lam in (0.0,) + tuple(lambdas):
            e = {"nll": round(float(nlls[lam].mean()), 5),
                 "acc": round(float(corr[lam].mean()), 5)}
            if block_idx is not None and lam != 0.0:
                dn = (-(nlls[lam] - base_nll)).numpy()
                da = (corr[lam] - base_correct.float()).numpy()
                e["dnll_vs_base"] = round(float(dn.mean()), 5)
                e["dnll_ci"] = cluster_bootstrap_ci(block_idx, dn)
                e["dacc_vs_base"] = round(float(da.mean()), 5)
                e["dacc_ci"] = cluster_bootstrap_ci(block_idx, da)
            entry["grid"][f"{lam:g}"] = e
        out[f"T={T:g}"] = entry
    out["base"] = {"nll": round(float(base_nll.mean()), 5),
                   "acc": round(float(base_correct.float().mean()), 5), "n": int(N)}
    return out


def select_temperature_lambda(grid_out):
    """Pick (T, lam>0) with lowest mean NLL; ties broken by larger lam."""
    best = None
    for tkey, entry in grid_out.items():
        if not tkey.startswith("T="):
            continue
        T = float(tkey.split("=")[1])
        for lkey, e in entry["grid"].items():
            lam = float(lkey)
            if lam <= 0:
                continue
            if best is None or e["nll"] < best[0] - 1e-6:
                best = (e["nll"], T, lam)
    return {"best_T": best[1], "best_lambda": best[2], "best_nll": best[0]} if best else None


def fit_val_gate(sims, w, idx, nxt, prev, p_base, y, last_tok, steps: int = 300,
                 lr: float = 0.05, reg: float = 0.5, seed: int = SEED):
    """Fit LambdaGate by CE of p_mix on the given val slice (L2 on weights for stability)."""
    V = p_base.shape[1]
    with torch.no_grad():
        vals = nxt[idx.long()]
        pk = sparse_knn_probs(vals, w, V)
        feats = gate_features(sims, w, idx, pk, p_base.float(), nxt, prev, last_tok)
        p_base_y = p_base.float().gather(1, y[:, None]).squeeze(1)
        pk_y = pk.gather(1, y[:, None]).squeeze(1)
    gate = LambdaGate(feats.shape[-1]).to(sims.device)
    gate.set_norm(feats[: max(len(y) // 2, 1)])
    with torch.no_grad():
        gate.lin.bias.fill_(-2.0)
    opt = torch.optim.Adam(gate.parameters(), lr=float(lr))
    for _ in range(int(steps)):
        opt.zero_grad()
        lam = gate(feats)
        p = (1 - lam) * p_base_y + lam * pk_y
        loss = -torch.log(p.clamp_min(EPS)).mean() + float(reg) * (gate.lin.weight ** 2).mean()
        loss.backward()
        opt.step()
    return gate.eval().to(sims.device), feats


@torch.no_grad()
def gate_eval_positions(gate: LambdaGate, sims, w, idx, nxt, prev, p_base, y, last_tok,
                        chunk: int = 512):
    """Return per-position NLL / correctness under the fitted gate."""
    V = p_base.shape[1]
    N = y.shape[0]
    dev = p_base.device
    nll = torch.empty(N, dtype=torch.float32, device=dev)
    corr = torch.zeros(N, dtype=torch.float32, device=dev)
    p_base_y = p_base.gather(1, y[:, None]).squeeze(1).float()
    for i in range(0, N, int(chunk)):
        sl = slice(i, min(i + int(chunk), N))
        vals = nxt[idx[sl].long()]
        pk = sparse_knn_probs(vals, w[sl], V)
        feats = gate_features(sims[sl], w[sl], idx[sl], pk, p_base[sl].float(),
                              nxt, prev, last_tok[sl])
        lam = gate(feats.to(next(gate.parameters()).device))
        pm = (1 - lam.unsqueeze(-1)) * p_base[sl].float() + lam.unsqueeze(-1) * pk
        nll[sl] = -torch.log(pm.gather(1, y[sl, None]).squeeze(1).clamp_min(EPS))
        corr[sl] = (pm.argmax(-1) == y[sl]).float()
    return nll, corr


# --------------------------------------------------------- calibration driver

def calibrate_readout(cortex: OwnCortex, store: dict, val_mm, device,
                      n_calib_blocks: int = 10, n_check_blocks: int = 10,
                      stride: int = 2, log=print) -> dict:
    """Select key mode / temperature / static lambda and fit the gate on val.bin."""
    t0 = time.time()
    V = int(cortex.V)
    offsets = val_block_offsets(n_calib_blocks + n_check_blocks, len(val_mm))
    data = gather_val_positions(cortex, val_mm, device, offsets, stride=stride)
    nb = n_calib_blocks
    cal_mask = data["block_idx"] < nb
    chk_mask = ~cal_mask
    out = {"val_positions": int(data["y"].shape[0]),
           "calib_positions": int(cal_mask.sum()), "check_positions": int(chk_mask.sum()),
           "key_modes": {}, "gate_features": list(GATE_FEATURES)}
    for mode in KEY_MODES:
        ret = Retriever(store, mode, device)
        sims, idx = ret.retrieve(data["h"].to(device))
        calib_grid = _calib_grid_summary(sims, idx, ret.nxt, data, cal_mask, device, V)
        sel = select_temperature_lambda(calib_grid)
        T, lam = float(sel["best_T"]), float(sel["best_lambda"])
        # check-half metrics for base, static, gate
        base_nll = data["base_nll"]
        chk = chk_mask
        s_c, i_c = sims[chk].to(device), idx[chk].to(device)
        w_c = softmax_weights(s_c, T)
        pk_c = sparse_knn_probs(ret.nxt[i_c.long()], w_c, V)
        y_c = data["y"][chk].to(device)
        pbc = data["p_base"][chk].to(device).float()
        nll_static = -torch.log(mixture_probs(pbc, pk_c, lam).gather(1, y_c[:, None]).squeeze(1).clamp_min(EPS))
        corr_static = (mixture_probs(pbc, pk_c, lam).argmax(-1) == y_c).float()
        # gate fit on calib half
        s_k, i_k = sims[cal_mask].to(device), idx[cal_mask].to(device)
        w_k = softmax_weights(s_k, T)
        gate, _feats = fit_val_gate(s_k, w_k, i_k, ret.nxt, ret.prev,
                                    data["p_base"][cal_mask].to(device),
                                    data["y"][cal_mask].to(device),
                                    data["last_tok"][cal_mask].to(device))
        nll_gate, corr_gate = gate_eval_positions(gate, s_c, w_c, i_c, ret.nxt, ret.prev,
                                                  data["p_base"][chk].to(device), y_c,
                                                  data["last_tok"][chk].to(device))
        blk = data["block_idx"][chk].numpy()
        out["key_modes"][mode] = {
            "selected": {"T": T, "lambda": lam},
            "calib_temp_lambda_grid": {tk: {lk: round(v["nll"], 5)
                                            for lk, v in te["grid"].items()}
                                       for tk, te in calib_grid.items()},
            "check": {
                "n": int(chk.sum()),
                "base": {"nll": round(float(base_nll[chk].mean()), 5),
                         "acc": round(float(data["base_correct"][chk].float().mean()), 5)},
                "static_mix": {"nll": round(float(nll_static.mean()), 5),
                               "acc": round(float(corr_static.mean()), 5),
                               "dnll_vs_base": round(float(-(nll_static.mean() - base_nll[chk].to(device).mean())), 5),
                               "dnll_ci": cluster_bootstrap_ci(blk, (-(nll_static - base_nll[chk].to(device))).cpu().numpy()),
                               "dacc_vs_base": round(float((corr_static - data["base_correct"][chk].to(device).float()).mean()), 5)},
                "gate": {"nll": round(float(nll_gate.mean()), 5),
                         "acc": round(float(corr_gate.mean()), 5),
                         "dnll_vs_base": round(float(-(nll_gate.mean() - base_nll[chk].to(device).mean())), 5),
                         "dnll_ci": cluster_bootstrap_ci(blk, (-(nll_gate - base_nll[chk].to(device))).cpu().numpy()),
                         "dacc_vs_base": round(float((corr_gate - data["base_correct"][chk].float().to(device)).mean()), 5),
                         "lambda_mean": round(float(gate(
                             gate_features(s_c, w_c, i_c, pk_c, pbc, ret.nxt, ret.prev,
                                           data["last_tok"][chk].to(device))).detach().mean()), 4)},
            },
            "gate_weights": {name: round(float(x), 4) for name, x in
                             zip(GATE_FEATURES, gate.lin.weight.detach().cpu().flatten().tolist())},
            "gate_bias": round(float(gate.lin.bias.detach().cpu()), 4),
            "gate_mu": [round(float(x), 5) for x in gate.mu.cpu().tolist()],
            "gate_sd": [round(float(x), 5) for x in gate.sd.cpu().tolist()],
        }
        out["key_modes"][mode]["calib_grid_full"] = None
        log(f"[rr] calib {mode}: T={T} lam={lam} check base_nll={out['key_modes'][mode]['check']['base']['nll']} "
            f"static_nll={out['key_modes'][mode]['check']['static_mix']['nll']} "
            f"gate_nll={out['key_modes'][mode]['check']['gate']['nll']} ({time.time() - t0:.1f}s)")
    # choose primary mode by check-half NLL of the *gate* condition (fixed before suite eval)
    best_mode = min(KEY_MODES, key=lambda m: out["key_modes"][m]["check"]["gate"]["nll"])
    out["primary_mode"] = best_mode
    out["selection_rule"] = ("temperature x static lambda selected on calib half of val.bin; "
                             "gate fit on calib half; primary key mode = lowest gate check-half NLL")
    out["seconds"] = round(time.time() - t0, 2)
    return out, data


def _calib_grid_summary(sims, idx, nxt, data, cal_mask, device, V):
    """Mean calib-half NLL per (T, lam) for reporting."""
    s_k = sims[cal_mask].to(device)
    i_k = idx[cal_mask].to(device)
    y_k = data["y"][cal_mask].to(device)
    p_k = data["p_base"][cal_mask].to(device).float()
    out = {}
    for T in TEMPS:
        w = softmax_weights(s_k, T)
        vals = nxt[i_k.long()]
        pk = sparse_knn_probs(vals, w, V)
        entry = {"grid": {}}
        for lam in (0.0,) + LAMBDAS:
            pm = mixture_probs(p_k, pk, lam)
            nll = float(-torch.log(pm.gather(1, y_k[:, None]).squeeze(1).clamp_min(EPS)).mean())
            entry["grid"][f"{lam:g}"] = {"nll": nll}
        out[f"T={T:g}"] = entry
    return out


# ------------------------------------------------------------- val diagnostic

def content_word_mask(y: torch.Tensor) -> torch.Tensor:
    """True where the gold token decodes to a ' word' lowercase alphabetic content token."""
    tok = gs.get_tokenizer()
    uniq = torch.unique(y).tolist()
    ok = {}
    for t in uniq:
        s = tok.decode([int(t)])
        w = s.strip()
        ok[int(t)] = bool(s.startswith(" ") and w.isascii() and w.isalpha() and w.islower()
                          and len(w) >= 5 and w not in gs.STOP)
    return torch.as_tensor([ok[int(t)] for t in y.tolist()])


@torch.no_grad()
def val_condition_report(data, sims, idx, nxt, prev, V, T, lam, gate, mask, device,
                         null: bool = False, chunk: int = 512) -> dict:
    """NLL / top-1 of base, static mix and gate on a val subset, with cluster CIs."""
    pos = torch.nonzero(torch.as_tensor(mask), as_tuple=True)[0]
    n = int(pos.numel())
    s = sims[pos].to(device)
    i = idx[pos].to(device)
    y = data["y"][pos].to(device)
    pbase = data["p_base"][pos].to(device).float()
    lt = data["last_tok"][pos].to(device)
    blk = data["block_idx"][pos].numpy()
    base_nll = data["base_nll"][pos].numpy()
    base_acc = data["base_correct"][pos].float().numpy()
    nll_s = torch.empty(n, dtype=torch.float32)
    corr_s = torch.empty(n, dtype=torch.float32)
    nll_g = torch.empty(n, dtype=torch.float32)
    corr_g = torch.empty(n, dtype=torch.float32)
    for a in range(0, n, int(chunk)):
        sl = slice(a, min(a + int(chunk), n))
        if null:
            pk = torch.full((sl.stop - sl.start, V), 1.0 / V, device=device, dtype=torch.float32)
            w_chunk = torch.full_like(s[sl], 1.0 / V)
        else:
            w_chunk = softmax_weights(s[sl], T)
            pk = sparse_knn_probs(nxt[i[sl].long()], w_chunk, V)
        pm = mixture_probs(pbase[sl], pk, lam)
        nll_s[sl] = -torch.log(pm.gather(1, y[sl, None]).squeeze(1).clamp_min(EPS))
        corr_s[sl] = (pm.argmax(-1) == y[sl]).float()
        if gate is not None:
            if null:
                pk_n = torch.full_like(pk, 1.0 / V)
                feats = gate_features(s[sl], w_chunk, i[sl], pk_n, pbase[sl], nxt, prev, lt[sl])
                lam_g = gate(feats)
                pm_g = (1 - lam_g.unsqueeze(-1)) * pbase[sl] + lam_g.unsqueeze(-1) * pk_n
            else:
                feats = gate_features(s[sl], w_chunk, i[sl], pk, pbase[sl], nxt, prev, lt[sl])
                lam_g = gate(feats)
                pm_g = (1 - lam_g.unsqueeze(-1)) * pbase[sl] + lam_g.unsqueeze(-1) * pk
            nll_g[sl] = -torch.log(pm_g.gather(1, y[sl, None]).squeeze(1).clamp_min(EPS))
            corr_g[sl] = (pm_g.argmax(-1) == y[sl]).float()

    def pack(nll, corr):
        nll_np = nll.cpu().numpy()
        acc_np = corr.cpu().numpy()
        dn = -(nll_np - base_nll)
        da = acc_np - base_acc
        return {
            "n": n, "nll": round(float(nll_np.mean()), 5), "acc": round(float(acc_np.mean()), 5),
            "dnll_vs_base": round(float(dn.mean()), 5),
            "dnll_ci": cluster_bootstrap_ci(blk, dn),
            "dacc_vs_base": round(float(da.mean()), 5),
            "dacc_ci": cluster_bootstrap_ci(blk, da),
        }

    out = {"base": {"n": n, "nll": round(float(base_nll.mean()), 5),
                    "acc": round(float(base_acc.mean()), 5)},
           "static": pack(nll_s, corr_s)}
    if gate is not None:
        out["gate"] = pack(nll_g, corr_g)
    return out


def stage_valdiag(args):
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tasks_sha = gs.sha256_file(gs.TASKS_PATH)
    ck_sha = gs.sha256_file(gs.CHECKPOINT)
    cortex = OwnCortex(gs.CHECKPOINT, device=dev)
    model = cortex.model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    V = int(cortex.V)
    store = load_train_store(STORE_PATH)
    print(f"[rr] valdiag store rows={store['meta']['rows']} d={store['meta']['d']} V={V} ({time.time() - t0:.1f}s)", flush=True)
    val_mm = np.memmap(gs.VAL_BIN, dtype=np.uint16, mode="r")
    n_blocks = int(args.val_blocks)
    offsets = val_block_offsets(n_blocks, len(val_mm))
    data = gather_val_positions(cortex, val_mm, dev, offsets, stride=int(args.stride),
                                max_pos=int(args.val_max_pos))
    print(f"[rr] val positions={data['y'].shape[0]} blocks={n_blocks} ({time.time() - t0:.1f}s)", flush=True)
    blocks = sorted(set(int(b) for b in data["block_idx"].tolist()))
    mid = blocks[len(blocks) // 2]
    cal_mask = (data["block_idx"] < mid)
    chk_mask = ~cal_mask
    cword = content_word_mask(data["y"])
    print(f"[rr] content-word positions={int(cword.sum())}", flush=True)

    res = {"n_positions": int(data["y"].shape[0]), "n_blocks": n_blocks,
           "stride": int(args.stride), "max_pos": int(args.val_max_pos),
           "calib_blocks": int(len(blocks) // 2), "check_blocks": int(len(blocks) - len(blocks) // 2),
           "block_split": int(mid), "content_word_positions": int(cword.sum()),
           "mode_results": {}, "controls": {}}
    cached = {}
    nxt_cpu = prev_cpu = None
    for mode in KEY_MODES:
        ret = Retriever(store, mode, dev)
        sims, idx = ret.retrieve(data["h"].to(dev), chunk=int(args.chunk))
        if mode == KEY_MODES[0]:
            nxt_cpu, prev_cpu = ret.nxt.cpu(), ret.prev.cpu()
        calib_grid = _calib_grid_summary(sims, idx, ret.nxt, data, cal_mask, dev, V)
        sel = select_temperature_lambda(calib_grid)
        T, lam = float(sel["best_T"]), float(sel["best_lambda"])
        s_k, i_k = sims[cal_mask].to(dev), idx[cal_mask].to(dev)
        gate, _ = fit_val_gate(s_k, softmax_weights(s_k, T), i_k, ret.nxt, ret.prev,
                              data["p_base"][cal_mask].to(dev),
                              data["y"][cal_mask].to(dev),
                              data["last_tok"][cal_mask].to(dev))
        rep_chk = val_condition_report(data, sims, idx, ret.nxt, ret.prev, V, T, lam, gate,
                                       chk_mask, dev)
        rep_cw = val_condition_report(data, sims, idx, ret.nxt, ret.prev, V, T, lam, gate,
                                      chk_mask & cword, dev)
        res["mode_results"][mode] = {
            "selected": {"T": T, "lambda": lam},
            "calib_grid": {tk: {lk: round(v["nll"], 5) for lk, v in te["grid"].items()}
                           for tk, te in calib_grid.items()},
            "check": rep_chk,
            "check_content_word": rep_cw,
        }
        cached[mode] = (sims.cpu(), idx.cpu())
        del ret
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"[rr] valdiag {mode}: T={T} lam={lam} check base_nll={rep_chk['base']['nll']} "
              f"static={rep_chk['static']['nll']} gate={rep_chk['gate']['nll']} ({time.time() - t0:.1f}s)", flush=True)

    primary = min(KEY_MODES, key=lambda m: res["mode_results"][m]["check"]["gate"]["nll"])
    res["primary_mode"] = primary
    res["selection_rule"] = "primary mode = lowest gate check-half NLL on held-out val.bin"
    T = res["mode_results"][primary]["selected"]["T"]
    lam = res["mode_results"][primary]["selected"]["lambda"]
    sims, idx = cached[primary]
    nxt, prev = nxt_cpu.to(dev), prev_cpu.to(dev)
    s_k, i_k = sims[cal_mask].to(dev), idx[cal_mask].to(dev)
    gate_p, _ = fit_val_gate(s_k, softmax_weights(s_k, T), i_k, nxt, prev,
                            data["p_base"][cal_mask].to(dev),
                            data["y"][cal_mask].to(dev),
                            data["last_tok"][cal_mask].to(dev))
    # controls at the primary config: shuffled values (same keys; perm seeded like Retriever), null uniform
    g = torch.Generator().manual_seed(SEED + 17)
    perm = torch.randperm(nxt.shape[0], generator=g)
    nxt_sh, prev_sh = nxt[perm.to(dev)], prev[perm.to(dev)]
    res["controls"] = {
        "shuffled_targets_check": val_condition_report(
            data, sims, idx, nxt_sh, prev_sh, V, T, lam, gate_p, chk_mask, dev),
        "null_uniform_check": val_condition_report(
            data, sims, idx, nxt, prev, V, T, lam, gate_p, chk_mask, dev, null=True),
        "shuffled_targets_content_word": val_condition_report(
            data, sims, idx, nxt_sh, prev_sh, V, T, lam, gate_p, chk_mask & cword, dev),
        "null_uniform_content_word": val_condition_report(
            data, sims, idx, nxt, prev, V, T, lam, gate_p, chk_mask & cword, dev, null=True),
    }
    res["seconds"] = round(time.time() - t0, 2)
    res["frozen_protocol"] = {"tasks_sha256": tasks_sha, "tasks_unchanged": gs.sha256_file(gs.TASKS_PATH) == tasks_sha,
                              "cortex_sha256": ck_sha, "cortex_unchanged": gs.sha256_file(gs.CHECKPOINT) == ck_sha}
    save_section("val_diagnostic", res)
    print(f"[rr] valdiag primary={primary} done ({time.time() - t0:.1f}s)", flush=True)
    for k in ("shuffled_targets_check", "null_uniform_check"):
        c = res["controls"][k]
        print(f"[rr] ctrl {k}: static={c['static']} gate={c['gate']}", flush=True)


# --------------------------------------------------------------- frozen suite

def load_frozen_suite():
    tasks = [json.loads(l) for l in gs.TASKS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    meta = json.loads(gs.TASKS_META_PATH.read_text(encoding="utf-8"))
    sha = gs.sha256_file(gs.TASKS_PATH)
    if sha != meta.get("tasks_sha256"):
        raise RuntimeError(f"frozen task sha {sha[:12]} != meta {str(meta.get('tasks_sha256'))[:12]}")
    baselines = json.loads(gs.RESULTS_PATH.read_text(encoding="utf-8"))
    return tasks, meta, baselines, sha


def build_prompt_cache(model, tasks, device, log=print):
    """Base hidden state + p_base for every unique suite prompt (read-only use)."""
    t0 = time.time()
    prompts = {}
    for t in tasks:
        if t["family"] in ("cloze_open", "cloze_mc", "paraphrase"):
            prompts.setdefault(tuple(gs.encode(t["prompt"])), t["id"])
    cache = {}
    with torch.inference_mode():
        for pid in prompts:
            ids = torch.tensor(list(pid), dtype=torch.long, device=device)
            h, lg = model.hidden_logits(ids)
            p = torch.softmax(lg[-1].float(), dim=-1)
            cache[pid] = {"h_last": h[-1].float().cpu(), "p_base": p.cpu()}
    log(f"[rr] base prompt cache: {len(cache)} unique prompts in {time.time() - t0:.1f}s")
    return cache


def open_rest_info(model, cache, pid, aid):
    k = ("openrest", tuple(pid), tuple(aid))
    if k not in cache:
        from semantic_memory_v2 import span_base_logprobs
        rest = span_base_logprobs(model, list(pid), list(aid)) or []
        if len(aid) > 1:
            seq = list(pid) + list(aid[:-1])
            _h, lg = model.hidden_logits(seq)
            pr = lg[len(pid):len(pid) + len(aid) - 1].float().argmax(-1).tolist()
        else:
            pr = []
        cache[k] = (rest, [int(x) for x in pr])
    return cache[k]


def mc_rest_info(model, cache, pid, cid):
    k = ("mcrest", tuple(pid), tuple(cid))
    if k not in cache:
        from semantic_memory_v2 import candidate_rest_logprobs
        cache[k] = candidate_rest_logprobs(model, list(pid), list(cid)) or []
    return cache[k]


def precompute_retrieval(base_cache, ret: Retriever, T: float, device, chunk: int = 64):
    """Top-k neighbours + softmax weights per prompt key for one key mode / T."""
    keys = list(base_cache.keys())
    if not keys:
        return {}
    h = torch.stack([base_cache[k]["h_last"] for k in keys]).to(device)
    sims, idx = ret.retrieve(h, chunk=chunk)
    w = softmax_weights(sims, T)
    return {k: {"sims": sims[i:i + 1], "idx": idx[i:i + 1], "w": w[i:i + 1]}
            for i, k in enumerate(keys)}


def score_family_condition(model, tasks, family, base_cache, ret_cache, V, device,
                           lam: float = 0.0, gate=None, nxt=None, prev=None,
                           null: bool = False, family_key: str | None = None):
    """Score one frozen family under a memory condition (lam=0 -> base LM)."""
    rows = []
    with torch.inference_mode():
        for t in tasks:
            pid = tuple(gs.encode(t["prompt"]))
            bc = base_cache[pid]
            p_base = bc["p_base"].to(device).float().unsqueeze(0)
            if ret_cache is None or (lam == 0.0 and gate is None):
                p_mix = p_base[0]
            else:
                rc = ret_cache[pid]
                sims, idx, w = rc["sims"], rc["idx"], rc["w"]
                if null:
                    pk = torch.full((1, V), 1.0 / V, device=device, dtype=torch.float32)
                else:
                    pk = sparse_knn_probs(nxt[idx[0].long()].unsqueeze(0), w, V)
                if gate is not None:
                    last_tok = torch.tensor([int(pid[-1])], device=device)
                    feats = gate_features(sims, w, idx, pk, p_base, nxt, prev, last_tok)
                    lam_eff = gate(feats)
                else:
                    lam_eff = float(lam)
                p_mix = mixture_probs(p_base, pk, lam_eff)[0]
            logp = torch.log(p_mix.clamp_min(EPS))

            if family == "cloze_mc":
                cids = [gs.encode(c) for c in t["candidates"]]
                c_nlls = []
                for cid in cids:
                    nll_c = float(-logp[cid[0]])
                    nll_c += -sum(mc_rest_info(model, base_cache, pid, cid))
                    c_nlls.append(nll_c)
                pred = int(min(range(len(c_nlls)), key=lambda j: c_nlls[j] / max(len(cids[j]), 1)))
                ans = int(t["answer"])
                rows.append({
                    "id": t["id"], "book": t["book"], "family": family,
                    "correct": int(pred == ans),
                    "nll": c_nlls[ans], "n_tokens": len(cids[ans]),
                    "nll_per_token": c_nlls[ans] / max(len(cids[ans]), 1),
                    "pred_id": pred, "pred": t["candidates"][pred].strip(),
                    "gold": t["candidates"][ans].strip(),
                })
            else:
                aid = gs.encode(t["answer"])
                rest, pred_rest = open_rest_info(model, base_cache, pid, aid)
                nll = float(-logp[aid[0]]) - sum(rest)
                first_pred = int(p_mix.argmax().item())
                first_ok = int(first_pred == int(aid[0]))
                pred_ids = [first_pred] + (pred_rest if len(aid) > 1 else [])
                span_ok = int(pred_ids == [int(x) for x in aid])
                row = {
                    "id": t["id"], "book": t["book"], "family": family,
                    "correct": span_ok, "first_token_top1": first_ok,
                    "nll": nll, "n_tokens": len(aid),
                    "nll_per_token": nll / max(len(aid), 1),
                    "pred_id": first_pred, "pred": gs.decode(pred_ids),
                }
                if family == "paraphrase":
                    row["variant"] = t.get("variant")
                    row["item_id"] = t.get("item_id")
                rows.append(row)
    return rows


def _breakdown(rows_by_id, tasks_by_id, group_fn, base_by_id=None):
    groups = {}
    for tid, r in rows_by_id.items():
        g = group_fn(tasks_by_id[tid])
        groups.setdefault(g, []).append(r)
    out = {}
    for g, rs in groups.items():
        k = sum(int(x["correct"]) for x in rs)
        n = len(rs)
        e = {"n": n, "k": k, "acc": round(k / max(n, 1), 4),
             "wilson": gs.wilson(k, n),
             "mde_pp_approx": gs.mde_pp(k / max(n, 1), n),
             "nll_per_token": round(float(np.mean([x["nll_per_token"] for x in rs])), 4)}
        if base_by_id is not None:
            up = sum(1 for x in rs if x["correct"] > base_by_id[x["id"]]["correct"])
            dn = sum(1 for x in rs if x["correct"] < base_by_id[x["id"]]["correct"])
            e["flips_up"], e["flips_down"] = up, dn
            e["mcnemar_p"] = round(gs.mcnemar_exact(up, dn), 4)
        out[g] = e
    return out


def summarize_condition(rows, base_rows, tasks_by_id, counts, thresholds) -> dict:
    """Full stats block required by the card: Wilson, McNemar, bootstrap CI, MDE, breakdowns."""
    from semantic_memory_v2 import compare_rows as smv2_compare
    base_by_id = {r["id"]: r for r in base_rows}
    rows_by_id = {r["id"]: r for r in rows}
    n = len(rows)
    k = sum(int(r["correct"]) for r in rows)
    out = {"n": n, "k": k, "acc": round(k / max(n, 1), 4),
           "acc_wilson": gs.wilson(k, n),
           "mde_pp_approx": gs.mde_pp(k / max(n, 1), n),
           "nll_per_token_mean": round(float(np.mean([r["nll_per_token"] for r in rows])), 5),
           "vs_base": smv2_compare(rows, base_rows, "correct")}
    dn = np.asarray([r["nll_per_token"] - base_by_id[r["id"]]["nll_per_token"] for r in rows], dtype=float)
    out["per_task_nll_vs_base"] = {
        "n_improved": int((dn < 0).sum()), "n_worse": int((dn > 0).sum()),
        "mean_delta": round(float(dn.mean()), 5), "median_delta": round(float(np.median(dn)), 5),
        "q10": round(float(np.quantile(dn, 0.10)), 5), "q90": round(float(np.quantile(dn, 0.90)), 5),
        "min": round(float(dn.min()), 4), "max": round(float(dn.max()), 4)}
    if any("first_token_top1" in r for r in rows):
        kf = sum(int(r["first_token_top1"]) for r in rows)
        out.update({"first_token_k": kf, "first_token_acc": round(kf / max(n, 1), 4),
                    "first_token_wilson": gs.wilson(kf, n),
                    "first_token_vs_base": smv2_compare(rows, base_rows, "first_token_top1")})
    # per book
    books = sorted({r["book"] for r in rows})
    out["per_book"] = {}
    for b in books:
        rs = [r for r in rows if r["book"] == b]
        out["per_book"][b] = {"n": len(rs),
                              "acc": round(float(np.mean([r["correct"] for r in rs])), 4),
                              "nll_per_token": round(float(np.mean([r["nll_per_token"] for r in rs])), 4)}
    # mandatory breakdowns: answer length 1 vs 2-3, train-frequency quartile
    from diagnose_general_semantics import freq_quartile
    out["by_answer_tokens"] = _breakdown(
        rows_by_id, tasks_by_id,
        lambda t: "1" if int(t.get("answer_tokens") or 1) == 1 else "2-3", base_by_id)
    out["by_train_freq_quartile"] = _breakdown(
        rows_by_id, tasks_by_id,
        lambda t: freq_quartile(t, counts, thresholds), base_by_id)
    return out


def gate_from_calib(entry: dict, device) -> LambdaGate:
    g = LambdaGate(len(GATE_FEATURES))
    w = [float(entry["gate_weights"][name]) for name in GATE_FEATURES]
    with torch.no_grad():
        g.lin.weight.copy_(torch.tensor(w).view(1, -1))
        g.lin.bias.fill_(float(entry["gate_bias"]))
        g.mu.copy_(torch.tensor([float(x) for x in entry["gate_mu"]]))
        g.sd.copy_(torch.tensor([float(x) for x in entry["gate_sd"]]))
    return g.eval().to(device)


def stage_suite(args):
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tasks, meta, baselines, tasks_sha = load_frozen_suite()
    ck_sha = gs.sha256_file(gs.CHECKPOINT)
    cortex = OwnCortex(gs.CHECKPOINT, device=dev)
    model = cortex.model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    V = int(cortex.V)
    store = load_train_store(STORE_PATH)
    val_mm = np.memmap(gs.VAL_BIN, dtype=np.uint16, mode="r")
    print(f"[rr] suite: store rows={store['meta']['rows']} dev={dev} ({time.time() - t0:.1f}s)", flush=True)

    # ---- calibration on held-out val.bin (fixed blocks; never the frozen suite)
    calib, _val_data = calibrate_readout(cortex, store, val_mm, dev, n_calib_blocks=10,
                                         n_check_blocks=10, stride=2)
    primary = calib["primary_mode"]
    pe = calib["key_modes"][primary]
    T, lam = float(pe["selected"]["T"]), float(pe["selected"]["lambda"])
    gate = gate_from_calib(pe, dev)
    print(f"[rr] calibrated primary={primary} T={T} lam={lam} check gate_nll={pe['check']['gate']['nll']} ({time.time() - t0:.1f}s)", flush=True)

    # ---- base prompt cache + rest caches
    base_cache = build_prompt_cache(model, tasks, dev)
    families = {f: [t for t in tasks if t["family"] == f]
                for f in ("cloze_open", "cloze_mc", "paraphrase")}
    tasks_by_id = {t["id"]: t for t in tasks if t["family"] in families}

    counts, _n = (lambda: __import__("diagnose_general_semantics").train_unigram_counts())()
    from diagnose_general_semantics import freq_quartile_thresholds
    thresholds = freq_quartile_thresholds(tasks, counts)

    # ---- retrieval caches per key mode at calibrated temperatures (one key set in VRAM at a time)
    rc_by_mode = {}
    nxt = prev = None
    for mode in KEY_MODES:
        ret = Retriever(store, mode, dev)
        rc_by_mode[mode] = precompute_retrieval(
            base_cache, ret, float(calib["key_modes"][mode]["selected"]["T"]), dev)
        if mode == primary:
            nxt, prev = ret.nxt, ret.prev
        del ret
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    print(f"[rr] retrieval caches ready ({time.time() - t0:.1f}s)", flush=True)

    g = torch.Generator().manual_seed(SEED + 17)
    perm = torch.randperm(nxt.shape[0], generator=g).to(dev)
    nxt_sh, prev_sh = nxt[perm], prev[perm]

    results = {}
    for fam, ftasks in families.items():
        fam_out = {}
        base_rows = score_family_condition(model, ftasks, fam, base_cache, None, V, dev, lam=0.0)
        fam_out["base_no_memory"] = summarize_condition(base_rows, base_rows, tasks_by_id, counts, thresholds)
        fam_out["base_no_memory"]["rows"] = base_rows
        # frozen baseline identity check
        fb = {r["id"]: r for r in baselines["baselines"][fam]["baselines"]["base_lm"]["rows"]}
        cur = {r["id"]: r for r in base_rows}
        acc_mis = sum(1 for i in cur if i in fb and int(cur[i]["correct"]) != int(fb[i]["correct"]))
        nll_mx = max((abs(float(cur[i]["nll_per_token"]) - float(fb[i]["nll_per_token"]))
                      for i in cur if i in fb and cur[i].get("nll_per_token") is not None
                      and fb[i].get("nll_per_token") is not None), default=0.0)
        fam_out["base_recompute_vs_frozen"] = {
            "n_current": len(cur), "n_frozen": len(fb), "acc_mismatches": int(acc_mis),
            "max_abs_nll_per_token_diff": round(float(nll_mx), 6)}

        def add(name, rows):
            s = summarize_condition(rows, base_rows, tasks_by_id, counts, thresholds)
            s["rows"] = rows
            fam_out[name] = s

        # conditions for the primary key mode (calibrated T/lam/gate) and the other mode (key-mode ablation)
        other = "cos" if primary == "white" else "white"
        for mode in (primary, other):
            rcache = rc_by_mode[mode]
            lam_m = float(calib["key_modes"][mode]["selected"]["lambda"])
            gate_m = gate if mode == primary else gate_from_calib(calib["key_modes"][mode], dev)
            add(f"knn_static_{mode}", score_family_condition(
                model, ftasks, fam, base_cache, rcache, V, dev, lam=lam_m, nxt=nxt, prev=prev))
            add(f"knn_gate_{mode}", score_family_condition(
                model, ftasks, fam, base_cache, rcache, V, dev, gate=gate_m, nxt=nxt, prev=prev))
        add("shuffled_targets_static", score_family_condition(
            model, ftasks, fam, base_cache, rc_by_mode[primary], V, dev, lam=lam,
            nxt=nxt_sh, prev=prev_sh))
        add("shuffled_targets_gate", score_family_condition(
            model, ftasks, fam, base_cache, rc_by_mode[primary], V, dev, gate=gate,
            nxt=nxt_sh, prev=prev_sh))
        add("null_uniform_static", score_family_condition(
            model, ftasks, fam, base_cache, rc_by_mode[primary], V, dev, lam=lam, null=True))
        add("null_uniform_gate", score_family_condition(
            model, ftasks, fam, base_cache, rc_by_mode[primary], V, dev, gate=gate,
            null=True, nxt=nxt, prev=prev))
        results[fam] = fam_out
        print(f"[rr] suite {fam}: base={fam_out['base_no_memory']['acc']} "
              f"static={fam_out[f'knn_static_{primary}']['acc']} gate={fam_out[f'knn_gate_{primary}']['acc']} "
              f"base_nll={fam_out['base_no_memory']['nll_per_token_mean']} "
              f"static_nll={fam_out[f'knn_static_{primary}']['nll_per_token_mean']} "
              f"gate_nll={fam_out[f'knn_gate_{primary}']['nll_per_token_mean']} ({time.time() - t0:.1f}s)", flush=True)

    # content-specificity: primary condition vs controls (same family)
    content = {}
    verdict = {}
    for fam in ("cloze_open", "cloze_mc", "paraphrase"):
        fo = results[fam]
        content[fam] = {}
        for cond, ctrl_s, ctrl_g in (
                (f"knn_static_{primary}", "shuffled_targets_static", "null_uniform_static"),
                (f"knn_gate_{primary}", "shuffled_targets_gate", "null_uniform_gate")):
            a = fo[cond]["rows"]
            from semantic_memory_v2 import compare_rows as smv2_compare
            content[fam][cond] = {
                "vs_base": fo[cond]["vs_base"],
                "vs_shuffled": smv2_compare(a, fo[ctrl_s]["rows"], "correct"),
                "vs_null": smv2_compare(a, fo[ctrl_g]["rows"], "correct"),
            }
        if fam in ("cloze_open", "cloze_mc"):
            for cond in (f"knn_static_{primary}", f"knn_gate_{primary}"):
                vb = fo[cond]["vs_base"]
                cs = content[fam][cond]
                acc_ci = bool(vb.get("paired_diff_ci") and vb["paired_diff_ci"][0] > 0)
                nll_ci = bool(vb.get("nll_delta_ci") and vb["nll_delta_ci"][1] < 0)
                ctrl_acc = bool(all(cs[k].get("paired_diff_ci") and cs[k]["paired_diff_ci"][0] > 0
                                    for k in ("vs_shuffled", "vs_null")))
                ctrl_nll = bool(all(cs[k].get("nll_delta_ci") and cs[k]["nll_delta_ci"][1] < 0
                                    for k in ("vs_shuffled", "vs_null")))
                verdict[f"{fam}:{cond}"] = {
                    "acc_improved_ci": acc_ci, "nll_improved_ci": nll_ci,
                    "content_specific_acc": bool(acc_ci and ctrl_acc),
                    "content_specific_nll": bool(nll_ci and ctrl_nll),
                }
    any_acc = any(v["content_specific_acc"] for k, v in verdict.items() if not k.startswith("verdict"))
    any_nll = any(v["content_specific_nll"] for k, v in verdict.items() if not k.startswith("verdict"))
    verdict["verdict"] = ("positive_content_specific" if (any_acc and any_nll)
                          else ("partial_content_specific" if (any_acc or any_nll)
                                else "null_or_negative_no_content_specific_gain"))

    if gs.sha256_file(gs.TASKS_PATH) != tasks_sha:
        raise RuntimeError("frozen tasks file changed during suite stage")
    if gs.sha256_file(gs.CHECKPOINT) != ck_sha:
        raise RuntimeError("frozen cortex checkpoint changed during suite stage")

    payload = {
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_seconds": round(time.time() - t0, 2),
        "device": str(dev),
        "frozen_protocol": {
            "suite": meta.get("suite"), "tasks_sha256": tasks_sha, "tasks_unchanged": True,
            "cortex_sha256": ck_sha, "cortex_unchanged": True,
            "cortex_params": int(sum(p.numel() for p in model.parameters())),
            "lora_loaded": bool(cortex.lora_loaded),
        },
        "memory_store": dict(store["meta"]),
        "calibration": calib,
        "primary": {"key_mode": primary, "temperature": T, "lambda_static": lam},
        "results": results,
        "content_specificity": content,
        "verdict": verdict,
        "notes": [
            "Datastore rows are frozen-cortex hidden states at corpus_v2/v2_16k/train.bin positions only; values are the observed next token; eval books never enter the store.",
            "Readout: p_mix = (1-lam) p_base + lam p_knn over top-1024 cosine neighbours (cos or whitened keys); temperature, static lambda and logistic gate selected/fit on held-out val.bin blocks only.",
            "Controls: shuffled targets permutes store values keeping keys; null memory replaces p_knn with uniform 1/V; in-store/LOBO ceiling lives in the instore section.",
            "Paraphrase wrappers remain OOD for the raw-text cortex (frozen floor 0/144); reported as a negative control.",
        ],
    }
    save_section("suite", payload, Path(args.out))
    print(f"[rr] suite done ({time.time() - t0:.1f}s) verdict={verdict['verdict']}", flush=True)


# ------------------------------------------ in-store / LOBO ceiling (oracle)

def stage_instore(args):
    """Oracle ceiling only: probability-space kNN readout over the frozen SDR store
    built from all six unseen books (in_store), leave-one-book-out (wrong-book),
    and shuffled targets. Never used as the claimed unseen-context mechanism."""
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tasks, meta, _baselines, tasks_sha = load_frozen_suite()
    ck_sha = gs.sha256_file(gs.CHECKPOINT)
    if not Path(INSTORE_PATH).exists():
        raise SystemExit(f"missing frozen diagnostic store {INSTORE_PATH}")
    from diagnose_general_semantics import load_store, topk_retrieval
    cortex = OwnCortex(gs.CHECKPOINT, device=dev)
    model = cortex.model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    V = int(cortex.V)
    mem, smeta = load_store(INSTORE_PATH, dev)
    docs = sorted(smeta["docs"], key=lambda d: d["row_start"])
    book_to_doc = {d["book"]: int(d["doc_id"]) for d in docs}
    base_cache = build_prompt_cache(model, tasks, dev)
    fam_open = [t for t in tasks if t["family"] == "cloze_open"]
    fam_mc = [t for t in tasks if t["family"] == "cloze_mc"]
    tasks_by_id = {t["id"]: t for t in fam_open + fam_mc}
    counts, _n = (lambda: __import__("diagnose_general_semantics").train_unigram_counts())()
    from diagnose_general_semantics import freq_quartile_thresholds
    thresholds = freq_quartile_thresholds(tasks, counts)

    N = int(mem.keys.shape[0])
    g = torch.Generator().manual_seed(SEED)
    perm = torch.randperm(N, generator=g).to(dev)
    T_in, K_IN = 0.05, int(args.instore_topk)
    lambdas = (0.1, 0.2, 0.5, 1.0)
    # precompute retrieval per prompt key: in-store, LOBO (mask task book), shuffled
    ret = {}
    with torch.inference_mode():
        for pid, bc in base_cache.items():
            q = bc["h_last"].unsqueeze(0).to(dev)
            vals_is, idx_is = topk_retrieval(mem, q, k=K_IN, keep_mask=None)
            book = None
            for t in fam_open:
                if tuple(gs.encode(t["prompt"])) == pid:
                    book = t["book"]
                    break
            doc = book_to_doc.get(book)
            if doc is not None:
                keep = (mem.doc_ids != doc)
                vals_lb, idx_lb = topk_retrieval(mem, q, k=K_IN, keep_mask=keep)
            else:
                vals_lb, idx_lb = vals_is, idx_is
            ret[pid] = {"vals_is": vals_is.float(), "idx_is": idx_is,
                        "vals_lb": vals_lb.float(), "idx_lb": idx_lb,
                        "top1_sim_is": float(vals_is[0, 0]),
                        "top1_doc_is": int(mem.doc_ids[int(idx_is[0, 0])]),
                        "top1_doc_lb": int(mem.doc_ids[int(idx_lb[0, 0])])}
    sv_real = mem.vals.to(dev)
    sv_sh = sv_real[perm]
    print(f"[rr] instore retrieval done N={N} K={K_IN} ({time.time() - t0:.1f}s)", flush=True)

    def score_family_instore(fam, tasks_f, cond, lam):
        rows = []
        with torch.inference_mode():
            for t in tasks_f:
                pid = tuple(gs.encode(t["prompt"]))
                bc = base_cache[pid]
                p_base = bc["p_base"].to(dev).float().unsqueeze(0)
                r = ret[pid]
                if cond == "in_store":
                    vals, idx = r["vals_is"], r["idx_is"]
                    vals_t = sv_real
                elif cond == "lobo":
                    vals, idx = r["vals_lb"], r["idx_lb"]
                    vals_t = sv_real
                else:  # shuffled targets on in-store retrieval
                    vals, idx = r["vals_is"], r["idx_is"]
                    vals_t = sv_sh
                w = softmax_weights(vals, T_in)
                pk = sparse_knn_probs(vals_t[idx[0].long()].long().unsqueeze(0), w, V)
                p_mix = mixture_probs(p_base, pk, float(lam))[0]
                logp = torch.log(p_mix.clamp_min(EPS))
                if fam == "cloze_mc":
                    cids = [gs.encode(c) for c in t["candidates"]]
                    c_nlls = []
                    for cid in cids:
                        c_nlls.append(float(-logp[cid[0]]) - sum(mc_rest_info(model, base_cache, pid, cid)))
                    pred = int(min(range(len(c_nlls)), key=lambda j: c_nlls[j] / max(len(cids[j]), 1)))
                    ans = int(t["answer"])
                    rows.append({"id": t["id"], "book": t["book"], "family": fam,
                                 "correct": int(pred == ans), "nll": c_nlls[ans],
                                 "n_tokens": len(cids[ans]),
                                 "nll_per_token": c_nlls[ans] / max(len(cids[ans]), 1)})
                else:
                    aid = gs.encode(t["answer"])
                    rest, pred_rest = open_rest_info(model, base_cache, pid, aid)
                    nll = float(-logp[aid[0]]) - sum(rest)
                    first_pred = int(p_mix.argmax().item())
                    pred_ids = [first_pred] + (pred_rest if len(aid) > 1 else [])
                    rows.append({"id": t["id"], "book": t["book"], "family": fam,
                                 "correct": int(pred_ids == [int(x) for x in aid]),
                                 "first_token_top1": int(first_pred == int(aid[0])),
                                 "nll": nll, "n_tokens": len(aid),
                                 "nll_per_token": nll / max(len(aid), 1)})
        return rows

    out = {"n_store_rows": N, "topk": K_IN, "temp": T_in,
           "sdr_k": int(smeta.get("sdr_k", 64)), "store_meta_books": [d.get("book") for d in docs],
           "retrieval_diag": {
               "top1_same_book_rate": round(float(np.mean(
                   [ret[tuple(gs.encode(t["prompt"]))]["top1_doc_is"] == book_to_doc[t["book"]]
                    for t in fam_open])), 4),
               "top1_sim_mean": round(float(np.mean(
                   [ret[tuple(gs.encode(t["prompt"]))]["top1_sim_is"] for t in fam_open])), 4),
           },
           "conditions": {}}
    for cond in ("in_store", "lobo", "shuffled_targets"):
        out["conditions"][cond] = {}
        for fam, tasks_f in (("cloze_open", fam_open), ("cloze_mc", fam_mc)):
            base_rows = score_family_condition(model, tasks_f, fam, base_cache,
                                               None, V, dev, lam=0.0)
            base_s = summarize_condition(base_rows, base_rows, tasks_by_id, counts, thresholds)
            for k in ("rows", "per_book", "by_answer_tokens", "by_train_freq_quartile"):
                base_s.pop(k, None)
            for lam in lambdas:
                rows = score_family_instore(fam, tasks_f, cond, lam)
                s = summarize_condition(rows, base_rows, tasks_by_id, counts, thresholds)
                for k in ("rows", "per_book", "by_answer_tokens", "by_train_freq_quartile"):
                    s.pop(k, None)
                out["conditions"][cond][f"{fam}:lam{lam:g}"] = s
            out["conditions"][cond][f"{fam}:base"] = base_s
        print(f"[rr] instore {cond} done ({time.time() - t0:.1f}s)", flush=True)
    out["seconds"] = round(time.time() - t0, 2)
    out["frozen_protocol"] = {"tasks_sha256": tasks_sha,
                              "tasks_unchanged": gs.sha256_file(gs.TASKS_PATH) == tasks_sha,
                              "cortex_sha256": ck_sha,
                              "cortex_unchanged": gs.sha256_file(gs.CHECKPOINT) == ck_sha}
    save_section("instore_ceiling", out, Path(args.out))
    for cond in ("in_store", "lobo", "shuffled_targets"):
        co = out["conditions"][cond]
        print(f"[rr] instore {cond}: MC lam0.5={co['cloze_mc:lam0.5']['acc']} "
              f"open lam0.5 span={co['cloze_open:lam0.5']['acc']} first={co['cloze_open:lam0.5'].get('first_token_acc')} "
              f"nll={co['cloze_open:lam0.5']['nll_per_token_mean']}", flush=True)


def build_report(res: dict) -> dict:
    """Assemble success-criteria checklist + markdown report from stage sections."""
    suite = res["suite"]
    val = res.get("val_diagnostic", {})
    ins = res.get("instore_ceiling", {})
    primary = suite["primary"]
    pm = primary["key_mode"]
    rep = {"success_criteria": {}, "overall_verdict": ""}
    sc = rep["success_criteria"]

    def fam_cond(fam, cond):
        return suite["results"][fam].get(cond)

    # 1) unseen-context top-1 gain over base with CI excluding 0 (train-only store)
    acc_flags = {}
    for fam in ("cloze_open", "cloze_mc"):
        for cond in (f"knn_static_{pm}", f"knn_gate_{pm}", "knn_static_cos", "knn_gate_cos"):
            e = fam_cond(fam, cond)
            ci = e["vs_base"].get("paired_diff_ci")
            acc_flags[f"{fam}:{cond}"] = bool(ci and ci[0] > 0)
    sc["unseen_context_top1_gain_ci"] = {"pass": any(acc_flags.values()), "per_condition": acc_flags}
    # 2) unseen-context NLL gain over base with CI excluding 0
    nll_flags = {}
    for fam in ("cloze_open", "cloze_mc"):
        for cond in (f"knn_static_{pm}", f"knn_gate_{pm}"):
            e = fam_cond(fam, cond)
            ci = e["vs_base"].get("nll_delta_ci")
            nll_flags[f"{fam}:{cond}"] = bool(ci and ci[1] < 0)
    sc["unseen_context_nll_gain_ci"] = {"pass": any(nll_flags.values()), "per_condition": nll_flags}
    # 3) content specificity vs shuffled-target and null-memory controls
    cs = suite["content_specificity"]
    c_acc, c_nll = {}, {}
    for fam in ("cloze_open", "cloze_mc"):
        for cond in (f"knn_static_{pm}", f"knn_gate_{pm}"):
            v = cs[fam][cond]
            c_acc[f"{fam}:{cond}"] = bool(
                v["vs_shuffled"].get("paired_diff_ci") and v["vs_shuffled"]["paired_diff_ci"][0] > 0
                and v["vs_null"].get("paired_diff_ci") and v["vs_null"]["paired_diff_ci"][0] > 0)
            c_nll[f"{fam}:{cond}"] = bool(
                v["vs_shuffled"].get("nll_delta_ci") and v["vs_shuffled"]["nll_delta_ci"][1] < 0
                and v["vs_null"].get("nll_delta_ci") and v["vs_null"]["nll_delta_ci"][1] < 0)
    sc["content_specific_acc"] = {"pass": any(c_acc.values()), "per_condition": c_acc}
    sc["content_specific_nll"] = {"pass": any(c_nll.values()), "per_condition": c_nll}
    # 4) retention: no adapter / no cortex weight changed
    ret = {"cortex_unchanged": bool(suite["frozen_protocol"]["cortex_unchanged"]),
           "tasks_unchanged": bool(suite["frozen_protocol"]["tasks_unchanged"]),
           "trainable_params_added": 0,
           "val_nll_delta": 0.0,
           "note": "No adapter or cortex weight was modified (readout is frozen-cortex inference + a small logistic gate fit on val.bin only), so held-out val NLL delta is 0.0 by construction."}
    sc["retention"] = {"pass": bool(ret["cortex_unchanged"] and ret["tasks_unchanged"]), **ret}
    # in-store / LOBO ceiling facts
    if ins:
        inst = ins["conditions"]["in_store"]["cloze_mc:lam0.5"]
        inst_open = ins["conditions"]["in_store"]["cloze_open:lam0.5"]
        lobo_mc = ins["conditions"]["lobo"]["cloze_mc:lam0.1"]
        lobo_open = ins["conditions"]["lobo"]["cloze_open:lam0.1"]
        shuf_mc = ins["conditions"]["shuffled_targets"]["cloze_mc:lam0.5"]
        rep["ceilings"] = {
            "in_store_mc_acc_lam0.5": inst["acc"], "in_store_open_first_token_lam0.5": inst_open.get("first_token_acc"),
            "in_store_open_span_lam0.5": inst_open["acc"], "in_store_nll_lam0.5": inst_open["nll_per_token_mean"],
            "lobo_mc_acc_lam0.1": lobo_mc["acc"], "lobo_mc_flips": [lobo_mc["vs_base"]["flips_up"], lobo_mc["vs_base"]["flips_down"]],
            "lobo_mc_mcnemar_p": lobo_mc["vs_base"]["mcnemar_p"], "lobo_mc_dnll_ci": lobo_mc["vs_base"]["nll_delta_ci"],
            "lobo_open_first_token": lobo_open.get("first_token_acc"),
            "shuffled_mc_acc_lam0.5": shuf_mc["acc"],
            "reading": "in-store oracle kNN readout reproduces the known ceiling (MC 99.3%); LOBO from five other unseen books gives +3 MC flips (p=0.25) with no NLL CI gain and open-vocab flat at base; shuffled targets are worse.",
        }
    # headline numbers
    fo = suite["results"]["cloze_mc"]
    st = fo.get(f"knn_static_{pm}", fo.get("knn_static_white"))
    gt = fo.get(f"knn_gate_{pm}", fo.get("knn_gate_white"))
    base = fo["base_no_memory"]
    rep["headline"] = {
        "frozen_suite_base": {"cloze_mc_acc": base["acc"], "cloze_open_acc": suite["results"]["cloze_open"]["base_no_memory"]["acc"],
                              "nll_per_token": base["nll_per_token_mean"]},
        "train_store_static": {"cloze_mc_acc": st["acc"], "cloze_open_acc": suite["results"]["cloze_open"][
            f"knn_static_{pm}"]["acc"], "nll_per_token": st["nll_per_token_mean"],
            "vs_base_nll_delta": st["vs_base"]["nll_delta"], "vs_base_nll_ci": st["vs_base"]["nll_delta_ci"],
            "vs_base_acc_ci": st["vs_base"]["paired_diff_ci"],
            "per_task_nll": st.get("per_task_nll_vs_base")},
        "train_store_gate": {"cloze_mc_acc": gt["acc"], "nll_per_token": gt["nll_per_token_mean"],
                             "vs_base_nll_delta": gt["vs_base"]["nll_delta"], "vs_base_nll_ci": gt["vs_base"]["nll_delta_ci"],
                             "vs_shuffled_nll_ci": cs["cloze_mc"][f"knn_gate_{pm}"]["vs_shuffled"]["nll_delta_ci"],
                             "vs_null_nll_ci": cs["cloze_mc"][f"knn_gate_{pm}"]["vs_null"]["nll_delta_ci"]},
        "primary": primary,
    }
    if val:
        vr = val["mode_results"].get(val.get("primary_mode", "white"))
        if vr:
            rep["val_heldout_in_distribution"] = {
                "n_check": vr["check"]["base"]["n"],
                "base_nll": vr["check"]["base"]["nll"], "base_acc": vr["check"]["base"]["acc"],
                "gate_nll": vr["check"]["gate"]["nll"], "gate_dnll": vr["check"]["gate"]["dnll_vs_base"],
                "gate_dnll_ci": vr["check"]["gate"]["dnll_ci"], "gate_dacc": vr["check"]["gate"]["dacc_vs_base"],
                "gate_dacc_ci": vr["check"]["gate"]["dacc_ci"],
                "static_nll": vr["check"]["static"]["nll"], "static_dnll_ci": vr["check"]["static"]["dnll_ci"],
                "content_word_slice": {"n": vr["check_content_word"]["base"]["n"],
                                       "base_nll": vr["check_content_word"]["base"]["nll"],
                                       "gate_dnll": vr["check_content_word"]["gate"]["dnll_vs_base"],
                                       "gate_dnll_ci": vr["check_content_word"]["gate"]["dnll_ci"]},
                "shuffled_static_nll": val["controls"]["shuffled_targets_check"]["static"]["nll"],
                "null_static_nll": val["controls"]["null_uniform_check"]["static"]["nll"],
                "note": "Held-out corpus_v2/v2_16k val.bin positions (never in the store, never the frozen suite): small content-specific NLL gain, no top-1 gain, content-word slice not significant.",
            }
    passed = all([sc["unseen_context_top1_gain_ci"]["pass"], sc["unseen_context_nll_gain_ci"]["pass"],
                  sc["content_specific_acc"]["pass"], sc["content_specific_nll"]["pass"], sc["retention"]["pass"]])
    rep["all_success_criteria_pass"] = bool(passed)
    rep["overall_verdict"] = (
        "SUCCESS (all pre-registered criteria pass)" if passed else
        "HONEST NEGATIVE: no unseen-context top-1 gain (MC 104/144 = 72.2% flat, open 4/144 flat, 0-2 flips, CIs include 0); "
        "a tiny mean NLL shift exists vs base (CI excludes 0 in white/cos static+gate) but it is outlier-driven "
        "(median per-task NLL worsens) and NOT content-specific: the uniform-null control matches it within CI. "
        "In-distribution held-out val.bin shows only a small content-specific NLL gain (+0.017 nats/token) with no top-1 gain "
        "and no content-word-slice gain; the in-store oracle readout reaches 99.3% MC / 77.8-90.3% open first-token "
        "while wrong-book LOBO and shuffled controls add nothing significant."
    )
    return rep


def write_markdown(res: dict, rep: dict, path: Path):
    suite = res["suite"]
    ins = res.get("instore_ceiling", {})
    val = res.get("val_diagnostic", {})
    prim = suite["primary"]
    pm = prim["key_mode"]
    A = []
    A.append("# Retrieval-conditioned readout over a train-only context datastore — results (card t_60cbbe85)\n")
    A.append(f"Frozen suite v1 tasks sha256 `{suite['frozen_protocol']['tasks_sha256']}` (unchanged). "
             f"Cortex `runs/abl_16k_fullkv_gelu_full/best.pt` sha256 `{suite['frozen_protocol']['cortex_sha256'][:16]}…` "
             f"({suite['frozen_protocol']['cortex_params']} params, frozen, sleep LoRA loaded={suite['frozen_protocol']['lora_loaded']}).\n")
    A.append("## Verdict\n")
    A.append(rep["overall_verdict"] + "\n")
    A.append("## Mechanism\n")
    A.append(f"- Train-only datastore: `{suite['memory_store']['rows']}` rows of frozen-cortex hidden states at "
             f"`corpus_v2/v2_16k/train.bin` positions ({suite['memory_store']['n_blocks']} blocks x {suite['memory_store']['rows_per_block']} rows); "
             f"values = observed next token. The six eval books never enter the store.\n"
             f"- Readout: `p_mix = (1-lam) p_base + lam p_knn` over top-1024 cosine neighbours "
             f"(`cos` = l2-normalised hidden states, `white` = per-dimension standardised then l2-normalised; mu/sd fitted on store rows only).\n"
             f"- Calibrated on held-out `val.bin` blocks only: temperature x static lambda grid on the first half, logistic gate on 12 retrieval/base "
             f"features fit on the first half and checked on the second half. Selected: key mode `{pm}`, T={prim['temperature']}, lam={prim['lambda_static']}.\n")
    A.append("### Frozen-suite conditions (cloze_open == cloze_mc prompts; NLL per token; CIs are 2000-resample book-cluster bootstrap)\n")
    A.append("| family | condition | acc (k/n) | first-tok | NLL/tok | flips +/- | McNemar p | acc diff CI | dNLL CI |")
    A.append("|---|---|---|---|---|---|---|---|---|")
    order = ["base_no_memory", f"knn_static_{pm}", f"knn_gate_{pm}", "knn_static_cos", "knn_gate_cos",
             "shuffled_targets_static", "shuffled_targets_gate", "null_uniform_static", "null_uniform_gate"]
    for fam in ("cloze_open", "cloze_mc", "paraphrase"):
        fo = suite["results"][fam]
        for name in order:
            if name not in fo:
                continue
            e = fo[name]
            vb = e["vs_base"]
            ft = e.get("first_token_acc")
            A.append(f"| {fam} | {name} | {e['acc']:.4f} ({e['k']}/{e['n']}) | "
                     f"{'' if ft is None else f'{ft:.4f}'} | {e['nll_per_token_mean']:.4f} | "
                     f"{vb['flips_up']}/{vb['flips_down']} | {vb['mcnemar_p']} | {vb['paired_diff_ci']} | "
                     f"{vb['nll_delta']} {vb['nll_delta_ci']} |")
    A.append("")
    A.append("### Per-block breakdowns (primary gate condition, cloze_open / cloze_mc)\n")
    for fam in ("cloze_open", "cloze_mc"):
        e = suite["results"][fam][f"knn_gate_{pm}"]
        A.append(f"- **{fam}**: answer tokens 1: acc {e['by_answer_tokens'].get('1', {}).get('acc')} "
                 f"nll {e['by_answer_tokens'].get('1', {}).get('nll_per_token')}; 2-3: acc "
                 f"{e['by_answer_tokens'].get('2-3', {}).get('acc')} nll {e['by_answer_tokens'].get('2-3', {}).get('nll_per_token')}\n"
                 f"  - train-freq quartiles: " + "; ".join(
                     f"{q}: acc {v['acc']} nll {v['nll_per_token']}" for q, v in sorted(e["by_train_freq_quartile"].items())) + "\n")
    A.append("### Held-out val.bin diagnostic (in-distribution unseen text; check half, 2,496 positions)\n")
    vv = rep.get("val_heldout_in_distribution")
    if vv:
        A.append(f"- base NLL {vv['base_nll']} acc {vv['base_acc']} -> gate NLL {vv['gate_nll']} "
                 f"(dNLL {vv['gate_dnll']} CI {vv['gate_dnll_ci']}, dacc {vv['gate_dacc']} CI {vv['gate_dacc_ci']}); "
                 f"static dNLL CI {vv['static_dnll_ci']}.\n"
                 f"- shuffled-target NLL {vv['shuffled_static_nll']}; null-uniform NLL {vv['null_static_nll']} "
                 f"(both worse than base: content-specific vs controls on val).\n"
                 f"- content-word gold slice (n={vv['content_word_slice']['n']}): base NLL {vv['content_word_slice']['base_nll']}, "
                 f"gate dNLL {vv['content_word_slice']['gate_dnll']} CI {vv['content_word_slice']['gate_dnll_ci']} (not significant).\n")
    if ins:
        A.append("### Oracle ceiling only (frozen SDR episodic store of all six unseen books; 865,754 rows, K=64, T=0.05)\n")
        A.append("| condition | MC acc lam0.1 | MC acc lam0.5 | open first-tok lam0.5 | open span lam0.5 | open NLL lam0.5 |")
        A.append("|---|---|---|---|---|---|")
        for cond in ("in_store", "lobo", "shuffled_targets"):
            co = ins["conditions"][cond]
            A.append(f"| {cond} | {co['cloze_mc:lam0.1']['acc']} (flips {co['cloze_mc:lam0.1']['vs_base']['flips_up']}/{co['cloze_mc:lam0.1']['vs_base']['flips_down']}) | "
                     f"{co['cloze_mc:lam0.5']['acc']} | {co['cloze_open:lam0.5'].get('first_token_acc')} | "
                     f"{co['cloze_open:lam0.5']['acc']} | {co['cloze_open:lam0.5']['nll_per_token_mean']} |")
        A.append("")
        A.append("Reading: " + rep["ceilings"]["reading"] + "\n")
    A.append("## Success criteria checklist (pre-registered)\n")
    sc = rep["success_criteria"]
    for k in ("unseen_context_top1_gain_ci", "unseen_context_nll_gain_ci", "content_specific_acc",
              "content_specific_nll"):
        A.append(f"- {k}: **{'PASS' if sc[k]['pass'] else 'FAIL'}** — {json.dumps(sc[k]['per_condition'])}")
    A.append(f"- retention: **{'PASS' if sc['retention']['pass'] else 'FAIL'}** — {sc['retention']['note']}")
    A.append("")
    A.append("## Reproduce\n```bash\ncd \"C:/Users/User/OneDrive/Desktop/Experiment\"\n"
             "python3.13 retrieval_readout.py --stage store --blocks 6144      # ~62 s GPU; artifact cortex_v2/session/retrieval_store_16k.pt (gitignored)\n"
             "python3.13 retrieval_readout.py --stage valdiag --val-blocks 24 --stride 1 --chunk 64\n"
             "python3.13 retrieval_readout.py --stage suite\n"
             "python3.13 retrieval_readout.py --stage instore\n"
             "python3.13 retrieval_readout.py --stage report\n"
             "python3.13 -m unittest tests.test_retrieval_readout -q\n```\n")
    path.write_text("\n".join(A) + "\n", encoding="utf-8")


def stage_report(args):
    res = json.loads(Path(args.out).read_text(encoding="utf-8"))
    for need in ("suite", "val_diagnostic", "instore_ceiling"):
        if need not in res:
            raise SystemExit(f"missing section {need}; run its stage first")
    rep = build_report(res)
    res["report"] = rep
    res["schema"] = "retrieval_readout_gs_v1"
    res["reported_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    Path(args.out).write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    md = Path(args.out).with_suffix(".md")
    write_markdown(res, rep, md)
    print("[rr] report verdict:", rep["overall_verdict"])
    print("[rr] success criteria:", json.dumps({k: v["pass"] for k, v in rep["success_criteria"].items() if isinstance(v, dict) and "pass" in v}))
    print("[rr] wrote", args.out, "and", md)


def save_section(name: str, payload: dict, out_path: Path = OUT_PATH):
    res = {}
    if out_path.exists():
        try:
            res = json.loads(out_path.read_text(encoding="utf-8"))
        except Exception:
            res = {}
    res[name] = payload
    res.setdefault("schema", "retrieval_readout_gs_v1")
    res["updated_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out_path.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return res


def main():
    ap = argparse.ArgumentParser(description="retrieval-conditioned readout over a train-only context store")
    ap.add_argument("--stage", required=True,
                    choices=["store", "valdiag", "suite", "instore", "report"])
    ap.add_argument("--blocks", type=int, default=DEFAULT_BLOCKS)
    ap.add_argument("--chunk-start", type=int, default=0)
    ap.add_argument("--chunk-end", type=int, default=None)
    ap.add_argument("--append", action="store_true")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--val-blocks", type=int, default=24)
    ap.add_argument("--val-max-pos", type=int, default=240)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--chunk", type=int, default=32)
    ap.add_argument("--topk", type=int, default=TOPK)
    ap.add_argument("--instore-topk", type=int, default=64)
    ap.add_argument("--out", default=str(OUT_PATH))
    args = ap.parse_args()

    if args.stage == "store":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        t0 = time.time()
        cortex = OwnCortex(gs.CHECKPOINT, device=dev)
        model = cortex.model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        print(f"[rr] cortex params={sum(p.numel() for p in model.parameters())} d={cortex.d} V={cortex.V} "
              f"lora={cortex.lora_loaded} dev={dev}", flush=True)
        train_mm = np.memmap(gs.TRAIN_BIN, dtype=np.uint16, mode="r")
        build_train_store(cortex, train_mm, dev, n_blocks=int(args.blocks), batch=int(args.batch),
                          chunk_start=int(args.chunk_start), chunk_end=args.chunk_end,
                          append=bool(args.append), store_path=STORE_PATH)
        print(f"[rr] store stage done in {time.time() - t0:.1f}s", flush=True)
    elif args.stage == "valdiag":
        stage_valdiag(args)
    elif args.stage == "suite":
        stage_suite(args)
    elif args.stage == "instore":
        stage_instore(args)
    elif args.stage == "report":
        stage_report(args)
    else:
        raise SystemExit(f"stage {args.stage} not implemented yet")


if __name__ == "__main__":
    main()
