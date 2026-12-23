"""plastic_8k.py — 8k from-scratch plastic-pathway pretraining pilot (card t_b68d52d0).

Local build / smoke / rental runner. Trains four matched from-scratch 8k models (13.9M
backbone, d 384 / 6 layers / 6 heads / d_ff 1536 / ctx 256 / vocab 8192 / learned pos,
exact CortexLM architecture) on the same deterministic 280M-token stream (68,359 steps x
4096 tokens: 8 NTP windows + 2 x 1024-token masked-recall episodes) and evaluates them on
the frozen 8k development ruler (`general_semantics_8k_dev_tasks.jsonl`).

Arms
  p0   plain 8k cortex baseline (CortexLM, 13,870,848 params)
  p0b  parameter-matched plain baseline (d_ff 1704, ~14.645M params; matches p1/p2 +0.1%)
  p1   excitatory glutamatergic plastic pathway: 4-head fast-weight associative memory
       side-paths after blocks 1 and 4 (dk=dv=64): S = lam S + eta v k^T with non-negative
       softplus values, sparse k-WTA (32/64) non-negative keys, NMDA-style coincidence write
       gate eta = sigmoid(a (q.k) + b), dual timescales (lam_f 0.9, lam_s 0.99) with a
       CaMKII-like slowly decaying tag modulating slow consolidation, divisive per-head
       normalisers (synaptic scaling / E-I balance), silent state init.
  p2   generic fast-weight ablation: identical block placement/dims/param budget; plain
       linear-attention Hebbian update S = lam S + beta v k^T with a single learnable decay
       per head, dense L2-normalised signed keys/values, no gate, no sparsity, no dual
       timescale, count normaliser.

Subcommands
  boundaries  recompute per-train-book token boundaries of v2_8k/train.bin
  windows     deterministic 68,359-step window stream (8 NTP + 2 episode anchors/step)
  episodes    136,718 deterministic masked-recall episodes (long-range 300-1000 / short 8-186)
  leakage     16-token shingle audit of all training windows/episodes vs the 29 dev books
  train       --arm {p0,p0b,p1,p2} [--resume] [--max-steps N] [--max-seconds S]
  val         --arm ...   trainer-val NLL/BPB on v2_8k/val.bin (fixed grid)
  eval        --arm ... [--plug gateoff|gate1|stateoff|randomwrite] 8k dev ruler
  summarize   stats vs p0 + ablation + plug-in controls -> plastic_8k_results.json/.md
  smoke       2-step GPU smoke per arm (<= 3 min) -> runs/plastic_8k/smoke/
  sanity      tiny-model loss-decrease + gate gradient-flow check
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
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

import general_semantics as gs  # noqa: E402  (hashing helpers)
import stats_conventions as sc  # noqa: E402
from train_cortex import Block as CortexBlock  # noqa: E402  exact 8k backbone block

# --------------------------------------------------------------------- constants
TOK_PATH = ROOT / "corpus_v2" / "bpe_8k.json"
TRAIN_BIN = ROOT / "corpus_v2" / "v2_8k" / "train.bin"
VAL_BIN = ROOT / "corpus_v2" / "v2_8k" / "val.bin"
CORPUS_META = ROOT / "corpus_v2" / "meta.json"
TRAIN_TXT = ROOT / "corpus_v2" / "train.txt"

DEV_ART = ROOT / "runs" / "gs8k_dev"
DEV_BOOKS_NPZ = DEV_ART / "heldout_books.npz"
DEV_TASKS = ROOT / "general_semantics_8k_dev_tasks.jsonl"
DEV_META = ROOT / "general_semantics_8k_dev_tasks.meta.json"
DEV_CONFIG = ROOT / "configs" / "gs8k_dev.json"

ART = ROOT / "runs" / "plastic_8k"
BOUNDARIES_PATH = DEV_ART / "train_boundaries.json"
WINDOWS_PATH = DEV_ART / "windows.json"
EPISODES_PATH = DEV_ART / "episodes.npz"
LEAKAGE_PATH = DEV_ART / "leakage.json"
SMOKE_DIR = ART / "smoke"
EVALS = ART / "evals"
VAL_DIR = ART / "val"
OUT_JSON = ROOT / "plastic_8k_results.json"
OUT_MD = ROOT / "plastic_8k_results.md"
CONFIG_MIRROR = ROOT / "configs" / "plastic_8k.json"

VOCAB = 8192
CTX = 256
D_MODEL = 384
N_LAYERS = 6
N_HEADS = 6
D_FF = 1536
D_FF_MATCH = 1704
SEED = 20261224
DATA_SEED = 20261224

STEPS = 68359
NTP_SLOTS = 8
EP_SLOTS = 2
TOKENS_PER_STEP = (NTP_SLOTS + EP_SLOTS * 4) * CTX     # 8*256 + 2*1024 = 4096
TOKENS_TOTAL = STEPS * TOKENS_PER_STEP                 # 279,998,464
EP_CHUNKS = 4
EP_LEN = EP_CHUNKS * CTX                               # 1024
EP_BETA = 1.0
SENTINEL_ID = 93                                       # '~' (train-only; never a dev gold id)
SEP_ID = 198                                           # '\n'
LONG_DIST = (300, 1000)
SHORT_DIST = (8, 186)
EP_Q_MIN = 770                                         # loss positions q-1.. >= 769 (final chunk >=768)
EP_FALLBACK_MAX_TRIES = 32
SHINGLE_K = 16

LR = 5e-4
LR_MIN = 5e-5
WARMUP = 500
WD = 0.1
BETA1, BETA2 = 0.9, 0.95
GRAD_CLIP = 1.0
CKPT_EVERY = 1000
LOG_EVERY_DEFAULT = 25
VAL_EVERY_DEFAULT = 2000
VAL_EVAL_BATCHES = 30
VAL_BATCH = 32
VAL_CHUNK = 48

PLASTIC_LAYERS = (1, 4)
PLASTIC_H = 4
DK = 64
DV = 64
KWTA = 32
LAM_F = 0.9
LAM_S = 0.99
LAM_TAG = 0.995
GATE_A_INIT = 1.0
GATE_B_INIT = -1.0
GENERIC_LAM_INIT = 0.95
GENERIC_BETA_INIT = 0.5
NORM_EPS = 1e-5
RW_BASE_SEED = 777

P0_PARAMS_EXPECTED = 13870848
P1_PARAMS_EXPECTED = 14658832
P0B_PARAMS_EXPECTED = 14644992
PLASTIC_ADDED_EXPECTED = 787984

FAMILIES = ("cloze_open", "cloze_mc", "recall_far", "recall_near", "lm_block")
PRIMARY_FAMILY = "recall_far"
HARM_FAMILIES = ("cloze_open", "cloze_mc", "recall_near")
NOMS = 1.0 / math.log(2)

BASE_CFG = {"name": "plastic_8k", "vocab_size": VOCAB, "d_model": D_MODEL, "n_layers": N_LAYERS,
            "n_heads": N_HEADS, "d_ff": D_FF, "ctx": CTX, "dropout": 0.0}

ARM_SPECS = {
    "p0": {"kind": "none", "d_ff": D_FF, "plastic_layers": [],
           "desc": "plain 8k cortex baseline (CortexLM config), 13,870,848 params"},
    "p0b": {"kind": "none", "d_ff": D_FF_MATCH, "plastic_layers": [],
            "desc": "parameter-matched plain baseline (d_ff 1704), 14,644,992 params"},
    "p1": {"kind": "bio", "d_ff": D_FF, "plastic_layers": list(PLASTIC_LAYERS),
           "desc": "excitatory glutamatergic plastic pathway (NMDA coincidence gate, dual timescales, tag, k-WTA, divisive norm)"},
    "p2": {"kind": "generic", "d_ff": D_FF, "plastic_layers": list(PLASTIC_LAYERS),
           "desc": "generic fast-weight ablation (plain linear-attention Hebbian, single timescale, dense signed keys)"},
}
ARMS = ("p0", "p0b", "p1", "p2")
RUN_ORDER = ("p0", "p0b", "p1", "p2")
PRIMARY_COMPARISONS = (("p1", "p0"), ("p1", "p2"), ("p2", "p0"), ("p0b", "p0"))
PLUGS = {"p1": ("gateoff", "gate1", "stateoff", "randomwrite"),
         "p2": ("stateoff", "randomwrite")}
TINY_CFG = {"vocab_size": VOCAB, "d_model": 64, "n_layers": 2, "n_heads": 2, "d_ff": 128,
            "ctx": CTX, "dropout": 0.0, "plastic_layers": [0, 1], "plastic_heads": 2,
            "plastic_dk": 8, "plastic_dv": 8, "plastic_kwta": 4, "name": "plastic_tiny"}


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha_or_none(path):
    p = Path(path)
    return gs.sha256_file(p) if p.exists() else None


def seed_all(seed: int = SEED):
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def device_of(arg=None):
    return torch.device(arg or ("cuda" if torch.cuda.is_available() else "cpu"))


def cfg_for_arm(arm: str, tiny: bool = False, seed: int = SEED):
    spec = ARM_SPECS[arm]
    if tiny:
        cfg = dict(TINY_CFG)
    else:
        cfg = dict(BASE_CFG)
        cfg["d_ff"] = int(spec["d_ff"])
    cfg["arm"] = arm
    cfg["plastic_kind"] = spec["kind"]
    cfg["plastic_layers"] = list(spec["plastic_layers"]) if not tiny else list(TINY_CFG["plastic_layers"])
    cfg.setdefault("plastic_heads", PLASTIC_H)
    cfg.setdefault("plastic_dk", DK)
    cfg.setdefault("plastic_dv", DV)
    cfg.setdefault("plastic_kwta", KWTA)
    cfg["seed"] = int(seed)
    return cfg


# ================================================================== model parts
def _decay_matrix(lam_h: torch.Tensor, T: int):
    """(D (H,T,T) with lam_h^(t-s) for t>=s else 0, pw_ini (H,T) lam^(t+1), pw_end (H,) lam^T)."""
    dev, dt = lam_h.device, lam_h.dtype
    t = torch.arange(T, device=dev)
    E = (t[:, None] - t[None, :]).clamp(min=0).to(dt)
    mask = (t[:, None] >= t[None, :]).to(dt)
    H = lam_h.numel()
    D = (lam_h.view(H, 1, 1) ** E.view(1, T, T)) * mask.view(1, T, T)
    pw_ini = lam_h.view(H, 1) ** (t + 1).view(1, T).to(dt)
    pw_end = lam_h ** T
    return D, pw_ini, pw_end


_DECAY_CACHE = {}


def _cached_decay_scalar(lam: float, T: int, device):
    """Cached (D (T,T), pw_ini (T), pw_end scalar) for a fixed scalar decay (bio traces)."""
    key = (round(float(lam), 10), int(T), str(device))
    v = _DECAY_CACHE.get(key)
    if v is None or v[0].device != device:
        with torch.inference_mode(False), torch.no_grad():
            lam_h = torch.full((1,), float(lam), device=device, dtype=torch.float32)
            D, pwi, pwe = _decay_matrix(lam_h, T)
            v = (D[0].clone(), pwi[0].clone(), pwe.clone())
        _DECAY_CACHE[key] = v
    return v


def linear_memory(q, k, v, w, lam_h, s_k, state=None, eps=NORM_EPS, w_norm=None):
    """Parallel read of a decaying fast-weight memory over a chunk (float32).

    S_t = lam S_{t-1} + w_t v_t k_t^T ; y_t = S_t q_t / (n_t + eps) ;
    n_t = lam n_{t-1} + w_norm_t s_k_t ; S_t = lam^(t+1) S0 + sum_{s<=t} lam^(t-s) w_s v_s k_s^T.
    q,k: (B,H,T,DK); v: (B,H,T,DV); w,s_k: (B,H,T); lam_h: (H,); state=(S0 (B,H,DV,DK), n0 (B,H)) or None.
    w_norm defaults to w (P1: synaptic drive normalisation by the gate); P2 passes ones (count norm).
    Returns y (B,H,T,DV), S_end, n_end, den.
    """
    B, H, T, _ = q.shape
    if w_norm is None:
        w_norm = w
    t = torch.arange(T, device=q.device)
    D, pw_ini, pw_end = _decay_matrix(lam_h, T)
    scores = torch.matmul(q, k.transpose(-1, -2))
    scores = scores * D.view(1, H, T, T) * w[:, :, None, :]
    read = torch.matmul(scores, v)
    den = torch.matmul((w_norm * s_k).unsqueeze(-2), D.transpose(-1, -2)).squeeze(-2)
    S0 = n0 = None
    if state is not None:
        S0, n0 = state
    if S0 is not None:
        S0q = torch.matmul(S0, q.transpose(-1, -2)).transpose(-1, -2)
        read = read + pw_ini.view(1, H, T, 1) * S0q
    if n0 is not None:
        den = den + pw_ini.view(1, H, T) * n0[:, :, None]
    decay_end = lam_h.view(1, H, 1) ** (T - 1 - t).view(1, 1, T).to(q.dtype)
    S_end = torch.matmul(((w * decay_end)[:, :, :, None] * v).transpose(-1, -2), k)
    if S0 is not None:
        S_end = S_end + pw_end.view(1, H, 1, 1) * S0
    n_end = (w_norm * s_k * decay_end).sum(-1)
    if n0 is not None:
        n_end = n_end + pw_end.view(1, H) * n0
    y = read / (den + eps).unsqueeze(-1)
    return y, S_end, n_end, den


def dual_trace_read(q, k, v, w_f, w_s, lam_f, lam_s, s_k, state_f=None, state_s=None, eps=NORM_EPS):
    """P1 bio dual-timescale read sharing the q.k scores: returns (y_f, y_s) each pre-scaled by 0.5,
    plus the two end states/normalisers (Sf, nf, Ss, ns)."""
    B, H, T, _ = q.shape
    dev = q.device
    Df, pwif, pwef = _cached_decay_scalar(lam_f, T, dev)
    Ds, pwis, pwes = _cached_decay_scalar(lam_s, T, dev)
    scores = torch.matmul(q, k.transpose(-1, -2))
    yf = torch.matmul(scores * Df.view(1, 1, T, T) * w_f[:, :, None, :], v) * 0.5
    ys = torch.matmul(scores * Ds.view(1, 1, T, T) * w_s[:, :, None, :], v) * 0.5
    den_f = torch.matmul((w_f * s_k).unsqueeze(-2), Df.transpose(-1, -2)).squeeze(-2)
    den_s = torch.matmul((w_s * s_k).unsqueeze(-2), Ds.transpose(-1, -2)).squeeze(-2)
    S0f = n0f = S0s = n0s = None
    if state_f is not None:
        S0f, n0f = state_f
    if state_s is not None:
        S0s, n0s = state_s
    if S0f is not None:
        S0q = torch.matmul(S0f, q.transpose(-1, -2)).transpose(-1, -2)
        yf = yf + (0.5 * pwif).view(1, 1, T, 1) * S0q
    if S0s is not None:
        S0q_s = torch.matmul(S0s, q.transpose(-1, -2)).transpose(-1, -2)
        ys = ys + (0.5 * pwis).view(1, 1, T, 1) * S0q_s
    if n0f is not None:
        den_f = den_f + pwif.view(1, 1, T) * n0f[:, :, None]
    if n0s is not None:
        den_s = den_s + pwis.view(1, 1, T) * n0s[:, :, None]
    t = torch.arange(T, device=dev)
    df_end = (float(lam_f) ** (T - 1 - t)).to(q.dtype)
    ds_end = (float(lam_s) ** (T - 1 - t)).to(q.dtype)
    Sf = torch.matmul(((w_f * df_end.view(1, 1, T))[:, :, :, None] * v).transpose(-1, -2), k)
    Ss = torch.matmul(((w_s * ds_end.view(1, 1, T))[:, :, :, None] * v).transpose(-1, -2), k)
    nf = (w_f * s_k * df_end.view(1, 1, T)).sum(-1)
    ns = (w_s * s_k * ds_end.view(1, 1, T)).sum(-1)
    if S0f is not None:
        Sf = Sf + pwef * S0f
    if S0s is not None:
        Ss = Ss + pwes * S0s
    if n0f is not None:
        nf = nf + pwef * n0f
    if n0s is not None:
        ns = ns + pwes * n0s
    return yf / (den_f + eps).unsqueeze(-1), ys / (den_s + eps).unsqueeze(-1), Sf, nf, Ss, ns


class FastWeightLayer(nn.Module):
    """Plastic associative-memory side-path (bio P1 or generic P2)."""

    def __init__(self, d, n_heads=PLASTIC_H, dk=DK, dv=DV, mode="bio", kwta=KWTA,
                 o_init_std=0.02):
        super().__init__()
        self.mode = str(mode)
        self.H, self.dk, self.dv, self.kwta = int(n_heads), int(dk), int(dv), int(kwta)
        self.ln = nn.LayerNorm(d)
        self.w_q = nn.Linear(d, self.H * self.dk, bias=False)
        self.w_k = nn.Linear(d, self.H * self.dk, bias=False)
        self.w_v = nn.Linear(d, self.H * self.dv, bias=False)
        self.w_o = nn.Linear(self.H * self.dv, d, bias=False)
        for lin in (self.w_q, self.w_k, self.w_v):
            nn.init.normal_(lin.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.w_o.weight, mean=0.0, std=float(o_init_std))
        if self.mode == "bio":
            self.gate_a = nn.Parameter(torch.full((self.H,), float(GATE_A_INIT)))
            self.gate_b = nn.Parameter(torch.full((self.H,), float(GATE_B_INIT)))
        elif self.mode == "generic":
            lam0 = torch.log(torch.tensor(float(GENERIC_LAM_INIT)) / (1.0 - float(GENERIC_LAM_INIT)))
            beta0 = torch.log(torch.tensor(float(GENERIC_BETA_INIT)) / (1.0 - float(GENERIC_BETA_INIT)))
            self.lam_logit = nn.Parameter(torch.full((self.H,), float(lam0)))
            self.step_logit = nn.Parameter(torch.full((self.H,), float(beta0)))
        else:
            raise ValueError(f"unknown plastic mode {self.mode}")

    def _rw_perm(self, T, device, flags):
        if flags and flags.get("rw_seed") is not None:
            g = torch.Generator(device="cpu").manual_seed(int(flags["rw_seed"]))
            perm = torch.randperm(T, generator=g).to(device)
            return perm
        return None

    def forward(self, x, state=None, flags=None):
        B, T, _ = x.shape
        H, dk, dv = self.H, self.dk, self.dv
        h = self.ln(x.float())
        q = self.w_q(h).view(B, T, H, dk).transpose(1, 2)
        kp = self.w_k(h).view(B, T, H, dk).transpose(1, 2)
        vp = self.w_v(h).view(B, T, H, dv).transpose(1, 2)
        q = F.normalize(q, dim=-1, eps=1e-6)
        perm = self._rw_perm(T, x.device, flags)
        if self.mode == "bio":
            kk = F.softplus(kp)
            if self.kwta < dk:
                topv, topi = kk.topk(self.kwta, dim=-1)
                kk = torch.zeros_like(kk).scatter_(-1, topi, topv)
            k = kk / (kk.norm(dim=-1, keepdim=True) + 1e-6)
            v = F.softplus(vp)
            if perm is not None:
                v = v.index_select(2, perm)
            c = (q * k).sum(-1)                                           # (B,H,T) coincidence
            eta = torch.sigmoid(self.gate_a.view(1, H, 1) * c + self.gate_b.view(1, H, 1))
            if flags:
                if flags.get("gate") == "off":
                    eta = torch.zeros_like(eta)
                elif flags.get("gate") == "one":
                    eta = torch.ones_like(eta)
            Dtag, pwtag, _ = _cached_decay_scalar(LAM_TAG, T, x.device)
            tag = torch.matmul(eta.unsqueeze(-2), Dtag.transpose(-1, -2)).squeeze(-2)
            if state is not None and state.get("tag") is not None:
                tag = tag + pwtag.view(1, 1, T) * state["tag"][:, :, None]
            etas = eta * (tag / (tag + 1.0))                              # CaMKII-tag consolidation
            s_k = k.sum(-1)
            st_f = (state["sf"], state["nf"]) if state is not None else None
            st_s = (state["ss"], state["ns"]) if state is not None else None
            y_f, y_s, Sf, nf, Ss, ns = dual_trace_read(
                q, k, v, eta, etas, LAM_F, LAM_S, s_k, state_f=st_f, state_s=st_s)
            y = y_f + y_s
            out = self.w_o(y.transpose(1, 2).reshape(B, T, H * dv))
            new_state = {"sf": Sf, "nf": nf, "ss": Ss, "ns": ns, "tag": tag[:, :, -1]}
            stats = {
                "gate_mean": float(eta.mean().detach()), "gate_std": float(eta.std().detach()),
                "gate_slow_mean": float(etas.mean().detach()),
                "tag_mean": float(tag.mean().detach()),
                "sf_norm": float(Sf.norm(dim=(-1, -2)).mean().detach()),
                "ss_norm": float(Ss.norm(dim=(-1, -2)).mean().detach()),
                "nf_mean": float(nf.mean().detach()), "ns_mean": float(ns.mean().detach()),
                "snorm": float(s_k.mean().detach()), "v_mean": float(v.mean().detach()),
                "out_rms": float(out.pow(2).mean().sqrt().detach()),
            }
        else:
            k = F.normalize(kp, dim=-1, eps=1e-6)
            v = vp
            if perm is not None:
                v = v.index_select(2, perm)
            lam_h = torch.sigmoid(self.lam_logit)
            beta = torch.sigmoid(self.step_logit).view(1, H, 1).expand(B, H, T)
            s_k = torch.ones(B, H, T, device=x.device, dtype=torch.float32)
            st = (state["s"], state["n"]) if state is not None else None
            y, S, n, den = linear_memory(q, k, v, beta, lam_h, s_k, st, w_norm=torch.ones_like(beta))
            out = self.w_o(y.transpose(1, 2).reshape(B, T, H * dv))
            new_state = {"s": S, "n": n}
            stats = {
                "beta_mean": float(beta.mean().detach()), "lam_mean": float(lam_h.mean().detach()),
                "lam_min": float(lam_h.min().detach()), "lam_max": float(lam_h.max().detach()),
                "s_norm": float(S.norm(dim=(-1, -2)).mean().detach()),
                "n_mean": float(n.mean().detach()),
                "out_rms": float(out.pow(2).mean().sqrt().detach()),
            }
        return x + out.to(x.dtype), new_state, stats


class PlasticLM(nn.Module):
    """8k CortexLM backbone (exact train_cortex.CortexLM) + optional plastic layers after blocks."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = dict(cfg)
        V = int(cfg["vocab_size"])
        d = int(cfg["d_model"])
        self.ctx = int(cfg["ctx"])
        self.kind = str(cfg.get("plastic_kind", "none")).lower()
        self.plastic_layers = tuple(int(i) for i in cfg.get("plastic_layers", [])) if self.kind != "none" else ()
        n = int(cfg["n_layers"])
        self.tok_emb = nn.Embedding(V, d)
        self.pos_emb = nn.Embedding(self.ctx, d)
        self.drop = nn.Dropout(float(cfg.get("dropout", 0.0)))
        self.blocks = nn.ModuleList([
            CortexBlock(d, int(cfg["n_heads"]), int(cfg.get("d_ff", 4 * d)), float(cfg.get("dropout", 0.0)))
            for _ in range(n)
        ])
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, V, bias=False)
        self.head.weight = self.tok_emb.weight
        self.apply(self._init)
        for name, p in self.named_parameters():
            if name.endswith("proj.weight") or name.endswith("fc2.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * n))
        # plastic layers are registered AFTER backbone init so the backbone RNG stream is
        # identical to train_cortex.CortexLM(cfg) under the same seed (asserted in tests).
        self.plastic = nn.ModuleDict()
        if self.kind != "none":
            for bi in self.plastic_layers:
                if bi < 0 or bi >= n:
                    raise ValueError(f"plastic layer {bi} outside n_layers {n}")
                self.plastic[str(bi)] = FastWeightLayer(
                    d, n_heads=int(cfg.get("plastic_heads", PLASTIC_H)),
                    dk=int(cfg.get("plastic_dk", DK)), dv=int(cfg.get("plastic_dv", DV)),
                    mode=self.kind, kwta=int(cfg.get("plastic_kwta", KWTA)),
                    o_init_std=0.02 / math.sqrt(2 * n))

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def num_params(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def n_added_params(self) -> int:
        return int(sum(p.numel() for p in self.plastic.parameters()))

    def forward_chunk(self, ids, state=None, flags=None):
        """One chunk ids (B,T<=ctx) -> logits, h, new_state, layer_stats."""
        B, T = ids.shape
        if T > self.ctx:
            ids = ids[:, -self.ctx:]
            T = self.ctx
        pos = torch.arange(T, device=ids.device)
        x = self.drop(self.tok_emb(ids) + self.pos_emb(pos)[None, :, :])
        new_state = {}
        layer_stats = {}
        for bi, blk in enumerate(self.blocks):
            x = blk(x)
            key = str(bi)
            if key in self.plastic:
                st = state.get(key) if state is not None else None
                with torch.autocast(device_type=x.device.type, enabled=False):
                    x, st_new, stats = self.plastic[key](x.float() if x.dtype != torch.float32 else x, st, flags)
                new_state[key] = st_new
                layer_stats[key] = stats
        h = self.ln_f(x)
        logits = self.head(h)
        return logits, h, new_state, layer_stats

    def forward(self, ids, targets=None, state=None, flags=None):
        logits, h, st, _ = self.forward_chunk(ids, state=state, flags=flags)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss, h, st

    @torch.inference_mode()
    def hidden_logits(self, ids):
        if not torch.is_tensor(ids):
            ids = torch.tensor(ids, dtype=torch.long)
        dev = next(self.parameters()).device
        x = ids.to(dev).long().unsqueeze(0)
        if x.shape[1] > self.ctx:
            x = x[:, -self.ctx:]
        logits, _, h, _ = self.forward_chunk(x)
        return h[0].float(), logits[0].float()


def build_model(arm: str, tiny: bool = False, seed: int = SEED, device=None):
    cfg = cfg_for_arm(arm, tiny=tiny, seed=seed)
    seed_all(seed)
    model = PlasticLM(cfg)
    if device is not None:
        model = model.to(device)
    return model, cfg


def state_to_device(state, device):
    out = {}
    for lk, d in state.items():
        out[lk] = {k: (v.detach().to(device) if torch.is_tensor(v) else v) for k, v in d.items()}
    return out


# ============================================================== training assets
_P64 = np.uint64(0x100000001B3)


def window_hashes(arr, k: int = SHINGLE_K) -> np.ndarray:
    a = np.asarray(arr, dtype=np.uint64)
    if len(a) < k:
        return np.zeros(0, dtype=np.uint64)
    nwin = len(a) - k + 1
    h = np.zeros(nwin, dtype=np.uint64)
    mult = _P64
    for j in range(k):
        h = h * mult + (a[j:j + nwin] + np.uint64(1))
    return h


def load_heldout_books():
    if not DEV_BOOKS_NPZ.exists():
        raise FileNotFoundError(f"missing {DEV_BOOKS_NPZ}; run build_gs_8k_dev.py first")
    d = np.load(DEV_BOOKS_NPZ, allow_pickle=False)
    return {k: d[k] for k in d.files if k.startswith("pg")}


def heldout_shingles():
    books = load_heldout_books()
    arrs = [window_hashes(b, SHINGLE_K) for b in books.values()]
    return np.unique(np.concatenate(arrs))


def _has_hit(shingle_arr, ws):
    if len(shingle_arr) == 0 or len(ws) == 0:
        return False
    pos = np.searchsorted(shingle_arr, ws)
    pos = np.clip(pos, 0, len(shingle_arr) - 1)
    return bool((shingle_arr[pos] == ws).any())


def boundaries_cmd(args=None):
    DEV_ART.mkdir(parents=True, exist_ok=True)
    meta = json.loads(CORPUS_META.read_text(encoding="utf-8"))
    chars = {int(b["id"]): int(b["chars"]) for b in meta["books"]}
    train_ids = [int(x) for x in meta["train_ids"]]
    train_txt = TRAIN_TXT.read_text(encoding="utf-8")
    expect = sum(chars[i] for i in train_ids) + 2 * (len(train_ids) - 1) + 1
    if abs(expect - len(train_txt)) > 2:
        raise RuntimeError(f"train.txt length mismatch {len(train_txt)} vs {expect}")
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(TOK_PATH))
    train_len = len(np.memmap(TRAIN_BIN, dtype=np.uint16, mode="r"))
    t0 = time.time()
    bnd = []
    c = tot = 0
    for k, bid in enumerate(train_ids):
        clen = chars[bid]
        seg = train_txt[c:c + clen]
        ntok = 0
        for i in range(0, len(seg), 500_000):
            ntok += len(tok.encode(seg[i:i + 500_000], add_special_tokens=False).ids)
        bnd.append({"book_id": bid, "tok_start": int(tot), "tok_end": int(tot + ntok), "chars": clen})
        tot += ntok
        c += clen + 2
        if (k + 1) % 60 == 0:
            print(f"[p8-bound] {k+1}/{len(train_ids)} books {tot} tokens ({time.time()-t0:.0f}s)", flush=True)
    drift = tot - train_len
    if abs(drift) > max(5000, int(0.001 * train_len)):
        raise RuntimeError(f"boundary drift too large {drift}")
    out = {"created_utc": now_utc(), "tokenizer_sha256": sha_or_none(TOK_PATH),
           "train_bin_sha256": sha_or_none(TRAIN_BIN), "train_len": int(train_len),
           "recomputed_tokens": int(tot), "drift_tokens": int(drift), "n_books": len(bnd),
           "boundaries": bnd}
    BOUNDARIES_PATH.write_text(json.dumps(out), encoding="utf-8")
    print(f"[p8-bound] wrote {BOUNDARIES_PATH} books={len(bnd)} tok={tot} drift={drift} ({time.time()-t0:.0f}s)", flush=True)
    return out


def load_boundaries():
    if not BOUNDARIES_PATH.exists():
        raise FileNotFoundError(f"missing {BOUNDARIES_PATH}; run `plastic_8k.py boundaries`")
    d = json.loads(BOUNDARIES_PATH.read_text(encoding="utf-8"))
    return d, d["boundaries"]


def _book_ranges(boundaries, length):
    out = []
    for b in boundaries:
        s = int(b["tok_start"])
        e = int(b["tok_end"]) - length
        if e > s:
            out.append((int(b["book_id"]), s, e))
    return out


def _sample_offsets(rng, ranges, probs, n):
    lens = np.asarray([e - s for _, s, e in ranges], dtype=np.float64)
    p = lens / lens.sum()
    out = []
    idx = rng.choice(len(ranges), size=int(n), p=p)
    for bi in idx:
        bid, s, e = ranges[int(bi)]
        out.append([int(rng.integers(int(s), int(e))), int(bid)])
    return out


def windows_cmd(args=None):
    DEV_ART.mkdir(parents=True, exist_ok=True)
    _, boundaries = load_boundaries()
    sh = heldout_shingles()
    mm = np.memmap(TRAIN_BIN, dtype=np.uint16, mode="r")
    n_tok = len(mm)
    w_ranges = _book_ranges(boundaries, CTX + 1)
    e_ranges = _book_ranges(boundaries, EP_LEN + 1)
    n_steps = int(STEPS)

    def clean(off, length):
        arr = np.asarray(mm[int(off):int(off) + length], dtype=np.uint64) if length > SHINGLE_K else np.asarray(
            mm[int(off):int(off) + length + SHINGLE_K], dtype=np.uint64)
        return not _has_hit(sh, window_hashes(arr, SHINGLE_K))

    rng = np.random.default_rng(DATA_SEED)
    lens_w = np.asarray([e - s for _, s, e in w_ranges], dtype=np.float64)
    p_w = lens_w / lens_w.sum()
    lens_e = np.asarray([e - s for _, s, e in e_ranges], dtype=np.float64)
    p_e = lens_e / lens_e.sum()
    steps_data = []
    rej_w = rej_e = 0
    t0 = time.time()
    for s in range(n_steps):
        row = []
        for _ in range(NTP_SLOTS):
            for _try in range(2000):
                bid, a, e = w_ranges[int(rng.choice(len(w_ranges), p=p_w))]
                off = int(rng.integers(int(a), int(e)))
                if clean(off, CTX):
                    row.append([off, int(bid)])
                    break
                rej_w += 1
            else:
                raise RuntimeError("cannot sample clean NTP window")
        for _ in range(EP_SLOTS):
            for _try in range(2000):
                bid, a, e = e_ranges[int(rng.choice(len(e_ranges), p=p_e))]
                off = int(rng.integers(int(a), int(e)))
                if clean(off, EP_LEN):
                    row.append([off, int(bid)])
                    break
                rej_e += 1
            else:
                raise RuntimeError("cannot sample clean episode anchor")
        steps_data.append(row)
        if (s + 1) % 10000 == 0:
            print(f"[p8-win] {s+1}/{n_steps} steps ({time.time()-t0:.0f}s) rej {rej_w}/{rej_e}", flush=True)
    payload = {
        "schema": "plastic_8k_windows_v1", "created_utc": now_utc(), "seed": DATA_SEED,
        "steps": n_steps, "ntp_slots": NTP_SLOTS, "ep_slots": EP_SLOTS, "ctx": CTX, "ep_len": EP_LEN,
        "n_windows": n_steps * NTP_SLOTS, "n_episode_anchors": n_steps * EP_SLOTS,
        "n_token_positions": n_steps * TOKENS_PER_STEP,
        "n_heldout_shingles": int(len(sh)),
        "n_rejected_ntp_windows": int(rej_w), "n_rejected_episode_anchors": int(rej_e),
        "train_bin_sha256": sha_or_none(TRAIN_BIN), "boundaries_sha256": sha_or_none(BOUNDARIES_PATH),
        "heldout_books_sha256": sha_or_none(DEV_BOOKS_NPZ),
        "steps_data": steps_data,
    }
    WINDOWS_PATH.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(f"[p8-win] wrote {WINDOWS_PATH} steps={n_steps} rej_ntp={rej_w} rej_ep={rej_e} ({time.time()-t0:.0f}s)", flush=True)
    return payload


def load_windows():
    if not WINDOWS_PATH.exists():
        raise FileNotFoundError(f"missing {WINDOWS_PATH}; run `plastic_8k.py windows`")
    return json.loads(WINDOWS_PATH.read_text(encoding="utf-8"))


def _find_earlier_occurrence(mm, off, q, lo, hi, L, gold):
    """Scan a 1024-token stream at `off` for an earlier identical span p_rel in [q-hi, q-lo]."""
    p_lo = max(0, q - hi)
    p_hi = q - lo
    if p_hi <= p_lo:
        return -1
    seg = np.asarray(mm[off + p_lo: off + p_hi + 1], dtype=np.int64)
    hits = np.flatnonzero(seg == int(gold[0]))
    if len(hits) == 0:
        return -1
    for hpos in hits:
        p = p_lo + int(hpos)
        if p + L <= q and [int(x) for x in mm[off + p: off + p + L]] == gold:
            return int(p)
    return -1


def episodes_cmd(args=None):
    DEV_ART.mkdir(parents=True, exist_ok=True)
    win = load_windows()
    n_steps = int(win["steps"])
    mm = np.memmap(TRAIN_BIN, dtype=np.uint16, mode="r")
    _, boundaries = load_boundaries()
    sh = heldout_shingles()
    n_ep = n_steps * EP_SLOTS
    kind = np.zeros(n_ep, dtype=np.int8)          # 0 = long-range, 1 = short-range
    off_arr = np.zeros(n_ep, dtype=np.int32)
    q_arr = np.zeros(n_ep, dtype=np.int16)
    p_arr = np.zeros(n_ep, dtype=np.int16)
    L_arr = np.zeros(n_ep, dtype=np.int8)
    gold = np.zeros((n_ep, 3), dtype=np.int16)
    fallback = np.zeros(n_ep, dtype=bool)
    t0 = time.time()
    L_PROBS = (0.5, 0.3, 0.2)

    def stream_clean(off):
        arr = np.asarray(mm[int(off):int(off) + EP_LEN], dtype=np.uint64)
        return not _has_hit(sh, window_hashes(arr, SHINGLE_K))

    for s in range(n_steps):
        for slot in range(EP_SLOTS):
            idx = s * EP_SLOTS + slot
            off = int(win["steps_data"][s][NTP_SLOTS + slot][0])
            seed_seq = np.random.SeedSequence([DATA_SEED, s, slot, 20261224])
            rng = np.random.default_rng(seed_seq)
            want_long = (slot == 0)
            got = False
            tries = 0
            while tries < EP_FALLBACK_MAX_TRIES and not got:
                tries += 1
                if tries == EP_FALLBACK_MAX_TRIES:
                    # final attempts bias to L=1 (easiest to match)
                    L = 1
                else:
                    L = int(rng.choice([1, 2, 3], p=L_PROBS))
                q = int(rng.integers(EP_Q_MIN, EP_LEN - L))
                g = [int(x) for x in np.asarray(mm[off + q: off + q + L])]
                if SENTINEL_ID in g:
                    continue
                if want_long:
                    p = _find_earlier_occurrence(mm, off, q, LONG_DIST[0], LONG_DIST[1], L, g)
                    if p < 0:
                        continue
                    kk = 0
                else:
                    p = _find_earlier_occurrence(mm, off, q, SHORT_DIST[0], SHORT_DIST[1], L, g)
                    if p < 0 or p < 768:
                        continue
                    kk = 1
                if not stream_clean(off):
                    continue
                kind[idx], off_arr[idx], q_arr[idx], p_arr[idx], L_arr[idx] = kk, off, q, p, L
                gold[idx, :L] = g
                got = True
            if not got:
                # deterministic fallback: short-range L=1 anywhere earlier in the final chunk
                fb_ok = False
                for q in range(900, 1020):
                    g0 = int(mm[off + q])
                    if g0 == SENTINEL_ID:
                        continue
                    for p in range(770, q - 4):
                        if int(mm[off + p]) == g0:
                            kind[idx], off_arr[idx], q_arr[idx], p_arr[idx], L_arr[idx] = 1, off, q, p, 1
                            gold[idx, 0] = g0
                            fallback[idx] = True
                            fb_ok = True
                            break
                    if fb_ok:
                        break
                if not fb_ok:
                    raise RuntimeError(f"episode build failed at step {s} slot {slot}")
        if (s + 1) % 10000 == 0:
            print(f"[p8-ep] {s+1}/{n_steps} ({time.time()-t0:.0f}s)", flush=True)
    np.savez(EPISODES_PATH, kind=kind, off=off_arr, q=q_arr, p=p_arr, L=L_arr, gold=gold, fallback=fallback,
             meta=json.dumps({
                 "schema": "plastic_8k_episodes_v1", "created_utc": now_utc(), "seed": DATA_SEED,
                 "steps": n_steps, "ep_slots": EP_SLOTS, "n_episodes": int(n_ep),
                 "n_long": int((kind == 0).sum()), "n_short": int((kind == 1).sum()),
                 "n_fallback": int(fallback.sum()), "ep_len": EP_LEN, "ep_chunks": EP_CHUNKS,
                 "sentinel_id": SENTINEL_ID, "long_dist": list(LONG_DIST), "short_dist": list(SHORT_DIST),
                 "q_min": EP_Q_MIN, "ltm_steps": STEPS,
                 "windows_sha256": sha_or_none(WINDOWS_PATH), "train_bin_sha256": sha_or_none(TRAIN_BIN),
             }))
    summ = {"n_episodes": int(n_ep), "n_long": int((kind == 0).sum()), "n_short": int((kind == 1).sum()),
            "n_fallback": int(fallback.sum()), "elapsed_s": round(time.time() - t0, 1)}
    print(f"[p8-ep] wrote {EPISODES_PATH} {summ}", flush=True)
    return summ


def load_episodes():
    if not EPISODES_PATH.exists():
        raise FileNotFoundError(f"missing {EPISODES_PATH}; run `plastic_8k.py episodes`")
    d = np.load(EPISODES_PATH, allow_pickle=False)
    return {k: d[k] for k in d.files if k != "meta"}


def make_episode_stream(mm, ep, idx):
    """Materialize one episode -> (x (1024,) int64 with sentinel, loss_pos_in_chunk3 list, gold list)."""
    off = int(ep["off"][idx]); q = int(ep["q"][idx]); L = int(ep["L"][idx])
    gold = [int(x) for x in ep["gold"][idx][:L]]
    x = np.asarray(mm[off:off + EP_LEN], dtype=np.int64).copy()
    x[q:q + L] = SENTINEL_ID
    loss_pos = [q + i - 1 for i in range(L)]
    return x, loss_pos, gold


def leakage_cmd(args=None):
    DEV_ART.mkdir(parents=True, exist_ok=True)
    win = load_windows()
    eps = load_episodes()
    sh = heldout_shingles()
    mm = np.memmap(TRAIN_BIN, dtype=np.uint16, mode="r")
    n_ntp = hit_ntp = 0
    for step in win["steps_data"]:
        for off, _bid in step[:NTP_SLOTS]:
            n_ntp += 1
            arr = np.asarray(mm[int(off):int(off) + CTX], dtype=np.uint64)
            if _has_hit(sh, window_hashes(arr, SHINGLE_K)):
                hit_ntp += 1
    n_ep = hit_ep = 0
    n_ep_streams = int(len(eps["off"]))
    for i in range(n_ep_streams):
        n_ep += 1
        off = int(eps["off"][i])
        arr = np.asarray(mm[off:off + EP_LEN], dtype=np.uint64)
        if _has_hit(sh, window_hashes(arr, SHINGLE_K)):
            hit_ep += 1
    # sanity: windows/episode anchors stay inside train-book boundaries
    _, boundaries = load_boundaries()
    bad = 0
    for step in win["steps_data"]:
        for j, (off, bid) in enumerate(step):
            length = CTX if j < NTP_SLOTS else EP_LEN
            b = next((x for x in boundaries if int(x["book_id"]) == int(bid)), None)
            if b is None or int(off) < int(b["tok_start"]) or int(off) + length > int(b["tok_end"]):
                bad += 1
    leak = {
        "schema": "plastic_8k_leakage_v1", "created_utc": now_utc(), "shingle_k": SHINGLE_K,
        "n_windows_checked": int(n_ntp), "n_windows_with_heldout_shingle": int(hit_ntp),
        "n_episode_streams_checked": int(n_ep), "n_episode_streams_with_heldout_shingle": int(hit_ep),
        "n_anchor_boundary_violations": int(bad),
        "heldout_books": sorted(int(k[2:]) for k in load_heldout_books().keys()),
        "n_heldout_shingles": int(len(sh)),
        "window_match_rate": round(hit_ntp / max(n_ntp, 1), 8),
        "episode_match_rate": round(hit_ep / max(n_ep, 1), 8),
        "train_bin_sha256": sha_or_none(TRAIN_BIN),
        "windows_sha256": sha_or_none(WINDOWS_PATH), "episodes_sha256": sha_or_none(EPISODES_PATH),
    }
    LEAKAGE_PATH.write_text(json.dumps(leak, indent=1) + "\n", encoding="utf-8")
    print(f"[p8-leak] ntp {hit_ntp}/{n_ntp} ep {hit_ep}/{n_ep} boundary_viol {bad}", flush=True)
    if hit_ntp or hit_ep or bad:
        raise RuntimeError(f"leakage/boundary audit failed: {leak}")
    return leak


# ============================================================== trainer helpers
def lr_at_step(s: int) -> float:
    if s < WARMUP:
        return LR * (s + 1) / WARMUP
    prog = (s - WARMUP) / max(1, STEPS - WARMUP)
    return LR_MIN + 0.5 * (LR - LR_MIN) * (1.0 + math.cos(math.pi * prog))


def _merge_stats(acc, st):
    for k, v in st.items():
        acc.setdefault(k, []).append(float(v))


def _mean_stats(acc):
    return {k: round(float(np.mean(v)), 6) for k, v in acc.items()}


def train_step_loss(model, mm, win_row, eps, step, device, flags=None, ep_streams=None):
    """One optimisation step -> (total_loss, info dict). Identical data for every arm.

    `ep_streams` (optional, extension card t_b6002d79): explicit list of EP_SLOTS tuples
    (x int64 (1024,), loss_pos list, gold list, kind int) used instead of `make_episode_stream`
    on the parent episode plan; everything else is unchanged.
    """
    # 1) 8 NTP windows (independent 256-token windows)
    xs, ys = [], []
    for j in range(NTP_SLOTS):
        off = int(win_row[j][0])
        xs.append(np.asarray(mm[off:off + CTX], dtype=np.int64))
        ys.append(np.asarray(mm[off + 1:off + CTX + 1], dtype=np.int64))
    x = torch.from_numpy(np.stack(xs)).to(device)
    y = torch.from_numpy(np.stack(ys)).to(device)
    logits, _h, _st, lstats = model.forward_chunk(x, state=None, flags=flags)
    ce_ntp = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1))
    info = {"ce_ntp": float(ce_ntp.detach())}
    st_acc = {}
    for lk, st in lstats.items():
        _merge_stats(st_acc, {f"L{lk}.{k}": v for k, v in st.items()})
    # 2) 2 episodes x 4 chunks (state carried with grad through the full 1024-token stream)
    ep_losses = []
    ep_counts = []
    ep_types = []
    streams = []
    if ep_streams is not None:
        if len(ep_streams) != EP_SLOTS:
            raise ValueError(f"ep_streams must have {EP_SLOTS} entries")
        for st in ep_streams:
            streams.append((np.asarray(st[0], dtype=np.int64), list(st[1]), list(st[2]), int(st[3])))
    else:
        for slot in range(EP_SLOTS):
            idx = step * EP_SLOTS + slot
            sx, lpos, sgold = make_episode_stream(mm, eps, idx)
            streams.append((sx, lpos, sgold, int(eps["kind"][idx])))
    xb = torch.from_numpy(np.stack([s[0] for s in streams])).to(device)      # (2,1024)
    state = None
    ep_logits_last = None
    for c in range(EP_CHUNKS):
        xc = xb[:, c * CTX:(c + 1) * CTX]
        logits_c, _h, state, lstats_c = model.forward_chunk(xc, state=state, flags=flags)
        if c == EP_CHUNKS - 1:
            ep_logits_last = logits_c.float()
        for lk, st in lstats_c.items():
            _merge_stats(st_acc, {f"L{lk}.{k}": v for k, v in st.items()})
    # gather scored positions (all in the final chunk)
    tot = 0.0
    n_sc = 0
    per_kind = {}
    for b, (sx, lpos, sgold, kind_b) in enumerate(streams):
        for i, p in enumerate(lpos):
            local = p - (EP_CHUNKS - 1) * CTX
            if not (0 <= local < CTX):
                raise RuntimeError(f"episode loss position {p} outside final chunk")
            lp = ep_logits_last[b, local]
            ce = F.cross_entropy(lp.unsqueeze(0), torch.tensor([sgold[i]], device=device))
            tot = tot + ce
            pk = per_kind.setdefault(int(kind_b), [0.0, 0])
            pk[0] += float(ce.detach())
            pk[1] += 1
            n_sc += 1
        ep_types.append(kind_b)
    ce_ep = tot / max(n_sc, 1)
    info["ce_ep"] = float(ce_ep.detach())
    info["ep_n_scored"] = int(n_sc)
    info["ep_types"] = ep_types
    info["ce_long"] = (per_kind[0][0] / per_kind[0][1]) if per_kind.get(0, [0, 0])[1] else None
    info["ce_short"] = (per_kind[1][0] / per_kind[1][1]) if per_kind.get(1, [0, 0])[1] else None
    info["per_kind"] = {str(k): {"ce": round(v[0] / max(v[1], 1), 6), "n_scored": int(v[1])}
                        for k, v in sorted(per_kind.items())}
    loss = ce_ntp + EP_BETA * ce_ep
    info["loss"] = float(loss.detach())
    info["stats"] = _mean_stats(st_acc)
    return loss, info


def eval_val_nll(model, val_mm, starts, device, chunk=VAL_CHUNK, use_amp=True):
    model.eval()
    nll = ok = n = 0
    amp = bool(use_amp) and device.type == "cuda"
    with torch.inference_mode():
        for i in range(0, len(starts), int(chunk)):
            ss = starts[i:i + int(chunk)]
            xs = np.stack([val_mm[int(s):int(s) + CTX] for s in ss]).astype(np.int64)
            ys = np.stack([val_mm[int(s) + 1:int(s) + CTX + 1] for s in ss]).astype(np.int64)
            x = torch.from_numpy(xs).to(device)
            y = torch.from_numpy(ys).to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                logits, _h, _st, _ls = model.forward_chunk(x, state=None, flags=None)
            lf = logits.float()
            nll += float(F.cross_entropy(lf.reshape(-1, lf.size(-1)), y.reshape(-1), reduction="sum"))
            ok += int((lf.argmax(-1) == y).sum())
            n += int(y.numel())
    model.train()
    return {"val_nll": nll / max(n, 1), "val_top1": ok / max(n, 1), "n_tokens": int(n)}


def val_starts_grid(n_tokens: int):
    return np.clip(np.linspace(0, max(1, n_tokens - CTX - 2), VAL_EVAL_BATCHES * VAL_BATCH, dtype=np.int64),
                   0, max(1, n_tokens - CTX - 2))


def save_ckpt(path, model, opt, state):
    ck = {"config": model.cfg, "model": model.state_dict(),
          "opt": opt.state_dict() if opt is not None else None, "state": state,
          "saved": now_utc()}
    tmp = Path(str(path) + ".tmp")
    torch.save(ck, tmp)
    tmp.replace(path)


def train_cmd(args):
    arm = args.arm
    if arm not in ARM_SPECS:
        raise ValueError(arm)
    ART.mkdir(parents=True, exist_ok=True)
    out_dir = Path(args.out_dir) if args.out_dir else (ART / arm)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = device_of(args.device)
    seed_all(SEED)
    win = load_windows()
    eps = load_episodes()
    mm = np.memmap(TRAIN_BIN, dtype=np.uint16, mode="r")
    model, cfg = build_model(arm, tiny=bool(args.tiny), seed=SEED, device=device)
    if model.head.weight.data_ptr() != model.tok_emb.weight.data_ptr():
        raise RuntimeError("tied embedding/head weights expected")
    opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(BETA1, BETA2), weight_decay=WD)
    target_steps = int(args.max_steps) if args.max_steps else int(STEPS)
    state = {"arm": arm, "step": 0, "target_steps": target_steps, "completed": False, "history": [],
             "train_seconds": 0.0, "tokens_seen": 0, "seed": SEED, "tokens_per_step": TOKENS_PER_STEP,
             "n_params": model.num_params(), "n_added_params": model.n_added_params(),
             "from_scratch": True, "init": "random (seed_all(SEED) before PlasticLM construction)"}
    ckpt_path = out_dir / "ckpt.pt"
    log_path = out_dir / "train_log.jsonl"
    if args.resume and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        if ck.get("opt") is not None:
            opt.load_state_dict(ck["opt"])
        state = ck["state"]
        print(f"[p8-train] resumed {arm} step={state['step']}/{state['target_steps']}", flush=True)
    if model.head.weight.data_ptr() != model.tok_emb.weight.data_ptr():
        raise RuntimeError("tied weights broken after load_state_dict")
    (out_dir / "run_meta.json").write_text(json.dumps({
        "arm": arm, "config": cfg, "params": model.num_params(), "added_params": model.n_added_params(),
        "seed": SEED, "steps": target_steps, "tokens_per_step": TOKENS_PER_STEP,
        "tokens_total": target_steps * TOKENS_PER_STEP, "lr": LR, "warmup": WARMUP, "wd": WD,
        "episode_beta": EP_BETA, "from_scratch": True, "device": str(device),
        "started": now_utc()}, indent=1), encoding="utf-8")
    print(f"[p8-train] arm={arm} kind={cfg['plastic_kind']} params={model.num_params()} "
          f"added={model.n_added_params()} steps={state['target_steps']} tokens/step={TOKENS_PER_STEP} "
          f"device={device} max_seconds={args.max_seconds} tiny={bool(args.tiny)}", flush=True)
    val_mm = np.memmap(VAL_BIN, dtype=np.uint16, mode="r")
    val_starts = val_starts_grid(len(val_mm))
    steps_data = win["steps_data"]
    t0 = time.time()
    run_t0 = t0
    log_every = int(args.log_every)
    val_every = int(args.val_every)
    while state["step"] < state["target_steps"]:
        if args.max_seconds and (time.time() - run_t0) >= float(args.max_seconds):
            break
        s = int(state["step"])
        lr = lr_at_step(s) if not args.tiny else LR
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            loss, info = train_step_loss(model, mm, steps_data[s % len(steps_data)], eps, s, device)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        opt.step()
        state["step"] = s + 1
        state["tokens_seen"] = int(state["step"]) * TOKENS_PER_STEP
        if not math.isfinite(float(info["loss"])):
            (out_dir / "train.json").write_text(json.dumps({**state, "diverged_at": state["step"]}), encoding="utf-8")
            raise RuntimeError(f"non-finite loss at step {state['step']}")
        if state["step"] % log_every == 0 or state["step"] == 1 or state["step"] == state["target_steps"]:
            rec = {"step": state["step"], "lr": round(lr, 7), "elapsed_s": round(time.time() - t0, 1),
                   "tok_per_s": round(state["tokens_seen"] / max(time.time() - run_t0, 1e-6), 1), **info}
            state["history"].append(rec)
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[p8-train] {arm} step={state['step']}/{state['target_steps']} loss={info['loss']:.4f} "
                  f"ntp={info['ce_ntp']:.4f} ep={info['ce_ep']:.4f} ({rec['elapsed_s']}s)", flush=True)
        if val_every > 0 and state["step"] % val_every == 0 and state["step"] < state["target_steps"]:
            ev = eval_val_nll(model, val_mm, val_starts, device)
            rec = {"type": "val", "step": state["step"], **ev, "elapsed_s": round(time.time() - t0, 1)}
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[p8-val] {arm} step={state['step']} val_nll={ev['val_nll']:.4f} top1={ev['val_top1']:.4f}", flush=True)
        if state["step"] % CKPT_EVERY == 0 and state["step"] < state["target_steps"]:
            state["train_seconds"] = float(state.get("train_seconds", 0.0)) + (time.time() - t0)
            save_ckpt(ckpt_path, model, opt, state)
            t0 = time.time()
            print(f"[p8-train] saved resume checkpoint at step {state['step']}", flush=True)
    if state["step"] >= state["target_steps"]:
        state["completed"] = True
    state["train_seconds"] = float(state.get("train_seconds", 0.0)) + (time.time() - t0)
    save_ckpt(ckpt_path, model, opt, state if not state["completed"] else {**state, "opt_saved": False})
    out = {
        "created_utc": now_utc(), "arm": arm, "config": cfg, "completed": bool(state["completed"]),
        "step": int(state["step"]), "target_steps": int(state["target_steps"]),
        "tokens_seen": int(state["tokens_seen"]), "tokens_target": int(state["target_steps"]) * TOKENS_PER_STEP,
        "train_seconds": round(float(state["train_seconds"]), 2),
        "tok_per_s": round(float(state["tokens_seen"]) / max(float(state["train_seconds"]), 1e-9), 1),
        "n_params": model.num_params(), "n_added_params": model.n_added_params(),
        "seed": SEED, "lr": LR, "warmup": WARMUP, "episode_beta": EP_BETA, "from_scratch": True,
        "history": state["history"], "ckpt_sha256": sha_or_none(ckpt_path),
        "train_bin_sha256": sha_or_none(TRAIN_BIN), "windows_sha256": sha_or_none(WINDOWS_PATH),
        "episodes_sha256": sha_or_none(EPISODES_PATH),
    }
    (out_dir / "train.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[p8-train] {arm} step={state['step']}/{state['target_steps']} completed={out['completed']} "
          f"tok/s={out['tok_per_s']} wrote {out_dir / 'train.json'}", flush=True)
    del model, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


# ===================================================================== scoring
def end_aligned_chunks(N: int, ctx: int = CTX):
    chunks = []
    end = int(N)
    while end > 0:
        start = max(0, end - ctx)
        chunks.append((start, end))
        end = start
    return list(reversed(chunks)) if N > 0 else []


def flags_for_plug(plug):
    if plug is None:
        return None
    if plug == "gateoff":
        return {"gate": "off"}
    if plug == "gate1":
        return {"gate": "one"}
    if plug == "stateoff":
        return {"stateoff": True}
    if plug == "randomwrite":
        return {"randomwrite": True}
    raise ValueError(f"unknown plug {plug}")


class StreamScorer:
    """Chunked streaming scorer: end-aligned <=256-token chunks, plastic state carried across."""

    def __init__(self, model, device, plug=None, use_amp=True):
        self.model = model
        self.device = device
        self.plug = plug
        self.use_amp = bool(use_amp) and device.type == "cuda"
        self.has_state = (model.kind != "none")
        self.stateoff = (plug == "stateoff")
        self.base_flags = flags_for_plug(plug) if plug not in (None, "stateoff") else None
        self._prompt_cache = {}

    def _flags(self, chunk_idx):
        if self.plug == "randomwrite":
            return {"randomwrite": True, "rw_seed": RW_BASE_SEED + int(chunk_idx)}
        return self.base_flags

    @torch.inference_mode()
    def logprobs_at(self, ids_list, positions):
        """Return list of log-prob vectors (V float32 numpy) at given absolute positions.

        position p's logits predict token p+1. Non-plastic models process only chunks that
        contain requested positions (chunks are independent without state).
        """
        positions = [int(p) for p in positions]
        if not positions:
            return []
        N = len(ids_list)
        for p in positions:
            if p < 0 or p >= N:
                raise ValueError(f"position {p} out of range for sequence len {N}")
        chunks = end_aligned_chunks(N, CTX)
        need = set(positions)
        out = {}
        if not self.has_state:
            for ci, (a, b) in enumerate(chunks):
                ps = [p for p in positions if a <= p < b]
                if not ps:
                    continue
                xc = torch.tensor([[int(t) for t in ids_list[a:b]]], dtype=torch.long, device=self.device)
                with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_amp):
                    logits, _h, _st, _ls = self.model.forward_chunk(xc, state=None, flags=self._flags(ci))
                lp = torch.log_softmax(logits[0].float(), dim=-1)
                for p in ps:
                    out[p] = lp[p - a]
            return [out[p].cpu().numpy() for p in positions]
        state = None
        for ci, (a, b) in enumerate(chunks):
            xc = torch.tensor([[int(t) for t in ids_list[a:b]]], dtype=torch.long, device=self.device)
            with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_amp):
                logits, _h, state, _ls = self.model.forward_chunk(
                    xc, state=None if self.stateoff else state, flags=self._flags(ci))
            ps = [p for p in positions if a <= p < b]
            if ps:
                lp = torch.log_softmax(logits[0].float(), dim=-1)
                for p in ps:
                    out[p] = lp[p - a]
        return [out[p].cpu().numpy() for p in positions]

    def score_span(self, pid, aid):
        pid = [int(x) for x in pid]
        aid = [int(x) for x in aid]
        seq = pid + aid[:-1]
        positions = [len(pid) - 1 + i for i in range(len(aid))]
        lps = self.logprobs_at(seq, positions)
        nll = 0.0
        am = []
        for lp, t in zip(lps, aid):
            nll += -float(lp[t])
            am.append(int(np.argmax(lp)))
        first_ok = bool(am and am[0] == aid[0])
        exact = bool(len(am) == len(aid) and all(a == b for a, b in zip(am, aid)))
        return {"nll": float(nll), "n_tokens": len(aid), "nll_per_token": float(nll / max(len(aid), 1)),
                "first_token_top1": int(first_ok), "span_exact_top1": int(exact),
                "pred_id": int(am[0]) if am else None}

    def prompt_last_logp(self, pid):
        key = tuple(int(x) for x in pid)
        if key not in self._prompt_cache:
            if len(self._prompt_cache) > 4000:
                self._prompt_cache.clear()
            self._prompt_cache[key] = self.logprobs_at(pid, [len(pid) - 1])[0]
        return self._prompt_cache[key]

    def score_candidates(self, pid, cand_ids):
        pid = [int(x) for x in pid]
        pl = self.prompt_last_logp(pid)
        rows = []
        for cid in cand_ids:
            cid = [int(x) for x in cid]
            if len(cid) == 1:
                nll = -float(pl[cid[0]])
            else:
                lps = self.logprobs_at(pid + cid[:-1], [len(pid) - 1 + i for i in range(len(cid))])
                nll = -sum(float(lp[t]) for lp, t in zip(lps, cid))
            rows.append({"nll": float(nll), "n": len(cid), "nll_per_token": float(nll / len(cid))})
        best = min(range(len(rows)), key=lambda j: rows[j]["nll_per_token"])
        return rows, best


def load_dev_tasks():
    if not DEV_META.exists():
        raise FileNotFoundError(f"missing {DEV_META}; run build_gs_8k_dev.py")
    meta = json.loads(DEV_META.read_text(encoding="utf-8"))
    sha = gs.sha256_file(DEV_TASKS)
    if sha != meta["tasks_sha256"]:
        raise RuntimeError(f"8k dev tasks sha mismatch: {sha[:12]} != {meta['tasks_sha256'][:12]}")
    tasks = [json.loads(l) for l in DEV_TASKS.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_fam = {f: [] for f in FAMILIES}
    for t in tasks:
        by_fam[t["family"]].append(t)
    return tasks, meta, by_fam, sha


def eval_family(scorer, tasks, fam):
    rows = []
    t0 = time.time()
    if fam == "cloze_open":
        for t in tasks:
            r = scorer.score_span(t["prompt_ids"], t["answer_ids"])
            rows.append({"id": t["id"], "book": t["book"], "correct": r["span_exact_top1"],
                         "first_token_top1": r["first_token_top1"], "nll": r["nll"],
                         "n_tokens": r["n_tokens"], "nll_per_token": r["nll_per_token"],
                         "answer_tokens": t["answer_tokens"], "pred_id": r["pred_id"]})
        n = len(rows)
        summary = {"n": n, "correct": int(sum(r["correct"] for r in rows)),
                   "acc": round(sum(r["correct"] for r in rows) / max(n, 1), 4),
                   "first_token_top1": int(sum(r["first_token_top1"] for r in rows)),
                   "mean_nll_per_token": round(float(np.mean([r["nll_per_token"] for r in rows])), 5)}
    elif fam == "cloze_mc":
        for t in tasks:
            rs, best = scorer.score_candidates(t["prompt_ids"], t["candidate_ids"])
            ans = int(t["answer"])
            rows.append({"id": t["id"], "book": t["book"], "correct": int(best == ans),
                         "nll": rs[ans]["nll"], "n_tokens": rs[ans]["n"],
                         "nll_per_token": rs[ans]["nll_per_token"], "pred_id": best, "answer": ans,
                         "choice_nll": [r["nll"] for r in rs]})
        n = len(rows)
        summary = {"n": n, "correct": int(sum(r["correct"] for r in rows)),
                   "acc": round(sum(r["correct"] for r in rows) / max(n, 1), 4),
                   "mean_gold_nll_per_token": round(float(np.mean([r["nll_per_token"] for r in rows])), 5)}
    elif fam.startswith("recall_"):
        for t in tasks:
            r = scorer.score_span(t["ids"], t["answer_ids"])
            rows.append({"id": t["id"], "book": t["book"], "correct": r["span_exact_top1"],
                         "first_token_top1": r["first_token_top1"], "nll": r["nll"],
                         "n_tokens": r["n_tokens"], "nll_per_token": r["nll_per_token"],
                         "answer_tokens": t["answer_tokens"], "distance": t["distance"],
                         "pred_id": r["pred_id"]})
        n = len(rows)
        summary = {"n": n, "correct": int(sum(r["correct"] for r in rows)),
                   "acc": round(sum(r["correct"] for r in rows) / max(n, 1), 4),
                   "first_token_top1": int(sum(r["first_token_top1"] for r in rows)),
                   "mean_nll_per_token": round(float(np.mean([r["nll_per_token"] for r in rows])), 5),
                   "mean_distance": round(float(np.mean([r["distance"] for r in rows])), 1)}
    elif fam == "lm_block":
        bpt = float(json.loads(DEV_META.read_text(encoding="utf-8"))["bytes_per_token"])
        for t in tasks:
            ids = [int(x) for x in t["ids"]]
            state = None
            tot_nll = 0.0
            ok = nt = 0
            n_chunks = (len(ids) - 1) // CTX
            for ci in range(n_chunks):
                a = ci * CTX
                xc = torch.tensor([ids[a:a + CTX]], dtype=torch.long, device=scorer.device)
                yc = torch.tensor(ids[a + 1:a + CTX + 1], dtype=torch.long, device=scorer.device)
                with torch.inference_mode():
                    logits, _h, state, _ls = scorer.model.forward_chunk(
                        xc, state=None if (scorer.stateoff or not scorer.has_state) else state,
                        flags=scorer._flags(ci))
                lf = logits[0].float()
                tot_nll += float(F.cross_entropy(lf, yc, reduction="sum"))
                ok += int((lf.argmax(-1) == yc).sum())
                nt += int(yc.numel())
            rows.append({"id": t["id"], "book": t["book"], "n_tokens": int(nt),
                         "nll": float(tot_nll), "nll_per_token": float(tot_nll / max(nt, 1)),
                         "bpb": float(tot_nll / max(nt, 1) / math.log(2) / bpt),
                         "top1": float(ok / max(nt, 1))})
        n_tok = sum(r["n_tokens"] for r in rows)
        mean_nll = sum(r["nll"] for r in rows) / max(n_tok, 1)
        summary = {"n_blocks": len(rows), "n_tokens": int(n_tok),
                   "mean_nll_per_token": round(float(mean_nll), 5),
                   "bpb": round(float(mean_nll / math.log(2) / bpt), 5),
                   "top1": round(float(sum(r["top1"] * r["n_tokens"] for r in rows) / max(n_tok, 1)), 5),
                   "bytes_per_token": bpt}
    else:
        raise ValueError(fam)
    return {"rows": rows, "summary": summary, "elapsed_s": round(time.time() - t0, 1)}


def eval_tag(arm, plug=None):
    return f"eval_{arm}" + (f"_plug_{plug}" if plug else "")


def eval_cmd(args):
    arm = args.arm
    if arm not in ARM_SPECS:
        raise ValueError(arm)
    plug = args.plug
    if plug is not None:
        if plug not in PLUGS.get(arm, ()):
            raise ValueError(f"plug {plug} not registered for arm {arm}")
    EVALS.mkdir(parents=True, exist_ok=True)
    out_path = EVALS / f"{eval_tag(arm, plug)}.json"
    if out_path.exists() and not args.force:
        print(f"[p8-eval] exists, skipping {out_path}", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))
    ckpt_path = Path(args.ckpt) if args.ckpt else (ART / arm / "ckpt.pt")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"missing checkpoint {ckpt_path}")
    device = device_of(args.device)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not ck["state"].get("completed", False):
        raise RuntimeError(f"{arm} training not completed at step {ck['state'].get('step')}")
    cfg = ck["config"]
    model = PlasticLM(cfg)
    model.load_state_dict(ck["model"])
    if model.head.weight.data_ptr() != model.tok_emb.weight.data_ptr():
        raise RuntimeError("tied weights broken after load_state_dict")
    model = model.to(device).eval()
    tasks, meta, by_fam, tsha = load_dev_tasks()
    scorer = StreamScorer(model, device, plug=plug, use_amp=not bool(args.no_amp))
    t0 = time.time()
    fams = {}
    for fam in FAMILIES:
        fams[fam] = eval_family(scorer, by_fam[fam], fam)
        print(f"[p8-eval] {arm}{'@' + plug if plug else ''} {fam}: {fams[fam]['summary']} ({fams[fam]['elapsed_s']}s)", flush=True)
    out = {
        "schema": "plastic_8k_eval_v1", "created_utc": now_utc(), "arm": arm, "plug": plug,
        "config": cfg, "params": model.num_params(), "added_params": model.n_added_params(),
        "checkpoint": str(ckpt_path.relative_to(ROOT)).replace("\\", "/") if ckpt_path.is_relative_to(ROOT) else str(ckpt_path),
        "checkpoint_sha256": sha_or_none(ckpt_path),
        "train_step": int(ck["state"].get("step", -1)),
        "tasks_sha256": tsha, "dev_meta_schema": meta["schema"],
        "families": fams, "elapsed_s": round(time.time() - t0, 1),
        "device": str(device), "amp": not bool(args.no_amp) and device.type == "cuda",
        "plug_description": {"gateoff": "P1 coincidence gate eta := 0 (no writes, state stays zero)",
                             "gate1": "P1 coincidence gate eta := 1 (writes always on; tag/slow as learned)",
                             "stateoff": "streaming state reset to zero at every 256-token chunk boundary",
                             "randomwrite": "learned gates, but v vectors permuted within each chunk (rw seed 777+chunk)",
                             }.get(plug, "learned"),
    }
    out_path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[p8-eval] wrote {out_path} ({out['elapsed_s']}s)", flush=True)
    return out


def val_cmd(args):
    arm = args.arm
    VAL_DIR.mkdir(parents=True, exist_ok=True)
    out_path = VAL_DIR / f"val_{arm}.json"
    if out_path.exists() and not args.force:
        print(f"[p8-val] exists, skipping {out_path}", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))
    ckpt_path = ART / arm / "ckpt.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"missing checkpoint {ckpt_path}")
    device = device_of(args.device)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not ck["state"].get("completed", False):
        raise RuntimeError(f"{arm} training not completed at step {ck['state'].get('step')}")
    model = PlasticLM(ck["config"])
    model.load_state_dict(ck["model"])
    model = model.to(device).eval()
    val_mm = np.memmap(VAL_BIN, dtype=np.uint16, mode="r")
    starts = val_starts_grid(len(val_mm))
    t0 = time.time()
    ev = eval_val_nll(model, val_mm, starts, device)
    bpt = float(json.loads(CORPUS_META.read_text(encoding="utf-8")).get("bytes_per_token", 3.705))
    out = {"schema": "plastic_8k_val_v1", "created_utc": now_utc(), "arm": arm,
           "step": int(ck["state"].get("step", -1)), "checkpoint_sha256": sha_or_none(ckpt_path),
           "val_nll": round(ev["val_nll"], 6), "val_top1": round(ev["val_top1"], 5),
           "val_bpb": round(ev["val_nll"] / math.log(2) / bpt, 5), "n_tokens": ev["n_tokens"],
           "val_eval_batches": VAL_EVAL_BATCHES, "val_batch": VAL_BATCH, "val_ctx": CTX,
           "val_bin_sha256": sha_or_none(VAL_BIN), "elapsed_s": round(time.time() - t0, 1)}
    out_path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[p8-val] {arm} val_nll={out['val_nll']:.5f} bpb={out['val_bpb']:.4f} ({out['elapsed_s']}s)", flush=True)
    return out


# ======================================================================= stats
def cont_pair_test(rows_a, rows_b, field="nll_per_token", n_boot=4000, seed=1234):
    """Paired continuous difference (a - b): mean, task & book-cluster bootstrap 95% CIs."""
    ma = {str(r["id"]): r for r in rows_a}
    mb = {str(r["id"]): r for r in rows_b}
    ids = sorted(i for i in ma if i in mb)
    pairs = [(i, str(ma[i].get("book", "all")), float(ma[i][field]), float(mb[i][field])) for i in ids]
    n = len(pairs)
    if n == 0:
        return {"n": 0}
    diffs = [a - b for _, _, a, b in pairs]
    mean = float(np.mean(diffs))
    rng = random.Random(seed)
    task_boots, cl_boots = [], []
    clusters = sorted(set(c for _, c, _, _ in pairs))
    by_cl = {c: [] for c in clusters}
    for _, c, a, b in pairs:
        by_cl[c].append(a - b)
    G = len(clusters)
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        task_boots.append(float(np.mean([diffs[i] for i in idx])))
        samp = [clusters[rng.randrange(G)] for _ in range(G)]
        vals = []
        for c in samp:
            vals.extend(by_cl[c])
        cl_boots.append(float(np.mean(vals)) if vals else 0.0)
    task_boots.sort(); cl_boots.sort()

    def pct(v, q):
        pos = q * (len(v) - 1)
        lo, hi = int(math.floor(pos)), int(math.ceil(pos))
        return v[lo] if lo == hi else v[lo] * (hi - pos) + v[hi] * (pos - lo)

    per_book = {c: {"n": len(by_cl[c]), "mean_diff": round(float(np.mean(by_cl[c])), 6)} for c in clusters}
    return {"n": n, "n_clusters": G, "mean_diff": round(mean, 6),
            "task_bootstrap_ci": [round(pct(task_boots, .025), 6), round(pct(task_boots, .975), 6)],
            "cluster_bootstrap_ci": [round(pct(cl_boots, .025), 6), round(pct(cl_boots, .975), 6)],
            "per_book": per_book}


def _fams_rows(ev, fam):
    return ev["families"][fam]["rows"]


def summarize_cmd(args=None):
    evs = {}
    for arm in ARMS:
        p = EVALS / f"{eval_tag(arm)}.json"
        if not p.exists():
            raise FileNotFoundError(f"missing eval {p}")
        evs[arm] = json.loads(p.read_text(encoding="utf-8"))
    plug_evs = {}
    for arm, plugs in PLUGS.items():
        for plug in plugs:
            p = EVALS / f"{eval_tag(arm, plug)}.json"
            if p.exists():
                plug_evs[(arm, plug)] = json.loads(p.read_text(encoding="utf-8"))
    meta = json.loads(DEV_META.read_text(encoding="utf-8"))
    res = {"schema": "plastic_8k_results_v1", "created_utc": now_utc(), "card": "t_b68d52d0",
           "seed": SEED, "single_seed_pilot": True, "dev_tasks_sha256": meta["tasks_sha256"],
           "dev_meta_schema": meta["schema"],
           "protocol": "plastic_8k_protocol.md", "arms": {}}
    for arm in ARMS:
        ev = evs[arm]
        vp = VAL_DIR / f"val_{arm}.json"
        res["arms"][arm] = {
            "config": ev["config"], "params": ev["params"], "added_params": ev["added_params"],
            "checkpoint_sha256": ev.get("checkpoint_sha256"),
            "train_summary": {k: evs[arm].get(k) for k in ("train_step",)},
            "val": (json.loads(vp.read_text(encoding="utf-8")) if vp.exists() else None),
            "summaries": {fam: ev["families"][fam]["summary"] for fam in FAMILIES},
        }

    # ---- primary endpoint: recall_far top-1, Holm m=4 over PRIMARY_COMPARISONS
    prim = {}
    for a, b in PRIMARY_COMPARISONS:
        pt = sc.paired_primary_test(_fams_rows(evs[a], PRIMARY_FAMILY), _fams_rows(evs[b], PRIMARY_FAMILY),
                                    field="correct", cluster_key="book", n_boot=4000, seed=1234)
        ct = cont_pair_test(_fams_rows(evs[a], PRIMARY_FAMILY), _fams_rows(evs[b], PRIMARY_FAMILY),
                            field="nll_per_token")
        prim[f"{a}_vs_{b}"] = {"top1": pt, "nll": ct}
    raw_ps = [prim[f"{a}_vs_{b}"]["top1"]["mcnemar_exact_p"] for a, b in PRIMARY_COMPARISONS]
    adj = sc.holm(raw_ps)
    for (a, b), p_adj in zip(PRIMARY_COMPARISONS, adj):
        rec = prim[f"{a}_vs_{b}"]
        pt = rec["top1"]
        ci_cl = pt["cluster_bootstrap_pooled_ci_pp"]
        ci_task = pt["task_bootstrap_ci_pp"]
        improving = pt["diff_pp"] > 0
        ci_cl_excl = (ci_cl[0] > 0) if improving else (ci_cl[1] < 0)
        ci_task_excl = (ci_task[0] > 0) if improving else (ci_task[1] < 0)
        rec["holm_adjusted_p"] = round(float(p_adj), 6)
        rec["ci_cluster_excludes_zero"] = bool(ci_cl_excl)
        rec["ci_task_excludes_zero"] = bool(ci_task_excl)
        rec["cleared_gain"] = bool(improving and ci_cl_excl and ci_task_excl and p_adj < 0.05)
        rec["direction"] = "gain" if improving else ("loss" if pt["diff_pp"] < 0 else "tie")
    res["primary_recall_far"] = {"comparisons": prim, "holm_m": len(PRIMARY_COMPARISONS),
                                 "endpoint": "recall_far span-exact top-1 (paired, book-cluster bootstrap + exact McNemar)"}

    # ---- other families vs p0 for p1/p2/p0b
    others = {}
    for fam in ("cloze_open", "cloze_mc", "recall_near", "lm_block"):
        famrec = {}
        for a in ("p0b", "p1", "p2"):
            if fam == "lm_block":
                fa = _fams_rows(evs[a], fam)
                fb = _fams_rows(evs["p0"], fam)
                ct = cont_pair_test(fa, fb, field="bpb")
                ma = {r["id"]: r for r in fa}; mb = {r["id"]: r for r in fb}
                ids = sorted(i for i in ma if i in mb)
                nt = sum(ma[i]["n_tokens"] for i in ids)
                pooled = sum(ma[i]["nll"] - mb[i]["nll"] for i in ids) / max(nt, 1)
                ci = ct["cluster_bootstrap_ci"]
                famrec[a] = {"vs_p0": {"bpb_diff_mean_block": ct["mean_diff"],
                                       "bpb_diff_pooled": round(pooled / math.log(2) / meta["bytes_per_token"], 6),
                                       "ci_block_bootstrap": ci, "n_blocks": ct["n"], "per_book": ct["per_book"],
                                       "harm": bool(ci[0] > 0), "gain": bool(ci[1] < 0)}}
            else:
                pt = sc.paired_primary_test(_fams_rows(evs[a], fam), _fams_rows(evs["p0"], fam),
                                            field="correct", cluster_key="book", n_boot=4000, seed=1234)
                ct = cont_pair_test(_fams_rows(evs[a], fam), _fams_rows(evs["p0"], fam), field="nll_per_token")
                ci = pt["cluster_bootstrap_pooled_ci_pp"]
                famrec[a] = {"vs_p0": {"top1": pt, "nll": ct,
                                       "harm_top1_ci": bool(ci[1] < 0), "gain_top1_ci": bool(ci[0] > 0)}}
        # Holm m=3 (p0b,p1,p2 vs p0) per family for harm
        ps = [famrec[a]["vs_p0"]["top1"]["mcnemar_exact_p"] if fam != "lm_block" else 1.0
              for a in ("p0b", "p1", "p2")]
        if fam != "lm_block":
            adjs = sc.holm(ps)
            for a, pa in zip(("p0b", "p1", "p2"), adjs):
                famrec[a]["vs_p0"]["holm_mcnemar_p"] = round(float(pa), 6)
                ci = famrec[a]["vs_p0"]["top1"]["cluster_bootstrap_pooled_ci_pp"]
                famrec[a]["vs_p0"]["harm"] = bool(ci[1] < 0 and pa < 0.05)
                famrec[a]["vs_p0"]["gain"] = bool(ci[0] > 0 and pa < 0.05)
        others[fam] = famrec
    res["other_families_vs_p0"] = others

    # ---- MDE at observed p0 rates
    mde_obs = {}
    for fam in ("cloze_open", "cloze_mc", "recall_far", "recall_near"):
        sm = evs["p0"]["families"][fam]["summary"]
        p = sm.get("acc", 0.0)
        mde_obs[fam] = {"p0_acc": p, "n": sm["n"], "mde_pp": sc.mde_pp(p, sm["n"])}
    res["mde_observed_p0"] = mde_obs

    # ---- plug-in controls
    plugs_out = {}
    for (arm, plug), pev in plug_evs.items():
        key = f"{arm}@{plug}"
        rec = {"summaries": {fam: pev["families"][fam]["summary"] for fam in FAMILIES}}
        for fam in ("recall_far", "cloze_open", "cloze_mc", "recall_near"):
            pt = sc.paired_primary_test(_fams_rows(evs[arm], fam), _fams_rows(pev, fam),
                                        field="correct", cluster_key="book", n_boot=4000, seed=1234)
            ct = cont_pair_test(_fams_rows(evs[arm], fam), _fams_rows(pev, fam), field="nll_per_token")
            rec[f"{fam}_learned_vs_plug"] = {"top1": pt, "nll": ct}
        ct = cont_pair_test(_fams_rows(evs[arm], "lm_block"), _fams_rows(pev, "lm_block"), field="bpb")
        rec["lm_block_learned_vs_plug"] = ct
        plugs_out[key] = rec
    res["plugs"] = plugs_out

    # ---- bars / verdict
    p1_p0 = res["primary_recall_far"]["comparisons"]["p1_vs_p0"]
    p1_p2 = res["primary_recall_far"]["comparisons"]["p1_vs_p2"]
    p2_p0 = res["primary_recall_far"]["comparisons"]["p2_vs_p0"]
    p0b_p0 = res["primary_recall_far"]["comparisons"]["p0b_vs_p0"]
    harm_p1 = [fam for fam in HARM_FAMILIES if others[fam]["p1"]["vs_p0"].get("harm", False)]
    lm = others["lm_block"]["p1"]["vs_p0"]
    harm_p1_lm = bool(lm["harm"]) or (lm["ci_block_bootstrap"][0] > 0.0)
    harm_p2 = [fam for fam in HARM_FAMILIES if others[fam]["p2"]["vs_p0"].get("harm", False)]
    lm2 = others["lm_block"]["p2"]["vs_p0"]
    harm_p2_lm = bool(lm2["harm"]) or (lm2["ci_block_bootstrap"][0] > 0.0)
    nll_p1p0 = p1_p0["nll"]["mean_diff"] < 0 and p1_p0["nll"]["cluster_bootstrap_ci"][1] < 0
    nll_p1p2 = p1_p2["nll"]["mean_diff"] < 0 and p1_p2["nll"]["cluster_bootstrap_ci"][1] < 0
    bars = {
        "primary_family": PRIMARY_FAMILY,
        "p1_vs_p0_top1_cleared": bool(p1_p0["cleared_gain"]),
        "p1_vs_p2_top1_cleared": bool(p1_p2["cleared_gain"]),
        "p2_vs_p0_top1_cleared": bool(p2_p0["cleared_gain"]),
        "p0b_vs_p0_top1_cleared": bool(p0b_p0["cleared_gain"]),
        "p1_vs_p0_nll_gain_ci": bool(nll_p1p0),
        "p1_vs_p2_nll_gain_ci": bool(nll_p1p2),
        "p1_bar_beats_p0_and_p2_top1": bool(p1_p0["cleared_gain"] and p1_p2["cleared_gain"]),
        "p1_no_harm": bool(not harm_p1 and not harm_p1_lm),
        "p2_no_harm": bool(not harm_p2 and not harm_p2_lm),
        "p1_harm_families": harm_p1 + (["lm_block"] if harm_p1_lm else []),
        "p2_harm_families": harm_p2 + (["lm_block"] if harm_p2_lm else []),
    }
    if bars["p1_bar_beats_p0_and_p2_top1"] and bars["p1_no_harm"]:
        verdict = "PILOT_POSITIVE_PENDING_REPLICATION"
    elif bars["p1_harm_families"]:
        verdict = "HARM"
    else:
        verdict = "NULL"
    bars["verdict"] = verdict
    bars["verdict_note"] = ("single-seed pilot (seed 20261224): a positive must replicate at seed 20261225 "
                            "before any claim; honest negative is accepted")
    res["bars"] = bars

    OUT_JSON.write_text(json.dumps(res, indent=1), encoding="utf-8")
    OUT_MD.write_text(render_results_md(res, evs, meta), encoding="utf-8")
    print(f"[p8-sum] verdict={verdict} p1_vs_p0={p1_p0['top1']['diff_pp']}pp "
          f"p1_vs_p2={p1_p2['top1']['diff_pp']}pp wrote {OUT_JSON.name}", flush=True)
    return res


def render_results_md(res, evs, meta):
    L = []
    L.append("# Plastic 8k pilot results (card t_b68d52d0)\n")
    L.append(f"_created {res['created_utc']} · single seed {res['seed']} · 8k development ruler "
             f"({meta['n_tasks']} tasks, sha `{meta['tasks_sha256'][:16]}`) — NOT the frozen 16k suite_\n")
    L.append("## Verdict\n")
    b = res["bars"]
    L.append(f"- verdict: **{b['verdict']}** — {b['verdict_note']}")
    L.append(f"- P1 vs P0 on `{PRIMARY_FAMILY}` top-1: {b['p1_vs_p0_top1_cleared']} "
             f"(P1 vs P2: {b['p1_vs_p2_top1_cleared']}; P2 vs P0: {b['p2_vs_p0_top1_cleared']}; "
             f"P0b vs P0: {b['p0b_vs_p0_top1_cleared']})")
    L.append(f"- P1 no-harm: {b['p1_no_harm']} (harm families: {b['p1_harm_families']}); "
             f"P2 no-harm: {b['p2_no_harm']} (harm families: {b['p2_harm_families']})\n")
    L.append("## Arm summaries\n")
    L.append("| arm | params | cloze_open | cloze_mc | recall_far | recall_near | lm_block BPB | val NLL |")
    L.append("|---|---|---|---|---|---|---|---|")
    for arm in ARMS:
        s = res["arms"][arm]["summaries"]
        v = res["arms"][arm]["val"]
        L.append(f"| {arm} | {res['arms'][arm]['params']:,} | {s['cloze_open']['correct']}/{s['cloze_open']['n']} "
                 f"(nll {s['cloze_open']['mean_nll_per_token']}) | {s['cloze_mc']['correct']}/{s['cloze_mc']['n']} | "
                 f"{s['recall_far']['correct']}/{s['recall_far']['n']} (nll {s['recall_far']['mean_nll_per_token']}) | "
                 f"{s['recall_near']['correct']}/{s['recall_near']['n']} | {s['lm_block']['bpb']:.4f} | "
                 f"{('%.4f' % v['val_nll']) if v else 'n/a'} |")
    L.append("\n## Primary endpoint comparison on `recall_far` (top-1, Holm m=4)\n")
    L.append("| comparison | a | b | diff pp | cluster CI pp | task CI pp | McNemar p | Holm p | cleared gain | NLL diff | NLL cluster CI |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for a, bb in PRIMARY_COMPARISONS:
        r = res["primary_recall_far"]["comparisons"][f"{a}_vs_{bb}"]
        pt, nt = r["top1"], r["nll"]
        L.append(f"| {a} vs {bb} | {pt['a_acc']*100:.1f}% | {pt['b_acc']*100:.1f}% | {pt['diff_pp']:+.2f} | "
                 f"{pt['cluster_bootstrap_pooled_ci_pp']} | {pt['task_bootstrap_ci_pp']} | "
                 f"{pt['mcnemar_exact_p']:.4g} | {r['holm_adjusted_p']:.4g} | {r['cleared_gain']} | "
                 f"{nt['mean_diff']:+.4f} | {nt['cluster_bootstrap_ci']} |")
    L.append("\n## Other families vs P0\n")
    L.append("| family | arm | a | b | diff pp | cluster CI pp | Holm p | harm |")
    L.append("|---|---|---|---|---|---|---|---|")
    for fam in ("cloze_open", "cloze_mc", "recall_near"):
        for a in ("p0b", "p1", "p2"):
            r = res["other_families_vs_p0"][fam][a]["vs_p0"]
            pt = r["top1"]
            L.append(f"| {fam} | {a} | {pt['a_acc']*100:.1f}% | {pt['b_acc']*100:.1f}% | {pt['diff_pp']:+.2f} | "
                     f"{pt['cluster_bootstrap_pooled_ci_pp']} | {r.get('holm_mcnemar_p')} | {r['harm']} |")
    for a in ("p0b", "p1", "p2"):
        r = res["other_families_vs_p0"]["lm_block"][a]["vs_p0"]
        L.append(f"| lm_block BPB | {a} | — | — | {r['bpb_diff_mean_block']:+.4f} | {r['ci_block_bootstrap']} | — | {r['harm']} |")
    if res.get("plugs"):
        L.append("\n## Plug-in controls (learned minus plug; positive diff pp = learned better)\n")
        L.append("| arm@plug | recall_far diff pp | cluster CI | lm_block BPB diff (learned-plug) | CI |")
        L.append("|---|---|---|---|---|")
        for key, pr in res["plugs"].items():
            pt = pr[f"{PRIMARY_FAMILY}_learned_vs_plug"]["top1"]
            lb = pr["lm_block_learned_vs_plug"]
            L.append(f"| {key} | {pt['diff_pp']:+.2f} | {pt['cluster_bootstrap_pooled_ci_pp']} | "
                     f"{lb['mean_diff']:+.4f} | {lb['cluster_bootstrap_ci']} |")
    L.append("\n## MDE at observed P0 rates\n")
    for fam, r in res["mde_observed_p0"].items():
        L.append(f"- {fam}: P0 {r['p0_acc']:.3f} (n={r['n']}), MDE ~{r['mde_pp']} pp")
    L.append("\nHonest negative accepted; see `plastic_8k_protocol.md` for pre-registered bars and caveats.")
    return "\n".join(L) + "\n"


# ================================================================= smoke / sanity
def smoke_cmd(args):
    SMOKE_DIR.mkdir(parents=True, exist_ok=True)
    win = load_windows()
    eps = load_episodes()
    mm = np.memmap(TRAIN_BIN, dtype=np.uint16, mode="r")
    device = device_of(args.device)
    out = {}
    for arm in ARMS:
        torch.cuda.empty_cache() if device.type == "cuda" else None
        t0 = time.time()
        seed_all(SEED)
        model, cfg = build_model(arm, tiny=False, seed=SEED, device=device)
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(BETA1, BETA2), weight_decay=WD)
        peak_mb = 0.0
        step_times = []
        losses = []
        grad_stat = {}
        for s in range(int(args.steps)):
            ts = time.time()
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss, info = train_step_loss(model, mm, win["steps_data"][s], eps, s, device)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()
            if device.type == "cuda":
                peak_mb = max(peak_mb, torch.cuda.max_memory_allocated() / 1e6)
            step_times.append(time.time() - ts)
            losses.append(info["loss"])
            if s == 0:
                grad_stat = {"grad_norm_total": float(gn)}
                for name, p in model.named_parameters():
                    if p.grad is not None and any(key in name for key in
                                                  ("gate_a", "gate_b", "lam_logit", "step_logit", "w_q", "w_k", "w_v", "w_o")):
                        grad_stat[name] = float(p.grad.abs().max()) if p.grad.abs().max() > 0 else 0.0
            if float(info["loss"]) > 1e6 or not math.isfinite(float(info["loss"])):
                raise RuntimeError(f"non-finite loss in smoke {arm}")
        rec = {"schema": "plastic_8k_smoke_v1", "created_utc": now_utc(), "arm": arm, "config": cfg,
               "params": model.num_params(), "added_params": model.n_added_params(),
               "device": str(device), "cuda_device": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
               "steps": int(args.steps), "losses": [round(x, 5) for x in losses],
               "step_seconds": [round(x, 3) for x in step_times],
               "peak_vram_mb": round(peak_mb, 1), "elapsed_s": round(time.time() - t0, 2),
               "first_step_stats": info["stats"], "grad_stats_step0": grad_stat,
               "from_scratch": True, "loaded_existing_checkpoint": False,
               "tokens_per_step": TOKENS_PER_STEP}
        (SMOKE_DIR / f"smoke_{arm}.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
        out[arm] = rec
        print(f"[p8-smoke] {arm} params={rec['params']} losses={rec['losses']} "
              f"step_s={rec['step_seconds']} peak_vram={rec['peak_vram_mb']}MB ({rec['elapsed_s']}s)", flush=True)
        del model, opt
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return out


def sanity_cmd(args):
    """Tiny-model sanity: loss decreases for p0/p1/p2 + gradient flow through gates/scales."""
    ART.mkdir(parents=True, exist_ok=True)
    device = device_of(args.device)
    rng = np.random.default_rng(1234)
    # synthetic structured data: repeating pattern so tiny models can learn
    base = rng.integers(0, VOCAB, size=1024, dtype=np.int64)
    seq = np.concatenate([base, base]).astype(np.int64)
    out = {}
    for arm in ("p0", "p1", "p2"):
        seed_all(SEED)
        model, cfg = build_model(arm, tiny=True, seed=SEED, device=device)
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.95), weight_decay=0.0)
        losses = []
        gate_grads = {}
        for step in range(int(args.steps)):
            a = (step * 37) % (len(seq) - cfg["ctx"] - 1)
            x = torch.from_numpy(seq[a:a + cfg["ctx"]]).unsqueeze(0).to(device)
            y = torch.from_numpy(seq[a + 1:a + cfg["ctx"] + 1]).unsqueeze(0).to(device)
            opt.zero_grad(set_to_none=True)
            logits, _h, st, lstats = model.forward_chunk(x)
            loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1))
            loss.backward()
            if step == 0:
                for name, p in model.named_parameters():
                    if p.grad is not None and any(k in name for k in ("gate_a", "gate_b", "lam_logit", "step_logit")):
                        gate_grads[name] = float(p.grad.abs().max())
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.detach()))
        rec = {"schema": "plastic_8k_sanity_v1", "created_utc": now_utc(), "arm": arm, "tiny_cfg": cfg,
               "params": model.num_params(), "added_params": model.n_added_params(),
               "steps": int(args.steps), "loss_start": round(losses[0], 5), "loss_end": round(losses[-1], 5),
               "loss_min": round(min(losses), 5), "losses": [round(x, 5) for x in losses[:5]] + ["..."] + [round(x, 5) for x in losses[-3:]],
               "decreased": bool(losses[-1] < losses[0]), "gate_grads_step0": gate_grads,
               "final_stats": lstats, "device": str(device)}
        if model.kind != "none":
            for name, g in gate_grads.items():
                if g <= 0:
                    raise RuntimeError(f"zero gate gradient for {arm} {name}")
        if not rec["decreased"]:
            raise RuntimeError(f"tiny sanity loss did not decrease for {arm}: {losses[0]} -> {losses[-1]}")
        out[arm] = rec
        print(f"[p8-sanity] {arm} loss {rec['loss_start']} -> {rec['loss_end']} "
              f"gate_grads={ {k: round(v, 6) for k, v in gate_grads.items()} }", flush=True)
        del model, opt
    (ART / "sanity.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


# ==================================================================== CLI
def main():
    ap = argparse.ArgumentParser(description="8k from-scratch plastic-pathway pilot")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("boundaries")
    sub.add_parser("windows")
    sub.add_parser("episodes")
    sub.add_parser("leakage")
    p = sub.add_parser("train")
    p.add_argument("--arm", required=True, choices=ARMS)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--max-seconds", type=float, default=None)
    p.add_argument("--log-every", type=int, default=LOG_EVERY_DEFAULT)
    p.add_argument("--val-every", type=int, default=VAL_EVERY_DEFAULT)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--tiny", action="store_true")
    p = sub.add_parser("val")
    p.add_argument("--arm", required=True, choices=ARMS)
    p.add_argument("--force", action="store_true")
    p.add_argument("--device", default=None)
    p = sub.add_parser("eval")
    p.add_argument("--arm", required=True, choices=ARMS)
    p.add_argument("--plug", default=None)
    p.add_argument("--ckpt", default=None)
    p.add_argument("--force", action="store_true")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--device", default=None)
    sub.add_parser("summarize")
    p = sub.add_parser("smoke")
    p.add_argument("--steps", type=int, default=2)
    p.add_argument("--device", default=None)
    p = sub.add_parser("sanity")
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--device", default=None)
    args = ap.parse_args()
    if args.cmd == "boundaries":
        boundaries_cmd(args)
    elif args.cmd == "windows":
        windows_cmd(args)
    elif args.cmd == "episodes":
        episodes_cmd(args)
    elif args.cmd == "leakage":
        leakage_cmd(args)
    elif args.cmd == "train":
        train_cmd(args)
    elif args.cmd == "val":
        val_cmd(args)
    elif args.cmd == "eval":
        eval_cmd(args)
    elif args.cmd == "summarize":
        summarize_cmd(args)
    elif args.cmd == "smoke":
        smoke_cmd(args)
    elif args.cmd == "sanity":
        sanity_cmd(args)


if __name__ == "__main__":
    main()
