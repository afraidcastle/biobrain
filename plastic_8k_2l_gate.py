"""plastic_8k_2l_gate.py — 2L p1 fast rerun: boosted-LR gate group, query-memory gate
features and in-batch wrong-book/shuffled negatives (card t_a1582744).

Extends the frozen 2-layer minimal-cortex pilot (`plastic_8k_2l.py`, card t_247094ac) WITHOUT
changing any old arm. Three changes are combined on the `2l-p1` fill/bio arm at the same fast
budget (300 x 4,096 = 1,228,800 tokens, seed 20261224, same data / literal-only episode plan):

  1. gate parameter group: ONLY the gate parameters (`gate_w`, `gate_b` of the new gate layer)
     live in a separate AdamW group with lr = mult x base (5x / 10x), warmup 0, weight decay
     0.0; the rest of the model keeps base lr 5e-4, wd 0.1, warmup 30; global grad clip 1.0.
  2. explicit query-memory coincidence features: a key-side outer-product memory per head
       Kmem_t = lam_K Kmem_{t-1} + eta0_t k_t k_t^T     (lam_K = 0.99, fixed; eta0 fixed)
     retrieved causally (strictly previous tokens) as r_t = Kmem_{t-1} q_t,
     k_mem_t = normalize(r_t), then the tiny per-head gate layer consumes
       [cos(q_t, k_mem_t), L2(q_t, k_mem_t), cos(q_t, k_t)]
     and replaces the scalar gate a*(q.k)+b.  Initialised (w = [0, 0, 1], b = -1) to
     reproduce the old gate exactly at init (eta ~ 0.29).  Chunkwise-parallel exact on GPU.
  3. in-batch negatives + auxiliary supervision: for each recall episode a train-only
     `wrong_book` negative (raw stream of a different-book episode of the frozen train episode
     plan) and a `shuffled` negative (permuted token multiset of the same episode). Auxiliary
     gate BCE at the recall query positions (positive target 1, both negatives target 0) and an
     InfoNCE term on the memory readout (gold-token logit under true context vs the two
     negative contexts, tau = 1.0). NTP + episode CE unchanged; no answer CE on negatives.

Arms (all same fast budget / seed / data order):
  p1_gate5x        features + negatives + gate group lr 5x
  p1_gate10x       features + negatives + gate group lr 10x
  p1_gate5x_noneg  features + gate group lr 5x, NO auxiliary negative/contrastive loss
Baseline: parent `2l-p1` fast (plastic_8k_2l.py, unchanged).

Evidence label: FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE (accuracy is expected at floor at 300
steps). Success is **mechanism-only**: post-hoc gate selectivity on recall_far (true vs
wrong-book / shuffled / random_ids), eta(true) > eta(controls) with 29-book cluster bootstrap
CIs excluding 0 and non-saturated gates.

Subcommands
  leakage    16-token shingle audit of the train-only negative streams (fast/full prefixes)
  train      --arm <new arm> [--budget fast] [--resume] [--max-seconds S] [--log-every N]
  val        --arm <new arm> [--budget fast]
  eval       --arm <new arm> [--budget fast] [--plug gateoff|gate1|stateoff|randomwrite]
  summarize  --budget fast -> plastic_8k_2l_gate_results_fast.{json,md}
  smoke      --steps 2 GPU smoke (params / peak VRAM / steady step s)
  layout     analytic param / FLOPs table for the new arms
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
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import plastic_8k as p8  # noqa: E402  frozen parent pilot module (not modified)
import plastic_8k_2l as m2  # noqa: E402  frozen 2L pilot module (not modified)
import stats_conventions as sc  # noqa: E402

# --------------------------------------------------------------------- constants
CARD = "t_a1582744"
PARENT_CARD = "t_247094ac"
PROTOCOL = "plastic_8k_2l_gate_protocol.md"
BASE_ARM = "2l-p1"

ART = ROOT / "runs" / "plastic_8k_2l_gate"
CONFIG_MIRROR = ROOT / "configs" / "plastic_8k_2l_gate.json"
LEAKAGE_PATH = ART / "leakage_gate_negatives.json"

FAST = m2.FAST
FULL = m2.FULL
DEFAULT_BUDGET = FAST
BUDGETS = m2.BUDGETS
EVIDENCE_LABEL = m2.EVIDENCE_LABEL
TOKENS_PER_STEP = m2.TOKENS_PER_STEP
CTX = m2.CTX
N_LAYERS = m2.N_LAYERS
VOCAB = m2.VOCAB
SEED = m2.SEED

# --- gate feature / key-memory constants (pre-registered before any training) ---------
GATE_FEATURES = ("cos_qm", "l2_qm", "cos_qk")
GATE_LAM_K = 0.99                      # fixed key-memory decay (pre-registered)
GATE_INIT_W = (0.0, 0.0, 1.0)          # gate_w init columns: cos_qm 0, l2_qm 0, cos_qk 1
GATE_INIT_B = -1.0                     # == old gate_a 1, gate_b -1 at init (eta ~ 0.29)
ETA0_A = 1.0                           # fixed key-memory write weight eta0 = sigmoid(cos-1)
ETA0_B = -1.0
SAT_LO = 0.02                          # gate saturation thresholds on mean eta per head
SAT_HI = 0.98

# --- optimisation constants (pre-registered) ------------------------------------------
GATE_LR_MULT = {"p1_gate5x": 5.0, "p1_gate10x": 10.0, "p1_gate5x_noneg": 5.0}
GATE_WARMUP = 0
GATE_WD = 0.0
GATE_ARMS = ("p1_gate5x", "p1_gate10x", "p1_gate5x_noneg")
AUX_ARMS = ("p1_gate5x", "p1_gate10x")          # negatives + auxiliary losses
LAM_BCE = 1.0                                   # fixed weight of gate BCE
LAM_NCE = 0.5                                   # fixed weight of InfoNCE
TAU_NCE = 1.0                                   # fixed temperature
GATE_LOG_EVERY_DEFAULT = 50
SHUFFLE_SEED = 20261224
WB_FALLBACK_LOOKAHEAD = 64
PLUGS = ("gateoff", "gate1", "stateoff", "randomwrite")
PRIMARY_FAMILY = p8.PRIMARY_FAMILY

GATE_ARM_SPECS = {
    "p1_gate5x": {"base": BASE_ARM, "gate_lr_mult": 5.0, "aux": True,
                  "desc": "2l-p1 + query-memory cos/L2 gate features + gate group 5x (wd 0, no "
                          "warmup) + wrong-book/shuffled negatives (gate BCE + InfoNCE)"},
    "p1_gate10x": {"base": BASE_ARM, "gate_lr_mult": 10.0, "aux": True,
                   "desc": "same as p1_gate5x with gate group 10x"},
    "p1_gate5x_noneg": {"base": BASE_ARM, "gate_lr_mult": 5.0, "aux": False,
                        "desc": "p1_gate5x WITHOUT auxiliary negative/contrastive loss "
                                "(attribution arm)"},
}


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha_or_none(path):
    p = Path(path)
    return p8.gs.sha256_file(p) if p.exists() else None


def gate_dir(budget: str, arm: str) -> Path:
    return ART / budget / arm


def gate_val_dir(budget: str) -> Path:
    return ART / budget / "val"


def gate_evals_dir(budget: str) -> Path:
    return ART / budget / "evals"


def gate_sel_dir() -> Path:
    return ART / "gate_selectivity"


def results_paths(budget: str):
    return (ROOT / f"plastic_8k_2l_gate_results_{budget}.json",
            ROOT / f"plastic_8k_2l_gate_results_{budget}.md")


# ====================================================== analytic params / FLOPs
def analytic_gate_params(arm: str) -> dict:
    """Closed-form parameter breakdown; asserted against built models in tests."""
    if arm not in GATE_ARM_SPECS:
        raise ValueError(arm)
    base = m2.analytic_param_breakdown(BASE_ARM)
    L = m2.arm_layout(BASE_ARM)
    d, H = L["d_model"], L["plastic_heads"]
    n_pl = L["n_plastic"]
    # per plastic layer: ln 2d, w_q/w_k/w_v/w_o 4*d*H*dk, gate_w H*3, gate_b H
    per_layer = 2 * d + 4 * d * H * L["dk"] + H * 3 + H
    plastic = n_pl * per_layer
    return {"total": base["total"] - base["plastic"] + plastic,
            "embedding": base["embedding"], "attention": base["attention"],
            "mlp": base["mlp"], "plastic": plastic, "n_attn_layers": L["n_attn"],
            "n_plastic_layers": n_pl, "d_ff": L["d_ff"], "layout": L["layout"],
            "gate_params_per_layer": H * 4, "gate_params_total": n_pl * H * 4}


def analytic_gate_added(arm: str) -> int:
    return int(analytic_gate_params(arm)["plastic"])


def gate_flops_per_token(arm: str, T: int | None = None) -> dict:
    """Parent 2l-p1 FLOPs/token + analytic dense key-memory read / gate-layer FLOPs."""
    if arm not in GATE_ARM_SPECS:
        raise ValueError(arm)
    T = int(T or CTX)
    base = m2.flops_per_token(BASE_ARM, T=T)
    L = m2.arm_layout(BASE_ARM)
    H, dk, n_pl = L["plastic_heads"], L["dk"], L["n_plastic"]
    # per plastic layer per head PER TOKEN: r = sc @ k is (T,T)@(T,dk) over a T-token chunk
    # -> 2*T*dk FLOPs/token ; end-state outer product 2*dk*dk FLOPs/token ; gate layer 2*3
    mem_read = n_pl * H * 2 * T * dk
    mem_state = n_pl * H * 2 * dk * dk
    gate_layer = n_pl * H * 2 * 3
    extra = mem_read + mem_state + gate_layer
    out = dict(base)
    out.update({"gate_mem_read": int(round(mem_read)), "gate_mem_state": int(round(mem_state)),
                "gate_layer": int(round(gate_layer)), "gate_extra": int(round(extra)),
                "total": int(round(base["total"] + extra)), "T": T,
                "note": "key-memory read is a dense (T,T)@(T,dk) matmul (strict lower decay "
                        "masked, ~half the entries zero)"})
    return out


# ============================================================ key-memory decay
_KMDECAY_CACHE = {}


def _cached_keymem_decay(lam: float, T: int, device):
    """Cached (D_strict (T,T), pw_prev (T), pwe scalar) for the causal key memory.

    D_strict[t,s] = lam^(t-1-s) if s < t else 0 ; pw_prev[t] = lam^t for t = 0..T-1 ;
    pwe = lam^T.  Used for Kmem_t = lam Kmem_{t-1} + eta0_t k_t k_t^T with retrieval
    r_t = Kmem_{t-1} q_t (strictly earlier tokens only, causal and chunk-parallel exact).
    """
    key = (round(float(lam), 10), int(T), str(device))
    v = _KMDECAY_CACHE.get(key)
    if v is None or v[0].device != device:
        with torch.inference_mode(False), torch.no_grad():
            t = torch.arange(T, device=device, dtype=torch.float64)
            E = (t[:, None] - 1.0 - t[None, :]).clamp(min=0.0)
            mask = (t[:, None] > t[None, :]).to(torch.float64)
            D = ((float(lam) ** E) * mask).to(torch.float32)
            pw_prev = (float(lam) ** t).to(torch.float32)
            pwe = torch.tensor(float(lam) ** T, device=device, dtype=torch.float32)
            v = (D.clone(), pw_prev.clone(), pwe.clone())
        _KMDECAY_CACHE[key] = v
    return v


# ============================================================ gate feature layer
class GateFeatureLayer(p8.FastWeightLayer):
    """Bio FastWeightLayer with explicit query-memory coincidence gate features.

    Identical bio math / init stream as `p8.FastWeightLayer` (same parameter construction
    order and RNG draws for ln/w_q/w_k/w_v/w_o), except the scalar gate `a*(q.k)+b` is replaced
    by a per-head linear gate layer over [cos(q_t,k_mem_t), L2(q_t,k_mem_t), cos(q_t,k_t)]
    where k_mem_t is retrieved from a decayed outer-product key memory of strictly earlier
    tokens.  Initialised to reproduce the old gate exactly at init (w=[0,0,1], b=-1).
    """

    def __init__(self, d, n_heads=p8.PLASTIC_H, dk=p8.DK, dv=p8.DV, mode="bio",
                 kwta=p8.KWTA, o_init_std=0.02, lam_k=GATE_LAM_K):
        nn.Module.__init__(self)
        if str(mode) != "bio":
            raise ValueError("GateFeatureLayer supports mode='bio' only")
        self.mode = "bio"
        self.H, self.dk, self.dv, self.kwta = int(n_heads), int(dk), int(dv), int(kwta)
        self.lam_k = float(lam_k)
        self.ln = nn.LayerNorm(d)
        self.w_q = nn.Linear(d, self.H * self.dk, bias=False)
        self.w_k = nn.Linear(d, self.H * self.dk, bias=False)
        self.w_v = nn.Linear(d, self.H * self.dv, bias=False)
        self.w_o = nn.Linear(self.H * self.dv, d, bias=False)
        # --- exact same init stream as p8.FastWeightLayer.__init__ (keeps init identity)
        for lin in (self.w_q, self.w_k, self.w_v):
            nn.init.normal_(lin.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.w_o.weight, mean=0.0, std=float(o_init_std))
        # --- new gate layer weights (full() init -> no RNG draws, stream unchanged)
        w0 = torch.tensor(GATE_INIT_W, dtype=torch.float32).view(1, 3).repeat(self.H, 1)
        self.gate_w = nn.Parameter(w0)
        self.gate_b = nn.Parameter(torch.full((self.H,), float(GATE_INIT_B)))
        self._last = None

    # ---- causal key-memory read (chunk-parallel exact) ----
    def _key_memory(self, q, k, K0):
        """r_t = Kmem_{t-1} q_t with Kmem_t = lam Kmem_{t-1} + eta0_t k_t k_t^T (strict prev).

        eta0_t = sigmoid(ETA0_A*(q_t.k_t) + ETA0_B) is the fixed pre-registered coincidence
        weight (old gate formula at its init constants, NOT learned). Returns r (B,H,T,dk)
        and Kmem_end (B,H,dk,dk).
        """
        B, H, T, dk = q.shape
        dev = q.device
        D, pw_prev, pwe = _cached_keymem_decay(self.lam_k, T, dev)
        scores = torch.matmul(q, k.transpose(-1, -2))                 # (B,H,T,T)
        eta0 = torch.sigmoid(ETA0_A * (q * k).sum(-1) + ETA0_B)       # (B,H,T)
        sc = scores * D.view(1, 1, T, T) * eta0[:, :, None, :]        # weight by eta0_s
        r = torch.matmul(sc, k)                                       # (B,H,T,dk)
        if K0 is not None:
            r = r + pw_prev.view(1, 1, T, 1) * torch.matmul(K0, q.transpose(-1, -2)).transpose(-1, -2)
        t = torch.arange(T, device=dev)
        dec_end = (self.lam_k ** (T - 1 - t)).to(q.dtype)             # (T,)
        wgt = eta0 * dec_end.view(1, 1, T)                            # (B,H,T)
        K_end = torch.matmul((wgt[:, :, :, None] * k).transpose(-1, -2), k)  # (B,H,dk,dk)
        if K0 is not None:
            K_end = K_end + pwe * K0
        return r, K_end

    def forward(self, x, state=None, flags=None):
        B, T, _ = x.shape
        H, dk, dv = self.H, self.dk, self.dv
        h = self.ln(x.float())
        q = self.w_q(h).view(B, T, H, dk).transpose(1, 2)
        kp = self.w_k(h).view(B, T, H, dk).transpose(1, 2)
        vp = self.w_v(h).view(B, T, H, dv).transpose(1, 2)
        q = F.normalize(q, dim=-1, eps=1e-6)
        perm = self._rw_perm(T, x.device, flags)
        kk = F.softplus(kp)
        if self.kwta < dk:
            topv, topi = kk.topk(self.kwta, dim=-1)
            kk = torch.zeros_like(kk).scatter_(-1, topi, topv)
        k = kk / (kk.norm(dim=-1, keepdim=True) + 1e-6)
        v = F.softplus(vp)
        if perm is not None:
            v = v.index_select(2, perm)
        c = (q * k).sum(-1)                                           # cos(q_t, k_t) (B,H,T)
        # ---- key-side memory retrieval from strictly earlier tokens
        K0 = state.get("kmem") if state is not None else None
        r, K_end = self._key_memory(q, k, K0)
        k_mem = F.normalize(r, dim=-1, eps=1e-6)
        cos_qm = (q * k_mem).sum(-1)                                  # (B,H,T)
        l2_qm = torch.sqrt(((q - k_mem) ** 2).sum(-1).clamp_min(1e-8))
        feats = torch.stack([cos_qm, l2_qm, c], dim=-1)               # (B,H,T,3)
        logit = (feats * self.gate_w.view(1, H, 1, 3)).sum(-1) + self.gate_b.view(1, H, 1)
        eta = torch.sigmoid(logit)
        if flags:
            if flags.get("gate") == "off":
                eta = torch.zeros_like(eta)
            elif flags.get("gate") == "one":
                eta = torch.ones_like(eta)
        Dtag, pwtag, _ = p8._cached_decay_scalar(p8.LAM_TAG, T, x.device)
        tag = torch.matmul(eta.unsqueeze(-2), Dtag.transpose(-1, -2)).squeeze(-2)
        if state is not None and state.get("tag") is not None:
            tag = tag + pwtag.view(1, 1, T) * state["tag"][:, :, None]
        etas = eta * (tag / (tag + 1.0))
        s_k = k.sum(-1)
        st_f = (state["sf"], state["nf"]) if state is not None and state.get("sf") is not None else None
        st_s = (state["ss"], state["ns"]) if state is not None and state.get("ss") is not None else None
        y_f, y_s, Sf, nf, Ss, ns = p8.dual_trace_read(
            q, k, v, eta, etas, p8.LAM_F, p8.LAM_S, s_k, state_f=st_f, state_s=st_s)
        y = y_f + y_s
        out = self.w_o(y.transpose(1, 2).reshape(B, T, H * dv))
        new_state = {"sf": Sf, "nf": nf, "ss": Ss, "ns": ns, "tag": tag[:, :, -1], "kmem": K_end}
        # stats are detached GPU tensors (no host sync in the inner loop; floats made at log time)
        fmean = feats.mean(dim=(0, 1, 2))
        stats = {
            "gate_mean": eta.mean().detach(), "gate_std": eta.std().detach(),
            "gate_slow_mean": etas.mean().detach(),
            "tag_mean": tag.mean().detach(),
            "sf_norm": Sf.norm(dim=(-1, -2)).mean().detach(),
            "ss_norm": Ss.norm(dim=(-1, -2)).mean().detach(),
            "nf_mean": nf.detach().mean(), "ns_mean": ns.detach().mean(),
            "snorm": s_k.detach().mean(), "v_mean": v.detach().mean(),
            "out_rms": out.pow(2).mean().sqrt().detach(),
            "gate_logit_mean": logit.detach().mean(), "gate_logit_std": logit.detach().std(),
            "feat_cos_qm": fmean[0].detach(), "feat_l2_qm": fmean[1].detach(),
            "feat_cos_qk": fmean[2].detach(),
            "kmem_norm": K_end.norm(dim=(-1, -2)).mean().detach(),
        }
        for hh in range(H):
            stats[f"gate_mean_h{hh}"] = eta[:, hh].mean().detach()
            stats[f"gate_std_h{hh}"] = eta[:, hh].std().detach()
            stats[f"gate_logit_mean_h{hh}"] = logit[:, hh].mean().detach()
        self._last = {"eta": eta, "logit": logit, "feats": feats}
        return x + out.to(x.dtype), new_state, stats


# ============================================================ model
class TwoLLMGate(m2.TwoLLM):
    """2L fill/bio skeleton (exact old init stream) with GateFeatureLayer plastic layers."""

    def __init__(self, cfg):
        full_cfg = dict(cfg)
        kind = str(full_cfg.get("plastic_kind", "bio")).lower()
        if kind != "bio" or str(full_cfg.get("layout_2l", m2.LAYOUT_FILL)).lower() != m2.LAYOUT_FILL:
            raise ValueError("TwoLLMGate supports the fill/bio layout only")
        sk = dict(full_cfg)
        sk["plastic_kind"] = "none"
        sk["plastic_layers"] = []
        sk["layout_2l"] = m2.LAYOUT_PLAIN
        super().__init__(sk)
        self.cfg = full_cfg
        self.kind = "bio"
        n = int(full_cfg["n_layers"])
        d = int(full_cfg["d_model"])
        H = int(full_cfg.get("plastic_heads", p8.PLASTIC_H))
        dk = int(full_cfg.get("plastic_dk", p8.DK))
        dv = int(full_cfg.get("plastic_dv", p8.DV))
        kw = int(full_cfg.get("plastic_kwta", p8.KWTA))
        lam_k = float(full_cfg.get("gate_lam_k", GATE_LAM_K))
        self.plastic_layers = tuple(int(i) for i in full_cfg.get("plastic_layers", m2.PLASTIC_LAYERS_FILL))
        self.replace_blocks = ()
        self.plastic = nn.ModuleDict()
        for bi in self.plastic_layers:
            if bi < 0 or bi >= n:
                raise ValueError(f"plastic layer {bi} outside n_layers {n}")
            self.plastic[str(bi)] = GateFeatureLayer(
                d, n_heads=H, dk=dk, dv=dv, mode="bio", kwta=kw,
                o_init_std=0.02 / math.sqrt(2 * n), lam_k=lam_k)

    def gate_layers(self):
        return [(str(k), self.plastic[str(k)]) for k in self.plastic_layers]


def gate_cfg_for_arm(arm: str, tiny: bool = False, seed: int = SEED) -> dict:
    if arm not in GATE_ARM_SPECS:
        raise ValueError(f"unknown gate arm {arm}")
    base_cfg = m2.cfg_for_arm(BASE_ARM, tiny=tiny, seed=seed)
    cfg = dict(base_cfg)
    cfg["arm"] = arm
    cfg["base_arm"] = BASE_ARM
    cfg["gate_feature"] = True
    cfg["gate_features"] = list(GATE_FEATURES)
    cfg["gate_lam_k"] = GATE_LAM_K
    cfg["gate_init_w"] = list(GATE_INIT_W)
    cfg["gate_init_b"] = GATE_INIT_B
    cfg["gate_lr_mult"] = float(GATE_LR_MULT[arm])
    cfg["aux_negatives"] = bool(GATE_ARM_SPECS[arm]["aux"])
    cfg["card"] = CARD
    return cfg


def build_gate_model(arm: str, tiny: bool = False, seed: int = SEED, device=None):
    cfg = gate_cfg_for_arm(arm, tiny=tiny, seed=seed)
    p8.seed_all(seed)
    model = TwoLLMGate(cfg)
    if device is not None:
        model = model.to(device)
    return model, cfg


def build_gate_from_cfg(cfg: dict, device=None):
    model = TwoLLMGate(cfg)
    if device is not None:
        model = model.to(device)
    return model


# ============================================================ optimisation
def gate_lr_at_step(s: int, steps: int, mult: float) -> float:
    """Gate group lr: mult x base cosine schedule with ZERO warmup."""
    return float(mult) * float(m2.lr_at_step_2l(s, steps, GATE_WARMUP))


def is_gate_param(name: str) -> bool:
    return ".gate_w" in name or ".gate_b" in name or name.startswith("gate_w") or name.startswith("gate_b")


def gate_param_names(model) -> list:
    return [n for n, _ in model.named_parameters() if is_gate_param(n)]


def make_optimizer(model, gate_mult: float):
    """AdamW with 2 groups: gate params (lr mult*LR, wd 0, no warmup) + everything else."""
    gate_p, other_p = [], []
    for n, prm in model.named_parameters():
        if not prm.requires_grad:
            continue
        (gate_p if is_gate_param(n) else other_p).append(prm)
    if not gate_p:
        raise RuntimeError("no gate parameters found")
    if not other_p:
        raise RuntimeError("no non-gate parameters found")
    opt = torch.optim.AdamW(
        [{"params": other_p, "lr": p8.LR, "weight_decay": p8.WD, "name": "base"},
         {"params": gate_p, "lr": float(gate_mult) * p8.LR, "weight_decay": GATE_WD,
          "name": "gate"}],
        betas=(p8.BETA1, p8.BETA2))
    return opt, {"n_gate_params": int(sum(p.numel() for p in gate_p)),
                 "n_other_params": int(sum(p.numel() for p in other_p)),
                 "gate_params": gate_param_names(model),
                 "gate_lr_mult": float(gate_mult), "gate_wd": GATE_WD, "gate_warmup": GATE_WARMUP}


def set_lrs(opt, base_lr: float, gate_lr: float):
    if len(opt.param_groups) == 2:
        opt.param_groups[0]["lr"] = base_lr
        opt.param_groups[1]["lr"] = gate_lr
    else:
        for g in opt.param_groups:
            g["lr"] = base_lr


# ============================================================ negative streams
def plan_book(win, idx_ep: int) -> int:
    s = idx_ep // m2.EP_SLOTS
    slot = idx_ep % m2.EP_SLOTS
    return int(win["steps_data"][s][p8.NTP_SLOTS + slot][1])


def wrong_book_index(eps, win, step: int, slot: int, lookahead: int = WB_FALLBACK_LOOKAHEAD):
    """Deterministic wrong-book episode index from the frozen train episode plan only.

    In-batch first: the other episode slot of the same step if it is a different book
    (591/600 fast-prefix steps).  Otherwise scan forward in the plan (<= lookahead steps,
    both slots) for the first episode of a different book.
    """
    sd = win["steps_data"]
    own = int(sd[step][p8.NTP_SLOTS + slot][1])
    other_slot = 1 - slot
    cand = step * m2.EP_SLOTS + other_slot
    if int(sd[step][p8.NTP_SLOTS + other_slot][1]) != own:
        return int(cand), int(sd[step][p8.NTP_SLOTS + other_slot][1])
    n_steps = len(sd)
    for k in range(1, int(lookahead) + 1):
        s2 = step + k
        if s2 >= n_steps:
            break
        for sl in (slot, other_slot):
            b2 = int(sd[s2][p8.NTP_SLOTS + sl][1])
            if b2 != own:
                return int(s2 * m2.EP_SLOTS + sl), b2
    raise RuntimeError(f"no different-book episode found within {lookahead} steps of {step}")


def shuffled_stream(raw: np.ndarray, step: int, slot: int) -> np.ndarray:
    """Same token multiset permuted (deterministic per step/slot)."""
    rng = np.random.default_rng(np.random.SeedSequence([SHUFFLE_SEED, int(step), int(slot)]))
    perm = rng.permutation(len(raw))
    return np.asarray(raw, dtype=np.int64)[perm]


def raw_episode_stream(mm, eps, idx: int) -> np.ndarray:
    off = int(eps["off"][idx])
    return np.asarray(mm[off:off + p8.EP_LEN], dtype=np.int64)


def episode_inputs(mm, eps, win_row, step: int) -> list:
    """Positive episode streams (parent literal plan) + raw streams / book ids."""
    out = []
    for slot in range(m2.EP_SLOTS):
        idx = step * m2.EP_SLOTS + slot
        sx, lpos, gold = p8.make_episode_stream(mm, eps, idx)
        raw = raw_episode_stream(mm, eps, idx)
        out.append({"slot": slot, "idx": int(idx), "sx": sx, "lpos": lpos, "gold": gold,
                    "kind": int(eps["kind"][idx]), "raw": raw,
                    "book": int(win_row[p8.NTP_SLOTS + slot][1])})
    return out


def negative_inputs(mm, eps, win, step: int, streams: list) -> list:
    """Negative token streams for the batch: [wb0, wb1, sh0, sh1] (int64 (4, 1024)).

    wrong_book: raw (unmasked) 1024-token stream of a different-book train episode
    (in-batch other slot when the book differs, else forward fallback in the plan).
    shuffled: same episode's token multiset permuted.
    """
    wb_idx, wb_books, sh = [], [], []
    for st in streams:
        slot = st["slot"]
        wi, wb = wrong_book_index(eps, win, step, slot)
        if wb == st["book"]:
            raise RuntimeError("wrong-book negative has the same book id")
        wb_idx.append(int(wi)); wb_books.append(int(wb))
        sh.append(shuffled_stream(st["raw"], step, slot))
    wb_streams = [raw_episode_stream(mm, eps, wi) for wi in wb_idx]
    neg = np.stack(wb_streams + sh).astype(np.int64)
    return {"neg": neg, "wb_idx": wb_idx, "wb_books": wb_books,
            "own_books": [int(s["book"]) for s in streams]}


# ============================================================ train step
def _acc_stats(acc, st):
    """Accumulate layer stats (GPU tensors, no host sync)."""
    for k, v in st.items():
        v = v.detach() if torch.is_tensor(v) else torch.tensor(float(v))
        acc[k] = v if k not in acc else acc[k] + v
    return acc


def _stats_floats(acc, n_chunks):
    out = {}
    for k, v in acc.items():
        out[k] = round(float(v) / max(int(n_chunks), 1), 6)
    return out


def gate_train_step(model, mm, win_row, eps, step, device, flags=None, aux=True, win=None):
    """One optimisation step for the gate-feature arms -> (total_loss, info dict).

    Positive data/order/math is identical to `p8.train_step_loss` (8 NTP windows + 2 literal
    episodes x 4 chunks).  If `aux` (p1_gate5x / p1_gate10x): additionally runs a 4-stream
    negative batch [wb0, wb1, sh0, sh1] through the same streaming model and adds the gate BCE
    (query positions: positive target 1, negatives target 0) and the readout InfoNCE term.
    """
    # 1) 8 NTP windows (identical to parent)
    xs, ys = [], []
    for j in range(p8.NTP_SLOTS):
        off = int(win_row[j][0])
        xs.append(np.asarray(mm[off:off + CTX], dtype=np.int64))
        ys.append(np.asarray(mm[off + 1:off + CTX + 1], dtype=np.int64))
    x = torch.from_numpy(np.stack(xs)).to(device)
    y = torch.from_numpy(np.stack(ys)).to(device)
    logits, _h, _st, lstats = model.forward_chunk(x, state=None, flags=flags)
    ce_ntp = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1))
    info = {"ce_ntp": float(ce_ntp.detach())}
    st_acc, n_chunks = {}, 0
    for lk, st in lstats.items():
        st_acc = _acc_stats(st_acc, {f"L{lk}.{k}": v for k, v in st.items()})
    n_chunks += 1
    # 2) 2 episodes x 4 chunks (state carried with grad; identical indexing to parent)
    if win is None:
        win = p8.load_windows()
    streams = episode_inputs(mm, eps, win_row, step)
    xb = torch.from_numpy(np.stack([s["sx"] for s in streams])).to(device)      # (2,1024)
    state = None
    ep_logits_last = None
    for c in range(p8.EP_CHUNKS):
        xc = xb[:, c * CTX:(c + 1) * CTX]
        logits_c, _h, state, lstats_c = model.forward_chunk(xc, state=state, flags=flags)
        if c == p8.EP_CHUNKS - 1:
            ep_logits_last = logits_c.float()
        for lk, st in lstats_c.items():
            st_acc = _acc_stats(st_acc, {f"L{lk}.{k}": v for k, v in st.items()})
        n_chunks += 1
    gate_pos = {lk: mod._last["logit"] for lk, mod in model.gate_layers()}
    gate_pos_eta = {lk: mod._last["eta"] for lk, mod in model.gate_layers()}
    gate_pos_feats = {lk: mod._last["feats"] for lk, mod in model.gate_layers()}
    tot = 0.0
    n_sc = 0
    per_kind = {}
    for b, s in enumerate(streams):
        sgold = s["gold"]
        for i, p in enumerate(s["lpos"]):
            local = p - (p8.EP_CHUNKS - 1) * CTX
            if not (0 <= local < CTX):
                raise RuntimeError(f"episode loss position {p} outside final chunk")
            lp = ep_logits_last[b, local]
            ce = F.cross_entropy(lp.unsqueeze(0), torch.tensor([sgold[i]], device=device))
            tot = tot + ce
            pk = per_kind.setdefault(int(s["kind"]), [0.0, 0])
            pk[0] += float(ce.detach()); pk[1] += 1
            n_sc += 1
    ce_ep = tot / max(n_sc, 1)
    info["ce_ep"] = float(ce_ep.detach())
    info["ep_n_scored"] = int(n_sc)
    info["ep_types"] = [int(s["kind"]) for s in streams]
    info["ce_long"] = (per_kind[0][0] / per_kind[0][1]) if per_kind.get(0, [0, 0])[1] else None
    info["ce_short"] = (per_kind[1][0] / per_kind[1][1]) if per_kind.get(1, [0, 0])[1] else None
    info["per_kind"] = {str(k): {"ce": round(v[0] / max(v[1], 1), 6), "n_scored": int(v[1])}
                        for k, v in sorted(per_kind.items())}
    loss_main = ce_ntp + p8.EP_BETA * ce_ep
    diag = {"layers": {}}
    q_idx = [torch.tensor([p - (p8.EP_CHUNKS - 1) * CTX for p in s["lpos"]], device=device,
                          dtype=torch.long) for s in streams]
    for lk in gate_pos:
        gl = gate_pos[lk]                                          # (2,H,256)
        eta = gate_pos_eta[lk]
        fe = gate_pos_feats[lk]                                    # (2,H,256,3)
        ld = {"eta_pos_query_h": [eta[b][:, q_idx[b]].mean(1).detach() for b in range(len(streams))],
              "logit_pos_query_h": [gl[b][:, q_idx[b]].mean(1).detach() for b in range(len(streams))],
              "feat_pos_query": [fe[b][:, q_idx[b]].mean(dim=(0, 1)).detach() for b in range(len(streams))]}
        ld["eta_pos_query_h"] = torch.stack(ld["eta_pos_query_h"]).mean(0)      # (H,)
        ld["logit_pos_query_h"] = torch.stack(ld["logit_pos_query_h"]).mean(0)
        ld["feat_pos_query"] = torch.stack(ld["feat_pos_query"]).mean(0)        # (3,)
        diag["layers"][lk] = ld
    if not aux:
        info["loss"] = float(loss_main.detach())
        info["stats"] = _stats_floats(st_acc, n_chunks)
        info["gate_pos_tensors"] = diag
        return loss_main, info

    # 3) negative batch: [wb0, wb1, sh0, sh1] x 4 chunks, fresh state
    ni = negative_inputs(mm, eps, win, step, streams)
    neg_b = torch.from_numpy(ni["neg"]).to(device)
    nstate = None
    neg_logits_last = None
    for c in range(p8.EP_CHUNKS):
        xc = neg_b[:, c * CTX:(c + 1) * CTX]
        logits_c, _h, nstate, _ls = model.forward_chunk(xc, state=nstate, flags=flags)
        if c == p8.EP_CHUNKS - 1:
            neg_logits_last = logits_c.float()
    gate_neg = {lk: mod._last["logit"] for lk, mod in model.gate_layers()}
    gate_neg_feats = {lk: mod._last["feats"] for lk, mod in model.gate_layers()}
    n_q = sum(len(s["lpos"]) for s in streams)
    bce_sum = None
    n_bce = 0
    nce_sum = None
    for lk in gate_pos:
        gp = gate_pos[lk]                                          # (2,H,256)
        gn = gate_neg[lk]                                          # (4,H,256)
        ld = diag["layers"][lk]
        ld["eta_neg_wb_query_h"] = []
        ld["eta_neg_sh_query_h"] = []
        for b in range(len(streams)):
            qi = q_idx[b]
            lp = gp[b][:, qi]                                      # (H,L)
            lwb = gn[b][:, qi]
            lsh = gn[len(streams) + b][:, qi]
            ones = torch.ones_like(lp)
            zeros = torch.zeros_like(lp)
            for tgt, lg in ((ones, lp), (zeros, lwb), (zeros, lsh)):
                term = F.binary_cross_entropy_with_logits(lg, tgt)
                bce_sum = term if bce_sum is None else bce_sum + term
                n_bce += 1
            ld["eta_neg_wb_query_h"].append(torch.sigmoid(lwb).mean(1).detach())
            ld["eta_neg_sh_query_h"].append(torch.sigmoid(lsh).mean(1).detach())
        ld["eta_neg_wb_query_h"] = torch.stack(ld["eta_neg_wb_query_h"]).mean(0)
        ld["eta_neg_sh_query_h"] = torch.stack(ld["eta_neg_sh_query_h"]).mean(0)
        fwb = torch.stack([gate_neg_feats[lk][b][:, q_idx[b]].mean(dim=(0, 1)).detach()
                           for b in range(len(streams))]).mean(0)
        fsh = torch.stack([gate_neg_feats[lk][len(streams) + b][:, q_idx[b]].mean(dim=(0, 1)).detach()
                           for b in range(len(streams))]).mean(0)
        ld["feat_neg_wb_query"] = fwb
        ld["feat_neg_sh_query"] = fsh
    gate_bce = bce_sum / max(n_bce, 1)
    for b, s in enumerate(streams):
        sgold = s["gold"]
        for i, p in enumerate(s["lpos"]):
            local = p - (p8.EP_CHUNKS - 1) * CTX
            g = int(sgold[i])
            s_pos = ep_logits_last[b, local, g]
            s_wb = neg_logits_last[b, local, g]
            s_sh = neg_logits_last[len(streams) + b, local, g]
            l3 = torch.stack([s_pos, s_wb, s_sh]) / TAU_NCE
            term = -torch.log_softmax(l3, dim=0)[0]
            nce_sum = term if nce_sum is None else nce_sum + term
    nce = nce_sum / max(n_q, 1)
    loss = loss_main + LAM_BCE * gate_bce + LAM_NCE * nce
    info["gate_bce"] = float(gate_bce.detach())
    info["nce"] = float(nce.detach())
    info["loss_main"] = float(loss_main.detach())
    info["loss"] = float(loss.detach())
    info["stats"] = _stats_floats(st_acc, n_chunks)
    info["gate_pos_tensors"] = diag
    info["neg_info"] = {"wb_idx": ni["wb_idx"], "wb_books": ni["wb_books"],
                        "own_books": ni["own_books"]}
    return loss, info


def _diag_to_floats(diag) -> dict:
    out = {"layers": {}}
    for lk, v in diag["layers"].items():
        d = {}
        for k, t in v.items():
            if torch.is_tensor(t):
                d[k] = [round(float(x), 6) for x in t.detach().float().cpu().reshape(-1)]
            else:
                d[k] = t
        out["layers"][lk] = d
    return out


def gate_param_snapshot(model) -> dict:
    out = {}
    for lk, mod in model.gate_layers():
        out[f"L{lk}.gate_w"] = [[round(float(x), 6) for x in row] for row in mod.gate_w.detach().float().cpu()]
        out[f"L{lk}.gate_b"] = [round(float(x), 6) for x in mod.gate_b.detach().float().cpu()]
    return out


def _own_param_norms(model) -> dict:
    out = {}
    for name, mod in model.named_modules():
        if isinstance(mod, (nn.Linear, nn.LayerNorm, nn.Embedding)):
            ps = [p for p in mod.parameters(recurse=False)]
            if ps:
                out[name] = round(float(sum(float(p.detach().float().pow(2).sum()) for p in ps) ** 0.5), 5)
    return out


def saturation_flags(diag: dict) -> dict:
    """Flag per-head saturation (mean eta near 0 or 1) at recall query positions."""
    flags = {"closed": [], "saturated": [], "heads": {}, "any_saturation": False}
    for lk, ld in diag.get("layers", {}).items():
        n_h = len(ld.get("eta_pos_query_h") or [])
        if not ld.get("eta_neg_wb_query_h"):
            flags["note"] = "no negatives in this arm"
            continue
        for h in range(n_h):
            ep_ = float(ld["eta_pos_query_h"][h])
            ew = float(ld["eta_neg_wb_query_h"][h])
            es = float(ld["eta_neg_sh_query_h"][h])
            closed = bool(max(ep_, ew, es) <= SAT_LO)
            sat = bool(min(ep_, ew, es) >= SAT_HI)
            flags["heads"][f"L{lk}.h{h}"] = {"eta_pos_q": round(ep_, 5), "eta_neg_wb_q": round(ew, 5),
                                             "eta_neg_sh_q": round(es, 5),
                                             "closed": closed, "saturated": sat}
            if closed:
                flags["closed"].append(f"L{lk}.h{h}")
            if sat:
                flags["saturated"].append(f"L{lk}.h{h}")
            flags["any_saturation"] = bool(flags["any_saturation"] or closed or sat)
    return flags


# ============================================================ trainer
def train_cmd(args):
    arm = args.arm
    if arm not in GATE_ARMS:
        raise ValueError(arm)
    budget = args.budget or DEFAULT_BUDGET
    bspec = m2.budget_spec(budget)
    out_dir = Path(args.out_dir) if getattr(args, "out_dir", None) else gate_dir(budget, arm)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = p8.device_of(args.device)
    p8.seed_all(SEED)
    win = p8.load_windows()
    ep = p8.load_episodes()
    mm = np.memmap(p8.TRAIN_BIN, dtype=np.uint16, mode="r")
    model, cfg = build_gate_model(arm, tiny=bool(args.tiny), seed=SEED, device=device)
    if model.head.weight.data_ptr() != model.tok_emb.weight.data_ptr():
        raise RuntimeError("tied embedding/head weights expected")
    mult = float(GATE_LR_MULT[arm])
    opt, opt_meta = make_optimizer(model, mult)
    target_steps = int(args.max_steps) if args.max_steps else int(bspec["steps"])
    warmup = int(min(bspec["warmup"], max(1, target_steps // 10))) if budget == FAST else int(bspec["warmup"])
    if args.max_steps and budget == FULL:
        warmup = int(min(bspec["warmup"], max(1, target_steps // 10)))
    log_every = int(args.log_every if args.log_every is not None else GATE_LOG_EVERY_DEFAULT)
    val_every = int(bspec["val_every"])
    ckpt_every = int(bspec["ckpt_every"])
    aux = bool(GATE_ARM_SPECS[arm]["aux"])
    state = {"arm": arm, "base_arm": BASE_ARM, "budget": budget, "step": 0,
             "target_steps": target_steps, "warmup": warmup, "gate_warmup": GATE_WARMUP,
             "gate_lr_mult": mult, "completed": False, "history": [], "train_seconds": 0.0,
             "tokens_seen": 0, "seed": SEED, "tokens_per_step": TOKENS_PER_STEP,
             "n_params": model.num_params(), "n_added_params": model.n_added_params(),
             "card": CARD, "layout_2l": cfg["layout_2l"], "aux_negatives": aux,
             "gate_feature": True, "from_scratch": True,
             "init": "seed_all(SEED) before TwoLLMGate; skeleton+shared plastic weights == 2l-p1"}
    ckpt_path = out_dir / "ckpt.pt"
    log_path = out_dir / "train_log.jsonl"
    if args.resume and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        if ck.get("opt") is not None:
            opt.load_state_dict(ck["opt"])
        state = ck["state"]
        target_steps = int(state["target_steps"])
        warmup = int(state.get("warmup", warmup))
        print(f"[p8-2l-gate] resumed {arm} [{budget}] step={state['step']}/{state['target_steps']}",
              flush=True)
    if model.head.weight.data_ptr() != model.tok_emb.weight.data_ptr():
        raise RuntimeError("tied weights broken after load_state_dict")
    (out_dir / "run_meta.json").write_text(json.dumps({
        "arm": arm, "base_arm": BASE_ARM, "budget": budget, "budget_spec": bspec, "config": cfg,
        "params": model.num_params(), "added_params": model.n_added_params(),
        "param_breakdown": analytic_gate_params(arm), "flops_per_token": gate_flops_per_token(arm),
        "opt": opt_meta, "seed": SEED, "steps": target_steps, "warmup": warmup,
        "gate_warmup": GATE_WARMUP, "gate_lr_mult": mult, "gate_wd": GATE_WD,
        "lam_bce": LAM_BCE, "lam_nce": LAM_NCE, "tau_nce": TAU_NCE,
        "aux_negatives": aux, "lam_k": GATE_LAM_K, "gate_features": list(GATE_FEATURES),
        "tokens_per_step": TOKENS_PER_STEP, "tokens_total": target_steps * TOKENS_PER_STEP,
        "lr": p8.LR, "lr_min": p8.LR_MIN, "wd": p8.WD, "episode_beta": p8.EP_BETA,
        "from_scratch": True, "device": str(device), "started": now_utc()}, indent=1),
        encoding="utf-8")
    print(f"[p8-2l-gate] arm={arm} base={BASE_ARM} budget={budget} params={model.num_params()} "
          f"added={model.n_added_params()} gate_params={opt_meta['n_gate_params']} "
          f"gate_lr_mult={mult} aux={aux} steps={target_steps} warmup={warmup} "
          f"tokens/step={TOKENS_PER_STEP} device={device} max_seconds={args.max_seconds} "
          f"tiny={bool(args.tiny)}", flush=True)
    t0 = time.time()
    run_t0 = t0
    H = int(cfg["plastic_heads"])
    while state["step"] < state["target_steps"]:
        if args.max_seconds and (time.time() - run_t0) >= float(args.max_seconds):
            break
        s = int(state["step"])
        base_lr = m2.lr_at_step_2l(s, target_steps, warmup) if not args.tiny else p8.LR
        gate_lr = gate_lr_at_step(s, target_steps, mult) if not args.tiny else mult * p8.LR
        set_lrs(opt, base_lr, gate_lr)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            loss, info = gate_train_step(model, mm, win["steps_data"][s % len(win["steps_data"])],
                                         ep, s, device, aux=aux, win=win)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), p8.GRAD_CLIP)
        opt.step()
        for _lk, mod in model.gate_layers():
            mod._last = None
        state["step"] = s + 1
        state["tokens_seen"] = int(state["step"]) * TOKENS_PER_STEP
        if not math.isfinite(float(info["loss"])):
            (out_dir / "train.json").write_text(json.dumps({**state, "diverged_at": state["step"]}),
                                                encoding="utf-8")
            raise RuntimeError(f"non-finite loss at step {state['step']}")
        if state["step"] % log_every == 0 or state["step"] == 1 or state["step"] == state["target_steps"]:
            diag = _diag_to_floats(info.get("gate_pos_tensors") or {"layers": {}})
            rec = {"step": state["step"], "lr": round(base_lr, 8), "lr_gate": round(gate_lr, 8),
                   "elapsed_s": round(time.time() - t0, 1),
                   "tok_per_s": round(state["tokens_seen"] / max(time.time() - run_t0, 1e-6), 1),
                   "loss": info["loss"], "ce_ntp": info["ce_ntp"], "ce_ep": info["ce_ep"],
                   "ce_long": info.get("ce_long"), "ce_short": info.get("ce_short"),
                   "gate_bce": info.get("gate_bce"), "nce": info.get("nce"),
                   "loss_main": info.get("loss_main", info["loss"]),
                   "grad_norm_total": round(float(gn), 5),
                   "stats": info.get("stats", {}), "gate_diag": diag,
                   "gate_params": gate_param_snapshot(model),
                   "saturation": saturation_flags(diag),
                   "weight_norms": _own_param_norms(model) if state["step"] % 100 == 0 or state["step"] == 1
                   else None}
            state["history"].append(rec)
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[p8-2l-gate] {arm} step={state['step']}/{state['target_steps']} "
                  f"loss={info['loss']:.4f} ntp={info['ce_ntp']:.4f} ep={info['ce_ep']:.4f} "
                  f"bce={info.get('gate_bce')} nce={info.get('nce')} lr={base_lr:.2e} "
                  f"lr_gate={gate_lr:.2e} gate_mean="
                  f"{info.get('stats', {}).get('L0.gate_mean')} ({rec['elapsed_s']}s)", flush=True)
        if val_every > 0 and state["step"] % val_every == 0 and state["step"] < state["target_steps"]:
            val_mm = np.memmap(p8.VAL_BIN, dtype=np.uint16, mode="r")
            val_starts = p8.val_starts_grid(len(val_mm))
            ev = p8.eval_val_nll(model, val_mm, val_starts, device)
            rec = {"type": "val", "step": state["step"], **ev,
                   "elapsed_s": round(time.time() - t0, 1)}
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[p8-2l-gate-val] {arm} step={state['step']} val_nll={ev['val_nll']:.4f}", flush=True)
        if ckpt_every > 0 and state["step"] % ckpt_every == 0 and state["step"] < state["target_steps"]:
            state["train_seconds"] = float(state.get("train_seconds", 0.0)) + (time.time() - t0)
            p8.save_ckpt(ckpt_path, model, opt, state)
            t0 = time.time()
            print(f"[p8-2l-gate] saved resume checkpoint at step {state['step']}", flush=True)
    if state["step"] >= state["target_steps"]:
        state["completed"] = True
    state["train_seconds"] = float(state.get("train_seconds", 0.0)) + (time.time() - t0)
    p8.save_ckpt(ckpt_path, model, opt, state if not state["completed"] else {**state, "opt_saved": False})
    out = {
        "created_utc": now_utc(), "card": CARD, "arm": arm, "base_arm": BASE_ARM, "budget": budget,
        "budget_spec": bspec, "config": cfg, "completed": bool(state["completed"]),
        "step": int(state["step"]), "target_steps": int(state["target_steps"]),
        "warmup": int(warmup), "gate_warmup": GATE_WARMUP, "gate_lr_mult": mult,
        "tokens_seen": int(state["tokens_seen"]),
        "tokens_target": int(state["target_steps"]) * TOKENS_PER_STEP,
        "train_seconds": round(float(state["train_seconds"]), 2),
        "tok_per_s": round(float(state["tokens_seen"]) / max(float(state["train_seconds"]), 1e-9), 1),
        "n_params": model.num_params(), "n_added_params": model.n_added_params(),
        "param_breakdown": analytic_gate_params(arm), "flops_per_token": gate_flops_per_token(arm),
        "seed": SEED, "lr": p8.LR, "lr_min": p8.LR_MIN, "episode_beta": p8.EP_BETA,
        "aux_negatives": aux, "lam_bce": LAM_BCE, "lam_nce": LAM_NCE, "tau_nce": TAU_NCE,
        "lam_k": GATE_LAM_K, "gate_features": list(GATE_FEATURES),
        "from_scratch": True, "history": state["history"], "ckpt_sha256": sha_or_none(ckpt_path),
        "train_bin_sha256": sha_or_none(p8.TRAIN_BIN), "windows_sha256": sha_or_none(p8.WINDOWS_PATH),
        "episodes_sha256": sha_or_none(p8.EPISODES_PATH),
        "evidence_label": EVIDENCE_LABEL[budget],
    }
    (out_dir / "train.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[p8-2l-gate] {arm} step={state['step']}/{state['target_steps']} "
          f"completed={out['completed']} train_s={out['train_seconds']} tok/s={out['tok_per_s']} "
          f"wrote {out_dir / 'train.json'}", flush=True)
    del model, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


# ============================================================ val / eval
def val_cmd(args):
    arm = args.arm
    if arm not in GATE_ARMS:
        raise ValueError(arm)
    budget = args.budget or DEFAULT_BUDGET
    vd = gate_val_dir(budget)
    vd.mkdir(parents=True, exist_ok=True)
    out_path = vd / f"val_{arm}.json"
    if out_path.exists() and not args.force:
        print(f"[p8-2l-gate-val] exists, skipping {out_path}", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))
    ckpt_path = Path(args.ckpt) if getattr(args, "ckpt", None) else (gate_dir(budget, arm) / "ckpt.pt")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"missing checkpoint {ckpt_path}")
    device = p8.device_of(args.device)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not ck["state"].get("completed", False):
        raise RuntimeError(f"{arm} training not completed at step {ck['state'].get('step')}")
    model = build_gate_from_cfg(ck["config"])
    model.load_state_dict(ck["model"])
    model = model.to(device).eval()
    val_mm = np.memmap(p8.VAL_BIN, dtype=np.uint16, mode="r")
    starts = p8.val_starts_grid(len(val_mm))
    t0 = time.time()
    ev = p8.eval_val_nll(model, val_mm, starts, device)
    bpt = float(json.loads(p8.CORPUS_META.read_text(encoding="utf-8")).get("bytes_per_token", 3.705))
    out = {"schema": "plastic_8k_2l_gate_val_v1", "created_utc": now_utc(), "card": CARD,
           "arm": arm, "base_arm": BASE_ARM, "budget": budget,
           "step": int(ck["state"].get("step", -1)),
           "checkpoint_sha256": sha_or_none(ckpt_path),
           "val_nll": round(ev["val_nll"], 6), "val_top1": round(ev["val_top1"], 5),
           "val_bpb": round(ev["val_nll"] / math.log(2) / bpt, 5), "n_tokens": ev["n_tokens"],
           "elapsed_s": round(time.time() - t0, 1), "evidence_label": EVIDENCE_LABEL[budget]}
    out_path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[p8-2l-gate-val] {arm} [{budget}] val_nll={out['val_nll']:.5f} bpb={out['val_bpb']:.4f} "
          f"({out['elapsed_s']}s)", flush=True)
    return out


def eval_tag(arm, plug=None):
    return f"eval_{arm}" + (f"_plug_{plug}" if plug else "")


def eval_cmd(args):
    arm = args.arm
    if arm not in GATE_ARMS:
        raise ValueError(arm)
    budget = args.budget or DEFAULT_BUDGET
    plug = args.plug
    if plug is not None and plug not in PLUGS:
        raise ValueError(f"unknown plug {plug}")
    ed = gate_evals_dir(budget)
    ed.mkdir(parents=True, exist_ok=True)
    out_path = ed / f"{eval_tag(arm, plug)}.json"
    if out_path.exists() and not args.force:
        print(f"[p8-2l-gate-eval] exists, skipping {out_path}", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))
    ckpt_path = Path(args.ckpt) if args.ckpt else (gate_dir(budget, arm) / "ckpt.pt")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"missing checkpoint {ckpt_path}")
    device = p8.device_of(args.device)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not ck["state"].get("completed", False):
        raise RuntimeError(f"{arm} training not completed at step {ck['state'].get('step')}")
    cfg = ck["config"]
    model = build_gate_from_cfg(cfg)
    model.load_state_dict(ck["model"])
    if model.head.weight.data_ptr() != model.tok_emb.weight.data_ptr():
        raise RuntimeError("tied weights broken after load_state_dict")
    model = model.to(device).eval()
    tasks, meta, by_fam, tsha = p8.load_dev_tasks()
    scorer = p8.StreamScorer(model, device, plug=plug, use_amp=not bool(args.no_amp))
    t0 = time.time()
    fams = {}
    for fam in p8.FAMILIES:
        fams[fam] = p8.eval_family(scorer, by_fam[fam], fam)
        print(f"[p8-2l-gate-eval] {arm}{'@' + plug if plug else ''} [{budget}] {fam}: "
              f"{fams[fam]['summary']} ({fams[fam]['elapsed_s']}s)", flush=True)
    out = {"schema": "plastic_8k_2l_gate_eval_v1", "created_utc": now_utc(), "card": CARD,
           "arm": arm, "base_arm": BASE_ARM, "budget": budget, "plug": plug, "config": cfg,
           "params": model.num_params(), "added_params": model.n_added_params(),
           "param_breakdown": analytic_gate_params(arm),
           "flops_per_token": gate_flops_per_token(arm),
           "checkpoint_sha256": sha_or_none(ckpt_path),
           "train_step": int(ck["state"].get("step", -1)),
           "tasks_sha256": tsha, "dev_meta_schema": meta["schema"],
           "families": fams, "elapsed_s": round(time.time() - t0, 1), "device": str(device),
           "amp": not bool(args.no_amp) and device.type == "cuda",
           "plug_description": m2.PLUG_DESCRIPTION.get(plug, "learned"),
           "evidence_label": EVIDENCE_LABEL[budget]}
    out_path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[p8-2l-gate-eval] wrote {out_path} ({out['elapsed_s']}s)", flush=True)
    return out


def smoke_cmd(args):
    """Tiny GPU smoke (default 2 steps) for one or all new arms: params, VRAM, step time."""
    arm = args.arm
    arms = (arm,) if arm else GATE_ARMS
    device = p8.device_of(args.device)
    SM = ART / "smoke"
    SM.mkdir(parents=True, exist_ok=True)
    win = p8.load_windows()
    ep = p8.load_episodes()
    mm = np.memmap(p8.TRAIN_BIN, dtype=np.uint16, mode="r")
    out = {}
    for a in arms:
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        p8.seed_all(SEED)
        model, cfg = build_gate_model(a, tiny=False, seed=SEED, device=device)
        model.train()
        opt, meta = make_optimizer(model, float(GATE_LR_MULT[a]))
        aux = bool(GATE_ARM_SPECS[a]["aux"])
        peak_mb = 0.0
        step_times, losses = [], []
        info = {}
        for s in range(int(args.steps)):
            ts = time.time()
            set_lrs(opt, m2.lr_at_step_2l(s, 300, 30), gate_lr_at_step(s, 300, float(GATE_LR_MULT[a])))
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss, info = gate_train_step(model, mm, win["steps_data"][s], ep, s, device,
                                             aux=aux, win=win)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), p8.GRAD_CLIP)
            opt.step()
            if device.type == "cuda":
                torch.cuda.synchronize()
                peak_mb = max(peak_mb, torch.cuda.max_memory_allocated() / 1e6)
            step_times.append(time.time() - ts)
            losses.append(float(info["loss"]))
            if not math.isfinite(losses[-1]):
                raise RuntimeError(f"non-finite loss in smoke {a}")
            for _lk, mod in model.gate_layers():
                mod._last = None
        steady = float(np.median(step_times[1:])) if len(step_times) > 1 else float(step_times[0])
        rec = {"schema": "plastic_8k_2l_gate_smoke_v1", "created_utc": now_utc(), "card": CARD,
               "arm": a, "base_arm": BASE_ARM, "config": cfg, "params": model.num_params(),
               "added_params": model.n_added_params(), "param_breakdown": analytic_gate_params(a),
               "flops_per_token": gate_flops_per_token(a), "device": str(device),
               "cuda_device": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
               "steps": int(args.steps), "losses": [round(x, 5) for x in losses],
               "step_seconds": [round(x, 4) for x in step_times], "steady_step_s": round(steady, 4),
               "tokens_per_s": round(TOKENS_PER_STEP / steady, 1),
               "estimated_fast_train_s": round(steady * BUDGETS[FAST]["steps"], 1),
               "peak_vram_mb": round(peak_mb, 1), "elapsed_s": round(time.time() - t0, 2),
               "first_step_gate_diag": _diag_to_floats(info.get("gate_pos_tensors") or {"layers": {}}),
               "first_step_stats": info.get("stats"), "aux_negatives": aux,
               "opt": meta, "tokens_per_step": TOKENS_PER_STEP}
        (SM / f"smoke_{a}.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
        out[a] = rec
        print(f"[p8-2l-gate-smoke] {a} params={rec['params']} losses={rec['losses']} "
              f"step_s={rec['step_seconds']} steady={rec['steady_step_s']}s "
              f"peak_vram={rec['peak_vram_mb']}MB est_fast={rec['estimated_fast_train_s']}s "
              f"({rec['elapsed_s']}s)", flush=True)
        del model, opt
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return out


# ============================================================ leakage audit
def leakage_cmd(args=None):
    """16-token shingle audit of the negative streams vs all 29 dev books (expect 0)."""
    ART.mkdir(parents=True, exist_ok=True)
    win = p8.load_windows()
    ep = p8.load_episodes()
    sh = p8.heldout_shingles()
    mm = np.memmap(p8.TRAIN_BIN, dtype=np.uint16, mode="r")
    _, boundaries = p8.load_boundaries()
    bmap = {int(b["book_id"]): b for b in boundaries}
    res = {"schema": "plastic_8k_2l_gate_leakage_v1", "created_utc": now_utc(), "card": CARD,
           "shingle_k": p8.SHINGLE_K, "heldout_books": sorted(int(k[2:]) for k in p8.load_heldout_books()),
           "n_heldout_shingles": int(len(sh)),
           "note": "train-only negative streams: wrong_book (different-book raw episode of the "
                   "frozen train plan) and shuffled (permuted token multiset of the same episode). "
                   "Source = corpus_v2/v2_8k/train.bin episode plan only.", "budgets": {}}
    t0 = time.time()
    for budget in (FAST, FULL):
        steps = int(BUDGETS[budget]["steps"])
        hit_wb = hit_sh = 0
        n_wb = n_sh = bad_book = bad_boundary = 0
        for s in range(steps):
            row = win["steps_data"][s]
            streams = [{"slot": sl, "raw": None, "book": int(row[p8.NTP_SLOTS + sl][1]),
                        "idx": s * m2.EP_SLOTS + sl} for sl in range(m2.EP_SLOTS)]
            for st in streams:
                sl = st["slot"]
                wi, wb = wrong_book_index(ep, win, s, sl)
                if wb == st["book"]:
                    bad_book += 1
                off = int(ep["off"][wi]); raw = np.asarray(mm[off:off + p8.EP_LEN], dtype=np.uint64)
                n_wb += 1
                if p8._has_hit(sh, p8.window_hashes(raw, p8.SHINGLE_K)):
                    hit_wb += 1
                b = bmap.get(wb)
                if b is None or off < int(b["tok_start"]) or off + p8.EP_LEN > int(b["tok_end"]):
                    bad_boundary += 1
                shs = shuffled_stream(raw.astype(np.int64), s, sl).astype(np.uint64)
                n_sh += 1
                if p8._has_hit(sh, p8.window_hashes(shs, p8.SHINGLE_K)):
                    hit_sh += 1
            if (s + 1) % 10000 == 0:
                print(f"[p8-2l-gate-leak] {budget} {s+1}/{steps} ({time.time()-t0:.0f}s)", flush=True)
        res["budgets"][budget] = {
            "steps": steps, "n_wrong_book_streams": n_wb, "hit_wrong_book": hit_wb,
            "n_shuffled_streams": n_sh, "hit_shuffled": hit_sh,
            "n_same_book_negatives": int(bad_book), "n_boundary_violations": int(bad_boundary),
        }
        print(f"[p8-2l-gate-leak] {budget}: wb {hit_wb}/{n_wb} sh {hit_sh}/{n_sh} "
              f"same_book {bad_book} boundary {bad_boundary} ({time.time()-t0:.0f}s)", flush=True)
    res["elapsed_s"] = round(time.time() - t0, 1)
    res["train_bin_sha256"] = sha_or_none(p8.TRAIN_BIN)
    res["windows_sha256"] = sha_or_none(p8.WINDOWS_PATH)
    res["episodes_sha256"] = sha_or_none(p8.EPISODES_PATH)
    LEAKAGE_PATH.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    bad = any(v["hit_wrong_book"] or v["hit_shuffled"] or v["n_same_book_negatives"]
              or v["n_boundary_violations"] for v in res["budgets"].values())
    if bad:
        raise RuntimeError(f"negative-stream leak/boundary audit failed: {res['budgets']}")
    print(f"[p8-2l-gate-leak] wrote {LEAKAGE_PATH}", flush=True)
    return res


# ============================================================ summarize
def load_gate_selectivity(budget: str, arm: str):
    p = gate_sel_dir() / f"gate_selectivity_2l_gate_{budget}_{arm}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def selectivity_summary(gs: dict | None) -> dict | None:
    """Compact per-arm gate-selectivity summary + pre-registered mechanism classification."""
    if gs is None:
        return None
    layers = gs.get("layers", [])
    conds = gs.get("conditions", {})
    comps = gs.get("comparisons", {})
    out = {"n_tasks": gs.get("n_tasks"), "tasks_sha256": gs.get("tasks_sha256"),
           "per_book": gs.get("per_book"), "train_step": gs.get("train_step"),
           "layers": {}}
    n_sel_both = 0
    n_sel_partial = 0
    n_heads = 0
    n_closed = n_sat = 0
    ordered_both = True
    for lay in layers:
        t = conds["true"][lay]["gate_mean_all_tokens_per_head"]
        wb = conds["wrong_book"][lay]["gate_mean_all_tokens_per_head"]
        shs = conds["shuffled"][lay]["gate_mean_all_tokens_per_head"]
        rnd = conds["random_ids"][lay]["gate_mean_all_tokens_per_head"]
        tl = conds["true"][lay]["gate_mean_last_token_per_head"]
        ld = {"true_tok": t, "wrong_book_tok": wb, "shuffled_tok": shs, "random_ids_tok": rnd,
              "true_last": tl,
              "wrong_book_last": conds["wrong_book"][lay]["gate_mean_last_token_per_head"],
              "shuffled_last": conds["shuffled"][lay]["gate_mean_last_token_per_head"],
              "random_ids_last": conds["random_ids"][lay]["gate_mean_last_token_per_head"],
              "comparisons": {}}
        for ctrl in ("wrong_book", "shuffled", "random_ids"):
            c = comps.get(ctrl, {}).get(lay)
            if c is None:
                continue
            ci = c.get("book_ci_tok") or {}
            lo, hi = ci.get("lo"), ci.get("hi")
            excl = []
            if lo is not None and hi is not None:
                excl = [bool(lo[h] > 0 or hi[h] < 0) for h in range(len(lo))]
            ld["comparisons"][ctrl] = {
                "mean_delta_tok_per_head": c.get("mean_delta_tok_per_head"),
                "mean_delta_last_per_head": c.get("mean_delta_last_per_head"),
                "book_ci_tok": ci, "book_ci_last": c.get("book_ci_last"),
                "ci_tok_excludes_zero_per_head": excl,
                "point_positive_per_head": [bool(x > 0) for x in (c.get("mean_delta_tok_per_head") or [])],
            }
        H = len(t)
        n_heads += H
        for h in range(H):
            both = (t[h] > wb[h]) and (t[h] > shs[h])
            if not both:
                ordered_both = False
            cw = ld["comparisons"]["wrong_book"]["ci_tok_excludes_zero_per_head"][h] if ld["comparisons"].get("wrong_book") else False
            cs = ld["comparisons"]["shuffled"]["ci_tok_excludes_zero_per_head"][h] if ld["comparisons"].get("shuffled") else False
            posw = ld["comparisons"]["wrong_book"]["mean_delta_tok_per_head"][h] > 0 if ld["comparisons"].get("wrong_book") else False
            poss = ld["comparisons"]["shuffled"]["mean_delta_tok_per_head"][h] > 0 if ld["comparisons"].get("shuffled") else False
            if cw and cs and posw and poss:
                n_sel_both += 1
            elif (cw and posw) or (cs and poss):
                n_sel_partial += 1
            m = max(t[h], wb[h], shs[h])
            if m <= SAT_LO:
                n_closed += 1
            if min(t[h], wb[h], shs[h]) >= SAT_HI:
                n_sat += 1
        out["layers"][lay] = ld
    out["n_heads"] = n_heads
    out["n_heads_selective_both_controls_ci"] = n_sel_both
    out["n_heads_selective_one_control_ci"] = n_sel_partial
    out["n_heads_closed"] = n_closed
    out["n_heads_saturated"] = n_sat
    out["ordered_true_gt_both_per_head"] = bool(ordered_both)
    if n_closed > 0 and n_sat > 0:
        verdict = "SATURATED_OR_CLOSED"
    elif n_sat > 0 and n_sat >= max(1, n_heads // 2):
        verdict = "SATURATED_GATES"
    elif n_closed > 0 and n_closed >= max(1, n_heads // 2):
        verdict = "COLLAPSED_CLOSED_GATES"
    elif n_sel_both > 0:
        verdict = "MECHANISM_SELECTIVE_BOTH_CONTROLS"
    elif n_sel_partial > 0:
        verdict = "PARTIAL_SELECTIVE_ONE_CONTROL"
    else:
        verdict = "NON_SELECTIVE_DELTA_APPROX_0"
    out["selection_verdict"] = verdict
    return out


def _fam_summary(ev: dict) -> dict:
    return {fam: ev["families"][fam]["summary"] for fam in p8.FAMILIES}


def summarize_cmd(args=None):
    budget = getattr(args, "budget", None) or DEFAULT_BUDGET
    bspec = m2.budget_spec(budget)
    ed, vd = gate_evals_dir(budget), gate_val_dir(budget)
    meta = json.loads(p8.DEV_META.read_text(encoding="utf-8"))
    out_json, out_md = results_paths(budget)
    res = {"schema": "plastic_8k_2l_gate_results_v1", "created_utc": now_utc(), "card": CARD,
           "parent_card": PARENT_CARD, "budget": budget, "budget_spec": bspec, "seed": SEED,
           "single_seed_pilot": True, "evidence_label": EVIDENCE_LABEL[budget],
           "protocol": PROTOCOL, "dev_tasks_sha256": meta["tasks_sha256"],
           "dev_meta_schema": meta["schema"], "arms": {}, "baseline": None,
           "aux_constants": {"lam_bce": LAM_BCE, "lam_nce": LAM_NCE, "tau_nce": TAU_NCE,
                             "lam_k": GATE_LAM_K, "gate_init_w": list(GATE_INIT_W),
                             "gate_init_b": GATE_INIT_B, "gate_warmup": GATE_WARMUP,
                             "gate_wd": GATE_WD, "gate_feature_order": list(GATE_FEATURES)},
           "success_definition": ("mechanism-only: non-saturated gates AND per-head eta(true) > "
                                  "eta(wrong_book) and eta(true) > eta(shuffled) with 29-book "
                                  "cluster bootstrap 95% CI lower bound > 0 (all-token gates); "
                                  "last-token gates reported alongside")}

    # ---- baseline parent 2l-p1 fast (unchanged parent artifacts, if present)
    base_ev_p = m2.evals_dir(budget) / "eval_2l-p1.json"
    base_tr_p = m2.train_dir(budget, "2l-p1") / "train.json"
    if base_ev_p.exists():
        bev = json.loads(base_ev_p.read_text(encoding="utf-8"))
        btr = json.loads(base_tr_p.read_text(encoding="utf-8")) if base_tr_p.exists() else None
        bval_p = m2.val_dir(budget) / "val_2l-p1.json"
        res["baseline"] = {
            "arm": BASE_ARM, "params": bev.get("params"), "added_params": bev.get("added_params"),
            "train": ({"completed": btr.get("completed"), "step": btr.get("step"),
                       "train_seconds": btr.get("train_seconds"), "tok_per_s": btr.get("tok_per_s")}
                      if btr else None),
            "val": (json.loads(bval_p.read_text(encoding="utf-8")) if bval_p.exists() else None),
            "summaries": _fam_summary(bev), "eval_elapsed_s": bev.get("elapsed_s"),
            "gate_stats": m2._gate_summary(btr) if btr else None,
            "gate_selectivity": selectivity_summary(load_gate_selectivity(budget, BASE_ARM)),
        }

    # ---- new arms
    for arm in GATE_ARMS:
        evp = ed / f"eval_{arm}.json"
        if not evp.exists():
            raise FileNotFoundError(f"missing eval {evp}")
        ev = json.loads(evp.read_text(encoding="utf-8"))
        tp = gate_dir(budget, arm) / "train.json"
        tr = json.loads(tp.read_text(encoding="utf-8")) if tp.exists() else None
        vp = vd / f"val_{arm}.json"
        smp = ART / "smoke" / f"smoke_{arm}.json"
        sm = json.loads(smp.read_text(encoding="utf-8")) if smp.exists() else None
        plugs = {}
        for plug in PLUGS:
            pp = ed / f"eval_{arm}_plug_{plug}.json"
            if pp.exists():
                pev = json.loads(pp.read_text(encoding="utf-8"))
                rec = {"summaries": _fam_summary(pev)}
                for fam in p8.FAMILIES:
                    if fam == "lm_block":
                        rec[f"{fam}_learned_vs_plug"] = p8.cont_pair_test(
                            ev["families"][fam]["rows"], pev["families"][fam]["rows"],
                            field="bpb", n_boot=m2.N_BOOT)
                    else:
                        pt, ct = m2._top1_pair(ev["families"][fam]["rows"], pev["families"][fam]["rows"])
                        rec[f"{fam}_learned_vs_plug"] = {"top1": pt, "nll": ct}
                plugs[plug] = rec
        hist = [h for h in (tr or {}).get("history", []) if "gate_diag" in h]
        res["arms"][arm] = {
            "base_arm": BASE_ARM, "config": ev.get("config"), "params": ev.get("params"),
            "added_params": ev.get("added_params"),
            "param_breakdown": analytic_gate_params(arm),
            "flops_per_token": gate_flops_per_token(arm),
            "gate_lr_mult": GATE_LR_MULT[arm], "aux_negatives": bool(GATE_ARM_SPECS[arm]["aux"]),
            "checkpoint_sha256": ev.get("checkpoint_sha256"), "train_step": ev.get("train_step"),
            "train": ({"completed": tr.get("completed"), "step": tr.get("step"),
                       "target_steps": tr.get("target_steps"), "tokens_seen": tr.get("tokens_seen"),
                       "train_seconds": tr.get("train_seconds"), "tok_per_s": tr.get("tok_per_s")}
                      if tr else None),
            "val": (json.loads(vp.read_text(encoding="utf-8")) if vp.exists() else None),
            "smoke": ({"steady_step_s": sm.get("steady_step_s"), "peak_vram_mb": sm.get("peak_vram_mb"),
                       "tokens_per_s": sm.get("tokens_per_s"), "losses": sm.get("losses")} if sm else None),
            "summaries": _fam_summary(ev), "eval_elapsed_s": ev.get("elapsed_s"),
            "gate_training_curve": hist,
            "gate_selectivity": selectivity_summary(load_gate_selectivity(budget, arm)),
            "plugs": plugs,
        }

    # ---- baseline vs new arm diagnostics on recall_far (directional only at fast budget)
    comps = {}
    base_ev = None
    if base_ev_p.exists():
        base_ev = json.loads(base_ev_p.read_text(encoding="utf-8"))
    for arm in GATE_ARMS:
        ev = json.loads((ed / f"eval_{arm}.json").read_text(encoding="utf-8"))
        rec = {}
        if base_ev is not None:
            for fam in ("recall_far", "cloze_open", "cloze_mc", "recall_near"):
                pt, ct = m2._top1_pair(ev["families"][fam]["rows"], base_ev["families"][fam]["rows"])
                rec[fam] = {"top1_vs_baseline": pt, "nll_vs_baseline": ct}
            lb = p8.cont_pair_test(ev["families"]["lm_block"]["rows"],
                                   base_ev["families"]["lm_block"]["rows"], field="bpb", n_boot=m2.N_BOOT)
            rec["lm_block"] = {"bpb_vs_baseline": lb}
        comps[arm] = rec
    res["vs_baseline_2l_p1"] = comps

    # ---- success classification (mechanism-only)
    succ = {}
    for arm in GATE_ARMS:
        g = res["arms"][arm]["gate_selectivity"]
        succ[arm] = {"selection_verdict": (g or {}).get("selection_verdict"),
                     "success_mechanism_only": bool(g and g.get("selection_verdict") ==
                                                    "MECHANISM_SELECTIVE_BOTH_CONTROLS")}
    res["mechanism_success"] = succ
    res["verdict"] = "FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE"

    out_json.write_text(json.dumps(res, indent=1), encoding="utf-8")
    out_md.write_text(render_results_md(res, meta), encoding="utf-8")
    print(f"[p8-2l-gate-sum] budget={budget} success={ {a: succ[a]['selection_verdict'] for a in GATE_ARMS} } "
          f"wrote {out_json.name}", flush=True)
    return res


def render_results_md(res, meta) -> str:
    L = []
    L.append(f"# 2L p1 fast rerun: boosted-LR gate group + query-memory cos/L2 gate features + "
             f"in-batch negatives (card {CARD})\n")
    L.append(f"_created {res['created_utc']} · single seed {res['seed']} · 8k development ruler v1 "
             f"({meta['n_tasks']} tasks, sha `{meta['tasks_sha256'][:16]}`) · budget `{res['budget']}`_\n")
    L.append(f"**Evidence class:** {res['evidence_label']}\n")
    L.append(f"- verdict: **{res['verdict']}** — accuracy expected at floor at 300 steps; the "
             f"pre-registered endpoint is **mechanism-only** gate selectivity.\n")
    L.append(f"- success definition: {res['success_definition']}\n")
    L.append("## Mechanism-only success (post-hoc gate selectivity on `recall_far`, all-token gates)\n")
    L.append("| arm | selection verdict | heads: both-controls CI | one-control CI | closed | saturated | ordered true>wb & true>sh | success |")
    L.append("|---|---|---|---|---|---|---|---|")
    for arm in GATE_ARMS:
        g = res["arms"][arm]["gate_selectivity"] or {}
        L.append(f"| {arm} | **{g.get('selection_verdict')}** | {g.get('n_heads_selective_both_controls_ci')} "
                 f"| {g.get('n_heads_selective_one_control_ci')} | {g.get('n_heads_closed')} "
                 f"| {g.get('n_heads_saturated')} | {g.get('ordered_true_gt_both_per_head')} "
                 f"| {res['mechanism_success'][arm]['success_mechanism_only']} |")
    if res.get("baseline") and res["baseline"].get("gate_selectivity"):
        g = res["baseline"]["gate_selectivity"]
        L.append(f"| *2l-p1 (baseline)* | {g.get('selection_verdict')} | "
                 f"{g.get('n_heads_selective_both_controls_ci')} | {g.get('n_heads_selective_one_control_ci')} "
                 f"| {g.get('n_heads_closed')} | {g.get('n_heads_saturated')} | "
                 f"{g.get('ordered_true_gt_both_per_head')} | — |")
    L.append("")
    L.append("### Gate selectivity detail — eta per layer/head (all-token means; last-token in JSON)\n")
    for arm in [BASE_ARM] + list(GATE_ARMS):
        g = (res.get("baseline") or {}).get("gate_selectivity") if arm == BASE_ARM else \
            res["arms"][arm]["gate_selectivity"]
        if not g:
            continue
        L.append(f"**{arm}**\n")
        L.append("| layer | condition | eta h0 | h1 | h2 | h3 |")
        L.append("|---|---|---|---|---|---|")
        for lay, ld in g["layers"].items():
            for key in ("true_tok", "wrong_book_tok", "shuffled_tok", "random_ids_tok", "true_last"):
                v = ld[key]
                L.append(f"| {lay} | {key} | " + " | ".join(f"{x:.4f}" for x in v) + " |")
            cw = ld["comparisons"].get("wrong_book", {})
            cs = ld["comparisons"].get("shuffled", {})
            L.append(f"| {lay} | Δ(true−wrong_book) | " +
                     " | ".join(f"{x:+.4f}" for x in (cw.get("mean_delta_tok_per_head") or [])) + " |")
            L.append(f"| {lay} | Δ(true−wrong_book) 95% CI | " +
                     " | ".join(f"[{a:+.4f},{b:+.4f}]" for a, b in
                                zip((cw.get("book_ci_tok") or {}).get("lo", []),
                                    (cw.get("book_ci_tok") or {}).get("hi", []))) + " |")
            L.append(f"| {lay} | Δ(true−shuffled) | " +
                     " | ".join(f"{x:+.4f}" for x in (cs.get("mean_delta_tok_per_head") or [])) + " |")
            L.append(f"| {lay} | Δ(true−shuffled) 95% CI | " +
                     " | ".join(f"[{a:+.4f},{b:+.4f}]" for a, b in
                                zip((cs.get("book_ci_tok") or {}).get("lo", []),
                                    (cs.get("book_ci_tok") or {}).get("hi", []))) + " |")
        L.append("")
    L.append("## Arms: params, FLOPs, timings\n")
    L.append("| arm | gate LR | aux | params | added | FLOPs/tok | train s | tok/s | eval s | peak VRAM MB | steady step s |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for arm in GATE_ARMS:
        a = res["arms"][arm]
        tr = a["train"] or {}
        sm = a["smoke"] or {}
        L.append(f"| {arm} | {a['gate_lr_mult']}x | {a['aux_negatives']} | {a['params']:,} | "
                 f"{a['added_params']:,} | {a['flops_per_token']['total']/1e6:.2f}M | "
                 f"{tr.get('train_seconds')} | {tr.get('tok_per_s')} | {a['eval_elapsed_s']} | "
                 f"{sm.get('peak_vram_mb')} | {sm.get('steady_step_s')} |")
    if res.get("baseline"):
        b = res["baseline"]
        L.append(f"| {BASE_ARM} (baseline) | 1x | n/a | {b['params']:,} | {b['added_params']:,} | "
                 f"{m2.flops_per_token(BASE_ARM)['total']/1e6:.2f}M | {(b['train'] or {}).get('train_seconds')} "
                 f"| {(b['train'] or {}).get('tok_per_s')} | {b['eval_elapsed_s']} | — | — |")
    L.append("")
    L.append("## Frozen 8k dev ruler v1 summaries (non-evidential at fast budget)\n")
    L.append("| arm | cloze_open | cloze_mc | recall_far | recall_near | lm_block BPB | val NLL |")
    L.append("|---|---|---|---|---|---|---|")
    rows = [(a, res["arms"][a]["summaries"], res["arms"][a]["val"]) for a in GATE_ARMS]
    if res.get("baseline"):
        rows = [(BASE_ARM + " (baseline)", res["baseline"]["summaries"], res["baseline"]["val"])] + rows
    for name, s, v in rows:
        L.append(f"| {name} | {s['cloze_open']['correct']}/{s['cloze_open']['n']} | "
                 f"{s['cloze_mc']['correct']}/{s['cloze_mc']['n']} | "
                 f"{s['recall_far']['correct']}/{s['recall_far']['n']} (nll {s['recall_far']['mean_nll_per_token']}) | "
                 f"{s['recall_near']['correct']}/{s['recall_near']['n']} | {s['lm_block']['bpb']:.4f} | "
                 f"{('%.4f' % v['val_nll']) if v else 'n/a'} |")
    L.append("")
    L.append("## Plug-in controls (learned minus plug on recall_far; positive diff pp = learned better)\n")
    L.append("| arm@plug | top-1 diff pp | cluster CI pp | McNemar p | NLL diff | NLL cluster CI | lm_block BPB diff |")
    L.append("|---|---|---|---|---|---|---|")
    for arm in GATE_ARMS:
        for plug, pr in res["arms"][arm]["plugs"].items():
            pt = pr["recall_far_learned_vs_plug"]["top1"]
            nt = pr["recall_far_learned_vs_plug"]["nll"]
            lb = pr["lm_block_learned_vs_plug"]
            L.append(f"| {arm}@{plug} | {pt['diff_pp']:+.2f} | {pt['cluster_bootstrap_pooled_ci_pp']} | "
                     f"{pt['mcnemar_exact_p']:.4g} | {nt['mean_diff']:+.4f} | {nt['cluster_bootstrap_ci']} | "
                     f"{lb['mean_diff']:+.4f} |")
    L.append("")
    L.append("## Training gate diagnostics (every 50 steps; per-head eta at recall query positions)\n")
    for arm in GATE_ARMS:
        hist = res["arms"][arm]["gate_training_curve"]
        L.append(f"**{arm}** — {len(hist)} logged points\n")
        L.append("| step | loss | ntp | ep | gate_bce | nce | L0 eta_pos_q h0..h3 | L0 eta_neg_wb_q | L0 eta_neg_sh_q | L0 gate_b |")
        L.append("|---|---|---|---|---|---|---|---|---|---|")
        for h in hist:
            d0 = h["gate_diag"]["layers"].get("0", {})
            gb = (h.get("gate_params") or {}).get("L0.gate_b")
            L.append(f"| {h['step']} | {h['loss']:.4f} | {h['ce_ntp']:.4f} | {h['ce_ep']:.4f} | "
                     f"{h.get('gate_bce')} | {h.get('nce')} | "
                     f"{[round(x,4) for x in (d0.get('eta_pos_query_h') or [])]} | "
                     f"{[round(x,4) for x in (d0.get('eta_neg_wb_query_h') or [])]} | "
                     f"{[round(x,4) for x in (d0.get('eta_neg_sh_query_h') or [])]} | {gb} |")
        L.append("")
    L.append("Honest negative accepted; see `" + PROTOCOL + "` for the pre-registered protocol, "
             "constants and caveats.")
    return "\n".join(L) + "\n"


def layout_cmd():
    rows = []
    for arm in GATE_ARMS:
        rows.append({"arm": arm, "gate_lr_mult": GATE_LR_MULT[arm],
                     "aux_negatives": bool(GATE_ARM_SPECS[arm]["aux"]),
                     **analytic_gate_params(arm),
                     "flops_total": gate_flops_per_token(arm)["total"],
                     "gate_extra_flops": gate_flops_per_token(arm)["gate_extra"],
                     "base_flops_total": m2.flops_per_token(BASE_ARM)["total"]})
    return rows


# ============================================================ CLI
def main():
    ap = argparse.ArgumentParser(description="2L gate-feature / boosted-LR / negatives rerun")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("leakage")
    p = sub.add_parser("train")
    p.add_argument("--arm", required=True, choices=GATE_ARMS)
    p.add_argument("--budget", default=DEFAULT_BUDGET, choices=(FAST, FULL))
    p.add_argument("--resume", action="store_true")
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--max-seconds", type=float, default=None)
    p.add_argument("--log-every", type=int, default=None)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--tiny", action="store_true")
    p = sub.add_parser("val")
    p.add_argument("--arm", required=True, choices=GATE_ARMS)
    p.add_argument("--budget", default=DEFAULT_BUDGET, choices=(FAST, FULL))
    p.add_argument("--ckpt", default=None)
    p.add_argument("--force", action="store_true")
    p.add_argument("--device", default=None)
    p = sub.add_parser("eval")
    p.add_argument("--arm", required=True, choices=GATE_ARMS)
    p.add_argument("--budget", default=DEFAULT_BUDGET, choices=(FAST, FULL))
    p.add_argument("--plug", default=None)
    p.add_argument("--ckpt", default=None)
    p.add_argument("--force", action="store_true")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--device", default=None)
    p = sub.add_parser("summarize")
    p.add_argument("--budget", default=DEFAULT_BUDGET, choices=(FAST, FULL))
    p = sub.add_parser("smoke")
    p.add_argument("--steps", type=int, default=2)
    p.add_argument("--arm", default=None, choices=GATE_ARMS)
    p.add_argument("--device", default=None)
    sub.add_parser("layout")
    args = ap.parse_args()
    if args.cmd == "leakage":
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
    elif args.cmd == "layout":
        for r in layout_cmd():
            print(json.dumps(r))


if __name__ == "__main__":
    main()
