"""plastic_8k_arch.py — 8k plastic pilot extension: architecture-reform variants (card t_aba6bdfd).

Sits on top of the frozen parent pilot module `plastic_8k.py` (card t_b68d52d0): same 8k
tokenizer, corpus_v2 v2_8k train.bin windows/episodes, 280.0M-token schedule (68,359 x 4,096),
seed 20261224, frozen 8k development ruler, statistics convention, paired-stats helpers and
the EXACT same plastic block math (`plastic_8k.FastWeightLayer`, `dual_trace_read`,
`linear_memory`) and CortexLM backbone block (`train_cortex.Block`). The parent module is not
modified; parent arms p0/p0b/p1/p2 stay the comparators.

Three pre-registered structural variants (4 new runs), all held at the parent p1/p2 parameter
budget of 14,658,832 (+/-0.02 %; d_ff solved analytically per layout, see
`plastic_8k_arch_protocol.md`):

  V1  p1_hybrid_replace  bio      blocks 1 & 4: attention sublayer REPLACED by the bio
                                  fast-weight block (ln + w_q/w_k/w_v/w_o, unchanged math);
                                  blocks 0,2,3,5 unchanged attention; MLPs + residuals kept
                                  in all 6 blocks; d_ff 1792 (14,657,296 params)
  V2  p1_attn_min        bio      all 6 blocks: attention restricted to a local causal window
                                  W = 32 (identical params); bio fast-weight side-path after
                                  EVERY block (6 layers) is the only long-range channel;
                                  d_ff 1194 (14,658,864 params)
  V3  p2_hybrid_replace  generic  V1 layout/dims/params with the generic fast-weight block
      p2_attn_min        generic  V2 layout/dims/params with the generic fast-weight block

Subcommands
  train       --arm <arch arm> [--resume] [--max-steps N] [--max-seconds S] [--tiny]
  val         --arm <arch arm>
  eval        --arm <arch arm> [--plug gateoff|gate1|stateoff|randomwrite]
  summarize   stats vs parent p0/p0b/p1/p2 + generic ablations + plugs -> plastic_8k_arch_results
  smoke       2-step GPU smoke per arch arm (<= 3 min) -> runs/plastic_8k_arch/smoke/
  sanity      tiny-model loss-decrease + gate gradient-flow check per arch arm
  layout      print param / FLOPs-per-token table for all 8 arms (no model build)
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
import stats_conventions as sc  # noqa: E402
from train_cortex import Block as CortexBlock  # noqa: E402  exact 8k backbone block

# --------------------------------------------------------------------- constants
ARCH_CARD = "t_aba6bdfd"
_PARENT_CARD = "t_b68d52d0"

ARCH_ART = ROOT / "runs" / "plastic_8k_arch"
ARCH_EVALS = ARCH_ART / "evals"
ARCH_VAL = ARCH_ART / "val"
ARCH_SMOKE = ARCH_ART / "smoke"
PARENT_EVALS = p8.EVALS                      # runs/plastic_8k/evals (parent arms, read-only)
PARENT_VAL = p8.VAL_DIR
PARENT_SMOKE = p8.SMOKE_DIR
OUT_JSON = ROOT / "plastic_8k_arch_results.json"
OUT_MD = ROOT / "plastic_8k_arch_results.md"
CONFIG_MIRROR = ROOT / "configs" / "plastic_8k_arch.json"
ARCH_PROTOCOL_NAME = "plastic_8k_arch_protocol.md"

PARENT_ARMS = tuple(p8.ARMS)                  # ("p0", "p0b", "p1", "p2")
ALL_ARMS = PARENT_ARMS + ("p1_hybrid_replace", "p1_attn_min", "p2_hybrid_replace", "p2_attn_min")

# --- pre-registered reform layout constants (see plastic_8k_arch_protocol.md) ---
HYB_REPLACE_BLOCKS = (1, 4)                   # same placement as the parent p1 side-paths
HYB_D_FF = 1792                               # solved for the 14,658,832 param envelope
AMIN_WINDOW = 32                              # local causal attention window (tokens)
AMIN_D_FF = 1194                              # solved for the 14,658,832 param envelope
AMIN_PLASTIC_LAYERS = (0, 1, 2, 3, 4, 5)      # bio/gen fast-weight side-path after every block
PARAM_BUDGET = p8.P1_PARAMS_EXPECTED          # 14,658,832 (parent p1/p2 budget)

LAYOUT_HYB = "hybrid_replace"
LAYOUT_AMIN = "attn_min"
LAYOUTS = (LAYOUT_HYB, LAYOUT_AMIN)

ARCH_SPECS = {
    "p1_hybrid_replace": {
        "variant": "V1", "layout": LAYOUT_HYB, "kind": "bio", "d_ff": HYB_D_FF,
        "replace_blocks": list(HYB_REPLACE_BLOCKS), "window": 0, "plastic_layers": list(HYB_REPLACE_BLOCKS),
        "params": 14657296,
        "desc": "V1 bio: attention sublayer of blocks 1 & 4 replaced by the excitatory glutamatergic "
                "fast-weight block (4/6 blocks keep attention), MLPs+residuals kept, d_ff 1792",
    },
    "p1_attn_min": {
        "variant": "V2", "layout": LAYOUT_AMIN, "kind": "bio", "d_ff": AMIN_D_FF,
        "replace_blocks": [], "window": AMIN_WINDOW, "plastic_layers": list(AMIN_PLASTIC_LAYERS),
        "params": 14658864,
        "desc": "V2 bio: local-window-32 attention in all 6 blocks + bio fast-weight side-path after "
                "every block (only long-range channel), d_ff 1194",
    },
    "p2_hybrid_replace": {
        "variant": "V3", "layout": LAYOUT_HYB, "kind": "generic", "d_ff": HYB_D_FF,
        "replace_blocks": list(HYB_REPLACE_BLOCKS), "window": 0, "plastic_layers": list(HYB_REPLACE_BLOCKS),
        "params": 14657296,
        "desc": "V3 generic ablation of V1: same layout/dims/params, generic linear-attention fast-weight block",
    },
    "p2_attn_min": {
        "variant": "V3", "layout": LAYOUT_AMIN, "kind": "generic", "d_ff": AMIN_D_FF,
        "replace_blocks": [], "window": AMIN_WINDOW, "plastic_layers": list(AMIN_PLASTIC_LAYERS),
        "params": 14658864,
        "desc": "V3 generic ablation of V2: same layout/dims/params, generic linear-attention fast-weight block",
    },
}
ARCH_ARMS = ("p1_hybrid_replace", "p2_hybrid_replace", "p1_attn_min", "p2_attn_min")
BIO_ARMS = tuple(a for a in ARCH_ARMS if ARCH_SPECS[a]["kind"] == "bio")
GEN_ARMS = tuple(a for a in ARCH_ARMS if ARCH_SPECS[a]["kind"] == "generic")
COUNTERPART = {"p1_hybrid_replace": "p2_hybrid_replace", "p2_hybrid_replace": "p1_hybrid_replace",
               "p1_attn_min": "p2_attn_min", "p2_attn_min": "p1_attn_min"}

ARCH_PLUGS = {
    "p1_hybrid_replace": ("gateoff", "gate1", "stateoff", "randomwrite"),
    "p1_attn_min": ("gateoff", "gate1", "stateoff", "randomwrite"),
    "p2_hybrid_replace": ("stateoff", "randomwrite"),
    "p2_attn_min": ("stateoff", "randomwrite"),
}

# primary Holm family (m=4) on recall_far top-1: each bio reform arm vs the param-matched
# plain baseline p0b AND vs its own generic fast-weight counterpart.
PRIMARY_COMPARISONS = (
    ("p1_hybrid_replace", "p0b"),
    ("p1_hybrid_replace", "p2_hybrid_replace"),
    ("p1_attn_min", "p0b"),
    ("p1_attn_min", "p2_attn_min"),
)
# secondary descriptive recall_far comparisons per arch arm (Holm m=3: vs p0, p1, p2)
SECONDARY_OPPONENTS = ("p0", "p1", "p2")
HARM_FAMILIES = ("cloze_open", "cloze_mc", "recall_near")
N_BOOT = 4000                                  # bootstrap resamples (tests may lower)

TINY_CFG_ARCH = {
    "vocab_size": p8.VOCAB, "d_model": 64, "n_layers": 6, "n_heads": 2, "d_ff": 128, "ctx": p8.CTX,
    "dropout": 0.0, "plastic_heads": 2, "plastic_dk": 8, "plastic_dv": 8, "plastic_kwta": 4,
}


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha_or_none(path):
    p = Path(path)
    return p8.gs.sha256_file(p) if p.exists() else None


# ================================================================ layout helpers
def arm_layout(arm: str) -> dict:
    """Structural description of any arm (parent or arch): used for FLOPs and param budgets."""
    if arm in p8.ARM_SPECS:
        s = p8.ARM_SPECS[arm]
        kind = str(s["kind"])
        n_pl = len(s["plastic_layers"]) if kind != "none" else 0
        return {"d_model": p8.D_MODEL, "n_layers": p8.N_LAYERS, "n_heads": p8.N_HEADS, "vocab": p8.VOCAB,
                "d_ff": int(s["d_ff"]), "n_attn": p8.N_LAYERS, "window": 0, "n_plastic": n_pl,
                "kind": kind, "plastic_heads": p8.PLASTIC_H, "dk": p8.DK, "dv": p8.DV,
                "layout": "parent_sidepath" if n_pl else "plain", "replace_blocks": []}
    s = ARCH_SPECS[arm]
    base = {"d_model": p8.D_MODEL, "n_layers": p8.N_LAYERS, "n_heads": p8.N_HEADS, "vocab": p8.VOCAB,
            "d_ff": int(s["d_ff"]), "kind": str(s["kind"]), "plastic_heads": p8.PLASTIC_H,
            "dk": p8.DK, "dv": p8.DV, "layout": s["layout"], "replace_blocks": list(s["replace_blocks"])}
    if s["layout"] == LAYOUT_HYB:
        n_rep = len(s["replace_blocks"])
        base.update({"n_attn": p8.N_LAYERS - n_rep, "window": 0, "n_plastic": n_rep})
    else:
        base.update({"n_attn": p8.N_LAYERS, "window": int(s["window"]),
                     "n_plastic": len(s["plastic_layers"])})
    return base


def analytic_param_breakdown(arm: str) -> dict:
    """Closed-form parameter breakdown for any arm (asserted against built models in tests)."""
    L = arm_layout(arm)
    d, V, T, d_ff = L["d_model"], L["vocab"], p8.CTX, L["d_ff"]
    H, dk = L["plastic_heads"], L["dk"]
    emb = V * d + T * d + 2 * d                                   # tok_emb + pos_emb + ln_f
    attn = L["n_attn"] * (2 * d + 3 * d * d + d * d)              # ln1 + qkv + proj
    mlp = L["n_layers"] * (2 * d + 2 * d * d_ff)                  # ln2 + fc1 + fc2
    n_scal = 2 * H if L["kind"] != "none" else 0                  # gate_a/b or lam/step logits
    plastic = L["n_plastic"] * (2 * d + 4 * d * H * dk + n_scal) if L["n_plastic"] else 0
    return {"total": emb + attn + mlp + plastic, "embedding": emb, "attention": attn,
            "mlp": mlp, "plastic": plastic,
            "n_attn_layers": L["n_attn"], "n_plastic_layers": L["n_plastic"], "d_ff": d_ff,
            "window": L["window"], "layout": L["layout"]}


def flops_per_token(arm: str, T: int | None = None) -> dict:
    """Analytic FLOPs per token for a T-token chunk (matmuls: 2 x MACs; LN/softmax skipped).

    components (per token):
      lm_head     2 * V * d                     (tied embedding readout)
      attn        n_attn * [ 2*(3d^2) qkv + 2*(d^2) proj + 2*2*d*keys_eff ]   (scores + AV)
      mlp         n_layers * [ 2*(2*d*d_ff) ]
      plastic     n_plastic * [ 2*4*d*H*dk projections + H*(2*T*dk + n_tr*2*T*dv) chunk read
                                + n_tr*2*H*dk*dv carried-state read ]           (n_tr 2 bio / 1 generic)
      keys_eff    mean attended keys per query: (T+1)/2 full causal; local window W:
                  (W(W+1)/2 + (T-W)*W)/T
    """
    T = int(T or p8.CTX)
    L = arm_layout(arm)
    d, V, d_ff = L["d_model"], L["vocab"], L["d_ff"]
    H, dk, dv = L["plastic_heads"], L["dk"], L["dv"]
    W = min(int(L["window"]), T) if L["window"] else T
    keys_eff = (W * (W + 1) / 2.0 + (T - W) * W) / T if L["window"] else (T + 1) / 2.0
    head = 2 * V * d
    attn_proj = L["n_attn"] * (2 * (3 * d * d) + 2 * (d * d))
    attn_bilin = L["n_attn"] * (2 * 2 * d * keys_eff)
    mlp = L["n_layers"] * (2 * (2 * d * d_ff))
    n_tr = 2 if L["kind"] == "bio" else (1 if L["kind"] == "generic" else 0)
    pl_proj = L["n_plastic"] * (2 * 4 * d * H * dk) if n_tr else 0
    pl_read = L["n_plastic"] * (H * (2 * T * dk + n_tr * 2 * T * dv)) if n_tr else 0
    pl_state = L["n_plastic"] * (n_tr * 2 * H * dk * dv) if n_tr else 0
    total = head + attn_proj + attn_bilin + mlp + pl_proj + pl_read + pl_state
    return {"total": int(round(total)), "lm_head": int(round(head)),
            "attn_proj": int(round(attn_proj)), "attn_bilinear": int(round(attn_bilin)),
            "mlp": int(round(mlp)), "plastic_proj": int(round(pl_proj)),
            "plastic_read": int(round(pl_read)), "plastic_state": int(round(pl_state)),
            "keys_eff": round(float(keys_eff), 2), "T": T,
            "n_attn_layers": L["n_attn"], "n_plastic_layers": L["n_plastic"],
            "window": L["window"]}


# ================================================================== model parts
def _window_mask(T: int, window: int, device):
    """Additive causal local-window mask (T,T): 0 allowed (0 <= i-j < window), -inf else."""
    i = torch.arange(T, device=device).view(T, 1)
    j = torch.arange(T, device=device).view(1, T)
    allowed = (i >= j) & ((i - j) < int(window))
    m = torch.zeros((T, T), device=device, dtype=torch.float32)
    m = m.masked_fill(~allowed, float("-inf"))
    return m.view(1, 1, T, T)


class WindowedBlock(CortexBlock):
    """CortexBlock with identical parameters/init; only the attention mask changes (local window)."""

    def __init__(self, d, n_heads, d_ff, dropout=0.0, window=AMIN_WINDOW):
        super().__init__(d, n_heads, d_ff, dropout)
        self.window = int(window)

    def forward(self, x):
        B, T, C = x.shape
        h = self.ln1(x)
        q, k, v = self.qkv(h).split(C, dim=2)
        q = q.view(B, T, self.n_heads, self.hd).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.hd).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.hd).transpose(1, 2)
        if T <= 1 or self.window >= T:
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=_window_mask(T, self.window, x.device))
        a = a.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.drop(self.proj(a))
        h = self.ln2(x)
        x = x + self.drop(self.fc2(F.gelu(self.fc1(h))))
        return x


class HybridBlock(nn.Module):
    """CortexBlock whose attention sublayer is REPLACED by a fast-weight plastic block.

    Order is the CortexBlock order: plastic sublayer (its own LayerNorm + residual add, exact
    `plastic_8k.FastWeightLayer`) then MLP sublayer (ln2/fc1/fc2 kept from the skeleton).
    """

    is_hybrid = True

    def __init__(self, d, n_heads, d_ff, dropout, fw: p8.FastWeightLayer):
        super().__init__()
        self.d, self.n_heads, self.d_ff = int(d), int(n_heads), int(d_ff)
        self.ln2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, d_ff, bias=False)
        self.fc2 = nn.Linear(d_ff, d, bias=False)
        self.drop = nn.Dropout(dropout)
        self.fw = fw

    def forward(self, x, state=None, flags=None):
        with torch.autocast(device_type=x.device.type, enabled=False):
            xf = x.float() if x.dtype != torch.float32 else x
            xf, st, stats = self.fw(xf, state, flags)
        x = xf.to(x.dtype)
        h = self.ln2(x)
        x = x + self.drop(self.fc2(F.gelu(self.fc1(h))))
        return x, st, stats


class ArchLM(p8.PlasticLM):
    """8k CortexLM skeleton + architecture reform (card t_aba6bdfd).

    The skeleton is built first with the exact `plastic_8k.PlasticLM` (kind none) init stream
    (== `train_cortex.CortexLM` under the same seed); the reform is applied afterwards:
      * hybrid_replace: blocks in arch_replace_blocks lose their attention sublayer (ln1/qkv/
        proj) and get a `HybridBlock` (FastWeightLayer + the skeleton's ln2/fc1/fc2); the
        other blocks keep exact CortexBlock attention.
      * attn_min: every block is swapped for the identical-parameter `WindowedBlock` (causal
        window W) and a FastWeightLayer side-path is registered after every block.
    """

    def __init__(self, cfg):
        full_cfg = dict(cfg)
        layout = str(full_cfg.get("arch_layout", "none")).lower()
        kind = str(full_cfg.get("plastic_kind", "none")).lower()
        sk_cfg = dict(full_cfg)
        sk_cfg["plastic_kind"] = "none"
        sk_cfg["plastic_layers"] = []
        super().__init__(sk_cfg)
        self.cfg = full_cfg                       # PlasticLM stored the skeleton cfg; restore full
        self.layout = layout
        n = int(full_cfg["n_layers"]); d = int(full_cfg["d_model"]); nh = int(full_cfg["n_heads"])
        d_ff = int(full_cfg["d_ff"]); drop = float(full_cfg.get("dropout", 0.0))
        self.window = int(full_cfg.get("arch_window", 0))
        self.replace_blocks = tuple(int(i) for i in full_cfg.get("arch_replace_blocks", []))
        H = int(full_cfg.get("plastic_heads", p8.PLASTIC_H))
        dk = int(full_cfg.get("plastic_dk", p8.DK)); dv = int(full_cfg.get("plastic_dv", p8.DV))
        kw = int(full_cfg.get("plastic_kwta", p8.KWTA))
        o_std = 0.02 / math.sqrt(2 * n)
        if layout == LAYOUT_HYB:
            if kind not in ("bio", "generic"):
                raise ValueError(f"hybrid_replace needs a plastic kind, got {kind}")
            for bi in self.replace_blocks:
                if bi < 0 or bi >= n:
                    raise ValueError(f"replace block {bi} outside n_layers {n}")
                old = self.blocks[bi]
                fw = p8.FastWeightLayer(d, n_heads=H, dk=dk, dv=dv, mode=kind, kwta=kw, o_init_std=o_std)
                # fork_rng: the discarded random init of the temporary MLP linears must not
                # advance the RNG stream, so plastic layers init exactly as in plastic_8k.PlasticLM.
                with torch.random.fork_rng(devices=[]):
                    hb = HybridBlock(d, nh, d_ff, drop, fw)
                hb.ln2.load_state_dict(old.ln2.state_dict())
                hb.fc1.load_state_dict(old.fc1.state_dict())
                hb.fc2.load_state_dict(old.fc2.state_dict())
                self.blocks[bi] = hb
            self.kind = kind
            self.plastic_layers = tuple(self.replace_blocks)
        elif layout == LAYOUT_AMIN:
            if kind not in ("bio", "generic"):
                raise ValueError(f"attn_min needs a plastic kind, got {kind}")
            if self.window <= 0:
                raise ValueError("attn_min needs arch_window > 0")
            for bi in range(n):
                old = self.blocks[bi]
                with torch.random.fork_rng(devices=[]):
                    wb = WindowedBlock(d, nh, d_ff, drop, window=self.window)
                wb.load_state_dict(old.state_dict())
                self.blocks[bi] = wb
            self.kind = kind
            self.plastic_layers = tuple(int(i) for i in full_cfg.get("plastic_layers", AMIN_PLASTIC_LAYERS))
            for bi in self.plastic_layers:
                if bi < 0 or bi >= n:
                    raise ValueError(f"plastic layer {bi} outside n_layers {n}")
                self.plastic[str(bi)] = p8.FastWeightLayer(
                    d, n_heads=H, dk=dk, dv=dv, mode=kind, kwta=kw, o_init_std=o_std)
        else:
            raise ValueError(f"unknown arch_layout {layout!r}")

    def n_added_params(self) -> int:
        return int(sum(p.numel() for m in self.modules() if isinstance(m, p8.FastWeightLayer)
                       for p in m.parameters()))

    def forward_chunk(self, ids, state=None, flags=None):
        """One chunk ids (B,T<=ctx) -> logits, h, new_state, layer_stats (same contract as PlasticLM)."""
        B, T = ids.shape
        if T > self.ctx:
            ids = ids[:, -self.ctx:]
            T = self.ctx
        pos = torch.arange(T, device=ids.device)
        x = self.drop(self.tok_emb(ids) + self.pos_emb(pos)[None, :, :])
        new_state = {}
        layer_stats = {}
        for bi, blk in enumerate(self.blocks):
            key = str(bi)
            if getattr(blk, "is_hybrid", False):
                st = state.get(key) if state is not None else None
                x, st_new, stats = blk(x, st, flags)     # HybridBlock disables autocast for fw
                new_state[key] = st_new
                layer_stats[key] = stats
            else:
                x = blk(x)
                if key in self.plastic:
                    st = state.get(key) if state is not None else None
                    with torch.autocast(device_type=x.device.type, enabled=False):
                        x, st_new, stats = self.plastic[key](
                            x.float() if x.dtype != torch.float32 else x, st, flags)
                    new_state[key] = st_new
                    layer_stats[key] = stats
        h = self.ln_f(x)
        logits = self.head(h)
        return logits, h, new_state, layer_stats


def cfg_for_arch_arm(arm: str, tiny: bool = False, seed: int = p8.SEED) -> dict:
    if arm not in ARCH_SPECS:
        raise ValueError(f"unknown arch arm {arm}")
    spec = ARCH_SPECS[arm]
    if tiny:
        cfg = dict(TINY_CFG_ARCH)
    else:
        cfg = {"name": "plastic_8k_arch", "vocab_size": p8.VOCAB, "d_model": p8.D_MODEL,
               "n_layers": p8.N_LAYERS, "n_heads": p8.N_HEADS, "d_ff": int(spec["d_ff"]),
               "ctx": p8.CTX, "dropout": 0.0}
        cfg["plastic_heads"] = p8.PLASTIC_H
        cfg["plastic_dk"] = p8.DK
        cfg["plastic_dv"] = p8.DV
        cfg["plastic_kwta"] = p8.KWTA
    cfg["arm"] = arm
    cfg["arch_card"] = ARCH_CARD
    cfg["arch_variant"] = spec["variant"]
    cfg["arch_layout"] = spec["layout"]
    cfg["arch_replace_blocks"] = list(spec["replace_blocks"])
    cfg["arch_window"] = int(spec["window"])
    cfg["plastic_kind"] = spec["kind"]
    cfg["plastic_layers"] = (list(spec["plastic_layers"]) if spec["layout"] == LAYOUT_HYB
                             else list(AMIN_PLASTIC_LAYERS))
    cfg["seed"] = int(seed)
    return cfg


def build_arch_model(arm: str, tiny: bool = False, seed: int = p8.SEED, device=None):
    cfg = cfg_for_arch_arm(arm, tiny=tiny, seed=seed)
    p8.seed_all(seed)
    model = ArchLM(cfg)
    if device is not None:
        model = model.to(device)
    return model, cfg


def build_model_from_cfg(cfg: dict, device=None):
    """Reconstruct the exact arch model from a saved config (eval/val)."""
    model = ArchLM(cfg)
    if device is not None:
        model = model.to(device)
    return model


# ====================================================================== trainer
def arch_train_cmd(args):
    """From-scratch 280.0M-token training for one arch arm (same data/optim as parent)."""
    arm = args.arm
    if arm not in ARCH_SPECS:
        raise ValueError(arm)
    ARCH_ART.mkdir(parents=True, exist_ok=True)
    out_dir = Path(args.out_dir) if args.out_dir else (ARCH_ART / arm)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = p8.device_of(args.device)
    p8.seed_all(p8.SEED)
    win = p8.load_windows()
    eps = p8.load_episodes()
    mm = np.memmap(p8.TRAIN_BIN, dtype=np.uint16, mode="r")
    model, cfg = build_arch_model(arm, tiny=bool(args.tiny), seed=p8.SEED, device=device)
    if model.head.weight.data_ptr() != model.tok_emb.weight.data_ptr():
        raise RuntimeError("tied embedding/head weights expected")
    opt = torch.optim.AdamW(model.parameters(), lr=p8.LR, betas=(p8.BETA1, p8.BETA2), weight_decay=p8.WD)
    target_steps = int(args.max_steps) if args.max_steps else int(p8.STEPS)
    state = {"arm": arm, "step": 0, "target_steps": target_steps, "completed": False, "history": [],
             "train_seconds": 0.0, "tokens_seen": 0, "seed": p8.SEED, "tokens_per_step": p8.TOKENS_PER_STEP,
             "n_params": model.num_params(), "n_added_params": model.n_added_params(),
             "arch_card": ARCH_CARD, "arch_layout": cfg["arch_layout"],
             "from_scratch": True,
             "init": "random (seed_all(SEED) before ArchLM construction; skeleton == CortexLM init)"}
    ckpt_path = out_dir / "ckpt.pt"
    log_path = out_dir / "train_log.jsonl"
    if args.resume and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        if ck.get("opt") is not None:
            opt.load_state_dict(ck["opt"])
        state = ck["state"]
        print(f"[p8a-train] resumed {arm} step={state['step']}/{state['target_steps']}", flush=True)
    if model.head.weight.data_ptr() != model.tok_emb.weight.data_ptr():
        raise RuntimeError("tied weights broken after load_state_dict")
    (out_dir / "run_meta.json").write_text(json.dumps({
        "arm": arm, "config": cfg, "params": model.num_params(), "added_params": model.n_added_params(),
        "param_breakdown": analytic_param_breakdown(arm), "flops_per_token": flops_per_token(arm),
        "seed": p8.SEED, "steps": target_steps, "tokens_per_step": p8.TOKENS_PER_STEP,
        "tokens_total": target_steps * p8.TOKENS_PER_STEP, "lr": p8.LR, "warmup": p8.WARMUP, "wd": p8.WD,
        "episode_beta": p8.EP_BETA, "from_scratch": True, "device": str(device),
        "started": now_utc()}, indent=1), encoding="utf-8")
    print(f"[p8a-train] arm={arm} layout={cfg['arch_layout']} kind={cfg['plastic_kind']} "
          f"params={model.num_params()} added={model.n_added_params()} steps={state['target_steps']} "
          f"device={device} max_seconds={args.max_seconds} tiny={bool(args.tiny)}", flush=True)
    val_mm = np.memmap(p8.VAL_BIN, dtype=np.uint16, mode="r")
    val_starts = p8.val_starts_grid(len(val_mm))
    steps_data = win["steps_data"]
    t0 = time.time()
    run_t0 = t0
    log_every = int(args.log_every)
    val_every = int(args.val_every)
    while state["step"] < state["target_steps"]:
        if args.max_seconds and (time.time() - run_t0) >= float(args.max_seconds):
            break
        s = int(state["step"])
        lr = p8.lr_at_step(s) if not args.tiny else p8.LR
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            loss, info = p8.train_step_loss(model, mm, steps_data[s % len(steps_data)], eps, s, device)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), p8.GRAD_CLIP)
        opt.step()
        state["step"] = s + 1
        state["tokens_seen"] = int(state["step"]) * p8.TOKENS_PER_STEP
        if not math.isfinite(float(info["loss"])):
            (out_dir / "train.json").write_text(json.dumps({**state, "diverged_at": state["step"]}),
                                                encoding="utf-8")
            raise RuntimeError(f"non-finite loss at step {state['step']}")
        if state["step"] % log_every == 0 or state["step"] == 1 or state["step"] == state["target_steps"]:
            rec = {"step": state["step"], "lr": round(lr, 7), "elapsed_s": round(time.time() - t0, 1),
                   "tok_per_s": round(state["tokens_seen"] / max(time.time() - run_t0, 1e-6), 1), **info}
            state["history"].append(rec)
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[p8a-train] {arm} step={state['step']}/{state['target_steps']} loss={info['loss']:.4f} "
                  f"ntp={info['ce_ntp']:.4f} ep={info['ce_ep']:.4f} ({rec['elapsed_s']}s)", flush=True)
        if val_every > 0 and state["step"] % val_every == 0 and state["step"] < state["target_steps"]:
            ev = p8.eval_val_nll(model, val_mm, val_starts, device)
            rec = {"type": "val", "step": state["step"], **ev, "elapsed_s": round(time.time() - t0, 1)}
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[p8a-val] {arm} step={state['step']} val_nll={ev['val_nll']:.4f} "
                  f"top1={ev['val_top1']:.4f}", flush=True)
        if state["step"] % p8.CKPT_EVERY == 0 and state["step"] < state["target_steps"]:
            state["train_seconds"] = float(state.get("train_seconds", 0.0)) + (time.time() - t0)
            p8.save_ckpt(ckpt_path, model, opt, state)
            t0 = time.time()
            print(f"[p8a-train] saved resume checkpoint at step {state['step']}", flush=True)
    if state["step"] >= state["target_steps"]:
        state["completed"] = True
    state["train_seconds"] = float(state.get("train_seconds", 0.0)) + (time.time() - t0)
    p8.save_ckpt(ckpt_path, model, opt, state if not state["completed"] else {**state, "opt_saved": False})
    out = {
        "created_utc": now_utc(), "arch_card": ARCH_CARD, "arm": arm, "config": cfg,
        "completed": bool(state["completed"]), "step": int(state["step"]),
        "target_steps": int(state["target_steps"]), "tokens_seen": int(state["tokens_seen"]),
        "tokens_target": int(state["target_steps"]) * p8.TOKENS_PER_STEP,
        "train_seconds": round(float(state["train_seconds"]), 2),
        "tok_per_s": round(float(state["tokens_seen"]) / max(float(state["train_seconds"]), 1e-9), 1),
        "n_params": model.num_params(), "n_added_params": model.n_added_params(),
        "param_breakdown": analytic_param_breakdown(arm), "flops_per_token": flops_per_token(arm),
        "seed": p8.SEED, "lr": p8.LR, "warmup": p8.WARMUP, "episode_beta": p8.EP_BETA, "from_scratch": True,
        "history": state["history"], "ckpt_sha256": sha_or_none(ckpt_path),
        "train_bin_sha256": sha_or_none(p8.TRAIN_BIN), "windows_sha256": sha_or_none(p8.WINDOWS_PATH),
        "episodes_sha256": sha_or_none(p8.EPISODES_PATH),
    }
    (out_dir / "train.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[p8a-train] {arm} step={state['step']}/{state['target_steps']} completed={out['completed']} "
          f"tok/s={out['tok_per_s']} wrote {out_dir / 'train.json'}", flush=True)
    del model, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def arch_val_cmd(args):
    arm = args.arm
    ARCH_VAL.mkdir(parents=True, exist_ok=True)
    out_path = ARCH_VAL / f"val_{arm}.json"
    if out_path.exists() and not args.force:
        print(f"[p8a-val] exists, skipping {out_path}", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))
    ckpt_path = Path(args.ckpt) if getattr(args, "ckpt", None) else (ARCH_ART / arm / "ckpt.pt")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"missing checkpoint {ckpt_path}")
    device = p8.device_of(args.device)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not ck["state"].get("completed", False):
        raise RuntimeError(f"{arm} training not completed at step {ck['state'].get('step')}")
    model = build_model_from_cfg(ck["config"])
    model.load_state_dict(ck["model"])
    model = model.to(device).eval()
    val_mm = np.memmap(p8.VAL_BIN, dtype=np.uint16, mode="r")
    starts = p8.val_starts_grid(len(val_mm))
    t0 = time.time()
    ev = p8.eval_val_nll(model, val_mm, starts, device)
    bpt = float(json.loads(p8.CORPUS_META.read_text(encoding="utf-8")).get("bytes_per_token", 3.705))
    out = {"schema": "plastic_8k_arch_val_v1", "created_utc": now_utc(), "arch_card": ARCH_CARD, "arm": arm,
           "step": int(ck["state"].get("step", -1)), "checkpoint_sha256": sha_or_none(ckpt_path),
           "val_nll": round(ev["val_nll"], 6), "val_top1": round(ev["val_top1"], 5),
           "val_bpb": round(ev["val_nll"] / math.log(2) / bpt, 5), "n_tokens": ev["n_tokens"],
           "val_eval_batches": p8.VAL_EVAL_BATCHES, "val_batch": p8.VAL_BATCH, "val_ctx": p8.CTX,
           "val_bin_sha256": sha_or_none(p8.VAL_BIN), "elapsed_s": round(time.time() - t0, 1)}
    out_path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[p8a-val] {arm} val_nll={out['val_nll']:.5f} bpb={out['val_bpb']:.4f} ({out['elapsed_s']}s)",
          flush=True)
    return out


# ====================================================================== scoring
def eval_tag(arm, plug=None):
    return f"eval_{arm}" + (f"_plug_{plug}" if plug else "")


PLUG_DESCRIPTION = {
    "gateoff": "bio coincidence gate eta := 0 (no writes, state stays zero; hybrid blocks lose the plastic sublayer)",
    "gate1": "bio coincidence gate eta := 1 (writes always on; tag/slow as learned)",
    "stateoff": "streaming state reset to zero at every 256-token chunk boundary",
    "randomwrite": "learned gates, but v vectors permuted within each chunk (rw seed 777+chunk)",
}


def arch_eval_cmd(args):
    arm = args.arm
    if arm not in ARCH_SPECS:
        raise ValueError(arm)
    plug = args.plug
    if plug is not None and plug not in ARCH_PLUGS.get(arm, ()):
        raise ValueError(f"plug {plug} not registered for arch arm {arm}")
    ARCH_EVALS.mkdir(parents=True, exist_ok=True)
    out_path = ARCH_EVALS / f"{eval_tag(arm, plug)}.json"
    if out_path.exists() and not args.force:
        print(f"[p8a-eval] exists, skipping {out_path}", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))
    ckpt_path = Path(args.ckpt) if args.ckpt else (ARCH_ART / arm / "ckpt.pt")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"missing checkpoint {ckpt_path}")
    device = p8.device_of(args.device)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not ck["state"].get("completed", False):
        raise RuntimeError(f"{arm} training not completed at step {ck['state'].get('step')}")
    cfg = ck["config"]
    model = build_model_from_cfg(cfg)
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
        print(f"[p8a-eval] {arm}{'@' + plug if plug else ''} {fam}: {fams[fam]['summary']} "
              f"({fams[fam]['elapsed_s']}s)", flush=True)
    out = {
        "schema": "plastic_8k_arch_eval_v1", "created_utc": now_utc(), "arch_card": ARCH_CARD,
        "arm": arm, "plug": plug, "config": cfg, "layout": cfg.get("arch_layout"),
        "params": model.num_params(), "added_params": model.n_added_params(),
        "param_breakdown": analytic_param_breakdown(arm), "flops_per_token": flops_per_token(arm),
        "checkpoint": str(ckpt_path.relative_to(ROOT)).replace("\\", "/") if ckpt_path.is_relative_to(ROOT) else str(ckpt_path),
        "checkpoint_sha256": sha_or_none(ckpt_path),
        "train_step": int(ck["state"].get("step", -1)),
        "tasks_sha256": tsha, "dev_meta_schema": meta["schema"],
        "families": fams, "elapsed_s": round(time.time() - t0, 1),
        "device": str(device), "amp": not bool(args.no_amp) and device.type == "cuda",
        "plug_description": PLUG_DESCRIPTION.get(plug, "learned"),
    }
    out_path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[p8a-eval] wrote {out_path} ({out['elapsed_s']}s)", flush=True)
    return out


# ======================================================================= stats
def _fams_rows(ev, fam):
    return ev["families"][fam]["rows"]


def _lm_block_pair(rows_a, rows_b, bpt, n_boot=None, seed=1234):
    """Paired lm_block BPB difference (a - b): mean block diff, pooled diff, cluster block-bootstrap CI."""
    ct = p8.cont_pair_test(rows_a, rows_b, field="bpb", n_boot=int(n_boot or N_BOOT), seed=seed)
    ma = {r["id"]: r for r in rows_a}
    mb = {r["id"]: r for r in rows_b}
    ids = sorted(i for i in ma if i in mb)
    nt = sum(ma[i]["n_tokens"] for i in ids)
    pooled = sum(ma[i]["nll"] - mb[i]["nll"] for i in ids) / max(nt, 1)
    ci = ct["cluster_bootstrap_ci"]
    return {"bpb_diff_mean_block": ct["mean_diff"],
            "bpb_diff_pooled": round(pooled / math.log(2) / bpt, 6),
            "ci_block_bootstrap": ci, "n_blocks": ct["n"], "per_book": ct["per_book"],
            "harm": bool(ci[0] > 0), "gain": bool(ci[1] < 0)}


def _top1_pair(rows_a, rows_b):
    pt = sc.paired_primary_test(rows_a, rows_b, field="correct", cluster_key="book",
                                n_boot=int(N_BOOT), seed=1234)
    ct = p8.cont_pair_test(rows_a, rows_b, field="nll_per_token", n_boot=int(N_BOOT))
    return pt, ct


def _read_eval(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _smoke_rec(smoke_dir, arm):
    p = Path(smoke_dir) / f"smoke_{arm}.json"
    if not p.exists():
        return None
    s = json.loads(p.read_text(encoding="utf-8"))
    st = s.get("step_seconds") or []
    steady = float(np.median(st[1:])) if len(st) > 1 else (float(st[0]) if st else None)
    return {"steps": s.get("steps"), "step_seconds": st, "steady_step_s": round(steady, 3) if steady else None,
            "tokens_per_s": round(s["tokens_per_step"] / steady, 1) if steady else None,
            "peak_vram_mb": s.get("peak_vram_mb"), "losses": s.get("losses")}


def _train_first_last(arch_art, arm):
    p = Path(arch_art) / arm / "train.json"
    if not p.exists():
        return None
    tr = json.loads(p.read_text(encoding="utf-8"))
    hist = [h for h in tr.get("history", []) if "stats" in h]
    if not hist:
        return None
    keys = [k for k in hist[-1]["stats"] if any(t in k for t in ("gate_mean", "beta_mean", "lam_mean", "out_rms"))]
    return {"first": {k: hist[0]["stats"].get(k) for k in keys},
            "last": {k: hist[-1]["stats"].get(k) for k in keys},
            "n_logged": len(hist)}


def arch_summarize_cmd(args=None):
    """Paired stats for the 4 arch arms vs the parent comparators + generic ablations + plugs."""
    evs = {}
    for arm in PARENT_ARMS:
        p = PARENT_EVALS / f"eval_{arm}.json"
        if not p.exists():
            raise FileNotFoundError(f"missing parent eval {p}; train+eval the parent arms first "
                                    f"(rental runner does p0/p0b/p1/p2 before the arch arms)")
        evs[arm] = _read_eval(p)
    for arm in ARCH_ARMS:
        p = ARCH_EVALS / f"eval_{arm}.json"
        if not p.exists():
            raise FileNotFoundError(f"missing arch eval {p}")
        evs[arm] = _read_eval(p)
    plug_evs = {}
    for arm in ARCH_ARMS:
        for plug in ARCH_PLUGS.get(arm, ()):
            p = ARCH_EVALS / f"{eval_tag(arm, plug)}.json"
            if p.exists():
                plug_evs[(arm, plug)] = _read_eval(p)
    meta = json.loads(p8.DEV_META.read_text(encoding="utf-8"))
    bpt = float(meta["bytes_per_token"])
    res = {"schema": "plastic_8k_arch_results_v1", "created_utc": now_utc(), "card": ARCH_CARD,
           "parent_card": _PARENT_CARD, "seed": p8.SEED, "single_seed_pilot": True,
           "dev_tasks_sha256": meta["tasks_sha256"], "dev_meta_schema": meta["schema"],
           "protocol": ARCH_PROTOCOL_NAME, "parent_protocol": "plastic_8k_protocol.md",
           "param_budget": PARAM_BUDGET, "arms": {}}
    for arm in ALL_ARMS:
        ev = evs[arm]
        vp = (ARCH_VAL / f"val_{arm}.json") if arm in ARCH_ARMS else (PARENT_VAL / f"val_{arm}.json")
        is_arch = arm in ARCH_ARMS
        res["arms"][arm] = {
            "group": "arch" if is_arch else "parent",
            "config": ev.get("config"), "params": ev.get("params"), "added_params": ev.get("added_params"),
            "param_breakdown": analytic_param_breakdown(arm), "flops_per_token": flops_per_token(arm),
            "checkpoint_sha256": ev.get("checkpoint_sha256"),
            "train_summary": {"train_step": ev.get("train_step")},
            "val": (json.loads(vp.read_text(encoding="utf-8")) if vp.exists() else None),
            "smoke": _smoke_rec(ARCH_SMOKE if is_arch else PARENT_SMOKE, arm),
            "train_stats_first_last": (_train_first_last(ARCH_ART, arm) if is_arch else None),
            "summaries": {fam: ev["families"][fam]["summary"] for fam in p8.FAMILIES},
        }

    # ---- primary endpoint: recall_far top-1, Holm m=4
    prim = {}
    for a, b in PRIMARY_COMPARISONS:
        pt, ct = _top1_pair(_fams_rows(evs[a], p8.PRIMARY_FAMILY), _fams_rows(evs[b], p8.PRIMARY_FAMILY))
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

    # ---- secondary recall_far comparisons per arch arm vs p0/p1/p2 (Holm m=3, descriptive)
    sec = {}
    for arm in ARCH_ARMS:
        sec[arm] = {}
        raw = []
        for b in SECONDARY_OPPONENTS:
            pt, ct = _top1_pair(_fams_rows(evs[arm], p8.PRIMARY_FAMILY), _fams_rows(evs[b], p8.PRIMARY_FAMILY))
            sec[arm][f"vs_{b}"] = {"top1": pt, "nll": ct}
            raw.append(pt["mcnemar_exact_p"])
        for (b, p_adj) in zip(SECONDARY_OPPONENTS, sc.holm(raw)):
            rec = sec[arm][f"vs_{b}"]
            pt = rec["top1"]
            ci_cl = pt["cluster_bootstrap_pooled_ci_pp"]
            ci_task = pt["task_bootstrap_ci_pp"]
            improving = pt["diff_pp"] > 0
            ci_cl_excl = (ci_cl[0] > 0) if improving else (ci_cl[1] < 0)
            ci_task_excl = (ci_task[0] > 0) if improving else (ci_task[1] < 0)
            rec["holm_adjusted_p"] = round(float(p_adj), 6)
            rec["cleared_gain"] = bool(improving and ci_cl_excl and ci_task_excl and p_adj < 0.05)
            rec["direction"] = "gain" if improving else ("loss" if pt["diff_pp"] < 0 else "tie")
    res["secondary_recall_far"] = {"comparisons": sec, "holm_m": len(SECONDARY_OPPONENTS)}

    # ---- other families: arch arms vs p0b (gating comparator) and vs p0 (parent baseline)
    others = {}
    for fam in ("cloze_open", "cloze_mc", "recall_near", "lm_block"):
        famrec = {}
        for comp in ("p0b", "p0"):
            comprec = {}
            ps = []
            for arm in ARCH_ARMS:
                if fam == "lm_block":
                    r = _lm_block_pair(_fams_rows(evs[arm], fam), _fams_rows(evs[comp], fam), bpt)
                    comprec[arm] = {"vs": comp, **r}
                    ps.append(1.0)
                else:
                    pt, ct = _top1_pair(_fams_rows(evs[arm], fam), _fams_rows(evs[comp], fam))
                    ci = pt["cluster_bootstrap_pooled_ci_pp"]
                    comprec[arm] = {"vs": comp, "top1": pt, "nll": ct,
                                    "harm_top1_ci": bool(ci[1] < 0), "gain_top1_ci": bool(ci[0] > 0)}
                    ps.append(pt["mcnemar_exact_p"])
            if fam != "lm_block":
                adjs = sc.holm(ps)
                for arm, pa in zip(ARCH_ARMS, adjs):
                    comprec[arm]["holm_mcnemar_p"] = round(float(pa), 6)
                    ci = comprec[arm]["top1"]["cluster_bootstrap_pooled_ci_pp"]
                    comprec[arm]["harm"] = bool(ci[1] < 0 and pa < 0.05)
                    comprec[arm]["gain"] = bool(ci[0] > 0 and pa < 0.05)
            else:
                for arm in ARCH_ARMS:
                    comprec[arm]["harm"] = bool(comprec[arm]["harm"])
                    comprec[arm]["gain"] = bool(comprec[arm]["gain"])
            famrec[f"vs_{comp}"] = comprec
        others[fam] = famrec
    res["other_families_vs_p0b_and_p0"] = others

    # ---- MDE at observed rates
    mde_obs = {}
    for base in ("p0b", "p0"):
        mde_obs[base] = {}
        for fam in ("cloze_open", "cloze_mc", "recall_far", "recall_near"):
            sm = evs[base]["families"][fam]["summary"]
            p = sm.get("acc", 0.0)
            mde_obs[base][fam] = {"acc": p, "n": sm["n"], "mde_pp": sc.mde_pp(p, sm["n"])}
    res["mde_observed"] = mde_obs

    # ---- plug-in controls (arch arms)
    plugs_out = {}
    for (arm, plug), pev in plug_evs.items():
        key = f"{arm}@{plug}"
        rec = {"summaries": {fam: pev["families"][fam]["summary"] for fam in p8.FAMILIES}}
        for fam in ("recall_far", "cloze_open", "cloze_mc", "recall_near"):
            pt, ct = _top1_pair(_fams_rows(evs[arm], fam), _fams_rows(pev, fam))
            rec[f"{fam}_learned_vs_plug"] = {"top1": pt, "nll": ct}
        rec["lm_block_learned_vs_plug"] = p8.cont_pair_test(
            _fams_rows(evs[arm], "lm_block"), _fams_rows(pev, "lm_block"), field="bpb", n_boot=int(N_BOOT))
        plugs_out[key] = rec
    res["plugs"] = plugs_out

    # ---- bars / verdict (pre-registered)
    bars = {"primary_family": p8.PRIMARY_FAMILY, "per_arm": {}}
    for arm in BIO_ARMS:
        g = COUNTERPART[arm]
        c_vs_p0b = prim[f"{arm}_vs_p0b"]
        c_vs_gen = prim[f"{arm}_vs_{g}"]
        st = "stateoff"
        go = "gateoff"
        mech = {}
        for plug in (go, st):
            if (arm, plug) in plug_evs:
                pr = res["plugs"][f"{arm}@{plug}"]
                pt = pr[f"{p8.PRIMARY_FAMILY}_learned_vs_plug"]["top1"]
                nt = pr[f"{p8.PRIMARY_FAMILY}_learned_vs_plug"]["nll"]
                mech[plug] = {"top1_diff_pp": pt["diff_pp"], "top1_cluster_ci": pt["cluster_bootstrap_pooled_ci_pp"],
                              "mcnemar_p": pt["mcnemar_exact_p"],
                              "nll_diff": nt["mean_diff"], "nll_cluster_ci": nt["cluster_bootstrap_ci"],
                              "top1_ci_gain": bool(pt["cluster_bootstrap_pooled_ci_pp"][0] > 0),
                              "nll_ci_gain": bool(nt["cluster_bootstrap_ci"][1] < 0)}
        mech_ok = bool(len(mech) == 2 and all(v["top1_ci_gain"] or v["nll_ci_gain"] for v in mech.values()))
        harm_fams = [fam for fam in HARM_FAMILIES if others[fam]["vs_p0b"][arm].get("harm", False)]
        lm_harm = bool(others["lm_block"]["vs_p0b"][arm]["ci_block_bootstrap"][0] > 0.0)
        no_harm = bool(not harm_fams and not lm_harm)
        clears = bool(c_vs_p0b["cleared_gain"] and c_vs_gen["cleared_gain"] and no_harm and mech_ok)
        bars["per_arm"][arm] = {
            "generic_counterpart": g,
            "vs_p0b_top1_cleared": bool(c_vs_p0b["cleared_gain"]),
            "vs_generic_top1_cleared": bool(c_vs_gen["cleared_gain"]),
            "vs_p0b_nll_gain_ci": bool(c_vs_p0b["nll"]["mean_diff"] < 0 and c_vs_p0b["nll"]["cluster_bootstrap_ci"][1] < 0),
            "vs_generic_nll_gain_ci": bool(c_vs_gen["nll"]["mean_diff"] < 0 and c_vs_gen["nll"]["cluster_bootstrap_ci"][1] < 0),
            "no_harm": no_harm, "harm_families": harm_fams + (["lm_block"] if lm_harm else []),
            "mechanism": mech, "mechanism_ok": mech_ok,
            "clears_bar": clears,
        }
    positives = [a for a in BIO_ARMS if bars["per_arm"][a]["clears_bar"]]
    harms = [a for a in BIO_ARMS if not bars["per_arm"][a]["no_harm"]]
    if positives:
        verdict = "ARCH_POSITIVE_PENDING_REPLICATION"
    elif harms:
        verdict = "HARM"
    else:
        verdict = "NULL"
    bars["verdict"] = verdict
    bars["positive_arms"] = positives
    bars["harm_arms"] = harms
    bars["verdict_note"] = ("single-seed pilot (seed 20261224): a positive must replicate at seed 20261225 "
                            "with this frozen protocol/code before any claim or scale-up; honest negative accepted")
    res["bars"] = bars

    OUT_JSON.write_text(json.dumps(res, indent=1), encoding="utf-8")
    OUT_MD.write_text(render_results_md(res, evs, meta), encoding="utf-8")
    print(f"[p8a-sum] verdict={verdict} positives={positives} harms={harms} "
          f"p1_hybrid_replace vs p0b={prim['p1_hybrid_replace_vs_p0b']['top1']['diff_pp']}pp "
          f"p1_attn_min vs p0b={prim['p1_attn_min_vs_p0b']['top1']['diff_pp']}pp wrote {OUT_JSON.name}",
          flush=True)
    return res


def render_results_md(res, evs, meta):
    L = []
    L.append(f"# Plastic 8k architecture-reform results (card {ARCH_CARD})\n")
    L.append(f"_created {res['created_utc']} · single seed {res['seed']} · 8k development ruler "
             f"({meta['n_tasks']} tasks, sha `{meta['tasks_sha256'][:16]}`) — NOT the frozen 16k suite_\n")
    L.append("## Verdict\n")
    b = res["bars"]
    L.append(f"- verdict: **{b['verdict']}** — {b['verdict_note']}")
    L.append(f"- positive arms: {b['positive_arms']}; harm arms: {b['harm_arms']}")
    for arm, ba in b["per_arm"].items():
        L.append(f"- `{arm}`: vs_p0b_top1={ba['vs_p0b_top1_cleared']}, "
                 f"vs_generic({ba['generic_counterpart']})_top1={ba['vs_generic_top1_cleared']}, "
                 f"no_harm={ba['no_harm']}, mechanism_ok={ba['mechanism_ok']}, clears_bar={ba['clears_bar']}")
    L.append("\n## Arm summaries\n")
    L.append("| arm | group | params | FLOPs/tok | attn layers | plastic layers | d_ff | tokens/s (smoke) | VRAM MB | "
             "cloze_open | cloze_mc | recall_far | recall_near | lm_block BPB | val NLL |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for arm in ALL_ARMS:
        r = res["arms"][arm]
        s = r["summaries"]
        v = r["val"]
        sm = r["smoke"] or {}
        pb = r["param_breakdown"]
        L.append(f"| {arm} | {r['group']} | {r['params']:,} | {r['flops_per_token']['total']/1e6:.2f}M | "
                 f"{pb['n_attn_layers']}{' (win ' + str(pb['window']) + ')' if pb['window'] else ''} | "
                 f"{pb['n_plastic_layers']} | {pb['d_ff']} | {sm.get('tokens_per_s', 'n/a')} | "
                 f"{sm.get('peak_vram_mb', 'n/a')} | "
                 f"{s['cloze_open']['correct']}/{s['cloze_open']['n']} | {s['cloze_mc']['correct']}/{s['cloze_mc']['n']} | "
                 f"{s['recall_far']['correct']}/{s['recall_far']['n']} | {s['recall_near']['correct']}/{s['recall_near']['n']} | "
                 f"{s['lm_block']['bpb']:.4f} | {('%.4f' % v['val_nll']) if v else 'n/a'} |")
    L.append("\n## Primary endpoint on `recall_far` (top-1, Holm m=4)\n")
    L.append("| comparison | a | b | diff pp | cluster CI pp | task CI pp | McNemar p | Holm p | cleared gain | NLL diff | NLL cluster CI |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for a, bb in PRIMARY_COMPARISONS:
        r = res["primary_recall_far"]["comparisons"][f"{a}_vs_{bb}"]
        pt, nt = r["top1"], r["nll"]
        L.append(f"| {a} vs {bb} | {pt['a_acc']*100:.1f}% | {pt['b_acc']*100:.1f}% | {pt['diff_pp']:+.2f} | "
                 f"{pt['cluster_bootstrap_pooled_ci_pp']} | {pt['task_bootstrap_ci_pp']} | "
                 f"{pt['mcnemar_exact_p']:.4g} | {r['holm_adjusted_p']:.4g} | {r['cleared_gain']} | "
                 f"{nt['mean_diff']:+.4f} | {nt['cluster_bootstrap_ci']} |")
    L.append("\n## Secondary `recall_far` comparisons (descriptive, Holm m=3 per arm)\n")
    L.append("| arm | vs | diff pp | cluster CI pp | task CI pp | McNemar p | Holm p | cleared gain |")
    L.append("|---|---|---|---|---|---|---|---|")
    for arm in ARCH_ARMS:
        for b2 in SECONDARY_OPPONENTS:
            r = res["secondary_recall_far"]["comparisons"][arm][f"vs_{b2}"]
            pt = r["top1"]
            L.append(f"| {arm} | {b2} | {pt['diff_pp']:+.2f} | {pt['cluster_bootstrap_pooled_ci_pp']} | "
                     f"{pt['task_bootstrap_ci_pp']} | {pt['mcnemar_exact_p']:.4g} | {r['holm_adjusted_p']:.4g} | "
                     f"{r['cleared_gain']} |")
    L.append("\n## Other families (arch arms vs p0b; gating comparator for no-harm)\n")
    L.append("| family | arm | diff pp | cluster CI pp | Holm p | harm |")
    L.append("|---|---|---|---|---|---|")
    for fam in HARM_FAMILIES:
        for arm in ARCH_ARMS:
            r = res["other_families_vs_p0b_and_p0"][fam]["vs_p0b"][arm]
            pt = r["top1"]
            L.append(f"| {fam} | {arm} | {pt['diff_pp']:+.2f} | {pt['cluster_bootstrap_pooled_ci_pp']} | "
                     f"{r.get('holm_mcnemar_p')} | {r.get('harm')} |")
    for arm in ARCH_ARMS:
        r = res["other_families_vs_p0b_and_p0"]["lm_block"]["vs_p0b"][arm]
        L.append(f"| lm_block BPB | {arm} | — | {r['ci_block_bootstrap']} | — | {r['harm']} |")
    if res.get("plugs"):
        L.append("\n## Plug-in controls (learned minus plug; positive diff pp = learned better)\n")
        L.append("| arm@plug | recall_far diff pp | cluster CI | lm_block BPB diff (learned-plug) | CI |")
        L.append("|---|---|---|---|---|")
        for key, pr in res["plugs"].items():
            pt = pr[f"{p8.PRIMARY_FAMILY}_learned_vs_plug"]["top1"]
            lb = pr["lm_block_learned_vs_plug"]
            L.append(f"| {key} | {pt['diff_pp']:+.2f} | {pt['cluster_bootstrap_pooled_ci_pp']} | "
                     f"{lb['mean_diff']:+.4f} | {lb['cluster_bootstrap_ci']} |")
    L.append("\n## MDE at observed rates\n")
    for base, md in res["mde_observed"].items():
        for fam, r in md.items():
            L.append(f"- {base} {fam}: acc {r['acc']:.3f} (n={r['n']}), MDE ~{r['mde_pp']} pp")
    L.append("\nHonest negative accepted; see `plastic_8k_arch_protocol.md` for pre-registered bars and caveats.")
    return "\n".join(L) + "\n"


# ================================================================= smoke / sanity
def arch_smoke_cmd(args):
    ARCH_SMOKE.mkdir(parents=True, exist_ok=True)
    win = p8.load_windows()
    eps = p8.load_episodes()
    mm = np.memmap(p8.TRAIN_BIN, dtype=np.uint16, mode="r")
    device = p8.device_of(args.device)
    out = {}
    arms = ARCH_ARMS if not getattr(args, "arm", None) else (args.arm,)
    for arm in arms:
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        p8.seed_all(p8.SEED)
        model, cfg = build_arch_model(arm, tiny=False, seed=p8.SEED, device=device)
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=p8.LR, betas=(p8.BETA1, p8.BETA2), weight_decay=p8.WD)
        peak_mb = 0.0
        step_times = []
        losses = []
        grad_stat = {}
        info = {}
        for s in range(int(args.steps)):
            ts = time.time()
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss, info = p8.train_step_loss(model, mm, win["steps_data"][s], eps, s, device)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), p8.GRAD_CLIP)
            opt.step()
            if device.type == "cuda":
                peak_mb = max(peak_mb, torch.cuda.max_memory_allocated() / 1e6)
            step_times.append(time.time() - ts)
            losses.append(float(info["loss"]))
            if s == 0:
                grad_stat = {"grad_norm_total": float(gn)}
                for name, prm in model.named_parameters():
                    if prm.grad is not None and any(key in name for key in
                                                     ("gate_a", "gate_b", "lam_logit", "step_logit",
                                                      "w_q", "w_k", "w_v", "w_o")):
                        grad_stat[name] = float(prm.grad.abs().max()) if prm.grad.abs().max() > 0 else 0.0
            if float(info["loss"]) > 1e6 or not math.isfinite(float(info["loss"])):
                raise RuntimeError(f"non-finite loss in smoke {arm}")
        steady = float(np.median(step_times[1:])) if len(step_times) > 1 else float(step_times[0])
        rec = {"schema": "plastic_8k_arch_smoke_v1", "created_utc": now_utc(), "arch_card": ARCH_CARD,
               "arm": arm, "config": cfg, "params": model.num_params(), "added_params": model.n_added_params(),
               "param_breakdown": analytic_param_breakdown(arm), "flops_per_token": flops_per_token(arm),
               "device": str(device),
               "cuda_device": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
               "steps": int(args.steps), "losses": [round(x, 5) for x in losses],
               "step_seconds": [round(x, 3) for x in step_times],
               "steady_step_s": round(steady, 3),
               "tokens_per_s": round(p8.TOKENS_PER_STEP / steady, 1),
               "peak_vram_mb": round(peak_mb, 1), "elapsed_s": round(time.time() - t0, 2),
               "first_step_stats": info.get("stats", {}), "grad_stats_step0": grad_stat,
               "from_scratch": True, "loaded_existing_checkpoint": False,
               "tokens_per_step": p8.TOKENS_PER_STEP}
        (ARCH_SMOKE / f"smoke_{arm}.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
        out[arm] = rec
        print(f"[p8a-smoke] {arm} params={rec['params']} losses={rec['losses']} "
              f"step_s={rec['step_seconds']} steady={rec['steady_step_s']}s "
              f"tok/s={rec['tokens_per_s']} peak_vram={rec['peak_vram_mb']}MB flops/tok="
              f"{rec['flops_per_token']['total']/1e6:.2f}M ({rec['elapsed_s']}s)", flush=True)
        del model, opt
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return out


def arch_sanity_cmd(args):
    """Tiny-model sanity for every arch arm: loss decreases + plastic gate/scale gradients flow."""
    ARCH_ART.mkdir(parents=True, exist_ok=True)
    device = p8.device_of(args.device)
    rng = np.random.default_rng(1234)
    base = rng.integers(0, p8.VOCAB, size=1024, dtype=np.int64)
    seq = np.concatenate([base, base]).astype(np.int64)
    out = {}
    for arm in ARCH_ARMS:
        p8.seed_all(p8.SEED)
        model, cfg = build_arch_model(arm, tiny=True, seed=p8.SEED, device=device)
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(p8.BETA1, p8.BETA2), weight_decay=0.0)
        losses = []
        gate_grads = {}
        lstats = {}
        for step in range(int(args.steps)):
            a = (step * 37) % (len(seq) - cfg["ctx"] - 1)
            x = torch.from_numpy(seq[a:a + cfg["ctx"]]).unsqueeze(0).to(device)
            y = torch.from_numpy(seq[a + 1:a + cfg["ctx"] + 1]).unsqueeze(0).to(device)
            opt.zero_grad(set_to_none=True)
            logits, _h, st, lstats = model.forward_chunk(x)
            loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1))
            loss.backward()
            if step == 0:
                for name, prm in model.named_parameters():
                    if prm.grad is not None and any(k in name for k in ("gate_a", "gate_b", "lam_logit", "step_logit")):
                        gate_grads[name] = float(prm.grad.abs().max())
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.detach()))
        rec = {"schema": "plastic_8k_arch_sanity_v1", "created_utc": now_utc(), "arch_card": ARCH_CARD,
               "arm": arm, "tiny_cfg": cfg, "params": model.num_params(), "added_params": model.n_added_params(),
               "steps": int(args.steps), "loss_start": round(losses[0], 5), "loss_end": round(losses[-1], 5),
               "loss_min": round(min(losses), 5),
               "losses": [round(x, 5) for x in losses[:5]] + ["..."] + [round(x, 5) for x in losses[-3:]],
               "decreased": bool(losses[-1] < losses[0]), "gate_grads_step0": gate_grads,
               "final_stats": lstats, "device": str(device)}
        if not gate_grads:
            raise RuntimeError(f"no gate/scale gradients found for {arm}")
        for name, g in gate_grads.items():
            if g <= 0:
                raise RuntimeError(f"zero gate gradient for {arm} {name}")
        if not rec["decreased"]:
            raise RuntimeError(f"tiny sanity loss did not decrease for {arm}: {losses[0]} -> {losses[-1]}")
        out[arm] = rec
        print(f"[p8a-sanity] {arm} loss {rec['loss_start']} -> {rec['loss_end']} "
              f"gate_grads={ {k: round(v, 6) for k, v in gate_grads.items()} }", flush=True)
        del model, opt
    (ARCH_ART / "sanity.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def layout_table():
    rows = []
    for arm in ALL_ARMS:
        pb = analytic_param_breakdown(arm)
        fl = flops_per_token(arm)
        rows.append({"arm": arm, **pb, "flops_total": fl["total"], "flops_attn_bilinear": fl["attn_bilinear"],
                     "flops_plastic_read": fl["plastic_read"], "keys_eff": fl["keys_eff"]})
    return rows


# ==================================================================== CLI
def main():
    ap = argparse.ArgumentParser(description="8k plastic pilot architecture-reform extension")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("train")
    p.add_argument("--arm", required=True, choices=ARCH_ARMS)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--max-seconds", type=float, default=None)
    p.add_argument("--log-every", type=int, default=p8.LOG_EVERY_DEFAULT)
    p.add_argument("--val-every", type=int, default=p8.VAL_EVERY_DEFAULT)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--tiny", action="store_true")
    p = sub.add_parser("val")
    p.add_argument("--arm", required=True, choices=ARCH_ARMS)
    p.add_argument("--ckpt", default=None)
    p.add_argument("--force", action="store_true")
    p.add_argument("--device", default=None)
    p = sub.add_parser("eval")
    p.add_argument("--arm", required=True, choices=ARCH_ARMS)
    p.add_argument("--plug", default=None)
    p.add_argument("--ckpt", default=None)
    p.add_argument("--force", action="store_true")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--device", default=None)
    sub.add_parser("summarize")
    p = sub.add_parser("smoke")
    p.add_argument("--steps", type=int, default=2)
    p.add_argument("--arm", default=None, choices=ARCH_ARMS)
    p.add_argument("--device", default=None)
    p = sub.add_parser("sanity")
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--device", default=None)
    sub.add_parser("layout")
    args = ap.parse_args()
    if args.cmd == "train":
        arch_train_cmd(args)
    elif args.cmd == "val":
        arch_val_cmd(args)
    elif args.cmd == "eval":
        arch_eval_cmd(args)
    elif args.cmd == "summarize":
        arch_summarize_cmd(args)
    elif args.cmd == "smoke":
        arch_smoke_cmd(args)
    elif args.cmd == "sanity":
        arch_sanity_cmd(args)
    elif args.cmd == "layout":
        for r in layout_table():
            print(json.dumps(r))


if __name__ == "__main__":
    main()
