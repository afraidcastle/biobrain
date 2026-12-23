"""plastic_8k_2l.py — 2-layer minimal-cortex 8k plastic pilot (card t_247094ac).

A cheap *minimal-cortex* iteration harness built on the frozen parent pilot module
`plastic_8k.py` (card t_b68d52d0): the 8k backbone shrunk to **2 transformer blocks**
(d_model 384, 6 heads, ctx 256, vocab 8192, learned abs positions, tied embeddings) so the
integrated plastic mechanism can be prototyped, wired and smoke-trained quickly and with
fewer attention shortcuts. It is a **mechanism / iteration harness, NOT evidence about
scaling** — absolute numbers must not be compared with the 6-layer 280M-token runs.

Two pre-registered structural layouts (<= 3 total) with identical 2-block skeleton:

  fill     plastic side-path AFTER BOTH blocks: attn -> plastic -> attn -> plastic
           (exact parent `plastic_8k.FastWeightLayer`, unchanged math)
  replace  block 1's attention sublayer REPLACED by the plastic block (attn -> plastic in
           the second block; MLPs + residuals kept in both blocks)

Arms (same data / 8k tokenizer / seed 20261224 / data order; identical budget per budget):

  arm             layout   kind     d_ff  plastic  params     added
  2l-p0           plain    none     1536  0        6,786,816  0
  2l-p0b          plain    none     2049  0        7,574,784  0        (param-matched plain)
  2l-p1           fill     bio      1536  2        7,574,800  787,984  (PRIMARY arm)
  2l-p2           fill     generic  1536  2        7,574,800  787,984
  2l-p1-replace   replace  bio      1536  1        6,590,216  393,992  (<= 2l-p0 params)
  2l-p2-replace   replace  generic  1536  1        6,590,216  393,992

Budgets (pre-registered; `--budget {fast,full}`):
  fast  (DEFAULT)  300 steps x 4,096 = 1,228,800 tokens — ~2 min train per arm on the local
                   4 GB RTX 3050 (slowest arm 2l-p1 measured ~0.334 s/step), warmup 30.
                   Labelled **plumbing / mechanism smoke pilot only — NOT semantic evidence**.
  full             34,179 steps x 4,096 = 139,997,184 tokens (~140M; 18.5 tok/param at
                   7.57M, 20.6 tok/param at 2l-p0), warmup 500, cosine to 5e-5.

Training data: the frozen parent deterministic prefix (`runs/gs8k_dev/windows.json` NTP
windows + `episodes.npz` **literal** masked-recall plan; 100% literal, no paraphrase/abstract
mixture — the parent mixture is reused verbatim and no frozen v1/v2 book/task/template is
touched). Same loss `CE_ntp + 1.0 * CE_episodes`, AdamW lr 5e-4 / wd 0.1 / betas (0.9, 0.95)
/ grad clip 1.0, bf16 autocast, fp32 plastic math. Ruler: frozen 8k development ruler v1
(696 tasks, sha 013f9f75…), primary `recall_far`, no-harm `recall_near` / `cloze_open` /
`cloze_mc` / `lm_block`.

Subcommands
  leakage    16-token shingle audit of both budget prefixes vs the 29 dev books (expect 0)
  train      --arm <arm> [--budget fast|full] [--resume] [--max-steps N] [--max-seconds S]
  val        --arm <arm> [--budget ...]   trainer-val NLL/BPB on v2_8k/val.bin
  eval       --arm <arm> [--budget ...] [--plug gateoff|gate1|stateoff|randomwrite]
  summarize  --budget ...  paired stats, 2L bars, gate/openness diagnostics -> results json/md
  smoke      4-step GPU smoke per arm (<= 3 min) -> runs/plastic_8k_2l/smoke/
  sanity     tiny 2-layer loss-decrease + gate gradient-flow check -> runs/plastic_8k_2l/sanity.json
  layout     print analytic param / FLOPs-per-token table (no model build)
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

# --------------------------------------------------------------------- constants
CARD_2L = "t_247094ac"
PARENT_CARD = "t_b68d52d0"
PARENT_PROTOCOL = "plastic_8k_protocol.md"
PROTOCOL_2L = "plastic_8k_2l_protocol.md"

ART2 = ROOT / "runs" / "plastic_8k_2l"
SMOKE2 = ART2 / "smoke"
LEAKAGE2 = ART2 / "leakage_2l.json"
CONFIG_MIRROR = ROOT / "configs" / "plastic_8k_2l.json"

# --- 2-layer minimal-cortex model constants (pre-registered; see plastic_8k_2l_protocol.md)
VOCAB = p8.VOCAB                     # 8192
CTX = p8.CTX                         # 256
D_MODEL = p8.D_MODEL                 # 384
N_LAYERS = 2
N_HEADS = p8.N_HEADS                 # 6
D_FF = 1536
D_FF_MATCH = 2049                    # solved for the 2l-p1/p2 parameter envelope
PLASTIC_LAYERS_FILL = (0, 1)         # plastic after BOTH blocks
REPLACE_BLOCKS = (1,)                # block 1 attention sublayer -> plastic block
PLASTIC_H = p8.PLASTIC_H             # 4
DK = p8.DK                           # 64
DV = p8.DV                           # 64
KWTA = p8.KWTA                       # 32
SEED = p8.SEED                       # 20261224
DATA_SEED = p8.DATA_SEED
TOKENS_PER_STEP = p8.TOKENS_PER_STEP  # 4096 (8 NTP + 2 x 1024 episode chunks)
NTP_SLOTS = p8.NTP_SLOTS
EP_SLOTS = p8.EP_SLOTS
EP_LEN = p8.EP_LEN

LAYOUT_PLAIN = "plain"
LAYOUT_FILL = "fill"
LAYOUT_REPLACE = "replace"

# --- pre-registered budgets --------------------------------------------------------
FAST = "fast"
FULL = "full"
DEFAULT_BUDGET = FAST
BUDGETS = {
    # default fast configuration: each arm's TRAIN stage <= 120 s on the local RTX 3050
    # (measured 2L step: 2l-p0 0.071 s, 2l-p0b 0.085 s, 2l-p1 0.334 s, 2l-p2 0.255 s; the
    # slowest arm 2l-p1 x 300 steps ~= 100 s + ~2 s startup). Plumbing/mechanism smoke only.
    FAST: {"steps": 300, "warmup": 30, "val_every": 0, "ckpt_every": 1000,
           "log_every": 25, "tokens_total": 300 * TOKENS_PER_STEP},
    # full pre-registered budget (~140M tokens = 20 tok/param for the ~6.9M 2l-p0 model;
    # 18.5 tok/param for the 7.57M p1/p2 fill arms). Selectable with --budget full.
    FULL: {"steps": 34179, "warmup": 500, "val_every": 2000, "ckpt_every": 1000,
           "log_every": 25, "tokens_total": 34179 * TOKENS_PER_STEP},
}
FAST_TRAIN_LIMIT_S = 120.0
EVIDENCE_LABEL = {
    FAST: ("FAST 2-min plumbing/mechanism smoke pilot ONLY (~1.23M tokens = 0.16-0.18 "
           "tok/param, far below Chinchilla ~140M for 7.57M) — NOT semantic evidence; do "
           "not interpret accuracy/nulls as evidence. A positive/interesting signal => re-run "
           "with --budget full."),
    FULL: ("SINGLE-SEED PILOT at the pre-registered ~140M-token budget (18.5 tok/param for "
           "7.57M): any positive is PILOT_POSITIVE_PENDING_REPLICATION and must replicate at "
           "seed 20261225 before any claim; honest negative accepted."),
}

ARM_SPECS = {
    "2l-p0": {"layout": LAYOUT_PLAIN, "kind": "none", "d_ff": D_FF, "plastic_layers": [],
              "replace_blocks": [], "params": 6786816,
              "desc": "plain 2-layer 8k cortex baseline (d_ff 1536)"},
    "2l-p0b": {"layout": LAYOUT_PLAIN, "kind": "none", "d_ff": D_FF_MATCH, "plastic_layers": [],
               "replace_blocks": [], "params": 7574784,
               "desc": "parameter-matched plain baseline (d_ff 2049; -16 params vs 2l-p1/p2)"},
    "2l-p1": {"layout": LAYOUT_FILL, "kind": "bio", "d_ff": D_FF,
              "plastic_layers": list(PLASTIC_LAYERS_FILL), "replace_blocks": [],
              "params": 7574800,
              "desc": "excitatory glutamatergic plastic side-path after BOTH blocks "
                      "(attn->plastic->attn->plastic; parent bio FastWeightLayer math)"},
    "2l-p2": {"layout": LAYOUT_FILL, "kind": "generic", "d_ff": D_FF,
              "plastic_layers": list(PLASTIC_LAYERS_FILL), "replace_blocks": [],
              "params": 7574800,
              "desc": "generic fast-weight ablation, identical fill layout/dims/params"},
    "2l-p1-replace": {"layout": LAYOUT_REPLACE, "kind": "bio", "d_ff": D_FF,
                      "plastic_layers": list(REPLACE_BLOCKS), "replace_blocks": list(REPLACE_BLOCKS),
                      "params": 6590216,
                      "desc": "bio plastic block REPLACES the attention sublayer of block 1 "
                              "(attn->plastic; MLPs+residuals kept; <= 2l-p0 params)"},
    "2l-p2-replace": {"layout": LAYOUT_REPLACE, "kind": "generic", "d_ff": D_FF,
                      "plastic_layers": list(REPLACE_BLOCKS), "replace_blocks": list(REPLACE_BLOCKS),
                      "params": 6590216,
                      "desc": "generic fast-weight ablation of 2l-p1-replace (same layout/params)"},
}
ARMS = ("2l-p0", "2l-p0b", "2l-p1", "2l-p2", "2l-p1-replace", "2l-p2-replace")
RUN_ORDER = ARMS
PLAIN_ARMS = ("2l-p0", "2l-p0b")
BIO_ARMS = ("2l-p1", "2l-p1-replace")
GEN_ARMS = ("2l-p2", "2l-p2-replace")
FILL_ARMS = ("2l-p1", "2l-p2")
REPLACE_ARMS = ("2l-p1-replace", "2l-p2-replace")
COUNTERPART = {"2l-p1": "2l-p2", "2l-p2": "2l-p1",
               "2l-p1-replace": "2l-p2-replace", "2l-p2-replace": "2l-p1-replace"}

PLUGS = {"2l-p1": ("gateoff", "gate1", "stateoff", "randomwrite"),
         "2l-p1-replace": ("gateoff", "gate1", "stateoff", "randomwrite"),
         "2l-p2": ("stateoff", "randomwrite"),
         "2l-p2-replace": ("stateoff", "randomwrite")}

# primary confirmatory family (Holm m = 6) on recall_far span-exact top-1:
PRIMARY_COMPARISONS = (
    ("2l-p1", "2l-p0"),
    ("2l-p1", "2l-p2"),
    ("2l-p1-replace", "2l-p0"),
    ("2l-p1-replace", "2l-p2-replace"),
    ("2l-p2", "2l-p0"),
    ("2l-p0b", "2l-p0"),
)
NON_PLAIN_VS_P0 = ("2l-p0b", "2l-p1", "2l-p2", "2l-p1-replace", "2l-p2-replace")
HARM_FAMILIES = ("cloze_open", "cloze_mc", "recall_near")
N_BOOT = 4000

# gate/openness diagnostic thresholds (pre-registered)
GATE_OPEN_MIN = 0.05
GATE_SAT_MAX = 0.95
P0_NEAR_FLOOR = 0.05

TINY_CFG_2L = {"vocab_size": VOCAB, "d_model": 64, "n_layers": N_LAYERS, "n_heads": 2,
               "d_ff": 128, "ctx": CTX, "dropout": 0.0, "plastic_heads": 2,
               "plastic_dk": 8, "plastic_dv": 8, "plastic_kwta": 4}


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha_or_none(path):
    p = Path(path)
    return p8.gs.sha256_file(p) if p.exists() else None


def budget_dir(budget: str) -> Path:
    return ART2 / budget


def evals_dir(budget: str) -> Path:
    return ART2 / budget / "evals"


def val_dir(budget: str) -> Path:
    return ART2 / budget / "val"


def train_dir(budget: str, arm: str) -> Path:
    return ART2 / budget / arm


def results_paths(budget: str):
    return (ROOT / f"plastic_8k_2l_results_{budget}.json",
            ROOT / f"plastic_8k_2l_results_{budget}.md")


# ================================================================ layout / budgets
def arm_layout(arm: str) -> dict:
    s = ARM_SPECS[arm]
    kind = str(s["kind"])
    n_pl = len(s["plastic_layers"]) if kind != "none" else 0
    n_rep = len(s["replace_blocks"]) if s["layout"] == LAYOUT_REPLACE else 0
    return {"d_model": D_MODEL, "n_layers": N_LAYERS, "n_heads": N_HEADS, "vocab": VOCAB,
            "d_ff": int(s["d_ff"]), "n_attn": N_LAYERS - n_rep, "n_plastic": n_pl,
            "kind": kind, "plastic_heads": PLASTIC_H, "dk": DK, "dv": DV,
            "layout": s["layout"], "replace_blocks": list(s["replace_blocks"])}


def analytic_param_breakdown(arm: str) -> dict:
    """Closed-form parameter breakdown for a 2L arm (asserted against models in tests)."""
    L = arm_layout(arm)
    d, V, T, d_ff = L["d_model"], L["vocab"], CTX, L["d_ff"]
    H, dk = L["plastic_heads"], L["dk"]
    emb = V * d + T * d + 2 * d
    attn = L["n_attn"] * (2 * d + 3 * d * d + d * d)
    mlp = L["n_layers"] * (2 * d + 2 * d * d_ff)
    n_scal = 2 * H if L["kind"] != "none" else 0
    plastic = L["n_plastic"] * (2 * d + 4 * d * H * dk + n_scal) if L["n_plastic"] else 0
    return {"total": emb + attn + mlp + plastic, "embedding": emb, "attention": attn,
            "mlp": mlp, "plastic": plastic, "n_attn_layers": L["n_attn"],
            "n_plastic_layers": L["n_plastic"], "d_ff": d_ff, "layout": L["layout"]}


def flops_per_token(arm: str, T: int | None = None) -> dict:
    """Analytic matmul FLOPs/token for a T-token chunk (2 x MACs; LN/softmax skipped)."""
    T = int(T or CTX)
    L = arm_layout(arm)
    d, V, d_ff = L["d_model"], L["vocab"], L["d_ff"]
    H, dk, dv = L["plastic_heads"], L["dk"], L["dv"]
    keys_eff = (T + 1) / 2.0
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
            "n_attn_layers": L["n_attn"], "n_plastic_layers": L["n_plastic"]}


def lr_at_step_2l(s: int, steps: int, warmup: int) -> float:
    """Linear warmup from lr/warmup -> LR, then cosine decay to LR_MIN over the budget."""
    if warmup > 0 and s < warmup:
        return p8.LR * (s + 1) / float(warmup)
    prog = (s - warmup) / max(1, steps - warmup)
    prog = min(1.0, max(0.0, float(prog)))
    return p8.LR_MIN + 0.5 * (p8.LR - p8.LR_MIN) * (1.0 + math.cos(math.pi * prog))


def budget_spec(budget: str) -> dict:
    if budget not in BUDGETS:
        raise ValueError(f"unknown budget {budget}")
    b = dict(BUDGETS[budget])
    b["budget"] = budget
    b["tokens_per_step"] = TOKENS_PER_STEP
    b["tokens_total"] = int(b["steps"]) * TOKENS_PER_STEP
    b["seed"] = SEED
    b["tokens_per_param_2l_p1"] = round(b["tokens_total"] / ARM_SPECS["2l-p1"]["params"], 3)
    b["tokens_per_param_2l_p0"] = round(b["tokens_total"] / ARM_SPECS["2l-p0"]["params"], 3)
    b["evidence_label"] = EVIDENCE_LABEL[budget]
    return b


# ================================================================== model parts
class HybridBlock2L(nn.Module):
    """CortexBlock whose attention sublayer is REPLACED by a fast-weight plastic block.

    Order matches CortexBlock: plastic sublayer (its own LayerNorm + residual add, exact
    `plastic_8k.FastWeightLayer`) then the MLP sublayer (ln2/fc1/fc2 kept from the skeleton).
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


class TwoLLM(p8.PlasticLM):
    """2-layer 8k CortexLM skeleton + fill (side-path) or replace (attention->plastic) layout.

    The skeleton is built with the exact `plastic_8k.PlasticLM` init stream (which for
    kind='none' is bitwise equal to `train_cortex.CortexLM` for the same 2-layer config).
    `fill` uses the parent's plastic side-path registration (plastic layers after blocks 0,1).
    `replace` swaps block `replace_blocks` for a `HybridBlock2L` (ln2/fc1/fc2 preserved from
    the skeleton; FastWeightLayer registered after the skeleton init).
    """

    def __init__(self, cfg):
        full_cfg = dict(cfg)
        layout = str(full_cfg.get("layout_2l", LAYOUT_PLAIN)).lower()
        kind = str(full_cfg.get("plastic_kind", "none")).lower()
        self.layout_2l = layout
        if layout == LAYOUT_REPLACE:
            sk_cfg = dict(full_cfg)
            sk_cfg["plastic_kind"] = "none"
            sk_cfg["plastic_layers"] = []
            super().__init__(sk_cfg)
            self.cfg = full_cfg
            if kind not in ("bio", "generic"):
                raise ValueError(f"replace layout needs a plastic kind, got {kind}")
            n = int(full_cfg["n_layers"]); d = int(full_cfg["d_model"])
            nh = int(full_cfg["n_heads"]); d_ff = int(full_cfg["d_ff"])
            drop = float(full_cfg.get("dropout", 0.0))
            H = int(full_cfg.get("plastic_heads", PLASTIC_H))
            dk = int(full_cfg.get("plastic_dk", DK)); dv = int(full_cfg.get("plastic_dv", DV))
            kw = int(full_cfg.get("plastic_kwta", KWTA))
            o_std = 0.02 / math.sqrt(2 * n)
            self.replace_blocks = tuple(int(i) for i in full_cfg.get("replace_blocks", REPLACE_BLOCKS))
            for bi in self.replace_blocks:
                if bi < 0 or bi >= n:
                    raise ValueError(f"replace block {bi} outside n_layers {n}")
                old = self.blocks[bi]
                fw = p8.FastWeightLayer(d, n_heads=H, dk=dk, dv=dv, mode=kind, kwta=kw,
                                        o_init_std=o_std)
                # fork_rng: temporary MLP init must not advance the plastic init stream
                with torch.random.fork_rng(devices=[]):
                    hb = HybridBlock2L(d, nh, d_ff, drop, fw)
                hb.ln2.load_state_dict(old.ln2.state_dict())
                hb.fc1.load_state_dict(old.fc1.state_dict())
                hb.fc2.load_state_dict(old.fc2.state_dict())
                self.blocks[bi] = hb
            self.kind = kind
            self.plastic_layers = tuple(self.replace_blocks)
        elif layout in (LAYOUT_PLAIN, LAYOUT_FILL):
            self.replace_blocks = ()
            super().__init__(full_cfg)
        else:
            raise ValueError(f"unknown layout_2l {layout!r}")
        self.cfg = full_cfg

    def n_added_params(self) -> int:
        return int(sum(p.numel() for m in self.modules() if isinstance(m, p8.FastWeightLayer)
                       for p in m.parameters()))

    def forward_chunk(self, ids, state=None, flags=None):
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
                x, st_new, stats = blk(x, st, flags)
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


def cfg_for_arm(arm: str, tiny: bool = False, seed: int = SEED) -> dict:
    if arm not in ARM_SPECS:
        raise ValueError(f"unknown 2L arm {arm}")
    spec = ARM_SPECS[arm]
    if tiny:
        cfg = dict(TINY_CFG_2L)
        cfg["layout_2l"] = spec["layout"]
        cfg["plastic_kind"] = spec["kind"]
        cfg["plastic_layers"] = list(spec["plastic_layers"])
        cfg["replace_blocks"] = list(spec["replace_blocks"])
    else:
        cfg = {"name": "plastic_8k_2l", "vocab_size": VOCAB, "d_model": D_MODEL,
               "n_layers": N_LAYERS, "n_heads": N_HEADS, "d_ff": int(spec["d_ff"]),
               "ctx": CTX, "dropout": 0.0, "plastic_heads": PLASTIC_H, "plastic_dk": DK,
               "plastic_dv": DV, "plastic_kwta": KWTA, "layout_2l": spec["layout"],
               "plastic_kind": spec["kind"], "plastic_layers": list(spec["plastic_layers"]),
               "replace_blocks": list(spec["replace_blocks"])}
    cfg["arm"] = arm
    cfg["card_2l"] = CARD_2L
    cfg["seed"] = int(seed)
    return cfg


def build_model(arm: str, tiny: bool = False, seed: int = SEED, device=None):
    cfg = cfg_for_arm(arm, tiny=tiny, seed=seed)
    p8.seed_all(seed)
    model = TwoLLM(cfg)
    if device is not None:
        model = model.to(device)
    return model, cfg


def build_model_from_cfg(cfg: dict, device=None):
    model = TwoLLM(cfg)
    if device is not None:
        model = model.to(device)
    return model


def param_norms(model) -> dict:
    """Frobenius norm per Linear/LayerNorm + gate/scale scalars (for step-25 logging)."""
    out = {}
    for name, mod in model.named_modules():
        if isinstance(mod, (nn.Linear, nn.LayerNorm, nn.Embedding)):
            ps = [p for p in mod.parameters(recurse=False)]
            if ps:
                out[name] = round(float(sum(float(p.detach().float().pow(2).sum()) for p in ps) ** 0.5), 5)
    for name, p in model.named_parameters():
        if any(k in name for k in ("gate_a", "gate_b", "lam_logit", "step_logit")):
            out[name] = [round(float(x), 5) for x in p.detach().float().cpu().reshape(-1)]
    return out


# ============================================================== leakage audit
def leakage_cmd(args=None):
    """16-token shingle audit of the windows/episodes used by BOTH budget prefixes."""
    ART2.mkdir(parents=True, exist_ok=True)
    win = p8.load_windows()
    eps = p8.load_episodes()
    sh = p8.heldout_shingles()
    mm = np.memmap(p8.TRAIN_BIN, dtype=np.uint16, mode="r")
    _, boundaries = p8.load_boundaries()
    steps_avail = len(win["steps_data"])
    ep_avail = len(eps["off"])
    t0 = time.time()
    per = {}
    for budget in (FAST, FULL):
        steps = int(BUDGETS[budget]["steps"])
        n_ep = steps * EP_SLOTS
        if steps > steps_avail or n_ep > ep_avail:
            raise RuntimeError(f"budget {budget} exceeds frozen asset plan ({steps}>{steps_avail} "
                               f"or {n_ep}>{ep_avail})")
        hit_ntp = n_ntp = hit_ep = bad = 0
        for step in win["steps_data"][:steps]:
            for j, (off, bid) in enumerate(step):
                length = CTX if j < NTP_SLOTS else EP_LEN
                b = next((x for x in boundaries if int(x["book_id"]) == int(bid)), None)
                if b is None or int(off) < int(b["tok_start"]) or int(off) + length > int(b["tok_end"]):
                    bad += 1
            for off, _bid in step[:NTP_SLOTS]:
                n_ntp += 1
                arr = np.asarray(mm[int(off):int(off) + CTX], dtype=np.uint64)
                if p8._has_hit(sh, p8.window_hashes(arr, p8.SHINGLE_K)):
                    hit_ntp += 1
        for i in range(n_ep):
            off = int(eps["off"][i])
            arr = np.asarray(mm[off:off + EP_LEN], dtype=np.uint64)
            if p8._has_hit(sh, p8.window_hashes(arr, p8.SHINGLE_K)):
                hit_ep += 1
        per[budget] = {"steps": steps, "tokens": steps * TOKENS_PER_STEP,
                       "n_windows_checked": int(n_ntp), "n_windows_with_heldout_shingle": int(hit_ntp),
                       "n_episode_streams_checked": int(n_ep),
                       "n_episode_streams_with_heldout_shingle": int(hit_ep),
                       "n_anchor_boundary_violations": int(bad)}
        print(f"[p8-2l-leak] {budget}: ntp {hit_ntp}/{n_ntp} ep {hit_ep}/{n_ep} "
              f"boundary_viol {bad} ({time.time()-t0:.0f}s)", flush=True)
    leak = {
        "schema": "plastic_8k_2l_leakage_v1", "created_utc": now_utc(), "card_2l": CARD_2L,
        "shingle_k": p8.SHINGLE_K, "heldout_books": sorted(int(k[2:]) for k in p8.load_heldout_books()),
        "n_heldout_shingles": int(len(sh)), "budgets": per,
        "episode_plan": "parent literal masked-recall plan (episodes.npz), 100% literal; "
                        "no paraphrase/abstract mixture; frozen v1/v2 books/tasks untouched",
        "train_bin_sha256": sha_or_none(p8.TRAIN_BIN),
        "windows_sha256": sha_or_none(p8.WINDOWS_PATH),
        "episodes_sha256": sha_or_none(p8.EPISODES_PATH),
        "parent_frozen_leakage_sha256": sha_or_none(p8.LEAKAGE_PATH),
        "elapsed_s": round(time.time() - t0, 1),
    }
    LEAKAGE2.write_text(json.dumps(leak, indent=1) + "\n", encoding="utf-8")
    bad_any = any(v["n_windows_with_heldout_shingle"] or v["n_episode_streams_with_heldout_shingle"]
                  or v["n_anchor_boundary_violations"] for v in per.values())
    if bad_any:
        raise RuntimeError(f"leakage/boundary audit failed: {leak['budgets']}")
    print(f"[p8-2l-leak] wrote {LEAKAGE2}", flush=True)
    return leak


# ====================================================================== trainer
def train_cmd(args):
    arm = args.arm
    if arm not in ARM_SPECS:
        raise ValueError(arm)
    budget = args.budget or DEFAULT_BUDGET
    bspec = budget_spec(budget)
    out_dir = Path(args.out_dir) if args.out_dir else train_dir(budget, arm)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = p8.device_of(args.device)
    p8.seed_all(SEED)
    win = p8.load_windows()
    eps = p8.load_episodes()
    mm = np.memmap(p8.TRAIN_BIN, dtype=np.uint16, mode="r")
    model, cfg = build_model(arm, tiny=bool(args.tiny), seed=SEED, device=device)
    if model.head.weight.data_ptr() != model.tok_emb.weight.data_ptr():
        raise RuntimeError("tied embedding/head weights expected")
    opt = torch.optim.AdamW(model.parameters(), lr=p8.LR, betas=(p8.BETA1, p8.BETA2),
                            weight_decay=p8.WD)
    target_steps = int(args.max_steps) if args.max_steps else int(bspec["steps"])
    warmup = int(min(bspec["warmup"], max(1, target_steps // 10))) if budget == FAST else int(bspec["warmup"])
    if args.max_steps and budget == FULL:
        warmup = int(min(bspec["warmup"], max(1, target_steps // 10)))
    log_every = int(args.log_every if args.log_every is not None else bspec["log_every"])
    val_every = int(args.val_every if args.val_every is not None else bspec["val_every"])
    ckpt_every = int(bspec["ckpt_every"])
    state = {"arm": arm, "budget": budget, "step": 0, "target_steps": target_steps,
             "warmup": warmup, "completed": False, "history": [], "train_seconds": 0.0,
             "tokens_seen": 0, "seed": SEED, "tokens_per_step": TOKENS_PER_STEP,
             "n_params": model.num_params(), "n_added_params": model.n_added_params(),
             "card_2l": CARD_2L, "layout_2l": cfg["layout_2l"], "from_scratch": True,
             "init": "random (seed_all(SEED) before TwoLLM construction; skeleton == CortexLM)"}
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
        print(f"[p8-2l-train] resumed {arm} [{budget}] step={state['step']}/{state['target_steps']}",
              flush=True)
    if model.head.weight.data_ptr() != model.tok_emb.weight.data_ptr():
        raise RuntimeError("tied weights broken after load_state_dict")
    (out_dir / "run_meta.json").write_text(json.dumps({
        "arm": arm, "budget": budget, "budget_spec": bspec, "config": cfg,
        "params": model.num_params(), "added_params": model.n_added_params(),
        "param_breakdown": analytic_param_breakdown(arm), "flops_per_token": flops_per_token(arm),
        "seed": SEED, "steps": target_steps, "warmup": warmup,
        "tokens_per_step": TOKENS_PER_STEP, "tokens_total": target_steps * TOKENS_PER_STEP,
        "lr": p8.LR, "lr_min": p8.LR_MIN, "wd": p8.WD, "episode_beta": p8.EP_BETA,
        "from_scratch": True, "device": str(device), "started": now_utc()}, indent=1),
        encoding="utf-8")
    print(f"[p8-2l-train] arm={arm} budget={budget} layout={cfg['layout_2l']} "
          f"kind={cfg['plastic_kind']} params={model.num_params()} "
          f"added={model.n_added_params()} steps={target_steps} warmup={warmup} "
          f"tokens/step={TOKENS_PER_STEP} device={device} max_seconds={args.max_seconds} "
          f"tiny={bool(args.tiny)}", flush=True)
    val_mm = np.memmap(p8.VAL_BIN, dtype=np.uint16, mode="r")
    val_starts = p8.val_starts_grid(len(val_mm))
    steps_data = win["steps_data"]
    t0 = time.time()
    run_t0 = t0
    while state["step"] < state["target_steps"]:
        if args.max_seconds and (time.time() - run_t0) >= float(args.max_seconds):
            break
        s = int(state["step"])
        lr = lr_at_step_2l(s, target_steps, warmup) if not args.tiny else p8.LR
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            loss, info = p8.train_step_loss(model, mm, steps_data[s % len(steps_data)], eps, s, device)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), p8.GRAD_CLIP)
        opt.step()
        state["step"] = s + 1
        state["tokens_seen"] = int(state["step"]) * TOKENS_PER_STEP
        if not math.isfinite(float(info["loss"])):
            (out_dir / "train.json").write_text(json.dumps({**state, "diverged_at": state["step"]}),
                                                encoding="utf-8")
            raise RuntimeError(f"non-finite loss at step {state['step']}")
        if state["step"] % log_every == 0 or state["step"] == 1 or state["step"] == state["target_steps"]:
            rec = {"step": state["step"], "lr": round(lr, 8), "elapsed_s": round(time.time() - t0, 1),
                   "tok_per_s": round(state["tokens_seen"] / max(time.time() - run_t0, 1e-6), 1),
                   **info, "weight_norms": param_norms(model)}
            state["history"].append(rec)
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[p8-2l-train] {arm} step={state['step']}/{state['target_steps']} "
                  f"loss={info['loss']:.4f} ntp={info['ce_ntp']:.4f} ep={info['ce_ep']:.4f} "
                  f"lr={lr:.2e} ({rec['elapsed_s']}s)", flush=True)
        if val_every > 0 and state["step"] % val_every == 0 and state["step"] < state["target_steps"]:
            ev = p8.eval_val_nll(model, val_mm, val_starts, device)
            rec = {"type": "val", "step": state["step"], **ev, "elapsed_s": round(time.time() - t0, 1)}
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[p8-2l-val] {arm} step={state['step']} val_nll={ev['val_nll']:.4f} "
                  f"top1={ev['val_top1']:.4f}", flush=True)
        if ckpt_every > 0 and state["step"] % ckpt_every == 0 and state["step"] < state["target_steps"]:
            state["train_seconds"] = float(state.get("train_seconds", 0.0)) + (time.time() - t0)
            p8.save_ckpt(ckpt_path, model, opt, state)
            t0 = time.time()
            print(f"[p8-2l-train] saved resume checkpoint at step {state['step']}", flush=True)
    if state["step"] >= state["target_steps"]:
        state["completed"] = True
    state["train_seconds"] = float(state.get("train_seconds", 0.0)) + (time.time() - t0)
    p8.save_ckpt(ckpt_path, model, opt, state if not state["completed"] else {**state, "opt_saved": False})
    out = {
        "created_utc": now_utc(), "card_2l": CARD_2L, "arm": arm, "budget": budget,
        "budget_spec": bspec, "config": cfg, "completed": bool(state["completed"]),
        "step": int(state["step"]), "target_steps": int(state["target_steps"]),
        "warmup": int(warmup), "tokens_seen": int(state["tokens_seen"]),
        "tokens_target": int(state["target_steps"]) * TOKENS_PER_STEP,
        "train_seconds": round(float(state["train_seconds"]), 2),
        "tok_per_s": round(float(state["tokens_seen"]) / max(float(state["train_seconds"]), 1e-9), 1),
        "n_params": model.num_params(), "n_added_params": model.n_added_params(),
        "param_breakdown": analytic_param_breakdown(arm), "flops_per_token": flops_per_token(arm),
        "seed": SEED, "lr": p8.LR, "lr_min": p8.LR_MIN,
        "episode_beta": p8.EP_BETA, "from_scratch": True,
        "history": state["history"], "ckpt_sha256": sha_or_none(ckpt_path),
        "train_bin_sha256": sha_or_none(p8.TRAIN_BIN), "windows_sha256": sha_or_none(p8.WINDOWS_PATH),
        "episodes_sha256": sha_or_none(p8.EPISODES_PATH),
        "evidence_label": EVIDENCE_LABEL[budget],
    }
    (out_dir / "train.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[p8-2l-train] {arm} step={state['step']}/{state['target_steps']} "
          f"completed={out['completed']} train_s={out['train_seconds']} tok/s={out['tok_per_s']} "
          f"wrote {out_dir / 'train.json'}", flush=True)
    del model, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def val_cmd(args):
    arm = args.arm
    budget = args.budget or DEFAULT_BUDGET
    vd = val_dir(budget)
    vd.mkdir(parents=True, exist_ok=True)
    out_path = vd / f"val_{arm}.json"
    if out_path.exists() and not args.force:
        print(f"[p8-2l-val] exists, skipping {out_path}", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))
    ckpt_path = Path(args.ckpt) if getattr(args, "ckpt", None) else (train_dir(budget, arm) / "ckpt.pt")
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
    out = {"schema": "plastic_8k_2l_val_v1", "created_utc": now_utc(), "card_2l": CARD_2L,
           "arm": arm, "budget": budget, "step": int(ck["state"].get("step", -1)),
           "checkpoint_sha256": sha_or_none(ckpt_path),
           "val_nll": round(ev["val_nll"], 6), "val_top1": round(ev["val_top1"], 5),
           "val_bpb": round(ev["val_nll"] / math.log(2) / bpt, 5), "n_tokens": ev["n_tokens"],
           "val_eval_batches": p8.VAL_EVAL_BATCHES, "val_batch": p8.VAL_BATCH, "val_ctx": CTX,
           "val_bin_sha256": sha_or_none(p8.VAL_BIN), "elapsed_s": round(time.time() - t0, 1),
           "evidence_label": EVIDENCE_LABEL[budget]}
    out_path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[p8-2l-val] {arm} [{budget}] val_nll={out['val_nll']:.5f} bpb={out['val_bpb']:.4f} "
          f"({out['elapsed_s']}s)", flush=True)
    return out


# ====================================================================== scoring
def eval_tag(arm, plug=None):
    return f"eval_{arm}" + (f"_plug_{plug}" if plug else "")


PLUG_DESCRIPTION = {
    "gateoff": "bio coincidence gate eta := 0 (no writes, state stays zero)",
    "gate1": "bio coincidence gate eta := 1 (writes always on; tag/slow as learned)",
    "stateoff": "streaming state reset to zero at every 256-token chunk boundary",
    "randomwrite": "learned gates, but v vectors permuted within each chunk (rw seed 777+chunk)",
}


def eval_cmd(args):
    arm = args.arm
    if arm not in ARM_SPECS:
        raise ValueError(arm)
    budget = args.budget or DEFAULT_BUDGET
    plug = args.plug
    if plug is not None and plug not in PLUGS.get(arm, ()):
        raise ValueError(f"plug {plug} not registered for arm {arm}")
    ed = evals_dir(budget)
    ed.mkdir(parents=True, exist_ok=True)
    out_path = ed / f"{eval_tag(arm, plug)}.json"
    if out_path.exists() and not args.force:
        print(f"[p8-2l-eval] exists, skipping {out_path}", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))
    ckpt_path = Path(args.ckpt) if args.ckpt else (train_dir(budget, arm) / "ckpt.pt")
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
        print(f"[p8-2l-eval] {arm}{'@' + plug if plug else ''} [{budget}] {fam}: "
              f"{fams[fam]['summary']} ({fams[fam]['elapsed_s']}s)", flush=True)
    out = {
        "schema": "plastic_8k_2l_eval_v1", "created_utc": now_utc(), "card_2l": CARD_2L,
        "arm": arm, "budget": budget, "plug": plug, "config": cfg,
        "layout_2l": cfg.get("layout_2l"),
        "params": model.num_params(), "added_params": model.n_added_params(),
        "param_breakdown": analytic_param_breakdown(arm), "flops_per_token": flops_per_token(arm),
        "checkpoint": str(ckpt_path.relative_to(ROOT)).replace("\\", "/") if ckpt_path.is_relative_to(ROOT) else str(ckpt_path),
        "checkpoint_sha256": sha_or_none(ckpt_path),
        "train_step": int(ck["state"].get("step", -1)),
        "tasks_sha256": tsha, "dev_meta_schema": meta["schema"],
        "families": fams, "elapsed_s": round(time.time() - t0, 1),
        "device": str(device), "amp": not bool(args.no_amp) and device.type == "cuda",
        "plug_description": PLUG_DESCRIPTION.get(plug, "learned"),
        "evidence_label": EVIDENCE_LABEL[budget],
    }
    out_path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[p8-2l-eval] wrote {out_path} ({out['elapsed_s']}s)", flush=True)
    return out


# ======================================================================= stats
def _fams_rows(ev, fam):
    return ev["families"][fam]["rows"]


def _lm_block_pair(rows_a, rows_b, bpt, n_boot=None, seed=1234):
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


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def mcnemar_min_discordant(alpha: float = 0.05, m_holm: int = 1):
    """Smallest k net discordant gains (b=k, c=0) with exact two-sided McNemar p < alpha/m."""
    k = 1
    while sc.mcnemar_exact(k, 0) > alpha / max(int(m_holm), 1) and k < 100000:
        k += 1
    return int(k)


def _gate_summary(train_json):
    """Per-layer gate / scale / state statistics from the training log history."""
    hist = [h for h in train_json.get("history", []) if "stats" in h]
    if not hist:
        return None
    stats = hist[-1]["stats"]
    layers = sorted({k.split(".")[0] for k in stats if k.startswith("L")})
    tail_n = max(1, len(hist) // 4)
    out = {"n_logged": len(hist), "first_step": hist[0]["step"], "last_step": hist[-1]["step"],
           "layers": {}, "weight_norms_last": hist[-1].get("weight_norms")}
    for lk in layers:
        keys = sorted(k.split(".", 1)[1] for k in stats if k.startswith(lk + "."))
        first = {k: hist[0]["stats"].get(f"{lk}.{k}") for k in keys}
        last = {k: hist[-1]["stats"].get(f"{lk}.{k}") for k in keys}
        tail = {k: round(float(np.mean([h["stats"].get(f"{lk}.{k}", 0.0) for h in hist[-tail_n:]])), 6)
                for k in keys}
        out["layers"][lk] = {"first": first, "last": last, "tail_mean": tail}
    bio_layers = [v for v in out["layers"].values() if "gate_mean" in (v["last"] or {})]
    if bio_layers:
        out["gate_mean_last"] = round(float(np.mean([v["last"]["gate_mean"] for v in bio_layers])), 6)
        out["gate_mean_max_last"] = round(float(np.max([v["last"]["gate_mean"] for v in bio_layers])), 6)
        out["gate_mean_tail"] = round(float(np.mean([v["tail_mean"]["gate_mean"] for v in bio_layers])), 6)
        out["gate_slow_mean_tail"] = round(float(np.mean([v["tail_mean"].get("gate_slow_mean", 0.0)
                                                           for v in bio_layers])), 6)
        out["sf_norm_tail"] = round(float(np.mean([v["tail_mean"].get("sf_norm", 0.0)
                                                    for v in bio_layers])), 6)
        out["ss_norm_tail"] = round(float(np.mean([v["tail_mean"].get("ss_norm", 0.0)
                                                    for v in bio_layers])), 6)
        out["out_rms_tail"] = round(float(np.mean([v["tail_mean"].get("out_rms", 0.0)
                                                    for v in bio_layers])), 6)
    gen_layers = [v for v in out["layers"].values() if "beta_mean" in (v["last"] or {})]
    if gen_layers:
        out["beta_mean_tail"] = round(float(np.mean([v["tail_mean"]["beta_mean"] for v in gen_layers])), 6)
        out["lam_mean_tail"] = round(float(np.mean([v["tail_mean"]["lam_mean"] for v in gen_layers])), 6)
        out["s_norm_tail"] = round(float(np.mean([v["tail_mean"].get("s_norm", 0.0)
                                                   for v in gen_layers])), 6)
        out["out_rms_tail"] = round(float(np.mean([v["tail_mean"].get("out_rms", 0.0)
                                                    for v in gen_layers])), 6)
    return out


def classify_mechanism(gate, mech):
    """Pre-registered gate/openness classification for bio arms.

    Distinguishes 'gates never open / mechanism not engaged' from 'engaged but no gain'
    using training gate logs (last-window mean eta) and eval plug-in controls.
    """
    if mech:
        state_use = any(v.get("top1_ci_gain") or v.get("nll_ci_gain")
                        for k, v in mech.items() if k in ("stateoff", "gateoff"))
    else:
        state_use = False
    g = gate.get("gate_mean_tail") if gate else None
    if mech and state_use:
        return "ENGAGED_WITH_STATE_USE"
    if g is not None and g < GATE_OPEN_MIN:
        return "NOT_ENGAGED_GATES_CLOSED"
    if g is not None and g > GATE_SAT_MAX:
        return "GATES_SATURATED_NO_SELECTIVITY"
    if not mech:
        return "INSUFFICIENT_EVIDENCE_NO_PLUGS"
    return "ENGAGED_NO_GAIN_CAPACITY_OR_UNDERPOWERED"


def summarize_cmd(args=None):
    budget = getattr(args, "budget", None) or DEFAULT_BUDGET
    bspec = budget_spec(budget)
    ed, vd = evals_dir(budget), val_dir(budget)
    evs = {}
    for arm in ARMS:
        p = ed / f"{eval_tag(arm)}.json"
        if not p.exists():
            raise FileNotFoundError(f"missing eval {p}")
        evs[arm] = _read_json(p)
    plug_evs = {}
    for arm, plugs in PLUGS.items():
        for plug in plugs:
            p = ed / f"{eval_tag(arm, plug)}.json"
            if p.exists():
                plug_evs[(arm, plug)] = _read_json(p)
    meta = json.loads(p8.DEV_META.read_text(encoding="utf-8"))
    bpt = float(meta["bytes_per_token"])
    out_json, out_md = results_paths(budget)
    res = {"schema": "plastic_8k_2l_results_v1", "created_utc": now_utc(), "card": CARD_2L,
           "parent_card": PARENT_CARD, "budget": budget, "budget_spec": bspec,
           "seed": SEED, "single_seed_pilot": True, "evidence_label": EVIDENCE_LABEL[budget],
           "protocol": PROTOCOL_2L, "parent_protocol": PARENT_PROTOCOL,
           "dev_tasks_sha256": meta["tasks_sha256"], "dev_meta_schema": meta["schema"],
           "arms": {}}
    for arm in ARMS:
        ev = evs[arm]
        vp = vd / f"val_{arm}.json"
        tp = train_dir(budget, arm) / "train.json"
        tr = _read_json(tp) if tp.exists() else None
        sp = SMOKE2 / f"smoke_{arm}.json"
        sm = _read_json(sp) if sp.exists() else None
        res["arms"][arm] = {
            "layout": ARM_SPECS[arm]["layout"], "kind": ARM_SPECS[arm]["kind"],
            "d_ff": ARM_SPECS[arm]["d_ff"], "config": ev.get("config"),
            "params": ev.get("params"), "added_params": ev.get("added_params"),
            "param_breakdown": analytic_param_breakdown(arm),
            "flops_per_token": flops_per_token(arm)["total"],
            "checkpoint_sha256": ev.get("checkpoint_sha256"),
            "train_step": ev.get("train_step"),
            "train": ({"completed": tr.get("completed"), "step": tr.get("step"),
                       "target_steps": tr.get("target_steps"),
                       "tokens_seen": tr.get("tokens_seen"),
                       "train_seconds": tr.get("train_seconds"),
                       "tok_per_s": tr.get("tok_per_s")} if tr else None),
            "val": (_read_json(vp) if vp.exists() else None),
            "smoke": ({"steady_step_s": sm.get("steady_step_s"), "peak_vram_mb": sm.get("peak_vram_mb"),
                       "tokens_per_s": sm.get("tokens_per_s"), "losses": sm.get("losses")} if sm else None),
            "summaries": {fam: ev["families"][fam]["summary"] for fam in p8.FAMILIES},
            "gate_stats": (_gate_summary(tr) if tr else None),
            "eval_elapsed_s": ev.get("elapsed_s"),
        }

    # ---- primary endpoint: recall_far top-1, Holm m = 6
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
                                 "endpoint": "recall_far span-exact top-1 (paired, book-cluster + "
                                             "task bootstrap 95% CI, exact two-sided McNemar, Holm)"}

    # ---- other families vs 2l-p0 (harm checks, Holm m=5 per family)
    others = {}
    for fam in ("cloze_open", "cloze_mc", "recall_near", "lm_block"):
        famrec = {}
        ps = []
        for arm in NON_PLAIN_VS_P0:
            if fam == "lm_block":
                r = _lm_block_pair(_fams_rows(evs[arm], fam), _fams_rows(evs["2l-p0"], fam), bpt)
                famrec[arm] = {"vs_p0": r}
                ps.append(1.0)
            else:
                pt, ct = _top1_pair(_fams_rows(evs[arm], fam), _fams_rows(evs["2l-p0"], fam))
                ci = pt["cluster_bootstrap_pooled_ci_pp"]
                famrec[arm] = {"vs_p0": {"top1": pt, "nll": ct,
                                         "harm_top1_ci": bool(ci[1] < 0), "gain_top1_ci": bool(ci[0] > 0)}}
                ps.append(pt["mcnemar_exact_p"])
        if fam != "lm_block":
            adjs = sc.holm(ps)
            for arm, pa in zip(NON_PLAIN_VS_P0, adjs):
                r = famrec[arm]["vs_p0"]
                r["holm_mcnemar_p"] = round(float(pa), 6)
                ci = r["top1"]["cluster_bootstrap_pooled_ci_pp"]
                r["harm"] = bool(ci[1] < 0 and pa < 0.05)
                r["gain"] = bool(ci[0] > 0 and pa < 0.05)
        others[fam] = famrec
    res["other_families_vs_p0"] = others

    # ---- MDE at observed rates (2L p0 and p0b)
    mde_obs = {}
    for base in ("2l-p0", "2l-p0b"):
        mde_obs[base] = {}
        for fam in ("cloze_open", "cloze_mc", "recall_far", "recall_near"):
            sm = evs[base]["families"][fam]["summary"]
            p = sm.get("acc", 0.0)
            mde_obs[base][fam] = {"acc": p, "n": sm["n"], "mde_pp": sc.mde_pp(p, sm["n"]),
                                  "normal_approx_degenerate_at_zero": bool(p == 0.0)}
    p0_far = evs["2l-p0"]["families"]["recall_far"]["summary"]["acc"]
    n_far = int(evs["2l-p0"]["families"]["recall_far"]["summary"]["n"])
    res["mde_observed"] = mde_obs
    res["p0_near_floor"] = {"recall_far_p0_acc": p0_far, "near_floor": bool(p0_far < P0_NEAR_FLOOR),
                            "note": "MDE at the observed p0 rate; near floor => the family is "
                                    "underpowered at this budget and n (the normal-approx MDE "
                                    "degenerates to 0 pp when p0 = 0)"}
    k_min = mcnemar_min_discordant(0.05, len(PRIMARY_COMPARISONS))
    res["mde_near_floor"] = {
        "primary_family": p8.PRIMARY_FAMILY, "n": n_far, "p0_acc": p0_far,
        "normal_approx_mde_pp_at_p0": sc.mde_pp(p0_far, n_far),
        "normal_approx_degenerate_at_zero": bool(p0_far == 0.0),
        "min_discordant_net_gains_holm6_zero_losses": k_min,
        "min_discordant_pp": round(100.0 * k_min / max(n_far, 1), 2),
        "note": ("at p0=0 the 2.8*sqrt(2p(1-p)/n) MDE degenerates to 0 pp; the exact two-sided "
                 "McNemar bar after Holm (m=%d) needs >= %d net discordant gains with zero "
                 "losses (= %.1f pp on n=%d)" % (len(PRIMARY_COMPARISONS), k_min,
                                                  100.0 * k_min / max(n_far, 1), n_far)),
    }

    # ---- plug-in controls
    plugs_out = {}
    for (arm, plug), pev in plug_evs.items():
        key = f"{arm}@{plug}"
        rec = {"summaries": {fam: pev["families"][fam]["summary"] for fam in p8.FAMILIES}}
        for fam in ("recall_far", "cloze_open", "cloze_mc", "recall_near"):
            pt, ct = _top1_pair(_fams_rows(evs[arm], fam), _fams_rows(pev, fam))
            rec[f"{fam}_learned_vs_plug"] = {"top1": pt, "nll": ct}
        rec["lm_block_learned_vs_plug"] = p8.cont_pair_test(
            _fams_rows(evs[arm], "lm_block"), _fams_rows(pev, "lm_block"), field="bpb",
            n_boot=int(N_BOOT))
        plugs_out[key] = rec
    res["plugs"] = plugs_out

    # ---- gate / openness diagnostics + mechanism classification per plastic arm
    gate_diag = {}
    for arm in (BIO_ARMS + GEN_ARMS):
        gs = res["arms"][arm]["gate_stats"]
        mech = {}
        for plug in ("gateoff", "stateoff", "randomwrite"):
            key = f"{arm}@{plug}"
            if key not in plugs_out:
                continue
            pt = plugs_out[key][f"{p8.PRIMARY_FAMILY}_learned_vs_plug"]["top1"]
            nt = plugs_out[key][f"{p8.PRIMARY_FAMILY}_learned_vs_plug"]["nll"]
            lb = plugs_out[key]["lm_block_learned_vs_plug"]
            ci_t = pt["cluster_bootstrap_pooled_ci_pp"]
            ci_n = nt["cluster_bootstrap_ci"]
            mech[plug] = {"top1_diff_pp": pt["diff_pp"], "top1_cluster_ci": ci_t,
                          "mcnemar_p": pt["mcnemar_exact_p"], "nll_diff": nt["mean_diff"],
                          "nll_cluster_ci": ci_n,
                          "top1_ci_gain": bool(ci_t[0] > 0),
                          "nll_ci_gain": bool(ci_n[1] < 0),
                          "lm_block_bpb_diff": lb["mean_diff"], "lm_block_ci": lb["cluster_bootstrap_ci"]}
        if arm in BIO_ARMS:
            status = classify_mechanism(gs, mech)
        else:
            status = "GENERIC_ABLATION_NO_BIOLOGICAL_GATE"
        gate_diag[arm] = {
            "gate_mean_tail": (gs or {}).get("gate_mean_tail"),
            "gate_mean_last": (gs or {}).get("gate_mean_last"),
            "gate_slow_mean_tail": (gs or {}).get("gate_slow_mean_tail"),
            "sf_norm_tail": (gs or {}).get("sf_norm_tail"),
            "ss_norm_tail": (gs or {}).get("ss_norm_tail"),
            "beta_mean_tail": (gs or {}).get("beta_mean_tail"),
            "lam_mean_tail": (gs or {}).get("lam_mean_tail"),
            "s_norm_tail": (gs or {}).get("s_norm_tail"),
            "out_rms_tail": (gs or {}).get("out_rms_tail"),
            "openness_thresholds": {"open_min": GATE_OPEN_MIN, "saturated_max": GATE_SAT_MAX},
            "mechanism_plugs": mech,
            "mechanism_status": status,
            "layers": (gs or {}).get("layers"),
            "weight_norms_last": (gs or {}).get("weight_norms_last"),
        }
    res["gate_diagnostics"] = gate_diag

    # ---- bars / verdict (pre-registered)
    bars = {"primary_family": p8.PRIMARY_FAMILY, "per_bio_arm": {}}
    for arm in BIO_ARMS:
        g = COUNTERPART[arm]
        c_vs_p0 = prim[f"{arm}_vs_2l-p0"]
        c_vs_gen = prim[f"{arm}_vs_{g}"]
        harm_fams = [fam for fam in HARM_FAMILIES
                     if others[fam][arm]["vs_p0"].get("harm", False)]
        lm_harm = bool(others["lm_block"][arm]["vs_p0"]["ci_block_bootstrap"][0] > 0.0)
        no_harm = bool(not harm_fams and not lm_harm)
        mech_ok = bool(gate_diag[arm]["mechanism_status"] == "ENGAGED_WITH_STATE_USE")
        clears = bool(c_vs_p0["cleared_gain"] and c_vs_gen["cleared_gain"] and no_harm and mech_ok)
        bars["per_bio_arm"][arm] = {
            "layout": ARM_SPECS[arm]["layout"], "generic_counterpart": g,
            "vs_p0_top1_cleared": bool(c_vs_p0["cleared_gain"]),
            "vs_generic_top1_cleared": bool(c_vs_gen["cleared_gain"]),
            "vs_p0_nll_gain_ci": bool(c_vs_p0["nll"]["mean_diff"] < 0 and c_vs_p0["nll"]["cluster_bootstrap_ci"][1] < 0),
            "vs_generic_nll_gain_ci": bool(c_vs_gen["nll"]["mean_diff"] < 0 and c_vs_gen["nll"]["cluster_bootstrap_ci"][1] < 0),
            "no_harm": no_harm, "harm_families": harm_fams + (["lm_block"] if lm_harm else []),
            "mechanism_status": gate_diag[arm]["mechanism_status"], "mechanism_ok": mech_ok,
            "clears_bar": clears,
        }
    positives = [a for a in BIO_ARMS if bars["per_bio_arm"][a]["clears_bar"]]
    harms = [a for a in BIO_ARMS if not bars["per_bio_arm"][a]["no_harm"]]
    if positives:
        sci = "PILOT_POSITIVE_PENDING_REPLICATION"
    elif harms:
        sci = "HARM"
    else:
        sci = "NULL"
    bars["scientific_verdict_if_full_budget"] = sci
    bars["verdict"] = sci if budget == FULL else "FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE"
    bars["positive_arms"] = positives
    bars["harm_arms"] = harms
    bars["verdict_note"] = ("single-seed pilot (seed 20261224): a positive must replicate at "
                            "seed 20261225 with this frozen protocol/code before any claim or "
                            "scale-up; honest negative accepted. 2L is a minimal-cortex mechanism "
                            "harness — do NOT compare its absolute numbers with the 6-layer runs.")
    res["bars"] = bars

    # ---- timing report (train / val / eval / smoke step times)
    tr_s = {arm: res["arms"][arm]["train"]["train_seconds"] for arm in ARMS
            if res["arms"][arm]["train"]}
    if tr_s:
        res["train_timing"] = {"per_arm_seconds": tr_s,
                               "max_seconds": max(tr_s.values()),
                               "all_arms_under_120s": bool(max(tr_s.values()) <= FAST_TRAIN_LIMIT_S)}
    if budget == FAST and res.get("train_timing"):
        res["train_timing"]["fast_train_stage_limit_s"] = FAST_TRAIN_LIMIT_S
    res["timing"] = {
        "train_seconds": tr_s,
        "val_seconds": {arm: (res["arms"][arm]["val"] or {}).get("elapsed_s") for arm in ARMS},
        "arm_eval_seconds": {arm: evs[arm].get("elapsed_s") for arm in ARMS},
        "smoke_steady_step_s": {arm: (res["arms"][arm]["smoke"] or {}).get("steady_step_s")
                                for arm in ARMS},
        "smoke_peak_vram_mb": {arm: (res["arms"][arm]["smoke"] or {}).get("peak_vram_mb")
                               for arm in ARMS},
        "full_budget_local_3050_estimate_s": {
            arm: round((BUDGETS[FULL]["steps"]) * (res["arms"][arm]["smoke"] or {}).get("steady_step_s", 0.0), 1)
            for arm in ARMS},
    }

    out_json.write_text(json.dumps(res, indent=1), encoding="utf-8")
    out_md.write_text(render_results_md(res, evs, meta), encoding="utf-8")
    print(f"[p8-2l-sum] budget={budget} verdict={bars['verdict']} "
          f"(scientific_if_full={sci}) positives={positives} harms={harms} wrote {out_json.name}",
          flush=True)
    return res


def render_results_md(res, evs, meta):
    L = []
    L.append(f"# 2-layer minimal-cortex 8k plastic pilot — budget `{res['budget']}` (card {CARD_2L})\n")
    L.append(f"_created {res['created_utc']} · single seed {res['seed']} · 8k development ruler v1 "
             f"({meta['n_tasks']} tasks, sha `{meta['tasks_sha256'][:16]}`) — NOT the frozen 16k suite_\n")
    L.append(f"**Evidence class:** {res['evidence_label']}\n")
    b = res["bars"]
    L.append("## Verdict\n")
    L.append(f"- verdict: **{b['verdict']}** (scientific verdict if full budget: `{b['scientific_verdict_if_full_budget']}`)")
    L.append(f"- positive bio arms: {b['positive_arms']}; harm bio arms: {b['harm_arms']}")
    for arm, ba in b["per_bio_arm"].items():
        L.append(f"- `{arm}` ({ba['layout']}): vs p0 cleared={ba['vs_p0_top1_cleared']}, "
                 f"vs generic cleared={ba['vs_generic_top1_cleared']}, no_harm={ba['no_harm']} "
                 f"{ba['harm_families']}, mechanism={ba['mechanism_status']} -> clears={ba['clears_bar']}")
    L.append(f"- {b['verdict_note']}\n")
    L.append("## Budget and timings\n")
    bs = res["budget_spec"]
    L.append(f"- steps {bs['steps']} x {bs['tokens_per_step']} = {bs['tokens_total']:,} tokens; "
             f"warmup {bs['warmup']} steps; seed {bs['seed']}; {bs['tokens_per_param_2l_p1']} "
             f"tok/param (2l-p1), {bs['tokens_per_param_2l_p0']} (2l-p0)")
    if res.get("train_timing"):
        tt = res["train_timing"]
        L.append(f"- train seconds per arm: {tt['per_arm_seconds']} (max {tt['max_seconds']} s; "
                 f"all_arms_under_120s={tt['all_arms_under_120s']})")
    if res.get("timing"):
        tm = res["timing"]
        L.append(f"- val seconds: {tm['val_seconds']}")
        L.append(f"- arm eval seconds (frozen ruler, 696 tasks): {tm['arm_eval_seconds']}")
        L.append(f"- smoke steady step s (local GPU): {tm['smoke_steady_step_s']}; "
                 f"peak VRAM MB: {tm['smoke_peak_vram_mb']}")
        L.append(f"- full-budget (34,179 steps) local 3050 estimate s: {tm['full_budget_local_3050_estimate_s']}")
    L.append("\n## Arm summaries\n")
    L.append("| arm | layout | params | cloze_open | cloze_mc | recall_far | recall_near | lm_block BPB | val NLL | train s | tok/s |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for arm in ARMS:
        s = res["arms"][arm]["summaries"]
        v = res["arms"][arm]["val"]
        tr = res["arms"][arm]["train"] or {}
        L.append(f"| {arm} | {res['arms'][arm]['layout']} | {res['arms'][arm]['params']:,} | "
                 f"{s['cloze_open']['correct']}/{s['cloze_open']['n']} | "
                 f"{s['cloze_mc']['correct']}/{s['cloze_mc']['n']} | "
                 f"{s['recall_far']['correct']}/{s['recall_far']['n']} "
                 f"(nll {s['recall_far']['mean_nll_per_token']}) | "
                 f"{s['recall_near']['correct']}/{s['recall_near']['n']} | {s['lm_block']['bpb']:.4f} | "
                 f"{('%.4f' % v['val_nll']) if v else 'n/a'} | "
                 f"{tr.get('train_seconds', 'n/a')} | {tr.get('tok_per_s', 'n/a')} |")
    L.append("\n## Primary endpoint `recall_far` (top-1, Holm m=6)\n")
    L.append("| comparison | a | b | diff pp | cluster CI pp | task CI pp | McNemar p | Holm p | cleared gain | NLL diff | NLL cluster CI |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for a, bb in PRIMARY_COMPARISONS:
        r = res["primary_recall_far"]["comparisons"][f"{a}_vs_{bb}"]
        pt, nt = r["top1"], r["nll"]
        L.append(f"| {a} vs {bb} | {pt['a_acc']*100:.1f}% | {pt['b_acc']*100:.1f}% | {pt['diff_pp']:+.2f} | "
                 f"{pt['cluster_bootstrap_pooled_ci_pp']} | {pt['task_bootstrap_ci_pp']} | "
                 f"{pt['mcnemar_exact_p']:.4g} | {r['holm_adjusted_p']:.4g} | {r['cleared_gain']} | "
                 f"{nt['mean_diff']:+.4f} | {nt['cluster_bootstrap_ci']} |")
    L.append("\n## Other families vs 2l-p0 (harm checks; Holm m=5 per family)\n")
    L.append("| family | arm | a | b | diff pp | cluster CI pp | Holm p | harm |")
    L.append("|---|---|---|---|---|---|---|---|")
    for fam in ("cloze_open", "cloze_mc", "recall_near"):
        for arm in NON_PLAIN_VS_P0:
            r = res["other_families_vs_p0"][fam][arm]["vs_p0"]
            pt = r["top1"]
            L.append(f"| {fam} | {arm} | {pt['a_acc']*100:.1f}% | {pt['b_acc']*100:.1f}% | "
                     f"{pt['diff_pp']:+.2f} | {pt['cluster_bootstrap_pooled_ci_pp']} | "
                     f"{r.get('holm_mcnemar_p')} | {r['harm']} |")
    for arm in NON_PLAIN_VS_P0:
        r = res["other_families_vs_p0"]["lm_block"][arm]["vs_p0"]
        L.append(f"| lm_block BPB | {arm} | — | — | {r['bpb_diff_mean_block']:+.4f} | "
                 f"{r['ci_block_bootstrap']} | — | {r['harm']} |")
    L.append("\n## Gate / openness diagnostics (mechanism engagement)\n")
    L.append("| arm | gate_mean_tail | gate_mean_last | gate_slow_tail | sf_norm_tail | ss_norm_tail | beta/lam tail | out_rms_tail | mechanism_status |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for arm, gd in res["gate_diagnostics"].items():
        bl = (f"{gd.get('beta_mean_tail')}/{gd.get('lam_mean_tail')}"
              if gd.get("beta_mean_tail") is not None else "—")
        L.append(f"| {arm} | {gd.get('gate_mean_tail', '—')} | {gd.get('gate_mean_last', '—')} | "
                 f"{gd.get('gate_slow_mean_tail', '—')} | {gd.get('sf_norm_tail', '—')} | "
                 f"{gd.get('ss_norm_tail', '—')} | {bl} | {gd.get('out_rms_tail', '—')} | "
                 f"**{gd['mechanism_status']}** |")
    if res.get("plugs"):
        L.append("\n## Plug-in controls (learned minus plug; positive diff pp = learned better)\n")
        L.append("| arm@plug | recall_far diff pp | cluster CI | McNemar p | lm_block BPB diff | CI |")
        L.append("|---|---|---|---|---|---|")
        for key, pr in res["plugs"].items():
            pt = pr[f"{p8.PRIMARY_FAMILY}_learned_vs_plug"]["top1"]
            lb = pr["lm_block_learned_vs_plug"]
            L.append(f"| {key} | {pt['diff_pp']:+.2f} | {pt['cluster_bootstrap_pooled_ci_pp']} | "
                     f"{pt['mcnemar_exact_p']:.4g} | {lb['mean_diff']:+.4f} | {lb['cluster_bootstrap_ci']} |")
    L.append("\n## MDE at observed 2L rates\n")
    for base, md in res["mde_observed"].items():
        for fam, r in md.items():
            L.append(f"- {base} {fam}: acc {r['acc']:.3f} (n={r['n']}), MDE ~{r['mde_pp']} pp")
    L.append(f"- 2l-p0 recall_far near floor: {res['p0_near_floor']['near_floor']} "
             f"(p0 acc {res['p0_near_floor']['recall_far_p0_acc']:.4f})")
    mnf = res["mde_near_floor"]
    L.append(f"- floor-aware MDE (`{mnf['primary_family']}`): normal-approx MDE at p0 "
             f"{mnf['normal_approx_mde_pp_at_p0']} pp"
             f"{' (DEGENERATE at p0=0)' if mnf['normal_approx_degenerate_at_zero'] else ''}; "
             f"exact McNemar after Holm needs >= {mnf['min_discordant_net_gains_holm6_zero_losses']} "
             f"net discordant gains with zero losses = {mnf['min_discordant_pp']} pp")
    L.append("\nHonest negative accepted; see `plastic_8k_2l_protocol.md` for pre-registered bars and caveats.")
    return "\n".join(L) + "\n"


# ================================================================= smoke / sanity
def smoke_cmd(args):
    SMOKE2.mkdir(parents=True, exist_ok=True)
    win = p8.load_windows()
    eps = p8.load_episodes()
    mm = np.memmap(p8.TRAIN_BIN, dtype=np.uint16, mode="r")
    device = p8.device_of(args.device)
    arms = (args.arm,) if getattr(args, "arm", None) else ARMS
    out = {}
    for arm in arms:
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        p8.seed_all(SEED)
        model, cfg = build_model(arm, tiny=False, seed=SEED, device=device)
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=p8.LR, betas=(p8.BETA1, p8.BETA2),
                                weight_decay=p8.WD)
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
                    if prm.grad is not None and any(k in name for k in
                                                    ("gate_a", "gate_b", "lam_logit", "step_logit",
                                                     "w_q", "w_k", "w_v", "w_o")):
                        grad_stat[name] = float(prm.grad.abs().max())
            if not math.isfinite(float(info["loss"])):
                raise RuntimeError(f"non-finite loss in smoke {arm}")
        steady = float(np.median(step_times[1:])) if len(step_times) > 1 else float(step_times[0])
        rec = {"schema": "plastic_8k_2l_smoke_v1", "created_utc": now_utc(), "card_2l": CARD_2L,
               "arm": arm, "config": cfg, "params": model.num_params(),
               "added_params": model.n_added_params(),
               "param_breakdown": analytic_param_breakdown(arm),
               "flops_per_token": flops_per_token(arm),
               "device": str(device),
               "cuda_device": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
               "steps": int(args.steps), "losses": [round(x, 5) for x in losses],
               "step_seconds": [round(x, 4) for x in step_times],
               "steady_step_s": round(steady, 4),
               "tokens_per_s": round(TOKENS_PER_STEP / steady, 1),
               "estimated_fast_train_s": round(steady * BUDGETS[FAST]["steps"], 1),
               "estimated_full_train_s": round(steady * BUDGETS[FULL]["steps"], 1),
               "peak_vram_mb": round(peak_mb, 1), "elapsed_s": round(time.time() - t0, 2),
               "first_step_stats": info.get("stats", {}), "grad_stats_step0": grad_stat,
               "from_scratch": True, "loaded_existing_checkpoint": False,
               "tokens_per_step": TOKENS_PER_STEP}
        (SMOKE2 / f"smoke_{arm}.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
        out[arm] = rec
        print(f"[p8-2l-smoke] {arm} params={rec['params']} losses={rec['losses']} "
              f"step_s={rec['step_seconds']} steady={rec['steady_step_s']}s "
              f"tok/s={rec['tokens_per_s']} peak_vram={rec['peak_vram_mb']}MB "
              f"est_fast={rec['estimated_fast_train_s']}s est_full={rec['estimated_full_train_s']}s "
              f"({rec['elapsed_s']}s)", flush=True)
        del model, opt
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return out


def sanity_cmd(args):
    """Tiny 2-layer sanity: loss decreases for all arms + gate gradient flow for plastic arms."""
    ART2.mkdir(parents=True, exist_ok=True)
    device = p8.device_of(args.device)
    rng = np.random.default_rng(1234)
    base = rng.integers(0, VOCAB, size=1024, dtype=np.int64)
    seq = np.concatenate([base, base]).astype(np.int64)
    out = {}
    for arm in ARMS:
        p8.seed_all(SEED)
        model, cfg = build_model(arm, tiny=True, seed=SEED, device=device)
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
        rec = {"schema": "plastic_8k_2l_sanity_v1", "created_utc": now_utc(), "card_2l": CARD_2L,
               "arm": arm, "tiny_cfg": cfg, "params": model.num_params(),
               "added_params": model.n_added_params(), "steps": int(args.steps),
               "loss_start": round(losses[0], 5), "loss_end": round(losses[-1], 5),
               "loss_min": round(min(losses), 5),
               "losses": [round(x, 5) for x in losses[:5]] + ["..."] + [round(x, 5) for x in losses[-3:]],
               "decreased": bool(losses[-1] < losses[0]), "gate_grads_step0": gate_grads,
               "final_stats": lstats, "device": str(device)}
        plastic_arm = ARM_SPECS[arm]["kind"] != "none"
        if plastic_arm:
            if not gate_grads:
                raise RuntimeError(f"no gate/scale gradients found for {arm}")
            for name, g in gate_grads.items():
                if g <= 0:
                    raise RuntimeError(f"zero gate gradient for {arm} {name}")
        if not rec["decreased"]:
            raise RuntimeError(f"tiny sanity loss did not decrease for {arm}: {losses[0]} -> {losses[-1]}")
        out[arm] = rec
        print(f"[p8-2l-sanity] {arm} loss {rec['loss_start']} -> {rec['loss_end']} "
              f"gate_grads={ {k: round(v, 6) for k, v in gate_grads.items()} }", flush=True)
        del model, opt
    (ART2 / "sanity.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def layout_table():
    rows = []
    for arm in ARMS:
        pb = analytic_param_breakdown(arm)
        fl = flops_per_token(arm)
        rows.append({"arm": arm, "layout": ARM_SPECS[arm]["layout"], "kind": ARM_SPECS[arm]["kind"],
                     "d_ff": ARM_SPECS[arm]["d_ff"], **pb, "flops_total": fl["total"],
                     "flops_attn_bilinear": fl["attn_bilinear"],
                     "flops_plastic_read": fl["plastic_read"], "keys_eff": fl["keys_eff"]})
    return rows


# ==================================================================== CLI
def main():
    ap = argparse.ArgumentParser(description="2-layer minimal-cortex 8k plastic pilot")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("leakage")
    p = sub.add_parser("train")
    p.add_argument("--arm", required=True, choices=ARMS)
    p.add_argument("--budget", default=DEFAULT_BUDGET, choices=(FAST, FULL))
    p.add_argument("--resume", action="store_true")
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--max-seconds", type=float, default=None)
    p.add_argument("--log-every", type=int, default=None)
    p.add_argument("--val-every", type=int, default=None)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--tiny", action="store_true")
    p = sub.add_parser("val")
    p.add_argument("--arm", required=True, choices=ARMS)
    p.add_argument("--budget", default=DEFAULT_BUDGET, choices=(FAST, FULL))
    p.add_argument("--ckpt", default=None)
    p.add_argument("--force", action="store_true")
    p.add_argument("--device", default=None)
    p = sub.add_parser("eval")
    p.add_argument("--arm", required=True, choices=ARMS)
    p.add_argument("--budget", default=DEFAULT_BUDGET, choices=(FAST, FULL))
    p.add_argument("--plug", default=None)
    p.add_argument("--ckpt", default=None)
    p.add_argument("--force", action="store_true")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--device", default=None)
    p = sub.add_parser("summarize")
    p.add_argument("--budget", default=DEFAULT_BUDGET, choices=(FAST, FULL))
    p = sub.add_parser("smoke")
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--arm", default=None, choices=ARMS)
    p.add_argument("--device", default=None)
    p = sub.add_parser("sanity")
    p.add_argument("--steps", type=int, default=40)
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
    elif args.cmd == "sanity":
        sanity_cmd(args)
    elif args.cmd == "layout":
        for r in layout_table():
            print(json.dumps(r))


if __name__ == "__main__":
    main()
