"""plastic_8k_2l_e3b.py — E3b: stabilize engram replay (detach/freeze fast engram).

Card t_ec1f5139. Isolated add-on over frozen parents `plastic_8k.py` (t_b68d52d0),
`plastic_8k_2l.py` (t_247094ac), `plastic_8k_2l_e2.py` (t_f70a94e0),
`plastic_8k_2l_e2c.py` (t_7da4e6d9) and `plastic_8k_2l_e3.py` (t_ae000ebd; E3 module imported
read-only, never modified). Pre-registered in `plastic_8k_2l_e3b_protocol.md` +
`configs/plastic_8k_2l_e3b.json` BEFORE any fast/exploratory-mid training.

What E3b tests
--------------
E3 (`plastic_8k_2l_e3.py`) exploratory mid: fast engram delivery 85.52% (vs plain 12.33% /
dense 12.08%), slow_only consolidation 30.00% (vs matched-extra-token control 12.60%), but the
matched control's `true` reached 100.00% -> -14.48 pp primary `HARM_REGRESSION`. The E3 inner
replay (`EngramLayer._replay`) ALREADY detaches its targets and updates only the per-episode
`w2`, so the only path from the slow system into the fast engram branch is the outer forward
readout term in the joint CE loss (`total = r_fast + r_slow; out = w_out(total)`).

E3b keeps the E3 mechanism, taskbed, stream, init, params (0 new parameters) and budgets
identical and changes ONLY the coupling of the slow readout term to the fast branch:

  e3b-replay-detach       (PRIMARY)  stop-grad on `q` and `gate` in the slow readout:
          r_slow = gate.detach() * slow_scale * ((q.detach() @ W1) @ w2); out = w_out(r_fast + r_slow)
          slow-term CE gradient reaches: slow_scale + w_out.weight ONLY.
  e3b-replay-frozen-fast  (SECONDARY) same + stop-grad on w_out.weight for the slow term:
          out = F.linear(r_fast, w_out.weight) + F.linear(r_slow, w_out.weight.detach())
          slow-term CE gradient reaches: slow_scale ONLY.
  e3b-replay-signal       (SECONDARY) E3 joint coupling unchanged + training-only separation
          anchor L_sep = 1.0 * mean_{i<j} ReLU(cos(kd_i, kd_j) - 0.0) on the dense pre-top-k
          normalized write-key projections of the 8 write keys; loss = CE + L_sep (eval CE).

Inner replay (`_replay`) is inherited unchanged from E3 in every arm (targets detached, only
`w2` updated by R=2 inner SGD steps; bank keys/vals/occ/util bitwise unchanged - asserted in
tests and audit). Three new arms add 0 parameters (7,066,922 total, +280,106 added, same as
E3 engram arms). E3 reference arms (`2l-p0`, `2l-p1`, `e3-engram-replay`,
`e3-engram-matched`) are reused READ-ONLY from `runs/plastic_8k_2l_e3/{fast,
exploratory_mid_snapshot}/evals/` (hashed in audit; never retrained here).

Budgets: fast 300 steps x 4,096 = 1,228,800 tokens (pre-registered smoke, learnability gate;
label FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE); exploratory mid 4,883 steps x 4,096 =
20,000,768 tokens (EXPLORATORY, NOT pre-registered, isolated snapshot; run only if the fast
learnability gate passes).

Subcommands
  refs          verify read-only E3 reference eval JSONs (presence + sha256 + accuracies)
  snapshot-mid  write isolated mid snapshot (hashes + code copy)
  audit         layout/train-dev/probe/leakage + E3-hash + gradient-path audit -> runs/.../audit_2l_e3b.json
  probe         no-state predictability probe -> runs/plastic_8k_2l_e3b/probe_e3b.json
  train         --arm <arm> --budget fast|mid [--resume] [--max-seconds S] [--max-steps N] [--device cuda]
  eval          --arm <arm> --budget ... [--plug fast_off|slow_off|gateoff] [--device cuda]
  summarize     --budget fast|mid -> plastic_8k_2l_e3b_results_<budget>.{json,md}
  smoke         4-step GPU smoke per new arm (timing/VRAM) -> runs/plastic_8k_2l_e3b/smoke/
  sanity        tiny CPU loss/bank/replay/grad checks -> runs/plastic_8k_2l_e3b/sanity.json
  gradprobe     gradient-path audit (slow-term vs fast-term gradients) -> runs/plastic_8k_2l_e3b/gradprobe.json
  layout        analytic param / FLOPs table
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

import plastic_8k as p8  # noqa: E402
import plastic_8k_2l as m2  # noqa: E402
import plastic_8k_2l_e2 as e2  # noqa: E402
import plastic_8k_2l_e2c as e2c  # noqa: E402
import plastic_8k_2l_e3 as e3  # noqa: E402
import stats_conventions as sc  # noqa: E402

# --------------------------------------------------------------------- constants
CARD = "t_ec1f5139"
PARENT_E3_CARD = e3.CARD              # t_ae000ebd
PROTOCOL = "plastic_8k_2l_e3b_protocol.md"

ART = ROOT / "runs" / "plastic_8k_2l_e3b"
FAST_DIR = ART / "fast"
MID_DIR = ART / "exploratory_mid_snapshot"
SMOKE_DIR = ART / "smoke"
SANITY_PATH = ART / "sanity.json"
AUDIT_PATH = ART / "audit_2l_e3b.json"
PROBE_PATH = ART / "probe_e3b.json"
GRADPROBE_PATH = ART / "gradprobe.json"
CONFIG_MIRROR = ROOT / "configs" / "plastic_8k_2l_e3b.json"

# E3 parent artifacts (READ-ONLY; never written by E3b)
E3_ART = e3.ART
E3_FAST_DIR = e3.FAST_DIR
E3_MID_DIR = e3.MID_DIR

VOCAB, CTX, D_MODEL, N_LAYERS = e3.VOCAB, e3.CTX, e3.D_MODEL, e3.N_LAYERS
SEED = e3.SEED                        # 20261224
TRAIN_SEED, DEV_SEED, SPLIT_TAGS = e3.TRAIN_SEED, e3.DEV_SEED, e3.SPLIT_TAGS

EP_LEN, EP_CHUNKS, EPISODES_PER_STEP = e3.EP_LEN, e3.EP_CHUNKS, e3.EPISODES_PER_STEP
TOKENS_PER_STEP = e3.TOKENS_PER_STEP
N_PAIRS, Q_PER_EP, Q_LEN = e3.N_PAIRS, e3.Q_PER_EP, e3.Q_LEN
LOSS_LOCAL = e3.LOSS_LOCAL
DEV_CONDITIONS = e3.DEV_CONDITIONS
PLUG_CONDITIONS = e3.PLUG_CONDITIONS
DEV_EPISODES, N_BOOT, CHANCE_TOP1 = e3.DEV_EPISODES, e3.N_BOOT, e3.CHANCE_TOP1

HOLM_M = 2                            # co-primary family size (E-A, E-B)

# ---- engram geometry (identical to E3; read from E3 constants) ----
EN_DK, EN_KWTA, EN_DV = e3.EN_DK, e3.EN_KWTA, e3.EN_DV
EN_SLOTS, EN_TOPK_READ, EN_TEMP, EN_CLEANUP_K = e3.EN_SLOTS, e3.EN_TOPK_READ, e3.EN_TEMP, e3.EN_CLEANUP_K
EN_GATE_HIDDEN, EN_SLOW_RANK = e3.EN_GATE_HIDDEN, e3.EN_SLOW_RANK
EN_REPLAY_STEPS, EN_REPLAY_LR = e3.EN_REPLAY_STEPS, e3.EN_REPLAY_LR
EN_W1_STD, EN_TAU_ALLOC, EN_TAU_OVERWRITE = e3.EN_W1_STD, e3.EN_TAU_ALLOC, e3.EN_TAU_OVERWRITE
SLOW_SCALE_INIT = e3.SLOW_SCALE_INIT

# pre-registered analytic FLOPs/token of the signal arm's separation anchor (per config)
SEP_ADDED_FLOPS_PER_TOKEN = 6256

# ---- budgets (identical to E3) ----
FAST, MID, DEFAULT_BUDGET = "fast", "mid", "fast"
N_MID_STEPS = e3.N_MID_STEPS           # 4883
BUDGETS = {
    FAST: {"steps": 300, "warmup": 30, "ckpt_every": 100, "log_every": 25,
           "tokens_total": 300 * TOKENS_PER_STEP},
    MID: {"steps": N_MID_STEPS, "warmup": 300, "ckpt_every": 250, "log_every": 50,
          "tokens_total": N_MID_STEPS * TOKENS_PER_STEP},
}
EVIDENCE_LABEL = {
    FAST: ("FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE — 300 steps x 4,096 = 1,228,800 tokens "
           "(0.17 tok/param, far below any capability budget); plumbing/learnability smoke "
           "only, NOT semantic evidence about the engram stabilization arms."),
    MID: ("EXPLORATORY_MID_NOT_PREREGISTERED — 4,883 steps x 4,096 = 20,000,768 tokens, "
          "isolated snapshot, single seed 20261224; directional probe only, NOT "
          "pre-registered evidence."),
}

# ---- arms ----
REF_REPLAY = "e3-engram-replay"
REF_MATCHED = "e3-engram-matched"
PLAIN_REF = "2l-p0"
DENSE_REF = "2l-p1"
E3_REFS = (PLAIN_REF, DENSE_REF, REF_REPLAY, REF_MATCHED)
NEW_ARMS = ("e3b-replay-detach", "e3b-replay-frozen-fast", "e3b-replay-signal")
ARMS = E3_REFS + NEW_ARMS
PRIMARY = "e3b-replay-detach"
SECONDARY_ARMS = ("e3b-replay-frozen-fast", "e3b-replay-signal")
MID_ARMS = ARMS
FAST_ARMS = ARMS
ENGRAM_ARMS = (REF_REPLAY, REF_MATCHED) + NEW_ARMS
PLUGS = ("fast_off", "slow_off", "gateoff")

ARM_ENGRAM = {
    "e3b-replay-detach": {"variant": "detach", "sep_lambda": 0.0, "sep_margin": 0.0},
    "e3b-replay-frozen-fast": {"variant": "frozen_fast", "sep_lambda": 0.0, "sep_margin": 0.0},
    "e3b-replay-signal": {"variant": "signal", "sep_lambda": 1.0, "sep_margin": 0.0},
}

VARIANT_CARDS = {
    "detach": {
        "arm": "e3b-replay-detach", "role": "PRIMARY confirmatory candidate",
        "stop_gradient": ["q (query key code) in slow readout feature",
                          "gate (content gate) in slow readout"],
        "slow_readout": "r_slow = gate.detach() * slow_scale * ((q.detach() @ W1) @ w2); "
                        "out = w_out(r_fast + r_slow) (shared decoder)",
        "slow_term_gradient_reaches": ["slow_scale", "w_out.weight"],
        "slow_term_gradient_zero": ["w_k", "ln_k", "ln_v", "w_v", "cleanup", "gate_mlp",
                                    "tok_emb/backbone", "bank keys", "bank values",
                                    "W1 buffer", "w2"],
    },
    "frozen_fast": {
        "arm": "e3b-replay-frozen-fast", "role": "SECONDARY mechanism candidate",
        "stop_gradient": ["q (query key code) in slow readout feature",
                          "gate (content gate) in slow readout",
                          "w_out.weight in slow readout decode"],
        "slow_readout": "r_slow = gate.detach() * slow_scale * ((q.detach() @ W1) @ w2); "
                        "out = F.linear(r_fast, W_out) + F.linear(r_slow, W_out.detach())",
        "slow_term_gradient_reaches": ["slow_scale"],
        "slow_term_gradient_zero": ["w_k", "ln_k", "ln_v", "w_v", "cleanup", "gate_mlp",
                                    "w_out.weight", "tok_emb/backbone", "bank keys",
                                    "bank values", "W1 buffer", "w2"],
    },
    "signal": {
        "arm": "e3b-replay-signal", "role": "SECONDARY mechanism candidate",
        "stop_gradient": [],
        "slow_readout": "E3 joint coupling unchanged: r_slow = gate * slow_scale * "
                        "((q @ W1) @ w2); out = w_out(r_fast + r_slow)",
        "separation_anchor": "L_sep = 1.0 * mean_{i<j} ReLU(cos(kd_i, kd_j) - 0.0) on dense "
                             "pre-top-k normalized write-key projections kd = "
                             "L2(softplus(w_k(LN(tok_emb(key_i))))) of the 8 write keys; "
                             "training loss = CE + L_sep; eval CE only",
        "sep_lambda": 1.0, "sep_margin": 0.0,
        "slow_term_gradient_reaches": ["slow_scale", "w_out.weight", "gate_mlp", "w_k", "ln_k",
                                       "tok_emb/backbone (same as E3)", "plus L_sep into "
                                       "w_k/ln_k/tok_emb"],
        "slow_term_gradient_zero": ["cleanup", "ln_v", "w_v"],
        "sep_added_flops_per_token": SEP_ADDED_FLOPS_PER_TOKEN,
    },
}

REF_DESC = {
    PLAIN_REF: {"status": "REUSED_E3_REF_READ_ONLY", "layout": "plain", "kind": "none",
                "replay_mode": None, "variant": None},
    DENSE_REF: {"status": "REUSED_E3_REF_READ_ONLY", "layout": "fill", "kind": "bio",
                "replay_mode": None, "variant": None},
    REF_REPLAY: {"status": "REUSED_E3_REF_READ_ONLY", "layout": "engram", "kind": "engram",
                 "replay_mode": "engram", "variant": "e3"},
    REF_MATCHED: {"status": "REUSED_E3_REF_READ_ONLY", "layout": "engram", "kind": "engram",
                  "replay_mode": "random", "variant": "e3"},
}

# pre-registered E3 parent file hashes (read-only parents must be unchanged)
E3_EXPECTED_SHA256 = {
    "plastic_8k_2l_e3.py": "8b9b8994c8ca6fba909fe8cd2d4c4549541c83e16405795b2f679c3d103d0bea",
    "configs/plastic_8k_2l_e3.json": "1bf3184caa65c3bae901848d6d733f1ffcd8b5a3d7be14bea29c9eb4fd01571b",
    "engram_replay_consolidation_protocol.md":
        "478a330446ecedf9d7b7439f1f89f6fbbe6b622eba03245b51b79204f725f562",
}

# pre-registered E3 reference eval hashes (read-only)
REF_EVAL_SHA256 = {
    "fast/2l-p0": "09733966ed55fefe74843bb8843b94e42697529642d4cc0a8da8eddbb2e5d547",
    "fast/2l-p1": "275b752a48829e80a1fb116bbd8664ae60360314a7125e48223e293b1ee46553",
    "fast/e3-engram-matched": "e7f0dba29005f593e7b299bbd516ef82349bef847371dba083d7cccd6e8c3a10",
    "fast/e3-engram-replay": "6214954f326396e5ebf592906741f3b73fe794277986321f3934a2f701c90fa6",
    "mid/2l-p0": "fd7e03361e7e78a13e79c251026d952e65359ae9ea26091ba02647a3da8eacfa",
    "mid/2l-p1": "c0d5989ddea7c23ef9ecdc2996186fbe5b2ce33566419a4865d8349c3fdad106",
    "mid/e3-engram-matched": "42bac7e34d67ec7b2ed59073c139bbdacf126b6acd30928ed2cdca9cd4bb45d7",
    "mid/e3-engram-replay": "4ae0ee8bb3d5d78ce09fc8391bd0fb23d0eceed454b8f7be08a690c3419f9882",
}
# pre-registered expected accuracies of the E3 mid references (guard against file swaps)
REF_EXPECTED_ACC = {
    ("mid", REF_REPLAY, "true"): 0.855225,
    ("mid", REF_REPLAY, "slow_only"): 0.300049,
    ("mid", REF_MATCHED, "true"): 1.0,
    ("mid", REF_MATCHED, "slow_only"): 0.125977,
    ("mid", PLAIN_REF, "true"): 0.123291,
    ("mid", DENSE_REF, "true"): 0.12085,
}

# gradient-path expectations for the slow-term-only CE (protocol section 5, I2). The
# backbone (tok_emb/blocks) ALWAYS receives CE gradient through the LM head, so the
# meaningful per-tensor claims are on the engram branch; additionally, for detach and
# frozen_fast the backbone gradient under slow-only CE must equal the plain-backbone
# gradient (flags gateoff -> engram output exactly zero), proving zero slow-term coupling
# into the fast branch.
SLOW_GRAD_NONZERO = {
    "detach": {"engram.w_out.weight", "engram.slow_scale"},
    "frozen_fast": {"engram.slow_scale"},
    # signal keeps the E3 joint coupling: the slow term reaches the gate (which sits on
    # s_max from the cleanup readout) and q, hence all fast-branch engram tensors
    "signal": {"engram.cleanup.weight", "engram.gate_mlp.0.weight", "engram.gate_mlp.2.weight",
               "engram.ln_k.weight", "engram.ln_v.weight", "engram.slow_scale",
               "engram.w_k.weight", "engram.w_out.weight", "engram.w_v.weight"},
}
SLOW_GRAD_ZERO_ENGRAM_ALWAYS = ("engram.ln_v.weight", "engram.w_v.weight",
                                "engram.cleanup.weight")
SLOW_GRAD_ZERO_FOR_DETACHED = ("engram.ln_k.weight", "engram.w_k.weight", "engram.ln_v.weight",
                               "engram.w_v.weight", "engram.cleanup.weight",
                               "engram.gate_mlp.0.weight", "engram.gate_mlp.2.weight")
FAST_GRAD_NONZERO_ENGRAM = ("engram.cleanup.weight", "engram.gate_mlp.0.weight",
                            "engram.gate_mlp.2.weight", "engram.ln_k.weight",
                            "engram.ln_v.weight", "engram.w_k.weight",
                            "engram.w_out.weight", "engram.w_v.weight")


def comparisons_for(arm: str):
    """Co-primary comparison family (Holm m=2) for one candidate arm."""
    return (
        (arm, REF_REPLAY, "true", f"E-A fast true delivery restored vs parent {REF_REPLAY}"),
        (arm, REF_MATCHED, "slow_only",
         f"E-B slow_only consolidation retained vs matched-extra-token control"),
    )


PRIMARY_COMPARISONS = comparisons_for(PRIMARY)


def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha_or_none(path):
    p = Path(path)
    return p8.gs.sha256_file(p) if p.exists() else None


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _rel(path) -> str:
    p = Path(path)
    return str(p.relative_to(ROOT)).replace("\\", "/") if p.is_relative_to(ROOT) else str(p)


# ------------------------------------------------------------------- paths
def budget_dir(budget: str) -> Path:
    if budget == FAST:
        return FAST_DIR
    if budget == MID:
        return MID_DIR
    raise ValueError(f"unknown budget {budget}")


def train_dir(budget: str, arm: str) -> Path:
    return budget_dir(budget) / arm


def evals_dir(budget: str) -> Path:
    return budget_dir(budget) / "evals"


def results_paths(budget: str):
    return (ROOT / f"plastic_8k_2l_e3b_results_{budget}.json",
            ROOT / f"plastic_8k_2l_e3b_results_{budget}.md")


def ref_budget_dir(budget: str) -> Path:
    """Read-only E3 artifact dir for the given budget."""
    if budget == FAST:
        return E3_FAST_DIR
    if budget == MID:
        return E3_MID_DIR
    raise ValueError(budget)


def ref_eval_path(budget: str, arm: str) -> Path:
    return ref_budget_dir(budget) / "evals" / f"eval_{arm}.json"


def ref_train_path(budget: str, arm: str) -> Path:
    return ref_budget_dir(budget) / arm / "train.json"


# ------------------------------------------------------------------- specs
def lr_at_step(s: int, steps: int, warmup: int) -> float:
    return e3.lr_at_step(s, steps, warmup)


def variant_spec(arm: str) -> dict:
    if arm in E3_REFS:
        return {"arm": arm, "variant": None, "role": "read-only E3 reference"}
    v = ARM_ENGRAM[arm]["variant"]
    return {"arm": arm, "variant": v, **VARIANT_CARDS[v]}


def taskbed_spec() -> dict:
    tb = dict(e3.taskbed_spec())
    tb["card_e3b"] = CARD
    tb["identical_to_e3"] = True
    return tb


def engram_spec(tiny: bool = False, arm: str = None) -> dict:
    out = dict(e3.engram_spec(tiny=tiny))
    out["inner_replay_rule"] = ("identical to E3 in all E3b arms: targets q_rep=keys.detach(), "
                                "v_rep=vals.detach(), w_rep=util.detach()*occ.detach(); R=2 "
                                "inner SGD steps lr=1.0 on w2 only; returns w2.detach(); fast "
                                "bank keys/vals/occ/util bitwise unchanged across replay")
    if arm is not None and arm in ARM_ENGRAM:
        out.update(ARM_ENGRAM[arm])
    return out


def efficiency_spec() -> dict:
    out = dict(e3.efficiency_spec())
    out["new_params_vs_e3"] = 0
    out["all_variants_same_params_and_flops"] = True
    out["sep_added_flops_per_token_signal"] = SEP_ADDED_FLOPS_PER_TOKEN
    out["signal_total_flops_per_token"] = (int(out["engram_total_flops_per_token"]) +
                                           SEP_ADDED_FLOPS_PER_TOKEN)
    out["note_e3b"] = ("E3b variants add zero parameters and zero forward FLOPs vs E3 engram "
                       "arms; e3b-replay-signal adds the separation anchor only in training "
                       f"(+{SEP_ADDED_FLOPS_PER_TOKEN} analytic FLOPs/token).")
    return out


def budget_spec(budget: str) -> dict:
    if budget not in BUDGETS:
        raise ValueError(f"unknown budget {budget}")
    b = dict(BUDGETS[budget])
    b["budget"] = budget
    b["tokens_per_step"] = TOKENS_PER_STEP
    b["tokens_total"] = int(b["steps"]) * TOKENS_PER_STEP
    b["seed"] = SEED
    b["pre_registered"] = bool(budget == FAST)
    b["tokens_per_param"] = {arm: round(b["tokens_total"] / analytic_param_breakdown(arm)["total"], 4)
                             for arm in ARMS}
    b["evidence_label"] = EVIDENCE_LABEL[budget]
    b["episodes_per_step"] = EPISODES_PER_STEP
    b["ep_len"] = EP_LEN
    b["supervised_tokens_per_step"] = EPISODES_PER_STEP * Q_PER_EP
    return b


# ================================================================ engram layer
class EngramLayerE3b(e3.EngramLayer):
    """E3 EngramLayer + variant-selected slow-readout coupling (no new parameters).

    Inner replay (`_replay`) is inherited UNCHANGED from E3 (already detached; updates only
    the per-episode `w2`; bank `keys`/`vals`/`occ`/`util` are read-only there).
    """

    VARIANTS = ("detach", "frozen_fast", "signal")

    def __init__(self, d, tok_emb, variant="detach", sep_lambda=0.0, sep_margin=0.0, **kwargs):
        if variant not in self.VARIANTS:
            raise ValueError(f"unknown E3b variant {variant}")
        super().__init__(d, tok_emb, **kwargs)
        self.variant = str(variant)
        self.sep_lambda = float(sep_lambda)
        self.sep_margin = float(sep_margin)
        self._sep_terms = []

    def reset_sep(self):
        self._sep_terms = []

    def _dense_write_pair_cos(self, prev, wk_pos):
        """Pairwise cosines of dense pre-top-k normalized write-key projections (B, P)."""
        emb = self._tok_emb_ref[0]
        wk_ids = prev[:, wk_pos]
        e = emb(wk_ids).float()
        kd = F.softplus(self.w_k(self.ln_k(e)))
        kd = kd / (kd.norm(dim=-1, keepdim=True) + 1e-6)
        iu = torch.triu_indices(len(wk_pos), len(wk_pos), offset=1, device=kd.device)
        return (kd[:, iu[0]] * kd[:, iu[1]]).sum(-1)

    def forward(self, x, ids, state=None, flags=None):
        B, T, d = x.shape
        dev = x.device
        xf = x.float()
        kid = self.key_ids_buf.to(dev)
        vid = self.value_ids_buf.to(dev)
        is_key = torch.isin(ids, kid)
        is_val = torch.isin(ids, vid)
        prev = torch.cat([torch.full((B, 1), -1, dtype=ids.dtype, device=dev), ids[:, :-1]],
                         dim=1)
        prev_is_key = torch.isin(prev, kid)
        write_mask = is_val & prev_is_key
        if state is None:
            keys = torch.zeros(B, self.n_slots, self.dk, device=dev, dtype=torch.float32)
            vals = torch.zeros(B, self.n_slots, self.dv, device=dev, dtype=torch.float32)
            occ = torch.zeros(B, self.n_slots, device=dev, dtype=torch.float32)
            util = torch.zeros(B, self.n_slots, device=dev, dtype=torch.float32)
            w2 = torch.zeros(B, self.slow_rank, self.dv, device=dev, dtype=torch.float32)
        else:
            keys, vals = state["keys"], state["vals"]
            occ, util, w2 = state["occ"], state["util"], state["w2"]
        st_acc = {}

        def _acc(name, v):
            st_acc.setdefault(name, []).append(float(v))

        # ---- encode key codes at content-triggered positions (same as E3)
        enc_mask = is_key | write_mask
        enc_idx = enc_mask.nonzero(as_tuple=False)
        k_all = torch.zeros(B, T, self.dk, device=dev, dtype=torch.float32)
        if enc_idx.numel():
            bi, ti = enc_idx[:, 0], enc_idx[:, 1]
            toks = torch.where(is_key[bi, ti], ids[bi, ti], prev[bi, ti])
            k_all[bi, ti] = self.encode_key(toks)
        w_idx = write_mask.nonzero(as_tuple=False)
        v_all = torch.zeros(B, T, self.dv, device=dev, dtype=torch.float32)
        if w_idx.numel():
            v_all[w_idx[:, 0], w_idx[:, 1]] = self.encode_value(ids[w_idx[:, 0], w_idx[:, 1]])

        # ---- dense pre-top-k write-key separation diagnostic (+ signal anchor)
        if w_idx.numel():
            wk_pos = sorted(set(int(t) for t in w_idx[:, 1].tolist()))
            if self.variant == "signal" and self.training:
                pairs = self._dense_write_pair_cos(prev, wk_pos)
                _acc("write_key_pair_cos", pairs.detach().mean())
                self._sep_terms.append(F.relu(pairs - self.sep_margin).mean())
            else:
                with torch.no_grad():
                    pairs = self._dense_write_pair_cos(prev, wk_pos)
                    _acc("write_key_pair_cos", pairs.mean())

        # ---- sparse novel allocation / overwrite (write chunk; identical to E3)
        n_writes = n_alloc = n_overwrite = 0
        if w_idx.numel():
            pos_list = sorted(set(int(t) for t in w_idx[:, 1].tolist()))
            for t in pos_list:
                m = write_mask[:, t]
                if not bool(m.any()):
                    continue
                qk = k_all[:, t].detach()
                keys_d, occ_d, util_d = keys.detach(), occ.detach(), util.detach()
                sims = torch.einsum("bd,bnd->bn", qk, keys_d)
                sims = sims.masked_fill(occ_d < 0.5, -1e9)
                max_sim, max_idx = sims.max(dim=-1)
                has_occ = occ_d.sum(-1) > 0.5
                max_sim_c = torch.where(has_occ, max_sim.clamp(min=-1.0), torch.zeros_like(max_sim))
                free = occ_d < 0.5
                has_free = free.any(-1)
                first_free = free.float().argmax(-1)
                util_masked = torch.where(occ_d > 0.5, util_d, torch.full_like(util_d, 1e9))
                low_util = util_masked.argmin(-1)
                alloc = max_sim_c < self.tau_alloc
                target = torch.where(alloc, torch.where(has_free, first_free, low_util), max_idx)
                target = target.clamp(0, self.n_slots - 1)
                old_k = keys.gather(1, target[:, None, None].expand(-1, 1, self.dk)).squeeze(1)
                old_v = vals.gather(1, target[:, None, None].expand(-1, 1, self.dv)).squeeze(1)
                new_k = torch.where(m[:, None], k_all[:, t], old_k)
                new_v = torch.where(m[:, None], v_all[:, t], old_v)
                keys = keys.scatter(1, target[:, None, None].expand(-1, 1, self.dk), new_k[:, None, :])
                vals = vals.scatter(1, target[:, None, None].expand(-1, 1, self.dv), new_v[:, None, :])
                novelty = torch.clamp(1.0 - max_sim_c, 0.05, 1.0)
                old_occ = occ.gather(1, target[:, None]).squeeze(1)
                occ = occ.scatter(1, target[:, None],
                                  torch.where(m, torch.ones_like(old_occ), old_occ)[:, None])
                old_util = util.gather(1, target[:, None]).squeeze(1)
                util = util.scatter(1, target[:, None],
                                    torch.where(m, novelty, old_util)[:, None])
                mw = m.float()
                msum = mw.sum().clamp(min=1.0)
                na = (m & alloc).float()
                no = (m & (~alloc)).float()
                n_writes += int(mw.sum().item())
                n_alloc += int(na.sum().item())
                n_overwrite += int(no.sum().item())
                _acc("write_max_sim_pre", (max_sim_c * mw).sum() / msum)
                _acc("write_novelty", (novelty * mw).sum() / msum)
                _acc("write_alloc_frac", na.sum() / msum)

        # ---- slow consolidation by utility-weighted replay (E3 rule, inherited _replay)
        if w_idx.numel():
            w2, rstats = self._replay(keys, vals, occ, util, w2)
            for k_, v_ in rstats.items():
                _acc(k_, v_)
            with torch.no_grad():
                kn = keys / (keys.norm(dim=-1, keepdim=True) + 1e-6)
                iu = torch.triu_indices(self.n_slots, self.n_slots, offset=1, device=dev)
                pc = (kn[:, iu[0]] * kn[:, iu[1]]).sum(-1)          # (B, P)
                om = occ > 0.5
                pm = (om[:, iu[0]] & om[:, iu[1]]).float()          # (B, P)
                cnt = pm.sum(-1).clamp(min=1.0)
                _acc("bank_key_pair_cos", ((pc * pm).sum(-1) / cnt).mean())
        _acc("bank_active", occ.detach().sum(-1).mean())
        _acc("bank_active_frac", occ.detach().sum(-1).mean() / self.n_slots)
        _acc("bank_occ_max", occ.detach().sum(-1).max())
        _acc("slow_w2_norm", w2.norm(dim=(-1, -2)).mean())
        _acc("slow_scale", self.slow_scale.detach())

        # ---- content-addressed read (K-step cleanup + content gate; E3 values)
        read_idx = is_key.nonzero(as_tuple=False)
        out = torch.zeros(B, T, d, device=dev, dtype=torch.float32)
        if read_idx.numel():
            b_idx, t_idx = read_idx[:, 0], read_idx[:, 1]
            q = k_all[b_idx, t_idx]
            kk_b, vv_b, occ_b = keys[b_idx], vals[b_idx], occ[b_idx]
            q_cur = q
            m_idx = torch.arange(q.shape[0], device=dev)
            for k_it in range(self.cleanup_k):
                sims = torch.einsum("md,mnd->mn", q_cur, kk_b)
                sims = sims.masked_fill(occ_b < 0.5, -1e9)
                topv, topi = sims.topk(self.topk_read, dim=-1)
                wts = torch.softmax(topv / self.temp, dim=-1)
                vg = vv_b[m_idx[:, None], topi]
                r = (wts.unsqueeze(-1) * vg).sum(1)
                if k_it < self.cleanup_k - 1:
                    q_cur = F.normalize(q_cur + self.cleanup(r), dim=-1, eps=1e-6)
            s_max = topv[:, 0]
            margin = (topv[:, 0] - topv[:, 1]) if self.topk_read > 1 else torch.zeros_like(s_max)
            occ_has = (occ_b.sum(-1) > 0.5).float()
            occ_frac = occ_b.mean(-1)
            gf = torch.stack([s_max, margin, s_max * occ_frac], dim=-1)
            gate = torch.sigmoid(self.gate_mlp(gf).squeeze(-1)) * occ_has
            fast_on = slow_on = True
            if flags:
                if flags.get("fast") == "off":
                    fast_on = False
                if flags.get("slow") == "off":
                    slow_on = False
                if flags.get("gate") == "off":
                    gate = torch.zeros_like(gate)
            r_fast = gate.unsqueeze(-1) * r if fast_on else torch.zeros_like(r)
            detached = self.variant in ("detach", "frozen_fast")
            if detached:
                feat_s = torch.einsum("md,dr->mr", q.detach(), self.slow_w1.detach())
            else:
                feat_s = torch.einsum("md,dr->mr", q, self.slow_w1.detach())
            r_slow_raw = torch.einsum("mr,mrv->mv", feat_s, w2[b_idx])
            _acc("slow_dir_r_cos", F.cosine_similarity(r_slow_raw, r, dim=-1).detach().mean())
            gate_slow = gate.detach() if detached else gate
            if flags and flags.get("slow_amp") == "match":
                # POST-HOC DIAGNOSTIC ONLY (carried over from E3): rescale slow readout
                # direction to the fast readout amplitude; training is unaffected
                r_slow = gate_slow.unsqueeze(-1) * (
                    F.normalize(r_slow_raw, dim=-1, eps=1e-8) *
                    r.norm(dim=-1, keepdim=True))
                if not slow_on:
                    r_slow = torch.zeros_like(r_slow)
            else:
                r_slow = gate_slow.unsqueeze(-1) * self.slow_scale * r_slow_raw
                if not slow_on:
                    r_slow = torch.zeros_like(r_slow)
            total = r_fast + r_slow
            if self.variant == "frozen_fast":
                # stop-gradient copy of the shared decoder for the slow term
                out_vals = F.linear(r_fast, self.w_out.weight) + F.linear(
                    r_slow, self.w_out.weight.detach())
            else:
                out_vals = self.w_out(total)
            if flags and flags.get("out_detach"):
                # GRADIENT-AUDIT ONLY: identical value, but the readout is cut from the
                # graph, so any remaining gradient on fast-branch params is attributable
                # to the backbone/head CE path alone.
                out_vals = out_vals.detach()
            out[b_idx, t_idx] = out_vals
            _acc("read_s_max", s_max.detach().mean())
            _acc("read_gate", gate.detach().mean())
            _acc("read_r_norm", r.detach().norm(dim=-1).mean())
            _acc("slow_r_norm", r_slow.detach().norm(dim=-1).mean())
            _acc("total_r_norm", total.detach().norm(dim=-1).mean())
        x_out = xf + out
        stats = {k_: float(np.mean(v_)) for k_, v_ in st_acc.items()}
        stats.update({"n_writes": n_writes, "n_alloc": n_alloc, "n_overwrite": n_overwrite})
        new_state = {"keys": keys, "vals": vals, "occ": occ, "util": util, "w2": w2,
                     "n_writes": n_writes}
        return x_out, new_state, stats


class EngramTwoLLME3b(e3.EngramTwoLLM):
    """2L/8k plain CortexLM skeleton + EngramLayerE3b side-path before ln_f."""

    def __init__(self, cfg):
        full = dict(cfg)
        en = dict(full.get("engram") or {})
        sk = dict(full)
        sk.pop("engram", None)
        super().__init__(sk)          # e3.EngramTwoLLM with no engram -> plain skeleton
        self.cfg = full
        self.engram_cfg = en
        if en:
            self.engram = EngramLayerE3b(
                d=int(full["d_model"]), tok_emb=self.tok_emb,
                variant=str(en["variant"]), sep_lambda=float(en.get("sep_lambda", 0.0)),
                sep_margin=float(en.get("sep_margin", 0.0)),
                dk=int(en["dk"]), kwta=int(en["kwta"]), dv=int(en["dv"]),
                n_slots=int(en["n_slots"]), topk_read=int(en["topk_read"]),
                temp=float(en["temp"]), cleanup_k=int(en["cleanup_k"]),
                gate_hidden=int(en["gate_hidden"]), slow_rank=int(en["slow_rank"]),
                replay_steps=int(en["replay_steps"]), replay_lr=float(en["replay_lr"]),
                slow_w1_std=float(en["slow_w1_std"]), tau_alloc=float(en["tau_alloc"]),
                tau_overwrite=float(en["tau_overwrite"]), replay_mode=str(en["replay_mode"]),
                slow_scale_init=float(en["slow_scale_init"]),
                o_init_std=0.02 / math.sqrt(2 * int(full["n_layers"])))


# ================================================================== model build
def cfg_for_arm(arm: str, tiny: bool = False, seed: int = SEED) -> dict:
    if arm not in NEW_ARMS:
        raise ValueError(f"{arm} is a read-only E3 reference; E3b builds only {NEW_ARMS}")
    cfg = m2.cfg_for_arm(PLAIN_REF, tiny=tiny, seed=seed)
    cfg["arm"] = arm
    cfg["card_e3b"] = CARD
    ens = engram_spec(tiny=tiny)
    ens.update(ARM_ENGRAM[arm])
    ens["replay_mode"] = "engram"
    cfg["engram"] = ens
    return cfg


def build_model(arm: str, tiny: bool = False, seed: int = SEED, device=None):
    cfg = cfg_for_arm(arm, tiny=tiny, seed=seed)
    p8.seed_all(seed)
    model = EngramTwoLLME3b(cfg)
    if device is not None:
        model = model.to(device)
    return model, cfg


def build_model_from_cfg(cfg: dict, device=None):
    if cfg.get("engram"):
        if "variant" in cfg["engram"]:
            model = EngramTwoLLME3b(cfg)
        else:
            model = e3.EngramTwoLLM(cfg)
    else:
        model = m2.TwoLLM(cfg)
    if device is not None:
        model = model.to(device)
    return model


def arm_layout(arm: str) -> dict:
    if arm in E3_REFS:
        return e3.arm_layout(arm)
    return {"d_model": D_MODEL, "n_layers": N_LAYERS, "n_heads": m2.N_HEADS, "vocab": VOCAB,
            "d_ff": int(m2.ARM_SPECS[PLAIN_REF]["d_ff"]), "n_attn": N_LAYERS,
            "n_plastic": 0, "kind": "engram", "plastic_heads": 0, "dk": EN_DK, "dv": EN_DV,
            "layout": "engram", "replace_blocks": []}


def analytic_param_breakdown(arm: str) -> dict:
    if arm not in ARMS:
        raise ValueError(f"unknown E3b arm {arm}")
    if arm in E3_REFS:
        b = dict(e3.analytic_param_breakdown(arm))
    else:
        # identical geometry/params to the E3 engram arms (0 new parameters)
        b = dict(e3.analytic_param_breakdown(REF_REPLAY))
        b["layout"] = "engram"
        b["variant"] = ARM_ENGRAM[arm]["variant"]
    return b


def flops_per_token(arm: str) -> dict:
    if arm not in ARMS:
        raise ValueError(f"unknown E3b arm {arm}")
    if arm in E3_REFS:
        return e3.flops_per_token(arm)
    base = e3.flops_per_token(REF_REPLAY)
    out = dict(base)
    out["variant"] = ARM_ENGRAM[arm]["variant"]
    if ARM_ENGRAM[arm]["variant"] == "signal":
        out["signal_sep_flops_per_token"] = SEP_ADDED_FLOPS_PER_TOKEN
        out["total_with_sep"] = int(out["total"]) + SEP_ADDED_FLOPS_PER_TOKEN
        out["note"] = ("separation anchor is a training-only penalty; reported separately "
                       f"(+{SEP_ADDED_FLOPS_PER_TOKEN} analytic FLOPs/token)")
    return out


# ====================================================================== trainer
def _merge_stats(acc, st):
    for k, v in st.items():
        acc.setdefault(k, []).append(float(v))


def _mean_stats(acc):
    return {k: round(float(np.mean(v)), 6) for k, v in acc.items()}


_LOSS_LOCAL_T = None


def e3b_step_loss(model, x_np, gold_np, device, flags=None):
    """One optimisation step: mean CE over the 64 supervised answer tokens per step
    (+ sep_lambda * L_sep for the signal arm only; eval is always CE)."""
    global _LOSS_LOCAL_T
    if _LOSS_LOCAL_T is None:
        _LOSS_LOCAL_T = torch.tensor(LOSS_LOCAL, dtype=torch.long)
    xb = torch.from_numpy(np.asarray(x_np, dtype=np.int64)).to(device)
    gb = torch.from_numpy(np.asarray(gold_np, dtype=np.int64)).to(device)
    loc = _LOSS_LOCAL_T.to(device)
    state = None
    st_acc = {}
    sel = None
    eng = getattr(model, "engram", None)
    if eng is not None:
        eng.reset_sep()
    for c in range(EP_CHUNKS):
        xc = xb[:, c * CTX:(c + 1) * CTX]
        logits_c, _h, state, lstats_c = model.forward_chunk(xc, state=state, flags=flags)
        for lk, st in lstats_c.items():
            _merge_stats(st_acc, {f"{lk}.{k}": v for k, v in st.items()})
        if c == EP_CHUNKS - 1:
            sel = logits_c.float()[:, loc, :]
    ce = F.cross_entropy(sel.reshape(-1, sel.size(-1)), gb.reshape(-1))
    ce_task = float(ce.detach())
    sep_val = None
    if eng is not None and getattr(eng, "variant", None) == "signal" and eng._sep_terms:
        sep = torch.stack(eng._sep_terms).mean()
        sep_val = float(sep.detach())
        ce = ce + eng.sep_lambda * sep
        st_acc.setdefault("engram.sep_loss", []).append(sep_val)
    pred = sel.argmax(-1)
    acc = (pred == gb).float().mean()
    info = {"ce_task": round(ce_task, 6), "ce_total": round(float(ce.detach()), 6),
            "train_top1": round(float(acc.detach()), 5), "stats": _mean_stats(st_acc)}
    if sep_val is not None:
        info["sep_loss"] = round(sep_val, 6)
    return ce, info


def train_cmd(args):
    arm = args.arm
    if arm not in NEW_ARMS:
        raise ValueError(f"{arm} is a read-only E3 reference; E3b trains only {NEW_ARMS}")
    budget = args.budget or DEFAULT_BUDGET
    if budget == MID:
        check_mid_snapshot()
    bspec = budget_spec(budget)
    out_dir = Path(args.out_dir) if args.out_dir else train_dir(budget, arm)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = p8.device_of(args.device)
    p8.seed_all(SEED)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model, cfg = build_model(arm, tiny=bool(args.tiny), seed=SEED, device=device)
    if model.head.weight.data_ptr() != model.tok_emb.weight.data_ptr():
        raise RuntimeError("tied embedding/head weights expected")
    opt = torch.optim.AdamW(model.parameters(), lr=p8.LR, betas=(p8.BETA1, p8.BETA2),
                            weight_decay=p8.WD)
    target_steps = int(args.max_steps) if args.max_steps else int(bspec["steps"])
    warmup = int(min(bspec["warmup"], max(1, target_steps // 10))) if budget == FAST else int(bspec["warmup"])
    if args.max_steps and budget == MID:
        warmup = int(min(bspec["warmup"], max(1, target_steps // 10)))
    log_every = int(args.log_every if args.log_every is not None else bspec["log_every"])
    ckpt_every = int(bspec["ckpt_every"])
    state = {"arm": arm, "budget": budget, "step": 0, "target_steps": target_steps,
             "warmup": warmup, "completed": False, "history": [], "train_seconds": 0.0,
             "tokens_seen": 0, "seed": SEED, "tokens_per_step": TOKENS_PER_STEP,
             "n_params": model.num_params(), "n_added_params": model.n_added_params(),
             "card_e3b": CARD, "variant": ARM_ENGRAM[arm]["variant"], "from_scratch": True,
             "init": "random (seed_all(SEED) before build; skeleton == parent 2L plain)"}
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
        print(f"[p8-2l-e3b-train] resumed {arm} [{budget}] step={state['step']}/{state['target_steps']}",
              flush=True)
    if model.head.weight.data_ptr() != model.tok_emb.weight.data_ptr():
        raise RuntimeError("tied weights broken after load_state_dict")
    (out_dir / "run_meta.json").write_text(json.dumps({
        "arm": arm, "variant": ARM_ENGRAM[arm]["variant"], "variant_spec": variant_spec(arm),
        "budget": budget, "budget_spec": bspec, "config": cfg,
        "taskbed_spec": taskbed_spec(), "engram_spec": engram_spec(arm=arm),
        "params": model.num_params(), "added_params": model.n_added_params(),
        "param_breakdown": analytic_param_breakdown(arm), "flops_per_token": flops_per_token(arm),
        "efficiency_spec": efficiency_spec(), "seed": SEED, "steps": target_steps,
        "warmup": warmup, "tokens_per_step": TOKENS_PER_STEP,
        "tokens_total": target_steps * TOKENS_PER_STEP,
        "lr": p8.LR, "lr_min": p8.LR_MIN, "wd": p8.WD,
        "loss": ("mean CE over 64 supervised answer tokens per step (+1.0*L_sep separation "
                 "anchor for e3b-replay-signal only; no text NTP)"),
        "from_scratch": True, "device": str(device), "started": _now_utc()}, indent=1),
        encoding="utf-8")
    print(f"[p8-2l-e3b-train] arm={arm} variant={ARM_ENGRAM[arm]['variant']} budget={budget} "
          f"params={model.num_params()} added={model.n_added_params()} steps={target_steps} "
          f"warmup={warmup} device={device} max_seconds={args.max_seconds}", flush=True)
    t0 = time.time()
    run_t0 = t0
    while state["step"] < state["target_steps"]:
        if args.max_seconds and (time.time() - run_t0) >= float(args.max_seconds):
            break
        s = int(state["step"])
        lr = lr_at_step(s, target_steps, warmup) if not args.tiny else p8.LR
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        x_np, gold_np, _eps = e3.build_train_batch(s)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                            enabled=device.type == "cuda"):
            loss, info = e3b_step_loss(model, x_np, gold_np, device)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), p8.GRAD_CLIP)
        opt.step()
        state["step"] = s + 1
        state["tokens_seen"] = int(state["step"]) * TOKENS_PER_STEP
        if not math.isfinite(float(info["ce_task"])):
            (out_dir / "train.json").write_text(json.dumps({**state, "diverged_at": state["step"]}),
                                                encoding="utf-8")
            raise RuntimeError(f"non-finite loss at step {state['step']}")
        if (state["step"] % log_every == 0 or state["step"] == 1 or
                state["step"] == state["target_steps"]):
            rec = {"step": state["step"], "lr": round(lr, 8),
                   "elapsed_s": round(time.time() - t0, 1),
                   "tok_per_s": round(state["tokens_seen"] / max(time.time() - run_t0, 1e-6), 1),
                   **info, "weight_norms": m2.param_norms(model)}
            state["history"].append(rec)
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[p8-2l-e3b-train] {arm} step={state['step']}/{state['target_steps']} "
                  f"ce={info['ce_task']:.4f} acc={info['train_top1']:.4f} lr={lr:.2e} "
                  f"({rec['elapsed_s']}s)", flush=True)
        if ckpt_every > 0 and state["step"] % ckpt_every == 0 and state["step"] < state["target_steps"]:
            state["train_seconds"] = float(state.get("train_seconds", 0.0)) + (time.time() - t0)
            p8.save_ckpt(ckpt_path, model, opt, state)
            t0 = time.time()
            print(f"[p8-2l-e3b-train] saved resume checkpoint at step {state['step']}", flush=True)
    if state["step"] >= state["target_steps"]:
        state["completed"] = True
    state["train_seconds"] = float(state.get("train_seconds", 0.0)) + (time.time() - t0)
    p8.save_ckpt(ckpt_path, model, opt, state if not state["completed"] else {**state, "opt_saved": False})
    peak_vram = None
    if device.type == "cuda":
        peak_vram = int(torch.cuda.max_memory_allocated())
    out = {
        "created_utc": _now_utc(), "card_e3b": CARD, "parent_e3_card": PARENT_E3_CARD,
        "arm": arm, "variant": ARM_ENGRAM[arm]["variant"], "variant_spec": variant_spec(arm),
        "budget": budget, "budget_spec": bspec, "config": cfg,
        "taskbed_spec": taskbed_spec(), "engram_spec": engram_spec(arm=arm),
        "completed": bool(state["completed"]),
        "step": int(state["step"]), "target_steps": int(state["target_steps"]),
        "warmup": int(warmup), "tokens_seen": int(state["tokens_seen"]),
        "tokens_target": int(state["target_steps"]) * TOKENS_PER_STEP,
        "train_seconds": round(float(state["train_seconds"]), 2),
        "tok_per_s": round(float(state["tokens_seen"]) / max(float(state["train_seconds"]), 1e-9), 1),
        "peak_vram_mib": None if peak_vram is None else round(peak_vram / 1048576.0, 1),
        "n_params": model.num_params(), "n_added_params": model.n_added_params(),
        "param_breakdown": analytic_param_breakdown(arm),
        "flops_per_token": flops_per_token(arm), "efficiency_spec": efficiency_spec(),
        "seed": SEED, "lr": p8.LR, "lr_min": p8.LR_MIN, "from_scratch": True,
        "history": state["history"], "ckpt_sha256": _sha_or_none(ckpt_path),
        "evidence_label": EVIDENCE_LABEL[budget],
    }
    (out_dir / "train.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[p8-2l-e3b-train] {arm} step={state['step']}/{state['target_steps']} "
          f"completed={out['completed']} train_s={out['train_seconds']} tok/s={out['tok_per_s']} "
          f"wrote {out_dir / 'train.json'}", flush=True)
    del model, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


# ====================================================================== scoring
def eval_tag(arm, plug=None):
    return f"eval_{arm}" + (f"_plug_{plug}" if plug else "")


def eval_cmd(args):
    arm = args.arm
    if arm not in NEW_ARMS:
        raise ValueError(f"{arm} is a read-only E3 reference; E3b evaluates only {NEW_ARMS}")
    budget = args.budget or DEFAULT_BUDGET
    plug = args.plug
    if plug is not None and plug not in PLUGS:
        raise ValueError(f"plug {plug} not registered (use {PLUGS})")
    ed = evals_dir(budget)
    ed.mkdir(parents=True, exist_ok=True)
    out_path = ed / f"{eval_tag(arm, plug)}.json"
    if out_path.exists() and not args.force:
        print(f"[p8-2l-e3b-eval] exists, skipping {out_path}", flush=True)
        return _read_json(out_path)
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
    t0 = time.time()
    conditions = {}
    if plug is None:
        for cond in DEV_CONDITIONS:
            conditions[cond] = e3._run_condition(
                model, device, cond, plug=None, batch=int(args.batch),
                use_amp=not bool(args.no_amp))
            print(f"[p8-2l-e3b-eval] {arm} [{budget}] {cond}: "
                  f"top1={conditions[cond]['summary']['top1_acc']:.4f} "
                  f"nll={conditions[cond]['summary']['nll_per_token']:.4f} "
                  f"({conditions[cond]['elapsed_s']}s)", flush=True)
            if cond == "true":
                conditions["wrong_value"] = conditions["true"]["wrong_value_control"]
                conditions["wrong_value"]["elapsed_s"] = 0.0
        for cond, pl in (("slow_only", "fast_off"), ("fast_only", "slow_off"),
                         ("gateoff", "gateoff"),
                         ("slow_only_matched", "slow_only_matched")):
            conditions[cond] = e3._run_condition(
                model, device, "true", plug=pl, batch=int(args.batch),
                use_amp=not bool(args.no_amp))
            conditions[cond]["posthoc_diagnostic"] = bool(cond == "slow_only_matched")
            print(f"[p8-2l-e3b-eval] {arm} [{budget}] {cond}: "
                  f"top1={conditions[cond]['summary']['top1_acc']:.4f} "
                  f"({conditions[cond]['elapsed_s']}s)", flush=True)
    else:
        conditions["true"] = e3._run_condition(
            model, device, "true", plug=plug, batch=int(args.batch),
            use_amp=not bool(args.no_amp))
        print(f"[p8-2l-e3b-eval] {arm}@{plug} [{budget}] true: "
              f"top1={conditions['true']['summary']['top1_acc']:.4f} "
              f"({conditions['true']['elapsed_s']}s)", flush=True)
    out = {
        "schema": "plastic_8k_2l_e3b_eval_v1", "created_utc": _now_utc(), "card_e3b": CARD,
        "parent_e3_card": PARENT_E3_CARD, "arm": arm, "variant": ARM_ENGRAM[arm]["variant"],
        "variant_spec": variant_spec(arm), "budget": budget, "plug": plug, "config": cfg,
        "params": model.num_params(), "added_params": model.n_added_params(),
        "param_breakdown": analytic_param_breakdown(arm), "flops_per_token": flops_per_token(arm),
        "efficiency_spec": efficiency_spec(),
        "checkpoint": _rel(ckpt_path), "checkpoint_sha256": _sha_or_none(ckpt_path),
        "train_step": int(ck["state"].get("step", -1)),
        "taskbed_spec": taskbed_spec(), "engram_spec": engram_spec(arm=arm),
        "conditions": conditions, "elapsed_s": round(time.time() - t0, 1),
        "evidence_label": EVIDENCE_LABEL[budget],
    }
    out_path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[p8-2l-e3b-eval] {arm}{'@' + plug if plug else ''} [{budget}] wrote {out_path} "
          f"({out['elapsed_s']}s)", flush=True)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


# ================================================================ reference check
def check_refs():
    """Verify read-only E3 reference evals (presence, sha256, expected accuracies)."""
    problems = []
    out = {"schema": "plastic_8k_2l_e3b_refs_v1", "created_utc": _now_utc(), "card_e3b": CARD,
           "e3_parent_hashes": {}, "ref_evals": {}, "ok": False, "problems": problems}
    for rel, want in E3_EXPECTED_SHA256.items():
        p = ROOT / rel
        got = _sha_or_none(p)
        out["e3_parent_hashes"][rel] = {"sha256": got, "expected": want,
                                        "match": bool(got == want)}
        if got != want:
            problems.append(f"E3 parent file hash mismatch {rel}: {got} != {want}")
    for budget, bname in ((FAST, "fast"), (MID, "mid")):
        for arm in E3_REFS:
            key = f"{bname}/{arm}"
            p = ref_eval_path(budget, arm)
            got = _sha_or_none(p)
            want = REF_EVAL_SHA256.get(key)
            rec = {"path": _rel(p), "sha256": got, "expected": want,
                   "match": bool(got == want and want is not None)}
            out["ref_evals"][key] = rec
            if not p.exists():
                problems.append(f"missing E3 reference eval {p}")
                continue
            if got != want:
                problems.append(f"E3 reference eval hash mismatch {key}: {got} != {want}")
            ev = _read_json(p)
            for (bb, aa, cond), acc in REF_EXPECTED_ACC.items():
                if bb == bname and aa == arm:
                    got_acc = float(ev["conditions"][cond]["summary"]["top1_acc"])
                    rec.setdefault("acc_checks", {})[cond] = {
                        "got": round(got_acc, 6), "expected": acc,
                        "match": bool(abs(got_acc - acc) < 1e-6)}
                    if abs(got_acc - acc) >= 1e-6:
                        problems.append(f"E3 ref accuracy mismatch {key}/{cond}: "
                                        f"{got_acc} != {acc}")
    out["ok"] = len(problems) == 0
    return out


def refs_cmd(args=None):
    ART.mkdir(parents=True, exist_ok=True)
    out = check_refs()
    (ART / "refs_check.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    if not out["ok"]:
        for pr in out["problems"]:
            print(f"[p8-2l-e3b-refs] FAIL {pr}", flush=True)
        raise RuntimeError(f"E3b reference check failed: {out['problems'][:3]}")
    print(f"[p8-2l-e3b-refs] ok: {len(out['ref_evals'])} E3 reference evals verified "
          f"(sha256 + expected accuracies), E3 parents unchanged", flush=True)
    return out


# ============================================================== gradient audit
def _grad_maps(model):
    names = [n for n, _ in model.named_parameters()]
    blk0 = next((n for n in names if n.startswith("blocks.0.")), None)
    out = {}
    for n, p in model.named_parameters():
        v = 0.0 if p.grad is None else float(p.grad.abs().sum())
        if n == "engram.ln_k.weight":
            out["engram.ln_k.weight"] = v
        elif n == "engram.w_k.weight":
            out["engram.w_k.weight"] = v
        elif n == "engram.ln_v.weight":
            out["engram.ln_v.weight"] = v
        elif n == "engram.w_v.weight":
            out["engram.w_v.weight"] = v
        elif n == "engram.cleanup.weight":
            out["engram.cleanup.weight"] = v
        elif n == "engram.gate_mlp.0.weight":
            out["engram.gate_mlp.0.weight"] = v
        elif n == "engram.gate_mlp.2.weight":
            out["engram.gate_mlp.2.weight"] = v
        elif n == "engram.w_out.weight":
            out["engram.w_out.weight"] = v
        elif n == "engram.slow_scale":
            out["engram.slow_scale"] = v
        elif n == "tok_emb.weight":
            out["tok_emb.weight"] = v
        elif blk0 is not None and n == blk0:
            out["block0"] = v
    return out


def _grad_nonzero(gm):
    return sorted(k for k, v in gm.items() if v > 0.0)


def _forward_backward_flags(model, x_np, gold_np, flags):
    model.train()
    model.zero_grad(set_to_none=True)
    if getattr(model, "engram", None) is not None:
        model.engram.reset_sep()
    xb = torch.from_numpy(np.asarray(x_np, dtype=np.int64))
    gb = torch.from_numpy(np.asarray(gold_np, dtype=np.int64))
    loc = torch.tensor(LOSS_LOCAL, dtype=torch.long)
    state = None
    sel = None
    for c in range(EP_CHUNKS):
        xc = xb[:, c * CTX:(c + 1) * CTX]
        logits_c, _h, state, _ls = model.forward_chunk(xc, state=state, flags=flags)
        if c == EP_CHUNKS - 1:
            sel = logits_c.float()[:, loc, :]
    ce = F.cross_entropy(sel.reshape(-1, sel.size(-1)), gb.reshape(-1))
    ce.backward()
    return float(ce.detach())


def replay_invariance(arm: str) -> dict:
    """I1: the inner `_replay` call leaves bank keys/vals/occ/util bitwise unchanged."""
    p8.seed_all(SEED)
    model, _cfg = build_model(arm, tiny=True, seed=SEED)
    model.eval()
    ep = e3.make_episode("dev", 0, "true")
    xs = torch.from_numpy(ep["x"]).long().unsqueeze(0)
    eng = model.engram
    orig = eng._replay
    rec = {"called": False}

    def wrapped(keys, vals, occ, util, w2):
        pre = (keys.clone(), vals.clone(), occ.clone(), util.clone(), w2.clone())
        res = orig(keys, vals, occ, util, w2)
        post = (keys, vals, occ, util)
        rec["called"] = True
        rec["keys_bitwise_equal"] = bool(torch.equal(pre[0], post[0]))
        rec["vals_bitwise_equal"] = bool(torch.equal(pre[1], post[1]))
        rec["occ_bitwise_equal"] = bool(torch.equal(pre[2], post[2]))
        rec["util_bitwise_equal"] = bool(torch.equal(pre[3], post[3]))
        rec["w2_changed"] = bool(not torch.equal(pre[4], res[0]))
        rec["bank_state_changed"] = bool(
            not (rec["keys_bitwise_equal"] and rec["vals_bitwise_equal"] and
                 rec["occ_bitwise_equal"] and rec["util_bitwise_equal"]))
        return res

    eng._replay = wrapped
    try:
        with torch.no_grad():
            model.forward_chunk(xs[:, :CTX], state=None)
    finally:
        eng._replay = orig
    rec["arm"] = arm
    rec["variant"] = ARM_ENGRAM[arm]["variant"]
    rec["pass"] = bool(rec.get("called") and rec.get("keys_bitwise_equal") and
                       rec.get("vals_bitwise_equal") and rec.get("occ_bitwise_equal") and
                       rec.get("util_bitwise_equal") and not rec.get("bank_state_changed"))
    return rec


def _engram_grad_keys(gm):
    return sorted(k for k, v in gm.items() if k.startswith("engram.") and v > 0.0)


def gradient_path_audit(arm: str, device="cpu") -> dict:
    """I2: exact gradient-path audit for one arm.

    Three backward passes on the same tiny model/batch:
      (1) slow-term only (flags {"fast":"off"}): CE gradient enters through r_slow.
      (2) fast-term only (flags {"slow":"off"}): CE gradient enters through r_fast.
      (3) slow-term only with the readout cut from the graph ({"fast":"off",
          "out_detach":True}): identical logits/values, but no engram gradient at all.
    (1) - (3) is therefore the EXACT gradient contributed by the slow readout term to
    every tensor (bitwise zero outside the intentionally coupled tensors).
    """
    dev = torch.device(device)
    p8.seed_all(SEED)
    model, _cfg = build_model(arm, tiny=True, seed=SEED, device=dev)
    x_np, gold_np, _eps = e3.build_train_batch(0)
    x_np2, gold_np2 = x_np[:2], gold_np[:2]
    v = ARM_ENGRAM[arm]["variant"]
    out = {"arm": arm, "variant": v, "tiny": True, "batch": 2}
    ce_slow = _forward_backward_flags(model, x_np2, gold_np2, {"fast": "off"})
    gs = _grad_maps(model)
    ce_cut = _forward_backward_flags(model, x_np2, gold_np2, {"fast": "off",
                                                              "out_detach": True})
    gc = _grad_maps(model)
    out["slow_term_only_ce"] = round(ce_slow, 6)
    out["slow_term_out_detached_ce"] = round(ce_cut, 6)
    out["logits_identical_out_detach"] = bool(abs(ce_slow - ce_cut) <= 1e-12)
    out["slow_term_grad_abs_sum"] = {k: round(x, 8) for k, x in gs.items()}
    out["slow_term_grad_nonzero"] = _grad_nonzero(gs)
    out["slow_term_engram_nonzero"] = _engram_grad_keys(gs)
    expected = sorted(SLOW_GRAD_NONZERO[v])
    out["slow_term_expected_engram_nonzero"] = expected
    out["slow_term_matches_expectation"] = bool(out["slow_term_engram_nonzero"] == expected)
    # exact slow-term contribution = grad(slow-only) - grad(same logits, readout cut)
    diff = {k: float(abs(gs.get(k, 0.0) - gc.get(k, 0.0))) for k in sorted(gs)}
    out["slow_term_exact_grad_diff"] = {k: round(x, 10) for k, x in diff.items()}
    coupled = sorted(k for k, x in diff.items() if x > 0.0)
    out["slow_term_coupled_tensors"] = coupled
    if v in ("detach", "frozen_fast"):
        allowed = {"engram.w_out.weight", "engram.slow_scale"} if v == "detach" else \
            {"engram.slow_scale"}
        out["slow_term_coupling_is_exact"] = bool(set(coupled) == allowed)
        out["slow_term_zero_for_detached_tensors"] = {
            k: bool(diff.get(k, 0.0) == 0.0) for k in SLOW_GRAD_ZERO_FOR_DETACHED}
    else:
        out["slow_term_coupling_is_exact"] = bool(
            {"engram.w_k.weight", "engram.ln_k.weight", "engram.gate_mlp.2.weight",
             "engram.cleanup.weight", "engram.w_v.weight", "engram.ln_v.weight",
             "engram.w_out.weight", "engram.slow_scale",
             "tok_emb.weight"}.issubset(set(coupled)))
        out["slow_term_zero_for_detached_tensors"] = {}
    # fast-term only: every fast-branch engram param receives gradient; slow_scale none
    ce_fast = _forward_backward_flags(model, x_np2, gold_np2, {"slow": "off"})
    gf = _grad_maps(model)
    out["fast_term_only_ce"] = round(ce_fast, 6)
    out["fast_term_grad_abs_sum"] = {k: round(x, 8) for k, x in gf.items()}
    out["fast_term_grad_nonzero"] = _grad_nonzero(gf)
    out["fast_term_engram_nonzero"] = _engram_grad_keys(gf)
    out["fast_term_expected_engram_nonzero"] = sorted(FAST_GRAD_NONZERO_ENGRAM)
    out["fast_term_matches_expectation"] = bool(
        out["fast_term_engram_nonzero"] == sorted(FAST_GRAD_NONZERO_ENGRAM) and
        gf.get("engram.slow_scale", 0.0) == 0.0)
    out["pass"] = bool(out["logits_identical_out_detach"] and
                       out["slow_term_matches_expectation"] and
                       all(out["slow_term_zero_for_detached_tensors"].values()) and
                       out["slow_term_coupling_is_exact"] and
                       out["fast_term_matches_expectation"])
    del model
    return out


def gradprobe_cmd(args=None):
    ART.mkdir(parents=True, exist_ok=True)
    res = {}
    for arm in NEW_ARMS:
        res[arm] = gradient_path_audit(arm, device="cpu")
        res[arm]["replay_invariance"] = replay_invariance(arm)
        res[arm]["pass_both"] = bool(res[arm]["pass"] and res[arm]["replay_invariance"]["pass"])
        print(f"[p8-2l-e3b-gradprobe] {arm}: slow_nonzero={res[arm]['slow_term_engram_nonzero']} "
              f"coupled={res[arm]['slow_term_coupled_tensors']} "
              f"match={res[arm]['slow_term_matches_expectation']} "
              f"fast_match={res[arm]['fast_term_matches_expectation']} "
              f"replay_invariant={res[arm]['replay_invariance']['pass']}", flush=True)
    out = {"schema": "plastic_8k_2l_e3b_gradprobe_v1", "created_utc": _now_utc(),
           "card_e3b": CARD, "arms": res, "all_pass": all(r["pass_both"] for r in res.values())}
    GRADPROBE_PATH.write_text(json.dumps(_jsonable(out), indent=1), encoding="utf-8")
    print(f"[p8-2l-e3b-gradprobe] all_pass={out['all_pass']} wrote {GRADPROBE_PATH}", flush=True)
    return out


def init_equality_audit() -> dict:
    """I3: at init (same seed), new-arm backbone+engram params are bitwise equal to E3's."""
    p8.seed_all(SEED)
    ref, _ = e3.build_model(REF_REPLAY, tiny=False, seed=SEED)
    sref = ref.state_dict()
    out = {}
    for arm in NEW_ARMS:
        p8.seed_all(SEED)
        m, _ = build_model(arm, tiny=False, seed=SEED)
        sm = m.state_dict()
        keys = sorted(set(sref.keys()) | set(sm.keys()))
        same = all(k in sm and k in sref and torch.equal(sref[k], sm[k]) for k in keys)
        out[arm] = {"n_keys": len(keys), "bitwise_equal_to_e3_engram_at_init": bool(same),
                    "params": m.num_params()}
        del m
    out["all_equal"] = all(v["bitwise_equal_to_e3_engram_at_init"] for v in out.values())
    del ref
    return out


# ========================================================================== audit
def audit_cmd(args=None):
    ART.mkdir(parents=True, exist_ok=True)
    e3._assert_layout()
    probe = e3.compute_probe()
    t0 = time.time()
    train_digests = set()
    for i in range(BUDGETS[MID]["steps"] * EPISODES_PER_STEP):
        e = e3.make_episode("train", i, "train_mix")
        train_digests.add(e["x"].tobytes())
    dev_digests = set()
    for i in range(DEV_EPISODES):
        dev_digests.add(e3.make_episode("dev", i, "true")["x"].tobytes())
    overlap = len(train_digests & dev_digests)
    dev_meta = _read_json(p8.DEV_META)
    frozen_sha = dev_meta.get("tasks_sha256")
    refs = check_refs()
    grad_arms = {}
    for arm in NEW_ARMS:
        gp = gradient_path_audit(arm, device="cpu")
        gp["replay_invariance"] = replay_invariance(arm)
        gp["pass_both"] = bool(gp["pass"] and gp["replay_invariance"]["pass"])
        grad_arms[arm] = gp
    init_eq = init_equality_audit()
    out = {
        "schema": "plastic_8k_2l_e3b_audit_v1", "created_utc": _now_utc(), "card_e3b": CARD,
        "parent_e3_card": PARENT_E3_CARD, "taskbed_spec": taskbed_spec(),
        "engram_spec": engram_spec(), "variant_specs": {a: variant_spec(a) for a in NEW_ARMS},
        "layout_checks": {
            "write_end_index": e3.WRITE_END, "cue_start_index": e3.CUE_START,
            "gap_distance_tokens": e3.GAP_DISTANCE, "filler_gap_tokens": e3.FILLER_GAP_TOKENS,
            "write_phase_in_chunk0": bool(e3.WRITE_END < CTX),
            "cue_phase_in_chunk1": bool(e3.CUE_START >= CTX),
            "loss_local_positions": LOSS_LOCAL,
            "symbol_ids_disjoint_and_in_vocab": True,
            "identical_to_e3": True,
        },
        "train_dev_disjoint": {
            "train_prefix_episodes": BUDGETS[MID]["steps"] * EPISODES_PER_STEP,
            "dev_episodes": DEV_EPISODES, "n_overlap": int(overlap),
            "train_seed": TRAIN_SEED, "dev_seed": DEV_SEED, "split_tags": SPLIT_TAGS,
            "note": "0-hit audit: synthetic train and dev episode streams share zero "
                    "identical 512-token episodes over the full mid prefix; no text data is "
                    "used; frozen v1/v2 task files are never opened.",
        },
        "probe": probe,
        "frozen_assets": {
            "frozen_v1_tasks_sha256_read_only": frozen_sha,
            "frozen_v1_unchanged": bool(frozen_sha and frozen_sha.startswith("013f9f75d411f01f")),
            "frozen_task_files_opened": False,
            "text_data_used": False,
        },
        "e3_parent_and_ref_check": refs,
        "gradient_path_audit": grad_arms,
        "init_equality_audit": init_eq,
        "elapsed_s": round(time.time() - t0, 1),
    }
    bad = []
    if overlap:
        bad.append(f"train/dev episode overlap {overlap}")
    if out["frozen_assets"]["frozen_v1_unchanged"] is not True:
        bad.append("frozen v1 sha changed")
    if probe["chunk1_value_tokens"] != 0:
        bad.append("value tokens in cue chunk")
    if probe["cue_lookup_top1_acc_half_split"] > 2.0 * CHANCE_TOP1:
        bad.append("cue lookup above chance")
    if probe["chunk1_markov_order2_top1_acc"] > 2.0 * CHANCE_TOP1:
        bad.append("chunk1 markov above chance")
    if not refs["ok"]:
        bad.append(f"E3 reference/parent check failed: {refs['problems'][:2]}")
    for arm, gp in grad_arms.items():
        if not gp["pass_both"]:
            bad.append(f"gradient-path audit failed for {arm}")
    if not init_eq["all_equal"]:
        bad.append("init equality vs E3 engram arm failed")
    AUDIT_PATH.write_text(json.dumps(_jsonable(out), indent=1), encoding="utf-8")
    if bad:
        raise RuntimeError(f"E3b audit failed: {bad}")
    print(f"[p8-2l-e3b-audit] ok overlap={overlap} gap={e3.GAP_DISTANCE} "
          f"frozen_v1={out['frozen_assets']['frozen_v1_unchanged']} "
          f"refs_ok={refs['ok']} grad_all_pass={all(g['pass_both'] for g in grad_arms.values())} "
          f"init_equal={init_eq['all_equal']} wrote {AUDIT_PATH}", flush=True)
    return out


def probe_cmd(args=None):
    ART.mkdir(parents=True, exist_ok=True)
    out = e3.compute_probe()
    out["card_e3b"] = CARD
    PROBE_PATH.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[p8-2l-e3b-probe] chunk1_value_tokens={out['chunk1_value_tokens']} "
          f"marginal_top1={out['marginal_predictor_top1_acc']} "
          f"cue_lookup={out['cue_lookup_top1_acc_half_split']} "
          f"markov={out['chunk1_markov_order2_top1_acc']} chance={CHANCE_TOP1} wrote {PROBE_PATH}",
          flush=True)
    return out


# ============================================================== snapshot isolation
def snapshot_mid_cmd(args=None):
    MID_DIR.mkdir(parents=True, exist_ok=True)
    man_path = MID_DIR / "snapshot_manifest.json"
    code_path = MID_DIR / "code_snapshot_plastic_8k_2l_e3b.py"
    force = bool(getattr(args, "force", False))
    cur_sha = _sha_or_none(Path(__file__))
    if man_path.exists() and not force:
        man = _read_json(man_path)
        if man.get("module_sha256") == cur_sha:
            print(f"[p8-2l-e3b-snap] exists and matches current module ({cur_sha[:12]})", flush=True)
            return man
        raise RuntimeError("mid snapshot exists but module changed; rerun with --force")
    man = {
        "schema": "plastic_8k_2l_e3b_mid_snapshot_v1", "created_utc": _now_utc(),
        "card_e3b": CARD, "parent_e3_card": PARENT_E3_CARD,
        "label": EVIDENCE_LABEL[MID], "budget_spec": budget_spec(MID),
        "taskbed_spec": taskbed_spec(), "engram_spec": engram_spec(),
        "variant_specs": {a: variant_spec(a) for a in NEW_ARMS},
        "note": ("exploratory mid run (4,883 steps = 20,000,768 tokens), NOT pre-registered; "
                 "isolated snapshot: code/protocol/config hashed and code copied before "
                 "training; pre-registered fast protocol/constants unchanged. Reference arms "
                 "are read-only E3 artifacts."),
        "arms_trained": list(NEW_ARMS), "arms_reference_read_only": list(E3_REFS),
        "module_sha256": cur_sha,
        "protocol_sha256": _sha_or_none(ROOT / PROTOCOL),
        "config_sha256": _sha_or_none(CONFIG_MIRROR),
        "parent_plastic_8k_sha256": _sha_or_none(ROOT / "plastic_8k.py"),
        "parent_plastic_8k_2l_sha256": _sha_or_none(ROOT / "plastic_8k_2l.py"),
        "parent_plastic_8k_2l_e2_sha256": _sha_or_none(ROOT / "plastic_8k_2l_e2.py"),
        "parent_plastic_8k_2l_e2c_sha256": _sha_or_none(ROOT / "plastic_8k_2l_e2c.py"),
        "parent_plastic_8k_2l_e3_sha256": _sha_or_none(ROOT / "plastic_8k_2l_e3.py"),
        "stats_conventions_sha256": _sha_or_none(ROOT / "stats_conventions.py"),
        "ref_eval_sha256": REF_EVAL_SHA256,
        "code_snapshot": code_path.name,
    }
    man_path.write_text(json.dumps(man, indent=1), encoding="utf-8")
    code_path.write_text(Path(__file__).read_text(encoding="utf-8"), encoding="utf-8")
    print(f"[p8-2l-e3b-snap] wrote {man_path} + {code_path.name} (module {cur_sha[:12]})",
          flush=True)
    return man


def check_mid_snapshot():
    man_path = MID_DIR / "snapshot_manifest.json"
    if not man_path.exists():
        raise RuntimeError("mid snapshot missing; run `plastic_8k_2l_e3b.py snapshot-mid` first")
    man = _read_json(man_path)
    cur = _sha_or_none(Path(__file__))
    if man.get("module_sha256") != cur:
        raise RuntimeError(f"module changed since mid snapshot ({cur[:12]} != "
                           f"{str(man.get('module_sha256'))[:12]}); mid run must use the "
                           f"snapshot code")
    return man


# ====================================================================== summarize
def _rows_for(eval_json, cond, metric="top1"):
    return e3._rows_for(eval_json, cond, metric)


def _pair_test(eva, evb, cond="true", metric="top1"):
    return e3._pair_test(eva, evb, cond, metric)


def _mark_cleared(rec):
    return e3._mark_cleared(rec)


def _tail_train_ce(tr):
    return e3._tail_train_ce(tr or {})


def primary_family(evs, arm=PRIMARY):
    """Holm m=2 family for one candidate arm: E-A (true vs E3 replay), E-B (slow_only vs
    E3 matched). Cleared iff diff>0, both CIs exclude 0, exact McNemar Holm p<.05;
    informative additionally requires winner >= 2x chance (25%)."""
    recs = {}
    for a, b, cond, label in comparisons_for(arm):
        if a not in evs or b not in evs:
            continue
        eva, evb = evs[a], evs[b]
        if cond not in eva["conditions"] or cond not in evb["conditions"]:
            continue
        pt = _pair_test(eva, evb, cond, "top1")
        _mark_cleared(pt)
        pt["comparison"] = f"{a}_vs_{b}"
        pt["condition"] = cond
        pt["label"] = label
        recs[f"{a}_vs_{b}__{cond}"] = pt
    ps = [v["mcnemar_exact_p"] for v in recs.values()]
    adj = sc.holm(ps) if ps else []
    for (kk, rec), pa in zip(recs.items(), adj):
        rec["holm_adjusted_p"] = round(float(pa), 6)
        rec["holm_m"] = len(recs)
        rec["cleared_gain"] = bool(rec["direction"] == "gain" and
                                   rec["ci_cluster_excludes_zero"] and
                                   rec["ci_task_excludes_zero"] and pa < 0.05)
        rec["informative_gain"] = bool(rec["cleared_gain"] and rec["above_floor_2x_chance"])
    return recs


def learnability_gate(evals, trains, arms=None):
    """Pre-registered fast learnability gate (same rule as E3), over the new arms."""
    out = {}
    arms = arms or NEW_ARMS
    for arm in arms:
        if arm not in evals:
            continue
        ev, tr = evals[arm], trains.get(arm, {}) or {}
        s = ev["conditions"]["true"]["summary"]
        sw = ev["conditions"]["shuffled_memory"]["summary"]
        snw = ev["conditions"]["no_write"]["summary"]
        tce = _tail_train_ce(tr)
        crit_i = bool(s["top1_acc"] >= 0.40 or (tce is not None and tce <= 1.60))
        rows_t = _rows_for(ev, "true", "top1")
        rows_s = _rows_for(ev, "shuffled_memory", "top1")
        pt = e2c.paired_primary_test_fast(rows_t, rows_s, field="correct", cluster_key="book",
                                          n_boot=N_BOOT, seed=1234)
        mem_sign = bool(pt["diff_pp"] > 0 and pt["mcnemar_exact_p"] < 0.05)
        crit_iii = bool(snw["top1_acc"] <= 0.25)
        out[arm] = {
            "train_tail_ce": None if tce is None else round(tce, 4),
            "true_top1": s["top1_acc"], "shuffled_memory_top1": sw["top1_acc"],
            "no_write_top1": snw["top1_acc"],
            "crit_i_performance_or_train_ce": crit_i,
            "true_vs_shuffled": {"diff_pp": pt["diff_pp"], "mcnemar_p": pt["mcnemar_exact_p"]},
            "crit_ii_genuine_memory": mem_sign,
            "crit_iii_no_write_selectivity": crit_iii,
            "learnable": bool(crit_i and mem_sign and crit_iii),
        }
    out["any_learnable"] = any(v.get("learnable") for k, v in out.items()
                               if k in arms and isinstance(v, dict))
    if PLAIN_REF in evals:
        out["plain_ref_true"] = evals[PLAIN_REF]["conditions"]["true"]["summary"]["top1_acc"]
        out["crit_iv_plain_ref_at_floor"] = bool(out["plain_ref_true"] <= 0.20)
    return out


def classify_fast_reading(gate_passed: bool):
    return "LEARNABLE_RUN_MID" if gate_passed else "TASK_NOT_LEARNED_AT_FAST"


def arm_reading(recs, gate_passed, retention_ok, arm=PRIMARY):
    """Core reading for one candidate arm (E-A delivery restored + E-B consolidation kept)."""
    if not gate_passed:
        return "TASK_NOT_LEARNED_AT_MID"
    a = recs.get(f"{arm}_vs_{REF_REPLAY}__true", {})
    b = recs.get(f"{arm}_vs_{REF_MATCHED}__slow_only", {})
    ea = bool(a.get("informative_gain"))
    eb_formal = bool(b.get("cleared_gain"))
    eb_info = bool(b.get("informative_gain"))
    if ea and eb_info:
        return "DETACH_RESTORES_BOTH" if retention_ok else "BOTH_CLEARED_RETENTION_GUARD_UNHEALTHY"
    if ea and eb_formal:
        return "HARM_REMOVED_CONSOLIDATION_AT_FLOOR"
    if ea:
        return "HARM_REMOVED_CONSOLIDATION_LOST"
    return "HARM_PERSISTS"


def retention_guard(evals, arm=PRIMARY):
    """Pre-registered retention / selectivity guards (same rule as E3, per arm)."""
    if arm not in evals:
        return {"healthy": False, "reason": f"arm {arm} missing"}
    ev = evals[arm]
    cnd = ev["conditions"]
    a_true = cnd["true"]["summary"]["top1_acc"]
    a_fast = cnd["fast_only"]["summary"]["top1_acc"] if "fast_only" in cnd else None
    a_slow = cnd["slow_only"]["summary"]["top1_acc"] if "slow_only" in cnd else None
    a_no_write = cnd["no_write"]["summary"]["top1_acc"]
    a_shuffled = cnd["shuffled_memory"]["summary"]["top1_acc"]
    a_noisy = cnd["noisy_key"]["summary"]["top1_acc"]
    a_mask = cnd["mask_key"]["summary"]["top1_acc"]
    harm_p = None
    if "fast_only" in cnd:
        pt = e2c.paired_primary_test_fast(_rows_for(ev, "true", "top1"),
                                          _rows_for(ev, "fast_only", "top1"),
                                          field="correct", cluster_key="book",
                                          n_boot=N_BOOT, seed=1234)
        harm_p = pt["mcnemar_exact_p"]
        harm = bool(pt["diff_pp"] < 0 and pt["mcnemar_exact_p"] < 0.05)
    else:
        harm = False
    pt_sh = e2c.paired_primary_test_fast(_rows_for(ev, "true", "top1"),
                                         _rows_for(ev, "shuffled_memory", "top1"),
                                         field="correct", cluster_key="book",
                                         n_boot=N_BOOT, seed=1234)
    g_sel = bool(a_no_write <= 0.25 and a_mask <= 0.25)
    g_mem = bool(a_true > a_shuffled and pt_sh["mcnemar_exact_p"] < 0.05)
    g_noharm = not harm
    return {
        "arm": arm, "true_top1": a_true, "fast_only_top1": a_fast, "slow_only_top1": a_slow,
        "no_write_top1": a_no_write, "mask_key_top1": a_mask, "noisy_key_top1": a_noisy,
        "shuffled_memory_top1": a_shuffled,
        "true_vs_shuffled_mcnemar_p": pt_sh["mcnemar_exact_p"],
        "slow_vs_fast_only_noharm": g_noharm, "true_vs_fast_only_mcnemar_p": harm_p,
        "gate_selectivity_ok": g_sel, "genuine_memory_ok": g_mem,
        "healthy": bool(g_sel and g_mem and g_noharm),
    }


def _load_train(budget, arm):
    p = train_dir(budget, arm) / "train.json"
    return _read_json(p) if p.exists() else None


def _load_ref_train(budget, arm):
    p = ref_train_path(budget, arm)
    return _read_json(p) if p.exists() else None


def _jsonable(o):
    if isinstance(o, dict):
        return {(k if isinstance(k, str) else str(k)): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    return o


def _fmt_ci(ci):
    return f"[{ci[0]:+.2f}, {ci[1]:+.2f}]"


def summarize_cmd(args=None):
    budget = getattr(args, "budget", None) or DEFAULT_BUDGET
    bspec = budget_spec(budget)
    arms = list(ARMS)
    arms_arg = getattr(args, "arms", None)
    if arms_arg:
        arms = [a for a in str(arms_arg).replace(",", " ").split() if a in ARMS]
    refs = check_refs()
    if not refs["ok"]:
        raise RuntimeError(f"E3b reference check failed: {refs['problems'][:3]}")
    evs, ev_src = {}, {}
    for arm in arms:
        if arm in E3_REFS:
            p = ref_eval_path(budget, arm)
            if not p.exists():
                raise FileNotFoundError(f"missing E3 reference eval {p}")
        else:
            p = evals_dir(budget) / f"{eval_tag(arm)}.json"
            if not p.exists():
                raise FileNotFoundError(f"missing eval {p}")
        evs[arm] = _read_json(p)
        ev_src[arm] = _rel(p)
    trains = {arm: (_load_ref_train(budget, arm) if arm in E3_REFS
                    else _load_train(budget, arm)) for arm in arms}
    out_json, out_md = results_paths(budget)

    res = {
        "schema": "plastic_8k_2l_e3b_results_v1", "created_utc": _now_utc(), "card_e3b": CARD,
        "parent_e3_card": PARENT_E3_CARD, "budget": budget, "budget_spec": bspec, "seed": SEED,
        "pre_registered": bool(budget == FAST), "single_seed": True,
        "evidence_label": EVIDENCE_LABEL[budget], "protocol": PROTOCOL,
        "taskbed_spec": taskbed_spec(), "engram_spec": engram_spec(),
        "variant_specs": {a: variant_spec(a) for a in NEW_ARMS},
        "efficiency_spec": efficiency_spec(), "arms_in_summary": arms,
        "eval_sources": ev_src, "ref_check": {
            "ok": refs["ok"],
            "ref_evals": {k: {"sha256": v["sha256"], "match": v["match"]}
                          for k, v in refs["ref_evals"].items()},
            "e3_parent_hashes": refs["e3_parent_hashes"]},
        "arms": {},
    }
    for arm in arms:
        ev, tr = evs[arm], trains.get(arm)
        if arm in E3_REFS:
            desc = dict(REF_DESC[arm])
        else:
            desc = {"status": "NEW_E3B_ARM", "layout": "engram", "kind": "engram",
                    "replay_mode": "engram", "variant": ARM_ENGRAM[arm]["variant"]}
        pb = analytic_param_breakdown(arm)
        res["arms"][arm] = {
            **desc,
            "params": ev.get("params"), "added_params": ev.get("added_params"),
            "param_breakdown": pb, "flops_per_token": flops_per_token(arm)["total"],
            "checkpoint_sha256": ev.get("checkpoint_sha256"),
            "train": ({"completed": tr.get("completed"), "step": tr.get("step"),
                       "target_steps": tr.get("target_steps"),
                       "tokens_seen": tr.get("tokens_seen"),
                       "train_seconds": tr.get("train_seconds"),
                       "tok_per_s": tr.get("tok_per_s"),
                       "peak_vram_mib": tr.get("peak_vram_mib"),
                       "train_tail_ce": _tail_train_ce(tr)} if tr else None),
            "conditions": {c: ev["conditions"][c]["summary"] for c in ev["conditions"]},
            "engram_stats_eval": ev["conditions"]["true"].get("engram_stats_eval"),
            "eval_elapsed_s": ev.get("elapsed_s"),
        }

    prim = primary_family(evs, PRIMARY)
    sec_fams = {a: primary_family(evs, a) for a in SECONDARY_ARMS}
    gate = learnability_gate(evs, trains)
    rets = {a: retention_guard(evs, a) for a in NEW_ARMS}
    res["primary_family"] = {
        "arm": PRIMARY,
        "endpoint": ("co-primary (Holm m=2): E-A held-out dev `true` top-1 vs parent "
                     "e3-engram-replay; E-B `slow_only` top-1 vs matched-extra-token "
                     "e3-engram-matched with winner >= 25% floor. 4,096 queries / 512 "
                     "episodes, chance 12.5%."),
        "holm_m": HOLM_M, "comparisons": prim,
    }
    res["secondary_families"] = {
        a: {"arm": a, "holm_m": HOLM_M, "comparisons": sec_fams[a],
            "note": "SECONDARY/EXPLORATORY mechanism arm (not the confirmatory family)"}
        for a in SECONDARY_ARMS}
    res["learnability_gate"] = gate
    res["retention_guard"] = rets
    res["retention_guard_primary"] = rets[PRIMARY]

    # ---- secondary descriptive comparisons (not confirmatory)
    sec = {}
    def _sec(a, b, cond):
        if a in evs and b in evs and cond in evs[a]["conditions"] and cond in evs[b]["conditions"]:
            pt = _pair_test(evs[a], evs[b], cond, "top1")
            _mark_cleared(pt)
            sec[f"{a}_vs_{b}__{cond}"] = pt
    for arm in NEW_ARMS:
        for b in (PLAIN_REF, DENSE_REF, REF_REPLAY, REF_MATCHED):
            _sec(arm, b, "true")
            if b == REF_MATCHED:
                _sec(arm, b, "slow_only")
                _sec(arm, b, "fast_only")
            if b == REF_REPLAY:
                _sec(arm, b, "slow_only")
            for c in ("noisy_key", "mask_key", "shuffled_memory", "no_write"):
                _sec(arm, b, c)
    _sec(DENSE_REF, PLAIN_REF, "true")
    for arm in arms:
        ev = evs[arm]
        for c in ("shuffled_memory", "no_write", "mask_key", "noisy_key"):
            if c in ev["conditions"]:
                pt = e2c.paired_primary_test_fast(
                    _rows_for(ev, "true", "top1"), _rows_for(ev, c, "top1"),
                    field="correct", cluster_key="book", n_boot=N_BOOT, seed=1234)
                _mark_cleared(pt)
                sec[f"{arm}_true_vs_{c}"] = pt
        if arm in ENGRAM_ARMS:
            for c in ("slow_only", "fast_only", "gateoff"):
                if c in ev["conditions"] and c != "true":
                    pt = e2c.paired_primary_test_fast(
                        _rows_for(ev, "true", "top1"), _rows_for(ev, c, "top1"),
                        field="correct", cluster_key="book", n_boot=N_BOOT, seed=1234)
                    _mark_cleared(pt)
                    sec[f"{arm}_true_vs_{c}"] = pt
    res["secondary"] = sec

    gate_passed = bool(gate.get("any_learnable")) and bool(gate.get("crit_iv_plain_ref_at_floor", True))
    if budget == FAST:
        reading = classify_fast_reading(gate_passed)
        detail = {"primary": "not read at fast (fast is a 1.23M-token smoke; the E3 fast "
                             "reference replay arm is already at 100%)",
                  "secondary": {a: "not read at fast" for a in SECONDARY_ARMS}}
    else:
        core_primary = arm_reading(prim, gate_passed, rets[PRIMARY]["healthy"], PRIMARY)
        sec_readings = {
            a: f"SECONDARY_{a}_{arm_reading(sec_fams[a], gate_passed, rets[a]['healthy'], a)}"
            for a in SECONDARY_ARMS}
        if not gate_passed:
            reading = "TASK_NOT_LEARNED_AT_MID"
        elif core_primary == "DETACH_RESTORES_BOTH":
            reading = core_primary
        else:
            hit = [a for a, rd in sec_readings.items()
                   if rd.endswith("_DETACH_RESTORES_BOTH")]
            reading = ("SECONDARY_ARM_CLEARS_BOTH_NEEDS_REPLICATION" if hit else core_primary)
        detail = {"primary_core": core_primary, "secondary": sec_readings}
    res["verdict"] = {
        "budget_verdict": EVIDENCE_LABEL[budget],
        "fast_gate_passed": gate_passed,
        "fast_verdict": classify_fast_reading(gate_passed),
        "reading": reading,
        "detail": detail,
        "policy": ("co-primary comparisons cleared only if diff>0 AND 512-episode cluster "
                   "bootstrap 95% CI excludes 0 AND query paired bootstrap 95% CI excludes 0 "
                   "AND exact two-sided McNemar Holm-adjusted p<.05 (Holm m=2 within the "
                   "family); E-B also requires the arm's slow_only >= 25% (2x chance floor). "
                   "Fast is a 1.23M-token smoke (NOT semantic evidence); if the fast "
                   "learnability gate fails, no mid is run -> TASK_NOT_LEARNED_AT_FAST."),
    }
    res["_jsonable_marker"] = True
    res = _jsonable(res)
    out_json.write_text(json.dumps(res, indent=1), encoding="utf-8")
    md = _render_md(res, evs)
    out_md.write_text(md, encoding="utf-8")
    print(f"[p8-2l-e3b-summarize] {budget}: reading={reading} gate={gate_passed} "
          f"wrote {out_json.name} + {out_md.name}", flush=True)
    return res


def _render_md(res, evs):
    L = []
    A = L.append
    b = res["budget"]
    A(f"# E3b stabilized engram replay (detach/freeze fast engram) — budget `{b}` (card {CARD})")
    A("")
    A(f"_created {res['created_utc']} - single seed 20261224 - 2L/8k skeleton - "
      f"local only (fast); parent E3 refs read-only_")
    A("")
    A(f"**Evidence class:** {res['evidence_label']}")
    A("")
    v = res["verdict"]
    A("## Verdict")
    A("")
    A(f"- budget verdict: **{b}**")
    A(f"- reading: **{v['reading']}**")
    A(f"- pre-registered fast learnability gate: **{'PASSED' if v['fast_gate_passed'] else 'FAILED'}** "
      f"({v['fast_verdict']})")
    ret = res["retention_guard"]
    for arm, r in ret.items():
        A(f"- retention guard [{arm}]: **{r.get('healthy')}** (true={r.get('true_top1')}, "
          f"fast_only={r.get('fast_only_top1')}, slow_only={r.get('slow_only_top1')}, "
          f"no_write={r.get('no_write_top1')}, mask={r.get('mask_key_top1')}, "
          f"shuffled={r.get('shuffled_memory_top1')})")
    A(f"- reading detail: {json.dumps(v['detail'])}")
    A("")
    A("## Mechanism variants (which tensors are frozen/detached; 0 new parameters)")
    A("")
    A("| arm | role | stop-gradient in slow readout | slow-term CE gradient reaches | "
      "slow-term CE gradient zero |")
    A("|---|---|---|---|---|")
    for arm, sp in res["variant_specs"].items():
        if not isinstance(sp, dict) or sp.get("variant") is None:
            continue
        A(f"| {arm} | {sp['role']} | {'; '.join(sp['stop_gradient']) or 'none (E3 coupling)'} | "
          f"{', '.join(sp['slow_term_gradient_reaches'])} | "
          f"{', '.join(sp['slow_term_gradient_zero'])} |")
    A("")
    A("- Inner replay (`_replay`) is inherited unchanged from E3 in every arm (targets "
      "detached; R=2 inner SGD steps on w2 only; bank keys/vals/occ/util bitwise unchanged, "
      "verified by tests + audit `replay_invariance`).")
    A("- E3 reference arms (`2l-p0`, `2l-p1`, `e3-engram-replay`, `e3-engram-matched`) are "
      "read-only E3 artifacts (sha256-verified).")
    A("")
    A("## Task and mechanism")
    A("")
    tb = res["taskbed_spec"]
    en = res["engram_spec"]
    A(f"- synthetic associative recall identical to E3: {tb['n_pairs']} key->value pairs "
      f"written in chunk 0 (single-token keys from {tb['key_symbols']} symbols, values uniform "
      f"from {tb['value_symbols']} symbols, fresh mapping per episode); {tb['q_per_ep']} "
      f"queries in chunk 1 after a {tb['gap_distance']}-token cross-boundary memory gap; "
      f"chance top-1 = {tb['chance_top1']}.")
    A(f"- fast engram bank: {en['n_slots']} slots, sparse key d_k={en['dk']} top-k={en['kwta']} "
      f"(support fraction {en['kwta'] / en['dk']:.4f}), value d_v={en['dv']}, top-{en['topk_read']} "
      f"read, K={en['cleanup_k']} cleanup readout, content-feature gate; novelty alloc rule "
      f"tau={en['tau_alloc']}.")
    A(f"- slow consolidation: utility-weighted replay (utility = novelty at write), "
      f"R={en['replay_steps']} inner SGD steps lr={en['replay_lr']} on per-episode low-rank "
      f"adapter rank {en['slow_rank']} over a fixed random basis ({en['slow_rank']}x{en['dv']} "
      f"= {en['slow_rank'] * en['dv']} floats/episode).")
    A("- matched-extra-token control (E3 ref): identical layer/params/capacity and replay "
      "steps, but replay targets a FIXED random key->value mapping (no content replay).")
    A("")
    A("## Arms and efficiency")
    A("")
    A("| arm | status | variant | replay | params | added | FLOPs/tok | train s | tok/s | peak VRAM MiB |")
    A("|---|---|---|---|---|---|---|---|---|---|")
    for arm, rec in res["arms"].items():
        tr = rec.get("train") or {}
        A(f"| {arm} | {rec['status']} | {rec.get('variant')} | {rec['replay_mode']} | "
          f"{rec['params']} | {rec['added_params']} | {rec['flops_per_token']} | "
          f"{tr.get('train_seconds')} | {tr.get('tok_per_s')} | {tr.get('peak_vram_mib')} |")
    eff = res["efficiency_spec"]
    A("")
    A(f"- efficiency accounting: added params {eff['engram_added_params']} (all E3b variants "
      f"+0 vs E3) vs dense parent plastic {eff['dense_parent_added_params']} "
      f"(x{eff['dense_parent_added_params'] / max(eff['engram_added_params'], 1):.2f} fewer); "
      f"added FLOPs/token {eff['engram_flops_per_token_amortized']} "
      f"({eff['engram_flops_breakdown_per_token']}) vs dense parent plastic "
      f"{eff['dense_parent_plastic_flops_per_token']} "
      f"(ratio {eff['engram_added_flops_ratio_vs_dense_plastic']}); total FLOPs/token "
      f"{eff['engram_total_flops_per_token']} vs dense parent {eff['dense_parent_total_flops_per_token']}.")
    A(f"- e3b-replay-signal adds the training-only separation anchor: "
      f"+{eff['sep_added_flops_per_token_signal']} analytic FLOPs/token "
      f"(total {eff['signal_total_flops_per_token']}); eval loss is CE only.")
    A(f"- state: fast bank capacity {eff['engram_fast_bank_state_floats_capacity']} floats "
      f"(active 8 slots {eff['engram_fast_bank_state_floats_active_8slots']}), slow "
      f"consolidated state {eff['engram_slow_state_floats_per_episode']} floats/episode, "
      f"fixed basis {eff['engram_fixed_basis_floats']} floats; dense parent fast state "
      f"{eff['dense_parent_fast_state_floats']} floats.")
    A("")
    A("## Condition table (top-1 accuracy; chance 12.5%)")
    A("")
    conds = []
    for arm, rec in res["arms"].items():
        for c in rec["conditions"]:
            if c not in conds:
                conds.append(c)
    A("| arm | " + " | ".join(conds) + " |")
    A("|---" * (len(conds) + 1) + "|")
    for arm, rec in res["arms"].items():
        A(f"| {arm} | " + " | ".join(
            f"{100 * rec['conditions'][c]['top1_acc']:.2f}%" if c in rec["conditions"] else "-"
            for c in conds) + " |")
    A("")
    A("## Key-separation diagnostics (mean pairwise cosine of write/bank keys; new arms only; "
      "E3 refs predate this diagnostic)")
    A("")
    A("| arm | write_key_pair_cos (dense pre-top-k) | bank_key_pair_cos (post-top-k occupied) | "
      "write_novelty | write_max_sim_pre | read_s_max | slow_scale |")
    A("|---|---|---|---|---|---|---|")
    for arm, rec in res["arms"].items():
        st = rec.get("engram_stats_eval") or {}
        A(f"| {arm} | {st.get('engram.write_key_pair_cos', '-')} | "
          f"{st.get('engram.bank_key_pair_cos', '-')} | {st.get('engram.write_novelty', '-')} | "
          f"{st.get('engram.write_max_sim_pre', '-')} | {st.get('engram.read_s_max', '-')} | "
          f"{st.get('engram.slow_scale', '-')} |")
    A("")

    def _family_table(title, fam, m):
        A(f"## {title} (Holm m={m}; cleared iff diff>0, both CIs exclude 0, Holm p<.05; "
          f"informative gain additionally requires winner >= 2x chance = 25%)")
        A("")
        A("| comparison | condition | n | A | B | diff pp | cluster CI pp | task CI pp | "
          "McNemar p | Holm p | cleared | above floor | informative |")
        A("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for kk, r in fam.items():
            A(f"| {r['comparison']} | {r['condition']} | {r['n']} | {100 * r['a_acc']:.2f}% | "
              f"{100 * r['b_acc']:.2f}% | {r['diff_pp']:+.2f} | "
              f"{_fmt_ci(r['cluster_bootstrap_pooled_ci_pp'])} | "
              f"{_fmt_ci(r['task_bootstrap_ci_pp'])} | {r['mcnemar_exact_p']:.6g} | "
              f"{r['holm_adjusted_p']:.6g} | **{r['cleared_gain']}** | "
              f"{r.get('above_floor_2x_chance')} | {r.get('informative_gain')} |")
        A("")
    _family_table(f"Co-primary family — primary arm `{PRIMARY}`",
                  res["primary_family"]["comparisons"], res["primary_family"]["holm_m"])
    for a, fam in res["secondary_families"].items():
        _family_table(f"Secondary/exploratory family — arm `{a}`", fam["comparisons"],
                      fam["holm_m"])
    A("## Learnability gate (pre-registered; new arms)")
    A("")
    A("| arm | tail CE | true | shuffled | no_write | crit i | true vs shuffled (diff pp, p) | "
      "crit ii | crit iii | learnable |")
    A("|---|---|---|---|---|---|---|---|---|---|")
    for arm, g in res["learnability_gate"].items():
        if arm in ("any_learnable", "plain_ref_true", "crit_iv_plain_ref_at_floor") or not isinstance(g, dict):
            continue
        A(f"| {arm} | {g['train_tail_ce']} | {100 * g['true_top1']:.2f}% | "
          f"{100 * g['shuffled_memory_top1']:.2f}% | {100 * g['no_write_top1']:.2f}% | "
          f"{g['crit_i_performance_or_train_ce']} | {g['true_vs_shuffled']['diff_pp']:+.2f}, "
          f"{g['true_vs_shuffled']['mcnemar_p']:.6g} | {g['crit_ii_genuine_memory']} | "
          f"{g['crit_iii_no_write_selectivity']} | {g['learnable']} |")
    lg = res["learnability_gate"]
    A("")
    A(f"- plain no-state E3 ref `2l-p0` true top-1: {lg.get('plain_ref_true')} "
      f"(crit iv at floor <= 20%: {lg.get('crit_iv_plain_ref_at_floor')})")
    A("")
    A("## Retention guard (per new arm, pre-registered)")
    A("")
    A("| arm | true | fast_only | slow_only | no_write | mask_key | noisy_key | shuffled | "
      "true>shuffled p | slow vs fast_only no-harm | gate selectivity | healthy |")
    A("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for arm, r in res["retention_guard"].items():
        A(f"| {arm} | {100 * r['true_top1']:.2f}% | {100 * r['fast_only_top1']:.2f}% | "
          f"{100 * r['slow_only_top1']:.2f}% | {100 * r['no_write_top1']:.2f}% | "
          f"{100 * r['mask_key_top1']:.2f}% | {100 * r['noisy_key_top1']:.2f}% | "
          f"{100 * r['shuffled_memory_top1']:.2f}% | {r['true_vs_shuffled_mcnemar_p']:.6g} | "
          f"{r['slow_vs_fast_only_noharm']} | {r['gate_selectivity_ok']} | **{r['healthy']}** |")
    A("")
    A("## Secondary / controls (descriptive, not confirmatory)")
    A("")
    A("| comparison | n | A | B | diff pp | cluster CI pp | McNemar p | direction |")
    A("|---|---|---|---|---|---|---|---|")
    for kk, r in res["secondary"].items():
        A(f"| {kk} | {r['n']} | {100 * r['a_acc']:.2f}% | {100 * r['b_acc']:.2f}% | "
          f"{r['diff_pp']:+.2f} | {_fmt_ci(r['cluster_bootstrap_pooled_ci_pp'])} | "
          f"{r['mcnemar_exact_p']:.6g} | {r['direction']} |")
    A("")
    A("## Notes")
    A("")
    A("- `slow_only_matched` (engram arms only) is the E3 post-hoc diagnostic carried over: "
      "slow-only readout direction rescaled to the fast readout amplitude (training unaffected).")
    A("- The floor guard (`above_floor_2x_chance` / `informative_gain`, winner >= 25%) is "
      "carried over from E3; a formally cleared comparison between two floor-level arms is "
      "reported as uninformative, not as support.")
    A("- All E3b constants (three variants with exact frozen/detached tensors, taskbed, "
      "engram geometry, arms, budgets, co-primary endpoints, Holm m=2 families, learnability "
      "gate, verdict rules) were fixed in `plastic_8k_2l_e3b.py` + "
      "`configs/plastic_8k_2l_e3b.json` + `plastic_8k_2l_e3b_protocol.md` before any fast or "
      "exploratory-mid training.")
    A("- E3 reference arms and their eval JSONs are read-only (sha256 verified in `ref_check`); "
      "E3 parent module/config/protocol hashes were verified unchanged in audit.")
    A("- No text data is used (no frozen ruler, no text NTP in the mix); frozen v1/v2 task files "
      "are never opened; frozen v1 meta sha check (013f9f75d411f01f) is part of audit.")
    A("- Fast is a 300-step smoke/learnability gate only (NOT semantic evidence); exploratory "
      "mid (if run) is 4,883 steps = 20,000,768 tokens in an isolated snapshot, single seed, "
      "NOT pre-registered evidence.")
    A("")
    return "\n".join(L) + "\n"


# ====================================================================== smoke/sanity
def smoke_cmd(args=None):
    device = p8.device_of(getattr(args, "device", None) if args else None)
    arms = list(NEW_ARMS)
    out = {}
    SMOKE_DIR.mkdir(parents=True, exist_ok=True)
    for arm in arms:
        p8.seed_all(SEED)
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        model, cfg = build_model(arm, seed=SEED, device=device)
        opt = torch.optim.AdamW(model.parameters(), lr=p8.LR, betas=(p8.BETA1, p8.BETA2),
                                weight_decay=p8.WD)
        t0 = time.time()
        losses = []
        for s in range(4):
            opt.zero_grad(set_to_none=True)
            x_np, gold_np, _ = e3.build_train_batch(s)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                enabled=device.type == "cuda"):
                loss, info = e3b_step_loss(model, x_np, gold_np, device)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), p8.GRAD_CLIP)
            opt.step()
            losses.append(float(info["ce_task"]))
        dt = time.time() - t0
        peak = None
        if device.type == "cuda":
            peak = round(int(torch.cuda.max_memory_allocated()) / 1048576.0, 1)
            torch.cuda.empty_cache()
        rec = {"arm": arm, "variant": ARM_ENGRAM[arm]["variant"], "device": str(device),
               "params": model.num_params(), "added_params": model.n_added_params(),
               "step_seconds": round(dt / 4.0, 3), "peak_vram_mib": peak, "losses": losses,
               "finite": bool(all(math.isfinite(v) for v in losses)),
               "flops_per_token": flops_per_token(arm), "config": cfg}
        out[arm] = rec
        (SMOKE_DIR / f"{arm}.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
        print(f"[p8-2l-e3b-smoke] {arm}: step_s={rec['step_seconds']} peak_mib={peak} "
              f"losses={[round(v, 3) for v in losses]}", flush=True)
        del model, opt
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return out


def sanity_cmd(args=None):
    """Tiny CPU sanity per new arm: loss decrease, bank write/retrieval, replay, gradients."""
    ART.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")
    x_np, gold_np, eps = e3.build_train_batch(0)
    out = {"schema": "plastic_8k_2l_e3b_sanity_v1", "created_utc": _now_utc(),
           "card_e3b": CARD, "arms": {}}
    for arm in NEW_ARMS:
        p8.seed_all(SEED)
        model, cfg = build_model(arm, tiny=True, seed=SEED, device=device)
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(p8.BETA1, p8.BETA2))
        losses = []
        gn = {}
        for s in range(12):
            opt.zero_grad(set_to_none=True)
            loss, info = e3b_step_loss(model, x_np, gold_np, device)
            loss.backward()
            if s == 0:
                gn = {k: round(float(v.grad.norm()), 6) for k, v in model.named_parameters()
                      if v.grad is not None and ("engram" in k)}
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(info["ce_task"]))
        model.eval()
        with torch.no_grad():
            ep = eps[0]
            xs = torch.from_numpy(ep["x"]).long().unsqueeze(0)
            _l0, _h0, st0, ls0 = model.forward_chunk(xs[:, :CTX], state=None)
            est0 = ls0["engram"]
            _l1, _h1, st1, ls1 = model.forward_chunk(xs[:, CTX:], state=st0)
            est1 = ls1["engram"]
            engr = st0["engram"]
            active = float(engr["occ"].sum())
            keys = engr["keys"][0]
            supp = (keys.abs() > 1e-8).float().sum(-1)
            cos = keys @ keys.T
            off = cos[~torch.eye(keys.shape[0], dtype=torch.bool)]
            w2 = engr["w2"][0]
            q = engr["keys"][0]
            feat = q @ (model.engram.slow_w1.detach())
            pred = feat @ w2
            coslv = ((pred * engr["vals"][0]).sum(-1) /
                     (pred.norm(dim=-1) * engr["vals"][0].norm(dim=-1) + 1e-8))
        rec = {
            "variant": ARM_ENGRAM[arm]["variant"], "tiny_cfg": cfg,
            "losses": [round(v, 4) for v in losses], "loss_first": round(losses[0], 4),
            "loss_last": round(losses[-1], 4),
            "loss_decreased": bool(losses[-1] < losses[0]),
            "grad_norm_engram_first_step": gn,
            "bank_writes": int(est0["n_writes"]), "bank_alloc": int(est0["n_alloc"]),
            "bank_overwrite": int(est0["n_overwrite"]), "bank_active_slots": active,
            "key_support_mean": round(float(supp[:N_PAIRS].mean()), 3),
            "pairwise_bank_key_cos_mean": round(float(off.mean()), 5),
            "write_key_pair_cos": round(float(est0.get("write_key_pair_cos", float("nan"))), 5),
            "bank_key_pair_cos": round(float(est0.get("bank_key_pair_cos", float("nan"))), 5),
            "slow_w2_norm": round(float(engr["w2"].norm()), 5),
            "slow_readout_cos_to_stored_values": round(float(coslv.mean()), 5),
            "read_gate_true_cue": round(float(est1.get("read_gate", float("nan"))), 5),
            "read_s_max_true_cue": round(float(est1.get("read_s_max", float("nan"))), 5),
            "replay_mse": round(float(est0.get("replay_mse", float("nan"))), 5),
            "replay_cos": round(float(est0.get("replay_cos", float("nan"))), 5),
            "first_step_stats": info["stats"],
        }
        out["arms"][arm] = rec
        print(f"[p8-2l-e3b-sanity] {arm}: losses {rec['loss_first']} -> {rec['loss_last']} "
              f"writes={rec['bank_writes']} alloc={rec['bank_alloc']} slow_cos="
              f"{rec['slow_readout_cos_to_stored_values']} keycos={rec['write_key_pair_cos']}",
              flush=True)
        del model
    SANITY_PATH.write_text(json.dumps(_jsonable(out), indent=1), encoding="utf-8")
    return out


def layout_table():
    rows = []
    for arm in ARMS:
        pb = analytic_param_breakdown(arm)
        fl = flops_per_token(arm)
        rows.append({"arm": arm, "variant": (ARM_ENGRAM[arm]["variant"] if arm in ARM_ENGRAM else None),
                     "params": pb["total"],
                     "added": pb.get("engram", pb.get("plastic", 0)),
                     "flops_per_token": fl["total"]})
    print(json.dumps({"arms": rows, "efficiency_spec": efficiency_spec()}, indent=1))
    return rows


def main():
    ap = argparse.ArgumentParser(description="E3b stabilize engram replay")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("snapshot-mid")
    p.add_argument("--force", action="store_true")

    sub.add_parser("refs")
    sub.add_parser("audit")
    sub.add_parser("probe")
    sub.add_parser("layout")
    sub.add_parser("gradprobe")

    p = sub.add_parser("train")
    p.add_argument("--arm", required=True)
    p.add_argument("--budget", default=DEFAULT_BUDGET)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--max-seconds", type=float, default=None)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--log-every", type=int, default=None)
    p.add_argument("--tiny", action="store_true")
    p.add_argument("--device", default=None)
    p.add_argument("--out-dir", default=None)

    p = sub.add_parser("eval")
    p.add_argument("--arm", required=True)
    p.add_argument("--budget", default=DEFAULT_BUDGET)
    p.add_argument("--plug", default=None)
    p.add_argument("--ckpt", default=None)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default=None)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--force", action="store_true")

    p = sub.add_parser("summarize")
    p.add_argument("--budget", default=DEFAULT_BUDGET)
    p.add_argument("--arms", default=None)

    p = sub.add_parser("smoke")
    p.add_argument("--device", default=None)

    p = sub.add_parser("sanity")
    p.add_argument("--device", default=None)

    args = ap.parse_args()
    if args.cmd == "snapshot-mid":
        snapshot_mid_cmd(args)
    elif args.cmd == "refs":
        refs_cmd(args)
    elif args.cmd == "audit":
        audit_cmd(args)
    elif args.cmd == "probe":
        probe_cmd(args)
    elif args.cmd == "layout":
        layout_table()
    elif args.cmd == "gradprobe":
        gradprobe_cmd(args)
    elif args.cmd == "train":
        train_cmd(args)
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
