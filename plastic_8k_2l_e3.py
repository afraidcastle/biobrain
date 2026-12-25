"""plastic_8k_2l_e3.py — E3: engram-based two-system replay-consolidation loop.

Card t_ae000ebd. Isolated add-on over frozen parents `plastic_8k.py` (t_b68d52d0),
`plastic_8k_2l.py` (t_247094ac), `plastic_8k_2l_e2.py` (t_f70a94e0) and
`plastic_8k_2l_e2c.py` (t_7da4e6d9, stats helpers imported read-only; no parent file is
modified). Pre-registered in `engram_replay_consolidation_protocol.md` +
`configs/plastic_8k_2l_e3.json` BEFORE any fast/exploratory-mid training.

Two-system mechanism (not a dense per-head fast-weight matrix):
  FAST system — sparse, slot-based, content-addressed engram bank (EngramLayer):
    * allocate/write: at a content-triggered write position (value token preceded by a key
      token), sparse high-d key code (d_k=512, top-k=16, softplus+L2, E2 winner geometry)
      from the key token embedding; value code (d_v=64, L2) from the value token embedding;
      novelty-gated slot allocation (max cosine to occupied slots < tau_alloc=0.5 -> allocate
      first free / lowest-utility slot; else overwrite the most similar slot); bank N=32 slots;
      allocation/overwrite/novelty statistics recorded.
    * retrieve/reactivate: at every key token position a query key code (same sparse encoder)
      is read over the bank by top-2 cosine similarity + temperature softmax, K=3 cleanup /
      pattern-completion readout steps (E2: K=3 helps sparse512), and a content-feature gate
      (s_max, margin, s_max*occupancy -> gate MLP; no scalar bias gate) weights the readout;
      the readout enters the residual stream through W_out (d_v -> d_model).
  SLOW system — consolidation by utility-weighted replay of stored engrams:
    * after the write chunk, replay draws the stored engram entries with utility weights
      (utility = novelty at write = clamp(1 - max_sim_before_write); priority-weighted MSE)
      and performs R=2 inner-loop gradient steps on a small per-episode low-rank slow adapter
      W2 (rank 16 on a fixed random basis W1 d_k->16); consolidated state = 16 x 64 = 1,024
      floats per episode. The fast buffer is NOT dumped at eval: `slow_only` probe disables
      the fast read (gate/fast readout off) and reads consolidated slow weights only.
  Matched-extra-token control (`e3-engram-matched`): identical skeleton/engram layer/params/
  fast bank and the same replay steps/samples/compute, but replay targets are a FIXED random
  key->value mapping instead of the episode's stored engrams (no content replay).

Taskbed (learnability-gated controlled associative recall, 512 tokens = 2 chunks of 256):
  chunk 0: pos 0 WRITE_MARK; pos 1..16: N=8 pairs [key, value] (single-token keys from 8
           symbols, values uniform from 8 symbols, fresh random mapping per episode);
           pos 17..255 filler -> 8 written pairs, 240-token cross-chunk memory gap (the last
           value at pos 16, the first cue key at chunk-1 local pos 1; chunk-local attention
           cannot cross the chunk boundary).
  chunk 1: pos 0..23: Q=8 queries [CUE_MARK, key, SENT] (one per written pair, shuffled);
           gold = the pair's value token, supervised next-token at the key position (local
           pos 1,4,...,22); pos 24..255 filler. 8 supervised tokens/episode, 64/step.
  Train cue mixture true 0.70 / noisy_key 0.15 / mask_key 0.15. Dev conditions: true,
  noisy_key, mask_key, shuffled_memory (written values cyclically deranged), random_write
  (written values re-drawn uniform), no_write (chunk 0 write phase removed), wrong_value
  (true predictions scored against rolled gold), plus slow_only / fast_only / gateoff.

Arms (2 new + 2 reused parent definitions, all from scratch on the identical stream, seed
20261224, same data/order/loss/optimizer/budget; old parents untouched):
  2l-p0               reused plain 2L/8k (no memory)             6,786,816 params
  2l-p1               reused dense fast-weight parent (bio fill) 7,574,800 params
  e3-engram-replay    NEW primary: engram bank + engram replay    7,068,394 params
  e3-engram-matched   NEW matched-extra-token control (random replay, same compute)

Budgets: fast 300 steps x 4,096 = 1,228,800 tokens (pre-registered smoke, learnability gate;
label FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE); exploratory mid 4,883 steps x 4,096 =
20,000,768 tokens (EXPLORATORY, NOT pre-registered, isolated snapshot; run only if the fast
learnability gate passes).

Subcommands
  snapshot-mid  write isolated mid snapshot (hashes + code copy)
  audit         layout/train-dev/probe/leakage audit -> runs/plastic_8k_2l_e3/audit_2l_e3.json
  probe         no-state predictability probe -> runs/plastic_8k_2l_e3/probe_e3.json
  train         --arm <arm> --budget fast|mid [--resume] [--max-seconds S] [--max-steps N]
  eval          --arm <arm> --budget ... [--plug fast_off|slow_off|gateoff]
  summarize     --budget fast|mid [--arms ...] -> plastic_8k_2l_e3_results_<budget>.{json,md}
  smoke         4-step GPU smoke per arm (timing/VRAM) -> runs/plastic_8k_2l_e3/smoke/
  sanity        tiny loss-decrease + bank/replay/grad checks -> runs/.../sanity.json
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
import stats_conventions as sc  # noqa: E402

# --------------------------------------------------------------------- constants
CARD = "t_ae000ebd"
PARENT_CARD_2L = m2.CARD_2L          # t_247094ac
E2_CARD = "t_dfc29030"
E2B_CARD = e2.CARD                    # t_f70a94e0
E2C_CARD = e2c.CARD                   # t_7da4e6d9
PROTOCOL = "engram_replay_consolidation_protocol.md"

ART = ROOT / "runs" / "plastic_8k_2l_e3"
FAST_DIR = ART / "fast"
MID_DIR = ART / "exploratory_mid_snapshot"
SMOKE_DIR = ART / "smoke"
SANITY_PATH = ART / "sanity.json"
AUDIT_PATH = ART / "audit_2l_e3.json"
PROBE_PATH = ART / "probe_e3.json"
CONFIG_MIRROR = ROOT / "configs" / "plastic_8k_2l_e3.json"

VOCAB, CTX, D_MODEL, N_LAYERS = m2.VOCAB, m2.CTX, m2.D_MODEL, m2.N_LAYERS
SEED = m2.SEED                        # 20261224
TRAIN_SEED = 20261224
DEV_SEED = 20261225
SPLIT_TAGS = {"train": 101, "dev": 201}

# ---- taskbed layout (512 tokens = 2 chunks of 256) ----
EP_LEN = 512
EP_CHUNKS = EP_LEN // CTX             # 2
EPISODES_PER_STEP = 8
TOKENS_PER_STEP = EPISODES_PER_STEP * EP_LEN   # 4096
N_PAIRS = 8
N_KEY_SYMBOLS = 8
N_VAL_SYMBOLS = 8
PAIR_LEN = 2                          # [key, value]
WRITE_MARK_POS = 0
WRITE_START = 1
WRITE_END = WRITE_START + N_PAIRS * PAIR_LEN - 1   # 16 (last value token)
CUE_START = CTX                       # 256 (chunk-1 local pos 0)
Q_PER_EP = N_PAIRS                    # 8 queries
Q_LEN = 3                             # [CUE_MARK, key, SENT]
CUE_END = CUE_START + Q_PER_EP * Q_LEN - 1         # 279
FILLER_GAP_TOKENS = CUE_START - WRITE_END - 1      # 239 filler between write and cue
GAP_DISTANCE = (CUE_START + 1) - WRITE_END         # first cue key (257) - last value (16) = 241

# ---- synthetic symbol table (ids inside vocab 8192, pairwise disjoint) ----
KEY_IDS = list(range(6000, 6000 + N_KEY_SYMBOLS))
VALUE_IDS = list(range(6100, 6100 + N_VAL_SYMBOLS))
FILL_ID = 6200
WRITE_MARK_ID = 6300
CUE_MARK_ID = 6301
ASK_MARK_ID = 6302
MASK_PARTIAL_ID = 6303
SENT_ID = 6304
CUE_TRAIN_PROBS = (0.70, 0.15, 0.15)   # true, noisy_key, mask_key
CUE_MODES = ("true", "noisy_key", "mask_key")
DEV_CONDITIONS = ("true", "noisy_key", "mask_key", "shuffled_memory", "random_write",
                  "no_write")
PLUG_CONDITIONS = ("slow_only", "fast_only", "gateoff")
CHANCE_TOP1 = 1.0 / N_VAL_SYMBOLS      # 0.125
# supervised answer positions (chunk-1 local): key position of each query
LOSS_GLOBAL = [CUE_START + j * Q_LEN + 1 for j in range(Q_PER_EP)]
LOSS_LOCAL = [p - CTX for p in LOSS_GLOBAL]        # 1,4,...,22
assert all(0 <= p < CTX for p in LOSS_LOCAL)

DEV_EPISODES = 512
N_BOOT = 4000
HOLM_M = 4

# ---- engram geometry (pre-registered: E2 winner sparse high-d d=512 / k=16) ----
EN_DK = 512
EN_KWTA = 16
EN_DV = 64
EN_SLOTS = 32
EN_TOPK_READ = 2
EN_TEMP = 0.1
EN_CLEANUP_K = 3
EN_GATE_HIDDEN = 8
EN_SLOW_RANK = 16
EN_REPLAY_STEPS = 2
EN_REPLAY_LR = 1.0
EN_W1_STD = 0.1
EN_TAU_ALLOC = 0.5
EN_TAU_OVERWRITE = 0.5
SLOW_SCALE_INIT = 0.1
# matched-extra-token control: fixed random mapping (same alphabet, same 8 pairs/compute)
MATCHED_KEYS = [KEY_IDS[i] for i in range(N_PAIRS)]
MATCHED_VALUES = [VALUE_IDS[i] for i in (5, 0, 7, 2, 4, 1, 6, 3)]
assert len(MATCHED_KEYS) == len(MATCHED_VALUES) == N_PAIRS

# ---- budgets ----
FAST, MID, DEFAULT_BUDGET = "fast", "mid", "fast"
N_MID_STEPS = 4883
BUDGETS = {
    FAST: {"steps": 300, "warmup": 30, "ckpt_every": 100, "log_every": 25,
           "tokens_total": 300 * TOKENS_PER_STEP},
    MID: {"steps": N_MID_STEPS, "warmup": 300, "ckpt_every": 250, "log_every": 50,
          "tokens_total": N_MID_STEPS * TOKENS_PER_STEP},
}
EVIDENCE_LABEL = {
    FAST: ("FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE — 300 steps x 4,096 = 1,228,800 tokens "
           "(0.17 tok/param, far below any capability budget); plumbing/learnability smoke "
           "only, NOT semantic evidence about engrams."),
    MID: ("EXPLORATORY_MID_NOT_PREREGISTERED — 4,883 steps x 4,096 = 20,000,768 tokens, "
          "isolated snapshot, single seed 20261224; directional probe only, NOT "
          "pre-registered evidence."),
}

# ---- arms ----
NEW_ARMS = ("e3-engram-replay", "e3-engram-matched")
REUSED_DEFS = ("2l-p0", "2l-p1")
ARMS = ("2l-p0", "2l-p1", "e3-engram-replay", "e3-engram-matched")
ENGRAM_ARMS = ("e3-engram-replay", "e3-engram-matched")
PRIMARY = "e3-engram-replay"
MATCHED = "e3-engram-matched"
PLAIN_REF = "2l-p0"
DENSE_REF = "2l-p1"
FAST_ARMS = ARMS
MID_ARMS = ("2l-p0", "2l-p1", "e3-engram-replay", "e3-engram-matched")
PLUGS = {arm: ("fast_off", "slow_off", "gateoff") for arm in ENGRAM_ARMS}
# primary confirmatory family (Holm m=4): (a, b, condition, label)
PRIMARY_COMPARISONS = (
    (PRIMARY, PLAIN_REF, "true", "M1 delivery vs plain no-memory"),
    (PRIMARY, DENSE_REF, "true", "M1 delivery vs dense fast-weight parent"),
    (PRIMARY, MATCHED, "slow_only", "M2 consolidation/replay (fast buffer off)"),
    (PRIMARY, MATCHED, "true", "M1b replay vs matched-extra-token (fast on)"),
)


def _build_arm_specs():
    out = {}
    for arm in REUSED_DEFS:
        s = dict(m2.ARM_SPECS[arm])
        s["status"] = "REUSED_PARENT_DEF"
        s["replay_mode"] = None
        out[arm] = s
    for arm in NEW_ARMS:
        mode = "engram" if arm == PRIMARY else "random"
        out[arm] = {
            "status": "NEW_E3_ARM", "layout": "engram", "kind": "engram", "d_ff": 1536,
            "plastic_layers": [], "replace_blocks": [], "dk": EN_DK, "kwta": EN_KWTA,
            "dv": EN_DV, "kwta_over_dk": EN_KWTA / EN_DK, "replay_mode": mode,
            "desc": ("2L/8k plain skeleton + sparse content-addressed engram bank "
                     f"(d_k {EN_DK}, k-WTA {EN_KWTA}, d_v {EN_DV}, {EN_SLOTS} slots) + "
                     f"utility-weighted replay consolidation (mode={mode})"),
        }
    return out


ARM_SPECS = _build_arm_specs()


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha_or_none(path):
    p = Path(path)
    return p8.gs.sha256_file(p) if p.exists() else None


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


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
    return (ROOT / f"plastic_8k_2l_e3_results_{budget}.json",
            ROOT / f"plastic_8k_2l_e3_results_{budget}.md")


def lr_at_step(s: int, steps: int, warmup: int) -> float:
    return m2.lr_at_step_2l(s, steps, warmup)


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


def taskbed_spec() -> dict:
    return {
        "ep_len": EP_LEN, "ep_chunks": EP_CHUNKS, "ctx": CTX,
        "episodes_per_step": EPISODES_PER_STEP, "tokens_per_step": TOKENS_PER_STEP,
        "n_pairs": N_PAIRS, "pair_len": PAIR_LEN, "q_per_ep": Q_PER_EP, "q_len": Q_LEN,
        "key_symbols": N_KEY_SYMBOLS, "value_symbols": N_VAL_SYMBOLS,
        "write_mark_pos": WRITE_MARK_POS, "write_start": WRITE_START, "write_end": WRITE_END,
        "cue_start": CUE_START, "cue_end": CUE_END,
        "filler_gap_tokens": FILLER_GAP_TOKENS, "gap_distance": GAP_DISTANCE,
        "loss_global": LOSS_GLOBAL, "loss_local": LOSS_LOCAL,
        "token_ids": {"key_ids": KEY_IDS, "value_ids": VALUE_IDS, "fill_id": FILL_ID,
                      "write_mark": WRITE_MARK_ID, "cue_mark": CUE_MARK_ID,
                      "ask_mark": ASK_MARK_ID, "mask_partial": MASK_PARTIAL_ID,
                      "sentinel": SENT_ID},
        "cue_train_probs": list(CUE_TRAIN_PROBS), "cue_modes": list(CUE_MODES),
        "dev_conditions": list(DEV_CONDITIONS) + ["wrong_value"],
        "plug_conditions": list(PLUG_CONDITIONS),
        "dev_episodes": DEV_EPISODES, "train_seed": TRAIN_SEED, "dev_seed": DEV_SEED,
        "split_tags": SPLIT_TAGS, "chance_top1": CHANCE_TOP1,
        "supervised_tokens_per_step": EPISODES_PER_STEP * Q_PER_EP,
    }


def engram_spec(tiny: bool = False) -> dict:
    if tiny:
        return {"dk": 32, "kwta": 4, "dv": 8, "n_slots": 8, "topk_read": 2, "temp": 0.1,
                "cleanup_k": 2, "gate_hidden": 8, "slow_rank": 4, "replay_steps": 2,
                "replay_lr": 1.0, "slow_w1_std": 0.1, "tau_alloc": 0.5,
                "tau_overwrite": 0.5, "slow_scale_init": SLOW_SCALE_INIT}
    return {"dk": EN_DK, "kwta": EN_KWTA, "dv": EN_DV, "n_slots": EN_SLOTS,
            "topk_read": EN_TOPK_READ, "temp": EN_TEMP, "cleanup_k": EN_CLEANUP_K,
            "gate_hidden": EN_GATE_HIDDEN, "slow_rank": EN_SLOW_RANK,
            "replay_steps": EN_REPLAY_STEPS, "replay_lr": EN_REPLAY_LR,
            "slow_w1_std": EN_W1_STD, "tau_alloc": EN_TAU_ALLOC,
            "tau_overwrite": EN_TAU_OVERWRITE, "slow_scale_init": SLOW_SCALE_INIT}


def efficiency_spec() -> dict:
    """Analytic efficiency accounting (params/state/FLOPs) vs the dense parent fast layer."""
    d, dk, dv, R = D_MODEL, EN_DK, EN_DV, EN_SLOW_RANK
    en_params = (2 * d + d * dk) + (2 * d + d * dv) + (dv * dk) + (dv * d) + \
                (3 * EN_GATE_HIDDEN + EN_GATE_HIDDEN + EN_GATE_HIDDEN + 1) + 1
    dense = e2.flops_per_token("2l-p1")
    dense_plastic_flops = int(dense["plastic_proj"] + dense["plastic_read"] +
                              dense["plastic_state"])
    base = e2.flops_per_token("2l-p0")
    n_key_pos = 2 * N_PAIRS
    n_write_pos = N_PAIRS
    enc = (n_key_pos + n_write_pos) * (2 * d * dk) + n_write_pos * (2 * d * dv)
    read_one = EN_CLEANUP_K * (2 * dv * dk) + (EN_CLEANUP_K + 1) * (2 * EN_SLOTS * dk) + \
        EN_TOPK_READ * 2 * dv
    out_read = 2 * dv * d + 2 * (dk * R + R * dv)
    read = n_key_pos * (read_one + out_read)
    replay = EN_REPLAY_STEPS * 2 * N_PAIRS * (2 * dk * R + 2 * R * dv)
    extra = (enc + read + replay) / float(EP_LEN)
    return {
        "engram_added_params": int(en_params),
        "dense_parent_added_params": int(e2.analytic_param_breakdown("2l-p1")["plastic"]),
        "engram_total_params": int(e2.analytic_param_breakdown("2l-p0")["total"] + en_params),
        "engram_flops_per_token_amortized": int(round(extra)),
        "engram_flops_breakdown_per_token": {
            "encode": round(enc / EP_LEN, 1), "read_cleanup": round(read / EP_LEN, 1),
            "replay": round(replay / EP_LEN, 1)},
        "base_plain_flops_per_token": int(base["total"]),
        "engram_total_flops_per_token": int(round(base["total"] + extra)),
        "dense_parent_total_flops_per_token": int(dense["total"]),
        "dense_parent_plastic_flops_per_token": dense_plastic_flops,
        "engram_added_flops_ratio_vs_dense_plastic": round(extra / max(dense_plastic_flops, 1), 4),
        "engram_fast_bank_state_floats_capacity": int(EN_SLOTS * (EN_KWTA + EN_DV)),
        "engram_fast_bank_state_floats_active_8slots": int(N_PAIRS * (EN_KWTA + EN_DV)),
        "engram_slow_state_floats_per_episode": int(EN_SLOW_RANK * EN_DV),
        "engram_fixed_basis_floats": int(EN_DK * EN_SLOW_RANK),
        "dense_parent_fast_state_floats": int(2 * 4 * 64 * 64),
        "active_position_fraction": round(n_key_pos / float(EP_LEN), 5),
        "key_support_fraction": round(EN_KWTA / float(EN_DK), 5),
        "note": "FLOPs are analytic matmul counts (2 x MACs) amortized over the 512-token "
                "episode; the engram layer only encodes/reads at content-triggered active "
                "positions (16 read + 8 write positions per episode). Python loop overhead "
                "is not in FLOPs: measured wall-clock is reported in results.",
    }


# ================================================================ sparse engram layer
class EngramLayer(nn.Module):
    """Sparse content-addressed slot bank + utility-weighted replay consolidation side-path."""

    def __init__(self, d, tok_emb, dk=EN_DK, kwta=EN_KWTA, dv=EN_DV, n_slots=EN_SLOTS,
                 topk_read=EN_TOPK_READ, temp=EN_TEMP, cleanup_k=EN_CLEANUP_K,
                 gate_hidden=EN_GATE_HIDDEN, slow_rank=EN_SLOW_RANK,
                 replay_steps=EN_REPLAY_STEPS, replay_lr=EN_REPLAY_LR,
                 slow_w1_std=EN_W1_STD, tau_alloc=EN_TAU_ALLOC,
                 tau_overwrite=EN_TAU_OVERWRITE, replay_mode="engram",
                 slow_scale_init=SLOW_SCALE_INIT, o_init_std=0.01):
        super().__init__()
        self.d = int(d)
        self.dk, self.kwta, self.dv = int(dk), int(kwta), int(dv)
        self.n_slots = int(n_slots)
        self.topk_read = int(topk_read)
        self.temp = float(temp)
        self.cleanup_k = int(cleanup_k)
        self.slow_rank = int(slow_rank)
        self.replay_steps = int(replay_steps)
        self.replay_lr = float(replay_lr)
        self.tau_alloc = float(tau_alloc)
        self.tau_overwrite = float(tau_overwrite)
        self.replay_mode = str(replay_mode)
        self.o_init_std = float(o_init_std)
        if self.replay_mode not in ("engram", "random"):
            raise ValueError(f"unknown replay_mode {self.replay_mode}")
        if self.topk_read < 1 or self.topk_read > self.n_slots:
            raise ValueError("topk_read out of range")
        self._tok_emb_ref = [tok_emb]          # non-module back-reference (no double params)
        self.ln_k = nn.LayerNorm(d)
        self.w_k = nn.Linear(d, self.dk, bias=False)
        self.ln_v = nn.LayerNorm(d)
        self.w_v = nn.Linear(d, self.dv, bias=False)
        self.cleanup = nn.Linear(self.dv, self.dk, bias=False)
        self.w_out = nn.Linear(self.dv, d, bias=False)
        self.gate_mlp = nn.Sequential(
            nn.Linear(3, int(gate_hidden)), nn.Tanh(), nn.Linear(int(gate_hidden), 1))
        self.slow_scale = nn.Parameter(torch.tensor(float(slow_scale_init)))
        for lin in (self.w_k, self.w_v, self.cleanup):
            nn.init.normal_(lin.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.w_out.weight, mean=0.0, std=self.o_init_std)
        nn.init.normal_(self.gate_mlp[0].weight, mean=0.0, std=0.05)
        nn.init.zeros_(self.gate_mlp[0].bias)
        nn.init.normal_(self.gate_mlp[2].weight, mean=0.0, std=0.05)
        nn.init.zeros_(self.gate_mlp[2].bias)
        g = torch.Generator().manual_seed(20261224)
        w1 = torch.randn(self.dk, self.slow_rank, generator=g) * float(slow_w1_std) / math.sqrt(self.slow_rank)
        self.register_buffer("slow_w1", w1)
        self.register_buffer("key_ids_buf", torch.tensor(KEY_IDS, dtype=torch.long))
        self.register_buffer("value_ids_buf", torch.tensor(VALUE_IDS, dtype=torch.long))
        self.register_buffer("matched_key_buf", torch.tensor(MATCHED_KEYS, dtype=torch.long))
        self.register_buffer("matched_value_buf", torch.tensor(MATCHED_VALUES, dtype=torch.long))

    # ---- encoders (content-addressed sparse key code / dense value code) ----
    def encode_key(self, token_ids):
        emb = self._tok_emb_ref[0]
        e = emb(token_ids).float()
        h = self.ln_k(e)
        kp = self.w_k(h)
        kk = F.softplus(kp)
        if self.kwta < self.dk:
            topv, topi = kk.topk(self.kwta, dim=-1)
            kk = torch.zeros_like(kk).scatter_(-1, topi, topv)
        return kk / (kk.norm(dim=-1, keepdim=True) + 1e-6)

    def encode_value(self, token_ids):
        emb = self._tok_emb_ref[0]
        e = emb(token_ids).float()
        h = self.ln_v(e)
        v = self.w_v(h)
        return v / (v.norm(dim=-1, keepdim=True) + 1e-6)

    def _replay(self, keys, vals, occ, util, w2):
        dev = keys.device
        B = keys.shape[0]
        if self.replay_mode == "engram":
            q_rep = keys.detach()
            v_rep = vals.detach()
            w_rep = (util.detach() * occ.detach())
        else:
            mk = self.matched_key_buf.to(dev)
            mv = self.matched_value_buf.to(dev)
            kq = self.encode_key(mk).detach()
            vv = self.encode_value(mv).detach()
            q_rep = kq.unsqueeze(0).expand(B, -1, -1).contiguous()
            v_rep = vv.unsqueeze(0).expand(B, -1, -1).contiguous()
            w_rep = torch.ones(B, kq.shape[0], device=dev, dtype=torch.float32)
        w_norm = w_rep / w_rep.sum(-1, keepdim=True).clamp(min=1e-9)
        feat = torch.einsum("bnd,dr->bnr", q_rep, self.slow_w1.detach())   # (B,N,R)
        with torch.enable_grad():
            w2_cur = w2.detach()
            for _ in range(self.replay_steps):
                w2_cur = w2_cur.detach().requires_grad_(True)
                pred = torch.einsum("bnr,brv->bnv", feat, w2_cur)
                err = pred - v_rep
                loss = (w_norm.unsqueeze(-1) * err.pow(2)).sum()
                g2, = torch.autograd.grad(loss, [w2_cur])
                w2_cur = (w2_cur - self.replay_lr * g2).detach()
        with torch.no_grad():
            pred = torch.einsum("bnr,brv->bnv", feat, w2_cur)
            mse = (w_norm.unsqueeze(-1) * (pred - v_rep).pow(2)).sum(-1).mean()
            cos = (pred * v_rep).sum(-1) / (pred.norm(dim=-1) * v_rep.norm(dim=-1) + 1e-8)
            cos_w = (cos * w_norm).sum(-1).mean()
        return w2_cur, {"replay_mse": float(mse.detach()), "replay_cos": float(cos_w.detach())}

    def forward(self, x, ids, state=None, flags=None):
        B, T, d = x.shape
        dev = x.device
        xf = x.float()
        kid = self.key_ids_buf.to(dev)
        vid = self.value_ids_buf.to(dev)
        is_key = torch.isin(ids, kid)
        is_val = torch.isin(ids, vid)
        prev = torch.cat([torch.full((B, 1), -1, dtype=ids.dtype, device=dev), ids[:, :-1]], dim=1)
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

        # ---- encode key codes at content-triggered positions (key tokens + write keys)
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

        # ---- sparse novel allocation / overwrite (write chunk)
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

        # ---- slow consolidation by utility-weighted replay (after the write chunk)
        if w_idx.numel():
            w2, rstats = self._replay(keys, vals, occ, util, w2)
            for k_, v_ in rstats.items():
                _acc(k_, v_)
        _acc("bank_active", occ.detach().sum(-1).mean())
        _acc("bank_active_frac", occ.detach().sum(-1).mean() / self.n_slots)
        _acc("bank_occ_max", occ.detach().sum(-1).max())
        _acc("slow_w2_norm", w2.norm(dim=(-1, -2)).mean())
        _acc("slow_scale", self.slow_scale.detach())

        # ---- content-addressed read at key-token positions (K-step cleanup + content gate)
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
            feat_s = torch.einsum("md,dr->mr", q, self.slow_w1.detach())
            r_slow_raw = torch.einsum("mr,mrv->mv", feat_s, w2[b_idx])
            _acc("slow_dir_r_cos", F.cosine_similarity(r_slow_raw, r, dim=-1).detach().mean())
            if flags and flags.get("slow_amp") == "match":
                # POST-HOC DIAGNOSTIC ONLY: rescale slow readout direction to the ungated
                # fast readout amplitude (training is unaffected)
                r_slow = gate.unsqueeze(-1) * (
                    F.normalize(r_slow_raw, dim=-1, eps=1e-8) *
                    r.norm(dim=-1, keepdim=True))
                if not slow_on:
                    r_slow = torch.zeros_like(r_slow)
            else:
                r_slow = gate.unsqueeze(-1) * self.slow_scale * r_slow_raw
                if not slow_on:
                    r_slow = torch.zeros_like(r_slow)
            total = r_fast + r_slow
            out[b_idx, t_idx] = self.w_out(total)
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


class EngramTwoLLM(m2.TwoLLM):
    """2L/8k plain CortexLM skeleton + EngramLayer side-path before ln_f."""

    def __init__(self, cfg):
        full = dict(cfg)
        en = dict(full.get("engram") or {})
        sk = dict(full)
        sk["layout_2l"] = m2.LAYOUT_PLAIN
        sk["plastic_kind"] = "none"
        sk["plastic_layers"] = []
        sk["replace_blocks"] = []
        super().__init__(sk)
        self.cfg = full
        self.engram_cfg = en
        self.engram = None
        if en:
            self.engram = EngramLayer(
                d=int(full["d_model"]), tok_emb=self.tok_emb,
                dk=int(en["dk"]), kwta=int(en["kwta"]), dv=int(en["dv"]),
                n_slots=int(en["n_slots"]), topk_read=int(en["topk_read"]),
                temp=float(en["temp"]), cleanup_k=int(en["cleanup_k"]),
                gate_hidden=int(en["gate_hidden"]), slow_rank=int(en["slow_rank"]),
                replay_steps=int(en["replay_steps"]), replay_lr=float(en["replay_lr"]),
                slow_w1_std=float(en["slow_w1_std"]), tau_alloc=float(en["tau_alloc"]),
                tau_overwrite=float(en["tau_overwrite"]), replay_mode=str(en["replay_mode"]),
                slow_scale_init=float(en["slow_scale_init"]),
                o_init_std=0.02 / math.sqrt(2 * int(full["n_layers"])))

    def n_added_params(self) -> int:
        if self.engram is not None:
            return int(sum(p.numel() for p in self.engram.parameters()))
        return 0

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
            x = blk(x)
        if self.engram is not None:
            st = state.get("engram") if state is not None else None
            with torch.autocast(device_type=x.device.type, enabled=False):
                xf = x.float() if x.dtype != torch.float32 else x
                x_eng, st_new, estats = self.engram(xf, ids, st, flags)
            x = x_eng.to(x.dtype)
            new_state["engram"] = st_new
            layer_stats["engram"] = estats
        h = self.ln_f(x)
        logits = self.head(h)
        return logits, h, new_state, layer_stats


# ================================================================ taskbed data
def _assert_layout():
    ids = set(KEY_IDS) | set(VALUE_IDS) | {FILL_ID, WRITE_MARK_ID, CUE_MARK_ID, ASK_MARK_ID,
                                           MASK_PARTIAL_ID, SENT_ID}
    assert len(ids) == N_KEY_SYMBOLS + N_VAL_SYMBOLS + 6, "symbol id ranges overlap"
    assert all(0 <= i < VOCAB for i in ids), "symbol id outside vocab"
    assert WRITE_END == 2 * N_PAIRS, WRITE_END
    assert CUE_END < EP_LEN, CUE_END
    assert WRITE_END < CTX <= CUE_START, "write phase must sit in chunk 0, cues in chunk 1"
    assert FILLER_GAP_TOKENS == CUE_START - WRITE_END - 1
    assert GAP_DISTANCE == (CUE_START + 1) - WRITE_END
    assert len(LOSS_LOCAL) == Q_PER_EP == 8
    for j in range(Q_PER_EP):
        q0 = CUE_START + j * Q_LEN
        assert q0 + Q_LEN - 1 <= CUE_END
        assert q0 + 1 == LOSS_GLOBAL[j]
    assert EP_LEN == EP_CHUNKS * CTX
    return True


_assert_layout()


def _rng(split: str, idx: int):
    if split not in SPLIT_TAGS:
        raise ValueError(split)
    seed = TRAIN_SEED if split == "train" else DEV_SEED
    return np.random.default_rng([int(seed), int(SPLIT_TAGS[split]), int(idx)])


def make_episode(split: str, idx: int, cue_mode: str = "train_mix") -> dict:
    """Deterministic 512-token associative recall episode (see protocol section 2)."""
    rng = _rng(split, idx)
    keys = rng.permutation(N_KEY_SYMBOLS).astype(np.int64)[:N_PAIRS]      # (N,) distinct symbols
    values = rng.integers(0, N_VAL_SYMBOLS, size=N_PAIRS).astype(np.int64)
    query_pairs = rng.permutation(N_PAIRS).astype(np.int64)
    if cue_mode == "train_mix":
        cue_types = rng.choice(3, size=Q_PER_EP, p=CUE_TRAIN_PROBS).astype(np.int64)
    elif cue_mode == "true":
        cue_types = np.zeros(Q_PER_EP, dtype=np.int64)
    elif cue_mode == "noisy_key":
        cue_types = np.ones(Q_PER_EP, dtype=np.int64)
    elif cue_mode == "mask_key":
        cue_types = np.full(Q_PER_EP, 2, dtype=np.int64)
    else:
        raise ValueError(f"unknown cue_mode {cue_mode}")
    noise_sym = rng.integers(0, N_KEY_SYMBOLS - 1, size=Q_PER_EP).astype(np.int64)

    x = np.full(EP_LEN, FILL_ID, dtype=np.int64)
    x[WRITE_MARK_POS] = WRITE_MARK_ID
    key_ids = np.asarray(KEY_IDS, dtype=np.int64)
    val_ids = np.asarray(VALUE_IDS, dtype=np.int64)
    for i in range(N_PAIRS):
        base = WRITE_START + i * PAIR_LEN
        x[base] = key_ids[keys[i]]
        x[base + 1] = val_ids[values[i]]
    gold = []
    for j in range(Q_PER_EP):
        p = int(query_pairs[j])
        q0 = CUE_START + j * Q_LEN
        ck = int(key_ids[keys[p]])
        ct = int(cue_types[j])
        if ct == 1:
            alt = int(noise_sym[j])
            if alt >= int(keys[p]):
                alt += 1
            ck = int(key_ids[alt])
        elif ct == 2:
            ck = MASK_PARTIAL_ID
        x[q0] = CUE_MARK_ID
        x[q0 + 1] = ck
        x[q0 + 2] = SENT_ID
        gold.append(int(val_ids[int(values[p])]))
    assert len(gold) == len(LOSS_LOCAL)
    return {"x": x, "gold": np.asarray(gold, dtype=np.int64), "keys": keys,
            "values": values, "query_pairs": query_pairs, "cue_types": cue_types,
            "noise_sym": noise_sym, "cue_mode": cue_mode, "split": split, "idx": int(idx)}


def make_shuffled_memory_episode(ep: dict) -> dict:
    """Same keys/queries/gold; write-phase values cyclically deranged among the 8 pairs."""
    written = np.roll(ep["values"], -1)
    x = ep["x"].copy()
    for i in range(N_PAIRS):
        base = WRITE_START + i * PAIR_LEN
        x[base + 1] = VALUE_IDS[int(written[i])]
    out = dict(ep)
    out["x"] = x
    out["values_written"] = written
    out["derangement"] = "stored_value[i] = original_value[(i+1) mod 8]"
    return out


def make_random_write_episode(ep: dict, seed_tag: int = 991) -> dict:
    """Same keys/queries/gold; write-phase values re-drawn uniformly at random."""
    rng = np.random.default_rng([int(DEV_SEED), int(seed_tag), int(ep["idx"])])
    written = rng.integers(0, N_VAL_SYMBOLS, size=N_PAIRS).astype(np.int64)
    x = ep["x"].copy()
    for i in range(N_PAIRS):
        base = WRITE_START + i * PAIR_LEN
        x[base + 1] = VALUE_IDS[int(written[i])]
    out = dict(ep)
    out["x"] = x
    out["values_written"] = written
    out["derangement"] = "written values re-drawn uniformly at random"
    return out


def make_no_write_episode(ep: dict) -> dict:
    """Same cue/gold chunk-1; chunk-0 write phase replaced by filler (no engram writes)."""
    x = ep["x"].copy()
    x[WRITE_MARK_POS + 1:WRITE_END + 1] = FILL_ID
    x[WRITE_MARK_POS] = FILL_ID
    out = dict(ep)
    out["x"] = x
    out["derangement"] = "chunk-0 write phase removed (no engram writes)"
    return out


def build_train_batch(step: int):
    eps = [make_episode("train", step * EPISODES_PER_STEP + slot, "train_mix")
           for slot in range(EPISODES_PER_STEP)]
    x = np.stack([e["x"] for e in eps])
    gold = np.stack([e["gold"] for e in eps])
    return x, gold, eps


def load_dev_episodes(cond: str):
    if cond in CUE_MODES:
        return [make_episode("dev", i, cond) for i in range(DEV_EPISODES)]
    if cond == "shuffled_memory":
        return [make_shuffled_memory_episode(make_episode("dev", i, "true"))
                for i in range(DEV_EPISODES)]
    if cond == "random_write":
        return [make_random_write_episode(make_episode("dev", i, "true"))
                for i in range(DEV_EPISODES)]
    if cond == "no_write":
        return [make_no_write_episode(make_episode("dev", i, "true"))
                for i in range(DEV_EPISODES)]
    raise ValueError(cond)


# ============================================================== no-state probe
def compute_probe():
    """Cue-only / chunk-1-only predictability probe (no model): expect chance."""
    eps = load_dev_episodes("true")
    half = DEV_EPISODES // 2
    value_set = set(VALUE_IDS)
    key_set = set(KEY_IDS)
    n_val_chunk1 = sum(1 for e in eps for t in e["x"][CTX:] if int(t) in value_set)
    n_key_chunk0 = sum(1 for e in eps for t in e["x"][:CTX] if int(t) in key_set)
    assert n_val_chunk1 == 0
    marg = np.zeros(N_VAL_SYMBOLS)
    for e in eps:
        for g in e["gold"]:
            marg[int(g) - VALUE_IDS[0]] += 1
    marg = marg / marg.sum()
    marginal_acc = float(marg.max())
    # (a) cue-key-symbol -> value marginal lookup on half split
    counts = {}
    for e in eps[:half]:
        for j in range(Q_PER_EP):
            p = int(e["query_pairs"][j])
            ks = int(e["keys"][p])
            counts.setdefault(ks, np.zeros(N_VAL_SYMBOLS))[int(e["gold"][j]) - VALUE_IDS[0]] += 1
    ok = n = 0
    for e in eps[half:]:
        for j in range(Q_PER_EP):
            p = int(e["query_pairs"][j])
            ks = int(e["keys"][p])
            c = counts.get(ks)
            pred = int(np.argmax(c)) + VALUE_IDS[0] if c is not None and c.sum() > 0 \
                else int(np.argmax(marg)) + VALUE_IDS[0]
            ok += int(pred == int(e["gold"][j]))
            n += 1
    lookup_acc = ok / max(n, 1)
    # (b) chunk-1-only order-2 Markov predictor on raw ids (train half -> test half)
    bigram = {}
    for e in eps[:half]:
        seq = e["x"][CTX:]
        for t in range(2, len(seq)):
            ctx2 = (int(seq[t - 2]), int(seq[t - 1]))
            d = bigram.setdefault(ctx2, {})
            d[int(seq[t])] = d.get(int(seq[t]), 0) + 1
    okm = nm = 0
    for e in eps[half:]:
        seq = e["x"]
        for j in range(Q_PER_EP):
            p = CUE_START + j * Q_LEN + 1        # key position; logits predict gold value
            ctx2 = (int(seq[p - 1]), int(seq[p]))
            c = bigram.get(ctx2)
            pred = int(max(c.items(), key=lambda kv: kv[1])[0]) if c else \
                int(np.argmax(marg)) + VALUE_IDS[0]
            okm += int(pred == int(e["gold"][j]))
            nm += 1
    markov_acc = okm / max(nm, 1)
    # (c) conditional TV P(value | key symbol) vs marginal on dev half-2
    for e in eps[half:]:
        for j in range(Q_PER_EP):
            p = int(e["query_pairs"][j])
            counts.setdefault(int(e["keys"][p]), np.zeros(N_VAL_SYMBOLS))[
                int(e["gold"][j]) - VALUE_IDS[0]] += 1
    tvs = [0.5 * float(np.abs(c / c.sum() - marg).sum()) for c in counts.values() if c.sum() >= 20]
    tv_mean = float(np.mean(tvs)) if tvs else None
    tv_noise = float(0.5 * np.abs(np.random.default_rng(7).multinomial(
        20, marg, size=500) / 20.0 - marg).sum(axis=1).mean())
    return {
        "schema": "plastic_8k_2l_e3_probe_v1", "created_utc": now_utc(), "card": CARD,
        "dev_episodes": DEV_EPISODES, "queries": DEV_EPISODES * Q_PER_EP,
        "chunk1_value_tokens": int(n_val_chunk1),
        "chunk0_key_tokens": int(n_key_chunk0),
        "structural": "chunk 1 (cue chunk) contains zero value-symbol tokens; the write phase "
                      "of all 8 pairs sits in chunk 0; chunk-local attention (ctx 256) cannot "
                      "see any value token in chunk 1; key->value mapping is fresh random per "
                      "episode so cue symbols carry no predictive information (chance 1/8).",
        "chance_top1": CHANCE_TOP1,
        "marginal_predictor_top1_acc": round(marginal_acc, 5),
        "cue_lookup_top1_acc_half_split": round(float(lookup_acc), 5),
        "chunk1_markov_order2_top1_acc": round(float(markov_acc), 5),
        "conditional_TV_mean_vs_marginal": None if tv_mean is None else round(tv_mean, 4),
        "conditional_TV_sampling_noise_n20": round(tv_noise, 4),
        "n_key_symbols_with_n20": len(tvs),
    }


def probe_cmd(args=None):
    ART.mkdir(parents=True, exist_ok=True)
    out = compute_probe()
    PROBE_PATH.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"[p8-2l-e3-probe] chunk1_value_tokens={out['chunk1_value_tokens']} "
          f"marginal_top1={out['marginal_predictor_top1_acc']} "
          f"cue_lookup={out['cue_lookup_top1_acc_half_split']} "
          f"markov={out['chunk1_markov_order2_top1_acc']} chance={CHANCE_TOP1} wrote {PROBE_PATH}",
          flush=True)
    return out


# ========================================================================== audit
def audit_cmd(args=None):
    ART.mkdir(parents=True, exist_ok=True)
    _assert_layout()
    probe = compute_probe()
    t0 = time.time()
    train_digests = set()
    for i in range(BUDGETS[MID]["steps"] * EPISODES_PER_STEP):
        e = make_episode("train", i, "train_mix")
        train_digests.add(e["x"].tobytes())
    dev_digests = set()
    for i in range(DEV_EPISODES):
        dev_digests.add(make_episode("dev", i, "true")["x"].tobytes())
    overlap = len(train_digests & dev_digests)
    dev_meta = _read_json(p8.DEV_META)
    frozen_sha = dev_meta.get("tasks_sha256")
    out = {
        "schema": "plastic_8k_2l_e3_audit_v1", "created_utc": now_utc(), "card": CARD,
        "taskbed_spec": taskbed_spec(), "engram_spec": engram_spec(),
        "layout_checks": {
            "write_end_index": WRITE_END, "cue_start_index": CUE_START,
            "gap_distance_tokens": GAP_DISTANCE, "filler_gap_tokens": FILLER_GAP_TOKENS,
            "write_phase_in_chunk0": bool(WRITE_END < CTX),
            "cue_phase_in_chunk1": bool(CUE_START >= CTX),
            "loss_local_positions": LOSS_LOCAL,
            "symbol_ids_disjoint_and_in_vocab": True,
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
    AUDIT_PATH.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    if bad:
        raise RuntimeError(f"E3 audit failed: {bad}")
    print(f"[p8-2l-e3-audit] ok overlap={overlap} gap={GAP_DISTANCE} "
          f"frozen_v1={out['frozen_assets']['frozen_v1_unchanged']} wrote {AUDIT_PATH}", flush=True)
    return out


# ============================================================== snapshot isolation
def snapshot_mid_cmd(args=None):
    MID_DIR.mkdir(parents=True, exist_ok=True)
    man_path = MID_DIR / "snapshot_manifest.json"
    code_path = MID_DIR / "code_snapshot_plastic_8k_2l_e3.py"
    force = bool(getattr(args, "force", False))
    cur_sha = sha_or_none(Path(__file__))
    if man_path.exists() and not force:
        man = _read_json(man_path)
        if man.get("module_sha256") == cur_sha:
            print(f"[p8-2l-e3-snap] exists and matches current module ({cur_sha[:12]})", flush=True)
            return man
        raise RuntimeError("mid snapshot exists but module changed; rerun with --force")
    man = {
        "schema": "plastic_8k_2l_e3_mid_snapshot_v1", "created_utc": now_utc(), "card": CARD,
        "label": EVIDENCE_LABEL[MID], "budget_spec": budget_spec(MID),
        "taskbed_spec": taskbed_spec(), "engram_spec": engram_spec(),
        "note": ("exploratory mid run (4,883 steps = 20,000,768 tokens), NOT pre-registered; "
                 "isolated snapshot: code/protocol/config hashed and code copied before "
                 "training; pre-registered fast protocol/constants unchanged."),
        "arms": list(MID_ARMS),
        "module_sha256": cur_sha,
        "protocol_sha256": sha_or_none(ROOT / PROTOCOL),
        "config_sha256": sha_or_none(CONFIG_MIRROR),
        "parent_plastic_8k_sha256": sha_or_none(ROOT / "plastic_8k.py"),
        "parent_plastic_8k_2l_sha256": sha_or_none(ROOT / "plastic_8k_2l.py"),
        "parent_plastic_8k_2l_e2_sha256": sha_or_none(ROOT / "plastic_8k_2l_e2.py"),
        "parent_plastic_8k_2l_e2c_sha256": sha_or_none(ROOT / "plastic_8k_2l_e2c.py"),
        "stats_conventions_sha256": sha_or_none(ROOT / "stats_conventions.py"),
        "code_snapshot": code_path.name,
    }
    man_path.write_text(json.dumps(man, indent=1), encoding="utf-8")
    code_path.write_text(Path(__file__).read_text(encoding="utf-8"), encoding="utf-8")
    print(f"[p8-2l-e3-snap] wrote {man_path} + {code_path.name} (module {cur_sha[:12]})",
          flush=True)
    return man


def check_mid_snapshot():
    man_path = MID_DIR / "snapshot_manifest.json"
    if not man_path.exists():
        raise RuntimeError("mid snapshot missing; run `plastic_8k_2l_e3.py snapshot-mid` first")
    man = _read_json(man_path)
    cur = sha_or_none(Path(__file__))
    if man.get("module_sha256") != cur:
        raise RuntimeError(f"module changed since mid snapshot ({cur[:12]} != "
                           f"{str(man.get('module_sha256'))[:12]}); mid run must use the "
                           f"snapshot code")
    return man


# ================================================================== model build
def cfg_for_arm(arm: str, tiny: bool = False, seed: int = SEED) -> dict:
    if arm not in ARM_SPECS:
        raise ValueError(f"unknown E3 arm {arm}")
    if arm in ENGRAM_ARMS:
        cfg = m2.cfg_for_arm(PLAIN_REF, tiny=tiny, seed=seed)
        cfg["arm"] = arm
        cfg["card_e3"] = CARD
        ens = engram_spec(tiny=tiny)
        ens["replay_mode"] = ARM_SPECS[arm]["replay_mode"]
        cfg["engram"] = ens
        return cfg
    cfg = m2.cfg_for_arm(arm, tiny=tiny, seed=seed)
    cfg["card_e3"] = CARD
    return cfg


def build_model(arm: str, tiny: bool = False, seed: int = SEED, device=None):
    cfg = cfg_for_arm(arm, tiny=tiny, seed=seed)
    p8.seed_all(seed)
    if arm in ENGRAM_ARMS:
        model = EngramTwoLLM(cfg)
    else:
        model = m2.TwoLLM(cfg)
    if device is not None:
        model = model.to(device)
    return model, cfg


def build_model_from_cfg(cfg: dict, device=None):
    if cfg.get("engram"):
        model = EngramTwoLLM(cfg)
    else:
        model = m2.TwoLLM(cfg)
    if device is not None:
        model = model.to(device)
    return model


def arm_layout(arm: str) -> dict:
    if arm in REUSED_DEFS:
        return m2.arm_layout(arm)
    return {"d_model": D_MODEL, "n_layers": N_LAYERS, "n_heads": m2.N_HEADS,
            "vocab": VOCAB, "d_ff": int(ARM_SPECS[arm]["d_ff"]),
            "n_attn": N_LAYERS, "n_plastic": 0, "kind": "engram",
            "plastic_heads": 0, "dk": EN_DK, "dv": EN_DV, "layout": "engram",
            "replace_blocks": []}


def analytic_param_breakdown(arm: str) -> dict:
    if arm in REUSED_DEFS:
        b = dict(e2.analytic_param_breakdown(arm))
        b["layout"] = ARM_SPECS[arm]["layout"]
        b["engram"] = 0
        return b
    base = e2.analytic_param_breakdown(PLAIN_REF)
    d, dk, dv = D_MODEL, EN_DK, EN_DV
    g = EN_GATE_HIDDEN
    en = (2 * d + d * dk) + (2 * d + d * dv) + (dv * dk) + \
         (dv * d) + (3 * g + g + g + 1) + 1
    return {"total": base["total"] + en, "embedding": base["embedding"],
            "attention": base["attention"], "mlp": base["mlp"], "plastic": 0,
            "engram": en, "n_attn_layers": N_LAYERS, "n_plastic_layers": 0,
            "d_ff": int(ARM_SPECS[arm]["d_ff"]), "layout": "engram", "dk": dk,
            "kwta": EN_KWTA, "dv": dv, "engram_parts": {
                "ln_k": 2 * d, "w_k": d * dk, "ln_v": 2 * d, "w_v": d * dv,
                "cleanup": dv * dk, "w_out": dv * d,
                "gate_mlp": 3 * g + g + g + 1, "slow_scale": 1}}


def flops_per_token(arm: str) -> dict:
    if arm in REUSED_DEFS:
        return e2.flops_per_token(arm)
    base = e2.flops_per_token(PLAIN_REF)
    en = efficiency_spec()
    out = dict(base)
    out["total"] = int(en["engram_total_flops_per_token"])
    out["engram"] = int(en["engram_flops_per_token_amortized"])
    out["engram_breakdown"] = dict(en["engram_flops_breakdown_per_token"])
    return out


# ====================================================================== trainer
def _merge_stats(acc, st):
    for k, v in st.items():
        acc.setdefault(k, []).append(float(v))


def _mean_stats(acc):
    return {k: round(float(np.mean(v)), 6) for k, v in acc.items()}


_LOSS_LOCAL_T = None


def e3_step_loss(model, x_np, gold_np, device, flags=None):
    """One optimisation step: mean CE over the 64 supervised answer tokens per step."""
    global _LOSS_LOCAL_T
    if _LOSS_LOCAL_T is None:
        _LOSS_LOCAL_T = torch.tensor(LOSS_LOCAL, dtype=torch.long)
    B = int(x_np.shape[0])
    xb = torch.from_numpy(np.asarray(x_np, dtype=np.int64)).to(device)
    gb = torch.from_numpy(np.asarray(gold_np, dtype=np.int64)).to(device)
    loc = _LOSS_LOCAL_T.to(device)
    state = None
    st_acc = {}
    sel = None
    for c in range(EP_CHUNKS):
        xc = xb[:, c * CTX:(c + 1) * CTX]
        logits_c, _h, state, lstats_c = model.forward_chunk(xc, state=state, flags=flags)
        for lk, st in lstats_c.items():
            _merge_stats(st_acc, {f"{lk}.{k}": v for k, v in st.items()})
        if c == EP_CHUNKS - 1:
            sel = logits_c.float()[:, loc, :]
    ce = F.cross_entropy(sel.reshape(-1, sel.size(-1)), gb.reshape(-1))
    pred = sel.argmax(-1)
    acc = (pred == gb).float().mean()
    info = {"ce_task": round(float(ce.detach()), 6),
            "train_top1": round(float(acc.detach()), 5),
            "stats": _mean_stats(st_acc)}
    return ce, info


def train_cmd(args):
    arm = args.arm
    if arm not in ARM_SPECS:
        raise ValueError(arm)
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
             "card_e3": CARD, "from_scratch": True,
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
        print(f"[p8-2l-e3-train] resumed {arm} [{budget}] step={state['step']}/{state['target_steps']}",
              flush=True)
    if model.head.weight.data_ptr() != model.tok_emb.weight.data_ptr():
        raise RuntimeError("tied weights broken after load_state_dict")
    (out_dir / "run_meta.json").write_text(json.dumps({
        "arm": arm, "budget": budget, "budget_spec": bspec, "config": cfg,
        "arm_spec": ARM_SPECS[arm], "taskbed_spec": taskbed_spec(), "engram_spec": engram_spec(),
        "params": model.num_params(), "added_params": model.n_added_params(),
        "param_breakdown": analytic_param_breakdown(arm), "flops_per_token": flops_per_token(arm),
        "efficiency_spec": efficiency_spec(), "seed": SEED, "steps": target_steps,
        "warmup": warmup, "tokens_per_step": TOKENS_PER_STEP,
        "tokens_total": target_steps * TOKENS_PER_STEP,
        "lr": p8.LR, "lr_min": p8.LR_MIN, "wd": p8.WD,
        "loss": "mean CE over 64 supervised answer tokens per step (no text NTP)",
        "from_scratch": True, "device": str(device), "started": now_utc()}, indent=1),
        encoding="utf-8")
    print(f"[p8-2l-e3-train] arm={arm} budget={budget} params={model.num_params()} "
          f"added={model.n_added_params()} steps={target_steps} warmup={warmup} "
          f"device={device} max_seconds={args.max_seconds}", flush=True)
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
        x_np, gold_np, _eps = build_train_batch(s)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                            enabled=device.type == "cuda"):
            loss, info = e3_step_loss(model, x_np, gold_np, device)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), p8.GRAD_CLIP)
        opt.step()
        state["step"] = s + 1
        state["tokens_seen"] = int(state["step"]) * TOKENS_PER_STEP
        if not math.isfinite(float(info["ce_task"])):
            (out_dir / "train.json").write_text(json.dumps({**state, "diverged_at": state["step"]}),
                                                encoding="utf-8")
            raise RuntimeError(f"non-finite loss at step {state['step']}")
        if state["step"] % log_every == 0 or state["step"] == 1 or state["step"] == state["target_steps"]:
            rec = {"step": state["step"], "lr": round(lr, 8),
                   "elapsed_s": round(time.time() - t0, 1),
                   "tok_per_s": round(state["tokens_seen"] / max(time.time() - run_t0, 1e-6), 1),
                   **info, "weight_norms": m2.param_norms(model)}
            state["history"].append(rec)
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[p8-2l-e3-train] {arm} step={state['step']}/{state['target_steps']} "
                  f"ce={info['ce_task']:.4f} acc={info['train_top1']:.4f} lr={lr:.2e} "
                  f"({rec['elapsed_s']}s)", flush=True)
        if ckpt_every > 0 and state["step"] % ckpt_every == 0 and state["step"] < state["target_steps"]:
            state["train_seconds"] = float(state.get("train_seconds", 0.0)) + (time.time() - t0)
            p8.save_ckpt(ckpt_path, model, opt, state)
            t0 = time.time()
            print(f"[p8-2l-e3-train] saved resume checkpoint at step {state['step']}", flush=True)
    if state["step"] >= state["target_steps"]:
        state["completed"] = True
    state["train_seconds"] = float(state.get("train_seconds", 0.0)) + (time.time() - t0)
    p8.save_ckpt(ckpt_path, model, opt, state if not state["completed"] else {**state, "opt_saved": False})
    peak_vram = None
    if device.type == "cuda":
        peak_vram = int(torch.cuda.max_memory_allocated())
    out = {
        "created_utc": now_utc(), "card_e3": CARD, "arm": arm, "budget": budget,
        "budget_spec": bspec, "config": cfg, "arm_spec": ARM_SPECS[arm],
        "taskbed_spec": taskbed_spec(), "engram_spec": engram_spec(),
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
        "history": state["history"], "ckpt_sha256": sha_or_none(ckpt_path),
        "evidence_label": EVIDENCE_LABEL[budget],
    }
    (out_dir / "train.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[p8-2l-e3-train] {arm} step={state['step']}/{state['target_steps']} "
          f"completed={out['completed']} train_s={out['train_seconds']} tok/s={out['tok_per_s']} "
          f"wrote {out_dir / 'train.json'}", flush=True)
    del model, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


# ====================================================================== scoring
def eval_tag(arm, plug=None):
    return f"eval_{arm}" + (f"_plug_{plug}" if plug else "")


def _eval_flags(plug):
    if plug is None:
        return None
    if plug == "fast_off":
        return {"fast": "off"}
    if plug == "slow_off":
        return {"slow": "off"}
    if plug == "gateoff":
        return {"gate": "off"}
    if plug == "slow_only_matched":
        # POST-HOC DIAGNOSTIC (added after fast, before mid): slow-only readout with its
        # direction rescaled to the fast readout amplitude; NOT a pre-registered plug.
        return {"fast": "off", "slow_amp": "match"}
    raise ValueError(plug)


def _rows_arrays(pred, gold, ep0, n_ep):
    tok_ok = (pred == gold).astype(int)
    ids, books = [], []
    for bi in range(pred.shape[0]):
        ep = int(ep0 + bi)
        for j in range(Q_PER_EP):
            ids.append(f"{ep:04d}_{j}")
            books.append(str(ep))
    return {"id": ids, "book": books,
            "top1": [int(v) for v in tok_ok.reshape(-1)],
            "correct": [int(v) for v in tok_ok.reshape(-1)]}


def _run_condition(model, device, cond, plug=None, batch=16, use_amp=True, n_episodes=None):
    eps = load_dev_episodes(cond)
    if n_episodes is not None:
        eps = eps[:int(n_episodes)]
    n = len(eps)
    x_all = np.stack([e["x"] for e in eps])
    gold_all = np.stack([e["gold"] for e in eps]).astype(np.int64)
    amp = bool(use_amp) and device.type == "cuda"
    flags = _eval_flags(plug)
    st_acc = {}
    preds = np.zeros((n, Q_PER_EP), dtype=np.int64)
    nll_sum = 0.0
    n_tok = 0
    t0 = time.time()
    model.eval()
    with torch.no_grad():
        for b0 in range(0, n, batch):
            b1 = min(b0 + batch, n)
            xb = torch.from_numpy(x_all[b0:b1].astype(np.int64)).to(device)
            gb = torch.from_numpy(gold_all[b0:b1]).to(device)
            if amp:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    _l0, _h0, state, ls0 = model.forward_chunk(xb[:, :CTX], state=None, flags=flags)
                    l1, _h1, _st1, ls1 = model.forward_chunk(xb[:, CTX:], state=state, flags=flags)
            else:
                _l0, _h0, state, ls0 = model.forward_chunk(xb[:, :CTX], state=None, flags=flags)
                l1, _h1, _st1, ls1 = model.forward_chunk(xb[:, CTX:], state=state, flags=flags)
            for dct in (ls0, ls1):
                for lk, st in dct.items():
                    _merge_stats(st_acc, {f"{lk}.{k}": v for k, v in st.items()})
            loc = torch.tensor(LOSS_LOCAL, dtype=torch.long, device=device)
            sel = l1.float()[:, loc, :]
            ce = F.cross_entropy(sel.transpose(1, 2), gb, reduction="sum")
            nll_sum += float(ce)
            n_tok += int(gb.numel())
            preds[b0:b1] = sel.argmax(-1).cpu().numpy()
    rows = _rows_arrays(preds, gold_all, 0, n)
    acc = float(np.mean(rows["top1"]))
    out = {
        "condition": cond, "plug": plug, "n_episodes": int(n),
        "n_queries": int(n * Q_PER_EP),
        "summary": {
            "top1_acc": round(acc, 6), "token_acc": round(acc, 6),
            "nll_per_token": round(nll_sum / max(n_tok, 1), 6),
            "nll_sum": round(nll_sum, 4), "n_tokens": int(n_tok),
            "chance_top1": CHANCE_TOP1,
        },
        "rows": rows,
        "engram_stats_eval": _mean_stats(st_acc) if st_acc else None,
        "elapsed_s": round(time.time() - t0, 1),
    }
    if cond == "true" and plug is None:
        g_q = gold_all.reshape(n, Q_PER_EP)
        wrong_gold = np.roll(g_q, -1, axis=1).reshape(n, Q_PER_EP)
        wrows = _rows_arrays(preds, wrong_gold, 0, n)
        out["wrong_value_control"] = {
            "summary": {"top1_acc": round(float(np.mean(wrows["top1"])), 6),
                        "token_acc": round(float(np.mean(wrows["top1"])), 6),
                        "chance_top1": CHANCE_TOP1, "n_queries": int(n * Q_PER_EP)},
            "rows": wrows,
            "definition": "same true forward pass; predictions scored against cyclically "
                          "permuted query gold (next pair's value)",
        }
    return out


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
        print(f"[p8-2l-e3-eval] exists, skipping {out_path}", flush=True)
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
            conditions[cond] = _run_condition(model, device, cond, plug=None,
                                              batch=int(args.batch), use_amp=not bool(args.no_amp))
            print(f"[p8-2l-e3-eval] {arm} [{budget}] {cond}: "
                  f"top1={conditions[cond]['summary']['top1_acc']:.4f} "
                  f"nll={conditions[cond]['summary']['nll_per_token']:.4f} "
                  f"({conditions[cond]['elapsed_s']}s)", flush=True)
            if cond == "true":
                conditions["wrong_value"] = conditions["true"]["wrong_value_control"]
                conditions["wrong_value"]["elapsed_s"] = 0.0
        if arm in ENGRAM_ARMS:
            for cond, pl in (("slow_only", "fast_off"), ("fast_only", "slow_off"),
                             ("gateoff", "gateoff"),
                             ("slow_only_matched", "slow_only_matched")):
                conditions[cond] = _run_condition(model, device, "true", plug=pl,
                                                  batch=int(args.batch),
                                                  use_amp=not bool(args.no_amp))
                conditions[cond]["posthoc_diagnostic"] = bool(cond == "slow_only_matched")
                print(f"[p8-2l-e3-eval] {arm} [{budget}] {cond}: "
                      f"top1={conditions[cond]['summary']['top1_acc']:.4f} ({conditions[cond]['elapsed_s']}s)",
                      flush=True)
    else:
        conditions["true"] = _run_condition(model, device, "true", plug=plug,
                                            batch=int(args.batch), use_amp=not bool(args.no_amp))
        print(f"[p8-2l-e3-eval] {arm}@{plug} [{budget}] true: "
              f"top1={conditions['true']['summary']['top1_acc']:.4f} "
              f"({conditions['true']['elapsed_s']}s)", flush=True)
    out = {
        "schema": "plastic_8k_2l_e3_eval_v1", "created_utc": now_utc(), "card_e3": CARD,
        "arm": arm, "budget": budget, "plug": plug, "config": cfg,
        "params": model.num_params(), "added_params": model.n_added_params(),
        "param_breakdown": analytic_param_breakdown(arm), "flops_per_token": flops_per_token(arm),
        "efficiency_spec": efficiency_spec(),
        "checkpoint": str(ckpt_path.relative_to(ROOT)).replace("\\", "/")
        if ckpt_path.is_relative_to(ROOT) else str(ckpt_path),
        "checkpoint_sha256": sha_or_none(ckpt_path),
        "train_step": int(ck["state"].get("step", -1)),
        "taskbed_spec": taskbed_spec(), "engram_spec": engram_spec(),
        "conditions": conditions,
        "elapsed_s": round(time.time() - t0, 1),
        "evidence_label": EVIDENCE_LABEL[budget],
    }
    out_path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[p8-2l-e3-eval] {arm}{'@' + plug if plug else ''} [{budget}] wrote {out_path} "
          f"({out['elapsed_s']}s)", flush=True)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


# ====================================================================== summarize
def _rows_for(eval_json, cond, metric="top1"):
    rows = eval_json["conditions"][cond]["rows"]
    return [{"id": rows["id"][i], "book": rows["book"][i], "correct": rows[metric][i]}
            for i in range(len(rows["id"]))]


def _pair_test(eva, evb, cond="true", metric="top1"):
    return e2c.paired_primary_test_fast(
        _rows_for(eva, cond, metric), _rows_for(evb, cond, metric),
        field="correct", cluster_key="book", n_boot=N_BOOT, seed=1234)


def _mark_cleared(rec):
    ci_cl = rec["cluster_bootstrap_pooled_ci_pp"]
    ci_task = rec["task_bootstrap_ci_pp"]
    improving = rec["diff_pp"] > 0
    rec["ci_cluster_excludes_zero"] = bool((ci_cl[0] > 0) if improving else (ci_cl[1] < 0))
    rec["ci_task_excludes_zero"] = bool((ci_task[0] > 0) if improving else (ci_task[1] < 0))
    rec["direction"] = "gain" if improving else ("loss" if rec["diff_pp"] < 0 else "tie")
    # post-hoc floor guard (added after fast, before mid): a formally cleared comparison
    # whose winner is still near the 12.5% chance floor is uninformative, not support.
    rec["above_floor_2x_chance"] = bool(max(rec.get("a_acc", 0.0), rec.get("b_acc", 0.0)) >=
                                        2.0 * CHANCE_TOP1)
    return rec


def _tail_train_ce(tr):
    hs = [h for h in tr.get("history", []) if "ce_task" in h]
    if not hs:
        return None
    tail = hs[-2:] if len(hs) >= 2 else hs
    return float(np.mean([h["ce_task"] for h in tail]))


def primary_family(evals, arms=None):
    """Holm m=4 primary family: (a, b, cond, label) -> paired tests + cleared flags."""
    recs = {}
    for a, b, cond, label in PRIMARY_COMPARISONS:
        if a not in evals or b not in evals:
            continue
        eva, evb = evals[a], evals[b]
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
    """Pre-registered fast learnability gate (protocol section 6)."""
    out = {}
    arms = arms or ENGRAM_ARMS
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
            "true_vs_shuffled": {"diff_pp": pt["diff_pp"],
                                 "mcnemar_p": pt["mcnemar_exact_p"]},
            "crit_ii_genuine_memory": mem_sign,
            "crit_iii_no_write_selectivity": crit_iii,
            "learnable": bool(crit_i and mem_sign and crit_iii),
        }
    out["any_learnable"] = any(v.get("learnable") for k, v in out.items()
                               if k in arms and isinstance(v, dict))
    return out


def classify_fast_reading(gate_passed: bool):
    return "LEARNABLE_RUN_MID" if gate_passed else "TASK_NOT_LEARNED_AT_FAST"


def classify_reading(primary_recs, gate_passed, retention_ok=True):
    key_del_plain = f"{PRIMARY}_vs_{PLAIN_REF}__true"
    key_del_dense = f"{PRIMARY}_vs_{DENSE_REF}__true"
    key_cons = f"{PRIMARY}_vs_{MATCHED}__slow_only"
    key_match_fast = f"{PRIMARY}_vs_{MATCHED}__true"
    delivery = bool(primary_recs.get(key_del_plain, {}).get("informative_gain") and
                    primary_recs.get(key_del_dense, {}).get("informative_gain"))
    cons = bool(primary_recs.get(key_cons, {}).get("informative_gain"))
    cons_formal = bool(primary_recs.get(key_cons, {}).get("cleared_gain"))
    match_fast = bool(primary_recs.get(key_match_fast, {}).get("informative_gain"))
    any_harm = any(r.get("direction") == "loss" and r.get("ci_cluster_excludes_zero") and
                   r.get("above_floor_2x_chance") and
                   r.get("holm_adjusted_p", 1.0) < 0.05 for r in primary_recs.values())
    if not gate_passed:
        return "TASK_NOT_LEARNED_AT_MID"
    if any_harm:
        return "HARM_REGRESSION"
    if delivery and cons and match_fast and retention_ok:
        return "ENGRAM_REPLAY_CONSOLIDATION_PRIMARY_SUPPORTED"
    if delivery and cons and retention_ok:
        return "ENGRAM_DELIVERY_AND_CONSOLIDATION_SUPPORTED_FAST_MATCHED_TIE"
    if delivery and not cons:
        if cons_formal:
            return "ENGRAM_DELIVERY_SUPPORTED_CONSOLIDATION_AT_FLOOR_UNINFORMATIVE"
        return "ENGRAM_DELIVERY_SUPPORTED_REPLAY_NOT_CLEARED"
    if cons and not delivery:
        return "CONSOLIDATION_ONLY_DELIVERY_NOT_CLEARED"
    return "NO_ENGRAM_GAIN_CLEARED"


def _load_train(budget, arm):
    p = train_dir(budget, arm) / "train.json"
    if not p.exists():
        return None
    return _read_json(p)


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


def retention_guard(evals):
    """Pre-registered retention / selectivity guards (protocol section 6)."""
    if PRIMARY not in evals:
        return {"healthy": False, "reason": "primary arm missing"}
    ev = evals[PRIMARY]
    out = {}
    cnd = ev["conditions"]
    a_true = cnd["true"]["summary"]["top1_acc"]
    a_fast = cnd["fast_only"]["summary"]["top1_acc"] if "fast_only" in cnd else None
    a_slow = cnd["slow_only"]["summary"]["top1_acc"] if "slow_only" in cnd else None
    a_no_write = cnd["no_write"]["summary"]["top1_acc"]
    a_shuffled = cnd["shuffled_memory"]["summary"]["top1_acc"]
    a_noisy = cnd["noisy_key"]["summary"]["top1_acc"]
    a_mask = cnd["mask_key"]["summary"]["top1_acc"]
    # no significant harm of adding slow path over fast-only (paired McNemar)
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
    rows_t = _rows_for(ev, "true", "top1")
    rows_s = _rows_for(ev, "shuffled_memory", "top1")
    pt_sh = e2c.paired_primary_test_fast(rows_t, rows_s, field="correct", cluster_key="book",
                                         n_boot=N_BOOT, seed=1234)
    g_sel = bool(a_no_write <= 0.25 and a_mask <= 0.25)
    g_mem = bool(a_true > a_shuffled and pt_sh["mcnemar_exact_p"] < 0.05)
    g_noharm = not harm
    out = {
        "true_top1": a_true, "fast_only_top1": a_fast, "slow_only_top1": a_slow,
        "no_write_top1": a_no_write, "mask_key_top1": a_mask, "noisy_key_top1": a_noisy,
        "shuffled_memory_top1": a_shuffled,
        "true_vs_shuffled_mcnemar_p": pt_sh["mcnemar_exact_p"],
        "slow_vs_fast_only_noharm": g_noharm, "true_vs_fast_only_mcnemar_p": harm_p,
        "gate_selectivity_ok": g_sel, "genuine_memory_ok": g_mem,
        "healthy": bool(g_sel and g_mem and g_noharm),
    }
    return out


def summarize_cmd(args=None):
    budget = getattr(args, "budget", None) or DEFAULT_BUDGET
    bspec = budget_spec(budget)
    arms_arg = getattr(args, "arms", None)
    if arms_arg:
        arms = [a for a in str(arms_arg).replace(",", " ").split() if a]
    else:
        arms = list(MID_ARMS if budget == MID else ARMS)
    arms = [a for a in arms if a in ARM_SPECS]
    evs, ev_src = {}, {}
    ed = evals_dir(budget)
    for arm in arms:
        p = ed / f"{eval_tag(arm)}.json"
        if not p.exists():
            raise FileNotFoundError(f"missing eval {p}")
        evs[arm] = _read_json(p)
        ev_src[arm] = (str(p.relative_to(ROOT)).replace("\\", "/")
                       if p.is_relative_to(ROOT) else str(p))
    trains = {arm: _load_train(budget, arm) for arm in arms}
    out_json, out_md = results_paths(budget)

    res = {
        "schema": "plastic_8k_2l_e3_results_v1", "created_utc": now_utc(), "card": CARD,
        "parent_card_2l": PARENT_CARD_2L, "e2_card": E2_CARD, "e2c_card": E2C_CARD,
        "budget": budget, "budget_spec": bspec, "seed": SEED,
        "pre_registered": bool(budget == FAST), "single_seed": True,
        "evidence_label": EVIDENCE_LABEL[budget], "protocol": PROTOCOL,
        "taskbed_spec": taskbed_spec(), "engram_spec": engram_spec(),
        "efficiency_spec": efficiency_spec(), "arms_in_summary": arms,
        "eval_sources": ev_src, "arms": {},
    }
    for arm in arms:
        ev, tr = evs[arm], trains.get(arm)
        res["arms"][arm] = {
            "status": ARM_SPECS[arm]["status"], "layout": ARM_SPECS[arm]["layout"],
            "kind": ARM_SPECS[arm]["kind"], "d_ff": ARM_SPECS[arm]["d_ff"],
            "replay_mode": ARM_SPECS[arm].get("replay_mode"),
            "params": ev.get("params"), "added_params": ev.get("added_params"),
            "param_breakdown": analytic_param_breakdown(arm),
            "flops_per_token": flops_per_token(arm)["total"],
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

    prim = primary_family(evs, arms)
    gate = learnability_gate(evs, trains)
    ret = retention_guard(evs)
    res["primary_family"] = {
        "endpoint": "held-out dev associative recall top-1 (4,096 queries / 512 episodes, "
                    "single value token, chance 12.5%); M1 delivery on `true`, M2 "
                    "consolidation on `slow_only` (fast buffer off), vs matched-extra-token",
        "holm_m": HOLM_M, "comparisons": prim,
    }
    res["learnability_gate"] = gate
    res["retention_guard"] = ret

    # secondary descriptive comparisons (not confirmatory)
    sec = {}
    def _sec(a, b, cond):
        if a in evs and b in evs and cond in evs[a]["conditions"] and cond in evs[b]["conditions"]:
            pt = _pair_test(evs[a], evs[b], cond, "top1")
            _mark_cleared(pt)
            sec[f"{a}_vs_{b}__{cond}"] = pt
    for b in (PLAIN_REF, DENSE_REF, MATCHED):
        _sec(PRIMARY, b, "true")
        if b == MATCHED:
            _sec(PRIMARY, b, "slow_only")
            _sec(PRIMARY, b, "fast_only")
        for c in ("noisy_key", "mask_key", "shuffled_memory", "no_write"):
            _sec(PRIMARY, b, c)
    _sec(DENSE_REF, PLAIN_REF, "true")
    # per-arm memory-use checks: true vs shuffled_memory, true vs no_write, true vs mask_key
    for arm in arms:
        ev = evs[arm]
        for c in ("shuffled_memory", "no_write", "mask_key", "noisy_key"):
            if c in ev["conditions"]:
                pt = e2c.paired_primary_test_fast(_rows_for(ev, "true", "top1"),
                                                  _rows_for(ev, c, "top1"),
                                                  field="correct", cluster_key="book",
                                                  n_boot=N_BOOT, seed=1234)
                _mark_cleared(pt)
                sec[f"{arm}_true_vs_{c}"] = pt
        if arm in ENGRAM_ARMS:
            for c in ("slow_only", "fast_only", "gateoff"):
                if c in ev["conditions"] and c != "true":
                    pt = e2c.paired_primary_test_fast(_rows_for(ev, "true", "top1"),
                                                      _rows_for(ev, c, "top1"),
                                                      field="correct", cluster_key="book",
                                                      n_boot=N_BOOT, seed=1234)
                    _mark_cleared(pt)
                    sec[f"{arm}_true_vs_{c}"] = pt
    res["secondary"] = sec

    gate_passed = bool(gate.get("any_learnable"))
    reading = classify_reading(prim, gate_passed, retention_ok=ret.get("healthy", False))
    res["verdict"] = {
        "budget_verdict": EVIDENCE_LABEL[budget],
        "fast_gate_passed": gate_passed,
        "fast_verdict": classify_fast_reading(gate_passed),
        "reading": reading,
        "policy": "primary comparisons cleared only if diff>0 AND 512-episode cluster "
                  "bootstrap 95% CI excludes 0 AND query paired bootstrap 95% CI excludes 0 "
                  "AND exact two-sided McNemar Holm-adjusted p<.05 (Holm m=4). Fast is a "
                  "1.23M-token smoke (NOT semantic evidence); if the fast learnability gate "
                  "fails, no mid is run and the result is TASK_NOT_LEARNED_AT_FAST.",
    }
    res["_jsonable_marker"] = True
    res = _jsonable(res)
    out_json.write_text(json.dumps(res, indent=1), encoding="utf-8")
    md = _render_md(res, evs)
    out_md.write_text(md, encoding="utf-8")
    print(f"[p8-2l-e3-summarize] {budget}: reading={reading} gate={gate_passed} "
          f"wrote {out_json.name} + {out_md.name}", flush=True)
    return res


def _render_md(res, evs):
    L = []
    A = L.append
    b = res["budget"]
    A(f"# E3 engram replay-consolidation — budget `{b}` (card {CARD})")
    A("")
    A(f"_created {res['created_utc']} - single seed 20261224 - 2L/8k skeleton - "
      f"local only_")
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
    A(f"- retention guard healthy: **{ret.get('healthy')}** "
      f"(true={ret.get('true_top1')}, fast_only={ret.get('fast_only_top1')}, "
      f"slow_only={ret.get('slow_only_top1')}, no_write={ret.get('no_write_top1')}, "
      f"mask={ret.get('mask_key_top1')}, shuffled={ret.get('shuffled_memory_top1')})")
    A("")
    A("## Task and mechanism")
    A("")
    tb = res["taskbed_spec"]
    en = res["engram_spec"]
    A(f"- synthetic associative recall: {tb['n_pairs']} key->value pairs written in chunk 0 "
      f"(single-token keys from {tb['key_symbols']} symbols, values uniform from "
      f"{tb['value_symbols']} symbols, fresh mapping per episode); {tb['q_per_ep']} queries "
      f"in chunk 1 after a {tb['gap_distance']}-token cross-boundary memory gap; chance "
      f"top-1 = {tb['chance_top1']}.")
    A(f"- fast engram bank: {en['n_slots']} slots, sparse key d_k={en['dk']} top-k={en['kwta']} "
      f"(support fraction {en['kwta'] / en['dk']:.4f}), value d_v={en['dv']}, top-{en['topk_read']} "
      f"read, K={en['cleanup_k']} cleanup readout, content-feature gate; novelty alloc rule "
      f"tau={en['tau_alloc']}.")
    A(f"- slow consolidation: utility-weighted replay (utility = novelty at write), "
      f"R={en['replay_steps']} inner SGD steps lr={en['replay_lr']} on per-episode low-rank "
      f"adapter rank {en['slow_rank']} over a fixed random basis ({en['slow_rank']}x{en['dv']} "
      f"= {en['slow_rank'] * en['dv']} floats/episode).")
    A("- matched-extra-token control: identical layer/params/capacity and replay steps, but "
      "replay targets a FIXED random key->value mapping (no content replay).")
    A("")
    A("## Arms and efficiency")
    A("")
    A("| arm | status | kind | replay | params | added | FLOPs/tok | train s | tok/s | peak VRAM MiB |")
    A("|---|---|---|---|---|---|---|---|---|---|")
    for arm, rec in res["arms"].items():
        tr = rec.get("train") or {}
        A(f"| {arm} | {rec['status']} | {rec['kind']} | {rec['replay_mode']} | {rec['params']} | "
          f"{rec['added_params']} | {rec['flops_per_token']} | {tr.get('train_seconds')} | "
          f"{tr.get('tok_per_s')} | {tr.get('peak_vram_mib')} |")
    eff = res["efficiency_spec"]
    A("")
    A(f"- efficiency accounting: engram added params {eff['engram_added_params']} vs dense "
      f"parent plastic {eff['dense_parent_added_params']} "
      f"(x{eff['dense_parent_added_params'] / max(eff['engram_added_params'], 1):.2f} fewer); "
      f"engram added FLOPs/token {eff['engram_flops_per_token_amortized']} "
      f"({eff['engram_flops_breakdown_per_token']}) vs dense parent plastic "
      f"{eff['dense_parent_plastic_flops_per_token']} "
      f"(ratio {eff['engram_added_flops_ratio_vs_dense_plastic']}); total FLOPs/token "
      f"{eff['engram_total_flops_per_token']} vs dense parent "
      f"{eff['dense_parent_total_flops_per_token']}.")
    A(f"- state: fast bank capacity {eff['engram_fast_bank_state_floats_capacity']} floats "
      f"(active 8 slots {eff['engram_fast_bank_state_floats_active_8slots']}), slow "
      f"consolidated state {eff['engram_slow_state_floats_per_episode']} floats/episode, "
      f"fixed basis {eff['engram_fixed_basis_floats']} floats; dense parent fast state "
      f"{eff['dense_parent_fast_state_floats']} floats. Active position fraction "
      f"{eff['active_position_fraction']}, key support fraction {eff['key_support_fraction']}.")
    A("")
    A("## Condition table (top-1 accuracy; chance 12.5%)")
    A("")
    conds = []
    for arm, rec in res["arms"].items():
        for c in rec["conditions"]:
            if c not in conds:
                conds.append(c)
    hdr = "| arm | " + " | ".join(conds) + " |"
    A(hdr)
    A("|---" * (len(conds) + 1) + "|")
    for arm, rec in res["arms"].items():
        A(f"| {arm} | " + " | ".join(
            f"{100 * rec['conditions'].get(c, {}).get('top1_acc', float('nan')):.2f}%"
            if c in rec["conditions"] else "-" for c in conds) + " |")
    A("")
    A("## Primary family (Holm m=4; cleared iff diff>0, both CIs exclude 0, Holm p<.05; "
      "informative gain additionally requires winner >= 2x chance = 25%)")
    A("")
    A("| comparison | condition | n | A | B | diff pp | cluster CI pp | task CI pp | McNemar p | Holm p | cleared | above floor | informative |")
    A("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for kk, r in res["primary_family"]["comparisons"].items():
        A(f"| {r['comparison']} | {r['condition']} | {r['n']} | {100 * r['a_acc']:.2f}% | "
          f"{100 * r['b_acc']:.2f}% | {r['diff_pp']:+.2f} | {_fmt_ci(r['cluster_bootstrap_pooled_ci_pp'])} | "
          f"{_fmt_ci(r['task_bootstrap_ci_pp'])} | {r['mcnemar_exact_p']:.6g} | "
          f"{r['holm_adjusted_p']:.6g} | **{r['cleared_gain']}** | {r.get('above_floor_2x_chance')} | "
          f"{r.get('informative_gain')} |")
    A("")
    A("## Learnability gate (pre-registered)")
    A("")
    A("| arm | tail CE | true | shuffled | no_write | crit i | true vs shuffled (diff pp, p) | crit ii | crit iii | learnable |")
    A("|---|---|---|---|---|---|---|---|---|---|")
    for arm, g in res["learnability_gate"].items():
        if arm == "any_learnable" or not isinstance(g, dict):
            continue
        A(f"| {arm} | {g['train_tail_ce']} | {100 * g['true_top1']:.2f}% | "
          f"{100 * g['shuffled_memory_top1']:.2f}% | {100 * g['no_write_top1']:.2f}% | "
          f"{g['crit_i_performance_or_train_ce']} | {g['true_vs_shuffled']['diff_pp']:+.2f}, "
          f"{g['true_vs_shuffled']['mcnemar_p']:.6g} | {g['crit_ii_genuine_memory']} | "
          f"{g['crit_iii_no_write_selectivity']} | {g['learnable']} |")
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
    A("- `slow_only_matched` (engram arms only) is a POST-HOC DIAGNOSTIC added after the fast "
      "run and before mid: slow-only readout direction rescaled to the fast readout amplitude "
      "(training constants unchanged; not pre-registered).")
    A("- The floor guard (`above_floor_2x_chance` / `informative_gain`, winner >= 25%) is a "
      "POST-HOC guard added after the fast run and before mid so that a formally significant "
      "difference between two arms that are both at the 12.5% chance floor is reported as "
      "uninformative, not as support.")
    A("- All constants (taskbed, engram geometry d_k 512 / k-WTA 16 / d_v 64, arms, budgets, "
      "endpoint, Holm m=4 family, learnability gate, verdict rules) were fixed in "
      "`plastic_8k_2l_e3.py` + `configs/plastic_8k_2l_e3.json` + "
      "`engram_replay_consolidation_protocol.md` before any fast/exploratory-mid training.")
    A("- No text data is used (no frozen ruler, no text NTP in the mix); the frozen v1/v2 task "
      "files are never opened; frozen v1 meta sha check (013f9f75d411f01f) is part of audit.")
    A("- Local only: no rental, no push, no subagents; chunked <=150 s slices with resume and "
      ">=20-30 s cooling; old parent modules/checkpoints untouched.")
    A("")
    return "\n".join(L) + "\n"


# ====================================================================== smoke/sanity
def smoke_cmd(args=None):
    device = p8.device_of(getattr(args, "device", None) if args else None)
    arms = list(FAST_ARMS)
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
            x_np, gold_np, _ = build_train_batch(s)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                enabled=device.type == "cuda"):
                loss, info = e3_step_loss(model, x_np, gold_np, device)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), p8.GRAD_CLIP)
            opt.step()
            losses.append(float(info["ce_task"]))
        dt = time.time() - t0
        peak = None
        if device.type == "cuda":
            peak = round(int(torch.cuda.max_memory_allocated()) / 1048576.0, 1)
            torch.cuda.empty_cache()
        rec = {"arm": arm, "device": str(device), "params": model.num_params(),
               "added_params": model.n_added_params(), "step_seconds": round(dt / 4.0, 3),
               "peak_vram_mib": peak, "losses": losses,
               "finite": bool(all(math.isfinite(v) for v in losses)),
               "flops_per_token": flops_per_token(arm), "config": cfg}
        out[arm] = rec
        (SMOKE_DIR / f"{arm}.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
        print(f"[p8-2l-e3-smoke] {arm}: step_s={rec['step_seconds']} peak_mib={peak} "
              f"losses={[round(v, 3) for v in losses]}", flush=True)
        del model, opt
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return out


def sanity_cmd(args=None):
    """Tiny CPU sanity: loss decrease, bank write/retrieval, replay update, gradient flow."""
    ART.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")
    p8.seed_all(SEED)
    model, cfg = build_model(PRIMARY, tiny=True, seed=SEED, device=device)
    # use tiny-compatible synthetic symbols: tiny d_model still uses the same symbol table
    x_np, gold_np, eps = build_train_batch(0)
    xb = torch.from_numpy(x_np).long()
    gb = torch.from_numpy(gold_np).long()
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(p8.BETA1, p8.BETA2))
    losses = []
    first_stats = None
    for s in range(12):
        opt.zero_grad(set_to_none=True)
        loss, info = e3_step_loss(model, x_np, gold_np, device)
        loss.backward()
        if s == 0:
            first_stats = info["stats"]
        gn = {k: float(v.grad.norm()) for k, v in model.named_parameters()
              if v.grad is not None and ("engram" in k)}
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(info["ce_task"]))
    # single-episode bank checks (tiny model, eval mode)
    model.eval()
    with torch.no_grad():
        ep = eps[0]
        xs = torch.from_numpy(ep["x"]).long().unsqueeze(0)
        logits0, _h0, st0, ls0 = model.forward_chunk(xs[:, :CTX], state=None)
        est0 = ls0["engram"]
        logits1, _h1, st1, ls1 = model.forward_chunk(xs[:, CTX:], state=st0)
        est1 = ls1["engram"]
        engr = st0["engram"]
        active = float(engr["occ"].sum())
        keys = engr["keys"][0]
        supp = (keys.abs() > 1e-8).float().sum(-1)
        kn = keys.norm(dim=-1)
        cos = keys @ keys.T
        off = cos[~torch.eye(keys.shape[0], dtype=torch.bool)]
        slow_norm = float(engr["w2"].norm())
        # slow-only readout vs stored values cosine
        b_idx = torch.arange(1)
        w2 = engr["w2"][0]
        q = engr["keys"][0]
        feat = q @ (model.engram.slow_w1.detach())
        pred = feat @ w2
        coslv = (pred * engr["vals"][0]).sum(-1) / (pred.norm(dim=-1) * engr["vals"][0].norm(dim=-1) + 1e-8)
    out = {
        "schema": "plastic_8k_2l_e3_sanity_v1", "created_utc": now_utc(), "card": CARD,
        "tiny_cfg": cfg, "losses": [round(v, 4) for v in losses],
        "loss_first": round(losses[0], 4), "loss_last": round(losses[-1], 4),
        "loss_decreased": bool(losses[-1] < losses[0]),
        "grad_norm_engram_first_step": {k: round(v, 6) for k, v in gn.items()},
        "bank_writes": int(est0["n_writes"]), "bank_alloc": int(est0["n_alloc"]),
        "bank_overwrite": int(est0["n_overwrite"]),
        "bank_active_slots": active,
        "key_support_mean": round(float(supp[:N_PAIRS].mean()), 3),
        "key_norm_mean": round(float(kn[:N_PAIRS].mean()), 5),
        "pairwise_key_cos_mean": round(float(off.mean()), 5),
        "slow_w2_norm": round(slow_norm, 5),
        "slow_readout_cos_to_stored_values": round(float(coslv.mean()), 5),
        "read_gate_true_cue": round(float(est1.get("read_gate", float("nan"))), 5),
        "read_s_max_true_cue": round(float(est1.get("read_s_max", float("nan"))), 5),
        "replay_mse": round(float(est0.get("replay_mse", float("nan"))), 5),
        "replay_cos": round(float(est0.get("replay_cos", float("nan"))), 5),
        "first_step_stats": first_stats,
    }
    SANITY_PATH.write_text(json.dumps(_jsonable(out), indent=1), encoding="utf-8")
    print(f"[p8-2l-e3-sanity] losses {out['loss_first']} -> {out['loss_last']} "
          f"writes={out['bank_writes']} alloc={out['bank_alloc']} active={active} "
          f"slow_cos={out['slow_readout_cos_to_stored_values']} gate={out['read_gate_true_cue']}",
          flush=True)
    return out


def layout_table():
    rows = []
    for arm in ARMS:
        pb = analytic_param_breakdown(arm)
        fl = flops_per_token(arm)
        rows.append({"arm": arm, "params": pb["total"], "added": pb.get("engram", pb.get("plastic", 0)),
                     "flops_per_token": fl["total"]})
    print(json.dumps({"arms": rows, "efficiency_spec": efficiency_spec()}, indent=1))
    return rows


def main():
    ap = argparse.ArgumentParser(description="E3 engram two-system replay-consolidation")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("snapshot-mid")
    p.add_argument("--force", action="store_true")

    sub.add_parser("audit")
    sub.add_parser("probe")
    sub.add_parser("layout")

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
    elif args.cmd == "audit":
        audit_cmd(args)
    elif args.cmd == "probe":
        probe_cmd(args)
    elif args.cmd == "layout":
        layout_table()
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
