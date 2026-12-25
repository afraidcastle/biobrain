"""plastic_8k_2l_e4.py — E4: tag-and-capture synaptic cascade (fast trace -> intermediate
tag -> capture-gated slow weight).

Card t_9ed5e777. Isolated add-on over frozen parents `plastic_8k.py` (t_b68d52d0),
`plastic_8k_2l.py` (t_247094ac), `plastic_8k_2l_e2.py` (t_f70a94e0),
`plastic_8k_2l_e2c.py` (t_7da4e6d9, stats helpers imported read-only) and the E3 engram
card module `plastic_8k_2l_e3.py` (t_ae000ebd, read-only reference for params/state/FLOPs).
No parent file is modified. Pre-registered in `tag_capture_cascade_protocol.md` +
`configs/plastic_8k_2l_e4.json` BEFORE any fast or exploratory-mid training.

Three-variable synaptic cascade (`CascadeLayer`, one side-path before `ln_f`; NOT an
engram slot bank and NOT two decay constants on the same state):
  * e (fast eligibility trace, d_k x d_v per episode): updated by coincident pre/post
    activity at a content-triggered write position (value token t preceded by key token
    t-1):  e <- lam_e e + q_{t-1} (x) v_t ; decays with tau_e = 4 tokens; NEVER read out.
  * tau (intermediate synaptic tag, d_k x d_v): induced from the eligibility state through
    a saturating soft-threshold nonlinearity:  tau <- lam_tau tau + g_ind(e_after),
    g_ind(e) = e * sigmoid(kappa (|e| - theta)); decays with the capture window W = 24
    tokens; READ OUT (short-term memory) but can NEVER write the slow weight.
  * W (slow consolidated weight, d_k x d_v): updated ONLY at a capture event whose
    utility/novelty signal is active:  W <- lam_slow W + eta_c * S_t * tau(t) ; capture
    consumes the tag (tau <- 0); decays with tau_slow = 4096 tokens; READ OUT (long-term
    memory).
  Capture/stabilisation rule (pre-registered): the capture event is the task-level
  utility/reward marker token CAP_MARK; S_t = 1[ids_t == CAP_MARK] (utility burst, 1.0);
  the effective capture window is the tag decay W (soft exponential window; lags 9-23
  tokens in-window, old-block lags 73-87 tokens => <=5% tag amplitude at capture).
  Readout at every key-token position: r_tag = q^T tau(t), r_slow = q^T W(t),
  r = gate * read_scale * (r_tag + r_slow), gate = sigmoid(MLP([log1p|r_tag|,
  log1p|r_slow|, cos(r_tag, r_slow)])); injected through w_out (d_v -> d) into the
  residual stream. All state updates are differentiable (BPTT across chunks).

Arms (3 new + 2 reused parent definitions, all from scratch on the identical stream,
seed 20261224, same data/order/loss/optimizer/budget; parents and E3 artifacts untouched):
  e4-cascade    NEW primary: full tag + capture (e, tau, W)          added 247,338 params
  e4-tag-only   NEW control: identical layer/params/state capacity, capture ablated
                (no W transfer; W state stays zero)                same params
  e4-single     NEW control: single-timescale matched-capacity memory: ONE state matrix
                W1 (3*d_k x d_v = 98,304 floats, same total state floats as e+tau+W) with
                a single decay tau_1 = 512 tokens; key code expanded to matched width by
                two fixed random orthogonal projections (+0 trainable params); no tag,
                no capture event; same encoders/gate/readout/read_scale.
  2l-p0         reused plain 2L/8k parent reference (6,786,816 params)
  2l-p1         reused dense fast-weight parent reference (7,574,800 params)

Taskbed (learnability-gated capture-gated long-gap retention, 768 tokens = 3 chunks of
256; cross-chunk probes cannot be reached by chunk-local attention, probes sit in chunk 2
so study -> probe gap is 433-497 tokens > ctx 256):
  chunk 0 (study):
    pos 0 STUDY_MARK; block A pos 1..16: 8 pairs [key_i, vA_i] (8 key symbols, values
    uniform from 8 value symbols, fresh random mapping per episode);
    pos 25 CAP_A slot; block B pos 65..80: SAME 8 key symbols in the SAME order with
    conflicting values vB_i != vA_i (vB_i = vA_i + offset_i mod 8, offset 1..7);
    pos 89 CAP_B slot.
  capture timing (balanced per step; the captured block is the gold block):
    capture="A": CAP_MARK at pos 25 (A tag lags at capture 9..23, in window W=24; B is
                 written AFTER capture at 65..80 and its tags are never captured)
    capture="B": CAP_MARK at pos 89 (B lags 9..23 in window; A lags 73..87 => decayed)
    capture=None (control): no CAP_MARK; gold is the would-be block (A if idx even else B)
  chunk 1 pos 256..511: filler (long-gap chunk)
  chunk 2 (probe, local 0..23): Q = 8 queries [CUE_MARK, key, SENT], gold = value token of
    the captured block at the key position (supervised next-token, local 1,4,...,22;
    zero value tokens anywhere in chunks 1-2); trailing filler.
  Train cue mixture true 0.70 / noisy_key 0.15 / mask_key 0.15 (15 masked queries force
  the readout to be content-gated). Dev conditions: true (512 eps, even idx cap_A / odd
  cap_B => 256+256), cap_A / cap_B derived subsets, no_capture, shuffled_memory,
  random_write, no_write, noisy_key, mask_key, short_gap (probe moved to chunk 1),
  wrong_value (rolled gold). Plug conditions: tag_off / slow_off / gateoff, capture-window
  sweep W_8..W_96 (cascade), single-timescale sweep tau_16..tau_4096, and a capture-lag
  retention curve (diag `lag_curve`: single block A + CAP_MARK at lag L = 2..192).

Budgets: fast 300 steps x 6,144 = 1,843,200 tokens (pre-registered smoke + learnability
gate, label FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE); exploratory mid 3,255 steps x 6,144 =
19,998,720 tokens (~20M; EXPLORATORY, NOT pre-registered, isolated snapshot; run only if
the fast learnability gate passes).

Subcommands
  snapshot-mid  write isolated mid snapshot (hashes + code copy)
  audit         layout/train-dev/probe/leakage audit -> runs/plastic_8k_2l_e4/audit_2l_e4.json
  probe         no-state predictability probe -> runs/plastic_8k_2l_e4/probe_e4.json
  train         --arm <arm> --budget fast|mid [--resume] [--max-seconds S] [--max-steps N]
  eval          --arm <arm> --budget ... [--plug tag_off|slow_off|gateoff|W_<n>|tau_<n>]
  diag          capture-lag retention curve (lag_curve) for selected arms
  summarize     --budget fast|mid [--arms ...] -> plastic_8k_2l_e4_results_<budget>.{json,md}
  smoke         4-step GPU smoke per arm (timing/VRAM) -> runs/plastic_8k_2l_e4/smoke/
  sanity        tiny CPU loss-decrease + cascade state checks -> runs/.../sanity.json
  layout        analytic param / FLOPs / state table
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
import plastic_8k_2l_e3 as e3mod  # noqa: E402
import stats_conventions as sc  # noqa: E402

# --------------------------------------------------------------------- constants
CARD = "t_9ed5e777"
PARENT_CARD_E3 = e3mod.CARD         # t_ae000ebd
PARENT_CARD_2L = m2.CARD_2L          # t_247094ac
PROTOCOL = "tag_capture_cascade_protocol.md"

ART = ROOT / "runs" / "plastic_8k_2l_e4"
FAST_DIR = ART / "fast"
MID_DIR = ART / "exploratory_mid_snapshot"
SMOKE_DIR = ART / "smoke"
SANITY_PATH = ART / "sanity.json"
AUDIT_PATH = ART / "audit_2l_e4.json"
PROBE_PATH = ART / "probe_e4.json"
CONFIG_MIRROR = ROOT / "configs" / "plastic_8k_2l_e4.json"

VOCAB, CTX, D_MODEL, N_LAYERS = m2.VOCAB, m2.CTX, m2.D_MODEL, m2.N_LAYERS
SEED = m2.SEED                        # 20261224
TRAIN_SEED = 20261224
DEV_SEED = 20261225
SPLIT_TAGS = {"train": 101, "dev": 201}

# ---- taskbed layout (768 tokens = 3 chunks of 256) ----
EP_LEN = 768
EP_CHUNKS = EP_LEN // CTX             # 3
EPISODES_PER_STEP = 8
TOKENS_PER_STEP = EPISODES_PER_STEP * EP_LEN   # 6144
N_PAIRS = 8
N_KEY_SYMBOLS = 8
N_VAL_SYMBOLS = 8
PAIR_LEN = 2
STUDY_MARK_POS = 0
BLOCK_A_START = 1
BLOCK_A_END = BLOCK_A_START + N_PAIRS * PAIR_LEN - 1      # 16
CAP_A_POS = 25
BLOCK_B_START = 65
BLOCK_B_END = BLOCK_B_START + N_PAIRS * PAIR_LEN - 1      # 80
CAP_B_POS = 89
PROBE_START = 2 * CTX                 # 512 (chunk 2, long gap)
PROBE_END = PROBE_START + N_PAIRS * 3 - 1                 # 535
SHORT_GAP_PROBE_START = CTX           # 256 (chunk 1, diagnostic short-gap probe)
SHORT_GAP_PROBE_END = SHORT_GAP_PROBE_START + N_PAIRS * 3 - 1   # 279
SHORT_GAP_PROBE_CHUNK = 1
PROBE_CHUNK = 2
Q_PER_EP = N_PAIRS
Q_LEN = 3
# cross-chunk long-gap distances (all > ctx 256 from study/capture to chunk-2 probe)
GAP_STUDY_A_TO_PROBE = (PROBE_START + 1) - BLOCK_A_END     # 513 - 16 = 497
GAP_STUDY_B_TO_PROBE = (PROBE_START + 1) - BLOCK_B_END     # 513 - 80 = 433
GAP_CAP_A_TO_PROBE = (PROBE_START + 1) - CAP_A_POS         # 488
GAP_CAP_B_TO_PROBE = (PROBE_START + 1) - CAP_B_POS         # 424
GAP_STUDY_A_TO_SHORT_PROBE = (SHORT_GAP_PROBE_START + 1) - BLOCK_A_END  # 241
GAP_STUDY_B_TO_SHORT_PROBE = (SHORT_GAP_PROBE_START + 1) - BLOCK_B_END  # 177

# ---- synthetic symbol table (ids inside vocab 8192, pairwise disjoint, distinct from E3) ----
KEY_IDS = list(range(6400, 6400 + N_KEY_SYMBOLS))
VALUE_IDS = list(range(6500, 6500 + N_VAL_SYMBOLS))
FILL_ID = 6600
STUDY_MARK_ID = 6700
CUE_MARK_ID = 6701
CAP_MARK_ID = 6702
MASK_PARTIAL_ID = 6703
SENT_ID = 6704

CUE_TRAIN_PROBS = (0.70, 0.15, 0.15)   # true, noisy_key, mask_key
CUE_MODES = ("true", "noisy_key", "mask_key")
DEV_CONDITIONS = ("true", "no_capture", "shuffled_memory", "random_write", "no_write",
                  "noisy_key", "mask_key", "short_gap")
PLUG_CONDITIONS = ("tag_off", "slow_off", "gateoff")
CHANCE_TOP1 = 1.0 / N_VAL_SYMBOLS      # 0.125
LOSS_GLOBAL = [PROBE_START + j * Q_LEN + 1 for j in range(Q_PER_EP)]     # 513,516,...,534
LOSS_LOCAL = [p - PROBE_START for p in LOSS_GLOBAL]                     # 1,4,...,22
SHORT_LOSS_LOCAL = [SHORT_GAP_PROBE_START + j * Q_LEN + 1 - SHORT_GAP_PROBE_START
                    for j in range(Q_PER_EP)]                               # 1,4,...,22
assert LOSS_LOCAL == SHORT_LOSS_LOCAL
assert all(0 <= p < CTX for p in LOSS_LOCAL)

DEV_EPISODES = 512
N_BOOT = 4000
HOLM_M = 4

# ---- cascade geometry (pre-registered) ----
CS_DK = 512
CS_KWTA = 16
CS_DV = 64
CS_TAU_E = 4.0            # fast eligibility trace timescale (tokens)
CS_WINDOW = 24.0          # intermediate tag decay / capture window W (tokens)
CS_TAU_SLOW = 4096.0      # slow weight timescale (tokens)
CS_IND_KAPPA = 4.0        # soft-threshold tag induction slope
CS_IND_THETA = 0.25       # soft-threshold tag induction threshold
CS_GATE_HIDDEN = 8
CS_READ_SCALE_INIT = 1.0
CS_SINGLE_TAU = 512.0     # single-timescale matched-capacity control decay (tokens)
CS_SINGLE_MULT = 3        # matched state: 3 x d_k key width (3*dk*dv == 3 matrices)
CS_ETA_E = 1.0
CS_ETA_CAPTURE = 1.0
CS_CAPTURE_SIGNAL = "S_t = 1[ids_t == CAP_MARK] (task-level utility/reward burst, 1.0)"
CS_TAG_CONSUME = "capture consumes the tag: tau <- 0 after transfer at a capture event"
# capture-window / single-timescale eval sweeps (pre-registered plug lists)
WINDOW_SWEEP = (8.0, 12.0, 16.0, 32.0, 48.0, 96.0)
TAU1_SWEEP = (16.0, 32.0, 64.0, 256.0, 512.0, 4096.0)
LAG_CURVE = (2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192)
LAG_EPISODES = 256

# ---- budgets ----
FAST, MID, DEFAULT_BUDGET = "fast", "mid", "fast"
N_MID_STEPS = 3255            # 3255 x 6144 = 19,998,720 tokens (~20M)
BUDGETS = {
    FAST: {"steps": 300, "warmup": 30, "ckpt_every": 100, "log_every": 25,
           "tokens_total": 300 * TOKENS_PER_STEP},
    MID: {"steps": N_MID_STEPS, "warmup": 300, "ckpt_every": 250, "log_every": 50,
          "tokens_total": N_MID_STEPS * TOKENS_PER_STEP},
}
EVIDENCE_LABEL = {
    FAST: ("FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE — 300 steps x 6,144 = 1,843,200 tokens "
           "(0.26 tok/param, far below any capability budget); plumbing/learnability smoke "
           "only, NOT semantic evidence about tag-and-capture."),
    MID: ("EXPLORATORY_MID_NOT_PREREGISTERED — 3,255 steps x 6,144 = 19,998,720 tokens, "
          "isolated snapshot, single seed 20261224; directional probe only, NOT "
          "pre-registered evidence."),
}

# ---- arms ----
NEW_ARMS = ("e4-cascade", "e4-tag-only", "e4-single")
REUSED_DEFS = ("2l-p0", "2l-p1")
ARMS = ("2l-p0", "2l-p1", "e4-cascade", "e4-tag-only", "e4-single")
CASCADE_ARMS = NEW_ARMS
PRIMARY = "e4-cascade"
TAGONLY = "e4-tag-only"
SINGLE = "e4-single"
PLAIN_REF = "2l-p0"
DENSE_REF = "2l-p1"
MODE_BY_ARM = {PRIMARY: "cascade", TAGONLY: "tag_only", SINGLE: "single"}
FAST_ARMS = ARMS
MID_ARMS = ARMS
PLUGS = {
    PRIMARY: tuple(["tag_off", "slow_off", "gateoff"] +
                   [f"W_{int(w)}" for w in WINDOW_SWEEP]),
    TAGONLY: ("tag_off", "slow_off", "gateoff"),
    SINGLE: tuple(["gateoff"] + [f"tau_{int(t)}" for t in TAU1_SWEEP]),
}
# primary confirmatory family (Holm m=4): (a, b, condition, label)
PRIMARY_COMPARISONS = (
    (PRIMARY, TAGONLY, "true", "C1 capture vs tag-only (no-capture) control on long-gap true"),
    (PRIMARY, SINGLE, "true", "C2 cascade vs single-timescale matched-capacity control on true"),
    (PRIMARY, SINGLE, "cap_A", "C3 capture-gated retention vs single-timescale on cap_A subset"),
    (PRIMARY, PLAIN_REF, "true", "C4 delivery vs plain no-memory parent on true"),
)


def _build_arm_specs():
    out = {}
    for arm in REUSED_DEFS:
        s = dict(m2.ARM_SPECS[arm])
        s["status"] = "REUSED_PARENT_DEF"
        s["mode"] = None
        out[arm] = s
    for arm in NEW_ARMS:
        mode = MODE_BY_ARM[arm]
        out[arm] = {
            "status": "NEW_E4_ARM", "layout": "cascade", "kind": "cascade", "d_ff": 1536,
            "plastic_layers": [], "replace_blocks": [], "dk": CS_DK, "kwta": CS_KWTA,
            "dv": CS_DV, "mode": mode,
            "desc": ("2L/8k plain skeleton + tag-and-capture synaptic cascade side-path "
                     f"(d_k {CS_DK}, k-WTA {CS_KWTA}, d_v {CS_DV}, mode={mode}; "
                     "three-variable e/tau/W or matched single-timescale W1)"),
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
    return (ROOT / f"plastic_8k_2l_e4_results_{budget}.json",
            ROOT / f"plastic_8k_2l_e4_results_{budget}.md")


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
    b["tokens_per_param"] = {arm: round(b["tokens_total"] /
                                       analytic_param_breakdown(arm)["total"], 4)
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
        "study_mark_pos": STUDY_MARK_POS,
        "block_a_start": BLOCK_A_START, "block_a_end": BLOCK_A_END,
        "cap_a_pos": CAP_A_POS,
        "block_b_start": BLOCK_B_START, "block_b_end": BLOCK_B_END,
        "cap_b_pos": CAP_B_POS,
        "probe_start": PROBE_START, "probe_end": PROBE_END,
        "short_gap_probe_start": SHORT_GAP_PROBE_START,
        "short_gap_probe_end": SHORT_GAP_PROBE_END,
        "gap_study_a_to_probe": GAP_STUDY_A_TO_PROBE,
        "gap_study_b_to_probe": GAP_STUDY_B_TO_PROBE,
        "gap_cap_a_to_probe": GAP_CAP_A_TO_PROBE,
        "gap_cap_b_to_probe": GAP_CAP_B_TO_PROBE,
        "gap_study_a_to_short_probe": GAP_STUDY_A_TO_SHORT_PROBE,
        "gap_study_b_to_short_probe": GAP_STUDY_B_TO_SHORT_PROBE,
        "loss_global": LOSS_GLOBAL, "loss_local": LOSS_LOCAL,
        "token_ids": {"key_ids": KEY_IDS, "value_ids": VALUE_IDS, "fill_id": FILL_ID,
                      "study_mark": STUDY_MARK_ID, "cue_mark": CUE_MARK_ID,
                      "cap_mark": CAP_MARK_ID, "mask_partial": MASK_PARTIAL_ID,
                      "sent": SENT_ID},
        "cue_train_probs": list(CUE_TRAIN_PROBS), "cue_modes": list(CUE_MODES),
        "dev_conditions": list(DEV_CONDITIONS) + ["wrong_value", "cap_A", "cap_B"],
        "plug_conditions": list(PLUG_CONDITIONS),
        "dev_episodes": DEV_EPISODES, "train_seed": TRAIN_SEED, "dev_seed": DEV_SEED,
        "split_tags": SPLIT_TAGS, "chance_top1": CHANCE_TOP1,
        "supervised_tokens_per_step": EPISODES_PER_STEP * Q_PER_EP,
        "capture_targets": {
            "A": {"mac_pos": CAP_A_POS, "tag_lags_at_capture": [CAP_A_POS - (BLOCK_A_START + 2 * i + 1) for i in range(N_PAIRS)],
                  "old_block_lags": None},
            "B": {"mac_pos": CAP_B_POS, "tag_lags_at_capture": [CAP_B_POS - (BLOCK_B_START + 2 * i + 1) for i in range(N_PAIRS)],
                  "old_block_lags": [CAP_B_POS - (BLOCK_A_START + 2 * i + 1) for i in range(N_PAIRS)]},
        },
        "lag_curve": list(LAG_CURVE), "lag_episodes": LAG_EPISODES,
    }


def cascade_spec(tiny: bool = False) -> dict:
    if tiny:
        return {"dk": 32, "kwta": 4, "dv": 8, "tau_e": CS_TAU_E, "window": CS_WINDOW,
                "tau_slow": CS_TAU_SLOW, "ind_kappa": CS_IND_KAPPA,
                "ind_theta": CS_IND_THETA, "gate_hidden": CS_GATE_HIDDEN,
                "read_scale_init": CS_READ_SCALE_INIT, "single_tau": CS_SINGLE_TAU,
                "single_mult": CS_SINGLE_MULT, "eta_e": CS_ETA_E,
                "eta_capture": CS_ETA_CAPTURE}
    return {"dk": CS_DK, "kwta": CS_KWTA, "dv": CS_DV, "tau_e": CS_TAU_E,
            "window": CS_WINDOW, "tau_slow": CS_TAU_SLOW, "ind_kappa": CS_IND_KAPPA,
            "ind_theta": CS_IND_THETA, "gate_hidden": CS_GATE_HIDDEN,
            "read_scale_init": CS_READ_SCALE_INIT, "single_tau": CS_SINGLE_TAU,
            "single_mult": CS_SINGLE_MULT, "eta_e": CS_ETA_E,
            "eta_capture": CS_ETA_CAPTURE}


def cascade_added_params(tiny: bool = False) -> int:
    """Exact trainable-parameter count added by the cascade layer (same for all 3 arms)."""
    cs = cascade_spec(tiny=tiny)
    d, dk, dv, g = D_MODEL, int(cs["dk"]), int(cs["dv"]), int(cs["gate_hidden"])
    if tiny:
        d = 64
    return int((2 * d + d * dk) + (2 * d + d * dv) + (dv * d) +
               (3 * g + g + g * 1 + 1) + 1)


def efficiency_spec() -> dict:
    """Analytic params / state / FLOPs accounting vs E3 engram and dense parent."""
    d, dk, dv = D_MODEL, CS_DK, CS_DV
    e3_eff = e3mod.efficiency_spec()
    dense = e2.flops_per_token("2l-p1")
    dense_plastic_flops = int(dense["plastic_proj"] + dense["plastic_read"] +
                              dense["plastic_state"])
    base = e2.flops_per_token("2l-p0")
    added = cascade_added_params(tiny=False)
    n_writes = 2 * N_PAIRS                 # 16 writes (block A + block B)
    n_key_pos = 2 * N_PAIRS + Q_PER_EP      # 16 study keys + 8 cue keys = 24
    n_caps = 1                              # one CAP_MARK per episode
    n_events = n_writes + n_key_pos + n_caps  # 41 event positions
    # cascade side-path FLOPs per episode (2 x MACs for matmuls; elementwise counted)
    enc = n_key_pos * (2 * d * dk) + n_writes * (2 * d * dv)
    outer = n_writes * (2 * dk * dv)
    elem_write = n_writes * (8 * dk * dv)      # e add, |e|, mul, sigmoid, mul, add, tau add, mask
    decay = n_events * (3 * dk * dv)           # lazy exponential decay multiplies (e, tau, W)
    reads = n_key_pos * (2 * (2 * dk * dv) + 2 * dv * d)
    cap = n_caps * (2 * dk * dv + 2 * dk * dv)
    extra_cascade = (enc + outer + elem_write + decay + reads + cap) / float(EP_LEN)
    # single-timescale matched-capacity control FLOPs per episode
    reads1 = n_key_pos * (2 * (3 * dk) * dv + 2 * dv * d)
    writes1 = n_writes * (2 * (3 * dk) * dv)
    proj = (n_key_pos + n_writes) * (2 * 2 * dk * dk)
    decay1 = n_events * ((3 * dk) * dv)
    extra_single = (enc + reads1 + writes1 + proj + decay1) / float(EP_LEN)
    return {
        "cascade_added_params": int(added),
        "cascade_total_params": int(e2.analytic_param_breakdown("2l-p0")["total"] + added),
        "tag_only_total_params": int(e2.analytic_param_breakdown("2l-p0")["total"] + added),
        "single_total_params": int(e2.analytic_param_breakdown("2l-p0")["total"] + added),
        "e3_engram_added_params": int(e3_eff["engram_added_params"]),
        "dense_parent_added_params": int(e3_eff["dense_parent_added_params"]),
        "cascade_added_flops_per_token_amortized": int(round(extra_cascade)),
        "single_added_flops_per_token_amortized": int(round(extra_single)),
        "cascade_flops_breakdown_per_token": {
            "encode": round(enc / EP_LEN, 1), "outer_write": round(outer / EP_LEN, 1),
            "elementwise_write": round(elem_write / EP_LEN, 1),
            "lazy_decay": round(decay / EP_LEN, 1),
            "read": round(reads / EP_LEN, 1), "capture": round(cap / EP_LEN, 1)},
        "single_flops_breakdown_per_token": {
            "encode": round(enc / EP_LEN, 1), "reads": round(reads1 / EP_LEN, 1),
            "writes": round(writes1 / EP_LEN, 1),
            "fixed_key_projection": round(proj / EP_LEN, 1),
            "lazy_decay": round(decay1 / EP_LEN, 1)},
        "e3_engram_added_flops_per_token": int(e3_eff["engram_flops_per_token_amortized"]),
        "dense_parent_plastic_flops_per_token": dense_plastic_flops,
        "base_plain_flops_per_token": int(base["total"]),
        "cascade_total_flops_per_token": int(round(base["total"] + extra_cascade)),
        "single_total_flops_per_token": int(round(base["total"] + extra_single)),
        "dense_parent_total_flops_per_token": int(dense["total"]),
        "cascade_state_floats_per_episode": int(3 * dk * dv),
        "cascade_state_breakdown_floats": {"e": int(dk * dv), "tau": int(dk * dv),
                                           "W_slow": int(dk * dv)},
        "tag_only_state_floats_allocated": int(3 * dk * dv),
        "tag_only_state_floats_active": int(2 * dk * dv),
        "single_state_floats_per_episode": int(3 * dk * dv),
        "single_fixed_projection_buffers_floats": int(2 * dk * dk),
        "e3_engram_state_floats_active": int(e3_eff["engram_fast_bank_state_floats_active_8slots"] +
                                             e3_eff["engram_slow_state_floats_per_episode"]),
        "e3_engram_state_floats_fixed_basis": int(e3_eff["engram_fixed_basis_floats"]),
        "dense_parent_fast_state_floats": int(e3_eff["dense_parent_fast_state_floats"]),
        "cascade_state_bytes_fp32_per_episode": int(3 * dk * dv * 4),
        "e3_engram_state_bytes_fp32_active": int((e3_eff["engram_fast_bank_state_floats_active_8slots"] +
                                                  e3_eff["engram_slow_state_floats_per_episode"]) * 4),
        "dense_parent_state_bytes_fp32": int(e3_eff["dense_parent_fast_state_floats"] * 4),
        "active_event_positions_per_episode": int(n_events),
        "active_position_fraction": round(n_events / float(EP_LEN), 5),
        "key_support_fraction": round(CS_KWTA / float(CS_DK), 5),
        "note": ("FLOPs are analytic matmul/elementwise counts (2 x MACs) amortized over the "
                 "768-token episode; the cascade layer only touches state at content-"
                 "triggered event positions (16 writes + 24 key reads + 1 capture = 41). "
                 "Lazy exponential decay is applied only at event positions (not every "
                 "token). Python loop overhead is not in FLOPs: measured wall-clock, step "
                 "time and peak VRAM are reported in results; if tag bookkeeping cancels "
                 "any efficiency gain this is stated explicitly."),
    }


# ================================================================ synaptic cascade layer
class CascadeLayer(nn.Module):
    """Three-variable tag-and-capture synaptic cascade side-path (or matched controls)."""

    def __init__(self, d, tok_emb, dk=CS_DK, kwta=CS_KWTA, dv=CS_DV, tau_e=CS_TAU_E,
                 window=CS_WINDOW, tau_slow=CS_TAU_SLOW, ind_kappa=CS_IND_KAPPA,
                 ind_theta=CS_IND_THETA, gate_hidden=CS_GATE_HIDDEN,
                 read_scale_init=CS_READ_SCALE_INIT, single_tau=CS_SINGLE_TAU,
                 single_mult=CS_SINGLE_MULT, eta_e=CS_ETA_E, eta_capture=CS_ETA_CAPTURE,
                 mode="cascade", o_init_std=0.01, seed=SEED):
        super().__init__()
        self.d = int(d)
        self.dk, self.kwta, self.dv = int(dk), int(kwta), int(dv)
        self.tau_e = float(tau_e)
        self.window = float(window)
        self.tau_slow = float(tau_slow)
        self.ind_kappa = float(ind_kappa)
        self.ind_theta = float(ind_theta)
        self.single_tau = float(single_tau)
        self.single_mult = int(single_mult)
        self.eta_e = float(eta_e)
        self.eta_capture = float(eta_capture)
        self.mode = str(mode)
        if self.mode not in ("cascade", "tag_only", "single"):
            raise ValueError(f"unknown cascade mode {self.mode}")
        self._tok_emb_ref = [tok_emb]          # non-module back-reference (no double params)
        self.ln_k = nn.LayerNorm(d)
        self.w_k = nn.Linear(d, self.dk, bias=False)
        self.ln_v = nn.LayerNorm(d)
        self.w_v = nn.Linear(d, self.dv, bias=False)
        self.w_out = nn.Linear(self.dv, d, bias=False)
        self.gate_mlp = nn.Sequential(
            nn.Linear(3, int(gate_hidden)), nn.Tanh(), nn.Linear(int(gate_hidden), 1))
        self.read_scale = nn.Parameter(torch.tensor(float(read_scale_init)))
        for lin in (self.w_k, self.w_v):
            nn.init.normal_(lin.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.w_out.weight, mean=0.0, std=float(o_init_std))
        nn.init.normal_(self.gate_mlp[0].weight, mean=0.0, std=0.05)
        nn.init.zeros_(self.gate_mlp[0].bias)
        nn.init.normal_(self.gate_mlp[2].weight, mean=0.0, std=0.05)
        nn.init.zeros_(self.gate_mlp[2].bias)
        # fixed random orthogonal key-expansion projections for the matched single-timescale
        # control (buffers only: no trainable parameters, identical state_dict across arms)
        g = torch.Generator().manual_seed(int(seed) + 7)
        mats = []
        for _ in range(2):
            a = torch.randn(self.dk, self.dk, generator=g)
            q, _r = torch.linalg.qr(a)
            mats.append(q.float())
        self.register_buffer("single_proj", torch.stack(mats, dim=0))   # (2, dk, dk)
        self.register_buffer("key_ids_buf", torch.tensor(KEY_IDS, dtype=torch.long))
        self.register_buffer("value_ids_buf", torch.tensor(VALUE_IDS, dtype=torch.long))

    # ---- encoders (same layout as E3 sparse high-d key / dense value code) ----
    def encode_key(self, token_ids):
        emb = self._tok_emb_ref[0]
        e = emb(token_ids).float()
        h = self.ln_k(e)
        kk = F.softplus(self.w_k(h))
        if self.kwta < self.dk:
            topv, topi = kk.topk(self.kwta, dim=-1)
            kk = torch.zeros_like(kk).scatter_(-1, topi, topv)
        return kk / (kk.norm(dim=-1, keepdim=True) + 1e-6)

    def encode_value(self, token_ids):
        emb = self._tok_emb_ref[0]
        e = emb(token_ids).float()
        v = self.w_v(self.ln_v(e))
        return v / (v.norm(dim=-1, keepdim=True) + 1e-6)

    def _expand_key(self, q):
        """Matched-width key code: [q, q P1^T, q P2^T] (3*dk), fixed orthogonal blocks."""
        p1 = self.single_proj[0].to(q.device)
        p2 = self.single_proj[1].to(q.device)
        return torch.cat([q, q @ p1.T, q @ p2.T], dim=-1)

    def _gate_readout(self, r_a, r_b, flags, st_acc):
        fa = torch.log1p(r_a.norm(dim=-1))
        fb = torch.log1p(r_b.norm(dim=-1))
        cos = F.cosine_similarity(r_a, r_b, dim=-1, eps=1e-8)
        cos = torch.where(r_b.norm(dim=-1) > 1e-9, cos, torch.zeros_like(cos))
        feat = torch.stack([fa, fb, cos], dim=-1)
        gate = torch.sigmoid(self.gate_mlp(feat).squeeze(-1))
        tag_on = flags.get("tag", "on") != "off"
        slow_on = flags.get("slow", "on") != "off"
        gate_on = flags.get("gate", "on") != "off"
        if not tag_on:
            r_a = torch.zeros_like(r_a)
        if not slow_on:
            r_b = torch.zeros_like(r_b)
        if not gate_on:
            gate = torch.zeros_like(gate)
        total = gate.unsqueeze(-1) * self.read_scale * (r_a + r_b)
        return total, gate, cos, r_a, r_b

    def forward(self, x, ids, state=None, flags=None):
        B, T, d = x.shape
        dev = x.device
        xf = x.float() if x.dtype != torch.float32 else x
        flags = flags or {}
        kid = self.key_ids_buf.to(dev)
        vid = self.value_ids_buf.to(dev)
        is_key = torch.isin(ids, kid)
        is_val = torch.isin(ids, vid)
        prev = torch.cat([torch.full((B, 1), -1, dtype=ids.dtype, device=dev),
                          ids[:, :-1]], dim=1)
        write_mask = is_val & torch.isin(prev, kid)
        is_cap = (ids == CAP_MARK_ID)

        tau_e = float(self.tau_e)
        tau_tag = float(flags.get("window", self.window))
        tau_slow = float(self.tau_slow)
        tau_1 = float(flags.get("tau1", self.single_tau))

        t_off = int(state["t_off"]) if (state is not None and "t_off" in state) else 0
        if state is None:
            if self.mode == "single":
                W1 = torch.zeros(B, self.single_mult * self.dk, self.dv, device=dev,
                                 dtype=torch.float32)
                e = tau = W = None
            else:
                e = torch.zeros(B, self.dk, self.dv, device=dev, dtype=torch.float32)
                tau = torch.zeros(B, self.dk, self.dv, device=dev, dtype=torch.float32)
                W = torch.zeros(B, self.dk, self.dv, device=dev, dtype=torch.float32)
                W1 = None
            last_e = torch.zeros(B, device=dev)
            last_t = torch.zeros(B, device=dev)
            last_W = torch.zeros(B, device=dev)
        else:
            e, tau, W, W1 = state.get("e"), state.get("tau"), state.get("W"), state.get("W1")
            last_e = state.get("last_e")
            last_t = state.get("last_t")
            last_W = state["last_W"]

        st_acc = {}

        def _acc(name, v):
            if torch.is_tensor(v):
                val = float(v.detach().mean())
            else:
                val = float(v)
            st_acc.setdefault(name, []).append(val)

        out = torch.zeros(B, T, d, device=dev, dtype=torch.float32)
        n_writes = 0
        n_captures = 0
        n_reads = 0
        ev_any = (is_key | write_mask | is_cap).any(dim=0)
        pos_list = ev_any.nonzero(as_tuple=False).flatten().tolist()

        for t in pos_list:
            t = int(t)
            t_g = float(t_off + t)
            chunk_idx = int(t_off + t) // CTX
            kmask = is_key[:, t]
            wmask = write_mask[:, t]
            cmask = is_cap[:, t]

            if self.mode == "single":
                # ---------------- matched single-timescale control ----------------
                if bool(wmask.any()):
                    q = self.encode_key(prev[:, t])
                    v = self.encode_value(ids[:, t])
                    qs = self._expand_key(q)
                    outer = torch.einsum("bi,bj->bij", qs, v)
                    dt = (t_g - last_W).clamp(min=0.0)
                    dec = torch.exp(-dt / tau_1)
                    dec = torch.where(wmask, dec, torch.ones_like(dec)).view(B, 1, 1)
                    W1 = W1 * dec
                    W1 = torch.where(wmask.view(B, 1, 1), W1 + outer, W1)
                    last_W = torch.where(wmask, torch.full_like(last_W, t_g), last_W)
                    n_writes += int(wmask.sum().item())
                    _acc("write_outer_norm", outer[wmask].flatten(1).norm(dim=1))
                if bool(kmask.any()):
                    q = self.encode_key(ids[:, t])
                    qs = self._expand_key(q)
                    dt = (t_g - last_W).clamp(min=0.0)
                    dec = torch.exp(-dt / tau_1).view(B, 1, 1)
                    r_a = torch.einsum("bi,bij->bj", qs, W1 * dec)
                    r_b = torch.zeros_like(r_a)
                    total, gate, cos, r_ae, r_be = self._gate_readout(r_a, r_b, flags, st_acc)
                    o = self.w_out(total)
                    out[:, t] = o * kmask.unsqueeze(-1).float()
                    n_reads += int(kmask.sum().item())
                    _acc(f"read_c{chunk_idx}_r_tag_norm", r_ae[kmask].norm(dim=-1))
                    _acc(f"read_c{chunk_idx}_r_slow_norm", r_be[kmask].norm(dim=-1))
                    _acc(f"read_c{chunk_idx}_gate", gate[kmask])
                    _acc(f"read_c{chunk_idx}_total_norm", total[kmask].norm(dim=-1))
                    _acc(f"read_c{chunk_idx}_cos", cos[kmask])
            else:
                # -------------------- cascade / tag-only ---------------------------
                if bool(wmask.any()):
                    q = self.encode_key(prev[:, t])
                    v = self.encode_value(ids[:, t])
                    outer = torch.einsum("bi,bj->bij", q, v)
                    # 1. fast eligibility trace e (never read out)
                    dt_e = (t_g - last_e).clamp(min=0.0)
                    dec_e = torch.exp(-dt_e / tau_e)
                    dec_e = torch.where(wmask, dec_e, torch.ones_like(dec_e)).view(B, 1, 1)
                    e = e * dec_e
                    e = torch.where(wmask.view(B, 1, 1), e + self.eta_e * outer, e)
                    # 2. intermediate tag tau induced via saturating soft-threshold
                    g_ind = e * torch.sigmoid(self.ind_kappa * (e.abs() - self.ind_theta))
                    dt_t = (t_g - last_t).clamp(min=0.0)
                    dec_t = torch.exp(-dt_t / tau_tag)
                    dec_t = torch.where(wmask, dec_t, torch.ones_like(dec_t)).view(B, 1, 1)
                    tau = tau * dec_t
                    tau = torch.where(wmask.view(B, 1, 1), tau + g_ind, tau)
                    last_e = torch.where(wmask, torch.full_like(last_e, t_g), last_e)
                    last_t = torch.where(wmask, torch.full_like(last_t, t_g), last_t)
                    n_writes += int(wmask.sum().item())
                    _acc("write_outer_norm", outer[wmask].flatten(1).norm(dim=1))
                    _acc("tag_ind_norm", g_ind[wmask].flatten(1).norm(dim=1))
                    _acc("write_e_norm", e[wmask].flatten(1).norm(dim=1))
                # 3. capture event: utility signal S_t = 1 at CAP_MARK, transfer tag -> slow
                if bool(cmask.any()):
                    dt_t = (t_g - last_t).clamp(min=0.0)
                    tau_now = tau * torch.exp(-dt_t / tau_tag).view(B, 1, 1)
                    _acc("cap_tag_norm", tau_now[cmask].flatten(1).norm(dim=1))
                    n_captures += int(cmask.sum().item())
                    if self.mode == "cascade":
                        dt_W = (t_g - last_W).clamp(min=0.0)
                        dec_W = torch.exp(-dt_W / tau_slow)
                        dec_W = torch.where(cmask, dec_W, torch.ones_like(dec_W)).view(B, 1, 1)
                        W = W * dec_W
                        W = torch.where(cmask.view(B, 1, 1),
                                        W + self.eta_capture * tau_now, W)
                        # capture consumes the tag
                        tau = torch.where(cmask.view(B, 1, 1), torch.zeros_like(tau), tau)
                    last_t = torch.where(cmask, torch.full_like(last_t, t_g), last_t)
                    last_W = torch.where(cmask, torch.full_like(last_W, t_g), last_W)
                    _acc("cap_W_norm", W[cmask].flatten(1).norm(dim=1))
                # 4. content readout at key-token positions
                if bool(kmask.any()):
                    q = self.encode_key(ids[:, t])
                    dt_t = (t_g - last_t).clamp(min=0.0)
                    tau_now = tau * torch.exp(-dt_t / tau_tag).view(B, 1, 1)
                    dt_W = (t_g - last_W).clamp(min=0.0)
                    W_now = W * torch.exp(-dt_W / tau_slow).view(B, 1, 1)
                    r_a = torch.einsum("bi,bij->bj", q, tau_now)
                    r_b = torch.einsum("bi,bij->bj", q, W_now)
                    total, gate, cos, r_ae, r_be = self._gate_readout(r_a, r_b, flags, st_acc)
                    o = self.w_out(total)
                    out[:, t] = o * kmask.unsqueeze(-1).float()
                    n_reads += int(kmask.sum().item())
                    _acc(f"read_c{chunk_idx}_r_tag_norm", r_ae[kmask].norm(dim=-1))
                    _acc(f"read_c{chunk_idx}_r_slow_norm", r_be[kmask].norm(dim=-1))
                    _acc(f"read_c{chunk_idx}_gate", gate[kmask])
                    _acc(f"read_c{chunk_idx}_total_norm", total[kmask].norm(dim=-1))
                    _acc(f"read_c{chunk_idx}_cos", cos[kmask])

        # end-of-chunk state occupation stats
        if self.mode == "single":
            _acc("single_W1_norm", W1.flatten(1).norm(dim=1))
            _acc("single_W1_active_frac", (W1.abs() > 1e-6).float().mean(dim=(1, 2)))
        else:
            _acc("e_norm", e.flatten(1).norm(dim=1))
            _acc("tau_norm", tau.flatten(1).norm(dim=1))
            _acc("W_norm", W.flatten(1).norm(dim=1))
            _acc("tau_active_frac", (tau.abs() > 1e-6).float().mean(dim=(1, 2)))
            _acc("W_active_frac", (W.abs() > 1e-6).float().mean(dim=(1, 2)))
        _acc("read_scale", self.read_scale.detach())
        stats = {k_: float(np.mean(v_)) for k_, v_ in st_acc.items()}
        stats.update({"n_writes_per_ep": n_writes / float(B),
                      "n_captures_per_ep": n_captures / float(B),
                      "n_reads_per_ep": n_reads / float(B)})
        if self.mode == "single":
            new_state = {"W1": W1, "last_W": last_W, "t_off": t_off + T}
        else:
            new_state = {"e": e, "tau": tau, "W": W, "last_e": last_e, "last_t": last_t,
                         "last_W": last_W, "t_off": t_off + T}
        x_out = xf + out.to(xf.dtype)
        return x_out, new_state, stats


class CascadeTwoLLM(m2.TwoLLM):
    """2L/8k plain CortexLM skeleton + CascadeLayer side-path before ln_f."""

    def __init__(self, cfg):
        full = dict(cfg)
        cs = dict(full.get("cascade") or {})
        sk = dict(full)
        sk["layout_2l"] = m2.LAYOUT_PLAIN
        sk["plastic_kind"] = "none"
        sk["plastic_layers"] = []
        sk["replace_blocks"] = []
        super().__init__(sk)
        self.cfg = full
        self.cascade_cfg = cs
        self.cascade = None
        if cs:
            n_layers = int(full["n_layers"])
            self.cascade = CascadeLayer(
                d=int(full["d_model"]), tok_emb=self.tok_emb,
                dk=int(cs["dk"]), kwta=int(cs["kwta"]), dv=int(cs["dv"]),
                tau_e=float(cs["tau_e"]), window=float(cs["window"]),
                tau_slow=float(cs["tau_slow"]), ind_kappa=float(cs["ind_kappa"]),
                ind_theta=float(cs["ind_theta"]), gate_hidden=int(cs["gate_hidden"]),
                read_scale_init=float(cs["read_scale_init"]),
                single_tau=float(cs["single_tau"]), single_mult=int(cs["single_mult"]),
                eta_e=float(cs["eta_e"]), eta_capture=float(cs["eta_capture"]),
                mode=str(cs["mode"]),
                o_init_std=0.02 / math.sqrt(2 * n_layers), seed=int(cs.get("seed", SEED)))

    def n_added_params(self) -> int:
        if self.cascade is not None:
            return int(sum(p.numel() for p in self.cascade.parameters()))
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
        if self.cascade is not None:
            st = state.get("cascade") if state is not None else None
            with torch.autocast(device_type=x.device.type, enabled=False):
                xf = x.float() if x.dtype != torch.float32 else x
                x_cs, st_new, cstats = self.cascade(xf, ids, st, flags)
            x = x_cs.to(x.dtype)
            new_state["cascade"] = st_new
            layer_stats["cascade"] = cstats
        h = self.ln_f(x)
        logits = self.head(h)
        return logits, h, new_state, layer_stats


# ================================================================ taskbed data
def _assert_layout():
    ids = set(KEY_IDS) | set(VALUE_IDS) | {FILL_ID, STUDY_MARK_ID, CUE_MARK_ID,
                                           CAP_MARK_ID, MASK_PARTIAL_ID, SENT_ID}
    assert len(ids) == N_KEY_SYMBOLS + N_VAL_SYMBOLS + 6, "symbol id ranges overlap"
    assert all(0 <= i < VOCAB for i in ids), "symbol id outside vocab"
    assert BLOCK_A_END == BLOCK_A_START + 2 * N_PAIRS - 1 == 16
    assert BLOCK_B_END == BLOCK_B_START + 2 * N_PAIRS - 1 == 80
    assert BLOCK_A_END < CAP_A_POS < BLOCK_B_START
    assert BLOCK_B_END < CAP_B_POS < CTX
    assert EP_LEN == EP_CHUNKS * CTX
    assert PROBE_START == 2 * CTX and PROBE_END < EP_LEN
    assert SHORT_GAP_PROBE_START == CTX and SHORT_GAP_PROBE_END < 2 * CTX
    assert len(LOSS_LOCAL) == Q_PER_EP == 8
    for j in range(Q_PER_EP):
        assert PROBE_START + j * Q_LEN + 1 == LOSS_GLOBAL[j]
        assert 0 <= LOSS_LOCAL[j] < CTX
    # long-gap probes: study/capture -> probe distance > ctx 256 (and cross-chunk)
    assert GAP_STUDY_A_TO_PROBE > CTX and GAP_STUDY_B_TO_PROBE > CTX
    assert GAP_CAP_A_TO_PROBE > CTX and GAP_CAP_B_TO_PROBE > CTX
    # capture lags: in-window lags for the captured block, old-block lags well decayed
    for i in range(N_PAIRS):
        lag_a = CAP_A_POS - (BLOCK_A_START + 2 * i + 1)
        lag_b = CAP_B_POS - (BLOCK_B_START + 2 * i + 1)
        assert 2 <= lag_a <= CS_WINDOW and 2 <= lag_b <= CS_WINDOW
        old = CAP_B_POS - (BLOCK_A_START + 2 * i + 1)
        assert old >= 3 * CS_WINDOW, "old-block tag must be <= e^-3 at a late capture"
    return True


_assert_layout()


def _rng(split: str, idx: int):
    if split not in SPLIT_TAGS:
        raise ValueError(split)
    seed = TRAIN_SEED if split == "train" else DEV_SEED
    return np.random.default_rng([int(seed), int(SPLIT_TAGS[split]), int(idx)])


def _default_target(idx: int) -> str:
    return "A" if (int(idx) % 2 == 0) else "B"


def make_episode(split: str, idx: int, capture="auto", cue_mode: str = "train_mix",
                 short_gap: bool = False) -> dict:
    """Deterministic 768-token capture-gated long-gap associative retention episode.

    capture: "A" -> CAP_MARK at CAP_A_POS (gold = block A values);
             "B" -> CAP_MARK at CAP_B_POS (gold = block B values);
             None -> no CAP_MARK, gold = the would-be captured block (parity default);
             "auto" -> "A" if idx even else "B".
    RNG draw order is fixed and independent of capture/cue_mode/short_gap so the same idx
    yields the same keys/values/query order across conditions (paired comparisons).
    """
    if capture == "auto":
        capture = _default_target(idx)
    if capture not in ("A", "B", None):
        raise ValueError(f"unknown capture {capture}")
    rng = _rng(split, idx)
    keys = rng.permutation(N_KEY_SYMBOLS).astype(np.int64)[:N_PAIRS]
    values_a = rng.integers(0, N_VAL_SYMBOLS, size=N_PAIRS).astype(np.int64)
    offsets = rng.integers(1, N_VAL_SYMBOLS, size=N_PAIRS).astype(np.int64)
    values_b = (values_a + offsets) % N_VAL_SYMBOLS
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
    x[STUDY_MARK_POS] = STUDY_MARK_ID
    key_ids = np.asarray(KEY_IDS, dtype=np.int64)
    val_ids = np.asarray(VALUE_IDS, dtype=np.int64)
    for i in range(N_PAIRS):
        base = BLOCK_A_START + i * PAIR_LEN
        x[base] = key_ids[keys[i]]
        x[base + 1] = val_ids[values_a[i]]
        baseb = BLOCK_B_START + i * PAIR_LEN
        x[baseb] = key_ids[keys[i]]
        x[baseb + 1] = val_ids[values_b[i]]
    target_block = capture if capture in ("A", "B") else _default_target(idx)
    if capture == "A":
        x[CAP_A_POS] = CAP_MARK_ID
    elif capture == "B":
        x[CAP_B_POS] = CAP_MARK_ID
    target_vals = values_a if target_block == "A" else values_b
    probe_start = SHORT_GAP_PROBE_START if short_gap else PROBE_START
    gold = []
    for j in range(Q_PER_EP):
        p = int(query_pairs[j])
        ck = int(key_ids[keys[p]])
        ct = int(cue_types[j])
        if ct == 1:
            alt = int(noise_sym[j])
            if alt >= int(keys[p]):
                alt += 1
            ck = int(key_ids[alt])
        elif ct == 2:
            ck = MASK_PARTIAL_ID
        q0 = probe_start + j * Q_LEN
        x[q0] = CUE_MARK_ID
        x[q0 + 1] = ck
        x[q0 + 2] = SENT_ID
        gold.append(int(val_ids[int(target_vals[p])]))
    return {"x": x, "gold": np.asarray(gold, dtype=np.int64), "keys": keys,
            "values_a": values_a, "values_b": values_b, "values": target_vals,
            "target_block": target_block, "capture_mode": capture,
            "query_pairs": query_pairs, "cue_types": cue_types, "noise_sym": noise_sym,
            "cue_mode": cue_mode, "short_gap": bool(short_gap), "split": split,
            "idx": int(idx)}


def make_shuffled_memory_episode(ep: dict) -> dict:
    """Same keys/cues/gold; the CAPTURED block's written values are cyclically deranged."""
    written = np.roll(ep["values"], -1)
    x = ep["x"].copy()
    block = ep["target_block"]
    start = BLOCK_A_START if block == "A" else BLOCK_B_START
    for i in range(N_PAIRS):
        base = start + i * PAIR_LEN
        x[base + 1] = VALUE_IDS[int(written[i])]
    out = dict(ep)
    out["x"] = x
    out["values_written"] = written
    out["derangement"] = "stored_value[i] = original_value[(i+1) mod 8] (captured block only)"
    return out


def make_random_write_episode(ep: dict, seed_tag: int = 991) -> dict:
    """Same keys/cues/gold; the CAPTURED block's written values re-drawn uniformly."""
    rng = np.random.default_rng([int(DEV_SEED), int(seed_tag), int(ep["idx"])])
    written = rng.integers(0, N_VAL_SYMBOLS, size=N_PAIRS).astype(np.int64)
    x = ep["x"].copy()
    block = ep["target_block"]
    start = BLOCK_A_START if block == "A" else BLOCK_B_START
    for i in range(N_PAIRS):
        base = start + i * PAIR_LEN
        x[base + 1] = VALUE_IDS[int(written[i])]
    out = dict(ep)
    out["x"] = x
    out["values_written"] = written
    out["derangement"] = "captured-block written values re-drawn uniformly at random"
    return out


def make_no_write_episode(ep: dict) -> dict:
    """Same cues/gold/capture marker; both study blocks replaced by filler."""
    x = ep["x"].copy()
    x[BLOCK_A_START:BLOCK_A_END + 1] = FILL_ID
    x[BLOCK_B_START:BLOCK_B_END + 1] = FILL_ID
    x[STUDY_MARK_POS] = FILL_ID
    out = dict(ep)
    out["x"] = x
    out["derangement"] = "both study blocks removed (no writes, no tags)"
    return out


def make_lag_episode(split: str, idx: int, lag: int) -> dict:
    """Diagnostic retention-curve episode: single block A + CAP_MARK at lag tokens after it."""
    rng = _rng(split, idx)
    keys = rng.permutation(N_KEY_SYMBOLS).astype(np.int64)[:N_PAIRS]
    values = rng.integers(0, N_VAL_SYMBOLS, size=N_PAIRS).astype(np.int64)
    query_pairs = rng.permutation(N_PAIRS).astype(np.int64)
    noise_sym = rng.integers(0, N_KEY_SYMBOLS - 1, size=Q_PER_EP).astype(np.int64)
    x = np.full(EP_LEN, FILL_ID, dtype=np.int64)
    x[STUDY_MARK_POS] = STUDY_MARK_ID
    key_ids = np.asarray(KEY_IDS, dtype=np.int64)
    val_ids = np.asarray(VALUE_IDS, dtype=np.int64)
    for i in range(N_PAIRS):
        base = BLOCK_A_START + i * PAIR_LEN
        x[base] = key_ids[keys[i]]
        x[base + 1] = val_ids[values[i]]
    cap_pos = BLOCK_A_END + int(lag)
    if not (BLOCK_A_END < cap_pos < CTX):
        raise ValueError(f"lag {lag} puts capture outside study chunk")
    x[cap_pos] = CAP_MARK_ID
    gold = []
    for j in range(Q_PER_EP):
        p = int(query_pairs[j])
        q0 = PROBE_START + j * Q_LEN
        x[q0] = CUE_MARK_ID
        x[q0 + 1] = int(key_ids[keys[p]])
        x[q0 + 2] = SENT_ID
        gold.append(int(val_ids[int(values[p])]))
    return {"x": x, "gold": np.asarray(gold, dtype=np.int64), "keys": keys,
            "values": values, "values_a": values, "values_b": values, "target_block": "A",
            "capture_mode": "A", "query_pairs": query_pairs,
            "cue_types": np.zeros(Q_PER_EP, dtype=np.int64), "noise_sym": noise_sym,
            "cue_mode": "true", "short_gap": False, "lag": int(lag), "split": split,
            "idx": int(idx)}


def build_train_batch(step: int):
    eps = [make_episode("train", step * EPISODES_PER_STEP + slot,
                        capture=("A" if (slot % 2 == 0) else "B"), cue_mode="train_mix")
           for slot in range(EPISODES_PER_STEP)]
    x = np.stack([e["x"] for e in eps])
    gold = np.stack([e["gold"] for e in eps])
    return x, gold, eps


def load_dev_episodes(cond: str, n_episodes: int | None = None):
    n = DEV_EPISODES if n_episodes is None else int(n_episodes)
    if cond in CUE_MODES:
        eps = [make_episode("dev", i, capture="auto", cue_mode=cond) for i in range(n)]
        return eps
    if cond == "short_gap":
        return [make_episode("dev", i, capture="auto", cue_mode="true", short_gap=True)
                for i in range(n)]
    if cond == "no_capture":
        return [make_episode("dev", i, capture=None, cue_mode="true") for i in range(n)]
    if cond == "shuffled_memory":
        return [make_shuffled_memory_episode(make_episode("dev", i, capture="auto",
                                                           cue_mode="true"))
                for i in range(n)]
    if cond == "random_write":
        return [make_random_write_episode(make_episode("dev", i, capture="auto",
                                                       cue_mode="true"))
                for i in range(n)]
    if cond == "no_write":
        return [make_no_write_episode(make_episode("dev", i, capture="auto",
                                                   cue_mode="true"))
                for i in range(n)]
    raise ValueError(cond)


# ============================================================== no-state probe
def compute_probe():
    """Cue-only / chunk-2-only predictability probe (no model): expect chance."""
    eps = load_dev_episodes("true")
    half = DEV_EPISODES // 2
    value_set = set(VALUE_IDS)
    key_set = set(KEY_IDS)
    n_val_probe_chunk = sum(1 for e in eps for t in e["x"][PROBE_START:] if int(t) in value_set)
    n_val_chunk1 = sum(1 for e in eps for t in e["x"][CTX:2 * CTX] if int(t) in value_set)
    n_key_chunk1 = sum(1 for e in eps for t in e["x"][CTX:2 * CTX] if int(t) in key_set)
    assert n_val_probe_chunk == 0 and n_val_chunk1 == 0
    marg = np.zeros(N_VAL_SYMBOLS)
    for e in eps:
        for g in e["gold"]:
            marg[int(g) - VALUE_IDS[0]] += 1
    marg = marg / marg.sum()
    marginal_acc = float(marg.max())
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
    # chunk-2-only order-2 Markov predictor on raw ids (train half -> test half)
    bigram = {}
    for e in eps[:half]:
        seq = e["x"][PROBE_START:]
        for t in range(2, len(seq)):
            ctx2 = (int(seq[t - 2]), int(seq[t - 1]))
            d = bigram.setdefault(ctx2, {})
            d[int(seq[t])] = d.get(int(seq[t]), 0) + 1
    okm = nm = 0
    for e in eps[half:]:
        seq = e["x"]
        for j in range(Q_PER_EP):
            p = PROBE_START + j * Q_LEN + 1
            ctx2 = (int(seq[p - 1]), int(seq[p]))
            c = bigram.get(ctx2)
            pred = int(max(c.items(), key=lambda kv: kv[1])[0]) if c else \
                int(np.argmax(marg)) + VALUE_IDS[0]
            okm += int(pred == int(e["gold"][j]))
            nm += 1
    markov_acc = okm / max(nm, 1)
    # conditional TV P(gold | key symbol) vs marginal on dev half-2
    for e in eps[half:]:
        for j in range(Q_PER_EP):
            p = int(e["query_pairs"][j])
            counts.setdefault(int(e["keys"][p]), np.zeros(N_VAL_SYMBOLS))[
                int(e["gold"][j]) - VALUE_IDS[0]] += 1
    tvs = [0.5 * float(np.abs(c / c.sum() - marg).sum()) for c in counts.values()
           if c.sum() >= 20]
    tv_mean = float(np.mean(tvs)) if tvs else None
    tv_noise = float(0.5 * np.abs(np.random.default_rng(7).multinomial(
        20, marg, size=500) / 20.0 - marg).sum(axis=1).mean())
    return {
        "schema": "plastic_8k_2l_e4_probe_v1", "created_utc": now_utc(), "card": CARD,
        "dev_episodes": DEV_EPISODES, "queries": DEV_EPISODES * Q_PER_EP,
        "probe_chunk_value_tokens": int(n_val_probe_chunk),
        "chunk1_value_tokens": int(n_val_chunk1),
        "chunk1_key_tokens": int(n_key_chunk1),
        "structural": ("chunk 2 (probe chunk) contains zero value-symbol tokens; chunk 1 "
                       "(gap chunk) is all filler (0 value, 0 key tokens); both study blocks "
                       "sit in chunk 0 and the capture marker sits in chunk 0; chunk-local "
                       "attention (ctx 256, positions restart per chunk) cannot reach chunk "
                       "0 from chunk 1 or chunk 2; the captured block and the key->value "
                       "mapping are fresh random per episode so cue symbols carry no "
                       "predictive information (chance 1/8)."),
        "chance_top1": CHANCE_TOP1,
        "marginal_predictor_top1_acc": round(marginal_acc, 5),
        "cue_lookup_top1_acc_half_split": round(float(lookup_acc), 5),
        "probe_chunk_markov_order2_top1_acc": round(float(markov_acc), 5),
        "conditional_TV_mean_vs_marginal": None if tv_mean is None else round(tv_mean, 4),
        "conditional_TV_sampling_noise_n20": round(tv_noise, 4),
    }


def probe_cmd(args=None):
    ART.mkdir(parents=True, exist_ok=True)
    out = compute_probe()
    PROBE_PATH.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"[p8-2l-e4-probe] probe_chunk_value_tokens={out['probe_chunk_value_tokens']} "
          f"marginal_top1={out['marginal_predictor_top1_acc']} "
          f"cue_lookup={out['cue_lookup_top1_acc_half_split']} "
          f"markov={out['probe_chunk_markov_order2_top1_acc']} chance={CHANCE_TOP1} "
          f"wrote {PROBE_PATH}", flush=True)
    return out


# ========================================================================== audit
def audit_cmd(args=None):
    ART.mkdir(parents=True, exist_ok=True)
    _assert_layout()
    probe = compute_probe()
    t0 = time.time()
    train_digests = set()
    for i in range(BUDGETS[MID]["steps"] * EPISODES_PER_STEP):
        e = make_episode("train", i, capture=("A" if ((i % EPISODES_PER_STEP) % 2 == 0) else "B"),
                         cue_mode="train_mix")
        train_digests.add(e["x"].tobytes())
    dev_digests = set()
    for i in range(DEV_EPISODES):
        dev_digests.add(make_episode("dev", i, capture="auto", cue_mode="true")["x"].tobytes())
    overlap = len(train_digests & dev_digests)
    dev_meta = _read_json(p8.DEV_META)
    frozen_sha = dev_meta.get("tasks_sha256")
    out = {
        "schema": "plastic_8k_2l_e4_audit_v1", "created_utc": now_utc(), "card": CARD,
        "taskbed_spec": taskbed_spec(), "cascade_spec": cascade_spec(),
        "layout_checks": {
            "ep_len": EP_LEN, "ep_chunks": EP_CHUNKS, "ctx": CTX,
            "block_a_start_end": [BLOCK_A_START, BLOCK_A_END],
            "block_b_start_end": [BLOCK_B_START, BLOCK_B_END],
            "cap_a_pos": CAP_A_POS, "cap_b_pos": CAP_B_POS,
            "blocks_in_study_chunk0": bool(BLOCK_B_END < CTX and CAP_B_POS < CTX),
            "probe_start_chunk": PROBE_CHUNK,
            "probe_local_positions": LOSS_LOCAL,
            "gap_study_a_to_probe_tokens": GAP_STUDY_A_TO_PROBE,
            "gap_study_b_to_probe_tokens": GAP_STUDY_B_TO_PROBE,
            "gap_cap_a_to_probe_tokens": GAP_CAP_A_TO_PROBE,
            "gap_cap_b_to_probe_tokens": GAP_CAP_B_TO_PROBE,
            "gap_study_a_to_short_probe_tokens": GAP_STUDY_A_TO_SHORT_PROBE,
            "gap_study_b_to_short_probe_tokens": GAP_STUDY_B_TO_SHORT_PROBE,
            "long_gap_gt_ctx": bool(GAP_CAP_B_TO_PROBE > CTX and GAP_CAP_A_TO_PROBE > CTX),
            "symbol_ids_disjoint_and_in_vocab": True,
            "in_window_capture_lags": [CAP_A_POS - (BLOCK_A_START + 2 * i + 1)
                                       for i in range(N_PAIRS)],
            "old_block_lags_at_cap_B": [CAP_B_POS - (BLOCK_A_START + 2 * i + 1)
                                        for i in range(N_PAIRS)],
            "capture_window_w_tokens": CS_WINDOW,
            "tag_amplitude_at_cap_B_old_block_max": round(math.exp(-min(
                CAP_B_POS - (BLOCK_A_START + 2 * i + 1) for i in range(N_PAIRS)) / CS_WINDOW), 5),
        },
        "train_dev_disjoint": {
            "train_prefix_episodes": BUDGETS[MID]["steps"] * EPISODES_PER_STEP,
            "dev_episodes": DEV_EPISODES, "n_overlap": int(overlap),
            "train_seed": TRAIN_SEED, "dev_seed": DEV_SEED, "split_tags": SPLIT_TAGS,
            "note": "0-hit audit: synthetic train and dev episode streams share zero "
                    "identical 768-token episodes over the full mid prefix; no text data is "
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
    if probe["probe_chunk_value_tokens"] != 0:
        bad.append("value tokens in probe chunk")
    if probe["cue_lookup_top1_acc_half_split"] > 2.0 * CHANCE_TOP1:
        bad.append("cue lookup above chance")
    if probe["probe_chunk_markov_order2_top1_acc"] > 2.0 * CHANCE_TOP1:
        bad.append("probe-chunk markov above chance")
    AUDIT_PATH.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    if bad:
        raise RuntimeError(f"E4 audit failed: {bad}")
    print(f"[p8-2l-e4-audit] ok overlap={overlap} long_gap={GAP_STUDY_A_TO_PROBE}/"
          f"{GAP_CAP_A_TO_PROBE} frozen_v1={out['frozen_assets']['frozen_v1_unchanged']} "
          f"wrote {AUDIT_PATH}", flush=True)
    return out


# ============================================================== snapshot isolation
def snapshot_mid_cmd(args=None):
    MID_DIR.mkdir(parents=True, exist_ok=True)
    man_path = MID_DIR / "snapshot_manifest.json"
    code_path = MID_DIR / "code_snapshot_plastic_8k_2l_e4.py"
    force = bool(getattr(args, "force", False))
    cur_sha = sha_or_none(Path(__file__))
    if man_path.exists() and not force:
        man = _read_json(man_path)
        if man.get("module_sha256") == cur_sha:
            print(f"[p8-2l-e4-snap] exists and matches current module ({cur_sha[:12]})",
                  flush=True)
            return man
        raise RuntimeError("mid snapshot exists but module changed; rerun with --force")
    man = {
        "schema": "plastic_8k_2l_e4_mid_snapshot_v1", "created_utc": now_utc(), "card": CARD,
        "label": EVIDENCE_LABEL[MID], "budget_spec": budget_spec(MID),
        "taskbed_spec": taskbed_spec(), "cascade_spec": cascade_spec(),
        "note": ("exploratory mid run (3,255 steps = 19,998,720 tokens), NOT pre-registered; "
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
        "parent_plastic_8k_2l_e3_sha256": sha_or_none(ROOT / "plastic_8k_2l_e3.py"),
        "stats_conventions_sha256": sha_or_none(ROOT / "stats_conventions.py"),
        "code_snapshot": code_path.name,
    }
    man_path.write_text(json.dumps(man, indent=1), encoding="utf-8")
    code_path.write_text(Path(__file__).read_text(encoding="utf-8"), encoding="utf-8")
    print(f"[p8-2l-e4-snap] wrote {man_path} + {code_path.name} (module {cur_sha[:12]})",
          flush=True)
    return man


def check_mid_snapshot():
    man_path = MID_DIR / "snapshot_manifest.json"
    if not man_path.exists():
        raise RuntimeError("mid snapshot missing; run `plastic_8k_2l_e4.py snapshot-mid` first")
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
        raise ValueError(f"unknown E4 arm {arm}")
    if arm in CASCADE_ARMS:
        cfg = m2.cfg_for_arm(PLAIN_REF, tiny=tiny, seed=seed)
        cfg["arm"] = arm
        cfg["card_e4"] = CARD
        cs = cascade_spec(tiny=tiny)
        cs["mode"] = ARM_SPECS[arm]["mode"]
        cs["seed"] = int(seed)
        cfg["cascade"] = cs
        return cfg
    cfg = m2.cfg_for_arm(arm, tiny=tiny, seed=seed)
    cfg["card_e4"] = CARD
    return cfg


def build_model(arm: str, tiny: bool = False, seed: int = SEED, device=None):
    cfg = cfg_for_arm(arm, tiny=tiny, seed=seed)
    p8.seed_all(seed)
    if arm in CASCADE_ARMS:
        model = CascadeTwoLLM(cfg)
    else:
        model = m2.TwoLLM(cfg)
    if device is not None:
        model = model.to(device)
    return model, cfg


def build_model_from_cfg(cfg: dict, device=None):
    if cfg.get("cascade"):
        model = CascadeTwoLLM(cfg)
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
            "n_attn": N_LAYERS, "n_plastic": 0, "kind": "cascade",
            "plastic_heads": 0, "dk": CS_DK, "dv": CS_DV, "layout": "cascade",
            "replace_blocks": []}


def analytic_param_breakdown(arm: str, tiny: bool = False) -> dict:
    if arm in REUSED_DEFS:
        b = dict(e2.analytic_param_breakdown(arm))
        b["layout"] = ARM_SPECS[arm]["layout"]
        b["cascade"] = 0
        return b
    base = e2.analytic_param_breakdown(PLAIN_REF)
    d, dk, dv = D_MODEL, CS_DK, CS_DV
    g = CS_GATE_HIDDEN
    cs = (2 * d + d * dk) + (2 * d + d * dv) + (dv * d) + (3 * g + g + g + 1) + 1
    return {"total": base["total"] + cs, "embedding": base["embedding"],
            "attention": base["attention"], "mlp": base["mlp"], "plastic": 0, "cascade": cs,
            "cascade_parts": {"ln_k": 2 * d, "w_k": d * dk, "ln_v": 2 * d, "w_v": d * dv,
                              "w_out": dv * d, "gate_mlp": 3 * g + g + g + 1,
                              "read_scale": 1},
            "n_attn_layers": N_LAYERS, "n_plastic_layers": 0,
            "d_ff": int(ARM_SPECS[arm]["d_ff"]), "layout": "cascade", "dk": dk,
            "kwta": CS_KWTA, "dv": dv}


def flops_per_token(arm: str) -> dict:
    if arm in REUSED_DEFS:
        return e2.flops_per_token(arm)
    base = e2.flops_per_token(PLAIN_REF)
    eff = efficiency_spec()
    out = dict(base)
    extra = eff["cascade_added_flops_per_token_amortized"]
    if arm == SINGLE:
        extra = eff["single_added_flops_per_token_amortized"]
    out["total"] = int(base["total"] + extra)
    out["cascade"] = int(extra)
    return out


# ====================================================================== trainer
def _merge_stats(acc, st):
    for k, v in st.items():
        acc.setdefault(k, []).append(float(v))


def _mean_stats(acc):
    return {k: round(float(np.mean(v)), 6) for k, v in acc.items()}


_LOSS_LOCAL_T = None


def e4_step_loss(model, x_np, gold_np, device, flags=None):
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
    warmup = int(min(bspec["warmup"], max(1, target_steps // 10))) if budget == FAST \
        else int(bspec["warmup"])
    if args.max_steps and budget == MID:
        warmup = int(min(bspec["warmup"], max(1, target_steps // 10)))
    log_every = int(args.log_every if args.log_every is not None else bspec["log_every"])
    ckpt_every = int(bspec["ckpt_every"])
    state = {"arm": arm, "budget": budget, "step": 0, "target_steps": target_steps,
             "warmup": warmup, "completed": False, "history": [], "train_seconds": 0.0,
             "tokens_seen": 0, "seed": SEED, "tokens_per_step": TOKENS_PER_STEP,
             "n_params": model.num_params(), "n_added_params": model.n_added_params(),
             "card_e4": CARD, "from_scratch": True,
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
        print(f"[p8-2l-e4-train] resumed {arm} [{budget}] "
              f"step={state['step']}/{state['target_steps']}", flush=True)
    if model.head.weight.data_ptr() != model.tok_emb.weight.data_ptr():
        raise RuntimeError("tied weights broken after load_state_dict")
    (out_dir / "run_meta.json").write_text(json.dumps({
        "arm": arm, "budget": budget, "budget_spec": bspec, "config": cfg,
        "arm_spec": ARM_SPECS[arm], "taskbed_spec": taskbed_spec(),
        "cascade_spec": cascade_spec(),
        "params": model.num_params(), "added_params": model.n_added_params(),
        "param_breakdown": analytic_param_breakdown(arm),
        "flops_per_token": flops_per_token(arm), "efficiency_spec": efficiency_spec(),
        "seed": SEED, "steps": target_steps, "warmup": warmup,
        "tokens_per_step": TOKENS_PER_STEP, "tokens_total": target_steps * TOKENS_PER_STEP,
        "lr": p8.LR, "lr_min": p8.LR_MIN, "wd": p8.WD,
        "loss": "mean CE over 64 supervised answer tokens per step (no text NTP)",
        "from_scratch": True, "device": str(device), "started": now_utc()}, indent=1),
        encoding="utf-8")
    print(f"[p8-2l-e4-train] arm={arm} budget={budget} params={model.num_params()} "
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
            loss, info = e4_step_loss(model, x_np, gold_np, device)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), p8.GRAD_CLIP)
        opt.step()
        state["step"] = s + 1
        state["tokens_seen"] = int(state["step"]) * TOKENS_PER_STEP
        if not math.isfinite(float(info["ce_task"])):
            (out_dir / "train.json").write_text(
                json.dumps({**state, "diverged_at": state["step"]}), encoding="utf-8")
            raise RuntimeError(f"non-finite loss at step {state['step']}")
        if (state["step"] % log_every == 0 or state["step"] == 1
                or state["step"] == state["target_steps"]):
            rec = {"step": state["step"], "lr": round(lr, 8),
                   "elapsed_s": round(time.time() - t0, 1),
                   "tok_per_s": round(state["tokens_seen"] / max(time.time() - run_t0, 1e-6), 1),
                   **info, "weight_norms": m2.param_norms(model)}
            state["history"].append(rec)
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[p8-2l-e4-train] {arm} step={state['step']}/{state['target_steps']} "
                  f"ce={info['ce_task']:.4f} acc={info['train_top1']:.4f} lr={lr:.2e} "
                  f"({rec['elapsed_s']}s)", flush=True)
        if ckpt_every > 0 and state["step"] % ckpt_every == 0 \
                and state["step"] < state["target_steps"]:
            state["train_seconds"] = float(state.get("train_seconds", 0.0)) + (time.time() - t0)
            p8.save_ckpt(ckpt_path, model, opt, state)
            t0 = time.time()
            print(f"[p8-2l-e4-train] saved resume checkpoint at step {state['step']}", flush=True)
    if state["step"] >= state["target_steps"]:
        state["completed"] = True
    state["train_seconds"] = float(state.get("train_seconds", 0.0)) + (time.time() - t0)
    p8.save_ckpt(ckpt_path, model, opt,
                 state if not state["completed"] else {**state, "opt_saved": False})
    peak_vram = None
    if device.type == "cuda":
        peak_vram = int(torch.cuda.max_memory_allocated())
    out = {
        "created_utc": now_utc(), "card_e4": CARD, "arm": arm, "budget": budget,
        "budget_spec": bspec, "config": cfg, "arm_spec": ARM_SPECS[arm],
        "taskbed_spec": taskbed_spec(), "cascade_spec": cascade_spec(),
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
    print(f"[p8-2l-e4-train] {arm} step={state['step']}/{state['target_steps']} "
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
    if plug == "tag_off":
        return {"tag": "off"}
    if plug == "slow_off":
        return {"slow": "off"}
    if plug == "gateoff":
        return {"gate": "off"}
    if plug.startswith("W_"):
        return {"window": float(plug[2:])}
    if plug.startswith("tau_"):
        return {"tau1": float(plug[4:])}
    raise ValueError(plug)


def _rows_arrays(pred, gold, ep0, n_ep, caps=None):
    tok_ok = (pred == gold).astype(int)
    ids, books, capv = [], [], []
    for bi in range(pred.shape[0]):
        ep = int(ep0 + bi)
        cap = caps[bi] if caps is not None else None
        for j in range(Q_PER_EP):
            ids.append(f"{ep:04d}_{j}")
            books.append(str(ep))
            capv.append(cap)
    return {"id": ids, "book": books, "cap": capv,
            "top1": [int(v) for v in tok_ok.reshape(-1)],
            "correct": [int(v) for v in tok_ok.reshape(-1)]}


def _run_condition(model, device, cond, plug=None, batch=16, use_amp=True, n_episodes=None):
    eps = load_dev_episodes(cond, n_episodes=n_episodes)
    n = len(eps)
    x_all = np.stack([e["x"] for e in eps])
    gold_all = np.stack([e["gold"] for e in eps]).astype(np.int64)
    caps = [e["target_block"] for e in eps]
    amp = bool(use_amp) and device.type == "cuda"
    flags = _eval_flags(plug)
    st_acc = {}
    preds = np.zeros((n, Q_PER_EP), dtype=np.int64)
    nll_sum = 0.0
    n_tok = 0
    t0 = time.time()
    model.eval()
    probe_chunk = SHORT_GAP_PROBE_CHUNK if cond == "short_gap" else PROBE_CHUNK
    with torch.no_grad():
        for b0 in range(0, n, batch):
            b1 = min(b0 + batch, n)
            xb = torch.from_numpy(x_all[b0:b1].astype(np.int64)).to(device)
            gb = torch.from_numpy(gold_all[b0:b1]).to(device)
            state = None
            l_sel = None
            for c in range(EP_CHUNKS):
                xc = xb[:, c * CTX:(c + 1) * CTX]
                if amp:
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        lc, _hc, state, lsc = model.forward_chunk(xc, state=state, flags=flags)
                else:
                    lc, _hc, state, lsc = model.forward_chunk(xc, state=state, flags=flags)
                for lk, st in lsc.items():
                    _merge_stats(st_acc, {f"{lk}.{k}": v for k, v in st.items()})
                if c == probe_chunk:
                    l_sel = lc
            loc = torch.tensor(LOSS_LOCAL, dtype=torch.long, device=device)
            sel = l_sel.float()[:, loc, :]
            ce = F.cross_entropy(sel.transpose(1, 2), gb, reduction="sum")
            nll_sum += float(ce)
            n_tok += int(gb.numel())
            preds[b0:b1] = sel.argmax(-1).cpu().numpy()
    rows = _rows_arrays(preds, gold_all, 0, n, caps=caps)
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
        "cascade_stats_eval": _mean_stats(st_acc) if st_acc else None,
        "elapsed_s": round(time.time() - t0, 1),
    }
    if cond == "true" and plug is None:
        g_q = gold_all.reshape(n, Q_PER_EP)
        wrong_gold = np.roll(g_q, -1, axis=1).reshape(n, Q_PER_EP)
        wrows = _rows_arrays(preds, wrong_gold, 0, n, caps=caps)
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
        print(f"[p8-2l-e4-eval] exists, skipping {out_path}", flush=True)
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
                                              batch=int(args.batch),
                                              use_amp=not bool(args.no_amp))
            print(f"[p8-2l-e4-eval] {arm} [{budget}] {cond}: "
                  f"top1={conditions[cond]['summary']['top1_acc']:.4f} "
                  f"nll={conditions[cond]['summary']['nll_per_token']:.4f} "
                  f"({conditions[cond]['elapsed_s']}s)", flush=True)
            if cond == "true":
                conditions["wrong_value"] = conditions["true"]["wrong_value_control"]
                conditions["wrong_value"]["elapsed_s"] = 0.0
        for pl in PLUGS.get(arm, ()):
            conditions[pl] = _run_condition(model, device, "true", plug=pl,
                                            batch=int(args.batch),
                                            use_amp=not bool(args.no_amp))
            conditions[pl]["plug_condition"] = True
            print(f"[p8-2l-e4-eval] {arm} [{budget}] plug={pl}: "
                  f"top1={conditions[pl]['summary']['top1_acc']:.4f} "
                  f"({conditions[pl]['elapsed_s']}s)", flush=True)
    else:
        conditions["true"] = _run_condition(model, device, "true", plug=plug,
                                            batch=int(args.batch),
                                            use_amp=not bool(args.no_amp))
        print(f"[p8-2l-e4-eval] {arm}@{plug} [{budget}] true: "
              f"top1={conditions['true']['summary']['top1_acc']:.4f} "
              f"({conditions['true']['elapsed_s']}s)", flush=True)
    out = {
        "schema": "plastic_8k_2l_e4_eval_v1", "created_utc": now_utc(), "card_e4": CARD,
        "arm": arm, "budget": budget, "plug": plug,
        "plug_flags": _eval_flags(plug),
        "config": cfg, "params": model.num_params(), "added_params": model.n_added_params(),
        "param_breakdown": analytic_param_breakdown(arm),
        "flops_per_token": flops_per_token(arm), "efficiency_spec": efficiency_spec(),
        "checkpoint": str(ckpt_path.relative_to(ROOT)).replace("\\", "/")
        if ckpt_path.is_relative_to(ROOT) else str(ckpt_path),
        "checkpoint_sha256": sha_or_none(ckpt_path),
        "train_step": int(ck["state"].get("step", -1)),
        "taskbed_spec": taskbed_spec(), "cascade_spec": cascade_spec(),
        "conditions": conditions,
        "elapsed_s": round(time.time() - t0, 1),
        "evidence_label": EVIDENCE_LABEL[budget],
    }
    out_path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[p8-2l-e4-eval] {arm}{'@' + plug if plug else ''} [{budget}] wrote {out_path} "
          f"({out['elapsed_s']}s)", flush=True)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


# ---------------------------------------------------------------- lag-curve diag
def _run_lag_curve(model, device, batch=16, use_amp=True):
    res = {}
    for lag in LAG_CURVE:
        eps = [make_lag_episode("dev", i, lag) for i in range(LAG_EPISODES)]
        n = len(eps)
        x_all = np.stack([e["x"] for e in eps])
        gold_all = np.stack([e["gold"] for e in eps]).astype(np.int64)
        amp = bool(use_amp) and device.type == "cuda"
        preds = np.zeros((n, Q_PER_EP), dtype=np.int64)
        nll_sum = 0.0
        n_tok = 0
        model.eval()
        with torch.no_grad():
            for b0 in range(0, n, batch):
                b1 = min(b0 + batch, n)
                xb = torch.from_numpy(x_all[b0:b1].astype(np.int64)).to(device)
                gb = torch.from_numpy(gold_all[b0:b1]).to(device)
                state = None
                for c in range(EP_CHUNKS):
                    xc = xb[:, c * CTX:(c + 1) * CTX]
                    if amp:
                        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                            lc, _hc, state, _lsc = model.forward_chunk(xc, state=state)
                    else:
                        lc, _hc, state, _lsc = model.forward_chunk(xc, state=state)
                    if c == PROBE_CHUNK:
                        l_sel = lc
                loc = torch.tensor(LOSS_LOCAL, dtype=torch.long, device=device)
                sel = l_sel.float()[:, loc, :]
                nll_sum += float(F.cross_entropy(sel.transpose(1, 2), gb, reduction="sum"))
                n_tok += int(gb.numel())
                preds[b0:b1] = sel.argmax(-1).cpu().numpy()
        acc = float((preds == gold_all).mean())
        res[str(lag)] = {"lag_tokens": int(lag), "n_episodes": int(n),
                         "n_queries": int(n * Q_PER_EP),
                         "top1_acc": round(acc, 6),
                         "nll_per_token": round(nll_sum / max(n_tok, 1), 6)}
        print(f"[p8-2l-e4-lag] lag={lag}: top1={acc:.4f}", flush=True)
    return res


def diag_cmd(args):
    budget = args.budget or DEFAULT_BUDGET
    arms = [a for a in (args.arms or f"{PRIMARY} {TAGONLY} {SINGLE}").replace(",", " ").split()
            if a]
    ed = evals_dir(budget)
    ed.mkdir(parents=True, exist_ok=True)
    device = p8.device_of(args.device)
    out_all = {}
    for arm in arms:
        if arm not in ARM_SPECS:
            raise ValueError(arm)
        out_path = ed / f"diag_lag_{arm}.json"
        if out_path.exists() and not args.force:
            print(f"[p8-2l-e4-diag] exists, skipping {out_path}", flush=True)
            out_all[arm] = _read_json(out_path)
            continue
        ckpt_path = train_dir(budget, arm) / "ckpt.pt"
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if not ck["state"].get("completed", False):
            raise RuntimeError(f"{arm} training not completed")
        model = build_model_from_cfg(ck["config"])
        model.load_state_dict(ck["model"])
        model = model.to(device).eval()
        curve = _run_lag_curve(model, device, batch=int(getattr(args, "batch", 16)),
                               use_amp=not bool(getattr(args, "no_amp", False)))
        out = {"schema": "plastic_8k_2l_e4_lag_curve_v1", "created_utc": now_utc(),
               "card_e4": CARD, "arm": arm, "budget": budget,
               "definition": ("diagnostic retention curve: single study block A (8 pairs, "
                              "pos 1..16) + CAP_MARK at BLOCK_A_END + lag; probe in chunk 2 "
                              "(long gap); gold = block A values; 256 dev episodes/lag; "
                              "in-window lags <= window W (24) vs out-of-window lags."),
               "window_w_tokens": CS_WINDOW, "curve": curve}
        out_path.write_text(json.dumps(out, indent=1), encoding="utf-8")
        out_all[arm] = out
        print(f"[p8-2l-e4-diag] {arm} [{budget}] wrote {out_path}", flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return out_all


# ====================================================================== summarize
def _rows_for(eval_json, cond, metric="top1"):
    if cond in ("cap_A", "cap_B"):
        rows = eval_json["conditions"]["true"]["rows"]
        want = "A" if cond == "cap_A" else "B"
        caps = rows.get("cap") or [None] * len(rows["id"])
        idx = [i for i in range(len(rows["id"])) if caps[i] == want]
    else:
        rows = eval_json["conditions"][cond]["rows"]
        idx = list(range(len(rows["id"])))
    return [{"id": rows["id"][i], "book": rows["book"][i], "correct": rows[metric][i]}
            for i in idx]


def _cond_summary(eval_json, cond):
    if cond in ("cap_A", "cap_B"):
        rows = _rows_for(eval_json, cond, "top1")
        vals = [r["correct"] for r in rows]
        return {"top1_acc": round(float(np.mean(vals)), 6) if vals else float("nan"),
                "n_queries": len(vals), "derived_from": "true (cap subset)",
                "chance_top1": CHANCE_TOP1}
    s = eval_json["conditions"][cond]["summary"]
    return {"top1_acc": s["top1_acc"], "nll_per_token": s.get("nll_per_token"),
            "n_queries": s.get("n_queries"), "chance_top1": CHANCE_TOP1}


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
    rec["above_floor_2x_chance"] = bool(
        max(rec.get("a_acc", 0.0), rec.get("b_acc", 0.0)) >= 2.0 * CHANCE_TOP1)
    return rec


def _tail_train_ce(tr):
    hs = [h for h in tr.get("history", []) if "ce_task" in h]
    if not hs:
        return None
    tail = hs[-2:] if len(hs) >= 2 else hs
    return float(np.mean([h["ce_task"] for h in tail]))


def primary_family(evals, arms=None):
    recs = {}
    for a, b, cond, label in PRIMARY_COMPARISONS:
        if a not in evals or b not in evals:
            continue
        eva, evb = evals[a], evals[b]
        if cond in ("cap_A", "cap_B"):
            ok = "true" in eva["conditions"] and "true" in evb["conditions"]
        else:
            ok = cond in eva["conditions"] and cond in evb["conditions"]
        if not ok:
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
    out = {}
    arms = arms or CASCADE_ARMS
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
        pt = e2c.paired_primary_test_fast(rows_t, rows_s, field="correct",
                                          cluster_key="book", n_boot=N_BOOT, seed=1234)
        mem_sign = bool(pt["diff_pp"] > 0 and pt["mcnemar_exact_p"] < 0.05)
        crit_iii = bool(snw["top1_acc"] <= 0.25)
        cap_a = _cond_summary(ev, "cap_A")["top1_acc"]
        cap_b = _cond_summary(ev, "cap_B")["top1_acc"]
        out[arm] = {
            "train_tail_ce": None if tce is None else round(tce, 4),
            "true_top1": s["top1_acc"], "shuffled_memory_top1": sw["top1_acc"],
            "no_write_top1": snw["top1_acc"],
            "cap_a_top1": cap_a, "cap_b_top1": cap_b,
            "cap_min_both_blocks_above_floor_25": bool(min(cap_a, cap_b) >= 0.25),
            "crit_i_performance_or_train_ce": crit_i,
            "true_vs_shuffled": {"diff_pp": pt["diff_pp"],
                                 "mcnemar_p": pt["mcnemar_exact_p"]},
            "crit_ii_genuine_memory": mem_sign,
            "crit_iii_no_write_selectivity": crit_iii,
            "learnable": bool(crit_i and mem_sign and crit_iii),
        }
    out["any_learnable"] = any(v.get("learnable") for k, v in out.items()
                               if k in arms and isinstance(v, dict))
    if PLAIN_REF in evals:
        pt_true = evals[PLAIN_REF]["conditions"]["true"]["summary"]["top1_acc"]
        out["plain_ref_true_top1"] = pt_true
        out["plain_ref_at_chance_le_20"] = bool(pt_true <= 0.20)
    return out


def classify_fast_reading(gate_passed: bool):
    return "LEARNABLE_RUN_MID" if gate_passed else "TASK_NOT_LEARNED_AT_FAST"


def classify_reading(primary_recs, gate_passed, retention_ok=True):
    if not gate_passed:
        return "TASK_NOT_LEARNED_AT_MID"
    any_harm = any(r.get("direction") == "loss" and r.get("ci_cluster_excludes_zero") and
                   r.get("above_floor_2x_chance") and r.get("holm_adjusted_p", 1.0) < 0.05
                   for r in primary_recs.values())
    if any_harm:
        return "HARM_REGRESSION"
    cleared = [bool(r.get("informative_gain")) for r in primary_recs.values()]
    if cleared and all(cleared) and retention_ok:
        return "TAG_CAPTURE_CASCADE_SUPPORTED"
    if any(cleared):
        return "TAG_CAPTURE_CASCADE_PARTIAL"
    return "NO_CASCADE_GAIN_CLEARED"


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
    """Pre-registered retention / selectivity guards for the primary cascade arm."""
    if PRIMARY not in evals:
        return {"healthy": False, "reason": "primary arm missing"}
    ev = evals[PRIMARY]
    cnd = ev["conditions"]
    a_true = cnd["true"]["summary"]["top1_acc"]
    a_nocap = cnd["no_capture"]["summary"]["top1_acc"]
    a_no_write = cnd["no_write"]["summary"]["top1_acc"]
    a_shuffled = cnd["shuffled_memory"]["summary"]["top1_acc"]
    a_noisy = cnd["noisy_key"]["summary"]["top1_acc"]
    a_mask = cnd["mask_key"]["summary"]["top1_acc"]
    a_short = cnd["short_gap"]["summary"]["top1_acc"]
    a_cap_a = _cond_summary(ev, "cap_A")["top1_acc"]
    a_cap_b = _cond_summary(ev, "cap_B")["top1_acc"]
    rows_t = _rows_for(ev, "true", "top1")
    rows_s = _rows_for(ev, "shuffled_memory", "top1")
    pt_sh = e2c.paired_primary_test_fast(rows_t, rows_s, field="correct",
                                         cluster_key="book", n_boot=N_BOOT, seed=1234)
    g_sel = bool(a_no_write <= 0.25 and a_mask <= 0.25 and a_nocap <= 0.25)
    g_mem = bool(a_true > a_shuffled and pt_sh["mcnemar_exact_p"] < 0.05)
    g_both = bool(a_cap_a >= 0.25 and a_cap_b >= 0.25)
    return {
        "true_top1": a_true, "cap_a_top1": a_cap_a, "cap_b_top1": a_cap_b,
        "short_gap_top1": a_short, "no_capture_top1": a_nocap,
        "no_write_top1": a_no_write, "mask_key_top1": a_mask, "noisy_key_top1": a_noisy,
        "shuffled_memory_top1": a_shuffled,
        "true_vs_shuffled_mcnemar_p": pt_sh["mcnemar_exact_p"],
        "gate_selectivity_ok": g_sel, "genuine_memory_ok": g_mem,
        "capture_gated_both_blocks_ok": g_both,
        "healthy": bool(g_sel and g_mem and g_both),
    }


def _load_optional_json(path):
    return _read_json(path) if Path(path).exists() else None


def summarize_cmd(args=None):
    budget = getattr(args, "budget", None) or DEFAULT_BUDGET
    bspec = budget_spec(budget)
    arms_arg = getattr(args, "arms", None)
    if arms_arg:
        arms = [a for a in str(arms_arg).replace(",", " ").split() if a]
    else:
        arms = list(MID_ARMS if budget == MID else ARMS)
    arms = [a for a in arms if a in ARM_SPECS]
    evs, ev_src, plug_evs = {}, {}, {}
    ed = evals_dir(budget)
    for arm in arms:
        p = ed / f"{eval_tag(arm)}.json"
        if not p.exists():
            raise FileNotFoundError(f"missing eval {p}")
        evs[arm] = _read_json(p)
        ev_src[arm] = (str(p.relative_to(ROOT)).replace("\\", "/")
                       if p.is_relative_to(ROOT) else str(p))
        plug_evs[arm] = {}
        for pl in PLUGS.get(arm, ()):
            cond = evs[arm]["conditions"].get(pl)
            if cond is not None and "rows" in cond:
                plug_evs[arm][pl] = {"conditions": {"true": cond}}
                continue
            pp = ed / f"{eval_tag(arm, pl)}.json"
            if pp.exists():
                plug_evs[arm][pl] = _read_json(pp)
    diag = {}
    for arm in arms:
        dp = ed / f"diag_lag_{arm}.json"
        if dp.exists():
            diag[arm] = _read_json(dp)
    trains = {arm: _load_train(budget, arm) for arm in arms}
    out_json, out_md = results_paths(budget)

    res = {
        "schema": "plastic_8k_2l_e4_results_v1", "created_utc": now_utc(), "card": CARD,
        "parent_card_e3": PARENT_CARD_E3, "parent_card_2l": PARENT_CARD_2L,
        "budget": budget, "budget_spec": bspec, "seed": SEED,
        "pre_registered": bool(budget == FAST), "single_seed": True,
        "evidence_label": EVIDENCE_LABEL[budget], "protocol": PROTOCOL,
        "taskbed_spec": taskbed_spec(), "cascade_spec": cascade_spec(),
        "efficiency_spec": efficiency_spec(), "arms_in_summary": arms,
        "eval_sources": ev_src, "arms": {},
    }
    for arm in arms:
        ev, tr = evs[arm], trains.get(arm)
        conds = {c: _cond_summary(ev, c) for c in ev["conditions"]}
        conds["cap_A"] = _cond_summary(ev, "cap_A")
        conds["cap_B"] = _cond_summary(ev, "cap_B")
        res["arms"][arm] = {
            "status": ARM_SPECS[arm]["status"], "layout": ARM_SPECS[arm]["layout"],
            "kind": ARM_SPECS[arm]["kind"], "d_ff": ARM_SPECS[arm]["d_ff"],
            "mode": ARM_SPECS[arm].get("mode"),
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
            "conditions": conds,
            "cascade_stats_eval": ev["conditions"]["true"].get("cascade_stats_eval"),
            "plug_evals": {pl: {"true_top1": pev["conditions"]["true"]["summary"]["top1_acc"],
                                "cap_A_top1": _cond_summary(pev, "cap_A")["top1_acc"],
                                "cap_B_top1": _cond_summary(pev, "cap_B")["top1_acc"]}
                           for pl, pev in plug_evs.get(arm, {}).items()},
            "lag_curve": diag.get(arm, {}).get("curve"),
            "eval_elapsed_s": ev.get("elapsed_s"),
        }

    prim = primary_family(evs, arms)
    gate = learnability_gate(evs, trains)
    ret = retention_guard(evs)
    res["primary_family"] = {
        "endpoint": ("held-out dev capture-gated long-gap top-1 recall (4,096 queries / "
                     "512 episodes on true; cap_A/cap_B derived subsets 2,048 queries / 256 "
                     "episodes each; single value token, chance 12.5%)"),
        "holm_m": HOLM_M, "comparisons": prim,
    }
    res["learnability_gate"] = gate
    res["retention_guard"] = ret

    sec = {}

    def _sec(a, b, cond):
        if a in evs and b in evs and cond in evs[a]["conditions"] and \
                cond in evs[b]["conditions"]:
            pt = _pair_test(evs[a], evs[b], cond, "top1")
            _mark_cleared(pt)
            sec[f"{a}_vs_{b}__{cond}"] = pt

    for b in (PLAIN_REF, DENSE_REF, TAGONLY, SINGLE):
        for cond in ("true", "cap_A", "cap_B", "short_gap", "no_capture",
                     "shuffled_memory", "no_write", "noisy_key", "mask_key"):
            _sec(PRIMARY, b, cond)
    _sec(TAGONLY, SINGLE, "true")
    _sec(TAGONLY, SINGLE, "cap_A")
    _sec(TAGONLY, PLAIN_REF, "true")
    _sec(SINGLE, PLAIN_REF, "true")
    _sec(DENSE_REF, PLAIN_REF, "true")
    for arm in arms:
        ev = evs[arm]
        for c in ("shuffled_memory", "no_capture", "no_write", "mask_key", "noisy_key",
                  "short_gap"):
            if c in ev["conditions"]:
                pt = e2c.paired_primary_test_fast(_rows_for(ev, "true", "top1"),
                                                  _rows_for(ev, c, "top1"),
                                                  field="correct", cluster_key="book",
                                                  n_boot=N_BOOT, seed=1234)
                _mark_cleared(pt)
                sec[f"{arm}_true_vs_{c}"] = pt
        cap_a = _cond_summary(ev, "cap_A")
        cap_b = _cond_summary(ev, "cap_B")
        sec[f"{arm}__cap_balance"] = {"cap_a_top1": cap_a["top1_acc"],
                                      "cap_b_top1": cap_b["top1_acc"],
                                      "diff_pp": round(100.0 * (cap_a["top1_acc"] -
                                                                cap_b["top1_acc"]), 2)}
        if arm in PLUGS:
            for pl, pev in plug_evs.get(arm, {}).items():
                for c in ("true",):
                    pt = e2c.paired_primary_test_fast(
                        _rows_for(ev, c, "top1"), _rows_for(pev, c, "top1"),
                        field="correct", cluster_key="book", n_boot=N_BOOT, seed=1234)
                    _mark_cleared(pt)
                    sec[f"{arm}_{c}_vs_plug_{pl}"] = pt
    res["secondary"] = sec

    gate_passed = bool(gate.get("any_learnable"))
    reading = classify_reading(prim, gate_passed, retention_ok=ret.get("healthy", False))
    res["verdict"] = {
        "budget_verdict": EVIDENCE_LABEL[budget],
        "fast_gate_passed": gate_passed,
        "fast_verdict": classify_fast_reading(gate_passed),
        "reading": reading,
        "policy": "primary comparisons cleared only if diff>0 AND paired episode-cluster "
                  "bootstrap 95% CI excludes 0 AND query paired bootstrap 95% CI excludes 0 "
                  "AND exact two-sided McNemar Holm-adjusted p<.05 (Holm m=4); informative "
                  "gain additionally requires the winner >= 2x chance (25%). Fast is a "
                  "1.84M-token smoke (NOT semantic evidence); if the fast learnability gate "
                  "fails, no mid is run and the result is TASK_NOT_LEARNED_AT_FAST.",
    }
    res["_jsonable_marker"] = True
    res = _jsonable(res)
    out_json.write_text(json.dumps(res, indent=1), encoding="utf-8")
    md = _render_md(res, evs)
    out_md.write_text(md, encoding="utf-8")
    print(f"[p8-2l-e4-summarize] {budget}: reading={reading} gate={gate_passed} "
          f"wrote {out_json.name} + {out_md.name}", flush=True)
    return res


def _render_md(res, evs):
    L = []
    A = L.append
    b = res["budget"]
    A(f"# E4 tag-and-capture synaptic cascade — budget `{b}` (card {CARD})")
    A("")
    A(f"_created {res['created_utc']} - single seed 20261224 - 2L/8k skeleton - local only_")
    A("")
    A(f"**Evidence class:** {res['evidence_label']}")
    A("")
    v = res["verdict"]
    A("## Verdict")
    A("")
    A(f"- budget verdict: **{b}**")
    A(f"- reading: **{v['reading']}**")
    A(f"- pre-registered fast learnability gate: "
      f"**{'PASSED' if v['fast_gate_passed'] else 'FAILED'}** ({v['fast_verdict']})")
    ret = res["retention_guard"]
    A(f"- retention guard healthy: **{ret.get('healthy')}** "
      f"(true={ret.get('true_top1')}, cap_A={ret.get('cap_a_top1')}, "
      f"cap_B={ret.get('cap_b_top1')}, short_gap={ret.get('short_gap_top1')}, "
      f"no_capture={ret.get('no_capture_top1')}, no_write={ret.get('no_write_top1')}, "
      f"mask={ret.get('mask_key_top1')}, shuffled={ret.get('shuffled_memory_top1')})")
    A("")
    A("## Task and mechanism")
    A("")
    tb = res["taskbed_spec"]
    cs = res["cascade_spec"]
    A(f"- synthetic capture-gated long-gap retention: 768 tokens = 3 chunks x {tb['ctx']}; "
      f"chunk 0 study: block A (8 key->value pairs, pos {tb['block_a_start']}..{tb['block_a_end']}), "
      f"CAP_A slot pos {tb['cap_a_pos']}, conflicting block B (same 8 keys/order, different "
      f"values, pos {tb['block_b_start']}..{tb['block_b_end']}), CAP_B slot pos {tb['cap_b_pos']}; "
      f"chunk 1 filler; chunk 2 probe (8 queries [CUE_MARK, key, SENT], single value token gold "
      f"= captured block's value, chance {tb['chance_top1']}). Long-gap distances: study A -> "
      f"probe {tb['gap_study_a_to_probe']} tokens, study B -> probe {tb['gap_study_b_to_probe']}, "
      f"CAP_A -> probe {tb['gap_cap_a_to_probe']}, CAP_B -> probe {tb['gap_cap_b_to_probe']} "
      f"(all > ctx 256, cross-chunk).")
    A(f"- three-variable synaptic cascade: fast eligibility e (tau_e={cs['tau_e']} tokens, "
      f"updated by coincidence q_(t-1) (x) v_t, never read out) -> intermediate tag tau "
      f"(saturating soft-threshold induction g_ind(e)=e*sigmoid({cs['ind_kappa']}(|e|-"
      f"{cs['ind_theta']})), decays with capture window W={cs['window']} tokens, readable) -> "
      f"slow weight W (updated ONLY at a CAP_MARK capture event: W <- lam_slow W + "
      f"{cs['eta_capture']} * S_t * tau(t), S_t = utility marker 1.0; capture consumes the "
      f"tag; tau_slow={cs['tau_slow']} tokens; readable). Key/value code geometry d_k="
      f"{cs['dk']}, k-WTA {cs['kwta']}, d_v={cs['dv']} (E2/E3 sparse geometry).")
    A(f"- arms: `e4-cascade` (full tag+capture), `e4-tag-only` (identical layer/params/state "
      f"capacity, capture transfer ablated -> W stays zero), `e4-single` (single-timescale "
      f"matched-capacity: ONE state matrix 3*d_k x d_v = same 98,304 state floats, single "
      f"decay tau_1={cs['single_tau']} tokens, fixed orthogonal key expansion, no tag/capture), "
      f"`2l-p0` plain parent reference, `2l-p1` dense fast-weight parent reference.")
    A("")
    A("## Arms and efficiency")
    A("")
    A("| arm | status | mode | params | added | FLOPs/tok | train s | tok/s | peak VRAM MiB |")
    A("|---|---|---|---|---|---|---|---|---|")
    for arm, rec in res["arms"].items():
        tr = rec.get("train") or {}
        A(f"| {arm} | {rec['status']} | {rec['mode']} | {rec['params']} | "
          f"{rec['added_params']} | {rec['flops_per_token']} | {tr.get('train_seconds')} | "
          f"{tr.get('tok_per_s')} | {tr.get('peak_vram_mib')} |")
    eff = res["efficiency_spec"]
    A("")
    A(f"- params: cascade added {eff['cascade_added_params']} vs E3 engram "
      f"{eff['e3_engram_added_params']} and dense parent plastic "
      f"{eff['dense_parent_added_params']} (same added params for cascade / tag-only / "
      f"single; fixed random orthogonal projections are buffers, 0 trainable params).")
    A(f"- added FLOPs/token (analytic, amortized): cascade "
      f"{eff['cascade_added_flops_per_token_amortized']} "
      f"({eff['cascade_flops_breakdown_per_token']}) vs single-timescale control "
      f"{eff['single_added_flops_per_token_amortized']} vs E3 engram "
      f"{eff['e3_engram_added_flops_per_token']} and dense parent plastic "
      f"{eff['dense_parent_plastic_flops_per_token']}.")
    A(f"- state: cascade e+tau+W = {eff['cascade_state_floats_per_episode']} floats "
      f"({eff['cascade_state_bytes_fp32_per_episode']} B fp32/episode) vs single-timescale "
      f"W1 = {eff['single_state_floats_per_episode']} floats (matched) vs E3 engram "
      f"{eff['e3_engram_state_floats_active']} active floats (+ "
      f"{eff['e3_engram_state_floats_fixed_basis']} fixed basis) vs dense parent fast state "
      f"{eff['dense_parent_fast_state_floats']} floats; single-timescale fixed projection "
      f"buffers {eff['single_fixed_projection_buffers_floats']} floats. Active event "
      f"positions {eff['active_event_positions_per_episode']}/episode "
      f"({eff['active_position_fraction']}), key support {eff['key_support_fraction']}.")
    A(f"- {eff['note']}")
    A("")
    A("## Condition table (top-1 accuracy; chance 12.5%)")
    A("")
    conds = ["true", "cap_A", "cap_B", "short_gap", "no_capture", "shuffled_memory",
             "random_write", "no_write", "noisy_key", "mask_key", "wrong_value"]
    A("| arm | " + " | ".join(conds) + " |")
    A("|---" * (len(conds) + 1) + "|")
    for arm, rec in res["arms"].items():
        A(f"| {arm} | " + " | ".join(
            f"{100 * rec['conditions'][c]['top1_acc']:.2f}%"
            if c in rec["conditions"] and rec["conditions"][c].get("top1_acc") is not None
            else "-" for c in conds) + " |")
    A("")
    A("## Primary family (Holm m=4; cleared iff diff>0, both CIs exclude 0, Holm p<.05; "
      "informative gain additionally requires winner >= 2x chance = 25%)")
    A("")
    A("| comparison | condition | n | A | B | diff pp | cluster CI pp | task CI pp | "
      "McNemar p | Holm p | cleared | above floor | informative |")
    A("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for kk, r in res["primary_family"]["comparisons"].items():
        A(f"| {r['comparison']} | {r['condition']} | {r['n']} | {100 * r['a_acc']:.2f}% | "
          f"{100 * r['b_acc']:.2f}% | {r['diff_pp']:+.2f} | "
          f"{_fmt_ci(r['cluster_bootstrap_pooled_ci_pp'])} | "
          f"{_fmt_ci(r['task_bootstrap_ci_pp'])} | {r['mcnemar_exact_p']:.6g} | "
          f"{r['holm_adjusted_p']:.6g} | **{r['cleared_gain']}** | "
          f"{r.get('above_floor_2x_chance')} | {r.get('informative_gain')} |")
    A("")
    A("## Learnability gate (pre-registered)")
    A("")
    A("| arm | tail CE | true | shuffled | no_write | cap_A | cap_B | crit i | "
      "true vs shuffled (diff pp, p) | crit ii | crit iii | learnable |")
    A("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for arm, g in res["learnability_gate"].items():
        if arm in ("any_learnable", "plain_ref_true_top1", "plain_ref_at_chance_le_20") \
                or not isinstance(g, dict):
            continue
        A(f"| {arm} | {g['train_tail_ce']} | {100 * g['true_top1']:.2f}% | "
          f"{100 * g['shuffled_memory_top1']:.2f}% | {100 * g['no_write_top1']:.2f}% | "
          f"{100 * g['cap_a_top1']:.2f}% | {100 * g['cap_b_top1']:.2f}% | "
          f"{g['crit_i_performance_or_train_ce']} | {g['true_vs_shuffled']['diff_pp']:+.2f}, "
          f"{g['true_vs_shuffled']['mcnemar_p']:.6g} | {g['crit_ii_genuine_memory']} | "
          f"{g['crit_iii_no_write_selectivity']} | {g['learnable']} |")
    if "plain_ref_true_top1" in res["learnability_gate"]:
        A(f"- plain reference `{PLAIN_REF}` true top1 = "
          f"{100 * res['learnability_gate']['plain_ref_true_top1']:.2f}% "
          f"(at chance <= 20%: {res['learnability_gate'].get('plain_ref_at_chance_le_20')})")
    A("")
    A("## Capture-window sensitivity / single-timescale sweep (eval plugs)")
    A("")
    A("| arm | plug | true | cap_A | cap_B |")
    A("|---|---|---|---|---|")
    for arm, rec in res["arms"].items():
        for pl, pv in rec.get("plug_evals", {}).items():
            A(f"| {arm} | {pl} | {100 * pv['true_top1']:.2f}% | "
              f"{100 * pv['cap_A_top1']:.2f}% | {100 * pv['cap_B_top1']:.2f}% |")
    A("")
    A("## Capture-lag retention curve (diag; single block A + CAP_MARK at lag tokens)")
    A("")
    lags = [str(l) for l in LAG_CURVE]
    A("| arm | " + " | ".join(f"lag {l}" for l in lags) + " |")
    A("|---" * (len(lags) + 1) + "|")
    for arm, rec in res["arms"].items():
        curve = rec.get("lag_curve")
        if not curve:
            continue
        A(f"| {arm} | " + " | ".join(
            f"{100 * curve[l]['top1_acc']:.1f}%" if l in curve else "-" for l in lags) + " |")
    A("")
    A("## Per-arm mechanism stats (dev true)")
    A("")
    for arm, rec in res["arms"].items():
        st = rec.get("cascade_stats_eval")
        if st:
            keep = {k: v for k, v in st.items() if k in (                "cascade.n_writes_per_ep", "cascade.n_captures_per_ep",
                "cascade.n_reads_per_ep", "cascade.write_outer_norm",
                "cascade.tag_ind_norm", "cascade.cap_tag_norm", "cascade.cap_W_norm",
                "cascade.tau_norm", "cascade.W_norm", "cascade.e_norm",
                "cascade.tau_active_frac", "cascade.W_active_frac",
                "cascade.read_scale", "cascade.single_W1_norm",
                "cascade.single_W1_active_frac") or
                any(f"cascade.read_c{c}_{s}" == k for c in range(EP_CHUNKS)
                    for s in ("r_tag_norm", "r_slow_norm", "gate", "total_norm"))}
            A(f"- `{arm}`: " + ", ".join(f"{k.split('.')[-1]}={v}" for k, v in keep.items()))
    A("")
    A("## Secondary / controls (descriptive, not confirmatory)")
    A("")
    A("| comparison | n | A | B | diff pp | cluster CI pp | McNemar p | direction |")
    A("|---|---|---|---|---|---|---|---|")
    for kk, r in res["secondary"].items():
        if "diff_pp" not in r or "n" not in r:
            continue
        A(f"| {kk} | {r['n']} | {100 * r['a_acc']:.2f}% | {100 * r['b_acc']:.2f}% | "
          f"{r['diff_pp']:+.2f} | {_fmt_ci(r['cluster_bootstrap_pooled_ci_pp'])} | "
          f"{r['mcnemar_exact_p']:.6g} | {r['direction']} |")
    A("")
    A("### per-arm cap balance (derived from true rows)")
    A("")
    A("| arm | cap_A top1 | cap_B top1 | diff pp |")
    A("|---|---|---|---|")
    for arm in res["arms"]:
        cb = res["secondary"].get(f"{arm}__cap_balance")
        if cb:
            A(f"| {arm} | {100 * cb['cap_a_top1']:.2f}% | {100 * cb['cap_b_top1']:.2f}% | "
              f"{cb['diff_pp']:+.2f} |")
    A("")
    A("## Notes")
    A("")
    A("- Pre-registered: taskbed layout, capture window W=24, utility capture signal "
      "S_t=1[CAP_MARK], capture update rule (capture consumes the tag), tau_slow=4096, "
      "single-timescale tau_1=512, arms, budgets, endpoint, Holm m=4 family, floor guard "
      "(winner >= 2x chance required for informative gain), learnability gate, verdict "
      "rules were fixed in `plastic_8k_2l_e4.py` + `configs/plastic_8k_2l_e4.json` + "
      "`tag_capture_cascade_protocol.md` before any fast/exploratory-mid training.")
    A("- No text data is used (no frozen ruler, no text NTP in the mix); the frozen v1/v2 task "
      "files are never opened; frozen v1 meta sha check (013f9f75d411f01f) is part of audit.")
    A("- Local only: no rental, no push, no subagents; chunked <=150 s slices with resume and "
      ">=20-30 s cooling; old parent modules/checkpoints and E3 artifacts untouched.")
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
                loss, info = e4_step_loss(model, x_np, gold_np, device)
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
        print(f"[p8-2l-e4-smoke] {arm}: step_s={rec['step_seconds']} peak_mib={peak} "
              f"losses={[round(v, 3) for v in losses]}", flush=True)
        del model, opt
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return out


def sanity_cmd(args=None):
    """Tiny CPU sanity: loss decrease, tag induction/decay/capture, single state, grads."""
    ART.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")
    p8.seed_all(SEED)
    model, cfg = build_model(PRIMARY, tiny=True, seed=SEED, device=device)
    x_np, gold_np, eps = build_train_batch(0)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(p8.BETA1, p8.BETA2))
    losses = []
    first_stats = None
    for s in range(12):
        opt.zero_grad(set_to_none=True)
        loss, info = e4_step_loss(model, x_np[:2], gold_np[:2], device)
        loss.backward()
        if s == 0:
            first_stats = info["stats"]
        gn = {k: float(v.grad.norm()) for k, v in model.named_parameters()
              if v.grad is not None and ("cascade" in k)}
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(info["ce_task"]))
    # ---- single-episode mechanism checks (tiny model, eval mode) ----
    model.eval()
    cs = model.cascade

    def _run_eps(eps_list, flags=None, arm_model=None):
        m = arm_model or model
        xs = torch.from_numpy(np.stack([e["x"] for e in eps_list])).long()
        st = None
        outs = []
        with torch.no_grad():
            for c in range(EP_CHUNKS):
                lc, _h, st, lsc = m.forward_chunk(xs[:, c * CTX:(c + 1) * CTX], state=st,
                                                  flags=flags)
                outs.append((st, lsc))
        return outs

    ep_a = make_episode("dev", 0, capture="A", cue_mode="true")
    ep_b = make_episode("dev", 1, capture="B", cue_mode="true")
    ep_nc = make_episode("dev", 2, capture=None, cue_mode="true")
    ep_nw = make_no_write_episode(make_episode("dev", 0, capture="A", cue_mode="true"))

    def _state_after_chunk0(model_, ep):
        xs = torch.from_numpy(ep["x"]).long().unsqueeze(0)
        with torch.no_grad():
            _l, _h, st, ls = model_.forward_chunk(xs[:, :CTX], state=None)
        return st["cascade"], ls["cascade"]

    st_a, ls_a = _state_after_chunk0(model, ep_a)
    st_b, ls_b = _state_after_chunk0(model, ep_b)
    st_nc, ls_nc = _state_after_chunk0(model, ep_nc)
    st_nw, ls_nw = _state_after_chunk0(model, ep_nw)
    # cascade: capture at A -> W nonzero; capture at B -> W nonzero; no capture -> W zero;
    # no writes -> W zero
    w_a = float(st_a["W"].norm())
    w_b = float(st_b["W"].norm())
    w_nc = float(st_nc["W"].norm())
    w_nw = float(st_nw["W"].norm())
    # tag-only arm: same writes/tags but capture ablated -> W stays exactly zero
    m_to, _ = build_model(TAGONLY, tiny=True, seed=SEED, device=device)
    m_to.eval()
    st_to_a, _ = _state_after_chunk0(m_to, ep_a)
    w_to = float(st_to_a["W"].norm())
    tau_to = float(st_to_a["tau"].norm())
    # single arm: W1 nonzero after writes; no tau/e state
    m_sg, _ = build_model(SINGLE, tiny=True, seed=SEED, device=device)
    m_sg.eval()
    st_sg_a, _ = _state_after_chunk0(m_sg, ep_a)
    w1_sg = float(st_sg_a["W1"].norm())
    # capture-window override: with window=1 (tiny) tag at capture is tiny -> W much smaller
    st_a_w1, _ = _state_after_chunk0(model, ep_a)
    xs = torch.from_numpy(ep_a["x"]).long().unsqueeze(0)
    with torch.no_grad():
        _l, _h, st_w1, _ls = model.forward_chunk(xs[:, :CTX], state=None, flags={"window": 1.0})
    w_w1 = float(st_w1["cascade"]["W"].norm())
    # capture marker consumed tag at capture: after chunk-0 the tag is block-B tags only
    tau_a = float(st_a["tau"].norm())
    # short-term vs long-term readouts at probe (full episode)
    outs_a = _run_eps([ep_a])
    st_full = outs_a[-1][0]["cascade"]
    r_tag_probe = float(ls_a.get("read_r_tag_norm", 0.0))
    probe_stats = outs_a[-1][1]["cascade"]
    out = {
        "schema": "plastic_8k_2l_e4_sanity_v1", "created_utc": now_utc(), "card": CARD,
        "tiny_cfg": cfg, "losses": [round(v, 4) for v in losses],
        "loss_first": round(losses[0], 4), "loss_last": round(losses[-1], 4),
        "loss_decreased": bool(losses[-1] < losses[0]),
        "grad_norm_cascade_first_step": {k: round(v, 6) for k, v in gn.items()},
        "state_norms_after_chunk0": {
            "cascade_cap_A_W_norm": round(w_a, 6), "cascade_cap_B_W_norm": round(w_b, 6),
            "cascade_no_capture_W_norm": round(w_nc, 6),
            "cascade_no_write_W_norm": round(w_nw, 6),
            "cascade_cap_A_tau_norm": round(tau_a, 6),
            "cascade_cap_A_e_norm": round(float(st_a["e"].norm()), 6),
            "tag_only_cap_A_W_norm": round(w_to, 6),
            "tag_only_cap_A_tau_norm": round(tau_to, 6),
            "single_cap_A_W1_norm": round(w1_sg, 6),
            "cascade_cap_A_W_norm_window1_override": round(w_w1, 6),
        },
        "mech_checks": {
            "w_captured_positive": bool(w_a > 0 and w_b > 0),
            "w_no_capture_zero": bool(w_nc == 0.0),
            "w_no_write_zero": bool(w_nw == 0.0),
            "tag_only_w_zero": bool(w_to == 0.0),
            "tag_only_tau_positive": bool(tau_to > 0),
            "single_w1_positive": bool(w1_sg > 0),
            "window_override_reduces_W": bool(w_w1 < w_a),
            "cascade_readouts": {k: round(float(v), 6) for k, v in probe_stats.items()},
        },
        "first_step_stats": first_stats,
    }
    SANITY_PATH.write_text(json.dumps(_jsonable(out), indent=1), encoding="utf-8")
    print(f"[p8-2l-e4-sanity] losses {out['loss_first']} -> {out['loss_last']} "
          f"W(A)={w_a:.4f} W(nc)={w_nc:.4f} W_tagonly={w_to:.4f} W1_single={w1_sg:.4f} "
          f"W(window1)={w_w1:.4f}", flush=True)
    return out


def layout_table():
    rows = []
    for arm in ARMS:
        pb = analytic_param_breakdown(arm)
        fl = flops_per_token(arm)
        added = pb["cascade"] if arm in CASCADE_ARMS else pb.get("plastic", 0)
        rows.append({"arm": arm, "params": pb["total"], "added": added,
                     "flops_per_token": fl["total"]})
    print(json.dumps({"arms": rows, "efficiency_spec": efficiency_spec()}, indent=1))
    return rows


def main():
    ap = argparse.ArgumentParser(description="E4 tag-and-capture synaptic cascade")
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

    p = sub.add_parser("diag")
    p.add_argument("--budget", default=DEFAULT_BUDGET)
    p.add_argument("--arms", default=None)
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
    elif args.cmd == "diag":
        diag_cmd(args)
    elif args.cmd == "summarize":
        summarize_cmd(args)
    elif args.cmd == "smoke":
        smoke_cmd(args)
    elif args.cmd == "sanity":
        sanity_cmd(args)


if __name__ == "__main__":
    main()
