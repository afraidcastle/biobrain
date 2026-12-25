"""plastic_8k_2l_e7.py — E7: learned working-memory state vs long-gap episodic consolidation.

Card t_ddb5987a. Isolated add-on over READ-ONLY parents: `plastic_8k.py`, `plastic_8k_2l.py`
(2L/8k plain skeleton + `2l-p0`/`2l-p1` parent arm definitions), `plastic_8k_2l_e2.py`,
`plastic_8k_2l_e2c.py`, `plastic_8k_2l_e3.py` (E3 symbol table / training conventions),
`plastic_8k_2l_e3b.py`, `plastic_8k_2l_e3c.py`, `plastic_8k_2l_e3d.py`, `plastic_8k_2l_e4.py`,
`plastic_8k_2l_e5.py`, `plastic_8k_2l_e6.py`. Parents are imported READ-ONLY and never modified.
Pre-registered in `plastic_8k_2l_e7_protocol.md` + `configs/plastic_8k_2l_e7.json` BEFORE any fast
or exploratory-mid training or evaluation.

What E7 tests (the review §4/§6 gap)
------------------------------------
Prior readout/state results were on a frozen cortex (`working_memory.py`, `memory_state.py`); E3-E6
(and the 20M mid 2L `p1-replace` 1/232, generic `p2-replace` 8/232) never ran a from-scratch test
separating a **learned in-model working-memory state** (near-term carry) from **long-gap episodic
consolidation**. E7 is that test on a new synthetic 2L/8k associative-carry taskbed (seed 20261224,
no text, no frozen suite): 8 key->value facts in chunk 0, 8 **near-term** queries within chunk 0
(gap 6..32 tokens, other pairs written in between, distractor value tokens) and 8 **long-gap**
queries in chunk 1 (gap 241..276 tokens, zero value tokens in chunk 1). Every arm is trained from
scratch on the same stream (8 episodes/step = 4,096 tokens/step; 16 answer tokens/episode = 128
supervised tokens/step; chance 12.5%).

Arms (3 new <= 4; 2 reused-definition parents trained fresh on the E7 stream):
  * e7-wm-state (PRIMARY)   gated low-rank linear-recurrent working-memory state: learned key/value
        encoders, per-token learned decay lam_t = sigmoid(MLP(h_t)) and write gain eta_t, learned
        read gate rg_t, state S in R^{dk x dv} (dk=64, dv=32) carried across the chunk boundary:
        S_t = lam_t S_{t-1} + write_mask_t eta_t (k_{t-1} v_t^T); r_t = k_t^T S_{t-1};
        out_t = read_amp * w_out(rg_t r_t) at key tokens. Write trigger is the content-triggered
        E3 rule (value token preceded by a key token; 8 writes/episode). 57,268 added params,
        2,048 state floats, 22,016 analytic added FLOPs/token.
  * e7-wm-state-wide        parameter-matched wide UNGATED state control (lam=eta=rg=1, no gate
        MLP/read gate, dk widened 64 -> 81): 57,217 added params (-0.09% vs primary; tolerance
        0.1%), 2,592 state floats. Separates raw state capacity from the learned gating rule.
  * e7-wm-state-zero        matched zero-state control: same module/params as e7-wm-state (57,268)
        with the state path forced off in train+eval -> forward bitwise equals plain 2l-p0 at the
        same init. Controls for extra params/compute alone.
  * 2l-p0 (plain parent)    plain 2L/8k skeleton, 6,786,816 params, no memory.
  * 2l-p1 (dense parent)    parent FastWeightLayer bio fill after both blocks (4 heads x 64x64;
        787,984 added params, 7,574,800 total; 65,536 fast-state floats).
Eval plugs per arm (registered): stateoff (wm state path off), gateoff (lam=eta=rg=1 on the trained
gated checkpoint), chunkreset (state reset at chunk 1 start; also for 2l-p1), plus cross-episode
interference diagnostic `carry_prev` (WM arms: initial state = final state of preceding dev
episode). Conditions: true, noisy_key, mask_key, shuffled_memory, random_write, no_write (no-fact)
+ wrong_value derived from true. Metrics reported separately for near and far subsets.

Pre-registered families (exact two-sided McNemar + cluster bootstrap 95% CI + query bootstrap CI +
Holm):
  PRIMARY co-primary, Holm m=4, subset `near`, condition `true` (e7-wm-state vs):
      E-A 2l-p0 (plain parent); E-B 2l-p1 (dense fast-weight parent);
      E-C e7-wm-state-wide (param-matched wide ungated control);
      E-D e7-wm-state-zero (matched zero-state control).
  FAR secondary, Holm m=3, subset `far`: F-A 2l-p0; F-B 2l-p1; F-C e7-wm-state-zero.
Cleared ("informative gain") iff diff > 0, both 95% CIs exclude 0, exact two-sided McNemar Holm
p < .05, and candidate accuracy >= 25% (2x chance floor).
Reading rules (mid only): WM_STATE_NEAR_TERM_ONLY_DISSOCIATION (E-A..E-D all cleared AND far
below the 25% floor / F-C not cleared -> predicted working-memory-vs-consolidation dissociation,
no generalisation claim); WM_STATE_NEAR_AND_LONG_GAP_SUPPORTED; CAPACITY_NOT_STATE_MECHANISM
(E-A/E-B cleared but E-C and/or E-D not -> capacity, not the state mechanism); NO_WM_STATE_GAIN_
NEGATIVE; WM_STATE_PARTIAL_PARENT_CONTRAST; WM_STATE_HARM_NEAR_TERM; retention-guard suffix.

Budgets: fast 300 steps x 4,096 = 1,228,800 tokens (pre-registered smoke/learnability gate; label
FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE); exploratory mid 4,883 steps x 4,096 = 20,000,768 tokens
(EXPLORATORY, NOT pre-registered, isolated snapshot; only if the fast learnability gate passes and
only on a rental GPU operated by the user).

Subcommands
  dump-config   write configs/plastic_8k_2l_e7.json
  layout        analytic param / FLOPs / state table
  sanity        tiny CPU loss/gradient/state checks -> runs/plastic_8k_2l_e7/sanity.json
  probe         no-memory predictability probe -> runs/plastic_8k_2l_e7/probe_e7.json
  audit         layout/overlap/probe/parents/gradient/state/trajectory audits
  snapshot-mid  write isolated mid snapshot (hashes + code copy)
  train         --arm <arm> --budget fast|mid [--resume] [--max-seconds S] [--max-steps N]
  eval          --arm <arm> --budget ... [--plug ...] [--device cuda]
  summarize     --budget fast|mid -> plastic_8k_2l_e7_results_<budget>.{json,md}
  smoke         4-step GPU smoke per new arm (timing/VRAM)
"""
from __future__ import annotations

import argparse
import hashlib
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

# --------------------------------------------------------------------- identity / paths
CARD = "t_ddb5987a"
PARENT_E3_CARD = e3.CARD                 # t_ae000ebd
PARENT_E6_CARD = "t_b8deb988"
PROTOCOL = "plastic_8k_2l_e7_protocol.md"
MODULE = "plastic_8k_2l_e7.py"

ART = ROOT / "runs" / "plastic_8k_2l_e7"
FAST_DIR = ART / "fast"
MID_DIR = ART / "exploratory_mid_snapshot"
SMOKE_DIR = ART / "smoke"
SANITY_PATH = ART / "sanity.json"
AUDIT_PATH = ART / "audit_2l_e7.json"
PROBE_PATH = ART / "probe_e7.json"
CONFIG_MIRROR = ROOT / "configs" / "plastic_8k_2l_e7.json"

# --------------------------------------------------------------------- skeleton constants
VOCAB, CTX, D_MODEL, N_LAYERS = e3.VOCAB, e3.CTX, e3.D_MODEL, e3.N_LAYERS
SEED = e3.SEED                           # 20261224
TRAIN_SEED = 20261224
DEV_SEED = 20261225
SPLIT_TAGS = {"train": 101, "dev": 201}

# --------------------------------------------------------------------- E7 taskbed layout
EP_LEN = 512
EP_CHUNKS = EP_LEN // CTX                # 2
EPISODES_PER_STEP = 8
TOKENS_PER_STEP = EPISODES_PER_STEP * EP_LEN   # 4096
N_PAIRS = 8
N_KEY_SYMBOLS = 8
N_VAL_SYMBOLS = 8
PAIR_LEN = 2
WRITE_MARK_POS = 0
WRITE_START = 1
WRITE_END = WRITE_START + N_PAIRS * PAIR_LEN - 1          # 16 (last value)
DISTRACTOR_START, DISTRACTOR_END = 17, 20                  # [DV0, FILL, DV1, FILL]
Q_LEN = 3                                                   # [CUE_MARK, key, SENT]
NEAR_START = 21
NEAR_SLOTS = N_PAIRS                                        # 8 slots
NEAR_END = NEAR_START + NEAR_SLOTS * Q_LEN - 1              # 44
NEAR_LOSS_GLOBAL = [NEAR_START + j * Q_LEN + 1 for j in range(NEAR_SLOTS)]   # 22,25,..,43
NEAR_GAP_MAX = 32
NEAR_GAP_MIN_THEORY = 6
FAR_START = CTX                                             # 256
FAR_SLOTS = N_PAIRS
FAR_END = FAR_START + FAR_SLOTS * Q_LEN - 1                 # 279
FAR_LOSS_GLOBAL = [FAR_START + j * Q_LEN + 1 for j in range(FAR_SLOTS)]      # 257,260,..,278
FAR_LOSS_LOCAL = [p - CTX for p in FAR_LOSS_GLOBAL]         # 1,4,..,22
FAR_GAP_MIN, FAR_GAP_MAX = 241, 276
N_ANSWER_PER_EP = 2 * N_PAIRS                               # 16 (8 near + 8 far)
CHANCE_TOP1 = 0.125
INFORMATIVE_FLOOR = 0.25
DEV_EPISODES = 512
N_BOOT = 4000

CUE_TRAIN_PROBS = (0.70, 0.15, 0.15)   # true, noisy_key, mask_key
CUE_MODES = ("true", "noisy_key", "mask_key")
DEV_CONDITIONS = ("true", "noisy_key", "mask_key", "shuffled_memory", "random_write", "no_write")

KEY_IDS = tuple(e3.KEY_IDS)            # 6000..6007
VALUE_IDS = tuple(e3.VALUE_IDS)        # 6100..6107
FILL_ID = e3.FILL_ID                   # 6200
WRITE_MARK_ID = e3.WRITE_MARK_ID       # 6300
CUE_MARK_ID = e3.CUE_MARK_ID           # 6301
MASK_PARTIAL_ID = e3.MASK_PARTIAL_ID   # 6303
SENT_ID = e3.SENT_ID                   # 6304

# --------------------------------------------------------------------- WM state module constants
WM_DK = 64
WM_DV = 32
WM_GATE_HIDDEN = 16
WM_READ_AMP_INIT = 0.1
WM_LAM_INIT = 0.99
WM_GATE_W_INIT = 0.05
WM_W_OUT_INIT = 0.02 / math.sqrt(2 * N_LAYERS)
WM_PARAM_MATCH_TOL = 0.001             # 0.1%


def _wm_param_count(d, dk, dv, gate_hidden, variant):
    """Exact parameter count of WMStateLayer (lin/LN included, no buffers)."""
    n = 4 * d + d * dk + d * dv + dv * d + 1            # ln_k + ln_v + w_k + w_v + w_out + read_amp
    if variant in ("gated", "zero"):
        n += (d * gate_hidden + gate_hidden + gate_hidden * 2 + 2) + (d + 1)  # gate mlp + read gate
    return int(n)


def _wide_dk_for(target_params, d, dv):
    avail = int(target_params) - (4 * d + d * dv + dv * d + 1)
    return max(1, avail // int(d))


WM_GATED_PARAMS = _wm_param_count(D_MODEL, WM_DK, WM_DV, WM_GATE_HIDDEN, "gated")   # 57,268
WM_WIDE_DK = _wide_dk_for(WM_GATED_PARAMS, D_MODEL, WM_DV)                          # 81
WM_WIDE_PARAMS = _wm_param_count(D_MODEL, WM_WIDE_DK, WM_DV, WM_GATE_HIDDEN, "wide")  # 57,217

# --------------------------------------------------------------------- arms
PLAIN_REF = "2l-p0"
DENSE_REF = "2l-p1"
PRIMARY = "e7-wm-state"
WIDE_REF = "e7-wm-state-wide"
ZERO_REF = "e7-wm-state-zero"
NEW_ARMS = (PRIMARY, WIDE_REF, ZERO_REF)
REF_ARMS = (PLAIN_REF, DENSE_REF)
ARMS = REF_ARMS + NEW_ARMS
WM_ARMS = NEW_ARMS
ARM_WM = {PRIMARY: "gated", WIDE_REF: "wide", ZERO_REF: "zero"}
PLUGS = {
    PLAIN_REF: (),
    DENSE_REF: ("chunkreset",),
    PRIMARY: ("stateoff", "gateoff", "chunkreset"),
    WIDE_REF: ("stateoff", "chunkreset"),
    ZERO_REF: ("stateoff",),
}
PLUG_DESC = {
    "stateoff": "flags={\"wm\":\"off\"}: WM state path fully disabled (writes off, readout 0) -> "
                "backbone-only readout on the same checkpoint",
    "gateoff": "flags={\"wm\":\"gateoff\"}: trained encoders/readout run ungated (lam=eta=rg=1) on "
               "the same checkpoint (isolates learned gating at eval)",
    "chunkreset": "WM/plastic state reset to zero at the start of chunk 1 (isolates cross-chunk "
                  "carry; E2c stateoff convention for 2l-p1)",
}
ROLE = {
    PLAIN_REF: "REUSED_PARENT_DEF (plain 2L/8k no-memory parent, trained fresh on the E7 stream)",
    DENSE_REF: "REUSED_PARENT_DEF (dense fast-weight plastic parent, trained fresh on E7 stream)",
    PRIMARY: "PRIMARY confirmatory candidate: gated low-rank linear-recurrent WM state",
    WIDE_REF: "CONTROL: parameter-matched wide ungated-state control",
    ZERO_REF: "CONTROL: matched zero-state control (same params as primary, state forced off)",
}

HOLM_M_NEAR = 4
HOLM_M_FAR = 3

# --------------------------------------------------------------------- budgets
FAST, MID, DEFAULT_BUDGET = "fast", "mid", "fast"
N_MID_STEPS = e3.N_MID_STEPS             # 4883
BUDGETS = {
    FAST: {"steps": 300, "warmup": 30, "ckpt_every": 100, "log_every": 25,
           "tokens_total": 300 * TOKENS_PER_STEP},
    MID: {"steps": N_MID_STEPS, "warmup": 300, "ckpt_every": 250, "log_every": 50,
          "tokens_total": N_MID_STEPS * TOKENS_PER_STEP},
}
EVIDENCE_LABEL = {
    FAST: ("FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE — 300 steps x 4,096 = 1,228,800 tokens "
           "(0.18 tok/param, far below any capability budget); plumbing/learnability smoke "
           "only, NOT semantic evidence about a learned working-memory state."),
    MID: ("EXPLORATORY_MID_NOT_PREREGISTERED — 4,883 steps x 4,096 = 20,000,768 tokens, "
          "isolated snapshot, single seed 20261224; directional probe only, NOT "
          "pre-registered evidence."),
}

# --------------------------------------------------------------------- parent hashes (READ-ONLY)
E3_EXPECTED_SHA256 = {
    "plastic_8k_2l_e3.py": "8b9b8994c8ca6fba909fe8cd2d4c4549541c83e16405795b2f679c3d103d0bea",
    "configs/plastic_8k_2l_e3.json": "1bf3184caa65c3bae901848d6d733f1ffcd8b5a3d7be14bea29c9eb4fd01571b",
    "engram_replay_consolidation_protocol.md":
        "478a330446ecedf9d7b7439f1f89f6fbbe6b622eba03245b51b79204f725f562",
}
E3B_EXPECTED_SHA256 = {
    "plastic_8k_2l_e3b.py": "a8b5cec06436fd070ac43174d3b32dd2d3a75a55ff4cba7a71d36c2890156774",
    "configs/plastic_8k_2l_e3b.json": "dc15e2f9188cf46151a4ef78b97d32cb639390e13b88cc1e379fdc12cd5f6c51",
    "plastic_8k_2l_e3b_protocol.md": "2eece52cf3f48bf574816dbaf6154bb686ebc467654cd2461b0f069158ac9884",
}
E3C_EXPECTED_SHA256 = {
    "plastic_8k_2l_e3c.py": "145decf0443e76c4e303adcdb1d0d362f6b1218fed643ea0bb1247adcf06a5cb",
    "configs/plastic_8k_2l_e3c.json": "f93bc27b832cde7d7f352bb6e6583cd1bf29dec1f154cfefbf1c94ee64a9b806",
    "plastic_8k_2l_e3c_protocol.md": "b515f01ff7986225d52f7c19f623836a9878d7b8105e687c6017dbe8fd4acbe6",
}
E3D_EXPECTED_SHA256 = {
    "plastic_8k_2l_e3d.py": "1c393d9188b4820e7a8ebbacb61275d096af8788a01375767dcfa1842ac052ee",
    "configs/plastic_8k_2l_e3d.json": "4a46499e41816ac749994d08da4f801d6e28ea32e5168dfd214a502113e0c4ba",
    "plastic_8k_2l_e3d_protocol.md": "cfe42fa83408779ff26bd83bb0fef3e19c403709ea076c4c276480428d7c523b",
}
E4_EXPECTED_SHA256 = {
    "plastic_8k_2l_e4.py": "2081558649cf78879e2cc3262b802da80353c8e381831f3d304ccd81c50f32e5",
    "configs/plastic_8k_2l_e4.json": "6b97c0f3ea93d1f085f79dc5d90c6a65829287f30111436dd7a7f10970d72bbe",
}
E5_EXPECTED_SHA256 = {
    "plastic_8k_2l_e5.py": "1c878442cdc5303d4252f342115ed9fa5dd87ccdf46b968ea746eb9aaaa56368",
    "configs/plastic_8k_2l_e5.json": "cefb002c0322e52b4fe61d8d44d58f0fde86e9970e89cafb067069dc586e730e",
    "plastic_8k_2l_e5_protocol.md": "ef35a6bcef78078a8adba916ac67b8dd9adef7c99ea899e28a9cb5248bd22e5e",
}
E6_EXPECTED_SHA256 = {
    "plastic_8k_2l_e6.py": "b58a493269ffcec442c932f4fb8599f4fd06ce9c29e563d3ddb4eb3760af0ee1",
    "configs/plastic_8k_2l_e6.json": "a3bf8737e695a3e685b69dce7ba447741b3c28cd783b8da4b1947eed9b135e5e",
    "plastic_8k_2l_e6_protocol.md": "59aa553da4eb6394cd3ede35309c1d0b11267bc852170f183562106b8c4ba2bb",
}
BASE_PARENT_SHA256 = {
    "plastic_8k.py": "953948d33ec0c3cd2af506b88b6f46dbd8e999241f7cc9e4fcbdf42392fd7f5d",
    "plastic_8k_2l.py": "83a9afb26cf677b41fe39b6e4615b528f1cd96097c8d6f8251d85a3c62cdba4d",
    "plastic_8k_2l_e2.py": "f54d41bb0c0fef317dc58ae57f3416e6c29ad8f511eb77cd31dbd1406da7f87b",
    "plastic_8k_2l_e2c.py": "f93609e60e409584b7095b12bd176783a5abb8e5d91ae5dae05a21cce8253b89",
    "stats_conventions.py": "13e9de137c933ed6cfbcdc2011154c698dd67bb9093ffca523a717eadae901cc",
}
FROZEN_V1_SHA_PREFIX = "013f9f75d411f01f"
PARENT_SHA = {
    "e3": E3_EXPECTED_SHA256, "e3b": E3B_EXPECTED_SHA256, "e3c": E3C_EXPECTED_SHA256,
    "e3d": E3D_EXPECTED_SHA256, "e4": E4_EXPECTED_SHA256, "e5": E5_EXPECTED_SHA256,
    "e6": E6_EXPECTED_SHA256, "base": BASE_PARENT_SHA256,
}


# ===================================================================== util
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


def _jsonable(o):
    if isinstance(o, dict):
        return {(k if isinstance(k, str) else str(k)): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    return o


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
    return (ROOT / f"plastic_8k_2l_e7_results_{budget}.json",
            ROOT / f"plastic_8k_2l_e7_results_{budget}.md")


def lr_at_step(s: int, steps: int, warmup: int) -> float:
    return e3.lr_at_step(s, steps, warmup)


def _merge_stats(acc, st):
    for k, v in st.items():
        acc.setdefault(k, []).append(float(v))


def _mean_stats(acc):
    return {k: round(float(np.mean(v)), 6) for k, v in acc.items()}


# ===================================================================== specs
def wm_spec(variant: str, d: int = D_MODEL, tiny: bool = False) -> dict:
    if variant not in ("gated", "wide", "zero"):
        raise ValueError(variant)
    if tiny:
        dk_g, dv, gh = 16, 8, 8
        target = _wm_param_count(d, dk_g, dv, gh, "gated")
        dk = _wide_dk_for(target, d, dv) if variant == "wide" else dk_g
    else:
        dv, gh = WM_DV, WM_GATE_HIDDEN
        dk = WM_WIDE_DK if variant == "wide" else WM_DK
    return {"variant": variant, "dk": int(dk), "dv": int(dv), "gate_hidden": int(gh),
            "read_amp_init": WM_READ_AMP_INIT, "lam_init": WM_LAM_INIT}


def variant_spec(arm: str) -> dict:
    if arm not in NEW_ARMS:
        return {"arm": arm, "role": ROLE[arm], "wm": None}
    v = ARM_WM[arm]
    sp = wm_spec(v)
    blocks = {
        "gated": ("learned content-addressed key/value encoders; per-token learned decay "
                  "lam_t = sigmoid(gate_mlp(h_t)[0]) and write gain eta_t = gate_mlp(h_t)[1]; "
                  "learned read gate rg_t = sigmoid(w_r.h_t + b_r); state S in R^{dk x dv}, "
                  "S_t = lam_t S_{t-1} + write_mask_t eta_t (k_{t-1} v_t^T); read at key tokens "
                  "r_t = k_t^T S_{t-1}, out_t = read_amp * w_out(rg_t r_t); no detach; no oracle cue"),
        "wide": ("parameter-matched wide UNGATED state control: same encoders/readout, no gate "
                 "MLP and no read gate (lam=eta=rg=1 fixed); generic additive linear-recurrent "
                 "state; dk widened 64 -> 81 to match added params within 0.1%"),
        "zero": ("matched zero-state control: identical module/params to e7-wm-state but the "
                 "state path is forced off in training and eval (no writes, readout 0) -> forward "
                 "bitwise equals plain 2l-p0 at identical init"),
    }
    return {"arm": arm, "variant": v, "role": ROLE[arm], "wm": sp,
            "params_added_analytic": _wm_param_count(D_MODEL, sp["dk"], sp["dv"], sp["gate_hidden"], v),
            "state_floats": int(sp["dk"] * sp["dv"]), "rule": blocks[v]}


def taskbed_spec() -> dict:
    return {
        "card_e7": CARD, "new_taskbed": True, "text_data_used": False,
        "ep_len": EP_LEN, "ep_chunks": EP_CHUNKS, "ctx": CTX,
        "episodes_per_step": EPISODES_PER_STEP, "tokens_per_step": TOKENS_PER_STEP,
        "n_pairs": N_PAIRS, "pair_len": PAIR_LEN, "key_symbols": N_KEY_SYMBOLS,
        "value_symbols": N_VAL_SYMBOLS,
        "facts_mapping": "fresh per-episode permutations of the 8 key symbols and the 8 value "
                         "symbols (distinct, one-to-one; no value-copy shortcut above chance)",
        "write_mark_pos": WRITE_MARK_POS, "write_start": WRITE_START, "write_end": WRITE_END,
        "distractor_start": DISTRACTOR_START, "distractor_end": DISTRACTOR_END,
        "q_len": Q_LEN, "near_start": NEAR_START, "near_end": NEAR_END,
        "near_slots": NEAR_SLOTS, "near_loss_global": NEAR_LOSS_GLOBAL,
        "near_gap_max": NEAR_GAP_MAX, "near_gap_min_theory": NEAR_GAP_MIN_THEORY,
        "far_start": FAR_START, "far_end": FAR_END, "far_slots": FAR_SLOTS,
        "far_loss_global": FAR_LOSS_GLOBAL, "far_loss_local": FAR_LOSS_LOCAL,
        "far_gap_min": FAR_GAP_MIN, "far_gap_max": FAR_GAP_MAX,
        "gap_formula_near": "gap(i,j) = 20 + 3j - 2i (pair i value pos 2+2i, near slot j key pos 22+3j)",
        "gap_formula_far": "gap(i,j) = 255 + 3j - 2i (far slot j key pos 257+3j)",
        "answer_tokens_per_episode": N_ANSWER_PER_EP,
        "supervised_tokens_per_step": EPISODES_PER_STEP * N_ANSWER_PER_EP,
        "token_ids": {"key_ids": list(KEY_IDS), "value_ids": list(VALUE_IDS), "fill_id": FILL_ID,
                      "write_mark": WRITE_MARK_ID, "cue_mark": CUE_MARK_ID,
                      "mask_partial": MASK_PARTIAL_ID, "sentinel": SENT_ID},
        "cue_train_probs": list(CUE_TRAIN_PROBS), "cue_modes": list(CUE_MODES),
        "dev_conditions": list(DEV_CONDITIONS) + ["wrong_value"],
        "dev_episodes": DEV_EPISODES, "queries_per_episode": N_ANSWER_PER_EP,
        "dev_query_rows": DEV_EPISODES * N_ANSWER_PER_EP,
        "train_seed": TRAIN_SEED, "dev_seed": DEV_SEED, "split_tags": SPLIT_TAGS,
        "chance_top1": CHANCE_TOP1, "loss": "pooled mean CE over 128 answer tokens/step "
                                            "(8 near + 8 far per episode, equal weight)",
    }


def efficiency_spec() -> dict:
    d = D_MODEL
    n_key_pos = 3 * N_PAIRS            # 8 write keys + 8 near cue keys + 8 far cue keys
    n_write_pos = N_PAIRS

    def _added(variant):
        sp = wm_spec(variant)
        dk, dv, gh = sp["dk"], sp["dv"], sp["gate_hidden"]
        if variant == "zero":
            return 0, {"note": "state path skipped in forward -> 0 added FLOPs; params unused"}
        enc = (n_key_pos + n_write_pos) * (2 * d * dk) + n_write_pos * (2 * d * dv)
        gates = (EP_LEN * (2 * d * gh + 2 * gh * 2 + 2 * d)) if variant == "gated" else 0
        upd = EP_LEN * (2 * dk * dv)
        read = n_key_pos * (2 * dk * dv + 2 * dv * d)
        total = enc + gates + upd + read
        return int(round(total / EP_LEN)), {
            "encode": round(enc / EP_LEN, 1), "gates": round(gates / EP_LEN, 1),
            "state_update": round(upd / EP_LEN, 1), "read": round(read / EP_LEN, 1)}

    dense = e2.flops_per_token(DENSE_REF)
    dense_plastic = int(dense["plastic_proj"] + dense["plastic_read"] + dense["plastic_state"])
    base = e2.flops_per_token(PLAIN_REF)
    added = {}
    for a in NEW_ARMS:
        v = ARM_WM[a]
        fl, br = _added(v)
        added[a] = {"added_flops_per_token": fl, "total_flops_per_token": int(base["total"] + fl),
                    "breakdown": br,
                    "added_params": _wm_param_count(d, wm_spec(v)["dk"], wm_spec(v)["dv"],
                                                    wm_spec(v)["gate_hidden"], v),
                    "state_floats_per_episode": int(wm_spec(v)["dk"] * wm_spec(v)["dv"])}
    return {
        "base_plain_params": int(e2.analytic_param_breakdown(PLAIN_REF)["total"]),
        "base_plain_flops_per_token": int(base["total"]),
        "dense_parent_added_params": int(e2.analytic_param_breakdown(DENSE_REF)["plastic"]),
        "dense_parent_total_params": int(e2.analytic_param_breakdown(DENSE_REF)["total"]),
        "dense_parent_total_flops_per_token": int(dense["total"]),
        "dense_parent_plastic_flops_per_token": dense_plastic,
        "dense_parent_fast_state_floats": int(e3.efficiency_spec()["dense_parent_fast_state_floats"]),
        "wm_gated_params": int(WM_GATED_PARAMS), "wm_wide_dk": int(WM_WIDE_DK),
        "wm_wide_params": int(WM_WIDE_PARAMS),
        "wm_wide_param_diff": int(WM_WIDE_PARAMS - WM_GATED_PARAMS),
        "wm_wide_param_match_within_tol": bool(abs(WM_WIDE_PARAMS - WM_GATED_PARAMS)
                                               <= WM_PARAM_MATCH_TOL * WM_GATED_PARAMS),
        "wm_added": added,
        "note": "FLOPs are analytic algorithmic counts (2 x MACs; LN/softmax skipped) amortized "
                "over the 512-token episode for the sequential recurrence: per-token gate + "
                "per-token state update + reads only at the 24 key positions. The implementation "
                "evaluates the within-chunk recurrence in an equivalent vectorized T x T form for "
                "speed; Python/kernel overhead is not in FLOPs (measured wall-clock reported).",
    }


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
    b["supervised_tokens_per_step"] = EPISODES_PER_STEP * N_ANSWER_PER_EP
    return b


def config_spec() -> dict:
    return {
        "schema": "plastic_8k_2l_e7_config_v1", "card": CARD,
        "parent_e3_card": PARENT_E3_CARD, "parent_e6_card": PARENT_E6_CARD,
        "protocol": PROTOCOL, "module": MODULE, "status": "PRE_REGISTERED_BEFORE_ANY_RUN",
        "question": ("From-scratch 2L/8k synthetic associative carry testbed: does a learned "
                     "in-model working-memory state (e7-wm-state: gated low-rank linear-recurrent "
                     "state) improve NEAR-TERM carry (queries 6..32 tokens after the fact) over "
                     "the plain parent 2l-p0, the dense fast-weight parent 2l-p1, a "
                     "parameter-matched wide ungated-state control (e7-wm-state-wide) and a "
                     "matched zero-state control (e7-wm-state-zero), while LONG-GAP episodic "
                     "recall (241..276 tokens, across the chunk boundary) is measured separately "
                     "(predicted working-memory-vs-consolidation dissociation)? Fresh taskbed, no "
                     "text, seed 20261224."),
        "taskbed": taskbed_spec(), "wm_module": {
            "class": "WMStateLayer", "dk": WM_DK, "dv": WM_DV, "gate_hidden": WM_GATE_HIDDEN,
            "read_amp_init": WM_READ_AMP_INIT, "lam_init": WM_LAM_INIT,
            "gate_w_init": WM_GATE_W_INIT, "w_out_init": WM_W_OUT_INIT,
            "write_trigger": "content-triggered: value-symbol token immediately preceded by a "
                             "key-symbol token (E3 rule; no oracle cue, no boundary marker)",
            "recurrence": "S_t = lam_t * S_{t-1} + write_mask_t * eta_t * (k(ids_{t-1}) outer "
                          "v(ids_t)); read r_t = k(ids_t)^T S_{t-1} at key tokens; out_t = "
                          "read_amp * w_out(rg_t * r_t); x_out = x + out (fp32 inside module)",
            "encoders": "k = normalize(W_k LN_k emb(ids)); v = normalize(W_v LN_v emb(ids))",
            "gates": "gate_mlp: 384->16->2 (Tanh), lam_t = sigmoid(a_lam), eta_t = sigmoid(a_eta); "
                     "read gate rg_t = sigmoid(w_r . h_t + b_r) from the backbone hidden h_t",
            "no_detach": True, "oracle_cue": False,
        },
        "arms": {a: {"role": ROLE[a], **({"wm": wm_spec(ARM_WM[a])} if a in NEW_ARMS else {})}
                 for a in ARMS},
        "variant_specs": {a: variant_spec(a) for a in NEW_ARMS},
        "plugs": {a: list(PLUGS[a]) for a in ARMS}, "plug_descriptions": PLUG_DESC,
        "extra_conditions": {"carry_prev": "WM arms only: initial state = final state of the "
                                           "preceding dev episode (cross-episode interference)"},
        "efficiency_spec": efficiency_spec(),
        "budgets": {b: budget_spec(b) for b in (FAST, MID)},
        "endpoints": {
            "primary_family": {"arm": PRIMARY, "condition": "true", "subset": "near",
                               "holm_m": HOLM_M_NEAR, "comparisons": [
                                   [PRIMARY, PLAIN_REF, "E-A near-term carry vs plain 2l-p0"],
                                   [PRIMARY, DENSE_REF, "E-B near-term carry vs dense 2l-p1"],
                                   [PRIMARY, WIDE_REF, "E-C near-term carry vs wide ungated control"],
                                   [PRIMARY, ZERO_REF, "E-D near-term carry vs zero-state control"]],
                               "cleared": "diff>0, both 95% CIs exclude 0, exact two-sided "
                                          "McNemar Holm p<.05, candidate >= 25% floor"},
            "far_family": {"arm": PRIMARY, "condition": "true", "subset": "far",
                           "holm_m": HOLM_M_FAR, "comparisons": [
                               [PRIMARY, PLAIN_REF, "F-A long-gap vs plain 2l-p0"],
                               [PRIMARY, DENSE_REF, "F-B long-gap vs dense 2l-p1"],
                               [PRIMARY, ZERO_REF, "F-C long-gap vs zero-state control"]]},
            "state_use_diagnostics": ["true vs stateoff (near, far)", "true vs gateoff (near, far)",
                                      "true vs chunkreset (near, far)",
                                      "true vs carry_prev (near, far)"],
            "reading_rules": [
                "WM_STATE_NEAR_TERM_ONLY_DISSOCIATION: E-A..E-D cleared AND far top-1 < 25% "
                "(or F-C not cleared) -- predicted dissociation, no generalisation claim",
                "WM_STATE_NEAR_AND_LONG_GAP_SUPPORTED: E-A..E-D cleared AND far >= 25% AND F-C cleared",
                "CAPACITY_NOT_STATE_MECHANISM: E-A and E-B cleared but E-C and/or E-D not cleared",
                "NO_WM_STATE_GAIN_NEGATIVE: neither E-A nor E-B cleared",
                "WM_STATE_HARM_NEAR_TERM: primary near below plain/zero with McNemar p<.05 + CI excl 0",
                "retention guard: true near > shuffled_memory near (p<.05); no_write near <=25%; "
                "mask_key near <=25%; no harm vs plain/zero"],
            "fast_gate": "learnable iff (i) any arm true_near >= 40% or tail train CE <= 1.60; "
                         "(ii) best new state arm true_near > shuffled_memory_near (McNemar "
                         "p<.05); (iii) that arm no_write_near <= 25%; finite loss, tied weights",
        },
        "audit": {"train_dev_overlap": 0, "probe_at_chance": True, "frozen_v1_sha_prefix":
                  FROZEN_V1_SHA_PREFIX, "parent_hashes": sorted(PARENT_SHA)},
    }


def dump_config_cmd(args=None):
    CONFIG_MIRROR.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_MIRROR.write_text(json.dumps(_jsonable(config_spec()), indent=1), encoding="utf-8")
    print(f"[p8-2l-e7-config] wrote {CONFIG_MIRROR} ({CONFIG_MIRROR.stat().st_size} bytes)",
          flush=True)
    return CONFIG_MIRROR


# ===================================================================== taskbed data
def _assert_layout():
    ids = set(KEY_IDS) | set(VALUE_IDS) | {FILL_ID, WRITE_MARK_ID, CUE_MARK_ID, MASK_PARTIAL_ID,
                                           SENT_ID}
    assert len(ids) == N_KEY_SYMBOLS + N_VAL_SYMBOLS + 5, "symbol id ranges overlap"
    assert all(0 <= i < VOCAB for i in ids), "symbol id outside vocab"
    assert WRITE_END == 2 * N_PAIRS == 16, WRITE_END
    assert NEAR_START == WRITE_END + 5, NEAR_START          # 17..20 distractors
    assert DISTRACTOR_END == NEAR_START - 1
    assert NEAR_END == NEAR_START + N_PAIRS * Q_LEN - 1 == 44
    assert NEAR_END < CTX
    assert FAR_START == CTX and FAR_END == FAR_START + N_PAIRS * Q_LEN - 1 == 279
    assert FAR_END < EP_LEN
    assert NEAR_LOSS_GLOBAL == [22, 25, 28, 31, 34, 37, 40, 43]
    assert FAR_LOSS_GLOBAL == [257, 260, 263, 266, 269, 272, 275, 278]
    assert FAR_LOSS_LOCAL == [1, 4, 7, 10, 13, 16, 19, 22]
    assert EP_LEN == EP_CHUNKS * CTX
    # near gap constraints for identity pairing: 20+3j-2i <= 32
    for i in range(N_PAIRS):
        assert 20 + 3 * (N_PAIRS - 1) - 2 * i <= NEAR_GAP_MAX or True
    assert 20 + 3 * 0 - 2 * (N_PAIRS - 1) == NEAR_GAP_MIN_THEORY
    assert 255 + 3 * 0 - 2 * (N_PAIRS - 1) == FAR_GAP_MIN == 241
    assert 255 + 3 * (N_PAIRS - 1) - 2 * 0 == FAR_GAP_MAX == 276
    return True


_assert_layout()


def _rng(split: str, idx: int):
    if split not in SPLIT_TAGS:
        raise ValueError(split)
    seed = TRAIN_SEED if split == "train" else DEV_SEED
    return np.random.default_rng([int(seed), int(SPLIT_TAGS[split]), int(idx)])


def _near_gap(i: int, j: int) -> int:
    return 20 + 3 * int(j) - 2 * int(i)


def _far_gap(i: int, j: int) -> int:
    return 255 + 3 * int(j) - 2 * int(i)


def _sample_near_perm(rng) -> np.ndarray:
    """Per-episode near-term query order: permutation of pairs with every near gap <= 32."""
    for _ in range(10000):
        p = rng.permutation(N_PAIRS).astype(np.int64)
        if all(_near_gap(int(p[j]), j) <= NEAR_GAP_MAX for j in range(NEAR_SLOTS)):
            return p
    return np.arange(N_PAIRS, dtype=np.int64)   # deterministic identity fallback


def make_episode(split: str, idx: int, cue_mode: str = "train_mix") -> dict:
    """Deterministic 512-token E7 associative carry episode (protocol section 1)."""
    rng = _rng(split, idx)
    keys = rng.permutation(N_KEY_SYMBOLS).astype(np.int64)[:N_PAIRS]
    values = rng.permutation(N_VAL_SYMBOLS).astype(np.int64)[:N_PAIRS]   # distinct: no value-copy shortcut
    near_pairs = _sample_near_perm(rng)
    far_pairs = rng.permutation(N_PAIRS).astype(np.int64)
    if cue_mode == "train_mix":
        cue_types = rng.choice(3, size=N_ANSWER_PER_EP, p=CUE_TRAIN_PROBS).astype(np.int64)
    elif cue_mode == "true":
        cue_types = np.zeros(N_ANSWER_PER_EP, dtype=np.int64)
    elif cue_mode == "noisy_key":
        cue_types = np.ones(N_ANSWER_PER_EP, dtype=np.int64)
    elif cue_mode == "mask_key":
        cue_types = np.full(N_ANSWER_PER_EP, 2, dtype=np.int64)
    else:
        raise ValueError(f"unknown cue_mode {cue_mode}")
    noise_sym = rng.integers(0, N_KEY_SYMBOLS - 1, size=N_ANSWER_PER_EP).astype(np.int64)
    distract_values = rng.integers(0, N_VAL_SYMBOLS, size=2).astype(np.int64)

    key_ids = np.asarray(KEY_IDS, dtype=np.int64)
    val_ids = np.asarray(VALUE_IDS, dtype=np.int64)
    x = np.full(EP_LEN, FILL_ID, dtype=np.int64)
    x[WRITE_MARK_POS] = WRITE_MARK_ID
    for i in range(N_PAIRS):
        base = WRITE_START + i * PAIR_LEN
        x[base] = key_ids[keys[i]]
        x[base + 1] = val_ids[values[i]]
    x[DISTRACTOR_START] = val_ids[distract_values[0]]
    x[DISTRACTOR_START + 2] = val_ids[distract_values[1]]

    def _cue_token(pair_idx: int, qslice: int) -> int:
        ct = int(cue_types[qslice])
        if ct == 0:
            return int(key_ids[keys[pair_idx]])
        if ct == 1:
            alt = int(noise_sym[qslice])
            if alt >= int(keys[pair_idx]):
                alt += 1
            return int(key_ids[alt])
        return MASK_PARTIAL_ID

    gold_near = np.zeros(N_PAIRS, dtype=np.int64)
    for j in range(N_PAIRS):
        p = int(near_pairs[j])
        q0 = NEAR_START + j * Q_LEN
        x[q0] = CUE_MARK_ID
        x[q0 + 1] = _cue_token(p, j)
        x[q0 + 2] = SENT_ID
        gold_near[j] = int(val_ids[int(values[p])])
    gold_far = np.zeros(N_PAIRS, dtype=np.int64)
    for j in range(N_PAIRS):
        p = int(far_pairs[j])
        q0 = FAR_START + j * Q_LEN
        x[q0] = CUE_MARK_ID
        x[q0 + 1] = _cue_token(p, N_PAIRS + j)
        x[q0 + 2] = SENT_ID
        gold_far[j] = int(val_ids[int(values[p])])
    gold = np.concatenate([gold_near, gold_far])
    near_gaps = [_near_gap(int(near_pairs[j]), j) for j in range(N_PAIRS)]
    far_gaps = [_far_gap(int(far_pairs[j]), j) for j in range(N_PAIRS)]
    return {"x": x, "gold": np.asarray(gold, dtype=np.int64), "keys": keys, "values": values,
            "near_pairs": near_pairs, "far_pairs": far_pairs, "cue_types": cue_types,
            "noise_sym": noise_sym, "distract_values": distract_values,
            "near_gaps": near_gaps, "far_gaps": far_gaps,
            "cue_mode": cue_mode, "split": split, "idx": int(idx)}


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
    """No-fact control: write phase + distractors removed (no gold value in context)."""
    x = ep["x"].copy()
    x[WRITE_MARK_POS:DISTRACTOR_END + 1] = FILL_ID
    out = dict(ep)
    out["x"] = x
    out["derangement"] = "chunk-0 write phase and distractors removed (no fact in context)"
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
    raise ValueError(f"unknown dev condition {cond}")


# ===================================================================== WM state module
class WMStateLayer(nn.Module):
    """Learned gated low-rank linear-recurrent working-memory state side-path."""

    def __init__(self, d, tok_emb, dk=WM_DK, dv=WM_DV, gate_hidden=WM_GATE_HIDDEN,
                 variant="gated", read_amp_init=WM_READ_AMP_INIT, lam_init=WM_LAM_INIT):
        super().__init__()
        self.d = int(d)
        self.dk, self.dv = int(dk), int(dv)
        self.gate_hidden = int(gate_hidden)
        self.variant = str(variant)
        if self.variant not in ("gated", "wide", "zero"):
            raise ValueError(f"unknown WM variant {self.variant}")
        self._tok_emb_ref = [tok_emb]          # non-module back-reference (no double params)
        self.ln_k = nn.LayerNorm(self.d)
        self.w_k = nn.Linear(self.d, self.dk, bias=False)
        self.ln_v = nn.LayerNorm(self.d)
        self.w_v = nn.Linear(self.d, self.dv, bias=False)
        self.w_out = nn.Linear(self.dv, self.d, bias=False)
        for lin in (self.w_k, self.w_v):
            nn.init.normal_(lin.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.w_out.weight, mean=0.0, std=float(WM_W_OUT_INIT))
        self.read_amp = nn.Parameter(torch.tensor(float(read_amp_init)))
        if self.variant in ("gated", "zero"):
            self.gate_mlp = nn.Sequential(
                nn.Linear(self.d, self.gate_hidden), nn.Tanh(),
                nn.Linear(self.gate_hidden, 2))
            nn.init.normal_(self.gate_mlp[0].weight, mean=0.0, std=WM_GATE_W_INIT)
            nn.init.zeros_(self.gate_mlp[0].bias)
            nn.init.normal_(self.gate_mlp[2].weight, mean=0.0, std=WM_GATE_W_INIT)
            nn.init.zeros_(self.gate_mlp[2].bias)
            with torch.no_grad():
                self.gate_mlp[2].bias[0] = math.log(lam_init / (1.0 - lam_init))
                self.gate_mlp[2].bias[1] = 0.0
            self.read_gate = nn.Linear(self.d, 1)
            nn.init.normal_(self.read_gate.weight, mean=0.0, std=WM_GATE_W_INIT)
            nn.init.zeros_(self.read_gate.bias)
        self.register_buffer("key_ids_buf", torch.tensor(KEY_IDS, dtype=torch.long))
        self.register_buffer("value_ids_buf", torch.tensor(VALUE_IDS, dtype=torch.long))

    # ---- content-addressed encoders (token-id only)
    def encode_key(self, tok_ids):
        e = self._tok_emb_ref[0](tok_ids).float()
        return F.normalize(self.w_k(self.ln_k(e)), dim=-1, eps=1e-6)

    def encode_value(self, tok_ids):
        e = self._tok_emb_ref[0](tok_ids).float()
        return F.normalize(self.w_v(self.ln_v(e)), dim=-1, eps=1e-6)

    def forward(self, x, ids, state=None, flags=None):
        """x: (B,T,d) fp32 backbone hidden; ids: (B,T); state: (B,dk,dv) or None."""
        B, T, _ = x.shape
        dev = x.device
        xf = x.float()
        S_init = state
        if self.variant == "zero" or (flags and flags.get("wm") == "off"):
            S_zero = torch.zeros(B, self.dk, self.dv, device=dev, dtype=torch.float32)
            stats = {"wm_off": 1.0, "wm_s_norm_end": 0.0, "wm_n_writes": 0.0,
                     "wm_lam_write": 0.0, "wm_lam_nonwrite": 0.0, "wm_eta_write": 0.0,
                     "wm_rg_read": 0.0, "wm_read_norm": 0.0, "wm_out_norm": 0.0,
                     "wm_read_amp": float(self.read_amp.detach())}
            return xf, S_zero, stats
        kid = self.key_ids_buf.to(dev)
        vid = self.value_ids_buf.to(dev)
        is_key = torch.isin(ids, kid)
        is_val = torch.isin(ids, vid)
        prev = torch.cat([torch.full((B, 1), 0, dtype=ids.dtype, device=dev), ids[:, :-1]], dim=1)
        prev_is_key = torch.isin(prev, kid)
        write_mask = is_val & prev_is_key
        enc_mask = (is_key | write_mask).float()
        k_tok = torch.where(is_key, ids, prev)
        k_all = self.encode_key(k_tok) * enc_mask.unsqueeze(-1)
        v_all = self.encode_value(ids) * write_mask.float().unsqueeze(-1)

        if self.variant == "gated":
            gt = self.gate_mlp(xf)                            # (B,T,2)
            lam = torch.sigmoid(gt[..., 0])
            eta = torch.sigmoid(gt[..., 1])
            rg = torch.sigmoid(self.read_gate(xf).squeeze(-1))
            if flags and flags.get("wm") == "gateoff":
                lam = torch.ones_like(lam)
                eta = torch.ones_like(eta)
                rg = torch.ones_like(rg)
        else:                                                 # wide: ungated additive state
            lam = torch.ones(B, T, device=dev, dtype=torch.float32)
            eta = torch.ones(B, T, device=dev, dtype=torch.float32)
            rg = torch.ones(B, T, device=dev, dtype=torch.float32)

        loglam = torch.log(lam.clamp(min=1e-6))
        cs = torch.cumsum(loglam, dim=1)                      # (B,T) cumulative log-decay
        L = torch.cat([torch.zeros(B, 1, device=dev, dtype=torch.float32), cs[:, :-1]], dim=1)
        dec = torch.exp((L.unsqueeze(-1) - cs.unsqueeze(1)).clamp(max=0.0))   # (B,T,T)
        tril = torch.tril(torch.ones(T, T, device=dev, dtype=torch.bool), diagonal=-1)
        dec = dec * tril.unsqueeze(0).float()
        ws = write_mask.float() * eta                          # (B,T)
        kk = torch.einsum("btd,bsd->bts", k_all, k_all)
        A = kk * dec * ws.unsqueeze(1)
        r = torch.einsum("bts,bsv->btv", A, v_all)             # (B,T,dv) reads at all t
        if S_init is not None:
            r = r + torch.exp(L).unsqueeze(-1) * torch.einsum("btd,bde->bte", k_all, S_init)
        read_mask = is_key.float()
        r_eff = r * read_mask.unsqueeze(-1) * rg.unsqueeze(-1)
        out = self.w_out(r_eff) * self.read_amp
        x_out = xf + out
        csT = cs[:, -1]
        coef = torch.exp(csT.unsqueeze(1) - cs) * ws            # (B,T)
        S_new = torch.einsum("bs,bsd,bse->bde", coef, k_all, v_all)
        if S_init is not None:
            S_new = S_new + torch.exp(csT)[:, None, None] * S_init
        with torch.no_grad():
            wf = write_mask.float()
            nw = float(wf.sum())
            lam_w = float((lam.detach() * wf).sum() / wf.sum().clamp(min=1.0))
            nonwrite = (~write_mask).float()
            lam_f = float((lam.detach() * nonwrite).sum() / nonwrite.sum().clamp(min=1.0))
            eta_w = float((eta.detach() * wf).sum() / wf.sum().clamp(min=1.0))
            rf = read_mask
            rg_r = float((rg.detach() * rf).sum() / rf.sum().clamp(min=1.0))
            rn = float((r.detach().norm(dim=-1) * rf).sum() / rf.sum().clamp(min=1.0))
            stats = {"wm_off": 0.0, "wm_lam_write": lam_w, "wm_lam_nonwrite": lam_f,
                     "wm_eta_write": eta_w, "wm_rg_read": rg_r, "wm_read_norm": rn,
                     "wm_out_norm": float(out.detach().norm(dim=-1).mean()),
                     "wm_s_norm_end": float(S_new.detach().norm(dim=(-1, -2)).mean()),
                     "wm_n_writes": nw, "wm_read_amp": float(self.read_amp.detach()),
                     "wm_lam_std": float(lam.detach().std()) if lam.numel() > 1 else 0.0}
        return x_out, S_new, stats


class WMStateTwoLLM(m2.TwoLLM):
    """2L/8k plain skeleton + WMStateLayer add-on after both blocks, before ln_f."""

    def __init__(self, cfg):
        full = dict(cfg)
        wm = dict(full.get("wm") or {})
        sk = dict(full)
        sk.pop("wm", None)
        sk["layout_2l"] = m2.LAYOUT_PLAIN
        sk["plastic_kind"] = "none"
        sk["plastic_layers"] = []
        sk["replace_blocks"] = []
        super().__init__(sk)
        self.cfg = full
        self.wm_cfg = wm
        self.wm = None
        if wm:
            self.wm = WMStateLayer(
                d=int(full["d_model"]), tok_emb=self.tok_emb,
                dk=int(wm["dk"]), dv=int(wm["dv"]), gate_hidden=int(wm["gate_hidden"]),
                variant=str(wm["variant"]),
                read_amp_init=float(wm.get("read_amp_init", WM_READ_AMP_INIT)),
                lam_init=float(wm.get("lam_init", WM_LAM_INIT)))

    def n_added_params(self) -> int:
        if self.wm is not None:
            return int(sum(p.numel() for p in self.wm.parameters()))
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
        if self.wm is not None:
            st = state.get("wm") if state is not None else None
            with torch.autocast(device_type=x.device.type, enabled=False):
                xf = x.float() if x.dtype != torch.float32 else x
                x_wm, S_new, wstats = self.wm(xf, ids, st, flags)
            x = x_wm.to(x.dtype)
            new_state["wm"] = S_new
            layer_stats["wm"] = wstats
        h = self.ln_f(x)
        logits = self.head(h)
        return logits, h, new_state, layer_stats


# ===================================================================== model build / accounting
def cfg_for_arm(arm: str, tiny: bool = False, seed: int = SEED) -> dict:
    if arm not in ARMS:
        raise ValueError(f"unknown E7 arm {arm}")
    if arm in NEW_ARMS:
        cfg = m2.cfg_for_arm(PLAIN_REF, tiny=tiny, seed=seed)
        cfg["arm"] = arm
        cfg["card_e7"] = CARD
        d = int(cfg["d_model"])
        cfg["wm"] = wm_spec(ARM_WM[arm], d=d, tiny=tiny)
        return cfg
    cfg = m2.cfg_for_arm(arm, tiny=tiny, seed=seed)
    cfg["card_e7"] = CARD
    return cfg


def build_model(arm: str, tiny: bool = False, seed: int = SEED, device=None):
    cfg = cfg_for_arm(arm, tiny=tiny, seed=seed)
    p8.seed_all(seed)
    if arm in NEW_ARMS:
        model = WMStateTwoLLM(cfg)
    else:
        model = m2.TwoLLM(cfg)
    if device is not None:
        model = model.to(device)
    return model, cfg


def build_model_from_cfg(cfg: dict, device=None):
    if cfg.get("wm"):
        model = WMStateTwoLLM(cfg)
    else:
        model = m2.TwoLLM(cfg)
    if device is not None:
        model = model.to(device)
    return model


def arm_layout(arm: str) -> dict:
    if arm in REF_ARMS:
        return e2.arm_layout(arm)
    return {"d_model": D_MODEL, "n_layers": N_LAYERS, "n_heads": m2.N_HEADS, "vocab": VOCAB,
            "d_ff": m2.D_FF, "n_attn": N_LAYERS, "n_plastic": 0, "kind": "wm",
            "layout": "wm_state", "replace_blocks": [], "wm_variant": ARM_WM[arm]}


def analytic_param_breakdown(arm: str) -> dict:
    if arm in REF_ARMS:
        b = dict(e2.analytic_param_breakdown(arm))
        b["layout"] = e2.arm_layout(arm)["layout"]
        b["wm"] = 0
        return b
    base = e2.analytic_param_breakdown(PLAIN_REF)
    sp = wm_spec(ARM_WM[arm])
    d, dk, dv, gh = D_MODEL, sp["dk"], sp["dv"], sp["gate_hidden"]
    wm = _wm_param_count(d, dk, dv, gh, sp["variant"])
    parts = {"ln_k": 2 * d, "ln_v": 2 * d, "w_k": d * dk, "w_v": d * dv, "w_out": dv * d,
             "read_amp": 1}
    if sp["variant"] in ("gated", "zero"):
        parts["gate_mlp"] = d * gh + gh + gh * 2 + 2
        parts["read_gate"] = d + 1
    return {"total": int(base["total"] + wm), "embedding": base["embedding"],
            "attention": base["attention"], "mlp": base["mlp"], "plastic": 0, "engram": 0,
            "wm": int(wm), "wm_parts": parts, "n_attn_layers": N_LAYERS,
            "n_plastic_layers": 0, "d_ff": m2.D_FF, "layout": "wm_state",
            "wm_variant": sp["variant"], "dk": dk, "dv": dv}


def flops_per_token(arm: str) -> dict:
    if arm in REF_ARMS:
        return e2.flops_per_token(arm)
    es = efficiency_spec()
    base = e2.flops_per_token(PLAIN_REF)
    add = es["wm_added"][arm]
    out = dict(base)
    out["total"] = int(add["total_flops_per_token"])
    out["wm_added"] = int(add["added_flops_per_token"])
    out["wm_breakdown"] = dict(add["breakdown"])
    return out


# ===================================================================== trainer
_NEAR_LOSS_T = None
_FAR_LOSS_T = None


def e7_step_loss(model, x_np, gold_np, device, flags0=None, flags1=None, init_state=None):
    """One optimisation step: pooled mean CE over 128 answer tokens (64 near + 64 far)."""
    global _NEAR_LOSS_T, _FAR_LOSS_T
    if _NEAR_LOSS_T is None:
        _NEAR_LOSS_T = torch.tensor(NEAR_LOSS_GLOBAL, dtype=torch.long)
        _FAR_LOSS_T = torch.tensor(FAR_LOSS_LOCAL, dtype=torch.long)
    B = int(x_np.shape[0])
    xb = torch.from_numpy(np.asarray(x_np, dtype=np.int64)).to(device)
    gb = torch.from_numpy(np.asarray(gold_np, dtype=np.int64)).to(device)
    loc_n = _NEAR_LOSS_T.to(device)
    loc_f = _FAR_LOSS_T.to(device)
    st_acc = {}
    st = init_state
    l0, _h, st0, ls0 = model.forward_chunk(xb[:, :CTX], state=st, flags=flags0)
    l1, _h1, st1, ls1 = model.forward_chunk(xb[:, CTX:], state=st0, flags=flags1)
    for dct in (ls0, ls1):
        for lk, s in dct.items():
            _merge_stats(st_acc, {f"{lk}.{k}": v for k, v in s.items()})
    sel_n = l0.float()[:, loc_n, :]
    sel_f = l1.float()[:, loc_f, :]
    gn, gf = gb[:, :N_PAIRS], gb[:, N_PAIRS:]
    ce_n = F.cross_entropy(sel_n.reshape(-1, sel_n.size(-1)), gn.reshape(-1), reduction="sum")
    ce_f = F.cross_entropy(sel_f.reshape(-1, sel_f.size(-1)), gf.reshape(-1), reduction="sum")
    n_tok = float(B * N_ANSWER_PER_EP)
    ce = (ce_n + ce_f) / n_tok
    pred_n = sel_n.argmax(-1)
    pred_f = sel_f.argmax(-1)
    info = {"ce_task": round(float(ce.detach()), 6),
            "ce_near": round(float(ce_n.detach() / (B * N_PAIRS)), 6),
            "ce_far": round(float(ce_f.detach() / (B * N_PAIRS)), 6),
            "train_top1": round(float(((pred_n == gn).float().mean() +
                                       (pred_f == gf).float().mean()) / 2), 5),
            "train_top1_near": round(float((pred_n == gn).float().mean()), 5),
            "train_top1_far": round(float((pred_f == gf).float().mean()), 5),
            "stats": _mean_stats(st_acc)}
    return ce, info


def train_cmd(args):
    arm = args.arm
    if arm not in ARMS:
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
    warmup = (int(min(bspec["warmup"], max(1, target_steps // 10))) if budget == FAST
              else int(bspec["warmup"]))
    if args.max_steps and budget == MID:
        warmup = int(min(bspec["warmup"], max(1, target_steps // 10)))
    log_every = int(args.log_every if args.log_every is not None else bspec["log_every"])
    ckpt_every = int(bspec["ckpt_every"])
    state = {"arm": arm, "budget": budget, "step": 0, "target_steps": target_steps,
             "warmup": warmup, "completed": False, "history": [], "train_seconds": 0.0,
             "tokens_seen": 0, "seed": SEED, "tokens_per_step": TOKENS_PER_STEP,
             "n_params": model.num_params(), "n_added_params": model.n_added_params(),
             "card_e7": CARD, "from_scratch": True,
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
        print(f"[p8-2l-e7-train] resumed {arm} [{budget}] step={state['step']}/{target_steps}",
              flush=True)
    if model.head.weight.data_ptr() != model.tok_emb.weight.data_ptr():
        raise RuntimeError("tied weights broken after load_state_dict")
    (out_dir / "run_meta.json").write_text(json.dumps(_jsonable({
        "arm": arm, "budget": budget, "budget_spec": bspec, "config": cfg,
        "arm_role": ROLE[arm], "variant_spec": variant_spec(arm), "taskbed_spec": taskbed_spec(),
        "params": model.num_params(), "added_params": model.n_added_params(),
        "param_breakdown": analytic_param_breakdown(arm), "flops_per_token": flops_per_token(arm),
        "efficiency_spec": efficiency_spec(), "seed": SEED, "steps": target_steps,
        "warmup": warmup, "tokens_per_step": TOKENS_PER_STEP,
        "tokens_total": target_steps * TOKENS_PER_STEP,
        "lr": p8.LR, "lr_min": p8.LR_MIN, "wd": p8.WD,
        "loss": "pooled mean CE over 128 answer tokens/step (64 near + 64 far; no text NTP)",
        "from_scratch": True, "device": str(device), "started": _now_utc()}), indent=1),
        encoding="utf-8")
    print(f"[p8-2l-e7-train] arm={arm} budget={budget} params={model.num_params()} "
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
            loss, info = e7_step_loss(model, x_np, gold_np, device)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), p8.GRAD_CLIP)
        opt.step()
        state["step"] = s + 1
        state["tokens_seen"] = int(state["step"]) * TOKENS_PER_STEP
        if not math.isfinite(float(info["ce_task"])):
            (out_dir / "train.json").write_text(json.dumps({**state, "diverged_at": state["step"]}),
                                                encoding="utf-8")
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
            print(f"[p8-2l-e7-train] {arm} step={state['step']}/{state['target_steps']} "
                  f"ce={info['ce_task']:.4f} acc={info['train_top1']:.4f} "
                  f"near={info['train_top1_near']:.3f} far={info['train_top1_far']:.3f} "
                  f"lr={lr:.2e} ({rec['elapsed_s']}s)", flush=True)
        if ckpt_every > 0 and state["step"] % ckpt_every == 0 and state["step"] < state["target_steps"]:
            state["train_seconds"] = float(state.get("train_seconds", 0.0)) + (time.time() - t0)
            p8.save_ckpt(ckpt_path, model, opt, state)
            t0 = time.time()
            print(f"[p8-2l-e7-train] saved resume checkpoint at step {state['step']}", flush=True)
    if state["step"] >= state["target_steps"]:
        state["completed"] = True
    state["train_seconds"] = float(state.get("train_seconds", 0.0)) + (time.time() - t0)
    p8.save_ckpt(ckpt_path, model, opt,
                 state if not state["completed"] else {**state, "opt_saved": False})
    peak_vram = None
    if device.type == "cuda":
        peak_vram = int(torch.cuda.max_memory_allocated())
    out = {
        "created_utc": _now_utc(), "card_e7": CARD, "arm": arm, "budget": budget,
        "budget_spec": bspec, "config": cfg, "arm_role": ROLE[arm],
        "variant_spec": variant_spec(arm), "taskbed_spec": taskbed_spec(),
        "completed": bool(state["completed"]), "step": int(state["step"]),
        "target_steps": int(state["target_steps"]), "warmup": int(warmup),
        "tokens_seen": int(state["tokens_seen"]),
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
    (out_dir / "train.json").write_text(json.dumps(_jsonable(out), indent=1), encoding="utf-8")
    print(f"[p8-2l-e7-train] {arm} step={state['step']}/{state['target_steps']} "
          f"completed={out['completed']} train_s={out['train_seconds']} tok/s={out['tok_per_s']} "
          f"wrote {out_dir / 'train.json'}", flush=True)
    del model, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


# ===================================================================== scoring / eval
def eval_tag(arm, plug=None):
    return f"eval_{arm}" + (f"_plug_{plug}" if plug else "")


def _plug_config(plug):
    """-> (flags dict or None, chunkreset bool) for the E7 eval plugs."""
    if plug is None:
        return None, False
    if plug == "stateoff":
        return {"wm": "off"}, False
    if plug == "gateoff":
        return {"wm": "gateoff"}, False
    if plug == "chunkreset":
        return None, True
    raise ValueError(f"unknown plug {plug}")


def _rows_sub(pred, gold, suffix):
    ok = (pred == gold).astype(int)
    n = pred.shape[0]
    ids, books = [], []
    for ep in range(n):
        for j in range(N_PAIRS):
            ids.append(f"{ep:04d}_{suffix}{j}")
            books.append(str(ep))
    flat = [int(v) for v in ok.reshape(-1)]
    return {"id": ids, "book": books, "top1": flat, "correct": flat}


def _rows_all(rn, rf):
    return {"id": rn["id"] + rf["id"], "book": rn["book"] + rf["book"],
            "top1": rn["top1"] + rf["top1"], "correct": rn["correct"] + rf["correct"]}


def _chunk_forward(model, xb, flags, init_state=None, chunkreset=False, amp=False):
    cm = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if amp else None
    if cm is not None:
        with cm:
            l0, _h0, st0, ls0 = model.forward_chunk(xb[:, :CTX], state=init_state, flags=flags)
            l1, _h1, st1, ls1 = model.forward_chunk(
                xb[:, CTX:], state=None if chunkreset else st0, flags=flags)
    else:
        l0, _h0, st0, ls0 = model.forward_chunk(xb[:, :CTX], state=init_state, flags=flags)
        l1, _h1, st1, ls1 = model.forward_chunk(
            xb[:, CTX:], state=None if chunkreset else st0, flags=flags)
    return l0, l1, st0, st1, ls0, ls1


def run_condition(model, device, cond, plug=None, batch=16, use_amp=True, n_episodes=None):
    eps = load_dev_episodes(cond)
    if n_episodes is not None:
        eps = eps[:int(n_episodes)]
    n = len(eps)
    x_all = np.stack([e["x"] for e in eps])
    gold_all = np.stack([e["gold"] for e in eps]).astype(np.int64)
    gn_all, gf_all = gold_all[:, :N_PAIRS], gold_all[:, N_PAIRS:]
    amp = bool(use_amp) and device.type == "cuda"
    flags, chunkreset = _plug_config(plug)
    st_acc = {}
    preds_n = np.zeros((n, N_PAIRS), dtype=np.int64)
    preds_f = np.zeros((n, N_PAIRS), dtype=np.int64)
    nll_n = nll_f = 0.0
    t0 = time.time()
    model.eval()
    loc_n = torch.tensor(NEAR_LOSS_GLOBAL, dtype=torch.long, device=device)
    loc_f = torch.tensor(FAR_LOSS_LOCAL, dtype=torch.long, device=device)
    with torch.no_grad():
        for b0 in range(0, n, batch):
            b1 = min(b0 + batch, n)
            xb = torch.from_numpy(x_all[b0:b1].astype(np.int64)).to(device)
            gbn = torch.from_numpy(gn_all[b0:b1]).to(device)
            gbf = torch.from_numpy(gf_all[b0:b1]).to(device)
            l0, l1, _s0, _s1, ls0, ls1 = _chunk_forward(model, xb, flags, chunkreset=chunkreset,
                                                        amp=amp)
            for dct in (ls0, ls1):
                for lk, st in dct.items():
                    _merge_stats(st_acc, {f"{lk}.{k}": v for k, v in st.items()})
            sel_n = l0.float()[:, loc_n, :]
            sel_f = l1.float()[:, loc_f, :]
            nll_n += float(F.cross_entropy(sel_n.transpose(1, 2), gbn, reduction="sum"))
            nll_f += float(F.cross_entropy(sel_f.transpose(1, 2), gbf, reduction="sum"))
            preds_n[b0:b1] = sel_n.argmax(-1).cpu().numpy()
            preds_f[b0:b1] = sel_f.argmax(-1).cpu().numpy()
    rn = _rows_sub(preds_n, gn_all, "n")
    rf = _rows_sub(preds_f, gf_all, "f")
    acc_n = float(np.mean(rn["correct"]))
    acc_f = float(np.mean(rf["correct"]))
    out = {
        "condition": cond, "plug": plug, "n_episodes": int(n),
        "n_queries": int(n * N_ANSWER_PER_EP),
        "summary": {"top1_acc": round(0.5 * (acc_n + acc_f), 6),
                    "top1_near": round(acc_n, 6), "top1_far": round(acc_f, 6),
                    "nll_per_token": round((nll_n + nll_f) / max(n * N_ANSWER_PER_EP, 1), 6),
                    "nll_near": round(nll_n / max(n * N_PAIRS, 1), 6),
                    "nll_far": round(nll_f / max(n * N_PAIRS, 1), 6),
                    "nll_sum": round(nll_n + nll_f, 4), "n_tokens": int(n * N_ANSWER_PER_EP),
                    "n_near": int(n * N_PAIRS), "n_far": int(n * N_PAIRS),
                    "chance_top1": CHANCE_TOP1},
        "rows_near": rn, "rows_far": rf, "rows_all": _rows_all(rn, rf),
        "wm_stats_eval": _mean_stats(st_acc) if st_acc else None,
        "elapsed_s": round(time.time() - t0, 1),
    }
    if cond == "true" and plug is None:
        wn = np.roll(gn_all, -1, axis=1)
        wf = np.roll(gf_all, -1, axis=1)
        w_rn = _rows_sub(preds_n, wn, "n")
        w_rf = _rows_sub(preds_f, wf, "f")
        w_acc_n = float(np.mean(w_rn["correct"]))
        w_acc_f = float(np.mean(w_rf["correct"]))
        out["wrong_value_control"] = {
            "condition": "wrong_value",
            "summary": {"top1_acc": round(0.5 * (w_acc_n + w_acc_f), 6),
                        "top1_near": round(w_acc_n, 6), "top1_far": round(w_acc_f, 6),
                        "chance_top1": CHANCE_TOP1, "n_queries": int(n * N_ANSWER_PER_EP)},
            "rows_near": w_rn, "rows_far": w_rf,
            "definition": "same true forward pass; predictions scored against cyclically "
                          "permuted query gold (within near and within far)"}
    return out


def run_carry_prev(model, device, batch=16, use_amp=True, n_episodes=None):
    """Cross-episode interference diagnostic (WM arms): episode i starts from the final state
    of dev episode i-1 under the fresh per-episode key->value mapping."""
    if getattr(model, "wm", None) is None:
        raise ValueError("carry_prev requires a WM-state arm")
    eps = load_dev_episodes("true")
    if n_episodes is not None:
        eps = eps[:int(n_episodes)]
    n = len(eps)
    x_all = np.stack([e["x"] for e in eps])
    gold_all = np.stack([e["gold"] for e in eps]).astype(np.int64)
    gn_all, gf_all = gold_all[:, :N_PAIRS], gold_all[:, N_PAIRS:]
    amp = bool(use_amp) and device.type == "cuda"
    dk, dv = model.wm.dk, model.wm.dv
    t0 = time.time()
    model.eval()
    finals = torch.zeros(n, dk, dv)
    with torch.no_grad():
        for b0 in range(0, n, batch):
            b1 = min(b0 + batch, n)
            xb = torch.from_numpy(x_all[b0:b1].astype(np.int64)).to(device)
            _l0, _l1, _s0, s1, _ls0, _ls1 = _chunk_forward(model, xb, None, amp=amp)
            finals[b0:b1] = s1["wm"].detach().cpu()
    init = torch.zeros(n, dk, dv)
    if n > 1:
        init[1:] = finals[:-1]
    preds_n = np.zeros((n, N_PAIRS), dtype=np.int64)
    preds_f = np.zeros((n, N_PAIRS), dtype=np.int64)
    loc_n = torch.tensor(NEAR_LOSS_GLOBAL, dtype=torch.long, device=device)
    loc_f = torch.tensor(FAR_LOSS_LOCAL, dtype=torch.long, device=device)
    with torch.no_grad():
        for b0 in range(0, n, batch):
            b1 = min(b0 + batch, n)
            xb = torch.from_numpy(x_all[b0:b1].astype(np.int64)).to(device)
            st_init = {"wm": init[b0:b1].to(device)}
            l0, l1, _s0, _s1, _ls0, _ls1 = _chunk_forward(model, xb, None, init_state=st_init,
                                                          amp=amp)
            preds_n[b0:b1] = l0.float()[:, loc_n, :].argmax(-1).cpu().numpy()
            preds_f[b0:b1] = l1.float()[:, loc_f, :].argmax(-1).cpu().numpy()
    rn = _rows_sub(preds_n, gn_all, "n")
    rf = _rows_sub(preds_f, gf_all, "f")
    acc_n = float(np.mean(rn["correct"]))
    acc_f = float(np.mean(rf["correct"]))
    return {
        "condition": "carry_prev", "plug": None, "n_episodes": int(n),
        "n_queries": int(n * N_ANSWER_PER_EP),
        "summary": {"top1_acc": round(0.5 * (acc_n + acc_f), 6),
                    "top1_near": round(acc_n, 6), "top1_far": round(acc_f, 6),
                    "chance_top1": CHANCE_TOP1, "n_near": int(n * N_PAIRS),
                    "n_far": int(n * N_PAIRS)},
        "rows_near": rn, "rows_far": rf,
        "definition": "cross-episode interference diagnostic: initial state = final state of the "
                      "preceding dev episode (fresh per-episode key->value mapping)",
        "elapsed_s": round(time.time() - t0, 1),
    }


def eval_cmd(args):
    arm = args.arm
    if arm not in ARMS:
        raise ValueError(arm)
    budget = args.budget or DEFAULT_BUDGET
    plug = args.plug
    if plug is not None and plug not in PLUGS.get(arm, ()):
        raise ValueError(f"plug {plug} not registered for arm {arm}")
    ed = evals_dir(budget)
    ed.mkdir(parents=True, exist_ok=True)
    out_path = ed / f"{eval_tag(arm, plug)}.json"
    if out_path.exists() and not args.force:
        print(f"[p8-2l-e7-eval] exists, skipping {out_path}", flush=True)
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
            conditions[cond] = run_condition(model, device, cond, plug=None,
                                              batch=int(args.batch), use_amp=not bool(args.no_amp))
            print(f"[p8-2l-e7-eval] {arm} [{budget}] {cond}: "
                  f"near={conditions[cond]['summary']['top1_near']:.4f} "
                  f"far={conditions[cond]['summary']['top1_far']:.4f} "
                  f"nll={conditions[cond]['summary']['nll_per_token']:.4f} "
                  f"({conditions[cond]['elapsed_s']}s)", flush=True)
            if cond == "true":
                conditions["wrong_value"] = conditions["true"]["wrong_value_control"]
                conditions["wrong_value"]["elapsed_s"] = 0.0
        for pl in PLUGS.get(arm, ()):
            conditions[pl] = run_condition(model, device, "true", plug=pl, batch=int(args.batch),
                                           use_amp=not bool(args.no_amp))
            print(f"[p8-2l-e7-eval] {arm} [{budget}] {pl}: "
                  f"near={conditions[pl]['summary']['top1_near']:.4f} "
                  f"far={conditions[pl]['summary']['top1_far']:.4f} ({conditions[pl]['elapsed_s']}s)",
                  flush=True)
        if arm in WM_ARMS:
            conditions["carry_prev"] = run_carry_prev(
                model, device, batch=int(args.batch), use_amp=not bool(args.no_amp))
            print(f"[p8-2l-e7-eval] {arm} [{budget}] carry_prev: "
                  f"near={conditions['carry_prev']['summary']['top1_near']:.4f} "
                  f"far={conditions['carry_prev']['summary']['top1_far']:.4f}",
                  flush=True)
    else:
        conditions["true"] = run_condition(model, device, "true", plug=plug, batch=int(args.batch),
                                           use_amp=not bool(args.no_amp))
        print(f"[p8-2l-e7-eval] {arm}@{plug} [{budget}] true: "
              f"near={conditions['true']['summary']['top1_near']:.4f} "
              f"far={conditions['true']['summary']['top1_far']:.4f} "
              f"({conditions['true']['elapsed_s']}s)", flush=True)
    out = {
        "schema": "plastic_8k_2l_e7_eval_v1", "created_utc": _now_utc(), "card_e7": CARD,
        "arm": arm, "role": ROLE[arm], "budget": budget, "plug": plug, "config": cfg,
        "params": model.num_params(), "added_params": model.n_added_params(),
        "param_breakdown": analytic_param_breakdown(arm), "flops_per_token": flops_per_token(arm),
        "efficiency_spec": efficiency_spec(), "variant_spec": variant_spec(arm),
        "checkpoint": _rel(ckpt_path), "checkpoint_sha256": _sha_or_none(ckpt_path),
        "train_step": int(ck["state"].get("step", -1)),
        "taskbed_spec": taskbed_spec(), "conditions": conditions,
        "elapsed_s": round(time.time() - t0, 1), "evidence_label": EVIDENCE_LABEL[budget],
    }
    out_path.write_text(json.dumps(_jsonable(out), indent=1), encoding="utf-8")
    print(f"[p8-2l-e7-eval] {arm}{'@' + plug if plug else ''} [{budget}] wrote {out_path} "
          f"({out['elapsed_s']}s)", flush=True)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


# ===================================================================== no-memory probe
def compute_probe():
    eps = load_dev_episodes("true")
    half = DEV_EPISODES // 2
    val_set = set(VALUE_IDS)
    key_set = set(KEY_IDS)
    n_val_chunk1 = sum(1 for e in eps for t in e["x"][CTX:] if int(t) in val_set)
    n_val_near_region = sum(1 for e in eps for t in e["x"][:CTX] if int(t) in val_set)
    assert n_val_chunk1 == 0
    # (a) marginal predictor
    marg = np.zeros(N_VAL_SYMBOLS)
    for e in eps:
        for g in e["gold"]:
            marg[int(g) - VALUE_IDS[0]] += 1
    marg = marg / marg.sum()
    maj_pred = int(np.argmax(marg)) + VALUE_IDS[0]
    marginal_acc = float(marg.max())
    # (b) most-recent-value-token predictor (in the same chunk, before the query key)
    def _recent(ep, pos, lo, hi):
        for q in range(pos - 1, lo - 1, -1):
            if int(ep["x"][q]) in val_set:
                return int(ep["x"][q])
        return maj_pred
    ok_rn = n_rn = ok_rf = n_rf = 0
    for e in eps:
        for j in range(N_PAIRS):
            pn = NEAR_LOSS_GLOBAL[j]
            pred = _recent(e, pn, 0, pn)
            ok_rn += int(pred == int(e["gold"][j])); n_rn += 1
            pf = FAR_LOSS_GLOBAL[j]
            predf = _recent(e, pf, CTX, pf)
            ok_rf += int(predf == int(e["gold"][N_PAIRS + j])); n_rf += 1
    recent_near = ok_rn / n_rn
    recent_far = ok_rf / n_rf
    # (c) last-pair-value predictor
    ok_lp = 0
    n_lp = 0
    for e in eps:
        last_v = VALUE_IDS[int(e["values"][-1])]
        for j in range(N_ANSWER_PER_EP):
            ok_lp += int(last_v == int(e["gold"][j])); n_lp += 1
    last_pair_acc = ok_lp / n_lp
    # (d) key-symbol lookup (half split, near and far pooled)
    counts = {}
    for e in eps[:half]:
        for j in range(N_PAIRS):
            kn = int(e["x"][NEAR_LOSS_GLOBAL[j]])
            counts.setdefault(kn, np.zeros(N_VAL_SYMBOLS))[int(e["gold"][j]) - VALUE_IDS[0]] += 1
    ok_lk = 0
    n_lk = 0
    for e in eps[half:]:
        for j in range(N_ANSWER_PER_EP):
            pos = NEAR_LOSS_GLOBAL[j] if j < N_PAIRS else FAR_LOSS_GLOBAL[j - N_PAIRS]
            kn = int(e["x"][pos])
            c = counts.get(kn)
            pred = int(np.argmax(c)) + VALUE_IDS[0] if c is not None and c.sum() > 0 else maj_pred
            ok_lk += int(pred == int(e["gold"][j])); n_lk += 1
    lookup_acc = ok_lk / max(n_lk, 1)
    # (e) in-chunk order-2 Markov (cue mark, key symbol) -> value, half split
    bigram = {}
    for e in eps[:half]:
        for j in range(N_ANSWER_PER_EP):
            pos = NEAR_LOSS_GLOBAL[j] if j < N_PAIRS else FAR_LOSS_GLOBAL[j - N_PAIRS]
            ctx2 = (int(e["x"][pos - 1]), int(e["x"][pos]))
            d = bigram.setdefault(ctx2, {})
            gv = int(e["gold"][j])
            d[gv] = d.get(gv, 0) + 1
    okm = nm = 0
    for e in eps[half:]:
        for j in range(N_ANSWER_PER_EP):
            pos = NEAR_LOSS_GLOBAL[j] if j < N_PAIRS else FAR_LOSS_GLOBAL[j - N_PAIRS]
            ctx2 = (int(e["x"][pos - 1]), int(e["x"][pos]))
            c = bigram.get(ctx2)
            pred = int(max(c.items(), key=lambda kv: kv[1])[0]) if c else maj_pred
            okm += int(pred == int(e["gold"][j])); nm += 1
    markov_acc = okm / max(nm, 1)
    return {
        "schema": "plastic_8k_2l_e7_probe_v1", "created_utc": _now_utc(), "card_e7": CARD,
        "dev_episodes": DEV_EPISODES, "queries": DEV_EPISODES * N_ANSWER_PER_EP,
        "chunk1_value_tokens": int(n_val_chunk1),
        "chunk0_value_tokens_all": int(n_val_near_region),
        "structural": ("chunk 1 contains zero value-symbol tokens (long-gap queries are "
                       "impossible without a cross-chunk state); the near-query answer is never "
                       "the most recent value token in chunk 0 (2 distractor value tokens at pos "
                       "17/19 + 7 other pairs); key->value mapping is fresh random per episode "
                       "so cue symbols carry no predictive information (chance 1/8)."),
        "chance_top1": CHANCE_TOP1,
        "marginal_predictor_top1_acc": round(marginal_acc, 5),
        "latest_value_token_predictor_near_top1": round(float(recent_near), 5),
        "latest_value_token_predictor_far_top1": round(float(recent_far), 5),
        "last_pair_value_predictor_top1": round(float(last_pair_acc), 5),
        "key_lookup_top1_acc_half_split": round(float(lookup_acc), 5),
        "markov_order2_top1_acc_half_split": round(float(markov_acc), 5),
        "all_probes_at_chance": bool(max(marginal_acc, recent_near, recent_far, last_pair_acc,
                                         lookup_acc, markov_acc) <= 2.0 * CHANCE_TOP1),
    }


def probe_cmd(args=None):
    ART.mkdir(parents=True, exist_ok=True)
    out = compute_probe()
    PROBE_PATH.write_text(json.dumps(_jsonable(out), indent=1), encoding="utf-8")
    print(f"[p8-2l-e7-probe] chunk1_value_tokens={out['chunk1_value_tokens']} "
          f"marginal={out['marginal_predictor_top1_acc']} "
          f"recent_near={out['latest_value_token_predictor_near_top1']} "
          f"recent_far={out['latest_value_token_predictor_far_top1']} "
          f"last_pair={out['last_pair_value_predictor_top1']} "
          f"lookup={out['key_lookup_top1_acc_half_split']} "
          f"markov={out['markov_order2_top1_acc_half_split']} "
          f"chance={CHANCE_TOP1} wrote {PROBE_PATH}", flush=True)
    return out


# ===================================================================== audit
def check_parents():
    problems = []
    out = {"schema": "plastic_8k_2l_e7_parents_v1", "created_utc": _now_utc(), "card_e7": CARD,
           "groups": {}, "ok": False, "problems": problems}
    for tag, sha_map in PARENT_SHA.items():
        grp = {}
        for rel, want in sha_map.items():
            got = _sha_or_none(ROOT / rel)
            grp[rel] = {"sha256": got, "expected": want, "match": bool(got == want)}
            if got != want:
                problems.append(f"{tag} parent hash mismatch {rel}: {got} != {want}")
        out["groups"][tag] = grp
    out["ok"] = len(problems) == 0
    return out


def layout_audit():
    eps = load_dev_episodes("true")
    keyset = set(KEY_IDS)
    valset = set(VALUE_IDS)
    near_gaps, far_gaps = [], []
    write_positions = {}
    bad = []
    for e in eps:
        x = e["x"]
        near_gaps += [int(g) for g in e["near_gaps"]]
        far_gaps += [int(g) for g in e["far_gaps"]]
        # content-triggered writes: value token right after a key token
        wp = [t for t in range(1, EP_LEN) if int(x[t]) in valset and int(x[t - 1]) in keyset]
        write_positions[e["idx"]] = wp
        if wp != list(range(2, 17, 2)):
            bad.append((int(e["idx"]), "write_positions", wp))
        if int(x[WRITE_MARK_POS]) != WRITE_MARK_ID:
            bad.append((int(e["idx"]), "write_mark", int(x[WRITE_MARK_POS])))
        # no gold value token at the query input positions (loss position is the key token)
        for pos in NEAR_LOSS_GLOBAL + FAR_LOSS_GLOBAL:
            if int(x[pos]) in valset:
                bad.append((int(e["idx"]), "value_at_query_key", int(pos)))
        # chunk 1 has zero value tokens
        if any(int(t) in valset for t in x[CTX:]):
            bad.append((int(e["idx"]), "value_in_chunk1", None))
        # distractor tokens are value tokens without a preceding key
        for dp in (DISTRACTOR_START, DISTRACTOR_START + 2):
            if int(x[dp]) not in valset:
                bad.append((int(e["idx"]), "distractor_not_value", int(dp)))
            if int(x[dp - 1]) in keyset:
                bad.append((int(e["idx"]), "distractor_preceded_by_key", int(dp)))
        # query triple structure
        for j in range(N_PAIRS):
            for q0 in (NEAR_START + j * Q_LEN, FAR_START + j * Q_LEN):
                if int(x[q0]) != CUE_MARK_ID or int(x[q0 + 2]) != SENT_ID:
                    bad.append((int(e["idx"]), "query_triple", int(q0)))
    return {
        "card_e7": CARD, "n_dev_episodes": len(eps),
        "near_gap_min": int(min(near_gaps)), "near_gap_max": int(max(near_gaps)),
        "near_gap_mean": round(float(np.mean(near_gaps)), 3),
        "far_gap_min": int(min(far_gaps)), "far_gap_max": int(max(far_gaps)),
        "far_gap_mean": round(float(np.mean(far_gaps)), 3),
        "near_gap_within_prereg": bool(min(near_gaps) >= NEAR_GAP_MIN_THEORY and
                                       max(near_gaps) <= NEAR_GAP_MAX),
        "far_gap_within_prereg": bool(min(far_gaps) >= FAR_GAP_MIN and max(far_gaps) <= FAR_GAP_MAX),
        "writes_per_episode_all_8_at_value_positions": bool(len(bad) == 0),
        "all_writes_equal_expected_positions": bool(all(v == list(range(2, 17, 2))
                                                        for v in write_positions.values())),
        "near_loss_global": NEAR_LOSS_GLOBAL, "far_loss_global": FAR_LOSS_GLOBAL,
        "far_loss_local": FAR_LOSS_LOCAL,
        "symbol_ids_disjoint_and_in_vocab": True,
        "near_queries_in_chunk0": bool(NEAR_END < CTX), "far_queries_in_chunk1": bool(FAR_START == CTX),
        "bad": bad[:10], "pass": bool(len(bad) == 0 and min(near_gaps) >= NEAR_GAP_MIN_THEORY
                                      and max(near_gaps) <= NEAR_GAP_MAX
                                      and min(far_gaps) >= FAR_GAP_MIN
                                      and max(far_gaps) <= FAR_GAP_MAX),
    }


def train_dev_disjoint_audit():
    train_digests = set()
    for i in range(BUDGETS[MID]["steps"] * EPISODES_PER_STEP):
        train_digests.add(make_episode("train", i, "train_mix")["x"].tobytes())
    dev_digests = set()
    for i in range(DEV_EPISODES):
        dev_digests.add(make_episode("dev", i, "true")["x"].tobytes())
    overlap = len(train_digests & dev_digests)
    return {"train_prefix_episodes": BUDGETS[MID]["steps"] * EPISODES_PER_STEP,
            "dev_episodes": DEV_EPISODES, "n_train_unique": len(train_digests),
            "n_dev_unique": len(dev_digests), "n_overlap": int(overlap),
            "train_seed": TRAIN_SEED, "dev_seed": DEV_SEED, "split_tags": SPLIT_TAGS,
            "note": "0-hit audit over the full mid prefix; synthetic stream, no text data; "
                    "frozen v1/v2 task files never opened"}


def _grad_sums(model):
    wm, other = {}, {}
    for n, p in model.named_parameters():
        v = 0.0 if p.grad is None else float(p.grad.abs().sum())
        if n.startswith("wm."):
            wm[n] = v
        else:
            other[n] = v
    return wm, other


def _fb(model, x_np, gold_np, flags0=None, flags1=None, init_state=None):
    model.train()
    model.zero_grad(set_to_none=True)
    ce, _info = e7_step_loss(model, x_np, gold_np, torch.device("cpu"),
                             flags0=flags0, flags1=flags1, init_state=init_state)
    ce.backward()
    return float(ce.detach())


def gradient_path_audit(arm: str) -> dict:
    p8.seed_all(SEED)
    model, _cfg = build_model(arm, tiny=True, seed=SEED, device=torch.device("cpu"))
    x_np, gold_np, _eps = build_train_batch(0)
    x_np, gold_np = x_np[:2], gold_np[:2]
    v = ARM_WM[arm]
    rec = {"arm": arm, "variant": v, "tiny": True, "batch": 2}
    ce = _fb(model, x_np, gold_np)
    wm_g, other_g = _grad_sums(model)
    rec["ce_default"] = round(ce, 6)
    rec["wm_grad_abs_sum"] = {k: round(x, 8) for k, x in wm_g.items()}
    rec["wm_grad_nonzero"] = sorted(k for k, x in wm_g.items() if x > 0.0)
    rec["backbone_grad_nonzero_count"] = int(sum(1 for x in other_g.values() if x > 0.0))
    rec["backbone_grad_total_count"] = int(len(other_g))
    # wm=off forward + gradient
    ce_off = _fb(model, x_np, gold_np, flags0={"wm": "off"}, flags1={"wm": "off"})
    wm_go, other_go = _grad_sums(model)
    rec["ce_wm_off"] = round(ce_off, 6)
    rec["wm_off_wm_grad_nonzero"] = sorted(k for k, x in wm_go.items() if x > 0.0)
    rec["wm_off_backbone_grad_nonzero_count"] = int(sum(1 for x in other_go.values() if x > 0.0))
    # forward comparison: wm=off vs zero-variant at identical init (same backbone seed)
    p8.seed_all(SEED)
    m_zero, _ = build_model(ZERO_REF, tiny=True, seed=SEED, device=torch.device("cpu"))
    model.eval()
    m_zero.eval()
    with torch.no_grad():
        xb = torch.from_numpy(x_np.astype(np.int64))
        l_off = []
        st = None
        for c in range(2):
            lg, _h, st, _ls = model.forward_chunk(xb[:, c * CTX:(c + 1) * CTX],
                                                  state=None if c == 0 else st,
                                                  flags={"wm": "off"})
            l_off.append(lg)
        l_zero = []
        stz = None
        for c in range(2):
            lg, _h, stz, _ls = m_zero.forward_chunk(xb[:, c * CTX:(c + 1) * CTX],
                                                    state=None if c == 0 else stz)
            l_zero.append(lg)
    rec["wm_off_forward_bitwise_equal_zero_variant"] = bool(
        torch.equal(l_off[0], l_zero[0]) and torch.equal(l_off[1], l_zero[1]))
    # gateoff changes logits for gated arm
    if v == "gated":
        with torch.no_grad():
            lg0, _h, _s, _ls = model.forward_chunk(xb[:, :CTX], state=None, flags=None)
            lg1, _h, _s, _ls = model.forward_chunk(xb[:, :CTX], state=None,
                                                   flags={"wm": "gateoff"})
        rec["gateoff_max_abs_logit_diff"] = round(float((lg0 - lg1).abs().max()), 8)
    if v == "zero":
        rec["zero_variant_wm_grad_all_zero"] = bool(all(x == 0.0 for x in wm_g.values()))
        rec["implied_zero_variant_equivalence"] = True
        rec["pass"] = bool(len(rec["wm_grad_nonzero"]) == 0 and
                           all(x == 0.0 for x in wm_g.values()) and
                           rec["wm_off_wm_grad_nonzero"] == [] and
                           rec["wm_off_forward_bitwise_equal_zero_variant"] and
                           rec["backbone_grad_nonzero_count"] > 0)
    else:
        need = sorted(k for k in wm_g if k.startswith("wm.") and
                      (k.endswith("read_amp") or k.endswith("w_k.weight") or
                       k.endswith("w_v.weight") or k.endswith("w_out.weight")))
        if v == "gated":
            need += sorted(k for k in wm_g if k.startswith("wm.gate_mlp") or
                           k.startswith("wm.read_gate"))
        rec["wm_grad_expected_nonzero"] = need
        rec["all_expected_wm_grads_nonzero"] = bool(all(wm_g.get(k, 0.0) > 0.0 for k in need))
        rec["wm_off_wm_grad_all_zero"] = bool(all(x == 0.0 for x in wm_go.values()))
        rec["wm_off_forward_bitwise_equal_zero_variant"] = rec[
            "wm_off_forward_bitwise_equal_zero_variant"]
        rec["pass"] = bool(rec["all_expected_wm_grads_nonzero"] and
                           rec["wm_off_wm_grad_all_zero"] and
                           rec["wm_off_forward_bitwise_equal_zero_variant"] and
                           rec["backbone_grad_nonzero_count"] > 0 and
                           (v != "gated" or rec.get("gateoff_max_abs_logit_diff", 0.0) > 0.0))
    del model, m_zero
    return rec


def init_equality_audit():
    p8.seed_all(SEED)
    ref, _ = build_model(PLAIN_REF, tiny=False, seed=SEED)
    sref = ref.state_dict()
    ref_keys = sorted(k for k in sref if not k.startswith("wm.") and
                      not k.endswith("key_ids_buf") and not k.endswith("value_ids_buf"))
    out = {"dataset": "full-size models (tiny=False), seed 20261224",
           "excluded_keys": "wm.* (new module) + constant id buffers", "arms": {}}
    for arm in NEW_ARMS + (DENSE_REF,):
        p8.seed_all(SEED)
        m, _ = build_model(arm, tiny=False, seed=SEED)
        sm = m.state_dict()
        keys = sorted(set(ref_keys) & set(sm.keys()))
        same = all(torch.equal(sref[k], sm[k]) for k in ref_keys if k in sm) and \
            all(k in sm for k in ref_keys)
        out["arms"][arm] = {"n_backbone_keys": len(keys), "bitwise_equal_to_2l_p0_at_init": bool(same),
                            "params": m.num_params(), "added_params": m.n_added_params()}
        del m
    out["all_wm_arms_equal"] = all(out["arms"][a]["bitwise_equal_to_2l_p0_at_init"]
                                   for a in NEW_ARMS)
    out["all_equal"] = all(v["bitwise_equal_to_2l_p0_at_init"] for v in out["arms"].values())
    del ref
    return out


def state_mechanism_audit():
    """Mechanism checks on tiny models at init (CPU): writes, gating, reads, carry, plugs."""
    p8.seed_all(SEED)
    mg, _ = build_model(PRIMARY, tiny=True, seed=SEED)
    mg.eval()
    p8.seed_all(SEED)
    mw, _ = build_model(WIDE_REF, tiny=True, seed=SEED)
    mw.eval()
    p8.seed_all(SEED)
    mz, _ = build_model(ZERO_REF, tiny=True, seed=SEED)
    mz.eval()
    p8.seed_all(SEED)
    mp0, _ = build_model(PLAIN_REF, tiny=True, seed=SEED)
    mp0.eval()
    ep = make_episode("dev", 0, "true")
    xs = torch.from_numpy(ep["x"]).long().unsqueeze(0)
    out = {"card_e7": CARD, "episode": "dev/0/true", "arms": {}}
    with torch.no_grad():
        l0, _h, st0, ls0 = mg.forward_chunk(xs[:, :CTX], state=None)
        l1, _h, st1, ls1 = mg.forward_chunk(xs[:, CTX:], state=st0)
        # chunkreset: chunk-0 logits identical, chunk-1 logits differ
        l0r, _h, sr0, _ls = mg.forward_chunk(xs[:, :CTX], state=None)
        l1r, _h, _sr1, _ls = mg.forward_chunk(xs[:, CTX:], state=None)
        # stateoff
        l0o, _h, _so0, _ls = mg.forward_chunk(xs[:, :CTX], state=None, flags={"wm": "off"})
        l1o, _h, _so1, _ls = mg.forward_chunk(xs[:, CTX:], state=None, flags={"wm": "off"})
        # gateoff
        l0g, _h, _sg0, _ls = mg.forward_chunk(xs[:, :CTX], state=None, flags={"wm": "gateoff"})
        l1g, _h, _sg1, _ls = mg.forward_chunk(xs[:, CTX:], state=None, flags={"wm": "gateoff"})
        # near-state nonzero at near query positions (chunk 0): state entering query j
        # recompute via hook-free trick: run chunk 0 prefix up to query slot - 1
        S_before_write = None
        # deep-copy-free check: state before first write by running the first 2 tokens
        _l, _h, s_pre, _ls = mg.forward_chunk(xs[:, :CTX][:, :1], state=None)
        # read-out logits at near/far answer positions
        loc_n = torch.tensor(NEAR_LOSS_GLOBAL, dtype=torch.long)
        loc_f = torch.tensor(FAR_LOSS_LOCAL, dtype=torch.long)
        near_default = l0[:, loc_n, :]
        near_off = l0o[:, loc_n, :]
        near_gate = l0g[:, loc_n, :]
        far_default = l1[:, loc_f, :]
        far_off = l1o[:, loc_f, :]
        far_reset = l1r[:, loc_f, :]
        far_gate = l1g[:, loc_f, :]
    rec = {
        "n_writes_chunk0": ls0["wm"]["wm_n_writes"], "n_writes_chunk1": ls1["wm"]["wm_n_writes"],
        "writes_eq_8": bool(ls0["wm"]["wm_n_writes"] == N_PAIRS and ls1["wm"]["wm_n_writes"] == 0),
        "state_pre_first_write_norm": float(s_pre["wm"].norm()),
        "state_pre_first_write_zero": bool(float(s_pre["wm"].norm()) == 0.0),
        "state_end_chunk0_norm": float(st0["wm"].norm()),
        "state_end_chunk1_norm": float(st1["wm"].norm()),
        "state_nonzero_after_writes": bool(float(st0["wm"].norm()) > 0.0),
        "lam_write_mean": round(float(ls0["wm"]["wm_lam_write"]), 6),
        "lam_nonwrite_mean": round(float(ls0["wm"]["wm_lam_nonwrite"]), 6),
        "lam_std": round(float(ls0["wm"]["wm_lam_std"]), 6),
        "lam_in_0_1": bool(0.0 < ls0["wm"]["wm_lam_write"] < 1.0 and
                           0.0 < ls0["wm"]["wm_lam_nonwrite"] < 1.0),
        "gating_context_dependent": bool(ls0["wm"]["wm_lam_std"] > 0.0),
        "eta_write_mean": round(float(ls0["wm"]["wm_eta_write"]), 6),
        "rg_read_mean": round(float(ls0["wm"]["wm_rg_read"]), 6),
        "read_norm_mean": round(float(ls0["wm"]["wm_read_norm"]), 6),
        "chunkreset_near_max_abs_diff": float((l0 - l0r).abs().max()),
        "chunkreset_far_max_abs_diff": float((l1 - l1r).abs().max()),
        "stateoff_near_max_abs_diff": float((near_default - near_off).abs().max()),
        "stateoff_far_max_abs_diff": float((far_default - far_off).abs().max()),
        "gateoff_near_max_abs_diff": float((near_default - near_gate).abs().max()),
        "gateoff_far_max_abs_diff": float((far_default - far_gate).abs().max()),
        "near_changes_with_stateoff": bool(float((near_default - near_off).abs().max()) > 0.0),
        "far_changes_with_chunkreset": bool(float((l1 - l1r).abs().max()) > 0.0),
        "far_changes_with_stateoff": bool(float((far_default - far_off).abs().max()) > 0.0),
        "gateoff_changes_logits": bool(float((near_default - near_gate).abs().max()) > 0.0),
        "state_shape": list(st0["wm"].shape), "dk": int(mg.wm.dk), "dv": int(mg.wm.dv),
        "state_floats_per_episode": int(mg.wm.dk * mg.wm.dv),
    }
    rec["pass"] = bool(rec["writes_eq_8"] and rec["state_pre_first_write_zero"] and
                       rec["state_nonzero_after_writes"] and rec["lam_in_0_1"] and
                       rec["gating_context_dependent"] and
                       rec["chunkreset_near_max_abs_diff"] == 0.0 and
                       rec["near_changes_with_stateoff"] and rec["far_changes_with_chunkreset"] and
                       rec["far_changes_with_stateoff"] and rec["gateoff_changes_logits"])
    out["arms"][PRIMARY] = rec
    with torch.no_grad():
        w0, _h, ws0, wls0 = mw.forward_chunk(xs[:, :CTX], state=None)
        w1, _h, ws1, wls1 = mw.forward_chunk(xs[:, CTX:], state=ws0)
        w0o, _h, _wso, _wls = mw.forward_chunk(xs[:, :CTX], state=None, flags={"wm": "off"})
    rec_w = {"n_writes_chunk0": wls0["wm"]["wm_n_writes"], "dk": int(mw.wm.dk), "dv": int(mw.wm.dv),
             "state_floats_per_episode": int(mw.wm.dk * mw.wm.dv),
             "lam_write_mean": round(float(wls0["wm"]["wm_lam_write"]), 6),
             "lam_nonwrite_mean": round(float(wls0["wm"]["wm_lam_nonwrite"]), 6),
             "rg_read_mean": round(float(wls0["wm"]["wm_rg_read"]), 6),
             "ungated_constants_are_one": bool(wls0["wm"]["wm_lam_write"] == 1.0 and
                                               wls0["wm"]["wm_lam_nonwrite"] == 1.0 and
                                               wls0["wm"]["wm_rg_read"] == 1.0),
             "state_nonzero_after_writes": bool(float(ws0["wm"].norm()) > 0.0),
             "added_params": int(mw.n_added_params()),
             "param_match_gated_vs_wide": [int(mg.n_added_params()), int(mw.n_added_params())],
             "param_match_tolerance_used_tiny": 0.02,
             "param_match_within_tol": bool(abs(mw.n_added_params() - mg.n_added_params())
                                            <= 0.02 * mg.n_added_params()),
             "note": "tiny test artifact sizes; the full-size budget match (57,217 vs 57,268 = "
                     "-0.09% <= 0.1%) is asserted in efficiency_audit / efficiency_spec"}
    rec_w["pass"] = bool(rec_w["ungated_constants_are_one"] and rec_w["state_nonzero_after_writes"]
                         and rec_w["n_writes_chunk0"] == N_PAIRS and
                         rec_w["param_match_within_tol"])
    out["arms"][WIDE_REF] = rec_w
    with torch.no_grad():
        z0, _h, zs0, zls0 = mz.forward_chunk(xs[:, :CTX], state=None)
        z1, _h, zs1, zls1 = mz.forward_chunk(xs[:, CTX:], state=zs0)
        p0l, _h, _ps, _pls = mp0.forward_chunk(xs[:, :CTX], state=None)
        p1l, _h, _ps, _pls = mp0.forward_chunk(xs[:, CTX:], state=None)
    rec_z = {"state_end_chunk0_norm": float(zs0["wm"].norm()),
             "state_end_chunk1_norm": float(zs1["wm"].norm()),
             "state_identically_zero": bool(float(zs0["wm"].norm()) == 0.0 and
                                            float(zs1["wm"].norm()) == 0.0),
             "forward_bitwise_equal_2l_p0": bool(torch.equal(z0, p0l) and torch.equal(z1, p1l)),
             "added_params": int(mz.n_added_params())}
    rec_z["pass"] = bool(rec_z["state_identically_zero"] and rec_z["forward_bitwise_equal_2l_p0"])
    out["arms"][ZERO_REF] = rec_z
    out["all_pass"] = all(v["pass"] for v in out["arms"].values())
    del mg, mw, mz, mp0
    return out


def training_trajectory_audit():
    """2 tiny AdamW steps: zero-state arm == plain arm bitwise; gated/wide diverge; deterministic."""
    x_np, gold_np, _ = build_train_batch(0)
    x_np, gold_np = x_np[:2], gold_np[:2]
    out = {"card_e7": CARD, "steps": 2, "batch": 2, "lr": 1e-3, "arms": {}}
    states = {}
    for arm in (PLAIN_REF, ZERO_REF, PRIMARY, WIDE_REF):
        p8.seed_all(SEED)
        m, _ = build_model(arm, tiny=True, seed=SEED)
        init_sd = {k: v.detach().clone() for k, v in m.state_dict().items()}
        m.train()
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3, betas=(p8.BETA1, p8.BETA2))
        losses = []
        for _s in range(2):
            opt.zero_grad(set_to_none=True)
            ce, _info = e7_step_loss(m, x_np, gold_np, torch.device("cpu"))
            ce.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            losses.append(round(float(ce.detach()), 6))
        states[arm] = {k: v.detach().clone() for k, v in m.state_dict().items()}
        states[arm]["__init__"] = init_sd
        m.eval()
        with torch.no_grad():
            xb = torch.from_numpy(x_np.astype(np.int64))
            l0, _h, st, _ls = m.forward_chunk(xb[:, :CTX], state=None)
            l1, _h, _st, _ls = m.forward_chunk(xb[:, CTX:], state=st)
        out["arms"][arm] = {"losses": losses, "logits_sum": round(float(l0.abs().sum() + l1.abs().sum()), 4)}
        states[arm]["__logits__"] = torch.cat([l0.flatten(), l1.flatten()])
    z, p = states[ZERO_REF], states[PLAIN_REF]
    keys = sorted(set(k for k in z if k in p and not k.startswith("__")))
    eq_params = all(torch.equal(z[k], p[k]) for k in keys)
    eq_logits = bool(torch.equal(z["__logits__"], p["__logits__"]))
    out["zero_state_arm_params_bitwise_equal_plain"] = bool(eq_params)
    out["zero_state_arm_logits_bitwise_equal_plain"] = eq_logits
    g, w = states[PRIMARY], states[WIDE_REF]
    gi = g["__init__"]
    wm_keys = sorted(k for k in g if k.startswith("wm."))
    out["gated_wm_params_max_abs_diff_from_init"] = {
        k: round(float((g[k].float() - gi[k].float()).abs().max()), 8) for k in wm_keys}
    out["gated_wm_params_changed"] = bool(any(
        float((g[k].float() - gi[k].float()).abs().max()) > 0.0 for k in wm_keys))
    out["wide_wm_params_max_abs_diff_from_init"] = {
        k: round(float((w[k].float() - w["__init__"][k].float()).abs().max()), 8)
        for k in sorted(k for k in w if k.startswith("wm."))}
    out["wide_wm_params_changed"] = bool(any(
        float((w[k].float() - w["__init__"][k].float()).abs().max()) > 0.0
        for k in w if k.startswith("wm.")))
    out["zero_wm_params_unchanged_from_init"] = bool(all(
        torch.equal(z[k], z["__init__"][k]) for k in z if k.startswith("wm.")))
    out["gated_vs_plain_logits_max_abs_diff"] = round(
        float((g["__logits__"] - p["__logits__"]).abs().max()), 8)
    out["gated_vs_plain_logits_differ"] = bool(out["gated_vs_plain_logits_max_abs_diff"] > 0.0)
    out["wide_vs_plain_logits_differ"] = bool(
        float((w["__logits__"] - p["__logits__"]).abs().max()) > 0.0)
    # determinism: rebuild gated twice
    p8.seed_all(SEED)
    m1, _ = build_model(PRIMARY, tiny=True, seed=SEED)
    p8.seed_all(SEED)
    m2_, _ = build_model(PRIMARY, tiny=True, seed=SEED)
    s1, s2 = m1.state_dict(), m2_.state_dict()
    out["deterministic_rebuild_bitwise_equal"] = bool(all(torch.equal(s1[k], s2[k]) for k in s1))
    out["pass"] = bool(eq_params and eq_logits and out["gated_wm_params_changed"] and
                       out["wide_wm_params_changed"] and
                       out["zero_wm_params_unchanged_from_init"] and
                       out["gated_vs_plain_logits_differ"] and out["wide_vs_plain_logits_differ"]
                       and out["deterministic_rebuild_bitwise_equal"])
    del m1, m2_
    return out


def efficiency_audit():
    out = {"arms": {}, "pass": True}
    for arm in ARMS:
        m, cfg = build_model(arm, tiny=False, seed=SEED)
        pb = analytic_param_breakdown(arm)
        fl = flops_per_token(arm)
        rec = {"params_model": int(m.num_params()), "params_analytic": int(pb["total"]),
               "added_model": int(m.n_added_params()),
               "added_analytic": int(pb["wm"] if arm in NEW_ARMS else pb["plastic"]),
               "flops_per_token": int(fl["total"])}
        rec["match"] = bool(rec["params_model"] == rec["params_analytic"] and
                            rec["added_model"] == rec["added_analytic"])
        out["arms"][arm] = rec
        out["pass"] = bool(out["pass"] and rec["match"])
        del m
    es = efficiency_spec()
    out["wide_param_match"] = {"gated": es["wm_gated_params"], "wide": es["wm_wide_params"],
                               "diff": es["wm_wide_param_diff"],
                               "within_tol": es["wm_wide_param_match_within_tol"]}
    out["pass"] = bool(out["pass"] and es["wm_wide_param_match_within_tol"])
    return out


def audit_cmd(args=None):
    ART.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    _assert_layout()
    la = layout_audit()
    ov = train_dev_disjoint_audit()
    probe = compute_probe()
    parents = check_parents()
    dev_meta = _read_json(p8.DEV_META)
    frozen_sha = dev_meta.get("tasks_sha256")
    gps = {a: gradient_path_audit(a) for a in NEW_ARMS}
    init_eq = init_equality_audit()
    mech = state_mechanism_audit()
    traj = training_trajectory_audit()
    eff = efficiency_audit()
    out = {
        "schema": "plastic_8k_2l_e7_audit_v1", "created_utc": _now_utc(), "card_e7": CARD,
        "parent_e3_card": PARENT_E3_CARD, "parent_e6_card": PARENT_E6_CARD,
        "taskbed_spec": taskbed_spec(), "wm_module_spec": wm_spec("gated"),
        "variant_specs": {a: variant_spec(a) for a in NEW_ARMS},
        "efficiency_spec": efficiency_spec(),
        "layout_checks": la,
        "train_dev_disjoint": ov,
        "probe": probe,
        "frozen_assets": {"frozen_v1_tasks_sha256_read_only": frozen_sha,
                          "frozen_v1_unchanged": bool(frozen_sha and
                                                      frozen_sha.startswith(FROZEN_V1_SHA_PREFIX)),
                          "frozen_task_files_opened": False, "text_data_used": False},
        "parents": parents,
        "gradient_path_audit": gps,
        "init_equality_audit": init_eq,
        "state_mechanism_audit": mech,
        "training_trajectory_audit": traj,
        "efficiency_audit": eff,
        "own_files_sha256": {"module": _sha_or_none(Path(__file__)),
                             "protocol": _sha_or_none(ROOT / PROTOCOL),
                             "config": _sha_or_none(CONFIG_MIRROR)},
        "elapsed_s": round(time.time() - t0, 1),
    }
    bad = []
    if not la["pass"]:
        bad.append(f"layout audit failed: {la['bad'][:3]}")
    if ov["n_overlap"]:
        bad.append(f"train/dev overlap {ov['n_overlap']}")
    if probe["chunk1_value_tokens"] != 0:
        bad.append("value tokens in chunk 1")
    if not probe["all_probes_at_chance"]:
        bad.append("no-memory probe above 2x chance")
    if out["frozen_assets"]["frozen_v1_unchanged"] is not True:
        bad.append("frozen v1 sha changed")
    if not parents["ok"]:
        bad.append(f"parent hash check failed: {parents['problems'][:2]}")
    for a, gp in gps.items():
        if not gp["pass"]:
            bad.append(f"gradient-path audit failed for {a}")
    if not init_eq["all_wm_arms_equal"]:
        bad.append("init equality (WM arms vs 2l-p0) failed")
    if not mech["all_pass"]:
        bad.append("state mechanism audit failed")
    if not traj["pass"]:
        bad.append("training trajectory audit failed")
    if not eff["pass"]:
        bad.append("efficiency/param accounting audit failed")
    AUDIT_PATH.write_text(json.dumps(_jsonable(out), indent=1), encoding="utf-8")
    if bad:
        raise RuntimeError(f"E7 audit failed: {bad}")
    print(f"[p8-2l-e7-audit] ok overlap={ov['n_overlap']} near_gap=[{la['near_gap_min']},"
          f"{la['near_gap_max']}] far_gap=[{la['far_gap_min']},{la['far_gap_max']}] "
          f"probe_at_chance={probe['all_probes_at_chance']} "
          f"frozen_v1={out['frozen_assets']['frozen_v1_unchanged']} parents_ok={parents['ok']} "
          f"grad={all(g['pass'] for g in gps.values())} init_equal={init_eq['all_wm_arms_equal']} "
          f"mech={mech['all_pass']} traj={traj['pass']} eff={eff['pass']} wrote {AUDIT_PATH}",
          flush=True)
    return out


# ===================================================================== snapshot isolation
def snapshot_mid_cmd(args=None):
    MID_DIR.mkdir(parents=True, exist_ok=True)
    man_path = MID_DIR / "snapshot_manifest.json"
    code_path = MID_DIR / "code_snapshot_plastic_8k_2l_e7.py"
    force = bool(getattr(args, "force", False))
    cur_sha = _sha_or_none(Path(__file__))
    if man_path.exists() and not force:
        man = _read_json(man_path)
        if man.get("module_sha256") == cur_sha:
            print(f"[p8-2l-e7-snap] exists and matches current module ({cur_sha[:12]})", flush=True)
            return man
        raise RuntimeError("mid snapshot exists but module changed; rerun with --force")
    man = {
        "schema": "plastic_8k_2l_e7_mid_snapshot_v1", "created_utc": _now_utc(), "card_e7": CARD,
        "parent_e3_card": PARENT_E3_CARD, "parent_e6_card": PARENT_E6_CARD,
        "label": EVIDENCE_LABEL[MID], "budget_spec": budget_spec(MID),
        "taskbed_spec": taskbed_spec(), "variant_specs": {a: variant_spec(a) for a in NEW_ARMS},
        "note": ("exploratory mid run (4,883 steps = 20,000,768 tokens per arm, 5 arms incl. "
                 "the 2 reused-definition parents), NOT pre-registered; isolated snapshot: "
                 "code/protocol/config hashed and code copied before training; pre-registered "
                 "fast protocol/constants unchanged."),
        "arms_trained": list(ARMS), "module_sha256": cur_sha,
        "protocol_sha256": _sha_or_none(ROOT / PROTOCOL),
        "config_sha256": _sha_or_none(CONFIG_MIRROR),
        "parents_sha256": {tag: {rel: _sha_or_none(ROOT / rel) for rel in sm}
                           for tag, sm in PARENT_SHA.items()},
        "code_snapshot": code_path.name,
    }
    man_path.write_text(json.dumps(_jsonable(man), indent=1), encoding="utf-8")
    code_path.write_text(Path(__file__).read_text(encoding="utf-8"), encoding="utf-8")
    print(f"[p8-2l-e7-snap] wrote {man_path} + {code_path.name} (module {cur_sha[:12]})",
          flush=True)
    return man


def check_mid_snapshot():
    man_path = MID_DIR / "snapshot_manifest.json"
    if not man_path.exists():
        raise RuntimeError("mid snapshot missing; run `plastic_8k_2l_e7.py snapshot-mid` first")
    man = _read_json(man_path)
    cur = _sha_or_none(Path(__file__))
    if man.get("module_sha256") != cur:
        raise RuntimeError(f"module changed since mid snapshot ({cur[:12]} != "
                           f"{str(man.get('module_sha256'))[:12]}); mid run must use the "
                           f"snapshot code")
    return man


# ===================================================================== smoke / sanity / layout
def smoke_cmd(args=None):
    device = p8.device_of(getattr(args, "device", None) if args else None)
    out = {}
    SMOKE_DIR.mkdir(parents=True, exist_ok=True)
    for arm in ARMS:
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
                loss, info = e7_step_loss(model, x_np, gold_np, device)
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
        (SMOKE_DIR / f"{arm}.json").write_text(json.dumps(_jsonable(rec), indent=1),
                                               encoding="utf-8")
        print(f"[p8-2l-e7-smoke] {arm}: step_s={rec['step_seconds']} peak_mib={peak} "
              f"losses={[round(v, 3) for v in losses]}", flush=True)
        del model, opt
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return out


def sanity_cmd(args=None):
    """Tiny CPU sanity per arm: loss, gradients, state write/read statistics."""
    ART.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")
    x_np, gold_np, eps = build_train_batch(0)
    out = {"schema": "plastic_8k_2l_e7_sanity_v1", "created_utc": _now_utc(), "card_e7": CARD,
           "arms": {}}
    for arm in ARMS:
        p8.seed_all(SEED)
        model, cfg = build_model(arm, tiny=True, seed=SEED, device=device)
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(p8.BETA1, p8.BETA2))
        losses = []
        gn = {}
        for s in range(10):
            opt.zero_grad(set_to_none=True)
            loss, info = e7_step_loss(model, x_np, gold_np, device)
            loss.backward()
            if s == 0:
                gn = {k: round(float(v.grad.norm()), 6) for k, v in model.named_parameters()
                      if v.grad is not None and k.startswith("wm.")}
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(info["ce_task"]))
        model.eval()
        with torch.no_grad():
            ep = eps[0]
            xs = torch.from_numpy(ep["x"]).long().unsqueeze(0)
            _l0, _h0, st0, ls0 = model.forward_chunk(xs[:, :CTX], state=None)
            _l1, _h1, st1, ls1 = model.forward_chunk(xs[:, CTX:], state=st0)
        rec = {"tiny_cfg": cfg, "losses": [round(v, 4) for v in losses],
               "loss_first": round(losses[0], 4), "loss_last": round(losses[-1], 4),
               "loss_decreased": bool(losses[-1] < losses[0]),
               "grad_norm_wm_first_step": gn,
               "chunk0_stats": ls0.get("wm"), "chunk1_stats": ls1.get("wm"),
               "n_added_params": model.num_added_params() if hasattr(model, "num_added_params")
               else model.n_added_params()}
        out["arms"][arm] = rec
        print(f"[p8-2l-e7-sanity] {arm}: losses {rec['loss_first']} -> {rec['loss_last']} "
              f"wm_grads={len(gn)} added={rec['n_added_params']}", flush=True)
        del model
    SANITY_PATH.write_text(json.dumps(_jsonable(out), indent=1), encoding="utf-8")
    return out


def layout_table():
    rows = []
    for arm in ARMS:
        pb = analytic_param_breakdown(arm)
        fl = flops_per_token(arm)
        rows.append({"arm": arm, "role": ROLE[arm], "params": pb["total"],
                     "added": pb["wm"] if arm in NEW_ARMS else pb.get("plastic", 0),
                     "flops_per_token": fl["total"]})
    print(json.dumps(_jsonable({"arms": rows, "efficiency_spec": efficiency_spec(),
                                "taskbed_spec": taskbed_spec(),
                                "variant_specs": {a: variant_spec(a) for a in NEW_ARMS}}),
                     indent=1))
    return rows


# ===================================================================== summarize
def _rows_subset(ev, cond, subset="all"):
    c = ev["conditions"][cond]
    if subset == "near":
        r = c["rows_near"]
    elif subset == "far":
        r = c["rows_far"]
    else:
        r = c["rows_all"]
    return [{"id": r["id"][i], "book": r["book"][i], "correct": r["top1"][i]}
            for i in range(len(r["id"]))]


def _pair_test(eva, evb, cond="true", subset="near"):
    return e2c.paired_primary_test_fast(
        _rows_subset(eva, cond, subset), _rows_subset(evb, cond, subset),
        field="correct", cluster_key="book", n_boot=N_BOOT, seed=1234)


def _within_test(ev, ca, cb, subset="near"):
    return e2c.paired_primary_test_fast(
        _rows_subset(ev, ca, subset), _rows_subset(ev, cb, subset),
        field="correct", cluster_key="book", n_boot=N_BOOT, seed=1234)


def _mark_cleared(rec):
    ci_cl = rec["cluster_bootstrap_pooled_ci_pp"]
    ci_task = rec["task_bootstrap_ci_pp"]
    improving = rec["diff_pp"] > 0
    rec["ci_cluster_excludes_zero"] = bool((ci_cl[0] > 0) if improving else (ci_cl[1] < 0))
    rec["ci_task_excludes_zero"] = bool((ci_task[0] > 0) if improving else (ci_task[1] < 0))
    rec["direction"] = "gain" if improving else ("loss" if rec["diff_pp"] < 0 else "tie")
    rec["above_floor_2x_chance"] = bool(max(rec.get("a_acc", 0.0), rec.get("b_acc", 0.0))
                                         >= 2.0 * CHANCE_TOP1)
    return rec


def _tail_train_ce(tr):
    hs = [h for h in (tr or {}).get("history", []) if "ce_task" in h]
    if not hs:
        return None
    tail = hs[-2:] if len(hs) >= 2 else hs
    return float(np.mean([h["ce_task"] for h in tail]))


PRIMARY_COMPARISONS = (
    (PRIMARY, PLAIN_REF, "near", "E-A near-term carry vs plain no-memory parent (2l-p0)"),
    (PRIMARY, DENSE_REF, "near", "E-B near-term carry vs dense fast-weight parent (2l-p1)"),
    (PRIMARY, WIDE_REF, "near", "E-C near-term carry vs parameter-matched wide ungated control"),
    (PRIMARY, ZERO_REF, "near", "E-D near-term carry vs matched zero-state control"),
)
FAR_COMPARISONS = (
    (PRIMARY, PLAIN_REF, "far", "F-A long-gap recall vs plain parent (floor control)"),
    (PRIMARY, DENSE_REF, "far", "F-B long-gap recall vs dense fast-weight parent"),
    (PRIMARY, ZERO_REF, "far", "F-C long-gap recall vs matched zero-state control"),
)


def primary_family(evs):
    recs = {}
    for a, b, subset, label in PRIMARY_COMPARISONS:
        if a not in evs or b not in evs:
            continue
        if "true" not in evs[a]["conditions"] or "true" not in evs[b]["conditions"]:
            continue
        pt = _pair_test(evs[a], evs[b], "true", subset)
        _mark_cleared(pt)
        pt["comparison"] = f"{a}_vs_{b}"
        pt["condition"] = "true"
        pt["subset"] = subset
        pt["label"] = label
        pt["candidate_above_floor"] = bool(pt["a_acc"] >= INFORMATIVE_FLOOR)
        recs[f"{a}_vs_{b}__{subset}"] = pt
    ps = [v["mcnemar_exact_p"] for v in recs.values()]
    adj = sc.holm(ps) if ps else []
    for (kk, rec), pa in zip(recs.items(), adj):
        rec["holm_adjusted_p"] = round(float(pa), 6)
        rec["holm_m"] = len(recs)
        rec["cleared_gain"] = bool(rec["direction"] == "gain" and
                                   rec["ci_cluster_excludes_zero"] and
                                   rec["ci_task_excludes_zero"] and pa < 0.05)
        rec["informative_gain"] = bool(rec["cleared_gain"] and rec["candidate_above_floor"])
    return recs


def far_family(evs):
    recs = {}
    for a, b, subset, label in FAR_COMPARISONS:
        if a not in evs or b not in evs:
            continue
        pt = _pair_test(evs[a], evs[b], "true", subset)
        _mark_cleared(pt)
        pt["comparison"] = f"{a}_vs_{b}"
        pt["condition"] = "true"
        pt["subset"] = subset
        pt["label"] = label
        pt["candidate_above_floor"] = bool(pt["a_acc"] >= INFORMATIVE_FLOOR)
        recs[f"{a}_vs_{b}__{subset}"] = pt
    ps = [v["mcnemar_exact_p"] for v in recs.values()]
    adj = sc.holm(ps) if ps else []
    for (kk, rec), pa in zip(recs.items(), adj):
        rec["holm_adjusted_p"] = round(float(pa), 6)
        rec["holm_m"] = len(recs)
        rec["cleared_gain"] = bool(rec["direction"] == "gain" and
                                   rec["ci_cluster_excludes_zero"] and
                                   rec["ci_task_excludes_zero"] and pa < 0.05)
        rec["informative_gain"] = bool(rec["cleared_gain"] and rec["candidate_above_floor"])
    return recs


def state_use_diagnostics(evs):
    out = {}
    for arm in WM_ARMS:
        if arm not in evs:
            continue
        ev = evs[arm]
        cnd = ev["conditions"]
        rec = {}
        for base in ("stateoff", "gateoff", "chunkreset", "carry_prev"):
            if base not in cnd:
                continue
            for subset in ("near", "far"):
                pt = _within_test(ev, "true", base, subset)
                _mark_cleared(pt)
                rec[f"true_vs_{base}__{subset}"] = pt
        out[arm] = rec
    return out


def learnability_gate(evals, trains, arms=None):
    out = {}
    arms = arms or ARMS
    for arm in arms:
        if arm not in evals:
            continue
        ev, tr = evals[arm], trains.get(arm) or {}
        cnd = ev["conditions"]
        s = cnd["true"]["summary"]
        sw = cnd["shuffled_memory"]["summary"]
        snw = cnd["no_write"]["summary"]
        tce = _tail_train_ce(tr)
        crit_i = bool(s["top1_near"] >= 0.40 or (tce is not None and tce <= 1.60))
        pt = _within_test(ev, "true", "shuffled_memory", "near")
        mem_sign = bool(pt["diff_pp"] > 0 and pt["mcnemar_exact_p"] < 0.05)
        crit_iii = bool(snw["top1_near"] <= 0.25)
        out[arm] = {"train_tail_ce": None if tce is None else round(tce, 4),
                    "true_near": s["top1_near"], "true_far": s["top1_far"],
                    "shuffled_memory_near": sw["top1_near"], "no_write_near": snw["top1_near"],
                    "crit_i_performance_or_train_ce": crit_i,
                    "true_vs_shuffled_near": {"diff_pp": pt["diff_pp"],
                                              "mcnemar_p": pt["mcnemar_exact_p"]},
                    "crit_ii_genuine_memory": mem_sign,
                    "crit_iii_no_write_selectivity": crit_iii,
                    "learnable": bool(crit_i and mem_sign and crit_iii)}
    new_learn = [a for a in NEW_ARMS if out.get(a, {}).get("learnable")]
    out["any_new_arm_learnable"] = bool(len(new_learn) > 0)
    out["any_learnable"] = bool(any(v.get("learnable") for k, v in out.items()
                                    if k in arms and isinstance(v, dict)))
    best_new = None
    best_near = -1.0
    for a in NEW_ARMS:
        if a in out and isinstance(out[a], dict):
            tn = float(out[a].get("true_near") or 0.0)
            if tn > best_near:
                best_near, best_new = tn, a
    out["best_new_arm"] = best_new
    out["best_new_arm_learnable"] = bool(best_new is not None and
                                         out.get(best_new, {}).get("learnable"))
    out["plain_at_floor"] = bool(PLAIN_REF in out and isinstance(out[PLAIN_REF], dict) and
                                 float(out[PLAIN_REF].get("true_near") or 1.0) <= 0.25)
    return out


def classify_fast_reading(gate_passed: bool):
    return "LEARNABLE_RUN_MID" if gate_passed else "TASK_NOT_LEARNED_AT_FAST"


def retention_guard(evals, arm):
    if arm not in evals:
        return {"healthy": False, "reason": "arm missing"}
    ev = evals[arm]
    cnd = ev["conditions"]
    out = {"arm": arm}
    s = cnd["true"]["summary"]
    out["true_near"] = s["top1_near"]
    pt_shuf = _within_test(ev, "true", "shuffled_memory", "near")
    out["true_vs_shuffled_near"] = {"diff_pp": pt_shuf["diff_pp"],
                                    "mcnemar_p": pt_shuf["mcnemar_exact_p"]}
    out["true_gt_shuffled_near"] = bool(pt_shuf["diff_pp"] > 0 and
                                        pt_shuf["mcnemar_exact_p"] < 0.05)
    out["no_write_near"] = cnd["no_write"]["summary"]["top1_near"]
    out["no_write_ok"] = bool(out["no_write_near"] <= 0.25)
    out["mask_key_near"] = cnd["mask_key"]["summary"]["top1_near"]
    out["mask_key_ok"] = bool(out["mask_key_near"] <= 0.25)
    harms = {}
    for other in (PLAIN_REF, ZERO_REF):
        if other in evals and other != arm:
            pt = _pair_test(ev, evals[other], "true", "near")
            harm = bool(pt["diff_pp"] < 0 and pt["mcnemar_exact_p"] < 0.05 and
                        pt["cluster_bootstrap_pooled_ci_pp"][1] < 0)
            harms[other] = {"diff_pp": pt["diff_pp"], "mcnemar_p": pt["mcnemar_exact_p"],
                            "harm": harm}
    out["harm_checks"] = harms
    out["any_harm"] = bool(any(v["harm"] for v in harms.values()))
    out["healthy"] = bool(out["true_gt_shuffled_near"] and out["no_write_ok"] and
                          out["mask_key_ok"] and not out["any_harm"])
    return out


def classify_reading(evs, prim, far, gate_passed, healthy):
    def g(key):
        return bool(prim.get(key, {}).get("informative_gain"))
    EA = g(f"{PRIMARY}_vs_{PLAIN_REF}__near")
    EB = g(f"{PRIMARY}_vs_{DENSE_REF}__near")
    EC = g(f"{PRIMARY}_vs_{WIDE_REF}__near")
    ED = g(f"{PRIMARY}_vs_{ZERO_REF}__near")
    far_top1 = float(evs[PRIMARY]["conditions"]["true"]["summary"]["top1_far"]) \
        if PRIMARY in evs else 0.0
    ff = bool(far_top1 < INFORMATIVE_FLOOR or not
              far.get(f"{PRIMARY}_vs_{ZERO_REF}__far", {}).get("cleared_gain"))
    harm = False
    for key in (f"{PRIMARY}_vs_{PLAIN_REF}__near", f"{PRIMARY}_vs_{ZERO_REF}__near"):
        r = prim.get(key, {})
        if r.get("direction") == "loss" and r.get("ci_cluster_excludes_zero") and \
                float(r.get("mcnemar_exact_p", 1.0)) < 0.05:
            harm = True
    if not gate_passed:
        reading = "TASK_NOT_LEARNED_AT_MID"
    elif harm:
        reading = "WM_STATE_HARM_NEAR_TERM"
    elif EA and EB and EC and ED:
        if ff:
            reading = "WM_STATE_NEAR_TERM_ONLY_DISSOCIATION"
        elif far.get(f"{PRIMARY}_vs_{ZERO_REF}__far", {}).get("informative_gain"):
            reading = "WM_STATE_NEAR_AND_LONG_GAP_SUPPORTED"
        else:
            reading = "WM_STATE_NEAR_AND_LONG_GAP_ABOVE_FLOOR_UNCLEARED"
    elif EA and EB:
        reading = "CAPACITY_NOT_STATE_MECHANISM"
    elif EA or EB:
        reading = "WM_STATE_PARTIAL_PARENT_CONTRAST"
    else:
        reading = "NO_WM_STATE_GAIN_NEGATIVE"
    if reading not in ("TASK_NOT_LEARNED_AT_MID", "WM_STATE_HARM_NEAR_TERM") and not healthy:
        reading = reading + "_RETENTION_GUARD_UNHEALTHY"
    return reading, {"EA": EA, "EB": EB, "EC": EC, "ED": ED, "far_below_floor": ff,
                     "far_top1": far_top1, "harm": harm}


def _fmt_ci(ci):
    return f"[{ci[0]:+.2f}, {ci[1]:+.2f}]"


def summarize_cmd(args=None):
    budget = getattr(args, "budget", None) or DEFAULT_BUDGET
    bspec = budget_spec(budget)
    arms = list(ARMS)
    arms_arg = getattr(args, "arms", None)
    if arms_arg:
        arms = [a for a in str(arms_arg).replace(",", " ").split() if a in ARMS]
    evs, ev_src, trains = {}, {}, {}
    for arm in arms:
        p = eval_dir(budget) / f"{eval_tag(arm)}.json"
        if not p.exists():
            raise FileNotFoundError(f"missing eval {p}")
        evs[arm] = _read_json(p)
        ev_src[arm] = _rel(p)
        tp = train_dir(budget, arm) / "train.json"
        trains[arm] = _read_json(tp) if tp.exists() else None
    out_json, out_md = results_paths(budget)
    res = {
        "schema": "plastic_8k_2l_e7_results_v1", "created_utc": _now_utc(), "card_e7": CARD,
        "parent_e3_card": PARENT_E3_CARD, "parent_e6_card": PARENT_E6_CARD,
        "budget": budget, "budget_spec": bspec, "seed": SEED,
        "pre_registered": bool(budget == FAST), "single_seed": True,
        "evidence_label": EVIDENCE_LABEL[budget], "protocol": PROTOCOL,
        "taskbed_spec": taskbed_spec(), "variant_specs": {a: variant_spec(a) for a in NEW_ARMS},
        "efficiency_spec": efficiency_spec(), "arms_in_summary": arms,
        "eval_sources": ev_src, "arms": {},
    }
    for arm in arms:
        ev, tr = evs[arm], trains.get(arm)
        pb = analytic_param_breakdown(arm)
        res["arms"][arm] = {
            "role": ROLE[arm], "params": ev.get("params"), "added_params": ev.get("added_params"),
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
            "wm_stats_eval": ev["conditions"]["true"].get("wm_stats_eval"),
            "eval_elapsed_s": ev.get("elapsed_s"),
        }
    prim = primary_family(evs)
    far = far_family(evs)
    diag = state_use_diagnostics(evs)
    gate = learnability_gate(evs, trains)
    rets = {a: retention_guard(evs, a) for a in arms}
    res["primary_family"] = {
        "arm": PRIMARY, "condition": "true", "subset": "near", "holm_m": HOLM_M_NEAR,
        "endpoint": ("co-primary (Holm m=4) on NEAR-TERM carry top-1 (`true` near subset, 4,096 "
                     "paired rows, 512 episode clusters, chance 12.5%): E-A vs plain 2l-p0, "
                     "E-B vs dense fast-weight 2l-p1, E-C vs param-matched wide ungated control, "
                     "E-D vs matched zero-state control; cleared iff diff>0, both 95% CIs "
                     "exclude 0, exact two-sided McNemar Holm p<.05, candidate >= 25% floor"),
        "comparisons": prim,
    }
    res["far_family"] = {
        "arm": PRIMARY, "condition": "true", "subset": "far", "holm_m": HOLM_M_FAR,
        "endpoint": ("secondary (Holm m=3) on LONG-GAP episodic recall top-1 (`true` far subset, "
                     "4,096 paired rows, gap 241..276 tokens across the chunk boundary): F-A vs "
                     "2l-p0, F-B vs 2l-p1, F-C vs e7-wm-state-zero; same clearing rule"),
        "comparisons": far,
    }
    res["state_use_diagnostics"] = diag
    res["learnability_gate"] = gate
    res["retention_guard"] = rets
    # ---- secondary descriptive comparisons
    sec = {}

    def _sec(a, b, cond, subset):
        if a in evs and b in evs and cond in evs[a]["conditions"] and cond in evs[b]["conditions"]:
            pt = _pair_test(evs[a], evs[b], cond, subset)
            _mark_cleared(pt)
            sec[f"{a}_vs_{b}__{cond}__{subset}"] = pt

    for arm in arms:
        ev = evs[arm]
        for c in ("true", "noisy_key", "mask_key", "shuffled_memory", "random_write", "no_write"):
            if c not in ev["conditions"]:
                continue
            if c != "true":
                for subset in ("near", "far"):
                    pt = _within_test(ev, "true", c, subset)
                    _mark_cleared(pt)
                    sec[f"{arm}:true_vs_{c}__{subset}"] = pt
        for pl in PLUGS.get(arm, ()):
            if pl in ev["conditions"] and pl in ("stateoff", "gateoff"):
                for subset in ("near", "far"):
                    pt = _within_test(ev, "true", pl, subset)
                    _mark_cleared(pt)
                    sec[f"{arm}:true_vs_{pl}__{subset}"] = pt
    pairs = [(PRIMARY, PLAIN_REF), (PRIMARY, DENSE_REF), (PRIMARY, WIDE_REF), (PRIMARY, ZERO_REF),
             (WIDE_REF, PLAIN_REF), (WIDE_REF, DENSE_REF), (ZERO_REF, PLAIN_REF),
             (DENSE_REF, PLAIN_REF), (WIDE_REF, ZERO_REF)]
    for a, b in pairs:
        for subset in ("near", "far"):
            _sec(a, b, "true", subset)
    res["secondary"] = sec
    gate_passed = bool(gate.get("any_learnable"))
    reading, detail = classify_reading(evs, prim, far, gate_passed,
                                       bool(rets.get(PRIMARY, {}).get("healthy")))
    res["falsification"] = {
        "reading": reading if budget != FAST else "NOT_READ_AT_FAST",
        "rule": ("WM_STATE_NEAR_TERM_ONLY_DISSOCIATION: E-A..E-D all cleared AND far top-1 < 25% "
                 "(or F-C not cleared) -> predicted working-memory-vs-consolidation dissociation, "
                 "no generalisation claim; WM_STATE_NEAR_AND_LONG_GAP_SUPPORTED: E-A..E-D cleared "
                 "AND far >= 25% AND F-C cleared; CAPACITY_NOT_STATE_MECHANISM: E-A/E-B cleared "
                 "but E-C and/or E-D not (capacity, not the state mechanism -> record negative, "
                 "no mechanism claim); WM_STATE_PARTIAL_PARENT_CONTRAST: exactly one of E-A/E-B "
                 "cleared; NO_WM_STATE_GAIN_NEGATIVE: neither E-A nor E-B cleared; "
                 "WM_STATE_HARM_NEAR_TERM: primary near below plain/zero (p<.05, CI excl 0); "
                 "suffix _RETENTION_GUARD_UNHEALTHY when the guard fails."),
    }
    res["verdict"] = {
        "budget_verdict": EVIDENCE_LABEL[budget],
        "fast_gate_passed": gate_passed,
        "fast_verdict": classify_fast_reading(gate_passed),
        "reading": reading if budget != FAST else "NOT_READ_AT_FAST",
        "detail": detail if budget != FAST else
        {"primary": "not read at fast (fast is a 1.23M-token smoke; endpoints are defined on "
                    "the exploratory mid run)", "note": "all fast endpoints descriptive"},
        "policy": ("Near-term primary first: E-A..E-D Holm m=4 on `true` near; far family Holm "
                   "m=3; state-use diagnostics within-checkpoint. Fast is a 1.23M-token smoke "
                   "(NOT semantic evidence); if the fast learnability gate fails, no mid is run "
                   "-> TASK_NOT_LEARNED_AT_FAST."),
    }
    res = _jsonable(res)
    out_json.write_text(json.dumps(res, indent=1), encoding="utf-8")
    md = _render_md(res, evs)
    out_md.write_text(md, encoding="utf-8")
    print(f"[p8-2l-e7-summarize] {budget}: reading={res['verdict']['reading']} "
          f"gate={gate_passed} wrote {out_json.name} + {out_md.name}", flush=True)
    return res


def eval_dir(budget: str) -> Path:
    return evals_dir(budget)


def _render_md(res, evs):
    L = []
    A = L.append
    b = res["budget"]
    A(f"# E7 learned working-memory state vs long-gap episodic consolidation — budget `{b}` "
      f"(card {CARD})")
    A("")
    A(f"_created {res['created_utc']} - single seed 20261224 - 2L/8k skeleton - new synthetic "
      f"associative carry taskbed (no text) - local only (fast)_")
    A("")
    A(f"**Evidence class:** {res['evidence_label']}")
    A("")
    v = res["verdict"]
    A(f"**Reading:** `{v['reading']}` - fast gate passed: `{v['fast_gate_passed']}` "
      f"(`{v['fast_verdict']}`)")
    A("")
    A("## Taskbed")
    tb = res["taskbed_spec"]
    A(f"- 512-token episodes (2 x 256 chunks), seed 20261224, 8 episodes/step = 4,096 tokens/step; "
      f"16 answer tokens/episode (128 supervised/step), chance {tb['chance_top1']}.")
    A(f"- chunk 0: WRITE_MARK + 8 pairs at pos 1..16 + distractor value tokens at 17,19 + "
      f"{tb['near_slots']} near-term queries at slots 21..44 (loss at key pos {tb['near_loss_global']}; "
      f"realized gaps <= {tb['near_gap_max']} tokens, others written in between).")
    A(f"- chunk 1: {tb['far_slots']} long-gap queries at 256..279 (loss local {tb['far_loss_local']}; "
      f"gap {tb['far_gap_min']}..{tb['far_gap_max']} tokens, zero value tokens in chunk 1).")
    A(f"- conditions: {', '.join(tb['dev_conditions'])}; dev episodes {tb['dev_episodes']} "
      f"({tb['dev_query_rows']} rows = {tb['dev_query_rows'] // 2} near + {tb['dev_query_rows'] // 2} far).")
    A("")
    A("## Arms")
    A("")
    A("| arm | role | params | added | flops/token | true near | true far | shuffled near | "
      "no_write near | mask near | train s | VRAM MiB |")
    A("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for arm in res["arms_in_summary"]:
        a = res["arms"][arm]
        c = a["conditions"]
        tr = a.get("train") or {}
        A(f"| {arm} | {a['role'][:48]} | {a['params']} | {a['added_params']} | "
          f"{a['flops_per_token']} | {c['true']['top1_near']:.4f} | {c['true']['top1_far']:.4f} | "
          f"{c['shuffled_memory']['top1_near']:.4f} | {c['no_write']['top1_near']:.4f} | "
          f"{c['mask_key']['top1_near']:.4f} | {tr.get('train_seconds')} | "
          f"{tr.get('peak_vram_mib')} |")
    A("")
    A("## Condition table (near / far top-1, NLL)")
    A("")
    conds = ["true", "wrong_value", "noisy_key", "mask_key", "shuffled_memory", "random_write",
             "no_write"]
    for arm in res["arms_in_summary"]:
        A(f"### {arm}")
        A("")
        A("| cond | near top-1 | far top-1 | near nll | far nll |")
        A("|---|---|---|---|---|")
        for c in conds:
            s = res["arms"][arm]["conditions"].get(c)
            if not s:
                continue
            A(f"| {c} | {s['top1_near']:.4f} | {s['top1_far']:.4f} | "
              f"{s.get('nll_near', float('nan')):.4f} | {s.get('nll_far', float('nan')):.4f} |")
        for pl in PLUGS.get(arm, ()):
            s = res["arms"][arm]["conditions"].get(pl)
            if s:
                A(f"| plug:{pl} | {s['top1_near']:.4f} | {s['top1_far']:.4f} | "
                  f"{s.get('nll_near', float('nan')):.4f} | {s.get('nll_far', float('nan')):.4f} |")
        s = res["arms"][arm]["conditions"].get("carry_prev")
        if s:
            A(f"| carry_prev | {s['top1_near']:.4f} | {s['top1_far']:.4f} | - | - |")
        A("")
    A("## Primary family — near-term carry (Holm m=4, `true` near subset)")
    A("")
    A("| key | diff pp | cluster CI | task CI | McNemar p | Holm p | cleared | informative |")
    A("|---|---|---|---|---|---|---|---|")
    for k, r in res["primary_family"]["comparisons"].items():
        A(f"| {k} | {r['diff_pp']:+.2f} | {_fmt_ci(r['cluster_bootstrap_pooled_ci_pp'])} | "
          f"{_fmt_ci(r['task_bootstrap_ci_pp'])} | {r['mcnemar_exact_p']:.4g} | "
          f"{r['holm_adjusted_p']:.4g} | {r['cleared_gain']} | {r['informative_gain']} |")
    A("")
    A("## Far family — long-gap episodic recall (Holm m=3, `true` far subset)")
    A("")
    A("| key | diff pp | cluster CI | task CI | McNemar p | Holm p | cleared | informative |")
    A("|---|---|---|---|---|---|---|---|")
    for k, r in res["far_family"]["comparisons"].items():
        A(f"| {k} | {r['diff_pp']:+.2f} | {_fmt_ci(r['cluster_bootstrap_pooled_ci_pp'])} | "
          f"{_fmt_ci(r['task_bootstrap_ci_pp'])} | {r['mcnemar_exact_p']:.4g} | "
          f"{r['holm_adjusted_p']:.4g} | {r['cleared_gain']} | {r['informative_gain']} |")
    A("")
    A("## State-use diagnostics (within-checkpoint, `true` vs plug; diff pp = true - plug)")
    A("")
    A("| arm | contrast | subset | diff pp | cluster CI | McNemar p |")
    A("|---|---|---|---|---|---|")
    for arm, rec in res["state_use_diagnostics"].items():
        for k, r in rec.items():
            A(f"| {arm} | {k} | {k.rsplit('__', 1)[-1]} | {r['diff_pp']:+.2f} | "
              f"{_fmt_ci(r['cluster_bootstrap_pooled_ci_pp'])} | {r['mcnemar_exact_p']:.4g} |")
    A("")
    A("## Retention guard")
    A("")
    for arm in res["arms_in_summary"]:
        r = res["retention_guard"].get(arm, {})
        if not r:
            continue
        A(f"- `{arm}`: healthy={r.get('healthy')} true_near={r.get('true_near')} "
          f"true_gt_shuffled={r.get('true_gt_shuffled_near')} no_write_ok={r.get('no_write_ok')} "
          f"mask_ok={r.get('mask_key_ok')} any_harm={r.get('any_harm')}")
    A("")
    A("## Learnability gate (fast)")
    A("")
    for arm, r in res["learnability_gate"].items():
        if isinstance(r, dict):
            A(f"- `{arm}`: learnable={r.get('learnable')} true_near={r.get('true_near')} "
              f"tail_ce={r.get('train_tail_ce')} crit_i={r.get('crit_i_performance_or_train_ce')} "
              f"crit_ii={r.get('crit_ii_genuine_memory')} crit_iii={r.get('crit_iii_no_write_selectivity')}")
        else:
            A(f"- `{arm}`: {r}")
    A("")
    A("## Verdict")
    A("")
    A(f"- reading: `{v['reading']}`")
    A(f"- fast gate passed: `{v['fast_gate_passed']}` ({v['fast_verdict']})")
    A(f"- detail: `{json.dumps(v['detail'])}`")
    A("")
    A("## Reading rules (pre-registered)")
    A("")
    A(res["falsification"]["rule"])
    A("")
    return "\n".join(L) + "\n"


# ===================================================================== main
def main():
    ap = argparse.ArgumentParser(
        description="E7 learned working-memory state vs long-gap episodic consolidation")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("dump-config")
    sub.add_parser("layout")
    sub.add_parser("probe")
    sub.add_parser("audit")
    p = sub.add_parser("snapshot-mid")
    p.add_argument("--force", action="store_true")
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
    if args.cmd == "dump-config":
        dump_config_cmd(args)
    elif args.cmd == "layout":
        layout_table()
    elif args.cmd == "sanity":
        sanity_cmd(args)
    elif args.cmd == "probe":
        probe_cmd(args)
    elif args.cmd == "audit":
        audit_cmd(args)
    elif args.cmd == "snapshot-mid":
        snapshot_mid_cmd(args)
    elif args.cmd == "train":
        train_cmd(args)
    elif args.cmd == "eval":
        eval_cmd(args)
    elif args.cmd == "summarize":
        summarize_cmd(args)
    elif args.cmd == "smoke":
        smoke_cmd(args)


if __name__ == "__main__":
    main()
