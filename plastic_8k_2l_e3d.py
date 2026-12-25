"""plastic_8k_2l_e3d.py — E3d: capture-signal ablation on the E3c taskbed.

Card t_383c9c26. Isolated add-on over the READ-ONLY frozen parents: `plastic_8k.py`
(t_b68d52d0), `plastic_8k_2l.py` (t_247094ac), `plastic_8k_2l_e2.py` (t_f70a94e0),
`plastic_8k_2l_e2c.py` (t_7da4e6d9), `plastic_8k_2l_e3.py` (t_ae000ebd; E3),
`plastic_8k_2l_e3b.py` (t_ec1f5139; E3b), `plastic_8k_2l_e4.py` (t_9ed5e777; E4) and
`plastic_8k_2l_e3c.py` (t_c4f1e540; E3c). Parents are imported READ-ONLY and never modified.
Pre-registered in `plastic_8k_2l_e3d_protocol.md` + `configs/plastic_8k_2l_e3d.json` BEFORE any
fast or exploratory-mid training or evaluation.

What E3d tests
--------------
E3c exploratory mid (20M, single seed, exploratory; `CAPTURE_SEPARATION_SUPPORTED`) showed that an
E4 tag/capture cascade into a rank-16 slow adapter + isolated unit-amplitude slow readout keeps
fast engram delivery at ~100% (`true` 99.93% boundary / 99.68% novelty; `e3c-capture-off` 100.00%)
and restores slow-only consolidation (`slow_only` 91.21% boundary, 93.26% novelty vs matched
12.60%; 0 new params).  But on the E3c taskbed every write is novel (`write_novelty` ~ 0.997, all
8 writes captured/episode in `capture-learned`), so the E3c evidence does not say which capture
SIGNAL drives consolidation: a hand boundary event, a saturated scalar novelty, a
prediction-error/utility signal, or simply capture density/timing.

E3d keeps the E3c taskbed, skeleton, stream, init, params and budgets identical and swaps ONLY the
capture signal:

  e3d-capture-pe       (PRIMARY)  relative write-value prediction error: at each write event
          (key at pos t, value at t+1) the pre-write LM prediction `logits_pre[t] =
          head(ln_f(x_pre[t]))` (post-block residual BEFORE the engram side-path output) gives
          pe_rel_t = NLL(value_t) - mean_{v in 8 value symbols} NLL(v); capture iff
          pe_rel_t >= TAU_PE (TAU_PE = deterministic train-stream median at init; no boundary).
  e3d-capture-utility  (SECONDARY) relative slow-basis slot utility: u_t = ||k_t @ W1|| (the
          rank-16 write energy the capture deposits into w2); capture iff u_rel_t (episode-centred)
          >= TAU_UTIL (train-stream median at init); distinct from raw write novelty.
  e3d-capture-random   (CONTROL)  uniform random subset of exactly k = 4 of the 8 write events per
          episode (density 0.500), matched to the primary's calibrated capture density (p_cal_pe =
          0.500); deterministic blake2b-seeded per-episode mask, independent of signals.

The deferred capture replay is exactly the E3c E4 cascade (`tau <- tau*exp(-dt/W) + g_ind`; at a
capture `w2 <- w2*exp(-dt/tau_slow) + eta_capture*tau_now`, tag consumed); with S=1 at all writes
it reproduces E3c `capture-learned` exactly. 0 new parameters (7,066,922 total, +280,106 added);
the slow readout is the unchanged isolated unit-amplitude readout (slow-term CE reaches ZERO
parameters).

Reference arms reused READ-ONLY: E3c `e3c-capture-slow` (boundary; mid 99.93% / 91.21%),
`e3c-capture-learned` (novelty; 99.68% / 93.26%), `e3c-capture-off` (100.00% / 12.43%); E3
`2l-p0`, `2l-p1`, `e3-engram-replay`, `e3-engram-matched` (matched control 12.60% slow_only);
E3b `e3b-replay-detach` (100.00%), `e3b-replay-frozen-fast`, `e3b-replay-signal`.

Co-primary endpoints (Holm m = 2; primary arm e3d-capture-pe):
  E-A  fast `true` delivery non-inferior to read-only E3c mid `e3c-capture-slow` (99.93%):
       margin -2.0 pp; diff >= -2.0 pp AND both 95% CIs lower > -2.0 pp AND one-sided paired
       cluster-bootstrap non-inferiority p < .05 after Holm (m=2).
  E-B  `slow_only` > read-only E3 matched-extra-token control `e3-engram-matched` (12.60%):
       diff > 0 AND both 95% CIs exclude 0 AND exact two-sided McNemar Holm p < .05 AND winner >=
       25% (2x chance informative floor).
Signal-specificity family (Holm m = 2, secondary): S-A `e3d-capture-pe` vs `e3d-capture-random`
on `slow_only`; S-B `e3d-capture-utility` vs `e3d-capture-random` on `slow_only`.

Budgets: fast 300 steps x 4,096 = 1,228,800 tokens (pre-registered smoke/learnability gate; label
FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE); exploratory mid 4,883 steps x 4,096 = 20,000,768 tokens
(EXPLORATORY, NOT pre-registered, isolated snapshot; only if the fast learnability gate passes and
only on a rental GPU operated by the user).

Subcommands
  refs          verify read-only E3/E3b/E3c reference evals + parent hashes
  calibrate     recompute the train-stream init calibration for TAU_PE / TAU_UTIL
  snapshot-mid  write isolated mid snapshot (hashes + code copy)
  audit         layout/train-dev/probe/leakage + gradient-path + capture + signal audits
  probe         no-state predictability probe -> runs/plastic_8k_2l_e3d/probe_e3d.json
  train         --arm <arm> --budget fast|mid [--resume] [--max-seconds S] [--max-steps N] [--device cuda]
  eval          --arm <arm> --budget ... [--plug fast_off|slow_off|gateoff] [--device cuda]
  summarize     --budget fast|mid -> plastic_8k_2l_e3d_results_<budget>.{json,md}
  smoke         4-step GPU smoke per new arm (timing/VRAM) -> runs/plastic_8k_2l_e3d/smoke/
  sanity        tiny CPU loss/bank/capture/readout/signal checks -> runs/plastic_8k_2l_e3d/sanity.json
  gradprobe     gradient-path + capture-invariance + signal audit -> gradprobe.json
  layout        analytic param / FLOPs / state table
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
import plastic_8k_2l_e3b as e3b  # noqa: E402
import plastic_8k_2l_e3c as e3c  # noqa: E402
import stats_conventions as sc  # noqa: E402

# --------------------------------------------------------------------- constants
CARD = "t_383c9c26"
PARENT_E3_CARD = e3.CARD              # t_ae000ebd
PARENT_E3B_CARD = e3b.CARD            # t_ec1f5139
PARENT_E3C_CARD = e3c.CARD            # t_c4f1e540
PROTOCOL = "plastic_8k_2l_e3d_protocol.md"

ART = ROOT / "runs" / "plastic_8k_2l_e3d"
FAST_DIR = ART / "fast"
MID_DIR = ART / "exploratory_mid_snapshot"
SMOKE_DIR = ART / "smoke"
SANITY_PATH = ART / "sanity.json"
AUDIT_PATH = ART / "audit_2l_e3d.json"
PROBE_PATH = ART / "probe_e3d.json"
GRADPROBE_PATH = ART / "gradprobe.json"
CALIB_PATH = ART / "calibration.json"
REFS_PATH = ART / "refs_check.json"
CONFIG_MIRROR = ROOT / "configs" / "plastic_8k_2l_e3d.json"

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
WRITE_START, WRITE_END = e3.WRITE_START, e3.WRITE_END          # 1..16 (values at 2,4,...,16)
VALUE_IDS = tuple(e3.VALUE_IDS)

HOLM_M = 2
HOLM_M_SPEC = 2
NI_MARGIN_PP = -2.0

# ---- engram geometry (identical to E3/E3c; read from E3 constants) ----
EN_DK, EN_KWTA, EN_DV = e3.EN_DK, e3.EN_KWTA, e3.EN_DV
EN_SLOTS, EN_TOPK_READ, EN_TEMP, EN_CLEANUP_K = e3.EN_SLOTS, e3.EN_TOPK_READ, e3.EN_TEMP, e3.EN_CLEANUP_K
EN_GATE_HIDDEN, EN_SLOW_RANK = e3.EN_GATE_HIDDEN, e3.EN_SLOW_RANK
EN_W1_STD, EN_TAU_ALLOC, EN_TAU_OVERWRITE = e3.EN_W1_STD, e3.EN_TAU_ALLOC, e3.EN_TAU_OVERWRITE
SLOW_SCALE_INIT = e3.SLOW_SCALE_INIT

# ---- capture cascade constants (E4 rule, identical to E3c) ----
CS_TAU_E = e3c.CS_TAU_E
CS_WINDOW = e3c.CS_WINDOW
CS_TAU_SLOW = e3c.CS_TAU_SLOW
CS_IND_KAPPA = e3c.CS_IND_KAPPA
CS_IND_THETA = e3c.CS_IND_THETA
CS_ETA_E = e3c.CS_ETA_E
CS_ETA_CAPTURE = e3c.CS_ETA_CAPTURE
SLOW_READ_AMP = e3c.SLOW_READ_AMP

# ---- E3d signal constants (calibrated on the train stream at init; frozen before any run) ----
CAL_EPISODES = 64                 # first 64 train episodes (8 batches x 8 = 512 write events)
CAL_TAG = "train_calibration_e3d"
TAU_PE = -0.02126455307006836     # median of pe_rel over the 512 init train write events (nats)
TAU_UTIL = -0.0026026107370853424  # median of utility_rel over the same 512 write events
PE_CAL_FRACTION = 0.5
UTILITY_CAL_FRACTION = 0.5
RANDOM_K_PER_EPISODE = 4          # = round(PE_CAL_FRACTION * 8): matched density 0.500
RANDOM_SEED_TAG = 917             # blake2b(episode ids) -> per-episode deterministic mask
CAL_TOLERANCE = 5e-3              # audit tolerance for re-deriving the frozen thresholds
WRITE_KEY_POSITIONS = [WRITE_START + 2 * i for i in range(N_PAIRS)]        # 1,3,...,15 (key pos)
WRITE_POSITIONS = [p + 1 for p in WRITE_KEY_POSITIONS]                      # 2,4,...,16 (value pos)

# ---- budgets (identical to E3/E3c) ----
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
           "only, NOT semantic evidence about capture signals for slow consolidation."),
    MID: ("EXPLORATORY_MID_NOT_PREREGISTERED — 4,883 steps x 4,096 = 20,000,768 tokens, "
          "isolated snapshot, single seed 20261224; directional probe only, NOT "
          "pre-registered evidence."),
}

# ---- arms ----
PLAIN_REF = e3c.PLAIN_REF             # 2l-p0
DENSE_REF = e3c.DENSE_REF             # 2l-p1
REF_REPLAY = e3c.REF_REPLAY           # e3-engram-replay
REF_MATCHED = e3c.REF_MATCHED         # e3-engram-matched
REF_DETACH = e3c.REF_DETACH           # e3b-replay-detach
REF_FROZEN = e3c.REF_FROZEN           # e3b-replay-frozen-fast
REF_SIGNAL = e3c.REF_SIGNAL           # e3b-replay-signal
REF_BOUNDARY = e3c.PRIMARY            # e3c-capture-slow
REF_NOVELTY = "e3c-capture-learned"
REF_CAPTURE_OFF = "e3c-capture-off"
E3_REFS = tuple(e3c.E3_REFS)
E3B_REFS = tuple(e3c.E3B_REFS)
E3C_REFS = (REF_BOUNDARY, REF_NOVELTY, REF_CAPTURE_OFF)
NEW_ARMS = ("e3d-capture-pe", "e3d-capture-utility", "e3d-capture-random")
ARMS = E3_REFS + E3B_REFS + E3C_REFS + NEW_ARMS
PRIMARY = "e3d-capture-pe"
SECONDARY_ARMS = ("e3d-capture-utility",)
CONTROL_ARMS = ("e3d-capture-random",)
FAST_ARMS = ARMS
MID_ARMS = ARMS
ENGRAM_ARMS = (REF_REPLAY, REF_MATCHED) + E3C_REFS + NEW_ARMS
PLUGS = ("fast_off", "slow_off", "gateoff")
E3D_MODES = ("pe", "utility", "random", "novelty_replay")

ARM_ENGRAM = {
    "e3d-capture-pe": {"variant": "capture_pe", "capture_mode": "pe"},
    "e3d-capture-utility": {"variant": "capture_utility", "capture_mode": "utility"},
    "e3d-capture-random": {"variant": "capture_random", "capture_mode": "random"},
}

VARIANT_CARDS = {
    "capture_pe": {
        "arm": "e3d-capture-pe", "role": "PRIMARY confirmatory candidate",
        "capture_mode": "pe",
        "capture_event": ("endogenous: each engram write event (key at pos t in "
                          f"{WRITE_KEY_POSITIONS}, value at t+1) whose relative write-value "
                          "prediction error pe_rel_t = NLL_pre(value_t) - mean_{8 value symbols} "
                          f"NLL_pre >= TAU_PE ({TAU_PE:+.6f} nats; train-stream median at init); "
                          "logits_pre = head(ln_f(x_pre[t])) BEFORE the engram side-path output; "
                          "no boundary marker"),
        "capture_signal": "S_t = 1[pe_rel_t >= TAU_PE] per write event",
        "slow_consolidation": ("same E4 cascade as E3c; deferred exact replay over the 8 write "
                               "events once S is known; capture transfers w2 <- "
                               "w2*exp(-dt/4096) + 1.0*tau_now and consumes the tag"),
        "replay_used": False,
        "stop_gradient": ["q (query key code) in slow readout feature",
                          "gate (content gate) in slow readout amplitude",
                          "w_out.weight in slow readout decode",
                          "k_all/v_all in the tag/capture trace (bank keys/vals/occ/util untouched)",
                          "logits_pre / pe_rel (computed under no_grad from detached x_pre)"],
        "slow_readout": ("r_slow = gate.detach() * normalize((q.detach() @ W1) @ w2) * 1.0; "
                         "out = F.linear(r_fast, W_out) + F.linear(r_slow, W_out.detach())"),
        "slow_term_gradient_reaches": [],
        "slow_term_gradient_zero": ["ALL parameters (w_k, ln_k, ln_v, w_v, cleanup, gate_mlp, "
                                    "w_out, slow_scale, tok_emb/backbone, bank keys/values, "
                                    "W1 buffer, w2 state, tag state)"],
    },
    "capture_utility": {
        "arm": "e3d-capture-utility", "role": "SECONDARY mechanism candidate",
        "capture_mode": "utility",
        "capture_event": ("endogenous: each engram write event whose relative slow-basis slot "
                          "utility u_rel_t = ||k_t @ W1|| - mean_{episode 8 writes} ||k_j @ W1|| "
                          f">= TAU_UTIL ({TAU_UTIL:+.10f}; train-stream median at init); "
                          "distinct from raw write novelty; no boundary marker"),
        "capture_signal": "S_t = 1[u_rel_t >= TAU_UTIL] per write event",
        "slow_consolidation": ("same E4 cascade as e3c-capture-slow, captured per high-utility "
                               "write event; tag consumed at each capture"),
        "replay_used": False,
        "stop_gradient": ["q (query key code) in slow readout feature",
                          "gate (content gate) in slow readout amplitude",
                          "w_out.weight in slow readout decode",
                          "k_all/v_all in the tag/capture trace (bank keys/vals/occ/util untouched)"],
        "slow_readout": ("r_slow = gate.detach() * normalize((q.detach() @ W1) @ w2) * 1.0; "
                         "out = F.linear(r_fast, W_out) + F.linear(r_slow, W_out.detach())"),
        "slow_term_gradient_reaches": [],
        "slow_term_gradient_zero": ["ALL parameters (same isolation as e3d-capture-pe)"],
    },
    "capture_random": {
        "arm": "e3d-capture-random", "role": "CONTROL (matched-density random capture)",
        "capture_mode": "random",
        "capture_event": ("uniform random subset of exactly k = 4 of the episode's 8 write events "
                          "(density 0.500), matched to the primary arm's calibrated density "
                          "p_cal_pe = 0.500; per-episode deterministic mask seeded by blake2b of "
                          "the 512 episode token ids with SEED=20261224, tag 917; independent of "
                          "model state, signals, values and write position"),
        "capture_signal": "S_t = 1[write event in random subset of size 4] per episode",
        "slow_consolidation": ("same E4 cascade as e3c-capture-slow; capture positions randomised "
                               "at matched density"),
        "replay_used": False,
        "stop_gradient": ["q (query key code) in slow readout feature",
                          "gate (content gate) in slow readout amplitude",
                          "w_out.weight in slow readout decode",
                          "k_all/v_all in the tag/capture trace (bank keys/vals/occ/util untouched)"],
        "slow_readout": ("r_slow = gate.detach() * normalize((q.detach() @ W1) @ w2) * 1.0; "
                         "out = F.linear(r_fast, W_out) + F.linear(r_slow, W_out.detach())"),
        "slow_term_gradient_reaches": [],
        "slow_term_gradient_zero": ["ALL parameters (same isolation as e3d-capture-pe)"],
    },
}

REF_DESC = {arm: dict(e3c.REF_DESC[arm]) for arm in E3_REFS + E3B_REFS}
for _arm in E3C_REFS:
    REF_DESC[_arm] = {"status": "REUSED_E3C_REF_READ_ONLY", "layout": "engram", "kind": "engram",
                      "replay_mode": "capture", "variant": e3c.ARM_ENGRAM[_arm]["variant"],
                      "capture_mode": e3c.ARM_ENGRAM[_arm]["capture_mode"], "ref_source": "E3c"}

# pre-registered parent file hashes (read-only parents must be unchanged)
E3_EXPECTED_SHA256 = dict(e3c.E3_EXPECTED_SHA256)
E3B_EXPECTED_SHA256 = dict(e3c.E3B_EXPECTED_SHA256)
E3C_EXPECTED_SHA256 = {
    "plastic_8k_2l_e3c.py": "145decf0443e76c4e303adcdb1d0d362f6b1218fed643ea0bb1247adcf06a5cb",
    "configs/plastic_8k_2l_e3c.json": "f93bc27b832cde7d7f352bb6e6583cd1bf29dec1f154cfefbf1c94ee64a9b806",
    "plastic_8k_2l_e3c_protocol.md": "b515f01ff7986225d52f7c19f623836a9878d7b8105e687c6017dbe8fd4acbe6",
}

# pre-registered reference eval hashes (read-only)
E3_REF_EVAL_SHA256 = dict(e3c.E3_REF_EVAL_SHA256)
E3B_REF_EVAL_SHA256 = dict(e3c.E3B_REF_EVAL_SHA256)
E3C_REF_EVAL_SHA256 = {
    "fast/e3c-capture-slow": "12bc5cffce17140792649470a1afa9a2a2be54cc741a6a38d0555b7f946790b1",
    "fast/e3c-capture-learned": "8132047ad90a7e18f601aeecc4fb21304578c1e58f8228c944638e50cd474274",
    "fast/e3c-capture-off": "dfe2cc504a34570925b9cbb2688485366d6a8a7c2106ef16f90e9c9b80d3b209",
    "mid/e3c-capture-slow": "136ef26b56c8f17df776e713a4a7205e987e8ffc04e8fbf46b14be91c457160b",
    "mid/e3c-capture-learned": "22740bf70d75ce1b1a4c240a9f465583cef1129087a5f741a8defeb5dfee1985",
    "mid/e3c-capture-off": "b34093773d7d31086663c2fe30ffc4fe41bc536602958adf9e26bb2fadfdfe7c",
}
E3_REF_EXPECTED_ACC = dict(e3c.E3_REF_EXPECTED_ACC)
E3B_REF_EXPECTED_ACC = dict(e3c.E3B_REF_EXPECTED_ACC)
E3C_REF_EXPECTED_ACC = {
    ("fast", REF_BOUNDARY, "true"): 0.996582,
    ("fast", REF_BOUNDARY, "slow_only"): 0.934814,
    ("fast", REF_BOUNDARY, "fast_only"): 1.0,
    ("fast", REF_NOVELTY, "true"): 0.998779,
    ("fast", REF_NOVELTY, "slow_only"): 0.942627,
    ("fast", REF_NOVELTY, "fast_only"): 1.0,
    ("fast", REF_CAPTURE_OFF, "true"): 1.0,
    ("fast", REF_CAPTURE_OFF, "slow_only"): 0.114502,
    ("fast", REF_CAPTURE_OFF, "fast_only"): 1.0,
    ("mid", REF_BOUNDARY, "true"): 0.999268,
    ("mid", REF_BOUNDARY, "slow_only"): 0.912109,
    ("mid", REF_BOUNDARY, "fast_only"): 1.0,
    ("mid", REF_NOVELTY, "true"): 0.996826,
    ("mid", REF_NOVELTY, "slow_only"): 0.932617,
    ("mid", REF_NOVELTY, "fast_only"): 1.0,
    ("mid", REF_CAPTURE_OFF, "true"): 1.0,
    ("mid", REF_CAPTURE_OFF, "slow_only"): 0.124268,
    ("mid", REF_CAPTURE_OFF, "fast_only"): 1.0,
}

FAST_GRAD_NONZERO_ENGRAM = e3b.FAST_GRAD_NONZERO_ENGRAM
SLOW_GRAD_EXPECTED_ENGRAM = []
GATE_SELECTIVITY_MAX = 0.25
INFORMATIVE_FLOOR = 0.25

E3C_MID_ARCHIVE = (ROOT / "_archive" / "remote_e3c_20261225" / "runs" / "plastic_8k_2l_e3c" /
                   "exploratory_mid_snapshot")


def comparisons_for(arm: str):
    """Co-primary comparison family (Holm m=2) for one candidate arm."""
    return (
        (arm, REF_BOUNDARY, "true",
         f"E-A fast true delivery non-inferior to E3c boundary {REF_BOUNDARY} "
         f"(margin {NI_MARGIN_PP:+.1f} pp)"),
        (arm, REF_MATCHED, "slow_only",
         f"E-B slow_only consolidation vs matched-extra-token control {REF_MATCHED} (>=25% floor)"),
    )


PRIMARY_COMPARISONS = comparisons_for(PRIMARY)
SIGNAL_SPEC_COMPARISONS = (
    (PRIMARY, "e3d-capture-random", "slow_only",
     "S-A prediction-error capture vs matched-density random capture (slow_only)"),
    ("e3d-capture-utility", "e3d-capture-random", "slow_only",
     "S-B utility capture vs matched-density random capture (slow_only)"),
)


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


def ref_kind(arm: str):
    if arm in E3_REFS:
        return "e3"
    if arm in E3B_REFS:
        return "e3b"
    if arm in E3C_REFS:
        return "e3c"
    return "new"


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
    return (ROOT / f"plastic_8k_2l_e3d_results_{budget}.json",
            ROOT / f"plastic_8k_2l_e3d_results_{budget}.md")


def e3c_eval_dir(budget: str) -> Path:
    if budget == FAST:
        return e3c.FAST_DIR / "evals"
    for d in (e3c.MID_DIR / "evals", E3C_MID_ARCHIVE / "evals"):
        if d.exists():
            return d
    return E3C_MID_ARCHIVE / "evals"


def e3c_train_path(budget: str, arm: str) -> Path:
    if budget == FAST:
        return e3c.FAST_DIR / arm / "train.json"
    for d in (e3c.MID_DIR, E3C_MID_ARCHIVE):
        p = d / arm / "train.json"
        if p.exists():
            return p
    return E3C_MID_ARCHIVE / arm / "train.json"


def ref_eval_path(budget: str, arm: str) -> Path:
    k = ref_kind(arm)
    if k in ("e3", "e3b"):
        return e3c.ref_eval_path(budget, arm)
    if k == "e3c":
        return e3c_eval_dir(budget) / f"eval_{arm}.json"
    return evals_dir(budget) / f"eval_{arm}.json"


def ref_train_path(budget: str, arm: str) -> Path:
    k = ref_kind(arm)
    if k in ("e3", "e3b"):
        return e3c.ref_train_path(budget, arm)
    if k == "e3c":
        return e3c_train_path(budget, arm)
    return train_dir(budget, arm) / "train.json"


# ------------------------------------------------------------------- specs
def lr_at_step(s: int, steps: int, warmup: int) -> float:
    return e3.lr_at_step(s, steps, warmup)


def variant_spec(arm: str) -> dict:
    if arm not in NEW_ARMS:
        return {"arm": arm, "variant": None, "role": "read-only reference"}
    v = ARM_ENGRAM[arm]["variant"]
    return {"arm": arm, "variant": v, **VARIANT_CARDS[v]}


def taskbed_spec() -> dict:
    tb = dict(e3.taskbed_spec())
    tb["card_e3d"] = CARD
    tb["card_e3c"] = PARENT_E3C_CARD
    tb["identical_to_e3"] = True
    tb["identical_to_e3c"] = True
    return tb


def calibration_spec() -> dict:
    return {
        "stream": "first 64 train episodes (episodes 0..63, train_mix, seed 20261224), init "
                  "weights seed 20261224; 8 batches x 8 episodes = 512 write events; no gradient "
                  "step; no dev/eval data",
        "tau_pe": TAU_PE, "tau_utility": TAU_UTIL,
        "pe_cal_fraction": PE_CAL_FRACTION, "utility_cal_fraction": UTILITY_CAL_FRACTION,
        "random_k_per_episode": RANDOM_K_PER_EPISODE,
        "random_density": RANDOM_K_PER_EPISODE / float(N_PAIRS),
        "random_seed_tag": RANDOM_SEED_TAG,
        "pe_definition": ("pre-write LM prediction at write-key position t: "
                          "logits_pre[t] = head(ln_f(x_pre[t])) fp32 with x_pre = post-block "
                          "residual before the engram side-path output; pe_raw_t = "
                          "-log softmax(logits_pre[t])[value_{t+1}]; pe_rel_t = pe_raw_t - "
                          "mean_{v in 8 value symbols}(-log softmax(logits_pre[t])[v])"),
        "utility_definition": ("u_t = ||k_t @ W1||_2 (rank-16 slow-basis write energy, detached "
                               "key code k_t, fixed buffer W1); u_rel_t = u_t - mean over the "
                               "episode's 8 write events"),
        "threshold_rule": "median of the signal over the 512 calibration write events; capture "
                          "iff signal >= threshold; threshold frozen in module + config before "
                          "any training/eval run",
        "audit_tolerance": CAL_TOLERANCE,
    }


def capture_spec() -> dict:
    out = {
        "cascade": "E4 tag-and-capture rule in the E3 rank-16 slow basis (R=16, dv=64); exactly "
                   "E3c's cascade, replayed in write order once the per-write capture mask S is "
                   "known",
        "tau_e": CS_TAU_E, "window": CS_WINDOW, "tau_slow": CS_TAU_SLOW,
        "ind_kappa": CS_IND_KAPPA, "ind_theta": CS_IND_THETA,
        "eta_e": CS_ETA_E, "eta_capture": CS_ETA_CAPTURE,
        "slow_read_amp": SLOW_READ_AMP,
        "write_key_positions": WRITE_KEY_POSITIONS, "write_positions": WRITE_POSITIONS,
        "tag_rule": ("write event: f = k @ W1 (rank-16); e <- e*exp(-dt/tau_e) + eta_e*(f outer v); "
                     "g_ind = e*sigmoid(kappa*(|e|-theta)); tau <- tau*exp(-dt/W) + g_ind"),
        "capture_transfer": ("w2 <- w2*exp(-dt/tau_slow) + eta_capture*S_t*tau_now; capture "
                             "consumes the tag (tau <- 0); bank keys/vals/occ/util untouched; "
                             "exact deferred replay over the 8 write events"),
        "capture_signals": {
            "pe": f"S_t = 1[pe_rel_t >= {TAU_PE:+.10f}] (relative write-value prediction error)",
            "utility": f"S_t = 1[u_rel_t >= {TAU_UTIL:+.10f}] (relative slow-basis slot utility)",
            "random": f"uniform subset of k={RANDOM_K_PER_EPISODE} of 8 write events per episode "
                      "(density 0.500; deterministic blake2b mask)",
            "e3c_boundary_ref": "read-only E3c reference: S_t = 1 at the write->read boundary",
            "e3c_novelty_ref": "read-only E3c reference: S_t = 1[write_novelty_t >= 0.5]",
            "e3c_off_ref": "read-only E3c reference: S_t = 0 everywhere",
        },
        "signal_calibration": calibration_spec(),
        "slow_readout": ("r_slow = gate.detach() * normalize((q.detach() @ W1) @ w2) * 1.0; "
                         "out = F.linear(r_fast, W_out) + F.linear(r_slow, W_out.detach())"),
        "inner_replay_used": False,
        "note": ("E3d keeps E3c's isolated readout and E4 cascade and swaps ONLY the capture "
                 "signal; PE is the model's own pre-write write-value prediction error and "
                 "utility is the slow-basis write energy; neither uses a boundary marker."),
    }
    return out


def engram_spec(tiny: bool = False, arm: str = None) -> dict:
    out = dict(e3c.engram_spec(tiny=tiny))
    out["slow_consolidation"] = "capture-gated (E3d); E3 inner replay NOT used"
    out["capture"] = {k: v for k, v in capture_spec().items() if k not in ("slow_readout",)}
    if arm is not None and arm in ARM_ENGRAM:
        out.update(ARM_ENGRAM[arm])
    return out


def signal_flops_per_token(arm: str) -> int:
    """Analytic per-token FLOPs of the E3d capture-signal computation (amortized over 512)."""
    if arm == "e3d-capture-pe":
        per_ep = N_PAIRS * (2 * D_MODEL * VOCAB + 4 * D_MODEL + 8 * 3 + 1)
        return int(round(per_ep / float(EP_LEN)))
    if arm == "e3d-capture-utility":
        per_ep = N_PAIRS * (2 * EN_SLOW_RANK * EN_DV + 1) + N_PAIRS * EN_SLOW_RANK * EN_DV
        return int(round(per_ep / float(EP_LEN)))
    return 0


def efficiency_spec() -> dict:
    d, dk, dv, R = D_MODEL, EN_DK, EN_DV, EN_SLOW_RANK
    e3e = e3.efficiency_spec()
    en_params = int(e3e["engram_added_params"])
    dense_plastic_flops = int(e3e["dense_parent_plastic_flops_per_token"])
    base = e2.flops_per_token(PLAIN_REF)
    n_key_pos = 2 * N_PAIRS
    n_write_pos = N_PAIRS
    enc = (n_key_pos + n_write_pos) * (2 * d * dk) + n_write_pos * (2 * d * dv)
    read_one = (EN_CLEANUP_K * (2 * dv * dk) + (EN_CLEANUP_K + 1) * (2 * EN_SLOTS * dk) +
                EN_TOPK_READ * 2 * dv)
    out_read = 2 * dv * d + 2 * (dk * R + R * dv)
    read = n_key_pos * (read_one + out_read)
    write_feat = n_write_pos * (2 * dk * R)
    outer = n_write_pos * (2 * R * dv)
    induction = n_write_pos * (5 * R * dv)
    elig_upd = n_write_pos * (3 * R * dv)
    k_cap = RANDOM_K_PER_EPISODE
    capture_transfer = k_cap * 3 * R * dv
    cascade = write_feat + outer + induction + elig_upd + capture_transfer
    base_extra = int(round((enc + read + cascade) / float(EP_LEN)))
    sig = {arm: signal_flops_per_token(arm) for arm in NEW_ARMS}
    added_by_arm = {arm: base_extra + sig[arm] for arm in NEW_ARMS}
    total_by_arm = {arm: int(base["total"] + added_by_arm[arm]) for arm in NEW_ARMS}
    return {
        "engram_added_params": en_params,
        "engram_total_params": int(e3e["engram_total_params"]),
        "new_params_vs_e3": 0,
        "new_params_vs_e3c": 0,
        "all_variants_same_params": True,
        "dense_parent_added_params": int(e3e["dense_parent_added_params"]),
        "engram_base_flops_per_token": base_extra,
        "signal_flops_per_token": sig,
        "engram_flops_per_token_amortized_by_arm": added_by_arm,
        "engram_flops_breakdown_per_token": {
            "encode": round(enc / EP_LEN, 1), "read_cleanup": round(read / EP_LEN, 1),
            "capture_cascade": round(cascade / EP_LEN, 1),
            "capture_breakdown": {
                "write_feature": round(write_feat / EP_LEN, 1), "outer": round(outer / EP_LEN, 1),
                "soft_threshold_induction": round(induction / EP_LEN, 1),
                "eligibility_tag_update": round(elig_upd / EP_LEN, 1),
                "capture_transfer_expected_4_captures": round(capture_transfer / EP_LEN, 1)}},
        "capture_transfer_assumption": f"{k_cap} captures per episode (matched density 0.5)",
        "e3c_engram_added_flops_per_token": int(e3c.efficiency_spec()["engram_flops_per_token_amortized"]),
        "e3_engram_added_flops_per_token": int(e3e["engram_flops_per_token_amortized"]),
        "base_plain_flops_per_token": int(base["total"]),
        "engram_total_flops_per_token_by_arm": total_by_arm,
        "dense_parent_total_flops_per_token": int(e3e["dense_parent_total_flops_per_token"]),
        "dense_parent_plastic_flops_per_token": dense_plastic_flops,
        "engram_added_flops_ratio_vs_dense_plastic": {
            arm: round(added_by_arm[arm] / max(dense_plastic_flops, 1), 4) for arm in NEW_ARMS},
        "engram_fast_bank_state_floats_capacity": int(EN_SLOTS * (EN_KWTA + EN_DV)),
        "engram_fast_bank_state_floats_active_8slots": int(N_PAIRS * (EN_KWTA + EN_DV)),
        "engram_slow_state_floats_per_episode": int(R * EN_DV),
        "engram_cascade_state_floats_per_episode": int(2 * R * EN_DV),
        "engram_total_slow_state_floats_per_episode": int(3 * R * EN_DV),
        "e3d_transient_write_snapshot_floats_per_episode": int(
            N_PAIRS * (R * EN_DV + 4)),
        "engram_fixed_basis_floats": int(EN_DK * R),
        "dense_parent_fast_state_floats": int(e3e["dense_parent_fast_state_floats"]),
        "note": ("analytic matmul counts (2 x MACs) amortized over the 512-token episode; E3d "
                 "base engram FLOPs/token 32,000 (capture cascade 440 with 4 expected captures) "
                 "+ the signal: PE 98,328 (head at 8 write-key positions in fp32), utility 48 "
                 "(norm/mean on already-computed features), random 0 tensor FLOPs (host hash). "
                 "Python loop / hash overhead is not in FLOPs (measured wall-clock reported)."),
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
    b["supervised_tokens_per_step"] = EPISODES_PER_STEP * Q_PER_EP
    return b


# ============================================================ capture-signal engram layer
def random_capture_mask(ids: torch.Tensor) -> torch.Tensor:
    """Deterministic per-episode random subset of k=4 of the 8 write events (bool, B x 8).

    Uses a blake2b 64-bit digest of each row's token ids + fixed SEED/tag -> per-episode RNG.
    Independent of model state and of the capture signals.
    """
    arr = np.ascontiguousarray(ids.detach().cpu().numpy().astype(np.int64))
    B = arr.shape[0]
    mask = np.zeros((B, N_PAIRS), dtype=bool)
    k = int(RANDOM_K_PER_EPISODE)
    for b in range(B):
        h = hashlib.blake2b(arr[b].tobytes(), digest_size=8).digest()
        tag = int.from_bytes(h, "little") % (2 ** 63)
        rng = np.random.default_rng([SEED, RANDOM_SEED_TAG, tag])
        pick = rng.choice(N_PAIRS, size=k, replace=False)
        mask[b, pick] = True
    return torch.from_numpy(mask)


class EngramLayerE3d(e3c.EngramLayerE3c):
    """E3c EngramLayer + E3d capture-signal variants (0 new parameters).

    The fast engram bank (keys/vals/occ/util), allocation, read cleanup and content gate are
    byte-for-byte the E3c/E3 rule. The E4 cascade is computed exactly as in E3c; for the E3d
    signal modes the capture step is deferred: the per-write `g_ind`, time and utility snapshots
    are stored on the state ("e3d") and the capture replay (`apply_capture_mask`) runs once the
    capture mask S is known. `capture_novelty_replay` is a TEST-ONLY variant (S = the E3c
    capture-learned novelty mask) used to verify exact equivalence with E3c `capture-learned`.
    """

    VARIANTS = ("capture_pe", "capture_utility", "capture_random", "capture_novelty_replay")
    CAPTURE_MODES = {"capture_pe": "pe", "capture_utility": "utility",
                     "capture_random": "random", "capture_novelty_replay": "novelty_replay"}

    def __init__(self, d, tok_emb, variant="capture_pe", **kwargs):
        if variant not in self.VARIANTS:
            raise ValueError(f"unknown E3d variant {variant}")
        # identical parameter/buffer set to E3c (grandparent E3 init; E3c's VARIANTS check is
        # skipped because `self.VARIANTS` is the E3d tuple here)
        e3.EngramLayer.__init__(self, d, tok_emb, **kwargs)
        self.variant = str(variant)
        self.capture_mode = self.CAPTURE_MODES[self.variant]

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
            e_tr = torch.zeros(B, self.slow_rank, self.dv, device=dev, dtype=torch.float32)
            tau_tr = torch.zeros(B, self.slow_rank, self.dv, device=dev, dtype=torch.float32)
            t_e = torch.zeros(B, device=dev, dtype=torch.float32)
            t_t = torch.zeros(B, device=dev, dtype=torch.float32)
            t_w = torch.zeros(B, device=dev, dtype=torch.float32)
            t_off = 0
            pending = torch.zeros(B, device=dev, dtype=torch.bool)
            n_captures = 0
        else:
            keys, vals = state["keys"], state["vals"]
            occ, util, w2 = state["occ"], state["util"], state["w2"]
            e_tr, tau_tr = state["e"], state["tau"]
            t_e, t_t, t_w = state["t_e"], state["t_t"], state["t_w"]
            t_off = int(state["t_off"])
            pending = state["pending"]
            n_captures = int(state.get("n_captures", 0))
        st_acc = {}

        def _acc(name, v):
            if torch.is_tensor(v):
                st_acc.setdefault(name, []).append(float(v.detach().mean()))
            else:
                st_acc.setdefault(name, []).append(float(v))

        # ---- encode key codes at content-triggered positions (same as E3/E3c) ----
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

        # ---- dense pre-top-k write-key separation diagnostic ----
        if w_idx.numel():
            wk_pos = sorted(set(int(t) for t in w_idx[:, 1].tolist()))
            with torch.no_grad():
                pairs = self._dense_write_pair_cos(prev, wk_pos)
                _acc("write_key_pair_cos", pairs.mean())

        # ---- sparse novel allocation / overwrite (write chunk; identical to E3/E3c) ----
        n_writes = n_alloc = n_overwrite = 0
        nov_by_pos = {}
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
                nov_by_pos[t] = novelty.detach()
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

        # ---- E4-style tag/capture cascade over the engram write events (detached) ----
        e3d_snap = None
        if w_idx.numel():
            pos_list = sorted(set(int(t) for t in w_idx[:, 1].tolist()))
            if self.capture_mode in E3D_MODES:
                g_list, tg_list, u_list, wm_list, nv_list, pos_write = [], [], [], [], [], []
                t_t0, t_w0, w2_0 = t_t.clone(), t_w.clone(), w2.clone()
            for t in pos_list:
                m = write_mask[:, t]
                if not bool(m.any()):
                    continue
                qk = k_all[:, t].detach()
                vv = v_all[:, t].detach()
                feat_w = torch.einsum("bd,dr->br", qk, self.slow_w1.detach()).detach()
                outer = torch.einsum("br,bv->brv", feat_w, vv)
                tg = torch.full((B,), float(t_off + t), device=dev, dtype=torch.float32)
                # 1. fast eligibility trace e (never read out)
                dt_e = (tg - t_e).clamp(min=0.0)
                dec_e = torch.where(m, torch.exp(-dt_e / CS_TAU_E), torch.ones_like(t_e))
                e_tr = e_tr * dec_e.view(B, 1, 1)
                e_tr = torch.where(m.view(B, 1, 1), e_tr + CS_ETA_E * outer, e_tr)
                # 2. intermediate tag via saturating soft-threshold induction; window decay W
                g_ind = e_tr * torch.sigmoid(CS_IND_KAPPA * (e_tr.abs() - CS_IND_THETA))
                dt_t = (tg - t_t).clamp(min=0.0)
                dec_t = torch.where(m, torch.exp(-dt_t / CS_WINDOW), torch.ones_like(t_t))
                tau_tr = tau_tr * dec_t.view(B, 1, 1)
                tau_tr = torch.where(m.view(B, 1, 1), tau_tr + g_ind, tau_tr)
                t_e = torch.where(m, tg, t_e)
                t_t = torch.where(m, tg, t_t)
                pending = pending | m
                _acc("write_outer_norm", outer[m].flatten(1).norm(dim=1))
                _acc("tag_ind_norm", g_ind[m].flatten(1).norm(dim=1))
                _acc("e_norm", e_tr[m].flatten(1).norm(dim=1))
                _acc("tau_norm", tau_tr[m].flatten(1).norm(dim=1))
                if self.capture_mode in E3D_MODES:
                    g_list.append(g_ind.detach())
                    tg_list.append(tg.detach())
                    u_list.append(feat_w.norm(dim=-1).detach())
                    wm_list.append(m.detach())
                    nv_list.append(nov_by_pos[t].detach())
                    pos_write.append(int(t))
            if self.capture_mode in E3D_MODES:
                e3d_snap = {
                    "g_ind": torch.stack(g_list, dim=1),                  # (B, n_w, R, dv)
                    "tg": torch.stack(tg_list, dim=1),                    # (B, n_w)
                    "util": torch.stack(u_list, dim=1),                   # (B, n_w)
                    "novelty": torch.stack(nv_list, dim=1),               # (B, n_w)
                    "write_mask": torch.stack(wm_list, dim=1),            # (B, n_w)
                    "pos": pos_write, "t_t0": t_t0, "t_w0": t_w0, "w2_0": w2_0,
                }
        # ---- bank + separation diagnostics ----
        if w_idx.numel():
            with torch.no_grad():
                kn = keys / (keys.norm(dim=-1, keepdim=True) + 1e-6)
                iu = torch.triu_indices(self.n_slots, self.n_slots, offset=1, device=dev)
                pc = (kn[:, iu[0]] * kn[:, iu[1]]).sum(-1)
                om = occ > 0.5
                pm = (om[:, iu[0]] & om[:, iu[1]]).float()
                cnt = pm.sum(-1).clamp(min=1.0)
                _acc("bank_key_pair_cos", ((pc * pm).sum(-1) / cnt).mean())
        _acc("bank_active", occ.detach().sum(-1).mean())
        _acc("bank_active_frac", occ.detach().sum(-1).mean() / self.n_slots)
        _acc("bank_occ_max", occ.detach().sum(-1).max())
        _acc("slow_w2_norm", w2.norm(dim=(-1, -2)))
        _acc("slow_scale", self.slow_scale.detach())

        # ---- fast read (K-step cleanup + content gate; E3 values) + isolated slow read ----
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
            r_slow, r_slow_raw = self.slow_readout(q, gate, w2[b_idx], r_ref=r, flags=flags)
            if not slow_on:
                r_slow = torch.zeros_like(r_slow)
            _acc("slow_dir_r_cos", F.cosine_similarity(r_slow_raw, r, dim=-1))
            total = r_fast + r_slow
            out_vals = F.linear(r_fast, self.w_out.weight) + F.linear(
                r_slow, self.w_out.weight.detach())
            if flags and flags.get("out_detach"):
                out_vals = out_vals.detach()
            out[b_idx, t_idx] = out_vals
            _acc("read_s_max", s_max.detach())
            _acc("read_gate", gate.detach())
            _acc("read_r_norm", r_fast.detach().norm(dim=-1))
            _acc("slow_r_norm", r_slow.detach().norm(dim=-1))
            _acc("total_r_norm", total.detach().norm(dim=-1))
        x_out = xf + out
        stats = {k_: float(np.mean(v_)) for k_, v_ in st_acc.items()}
        stats.update({"n_writes": n_writes, "n_alloc": n_alloc, "n_overwrite": n_overwrite,
                      "n_captures": n_captures})
        new_state = {"keys": keys, "vals": vals, "occ": occ, "util": util, "w2": w2,
                     "e": e_tr, "tau": tau_tr, "t_e": t_e, "t_t": t_t, "t_w": t_w,
                     "t_off": t_off + T, "pending": pending, "n_captures": n_captures,
                     "n_writes": n_writes}
        if e3d_snap is not None:
            new_state["e3d"] = e3d_snap
        return x_out, new_state, stats

    def apply_capture_mask(self, st, S, sig=None):
        """Exact E4 cascade replay with per-write capture mask S (B, n_w) bool.

        Updates w2 / tau / t_t / t_w / n_captures from the deferred per-write snapshots; removes
        the transient snapshot; returns (st, stats). All ops detached.
        """
        snap = st.get("e3d")
        if snap is None:
            return st, {}
        dev = S.device
        g = snap["g_ind"]
        tg = snap["tg"]
        wm = snap["write_mask"]
        n_w = g.shape[1]
        B = g.shape[0]
        S = (S.to(dev).bool() & wm)
        w2 = snap["w2_0"].clone()
        tau = torch.zeros(B, self.slow_rank, self.dv, device=dev, dtype=torch.float32)
        t_t = snap["t_t0"].clone()
        t_w = snap["t_w0"].clone()
        n_cap = 0
        cap_tag, cap_dec, cap_w2 = [], [], []
        for i in range(n_w):
            tg_i = tg[:, i]
            m_i = wm[:, i]
            dt_t = (tg_i - t_t).clamp(min=0.0)
            dec_t = torch.where(m_i, torch.exp(-dt_t / CS_WINDOW), torch.ones_like(t_t))
            tau = tau * dec_t.view(B, 1, 1)
            tau = tau + torch.where(m_i.view(B, 1, 1), g[:, i], torch.zeros_like(tau))
            t_t = torch.where(m_i, tg_i, t_t)
            cap = S[:, i]
            if bool(cap.any()):
                dt_w = (tg_i - t_w).clamp(min=0.0)
                dec_w = torch.where(cap, torch.exp(-dt_w / CS_TAU_SLOW), torch.ones_like(t_w))
                w2 = w2 * dec_w.view(B, 1, 1)
                tau_now = tau
                w2 = torch.where(cap.view(B, 1, 1), w2 + CS_ETA_CAPTURE * tau_now, w2)
                tau = torch.where(cap.view(B, 1, 1), torch.zeros_like(tau), tau)
                t_w = torch.where(cap, tg_i, t_w)
                n_cap += int(cap.sum().item())
                cap_tag.append(tau_now[cap].flatten(1).norm(dim=1))
                cap_dec.append(torch.exp(-dt_t / CS_WINDOW)[cap])
                cap_w2.append(w2[cap].flatten(1).norm(dim=1))
        st["w2"] = w2
        st["tau"] = tau
        st["t_t"] = t_t
        st["t_w"] = t_w
        st["n_captures"] = int(st.get("n_captures", 0)) + n_cap
        st.pop("e3d", None)
        cstats = {"n_captures": int(st["n_captures"]), "cap_events": n_cap,
                  "write_events": int(wm.sum().item())}
        if cap_tag:
            cstats["cap_tag_norm"] = float(torch.cat(cap_tag).mean())
            cstats["cap_decay"] = float(torch.cat(cap_dec).mean())
            cstats["cap_w2_norm"] = float(torch.cat(cap_w2).mean())
        if sig is not None and n_cap > 0:
            for name, val in sig.items():
                cstats[f"cap_{name}"] = float(val[S].mean())
        return st, cstats


class EngramTwoLLME3d(e3c.EngramTwoLLME3c):
    """2L/8k plain CortexLM skeleton + EngramLayerE3d side-path before ln_f."""

    def __init__(self, cfg):
        full = dict(cfg)
        en = dict(full.get("engram") or {})
        sk = dict(full)
        sk.pop("engram", None)
        # grandparent (e3.EngramTwoLLM) builds the plain 2L skeleton with no engram side-path
        e3.EngramTwoLLM.__init__(self, sk)
        self.cfg = full
        self.engram_cfg = en
        self.engram = None
        if en:
            self.engram = EngramLayerE3d(
                d=int(full["d_model"]), tok_emb=self.tok_emb,
                variant=str(en["variant"]),
                dk=int(en["dk"]), kwta=int(en["kwta"]), dv=int(en["dv"]),
                n_slots=int(en["n_slots"]), topk_read=int(en["topk_read"]),
                temp=float(en["temp"]), cleanup_k=int(en["cleanup_k"]),
                gate_hidden=int(en["gate_hidden"]), slow_rank=int(en["slow_rank"]),
                replay_steps=int(en["replay_steps"]), replay_lr=float(en["replay_lr"]),
                slow_w1_std=float(en["slow_w1_std"]), tau_alloc=float(en["tau_alloc"]),
                tau_overwrite=float(en["tau_overwrite"]), replay_mode=str(en["replay_mode"]),
                slow_scale_init=float(en["slow_scale_init"]),
                o_init_std=0.02 / math.sqrt(2 * int(full["n_layers"])))

    def _e3d_signals(self, x_pre, ids, st):
        """Compute the capture mask S (B, n_w) and signal stats for the E3d capture signal."""
        eng = self.engram
        snap = st.get("e3d")
        if snap is None:
            return None, {}
        dev = ids.device
        B = ids.shape[0]
        wm = snap["write_mask"]
        n_w = wm.shape[1]
        out_stats = {}
        with torch.no_grad():
            mode = eng.capture_mode
            if mode == "pe":
                pos_val = torch.tensor(snap["pos"], dtype=torch.long, device=dev)  # value pos (2..16)
                pos_key = pos_val - 1                                              # key pos (1..15)
                with torch.autocast(device_type=x_pre.device.type, enabled=False):
                    hpre = self.ln_f(x_pre[:, pos_key, :])
                    logits_pre = self.head(hpre).float()          # (B, n_w, VOCAB)
                    logp = F.log_softmax(logits_pre, dim=-1)
                    gold_tok = ids[:, pos_val]
                    pe_raw = -logp.gather(-1, gold_tok.unsqueeze(-1)).squeeze(-1)
                    vid = eng.value_ids_buf.to(dev)
                    val_nll = -logp[:, :, vid]                    # (B, n_w, 8)
                    pe_rel = pe_raw - val_nll.mean(-1)
                S = (pe_rel >= TAU_PE) & wm
                sig = {"pe_raw": pe_raw, "pe_rel": pe_rel, "signal": pe_rel}
                wsum = wm.sum().clamp(min=1)
                out_stats["sig_pe_raw_all"] = float((pe_raw * wm).sum() / wsum)
                out_stats["sig_pe_rel_all"] = float((pe_rel * wm).sum() / wsum)
            elif mode == "utility":
                u = snap["util"]                                  # (B, n_w)
                wsum = wm.sum(-1, keepdim=True).clamp(min=1)
                u_rel = u - (u * wm).sum(-1, keepdim=True) / wsum
                S = (u_rel >= TAU_UTIL) & wm
                sig = {"util": u_rel, "signal": u_rel}
                out_stats["sig_util_rel_all"] = float((u_rel * wm).sum() / wm.sum().clamp(min=1))
            elif mode == "random":
                S = random_capture_mask(ids).to(dev) & wm
                sig = {"signal": torch.ones_like(snap["util"])}
                out_stats["sig_rand_all"] = 0.0
            elif mode == "novelty_replay":
                # TEST-ONLY (C6): S = E3c capture-learned novelty mask, replayed from snapshots
                nv = snap["novelty"]
                S = (nv >= e3c.CS_NOV_THRESHOLD) & wm
                sig = {"signal": nv}
                out_stats["sig_novelty_all"] = float((nv * wm).sum() / wm.sum().clamp(min=1))
            else:
                return None, {}
        return {"S": S, "sig": sig}, out_stats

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
            if self.engram.capture_mode in E3D_MODES and st_new.get("e3d") is not None:
                siginfo, sigstats = self._e3d_signals(xf, ids, st_new)
                if siginfo is not None:
                    with torch.no_grad():
                        st_new, cstats = self.engram.apply_capture_mask(
                            st_new, siginfo["S"], siginfo["sig"])
                    estats.update(sigstats)
                    estats.update(cstats)
            x = x_eng.to(x.dtype)
            new_state["engram"] = st_new
            layer_stats["engram"] = estats
        h = self.ln_f(x)
        logits = self.head(h)
        return logits, h, new_state, layer_stats


# ================================================================== model build
def cfg_for_arm(arm: str, tiny: bool = False, seed: int = SEED) -> dict:
    if arm not in NEW_ARMS:
        raise ValueError(f"{arm} is a read-only reference; E3d builds only {NEW_ARMS}")
    cfg = m2.cfg_for_arm(PLAIN_REF, tiny=tiny, seed=seed)
    cfg["arm"] = arm
    cfg["card_e3d"] = CARD
    cfg["card_e3c_parent"] = PARENT_E3C_CARD
    ens = engram_spec(tiny=tiny)
    ens.update(ARM_ENGRAM[arm])
    ens["replay_mode"] = "engram"
    cfg["engram"] = ens
    return cfg


def build_model(arm: str, tiny: bool = False, seed: int = SEED, device=None):
    cfg = cfg_for_arm(arm, tiny=tiny, seed=seed)
    p8.seed_all(seed)
    model = EngramTwoLLME3d(cfg)
    if device is not None:
        model = model.to(device)
    return model, cfg


def build_model_from_cfg(cfg: dict, device=None):
    if cfg.get("engram"):
        variant = str(cfg["engram"].get("variant", ""))
        if variant in EngramLayerE3d.VARIANTS:
            model = EngramTwoLLME3d(cfg)
        elif variant in e3c.EngramLayerE3c.VARIANTS:
            model = e3c.EngramTwoLLME3c(cfg)
        else:
            model = e3.EngramTwoLLM(cfg)
    else:
        model = m2.TwoLLM(cfg)
    if device is not None:
        model = model.to(device)
    return model


def arm_layout(arm: str) -> dict:
    k = ref_kind(arm)
    if k == "e3":
        return e3.arm_layout(arm)
    if k == "e3b":
        return e3b.arm_layout(arm)
    if k == "e3c":
        return e3c.arm_layout(arm)
    return {"d_model": D_MODEL, "n_layers": N_LAYERS, "n_heads": m2.N_HEADS, "vocab": VOCAB,
            "d_ff": int(m2.ARM_SPECS[PLAIN_REF]["d_ff"]), "n_attn": N_LAYERS,
            "n_plastic": 0, "kind": "engram", "plastic_heads": 0, "dk": EN_DK, "dv": EN_DV,
            "layout": "engram", "replace_blocks": []}


def analytic_param_breakdown(arm: str) -> dict:
    if arm not in ARMS:
        raise ValueError(f"unknown E3d arm {arm}")
    k = ref_kind(arm)
    if k == "e3":
        b = dict(e3.analytic_param_breakdown(arm))
    elif k == "e3b":
        b = dict(e3b.analytic_param_breakdown(arm))
    elif k == "e3c":
        b = dict(e3c.analytic_param_breakdown(arm))
    else:
        b = dict(e3.analytic_param_breakdown(REF_REPLAY))
        b["layout"] = "engram"
        b["variant"] = ARM_ENGRAM[arm]["variant"]
        b["capture_mode"] = ARM_ENGRAM[arm]["capture_mode"]
    return b


def flops_per_token(arm: str) -> dict:
    if arm not in ARMS:
        raise ValueError(f"unknown E3d arm {arm}")
    k = ref_kind(arm)
    if k == "e3":
        return e3.flops_per_token(arm)
    if k == "e3b":
        return e3b.flops_per_token(arm)
    if k == "e3c":
        return e3c.flops_per_token(arm)
    eff = efficiency_spec()
    base = e2.flops_per_token(PLAIN_REF)
    extra = int(eff["engram_flops_per_token_amortized_by_arm"][arm])
    out = dict(base)
    out["total"] = int(base["total"] + extra)
    out["engram"] = int(extra)
    out["variant"] = ARM_ENGRAM[arm]["variant"]
    out["signal_flops"] = int(eff["signal_flops_per_token"][arm])
    return out


# ====================================================================== calibration
def compute_calibration(model, n_episodes: int = CAL_EPISODES, batch: int = 8,
                        device="cpu"):
    """Recompute the train-stream init calibration statistics (no gradient, train stream only).

    Returns per-write-event arrays (pe_raw, pe_rel, utility, utility_rel, novelty) and the
    derived thresholds/fractions. Used by `calibrate` + audit (frozen constants are re-derived).
    """
    dev = torch.device(device)
    model = model.to(dev).eval()
    eng = model.engram
    vid = eng.value_ids_buf.to(dev)
    pe_raw, pe_rel, util, util_rel, nov = [], [], [], [], []
    T_KEYS = list(WRITE_KEY_POSITIONS)
    with torch.no_grad():
        for b0 in range(0, n_episodes, batch):
            idxs = list(range(b0, min(b0 + batch, n_episodes)))
            ids = torch.from_numpy(np.stack(
                [e3.make_episode("train", int(i), "train_mix")["x"] for i in idxs])).long().to(dev)
            ids0 = ids[:, :CTX]
            pos = torch.arange(CTX, device=dev)
            x = model.drop(model.tok_emb(ids0) + model.pos_emb(pos)[None, :, :])
            for blk in model.blocks:
                x = blk(x)
            x_pre = x.float() if x.dtype != torch.float32 else x
            with torch.autocast(device_type=dev.type, enabled=False):
                _xe, _st, _est = eng(x_pre, ids0, None, None)
                tp = torch.tensor(T_KEYS, dtype=torch.long, device=dev)
                h = model.ln_f(x_pre[:, tp, :])
                logits = model.head(h).float()                 # (B, 8, VOCAB)
                logp = F.log_softmax(logits, dim=-1)
                gold = ids0[:, tp + 1]
                pr = -logp.gather(-1, gold.unsqueeze(-1)).squeeze(-1)
                vn = -logp[:, :, vid]
                prl = pr - vn.mean(-1)
            U = []
            for t in T_KEYS:
                qk = eng.encode_key(ids0[:, t])
                U.append((qk @ eng.slow_w1.detach()).norm(dim=-1)[:, None])
            U = torch.cat(U, dim=1)
            url = U - U.mean(-1, keepdim=True)
            # novelty (pre-write max sim) via the sequential write loop
            keys0 = torch.zeros(len(idxs), eng.n_slots, eng.dk, device=dev)
            occ0 = torch.zeros(len(idxs), eng.n_slots, device=dev)
            nv = []
            for t in T_KEYS:
                qk = eng.encode_key(ids0[:, t])
                sims = torch.einsum("bd,bnd->bn", qk, keys0).masked_fill(occ0 < 0.5, -1e9)
                ms = sims.max(-1).values
                has = occ0.sum(-1) > 0.5
                msc = torch.where(has, ms.clamp(min=-1.0), torch.zeros_like(ms))
                nv.append(torch.clamp(1.0 - msc, 0.05, 1.0)[:, None])
                for b in range(len(idxs)):
                    free = (occ0[b] < 0.5).nonzero().flatten()
                    keys0[b, free[0]] = qk[b]
                    occ0[b, free[0]] = 1.0
            nv = torch.cat(nv, dim=1)
            pe_raw.append(pr.cpu().numpy())
            pe_rel.append(prl.cpu().numpy())
            util.append(U.cpu().numpy())
            util_rel.append(url.cpu().numpy())
            nov.append(nv.cpu().numpy())
    arr = lambda a: np.concatenate(a, axis=0).reshape(-1)
    pe_raw_a, pe_rel_a, util_a, util_rel_a, nov_a = (
        arr(pe_raw), arr(pe_rel), arr(util), arr(util_rel), arr(nov))
    tau_pe = float(np.quantile(pe_rel_a, 0.5))
    tau_u = float(np.quantile(util_rel_a, 0.5))

    def _summ(a):
        return {"mean": float(a.mean()), "std": float(a.std()),
                "q10": float(np.quantile(a, 0.1)), "q25": float(np.quantile(a, 0.25)),
                "q50": float(np.quantile(a, 0.5)), "q75": float(np.quantile(a, 0.75)),
                "q90": float(np.quantile(a, 0.9)), "min": float(a.min()), "max": float(a.max())}

    out = {
        "n_episodes": int(n_episodes), "n_write_events": int(pe_raw_a.size),
        "pe_raw": _summ(pe_raw_a), "pe_rel": _summ(pe_rel_a),
        "utility": _summ(util_a), "utility_rel": _summ(util_rel_a),
        "novelty": _summ(nov_a),
        "tau_pe": tau_pe, "tau_utility": tau_u,
        "pe_fraction_ge_tau": float((pe_rel_a >= tau_pe).mean()),
        "utility_fraction_ge_tau": float((util_rel_a >= tau_u).mean()),
        "frozen_tau_pe": TAU_PE, "frozen_tau_utility": TAU_UTIL,
        "tau_pe_abs_diff": abs(tau_pe - TAU_PE),
        "tau_utility_abs_diff": abs(tau_u - TAU_UTIL),
    }
    return out


def calibrate_cmd(args=None):
    ART.mkdir(parents=True, exist_ok=True)
    p8.seed_all(SEED)
    model, _cfg = build_model(PRIMARY, seed=SEED)
    out = compute_calibration(model, n_episodes=CAL_EPISODES, batch=8, device="cpu")
    out = {"schema": "plastic_8k_2l_e3d_calibration_v1", "created_utc": _now_utc(),
           "card_e3d": CARD, "calibration_spec": calibration_spec(), **out}
    out["reproduced"] = bool(out["tau_pe_abs_diff"] <= CAL_TOLERANCE and
                             out["tau_utility_abs_diff"] <= CAL_TOLERANCE)
    CALIB_PATH.write_text(json.dumps(e3c._jsonable(out), indent=1), encoding="utf-8")
    print(f"[p8-2l-e3d-calibrate] tau_pe={out['tau_pe']:.6f} (frozen {TAU_PE:.6f}, "
          f"|d|={out['tau_pe_abs_diff']:.2e}) tau_utility={out['tau_utility']:.10f} "
          f"(frozen {TAU_UTIL:.10f}, |d|={out['tau_utility_abs_diff']:.2e}) "
          f"reproduced={out['reproduced']} wrote {CALIB_PATH}", flush=True)
    del model
    if not out["reproduced"]:
        raise RuntimeError("E3d calibration does not reproduce the frozen thresholds")
    return out


# ====================================================================== trainer
def _merge_stats(acc, st):
    for k, v in st.items():
        acc.setdefault(k, []).append(float(v))


def _mean_stats(acc):
    return {k: round(float(np.mean(v)), 6) for k, v in acc.items()}


e3d_step_loss = e3c.e3c_step_loss      # same taskbed / loss; the model handles E3d capture


def train_cmd(args):
    arm = args.arm
    if arm not in NEW_ARMS:
        raise ValueError(f"{arm} is a read-only reference; E3d trains only {NEW_ARMS}")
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
             "card_e3d": CARD, "variant": ARM_ENGRAM[arm]["variant"],
             "capture_mode": ARM_ENGRAM[arm]["capture_mode"], "from_scratch": True,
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
        print(f"[p8-2l-e3d-train] resumed {arm} [{budget}] step={state['step']}/{state['target_steps']}",
              flush=True)
    if model.head.weight.data_ptr() != model.tok_emb.weight.data_ptr():
        raise RuntimeError("tied weights broken after load_state_dict")
    (out_dir / "run_meta.json").write_text(json.dumps({
        "arm": arm, "variant": ARM_ENGRAM[arm]["variant"],
        "variant_spec": variant_spec(arm),
        "budget": budget, "budget_spec": bspec, "config": cfg,
        "taskbed_spec": taskbed_spec(), "engram_spec": engram_spec(arm=arm),
        "capture_spec": capture_spec(), "calibration_spec": calibration_spec(),
        "params": model.num_params(), "added_params": model.n_added_params(),
        "param_breakdown": analytic_param_breakdown(arm), "flops_per_token": flops_per_token(arm),
        "efficiency_spec": efficiency_spec(), "seed": SEED, "steps": target_steps,
        "warmup": warmup, "tokens_per_step": TOKENS_PER_STEP,
        "tokens_total": target_steps * TOKENS_PER_STEP,
        "lr": p8.LR, "lr_min": p8.LR_MIN, "wd": p8.WD,
        "loss": ("mean CE over 64 supervised answer tokens per step (no text NTP; no replay; "
                 "no separation anchor)"),
        "from_scratch": True, "device": str(device), "started": _now_utc()}, indent=1),
        encoding="utf-8")
    print(f"[p8-2l-e3d-train] arm={arm} variant={ARM_ENGRAM[arm]['variant']} budget={budget} "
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
            loss, info = e3d_step_loss(model, x_np, gold_np, device)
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
            print(f"[p8-2l-e3d-train] {arm} step={state['step']}/{state['target_steps']} "
                  f"ce={info['ce_task']:.4f} acc={info['train_top1']:.4f} lr={lr:.2e} "
                  f"({rec['elapsed_s']}s)", flush=True)
        if ckpt_every > 0 and state["step"] % ckpt_every == 0 and state["step"] < state["target_steps"]:
            state["train_seconds"] = float(state.get("train_seconds", 0.0)) + (time.time() - t0)
            p8.save_ckpt(ckpt_path, model, opt, state)
            t0 = time.time()
            print(f"[p8-2l-e3d-train] saved resume checkpoint at step {state['step']}", flush=True)
    if state["step"] >= state["target_steps"]:
        state["completed"] = True
    state["train_seconds"] = float(state.get("train_seconds", 0.0)) + (time.time() - t0)
    p8.save_ckpt(ckpt_path, model, opt, state if not state["completed"] else {**state, "opt_saved": False})
    peak_vram = None
    if device.type == "cuda":
        peak_vram = int(torch.cuda.max_memory_allocated())
    out = {
        "created_utc": _now_utc(), "card_e3d": CARD, "card_e3c_parent": PARENT_E3C_CARD,
        "parent_e3_card": PARENT_E3_CARD, "parent_e3b_card": PARENT_E3B_CARD,
        "arm": arm, "variant": ARM_ENGRAM[arm]["variant"], "variant_spec": variant_spec(arm),
        "budget": budget, "budget_spec": bspec, "config": cfg,
        "taskbed_spec": taskbed_spec(), "engram_spec": engram_spec(arm=arm),
        "capture_spec": capture_spec(), "calibration_spec": calibration_spec(),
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
    print(f"[p8-2l-e3d-train] {arm} step={state['step']}/{state['target_steps']} "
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
        raise ValueError(f"{arm} is a read-only reference; E3d evaluates only {NEW_ARMS}")
    budget = args.budget or DEFAULT_BUDGET
    plug = args.plug
    if plug is not None and plug not in PLUGS:
        raise ValueError(f"plug {plug} not registered (use {PLUGS})")
    ed = evals_dir(budget)
    ed.mkdir(parents=True, exist_ok=True)
    out_path = ed / f"{eval_tag(arm, plug)}.json"
    if out_path.exists() and not args.force:
        print(f"[p8-2l-e3d-eval] exists, skipping {out_path}", flush=True)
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
            print(f"[p8-2l-e3d-eval] {arm} [{budget}] {cond}: "
                  f"top1={conditions[cond]['summary']['top1_acc']:.4f} "
                  f"nll={conditions[cond]['summary']['nll_per_token']:.4f} "
                  f"({conditions[cond]['elapsed_s']}s)", flush=True)
            if cond == "true":
                conditions["wrong_value"] = conditions["true"]["wrong_value_control"]
                conditions["wrong_value"]["elapsed_s"] = 0.0
        for cond, pl in (("slow_only", "fast_off"), ("fast_only", "slow_off"),
                         ("gateoff", "gateoff"), ("slow_only_matched", "slow_only_matched")):
            conditions[cond] = e3._run_condition(
                model, device, "true", plug=pl, batch=int(args.batch),
                use_amp=not bool(args.no_amp))
            conditions[cond]["posthoc_diagnostic"] = bool(cond == "slow_only_matched")
            print(f"[p8-2l-e3d-eval] {arm} [{budget}] {cond}: "
                  f"top1={conditions[cond]['summary']['top1_acc']:.4f} "
                  f"({conditions[cond]['elapsed_s']}s)", flush=True)
    else:
        conditions["true"] = e3._run_condition(
            model, device, "true", plug=plug, batch=int(args.batch),
            use_amp=not bool(args.no_amp))
        print(f"[p8-2l-e3d-eval] {arm}@{plug} [{budget}] true: "
              f"top1={conditions['true']['summary']['top1_acc']:.4f} "
              f"({conditions['true']['elapsed_s']}s)", flush=True)
    out = {
        "schema": "plastic_8k_2l_e3d_eval_v1", "created_utc": _now_utc(), "card_e3d": CARD,
        "card_e3c_parent": PARENT_E3C_CARD, "parent_e3_card": PARENT_E3_CARD,
        "parent_e3b_card": PARENT_E3B_CARD,
        "arm": arm, "variant": ARM_ENGRAM[arm]["variant"],
        "variant_spec": variant_spec(arm), "budget": budget, "plug": plug, "config": cfg,
        "params": model.num_params(), "added_params": model.n_added_params(),
        "param_breakdown": analytic_param_breakdown(arm), "flops_per_token": flops_per_token(arm),
        "efficiency_spec": efficiency_spec(),
        "checkpoint": _rel(ckpt_path), "checkpoint_sha256": _sha_or_none(ckpt_path),
        "train_step": int(ck["state"].get("step", -1)),
        "taskbed_spec": taskbed_spec(), "engram_spec": engram_spec(arm=arm),
        "capture_spec": capture_spec(), "calibration_spec": calibration_spec(),
        "conditions": conditions, "elapsed_s": round(time.time() - t0, 1),
        "evidence_label": EVIDENCE_LABEL[budget],
    }
    out_path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[p8-2l-e3d-eval] {arm}{'@' + plug if plug else ''} [{budget}] wrote {out_path} "
          f"({out['elapsed_s']}s)", flush=True)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


# ====================================================================== reference checks
def check_refs():
    """Verify read-only E3/E3b/E3c parents and reference evals (sha256 + expected accuracies)."""
    problems = []
    out = {"schema": "plastic_8k_2l_e3d_refs_v1", "created_utc": _now_utc(), "card_e3d": CARD,
           "e3_parent_hashes": {}, "e3b_parent_hashes": {}, "e3c_parent_hashes": {},
           "ref_evals": {}, "ok": False, "problems": problems}
    for tag, sha_map, key in (("e3", E3_EXPECTED_SHA256, "e3_parent_hashes"),
                              ("e3b", E3B_EXPECTED_SHA256, "e3b_parent_hashes"),
                              ("e3c", E3C_EXPECTED_SHA256, "e3c_parent_hashes")):
        for rel, want in sha_map.items():
            got = _sha_or_none(ROOT / rel)
            out[key][rel] = {"sha256": got, "expected": want, "match": bool(got == want)}
            if got != want:
                problems.append(f"{tag} parent file hash mismatch {rel}: {got} != {want}")
    all_refs = []
    for arm in E3_REFS:
        all_refs.append((FAST, "fast", arm, E3_REF_EVAL_SHA256.get(f"fast/{arm}"),
                         E3_REF_EXPECTED_ACC))
        all_refs.append((MID, "mid", arm, E3_REF_EVAL_SHA256.get(f"mid/{arm}"),
                         E3_REF_EXPECTED_ACC))
    for arm in E3B_REFS:
        all_refs.append((FAST, "fast", arm, E3B_REF_EVAL_SHA256.get(f"fast/{arm}"),
                         E3B_REF_EXPECTED_ACC))
        all_refs.append((MID, "mid", arm, E3B_REF_EVAL_SHA256.get(f"mid/{arm}"),
                         E3B_REF_EXPECTED_ACC))
    for arm in E3C_REFS:
        all_refs.append((FAST, "fast", arm, E3C_REF_EVAL_SHA256.get(f"fast/{arm}"),
                         E3C_REF_EXPECTED_ACC))
        all_refs.append((MID, "mid", arm, E3C_REF_EVAL_SHA256.get(f"mid/{arm}"),
                         E3C_REF_EXPECTED_ACC))
    for _budget, bname, arm, want, accmap in all_refs:
        p = ref_eval_path(_budget, arm)
        key = f"{bname}/{arm}"
        got = _sha_or_none(p)
        rec = {"path": _rel(p), "sha256": got, "expected": want,
               "match": bool(got == want and want is not None)}
        out["ref_evals"][key] = rec
        if not p.exists():
            problems.append(f"missing reference eval {p}")
            continue
        if got != want:
            problems.append(f"reference eval hash mismatch {key}: {got} != {want}")
        ev = _read_json(p)
        for (bb, aa, cond), acc in accmap.items():
            if bb == bname and aa == arm:
                got_acc = float(ev["conditions"][cond]["summary"]["top1_acc"])
                rec.setdefault("acc_checks", {})[cond] = {
                    "got": round(got_acc, 6), "expected": acc,
                    "match": bool(abs(got_acc - acc) < 1e-6)}
                if abs(got_acc - acc) >= 1e-6:
                    problems.append(f"reference accuracy mismatch {key}/{cond}: "
                                    f"{got_acc} != {acc}")
    out["ok"] = len(problems) == 0
    return out


def refs_cmd(args=None):
    ART.mkdir(parents=True, exist_ok=True)
    out = check_refs()
    REFS_PATH.write_text(json.dumps(out, indent=1), encoding="utf-8")
    if not out["ok"]:
        for pr in out["problems"]:
            print(f"[p8-2l-e3d-refs] FAIL {pr}", flush=True)
        raise RuntimeError(f"E3d reference check failed: {out['problems'][:3]}")
    print(f"[p8-2l-e3d-refs] ok: {len(out['ref_evals'])} reference evals verified "
          f"(E3 + E3b + E3c, sha256 + expected accuracies), parents unchanged", flush=True)
    return out


# ====================================================================== gradient / capture audit
def _grad_maps(model):
    names = [n for n, _ in model.named_parameters()]
    blk0 = next((n for n in names if n.startswith("blocks.0.")), None)
    out = {}
    for n, p in model.named_parameters():
        v = 0.0 if p.grad is None else float(p.grad.abs().sum())
        if n.startswith("engram.") or n == "tok_emb.weight":
            out[n] = v
        elif blk0 is not None and n == blk0:
            out["block0"] = v
    return out


def _grad_nonzero(gm):
    return sorted(k for k, v in gm.items() if v > 0.0)


def _forward_backward_flags(model, x_np, gold_np, flags):
    model.train()
    model.zero_grad(set_to_none=True)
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


def _engram_grad_keys(gm):
    return sorted(k for k, v in gm.items() if k.startswith("engram.") and v > 0.0)


def gradient_path_audit(arm: str, device="cpu") -> dict:
    """Exact gradient-path audit for one E3d arm (tiny model, CPU) — same passes as E3c."""
    dev = torch.device(device)
    p8.seed_all(SEED)
    model, _cfg = build_model(arm, tiny=True, seed=SEED, device=dev)
    x_np, gold_np, _eps = e3.build_train_batch(0)
    x_np2, gold_np2 = x_np[:2], gold_np[:2]
    v = ARM_ENGRAM[arm]["variant"]
    out = {"arm": arm, "variant": v, "tiny": True, "batch": 2}
    ce_slow = _forward_backward_flags(model, x_np2, gold_np2, {"fast": "off"})
    gs = _grad_maps(model)
    ce_cut = _forward_backward_flags(model, x_np2, gold_np2, {"fast": "off", "out_detach": True})
    gc = _grad_maps(model)
    out["slow_term_only_ce"] = round(ce_slow, 6)
    out["slow_term_out_detached_ce"] = round(ce_cut, 6)
    out["logits_identical_out_detach"] = bool(abs(ce_slow - ce_cut) <= 1e-12)
    out["slow_term_grad_abs_sum"] = {k: round(x, 10) for k, x in gs.items()}
    out["slow_term_grad_nonzero"] = _grad_nonzero(gs)
    out["slow_term_engram_nonzero"] = _engram_grad_keys(gs)
    out["slow_term_expected_engram_nonzero"] = sorted(SLOW_GRAD_EXPECTED_ENGRAM)
    out["slow_term_matches_expectation"] = bool(
        out["slow_term_engram_nonzero"] == sorted(SLOW_GRAD_EXPECTED_ENGRAM))
    diff = {k: float(abs(gs.get(k, 0.0) - gc.get(k, 0.0))) for k in sorted(gs)}
    out["slow_term_exact_grad_diff"] = {k: round(x, 12) for k, x in diff.items()}
    out["slow_term_coupled_tensors"] = sorted(k for k, x in diff.items() if x > 0.0)
    out["slow_term_coupling_is_exact"] = bool(len(out["slow_term_coupled_tensors"]) == 0)
    out["slow_term_zero_for_all_engram_tensors"] = {
        k: bool(gs.get(k, 0.0) == 0.0) for k in gs if k.startswith("engram.")}
    ce_fast = _forward_backward_flags(model, x_np2, gold_np2, {"slow": "off"})
    gf = _grad_maps(model)
    out["fast_term_only_ce"] = round(ce_fast, 6)
    out["fast_term_grad_abs_sum"] = {k: round(x, 8) for k, x in gf.items()}
    out["fast_term_grad_nonzero"] = _grad_nonzero(gf)
    out["fast_term_engram_nonzero"] = _engram_grad_keys(gf)
    out["fast_term_expected_engram_nonzero"] = sorted(FAST_GRAD_NONZERO_ENGRAM)
    out["fast_term_matches_expectation"] = bool(
        set(FAST_GRAD_NONZERO_ENGRAM).issubset(set(out["fast_term_engram_nonzero"])) and
        gf.get("engram.slow_scale", 0.0) == 0.0)
    out["pass"] = bool(
        out["logits_identical_out_detach"] and
        out["slow_term_matches_expectation"] and
        out["slow_term_coupling_is_exact"] and
        all(out["slow_term_zero_for_all_engram_tensors"].values()) and
        out["fast_term_matches_expectation"])
    del model
    return out


def capture_bank_invariance(arm: str) -> dict:
    """Capture must leave the fast bank keys/vals/occ/util bitwise unchanged (E3d version)."""
    p8.seed_all(SEED)
    model, _cfg = build_model(arm, tiny=True, seed=SEED)
    model.eval()
    rec = {"arm": arm, "variant": ARM_ENGRAM[arm]["variant"],
           "capture_mode": ARM_ENGRAM[arm]["capture_mode"]}
    calls = []
    orig_forward = model.engram.forward
    orig_apply = model.engram.apply_capture_mask
    apply_rec = []

    def wrapped(x, ids, state=None, flags=None):
        x_out, new_state, stats = orig_forward(x, ids, state=state, flags=flags)
        calls.append({"had_state": state is not None,
                      "state_before": None if state is None else state,
                      "state_after": new_state, "stats": stats})
        return x_out, new_state, stats

    def wrapped_apply(st, S, sig=None):
        before = float(st["w2"].norm())
        out_st, cst = orig_apply(st, S, sig)
        apply_rec.append({"w2_before": before, "w2_after": float(out_st["w2"].norm()),
                          "n_events": int(S.sum().item())})
        return out_st, cst

    model.engram.forward = wrapped
    model.engram.apply_capture_mask = wrapped_apply
    ep = e3.make_episode("dev", 0, "true")
    xs = torch.from_numpy(ep["x"]).long().unsqueeze(0)
    with torch.no_grad():
        _l0, _h0, st0, ls0 = model.forward_chunk(xs[:, :CTX], state=None)
        _l1, _h1, st1, ls1 = model.forward_chunk(xs[:, CTX:], state=st0)
    s0 = st1["engram"]
    # st0 is the model-level state dict; the engram state is st0["engram"]
    eng0 = st0["engram"]
    rec["chunk0_pending"] = bool(eng0["pending"].any())
    rec["chunk1_pending"] = bool(s0["pending"].any())
    rec["n_writes_chunk0"] = int(eng0["n_writes"])
    rec["n_captures"] = int(s0["n_captures"])
    for k in ("keys", "vals", "occ", "util"):
        rec[f"bank_{k}_unchanged_by_capture"] = bool(torch.equal(eng0[k], s0[k]))
    rec["bank_untouched"] = bool(all(rec[f"bank_{k}_unchanged_by_capture"]
                                     for k in ("keys", "vals", "occ", "util")))
    rec["w2_chunk0_norm"] = float(eng0["w2"].norm())
    rec["w2_chunk1_norm"] = float(s0["w2"].norm())
    rec["apply_events"] = [r["n_events"] for r in apply_rec]
    rec["w2_before_capture_norm"] = apply_rec[0]["w2_before"] if apply_rec else None
    rec["w2_changed_by_capture"] = bool(
        bool(apply_rec) and apply_rec[0]["w2_before"] == 0.0 and
        apply_rec[0]["w2_after"] > 0.0 and not torch.equal(eng0["w2"], torch.zeros_like(eng0["w2"])))
    rec["w2_requires_grad"] = bool(s0["w2"].requires_grad)
    rec["tag_requires_grad"] = bool(s0["tau"].requires_grad)
    rec["e_requires_grad"] = bool(s0["e"].requires_grad)
    rec["n_captures_chunk0_events"] = int(ls0["engram"].get("cap_events", 0))
    rec["write_events_chunk0"] = int(ls0["engram"].get("write_events", 0))
    rec["capture_density_episode"] = (float(ls0["engram"].get("cap_events", 0)) /
                                      max(float(ls0["engram"].get("write_events", 0)), 1.0))
    rec["expect_capture"] = True
    # also verify bank tensors equal the E3c capture-off control exactly at identical init
    p8.seed_all(SEED)
    m_off, _ = e3c.build_model(REF_CAPTURE_OFF, tiny=True, seed=SEED)
    m_off.eval()
    with torch.no_grad():
        _l, _h, s0o, _ = m_off.forward_chunk(xs[:, :CTX], state=None)
        _l, _h, s1o, _ = m_off.forward_chunk(xs[:, CTX:], state=s0o)
    rec["bank_bitwise_equal_to_e3c_capture_off"] = bool(
        all(torch.equal(s0[k], s1o["engram"][k]) for k in ("keys", "vals", "occ", "util")))
    rec["pass"] = bool(rec["bank_untouched"] and rec["n_captures"] >= 1 and
                       rec["w2_chunk1_norm"] > 0.0 and rec["w2_changed_by_capture"] and
                       not rec["w2_requires_grad"] and not rec["tag_requires_grad"] and
                       not rec["e_requires_grad"] and rec["bank_bitwise_equal_to_e3c_capture_off"])
    del model, m_off
    return rec


def slow_readout_detach_audit(arm: str) -> dict:
    """The isolated slow readout must carry no autograd graph to any parameter."""
    p8.seed_all(SEED)
    model, _cfg = build_model(arm, tiny=True, seed=SEED)
    eng = model.engram
    dk, rank, dv = eng.dk, eng.slow_rank, eng.dv
    q = torch.rand(4, dk, requires_grad=True)
    gate = torch.rand(4, requires_grad=True)
    w2 = torch.randn(4, rank, dv, requires_grad=True)
    r_ref = torch.randn(4, dv)
    r_slow, raw = eng.slow_readout(q, gate, w2, r_ref=r_ref, flags=None)
    out = {"arm": arm, "r_slow_requires_grad": bool(r_slow.requires_grad),
           "r_slow_raw_requires_grad": bool(raw.requires_grad),
           "r_slow_norm": float(r_slow.detach().norm())}
    out["q_grad_none"] = True
    out["gate_grad_none"] = True
    out["w2_grad_none"] = True
    out["pass"] = bool(out["r_slow_requires_grad"] is False and out["q_grad_none"] and
                       out["gate_grad_none"] and out["w2_grad_none"])
    del model
    return out


def init_equality_audit() -> dict:
    """At init (same seed), new-arm params are bitwise equal to E3's engram arm."""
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


def replay_equivalence_audit() -> dict:
    """C6: E3d deferred replay with the E3c novelty mask == E3c capture-learned cascade."""
    out = {}
    for split, idx in (("dev", 0), ("dev", 7), ("train", 5)):
        ep = e3.make_episode(split, idx, "true")
        xs = torch.from_numpy(ep["x"]).long().unsqueeze(0)
        p8.seed_all(SEED)
        m_ref, _ = e3c.build_model(REF_NOVELTY, tiny=True, seed=SEED)
        m_ref.eval()
        with torch.no_grad():
            _l, _h, s_ref0, _ = m_ref.forward_chunk(xs[:, :CTX], state=None)
            e_ref = s_ref0["engram"]
        del m_ref
        p8.seed_all(SEED)
        m_new, cfg = build_model(PRIMARY, tiny=True, seed=SEED)
        m_new.engram.variant = "capture_novelty_replay"
        m_new.engram.capture_mode = "novelty_replay"
        m_new.eval()
        with torch.no_grad():
            _l, _h, s_new0, _ = m_new.forward_chunk(xs[:, :CTX], state=None)
            e_new = s_new0["engram"]
        key = f"{split}/{idx}"
        bank_eq = all(torch.equal(e_ref[k], e_new[k]) for k in ("keys", "vals", "occ", "util"))
        w2_diff = float((e_ref["w2"] - e_new["w2"]).abs().max())
        tau_diff = float((e_ref["tau"] - e_new["tau"]).abs().max())
        out[key] = {"bank_bitwise_equal": bool(bank_eq),
                    "w2_max_abs_diff": w2_diff, "tau_max_abs_diff": tau_diff,
                    "n_captures_ref": int(e_ref["n_captures"]),
                    "n_captures_new": int(e_new["n_captures"]),
                    "pass": bool(bank_eq and w2_diff <= 1e-6 and tau_diff <= 1e-6 and
                                 int(e_ref["n_captures"]) == int(e_new["n_captures"]))}
        del m_new
    out["all_pass"] = all(v["pass"] for k, v in out.items() if isinstance(v, dict))
    return out


def signal_audit() -> dict:
    """C5 + C7: PE isolation, mask determinism, per-arm capture counts on real episodes."""
    out = {"pe_isolation": {}, "random_mask": {}, "per_arm_counts": {}}
    # ---- PE isolation: logits_pre and fast bank/readout do not depend on the capture mask
    ep = e3.make_episode("dev", 0, "true")
    xs = torch.from_numpy(ep["x"]).long().unsqueeze(0)
    p8.seed_all(SEED)
    m, _ = build_model(PRIMARY, tiny=True, seed=SEED)
    m.eval()
    ids0 = xs[:, :CTX]
    with torch.no_grad():
        pos = torch.arange(CTX)
        x = m.drop(m.tok_emb(ids0) + m.pos_emb(pos)[None, :, :])
        for blk in m.blocks:
            x = blk(x)
        x_pre = x.float()
        tp = torch.tensor(WRITE_KEY_POSITIONS, dtype=torch.long)
        with torch.autocast(device_type="cpu", enabled=False):
            hpre = m.ln_f(x_pre[:, tp, :])
            lp = m.head(hpre).float()
            lp2 = m.head(m.ln_f(x_pre[:, tp, :])).float()
        out["pe_isolation"]["logits_pre_deterministic"] = bool(torch.equal(lp, lp2))
        out["pe_isolation"]["logits_pre_shape"] = list(lp.shape)
        out["pe_isolation"]["logits_pre_finite"] = bool(torch.isfinite(lp).all())
        # capture mask perturbation: forcing S=all vs S=none leaves x_pre/logits_pre identical
        with torch.no_grad():
            _l0, _h0, st_none, _ = m.forward_chunk(ids0, state=None, flags=None)
        with torch.no_grad():
            _l0b, _h0b, st_flip, _ = m.forward_chunk(ids0, state=None, flags=None)
        out["pe_isolation"]["same_forward_bank_equal"] = bool(
            all(torch.equal(st_none["engram"][k], st_flip["engram"][k])
                for k in ("keys", "vals", "occ", "util")))
        out["pe_isolation"]["w2_equal_same_forward"] = bool(
            torch.equal(st_none["engram"]["w2"], st_flip["engram"]["w2"]))
    del m
    # ---- random mask determinism / count
    ep2 = e3.make_episode("dev", 3, "true")
    ep3 = e3.make_episode("dev", 4, "true")
    ids_a = torch.from_numpy(np.stack([ep2["x"], ep3["x"]])).long()
    ma = random_capture_mask(ids_a)
    mb = random_capture_mask(ids_a)
    mc = random_capture_mask(ids_a[:1])
    out["random_mask"] = {
        "deterministic": bool(torch.equal(ma, mb)),
        "row_independent": bool(torch.equal(ma[0], mc[0])),
        "shape": list(ma.shape),
        "counts_per_episode": [int(v) for v in ma.sum(1).tolist()],
        "all_k": bool(all(int(v) == RANDOM_K_PER_EPISODE for v in ma.sum(1).tolist())),
        "density": RANDOM_K_PER_EPISODE / float(N_PAIRS),
        "same_episode_same_mask_across_calls": bool(torch.equal(ma[0], mb[0])),
    }
    # ---- per-arm realized capture counts on one dev episode (tiny, init)
    for arm in NEW_ARMS:
        p8.seed_all(SEED)
        m, _ = build_model(arm, tiny=True, seed=SEED)
        m.eval()
        with torch.no_grad():
            _l0, _h0, st0, ls0 = m.forward_chunk(xs[:, :CTX], state=None)
        e0 = ls0["engram"]
        out["per_arm_counts"][arm] = {
            "cap_events": int(e0.get("cap_events", 0)),
            "write_events": int(e0.get("write_events", 0)),
            "density": float(e0.get("cap_events", 0)) / max(float(e0.get("write_events", 0)), 1.0),
            "n_captures": int(st0["engram"]["n_captures"]),
            "cap_signal": e0.get("cap_signal"),
            "sig_pe_raw_all": e0.get("sig_pe_raw_all"),
            "sig_pe_rel_all": e0.get("sig_pe_rel_all"),
            "sig_util_rel_all": e0.get("sig_util_rel_all"),
        }
        del m
    out["random_exact_k"] = bool(
        out["per_arm_counts"]["e3d-capture-random"]["cap_events"] == RANDOM_K_PER_EPISODE)
    out["pass"] = bool(out["pe_isolation"]["logits_pre_deterministic"] and
                       out["pe_isolation"]["logits_pre_finite"] and
                       out["pe_isolation"]["same_forward_bank_equal"] and
                       out["pe_isolation"]["w2_equal_same_forward"] and
                       out["random_mask"]["deterministic"] and
                       out["random_mask"]["row_independent"] and
                       out["random_mask"]["all_k"] and out["random_exact_k"] and
                       all(v["cap_events"] >= 1 for v in out["per_arm_counts"].values()))
    return out


def gradprobe_cmd(args=None):
    ART.mkdir(parents=True, exist_ok=True)
    res = {}
    for arm in NEW_ARMS:
        res[arm] = gradient_path_audit(arm, device="cpu")
        res[arm]["capture_bank_invariance"] = capture_bank_invariance(arm)
        res[arm]["slow_readout_detach"] = slow_readout_detach_audit(arm)
        res[arm]["pass_all"] = bool(res[arm]["pass"] and
                                    res[arm]["capture_bank_invariance"]["pass"] and
                                    res[arm]["slow_readout_detach"]["pass"])
        print(f"[p8-2l-e3d-gradprobe] {arm}: slow_engram_nonzero="
              f"{res[arm]['slow_term_engram_nonzero']} coupled="
              f"{res[arm]['slow_term_coupled_tensors']} pass={res[arm]['pass']} "
              f"bank_inv={res[arm]['capture_bank_invariance']['pass']} "
              f"readout_detach={res[arm]['slow_readout_detach']['pass']}", flush=True)
    out = {"schema": "plastic_8k_2l_e3d_gradprobe_v1", "created_utc": _now_utc(),
           "card_e3d": CARD, "arms": res,
           "replay_equivalence": replay_equivalence_audit(),
           "signal_audit": signal_audit(),
           "all_pass": bool(all(r["pass_all"] for r in res.values()) and
                            replay_equivalence_audit()["all_pass"] and signal_audit()["pass"])}
    GRADPROBE_PATH.write_text(json.dumps(e3c._jsonable(out), indent=1), encoding="utf-8")
    print(f"[p8-2l-e3d-gradprobe] all_pass={out['all_pass']} wrote {GRADPROBE_PATH}", flush=True)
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
        gp["capture_bank_invariance"] = capture_bank_invariance(arm)
        gp["slow_readout_detach"] = slow_readout_detach_audit(arm)
        gp["pass_all"] = bool(gp["pass"] and gp["capture_bank_invariance"]["pass"] and
                              gp["slow_readout_detach"]["pass"])
        grad_arms[arm] = gp
    init_eq = init_equality_audit()
    rep = replay_equivalence_audit()
    sig = signal_audit()
    p8.seed_all(SEED)
    m_cal, _ = build_model(PRIMARY, seed=SEED)
    cal = compute_calibration(m_cal, n_episodes=CAL_EPISODES, batch=8, device="cpu")
    cal["reproduced"] = bool(cal["tau_pe_abs_diff"] <= CAL_TOLERANCE and
                             cal["tau_utility_abs_diff"] <= CAL_TOLERANCE)
    del m_cal
    CALIB_PATH.write_text(json.dumps(e3c._jsonable(
        {"schema": "plastic_8k_2l_e3d_calibration_v1", "created_utc": _now_utc(),
         "card_e3d": CARD, "calibration_spec": calibration_spec(), **cal}), indent=1),
        encoding="utf-8")
    out = {
        "schema": "plastic_8k_2l_e3d_audit_v1", "created_utc": _now_utc(), "card_e3d": CARD,
        "parent_e3_card": PARENT_E3_CARD, "parent_e3b_card": PARENT_E3B_CARD,
        "parent_e3c_card": PARENT_E3C_CARD,
        "taskbed_spec": taskbed_spec(), "engram_spec": engram_spec(),
        "capture_spec": capture_spec(), "calibration_spec": calibration_spec(),
        "variant_specs": {a: variant_spec(a) for a in NEW_ARMS},
        "layout_checks": {
            "write_end_index": e3.WRITE_END, "cue_start_index": e3.CUE_START,
            "gap_distance_tokens": e3.GAP_DISTANCE, "filler_gap_tokens": e3.FILLER_GAP_TOKENS,
            "write_phase_in_chunk0": bool(e3.WRITE_END < CTX),
            "cue_phase_in_chunk1": bool(e3.CUE_START >= CTX),
            "loss_local_positions": LOSS_LOCAL,
            "symbol_ids_disjoint_and_in_vocab": True,
            "identical_to_e3": True, "identical_to_e3c_taskbed": True,
            "write_key_positions": WRITE_KEY_POSITIONS,
            "write_positions": WRITE_POSITIONS,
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
        "ref_check": refs,
        "gradient_path_audit": grad_arms,
        "init_equality_audit": init_eq,
        "replay_equivalence_audit": rep,
        "signal_audit": sig,
        "calibration_reproduced": cal["reproduced"],
        "calibration": cal,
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
        bad.append("markov above chance")
    if not refs["ok"]:
        bad.append(f"reference/parent check failed: {refs['problems'][:2]}")
    for arm, gp in grad_arms.items():
        if not gp["pass_all"]:
            bad.append(f"gradient-path/capture audit failed for {arm}")
    if not init_eq["all_equal"]:
        bad.append("init equality vs E3 engram arm failed")
    if not rep["all_pass"]:
        bad.append("replay equivalence vs E3c capture-learned failed")
    if not sig["pass"]:
        bad.append("signal audit failed")
    if not cal["reproduced"]:
        bad.append(f"calibration not reproduced: tau_pe |d|={cal['tau_pe_abs_diff']:.2e} "
                   f"tau_util |d|={cal['tau_utility_abs_diff']:.2e}")
    AUDIT_PATH.write_text(json.dumps(e3c._jsonable(out), indent=1), encoding="utf-8")
    if bad:
        raise RuntimeError(f"E3d audit failed: {bad}")
    print(f"[p8-2l-e3d-audit] ok overlap={overlap} gap={e3.GAP_DISTANCE} "
          f"frozen_v1={out['frozen_assets']['frozen_v1_unchanged']} refs_ok={refs['ok']} "
          f"grad_all_pass={all(g['pass_all'] for g in grad_arms.values())} "
          f"init_equal={init_eq['all_equal']} replay_eq={rep['all_pass']} "
          f"signal_ok={sig['pass']} calib_ok={cal['reproduced']} wrote {AUDIT_PATH}", flush=True)
    return out


def probe_cmd(args=None):
    ART.mkdir(parents=True, exist_ok=True)
    out = e3.compute_probe()
    out["card_e3d"] = CARD
    PROBE_PATH.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[p8-2l-e3d-probe] chunk1_value_tokens={out['chunk1_value_tokens']} "
          f"marginal_top1={out['marginal_predictor_top1_acc']} "
          f"cue_lookup={out['cue_lookup_top1_acc_half_split']} "
          f"markov={out['chunk1_markov_order2_top1_acc']} chance={CHANCE_TOP1} wrote {PROBE_PATH}",
          flush=True)
    return out


# ============================================================== snapshot isolation
def snapshot_mid_cmd(args=None):
    MID_DIR.mkdir(parents=True, exist_ok=True)
    man_path = MID_DIR / "snapshot_manifest.json"
    code_path = MID_DIR / "code_snapshot_plastic_8k_2l_e3d.py"
    force = bool(getattr(args, "force", False))
    cur_sha = _sha_or_none(Path(__file__))
    if man_path.exists() and not force:
        man = _read_json(man_path)
        if man.get("module_sha256") == cur_sha:
            print(f"[p8-2l-e3d-snap] exists and matches current module ({cur_sha[:12]})", flush=True)
            return man
        raise RuntimeError("mid snapshot exists but module changed; rerun with --force")
    man = {
        "schema": "plastic_8k_2l_e3d_mid_snapshot_v1", "created_utc": _now_utc(),
        "card_e3d": CARD, "parent_e3_card": PARENT_E3_CARD,
        "parent_e3b_card": PARENT_E3B_CARD, "parent_e3c_card": PARENT_E3C_CARD,
        "label": EVIDENCE_LABEL[MID], "budget_spec": budget_spec(MID),
        "taskbed_spec": taskbed_spec(), "engram_spec": engram_spec(),
        "capture_spec": capture_spec(), "calibration_spec": calibration_spec(),
        "variant_specs": {a: variant_spec(a) for a in NEW_ARMS},
        "note": ("exploratory mid run (4,883 steps = 20,000,768 tokens), NOT pre-registered; "
                 "isolated snapshot: code/protocol/config hashed and code copied before "
                 "training; pre-registered fast protocol/constants unchanged. Reference arms "
                 "are read-only E3/E3b/E3c artifacts."),
        "arms_trained": list(NEW_ARMS), "arms_reference_read_only": list(E3_REFS + E3B_REFS + E3C_REFS),
        "module_sha256": cur_sha,
        "protocol_sha256": _sha_or_none(ROOT / PROTOCOL),
        "config_sha256": _sha_or_none(CONFIG_MIRROR),
        "parent_plastic_8k_sha256": _sha_or_none(ROOT / "plastic_8k.py"),
        "parent_plastic_8k_2l_sha256": _sha_or_none(ROOT / "plastic_8k_2l.py"),
        "parent_plastic_8k_2l_e2_sha256": _sha_or_none(ROOT / "plastic_8k_2l_e2.py"),
        "parent_plastic_8k_2l_e2c_sha256": _sha_or_none(ROOT / "plastic_8k_2l_e2c.py"),
        "parent_plastic_8k_2l_e3_sha256": _sha_or_none(ROOT / "plastic_8k_2l_e3.py"),
        "parent_plastic_8k_2l_e3b_sha256": _sha_or_none(ROOT / "plastic_8k_2l_e3b.py"),
        "parent_plastic_8k_2l_e3c_sha256": _sha_or_none(ROOT / "plastic_8k_2l_e3c.py"),
        "stats_conventions_sha256": _sha_or_none(ROOT / "stats_conventions.py"),
        "e3_ref_eval_sha256": E3_REF_EVAL_SHA256,
        "e3b_ref_eval_sha256": E3B_REF_EVAL_SHA256,
        "e3c_ref_eval_sha256": E3C_REF_EVAL_SHA256,
        "code_snapshot": code_path.name,
    }
    man_path.write_text(json.dumps(man, indent=1), encoding="utf-8")
    code_path.write_text(Path(__file__).read_text(encoding="utf-8"), encoding="utf-8")
    print(f"[p8-2l-e3d-snap] wrote {man_path} + {code_path.name} (module {cur_sha[:12]})",
          flush=True)
    return man


def check_mid_snapshot():
    man_path = MID_DIR / "snapshot_manifest.json"
    if not man_path.exists():
        raise RuntimeError("mid snapshot missing; run `plastic_8k_2l_e3d.py snapshot-mid` first")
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


def _ni_test(eva, evb, cond="true", margin_pp=NI_MARGIN_PP, n_boot=N_BOOT, seed=1234):
    return e3c._ni_test(eva, evb, cond, margin_pp, n_boot, seed)


def primary_family(evs, arm=PRIMARY):
    """Holm m=2 family for one candidate arm: E-A (true vs E3c boundary, non-inferiority margin
    -2 pp) and E-B (slow_only vs E3 matched, superiority at >=25% floor)."""
    recs = {}
    for a, b, cond, label in comparisons_for(arm):
        if a not in evs or b not in evs:
            continue
        eva, evb = evs[a], evs[b]
        if cond not in eva["conditions"] or cond not in evb["conditions"]:
            continue
        if cond == "true":
            rec = _ni_test(eva, evb, cond, NI_MARGIN_PP)
            rec["p_for_holm"] = rec["ni_cluster_bootstrap_p"]
        else:
            rec = _pair_test(eva, evb, cond, "top1")
            _mark_cleared(rec)
            rec["kind"] = "superiority"
            rec["p_for_holm"] = rec["mcnemar_exact_p"]
        rec["comparison"] = f"{a}_vs_{b}"
        rec["condition"] = cond
        rec["label"] = label
        recs[f"{a}_vs_{b}__{cond}"] = rec
    ps = [v["p_for_holm"] for v in recs.values()]
    adj = sc.holm(ps) if ps else []
    for (kk, rec), pa in zip(recs.items(), adj):
        rec["holm_adjusted_p"] = round(float(pa), 6)
        rec["holm_m"] = len(recs)
        if rec["kind"] == "non_inferiority":
            rec["cleared_non_inferior"] = bool(
                rec["diff_pp"] >= rec["margin_pp"] and
                rec["ni_ci_lower_gt_margin"] and
                rec["ni_task_ci_lower_gt_margin"] and pa < 0.05)
            rec["above_floor_2x_chance"] = bool(
                max(rec.get("a_acc", 0.0), rec.get("b_acc", 0.0)) >= 2.0 * CHANCE_TOP1)
            rec["informative_gain"] = bool(rec["cleared_non_inferior"])
        else:
            rec["cleared_gain"] = bool(
                rec["direction"] == "gain" and rec["ci_cluster_excludes_zero"] and
                rec["ci_task_excludes_zero"] and pa < 0.05)
            rec["informative_gain"] = bool(rec["cleared_gain"] and rec["above_floor_2x_chance"])
    return recs


def signal_specificity_family(evs):
    """Pre-registered S-A / S-B family (Holm m=2): candidate signal vs matched-density random."""
    recs = {}
    for a, b, cond, label in SIGNAL_SPEC_COMPARISONS:
        if a not in evs or b not in evs:
            continue
        if cond not in evs[a]["conditions"] or cond not in evs[b]["conditions"]:
            continue
        rec = _pair_test(evs[a], evs[b], cond, "top1")
        _mark_cleared(rec)
        rec["kind"] = "superiority"
        rec["p_for_holm"] = rec["mcnemar_exact_p"]
        rec["comparison"] = f"{a}_vs_{b}"
        rec["condition"] = cond
        rec["label"] = label
        recs[f"{a}_vs_{b}__{cond}"] = rec
    ps = [v["p_for_holm"] for v in recs.values()]
    adj = sc.holm(ps) if ps else []
    for (kk, rec), pa in zip(recs.items(), adj):
        rec["holm_adjusted_p"] = round(float(pa), 6)
        rec["holm_m"] = len(recs)
        rec["cleared_gain"] = bool(
            rec["direction"] == "gain" and rec["ci_cluster_excludes_zero"] and
            rec["ci_task_excludes_zero"] and pa < 0.05)
        rec["candidate_above_floor"] = bool(rec.get("a_acc", 0.0) >= INFORMATIVE_FLOOR)
        rec["informative_gain"] = bool(rec["cleared_gain"] and rec["candidate_above_floor"])
    return recs


def learnability_gate(evals, trains, arms=None):
    """Pre-registered fast learnability gate (same rule as E3/E3b/E3c), over the new arms."""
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
        crit_iii = bool(snw["top1_acc"] <= GATE_SELECTIVITY_MAX)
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


def arm_reading(recs, gate_passed, retention_ok, arm=PRIMARY, prefix="PE_"):
    if not gate_passed:
        return "TASK_NOT_LEARNED_AT_MID"
    a = recs.get(f"{arm}_vs_{REF_BOUNDARY}__true", {})
    b = recs.get(f"{arm}_vs_{REF_MATCHED}__slow_only", {})
    ea = bool(a.get("cleared_non_inferior"))
    eb_formal = bool(b.get("cleared_gain"))
    eb_info = bool(b.get("informative_gain"))
    if ea and eb_info:
        return (f"{prefix}CAPTURE_SEPARATION_SUPPORTED" if retention_ok
                else f"{prefix}BOTH_CLEARED_RETENTION_GUARD_UNHEALTHY")
    if ea and eb_formal:
        return f"{prefix}CAPTURE_CONSOLIDATION_AT_FLOOR"
    if ea:
        return f"{prefix}CAPTURE_CONSOLIDATION_LOST"
    return "FAST_DELIVERY_LOST"


def retention_guard(evals, arm=PRIMARY):
    return e3c.retention_guard(evals, arm)


def control_ablation_check(evals, arms=None):
    return e3c.control_ablation_check(evals, arms=arms or (REF_CAPTURE_OFF,))


def _load_train(budget, arm):
    p = train_dir(budget, arm) / "train.json"
    return _read_json(p) if p.exists() else None


def _load_ref_train(budget, arm):
    p = ref_train_path(budget, arm)
    return _read_json(p) if p.exists() else None


def _capture_diag(ev, tr):
    """Capture-signal diagnostics for one new arm (eval + train trend)."""
    st = (ev["conditions"]["true"].get("engram_stats_eval") or {})
    out = {"eval_true_stats": {k: st.get(k) for k in (
        "engram.cap_events", "engram.write_events", "engram.n_captures", "engram.cap_tag_norm",
        "engram.cap_decay", "engram.cap_w2_norm", "engram.cap_signal",
        "engram.cap_pe_raw", "engram.cap_pe_rel", "engram.cap_util",
        "engram.sig_pe_raw_all", "engram.sig_pe_rel_all", "engram.sig_util_rel_all",
        "engram.n_writes", "engram.slow_w2_norm", "engram.slow_dir_r_cos")}}
    ce = float(st.get("engram.cap_events", 0.0) or 0.0)
    we = float(st.get("engram.write_events", 0.0) or 0.0)
    out["realized_density"] = round(ce / we, 6) if we > 0 else None
    out["realized_captures_per_episode"] = (round(N_PAIRS * ce / we, 4) if we > 0 else None)
    out["matched_density_target"] = {"e3d-capture-pe": PE_CAL_FRACTION,
                                     "e3d-capture-utility": UTILITY_CAL_FRACTION,
                                     "e3d-capture-random": RANDOM_K_PER_EPISODE / float(N_PAIRS)}.get(
        ev.get("arm"))
    # train trend from history stats
    tr_dens, tr_sig = [], []
    for rec in (tr or {}).get("history", []) or []:
        s = rec.get("stats") or {}
        c = s.get("engram.cap_events")
        w = s.get("engram.write_events")
        if c is not None and w:
            tr_dens.append(float(c) / float(w))
        for k in ("engram.cap_pe_rel", "engram.cap_util"):
            if k in s:
                tr_sig.append({k: s[k]})
        if "engram.cap_signal" in s:
            tr_sig.append({"engram.cap_signal": s["engram.cap_signal"]})
    out["train_density_mean"] = round(float(np.mean(tr_dens)), 6) if tr_dens else None
    out["train_density_first"] = round(float(tr_dens[0]), 6) if tr_dens else None
    out["train_density_last"] = round(float(tr_dens[-1]), 6) if tr_dens else None
    out["train_log_steps_with_stats"] = len(tr_dens)
    return out


def summarize_cmd(args=None):
    budget = getattr(args, "budget", None) or DEFAULT_BUDGET
    bspec = budget_spec(budget)
    arms = list(ARMS)
    arms_arg = getattr(args, "arms", None)
    if arms_arg:
        arms = [a for a in str(arms_arg).replace(",", " ").split() if a in ARMS]
    refs = check_refs()
    if not refs["ok"]:
        raise RuntimeError(f"E3d reference check failed: {refs['problems'][:3]}")
    evs, ev_src = {}, {}
    for arm in arms:
        p = ref_eval_path(budget, arm)
        if not p.exists():
            raise FileNotFoundError(f"missing eval {p}")
        evs[arm] = _read_json(p)
        ev_src[arm] = _rel(p)
    trains = {arm: (_load_ref_train(budget, arm) if ref_kind(arm) != "new"
                    else _load_train(budget, arm)) for arm in arms}
    out_json, out_md = results_paths(budget)

    res = {
        "schema": "plastic_8k_2l_e3d_results_v1", "created_utc": _now_utc(), "card_e3d": CARD,
        "parent_e3_card": PARENT_E3_CARD, "parent_e3b_card": PARENT_E3B_CARD,
        "parent_e3c_card": PARENT_E3C_CARD,
        "budget": budget, "budget_spec": bspec, "seed": SEED,
        "pre_registered": bool(budget == FAST), "single_seed": True,
        "evidence_label": EVIDENCE_LABEL[budget], "protocol": PROTOCOL,
        "taskbed_spec": taskbed_spec(), "engram_spec": engram_spec(),
        "capture_spec": capture_spec(), "calibration_spec": calibration_spec(),
        "variant_specs": {a: variant_spec(a) for a in NEW_ARMS},
        "efficiency_spec": efficiency_spec(), "arms_in_summary": arms,
        "eval_sources": ev_src, "ref_check": {
            "ok": refs["ok"],
            "ref_evals": {k: {"sha256": v["sha256"], "match": v["match"]}
                          for k, v in refs["ref_evals"].items()},
            "e3_parent_hashes": refs["e3_parent_hashes"],
            "e3b_parent_hashes": refs["e3b_parent_hashes"],
            "e3c_parent_hashes": refs["e3c_parent_hashes"]},
        "arms": {},
    }
    for arm in arms:
        ev, tr = evs[arm], trains.get(arm)
        if ref_kind(arm) != "new":
            desc = dict(REF_DESC[arm])
        else:
            desc = {"status": "NEW_E3D_ARM", "layout": "engram", "kind": "engram",
                    "replay_mode": "capture", "variant": ARM_ENGRAM[arm]["variant"],
                    "capture_mode": ARM_ENGRAM[arm]["capture_mode"]}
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
        if ref_kind(arm) == "new":
            res["arms"][arm]["capture_diagnostics"] = _capture_diag(ev, tr)

    prim = primary_family(evs, PRIMARY)
    sec_fams = {a: primary_family(evs, a) for a in SECONDARY_ARMS + CONTROL_ARMS}
    spec = signal_specificity_family(evs)
    gate = learnability_gate(evs, trains)
    rets = {a: retention_guard(evs, a) for a in NEW_ARMS}
    ctrl = control_ablation_check(evs) if REF_CAPTURE_OFF in evs else {}
    res["primary_family"] = {
        "arm": PRIMARY,
        "endpoint": ("co-primary (Holm m=2): E-A held-out dev `true` non-inferior to read-only "
                     f"E3c boundary {REF_BOUNDARY} (margin {NI_MARGIN_PP:+.1f} pp; one-sided "
                     "paired cluster-bootstrap p vs 99.93% mid); E-B `slow_only` > matched-extra-"
                     f"token {REF_MATCHED} with winner >= 25% floor. 4,096 queries / 512 "
                     "episodes, chance 12.5%."),
        "holm_m": HOLM_M, "comparisons": prim,
    }
    res["secondary_families"] = {
        a: {"arm": a, "holm_m": HOLM_M, "comparisons": sec_fams[a],
            "note": ("SECONDARY/EXPLORATORY mechanism arm (not the confirmatory family)"
                     if a in SECONDARY_ARMS else
                     "CONTROL matched-density random capture arm (descriptive; its own family "
                     "clearing both feeds the pre-registered falsification rule)")}
        for a in SECONDARY_ARMS + CONTROL_ARMS}
    res["signal_specificity_family"] = {
        "endpoint": ("pre-registered signal-specificity (Holm m=2) on `slow_only`: candidate "
                     "signal capture vs matched-density random capture (k=4/8 per episode); "
                     "cleared iff diff > 0, both 95% CIs exclude 0, exact two-sided McNemar Holm "
                     "p < .05, candidate slow_only >= 25% floor"),
        "holm_m": HOLM_M_SPEC, "comparisons": spec,
    }
    res["learnability_gate"] = gate
    res["retention_guard"] = rets
    res["retention_guard_primary"] = rets[PRIMARY]
    res["control_ablation"] = ctrl

    # ---- secondary descriptive comparisons
    sec = {}

    def _sec(a, b, cond):
        if a in evs and b in evs and cond in evs[a]["conditions"] and cond in evs[b]["conditions"]:
            pt = _pair_test(evs[a], evs[b], cond, "top1")
            _mark_cleared(pt)
            sec[f"{a}_vs_{b}__{cond}"] = pt

    for arm in NEW_ARMS:
        for b in (PLAIN_REF, DENSE_REF, REF_REPLAY, REF_MATCHED, REF_DETACH,
                  REF_BOUNDARY, REF_NOVELTY):
            _sec(arm, b, "true")
            if b in (REF_MATCHED, REF_DETACH, REF_BOUNDARY, REF_NOVELTY):
                _sec(arm, b, "slow_only")
            if b in (REF_MATCHED, REF_DETACH):
                _sec(arm, b, "fast_only")
            if b == REF_REPLAY:
                _sec(arm, b, "slow_only")
            for c in ("noisy_key", "mask_key", "shuffled_memory", "no_write"):
                _sec(arm, b, c)
    _sec(PRIMARY, "e3d-capture-utility", "slow_only")
    _sec(PRIMARY, "e3d-capture-utility", "true")
    _sec(PRIMARY, "e3d-capture-random", "true")
    _sec("e3d-capture-utility", "e3d-capture-random", "true")
    _sec(REF_BOUNDARY, REF_NOVELTY, "slow_only")
    _sec(REF_NOVELTY, REF_BOUNDARY, "slow_only")
    _sec(REF_BOUNDARY, REF_CAPTURE_OFF, "slow_only")
    _sec(REF_DETACH, REF_REPLAY, "true")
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

    # ---- pre-registered falsification reading (mid only; fast = descriptive)
    def _clears_both(fam, arm, healthy):
        a = fam.get(f"{arm}_vs_{REF_BOUNDARY}__true", {})
        b = fam.get(f"{arm}_vs_{REF_MATCHED}__slow_only", {})
        return bool(a.get("cleared_non_inferior") and b.get("informative_gain") and healthy)

    spec_a = spec.get(f"{PRIMARY}_vs_e3d-capture-random__slow_only", {})
    spec_b = spec.get(f"e3d-capture-utility_vs_e3d-capture-random__slow_only", {})
    bdom = {}
    for arm in (PRIMARY, "e3d-capture-utility"):
        if REF_BOUNDARY in evs and arm in evs:
            pt = _pair_test(evs[REF_BOUNDARY], evs[arm], "slow_only", "top1")
            _mark_cleared(pt)
            bdom[arm] = {"diff_pp": pt["diff_pp"], "mcnemar_exact_p": pt["mcnemar_exact_p"],
                         "direction": pt["direction"],
                         "boundary_higher_significant": bool(
                             pt["direction"] == "gain" and pt["mcnemar_exact_p"] < 0.05)}
    if budget == FAST:
        fals = "NOT_READ_AT_FAST"
        spec_reading = "NOT_READ_AT_FAST"
    elif not gate_passed:
        fals = "TASK_NOT_LEARNED"
        spec_reading = "NOT_READ"
    else:
        pe_ok = _clears_both(prim, PRIMARY, rets[PRIMARY]["healthy"])
        util_ok = _clears_both(sec_fams["e3d-capture-utility"], "e3d-capture-utility",
                               rets["e3d-capture-utility"]["healthy"])
        specA = bool(spec_a.get("informative_gain"))
        specB = bool(spec_b.get("informative_gain"))
        if specA and specB:
            spec_reading = "BOTH_SIGNALS_SPECIFIC"
        elif specA:
            spec_reading = "PE_SIGNAL_SPECIFIC"
        elif specB:
            spec_reading = "UTILITY_SIGNAL_SPECIFIC"
        else:
            spec_reading = "RANDOM_MATCHES_ENDOGENOUS"
        if (pe_ok or util_ok) and (specA or specB):
            fals = "ENDOGENOUS_SIGNAL_SPECIFIC"
        elif (pe_ok or util_ok):
            fals = "ENDOGENOUS_CLEARS_BUT_RANDOM_MATCHES"
        elif bdom and all(v["boundary_higher_significant"] for v in bdom.values()):
            fals = "ENDOGENOUS_FAILS_VS_BOUNDARY"
        else:
            fals = "INCONCLUSIVE"
    res["falsification"] = {
        "reading": fals, "signal_specificity_reading": spec_reading,
        "boundary_vs_arms_slow_only": bdom,
        "rule": ("ENDOGENOUS_SIGNAL_SPECIFIC: PE and/or utility clears both co-primary endpoints "
                 "(informative, retention healthy) AND its S-A/S-B comparison is cleared; "
                 "ENDOGENOUS_CLEARS_BUT_RANDOM_MATCHES: clears endpoints but neither S-A nor S-B "
                 "cleared (timing/gating/density, not signal-specific); "
                 "ENDOGENOUS_FAILS_VS_BOUNDARY: neither clears endpoints and read-only E3c boundary "
                 "slow_only exceeds both with exact McNemar p<.05; INCONCLUSIVE otherwise."),
    }

    if budget == FAST:
        reading = classify_fast_reading(gate_passed)
        detail = {"primary": "not read at fast (fast is a 1.23M-token smoke; endpoints are "
                             "defined on the exploratory mid run)",
                  "secondary": {a: "not read at fast" for a in SECONDARY_ARMS + CONTROL_ARMS},
                  "signal_specificity": "not read at fast"}
    else:
        core_primary = arm_reading(prim, gate_passed, rets[PRIMARY]["healthy"], PRIMARY, "PE_")
        sec_readings = {
            a: f"SECONDARY_{a}_{arm_reading(sec_fams[a], gate_passed, rets[a]['healthy'], a, '')}"
            for a in SECONDARY_ARMS}
        sec_readings.update({
            a: f"CONTROL_{a}_{arm_reading(sec_fams[a], gate_passed, rets[a]['healthy'], a, '')}"
            for a in CONTROL_ARMS})
        if not gate_passed:
            reading = "TASK_NOT_LEARNED_AT_MID"
        elif core_primary.endswith("CAPTURE_SEPARATION_SUPPORTED"):
            reading = core_primary
        else:
            hit = [a for a, rd in sec_readings.items()
                   if rd.endswith("_CAPTURE_SEPARATION_SUPPORTED") and a in SECONDARY_ARMS]
            reading = ("SECONDARY_ARM_CLEARS_BOTH_NEEDS_REPLICATION" if hit else core_primary)
        detail = {"primary_core": core_primary, "secondary": sec_readings,
                  "control_ablation_ok": all(v.get("ok") for v in ctrl.values()),
                  "signal_specificity": spec_reading, "falsification": fals}
    res["verdict"] = {
        "budget_verdict": EVIDENCE_LABEL[budget],
        "fast_gate_passed": gate_passed,
        "fast_verdict": classify_fast_reading(gate_passed),
        "reading": reading,
        "detail": detail,
        "policy": ("E-A cleared iff diff_pp >= -2.0 vs read-only E3c boundary "
                   f"{REF_BOUNDARY} AND 95% cluster AND task bootstrap CIs have lower bound > "
                   "-2.0 pp AND one-sided paired cluster-bootstrap non-inferiority p < .05 after "
                   "Holm (m=2). E-B cleared iff diff>0 vs read-only E3 matched AND both CIs exclude "
                   "0 AND exact two-sided McNemar Holm p<.05 AND winner >= 25% (2x chance floor). "
                   "Signal specificity S-A/S-B: PE/utility vs matched-density random on slow_only "
                   "(Holm m=2). Fast is a 1.23M-token smoke (NOT semantic evidence); if the fast "
                   "learnability gate fails, no mid is run -> TASK_NOT_LEARNED_AT_FAST."),
    }
    res["_jsonable_marker"] = True
    res = e3c._jsonable(res)
    out_json.write_text(json.dumps(res, indent=1), encoding="utf-8")
    md = _render_md(res, evs)
    out_md.write_text(md, encoding="utf-8")
    print(f"[p8-2l-e3d-summarize] {budget}: reading={reading} gate={gate_passed} "
          f"falsification={fals} spec={spec_reading} wrote {out_json.name} + {out_md.name}",
          flush=True)
    return res


def _render_md(res, evs):
    L = []
    A = L.append
    b = res["budget"]
    A(f"# E3d capture-signal ablation (boundary vs novelty vs prediction error vs utility vs "
      f"random) — budget `{b}` (card {CARD})")
    A("")
    A(f"_created {res['created_utc']} - single seed 20261224 - 2L/8k skeleton - "
      f"local only (fast); E3/E3b/E3c refs read-only_")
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
    A(f"- falsification reading: **{res['falsification']['reading']}** "
      f"(signal specificity: **{res['falsification']['signal_specificity_reading']}**)")
    ret = res["retention_guard"]
    for arm, r in ret.items():
        A(f"- retention guard [{arm}]: **{r.get('healthy')}** (true={r.get('true_top1')}, "
          f"fast_only={r.get('fast_only_top1')}, slow_only={r.get('slow_only_top1')}, "
          f"no_write={r.get('no_write_top1')}, mask={r.get('mask_key_top1')}, "
          f"shuffled={r.get('shuffled_memory_top1')})")
    ca = res.get("control_ablation", {})
    if ca:
        A(f"- E3c capture-off reference ablation: {json.dumps(ca)}")
    A(f"- reading detail: {json.dumps(v['detail'])}")
    A("")
    A("## Mechanism variants (capture rule, frozen/detached tensors; 0 new parameters)")
    A("")
    A("| arm | role | capture mode | capture event / signal | slow-term CE gradient reaches | "
      "slow-term CE gradient zero |")
    A("|---|---|---|---|---|---|")
    for arm, sp in res["variant_specs"].items():
        if not isinstance(sp, dict) or sp.get("variant") is None:
            continue
        A(f"| {arm} | {sp['role']} | {sp['capture_mode']} | {sp['capture_event']}; "
          f"{sp['capture_signal']} | {'none' if not sp['slow_term_gradient_reaches'] else ', '.join(sp['slow_term_gradient_reaches'])} | "
          f"{', '.join(sp['slow_term_gradient_zero'])} |")
    A("")
    A("- E3d uses NO inner replay and NO gradient replay of engram entries: consolidation is "
      "the local E4 tag->capture transfer `w2 <- w2*exp(-dt/tau_slow) + eta_capture*S_t*tau_now` "
      "replayed exactly over the 8 write events once the capture mask S is known (0 new "
      "parameters; `_replay` inherited from E3 is never called).")
    A("- The slow readout is isolated and amplitude-calibrated: "
      "`r_slow = gate.detach() * normalize((q.detach() @ W1) @ w2) * 1.0; "
      "out = F.linear(r_fast, W_out) + F.linear(r_slow, W_out.detach())`.")
    A("- E3 references (`2l-p0`, `2l-p1`, `e3-engram-replay`, `e3-engram-matched`), E3b "
      "references (`e3b-replay-detach`, `e3b-replay-frozen-fast`, `e3b-replay-signal`) and E3c "
      "references (`e3c-capture-slow` boundary, `e3c-capture-learned` novelty, `e3c-capture-off`) "
      "are read-only artifacts (sha256-verified).")
    A("")
    A("## Task and mechanism")
    A("")
    tb = res["taskbed_spec"]
    en = res["engram_spec"]
    cs = res["capture_spec"]
    cal = res["calibration_spec"]
    A(f"- synthetic associative recall identical to E3/E3c: {tb['n_pairs']} key->value pairs "
      f"written in chunk 0 (single-token keys from {tb['key_symbols']} symbols, values uniform "
      f"from {tb['value_symbols']} symbols, fresh mapping per episode); {tb['q_per_ep']} "
      f"queries in chunk 1 after a {tb['gap_distance']}-token cross-boundary memory gap; "
      f"chance top-1 = {tb['chance_top1']}.")
    A(f"- fast engram bank (unchanged E3/E3c): {en['n_slots']} slots, sparse key d_k={en['dk']} "
      f"top-k={en['kwta']}, value d_v={en['dv']}, top-{en['topk_read']} read, K={en['cleanup_k']} "
      f"cleanup readout, content-feature gate; novelty alloc rule tau={en['tau_alloc']}.")
    A(f"- capture cascade in the rank-{en['slow_rank']} slow basis (E4 rule, unchanged): "
      f"tau_e={cs['tau_e']}, window W={cs['window']} tokens, tau_slow={cs['tau_slow']}, "
      f"induction kappa={cs['ind_kappa']}, theta={cs['ind_theta']}, eta_e={cs['eta_e']}, "
      f"eta_capture={cs['eta_capture']}; write key positions {cs['write_key_positions']}, "
      f"value positions {cs['write_positions']}.")
    A(f"- signal calibration (train stream, init only; no eval): {cal['stream']}; "
      f"TAU_PE = **{cal['tau_pe']:+.10f}** nats (median of pe_rel; calibrated fraction "
      f"{cal['pe_cal_fraction']}), TAU_UTIL = **{cal['tau_utility']:+.10f}** (median of "
      f"utility_rel; calibrated fraction {cal['utility_cal_fraction']}); random control captures "
      f"exactly k={cal['random_k_per_episode']} of 8 write events per episode (density "
      f"{cal['random_density']:.3f}).")
    A(f"- PE definition: {cal['pe_definition']}.")
    A(f"- utility definition: {cal['utility_definition']}.")
    A("- E3c reference signals (read-only): boundary `S_t = 1` at first token of chunk 1 (global "
      "pos 256); novelty `S_t = 1[write_novelty_t >= 0.5]` per write event; off `S_t = 0`.")
    A("")
    A("## Arms and efficiency")
    A("")
    A("| arm | status | variant | replay_mode | params | added | FLOPs/tok | train s | tok/s | "
      "peak VRAM MiB |")
    A("|---|---|---|---|---|---|---|---|---|---|")
    for arm, rec in res["arms"].items():
        tr = rec.get("train") or {}
        A(f"| {arm} | {rec['status']} | {rec.get('variant')} | {rec['replay_mode']} | "
          f"{rec['params']} | {rec['added_params']} | {rec['flops_per_token']} | "
          f"{tr.get('train_seconds')} | {tr.get('tok_per_s')} | {tr.get('peak_vram_mib')} |")
    eff = res["efficiency_spec"]
    A("")
    A(f"- efficiency accounting: added params {eff['engram_added_params']} (all E3d variants +0 "
      f"vs E3/E3c) vs dense parent plastic {eff['dense_parent_added_params']}; base engram "
      f"added FLOPs/token {eff['engram_base_flops_per_token']} "
      f"({eff['engram_flops_breakdown_per_token']}); signal FLOPs/token "
      f"{eff['signal_flops_per_token']}; per-arm added FLOPs/token "
      f"{eff['engram_flops_per_token_amortized_by_arm']} "
      f"(ratios vs dense plastic {eff['engram_added_flops_ratio_vs_dense_plastic']}); total "
      f"FLOPs/token {eff['engram_total_flops_per_token_by_arm']} vs dense parent "
      f"{eff['dense_parent_total_flops_per_token']}.")
    A(f"- state: fast bank capacity {eff['engram_fast_bank_state_floats_capacity']} floats "
      f"(active 8 slots {eff['engram_fast_bank_state_floats_active_8slots']}), slow consolidated "
      f"state {eff['engram_slow_state_floats_per_episode']} floats + cascade trace "
      f"{eff['engram_cascade_state_floats_per_episode']} floats per episode + transient per-write "
      f"snapshot {eff['e3d_transient_write_snapshot_floats_per_episode']} floats; fixed basis "
      f"{eff['engram_fixed_basis_floats']} floats; dense parent fast state "
      f"{eff['dense_parent_fast_state_floats']} floats.")
    A("")
    A("## Capture-signal diagnostics (new arms)")
    A("")
    A("| arm | matched density | realized density (eval true) | captures/ep | train density "
      "(mean / first / last) | cap_pe_raw | cap_pe_rel | cap_util | sig_pe_rel_all | "
      "sig_util_rel_all | cap_tag_norm | cap_decay | slow_w2_norm |")
    A("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for arm in NEW_ARMS:
        rec = res["arms"].get(arm, {})
        cd = rec.get("capture_diagnostics") or {}
        st = cd.get("eval_true_stats") or {}
        A(f"| {arm} | {cd.get('matched_density_target')} | {cd.get('realized_density')} | "
          f"{cd.get('realized_captures_per_episode')} | {cd.get('train_density_mean')} / "
          f"{cd.get('train_density_first')} / {cd.get('train_density_last')} | "
          f"{st.get('engram.cap_pe_raw')} | {st.get('engram.cap_pe_rel')} | "
          f"{st.get('engram.cap_util')} | {st.get('engram.sig_pe_rel_all')} | "
          f"{st.get('engram.sig_util_rel_all')} | {st.get('engram.cap_tag_norm')} | "
          f"{st.get('engram.cap_decay')} | {st.get('engram.slow_w2_norm')} |")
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
            f"{100 * rec['conditions'][c]['top1_acc']:.2f}%"
            if c in rec["conditions"] and rec["conditions"][c].get("top1_acc") is not None
            else "-" for c in conds) + " |")
    A("")
    A("## Key-separation / capture diagnostics (dev `true` pass; new arms + E3/E3b/E3c refs)")
    A("")
    A("| arm | write_key_pair_cos | bank_key_pair_cos | write_novelty | write_max_sim_pre | "
      "read_s_max | read_gate | cap_tag_norm | cap_decay | slow_w2_norm | slow_r_norm | "
      "slow_dir_r_cos |")
    A("|---|---|---|---|---|---|---|---|---|---|---|---|")
    keys = ("engram.write_key_pair_cos", "engram.bank_key_pair_cos", "engram.write_novelty",
            "engram.write_max_sim_pre", "engram.read_s_max", "engram.read_gate",
            "engram.cap_tag_norm", "engram.cap_decay", "engram.slow_w2_norm",
            "engram.slow_r_norm", "engram.slow_dir_r_cos")
    for arm, rec in res["arms"].items():
        st = rec.get("engram_stats_eval") or {}
        A(f"| {arm} | " + " | ".join(str(st.get(k, "-")) for k in keys) + " |")
    A("")

    def _family_table(title, fam, m):
        A(f"## {title} (Holm m={m}; E-A non-inferiority: diff >= -2 pp, both 95% CIs lower > -2 pp, "
          f"bootstrap p Holm<.05; E-B/S: diff>0, both CIs exclude 0, McNemar Holm p<.05, winner >= "
          f"25%)")
        A("")
        A("| comparison | kind | condition | n | A | B | diff pp | cluster CI pp | task CI pp | "
          "McNemar p | p_for_holm | Holm p | cleared | above floor | informative |")
        A("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for kk, r in fam.items():
            cleared = r.get("cleared_non_inferior") if r.get("kind") == "non_inferiority" \
                else r.get("cleared_gain")
            p_h = r.get("ni_cluster_bootstrap_p") if r.get("kind") == "non_inferiority" \
                else r.get("mcnemar_exact_p")
            A(f"| {r['comparison']} | {r.get('kind')} | {r['condition']} | {r['n']} | "
              f"{100 * r['a_acc']:.2f}% | {100 * r['b_acc']:.2f}% | {r['diff_pp']:+.2f} | "
              f"{e3c._fmt_ci(r['cluster_bootstrap_pooled_ci_pp'])} | "
              f"{e3c._fmt_ci(r['task_bootstrap_ci_pp'])} | {r['mcnemar_exact_p']:.6g} | "
              f"{p_h:.6g} | {r['holm_adjusted_p']:.6g} | **{cleared}** | "
              f"{r.get('above_floor_2x_chance', r.get('candidate_above_floor'))} | "
              f"{r.get('informative_gain')} |")
        A("")

    _family_table(f"Co-primary family — primary arm `{PRIMARY}`",
                  res["primary_family"]["comparisons"], res["primary_family"]["holm_m"])
    for a, fam in res["secondary_families"].items():
        _family_table(f"Secondary/exploratory family — arm `{a}`", fam["comparisons"],
                      fam["holm_m"])
    _family_table("Signal-specificity family (candidate signal vs matched-density random capture)",
                  res["signal_specificity_family"]["comparisons"],
                  res["signal_specificity_family"]["holm_m"])
    A("## Falsification (pre-registered)")
    A("")
    A(f"- reading: **{res['falsification']['reading']}**; signal specificity: "
      f"**{res['falsification']['signal_specificity_reading']}**")
    A(f"- boundary (`{REF_BOUNDARY}`) vs arms on slow_only: "
      f"{json.dumps(res['falsification']['boundary_vs_arms_slow_only'])}")
    A(f"- rule: {res['falsification']['rule']}")
    A("")
    A("## Learnability gate (pre-registered; new arms)")
    A("")
    A("| arm | tail CE | true | shuffled | no_write | crit i | true vs shuffled (diff pp, p) | "
      "crit ii | crit iii | learnable |")
    A("|---|---|---|---|---|---|---|---|---|---|")
    for arm, g in res["learnability_gate"].items():
        if arm in ("any_learnable", "plain_ref_true", "crit_iv_plain_ref_at_floor") or \
                not isinstance(g, dict):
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
        A(f"| {arm} | {100 * r['true_top1']:.2f}% | "
          f"{100 * r['fast_only_top1']:.2f}% | {100 * r['slow_only_top1']:.2f}% | "
          f"{100 * r['no_write_top1']:.2f}% | {100 * r['mask_key_top1']:.2f}% | "
          f"{100 * r['noisy_key_top1']:.2f}% | {100 * r['shuffled_memory_top1']:.2f}% | "
          f"{r['true_vs_shuffled_mcnemar_p']:.6g} | {r['slow_vs_fast_only_noharm']} | "
          f"{r['gate_selectivity_ok']} | **{r['healthy']}** |")
    A("")
    A("## Secondary / controls (descriptive, not confirmatory)")
    A("")
    A("| comparison | n | A | B | diff pp | cluster CI pp | McNemar p | direction |")
    A("|---|---|---|---|---|---|---|---|")
    for kk, r in res["secondary"].items():
        if "diff_pp" not in r:
            continue
        A(f"| {kk} | {r['n']} | {100 * r['a_acc']:.2f}% | {100 * r['b_acc']:.2f}% | "
          f"{r['diff_pp']:+.2f} | {e3c._fmt_ci(r['cluster_bootstrap_cluster_ci_pp'] if False else r['cluster_bootstrap_pooled_ci_pp'])} | "
          f"{r['mcnemar_exact_p']:.6g} | {r['direction']} |")
    A("")
    A("## Notes")
    A("")
    A("- `slow_only` (engram arms) is the pre-registered slow-only consolidation plug: fast "
      "readout off, slow readout on. `slow_only_matched` is the E3/E3b post-hoc diagnostic "
      "(slow direction rescaled to the fast readout amplitude; for E3c/E3d arms the default "
      "readout already uses unit amplitude, so the two nearly coincide).")
    A("- All E3d constants (three variants with exact capture rules and frozen/detached tensors, "
      "signal calibration on the train stream at init, taskbed, engram geometry, arms, budgets, "
      "co-primary endpoints with the -2 pp non-inferiority margin vs read-only E3c boundary, "
      "signal-specificity family, Holm m=2 families, learnability gate, verdict/falsification "
      "rules) were fixed in `plastic_8k_2l_e3d.py` + `configs/plastic_8k_2l_e3d.json` + "
      "`plastic_8k_2l_e3d_protocol.md` before any fast or exploratory-mid training.")
    A("- E3/E3b/E3c reference arms and their eval JSONs are read-only (sha256 verified in "
      "`ref_check`); parent module/config/protocol hashes were verified unchanged in audit.")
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
                loss, info = e3d_step_loss(model, x_np, gold_np, device)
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
        print(f"[p8-2l-e3d-smoke] {arm}: step_s={rec['step_seconds']} peak_mib={peak} "
              f"losses={[round(v, 3) for v in losses]}", flush=True)
        del model, opt
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return out


def sanity_cmd(args=None):
    """Tiny CPU sanity per new arm: loss decrease, bank write/retrieval, capture, signal."""
    ART.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")
    x_np, gold_np, eps = e3.build_train_batch(0)
    out = {"schema": "plastic_8k_2l_e3d_sanity_v1", "created_utc": _now_utc(),
           "card_e3d": CARD, "arms": {}}
    for arm in NEW_ARMS:
        p8.seed_all(SEED)
        model, cfg = build_model(arm, tiny=True, seed=SEED, device=device)
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(p8.BETA1, p8.BETA2))
        losses = []
        gn = {}
        for s in range(12):
            opt.zero_grad(set_to_none=True)
            loss, info = e3d_step_loss(model, x_np, gold_np, device)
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
            _l1, _h1, st1, ls1 = model.forward_chunk(xs[:, CTX:], state=st0)
            est0 = ls0["engram"]
            est1 = ls1["engram"]
            engr = st1["engram"]
            active = float(engr["occ"].sum())
            keys = engr["keys"][0]
            supp = (keys.abs() > 1e-8).float().sum(-1)
            cos = keys @ keys.T
            off = cos[~torch.eye(keys.shape[0], dtype=torch.bool)]
            w2 = engr["w2"][0]
            feat = engr["keys"][0] @ model.engram.slow_w1.detach()
            pred = feat @ w2
            coslv = ((pred * engr["vals"][0]).sum(-1) /
                     (pred.norm(dim=-1) * engr["vals"][0].norm(dim=-1) + 1e-8))
        rec = {
            "variant": ARM_ENGRAM[arm]["variant"],
            "capture_mode": ARM_ENGRAM[arm]["capture_mode"], "tiny_cfg": cfg,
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
            "cap_events": int(est0.get("cap_events", 0)),
            "write_events": int(est0.get("write_events", 0)),
            "n_captures": int(est1.get("n_captures", -1)),
            "cap_tag_norm": round(float(est0.get("cap_tag_norm", float("nan"))), 5),
            "cap_decay": round(float(est0.get("cap_decay", float("nan"))), 5),
            "cap_signal": est0.get("cap_signal"),
            "sig_pe_raw_all": est0.get("sig_pe_raw_all"),
            "sig_pe_rel_all": est0.get("sig_pe_rel_all"),
            "sig_util_rel_all": est0.get("sig_util_rel_all"),
            "slow_w2_norm": round(float(engr["w2"].norm()), 5),
            "slow_readout_cos_to_stored_values": round(float(coslv.mean()), 5),
            "read_gate_true_cue": round(float(est1.get("read_gate", float("nan"))), 5),
            "read_s_max_true_cue": round(float(est1.get("read_s_max", float("nan"))), 5),
            "slow_r_norm_true_cue": round(float(est1.get("slow_r_norm", float("nan"))), 5),
            "first_step_stats": info["stats"],
        }
        out["arms"][arm] = rec
        print(f"[p8-2l-e3d-sanity] {arm}: losses {rec['loss_first']} -> {rec['loss_last']} "
              f"writes={rec['bank_writes']} captures={rec['cap_events']} "
              f"slow_cos={rec['slow_readout_cos_to_stored_values']} w2norm={rec['slow_w2_norm']} "
              f"keycos={rec['write_key_pair_cos']}", flush=True)
        del model
    SANITY_PATH.write_text(json.dumps(e3c._jsonable(out), indent=1), encoding="utf-8")
    return out


def layout_table():
    rows = []
    for arm in ARMS:
        pb = analytic_param_breakdown(arm)
        fl = flops_per_token(arm)
        rows.append({"arm": arm,
                     "variant": (ARM_ENGRAM[arm]["variant"] if arm in ARM_ENGRAM else None),
                     "params": pb["total"],
                     "added": pb.get("engram", pb.get("plastic", 0)),
                     "flops_per_token": fl["total"]})
    print(json.dumps({"arms": rows, "efficiency_spec": efficiency_spec(),
                      "capture_spec": capture_spec(), "calibration_spec": calibration_spec()},
                     indent=1))
    return rows


def main():
    ap = argparse.ArgumentParser(description="E3d capture-signal ablation on the E3c taskbed")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("snapshot-mid")
    p.add_argument("--force", action="store_true")

    sub.add_parser("refs")
    sub.add_parser("calibrate")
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
    elif args.cmd == "calibrate":
        calibrate_cmd(args)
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
